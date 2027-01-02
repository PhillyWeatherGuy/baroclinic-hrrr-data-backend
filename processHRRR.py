# processHRRR.py
# Live hour-by-hour 3km CONUS HRRR pipeline with:
# - Deduplicated per-hour S3 byte-range GRIB2 downloads
# - Exact GFS-style WEASD positive SWE increment snow + Kuchera snow
# - Variable live chunking: 2 frames through F11, then 3 frames (4 on final tail)
# - Hugging Face Storage Buckets (zero Git commit limits, immediate space reclamation)
# - Two-tier retention: <=24h keep all runs; 24-48h keep only 00z & 12z; >48h delete all
import os
import shutil
import datetime
import glob
import json
import math
import sys
import re
import time
import random
import threading
import concurrent.futures
import urllib.request
import numpy as np
import xarray as xr
import cv2
import contourpy
import gzip
import struct
from pyproj import CRS, Transformer
import diagnostics as diag

os.environ["GDAL_NUM_THREADS"] = "ALL_CPUS"
os.environ.setdefault("TQDM_DISABLE", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

MODEL_NAME = "hrrr"
IS_HRRR = (MODEL_NAME == "hrrr")

EXTENDED_RUNS = {"00", "06", "12", "18"}
EXTENDED_MAX_HOUR = 48 if IS_HRRR else 84
STANDARD_MAX_HOUR = 18
PREFER_EXTENDED_RUNS = False
EXTENDED_LOOKBACK_HOURS = 7
NORMAL_LOOKBACK_HOURS = 3

POLL_SECONDS = int(os.environ.get("MESO_POLL_SEC", "20"))
STALL_TIMEOUT_MINUTES = int(os.environ.get("MESO_STALL_MIN", "40"))
GAP_SKIP_SECONDS = int(os.environ.get("MESO_GAP_SKIP_SEC", "600"))
DOWNLOAD_WORKERS = int(os.environ.get("MAX_WORKERS", "12"))
GZIP_LEVEL = 6
GZIP_THREADS = 4

CONFIG_FILE_PATH = os.path.join("config", "parametersHRRR.json")
DEFAULT_HF_BUCKET = os.environ.get("HF_BUCKET", "PhillyWeatherGuy/baroclinic-hrrr-data")
CLIM_HF_REPO = "PhillyWeatherGuy/baroclinic-climatology"
CLIM_CACHE_DIR = os.path.join("/tmp", "baroclinic_clim_cache")
RAW_STAGE_DIR = os.path.join("/tmp", f"{MODEL_NAME}_live_stage")

CONTOUR_COORD_SCALE = 1000
CONTOUR_FORMAT = "CTV2"
INT16_MAX = 32767

_IDX_CACHE = {}
_IDX_LOCK = threading.Lock()
_CFGRIB_LOCK = threading.Lock()
_CLIM_LOCK = threading.Lock()
CLIMATOLOGY_CACHE = {}
_NEWER_RUN_SEEN = {"yes": False}

# ---------------------------------------------------------------------------
# Native 3 km CONUS Lambert Conformal Grid (1799 x 1059, identical on HRRR & RRFS)
# ---------------------------------------------------------------------------
NX, NY, DX = 1799, 1059, 3000.0
LCC_CRS = CRS.from_proj4("+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +R=6371229 +units=m +no_defs")
_TO_LCC = Transformer.from_crs("EPSG:4326", LCC_CRS, always_xy=True)
_TO_LL = Transformer.from_crs(LCC_CRS, "EPSG:4326", always_xy=True)
X0, Y0 = _TO_LCC.transform(-122.719528, 21.138123)

_xs = X0 + np.arange(NX) * DX
_ys = Y0 + np.arange(NY) * DX
_blon, _blat = _TO_LL.transform(
    np.concatenate([_xs, _xs, np.full(NY, _xs[0]), np.full(NY, _xs[-1])]),
    np.concatenate([np.full(NX, _ys[0]), np.full(NX, _ys[-1]), _ys, _ys]),
)

NATIVE_GRID_META = {
    "projection": "lambert_conformal",
    "nx": NX, "ny": NY, "dx": DX, "dy": DX,
    "lat_1": 38.5, "lat_2": 38.5, "lat_0": 38.5, "lon_0": -97.5,
    "earth_radius": 6371229.0,
    "x0": float(X0), "y0": float(Y0),
    "row_order": "south_to_north",
    "bounds": {
        "west": float(_blon.min()), "east": float(_blon.max()),
        "south": float(_blat.min()), "north": float(_blat.max()),
    },
}

# Precomputed 2D lon/lat arrays for the exact native grid (south-to-north)
_X2D, _Y2D = np.meshgrid(_xs, _ys)
NATIVE_LONS, NATIVE_LATS = _TO_LL.transform(_X2D, _Y2D)
NATIVE_LONS = NATIVE_LONS.astype(np.float32)
NATIVE_LATS = NATIVE_LATS.astype(np.float32)


def forecast_steps_for_run(run_hour):
    max_h = EXTENDED_MAX_HOUR if str(run_hour).zfill(2) in EXTENDED_RUNS else STANDARD_MAX_HOUR
    return list(range(0, max_h + 1))


def build_chunk_plan(all_steps):
    """
    2 frames per chunk through F11 (6 chunks: [0,1]..[10,11]),
    then 3 frames per chunk from F12 onward; if the final tail has only 1 step,
    merge it into the preceding chunk (4 frames).
    """
    early = [s for s in all_steps if s <= 11]
    late = [s for s in all_steps if s >= 12]
    chunks = []
    for i in range(0, len(early), 2):
        chunks.append(early[i:i + 2])
    for i in range(0, len(late), 3):
        chunks.append(late[i:i + 3])
    if len(chunks) >= 2 and len(chunks[-1]) == 1:
        chunks[-2].extend(chunks[-1])
        chunks.pop()
    return chunks


def load_all_configs():
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f).get("parameters", {})


def get_interval_hours(param_config):
    if "interval_hours" in param_config:
        return int(param_config["interval_hours"])
    pid = param_config.get("id", "").lower()
    m = re.search(r"[-_]?(1|3|6|24|48)h(?:r)?$", pid)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# S3 URL helpers (HRRR vs RRFS)
# ---------------------------------------------------------------------------
def s3_file_url(target_date, chosen_run, file_type, step):
    if IS_HRRR:
        return (
            f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
            f"hrrr.{target_date}/conus/hrrr.t{chosen_run}z.wrf{file_type}f{step:02d}.grib2"
        )
    return (
        f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/"
        f"rrfs.{target_date}/{chosen_run}/rrfs.t{chosen_run}z.{file_type}.3km.f{step:03d}.conus.grib2"
    )


def required_file_types(param_configs):
    sfc_ft = "sfc" if IS_HRRR else "2dfld"
    prs_ft = "prs" if IS_HRRR else "prslev"
    fts = set()
    for cfg in param_configs.values():
        fts.add(cfg.get("file_type", sfc_ft))
        if cfg.get("derived") == "kuchera_snow":
            fts.add(prs_ft)
        if cfg.get("contour_source"):
            fts.add(cfg["contour_source"].get("file_type", sfc_ft))
        if cfg.get("ptype_sources"):
            fts.add(sfc_ft)
    return sorted(fts)


def step_idx_ready(target_date, chosen_run, step, file_types):
    for ft in file_types:
        idx_url = s3_file_url(target_date, chosen_run, ft, step) + ".idx"
        try:
            req = urllib.request.Request(idx_url, method="HEAD", headers={"User-Agent": f"BaroClinic-{MODEL_NAME.upper()}/2.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                if resp.status != 200:
                    return False
        except Exception:
            return False
    return True


def find_latest_started_run(now_utc, max_hours_back, extended_only=False):
    fts = ("sfc", "prs") if IS_HRRR else ("2dfld", "prslev")
    for hours_back in range(0, max_hours_back + 1):
        t_cand = now_utc - datetime.timedelta(hours=hours_back)
        cand_run = t_cand.strftime("%H")
        if extended_only and cand_run not in EXTENDED_RUNS:
            continue
        cand_date = t_cand.strftime("%Y%m%d")
        if step_idx_ready(cand_date, cand_run, 0, fts):
            return cand_date, cand_run
    return None


def newer_run_started(target_date, chosen_run):
    if _NEWER_RUN_SEEN["yes"]:
        return True
    fts = ("sfc", "prs") if IS_HRRR else ("2dfld", "prslev")
    t = datetime.datetime.strptime(f"{target_date}{chosen_run}", "%Y%m%d%H").replace(tzinfo=datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)
    t += datetime.timedelta(hours=1)
    while t <= now:
        if step_idx_ready(t.strftime("%Y%m%d"), t.strftime("%H"), 0, fts):
            _NEWER_RUN_SEEN["yes"] = True
            return True
        t += datetime.timedelta(hours=1)
    return False


def choose_run(custom_run, custom_date):
    if custom_run and custom_date:
        return str(custom_date), str(custom_run).zfill(2)
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    pick = None
    if PREFER_EXTENDED_RUNS:
        pick = find_latest_started_run(now_utc, EXTENDED_LOOKBACK_HOURS, extended_only=True)
    if pick is None:
        pick = find_latest_started_run(now_utc, NORMAL_LOOKBACK_HOURS)
    if pick is None:
        t_cand = now_utc - datetime.timedelta(hours=2)
        pick = (t_cand.strftime("%Y%m%d"), t_cand.strftime("%H"))
    return pick


# ---------------------------------------------------------------------------
# Native grid orientation + cached .idx byte-range downloads
# ---------------------------------------------------------------------------
def prepare_native_grid(raw_arr, lats, lons):
    lons = np.where(lons > 180.0, lons - 360.0, lons)
    if raw_arr.shape != (NY, NX) or lats.shape != (NY, NX):
        raise ValueError(f"Unexpected {MODEL_NAME.upper()} grid shape {raw_arr.shape}, expected {(NY, NX)}")
    if lats[0, 0] > lats[-1, 0]:
        raw_arr = raw_arr[::-1]
    return np.ascontiguousarray(raw_arr, dtype=np.float32)


def _fetch_idx_lines(target_date, chosen_run, file_type, step):
    key = (target_date, chosen_run, file_type, step)
    with _IDX_LOCK:
        if key in _IDX_CACHE:
            return _IDX_CACHE[key]
    idx_url = s3_file_url(target_date, chosen_run, file_type, step) + ".idx"
    req = urllib.request.Request(idx_url, headers={"User-Agent": f"BaroClinic-{MODEL_NAME.upper()}/2.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        lines = resp.read().decode("utf-8", errors="ignore").strip().splitlines()
    with _IDX_LOCK:
        _IDX_CACHE[key] = lines
    return lines


def _find_byte_range(lines, patterns, pick="first"):
    """Matches regex patterns in priority order; pick='first' or 'last'."""
    if isinstance(patterns, str):
        patterns = [patterns]
    for pat in patterns:
        rx = re.compile(pat)
        matched = []
        for i, line in enumerate(lines):
            if rx.search(line):
                parts = line.split(":")
                start_b = int(parts[1])
                end_b = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
                matched.append((start_b, end_b))
                if pick == "first":
                    break
        if matched:
            return matched[0] if pick == "first" else matched[-1]
    return None


def _download_single_field(target_date, chosen_run, file_type, step, patterns, pick, tmp_path):
    lines = _fetch_idx_lines(target_date, chosen_run, file_type, step)
    br = _find_byte_range(lines, patterns, pick=pick)
    if br is None:
        return None
    grib_url = s3_file_url(target_date, chosen_run, file_type, step)
    headers = {"Range": f"bytes={br[0]}-{br[1]}", "User-Agent": f"BaroClinic-{MODEL_NAME.upper()}/2.0"}
    try:
        req = urllib.request.Request(grib_url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_bytes = resp.read()
        with open(tmp_path, "wb") as f:
            f.write(raw_bytes)
        with _CFGRIB_LOCK:
            with xr.open_dataset(tmp_path, engine="cfgrib", backend_kwargs={"errors": "ignore", "indexpath": ""}) as ds:
                lats = ds["latitude"].values if "latitude" in ds.coords else ds["lat"].values
                lons = ds["longitude"].values if "longitude" in ds.coords else ds["lon"].values
                vname = list(ds.data_vars)[0]
                arr = np.squeeze(ds[vname].values)
        return prepare_native_grid(arr, lats, lons)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Hugging Face ERA5 Valid-Time Climatology (for z500_anom on native LCC grid)
# ---------------------------------------------------------------------------
def _bilinear_sample_global(field_global, lats_2d, lons_2d):
    """Bilinearly samples a global (H, W) regular lat/lon grid (90..-90, -180..180) onto LCC (lat, lon)."""
    H, W = field_global.shape
    la = np.linspace(90.0, -90.0, H, dtype=np.float64)
    lo = np.linspace(-180.0, 180.0, W, endpoint=False, dtype=np.float64)
    la_asc = la[::-1]
    fld = field_global[::-1].astype(np.float64)
    fld = np.concatenate([fld, fld[:, :1]], axis=1)
    lo_ext = np.append(lo, lo[0] + 360.0)
    lon_norm = ((lons_2d.astype(np.float64) + 180.0) % 360.0) - 180.0
    fi = np.interp(lats_2d.astype(np.float64), la_asc, np.arange(H))
    fj = np.interp(lon_norm, lo_ext, np.arange(W + 1))
    i0 = np.clip(np.floor(fi).astype(int), 0, H - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, W - 1)
    di, dj = fi - i0, fj - j0
    return (
        fld[i0, j0] * (1.0 - di) * (1.0 - dj)
        + fld[i0 + 1, j0] * di * (1.0 - dj)
        + fld[i0, j0 + 1] * (1.0 - di) * dj
        + fld[i0 + 1, j0 + 1] * di * dj
    ).astype(np.float32)


def _load_clim_month_npz(clim_key, month):
    cache_key = f"npz_{clim_key}_{month:02d}"
    with _CLIM_LOCK:
        if cache_key in CLIMATOLOGY_CACHE:
            return CLIMATOLOGY_CACHE[cache_key]
        os.makedirs(CLIM_CACHE_DIR, exist_ok=True)
        fname = f"era5_{clim_key}_clim_{month:02d}.npz"
        local_path = os.path.join(CLIM_CACHE_DIR, fname)
        if not os.path.exists(local_path):
            from huggingface_hub import hf_hub_download
            local_path = hf_hub_download(
                repo_id=CLIM_HF_REPO, filename=fname, repo_type="dataset", local_dir=CLIM_CACHE_DIR
            )
        with np.load(local_path) as zf:
            arr_data = zf["data"].astype(np.float32)
            if arr_data.ndim == 4 and arr_data.shape[0] <= 8 and arr_data.shape[1] >= 28:
                arr_data = np.transpose(arr_data, (1, 0, 2, 3))
            entry = {
                "data": arr_data,
                "doys": zf["doys"].astype(np.int32),
                "hours": zf["hours"].astype(np.int32),
            }
        CLIMATOLOGY_CACHE[cache_key] = entry
        return entry


def get_clim_on_lcc(clim_key, valid_dt):
    cache_key = f"lcc_{clim_key}_{valid_dt.strftime('%m%d%H')}"
    with _CLIM_LOCK:
        if cache_key in CLIMATOLOGY_CACHE:
            return CLIMATOLOGY_CACHE[cache_key]
    try:
        leap_doy = datetime.date(2020, valid_dt.month, valid_dt.day).timetuple().tm_yday
        entry = _load_clim_month_npz(clim_key, valid_dt.month)
        data, doys, hours = entry["data"], entry["doys"], entry["hours"]
        d_matches = np.where(doys == leap_doy)[0]
        d_idx = int(d_matches[0]) if len(d_matches) > 0 else 0
        if data.ndim == 3:
            g_global = data[d_idx]
        elif data.ndim == 4 and len(hours) <= 1:
            g_global = data[d_idx, (valid_dt.hour // 6) % data.shape[1]]
        else:
            hr = valid_dt.hour
            h_idx = int(np.argmin(np.abs(hours - hr)))
            if hours[h_idx] == hr:
                g_global = data[d_idx, h_idx]
            else:
                h0 = (hr // 6) * 6
                h1_dt = valid_dt + datetime.timedelta(hours=(h0 + 6 - hr))
                h0_idx = int(np.where(hours == h0)[0][0])
                g0 = data[d_idx, h0_idx]
                next_doy = datetime.date(2020, h1_dt.month, h1_dt.day).timetuple().tm_yday
                next_entry = _load_clim_month_npz(clim_key, h1_dt.month)
                nd_idx = int(np.where(next_entry["doys"] == next_doy)[0][0])
                h1_idx = int(np.where(next_entry["hours"] == h1_dt.hour)[0][0])
                g1 = next_entry["data"][nd_idx, h1_idx]
                w = (hr - h0) / 6.0
                g_global = (1.0 - w) * g0 + w * g1
        sampled = _bilinear_sample_global(g_global, NATIVE_LATS, NATIVE_LONS)
    except Exception as e:
        print(f"  ⚠️ HF climatology fallback ({e}); checking local hgt.mon.ltm.1991-2020.nc", flush=True)
        with xr.open_dataset("hgt.mon.ltm.1991-2020.nc", decode_times=False) as ds:
            t_idx = int(np.argsort(ds["time"].values)[valid_dt.month - 1])
            field = ds["hgt"].sel(level=500.0).isel(time=t_idx).values.astype(np.float64)
            la, lo = ds["lat"].values.astype(np.float64), ds["lon"].values.astype(np.float64)
        if la[0] > la[-1]:
            la, field = la[::-1], field[::-1]
        field = np.concatenate([field, field[:, :1]], axis=1)
        lo = np.append(lo, lo[0] + 360.0)
        lon_360 = np.mod(NATIVE_LONS.astype(np.float64), 360.0)
        fi = np.interp(NATIVE_LATS.astype(np.float64), la, np.arange(len(la)))
        fj = np.interp(lon_360, lo, np.arange(len(lo)))
        i0 = np.clip(np.floor(fi).astype(int), 0, len(la) - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, len(lo) - 2)
        di, dj = fi - i0, fj - j0
        sampled = (
            field[i0, j0] * (1 - di) * (1 - dj) + field[i0 + 1, j0] * di * (1 - dj)
            + field[i0, j0 + 1] * (1 - di) * dj + field[i0 + 1, j0 + 1] * di * dj
        ).astype(np.float32)

    with _CLIM_LOCK:
        CLIMATOLOGY_CACHE[cache_key] = sampled
    return sampled


# ---------------------------------------------------------------------------
# Normalization & CTV2 Vector Contours
# ---------------------------------------------------------------------------
def normalize_array(raw_arr, param_config):
    scaling = param_config.get("scaling", {})
    mode = scaling.get("mode", "linear")
    if mode == "piecewise" and "val_points" in scaling and "byte_points" in scaling:
        multiplier = scaling.get("unit_multiplier", 1.0)
        v = np.nan_to_num(raw_arr, nan=0.0) * multiplier
        return np.clip(np.rint(np.interp(v, scaling["val_points"], scaling["byte_points"])), 0, 255).astype(np.uint8)
    min_v = scaling.get("min_val", param_config.get("min_val", 0.0))
    max_v = scaling.get("max_val", param_config.get("max_val", 255.0))
    multiplier = scaling.get("unit_multiplier", 1.0)
    arr = np.array(raw_arr, dtype=np.float32, copy=True)
    if multiplier != 1.0:
        arr *= multiplier
    np.nan_to_num(arr, copy=False, nan=min_v)
    np.clip(arr, min_v, max_v, out=arr)
    arr -= min_v
    arr /= (max_v - min_v)
    arr *= 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _pack_level(cont_gen, level):
    pts_list, off_list = cont_gen.lines(level)
    pts, off = pts_list[0], off_list[0]
    if pts is None or off is None or len(off) < 2:
        return None
    off = off.astype(np.intp)
    lens = np.diff(off)
    starts = off[:-1]
    x = np.minimum(pts[:, 0], 180.0)
    seam = (np.maximum.reduceat(x, starts) < -179.99) | (np.minimum.reduceat(x, starts) > 179.99)
    q = np.empty((len(pts), 2), dtype=np.int32)
    q[:, 0] = np.rint(x * CONTOUR_COORD_SCALE)
    q[:, 1] = np.rint(pts[:, 1] * CONTOUR_COORD_SCALE)
    keep_line = ~seam
    if not keep_line.all():
        q = q[np.repeat(keep_line, lens)]
        lens = lens[keep_line]
    if len(lens) == 0:
        return None
    n = len(q)
    is_start = np.zeros(n, dtype=bool)
    is_start[np.cumsum(lens) - lens] = True
    if n > 1:
        is_start[1:] |= (np.abs(np.diff(q, axis=0)) > INT16_MAX).any(axis=1)
    seg_starts = np.flatnonzero(is_start)
    seg_lens = np.diff(np.append(seg_starts, n))
    keep_seg = seg_lens >= 2
    if not keep_seg.all():
        q = q[np.repeat(keep_seg, seg_lens)]
        seg_lens = seg_lens[keep_seg]
        seg_starts = np.cumsum(seg_lens) - seg_lens
        if len(seg_lens) == 0:
            return None
        is_start = np.zeros(len(q), dtype=bool)
        is_start[seg_starts] = True
    deltas = np.diff(q, axis=0)
    inner = ~is_start[1:]
    return b"".join((
        struct.pack("<I", len(seg_lens)),
        seg_lens.astype("<u4").tobytes(),
        q[seg_starts, 0].astype("<i4").tobytes(),
        q[seg_starts, 1].astype("<i4").tobytes(),
        deltas[inner, 0].astype("<i2").tobytes(),
        deltas[inner, 1].astype("<i2").tobytes(),
    ))


def _level_style(level, contours_config):
    name = str(level)
    unit = None
    for c_def in contours_config:
        if c_def.get("dynamic") and c_def.get("unit") in {"dam", "mb", "hPa"}:
            unit = c_def.get("unit")
            name = str(int(level)) if float(level).is_integer() else str(level)
            break
    match = next((c for c in contours_config if c.get("dynamic") or c.get("target") == level), {})
    return {
        "name": name,
        "unit": unit or match.get("unit", ""),
        "color": match.get("color", "#000000"),
        "width": match.get("width", 1.6),
        "opacity": match.get("opacity", 0.9),
    }


def extract_contour_levels(raw_arr, contours_config=None, contour_settings=None):
    if not contours_config:
        return []
    try:
        contour_settings = contour_settings or {}
        stride = max(1, int(contour_settings.get("coarsen_stride", 2)))
        blur_kernel = tuple(contour_settings.get("blur_kernel", (7, 7)))
        blur_sigma = float(contour_settings.get("blur_sigma", 2.0))
        working_arr = np.nan_to_num(raw_arr, nan=0.0).astype(np.float32)
        smoothed = cv2.GaussianBlur(working_arr, blur_kernel, blur_sigma, borderType=cv2.BORDER_REPLICATE)
        cont_gen = contourpy.contour_generator(
            x=NATIVE_LONS[::stride, ::stride],
            y=NATIVE_LATS[::stride, ::stride],
            z=smoothed[::stride, ::stride],
            line_type=contourpy.LineType.ChunkCombinedOffset,
        )
        explicit_levels = []
        for c_def in contours_config:
            if c_def.get("dynamic"):
                interval = float(c_def.get("interval", 6.0))
                valid_mask = np.isfinite(working_arr) & (working_arr > 0)
                if not np.any(valid_mask):
                    explicit_levels = []
                    break
                vals = working_arr[valid_mask]
                dmin, dmax = float(np.nanmin(vals)), float(np.nanmax(vals))
                if np.isfinite(dmin) and np.isfinite(dmax) and dmax > dmin:
                    if "start" in c_def:
                        min_start = float(c_def["start"])
                        if dmax >= min_start:
                            end = math.floor(dmax / interval) * interval + (interval * 0.5)
                            explicit_levels = [float(v) for v in np.arange(min_start, end, interval) if v <= dmax]
                    else:
                        start = math.ceil(dmin / interval) * interval
                        end = math.floor(dmax / interval) * interval
                        explicit_levels = [float(v) for v in np.arange(start, end + (interval * 0.5), interval)]
                break
            if "target" in c_def:
                explicit_levels.append(float(c_def["target"]))
        if not explicit_levels:
            return []
        levels = []
        for tv in sorted(set(explicit_levels)):
            payload = _pack_level(cont_gen, tv)
            if payload is not None:
                levels.append({"props": _level_style(tv, contours_config), "payload": payload})
        return levels
    except Exception as e:
        print(f"  ⚠️ Contour extraction error: {e}", flush=True)
        return []


def pack_step(levels):
    return {"blob": b"".join(l["payload"] for l in levels), "props": [l["props"] for l in levels]}


def assemble_contour_file(steps):
    parts = [CONTOUR_FORMAT.encode("ascii"), struct.pack("<I", len(steps))]
    for step in sorted(steps):
        entry = steps[step]
        parts.append(struct.pack("<III", int(step), len(entry["props"]), len(entry["blob"])))
        parts.append(entry["blob"])
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Deduplicated Per-Hour Field Collector & Downloader
# ---------------------------------------------------------------------------
def collect_needed_fields(param_configs, step):
    """Returns deduplicated list of (token, file_type, patterns, pick) needed for this hour."""
    sfc_ft = "sfc" if IS_HRRR else "2dfld"
    prs_ft = "prs" if IS_HRRR else "prslev"
    specs = {}

    def add(tok, ft, patterns, pick="first"):
        if tok not in specs:
            specs[tok] = (tok, ft, patterns, pick)

    for pid, cfg in param_configs.items():
        derived = cfg.get("derived")
        if pid == "2t":
            add("t2m", sfc_ft, [r":TMP:2 m above ground:"])
        elif pid == "2d":
            add("d2m", sfc_ft, [r":DPT:2 m above ground:"])
        elif derived == "feels_like":
            add("t2m", sfc_ft, [r":TMP:2 m above ground:"])
            add("d2m", sfc_ft, [r":DPT:2 m above ground:"])
            add("u10", sfc_ft, [r":UGRD:10 m above ground:"])
            add("v10", sfc_ft, [r":VGRD:10 m above ground:"])
        elif pid == "cape":
            add("cape", sfc_ft, [r":CAPE:surface:"])
        elif pid == "refc":
            add("refc", sfc_ft, [r":REFC:entire atmosphere"])
            add("crain", sfc_ft, [r":CRAIN:surface:"])
            add("cfrzr", sfc_ft, [r":CFRZR:surface:"])
            add("cicep", sfc_ft, [r":CICEP:surface:"])
            add("csnow", sfc_ft, [r":CSNOW:surface:"])
        elif derived == "ir_bt":
            if IS_HRRR:
                add("ir_bt", sfc_ft, [r":SBT124:top of atmosphere:", r":BRTEMP:top of atmosphere:"])
            else:
                add("ir_bt", sfc_ft, [r":SBTA1613:top of atmosphere:", r":BRTEMP:top of atmosphere:", r":SBT124:top of atmosphere:"])
        elif pid == "pwat":
            add("pwat", sfc_ft, [r":PWAT:"])
        elif pid == "w10":
            add("u10", sfc_ft, [r":UGRD:10 m above ground:"])
            add("v10", sfc_ft, [r":VGRD:10 m above ground:"])
            if IS_HRRR:
                add("mslp", sfc_ft, [r":MSLMA:mean sea level:", r":PRMSL:mean sea level:"])
            else:
                add("mslp", sfc_ft, [r":MSLET:mean sea level:", r":PRMSL:mean sea level:"])
        elif pid in ("gust10", "max_gust10"):
            add("gust", sfc_ft, [r":GUST:surface:"])
        elif pid.startswith("tp"):
            if step > 0:
                add("apcp_tot", sfc_ft, [rf":APCP:surface:0-{step} hour acc", r":APCP:surface:0-\d+ hour acc", r":APCP:surface:"], pick="last")
        elif derived == "asnow_weasd":
            # Exact GFS method: instantaneous snowpack WEASD (never acc), baselined at F00
            add("weasd", sfc_ft, [r":WEASD:surface:(?:anl|\d+ hour fcst):", r":WEASD:surface:"])
        elif derived == "kuchera_snow":
            add("weasd", sfc_ft, [r":WEASD:surface:(?:anl|\d+ hour fcst):", r":WEASD:surface:"])
            if step > 0:
                for l in (1000, 925, 850, 700, 600, 500):
                    add(f"tmp_{l}", prs_ft, [rf":TMP:{l} mb:"])
        elif derived == "fzra":
            if step > 0:
                if IS_HRRR:
                    add("frozr_tot", sfc_ft, [rf":FROZR:surface:0-{step} hour acc", rf":FRZR:surface:0-{step} hour acc", r":FROZR:surface:0-\d+ hour acc", r":FRZR:surface:0-\d+ hour acc"], pick="last")
                else:
                    add("frozr_tot", sfc_ft, [rf":FRZR:surface:0-{step} hour acc", rf":FROZR:surface:0-{step} hour acc", r":FRZR:surface:0-\d+ hour acc", r":FROZR:surface:0-\d+ hour acc"], pick="last")
                add("apcp_tot", sfc_ft, [rf":APCP:surface:0-{step} hour acc", r":APCP:surface:0-\d+ hour acc", r":APCP:surface:"], pick="last")
                add("cfrzr", sfc_ft, [r":CFRZR:surface:"])
        elif pid in ("t925", "t850", "t700"):
            l = int(cfg["levelist"])
            add(f"tmp_{l}", prs_ft, [rf":TMP:{l} mb:"])
        elif pid.startswith("rh"):
            l = int(cfg["levelist"])
            add(f"rh_{l}", prs_ft, [rf":RH:{l} mb:"])
        elif derived == "rel_vort":
            l = int(cfg["levelist"])
            add(f"absv_{l}", prs_ft, [rf":ABSV:{l} mb:"])
            if cfg.get("contour_source"):
                add(f"hgt_{l}", prs_ft, [rf":HGT:{l} mb:"])
        elif pid == "z500_anom":
            add("hgt_500", prs_ft, [r":HGT:500 mb:"])
        elif pid in ("w250", "w300", "w500", "w700", "w850", "w925"):
            l = int(cfg["levelist"])
            add(f"u_{l}", prs_ft, [rf":UGRD:{l} mb:"])
            add(f"v_{l}", prs_ft, [rf":VGRD:{l} mb:"])
            if cfg.get("contour_source"):
                add(f"hgt_{l}", prs_ft, [rf":HGT:{l} mb:"])
        elif derived == "omega":
            l = int(cfg["levelist"])
            if IS_HRRR:
                add(f"vvel_{l}", prs_ft, [rf":VVEL:{l} mb:"])
            else:
                add(f"vvel_{l}", prs_ft, [rf":VVEL:{l} mb:"])
                add(f"dzdt_{l}", prs_ft, [rf":DZDT:{l} mb:"])
                add(f"tmp_{l}", prs_ft, [rf":TMP:{l} mb:"])
        elif derived == "temp_adv_fronto":
            l = int(cfg["levelist"])
            add(f"tmp_{l}", prs_ft, [rf":TMP:{l} mb:"])
            add(f"u_{l}", prs_ft, [rf":UGRD:{l} mb:"])
            add(f"v_{l}", prs_ft, [rf":VGRD:{l} mb:"])

    return list(specs.values())


def download_hour_fields(target_date, chosen_run, step, field_specs):
    os.makedirs(RAW_STAGE_DIR, exist_ok=True)
    fcache = {}

    def _job(spec):
        tok, ft, patterns, pick = spec
        tmp = os.path.join(RAW_STAGE_DIR, f"{MODEL_NAME}_{os.getpid()}_{step:03d}_{tok}.grib2")
        for attempt in range(3):
            try:
                arr = _download_single_field(target_date, chosen_run, ft, step, patterns, pick, tmp)
                if arr is not None:
                    return tok, arr
                # Pattern genuinely absent (e.g. FRZR on RRFS or VVEL on RRFS) -> don't stall
                return tok, None
            except Exception as e:
                if attempt == 2:
                    print(f"  ⚠️ Download failed F{step:02d} {tok}: {e}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        return tok, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        for tok, arr in ex.map(_job, field_specs):
            if arr is not None:
                fcache[tok] = arr
    return fcache


# ---------------------------------------------------------------------------
# Hugging Face Storage Bucket Upload & Two-Tier Retention Pruner
# ---------------------------------------------------------------------------
_BUCKET_READY = False


def _ensure_bucket(api, bucket_id):
    global _BUCKET_READY
    if _BUCKET_READY:
        return
    try:
        api.create_bucket(bucket_id, exist_ok=True)
    except Exception:
        pass
    _BUCKET_READY = True


def upload_folder_to_bucket(stage_dir, bucket_id=DEFAULT_HF_BUCKET, label="chunk"):
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print(f"  ⚠️ HF_TOKEN not set; skipping bucket upload ({label})", flush=True)
        return True

    from huggingface_hub import HfApi
    api = HfApi(token=hf_token)
    _ensure_bucket(api, bucket_id)

    all_files = sorted(
        f for f in os.listdir(stage_dir)
        if os.path.isfile(os.path.join(stage_dir, f)) and os.path.getsize(os.path.join(stage_dir, f)) >= 20
    )
    if not all_files:
        return True

    # Upload binary payloads BEFORE manifests/contour JSON pointers so pointers never dangle
    bin_files = [(os.path.join(stage_dir, f), f) for f in all_files if not f.endswith(".json")]
    json_files = [(os.path.join(stage_dir, f), f) for f in all_files if f.endswith(".json")]

    for phase_name, batch in (("binaries", bin_files), ("manifests", json_files)):
        if not batch:
            continue
        for attempt in range(6):
            try:
                api.batch_bucket_files(bucket_id, add=batch)
                break
            except Exception as e:
                wait = min(45.0, (2 ** attempt) * 2.0 + random.uniform(0.5, 2.5))
                print(f"  ⚠️ Bucket upload retry {attempt + 1}/6 ({label}/{phase_name}): {e} (wait {wait:.1f}s)", flush=True)
                time.sleep(wait)
        else:
            print(f"  ❌ Bucket upload failed after retries ({label}/{phase_name})", flush=True)
            return False

    print(f"  ✅ Bucket uploaded {len(all_files)} files to hf://buckets/{bucket_id} ({label})", flush=True)
    return True


def prune_old_bucket_runs(bucket_id=DEFAULT_HF_BUCKET):
    """
    Two-tier retention policy to keep mesoscale bucket storage compact:
      - <= 24 hours old: keep ALL cycles
      - 24 to 48 hours old: keep ONLY 00z and 12z cycles (delete 01z-11z, 13z-23z)
      - > 48 hours old: delete ALL dated files
    Never deletes undated live pointers (e.g. hrrr_2t_manifest.json, hrrr_z500_contours.json).
    """
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        return
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    print(f"\n🧹 Pruning bucket {bucket_id} (keep <=24h all, 24-48h 00z/12z only, delete >48h)...", flush=True)
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        to_delete = []
        pat = re.compile(r"_(\d{8})_(\d{2})z_")
        for item in api.list_bucket_tree(bucket_id, recursive=True):
            if getattr(item, "type", "file") != "file":
                continue
            path = item.path
            m = pat.search(path)
            if not m:
                continue
            d_str, h_str = m.group(1), m.group(2)
            try:
                run_dt = datetime.datetime(
                    int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8]), int(h_str), 0, tzinfo=datetime.timezone.utc
                )
            except ValueError:
                continue
            age_h = (now_utc - run_dt).total_seconds() / 3600.0
            if age_h > 48.0:
                to_delete.append(path)
            elif age_h > 24.0 and h_str not in ("00", "12"):
                to_delete.append(path)

        if not to_delete:
            print("  ✨ No expired bucket files to prune.", flush=True)
            return

        print(f"  🗑️ Deleting {len(to_delete)} expired files from bucket {bucket_id}...", flush=True)
        for i in range(0, len(to_delete), 200):
            api.batch_bucket_files(bucket_id, delete=to_delete[i:i + 200])
        print("  ✅ Bucket pruning complete (storage reclaimed immediately)!", flush=True)
    except Exception as e:
        print(f"  ⚠️ Bucket prune error: {e}", flush=True)


# ---------------------------------------------------------------------------
# Live Hour-by-Hour + Variable Chunked Engine
# ---------------------------------------------------------------------------
def run_live_batch(param_keys, custom_run=None, custom_date=None, batch_label="batch", run_prune=False):
    all_cfg = load_all_configs()
    configs = {k: all_cfg[k] for k in param_keys if k in all_cfg}
    if not configs:
        print(f"❌ No valid parameters in {param_keys}", flush=True)
        return

    target_date, chosen_run = choose_run(custom_run, custom_date)
    all_steps = forecast_steps_for_run(chosen_run)
    chunk_plan = build_chunk_plan(all_steps)
    init_dt = datetime.datetime.strptime(f"{target_date}{chosen_run}", "%Y%m%d%H").replace(tzinfo=datetime.timezone.utc)
    init_time_iso = init_dt.strftime("%Y-%m-%dT%H:00:00Z")
    req_fts = required_file_types(configs)

    print(
        f"🚀 [{batch_label}] {MODEL_NAME.upper()} live bucket pipeline | {target_date} {chosen_run}z | "
        f"{len(configs)} params | {len(all_steps)} steps -> {len(chunk_plan)} chunks "
        f"(2f thru F11, 3f after) | bucket={DEFAULT_HF_BUCKET}",
        flush=True,
    )

    shutil.rmtree(RAW_STAGE_DIR, ignore_errors=True)
    os.makedirs(RAW_STAGE_DIR, exist_ok=True)
    raw_seq_dir = os.path.join(RAW_STAGE_DIR, "seq")
    os.makedirs(raw_seq_dir, exist_ok=True)

    # State per parameter
    ready_frames = {pid: {} for pid in configs}      # pid -> {step: uint8}
    ready_ptype = {pid: {} for pid in configs}       # pid -> {step: uint8}
    contour_steps = {pid: {} for pid in configs}     # pid -> {step: packed}
    sealed_chunks = {pid: [] for pid in configs}     # pid -> [chunk_manifest, ...]

    # Sequential accumulators (strict chronological frontier)
    need_apcp_seq = any(p.startswith("tp") or configs[p].get("derived") == "fzra" for p in configs)
    need_weasd_seq = any(configs[p].get("derived") in ("asnow_weasd", "kuchera_snow") for p in configs)
    need_kuchera = any(configs[p].get("derived") == "kuchera_snow" for p in configs)
    need_fzra = any(configs[p].get("derived") == "fzra" for p in configs)
    need_max_gust = "max_gust10" in configs

    seq_frontier_idx = 0
    seq_state = {
        "prev_weasd": None,
        "cum_weasd_mm": None,
        "cum_kuchera_in": None,
        "prev_apcp_mm": None,
        "cum_apcp_mm": None,
        "cum_fzra_in": None,
        "run_max_gust": None,
        "hist_weasd": {},    # step -> float32 mm
        "hist_kuchera": {},  # step -> float32 in
        "hist_apcp": {},     # step -> float32 mm
        "hist_fzra": {},     # step -> float32 in
    }

    processed_steps = set()
    skipped_steps = set()
    later_seen_since = {}
    next_chunk_to_seal = 0
    last_progress = time.monotonic()
    last_heartbeat = 0.0
    t_start = time.perf_counter()

    def _save_seq_raw(step, key, arr):
        np.save(os.path.join(raw_seq_dir, f"s{step:03d}_{key}.npy"), arr.astype(np.float32))

    def _load_seq_raw(step, key):
        p = os.path.join(raw_seq_dir, f"s{step:03d}_{key}.npy")
        if not os.path.exists(p):
            return None
        arr = np.load(p)
        try:
            os.remove(p)
        except Exception:
            pass
        return arr

    def _advance_sequential_frontier():
        nonlocal seq_frontier_idx
        while seq_frontier_idx < len(all_steps):
            s = all_steps[seq_frontier_idx]
            if s in skipped_steps:
                seq_frontier_idx += 1
                continue
            if s not in processed_steps:
                break

            # --- 1. APCP (tp, tp_1h, tp_3h, tp_6h, tp_24h) ---
            apcp_inc_mm = None
            if need_apcp_seq:
                if s == 0:
                    cur_apcp = np.zeros((NY, NX), dtype=np.float32)
                    apcp_inc_mm = cur_apcp
                    seq_state["prev_apcp_mm"] = cur_apcp
                    seq_state["cum_apcp_mm"] = cur_apcp.copy()
                else:
                    raw_apcp = _load_seq_raw(s, "apcp_tot")
                    if raw_apcp is None:
                        raw_apcp = seq_state["prev_apcp_mm"] if seq_state["prev_apcp_mm"] is not None else np.zeros((NY, NX), dtype=np.float32)
                    prev_a = seq_state["prev_apcp_mm"] if seq_state["prev_apcp_mm"] is not None else np.zeros((NY, NX), dtype=np.float32)
                    apcp_inc_mm = np.maximum(0.0, raw_apcp - prev_a)
                    seq_state["prev_apcp_mm"] = raw_apcp
                    seq_state["cum_apcp_mm"] = (seq_state["cum_apcp_mm"] if seq_state["cum_apcp_mm"] is not None else np.zeros((NY, NX), dtype=np.float32)) + apcp_inc_mm

                seq_state["hist_apcp"][s] = seq_state["cum_apcp_mm"].copy()
                for pid in ("tp", "tp_1h", "tp_3h", "tp_6h", "tp_24h"):
                    if pid not in configs:
                        continue
                    iv = get_interval_hours(configs[pid])
                    if iv is None:
                        val = seq_state["cum_apcp_mm"]
                    else:
                        cands = [st for st in seq_state["hist_apcp"] if st <= s - iv]
                        base = seq_state["hist_apcp"][max(cands)] if cands else 0.0
                        val = np.maximum(0.0, seq_state["cum_apcp_mm"] - base)
                    ready_frames[pid][s] = normalize_array(val, configs[pid])

                # Retain 26h of APCP history (covers tp_24h)
                for old_s in [st for st in list(seq_state["hist_apcp"]) if st < s - 26]:
                    del seq_state["hist_apcp"][old_s]

            # --- 2. GFS-style WEASD positive SWE increments (asnow* & kuchera*) ---
            if need_weasd_seq:
                cur_w = _load_seq_raw(s, "weasd")
                if cur_w is None:
                    cur_w = seq_state["prev_weasd"] if seq_state["prev_weasd"] is not None else np.zeros((NY, NX), dtype=np.float32)
                if seq_state["prev_weasd"] is None:
                    # F00 baseline: existing snowpack is NOT counted as new snowfall
                    inc_weasd_mm = np.zeros((NY, NX), dtype=np.float32)
                    seq_state["cum_weasd_mm"] = np.zeros((NY, NX), dtype=np.float32)
                    seq_state["cum_kuchera_in"] = np.zeros((NY, NX), dtype=np.float32)
                else:
                    inc_weasd_mm = np.maximum(0.0, cur_w - seq_state["prev_weasd"])
                    seq_state["cum_weasd_mm"] = seq_state["cum_weasd_mm"] + inc_weasd_mm
                seq_state["prev_weasd"] = cur_w

                seq_state["hist_weasd"][s] = seq_state["cum_weasd_mm"].copy()
                for pid in ("asnow", "asnow_1h", "asnow_3h", "asnow_6h", "asnow_24h", "asnow_48h"):
                    if pid not in configs:
                        continue
                    iv = get_interval_hours(configs[pid])
                    if iv is None:
                        val = seq_state["cum_weasd_mm"]
                    else:
                        cands = [st for st in seq_state["hist_weasd"] if st <= s - iv]
                        base = seq_state["hist_weasd"][max(cands)] if cands else 0.0
                        val = np.maximum(0.0, seq_state["cum_weasd_mm"] - base)
                    ready_frames[pid][s] = normalize_array(val, configs[pid])

                if need_kuchera:
                    slr = _load_seq_raw(s, "kuchera_slr")
                    if s > 0:
                        if slr is None:
                            slr = np.full((NY, NX), 10.0, dtype=np.float32)
                        seq_state["cum_kuchera_in"] = seq_state["cum_kuchera_in"] + (inc_weasd_mm * 0.0393701) * slr
                    seq_state["hist_kuchera"][s] = seq_state["cum_kuchera_in"].copy()
                    for pid in ("kuchera", "kuchera_6h", "kuchera_24h", "kuchera_48h"):
                        if pid not in configs:
                            continue
                        iv = get_interval_hours(configs[pid])
                        if iv is None:
                            val = seq_state["cum_kuchera_in"]
                        else:
                            cands = [st for st in seq_state["hist_kuchera"] if st <= s - iv]
                            base = seq_state["hist_kuchera"][max(cands)] if cands else 0.0
                            val = np.maximum(0.0, seq_state["cum_kuchera_in"] - base)
                        ready_frames[pid][s] = normalize_array(val, configs[pid])

                for old_s in [st for st in list(seq_state["hist_weasd"]) if st < s - 50]:
                    del seq_state["hist_weasd"][old_s]
                for old_s in [st for st in list(seq_state["hist_kuchera"]) if st < s - 50]:
                    del seq_state["hist_kuchera"][old_s]

            # --- 3. Freezing Rain (native FROZR/FRZR with APCP*CFRZR fallback) ---
            if need_fzra:
                if s == 0:
                    seq_state["cum_fzra_in"] = np.zeros((NY, NX), dtype=np.float32)
                else:
                    native_frozr_mm = _load_seq_raw(s, "frozr_tot")
                    cfrzr = _load_seq_raw(s, "cfrzr")
                    if native_frozr_mm is not None:
                        cur_fz_in = np.maximum(0.0, native_frozr_mm) * 0.0393701
                        seq_state["cum_fzra_in"] = np.maximum(
                            seq_state["cum_fzra_in"] if seq_state["cum_fzra_in"] is not None else cur_fz_in,
                            cur_fz_in,
                        )
                    else:
                        mask = (cfrzr > 0.5).astype(np.float32) if cfrzr is not None else np.zeros((NY, NX), dtype=np.float32)
                        inc_mm = apcp_inc_mm if apcp_inc_mm is not None else np.zeros((NY, NX), dtype=np.float32)
                        seq_state["cum_fzra_in"] = (
                            seq_state["cum_fzra_in"] if seq_state["cum_fzra_in"] is not None else np.zeros((NY, NX), dtype=np.float32)
                        ) + (inc_mm * 0.0393701) * mask

                seq_state["hist_fzra"][s] = seq_state["cum_fzra_in"].copy()
                for pid in ("fzra", "fzra_6h", "fzra_24h", "fzra_48h"):
                    if pid not in configs:
                        continue
                    iv = get_interval_hours(configs[pid])
                    if iv is None:
                        val = seq_state["cum_fzra_in"]
                    else:
                        cands = [st for st in seq_state["hist_fzra"] if st <= s - iv]
                        base = seq_state["hist_fzra"][max(cands)] if cands else 0.0
                        val = np.maximum(0.0, seq_state["cum_fzra_in"] - base)
                    ready_frames[pid][s] = normalize_array(val, configs[pid])

                for old_s in [st for st in list(seq_state["hist_fzra"]) if st < s - 50]:
                    del seq_state["hist_fzra"][old_s]

            # --- 4. Running Max 10m Gust ---
            if need_max_gust:
                cur_g = _load_seq_raw(s, "gust")
                if cur_g is not None:
                    if seq_state["run_max_gust"] is None:
                        seq_state["run_max_gust"] = cur_g.copy()
                    else:
                        seq_state["run_max_gust"] = np.maximum(seq_state["run_max_gust"], cur_g)
                if seq_state["run_max_gust"] is not None:
                    ready_frames["max_gust10"][s] = normalize_array(seq_state["run_max_gust"], configs["max_gust10"])

            seq_frontier_idx += 1

    def _process_one_hour(step):
        t_h = time.perf_counter()
        specs = collect_needed_fields(configs, step)
        fcache = download_hour_fields(target_date, chosen_run, step, specs)
        if not fcache:
            return False

        valid_dt = init_dt + datetime.timedelta(hours=step)

        # Save sequential raw inputs to /tmp for strict chronological frontier
        if need_apcp_seq and step > 0 and "apcp_tot" in fcache:
            _save_seq_raw(step, "apcp_tot", fcache["apcp_tot"])
        if need_weasd_seq and "weasd" in fcache:
            _save_seq_raw(step, "weasd", fcache["weasd"])
        if need_kuchera and step > 0:
            t_dict = {l: fcache[f"tmp_{l}"] for l in (1000, 925, 850, 700, 600, 500) if f"tmp_{l}" in fcache}
            if t_dict:
                _save_seq_raw(step, "kuchera_slr", diag.compute_kuchera_slr(t_dict))
        if need_fzra and step > 0:
            if "frozr_tot" in fcache:
                _save_seq_raw(step, "frozr_tot", fcache["frozr_tot"])
            if "cfrzr" in fcache:
                _save_seq_raw(step, "cfrzr", fcache["cfrzr"])
        if need_max_gust and "gust" in fcache:
            _save_seq_raw(step, "gust", fcache["gust"])

        # Compute all independent (non-sequential) parameters immediately
        for pid, cfg in configs.items():
            derived = cfg.get("derived")
            if pid.startswith("tp") or derived in ("asnow_weasd", "kuchera_snow", "fzra") or pid == "max_gust10":
                continue

            if pid == "2t" and "t2m" in fcache:
                arr = fcache["t2m"]
                ready_frames[pid][step] = normalize_array(arr, cfg)
                c_lvls = extract_contour_levels(arr, cfg.get("contours"), cfg.get("contours_settings"))
                if c_lvls:
                    contour_steps[pid][step] = pack_step(c_lvls)
            elif pid == "2d" and "d2m" in fcache:
                ready_frames[pid][step] = normalize_array(fcache["d2m"], cfg)
            elif derived == "feels_like" and all(k in fcache for k in ("t2m", "d2m", "u10", "v10")):
                app_k = diag.compute_apparent_temperature_k(fcache["t2m"], fcache["d2m"], fcache["u10"], fcache["v10"])
                ready_frames[pid][step] = normalize_array(app_k, cfg)
            elif pid == "cape" and "cape" in fcache:
                ready_frames[pid][step] = normalize_array(fcache["cape"], cfg)
            elif pid == "refc" and "refc" in fcache:
                ready_frames[pid][step] = normalize_array(fcache["refc"], cfg)
                pt = np.zeros((NY, NX), dtype=np.uint8)
                if "crain" in fcache: pt[fcache["crain"] > 0.5] = 1
                if "cfrzr" in fcache: pt[fcache["cfrzr"] > 0.5] = 3
                if "csnow" in fcache: pt[fcache["csnow"] > 0.5] = 5
                if "cicep" in fcache: pt[fcache["cicep"] > 0.5] = 7
                ready_ptype[pid][step] = pt
            elif derived == "ir_bt" and "ir_bt" in fcache:
                ir = fcache["ir_bt"]
                # Convert Kelvin -> Celsius if raw values are in Kelvin
                if float(np.nanmedian(ir)) > 100.0:
                    ir = ir - 273.15
                ready_frames[pid][step] = normalize_array(ir, cfg)
            elif pid == "pwat" and "pwat" in fcache:
                ready_frames[pid][step] = normalize_array(fcache["pwat"], cfg)
            elif pid == "w10" and "u10" in fcache and "v10" in fcache:
                spd = np.hypot(fcache["u10"], fcache["v10"])
                ready_frames[pid][step] = normalize_array(spd, cfg)
                if "mslp" in fcache and cfg.get("contours"):
                    c_lvls = extract_contour_levels(fcache["mslp"] / 100.0, cfg.get("contours"), cfg.get("contours_settings"))
                    if c_lvls:
                        contour_steps[pid][step] = pack_step(c_lvls)
            elif pid == "gust10" and "gust" in fcache:
                ready_frames[pid][step] = normalize_array(fcache["gust"], cfg)
            elif pid in ("t925", "t850", "t700"):
                l = int(cfg["levelist"])
                if f"tmp_{l}" in fcache:
                    ready_frames[pid][step] = normalize_array(fcache[f"tmp_{l}"], cfg)
            elif pid.startswith("rh"):
                l = int(cfg["levelist"])
                if f"rh_{l}" in fcache:
                    ready_frames[pid][step] = normalize_array(fcache[f"rh_{l}"], cfg)
            elif derived == "rel_vort":
                l = int(cfg["levelist"])
                if f"absv_{l}" in fcache:
                    rv = diag.compute_relative_vorticity_from_absv(fcache[f"absv_{l}"], NATIVE_LATS)
                    ready_frames[pid][step] = normalize_array(rv, cfg)
                if cfg.get("contour_source") and f"hgt_{l}" in fcache:
                    c_lvls = extract_contour_levels(fcache[f"hgt_{l}"] / 10.0, cfg.get("contours"), cfg.get("contours_settings"))
                    if c_lvls:
                        contour_steps[pid][step] = pack_step(c_lvls)
            elif pid == "z500_anom" and "hgt_500" in fcache:
                clim = get_clim_on_lcc("z500", valid_dt)
                ready_frames[pid][step] = normalize_array(fcache["hgt_500"] - clim, cfg)
            elif pid in ("w250", "w300", "w500", "w700", "w850", "w925"):
                l = int(cfg["levelist"])
                if f"u_{l}" in fcache and f"v_{l}" in fcache:
                    spd = np.hypot(fcache[f"u_{l}"], fcache[f"v_{l}"])
                    ready_frames[pid][step] = normalize_array(spd, cfg)
                if cfg.get("contour_source") and f"hgt_{l}" in fcache:
                    c_lvls = extract_contour_levels(fcache[f"hgt_{l}"] / 10.0, cfg.get("contours"), cfg.get("contours_settings"))
                    if c_lvls:
                        contour_steps[pid][step] = pack_step(c_lvls)
            elif derived == "omega":
                l = int(cfg["levelist"])
                if f"vvel_{l}" in fcache:
                    ready_frames[pid][step] = normalize_array(fcache[f"vvel_{l}"], cfg)
                elif f"dzdt_{l}" in fcache and f"tmp_{l}" in fcache:
                    omega_pa_s = diag.dzdt_to_omega_pa_s(fcache[f"dzdt_{l}"], fcache[f"tmp_{l}"], l)
                    ready_frames[pid][step] = normalize_array(omega_pa_s, cfg)
            elif derived == "temp_adv_fronto":
                l = int(cfg["levelist"])
                if all(f"{k}_{l}" in fcache for k in ("tmp", "u", "v")):
                    adv, fronto = diag.compute_temp_advection_and_frontogenesis_lcc(
                        fcache[f"tmp_{l}"], fcache[f"u_{l}"], fcache[f"v_{l}"], dx_m=DX, dy_m=DX, sigma=4.0
                    )
                    ready_frames[pid][step] = normalize_array(adv, cfg)
                    c_lvls = extract_contour_levels(fronto, cfg.get("contours"), cfg.get("contours_settings"))
                    if c_lvls:
                        contour_steps[pid][step] = pack_step(c_lvls)

        processed_steps.add(step)
        _advance_sequential_frontier()
        print(
            f"  ⚡ [{batch_label}] F{step:02d} done ({len(fcache)}/{len(specs)} fields, {time.perf_counter() - t_h:.1f}s) | "
            f"{len(processed_steps)}/{len(all_steps)} hrs",
            flush=True,
        )
        return True

    def _seal_and_upload_chunk(chunk_idx, force_partial=False):
        target_steps = chunk_plan[chunk_idx]
        if not force_partial:
            if not all((s in processed_steps or s in skipped_steps) for s in target_steps):
                return False
            # Wait until sequential frontier has passed this chunk
            last_step_idx = all_steps.index(target_steps[-1])
            if seq_frontier_idx <= last_step_idx:
                return False

        stage_dir = os.path.join(RAW_STAGE_DIR, f"pub_{batch_label}_c{chunk_idx}")
        shutil.rmtree(stage_dir, ignore_errors=True)
        os.makedirs(stage_dir, exist_ok=True)

        publish_latest = not newer_run_started(target_date, chosen_run)
        is_final = (chunk_idx == len(chunk_plan) - 1) or force_partial

        gz_tasks = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=GZIP_THREADS) as gz_pool:
            for pid, cfg in configs.items():
                steps_avail = [s for s in target_steps if s in ready_frames[pid]]
                if not steps_avail:
                    continue
                patterns = cfg["filename_patterns"]
                vol_arr = np.stack([ready_frames[pid].pop(s) for s in steps_avail], axis=0).astype(np.uint8)
                vol_fname = patterns["volume"].format(
                    model=MODEL_NAME, param=pid, date=target_date, run=chosen_run, chunk_idx=chunk_idx
                )
                gz_tasks.append(gz_pool.submit(
                    lambda p, b: open(p, "wb").write(gzip.compress(b, compresslevel=GZIP_LEVEL)),
                    os.path.join(stage_dir, vol_fname),
                    vol_arr.tobytes(),
                ))

                chunk_meta = {
                    "file": vol_fname,
                    "forecast_steps": steps_avail,
                    "frame_count": len(steps_avail),
                }
                if pid in ready_ptype and all(s in ready_ptype[pid] for s in steps_avail):
                    pt_arr = np.stack([ready_ptype[pid].pop(s) for s in steps_avail], axis=0).astype(np.uint8)
                    pt_fname = vol_fname.replace("_volume_", "_ptype_volume_")
                    chunk_meta["ptype_file"] = pt_fname
                    gz_tasks.append(gz_pool.submit(
                        lambda p, b: open(p, "wb").write(gzip.compress(b, compresslevel=GZIP_LEVEL)),
                        os.path.join(stage_dir, pt_fname),
                        pt_arr.tobytes(),
                    ))

                sealed_chunks[pid].append(chunk_meta)
                total_f = sum(c["frame_count"] for c in sealed_chunks[pid])

                # Write versioned cumulative CTV2 contours (_c{chunk_idx}.bin.gz avoids Cloudflare immutable collision)
                if contour_steps[pid] and "run_contours" in patterns:
                    c_bin = assemble_contour_file(contour_steps[pid])
                    c_gz = gzip.compress(c_bin, compresslevel=6)
                    if len(c_gz) >= 50:
                        run_c_json = patterns["run_contours"].format(
                            model=MODEL_NAME, param=pid, date=target_date, run=chosen_run.lower()
                        )
                        c_bin_fname = run_c_json.replace(".json", f"_c{chunk_idx}.bin.gz")
                        master_c = {
                            "model": MODEL_NAME, "parameter": pid, "run": f"{chosen_run}z", "date": target_date,
                            "binary": {"format": CONTOUR_FORMAT, "scale": CONTOUR_COORD_SCALE, "file": c_bin_fname},
                            "steps": {
                                str(st): {
                                    "type": "FeatureCollection",
                                    "features": [
                                        {"type": "Feature", "geometry": {"type": "MultiLineString", "coordinates": []}, "properties": props}
                                        for props in contour_steps[pid][st]["props"]
                                    ],
                                }
                                for st in sorted(contour_steps[pid])
                            },
                        }
                        with open(os.path.join(stage_dir, c_bin_fname), "wb") as f:
                            f.write(c_gz)
                        with open(os.path.join(stage_dir, run_c_json), "w") as f:
                            json.dump(master_c, f, separators=(",", ":"))
                        if publish_latest and "latest_contours" in patterns:
                            latest_c = patterns["latest_contours"].format(model=MODEL_NAME, param=pid)
                            with open(os.path.join(stage_dir, latest_c), "w") as f:
                                json.dump(master_c, f, separators=(",", ":"))

                manifest = {
                    "model": MODEL_NAME,
                    "parameter": pid,
                    "name": cfg.get("name", pid),
                    "unit": cfg.get("unit", ""),
                    "scaling": cfg.get("scaling", {}),
                    "run": f"{chosen_run}z",
                    "date": target_date,
                    "init_time": init_time_iso,
                    "type": "volume_chunked",
                    "total_frames": total_f,
                    "expected_frames": len(all_steps),
                    "complete": bool(is_final),
                    "frame_width": NX,
                    "frame_height": NY,
                    "grid": NATIVE_GRID_META,
                    "temp_min_k": cfg.get("min_val", cfg.get("scaling", {}).get("min_val", 0.0)),
                    "temp_max_k": cfg.get("max_val", cfg.get("scaling", {}).get("max_val", 255.0)),
                    "chunks": list(sealed_chunks[pid]),
                    "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z",
                }
                run_m = patterns["run_manifest"].format(model=MODEL_NAME, param=pid, date=target_date, run=chosen_run.lower())
                with open(os.path.join(stage_dir, run_m), "w") as f:
                    json.dump(manifest, f, indent=2)
                if publish_latest and "latest_manifest" in patterns:
                    latest_m = patterns["latest_manifest"].format(model=MODEL_NAME, param=pid)
                    with open(os.path.join(stage_dir, latest_m), "w") as f:
                        json.dump(manifest, f, indent=2)

            for fut in gz_tasks:
                fut.result()

        label = f"{MODEL_NAME.upper()} {target_date} {chosen_run}z [{batch_label}] c{chunk_idx} (F{target_steps[0]:02d}-F{target_steps[-1]:02d})"
        ok = upload_folder_to_bucket(stage_dir, bucket_id=DEFAULT_HF_BUCKET, label=label)
        shutil.rmtree(stage_dir, ignore_errors=True)
        return ok

    # Main live dissemination loop
    while len(processed_steps | skipped_steps) < len(all_steps):
        remaining = [s for s in all_steps if s not in processed_steps and s not in skipped_steps]
        # Probe the next up to 6 uncollected steps concurrently to support out-of-order arrivals
        probe_list = remaining[:6]
        ready_now = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(probe_list))) as ex:
            fmap = {ex.submit(step_idx_ready, target_date, chosen_run, s, req_fts): s for s in probe_list}
            for fut in concurrent.futures.as_completed(fmap):
                s = fmap[fut]
                if fut.result():
                    ready_now.append(s)
        ready_now.sort()

        now = time.monotonic()
        if ready_now:
            max_ready = max(ready_now)
            for s in remaining:
                if s < max_ready and s not in ready_now:
                    later_seen_since.setdefault(s, now)
                    if now - later_seen_since[s] >= GAP_SKIP_SECONDS:
                        print(f"  ⚠️ [{batch_label}] Skipping missing gap F{s:02d} after {GAP_SKIP_SECONDS}s", flush=True)
                        skipped_steps.add(s)
                        _advance_sequential_frontier()

            for s in ready_now:
                if _process_one_hour(s):
                    last_progress = time.monotonic()
                while next_chunk_to_seal < len(chunk_plan):
                    if _seal_and_upload_chunk(next_chunk_to_seal, force_partial=False):
                        next_chunk_to_seal += 1
                    else:
                        break
        else:
            idle_s = now - last_progress
            if now - last_heartbeat >= 60.0:
                print(
                    f"  ⏳ [{batch_label}] Waiting for {MODEL_NAME.upper()} {target_date} {chosen_run}z "
                    f"({len(processed_steps)}/{len(all_steps)} hrs done, idle {idle_s:.0f}s/{STALL_TIMEOUT_MINUTES * 60}s)",
                    flush=True,
                )
                last_heartbeat = now
            if idle_s >= STALL_TIMEOUT_MINUTES * 60:
                print(f"  ⏰ [{batch_label}] Stalled {STALL_TIMEOUT_MINUTES}m; flushing remaining partial chunks.", flush=True)
                for s in remaining:
                    skipped_steps.add(s)
                _advance_sequential_frontier()
                while next_chunk_to_seal < len(chunk_plan):
                    _seal_and_upload_chunk(next_chunk_to_seal, force_partial=True)
                    next_chunk_to_seal += 1
                break
            time.sleep(POLL_SECONDS)

    # Final flush check
    _advance_sequential_frontier()
    while next_chunk_to_seal < len(chunk_plan):
        _seal_and_upload_chunk(next_chunk_to_seal, force_partial=True)
        next_chunk_to_seal += 1

    shutil.rmtree(RAW_STAGE_DIR, ignore_errors=True)
    print(f"🎉 [{batch_label}] {MODEL_NAME.upper()} {target_date} {chosen_run}z complete in {time.perf_counter() - t_start:.0f}s", flush=True)

    if run_prune:
        prune_old_bucket_runs(bucket_id=DEFAULT_HF_BUCKET)


def run_live_hrrr_cubes(custom_run=None, custom_date=None):
    from cube_packer import CubeCoordinator, CUBE_LEVELS, OMEGA_LEVELS

    target_date, chosen_run = choose_run(custom_run, custom_date)
    all_steps = forecast_steps_for_run(chosen_run)
    chunk_plan = build_chunk_plan(all_steps)
    sfc_ft = "sfc" if IS_HRRR else "2dfld"
    prs_ft = "prs" if IS_HRRR else "prslev"
    req_fts = [sfc_ft, prs_ft]

    work_dir = os.path.join("/tmp", f"{MODEL_NAME}_cubes_{target_date}_{chosen_run}z")
    shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(RAW_STAGE_DIR, exist_ok=True)

    field_specs = []
    for l in CUBE_LEVELS:
        li = int(l)
        field_specs.append((f"tmp_{li}", prs_ft, [rf":TMP:{li} mb:"], "first"))
        field_specs.append((f"rh_{li}", prs_ft, [rf":RH:{li} mb:"], "first"))
        field_specs.append((f"u_{li}", prs_ft, [rf":UGRD:{li} mb:"], "first"))
        field_specs.append((f"v_{li}", prs_ft, [rf":VGRD:{li} mb:"], "first"))
        field_specs.append((f"hgt_{li}", prs_ft, [rf":HGT:{li} mb:"], "first"))
    for l in OMEGA_LEVELS:
        li = int(l)
        field_specs.append((f"vvel_{li}", prs_ft, [rf":VVEL:{li} mb:"], "first"))
        field_specs.append((f"dzdt_{li}", prs_ft, [rf":DZDT:{li} mb:"], "first"))
    field_specs.extend([
        ("sp", sfc_ft, [r":PRES:surface:"], "first"),
        ("orog", sfc_ft, [r":HGT:surface:"], "first"),
        ("t2m", sfc_ft, [r":TMP:2 m above ground:"], "first"),
        ("d2m", sfc_ft, [r":DPT:2 m above ground:"], "first"),
        ("u10", sfc_ft, [r":UGRD:10 m above ground:"], "first"),
        ("v10", sfc_ft, [r":VGRD:10 m above ground:"], "first"),
    ])

    cube_coord = CubeCoordinator(
        MODEL_NAME, target_date, chosen_run, (NY, NX), work_dir, grid_meta=NATIVE_GRID_META
    )
    processed_steps, skipped_steps = set(), set()
    later_seen_since = {}
    next_chunk_to_seal = 0
    last_progress = time.monotonic()

    def _seal_chunk(c_idx, target_steps):
        stage_dir = os.path.join(work_dir, f"pub_cube_c{c_idx}")
        os.makedirs(stage_dir, exist_ok=True)
        try:
            n_tiles = cube_coord.seal_block_into_staging(c_idx, target_steps, stage_dir, gzip_threads=GZIP_THREADS)
            if n_tiles > 0:
                label = f"{MODEL_NAME.upper()} {target_date} {chosen_run}z [cubes] c{c_idx} (F{target_steps[0]:02d}-F{target_steps[-1]:02d})"
                upload_folder_to_bucket(stage_dir, bucket_id=DEFAULT_HF_BUCKET, label=label)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    try:
        while len(processed_steps | skipped_steps) < len(all_steps):
            remaining = [s for s in all_steps if s not in processed_steps and s not in skipped_steps]
            probe_list = remaining[:6]
            ready_now = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(probe_list))) as ex:
                fmap = {ex.submit(step_idx_ready, target_date, chosen_run, s, req_fts): s for s in probe_list}
                for fut in concurrent.futures.as_completed(fmap):
                    s = fmap[fut]
                    if fut.result():
                        ready_now.append(s)
            ready_now.sort()

            now = time.monotonic()
            if ready_now:
                max_ready = max(ready_now)
                for s in remaining:
                    if s < max_ready and s not in ready_now:
                        later_seen_since.setdefault(s, now)
                        if now - later_seen_since[s] >= GAP_SKIP_SECONDS:
                            skipped_steps.add(s)

                for step in ready_now:
                    fcache = download_hour_fields(target_date, chosen_run, step, field_specs)
                    if not fcache or "tmp_500" not in fcache:
                        continue

                    fields = {}
                    for l in CUBE_LEVELS:
                        li = int(l)
                        fields[("pl", "t", li)] = fcache.get(f"tmp_{li}")
                        fields[("pl", "r", li)] = fcache.get(f"rh_{li}")
                        fields[("pl", "u", li)] = fcache.get(f"u_{li}")
                        fields[("pl", "v", li)] = fcache.get(f"v_{li}")
                        fields[("pl", "gh", li)] = fcache.get(f"hgt_{li}")
                    for l in OMEGA_LEVELS:
                        li = int(l)
                        if f"vvel_{li}" in fcache:
                            fields[("pl", "w", li)] = fcache[f"vvel_{li}"]
                        elif f"dzdt_{li}" in fcache and f"tmp_{li}" in fcache:
                            fields[("pl", "w", li)] = diag.dzdt_to_omega_pa_s(fcache[f"dzdt_{li}"], fcache[f"tmp_{li}"], li)

                    fields[("sfc", "sp", None)] = fcache.get("sp")
                    fields[("sfc", "orog", None)] = fcache.get("orog")
                    fields[("sfc", "t2m", None)] = fcache.get("t2m")
                    fields[("sfc", "2d", None)] = fcache.get("d2m")
                    fields[("sfc", "10u", None)] = fcache.get("u10")
                    fields[("sfc", "10v", None)] = fcache.get("v10")

                    cube_coord.stage_step(step, fields)
                    fcache.clear()
                    fields.clear()
                    processed_steps.add(step)
                    last_progress = time.monotonic()
                    print(f"  🧊 [{MODEL_NAME}-cube] Staged F{step:02d} ({len(processed_steps)}/{len(all_steps)})", flush=True)

                    while next_chunk_to_seal < len(chunk_plan):
                        t_steps = chunk_plan[next_chunk_to_seal]
                        if all((st in processed_steps or st in skipped_steps) for st in t_steps):
                            _seal_chunk(next_chunk_to_seal, t_steps)
                            next_chunk_to_seal += 1
                        else:
                            break
            else:
                if now - last_progress >= STALL_TIMEOUT_MINUTES * 60:
                    for s in remaining:
                        skipped_steps.add(s)
                    while next_chunk_to_seal < len(chunk_plan):
                        _seal_chunk(next_chunk_to_seal, chunk_plan[next_chunk_to_seal])
                        next_chunk_to_seal += 1
                    break
                time.sleep(POLL_SECONDS)
    finally:
        shutil.rmtree(RAW_STAGE_DIR, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    target_params = []
    custom_run = None
    custom_date = None
    run_prune = False
    batch_label = "batch"
    cubes_only = False

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--run" and i + 1 < len(args):
            custom_run = args[i + 1]; i += 2
        elif args[i] == "--date" and i + 1 < len(args):
            custom_date = args[i + 1]; i += 2
        elif args[i] == "--batch-label" and i + 1 < len(args):
            batch_label = args[i + 1]; i += 2
        elif args[i] == "--prune":
            run_prune = True; i += 1
        elif args[i] == "--no-prune":
            run_prune = False; i += 1
        elif args[i] == "--cubes-only":
            cubes_only = True; i += 1
        else:
            target_params.append(args[i]); i += 1

    if cubes_only:
        run_live_hrrr_cubes(custom_run=custom_run, custom_date=custom_date)
        sys.exit(0)

    if not target_params:
        target_params = list(load_all_configs().keys())

    run_live_batch(target_params, custom_run=custom_run, custom_date=custom_date, batch_label=batch_label, run_prune=run_prune)
