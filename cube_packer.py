import os
import json
import gzip
import datetime
import concurrent.futures
import numpy as np

CUBE_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
OMEGA_LEVELS = [850, 700, 600, 500, 400]

TILE_H = 16
TILE_W = 16

CUBE_CHANNELS = []
for _lvl in CUBE_LEVELS:
    CUBE_CHANNELS.append((f"t_{_lvl}", "pl", "t", _lvl, 100.0))
for _lvl in CUBE_LEVELS:
    CUBE_CHANNELS.append((f"rh_{_lvl}", "pl", "r", _lvl, 100.0))
for _lvl in CUBE_LEVELS:
    CUBE_CHANNELS.append((f"u_{_lvl}", "pl", "u", _lvl, 100.0))
for _lvl in CUBE_LEVELS:
    CUBE_CHANNELS.append((f"v_{_lvl}", "pl", "v", _lvl, 100.0))
for _lvl in CUBE_LEVELS:
    CUBE_CHANNELS.append((f"z_{_lvl}", "pl", "gh", _lvl, 1.0))
for _lvl in OMEGA_LEVELS:
    CUBE_CHANNELS.append((f"w_{_lvl}", "pl", "w", _lvl, 1000.0))
CUBE_CHANNELS.extend([
    ("sp",   "sfc", "sp",   None, 0.25),
    ("orog", "sfc", "orog", None, 1.0),
    ("t2m",  "sfc", "t2m",  None, 100.0),
    ("d2m",  "sfc", "2d",   None, 100.0),
    ("u10",  "sfc", "10u",  None, 100.0),
    ("v10",  "sfc", "10v",  None, 100.0),
])


class CubeCoordinator:
    def __init__(self, model_name, target_date, chosen_run, grid_shape, tmp_dir, grid_meta=None):
        self.model_name = model_name
        self.target_date = target_date
        self.chosen_run = chosen_run
        self.grid_h, self.grid_w = grid_shape
        self.grid_meta = grid_meta
        self.n_tiles_y = (self.grid_h + TILE_H - 1) // TILE_H
        self.n_tiles_x = (self.grid_w + TILE_W - 1) // TILE_W
        self.cache_dir = os.path.join(tmp_dir, "cube_stage")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.published_blocks = []

    def _step_path(self, step):
        return os.path.join(self.cache_dir, f"cube_f{int(step):03d}.npy")

    def stage_step(self, step, fields):
        n_ch = len(CUBE_CHANNELS)
        arr = np.zeros((n_ch, self.grid_h, self.grid_w), dtype=np.int16)

        for idx, (_, levtype, key, lvl, scale) in enumerate(CUBE_CHANNELS):
            raw = fields.get((levtype, key, lvl))
            if raw is None:
                continue
            scaled = np.nan_to_num(raw, nan=0.0) * scale
            np.clip(scaled, -32767.0, 32767.0, out=scaled)
            arr[idx] = np.rint(scaled).astype(np.int16)

        np.save(self._step_path(step), arr)

    def seal_block_into_staging(self, block_idx, block_steps, staging_dir, gzip_threads=4):
        avail_steps = [s for s in block_steps if os.path.exists(self._step_path(s))]
        if not avail_steps:
            return 0

        init_time_iso = (
            f"{self.target_date[:4]}-{self.target_date[4:6]}-{self.target_date[6:]}"
            f"T{self.chosen_run}:00:00Z"
        )

        step_arrays = [np.load(self._step_path(s)) for s in avail_steps]
        block_vol = np.stack(step_arrays, axis=0)
        del step_arrays

        if block_vol.shape[0] > 1:
            delta_vol = np.empty_like(block_vol)
            delta_vol[0] = block_vol[0]
            delta_vol[1:] = block_vol[1:] - block_vol[:-1]
        else:
            delta_vol = block_vol

        block_prefix = f"{self.model_name}_cube_{self.target_date}_{self.chosen_run.lower()}z_b{block_idx}"
        tile_tasks = []

        for ty in range(self.n_tiles_y):
            y0 = ty * TILE_H
            y1 = min(self.grid_h, y0 + TILE_H)
            for tx in range(self.n_tiles_x):
                x0 = tx * TILE_W
                x1 = min(self.grid_w, x0 + TILE_W)
                tile_bytes = np.ascontiguousarray(delta_vol[:, :, y0:y1, x0:x1]).astype("<i2").tobytes()
                fname = f"{block_prefix}_y{ty:02d}_x{tx:02d}.bin.gz"
                tile_tasks.append((os.path.join(staging_dir, fname), tile_bytes))

        self.published_blocks.append({
            "block_index": block_idx,
            "prefix": block_prefix,
            "forecast_steps": avail_steps,
            "frame_count": len(avail_steps),
        })

        for s in avail_steps:
            p = self._step_path(s)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

        def _write_gz(task):
            out_path, raw_b = task
            with open(out_path, "wb") as f:
                f.write(gzip.compress(raw_b, compresslevel=5))

        with concurrent.futures.ThreadPoolExecutor(max_workers=gzip_threads) as pool:
            list(pool.map(_write_gz, tile_tasks))

        manifest = {
            "model": self.model_name,
            "type": "sounding_cube_v1",
            "run": f"{self.chosen_run}z",
            "date": self.target_date,
            "init_time": init_time_iso,
            "grid_shape": [self.grid_h, self.grid_w],
            "grid": self.grid_meta,
            "tile_shape": [TILE_H, TILE_W],
            "num_tiles": [self.n_tiles_y, self.n_tiles_x],
            "delta_encoded": True,
            "dtype": "int16",
            "levels": CUBE_LEVELS,
            "omega_levels": OMEGA_LEVELS,
            "channels": [
                {"name": name, "levtype": lt, "key": k, "level": lvl, "scale": sc}
                for name, lt, k, lvl, sc in CUBE_CHANNELS
            ],
            "blocks": self.published_blocks,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z",
        }

        run_m = f"{self.model_name}_cube_{self.target_date}_{self.chosen_run.lower()}z_manifest.json"
        latest_m = f"{self.model_name}_cube_manifest.json"
        for mf in (run_m, latest_m):
            with open(os.path.join(staging_dir, mf), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

        return len(tile_tasks)
