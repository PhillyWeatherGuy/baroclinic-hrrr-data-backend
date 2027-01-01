# diagnostics.py
# Vectorized mesoscale atmospheric dynamics & thermodynamics helpers for 3km LCC grids (HRRR / RRFS).
import numpy as np
import cv2

OMEGA_EARTH = 7.2921e-5    # rad/s
GRAVITY = 9.80665          # m/s^2
R_DRY = 287.05             # J/(kg K)


def smooth_2d_lcc(arr, sigma=4.0):
    """Gaussian smoothing on a non-cyclic regional LCC grid (replicated boundaries)."""
    clean = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    if sigma <= 0:
        return clean
    pad = max(3, int(round(sigma * 3.0)))
    ksize = pad * 2 + 1
    return cv2.GaussianBlur(clean, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)


def compute_apparent_temperature_k(t_k, d_k, u_ms, v_ms):
    """
    2m Apparent Temperature (NOAA Wind Chill when cold & windy,
    NOAA Rothfusz Heat Index when warm & humid, else 2m temperature).
    Returns Kelvin.
    """
    t_f = (t_k - 273.15) * 1.8 + 32.0
    d_c = d_k - 273.15
    t_c = t_k - 273.15

    e = 6.112 * np.exp((17.67 * d_c) / np.maximum(1e-4, d_c + 243.5))
    es = 6.112 * np.exp((17.67 * t_c) / np.maximum(1e-4, t_c + 243.5))
    rh = np.clip(100.0 * (e / np.maximum(1e-4, es)), 0.0, 100.0)

    wind_mph = np.hypot(u_ms, v_ms) * 2.236936
    app_f = t_f.copy()

    wc_mask = (t_f <= 50.0) & (wind_mph >= 3.0)
    if np.any(wc_mask):
        w_pow = np.power(np.maximum(0.1, wind_mph[wc_mask]), 0.16)
        app_f[wc_mask] = (
            35.74
            + 0.6215 * t_f[wc_mask]
            - 35.75 * w_pow
            + 0.4275 * t_f[wc_mask] * w_pow
        )

    hi_mask = t_f >= 80.0
    if np.any(hi_mask):
        t_m = t_f[hi_mask]
        r_m = rh[hi_mask]
        hi = (
            -42.379
            + 2.04901523 * t_m
            + 10.14333127 * r_m
            - 0.22475541 * t_m * r_m
            - 0.00683783 * (t_m ** 2)
            - 0.05481717 * (r_m ** 2)
            + 0.00122874 * (t_m ** 2) * r_m
            + 0.00085282 * t_m * (r_m ** 2)
            - 0.00000199 * (t_m ** 2) * (r_m ** 2)
        )
        app_f[hi_mask] = np.maximum(t_m, hi)

    return ((app_f - 32.0) / 1.8 + 273.15).astype(np.float32)


def compute_relative_vorticity_from_absv(absv, lats_2d):
    """Relative vorticity (s^-1) = Absolute vorticity - Coriolis f."""
    f = (2.0 * OMEGA_EARTH * np.sin(np.deg2rad(lats_2d.astype(np.float64)))).astype(np.float32)
    return (np.nan_to_num(absv, nan=0.0).astype(np.float32) - f).astype(np.float32)


def compute_temp_advection_and_frontogenesis_lcc(t_k, u_ms, v_ms, dx_m=3000.0, dy_m=3000.0, sigma=4.0):
    """
    On south-to-north Lambert Conformal grids where (u, v) are grid-relative
    (GRIB_uvRelativeToGrid=1), +x is column index and +y is row index.
    Smoothed with sigma=4.0 cells (~12 km) to suppress 3 km convective noise.
    Returns:
      adv_c_hr: Temperature advection in °C/hr (-V · ∇T * 3600)
      fronto:   2D Petterssen frontogenesis in K / 100km / 3hr
    """
    t_s = smooth_2d_lcc(t_k, sigma=sigma)
    u_s = smooth_2d_lcc(u_ms, sigma=sigma)
    v_s = smooth_2d_lcc(v_ms, sigma=sigma)

    dT_dy, dT_dx = np.gradient(t_s, float(dy_m), float(dx_m))
    adv_c_hr = -(u_s * dT_dx + v_s * dT_dy) * 3600.0

    du_dy, du_dx = np.gradient(u_s, float(dy_m), float(dx_m))
    dv_dy, dv_dx = np.gradient(v_s, float(dy_m), float(dx_m))

    grad_mag = np.hypot(dT_dx, dT_dy)
    grad_safe = np.maximum(1e-7, grad_mag)

    num = (
        -dT_dx * (du_dx * dT_dx + dv_dx * dT_dy)
        -dT_dy * (du_dy * dT_dx + dv_dy * dT_dy)
    )
    fronto_si = np.where(grad_mag > 1e-6, num / grad_safe, 0.0)
    fronto = fronto_si * 1e5 * 10800.0
    return adv_c_hr.astype(np.float32), fronto.astype(np.float32)


def compute_kuchera_slr(t_levels_dict):
    """Kuchera Snow-to-Liquid Ratio from max temperature (K) across 1000..500 mb."""
    t_max = np.maximum.reduce([np.nan_to_num(arr, nan=273.15) for arr in t_levels_dict.values()])
    slr = np.where(
        t_max > 271.16,
        np.maximum(5.0, 12.0 + 2.0 * (271.16 - t_max)),
        np.minimum(30.0, 12.0 + (271.16 - t_max)),
    )
    return slr.astype(np.float32)


def dzdt_to_omega_pa_s(w_ms, t_k, level_hpa):
    """Hydrostatic conversion from geometric vertical velocity w (m/s, up+) to omega (Pa/s, up-)."""
    p_pa = float(level_hpa) * 100.0
    t_safe = np.clip(np.nan_to_num(t_k, nan=273.15), 160.0, 340.0)
    rho = p_pa / (R_DRY * t_safe)
    return (-rho * GRAVITY * np.nan_to_num(w_ms, nan=0.0)).astype(np.float32)
