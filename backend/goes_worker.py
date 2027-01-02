#!/usr/bin/env python3
"""
Live NOAA GOES-19 (GOES-East) ABI Satellite + GLM Total Lightning + Active Fire Hotspot Worker.

100% FOSS & Zero-Quota AWS Open Data (`https://noaa-goes19.s3.amazonaws.com`):
  - ABI-L2-CMIPC Band 13 (10.3 um Clean IR, 2 km) — convective cloud tops & overshooting tops
  - ABI-L2-CMIPC Band 7 (3.9 um SWIR, 2 km) — combined with Band 13 for Fog/Low-Stratus BTD
  - ABI-L2-CMIPC Band 2 (0.64 um Red Visible, 0.5 km) — daytime crisp cloud cover & cumulus towers
  - ABI-L2-FDCC (Fire/Hot Spot Characterization, 2 km) — verified active wildfire thermal hotspots
  - GLM-L2-LCFA (Geostationary Lightning Mapper, 20s cadence) — last 5 min real-time total lightning
    + prior 5 min baseline for real lightning-jump detection!

Outputs:
  - Crisp Web-Mercator transparent PNG overlays into `<out_dir>/images/goes_*.png`
  - Compact JSON payload on stdout (including a 32x32 Arkansas cloud/IR/fog grid for Rust
    Hours 1-6 daytime temp nudging and `heeler-met:14b-v3` live meteorological context).
"""

import argparse
import json
import math
import os
import re
import stat
import struct
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import netCDF4
import numpy as np
import requests
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter

# Display bounds matching LiveRadarPanel / Nowcast (Arkansas + 55-mile buffer)
DISP_SOUTH = 32.20
DISP_NORTH = 37.30
DISP_WEST = -95.60
DISP_EAST = -88.70
DISP_W = 560
DISP_H = 480

# Exact Arkansas + 50-mile domain bounds for point filtering (GLM & Fire Hotspots)
DOM_SOUTH = 32.29
DOM_NORTH = 37.21
DOM_WEST = -95.52
DOM_EAST = -88.79

# Compact 32x32 lookup grid for Rust backend point queries (cloud cover, IR top, fog/stratus)
GRID_N = 32
# Exact 256x256 -> 64x64 (~10 km) MRMS/GOES Pre-Radar Convective Initiation grid matching `train_pre_radar_ci_and_lindap.py`
CI_LAT_MAX = 38.005
CI_LAT_MIN = 31.605
CI_LON_MIN = -96.405
CI_LON_MAX = -87.605
CI_GRID_256 = 256
CI_TILES = 64
_REPO_DATA_DIR = Path(__file__).resolve().parents[1] / "backend-rs" / "data"
# Number of 5-minute GOES-19 frames kept for radar-synced satellite/GLM animation (~90 minutes)
MAX_TIMELINE_FRAMES = 18
BACKFILL_TIME_BUDGET_S = 22.0

GOES_S3_BASE = "https://noaa-goes19.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
SCAN_TS_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")

# Official GOES ABI Fire Mask categories (only verified real fire pixels; excludes low-prob glint)
FIRE_MASK_LABELS = {
    10: "Processed Fire",
    11: "Saturated Fire",
    13: "High-Confidence Fire",
    14: "Medium-Confidence Fire",
    30: "Filtered Processed Fire",
    31: "Filtered Saturated Fire",
    33: "Filtered High-Confidence Fire",
    34: "Filtered Medium-Confidence Fire",
}

# Reference Arkansas hubs for nearest-town labeling of fire hotspots & lightning clusters
AR_HUBS = [
    ("Little Rock", 34.7465, -92.2896),
    ("Beebe", 35.0706, -91.8860),
    ("Fayetteville", 36.0626, -94.1574),
    ("Fort Smith", 35.3859, -94.3985),
    ("Jonesboro", 35.8423, -90.7043),
    ("Conway", 35.0887, -92.4421),
    ("Hot Springs", 34.5037, -93.0552),
    ("Pine Bluff", 34.2284, -92.0032),
    ("Texarkana", 33.4251, -94.0477),
    ("El Dorado", 33.2076, -92.6663),
    ("Harrison", 36.2298, -93.1077),
    ("Mountain Home", 36.3359, -92.3852),
    ("Batesville", 35.7698, -91.6410),
    ("Russellville", 35.2784, -93.1338),
    ("Searcy", 35.2506, -91.7362),
    ("Mena", 34.5862, -94.2397),
    ("Monticello", 33.6290, -91.7910),
    ("West Memphis", 35.1465, -90.1848),
    ("Blytheville", 35.9273, -89.9190),
    ("Camden", 33.5846, -92.8343),
]

# Enhanced Clean IR (Band 13, Celsius) RGBA palette: warm/clear transparent, cold tops vivid
_IR_STOPS = [
    (0.0, (130, 145, 165, 0)),
    (-8.0, (148, 163, 184, 70)),
    (-20.0, (186, 204, 224, 125)),
    (-32.0, (56, 189, 248, 175)),    # Deepening cumulus / anvil edge
    (-42.0, (37, 99, 235, 205)),     # Active convective cloud tops
    (-52.0, (250, 204, 21, 225)),    # Strong thunderstorm top
    (-60.0, (249, 115, 22, 238)),    # Severe storm top
    (-68.0, (239, 68, 68, 248)),     # Intense overshooting core
    (-75.0, (217, 70, 239, 255)),    # Extreme supercell overshooting top
    (-85.0, (255, 255, 255, 255)),
]


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "HeelerWeatherNetwork/1.0 (+https://heelerwn.com)"})
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=24)
    s.mount("https://", adapter)
    return s


def _solar_elevation_deg(lat_deg: float, lon_deg: float, dt_utc: datetime) -> float:
    """Fast NOAA-formula solar elevation angle in degrees over central Arkansas."""
    doy = dt_utc.timetuple().tm_yday
    frac_hour = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (doy - 1 + (frac_hour - 12.0) / 24.0)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    tst = frac_hour * 60.0 + eqtime + 4.0 * lon_deg
    ha = math.radians(tst / 4.0 - 180.0)
    lat_r = math.radians(lat_deg)
    sin_alt = math.sin(lat_r) * math.sin(decl) + math.cos(lat_r) * math.cos(decl) * math.cos(ha)
    return math.degrees(math.asin(max(-1.0, min(1.0, sin_alt))))


def _us_central_label(dt_utc: datetime) -> str:
    """Format UTC datetime in Arkansas Central Time (CST/CDT) cleanly."""
    y = dt_utc.year
    # 2nd Sunday of March at 08:00 UTC -> 1st Sunday of November at 07:00 UTC
    mar1 = datetime(y, 3, 1, tzinfo=timezone.utc)
    dst_start = mar1 + timedelta(days=(6 - mar1.weekday()) % 7 + 7, hours=8)
    nov1 = datetime(y, 11, 1, tzinfo=timezone.utc)
    dst_end = nov1 + timedelta(days=(6 - nov1.weekday()) % 7, hours=7)
    is_cdt = dst_start <= dt_utc < dst_end
    local = dt_utc + timedelta(hours=-5 if is_cdt else -6)
    abbr = "CDT" if is_cdt else "CST"
    hour12 = local.hour % 12 or 12
    ampm = "AM" if local.hour < 12 else "PM"
    return f"{hour12}:{local.minute:02d} {ampm} {abbr}"


def _parse_scan_utc(key: str) -> datetime | None:
    m = SCAN_TS_RE.search(key)
    if not m:
        return None
    yr, doy, hh, mm, ss = (int(v) for v in m.groups())
    return datetime(yr, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)


def _read_bounded(resp: requests.Response, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=65536):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"Response exceeded {max_bytes} byte safety limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _list_s3_keys(sess: requests.Session, product: str, dt_utc: datetime, timeout: int = 10) -> list[str]:
    prefix = f"{product}/{dt_utc.year}/{dt_utc.timetuple().tm_yday:03d}/{dt_utc.hour:02d}/"
    with sess.get(f"{GOES_S3_BASE}/?list-type=2&prefix={prefix}", timeout=timeout, stream=True) as r:
        r.raise_for_status()
        raw = _read_bounded(r, 4 * 1024 * 1024)
    if b"<!DOCTYPE" in raw[:4096].upper() or b"<!ENTITY" in raw[:4096].upper():
        raise ValueError("Unsafe S3 XML listing")
    root = ET.fromstring(raw)
    return [c.find("s3:Key", S3_NS).text for c in root.findall("s3:Contents", S3_NS) if c.find("s3:Key", S3_NS) is not None]


def _latlon_to_abi_xy(lats_deg: np.ndarray, lons_deg: np.ndarray, proj) -> tuple[np.ndarray, np.ndarray]:
    """Exact GOES-R PUG inverse projection: geodetic (lat, lon) -> ABI fixed-grid scan angles (x, y) in rad."""
    h = float(proj.getncattr("perspective_point_height"))
    a = float(proj.getncattr("semi_major_axis"))
    b = float(proj.getncattr("semi_minor_axis"))
    lon0 = math.radians(float(proj.getncattr("longitude_of_projection_origin")))
    H = h + a
    e2 = 1.0 - (b * b) / (a * a)

    lat_r = np.deg2rad(lats_deg)
    lon_r = np.deg2rad(lons_deg)
    phi_c = np.arctan((b * b / (a * a)) * np.tan(lat_r))
    r_c = b / np.sqrt(1.0 - e2 * (np.cos(phi_c) ** 2))

    sx = H - r_c * np.cos(phi_c) * np.cos(lon_r - lon0)
    sy = -r_c * np.cos(phi_c) * np.sin(lon_r - lon0)
    sz = r_c * np.sin(phi_c)

    # GOES-East uses sweep_angle_axis = 'x'
    denom = np.sqrt(sx * sx + sy * sy + sz * sz)
    x_rad = np.arcsin(-sy / denom)
    y_rad = np.arctan(sz / sx)
    return x_rad, y_rad


def _abi_xy_to_latlon(x_rad: np.ndarray, y_rad: np.ndarray, proj) -> tuple[np.ndarray, np.ndarray]:
    """Exact GOES-R PUG forward projection: ABI fixed-grid (x, y) rad -> geodetic (lat, lon) deg."""
    h = float(proj.getncattr("perspective_point_height"))
    a = float(proj.getncattr("semi_major_axis"))
    b = float(proj.getncattr("semi_minor_axis"))
    lon0 = math.radians(float(proj.getncattr("longitude_of_projection_origin")))
    H = h + a

    sin_x, cos_x = np.sin(x_rad), np.cos(x_rad)
    sin_y, cos_y = np.sin(y_rad), np.cos(y_rad)
    aa = sin_x ** 2 + (cos_x ** 2) * (cos_y ** 2 + (a * a / (b * b)) * (sin_y ** 2))
    bb = -2.0 * H * cos_x * cos_y
    cc = H * H - a * a
    disc = np.maximum(bb * bb - 4.0 * aa * cc, 0.0)
    rs = (-bb - np.sqrt(disc)) / (2.0 * aa)

    sx = rs * cos_x * cos_y
    sy = -rs * sin_x
    sz = rs * cos_x * sin_y

    lat_r = np.arctan((a * a / (b * b)) * (sz / np.sqrt((H - sx) ** 2 + sy ** 2)))
    lon_r = lon0 - np.arctan(sy / (H - sx))
    return np.rad2deg(lat_r), np.rad2deg(lon_r)


def _mercator_y(lat_deg: float) -> float:
    rad = math.radians(lat_deg)
    return math.log(math.tan(math.pi / 4.0 + rad / 2.0))


def _build_or_load_lut(cache_dir: Path, ds, shape_tag: str, out_h: int, out_w: int) -> tuple[np.ndarray, np.ndarray]:
    """Build or load cached nearest-neighbor ABI row/col LUT for Arkansas Web-Mercator overlay."""
    lut_path = cache_dir / f"goes_ar_lut_{shape_tag}_{out_h}x{out_w}_v1.npz"
    if lut_path.exists():
        try:
            with np.load(lut_path, allow_pickle=False) as z:
                return z["rows"].copy(), z["cols"].copy()
        except Exception:
            try:
                lut_path.unlink()
            except OSError:
                pass

    x_arr = np.asarray(ds.variables["x"][:], dtype=np.float64)
    y_arr = np.asarray(ds.variables["y"][:], dtype=np.float64)
    proj = ds.variables["goes_imager_projection"]

    # Web-Mercator Y rows (north -> south) + linear lon cols (west -> east)
    my_n, my_s = _mercator_y(DISP_NORTH), _mercator_y(DISP_SOUTH)
    my = np.linspace(my_n, my_s, out_h, dtype=np.float64)
    lats = np.rad2deg(2.0 * np.arctan(np.exp(my)) - math.pi / 2.0)
    lons = np.linspace(DISP_WEST, DISP_EAST, out_w, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")

    xr, yr = _latlon_to_abi_xy(lat2d, lon2d, proj)
    # x increases left->right; y decreases top->bottom on GOES-R CONUS
    dx = float(x_arr[1] - x_arr[0])
    dy = float(y_arr[1] - y_arr[0])
    cols = np.clip(np.rint((xr - float(x_arr[0])) / dx).astype(np.int32), 0, len(x_arr) - 1)
    rows = np.clip(np.rint((yr - float(y_arr[0])) / dy).astype(np.int32), 0, len(y_arr) - 1)

    tmp = cache_dir / f".goes_lut_{os.getpid()}.npz"
    np.savez_compressed(tmp, rows=rows, cols=cols)
    os.replace(tmp, lut_path)
    return rows, cols


def _build_or_load_latlon_grid_lut(cache_dir: Path, ds, tag: str = "2km") -> tuple[np.ndarray, np.ndarray]:
    """Build or load compact 32x32 regular lat/lon LUT across exact Arkansas domain for Rust queries."""
    suffix = "" if tag == "2km" else f"_{tag}"
    lut_path = cache_dir / f"goes_ar_query_lut_{GRID_N}x{GRID_N}{suffix}_v1.npz"
    if lut_path.exists():
        try:
            with np.load(lut_path, allow_pickle=False) as z:
                return z["rows"].copy(), z["cols"].copy()
        except Exception:
            try:
                lut_path.unlink()
            except OSError:
                pass

    x_arr = np.asarray(ds.variables["x"][:], dtype=np.float64)
    y_arr = np.asarray(ds.variables["y"][:], dtype=np.float64)
    proj = ds.variables["goes_imager_projection"]

    lats = np.linspace(DOM_NORTH, DOM_SOUTH, GRID_N, dtype=np.float64)
    lons = np.linspace(DOM_WEST, DOM_EAST, GRID_N, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")

    xr, yr = _latlon_to_abi_xy(lat2d, lon2d, proj)
    dx = float(x_arr[1] - x_arr[0])
    dy = float(y_arr[1] - y_arr[0])
    cols = np.clip(np.rint((xr - float(x_arr[0])) / dx).astype(np.int32), 0, len(x_arr) - 1)
    rows = np.clip(np.rint((yr - float(y_arr[0])) / dy).astype(np.int32), 0, len(y_arr) - 1)

    tmp = cache_dir / f".goes_qlut_{os.getpid()}.npz"
    np.savez_compressed(tmp, rows=rows, cols=cols)
    os.replace(tmp, lut_path)
    return rows, cols


def _shm_radar_root(fallback_dir: Path) -> Path:
    uid = os.getuid()
    candidates: list[Path] = []
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        candidates.append(Path(xdg))
    candidates.append(Path("/dev/shm"))
    for base in candidates:
        if not (base.is_dir() and os.access(base, os.W_OK)):
            continue
        try:
            st = os.statvfs(base)
            if (st.f_bavail * st.f_frsize) < 512_000_000:
                continue
            root = base / "heeler-radar-cache"
            if root.exists() or root.is_symlink():
                ls = os.lstat(root)
                if not (stat.S_ISDIR(ls.st_mode) and ls.st_uid == uid and (ls.st_mode & 0o077) == 0):
                    continue
            else:
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                ls = os.lstat(root)
                if not (stat.S_ISDIR(ls.st_mode) and ls.st_uid == uid):
                    continue
                os.chmod(root, 0o700)
            return root
        except OSError:
            continue
    return fallback_dir


def _atomic_save_png(img: Image.Image, path: Path) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp.png"
    try:
        # compress_level=1 cuts 18-frame GOES PNG encode wall time ~4x vs optimize=True
        img.save(tmp, format="PNG", compress_level=1)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _render_ir_png(ir_c: np.ndarray, out_path: Path) -> None:
    """Render Band 13 Clean IR (Celsius) into a crisp transparent RGBA PNG."""
    h, w = ir_c.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = np.isfinite(ir_c)
    for k in range(len(_IR_STOPS) - 1):
        t0, c0 = _IR_STOPS[k]
        t1, c1 = _IR_STOPS[k + 1]
        # t0 is warmer than t1
        mask = valid & (ir_c <= t0) & (ir_c > t1)
        if not np.any(mask):
            continue
        frac = np.clip((t0 - ir_c[mask]) / max(t0 - t1, 1e-6), 0.0, 1.0)
        for ch in range(4):
            rgba[mask, ch] = np.rint(c0[ch] + frac * (c1[ch] - c0[ch])).astype(np.uint8)
    coldest = valid & (ir_c <= _IR_STOPS[-1][0])
    if np.any(coldest):
        rgba[coldest] = _IR_STOPS[-1][1]
    _atomic_save_png(Image.fromarray(rgba, mode="RGBA"), out_path)


def _solar_zenith_grid_deg(lats_2d: np.ndarray, lons_2d: np.ndarray, dt_utc: datetime) -> np.ndarray:
    """Vectorized per-pixel NOAA solar zenith angle (deg) so dawn/dusk terminators crossing Arkansas
    never create false fog/stratus bands (SZA <= 85° daytime, SZA >= 89° nighttime)."""
    doy = dt_utc.timetuple().tm_yday
    frac_hour = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (doy - 1 + (frac_hour - 12.0) / 24.0)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    tst = frac_hour * 60.0 + eqtime + 4.0 * lons_2d
    ha = np.deg2rad(tst / 4.0 - 180.0)
    lat_r = np.deg2rad(lats_2d)
    sin_alt = np.sin(lat_r) * math.sin(decl) + np.cos(lat_r) * math.cos(decl) * np.cos(ha)
    elev = np.rad2deg(np.arcsin(np.clip(sin_alt, -1.0, 1.0)))
    return (90.0 - elev).astype(np.float32)


def _render_fog_png(
    btd_c: np.ndarray,
    ir_c: np.ndarray,
    out_path: Path,
    is_daytime: bool = False,
    vis_albedo: np.ndarray | None = None,
    sza_grid: np.ndarray | None = None,
) -> None:
    """
    Render Low-Cloud Fog & Stratus enhancement using Band 13 - Band 7 BTD with per-pixel SZA gating:
    - Nighttime pixels (SZA >= 89°): liquid droplets emit less efficiently at 3.9 um -> T13 - T7 >= +1.5°C.
    - Daytime pixels (SZA <= 85°): solar reflection at 3.9 um makes T7 >> T13 -> T13 - T7 <= -4.0°C,
      strictly gated on Band 2 visible albedo >= 0.30 so sunny soil/dormant grass never paints as fog!
    - Twilight pixels (85° < SZA < 89°): ambiguous 3.9 um thermal/solar crossover masked cleanly!
    """
    h, w = btd_c.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    fin = np.isfinite(btd_c) & np.isfinite(ir_c)
    if sza_grid is not None and sza_grid.shape == btd_c.shape:
        day_px = sza_grid <= 85.0
        night_px = sza_grid >= 89.0
    else:
        day_px = np.full((h, w), is_daytime, dtype=bool)
        night_px = ~day_px

    if vis_albedo is not None and vis_albedo.shape == btd_c.shape:
        day_low = day_px & fin & (ir_c > -15.0) & (btd_c <= -4.0) & np.isfinite(vis_albedo) & (vis_albedo >= 0.30)
    else:
        # Never paint daytime BTD <= -4°C without Band 2 visible albedo (avoids sunlit dry-soil false fog)
        day_low = np.zeros((h, w), dtype=bool)
    night_low = night_px & fin & (ir_c > -22.0) & (btd_c >= 1.5)
    low_cloud = day_low | night_low
    if np.any(low_cloud):
        strength = np.where(
            day_low,
            np.clip((-btd_c - 4.0) / 14.0, 0.0, 1.0),
            np.clip((btd_c - 1.5) / 6.5, 0.0, 1.0),
        )[low_cloud]
        # Soft amber-gold -> vivid aqua-cyan for dense fog/stratus deck
        rgba[low_cloud, 0] = np.rint(245 - 165 * strength).astype(np.uint8)
        rgba[low_cloud, 1] = np.rint(210 + 25 * strength).astype(np.uint8)
        rgba[low_cloud, 2] = np.rint(120 + 115 * strength).astype(np.uint8)
        rgba[low_cloud, 3] = np.rint(75 + 140 * strength).astype(np.uint8)
    # Also softly mark cold high clouds in cool translucent blue-gray so context stays clear
    high_cloud = np.isfinite(ir_c) & (ir_c <= -22.0)
    if np.any(high_cloud):
        hstr = np.clip((-22.0 - ir_c[high_cloud]) / 45.0, 0.0, 1.0)
        rgba[high_cloud, 0] = np.rint(140 - 40 * hstr).astype(np.uint8)
        rgba[high_cloud, 1] = np.rint(165 + 40 * hstr).astype(np.uint8)
        rgba[high_cloud, 2] = np.rint(210 + 40 * hstr).astype(np.uint8)
        rgba[high_cloud, 3] = np.rint(60 + 120 * hstr).astype(np.uint8)
    _atomic_save_png(Image.fromarray(rgba, mode="RGBA"), out_path)


def _render_vis_png(vis_refl: np.ndarray, sun_elev_deg: float, out_path: Path) -> None:
    """Render Daytime Band 2 Visible Reflectance (solar-zenith corrected) as crisp white clouds."""
    h, w = vis_refl.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    cos_z = max(math.sin(math.radians(sun_elev_deg)), 0.18)
    albedo = np.clip(vis_refl / cos_z, 0.0, 1.15)
    # Land background albedo in Arkansas is ~0.06..0.14; clouds are >= 0.22
    cloud = np.isfinite(albedo) & (albedo >= 0.20)
    if np.any(cloud):
        # Gamma curve keeps wispy cumulus crisp and bright anvil tops vivid
        norm = np.clip((albedo[cloud] - 0.18) / 0.72, 0.0, 1.0) ** 0.75
        gray = np.rint(185 + 70 * norm).astype(np.uint8)
        rgba[cloud, 0] = gray
        rgba[cloud, 1] = np.rint(192 + 63 * norm).astype(np.uint8)
        rgba[cloud, 2] = np.rint(202 + 53 * norm).astype(np.uint8)
        rgba[cloud, 3] = np.rint(45 + 195 * norm).astype(np.uint8)
    _atomic_save_png(Image.fromarray(rgba, mode="RGBA"), out_path)


def _nearest_hub(lat: float, lon: float) -> str:
    best_name, best_d2 = "Arkansas", 1e9
    cos_lat = math.cos(math.radians(lat))
    for name, hlat, hlon in AR_HUBS:
        d2 = (lat - hlat) ** 2 + ((lon - hlon) * cos_lat) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_name = name
    return best_name


def _eval_lgb_trees_vec(trees: list[dict], X: np.ndarray) -> np.ndarray:
    out = np.zeros(len(X), dtype=np.float64)
    all_idx = np.arange(len(X))
    for t in trees:
        def _walk(nd: dict, idxs: np.ndarray) -> None:
            if "v" in nd:
                out[idxs] += float(nd["v"])
                return
            m = X[idxs, int(nd["f"])] <= float(nd["t"])
            if np.any(m):
                _walk(nd["l"], idxs[m])
            if np.any(~m):
                _walk(nd["r"], idxs[~m])

        _walk(t, all_idx)
    return out


def _load_ci_dem_tiles(cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load or build cached 64x64 tile_elev_kft & tile_relief_ft from ar_dem_grid.bin."""
    cpath = cache_dir / "goes_ci_dem64_v1.npz"
    if cpath.exists():
        try:
            with np.load(cpath, allow_pickle=False) as z:
                return z["elev_kft"].copy(), z["relief_ft"].copy()
        except Exception:
            cpath.unlink(missing_ok=True)
    dem_path = _REPO_DATA_DIR / "ar_dem_grid.bin"
    if not dem_path.exists():
        return np.full((CI_TILES, CI_TILES), 0.45, dtype=np.float32), np.full((CI_TILES, CI_TILES), 120.0, dtype=np.float32)
    raw = dem_path.read_bytes()
    rows, cols = struct.unpack_from("<II", raw, 8)
    lat_min_d, lon_min_d, dlat, dlon = struct.unpack_from("<ffff", raw, 16)
    elev = np.frombuffer(raw, dtype="<i2", offset=32, count=rows * cols).reshape((rows, cols)).astype(np.float32)
    lats = np.linspace(CI_LAT_MAX, CI_LAT_MIN, CI_GRID_256, dtype=np.float32)
    lons = np.linspace(CI_LON_MIN, CI_LON_MAX, CI_GRID_256, dtype=np.float32)
    rf = np.clip((lats - lat_min_d) / dlat, 0.0, rows - 1.001)
    cf = np.clip((lons - lon_min_d) / dlon, 0.0, cols - 1.001)
    r0 = np.floor(rf).astype(np.int32)
    c0 = np.floor(cf).astype(np.int32)
    r1 = np.minimum(r0 + 1, rows - 1)
    c1 = np.minimum(c0 + 1, cols - 1)
    fr = (rf - r0)[:, None]
    fc = (cf - c0)[None, :]
    elev_256 = (
        elev[r0[:, None], c0[None, :]] * (1.0 - fr) * (1.0 - fc)
        + elev[r0[:, None], c1[None, :]] * (1.0 - fr) * fc
        + elev[r1[:, None], c0[None, :]] * fr * (1.0 - fc)
        + elev[r1[:, None], c1[None, :]] * fr * fc
    ).astype(np.float32)
    tiles = elev_256.reshape(CI_TILES, 4, CI_TILES, 4)
    elev_kft = (tiles.mean(axis=(1, 3)) / 1000.0).astype(np.float32)
    relief_ft = (tiles.max(axis=(1, 3)) - tiles.min(axis=(1, 3))).astype(np.float32)
    tmp = cache_dir / f".goes_ci_dem64_{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp, elev_kft=elev_kft, relief_ft=relief_ft)
        os.replace(tmp, cpath)
    except Exception:
        tmp.unlink(missing_ok=True)
    return elev_kft, relief_ft


def _build_or_load_mrms256_lut(cache_dir: Path, ds) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    lut_path = cache_dir / "goes_mrms256_lut_v1.npz"
    if lut_path.exists():
        try:
            with np.load(lut_path, allow_pickle=False) as z:
                return (
                    z["rel_r"].copy(),
                    z["rel_c"].copy(),
                    int(z["r0"]),
                    int(z["r1"]),
                    int(z["c0"]),
                    int(z["c1"]),
                )
        except Exception:
            lut_path.unlink(missing_ok=True)
    x_arr = np.asarray(ds.variables["x"][:], dtype=np.float64)
    y_arr = np.asarray(ds.variables["y"][:], dtype=np.float64)
    proj = ds.variables["goes_imager_projection"]
    lats = np.linspace(CI_LAT_MAX, CI_LAT_MIN, CI_GRID_256, dtype=np.float64)
    lons = np.linspace(CI_LON_MIN, CI_LON_MAX, CI_GRID_256, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    xr, yr = _latlon_to_abi_xy(lat2d, lon2d, proj)
    cols = np.clip(np.rint((xr - float(x_arr[0])) / float(x_arr[1] - x_arr[0])).astype(np.int32), 0, len(x_arr) - 1)
    rows = np.clip(np.rint((yr - float(y_arr[0])) / float(y_arr[1] - y_arr[0])).astype(np.int32), 0, len(y_arr) - 1)
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    rel_r, rel_c = (rows - r0).astype(np.int32), (cols - c0).astype(np.int32)
    tmp = cache_dir / f".goes_mrms256_lut_{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp, rel_r=rel_r, rel_c=rel_c, r0=r0, r1=r1, c0=c0, c1=c1)
        os.replace(tmp, lut_path)
    except Exception:
        tmp.unlink(missing_ok=True)
    return rel_r, rel_c, r0, r1, c0, c1


def _load_live_radar_echo_tiles_64(out_dir: Path, shm_root: Path) -> tuple[np.ndarray, np.ndarray, bool]:
    """Load freshest <30m live 1 km MRMS RALA (from RAM cache, nowcast_ar128.bin, or mrms_ar128.bin) for pre-radar gating."""
    now_s = time.time()
    nc_frames = shm_root / "nowcast_frames"
    if nc_frames.is_dir():
        try:
            cands = [
                p for p in nc_frames.glob("rala_MRMS_*.npy")
                if not p.name.startswith("rala_hr_") and (now_s - p.stat().st_mtime) <= 1800
            ]
            if cands:
                latest_np = max(cands, key=lambda p: p.stat().st_mtime)
                arr256 = np.load(latest_np, allow_pickle=False).astype(np.float32)
                if arr256.shape == (CI_GRID_256, CI_GRID_256):
                    z_tile = arr256.reshape(CI_TILES, 4, CI_TILES, 4).max(axis=(1, 3))
                    z_nbr = maximum_filter(z_tile, size=3, mode="nearest")
                    return z_tile, z_nbr, True
        except Exception:
            pass
    for bin_name, layer_cand in (("nowcast_ar128.bin", "f:000:dbz"), ("mrms_ar128.bin", "rala_dbz"), ("mrms_ar128.bin", "refl_dbz")):
        raster_bin = out_dir / "rasters" / bin_name
        if not raster_bin.exists():
            continue
        try:
            if (now_s - raster_bin.stat().st_mtime) <= 1800:
                raw = raster_bin.read_bytes()
                if raw[:4] == b"HWN1":
                    hlen = struct.unpack_from("<I", raw, 4)[0]
                    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
                    layers = hdr.get("layers") or []
                    if layer_cand in layers:
                        idx = layers.index(layer_cand)
                        gn = int(hdr.get("grid_n", 128))
                        off = 8 + hlen + idx * gn * gn * 4
                        dbz_128 = np.frombuffer(raw, dtype="<f4", offset=off, count=gn * gn).reshape((gn, gn))
                        dbz_pool = maximum_filter(np.nan_to_num(dbz_128, nan=0.0), size=2, mode="nearest")
                        lats64 = np.linspace(CI_LAT_MAX, CI_LAT_MIN, CI_TILES, dtype=np.float32)
                        lons64 = np.linspace(CI_LON_MIN, CI_LON_MAX, CI_TILES, dtype=np.float32)
                        dn, ds_b = float(hdr["dom_north"]), float(hdr["dom_south"])
                        dw, de = float(hdr["dom_west"]), float(hdr["dom_east"])
                        rr = np.clip(np.rint((dn - lats64) / max(dn - ds_b, 1e-5) * (gn - 1)).astype(np.int32), 0, gn - 1)
                        cc = np.clip(np.rint((lons64 - dw) / max(de - dw, 1e-5) * (gn - 1)).astype(np.int32), 0, gn - 1)
                        z_tile = dbz_pool[rr[:, None], cc[None, :]].astype(np.float32)
                        return z_tile, maximum_filter(z_tile, size=3, mode="nearest"), True
        except Exception:
            pass
    zeros = np.zeros((CI_TILES, CI_TILES), dtype=np.float32)
    return zeros, zeros, False


def _load_live_ci_boundary_layer_64(
    out_dir: Path,
    tile_elev_kft: np.ndarray,
    scan_dt: datetime,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None, np.ndarray | None]:
    """
    Loads live <3h `rtma_ar128.bin` (2.5 km 2m T & Td) + `hrrr_ar128.bin` (3 km 10m wind + `muli`/`cape03` capping)
    and computes the exact 4 mesoscale boundary-layer CI v2 grids (`theta_e_k`, `dew_dep_c`, `moisture_conv`, `theta_e_grad`)
    matching `training/scripts/train_pre_radar_ci_v2.py::compute_ci_mesoscale_boundary_features` 1-to-1.
    Returns `( (theta_e, dew_dep, mfc, te_grad), cap_suppress_mask_64 )`, or `(None, None)` if NWP rasters are absent.
    """
    now_s = time.time()
    rasters_dir = out_dir / "rasters"
    lats64 = np.linspace(CI_LAT_MAX, CI_LAT_MIN, CI_TILES, dtype=np.float32)
    lons64 = np.linspace(CI_LON_MIN, CI_LON_MAX, CI_TILES, dtype=np.float32)

    def _read_hwn1_layers(path: Path, max_age_s: float) -> tuple[dict, bytes] | None:
        if not path.exists():
            return None
        try:
            if (now_s - path.stat().st_mtime) > max_age_s:
                return None
            raw = path.read_bytes()
            if len(raw) < 16 or raw[:4] != b"HWN1":
                return None
            hlen = struct.unpack_from("<I", raw, 4)[0]
            hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
            return hdr, raw
        except Exception:
            return None

    def _sample_plane_64(hdr: dict, raw: bytes, lname: str) -> np.ndarray | None:
        layers = hdr.get("layers") or []
        if lname not in layers:
            return None
        idx = layers.index(lname)
        gn = int(hdr.get("grid_n", 128))
        hlen = struct.unpack_from("<I", raw, 4)[0]
        off = 8 + hlen + idx * gn * gn * 4
        if off + gn * gn * 4 > len(raw):
            return None
        arr = np.frombuffer(raw, dtype="<f4", offset=off, count=gn * gn).reshape((gn, gn))
        dn, ds_b = float(hdr["dom_north"]), float(hdr["dom_south"])
        dw, de = float(hdr["dom_west"]), float(hdr["dom_east"])
        rr = np.clip(np.rint((dn - lats64) / max(dn - ds_b, 1e-5) * (gn - 1)).astype(np.int32), 0, gn - 1)
        cc = np.clip(np.rint((lons64 - dw) / max(de - dw, 1e-5) * (gn - 1)).astype(np.int32), 0, gn - 1)
        return arr[rr[:, None], cc[None, :]].astype(np.float64)

    t_f_64: np.ndarray | None = None
    td_f_64: np.ndarray | None = None
    u_ms_64: np.ndarray | None = None
    v_ms_64: np.ndarray | None = None
    cap_mask_64: np.ndarray | None = None

    rtma_pair = _read_hwn1_layers(rasters_dir / "rtma_ar128.bin", 7200.0)
    if rtma_pair is not None:
        t_f_64 = _sample_plane_64(rtma_pair[0], rtma_pair[1], "temp_f")
        td_f_64 = _sample_plane_64(rtma_pair[0], rtma_pair[1], "dewpoint_f")

    hrrr_pair = _read_hwn1_layers(rasters_dir / "hrrr_ar128.bin", 14400.0)
    if hrrr_pair is not None:
        hhdr, hraw = hrrr_pair
        hlayers = hhdr.get("layers") or []
        # Find hourly prefix `h:YYYY-MM-DDTHH:00` (written in America/Chicago Central Time by `hrrr_worker.py`)
        # closest to `scan_dt` using exact DST-aware `ZoneInfo("America/Chicago")` epoch comparison!
        ct_tz = ZoneInfo("America/Chicago")
        target_utc_ep = scan_dt.timestamp()
        hr_prefixes = sorted({l.rsplit(":", 1)[0] for l in hlayers if l.startswith("h:") and l.endswith(":wind_mph")})
        chosen_pref = hr_prefixes[0] if hr_prefixes else None
        best_diff = 1e18
        for pref in hr_prefixes:
            try:
                ts_str = pref[2:]  # YYYY-MM-DDTHH:00 in America/Chicago
                ep_ct = datetime.strptime(ts_str, "%Y-%m-%dT%H:%M").replace(tzinfo=ct_tz).timestamp()
                df_s = abs(ep_ct - target_utc_ep)
                if df_s < best_diff:
                    best_diff = df_s
                    chosen_pref = pref
            except Exception:
                continue
        if chosen_pref is not None:
            if t_f_64 is None:
                t_f_64 = _sample_plane_64(hhdr, hraw, f"{chosen_pref}:temp_f")
            if td_f_64 is None:
                td_f_64 = _sample_plane_64(hhdr, hraw, f"{chosen_pref}:dew_f")
            w_mph = _sample_plane_64(hhdr, hraw, f"{chosen_pref}:wind_mph")
            w_dir = _sample_plane_64(hhdr, hraw, f"{chosen_pref}:wind_dir_deg")
            if w_mph is not None and w_dir is not None:
                w_ms = np.clip(np.nan_to_num(w_mph, nan=4.0), 0.0, 60.0) * 0.44704
                dr_r = np.radians(np.nan_to_num(w_dir, nan=180.0))
                u_ms_64 = -w_ms * np.sin(dr_r)
                v_ms_64 = -w_ms * np.cos(dr_r)
        muli_64 = _sample_plane_64(hhdr, hraw, "muli")
        cape03_64 = _sample_plane_64(hhdr, hraw, "cape03")
        if muli_64 is not None and cape03_64 is not None:
            # Strong stable thermal cap (`MULI >= +4.0°C` and `0-3 km CAPE < 15 J/kg`) suppresses shallow warm-cloud false alarms
            cap_mask_64 = np.isfinite(muli_64) & (muli_64 >= 4.0) & np.isfinite(cape03_64) & (cape03_64 < 15.0)

    if (
        t_f_64 is None
        or td_f_64 is None
        or not np.any(np.isfinite(t_f_64))
        or not np.any(np.isfinite(td_f_64))
    ):
        return None, cap_mask_64
    if u_ms_64 is None or v_ms_64 is None:
        u_ms_64 = np.zeros((CI_TILES, CI_TILES), dtype=np.float64)
        v_ms_64 = np.zeros((CI_TILES, CI_TILES), dtype=np.float64)

    t_med_f = float(np.nanmedian(t_f_64))
    td_med_f = float(np.nanmedian(td_f_64))
    t_c = (np.nan_to_num(t_f_64, nan=t_med_f) - 32.0) * (5.0 / 9.0)
    td_c = (np.nan_to_num(td_f_64, nan=td_med_f) - 32.0) * (5.0 / 9.0)
    tc = gaussian_filter(np.clip(t_c, -35.0, 46.0), sigma=1.1, mode="nearest")
    tdc = np.minimum(tc, gaussian_filter(np.clip(td_c, -45.0, 32.0), sigma=1.1, mode="nearest"))
    u = gaussian_filter(np.clip(np.nan_to_num(u_ms_64, nan=0.0), -35.0, 35.0), sigma=1.1, mode="nearest")
    v = gaussian_filter(np.clip(np.nan_to_num(v_ms_64, nan=0.0), -35.0, 35.0), sigma=1.1, mode="nearest")

    p_hpa = 1013.25 * np.power(np.clip(1.0 - 0.006875 * tile_elev_kft.astype(np.float64), 0.70, 1.02), 5.2558)
    e_hpa = 6.112 * np.exp((17.67 * tdc) / (tdc + 243.5))
    q_gkg = (622.0 * e_hpa) / np.maximum(p_hpa - 0.378 * e_hpa, 100.0)
    r_kgkg = np.clip(q_gkg * 1e-3, 1e-5, 0.040)

    tk = tc + 273.15
    tdk = tdc + 273.15
    t_lcl = 1.0 / (1.0 / np.maximum(tdk - 56.0, 180.0) + np.log(np.maximum(tk / np.maximum(tdk, 180.0), 1.0)) / 800.0) + 56.0
    theta = tk * np.power(1000.0 / p_hpa, 0.2854 * (1.0 - 0.28 * r_kgkg))
    theta_e = np.clip(theta * np.exp((3.376 / np.maximum(t_lcl, 200.0) - 0.00254) * q_gkg * (1.0 + 0.81 * r_kgkg)), 250.0, 395.0)
    dew_dep_c = np.clip(tc - tdc, 0.0, 35.0)

    dy_m = ((CI_LAT_MAX - CI_LAT_MIN) / (CI_TILES - 1)) * 111_132.0
    dx_m = ((CI_LON_MAX - CI_LON_MIN) / (CI_TILES - 1)) * 111_320.0 * math.cos(math.radians(0.5 * (CI_LAT_MAX + CI_LAT_MIN)))
    dqu_dx = np.gradient(q_gkg * u, dx_m, axis=1)
    dqv_dy = -np.gradient(q_gkg * v, dy_m, axis=0)
    mfc_1e4 = np.clip(-(dqu_dx + dqv_dy) * 1e4, -25.0, 25.0)
    dte_dx = np.gradient(theta_e, dx_m, axis=1)
    dte_dy = -np.gradient(theta_e, dy_m, axis=0)
    te_grad_100km = np.clip(np.hypot(dte_dx, dte_dy) * 1e5, 0.0, 35.0)

    return (
        (
            theta_e.astype(np.float32),
            dew_dep_c.astype(np.float32),
            mfc_1e4.astype(np.float32),
            te_grad_100km.astype(np.float32),
        ),
        cap_mask_64,
    )


def _render_ci_png(ci_prob_64: np.ndarray, disp_lats_1d: np.ndarray, disp_lons_1d: np.ndarray, out_path: Path) -> None:
    """Render calibrated GOES-19 Pre-Radar Convective Initiation probability (0..100%) onto Web-Mercator PNG."""
    img_pil = Image.fromarray(np.clip(ci_prob_64, 0.0, 100.0).astype(np.float32), mode="F")
    # Map display lat/lon bounds into CI 64x64 grid coordinates via smooth bilinear sampling
    rf = np.clip((CI_LAT_MAX - disp_lats_1d) / (CI_LAT_MAX - CI_LAT_MIN) * (CI_TILES - 1), 0.0, CI_TILES - 1.001)
    cf = np.clip((disp_lons_1d - CI_LON_MIN) / (CI_LON_MAX - CI_LON_MIN) * (CI_TILES - 1), 0.0, CI_TILES - 1.001)
    r0 = np.floor(rf).astype(np.int32)
    c0 = np.floor(cf).astype(np.int32)
    r1 = np.minimum(r0 + 1, CI_TILES - 1)
    c1 = np.minimum(c0 + 1, CI_TILES - 1)
    fr = (rf - r0)[:, None]
    fc = (cf - c0)[None, :]
    arr = np.asarray(img_pil, dtype=np.float32)
    prob = (
        arr[r0[:, None], c0[None, :]] * (1.0 - fr) * (1.0 - fc)
        + arr[r0[:, None], c1[None, :]] * (1.0 - fr) * fc
        + arr[r1[:, None], c0[None, :]] * fr * (1.0 - fc)
        + arr[r1[:, None], c1[None, :]] * fr * fc
    )
    rgba = np.zeros((len(disp_lats_1d), len(disp_lons_1d), 4), dtype=np.uint8)
    stops = [
        (12.0, (251, 191, 36, 0)),
        (20.0, (251, 191, 36, 135)),
        (35.0, (249, 115, 22, 190)),
        (50.0, (239, 68, 68, 225)),
        (70.0, (217, 70, 239, 245)),
        (90.0, (255, 255, 255, 255)),
    ]
    for i in range(len(stops) - 1):
        p0, col0 = stops[i]
        p1, col1 = stops[i + 1]
        m = (prob >= p0) & (prob < p1)
        if not np.any(m):
            continue
        t = np.clip((prob[m] - p0) / max(p1 - p0, 1e-5), 0.0, 1.0)
        for ch in range(4):
            rgba[m, ch] = np.rint(col0[ch] + t * (col1[ch] - col0[ch])).astype(np.uint8)
    hi = prob >= stops[-1][0]
    if np.any(hi):
        rgba[hi] = stops[-1][1]
    _atomic_save_png(Image.fromarray(rgba, mode="RGBA"), out_path)


def _prune_old_goes_files(out_dir: Path, img_dir: Path, keep_stamps: set[str]) -> None:
    now = time.time()
    cutoff = now - 9000  # Keep ~2.5 hours of rendered GOES PNGs & GLM buckets
    tmp_cutoff = now - 600  # Clean orphaned temp dotfiles > 10 min old
    for folder, prefix in ((img_dir, "goes_"), (out_dir, "goes_glm_")):
        try:
            for p in folder.iterdir():
                if p.name.startswith(".goes_"):
                    try:
                        if p.is_file() and p.stat().st_mtime < tmp_cutoff:
                            p.unlink(missing_ok=True)
                    except FileNotFoundError:
                        pass
                    continue
                if not p.name.startswith(prefix):
                    continue
                if any(st in p.name for st in keep_stamps):
                    continue
                try:
                    if p.is_file() and p.stat().st_mtime < cutoff:
                        p.unlink(missing_ok=True)
                except FileNotFoundError:
                    continue
        except Exception:
            pass


def _atomic_write_json(path: Path, data: object) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp.json"
    try:
        tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)


def _match_nearest_key(target_dt: datetime, indexed: list[tuple[datetime, str]], max_delta_s: int = 180) -> str | None:
    best_key = None
    best_diff = max_delta_s + 1
    for dt, key in indexed:
        diff = abs((dt - target_dt).total_seconds())
        if diff < best_diff:
            best_diff = diff
            best_key = key
    return best_key


def _decode_glm_bucket(raws: list[bytes | None], max_points: int = 180) -> tuple[list[dict], int]:
    points: list[dict] = []
    total = 0
    n_files = max(len(raws), 1)
    for idx, raw_g in enumerate(raws):
        if not raw_g:
            continue
        age_min = round((n_files - 1 - idx) * (5.0 / n_files), 1)
        try:
            with netCDF4.Dataset("glm_hist.nc", memory=raw_g) as dsg:
                fl_lat = np.ma.filled(dsg.variables["flash_lat"][:], np.nan).astype(np.float32)
                fl_lon = np.ma.filled(dsg.variables["flash_lon"][:], np.nan).astype(np.float32)
                fl_en = (
                    np.ma.filled(dsg.variables["flash_energy"][:], 0.0).astype(np.float64)
                    if "flash_energy" in dsg.variables
                    else np.zeros_like(fl_lat, dtype=np.float64)
                )
                mask = (
                    np.isfinite(fl_lat)
                    & np.isfinite(fl_lon)
                    & (fl_lat >= DOM_SOUTH)
                    & (fl_lat <= DOM_NORTH)
                    & (fl_lon >= DOM_WEST)
                    & (fl_lon <= DOM_EAST)
                )
                idxs = np.nonzero(mask)[0]
                total += int(len(idxs))
                for i in idxs:
                    en_val = float(fl_en[i]) * 1e15
                    points.append({
                        "lat": round(float(fl_lat[i]), 4),
                        "lon": round(float(fl_lon[i]), 4),
                        "energy_fj": round(en_val, 1) if math.isfinite(en_val) else 0.0,
                        "age_min": age_min,
                    })
        except Exception:
            continue
    if len(points) > max_points:
        points.sort(key=lambda p: p["age_min"])
        points = points[:max_points]
    return points, total


def main() -> None:
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shm_root = _shm_radar_root(out_dir)
    img_dir = shm_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    sess = _make_session()
    now_utc = datetime.now(timezone.utc)

    # 1. Discover latest GOES-19 ABI-L2-CMIPC, ABI-L2-FDCC, and GLM-L2-LCFA keys (current + prior 2 hours)
    hours_to_check = [now_utc, now_utc - timedelta(hours=1), now_utc - timedelta(hours=2)]
    cmi_keys: list[str] = []
    fdcc_keys: list[str] = []
    glm_keys: list[str] = []

    def _list_all(prod: str) -> list[str]:
        found = []
        for dt in reversed(hours_to_check):
            try:
                found.extend(_list_s3_keys(sess, prod, dt, timeout=10))
            except Exception:
                continue
        return sorted(found)

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_cmi = ex.submit(_list_all, "ABI-L2-CMIPC")
        f_fdcc = ex.submit(_list_all, "ABI-L2-FDCC")
        f_glm = ex.submit(_list_all, "GLM-L2-LCFA")
        cmi_keys = f_cmi.result()
        fdcc_keys = f_fdcc.result()
        glm_keys = f_glm.result()

    # Match ABI Mode 6 (default) as well as Mode 3 (flex) & Mode 4 (continuous full disk)
    c13_keys = [k for k in cmi_keys if any(tag in k for tag in ("M6C13", "M3C13", "M4C13"))]
    c07_keys = [k for k in cmi_keys if any(tag in k for tag in ("M6C07", "M3C07", "M4C07"))]
    c02_keys = [k for k in cmi_keys if any(tag in k for tag in ("M6C02", "M3C02", "M4C02"))]
    if not c13_keys:
        raise RuntimeError("No GOES-19 ABI-L2-CMIPC Band 13 scans available on NOAA AWS S3")

    latest_c13 = c13_keys[-1]
    scan_dt = _parse_scan_utc(latest_c13) or now_utc
    c13_indexed = [(dt_c, k) for k in c13_keys[:-1] if (dt_c := _parse_scan_utc(k)) is not None]
    prev_c13 = _match_nearest_key(scan_dt - timedelta(minutes=15), c13_indexed, max_delta_s=540) or (
        c13_keys[-4] if len(c13_keys) >= 4 else (c13_keys[0] if len(c13_keys) >= 2 else None)
    )
    prev30_c13 = _match_nearest_key(scan_dt - timedelta(minutes=30), c13_indexed, max_delta_s=540) or prev_c13
    prev45_c13 = _match_nearest_key(scan_dt - timedelta(minutes=45), c13_indexed, max_delta_s=540) or prev30_c13
    latest_c07 = c07_keys[-1] if c07_keys else None
    # Fetch last 3 consecutive ABI-L2-FDCC scans (~15 min) for multi-frame fire persistence filtering!
    recent_fdcc_keys = fdcc_keys[-3:] if fdcc_keys else []
    sun_elev = _solar_elevation_deg(34.80, -92.20, scan_dt)
    is_daytime = sun_elev >= 5.0
    # Fetch Band 2 whenever sun_elev >= 0.0° so eastern/western limbs (SZA <= 85°) near dawn/dusk have albedo gating
    has_sunlit_limb = sun_elev >= 0.0
    latest_c02 = c02_keys[-1] if (has_sunlit_limb and c02_keys) else None

    # Schultz et al. (2009–2017) 14-minute (seven 2-minute bins) storm-object 2σ GLM Lightning Jump!
    glm_with_ts = [(dt, k) for k in glm_keys if (dt := _parse_scan_utc(k)) is not None]
    glm_anchor = max(scan_dt, glm_with_ts[-1][0]) if glm_with_ts else scan_dt
    t_5m = glm_anchor - timedelta(minutes=5)
    t_10m = glm_anchor - timedelta(minutes=10)
    t_14m = glm_anchor - timedelta(minutes=14)
    recent_glm_14m = [(dt, k) for dt, k in glm_with_ts if t_14m < dt <= glm_anchor]
    recent_glm_5m = [k for dt, k in recent_glm_14m if dt > t_5m]
    # Sample every 2nd file in the 5..14m history window so download stays fast (<2s);
    # per-bin rates normalize strictly by actual decoded 20s file counts (`bin_files[b] / 3.0` min).
    older_glm_5_14m = [(dt, k) for dt, k in recent_glm_14m if dt <= t_5m]
    older_sample = older_glm_5_14m[::2] if len(older_glm_5_14m) > 12 else older_glm_5_14m
    if not recent_glm_5m and glm_keys:
        recent_glm_5m = glm_keys[-15:]

    def _download(key: str | None) -> bytes | None:
        if not key:
            return None
        try:
            with sess.get(f"{GOES_S3_BASE}/{key}", timeout=20, stream=True) as r:
                r.raise_for_status()
                return _read_bounded(r, 64 * 1024 * 1024)
        except Exception:
            return None

    # Parallel download of ABI bands + 3 consecutive FDCC frames + GLM files (+ cached 30m/45m Band 13 for Pre-Radar CI)
    ci_frame_cache = shm_root / "goes_ci_frames"
    ci_frame_cache.mkdir(parents=True, exist_ok=True)
    for old_cf in ci_frame_cache.glob("*.npy"):
        try:
            if (t_start - old_cf.stat().st_mtime) > 5400:
                old_cf.unlink()
        except OSError:
            pass

    def _ci_cached_path(key: str | None) -> Path | None:
        if not key:
            return None
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(key).name)
        return ci_frame_cache / f"tb256_{safe}.npy"

    need_dl_30 = prev30_c13 and prev30_c13 not in (latest_c13, prev_c13) and not (_ci_cached_path(prev30_c13) or Path("/nonexistent")).exists()
    need_dl_45 = prev45_c13 and prev45_c13 not in (latest_c13, prev_c13, prev30_c13) and not (_ci_cached_path(prev45_c13) or Path("/nonexistent")).exists()

    glm_fallback_unparseable = False
    with ThreadPoolExecutor(max_workers=14) as ex:
        fut_c13 = ex.submit(_download, latest_c13)
        fut_c13_prev = ex.submit(_download, prev_c13)
        fut_c13_30 = ex.submit(_download, prev30_c13) if need_dl_30 else None
        fut_c13_45 = ex.submit(_download, prev45_c13) if need_dl_45 else None
        fut_c07 = ex.submit(_download, latest_c07)
        fut_c02 = ex.submit(_download, latest_c02)
        futs_fdcc = [ex.submit(_download, k) for k in recent_fdcc_keys]
        futs_glm_cur = [(dt_g, ex.submit(_download, k)) for dt_g, k in recent_glm_14m if dt_g > t_5m]
        if not futs_glm_cur:
            futs_glm_cur = []
            for k in recent_glm_5m:
                dt_k = _parse_scan_utc(k)
                if dt_k is None:
                    glm_fallback_unparseable = True
                    futs_glm_cur.append((glm_anchor, ex.submit(_download, k)))
                else:
                    futs_glm_cur.append((dt_k, ex.submit(_download, k)))
        futs_glm_old = [(dt_g, ex.submit(_download, k)) for dt_g, k in older_sample]

        raw_c13 = fut_c13.result()
        raw_c13_prev = fut_c13_prev.result()
        raw_c13_30 = fut_c13_30.result() if fut_c13_30 is not None else None
        raw_c13_45 = fut_c13_45.result() if fut_c13_45 is not None else None
        raw_c07 = fut_c07.result()
        raw_c02 = fut_c02.result()
        raw_fdcc_list = [f.result() for f in futs_fdcc]
        glm_cur_items = [(dt_g, f.result()) for dt_g, f in futs_glm_cur]
        glm_old_items = [(dt_g, f.result()) for dt_g, f in futs_glm_old]

    if not raw_c13:
        raise RuntimeError("Failed to download GOES-19 Band 13 file")

    stamp = scan_dt.strftime("%Y%m%d_%H%M")

    # 2. Decode Band 13 Clean IR (2 km) + build/load cached Arkansas LUTs (+ 256x256 MRMS Pre-Radar CI LUT)
    with netCDF4.Dataset("c13.nc", memory=raw_c13) as ds13:
        rows_2k, cols_2k = _build_or_load_lut(out_dir, ds13, "2km", DISP_H, DISP_W)
        qrows, qcols = _build_or_load_latlon_grid_lut(out_dir, ds13)
        ci_rel_r, ci_rel_c, ci_r0, ci_r1, ci_c0, ci_c1 = _build_or_load_mrms256_lut(out_dir, ds13)
        cmi13 = ds13.variables["CMI"]
        # Read only bounding box slice of ABI array for blazing speed!
        r_min = int(min(rows_2k.min(), qrows.min(), ci_r0))
        r_max = int(max(rows_2k.max(), qrows.max(), ci_r1 - 1)) + 1
        c_min = int(min(cols_2k.min(), qcols.min(), ci_c0))
        c_max = int(max(cols_2k.max(), qcols.max(), ci_c1 - 1)) + 1
        sub13 = np.ma.filled(cmi13[r_min:r_max, c_min:c_max], np.nan).astype(np.float32) - 273.15
        ir_disp = sub13[rows_2k - r_min, cols_2k - c_min]
        ir_grid = sub13[qrows - r_min, qcols - c_min]
        tb0_256 = np.clip(
            np.nan_to_num(sub13[(ci_r0 - r_min) + ci_rel_r, (ci_c0 - c_min) + ci_rel_c], nan=20.0),
            -80.0,
            20.0,
        ).astype(np.float32)

    def _save_ci_tb256(key: str | None, arr256: np.ndarray) -> None:
        cp = _ci_cached_path(key)
        if cp is None:
            return
        tmp = cp.parent / f".{cp.name}.{os.getpid()}.tmp.npy"
        try:
            np.save(tmp, arr256)
            os.replace(tmp, cp)
        except Exception:
            tmp.unlink(missing_ok=True)

    def _load_or_decode_ci_tb256(key: str | None, raw_bytes: bytes | None, fallback: np.ndarray) -> np.ndarray:
        cp = _ci_cached_path(key)
        if cp is not None and cp.exists():
            try:
                a = np.load(cp, allow_pickle=False)
                if a.shape == (CI_GRID_256, CI_GRID_256):
                    return np.clip(a, -80.0, 20.0).astype(np.float32)
            except Exception:
                cp.unlink(missing_ok=True)
        if raw_bytes:
            try:
                with netCDF4.Dataset("c13_ci.nc", memory=raw_bytes) as dsc:
                    sub_c = np.ma.filled(dsc.variables["CMI"][ci_r0:ci_r1, ci_c0:ci_c1], np.nan).astype(np.float32) - 273.15
                    arr = np.clip(np.nan_to_num(sub_c[ci_rel_r, ci_rel_c], nan=20.0), -80.0, 20.0).astype(np.float32)
                    _save_ci_tb256(key, arr)
                    return arr
            except Exception:
                pass
        return fallback

    _save_ci_tb256(latest_c13, tb0_256)

    # Previous Band 13 (~15 min earlier) on NATIVE 2-km ABI subgrid (Bedka et al. overshooting-top & CI!)
    ir_cooling_max_c = 0.0
    ci_pixel_pct = 0.0
    tb15_256 = tb0_256
    if raw_c13_prev:
        try:
            with netCDF4.Dataset("c13p.nc", memory=raw_c13_prev) as ds13p:
                sub13p = np.ma.filled(ds13p.variables["CMI"][r_min:r_max, c_min:c_max], np.nan).astype(np.float32) - 273.15
                if sub13p.shape == sub13.shape:
                    # Native 2-km convective cooling rate (catches isolated 2-4 km towers missed by 32x32 subsample!)
                    cooling_2k = np.where((sub13 <= -10.0) & np.isfinite(sub13p), sub13p - sub13, 0.0)
                    ir_cooling_max_c = float(np.nanpercentile(cooling_2k, 99.8)) if cooling_2k.size else 0.0
                    ci_pixel_pct = float(np.mean(cooling_2k >= 8.0) * 100.0)
                    tb15_256 = np.clip(
                        np.nan_to_num(sub13p[(ci_r0 - r_min) + ci_rel_r, (ci_c0 - c_min) + ci_rel_c], nan=20.0),
                        -80.0,
                        20.0,
                    ).astype(np.float32)
                    _save_ci_tb256(prev_c13, tb15_256)
        except Exception:
            pass
    tb30_256 = _load_or_decode_ci_tb256(prev30_c13, raw_c13_30, tb15_256)
    tb45_256 = _load_or_decode_ci_tb256(prev45_c13, raw_c13_45, tb30_256)

    # 3. Decode Band 2 Visible (0.5 km, daytime only) FIRST so daytime fog rendering & metrics
    #    can gate strictly on visible albedo >= 0.30 (eliminates sunny-soil false daytime fog!)
    vis_img_name = None
    vis_albedo_disp: np.ndarray | None = None
    vis_albedo_grid = np.full((GRID_N, GRID_N), -1.0, dtype=np.float32)
    if raw_c02 and has_sunlit_limb:
        try:
            with netCDF4.Dataset("c02.nc", memory=raw_c02) as ds02:
                rows_05, cols_05 = _build_or_load_lut(out_dir, ds02, "05km", DISP_H, DISP_W)
                qrows_05, qcols_05 = _build_or_load_latlon_grid_lut(out_dir, ds02, tag="05km")
                r0_v = int(min(rows_05.min(), qrows_05.min()))
                r1_v = int(max(rows_05.max(), qrows_05.max())) + 1
                c0_v = int(min(cols_05.min(), qcols_05.min()))
                c1_v = int(max(cols_05.max(), qcols_05.max())) + 1
                sub02 = np.ma.filled(ds02.variables["CMI"][r0_v:r1_v, c0_v:c1_v], np.nan).astype(np.float32)
                vis_disp = sub02[rows_05 - r0_v, cols_05 - c0_v]
                if is_daytime:
                    vis_img_name = f"goes_vis_{stamp}.png"
                    _render_vis_png(vis_disp, sun_elev, img_dir / vis_img_name)

                cos_z = max(math.sin(math.radians(sun_elev)), 0.18)
                vis_albedo_disp = np.clip(vis_disp / cos_z, 0.0, 1.15).astype(np.float32)
                # Sample Band 2 onto the EXACT same 32x32 equirectangular DOM grid as IR/BTD
                vis_dom = sub02[qrows_05 - r0_v, qcols_05 - c0_v]
                vis_albedo_grid = np.clip(vis_dom / cos_z, 0.0, 1.15).astype(np.float32)
        except Exception:
            vis_img_name = None
            vis_albedo_disp = None

    # 4. Decode Band 7 SWIR (2 km) -> Per-pixel SZA Fog & Low-Stratus BTD = T13 - T7
    my_n_d, my_s_d = _mercator_y(DISP_NORTH), _mercator_y(DISP_SOUTH)
    disp_lats_1d = np.rad2deg(2.0 * np.arctan(np.exp(np.linspace(my_n_d, my_s_d, DISP_H, dtype=np.float64))) - math.pi / 2.0)
    disp_lons_1d = np.linspace(DISP_WEST, DISP_EAST, DISP_W, dtype=np.float64)
    disp_lat2d, disp_lon2d = np.meshgrid(disp_lats_1d, disp_lons_1d, indexing="ij")
    sza_disp = _solar_zenith_grid_deg(disp_lat2d, disp_lon2d, scan_dt)

    btd_disp = np.full_like(ir_disp, np.nan)
    btd_grid = np.full_like(ir_grid, np.nan)
    fog_img_name = None
    if raw_c07:
        try:
            with netCDF4.Dataset("c07.nc", memory=raw_c07) as ds07:
                sub07 = np.ma.filled(ds07.variables["CMI"][r_min:r_max, c_min:c_max], np.nan).astype(np.float32) - 273.15
                t07_disp = sub07[rows_2k - r_min, cols_2k - c_min]
                t07_grid = sub07[qrows - r_min, qcols - c_min]
                btd_disp = ir_disp - t07_disp
                btd_grid = ir_grid - t07_grid
                fog_img_name = f"goes_fog_{stamp}.png"
                _render_fog_png(
                    btd_disp,
                    ir_disp,
                    img_dir / fog_img_name,
                    is_daytime=is_daytime,
                    vis_albedo=vis_albedo_disp,
                    sza_grid=sza_disp,
                )
        except Exception:
            fog_img_name = None

    # Render Band 13 Clean IR PNG
    ir_img_name = f"goes_ir_{stamp}.png"
    _render_ir_png(ir_disp, img_dir / ir_img_name)

    # 5. Decode GLM-L2-LCFA real-time Total Lightning + Schultz et al. (2009–2017) Storm-Object 2σ Jump!
    # Bin flashes into 7 two-minute windows (bin 0 = t-14..t-12m ... bin 6 = t-2..t0m) per ~0.25° storm cell!
    lightning_points: list[dict] = []
    cur_flashes_total = 0
    prior_flashes_sampled = 0
    valid_prior_files = 0
    # cell_key -> [7 two-minute bin raw flash counts]; bin_files -> actual decoded 20s GLM files per bin
    cell_bins: dict[tuple[int, int], list[float]] = {}
    bin_files: list[int] = [0] * 7
    glm_ci_cur_256 = np.zeros((CI_GRID_256, CI_GRID_256), dtype=np.float32)
    glm_ci_prior_256 = np.zeros((CI_GRID_256, CI_GRID_256), dtype=np.float32)

    def _bin_idx(dt_g: datetime) -> int:
        age_min_f = max(0.0, (glm_anchor - dt_g).total_seconds() / 60.0)
        b = 6 - int(age_min_f // 2.0)
        return max(0, min(6, b))

    for idx, (dt_g, raw_g) in enumerate(glm_cur_items):
        if not raw_g:
            continue
        age_min = round(max(0.0, (glm_anchor - dt_g).total_seconds() / 60.0), 1)
        b_i = _bin_idx(dt_g)
        try:
            with netCDF4.Dataset("glm.nc", memory=raw_g) as dsg:
                fl_lat = np.ma.filled(dsg.variables["flash_lat"][:], np.nan).astype(np.float32)
                fl_lon = np.ma.filled(dsg.variables["flash_lon"][:], np.nan).astype(np.float32)
                fl_en = np.ma.filled(dsg.variables["flash_energy"][:], 0.0).astype(np.float64) if "flash_energy" in dsg.variables else np.zeros_like(fl_lat, dtype=np.float64)
                bin_files[b_i] += 1
                ci_m = np.isfinite(fl_lat) & np.isfinite(fl_lon) & (fl_lat >= CI_LAT_MIN) & (fl_lat <= CI_LAT_MAX) & (fl_lon >= CI_LON_MIN) & (fl_lon <= CI_LON_MAX)
                for ci_i in np.nonzero(ci_m)[0]:
                    rr_c = min(CI_GRID_256 - 1, max(0, int((CI_LAT_MAX - float(fl_lat[ci_i])) / (CI_LAT_MAX - CI_LAT_MIN) * (CI_GRID_256 - 1))))
                    cc_c = min(CI_GRID_256 - 1, max(0, int((float(fl_lon[ci_i]) - CI_LON_MIN) / (CI_LON_MAX - CI_LON_MIN) * (CI_GRID_256 - 1))))
                    glm_ci_cur_256[rr_c, cc_c] += 1.0
                mask = np.isfinite(fl_lat) & np.isfinite(fl_lon) & (fl_lat >= DOM_SOUTH) & (fl_lat <= DOM_NORTH) & (fl_lon >= DOM_WEST) & (fl_lon <= DOM_EAST)
                idxs = np.nonzero(mask)[0]
                cur_flashes_total += int(len(idxs))
                for i in idxs:
                    la_f, lo_f = float(fl_lat[i]), float(fl_lon[i])
                    ck = (int(round(la_f * 4.0)), int(round(lo_f * 4.0)))
                    cb = cell_bins.setdefault(ck, [0.0] * 7)
                    cb[b_i] += 1.0
                    en_val = float(fl_en[i]) * 1e15
                    lightning_points.append({
                        "lat": round(la_f, 4),
                        "lon": round(lo_f, 4),
                        "energy_fj": round(en_val, 1) if math.isfinite(en_val) else 0.0,
                        "age_min": age_min,
                    })
        except Exception:
            continue

    for dt_g, raw_g in glm_old_items:
        if not raw_g:
            continue
        b_i = _bin_idx(dt_g)
        in_prior_5m = dt_g > t_10m
        try:
            with netCDF4.Dataset("glmp.nc", memory=raw_g) as dsg:
                fl_lat = np.ma.filled(dsg.variables["flash_lat"][:], np.nan).astype(np.float32)
                fl_lon = np.ma.filled(dsg.variables["flash_lon"][:], np.nan).astype(np.float32)
                bin_files[b_i] += 1
                if in_prior_5m:
                    ci_m = np.isfinite(fl_lat) & np.isfinite(fl_lon) & (fl_lat >= CI_LAT_MIN) & (fl_lat <= CI_LAT_MAX) & (fl_lon >= CI_LON_MIN) & (fl_lon <= CI_LON_MAX)
                    for ci_i in np.nonzero(ci_m)[0]:
                        rr_c = min(CI_GRID_256 - 1, max(0, int((CI_LAT_MAX - float(fl_lat[ci_i])) / (CI_LAT_MAX - CI_LAT_MIN) * (CI_GRID_256 - 1))))
                        cc_c = min(CI_GRID_256 - 1, max(0, int((float(fl_lon[ci_i]) - CI_LON_MIN) / (CI_LON_MAX - CI_LON_MIN) * (CI_GRID_256 - 1))))
                        glm_ci_prior_256[rr_c, cc_c] += 1.0
                mask = np.isfinite(fl_lat) & np.isfinite(fl_lon) & (fl_lat >= DOM_SOUTH) & (fl_lat <= DOM_NORTH) & (fl_lon >= DOM_WEST) & (fl_lon <= DOM_EAST)
                idxs = np.nonzero(mask)[0]
                if in_prior_5m:
                    prior_flashes_sampled += int(len(idxs))
                    valid_prior_files += 1
                for i in idxs:
                    la_f, lo_f = float(fl_lat[i]), float(fl_lon[i])
                    ck = (int(round(la_f * 4.0)), int(round(lo_f * 4.0)))
                    cb = cell_bins.setdefault(ck, [0.0] * 7)
                    cb[b_i] += 1.0
        except Exception:
            continue

    prior_flashes_est = int(round(prior_flashes_sampled * (15.0 / max(valid_prior_files, 1)))) if valid_prior_files > 0 else 0

    # Schultz et al. (2009–2017) 2σ storm-object DFRDT algorithm:
    # Normalize each bin strictly by actual decoded 20s file duration (`bin_files[b] / 3.0` min),
    # require complete 7-bin history (`bin_files[6] >= 3` and `bin_files[0..5] >= 1`), and use
    # unbiased sample variance (ddof=1 -> /4.0) across the 5 prior DFRDTs.
    lightning_jump_cells: list[dict] = []
    if not glm_fallback_unparseable and bin_files[6] >= 3 and all(bin_files[b] >= 1 for b in range(6)):
        bin_dur_min = [bf / 3.0 for bf in bin_files]
        for (ck_lat, ck_lon), counts in cell_bins.items():
            rates = [counts[b] / bin_dur_min[b] for b in range(7)]  # unbiased flashes/min
            rate_now = rates[6]
            if rate_now < 10.0:
                continue
            dfrdts = [rates[j + 1] - rates[j] for j in range(6)]  # 5 prior diffs + dfrdts[5] = current jump
            cur_dfrdt = dfrdts[5]
            prior_diffs = dfrdts[:5]
            mu = sum(prior_diffs) / 5.0
            var = sum((x - mu) ** 2 for x in prior_diffs) / 4.0  # ddof=1 unbiased sample variance
            sigma = math.sqrt(var)
            # Schultz floor sigma >= 1.5 fl/min/2min so steady 0->10 doesn't divide by 0
            sigma_eff = max(sigma, 1.5)
            if cur_dfrdt >= 2.0 * sigma_eff and cur_dfrdt >= 4.0:
                la_c, lo_c = ck_lat / 4.0, ck_lon / 4.0
                lightning_jump_cells.append({
                    "lat": round(la_c, 3),
                    "lon": round(lo_c, 3),
                    "rate_fpm": round(rate_now, 1),
                    "sigma": round(cur_dfrdt / sigma_eff, 1),
                    "nearest_hub": _nearest_hub(la_c, lo_c),
                })
    lightning_jump_cells.sort(key=lambda c: c["sigma"], reverse=True)
    lightning_jump = len(lightning_jump_cells) > 0

    # Cap frontend lightning markers cleanly at 350 newest flashes so Leaflet stays 60fps during outbreaks
    if len(lightning_points) > 350:
        lightning_points.sort(key=lambda p: p["age_min"])
        lightning_points = lightning_points[:350]

    # 6. Decode ABI-L2-FDCC Active Fire Hotspots with Multi-Frame Persistence Filter (suppresses single-frame false alarms!)
    # High-confidence Processed/Saturated fire codes (10, 11, 30, 31) pass immediately; medium codes (13, 14, 33, 34)
    # require >= 2 detections across the last 3 consecutive scans (~15 min) within ~4 km (~0.04°)!
    HIGH_CONF_FIRE_CODES = {10, 11, 30, 31}
    frame_fire_lists: list[list[dict]] = []
    for f_idx, raw_fd in enumerate(raw_fdcc_list):
        if not raw_fd:
            continue
        pts_frame: list[dict] = []
        try:
            with netCDF4.Dataset(f"fdcc_{f_idx}.nc", memory=raw_fd) as dsf:
                mask_sub = np.ma.filled(dsf.variables["Mask"][r_min:r_max, c_min:c_max], 0).astype(np.int32)
                valid_codes = np.isin(mask_sub, list(FIRE_MASK_LABELS.keys()))
                fy, fx = np.nonzero(valid_codes)
                if len(fy) > 0:
                    x_arr = np.asarray(dsf.variables["x"][:], dtype=np.float64)
                    y_arr = np.asarray(dsf.variables["y"][:], dtype=np.float64)
                    proj = dsf.variables["goes_imager_projection"]
                    px_x = x_arr[c_min + fx]
                    px_y = y_arr[r_min + fy]
                    flats, flons = _abi_xy_to_latlon(px_x, px_y, proj)
                    pow_sub = np.ma.filled(dsf.variables["Power"][r_min:r_max, c_min:c_max], np.nan).astype(np.float32)
                    tmp_sub = np.ma.filled(dsf.variables["Temp"][r_min:r_max, c_min:c_max], np.nan).astype(np.float32)
                    for k in range(len(fy)):
                        la, lo = float(flats[k]), float(flons[k])
                        if not (DOM_SOUTH <= la <= DOM_NORTH and DOM_WEST <= lo <= DOM_EAST):
                            continue
                        code = int(mask_sub[fy[k], fx[k]])
                        frp = float(pow_sub[fy[k], fx[k]])
                        tk = float(tmp_sub[fy[k], fx[k]])
                        tf = (tk - 273.15) * 9.0 / 5.0 + 32.0 if math.isfinite(tk) and tk > 250.0 else None
                        pts_frame.append({
                            "lat": round(la, 4),
                            "lon": round(lo, 4),
                            "frp_mw": round(frp, 1) if math.isfinite(frp) else None,
                            "temp_f": round(tf, 0) if tf is not None else None,
                            "confidence": FIRE_MASK_LABELS.get(code, "Active Fire"),
                            "mask_code": code,
                            "nearest_hub": _nearest_hub(la, lo),
                        })
            frame_fire_lists.append(pts_frame)
        except Exception:
            pass

    fire_hotspots: list[dict] = []
    if frame_fire_lists:
        latest_fires = frame_fire_lists[-1]
        prior_frames = frame_fire_lists[:-1]
        for h in latest_fires:
            if h["mask_code"] in HIGH_CONF_FIRE_CODES or not prior_frames:
                h["persistent_frames"] = 1 + sum(
                    1 for pf in prior_frames
                    if any(abs(p["lat"] - h["lat"]) <= 0.045 and abs(p["lon"] - h["lon"]) <= 0.055 for p in pf)
                )
                fire_hotspots.append(h)
            else:
                hits_prior = sum(
                    1 for pf in prior_frames
                    if any(abs(p["lat"] - h["lat"]) <= 0.045 and abs(p["lon"] - h["lon"]) <= 0.055 for p in pf)
                )
                if hits_prior >= 1:
                    h["persistent_frames"] = 1 + hits_prior
                    fire_hotspots.append(h)
        fire_hotspots.sort(key=lambda h: h["frp_mw"] if h["frp_mw"] is not None else 0.0, reverse=True)
        fire_hotspots = fire_hotspots[:80]

    # 7. Compute Arkansas 32x32 cloud-fraction grid & summary stats (per-pixel SZA daytime vs nighttime BTD physics!)
    # Reference IR cloud threshold against the domain's warm clear-ground 85th percentile (capped -2..+12°C)
    # so cold 15°F winter clear ground is NOT misclassified as 41% overcast!
    valid_ir = ir_grid[np.isfinite(ir_grid)]
    clear_ground_ref = float(np.clip(np.percentile(valid_ir, 85) - 6.0, -4.0, 8.0)) if valid_ir.size else 5.0
    ir_cloud = np.clip((clear_ground_ref - np.nan_to_num(ir_grid, nan=15.0)) / 35.0, 0.0, 1.0) * 100.0
    lats_32 = np.linspace(DOM_NORTH, DOM_SOUTH, GRID_N, dtype=np.float64)
    lons_32 = np.linspace(DOM_WEST, DOM_EAST, GRID_N, dtype=np.float64)
    lat32_2d, lon32_2d = np.meshgrid(lats_32, lons_32, indexing="ij")
    sza_grid_32 = _solar_zenith_grid_deg(lat32_2d, lon32_2d, scan_dt)
    day_32 = sza_grid_32 <= 85.0
    night_32 = sza_grid_32 >= 89.0
    has_vis_grid = has_sunlit_limb and bool(np.any(vis_albedo_grid >= 0.0))

    if has_vis_grid:
        day_fog_32 = day_32 & np.isfinite(btd_grid) & (btd_grid <= -4.0) & (ir_grid > -15.0) & np.isfinite(vis_albedo_grid) & (vis_albedo_grid >= 0.30)
    else:
        day_fog_32 = np.zeros((GRID_N, GRID_N), dtype=bool)
    night_fog_32 = night_32 & np.isfinite(btd_grid) & (btd_grid >= 1.5) & (ir_grid > -22.0)
    fog_cloud = np.where(
        day_fog_32,
        np.clip((-btd_grid - 4.0) / 12.0, 0.0, 1.0) * 95.0,
        np.where(night_fog_32, np.clip((btd_grid - 1.5) / 5.0, 0.0, 1.0) * 95.0, 0.0),
    )
    if has_vis_grid:
        vis_cloud = np.where(day_32, np.clip((vis_albedo_grid - 0.16) / 0.44, 0.0, 1.0) * 100.0, 0.0)
        cloud_grid = np.fmax(vis_cloud, np.fmax(ir_cloud, fog_cloud))
    else:
        cloud_grid = np.fmax(ir_cloud, fog_cloud)

    # Compute coldest cloud top & Bedka overshooting tops on NATIVE 2-km sub13 (never misses narrow 2-4 km supercell OTs!)
    min_ir_c = float(np.nanmin(sub13)) if np.any(np.isfinite(sub13)) else 15.0
    cold_top_pct = float(np.mean(np.isfinite(sub13) & (sub13 <= -35.0)) * 100.0)
    overshoot_pct = float(np.mean(np.isfinite(sub13) & (sub13 <= -60.0)) * 100.0)
    day_fog_stat = (
        day_32 & np.isfinite(btd_grid) & (btd_grid <= -4.5) & (ir_grid > -15.0) & np.isfinite(vis_albedo_grid) & (vis_albedo_grid >= 0.30)
        if has_vis_grid
        else np.zeros((GRID_N, GRID_N), dtype=bool)
    )
    night_fog_stat = night_32 & np.isfinite(btd_grid) & (btd_grid >= 2.0) & (ir_grid > -22.0)
    fog_stratus_pct = float(np.mean(day_fog_stat | night_fog_stat) * 100.0)
    sw_mean = float(np.nanmean(cloud_grid)) if np.any(np.isfinite(cloud_grid)) else 0.0
    statewide_cloud_pct = sw_mean if math.isfinite(sw_mean) else 0.0

    # 7b. Empirically Calibrated GOES-19 Pre-Radar Convective Initiation (Mecikalski & Bedka 2006 / LightningCast)
    #     Evaluates `backend-rs/data/ar_goes_ci_lindap.json` strictly on pre-radar cumulus tiles (`Z < 20 dBZ` local,
    #     `< 28 dBZ` 30 km neighborhood, `Tb13 <= +8°C`) to predict 15-60 min radar storm initiation (`Z >= 35 dBZ`).
    ci_grid_32 = np.zeros((GRID_N, GRID_N), dtype=np.float32)
    ci_hotspots: list[dict] = []
    pre_radar_ci_max_pct = 0.0
    pre_radar_ci_cells = 0
    ci_img_name: str | None = None
    ci_model_path = _REPO_DATA_DIR / "ar_goes_ci_lindap.json"
    if ci_model_path.exists():
        try:
            ci_bundle = json.loads(ci_model_path.read_text(encoding="utf-8"))
            ci_cfg = ci_bundle.get("goes_pre_radar_ci") or {}
            if ci_cfg.get("enabled") and ci_cfg.get("trees"):
                tile_elev_kft, tile_relief_ft = _load_ci_dem_tiles(out_dir)
                z_now_tile, z_nbr_30km, has_live_radar = _load_live_radar_echo_tiles_64(out_dir, shm_root)

                if has_live_radar:
                    tb0_tiles = tb0_256.reshape(CI_TILES, 4, CI_TILES, 4)
                    tb0_min = tb0_tiles.min(axis=(1, 3))
                    tb0_mean = tb0_tiles.mean(axis=(1, 3))
                    tb0_std = tb0_tiles.std(axis=(1, 3))
                    tb0_amb = uniform_filter(tb0_mean, size=5, mode="nearest")
                    overshoot = tb0_amb - tb0_min

                    tb15_tiles = tb15_256.reshape(CI_TILES, 4, CI_TILES, 4)
                    cold_frac_now = uniform_filter((tb0_tiles <= -8.0).mean(axis=(1, 3)).astype(np.float32), size=3, mode="nearest")
                    cold_frac_15m = uniform_filter((tb15_tiles <= -8.0).mean(axis=(1, 3)).astype(np.float32), size=3, mode="nearest")
                    cold_area_growth = cold_frac_now - cold_frac_15m

                    prev1_track = -maximum_filter(-tb15_tiles.min(axis=(1, 3)), size=3, mode="nearest")
                    prev2_track = -maximum_filter(-tb30_256.reshape(CI_TILES, 4, CI_TILES, 4).min(axis=(1, 3)), size=3, mode="nearest")
                    prev3_track = -maximum_filter(-tb45_256.reshape(CI_TILES, 4, CI_TILES, 4).min(axis=(1, 3)), size=3, mode="nearest")
                    cool_15m = prev1_track - tb0_min
                    cool_30m = prev2_track - tb0_min
                    cool_45m = prev3_track - tb0_min
                    glac = np.exp(-(((tb0_min + 22.0) / 14.0) ** 2)).astype(np.float32)

                    cur_5m_scale = (15.0 / max(sum(bin_files[4:7]), 1)) if sum(bin_files[4:7]) > 0 else 1.0
                    prior_5m_scale = (15.0 / max(valid_prior_files, 1)) if valid_prior_files > 0 else 0.0
                    glm0_norm = np.clip(
                        np.log1p(gaussian_filter(glm_ci_cur_256 * cur_5m_scale, sigma=1.5) * 6.0) / math.log1p(30.0),
                        0.0,
                        1.0,
                    )
                    glm1_norm = np.clip(
                        np.log1p(gaussian_filter(glm_ci_prior_256 * prior_5m_scale, sigma=1.5) * 6.0) / math.log1p(30.0),
                        0.0,
                        1.0,
                    )
                    glm0 = maximum_filter(glm0_norm.reshape(CI_TILES, 4, CI_TILES, 4).max(axis=(1, 3)), size=3, mode="nearest")
                    glm1 = maximum_filter(glm1_norm.reshape(CI_TILES, 4, CI_TILES, 4).max(axis=(1, 3)), size=3, mode="nearest")
                    glm_tr = glm0 - glm1

                    utc_hr = scan_dt.hour + scan_dt.minute / 60.0
                    diurnal = math.cos(2.0 * math.pi * (utc_hr - 21.5) / 24.0)

                    border = np.zeros((CI_TILES, CI_TILES), dtype=bool)
                    border[2 : CI_TILES - 2, 2 : CI_TILES - 2] = True
                    cand = border & (z_now_tile < 20.0) & (z_nbr_30km < 28.0) & (tb0_min <= 8.0)
                else:
                    cand = np.zeros((CI_TILES, CI_TILES), dtype=bool)

                ci_prob_64 = np.zeros((CI_TILES, CI_TILES), dtype=np.float32)
                if np.any(cand):
                    ry, rx = np.nonzero(cand)
                    feat_names = ci_cfg.get("features") or []
                    bl_fields, cap_mask_64 = _load_live_ci_boundary_layer_64(out_dir, tile_elev_kft, scan_dt)
                    base_12 = [
                        tb0_min[ry, rx],
                        tb0_mean[ry, rx],
                        overshoot[ry, rx],
                        cool_15m[ry, rx],
                        cool_30m[ry, rx],
                        cool_45m[ry, rx],
                        glac[ry, rx],
                        glm0[ry, rx],
                        glm_tr[ry, rx],
                        tile_elev_kft[ry, rx],
                        tile_relief_ft[ry, rx],
                        np.full(len(ry), diurnal, dtype=np.float64),
                    ]
                    if len(feat_names) >= 18 and bl_fields is not None:
                        theta_e_64, dew_dep_64, mfc_64, te_grad_64 = bl_fields
                        X_ci = np.stack(
                            base_12
                            + [
                                tb0_std[ry, rx],
                                cold_area_growth[ry, rx],
                                theta_e_64[ry, rx],
                                dew_dep_64[ry, rx],
                                mfc_64[ry, rx],
                                te_grad_64[ry, rx],
                            ],
                            axis=1,
                        ).astype(np.float64)
                        use_trees = ci_cfg["trees"]
                        cal_a = float(ci_cfg.get("cal_scale", 1.0))
                        cal_b = float(ci_cfg.get("cal_bias", 0.0))
                    else:
                        fb = ci_cfg.get("fallback_12feat") or ci_cfg
                        X_ci = np.stack(base_12, axis=1).astype(np.float64)
                        use_trees = fb["trees"]
                        cal_a = float(fb.get("cal_scale", 1.0))
                        cal_b = float(fb.get("cal_bias", 0.0))

                    raw_scores = _eval_lgb_trees_vec(use_trees, X_ci)
                    probs_pct = (1.0 / (1.0 + np.exp(-np.clip(cal_a * raw_scores + cal_b, -20.0, 20.0)))) * 100.0
                    # Suppress background clear-cumulus baseline when cloud top is warm (> -4°C) and cooling <= 1.5°C
                    warm_quiet = (tb0_min[ry, rx] > -4.0) & (cool_15m[ry, rx] <= 1.5) & (glm0[ry, rx] <= 0.01)
                    probs_pct = np.where(warm_quiet, probs_pct * 0.35, probs_pct)
                    # Physical HRRR thermodynamic capping guard (`MULI >= +4°C` and `0-3 km CAPE < 15 J/kg`)
                    if cap_mask_64 is not None:
                        capped_pts = cap_mask_64[ry, rx] & (glm0[ry, rx] <= 0.02)
                        probs_pct = np.where(capped_pts, probs_pct * 0.40, probs_pct)
                    ci_prob_64[ry, rx] = probs_pct.astype(np.float32)

                # Project 64x64 CI grid onto 32x32 DOM grid (`DOM_NORTH..DOM_SOUTH`, `DOM_WEST..DOM_EAST`)
                rf32 = np.clip((CI_LAT_MAX - lats_32) / (CI_LAT_MAX - CI_LAT_MIN) * (CI_TILES - 1), 0.0, CI_TILES - 1)
                cf32 = np.clip((lons_32 - CI_LON_MIN) / (CI_LON_MAX - CI_LON_MIN) * (CI_TILES - 1), 0.0, CI_TILES - 1)
                r32_i = np.rint(rf32).astype(np.int32)
                c32_i = np.rint(cf32).astype(np.int32)
                ci_grid_32 = ci_prob_64[r32_i[:, None], c32_i[None, :]]

                tile_lats = np.linspace(CI_LAT_MAX, CI_LAT_MIN, CI_TILES)
                tile_lons = np.linspace(CI_LON_MIN, CI_LON_MAX, CI_TILES)
                tlat2d, tlon2d = np.meshgrid(tile_lats, tile_lons, indexing="ij")
                in_dom = (tlat2d >= DOM_SOUTH) & (tlat2d <= DOM_NORTH) & (tlon2d >= DOM_WEST) & (tlon2d <= DOM_EAST)
                dom_probs = np.where(in_dom, ci_prob_64, 0.0)
                pre_radar_ci_max_pct = float(np.max(dom_probs)) if dom_probs.size else 0.0
                pre_radar_ci_cells = int(np.sum(dom_probs >= 25.0))

                hy, hx = np.nonzero(dom_probs >= 20.0)
                raw_hotspots = []
                for idx_h in range(len(hy)):
                    r_h, c_h = int(hy[idx_h]), int(hx[idx_h])
                    la_h, lo_h = float(tile_lats[r_h]), float(tile_lons[c_h])
                    raw_hotspots.append({
                        "lat": round(la_h, 3),
                        "lon": round(lo_h, 3),
                        "prob_pct": round(float(ci_prob_64[r_h, c_h]), 1),
                        "tb13_c": round(float(tb0_min[r_h, c_h]), 1),
                        "cooling_15m_c": round(float(cool_15m[r_h, c_h]), 1),
                        "nearest_hub": _nearest_hub(la_h, lo_h),
                    })
                raw_hotspots.sort(key=lambda h: h["prob_pct"], reverse=True)
                for cand_h in raw_hotspots:
                    if any(abs(cand_h["lat"] - ex["lat"]) < 0.16 and abs(cand_h["lon"] - ex["lon"]) < 0.18 for ex in ci_hotspots):
                        continue
                    ci_hotspots.append(cand_h)
                    if len(ci_hotspots) >= 10:
                        break

                if pre_radar_ci_max_pct >= 15.0:
                    ci_img_name = f"goes_ci_{stamp}.png"
                    _render_ci_png(ci_prob_64, disp_lats_1d, disp_lons_1d, img_dir / ci_img_name)
        except Exception as ci_exc:
            print(f"[goes_worker] Pre-radar CI inference skipped: {ci_exc}", file=sys.stderr)

    _atomic_write_json(out_dir / f"goes_glm_{stamp}.json", lightning_points)

    # 8. Build time-indexed GOES-19 timeline frames (up to 18 five-minute scans = ~90 min)
    #    Reuses already-rendered disk PNGs & GLM JSONs (0ms); downloads missing files in parallel
    #    and decodes netCDF4 strictly on the main thread (HDF5-safe!).
    c07_indexed = [(dt, k) for k in c07_keys if (dt := _parse_scan_utc(k)) is not None]
    c02_indexed = [(dt, k) for k in c02_keys if (dt := _parse_scan_utc(k)) is not None]
    glm_indexed = [(dt, k) for k in glm_keys if (dt := _parse_scan_utc(k)) is not None]

    rows_05_cached: np.ndarray | None = None
    cols_05_cached: np.ndarray | None = None
    lut05_path = out_dir / f"goes_ar_lut_05km_{DISP_H}x{DISP_W}_v1.npz"
    if lut05_path.exists():
        try:
            with np.load(lut05_path, allow_pickle=False) as z05:
                rows_05_cached, cols_05_cached = z05["rows"].copy(), z05["cols"].copy()
        except Exception:
            try:
                lut05_path.unlink()
            except OSError:
                pass

    timeline_keys = c13_keys[-MAX_TIMELINE_FRAMES:]
    keep_stamps: set[str] = {stamp}
    timeline_frames: list[dict] = [
        {
            "scan_time_utc": scan_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "scan_label_ct": _us_central_label(scan_dt),
            "ir_url": f"/api/radar/image/{ir_img_name}",
            "fog_url": f"/api/radar/image/{fog_img_name}" if fog_img_name else None,
            "vis_url": f"/api/radar/image/{vis_img_name}" if vis_img_name else None,
            "is_daytime": is_daytime,
            "lightning_points": lightning_points,
        }
    ]

    # Plan which historical frames are already disk-cached vs need S3 download (cap cold backfill at 8/run)
    hist_specs: list[dict] = []
    keys_to_fetch: set[str] = set()
    backfill_budget_frames = 8

    for k13 in reversed(timeline_keys[:-1]):
        h_dt = _parse_scan_utc(k13)
        if not h_dt:
            continue
        h_stamp = h_dt.strftime("%Y%m%d_%H%M")
        keep_stamps.add(h_stamp)

        h_elev = _solar_elevation_deg(34.80, -92.20, h_dt)
        h_day = h_elev >= 5.0
        h_ir_name = f"goes_ir_{h_stamp}.png"
        h_fog_name = f"goes_fog_{h_stamp}.png"
        h_vis_name = f"goes_vis_{h_stamp}.png"
        h_glm_path = out_dir / f"goes_glm_{h_stamp}.json"

        ir_exists = (img_dir / h_ir_name).exists()
        fog_exists = (img_dir / h_fog_name).exists()
        vis_exists = (img_dir / h_vis_name).exists() if h_day else True
        glm_exists = h_glm_path.exists()

        need_fetch = not (ir_exists and fog_exists and vis_exists and glm_exists)
        k13_dl = k07_dl = k02_dl = None
        glm_dl: list[str] = []

        if need_fetch and backfill_budget_frames > 0:
            backfill_budget_frames -= 1
            if not ir_exists or not fog_exists:
                k13_dl = k13
                keys_to_fetch.add(k13)
            if not fog_exists:
                k07_dl = _match_nearest_key(h_dt, c07_indexed)
                if k07_dl:
                    keys_to_fetch.add(k07_dl)
            if (h_day and not vis_exists) or (h_elev >= 0.0 and not fog_exists):
                k02_dl = _match_nearest_key(h_dt, c02_indexed)
                if k02_dl:
                    keys_to_fetch.add(k02_dl)
            if not glm_exists:
                win_start = h_dt - timedelta(minutes=5)
                in_win = [k for dt_g, k in glm_indexed if win_start < dt_g <= h_dt]
                glm_dl = in_win[::2] if len(in_win) > 8 else in_win
                keys_to_fetch.update(glm_dl)

        hist_specs.append({
            "dt": h_dt,
            "stamp": h_stamp,
            "elev": h_elev,
            "is_day": h_day,
            "ir_name": h_ir_name,
            "fog_name": h_fog_name,
            "vis_name": h_vis_name,
            "glm_path": h_glm_path,
            "ir_exists": ir_exists,
            "fog_exists": fog_exists,
            "vis_exists": vis_exists,
            "glm_exists": glm_exists,
            "k13_dl": k13_dl,
            "k07_dl": k07_dl,
            "k02_dl": k02_dl,
            "glm_dl": glm_dl,
        })

    # Parallel HTTP download (thread-safe!) of only the uncached historical files
    fetched_blobs: dict[str, bytes | None] = {}
    if keys_to_fetch and (time.time() - t_start) < BACKFILL_TIME_BUDGET_S:
        with ThreadPoolExecutor(max_workers=12) as ex:
            fut_map = {k: ex.submit(_download, k) for k in keys_to_fetch}
            for k, fut in fut_map.items():
                try:
                    fetched_blobs[k] = fut.result()
                except Exception:
                    fetched_blobs[k] = None

    # Sequential main-thread NetCDF4 decode + PNG render (100% HDF5-safe!)
    for sp in hist_specs:
        h_dt = sp["dt"]
        h_day = sp["is_day"]
        ir_exists = sp["ir_exists"]
        fog_exists = sp["fog_exists"]
        vis_exists = sp["vis_exists"]
        glm_exists = sp["glm_exists"]

        h_ir_disp = None
        raw_h13 = fetched_blobs.get(sp["k13_dl"]) if sp["k13_dl"] else None
        if raw_h13:
            try:
                with netCDF4.Dataset("h13.nc", memory=raw_h13) as ds13h:
                    sub13h = np.ma.filled(ds13h.variables["CMI"][r_min:r_max, c_min:c_max], np.nan).astype(np.float32) - 273.15
                    h_ir_disp = sub13h[rows_2k - r_min, cols_2k - c_min]
                    if not ir_exists:
                        _render_ir_png(h_ir_disp, img_dir / sp["ir_name"])
                        ir_exists = True
            except Exception:
                pass

        if not ir_exists:
            continue

        h_vis_albedo = None
        raw_h02 = fetched_blobs.get(sp["k02_dl"]) if sp["k02_dl"] else None
        if sp["elev"] >= 0.0 and ((h_day and not vis_exists) or not fog_exists) and raw_h02:
            try:
                with netCDF4.Dataset("h02.nc", memory=raw_h02) as ds02h:
                    if rows_05_cached is None or cols_05_cached is None:
                        rows_05_cached, cols_05_cached = _build_or_load_lut(out_dir, ds02h, "05km", DISP_H, DISP_W)
                    r0_v, r1_v = int(rows_05_cached.min()), int(rows_05_cached.max()) + 1
                    c0_v, c1_v = int(cols_05_cached.min()), int(cols_05_cached.max()) + 1
                    sub02h = np.ma.filled(ds02h.variables["CMI"][r0_v:r1_v, c0_v:c1_v], np.nan).astype(np.float32)
                    h_vis_disp = sub02h[rows_05_cached - r0_v, cols_05_cached - c0_v]
                    if h_day and not vis_exists:
                        _render_vis_png(h_vis_disp, sp["elev"], img_dir / sp["vis_name"])
                        vis_exists = True
                    h_cos_z = max(math.sin(math.radians(sp["elev"])), 0.18)
                    h_vis_albedo = np.clip(h_vis_disp / h_cos_z, 0.0, 1.15).astype(np.float32)
            except Exception:
                pass

        raw_h07 = fetched_blobs.get(sp["k07_dl"]) if sp["k07_dl"] else None
        if not fog_exists and raw_h07 and h_ir_disp is not None:
            try:
                with netCDF4.Dataset("h07.nc", memory=raw_h07) as ds07h:
                    sub07h = np.ma.filled(ds07h.variables["CMI"][r_min:r_max, c_min:c_max], np.nan).astype(np.float32) - 273.15
                    h_t07 = sub07h[rows_2k - r_min, cols_2k - c_min]
                    h_sza = _solar_zenith_grid_deg(disp_lat2d, disp_lon2d, h_dt)
                    _render_fog_png(
                        h_ir_disp - h_t07,
                        h_ir_disp,
                        img_dir / sp["fog_name"],
                        is_daytime=h_day,
                        vis_albedo=h_vis_albedo,
                        sza_grid=h_sza,
                    )
                    fog_exists = True
            except Exception:
                pass

        h_pts: list[dict] = []
        if glm_exists:
            try:
                h_pts = json.loads(sp["glm_path"].read_text(encoding="utf-8"))
            except Exception:
                h_pts = []
        elif sp["glm_dl"]:
            raws_g = [fetched_blobs.get(gk) for gk in sp["glm_dl"]]
            if any(b is not None for b in raws_g):
                h_pts, _ = _decode_glm_bucket(raws_g, max_points=180)
                _atomic_write_json(sp["glm_path"], h_pts)

        timeline_frames.append({
            "scan_time_utc": h_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "scan_label_ct": _us_central_label(h_dt),
            "ir_url": f"/api/radar/image/{sp['ir_name']}",
            "fog_url": f"/api/radar/image/{sp['fog_name']}" if fog_exists else None,
            "vis_url": f"/api/radar/image/{sp['vis_name']}" if (h_day and vis_exists) else None,
            "is_daytime": h_day,
            "lightning_points": h_pts,
        })

    timeline_frames.sort(key=lambda f: f["scan_time_utc"])
    _prune_old_goes_files(out_dir, img_dir, keep_stamps)

    payload = {
        "satellite": "GOES-19 (GOES-East)",
        "source": "NOAA AWS Open Data (ABI-L2-CMIPC + GLM-L2-LCFA + ABI-L2-FDCC)",
        "scan_time_utc": scan_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scan_label_ct": _us_central_label(scan_dt),
        "generated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_daytime": is_daytime,
        "sun_elevation_deg": round(sun_elev, 1),
        "bounds": [[DISP_SOUTH, DISP_WEST], [DISP_NORTH, DISP_EAST]],
        "domain_bounds": [[DOM_SOUTH, DOM_WEST], [DOM_NORTH, DOM_EAST]],
        "overlays": {
            "ir_url": f"/api/radar/image/{ir_img_name}",
            "fog_url": f"/api/radar/image/{fog_img_name}" if fog_img_name else None,
            "vis_url": f"/api/radar/image/{vis_img_name}" if vis_img_name else None,
            "ci_url": f"/api/radar/image/{ci_img_name}" if ci_img_name else None,
        },
        "frames": timeline_frames,
        "summary": {
            "min_cloud_top_c": round(min_ir_c, 1) if math.isfinite(min_ir_c) else 15.0,
            "cold_top_coverage_pct": round(cold_top_pct, 1) if math.isfinite(cold_top_pct) else 0.0,
            "overshooting_top_pct": round(overshoot_pct, 1) if math.isfinite(overshoot_pct) else 0.0,
            "max_15m_cooling_c": round(ir_cooling_max_c, 1) if math.isfinite(ir_cooling_max_c) else 0.0,
            "convective_initiation_pct": round(ci_pixel_pct, 1) if math.isfinite(ci_pixel_pct) else 0.0,
            "pre_radar_ci_max_pct": round(pre_radar_ci_max_pct, 1) if math.isfinite(pre_radar_ci_max_pct) else 0.0,
            "pre_radar_ci_cells": pre_radar_ci_cells,
            "ci_hotspots": ci_hotspots,
            "fog_stratus_coverage_pct": round(fog_stratus_pct, 1) if math.isfinite(fog_stratus_pct) else 0.0,
            "statewide_cloud_pct": round(statewide_cloud_pct, 1) if math.isfinite(statewide_cloud_pct) else 0.0,
            "glm_flashes_5m": cur_flashes_total,
            "glm_flashes_prior_5m": prior_flashes_est,
            "lightning_jump": lightning_jump,
            "lightning_jump_cells": lightning_jump_cells[:6],
            "fire_hotspot_count": len(fire_hotspots),
        },
        "lightning_points": lightning_points,
        "fire_hotspots": fire_hotspots,
        "grid_size": GRID_N,
        "grid_ir_c": [round(float(v), 1) if math.isfinite(v) else 15.0 for v in ir_grid.ravel()],
        "grid_btd_c": [round(float(v), 1) if math.isfinite(v) else 0.0 for v in btd_grid.ravel()],
        "grid_vis_albedo": [round(float(v), 2) if math.isfinite(v) else -1.0 for v in vis_albedo_grid.ravel()],
        "grid_cloud_pct": [round(float(v), 0) if math.isfinite(v) else 0.0 for v in cloud_grid.ravel()],
        "grid_ci_prob_pct": [round(float(v), 1) if math.isfinite(v) else 0.0 for v in ci_grid_32.ravel()],
        "elapsed_ms": int(round((time.time() - t_start) * 1000)),
    }
    print(json.dumps(payload, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
