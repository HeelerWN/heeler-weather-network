#!/usr/bin/env python3
"""
Phase 3 v2 Step 1: Curate Aligned Historical NOAA GOES-16 / GOES-19 (GOES-East)
Band 13 Clean IR (10.3 um) + GLM Total Lightning Density Dataset for all 42 Arkansas
Storm Outbreak Days in `mrms_ar_nowcast/`.

100% Free Zero-Quota NOAA AWS Open Data:
  - Dates < 2025-04-07  -> `noaa-goes16` (Operational GOES-East 2017–Apr 2025)
  - Dates >= 2025-04-07 -> `noaa-goes19` (Operational GOES-East Apr 2025–present)

For each of the 96 exact 15-minute slots per day (matching `mrms_ar_nowcast/{day}.npz` 1-to-1):
  - Downloads the closest ABI-L2-CMIPC Band 13 (`M6C13`) scan -> remaps via exact GOES-R
    geostationary projection onto the exact `256×256` MRMS training grid (`LAT_MAX=38.005 .. LAT_MIN=31.605`,
    `LON_MIN=-96.405 .. LON_MAX=-87.605`) -> encodes as `uint8` (`ir_norm = clip((20°C - T_C) / 100°C, 0, 1) * 255`).
  - Samples 3 evenly-spaced 20-second `GLM-L2-LCFA` files inside each 15-minute window
    (`-10m`, `-5m`, `0m` — exact 60s total integration matching live runtime `nowcast_worker.py` 1-to-1!)
    -> bins flashes onto `256×256`, Gaussian-smooths (`sigma=1.5` px ≈ 4.5 km), encodes `uint8`
    (`glm_norm = clip(log1p(density * 6.0) / log1p(30.0), 0, 1) * 255`).

Saves compact `.npz` files to `/mnt/heeler-data/heeler-weather/training/data/goes_ar_nowcast/{day}.npz`.
Resumable: skips days that already exist on disk.
"""

import math
import os
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import requests
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ar_radar_dataset import (
    GRID_SIZE,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    OUT_DIR as MRMS_DIR,
    TEST_DAYS,
    TRAIN_DAYS,
    VAL_DAYS,
)

GOES_OUT_DIR = MRMS_DIR.parent / "goes_ar_nowcast"
GOES_OUT_DIR.mkdir(parents=True, exist_ok=True)

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
SCAN_TS_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")
GOES19_SWITCH_DAY = "20250407"


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "HeelerWeatherNetwork/1.0 (+https://heelerwn.com)"})
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=48)
    s.mount("https://", adapter)
    return s


def _bucket_for_day(day: str) -> str:
    return "noaa-goes19" if day >= GOES19_SWITCH_DAY else "noaa-goes16"


def _parse_ts_sec(key: str) -> float | None:
    m = SCAN_TS_RE.search(key)
    if not m:
        return None
    yr, doy, hh, mm, ss = (int(v) for v in m.groups())
    dt = datetime(yr, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)
    return dt.timestamp()


def _list_hour(sess: requests.Session, bucket: str, product: str, yr: int, doy: int, hour: int) -> list[str]:
    prefix = f"{product}/{yr}/{doy:03d}/{hour:02d}/"
    url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}"
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=15)
            if r.status_code == 404:
                return []
            r.raise_for_status()
            root = ET.fromstring(r.content)
            return [c.find("s3:Key", S3_NS).text for c in root.findall("s3:Contents", S3_NS) if c.find("s3:Key", S3_NS) is not None]
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return []


def _latlon_to_abi_xy(lats_deg: np.ndarray, lons_deg: np.ndarray, proj) -> tuple[np.ndarray, np.ndarray]:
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

    denom = np.sqrt(sx * sx + sy * sy + sz * sz)
    return np.arcsin(-sy / denom), np.arctan(sz / sx)


_LUT_CACHE: dict[str, tuple[np.ndarray, np.ndarray, int, int, int, int]] = {}
_NC_LOCK = threading.Lock()


def _get_256_lut(bucket: str, ds) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    if bucket in _LUT_CACHE:
        return _LUT_CACHE[bucket]
    x_arr = np.asarray(ds.variables["x"][:], dtype=np.float64)
    y_arr = np.asarray(ds.variables["y"][:], dtype=np.float64)
    proj = ds.variables["goes_imager_projection"]

    # Exact match to MRMS training grid (north->south linear lat, west->east linear lon)
    lats = np.linspace(LAT_MAX, LAT_MIN, GRID_SIZE, dtype=np.float64)
    lons = np.linspace(LON_MIN, LON_MAX, GRID_SIZE, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")

    xr, yr = _latlon_to_abi_xy(lat2d, lon2d, proj)
    dx = float(x_arr[1] - x_arr[0])
    dy = float(y_arr[1] - y_arr[0])
    cols = np.clip(np.rint((xr - float(x_arr[0])) / dx).astype(np.int32), 0, len(x_arr) - 1)
    rows = np.clip(np.rint((yr - float(y_arr[0])) / dy).astype(np.int32), 0, len(y_arr) - 1)
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    res = (rows - r0, cols - c0, r0, r1, c0, c1)
    _LUT_CACHE[bucket] = res
    return res


def process_day(day: str, sess: requests.Session) -> str:
    out_path = GOES_OUT_DIR / f"{day}.npz"
    if out_path.exists():
        return f"{day}: cached"

    mrms_path = MRMS_DIR / f"{day}.npz"
    if not mrms_path.exists():
        return f"{day}: missing mrms"

    bucket = _bucket_for_day(day)
    dt0 = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    yr, doy = dt0.year, dt0.timetuple().tm_yday
    t0 = time.time()

    # 1. List all 24 hours of ABI-L2-CMIPC & GLM-L2-LCFA in parallel
    c13_all: list[tuple[float, str]] = []
    glm_all: list[tuple[float, str]] = []

    with ThreadPoolExecutor(max_workers=16) as ex:
        cmi_futs = [ex.submit(_list_hour, sess, bucket, "ABI-L2-CMIPC", yr, doy, h) for h in range(24)]
        glm_futs = [ex.submit(_list_hour, sess, bucket, "GLM-L2-LCFA", yr, doy, h) for h in range(24)]
        for f in cmi_futs:
            for k in f.result():
                if "M6C13" in k or "M3C13" in k:
                    ts = _parse_ts_sec(k)
                    if ts is not None:
                        c13_all.append((ts, k))
        for f in glm_futs:
            for k in f.result():
                ts = _parse_ts_sec(k)
                if ts is not None:
                    glm_all.append((ts, k))

    c13_all.sort()
    glm_all.sort()
    c13_ts = np.array([t for t, _ in c13_all], dtype=np.float64)
    glm_ts = np.array([t for t, _ in glm_all], dtype=np.float64)

    # Match each of the 96 15-min slots to closest Band 13 scan (within +-8 min) + 3 GLM files (-10m, -5m, 0m)
    slot_c13: list[str | None] = [None] * 96
    slot_glm: list[list[str]] = [[] for _ in range(96)]
    base_ts = dt0.timestamp()

    for s in range(96):
        target = base_ts + s * 900.0
        if len(c13_ts) > 0:
            idx = int(np.searchsorted(c13_ts, target))
            best_i, best_dt = None, 480.0
            for cand in (idx - 1, idx):
                if 0 <= cand < len(c13_ts):
                    diff = abs(c13_ts[cand] - target)
                    if diff < best_dt:
                        best_dt = diff
                        best_i = cand
            if best_i is not None:
                slot_c13[s] = c13_all[best_i][1]

        if len(glm_ts) > 0:
            picked = []
            for offset_s in (-600.0, -300.0, 0.0):
                t_want = target + offset_s
                idx = int(np.searchsorted(glm_ts, t_want))
                best_i, best_dt = None, 90.0
                for cand in (idx - 1, idx):
                    if 0 <= cand < len(glm_ts):
                        diff = abs(glm_ts[cand] - t_want)
                        if diff < best_dt:
                            best_dt = diff
                            best_i = cand
                if best_i is not None:
                    picked.append(glm_all[best_i][1])
            slot_glm[s] = picked

    ir_frames = np.zeros((96, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    glm_frames = np.zeros((96, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    ir_valid = np.zeros(96, dtype=bool)
    glm_valid = np.zeros(96, dtype=bool)

    def _fetch_bytes(key: str) -> bytes | None:
        url = f"https://{bucket}.s3.amazonaws.com/{key}"
        for attempt in range(3):
            try:
                r = sess.get(url, timeout=20)
                if r.status_code == 200:
                    return r.content
            except Exception:
                time.sleep(0.3 * (attempt + 1))
        return None

    # Prime LUT from first available C13 scan before threading NetCDF reads
    first_c13 = next((k for k in slot_c13 if k), None)
    if first_c13:
        raw0 = _fetch_bytes(first_c13)
        if raw0:
            with netCDF4.Dataset("prime.nc", memory=raw0) as ds0:
                _get_256_lut(bucket, ds0)

    def _proc_ir_slot(s: int) -> tuple[int, np.ndarray | None]:
        k = slot_c13[s]
        if not k:
            return s, None
        raw = _fetch_bytes(k)
        if not raw:
            return s, None
        try:
            with _NC_LOCK, netCDF4.Dataset(f"ir_{s}.nc", memory=raw) as ds:
                rel_r, rel_c, r0, r1, c0, c1 = _get_256_lut(bucket, ds)
                sub = np.ma.filled(ds.variables["CMI"][r0:r1, c0:c1], np.nan).astype(np.float32) - 273.15
                grid_c = sub[rel_r, rel_c]
            # Encode cloud-top coldness: +20°C -> 0, -80°C -> 255
            norm = np.clip((20.0 - np.nan_to_num(grid_c, nan=20.0)) / 100.0, 0.0, 1.0)
            return s, np.rint(norm * 255.0).astype(np.uint8)
        except Exception:
            return s, None

    def _proc_glm_slot(s: int) -> tuple[int, np.ndarray | None]:
        keys = slot_glm[s]
        if not keys:
            return s, None
        counts = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        ok_any = False
        for k in keys:
            raw = _fetch_bytes(k)
            if not raw:
                continue
            try:
                with _NC_LOCK, netCDF4.Dataset(f"glm_{s}.nc", memory=raw) as ds:
                    fl_lat = np.asarray(ds.variables["flash_lat"][:], dtype=np.float32)
                    fl_lon = np.asarray(ds.variables["flash_lon"][:], dtype=np.float32)
                ok_any = True
                m = (fl_lat >= LAT_MIN) & (fl_lat <= LAT_MAX) & (fl_lon >= LON_MIN) & (fl_lon <= LON_MAX)
                if np.any(m):
                    rr = np.clip(((LAT_MAX - fl_lat[m]) / (LAT_MAX - LAT_MIN) * (GRID_SIZE - 1)).astype(np.int32), 0, GRID_SIZE - 1)
                    cc = np.clip(((fl_lon[m] - LON_MIN) / (LON_MAX - LON_MIN) * (GRID_SIZE - 1)).astype(np.int32), 0, GRID_SIZE - 1)
                    np.add.at(counts, (rr, cc), 1.0)
            except Exception:
                continue
        if not ok_any:
            return s, None
        # Smooth with sigma=1.5 px (~4.5 km, matching GLM 8 km optical footprint)
        smooth = gaussian_filter(counts, sigma=1.5)
        norm = np.clip(np.log1p(smooth * 6.0) / math.log1p(30.0), 0.0, 1.0)
        return s, np.rint(norm * 255.0).astype(np.uint8)

    with ThreadPoolExecutor(max_workers=16) as ex:
        ir_futs = [ex.submit(_proc_ir_slot, s) for s in range(96)]
        glm_futs = [ex.submit(_proc_glm_slot, s) for s in range(96)]
        for f in ir_futs:
            s, arr = f.result()
            if arr is not None:
                ir_frames[s] = arr
                ir_valid[s] = True
        for f in glm_futs:
            s, arr = f.result()
            if arr is not None:
                glm_frames[s] = arr
                glm_valid[s] = True

    tmp = GOES_OUT_DIR / f".{day}.{os.getpid()}.npz"
    np.savez_compressed(
        tmp,
        ir_frames=ir_frames,
        glm_frames=glm_frames,
        ir_valid=ir_valid,
        glm_valid=glm_valid,
    )
    os.replace(tmp, out_path)
    dt_s = time.time() - t0
    return f"{day} ({bucket}): ir={int(ir_valid.sum())}/96 glm={int(glm_valid.sum())}/96 ({dt_s:.1f}s)"


def main() -> None:
    days = TRAIN_DAYS + VAL_DAYS + TEST_DAYS
    print(f"Curating GOES-16/19 Band 13 IR + GLM Lightning for {len(days)} Arkansas storm outbreak days -> {GOES_OUT_DIR}")
    sess = _make_session()
    t0 = time.time()
    for i, day in enumerate(days, 1):
        msg = process_day(day, sess)
        print(f"[{i:02d}/{len(days)}] {msg}", flush=True)
    print(f"DONE all {len(days)} days in {(time.time() - t0)/60.0:.1f} min!")


if __name__ == "__main__":
    main()
