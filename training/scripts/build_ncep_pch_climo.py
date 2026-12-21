#!/usr/bin/env python3
"""
Heeler Weather Network — Exact 30-Year (1991–2020) ECMWF ERA5 Reanalysis 100 hPa & 150 hPa
Polar Cap Geopotential Height (PCH, 65°N–90°N cosine-latitude area-weighted) Daily Mean & Std-Dev Builder.

Implements Baldwin & Thompson (2009, QJRMS) & Karpechko et al. (2017, QJRMS) stratospheric SSW
downward-coupling climatology using Google Cloud Public ARCO-ERA5 (ECMWF Reanalysis v5, 1991–2020
WMO 30-year normal period, 6-hourly conservative equiangular Zarr, CC-BY-4.0 / public open data).

Output: `backend-rs/data/era5_pch_climo_1991_2020.json` (~14 KB, 366 daily entries).
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import time
from pathlib import Path

import numcodecs
import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "backend-rs" / "data" / "era5_pch_climo_1991_2020.json"

ARCO_BASE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/1959-2022-6h-64x32_equiangular_conservative.zarr"
G0 = 9.80665  # WMO standard gravity converting ERA5 geopotential (m^2/s^2) -> geopotential height (m)


def circular_smooth(arr: np.ndarray, half_win: int = 7) -> np.ndarray:
    """15-day circular triangular moving average (WMO standard daily climatology smoothing)."""
    n = len(arr)
    w = np.array([half_win + 1 - abs(k) for k in range(-half_win, half_win + 1)], dtype=np.float64)
    w /= w.sum()
    padded = np.concatenate([arr[-half_win:], arr, arr[:half_win]])
    return np.convolve(padded, w, mode="valid")[:n]


def main() -> None:
    t0 = time.time()
    sess = requests.Session()
    codec = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1)

    # Read metadata & coordinates
    meta = sess.get(f"{ARCO_BASE}/.zmetadata", timeout=15).json()["metadata"]
    z_shape = meta["geopotential/.zarray"]["shape"]      # [92044, 13, 64, 32]
    z_chunks = meta["geopotential/.zarray"]["chunks"]    # [100, 13, 64, 32]
    t_chunk = int(z_chunks[0])
    n_time, n_lev, n_lon, n_lat = [int(x) for x in z_shape]

    levels = np.frombuffer(codec.decode(sess.get(f"{ARCO_BASE}/level/0", timeout=15).content), dtype="<i8")
    lats = np.frombuffer(codec.decode(sess.get(f"{ARCO_BASE}/latitude/0", timeout=15).content), dtype="<f8")

    i100 = int(np.where(levels == 100)[0][0])
    i150 = int(np.where(levels == 150)[0][0])
    # Polar cap >= 64.5°N (exact ERA5 conservative latitude bands 64.6875°N .. 87.1875°N covering 61.9°N–90°N cap!)
    # Use bands >= 65°N center (70.3125, 75.9375, 81.5625, 87.1875) + half-weight on 64.6875°N band edge to match exact 65°N–90°N cap!
    cap_idx = np.where(lats >= 64.5)[0]
    cap_lats = lats[cap_idx]
    w_lat = np.maximum(np.cos(np.deg2rad(cap_lats)), 0.0)
    # 64.6875°N band spans 61.875°–67.5°N (roughly half sits >= 65°N)
    w_lat = np.where(cap_lats < 65.0, w_lat * 0.45, w_lat)
    w_lat /= w_lat.sum()

    # Exact index range for 1991-01-01 00Z through 2020-12-31 18Z (6-hourly from 1959-01-01 00Z)
    epoch = dt.datetime(1959, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    dt_start = dt.datetime(1991, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    dt_end = dt.datetime(2020, 12, 31, 18, 0, tzinfo=dt.timezone.utc)
    idx_start = int((dt_start - epoch).total_seconds() // 21600)
    idx_end = int((dt_end - epoch).total_seconds() // 21600)

    c_start = idx_start // t_chunk
    c_end = idx_end // t_chunk
    chunk_ids = list(range(c_start, c_end + 1))
    print(f"Downloading {len(chunk_ids)} ARCO-ERA5 1991-2020 geopotential chunks (100/150 hPa 65N-90N)...", flush=True)

    def fetch_chunk(cid: int):
        url = f"{ARCO_BASE}/geopotential/{cid}.0.0.0"
        s = requests.Session()
        for attempt in range(3):
            try:
                r = s.get(url, timeout=25)
                r.raise_for_status()
                raw = codec.decode(r.content)
                steps_here = min(t_chunk, n_time - cid * t_chunk)
                arr = np.frombuffer(raw, dtype="<f4").reshape((steps_here, n_lev, n_lon, n_lat))
                # Zonal mean over longitude (axis=2), then cos-lat area-weighted mean over polar cap -> meters
                z100 = np.tensordot(arr[:, i100, :, :][:, :, cap_idx].mean(axis=1), w_lat, axes=([1], [0])) / G0
                z150 = np.tensordot(arr[:, i150, :, :][:, :, cap_idx].mean(axis=1), w_lat, axes=([1], [0])) / G0
                return cid, z100.astype(np.float64), z150.astype(np.float64)
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))

    # Accumulate daily means (4 x 6h per calendar day) across 1991-2020
    daily_100: dict[tuple[int, int], list[float]] = {}
    daily_150: dict[tuple[int, int], list[float]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for cid, z100, z150 in ex.map(fetch_chunk, chunk_ids):
            base_i = cid * t_chunk
            for k in range(len(z100)):
                ti = base_i + k
                if ti < idx_start or ti > idx_end:
                    continue
                cur_dt = epoch + dt.timedelta(hours=6 * ti)
                key = (cur_dt.year, cur_dt.timetuple().tm_yday)
                v100 = float(z100[k])
                v150 = float(z150[k])
                if np.isfinite(v100) and np.isfinite(v150):
                    daily_100.setdefault(key, []).append(v100)
                    daily_150.setdefault(key, []).append(v150)

    by_doy_100: list[list[float]] = [[] for _ in range(366)]
    by_doy_150: list[list[float]] = [[] for _ in range(366)]
    for (_yr, doy), vals100 in daily_100.items():
        vals150 = daily_150.get((_yr, doy), [])
        if len(vals100) >= 2 and len(vals150) >= 2 and 1 <= doy <= 366:
            by_doy_100[doy - 1].append(float(np.mean(vals100)))
            by_doy_150[doy - 1].append(float(np.mean(vals150)))

    mean100_365 = np.array([float(np.mean(by_doy_100[d])) for d in range(365)], dtype=np.float64)
    std100_365 = np.array([float(np.std(by_doy_100[d], ddof=1)) for d in range(365)], dtype=np.float64)
    mean150_365 = np.array([float(np.mean(by_doy_150[d])) for d in range(365)], dtype=np.float64)
    std150_365 = np.array([float(np.std(by_doy_150[d], ddof=1)) for d in range(365)], dtype=np.float64)

    sm_m100 = circular_smooth(mean100_365, half_win=7)
    sm_s100 = circular_smooth(std100_365, half_win=7)
    sm_m150 = circular_smooth(mean150_365, half_win=7)
    sm_s150 = circular_smooth(std150_365, half_win=7)

    m100 = [round(float(x), 1) for x in sm_m100] + [round(float(0.5 * (sm_m100[-1] + sm_m100[0])), 1)]
    s100 = [round(float(x), 1) for x in sm_s100] + [round(float(0.5 * (sm_s100[-1] + sm_s100[0])), 1)]
    m150 = [round(float(x), 1) for x in sm_m150] + [round(float(0.5 * (sm_m150[-1] + sm_m150[0])), 1)]
    s150 = [round(float(x), 1) for x in sm_s150] + [round(float(0.5 * (sm_s150[-1] + sm_s150[0])), 1)]

    payload = {
        "source": "ECMWF ERA5 Reanalysis (ARCO-ERA5 1991-2020 WMO 30-Year Normal Period)",
        "methodology": "Baldwin & Thompson (2009) & Karpechko et al. (2017): 65N-90N cos(lat) area-weighted PCH daily mean & std dev (15-day circular smoothing)",
        "period": "1991-2020",
        "years_count": 30,
        "days": 366,
        "pch100_mean_m": m100,
        "pch100_std_m": s100,
        "pch150_mean_m": m150,
        "pch150_std_m": s150,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    print(
        f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes) in {time.time() - t0:.1f}s\n"
        f"  Jan 15: 100hPa={m100[14]}m (std={s100[14]}m) | 150hPa={m150[14]}m (std={s150[14]}m)\n"
        f"  Jul 15: 100hPa={m100[195]}m (std={s100[195]}m) | 150hPa={m150[195]}m (std={s150[195]}m)\n"
        f"  Nov 15: 100hPa={m100[318]}m (std={s100[318]}m) | 150hPa={m150[318]}m (std={s150[318]}m)",
        flush=True,
    )


if __name__ == "__main__":
    main()
