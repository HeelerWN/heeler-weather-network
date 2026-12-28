#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 NOAA RTMA 2.5 km Terrain Analysis Extractor.
100% FOSS / Open-Data (`s3://noaa-rtma-pds`).

Decodes ONLY 2 tiny GRIB2 messages (`TMP:2 m` + `DPT:2 m`) from the latest hourly NOAA RTMA 2.5 km
CONUS analysis and outputs a compact 32x32 Arkansas terrain grid + 49-hub lookup for Phase 2
Neural Kriging background priors & CWOP/ARDOT asphalt gross-error QC!
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    DOM_EAST,
    DOM_NORTH,
    DOM_SOUTH,
    DOM_WEST,
    RASTER_N,
    build_or_load_grid_lut,
    build_or_load_hub_lut,
    decode_grib_message,
    finite_or_none,
    http_get_range,
    make_session,
    parse_idx,
    write_ar_raster_bundle,
)

S3_BASE = "https://noaa-rtma-pds.s3.amazonaws.com"
GRID_N = 32


def discover_latest_rtma(sess) -> Tuple[dt.datetime, str, list]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    for dh in range(0, 5):
        t = (now_utc - dt.timedelta(hours=dh)).replace(minute=0, second=0, microsecond=0)
        ymd = t.strftime("%Y%m%d")
        hh = t.strftime("%H")
        grib_url = f"{S3_BASE}/rtma2p5.{ymd}/rtma2p5.t{hh}z.2dvaranl_ndfd.grb2_wexp"
        try:
            r = sess.get(f"{grib_url}.idx", timeout=10)
            if r.status_code == 200 and "TMP:2 m above ground" in r.text:
                return t, grib_url, parse_idx(r.text)
        except Exception:
            continue
    raise RuntimeError("No recent NOAA RTMA 2.5km analysis found on AWS S3")


def build_or_load_grid32_lut(
    cache_dir: Path,
    lats: Optional[np.ndarray],
    lons: Optional[np.ndarray],
    expected_len: int,
) -> np.ndarray:
    lut_path = cache_dir / f"rtma_2p5km_grid{GRID_N}_lut_v1.npz"
    if lut_path.exists():
        try:
            with np.load(lut_path, allow_pickle=False) as z:
                idxs = z["idxs"].copy()
                glen = int(z["grid_len"])
            if glen == expected_len and len(idxs) == GRID_N * GRID_N:
                return idxs
        except Exception:
            try:
                lut_path.unlink()
            except OSError:
                pass
    if lats is None or lons is None:
        raise RuntimeError("RTMA 32x32 LUT missing and coordinates not decoded")

    mask = (
        (lats >= DOM_SOUTH - 0.5)
        & (lats <= DOM_NORTH + 0.5)
        & (lons >= DOM_WEST - 0.5)
        & (lons <= DOM_EAST + 0.5)
    )
    sub_idx = np.nonzero(mask)[0]
    sub_lat = lats[sub_idx]
    sub_lon = lons[sub_idx]
    cos_lat = math.cos(math.radians(34.8))

    glats = np.linspace(DOM_NORTH, DOM_SOUTH, GRID_N)
    glons = np.linspace(DOM_WEST, DOM_EAST, GRID_N)
    out = np.zeros(GRID_N * GRID_N, dtype=np.int32)
    k = 0
    for la in glats:
        for lo in glons:
            d2 = (sub_lat - la) ** 2 + ((sub_lon - lo) * cos_lat) ** 2
            out[k] = int(sub_idx[int(np.argmin(d2))])
            k += 1

    tmp = cache_dir / f".rtma_g32_{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp, idxs=out, grid_len=np.int64(expected_len))
        os.replace(tmp, lut_path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
    return out


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct AWS S3 NOAA RTMA 2.5km Terrain Analysis Extractor")
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sess = make_session()
    anl_dt, grib_url, entries = discover_latest_rtma(sess)

    tmp_rec = next((e for e in entries if e["var"] == "TMP" and e["level"] == "2 m above ground"), None)
    dpt_rec = next((e for e in entries if e["var"] == "DPT" and e["level"] == "2 m above ground"), None)
    if not tmp_rec:
        raise RuntimeError("RTMA .idx missing TMP:2 m above ground")

    tmp_bytes = http_get_range(sess, grib_url, (tmp_rec["offset"], tmp_rec["end"]), timeout=20)
    dpt_bytes = http_get_range(sess, grib_url, (dpt_rec["offset"], dpt_rec["end"]), timeout=20) if dpt_rec else None

    hub_lut_name = "rtma_2p5km_hubs_lut_v1.npz"
    g128_lut_name = f"rtma_2p5km_grid{RASTER_N}_lut_v1.npz"
    all_cached = (
        (cache_dir / hub_lut_name).exists()
        and (cache_dir / f"rtma_2p5km_grid{GRID_N}_lut_v1.npz").exists()
        and (cache_dir / g128_lut_name).exists()
    )

    t_vals, lats, lons = decode_grib_message(tmp_bytes, need_coords=not all_cached)
    try:
        hub_idxs = build_or_load_hub_lut(cache_dir, hub_lut_name, lats, lons, len(t_vals))
        g32_idxs = build_or_load_grid32_lut(cache_dir, lats, lons, len(t_vals))
        g128_idxs = build_or_load_grid_lut(cache_dir, g128_lut_name, lats, lons, len(t_vals), grid_n=RASTER_N)
    except Exception:
        t_vals, lats, lons = decode_grib_message(tmp_bytes, need_coords=True)
        hub_idxs = build_or_load_hub_lut(cache_dir, hub_lut_name, lats, lons, len(t_vals))
        g32_idxs = build_or_load_grid32_lut(cache_dir, lats, lons, len(t_vals))
        g128_idxs = build_or_load_grid_lut(cache_dir, g128_lut_name, lats, lons, len(t_vals), grid_n=RASTER_N)

    d_vals = decode_grib_message(dpt_bytes, need_coords=False)[0] if dpt_bytes else None

    def _k_to_f(arr: np.ndarray) -> np.ndarray:
        return (arr - 273.15) * 9.0 / 5.0 + 32.0

    t_grid_f = _k_to_f(t_vals[g32_idxs])
    d_grid_f = _k_to_f(d_vals[g32_idxs]) if d_vals is not None else (t_grid_f - 10.0)

    t_128_f = _k_to_f(t_vals[g128_idxs]).astype(np.float32)
    d_128_f = (_k_to_f(d_vals[g128_idxs]) if d_vals is not None else (t_128_f - 10.0)).astype(np.float32)
    try:
        write_ar_raster_bundle(
            cache_dir / "rasters" / "rtma_ar128.bin",
            {
                "model": "noaa_rtma_2p5km",
                "analysis_utc": anl_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            {"temp_f": t_128_f, "dewpoint_f": d_128_f},
            grid_n=RASTER_N,
        )
    except Exception:
        pass

    t_hub_f = _k_to_f(t_vals[hub_idxs])
    d_hub_f = _k_to_f(d_vals[hub_idxs]) if d_vals is not None else (t_hub_f - 10.0)

    cities_out: Dict[str, Dict[str, Any]] = {}
    for hi, (hub_id, _name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
        cities_out[hub_id] = {
            "temp_f": finite_or_none(float(t_hub_f[hi]), 1),
            "dewpoint_f": finite_or_none(float(d_hub_f[hi]), 1),
        }

    out = {
        "analysis_utc": anl_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "analysis_label": anl_dt.strftime("%b %-d %HZ RTMA 2.5km"),
        "grid_size": GRID_N,
        "dom_south": DOM_SOUTH,
        "dom_north": DOM_NORTH,
        "dom_west": DOM_WEST,
        "dom_east": DOM_EAST,
        "grid_temp_f": [round(float(v), 1) if math.isfinite(float(v)) else 50.0 for v in t_grid_f],
        "grid_dewpoint_f": [round(float(v), 1) if math.isfinite(float(v)) else 40.0 for v in d_grid_f],
        "cities": cities_out,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
