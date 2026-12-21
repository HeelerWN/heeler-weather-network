#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota ECMWF AIFS 0.25° (Graph-NN AI) Extractor.
100% FOSS / Open-Data (`data.ecmwf.int` / `s3://ecmwf-forecasts`, CC-BY-4.0).

Extracts 6-hourly & 12-hourly Days 0–7 surface & 500 hPa synoptic guidance directly from
ECMWF's operational Graph-NN AI weather model (`aifs-single`) across all 49 Arkansas hubs:
  - 2m Temp (`2t`), 2m Dewpoint (`2d`), Total Precip (`tp`), 10m Winds (`10u`/`10v`), 500 hPa Height (`gh`)
Provides independent zero-quota Days 2–7 synoptic AI anchoring and Open-Meteo failover protection!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import eccodes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    finite_or_none,
    http_get_range,
    make_session,
    parallel_decode_regular_grid_blobs,
)

ECMWF_BASES = [
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]
CT = ZoneInfo("America/Chicago")

# 6-hourly through Day 4, 12-hourly Days 5–7 (18 steps = 7 full days!)
STEPS = [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 84, 96, 108, 120, 132, 144, 156, 168]

WANTED_FIELDS = {
    ("sfc", "", "2t"): "t2m",
    ("sfc", "", "2d"): "d2m",
    ("sfc", "", "tp"): "tp",
    ("sfc", "", "10u"): "u10",
    ("sfc", "", "10v"): "v10",
}


def discover_latest_aifs_cycle(sess) -> Tuple[dt.datetime, str, str]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = 12 if now_utc.hour >= 12 else 0
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for base in ECMWF_BASES:
        for step in range(5):
            cyc_dt = anchor - dt.timedelta(hours=12 * step)
            ymd = cyc_dt.strftime("%Y%m%d")
            hh = cyc_dt.strftime("%H")
            prefix = f"{base}/{ymd}/{hh}z/aifs-single/0p25/oper"
            stamp = f"{ymd}{hh}0000"
            probe = f"{prefix}/{stamp}-168h-oper-fc.index"
            try:
                r = sess.head(probe, timeout=8)
                if r.status_code == 200:
                    return cyc_dt, prefix, stamp
            except Exception:
                continue
    raise RuntimeError("No complete ECMWF AIFS 0.25° cycle found on ECMWF Open Data / S3")


def parse_aifs_index(text: str, include_gh500: bool) -> Dict[str, Tuple[int, int]]:
    wanted: Dict[str, Tuple[int, int]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        lt = str(obj.get("levtype", ""))
        lv = str(obj.get("levelist", ""))
        pm = str(obj.get("param", ""))
        key = WANTED_FIELDS.get((lt, lv, pm))
        if key is None and include_gh500 and lt == "pl" and lv == "500" and pm == "gh":
            key = "gh500"
        if key and key not in wanted:
            off = int(obj["_offset"])
            ln = int(obj["_length"])
            wanted[key] = (off, off + ln - 1)
    return wanted


def decode_regular_grid_hubs(blob: bytes) -> np.ndarray:
    gid = eccodes.codes_new_from_message(blob)
    try:
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
        lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
        dlat = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
        dlon = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
        j_pos = int(eccodes.codes_get(gid, "jScansPositively"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        grid = vals.reshape((nj, ni))
    finally:
        eccodes.codes_release(gid)

    out = np.empty(len(AR_HUBS), dtype=np.float64)
    for idx, (_hid, _name, lat, lon, _in_ar) in enumerate(AR_HUBS):
        if lon0 >= 0.0:
            c_f = ((lon % 360.0) - lon0) / dlon
        else:
            c_f = (lon - lon0) / dlon
        r_f = ((lat - lat0) / dlat) if j_pos else ((lat0 - lat) / dlat)
        r0 = max(0, min(nj - 2, int(math.floor(r_f))))
        c0 = int(math.floor(c_f)) % ni
        c1 = (c0 + 1) % ni
        fr = max(0.0, min(1.0, r_f - r0))
        fc = max(0.0, min(1.0, c_f - math.floor(c_f)))
        out[idx] = (
            grid[r0, c0] * (1.0 - fr) * (1.0 - fc)
            + grid[r0, c1] * (1.0 - fr) * fc
            + grid[r0 + 1, c0] * fr * (1.0 - fc)
            + grid[r0 + 1, c1] * fr * fc
        )
    return out


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct Zero-Quota ECMWF AIFS 0.25° Arkansas Extractor")
    ap.add_argument("--cache-dir", required=False, default="/tmp")
    _args = ap.parse_args()

    sess = make_session()
    cyc_dt, prefix, stamp = discover_latest_aifs_cycle(sess)

    def _fetch_idx(step: int):
        grib_url = f"{prefix}/{stamp}-{step}h-oper-fc.grib2"
        idx_url = f"{prefix}/{stamp}-{step}h-oper-fc.index"
        for attempt in range(4):
            try:
                r = sess.get(idx_url, timeout=12)
                if r.status_code == 200:
                    return step, grib_url, parse_aifs_index(r.text, include_gh500=(step % 24 == 0))
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(0.4 * (2 ** attempt))
                    continue
                return step, grib_url, {}
            except Exception:
                time.sleep(0.4 * (2 ** attempt))
        return step, grib_url, {}

    step_idxs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_fetch_idx, STEPS):
            if res[2]:
                step_idxs.append(res)

    jobs = []
    for step, url, fld_map in step_idxs:
        for fld, rng in fld_map.items():
            jobs.append((step, fld, url, rng))

    blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18, 3): (step, fld) for step, fld, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                blobs[key] = fut.result()
            except Exception:
                continue

    grid_vals: Dict[int, Dict[str, np.ndarray]] = {}
    decoded_map = parallel_decode_regular_grid_blobs(sorted(blobs.items()), max_workers=8)
    decoded_count = len(decoded_map)
    for (step, fld), arr in decoded_map.items():
        grid_vals.setdefault(step, {})[fld] = arr

    if not grid_vals:
        raise RuntimeError("No ECMWF AIFS 0.25° GRIB2 messages decoded")

    ordered_steps = sorted(grid_vals.keys())
    cities_out: Dict[str, List[Dict[str, Any]]] = {}

    for hi, (hub_id, _hub_name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
        day_map: Dict[str, Dict[str, Any]] = {}
        prev_tp = 0.0
        for step in ordered_steps:
            fm = grid_vals[step]
            def _g(k: str) -> Optional[float]:
                arr = fm.get(k)
                if arr is None:
                    return None
                v = float(arr[hi])
                return v if math.isfinite(v) else None

            t_k = _g("t2m")
            if t_k is None:
                continue
            t_f = (t_k - 273.15) * 9.0 / 5.0 + 32.0
            u10 = _g("u10") or 0.0
            v10 = _g("v10") or 0.0
            w_mph = math.hypot(u10, v10) * 2.23694
            # ECMWF AIFS `tp` is cumulative kg/m^2 (= mm) from step 0 (or meters if < 0.25 at 168h; check magnitude!)
            tp_raw = _g("tp")
            step_qpf_in = 0.0
            if tp_raw is not None and tp_raw >= 0.0:
                delta_tp = max(0.0, tp_raw - prev_tp)
                prev_tp = max(prev_tp, tp_raw)
                # AIFS Open Data GRIB2 `tp` is in kg/m^2 (mm); convert mm -> inches
                step_qpf_in = delta_tp / 25.4
            gh500 = _g("gh500")
            gh500_dam = None
            if gh500 is not None:
                gh_m = gh500 / 9.80665 if gh500 > 15000.0 else gh500
                gh500_dam = round(gh_m / 10.0, 1)

            valid_ct = (cyc_dt + dt.timedelta(hours=step)).astimezone(CT)
            d_iso = valid_ct.strftime("%Y-%m-%d")
            b = day_map.setdefault(
                d_iso,
                {"date": d_iso, "temps": [], "qpf_in": 0.0, "wind_max_mph": 0.0, "gh500_dam": None},
            )
            b["temps"].append(t_f)
            b["qpf_in"] += step_qpf_in
            b["wind_max_mph"] = max(b["wind_max_mph"], w_mph)
            if gh500_dam is not None:
                b["gh500_dam"] = gh500_dam

        rows = []
        for d_iso in sorted(day_map.keys()):
            b = day_map[d_iso]
            if len(b["temps"]) < 2:
                continue
            # Slight 6h->continuous diurnal extrema adjustment (+1.1°F max / -0.9°F min) for 6-hourly sampling
            tmax = max(b["temps"]) + (1.1 if len(b["temps"]) >= 3 else 1.8)
            tmin = min(b["temps"]) - (0.9 if len(b["temps"]) >= 3 else 1.5)
            rows.append(
                {
                    "date": d_iso,
                    "tmax_f": finite_or_none(tmax, 1),
                    "tmin_f": finite_or_none(tmin, 1),
                    "qpf_in": round(max(0.0, b["qpf_in"]), 2),
                    "wind_max_mph": int(round(b["wind_max_mph"])),
                    "gh500_dam": b["gh500_dam"],
                }
            )
        cities_out[hub_id] = rows

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ ECMWF AIFS 0.25°"),
        "resolution_km": 25.0,
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
