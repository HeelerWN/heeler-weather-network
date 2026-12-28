#!/usr/bin/env python3
"""
Heeler Weather Network — Direct AWS S3 15-Minute NOAA HRRR `wrfsubhf` Convective Storm-Arrival Extractor.
100% FOSS / Open-Data (`s3://noaa-hrrr-bdp-pds`).

Extracts 15-minute storm-scale slices (+15 min to +360 min = 24 sub-hourly steps across `wrfsubhf01..06`)
for all 49 Arkansas hubs:
  - Composite Reflectivity (`REFC`, dBZ) -> exact 15-minute squall-line & supercell arrival/departure times
  - Surface Wind Gusts (`GUST`, mph) -> exact 15-minute peak gust window
  - 2m Temperature (`TMP`, °F) -> 15-minute cold-front / outflow boundary drop detection
  - 15-Minute Rainfall Burst (`APCP`, inches) -> intense flash-flood core rates
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    build_or_load_hub_lut,
    decode_grib_message,
    http_get_range,
    http_get_text_bounded,
    make_session,
    parallel_decode_grib_blobs,
    parse_idx,
)

S3_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
CT = ZoneInfo("America/Chicago")
_MIN_RE = re.compile(r"(\d+)\s+min\s+fcst")
_ACC_MIN_RE = re.compile(r"(\d+)-(\d+)\s+min\s+acc")


def discover_latest_subhf_cycle(sess) -> Tuple[dt.datetime, str]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    for dh in range(1, 6):
        cyc_dt = (now_utc - dt.timedelta(hours=dh)).replace(minute=0, second=0, microsecond=0)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        base_url = f"{S3_BASE}/hrrr.{ymd}/conus"
        probe = f"{base_url}/hrrr.t{hh}z.wrfsubhf06.grib2.idx"
        try:
            if sess.head(probe, timeout=8).status_code == 200:
                return cyc_dt, base_url
        except Exception:
            continue
    raise RuntimeError("No completed HRRR wrfsubhf 15-minute cycle found on AWS S3")


def select_subhf_records(entries: List[Dict[str, Any]]) -> List[Tuple[int, str, Dict[str, Any]]]:
    """Returns list of (lead_minutes, field_name, idx_entry) across all 4 15-min steps in one hourly file."""
    picked: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for e in entries:
        v, lvl, tm = e["var"], e["level"], e.get("time", "")
        if v == "REFC" and lvl == "entire atmosphere":
            m = _MIN_RE.search(tm)
            if m:
                picked.setdefault((int(m.group(1)), "refc"), e)
        elif v == "GUST" and lvl == "surface":
            m = _MIN_RE.search(tm)
            if m:
                picked.setdefault((int(m.group(1)), "gust"), e)
        elif v == "TMP" and lvl == "2 m above ground":
            m = _MIN_RE.search(tm)
            if m:
                picked.setdefault((int(m.group(1)), "tmp2m"), e)
        elif v == "APCP" and lvl == "surface":
            m = _ACC_MIN_RE.search(tm)
            if m and (int(m.group(2)) - int(m.group(1))) == 15:
                picked.setdefault((int(m.group(2)), "apcp15"), e)
    return [(lm, fld, rec) for (lm, fld), rec in sorted(picked.items())]


def fmt_ct_15m(d: dt.datetime) -> str:
    return d.strftime("%-I:%M %p CT")


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct AWS S3 15-Min NOAA HRRR Storm-Arrival Extractor")
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sess = make_session()
    cyc_dt, base_url = discover_latest_subhf_cycle(sess)
    hh = cyc_dt.strftime("%H")
    lut_name = "hrrr_conus_3km_hubs_lut_v1.npz"
    lut_exists = (cache_dir / lut_name).exists()

    fhs = [1, 2, 3, 4, 5, 6]

    def _fetch_idx(fh: int):
        grib_url = f"{base_url}/hrrr.t{hh}z.wrfsubhf{fh:02d}.grib2"
        txt = http_get_text_bounded(sess, f"{grib_url}.idx", timeout=12, retries=2)
        if txt is None:
            return grib_url, []
        return grib_url, select_subhf_records(parse_idx(txt))

    jobs: List[Tuple[int, str, str, Tuple[int, Optional[int]]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for grib_url, items in ex.map(_fetch_idx, fhs):
            for lm, fld, rec in items:
                jobs.append((lm, fld, grib_url, (rec["offset"], rec["end"])))

    blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18, 3): (lm, fld) for lm, fld, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                blobs[key] = fut.result()
            except Exception:
                continue

    if not blobs:
        raise RuntimeError("No HRRR wrfsubhf 15-min GRIB2 messages downloaded")

    sorted_items = sorted(blobs.items())
    first_key, first_blob = sorted_items[0]
    vals0, lats0, lons0 = decode_grib_message(first_blob, need_coords=(not lut_exists))
    try:
        hub_idxs = build_or_load_hub_lut(cache_dir, lut_name, lats0, lons0, len(vals0))
    except Exception:
        vals0, lats0, lons0 = decode_grib_message(first_blob, need_coords=True)
        hub_idxs = build_or_load_hub_lut(cache_dir, lut_name, lats0, lons0, len(vals0))

    decoded_map = {first_key: (vals0[hub_idxs].copy(), None)}
    if len(sorted_items) > 1:
        decoded_map.update(parallel_decode_grib_blobs(sorted_items[1:], hub_idxs, None, max_workers=8))
    decoded_count = len(decoded_map)
    # lead_min -> fld -> array[49]
    grid_vals: Dict[int, Dict[str, np.ndarray]] = {}
    for (lm, fld), (hv, _gv) in decoded_map.items():
        grid_vals.setdefault(lm, {})[fld] = hv

    if not grid_vals:
        raise RuntimeError("No HRRR wrfsubhf 15-min GRIB2 messages decoded")

    ordered_mins = sorted(grid_vals.keys())
    now_utc = dt.datetime.now(dt.timezone.utc)
    min_active_utc = now_utc - dt.timedelta(minutes=15)
    cities_out: Dict[str, Dict[str, Any]] = {}
    ar_max_refc = 0.0
    ar_max_gust = 0.0
    ar_max_15m_rain = 0.0
    first_arrival_min: Optional[int] = None
    first_arrival_hub: Optional[str] = None
    first_arrival_label: Optional[str] = None
    active_hub_count = 0

    for hi, (hub_id, hub_name, _lat, _lon, in_ar) in enumerate(AR_HUBS):
        peak_refc = 0.0
        peak_gust = 0.0
        peak_rain15 = 0.0
        max_drop15 = 0.0
        prev_tf: Optional[float] = None
        arrival_dt: Optional[dt.datetime] = None
        arrival_lm: Optional[int] = None
        peak_dt: Optional[dt.datetime] = None
        end_dt: Optional[dt.datetime] = None

        for lm in ordered_mins:
            v_utc = cyc_dt + dt.timedelta(minutes=lm)
            fm = grid_vals[lm]
            def _g(k: str) -> float:
                arr = fm.get(k)
                if arr is None:
                    return 0.0
                v = float(arr[hi])
                return v if math.isfinite(v) else 0.0

            refc = _g("refc")
            gust_mph = max(0.0, _g("gust") * 2.23694)
            rain15_in = max(0.0, _g("apcp15")) / 25.4
            t_k = _g("tmp2m")
            t_f = (t_k - 273.15) * 9.0 / 5.0 + 32.0 if t_k > 150.0 else None
            if v_utc < min_active_utc:
                if t_f is not None:
                    prev_tf = t_f
                continue
            if t_f is not None and prev_tf is not None:
                drop = prev_tf - t_f
                if drop > max_drop15:
                    max_drop15 = drop
            if t_f is not None:
                prev_tf = t_f

            vdt = v_utc.astimezone(CT)
            if refc > peak_refc:
                peak_refc = refc
                if refc >= 35.0:
                    peak_dt = vdt
            if gust_mph > peak_gust:
                peak_gust = gust_mph
                if peak_dt is None and refc >= 28.0 and gust_mph >= 38.0:
                    peak_dt = vdt
            if rain15_in > peak_rain15:
                peak_rain15 = rain15_in

            # Require convective echo (>=38 dBZ, or >=28 dBZ with >=40 mph gust) so 0 dBZ dry gradient wind never false-triggers storm arrival!
            if refc >= 38.0 or (refc >= 28.0 and gust_mph >= 40.0):
                if arrival_dt is None:
                    arrival_dt = vdt
                    arrival_lm = max(0, int(round((v_utc - now_utc).total_seconds() / 60.0)))
                end_dt = vdt

        cities_out[hub_id] = {
            "peak_refc_dbz": round(peak_refc, 1),
            "peak_gust_mph": int(round(peak_gust)),
            "peak_15m_rain_in": round(peak_rain15, 2),
            "max_15m_temp_drop_f": round(max_drop15, 1),
            "storm_arrival_ct": fmt_ct_15m(arrival_dt) if arrival_dt else None,
            "storm_peak_ct": fmt_ct_15m(peak_dt) if peak_dt else None,
            "storm_end_ct": fmt_ct_15m(end_dt) if end_dt else None,
        }
        if in_ar:
            ar_max_refc = max(ar_max_refc, peak_refc)
            ar_max_gust = max(ar_max_gust, peak_gust)
            ar_max_15m_rain = max(ar_max_15m_rain, peak_rain15)
            if arrival_dt is not None and arrival_lm is not None:
                active_hub_count += 1
                if first_arrival_min is None or arrival_lm < first_arrival_min:
                    first_arrival_min = arrival_lm
                    first_arrival_hub = hub_name
                    first_arrival_label = fmt_ct_15m(arrival_dt)

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ HRRR 15-Min"),
        "resolution_km": 3.0,
        "window_hours": 6,
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "ar_summary": {
            "active_storms": active_hub_count > 0,
            "active_hub_count": active_hub_count,
            "max_refc_dbz": round(ar_max_refc, 1),
            "max_gust_mph": int(round(ar_max_gust)),
            "max_15m_rain_in": round(ar_max_15m_rain, 2),
            "first_arrival_hub": first_arrival_hub,
            "first_arrival_ct": first_arrival_label,
        },
        "cities": cities_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
