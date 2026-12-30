#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota NOAA Operational AIGFS 0.25° (AI Global Forecast System) Worker.
100% FOSS / Open-Data (`s3://noaa-nws-graphcastgfs-pds`, US Public Domain).

Extracts Days 1–14 surface temperature, dewpoint, 10m wind, 6h/12h precipitation, 500 hPa height,
and 850 hPa temperature directly from NOAA's operational AI-GFS (`aigfs.YYYYMMDD`) across all 49
Arkansas hubs with zero API quotas!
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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    finite_or_none,
    http_get_range,
    http_get_text_bounded,
    make_session,
    parallel_decode_regular_grid_blobs,
)

S3_BASE = "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com"
NOMADS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/aigfs/prod"
AIGFS_BASES = [S3_BASE, NOMADS_BASE]
CT = ZoneInfo("America/Chicago")

# True consecutive 6-hourly steps across full 16-day operational horizon (f006..f384, AIGFS v1.1):
# eliminates BOTH 2x APCP convective aliasing AND 12h diurnal-phase clipping (~5s total!).
SFC_STEPS = list(range(6, 385, 6))
PRES_STEPS = list(range(24, 385, 24))  # Daily 500 hPa height & 850 hPa temp


def discover_latest_aigfs_cycle(sess) -> Tuple[dt.datetime, str, str, int]:
    """Find newest completed operational NOAA AIGFS v1.1 cycle.
    Strictly prefers AWS S3 across the past 24h (zero rate-limiting, ~4s full 16-day decode)
    and only falls back to NOMADS if S3 has no complete cycle."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for base in AIGFS_BASES:
        for max_step in (384, 336):
            for step in range(6):
                cyc_dt = anchor - dt.timedelta(hours=6 * step)
                ymd = cyc_dt.strftime("%Y%m%d")
                hh = cyc_dt.strftime("%H")
                prefix = f"{base}/aigfs.{ymd}/{hh}/model/atmos/grib2"
                probe = f"{prefix}/aigfs.t{hh}z.sfc.f{max_step:03d}.grib2.idx"
                try:
                    r = sess.head(probe, timeout=8)
                    if r.status_code == 200:
                        return cyc_dt, prefix, hh, max_step
                except Exception:
                    continue
    raise RuntimeError("No complete NOAA AIGFS 0.25° cycle found on AWS S3 or NOMADS")


def parse_wgrib2_idx(text: str, matchers: Dict[str, Tuple[str, str]]) -> Dict[str, Tuple[int, Optional[int]]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    parsed = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) < 6:
            continue
        try:
            off = int(parts[1])
        except ValueError:
            continue
        parsed.append((off, parts[3], parts[4], parts[5]))

    out: Dict[str, Tuple[int, Optional[int]]] = {}
    for i, (off, var, lvl, fcst) in enumerate(parsed):
        end_off = parsed[i + 1][0] - 1 if i + 1 < len(parsed) else None
        for key, (want_var, want_lvl) in matchers.items():
            if key in out:
                continue
            if var != want_var or want_lvl not in lvl:
                continue
            # Strictly select 6-hour APCP buckets (e.g. "0-6", "30-36", "120-126") and skip multi-hour/day cumulative
            if key == "apcp":
                fcst_span = fcst.strip().split(" ", 1)[0]
                if "-" in fcst_span:
                    s_a, s_b = fcst_span.split("-", 1)
                    if s_a.isdigit() and s_b.isdigit() and (int(s_b) - int(s_a)) != 6:
                        continue
            out[key] = (off, end_off)
    return out


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct Zero-Quota NOAA Operational AIGFS 0.25° Arkansas Worker")
    ap.add_argument("--cache-dir", required=False, default="")
    _args = ap.parse_args()

    sess = make_session()
    cyc_dt, prefix, hh, max_step = discover_latest_aigfs_cycle(sess)
    sfc_steps = [s for s in SFC_STEPS if s <= max_step]
    pres_steps = [s for s in PRES_STEPS if s <= max_step]

    sfc_matchers = {
        "t2m": ("TMP", "2 m above ground"),
        "d2m": ("DPT", "2 m above ground"),
        "u10": ("UGRD", "10 m above ground"),
        "v10": ("VGRD", "10 m above ground"),
        "apcp": ("APCP", "surface"),
    }
    pres_matchers = {
        "gh500": ("HGT", "500 mb"),
        "t850": ("TMP", "850 mb"),
    }

    def _fetch_sfc_idx(step: int):
        grib_url = f"{prefix}/aigfs.t{hh}z.sfc.f{step:03d}.grib2"
        txt = http_get_text_bounded(sess, grib_url + ".idx", timeout=10, retries=2)
        if txt is not None:
            return step, grib_url, parse_wgrib2_idx(txt, sfc_matchers)
        return step, grib_url, {}

    def _fetch_pres_idx(step: int):
        grib_url = f"{prefix}/aigfs.t{hh}z.pres.f{step:03d}.grib2"
        txt = http_get_text_bounded(sess, grib_url + ".idx", timeout=10, retries=2)
        if txt is not None:
            return step, grib_url, parse_wgrib2_idx(txt, pres_matchers)
        return step, grib_url, {}

    jobs: List[Tuple[int, str, str, Tuple[int, Optional[int]]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        f_sfc = [ex.submit(_fetch_sfc_idx, s) for s in sfc_steps]
        f_pres = [ex.submit(_fetch_pres_idx, s) for s in pres_steps]
        for fut in f_sfc + f_pres:
            step, url, fmap = fut.result()
            for fld, rng in fmap.items():
                jobs.append((step, fld, url, rng))

    if not jobs:
        raise RuntimeError("No NOAA AIGFS index entries found")

    blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        fmap = {
            ex.submit(http_get_range, sess, url, rng, 18, 2): (step, fld)
            for step, fld, url, rng in jobs
        }
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                blobs[key] = fut.result()
            except Exception:
                continue

    decoded_map = parallel_decode_regular_grid_blobs(sorted(blobs.items()), max_workers=8)
    decoded_count = len(decoded_map)
    if decoded_count < 15:
        raise RuntimeError(f"Too few NOAA AIGFS GRIB2 records decoded ({decoded_count})")

    grid_vals: Dict[int, Dict[str, np.ndarray]] = {}
    for (step, fld), arr in decoded_map.items():
        grid_vals.setdefault(step, {})[fld] = arr

    ordered_steps = sorted(grid_vals.keys())
    cities_out: Dict[str, List[Dict[str, Any]]] = {}

    for hi, (hub_id, _hub_name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
        day_map: Dict[str, Dict[str, Any]] = {}
        for idx_s, step in enumerate(ordered_steps):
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
            d_k = _g("d2m")
            d_f = ((d_k - 273.15) * 9.0 / 5.0 + 32.0) if d_k is not None else None
            u10 = _g("u10") or 0.0
            v10 = _g("v10") or 0.0
            w_mph = math.hypot(u10, v10) * 2.23694
            apcp_mm = _g("apcp")
            # True consecutive 6-hour APCP buckets (zero 2x aliasing!) attributed to 6h midpoint in CT
            step_qpf_in = (max(0.0, apcp_mm) / 25.4) if apcp_mm is not None else 0.0

            gh500 = _g("gh500")
            gh500_dam = round(gh500 / 10.0, 1) if gh500 is not None else None
            t850_k = _g("t850")
            t850_c = round(t850_k - 273.15, 1) if t850_k is not None else None

            valid_ct = (cyc_dt + dt.timedelta(hours=step)).astimezone(CT)
            d_iso = valid_ct.strftime("%Y-%m-%d")
            qpf_iso = (cyc_dt + dt.timedelta(hours=step - 3)).astimezone(CT).strftime("%Y-%m-%d")
            b = day_map.setdefault(
                d_iso,
                {"date": d_iso, "temps": [], "dews": [], "qpf_in": 0.0, "wind_max_mph": 0.0, "gh500_dam": None, "t850_c": None},
            )
            b["temps"].append(t_f)
            if d_f is not None:
                b["dews"].append(d_f)
            qb = day_map.setdefault(
                qpf_iso,
                {"date": qpf_iso, "temps": [], "dews": [], "qpf_in": 0.0, "wind_max_mph": 0.0, "gh500_dam": None, "t850_c": None},
            )
            qb["qpf_in"] += step_qpf_in
            b["wind_max_mph"] = max(b["wind_max_mph"], w_mph)
            if gh500_dam is not None:
                b["gh500_dam"] = gh500_dam
            if t850_c is not None:
                b["t850_c"] = t850_c

        rows = []
        for d_iso in sorted(day_map.keys()):
            b = day_map[d_iso]
            if len(b["temps"]) < 3:
                continue
            tmax = max(b["temps"]) + 1.0
            tmin = min(b["temps"]) - 0.7
            rows.append(
                {
                    "date": d_iso,
                    "tmax_f": finite_or_none(tmax, 1),
                    "tmin_f": finite_or_none(tmin, 1),
                    "dew_max_f": finite_or_none(max(b["dews"]), 1) if b["dews"] else None,
                    "qpf_in": round(max(0.0, b["qpf_in"]), 2),
                    "wind_max_mph": int(round(b["wind_max_mph"])),
                    "gh500_dam": b["gh500_dam"],
                    "t850_c": b["t850_c"],
                }
            )
        cities_out[hub_id] = rows

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ NOAA AIGFS v1.1 0.25°"),
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
