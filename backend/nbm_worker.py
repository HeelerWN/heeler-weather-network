#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 NOAA NBM v4.3 2.5 km Extractor.
100% FOSS / Open-Data (`s3://noaa-nbm-grib2-pds`).

Extracts true 12-hour continuous TMAX / TMIN + ensemble std dev (p10/p50/p90!),
calibrated 12h PoP (`prob >0.254`), 6h QPF, p10/p50/p90 Snow (`ASNOW`), Ice (`FRZR`),
Prob Thunder (`TSTM`), and calibrated 10m Gusts across all 49 Arkansas hubs for Days 0–6.
Eliminates Open-Meteo's 1-hour snapshot high/low clipping bias at zero API quota!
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
    finite_or_none,
    http_get_range,
    make_session,
    parse_idx,
)

S3_BASE = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
CT = ZoneInfo("America/Chicago")
Z90 = 1.28155


def discover_latest_nbm_cycle(sess) -> Tuple[dt.datetime, str]:
    """Find newest completed 6-hourly NBM core cycle (00Z/06Z/12Z/18Z) having f030+f054."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    # Check current and past 4 synoptic cycles (6h spacing)
    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for step in range(5):
        cyc_dt = anchor - dt.timedelta(hours=6 * step)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        base_url = f"{S3_BASE}/blend.{ymd}/{hh}/core"
        probe = f"{base_url}/blend.t{hh}z.core.f078.co.grib2.idx"
        try:
            r = sess.head(probe, timeout=8)
            if r.status_code == 200:
                return cyc_dt, base_url
        except Exception:
            continue
    raise RuntimeError("No complete 6-hourly NOAA NBM v4.3 core cycle found on AWS S3")


_ACC_SPAN_RE = re.compile(r"(\d+)-(\d+)\s+hour\s+acc")


def _acc_span_hours(tm: str) -> Optional[int]:
    m = _ACC_SPAN_RE.search(tm)
    if not m:
        return None
    return int(m.group(2)) - int(m.group(1))


def select_nbm_records(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Select exact calibrated NBM v4.3 GRIB2 records from one forecast-hour .idx file."""
    wanted: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        var = e["var"]
        lvl = e["level"]
        tm = e["time"]
        meta = e["meta"]
        span = _acc_span_hours(tm)
        if var == "TMAX" and lvl == "2 m above ground":
            if "ens std dev" in meta:
                wanted.setdefault("tmax_sd", e)
            elif not meta:
                wanted.setdefault("tmax", e)
        elif var == "TMIN" and lvl == "2 m above ground":
            if "ens std dev" in meta:
                wanted.setdefault("tmin_sd", e)
            elif not meta:
                wanted.setdefault("tmin", e)
        elif var == "APCP" and lvl == "surface":
            if span == 12 and "prob >0.254" in meta:
                wanted.setdefault("pop12", e)
            elif span == 12 and not meta:
                wanted.setdefault("qpf12", e)
            elif span == 6 and not meta:
                wanted.setdefault("qpf6", e)
        elif var == "ASNOW" and lvl == "surface" and span in (6, 12):
            if "50% level" in meta:
                wanted.setdefault("snow_p50", e)
            elif "90% level" in meta:
                wanted.setdefault("snow_p90", e)
            elif not meta:
                wanted.setdefault("snow_mean", e)
        elif var in ("FRZR", "ICEA") and lvl == "surface" and span in (6, 12) and not meta:
            wanted.setdefault("ice", e)
        elif var == "TSTM" and lvl == "surface" and span == 12 and "probability" in meta:
            wanted.setdefault("tstm12", e)
        elif var == "GUST" and lvl == "10 m above ground":
            if "ens std dev" in meta:
                wanted.setdefault("gust_sd", e)
            elif not meta:
                wanted.setdefault("gust", e)
    # Prefer 12h QPF over 6h QPF when both exist in the same forecast file
    if "qpf12" in wanted and "qpf6" in wanted:
        del wanted["qpf6"]
    return wanted


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct AWS S3 NOAA NBM v4.3 2.5km Arkansas Extractor")
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sess = make_session()
    cyc_dt, base_url = discover_latest_nbm_cycle(sess)
    hh = cyc_dt.strftime("%H")
    lut_path_name = "nbm_conus_2p5km_hubs_lut_v1.npz"
    lut_exists = (cache_dir / lut_path_name).exists()

    # Select exact 12-hour forecast steps landing on 00Z (TMAX) and 12Z (TMIN) out to ~168h (7 days)
    # Every 00Z file gives daytime TMAX (12Z-00Z) + daytime 12h PoP/QPF/Snow/TSTM/Gust;
    # Every 12Z file gives overnight TMIN (00Z-12Z) + overnight 12h PoP/QPF/Snow/TSTM/Gust!
    fhours: List[int] = []
    for fh in range(6, 175, 6):
        valid_utc = cyc_dt + dt.timedelta(hours=fh)
        if valid_utc.hour in (0, 12):
            fhours.append(fh)
    # Keep up to 14 twelve-hour windows (~7 full days)
    fhours = fhours[:14]

    # 1. Fetch all .idx files in parallel
    def _fetch_idx(fh: int) -> Tuple[int, str, List[Dict[str, Any]]]:
        grib_url = f"{base_url}/blend.t{hh}z.core.f{fh:03d}.co.grib2"
        r = sess.get(f"{grib_url}.idx", timeout=12)
        if r.status_code != 200:
            return fh, grib_url, []
        return fh, grib_url, parse_idx(r.text)

    idx_results: List[Tuple[int, str, Dict[str, Dict[str, Any]]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_idx, fh) for fh in fhours]
        for fut in futs:
            fh, grib_url, entries = fut.result()
            if entries:
                sel = select_nbm_records(entries)
                if sel:
                    idx_results.append((fh, grib_url, sel))

    if not idx_results:
        raise RuntimeError("No usable NBM v4.3 GRIB2 records found in discovered cycle")

    # 2. Download all needed GRIB2 byte ranges in parallel (typically ~60 tiny slices)
    download_jobs: List[Tuple[int, str, str, Tuple[int, Optional[int]]]] = []
    for fh, grib_url, sel in idx_results:
        for field_name, rec in sel.items():
            download_jobs.append((fh, field_name, grib_url, (rec["offset"], rec["end"])))

    raw_blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        fut_map = {
            ex.submit(http_get_range, sess, url, rng, 18): (fh, fld)
            for fh, fld, url, rng in download_jobs
        }
        for fut in concurrent.futures.as_completed(fut_map):
            key = fut_map[fut]
            try:
                raw_blobs[key] = fut.result()
            except Exception:
                continue

    if not raw_blobs:
        raise RuntimeError("Failed to download NBM v4.3 byte-range messages")

    # 3. Decode GRIB2 messages sequentially (ecCodes safe) and sample all 49 AR hubs
    hub_idxs: Optional[np.ndarray] = None
    decoded_count = 0

    # hub_id -> date_iso (America/Chicago) -> daily dict
    per_hub_days: Dict[str, Dict[str, Dict[str, Any]]] = {h[0]: {} for h in AR_HUBS}

    def _day_bucket(hub_id: str, date_iso: str) -> Dict[str, Any]:
        return per_hub_days[hub_id].setdefault(
            date_iso,
            {
                "date": date_iso,
                "tmax_f": None,
                "tmax_sd_f": None,
                "tmin_f": None,
                "tmin_sd_f": None,
                "pop12_max_pct": 0.0,
                "qpf_in": 0.0,
                "snow_p50_in": 0.0,
                "snow_p90_in": 0.0,
                "ice_in": 0.0,
                "tstm_max_pct": 0.0,
                "gust_max_mph": 0.0,
            },
        )

    for (fh, fld), blob in sorted(raw_blobs.items()):
        need_coords = (hub_idxs is None) and (not lut_exists)
        try:
            vals, lats, lons = decode_grib_message(blob, need_coords=need_coords)
        except Exception:
            continue
        if hub_idxs is None:
            try:
                hub_idxs = build_or_load_hub_lut(cache_dir, lut_path_name, lats, lons, len(vals))
            except Exception:
                vals, lats, lons = decode_grib_message(blob, need_coords=True)
                hub_idxs = build_or_load_hub_lut(cache_dir, lut_path_name, lats, lons, len(vals))
        decoded_count += 1

        # Determine exact Central Time calendar date for this valid window:
        # - 00Z valid (TMAX over 12Z-00Z) belongs to the daytime calendar date ending at 00Z (valid_utc - 6h -> local afternoon)
        # - 12Z valid (TMIN over 00Z-12Z) belongs to the morning calendar date at 12Z (valid_utc -> 06:00 CST / 07:00 CDT)
        valid_utc = cyc_dt + dt.timedelta(hours=fh)
        anchor_ct = (valid_utc - dt.timedelta(hours=6)).astimezone(CT) if valid_utc.hour == 0 else valid_utc.astimezone(CT)
        date_iso = anchor_ct.strftime("%Y-%m-%d")

        sampled = vals[hub_idxs]
        for hi, (hub_id, _name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
            v = float(sampled[hi])
            if not math.isfinite(v):
                continue
            b = _day_bucket(hub_id, date_iso)
            if fld == "tmax":
                # Kelvin -> °F
                b["tmax_f"] = (v - 273.15) * 9.0 / 5.0 + 32.0
            elif fld == "tmax_sd":
                # Kelvin std dev -> °F delta
                b["tmax_sd_f"] = abs(v) * 9.0 / 5.0
            elif fld == "tmin":
                b["tmin_f"] = (v - 273.15) * 9.0 / 5.0 + 32.0
            elif fld == "tmin_sd":
                b["tmin_sd_f"] = abs(v) * 9.0 / 5.0
            elif fld == "pop12":
                b["pop12_max_pct"] = max(b["pop12_max_pct"], max(0.0, min(100.0, v)))
            elif fld in ("qpf6", "qpf12"):
                # kg/m^2 (= mm) -> inches
                b["qpf_in"] += max(0.0, v) / 25.4
            elif fld == "snow_p50":
                # meters -> inches
                b["snow_p50_in"] += max(0.0, v) * 39.3701
            elif fld == "snow_p90":
                b["snow_p90_in"] += max(0.0, v) * 39.3701
            elif fld == "snow_mean" and b["snow_p50_in"] <= 0.0:
                b["snow_p50_in"] += max(0.0, v) * 39.3701
            elif fld == "ice":
                # kg/m^2 (= mm liquid eq) -> inches
                b["ice_in"] += max(0.0, v) / 25.4
            elif fld == "tstm12":
                b["tstm_max_pct"] = max(b["tstm_max_pct"], max(0.0, min(100.0, v)))
            elif fld == "gust":
                # m/s -> mph
                b["gust_max_mph"] = max(b["gust_max_mph"], max(0.0, v * 2.23694))

    # Format clean JSON output per hub
    cities_out: Dict[str, List[Dict[str, Any]]] = {}
    for hub_id, day_map in per_hub_days.items():
        rows = []
        for date_iso in sorted(day_map.keys()):
            b = day_map[date_iso]
            tmax = b["tmax_f"]
            tmax_sd = b["tmax_sd_f"] if b["tmax_sd_f"] is not None else 2.2
            tmin = b["tmin_f"]
            tmin_sd = b["tmin_sd_f"] if b["tmin_sd_f"] is not None else 2.2
            rows.append(
                {
                    "date": date_iso,
                    "tmax_f": finite_or_none(tmax, 1) if tmax is not None else None,
                    "tmax_p10_f": finite_or_none(tmax - Z90 * tmax_sd, 1) if tmax is not None else None,
                    "tmax_p90_f": finite_or_none(tmax + Z90 * tmax_sd, 1) if tmax is not None else None,
                    "tmin_f": finite_or_none(tmin, 1) if tmin is not None else None,
                    "tmin_p10_f": finite_or_none(tmin - Z90 * tmin_sd, 1) if tmin is not None else None,
                    "tmin_p90_f": finite_or_none(tmin + Z90 * tmin_sd, 1) if tmin is not None else None,
                    "pop12_max_pct": int(round(max(0.0, min(100.0, b["pop12_max_pct"])))),
                    "qpf_in": round(max(0.0, b["qpf_in"]), 2),
                    "snow_p50_in": round(max(0.0, b["snow_p50_in"]), 2),
                    "snow_p90_in": round(max(0.0, max(b["snow_p90_in"], b["snow_p50_in"])), 2),
                    "ice_in": round(max(0.0, b["ice_in"]), 2),
                    "tstm_max_pct": int(round(max(0.0, min(100.0, b["tstm_max_pct"])))),
                    "gust_max_mph": int(round(max(0.0, b["gust_max_mph"]))),
                }
            )
        cities_out[hub_id] = rows

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ NBM v4.3"),
        "resolution_km": 2.5,
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
