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
    RASTER_N,
    build_or_load_grid_lut,
    build_or_load_hub_lut,
    decode_grib_message,
    finite_or_none,
    http_get_range,
    http_get_text_bounded,
    make_session,
    parallel_decode_grib_blobs,
    parse_idx,
    write_ar_raster_bundle,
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


def select_nbm_records(entries: List[Dict[str, Any]], is_synoptic_12h: bool = True) -> Dict[str, Dict[str, Any]]:
    """Select exact calibrated NBM v4.3 GRIB2 records from one forecast-hour .idx file.
    - 12h temperature extrema & 12h PoP/TSTM are taken strictly on 00Z/12Z valid steps (`is_synoptic_12h=True`).
    - 6h QPF, Snow (`ASNOW` in m), and Ice (`FICEAC`/`FRZR`/`ICEA` in mm) are summed across all four 6h windows (00/06/12/18Z)!
    """
    wanted: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        var = e["var"]
        lvl = e["level"]
        tm = e["time"]
        meta = e["meta"]
        span = _acc_span_hours(tm)
        if is_synoptic_12h and var == "TMAX" and lvl == "2 m above ground":
            if "ens std dev" in meta:
                wanted.setdefault("tmax_sd", e)
            elif not meta:
                wanted.setdefault("tmax", e)
        elif is_synoptic_12h and var == "TMIN" and lvl == "2 m above ground":
            if "ens std dev" in meta:
                wanted.setdefault("tmin_sd", e)
            elif not meta:
                wanted.setdefault("tmin", e)
        elif var == "APCP" and lvl == "surface":
            if is_synoptic_12h and span == 12 and "prob >0.254" in meta:
                wanted.setdefault("pop12", e)
            elif span == 6 and not meta:
                wanted.setdefault("qpf6", e)
            elif is_synoptic_12h and span == 12 and not meta:
                wanted.setdefault("qpf12", e)
        elif var == "ASNOW" and lvl == "surface" and span in (6, 12):
            if span == 12 and not is_synoptic_12h:
                continue
            suf = "12" if span == 12 else "6"
            if "50% level" in meta:
                wanted.setdefault(f"snow_p50_{suf}", e)
            elif "90% level" in meta:
                wanted.setdefault(f"snow_p90_{suf}", e)
            elif not meta:
                wanted.setdefault(f"snow_mean_{suf}", e)
        elif var in ("FICEAC", "FRZR", "ICEA") and lvl == "surface" and span in (6, 12):
            if span == 12 and not is_synoptic_12h:
                continue
            if not meta:
                wanted.setdefault("ice12" if span == 12 else "ice6", e)
        elif is_synoptic_12h and var == "TSTM" and lvl == "surface" and span == 12 and "probability" in meta:
            wanted.setdefault("tstm12", e)
        elif var == "GUST" and lvl == "10 m above ground":
            if is_synoptic_12h and "ens std dev" in meta:
                wanted.setdefault("gust_sd", e)
            elif not meta:
                wanted.setdefault("gust", e)
    # Prefer 6h accumulations when summing all 4 daily 6h steps (00/06/12/18Z) to avoid 12h+6h double-counting;
    # fall back to 12h only if a step lacks 6h records.
    for base_k in ("qpf", "snow_p50_", "snow_p90_", "snow_mean_", "ice"):
        k12, k6 = f"{base_k}12", f"{base_k}6"
        if k6 in wanted and k12 in wanted:
            del wanted[k12]
        if base_k != "qpf":
            out_k = base_k.rstrip("_")
            if k6 in wanted:
                wanted[out_k] = wanted.pop(k6)
            elif k12 in wanted:
                wanted[out_k] = wanted.pop(k12)
    return wanted


def select_nbm_hourly_records(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Select compact 2.5 km hourly NBM v4.3 fields (`TMP`, `DPT`, `WIND`, `GUST`, `TCDC`, 1h PoP/QPF)."""
    wanted: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        var = e["var"]
        lvl = e["level"]
        tm = e["time"]
        meta = e["meta"]
        span = _acc_span_hours(tm)
        if var == "TMP" and lvl == "2 m above ground" and not meta:
            wanted.setdefault("hr_tmp", e)
        elif var == "DPT" and lvl == "2 m above ground" and not meta:
            wanted.setdefault("hr_dpt", e)
        elif var == "WIND" and lvl == "10 m above ground" and not meta:
            wanted.setdefault("hr_wind", e)
        elif var == "GUST" and lvl == "10 m above ground" and not meta:
            wanted.setdefault("hr_gust", e)
        elif var == "TCDC" and lvl == "surface" and not meta:
            wanted.setdefault("hr_cloud", e)
        elif var == "APCP" and lvl == "surface":
            if span == 1 and "prob >0.254" in meta:
                wanted.setdefault("hr_pop1h", e)
            elif span == 1 and not meta:
                wanted.setdefault("hr_qpf1h", e)
            elif span == 6 and "prob >0.254" in meta:
                wanted.setdefault("hr_pop6h", e)
            elif span == 6 and not meta:
                wanted.setdefault("hr_qpf6h", e)
    if "hr_pop1h" in wanted and "hr_pop6h" in wanted:
        del wanted["hr_pop6h"]
    if "hr_qpf1h" in wanted and "hr_qpf6h" in wanted:
        del wanted["hr_qpf6h"]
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
    grid_lut_name = f"nbm_conus_2p5km_grid{RASTER_N}_lut_v1.npz"
    lut_exists = (cache_dir / lut_path_name).exists() and (cache_dir / grid_lut_name).exists()

    # Fetch ALL four daily 6-hour valid steps (00Z, 06Z, 12Z, 18Z) out to 168h (28 steps = 7 full days)
    # so 6h QPF, Snow (ASNOW), and Ice (FICEAC) sum all 24 hours per day while 12h TMAX/TMIN/POP12 stay locked to 00Z/12Z!
    fhours: List[int] = list(range(6, 175, 6))[:28]
    synoptic_12h_set = {fh for fh in fhours if (cyc_dt + dt.timedelta(hours=fh)).hour in (0, 12)}
    hourly_fhours: List[int] = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 21, 24, 27, 30, 33, 36]
    all_fhours = sorted(set(fhours) | set(hourly_fhours))
    daily_set = set(fhours)
    hourly_set = set(hourly_fhours)

    # 1. Fetch all .idx files in parallel
    def _fetch_idx(fh: int) -> Tuple[int, str, List[Dict[str, Any]]]:
        grib_url = f"{base_url}/blend.t{hh}z.core.f{fh:03d}.co.grib2"
        txt = http_get_text_bounded(sess, f"{grib_url}.idx", timeout=12, retries=2)
        if txt is None:
            return fh, grib_url, []
        return fh, grib_url, parse_idx(txt)

    idx_results: List[Tuple[int, str, Dict[str, Dict[str, Any]]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_idx, fh) for fh in all_fhours]
        for fut in futs:
            fh, grib_url, entries = fut.result()
            if entries:
                sel: Dict[str, Dict[str, Any]] = {}
                if fh in daily_set:
                    sel.update(select_nbm_records(entries, is_synoptic_12h=(fh in synoptic_12h_set)))
                if fh in hourly_set:
                    for k, v in select_nbm_hourly_records(entries).items():
                        sel.setdefault(k, v)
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

    # 3. Bootstrap 49-hub & 128x128 Arkansas statewide raster LUTs on 1st message, then decode ALL remaining messages in parallel across 8 Ryzen cores!
    sorted_items = sorted(raw_blobs.items())
    first_key, first_blob = sorted_items[0]
    vals0, lats0, lons0 = decode_grib_message(first_blob, need_coords=(not lut_exists))
    try:
        hub_idxs = build_or_load_hub_lut(cache_dir, lut_path_name, lats0, lons0, len(vals0))
        grid_idxs = build_or_load_grid_lut(cache_dir, grid_lut_name, lats0, lons0, len(vals0), grid_n=RASTER_N)
    except Exception:
        vals0, lats0, lons0 = decode_grib_message(first_blob, need_coords=True)
        hub_idxs = build_or_load_hub_lut(cache_dir, lut_path_name, lats0, lons0, len(vals0))
        grid_idxs = build_or_load_grid_lut(cache_dir, grid_lut_name, lats0, lons0, len(vals0), grid_n=RASTER_N)

    decoded_map: Dict[Tuple[int, str], Tuple[np.ndarray, Optional[np.ndarray]]] = {
        first_key: (vals0[hub_idxs].copy(), vals0[grid_idxs].copy())
    }
    if len(sorted_items) > 1:
        decoded_map.update(parallel_decode_grib_blobs(sorted_items[1:], hub_idxs, grid_idxs, max_workers=12))
    decoded_count = len(decoded_map)

    # hub_id -> date_iso (America/Chicago) -> daily dict
    per_hub_days: Dict[str, Dict[str, Dict[str, Any]]] = {h[0]: {} for h in AR_HUBS}
    # hub_id -> forecast_hour -> hourly metrics dict
    per_hub_fh: Dict[str, Dict[int, Dict[str, Any]]] = {h[0]: {} for h in AR_HUBS}

    # Native 2.5 km 128x128 Arkansas statewide raster accumulators (serves all 3,605 towns & any map click!)
    g_sz = RASTER_N * RASTER_N
    raster_days: Dict[str, Dict[str, np.ndarray]] = {}
    raster_fh: Dict[int, Dict[str, np.ndarray]] = {}

    def _rday(date_iso: str) -> Dict[str, np.ndarray]:
        return raster_days.setdefault(
            date_iso,
            {
                "tmax_f": np.full(g_sz, np.nan, dtype=np.float32),
                "tmax_sd_f": np.full(g_sz, np.nan, dtype=np.float32),
                "tmin_f": np.full(g_sz, np.nan, dtype=np.float32),
                "tmin_sd_f": np.full(g_sz, np.nan, dtype=np.float32),
                "pop12": np.zeros(g_sz, dtype=np.float32),
                "qpf_in": np.zeros(g_sz, dtype=np.float32),
                "snow_p50": np.zeros(g_sz, dtype=np.float32),
                "snow_p90": np.zeros(g_sz, dtype=np.float32),
                "ice_in": np.zeros(g_sz, dtype=np.float32),
                "tstm": np.zeros(g_sz, dtype=np.float32),
                "gust_mph": np.zeros(g_sz, dtype=np.float32),
            },
        )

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
                "snow_mean_in": 0.0,
                "snow_p90_excess_sq": 0.0,
                "snow_p90_max": 0.0,
                "ice_in": 0.0,
                "tstm_max_pct": 0.0,
                "gust_max_mph": 0.0,
            },
        )

    def _pop6_to_pop1_arr(arr: np.ndarray) -> np.ndarray:
        p = np.clip(arr / 100.0, 0.0, 0.9999)
        return np.clip((1.0 - np.power(1.0 - p, 1.0 / 6.0)) * 100.0, 0.0, 100.0)

    def _pop6_to_pop1(val: float) -> float:
        p = max(0.0, min(0.9999, val / 100.0))
        return max(0.0, min(100.0, (1.0 - (1.0 - p) ** (1.0 / 6.0)) * 100.0))

    # Track per-(fh, date) snow_p50 and snow_p90 so 24h p90 uses sub-additive tail quadrature (never linear doubling!)
    raster_snow_mean: Dict[str, np.ndarray] = {}
    raster_snow_p90_sq: Dict[str, np.ndarray] = {}
    raster_snow_p90_max: Dict[str, np.ndarray] = {}
    # Order fields per forecast hour so snow_p50 always precedes snow_p90 and snow_mean never double-counts!
    _fld_ord = {"snow_p50": 0, "snow_mean": 1, "snow_p90": 2}
    for (fh, fld), (sampled, g_raw) in sorted(decoded_map.items(), key=lambda kv: (kv[0][0], _fld_ord.get(kv[0][1], 5), kv[0][1])):
        # Determine exact Central Time calendar date for this valid window:
        # - 12h synoptic extrema: 00Z valid TMAX (12Z-00Z) -> valid_utc - 6h; 12Z valid TMIN (00Z-12Z) -> valid_utc (morning low)
        # - 6h accumulation buckets `[valid_utc - 6h, valid_utc]` (00Z, 06Z, 12Z, 18Z): midpoint `valid_utc - 3h` maps
        #   06Z-12Z (3 AM CT), 12Z-18Z (9 AM CT), 18Z-00Z (3 PM CT), and 00Z-06Z (9 PM CT) 1-to-1 into the exact CT calendar day!
        valid_utc = cyc_dt + dt.timedelta(hours=fh)
        if fld in ("tmax", "tmax_sd", "tmin", "tmin_sd", "pop12", "tstm12", "qpf12"):
            anchor_ct = (valid_utc - dt.timedelta(hours=6)).astimezone(CT) if valid_utc.hour == 0 else valid_utc.astimezone(CT)
        else:
            anchor_ct = (valid_utc - dt.timedelta(hours=3)).astimezone(CT)
        date_iso = anchor_ct.strftime("%Y-%m-%d")

        is_hourly_fld = fld.startswith("hr_")
        if g_raw is not None:
            fin = np.isfinite(g_raw)
            if is_hourly_fld:
                rh = raster_fh.setdefault(fh, {})
                if fld == "hr_tmp":
                    rh["temp_f"] = np.where(fin, (g_raw - 273.15) * 9.0 / 5.0 + 32.0, np.nan).astype(np.float32)
                elif fld == "hr_dpt":
                    rh["dew_f"] = np.where(fin, (g_raw - 273.15) * 9.0 / 5.0 + 32.0, np.nan).astype(np.float32)
                elif fld == "hr_wind":
                    rh["wind_mph"] = np.where(fin, np.maximum(0.0, g_raw * 2.23694), np.nan).astype(np.float32)
                elif fld == "hr_gust":
                    rh["gust_mph"] = np.where(fin, np.maximum(0.0, g_raw * 2.23694), np.nan).astype(np.float32)
                elif fld == "hr_cloud":
                    rh["cloud_pct"] = np.where(fin, np.clip(g_raw, 0.0, 100.0), np.nan).astype(np.float32)
                elif fld == "hr_pop1h":
                    rh["pop_pct"] = np.where(fin, np.clip(g_raw, 0.0, 100.0), np.nan).astype(np.float32)
                elif fld == "hr_pop6h" and "pop_pct" not in rh:
                    rh["pop_pct"] = np.where(fin, _pop6_to_pop1_arr(g_raw), np.nan).astype(np.float32)
                elif fld == "hr_qpf1h":
                    rh["qpf_in"] = np.where(fin, np.maximum(0.0, g_raw) / 25.4, np.nan).astype(np.float32)
                elif fld == "hr_qpf6h" and "qpf_in" not in rh:
                    rh["qpf_in"] = np.where(fin, np.maximum(0.0, g_raw) / (25.4 * 6.0), np.nan).astype(np.float32)
            else:
                rd = _rday(date_iso)
                if fld == "tmax":
                    rd["tmax_f"] = np.where(fin, (g_raw - 273.15) * 9.0 / 5.0 + 32.0, rd["tmax_f"]).astype(np.float32)
                elif fld == "tmax_sd":
                    rd["tmax_sd_f"] = np.where(fin, np.abs(g_raw) * 9.0 / 5.0, rd["tmax_sd_f"]).astype(np.float32)
                elif fld == "tmin":
                    rd["tmin_f"] = np.where(fin, (g_raw - 273.15) * 9.0 / 5.0 + 32.0, rd["tmin_f"]).astype(np.float32)
                elif fld == "tmin_sd":
                    rd["tmin_sd_f"] = np.where(fin, np.abs(g_raw) * 9.0 / 5.0, rd["tmin_sd_f"]).astype(np.float32)
                elif fld == "pop12":
                    rd["pop12"] = np.maximum(rd["pop12"], np.where(fin, np.clip(g_raw, 0.0, 100.0), 0.0)).astype(np.float32)
                elif fld in ("qpf6", "qpf12"):
                    rd["qpf_in"] = (rd["qpf_in"] + np.where(fin, np.maximum(0.0, g_raw) / 25.4, 0.0)).astype(np.float32)
                elif fld == "snow_p50":
                    rd["snow_p50"] = (rd["snow_p50"] + np.where(fin, np.maximum(0.0, g_raw) * 39.3701, 0.0)).astype(np.float32)
                elif fld == "snow_mean":
                    sm_cur = raster_snow_mean.get(date_iso, np.zeros_like(rd["snow_p50"]))
                    raster_snow_mean[date_iso] = (sm_cur + np.where(fin, np.maximum(0.0, g_raw) * 39.3701, 0.0)).astype(np.float32)
                elif fld == "snow_p90":
                    p90_step = np.where(fin, np.maximum(0.0, g_raw) * 39.3701, 0.0).astype(np.float32)
                    p50_step_raw = decoded_map.get((fh, "snow_p50"), (None, None))[1]
                    if p50_step_raw is None:
                        p50_step_raw = decoded_map.get((fh, "snow_mean"), (None, None))[1]
                    p50_step = np.where(np.isfinite(p50_step_raw), np.maximum(0.0, p50_step_raw) * 39.3701, 0.0).astype(np.float32) if p50_step_raw is not None else np.zeros_like(p90_step)
                    ex_step = np.maximum(0.0, p90_step - p50_step)
                    raster_snow_p90_sq[date_iso] = raster_snow_p90_sq.get(date_iso, np.zeros_like(p90_step)) + ex_step * ex_step
                    raster_snow_p90_max[date_iso] = np.maximum(raster_snow_p90_max.get(date_iso, np.zeros_like(p90_step)), p90_step)
                elif fld == "ice":
                    rd["ice_in"] = (rd["ice_in"] + np.where(fin, np.maximum(0.0, g_raw) / 25.4, 0.0)).astype(np.float32)
                elif fld == "tstm12":
                    rd["tstm"] = np.maximum(rd["tstm"], np.where(fin, np.clip(g_raw, 0.0, 100.0), 0.0)).astype(np.float32)
                elif fld == "gust":
                    rd["gust_mph"] = np.maximum(rd["gust_mph"], np.where(fin, np.maximum(0.0, g_raw * 2.23694), 0.0)).astype(np.float32)

        for hi, (hub_id, _name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
            v = float(sampled[hi])
            if not math.isfinite(v):
                continue
            if is_hourly_fld:
                hb = per_hub_fh[hub_id].setdefault(fh, {})
                if fld == "hr_tmp":
                    hb["temp_f"] = (v - 273.15) * 9.0 / 5.0 + 32.0
                elif fld == "hr_dpt":
                    hb["dew_f"] = (v - 273.15) * 9.0 / 5.0 + 32.0
                elif fld == "hr_wind":
                    hb["wind_mph"] = max(0.0, v * 2.23694)
                elif fld == "hr_gust":
                    hb["gust_mph"] = max(0.0, v * 2.23694)
                elif fld == "hr_cloud":
                    hb["cloud_pct"] = max(0.0, min(100.0, v))
                elif fld == "hr_pop1h":
                    hb["pop_pct"] = max(0.0, min(100.0, v))
                elif fld == "hr_pop6h" and "pop_pct" not in hb:
                    hb["pop_pct"] = _pop6_to_pop1(v)
                elif fld == "hr_qpf1h":
                    hb["qpf_in"] = max(0.0, v) / 25.4
                elif fld == "hr_qpf6h" and "qpf_in" not in hb:
                    hb["qpf_in"] = (max(0.0, v) / 25.4) / 6.0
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
            elif fld == "snow_mean":
                b["snow_mean_in"] += max(0.0, v) * 39.3701
            elif fld == "snow_p90":
                p90_s = max(0.0, v) * 39.3701
                p50_s_arr = decoded_map.get((fh, "snow_p50"), (None, None))[0]
                if p50_s_arr is None:
                    p50_s_arr = decoded_map.get((fh, "snow_mean"), (None, None))[0]
                p50_s = (max(0.0, float(p50_s_arr[hi])) * 39.3701) if (p50_s_arr is not None and math.isfinite(float(p50_s_arr[hi]))) else 0.0
                ex = max(0.0, p90_s - p50_s)
                b["snow_p90_excess_sq"] += ex * ex
                b["snow_p90_max"] = max(b["snow_p90_max"], p90_s)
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
            snow_p50 = b["snow_p50_in"] if b["snow_p50_in"] > 0.0 else b["snow_mean_in"]
            snow_p90 = max(b["snow_p90_max"], snow_p50 + math.sqrt(max(0.0, b["snow_p90_excess_sq"])))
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
                    "snow_p50_in": round(max(0.0, snow_p50), 2),
                    "snow_p90_in": round(max(0.0, max(snow_p90, snow_p50)), 2),
                    "ice_in": round(max(0.0, b["ice_in"]), 2),
                    "tstm_max_pct": int(round(max(0.0, min(100.0, b["tstm_max_pct"])))),
                    "gust_max_mph": int(round(max(0.0, b["gust_max_mph"]))),
                }
            )
        cities_out[hub_id] = rows

    # Build contiguous 1-hour 2.5 km timelines (f001..f036) per hub via linear interpolation across 2-3h steps
    hourly_out: Dict[str, List[Dict[str, Any]]] = {}
    for hub_id, fh_map in per_hub_fh.items():
        avail_fhs = sorted(k for k, d in fh_map.items() if "temp_f" in d)
        if not avail_fhs:
            continue
        hr_rows: List[Dict[str, Any]] = []
        min_fh, max_fh = avail_fhs[0], avail_fhs[-1]
        for h_step in range(min_fh, max_fh + 1):
            if h_step in fh_map and "temp_f" in fh_map[h_step]:
                d0 = d1 = fh_map[h_step]
                frac = 0.0
            else:
                lo_fh = max(k for k in avail_fhs if k <= h_step)
                hi_fh = min(k for k in avail_fhs if k >= h_step)
                d0, d1 = fh_map[lo_fh], fh_map[hi_fh]
                frac = (h_step - lo_fh) / max(1, hi_fh - lo_fh)

            def _lerp(key: str, default: Optional[float] = None) -> Optional[float]:
                a, b = d0.get(key), d1.get(key)
                if a is not None and b is not None:
                    return a + (b - a) * frac
                return a if a is not None else (b if b is not None else default)

            t_val = _lerp("temp_f")
            if t_val is None:
                continue
            valid_ct = (cyc_dt + dt.timedelta(hours=h_step)).astimezone(CT)
            hr_rows.append(
                {
                    "time_ct": valid_ct.strftime("%Y-%m-%dT%H:00"),
                    "temp_f": finite_or_none(t_val, 1),
                    "dew_f": finite_or_none(_lerp("dew_f"), 1),
                    "wind_mph": finite_or_none(_lerp("wind_mph"), 1),
                    "gust_mph": finite_or_none(_lerp("gust_mph"), 1),
                    "cloud_pct": finite_or_none(_lerp("cloud_pct"), 0),
                    "pop_pct": finite_or_none(_lerp("pop_pct"), 0),
                    "qpf_in": finite_or_none(_lerp("qpf_in", 0.0), 3),
                }
            )
        hourly_out[hub_id] = hr_rows

    # Write compact 128x128 native 2.5 km Arkansas statewide raster bundle for all 3,605 towns & map clicks
    raster_layers: Dict[str, np.ndarray] = {}
    sorted_rdates = sorted(raster_days.keys())
    for d_iso in sorted_rdates:
        rd = raster_days[d_iso]
        sm_arr = raster_snow_mean.get(d_iso)
        if sm_arr is not None:
            rd["snow_p50"] = np.where(rd["snow_p50"] > 0.0, rd["snow_p50"], sm_arr).astype(np.float32)
        sq_arr = raster_snow_p90_sq.get(d_iso)
        mx_arr = raster_snow_p90_max.get(d_iso)
        if sq_arr is not None and mx_arr is not None:
            rd["snow_p90"] = np.maximum(mx_arr, rd["snow_p50"] + np.sqrt(np.maximum(0.0, sq_arr))).astype(np.float32)
        else:
            rd["snow_p90"] = np.maximum(rd["snow_p90"], rd["snow_p50"]).astype(np.float32)
        for k, arr in rd.items():
            raster_layers[f"d:{d_iso}:{k}"] = arr
    hourly_times_ct: List[str] = []
    for fh in sorted(raster_fh.keys()):
        if "temp_f" not in raster_fh[fh]:
            continue
        t_ct = (cyc_dt + dt.timedelta(hours=fh)).astimezone(CT).strftime("%Y-%m-%dT%H:00")
        hourly_times_ct.append(t_ct)
        for k, arr in raster_fh[fh].items():
            raster_layers[f"h:{t_ct}:{k}"] = arr
    raster_path = cache_dir / "rasters" / "nbm_ar128.bin"
    try:
        write_ar_raster_bundle(
            raster_path,
            {
                "model": "noaa_nbm_v43",
                "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "dates": sorted_rdates,
                "hourly_times": hourly_times_ct,
            },
            raster_layers,
            grid_n=RASTER_N,
        )
    except Exception:
        pass

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ NBM v4.3"),
        "resolution_km": 2.5,
        "raster_grid_n": RASTER_N,
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
        "hourly": hourly_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
