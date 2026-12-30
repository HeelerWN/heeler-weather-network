#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 NOAA HRRR 3 km Storm & Winter Extractor.
100% FOSS / Open-Data (`s3://noaa-hrrr-bdp-pds`).

Extracts high-resolution 3 km convective, winter p-type, and smoke diagnostics across all 49 AR hubs:
  - MLCAPE (90-0 mb), MLCIN (90-0 mb), MUCAPE (255-0 mb), MUCIN (255-0 mb), SBCAPE
  - 0-1 km SRH & 0-3 km SRH (`HLCY`), 0-6 km bulk wind shear (`VUCSH`/`VVCSH`)
  - Exact Significant Tornado Parameter (STP) & Supercell Composite Parameter (SCP)
  - 2-5 km Max Updraft Helicity (`MXUPHL`), Composite Reflectivity (`REFC`), 10m Gust (`GUST`)
  - Categorical Winter Precip-Type flags (`CSNOW`, `CICEP`, `CFRZR`, `CRAIN`)
  - Near-Surface Smoke Concentration (`MASSDEN` at 8 m AGL in ug/m^3 -> HRRR-Smoke!)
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

S3_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
CT = ZoneInfo("America/Chicago")


def discover_latest_hrrr_cycle(sess) -> Tuple[dt.datetime, str, List[int]]:
    """Find newest completed HRRR cycle that covers the active SPC Day 1 window through 12Z next morning.
    - From 18Z–05Z (afternoon/evening/overnight): 18h cycles reach 12Z next morning, so use the freshest hourly run.
    - From 06Z–17Z (early morning/midday): 18h odd-hour cycles stop BEFORE tonight's severe window (e.g. 07Z ends at 7 PM CT!),
      so prefer the latest completed 36h synoptic cycle (00/06/12/18Z) with 3-hour sampling through f30 + f36."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    d1_date_utc = (now_utc - dt.timedelta(hours=6)).date()
    d1_end_utc = dt.datetime.combine(
        d1_date_utc + dt.timedelta(days=1),
        dt.time(12, 0),
        tzinfo=dt.timezone.utc,
    )
    need_extended = (d1_end_utc - now_utc) > dt.timedelta(hours=17)

    fallback_18h: Optional[Tuple[dt.datetime, str, List[int]]] = None
    for dh in range(1, 9):
        cyc_dt = (now_utc - dt.timedelta(hours=dh)).replace(minute=0, second=0, microsecond=0)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        base_url = f"{S3_BASE}/hrrr.{ymd}/conus"
        is_synoptic = cyc_dt.hour in (0, 6, 12, 18)
        if need_extended and not is_synoptic:
            # Record newest 18h cycle strictly as fallback if no extended synoptic cycle is ready yet
            if fallback_18h is None and dh <= 4:
                try:
                    if sess.head(f"{base_url}/hrrr.t{hh}z.wrfsfcf18.grib2.idx", timeout=6).status_code == 200:
                        fallback_18h = (cyc_dt, base_url, [1, 3, 6, 9, 12, 15, 18])
                except Exception:
                    pass
            continue
        probe = f"{base_url}/hrrr.t{hh}z.wrfsfcf18.grib2.idx"
        try:
            r = sess.head(probe, timeout=8)
            if r.status_code == 200:
                fhs = [1, 3, 6, 9, 12, 15, 18]
                if is_synoptic:
                    try:
                        if sess.head(f"{base_url}/hrrr.t{hh}z.wrfsfcf36.grib2.idx", timeout=6).status_code == 200:
                            fhs.extend([21, 24, 27, 30, 36])
                        elif need_extended:
                            continue
                    except Exception:
                        if need_extended:
                            continue
                return cyc_dt, base_url, fhs
        except Exception:
            continue
    if fallback_18h is not None:
        return fallback_18h
    raise RuntimeError("No completed NOAA HRRR 3km cycle found on AWS S3")


def select_hrrr_records(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    wanted: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        v, lvl = e["var"], e["level"]
        if v == "CAPE" and lvl == "90-0 mb above ground":
            wanted.setdefault("mlcape", e)
        elif v == "CIN" and lvl == "90-0 mb above ground":
            wanted.setdefault("mlcin", e)
        elif v == "CAPE" and lvl == "255-0 mb above ground":
            wanted.setdefault("mucape", e)
        elif v == "CIN" and lvl == "255-0 mb above ground":
            wanted.setdefault("mucin", e)
        elif v == "CAPE" and lvl == "0-3000 m above ground":
            wanted.setdefault("cape03", e)
        elif v == "4LFTX" and "180-0 mb" in lvl:
            wanted.setdefault("muli", e)
        elif v == "HLCY" and lvl == "1000-0 m above ground":
            wanted.setdefault("srh01", e)
        elif v == "HLCY" and lvl == "3000-0 m above ground":
            wanted.setdefault("srh03", e)
        elif v == "VUCSH" and lvl == "0-1000 m above ground":
            wanted.setdefault("ush01", e)
        elif v == "VVCSH" and lvl == "0-1000 m above ground":
            wanted.setdefault("vsh01", e)
        elif v == "VUCSH" and lvl == "0-6000 m above ground":
            wanted.setdefault("ush06", e)
        elif v == "VVCSH" and lvl == "0-6000 m above ground":
            wanted.setdefault("vsh06", e)
        elif v == "UGRD" and lvl == "700 mb":
            wanted.setdefault("u700", e)
        elif v == "VGRD" and lvl == "700 mb":
            wanted.setdefault("v700", e)
        elif v == "TMP" and lvl == "700 mb":
            wanted.setdefault("t700", e)
        elif v == "TMP" and lvl == "500 mb":
            wanted.setdefault("t500", e)
        elif v == "MXUPHL" and lvl == "5000-2000 m above ground":
            wanted.setdefault("uh25", e)
        elif v == "GUST" and lvl == "surface":
            wanted.setdefault("gust", e)
        elif v == "REFC" and lvl == "entire atmosphere":
            wanted.setdefault("refc", e)
        elif v == "CSNOW" and lvl == "surface":
            wanted.setdefault("csnow", e)
        elif v == "CICEP" and lvl == "surface":
            wanted.setdefault("cicep", e)
        elif v == "CFRZR" and lvl == "surface":
            wanted.setdefault("cfrzr", e)
        elif v == "CRAIN" and lvl == "surface":
            wanted.setdefault("crain", e)
        elif v == "MASSDEN" and lvl == "8 m above ground":
            wanted.setdefault("smoke", e)
        elif v == "TMP" and lvl == "2 m above ground":
            wanted.setdefault("tmp2m", e)
        elif v == "DPT" and lvl == "2 m above ground":
            wanted.setdefault("dpt2m", e)
        elif v == "TCDC" and lvl == "entire atmosphere":
            wanted.setdefault("tcdc", e)
        elif v == "UGRD" and lvl == "10 m above ground":
            wanted.setdefault("u10", e)
        elif v == "VGRD" and lvl == "10 m above ground":
            wanted.setdefault("v10", e)
        elif v == "APCP" and lvl == "surface" and "hour acc" in e.get("time", ""):
            tm = e.get("time", "")
            m_acc = re.search(r"(\d+)-(\d+)\s+hour\s+acc", tm)
            span = (int(m_acc.group(2)) - int(m_acc.group(1))) if m_acc else 99
            prev_apcp = wanted.get("apcp")
            prev_span = int(prev_apcp.get("_span", 99)) if prev_apcp else 99
            # Strictly prefer 1-hour step accumulation (span==1) over run-total 0-N hour acc!
            if prev_apcp is None or span < prev_span:
                ec = dict(e)
                ec["_span"] = max(1, span)
                wanted["apcp"] = ec
        elif v == "PRES" and lvl == "surface":
            wanted.setdefault("pres", e)
        elif v == "VIS" and lvl == "surface":
            wanted.setdefault("vis", e)
        elif v == "SNOD" and lvl == "surface":
            wanted.setdefault("snod", e)
        elif v == "MSTAV" and "underground" in lvl:
            wanted.setdefault("mstav", e)
    return wanted


def compute_stp(
    mlcape: float,
    mlcin: float,
    srh01: float,
    shear06_ms: float,
    lcl_m: Optional[float] = None,
) -> float:
    """Fixed-layer Significant Tornado Parameter (STP) with CIN cap & LCL terms."""
    if mlcape < 100.0 or srh01 <= 0.0 or shear06_ms < 12.5:
        return 0.0
    cape_t = mlcape / 1500.0
    srh_t = srh01 / 150.0
    shr_t = min(shear06_ms, 30.0) / 20.0
    if mlcin <= -200.0:
        cin_t = 0.0
    elif mlcin >= -50.0:
        cin_t = 1.0
    else:
        cin_t = (200.0 + mlcin) / 150.0
    if lcl_m is None or lcl_m <= 1000.0:
        lcl_t = 1.0
    elif lcl_m >= 2000.0:
        lcl_t = 0.0
    else:
        lcl_t = (2000.0 - lcl_m) / 1000.0
    return max(0.0, cape_t * srh_t * shr_t * cin_t * lcl_t)


def compute_scp(mucape: float, srh03: float, shear06_ms: float) -> float:
    if mucape < 150.0 or srh03 <= 0.0 or shear06_ms < 10.0:
        return 0.0
    return max(0.0, (mucape / 1000.0) * (srh03 / 50.0) * (min(shear06_ms, 20.0) / 20.0))


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct AWS S3 NOAA HRRR 3km Arkansas Storm/Winter/Smoke Extractor")
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sess = make_session()
    cyc_dt, base_url, fhs = discover_latest_hrrr_cycle(sess)
    hh = cyc_dt.strftime("%H")
    lut_name = "hrrr_conus_3km_hubs_lut_v1.npz"
    grid_lut_name = f"hrrr_conus_3km_grid{RASTER_N}_lut_v1.npz"
    lut_exists = (cache_dir / lut_name).exists() and (cache_dir / grid_lut_name).exists()

    def _fetch_idx(fh: int):
        grib_url = f"{base_url}/hrrr.t{hh}z.wrfsfcf{fh:02d}.grib2"
        txt = http_get_text_bounded(sess, f"{grib_url}.idx", timeout=12, retries=2)
        if txt is None:
            return fh, grib_url, {}
        return fh, grib_url, select_hrrr_records(parse_idx(txt))

    idx_list = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_fetch_idx, fhs):
            if res[2]:
                idx_list.append(res)

    jobs = []
    fh_apcp_span: Dict[int, int] = {}
    for fh, grib_url, sel in idx_list:
        if "apcp" in sel:
            fh_apcp_span[fh] = max(1, int(sel["apcp"].get("_span", 1)))
        for fld, rec in sel.items():
            jobs.append((fh, fld, grib_url, (rec["offset"], rec["end"])))

    blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18): (fh, fld) for fh, fld, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                blobs[key] = fut.result()
            except Exception:
                continue

    if not blobs:
        raise RuntimeError("No HRRR 3km GRIB2 messages downloaded")

    sorted_items = sorted(blobs.items())
    first_key, first_blob = sorted_items[0]
    vals0, lats0, lons0 = decode_grib_message(first_blob, need_coords=(not lut_exists))
    try:
        hub_idxs = build_or_load_hub_lut(cache_dir, lut_name, lats0, lons0, len(vals0))
        grid_idxs = build_or_load_grid_lut(cache_dir, grid_lut_name, lats0, lons0, len(vals0), grid_n=RASTER_N)
    except Exception:
        vals0, lats0, lons0 = decode_grib_message(first_blob, need_coords=True)
        hub_idxs = build_or_load_hub_lut(cache_dir, lut_name, lats0, lons0, len(vals0))
        grid_idxs = build_or_load_grid_lut(cache_dir, grid_lut_name, lats0, lons0, len(vals0), grid_n=RASTER_N)

    decoded_map: Dict[Tuple[int, str], Tuple[np.ndarray, Optional[np.ndarray]]] = {
        first_key: (vals0[hub_idxs].copy(), vals0[grid_idxs].copy())
    }
    if len(sorted_items) > 1:
        decoded_map.update(parallel_decode_grib_blobs(sorted_items[1:], hub_idxs, grid_idxs, max_workers=8))
    decoded_count = len(decoded_map)

    # fh -> fld -> array[49] and raster_vals[fh][fld] -> array[128*128]
    grid_vals: Dict[int, Dict[str, np.ndarray]] = {}
    raster_vals: Dict[int, Dict[str, np.ndarray]] = {}
    for (fh, fld), (hv, gv) in decoded_map.items():
        grid_vals.setdefault(fh, {})[fld] = hv
        if gv is not None:
            raster_vals.setdefault(fh, {})[fld] = gv

    if not grid_vals:
        raise RuntimeError("No HRRR 3km GRIB2 messages decoded")

    cities_out: Dict[str, Dict[str, Any]] = {}
    hourly_out: Dict[str, List[Dict[str, Any]]] = {}
    ar_peak_stp = 0.0
    ar_peak_scp = 0.0
    ar_peak_mlcape = 0
    ar_peak_mucape = 0
    ar_peak_srh01 = 0
    ar_peak_srh03 = 0
    ar_peak_shear06 = 0
    ar_peak_shear03 = 0
    ar_peak_sherbs3 = 0.0
    ar_peak_mosh = 0.0
    ar_peak_cape03 = 0
    ar_peak_uh25 = 0.0
    ar_peak_smoke = 0.0
    ar_top_stp_city: Optional[str] = None
    ar_top_smoke_city: Optional[str] = None
    ar_winter_cities: List[str] = []
    ar_max_snow_depth_in = 0.0
    ar_top_snow_city: Optional[str] = None
    ar_min_soil_moist_pct = 100.0
    ar_driest_soil_city: Optional[str] = None

    # SPC Day 1 convective window anchored to wall-clock `now_utc` (never old `cyc_dt` across 06Z rollover):
    # - Excludes already-elapsed past forecast hours (`valid_utc < now_utc - 45m`).
    # - Between 06Z and 12Z (Midnight–6 AM CST), keeps active pre-12Z overnight storms AND extends
    #   through `(d1_date_utc + 1d) 12:00Z`, while strictly excluding Day 2 (`> d1_end_utc`)!
    now_utc = dt.datetime.now(dt.timezone.utc)
    d1_date_utc = (now_utc - dt.timedelta(hours=6)).date()
    d1_end_utc = dt.datetime.combine(
        d1_date_utc + dt.timedelta(days=1),
        dt.time(12, 0),
        tzinfo=dt.timezone.utc,
    )
    all_fhs_sorted = sorted(grid_vals.keys())
    max_valid_utc = cyc_dt + dt.timedelta(hours=all_fhs_sorted[-1])
    min_active_utc = min(now_utc - dt.timedelta(minutes=45), max_valid_utc - dt.timedelta(minutes=1))

    for hi, (hub_id, hub_name, _lat, _lon, in_ar) in enumerate(AR_HUBS):
        best_stp = 0.0
        best_scp = 0.0
        best_mlcape = 0.0
        best_mlcin_at_peak = 0.0
        best_mucape = 0.0
        best_srh01_at_stp = 0.0
        best_srh03_at_stp = 0.0
        best_srh01_coinc = 0.0
        best_srh03_coinc = 0.0
        best_shear06_kt = 0.0
        best_shear03_kt = 0.0
        best_shear01_kt = 0.0
        best_sherbs3 = 0.0
        best_mosh = 0.0
        best_cape03 = 0.0
        best_muli = 99.0
        best_uh25 = 0.0
        best_gust_mph = 0.0
        best_refc = 0.0
        best_refc_coinc = 0.0
        peak_smoke_ugm3 = 0.0
        has_snow = False
        has_sleet = False
        has_frzr = False
        has_rain = False
        min_vis_mi: Optional[float] = None
        min_fzfg_vis_mi: Optional[float] = None
        init_snod_in = 0.0
        init_soil_pct: Optional[float] = None
        first_fh = sorted(grid_vals.keys())[0]
        if "snod" in grid_vals[first_fh]:
            sv = float(grid_vals[first_fh]["snod"][hi])
            if math.isfinite(sv) and sv >= 0.0:
                init_snod_in = sv * 39.3701
        if "mstav" in grid_vals[first_fh]:
            mv = float(grid_vals[first_fh]["mstav"][hi])
            # Reject water-masked cells (0.0% or >= 99.5%) so river hubs like West Memphis never false-trigger drought!
            if math.isfinite(mv) and 1.5 <= mv <= 99.0:
                init_soil_pct = mv

        for fh in sorted(grid_vals.keys()):
            fm = grid_vals[fh]
            valid_utc = cyc_dt + dt.timedelta(hours=fh)
            in_spc_day1 = (valid_utc >= min_active_utc) and (valid_utc <= d1_end_utc)

            def _g(k: str) -> float:
                arr = fm.get(k)
                if arr is None:
                    return 0.0
                v = float(arr[hi])
                return v if math.isfinite(v) else 0.0

            # Smoke & winter precip flags scan all available forecast hours
            smoke_raw = max(0.0, _g("smoke"))
            smoke_ug = smoke_raw * 1e9 if smoke_raw < 1e-2 else smoke_raw
            if smoke_ug > peak_smoke_ugm3:
                peak_smoke_ugm3 = smoke_ug
            if _g("csnow") >= 0.5:
                has_snow = True
            if _g("cicep") >= 0.5:
                has_sleet = True
            if _g("cfrzr") >= 0.5:
                has_frzr = True
            if _g("crain") >= 0.5:
                has_rain = True

            # Track surface visibility & strictly coincident sub-freezing non-precipitating visibility
            if valid_utc >= min_active_utc and "vis" in fm:
                v_raw = float(fm["vis"][hi])
                if math.isfinite(v_raw) and v_raw >= 0.0:
                    v_mi = min(max(v_raw / 1609.344, 0.0), 15.0)
                    min_vis_mi = v_mi if min_vis_mi is None else min(min_vis_mi, v_mi)
                    t2_k_v = float(fm["tmp2m"][hi]) if "tmp2m" in fm else float("nan")
                    apcp_span_v = max(1, int(fh_apcp_span.get(fh, 1)))
                    qpf_1h_v = (
                        max(0.0, float(fm["apcp"][hi])) / (25.4 * apcp_span_v)
                        if "apcp" in fm and math.isfinite(float(fm["apcp"][hi]))
                        else 0.0
                    )
                    any_ptype_v = (
                        _g("cfrzr") >= 0.5
                        or _g("cicep") >= 0.5
                        or _g("csnow") >= 0.5
                        or _g("crain") >= 0.5
                    )
                    if math.isfinite(t2_k_v):
                        t2_f_v = (t2_k_v - 273.15) * 9.0 / 5.0 + 32.0
                        if t2_f_v <= 33.5 and qpf_1h_v < 0.025 and not any_ptype_v:
                            min_fzfg_vis_mi = (
                                v_mi if min_fzfg_vis_mi is None else min(min_fzfg_vis_mi, v_mi)
                            )

            if not in_spc_day1:
                continue

            mlcape = max(0.0, _g("mlcape"))
            mlcin = _g("mlcin")
            mucape = max(0.0, _g("mucape"))
            srh01 = max(0.0, _g("srh01"))
            srh03 = max(0.0, _g("srh03"))
            ush06 = _g("ush06")
            vsh06 = _g("vsh06")
            shear06_ms = math.hypot(ush06, vsh06)
            shear06_kt = shear06_ms * 1.94384
            shear01_ms = math.hypot(_g("ush01"), _g("vsh01")) if ("ush01" in fm and "vsh01" in fm) else 0.0
            shear01_kt = shear01_ms * 1.94384
            # Exact 3 km HRRR 0–3 km bulk vector shear (700 mb minus 10m wind) & exact SHERBS3 (Sherburn & Parker 2014)
            if "u700" in fm and "v700" in fm and "u10" in fm and "v10" in fm:
                shear03_ms = math.hypot(_g("u700") - _g("u10"), _g("v700") - _g("v10"))
            else:
                shear03_ms = 0.0
            shear03_kt = shear03_ms * 1.94384
            uh25 = max(0.0, _g("uh25"))
            gust_mph = max(0.0, _g("gust") * 2.23694)
            refc = _g("refc")

            t2_k = _g("tmp2m")
            d2_k = _g("dpt2m")
            t700_k = _g("t700")
            t500_k = _g("t500")
            cape03 = max(0.0, _g("cape03"))
            m_arr = fm.get("muli")
            if m_arr is not None:
                m_v = float(m_arr[hi])
                muli = m_v if math.isfinite(m_v) else None
            else:
                muli = None
            # Exact Sherburn & Parker (2014 WAF) SHERBS3 with denominator 26.0 m/s (NOT 27.0!)
            # and mandatory MULI <= +6.0 K gate (eliminates dry cold-frontal false alarms!), plus
            # Modified SHERB (MOSH) incorporating Mid-South VORTEX-SE / PERiLS 0–3 km CAPE & 0–1 km shear!
            sherbs3 = 0.0
            mosh = 0.0
            muli_ok = (muli is None) or (muli <= 6.0)
            if muli_ok and shear03_ms > 1.0 and t2_k > 150.0 and t700_k > 150.0 and t500_k > 150.0:
                lllr = max(0.0, (t2_k - t700_k) / 2.95)
                lr75 = max(0.0, (t700_k - t500_k) / 2.65)
                sherbs3 = max(0.0, (shear03_ms / 26.0) * (lllr / 5.2) * (lr75 / 5.6))
                # MOSH (Sherburn et al. 2016): low-level buoyancy + 0-1 km shear boost for Mid-South HSLC QLCS!
                c3_term = max(0.45, min(1.85, (cape03 + 25.0) / 100.0)) if "cape03" in fm else 1.0
                s1_term = max(0.60, min(1.60, shear01_ms / 12.0)) if shear01_ms > 0.5 else 1.0
                mosh = sherbs3 * (0.65 + 0.35 * c3_term) * (0.75 + 0.25 * s1_term)
            lcl_m = max(0.0, 125.0 * (t2_k - d2_k)) if (t2_k > 150.0 and d2_k > 150.0) else None
            stp = compute_stp(mlcape, mlcin, srh01, shear06_ms, lcl_m=lcl_m)
            scp = compute_scp(mucape, srh03, shear06_ms)
            # Remove harsh 150/250 J/kg HSLC cliff: allow genuine Mid-South HSLC environments (CAPE >= 50 or
            # 3CAPE >= 30 or unstable MULI <= +1.0 K) to retain coincident SRH & SHERBS3/MOSH!
            is_buoyant = (stp > 0.0) or (mlcape >= 50.0) or (mucape >= 100.0) or (cape03 >= 30.0) or (muli is not None and muli <= 1.0)

            if stp > best_stp:
                best_stp = stp
                best_mlcin_at_peak = mlcin
                best_srh01_at_stp = srh01
                best_srh03_at_stp = srh03
            if scp > best_scp:
                best_scp = scp
            if mlcape > best_mlcape:
                best_mlcape = mlcape
                if best_stp == 0.0:
                    best_mlcin_at_peak = mlcin
            if mucape > best_mucape:
                best_mucape = mucape
            if cape03 > best_cape03:
                best_cape03 = cape03
            if muli is not None and muli < best_muli:
                best_muli = muli
            # Strictly COINCIDENT SRH, SHERBS3, MOSH & convective reflectivity:
            # Never pair cold-side stable morning SRH (CAPE=0, MULI>+6) with a different hour's instability!
            if is_buoyant:
                if srh01 > best_srh01_coinc:
                    best_srh01_coinc = srh01
                if srh03 > best_srh03_coinc:
                    best_srh03_coinc = srh03
                if sherbs3 > best_sherbs3:
                    best_sherbs3 = sherbs3
                if mosh > best_mosh:
                    best_mosh = mosh
                if refc > best_refc_coinc:
                    best_refc_coinc = refc
            if shear06_kt > best_shear06_kt:
                best_shear06_kt = shear06_kt
            if shear03_kt > best_shear03_kt:
                best_shear03_kt = shear03_kt
            if shear01_kt > best_shear01_kt:
                best_shear01_kt = shear01_kt
            if uh25 > best_uh25:
                best_uh25 = uh25
            if gust_mph > best_gust_mph:
                best_gust_mph = gust_mph
            if refc > best_refc:
                best_refc = refc

        best_srh01 = best_srh01_at_stp if best_stp > 0.0 else best_srh01_coinc
        best_srh03 = best_srh03_at_stp if best_stp > 0.0 else best_srh03_coinc
        eff_refc = best_refc_coinc if (best_stp > 0.0 or best_mlcape >= 100.0) else best_refc

        winter_ptype = (
            "Freezing Rain" if has_frzr else
            "Sleet" if has_sleet else
            "Snow" if has_snow else
            "Rain" if has_rain else "None"
        )
        cities_out[hub_id] = {
            "mlcape_jkg": int(round(best_mlcape)),
            "mlcin_jkg": int(round(best_mlcin_at_peak)),
            "mucape_jkg": int(round(best_mucape)),
            "srh_0_1km": int(round(best_srh01)),
            "srh_0_3km": int(round(best_srh03)),
            "shear_0_6km_kt": int(round(best_shear06_kt)),
            "shear_0_3km_kt": int(round(best_shear03_kt)),
            "shear_0_1km_kt": int(round(best_shear01_kt)),
            "sherbs3": round(best_sherbs3, 2),
            "mosh": round(best_mosh, 2),
            "cape_0_3km_jkg": int(round(best_cape03)),
            "muli_k": round(best_muli, 1) if best_muli < 90.0 else None,
            "stp": round(best_stp, 2),
            "scp": round(best_scp, 2),
            "uh25_max": round(best_uh25, 1),
            "gust_mph": int(round(best_gust_mph)),
            "refc_dbz": round(eff_refc, 1),
            "smoke_ugm3": round(peak_smoke_ugm3, 1),
            "winter_ptype": winter_ptype,
            "snow_depth_in": round(init_snod_in, 2),
            "soil_moisture_pct": round(init_soil_pct, 1) if init_soil_pct is not None else None,
            "min_vis_mi": round(min_vis_mi, 2) if min_vis_mi is not None else None,
            "min_fzfg_vis_mi": round(min_fzfg_vis_mi, 2) if min_fzfg_vis_mi is not None else None,
        }

        # Build 3 km hourly surface timeline (TMP/DPT/WIND/WDIR/CLOUD/QPF/PRES) interpolated onto 1h CT grid
        fh_pts: Dict[int, Dict[str, Any]] = {}
        for fh in sorted(grid_vals.keys()):
            fm = grid_vals[fh]
            if "tmp2m" not in fm:
                continue
            t_k = float(fm["tmp2m"][hi])
            if not math.isfinite(t_k):
                continue
            d_k = float(fm["dpt2m"][hi]) if "dpt2m" in fm and math.isfinite(float(fm["dpt2m"][hi])) else t_k - 5.0
            u10 = float(fm["u10"][hi]) if "u10" in fm and math.isfinite(float(fm["u10"][hi])) else 0.0
            v10 = float(fm["v10"][hi]) if "v10" in fm and math.isfinite(float(fm["v10"][hi])) else 0.0
            w_mph = math.hypot(u10, v10) * 2.23694
            w_dir = (math.degrees(math.atan2(-u10, -v10)) + 360.0) % 360.0
            cld = float(fm["tcdc"][hi]) if "tcdc" in fm and math.isfinite(float(fm["tcdc"][hi])) else 0.0
            apcp_span = max(1, int(fh_apcp_span.get(fh, 1)))
            qpf = (max(0.0, float(fm["apcp"][hi])) / (25.4 * apcp_span)) if "apcp" in fm and math.isfinite(float(fm["apcp"][hi])) else 0.0
            pres = float(fm["pres"][hi]) / 100.0 if "pres" in fm and math.isfinite(float(fm["pres"][hi])) else 1013.2
            vis_mi_step: Optional[float] = None
            if "vis" in fm:
                vv = float(fm["vis"][hi])
                if math.isfinite(vv) and vv >= 0.0:
                    vis_mi_step = min(max(vv / 1609.344, 0.0), 15.0)
            step_ptype = (
                "Freezing Rain" if ("cfrzr" in fm and float(fm["cfrzr"][hi]) >= 0.5) else
                "Sleet" if ("cicep" in fm and float(fm["cicep"][hi]) >= 0.5) else
                "Snow" if ("csnow" in fm and float(fm["csnow"][hi]) >= 0.5) else
                "Rain" if ("crain" in fm and float(fm["crain"][hi]) >= 0.5) else "None"
            )
            fh_pts[fh] = {
                "temp_f": (t_k - 273.15) * 9.0 / 5.0 + 32.0,
                "dew_f": (d_k - 273.15) * 9.0 / 5.0 + 32.0,
                "u10": u10,
                "v10": v10,
                "wind_mph": w_mph,
                "wind_dir_deg": w_dir,
                "cloud_pct": max(0.0, min(100.0, cld)),
                "qpf_in": qpf,
                "pres_hpa": pres,
                "vis_mi": vis_mi_step,
                "winter_ptype": step_ptype,
            }
        avail = sorted(fh_pts.keys())
        if avail:
            h_list: List[Dict[str, Any]] = []
            for h_step in range(avail[0], avail[-1] + 1):
                if h_step in fh_pts:
                    p0 = p1 = fh_pts[h_step]
                    frac = 0.0
                else:
                    lo_fh = max(k for k in avail if k <= h_step)
                    hi_fh = min(k for k in avail if k >= h_step)
                    p0, p1 = fh_pts[lo_fh], fh_pts[hi_fh]
                    frac = (h_step - lo_fh) / max(1, hi_fh - lo_fh)
                u_i = p0["u10"] + (p1["u10"] - p0["u10"]) * frac
                v_i = p0["v10"] + (p1["v10"] - p0["v10"]) * frac
                vis0, vis1 = p0.get("vis_mi"), p1.get("vis_mi")
                if vis0 is not None and vis1 is not None:
                    vis_i = vis0 + (vis1 - vis0) * frac
                else:
                    vis_i = vis0 if vis0 is not None else vis1
                valid_ct = (cyc_dt + dt.timedelta(hours=h_step)).astimezone(CT)
                h_list.append(
                    {
                        "time_ct": valid_ct.strftime("%Y-%m-%dT%H:00"),
                        "temp_f": finite_or_none(p0["temp_f"] + (p1["temp_f"] - p0["temp_f"]) * frac, 1),
                        "dew_f": finite_or_none(p0["dew_f"] + (p1["dew_f"] - p0["dew_f"]) * frac, 1),
                        "wind_mph": finite_or_none(math.hypot(u_i, v_i) * 2.23694, 1),
                        "wind_dir_deg": int(round((math.degrees(math.atan2(-u_i, -v_i)) + 360.0) % 360.0)),
                        "cloud_pct": finite_or_none(p0["cloud_pct"] + (p1["cloud_pct"] - p0["cloud_pct"]) * frac, 0),
                        "qpf_in": finite_or_none(p0["qpf_in"] + (p1["qpf_in"] - p0["qpf_in"]) * frac, 3),
                        "pres_hpa": finite_or_none(p0["pres_hpa"] + (p1["pres_hpa"] - p0["pres_hpa"]) * frac, 1),
                        "vis_mi": finite_or_none(vis_i, 2) if vis_i is not None else None,
                        "winter_ptype": p0["winter_ptype"] if frac < 0.5 else p1["winter_ptype"],
                    }
                )
            hourly_out[hub_id] = h_list

        if in_ar:
            if best_stp > ar_peak_stp:
                ar_peak_stp = best_stp
                ar_top_stp_city = hub_name
            ar_peak_scp = max(ar_peak_scp, best_scp)
            ar_peak_mlcape = max(ar_peak_mlcape, int(round(best_mlcape)))
            ar_peak_mucape = max(ar_peak_mucape, int(round(best_mucape)))
            ar_peak_srh01 = max(ar_peak_srh01, int(round(best_srh01)))
            ar_peak_srh03 = max(ar_peak_srh03, int(round(best_srh03)))
            ar_peak_shear06 = max(ar_peak_shear06, int(round(best_shear06_kt)))
            ar_peak_shear03 = max(ar_peak_shear03, int(round(best_shear03_kt)))
            ar_peak_sherbs3 = max(ar_peak_sherbs3, best_sherbs3)
            ar_peak_mosh = max(ar_peak_mosh, best_mosh)
            ar_peak_cape03 = max(ar_peak_cape03, int(round(best_cape03)))
            ar_peak_uh25 = max(ar_peak_uh25, best_uh25)
            if peak_smoke_ugm3 > ar_peak_smoke:
                ar_peak_smoke = peak_smoke_ugm3
                ar_top_smoke_city = hub_name
            if winter_ptype in ("Freezing Rain", "Sleet", "Snow"):
                ar_winter_cities.append(f"{hub_name} ({winter_ptype})")
            if init_snod_in > ar_max_snow_depth_in:
                ar_max_snow_depth_in = init_snod_in
                ar_top_snow_city = hub_name
            if init_soil_pct is not None and init_soil_pct < ar_min_soil_moist_pct:
                ar_min_soil_moist_pct = init_soil_pct
                ar_driest_soil_city = hub_name

    # Build & atomically write native 3 km 128x128 Arkansas statewide HRRR raster bundle
    if raster_vals:
        g_sz = RASTER_N * RASTER_N
        r_fhs = sorted(raster_vals.keys())
        r_mlcape = np.zeros(g_sz, dtype=np.float32)
        r_mlcin = np.zeros(g_sz, dtype=np.float32)
        r_mucape = np.zeros(g_sz, dtype=np.float32)
        r_srh01 = np.zeros(g_sz, dtype=np.float32)
        r_srh03 = np.zeros(g_sz, dtype=np.float32)
        r_shear06 = np.zeros(g_sz, dtype=np.float32)
        r_shear03 = np.zeros(g_sz, dtype=np.float32)
        r_shear01 = np.zeros(g_sz, dtype=np.float32)
        r_sherbs3 = np.zeros(g_sz, dtype=np.float32)
        r_stp = np.zeros(g_sz, dtype=np.float32)
        r_scp = np.zeros(g_sz, dtype=np.float32)
        r_uh25 = np.zeros(g_sz, dtype=np.float32)
        r_gust = np.zeros(g_sz, dtype=np.float32)
        r_refc = np.zeros(g_sz, dtype=np.float32)
        r_smoke = np.zeros(g_sz, dtype=np.float32)
        r_ptype = np.zeros(g_sz, dtype=np.float32)
        r_snod = np.zeros(g_sz, dtype=np.float32)
        r_soil = np.full(g_sz, np.nan, dtype=np.float32)

        first_rf = raster_vals[r_fhs[0]]
        if "snod" in first_rf:
            s_arr = first_rf["snod"]
            r_snod = np.where(np.isfinite(s_arr) & (s_arr >= 0.0), s_arr * 39.3701, 0.0).astype(np.float32)
        if "mstav" in first_rf:
            m_arr = first_rf["mstav"]
            r_soil = np.where(np.isfinite(m_arr) & (m_arr >= 1.5) & (m_arr <= 99.0), m_arr, np.nan).astype(np.float32)

        r_layers: Dict[str, np.ndarray] = {}
        r_hourly_times: List[str] = []

        r_srh01_at_stp = np.zeros(g_sz, dtype=np.float32)
        r_srh03_at_stp = np.zeros(g_sz, dtype=np.float32)
        r_srh01_coinc = np.zeros(g_sz, dtype=np.float32)
        r_srh03_coinc = np.zeros(g_sz, dtype=np.float32)
        r_refc_coinc = np.zeros(g_sz, dtype=np.float32)
        r_mosh = np.zeros(g_sz, dtype=np.float32)
        r_cape03 = np.zeros(g_sz, dtype=np.float32)
        r_muli = np.full(g_sz, np.inf, dtype=np.float32)
        r_min_vis = np.full(g_sz, np.inf, dtype=np.float32)
        r_min_fzfg_vis = np.full(g_sz, np.inf, dtype=np.float32)

        for fh in r_fhs:
            fm = raster_vals[fh]
            valid_utc = cyc_dt + dt.timedelta(hours=fh)
            in_spc_day1_r = (valid_utc >= min_active_utc) and (valid_utc <= d1_end_utc)

            def _ra(k: str) -> np.ndarray:
                a = fm.get(k)
                if a is None:
                    return np.zeros(g_sz, dtype=np.float32)
                return np.where(np.isfinite(a), a, 0.0).astype(np.float32)

            smk_raw = np.maximum(0.0, _ra("smoke"))
            smk = np.where(smk_raw < 1e-2, smk_raw * 1e9, smk_raw)
            if valid_utc >= min_active_utc:
                r_smoke = np.maximum(r_smoke, smk)

            step_pt = np.where(
                _ra("cfrzr") >= 0.5, 4.0,
                np.where(_ra("cicep") >= 0.5, 3.0,
                np.where(_ra("csnow") >= 0.5, 2.0,
                np.where(_ra("crain") >= 0.5, 1.0, 0.0))),
            ).astype(np.float32)
            if valid_utc >= min_active_utc:
                r_ptype = np.maximum(r_ptype, step_pt)

            vis_mi_r: Optional[np.ndarray] = None
            if "vis" in fm:
                v_arr = fm["vis"]
                fin_v = np.isfinite(v_arr) & (v_arr >= 0.0)
                vis_mi_r = np.where(fin_v, np.clip(v_arr / 1609.344, 0.0, 15.0), np.nan).astype(np.float32)
                if valid_utc >= min_active_utc:
                    r_min_vis = np.where(fin_v, np.minimum(r_min_vis, vis_mi_r), r_min_vis)
                    if "tmp2m" in fm:
                        tk_v = fm["tmp2m"]
                        fin_tk_v = np.isfinite(tk_v)
                        tf_v = np.where(fin_tk_v, (tk_v - 273.15) * 9.0 / 5.0 + 32.0, 99.0)
                        apcp_span_v = max(1, int(fh_apcp_span.get(fh, 1)))
                        qpf_v = (
                            np.maximum(0.0, _ra("apcp")) / (25.4 * apcp_span_v)
                            if "apcp" in fm
                            else np.zeros(g_sz, dtype=np.float32)
                        )
                        fz_ok_r = fin_v & fin_tk_v & (tf_v <= 33.5) & (qpf_v < 0.025) & (step_pt < 0.5)
                        r_min_fzfg_vis = np.where(fz_ok_r, np.minimum(r_min_fzfg_vis, vis_mi_r), r_min_fzfg_vis)

            if in_spc_day1_r:
                mlc = np.maximum(0.0, _ra("mlcape"))
                mlci = _ra("mlcin")
                muc = np.maximum(0.0, _ra("mucape"))
                s1 = np.maximum(0.0, _ra("srh01"))
                s3 = np.maximum(0.0, _ra("srh03"))
                sh_ms = np.hypot(_ra("ush06"), _ra("vsh06"))
                sh_kt = sh_ms * 1.94384
                sh01_kt = (np.hypot(_ra("ush01"), _ra("vsh01")) * 1.94384) if ("ush01" in fm and "vsh01" in fm) else np.zeros(g_sz, dtype=np.float32)
                if "u700" in fm and "v700" in fm and "u10" in fm and "v10" in fm:
                    sh03_ms = np.hypot(_ra("u700") - _ra("u10"), _ra("v700") - _ra("v10"))
                else:
                    sh03_ms = np.zeros(g_sz, dtype=np.float32)
                sh03_kt = sh03_ms * 1.94384
                if "tmp2m" in fm and "t700" in fm and "t500" in fm:
                    t2_r, t7_r, t5_r = _ra("tmp2m"), _ra("t700"), _ra("t500")
                    lllr_r = np.maximum(0.0, (t2_r - t7_r) / 2.95)
                    lr75_r = np.maximum(0.0, (t7_r - t5_r) / 2.65)
                    raw_m = fm.get("muli")
                    fin_m = np.isfinite(raw_m) if raw_m is not None else np.zeros(g_sz, dtype=bool)
                    muli_ok_r = (~fin_m) | (np.where(fin_m, raw_m, 99.0) <= 6.0)
                    shb3_r = np.where(muli_ok_r & (sh03_ms > 1.0) & (t2_r > 150.0) & (t7_r > 150.0) & (t5_r > 150.0), np.maximum(0.0, (sh03_ms / 26.0) * (lllr_r / 5.2) * (lr75_r / 5.6)), 0.0).astype(np.float32)
                else:
                    raw_m = fm.get("muli")
                    fin_m = np.isfinite(raw_m) if raw_m is not None else np.zeros(g_sz, dtype=bool)
                    shb3_r = np.zeros(g_sz, dtype=np.float32)
                c3_r = np.maximum(0.0, _ra("cape03")) if "cape03" in fm else np.zeros(g_sz, dtype=np.float32)
                sh01_ms_r = (np.hypot(_ra("ush01"), _ra("vsh01"))) if ("ush01" in fm and "vsh01" in fm) else np.zeros(g_sz, dtype=np.float32)
                c3_t_r = np.clip((c3_r + 25.0) / 100.0, 0.45, 1.85) if "cape03" in fm else np.ones(g_sz, dtype=np.float32)
                s1_t_r = np.where(sh01_ms_r > 0.5, np.clip(sh01_ms_r / 12.0, 0.60, 1.60), 1.0).astype(np.float32)
                mosh_r = (shb3_r * (0.65 + 0.35 * c3_t_r) * (0.75 + 0.25 * s1_t_r)).astype(np.float32)
                if raw_m is not None and np.any(fin_m):
                    r_muli = np.where(fin_m, np.minimum(r_muli, raw_m.astype(np.float32)), r_muli)
                uh = np.maximum(0.0, _ra("uh25"))
                gu = np.maximum(0.0, _ra("gust") * 2.23694)
                rf = _ra("refc")

                cin_t = np.where(mlci <= -200.0, 0.0, np.where(mlci >= -50.0, 1.0, (200.0 + mlci) / 150.0))
                if "tmp2m" in fm and "dpt2m" in fm:
                    lcl_a = np.maximum(0.0, 125.0 * (_ra("tmp2m") - _ra("dpt2m")))
                    lcl_t = np.where(lcl_a <= 1000.0, 1.0, np.where(lcl_a >= 2000.0, 0.0, (2000.0 - lcl_a) / 1000.0))
                else:
                    lcl_t = 1.0
                stp_a = np.where(
                    (mlc >= 100.0) & (s1 > 0.0) & (sh_ms >= 12.5),
                    np.maximum(0.0, (mlc / 1500.0) * (s1 / 150.0) * (np.minimum(sh_ms, 30.0) / 20.0) * cin_t * lcl_t),
                    0.0,
                ).astype(np.float32)
                scp_a = np.where(
                    (muc >= 150.0) & (s3 > 0.0) & (sh_ms >= 10.0),
                    np.maximum(0.0, (muc / 1000.0) * (s3 / 50.0) * (np.minimum(sh_ms, 20.0) / 20.0)),
                    0.0,
                ).astype(np.float32)
                muli_unstab_r = fin_m & (np.where(fin_m, raw_m, 99.0) <= 1.0)
                buoyant_r = (stp_a > 0.0) | (mlc >= 50.0) | (muc >= 100.0) | (c3_r >= 30.0) | muli_unstab_r

                better_stp = stp_a > r_stp
                r_mlcin = np.where(better_stp, mlci, np.where((r_stp == 0.0) & (mlc > r_mlcape), mlci, r_mlcin))
                r_srh01_at_stp = np.where(better_stp, s1, r_srh01_at_stp)
                r_srh03_at_stp = np.where(better_stp, s3, r_srh03_at_stp)
                r_stp = np.maximum(r_stp, stp_a)
                r_scp = np.maximum(r_scp, scp_a)
                r_mlcape = np.maximum(r_mlcape, mlc)
                r_mucape = np.maximum(r_mucape, muc)
                r_srh01_coinc = np.where(buoyant_r, np.maximum(r_srh01_coinc, s1), r_srh01_coinc)
                r_srh03_coinc = np.where(buoyant_r, np.maximum(r_srh03_coinc, s3), r_srh03_coinc)
                r_sherbs3 = np.where(buoyant_r, np.maximum(r_sherbs3, shb3_r), r_sherbs3)
                r_mosh = np.where(buoyant_r, np.maximum(r_mosh, mosh_r), r_mosh)
                r_cape03 = np.maximum(r_cape03, c3_r)
                r_refc_coinc = np.where(buoyant_r, np.maximum(r_refc_coinc, rf), r_refc_coinc)
                r_shear06 = np.maximum(r_shear06, sh_kt)
                r_shear03 = np.maximum(r_shear03, sh03_kt)
                r_shear01 = np.maximum(r_shear01, sh01_kt)
                r_uh25 = np.maximum(r_uh25, uh)
                r_gust = np.maximum(r_gust, gu)
                r_refc = np.maximum(r_refc, rf)

            if "tmp2m" in fm:
                t_ct = (cyc_dt + dt.timedelta(hours=fh)).astimezone(CT).strftime("%Y-%m-%dT%H:00")
                r_hourly_times.append(t_ct)
                tk = fm["tmp2m"]
                r_layers[f"h:{t_ct}:temp_f"] = np.where(np.isfinite(tk), (tk - 273.15) * 9.0 / 5.0 + 32.0, np.nan).astype(np.float32)
                if "dpt2m" in fm:
                    dk = fm["dpt2m"]
                    r_layers[f"h:{t_ct}:dew_f"] = np.where(np.isfinite(dk), (dk - 273.15) * 9.0 / 5.0 + 32.0, np.nan).astype(np.float32)
                if "u10" in fm and "v10" in fm:
                    u10_r, v10_r = _ra("u10"), _ra("v10")
                    r_layers[f"h:{t_ct}:wind_mph"] = (np.hypot(u10_r, v10_r) * 2.23694).astype(np.float32)
                    r_layers[f"h:{t_ct}:wind_dir_deg"] = ((np.degrees(np.arctan2(-u10_r, -v10_r)) + 360.0) % 360.0).astype(np.float32)
                if "pres" in fm:
                    pr = fm["pres"]
                    r_layers[f"h:{t_ct}:pres_hpa"] = np.where(np.isfinite(pr) & (pr > 50000.0), pr / 100.0, 1013.2).astype(np.float32)
                if "tcdc" in fm:
                    r_layers[f"h:{t_ct}:cloud_pct"] = np.clip(_ra("tcdc"), 0.0, 100.0).astype(np.float32)
                if "apcp" in fm:
                    apcp_span_r = max(1, int(fh_apcp_span.get(fh, 1)))
                    r_layers[f"h:{t_ct}:qpf_in"] = (np.maximum(0.0, _ra("apcp")) / (25.4 * apcp_span_r)).astype(np.float32)
                if vis_mi_r is not None:
                    r_layers[f"h:{t_ct}:vis_mi"] = vis_mi_r
                r_layers[f"h:{t_ct}:ptype_code"] = step_pt

        r_srh01 = np.where(r_stp > 0.0, r_srh01_at_stp, r_srh01_coinc).astype(np.float32)
        r_srh03 = np.where(r_stp > 0.0, r_srh03_at_stp, r_srh03_coinc).astype(np.float32)
        r_refc = np.where((r_stp > 0.0) | (r_mlcape >= 100.0), r_refc_coinc, r_refc).astype(np.float32)
        r_layers.update(
            {
                "mlcape": r_mlcape,
                "mlcin": r_mlcin,
                "mucape": r_mucape,
                "srh01": r_srh01,
                "srh03": r_srh03,
                "shear06_kt": r_shear06,
                "shear03_kt": r_shear03,
                "shear01_kt": r_shear01,
                "sherbs3": r_sherbs3,
                "mosh": r_mosh,
                "cape03": r_cape03,
                "muli": np.where(np.isfinite(r_muli), r_muli, np.nan).astype(np.float32),
                "stp": r_stp,
                "scp": r_scp,
                "uh25": r_uh25,
                "gust_mph": r_gust,
                "refc_dbz": r_refc,
                "smoke_ugm3": r_smoke,
                "snod_in": r_snod,
                "soil_pct": r_soil,
                "ptype_code": r_ptype,
                "min_vis_mi": np.where(np.isfinite(r_min_vis), r_min_vis, np.nan).astype(np.float32),
                "min_fzfg_vis_mi": np.where(np.isfinite(r_min_fzfg_vis), r_min_fzfg_vis, np.nan).astype(np.float32),
            }
        )
        try:
            write_ar_raster_bundle(
                cache_dir / "rasters" / "hrrr_ar128.bin",
                {
                    "model": "noaa_hrrr_3km",
                    "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "hourly_times": r_hourly_times,
                },
                r_layers,
                grid_n=RASTER_N,
            )
        except Exception:
            pass

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ HRRR 3km"),
        "resolution_km": 3.0,
        "raster_grid_n": RASTER_N,
        "max_forecast_hour": max(grid_vals.keys()),
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "ar_peaks": {
            "stp": round(ar_peak_stp, 2),
            "top_stp_city": ar_top_stp_city if ar_peak_stp >= 0.3 else None,
            "scp": round(ar_peak_scp, 2),
            "mlcape_jkg": ar_peak_mlcape,
            "mucape_jkg": ar_peak_mucape,
            "srh_0_1km": ar_peak_srh01,
            "srh_0_3km": ar_peak_srh03,
            "shear_0_6km_kt": ar_peak_shear06,
            "shear_0_3km_kt": ar_peak_shear03,
            "sherbs3": round(ar_peak_sherbs3, 2),
            "mosh": round(ar_peak_mosh, 2),
            "cape_0_3km_jkg": ar_peak_cape03,
            "uh25_max": round(ar_peak_uh25, 1),
            "smoke_ugm3": round(ar_peak_smoke, 1),
            "top_smoke_city": ar_top_smoke_city if ar_peak_smoke >= 15.0 else None,
            "winter_cities": ar_winter_cities[:8],
            "max_snow_depth_in": round(ar_max_snow_depth_in, 2),
            "top_snow_city": ar_top_snow_city if ar_max_snow_depth_in >= 0.5 else None,
            "min_soil_moisture_pct": round(ar_min_soil_moist_pct, 1) if ar_min_soil_moist_pct < 100.0 else None,
            "driest_soil_city": ar_driest_soil_city if ar_min_soil_moist_pct <= 25.0 else None,
        },
        "cities": cities_out,
        "hourly": hourly_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
