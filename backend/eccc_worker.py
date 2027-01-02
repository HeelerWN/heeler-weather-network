#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota ECCC MSC Datamart Worker (`RDPS 10 km` + `GDPS 15 km` + Full 21-Member `GEPS`).
100% FOSS / Open-Data (`https://dd.weather.gc.ca/`, Open Government Licence – Canada).

Modes:
  - `--mode det`: Seamless Canadian deterministic synthesis across all 61 Arkansas + border hubs:
      * Hours `0..72h`: High-resolution 10 km North American `RDPS` (`RLatLon0.09`, 3-hourly `AirTemp_AGL-2m`,
        `DewPoint_AGL-2m`, `Precip-Accum_Sfc`, `Snow-Accum_Sfc`, `FreezingRain-Accum_Sfc`, `IcePellets-Accum_Sfc`,
        `WindSpeed_AGL-10m`, `WindGust_AGL-10m`, `TotalCloudCover_Sfc`).
      * Hours `78..240h` (Days 3–10): Global `GDPS` (`LatLon0.15`, 6-hourly `AirTemp_AGL-2m`, continuous
        `AirTemp-Max_AGL-2m` & `AirTemp-Min_AGL-2m`, `Precip-Accum_Sfc`, `WindGust_AGL-10m`).
  - `--mode ens`: Full 21/21-member operational Canadian `GEPS` (`0.5°`, `0..360h` / Days 0–15):
      * Decodes ECCC's compact all-member GRIB2 bundles (`CMC_geps-raw_*_allmbrs.grib2`) containing all 21 members
        per file for 6h continuous `TMAX_TGL_2m` & `TMIN_TGL_2m`, plus 24h `APCP_SFC_0`, `ASNOW_SFC_0`,
        `AFRAIN_SFC_0` (freezing rain!), and `AICEP_SFC_0` (sleet!).
  - Open-Meteo `gem_seamless` / `gem_global` remain 100% intact as automatic backup whenever direct cache is cold.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import eccodes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    SHM_TMP_DIR,
    _ECCODES_LOCK,
    build_or_load_hub_lut,
    decode_grib_message,
    finite_or_none,
    make_session,
)

ECCC_BASE = "https://dd.weather.gc.ca"
CT = ZoneInfo("America/Chicago")
MAX_GRIB_BYTES = 20 * 1024 * 1024


def dynamic_thermal_slr(temp_f: Optional[float]) -> float:
    if temp_f is None or not math.isfinite(temp_f):
        return 10.0
    if temp_f >= 33.0:
        return 5.5
    if temp_f >= 28.0:
        return 5.5 + (33.0 - temp_f) * 0.80
    if temp_f >= 18.0:
        return 9.5 + (28.0 - temp_f) * 0.50
    return min(17.0, 14.5 + (18.0 - temp_f) * 0.25)


def http_get_bytes_bounded(sess, url: str, timeout: int = 18, retries: int = 2) -> Optional[bytes]:
    for attempt in range(retries + 1):
        try:
            with sess.get(url, timeout=timeout, stream=True) as r:
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                chunks: List[bytes] = []
                tot = 0
                for ch in r.iter_content(chunk_size=131072):
                    if ch:
                        tot += len(ch)
                        if tot > MAX_GRIB_BYTES:
                            raise ValueError(f"ECCC GRIB2 exceeded safety cap ({tot} bytes)")
                        chunks.append(ch)
                return b"".join(chunks)
        except Exception:
            if attempt >= retries:
                return None
            time.sleep(0.35 * (attempt + 1))
    return None


def discover_eccc_det_cycles(
    sess,
) -> Tuple[Optional[Tuple[dt.datetime, str, str]], Optional[Tuple[dt.datetime, str, str]]]:
    """Discover newest completed RDPS 10km (00/06/12/18Z -> 072h) and GDPS 15km (00/12Z -> 240h)."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)

    rdps_found = None
    for s in range(6):
        c = anchor - dt.timedelta(hours=6 * s)
        ymd, hh = c.strftime("%Y%m%d"), c.strftime("%H")
        probe = f"{ECCC_BASE}/{ymd}/WXO-DD/model_rdps/10km/{hh}/072/{ymd}T{hh}Z_MSC_RDPS_AirTemp_AGL-2m_RLatLon0.09_PT072H.grib2"
        try:
            if sess.head(probe, timeout=8).status_code == 200:
                rdps_found = (c, ymd, hh)
                break
        except Exception:
            continue

    gdps_found = None
    for s in range(8):
        c = anchor - dt.timedelta(hours=6 * s)
        if c.hour not in (0, 12):
            continue
        ymd, hh = c.strftime("%Y%m%d"), c.strftime("%H")
        probe = f"{ECCC_BASE}/{ymd}/WXO-DD/model_gdps/15km/{hh}/240/{ymd}T{hh}Z_MSC_GDPS_AirTemp_AGL-2m_LatLon0.15_PT240H.grib2"
        try:
            if sess.head(probe, timeout=8).status_code == 200:
                gdps_found = (c, ymd, hh)
                break
        except Exception:
            continue

    if rdps_found is None and gdps_found is None:
        raise RuntimeError("No complete ECCC RDPS or GDPS cycle discovered on dd.weather.gc.ca")
    return rdps_found, gdps_found


def discover_eccc_geps_cycle(sess) -> Tuple[dt.datetime, str, str, int]:
    """Discover newest completed 00Z or 12Z 21-member GEPS cycle (out to 360h/384h)."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = (now_utc.hour // 12) * 12
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for max_h in (360, 336):
        for s in range(5):
            c = anchor - dt.timedelta(hours=12 * s)
            ymd, hh = c.strftime("%Y%m%d"), c.strftime("%H")
            probe = f"{ECCC_BASE}/{ymd}/WXO-DD/ensemble/geps/grib2/raw/{hh}/{max_h:03d}/CMC_geps-raw_TMAX_TGL_2m_latlon0p5x0p5_{ymd}{hh}_P{max_h:03d}_allmbrs.grib2"
            try:
                if sess.head(probe, timeout=8).status_code == 200:
                    return c, ymd, hh, max_h
            except Exception:
                continue
    raise RuntimeError("No complete ECCC 21-member GEPS cycle found on dd.weather.gc.ca")


def sample_single_grib_with_lut(raw: bytes, cache_dir: Path, lut_name: str) -> np.ndarray:
    lut_exists = (cache_dir / lut_name).exists()
    vals, lats, lons = decode_grib_message(raw, need_coords=not lut_exists)
    try:
        idxs = build_or_load_hub_lut(cache_dir, lut_name, lats, lons, len(vals))
    except Exception:
        vals, lats, lons = decode_grib_message(raw, need_coords=True)
        idxs = build_or_load_hub_lut(cache_dir, lut_name, lats, lons, len(vals))
    return vals[idxs]


def decode_geps_allmbrs_hubs(raw: bytes, cache_dir: Path, lut_name: str = "eccc_geps_0p5_hubs_lut_v1.npz") -> np.ndarray:
    """Decode all 21 members from a single GEPS `*_allmbrs.grib2` file -> fixed shape (21, 61) indexed by perturbationNumber."""
    lut_path = cache_dir / lut_name
    idxs: Optional[np.ndarray] = None
    expected_len = 0
    if lut_path.exists():
        try:
            with np.load(lut_path, allow_pickle=False) as z:
                idxs = z["idxs"].copy()
                expected_len = int(z["grid_len"])
        except Exception:
            idxs = None

    out = np.full((21, len(AR_HUBS)), np.nan, dtype=np.float64)
    decoded_cnt = 0
    safe_dir = SHM_TMP_DIR or str(cache_dir)
    os.makedirs(safe_dir, exist_ok=True)
    with _ECCODES_LOCK:
        with tempfile.NamedTemporaryFile(dir=safe_dir, suffix=".grib2", delete=True) as tmp:
            tmp.write(raw)
            tmp.flush()
            with open(tmp.name, "rb") as fp:
                seq_idx = 0
                while True:
                    gid = eccodes.codes_grib_new_from_file(fp)
                    if gid is None:
                        break
                    try:
                        missing_val = float(eccodes.codes_get(gid, "missingValue")) if eccodes.codes_is_defined(gid, "missingValue") else 9999.0
                        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
                        bad = (~np.isfinite(vals)) | (vals == missing_val) | (np.abs(vals) > 1e10)
                        if np.any(bad):
                            vals = np.where(bad, np.nan, vals)
                        if idxs is None or len(vals) != expected_len:
                            lats = np.asarray(eccodes.codes_get_array(gid, "latitudes"), dtype=np.float64)
                            lons = np.asarray(eccodes.codes_get_array(gid, "longitudes"), dtype=np.float64)
                            lons = np.where(lons > 180.0, lons - 360.0, lons)
                            idxs = build_or_load_hub_lut(cache_dir, lut_name, lats, lons, len(vals))
                            expected_len = len(vals)
                        pnum = int(eccodes.codes_get(gid, "perturbationNumber")) if eccodes.codes_is_defined(gid, "perturbationNumber") else seq_idx
                        slot = pnum if 0 <= pnum < 21 else min(20, seq_idx)
                        out[slot] = vals[idxs]
                        seq_idx += 1
                        decoded_cnt += 1
                    finally:
                        eccodes.codes_release(gid)
    if decoded_cnt == 0:
        raise RuntimeError("Empty GEPS allmbrs GRIB2 bundle")
    return out


def run_deterministic(sess, cache_dir: Path, t0: float) -> Dict[str, Any]:
    rdps_found, gdps_found = discover_eccc_det_cycles(sess)

    jobs: List[Tuple[str, str, int, dt.datetime, str, str]] = []
    # 1. RDPS 10km short-range 3-hourly 003..072 (when RDPS cycle is available)
    if rdps_found is not None:
        rdps_dt, r_ymd, r_hh = rdps_found
        rdps_steps = list(range(3, 73, 3))
        rdps_vars = [
            ("t2m", "AirTemp_AGL-2m"),
            ("d2m", "DewPoint_AGL-2m"),
            ("tp", "Precip-Accum_Sfc"),
            ("wspd", "WindSpeed_AGL-10m"),
            ("gust", "WindGust_AGL-10m"),
            ("cld", "TotalCloudCover_Sfc"),
        ]
        for h in rdps_steps:
            for vkey, vname in rdps_vars:
                if vkey == "cld" and (h % 6 != 0):
                    continue
                u = f"{ECCC_BASE}/{r_ymd}/WXO-DD/model_rdps/10km/{r_hh}/{h:03d}/{r_ymd}T{r_hh}Z_MSC_RDPS_{vname}_RLatLon0.09_PT{h:03d}H.grib2"
                jobs.append(("rdps", vkey, h, rdps_dt + dt.timedelta(hours=h), u, "eccc_rdps_10km_hubs_lut_v1.npz"))

    # 2. GDPS 15km medium-range 6-hourly (072..240 when RDPS is present, else 006..240 full failover!)
    if gdps_found is not None:
        gdps_dt, g_ymd, g_hh = gdps_found
        gdps_start_h = 72 if rdps_found is not None else 6
        gdps_steps = list(range(gdps_start_h, 241, 6))
        gdps_vars = [
            ("t2m", "AirTemp_AGL-2m"),
            ("tmax", "AirTemp-Max_AGL-2m"),
            ("tmin", "AirTemp-Min_AGL-2m"),
            ("d2m", "DewPoint_AGL-2m"),
            ("tp", "Precip-Accum_Sfc"),
            ("gust", "WindGust_AGL-10m"),
            ("cld", "TotalCloudCover_Sfc"),
        ]
        for h in gdps_steps:
            for vkey, vname in gdps_vars:
                if vkey in ("d2m", "cld") and (h % 12 != 0):
                    continue
                u = f"{ECCC_BASE}/{g_ymd}/WXO-DD/model_gdps/15km/{g_hh}/{h:03d}/{g_ymd}T{g_hh}Z_MSC_GDPS_{vname}_LatLon0.15_PT{h:03d}H.grib2"
                jobs.append(("gdps", vkey, h, gdps_dt + dt.timedelta(hours=h), u, "eccc_gdps_15km_hubs_lut_v1.npz"))

    # Prime LUTs once sequentially so parallel workers never race on initial coordinate extraction
    for model_tag, lut_name, sample_job in [
        ("rdps", "eccc_rdps_10km_hubs_lut_v1.npz", next((j for j in jobs if j[0] == "rdps"), None)),
        ("gdps", "eccc_gdps_15km_hubs_lut_v1.npz", next((j for j in jobs if j[0] == "gdps"), None)),
    ]:
        if sample_job is not None and not (cache_dir / lut_name).exists():
            raw0 = http_get_bytes_bounded(sess, sample_job[4], timeout=18, retries=2)
            if raw0:
                sample_single_grib_with_lut(raw0, cache_dir, lut_name)

    def _fetch_one(job: Tuple[str, str, int, dt.datetime, str, str]):
        mtag, vkey, h, v_utc, url, lut_name = job
        raw = http_get_bytes_bounded(sess, url, timeout=18, retries=1)
        if not raw:
            return None
        try:
            arr = sample_single_grib_with_lut(raw, cache_dir, lut_name)
            return mtag, vkey, h, v_utc, arr
        except Exception:
            return None

    rdps_map: Dict[int, Tuple[dt.datetime, Dict[str, np.ndarray]]] = {}
    gdps_map: Dict[int, Tuple[dt.datetime, Dict[str, np.ndarray]]] = {}
    decoded_msgs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_fetch_one, jobs):
            if res is not None:
                mtag, vkey, h, v_utc, arr = res
                target = rdps_map if mtag == "rdps" else gdps_map
                if h not in target:
                    target[h] = (v_utc, {})
                target[h][1][vkey] = arr
                decoded_msgs += 1

    if decoded_msgs < 25:
        raise RuntimeError(f"Insufficient ECCC RDPS/GDPS messages decoded ({decoded_msgs})")

    rdps_end_utc = max(
        (v_utc for v_utc, _ in rdps_map.values()),
        default=dt.datetime.min.replace(tzinfo=dt.timezone.utc),
    )
    primary_cyc_dt = rdps_found[0] if rdps_found is not None else gdps_found[0]  # type: ignore[index]
    gdps_cyc_dt = gdps_found[0] if gdps_found is not None else primary_cyc_dt
    k_to_f = lambda k: (k - 273.15) * 9.0 / 5.0 + 32.0
    cities_out: Dict[str, Dict[str, Any]] = {}

    for hi, (hub_id, _name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
        hourly_rows: List[Dict[str, Any]] = []
        day_buckets: Dict[str, Dict[str, List[float]]] = {}

        # Process RDPS 10km (0..72h)
        prev_tp_r: float = 0.0
        prev_tp_r_h: int = 0
        for h in sorted(rdps_map.keys()):
            v_utc, pm = rdps_map[h]
            v_ct = v_utc.astimezone(CT)
            d_iso = v_ct.strftime("%Y-%m-%d")
            t_iso = v_ct.strftime("%Y-%m-%dT%H:00")
            b = day_buckets.setdefault(d_iso, {"temps": [], "tmax": [], "tmin": [], "dews": [], "gusts": [], "clouds": [], "qpf": []})

            tf = k_to_f(float(pm["t2m"][hi])) if "t2m" in pm and math.isfinite(float(pm["t2m"][hi])) else None
            df = k_to_f(float(pm["d2m"][hi])) if "d2m" in pm and math.isfinite(float(pm["d2m"][hi])) else None
            ws = float(pm["wspd"][hi]) * 2.236936 if "wspd" in pm and math.isfinite(float(pm["wspd"][hi])) else None
            wg = float(pm["gust"][hi]) * 2.236936 if "gust" in pm and math.isfinite(float(pm["gust"][hi])) else (ws * 1.35 if ws is not None else None)
            cld = float(pm["cld"][hi]) if "cld" in pm and math.isfinite(float(pm["cld"][hi])) else None
            if cld is not None and cld <= 1.05:
                cld *= 100.0

            step_qpf = 0.0
            actual_step_r = max(3, h - prev_tp_r_h)
            if "tp" in pm and math.isfinite(float(pm["tp"][hi])):
                tp_mm = max(0.0, float(pm["tp"][hi]))
                step_qpf = max(0.0, tp_mm - prev_tp_r) / 25.4
                prev_tp_r = tp_mm
                prev_tp_r_h = h
                mid_d = (v_utc - dt.timedelta(hours=0.5 * actual_step_r)).astimezone(CT).strftime("%Y-%m-%d")
                day_buckets.setdefault(mid_d, {"temps": [], "tmax": [], "tmin": [], "dews": [], "gusts": [], "clouds": [], "qpf": []})["qpf"].append(step_qpf)

            if tf is not None:
                b["temps"].append(tf)
            if df is not None:
                b["dews"].append(df)
            if wg is not None:
                b["gusts"].append(wg)
            if cld is not None:
                b["clouds"].append(max(0.0, min(100.0, cld)))

            if tf is not None:
                hourly_rows.append(
                    {
                        "time_ct": t_iso,
                        "lead_h": h,
                        "temp_f": finite_or_none(tf, 1),
                        "dew_f": finite_or_none(df, 1),
                        "wind_mph": finite_or_none(ws, 1),
                        "gust_mph": finite_or_none(wg, 1),
                        "cloud_pct": finite_or_none(cld, 0),
                        "qpf_step_in": round(step_qpf, 3),
                        "step_hours": actual_step_r,
                    }
                )

        # Process GDPS 15km beyond RDPS horizon (> rdps_end_utc)
        prev_tp_g: Optional[float] = None
        for h in sorted(gdps_map.keys()):
            v_utc, pm = gdps_map[h]
            tp_mm = max(0.0, float(pm["tp"][hi])) if "tp" in pm and math.isfinite(float(pm["tp"][hi])) else None
            if v_utc <= rdps_end_utc:
                if tp_mm is not None:
                    prev_tp_g = tp_mm
                continue

            d_iso = v_utc.astimezone(CT).strftime("%Y-%m-%d")
            mid_d = (v_utc - dt.timedelta(hours=3)).astimezone(CT).strftime("%Y-%m-%d")
            b = day_buckets.setdefault(d_iso, {"temps": [], "tmax": [], "tmin": [], "dews": [], "gusts": [], "clouds": [], "qpf": []})
            bm = day_buckets.setdefault(mid_d, {"temps": [], "tmax": [], "tmin": [], "dews": [], "gusts": [], "clouds": [], "qpf": []})

            if "t2m" in pm and math.isfinite(float(pm["t2m"][hi])):
                b["temps"].append(k_to_f(float(pm["t2m"][hi])))
            if "tmax" in pm and math.isfinite(float(pm["tmax"][hi])):
                bm["tmax"].append(k_to_f(float(pm["tmax"][hi])))
            if "tmin" in pm and math.isfinite(float(pm["tmin"][hi])):
                bm["tmin"].append(k_to_f(float(pm["tmin"][hi])))
            if "d2m" in pm and math.isfinite(float(pm["d2m"][hi])):
                b["dews"].append(k_to_f(float(pm["d2m"][hi])))
            if "gust" in pm and math.isfinite(float(pm["gust"][hi])):
                bm["gusts"].append(float(pm["gust"][hi]) * 2.236936)
            if "cld" in pm and math.isfinite(float(pm["cld"][hi])):
                cval = float(pm["cld"][hi])
                if cval <= 1.05:
                    cval *= 100.0
                b["clouds"].append(max(0.0, min(100.0, cval)))
            if tp_mm is not None:
                if prev_tp_g is not None:
                    bm["qpf"].append(max(0.0, tp_mm - prev_tp_g) / 25.4)
                prev_tp_g = tp_mm

        daily_rows: List[Dict[str, Any]] = []
        for d_iso in sorted(day_buckets.keys()):
            b = day_buckets[d_iso]
            if len(b["temps"]) + len(b["tmax"]) < 3:
                continue
            cand_hi = b["temps"] + b["tmax"]
            cand_lo = b["temps"] + b["tmin"]
            if not cand_hi or not cand_lo:
                continue
            daily_rows.append(
                {
                    "date": d_iso,
                    "tmax_f": finite_or_none(max(cand_hi), 1),
                    "tmin_f": finite_or_none(min(cand_lo), 1),
                    "qpf_in": round(sum(b["qpf"]), 3),
                    "wind_max_mph": finite_or_none(max(b["gusts"]) if b["gusts"] else None, 1),
                    "dew_mean_f": finite_or_none(sum(b["dews"]) / len(b["dews"]) if b["dews"] else None, 1),
                    "cloud_mean_pct": finite_or_none(sum(b["clouds"]) / len(b["clouds"]) if b["clouds"] else None, 0),
                }
            )
        cities_out[hub_id] = {"hourly": hourly_rows, "daily": daily_rows}

    return {
        "mode": "det",
        "model": "eccc_rdps10km_gdps15km",
        "cycle_utc": primary_cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gdps_cycle_utc": gdps_cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": f"{primary_cyc_dt.strftime('%b %-d %HZ')} ECCC RDPS 10km + GDPS 15km",
        "records_decoded": decoded_msgs,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
    }


def run_ensemble(sess, cache_dir: Path, t0: float) -> Dict[str, Any]:
    cyc_dt, ymd, hh, max_h = discover_eccc_geps_cycle(sess)

    # Live GEPS `TMAX_TGL_2m` / `TMIN_TGL_2m` carry 6-hour stepRange blocks across the full 006..max_h horizon
    tmax_steps = list(range(6, max_h + 1, 6))
    # 24h cumulative APCP/ASNOW/AFRAIN/AICEP steps aligned near 06Z UTC (midnight CST)
    offset_06z = (6 - cyc_dt.hour) % 24
    if offset_06z == 0:
        offset_06z = 24
    pcp_steps = sorted(set([0] + list(range(offset_06z, max_h + 1, 24))))
    pcp_steps = [h for h in pcp_steps if h > 0]

    jobs: List[Tuple[str, int, str]] = []
    for h in tmax_steps:
        jobs.append(("tmax", h, f"{ECCC_BASE}/{ymd}/WXO-DD/ensemble/geps/grib2/raw/{hh}/{h:03d}/CMC_geps-raw_TMAX_TGL_2m_latlon0p5x0p5_{ymd}{hh}_P{h:03d}_allmbrs.grib2"))
        jobs.append(("tmin", h, f"{ECCC_BASE}/{ymd}/WXO-DD/ensemble/geps/grib2/raw/{hh}/{h:03d}/CMC_geps-raw_TMIN_TGL_2m_latlon0p5x0p5_{ymd}{hh}_P{h:03d}_allmbrs.grib2"))
    for h in pcp_steps:
        jobs.append(("apcp", h, f"{ECCC_BASE}/{ymd}/WXO-DD/ensemble/geps/grib2/raw/{hh}/{h:03d}/CMC_geps-raw_APCP_SFC_0_latlon0p5x0p5_{ymd}{hh}_P{h:03d}_allmbrs.grib2"))
        jobs.append(("asnow", h, f"{ECCC_BASE}/{ymd}/WXO-DD/ensemble/geps/grib2/raw/{hh}/{h:03d}/CMC_geps-raw_ASNOW_SFC_0_latlon0p5x0p5_{ymd}{hh}_P{h:03d}_allmbrs.grib2"))
        jobs.append(("afrain", h, f"{ECCC_BASE}/{ymd}/WXO-DD/ensemble/geps/grib2/raw/{hh}/{h:03d}/CMC_geps-raw_AFRAIN_SFC_0_latlon0p5x0p5_{ymd}{hh}_P{h:03d}_allmbrs.grib2"))
        jobs.append(("aicep", h, f"{ECCC_BASE}/{ymd}/WXO-DD/ensemble/geps/grib2/raw/{hh}/{h:03d}/CMC_geps-raw_AICEP_SFC_0_latlon0p5x0p5_{ymd}{hh}_P{h:03d}_allmbrs.grib2"))

    # Prime GEPS LUT once sequentially
    if not (cache_dir / "eccc_geps_0p5_hubs_lut_v1.npz").exists() and jobs:
        raw0 = http_get_bytes_bounded(sess, jobs[0][2], timeout=20, retries=2)
        if raw0:
            decode_geps_allmbrs_hubs(raw0, cache_dir)

    def _fetch_geps(job: Tuple[str, int, str]):
        vkey, h, url = job
        raw = http_get_bytes_bounded(sess, url, timeout=20, retries=1)
        if not raw:
            return None
        try:
            mat = decode_geps_allmbrs_hubs(raw, cache_dir)
            return vkey, h, mat
        except Exception:
            return None

    by_step: Dict[int, Dict[str, np.ndarray]] = {}
    decoded_files = 0
    n_members = 21
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_fetch_geps, jobs):
            if res is not None:
                vkey, h, mat = res
                n_members = max(n_members, int(mat.shape[0]))
                by_step.setdefault(h, {})[vkey] = mat
                decoded_files += 1

    if decoded_files < 20:
        raise RuntimeError(f"Insufficient ECCC GEPS allmbrs files decoded ({decoded_files})")

    k_to_f = lambda k: (k - 273.15) * 9.0 / 5.0 + 32.0
    cities_out: Dict[str, List[Dict[str, Any]]] = {}

    for hi, (hub_id, _name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
        day_hi_mems: Dict[str, Dict[int, List[float]]] = {}
        day_lo_mems: Dict[str, Dict[int, List[float]]] = {}
        day_qpf: Dict[str, np.ndarray] = {}
        day_snow_in: Dict[str, np.ndarray] = {}
        day_ice_in: Dict[str, np.ndarray] = {}

        prev_apcp: Optional[np.ndarray] = None
        prev_asnow: Optional[np.ndarray] = None
        prev_afrain: Optional[np.ndarray] = None
        prev_aicep: Optional[np.ndarray] = None
        prev_pcp_h = 0

        for h in sorted(by_step.keys()):
            pm = by_step[h]
            span_half = 3
            mid_d = (cyc_dt + dt.timedelta(hours=max(0, h - span_half))).astimezone(CT).strftime("%Y-%m-%d")

            if "tmax" in pm:
                arr = pm["tmax"][:, hi]
                dmap = day_hi_mems.setdefault(mid_d, {})
                for m_i in range(len(arr)):
                    if math.isfinite(float(arr[m_i])):
                        dmap.setdefault(m_i, []).append(k_to_f(float(arr[m_i])))
            if "tmin" in pm:
                arr = pm["tmin"][:, hi]
                dmap = day_lo_mems.setdefault(mid_d, {})
                for m_i in range(len(arr)):
                    if math.isfinite(float(arr[m_i])):
                        dmap.setdefault(m_i, []).append(k_to_f(float(arr[m_i])))

            if "apcp" in pm:
                dt_p = max(6, h - prev_pcp_h)
                scale_24 = (24.0 / dt_p) if dt_p > 24 else 1.0
                cur_ap = np.where(np.isfinite(pm["apcp"][:, hi]), np.maximum(0.0, pm["apcp"][:, hi]), np.nan)
                raw_ap_delta = cur_ap if prev_apcp is None else np.maximum(0.0, cur_ap - prev_apcp)
                d_ap_in = (raw_ap_delta / 25.4) * scale_24
                prev_apcp = np.where(np.isfinite(cur_ap), cur_ap, prev_apcp if prev_apcp is not None else 0.0)
                pcp_mid_d = (cyc_dt + dt.timedelta(hours=max(0.0, h - 0.5 * min(24, dt_p)))).astimezone(CT).strftime("%Y-%m-%d")
                if dt_p <= 48:
                    day_qpf[pcp_mid_d] = np.nan_to_num(d_ap_in, nan=0.0)

                if "asnow" in pm:
                    cur_sn = np.where(np.isfinite(pm["asnow"][:, hi]), np.maximum(0.0, pm["asnow"][:, hi]), np.nan)
                    d_swe_in = ((cur_sn if prev_asnow is None else np.maximum(0.0, cur_sn - prev_asnow)) / 25.4) * scale_24
                    prev_asnow = np.where(np.isfinite(cur_sn), cur_sn, prev_asnow if prev_asnow is not None else 0.0)
                    lo_m = day_lo_mems.get(pcp_mid_d, {})
                    slrs = np.array([dynamic_thermal_slr(min(lo_m[m]) if m in lo_m and lo_m[m] else 30.0) for m in range(len(d_swe_in))])
                    if dt_p <= 48:
                        day_snow_in[pcp_mid_d] = np.nan_to_num(d_swe_in, nan=0.0) * slrs

                fz_in = np.zeros(len(cur_ap), dtype=np.float64)
                if "afrain" in pm:
                    cur_fz = np.where(np.isfinite(pm["afrain"][:, hi]), np.maximum(0.0, pm["afrain"][:, hi]), np.nan)
                    d_fz = ((cur_fz if prev_afrain is None else np.maximum(0.0, cur_fz - prev_afrain)) / 25.4) * scale_24
                    fz_in = fz_in + np.nan_to_num(d_fz, nan=0.0)
                    prev_afrain = np.where(np.isfinite(cur_fz), cur_fz, prev_afrain if prev_afrain is not None else 0.0)
                if "aicep" in pm:
                    cur_ip = np.where(np.isfinite(pm["aicep"][:, hi]), np.maximum(0.0, pm["aicep"][:, hi]), np.nan)
                    d_ip = ((cur_ip if prev_aicep is None else np.maximum(0.0, cur_ip - prev_aicep)) / 25.4) * scale_24
                    fz_in = fz_in + np.nan_to_num(d_ip, nan=0.0)
                    prev_aicep = np.where(np.isfinite(cur_ip), cur_ip, prev_aicep if prev_aicep is not None else 0.0)
                if dt_p <= 48:
                    day_ice_in[pcp_mid_d] = fz_in
                prev_pcp_h = h

        rows: List[Dict[str, Any]] = []
        for d_iso in sorted(day_hi_mems.keys()):
            hm = day_hi_mems.get(d_iso, {})
            lm = day_lo_mems.get(d_iso, {})
            # Require at least 2 6h/12h blocks per day so boundary days are never clipped
            hi_vals = [max(v) for v in hm.values() if len(v) >= 2]
            lo_vals = [min(v) for v in lm.values() if len(v) >= 2]
            if len(hi_vals) < 10 or len(lo_vals) < 10:
                continue
            hi_a = np.array(hi_vals, dtype=np.float64)
            lo_a = np.array(lo_vals, dtype=np.float64)
            qp_a = day_qpf.get(d_iso, np.zeros(len(hi_a)))
            sn_a = day_snow_in.get(d_iso, np.zeros(len(hi_a)))
            ic_a = day_ice_in.get(d_iso, np.zeros(len(hi_a)))

            pop_pct = int(round(float((qp_a >= 0.02).mean()) * 100.0)) if d_iso in day_qpf else 0
            snow_pct = int(round(float(((sn_a >= 0.10) | (ic_a >= 0.02)).mean()) * 100.0)) if (d_iso in day_snow_in or d_iso in day_ice_in) else 0
            ice_pct = int(round(float((ic_a >= 0.01).mean()) * 100.0)) if d_iso in day_ice_in else 0

            rows.append(
                {
                    "date": d_iso,
                    "high_p10_f": finite_or_none(float(np.percentile(hi_a, 10)), 1),
                    "high_p25_f": finite_or_none(float(np.percentile(hi_a, 25)), 1),
                    "high_p50_f": finite_or_none(float(np.percentile(hi_a, 50)), 1),
                    "high_p75_f": finite_or_none(float(np.percentile(hi_a, 75)), 1),
                    "high_p90_f": finite_or_none(float(np.percentile(hi_a, 90)), 1),
                    "low_p10_f": finite_or_none(float(np.percentile(lo_a, 10)), 1),
                    "low_p25_f": finite_or_none(float(np.percentile(lo_a, 25)), 1),
                    "low_p50_f": finite_or_none(float(np.percentile(lo_a, 50)), 1),
                    "low_p75_f": finite_or_none(float(np.percentile(lo_a, 75)), 1),
                    "low_p90_f": finite_or_none(float(np.percentile(lo_a, 90)), 1),
                    "pop_pct": min(98, max(0, pop_pct)),
                    "snow_prob_pct": min(98, max(0, snow_pct)),
                    "ice_prob_pct": min(98, max(0, ice_pct)),
                    "qpf_p50_in": round(float(np.percentile(qp_a, 50)), 2) if d_iso in day_qpf else 0.0,
                    "qpf_p90_in": round(float(np.percentile(qp_a, 90)), 2) if d_iso in day_qpf else 0.0,
                }
            )
        cities_out[hub_id] = rows

    return {
        "mode": "ens",
        "model": "eccc_geps_21m",
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ ECCC GEPS 21m"),
        "member_count": n_members,
        "sampled_members": n_members,
        "records_decoded": decoded_files * n_members,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct Zero-Quota ECCC MSC Datamart RDPS/GDPS/GEPS Worker")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--mode", choices=["det", "ens"], default="det")
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sess = make_session()
    out = run_deterministic(sess, cache_dir, t0) if args.mode == "det" else run_ensemble(sess, cache_dir, t0)
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
