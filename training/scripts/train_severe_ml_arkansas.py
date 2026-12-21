#!/usr/bin/env python3
"""
Heeler Weather Network — Arkansas Severe Storm Probability ML Model Trainer (LightGBM on 32 CPU Threads).
100% FOSS / ZERO-QUOTA Open-Data:
  - Ground Truth: Official NOAA SPC WCM Verified Tornado, Wind (>=50 kt) & Hail (>=1.00") Databases (2022–2025)
  - Storm Environments: Direct AWS S3 NOAA HRRR 3 km CONUS Forecast GRIB2 (`s3://noaa-hrrr-bdp-pds`, 12Z f06/f10/f15)
    covering ALL 43 Arkansas cities across 4 full years (1,461 convective days = ~62,800 Arkansas station-days!).

Strict Chronological Split (ZERO future leakage!):
  - Train       : 2022-01-01 .. 2023-12-31 (~31,390 Arkansas station-days)
  - Val / Calib : 2024-01-01 .. 2024-12-31 (~15,738 Arkansas station-days; early stop + Platt calibration)
  - UNSEEN TEST : 2025-01-01 .. 2025-12-31 (~15,695 Arkansas station-days; strictly held out!)

Strict Zero-Placebo Gate:
  Each of the 4 heads (`tornado`, `wind`, `hail`, `combined`) is ONLY enabled if it strictly beats our
  existing Rust physics formula (`score_independent_day13_hazards`) on Brier Score AND ROC-AUC AND PR-AUC
  on the completely unseen 2025 Arkansas severe season! Exports bit-exact IEEE-754 LightGBM trees to
  `backend-rs/data/severe_ml_arkansas.json` for `<0.2 ms` pure-Rust inference.
"""

from __future__ import annotations

import calendar
import concurrent.futures
import io
import json
import math
import os
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from ar_hubs import (
    AR_HUBS,
    build_or_load_hub_lut,
    decode_grib_message,
    http_get_range,
    make_session,
    parallel_decode_grib_blobs,
    parse_idx,
)

DATA_MOUNT = Path("/mnt/heeler-data/heeler-weather/training/data")
CACHE_DIR = (DATA_MOUNT if DATA_MOUNT.exists() else (ROOT / "training" / "data")) / "severe_ml_cache"
MONTH_CACHE_DIR = CACHE_DIR / "hrrr_months"
RADAR_LUT_DIR = Path("/mnt/heeler-data/heeler-weather/data/radar_cache")
OUT_JSON = ROOT / "backend-rs" / "data" / "severe_ml_arkansas.json"
MIRROR_DATA_DIR = Path("/mnt/heeler-data/heeler-weather/data")

USER_AGENT = "HeelerWeatherNetwork/2.0 (https://heelerwn.com; admin@heelerwn.com)"
HRRR_S3_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
MS_TO_KT = 1.94384
MS_TO_MPH = 2.23694

# All 43 in-state Arkansas cities from AR_HUBS (indices 0..42)
AR_IN_STATE_INDICES: List[int] = [i for i, h in enumerate(AR_HUBS) if h[4]]

# Population-Debiased 23-feature meteorological vector (indices 0..22 of SevereMlInput::to_feature_vec).
# Raw `lat`/`lon` (indices 23..24) are intentionally EXCLUDED from tree splits so LightGBM NEVER
# memorizes Little Rock / I-40 / NWA urban storm-spotter reporting density over rural AR counties!
SEVERE_FEATURES: List[str] = [
    "physics_score",
    "coinc_cape",
    "max_cape",
    "coinc_cin",
    "coinc_shear06_kt",
    "max_shear06_kt",
    "coinc_llj850_kt",
    "coinc_shear01_kt",
    "coinc_veer_srh_proxy",
    "coinc_dew_f",
    "max_dew_f",
    "coinc_gust_mph",
    "max_gust_mph",
    "coinc_precip_in",
    "sum_precip_in",
    "min_frz_ft",
    "stp_proxy",
    "hslc_proxy",
    "hail_proxy",
    "peak_hr_sin",
    "peak_hr_cos",
    "sin_doy",
    "cos_doy",
]

# Days 4–8 Synoptic-Only feature indices (subset of SEVERE_FEATURES reliably available from
# ECMWF/GFS/GEFS at Days 4–8, excluding microscale 0–1 km shear/SRH and diurnal peak hour).
DAY48_SYNOPTIC_FEATURES: List[str] = [
    "physics_score",
    "coinc_cape",
    "max_cape",
    "coinc_cin",
    "coinc_shear06_kt",
    "max_shear06_kt",
    "coinc_dew_f",
    "max_dew_f",
    "coinc_gust_mph",
    "max_gust_mph",
    "coinc_precip_in",
    "sum_precip_in",
    "min_frz_ft",
    "hail_proxy",
    "sin_doy",
    "cos_doy",
]
DAY48_FEATURE_IDX_MAP: Dict[int, int] = {
    i: SEVERE_FEATURES.index(f) for i, f in enumerate(DAY48_SYNOPTIC_FEATURES)
}

# Major metro AR hubs used strictly for rural-vs-urban fairness diagnostics (never fed to model!)
URBAN_METRO_HUBS = {
    "little-rock-ar", "north-little-rock-ar", "conway-ar", "benton-ar", "bryant-ar",
    "fayetteville-ar", "springdale-ar", "rogers-ar", "bentonville-ar",
    "fort-smith-ar", "jonesboro-ar", "west-memphis-ar", "hot-springs-ar", "pine-bluff-ar",
}

# 12Z forecast steps covering Midday (18Z=12/1 PM CT), Peak Afternoon (22Z=4/5 PM CT), Nocturnal HSLC (03Z=9/10 PM CT)
FHS = (6, 10, 15)
YEARS = (2022, 2023, 2024, 2025)

HRRR_WANTED = [
    ("cape", "CAPE", "surface"),
    ("cin", "CIN", "surface"),
    ("ush06", "VUCSH", "0-6000 m above ground"),
    ("vsh06", "VVCSH", "0-6000 m above ground"),
    ("u850", "UGRD", "850 mb"),
    ("v850", "VGRD", "850 mb"),
    ("u10", "UGRD", "10 m above ground"),
    ("v10", "VGRD", "10 m above ground"),
    ("dpt", "DPT", "2 m above ground"),
    ("gust", "GUST", "surface"),
    ("frz", "HGT", "0C isotherm"),
]


def haversine_mi(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 3958.7613
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat * 0.5) ** 2 + math.cos(math.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def download_spc_wcm_reports(sess: requests.Session) -> Dict[str, pd.DataFrame]:
    """Download & cache official NOAA SPC WCM 2021–2025 Tornado, Wind, and Hail reports for AR + 60mi."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "tornado": ("https://www.spc.noaa.gov/wcm/data/1950-2025_actual_tornadoes.csv", False),
        "wind": ("https://www.spc.noaa.gov/wcm/data/1955-2025_wind.csv.zip", True),
        "hail": ("https://www.spc.noaa.gov/wcm/data/1955-2025_hail.csv.zip", True),
    }
    out: Dict[str, pd.DataFrame] = {}
    for kind, (url, is_zip) in specs.items():
        pq = CACHE_DIR / f"spc_{kind}_ar_2021_2025.parquet"
        if pq.exists():
            out[kind] = pd.read_parquet(pq)
            continue
        print(f"Downloading official NOAA SPC WCM {kind} archive...", flush=True)
        r = sess.get(url, timeout=60)
        r.raise_for_status()
        if is_zip:
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
                with zf.open(csv_name) as cf:
                    raw_df = pd.read_csv(cf, usecols=["yr", "date", "time", "slat", "slon", "elat", "elon", "mag"], low_memory=False)
        else:
            raw_df = pd.read_csv(io.BytesIO(r.content), usecols=["yr", "date", "time", "slat", "slon", "elat", "elon", "mag"], low_memory=False)

        df = raw_df[(raw_df["yr"] >= 2021) & (raw_df["yr"] <= 2025)].copy()
        for c in ("slat", "slon", "elat", "elon", "mag"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["mag"] = df["mag"].fillna(0.0)
        df = df.dropna(subset=["slat", "slon", "date", "time"])
        df = df[
            (df["slat"] >= 31.8) & (df["slat"] <= 37.8)
            & (df["slon"] >= -95.8) & (df["slon"] <= -88.4)
        ].copy()
        if kind == "hail":
            df = df[df["mag"] >= 0.99]
        elif kind == "wind":
            df = df[(df["mag"] >= 50.0) | (df["mag"] == 0.0)]

        def _conv_day(row) -> str:
            d_str = str(row["date"]).strip()[:10]
            t_str = str(row["time"]).strip()
            try:
                hr = int(t_str.split(":")[0])
                d = datetime.strptime(d_str, "%Y-%m-%d")
                if hr < 6:
                    d = d - timedelta(days=1)
                return d.strftime("%Y-%m-%d")
            except Exception:
                return d_str

        df["conv_day"] = df.apply(_conv_day, axis=1)
        df.to_parquet(pq, index=False)
        out[kind] = df
        print(f"  Cached {len(df):,} AR-domain SPC {kind} reports", flush=True)
    return out


def eval_physics_hour(cape: float, cin: float, shear_kt: float, dew_f: float, precip_in: float) -> float:
    """Exact 1:1 replica of backend-rs/src/main.rs::evaluate_extended_hour_ingredients_with_cin."""
    if dew_f < 52.0 or shear_kt < 25.0:
        return 0.0
    if cape >= 200.0:
        instab = max(0.18, min(1.0, (cape - 100.0) / 1700.0))
    elif dew_f >= 57.0 and shear_kt >= 42.0 and precip_in >= 0.08:
        instab = 0.36
    else:
        return 0.0
    shear_f = max(0.20, min(1.0, (shear_kt - 20.0) / 38.0))
    moist_f = max(0.20, min(1.0, (dew_f - 48.0) / 20.0))
    pcp_boost = 15.0 if precip_in >= 0.05 else 0.0
    score = max(0.0, min(100.0, instab * shear_f * moist_f * 85.0 + pcp_boost))
    cin_mag = -cin if cin < 0.0 else 0.0
    if cin_mag >= 250.0 and precip_in < 0.05:
        score *= 0.20
    elif cin_mag >= 150.0 and precip_in < 0.05:
        score *= 0.45
    elif cin_mag >= 100.0 and precip_in < 0.02:
        score *= 0.72
    return max(0.0, min(100.0, score))


def baseline_physics_probs(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Exact 1:1 replica of current Rust `score_independent_day13_hazards` (without REFS/SPC)."""
    sc = df["physics_score"].to_numpy()
    cape = df["coinc_cape"].to_numpy()
    shear = df["coinc_shear06_kt"].to_numpy()
    dew = df["coinc_dew_f"].to_numpy()
    gust = df["coinc_gust_mph"].to_numpy()
    pcp = df["sum_precip_in"].to_numpy()
    frz = df["min_frz_ft"].to_numpy()

    conv = ((cape >= 250.0) | ((dew >= 57.0) & (shear >= 42.0))) & (pcp >= 0.04)

    t_raw = np.where((sc >= 78) & (shear >= 42) & (dew >= 62), 20.0,
            np.where((sc >= 58) & (shear >= 36) & (dew >= 60), 10.0,
            np.where((sc >= 32) & (shear >= 32) & (dew >= 57), 5.0, 0.0)))

    w_raw = np.where(sc >= 82, 40.0,
            np.where(sc >= 62, 25.0,
            np.where(sc >= 42, 15.0,
            np.where(sc >= 24, 10.0,
            np.where(sc >= 12, 5.0, 0.0)))))
    w_raw = np.where(conv & (gust >= 58), np.maximum(w_raw, 45.0),
            np.where(conv & (gust >= 48), np.maximum(w_raw, 25.0),
            np.where(conv & (gust >= 40), np.maximum(w_raw, 10.0), w_raw)))

    fav = frz <= 12500.0
    h_raw = np.where(conv & (cape >= 2000) & (shear >= 32) & fav, 30.0,
            np.where(conv & (cape >= 1200) & (shear >= 28) & fav, 15.0,
            np.where(conv & (cape >= 750) & (shear >= 25), 10.0,
            np.where(conv & (cape >= 450) & (fav | (shear >= 30)), 5.0, 0.0))))

    c_raw = np.where(sc >= 88, 45.0,
            np.where(sc >= 75, 30.0,
            np.where(sc >= 60, 20.0,
            np.where(sc >= 45, 15.0,
            np.where(sc >= 25, 10.0,
            np.where(sc >= 10, 5.0, 0.0))))))
    c_raw = np.where((gust >= 55) & (cape >= 500) & (pcp >= 0.05), np.maximum(c_raw, 25.0),
            np.where((gust >= 45) & (cape >= 300) & (pcp >= 0.05), np.maximum(c_raw, 10.0), c_raw))

    # Calibrated physics baselines for Official NOAA SPC Significant Severe thresholds:
    # EF2+ tornado, >=65 kt (75 mph) wind, >=2.00" hail
    sig_t = np.where((sc >= 78) & (shear >= 45) & (dew >= 63), 0.08,
            np.where((sc >= 60) & (shear >= 38) & (dew >= 60), 0.03,
            np.where((sc >= 40) & (shear >= 34) & (dew >= 58), 0.01, 0.0)))
    sig_w = np.where((sc >= 80) & conv, 0.14,
            np.where((sc >= 60) & conv, 0.06,
            np.where((sc >= 38) & conv, 0.02, 0.0)))
    sig_w = np.where(conv & (gust >= 58), np.maximum(sig_w, 0.16),
            np.where(conv & (gust >= 48), np.maximum(sig_w, 0.06), sig_w))
    sig_h = np.where(conv & (cape >= 2000) & (shear >= 35) & fav, 0.10,
            np.where(conv & (cape >= 1400) & (shear >= 30) & fav, 0.04,
            np.where(conv & (cape >= 900) & (shear >= 26), 0.015, 0.0)))

    return {
        "tornado": t_raw / 100.0,
        "wind": w_raw / 100.0,
        "hail": h_raw / 100.0,
        "combined": c_raw / 100.0,
        "sig_tornado": sig_t,
        "sig_wind": sig_w,
        "sig_hail": sig_h,
    }


def fetch_hrrr_month(
    sess: requests.Session,
    hub_idxs: np.ndarray,
    spc_by_day: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]],
    year: int,
    month: int,
) -> pd.DataFrame:
    """Downloads & 12-core decodes 1 full month of AWS S3 HRRR 3 km 12Z f06/f10/f15 across all 43 AR cities."""
    MONTH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pq = MONTH_CACHE_DIR / f"hrrr_ar43_{year}_{month:02d}.parquet"
    if pq.exists():
        return pd.read_parquet(pq)

    t0 = time.time()
    n_days = calendar.monthrange(year, month)[1]
    days = [f"{year}{month:02d}{d:02d}" for d in range(1, n_days + 1)]

    def _fetch_idx_one(arg: Tuple[str, int]):
        ymd, fh = arg
        url = f"{HRRR_S3_BASE}/hrrr.{ymd}/conus/hrrr.t12z.wrfsfcf{fh:02d}.grib2"
        try:
            r = sess.get(url + ".idx", timeout=12)
            if r.status_code != 200:
                return []
            ents = parse_idx(r.text)
        except Exception:
            return []
        jobs = []
        for nm, v, lvl in HRRR_WANTED:
            for e in ents:
                if e["var"] == v and e["level"] == lvl:
                    jobs.append(((ymd, fh, nm), url, (e["offset"], e["end"])))
                    break
        # 1-hour step rainfall (`(fh-1)-fh hour acc`) + cumulative `0-fh hour acc` on f15!
        step_tag = f"{fh - 1}-{fh} hour acc"
        cum_tag = f"0-{fh} hour acc"
        for e in ents:
            if e["var"] == "APCP" and e["level"] == "surface":
                if step_tag in e["time"]:
                    jobs.append(((ymd, fh, "apcp1h"), url, (e["offset"], e["end"])))
                elif fh == FHS[-1] and cum_tag in e["time"]:
                    jobs.append(((ymd, fh, "apcp_cum"), url, (e["offset"], e["end"])))
        return jobs

    all_jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for res in ex.map(_fetch_idx_one, [(d, fh) for d in days for fh in FHS]):
            all_jobs.extend(res)

    raw_items: List[Tuple[Tuple[str, int, str], bytes]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=40) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18, 2): key for key, url, rng in all_jobs}
        for fut in concurrent.futures.as_completed(fmap):
            try:
                raw_items.append((fmap[fut], fut.result()))
            except Exception:
                continue

    dec = parallel_decode_grib_blobs(raw_items, hub_idxs, None, max_workers=12)
    # Reorganize: ymd -> fh -> field -> array[49]
    by_day: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for (ymd, fh, nm), (hvals, _) in dec.items():
        by_day.setdefault(ymd, {}).setdefault(fh, {})[nm] = hvals

    rows: List[Dict[str, Any]] = []
    for ymd in days:
        d_map = by_day.get(ymd)
        if not d_map:
            continue
        d_iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
        doy = datetime.strptime(d_iso, "%Y-%m-%d").timetuple().tm_yday
        doy_ang = 2.0 * math.pi * (doy / 365.25)

        for hi in AR_IN_STATE_INDICES:
            hub_id, _hub_name, hlat, hlon, _in_ar = AR_HUBS[hi]
            best_sc = -1.0
            best_pick = None
            best_proxy = -1.0
            proxy_pick = None

            max_cape = 0.0
            max_sh06 = 0.0
            max_dew = -99.0
            max_gust = 0.0
            sum_pcp = 0.0
            cum_pcp_15 = None
            min_frz = 22000.0

            for fh in FHS:
                fm = d_map.get(fh)
                if not fm or "cape" not in fm or "dpt" not in fm:
                    continue
                def _v(k: str, default: float = 0.0) -> float:
                    arr = fm.get(k)
                    if arr is None:
                        return default
                    v = float(arr[hi])
                    return v if math.isfinite(v) else default

                c = max(0.0, _v("cape", 0.0))
                ci = _v("cin", 0.0)
                sh06 = math.hypot(_v("ush06", 0.0), _v("vsh06", 0.0)) * MS_TO_KT
                u850 = _v("u850", 0.0) * MS_TO_KT
                v850 = _v("v850", 0.0) * MS_TO_KT
                llj = math.hypot(u850, v850)
                u10 = _v("u10", 0.0) * MS_TO_KT
                v10 = _v("v10", 0.0) * MS_TO_KT
                sh01 = math.hypot(u850 - u10, v850 - v10)
                veer_srh = max(0.0, v10 * u850 - u10 * v850)
                dpt_k = _v("dpt", 280.0)
                dw = (dpt_k - 273.15) * 9.0 / 5.0 + 32.0 if dpt_k > 150.0 else 45.0
                g = max(0.0, _v("gust", 0.0) * MS_TO_MPH)
                p1h = max(0.0, _v("apcp1h", 0.0)) / 25.4
                if "apcp_cum" in fm:
                    cum_pcp_15 = max(0.0, _v("apcp_cum", 0.0)) / 25.4
                frz_m = _v("frz", 3650.0)
                fz = frz_m * 3.28084 if frz_m > 100.0 else 12000.0

                sc = eval_physics_hour(c, ci, sh06, dw, p1h)
                proxy = (c / 1000.0) * (sh06 / 25.0) + 0.02 * sh01 + 0.015 * max(0.0, dw - 45.0) + 0.5 * p1h

                if c > max_cape: max_cape = c
                if sh06 > max_sh06: max_sh06 = sh06
                if dw > max_dew: max_dew = dw
                if g > max_gust: max_gust = g
                sum_pcp += p1h
                if 500.0 <= fz < min_frz: min_frz = fz

                tup = (fh, sc, c, ci, sh06, llj, sh01, veer_srh, dw, g, p1h)
                if sc > best_sc:
                    best_sc = sc
                    best_pick = tup
                if proxy > best_proxy:
                    best_proxy = proxy
                    proxy_pick = tup

            pick = best_pick if (best_pick is not None and best_sc > 0.0) else proxy_pick
            if pick is None:
                continue
            fh_pk, _sc_pk, c_pk, ci_pk, sh06_pk, llj_pk, sh01_pk, veer_pk, dw_pk, g_pk, p_pk = pick
            phys_sc = max(0.0, best_sc)
            total_pcp = cum_pcp_15 if cum_pcp_15 is not None else sum_pcp
            if min_frz >= 21999.0:
                min_frz = 12000.0

            cin_f = 0.0 if ci_pk <= -200.0 else (1.0 if ci_pk >= -50.0 else (200.0 + ci_pk) / 150.0)
            stp_proxy = max(0.0, (c_pk / 1500.0) * (min(sh06_pk, 60.0) / 38.0) * (min(sh01_pk, 45.0) / 20.0) * cin_f)
            hslc_proxy = (
                (min(sh01_pk, 50.0) * min(llj_pk, 65.0) / 600.0)
                * max(0.0, dw_pk - 50.0) / 15.0
                * (1.0 if c_pk >= 100.0 else 0.3)
            )
            hail_proxy = max(0.0, (c_pk / 1000.0) * (min(sh06_pk, 60.0) / 35.0) * max(0.0, 15500.0 - min_frz) / 5000.0)

            ct_hr = (6 + fh_pk) % 24
            hr_ang = 2.0 * math.pi * (ct_hr / 24.0)

            def _hit(kind: str) -> int:
                pts = spc_by_day[kind].get(d_iso)
                if pts is None:
                    return 0
                return 1 if bool(np.any(haversine_mi(hlat, hlon, pts[0], pts[1]) <= 25.0)) else 0

            yt, yw, yh = _hit("tornado"), _hit("wind"), _hit("hail")
            rows.append(
                {
                    "date": d_iso,
                    "year": year,
                    "hub_id": hub_id,
                    "physics_score": phys_sc,
                    "coinc_cape": c_pk,
                    "max_cape": max_cape,
                    "coinc_cin": ci_pk,
                    "coinc_shear06_kt": sh06_pk,
                    "max_shear06_kt": max_sh06,
                    "coinc_llj850_kt": llj_pk,
                    "coinc_shear01_kt": sh01_pk,
                    "coinc_veer_srh_proxy": veer_pk,
                    "coinc_dew_f": dw_pk,
                    "max_dew_f": max_dew,
                    "coinc_gust_mph": g_pk,
                    "max_gust_mph": max_gust,
                    "coinc_precip_in": p_pk,
                    "sum_precip_in": total_pcp,
                    "min_frz_ft": min_frz,
                    "stp_proxy": stp_proxy,
                    "hslc_proxy": hslc_proxy,
                    "hail_proxy": hail_proxy,
                    "peak_hr_sin": math.sin(hr_ang),
                    "peak_hr_cos": math.cos(hr_ang),
                    "sin_doy": math.sin(doy_ang),
                    "cos_doy": math.cos(doy_ang),
                    "lat": hlat,
                    "lon": hlon,
                    "y_tornado": yt,
                    "y_wind": yw,
                    "y_hail": yh,
                    "y_combined": 1 if (yt or yw or yh) else 0,
                }
            )

    mdf = pd.DataFrame(rows)
    tmp = pq.with_suffix(".tmp.parquet")
    mdf.to_parquet(tmp, index=False)
    os.replace(tmp, pq)
    print(
        f"  [{year}-{month:02d}] {len(mdf):4d} station-days ({len(dec)}/{len(all_jobs)} HRRR msgs) | "
        f"pos: T={int(mdf['y_tornado'].sum()) if len(mdf) else 0} W={int(mdf['y_wind'].sum()) if len(mdf) else 0} H={int(mdf['y_hail'].sum()) if len(mdf) else 0} "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )
    return mdf


def build_training_dataset(sess: requests.Session) -> pd.DataFrame:
    ds_path = CACHE_DIR / "ar_severe_hrrr_dataset_2022_2025.parquet"
    if ds_path.exists():
        df = pd.read_parquet(ds_path)
        print(f"Loaded cached 4-year HRRR 3km Arkansas severe dataset: {len(df):,} station-days", flush=True)
        return df

    spc = download_spc_wcm_reports(sess)
    spc_by_day: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {k: {} for k in spc}
    for kind, sdf in spc.items():
        for day, grp in sdf.groupby("conv_day"):
            lats = grp["slat"].to_numpy(dtype=np.float64)
            lons = grp["slon"].to_numpy(dtype=np.float64)
            if kind == "tornado":
                valid_end = grp["elat"].notna() & grp["elon"].notna() & (grp["elat"] > 20.0) & (grp["elon"] < -50.0)
                if valid_end.any():
                    lats = np.concatenate([lats, grp.loc[valid_end, "elat"].to_numpy(dtype=np.float64)])
                    lons = np.concatenate([lons, grp.loc[valid_end, "elon"].to_numpy(dtype=np.float64)])
            spc_by_day[kind][str(day)] = (lats, lons)

    hub_idxs = build_or_load_hub_lut(RADAR_LUT_DIR, "hrrr_conus_3km_hubs_lut_v1.npz", None, None, 1905141)

    parts: List[pd.DataFrame] = []
    for yr in YEARS:
        for mo in range(1, 13):
            mdf = fetch_hrrr_month(sess, hub_idxs, spc_by_day, yr, mo)
            if not mdf.empty:
                parts.append(mdf)

    df = pd.concat(parts, ignore_index=True)
    tmp = ds_path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, ds_path)
    print(f"Built & cached 4-year HRRR 3km Arkansas severe dataset: {len(df):,} station-days!", flush=True)
    return df


def attach_sig_targets(df: pd.DataFrame, sess: requests.Session) -> pd.DataFrame:
    """Attach official NOAA SPC Significant Severe labels (EF2+, >=65 kt wind, >=2.00" hail) within 25 mi."""
    spc = download_spc_wcm_reports(sess)
    specs = [
        ("tornado", "y_sig_tornado", 2.0),
        ("wind", "y_sig_wind", 65.0),
        ("hail", "y_sig_hail", 2.0),
    ]
    dates = df["date"].astype(str).to_numpy()
    lats_all = df["lat"].to_numpy(dtype=np.float64)
    lons_all = df["lon"].to_numpy(dtype=np.float64)
    for kind, col, min_mag in specs:
        sdf = spc[kind]
        sig_df = sdf[sdf["mag"] >= min_mag]
        by_day: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for day, grp in sig_df.groupby("conv_day"):
            rlats = grp["slat"].to_numpy(dtype=np.float64)
            rlons = grp["slon"].to_numpy(dtype=np.float64)
            if kind == "tornado":
                ve = grp["elat"].notna() & grp["elon"].notna() & (grp["elat"] > 20.0) & (grp["elon"] < -50.0)
                if ve.any():
                    rlats = np.concatenate([rlats, grp.loc[ve, "elat"].to_numpy(dtype=np.float64)])
                    rlons = np.concatenate([rlons, grp.loc[ve, "elon"].to_numpy(dtype=np.float64)])
            by_day[str(day)] = (rlats, rlons)
        hits = np.zeros(len(df), dtype=np.int32)
        for i in range(len(df)):
            pts = by_day.get(dates[i])
            if pts is not None and np.any(haversine_mi(lats_all[i], lons_all[i], pts[0], pts[1]) <= 25.0):
                hits[i] = 1
        df[col] = hits
    return df


def export_tree_exact(node: dict, idx_remap: Optional[Dict[int, int]] = None) -> dict:
    if "leaf_value" in node:
        return {"v": float(node["leaf_value"])}
    f_raw = int(node["split_feature"])
    return {
        "f": idx_remap[f_raw] if idx_remap is not None else f_raw,
        "t": float(node["threshold"]),
        "l": export_tree_exact(node["left_child"], idx_remap),
        "r": export_tree_exact(node["right_child"], idx_remap),
    }


def eval_trees_raw(trees: List[dict], X: np.ndarray) -> np.ndarray:
    out = np.zeros(len(X), dtype=np.float64)
    for t in trees:
        def _walk(nd: dict, idxs: np.ndarray):
            if "v" in nd:
                out[idxs] += nd["v"]
                return
            col = X[idxs, nd["f"]]
            m = col <= nd["t"]
            if np.any(m):
                _walk(nd["l"], idxs[m])
            if np.any(~m):
                _walk(nd["r"], idxs[~m])
        _walk(t, np.arange(len(X)))
    return out


def fit_platt_calibration(raw_logits: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    n_pos = float(np.sum(y == 1))
    # Apply stronger Bayesian shrinkage toward identity (a=1, b=0) ONLY when validation positives
    # are very sparse (e.g., EF2+ sig_tornado n_pos ~ 20-35), preventing extreme cal_bias inflation!
    reg_w = 0.008 / max(n_pos / 30.0, 0.35) if n_pos < 45.0 else 0.0005
    b_max = 0.55 if n_pos < 45.0 else 2.0

    def _loss(params):
        a, b = params
        z = np.clip(a * raw_logits + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-7
        ll = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
        br = np.mean((p - y) ** 2)
        reg = reg_w * ((a - 1.0) ** 2 + b ** 2)
        return ll + 2.0 * br + reg

    res = minimize(_loss, x0=[1.0, 0.0], bounds=[(0.35, 1.8), (-2.0, b_max)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def best_csi(y_true: np.ndarray, probs: np.ndarray, thresholds: List[float]) -> Tuple[float, float]:
    best_c, best_t = 0.0, thresholds[0]
    for thr in thresholds:
        pred = probs >= thr
        hits = float(np.sum(pred & (y_true == 1)))
        fa = float(np.sum(pred & (y_true == 0)))
        miss = float(np.sum((~pred) & (y_true == 1)))
        csi = hits / max(hits + fa + miss, 1.0)
        if csi > best_c:
            best_c, best_t = csi, thr
    return best_c, best_t


def train_and_gate_head(
    name: str,
    y_col: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    base_te_probs: np.ndarray,
    feature_cols: Optional[List[str]] = None,
    idx_remap: Optional[Dict[int, int]] = None,
    day48_noise: bool = False,
) -> Tuple[dict, dict]:
    fcols = feature_cols if feature_cols is not None else SEVERE_FEATURES
    X_tr = tr_df[fcols].to_numpy(dtype=np.float64).copy()
    if day48_noise:
        # Simulate Day 4–8 synoptic forecast uncertainty during training (CSU/GEFS-MLP sharpness decay!)
        rng = np.random.default_rng(42)
        for ci, fn in enumerate(fcols):
            if "cape" in fn or "shear" in fn or "gust" in fn or "precip" in fn:
                X_tr[:, ci] = np.maximum(0.0, X_tr[:, ci] * rng.normal(1.0, 0.16, size=len(X_tr)))
            elif "dew" in fn:
                X_tr[:, ci] = X_tr[:, ci] + rng.normal(0.0, 2.2, size=len(X_tr))
    y_tr = tr_df[y_col].to_numpy(dtype=np.int32)
    X_va = va_df[fcols].to_numpy(dtype=np.float64)
    y_va = va_df[y_col].to_numpy(dtype=np.int32)
    X_te = te_df[fcols].to_numpy(dtype=np.float64)
    X_te_full = te_df[SEVERE_FEATURES].to_numpy(dtype=np.float64)
    X_va_full = va_df[SEVERE_FEATURES].to_numpy(dtype=np.float64)
    y_te = te_df[y_col].to_numpy(dtype=np.int32)

    pos_tr, pos_va, pos_te = int(y_tr.sum()), int(y_va.sum()), int(y_te.sum())
    base_rate = float(y_te.mean())

    is_sig = name.startswith("sig_")
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.02 if (is_sig or day48_noise) else 0.025,
        "num_leaves": 8 if is_sig else (12 if day48_noise else (15 if name == "tornado" else 23)),
        "max_depth": 3 if is_sig else (4 if (name == "tornado" or day48_noise) else 5),
        "min_child_samples": 140 if is_sig else (100 if day48_noise else (80 if name == "tornado" else 60)),
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.65 if is_sig else 0.75,
        "reg_alpha": 4.0 if (is_sig or day48_noise) else 2.0,
        "reg_lambda": 16.0 if (is_sig or day48_noise) else 6.0,
        "n_jobs": min(32, os.cpu_count() or 16),
        "verbose": -1,
        "random_state": 42,
    }
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=fcols)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtrain)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=650,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=45, verbose=False)],
    )

    dump = booster.dump_model()
    trees = [export_tree_exact(t["tree_structure"], idx_remap) for t in dump["tree_info"]]
    va_raw_lgb = booster.predict(X_va, raw_score=True)
    va_raw_exp = eval_trees_raw(trees, X_va_full if idx_remap is not None else X_va)
    parity_diff = float(np.max(np.abs(va_raw_lgb - va_raw_exp)))
    assert parity_diff < 1e-6, f"Tree export parity mismatch on {name}: {parity_diff}"

    # Fit Platt calibration strictly on 2024 validation set (ZERO peek at 2025!)
    cal_a, cal_b = fit_platt_calibration(va_raw_exp, y_va)

    te_raw = eval_trees_raw(trees, X_te_full if idx_remap is not None else X_te)
    te_z = np.clip(cal_a * te_raw + cal_b, -20.0, 20.0)
    ml_probs = 1.0 / (1.0 + np.exp(-te_z))
    dry_mask = te_df["max_dew_f"].to_numpy() < 46.0
    ml_probs = np.where(dry_mask, 0.0, ml_probs)

    climo_brier = float(np.mean((base_rate - y_te) ** 2))
    base_brier = float(brier_score_loss(y_te, base_te_probs))
    ml_brier = float(brier_score_loss(y_te, ml_probs))
    base_bss = 1.0 - base_brier / max(climo_brier, 1e-9)
    ml_bss = 1.0 - ml_brier / max(climo_brier, 1e-9)

    base_auc = float(roc_auc_score(y_te, base_te_probs)) if pos_te > 0 else 0.5
    ml_auc = float(roc_auc_score(y_te, ml_probs)) if pos_te > 0 else 0.5
    base_ap = float(average_precision_score(y_te, base_te_probs)) if pos_te > 0 else 0.0
    ml_ap = float(average_precision_score(y_te, ml_probs)) if pos_te > 0 else 0.0

    # Rural vs Urban Arkansas fairness audit on strictly unseen 2025 test set
    rural_mask = ~te_df["hub_id"].isin(URBAN_METRO_HUBS).to_numpy() if "hub_id" in te_df.columns else np.ones(len(te_df), dtype=bool)
    rural_auc = float(roc_auc_score(y_te[rural_mask], ml_probs[rural_mask])) if y_te[rural_mask].sum() > 0 else 0.5
    rural_brier = float(brier_score_loss(y_te[rural_mask], ml_probs[rural_mask])) if rural_mask.any() else ml_brier

    thr_list = (
        [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]
        if is_sig
        else ([0.02, 0.05, 0.10, 0.15, 0.20, 0.30] if name == "tornado" else [0.05, 0.10, 0.15, 0.20, 0.30, 0.45])
    )
    base_csi_v, _ = best_csi(y_te, base_te_probs, thr_list)
    ml_csi_v, ml_csi_t = best_csi(y_te, ml_probs, thr_list)

    promoted = bool(
        ml_brier < base_brier
        and ml_bss > 0.0
        and ml_auc > base_auc
        and ml_ap >= base_ap
    )

    print(
        f"  [{name.upper():14s}] pos(tr/va/te)={pos_tr}/{pos_va}/{pos_te} ({base_rate*100:.2f}%) | "
        f"Brier {base_brier:.5f}->{ml_brier:.5f} (BSS {base_bss:+.3f}->{ml_bss:+.3f}) | "
        f"AUC {base_auc:.3f}->{ml_auc:.3f} (rural {rural_auc:.3f}) | PR-AUC {base_ap:.3f}->{ml_ap:.3f} | "
        f"CSI {base_csi_v:.3f}->{ml_csi_v:.3f} (@{ml_csi_t*100:.0f}%) | "
        f"PROMOTED={promoted} (trees={len(trees)})",
        flush=True,
    )

    head_obj = {
        "enabled": promoted,
        "cal_scale": cal_a,
        "cal_bias": cal_b,
        "num_trees": len(trees),
        "trees": trees,
    }
    met_obj = {
        "train_pos": pos_tr,
        "val_pos": pos_va,
        "test_pos": pos_te,
        "test_base_rate": round(base_rate, 5),
        "base_brier": round(base_brier, 5),
        "ml_brier": round(ml_brier, 5),
        "rural_brier": round(rural_brier, 5),
        "base_bss": round(base_bss, 4),
        "ml_bss": round(ml_bss, 4),
        "base_auc": round(base_auc, 4),
        "ml_auc": round(ml_auc, 4),
        "rural_auc": round(rural_auc, 4),
        "base_pr_auc": round(base_ap, 4),
        "ml_pr_auc": round(ml_ap, 4),
        "base_csi": round(base_csi_v, 4),
        "ml_csi": round(ml_csi_v, 4),
        "ml_mean_pred": round(float(ml_probs.mean()), 5),
        "promoted": promoted,
    }
    return head_obj, met_obj


def main() -> None:
    t0 = time.time()
    print("=" * 88, flush=True)
    print("  Heeler Weather — Arkansas Severe Storm Probability ML Trainer (Direct S3 HRRR 3km)", flush=True)
    print("=" * 88, flush=True)
    sess = make_session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=48, pool_maxsize=64))

    df = build_training_dataset(sess)
    df = attach_sig_targets(df, sess)
    tr_df = df[df["year"] <= 2023].reset_index(drop=True)
    va_df = df[df["year"] == 2024].reset_index(drop=True)
    te_df = df[df["year"] == 2025].reset_index(drop=True)
    print(
        f"Chronological split: Train(2022-2023)={len(tr_df):,} | "
        f"Val/Calib(2024)={len(va_df):,} | UNSEEN_TEST(2025)={len(te_df):,}",
        flush=True,
    )

    base_te = baseline_physics_probs(te_df)
    print("\n--- STRICT UNSEEN 2025 ARKANSAS SEVERE HOLDOUT BENCHMARK (25-mi SPC Radius) ---", flush=True)
    heads: Dict[str, dict] = {}
    metrics_by_head: Dict[str, dict] = {}
    for name, ycol in [
        ("tornado", "y_tornado"),
        ("wind", "y_wind"),
        ("hail", "y_hail"),
        ("combined", "y_combined"),
        ("sig_tornado", "y_sig_tornado"),
        ("sig_wind", "y_sig_wind"),
        ("sig_hail", "y_sig_hail"),
    ]:
        h_obj, m_obj = train_and_gate_head(name, ycol, tr_df, va_df, te_df, base_te[name])
        heads[name] = h_obj
        metrics_by_head[name] = m_obj

    # Back up deployed v2 artifact before exporting v3
    v2_bak = ROOT / "training" / "data" / "severe_ml_v2_backup.json"
    if OUT_JSON.exists() and not v2_bak.exists():
        v2_bak.write_text(OUT_JSON.read_text())

    # Train additional holdout-gated Days 4–8 Synoptic Severe head (CSU GEFS-MLP-inspired uncertainty-regularized GBDT)
    d48_head, d48_met = train_and_gate_head(
        "day48_combined",
        "y_combined",
        tr_df,
        va_df,
        te_df,
        base_te["combined"],
        feature_cols=DAY48_SYNOPTIC_FEATURES,
        idx_remap=DAY48_FEATURE_IDX_MAP,
        day48_noise=True,
    )
    heads["day48_combined"] = d48_head
    metrics_by_head["day48_combined"] = d48_met

    any_enabled = any(h["enabled"] for h in heads.values())
    bundle = {
        "version": 3,
        "enabled": any_enabled,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Direct AWS S3 NOAA HRRR 3km + Official NOAA SPC WCM (2022–2025, Population-Debiased Zero-Lat/Lon + Days 4–8 Synoptic Head)",
        "features": SEVERE_FEATURES,
        "train_years": "2022-2023",
        "val_year": "2024",
        "test_year": "2025",
        "train_rows": len(tr_df),
        "val_rows": len(va_df),
        "test_rows": len(te_df),
        "metrics": {
            "tornado_auc": metrics_by_head["tornado"]["ml_auc"],
            "wind_auc": metrics_by_head["wind"]["ml_auc"],
            "hail_auc": metrics_by_head["hail"]["ml_auc"],
            "combined_auc": metrics_by_head["combined"]["ml_auc"],
            "sig_tornado_auc": metrics_by_head["sig_tornado"]["ml_auc"],
            "sig_wind_auc": metrics_by_head["sig_wind"]["ml_auc"],
            "sig_hail_auc": metrics_by_head["sig_hail"]["ml_auc"],
            "day48_combined_auc": metrics_by_head["day48_combined"]["ml_auc"],
            "heads": metrics_by_head,
        },
        "tornado_model": heads["tornado"],
        "wind_model": heads["wind"],
        "hail_model": heads["hail"],
        "combined_model": heads["combined"],
        "sig_tornado_model": heads["sig_tornado"],
        "sig_wind_model": heads["sig_wind"],
        "sig_hail_model": heads["sig_hail"],
        "day48_combined_model": heads["day48_combined"],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, separators=(",", ":")))
    os.replace(tmp, OUT_JSON)
    print(
        f"\nExported Arkansas Severe ML -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB, "
        f"enabled={any_enabled}, {time.time()-t0:.1f}s)",
        flush=True,
    )

    if MIRROR_DATA_DIR.exists():
        mpath = MIRROR_DATA_DIR / "severe_ml_arkansas.json"
        mtmp = mpath.with_suffix(".tmp")
        mtmp.write_text(OUT_JSON.read_text())
        os.replace(mtmp, mpath)
        print(f"Mirrored to live HEELER_DATA_DIR -> {mpath}", flush=True)


if __name__ == "__main__":
    main()
