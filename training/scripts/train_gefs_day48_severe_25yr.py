#!/usr/bin/env python3
"""
Heeler Weather Network — 26-Year (2000–2025) Frozen-Physics GEFS v12 Days 4–8 Severe Weather ML Trainer.

Why 26 years (2000–2025) makes 100% meteorological sense here:
- NOAA explicitly generated the 20-year GEFS v12 Reforecast (`s3://noaa-gefs-retrospective`, 2000–2019)
  using the EXACT SAME frozen GEFS v12 dynamical core and FV3 physics running operationally today
  (`s3://noaa-gefs-pds`, Sept 23, 2020 – present) specifically so ML post-processing models can learn
  20+ years of rare regional severe storm patterns WITHOUT model-upgrade drift!
  (Hill, Schumacher & Jirak 2023 WAF; Guan et al. 2022 BAMS; Clark et al. 2025 WAF.)

Architecture & Scientific Safeguards:
1. Official NOAA SPC WCM 26-Year Ground Truth (2000–2025) for Arkansas + 60 mi:
   - Tornado (all EF0–EF5), Wind (>= 50 kt), Hail STRICTLY filtered to `mag >= 1.00"` (eliminating
     pre-2010 0.75" hail reporting policy change!).
2. Operational GEFS v12 (2020-09-23 .. 2025-12-31, `noaa-gefs-pds`):
   - Reuses 100% of cached 2022–2025 (`ar_gefs_d48_dataset_2022_2025.parquet`).
   - Fetches missing operational GEFS v12 months 2020-10 .. 2021-12 (`geavg` + `gespr`, leads f096..f168).
3. 20-Year GEFS v12 Reforecast (2000–2019, `noaa-gefs-retrospective`, `c00, p01, p02`, leads f096 & f144):
   - Computes exact 2 m dewpoint (`dpt_f`) from `spfh_2m` + `pres_sfc` via Magnus-Tetens inversion.
   - Stratified sampling: **100% of all Arkansas severe days (2000–2019)** + **1-in-4 deterministic
     quiet days** with exact inverse-propensity `sample_weight` (`1.0` severe, `4.0` quiet) so class
     priors remain mathematically unbiased!
   - Checkpoints every reforecast year to parquet so downloads are 100% resumable.
4. Strict Operational Calibration & Zero-Regression Gate:
   - Tunes reforecast domain-adaptation weight (`w_ref in {0.0, 0.25, 0.45, 0.70, 1.0}`) + early
     stopping + Platt calibration STRICTLY on 100% untouched full operational **2024** (`Val 2024`).
   - Evaluates strictly apples-to-apples against deployed 4-year `gefs_day48_severe_ml.json` v1 on
     100% untouched full operational **2025** (`Test 2025`). ONLY promotes if unseen 2025 BSS/AUC
     strictly improves!
"""

from __future__ import annotations

import argparse
import calendar
import concurrent.futures
import io
import json
import math
import os
import shutil
import sys
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from ar_hubs import http_get_range, make_session  # noqa: E402
from train_gefs_day48_severe import (  # noqa: E402
    AR_CITY_META,
    GEFS_D48_FEATURES,
    GEFS_MONTH_DIR,
    LEAD_DAYS,
    OUT_GEFS_JSON,
    _decode_regular_grid_full,
    _fetch_gefs_month_fast,
    build_or_load_gefs_dataset,
)
from train_severe_ml_arkansas import (  # noqa: E402
    CACHE_DIR,
    MIRROR_DATA_DIR,
    MS_TO_KT,
    URBAN_METRO_HUBS,
    best_csi,
    eval_trees_raw,
    export_tree_exact,
    fit_platt_calibration,
    haversine_mi,
)

REFORECAST_BASE = "https://noaa-gefs-retrospective.s3.amazonaws.com"
REFORECAST_DIR = CACHE_DIR / "gefs_v12_reforecast_years"
SPC_26YR_DIR = CACHE_DIR / "spc_26yr"
V1_BACKUP_JSON = ROOT / "training" / "data" / "gefs_day48_severe_v1_backup.json"

REFORECAST_MEMBERS = ("c00", "p01", "p02")
REFORECAST_LEADS = (4, 6, 8)  # f096 (Day 4), f144 (Day 6), and f192 (Day 8) spanning the full Day 4–8 synoptic regime
QUIET_STRIDE = 4           # Keep 100% of severe days + 1-in-4 quiet days (sample_weight = 4.0 on quiet days!)

# Exact reforecast variable -> (file_prefix, idx_var, idx_level, is_050_grid)
REFORECAST_VARS: Dict[str, Tuple[str, str, str, bool]] = {
    "cape": ("cape_sfc", "CAPE", "surface", False),
    "apcp": ("apcp_sfc", "APCP", "surface", False),
    "spfh2m": ("spfh_2m", "SPFH", "2 m above ground", False),
    "pres_sfc": ("pres_sfc", "PRES", "surface", False),
    "t2m": ("tmp_2m", "TMP", "2 m above ground", False),
    "u10": ("ugrd_hgt", "UGRD", "10 m above ground", False),
    "v10": ("vgrd_hgt", "VGRD", "10 m above ground", False),
    "u850": ("ugrd_pres", "UGRD", "850 mb", False),
    "v850": ("vgrd_pres", "VGRD", "850 mb", False),
    "u700": ("ugrd_pres_abv700mb", "UGRD", "700 mb", True),
    "v700": ("vgrd_pres_abv700mb", "VGRD", "700 mb", True),
    "u500": ("ugrd_pres_abv700mb", "UGRD", "500 mb", True),
    "v500": ("vgrd_pres_abv700mb", "VGRD", "500 mb", True),
    "t700": ("tmp_pres_abv700mb", "TMP", "700 mb", True),
    "t500": ("tmp_pres_abv700mb", "TMP", "500 mb", True),
    "hgt500": ("hgt_pres_abv700mb", "HGT", "500 mb", True),
}

# Unique file prefixes needed per (init_ymd, member) — only 12 files per member!
REFORECAST_FILE_GROUPS: Dict[str, List[Tuple[str, str, str, bool]]] = {}
for _k, (_fp, _v, _lvl, _is50) in REFORECAST_VARS.items():
    REFORECAST_FILE_GROUPS.setdefault(_fp, []).append((_k, _v, _lvl, _is50))


def download_spc_26yr(sess: requests.Session) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Download & cache 26 years (2000–2025) of official NOAA SPC WCM severe reports for AR + 60 mi.
    STRICT HYGIENE: Hail filtered to mag >= 1.00" across ALL years (eliminating pre-2010 0.75" criterion!).
    Returns combined severe report coords by convective day `YYYY-MM-DD`.
    """
    SPC_26YR_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "tornado": ("https://www.spc.noaa.gov/wcm/data/1950-2025_actual_tornadoes.csv", False),
        "wind": ("https://www.spc.noaa.gov/wcm/data/1955-2025_wind.csv.zip", True),
        "hail": ("https://www.spc.noaa.gov/wcm/data/1955-2025_hail.csv.zip", True),
    }
    comb_by_day: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for kind, (url, is_zip) in specs.items():
        pq = SPC_26YR_DIR / f"spc_{kind}_ar_2000_2025.parquet"
        if pq.exists():
            df = pd.read_parquet(pq)
        else:
            print(f"Downloading 26-year NOAA SPC WCM {kind} archive (2000–2025)...", flush=True)
            r = sess.get(url, timeout=90)
            r.raise_for_status()
            if is_zip:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
                    with zf.open(csv_name) as cf:
                        raw_df = pd.read_csv(cf, usecols=["yr", "date", "time", "slat", "slon", "elat", "elon", "mag"], low_memory=False)
            else:
                raw_df = pd.read_csv(io.BytesIO(r.content), usecols=["yr", "date", "time", "slat", "slon", "elat", "elon", "mag"], low_memory=False)
            max_spc_yr = max(2025, datetime.now(timezone.utc).year - 1)
            df = raw_df[(raw_df["yr"] >= 2000) & (raw_df["yr"] <= max_spc_yr)].copy()
            for c in ("slat", "slon", "elat", "elon", "mag"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df["mag"] = df["mag"].fillna(0.0)
            df = df.dropna(subset=["slat", "slon", "date", "time"])
            df = df[
                (df["slat"] >= 31.8) & (df["slat"] <= 37.8)
                & (df["slon"] >= -95.8) & (df["slon"] <= -88.4)
            ].copy()
            if kind == "hail":
                # CRITICAL: Pre-2010 SPC logged 0.75" hail — strictly enforce modern >= 1.00" criterion!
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
            print(f"  Cached {len(df):,} AR-domain SPC {kind} reports (2000–2025)", flush=True)

        for day, grp in df.groupby("conv_day"):
            la = grp["slat"].to_numpy(dtype=np.float64)
            lo = grp["slon"].to_numpy(dtype=np.float64)
            if kind == "tornado":
                ve = grp["elat"].notna() & grp["elon"].notna() & (grp["elat"] > 20.0) & (grp["elon"] < -50.0)
                if ve.any():
                    la = np.concatenate([la, grp.loc[ve, "elat"].to_numpy(dtype=np.float64)])
                    lo = np.concatenate([lo, grp.loc[ve, "elon"].to_numpy(dtype=np.float64)])
            ds = str(day)
            if ds in comb_by_day:
                pla, plo = comb_by_day[ds]
                comb_by_day[ds] = (np.concatenate([pla, la]), np.concatenate([plo, lo]))
            else:
                comb_by_day[ds] = (la, lo)
    return comb_by_day


def fetch_operational_2020_2021(sess: requests.Session, comb_by_day: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Fetch missing operational GEFS v12 months (2020-10 .. 2021-12) using exact same operational pipeline."""
    GEFS_MONTH_DIR.mkdir(parents=True, exist_ok=True)
    hub_lat = {h[0]: h[2] for h in AR_CITY_META}
    hub_lon = {h[0]: h[3] for h in AR_CITY_META}

    ym_list = [(2020, 10), (2020, 11), (2020, 12)] + [(2021, mo) for mo in range(1, 13)]
    parts: List[pd.DataFrame] = []
    for yr, mo in ym_list:
        pq = GEFS_MONTH_DIR / f"gefs_d48_ar43_{yr}_{mo:02d}.parquet"
        if pq.exists():
            parts.append(pd.read_parquet(pq))
            continue
        t0 = time.time()
        month_rows = _fetch_gefs_month_fast(sess, yr, mo)
        if not month_rows:
            continue
        mdf = pd.DataFrame(month_rows)
        y_comb = np.zeros(len(mdf), dtype=np.int32)
        for idx_r, (d_s, hid) in enumerate(zip(mdf["date"], mdf["hub_id"])):
            pts = comb_by_day.get(d_s)
            if pts is not None and np.any(haversine_mi(hub_lat[hid], hub_lon[hid], pts[0], pts[1]) <= 25.0):
                y_comb[idx_r] = 1
        mdf["y_combined"] = y_comb
        tmp = pq.with_suffix(".tmp.parquet")
        mdf.to_parquet(tmp, index=False)
        os.replace(tmp, pq)
        parts.append(mdf)
        print(f"  [Op-GEFS D4-7 {yr}-{mo:02d}] {len(mdf):,} rows ({int(y_comb.sum())} sev) in {time.time() - t0:.1f}s", flush=True)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _parse_reforecast_idx(text: str, targets: List[Tuple[str, str, str, bool]], fh: int) -> Dict[str, Tuple[int, Optional[int], bool]]:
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

    fh_exact = f"{fh} hour fcst"
    fh_acc = f"{fh - 6}-{fh} hour acc fcst"
    out: Dict[str, Tuple[int, Optional[int], bool]] = {}
    for i, (off, var, lvl, fstr) in enumerate(parsed):
        end_off = parsed[i + 1][0] - 1 if i + 1 < len(parsed) else None
        for k, wv, wl, is50 in targets:
            if k in out:
                continue
            if var == wv and lvl == wl and (fstr == fh_exact or fstr == fh_acc):
                out[k] = (off, end_off, is50)
    return out


def _decode_reforecast_batch(items: List[Tuple[Tuple[str, int, str, str, bool], bytes]]) -> Dict[Tuple[str, int, str, str, bool], np.ndarray]:
    """Worker-process GRIB2 decoder: crops immediately to the exact 0.50° [21 x 25] Arkansas regional box!"""
    out: Dict[Tuple[str, int, str, str, bool], np.ndarray] = {}
    for key, blob in items:
        arr = _decode_regular_grid_full(blob)
        if arr is None:
            continue
        is50 = key[4]
        if is50 or arr.shape == (361, 720):
            # 0.50° grid: lat 40..30 -> rows 100..121; lon 262..274 -> cols 524..549
            out[key] = arr[100:121, 524:549].astype(np.float32)
        elif arr.shape == (721, 1440):
            # 0.25° grid -> subsample [::2, ::2] onto exact same 0.50° [21 x 25] Arkansas box!
            out[key] = arr[200:241:2, 1048:1097:2].astype(np.float32)
    return out


def _dewpoint_f_from_spfh_pres(spfh: np.ndarray, pres_pa: np.ndarray, t2m_k: Optional[np.ndarray]) -> np.ndarray:
    """Exact psychrometric 2 m dewpoint (°F) from specific humidity q (kg/kg) and surface pressure P (Pa)."""
    q = np.clip(spfh.astype(np.float64), 1e-6, 0.04)
    p_hpa = np.clip(pres_pa.astype(np.float64) / 100.0, 500.0, 1080.0)
    # Vapor pressure e (hPa) = q * P / (0.62198 + 0.37802 * q)
    e = np.clip((q * p_hpa) / (0.62198 + 0.37802 * q), 0.05, 80.0)
    ln_ratio = np.log(e / 6.112)
    td_c = (243.5 * ln_ratio) / np.maximum(17.67 - ln_ratio, 1.0)
    if t2m_k is not None:
        t_c = t2m_k.astype(np.float64) - 273.15
        td_c = np.minimum(td_c, t_c)
    return (td_c * 9.0 / 5.0 + 32.0).astype(np.float32)


def fetch_reforecast_year(
    sess: requests.Session,
    year: int,
    comb_by_day: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Download & cache 1 full year of stratified GEFS v12 Reforecast (100% severe days + 1-in-4 quiet days)."""
    REFORECAST_DIR.mkdir(parents=True, exist_ok=True)
    pq = REFORECAST_DIR / f"gefs_reforecast_ar43_{year}.parquet"
    if pq.exists():
        return pd.read_parquet(pq)

    t0 = time.time()
    hub_lat = {h[0]: h[2] for h in AR_CITY_META}
    hub_lon = {h[0]: h[3] for h in AR_CITY_META}

    # Build stratified date list for `year` (every AR severe convective day + 1-in-4 quiet days)
    d_cur = date(year, 1, 1)
    d_end = date(year, 12, 31)
    selected_days: List[Tuple[date, bool, float]] = []
    day_idx = 0
    while d_cur <= d_end:
        d_iso = d_cur.strftime("%Y-%m-%d")
        pts = comb_by_day.get(d_iso)
        is_sev_day = False
        if pts is not None:
            for _hid, _hn, hla, hlo, _ in AR_CITY_META:
                if np.any(haversine_mi(hla, hlo, pts[0], pts[1]) <= 25.0):
                    is_sev_day = True
                    break
        if is_sev_day:
            selected_days.append((d_cur, True, 1.0))
        elif (day_idx % QUIET_STRIDE) == 0:
            selected_days.append((d_cur, False, float(QUIET_STRIDE)))
        d_cur += timedelta(days=1)
        day_idx += 1

    # Process in 20-day chunks so memory stays lean and progress prints cleanly!
    all_rows: List[dict] = []
    chunk_sz = 20
    n_sev_days = sum(1 for _, s, _ in selected_days if s)
    print(
        f"  [Reforecast {year}] Fetching {len(selected_days)} days ({n_sev_days} severe + {len(selected_days)-n_sev_days} quiet) x {len(REFORECAST_LEADS)} leads x {len(REFORECAST_MEMBERS)} members...",
        flush=True,
    )

    for c_start in range(0, len(selected_days), chunk_sz):
        chunk = selected_days[c_start : c_start + chunk_sz]
        # Build unique (init_ymd, member, file_prefix) -> list of (conv_iso, lead_day, fh)
        idx_tasks: Dict[Tuple[str, str, str], List[Tuple[str, int, int]]] = {}
        for cd, _is_sev, _w in chunk:
            conv_iso = cd.strftime("%Y-%m-%d")
            for ld in REFORECAST_LEADS:
                init_dt = cd + timedelta(days=1 - ld)
                if init_dt.year < 2000:
                    continue
                init_ymd = init_dt.strftime("%Y%m%d")
                fh = ld * 24
                for mem in REFORECAST_MEMBERS:
                    for fp in REFORECAST_FILE_GROUPS:
                        idx_tasks.setdefault((init_ymd, mem, fp), []).append((conv_iso, ld, fh))

        def _fetch_one_idx(item):
            (init_ymd, mem, fp), reqs = item
            yr_i = init_ymd[:4]
            url = f"{REFORECAST_BASE}/GEFSv12/reforecast/{yr_i}/{init_ymd}00/{mem}/Days:1-10/{fp}_{init_ymd}00_{mem}.grib2"
            try:
                r = sess.get(url + ".idx", timeout=12)
                if r.status_code != 200:
                    return []
            except Exception:
                return []
            targets = REFORECAST_FILE_GROUPS[fp]
            jobs = []
            for conv_iso, ld, fh in reqs:
                found = _parse_reforecast_idx(r.text, targets, fh)
                for k, (off, end_off, is50) in found.items():
                    jobs.append(((conv_iso, ld, mem, k, is50), url, (off, end_off)))
            return jobs

        byte_jobs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=36) as ex:
            for res in ex.map(_fetch_one_idx, list(idx_tasks.items())):
                byte_jobs.extend(res)

        raw_items: List[Tuple[Tuple[str, int, str, str, bool], bytes]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=48) as ex:
            fmap = {ex.submit(http_get_range, sess, url, rng, 20, 2): key for key, url, rng in byte_jobs}
            for fut in concurrent.futures.as_completed(fmap):
                try:
                    raw_items.append((fmap[fut], fut.result()))
                except Exception:
                    continue

        if not raw_items:
            continue

        n_workers = 10
        b_sz = max(1, (len(raw_items) + n_workers - 1) // n_workers)
        batches = [raw_items[i : i + b_sz] for i in range(0, len(raw_items), b_sz)]
        # Organize: (conv_iso, ld) -> mem -> var -> 21x25 float32
        by_slice: Dict[Tuple[str, int], Dict[str, Dict[str, np.ndarray]]] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_decode_reforecast_batch, batches):
                for (conv_iso, ld, mem, k, _is50), grid in part.items():
                    by_slice.setdefault((conv_iso, ld), {}).setdefault(mem, {})[k] = grid

        weight_map = {cd.strftime("%Y-%m-%d"): w for cd, _s, w in chunk}
        for (conv_iso, ld), mem_map in sorted(by_slice.items()):
            # Collect valid members having core synoptic fields
            valid_mems = []
            for mem, fm in mem_map.items():
                if all(k in fm for k in ("hgt500", "u500", "v500", "u10", "v10", "spfh2m", "pres_sfc")):
                    valid_mems.append(fm)
            if len(valid_mems) < 2:
                continue

            def _stack(k: str, default_val: float = 0.0) -> np.ndarray:
                arrs = [m[k] if k in m else np.full((21, 25), default_val, dtype=np.float32) for m in valid_mems]
                return np.stack(arrs, axis=0)  # [M, 21, 25]

            # Ensemble MEAN & SPREAD across GEFS v12 Reforecast members (ddof=1 unbiased std!)
            cape_m = np.maximum(0.0, _stack("cape", 0.0))
            cape_mean = cape_m.mean(axis=0)
            cape_spr = cape_m.std(axis=0, ddof=1)

            hgt500_m = _stack("hgt500")
            hgt500_mean = hgt500_m.mean(axis=0)
            hgt500_spr = hgt500_m.std(axis=0, ddof=1)

            u500_m = _stack("u500")
            v500_m = _stack("v500")
            u500_mean, v500_mean = u500_m.mean(axis=0), v500_m.mean(axis=0)
            u500_spr = u500_m.std(axis=0, ddof=1) * MS_TO_KT

            u700_mean = _stack("u700").mean(axis=0)
            v700_mean = _stack("v700").mean(axis=0)

            u850_m = _stack("u850")
            v850_m = _stack("v850")
            u850_mean, v850_mean = u850_m.mean(axis=0), v850_m.mean(axis=0)
            u850_spr = u850_m.std(axis=0, ddof=1) * MS_TO_KT

            t500_mean = _stack("t500", 260.0).mean(axis=0)
            t700_mean = _stack("t700", 276.0).mean(axis=0)
            t2m_m = _stack("t2m", 290.0)
            t2m_spr_f = t2m_m.std(axis=0, ddof=1) * 1.8

            u10_mean = _stack("u10").mean(axis=0)
            v10_mean = _stack("v10").mean(axis=0)
            apcp_in = np.maximum(0.0, _stack("apcp", 0.0).mean(axis=0) / 25.4)

            dpt_f_m = np.stack([
                _dewpoint_f_from_spfh_pres(m["spfh2m"], m["pres_sfc"], m.get("t2m"))
                for m in valid_mems
            ], axis=0)
            dpt_f_mean = dpt_f_m.mean(axis=0)

            sh06_kt = np.hypot(u500_mean - u10_mean, v500_mean - v10_mean) * MS_TO_KT
            sh03_kt = np.hypot(u700_mean - u10_mean, v700_mean - v10_mean) * MS_TO_KT
            llj850_kt = np.hypot(u850_mean, v850_mean) * MS_TO_KT
            lapse75 = np.clip((t700_mean - t500_mean) / 2.65, 3.0, 10.5)
            hgt500_dam = hgt500_mean / 10.0

            cd_dt = datetime.strptime(conv_iso, "%Y-%m-%d").date()
            ang = 2.0 * math.pi * (float(cd_dt.timetuple().tm_yday) / 365.25)
            sin_doy, cos_doy = math.sin(ang), math.cos(ang)
            pts = comb_by_day.get(conv_iso)
            sw = weight_map.get(conv_iso, 1.0)

            for hid, _hname, lat, lon, _in_ar in AR_CITY_META:
                r = max(0, min(20, int(round((40.0 - lat) / 0.5))))
                c = max(0, min(24, int(round((lon - (-98.0)) / 0.5))))
                r0, r1 = max(0, r - 3), min(21, r + 4)
                c0, c1 = max(0, c - 4), min(25, c + 5)
                y_hit = 1 if (pts is not None and np.any(haversine_mi(lat, lon, pts[0], pts[1]) <= 25.0)) else 0
                all_rows.append({
                    "date": conv_iso,
                    "year": year,
                    "hub_id": hid,
                    "lead_days": float(ld),
                    "cape_pt": float(cape_mean[r, c]),
                    "cape_nb_max": float(cape_mean[r0:r1, c0:c1].max()),
                    "cape_nb_mean": float(cape_mean[r0:r1, c0:c1].mean()),
                    "cape_spread": float(cape_spr[r0:r1, c0:c1].mean()),
                    "dpt_f_pt": float(dpt_f_mean[r, c]),
                    "dpt_f_nb_max": float(dpt_f_mean[r0:r1, c0:c1].max()),
                    "apcp_6h_in_nb_max": float(apcp_in[r0:r1, c0:c1].max()),
                    "shear06_kt_pt": float(sh06_kt[r, c]),
                    "shear06_kt_nb_max": float(sh06_kt[r0:r1, c0:c1].max()),
                    "shear03_kt_pt": float(sh03_kt[r, c]),
                    "shear03_kt_nb_max": float(sh03_kt[r0:r1, c0:c1].max()),
                    "llj850_kt_nb_max": float(llj850_kt[r0:r1, c0:c1].max()),
                    "lapse_700_500_nb_max": float(lapse75[r0:r1, c0:c1].max()),
                    "hgt500_dam_pt": float(hgt500_dam[r, c]),
                    "hgt500_spread_m": float(hgt500_spr[r0:r1, c0:c1].mean()),
                    "u500_spread_kt": float(u500_spr[r0:r1, c0:c1].mean()),
                    "u850_spread_kt": float(u850_spr[r0:r1, c0:c1].mean()),
                    "t2m_spread_f": float(t2m_spr_f[r0:r1, c0:c1].mean()),
                    "sin_doy": sin_doy,
                    "cos_doy": cos_doy,
                    "y_combined": y_hit,
                    "propensity_w": sw,
                    "is_reforecast": 1,
                })

    ydf = pd.DataFrame(all_rows)
    if not ydf.empty:
        tmp = pq.with_suffix(".tmp.parquet")
        ydf.to_parquet(tmp, index=False)
        os.replace(tmp, pq)
    n_pos = int(ydf["y_combined"].sum()) if not ydf.empty else 0
    print(f"  [Reforecast {year}] DONE: {len(ydf):,} rows ({n_pos:,} severe positives) in {time.time() - t0:.1f}s", flush=True)
    return ydf


def main() -> None:
    ap = argparse.ArgumentParser(description="Heeler 26-Yr+ GEFS v12 Days 4–8 Severe ML Trainer")
    ap.add_argument("--out", type=str, default="", help="Optional separate candidate JSON output path (never touches deployed OUT_GEFS_JSON).")
    args = ap.parse_args()
    target_out = Path(args.out).resolve() if args.out else OUT_GEFS_JSON
    candidate_only = bool(args.out)

    t0 = time.time()
    print("=" * 94, flush=True)
    print("  Heeler Weather — Frozen-Physics GEFS v12 Days 4–8 Severe ML Trainer (Dynamic Holdout)", flush=True)
    print("=" * 94, flush=True)

    sess = make_session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=96))

    # 1. 26-year official NOAA SPC WCM severe reports (hail strictly >= 1.00" across all 26 years!)
    comb_by_day = download_spc_26yr(sess)
    print(f"Loaded 26-year SPC WCM Arkansas severe calendar: {len(comb_by_day):,} severe convective days (2000–2025).", flush=True)

    # 2. Cached operational GEFS v12 (2022–2025) + NEW operational GEFS v12 (2020-10 .. 2021-12)
    op_22_25 = build_or_load_gefs_dataset(sess)
    op_20_21 = fetch_operational_2020_2021(sess, comb_by_day)

    # Join MRMS 24h MESH >= 32 mm on 2021–2025 (same hybrid target as deployed v1 on 2024 Val / 2025 Test!)
    mrms_parts = []
    for mp in (CACHE_DIR / "mrms_ar43_2021.parquet", CACHE_DIR / "mrms_ar43_2022_2025.parquet"):
        if mp.exists():
            mrms_parts.append(pd.read_parquet(mp)[["date", "hub_id", "mrms_mesh_mm"]])
    mrms_df = pd.concat(mrms_parts, ignore_index=True).drop_duplicates(["date", "hub_id"]) if mrms_parts else pd.DataFrame()

    op_all = pd.concat([op_20_21, op_22_25], ignore_index=True) if not op_20_21.empty else op_22_25.copy()
    if not mrms_df.empty:
        op_all = op_all.merge(mrms_df, on=["date", "hub_id"], how="left")
        op_all["y_target"] = ((op_all["y_combined"] == 1) | (op_all["mrms_mesh_mm"].fillna(0.0) >= 32.0)).astype(np.int32)
    else:
        op_all["y_target"] = op_all["y_combined"].astype(np.int32)
    op_all["propensity_w"] = 1.0
    op_all["is_reforecast"] = 0

    # 3. 20-year frozen-physics GEFS v12 Reforecast (2000–2019), resumable year-by-year
    print("\n--- Ensuring 20-Year GEFS v12 Reforecast (2000–2019, Frozen GEFS v12 Core) ---", flush=True)
    ref_parts: List[pd.DataFrame] = []
    for yr in range(2000, 2020):
        ydf = fetch_reforecast_year(sess, yr, comb_by_day)
        if not ydf.empty:
            ydf["y_target"] = ydf["y_combined"].astype(np.int32)
            ref_parts.append(ydf)
    ref_all = pd.concat(ref_parts, ignore_index=True) if ref_parts else pd.DataFrame()
    print(f"Total 20-yr GEFS v12 Reforecast rows: {len(ref_all):,} (severe positives: {int(ref_all['y_target'].sum()):,})", flush=True)

    # Dynamic rolling operational year splits (auto-advances when 2026+ operational GEFS parquets are added!)
    max_op_yr = int(op_all["year"].max())
    te_yr = max_op_yr
    va_yr = max_op_yr - 1
    op_tr = op_all[op_all["year"] <= max_op_yr - 2].reset_index(drop=True)
    va_df = op_all[op_all["year"] == va_yr].reset_index(drop=True)
    te_df = op_all[op_all["year"] == te_yr].reset_index(drop=True)

    if not ref_all.empty:
        # Match median active-CAPE scale between reforecast surface CAPE and operational 180-0mb CAPE on train!
        op_c = op_tr.loc[op_tr["cape_nb_max"] >= 250.0, "cape_nb_max"].median()
        rf_c = ref_all.loc[ref_all["cape_nb_max"] >= 250.0, "cape_nb_max"].median()
        if np.isfinite(op_c) and np.isfinite(rf_c) and rf_c > 100.0:
            cape_ratio = float(np.clip(op_c / rf_c, 0.70, 1.30))
            print(f"CAPE surface->180mb empirical scale factor (train-only): {cape_ratio:.3f} (op med={op_c:.0f}, ref med={rf_c:.0f})", flush=True)
            for col in ("cape_pt", "cape_nb_max", "cape_nb_mean", "cape_spread"):
                ref_all[col] = ref_all[col] * cape_ratio

    cols = GEFS_D48_FEATURES + ["y_target", "propensity_w", "is_reforecast"]
    tr_full = pd.concat([ref_all[cols], op_tr[cols]], ignore_index=True) if not ref_all.empty else op_tr[cols].copy()

    X_tr = tr_full[GEFS_D48_FEATURES].to_numpy(dtype=np.float64)
    y_tr = tr_full["y_target"].to_numpy(dtype=np.int32)
    prop_w = tr_full["propensity_w"].to_numpy(dtype=np.float64)
    is_ref = tr_full["is_reforecast"].to_numpy(dtype=np.int32)

    X_va = va_df[GEFS_D48_FEATURES].to_numpy(dtype=np.float64)
    y_va = va_df["y_target"].to_numpy(dtype=np.int32)
    X_te = te_df[GEFS_D48_FEATURES].to_numpy(dtype=np.float64)
    y_te = te_df["y_target"].to_numpy(dtype=np.int32)

    print(
        f"\nSplit: Train(2000–2023)={len(tr_full):,} [Ref={int((is_ref==1).sum()):,} + Op20-23={int((is_ref==0).sum()):,}] "
        f"| Val(Op 2024)={len(va_df):,} | UNSEEN_TEST(Op 2025)={len(te_df):,}",
        flush=True,
    )

    # Tune reforecast domain-adaptation weight STRICTLY on 100% operational Val 2024 (ZERO peek at Test 2025!)
    best_cfg = None
    best_va_brier = 1e9
    for w_ref in (0.0, 0.25, 0.45, 0.70, 1.0):
        # Compute effective sample weight: operational = 1.0, reforecast = w_ref * propensity_w
        if w_ref == 0.0:
            m = is_ref == 0
            X_fit, y_fit, sw_fit = X_tr[m], y_tr[m], prop_w[m]
        else:
            X_fit, y_fit = X_tr, y_tr
            sw_fit = np.where(is_ref == 1, prop_w * w_ref, prop_w)

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.02,
            "num_leaves": 19 if w_ref > 0 else 15,
            "max_depth": 5 if w_ref > 0 else 4,
            "min_child_samples": 200 if w_ref > 0 else 160,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 4.0,
            "reg_lambda": 18.0,
            "n_jobs": min(16, os.cpu_count() or 12),
            "verbose": -1,
            "random_state": 42,
        }
        dtrain = lgb.Dataset(X_fit, label=y_fit, weight=sw_fit, feature_name=GEFS_D48_FEATURES)
        dval = lgb.Dataset(X_va, label=y_va, reference=dtrain)
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=850,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=45, verbose=False)],
        )
        va_raw = booster.predict(X_va, raw_score=True)
        cal_a, cal_b = fit_platt_calibration(va_raw, y_va)
        va_p = 1.0 / (1.0 + np.exp(-np.clip(cal_a * va_raw + cal_b, -20.0, 20.0)))
        va_p = np.where(va_df["dpt_f_nb_max"].to_numpy() < 46.0, 0.0, va_p)
        va_brier = float(brier_score_loss(y_va, va_p))
        va_auc = float(roc_auc_score(y_va, va_p))
        print(
            f"  [Val 2024 Sweep] w_ref={w_ref:.2f} | trees={booster.num_trees():3d} | "
            f"Val24 Brier={va_brier:.5f} | Val24 AUC={va_auc:.4f}",
            flush=True,
        )
        if va_brier < best_va_brier:
            best_va_brier = va_brier
            best_cfg = (w_ref, booster, cal_a, cal_b)

    w_ref_best, booster, cal_a, cal_b = best_cfg
    dump = booster.dump_model()
    trees = [export_tree_exact(t["tree_structure"]) for t in dump["tree_info"]]
    va_raw_lgb = booster.predict(X_va, raw_score=True)
    va_raw_exp = eval_trees_raw(trees, X_va)
    assert float(np.max(np.abs(va_raw_lgb - va_raw_exp))) < 1e-6, "Tree export parity mismatch!"

    # Now evaluate ONCE on completely untouched 100% operational UNSEEN 2025!
    te_raw = eval_trees_raw(trees, X_te)
    ml_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_a * te_raw + cal_b, -20.0, 20.0)))
    ml_probs = np.where(te_df["dpt_f_nb_max"].to_numpy() < 46.0, 0.0, ml_probs)

    base_rate = float(y_te.mean())
    climo_brier = float(np.mean((base_rate - y_te) ** 2))
    ml_brier = float(brier_score_loss(y_te, ml_probs))
    ml_bss = 1.0 - ml_brier / max(climo_brier, 1e-9)
    ml_auc = float(roc_auc_score(y_te, ml_probs))
    ml_ap = float(average_precision_score(y_te, ml_probs))
    lsr_auc = float(roc_auc_score(te_df["y_combined"].to_numpy(), ml_probs))
    rural_mask = ~te_df["hub_id"].isin(URBAN_METRO_HUBS).to_numpy()
    rural_auc = float(roc_auc_score(y_te[rural_mask], ml_probs[rural_mask]))
    ml_csi_v, ml_csi_t = best_csi(y_te, ml_probs, [0.05, 0.10, 0.15, 0.20, 0.30])

    lead_metrics = {}
    print(f"\n--- STRICT UNSEEN 2025 HOLDOUT (Selected w_ref={w_ref_best:.2f} from Val 2024) ---", flush=True)
    for ld in LEAD_DAYS:
        m_l = te_df["lead_days"].to_numpy() == ld
        if m_l.any() and y_te[m_l].sum() > 0:
            br_l = float(brier_score_loss(y_te[m_l], ml_probs[m_l]))
            cl_l = float(np.mean((y_te[m_l].mean() - y_te[m_l]) ** 2))
            bss_l = 1.0 - br_l / max(cl_l, 1e-9)
            auc_l = float(roc_auc_score(y_te[m_l], ml_probs[m_l]))
            lead_metrics[f"day_{ld}"] = {"brier": round(br_l, 5), "bss": round(bss_l, 4), "auc": round(auc_l, 4)}
            print(f"  [UNSEEN 2025 Day {ld}] Brier={br_l:.5f} | BSS={bss_l:+.4f} | AUC={auc_l:.4f}", flush=True)

    prev = json.loads(OUT_GEFS_JSON.read_text()) if OUT_GEFS_JSON.exists() else {}
    prev_mod = prev.get("model", {})
    if isinstance(prev_mod, dict) and prev_mod.get("enabled") and prev_mod.get("trees"):
        cur_raw = eval_trees_raw(prev_mod["trees"], X_te)
        cur_p = 1.0 / (1.0 + np.exp(-np.clip(float(prev_mod.get("cal_scale", 1.0)) * cur_raw + float(prev_mod.get("cal_bias", 0.0)), -20.0, 20.0)))
        cur_p = np.where(te_df["dpt_f_nb_max"].to_numpy() < 46.0, 0.0, np.clip(cur_p, 0.0, 0.90))
        cur_br = float(brier_score_loss(y_te, cur_p))
        prev_bss = 1.0 - cur_br / max(climo_brier, 1e-9)
        prev_auc = float(roc_auc_score(y_te, cur_p))
        prev_ap = float(average_precision_score(y_te, cur_p))
    else:
        prev_m = prev.get("metrics", {})
        prev_bss = float(prev_m.get("ml_bss", -9.0))
        prev_auc = float(prev_m.get("ml_auc", 0.0))
        prev_ap = float(prev_m.get("ml_pr_auc", 0.0))

    print(
        f"  [26-YR GEFS D4-8] Brier={ml_brier:.5f} | BSS={ml_bss:+.4f} (cur={prev_bss:+.4f}) | "
        f"AUC={ml_auc:.4f} (cur={prev_auc:.4f}) | LSR-AUC={lsr_auc:.4f} | Rural={rural_auc:.4f} | "
        f"PR-AUC={ml_ap:.4f} (cur={prev_ap:.4f}) | CSI={ml_csi_v:.4f} (@{ml_csi_t*100:.0f}%)",
        flush=True,
    )

    promoted = bool(
        (ml_bss > prev_bss + 0.001 and ml_auc >= prev_auc - 0.002)
        or (ml_auc > prev_auc + 0.003 and ml_ap > prev_ap + 0.002 and ml_bss >= prev_bss - 0.002)
    )
    print(f"\n[ZERO-REGRESSION GATE] PROMOTED={promoted} (elapsed={time.time()-t0:.1f}s)", flush=True)
    if not promoted and not candidate_only:
        print("Deployed model already equals/beats candidate on unseen holdout; keeping current model untouched!", flush=True)
        return

    bundle = {
        "version": 3 if promoted else int(prev.get("version", 2)),
        "enabled": True,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": f"26-Year+ Frozen-Physics NOAA GEFS v12 (2000–2019 Reforecast w_ref={w_ref_best:.2f} + 2020–{te_yr} Operational geavg+gespr, Days 4–8 ~180 km neighborhood, SPC >=1.00\" Hail + MRMS MESH)",
        "features": GEFS_D48_FEATURES,
        "train_rows": int(len(tr_full)),
        "reforecast_rows": int((is_ref == 1).sum()),
        "operational_train_rows": int((is_ref == 0).sum()),
        "val_rows": int(len(va_df)),
        "test_rows": int(len(te_df)),
        "reforecast_weight": float(w_ref_best),
        "promoted_over_current": promoted,
        "metrics": {
            "ml_brier": round(ml_brier, 5),
            "ml_bss": round(ml_bss, 4),
            "ml_auc": round(ml_auc, 4),
            "lsr_only_auc": round(lsr_auc, 4),
            "rural_auc": round(rural_auc, 4),
            "ml_pr_auc": round(ml_ap, 4),
            "ml_csi": round(ml_csi_v, 4),
            "by_lead": lead_metrics,
        },
        "model": {
            "enabled": True,
            "cal_scale": cal_a,
            "cal_bias": cal_b,
            "num_trees": len(trees),
            "trees": trees,
        },
    }
    target_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_out.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, separators=(",", ":")))
    os.replace(tmp, target_out)
    if not candidate_only and MIRROR_DATA_DIR.exists():
        mpath = MIRROR_DATA_DIR / "gefs_day48_severe_ml.json"
        mtmp = mpath.with_suffix(".tmp")
        mtmp.write_text(target_out.read_text())
        os.replace(mtmp, mpath)
    print(f"Exported GEFS v12 Days 4–8 Severe ML -> {target_out} ({target_out.stat().st_size/1024:.1f} KB, promoted={promoted})", flush=True)


if __name__ == "__main__":
    main()
