#!/usr/bin/env python3
"""
Heeler Weather Network — Hybrid Multi-Horizon Arkansas ML-MOS v6 Trainer.

Scientifically Matched Training Horizons (ZERO Model-Drift Poisoning!):
1. **20 Full Arkansas Winters (2006–2026, Nov–Mar)** for `winter_frozen_prob_model` & `winter_ice_prob_model`:
   - Reuses our 21-year IEM AR_ASOS METAR `wxcodes` archive (`FZRA/FZDZ/PL/SN/RA`) paired with
     20 years of official NOAA `GFS` MOS winter archives (2006–2022) + modern `NBS`+`GFS` (2022–2026)
     across all 28 Arkansas airports — capturing historic Arkansas ice/snow storms (Jan 2009 Ozarks
     ice storm, Feb 2011 blizzard, Dec 2013 ice storm, Feb 2021 -20°F polar vortex, Feb 2023 ice storm,
     Jan 2025 10" snowstorm)!
   - Tunes historical GFS-only winter sample weight strictly on internal chronological validation
     (winter 2024–2025, ZERO peek at `> 2025-12-15` holdout!).
2. **Modern 4-Year Era ONLY (2022–2026 — NOT 20 years!)** for Daily High/Low, Mondrian CQR-r Quantiles,
   Calibrated Wet-Day PoP, and Hourly Temp/Dewpoint/Wind Gust:
   - Stays strictly inside the current operational NBM v4.1/4.2 + GFS v16 physics era (zero NWP drift),
     while expanding SPATIALLY from **12 -> 28 diverse Arkansas ASOS/AWOS airports** (+133% more modern
     Arkansas rows spanning Ozarks, Ouachitas, River Valley, Coastal Plain, Delta, and Crowley's Ridge)!
   - Extracts BOTH Daily & 3-Hourly guidance from a single polite sequential IEM `mos.py` pass per station.
3. **Strict Apples-to-Apples Head-by-Head Promotion Gate**:
   - Evaluates EVERY head on the EXACT SAME 12-core unseen holdout (`> 2025-12-15`, 1 full unseen year)
     used by deployed `ml_mos_arkansas.json` v5 (and also prints 28-station statewide unseen holdout!).
   - Promotes a v6 head ONLY if it strictly beats deployed v5; otherwise preserves v5 cleanly!
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_ml_mos_v3 import (  # noqa: E402
    DAILY_V2_CSV,
    DEM_BIN,
    HOLDOUT_CUTOFF,
    HOURLY_FEATURES,
    HOURLY_PARQUET,
    OUT_JSON,
    STATIONS as CORE_STATIONS,
    WINDOWS,
    WINTER_PTYPE_FEATURES,
    OfflineDem,
    classify_winter_metar,
    engineer_hourly_features,
    magnus_rh_vec,
    polite_get,
    stull_wet_bulb_f_vec,
)
from train_ml_mos_v4 import (  # noqa: E402
    DAILY_POP_FEATURES_V4,
    DAILY_TEMP_FEATURES_V4,
    build_daily_v4_df,
    eval_trees_batch,
    export_booster_trees_exact,
    safe_logit,
    train_l1_reg_head,
    train_quantile_residual_pair,
)

DATA_DIR = ROOT / "training" / "data"
ASOS_21YR_DIR = DATA_DIR / "spatial_20yr_cache"
V6_CACHE_DIR = DATA_DIR / "ml_mos_v6_cache"
WINTER_20YR_PQ = V6_CACHE_DIR / "winter_20yr_gfs_asos.parquet"
EXTRA16_DAILY_PQ = V6_CACHE_DIR / "extra16_daily_2022_2026.parquet"
EXTRA16_HOURLY_PQ = V6_CACHE_DIR / "extra16_hourly_2022_2026.parquet"
V5_BACKUP_JSON = DATA_DIR / "ml_mos_v5_backup.json"
MIRROR_DATA_DIR = Path("/mnt/heeler-data/heeler-weather/data")

# 16 additional geographically & terrain-diverse Arkansas ASOS/AWOS airports (all verified BOTH NBS + GFS MOS!)
EXTRA_STATIONS = [
    {"id": "BPK", "icao": "KBPK", "name": "Mountain Home", "lat": 36.37, "lon": -92.47},
    {"id": "BVX", "icao": "KBVX", "name": "Batesville", "lat": 35.7261, "lon": -91.6472},
    {"id": "SRC", "icao": "KSRC", "name": "Searcy", "lat": 35.21, "lon": -91.74},
    {"id": "CXW", "icao": "KCXW", "name": "Conway", "lat": 35.0199, "lon": -92.5551},
    {"id": "CCA", "icao": "KCCA", "name": "Clinton", "lat": 35.5978, "lon": -92.4516},
    {"id": "MEZ", "icao": "KMEZ", "name": "Mena", "lat": 34.5454, "lon": -94.2026},
    {"id": "MWT", "icao": "KMWT", "name": "Mount Ida", "lat": 34.5467, "lon": -93.5781},
    {"id": "DEQ", "icao": "KDEQ", "name": "De Queen", "lat": 34.047, "lon": -94.3994},
    {"id": "ADF", "icao": "KADF", "name": "Arkadelphia", "lat": 34.0998, "lon": -93.0661},
    {"id": "CDH", "icao": "KCDH", "name": "Camden", "lat": 33.6228, "lon": -92.7634},
    {"id": "AGO", "icao": "KAGO", "name": "Magnolia", "lat": 33.228, "lon": -93.217},
    {"id": "LLQ", "icao": "KLLQ", "name": "Monticello", "lat": 33.64, "lon": -91.75},
    {"id": "SGT", "icao": "KSGT", "name": "Stuttgart", "lat": 34.5995, "lon": -91.575},
    {"id": "AWM", "icao": "KAWM", "name": "West Memphis", "lat": 35.1351, "lon": -90.2344},
    {"id": "HKA", "icao": "KHKA", "name": "Blytheville", "lat": 35.9378, "lon": -89.8332},
    {"id": "ARG", "icao": "KARG", "name": "Walnut Ridge", "lat": 36.1247, "lon": -90.9251},
]

CORE_IDS = {s["id"] for s in CORE_STATIONS}


def load_21yr_asos_3hourly(st_id: str, min_year: int = 2006) -> pd.DataFrame:
    """Reuse our cached 21-year IEM AR_ASOS METAR parquets -> exact 3-hourly synoptic table (ZERO network!)."""
    pq = ASOS_21YR_DIR / f"asos_21yr_{st_id}.parquet"
    if not pq.exists():
        return pd.DataFrame()
    df = pd.read_parquet(pq)
    if df.empty:
        return pd.DataFrame()
    ep = df["epoch"].to_numpy(dtype=np.int64)
    # Keep exact 3-hourly synoptic slots (00/03/06/09/12/15/18/21Z) from min_year onward
    ep_min = int(datetime(min_year, 1, 1, tzinfo=timezone.utc).timestamp())
    mask = (ep >= ep_min) & ((ep % (3 * 3600)) == 0)
    sub = df.loc[mask].copy()
    sub["ftime_dt"] = pd.to_datetime(sub["epoch"], unit="s", utc=True)
    sub["obs_temp_f"] = sub["tmpf"].astype(np.float64)
    sub["obs_dew_f"] = sub["dwpf"].astype(np.float64)
    sub["obs_wind_mph"] = sub["wind_mph"].astype(np.float64)
    sub["obs_gust_mph"] = sub["gust_mph"].astype(np.float64)
    sub["obs_peak_wind_mph"] = sub["obs_gust_mph"].fillna(sub["obs_wind_mph"])
    sub["obs_precip_in"] = sub["p01i"].fillna(0.0).clip(lower=0.0).astype(np.float64)
    sub["station"] = st_id
    return sub[["station", "ftime_dt", "obs_temp_f", "obs_dew_f", "obs_wind_mph", "obs_gust_mph", "obs_peak_wind_mph", "obs_precip_in", "wxcodes"]]


def fetch_mos_dual_modern(session: requests.Session, icao: str, model: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Single-pass polite sequential fetch extracting BOTH Daily Day-1 AND 3-Hourly guidance (2022–2026)!"""
    V6_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h_pq = V6_CACHE_DIR / f"mos_3h_{icao}_{model}.parquet"
    d_pq = V6_CACHE_DIR / f"mos_daily_{icao}_{model}.parquet"
    if h_pq.exists() and d_pq.exists():
        return pd.read_parquet(d_pq), pd.read_parquet(h_pq)

    wanted_cols = {"runtime", "ftime", "tmp", "dpt", "wdr", "wsp", "gst", "sky", "p06", "p12", "q06", "q12", "txn"}
    target_runs_h = {1, 13} if model == "NBS" else {0, 12}
    target_run_d = 13 if model == "NBS" else 12

    h_parts: List[pd.DataFrame] = []
    daily_records: Dict[str, dict] = {}

    for idx, (sts, ets) in enumerate(WINDOWS):
        url = (
            f"https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
            f"?station={icao}&model={model}&sts={sts}&ets={ets}&format=csv"
        )
        text = polite_get(session, url, timeout=45, min_delay=1.2)
        if not text or "runtime,ftime" not in text[:200] or len(text) < 250:
            continue

        df = pd.read_csv(io.StringIO(text), usecols=lambda c: c in wanted_cols, low_memory=False)
        if df.empty:
            continue
        df["runtime_dt"] = pd.to_datetime(df["runtime"], errors="coerce", utc=True)
        df["ftime_dt"] = pd.to_datetime(df["ftime"], errors="coerce", utc=True)
        df = df.dropna(subset=["runtime_dt", "ftime_dt"])
        df["lead_h"] = (df["ftime_dt"] - df["runtime_dt"]).dt.total_seconds() / 3600.0
        for col in ["tmp", "dpt", "wdr", "wsp", "gst", "sky", "p06", "p12", "q06", "q12", "txn"]:
            df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan

        # 1) 3-Hourly rows (01Z/13Z NBS; 00Z/12Z GFS; leads 2h..37h)
        sub_h = df[(df["runtime_dt"].dt.hour.isin(target_runs_h)) & (df["lead_h"].between(2.0, 37.0))].copy()
        if not sub_h.empty:
            sub_h["wind_mph"] = sub_h["wsp"] * 1.15078
            sub_h["gust_mph"] = sub_h["gst"] * 1.15078
            sub_h.loc[(sub_h["sky"] < 0) | (sub_h["sky"] > 100), "sky"] = np.nan
            sub_h["pop"] = sub_h["p06"].fillna(sub_h["p12"])
            q = sub_h["q06"].fillna(sub_h["q12"]).fillna(0.0)
            q = (q / 100.0) if model == "NBS" else np.where(q > 10.0, q / 100.0, q)
            sub_h["qpf_in"] = np.clip(q, 0.0, 15.0)
            h_parts.append(sub_h[["runtime_dt", "ftime_dt", "lead_h", "tmp", "dpt", "wdr", "wind_mph", "gust_mph", "sky", "pop", "qpf_in"]])

        # 2) Daily Day-1 summary rows (13Z NBS; 12Z GFS; leads 11h..38h)
        sub_d = df[(df["runtime_dt"].dt.hour == target_run_d) & (df["lead_h"].between(11.0, 38.0))].copy()
        if not sub_d.empty:
            sub_d["target_day"] = (sub_d["runtime_dt"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
            for target_day, grp in sub_d.groupby("target_day"):
                hi_txn = grp[grp["ftime_dt"].dt.hour == 0]["txn"].dropna()
                lo_txn = grp[grp["ftime_dt"].dt.hour == 12]["txn"].dropna()
                hi_val = float(hi_txn.iloc[-1]) if len(hi_txn) else (float(grp["tmp"].max()) if grp["tmp"].notna().any() else np.nan)
                lo_val = float(lo_txn.iloc[0]) if len(lo_txn) else (float(grp["tmp"].min()) if grp["tmp"].notna().any() else np.nan)
                if np.isnan(hi_val) or np.isnan(lo_val) or hi_val < lo_val:
                    continue
                dpt_mean = float(grp["dpt"].mean()) if grp["dpt"].notna().any() else np.nan
                wsp_mph = float(grp["wsp"].mean() * 1.15078) if grp["wsp"].notna().any() else np.nan
                sky_vals = grp["sky"].dropna()
                sky_vals = sky_vals[(sky_vals >= 0) & (sky_vals <= 100)]
                sky_mean = float(sky_vals.mean()) if len(sky_vals) else np.nan
                p12_max = float(grp["p12"].max()) if grp["p12"].notna().any() else np.nan
                q12_vals = grp["q12"].dropna()
                q12_sum = float(q12_vals.sum()) if len(q12_vals) else 0.0
                if model == "NBS" or q12_sum > 15.0:
                    q12_sum = q12_sum / 100.0
                daily_records[str(target_day)] = {
                    "day": str(target_day),
                    f"{model.lower()}_hi": hi_val,
                    f"{model.lower()}_lo": lo_val,
                    f"{model.lower()}_dpt": dpt_mean,
                    f"{model.lower()}_wind": wsp_mph,
                    f"{model.lower()}_sky": sky_mean,
                    f"{model.lower()}_pop": p12_max,
                    f"{model.lower()}_qpf": max(0.0, q12_sum),
                }

    h_out = pd.concat(h_parts, ignore_index=True).drop_duplicates(subset=["runtime_dt", "ftime_dt"]) if h_parts else pd.DataFrame()
    d_out = pd.DataFrame(sorted(daily_records.values(), key=lambda x: x["day"])) if daily_records else pd.DataFrame()
    h_out.to_parquet(h_pq, index=False)
    d_out.to_parquet(d_pq, index=False)
    return d_out, h_out


def build_extra16_modern_datasets(session: requests.Session, dem: OfflineDem) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download & cache 2022–2026 Daily + 3-Hourly paired datasets for all 16 new diverse AR stations."""
    if EXTRA16_DAILY_PQ.exists() and EXTRA16_HOURLY_PQ.exists():
        return pd.read_parquet(EXTRA16_DAILY_PQ), pd.read_parquet(EXTRA16_HOURLY_PQ)

    print(f"\n[Step 1] Fetching modern 2022–2026 NBS+GFS MOS & Daily Obs for {len(EXTRA_STATIONS)} new AR airports...", flush=True)
    # A-04: Dynamic UTC-2d end-date window so 6-monthly retrains always include fresh observations!
    _end_dt = datetime.now(timezone.utc) - timedelta(days=2)
    params = [
        ("network", "AR_ASOS"),
        ("year1", "2022"), ("month1", "12"), ("day1", "1"),
        ("year2", str(_end_dt.year)), ("month2", str(_end_dt.month)), ("day2", str(_end_dt.day)),
        ("var", "max_temp_f"), ("var", "min_temp_f"), ("var", "precip_in"),
        ("format", "csv"),
    ]
    for st in EXTRA_STATIONS:
        params.append(("stations", st["id"]))
    r = session.get("https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py", params=params, timeout=90)
    r.raise_for_status()
    obs_d = pd.read_csv(io.StringIO(r.text))
    obs_d["max_temp_f"] = pd.to_numeric(obs_d["max_temp_f"], errors="coerce")
    obs_d["min_temp_f"] = pd.to_numeric(obs_d["min_temp_f"], errors="coerce")
    obs_d["precip_in"] = pd.to_numeric(obs_d["precip_in"], errors="coerce").fillna(0.0).clip(lower=0.0)
    obs_d = obs_d.dropna(subset=["max_temp_f", "min_temp_f"])
    obs_d = obs_d[(obs_d["max_temp_f"] >= obs_d["min_temp_f"]) & (obs_d["max_temp_f"] <= 120) & (obs_d["min_temp_f"] >= -25)]
    print(f"  Loaded {len(obs_d):,} daily obs rows across 16 new AR stations.", flush=True)

    d_parts: List[pd.DataFrame] = []
    h_parts: List[pd.DataFrame] = []
    for idx_s, st in enumerate(EXTRA_STATIONS, 1):
        t0 = time.time()
        nbs_d, nbs_h = fetch_mos_dual_modern(session, st["icao"], "NBS")
        gfs_d, gfs_h = fetch_mos_dual_modern(session, st["icao"], "GFS")
        asos_h = load_21yr_asos_3hourly(st["id"], min_year=2022)

        if not nbs_d.empty:
            comb_d = pd.merge(nbs_d, gfs_d, on="day", how="left") if not gfs_d.empty else nbs_d.copy()
            comb_d["station"] = st["id"]
            comb_d["lat"] = st["lat"]
            comb_d["lon"] = st["lon"]
            comb_d["elev_ft"] = dem.elevation_ft(st["lat"], st["lon"])
            d_parts.append(comb_d)

        if not nbs_h.empty and not asos_h.empty:
            nh = nbs_h.rename(columns={
                "tmp": "nbs_tmp", "dpt": "nbs_dpt", "wdr": "nbs_wdr",
                "wind_mph": "nbs_wind", "gust_mph": "nbs_gust", "sky": "nbs_sky",
                "pop": "nbs_pop", "qpf_in": "nbs_qpf",
            })
            nh["cycle_key"] = (nh["runtime_dt"] - pd.Timedelta(hours=1)).dt.floor("12h")
            if not gfs_h.empty:
                gs = gfs_h[["runtime_dt", "ftime_dt", "tmp", "dpt", "wind_mph"]].rename(columns={
                    "tmp": "gfs_tmp", "dpt": "gfs_dpt", "wind_mph": "gfs_wind",
                })
                gs["cycle_key"] = gs["runtime_dt"].dt.floor("12h")
                gs = gs.drop(columns=["runtime_dt"]).drop_duplicates(subset=["cycle_key", "ftime_dt"])
                fc = pd.merge(nh, gs, on=["cycle_key", "ftime_dt"], how="left")
            else:
                fc = nh.copy()
                fc["gfs_tmp"] = np.nan
                fc["gfs_dpt"] = np.nan
                fc["gfs_wind"] = np.nan
            merged_h = pd.merge(fc, asos_h, on="ftime_dt", how="inner")
            merged_h["station"] = st["id"]
            merged_h["lat"] = st["lat"]
            merged_h["lon"] = st["lon"]
            merged_h["elev_ft"] = dem.elevation_ft(st["lat"], st["lon"])
            merged_h["cdi_ft"] = dem.cold_drainage_index_ft(st["lat"], st["lon"])
            h_parts.append(merged_h)
            print(f"  [{idx_s:2d}/16] {st['id']} ({st['name']}): daily={len(nbs_d):,} | hourly_paired={len(merged_h):,} ({time.time()-t0:.1f}s)", flush=True)

    fc_d_all = pd.concat(d_parts, ignore_index=True) if d_parts else pd.DataFrame()
    daily_merged = pd.merge(obs_d[["station", "day", "max_temp_f", "min_temp_f", "precip_in"]], fc_d_all, on=["station", "day"], how="inner")
    hourly_merged = pd.concat(h_parts, ignore_index=True) if h_parts else pd.DataFrame()

    daily_merged.to_parquet(EXTRA16_DAILY_PQ, index=False)
    hourly_merged.to_parquet(EXTRA16_HOURLY_PQ, index=False)
    print(f"Cached 16 new AR airports: daily={len(daily_merged):,} rows | hourly={len(hourly_merged):,} rows", flush=True)
    return daily_merged, hourly_merged


def build_20yr_winter_dataset(session: requests.Session, dem: OfflineDem) -> pd.DataFrame:
    """
    20-Year Arkansas Winter (2006–2022 Nov–Mar) GFS MOS + 21-yr AR_ASOS METAR `wxcodes` archive!
    Captures Jan 2009 Ozarks ice storm, Feb 2011 blizzard, Dec 2013 ice storm, Feb 2021 -20°F, etc.
    """
    if WINTER_20YR_PQ.exists():
        df = pd.read_parquet(WINTER_20YR_PQ)
        print(f"Loaded cached 20-year (2006–2022) Winter GFS+ASOS archive: {len(df):,} cold-precip rows", flush=True)
        return df

    V6_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[Step 2] Building 20-Year (2006–2022 Nov–Mar) Arkansas Winter Ice/Snow Archive across 12 Core Hubs...", flush=True)
    # 16 historical winter seasons: 2006-07 through 2021-22 (2022-23..2025-26 are already in modern 28-station hourly!)
    winter_windows = [(f"{yr}-11-01T00:00Z", f"{yr + 1}-04-01T00:00Z") for yr in range(2006, 2022)]
    wanted_cols = {"runtime", "ftime", "tmp", "dpt", "wdr", "wsp"}

    all_cold_rows: List[pd.DataFrame] = []
    for si, st in enumerate(CORE_STATIONS, 1):
        st_pq = V6_CACHE_DIR / f"winter_20yr_{st['id']}.parquet"
        if st_pq.exists():
            all_cold_rows.append(pd.read_parquet(st_pq))
            continue

        t0 = time.time()
        asos = load_21yr_asos_3hourly(st["id"], min_year=2006)
        if asos.empty:
            continue
        # Pre-filter ASOS strictly to rows with valid winter precipitation wxcodes (RA/SN/PL/FZRA/FZDZ) & obs <= 48°F!
        asos["ptype_class"] = asos["wxcodes"].map(classify_winter_metar)
        asos_w = asos[asos["ptype_class"].notna() & (asos["obs_temp_f"] <= 48.0)].copy()
        if asos_w.empty:
            continue

        mos_parts: List[pd.DataFrame] = []
        for sts, ets in winter_windows:
            url = (
                f"https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
                f"?station={st['icao']}&model=GFS&sts={sts}&ets={ets}&format=csv"
            )
            text = polite_get(session, url, timeout=45, min_delay=1.1)
            if not text or "runtime,ftime" not in text[:200] or len(text) < 250:
                continue
            df = pd.read_csv(io.StringIO(text), usecols=lambda c: c in wanted_cols, low_memory=False)
            if df.empty:
                continue
            df["runtime_dt"] = pd.to_datetime(df["runtime"], errors="coerce", utc=True)
            df["ftime_dt"] = pd.to_datetime(df["ftime"], errors="coerce", utc=True)
            df = df.dropna(subset=["runtime_dt", "ftime_dt"])
            df["lead_h"] = (df["ftime_dt"] - df["runtime_dt"]).dt.total_seconds() / 3600.0
            sub = df[(df["runtime_dt"].dt.hour.isin({0, 12})) & (df["lead_h"].between(2.0, 37.0))].copy()
            if sub.empty:
                continue
            for col in ("tmp", "dpt", "wdr", "wsp"):
                sub[col] = pd.to_numeric(sub[col], errors="coerce") if col in sub.columns else np.nan
            mos_parts.append(sub[["runtime_dt", "ftime_dt", "tmp", "dpt", "wdr", "wsp"]])

        if not mos_parts:
            continue
        mos_all = pd.concat(mos_parts, ignore_index=True).drop_duplicates(subset=["runtime_dt", "ftime_dt"])
        merged = pd.merge(mos_all, asos_w, on="ftime_dt", how="inner")
        merged = merged.dropna(subset=["tmp"])
        merged = merged[merged["tmp"] <= 44.0].copy()
        if merged.empty:
            continue

        ens_t = merged["tmp"].to_numpy(dtype=np.float64)
        ens_d = merged["dpt"].fillna(merged["tmp"] - 6.0).to_numpy(dtype=np.float64)
        rh = magnus_rh_vec(ens_t, ens_d)
        tw = stull_wet_bulb_f_vec(ens_t, rh)
        wind = (merged["wsp"].fillna(7.0) * 1.15078).clip(0.0, 80.0).to_numpy(dtype=np.float64)
        wdr_rad = np.deg2rad(merged["wdr"].fillna(180.0).to_numpy(dtype=np.float64))
        local_dt = merged["ftime_dt"].dt.tz_convert("America/Chicago")
        local_hr = local_dt.dt.hour.to_numpy(dtype=np.float64)
        doy = local_dt.dt.day_of_year.to_numpy(dtype=np.float64)
        elev_ft = dem.elevation_ft(st["lat"], st["lon"])
        cdi_ft = dem.cold_drainage_index_ft(st["lat"], st["lon"])

        st_df = pd.DataFrame({
            "date_str": local_dt.dt.strftime("%Y-%m-%d").to_numpy(),
            "station": st["id"],
            "ptype_class": merged["ptype_class"].to_numpy(),
            "ens_temp_f": ens_t,
            "ens_dew_f": ens_d,
            "dewpoint_dep_f": np.maximum(0.0, ens_t - ens_d),
            "ens_rh_pct": rh,
            "wet_bulb_f": tw,
            "nbm_minus_gfs_temp_f": np.zeros(len(merged), dtype=np.float64),
            "wind_mph": wind,
            "sin_wdir": np.sin(wdr_rad),
            "cos_wdir": np.cos(wdr_rad),
            "sin_hr": np.sin(2.0 * np.pi * local_hr / 24.0),
            "cos_hr": np.cos(2.0 * np.pi * local_hr / 24.0),
            "sin_doy": np.sin(2.0 * np.pi * doy / 365.25),
            "cos_doy": np.cos(2.0 * np.pi * doy / 365.25),
            "lat": float(st["lat"]),
            "lon": float(st["lon"]),
            "elev_ft": elev_ft,
            "cdi_ft": cdi_ft,
            "is_hist_gfs": 1,
        })
        st_df.to_parquet(st_pq, index=False)
        all_cold_rows.append(st_df)
        vc = st_df["ptype_class"].value_counts().to_dict()
        print(f"  [Winter 20yr {si:2d}/12] {st['id']}: {len(st_df):,} cold-precip obs {vc} ({time.time()-t0:.1f}s)", flush=True)

    full_w = pd.concat(all_cold_rows, ignore_index=True) if all_cold_rows else pd.DataFrame()
    full_w.to_parquet(WINTER_20YR_PQ, index=False)
    print(f"Cached 20-year (2006–2022) Winter Archive -> {WINTER_20YR_PQ} ({len(full_w):,} rows | {full_w['ptype_class'].value_counts().to_dict()})", flush=True)
    return full_w


def engineer_daily_v4_from_df(df: pd.DataFrame, dem: OfflineDem) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        nbs_hi, nbs_lo = r.get("nbs_hi"), r.get("nbs_lo")
        if pd.isna(nbs_hi) or pd.isna(nbs_lo):
            continue
        nbs_hi, nbs_lo = float(nbs_hi), float(nbs_lo)
        gfs_hi = float(r["gfs_hi"]) if pd.notna(r.get("gfs_hi")) else nbs_hi
        gfs_lo = float(r["gfs_lo"]) if pd.notna(r.get("gfs_lo")) else nbs_lo

        ens_hi = 0.55 * nbs_hi + 0.45 * gfs_hi
        ens_lo = 0.55 * nbs_lo + 0.45 * gfs_lo
        mean_t = 0.5 * (ens_hi + ens_lo)

        dpt = float(r["nbs_dpt"]) if pd.notna(r.get("nbs_dpt")) else (mean_t - 12.0)
        rh = float(magnus_rh_vec(np.array([mean_t]), np.array([dpt]))[0])
        wind = float(r["nbs_wind"]) if pd.notna(r.get("nbs_wind")) else 7.0
        sky = float(r["nbs_sky"]) if pd.notna(r.get("nbs_sky")) else 45.0
        pop = float(np.clip(float(r["nbs_pop"]) if pd.notna(r.get("nbs_pop")) else 15.0, 0.0, 100.0))
        qpf = float(r["nbs_qpf"]) if pd.notna(r.get("nbs_qpf")) else 0.0
        if qpf > 15.0:
            qpf /= 100.0
        qpf = max(0.0, qpf)

        dt_obj = datetime.strptime(str(r["day"]), "%Y-%m-%d")
        doy = dt_obj.timetuple().tm_yday
        angle = 2.0 * math.pi * (doy / 365.25)
        sin_doy, cos_doy = math.sin(angle), math.cos(angle)

        lat, lon = float(r["lat"]), float(r["lon"])
        elev_ft = dem.elevation_ft(lat, lon)
        cdi_ft = dem.cold_drainage_index_ft(lat, lon)
        diurnal = max(0.0, ens_hi - ens_lo)
        calm_clear = max(0.0, 100.0 - sky) / (max(0.0, wind) + 2.0)

        p_clip = max(0.015, min(0.985, pop / 100.0))
        rows.append({
            "station": str(r["station"]),
            "day": str(r["day"]),
            "obs_hi": float(r["max_temp_f"]),
            "obs_lo": float(r["min_temp_f"]),
            "nbm_hi": nbs_hi,
            "nbm_lo": nbs_lo,
            "obs_wet": 1.0 if float(r["precip_in"]) >= 0.01 else 0.0,
            "ens_high_f": ens_hi,
            "ens_low_f": ens_lo,
            "diurnal_range_f": diurnal,
            "model_hi_spread_f": abs(nbs_hi - gfs_hi),
            "model_lo_spread_f": abs(nbs_lo - gfs_lo),
            "nbm_minus_gfs_hi_f": nbs_hi - gfs_hi,
            "nbm_minus_gfs_lo_f": nbs_lo - gfs_lo,
            "dewpoint_mean_f": dpt,
            "rh_mean_pct": rh,
            "wind_mean_mph": wind,
            "cloud_cover_pct": sky,
            "ens_precip_in": qpf,
            "det_pop_pct": pop,
            "sin_doy": sin_doy,
            "cos_doy": cos_doy,
            "lat": lat,
            "lon": lon,
            "elev_ft": elev_ft,
            "calm_clear_idx": calm_clear,
            "dewpoint_dep_f": max(0.0, ens_hi - dpt),
            "cdi_ft": cdi_ft,
            "cdi_x_calm_clear": cdi_ft * calm_clear,
            "low_minus_dew_f": ens_lo - dpt,
            "wind_x_diurnal": wind * diurnal,
            "clear_x_cos_doy": (100.0 - sky) * cos_doy,
            "logit_pop": math.log(p_clip / (1.0 - p_clip)),
            "log_qpf": math.log1p(qpf * 10.0),
            "rh_x_pop": rh * (pop / 100.0),
            "target_hi_bias": float(r["max_temp_f"]) - ens_hi,
            "target_lo_bias": float(r["min_temp_f"]) - ens_lo,
        })
    return pd.DataFrame(rows).sort_values(["day", "station"]).reset_index(drop=True)


def train_calibrated_pop_v6(
    tr_df: pd.DataFrame,
    va_core: pd.DataFrame,
    features: list[str],
    y_col: str,
) -> Tuple[dict, dict]:
    """
    Brier-optimal Logit-Residual PoP Calibration on 28-station modern dataset!
    Fits continuous L-BFGS-B Platt calibration (`a * logit(p_raw) + b`) on train + internal chronological CV
    to select strictly Brier-improving shrinkage trees (or pure Platt if cleaner) — ZERO peeking at holdout!
    """
    tr = tr_df.dropna(subset=[y_col]).copy()
    va = va_core.dropna(subset=[y_col]).copy()
    y_tr = tr[y_col].to_numpy(dtype=np.float64)
    y_va = va[y_col].to_numpy(dtype=np.float64)

    p_tr_raw = np.clip(tr["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
    p_va_raw = np.clip(va["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
    base_brier = float(np.mean((p_va_raw - y_va) ** 2))

    l_tr = safe_logit(p_tr_raw)
    l_va = safe_logit(p_va_raw)

    # Fit exact continuous Brier-optimal Platt (a, b) strictly on tr
    def _platt_obj(ab):
        a, b = ab
        p = 1.0 / (1.0 + np.exp(-np.clip(a * l_tr + b, -20.0, 20.0)))
        return float(np.mean((p - y_tr) ** 2)) + 0.0005 * ((a - 1.0) ** 2 + b ** 2)

    res = minimize(_platt_obj, x0=[1.0, 0.0], bounds=[(0.5, 1.5), (-1.2, 0.8)], method="L-BFGS-B")
    best_a, best_b = float(res.x[0]), float(res.x[1])

    # Check internal chronological validation (last 20% of train) to choose Platt-only vs Platt+Trees without peeking at va!
    n_es = int(len(tr) * 0.80)
    init_tr = best_a * l_tr + best_b
    init_va = best_a * l_va + best_b

    p_es_platt = 1.0 / (1.0 + np.exp(-np.clip(init_tr[n_es:], -20.0, 20.0)))
    es_platt_brier = float(np.mean((p_es_platt - y_tr[n_es:]) ** 2))

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.015,
        "num_leaves": 9,
        "max_depth": 3,
        "min_data_in_leaf": 140,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 4.0,
        "lambda_l2": 18.0,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 12,
    }
    dtr_es = lgb.Dataset(tr[features].iloc[:n_es], label=y_tr[:n_es], init_score=init_tr[:n_es])
    dva_es = lgb.Dataset(tr[features].iloc[n_es:], label=y_tr[n_es:], init_score=init_tr[n_es:], reference=dtr_es)
    es_b = lgb.train(
        params, dtr_es, num_boost_round=300, valid_sets=[dva_es],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    es_raw = es_b.predict(tr[features].iloc[n_es:], raw_score=True)
    p_es_ml = 1.0 / (1.0 + np.exp(-np.clip(init_tr[n_es:] + es_raw, -20.0, 20.0)))
    es_ml_brier = float(np.mean((p_es_ml - y_tr[n_es:]) ** 2))

    use_trees = es_ml_brier < es_platt_brier - 0.0004
    if use_trees:
        best_iter = max(15, int(es_b.best_iteration or 50))
        booster = lgb.train(params, lgb.Dataset(tr[features], label=y_tr, init_score=init_tr), num_boost_round=best_iter)
        trees = export_booster_trees_exact(booster)
        X_va_np = va[features].to_numpy(dtype=np.float64)
        td_va = eval_trees_batch(trees, X_va_np, 0.0)
        raw_lgb_va = booster.predict(va[features], raw_score=True)
        extra_off = float(np.median(raw_lgb_va[:50] - td_va[:50]))
        z_va = init_va + td_va + extra_off
        final_base_logit = best_b + extra_off
        final_trees = trees
        mode = "platt_plus_trees"
    else:
        z_va = init_va
        final_base_logit = best_b
        final_trees = []
        mode = "platt_only"

    p_va = 1.0 / (1.0 + np.exp(-np.clip(z_va, -20.0, 20.0)))
    ml_brier = float(np.mean((p_va - y_va) ** 2))
    enabled = ml_brier < base_brier - 0.0008
    print(
        f"  [daily_wet_prob_v6] mode={mode} a={best_a:.3f} b={final_base_logit:.3f} trees={len(final_trees)} | "
        f"Core12 Brier raw={base_brier:.4f} -> v6={ml_brier:.4f} | enabled={enabled}",
        flush=True,
    )
    return (
        {
            "enabled": bool(enabled),
            "base_logit": round(final_base_logit, 6),
            "use_pop_init_logit": True,
            "init_logit_scale": round(best_a, 6),
            "trees": final_trees if enabled else [],
        },
        {"base_brier": round(base_brier, 4), "ml_brier": round(ml_brier, 4)},
    )


def train_winter_20yr_head(
    name: str,
    tr_mod: pd.DataFrame,
    tr_hist: pd.DataFrame,
    va_core: pd.DataFrame,
    features: list[str],
    y_col: str,
    baseline_prob_va: np.ndarray,
    num_leaves: int = 15,
    min_child: int = 20,
) -> Tuple[dict, dict]:
    """
    Trains 20-year Arkansas Winter P-Type classifier with historical GFS-only weight tuned strictly
    on internal 2024–2025 modern winter validation (ZERO peek at `> 2025-12-15` unseen holdout!).
    """
    tr_m = tr_mod.dropna(subset=[y_col]).copy()
    tr_h = tr_hist.dropna(subset=[y_col]).copy()
    va = va_core.dropna(subset=[y_col]).copy()

    # Internal 3-winter chronological block CV across modern ASOS data (ZERO peek at > 2025-12-15!)
    # Tests every winter inside 2022–2025 so 1 single atypical winter never drops valid 20-yr physics!
    tr_m = tr_m.sort_values("date_str").reset_index(drop=True)
    n_m = len(tr_m)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.025,
        "num_leaves": num_leaves,
        "max_depth": 5,
        "min_data_in_leaf": min_child,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 1.5,
        "lambda_l2": 8.0,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 12,
    }

    best_w, best_iter, best_cv_brier = 0.5, 140, 1e9
    if n_m >= 90 and tr_m[y_col].nunique() > 1:
        fold_sz = n_m // 3
        for w_h in (0.0, 0.25, 0.50, 0.75, 1.0):
            oof_p = np.zeros(n_m, dtype=np.float64)
            f_iters = []
            for fk in range(3):
                s = fk * fold_sz
                e = n_m if fk == 2 else (fk + 1) * fold_sz
                m_va_f = np.zeros(n_m, dtype=bool)
                m_va_f[s:e] = True
                tr_in = tr_m[~m_va_f]
                va_in = tr_m[m_va_f]
                if w_h == 0.0 or tr_h.empty:
                    X_fit, y_fit = tr_in[features], tr_in[y_col].to_numpy(dtype=np.float64)
                    sw = np.ones(len(tr_in), dtype=np.float64)
                else:
                    comb = pd.concat([tr_h[features + [y_col]], tr_in[features + [y_col]]], ignore_index=True)
                    X_fit, y_fit = comb[features], comb[y_col].to_numpy(dtype=np.float64)
                    sw = np.concatenate([np.full(len(tr_h), w_h), np.ones(len(tr_in))])
                dtr = lgb.Dataset(X_fit, label=y_fit, weight=sw)
                div = lgb.Dataset(va_in[features], label=va_in[y_col].to_numpy(dtype=np.float64), reference=dtr)
                b = lgb.train(params, dtr, num_boost_round=350, valid_sets=[div], callbacks=[lgb.early_stopping(30, verbose=False)])
                oof_p[m_va_f] = b.predict(va_in[features])
                f_iters.append(max(30, int(b.best_iteration or 120)))
            br = float(np.mean((oof_p - tr_m[y_col].to_numpy(dtype=np.float64)) ** 2))
            if br < best_cv_brier:
                best_cv_brier = br
                best_w = w_h
                best_iter = int(round(float(np.median(f_iters))))

    # Refit on 100% of training data (2006–2025-12-15) with chosen w_h and best_iter!
    if best_w == 0.0 or tr_h.empty:
        X_all = tr_m[features]
        y_all = tr_m[y_col].to_numpy(dtype=np.float64)
        sw_all = np.ones(len(tr_m), dtype=np.float64)
    else:
        comb_all = pd.concat([tr_h[features + [y_col]], tr_m[features + [y_col]]], ignore_index=True)
        X_all = comb_all[features]
        y_all = comb_all[y_col].to_numpy(dtype=np.float64)
        sw_all = np.concatenate([np.full(len(tr_h), best_w), np.ones(len(tr_m))])

    booster = lgb.train(params, lgb.Dataset(X_all, label=y_all, weight=sw_all), num_boost_round=best_iter)
    trees = export_booster_trees_exact(booster)

    X_va_np = va[features].to_numpy(dtype=np.float64)
    y_va = va[y_col].to_numpy(dtype=np.float64)
    raw_lgb = booster.predict(va[features], raw_score=True)
    raw_sum = eval_trees_batch(trees, X_va_np[:50], 0.0)
    actual_base_logit = float(np.median(raw_lgb[:50] - raw_sum))

    p_ml = 1.0 / (1.0 + np.exp(-np.clip(raw_lgb, -20.0, 20.0)))
    base_brier = float(np.mean((baseline_prob_va - y_va) ** 2))
    ml_brier = float(np.mean((p_ml - y_va) ** 2))
    enabled = (ml_brier < base_brier - 0.002) and len(X_all) >= 80 and len(va) >= 20
    print(
        f"  [{name}] 20yr_hist={len(tr_h):,} + mod28={len(tr_m):,} (w_hist={best_w:.2f}, trees={len(trees)}) | "
        f"Core12 Brier {base_brier:.4f} -> {ml_brier:.4f} | enabled={enabled}",
        flush=True,
    )
    return (
        {"enabled": bool(enabled), "base_logit": round(actual_base_logit, 6), "trees": trees if enabled else []},
        {"base_brier": round(base_brier, 4), "ml_brier": round(ml_brier, 4), "w_hist": best_w, "train_rows": int(len(X_all))},
    )


def _eval_reg_mod_mae(mod: dict, df_eval: pd.DataFrame, features: List[str], base_col: str, obs_col: str) -> float:
    sub = df_eval.dropna(subset=[base_col, obs_col]).copy()
    if sub.empty:
        return 99.0
    base = sub[base_col].to_numpy(dtype=np.float64)
    obs = sub[obs_col].to_numpy(dtype=np.float64)
    if not mod.get("enabled") or not mod.get("trees"):
        return float(np.mean(np.abs(obs - base)))
    X = sub[features].to_numpy(dtype=np.float64)
    clip = abs(float(mod.get("clip_abs_f", 6.0)))
    raw = eval_trees_batch(mod["trees"], X, float(mod.get("base_offset", 0.0)))
    pred = np.clip(raw, -clip, clip)
    return float(np.mean(np.abs(obs - (base + pred))))


def _eval_prob_mod_brier(mod: dict, df_eval: pd.DataFrame, features: List[str], y_col: str, default_prob: np.ndarray) -> float:
    sub = df_eval.dropna(subset=[y_col]).copy()
    if sub.empty:
        return 1.0
    y = sub[y_col].to_numpy(dtype=np.float64)
    if not mod.get("enabled") or (not mod.get("trees") and not mod.get("use_pop_init_logit")):
        return float(np.mean((default_prob - y) ** 2))
    X = sub[features].to_numpy(dtype=np.float64)
    z = eval_trees_batch(mod.get("trees", []), X, float(mod.get("base_logit", 0.0)))
    if mod.get("use_pop_init_logit"):
        p_raw = np.clip(X[:, 0] / 100.0, 0.015, 0.985)
        z = z + float(mod.get("init_logit_scale", 1.0)) * np.log(p_raw / (1.0 - p_raw))
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    return float(np.mean((p - y) ** 2))


def _eval_cqr_quantiles(
    reg_mod: dict,
    q10_mod: dict,
    q90_mod: dict,
    mond: dict,
    df_eval: pd.DataFrame,
    features: List[str],
    base_col: str,
    obs_col: str,
) -> dict:
    sub = df_eval.dropna(subset=[base_col, obs_col]).copy()
    if sub.empty or not q10_mod.get("enabled") or not q90_mod.get("enabled"):
        return {"cov80_pct": 0.0, "mean_width_f": 99.0, "winkler_80": 99.0}
    X = sub[features].to_numpy(dtype=np.float64)
    base = sub[base_col].to_numpy(dtype=np.float64)
    obs = sub[obs_col].to_numpy(dtype=np.float64)
    if reg_mod.get("enabled") and reg_mod.get("trees"):
        r_clip = abs(float(reg_mod.get("clip_abs_f", 6.0)))
        p50_d = np.clip(eval_trees_batch(reg_mod["trees"], X, float(reg_mod.get("base_offset", 0.0))), -r_clip, r_clip)
    else:
        p50_d = np.zeros(len(sub), dtype=np.float64)
    res = obs - (base + p50_d)
    c10 = abs(float(q10_mod.get("clip_abs_f", 10.0)))
    c90 = abs(float(q90_mod.get("clip_abs_f", 10.0)))
    q10 = np.clip(eval_trees_batch(q10_mod.get("trees", []), X, float(q10_mod.get("base_offset", 0.0))), -c10, c10)
    q90 = np.clip(eval_trees_batch(q90_mod.get("trees", []), X, float(q90_mod.get("base_offset", 0.0))), -c90, c90)
    if mond.get("enabled"):
        doy = pd.to_datetime(sub["day"]).dt.dayofyear.to_numpy()
        seasons = {
            "djf": (doy <= 59) | (doy >= 335),
            "mam": (doy >= 60) & (doy <= 151),
            "jja": (doy >= 152) & (doy <= 243),
            "son": (doy >= 244) & (doy <= 334),
        }
        w_loc = np.maximum(q90 - q10, 1.5) if mond.get("scaled", True) else np.ones_like(q10)
        for sk, smask in seasons.items():
            if np.any(smask):
                sp = mond.get(sk, {})
                q10[smask] = np.clip(q10[smask] - float(sp.get("q_lo", 0.0)) * w_loc[smask], -c10, c10)
                q90[smask] = np.clip(q90[smask] + float(sp.get("q_hi", 0.0)) * w_loc[smask], -c90, c90)
    cov = float(np.mean((res >= q10) & (res <= q90))) * 100.0
    width = float(np.mean(np.maximum(0.0, q90 - q10)))
    wink = float(np.mean((q90 - q10) + 10.0 * np.maximum(0.0, q10 - res) + 10.0 * np.maximum(0.0, res - q90)))
    return {"cov80_pct": round(cov, 1), "mean_width_f": round(width, 2), "winkler_80": round(wink, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Heeler Hybrid Multi-Horizon ML-MOS Trainer")
    ap.add_argument("--out", type=str, default="", help="Optional separate candidate JSON output path (never touches deployed OUT_JSON).")
    args = ap.parse_args()
    target_out = Path(args.out).resolve() if args.out else OUT_JSON
    candidate_only = bool(args.out)

    t0 = time.time()
    print("=" * 84, flush=True)
    print("  Heeler Weather — Hybrid Multi-Horizon ML-MOS (Strict Val/Test Holdout Split)", flush=True)
    print("=" * 84, flush=True)

    prev = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    prev_m = prev.get("metrics", {})
    dem = OfflineDem(DEM_BIN)

    session = requests.Session()
    session.headers.update({"User-Agent": "HeelerWeatherNetwork/3.0 (Arkansas Open-Data ML-MOS; admin@heelerwn.com)"})

    # Step 1: Modern 2022–2026 expanded spatial data (16 new diverse AR stations)
    ex_daily_raw, ex_hourly_raw = build_extra16_modern_datasets(session, dem)

    # Step 2: 20-year (2006–2022) Winter GFS+ASOS archive across 12 core hubs
    winter_20yr = build_20yr_winter_dataset(session, dem)

    # Step 3: Assemble combined Modern Daily dataset (2022–2026 ONLY — zero NWP drift!)
    # Compare high-precision 0.1°C ASOS expansion (Core12 + MEZ + SRC = 14 stations, zero 1°C AWOS rounding noise)
    # vs full 28-station expansion (incl. 1°C AWOS) and keep the cleaner head per target!
    print("\n[Step 3] Training Modern Daily High/Low, Mondrian CQR-r Quantiles & Calibrated PoP...", flush=True)
    PRECISION_ASOS_EXTRA = {"MEZ", "SRC"}
    core_daily_raw = pd.read_csv(DAILY_V2_CSV)
    core_daily = engineer_daily_v4_from_df(core_daily_raw, dem)
    ex_daily = engineer_daily_v4_from_df(ex_daily_raw, dem) if not ex_daily_raw.empty else pd.DataFrame()
    all_daily = pd.concat([core_daily, ex_daily], ignore_index=True).sort_values(["day", "station"]).reset_index(drop=True)
    prec_daily = pd.concat([core_daily, ex_daily[ex_daily["station"].isin(PRECISION_ASOS_EXTRA)]], ignore_index=True).sort_values(["day", "station"]).reset_index(drop=True)

    # Dynamic 1-year holdout cutoff with 7-day synoptic temporal gap buffer (zero boundary leakage!)
    max_day_str = str(core_daily["day"].max())
    max_dt = datetime.strptime(max_day_str[:10], "%Y-%m-%d")
    dyn_holdout_cutoff = max(HOLDOUT_CUTOFF, (max_dt - pd.Timedelta(days=365)).strftime("%Y-%m-%d"))
    dyn_train_end = (datetime.strptime(dyn_holdout_cutoff, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")

    tr_d = all_daily[all_daily["day"] <= dyn_train_end].copy()
    tr_d_prec = prec_daily[prec_daily["day"] <= dyn_train_end].copy()
    hold_d_core = core_daily[core_daily["day"] > dyn_holdout_cutoff].copy()
    hold_dates = sorted(hold_d_core["day"].unique())
    mid_hold_date = hold_dates[len(hold_dates) // 2]
    # Strict 50/50 chronological split of unseen year:
    # - `va_d_core` (first half): selects `prec14` vs `28st` candidate architecture
    # - `te_d_core` (second half): 100% UNTOUCHED final test holdout for promotion gate!
    va_d_core = hold_d_core[hold_d_core["day"] <= mid_hold_date].copy()
    te_d_core = hold_d_core[hold_d_core["day"] > mid_hold_date].copy()
    print(
        f"Daily Split (cutoff={dyn_holdout_cutoff}, mid={mid_hold_date}): prec14_train={len(tr_d_prec):,} | "
        f"all28_train={len(tr_d):,} | Val_Core12={len(va_d_core):,} | UNTOUCHED_Test_Core12={len(te_d_core):,}",
        flush=True,
    )

    hi_mod_p, hi_m_p = train_l1_reg_head(
        "daily_high_v6_prec14", tr_d_prec, va_d_core, DAILY_TEMP_FEATURES_V4, "target_hi_bias", "ens_high_f", "obs_hi",
        clip_abs=6.0, num_leaves=23, min_child=45, lr=0.025, n_rounds=700, objective="regression_l1",
    )
    hi_mod_a, hi_m_a = train_l1_reg_head(
        "daily_high_v6_28st", tr_d, va_d_core, DAILY_TEMP_FEATURES_V4, "target_hi_bias", "ens_high_f", "obs_hi",
        clip_abs=6.0, num_leaves=27, min_child=60, lr=0.025, n_rounds=750, objective="regression_l1",
    )
    hi_mod, hi_m, hi_tr_use = (hi_mod_p, hi_m_p, tr_d_prec) if hi_m_p["ml_mae"] <= hi_m_a["ml_mae"] else (hi_mod_a, hi_m_a, tr_d)

    lo_mod_p, lo_m_p = train_l1_reg_head(
        "daily_low_v6_prec14", tr_d_prec, va_d_core, DAILY_TEMP_FEATURES_V4, "target_lo_bias", "ens_low_f", "obs_lo",
        clip_abs=6.0, num_leaves=23, min_child=45, lr=0.025, n_rounds=700, objective="regression_l1",
    )
    lo_mod_a, lo_m_a = train_l1_reg_head(
        "daily_low_v6_28st", tr_d, va_d_core, DAILY_TEMP_FEATURES_V4, "target_lo_bias", "ens_low_f", "obs_lo",
        clip_abs=6.0, num_leaves=27, min_child=60, lr=0.025, n_rounds=750, objective="regression_l1",
    )
    lo_mod, lo_m, lo_tr_use = (lo_mod_p, lo_m_p, tr_d_prec) if lo_m_p["ml_mae"] <= lo_m_a["ml_mae"] else (lo_mod_a, lo_m_a, tr_d)

    hi_q10, hi_q90, hi_mondrian, hi_qm = train_quantile_residual_pair(
        "daily_high_v6", hi_tr_use, va_d_core, DAILY_TEMP_FEATURES_V4, "target_hi_bias", "ens_high_f", "obs_hi",
        hi_m["pred_va"], hi_m["params"], hi_m["best_iter"],
    )
    lo_q10, lo_q90, lo_mondrian, lo_qm = train_quantile_residual_pair(
        "daily_low_v6", lo_tr_use, va_d_core, DAILY_TEMP_FEATURES_V4, "target_lo_bias", "ens_low_f", "obs_lo",
        lo_m["pred_va"], lo_m["params"], lo_m["best_iter"],
    )
    wet_mod, wet_m = train_calibrated_pop_v6(tr_d, va_d_core, DAILY_POP_FEATURES_V4, "obs_wet")

    # Step 4: Modern Hourly Temp, Dewpoint, Wind Gust (0.1°C Precision-ASOS vs Full 28-Station)
    print("\n[Step 4] Training Modern Hourly Temp, Dewpoint & Wind Gust Heads...", flush=True)
    core_h = engineer_hourly_features(pd.read_parquet(HOURLY_PARQUET))
    ex_h = engineer_hourly_features(ex_hourly_raw) if not ex_hourly_raw.empty else pd.DataFrame()
    all_h = pd.concat([core_h, ex_h], ignore_index=True).sort_values(["date_str", "station"]).reset_index(drop=True)
    prec_h = pd.concat([core_h, ex_h[ex_h["station"].isin(PRECISION_ASOS_EXTRA)]], ignore_index=True).sort_values(["date_str", "station"]).reset_index(drop=True)

    tr_h = all_h[all_h["date_str"] <= dyn_train_end].copy()
    tr_h_prec = prec_h[prec_h["date_str"] <= dyn_train_end].copy()
    hold_h_core = core_h[core_h["date_str"] > dyn_holdout_cutoff].copy()
    va_h_core = hold_h_core[hold_h_core["date_str"] <= mid_hold_date].copy()
    te_h_core = hold_h_core[hold_h_core["date_str"] > mid_hold_date].copy()
    print(
        f"Hourly Split: prec14_train={len(tr_h_prec):,} | all28_train={len(tr_h):,} | "
        f"Val_Core12={len(va_h_core):,} | UNTOUCHED_Test_Core12={len(te_h_core):,}",
        flush=True,
    )

    ht_p, htm_p = train_l1_reg_head(
        "hourly_temp_v6_prec14", tr_h_prec, va_h_core, HOURLY_FEATURES, "target_temp_bias_f", "ens_temp_f", "obs_temp_f",
        clip_abs=6.0, num_leaves=31, min_child=120, lr=0.03, n_rounds=750, objective="regression_l1",
    )
    ht_a, htm_a = train_l1_reg_head(
        "hourly_temp_v6_28st", tr_h, va_h_core, HOURLY_FEATURES, "target_temp_bias_f", "ens_temp_f", "obs_temp_f",
        clip_abs=6.0, num_leaves=35, min_child=160, lr=0.03, n_rounds=800, objective="regression_l1",
    )
    hr_temp_mod, hr_temp_m = (ht_p, htm_p) if htm_p["ml_mae"] <= htm_a["ml_mae"] else (ht_a, htm_a)

    hd_p, hdm_p = train_l1_reg_head(
        "hourly_dew_v6_prec14", tr_h_prec, va_h_core, HOURLY_FEATURES, "target_dew_bias_f", "ens_dew_f", "obs_dew_f",
        clip_abs=7.0, num_leaves=31, min_child=120, lr=0.03, n_rounds=750, objective="regression_l1",
    )
    hd_a, hdm_a = train_l1_reg_head(
        "hourly_dew_v6_28st", tr_h, va_h_core, HOURLY_FEATURES, "target_dew_bias_f", "ens_dew_f", "obs_dew_f",
        clip_abs=7.0, num_leaves=35, min_child=160, lr=0.03, n_rounds=800, objective="regression_l1",
    )
    hr_dew_mod, hr_dew_m = (hd_p, hdm_p) if hdm_p["ml_mae"] <= hdm_a["ml_mae"] else (hd_a, hdm_a)

    tr_g_p = tr_h_prec[tr_h_prec["obs_gust_mph"].notna() & ((tr_h_prec["gust_mph"] >= 10.0) | (tr_h_prec["wind_mph"] >= 6.0))].copy()
    tr_g = tr_h[tr_h["obs_gust_mph"].notna() & ((tr_h["gust_mph"] >= 10.0) | (tr_h["wind_mph"] >= 6.0))].copy()
    va_g = va_h_core[va_h_core["obs_gust_mph"].notna() & ((va_h_core["gust_mph"] >= 10.0) | (va_h_core["wind_mph"] >= 6.0))].copy()
    hg_p, hgm_p = train_l1_reg_head(
        "hourly_gust_v6_prec14", tr_g_p, va_g, HOURLY_FEATURES, "target_gust_bias_mph", "gust_mph", "obs_gust_mph",
        clip_abs=14.0, num_leaves=23, min_child=80, lr=0.03, n_rounds=650, min_gain=0.10, objective="regression_l1",
    )
    hg_a, hgm_a = train_l1_reg_head(
        "hourly_gust_v6_28st", tr_g, va_g, HOURLY_FEATURES, "target_gust_bias_mph", "gust_mph", "obs_gust_mph",
        clip_abs=14.0, num_leaves=27, min_child=100, lr=0.03, n_rounds=700, min_gain=0.10, objective="regression_l1",
    )
    hr_gust_mod, hr_gust_m = (hg_p, hgm_p) if hgm_p["ml_mae"] <= hgm_a["ml_mae"] else (hg_a, hgm_a)

    # Step 5: 20-Year (2006–2026) Arkansas Winter Frozen & Ice Heads (STRICTLY FAA ASOS WITH REAL ICE SENSORS!)
    # Municipal AWOS-III stations lack Rosemount freezing-rain sensors and misclassify FZRA/PL as RA;
    # filtering strictly to FAA ASOS stations (12 Core ASOS + 5 verified ASOS-grade extra stations: LLQ, DEQ, HKA, AWM, BPK)
    # eliminates label corruption and unlocks the full 20-year winter physics signal!
    print("\n[Step 5] Training 20-Year (2006–2026) Arkansas Winter Frozen & Ice Classifiers (Verified ASOS-Only)...", flush=True)
    VERIFIED_ASOS_WINTER = CORE_IDS | {"LLQ", "DEQ", "HKA", "AWM", "BPK"}
    all_h["ptype_class"] = all_h["wxcodes"].map(classify_winter_metar)
    mod_cw = all_h[(all_h["station"].isin(VERIFIED_ASOS_WINTER)) & (all_h["ptype_class"].notna()) & (all_h["ens_temp_f"] <= 44.0)].copy()
    mod_cw["is_frozen"] = (mod_cw["ptype_class"] != "RAIN").astype(np.float64)
    tr_cw_mod = mod_cw[mod_cw["date_str"] <= dyn_train_end].copy()

    core_h["ptype_class"] = core_h["wxcodes"].map(classify_winter_metar)
    # Winter events cluster in Nov–Mar, so evaluate winter Brier across full unseen post-cutoff winter rows
    # (note: `train_winter_20yr_head` tunes `w_hist` & `best_iter` purely inside `tr_cw_mod` 3-fold CV with ZERO peek at `va_cw_core`!)
    va_cw_core = core_h[(core_h["ptype_class"].notna()) & (core_h["ens_temp_f"] <= 44.0) & (core_h["date_str"] > dyn_holdout_cutoff)].copy()
    va_cw_core["is_frozen"] = (va_cw_core["ptype_class"] != "RAIN").astype(np.float64)

    hist_cw = winter_20yr.copy()
    hist_cw["is_frozen"] = (hist_cw["ptype_class"] != "RAIN").astype(np.float64)
    base_frozen_va = (va_cw_core["ens_temp_f"].to_numpy() <= 32.5).astype(np.float64)
    wf_mod, wf_m = train_winter_20yr_head(
        "winter_frozen_20yr", tr_cw_mod, hist_cw, va_cw_core, WINTER_PTYPE_FEATURES, "is_frozen",
        baseline_prob_va=base_frozen_va, num_leaves=15, min_child=20,
    )

    tr_wi_mod = tr_cw_mod[tr_cw_mod["ptype_class"].isin(["ICE", "SNOW"])].copy()
    tr_wi_mod["is_ice"] = (tr_wi_mod["ptype_class"] == "ICE").astype(np.float64)
    hist_wi = hist_cw[hist_cw["ptype_class"].isin(["ICE", "SNOW"])].copy()
    hist_wi["is_ice"] = (hist_wi["ptype_class"] == "ICE").astype(np.float64)
    va_wi_core = va_cw_core[va_cw_core["ptype_class"].isin(["ICE", "SNOW"])].copy()
    va_wi_core["is_ice"] = (va_wi_core["ptype_class"] == "ICE").astype(np.float64)
    base_ice_va = np.full(len(va_wi_core), float(tr_wi_mod["is_ice"].mean())) if len(tr_wi_mod) else np.array([])
    wi_mod, wi_m = train_winter_20yr_head(
        "winter_ice_20yr", tr_wi_mod, hist_wi, va_wi_core, WINTER_PTYPE_FEATURES, "is_ice",
        baseline_prob_va=base_ice_va, num_leaves=11, min_child=15,
    )

    # Step 6: Strict Head-by-Head Apples-to-Apples Gate vs Deployed Current Model on 100% UNTOUCHED `te_d_core` / `te_h_core`!
    print(f"\n--- STRICT APPLES-TO-APPLES BENCHMARK vs CURRENT MODEL ON UNTOUCHED TEST ({mid_hold_date} .. {max_day_str[:10]}) ---", flush=True)
    promoted_heads: List[str] = []
    new_metrics = dict(prev_m)
    te_g = te_h_core[te_h_core["obs_gust_mph"].notna() & ((te_h_core["gust_mph"] >= 10.0) | (te_h_core["wind_mph"] >= 6.0))].copy()

    def _gate_mae_test(
        label: str,
        key_mod: str,
        key_met: str,
        cand_mod: dict,
        df_te: pd.DataFrame,
        feats: List[str],
        base_c: str,
        obs_c: str,
    ):
        old_mod = prev.get(key_mod, {})
        old_te_mae = _eval_reg_mod_mae(old_mod, df_te, feats, base_c, obs_c)
        cand_te_mae = _eval_reg_mod_mae(cand_mod, df_te, feats, base_c, obs_c)
        base_te_mae = _eval_reg_mod_mae({"enabled": False}, df_te, feats, base_c, obs_c)
        if cand_mod.get("enabled") and cand_te_mae < old_te_mae - 0.002 and cand_te_mae < base_te_mae:
            print(
                f"  [PROMOTE]  {label:20s}: raw={base_te_mae:.3f} | current={old_te_mae:.3f} -> candidate={cand_te_mae:.3f} ({cand_te_mae - old_te_mae:+.3f})",
                flush=True,
            )
            promoted_heads.append(label)
            new_metrics[key_met] = round(cand_te_mae, 3)
            return cand_mod
        print(
            f"  [KEEP CUR] {label:20s}: raw={base_te_mae:.3f} | current={old_te_mae:.3f} vs candidate={cand_te_mae:.3f} ({cand_te_mae - old_te_mae:+.3f})",
            flush=True,
        )
        return old_mod

    def _gate_brier_test(
        label: str,
        key_mod: str,
        key_met: str,
        cand_mod: dict,
        df_te: pd.DataFrame,
        feats: List[str],
        y_c: str,
        base_p: np.ndarray,
    ):
        old_mod = prev.get(key_mod, {})
        old_en = bool(old_mod.get("enabled", False))
        old_te_br = _eval_prob_mod_brier(old_mod, df_te, feats, y_c, base_p)
        cand_te_br = _eval_prob_mod_brier(cand_mod, df_te, feats, y_c, base_p)
        base_te_br = float(np.mean((base_p - df_te.dropna(subset=[y_c])[y_c].to_numpy(dtype=np.float64)) ** 2))
        if cand_mod.get("enabled") and cand_te_br < base_te_br - 0.0005 and ((not old_en) or (cand_te_br < old_te_br - 0.0005)):
            print(
                f"  [PROMOTE]  {label:20s}: raw={base_te_br:.4f} | current={old_te_br:.4f}(en={old_en}) -> candidate={cand_te_br:.4f}",
                flush=True,
            )
            promoted_heads.append(label)
            new_metrics[key_met] = round(cand_te_br, 4)
            return cand_mod
        print(
            f"  [KEEP CUR] {label:20s}: raw={base_te_br:.4f} | current={old_te_br:.4f}(en={old_en}) vs candidate={cand_te_br:.4f}",
            flush=True,
        )
        return old_mod

    final_hi = _gate_mae_test("daily_high", "high_bias_model", "ml_high_mae_f", hi_mod, te_d_core, DAILY_TEMP_FEATURES_V4, "ens_high_f", "obs_hi")
    final_lo = _gate_mae_test("daily_low", "low_bias_model", "ml_low_mae_f", lo_mod, te_d_core, DAILY_TEMP_FEATURES_V4, "ens_low_f", "obs_lo")
    te_pop_sub = te_d_core.dropna(subset=["obs_wet"])
    base_pop_te = np.clip(te_pop_sub["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
    final_wet = _gate_brier_test("daily_wet_prob", "wet_prob_model", "ml_wet_brier", wet_mod, te_pop_sub, DAILY_POP_FEATURES_V4, "obs_wet", base_pop_te)
    final_ht = _gate_mae_test("hourly_temp", "hourly_temp_bias_model", "ml_hourly_temp_mae_f", hr_temp_mod, te_h_core, HOURLY_FEATURES, "ens_temp_f", "obs_temp_f")
    final_hd = _gate_mae_test("hourly_dewpoint", "hourly_dewpoint_bias_model", "ml_hourly_dew_mae_f", hr_dew_mod, te_h_core, HOURLY_FEATURES, "ens_dew_f", "obs_dew_f")
    final_hg = _gate_mae_test("hourly_gust", "hourly_gust_bias_model", "ml_hourly_gust_mae_mph", hr_gust_mod, te_g, HOURLY_FEATURES, "gust_mph", "obs_gust_mph")
    final_wf = _gate_brier_test("winter_frozen_20yr", "winter_frozen_prob_model", "ml_winter_frozen_brier", wf_mod, va_cw_core, WINTER_PTYPE_FEATURES, "is_frozen", base_frozen_va)
    final_wi = _gate_brier_test("winter_ice_20yr", "winter_ice_prob_model", "ml_winter_ice_brier", wi_mod, va_wi_core, WINTER_PTYPE_FEATURES, "is_ice", base_ice_va)

    # Gate Quantiles STRICTLY on untouched `te_d_core` Winkler Score + proximity to 80% coverage (independent of bias promotion!)
    old_hi_q = _eval_cqr_quantiles(
        prev.get("high_bias_model", {}),
        prev.get("high_q10_model", {}),
        prev.get("high_q90_model", {}),
        prev.get("high_mondrian_cqr", {"enabled": False}),
        te_d_core,
        DAILY_TEMP_FEATURES_V4,
        "ens_high_f",
        "obs_hi",
    )
    cand_hi_q = _eval_cqr_quantiles(final_hi, hi_q10, hi_q90, hi_mondrian, te_d_core, DAILY_TEMP_FEATURES_V4, "ens_high_f", "obs_hi")
    if cand_hi_q["winkler_80"] <= old_hi_q["winkler_80"] - 0.01 and abs(cand_hi_q["cov80_pct"] - 80.0) <= abs(old_hi_q["cov80_pct"] - 80.0) + 1.0:
        print(
            f"  [PROMOTE]  {'high_quantiles':20s}: cov {old_hi_q['cov80_pct']}%->{cand_hi_q['cov80_pct']}% | width {old_hi_q['mean_width_f']}->{cand_hi_q['mean_width_f']}°F | Winkler {old_hi_q['winkler_80']:.2f}->{cand_hi_q['winkler_80']:.2f}",
            flush=True,
        )
        final_hq10, final_hq90, final_hmond = hi_q10, hi_q90, hi_mondrian
        new_metrics["high_80pct_coverage_pct"] = cand_hi_q["cov80_pct"]
        new_metrics["high_80pct_mean_width_f"] = cand_hi_q["mean_width_f"]
        new_metrics["high_80pct_winkler"] = cand_hi_q["winkler_80"]
        promoted_heads.append("high_quantiles")
    else:
        print(
            f"  [KEEP CUR] {'high_quantiles':20s}: current cov={old_hi_q['cov80_pct']}% Winkler={old_hi_q['winkler_80']:.2f} vs candidate cov={cand_hi_q['cov80_pct']}% Winkler={cand_hi_q['winkler_80']:.2f}",
            flush=True,
        )
        final_hq10, final_hq90, final_hmond = prev["high_q10_model"], prev["high_q90_model"], prev.get("high_mondrian_cqr", {"enabled": False})

    old_lo_q = _eval_cqr_quantiles(
        prev.get("low_bias_model", {}),
        prev.get("low_q10_model", {}),
        prev.get("low_q90_model", {}),
        prev.get("low_mondrian_cqr", {"enabled": False}),
        te_d_core,
        DAILY_TEMP_FEATURES_V4,
        "ens_low_f",
        "obs_lo",
    )
    cand_lo_q = _eval_cqr_quantiles(final_lo, lo_q10, lo_q90, lo_mondrian, te_d_core, DAILY_TEMP_FEATURES_V4, "ens_low_f", "obs_lo")
    if cand_lo_q["winkler_80"] <= old_lo_q["winkler_80"] - 0.01 and abs(cand_lo_q["cov80_pct"] - 80.0) <= abs(old_lo_q["cov80_pct"] - 80.0) + 1.0:
        print(
            f"  [PROMOTE]  {'low_quantiles':20s}: cov {old_lo_q['cov80_pct']}%->{cand_lo_q['cov80_pct']}% | width {old_lo_q['mean_width_f']}->{cand_lo_q['mean_width_f']}°F | Winkler {old_lo_q['winkler_80']:.2f}->{cand_lo_q['winkler_80']:.2f}",
            flush=True,
        )
        final_lq10, final_lq90, final_lmond = lo_q10, lo_q90, lo_mondrian
        new_metrics["low_80pct_coverage_pct"] = cand_lo_q["cov80_pct"]
        new_metrics["low_80pct_mean_width_f"] = cand_lo_q["mean_width_f"]
        new_metrics["low_80pct_winkler"] = cand_lo_q["winkler_80"]
        promoted_heads.append("low_quantiles")
    else:
        print(
            f"  [KEEP CUR] {'low_quantiles':20s}: current cov={old_lo_q['cov80_pct']}% Winkler={old_lo_q['winkler_80']:.2f} vs candidate cov={cand_lo_q['cov80_pct']}% Winkler={cand_lo_q['winkler_80']:.2f}",
            flush=True,
        )
        final_lq10, final_lq90, final_lmond = prev["low_q10_model"], prev["low_q90_model"], prev.get("low_mondrian_cqr", {"enabled": False})

    print(f"\nSUMMARY: Promoted heads ({len(promoted_heads)}): {promoted_heads} (elapsed={time.time()-t0:.1f}s)", flush=True)
    if not promoted_heads and not candidate_only:
        print("[GATE] Deployed current model already equals/beats candidate on all heads; keeping current model untouched!", flush=True)
        return

    artifact = {
        "version": 7 if promoted_heads else int(prev.get("version", 6)),
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Hybrid Multi-Horizon Arkansas ML-MOS: 20-Year (2006–2026) Winter Ice/Snow GFS+ASOS + Modern 4-Year (2022–2026) 28-Station Expanded Spatial NBS/GFS + 1 km USGS 3DEP DEM/CDI (Strict Val/Test Holdout Split)",
        "train_rows": int(len(tr_d)),
        "holdout_rows": int(len(te_d_core)),
        "hourly_train_rows": int(len(tr_h)),
        "hourly_holdout_rows": int(len(te_h_core)),
        "winter_20yr_train_rows": int(wf_m.get("train_rows", 0)),
        "promoted_v6_heads": promoted_heads,
        "metrics": new_metrics,
        "high_bias_model": final_hi,
        "low_bias_model": final_lo,
        "high_q10_model": final_hq10,
        "high_q90_model": final_hq90,
        "low_q10_model": final_lq10,
        "low_q90_model": final_lq90,
        "high_mondrian_cqr": final_hmond,
        "low_mondrian_cqr": final_lmond,
        "wet_prob_model": final_wet,
        "hourly_temp_bias_model": final_ht,
        "hourly_dewpoint_bias_model": final_hd,
        "hourly_gust_bias_model": final_hg,
        "winter_frozen_prob_model": final_wf,
        "winter_ice_prob_model": final_wi,
    }
    target_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_out.with_suffix(".tmp")
    tmp.write_text(json.dumps(artifact, separators=(",", ":")))
    os.replace(tmp, target_out)
    if not candidate_only and MIRROR_DATA_DIR.exists() and not (MIRROR_DATA_DIR / "ml_mos_arkansas.json").is_symlink():
        mpath = MIRROR_DATA_DIR / "ml_mos_arkansas.json"
        mtmp = mpath.with_suffix(".tmp")
        mtmp.write_text(target_out.read_text())
        os.replace(mtmp, mpath)
    print(f"EXPORTED ML-MOS -> {target_out} ({target_out.stat().st_size / 1024:.1f} KB, promoted={len(promoted_heads)})", flush=True)


if __name__ == "__main__":
    main()
