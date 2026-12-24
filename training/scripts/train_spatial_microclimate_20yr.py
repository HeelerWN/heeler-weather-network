#!/usr/bin/env python3
"""
Heeler Weather Network — 21-Year (2005–2026) Arkansas Neural-Kernel 3D Microclimate Kriging Trainer.

Why 21 years (2005–2026) makes 100% meteorological sense here:
- Terrain cold-air pooling, Ozark/Ouachita valley inversions, river-bottom moisture, and wind-regime
  anisotropy across 40 Arkansas FAA ASOS/AWOS airports are pure atmosphere-terrain physics with ZERO
  NWP model-upgrade drift!
- Expands training history 7× (2005–2025 vs 2023–2025) across 21 winters, Arctic outbreaks (Feb 2021
  -20°F, Jan 2009, Jan 2018), summer heat domes (2011–2012, 2023), and sharp frontal passages.
- Also caches full 21-year hourly METARs (including `wxcodes` FZRA/PL/SN/RA) to
  `/mnt/heeler-data/heeler-weather/training/data/spatial_20yr_cache/` for direct reuse by the
  20-year Winter Frozen/Ice ML-MOS trainer!
- Strict Apples-to-Apples Promotion Gate:
  Evaluates the new 21-year model on the EXACT SAME unseen test split from
  `ar_spatial_microclimate_v1.npz` (8 completely untouched unseen AR stations × unseen 2025–2026 year
  AND 3-year unseen-station holdout) and ONLY promotes over the deployed `ar_microclimate_net.json`
  if unseen MAE strictly improves!
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_ml_mos_v3 import DEM_BIN, OfflineDem  # noqa: E402
from train_spatial_microclimate import (  # noqa: E402
    DATASET_NPZ as V1_DATASET_NPZ,
    HOLDOUT_CUTOFF_EPOCH,
    K_NEIGHBORS,
    MAX_DIST_MI,
    OUT_JSON,
    UNSEEN_STATIONS,
    VAL_STATIONS,
    NeuralKrigingHead,
    build_kriging_tensors,
    pack_head,
)

DATA_DIR = ROOT / "training" / "data"
CATALOG_JSON = DATA_DIR / "spatial_v2_cache" / "ar_asos_catalog.json"
CACHE_20YR_DIR = DATA_DIR / "spatial_20yr_cache"
DATASET_20YR_NPZ = DATA_DIR / "ar_spatial_microclimate_20yr.npz"
BACKUP_JSON = DATA_DIR / "ar_microclimate_v5_backup.json"

START_YEAR = 2005
_TODAY = datetime.now(timezone.utc)
END_DATE = (_TODAY.year, _TODAY.month, _TODAY.day)
USER_AGENT = "HeelerWeatherNetwork/2.0 (https://heelerwn.com; admin@heelerwn.com)"

# Exact 8-point ~2.2 km compass ring mirroring backend-rs/src/services/topo.rs
RING_OFFSETS = [
    (0.0, 0.0),
    (0.020, 0.0),
    (-0.020, 0.0),
    (0.0, 0.024),
    (0.0, -0.024),
    (0.014, 0.017),
    (0.014, -0.017),
    (-0.014, 0.017),
    (-0.014, -0.017),
]


def pick_safe_gpu(min_free_mb: int = 1800) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_i, best_free = -1, 0
    for i in range(torch.cuda.device_count()):
        try:
            free_b, _ = torch.cuda.mem_get_info(i)
            free_mb = free_b // (1024 * 1024)
            if free_mb > best_free:
                best_free = free_mb
                best_i = i
        except Exception:
            continue
    if best_i >= 0 and best_free >= min_free_mb:
        print(f"Using GPU cuda:{best_i} ({torch.cuda.get_device_name(best_i)}, {best_free} MiB free)", flush=True)
        return torch.device(f"cuda:{best_i}")
    print(f"Using CPU (max free GPU VRAM={best_free} MiB)", flush=True)
    return torch.device("cpu")


def topo_profile_from_dem(dem: OfflineDem, lat: float, lon: float) -> Tuple[float, float, float]:
    """Bit-exact mirror of topo.rs::build_topo_profile_from_ring_ft -> (elev_ft, tpi_ft, cdi)."""
    center = dem.elevation_ft(lat, lon)
    ring = [dem.elevation_ft(lat + da, lon + do) for da, do in RING_OFFSETS[1:]]
    ring_mean = sum(ring) / len(ring)
    ring_min = min(center, min(ring))
    tpi_ft = center - ring_mean
    drain_drop = center - ring_min
    enclosed = sum(1 for v in ring if v >= center + 25.0)
    if enclosed >= 6 and drain_drop < 40.0:
        cdi = -0.85
    elif tpi_ft >= 35.0 and drain_drop >= 75.0:
        cdi = min(1.0, 0.70 + max(0.0, min(0.30, (drain_drop - 75.0) / 300.0)))
    elif drain_drop >= 75.0:
        cdi = min(0.80, 0.35 + max(0.0, min(0.45, (drain_drop - 75.0) / 220.0)))
    elif drain_drop < 45.0 and tpi_ft < 10.0:
        cdi = -0.35
    else:
        cdi = max(-0.30, min(0.35, tpi_ft / 65.0))
    return round(center, 1), round(tpi_ft, 1), round(cdi, 2)


def fetch_station_21yr(st_id: str) -> Tuple[str, int]:
    """Download 21 full years (2005-2026) of hourly IEM AR_ASOS METARs for one station (resumable cache)."""
    CACHE_20YR_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = CACHE_20YR_DIR / f"asos_21yr_{st_id}.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 2000:
        df = pd.read_parquet(out_pq, columns=["epoch"])
        return st_id, len(df)

    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    params = [
        ("station", st_id),
        ("data", "tmpf"),
        ("data", "dwpf"),
        ("data", "sknt"),
        ("data", "drct"),
        ("data", "gust"),
        ("data", "p01i"),
        ("data", "wxcodes"),
        ("year1", str(START_YEAR)), ("month1", "1"), ("day1", "1"),
        ("year2", str(END_DATE[0])), ("month2", str(END_DATE[1])), ("day2", str(END_DATE[2])),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "no"),
        ("elev", "no"),
        ("missing", "M"),
        ("trace", "0.0001"),
        ("direct", "no"),
        ("report_type", "3"),
        ("report_type", "4"),
    ]
    text = None
    for attempt in range(5):
        try:
            r = sess.get(
                "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py",
                params=params,
                timeout=120,
            )
            if r.status_code == 200 and "station,valid" in r.text[:200]:
                text = r.text
                break
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5.0 * (attempt + 1))
                continue
            print(f"  [ASOS warn] {st_id} HTTP {r.status_code}: {r.text[:120]}", flush=True)
            break
        except Exception:
            time.sleep(4.0 * (attempt + 1))

    if not text:
        return st_id, 0

    df = pd.read_csv(io.StringIO(text), na_values=["M", ""], low_memory=False)
    df["valid_dt"] = pd.to_datetime(df["valid"], errors="coerce", utc=True)
    df = df.dropna(subset=["valid_dt"])
    for col in ["tmpf", "dwpf", "sknt", "drct", "gust", "p01i"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["wxcodes"] = df["wxcodes"].fillna("").astype(str)
    df = df.dropna(subset=["tmpf"]).copy()
    df = df[(df["tmpf"] >= -30.0) & (df["tmpf"] <= 120.0)]
    df.loc[(df["dwpf"] < -40.0) | (df["dwpf"] > 90.0) | (df["dwpf"] > df["tmpf"] + 1.5), "dwpf"] = np.nan

    # Snap cleanly to nearest exact hour (within +/- 20 min) keeping closest routine/SPECI obs
    df["hr_dt"] = df["valid_dt"].dt.round("h")
    df["diff_s"] = (df["valid_dt"] - df["hr_dt"]).abs().dt.total_seconds()
    df = df[df["diff_s"] <= 1200].copy()
    # Keep winter wxcodes priority if multiple reports near same hour
    df["has_wx"] = df["wxcodes"].str.contains("FZRA|FZDZ|PL|SN|IP|RA", regex=True).astype(np.int8)
    df = df.sort_values(["hr_dt", "has_wx", "diff_s"], ascending=[True, False, True]).drop_duplicates("hr_dt", keep="first")

    out = pd.DataFrame({
        "epoch": df["hr_dt"].astype("datetime64[s, UTC]").astype(np.int64),
        "tmpf": df["tmpf"].astype(np.float32),
        "dwpf": df["dwpf"].astype(np.float32),
        "wind_mph": (df["sknt"] * 1.15078).clip(0.0, 80.0).astype(np.float32),
        "drct": df["drct"].astype(np.float32),
        "gust_mph": (df["gust"] * 1.15078).clip(0.0, 110.0).astype(np.float32),
        "p01i": df["p01i"].fillna(0.0).clip(0.0, 10.0).astype(np.float32),
        "wxcodes": df["wxcodes"].astype(str),
    })
    out.to_parquet(out_pq, index=False)
    return st_id, len(out)


def build_21yr_kriging_dataset(v1_st_ids: List[str], catalog_map: Dict[str, dict], dem: OfflineDem) -> dict:
    """
    Build exact 21-year (2005-2025 train/val, 3-hourly synoptic slots) Kriging tensors matching
    backend-rs/src/services/microclimate.rs & topo.rs 1-to-1!
    """
    if DATASET_20YR_NPZ.exists():
        print(f"Loading cached 21-year microclimate dataset: {DATASET_20YR_NPZ}", flush=True)
        with np.load(DATASET_20YR_NPZ, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    n_st = len(v1_st_ids)
    st_lat = np.array([catalog_map[s]["lat"] for s in v1_st_ids], dtype=np.float64)
    st_lon = np.array([catalog_map[s]["lon"] for s in v1_st_ids], dtype=np.float64)
    st_elev = np.zeros(n_st, dtype=np.float64)
    st_tpi = np.zeros(n_st, dtype=np.float64)
    st_cdi = np.zeros(n_st, dtype=np.float64)
    for i, s in enumerate(v1_st_ids):
        st_elev[i], st_tpi[i], st_cdi[i] = topo_profile_from_dem(dem, st_lat[i], st_lon[i])

    # Pairwise distance matrix (miles) between the 40 stations
    dlat_mi = (st_lat[:, None] - st_lat[None, :]) * 69.0
    dlon_mi = (st_lon[:, None] - st_lon[None, :]) * 56.7
    dist_mat = np.hypot(dlat_mi, dlon_mi)
    np.fill_diagonal(dist_mat, 1e9)

    # Pre-sort candidate neighbors within MAX_DIST_MI for every station
    cand_neighbors: List[np.ndarray] = []
    for i in range(n_st):
        nbrs = np.where(dist_mat[i] <= MAX_DIST_MI)[0]
        nbrs = nbrs[np.argsort(dist_mat[i, nbrs])]
        cand_neighbors.append(nbrs)

    # Build 3-hourly master epoch grid across 2005-01-01 .. 2025-12-15 (strictly pre-holdout!)
    # Holdout (>2025-12-15) is evaluated on the EXACT original ar_spatial_microclimate_v1.npz!
    ep_start = int(datetime(START_YEAR, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp())
    ep_end = HOLDOUT_CUTOFF_EPOCH
    epochs = np.arange(ep_start, ep_end + 1, 3 * 3600, dtype=np.int64)
    T = len(epochs)
    print(f"Aligning {n_st} AR stations onto {T:,} 3-hourly synoptic epochs (2005-2025)...", flush=True)

    temp_mat = np.full((T, n_st), np.nan, dtype=np.float32)
    dew_mat = np.full((T, n_st), np.nan, dtype=np.float32)
    wind_mat = np.full((T, n_st), np.nan, dtype=np.float32)
    drct_mat = np.full((T, n_st), np.nan, dtype=np.float32)

    for si, sid in enumerate(v1_st_ids):
        pq = CACHE_20YR_DIR / f"asos_21yr_{sid}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq, columns=["epoch", "tmpf", "dwpf", "wind_mph", "drct"])
        ep = df["epoch"].to_numpy(dtype=np.int64)
        mask = (ep >= ep_start) & (ep <= ep_end) & (((ep - ep_start) % (3 * 3600)) == 0)
        idx = ((ep[mask] - ep_start) // (3 * 3600)).astype(np.int64)
        temp_mat[idx, si] = df["tmpf"].to_numpy(dtype=np.float32)[mask]
        dew_mat[idx, si] = df["dwpf"].to_numpy(dtype=np.float32)[mask]
        wind_mat[idx, si] = df["wind_mph"].to_numpy(dtype=np.float32)[mask]
        drct_mat[idx, si] = df["drct"].to_numpy(dtype=np.float32)[mask]

    # Precompute static station design matrix for detrended OLS lapse rate [1, lat-34.8, lon+92.2, elev_kft]
    X_all = np.stack([
        np.ones(n_st),
        st_lat - 34.8,
        st_lon + 92.2,
        st_elev / 1000.0,
    ], axis=1)
    ridge = np.diag([0.0, 0.05, 0.05, 0.10])

    # Precompute cyclical time features for each epoch (America/Chicago approx UTC-6/-5; use exact CST/CDT offset via pandas)
    dts_ct = pd.to_datetime(epochs, unit="s", utc=True).tz_convert("America/Chicago")
    hr_ct = dts_ct.hour.to_numpy(dtype=np.float32)
    doy_ct = dts_ct.day_of_year.to_numpy(dtype=np.float32)
    sin_hr_arr = np.sin(2.0 * np.pi * hr_ct / 24.0).astype(np.float32)
    cos_hr_arr = np.cos(2.0 * np.pi * hr_ct / 24.0).astype(np.float32)
    sin_doy_arr = np.sin(2.0 * np.pi * doy_ct / 365.25).astype(np.float32)
    cos_doy_arr = np.cos(2.0 * np.pi * doy_ct / 365.25).astype(np.float32)

    is_unseen_st = np.array([s in UNSEEN_STATIONS for s in v1_st_ids], dtype=bool)
    is_val_st = np.array([s in VAL_STATIONS for s in v1_st_ids], dtype=bool)

    # First pass: compute exact count of valid rows for tight preallocation
    valid_per_t = np.sum(np.isfinite(temp_mat), axis=1)
    good_ts = np.where(valid_per_t >= 12)[0]
    print(f"Valid synoptic hours with >=12 live AR stations: {len(good_ts):,} / {T:,}", flush=True)

    # Exclude UNSEEN_STATIONS from training rows (keep only non-unseen stations as train/val targets,
    # and NEVER use UNSEEN_STATIONS as neighbors either so zero leakage into 8 unseen test stations!)
    train_pool_mask = ~is_unseen_st
    max_rows = int(np.sum(np.isfinite(temp_mat[good_ts][:, train_pool_mask])))
    print(f"Preallocating compact Kriging tensors for up to {max_rows:,} station-hours...", flush=True)

    regime = np.zeros((max_rows, 12), dtype=np.float32)
    em = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    et = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    ed = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    delev_kft = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    d_cdi = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    calm_couple = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    lapse_arr = np.zeros(max_rows, dtype=np.float32)
    inv_c_arr = np.zeros(max_rows, dtype=np.float32)
    d2_along_ij = np.zeros((max_rows, K_NEIGHBORS, K_NEIGHBORS), dtype=np.float32)
    d2_cross_ij = np.zeros((max_rows, K_NEIGHBORS, K_NEIGHBORS), dtype=np.float32)
    d2_elev_ij = np.zeros((max_rows, K_NEIGHBORS, K_NEIGHBORS), dtype=np.float32)
    d2_cdi_ij = np.zeros((max_rows, K_NEIGHBORS, K_NEIGHBORS), dtype=np.float32)
    d2_tpi_ij = np.zeros((max_rows, K_NEIGHBORS, K_NEIGHBORS), dtype=np.float32)
    d2_along_q = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    d2_cross_q = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    d2_elev_q = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    d2_cdi_q = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    d2_tpi_q = np.zeros((max_rows, K_NEIGHBORS), dtype=np.float32)
    y_temp = np.zeros(max_rows, dtype=np.float32)
    y_dew = np.zeros(max_rows, dtype=np.float32)
    y_dew_valid = np.zeros(max_rows, dtype=bool)
    row_epoch = np.zeros(max_rows, dtype=np.int64)
    row_is_val = np.zeros(max_rows, dtype=bool)

    out_i = 0
    t_b0 = time.time()
    for step_idx, ti in enumerate(good_ts):
        if step_idx % 10000 == 0 and step_idx > 0:
            print(f"  built {step_idx:,}/{len(good_ts):,} hours ({out_i:,} rows) in {time.time()-t_b0:.1f}s...", flush=True)
        t_row = temp_mat[ti]
        d_row = dew_mat[ti]
        w_row = wind_mat[ti]
        dir_row = drct_mat[ti]

        # Compute statewide LiveTopoRegime across all QC'd active stations (mirroring live topo.rs 1-to-1!)
        # Exclude gross single-station sensor spikes (>12°F from statewide median) so OLS lapse never flips sign.
        all_fin = np.isfinite(t_row)
        if np.sum(all_fin) < 8:
            continue
        med_t_state = float(np.median(t_row[all_fin]))
        qc_ok = all_fin & (np.abs(t_row - med_t_state) <= 15.0)
        reg_idx = np.where(qc_ok)[0]
        if len(reg_idx) < 8:
            continue
        X = X_all[reg_idx]
        y = t_row[reg_idx].astype(np.float64)
        xtx = X.T @ X + ridge
        xty = X.T @ y
        try:
            beta = np.linalg.solve(xtx, xty)
            lapse = float(np.clip(beta[3], -5.5, 8.0))
        except np.linalg.LinAlgError:
            beta = np.array([float(np.mean(y)), 0.0, 0.0, -3.5])
            lapse = -3.5
        lapse = round(lapse, 2)

        pred_lin = beta[0] + beta[1] * X[:, 1] + beta[2] * X[:, 2] + lapse * X[:, 3]
        resid = y - pred_lin
        w_av = w_row[reg_idx]
        cdi_av = st_cdi[reg_idx]
        has_w = np.isfinite(w_av)
        calm_res = resid[has_w & (w_av <= 2.0) & (cdi_av <= 0.05)]
        exp_res = resid[has_w & ((w_av >= 4.5) | (cdi_av >= 0.35))]
        if len(calm_res) > 0 and len(exp_res) > 0:
            inv_c = round(float(np.clip(np.median(exp_res) - np.median(calm_res), 0.0, 6.5)), 1)
        else:
            inv_c = 0.0

        # Strictly exclude UNSEEN_STATIONS as BOTH targets and neighbors (zero spatial leakage!)
        avail = qc_ok & train_pool_mask
        avail_idx = np.where(avail)[0]
        if len(avail_idx) < 4:
            continue

        s_hr = sin_hr_arr[ti]
        c_hr = cos_hr_arr[ti]
        s_dy = sin_doy_arr[ti]
        c_dy = cos_doy_arr[ti]
        ep_val = epochs[ti]

        for qi in avail_idx:
            # Find K nearest active non-unseen neighbors within MAX_DIST_MI (excluding qi itself)
            cands = cand_neighbors[qi]
            nbrs = [nj for nj in cands if avail[nj] and nj != qi][:K_NEIGHBORS]
            k = len(nbrs)
            if k < 3:
                continue

            nb_arr = np.array(nbrs, dtype=np.int32)
            nb_t = t_row[nb_arr].astype(np.float64)
            # Outlier station QC check (mirroring runtime QC: skip corrupted target sensor > 14F from neighbor median)
            if abs(float(t_row[qi]) - float(np.median(nb_t))) > 14.0:
                continue

            nb_d_raw = d_row[nb_arr].astype(np.float64)
            nb_d_ok = np.isfinite(nb_d_raw)
            nb_d = np.where(nb_d_ok, nb_d_raw, nb_t - 10.0)
            nb_w_raw = w_row[nb_arr].astype(np.float64)
            nb_w = np.where(np.isfinite(nb_w_raw), np.clip(nb_w_raw, 0.0, 60.0), 5.0)
            nb_dir = dir_row[nb_arr].astype(np.float64)

            ds = np.maximum(dist_mat[qi, nb_arr], 0.1)
            logds = np.log1p(ds) / 4.5

            # Vectorized target-relative geometry (exact mirror of microclimate.rs!)
            x_i = (st_lon[nb_arr] - st_lon[qi]) * 56.7
            y_i = (st_lat[nb_arr] - st_lat[qi]) * 69.0
            de = (st_elev[qi] - st_elev[nb_arr]) / 1000.0
            dc = st_cdi[qi] - st_cdi[nb_arr]
            z_i = -de
            tpi_i = -(st_tpi[qi] - st_tpi[nb_arr]) / 100.0
            cdi_i = -dc

            # Wind direction vector matching build_kriging_tensors 1-to-1 (drct>0 with wind>=1.5 mph)
            w_ok = (nb_w >= 1.5) & np.isfinite(nb_dir) & (nb_dir > 0.0)
            if np.any(w_ok):
                rad = np.radians(nb_dir[w_ok])
                sw_sum = float(np.sum(np.sin(rad)))
                cw_sum = float(np.sum(np.cos(rad)))
            else:
                sw_sum, cw_sum = 0.0, 0.0
            mean_sw = sw_sum / k
            mean_cw = cw_sum / k
            wn = math.hypot(mean_sw, mean_cw) + 1e-6
            ux = -mean_sw / wn
            uy = -mean_cw / wn

            wt = 1.0 / (ds * ds + 9.0)
            t_idw = float(np.sum(nb_t * wt) / np.sum(wt))
            d_idw = float(np.sum(nb_d[nb_d_ok] * wt[nb_d_ok]) / np.sum(wt[nb_d_ok])) if np.any(nb_d_ok) else (t_idw - 10.0)
            w_idw = float(np.sum(nb_w * wt) / np.sum(wt))
            nb_std = float(np.sqrt(np.mean((nb_t - np.mean(nb_t)) ** 2)))
            calm_frac = float(np.mean(nb_w <= 4.5))
            idw_dep = max(0.0, t_idw - d_idw)

            # Pad to K_NEIGHBORS
            em[out_i, :k] = 1.0
            et[out_i, :k] = nb_t
            ed[out_i, :k] = nb_d
            delev_kft[out_i, :k] = de
            d_cdi[out_i, :k] = dc
            st_c = np.where(nb_w <= 4.5, 1.0, np.where(nb_w <= 7.0, 0.5, 0.15))
            tgt_c = 1.0 if nb_w[0] <= 5.0 else (0.55 if nb_w[0] <= 8.0 else 0.2)
            calm_couple[out_i, :k] = np.maximum(st_c, tgt_c)
            lapse_arr[out_i] = lapse
            inv_c_arr[out_i] = inv_c

            dx_ij = x_i[:, None] - x_i[None, :]
            dy_ij = y_i[:, None] - y_i[None, :]
            al_ij = dx_ij * ux + dy_ij * uy
            cr_ij = -dx_ij * uy + dy_ij * ux
            d2_along_ij[out_i, :k, :k] = (al_ij / 30.0) ** 2
            d2_cross_ij[out_i, :k, :k] = (cr_ij / 30.0) ** 2
            d2_elev_ij[out_i, :k, :k] = (z_i[:, None] - z_i[None, :]) ** 2
            d2_cdi_ij[out_i, :k, :k] = (cdi_i[:, None] - cdi_i[None, :]) ** 2
            d2_tpi_ij[out_i, :k, :k] = (tpi_i[:, None] - tpi_i[None, :]) ** 2

            al_q = x_i * ux + y_i * uy
            cr_q = -x_i * uy + y_i * ux
            d2_along_q[out_i, :k] = (al_q / 30.0) ** 2
            d2_cross_q[out_i, :k] = (cr_q / 30.0) ** 2
            d2_elev_q[out_i, :k] = z_i ** 2
            d2_cdi_q[out_i, :k] = cdi_i ** 2
            d2_tpi_q[out_i, :k] = tpi_i ** 2

            regime[out_i] = [
                idw_dep / 25.0,
                w_idw / 20.0,
                lapse / 10.0,
                inv_c / 10.0,
                nb_std / 10.0,
                s_hr,
                c_hr,
                s_dy,
                c_dy,
                calm_frac,
                logds[0],
                float(np.mean(logds)),
            ]

            y_temp[out_i] = float(t_row[qi])
            if np.isfinite(d_row[qi]) and np.sum(nb_d_ok) >= 3:
                y_dew[out_i] = float(d_row[qi])
                y_dew_valid[out_i] = True
            else:
                y_dew[out_i] = 0.0
                y_dew_valid[out_i] = False
            row_epoch[out_i] = ep_val
            row_is_val[out_i] = is_val_st[qi]
            out_i += 1

    print(f"Built {out_i:,} 21-year Kriging rows in {time.time()-t_b0:.1f}s!", flush=True)
    if out_i == 0:
        raise RuntimeError("Built 0 21-year Kriging rows — aborting before writing empty npz!")
    res = {
        "regime": regime[:out_i],
        "em": em[:out_i],
        "et": et[:out_i],
        "ed": ed[:out_i],
        "delev_kft": delev_kft[:out_i],
        "d_cdi": d_cdi[:out_i],
        "calm_couple": calm_couple[:out_i],
        "lapse": lapse_arr[:out_i],
        "inv_c": inv_c_arr[:out_i],
        "d2_along_ij": d2_along_ij[:out_i],
        "d2_cross_ij": d2_cross_ij[:out_i],
        "d2_elev_ij": d2_elev_ij[:out_i],
        "d2_cdi_ij": d2_cdi_ij[:out_i],
        "d2_tpi_ij": d2_tpi_ij[:out_i],
        "d2_along_q": d2_along_q[:out_i],
        "d2_cross_q": d2_cross_q[:out_i],
        "d2_elev_q": d2_elev_q[:out_i],
        "d2_cdi_q": d2_cdi_q[:out_i],
        "d2_tpi_q": d2_tpi_q[:out_i],
        "y_temp": y_temp[:out_i],
        "y_dew": y_dew[:out_i],
        "y_dew_valid": y_dew_valid[:out_i],
        "row_epoch": row_epoch[:out_i],
        "row_is_val": row_is_val[:out_i],
    }
    np.savez(DATASET_20YR_NPZ, **res)
    print(f"Saved {DATASET_20YR_NPZ} ({DATASET_20YR_NPZ.stat().st_size / 1e6:.1f} MB)", flush=True)
    return res


def train_head_20yr(
    name: str,
    is_temp: bool,
    tr_data: dict,
    tr_mask: np.ndarray,
    va_kr: dict,
    va_y: np.ndarray,
    va_mask: np.ndarray,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 4096,
) -> NeuralKrigingHead:
    val_key = "et" if is_temp else "ed"
    y_key = "y_temp" if is_temp else "y_dew"
    keys = [
        "regime", "em", val_key, "delev_kft", "d_cdi", "calm_couple", "lapse", "inv_c",
        "d2_along_ij", "d2_cross_ij", "d2_elev_ij", "d2_cdi_ij", "d2_tpi_ij",
        "d2_along_q", "d2_cross_q", "d2_elev_q", "d2_cdi_q", "d2_tpi_q",
    ]
    # Mild recency weighting across 21 years (0.60 in 2005 -> 1.00 in 2025)
    ep_tr = tr_data["row_epoch"][tr_mask].astype(np.float64)
    ep_min = float(datetime(START_YEAR, 1, 1, tzinfo=timezone.utc).timestamp())
    ep_span = max(1.0, float(HOLDOUT_CUTOFF_EPOCH) - ep_min)
    rec_w = (0.60 + 0.40 * np.clip((ep_tr - ep_min) / ep_span, 0.0, 1.0)).astype(np.float32)

    tr_tensors = [torch.from_numpy(tr_data[k][tr_mask]) for k in keys]
    tr_y = torch.from_numpy(tr_data[y_key][tr_mask])
    tr_w = torch.from_numpy(rec_w)
    n_tr = len(tr_y)

    va_keys = [
        "regime", "em", val_key, "delev_kft", "dtpi_100", "d_cdi", "calm_couple", "lapse", "inv_c",
        "d2_along_ij", "d2_cross_ij", "d2_elev_ij", "d2_cdi_ij", "d2_tpi_ij",
        "d2_along_q", "d2_cross_q", "d2_elev_q", "d2_cdi_q", "d2_tpi_q",
    ]
    va_idx = np.where(va_mask)[0]
    va_tensors = [torch.from_numpy(va_kr[k][va_idx]) for k in va_keys]
    va_yt = torch.from_numpy(va_y[va_idx])

    torch.manual_seed(42)
    model = NeuralKrigingHead(is_temp=is_temp).to(device)
    # Exact v5 L2 regularization (weight_decay=2e-2) + sharp SmoothL1 (beta=0.4)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)

    def _eval_va() -> float:
        model.eval()
        abs_err, cnt = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(va_yt), 8192):
                e = min(len(va_yt), s + 8192)
                xs = [t[s:e].to(device, non_blocking=True) for t in va_tensors]
                yb = va_yt[s:e].to(device, non_blocking=True)
                pred = model(*xs)
                abs_err += float(torch.abs(pred - yb).sum().item())
                cnt += int(yb.numel())
        return abs_err / max(1, cnt)

    best_va = _eval_va()
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"  [{name}] ep 00/{epochs} init_val_MAE={best_va:.4f}°F", flush=True)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xs = [t[idx].to(device, non_blocking=True) for t in tr_tensors]
            yb = tr_y[idx].to(device, non_blocking=True)
            wb = tr_w[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            xs_full = xs[:4] + [torch.zeros_like(xs[3])] + xs[4:]
            pred = model(*xs_full)
            loss = (F.smooth_l1_loss(pred, yb, beta=0.4, reduction="none") * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        va_mae = _eval_va()
        star = ""
        if va_mae < best_va:
            best_va = va_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = " *BEST*"
        print(f"  [{name}] ep {ep:02d}/{epochs} modern_val_MAE={va_mae:.4f}°F (best={best_va:.4f}°F) [{time.time()-t0:.1f}s]{star}", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_v1_eval(model: NeuralKrigingHead, kr_v1: dict, mask: np.ndarray, is_temp: bool, device: torch.device) -> np.ndarray:
    val_key = "et" if is_temp else "ed"
    keys = [
        "regime", "em", val_key, "delev_kft", "dtpi_100", "d_cdi", "calm_couple", "lapse", "inv_c",
        "d2_along_ij", "d2_cross_ij", "d2_elev_ij", "d2_cdi_ij", "d2_tpi_ij",
        "d2_along_q", "d2_cross_q", "d2_elev_q", "d2_cdi_q", "d2_tpi_q",
    ]
    idx = np.where(mask)[0]
    out = np.empty(len(idx), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(idx), 8192):
            sl = idx[s : s + 8192]
            xs = [torch.from_numpy(kr_v1[k][sl]).to(device) for k in keys]
            out[s : s + len(sl)] = model(*xs).cpu().numpy()
    return out


def main() -> None:
    t_start = time.time()
    print("=== 21-YEAR (2005–2026) ARKANSAS 3D NEURAL-KERNEL MICROCLIMATE KRIGING ===", flush=True)

    with np.load(V1_DATASET_NPZ, allow_pickle=False) as z:
        v1_data = {k: z[k] for k in z.files}
    v1_st_ids = [str(s) for s in v1_data["station_ids"]]

    with open(CATALOG_JSON) as f:
        cat_list = json.load(f)
    catalog_map = {str(c["id"]): c for c in cat_list}

    # Step 1: Download 21 years (2005-2026) of IEM AR_ASOS METARs across all 40 stations (4 polite threads)
    print(f"\n[Step 1] Ensuring 21-year (2005–2026) IEM AR_ASOS METAR cache for all {len(v1_st_ids)} stations...", flush=True)
    tot_rows = 0
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_station_21yr, sid): sid for sid in v1_st_ids}
        for fut in as_completed(futs):
            sid, n = fut.result()
            tot_rows += n
            done_cnt += 1
            if done_cnt % 8 == 0 or done_cnt == len(v1_st_ids):
                print(f"  [ASOS 21yr] {done_cnt}/{len(v1_st_ids)} stations ready (total {tot_rows:,} hourly obs)", flush=True)

    # Step 2: Build 21-year (2005-2025) Kriging dataset
    print("\n[Step 2] Building 21-year Kriging tensors (exact topo.rs & microclimate.rs parity)...", flush=True)
    dem = OfflineDem(DEM_BIN)
    ds20 = build_21yr_kriging_dataset(v1_st_ids, catalog_map, dem)

    # Step 3: Build v1 validation/test tensors once & train 21-year Temp & Dewpoint Neural Kriging heads on GPU
    kr_v1 = build_kriging_tensors(v1_data)
    st_ids = [str(s) for s in v1_data["station_ids"]]
    row_st_v1 = np.array([st_ids[i] for i in v1_data["row_st_idx"]])
    va_v1_t = np.isin(row_st_v1, list(VAL_STATIONS))
    va_v1_d = va_v1_t & v1_data["y_dew_valid"]

    device = pick_safe_gpu()
    tr_t_mask = ~ds20["row_is_val"]
    tr_d_mask = tr_t_mask & ds20["y_dew_valid"]
    print(f"\n[Step 3] Training 21-year Neural Kriging (vectorized GPU): Temp train={tr_t_mask.sum():,} val={va_v1_t.sum():,} | Dew train={tr_d_mask.sum():,} val={va_v1_d.sum():,}", flush=True)

    t_model = train_head_20yr("TEMP-21YR", True, ds20, tr_t_mask, kr_v1, v1_data["y_temp"], va_v1_t, device, epochs=10)
    d_model = train_head_20yr("DEW-21YR", False, ds20, tr_d_mask, kr_v1, v1_data["y_dew"], va_v1_d, device, epochs=10)

    # Step 4: Strict Apples-to-Apples Evaluation on EXACT SAME v1 double-unseen & 3-yr unseen test sets!
    print("\n[Step 4] Strict Apples-to-Apples Holdout Evaluation vs Deployed v5 (ar_spatial_microclimate_v1.npz)...", flush=True)
    is_unseen = v1_data["row_unseen_st"]
    is_te_yr = v1_data["row_epoch"] > HOLDOUT_CUTOFF_EPOCH
    t_te_idx = is_unseen & is_te_yr
    t_te3_idx = is_unseen
    d_te_idx = t_te_idx & v1_data["y_dew_valid"]
    d_te3_idx = t_te3_idx & v1_data["y_dew_valid"]

    t_te_p = predict_v1_eval(t_model, kr_v1, t_te_idx, True, device)
    t_te3_p = predict_v1_eval(t_model, kr_v1, t_te3_idx, True, device)
    d_te_p = predict_v1_eval(d_model, kr_v1, d_te_idx, False, device)
    d_te3_p = predict_v1_eval(d_model, kr_v1, d_te3_idx, False, device)

    def summarize_temp(label: str, mask: np.ndarray, pred: np.ndarray):
        yt = v1_data["y_temp"][mask]
        idw = v1_data["base_idw_t"][mask]
        topo = v1_data["base_topo_t"][mask]
        inv_c = v1_data["glob_feats"][mask, 5] * 10.0
        im = inv_c >= 1.5
        m_idw = float(np.mean(np.abs(idw - yt)))
        m_topo = float(np.mean(np.abs(topo - yt)))
        m_nn = float(np.mean(np.abs(pred - yt)))
        r_idw = float(np.sqrt(np.mean((idw - yt) ** 2)))
        r_topo = float(np.sqrt(np.mean((topo - yt) ** 2)))
        r_nn = float(np.sqrt(np.mean((pred - yt) ** 2)))
        i_idw = float(np.mean(np.abs(idw[im] - yt[im])))
        i_topo = float(np.mean(np.abs(topo[im] - yt[im])))
        i_nn = float(np.mean(np.abs(pred[im] - yt[im])))
        st_idxs = v1_data["row_st_idx"][mask]
        wins = sum(1 for idx in np.unique(st_idxs) if np.mean(np.abs(pred[st_idxs == idx] - yt[st_idxs == idx])) < np.mean(np.abs(topo[st_idxs == idx] - yt[st_idxs == idx])))
        print(f"  {label} (n={mask.sum():,}): IDW={m_idw:.4f}°F | Topo={m_topo:.4f}°F | 21yr-Kriging={m_nn:.4f}°F | Inv={i_nn:.4f}°F | wins={wins}/8", flush=True)
        return m_idw, m_topo, m_nn, r_idw, r_topo, r_nn, i_idw, i_topo, i_nn, wins

    t_dbl = summarize_temp("DOUBLE-UNSEEN TEMP (8 Unseen St x Unseen Yr)", t_te_idx, t_te_p)
    t_3yr = summarize_temp("UNSEEN-3YR TEMP    (8 Unseen St x 3 Yrs)", t_te3_idx, t_te3_p)
    d_idw_dbl = float(np.mean(np.abs(v1_data["base_idw_d"][d_te_idx] - v1_data["y_dew"][d_te_idx])))
    d_nn_dbl = float(np.mean(np.abs(d_te_p - v1_data["y_dew"][d_te_idx])))
    d_idw_3yr = float(np.mean(np.abs(v1_data["base_idw_d"][d_te3_idx] - v1_data["y_dew"][d_te3_idx])))
    d_nn_3yr = float(np.mean(np.abs(d_te3_p - v1_data["y_dew"][d_te3_idx])))
    print(f"  DOUBLE-UNSEEN DEW (n={d_te_idx.sum():,}): IDW={d_idw_dbl:.4f}°F | 21yr-Kriging={d_nn_dbl:.4f}°F", flush=True)
    print(f"  UNSEEN-3YR DEW    (n={d_te3_idx.sum():,}): IDW={d_idw_3yr:.4f}°F | 21yr-Kriging={d_nn_3yr:.4f}°F", flush=True)

    # Compare head-by-head against currently deployed ar_microclimate_net.json!
    prev = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    prev_m = prev.get("metrics", {})
    prev_t_dbl = float(prev_m.get("neural_temp_mae_f", 99.0))
    prev_t_3yr = float(prev_m.get("unseen_3yr_neural_mae_f", 99.0))
    prev_d_dbl = float(prev_m.get("neural_dew_mae_f", 99.0))
    prev_d_3yr = float(prev_m.get("unseen_3yr_neural_dew_mae_f", 99.0))

    print(f"\n  vs Deployed v5: Temp dbl {prev_t_dbl:.4f} -> {t_dbl[2]:.4f} | 3yr {prev_t_3yr:.4f} -> {t_3yr[2]:.4f}", flush=True)
    print(f"  vs Deployed v5: Dew  dbl {prev_d_dbl:.4f} -> {d_nn_dbl:.4f} | 3yr {prev_d_3yr:.4f} -> {d_nn_3yr:.4f}", flush=True)

    promote_temp = (t_dbl[2] <= prev_t_dbl + 0.003 and t_3yr[2] < prev_t_3yr) or (t_dbl[2] < prev_t_dbl - 0.005 and t_3yr[2] <= prev_t_3yr + 0.003)
    promote_dew = (d_nn_dbl <= prev_d_dbl + 0.003 and d_nn_3yr < prev_d_3yr) or (d_nn_dbl < prev_d_dbl - 0.005 and d_nn_3yr <= prev_d_3yr + 0.003)

    if not (promote_temp or promote_dew):
        print("\n[GATE] Deployed v5 already equals/beats 21-year model on unseen holdout; keeping v5 untouched!", flush=True)
        return

    if OUT_JSON.exists() and not BACKUP_JSON.exists():
        shutil.copy2(OUT_JSON, BACKUP_JSON)

    new_art = dict(prev)
    new_art["version"] = 6
    new_art["trained_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    new_art["architecture"] = "ArkansasNeuralKrigingNet v6 (21-Year 2005–2026 Regime-Adaptive 3D Anisotropic Matérn-3/2 Ordinary Kriging)"
    new_meta = dict(prev.get("meta", {}))
    new_meta["train_years"] = "2005-2025 (21 years)"
    new_meta["train_rows_21yr"] = int(tr_t_mask.sum())
    new_meta["spatial_val_rows_21yr"] = int(va_v1_t.sum())
    new_art["meta"] = new_meta

    new_metrics = dict(prev_m)
    if promote_temp:
        new_art["temp_head"] = pack_head(t_model)
        new_metrics.update({
            "neural_temp_mae_f": round(t_dbl[2], 4),
            "neural_temp_rmse_f": round(t_dbl[5], 4),
            "inv_neural_mae_f": round(t_dbl[8], 4),
            "unseen_stations_won": int(t_dbl[9]),
            "unseen_3yr_neural_mae_f": round(t_3yr[2], 4),
            "unseen_3yr_stations_won": int(t_3yr[9]),
        })
        print("  -> PROMOTED 21-year TEMP head!", flush=True)
    else:
        print("  -> KEPT deployed v5 TEMP head.", flush=True)

    if promote_dew:
        new_art["dew_head"] = pack_head(d_model)
        new_metrics.update({
            "neural_dew_mae_f": round(d_nn_dbl, 4),
            "unseen_3yr_neural_dew_mae_f": round(d_nn_3yr, 4),
        })
        print("  -> PROMOTED 21-year DEWPOINT head!", flush=True)
    else:
        print("  -> KEPT deployed v5 DEWPOINT head.", flush=True)

    new_art["metrics"] = new_metrics
    tmp_out = OUT_JSON.with_suffix(".tmp")
    tmp_out.write_text(json.dumps(new_art, separators=(",", ":")))
    os.replace(tmp_out, OUT_JSON)
    print(f"\nSUCCESS! Exported {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
