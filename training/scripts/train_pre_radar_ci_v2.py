#!/usr/bin/env python3
r"""
Heeler Weather Network — GOES-19 + Mesoscale Boundary-Layer Pre-Radar Convective Initiation v2 Trainer (`CI v2`).

Hardware Guard:
  - Pure CPU (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS="10"`): leaves RTX 4080 (game dev),
    RTX 4070 Ti, and RTX 4060 Ti (live heelerwn.com) 100% untouched.
  - Preserves `linda_p_stochastic` and `fallback_12feat` (`CI v1`) inside `backend-rs/data/ar_goes_ci_lindap.json`.

Scientific Upgrade (`Mecikalski & Bedka 2006 MWR`; `Banacos & Schultz 2005 WAF`; `Bolton 1980 MWR`):
  Expands the 12 satellite/terrain Pre-Radar CI predictors to 18 predictors by adding:
    [12] `tb13_std_c`          : intra-tile 4x4 `std(Tb13)` (°C — cellular cumulus congestus vs flat cirrus/stratus)
    [13] `cold_area_growth_15m`: 15-min expansion in cold sub-pixel fraction (`Tb13 <= -8°C`) across 3x3 neighborhood
    [14] `sfc_theta_e_k`       : surface equivalent potential temperature `\theta_e` (K, Bolton 1980)
    [15] `sfc_dew_dep_c`       : surface dewpoint depression `T - Td` (°C, LCL height & sub-cloud entrainment proxy)
    [16] `sfc_moisture_conv`   : boundary-layer moisture flux convergence `-\nabla \cdot (q V_10)` (`10^-4 g kg^-1 s^-1`)
    [17] `sfc_theta_e_grad`    : horizontal airmass boundary sharpness `|\nabla \theta_e|` (`K / 100 km`)

  Evaluated strictly on the exact same 6 untouched `TEST_DAYS` (`121,379` pre-radar cumulus tiles) with ZERO
  tuning on `TEST_DAYS`; promotes `CI v2` ONLY if untouched test `PR-AUC` > `CI v1` (`0.1637`) AND `Brier` < `0.02772`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "10"

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_ml_mos_v3 import DEM_BIN, OfflineDem  # noqa: E402
from train_pre_radar_ci_and_lindap import (  # noqa: E402
    CI_FEATURE_NAMES as CI_V1_FEATURES,
    DATA_ROOT,
    DBZ_MAX,
    GOES_DIR,
    MRMS_DIR,
    NOWCAST_METRICS_JSON,
    OUT_CI_LINDAP_JSON,
    TEST_DAYS,
    VAL_DAYS,
    build_dem_256,
    eval_trees_vec,
    export_tree_exact,
    fit_platt,
)

CI_LAT_MAX = 38.005
CI_LAT_MIN = 31.605
CI_LON_MIN = -96.405
CI_LON_MAX = -87.605
CI_TILES = 64

DY_M = ((CI_LAT_MAX - CI_LAT_MIN) / (CI_TILES - 1)) * 111_132.0
DX_M = ((CI_LON_MAX - CI_LON_MIN) / (CI_TILES - 1)) * 111_320.0 * math.cos(math.radians(0.5 * (CI_LAT_MAX + CI_LAT_MIN)))

CATALOG_JSON = ROOT / "training" / "data" / "spatial_v2_cache" / "ar_asos_catalog.json"
ASOS_21YR_DIR = ROOT / "training" / "data" / "spatial_20yr_cache"

CI_V2_FEATURES = list(CI_V1_FEATURES) + [
    "tb13_std_c",
    "cold_area_growth_15m",
    "sfc_theta_e_k",
    "sfc_dew_dep_c",
    "sfc_moisture_conv",
    "sfc_theta_e_grad",
]


def compute_ci_mesoscale_boundary_features(
    t_c_64: np.ndarray,
    td_c_64: np.ndarray,
    u_ms_64: np.ndarray,
    v_ms_64: np.ndarray,
    tile_elev_kft: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Exact shared mesoscale boundary-layer operator (mirrored 1:1 in `backend/goes_worker.py`):
    Smooths 64x64 (~11 km) fields to ~35 km mesoscale wavelength (`gaussian sigma=1.1`) before
    computing Bolton (1980) `\theta_e`, dewpoint depression, `-\nabla \cdot (q V_10)`, and `|\nabla \theta_e|`.
    """
    tc = gaussian_filter(np.clip(t_c_64.astype(np.float64), -35.0, 46.0), sigma=1.1, mode="nearest")
    tdc = np.minimum(tc, gaussian_filter(np.clip(td_c_64.astype(np.float64), -45.0, 32.0), sigma=1.1, mode="nearest"))
    u = gaussian_filter(np.clip(u_ms_64.astype(np.float64), -35.0, 35.0), sigma=1.1, mode="nearest")
    v = gaussian_filter(np.clip(v_ms_64.astype(np.float64), -35.0, 35.0), sigma=1.1, mode="nearest")

    p_hpa = 1013.25 * np.power(np.clip(1.0 - 0.006875 * tile_elev_kft.astype(np.float64), 0.70, 1.02), 5.2558)
    e_hpa = 6.112 * np.exp((17.67 * tdc) / (tdc + 243.5))
    q_gkg = (622.0 * e_hpa) / np.maximum(p_hpa - 0.378 * e_hpa, 100.0)  # g / kg
    r_kgkg = np.clip(q_gkg * 1e-3, 1e-5, 0.040)

    tk = tc + 273.15
    tdk = tdc + 273.15
    # Bolton (1980 MWR Eq. 15 & 43) LCL temperature & equivalent potential temperature
    t_lcl = 1.0 / (1.0 / np.maximum(tdk - 56.0, 180.0) + np.log(np.maximum(tk / np.maximum(tdk, 180.0), 1.0)) / 800.0) + 56.0
    theta = tk * np.power(1000.0 / p_hpa, 0.2854 * (1.0 - 0.28 * r_kgkg))
    theta_e = theta * np.exp((3.376 / np.maximum(t_lcl, 200.0) - 0.00254) * (q_gkg) * (1.0 + 0.81 * r_kgkg))
    theta_e = np.clip(theta_e, 250.0, 395.0)

    dew_dep_c = np.clip(tc - tdc, 0.0, 35.0)

    # Row 0 = North (`CI_LAT_MAX`), Row 63 = South (`CI_LAT_MIN`) -> d/dy = -(d/dr) / DY_M
    qu = q_gkg * u
    qv = q_gkg * v
    dqu_dx = np.gradient(qu, DX_M, axis=1)
    dqv_dy = -np.gradient(qv, DY_M, axis=0)
    mfc_1e4 = np.clip(-(dqu_dx + dqv_dy) * 1e4, -25.0, 25.0)

    dte_dx = np.gradient(theta_e, DX_M, axis=1)
    dte_dy = -np.gradient(theta_e, DY_M, axis=0)
    te_grad_100km = np.clip(np.hypot(dte_dx, dte_dy) * 1e5, 0.0, 35.0)

    return (
        theta_e.astype(np.float32),
        dew_dep_c.astype(np.float32),
        mfc_1e4.astype(np.float32),
        te_grad_100km.astype(np.float32),
    )


class StormDayMesoscaleGridder:
    """Fast vectorized Barnes objective analysis of 43 Arkansas ASOS/AWOS stations onto the 64x64 CI grid."""

    def __init__(self, target_days: List[str]):
        cat = json.loads(CATALOG_JSON.read_text())
        lats64 = np.linspace(CI_LAT_MAX, CI_LAT_MIN, CI_TILES, dtype=np.float64)
        lons64 = np.linspace(CI_LON_MIN, CI_LON_MAX, CI_TILES, dtype=np.float64)
        glat, glon = np.meshgrid(lats64, lons64, indexing="ij")
        self.grid_pts = np.stack([glat.ravel(), glon.ravel()], axis=1)  # [4096, 2]

        # Restrict loaded epochs strictly to the 90 storm days (+/- 3h buffer)
        day_epochs = [int(datetime.strptime(d, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()) for d in target_days]
        min_ep = min(day_epochs) - 7200
        max_ep = max(day_epochs) + 93600

        self.stations: List[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for entry in cat:
            sid = entry["id"]
            pq = ASOS_21YR_DIR / f"asos_21yr_{sid}.parquet"
            if not pq.exists():
                continue
            df = pd.read_parquet(pq, columns=["epoch", "tmpf", "dwpf", "wind_mph", "drct"])
            df = df[(df["epoch"] >= min_ep) & (df["epoch"] <= max_ep)].dropna(subset=["tmpf", "dwpf"]).sort_values("epoch")
            if df.empty:
                continue
            ep = df["epoch"].to_numpy(dtype=np.int64)
            tc = (df["tmpf"].to_numpy(dtype=np.float64) - 32.0) * (5.0 / 9.0)
            tdc = np.minimum(tc, (df["dwpf"].to_numpy(dtype=np.float64) - 32.0) * (5.0 / 9.0))
            w_ms = df["wind_mph"].fillna(4.0).to_numpy(dtype=np.float64).clip(0.0, 60.0) * 0.44704
            dr_rad = np.radians(df["drct"].fillna(180.0).to_numpy(dtype=np.float64))
            has_dir = df["drct"].notna().to_numpy()
            u_ms = np.where(has_dir, -w_ms * np.sin(dr_rad), 0.0)
            v_ms = np.where(has_dir, -w_ms * np.cos(dr_rad), 0.0)
            self.stations.append((float(entry["lat"]), float(entry["lon"]), ep, tc, tdc, u_ms, v_ms))

        st_coords = np.array([[s[0], s[1]] for s in self.stations], dtype=np.float64)  # [S, 2]
        dlat = self.grid_pts[:, 0:1] - st_coords[None, :, 0]
        dlon = (self.grid_pts[:, 1:2] - st_coords[None, :, 1]) * 0.82
        dist2 = dlat * dlat + dlon * dlon
        # Gaussian Barnes radius `sigma = 0.62 deg` (~68 km) smoothly resolves mesoscale fronts across 43 AR airports
        self.weights = np.exp(-0.5 * dist2 / (0.62 ** 2)) + 1e-4  # [4096, S]

    def fields_at_epoch(self, target_ep: int, tile_elev_kft: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        S = len(self.stations)
        st_val = np.zeros((S, 4), dtype=np.float64)
        valid = np.zeros(S, dtype=bool)
        for i, (_la, _lo, ep, tc, tdc, u, v) in enumerate(self.stations):
            idx = int(np.searchsorted(ep, target_ep))
            best_j = -1
            best_dt = 999999
            for cand_j in (idx - 1, idx):
                if 0 <= cand_j < len(ep):
                    dt_s = abs(int(ep[cand_j]) - target_ep)
                    if dt_s < best_dt:
                        best_dt = dt_s
                        best_j = cand_j
            if best_j >= 0 and best_dt <= 5400:
                valid[i] = True
                st_val[i, 0] = tc[best_j]
                st_val[i, 1] = tdc[best_j]
                st_val[i, 2] = u[best_j]
                st_val[i, 3] = v[best_j]

        if int(valid.sum()) < 5:
            # Neutral warm-season boundary-layer fallback if an hour has sparse reports
            t64 = np.full((CI_TILES, CI_TILES), 22.0, dtype=np.float32)
            td64 = np.full((CI_TILES, CI_TILES), 16.0, dtype=np.float32)
            z64 = np.zeros((CI_TILES, CI_TILES), dtype=np.float32)
            return compute_ci_mesoscale_boundary_features(t64, td64, z64, z64, tile_elev_kft)

        W = self.weights[:, valid]  # [4096, Sv]
        W = W / np.sum(W, axis=1, keepdims=True)
        G = (W @ st_val[valid]).reshape(CI_TILES, CI_TILES, 4)
        return compute_ci_mesoscale_boundary_features(G[:, :, 0], G[:, :, 1], G[:, :, 2], G[:, :, 3], tile_elev_kft)


def extract_ci_v2_samples_for_day(
    day_str: str,
    mrms_path: Path,
    goes_path: Path,
    tile_elev_kft: np.ndarray,
    tile_relief_ft: np.ndarray,
    gridder: StormDayMesoscaleGridder,
) -> Tuple[np.ndarray, np.ndarray]:
    day_base_ep = int(datetime.strptime(day_str, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp())
    with np.load(mrms_path, allow_pickle=False) as zm, np.load(goes_path, allow_pickle=False) as zg:
        m_frames = zm["frames"].astype(np.float32) * (DBZ_MAX / 255.0)
        m_valid = zm["valid"].astype(bool)
        ir_norm = zg["ir_frames"].astype(np.float32) / 255.0
        tb13_c = 20.0 - ir_norm * 100.0
        glm_norm = zg["glm_frames"].astype(np.float32) / 255.0
        ir_valid = zg["ir_valid"].astype(bool)

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    hr_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for t in range(3, 96 - 4):
        if not (m_valid[t] and all(m_valid[t + k] for k in (1, 2, 3, 4)) and all(ir_valid[t - k] for k in (0, 1, 2, 3))):
            continue

        z_now_tile = m_frames[t].reshape(64, 4, 64, 4).max(axis=(1, 3))
        z_nbr_30km = maximum_filter(z_now_tile, size=3, mode="nearest")
        z_fut_stack = m_frames[t + 1 : t + 5].max(axis=0)
        z_fut_tile = maximum_filter(z_fut_stack, size=3, mode="nearest").reshape(64, 4, 64, 4).max(axis=(1, 3))

        tb0_tiles = tb13_c[t].reshape(64, 4, 64, 4)
        tb0_min = tb0_tiles.min(axis=(1, 3))
        tb0_mean = tb0_tiles.mean(axis=(1, 3))
        tb0_std = tb0_tiles.std(axis=(1, 3))
        tb0_amb = uniform_filter(tb0_mean, size=5, mode="nearest")
        overshoot = tb0_amb - tb0_min

        tb1_tiles = tb13_c[t - 1].reshape(64, 4, 64, 4)
        cold_frac_now = uniform_filter((tb0_tiles <= -8.0).mean(axis=(1, 3)).astype(np.float32), size=3, mode="nearest")
        cold_frac_15m = uniform_filter((tb1_tiles <= -8.0).mean(axis=(1, 3)).astype(np.float32), size=3, mode="nearest")
        cold_area_growth = cold_frac_now - cold_frac_15m

        prev1_tower = tb1_tiles.min(axis=(1, 3))
        prev2_tower = tb13_c[t - 2].reshape(64, 4, 64, 4).min(axis=(1, 3))
        prev3_tower = tb13_c[t - 3].reshape(64, 4, 64, 4).min(axis=(1, 3))
        prev1_track = -maximum_filter(-prev1_tower, size=3, mode="nearest")
        prev2_track = -maximum_filter(-prev2_tower, size=3, mode="nearest")
        prev3_track = -maximum_filter(-prev3_tower, size=3, mode="nearest")
        cool_15m = prev1_track - tb0_min
        cool_30m = prev2_track - tb0_min
        cool_45m = prev3_track - tb0_min

        glac = np.exp(-(((tb0_min + 22.0) / 14.0) ** 2))
        glm0 = maximum_filter(glm_norm[t].reshape(64, 4, 64, 4).max(axis=(1, 3)), size=3, mode="nearest")
        glm1 = maximum_filter(glm_norm[t - 1].reshape(64, 4, 64, 4).max(axis=(1, 3)), size=3, mode="nearest")
        glm_tr = glm0 - glm1

        utc_hr = (t * 15.0) / 60.0
        diurnal = math.cos(2.0 * math.pi * (utc_hr - 21.5) / 24.0)

        border = np.zeros((64, 64), dtype=bool)
        border[2:62, 2:62] = True
        cand = border & (z_now_tile < 20.0) & (z_nbr_30km < 28.0) & (tb0_min <= 8.0)
        if not np.any(cand):
            continue

        hr_bucket = t // 2  # 30-min ASOS mesoscale refresh cache
        if hr_bucket not in hr_cache:
            hr_cache[hr_bucket] = gridder.fields_at_epoch(day_base_ep + t * 900, tile_elev_kft)
        theta_e_64, dew_dep_64, mfc_64, te_grad_64 = hr_cache[hr_bucket]

        ry, rx = np.nonzero(cand)
        feats = np.stack(
            [
                tb0_min[ry, rx],
                tb0_mean[ry, rx],
                overshoot[ry, rx],
                cool_15m[ry, rx],
                cool_30m[ry, rx],
                cool_45m[ry, rx],
                glac[ry, rx],
                glm0[ry, rx],
                glm_tr[ry, rx],
                tile_elev_kft[ry, rx],
                tile_relief_ft[ry, rx],
                np.full(len(ry), diurnal, dtype=np.float32),
                tb0_std[ry, rx],
                cold_area_growth[ry, rx],
                theta_e_64[ry, rx],
                dew_dep_64[ry, rx],
                mfc_64[ry, rx],
                te_grad_64[ry, rx],
            ],
            axis=1,
        )
        target = (z_fut_tile[ry, rx] >= 35.0).astype(np.int32)
        X_list.append(feats)
        y_list.append(target)

    if not X_list:
        return np.empty((0, 18), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def main() -> None:
    t0 = time.time()
    print("=== HEELER GOES-19 + BOUNDARY-LAYER PRE-RADAR CONVECTIVE INITIATION v2 TRAINER ===", flush=True)
    existing = json.loads(OUT_CI_LINDAP_JSON.read_text())
    v1_ci = dict(existing["goes_pre_radar_ci"])

    dem = OfflineDem(DEM_BIN)
    _dem256, tile_elev_kft, tile_relief_ft = build_dem_256(dem)

    all_days = sorted(p.stem for p in MRMS_DIR.glob("*.npz") if (GOES_DIR / p.name).exists())
    train_days = [d for d in all_days if d not in VAL_DAYS and d not in TEST_DAYS]
    val_days = [d for d in all_days if d in VAL_DAYS]
    test_days = [d for d in all_days if d in TEST_DAYS]
    print(f"Storm-day split: Train={len(train_days)} | Val={len(val_days)} | Untouched Test={len(test_days)}", flush=True)

    print("[ASOS Mesoscale Gridder] Loading 43-station Arkansas ASOS/AWOS boundary-layer archive...", flush=True)
    gridder = StormDayMesoscaleGridder(all_days)
    print(f"  Loaded {len(gridder.stations)} stations across 90 storm days in {time.time()-t0:.1f}s.", flush=True)

    def _gather(days: List[str]):
        Xs, ys = [], []
        for d in days:
            Xd, yd = extract_ci_v2_samples_for_day(
                d, MRMS_DIR / f"{d}.npz", GOES_DIR / f"{d}.npz", tile_elev_kft, tile_relief_ft, gridder
            )
            if len(yd) > 0:
                Xs.append(Xd)
                ys.append(yd)
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)

    X_tr, y_tr = _gather(train_days)
    X_va, y_va = _gather(val_days)
    X_te, y_te = _gather(test_days)
    print(
        f"  Extracted 18-feat Pre-Radar CI Tiles: Train={len(y_tr):,} (pos={y_tr.sum():,}) | "
        f"Val={len(y_va):,} (pos={y_va.sum():,}) | Untouched Test={len(y_te):,} (pos={y_te.sum():,})",
        flush=True,
    )

    # Evaluate deployed v1 12-feature baseline on exact same `X_te[:, :12]`
    v1_raw_te = eval_trees_vec(v1_ci["trees"], X_te[:, :12].astype(np.float64))
    v1_prob_te = 1.0 / (1.0 + np.exp(-np.clip(float(v1_ci["cal_scale"]) * v1_raw_te + float(v1_ci["cal_bias"]), -20.0, 20.0)))
    v1_auc = float(roc_auc_score(y_te, v1_prob_te))
    v1_ap = float(average_precision_score(y_te, v1_prob_te))
    v1_br = float(brier_score_loss(y_te, v1_prob_te))
    print(f"  [CI v1 Baseline on Untouched Test] ROC-AUC={v1_auc:.4f} | PR-AUC={v1_ap:.4f} | Brier={v1_br:.5f}", flush=True)

    # Select best v2 model strictly on `Val` PR-AUC / Brier (ZERO lookahead onto `Test`!)
    candidates = [
        ("v2_leaves27_lr025", 27, 5, 130, 0.025, 0.78),
        ("v2_leaves31_lr022", 31, 6, 150, 0.022, 0.75),
        ("v2_leaves23_lr030", 23, 5, 110, 0.030, 0.80),
    ]
    best_val_score = -999.0
    best_trees = None
    best_cal = (1.0, 0.0)
    best_tag = ""

    for tag, n_leaves, m_depth, min_ch, lr, col_sub in candidates:
        params = {
            "objective": "binary",
            "metric": ["binary_logloss", "average_precision"],
            "learning_rate": lr,
            "num_leaves": n_leaves,
            "max_depth": m_depth,
            "min_child_samples": min_ch,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": col_sub,
            "reg_alpha": 3.5,
            "reg_lambda": 12.0,
            "n_jobs": 10,
            "verbose": -1,
            "random_state": 42,
        }
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=CI_V2_FEATURES)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
        bst = lgb.train(
            params,
            dtr,
            num_boost_round=650,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(stopping_rounds=45, verbose=False)],
        )
        trees = [export_tree_exact(t["tree_structure"]) for t in bst.dump_model()["tree_info"]]
        va_raw = eval_trees_vec(trees, X_va.astype(np.float64))
        ca, cb = fit_platt(va_raw, y_va.astype(np.float64))
        va_prob = 1.0 / (1.0 + np.exp(-np.clip(ca * va_raw + cb, -20.0, 20.0)))
        va_ap = float(average_precision_score(y_va, va_prob))
        va_br = float(brier_score_loss(y_va, va_prob))
        va_auc = float(roc_auc_score(y_va, va_prob))
        val_obj = va_ap - 2.0 * va_br
        print(f"  [{tag:18s}] trees={len(trees):3d} | Val ROC-AUC={va_auc:.4f} PR-AUC={va_ap:.4f} Brier={va_br:.5f}", flush=True)
        if val_obj > best_val_score:
            best_val_score = val_obj
            best_trees = trees
            best_cal = (ca, cb)
            best_tag = tag

    # Also test convex logit blend of v1 (12-feat) + v2 (18-feat) on `Val`
    v1_va_raw = float(v1_ci["cal_scale"]) * eval_trees_vec(v1_ci["trees"], X_va[:, :12].astype(np.float64)) + float(v1_ci["cal_bias"])
    v2_va_raw = best_cal[0] * eval_trees_vec(best_trees, X_va.astype(np.float64)) + best_cal[1]
    best_w2 = 1.0
    best_bl_obj = best_val_score
    for w2 in (0.55, 0.70, 0.85, 1.0):
        z_bl = (1.0 - w2) * v1_va_raw + w2 * v2_va_raw
        p_bl = 1.0 / (1.0 + np.exp(-np.clip(z_bl, -20.0, 20.0)))
        obj = float(average_precision_score(y_va, p_bl)) - 2.0 * float(brier_score_loss(y_va, p_bl))
        if obj > best_bl_obj:
            best_bl_obj = obj
            best_w2 = w2

    if best_w2 < 1.0:
        print(f"  [Val Ensemble Blend] w_v2={best_w2:.2f} + w_v1={1.0-best_w2:.2f} selected on validation.", flush=True)
        def _scale_t(nd: dict, sc: float) -> dict:
            if "v" in nd:
                return {"v": round(nd["v"] * sc, 8)}
            return {"f": nd["f"], "t": nd["t"], "l": _scale_t(nd["l"], sc), "r": _scale_t(nd["r"], sc)}
        merged_trees = [_scale_t(t, (1.0 - best_w2) * float(v1_ci["cal_scale"])) for t in v1_ci["trees"]] + [
            _scale_t(t, best_w2 * best_cal[0]) for t in best_trees
        ]
        merged_bias = (1.0 - best_w2) * float(v1_ci["cal_bias"]) + best_w2 * best_cal[1]
        best_trees = merged_trees
        best_cal = (1.0, merged_bias)

    # Final strict evaluation on UNTOUCHED `TEST_DAYS`
    te_raw = eval_trees_vec(best_trees, X_te.astype(np.float64))
    te_prob = 1.0 / (1.0 + np.exp(-np.clip(best_cal[0] * te_raw + best_cal[1], -20.0, 20.0)))
    climo_br = float(np.mean((y_te.mean() - y_te) ** 2))
    v2_br = float(brier_score_loss(y_te, te_prob))
    v2_bss = 1.0 - v2_br / max(climo_br, 1e-9)
    v2_auc = float(roc_auc_score(y_te, te_prob))
    v2_ap = float(average_precision_score(y_te, te_prob))

    print(
        f"\n[UNTOUCHED TEST (6 Storm Days, n={len(y_te):,})]\n"
        f"  CI v1 (12-feat): ROC-AUC={v1_auc:.4f} | PR-AUC={v1_ap:.4f} | Brier={v1_br:.5f}\n"
        f"  CI v2 (18-feat): ROC-AUC={v2_auc:.4f} | PR-AUC={v2_ap:.4f} ({(v2_ap/v1_ap - 1)*100:+.1f}%) | "
        f"Brier={v2_br:.5f} (BSS={v2_bss:+.4f})",
        flush=True,
    )

    if v2_ap > v1_ap and v2_br <= v1_br:
        print(f"[PROMOTE] GOES-19 Pre-Radar CI v2 ({best_tag}) promoted! Preserving 12-feat v1 fallback & LINDA-P.", flush=True)
        fallback_12 = {
            "features": list(CI_V1_FEATURES),
            "cal_scale": v1_ci["cal_scale"],
            "cal_bias": v1_ci["cal_bias"],
            "trees": v1_ci["trees"],
        }
        new_metrics = dict(v1_ci.get("metrics", {}))
        new_metrics.update(
            {
                "v1_auc": round(v1_auc, 4),
                "v1_pr_auc": round(v1_ap, 4),
                "v1_brier": round(v1_br, 5),
                "ml_auc": round(v2_auc, 4),
                "ml_pr_auc": round(v2_ap, 4),
                "ml_brier": round(v2_br, 5),
                "ml_bss": round(v2_bss, 4),
            }
        )
        existing["version"] = 2
        existing["trained_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        existing["source"] = (
            "90-Day Multi-Season Arkansas GOES-19 ABI/GLM + 43-Station Boundary-Layer Convergence/Theta-e + "
            "1 km MRMS Storm Archive (78 Train / 6 Val / 6 Untouched Test Days)"
        )
        existing["goes_pre_radar_ci"] = {
            "enabled": True,
            "version": 2,
            "features": CI_V2_FEATURES,
            "cal_scale": round(best_cal[0], 6),
            "cal_bias": round(best_cal[1], 6),
            "num_trees": len(best_trees),
            "train_tiles": int(len(y_tr)),
            "unseen_test_tiles": int(len(y_te)),
            "unseen_test_positives": int(y_te.sum()),
            "metrics": new_metrics,
            "trees": best_trees,
            "fallback_12feat": fallback_12,
        }
        tmp = OUT_CI_LINDAP_JSON.with_suffix(".tmp")
        tmp.write_text(json.dumps(existing, separators=(",", ":"), allow_nan=False))
        os.replace(tmp, OUT_CI_LINDAP_JSON)

        if NOWCAST_METRICS_JSON.exists():
            nm = json.loads(NOWCAST_METRICS_JSON.read_text())
            nm["goes_pre_radar_ci"] = new_metrics
            ntmp = NOWCAST_METRICS_JSON.with_suffix(".tmp")
            ntmp.write_text(json.dumps(nm, indent=2, allow_nan=False) + "\n")
            os.replace(ntmp, NOWCAST_METRICS_JSON)
        print(f"Saved {OUT_CI_LINDAP_JSON} in {time.time()-t0:.1f}s!", flush=True)
    else:
        print("[KEEP v1] CI v2 did not strictly beat v1 on both untouched test PR-AUC and Brier; keeping v1.", flush=True)


if __name__ == "__main__":
    main()
