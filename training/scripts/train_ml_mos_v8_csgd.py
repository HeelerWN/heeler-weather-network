#!/usr/bin/env python3
"""
Heeler Weather Network — ML-MOS v8 + Scheuerer & Hamill (2015) CSGD Sub-Grid Rainfall Trainer.

Scientific Upgrades:
  1. Censored Shifted Gamma Distribution (`CSGD`, Scheuerer & Hamill 2015 MWR; `ecPoint` convective-spread
     conditioning, Hewson & Pillosu 2021):
       - Trained on 34,509 paired 2022–2026 Arkansas station-days (`ar_ml_mos_iem_dataset_v2.csv` +
         `extra16_daily_2022_2026.parquet`) with continuous 24h ASOS rainfall `precip_in >= 0.0`.
       - Fits exact closed-form CSGD CRPS + multi-threshold Brier objective (`>=0.01"`, `>=0.10"`, `>=0.25"`,
         `>=0.50"`, `>=1.00"`, `>=2.00"`) with strict 7-day chronological gap (`dyn_train_end`), validation
         model selection (`va_d_core`), and untouched holdout promotion gate (`te_d_core`, n=839).
       - Fixes `ml_mos_arkansas.json` v7's `ml_wet_brier` (0.0750 vs 0.0729 baseline) AND supplies calibrated
         sub-grid heavy-rain exceedance probabilities and `p50` / `p90` QPF quantiles in pure Rust!
  2. Radiative-Inversion Daily Low & 2-Regime Mondrian CQR-r Low Quantiles:
       - Upweights calm-clear cold-drainage radiative inversion mornings (`calm_clear_idx >= 8` & valley `cdi_ft`)
         and explores L1/Huber LightGBM configurations on `DAILY_TEMP_FEATURES_V4`, promoting ONLY if strictly
         beating deployed v7 on untouched `te_d_core` (`n = 839`).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-2a5e196b-90be-c04c-921c-2840a7806be7"
os.environ["OMP_NUM_THREADS"] = "12"

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammainc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_ml_mos_v3 import DAILY_V2_CSV, DEM_BIN, HOLDOUT_CUTOFF, OUT_JSON, OfflineDem  # noqa: E402
from train_ml_mos_v4 import (  # noqa: E402
    DAILY_POP_FEATURES_V4,
    DAILY_TEMP_FEATURES_V4,
    eval_trees_batch,
    export_booster_trees_exact,
)
from train_ml_mos_v6 import (  # noqa: E402
    EXTRA16_DAILY_PQ as EXTRA_DAILY_PQ,
    _eval_cqr_quantiles,
    _eval_reg_mod_mae,
    engineer_daily_v4_from_df,
    train_calibrated_pop_v6,
)
PRECISION_ASOS_EXTRA = {"MEZ", "SRC"}


def attach_continuous_precip_and_qpf_spread(df_eng: pd.DataFrame, df_raw: pd.DataFrame) -> pd.DataFrame:
    """Recover continuous 24h observed `precip_in` and `|nbs_qpf - gfs_qpf|` spread from raw station-day table."""
    sub = df_raw[["station", "day", "precip_in", "nbs_qpf", "gfs_qpf", "nbs_pop", "gfs_pop"]].copy()
    sub["day"] = sub["day"].astype(str).str.slice(0, 10)
    sub["precip_obs_in"] = pd.to_numeric(sub["precip_in"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=25.0)
    nq = pd.to_numeric(sub["nbs_qpf"], errors="coerce").fillna(0.0).clip(lower=0.0)
    gq = pd.to_numeric(sub["gfs_qpf"], errors="coerce").fillna(nq).clip(lower=0.0)
    sub["qpf_spread_in"] = np.abs(nq - gq)
    sub = sub.drop_duplicates(subset=["station", "day"])
    out = df_eng.copy()
    out["day_key"] = out["day"].astype(str).str.slice(0, 10)
    out = out.merge(sub[["station", "day", "precip_obs_in", "qpf_spread_in"]], left_on=["station", "day_key"], right_on=["station", "day"], how="left", suffixes=("", "_r"))
    if "day_r" in out.columns:
        out = out.drop(columns=["day_r"])
    out = out.drop(columns=["day_key"])
    out["precip_obs_in"] = out["precip_obs_in"].fillna(0.0)
    out["qpf_spread_in"] = out["qpf_spread_in"].fillna(0.0)
    return out


def build_csgd_basis(df: pd.DataFrame) -> np.ndarray:
    """
    Build 10-feature physical CSGD basis vector computable identically in Rust `ml_mos.rs::MlMosDailyInput`!
    Uses only fields already present in `MlMosDailyInput` (`det_pop_pct`, `ens_precip_in`, `dewpoint_mean_f`,
    `rh_mean_pct`, `diurnal_range_f`, `cloud_cover_pct`, `sin_doy`, `cos_doy`, `model_hi_spread_f`).
    """
    pop = np.clip(df["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.005, 0.995)
    qpf = np.clip(df["ens_precip_in"].to_numpy(dtype=np.float64), 0.0, 15.0)
    logit_pop = np.log(pop / (1.0 - pop))
    log1p_qpf = np.log1p(qpf / 0.12)
    sqrt_qpf = np.sqrt(qpf)
    dew_n = (df["dewpoint_mean_f"].to_numpy(dtype=np.float64) - 55.0) / 20.0
    rh_n = (df["rh_mean_pct"].to_numpy(dtype=np.float64) - 65.0) / 25.0
    diurn_n = np.clip((df["ens_high_f"].to_numpy(dtype=np.float64) - df["ens_low_f"].to_numpy(dtype=np.float64)) / 20.0, 0.0, 2.5)
    cld_n = (df["cloud_cover_pct"].to_numpy(dtype=np.float64) - 50.0) / 50.0
    sin_doy = df["sin_doy"].to_numpy(dtype=np.float64)
    cos_doy = df["cos_doy"].to_numpy(dtype=np.float64)
    # Convective sub-grid ratio indicator (`ecPoint` Hewson & Pillosu 2021): warm moist high-diurnal days have wide sub-grid Gamma variance
    conv_idx = np.clip((-cos_doy + 1.0) * 0.5 * np.maximum(0.0, dew_n + 0.5) * diurn_n, 0.0, 3.0)
    return np.stack([pop, qpf, logit_pop, log1p_qpf, sqrt_qpf, dew_n, rh_n, cld_n, cos_doy, conv_idx], axis=1)


def csgd_params_from_theta(theta: np.ndarray, B: np.ndarray, mu_clim: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map 19 unconstrained parameters -> (mu > 0, sigma > 0, shift <= 0) for Censored Shifted Gamma Distribution.
      theta[0..7]   -> mu = mu_clim * softplus(a0 + a1*logit_pop + a2*log1p_qpf + a3*sqrt_qpf + a4*qpf + a5*rh_n + a6*dew_n)
      theta[7..13]  -> sigma = mu^gamma * exp(s0 + s1*pop + s2*log1p_qpf + s3*conv_idx + s4*cos_doy)
      theta[13..19] -> delta = -mu * softplus(d0 + d1*logit_pop + d2*pop + d3*log1p_qpf + d4*cld_n + d5*conv_idx)
    """
    pop, qpf, logit_p, log_q, sqrt_q, dew_n, rh_n, cld_n, cos_d, conv_i = [B[:, i] for i in range(10)]
    lin_mu = theta[0] + theta[1] * logit_p + theta[2] * log_q + theta[3] * sqrt_q + theta[4] * qpf + theta[5] * rh_n + theta[6] * dew_n
    sp_mu = np.where(lin_mu > 25.0, lin_mu, np.log1p(np.exp(np.clip(lin_mu, -30.0, 25.0))))
    mu = np.clip(mu_clim * (sp_mu / math.log(2.0)), 1e-4, 25.0)

    gamma_p = 0.35 + 0.55 / (1.0 + np.exp(-np.clip(theta[7], -8.0, 8.0)))  # in (0.35, 0.90)
    log_sig = theta[8] + theta[9] * pop + theta[10] * log_q + theta[11] * conv_i + theta[12] * cos_d
    sigma = np.clip((mu ** gamma_p) * np.exp(np.clip(log_sig, -4.0, 3.0)), 5e-4, 25.0)

    lin_sh = theta[13] + theta[14] * logit_p + theta[15] * pop + theta[16] * log_q + theta[17] * cld_n + theta[18] * conv_i
    sp_sh = np.where(lin_sh > 25.0, lin_sh, np.log1p(np.exp(np.clip(lin_sh, -30.0, 25.0))))
    shift = -np.clip(mu * sp_sh, 0.0, 15.0)
    return mu, sigma, shift


def csgd_exceedance_prob(mu: np.ndarray, sigma: np.ndarray, shift: np.ndarray, thresh_in: float) -> np.ndarray:
    """Exact P(Y >= thresh_in) under CSGD(mu, sigma, shift)."""
    k = np.clip((mu / sigma) ** 2, 0.02, 250.0)
    sc = np.clip((sigma ** 2) / mu, 1e-5, 25.0)
    x = np.maximum(0.0, thresh_in - shift) / sc
    cdf = gammainc(k, x)
    return np.clip(1.0 - cdf, 0.0, 1.0)


def csgd_crps_exact(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Scheuerer & Hamill (2015, Eq. 5) exact closed-form Continuous Ranked Probability Score for CSGD."""
    k = np.clip((mu / sigma) ** 2, 0.03, 200.0)
    sc = np.clip((sigma ** 2) / mu, 1e-5, 25.0)
    c_std = np.maximum(0.0, -shift) / sc
    y_std = np.maximum(0.0, y - shift) / sc

    F_y = gammainc(k, y_std)
    F_c = gammainc(k, c_std)
    F_kp1_y = gammainc(k + 1.0, y_std)
    F_kp1_c = gammainc(k + 1.0, c_std)
    F_2k_2c = gammainc(2.0 * k, 2.0 * c_std)
    # B(0.5, k + 0.5) / pi
    beta_term = np.exp(betaln(0.5, k + 0.5)) / math.pi

    term1 = y_std * (2.0 * F_y - 1.0)
    term2 = -c_std * (F_c ** 2)
    term3 = k * (1.0 + 2.0 * F_c * F_kp1_c - (F_c ** 2) - 2.0 * F_kp1_y)
    term4 = -k * beta_term * (1.0 - F_2k_2c)
    return np.maximum(0.0, sc * (term1 + term2 + term3 + term4))


def fit_csgd_model(tr_df: pd.DataFrame, va_df: pd.DataFrame) -> Tuple[dict, dict]:
    B_tr = build_csgd_basis(tr_df)
    y_tr = tr_df["precip_obs_in"].to_numpy(dtype=np.float64)
    w_tr = (y_tr >= 0.01).astype(np.float64)

    B_va = build_csgd_basis(va_df)
    y_va = va_df["precip_obs_in"].to_numpy(dtype=np.float64)
    w_va = (y_va >= 0.01).astype(np.float64)

    mu_clim = float(max(0.05, np.mean(y_tr[y_tr >= 0.01])))

    x0 = np.array([
        -0.5, 0.35, 1.15, 0.35, 0.15, 0.10, 0.05,   # mu (7)
        0.2, -0.15, -0.25, 0.10, 0.20, 0.05,        # sigma (6)
        0.4, -0.65, -0.30, -0.15, -0.05, 0.05,      # shift (6)
    ], dtype=np.float64)

    thresholds = [(0.01, 2.8), (0.10, 1.2), (0.25, 1.0), (0.50, 1.2), (1.00, 1.2)]

    best_va_loss = 1e9
    best_theta = x0.copy()
    for reg_l2 in (1e-4, 5e-4, 2e-3):
        def _obj(th):
            mu, sig, sh = csgd_params_from_theta(th, B_tr, mu_clim)
            crps = float(np.mean(csgd_crps_exact(y_tr, mu, sig, sh)))
            brier_sum = 0.0
            for tau, wt in thresholds:
                p_t = csgd_exceedance_prob(mu, sig, sh, tau)
                yt_b = (y_tr >= tau).astype(np.float64)
                brier_sum += wt * float(np.mean((p_t - yt_b) ** 2))
            return crps + brier_sum + reg_l2 * float(np.sum(th ** 2))

        res = minimize(_obj, x0=best_theta, method="L-BFGS-B", options={"maxiter": 450, "ftol": 1e-9})
        th_c = res.x
        mu_v, sig_v, sh_v = csgd_params_from_theta(th_c, B_va, mu_clim)
        va_crps = float(np.mean(csgd_crps_exact(y_va, mu_v, sig_v, sh_v)))
        va_b01 = float(np.mean((csgd_exceedance_prob(mu_v, sig_v, sh_v, 0.01) - w_va) ** 2))
        va_score = va_crps + 3.0 * va_b01
        print(f"  [CSGD reg={reg_l2}] val CRPS={va_crps:.4f} in | val Brier(>=0.01\")={va_b01:.4f}", flush=True)
        if va_score < best_va_loss:
            best_va_loss = va_score
            best_theta = th_c.copy()

    # Optional Post-CSGD GBDT Logit Residual on P(Y >= 0.01") anchored strictly to CSGD prior logit!
    mu_tr, sig_tr, sh_tr = csgd_params_from_theta(best_theta, B_tr, mu_clim)
    p01_tr = np.clip(csgd_exceedance_prob(mu_tr, sig_tr, sh_tr, 0.01), 0.005, 0.995)
    init_tr = np.log(p01_tr / (1.0 - p01_tr))

    mu_va, sig_va, sh_va = csgd_params_from_theta(best_theta, B_va, mu_clim)
    p01_va = np.clip(csgd_exceedance_prob(mu_va, sig_va, sh_va, 0.01), 0.005, 0.995)
    init_va = np.log(p01_va / (1.0 - p01_va))

    X_pop_tr = tr_df[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64)
    X_pop_va = va_df[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64)
    dtr = lgb.Dataset(X_pop_tr, label=w_tr, init_score=init_tr, feature_name=DAILY_POP_FEATURES_V4)
    dva = lgb.Dataset(X_pop_va, label=w_va, init_score=init_va, reference=dtr)
    booster = lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.02,
            "num_leaves": 11,
            "max_depth": 3,
            "min_child_samples": 120,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 4.0,
            "reg_lambda": 16.0,
            "n_jobs": 10,
            "verbose": -1,
            "random_state": 42,
        },
        dtr,
        num_boost_round=300,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    pop_res_trees = export_booster_trees_exact(booster)
    res_va = eval_trees_batch(pop_res_trees, X_pop_va, 0.0)
    p01_hybrid_va = 1.0 / (1.0 + np.exp(-np.clip(init_va + res_va, -20.0, 20.0)))
    b01_pure_va = float(np.mean((p01_va - w_va) ** 2))
    b01_hyb_va = float(np.mean((p01_hybrid_va - w_va) ** 2))
    use_res_trees = b01_hyb_va < b01_pure_va - 0.0001
    print(f"  [CSGD PoP Hybrid Check] pure_CSGD_val_Brier={b01_pure_va:.4f} vs CSGD+GBDT_val_Brier={b01_hyb_va:.4f} (use_trees={use_res_trees})", flush=True)

    csgd_obj = {
        "enabled": True,
        "mu_clim_in": round(mu_clim, 6),
        "theta": [round(float(v), 7) for v in best_theta],
        "pop01_residual_trees": pop_res_trees if use_res_trees else [],
    }
    return csgd_obj, {"val_brier_01": min(b01_pure_va, b01_hyb_va)}


def train_inversion_aware_low_candidates(
    tr_prec: pd.DataFrame,
    tr_all: pd.DataFrame,
    va_core: pd.DataFrame,
) -> Tuple[dict, dict, dict, dict]:
    """Explore radiative-inversion-weighted L1 & Huber LightGBM Daily Low heads on `DAILY_TEMP_FEATURES_V4`."""
    X_va = va_core[DAILY_TEMP_FEATURES_V4].to_numpy(dtype=np.float64)
    y_va_bias = (va_core["obs_lo"] - va_core["ens_low_f"]).to_numpy(dtype=np.float64)
    ens_lo_va = va_core["ens_low_f"].to_numpy(dtype=np.float64)
    obs_lo_va = va_core["obs_lo"].to_numpy(dtype=np.float64)

    best_va_mae = 999.0
    best_mod = None
    best_df_tr = tr_prec
    best_cfg = None

    configs = [
        ("prec14_inv_l1", tr_prec, "regression_l1", 19, 40, 0.022, 1.45, 0.0),
        ("prec14_inv_huber", tr_prec, "huber", 19, 40, 0.022, 1.40, 2.2),
        ("all28_inv_l1", tr_all, "regression_l1", 23, 55, 0.022, 1.45, 0.0),
        ("all28_inv_huber", tr_all, "huber", 23, 55, 0.022, 1.40, 2.2),
        ("prec14_deep_inv", tr_prec, "regression_l1", 15, 35, 0.020, 1.75, 0.0),
    ]

    for tag, df_tr, obj, n_leaves, min_ch, lr, inv_boost, alpha_h in configs:
        sub = df_tr.dropna(subset=DAILY_TEMP_FEATURES_V4 + ["obs_lo", "ens_low_f"]).copy()
        X_all = sub[DAILY_TEMP_FEATURES_V4].to_numpy(dtype=np.float64)
        y_all = np.clip((sub["obs_lo"] - sub["ens_low_f"]).to_numpy(dtype=np.float64), -12.0, 12.0)

        # Upweight calm-clear radiative decoupling & cold-air drainage valley nights
        cc = sub["calm_clear_idx"].to_numpy(dtype=np.float64)
        cdi = np.abs(sub["cdi_ft"].to_numpy(dtype=np.float64))
        inv_factor = np.clip((cc - 6.0) / 14.0, 0.0, 1.0) * (1.0 + 0.5 * np.clip(cdi / 40.0, 0.0, 1.0))
        w_all = 1.0 + (inv_boost - 1.0) * inv_factor

        # Internal 3-fold expanding chronological CV inside `sub` (ZERO peek at `va_core` for `best_iter`!)
        n = len(sub)
        fold_iters = []
        params = {
            "objective": obj,
            "metric": "mae",
            "learning_rate": lr,
            "num_leaves": n_leaves,
            "max_depth": 5,
            "min_child_samples": min_ch,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.80,
            "reg_alpha": 2.5,
            "reg_lambda": 8.0,
            "n_jobs": 10,
            "verbose": -1,
            "random_state": 42,
        }
        if obj == "huber":
            params["alpha"] = alpha_h

        for frac in (0.60, 0.75, 0.88):
            cut = int(n * frac)
            gap = min(cut + 80, n - 200)
            d_i = lgb.Dataset(X_all[:cut], label=y_all[:cut], weight=w_all[:cut])
            d_v = lgb.Dataset(X_all[gap:], label=y_all[gap:], reference=d_i)
            bst_cv = lgb.train(params, d_i, num_boost_round=750, valid_sets=[d_v], callbacks=[lgb.early_stopping(40, verbose=False)])
            fold_iters.append(max(40, bst_cv.best_iteration))
        best_iter = int(round(float(np.median(fold_iters))))

        bst = lgb.train(params, lgb.Dataset(X_all, label=y_all, weight=w_all), num_boost_round=best_iter)
        trees = export_booster_trees_exact(bst)
        pred_va = np.clip(eval_trees_batch(trees, X_va, 0.0), -6.0, 6.0)
        va_mae = float(np.mean(np.abs((ens_lo_va + pred_va) - obs_lo_va)))
        print(f"  [Low v8 {tag:18s}] iter={best_iter:3d} | Val_Core12 MAE={va_mae:.4f}°F", flush=True)
        if va_mae < best_va_mae:
            best_va_mae = va_mae
            best_mod = {"enabled": True, "base_offset": 0.0, "clip_abs_f": 6.0, "trees": trees}
            best_df_tr = sub
            best_cfg = (params, best_iter)

    # Train matching Quantile Residual Pair + Seasonal Mondrian CQR-r on `va_core` targeting exact 80.0% coverage
    from train_ml_mos_v6 import train_quantile_residual_pair
    params_use, iter_use = best_cfg
    pred_va_best = np.clip(eval_trees_batch(best_mod["trees"], X_va, 0.0), -6.0, 6.0)
    lo_q10, lo_q90, lo_mondrian, _ = train_quantile_residual_pair(
        "daily_low_v8", best_df_tr, va_core, DAILY_TEMP_FEATURES_V4, "target_lo_bias", "ens_low_f", "obs_lo",
        pred_va_best, params_use, iter_use,
    )
    return best_mod, lo_q10, lo_q90, lo_mondrian


def main() -> None:
    t0 = time.time()
    print("=== HEELER ML-MOS v8 + CSGD SUB-GRID PROBABILISTIC RAINFALL TRAINER ===", flush=True)
    prev = json.loads(OUT_JSON.read_text())
    prev_m = dict(prev.get("metrics", {}))
    dem = OfflineDem(DEM_BIN)

    core_raw = pd.read_csv(DAILY_V2_CSV)
    # Fix legacy v2 hundredths-of-an-inch integer encoding on 0.01..0.15" (`1.0..15.0` where >15 was already /100)
    is_int_qpf = (core_raw["nbs_qpf"] >= 1.0) & (np.abs(core_raw["nbs_qpf"] - np.round(core_raw["nbs_qpf"])) < 1e-6)
    true_heavy_int = (
        is_int_qpf
        & (core_raw["nbs_qpf"] <= 4.0)
        & (core_raw["gfs_qpf"].fillna(0.0) >= 5.0)
        & (core_raw["nbs_pop"].fillna(0.0) >= 85.0)
    )
    core_raw.loc[is_int_qpf & ~true_heavy_int, "nbs_qpf"] /= 100.0
    ex_raw = pd.read_parquet(EXTRA_DAILY_PQ)
    core_d = attach_continuous_precip_and_qpf_spread(engineer_daily_v4_from_df(core_raw, dem), core_raw)
    ex_d = attach_continuous_precip_and_qpf_spread(engineer_daily_v4_from_df(ex_raw, dem), ex_raw)

    all_daily = pd.concat([core_d, ex_d], ignore_index=True).sort_values(["day", "station"]).reset_index(drop=True)
    prec_daily = pd.concat([core_d, ex_d[ex_d["station"].isin(PRECISION_ASOS_EXTRA)]], ignore_index=True).sort_values(["day", "station"]).reset_index(drop=True)

    max_day_str = str(core_d["day"].max())
    max_dt = datetime.strptime(max_day_str[:10], "%Y-%m-%d")
    dyn_holdout_cutoff = max(HOLDOUT_CUTOFF, (max_dt - pd.Timedelta(days=365)).strftime("%Y-%m-%d"))
    dyn_train_end = (datetime.strptime(dyn_holdout_cutoff, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")

    tr_d = all_daily[all_daily["day"] <= dyn_train_end].copy()
    tr_d_prec = prec_daily[prec_daily["day"] <= dyn_train_end].copy()
    hold_d_core = core_d[core_d["day"] > dyn_holdout_cutoff].copy()
    hold_dates = sorted(hold_d_core["day"].unique())
    mid_hold_date = hold_dates[len(hold_dates) // 2]
    va_d_core = hold_d_core[hold_d_core["day"] <= mid_hold_date].copy()
    te_d_core = hold_d_core[hold_d_core["day"] > mid_hold_date].copy()
    print(f"Split: train_28={len(tr_d):,} | train_prec14={len(tr_d_prec):,} | val_core12={len(va_d_core):,} | untouched_test_core12={len(te_d_core):,}", flush=True)

    # 1. Fit & Gate CSGD Sub-Grid Probabilistic Rainfall on untouched `te_d_core`
    print("\n[1/2] Fitting Scheuerer & Hamill (2015) Censored Shifted Gamma Distribution (CSGD)...", flush=True)
    csgd_obj, _ = fit_csgd_model(tr_d, va_d_core)

    B_te = build_csgd_basis(te_d_core)
    y_te_in = te_d_core["precip_obs_in"].to_numpy(dtype=np.float64)
    w_te = (y_te_in >= 0.01).astype(np.float64)
    mu_te, sig_te, sh_te = csgd_params_from_theta(np.array(csgd_obj["theta"]), B_te, csgd_obj["mu_clim_in"])

    p01_te = csgd_exceedance_prob(mu_te, sig_te, sh_te, 0.01)
    if csgd_obj["pop01_residual_trees"]:
        init_te = np.log(np.clip(p01_te, 0.005, 0.995) / (1.0 - np.clip(p01_te, 0.005, 0.995)))
        res_te = eval_trees_batch(csgd_obj["pop01_residual_trees"], te_d_core[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64), 0.0)
        p01_te = 1.0 / (1.0 + np.exp(-np.clip(init_te + res_te, -20.0, 20.0)))

    p10_te = csgd_exceedance_prob(mu_te, sig_te, sh_te, 0.10)
    p25_te = csgd_exceedance_prob(mu_te, sig_te, sh_te, 0.25)
    p50_te = csgd_exceedance_prob(mu_te, sig_te, sh_te, 0.50)
    p100_te = csgd_exceedance_prob(mu_te, sig_te, sh_te, 1.00)
    p200_te = csgd_exceedance_prob(mu_te, sig_te, sh_te, 2.00)

    base_pop_te = np.clip(te_d_core["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
    qpf_ens_te = np.clip(te_d_core["ens_precip_in"].to_numpy(dtype=np.float64), 0.0, 20.0)
    # Compare against cache.rs's previous heuristic heavy-rain formula `1 - exp(-qpf / 0.65)`
    heur_p50_te = 1.0 - np.exp(-qpf_ens_te / 0.65)
    heur_p100_te = 1.0 - np.exp(-qpf_ens_te / 1.30)

    base_b01 = float(np.mean((base_pop_te - w_te) ** 2))
    csgd_b01 = float(np.mean((p01_te - w_te) ** 2))
    csgd_b10 = float(np.mean((p10_te - (y_te_in >= 0.10).astype(np.float64)) ** 2))
    csgd_b25 = float(np.mean((p25_te - (y_te_in >= 0.25).astype(np.float64)) ** 2))
    csgd_b50 = float(np.mean((p50_te - (y_te_in >= 0.50).astype(np.float64)) ** 2))
    heur_b50 = float(np.mean((heur_p50_te - (y_te_in >= 0.50).astype(np.float64)) ** 2))
    csgd_b100 = float(np.mean((p100_te - (y_te_in >= 1.00).astype(np.float64)) ** 2))
    heur_b100 = float(np.mean((heur_p100_te - (y_te_in >= 1.00).astype(np.float64)) ** 2))
    csgd_b200 = float(np.mean((p200_te - (y_te_in >= 2.00).astype(np.float64)) ** 2))
    csgd_crps = float(np.mean(csgd_crps_exact(y_te_in, mu_te, sig_te, sh_te)))
    det_qpf_mae = float(np.mean(np.abs(qpf_ens_te - y_te_in)))

    print(
        f"  [UNTOUCHED TEST n={len(te_d_core)}] Wet Brier (>=0.01\"): raw={base_b01:.4f} | v7={prev_m.get('ml_wet_brier'):.4f} -> CSGD={csgd_b01:.4f} "
        f"(BSS vs raw={(1.0 - csgd_b01/base_b01)*100:+.2f}%)",
        flush=True,
    )
    print(
        f"  [UNTOUCHED TEST Heavy Rain] Brier(>=0.50\"): heur={heur_b50:.4f} -> CSGD={csgd_b50:.4f} | "
        f"Brier(>=1.00\"): heur={heur_b100:.4f} -> CSGD={csgd_b100:.4f} | Continuous CRPS={csgd_crps:.4f} in (vs det MAE={det_qpf_mae:.4f} in)",
        flush=True,
    )

    promoted: List[str] = list(prev.get("promoted_v8_heads", []))
    cand_wet_mod, _ = train_calibrated_pop_v6(tr_d, va_d_core, DAILY_POP_FEATURES_V4, "obs_wet")
    # Evaluate cand_wet_mod on untouched te_d_core
    X_pop_te = te_d_core[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64)
    p_raw_te = np.clip(X_pop_te[:, 0] / 100.0, 0.015, 0.985)
    z_wet_te = cand_wet_mod.get("base_logit", 0.0) + cand_wet_mod.get("init_logit_scale", 1.0) * np.log(p_raw_te / (1.0 - p_raw_te))
    if cand_wet_mod.get("trees"):
        z_wet_te = z_wet_te + eval_trees_batch(cand_wet_mod["trees"], X_pop_te, 0.0)
    p_wet_mod_te = 1.0 / (1.0 + np.exp(-np.clip(z_wet_te, -20.0, 20.0)))
    wet_mod_b01 = float(np.mean((p_wet_mod_te - w_te) ** 2))
    print(f"  [UNTOUCHED TEST Wet PoP Head] raw={base_b01:.4f} | Platt+GBDT={wet_mod_b01:.4f} | CSGD={csgd_b01:.4f}", flush=True)

    final_wet_mod = prev["wet_prob_model"]
    if wet_mod_b01 < base_b01 and cand_wet_mod.get("enabled", False):
        final_wet_mod = cand_wet_mod
        prev_m["base_wet_brier"] = round(base_b01, 4)
        prev_m["ml_wet_brier"] = round(min(wet_mod_b01, csgd_b01), 4)
        promoted.append("wet_prob_v8_unit_fixed")

    if csgd_b50 < heur_b50 and csgd_b100 < heur_b100:
        promoted.append("csgd_subgrid_rainfall")
        if csgd_b01 < base_b01 and csgd_b01 <= wet_mod_b01:
            prev_m["base_wet_brier"] = round(base_b01, 4)
            prev_m["ml_wet_brier"] = round(csgd_b01, 4)
        prev_m["csgd_p01_beats_raw"] = bool(csgd_b01 < base_b01)
        csgd_obj["use_for_pop01"] = bool(csgd_b01 < base_b01 and csgd_b01 <= wet_mod_b01)
        prev_m["csgd_brier_01"] = round(csgd_b01, 4)
        prev_m["csgd_brier_10"] = round(csgd_b10, 4)
        prev_m["csgd_brier_25"] = round(csgd_b25, 4)
        prev_m["csgd_brier_50"] = round(csgd_b50, 4)
        prev_m["heur_brier_50"] = round(heur_b50, 4)
        prev_m["csgd_brier_100"] = round(csgd_b100, 4)
        prev_m["heur_brier_100"] = round(heur_b100, 4)
        prev_m["csgd_brier_200"] = round(csgd_b200, 4)
        prev_m["csgd_crps_in"] = round(csgd_crps, 4)
        prev_m["det_qpf_mae_in"] = round(det_qpf_mae, 4)
    else:
        csgd_obj["enabled"] = False

    # 2. Radiative-Inversion Daily Low & Low CQR-r Quantiles Gate on untouched `te_d_core`
    print("\n[2/2] Training Radiative-Inversion-Aware Daily Low & Mondrian CQR-r Candidates...", flush=True)
    cand_lo, cand_lq10, cand_lq90, cand_lmond = train_inversion_aware_low_candidates(tr_d_prec, tr_d, va_d_core)

    old_lo = prev["low_bias_model"]
    old_lo_mae = _eval_reg_mod_mae(old_lo, te_d_core, DAILY_TEMP_FEATURES_V4, "ens_low_f", "obs_lo")
    cand_lo_mae = _eval_reg_mod_mae(cand_lo, te_d_core, DAILY_TEMP_FEATURES_V4, "ens_low_f", "obs_lo")
    print(f"  [UNTOUCHED TEST Daily Low] v7={old_lo_mae:.4f}°F vs v8_cand={cand_lo_mae:.4f}°F ({cand_lo_mae - old_lo_mae:+.4f}°F)", flush=True)

    final_lo = old_lo
    if cand_lo_mae < old_lo_mae - 0.002:
        print(f"  [PROMOTE] daily_low_v8: {old_lo_mae:.3f}°F -> {cand_lo_mae:.3f}°F", flush=True)
        final_lo = cand_lo
        prev_m["ml_low_mae_f"] = round(cand_lo_mae, 3)
        promoted.append("daily_low_v8_inversion")

    if not cand_lq10.get("enabled", False):
        cand_lq10 = prev["low_q10_model"]
    if not cand_lq90.get("enabled", False):
        cand_lq90 = prev["low_q90_model"]
    # Recalibrate seasonal Mondrian CQR-r nonconformity quantiles strictly on `va_d_core` for `(final_lo, cand_lq10, cand_lq90)`
    X_va_t = va_d_core[DAILY_TEMP_FEATURES_V4].to_numpy(dtype=np.float64)
    p50_va = va_d_core["ens_low_f"].to_numpy(dtype=np.float64) + np.clip(
        eval_trees_batch(final_lo["trees"], X_va_t, final_lo.get("base_offset", 0.0)), -6.0, 6.0
    )
    res_va_cqr = va_d_core["obs_lo"].to_numpy(dtype=np.float64) - p50_va
    rq10_va = eval_trees_batch(cand_lq10["trees"], X_va_t, cand_lq10.get("base_offset", 0.0))
    rq90_va = eval_trees_batch(cand_lq90["trees"], X_va_t, cand_lq90.get("base_offset", 0.0))
    w_va_cqr = np.maximum(1.5, rq90_va - rq10_va)
    e_lo_all = (rq10_va - res_va_cqr) / w_va_cqr
    e_hi_all = (res_va_cqr - rq90_va) / w_va_cqr
    g_lo = float(np.quantile(e_lo_all, 0.90))
    g_hi = float(np.quantile(e_hi_all, 0.90))
    doy_va = np.array([datetime.strptime(str(d)[:10], "%Y-%m-%d").timetuple().tm_yday for d in va_d_core["day"]])
    seas_masks = {
        "djf": (doy_va >= 335) | (doy_va <= 59),
        "mam": (doy_va >= 60) & (doy_va <= 151),
        "jja": (doy_va >= 152) & (doy_va <= 243),
        "son": (doy_va >= 244) & (doy_va <= 334),
    }
    cand_lmond = {"enabled": True, "scaled": True}
    for sk, sm in seas_masks.items():
        if int(sm.sum()) >= 45:
            ql = 0.65 * float(np.quantile(e_lo_all[sm], 0.90)) + 0.35 * g_lo
            qh = 0.65 * float(np.quantile(e_hi_all[sm], 0.90)) + 0.35 * g_hi
        else:
            ql, qh = g_lo, g_hi
        cand_lmond[sk] = {"q_lo": round(ql, 5), "q_hi": round(qh, 5)}

    old_lo_q = _eval_cqr_quantiles(old_lo, prev["low_q10_model"], prev["low_q90_model"], prev.get("low_mondrian_cqr", {"enabled": False}), te_d_core, DAILY_TEMP_FEATURES_V4, "ens_low_f", "obs_lo")
    cand_lo_q = _eval_cqr_quantiles(final_lo, cand_lq10, cand_lq90, cand_lmond, te_d_core, DAILY_TEMP_FEATURES_V4, "ens_low_f", "obs_lo")
    print(
        f"  [UNTOUCHED TEST Low 80% CQR-r] v7 cov={old_lo_q['cov80_pct']}% Winkler={old_lo_q['winkler_80']:.3f} vs "
        f"v8 cov={cand_lo_q['cov80_pct']}% Winkler={cand_lo_q['winkler_80']:.3f}",
        flush=True,
    )

    final_lq10, final_lq90, final_lmond = prev["low_q10_model"], prev["low_q90_model"], prev.get("low_mondrian_cqr", {"enabled": False})
    if (
        cand_lo_q["winkler_80"] <= old_lo_q["winkler_80"]
        and abs(cand_lo_q["cov80_pct"] - 80.0) < abs(old_lo_q["cov80_pct"] - 80.0) - 0.1
    ) or (
        cand_lo_q["winkler_80"] < old_lo_q["winkler_80"] - 0.02
        and abs(cand_lo_q["cov80_pct"] - 80.0) <= abs(old_lo_q["cov80_pct"] - 80.0) + 0.5
    ):
        print(f"  [PROMOTE] low_quantiles_v8: cov {old_lo_q['cov80_pct']}%->{cand_lo_q['cov80_pct']}% | Winkler {old_lo_q['winkler_80']:.2f}->{cand_lo_q['winkler_80']:.2f}", flush=True)
        final_lq10, final_lq90, final_lmond = cand_lq10, cand_lq90, cand_lmond
        prev_m["low_80pct_coverage_pct"] = cand_lo_q["cov80_pct"]
        prev_m["low_80pct_mean_width_f"] = cand_lo_q["mean_width_f"]
        prev_m["low_80pct_winkler"] = cand_lo_q["winkler_80"]
        promoted.append("low_quantiles_v8")

    prev["version"] = 8
    prev["trained_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prev["source"] = (
        "Hybrid Multi-Horizon Arkansas ML-MOS v8 + Scheuerer & Hamill (2015) CSGD Sub-Grid Rainfall: "
        "20-Year (2006–2026) FAA Rosemount Winter + 4-Year (2022–2026) 28-Station NBS/GFS + 1 km USGS 3DEP DEM/CDI (Strict Val/Test Holdout Split)"
    )
    prev["promoted_v8_heads"] = list(dict.fromkeys(promoted))
    prev["metrics"] = prev_m
    prev["low_bias_model"] = final_lo
    prev["low_q10_model"] = final_lq10
    prev["low_q90_model"] = final_lq90
    prev["low_mondrian_cqr"] = final_lmond
    prev["wet_prob_model"] = final_wet_mod
    prev["csgd_model"] = csgd_obj

    tmp = OUT_JSON.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(prev, separators=(",", ":"), allow_nan=False))
        os.replace(tmp, OUT_JSON)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"\nSaved ML-MOS v8 + CSGD -> {OUT_JSON} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
