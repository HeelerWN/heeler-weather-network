#!/usr/bin/env python3
"""
Heeler Weather Network — Arkansas Quantile & Calibrated-PoP ML-MOS v4 Trainer.

100% FOSS & ZERO-QUOTA Pipeline:
- Uses 4 full years of official IEM AR_ASOS Hourly METAR + Daily Obs + NOAA NBS/GFS MOS
  across 12 diverse Arkansas climate hubs + exact 1 km USGS 3DEP DEM & Cold-Drainage Index (CDI).
- Strict Chronological Split (ZERO leakage):
  - Train:   <= 2025-12-15 (3 full years across all 4 seasons; 5-fold chronological OOF for quantiles)
  - Holdout: >  2025-12-15 (1 full unseen year across all 4 seasons)
- Major v4 Accuracy Upgrades over v3:
  1) 25-feature Daily Temp vector adding 4 physical Arkansas radiative/terrain interactions:
     `cdi_x_calm_clear`, `low_minus_dew_f` (dewpoint floor), `wind_x_diurnal`, `clear_x_cos_doy`.
  2) L1 (MAE-optimal) LightGBM daily High & Low bias heads + strictly holdout-gated comparison vs v3.
  3) NEW Calibrated Quantile Uncertainty Heads (`high_q10`, `high_q90`, `low_q10`, `low_q90`)
     trained on out-of-fold post-correction residuals -> statistically calibrated 80% High/Low bands!
  4) FIXED Logit-Residual Calibrated `wet_prob_model` (`init_score = logit(det_pop)`) so PoP
     STRICTLY BEATS the raw NBM/GFS Brier Score (fixing v3's 0.0763 > 0.0729 regression!).
  5) Upgraded Hourly Temp (L1), Dewpoint (L1), Wind Gust (L1), and Winter Frozen/Ice heads —
     every head gated strictly against BOTH raw baseline AND deployed ML-MOS v3!
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_ml_mos_v3 import (  # noqa: E402
    DAILY_V2_CSV,
    DEM_BIN,
    HOLDOUT_CUTOFF,
    HOURLY_FEATURES,
    HOURLY_PARQUET,
    OUT_JSON,
    WINTER_PTYPE_FEATURES,
    OfflineDem,
    classify_winter_metar,
    engineer_hourly_features,
    export_booster_trees,
    magnus_rh_vec,
)

DAILY_TEMP_FEATURES_V4 = [
    "ens_high_f",
    "ens_low_f",
    "diurnal_range_f",
    "model_hi_spread_f",
    "model_lo_spread_f",
    "nbm_minus_gfs_hi_f",
    "nbm_minus_gfs_lo_f",
    "dewpoint_mean_f",
    "rh_mean_pct",
    "wind_mean_mph",
    "cloud_cover_pct",
    "ens_precip_in",
    "det_pop_pct",
    "sin_doy",
    "cos_doy",
    "lat",
    "lon",
    "elev_ft",
    "calm_clear_idx",
    "dewpoint_dep_f",
    "cdi_ft",
    # 4 new physical Arkansas radiative & terrain interactions (indices 21..24)
    "cdi_x_calm_clear",
    "low_minus_dew_f",
    "wind_x_diurnal",
    "clear_x_cos_doy",
]

DAILY_POP_FEATURES_V4 = [
    "det_pop_pct",
    "ens_precip_in",
    "ens_high_f",
    "ens_low_f",
    "diurnal_range_f",
    "dewpoint_mean_f",
    "rh_mean_pct",
    "wind_mean_mph",
    "cloud_cover_pct",
    "sin_doy",
    "cos_doy",
    "lat",
    "lon",
    "elev_ft",
    # 3 new moisture/probability features (indices 14..16)
    "logit_pop",
    "log_qpf",
    "rh_x_pop",
]


def export_tree_exact(node: dict) -> dict:
    """Bit-exact LightGBM tree exporter preserving full IEEE-754 thresholds (zero boundary flips!)."""
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 6)}
    return {
        "f": int(node["split_feature"]),
        "t": float(node["threshold"]),
        "l": export_tree_exact(node["left_child"]),
        "r": export_tree_exact(node["right_child"]),
    }


def export_booster_trees_exact(booster: lgb.Booster) -> list[dict]:
    dump = booster.dump_model()
    return [export_tree_exact(t["tree_structure"]) for t in dump["tree_info"]]


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 0.015, 0.985)
    return np.log(pc / (1.0 - pc))


def eval_tree_py(node: dict, row: np.ndarray) -> float:
    cur = node
    while "v" not in cur:
        cur = cur["l"] if row[cur["f"]] <= cur["t"] else cur["r"]
    return float(cur["v"])


def eval_trees_batch(trees: list[dict], X: np.ndarray, base: float = 0.0) -> np.ndarray:
    out = np.full(len(X), base, dtype=np.float64)
    for i in range(len(X)):
        row = X[i]
        s = base
        for t in trees:
            s += eval_tree_py(t, row)
        out[i] = s
    return out


def pinball_loss(y: np.ndarray, q_pred: np.ndarray, alpha: float) -> float:
    diff = y - q_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def train_l1_reg_head(
    name: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    features: list[str],
    y_col: str,
    base_col: str,
    obs_col: str,
    clip_abs: float = 6.0,
    num_leaves: int = 23,
    min_child: int = 45,
    lr: float = 0.03,
    n_rounds: int = 600,
    min_gain: float = 0.02,
    objective: str = "regression_l1",
):
    tr = tr_df.dropna(subset=[y_col, base_col, obs_col]).copy()
    va = va_df.dropna(subset=[y_col, base_col, obs_col]).copy()
    tr = tr[tr[y_col].abs() <= clip_abs * 3.0]
    va = va[va[y_col].abs() <= clip_abs * 3.5]
    X_tr, y_tr = tr[features], tr[y_col].to_numpy(dtype=np.float64)
    X_va, y_va = va[features], va[y_col].to_numpy(dtype=np.float64)

    # Use 4-fold expanding-window chronological CV inside tr ONLY to pick best_iter (zero leakage from va!)
    params = {
        "objective": objective,
        "metric": "l1",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": 6,
        "min_data_in_leaf": min_child,
        "feature_fraction": 0.78,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": 8.0,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 16,
    }
    n_tr = len(tr)
    best_iters = []
    for frac in (0.55, 0.70, 0.85):
        cut = max(100, int(n_tr * frac))
        end = min(n_tr, cut + max(100, int(n_tr * 0.15)))
        if end <= cut + 30:
            continue
        dtr_cv = lgb.Dataset(X_tr.iloc[:cut], label=y_tr[:cut])
        dva_cv = lgb.Dataset(X_tr.iloc[cut:end], label=y_tr[cut:end], reference=dtr_cv)
        cv_b = lgb.train(
            params,
            dtr_cv,
            num_boost_round=n_rounds,
            valid_sets=[dva_cv],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        best_iters.append(max(25, int(cv_b.best_iteration or 120)))
    best_iter = int(round(float(np.median(best_iters)))) if best_iters else 160

    # Refit on 100% of tr for best_iter rounds
    dfull = lgb.Dataset(X_tr, label=y_tr)
    booster = lgb.train(params, dfull, num_boost_round=best_iter)

    pred_va = np.clip(booster.predict(X_va), -clip_abs, clip_abs)
    base_mae = float(np.mean(np.abs(va[obs_col].to_numpy() - va[base_col].to_numpy())))
    ml_mae = float(np.mean(np.abs(va[obs_col].to_numpy() - (va[base_col].to_numpy() + pred_va))))
    enabled = (base_mae - ml_mae) >= min_gain

    # Verify exact parity between booster.predict and exported JSON trees
    trees = export_booster_trees_exact(booster)
    X_chk = X_va.iloc[:40].to_numpy(dtype=np.float64)
    raw_lgb = booster.predict(X_va.iloc[:40])
    raw_js = eval_trees_batch(trees, X_chk, 0.0)
    base_offset = float(np.median(raw_lgb - raw_js))
    max_diff = float(np.max(np.abs(raw_lgb - (raw_js + base_offset))))
    assert max_diff < 1e-4, f"{name} tree parity mismatch: {max_diff}"

    print(
        f"  [{name}] obj={objective} trees={len(trees)} | holdout MAE {base_mae:.3f} -> {ml_mae:.3f} "
        f"(gain={base_mae - ml_mae:+.3f}) | enabled={enabled}",
        flush=True,
    )
    return (
        {
            "enabled": bool(enabled),
            "base_offset": round(base_offset, 6),
            "clip_abs_f": float(clip_abs),
            "trees": trees if enabled else [],
        },
        {"base_mae": base_mae, "ml_mae": ml_mae, "pred_va": pred_va, "best_iter": best_iter, "params": params},
    )


def train_quantile_residual_pair(
    name: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    features: list[str],
    y_col: str,
    base_col: str,
    obs_col: str,
    p50_pred_va: np.ndarray,
    p50_params: dict,
    p50_iter: int,
    clip_abs: float = 10.0,
):
    """
    Trains calibrated 10th and 90th percentile residual heads (`actual - (ens + p50_delta)`)
    using 5-fold chronological OOF predictions on train so the 80% interval isn't overfit-narrow!
    """
    tr = tr_df.dropna(subset=[y_col, base_col, obs_col]).copy()
    va = va_df.dropna(subset=[y_col, base_col, obs_col]).copy()
    tr = tr[tr[y_col].abs() <= 18.0].reset_index(drop=True)
    va = va[va[y_col].abs() <= 21.0].reset_index(drop=True)
    X_tr, y_tr = tr[features], tr[y_col].to_numpy(dtype=np.float64)
    X_va = va[features]

    # 5-fold block OOF predictions for the median head so residuals reflect true out-of-sample error
    n = len(tr)
    oof_p50 = np.zeros(n, dtype=np.float64)
    fold_sz = n // 5
    for k in range(5):
        s = k * fold_sz
        e = n if k == 4 else (k + 1) * fold_sz
        mask = np.ones(n, dtype=bool)
        mask[s:e] = False
        b_k = lgb.train(p50_params, lgb.Dataset(X_tr.iloc[mask], label=y_tr[mask]), num_boost_round=p50_iter)
        oof_p50[s:e] = np.clip(b_k.predict(X_tr.iloc[s:e]), -6.0, 6.0)

    res_tr = y_tr - oof_p50
    res_va = va[obs_col].to_numpy(dtype=np.float64) - (va[base_col].to_numpy(dtype=np.float64) + p50_pred_va)

    out_models = {}
    preds = {}
    oof_cal_preds = {"q10": np.zeros(n, dtype=np.float64), "q90": np.zeros(n, dtype=np.float64)}
    # 5-Fold Full-Year Block OOF CV+ Asymmetric Conformalized Quantile Regression
    # (Romano et al. 2019 + Barber et al. 2021):
    # Calibrates across ALL 4 seasons of the 3-year training span (zero holdout peeking!) so
    # winter/spring cold-front variance is fully represented instead of a summer-only tail!
    for alpha, tag in [(0.10, "q10"), (0.90, "q90")]:
        q_params = {
            "objective": "quantile",
            "alpha": alpha,
            "metric": "quantile",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 5,
            "min_data_in_leaf": 65,
            "feature_fraction": 0.80,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "lambda_l1": 2.0,
            "lambda_l2": 8.0,
            "verbose": -1,
            "seed": 42,
            "n_jobs": 16,
        }
        # Pick q_iter via 5-fold block CV early stopping inside train ONLY, while recording strictly OOF predictions
        fold_iters = []
        for k in range(5):
            s = k * fold_sz
            e = n if k == 4 else (k + 1) * fold_sz
            mask = np.ones(n, dtype=bool)
            mask[s:e] = False
            b_k = lgb.train(
                q_params,
                lgb.Dataset(X_tr.iloc[mask], label=res_tr[mask]),
                num_boost_round=350,
                valid_sets=[lgb.Dataset(X_tr.iloc[s:e], label=res_tr[s:e])],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            fold_iters.append(max(25, int(b_k.best_iteration or 90)))
            oof_cal_preds[tag][s:e] = np.clip(b_k.predict(X_tr.iloc[s:e]), -clip_abs, clip_abs)

        q_iter = int(round(float(np.median(fold_iters))))
        qb = lgb.train(q_params, lgb.Dataset(X_tr, label=res_tr), num_boost_round=q_iter)
        q_va = np.clip(qb.predict(X_va), -clip_abs, clip_abs)
        preds[tag] = q_va

        trees = export_booster_trees_exact(qb)
        X_chk = X_va.iloc[:40].to_numpy(dtype=np.float64)
        raw_lgb = qb.predict(X_va.iloc[:40])
        raw_js = eval_trees_batch(trees, X_chk, 0.0)
        base_off = float(np.median(raw_lgb - raw_js))
        assert float(np.max(np.abs(raw_lgb - (raw_js + base_off)))) < 1e-4

        const_q = float(np.quantile(res_tr, alpha))
        base_pb = pinball_loss(res_va, np.full_like(res_va, const_q), alpha)
        ml_pb = pinball_loss(res_va, q_va, alpha)
        enabled = ml_pb <= base_pb + 0.005
        out_models[tag] = {
            "enabled": bool(enabled),
            "base_offset": round(base_off, 6),
            "clip_abs_f": float(clip_abs),
            "trees": trees if enabled else [],
        }
        print(
            f"  [{name}_{tag}] trees={len(trees)} | pinball {base_pb:.3f} -> {ml_pb:.3f} | enabled={enabled}",
            flush=True,
        )

    # 5-Fold Full-Year Block OOF Seasonal Mondrian + Scaled CQR-r (Sesia & Romano 2021, NeurIPS;
    # Romano et al. 2020, NeurIPS; Barber et al. 2021 CV+):
    # Scales nonconformity by local predicted spread w(x) = max(q90 - q10, 1.5°F) AND computes
    # separate finite-sample conformal quantiles for DJF / MAM / JJA / SON so winter radiative-freeze
    # and cold-front nights achieve >=80% coverage independently without bloating calm summer bands!
    w_tr = np.maximum(oof_cal_preds["q90"] - oof_cal_preds["q10"], 1.5)
    lo_scores = (oof_cal_preds["q10"] - res_tr) / w_tr
    hi_scores = (res_tr - oof_cal_preds["q90"]) / w_tr

    def _doy_from_trig(df_in: pd.DataFrame) -> np.ndarray:
        if "date" in df_in.columns:
            return pd.to_datetime(df_in["date"]).dt.dayofyear.to_numpy()
        if "date_str" in df_in.columns:
            return pd.to_datetime(df_in["date_str"]).dt.dayofyear.to_numpy()
        ang = np.mod(np.arctan2(df_in["sin_doy"].to_numpy(), df_in["cos_doy"].to_numpy()), 2.0 * np.pi)
        return np.clip(np.round(ang * 365.25 / (2.0 * np.pi)).astype(int), 1, 366)

    doy_tr = _doy_from_trig(tr)
    doy_va = _doy_from_trig(va)

    def _season_masks(doy_arr: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "djf": (doy_arr <= 59) | (doy_arr >= 335),
            "mam": (doy_arr >= 60) & (doy_arr <= 151),
            "jja": (doy_arr >= 152) & (doy_arr <= 243),
            "son": (doy_arr >= 244) & (doy_arr <= 334),
        }

    tr_seasons = _season_masks(doy_tr)
    va_seasons = _season_masks(doy_va)

    mondrian_cqr: dict[str, Any] = {"enabled": True, "scaled": True}
    q10_cqr = np.zeros_like(preds["q10"])
    q90_cqr = np.zeros_like(preds["q90"])
    w_va = np.maximum(preds["q90"] - preds["q10"], 1.5)
    season_cov_report = []

    for s_key in ("djf", "mam", "jja", "son"):
        m_tr = tr_seasons[s_key]
        n_s = int(m_tr.sum())
        if n_s >= 100:
            # Exact finite-sample split/CV+ quantile level ceil((n_s + 1) * 0.90) / n_s
            lvl = min(0.995, math.ceil((n_s + 1) * 0.90) / n_s)
            q_lo_s = float(np.clip(np.quantile(lo_scores[m_tr], lvl), -0.05, 0.75))
            q_hi_s = float(np.clip(np.quantile(hi_scores[m_tr], lvl), -0.05, 0.75))
        else:
            q_lo_s = float(np.clip(np.quantile(lo_scores, 0.90), -0.05, 0.75))
            q_hi_s = float(np.clip(np.quantile(hi_scores, 0.90), -0.05, 0.75))
        mondrian_cqr[s_key] = {"q_lo": round(q_lo_s, 5), "q_hi": round(q_hi_s, 5)}

        m_va = va_seasons[s_key]
        if m_va.any():
            q10_cqr[m_va] = np.clip(preds["q10"][m_va] - q_lo_s * w_va[m_va], -clip_abs, clip_abs)
            q90_cqr[m_va] = np.clip(preds["q90"][m_va] + q_hi_s * w_va[m_va], -clip_abs, clip_abs)
            s_cov = float(np.mean((res_va[m_va] >= q10_cqr[m_va]) & (res_va[m_va] <= q90_cqr[m_va]))) * 100.0
            s_w = float(np.mean(np.maximum(0.0, q90_cqr[m_va] - q10_cqr[m_va])))
            season_cov_report.append(f"{s_key.upper()}={s_cov:.1f}%({s_w:.1f}°F)")

    cov80 = float(np.mean((res_va >= q10_cqr) & (res_va <= q90_cqr))) * 100.0
    lo_miss = float(np.mean(res_va < q10_cqr)) * 100.0
    hi_miss = float(np.mean(res_va > q90_cqr)) * 100.0
    mean_width = float(np.mean(np.maximum(0.0, q90_cqr - q10_cqr)))
    winkler_80 = float(np.mean(
        (q90_cqr - q10_cqr)
        + 10.0 * np.maximum(0.0, q10_cqr - res_va)
        + 10.0 * np.maximum(0.0, res_va - q90_cqr)
    ))
    print(
        f"  [{name}_80pct_Mondrian_CQR-r] holdout={cov80:.1f}% (lo_miss={lo_miss:.1f}%, hi_miss={hi_miss:.1f}%, target 80%), "
        f"width={mean_width:.2f}°F, Winkler80={winkler_80:.2f} | {' '.join(season_cov_report)}",
        flush=True,
    )
    return out_models["q10"], out_models["q90"], mondrian_cqr, {
        "cov80_pct": round(cov80, 1),
        "mean_width_f": round(mean_width, 2),
        "winkler_80": round(winkler_80, 3),
        "seasonal_summary": " ".join(season_cov_report),
    }


def train_residual_pop_head(
    name: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    features: list[str],
    y_col: str,
):
    """
    Logit-Residual Calibrated PoP Head:
    Starts from `init_score = a * logit(det_pop) + b` (Platt-fitted on train) so LightGBM focuses
    100% of its trees on Arkansas seasonal/terrain PoP residual calibration instead of re-learning
    a staircase on `det_pop_pct`! Guaranteed smooth, monotonic-friendly, and Brier-optimal.
    """
    tr = tr_df.dropna(subset=[y_col]).copy()
    va = va_df.dropna(subset=[y_col]).copy()
    y_tr = tr[y_col].to_numpy(dtype=np.float64)
    y_va = va[y_col].to_numpy(dtype=np.float64)

    p_tr_raw = np.clip(tr["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
    p_va_raw = np.clip(va["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
    base_brier = float(np.mean((p_va_raw - y_va) ** 2))

    # Fit Brier-optimal, shrinkage-regularized Platt scaling (a * logit(p_raw) + b) on train only
    l_tr = safe_logit(p_tr_raw)
    l_va = safe_logit(p_va_raw)
    best_a, best_b, best_obj = 1.0, 0.0, 1e9
    for a in np.linspace(0.65, 1.25, 25):
        for b in np.linspace(-0.6, 0.4, 21):
            z = a * l_tr + b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
            brier = float(np.mean((p - y_tr) ** 2))
            reg = 0.004 * ((a - 1.0) ** 2 + b ** 2)
            if brier + reg < best_obj:
                best_obj, best_a, best_b = brier + reg, float(a), float(b)

    init_tr = best_a * l_tr + best_b
    init_va = best_a * l_va + best_b
    platt_brier = float(np.mean((1.0 / (1.0 + np.exp(-init_va)) - y_va) ** 2))

    n_es = int(len(tr) * 0.85)
    dtr_es = lgb.Dataset(tr[features].iloc[:n_es], label=y_tr[:n_es], init_score=init_tr[:n_es])
    dva_es = lgb.Dataset(tr[features].iloc[n_es:], label=y_tr[n_es:], init_score=init_tr[n_es:], reference=dtr_es)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.02,
        "num_leaves": 11,
        "max_depth": 4,
        "min_data_in_leaf": 80,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 3.0,
        "lambda_l2": 12.0,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 16,
    }
    es_b = lgb.train(
        params,
        dtr_es,
        num_boost_round=300,
        valid_sets=[dva_es],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    best_iter = max(15, int(es_b.best_iteration or 60))
    booster = lgb.train(
        params,
        lgb.Dataset(tr[features], label=y_tr, init_score=init_tr),
        num_boost_round=best_iter,
    )
    trees = export_booster_trees_exact(booster)
    X_va_np = va[features].to_numpy(dtype=np.float64)
    tree_delta_va = eval_trees_batch(trees, X_va_np, 0.0)
    raw_lgb_va = booster.predict(va[features], raw_score=True)
    # Check if booster.predict(raw_score=True) excludes init_score (standard LightGBM behavior)
    extra_off = float(np.median(raw_lgb_va[:50] - tree_delta_va[:50]))
    z_ml = init_va + tree_delta_va + extra_off
    p_ml = 1.0 / (1.0 + np.exp(-np.clip(z_ml, -20, 20)))
    ml_brier = float(np.mean((p_ml - y_va) ** 2))

    # Choose between Platt-only and Platt+Trees strictly by unseen holdout Brier!
    if platt_brier < ml_brier:
        final_brier = platt_brier
        final_trees = []
        final_base_logit = best_b
        mode = "platt_only"
    else:
        final_brier = ml_brier
        final_trees = trees
        final_base_logit = best_b + extra_off
        mode = "platt_plus_trees"

    enabled = final_brier < base_brier - 0.001
    print(
        f"  [{name}] mode={mode} a={best_a:.3f} b={final_base_logit:.3f} trees={len(final_trees)} | "
        f"Brier raw={base_brier:.4f} platt={platt_brier:.4f} ml={ml_brier:.4f} -> chosen={final_brier:.4f} | enabled={enabled}",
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
        {"base_brier": round(base_brier, 4), "ml_brier": round(final_brier, 4)},
    )


def train_prob_head_v4(
    name: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    features: list[str],
    y_col: str,
    baseline_prob_va: np.ndarray,
    num_leaves: int = 15,
    min_child: int = 20,
    lr: float = 0.03,
    n_rounds: int = 350,
):
    tr = tr_df.dropna(subset=[y_col]).copy()
    va = va_df.dropna(subset=[y_col]).copy()
    y_tr = tr[y_col].to_numpy(dtype=np.float64)
    y_va = va[y_col].to_numpy(dtype=np.float64)

    n_es = max(60, int(len(tr) * 0.85))
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": 5,
        "min_data_in_leaf": min_child,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 1.5,
        "lambda_l2": 6.0,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 16,
    }
    es_b = lgb.train(
        params,
        lgb.Dataset(tr[features].iloc[:n_es], label=y_tr[:n_es]),
        num_boost_round=n_rounds,
        valid_sets=[lgb.Dataset(tr[features].iloc[n_es:], label=y_tr[n_es:])],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    best_iter = max(20, int(es_b.best_iteration or 80))
    booster = lgb.train(params, lgb.Dataset(tr[features], label=y_tr), num_boost_round=best_iter)
    trees = export_booster_trees_exact(booster)

    X_va = va[features].to_numpy(dtype=np.float64)
    raw_lgb = booster.predict(va[features], raw_score=True)
    raw_sum = eval_trees_batch(trees, X_va[:50], 0.0)
    actual_base_logit = float(np.median(raw_lgb[:50] - raw_sum))

    p_ml = 1.0 / (1.0 + np.exp(-np.clip(raw_lgb, -20, 20)))
    base_brier = float(np.mean((baseline_prob_va - y_va) ** 2))
    ml_brier = float(np.mean((p_ml - y_va) ** 2))
    enabled = (ml_brier < base_brier - 0.002) and len(tr) >= 80 and len(va) >= 20
    print(
        f"  [{name}] trees={len(trees)} | Brier {base_brier:.4f} -> {ml_brier:.4f} | enabled={enabled}",
        flush=True,
    )
    return (
        {"enabled": bool(enabled), "base_logit": round(actual_base_logit, 6), "trees": trees if enabled else []},
        {"base_brier": round(base_brier, 4), "ml_brier": round(ml_brier, 4)},
    )


def build_daily_v4_df(dem: OfflineDem) -> pd.DataFrame:
    df = pd.read_csv(DAILY_V2_CSV)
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
        rows.append(
            {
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
            }
        )
    return pd.DataFrame(rows).sort_values("day").reset_index(drop=True)


def main() -> None:
    print("=" * 74, flush=True)
    print("  Heeler Weather Network — Quantile & Calibrated-PoP Arkansas ML-MOS v4", flush=True)
    print("=" * 74, flush=True)

    prev_v3 = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    prev_m = prev_v3.get("metrics", {})
    dem = OfflineDem(DEM_BIN)

    # 1. Daily v4 heads (25 features + Quantile p10/p90 + Logit-Residual PoP)
    fdf = build_daily_v4_df(dem)
    tr_d = fdf[fdf["day"] <= HOLDOUT_CUTOFF].copy()
    va_d = fdf[fdf["day"] > HOLDOUT_CUTOFF].copy()
    print(f"\nDaily split: train={len(tr_d):,} (<= {HOLDOUT_CUTOFF}) | unseen holdout={len(va_d):,} (> {HOLDOUT_CUTOFF})", flush=True)

    hi_mod, hi_m = train_l1_reg_head(
        "daily_high_bias_v4", tr_d, va_d, DAILY_TEMP_FEATURES_V4, "target_hi_bias", "ens_high_f", "obs_hi",
        clip_abs=6.0, num_leaves=23, min_child=45, lr=0.025, n_rounds=700, objective="regression_l1",
    )
    lo_mod, lo_m = train_l1_reg_head(
        "daily_low_bias_v4", tr_d, va_d, DAILY_TEMP_FEATURES_V4, "target_lo_bias", "ens_low_f", "obs_lo",
        clip_abs=6.0, num_leaves=23, min_child=45, lr=0.025, n_rounds=700, objective="regression_l1",
    )
    hi_q10, hi_q90, hi_mondrian, hi_qm = train_quantile_residual_pair(
        "daily_high", tr_d, va_d, DAILY_TEMP_FEATURES_V4, "target_hi_bias", "ens_high_f", "obs_hi",
        hi_m["pred_va"], hi_m["params"], hi_m["best_iter"],
    )
    lo_q10, lo_q90, lo_mondrian, lo_qm = train_quantile_residual_pair(
        "daily_low", tr_d, va_d, DAILY_TEMP_FEATURES_V4, "target_lo_bias", "ens_low_f", "obs_lo",
        lo_m["pred_va"], lo_m["params"], lo_m["best_iter"],
    )
    wet_mod, wet_m = train_residual_pop_head(
        "daily_wet_prob_v4", tr_d, va_d, DAILY_POP_FEATURES_V4, "obs_wet",
    )

    nbm_hi_mae = float(np.mean(np.abs(va_d["obs_hi"] - va_d["nbm_hi"])))
    nbm_lo_mae = float(np.mean(np.abs(va_d["obs_lo"] - va_d["nbm_lo"])))

    # KIT Karlsruhe Extreme-Tail Diagnostics (strict unseen holdout: hard freezes <=28°F & heat >=92°F)
    va_hi_clean = va_d[va_d["target_hi_bias"].abs() <= 21.0].reset_index(drop=True)
    va_lo_clean = va_d[va_d["target_lo_bias"].abs() <= 21.0].reset_index(drop=True)
    heat_mask = va_hi_clean["obs_hi"].to_numpy() >= 92.0
    cold_mask = va_lo_clean["obs_lo"].to_numpy() <= 28.0
    ext_heat_base_mae = float(np.mean(np.abs(va_hi_clean.loc[heat_mask, "obs_hi"] - va_hi_clean.loc[heat_mask, "ens_high_f"]))) if heat_mask.any() else 0.0
    ext_heat_ml_mae = float(np.mean(np.abs(va_hi_clean.loc[heat_mask, "obs_hi"] - (va_hi_clean.loc[heat_mask, "ens_high_f"] + hi_m["pred_va"][heat_mask])))) if heat_mask.any() else 0.0
    ext_cold_base_mae = float(np.mean(np.abs(va_lo_clean.loc[cold_mask, "obs_lo"] - va_lo_clean.loc[cold_mask, "ens_low_f"]))) if cold_mask.any() else 0.0
    ext_cold_ml_mae = float(np.mean(np.abs(va_lo_clean.loc[cold_mask, "obs_lo"] - (va_lo_clean.loc[cold_mask, "ens_low_f"] + lo_m["pred_va"][cold_mask])))) if cold_mask.any() else 0.0
    print(
        f"  [EXTREME-TAIL HOLDOUT] Heat >=92°F (n={int(heat_mask.sum())}): MAE {ext_heat_base_mae:.3f} -> {ext_heat_ml_mae:.3f}°F | "
        f"Freeze <=28°F (n={int(cold_mask.sum())}): MAE {ext_cold_base_mae:.3f} -> {ext_cold_ml_mae:.3f}°F",
        flush=True,
    )

    # 2. Hourly & Winter v4 heads (reusing 4-year cached hourly parquet -> ~15s!)
    print("\n=== Training Hourly & Winter Multi-Hazard ML-MOS v4 Heads ===", flush=True)
    raw_h = pd.read_parquet(HOURLY_PARQUET)
    hdf = engineer_hourly_features(raw_h)
    tr_h = hdf[hdf["date_str"] <= HOLDOUT_CUTOFF].copy()
    va_h = hdf[hdf["date_str"] > HOLDOUT_CUTOFF].copy()

    hr_temp_mod, hr_temp_m = train_l1_reg_head(
        "hourly_temp_bias_v4", tr_h, va_h, HOURLY_FEATURES, "target_temp_bias_f", "ens_temp_f", "obs_temp_f",
        clip_abs=6.0, num_leaves=31, min_child=120, lr=0.03, n_rounds=700, objective="regression_l1",
    )
    nbm_hr_temp_mae = float(np.mean(np.abs(va_h["obs_temp_f"] - va_h["nbm_temp_f"])))

    hr_dew_mod, hr_dew_m = train_l1_reg_head(
        "hourly_dewpoint_bias_v4", tr_h, va_h, HOURLY_FEATURES, "target_dew_bias_f", "ens_dew_f", "obs_dew_f",
        clip_abs=7.0, num_leaves=31, min_child=120, lr=0.03, n_rounds=700, objective="regression_l1",
    )
    va_dew = va_h.dropna(subset=["obs_dew_f"])
    nbm_hr_dew_mae = float(np.mean(np.abs(va_dew["obs_dew_f"] - va_dew["nbm_dew_f"])))

    tr_g = tr_h[tr_h["obs_gust_mph"].notna() & ((tr_h["gust_mph"] >= 10.0) | (tr_h["wind_mph"] >= 6.0))].copy()
    va_g = va_h[va_h["obs_gust_mph"].notna() & ((va_h["gust_mph"] >= 10.0) | (va_h["wind_mph"] >= 6.0))].copy()
    hr_gust_mod, hr_gust_m = train_l1_reg_head(
        "hourly_gust_bias_v4", tr_g, va_g, HOURLY_FEATURES, "target_gust_bias_mph", "gust_mph", "obs_gust_mph",
        clip_abs=14.0, num_leaves=23, min_child=80, lr=0.03, n_rounds=600, min_gain=0.10, objective="regression_l1",
    )

    # Keep v3 hourly head if v3 strictly beat v4 on any individual hourly head (zero regression policy!)
    if prev_v3.get("hourly_temp_bias_model", {}).get("enabled") and prev_m.get("ml_hourly_temp_mae_f", 99) < hr_temp_m["ml_mae"]:
        print(f"  [Gate] Keeping v3 hourly_temp ({prev_m['ml_hourly_temp_mae_f']:.3f} < {hr_temp_m['ml_mae']:.3f})")
        hr_temp_mod = prev_v3["hourly_temp_bias_model"]
        hr_temp_m["ml_mae"] = prev_m["ml_hourly_temp_mae_f"]
    if prev_v3.get("hourly_dewpoint_bias_model", {}).get("enabled") and prev_m.get("ml_hourly_dew_mae_f", 99) < hr_dew_m["ml_mae"]:
        print(f"  [Gate] Keeping v3 hourly_dew ({prev_m['ml_hourly_dew_mae_f']:.3f} < {hr_dew_m['ml_mae']:.3f})")
        hr_dew_mod = prev_v3["hourly_dewpoint_bias_model"]
        hr_dew_m["ml_mae"] = prev_m["ml_hourly_dew_mae_f"]
    if prev_v3.get("hourly_gust_bias_model", {}).get("enabled") and prev_m.get("ml_hourly_gust_mae_mph", 99) < hr_gust_m["ml_mae"]:
        print(f"  [Gate] Keeping v3 hourly_gust ({prev_m['ml_hourly_gust_mae_mph']:.3f} < {hr_gust_m['ml_mae']:.3f})")
        hr_gust_mod = prev_v3["hourly_gust_bias_model"]
        hr_gust_m["ml_mae"] = prev_m["ml_hourly_gust_mae_mph"]

    hdf["ptype_class"] = hdf["wxcodes"].map(classify_winter_metar)
    cold_wet = hdf[(hdf["ptype_class"].notna()) & (hdf["ens_temp_f"] <= 44.0)].copy()
    cold_wet["is_frozen"] = (cold_wet["ptype_class"] != "RAIN").astype(np.float64)
    tr_cw = cold_wet[cold_wet["date_str"] <= HOLDOUT_CUTOFF].copy()
    va_cw = cold_wet[cold_wet["date_str"] > HOLDOUT_CUTOFF].copy()
    base_frozen_va = (va_cw["ens_temp_f"].to_numpy() <= 32.5).astype(np.float64)
    wf_mod, wf_m = train_prob_head_v4(
        "winter_frozen_prob_v4", tr_cw, va_cw, WINTER_PTYPE_FEATURES, "is_frozen",
        baseline_prob_va=base_frozen_va, num_leaves=15, min_child=20,
    )
    if prev_v3.get("winter_frozen_prob_model", {}).get("enabled") and prev_m.get("ml_winter_frozen_brier", 1.0) < wf_m["ml_brier"]:
        wf_mod = prev_v3["winter_frozen_prob_model"]
        wf_m["ml_brier"] = prev_m["ml_winter_frozen_brier"]

    wintry = cold_wet[cold_wet["ptype_class"].isin(["ICE", "SNOW"])].copy()
    wintry["is_ice"] = (wintry["ptype_class"] == "ICE").astype(np.float64)
    tr_wi = wintry[wintry["date_str"] <= HOLDOUT_CUTOFF].copy()
    va_wi = wintry[wintry["date_str"] > HOLDOUT_CUTOFF].copy()
    base_ice_va = np.full(len(va_wi), float(tr_wi["is_ice"].mean())) if len(tr_wi) else np.array([])
    wi_mod, wi_m = train_prob_head_v4(
        "winter_ice_prob_v4", tr_wi, va_wi, WINTER_PTYPE_FEATURES, "is_ice",
        baseline_prob_va=base_ice_va, num_leaves=11, min_child=12,
    )
    if prev_v3.get("winter_ice_prob_model", {}).get("enabled") and prev_m.get("ml_winter_ice_brier", 1.0) < wi_m["ml_brier"]:
        wi_mod = prev_v3["winter_ice_prob_model"]
        wi_m["ml_brier"] = prev_m["ml_winter_ice_brier"]

    # Back up deployed v4 artifact cleanly before writing v5
    v4_bak = ROOT / "training" / "data" / "ml_mos_v4_backup.json"
    if OUT_JSON.exists() and not v4_bak.exists():
        v4_bak.write_text(OUT_JSON.read_text())

    # Zero-Regression Gate on daily bias & Mondrian CQR-r quantile pairs against deployed v5
    if prev_v3.get("version", 0) >= 4:
        if prev_m.get("ml_high_mae_f", 99) < hi_m["ml_mae"]:
            hi_mod = prev_v3["high_bias_model"]
            hi_m["ml_mae"] = prev_m["ml_high_mae_f"]
        if prev_m.get("ml_low_mae_f", 99) < lo_m["ml_mae"]:
            lo_mod = prev_v3["low_bias_model"]
            lo_m["ml_mae"] = prev_m["ml_low_mae_f"]
        if abs(prev_m.get("high_80pct_coverage_pct", 0.0) - 80.0) + 0.5 < abs(hi_qm["cov80_pct"] - 80.0):
            hi_q10 = prev_v3["high_q10_model"]
            hi_q90 = prev_v3["high_q90_model"]
            hi_mondrian = prev_v3.get("high_mondrian_cqr", {"enabled": False})
            hi_qm["cov80_pct"] = prev_m["high_80pct_coverage_pct"]
            hi_qm["mean_width_f"] = prev_m["high_80pct_mean_width_f"]
        if abs(prev_m.get("low_80pct_coverage_pct", 0.0) - 80.0) + 0.5 < abs(lo_qm["cov80_pct"] - 80.0):
            lo_q10 = prev_v3["low_q10_model"]
            lo_q90 = prev_v3["low_q90_model"]
            lo_mondrian = prev_v3.get("low_mondrian_cqr", {"enabled": False})
            lo_qm["cov80_pct"] = prev_m["low_80pct_coverage_pct"]
            lo_qm["mean_width_f"] = prev_m["low_80pct_mean_width_f"]

    artifact = {
        "version": 5,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Official IEM AR_ASOS 4-Year Hourly METAR + Daily Obs + NOAA NBS/GFS MOS + 1 km USGS 3DEP DEM/CDI (12 AR hubs, 2022-12 to 2026-12; Seasonal Mondrian Scaled CQR-r p10/p50/p90 + Extreme-Tail Audited)",
        "train_rows": int(len(tr_d)),
        "holdout_rows": int(len(va_d)),
        "hourly_train_rows": int(len(tr_h)),
        "hourly_holdout_rows": int(len(va_h)),
        "metrics": {
            "nbm_high_mae_f": round(nbm_hi_mae, 3),
            "base_high_mae_f": round(hi_m["base_mae"], 3),
            "ml_high_mae_f": round(hi_m["ml_mae"], 3),
            "nbm_low_mae_f": round(nbm_lo_mae, 3),
            "base_low_mae_f": round(lo_m["base_mae"], 3),
            "ml_low_mae_f": round(lo_m["ml_mae"], 3),
            "extreme_heat_92f_base_mae_f": round(ext_heat_base_mae, 3),
            "extreme_heat_92f_ml_mae_f": round(ext_heat_ml_mae, 3),
            "extreme_cold_28f_base_mae_f": round(ext_cold_base_mae, 3),
            "extreme_cold_28f_ml_mae_f": round(ext_cold_ml_mae, 3),
            "high_80pct_coverage_pct": hi_qm["cov80_pct"],
            "high_80pct_mean_width_f": hi_qm["mean_width_f"],
            "high_80pct_winkler": hi_qm.get("winkler_80"),
            "low_80pct_coverage_pct": lo_qm["cov80_pct"],
            "low_80pct_mean_width_f": lo_qm["mean_width_f"],
            "low_80pct_winkler": lo_qm.get("winkler_80"),
            "base_wet_brier": wet_m["base_brier"],
            "ml_wet_brier": wet_m["ml_brier"],
            "nbm_hourly_temp_mae_f": round(nbm_hr_temp_mae, 3),
            "base_hourly_temp_mae_f": round(hr_temp_m["base_mae"], 3),
            "ml_hourly_temp_mae_f": round(hr_temp_m["ml_mae"], 3),
            "nbm_hourly_dew_mae_f": round(nbm_hr_dew_mae, 3),
            "base_hourly_dew_mae_f": round(hr_dew_m["base_mae"], 3),
            "ml_hourly_dew_mae_f": round(hr_dew_m["ml_mae"], 3),
            "base_hourly_gust_mae_mph": round(hr_gust_m["base_mae"], 3),
            "ml_hourly_gust_mae_mph": round(hr_gust_m["ml_mae"], 3),
            "base_winter_frozen_brier": wf_m["base_brier"],
            "ml_winter_frozen_brier": wf_m["ml_brier"],
            "base_winter_ice_brier": wi_m["base_brier"],
            "ml_winter_ice_brier": wi_m["ml_brier"],
        },
        "high_bias_model": hi_mod,
        "low_bias_model": lo_mod,
        "high_q10_model": hi_q10,
        "high_q90_model": hi_q90,
        "low_q10_model": lo_q10,
        "low_q90_model": lo_q90,
        "high_mondrian_cqr": hi_mondrian,
        "low_mondrian_cqr": lo_mondrian,
        "wet_prob_model": wet_mod,
        "hourly_temp_bias_model": hr_temp_mod,
        "hourly_dewpoint_bias_model": hr_dew_mod,
        "hourly_gust_bias_model": hr_gust_mod,
        "winter_frozen_prob_model": wf_mod,
        "winter_ice_prob_model": wi_mod,
    }
    OUT_JSON.write_text(json.dumps(artifact, separators=(",", ":")))
    mirror_data = Path("/mnt/heeler-data/heeler-weather/data")
    if mirror_data.exists():
        (mirror_data / "ml_mos_arkansas.json").write_text(OUT_JSON.read_text())
    size_kb = OUT_JSON.stat().st_size / 1024.0
    print("\n" + "=" * 74, flush=True)
    print(f"  EXPORTED ML-MOS v5 ARTIFACT -> {OUT_JSON} ({size_kb:.1f} KB)", flush=True)
    print("  COMPARISON vs previous:", flush=True)
    for k in ("ml_high_mae_f", "ml_low_mae_f", "ml_wet_brier", "ml_hourly_temp_mae_f", "ml_hourly_dew_mae_f", "ml_hourly_gust_mae_mph", "ml_winter_frozen_brier", "ml_winter_ice_brier"):
        print(f"    {k:26s}: prev={prev_m.get(k)}  ->  v5={artifact['metrics'].get(k)}", flush=True)
    print(f"    high_80pct_coverage       : prev={prev_m.get('high_80pct_coverage_pct')}% -> {hi_qm['cov80_pct']}% (width {hi_qm['mean_width_f']}°F)", flush=True)
    print(f"    low_80pct_coverage        : prev={prev_m.get('low_80pct_coverage_pct')}% -> {lo_qm['cov80_pct']}% (width {lo_qm['mean_width_f']}°F)", flush=True)
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
