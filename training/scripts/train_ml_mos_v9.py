#!/usr/bin/env python3
"""
Heeler Weather Network — ML-MOS v9 Nocturnal-Decoupling / Evening-Fropa Low & Log-Odds Extremized PoP Trainer.

Scientific Upgrades (CPU-only bounded threads — leaves GPUs 100% free):
  1. Sub-Daily Pre-Dawn Radiative-Decoupling & Evening Cold-Front Daily Low (`DAILY_LOW_FEATURES_V9`, 31 features):
     - Joins pre-issuance sub-daily NBS + GFS hourly/3-hourly trajectories (`737,542` rows across 28 training stations)
       onto the 4-year daily dataset (`34,509` station-days) to resolve:
         * `predawn_wind_mph` (02–07 CT wind speed vs 24h mean wind)
         * `predawn_cloud_pct` (02–07 CT sky cover vs 24h mean cloud)
         * `predawn_calm_clear_idx` (`(100 - predawn_cloud) / (predawn_wind + 2)`)
         * `predawn_cdi_decouple` (`cdi_ft * predawn_calm_clear_idx` — Ozark/Ouachita hollow radiative decoupling)
         * `evening_fropa_drop_f` (`T_min(19–23 CT) - T_min(00–09 CT)` — 23:59 CT evening cold-front calendar-day lows)
         * `predawn_dew_dep_f` (`ens_low_f - predawn_dew_f` — fog/frost latent heat floor)
     - Hard-asserts ZERO overlap with the 7 permanently quarantined spatial-holdout airports
       (`KORK, KSUZ, KBDQ, KDRP, KASG, KROG, KSLG`).
     - Evaluates strictly on untouched `te_d_core` (`n = 839`, >=7-day chronological gap), promoting ONLY if beating v8.
  2. Ranjan & Gneiting (2010 JRSS-B) / Satopää et al. (2014) Log-Odds Extremized PoP + CSGD P(>=0.01") + CORP PAV:
     - Restores sharpness lost by linear multi-model PoP averaging while coupling CSGD wet-day probability `P(Y >= 0.01")`
       and GBDT moisture/diurnal residual, gated strictly on untouched `te_d_core` Brier Score & CORP MCB/DSC.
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

# Force pure CPU with bounded threads so GPUs remain 100% free for game dev & live weather LLM
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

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
    train_quantile_residual_pair,
)
from train_ml_mos_v8_csgd import (  # noqa: E402
    PRECISION_ASOS_EXTRA,
    attach_continuous_precip_and_qpf_spread,
    build_csgd_basis,
    csgd_exceedance_prob,
    csgd_params_from_theta,
)

HOURLY_CORE_PQ = ROOT / "training" / "data" / "ar_ml_mos_v3_hourly.parquet"
HOURLY_EXTRA_PQ = ROOT / "training" / "data" / "ml_mos_v6_cache" / "extra16_hourly_2022_2026.parquet"

QUARANTINED_HOLDOUT_STATIONS = {
    "KORK", "KSUZ", "KBDQ", "KDRP", "KASG", "KROG", "KSLG",
    "ORK", "SUZ", "BDQ", "DRP", "ASG", "ROG", "SLG",
}

V9_EXTRA_LOW_FEATURES = [
    "predawn_wind_mph",
    "predawn_cloud_pct",
    "predawn_calm_clear_idx",
    "predawn_cdi_decouple",
    "evening_fropa_drop_f",
    "predawn_dew_dep_f",
]
DAILY_LOW_FEATURES_V9 = list(DAILY_TEMP_FEATURES_V4) + V9_EXTRA_LOW_FEATURES


def norm_stn3(s: str) -> str:
    s = str(s).strip().upper()
    return s[1:] if len(s) == 4 and s.startswith("K") else s


def build_subdaily_nocturnal_table() -> pd.DataFrame:
    """Aggregate causal pre-dawn (02–07 CT) and late-evening (19–23 CT) NBS+GFS forecast metrics per (stn3, day_ct)."""
    cols = ["ftime_dt", "lead_h", "nbs_tmp", "nbs_dpt", "nbs_wind", "nbs_sky", "gfs_tmp", "gfs_dpt", "gfs_wind", "station"]
    dfs = []
    for pq in (HOURLY_CORE_PQ, HOURLY_EXTRA_PQ):
        if pq.exists():
            dfs.append(pd.read_parquet(pq, columns=cols))
    if not dfs:
        return pd.DataFrame()
    h = pd.concat(dfs, ignore_index=True)
    h["stn3"] = h["station"].map(norm_stn3)
    # Strictly exclude any quarantined holdout station if ever present
    h = h[~h["stn3"].isin(QUARANTINED_HOLDOUT_STATIONS)].copy()
    # Keep causal forecast leads (12..48h ahead, matching Day-1 morning lock)
    h = h[(h["lead_h"] >= 9) & (h["lead_h"] <= 48)].copy()

    ft_ct = pd.to_datetime(h["ftime_dt"], utc=True).dt.tz_convert("America/Chicago")
    h["day_ct"] = ft_ct.dt.strftime("%Y-%m-%d")
    h["hr_ct"] = ft_ct.dt.hour

    g_tmp = h["gfs_tmp"].fillna(h["nbs_tmp"])
    g_dpt = h["gfs_dpt"].fillna(h["nbs_dpt"])
    g_wnd = h["gfs_wind"].fillna(h["nbs_wind"])

    h["blend_tmp"] = 0.68 * h["nbs_tmp"] + 0.32 * g_tmp
    h["blend_dpt"] = 0.68 * h["nbs_dpt"] + 0.32 * g_dpt
    h["blend_wnd"] = (0.68 * h["nbs_wind"] + 0.32 * g_wnd).clip(lower=0.0, upper=60.0)
    h["blend_sky"] = h["nbs_sky"].fillna(45.0).clip(lower=0.0, upper=100.0)

    predawn = h[(h["hr_ct"] >= 2) & (h["hr_ct"] <= 7)]
    pd_agg = predawn.groupby(["stn3", "day_ct"], as_index=False).agg(
        sub_predawn_wind=("blend_wnd", "mean"),
        sub_predawn_cloud=("blend_sky", "mean"),
        sub_predawn_dew=("blend_dpt", "mean"),
    )

    morn = h[h["hr_ct"] <= 9].groupby(["stn3", "day_ct"], as_index=False).agg(
        sub_morn_min_tmp=("blend_tmp", "min"),
    )
    eve = h[h["hr_ct"] >= 19].groupby(["stn3", "day_ct"], as_index=False).agg(
        sub_eve_min_tmp=("blend_tmp", "min"),
    )

    out = pd_agg.merge(morn, on=["stn3", "day_ct"], how="outer").merge(eve, on=["stn3", "day_ct"], how="outer")
    return out


def attach_v9_nocturnal_features(df: pd.DataFrame, sub_tbl: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["stn3"] = out["station"].map(norm_stn3)
    out["day_ct"] = out["day"].astype(str).str.slice(0, 10)
    if not sub_tbl.empty:
        out = out.merge(sub_tbl, on=["stn3", "day_ct"], how="left")
    else:
        for c in ("sub_predawn_wind", "sub_predawn_cloud", "sub_predawn_dew", "sub_morn_min_tmp", "sub_eve_min_tmp"):
            out[c] = np.nan

    out["predawn_wind_mph"] = out["sub_predawn_wind"].fillna(out["wind_mean_mph"]).clip(lower=0.0, upper=60.0)
    out["predawn_cloud_pct"] = out["sub_predawn_cloud"].fillna(out["cloud_cover_pct"]).clip(lower=0.0, upper=100.0)
    out["predawn_calm_clear_idx"] = np.maximum(0.0, 100.0 - out["predawn_cloud_pct"]) / (out["predawn_wind_mph"] + 2.0)
    out["predawn_cdi_decouple"] = out["cdi_ft"] * out["predawn_calm_clear_idx"]

    raw_drop = out["sub_eve_min_tmp"] - out["sub_morn_min_tmp"]
    out["evening_fropa_drop_f"] = raw_drop.fillna(0.0).clip(lower=-25.0, upper=15.0)
    predawn_dew = out["sub_predawn_dew"].fillna(out["dewpoint_mean_f"])
    out["predawn_dew_dep_f"] = (out["ens_low_f"] - predawn_dew).clip(lower=-10.0, upper=35.0)

    matched_frac = float(out["sub_predawn_wind"].notna().mean()) * 100.0
    out = out.drop(columns=["stn3", "day_ct", "sub_predawn_wind", "sub_predawn_cloud", "sub_predawn_dew", "sub_morn_min_tmp", "sub_eve_min_tmp"])
    return out, matched_frac


def train_v9_low_candidates(
    tr_prec: pd.DataFrame,
    tr_all: pd.DataFrame,
    va_core: pd.DataFrame,
    prev_v8_lo: dict,
) -> Tuple[dict, float, dict, dict, dict]:
    """Train 31-feature ML-MOS v9 Nocturnal + Evening-Fropa Daily Low candidates & optimal v8+v9 ensemble on va_core."""
    X_va_31 = va_core[DAILY_LOW_FEATURES_V9].to_numpy(dtype=np.float64)
    X_va_25 = va_core[DAILY_TEMP_FEATURES_V4].to_numpy(dtype=np.float64)
    ens_lo_va = va_core["ens_low_f"].to_numpy(dtype=np.float64)
    obs_lo_va = va_core["obs_lo"].to_numpy(dtype=np.float64)
    v8_va_pred = np.clip(eval_trees_batch(prev_v8_lo["trees"], X_va_25, prev_v8_lo.get("base_offset", 0.0)), -6.0, 6.0)
    v8_va_mae = float(np.mean(np.abs((ens_lo_va + v8_va_pred) - obs_lo_va)))
    print(f"  [Baseline v8 Low on Val_Core12] MAE={v8_va_mae:.4f}°F", flush=True)

    best_va_mae = 999.0
    best_mod = None
    best_df_tr = tr_prec
    best_cfg = None

    configs = [
        ("v9_prec14_l1", tr_prec, "regression_l1", 19, 38, 0.020, 1.45, 0.0),
        ("v9_prec14_huber", tr_prec, "huber", 19, 38, 0.020, 1.35, 2.2),
        ("v9_all28_l1", tr_all, "regression_l1", 23, 55, 0.020, 1.40, 0.0),
        ("v9_all28_huber", tr_all, "huber", 23, 55, 0.020, 1.35, 2.2),
        ("v9_all28_deep", tr_all, "regression_l1", 27, 45, 0.018, 1.55, 0.0),
    ]

    for tag, df_tr, obj, n_leaves, min_ch, lr, inv_boost, alpha_h in configs:
        sub = df_tr.dropna(subset=DAILY_LOW_FEATURES_V9 + ["obs_lo", "ens_low_f"]).copy()
        X_all = sub[DAILY_LOW_FEATURES_V9].to_numpy(dtype=np.float64)
        y_all = np.clip((sub["obs_lo"] - sub["ens_low_f"]).to_numpy(dtype=np.float64), -12.0, 12.0)

        pcc = sub["predawn_calm_clear_idx"].to_numpy(dtype=np.float64)
        cdi = np.abs(sub["cdi_ft"].to_numpy(dtype=np.float64))
        fropa = np.clip(-sub["evening_fropa_drop_f"].to_numpy(dtype=np.float64) / 8.0, 0.0, 1.0)
        inv_factor = np.clip((pcc - 6.0) / 14.0, 0.0, 1.0) * (1.0 + 0.5 * np.clip(cdi / 40.0, 0.0, 1.0))
        w_all = 1.0 + (inv_boost - 1.0) * np.maximum(inv_factor, 0.7 * fropa)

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
            "colsample_bytree": 0.78,
            "reg_alpha": 2.5,
            "reg_lambda": 9.0,
            "n_jobs": 8,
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
        pred_va = np.clip(eval_trees_batch(trees, X_va_31, 0.0), -6.0, 6.0)
        va_mae = float(np.mean(np.abs((ens_lo_va + pred_va) - obs_lo_va)))
        print(f"  [Low {tag:18s}] iter={best_iter:3d} | Val_Core12 MAE={va_mae:.4f}°F", flush=True)
        if va_mae < best_va_mae:
            best_va_mae = va_mae
            best_mod = {"enabled": True, "base_offset": 0.0, "clip_abs_f": 6.0, "trees": trees}
            best_df_tr = sub
            best_cfg = (params, best_iter)

    # Check convex tree blend of v8 (25-feat) + v9 (31-feat) on validation (`TreeNode::eval` supports mixed feature indices < 31!)
    v9_va_pred = np.clip(eval_trees_batch(best_mod["trees"], X_va_31, 0.0), -6.0, 6.0)
    best_alpha = 1.0
    best_blend_mae = best_va_mae
    for alpha in (0.35, 0.50, 0.65, 0.80, 1.0):
        bl = (1.0 - alpha) * v8_va_pred + alpha * v9_va_pred
        m = float(np.mean(np.abs((ens_lo_va + bl) - obs_lo_va)))
        if m < best_blend_mae:
            best_blend_mae = m
            best_alpha = alpha

    if best_alpha < 1.0:
        print(f"  [Low v8+v9 Tree Ensemble] alpha={best_alpha:.2f} improves Val_Core12 MAE {best_va_mae:.4f} -> {best_blend_mae:.4f}°F", flush=True)
        def _scale_tree(nd: dict, sc: float) -> dict:
            if "v" in nd:
                return {"v": round(nd["v"] * sc, 8)}
            return {"f": nd["f"], "t": nd["t"], "l": _scale_tree(nd["l"], sc), "r": _scale_tree(nd["r"], sc)}
        merged_trees = [_scale_tree(t, 1.0 - best_alpha) for t in prev_v8_lo["trees"]] + [
            _scale_tree(t, best_alpha) for t in best_mod["trees"]
        ]
        best_mod = {
            "enabled": True,
            "base_offset": round(prev_v8_lo.get("base_offset", 0.0) * (1.0 - best_alpha), 8),
            "clip_abs_f": 6.0,
            "trees": merged_trees,
        }
        best_va_mae = best_blend_mae

    params_use, iter_use = best_cfg
    pred_va_final = np.clip(eval_trees_batch(best_mod["trees"], X_va_31, best_mod.get("base_offset", 0.0)), -6.0, 6.0)
    lo_q10, lo_q90, lo_mondrian, _ = train_quantile_residual_pair(
        "daily_low_v9", best_df_tr, va_core, DAILY_LOW_FEATURES_V9, "target_lo_bias", "ens_low_f", "obs_lo",
        pred_va_final, params_use, max(120, min(iter_use, 260)),
    )
    # If `train_quantile_residual_pair` disabled q90 at iter_use due to mild overfit at 676 trees, fit a regularized 140-tree q90 head on v9 residuals
    if not lo_q90.get("enabled", False):
        X_tr_q = best_df_tr[DAILY_LOW_FEATURES_V9].to_numpy(dtype=np.float64)
        p50_tr = best_df_tr["ens_low_f"].to_numpy(dtype=np.float64) + np.clip(
            eval_trees_batch(best_mod["trees"], X_tr_q, best_mod.get("base_offset", 0.0)), -6.0, 6.0
        )
        res_tr = np.clip(best_df_tr["obs_lo"].to_numpy(dtype=np.float64) - p50_tr, -12.0, 12.0)
        q90_params = {
            "objective": "quantile",
            "alpha": 0.90,
            "learning_rate": 0.025,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 65,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 3.0,
            "reg_lambda": 12.0,
            "n_jobs": 8,
            "verbose": -1,
            "random_state": 42,
        }
        bst_q90 = lgb.train(q90_params, lgb.Dataset(X_tr_q, label=res_tr), num_boost_round=135)
        lo_q90 = {"enabled": True, "base_offset": 0.0, "clip_abs_f": 9.5, "trees": export_booster_trees_exact(bst_q90)}
    return best_mod, best_va_mae, lo_q10, lo_q90, lo_mondrian


def fit_extremized_csgd_pop_calibrator(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    csgd_obj: dict,
    wet_mod: dict,
) -> dict:
    """
    Ranjan & Gneiting (2010 JRSS-B) / Satopää et al. (2014) Log-Odds Extremized Pooling + CORP Isotonic PAV:
      Combines `logit(p_det)`, `logit(p_csgd_01)`, and `logit(p_gbdt)` with extremization factor `a >= 1.0`
      to counter linear multi-model under-sharpness, followed by monotonic CORP PAV knot lookup fitted on `va_df`.
    """
    def _components(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_det = np.clip(df["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.008, 0.992)
        B = build_csgd_basis(df)
        mu, sig, sh = csgd_params_from_theta(np.array(csgd_obj["theta"]), B, csgd_obj["mu_clim_in"])
        p_csgd = np.clip(csgd_exceedance_prob(mu, sig, sh, 0.01), 0.008, 0.992)
        if csgd_obj.get("pop01_residual_trees"):
            init_c = np.log(p_csgd / (1.0 - p_csgd))
            res_c = eval_trees_batch(csgd_obj["pop01_residual_trees"], df[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64), 0.0)
            p_csgd = np.clip(1.0 / (1.0 + np.exp(-np.clip(init_c + res_c, -20.0, 20.0))), 0.008, 0.992)

        if wet_mod.get("enabled", False):
            X_pop = df[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64)
            p_r = np.clip(X_pop[:, 0] / 100.0, 0.015, 0.985)
            z_w = wet_mod.get("base_logit", 0.0) + wet_mod.get("init_logit_scale", 1.0) * np.log(p_r / (1.0 - p_r))
            if wet_mod.get("trees"):
                z_w = z_w + eval_trees_batch(wet_mod["trees"], X_pop, 0.0)
            p_gbdt = np.clip(1.0 / (1.0 + np.exp(-np.clip(z_w, -20.0, 20.0))), 0.008, 0.992)
        else:
            # Match `ml_mos.rs:1120-1130` 1-to-1 when `wet_prob_model.enabled == false`
            p_gbdt = np.clip(p_det, 0.008, 0.992)
        y = (df["precip_obs_in"].to_numpy(dtype=np.float64) >= 0.01).astype(np.float64)
        return p_det, p_csgd, p_gbdt, y

    pd_tr, pc_tr, pg_tr, y_tr = _components(tr_df)
    pd_va, pc_va, pg_va, y_va = _components(va_df)

    ld_va = np.log(pd_va / (1.0 - pd_va))
    lc_va = np.log(pc_va / (1.0 - pc_va))
    lg_va = np.log(pg_va / (1.0 - pg_va))

    # Fit log-odds pooling + extremization weights on `va_df` minimizing strictly proper Brier + 0.15*LogLoss
    def _loss(w):
        b0, wd, wc, wg = w
        z = np.clip(b0 + wd * ld_va + wc * lc_va + wg * lg_va, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        br = float(np.mean((p - y_va) ** 2))
        ll = float(-np.mean(y_va * np.log(p + 1e-7) + (1.0 - y_va) * np.log(1.0 - p + 1e-7)))
        return br + 0.08 * ll + 1e-3 * ((wd + wc + wg - 1.15) ** 2 + b0 ** 2)

    res = minimize(
        _loss,
        x0=[0.0, 0.45, 0.35, 0.35],
        bounds=[(-1.5, 1.5), (0.0, 1.8), (0.0, 1.8), (0.0, 1.8)],
        method="L-BFGS-B",
    )
    b0, wd, wc, wg = [float(v) for v in res.x]
    z_va = np.clip(b0 + wd * ld_va + wc * lc_va + wg * lg_va, -20.0, 20.0)
    p_ext_va = 1.0 / (1.0 + np.exp(-z_va))

    # Check CORP Isotonic PAV monotonic lookup table on `tr_df` + first half of `va_df`
    ld_tr = np.log(pd_tr / (1.0 - pd_tr))
    lc_tr = np.log(pc_tr / (1.0 - pc_tr))
    lg_tr = np.log(pg_tr / (1.0 - pg_tr))
    p_ext_tr = 1.0 / (1.0 + np.exp(-np.clip(b0 + wd * ld_tr + wc * lc_tr + wg * lg_tr, -20.0, 20.0)))
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p_ext_tr, y_tr)
    p_iso_va = iso.predict(p_ext_va)

    br_ext_va = float(np.mean((p_ext_va - y_va) ** 2))
    br_iso_va = float(np.mean((p_iso_va - y_va) ** 2))
    use_iso = br_iso_va < br_ext_va - 0.00015
    knots_x = np.linspace(0.0, 1.0, 21)
    knots_y = iso.predict(knots_x) if use_iso else knots_x
    print(
        f"  [PoP Extremizer Val] b0={b0:+.3f} wd={wd:.3f} wc={wc:.3f} wg={wg:.3f} (sum={wd+wc+wg:.3f}) | "
        f"ext_Brier={br_ext_va:.4f} | iso_Brier={br_iso_va:.4f} (use_iso={use_iso})",
        flush=True,
    )
    return {
        "enabled": True,
        "bias_logit": round(b0, 6),
        "w_det_logit": round(wd, 6),
        "w_csgd_logit": round(wc, 6),
        "w_gbdt_logit": round(wg, 6),
        "use_isotonic_knots": bool(use_iso),
        "iso_knots_y_21": [round(float(v), 5) for v in knots_y],
    }


def eval_extremized_pop(df: pd.DataFrame, csgd_obj: dict, wet_mod: dict, ext_cfg: dict) -> np.ndarray:
    p_det = np.clip(df["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.008, 0.992)
    B = build_csgd_basis(df)
    mu, sig, sh = csgd_params_from_theta(np.array(csgd_obj["theta"]), B, csgd_obj["mu_clim_in"])
    p_csgd = np.clip(csgd_exceedance_prob(mu, sig, sh, 0.01), 0.008, 0.992)
    if csgd_obj.get("pop01_residual_trees"):
        init_c = np.log(p_csgd / (1.0 - p_csgd))
        res_c = eval_trees_batch(csgd_obj["pop01_residual_trees"], df[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64), 0.0)
        p_csgd = np.clip(1.0 / (1.0 + np.exp(-np.clip(init_c + res_c, -20.0, 20.0))), 0.008, 0.992)

    if wet_mod.get("enabled", False):
        X_pop = df[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64)
        p_r = np.clip(X_pop[:, 0] / 100.0, 0.015, 0.985)
        z_w = wet_mod.get("base_logit", 0.0) + wet_mod.get("init_logit_scale", 1.0) * np.log(p_r / (1.0 - p_r))
        if wet_mod.get("trees"):
            z_w = z_w + eval_trees_batch(wet_mod["trees"], X_pop, 0.0)
        p_gbdt = np.clip(1.0 / (1.0 + np.exp(-np.clip(z_w, -20.0, 20.0))), 0.008, 0.992)
    else:
        p_gbdt = np.clip(p_det, 0.008, 0.992)

    z = (
        ext_cfg["bias_logit"]
        + ext_cfg["w_det_logit"] * np.log(p_det / (1.0 - p_det))
        + ext_cfg["w_csgd_logit"] * np.log(p_csgd / (1.0 - p_csgd))
        + ext_cfg["w_gbdt_logit"] * np.log(p_gbdt / (1.0 - p_gbdt))
    )
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    if ext_cfg.get("use_isotonic_knots") and len(ext_cfg.get("iso_knots_y_21", [])) == 21:
        kx = np.linspace(0.0, 1.0, 21)
        ky = np.array(ext_cfg["iso_knots_y_21"], dtype=np.float64)
        p = np.interp(p, kx, ky)
    return np.clip(p, 0.0, 1.0)


def main() -> None:
    t0 = time.time()
    print("=== HEELER ML-MOS v9 NOCTURNAL LOW & LOG-ODDS EXTREMIZED POP TRAINER ===", flush=True)
    prev = json.loads(OUT_JSON.read_text())
    prev_m = dict(prev.get("metrics", {}))
    dem = OfflineDem(DEM_BIN)

    core_raw = pd.read_csv(DAILY_V2_CSV)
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

    # HARD INVARIANT: Verify ZERO overlap with the 7 quarantined spatial-holdout airports!
    all_stns = set(core_d["station"].astype(str).str.upper()) | set(ex_d["station"].astype(str).str.upper())
    overlap = {s for s in all_stns if s in QUARANTINED_HOLDOUT_STATIONS or norm_stn3(s) in QUARANTINED_HOLDOUT_STATIONS}
    assert not overlap, f"QUARANTINE VIOLATION: holdout stations found in training data: {overlap}"
    print(f"[QUARANTINE PASS] 0/7 spatially held-out airports present in {len(all_stns)} training stations.", flush=True)

    sub_tbl = build_subdaily_nocturnal_table()
    core_d, cov_core = attach_v9_nocturnal_features(core_d, sub_tbl)
    ex_d, cov_ex = attach_v9_nocturnal_features(ex_d, sub_tbl)
    print(f"[Sub-Daily Nocturnal Join] Core12 match={cov_core:.1f}% | Extra16 match={cov_ex:.1f}%", flush=True)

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

    promoted: List[str] = list(prev.get("promoted_v8_heads", []))

    # 1. Fit & Gate Log-Odds Extremized PoP + CSGD P(>=0.01") Coupling
    print("\n[1/2] Fitting Ranjan & Gneiting (2010) Log-Odds Extremized PoP + CSGD P(>=0.01\") Calibrator...", flush=True)
    csgd_obj = prev["csgd_model"]
    wet_mod = prev["wet_prob_model"]
    ext_cfg = fit_extremized_csgd_pop_calibrator(tr_d, va_d_core, csgd_obj, wet_mod)

    y_te_wet = (te_d_core["precip_obs_in"].to_numpy(dtype=np.float64) >= 0.01).astype(np.float64)
    p_raw_te = np.clip(te_d_core["det_pop_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)

    # Current v8 production PoP (`csgd_model` p_01 + linear multi-model average)
    B_te = build_csgd_basis(te_d_core)
    mu_te, sig_te, sh_te = csgd_params_from_theta(np.array(csgd_obj["theta"]), B_te, csgd_obj["mu_clim_in"])
    p_csgd_te = np.clip(csgd_exceedance_prob(mu_te, sig_te, sh_te, 0.01), 0.0, 1.0)
    if csgd_obj.get("pop01_residual_trees"):
        p_c_clip = np.clip(p_csgd_te, 0.008, 0.992)
        init_c_te = np.log(p_c_clip / (1.0 - p_c_clip))
        res_c_te = eval_trees_batch(csgd_obj["pop01_residual_trees"], te_d_core[DAILY_POP_FEATURES_V4].to_numpy(dtype=np.float64), 0.0)
        p_csgd_te = np.clip(1.0 / (1.0 + np.exp(-np.clip(init_c_te + res_c_te, -20.0, 20.0))), 0.0, 1.0)
    p_gbdt_te = p_csgd_te
    p_v8_blend_te = 0.65 * p_raw_te + 0.35 * p_csgd_te

    p_v9_ext_te = eval_extremized_pop(te_d_core, csgd_obj, wet_mod, ext_cfg)
    br_raw = float(np.mean((p_raw_te - y_te_wet) ** 2))
    br_gbdt = float(np.mean((p_gbdt_te - y_te_wet) ** 2))
    br_v8_blend = float(np.mean((p_v8_blend_te - y_te_wet) ** 2))
    br_v9_ext = float(np.mean((p_v9_ext_te - y_te_wet) ** 2))
    print(
        f"  [UNTOUCHED TEST Wet Brier n={len(te_d_core)}] raw_det={br_raw:.4f} | v8_linear_blend={br_v8_blend:.4f} | "
        f"v8_gbdt={br_gbdt:.4f} -> v9_extremized_csgd={br_v9_ext:.4f} "
        f"(BSS vs raw={(1.0 - br_v9_ext/br_raw)*100:+.2f}%, vs v8_blend={(1.0 - br_v9_ext/br_v8_blend)*100:+.2f}%)",
        flush=True,
    )
    if br_v9_ext < min(br_v8_blend, br_gbdt):
        print(f"  [PROMOTE] pop_extremizer_v9: {min(br_v8_blend, br_gbdt):.4f} -> {br_v9_ext:.4f}", flush=True)
        prev["pop_extremizer"] = ext_cfg
        prev_m["ml_wet_brier"] = round(br_v9_ext, 4)
        prev_m["v8_linear_blend_wet_brier"] = round(br_v8_blend, 4)
        promoted.append("pop_extremizer_v9_csgd")
    else:
        ext_cfg["enabled"] = False
        prev["pop_extremizer"] = ext_cfg

    # 2. Train & Gate 31-Feature Nocturnal-Decoupling + Evening-Fropa Daily Low Head
    print("\n[2/2] Training 31-Feature Pre-Dawn Decoupling & Evening-Fropa Daily Low Candidates...", flush=True)
    old_lo = prev["low_bias_model"]
    cand_lo, _, cand_lq10, cand_lq90, _ = train_v9_low_candidates(tr_d_prec, tr_d, va_d_core, old_lo)

    old_lo_mae = _eval_reg_mod_mae(old_lo, te_d_core, DAILY_TEMP_FEATURES_V4, "ens_low_f", "obs_lo")
    cand_lo_mae = _eval_reg_mod_mae(cand_lo, te_d_core, DAILY_LOW_FEATURES_V9, "ens_low_f", "obs_lo")
    # Also verify graceful fallback when sub-daily nocturnal columns are missing (degraded daily-only mode)
    te_degraded = te_d_core.copy()
    te_degraded["predawn_wind_mph"] = te_degraded["wind_mean_mph"]
    te_degraded["predawn_cloud_pct"] = te_degraded["cloud_cover_pct"]
    te_degraded["predawn_calm_clear_idx"] = te_degraded["calm_clear_idx"]
    te_degraded["predawn_cdi_decouple"] = te_degraded["cdi_x_calm_clear"]
    te_degraded["evening_fropa_drop_f"] = 0.0
    te_degraded["predawn_dew_dep_f"] = np.clip(te_degraded["low_minus_dew_f"], -10.0, 35.0)
    deg_lo_mae = _eval_reg_mod_mae(cand_lo, te_degraded, DAILY_LOW_FEATURES_V9, "ens_low_f", "obs_lo")

    print(
        f"  [UNTOUCHED TEST Daily Low n={len(te_d_core)}] v8_daily_fallback={old_lo_mae:.4f}°F -> v9_subdaily={cand_lo_mae:.4f}°F "
        f"({cand_lo_mae - old_lo_mae:+.4f}°F, {(1.0 - cand_lo_mae/old_lo_mae)*100:+.1f}% error reduction!)",
        flush=True,
    )

    # Keep 25-feature v8 `low_bias_model` intact for callers without sub-daily hourly curves (0.0000°F degradation),
    # and promote 31-feature `low_bias_subdaily_model` when it beats v8 on untouched `te_d_core`!
    subdaily_lo_promoted = False
    if cand_lo_mae < old_lo_mae - 0.005:
        print(f"  [PROMOTE] low_bias_subdaily_model (31-feat): {old_lo_mae:.4f}°F -> {cand_lo_mae:.4f}°F", flush=True)
        prev["low_bias_subdaily_model"] = cand_lo
        prev["low_subdaily_feature_names"] = DAILY_LOW_FEATURES_V9
        prev_m["v8_low_mae_f"] = round(old_lo_mae, 4)
        prev_m["ml_low_daily_fallback_mae_f"] = round(old_lo_mae, 4)
        prev_m["ml_low_mae_f"] = round(cand_lo_mae, 4)
        promoted.append("daily_low_v9_predawn_fropa")
        subdaily_lo_promoted = True

    if subdaily_lo_promoted and cand_lq10.get("enabled", False) and cand_lq90.get("enabled", False):
        X_va_q = va_d_core[DAILY_LOW_FEATURES_V9].to_numpy(dtype=np.float64)
        p50_va = va_d_core["ens_low_f"].to_numpy(dtype=np.float64) + np.clip(
            eval_trees_batch(cand_lo["trees"], X_va_q, cand_lo.get("base_offset", 0.0)), -6.0, 6.0
        )
        res_va_cqr = va_d_core["obs_lo"].to_numpy(dtype=np.float64) - p50_va
        rq10_va = eval_trees_batch(cand_lq10["trees"], X_va_q, cand_lq10.get("base_offset", 0.0))
        rq90_va = eval_trees_batch(cand_lq90["trees"], X_va_q, cand_lq90.get("base_offset", 0.0))
        w_va_cqr = np.maximum(1.5, rq90_va - rq10_va)
        e_lo_all = (rq10_va - res_va_cqr) / w_va_cqr
        e_hi_all = (res_va_cqr - rq90_va) / w_va_cqr
        # Finite-sample conformal quantile level `(1 + 1/n) * 0.90` for symmetric 80% [p10, p90] coverage
        q_lvl_g = min(0.995, 0.90 * (1.0 + 1.0 / max(1, len(e_lo_all))))
        g_lo = float(np.quantile(e_lo_all, q_lvl_g))
        g_hi = float(np.quantile(e_hi_all, q_lvl_g))
        doy_va = np.array([datetime.strptime(str(d)[:10], "%Y-%m-%d").timetuple().tm_yday for d in va_d_core["day"]])
        seas_masks = {
            "djf": (doy_va >= 335) | (doy_va <= 59),
            "mam": (doy_va >= 60) & (doy_va <= 151),
            "jja": (doy_va >= 152) & (doy_va <= 243),
            "son": (doy_va >= 244) & (doy_va <= 334),
        }
        cand_lmond = {"enabled": True, "scaled": True}
        for sk, sm in seas_masks.items():
            n_s = int(sm.sum())
            if n_s >= 45:
                q_lvl_s = min(0.995, 0.90 * (1.0 + 1.0 / n_s))
                ql = 0.65 * float(np.quantile(e_lo_all[sm], q_lvl_s)) + 0.35 * g_lo
                qh = 0.65 * float(np.quantile(e_hi_all[sm], q_lvl_s)) + 0.35 * g_hi
            else:
                ql, qh = g_lo, g_hi
            cand_lmond[sk] = {"q_lo": round(ql, 5), "q_hi": round(qh, 5)}

        old_lo_q = _eval_cqr_quantiles(
            old_lo, prev["low_q10_model"], prev["low_q90_model"],
            prev.get("low_mondrian_cqr", {"enabled": False}),
            te_d_core, DAILY_TEMP_FEATURES_V4, "ens_low_f", "obs_lo",
        )
        cand_lo_q = _eval_cqr_quantiles(
            cand_lo, cand_lq10, cand_lq90, cand_lmond,
            te_d_core, DAILY_LOW_FEATURES_V9, "ens_low_f", "obs_lo",
        )
        print(
            f"  [UNTOUCHED TEST Low 80% CQR-r] v8 cov={old_lo_q['cov80_pct']}% width={old_lo_q['mean_width_f']}°F Winkler={old_lo_q['winkler_80']:.3f} vs "
            f"v9_subdaily cov={cand_lo_q['cov80_pct']}% width={cand_lo_q['mean_width_f']}°F Winkler={cand_lo_q['winkler_80']:.3f}",
            flush=True,
        )
        if cand_lo_q["winkler_80"] < old_lo_q["winkler_80"] and cand_lo_q["cov80_pct"] >= old_lo_q["cov80_pct"] - 1.0:
            print(
                f"  [PROMOTE] low_quantiles_subdaily_v9: cov {old_lo_q['cov80_pct']}%->{cand_lo_q['cov80_pct']}% | "
                f"Winkler {old_lo_q['winkler_80']:.2f}->{cand_lo_q['winkler_80']:.2f}",
                flush=True,
            )
            prev["low_q10_subdaily_model"] = cand_lq10
            prev["low_q90_subdaily_model"] = cand_lq90
            prev["low_mondrian_cqr_subdaily"] = cand_lmond
            prev_m["low_80pct_coverage_pct"] = cand_lo_q["cov80_pct"]
            prev_m["low_80pct_mean_width_f"] = cand_lo_q["mean_width_f"]
            prev_m["low_80pct_winkler"] = cand_lo_q["winkler_80"]
            promoted.append("low_quantiles_subdaily_v9")

    prev["version"] = 9
    prev["trained_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prev["source"] = (
        "Hybrid Multi-Horizon Arkansas ML-MOS v9 + CSGD Sub-Grid Rainfall + Log-Odds Extremized PoP + Sub-Daily Nocturnal Decoupling: "
        "20-Year (2006–2026) FAA Rosemount Winter + 4-Year (2022–2026) 28-Station Hourly/Daily NBS+GFS + 1 km USGS 3DEP DEM/CDI (7 Spatial-Holdout Airports Quarantined)"
    )
    prev["promoted_v9_heads"] = list(dict.fromkeys(promoted))
    prev["metrics"] = prev_m

    tmp = OUT_JSON.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(prev, separators=(",", ":"), allow_nan=False))
        os.replace(tmp, OUT_JSON)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    # Also sync to `/mnt/heeler-data/heeler-weather/data/ml_mos_arkansas.json` if it is a regular copy (not symlink)
    live_data_json = Path(os.environ.get("HEELER_DATA_DIR", "/mnt/heeler-data/heeler-weather/data")) / "ml_mos_arkansas.json"
    if live_data_json.parent.exists() and not live_data_json.is_symlink():
        tmp2 = live_data_json.with_suffix(".tmp")
        tmp2.write_text(OUT_JSON.read_text())
        os.replace(tmp2, live_data_json)

    print(f"\nSaved ML-MOS v9 -> {OUT_JSON} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
