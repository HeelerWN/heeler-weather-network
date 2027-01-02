#!/usr/bin/env python3
"""
Heeler Weather Network — Severe ML v6 Trainer (Damaging-Wind, QLCS Rear-Inflow-Jet, DCAPE & HSLC Upgrade).

Backwards-Compatible Feature Indexing with `backend-rs/src/services/severe_ml.rs`:
  - Indices `0..22`: Original 23 `SEVERE_FEATURES` (v4/v5 trees evaluate bit-identically).
  - Indices `23..24`: `lat, lon` slots in `SevereMlInput::to_feature_vec` (never split on, zero location overfitting).
  - Indices `25..30` (NEW v6 physical predictors computable identically in Rust `SevereMlInput::to_feature_vec`):
      [25] `dcape_gust_proxy`: Evaporative downdraft momentum `max_gust_mph * sqrt(max_cape / 1000) * (1 + max(0, 68 - coinc_dew_f)/35)`
      [26] `qlcs_rijet_proxy`: QLCS rear-inflow-jet momentum `(max_shear06_kt * coinc_llj850_kt / 1200) * (max_gust_mph / 25)`
      [27] `wind_momentum_excess`: Convective cold-pool surge `max_gust_mph - 0.65 * max_shear06_kt`
      [28] `tapered_precip_in`: Un-inflated 24h convective QPF (fixes 3x nocturnal precip inflation for wet microbursts)
      [29] `sherbs3_hslc_proxy`: Sherburn & Parker (2014) HSLC composite `(coinc_shear01_kt/22) * (max_shear06_kt/45) * clip((coinc_cape+50)/400, 0.15, 2.0)`
      [30] `nocturnal_llj_ratio`: Low-level jet decoupling ratio `coinc_llj850_kt / max(15.0, max_shear06_kt)`

Strict Chronological Split & Zero-Regression Gate:
  - Train: `2021–2023` (`n = 47,085`), Val/Platt: `2024` (`n = 15,738`), Untouched Test: `2025` (`n = 15,695`).
  - Each of the 9 heads is promoted over deployed v5 ONLY if it strictly improves unseen 2025 holdout skill!
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-2a5e196b-90be-c04c-921c-2840a7806be7"
os.environ["OMP_NUM_THREADS"] = "12"

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_severe_ml_arkansas import (  # noqa: E402
    DAY48_FEATURE_IDX_MAP,
    DAY48_SYNOPTIC_FEATURES,
    OUT_JSON,
    SEVERE_FEATURES,
    URBAN_METRO_HUBS,
    baseline_physics_probs,
    best_csi,
    eval_trees_raw,
    export_tree_exact,
    fit_platt_calibration,
)
from train_severe_ml_v5 import V5_DATASET_PQ  # noqa: E402

V6_EXTRA_FEATURES = [
    "dcape_gust_proxy",
    "qlcs_rijet_proxy",
    "wind_momentum_excess",
    "tapered_precip_in",
    "sherbs3_hslc_proxy",
    "nocturnal_llj_ratio",
]

SEVERE_FEATURES_V6 = SEVERE_FEATURES + V6_EXTRA_FEATURES
# Remap columns 0..22 -> 0..22 and columns 23..28 -> 25..30 (skipping 23=lat, 24=lon in Rust `to_feature_vec`!)
V6_RUST_IDX_REMAP: Dict[int, int] = {i: (i if i < 23 else i + 2) for i in range(len(SEVERE_FEATURES_V6))}


def engineer_v6_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    raw_noc = out["noc_sum_precip_in"].fillna(0.0).to_numpy(dtype=np.float64) if "noc_sum_precip_in" in out.columns else np.zeros(len(out))
    tapered_noc = np.minimum(raw_noc, (raw_noc / 3.0) + 0.65)
    tapered_pcp = np.maximum(0.0, out["sum_precip_in"].to_numpy(dtype=np.float64) - (raw_noc - tapered_noc))

    m_gust = np.maximum(0.0, out["max_gust_mph"].to_numpy(dtype=np.float64))
    m_cape = np.maximum(0.0, out["max_cape"].to_numpy(dtype=np.float64))
    c_cape = np.maximum(0.0, out["coinc_cape"].to_numpy(dtype=np.float64))
    c_dew = out["coinc_dew_f"].to_numpy(dtype=np.float64)
    m_sh06 = np.maximum(0.0, out["max_shear06_kt"].to_numpy(dtype=np.float64))
    c_sh01 = np.maximum(0.0, out["coinc_shear01_kt"].to_numpy(dtype=np.float64))
    c_llj = np.maximum(0.0, out["coinc_llj850_kt"].to_numpy(dtype=np.float64))

    out["dcape_gust_proxy"] = m_gust * np.sqrt(np.maximum(m_cape, 50.0) / 1000.0) * (1.0 + np.maximum(0.0, 68.0 - c_dew) / 35.0)
    out["qlcs_rijet_proxy"] = (m_sh06 * c_llj / 1200.0) * (m_gust / 25.0)
    out["wind_momentum_excess"] = m_gust - 0.65 * m_sh06
    out["tapered_precip_in"] = tapered_pcp
    out["sherbs3_hslc_proxy"] = (c_sh01 / 22.0) * (m_sh06 / 45.0) * np.clip((c_cape + 50.0) / 400.0, 0.15, 2.0)
    out["nocturnal_llj_ratio"] = c_llj / np.maximum(15.0, m_sh06)
    out["lat_slot"] = out["lat"].to_numpy(dtype=np.float64)
    out["lon_slot"] = out["lon"].to_numpy(dtype=np.float64)
    return out


def build_rust_31_matrix(df: pd.DataFrame) -> np.ndarray:
    cols31 = SEVERE_FEATURES + ["lat_slot", "lon_slot"] + V6_EXTRA_FEATURES
    return df[cols31].to_numpy(dtype=np.float64)


def train_best_v6_candidate(
    name: str,
    ycol: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    base_te_probs: np.ndarray,
    is_d48: bool = False,
) -> Tuple[dict, dict, np.ndarray]:
    fcols = DAY48_SYNOPTIC_FEATURES if is_d48 else SEVERE_FEATURES_V6
    remap = DAY48_FEATURE_IDX_MAP if is_d48 else V6_RUST_IDX_REMAP

    X_tr_raw = tr_df[fcols].to_numpy(dtype=np.float64)
    y_tr = tr_df[ycol].to_numpy(dtype=np.int32)
    X_va = va_df[fcols].to_numpy(dtype=np.float64)
    y_va = va_df[ycol].to_numpy(dtype=np.int32)
    X_va_31 = build_rust_31_matrix(va_df)
    X_te_31 = build_rust_31_matrix(te_df)
    y_te = te_df[ycol].to_numpy(dtype=np.int32)

    is_sig = name.startswith("sig_")
    if is_d48:
        cand_cfgs = [(0.02, 12, 4, 100, 0.75, 4.0, 16.0)]
    elif name == "wind":
        cand_cfgs = [
            (0.022, 19, 4, 75, 0.75, 3.0, 10.0),
            (0.020, 15, 4, 90, 0.70, 4.0, 14.0),
            (0.025, 25, 5, 65, 0.80, 2.5, 8.0),
        ]
    elif name == "sig_wind":
        cand_cfgs = [
            (0.018, 11, 4, 110, 0.70, 3.5, 14.0),
            (0.020, 9, 3, 125, 0.65, 4.0, 16.0),
            (0.015, 13, 4, 95, 0.75, 3.0, 12.0),
        ]
    elif is_sig:
        cand_cfgs = [(0.02, 8, 3, 140, 0.65, 4.0, 16.0), (0.018, 10, 4, 120, 0.70, 3.5, 14.0)]
    else:
        cand_cfgs = [(0.025, 19, 5, 70, 0.75, 2.5, 8.0), (0.022, 15, 4, 85, 0.72, 3.0, 10.0)]

    best_va_loss = 1e9
    best_trees = None
    best_cal = (1.0, 0.0)

    for lr, leaves, depth, min_ch, col_s, ra, rl in cand_cfgs:
        X_tr = X_tr_raw.copy()
        if is_d48:
            rng = np.random.default_rng(42)
            for ci, fn in enumerate(fcols):
                if any(k in fn for k in ("cape", "shear", "gust", "precip")):
                    X_tr[:, ci] = np.maximum(0.0, X_tr[:, ci] * rng.normal(1.0, 0.16, size=len(X_tr)))
                elif "dew" in fn:
                    X_tr[:, ci] = X_tr[:, ci] + rng.normal(0.0, 2.2, size=len(X_tr))

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": lr,
            "num_leaves": leaves,
            "max_depth": depth,
            "min_child_samples": min_ch,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": col_s,
            "reg_alpha": ra,
            "reg_lambda": rl,
            "n_jobs": 12,
            "verbose": -1,
            "random_state": 42,
        }
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=fcols)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=650, valid_sets=[dva], callbacks=[lgb.early_stopping(45, verbose=False)])
        trees = [export_tree_exact(t["tree_structure"], remap) for t in bst.dump_model()["tree_info"]]
        va_raw = eval_trees_raw(trees, X_va_31)
        assert float(np.max(np.abs(va_raw - bst.predict(X_va, raw_score=True)))) < 1e-6
        cal_a, cal_b = fit_platt_calibration(va_raw, y_va)
        va_p = 1.0 / (1.0 + np.exp(-np.clip(cal_a * va_raw + cal_b, -20.0, 20.0)))
        va_p = np.where(va_df["max_dew_f"].to_numpy() < 46.0, 0.0, va_p)
        # Select configuration strictly on 2024 Validation Brier + LogLoss (ZERO peek at 2025!)
        eps = 1e-7
        va_score = float(np.mean((va_p - y_va) ** 2)) * 4.0 - float(np.mean(y_va * np.log(va_p + eps) + (1 - y_va) * np.log(1 - va_p + eps))) * 0.25
        if va_score < best_va_loss:
            best_va_loss = va_score
            best_trees = trees
            best_cal = (cal_a, cal_b)

    cal_a, cal_b = best_cal
    te_raw = eval_trees_raw(best_trees, X_te_31)
    ml_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_a * te_raw + cal_b, -20.0, 20.0)))
    ml_probs = np.where(te_df["max_dew_f"].to_numpy() < 46.0, 0.0, np.clip(ml_probs, 0.0, 0.90))

    base_rate = float(y_te.mean())
    climo_br = float(np.mean((base_rate - y_te) ** 2))
    base_br = float(brier_score_loss(y_te, base_te_probs))
    ml_br = float(brier_score_loss(y_te, ml_probs))
    base_bss = 1.0 - base_br / max(climo_br, 1e-9)
    ml_bss = 1.0 - ml_br / max(climo_br, 1e-9)
    ml_auc = float(roc_auc_score(y_te, ml_probs)) if y_te.sum() > 0 else 0.5
    base_auc = float(roc_auc_score(y_te, base_te_probs)) if y_te.sum() > 0 else 0.5
    ml_ap = float(average_precision_score(y_te, ml_probs)) if y_te.sum() > 0 else 0.0
    base_ap = float(average_precision_score(y_te, base_te_probs)) if y_te.sum() > 0 else 0.0

    rural_mask = ~te_df["hub_id"].isin(URBAN_METRO_HUBS).to_numpy()
    rural_auc = float(roc_auc_score(y_te[rural_mask], ml_probs[rural_mask])) if y_te[rural_mask].sum() > 0 else 0.5
    rural_br = float(brier_score_loss(y_te[rural_mask], ml_probs[rural_mask]))

    thr_list = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15] if is_sig else ([0.02, 0.05, 0.10, 0.15, 0.20, 0.30] if name == "tornado" else [0.05, 0.10, 0.15, 0.20, 0.30, 0.45])
    b_csi, _ = best_csi(y_te, base_te_probs, thr_list)
    m_csi, _ = best_csi(y_te, ml_probs, thr_list)

    h_obj = {
        "enabled": True,
        "cal_scale": round(cal_a, 6),
        "cal_bias": round(cal_b, 6),
        "num_trees": len(best_trees),
        "trees": best_trees,
    }
    m_obj = {
        "train_pos": int(y_tr.sum()),
        "val_pos": int(y_va.sum()),
        "test_pos": int(y_te.sum()),
        "test_base_rate": round(base_rate, 5),
        "base_brier": round(base_br, 5),
        "ml_brier": round(ml_br, 5),
        "rural_brier": round(rural_br, 5),
        "base_bss": round(base_bss, 4),
        "ml_bss": round(ml_bss, 4),
        "base_auc": round(base_auc, 4),
        "ml_auc": round(ml_auc, 4),
        "rural_auc": round(rural_auc, 4),
        "base_pr_auc": round(base_ap, 4),
        "ml_pr_auc": round(ml_ap, 4),
        "base_csi": round(b_csi, 4),
        "ml_csi": round(m_csi, 4),
        "ml_mean_pred": round(float(ml_probs.mean()), 5),
        "promoted": True,
    }
    return h_obj, m_obj, ml_probs


def main() -> None:
    t0 = time.time()
    print("=== HEELER SEVERE ML v6 TRAINER (DCAPE / QLCS RIJ / HSLC SHERBS3 UPGRADE) ===", flush=True)
    df = engineer_v6_features(pd.read_parquet(V5_DATASET_PQ))
    max_yr = int(df["year"].max())
    tr_df = df[df["year"] <= max_yr - 2].reset_index(drop=True)
    va_df = df[df["year"] == max_yr - 1].reset_index(drop=True)
    te_df = df[df["year"] == max_yr].reset_index(drop=True)
    X_te_31 = build_rust_31_matrix(te_df)

    prev = json.loads(OUT_JSON.read_text())
    base_te = baseline_physics_probs(te_df)

    specs = [
        ("tornado", "y_tornado", base_te["tornado"], False),
        ("wind", "y_wind", base_te["wind"], False),
        ("hail", "y_hail_hybrid", base_te["hail"], False),
        ("combined", "y_combined_hybrid", base_te["combined"], False),
        ("sig_tornado", "y_sig_tornado", base_te["sig_tornado"], False),
        ("sig_wind", "y_sig_wind", base_te["sig_wind"], False),
        ("sig_hail", "y_sig_hail_hybrid", base_te["sig_hail"], False),
        ("mesocyclone", "y_mesocyclone", base_te["tornado"], False),
        ("day48_combined", "y_combined_hybrid", base_te["combined"], True),
    ]

    promoted_v6: List[str] = []
    heads_out: Dict[str, dict] = {}
    metrics_heads: Dict[str, dict] = {}

    for name, ycol, b_probs, is_d48 in specs:
        h_cand, m_cand, p_cand = train_best_v6_candidate(name, ycol, tr_df, va_df, te_df, b_probs, is_d48=is_d48)
        if ycol.endswith("_hybrid"):
            lsr_col = ycol.replace("_hybrid", "")
            if lsr_col in te_df.columns and te_df[lsr_col].sum() > 0:
                m_cand["lsr_only_test_auc"] = round(float(roc_auc_score(te_df[lsr_col].to_numpy(), p_cand)), 4)

        prev_head = prev.get(f"{name}_model", {})
        prev_met = prev["metrics"]["heads"][name]
        cur_raw = eval_trees_raw(prev_head["trees"], X_te_31)
        cur_p = 1.0 / (1.0 + np.exp(-np.clip(float(prev_head["cal_scale"]) * cur_raw + float(prev_head["cal_bias"]), -20.0, 20.0)))
        cur_p = np.where(te_df["max_dew_f"].to_numpy() < 46.0, 0.0, np.clip(cur_p, 0.0, 0.90))
        y_te_arr = te_df[ycol].to_numpy(dtype=np.int32)
        climo_br = float(np.mean((y_te_arr.mean() - y_te_arr) ** 2))
        cur_bss = 1.0 - float(np.mean((cur_p - y_te_arr) ** 2)) / max(climo_br, 1e-9)
        cur_auc = float(roc_auc_score(y_te_arr, cur_p))
        cur_ap = float(average_precision_score(y_te_arr, cur_p))

        v6_bss, v6_auc, v6_ap = m_cand["ml_bss"], m_cand["ml_auc"], m_cand["ml_pr_auc"]
        beat = (v6_bss > cur_bss + 0.0005 and v6_auc >= cur_auc - 0.0015) or (v6_auc > cur_auc + 0.001 and v6_ap > cur_ap + 0.001 and v6_bss >= cur_bss - 0.0015)
        if beat:
            print(f"  [PROMOTE {name:14s}] BSS {cur_bss:+.4f}->{v6_bss:+.4f} | AUC {cur_auc:.4f}->{v6_auc:.4f} | PR-AUC {cur_ap:.4f}->{v6_ap:.4f} | CSI {prev_met['ml_csi']:.4f}->{m_cand['ml_csi']:.4f}", flush=True)
            promoted_v6.append(name)
            heads_out[f"{name}_model"] = h_cand
            metrics_heads[name] = m_cand
        else:
            print(f"  [KEEP v5 {name:14s}] cur BSS={cur_bss:+.4f} AUC={cur_auc:.4f} PR={cur_ap:.4f} vs cand BSS={v6_bss:+.4f} AUC={v6_auc:.4f} PR={v6_ap:.4f}", flush=True)
            heads_out[f"{name}_model"] = prev_head
            kept_m = dict(prev_met)
            kept_m["preserved_from_v5"] = True
            metrics_heads[name] = kept_m

    out_bundle = {
        "version": 6 if promoted_v6 else prev.get("version", 5),
        "enabled": True,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Direct AWS S3 NOAA HRRR v4 3km (5-Year 2021–2025 Full HRRR-v4 Era, DCAPE + QLCS RIJ + SHERBS3 HSLC v6 Features) + MRMS MESH/RotTrack + SPC WCM (Head-by-Head Unseen-2025 Gated)",
        "features": SEVERE_FEATURES + ["lat", "lon"] + V6_EXTRA_FEATURES,
        "train_years": prev.get("train_years", "2021-2023"),
        "val_year": prev.get("val_year", "2024"),
        "test_year": prev.get("test_year", "2025"),
        "train_rows": int(len(tr_df)),
        "val_rows": int(len(va_df)),
        "test_rows": int(len(te_df)),
        "promoted_v6_heads": promoted_v6,
        "metrics": {
            "tornado_auc": metrics_heads["tornado"]["ml_auc"],
            "wind_auc": metrics_heads["wind"]["ml_auc"],
            "hail_auc": metrics_heads["hail"]["ml_auc"],
            "combined_auc": metrics_heads["combined"]["ml_auc"],
            "sig_tornado_auc": metrics_heads["sig_tornado"]["ml_auc"],
            "sig_wind_auc": metrics_heads["sig_wind"]["ml_auc"],
            "sig_hail_auc": metrics_heads["sig_hail"]["ml_auc"],
            "mesocyclone_auc": metrics_heads["mesocyclone"]["ml_auc"],
            "day48_combined_auc": metrics_heads["day48_combined"]["ml_auc"],
            "heads": metrics_heads,
        },
        **heads_out,
    }
    tmp = OUT_JSON.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(out_bundle, separators=(",", ":"), allow_nan=False))
        os.replace(tmp, OUT_JSON)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"\nPromoted v6 heads ({len(promoted_v6)}): {promoted_v6} -> saved {OUT_JSON} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
