#!/usr/bin/env python3
"""
Heeler Weather Network — Severe ML v5 Trainer (Full 5-Year HRRR v4 Era: 2021–2025).

Why 5 years (2021–2025) — and NOT 20 years — makes 100% meteorological sense here:
- NOAA HRRR v4 (3 km convection-allowing model with current MYNN-EDMF PBL + Thompson microphysics)
  launched operationally in December 2020. Older HRRR v1–v3 (2014–2020) had materially different
  CAPE/CIN/PBL/0–1 km shear biases that would poison operational HRRR v4 calibration.
- Adding 2021 expands HRRR v4 + MRMS training from 2 seasons (2022–2023) to 3 full seasons (2021–2023,
  +50% more training days, including the historic Dec 10, 2021 Monette/Trumann EF4 outbreak!)
  while keeping the EXACT SAME 2024 Validation/Platt-Calibration year and EXACT SAME untouched 2025
  Unseen Test year for strict apples-to-apples gating against deployed Severe ML v4!
- Reuses 100% of cached 2022–2025 HRRR, Nocturnal HRRR, MRMS, and SPC WCM archives (fetches ONLY 2021!).
- Head-by-head Zero-Regression Promotion Gate: each of the 9 heads is ONLY promoted over deployed v4
  if it strictly improves unseen 2025 holdout skill!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from ar_hubs import AR_HUBS, build_or_load_hub_lut, make_session  # noqa: E402
from train_severe_ml_arkansas import (  # noqa: E402
    AR_IN_STATE_INDICES,
    CACHE_DIR,
    DAY48_FEATURE_IDX_MAP,
    DAY48_SYNOPTIC_FEATURES,
    MIRROR_DATA_DIR,
    OUT_JSON,
    RADAR_LUT_DIR,
    SEVERE_FEATURES,
    attach_sig_targets,
    baseline_physics_probs,
    download_spc_wcm_reports,
    eval_trees_raw,
    fetch_hrrr_month,
    train_and_gate_head,
)
from train_severe_ml_v4 import (  # noqa: E402
    AR_CITY_META,
    V4_DATASET_PQ,
    _fetch_mrms_one_day,
    build_v4_dataset,
    fetch_nocturnal_hrrr_month,
)

MRMS_2021_PQ = CACHE_DIR / "mrms_ar43_2021.parquet"
V5_DATASET_PQ = CACHE_DIR / "ar_severe_hrrr_v5_2021_2025.parquet"
V4_BACKUP_JSON = ROOT / "training" / "data" / "severe_ml_v4_backup.json"


def build_or_load_mrms_2021() -> pd.DataFrame:
    if MRMS_2021_PQ.exists():
        mdf = pd.read_parquet(MRMS_2021_PQ)
        print(f"Loaded cached 2021 MRMS radar targets: {len(mdf):,} station-days", flush=True)
        return mdf

    t0 = time.time()
    days_2021: List[str] = []
    cur = date(2021, 1, 1)
    end = date(2021, 12, 31)
    while cur <= end:
        days_2021.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    print(f"Fetching 2021 AWS S3 MRMS 24h MESH + RotationTrack ({len(days_2021)} convective days)...", flush=True)
    rows: List[dict] = []
    ok_days = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for i, res in enumerate(ex.map(_fetch_mrms_one_day, days_2021, chunksize=4)):
            if res is not None:
                d_str, mesh_a, rot_a = res
                ok_days += 1
                for ci, (hid, _hname, _la, _lo, _in_ar) in enumerate(AR_CITY_META):
                    rows.append({
                        "date": d_str,
                        "hub_id": hid,
                        "mrms_mesh_mm": round(float(mesh_a[ci]), 2),
                        "mrms_rot02_e3": round(float(rot_a[ci]), 2),
                    })
            if (i + 1) % 100 == 0 or (i + 1) == len(days_2021):
                print(f"  [MRMS 2021] {i + 1}/{len(days_2021)} days ({ok_days} ok, {time.time() - t0:.1f}s)", flush=True)

    mdf = pd.DataFrame(rows)
    tmp = MRMS_2021_PQ.with_suffix(".tmp.parquet")
    mdf.to_parquet(tmp, index=False)
    os.replace(tmp, MRMS_2021_PQ)
    print(
        f"Cached 2021 MRMS targets -> {MRMS_2021_PQ} ({len(mdf):,} rows in {time.time() - t0:.1f}s | "
        f"MESH>=32mm: {int((mdf['mrms_mesh_mm'] >= 32.0).sum()):,}, MESH>=50.8mm: {int((mdf['mrms_mesh_mm'] >= 50.8).sum()):,})",
        flush=True,
    )
    return mdf


def build_2021_hrrr_v5_part(sess: requests.Session) -> pd.DataFrame:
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

    print("Fetching 2021 Daytime/Evening 12Z HRRR (f06/f10/f15) across 12 months...", flush=True)
    day_parts: List[pd.DataFrame] = []
    for mo in range(1, 13):
        mdf = fetch_hrrr_month(sess, hub_idxs, spc_by_day, 2021, mo)
        if not mdf.empty:
            day_parts.append(mdf)
    df21 = pd.concat(day_parts, ignore_index=True)
    df21 = attach_sig_targets(df21, sess)

    print("Fetching 2021 Nocturnal 00Z HRRR (f06=06Z, f09=09Z) across 12 months...", flush=True)
    noc_parts: List[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as m_ex:
        futs = [m_ex.submit(fetch_nocturnal_hrrr_month, sess, hub_idxs, 2021, mo) for mo in range(1, 13)]
        for fut in futs:
            nm = fut.result()
            if not nm.empty:
                noc_parts.append(nm)
    noc21 = pd.concat(noc_parts, ignore_index=True)

    mrms21 = build_or_load_mrms_2021()

    df = df21.merge(noc21, on=["date", "hub_id"], how="left")
    df = df.merge(mrms21, on=["date", "hub_id"], how="left")
    df["mrms_mesh_mm"] = df["mrms_mesh_mm"].fillna(0.0)
    df["mrms_rot02_e3"] = df["mrms_rot02_e3"].fillna(0.0)

    has_noc = df["noc_physics_score"].notna()
    noc_wins = has_noc & (df["noc_physics_score"] > df["physics_score"])
    print(f"  [2021] Nocturnal 06Z/09Z overtook daytime on {int(noc_wins.sum()):,}/{len(df):,} station-days.", flush=True)

    df["max_cape"] = np.where(has_noc, np.maximum(df["max_cape"], df["noc_max_cape"].fillna(0.0)), df["max_cape"])
    df["max_shear06_kt"] = np.where(has_noc, np.maximum(df["max_shear06_kt"], df["noc_max_shear06_kt"].fillna(0.0)), df["max_shear06_kt"])
    df["max_dew_f"] = np.where(has_noc, np.maximum(df["max_dew_f"], df["noc_max_dew_f"].fillna(-99.0)), df["max_dew_f"])
    df["max_gust_mph"] = np.where(has_noc, np.maximum(df["max_gust_mph"], df["noc_max_gust_mph"].fillna(0.0)), df["max_gust_mph"])
    df["min_frz_ft"] = np.where(has_noc, np.minimum(df["min_frz_ft"], df["noc_min_frz_ft"].fillna(20000.0)), df["min_frz_ft"])
    df["sum_precip_in"] = np.where(has_noc, df["sum_precip_in"] + df["noc_sum_precip_in"].fillna(0.0), df["sum_precip_in"])

    for col_base, col_noc in [
        ("physics_score", "noc_physics_score"),
        ("coinc_cape", "noc_coinc_cape"),
        ("coinc_cin", "noc_coinc_cin"),
        ("coinc_shear06_kt", "noc_coinc_shear06_kt"),
        ("coinc_llj850_kt", "noc_coinc_llj850_kt"),
        ("coinc_shear01_kt", "noc_coinc_shear01_kt"),
        ("coinc_veer_srh_proxy", "noc_coinc_veer_srh_proxy"),
        ("coinc_dew_f", "noc_coinc_dew_f"),
        ("coinc_gust_mph", "noc_coinc_gust_mph"),
        ("coinc_precip_in", "noc_coinc_precip_in"),
    ]:
        df[col_base] = np.where(noc_wins, df[col_noc].fillna(df[col_base]), df[col_base])

    noc_hr_ang = 2.0 * np.pi * (df["noc_peak_ct_hr"].fillna(18.0) / 24.0)
    df["peak_hr_sin"] = np.where(noc_wins, np.sin(noc_hr_ang), df["peak_hr_sin"])
    df["peak_hr_cos"] = np.where(noc_wins, np.cos(noc_hr_ang), df["peak_hr_cos"])

    cin_f = np.where(df["coinc_cin"] <= -200.0, 0.0, np.where(df["coinc_cin"] >= -50.0, 1.0, (200.0 + df["coinc_cin"]) / 150.0))
    df["stp_proxy"] = np.maximum(
        0.0,
        (df["coinc_cape"] / 1500.0)
        * (np.minimum(df["coinc_shear06_kt"], 60.0) / 38.0)
        * (np.minimum(df["coinc_shear01_kt"], 45.0) / 20.0)
        * cin_f,
    )
    df["hslc_proxy"] = (
        (np.minimum(df["coinc_shear01_kt"], 50.0) * np.minimum(df["coinc_llj850_kt"], 65.0) / 600.0)
        * (np.maximum(df["coinc_dew_f"] - 50.0, 0.0) / 15.0)
        * np.where(df["coinc_cape"] >= 100.0, 1.0, 0.3)
    )
    df["hail_proxy"] = np.maximum(
        0.0,
        (df["coinc_cape"] / 1000.0)
        * (np.minimum(df["coinc_shear06_kt"], 60.0) / 35.0)
        * (np.maximum(15500.0 - df["min_frz_ft"], 0.0) / 5000.0),
    )

    df["y_hail_hybrid"] = ((df["y_hail"] == 1) | (df["mrms_mesh_mm"] >= 32.0)).astype(np.int32)
    df["y_sig_hail_hybrid"] = ((df["y_sig_hail"] == 1) | (df["mrms_mesh_mm"] >= 50.8)).astype(np.int32)
    df["y_mesocyclone"] = (
        (df["y_tornado"] == 1) | ((df["mrms_rot02_e3"] >= 16.0) & (df["mrms_mesh_mm"] >= 15.0))
    ).astype(np.int32)
    df["y_combined_hybrid"] = ((df["y_combined"] == 1) | (df["mrms_mesh_mm"] >= 32.0)).astype(np.int32)
    return df


def build_or_load_v5_dataset(sess: requests.Session) -> pd.DataFrame:
    if V5_DATASET_PQ.exists():
        df = pd.read_parquet(V5_DATASET_PQ)
        print(f"Loaded cached 5-year HRRR v4 (2021–2025) dataset: {len(df):,} station-days", flush=True)
        return df

    v4_df = build_v4_dataset(sess)
    df21 = build_2021_hrrr_v5_part(sess)

    # Align columns identically and concat chronologically
    common_cols = [c for c in v4_df.columns if c in df21.columns]
    df = pd.concat([df21[common_cols], v4_df[common_cols]], ignore_index=True)
    df = df.sort_values(["date", "hub_id"]).reset_index(drop=True)
    tmp = V5_DATASET_PQ.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, V5_DATASET_PQ)
    print(f"Built & cached 5-year HRRR v4 v5 dataset -> {V5_DATASET_PQ} ({len(df):,} rows)", flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Heeler Severe ML Trainer (Full HRRR v4 Era)")
    ap.add_argument("--out", type=str, default="", help="Optional separate candidate JSON output path (never touches deployed OUT_JSON).")
    ap.add_argument("--taper-noc-pcp", action="store_true", help="Taper extreme >0.55\" nocturnal 3x precip spikes cleanly.")
    args = ap.parse_args()
    target_out = Path(args.out).resolve() if args.out else OUT_JSON
    candidate_only = bool(args.out)

    t0 = time.time()
    print("=" * 92, flush=True)
    print("  Heeler Weather — Severe ML Trainer (Dynamic Rolling HRRR v4 Era + Untouched Test Gate)", flush=True)
    print("=" * 92, flush=True)

    sess = make_session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=96))
    df = build_or_load_v5_dataset(sess).copy()
    if args.taper_noc_pcp and "noc_sum_precip_in" in df.columns:
        raw_noc = df["noc_sum_precip_in"].fillna(0.0).to_numpy(dtype=np.float64)
        # Recover un-inflated 1x 2-step sum `raw_noc / 3.0` and apply physical convective downburst cap `+ 0.65"`
        tapered_noc = np.minimum(raw_noc, (raw_noc / 3.0) + 0.65)
        df["sum_precip_in"] = np.maximum(0.0, df["sum_precip_in"].to_numpy(dtype=np.float64) - (raw_noc - tapered_noc))

    max_yr = int(df["year"].max())
    te_yr = max_yr
    va_yr = max_yr - 1
    tr_df = df[df["year"] <= max_yr - 2].reset_index(drop=True)
    va_df = df[df["year"] == va_yr].reset_index(drop=True)
    te_df = df[df["year"] == te_yr].reset_index(drop=True)
    print(
        f"Chronological split: Train(2021-{max_yr - 2})={len(tr_df):,} | Val({va_yr})={len(va_df):,} | UNSEEN_TEST({te_yr})={len(te_df):,}",
        flush=True,
    )

    prev_v4 = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}

    base_te = baseline_physics_probs(te_df)
    print("\n--- STRICT UNSEEN 2025 HOLDOUT BENCHMARK (Severe ML v5 vs Deployed v4) ---", flush=True)

    heads: Dict[str, dict] = {}
    metrics_by_head: Dict[str, dict] = {}
    promoted_heads: List[str] = []
    kept_v4_heads: List[str] = []

    specs = [
        ("tornado", "y_tornado", base_te["tornado"], None, None, False),
        ("wind", "y_wind", base_te["wind"], None, None, False),
        ("hail", "y_hail_hybrid", base_te["hail"], None, None, False),
        ("combined", "y_combined_hybrid", base_te["combined"], None, None, False),
        ("sig_tornado", "y_sig_tornado", base_te["sig_tornado"], None, None, False),
        ("sig_wind", "y_sig_wind", base_te["sig_wind"], None, None, False),
        ("sig_hail", "y_sig_hail_hybrid", base_te["sig_hail"], None, None, False),
        ("mesocyclone", "y_mesocyclone", base_te["tornado"], None, None, False),
        ("day48_combined", "y_combined_hybrid", base_te["combined"], DAY48_SYNOPTIC_FEATURES, DAY48_FEATURE_IDX_MAP, True),
    ]

    for name, ycol, b_probs, fcols, remap, d48_noise in specs:
        h_obj, m_obj = train_and_gate_head(
            name, ycol, tr_df, va_df, te_df, b_probs,
            feature_cols=fcols, idx_remap=remap, day48_noise=d48_noise,
        )
        if ycol.endswith("_hybrid"):
            lsr_col = ycol.replace("_hybrid", "")
            if lsr_col in te_df.columns and te_df[lsr_col].sum() > 0:
                te_raw = eval_trees_raw(h_obj["trees"], te_df[SEVERE_FEATURES].to_numpy(dtype=np.float64))
                te_p = 1.0 / (1.0 + np.exp(-np.clip(h_obj["cal_scale"] * te_raw + h_obj["cal_bias"], -20.0, 20.0)))
                te_p = np.where(te_df["max_dew_f"].to_numpy() < 46.0, 0.0, te_p)
                m_obj["lsr_only_test_auc"] = round(float(roc_auc_score(te_df[lsr_col].to_numpy(), te_p)), 4)

        prev_head = prev_v4.get(f"{name}_model") if isinstance(prev_v4, dict) else None
        prev_met = (prev_v4.get("metrics") or {}).get("heads", {}).get(name) if isinstance(prev_v4, dict) else None

        beat_v4 = True
        if isinstance(prev_head, dict) and prev_head.get("enabled"):
            # Evaluate BOTH current deployed trees and candidate trees directly on identical `te_df` rows!
            f_use = fcols if fcols is not None else SEVERE_FEATURES
            X_te_cur = te_df[SEVERE_FEATURES].to_numpy(dtype=np.float64)
            cur_raw = eval_trees_raw(prev_head["trees"], X_te_cur)
            cur_p = 1.0 / (1.0 + np.exp(-np.clip(float(prev_head.get("cal_scale", 1.0)) * cur_raw + float(prev_head.get("cal_bias", 0.0)), -20.0, 20.0)))
            cur_p = np.where(te_df["max_dew_f"].to_numpy() < 46.0, 0.0, np.clip(cur_p, 0.0, 0.90))
            y_te_arr = te_df[ycol].to_numpy(dtype=np.int32)
            climo_br = float(np.mean((y_te_arr.mean() - y_te_arr) ** 2))
            cur_br = float(np.mean((cur_p - y_te_arr) ** 2))
            v4_bss = 1.0 - cur_br / max(climo_br, 1e-9)
            v4_auc = float(roc_auc_score(y_te_arr, cur_p)) if y_te_arr.sum() > 0 else 0.0
            from sklearn.metrics import average_precision_score as _ap_score
            v4_ap = float(_ap_score(y_te_arr, cur_p)) if y_te_arr.sum() > 0 else 0.0
            v5_bss = float(m_obj["ml_bss"])
            v5_auc = float(m_obj["ml_auc"])
            v5_ap = float(m_obj["ml_pr_auc"])
            # Strict improvement gate on identical unseen test year:
            beat_v4 = bool(
                h_obj.get("enabled")
                and (
                    (v5_bss > v4_bss + 0.0005 and v5_auc >= v4_auc - 0.002)
                    or (v5_auc > v4_auc + 0.001 and v5_ap > v4_ap + 0.001 and v5_bss >= v4_bss - 0.002)
                )
            )
            if beat_v4:
                print(
                    f"    -> [{name.upper()} PROMOTED] BSS {v4_bss:+.4f}->{v5_bss:+.4f} | "
                    f"AUC {v4_auc:.4f}->{v5_auc:.4f} | PR-AUC {v4_ap:.4f}->{v5_ap:.4f}",
                    flush=True,
                )
                promoted_heads.append(name)
            else:
                print(
                    f"    -> [{name.upper()} KEPT CUR] cur BSS={v4_bss:+.4f} AUC={v4_auc:.4f} PR={v4_ap:.4f} vs "
                    f"cand BSS={v5_bss:+.4f} AUC={v5_auc:.4f} PR={v5_ap:.4f}",
                    flush=True,
                )
                h_obj = prev_head
                m_obj = dict(prev_met) if isinstance(prev_met, dict) else dict(m_obj)
                m_obj["preserved_from_current"] = True
                kept_v4_heads.append(name)
        else:
            if h_obj.get("enabled"):
                promoted_heads.append(name)

        heads[name] = h_obj
        metrics_by_head[name] = m_obj

    print(f"\nSUMMARY: Promoted heads ({len(promoted_heads)}/9): {promoted_heads} | Kept current ({len(kept_v4_heads)}/9): {kept_v4_heads}", flush=True)
    if not promoted_heads and not candidate_only:
        print("[GATE] Zero heads strictly beat deployed model on unseen holdout; keeping deployed model untouched!", flush=True)
        return

    any_enabled = any(h["enabled"] for h in heads.values())
    bundle = {
        "version": 6 if promoted_heads else int(prev_v4.get("version", 5)),
        "enabled": any_enabled,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": f"Direct AWS S3 NOAA HRRR v4 3km (2021–{te_yr} Full HRRR-v4 Era, Diurnal + Nocturnal 06Z/09Z) + MRMS 24h MESH & RotationTrack + Official NOAA SPC WCM (Head-by-Head Unseen-{te_yr} Gated)",
        "features": SEVERE_FEATURES,
        "train_years": f"2021-{max_yr - 2}",
        "val_year": str(va_yr),
        "test_year": str(te_yr),
        "train_rows": len(tr_df),
        "val_rows": len(va_df),
        "test_rows": len(te_df),
        "promoted_v5_heads": promoted_heads,
        "metrics": {
            "tornado_auc": metrics_by_head["tornado"]["ml_auc"],
            "wind_auc": metrics_by_head["wind"]["ml_auc"],
            "hail_auc": metrics_by_head["hail"]["ml_auc"],
            "combined_auc": metrics_by_head["combined"]["ml_auc"],
            "sig_tornado_auc": metrics_by_head["sig_tornado"]["ml_auc"],
            "sig_wind_auc": metrics_by_head["sig_wind"]["ml_auc"],
            "sig_hail_auc": metrics_by_head["sig_hail"]["ml_auc"],
            "mesocyclone_auc": metrics_by_head["mesocyclone"]["ml_auc"],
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
        "mesocyclone_model": heads["mesocyclone"],
        "day48_combined_model": heads["day48_combined"],
    }

    target_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_out.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, separators=(",", ":")))
    os.replace(tmp, target_out)
    if not candidate_only and MIRROR_DATA_DIR.exists():
        mpath = MIRROR_DATA_DIR / "severe_ml_arkansas.json"
        mtmp = mpath.with_suffix(".tmp")
        mtmp.write_text(target_out.read_text())
        os.replace(mtmp, mpath)

    print(
        f"\nExported Arkansas Severe ML -> {target_out} ({target_out.stat().st_size/1024:.1f} KB, "
        f"promoted={len(promoted_heads)}, elapsed={time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
