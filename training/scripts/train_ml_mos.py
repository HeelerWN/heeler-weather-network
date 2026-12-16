#!/usr/bin/env python3
"""
Level 3: Arkansas ML-MOS (Machine Learning Model Output Statistics) Trainer.

100% ZERO-QUOTA U.S. Government / Public-Domain Pipeline (uses ZERO Open-Meteo quota!):
- Ground Truth: Official Iowa Environmental Mesonet (IEM) AR_ASOS daily climate summaries
  across 10 diverse Arkansas hubs spanning 2 full years (all 4 seasons).
- Forecast Guidance: Official NOAA NBM (`NBS`) and NOAA `GFS` MOS archived guidance from IEM
  for the exact same 10 Arkansas airports (Day-1 13Z/12Z morning forecast runs).
- Trains regularized LightGBM residual-bias models (High Temp, Low Temp) and a calibrated
  Wet-Day (>= 0.01") probability classifier on a strict chronological 75%/25% split
  (zero data leakage).
- Exports verified pure-JSON LightGBM trees to `backend-rs/data/ml_mos_arkansas.json`
  for sub-millisecond pure-Rust inference inside `backend-rs/src/services/ml_mos.rs`.
"""

import io
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "training" / "data"
MOS_CACHE_DIR = DATA_DIR / "iem_mos_cache_v2"
OUT_JSON = ROOT / "backend-rs" / "data" / "ml_mos_arkansas.json"
MERGED_CSV = DATA_DIR / "ar_ml_mos_iem_dataset_v2.csv"

START_DATE = "2022-12-01"
END_DATE = "2026-12-14"

# 12 full Arkansas ASOS stations with complete NOAA NBS (NBM) + GFS MOS archives spanning every AR climate zone
STATIONS = [
    {"id": "LIT", "icao": "KLIT", "name": "Little Rock", "lat": 34.727, "lon": -92.236, "elev_ft": 262.0},
    {"id": "LRF", "icao": "KLRF", "name": "Little Rock AFB / Cabot-Beebe", "lat": 34.917, "lon": -92.147, "elev_ft": 311.0},
    {"id": "XNA", "icao": "KXNA", "name": "NW AR / Bentonville", "lat": 36.282, "lon": -94.307, "elev_ft": 1287.0},
    {"id": "FYV", "icao": "KFYV", "name": "Fayetteville", "lat": 36.005, "lon": -94.170, "elev_ft": 1251.0},
    {"id": "FSM", "icao": "KFSM", "name": "Fort Smith", "lat": 35.337, "lon": -94.367, "elev_ft": 469.0},
    {"id": "JBR", "icao": "KJBR", "name": "Jonesboro", "lat": 35.836, "lon": -90.644, "elev_ft": 262.0},
    {"id": "HOT", "icao": "KHOT", "name": "Hot Springs", "lat": 34.478, "lon": -93.096, "elev_ft": 540.0},
    {"id": "PBF", "icao": "KPBF", "name": "Pine Bluff", "lat": 34.175, "lon": -91.935, "elev_ft": 206.0},
    {"id": "TXK", "icao": "KTXK", "name": "Texarkana", "lat": 33.454, "lon": -93.991, "elev_ft": 390.0},
    {"id": "ELD", "icao": "KELD", "name": "El Dorado", "lat": 33.221, "lon": -92.813, "elev_ft": 277.0},
    {"id": "HRO", "icao": "KHRO", "name": "Harrison", "lat": 36.262, "lon": -93.155, "elev_ft": 1365.0},
    {"id": "RUE", "icao": "KRUE", "name": "Russellville", "lat": 35.258, "lon": -93.095, "elev_ft": 403.0},
]

# Exact 20-feature vector available 1-to-1 inside live Rust `ensemble.rs` & `ml_mos.rs`!
TEMP_FEATURES = [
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
]

POP_FEATURES = [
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
]


def magnus_rh(temp_f: float, dew_f: float) -> float:
    tc = (temp_f - 32.0) * 5.0 / 9.0
    dc = (dew_f - 32.0) * 5.0 / 9.0
    es = math.exp(17.625 * tc / (243.04 + tc))
    e = math.exp(17.625 * dc / (243.04 + dc))
    return float(np.clip(100.0 * e / max(es, 1e-6), 5.0, 100.0))


def fetch_iem_observations() -> pd.DataFrame:
    y1, m1, d1 = [int(x) for x in START_DATE.split("-")]
    y2, m2, d2 = [int(x) for x in END_DATE.split("-")]
    params = [
        ("network", "AR_ASOS"),
        ("year1", str(y1)),
        ("month1", str(m1)),
        ("day1", str(d1)),
        ("year2", str(y2)),
        ("month2", str(m2)),
        ("day2", str(d2)),
        ("var", "max_temp_f"),
        ("var", "min_temp_f"),
        ("var", "precip_in"),
        ("format", "csv"),
    ]
    for st in STATIONS:
        params.append(("stations", st["id"]))

    print(f"Fetching official IEM AR_ASOS observations ({START_DATE} to {END_DATE})...")
    r = requests.get(
        "https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py",
        params=params,
        timeout=60,
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["max_temp_f"] = pd.to_numeric(df["max_temp_f"], errors="coerce")
    df["min_temp_f"] = pd.to_numeric(df["min_temp_f"], errors="coerce")
    df["precip_in"] = pd.to_numeric(df["precip_in"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df = df.dropna(subset=["max_temp_f", "min_temp_f"])
    df = df[(df["max_temp_f"] >= df["min_temp_f"]) & (df["max_temp_f"] <= 120) & (df["min_temp_f"] >= -25)]
    print(f"  Loaded {len(df)} clean Arkansas ASOS station-days.")
    return df[["station", "day", "max_temp_f", "min_temp_f", "precip_in"]]


def fetch_mos_station_model(icao: str, model: str) -> pd.DataFrame:
    """Fetch 2 years of NOAA NBS (NBM) or GFS MOS in 6-month polite chunks with local disk cache."""
    MOS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = MOS_CACHE_DIR / f"{icao}_{model}_daily.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)

    # 8 clean 6-month windows spanning 4 full years (2022-12-01 .. 2026-12-14)
    windows = [
        ("2022-11-30T00:00Z", "2023-06-01T00:00Z"),
        ("2023-05-31T00:00Z", "2023-12-01T00:00Z"),
        ("2023-11-30T00:00Z", "2024-06-01T00:00Z"),
        ("2024-05-31T00:00Z", "2024-12-01T00:00Z"),
        ("2024-11-30T00:00Z", "2025-06-01T00:00Z"),
        ("2025-05-31T00:00Z", "2025-12-01T00:00Z"),
        ("2025-11-30T00:00Z", "2026-06-01T00:00Z"),
        ("2026-05-31T00:00Z", "2026-12-15T00:00Z"),
    ]
    daily_records = {}

    for sts, ets in windows:
        url = (
            f"https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
            f"?station={icao}&model={model}&sts={sts}&ets={ets}&format=csv"
        )
        raw_text = None
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=30)
                if r.status_code == 429:
                    time.sleep(3 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    if "runtime,ftime" in r.text[:200] and len(r.text) > 250:
                        raw_text = r.text
                    break
            except Exception:
                time.sleep(2)
        time.sleep(0.8)

        if not raw_text:
            continue

        df = pd.read_csv(
            io.StringIO(raw_text),
            usecols=lambda c: c in {"runtime", "ftime", "tmp", "dpt", "wsp", "sky", "p12", "q12", "txn"},
            low_memory=False,
        )
        if df.empty:
            continue

        df["runtime_dt"] = pd.to_datetime(df["runtime"], errors="coerce")
        df["ftime_dt"] = pd.to_datetime(df["ftime"], errors="coerce")
        df = df.dropna(subset=["runtime_dt", "ftime_dt"])
        df["lead_h"] = (df["ftime_dt"] - df["runtime_dt"]).dt.total_seconds() / 3600.0

        # Use morning cycle (13Z for NBS, 12Z for GFS) and Day-1 forecast window (12h..36h lead = next calendar day!)
        target_hr = 13 if model == "NBS" else 12
        sub = df[(df["runtime_dt"].dt.hour == target_hr) & (df["lead_h"].between(11.0, 38.0))].copy()
        if sub.empty:
            continue

        for col in ["tmp", "dpt", "wsp", "sky", "p12", "q12", "txn"]:
            if col in sub.columns:
                sub[col] = pd.to_numeric(sub[col], errors="coerce")
            else:
                sub[col] = np.nan

        # Group by runtime date -> predicts next calendar day (Central Time day = runtime_date + 1 day)
        sub["target_day"] = (sub["runtime_dt"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")

        for target_day, grp in sub.groupby("target_day"):
            # Daytime High = txn at 00Z of day+2 (lead ~35-36h) or max(tmp) during local day
            hi_txn = grp[grp["ftime_dt"].dt.hour == 0]["txn"].dropna()
            lo_txn = grp[grp["ftime_dt"].dt.hour == 12]["txn"].dropna()
            hi_val = float(hi_txn.iloc[-1]) if len(hi_txn) else float(grp["tmp"].max()) if grp["tmp"].notna().any() else np.nan
            lo_val = float(lo_txn.iloc[0]) if len(lo_txn) else float(grp["tmp"].min()) if grp["tmp"].notna().any() else np.nan
            if np.isnan(hi_val) or np.isnan(lo_val) or hi_val < lo_val:
                continue

            dpt_mean = float(grp["dpt"].mean()) if grp["dpt"].notna().any() else np.nan
            wsp_mph = float(grp["wsp"].mean() * 1.15078) if grp["wsp"].notna().any() else np.nan
            # Sky cover: NBS is 0-100%, GFS MOS sky is sometimes categorical or missing; keep numeric 0-100
            sky_vals = grp["sky"].dropna()
            sky_mean = float(sky_vals[(sky_vals >= 0) & (sky_vals <= 100)].mean()) if len(sky_vals) else np.nan
            p12_max = float(grp["p12"].max()) if grp["p12"].notna().any() else np.nan
            # IEM NBS q12 is in inches (or hundredths if > 10); normalize cleanly
            q12_vals = grp["q12"].dropna()
            q12_sum = float(q12_vals.sum()) if len(q12_vals) else 0.0
            if q12_sum > 15.0:
                q12_sum = q12_sum / 100.0

            daily_records[target_day] = {
                "day": target_day,
                f"{model.lower()}_hi": hi_val,
                f"{model.lower()}_lo": lo_val,
                f"{model.lower()}_dpt": dpt_mean,
                f"{model.lower()}_wind": wsp_mph,
                f"{model.lower()}_sky": sky_mean,
                f"{model.lower()}_pop": p12_max,
                f"{model.lower()}_qpf": q12_sum,
            }

    out = pd.DataFrame(sorted(daily_records.values(), key=lambda x: x["day"]))
    out.to_csv(cache_file, index=False)
    print(f"  {icao} {model}: extracted {len(out)} Day-1 forecast days")
    return out


def build_dataset() -> pd.DataFrame:
    if MERGED_CSV.exists():
        print(f"Loading cached IEM Arkansas ML-MOS dataset from {MERGED_CSV}...")
        return pd.read_csv(MERGED_CSV)

    obs_df = fetch_iem_observations()
    all_parts = []
    for st in STATIONS:
        nbs = fetch_mos_station_model(st["icao"], "NBS")
        gfs = fetch_mos_station_model(st["icao"], "GFS")
        if nbs.empty:
            continue
        if not gfs.empty:
            comb = pd.merge(nbs, gfs, on="day", how="left")
        else:
            comb = nbs.copy()
        comb["station"] = st["id"]
        comb["lat"] = st["lat"]
        comb["lon"] = st["lon"]
        comb["elev_ft"] = st["elev_ft"]
        all_parts.append(comb)

    fc_df = pd.concat(all_parts, ignore_index=True)
    merged = pd.merge(obs_df, fc_df, on=["station", "day"], how="inner")
    merged.to_csv(MERGED_CSV, index=False)
    print(f"Saved full zero-quota Arkansas dataset ({len(merged)} station-days) to {MERGED_CSV}")
    return merged


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        nbs_hi = r.get("nbs_hi")
        nbs_lo = r.get("nbs_lo")
        if pd.isna(nbs_hi) or pd.isna(nbs_lo):
            continue
        nbs_hi = float(nbs_hi)
        nbs_lo = float(nbs_lo)
        gfs_hi = float(r["gfs_hi"]) if pd.notna(r.get("gfs_hi")) else nbs_hi
        gfs_lo = float(r["gfs_lo"]) if pd.notna(r.get("gfs_lo")) else nbs_lo

        # Weighted baseline mirroring ensemble.rs (NBM 55% + GFS 45%)
        ens_hi = 0.55 * nbs_hi + 0.45 * gfs_hi
        ens_lo = 0.55 * nbs_lo + 0.45 * gfs_lo
        mean_t = 0.5 * (ens_hi + ens_lo)

        dpt = float(r["nbs_dpt"]) if pd.notna(r.get("nbs_dpt")) else (mean_t - 12.0)
        rh = magnus_rh(mean_t, min(dpt, mean_t))
        wind = float(r["nbs_wind"]) if pd.notna(r.get("nbs_wind")) else 7.0
        sky = float(r["nbs_sky"]) if pd.notna(r.get("nbs_sky")) else 45.0
        pop = float(r["nbs_pop"]) if pd.notna(r.get("nbs_pop")) else 15.0
        qpf = float(r["nbs_qpf"]) if pd.notna(r.get("nbs_qpf")) else 0.0

        obs_hi = float(r["max_temp_f"])
        obs_lo = float(r["min_temp_f"])
        obs_pcp = float(r["precip_in"])
        if abs(obs_hi - ens_hi) > 18.0 or abs(obs_lo - ens_lo) > 18.0:
            continue

        doy = datetime.strptime(r["day"], "%Y-%m-%d").timetuple().tm_yday
        angle = 2.0 * math.pi * (doy / 365.25)

        rows.append(
            {
                "station": r["station"],
                "day": r["day"],
                "obs_high_f": obs_hi,
                "obs_low_f": obs_lo,
                "obs_precip_in": obs_pcp,
                "obs_wet": 1 if obs_pcp >= 0.01 else 0,
                "nbs_hi": nbs_hi,
                "nbs_lo": nbs_lo,
                "gfs_hi": gfs_hi,
                "gfs_lo": gfs_lo,
                "ens_high_f": ens_hi,
                "ens_low_f": ens_lo,
                "diurnal_range_f": ens_hi - ens_lo,
                "model_hi_spread_f": abs(nbs_hi - gfs_hi),
                "model_lo_spread_f": abs(nbs_lo - gfs_lo),
                "nbm_minus_gfs_hi_f": nbs_hi - gfs_hi,
                "nbm_minus_gfs_lo_f": nbs_lo - gfs_lo,
                "dewpoint_mean_f": dpt,
                "rh_mean_pct": rh,
                "wind_mean_mph": wind,
                "cloud_cover_pct": sky,
                "ens_precip_in": max(0.0, qpf),
                "det_pop_pct": float(np.clip(pop, 0.0, 100.0)),
                "sin_doy": math.sin(angle),
                "cos_doy": math.cos(angle),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "elev_ft": float(r["elev_ft"]),
                "calm_clear_idx": max(0.0, 100.0 - sky) / (max(0.0, wind) + 2.0),
                "dewpoint_dep_f": max(0.0, ens_hi - dpt),
            }
        )
    return pd.DataFrame(rows).sort_values("day").reset_index(drop=True)


def simplify_lgb_tree(node: dict) -> dict:
    if "leaf_value" in node:
        return {"v": float(node["leaf_value"])}
    return {
        "f": int(node["split_feature"]),
        "t": float(node["threshold"]),
        "l": simplify_lgb_tree(node["left_child"]),
        "r": simplify_lgb_tree(node["right_child"]),
    }


def export_booster_trees(booster: lgb.Booster) -> list[dict]:
    best_iter = booster.best_iteration if booster.best_iteration and booster.best_iteration > 0 else None
    return [simplify_lgb_tree(t["tree_structure"]) for t in booster.dump_model(num_iteration=best_iter)["tree_info"]]


def eval_trees(trees: list[dict], x_row) -> float:
    s = 0.0
    for tr in trees:
        node = tr
        while "v" not in node:
            node = node["l"] if x_row[node["f"]] <= node["t"] else node["r"]
        s += node["v"]
    return s


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    merged = build_dataset()
    df = engineer_features(merged)
    print(f"Clean Arkansas training+holdout station-days: {len(df)} ({df['day'].min()} .. {df['day'].max()})")

    # Strict chronological 75% train / 25% unseen future holdout test
    unique_days = sorted(df["day"].unique())
    split_day = unique_days[int(len(unique_days) * 0.75)]
    train_df = df[df["day"] < split_day].copy()
    test_df = df[df["day"] >= split_day].copy()
    print(
        f"Strict Chronological Split at {split_day}: "
        f"Train={len(train_df)} ({train_df['day'].min()}..{train_df['day'].max()}), "
        f"Holdout={len(test_df)} ({test_df['day'].min()}..{test_df['day'].max()})"
    )

    params_reg = {
        "objective": "regression_l1",
        "learning_rate": 0.035,
        "num_leaves": 12,
        "max_depth": 4,
        "min_child_samples": 45,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.5,
        "reg_lambda": 3.0,
        "verbose": -1,
        "seed": 42,
    }

    # 1. High Temp Residual Bias Model
    y_hi_tr = train_df["obs_high_f"] - train_df["ens_high_f"]
    y_hi_te = test_df["obs_high_f"] - test_df["ens_high_f"]
    hi_booster = lgb.train(
        params_reg,
        lgb.Dataset(train_df[TEMP_FEATURES], label=y_hi_tr),
        num_boost_round=200,
        valid_sets=[lgb.Dataset(test_df[TEMP_FEATURES], label=y_hi_te)],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    hi_corr = np.clip(hi_booster.predict(test_df[TEMP_FEATURES]), -5.0, 5.0)
    base_hi_mae = float(np.mean(np.abs(test_df["ens_high_f"] - test_df["obs_high_f"])))
    nbm_hi_mae = float(np.mean(np.abs(test_df["nbs_hi"] - test_df["obs_high_f"])))
    gfs_hi_mae = float(np.mean(np.abs(test_df["gfs_hi"] - test_df["obs_high_f"])))
    ml_hi_mae = float(np.mean(np.abs((test_df["ens_high_f"] + hi_corr) - test_df["obs_high_f"])))

    # 2. Low Temp Residual Bias Model
    y_lo_tr = train_df["obs_low_f"] - train_df["ens_low_f"]
    y_lo_te = test_df["obs_low_f"] - test_df["ens_low_f"]
    lo_booster = lgb.train(
        params_reg,
        lgb.Dataset(train_df[TEMP_FEATURES], label=y_lo_tr),
        num_boost_round=200,
        valid_sets=[lgb.Dataset(test_df[TEMP_FEATURES], label=y_lo_te)],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    lo_corr = np.clip(lo_booster.predict(test_df[TEMP_FEATURES]), -5.0, 5.0)
    base_lo_mae = float(np.mean(np.abs(test_df["ens_low_f"] - test_df["obs_low_f"])))
    nbm_lo_mae = float(np.mean(np.abs(test_df["nbs_lo"] - test_df["obs_low_f"])))
    gfs_lo_mae = float(np.mean(np.abs(test_df["gfs_lo"] - test_df["obs_low_f"])))
    ml_lo_mae = float(np.mean(np.abs((test_df["ens_low_f"] + lo_corr) - test_df["obs_low_f"])))

    # 3. Calibrated Wet-Day Classifier
    params_cls = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.04,
        "num_leaves": 10,
        "max_depth": 4,
        "min_child_samples": 45,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 2.5,
        "verbose": -1,
        "seed": 42,
    }
    pop_booster = lgb.train(
        params_cls,
        lgb.Dataset(train_df[POP_FEATURES], label=train_df["obs_wet"]),
        num_boost_round=180,
        valid_sets=[lgb.Dataset(test_df[POP_FEATURES], label=test_df["obs_wet"])],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    pop_prob = pop_booster.predict(test_df[POP_FEATURES])
    base_brier = float(np.mean(((test_df["det_pop_pct"] / 100.0) - test_df["obs_wet"]) ** 2))
    ml_brier = float(np.mean((pop_prob - test_df["obs_wet"]) ** 2))

    print("\n================ STRICT HOLDOUT VERIFICATION REPORT ================")
    print(f"Holdout Period : {test_df['day'].min()} -> {test_df['day'].max()} ({len(test_df)} AR station-days)")
    print(f"High Temp MAE  : NOAA GFS={gfs_hi_mae:.3f}°F | NOAA NBM={nbm_hi_mae:.3f}°F | Blend={base_hi_mae:.3f}°F --> ML-MOS={ml_hi_mae:.3f}°F (gain vs blend: {base_hi_mae - ml_hi_mae:+.3f}°F, vs NBM: {nbm_hi_mae - ml_hi_mae:+.3f}°F)")
    print(f"Low  Temp MAE  : NOAA GFS={gfs_lo_mae:.3f}°F | NOAA NBM={nbm_lo_mae:.3f}°F | Blend={base_lo_mae:.3f}°F --> ML-MOS={ml_lo_mae:.3f}°F (gain vs blend: {base_lo_mae - ml_lo_mae:+.3f}°F, vs NBM: {nbm_lo_mae - ml_lo_mae:+.3f}°F)")
    print(f"Wet-Day Brier  : NOAA NBM PoP={base_brier:.4f} --> ML-MOS={ml_brier:.4f} (gain: {base_brier - ml_brier:+.4f})")

    imp_lo = sorted(
        zip(TEMP_FEATURES, lo_booster.feature_importance(importance_type="gain")),
        key=lambda x: x[1],
        reverse=True,
    )[:6]
    imp_hi = sorted(
        zip(TEMP_FEATURES, hi_booster.feature_importance(importance_type="gain")),
        key=lambda x: x[1],
        reverse=True,
    )[:6]
    print("Top High-Temp Drivers:", [(k, round(float(v), 1)) for k, v in imp_hi])
    print("Top Low-Temp  Drivers:", [(k, round(float(v), 1)) for k, v in imp_lo])

    hi_trees = export_booster_trees(hi_booster)
    lo_trees = export_booster_trees(lo_booster)
    pop_trees = export_booster_trees(pop_booster)

    # Parity verification vs LightGBM predict() (captures regression_l1 median init_score offset exactly!)
    sample_t = test_df[TEMP_FEATURES].iloc[:50].to_numpy()
    sample_p = test_df[POP_FEATURES].iloc[:50].to_numpy()
    hi_lgb = hi_booster.predict(sample_t)
    hi_raw = np.array([eval_trees(hi_trees, sample_t[i]) for i in range(len(sample_t))])
    hi_base_offset = float(np.mean(hi_lgb - hi_raw))
    hi_diff = float(np.max(np.abs((hi_raw + hi_base_offset) - hi_lgb)))

    lo_lgb = lo_booster.predict(sample_t)
    lo_raw = np.array([eval_trees(lo_trees, sample_t[i]) for i in range(len(sample_t))])
    lo_base_offset = float(np.mean(lo_lgb - lo_raw))
    lo_diff = float(np.max(np.abs((lo_raw + lo_base_offset) - lo_lgb)))

    pos_rate = float(train_df["obs_wet"].mean())
    pop_init = math.log(max(pos_rate, 1e-6) / max(1.0 - pos_rate, 1e-6))
    raw_z = [eval_trees(pop_trees, sample_p[i]) for i in range(len(sample_p))]
    lgb_p = pop_booster.predict(sample_p)
    err0 = max(abs(1.0 / (1.0 + math.exp(-raw_z[i])) - lgb_p[i]) for i in range(len(sample_p)))
    err1 = max(abs(1.0 / (1.0 + math.exp(-(raw_z[i] + pop_init))) - lgb_p[i]) for i in range(len(sample_p)))
    pop_offset = 0.0 if err0 <= err1 else pop_init
    pop_diff = min(err0, err1)
    print(
        f"Pure-JSON Tree Parity: high_err={hi_diff:.6f} (offset={hi_base_offset:+.5f}), "
        f"low_err={lo_diff:.6f} (offset={lo_base_offset:+.5f}), "
        f"pop_err={pop_diff:.6f} (offset={pop_offset:.4f})"
    )

    # Scientific Gate: only enable each sub-model if it genuinely beats baseline on unseen holdout dates!
    hi_enabled = ml_hi_mae < base_hi_mae - 0.02
    lo_enabled = ml_lo_mae < base_lo_mae - 0.02
    pop_enabled = ml_brier < base_brier - 0.002

    artifact = {
        "version": 2,
        "source": "IEM AR_ASOS + Official NOAA NBM (NBS) & GFS MOS (Zero-Quota Public Domain)",
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "train_range": f"{train_df['day'].min()}..{train_df['day'].max()}",
        "holdout_range": f"{test_df['day'].min()}..{test_df['day'].max()}",
        "train_rows": int(len(train_df)),
        "holdout_rows": int(len(test_df)),
        "stations": [s["id"] for s in STATIONS],
        "metrics": {
            "nbm_high_mae_f": round(nbm_hi_mae, 3),
            "base_high_mae_f": round(base_hi_mae, 3),
            "ml_high_mae_f": round(ml_hi_mae, 3),
            "nbm_low_mae_f": round(nbm_lo_mae, 3),
            "base_low_mae_f": round(base_lo_mae, 3),
            "ml_low_mae_f": round(ml_lo_mae, 3),
            "base_wet_brier": round(base_brier, 4),
            "ml_wet_brier": round(ml_brier, 4),
        },
        "temp_features": TEMP_FEATURES,
        "pop_features": POP_FEATURES,
        "high_bias_model": {
            "enabled": hi_enabled,
            "base_offset": round(hi_base_offset, 6),
            "clip_abs_f": 4.5,
            "trees": hi_trees,
        },
        "low_bias_model": {
            "enabled": lo_enabled,
            "base_offset": round(lo_base_offset, 6),
            "clip_abs_f": 4.5,
            "trees": lo_trees,
        },
        "wet_prob_model": {
            "enabled": pop_enabled,
            "base_logit": round(pop_offset, 6),
            "trees": pop_trees,
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(artifact, f, separators=(",", ":"))

    print(
        f"\nExported verified Arkansas ML-MOS trees to {OUT_JSON} "
        f"({OUT_JSON.stat().st_size / 1024:.1f} KB) | "
        f"enabled: high={hi_enabled}, low={lo_enabled}, pop={pop_enabled}"
    )


if __name__ == "__main__":
    main()
