#!/usr/bin/env python3
"""
Heeler Weather Network — Comprehensive Accuracy Verification & Replay Backtest.

Measures exact before-vs-after forecast accuracy across TWO independent benchmarks:
1. 1-Year Unseen Arkansas Chronological Holdout (1,668 daily + 72,000+ hourly AR ASOS obs):
   Compares Raw NBM vs Raw Ensemble vs ML-MOS v3 vs Quantile ML-MOS v4 (MAE, Within-3°F%,
   80% Quantile Interval Coverage, Winter Frozen/Ice Brier).
2. Live Production SQLite Verification Archive (`heeler_cache.db`, Dec 2026 Arkansas ASOS hubs):
   Replays strictly causal walk-forward Day 1–3 forecasts comparing:
   - Official NWS (`nws_official`)
   - Raw Open-Meteo NBM (`ncep_nbm_conus`)
   - Legacy Pre-Audit `heeler_ai` (stored in DB)
   - New Upgraded Pipeline (Zeroed Day 0–2 UKMO/AI-GFS + Hierarchical Per-Station Per-Model
     Empirical Bayes Bias + Quantile ML-MOS v4)
   with ZERO future leakage (every day only uses verification history strictly prior to that date!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_ml_mos_v3 import DAILY_TEMP_FEATURES as V3_FEATS, DEM_BIN, HOLDOUT_CUTOFF, OfflineDem
from train_ml_mos_v4 import DAILY_TEMP_FEATURES_V4 as V4_FEATS, build_daily_v4_df, eval_trees_batch

DATA_DIR = Path(os.environ.get("HEELER_DATA_DIR", "/mnt/heeler-data/heeler-weather/data"))
DB_PATH = DATA_DIR / "heeler_cache.db"
V3_JSON = ROOT / "training" / "data" / "ml_mos_v3_backup.json"
V4_JSON = ROOT / "backend-rs" / "data" / "ml_mos_arkansas.json"
DEFAULT_JSON_OUT = DATA_DIR / "nightly_accuracy_report.json"

# Exact coordinates for all 32 live-verified Arkansas ASOS/AWOS hubs (synced with verification.rs)
HUB_COORDS = {
    "KLIT": (34.727, -92.236),
    "KSRC": (35.211, -91.737),
    "KORK": (34.834, -92.260),
    "KCXW": (35.019, -92.558),
    "KLRF": (34.917, -92.150),
    "KSUZ": (34.591, -92.479),
    "KBDQ": (35.138, -92.710),
    "KHOT": (34.478, -93.096),
    "KADF": (34.100, -93.066),
    "KMEZ": (34.545, -94.203),
    "KDEQ": (34.047, -94.399),
    "KTXK": (33.454, -93.991),
    "KCDH": (33.623, -92.763),
    "KELD": (33.221, -92.813),
    "KPBF": (34.175, -91.935),
    "KSGT": (34.600, -91.575),
    "KLLQ": (33.636, -91.751),
    "KDRP": (35.140, -90.674),
    "KAWM": (35.135, -90.234),
    "KJBR": (35.836, -90.644),
    "KHKA": (35.940, -89.831),
    "KARG": (36.125, -90.925),
    "KBVX": (35.726, -91.647),
    "KBPK": (36.369, -92.470),
    "KHRO": (36.262, -93.155),
    "KRUE": (35.258, -93.095),
    "KFSM": (35.337, -94.367),
    "KFYV": (36.005, -94.170),
    "KASG": (36.176, -94.119),
    "KROG": (36.372, -94.107),
    "KXNA": (36.282, -94.307),
    "KSLG": (36.192, -94.491),
}

NEW_HI_W = {
    "ncep_nbm_conus": 2.40,
    "gfs_hrrr": 1.55,
    "ncep_rrfs_conus": 1.45,
    "ecmwf_ifs": 1.35,
    "ecmwf_ifs025": 1.25,
    "ecmwf_aifs025_single": 1.15,
    "icon_seamless": 0.90,
    "gem_seamless": 0.65,
    "gfs_seamless": 0.65,
}
NEW_LO_W = {
    "ncep_nbm_conus": 3.10,
    "gfs_hrrr": 1.65,
    "ncep_rrfs_conus": 1.45,
    "ecmwf_aifs025_single": 1.20,
    "ecmwf_ifs": 1.15,
    "ecmwf_ifs025": 1.10,
    "gem_seamless": 0.95,
    "icon_seamless": 0.70,
    "gfs_seamless": 0.35,
}


def eval_reg_model(mod: dict, X: np.ndarray) -> np.ndarray:
    if not mod or not mod.get("enabled") or not mod.get("trees"):
        return np.zeros(len(X), dtype=np.float64)
    clip_v = float(mod.get("clip_abs_f", 6.0))
    base = float(mod.get("base_offset", 0.0))
    return np.clip(eval_trees_batch(mod["trees"], X, base), -clip_v, clip_v)


def combine_shift(bias_corr: float, ml_delta: float) -> float:
    adapt = -bias_corr
    if adapt * ml_delta > 0:
        comb = (adapt + 0.45 * ml_delta) if abs(adapt) >= abs(ml_delta) else (ml_delta + 0.45 * adapt)
    else:
        comb = adapt + ml_delta
    return max(-4.5, min(4.5, comb))


def benchmark_1yr_holdout(dem: OfflineDem, v3: dict, v4: dict) -> dict:
    print("=" * 78)
    print("  BENCHMARK 1: 1-YEAR STRICTLY UNSEEN ARKANSAS HOLDOUT (1,668 station-days)")
    print("=" * 78)
    df = build_daily_v4_df(dem)
    va = df[df["day"] > HOLDOUT_CUTOFF].reset_index(drop=True)
    obs_hi = va["obs_hi"].to_numpy()
    obs_lo = va["obs_lo"].to_numpy()
    ens_hi = va["ens_high_f"].to_numpy()
    ens_lo = va["ens_low_f"].to_numpy()
    nbm_hi = va["nbm_hi"].to_numpy()
    nbm_lo = va["nbm_lo"].to_numpy()

    X3 = va[V3_FEATS].to_numpy(dtype=np.float64)
    X4 = va[V4_FEATS].to_numpy(dtype=np.float64)

    hi_v3 = ens_hi + eval_reg_model(v3["high_bias_model"], X3)
    lo_v3 = ens_lo + eval_reg_model(v3["low_bias_model"], X3)
    hi_v4 = ens_hi + eval_reg_model(v4["high_bias_model"], X4)
    lo_v4 = ens_lo + eval_reg_model(v4["low_bias_model"], X4)

    summary = {}
    def _stats(key: str, label: str, ph: np.ndarray, pl: np.ndarray):
        hm = float(np.mean(np.abs(ph - obs_hi)))
        lm = float(np.mean(np.abs(pl - obs_lo)))
        cm = 0.5 * (hm + lm)
        w3 = 0.5 * (float(np.mean(np.abs(ph - obs_hi) <= 3.0)) + float(np.mean(np.abs(pl - obs_lo) <= 3.0))) * 100.0
        hb = float(np.mean(ph - obs_hi))
        lb = float(np.mean(pl - obs_lo))
        summary[key] = {
            "high_mae_f": round(hm, 3),
            "low_mae_f": round(lm, 3),
            "combined_mae_f": round(cm, 3),
            "high_bias_f": round(hb, 2),
            "low_bias_f": round(lb, 2),
            "within_3f_pct": round(w3, 1),
        }
        print(f"  {label:30s} | Hi MAE={hm:.3f} (b={hb:+.2f}) | Lo MAE={lm:.3f} (b={lb:+.2f}) | Comb={cm:.3f}°F | <=3°F={w3:.1f}%")

    _stats("nbm_raw", "NOAA NBM Raw", nbm_hi, nbm_lo)
    _stats("ens_raw", "Raw NBM+GFS Ensemble", ens_hi, ens_lo)
    _stats("ml_mos_v3", "ML-MOS v3 (21 features)", hi_v3, lo_v3)
    _stats("ml_mos_v4", "ML-MOS v4 (25 features + CQR)", hi_v4, lo_v4)

    m4 = v4["metrics"]
    print(f"\n  ML-MOS v4 Unseen Multi-Hazard Summary:")
    print(f"    Hourly Temp MAE     : {m4['base_hourly_temp_mae_f']:.3f} -> {m4['ml_hourly_temp_mae_f']:.3f}°F (NBM {m4['nbm_hourly_temp_mae_f']:.3f}°F)")
    print(f"    Hourly Dewpoint MAE : {m4['base_hourly_dew_mae_f']:.3f} -> {m4['ml_hourly_dew_mae_f']:.3f}°F (NBM {m4['nbm_hourly_dew_mae_f']:.3f}°F)")
    print(f"    Hourly Wind Gust MAE: {m4['base_hourly_gust_mae_mph']:.3f} -> {m4['ml_hourly_gust_mae_mph']:.3f} mph")
    print(f"    Winter Frozen Brier : {m4['base_winter_frozen_brier']:.4f} -> {m4['ml_winter_frozen_brier']:.4f}")
    print(f"    Winter Ice Brier    : {m4['base_winter_ice_brier']:.4f} -> {m4['ml_winter_ice_brier']:.4f}")
    print(f"    Quantile 80% Widths : High={m4['high_80pct_mean_width_f']:.2f}°F ({m4['high_80pct_coverage_pct']:.1f}% cov), Low={m4['low_80pct_mean_width_f']:.2f}°F ({m4['low_80pct_coverage_pct']:.1f}% cov)")
    return summary


def _summarize_provider_window(df: pd.DataFrame, providers: list[str]) -> dict:
    out = {}
    for p in providers:
        s = df[df["provider"] == p]
        if s.empty:
            continue
        hi_err = s["high_f"] - s["actual_high_f"]
        lo_err = s["low_f"] - s["actual_low_f"]
        hm = float(np.mean(np.abs(hi_err)))
        lm = float(np.mean(np.abs(lo_err)))
        w3 = 0.5 * (float(np.mean(np.abs(hi_err) <= 3.0)) + float(np.mean(np.abs(lo_err) <= 3.0))) * 100.0
        out[p] = {
            "n": int(len(s)),
            "high_mae_f": round(hm, 2),
            "low_mae_f": round(lm, 2),
            "combined_mae_f": round(0.5 * (hm + lm), 2),
            "high_bias_f": round(float(np.mean(hi_err)), 2),
            "low_bias_f": round(float(np.mean(lo_err)), 2),
            "within_3f_pct": round(w3, 1),
        }
    return out


def benchmark_live_sqlite_replay(dem: OfflineDem, v4: dict) -> dict:
    print("\n" + "=" * 78)
    print("  BENCHMARK 2: CAUSAL WALK-FORWARD REPLAY ON LIVE SQLITE ARKANSAS VERIFICATION")
    print("=" * 78)
    result: dict = {
        "available": False,
        "stations_evaluated": 0,
        "date_range": None,
        "live_days_count": 0,
        "live_scorecard_7d": {},
        "live_scorecard_30d": {},
        "walk_forward_all": {},
        "walk_forward_warmed": {},
        "drift_alerts": [],
    }
    if not DB_PATH.exists():
        print("  (DB not found; skipping live replay)")
        return result
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    df = pd.read_sql_query(
        """
        SELECT vf.station_id, vf.target_date, vf.lead_days, vf.provider,
               vf.high_f, vf.low_f, vf.precip_prob_pct, vf.precip_in,
               vf.cloud_cover_pct, vf.rh_mean_pct, vf.wind_mean_mph, vf.dewpoint_mean_f,
               vo.actual_high_f, vo.actual_low_f, vo.actual_precip_in
        FROM verification_forecasts vf
        JOIN verification_observations vo
          ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
        WHERE vf.lead_days BETWEEN 1 AND 3
          AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL
        ORDER BY vf.target_date ASC
        """,
        conn,
    )
    conn.close()
    if df.empty:
        print("  (No matched rows)")
        return result

    dates = sorted(df["target_date"].unique())
    stations = sorted(df["station_id"].unique())
    result["available"] = True
    result["stations_evaluated"] = len(stations)
    result["date_range"] = [dates[0], dates[-1]]
    result["live_days_count"] = len(dates)
    print(f"  Matched live verified dates: {dates[0]} .. {dates[-1]} ({len(dates)} days, {len(stations)} stations, {len(df)} provider-station-days)")

    # Direct live rolling 7d & 30d provider scorecards
    latest_dt = datetime.strptime(dates[-1], "%Y-%m-%d")
    cut_7d = (latest_dt - timedelta(days=6)).strftime("%Y-%m-%d")
    cut_30d = (latest_dt - timedelta(days=29)).strftime("%Y-%m-%d")
    key_providers = [
        "heeler_ai",
        "noaa_nbm_s3",
        "ncep_nbm_conus",
        "ecmwf_aifs_s3",
        "ecmwf_ifs",
        "gfs_hrrr",
        "ncep_rrfs_conus",
        "nws_official",
    ]
    result["live_scorecard_7d"] = _summarize_provider_window(df[df["target_date"] >= cut_7d], key_providers)
    result["live_scorecard_30d"] = _summarize_provider_window(df[df["target_date"] >= cut_30d], key_providers)

    # Automated seasonal/bias drift detection on rolling 7d window
    sc7 = result["live_scorecard_7d"]
    h7 = sc7.get("heeler_ai")
    if h7 and h7["n"] >= 12:
        if abs(h7["high_bias_f"]) >= 1.8:
            direction = "warm" if h7["high_bias_f"] > 0 else "cold"
            result["drift_alerts"].append(
                f"7d High-temp {direction} bias drift ({h7['high_bias_f']:+.2f}°F across n={h7['n']})"
            )
        if abs(h7["low_bias_f"]) >= 1.8:
            direction = "warm" if h7["low_bias_f"] > 0 else "cold"
            result["drift_alerts"].append(
                f"7d Low-temp {direction} bias drift ({h7['low_bias_f']:+.2f}°F across n={h7['n']})"
            )
        # Strictly paired head-to-head drift check on identical (station_id, target_date, lead_days) rows
        df7 = df[df["target_date"] >= cut_7d]
        h7_rows = df7[df7["provider"] == "heeler_ai"][
            ["station_id", "target_date", "lead_days", "high_f", "low_f", "actual_high_f", "actual_low_f"]
        ]
        for bench_key, bench_lbl in [("nws_official", "NWS"), ("noaa_nbm_s3", "NBM S3"), ("ncep_nbm_conus", "NBM")]:
            b7_rows = df7[df7["provider"] == bench_key][
                ["station_id", "target_date", "lead_days", "high_f", "low_f"]
            ]
            paired = h7_rows.merge(b7_rows, on=["station_id", "target_date", "lead_days"], suffixes=("_hlr", "_b"))
            if len(paired) >= 12:
                h_mae_p = 0.5 * float(
                    (paired["high_f_hlr"] - paired["actual_high_f"]).abs().mean()
                    + (paired["low_f_hlr"] - paired["actual_low_f"]).abs().mean()
                )
                b_mae_p = 0.5 * float(
                    (paired["high_f_b"] - paired["actual_high_f"]).abs().mean()
                    + (paired["low_f_b"] - paired["actual_low_f"]).abs().mean()
                )
                if (h_mae_p - b_mae_p) >= 0.45:
                    result["drift_alerts"].append(
                        f"7d Paired Heeler MAE ({h_mae_p:.2f}°F) trails {bench_lbl} ({b_mae_p:.2f}°F) by +{h_mae_p - b_mae_p:.2f}°F (n={len(paired)})"
                    )
    obs_age_days = (datetime.now(timezone.utc).date() - latest_dt.date()).days
    if obs_age_days >= 3:
        result["drift_alerts"].append(f"Latest verified ASOS date ({dates[-1]}) is {obs_age_days} days old")

    # Causal walk-forward replay: for forecast lead `ld`, issue_date = target_date - ld days, so only
    # observations with `target_date <= target_date - ld` were finalized at issue time (ZERO Lead 2-3 lookahead!).
    replay_rows = []
    for dt_str in dates:
        day_df = df[df["target_date"] == dt_str]
        dt_obj = datetime.strptime(dt_str, "%Y-%m-%d")
        hist_by_ld = {}
        sw_by_ld = {}
        for ld_val in sorted(day_df["lead_days"].unique()):
            issue_cutoff = (dt_obj - timedelta(days=max(1, int(ld_val)))).strftime("%Y-%m-%d")
            h_ld = df[df["target_date"] <= issue_cutoff]
            hist_by_ld[ld_val] = h_ld
            sw_hb_l, sw_lb_l, sw_n_l = {}, {}, {}
            for prov, g in h_ld.groupby("provider"):
                if len(g) >= 5:
                    sw_hb_l[prov] = float((g["high_f"] - g["actual_high_f"]).mean())
                    sw_lb_l[prov] = float((g["low_f"] - g["actual_low_f"]).mean())
                    sw_n_l[prov] = len(g)
            sw_by_ld[ld_val] = (sw_hb_l, sw_lb_l, sw_n_l)

        for (stn, ld), grp in day_df.groupby(["station_id", "lead_days"]):
            m_map = {r["provider"]: r for _, r in grp.iterrows()}
            ah = float(grp["actual_high_f"].iloc[0])
            al = float(grp["actual_low_f"].iloc[0])

            hist = hist_by_ld[ld]
            sw_hb, sw_lb, sw_n = sw_by_ld[ld]
            # Station-specific causal bias pooled with statewide prior
            st_hist = hist[hist["station_id"] == stn]
            mod_hb = {}
            mod_lb = {}
            for prov in NEW_HI_W:
                swh = sw_hb.get(prov)
                swl = sw_lb.get(prov)
                swn = sw_n.get(prov, 0)
                sg = st_hist[st_hist["provider"] == prov]
                stn_n = len(sg)
                if stn_n >= 3 and swh is not None:
                    stw = stn_n / (stn_n + 8.0)
                    hb = stw * float((sg["high_f"] - sg["actual_high_f"]).mean()) + (1 - stw) * swh
                    lb = stw * float((sg["low_f"] - sg["actual_low_f"]).mean()) + (1 - stw) * swl
                    eff_n = max(swn, stn_n)
                elif swh is not None:
                    hb, lb, eff_n = swh, swl, swn
                else:
                    continue
                if eff_n >= 5:
                    shr = (eff_n / (eff_n + 8.0)) * 0.85
                    mod_hb[prov] = max(-6.0, min(6.0, hb * shr))
                    mod_lb[prov] = max(-6.0, min(6.0, lb * shr))

            hi_raw_n = hi_deb_n = hi_d = lo_raw_n = lo_deb_n = lo_d = 0.0
            for prov, w_h in NEW_HI_W.items():
                if prov not in m_map:
                    continue
                r = m_map[prov]
                w_l = NEW_LO_W[prov]
                hf, lf = float(r["high_f"]), float(r["low_f"])
                hi_raw_n += hf * w_h
                hi_deb_n += (hf - mod_hb.get(prov, 0.0)) * w_h
                hi_d += w_h
                lo_raw_n += lf * w_l
                lo_deb_n += (lf - mod_lb.get(prov, 0.0)) * w_l
                lo_d += w_l
            if hi_d <= 0 or lo_d <= 0:
                continue

            ens_hi_raw = hi_raw_n / hi_d
            ens_lo_raw = lo_raw_n / lo_d
            ens_hi_deb = hi_deb_n / hi_d
            ens_lo_deb = lo_deb_n / lo_d
            app_hi_b = ens_hi_raw - ens_hi_deb
            app_lo_b = ens_lo_raw - ens_lo_deb

            # ML-MOS v4 feature vector
            nbm_r = m_map.get("ncep_nbm_conus")
            gfs_r = m_map.get("gfs_seamless")
            nbm_hi = float(nbm_r["high_f"]) if nbm_r is not None else ens_hi_raw
            nbm_lo = float(nbm_r["low_f"]) if nbm_r is not None else ens_lo_raw
            gfs_hi = float(gfs_r["high_f"]) if gfs_r is not None else ens_hi_raw
            gfs_lo = float(gfs_r["low_f"]) if gfs_r is not None else ens_lo_raw
            # D-05 FIX: Match live ensemble.rs ±22°F clip and read real persisted sky/moisture/wind predictors!
            diff_hi = max(-22.0, min(22.0, nbm_hi - gfs_hi))
            diff_lo = max(-22.0, min(22.0, nbm_lo - gfs_lo))
            pop = float(nbm_r["precip_prob_pct"]) if (nbm_r is not None and nbm_r["precip_prob_pct"] >= 0) else 10.0
            pcp = float(nbm_r["precip_in"]) if nbm_r is not None else 0.0
            h_meta = m_map.get("heeler_ai")
            def _opt_col(row_obj, col_name, fallback_val):
                if row_obj is not None and col_name in row_obj and pd.notna(row_obj[col_name]):
                    return float(row_obj[col_name])
                return fallback_val
            cloud = _opt_col(h_meta, "cloud_cover_pct", 80.0 if pop >= 55 or pcp >= 0.1 else (45.0 if pop >= 25 else 20.0))
            rh = _opt_col(h_meta, "rh_mean_pct", 75.0 if pop >= 55 else 58.0)
            dew = _opt_col(h_meta, "dewpoint_mean_f", 0.5 * (ens_hi_raw + ens_lo_raw) - ((100.0 - rh) / 5.0) * 1.8)
            wind = _opt_col(h_meta, "wind_mean_mph", 8.0 if pop >= 45 else 6.0)
            lat, lon = HUB_COORDS.get(stn, (34.7465, -92.2896))
            elev_ft = dem.elevation_ft(lat, lon)
            cdi_ft = dem.cold_drainage_index_ft(lat, lon)
            doy = datetime.strptime(dt_str, "%Y-%m-%d").timetuple().tm_yday
            ang = 2.0 * math.pi * (doy / 365.25)
            diurnal = max(0.0, ens_hi_raw - ens_lo_raw)
            cc = max(0.0, 100.0 - cloud) / (wind + 2.0)
            x = np.array([[
                ens_hi_raw, ens_lo_raw, diurnal, abs(diff_hi), abs(diff_lo),
                diff_hi, diff_lo, dew, rh, wind, cloud, pcp, pop,
                math.sin(ang), math.cos(ang), lat, lon, elev_ft, cc,
                max(0.0, ens_hi_raw - dew), cdi_ft,
                cdi_ft * cc, ens_lo_raw - dew, wind * diurnal, max(0.0, 100.0 - cloud) * math.cos(ang),
            ]], dtype=np.float64)
            ls = 1.0 if ld <= 1 else (0.80 if ld == 2 else 0.60)
            ml_hi = float(eval_reg_model(v4["high_bias_model"], x)[0]) * ls
            ml_lo = float(eval_reg_model(v4["low_bias_model"], x)[0]) * ls

            new_hi = ens_hi_raw + combine_shift(app_hi_b, ml_hi)
            new_lo = min(new_hi, ens_lo_raw + combine_shift(app_lo_b, ml_lo))

            old_heeler = m_map.get("heeler_ai")
            nws_r = m_map.get("nws_official")
            replay_rows.append({
                "date": dt_str, "stn": stn, "lead": ld,
                "ah": ah, "al": al,
                "new_hi": new_hi, "new_lo": new_lo,
                "nbm_hi": nbm_hi, "nbm_lo": nbm_lo,
                "old_hi": float(old_heeler["high_f"]) if old_heeler is not None else np.nan,
                "old_lo": float(old_heeler["low_f"]) if old_heeler is not None else np.nan,
                "nws_hi": float(nws_r["high_f"]) if nws_r is not None else np.nan,
                "nws_lo": float(nws_r["low_f"]) if nws_r is not None else np.nan,
                "has_hist": len(hist) > 0,
            })

    rdf = pd.DataFrame(replay_rows)
    # Show both all days and post-warmup days (after Day 1 has historical bias!)
    for bucket_key, title, sub in [
        ("walk_forward_all", "ALL VERIFIED LIVE DAYS (Days 1-3)", rdf),
        ("walk_forward_warmed", "CAUSAL WARMED-UP DAYS (with prior obs)", rdf[rdf["has_hist"]]),
    ]:
        print(f"\n  -- {title} (n={len(sub)} station-lead-days) --")
        bucket_stats = {}
        for kname, lbl, ch, cl in [
            ("heeler_upgraded", "Upgraded Heeler (Tier 1+MLv4)*", "new_hi", "new_lo"),
            ("nbm_raw", "Raw Open-Meteo NBM 2.5km", "nbm_hi", "nbm_lo"),
            ("heeler_db", "Stored Heeler AI (DB)", "old_hi", "old_lo"),
            ("nws_official", "Official NWS", "nws_hi", "nws_lo"),
        ]:
            s = sub.dropna(subset=[ch, cl])
            if s.empty:
                continue
            hm = float(np.mean(np.abs(s[ch] - s["ah"])))
            lm = float(np.mean(np.abs(s[cl] - s["al"])))
            hb = float(np.mean(s[ch] - s["ah"]))
            lb = float(np.mean(s[cl] - s["al"]))
            w3 = 0.5 * (float(np.mean(np.abs(s[ch] - s["ah"]) <= 3.0)) + float(np.mean(np.abs(s[cl] - s["al"]) <= 3.0))) * 100.0
            bucket_stats[kname] = {
                "n": int(len(s)),
                "high_mae_f": round(hm, 2),
                "low_mae_f": round(lm, 2),
                "combined_mae_f": round(0.5 * (hm + lm), 2),
                "high_bias_f": round(hb, 2),
                "low_bias_f": round(lb, 2),
                "within_3f_pct": round(w3, 1),
            }
            print(f"  {lbl:32s} | Hi={hm:.2f} (b={hb:+.2f}) | Lo={lm:.2f} (b={lb:+.2f}) | Comb={0.5*(hm+lm):.2f}°F | <=3°F={w3:.1f}%")
        result[bucket_key] = bucket_stats
    if result["drift_alerts"]:
        print("\n  [DRIFT ALERTS]:", " | ".join(result["drift_alerts"]))
    else:
        print("\n  [DRIFT STATUS]: HEALTHY (no 7-day bias or MAE drift detected)")
    return result


def write_atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Heeler Weather Nightly Walk-Forward Accuracy Diagnostics")
    ap.add_argument("--json-out", default=str(DEFAULT_JSON_OUT), help="Write JSON diagnostics summary here")
    ap.add_argument("--no-json", action="store_true", help="Do not write JSON output")
    ap.add_argument("--skip-1yr", action="store_true", help="Skip 1-year holdout replay for quick live check")
    args = ap.parse_args()

    dem = OfflineDem(DEM_BIN)
    v3 = json.loads(V3_JSON.read_text()) if V3_JSON.exists() else {}
    v4 = json.loads(V4_JSON.read_text())

    holdout_1yr = {}
    if not args.skip_1yr and v3:
        holdout_1yr = benchmark_1yr_holdout(dem, v3, v4)
    live_res = benchmark_live_sqlite_replay(dem, v4)

    if not args.no_json and args.json_out:
        out_path = Path(args.json_out)
        report = {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "drift_alert" if live_res.get("drift_alerts") else "healthy",
            "holdout_1yr": holdout_1yr,
            "live": live_res,
        }
        write_atomic_json(out_path, report)

        # Append compact daily trend snapshot (keep latest 90 runs)
        hist_path = out_path.parent / "nightly_accuracy_history.jsonl"
        hist_row = {
            "ts_utc": report["generated_utc"],
            "status": report["status"],
            "stations": live_res.get("stations_evaluated", 0),
            "dates": live_res.get("date_range"),
            "heeler_wf_mae": (live_res.get("walk_forward_warmed", {}).get("heeler_upgraded") or {}).get("combined_mae_f"),
            "heeler_wf_w3": (live_res.get("walk_forward_warmed", {}).get("heeler_upgraded") or {}).get("within_3f_pct"),
            "nws_mae": (live_res.get("walk_forward_warmed", {}).get("nws_official") or {}).get("combined_mae_f"),
            "nbm_mae": (live_res.get("walk_forward_warmed", {}).get("nbm_raw") or {}).get("combined_mae_f"),
            "drift_count": len(live_res.get("drift_alerts") or []),
        }
        lines = []
        if hist_path.exists():
            lines = [ln for ln in hist_path.read_text().splitlines() if ln.strip()]
        lines.append(json.dumps(hist_row))
        lines = lines[-90:]
        tmp_h = hist_path.parent / f".{hist_path.name}.{os.getpid()}.tmp"
        tmp_h.write_text("\n".join(lines) + "\n")
        os.replace(tmp_h, hist_path)
        print(f"\n  Saved nightly diagnostics JSON -> {out_path}")


if __name__ == "__main__":
    main()
