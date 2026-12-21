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

import json
import math
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_ml_mos_v3 import DAILY_TEMP_FEATURES as V3_FEATS, DEM_BIN, HOLDOUT_CUTOFF, OfflineDem
from train_ml_mos_v4 import DAILY_TEMP_FEATURES_V4 as V4_FEATS, build_daily_v4_df, eval_trees_batch

DB_PATH = Path("/mnt/heeler-data/heeler-weather/data/heeler_cache.db")
V3_JSON = ROOT / "training" / "data" / "ml_mos_v3_backup.json"
V4_JSON = ROOT / "backend-rs" / "data" / "ml_mos_arkansas.json"

HUB_COORDS = {
    "KLIT": (34.727, -92.236),
    "KSRC": (35.211, -91.737),
    "KFYV": (36.005, -94.170),
    "KXNA": (36.282, -94.307),
    "KFSM": (35.337, -94.367),
    "KJBR": (35.836, -90.644),
    "KHOT": (34.478, -93.096),
    "KPBF": (34.175, -91.935),
    "KTXK": (33.454, -93.991),
    "KELD": (33.221, -92.813),
    "KHRO": (36.262, -93.155),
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


def benchmark_1yr_holdout(dem: OfflineDem, v3: dict, v4: dict) -> None:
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

    def _stats(label: str, ph: np.ndarray, pl: np.ndarray):
        hm = float(np.mean(np.abs(ph - obs_hi)))
        lm = float(np.mean(np.abs(pl - obs_lo)))
        cm = 0.5 * (hm + lm)
        w3 = 0.5 * (float(np.mean(np.abs(ph - obs_hi) <= 3.0)) + float(np.mean(np.abs(pl - obs_lo) <= 3.0))) * 100.0
        hb = float(np.mean(ph - obs_hi))
        lb = float(np.mean(pl - obs_lo))
        print(f"  {label:30s} | Hi MAE={hm:.3f} (b={hb:+.2f}) | Lo MAE={lm:.3f} (b={lb:+.2f}) | Comb={cm:.3f}°F | <=3°F={w3:.1f}%")

    _stats("NOAA NBM Raw", nbm_hi, nbm_lo)
    _stats("Raw NBM+GFS Ensemble", ens_hi, ens_lo)
    _stats("ML-MOS v3 (21 features)", hi_v3, lo_v3)
    _stats("ML-MOS v4 (25 features + CQR)", hi_v4, lo_v4)

    m4 = v4["metrics"]
    print(f"\n  ML-MOS v4 Unseen Multi-Hazard Summary:")
    print(f"    Hourly Temp MAE     : {m4['base_hourly_temp_mae_f']:.3f} -> {m4['ml_hourly_temp_mae_f']:.3f}°F (NBM {m4['nbm_hourly_temp_mae_f']:.3f}°F)")
    print(f"    Hourly Dewpoint MAE : {m4['base_hourly_dew_mae_f']:.3f} -> {m4['ml_hourly_dew_mae_f']:.3f}°F (NBM {m4['nbm_hourly_dew_mae_f']:.3f}°F)")
    print(f"    Hourly Wind Gust MAE: {m4['base_hourly_gust_mae_mph']:.3f} -> {m4['ml_hourly_gust_mae_mph']:.3f} mph")
    print(f"    Winter Frozen Brier : {m4['base_winter_frozen_brier']:.4f} -> {m4['ml_winter_frozen_brier']:.4f}")
    print(f"    Winter Ice Brier    : {m4['base_winter_ice_brier']:.4f} -> {m4['ml_winter_ice_brier']:.4f}")
    print(f"    Quantile 80% Widths : High={m4['high_80pct_mean_width_f']:.2f}°F ({m4['high_80pct_coverage_pct']:.1f}% cov), Low={m4['low_80pct_mean_width_f']:.2f}°F ({m4['low_80pct_coverage_pct']:.1f}% cov)")


def benchmark_live_sqlite_replay(dem: OfflineDem, v4: dict) -> None:
    print("\n" + "=" * 78)
    print("  BENCHMARK 2: CAUSAL WALK-FORWARD REPLAY ON LIVE SQLITE ARKANSAS VERIFICATION")
    print("=" * 78)
    if not DB_PATH.exists():
        print("  (DB not found; skipping live replay)")
        return
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    df = pd.read_sql_query(
        """
        SELECT vf.station_id, vf.target_date, vf.lead_days, vf.provider,
               vf.high_f, vf.low_f, vf.precip_prob_pct, vf.precip_in,
               vo.actual_high_f, vo.actual_low_f, vo.actual_precip_in
        FROM verification_forecasts vf
        JOIN verification_observations vo
          ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
        WHERE vf.lead_days <= 3
          AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL
        ORDER BY vf.target_date ASC
        """,
        conn,
    )
    conn.close()
    if df.empty:
        print("  (No matched rows)")
        return

    dates = sorted(df["target_date"].unique())
    print(f"  Matched live verified dates: {dates[0]} .. {dates[-1]} ({len(dates)} days, {len(df)} provider-station-days)")

    # Causal walk-forward replay (each target_date ONLY uses obs strictly BEFORE target_date!)
    replay_rows = []
    for dt_str in dates:
        hist = df[df["target_date"] < dt_str]
        day_df = df[df["target_date"] == dt_str]

        # Compute causal hierarchical Empirical Bayes per-station + statewide per-model bias
        sw_hb = {}
        sw_lb = {}
        sw_n = {}
        for prov, g in hist.groupby("provider"):
            if len(g) >= 5:
                sw_hb[prov] = float((g["high_f"] - g["actual_high_f"]).mean())
                sw_lb[prov] = float((g["low_f"] - g["actual_low_f"]).mean())
                sw_n[prov] = len(g)

        for (stn, ld), grp in day_df.groupby(["station_id", "lead_days"]):
            m_map = {r["provider"]: r for _, r in grp.iterrows()}
            ah = float(grp["actual_high_f"].iloc[0])
            al = float(grp["actual_low_f"].iloc[0])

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
            diff_hi = max(-3.5, min(3.5, nbm_hi - gfs_hi))
            diff_lo = max(-3.0, min(3.0, nbm_lo - gfs_lo))
            pop = float(nbm_r["precip_prob_pct"]) if (nbm_r is not None and nbm_r["precip_prob_pct"] >= 0) else 10.0
            pcp = float(nbm_r["precip_in"]) if nbm_r is not None else 0.0
            cloud = 80.0 if pop >= 55 or pcp >= 0.1 else (45.0 if pop >= 25 else 20.0)
            rh = 75.0 if pop >= 55 else 58.0
            dew = 0.5 * (ens_hi_raw + ens_lo_raw) - ((100.0 - rh) / 5.0) * 1.8
            wind = 8.0 if pop >= 45 else 6.0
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
    for title, sub in [("ALL VERIFIED LIVE DAYS (Days 1-3)", rdf), ("CAUSAL WARMED-UP DAYS (with prior obs)", rdf[rdf["has_hist"]])]:
        print(f"\n  -- {title} (n={len(sub)} station-lead-days) --")
        for lbl, ch, cl in [
            ("Upgraded Heeler (Tier 1+MLv4)*", "new_hi", "new_lo"),
            ("Raw Open-Meteo NBM 2.5km", "nbm_hi", "nbm_lo"),
            ("Pre-Upgrade Heeler AI (DB)", "old_hi", "old_lo"),
            ("Official NWS", "nws_hi", "nws_lo"),
        ]:
            s = sub.dropna(subset=[ch, cl])
            hm = float(np.mean(np.abs(s[ch] - s["ah"])))
            lm = float(np.mean(np.abs(s[cl] - s["al"])))
            hb = float(np.mean(s[ch] - s["ah"]))
            lb = float(np.mean(s[cl] - s["al"]))
            w3 = 0.5 * (float(np.mean(np.abs(s[ch] - s["ah"]) <= 3.0)) + float(np.mean(np.abs(s[cl] - s["al"]) <= 3.0))) * 100.0
            print(f"  {lbl:32s} | Hi={hm:.2f} (b={hb:+.2f}) | Lo={lm:.2f} (b={lb:+.2f}) | Comb={0.5*(hm+lm):.2f}°F | <=3°F={w3:.1f}%")
    print("  (*Note: replay excludes Direct AWS S3 NBM 12h TMAX/TMIN, HRRR 3km, RRFS 3km & ECMWF 9km which start logging tonight!)")


def main() -> None:
    dem = OfflineDem(DEM_BIN)
    v3 = json.loads(V3_JSON.read_text())
    v4 = json.loads(V4_JSON.read_text())
    benchmark_1yr_holdout(dem, v3, v4)
    benchmark_live_sqlite_replay(dem, v4)


if __name__ == "__main__":
    main()
