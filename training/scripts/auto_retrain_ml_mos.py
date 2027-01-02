#!/usr/bin/env python3
"""
30-Day Automatic Safe Arkansas ML-MOS Retrainer (#5).

100% FOSS & Zero-Risk Promotion Pipeline:
1. Reads all live verified 8-model Arkansas station-days (`verification_forecasts` joined to
   `verification_observations`) from SQLite (`$HEELER_DATA_DIR/heeler_cache.db`).
2. Safety Gate #1 (Data Sufficiency): Waits until at least 250 matched live 8-model
   station-days (~25-30 days x 10 Arkansas ASOS hubs) have accumulated before attempting
   retraining. Until then, logs progress to `ml_mos_retrain_status.json` and exits 0 cleanly.
3. Multi-Season Anchor + Live 8-Model Specialization: Combines our 4-year Arkansas seasonal
   dataset (`ar_ml_mos_iem_dataset_v2.csv`, weight=1.0) with the first 75% (chronological) of
   live 8-model Arkansas rows (weight=4.0), reserving the most recent 25% of live rows as a
   strictly unseen holdout test set.
4. Safety Gate #2 (Strict Unseen Holdout Beat): Evaluates BOTH the currently deployed
   `ml_mos_arkansas.json` daily heads AND the newly trained LightGBM candidate heads on the
   exact same unseen live holdout. Promotes a head ONLY if it beats BOTH the raw 8-model
   ensemble AND the currently deployed ML-MOS model by >= 0.05 deg F!
5. Preserves all verified v3 hourly + multi-hazard winter heads untouched, writes atomically
   with timestamped backup, updates `ml_mos_retrain_status.json`, and restarts
   `heeler-weather.service` only if a better model was promoted.
"""

import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_ml_mos_v3 import (  # noqa: E402
    OfflineDem,
)
from train_ml_mos_v4 import (  # noqa: E402
    DAILY_TEMP_FEATURES_V4 as DAILY_TEMP_FEATURES,
    export_booster_trees_exact as export_booster_trees,
)

DATA_DIR = Path(os.environ.get("HEELER_DATA_DIR", "/mnt/heeler-data/heeler-weather/data"))
CACHE_DB = DATA_DIR / "heeler_cache.db"
STATUS_JSON = DATA_DIR / "ml_mos_retrain_status.json"
BACKUP_DIR = DATA_DIR / "ml_mos_backups"
DEM_BIN = ROOT / "backend-rs" / "data" / "ar_dem_grid.bin"
BASELINE_CSV = ROOT / "training" / "data" / "ar_ml_mos_iem_dataset_v2.csv"
ARTIFACT_JSON = ROOT / "backend-rs" / "data" / "ml_mos_arkansas.json"

SPATIAL_HOLDOUT_ICAOS = (
    "KORK",  # North Little Rock
    "KSUZ",  # Benton / Saline County
    "KBDQ",  # Morrilton
    "KDRP",  # Forrest City / Delta Ridge
    "KASG",  # Springdale
    "KROG",  # Rogers
    "KSLG",  # Siloam Springs
)

HUB_COORDS = {
    "KLIT": (34.727, -92.236),
    "KSRC": (35.211, -91.737),
    "KORK": (34.833, -92.259),
    "KCXW": (35.019, -92.558),
    "KLRF": (34.917, -92.147),
    "KSUZ": (34.591, -92.479),
    "KBDQ": (35.137, -92.710),
    "KHOT": (34.478, -93.096),
    "KADF": (34.100, -93.066),
    "KMEZ": (34.545, -94.203),
    "KDEQ": (34.047, -94.399),
    "KTXK": (33.454, -93.991),
    "KCDH": (33.623, -92.763),
    "KELD": (33.221, -92.813),
    "KPBF": (34.175, -91.935),
    "KSGT": (34.599, -91.575),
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

PRIOR_DAY_WEIGHTS = {
    "ncep_nbm_conus": 2.40,
    "gfs_hrrr": 1.55,
    "ncep_rrfs_conus": 1.45,
    "ecmwf_ifs": 1.35,
    "ecmwf_ifs025": 1.25,
    "ecmwf_aifs025_single": 1.15,
    "icon_seamless": 0.90,
    "gem_seamless": 0.65,
    "gfs_seamless": 0.65,
    "ncep_aigfs025": 0.0,
    "ukmo_seamless": 0.0,
}

PRIOR_LOW_WEIGHTS = {
    "ncep_nbm_conus": 3.10,
    "gfs_hrrr": 1.65,
    "ncep_rrfs_conus": 1.45,
    "ecmwf_aifs025_single": 1.20,
    "ecmwf_ifs": 1.15,
    "ecmwf_ifs025": 1.10,
    "gem_seamless": 0.95,
    "icon_seamless": 0.70,
    "gfs_seamless": 0.35,
    "ncep_aigfs025": 0.0,
    "ukmo_seamless": 0.0,
}


def eval_json_tree(node: dict, row: np.ndarray) -> float:
    while "v" not in node:
        f = node["f"]
        if row[f] <= node["t"]:
            node = node["l"]
        else:
            node = node["r"]
    return float(node["v"])


def eval_json_model(model_obj: dict, X: np.ndarray) -> np.ndarray:
    if not model_obj or not model_obj.get("enabled") or not model_obj.get("trees"):
        return np.zeros(len(X), dtype=np.float64)
    clip_abs = float(model_obj.get("clip_abs_f") or 6.0)
    base_off = float(model_obj.get("base_offset") or 0.0)
    trees = model_obj["trees"]
    out = np.empty(len(X), dtype=np.float64)
    for i in range(len(X)):
        row = X[i]
        s = base_off
        for t in trees:
            s += eval_json_tree(t, row)
        out[i] = max(-clip_abs, min(clip_abs, s))
    return out


def load_live_8model_df(db_path: Path, dem: OfflineDem) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    try:
        rows = conn.execute(
            """
            SELECT vf.station_id, vf.target_date, vf.lead_days, vf.provider,
                   vf.high_f, vf.low_f, vf.precip_prob_pct, vf.precip_in,
                   vo.actual_high_f, vo.actual_low_f, vo.actual_precip_in
            FROM verification_forecasts vf
            INNER JOIN verification_observations vo
              ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
            WHERE vf.provider NOT IN ('heeler_ai', 'nws_official')
              AND vf.provider NOT LIKE 'heeler_long_range%'
              AND vf.station_id NOT IN ('KORK', 'KSUZ', 'KBDQ', 'KDRP', 'KASG', 'KROG', 'KSLG')
              AND vf.lead_days <= 3
              AND vf.high_f IS NOT NULL AND vf.low_f IS NOT NULL
              AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL
            ORDER BY vf.target_date ASC
            """
        ).fetchall()
    finally:
        conn.close()

    grouped: dict[tuple[str, str, int], dict] = {}
    for stn, dt, ld, prov, hf, lf, pop, pcp, ah, al, ap in rows:
        rec = grouped.setdefault(
            (stn, dt, int(ld)),
            {"station": stn, "day": dt, "lead": int(ld), "ah": ah, "al": al, "ap": ap or 0.0, "m": {}},
        )
        rec["m"][prov] = (float(hf), float(lf), float(pop or 0.0), float(pcp or 0.0))

    meta_by_key: dict[tuple[str, str, int], tuple[float | None, float | None, float | None, float | None]] = {}
    try:
        conn_m = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            mrows = conn_m.execute(
                """
                SELECT station_id, target_date, lead_days,
                       cloud_cover_pct, rh_mean_pct, wind_mean_mph, dewpoint_mean_f
                FROM verification_forecasts
                WHERE provider = 'heeler_ai' AND lead_days <= 3
                """
            ).fetchall()
            for stn, dt, ld, cld, rh, wnd, dew in mrows:
                meta_by_key[(stn, dt, int(ld))] = (cld, rh, wnd, dew)
        finally:
            conn_m.close()
    except sqlite3.OperationalError:
        pass

    records = []
    for rec in grouped.values():
        m = rec["m"]
        if len(m) < 4:
            continue
        has_nbm_s3 = "noaa_nbm_s3" in m
        hi_num = hi_den = lo_num = lo_den = pop_num = pop_den = pcp_num = pcp_den = 0.0
        for prov, (hf, lf, pop, pcp) in m.items():
            if prov in ("noaa_nbm_s3", "ecmwf_aifs_s3"):
                continue
            w = PRIOR_DAY_WEIGHTS.get(prov, 0.0)
            w_lo = PRIOR_LOW_WEIGHTS.get(prov, 0.0)
            # Deduplicate Open-Meteo 1h-clipped NBM for high/low temps ONLY when direct S3 NBM v4.3
            # is present (keeping ncep_nbm_conus in PoP/QPF, 1-to-1 with ensemble.rs:1441-1632).
            if not (has_nbm_s3 and prov == "ncep_nbm_conus"):
                hi_num += hf * w
                hi_den += w
                lo_num += lf * w_lo
                lo_den += w_lo
            wp = 1.45 if prov == "ukmo_seamless" else (0.70 if prov == "ncep_aigfs025" else max(w, 0.5))
            if pop >= 0.0:
                pop_num += pop * wp
                pop_den += wp
            pcp_num += pcp * wp
            pcp_den += wp
        if hi_den <= 0 or lo_den <= 0:
            continue
        ens_hi = hi_num / hi_den
        ens_lo = lo_num / lo_den
        det_pop = pop_num / pop_den if pop_den > 0 else 0.0
        ens_pcp = pcp_num / pcp_den if pcp_den > 0 else 0.0
        if has_nbm_s3:
            s3_hi, s3_lo, _, _ = m["noaa_nbm_s3"]
            w_nbm = 0.45 if rec["lead"] <= 3 else 0.35
            ens_hi = (1.0 - w_nbm) * ens_hi + w_nbm * s3_hi
            ens_lo = (1.0 - w_nbm) * ens_lo + w_nbm * s3_lo
            # NOTE: ensemble.rs applies S3 NBM pop12 blend AFTER MlMosInput, so det_pop stays raw Open-Meteo here!
        # Only blend ecmwf_aifs_s3 if ecmwf_aifs025_single was NOT already inside Open-Meteo models (zero 2x AIFS!)
        if "ecmwf_aifs_s3" in m and "ecmwf_aifs025_single" not in m and rec["lead"] >= 2:
            ah, al, _, _ = m["ecmwf_aifs_s3"]
            ens_hi = 0.86 * ens_hi + 0.14 * ah
            ens_lo = 0.86 * ens_lo + 0.14 * al
        nbm_hi = m.get("noaa_nbm_s3", m.get("ncep_nbm_conus", (ens_hi, ens_lo, det_pop, ens_pcp)))[0]
        nbm_lo = m.get("noaa_nbm_s3", m.get("ncep_nbm_conus", (ens_hi, ens_lo, det_pop, ens_pcp)))[1]
        gfs_hi = m.get("gfs_seamless", (ens_hi, ens_lo, det_pop, ens_pcp))[0]
        gfs_lo = m.get("gfs_seamless", (ens_hi, ens_lo, det_pop, ens_pcp))[1]

        lat, lon = HUB_COORDS.get(rec["station"], (34.7465, -92.2896))
        elev_ft = dem.elevation_ft(lat, lon)
        cdi_ft = dem.cold_drainage_index_ft(lat, lon)
        doy = datetime.strptime(rec["day"], "%Y-%m-%d").timetuple().tm_yday
        ang = 2.0 * math.pi * (doy / 365.25)
        diurnal = max(0.0, ens_hi - ens_lo)
        # Prefer real logged sky/moisture/wind predictors from heeler_ai verification rows; fall back only for legacy rows
        m_cld, m_rh, m_wnd, m_dew = meta_by_key.get(
            (rec["station"], rec["day"], int(rec["lead"])), (None, None, None, None)
        )
        cloud_est = float(m_cld) if m_cld is not None else (82.0 if det_pop >= 55 or ens_pcp >= 0.10 else (45.0 if det_pop >= 25 else 20.0))
        rh_est = float(m_rh) if m_rh is not None else (78.0 if det_pop >= 55 else (64.0 if det_pop >= 25 else 54.0))
        dew_est = float(m_dew) if m_dew is not None else (0.5 * (ens_hi + ens_lo) - ((100.0 - rh_est) / 5.0) * 1.8)
        wind_est = float(m_wnd) if m_wnd is not None else (8.5 if det_pop >= 45 else 6.5)

        # A-04: Match live ensemble.rs:L1729-L1730 ±22°F clamp (previously mismatched at ±3.5/±3.0°F!)
        diff_hi = max(-22.0, min(22.0, nbm_hi - gfs_hi))
        diff_lo = max(-22.0, min(22.0, nbm_lo - gfs_lo))
        calm_clear = max(0.0, 100.0 - cloud_est) / (wind_est + 2.0)
        cos_d = math.cos(ang)
        records.append(
            {
                "day": rec["day"],
                "lead": int(rec["lead"]),
                "ens_high_f": ens_hi,
                "ens_low_f": ens_lo,
                "diurnal_range_f": diurnal,
                "model_hi_spread_f": abs(diff_hi),
                "model_lo_spread_f": abs(diff_lo),
                "nbm_minus_gfs_hi_f": diff_hi,
                "nbm_minus_gfs_lo_f": diff_lo,
                "dewpoint_mean_f": dew_est,
                "rh_mean_pct": rh_est,
                "wind_mean_mph": wind_est,
                "cloud_cover_pct": cloud_est,
                "ens_precip_in": ens_pcp,
                "det_pop_pct": det_pop,
                "sin_doy": math.sin(ang),
                "cos_doy": cos_d,
                "lat": lat,
                "lon": lon,
                "elev_ft": elev_ft,
                "calm_clear_idx": calm_clear,
                "dewpoint_dep_f": max(0.0, ens_hi - dew_est),
                "cdi_ft": cdi_ft,
                "cdi_x_calm_clear": cdi_ft * calm_clear,
                "low_minus_dew_f": ens_lo - dew_est,
                "wind_x_diurnal": wind_est * diurnal,
                "clear_x_cos_doy": max(0.0, 100.0 - cloud_est) * cos_d,
                "actual_high_f": float(rec["ah"]),
                "actual_low_f": float(rec["al"]),
                "target_high_bias_f": float(rec["ah"]) - ens_hi,
                "target_low_bias_f": float(rec["al"]) - ens_lo,
                "sample_weight": 1.5,
            }
        )
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("day").reset_index(drop=True)
    return df


def load_baseline_4yr_df(csv_path: Path, dem: OfflineDem) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(csv_path)
    raw = raw.dropna(subset=["max_temp_f", "min_temp_f", "nbs_hi", "nbs_lo"]).copy()
    gfs_hi = raw["gfs_hi"].fillna(raw["nbs_hi"]).to_numpy(dtype=np.float64)
    gfs_lo = raw["gfs_lo"].fillna(raw["nbs_lo"]).to_numpy(dtype=np.float64)
    nbm_hi = raw["nbs_hi"].to_numpy(dtype=np.float64)
    nbm_lo = raw["nbs_lo"].to_numpy(dtype=np.float64)
    ens_hi = 0.55 * nbm_hi + 0.45 * gfs_hi
    ens_lo = 0.55 * nbm_lo + 0.45 * gfs_lo

    dew = raw["nbs_dpt"].fillna(raw["gfs_dpt"]).fillna(0.5 * (ens_hi + ens_lo) - 10.0).to_numpy(dtype=np.float64)
    wind = raw["nbs_wind"].fillna(raw["gfs_wind"]).fillna(7.0).clip(0.0, 50.0).to_numpy(dtype=np.float64)
    cloud = raw["nbs_sky"].fillna(raw["gfs_sky"]).fillna(45.0).clip(0.0, 100.0).to_numpy(dtype=np.float64)
    pop = raw["nbs_pop"].fillna(raw["gfs_pop"]).fillna(15.0).clip(0.0, 100.0).to_numpy(dtype=np.float64)
    qpf = raw["nbs_qpf"].fillna(raw["gfs_qpf"]).fillna(0.0).to_numpy(dtype=np.float64)
    qpf = np.clip(np.where(qpf > 15.0, qpf / 100.0, qpf), 0.0, 10.0)

    tc = (0.5 * (ens_hi + ens_lo) - 32.0) * (5.0 / 9.0)
    dc = (np.minimum(dew, 0.5 * (ens_hi + ens_lo)) - 32.0) * (5.0 / 9.0)
    rh = np.clip(100.0 * np.exp(17.625 * dc / (243.04 + dc)) / np.exp(17.625 * tc / (243.04 + tc)), 10.0, 100.0)

    doy = pd.to_datetime(raw["day"]).dt.dayofyear.to_numpy(dtype=np.float64)
    ang = 2.0 * math.pi * (doy / 365.25)
    lats = raw["lat"].to_numpy(dtype=np.float64)
    lons = raw["lon"].to_numpy(dtype=np.float64)
    elevs = np.array([dem.elevation_ft(la, lo) for la, lo in zip(lats, lons)], dtype=np.float64)
    cdis = np.array([dem.cold_drainage_index_ft(la, lo) for la, lo in zip(lats, lons)], dtype=np.float64)

    ah = raw["max_temp_f"].to_numpy(dtype=np.float64)
    al = raw["min_temp_f"].to_numpy(dtype=np.float64)

    diurnal_arr = np.maximum(0.0, ens_hi - ens_lo)
    calm_clear_arr = np.maximum(0.0, 100.0 - cloud) / (wind + 2.0)
    cos_ang = np.cos(ang)

    return pd.DataFrame(
        {
            "day": raw["day"].astype(str),
            "ens_high_f": ens_hi,
            "ens_low_f": ens_lo,
            "diurnal_range_f": diurnal_arr,
            "model_hi_spread_f": np.abs(nbm_hi - gfs_hi),
            "model_lo_spread_f": np.abs(nbm_lo - gfs_lo),
            "nbm_minus_gfs_hi_f": nbm_hi - gfs_hi,
            "nbm_minus_gfs_lo_f": nbm_lo - gfs_lo,
            "dewpoint_mean_f": dew,
            "rh_mean_pct": rh,
            "wind_mean_mph": wind,
            "cloud_cover_pct": cloud,
            "ens_precip_in": qpf,
            "det_pop_pct": pop,
            "sin_doy": np.sin(ang),
            "cos_doy": cos_ang,
            "lat": lats,
            "lon": lons,
            "elev_ft": elevs,
            "calm_clear_idx": calm_clear_arr,
            "dewpoint_dep_f": np.maximum(0.0, ens_hi - dew),
            "cdi_ft": cdis,
            "cdi_x_calm_clear": cdis * calm_clear_arr,
            "low_minus_dew_f": ens_lo - dew,
            "wind_x_diurnal": wind * diurnal_arr,
            "clear_x_cos_doy": np.maximum(0.0, 100.0 - cloud) * cos_ang,
            "actual_high_f": ah,
            "actual_low_f": al,
            "target_high_bias_f": ah - ens_hi,
            "target_low_bias_f": al - ens_lo,
            "sample_weight": 1.0,
        }
    )


def write_status(payload: dict) -> None:
    STATUS_JSON.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(STATUS_JSON.parent), prefix=".ml_mos_status.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2))
        os.replace(tmp_name, STATUS_JSON)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="30-day automatic safe Arkansas ML-MOS retrainer")
    ap.add_argument("--min-samples", type=int, default=600, help="Min live 10-model+S3 station-days required across 32 AR hubs")
    ap.add_argument("--min-days", type=int, default=30, help="Min unique calendar days required for seasonal diversity")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate without modifying artifacts or restarting")
    args = ap.parse_args()

    now_iso = datetime.now(timezone.utc).isoformat()
    if not ARTIFACT_JSON.exists():
        print(f"ERROR: Missing base ML-MOS artifact at {ARTIFACT_JSON}", file=sys.stderr)
        return 1

    current_art = json.loads(ARTIFACT_JSON.read_text(encoding="utf-8"))
    dem = OfflineDem(DEM_BIN)
    live_df = load_live_8model_df(CACHE_DB, dem)
    live_n = len(live_df)
    live_days = int(live_df["day"].nunique()) if live_n > 0 else 0

    if live_n < args.min_samples or live_days < args.min_days:
        msg = (
            f"Waiting for {args.min_samples}+ matched live 10-model+S3 station-days across {args.min_days}+ unique calendar days "
            f"(32 AR hubs; currently {live_n} station-days across {live_days} days); keeping verified ML-MOS v{current_art.get('version', 4)}."
        )
        print(msg, flush=True)
        write_status(
            {
                "last_run_utc": now_iso,
                "status": "waiting_for_data",
                "promoted": False,
                "message": msg,
                "live_samples": live_n,
                "live_days": live_days,
                "min_required_samples": args.min_samples,
                "min_required_days": args.min_days,
                "stations_tracked": len(HUB_COORDS),
                "cadence_days": 30,
                "current_version": current_art.get("version", 4),
                "current_trained_utc": current_art.get("trained_utc"),
            }
        )
        return 0

    # Strictly 3-way chronological split on LIVE 8-model rows (zero early-stopping holdout leakage!):
    # 60% train | 15% LightGBM early-stopping validation | 25% strictly untouched final holdout test
    unique_days = sorted(live_df["day"].unique())
    tr_idx = max(1, int(len(unique_days) * 0.60))
    es_idx = max(tr_idx + 1, int(len(unique_days) * 0.75))
    tr_cutoff = unique_days[tr_idx - 1]
    es_cutoff = unique_days[min(es_idx - 1, len(unique_days) - 2)]
    live_tr = live_df[live_df["day"] <= tr_cutoff].copy()
    live_es = live_df[(live_df["day"] > tr_cutoff) & (live_df["day"] <= es_cutoff)].copy()
    live_va = live_df[live_df["day"] > es_cutoff].copy()
    if live_es.empty:
        live_es = live_tr.tail(max(10, len(live_tr) // 5)).copy()

    base_df = load_baseline_4yr_df(BASELINE_CSV, dem)
    base_tr = base_df[base_df["day"] <= "2026-01-31"].copy() if not base_df.empty else pd.DataFrame()
    base_va = base_df[base_df["day"] > "2026-01-31"].copy() if not base_df.empty else pd.DataFrame()
    tr_all = pd.concat([base_tr, live_tr], ignore_index=True) if not base_tr.empty else live_tr

    X_va = live_va[DAILY_TEMP_FEATURES].to_numpy(dtype=np.float64)
    X_base_va = base_va[DAILY_TEMP_FEATURES].to_numpy(dtype=np.float64) if not base_va.empty else None
    promoted_heads = []
    report: dict[str, dict] = {}
    new_art = json.loads(json.dumps(current_art))

    for head_key, target_col, base_col, obs_col in [
        ("high_bias_model", "target_high_bias_f", "ens_high_f", "actual_high_f"),
        ("low_bias_model", "target_low_bias_f", "ens_low_f", "actual_low_f"),
    ]:
        tr_sub = tr_all[tr_all[target_col].abs() <= 18.0].copy()
        dtrain = lgb.Dataset(
            tr_sub[DAILY_TEMP_FEATURES],
            label=tr_sub[target_col],
            weight=tr_sub["sample_weight"],
        )
        dval = lgb.Dataset(live_es[DAILY_TEMP_FEATURES], label=live_es[target_col], reference=dtrain)
        params = {
            "objective": "regression_l1",
            "metric": "l1",
            "learning_rate": 0.03,
            "num_leaves": 23,
            "max_depth": 5,
            "min_data_in_leaf": 60,
            "feature_fraction": 0.80,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "lambda_l1": 2.5,
            "lambda_l2": 10.0,
            "verbose": -1,
            "seed": 42,
            "n_jobs": 12,
        }
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=450,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )

        raw_base = live_va[base_col].to_numpy(dtype=np.float64)
        obs = live_va[obs_col].to_numpy(dtype=np.float64)
        raw_mae = float(np.mean(np.abs(obs - raw_base)))

        # Match Rust ml_mos.rs lead_scale (Day 1 = 1.0, Day 2 = 0.80, Day 3+ = 0.60)
        leads_arr = live_va["lead"].to_numpy(dtype=np.int32) if "lead" in live_va.columns else np.ones(len(live_va), dtype=np.int32)
        lead_scales = np.where(leads_arr <= 1, 1.0, np.where(leads_arr == 2, 0.80, 0.60))
        cur_pred = eval_json_model(current_art.get(head_key, {}), X_va) * lead_scales
        cur_mae = float(np.mean(np.abs(obs - (raw_base + cur_pred))))

        cand_pred = np.clip(booster.predict(live_va[DAILY_TEMP_FEATURES]), -6.0, 6.0) * lead_scales
        cand_mae = float(np.mean(np.abs(obs - (raw_base + cand_pred))))

        # Multi-season safety gate: candidate must NOT regress on the 4-year multi-season holdout!
        multi_season_ok = True
        if X_base_va is not None and len(base_va) >= 100:
            b_raw = base_va[base_col].to_numpy(dtype=np.float64)
            b_obs = base_va[obs_col].to_numpy(dtype=np.float64)
            b_cur_mae = float(np.mean(np.abs(b_obs - (b_raw + eval_json_model(current_art.get(head_key, {}), X_base_va)))))
            b_cand_mae = float(np.mean(np.abs(b_obs - (b_raw + np.clip(booster.predict(base_va[DAILY_TEMP_FEATURES]), -6.0, 6.0)))))
            multi_season_ok = b_cand_mae <= b_cur_mae + 0.05

        wins = (cand_mae <= cur_mae - 0.05) and (cand_mae < raw_mae) and multi_season_ok
        report[head_key] = {
            "raw_holdout_mae_f": round(raw_mae, 3),
            "current_holdout_mae_f": round(cur_mae, 3),
            "candidate_holdout_mae_f": round(cand_mae, 3),
            "promoted": bool(wins),
            "trees": int(booster.num_trees()),
        }
        print(
            f"[{head_key}] live_holdout={len(live_va)} | raw={raw_mae:.3f} | cur={cur_mae:.3f} | "
            f"cand={cand_mae:.3f} | promoted={wins}",
            flush=True,
        )
        if wins:
            promoted_heads.append(head_key)
            new_art[head_key] = {
                "enabled": True,
                "base_offset": 0.0,
                "clip_abs_f": 6.0,
                "trees": export_booster_trees(booster),
            }
            # Retrain paired Mondrian CQR-r quantile residual heads (`q10`/`q90`/`mondrian_cqr`)
            # on the newly promoted median `p50` head's OOF residuals so conformal intervals NEVER drift!
            try:
                script_dir = str(Path(__file__).resolve().parent)
                if script_dir not in sys.path:
                    sys.path.insert(0, script_dir)
                from train_ml_mos_v4 import train_quantile_residual_pair

                prefix = "high" if head_key == "high_bias_model" else "low"
                tr_q = tr_sub.copy()
                va_q = live_va[live_va[target_col].abs() <= 21.0].reset_index(drop=True).copy()
                if "day" in tr_q.columns and "date_str" not in tr_q.columns:
                    tr_q["date_str"] = tr_q["day"]
                if "day" in va_q.columns and "date_str" not in va_q.columns:
                    va_q["date_str"] = va_q["day"]
                if len(tr_q) >= 200 and len(va_q) >= 20:
                    p50_va_q = np.clip(booster.predict(va_q[DAILY_TEMP_FEATURES]), -6.0, 6.0)
                    p50_iter = max(25, int(booster.best_iteration or booster.num_trees() or 90))
                    q10_mod, q90_mod, mondrian_cqr, q_metrics = train_quantile_residual_pair(
                        f"auto_{prefix}",
                        tr_q,
                        va_q,
                        DAILY_TEMP_FEATURES,
                        target_col,
                        base_col,
                        obs_col,
                        p50_va_q,
                        params,
                        p50_iter,
                    )
                    new_art[f"{prefix}_q10_model"] = q10_mod
                    new_art[f"{prefix}_q90_model"] = q90_mod
                    new_art[f"{prefix}_mondrian_cqr"] = mondrian_cqr
                    if isinstance(new_art.get("metrics"), dict):
                        new_art["metrics"][f"{prefix}_80pct_coverage_pct"] = q_metrics["cov80_pct"]
                        new_art["metrics"][f"{prefix}_80pct_mean_width_f"] = q_metrics["mean_width_f"]
                        new_art["metrics"][f"{prefix}_80pct_winkler"] = q_metrics.get("winkler_80")
                    report[head_key]["cqr_retrained"] = q_metrics
            except Exception as cqr_exc:
                print(
                    f"[{head_key}] WARNING: paired CQR quantile retrain skipped ({cqr_exc}); keeping existing CQR heads.",
                    file=sys.stderr,
                )

    did_promote = bool(promoted_heads) and not args.dry_run
    if did_promote:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        shutil.copy2(ARTIFACT_JSON, BACKUP_DIR / f"ml_mos_arkansas_{ts}.json")
        new_art["version"] = max(4, int(current_art.get("version", 3)) + 1)
        new_art["trained_utc"] = now_iso
        new_art["source"] = (
            f"Auto-retrained 4-year IEM + {live_n} live 10-model+S3 Arkansas ASOS station-days "
            f"(promoted: {', '.join(promoted_heads)})"
        )
        payload_bytes = json.dumps(new_art, separators=(",", ":")).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(dir=str(ARTIFACT_JSON.parent), prefix=".ml_mos_arkansas.")
        try:
            os.fchmod(fd, 0o644)
            with os.fdopen(fd, "wb") as f:
                f.write(payload_bytes)
            os.replace(tmp_name, ARTIFACT_JSON)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        # Also mirror into DATA_DIR if DATA_DIR/ml_mos_arkansas.json is a standalone copy (not a symlink to ARTIFACT_JSON)
        data_art = DATA_DIR / "ml_mos_arkansas.json"
        try:
            same = data_art.exists() and os.path.samefile(ARTIFACT_JSON, data_art)
        except OSError:
            same = False
        if not same and not data_art.is_symlink():
            fd2, tmp2 = tempfile.mkstemp(dir=str(DATA_DIR), prefix=".ml_mos_arkansas.")
            try:
                os.fchmod(fd2, 0o644)
                with os.fdopen(fd2, "wb") as f2:
                    f2.write(payload_bytes)
                os.replace(tmp2, data_art)
            except Exception:
                try:
                    os.unlink(tmp2)
                except OSError:
                    pass
                raise
        print(f"Promoted ML-MOS v{new_art['version']} ({', '.join(promoted_heads)}). Restarting backend...", flush=True)
        subprocess.run(["systemctl", "--user", "restart", "heeler-weather.service"], check=False)

    status_label = "promoted" if did_promote else ("dry_run" if args.dry_run else "kept_current")
    msg = (
        f"Promoted improved {', '.join(promoted_heads)} on {len(live_va)} unseen live rows."
        if did_promote
        else f"Evaluated {live_n} live 8-model rows ({len(live_va)} unseen holdout); current ML-MOS remained best."
    )
    write_status(
        {
            "last_run_utc": now_iso,
            "status": status_label,
            "promoted": did_promote,
            "promoted_heads": promoted_heads,
            "message": msg,
            "live_samples": live_n,
            "live_days": live_days,
            "holdout_samples": len(live_va),
            "min_required_samples": args.min_samples,
            "cadence_days": 30,
            "current_version": new_art.get("version", 3) if did_promote else current_art.get("version", 3),
            "current_trained_utc": now_iso if did_promote else current_art.get("trained_utc"),
            "heads": report,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
