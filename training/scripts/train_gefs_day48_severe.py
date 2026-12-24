#!/usr/bin/env python3
"""
Heeler Weather Network — True Operational GEFS Days 4–8 Severe Weather ML Trainer
(Hill, Schumacher & Jirak 2023 WAF; Clark, Hoogewind, Hill et al. 2025 WAF).

100% FOSS / ZERO-QUOTA Open-Data:
  - Predictors: Real 4-year operational NOAA GEFS v12 (`s3://noaa-gefs-pds`, 2022–2025)
    ensemble MEAN (`geavg`) AND ensemble SPREAD (`gespr`) at exact Day 4–7 forecast leads
    (`f096`, `f120`, `f144`, `f168` valid at 00Z D+1 peak convective hour) WITH ~180 km
    spatial neighborhood smoothing (`±1.5° lat / ±2.0° lon`) to solve the Days 4–8
    double-penalty synoptic phase-displacement problem!
  - Ground Truth: Official NOAA SPC WCM verified Arkansas severe reports (25-mile radius,
    plus MRMS 24h MESH >= 32 mm when cached from Severe ML v4).

Strict Chronological Split (ZERO leakage!):
  - Train       : 2022-01-01 .. 2023-12-31 (~125,560 station-lead-days)
  - Val / Calib : 2024-01-01 .. 2024-12-31 (early stop + Platt calibration)
  - UNSEEN TEST : 2025-01-01 .. 2025-12-31 (strictly held out!)

Exports bit-exact IEEE-754 LightGBM trees to `backend-rs/data/gefs_day48_severe_ml.json`,
matching `backend/gefs_d48_worker.py` 1-to-1 at runtime (ZERO train-serve domain shift!).
"""

from __future__ import annotations

import calendar
import concurrent.futures
import json
import math
import os
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eccodes
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from ar_hubs import AR_HUBS, http_get_range, make_session
from train_severe_ml_arkansas import (
    AR_IN_STATE_INDICES,
    CACHE_DIR,
    MIRROR_DATA_DIR,
    MS_TO_KT,
    URBAN_METRO_HUBS,
    YEARS,
    best_csi,
    download_spc_wcm_reports,
    eval_trees_raw,
    export_tree_exact,
    fit_platt_calibration,
    haversine_mi,
)

GEFS_S3_BASE = "https://noaa-gefs-pds.s3.amazonaws.com"
GEFS_MONTH_DIR = CACHE_DIR / "gefs_d48_months"
GEFS_DS_PQ = CACHE_DIR / "ar_gefs_d48_dataset_2022_2025.parquet"
OUT_GEFS_JSON = ROOT / "backend-rs" / "data" / "gefs_day48_severe_ml.json"

AR_CITY_META = [AR_HUBS[i] for i in AR_IN_STATE_INDICES]

# Exact 21-feature CSU GEFS-MLP-inspired vector (ZERO lat/lon for population-bias immunity!)
GEFS_D48_FEATURES: List[str] = [
    "lead_days",
    "cape_pt",
    "cape_nb_max",
    "cape_nb_mean",
    "cape_spread",
    "dpt_f_pt",
    "dpt_f_nb_max",
    "apcp_6h_in_nb_max",
    "shear06_kt_pt",
    "shear06_kt_nb_max",
    "shear03_kt_pt",
    "shear03_kt_nb_max",
    "llj850_kt_nb_max",
    "lapse_700_500_nb_max",
    "hgt500_dam_pt",
    "hgt500_spread_m",
    "u500_spread_kt",
    "u850_spread_kt",
    "t2m_spread_f",
    "sin_doy",
    "cos_doy",
]

LEAD_DAYS = (4, 5, 6, 7, 8)

# Regular lat-lon 0.50° grid (361 x 720, lat 90..-90, lon 0..359.5) and 0.25° grid (721 x 1440)
def _decode_regular_grid_full(blob: bytes) -> Optional[np.ndarray]:
    gid = None
    tpath = None
    try:
        if hasattr(eccodes, "codes_new_from_message"):
            gid = eccodes.codes_new_from_message(blob)
        else:
            with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
                tf.write(blob)
                tpath = tf.name
            with open(tpath, "rb") as gf:
                gid = eccodes.codes_grib_new_from_file(gf)
        if gid is None:
            return None
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32).reshape((nj, ni))
        # Ensure north-to-south orientation (row 0 = 90°N)
        lat_first = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
        if lat_first < 0.0:
            vals = vals[::-1, :]
        return vals
    except Exception:
        return None
    finally:
        if gid is not None:
            try:
                eccodes.codes_release(gid)
            except Exception:
                pass
        if tpath:
            try:
                os.unlink(tpath)
            except OSError:
                pass


def _parse_gefs_idx(text: str, wanted: Dict[str, Tuple[str, str]]) -> Dict[str, Tuple[int, Optional[int]]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    parsed = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) < 6:
            continue
        try:
            off = int(parts[1])
        except ValueError:
            continue
        parsed.append((off, parts[3], parts[4]))
    out: Dict[str, Tuple[int, Optional[int]]] = {}
    for i, (off, var, lvl) in enumerate(parsed):
        end_off = parsed[i + 1][0] - 1 if i + 1 < len(parsed) else None
        for k, (wv, wl) in wanted.items():
            if k not in out and var == wv and lvl == wl:
                out[k] = (off, end_off)
    return out


AP5_MEAN_WANTED = {
    "hgt500": ("HGT", "500 mb"),
    "t500": ("TMP", "500 mb"),
    "u500": ("UGRD", "500 mb"),
    "v500": ("VGRD", "500 mb"),
    "t700": ("TMP", "700 mb"),
    "u700": ("UGRD", "700 mb"),
    "v700": ("VGRD", "700 mb"),
    "u850": ("UGRD", "850 mb"),
    "v850": ("VGRD", "850 mb"),
    "cape": ("CAPE", "180-0 mb above ground"),
}
AP5_SPR_WANTED = {
    "hgt500_s": ("HGT", "500 mb"),
    "u500_s": ("UGRD", "500 mb"),
    "u850_s": ("UGRD", "850 mb"),
    "t2m_s": ("TMP", "2 m above ground"),
    "cape_s": ("CAPE", "180-0 mb above ground"),
}
SP25_MEAN_WANTED = {
    "dpt2m": ("DPT", "2 m above ground"),
    "u10": ("UGRD", "10 m above ground"),
    "v10": ("VGRD", "10 m above ground"),
    "apcp": ("APCP", "surface"),
}


def extract_gefs_slice_features(
    fields_050: Dict[str, np.ndarray],
    fields_025: Dict[str, np.ndarray],
    lead_day: int,
    doy: int,
) -> List[Dict[str, float]]:
    """Extracts the exact 21 point + ~180 km neighborhood + ensemble-spread features across all 43 AR cities."""
    # Crop Arkansas + 250 km buffer on 0.50° grid (lat 30..40°N -> rows 100..120; lon 262..274°E -> cols 524..548)
    # and on 0.25° grid (lat 30..40°N -> rows 200..240; lon 262..274°E -> cols 1048..1096)
    def _crop(arr: Optional[np.ndarray], step_deg: float) -> Optional[np.ndarray]:
        if arr is None:
            return None
        r0 = int(round((90.0 - 40.0) / step_deg))
        r1 = int(round((90.0 - 30.0) / step_deg)) + 1
        c0 = int(round(262.0 / step_deg))
        c1 = int(round(274.0 / step_deg)) + 1
        return arr[r0:r1, c0:c1].astype(np.float32)

    # 0.50° regional grids [21 x 25]: lat[r] = 40.0 - 0.5*r, lon[c] = -98.0 + 0.5*c
    cape = np.maximum(0.0, _crop(fields_050.get("cape"), 0.5) if "cape" in fields_050 else np.zeros((21, 25), dtype=np.float32))
    cape_s = np.maximum(0.0, _crop(fields_050.get("cape_s"), 0.5) if "cape_s" in fields_050 else np.zeros((21, 25), dtype=np.float32))
    hgt500 = _crop(fields_050.get("hgt500"), 0.5)
    hgt500_s = _crop(fields_050.get("hgt500_s"), 0.5)
    u500 = _crop(fields_050.get("u500"), 0.5)
    v500 = _crop(fields_050.get("v500"), 0.5)
    u700 = _crop(fields_050.get("u700"), 0.5)
    v700 = _crop(fields_050.get("v700"), 0.5)
    u850 = _crop(fields_050.get("u850"), 0.5)
    v850 = _crop(fields_050.get("v850"), 0.5)
    t500 = _crop(fields_050.get("t500"), 0.5)
    t700 = _crop(fields_050.get("t700"), 0.5)
    u500_s = _crop(fields_050.get("u500_s"), 0.5)
    u850_s = _crop(fields_050.get("u850_s"), 0.5)
    t2m_s = _crop(fields_050.get("t2m_s"), 0.5)

    # 0.25° regional grids [41 x 49] -> subsample [::2, ::2] onto exact same 0.50° [21 x 25] grid for vectorized vector shear!
    dpt2m_q = _crop(fields_025.get("dpt2m"), 0.25)
    u10_q = _crop(fields_025.get("u10"), 0.25)
    v10_q = _crop(fields_025.get("v10"), 0.25)
    apcp_q = _crop(fields_025.get("apcp"), 0.25)

    if hgt500 is None or u500 is None or v500 is None or dpt2m_q is None or u10_q is None or v10_q is None:
        return []

    dpt_f = (dpt2m_q[::2, ::2] - 273.15) * 9.0 / 5.0 + 32.0
    u10 = u10_q[::2, ::2]
    v10 = v10_q[::2, ::2]
    apcp_in = np.maximum(0.0, apcp_q[::2, ::2] / 25.4) if apcp_q is not None else np.zeros((21, 25), dtype=np.float32)

    sh06_kt = np.hypot(u500 - u10, v500 - v10) * MS_TO_KT
    sh03_kt = np.hypot(u700 - u10, v700 - v10) * MS_TO_KT if (u700 is not None and v700 is not None) else (sh06_kt * 0.68)
    llj850_kt = np.hypot(u850, v850) * MS_TO_KT if (u850 is not None and v850 is not None) else np.zeros_like(sh06_kt)
    lapse75 = np.clip((t700 - t500) / 2.65, 3.0, 10.5) if (t700 is not None and t500 is not None) else np.full_like(sh06_kt, 6.0)
    hgt500_dam = hgt500 / 10.0
    hgt500_spr_m = np.maximum(0.0, hgt500_s) if hgt500_s is not None else np.zeros_like(sh06_kt)
    u500_spr_kt = np.maximum(0.0, u500_s * MS_TO_KT) if u500_s is not None else np.zeros_like(sh06_kt)
    u850_spr_kt = np.maximum(0.0, u850_s * MS_TO_KT) if u850_s is not None else np.zeros_like(sh06_kt)
    t2m_spr_f = np.maximum(0.0, t2m_s * 1.8) if t2m_s is not None else np.zeros_like(sh06_kt)

    ang = 2.0 * math.pi * (float(doy) / 365.25)
    sin_doy, cos_doy = math.sin(ang), math.cos(ang)

    rows: List[Dict[str, float]] = []
    # ±3 cells at 0.50° = ±1.5° lat (~167 km) & ±4 cells = ±2.0° lon (~182 km) CSU neighborhood!
    for hid, _hname, lat, lon, _in_ar in AR_CITY_META:
        r = int(round((40.0 - lat) / 0.5))
        c = int(round((lon - (-98.0)) / 0.5))
        r = max(0, min(20, r))
        c = max(0, min(24, c))
        r0, r1 = max(0, r - 3), min(21, r + 4)
        c0, c1 = max(0, c - 4), min(25, c + 5)

        rows.append({
            "hub_id": hid,
            "lead_days": float(lead_day),
            "cape_pt": float(cape[r, c]),
            "cape_nb_max": float(cape[r0:r1, c0:c1].max()),
            "cape_nb_mean": float(cape[r0:r1, c0:c1].mean()),
            "cape_spread": float(cape_s[r0:r1, c0:c1].mean()),
            "dpt_f_pt": float(dpt_f[r, c]),
            "dpt_f_nb_max": float(dpt_f[r0:r1, c0:c1].max()),
            "apcp_6h_in_nb_max": float(apcp_in[r0:r1, c0:c1].max()),
            "shear06_kt_pt": float(sh06_kt[r, c]),
            "shear06_kt_nb_max": float(sh06_kt[r0:r1, c0:c1].max()),
            "shear03_kt_pt": float(sh03_kt[r, c]),
            "shear03_kt_nb_max": float(sh03_kt[r0:r1, c0:c1].max()),
            "llj850_kt_nb_max": float(llj850_kt[r0:r1, c0:c1].max()),
            "lapse_700_500_nb_max": float(lapse75[r0:r1, c0:c1].max()),
            "hgt500_dam_pt": float(hgt500_dam[r, c]),
            "hgt500_spread_m": float(hgt500_spr_m[r0:r1, c0:c1].mean()),
            "u500_spread_kt": float(u500_spr_kt[r0:r1, c0:c1].mean()),
            "u850_spread_kt": float(u850_spr_kt[r0:r1, c0:c1].mean()),
            "t2m_spread_f": float(t2m_spr_f[r0:r1, c0:c1].mean()),
            "sin_doy": sin_doy,
            "cos_doy": cos_doy,
        })
    return rows


def _decode_gefs_blob_batch(items: List[Tuple[Tuple[str, int, str, bool], bytes]]) -> Dict[Tuple[str, int, str, bool], np.ndarray]:
    """Decodes a chunk of GRIB2 blobs inside a worker process and crops strictly to the AR 21x25 / 41x49 box!"""
    out: Dict[Tuple[str, int, str, bool], np.ndarray] = {}
    for key, blob in items:
        arr = _decode_regular_grid_full(blob)
        if arr is None:
            continue
        is50 = key[3]
        step_deg = 0.5 if is50 else 0.25
        r0 = int(round((90.0 - 40.0) / step_deg))
        r1 = int(round((90.0 - 30.0) / step_deg)) + 1
        c0 = int(round(262.0 / step_deg))
        c1 = int(round(274.0 / step_deg)) + 1
        out[key] = arr[r0:r1, c0:c1].astype(np.float32)
    return out


def extract_gefs_cropped_features(
    f50: Dict[str, np.ndarray],
    f25: Dict[str, np.ndarray],
    lead_day: int,
    doy: int,
) -> List[Dict[str, float]]:
    """Extracts exact 21 point + ~180 km neighborhood + ensemble-spread features from pre-cropped AR grids."""
    hgt500 = f50.get("hgt500")
    u500 = f50.get("u500")
    v500 = f50.get("v500")
    dpt2m_q = f25.get("dpt2m")
    u10_q = f25.get("u10")
    v10_q = f25.get("v10")
    if hgt500 is None or u500 is None or v500 is None or dpt2m_q is None or u10_q is None or v10_q is None:
        return []

    cape = np.maximum(0.0, f50["cape"]) if "cape" in f50 else np.zeros((21, 25), dtype=np.float32)
    cape_s = np.maximum(0.0, f50["cape_s"]) if "cape_s" in f50 else np.zeros((21, 25), dtype=np.float32)
    hgt500_s = f50.get("hgt500_s")
    u700 = f50.get("u700")
    v700 = f50.get("v700")
    u850 = f50.get("u850")
    v850 = f50.get("v850")
    t500 = f50.get("t500")
    t700 = f50.get("t700")
    u500_s = f50.get("u500_s")
    u850_s = f50.get("u850_s")
    t2m_s = f50.get("t2m_s")
    apcp_q = f25.get("apcp")

    dpt_f = (dpt2m_q[::2, ::2] - 273.15) * 9.0 / 5.0 + 32.0
    u10 = u10_q[::2, ::2]
    v10 = v10_q[::2, ::2]
    apcp_in = np.maximum(0.0, apcp_q[::2, ::2] / 25.4) if apcp_q is not None else np.zeros((21, 25), dtype=np.float32)

    sh06_kt = np.hypot(u500 - u10, v500 - v10) * MS_TO_KT
    sh03_kt = np.hypot(u700 - u10, v700 - v10) * MS_TO_KT if (u700 is not None and v700 is not None) else (sh06_kt * 0.68)
    llj850_kt = np.hypot(u850, v850) * MS_TO_KT if (u850 is not None and v850 is not None) else np.zeros_like(sh06_kt)
    lapse75 = np.clip((t700 - t500) / 2.65, 3.0, 10.5) if (t700 is not None and t500 is not None) else np.full_like(sh06_kt, 6.0)
    hgt500_dam = hgt500 / 10.0
    hgt500_spr_m = np.maximum(0.0, hgt500_s) if hgt500_s is not None else np.zeros_like(sh06_kt)
    u500_spr_kt = np.maximum(0.0, u500_s * MS_TO_KT) if u500_s is not None else np.zeros_like(sh06_kt)
    u850_spr_kt = np.maximum(0.0, u850_s * MS_TO_KT) if u850_s is not None else np.zeros_like(sh06_kt)
    t2m_spr_f = np.maximum(0.0, t2m_s * 1.8) if t2m_s is not None else np.zeros_like(sh06_kt)

    ang = 2.0 * math.pi * (float(doy) / 365.25)
    sin_doy, cos_doy = math.sin(ang), math.cos(ang)

    rows: List[Dict[str, float]] = []
    for hid, _hname, lat, lon, _in_ar in AR_CITY_META:
        r = max(0, min(20, int(round((40.0 - lat) / 0.5))))
        c = max(0, min(24, int(round((lon - (-98.0)) / 0.5))))
        r0, r1 = max(0, r - 3), min(21, r + 4)
        c0, c1 = max(0, c - 4), min(25, c + 5)
        rows.append({
            "hub_id": hid,
            "lead_days": float(lead_day),
            "cape_pt": float(cape[r, c]),
            "cape_nb_max": float(cape[r0:r1, c0:c1].max()),
            "cape_nb_mean": float(cape[r0:r1, c0:c1].mean()),
            "cape_spread": float(cape_s[r0:r1, c0:c1].mean()),
            "dpt_f_pt": float(dpt_f[r, c]),
            "dpt_f_nb_max": float(dpt_f[r0:r1, c0:c1].max()),
            "apcp_6h_in_nb_max": float(apcp_in[r0:r1, c0:c1].max()),
            "shear06_kt_pt": float(sh06_kt[r, c]),
            "shear06_kt_nb_max": float(sh06_kt[r0:r1, c0:c1].max()),
            "shear03_kt_pt": float(sh03_kt[r, c]),
            "shear03_kt_nb_max": float(sh03_kt[r0:r1, c0:c1].max()),
            "llj850_kt_nb_max": float(llj850_kt[r0:r1, c0:c1].max()),
            "lapse_700_500_nb_max": float(lapse75[r0:r1, c0:c1].max()),
            "hgt500_dam_pt": float(hgt500_dam[r, c]),
            "hgt500_spread_m": float(hgt500_spr_m[r0:r1, c0:c1].mean()),
            "u500_spread_kt": float(u500_spr_kt[r0:r1, c0:c1].mean()),
            "u850_spread_kt": float(u850_spr_kt[r0:r1, c0:c1].mean()),
            "t2m_spread_f": float(t2m_spr_f[r0:r1, c0:c1].mean()),
            "sin_doy": sin_doy,
            "cos_doy": cos_doy,
        })
    return rows


def _fetch_gefs_month_fast(sess: requests.Session, yr: int, mo: int) -> List[dict]:
    """High-throughput 48-thread HTTPS byte-range + 12-process decode for 1 month of operational GEFS D4-7!"""
    n_days = calendar.monthrange(yr, mo)[1]
    tasks = [(f"{yr}-{mo:02d}-{d:02d}", ld) for d in range(1, n_days + 1) for ld in LEAD_DAYS]

    def _fetch_idx_pair(arg: Tuple[str, int]):
        conv_iso, lead_day = arg
        cd = datetime.strptime(conv_iso, "%Y-%m-%d").date()
        init_ymd = (cd + timedelta(days=1 - lead_day)).strftime("%Y%m%d")
        fh = lead_day * 24
        u_m = f"{GEFS_S3_BASE}/gefs.{init_ymd}/00/atmos/pgrb2ap5/geavg.t00z.pgrb2a.0p50.f{fh:03d}"
        u_s = f"{GEFS_S3_BASE}/gefs.{init_ymd}/00/atmos/pgrb2ap5/gespr.t00z.pgrb2a.0p50.f{fh:03d}"
        u_p = f"{GEFS_S3_BASE}/gefs.{init_ymd}/00/atmos/pgrb2sp25/geavg.t00z.pgrb2s.0p25.f{fh:03d}"
        jobs = []
        try:
            r_m = sess.get(u_m + ".idx", timeout=10)
            r_p = sess.get(u_p + ".idx", timeout=10)
            if r_m.status_code != 200 or r_p.status_code != 200:
                return []
            r_s = sess.get(u_s + ".idx", timeout=10)
            for k, rng in _parse_gefs_idx(r_m.text, AP5_MEAN_WANTED).items():
                jobs.append(((conv_iso, lead_day, k, True), u_m, rng))
            if r_s.status_code == 200:
                for k, rng in _parse_gefs_idx(r_s.text, AP5_SPR_WANTED).items():
                    jobs.append(((conv_iso, lead_day, k, True), u_s, rng))
            for k, rng in _parse_gefs_idx(r_p.text, SP25_MEAN_WANTED).items():
                jobs.append(((conv_iso, lead_day, k, False), u_p, rng))
        except Exception:
            return []
        return jobs

    all_jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_fetch_idx_pair, tasks):
            all_jobs.extend(res)

    raw_items: List[Tuple[Tuple[str, int, str, bool], bytes]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18, 2): key for key, url, rng in all_jobs}
        for fut in concurrent.futures.as_completed(fmap):
            try:
                raw_items.append((fmap[fut], fut.result()))
            except Exception:
                continue

    if not raw_items:
        return []

    n_workers = 12
    chunk_sz = max(1, (len(raw_items) + n_workers - 1) // n_workers)
    batches = [raw_items[i : i + chunk_sz] for i in range(0, len(raw_items), chunk_sz)]
    by_slice: Dict[Tuple[str, int], Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for part in ex.map(_decode_gefs_blob_batch, batches):
            for (conv_iso, ld, k, is50), grid in part.items():
                f50, f25 = by_slice.setdefault((conv_iso, ld), ({}, {}))
                if is50:
                    f50[k] = grid
                else:
                    f25[k] = grid

    month_rows: List[dict] = []
    for (conv_iso, ld), (f50, f25) in sorted(by_slice.items()):
        cd = datetime.strptime(conv_iso, "%Y-%m-%d").date()
        feats = extract_gefs_cropped_features(f50, f25, ld, cd.timetuple().tm_yday)
        for row in feats:
            row["date"] = conv_iso
            row["year"] = cd.year
            month_rows.append(row)
    return month_rows


def build_or_load_gefs_dataset(sess: requests.Session) -> pd.DataFrame:
    if GEFS_DS_PQ.exists():
        df = pd.read_parquet(GEFS_DS_PQ)
        print(f"Loaded cached 4-year operational GEFS Days 4–7 dataset: {len(df):,} rows", flush=True)
        return df

    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=80))
    GEFS_MONTH_DIR.mkdir(parents=True, exist_ok=True)
    spc = download_spc_wcm_reports(sess)
    # Build combined severe (tornado | wind | hail) coordinates by convective day
    comb_by_day: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for kind in ("tornado", "wind", "hail"):
        for day, grp in spc[kind].groupby("conv_day"):
            la = grp["slat"].to_numpy(dtype=np.float64)
            lo = grp["slon"].to_numpy(dtype=np.float64)
            if str(day) in comb_by_day:
                p_la, p_lo = comb_by_day[str(day)]
                comb_by_day[str(day)] = (np.concatenate([p_la, la]), np.concatenate([p_lo, lo]))
            else:
                comb_by_day[str(day)] = (la, lo)

    hub_lat = {h[0]: h[2] for h in AR_CITY_META}
    hub_lon = {h[0]: h[3] for h in AR_CITY_META}

    parts: List[pd.DataFrame] = []
    for yr in YEARS:
        for mo in range(1, 13):
            pq = GEFS_MONTH_DIR / f"gefs_d48_ar43_{yr}_{mo:02d}.parquet"
            if pq.exists():
                parts.append(pd.read_parquet(pq))
                continue
            t0 = time.time()
            month_rows = _fetch_gefs_month_fast(sess, yr, mo)
            if not month_rows:
                continue
            mdf = pd.DataFrame(month_rows)
            y_comb = np.zeros(len(mdf), dtype=np.int32)
            for idx_r, (d_s, hid) in enumerate(zip(mdf["date"], mdf["hub_id"])):
                pts = comb_by_day.get(d_s)
                if pts is not None and np.any(haversine_mi(hub_lat[hid], hub_lon[hid], pts[0], pts[1]) <= 25.0):
                    y_comb[idx_r] = 1
            mdf["y_combined"] = y_comb
            tmp = pq.with_suffix(".tmp.parquet")
            mdf.to_parquet(tmp, index=False)
            os.replace(tmp, pq)
            parts.append(mdf)
            print(f"  [GEFS D4-7 {yr}-{mo:02d}] {len(mdf):,} rows ({int(y_comb.sum())} sev) in {time.time() - t0:.1f}s", flush=True)

    df = pd.concat(parts, ignore_index=True)
    tmp = GEFS_DS_PQ.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, GEFS_DS_PQ)
    print(f"Cached 4-year operational GEFS Days 4–7 dataset -> {GEFS_DS_PQ} ({len(df):,} rows)", flush=True)
    return df


def main() -> None:
    t0 = time.time()
    print("=" * 92, flush=True)
    print("  Heeler Weather — Operational GEFS Days 4–8 Severe ML Trainer (CSU GEFS-MLP Architecture)", flush=True)
    print("=" * 92, flush=True)

    sess = make_session()
    df = build_or_load_gefs_dataset(sess)

    # Optionally join cached MRMS 24h MESH >= 32 mm if v4 MRMS cache exists!
    mrms_pq = CACHE_DIR / "mrms_ar43_2022_2025.parquet"
    if mrms_pq.exists():
        mdf = pd.read_parquet(mrms_pq)[["date", "hub_id", "mrms_mesh_mm"]]
        df = df.merge(mdf, on=["date", "hub_id"], how="left")
        df["y_target"] = ((df["y_combined"] == 1) | (df["mrms_mesh_mm"].fillna(0.0) >= 32.0)).astype(np.int32)
        target_label = "SPC_Combined_OR_MRMS_MESH32"
    else:
        df["y_target"] = df["y_combined"].astype(np.int32)
        target_label = "SPC_Combined_LSR"

    tr_df = df[df["year"] <= 2023].reset_index(drop=True)
    va_df = df[df["year"] == 2024].reset_index(drop=True)
    te_df = df[df["year"] == 2025].reset_index(drop=True)
    print(
        f"Split ({target_label}): Train(2022-23)={len(tr_df):,} | Val(2024)={len(va_df):,} | UNSEEN_TEST(2025)={len(te_df):,}",
        flush=True,
    )

    X_tr, y_tr = tr_df[GEFS_D48_FEATURES].to_numpy(dtype=np.float64), tr_df["y_target"].to_numpy(dtype=np.int32)
    X_va, y_va = va_df[GEFS_D48_FEATURES].to_numpy(dtype=np.float64), va_df["y_target"].to_numpy(dtype=np.int32)
    X_te, y_te = te_df[GEFS_D48_FEATURES].to_numpy(dtype=np.float64), te_df["y_target"].to_numpy(dtype=np.int32)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.02,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 160,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 4.0,
        "reg_lambda": 16.0,
        "n_jobs": min(32, os.cpu_count() or 16),
        "verbose": -1,
        "random_state": 42,
    }
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=GEFS_D48_FEATURES)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtrain)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=700,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=45, verbose=False)],
    )
    dump = booster.dump_model()
    trees = [export_tree_exact(t["tree_structure"]) for t in dump["tree_info"]]

    va_raw_lgb = booster.predict(X_va, raw_score=True)
    va_raw_exp = eval_trees_raw(trees, X_va)
    assert float(np.max(np.abs(va_raw_lgb - va_raw_exp))) < 1e-6, "GEFS D4-8 tree export parity mismatch!"

    cal_a, cal_b = fit_platt_calibration(va_raw_exp, y_va)
    te_raw = eval_trees_raw(trees, X_te)
    ml_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_a * te_raw + cal_b, -20.0, 20.0)))
    ml_probs = np.where(te_df["dpt_f_nb_max"].to_numpy() < 46.0, 0.0, ml_probs)

    # Climatology & simple synoptic baseline on unseen 2025 test set
    base_rate = float(y_te.mean())
    climo_brier = float(np.mean((base_rate - y_te) ** 2))
    ml_brier = float(brier_score_loss(y_te, ml_probs))
    ml_bss = 1.0 - ml_brier / max(climo_brier, 1e-9)
    ml_auc = float(roc_auc_score(y_te, ml_probs))
    ml_ap = float(average_precision_score(y_te, ml_probs))
    lsr_auc = float(roc_auc_score(te_df["y_combined"].to_numpy(), ml_probs))

    # Per-lead unseen 2025 breakdown (Days 4, 5, 6, 7)
    lead_metrics = {}
    for ld in LEAD_DAYS:
        m_l = te_df["lead_days"].to_numpy() == ld
        if m_l.any() and y_te[m_l].sum() > 0:
            br_l = float(brier_score_loss(y_te[m_l], ml_probs[m_l]))
            cl_l = float(np.mean((y_te[m_l].mean() - y_te[m_l]) ** 2))
            bss_l = 1.0 - br_l / max(cl_l, 1e-9)
            auc_l = float(roc_auc_score(y_te[m_l], ml_probs[m_l]))
            lead_metrics[f"day_{ld}"] = {"brier": round(br_l, 5), "bss": round(bss_l, 4), "auc": round(auc_l, 4)}
            print(f"  [UNSEEN 2025 Day {ld}] Brier={br_l:.5f} | BSS={bss_l:+.4f} | AUC={auc_l:.4f}", flush=True)

    rural_mask = ~te_df["hub_id"].isin(URBAN_METRO_HUBS).to_numpy()
    rural_auc = float(roc_auc_score(y_te[rural_mask], ml_probs[rural_mask]))
    ml_csi_v, ml_csi_t = best_csi(y_te, ml_probs, [0.05, 0.10, 0.15, 0.20, 0.30])

    promoted = bool(ml_bss > 0.04 and ml_auc > 0.80)
    print(
        f"  [GEFS D4-7 OVERALL] Brier={ml_brier:.5f} | BSS={ml_bss:+.4f} | AUC={ml_auc:.4f} "
        f"(LSR-only AUC={lsr_auc:.4f}, Rural AUC={rural_auc:.4f}) | PR-AUC={ml_ap:.4f} | "
        f"CSI={ml_csi_v:.3f} (@{ml_csi_t*100:.0f}%) | PROMOTED={promoted} (trees={len(trees)})",
        flush=True,
    )

    bundle = {
        "version": 1,
        "enabled": promoted,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": f"Operational AWS S3 NOAA GEFS v12 geavg+gespr (Days 4–7 f96..f168, ~180 km neighborhood, {target_label}, 2022–2025)",
        "features": GEFS_D48_FEATURES,
        "train_rows": len(tr_df),
        "val_rows": len(va_df),
        "test_rows": len(te_df),
        "metrics": {
            "ml_brier": round(ml_brier, 5),
            "ml_bss": round(ml_bss, 4),
            "ml_auc": round(ml_auc, 4),
            "lsr_only_auc": round(lsr_auc, 4),
            "rural_auc": round(rural_auc, 4),
            "ml_pr_auc": round(ml_ap, 4),
            "ml_csi": round(ml_csi_v, 4),
            "by_lead": lead_metrics,
        },
        "model": {
            "enabled": promoted,
            "cal_scale": cal_a,
            "cal_bias": cal_b,
            "num_trees": len(trees),
            "trees": trees,
        },
    }
    OUT_GEFS_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_GEFS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, separators=(",", ":")))
    os.replace(tmp, OUT_GEFS_JSON)
    if MIRROR_DATA_DIR.exists():
        mpath = MIRROR_DATA_DIR / "gefs_day48_severe_ml.json"
        mtmp = mpath.with_suffix(".tmp")
        mtmp.write_text(OUT_GEFS_JSON.read_text())
        os.replace(mtmp, mpath)
    print(f"Exported Operational GEFS Days 4–8 Severe ML -> {OUT_GEFS_JSON} ({OUT_GEFS_JSON.stat().st_size/1024:.1f} KB, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
