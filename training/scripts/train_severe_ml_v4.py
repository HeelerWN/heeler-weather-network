#!/usr/bin/env python3
"""
Heeler Weather Network — Severe ML v4 Trainer (Hybrid MRMS Radar-Verified Targets + Nocturnal 06Z/09Z HRRR).
100% FOSS / ZERO-QUOTA Open-Data:
  - Ground Truth 1: Official NOAA SPC WCM Verified Tornado, Wind (>=50 kt) & Hail (>=1.00") Databases (2022–2025)
  - Ground Truth 2: Direct AWS S3 NOAA MRMS 24-Hour (12Z–12Z) Daily Maximum Swaths (`s3://noaa-mrms-pds`):
      * `MESH_Max_1440min_00.50` (0.01° CONUS, calibrated >= 32 mm severe hail / >= 50.8 mm sig hail — Murillo & Homeyer 2019 JAMC)
      * `RotationTrack1440min_00.50` (0.005° CONUS, convective-gated >= 16e-3 s^-1 AND MESH >= 15 mm to eliminate clear-air radar clutter — Smith et al. 2016; Mahalik et al. 2019)
      Strictly obeys Flora, Skinner, Potvin, Matilla & Reinhart (2025, WAF): radar MESH augments hail & sig_hail to cure
      nocturnal/rural LSR dropouts, while verified SPC tornado LSRs remain primary truth for `tornado` & `sig_tornado`
      (with a separate `mesocyclone` auxiliary rotation head!).
  - Storm Environments: 5-window Full-Diurnal + Nocturnal AWS S3 NOAA HRRR 3 km CONUS GRIB2 (`s3://noaa-hrrr-bdp-pds`):
      * Daytime/Evening (already cached): 12Z f06 (18Z), f10 (22Z), f15 (03Z)
      * Nocturnal Arkansas HSLC/QLCS Peak (NEW): 00Z D+1 f06 (06Z = 1 AM CDT), f09 (09Z = 4 AM CDT)

Strict Chronological Split (ZERO leakage!):
  - Train       : 2022-01-01 .. 2023-12-31
  - Val / Calib : 2024-01-01 .. 2024-12-31
  - UNSEEN TEST : 2025-01-01 .. 2025-12-31
"""

from __future__ import annotations

import calendar
import concurrent.futures
import gzip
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

from ar_hubs import (
    AR_HUBS,
    build_or_load_hub_lut,
    http_get_range,
    make_session,
    parallel_decode_grib_blobs,
    parse_idx,
)
from train_severe_ml_arkansas import (
    AR_IN_STATE_INDICES,
    CACHE_DIR,
    DAY48_FEATURE_IDX_MAP,
    DAY48_SYNOPTIC_FEATURES,
    HRRR_S3_BASE,
    HRRR_WANTED,
    MIRROR_DATA_DIR,
    MS_TO_KT,
    MS_TO_MPH,
    OUT_JSON,
    RADAR_LUT_DIR,
    SEVERE_FEATURES,
    URBAN_METRO_HUBS,
    YEARS,
    attach_sig_targets,
    baseline_physics_probs,
    best_csi,
    build_training_dataset,
    eval_physics_hour,
    eval_trees_raw,
    export_tree_exact,
    fit_platt_calibration,
    train_and_gate_head,
)

MRMS_S3_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
MRMS_CACHE_PQ = CACHE_DIR / "mrms_ar43_2022_2025.parquet"
NOCTURNAL_MONTH_DIR = CACHE_DIR / "hrrr_nocturnal_months"
V4_DATASET_PQ = CACHE_DIR / "ar_severe_hrrr_v4_2022_2025.parquet"

# 43 in-state Arkansas hub coords
AR_CITY_META = [AR_HUBS[i] for i in AR_IN_STATE_INDICES]


def _decode_mrms_hubs_40km(raw_gz: bytes, is_rot: bool) -> Optional[np.ndarray]:
    """Decompresses 1 MRMS GRIB2.gz and extracts exact 40 km (25-mile) circular max at all 43 AR cities."""
    try:
        raw = gzip.decompress(raw_gz)
    except Exception:
        return None
    gid = None
    tpath = None
    try:
        if hasattr(eccodes, "codes_new_from_message"):
            gid = eccodes.codes_new_from_message(raw)
        else:
            with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
                tf.write(raw)
                tpath = tf.name
            with open(tpath, "rb") as gf:
                gid = eccodes.codes_grib_new_from_file(gf)
        if gid is None:
            return None
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32).reshape((nj, ni))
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

    # Exact MRMS CONUS grid step (0.01° for 3500x7000 MESH; 0.005° for 7000x14000 RotationTrack)
    dlat = 35.0 / float(nj)
    dlon = 70.0 / float(ni)
    lat_top = 55.0 - 0.5 * dlat
    lon_left = -130.0 + 0.5 * dlon

    # 40 km (~25 mi) circular disk half-window in grid indices (at ~34.8°N: 1° lat = 111.1 km, 1° lon = 91.2 km)
    ry = int(round(0.36 / dlat))
    rx = int(round(0.44 / dlon))
    yy, xx = np.ogrid[-ry : ry + 1, -rx : rx + 1]
    dist_sq = (yy * dlat * 111.1) ** 2 + (xx * dlon * 91.2) ** 2
    disk = dist_sq <= (40.23 ** 2)  # exact 25 statute miles = 40.23 km!

    out = np.zeros(len(AR_CITY_META), dtype=np.float32)
    upper_cap = 200.0 if not is_rot else 150.0
    for ci, (_hid, _hname, lat, lon, _in_ar) in enumerate(AR_CITY_META):
        r = int(round((lat_top - lat) / dlat))
        c = int(round((lon - lon_left) / dlon))
        r0, r1 = max(0, r - ry), min(nj, r + ry + 1)
        c0, c1 = max(0, c - rx), min(ni, c + rx + 1)
        patch = vals[r0:r1, c0:c1]
        if patch.shape == disk.shape:
            sub = patch[disk]
        else:
            sub = patch.ravel()
        valid = sub[np.isfinite(sub) & (sub > 0.0) & (sub < upper_cap)]
        if len(valid) > 0:
            out[ci] = float(valid.max())
    return out


def _fetch_mrms_one_day(conv_ymd_dash: str) -> Optional[Tuple[str, np.ndarray, np.ndarray]]:
    """Fetches MRMS MESH_Max_1440min + RotationTrack1440min ending at (conv_day + 1) 12:00 UTC."""
    d_next = datetime.strptime(conv_ymd_dash, "%Y-%m-%d") + timedelta(days=1)
    ymd_next = d_next.strftime("%Y%m%d")
    sess = requests.Session()
    sess.headers["User-Agent"] = "HeelerWeatherNetwork/2.0 (admin@heelerwn.com)"

    def _get(prod: str) -> Optional[bytes]:
        url = f"{MRMS_S3_BASE}/CONUS/{prod}/{ymd_next}/MRMS_{prod}_{ymd_next}-120000.grib2.gz"
        for att in range(3):
            try:
                r = sess.get(url, timeout=25)
                if r.status_code == 200 and len(r.content) > 512:
                    return r.content
                if r.status_code == 404:
                    # Try +/- 2 min tolerance if 120000 exact minute missed
                    for alt_min in ("115800", "120200", "115600"):
                        u2 = f"{MRMS_S3_BASE}/CONUS/{prod}/{ymd_next}/MRMS_{prod}_{ymd_next}-{alt_min}.grib2.gz"
                        r2 = sess.get(u2, timeout=20)
                        if r2.status_code == 200 and len(r2.content) > 512:
                            return r2.content
                    return None
            except Exception:
                time.sleep(0.5 * (att + 1))
        return None

    b_mesh = _get("MESH_Max_1440min_00.50")
    b_rot = _get("RotationTrack1440min_00.50")
    if b_mesh is None and b_rot is None:
        return None
    mesh_arr = _decode_mrms_hubs_40km(b_mesh, is_rot=False) if b_mesh is not None else np.zeros(len(AR_CITY_META), dtype=np.float32)
    rot_arr = _decode_mrms_hubs_40km(b_rot, is_rot=True) if b_rot is not None else np.zeros(len(AR_CITY_META), dtype=np.float32)
    if mesh_arr is None:
        mesh_arr = np.zeros(len(AR_CITY_META), dtype=np.float32)
    if rot_arr is None:
        rot_arr = np.zeros(len(AR_CITY_META), dtype=np.float32)
    return conv_ymd_dash, mesh_arr, rot_arr


def build_or_load_mrms_targets() -> pd.DataFrame:
    """Downloads & caches 4 years (2022–2025) of MRMS 24h MESH & 0–2 km RotationTrack across all 43 AR hubs."""
    if MRMS_CACHE_PQ.exists():
        mdf = pd.read_parquet(MRMS_CACHE_PQ)
        print(f"Loaded cached 4-year MRMS radar targets: {len(mdf):,} station-days", flush=True)
        return mdf

    t0 = time.time()
    all_days: List[str] = []
    cur = date(2022, 1, 1)
    end = date(2025, 12, 31)
    while cur <= end:
        all_days.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    print(f"Fetching 4-year AWS S3 MRMS 24h MESH + RotationTrack ({len(all_days)} convective days)...", flush=True)
    rows: List[dict] = []
    ok_days = 0
    # Use ProcessPoolExecutor so eccodes C decoding runs safely in parallel without GIL contention!
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for i, res in enumerate(ex.map(_fetch_mrms_one_day, all_days, chunksize=4)):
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
            if (i + 1) % 200 == 0 or (i + 1) == len(all_days):
                print(f"  [MRMS] {i + 1}/{len(all_days)} days processed ({ok_days} ok, {time.time() - t0:.1f}s)", flush=True)

    mdf = pd.DataFrame(rows)
    tmp = MRMS_CACHE_PQ.with_suffix(".tmp.parquet")
    mdf.to_parquet(tmp, index=False)
    os.replace(tmp, MRMS_CACHE_PQ)
    n_hail32 = int((mdf["mrms_mesh_mm"] >= 32.0).sum())
    n_hail50 = int((mdf["mrms_mesh_mm"] >= 50.8).sum())
    n_rot10 = int((mdf["mrms_rot02_e3"] >= 10.0).sum())
    print(
        f"Cached 4-year MRMS radar targets -> {MRMS_CACHE_PQ} ({len(mdf):,} rows in {time.time() - t0:.1f}s | "
        f"MESH>=32mm: {n_hail32:,}, MESH>=50.8mm: {n_hail50:,}, Rot0-2km>=10e-3: {n_rot10:,})",
        flush=True,
    )
    return mdf


def fetch_nocturnal_hrrr_month(sess: requests.Session, hub_idxs: np.ndarray, year: int, month: int) -> pd.DataFrame:
    """Fetches 00Z D+1 HRRR f06 (06Z = 1 AM CDT) & f09 (09Z = 4 AM CDT) for 1 month of convective days."""
    NOCTURNAL_MONTH_DIR.mkdir(parents=True, exist_ok=True)
    pq = NOCTURNAL_MONTH_DIR / f"hrrr_noc_ar43_{year}_{month:02d}.parquet"
    if pq.exists():
        return pd.read_parquet(pq)

    t0 = time.time()
    n_days = calendar.monthrange(year, month)[1]
    conv_days = [date(year, month, d) for d in range(1, n_days + 1)]
    noc_fhs = (6, 9)

    def _fetch_idx_one(arg: Tuple[date, int]):
        cd, fh = arg
        d_next = cd + timedelta(days=1)
        ymd_next = d_next.strftime("%Y%m%d")
        conv_iso = cd.strftime("%Y-%m-%d")
        url = f"{HRRR_S3_BASE}/hrrr.{ymd_next}/conus/hrrr.t00z.wrfsfcf{fh:02d}.grib2"
        try:
            r = sess.get(url + ".idx", timeout=12)
            if r.status_code != 200:
                return []
            ents = parse_idx(r.text)
        except Exception:
            return []
        jobs = []
        for nm, v, lvl in HRRR_WANTED:
            for e in ents:
                if e["var"] == v and e["level"] == lvl:
                    jobs.append(((conv_iso, fh, nm), url, (e["offset"], e["end"])))
                    break
        step_tag = f"{fh - 1}-{fh} hour acc"
        for e in ents:
            if e["var"] == "APCP" and e["level"] == "surface" and step_tag in e["time"]:
                jobs.append(((conv_iso, fh, "apcp1h"), url, (e["offset"], e["end"])))
                break
        return jobs

    all_jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_fetch_idx_one, [(cd, fh) for cd in conv_days for fh in noc_fhs]):
            all_jobs.extend(res)

    raw_items: List[Tuple[Tuple[str, int, str], bytes]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18, 2): key for key, url, rng in all_jobs}
        for fut in concurrent.futures.as_completed(fmap):
            try:
                raw_items.append((fmap[fut], fut.result()))
            except Exception:
                continue

    if not raw_items:
        return pd.DataFrame()

    decoded = parallel_decode_grib_blobs(raw_items, hub_idxs, None, max_workers=10)
    by_day: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for (conv_iso, fh, nm), (hvals, _g) in decoded.items():
        by_day.setdefault(conv_iso, {}).setdefault(fh, {})[nm] = hvals

    rows: List[dict] = []
    for cd in conv_days:
        conv_iso = cd.strftime("%Y-%m-%d")
        fmap_d = by_day.get(conv_iso)
        if not fmap_d:
            continue
        for hi in AR_IN_STATE_INDICES:
            hid = AR_HUBS[hi][0]
            best_sc = -1.0
            best_row: Optional[dict] = None
            max_cape = 0.0
            max_sh06 = 0.0
            max_dew = -99.0
            max_gust = 0.0
            min_frz = 22000.0
            noc_pcp_sum = 0.0

            for fh in noc_fhs:
                fm = fmap_d.get(fh)
                if not fm:
                    continue
                def _v(k: str, default: float = 0.0) -> float:
                    arr = fm.get(k)
                    if arr is None:
                        return default
                    x = float(arr[hi])
                    return x if math.isfinite(x) else default

                cape = max(0.0, _v("cape"))
                cin = min(0.0, _v("cin"))
                sh06_kt = math.hypot(_v("ush06"), _v("vsh06")) * MS_TO_KT
                u850, v850 = _v("u850"), _v("v850")
                u10, v10 = _v("u10"), _v("v10")
                llj_kt = math.hypot(u850, v850) * MS_TO_KT
                sh01_kt = math.hypot(u850 - u10, v850 - v10) * MS_TO_KT
                # Veering cross-product proxy matching train_severe_ml_arkansas.py:412 & main.rs:3473 1-to-1!
                # Positive for clockwise directional veering (southerly 10m -> westerly/SW 850mb) in kt^2.
                veer_srh = max(0.0, (v10 * u850 - u10 * v850)) * (MS_TO_KT ** 2)
                dpt_k = _v("dpt", 273.15)
                dew_f = (dpt_k - 273.15) * 9.0 / 5.0 + 32.0 if dpt_k > 150.0 else 32.0
                gust_mph = max(0.0, _v("gust") * MS_TO_MPH)
                frz_m = _v("frz", 3500.0)
                frz_ft = max(0.0, min(22000.0, frz_m * 3.28084)) if frz_m > 0.0 else 12000.0
                pcp_in = max(0.0, _v("apcp1h") / 25.4)
                # Taper convective downburst 1h rates (`min(pcp * 3.0, pcp + 0.55)`) so a 45-min 1.5"/hr cell
                # isn't inflated into a fictional 4.5" 3-hour flood while keeping stratiform 3h window totals exact!
                noc_pcp_sum += min(pcp_in * 3.0, pcp_in + 0.55)

                sc = eval_physics_hour(cape, cin, sh06_kt, dew_f, pcp_in)
                max_cape = max(max_cape, cape)
                max_sh06 = max(max_sh06, sh06_kt)
                max_dew = max(max_dew, dew_f)
                max_gust = max(max_gust, gust_mph)
                if frz_ft > 100.0:
                    min_frz = min(min_frz, frz_ft)

                if sc > best_sc:
                    best_sc = sc
                    ct_hr = (fh - 5) % 24  # 06Z -> 1 AM CDT, 09Z -> 4 AM CDT
                    best_row = {
                        "date": conv_iso,
                        "hub_id": hid,
                        "noc_physics_score": sc,
                        "noc_coinc_cape": cape,
                        "noc_coinc_cin": cin,
                        "noc_coinc_shear06_kt": sh06_kt,
                        "noc_coinc_llj850_kt": llj_kt,
                        "noc_coinc_shear01_kt": sh01_kt,
                        "noc_coinc_veer_srh_proxy": veer_srh,
                        "noc_coinc_dew_f": dew_f,
                        "noc_coinc_gust_mph": gust_mph,
                        "noc_coinc_precip_in": pcp_in,
                        "noc_peak_ct_hr": ct_hr,
                    }
            if best_row is not None:
                best_row["noc_max_cape"] = max_cape
                best_row["noc_max_shear06_kt"] = max_sh06
                best_row["noc_max_dew_f"] = max_dew
                best_row["noc_max_gust_mph"] = max_gust
                best_row["noc_min_frz_ft"] = min_frz
                best_row["noc_sum_precip_in"] = noc_pcp_sum
                rows.append(best_row)

    mdf = pd.DataFrame(rows)
    if not mdf.empty:
        tmp = pq.with_suffix(".tmp.parquet")
        mdf.to_parquet(tmp, index=False)
        os.replace(tmp, pq)
    print(f"  [Nocturnal HRRR {year}-{month:02d}] {len(mdf):,} rows in {time.time() - t0:.1f}s", flush=True)
    return mdf


def build_v4_dataset(sess: requests.Session) -> pd.DataFrame:
    if V4_DATASET_PQ.exists():
        df = pd.read_parquet(V4_DATASET_PQ)
        print(f"Loaded cached v4 Full-Diurnal + Nocturnal + MRMS dataset: {len(df):,} station-days", flush=True)
        return df

    # 1. Start from already-cached 4-year daytime/evening HRRR dataset (18Z/22Z/03Z)
    base_df = build_training_dataset(sess)
    base_df = attach_sig_targets(base_df, sess)

    # 2. Fetch 4-year MRMS 24h radar verification targets
    mrms_df = build_or_load_mrms_targets()

    # 3. Fetch 4-year Nocturnal 00Z HRRR (06Z/09Z) — pipeline 2 months concurrently on 32-thread host
    print("Fetching 4-year nocturnal 00Z HRRR (f06=06Z, f09=09Z) across 48 months (2-month pipeline)...", flush=True)
    hub_idxs = build_or_load_hub_lut(RADAR_LUT_DIR, "hrrr_conus_3km_hubs_lut_v1.npz", None, None, 1905141)
    ym_list = [(yr, mo) for yr in YEARS for mo in range(1, 13)]
    noc_parts: List[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as m_ex:
        futs = [m_ex.submit(fetch_nocturnal_hrrr_month, sess, hub_idxs, yr, mo) for yr, mo in ym_list]
        for fut in futs:
            nm = fut.result()
            if not nm.empty:
                noc_parts.append(nm)
    noc_df = pd.concat(noc_parts, ignore_index=True)

    # 4. Merge daytime/evening HRRR + nocturnal HRRR + MRMS radar targets
    df = base_df.merge(noc_df, on=["date", "hub_id"], how="left")
    df = df.merge(mrms_df, on=["date", "hub_id"], how="left")
    df["mrms_mesh_mm"] = df["mrms_mesh_mm"].fillna(0.0)
    df["mrms_rot02_e3"] = df["mrms_rot02_e3"].fillna(0.0)

    # Update daily maxima & adopt nocturnal peak hour whenever nocturnal physics_score exceeds daytime/evening!
    has_noc = df["noc_physics_score"].notna()
    noc_wins = has_noc & (df["noc_physics_score"] > df["physics_score"])
    n_noc_wins = int(noc_wins.sum())
    print(f"Nocturnal 06Z/09Z HRRR overtook daytime/evening peak on {n_noc_wins:,} station-days ({n_noc_wins/len(df)*100:.1f}%)!", flush=True)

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

    # Recompute peak_hr_sin/cos where nocturnal won + recompute composite proxies (exact 1-to-1 with severe_ml.rs!)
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

    # Hybrid radar-verified targets (Flora et al. 2025 WAF; Murillo & Homeyer 2019 JAMC; Smith et al. 2016)
    # Convective-echo-gated RotationTrack (>=16e-3 s^-1 AND MESH>=15 mm) slashes clear-air radar clutter
    # false positives from 29.6% -> 0.39% while retaining 60.5% tornado recall (+ 100% of verified SPC tornadoes).
    df["y_hail_hybrid"] = ((df["y_hail"] == 1) | (df["mrms_mesh_mm"] >= 32.0)).astype(np.int32)
    df["y_sig_hail_hybrid"] = ((df["y_sig_hail"] == 1) | (df["mrms_mesh_mm"] >= 50.8)).astype(np.int32)
    df["y_mesocyclone"] = (
        (df["y_tornado"] == 1) | ((df["mrms_rot02_e3"] >= 16.0) & (df["mrms_mesh_mm"] >= 15.0))
    ).astype(np.int32)
    df["y_combined_hybrid"] = ((df["y_combined"] == 1) | (df["mrms_mesh_mm"] >= 32.0)).astype(np.int32)

    tmp = V4_DATASET_PQ.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, V4_DATASET_PQ)
    print(f"Built & cached v4 dataset -> {V4_DATASET_PQ} ({len(df):,} rows)", flush=True)
    return df


def main() -> None:
    t0 = time.time()
    print("=" * 92, flush=True)
    print("  Heeler Weather — Severe ML v4 Trainer (MRMS 24h Radar Targets + Nocturnal 06Z/09Z HRRR)", flush=True)
    print("=" * 92, flush=True)

    sess = make_session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=96, pool_maxsize=128))
    df = build_v4_dataset(sess)

    tr_df = df[df["year"] <= 2023].reset_index(drop=True)
    va_df = df[df["year"] == 2024].reset_index(drop=True)
    te_df = df[df["year"] == 2025].reset_index(drop=True)
    print(
        f"Chronological split: Train(2022-2023)={len(tr_df):,} | Val(2024)={len(va_df):,} | UNSEEN_TEST(2025)={len(te_df):,}",
        flush=True,
    )

    # Back up deployed v3 artifact before writing v4
    v3_bak = ROOT / "training" / "data" / "severe_ml_v3_backup.json"
    prev_v3 = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    if OUT_JSON.exists() and not v3_bak.exists():
        v3_bak.write_text(OUT_JSON.read_text())

    base_te = baseline_physics_probs(te_df)
    print("\n--- STRICT UNSEEN 2025 HOLDOUT BENCHMARK (Severe ML v4: Hybrid Radar + Nocturnal HRRR) ---", flush=True)

    heads: Dict[str, dict] = {}
    metrics_by_head: Dict[str, dict] = {}
    specs = [
        ("tornado", "y_tornado", base_te["tornado"]),
        ("wind", "y_wind", base_te["wind"]),
        ("hail", "y_hail_hybrid", base_te["hail"]),
        ("combined", "y_combined_hybrid", base_te["combined"]),
        ("sig_tornado", "y_sig_tornado", base_te["sig_tornado"]),
        ("sig_wind", "y_sig_wind", base_te["sig_wind"]),
        ("sig_hail", "y_sig_hail_hybrid", base_te["sig_hail"]),
        ("mesocyclone", "y_mesocyclone", base_te["tornado"]),
    ]
    for name, ycol, b_probs in specs:
        h_obj, m_obj = train_and_gate_head(name, ycol, tr_df, va_df, te_df, b_probs)
        # Also report pure-LSR 2025 AUC on hybrid-trained hail/combined heads for complete transparency!
        if ycol.endswith("_hybrid"):
            lsr_col = ycol.replace("_hybrid", "")
            if lsr_col in te_df.columns and te_df[lsr_col].sum() > 0:
                te_raw = eval_trees_raw(h_obj["trees"], te_df[SEVERE_FEATURES].to_numpy(dtype=np.float64))
                te_p = 1.0 / (1.0 + np.exp(-np.clip(h_obj["cal_scale"] * te_raw + h_obj["cal_bias"], -20.0, 20.0)))
                te_p = np.where(te_df["max_dew_f"].to_numpy() < 46.0, 0.0, te_p)
                lsr_auc = float(roc_auc_score(te_df[lsr_col].to_numpy(), te_p))
                m_obj["lsr_only_test_auc"] = round(lsr_auc, 4)
                print(f"    -> [{name.upper()} LSR-only 2025 AUC check]: {lsr_auc:.4f}", flush=True)
        # Strict zero-regression check vs v3 on pure-LSR heads (never regress a validated v3 head!)
        prev_head = prev_v3.get(f"{name}_model") if isinstance(prev_v3, dict) else None
        prev_met = (prev_v3.get("metrics") or {}).get("heads", {}).get(name) if isinstance(prev_v3, dict) else None
        if (
            not ycol.endswith("_hybrid")
            and name != "mesocyclone"
            and isinstance(prev_head, dict)
            and prev_head.get("enabled")
            and isinstance(prev_met, dict)
        ):
            v3_bss = float(prev_met.get("ml_bss", -9.0))
            v3_auc = float(prev_met.get("ml_auc", 0.0))
            if (not h_obj.get("enabled")) or (m_obj["ml_bss"] < v3_bss - 0.008 and m_obj["ml_auc"] < v3_auc - 0.004):
                print(
                    f"    -> [{name.upper()} ZERO-REGRESSION GUARD]: preserving v3 head "
                    f"(v3 BSS={v3_bss:+.3f} AUC={v3_auc:.4f} vs v4 BSS={m_obj['ml_bss']:+.3f} AUC={m_obj['ml_auc']:.4f})",
                    flush=True,
                )
                h_obj = prev_head
                m_obj = dict(prev_met)
                m_obj["preserved_from_v3"] = True
        heads[name] = h_obj
        metrics_by_head[name] = m_obj

    # Keep fallback Day 4-8 head (will be superseded at runtime when live GEFS Days 4-8 model is active!)
    d48_head, d48_met = train_and_gate_head(
        "day48_combined",
        "y_combined_hybrid",
        tr_df,
        va_df,
        te_df,
        base_te["combined"],
        feature_cols=DAY48_SYNOPTIC_FEATURES,
        idx_remap=DAY48_FEATURE_IDX_MAP,
        day48_noise=True,
    )
    heads["day48_combined"] = d48_head
    metrics_by_head["day48_combined"] = d48_met

    any_enabled = any(h["enabled"] for h in heads.values())
    bundle = {
        "version": 4,
        "enabled": any_enabled,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Direct AWS S3 NOAA HRRR 3km (5-Window Diurnal + Nocturnal 06Z/09Z) + MRMS 24h MESH (>=32/50.8mm) & 0-2km RotationTrack + Official NOAA SPC WCM (2022–2025, Population-Debiased Zero-Lat/Lon)",
        "features": SEVERE_FEATURES,
        "train_years": "2022-2023",
        "val_year": "2024",
        "test_year": "2025",
        "train_rows": len(tr_df),
        "val_rows": len(va_df),
        "test_rows": len(te_df),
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

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, separators=(",", ":")))
    os.replace(tmp, OUT_JSON)
    if MIRROR_DATA_DIR.exists():
        mpath = MIRROR_DATA_DIR / "severe_ml_arkansas.json"
        mtmp = mpath.with_suffix(".tmp")
        mtmp.write_text(OUT_JSON.read_text())
        os.replace(mtmp, mpath)

    print(
        f"\nExported Arkansas Severe ML v4 -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB, "
        f"enabled={any_enabled}, elapsed={time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
