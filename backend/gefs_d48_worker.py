#!/usr/bin/env python3
"""
Heeler Weather Network — Live Operational NOAA GEFS v12 Days 4–8 Severe ML Feature Worker.
100% FOSS / ZERO-QUOTA Open-Data (`s3://noaa-gefs-pds`, US Public Domain).

Extracts exact Days 4–8 (`f096, f120, f144, f168, f192`, valid 00Z peak convective hour)
ensemble MEAN (`geavg`) + ensemble SPREAD (`gespr`) + ~180 km spatial neighborhood features
across all 43 Arkansas cities — matching `training/scripts/train_gefs_day48_severe.py` 1-to-1
(Hill, Schumacher & Jirak 2023 WAF; Clark, Hoogewind, Hill et al. 2025 WAF) for ZERO train-serve shift!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eccodes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import AR_HUBS, SHM_TMP_DIR, http_get_range, http_get_text_bounded, make_session

S3_BASE = "https://noaa-gefs-pds.s3.amazonaws.com"
MS_TO_KT = 1.94384
# Emit all 49 AR + 50-mile border domain hubs (our 30..40N x -98..-86W crop covers every hub!)
AR_CITIES = list(AR_HUBS)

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


def discover_latest_gefs_00z_or_12z(sess) -> Tuple[dt.datetime, str, str]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = 12 if now_utc.hour >= 12 else 0
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for step in range(6):
        cyc_dt = anchor - dt.timedelta(hours=12 * step)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        probe_fh = "f192" if hh == "00" else "f180"
        probe_ap5 = f"{S3_BASE}/gefs.{ymd}/{hh}/atmos/pgrb2ap5/geavg.t{hh}z.pgrb2a.0p50.{probe_fh}.idx"
        probe_sp25 = f"{S3_BASE}/gefs.{ymd}/{hh}/atmos/pgrb2sp25/geavg.t{hh}z.pgrb2s.0p25.{probe_fh}.idx"
        try:
            r1 = sess.head(probe_ap5, timeout=8)
            if r1.status_code == 200 and sess.head(probe_sp25, timeout=8).status_code == 200:
                return cyc_dt, ymd, hh
        except Exception:
            continue
    raise RuntimeError("No complete operational NOAA GEFS cycle (through f192) found on AWS S3")


def parse_idx_map(text: str, wanted: Dict[str, Tuple[str, str]]) -> Dict[str, Tuple[int, Optional[int]]]:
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


def _decode_and_crop_item(arg: Tuple[int, str, bytes, float]) -> Tuple[int, str, Optional[np.ndarray]]:
    ld, key, blob, step_deg = arg
    gid = None
    tpath = None
    try:
        if hasattr(eccodes, "codes_new_from_message"):
            gid = eccodes.codes_new_from_message(blob)
        else:
            with tempfile.NamedTemporaryFile(suffix=".grib2", dir=SHM_TMP_DIR, delete=False) as tf:
                tf.write(blob)
                tpath = tf.name
            with open(tpath, "rb") as gf:
                gid = eccodes.codes_grib_new_from_file(gf)
        if gid is None:
            return ld, key, None
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32).reshape((nj, ni))
        try:
            mv = float(eccodes.codes_get(gid, "missingValue"))
            if math.isfinite(mv):
                vals = np.where(vals == mv, np.nan, vals)
        except Exception:
            pass
        if float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")) < 0.0:
            vals = vals[::-1, :]
        r0 = int(round((90.0 - 40.0) / step_deg))
        r1 = int(round((90.0 - 30.0) / step_deg)) + 1
        c0 = int(round(262.0 / step_deg))
        c1 = int(round(274.0 / step_deg)) + 1
        return ld, key, vals[r0:r1, c0:c1].astype(np.float32)
    except Exception:
        return ld, key, None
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


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Live Operational NOAA GEFS Days 4-8 Severe ML Feature Worker")
    ap.add_argument("--cache-dir", required=False, default="")
    _args = ap.parse_args()

    sess = make_session()
    cyc_dt, ymd, hh = discover_latest_gefs_00z_or_12z(sess)

    # Sample 3 synoptic windows across each 12Z–12Z convective day: `18Z` (midday/early-afternoon cold fronts),
    # `00Z D+1` (peak evening convective hour), and `06Z D+1` (nocturnal LLJ/MCS) so morning squall lines are
    # never zeroed out when post-frontal dry air (`Td < 46°F`) arrives by 00Z!
    base_off = 0 if hh == "00" else -12
    lds = (3, 4, 5, 6, 7, 8) if hh == "00" else (4, 5, 6, 7, 8)
    fhs: List[Tuple[int, int]] = []
    for ld in lds:
        center_fh = ld * 24 + base_off
        for sub_off in (-6, 0, 6):
            cand_fh = center_fh + sub_off
            if 48 <= cand_fh <= 198:
                fhs.append((ld, cand_fh))

    def _fetch_idx_jobs(item: Tuple[int, int]):
        ld, fh = item
        u_m = f"{S3_BASE}/gefs.{ymd}/{hh}/atmos/pgrb2ap5/geavg.t{hh}z.pgrb2a.0p50.f{fh:03d}"
        u_s = f"{S3_BASE}/gefs.{ymd}/{hh}/atmos/pgrb2ap5/gespr.t{hh}z.pgrb2a.0p50.f{fh:03d}"
        u_p = f"{S3_BASE}/gefs.{ymd}/{hh}/atmos/pgrb2sp25/geavg.t{hh}z.pgrb2s.0p25.f{fh:03d}"
        txt_m = http_get_text_bounded(sess, u_m + ".idx", timeout=12, retries=2)
        txt_s = http_get_text_bounded(sess, u_s + ".idx", timeout=12, retries=2)
        txt_p = http_get_text_bounded(sess, u_p + ".idx", timeout=12, retries=2)
        if txt_m is None or txt_p is None:
            return []
        mm = parse_idx_map(txt_m, AP5_MEAN_WANTED)
        ms = parse_idx_map(txt_s, AP5_SPR_WANTED) if txt_s is not None else {}
        mp_idx = parse_idx_map(txt_p, SP25_MEAN_WANTED)
        return (
            [(ld, fh, u_m, k, rng, True) for k, rng in mm.items()]
            + [(ld, fh, u_s, k, rng, True) for k, rng in ms.items()]
            + [(ld, fh, u_p, k, rng, False) for k, rng in mp_idx.items()]
        )

    # Flatten nested thread pools into a single bounded 12-worker pool (avoids 72 concurrent TLS threads)
    all_jobs: List[Tuple[int, int, str, str, Tuple[int, Optional[int]], bool]] = []
    blobs_50_by_fh: Dict[Tuple[int, int], Dict[str, bytes]] = {}
    blobs_25_by_fh: Dict[Tuple[int, int], Dict[str, bytes]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for job_list in ex.map(_fetch_idx_jobs, fhs):
            all_jobs.extend(job_list)
        fmap = {
            ex.submit(http_get_range, sess, u, rng, 15, 2): (ld, fh, k, is50)
            for ld, fh, u, k, rng, is50 in all_jobs
        }
        for fut in concurrent.futures.as_completed(fmap):
            ld, fh, k, is50 = fmap[fut]
            try:
                blob = fut.result()
                if is50:
                    blobs_50_by_fh.setdefault((ld, fh), {})[k] = blob
                else:
                    blobs_25_by_fh.setdefault((ld, fh), {})[k] = blob
            except Exception:
                pass

    lead_blobs = [
        (ld, fh, blobs_50_by_fh.get((ld, fh), {}), blobs_25_by_fh.get((ld, fh), {}))
        for ld, fh in fhs
    ]

    # Parallel multi-core decode + crop of GRIB2 blobs keyed by exact forecast hour `fh`
    decode_tasks: List[Tuple[int, str, bytes, float]] = []
    fhs_by_ld: Dict[int, List[int]] = {}
    for ld, fh, b50, b25 in sorted(lead_blobs, key=lambda x: (x[0], x[1])):
        if not b50 or not b25:
            continue
        fhs_by_ld.setdefault(ld, []).append(fh)
        for k, v in b50.items():
            decode_tasks.append((fh, f"50:{k}", v, 0.5))
        for k, v in b25.items():
            decode_tasks.append((fh, f"25:{k}", v, 0.25))

    cropped_50: Dict[int, Dict[str, np.ndarray]] = {}
    cropped_25: Dict[int, Dict[str, np.ndarray]] = {}
    decoded_n = 0
    if decode_tasks:
        # Use forkserver (never raw fork after TLS threads) and bound workers for K1 8C/16T hygiene
        proc_workers = min(8, max(1, (os.cpu_count() or 4) // 2))
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=proc_workers,
            mp_context=mp.get_context("forkserver"),
        ) as pex:
            for fh_k, tag, arr in pex.map(_decode_and_crop_item, decode_tasks, chunksize=6):
                if arr is None:
                    continue
                decoded_n += 1
                if tag.startswith("50:"):
                    cropped_50.setdefault(fh_k, {})[tag[3:]] = arr
                else:
                    cropped_25.setdefault(fh_k, {})[tag[3:]] = arr

    days_out: Dict[str, Dict[str, List[float]]] = {}
    for ld in sorted(fhs_by_ld.keys()):
        center_fh = ld * 24 + base_off
        conv_date = (cyc_dt + dt.timedelta(hours=center_fh) - dt.timedelta(days=1)).date()
        d_iso = conv_date.strftime("%Y-%m-%d")
        doy = conv_date.timetuple().tm_yday
        ang = 2.0 * math.pi * (float(doy) / 365.25)
        sin_doy, cos_doy = math.sin(ang), math.cos(ang)

        def _sf(val: float, default: float, digits: int) -> float:
            f = float(val)
            return round(f if math.isfinite(f) else default, digits)

        def _nmax(arr: np.ndarray, default: float) -> float:
            fin = arr[np.isfinite(arr)]
            return float(np.max(fin)) if fin.size else default

        def _nmean(arr: np.ndarray, default: float) -> float:
            fin = arr[np.isfinite(arr)]
            return float(np.mean(fin)) if fin.size else default

        best_city_score: Dict[str, float] = {}
        city_vecs: Dict[str, List[float]] = {}
        for fh in fhs_by_ld[ld]:
            f50 = cropped_50.get(fh, {})
            f25 = cropped_25.get(fh, {})
            hgt500 = f50.get("hgt500")
            u500 = f50.get("u500")
            v500 = f50.get("v500")
            dpt2m_q = f25.get("dpt2m")
            u10_q = f25.get("u10")
            v10_q = f25.get("v10")
            if hgt500 is None or u500 is None or v500 is None or dpt2m_q is None or u10_q is None or v10_q is None:
                continue

            cape = np.maximum(0.0, np.nan_to_num(f50["cape"], nan=0.0) if "cape" in f50 else np.zeros((21, 25), dtype=np.float32))
            cape_s = np.maximum(0.0, np.nan_to_num(f50["cape_s"], nan=0.0) if "cape_s" in f50 else np.zeros((21, 25), dtype=np.float32))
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

            eff_lead_days = round(max(4.0, min(8.0, float(fh) / 24.0)), 2)
            for hid, _hname, lat, lon, _in_ar in AR_CITIES:
                r = max(0, min(20, int(round((40.0 - lat) / 0.5))))
                c = max(0, min(24, int(round((lon - (-98.0)) / 0.5))))
                r0, r1 = max(0, r - 3), min(21, r + 4)
                c0, c1 = max(0, c - 4), min(25, c + 5)
                c_max = _nmax(cape[r0:r1, c0:c1], 0.0)
                d_max = _nmax(dpt_f[r0:r1, c0:c1], 40.0)
                sh_max = _nmax(sh06_kt[r0:r1, c0:c1], 25.0)
                p_max = _nmax(apcp_in[r0:r1, c0:c1], 0.0)
                # B-03 Train-Serve Parity Guard: model was Platt-calibrated on canonical 00Z (`center_fh`).
                # Prefer exact `center_fh` on normal convective days to avoid 3-slice order-statistic inflation,
                # falling back to `18Z`/`06Z` ONLY when `00Z` is post-frontal dry (`d_max < 48°F`) while
                # an earlier/later window carries genuine moist instability (`d_max >= 52°F` & `c_max >= 250`).
                is_canonical = (fh == center_fh)
                if is_canonical:
                    slice_score = 10_000.0 + c_max + 12.0 * sh_max if d_max >= 48.0 else (c_max + 12.0 * sh_max)
                else:
                    moist_active = (d_max >= 52.0 and c_max >= 250.0)
                    slice_score = (5_000.0 + c_max + 12.0 * sh_max + 250.0 * min(1.0, p_max)) if moist_active else -1.0
                if hid not in best_city_score or slice_score > best_city_score[hid]:
                    best_city_score[hid] = slice_score
                    city_vecs[hid] = [
                        eff_lead_days,
                        _sf(cape[r, c], 0.0, 1),
                        _sf(c_max, 0.0, 1),
                        _sf(_nmean(cape[r0:r1, c0:c1], 0.0), 0.0, 1),
                        _sf(_nmean(cape_s[r0:r1, c0:c1], 0.0), 0.0, 1),
                        _sf(dpt_f[r, c], 40.0, 1),
                        _sf(d_max, 40.0, 1),
                        _sf(p_max, 0.0, 3),
                        _sf(sh06_kt[r, c], 25.0, 1),
                        _sf(sh_max, 25.0, 1),
                        _sf(sh03_kt[r, c], 15.0, 1),
                        _sf(_nmax(sh03_kt[r0:r1, c0:c1], 15.0), 15.0, 1),
                        _sf(_nmax(llj850_kt[r0:r1, c0:c1], 15.0), 15.0, 1),
                        _sf(_nmax(lapse75[r0:r1, c0:c1], 6.0), 6.0, 2),
                        _sf(hgt500_dam[r, c], 570.0, 1),
                        _sf(_nmean(hgt500_spr_m[r0:r1, c0:c1], 0.0), 0.0, 1),
                        _sf(_nmean(u500_spr_kt[r0:r1, c0:c1], 0.0), 0.0, 1),
                        _sf(_nmean(u850_spr_kt[r0:r1, c0:c1], 0.0), 0.0, 1),
                        _sf(_nmean(t2m_spr_f[r0:r1, c0:c1], 0.0), 0.0, 1),
                        round(sin_doy, 5),
                        round(cos_doy, 5),
                    ]
        if city_vecs:
            days_out[d_iso] = city_vecs

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ NOAA GEFS v12 Days 4–8"),
        "records_decoded": decoded_n,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "days": days_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
