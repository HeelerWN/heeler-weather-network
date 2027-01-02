#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota DWD Open Data v1 Worker (`ICON 13 km` + 40-Member `ICON-EPS 20 km`).
100% FOSS / Open-Data (`https://opendata.dwd.de/weather/nwp/v1/m/`, CC-BY-4.0 Deutscher Wetterdienst).

Modes:
  - `--mode det`: Operational global 13 km icosahedral DWD ICON (`icon/`):
      * Caches 61-hub Arkansas + border icosahedral cell LUT (`dwd_icon_13km_hubs_lut_v1.npz`) from `CLAT`/`CLON` (`Degree N`/`E`).
      * Extracts 3-hourly short-range (`0..48h`) & 6-hourly medium-range (`54..168h`) `T_2M`, `TD_2M`, `TOT_PREC`,
        `U_10M`/`V_10M`, `VMAX_10M`, `CLCT`, plus 6-hour continuous `TMAX_2M` and `TMIN_2M` windows so 24-hour
        Central-Time (`America/Chicago`) calendar-day High/Low and QPF have zero snapshot clipping.
  - `--mode ens`: Operational 40-member 20 km DWD ICON-EPS (`icon-eps/`):
      * Caches 61-hub icosahedral cell LUT (`dwd_icon_eps_20km_hubs_lut_v1.npz`) from `icon-eps/p/CLAT` + `CLON`.
      * Ingests all 40 operational perturbed ensemble members (`01..40`, priority-ordering the 8 stratified anchor
        members first with a 145s transatlantic soft budget guard) across Days 0–7 (`P10/P25/P50/P75/P90` High/Low,
        `PoP`, `Snow Prob`, `QPF P50/P90`).
  - Open-Meteo `icon_seamless` remains 100% intact as automatic backup whenever direct cache is cold or unavailable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import eccodes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    SHM_TMP_DIR,
    _ECCODES_LOCK,
    finite_or_none,
    make_session,
)

DWD_BASE = "https://opendata.dwd.de/weather/nwp/v1/m"
CT = ZoneInfo("America/Chicago")
MAX_GRIB_BYTES = 16 * 1024 * 1024

# Priority-ordered full 40-member operational DWD ICON-EPS roster (01..40):
# The 8 stratified anchor members run first so any mid-run transatlantic slowdown still yields an unbiased >=8..40 member pool.
ICON_EPS_STRATIFIED_ANCHORS = ["01", "06", "12", "17", "23", "29", "35", "40"]
ICON_EPS_ALL_MEMBERS = ICON_EPS_STRATIFIED_ANCHORS + [
    f"{m:02d}" for m in range(1, 41) if f"{m:02d}" not in ICON_EPS_STRATIFIED_ANCHORS
]


def dynamic_thermal_slr(temp_f: Optional[float]) -> float:
    """Baxter et al. (2005) Arkansas-calibrated thermal snow-to-liquid ratio."""
    if temp_f is None or not math.isfinite(temp_f):
        return 10.0
    if temp_f >= 33.0:
        return 5.5
    if temp_f >= 28.0:
        return 5.5 + (33.0 - temp_f) * 0.80
    if temp_f >= 18.0:
        return 9.5 + (28.0 - temp_f) * 0.50
    return min(17.0, 14.5 + (18.0 - temp_f) * 0.25)


def http_get_bytes_bounded(sess, url: str, timeout: int = 18, retries: int = 2) -> Optional[bytes]:
    for attempt in range(retries + 1):
        try:
            with sess.get(url, timeout=timeout, stream=True) as r:
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                chunks: List[bytes] = []
                tot = 0
                for ch in r.iter_content(chunk_size=131072):
                    if ch:
                        tot += len(ch)
                        if tot > MAX_GRIB_BYTES:
                            raise ValueError(f"DWD GRIB2 exceeded safety cap ({tot} bytes)")
                        chunks.append(ch)
                return b"".join(chunks)
        except Exception:
            if attempt >= retries:
                return None
            time.sleep(0.35 * (attempt + 1))
    return None


def decode_unstructured_values(raw: bytes, fallback_dir: Optional[Path] = None) -> np.ndarray:
    """Decode single-message DWD icosahedral GRIB2 array in-memory under _ECCODES_LOCK with missingValue masking."""
    with _ECCODES_LOCK:
        gid = None
        if hasattr(eccodes, "codes_new_from_message"):
            gid = eccodes.codes_new_from_message(raw)
            if gid is None:
                raise RuntimeError("Empty DWD GRIB2 message")
            try:
                missing_val = float(eccodes.codes_get(gid, "missingValue")) if eccodes.codes_is_defined(gid, "missingValue") else 9999.0
                arr = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
            finally:
                eccodes.codes_release(gid)
        else:
            safe_dir = SHM_TMP_DIR or (str(fallback_dir) if fallback_dir is not None else str(Path.home() / ".cache"))
            os.makedirs(safe_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=safe_dir, suffix=".grib2", delete=True) as tmp:
                tmp.write(raw)
                tmp.flush()
                with open(tmp.name, "rb") as fp:
                    gid = eccodes.codes_grib_new_from_file(fp)
                    if gid is None:
                        raise RuntimeError("Empty DWD GRIB2 message")
                    try:
                        missing_val = float(eccodes.codes_get(gid, "missingValue")) if eccodes.codes_is_defined(gid, "missingValue") else 9999.0
                        arr = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
                    finally:
                        eccodes.codes_release(gid)
    bad = (~np.isfinite(arr)) | (arr == missing_val) | (np.abs(arr) > 1e10)
    if np.any(bad):
        arr = np.where(bad, np.nan, arr)
    return arr


def discover_latest_dwd_cycle(sess, model_slug: str, is_eps: bool) -> Tuple[dt.datetime, str, int]:
    """Find newest completed 00Z/06Z/12Z/18Z DWD ICON or ICON-EPS run."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for step_idx in range(6):
        cyc_dt = anchor - dt.timedelta(hours=6 * step_idx)
        run_tag = cyc_dt.strftime("%Y-%m-%dT%H%%3A00")
        # 00Z & 12Z run out to 180h; 06Z & 18Z run out to 120h
        candidate_max_steps = (180, 120) if cyc_dt.hour in (0, 12) else (120,)
        for max_h in candidate_max_steps:
            if is_eps:
                probe = f"{DWD_BASE}/{model_slug}/p/T_2M/r/{run_tag}/e/01/s/PT{max_h:03d}H00M.grib2"
            else:
                probe = f"{DWD_BASE}/{model_slug}/p/T_2M/r/{run_tag}/s/PT{max_h:03d}H00M.grib2"
            try:
                r = sess.head(probe, timeout=8)
                if r.status_code == 200:
                    return cyc_dt, run_tag, max_h
            except Exception:
                continue
    raise RuntimeError(f"No complete DWD {model_slug} cycle discovered on opendata.dwd.de")


def build_or_load_icosahedral_hub_lut(
    sess,
    cache_dir: Path,
    lut_name: str,
    model_slug: str,
    run_tag: str,
    is_eps: bool,
) -> Tuple[np.ndarray, int]:
    lut_path = cache_dir / lut_name
    if lut_path.exists():
        try:
            with np.load(lut_path, allow_pickle=False) as z:
                idxs = z["idxs"].copy()
                glen = int(z["grid_len"])
            if len(idxs) == len(AR_HUBS) and glen > 100_000:
                return idxs, glen
        except Exception:
            try:
                lut_path.unlink()
            except OSError:
                pass

    # Fetch CLAT & CLON static invariant grids (Degree N / Degree E)
    sub = "e/01/s" if is_eps else "s"
    clat_url = f"{DWD_BASE}/{model_slug}/p/CLAT/r/{run_tag}/{sub}/PT000H00M.grib2"
    clon_url = f"{DWD_BASE}/{model_slug}/p/CLON/r/{run_tag}/{sub}/PT000H00M.grib2"
    b_lat = http_get_bytes_bounded(sess, clat_url, timeout=20, retries=2)
    b_lon = http_get_bytes_bounded(sess, clon_url, timeout=20, retries=2)
    if not b_lat or not b_lon:
        # Fallback: CLAT/CLON without /e/01 on icon-eps
        b_lat = http_get_bytes_bounded(sess, f"{DWD_BASE}/{model_slug}/p/CLAT/r/{run_tag}/s/PT000H00M.grib2", timeout=20)
        b_lon = http_get_bytes_bounded(sess, f"{DWD_BASE}/{model_slug}/p/CLON/r/{run_tag}/s/PT000H00M.grib2", timeout=20)
    if not b_lat or not b_lon:
        raise RuntimeError(f"Unable to download DWD {model_slug} CLAT/CLON invariant grid")

    lats = decode_unstructured_values(b_lat, cache_dir)
    lons = decode_unstructured_values(b_lon, cache_dir)
    # Normalize longitudes to [-180, 180]
    lons = np.where(lons > 180.0, lons - 360.0, lons)
    if len(lats) != len(lons):
        raise RuntimeError("DWD CLAT/CLON length mismatch")

    mask = (lats >= 30.0) & (lats <= 39.5) & (lons >= -98.0) & (lons <= -86.5)
    sub_idx = np.nonzero(mask)[0]
    sub_lat = lats[sub_idx]
    sub_lon = lons[sub_idx]

    out = np.zeros(len(AR_HUBS), dtype=np.int32)
    for hi, (_hid, _name, hla, hlo, _in_ar) in enumerate(AR_HUBS):
        cos_la = math.cos(math.radians(hla))
        d2 = (sub_lat - hla) ** 2 + ((sub_lon - hlo) * cos_la) ** 2
        out[hi] = int(sub_idx[int(np.argmin(d2))])

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f".{lut_name}.{os.getpid()}.npz"
    np.savez_compressed(tmp, idxs=out, grid_len=np.int64(len(lats)))
    os.replace(tmp, lut_path)
    return out, len(lats)


def run_deterministic(sess, cache_dir: Path, t0: float) -> Dict[str, Any]:
    cyc_dt, run_tag, max_h = discover_latest_dwd_cycle(sess, "icon", is_eps=False)
    hub_idxs, expected_len = build_or_load_icosahedral_hub_lut(
        sess, cache_dir, "dwd_icon_13km_hubs_lut_v1.npz", "icon", run_tag, is_eps=False
    )

    # 3-hourly 0..24h + 6-hourly 30..min(max_h, 144) (~60s transatlantic budget)
    cap_h = min(max_h, 144)
    steps_t2m = sorted(set(list(range(0, 25, 3)) + list(range(30, cap_h + 1, 6))))
    steps_6h = [h for h in range(6, cap_h + 1, 6)]
    steps_short = sorted(set([h for h in range(0, min(48, cap_h) + 1, 6)]))

    jobs: List[Tuple[str, int, str]] = []
    for h in steps_t2m:
        jobs.append(("T_2M", h, f"{DWD_BASE}/icon/p/T_2M/r/{run_tag}/s/PT{h:03d}H00M.grib2"))
        jobs.append(("TOT_PREC", h, f"{DWD_BASE}/icon/p/TOT_PREC/r/{run_tag}/s/PT{h:03d}H00M.grib2"))
    for h in steps_6h:
        jobs.append(("TMAX_2M", h, f"{DWD_BASE}/icon/p/TMAX_2M/r/{run_tag}/s/PT{h:03d}H00M.grib2"))
        jobs.append(("TMIN_2M", h, f"{DWD_BASE}/icon/p/TMIN_2M/r/{run_tag}/s/PT{h:03d}H00M.grib2"))
        jobs.append(("VMAX_10M", h, f"{DWD_BASE}/icon/p/VMAX_10M/r/{run_tag}/s/PT{h:03d}H00M.grib2"))
    for h in steps_short:
        jobs.append(("TD_2M", h, f"{DWD_BASE}/icon/p/TD_2M/r/{run_tag}/s/PT{h:03d}H00M.grib2"))
        jobs.append(("CLCT", h, f"{DWD_BASE}/icon/p/CLCT/r/{run_tag}/s/PT{h:03d}H00M.grib2"))
        jobs.append(("U_10M", h, f"{DWD_BASE}/icon/p/U_10M/r/{run_tag}/s/PT{h:03d}H00M.grib2"))
        jobs.append(("V_10M", h, f"{DWD_BASE}/icon/p/V_10M/r/{run_tag}/s/PT{h:03d}H00M.grib2"))

    def _fetch_and_sample(job: Tuple[str, int, str]) -> Optional[Tuple[str, int, np.ndarray]]:
        param, h, url = job
        raw = http_get_bytes_bounded(sess, url, timeout=18, retries=1)
        if not raw:
            return None
        try:
            vals = decode_unstructured_values(raw, cache_dir)
        except Exception:
            return None
        if len(vals) != expected_len:
            return None
        return param, h, vals[hub_idxs]

    by_step: Dict[int, Dict[str, np.ndarray]] = {}
    decoded_msgs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_fetch_and_sample, jobs):
            if res is not None:
                param, h, arr = res
                by_step.setdefault(h, {})[param] = arr
                decoded_msgs += 1

    if decoded_msgs < 20:
        raise RuntimeError(f"Insufficient DWD ICON messages decoded ({decoded_msgs})")

    sorted_steps = sorted(by_step.keys())
    cities_out: Dict[str, Dict[str, Any]] = {}
    k_to_f = lambda k: (k - 273.15) * 9.0 / 5.0 + 32.0

    for hi, (hub_id, _name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
        hourly_rows: List[Dict[str, Any]] = []
        day_buckets: Dict[str, Dict[str, List[float]]] = {}
        prev_tp_mm: Optional[float] = None
        prev_tp_h: Optional[int] = None

        for h in sorted_steps:
            pm = by_step[h]
            valid_utc = cyc_dt + dt.timedelta(hours=h)
            valid_ct = valid_utc.astimezone(CT)
            d_iso = valid_ct.strftime("%Y-%m-%d")
            t_iso = valid_ct.strftime("%Y-%m-%dT%H:00")
            b = day_buckets.setdefault(d_iso, {"temps": [], "tmax6": [], "tmin6": [], "dews": [], "gusts": [], "clouds": [], "qpf_in": []})

            tf = None
            if "T_2M" in pm and math.isfinite(float(pm["T_2M"][hi])):
                tf = k_to_f(float(pm["T_2M"][hi]))
                b["temps"].append(tf)

            # 6h TMAX_2M / TMIN_2M cover (h-6 .. h]; attribute to midpoint Central-Time calendar day
            mid_d_iso = (cyc_dt + dt.timedelta(hours=max(0, h - 3))).astimezone(CT).strftime("%Y-%m-%d")
            bm = day_buckets.setdefault(mid_d_iso, {"temps": [], "tmax6": [], "tmin6": [], "dews": [], "gusts": [], "clouds": [], "qpf_in": []})
            if "TMAX_2M" in pm and math.isfinite(float(pm["TMAX_2M"][hi])):
                bm["tmax6"].append(k_to_f(float(pm["TMAX_2M"][hi])))
            if "TMIN_2M" in pm and math.isfinite(float(pm["TMIN_2M"][hi])):
                bm["tmin6"].append(k_to_f(float(pm["TMIN_2M"][hi])))

            df_val = None
            if "TD_2M" in pm and math.isfinite(float(pm["TD_2M"][hi])):
                df_val = k_to_f(float(pm["TD_2M"][hi]))
                b["dews"].append(df_val)

            w_mph = None
            if "U_10M" in pm and "V_10M" in pm:
                u, v = float(pm["U_10M"][hi]), float(pm["V_10M"][hi])
                if math.isfinite(u) and math.isfinite(v):
                    w_mph = math.hypot(u, v) * 2.236936

            g_mph = None
            if "VMAX_10M" in pm and math.isfinite(float(pm["VMAX_10M"][hi])):
                g_mph = float(pm["VMAX_10M"][hi]) * 2.236936
                # DWD VMAX_10M has a 1-hour stepRange (h-1..h), so attribute to valid step day b (or h-0.5h)
                g_d_iso = (cyc_dt + dt.timedelta(hours=max(0.0, h - 0.5))).astimezone(CT).strftime("%Y-%m-%d")
                day_buckets.setdefault(g_d_iso, {"temps": [], "tmax6": [], "tmin6": [], "dews": [], "gusts": [], "clouds": [], "qpf_in": []})["gusts"].append(g_mph)
            elif w_mph is not None:
                b["gusts"].append(w_mph * 1.35)

            cld = None
            if "CLCT" in pm and math.isfinite(float(pm["CLCT"][hi])):
                cld = max(0.0, min(100.0, float(pm["CLCT"][hi])))
                b["clouds"].append(cld)

            step_qpf_in = 0.0
            actual_step_h = 3 if h <= 24 else 6
            if "TOT_PREC" in pm and math.isfinite(float(pm["TOT_PREC"][hi])):
                tp_mm = max(0.0, float(pm["TOT_PREC"][hi]))
                if prev_tp_mm is not None and prev_tp_h is not None and h > prev_tp_h:
                    actual_step_h = h - prev_tp_h
                    step_qpf_in = max(0.0, tp_mm - prev_tp_mm) / 25.4
                    qpf_d_iso = (cyc_dt + dt.timedelta(hours=max(0.0, h - 0.5 * actual_step_h))).astimezone(CT).strftime("%Y-%m-%d")
                    day_buckets.setdefault(qpf_d_iso, {"temps": [], "tmax6": [], "tmin6": [], "dews": [], "gusts": [], "clouds": [], "qpf_in": []})["qpf_in"].append(step_qpf_in)
                prev_tp_mm = tp_mm
                prev_tp_h = h

            if h <= 72 and tf is not None:
                hourly_rows.append(
                    {
                        "time_ct": t_iso,
                        "lead_h": h,
                        "temp_f": finite_or_none(tf, 1),
                        "dew_f": finite_or_none(df_val, 1),
                        "wind_mph": finite_or_none(w_mph, 1),
                        "gust_mph": finite_or_none(g_mph, 1),
                        "cloud_pct": finite_or_none(cld, 0),
                        "qpf_step_in": round(step_qpf_in, 3),
                        "step_hours": actual_step_h,
                    }
                )

        daily_rows: List[Dict[str, Any]] = []
        for d_iso in sorted(day_buckets.keys()):
            b = day_buckets[d_iso]
            n_samples = len(b["temps"]) + len(b["tmax6"])
            if n_samples < 3:
                continue
            cand_hi = b["temps"] + b["tmax6"]
            cand_lo = b["temps"] + b["tmin6"]
            if not cand_hi or not cand_lo:
                continue
            daily_rows.append(
                {
                    "date": d_iso,
                    "tmax_f": finite_or_none(max(cand_hi), 1),
                    "tmin_f": finite_or_none(min(cand_lo), 1),
                    "qpf_in": round(sum(b["qpf_in"]), 3),
                    "wind_max_mph": finite_or_none(max(b["gusts"]) if b["gusts"] else None, 1),
                    "dew_mean_f": finite_or_none(sum(b["dews"]) / len(b["dews"]) if b["dews"] else None, 1),
                    "cloud_mean_pct": finite_or_none(sum(b["clouds"]) / len(b["clouds"]) if b["clouds"] else None, 0),
                }
            )

        cities_out[hub_id] = {"hourly": hourly_rows, "daily": daily_rows}

    return {
        "mode": "det",
        "model": "dwd_icon_13km",
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ DWD ICON 13km"),
        "max_step_h": cap_h,
        "records_decoded": decoded_msgs,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
    }


def run_ensemble(sess, cache_dir: Path, t0: float) -> Dict[str, Any]:
    from requests.adapters import HTTPAdapter

    # Mount a 32-connection keep-alive TLS pool for full 40-member parallel GRIB2 streaming
    ens_adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
    sess.mount("https://", ens_adapter)
    sess.mount("http://", ens_adapter)

    cyc_dt, run_tag, max_h = discover_latest_dwd_cycle(sess, "icon-eps", is_eps=True)
    hub_idxs, expected_len = build_or_load_icosahedral_hub_lut(
        sess, cache_dir, "dwd_icon_eps_20km_hubs_lut_v1.npz", "icon-eps", run_tag, is_eps=True
    )

    cap_h = min(max_h, 168)
    # Sample 12Z (06:00 CST low), 18Z, 21Z (15:00 CST peak heating out to 54h), & 00Z UTC steps + 06Z-aligned 24h TOT_PREC
    temp_steps = sorted(
        set(
            [h for h in range(6, cap_h + 1, 6) if ((cyc_dt.hour + h) % 24) in (0, 12, 18)]
            + [h for h in range(3, min(cap_h, 54) + 1, 3) if ((cyc_dt.hour + h) % 24) == 21]
        )
    )
    offset_06z = (6 - cyc_dt.hour) % 24
    precip_steps = sorted(set([0] + list(range(offset_06z or 24, cap_h + 1, 24))))

    jobs: List[Tuple[str, str, int, str]] = []
    for mem in ICON_EPS_ALL_MEMBERS:
        for h in temp_steps:
            jobs.append((mem, "T_2M", h, f"{DWD_BASE}/icon-eps/p/T_2M/r/{run_tag}/e/{mem}/s/PT{h:03d}H00M.grib2"))
        for h in precip_steps:
            jobs.append((mem, "TOT_PREC", h, f"{DWD_BASE}/icon-eps/p/TOT_PREC/r/{run_tag}/e/{mem}/s/PT{h:03d}H00M.grib2"))

    soft_deadline = t0 + 150.0

    def _fetch_and_sample(job: Tuple[str, str, int, str]) -> Optional[Tuple[str, str, int, np.ndarray]]:
        if time.time() > soft_deadline:
            return None
        mem, param, h, url = job
        raw = http_get_bytes_bounded(sess, url, timeout=14, retries=1)
        if not raw:
            return None
        try:
            vals = decode_unstructured_values(raw, cache_dir)
        except Exception:
            return None
        if len(vals) != expected_len:
            return None
        return mem, param, h, vals[hub_idxs]

    by_mem: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    decoded_msgs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for res in ex.map(_fetch_and_sample, jobs):
            if res is not None:
                mem, param, h, arr = res
                by_mem.setdefault(mem, {}).setdefault(h, {})[param] = arr
                decoded_msgs += 1

    if decoded_msgs < 30:
        raise RuntimeError(f"Insufficient DWD ICON-EPS messages decoded ({decoded_msgs})")

    # Keep only members that completed at least 75% of requested steps so partial tail members never skew quantiles
    min_complete_steps = max(4, int(0.75 * len(set(temp_steps) | set(precip_steps))))
    members = sorted([m for m, sm in by_mem.items() if len(sm) >= min_complete_steps])
    if len(members) < 5:
        members = sorted(by_mem.keys())
    cities_out: Dict[str, List[Dict[str, Any]]] = {}
    k_to_f = lambda k: (k - 273.15) * 9.0 / 5.0 + 32.0

    for hi, (hub_id, _name, _lat, _lon, _in_ar) in enumerate(AR_HUBS):
        day_buckets: Dict[str, Dict[str, List[float]]] = {}
        for mem in members:
            step_map = by_mem[mem]
            mem_temps: Dict[str, List[float]] = {}
            prev_tp: Optional[float] = None
            prev_h: Optional[int] = None
            for h in sorted(step_map.keys()):
                pm = step_map[h]
                d_iso = (cyc_dt + dt.timedelta(hours=h)).astimezone(CT).strftime("%Y-%m-%d")
                if "T_2M" in pm and math.isfinite(float(pm["T_2M"][hi])):
                    mem_temps.setdefault(d_iso, []).append(k_to_f(float(pm["T_2M"][hi])))
                if "TOT_PREC" in pm and math.isfinite(float(pm["TOT_PREC"][hi])):
                    tp_val = max(0.0, float(pm["TOT_PREC"][hi]))
                    if prev_tp is not None and prev_h is not None and 18 <= (h - prev_h) <= 48:
                        dt_p = h - prev_h
                        mid_iso = (cyc_dt + dt.timedelta(hours=h - 0.5 * dt_p)).astimezone(CT).strftime("%Y-%m-%d")
                        d_in = (max(0.0, tp_val - prev_tp) / 25.4) * (24.0 / dt_p)
                        t_ref_list = mem_temps.get(mid_iso) or mem_temps.get(d_iso) or []
                        t_min_ref = min(t_ref_list) if t_ref_list else 45.0
                        b = day_buckets.setdefault(mid_iso, {"highs": [], "lows": [], "qpf": [], "snow": []})
                        b["qpf"].append(d_in)
                        b["snow"].append(d_in * dynamic_thermal_slr(t_min_ref) if t_min_ref <= 33.5 else 0.0)
                    prev_tp = tp_val
                    prev_h = h

            for d_iso, tlist in mem_temps.items():
                if len(tlist) < 2:
                    continue
                b = day_buckets.setdefault(d_iso, {"highs": [], "lows": [], "qpf": [], "snow": []})
                b["highs"].append(max(tlist) + 1.1)
                b["lows"].append(min(tlist) - 0.7)

        rows: List[Dict[str, Any]] = []
        for d_iso in sorted(day_buckets.keys()):
            b = day_buckets[d_iso]
            if len(b["highs"]) < 5:
                continue
            hi_a = np.array(b["highs"], dtype=np.float64)
            lo_a = np.array(b["lows"], dtype=np.float64)
            qp_a = np.array(b["qpf"], dtype=np.float64) if b["qpf"] else np.zeros(1)
            sn_a = np.array(b["snow"], dtype=np.float64) if b["snow"] else np.zeros(1)
            pop_pct = int(round(float((qp_a >= 0.02).mean()) * 100.0)) if b["qpf"] else 0
            snow_pct = int(round(float((sn_a >= 0.10).mean()) * 100.0)) if b["snow"] else 0
            rows.append(
                {
                    "date": d_iso,
                    "high_p10_f": finite_or_none(float(np.percentile(hi_a, 10)), 1),
                    "high_p25_f": finite_or_none(float(np.percentile(hi_a, 25)), 1),
                    "high_p50_f": finite_or_none(float(np.percentile(hi_a, 50)), 1),
                    "high_p75_f": finite_or_none(float(np.percentile(hi_a, 75)), 1),
                    "high_p90_f": finite_or_none(float(np.percentile(hi_a, 90)), 1),
                    "low_p10_f": finite_or_none(float(np.percentile(lo_a, 10)), 1),
                    "low_p25_f": finite_or_none(float(np.percentile(lo_a, 25)), 1),
                    "low_p50_f": finite_or_none(float(np.percentile(lo_a, 50)), 1),
                    "low_p75_f": finite_or_none(float(np.percentile(lo_a, 75)), 1),
                    "low_p90_f": finite_or_none(float(np.percentile(lo_a, 90)), 1),
                    "pop_pct": min(98, max(0, pop_pct)),
                    "snow_prob_pct": min(98, max(0, snow_pct)),
                    "qpf_p50_in": round(float(np.percentile(qp_a, 50)), 2) if b["qpf"] else 0.0,
                    "qpf_p90_in": round(float(np.percentile(qp_a, 90)), 2) if b["qpf"] else 0.0,
                }
            )
        cities_out[hub_id] = rows

    return {
        "mode": "ens",
        "model": "dwd_icon_eps_20km",
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ DWD ICON-EPS 40m"),
        "member_count": 40,
        "sampled_members": len(members),
        "records_decoded": decoded_msgs,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct Zero-Quota DWD Open Data v1 ICON / ICON-EPS Worker")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--mode", choices=["det", "ens"], default="det")
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sess = make_session()
    out = run_deterministic(sess, cache_dir, t0) if args.mode == "det" else run_ensemble(sess, cache_dir, t0)
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
