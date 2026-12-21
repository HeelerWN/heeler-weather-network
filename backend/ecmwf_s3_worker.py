#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 ECMWF IFS 0.25° Upper-Air & PWAT Extractor.
100% FOSS / Open-Data (`s3://ecmwf-forecasts`, CC-BY-4.0 ECMWF Open Data).

Extracts critical Arkansas upper-air thermodynamics & moisture fields NOT available in standard
surface feeds:
  - 925 / 850 / 700 / 500 hPa Temperatures (`t`) + 2m Temp (`2t`) -> Exact Arkansas Winter Warm-Nose
    classification (Freezing Rain vs. Sleet vs. Snow!) & 700–500 mb EML Mid-Level Lapse Rates (°C/km)
  - 850 hPa Winds (`u`, `v`) -> Low-Level Jet (LLJ) speed in knots (nocturnal tornado fuel!)
  - 500 hPa Winds & Height (`u`, `v`, `gh`) -> Mid-level trough & jet dynamics
  - Total Column Water Vapor (`tcwv`) -> Precipitable Water (PWAT in inches + % of AR monthly normal)
    for flash-flood moisture assessment across all 49 Arkansas hubs (12h–120h).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import eccodes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    finite_or_none,
    http_get_range,
    make_session,
    parallel_decode_regular_grid_blobs,
)

ECMWF_BASES = [
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]
CT = ZoneInfo("America/Chicago")

# Monthly climatological mean PWAT (inches) for Central Arkansas (KLZK RAOB climo)
AR_MONTHLY_CLIMO_PWAT_IN = {
    1: 0.60, 2: 0.68, 3: 0.85, 4: 1.05, 5: 1.32, 6: 1.62,
    7: 1.78, 8: 1.72, 9: 1.45, 10: 1.08, 11: 0.82, 12: 0.66,
}

STEPS = [12, 24, 36, 48, 72, 96, 120]

WANTED_FIELDS = {
    ("sfc", "", "2t"): "t2m",
    ("sfc", "", "tcwv"): "tcwv",
    ("pl", "925", "t"): "t925",
    ("pl", "850", "t"): "t850",
    ("pl", "700", "t"): "t700",
    ("pl", "500", "t"): "t500",
    ("pl", "700", "gh"): "gh700",
    ("pl", "500", "gh"): "gh500",
    ("pl", "850", "u"): "u850",
    ("pl", "850", "v"): "v850",
    ("pl", "500", "u"): "u500",
    ("pl", "500", "v"): "v500",
}


def discover_latest_ecmwf_cycle(sess) -> Tuple[dt.datetime, str, str]:
    """Find newest completed 00Z/12Z ECMWF IFS 0.25° operational run on ECMWF Open Data / AWS S3."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = 12 if now_utc.hour >= 12 else 0
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for base in ECMWF_BASES:
        for step in range(5):
            cyc_dt = anchor - dt.timedelta(hours=12 * step)
            ymd = cyc_dt.strftime("%Y%m%d")
            hh = cyc_dt.strftime("%H")
            prefix = f"{base}/{ymd}/{hh}z/ifs/0p25/oper"
            stamp = f"{ymd}{hh}0000"
            probe = f"{prefix}/{stamp}-72h-oper-fc.index"
            try:
                r = sess.head(probe, timeout=8)
                if r.status_code == 200:
                    return cyc_dt, prefix, stamp
            except Exception:
                continue
    raise RuntimeError("No complete ECMWF IFS 0.25° cycle found on ECMWF Open Data / AWS S3")


def parse_ecmwf_index(text: str) -> Dict[str, Tuple[int, int]]:
    wanted: Dict[str, Tuple[int, int]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        levtype = str(obj.get("levtype", ""))
        levelist = str(obj.get("levelist", ""))
        param = str(obj.get("param", ""))
        key = WANTED_FIELDS.get((levtype, levelist, param))
        if key and key not in wanted:
            off = int(obj["_offset"])
            ln = int(obj["_length"])
            wanted[key] = (off, off + ln - 1)
    return wanted


def decode_ecmwf_hub_samples(blob: bytes) -> np.ndarray:
    """Decode a single regular 0.25° lat/lon ECMWF GRIB2 message and sample all 49 AR hubs."""
    gid = eccodes.codes_new_from_message(blob)
    try:
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
        lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
        dlat = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
        dlon = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
        j_pos = int(eccodes.codes_get(gid, "jScansPositively"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        grid = vals.reshape((nj, ni))
    finally:
        eccodes.codes_release(gid)

    out = np.empty(len(AR_HUBS), dtype=np.float64)
    for idx, (_hid, _name, lat, lon, _in_ar) in enumerate(AR_HUBS):
        # Convert hub lon into grid's longitude convention ([0, 360) or [-180, 180])
        if lon0 >= 0.0:
            qlon = lon % 360.0
            c_f = (qlon - lon0) / dlon
        else:
            c_f = (lon - lon0) / dlon
        r_f = ((lat - lat0) / dlat) if j_pos else ((lat0 - lat) / dlat)
        r0 = max(0, min(nj - 2, int(math.floor(r_f))))
        c0 = int(math.floor(c_f)) % ni
        c1 = (c0 + 1) % ni
        fr = max(0.0, min(1.0, r_f - r0))
        fc = max(0.0, min(1.0, c_f - math.floor(c_f)))
        v = (
            grid[r0, c0] * (1.0 - fr) * (1.0 - fc)
            + grid[r0, c1] * (1.0 - fr) * fc
            + grid[r0 + 1, c0] * fr * (1.0 - fc)
            + grid[r0 + 1, c1] * fr * fc
        )
        out[idx] = v
    return out


def classify_winter_column(t_sfc_c: float, t925_c: float, t850_c: float, t700_c: float) -> str:
    """Physical Arkansas vertical thermal profile classification for precipitation type."""
    if t_sfc_c > 2.0:
        return "Rain"
    warm_nose = max(t925_c, t850_c, t700_c)
    if t_sfc_c <= 0.5:
        if warm_nose >= 1.2:
            # Deep cold sub-freezing refreezing layer at 925 hPa favors sleet pellets over freezing rain
            if t925_c <= -2.5 and t850_c >= 0.5:
                return "Sleet"
            return "Freezing Rain"
        if warm_nose > 0.0:
            return "Wintry Mix"
        return "Snow"
    # Marginal surface temp (0.5°C..2.0°C)
    if warm_nose <= -0.5 and t850_c <= -1.5:
        return "Snow"
    if warm_nose >= 1.5:
        return "Rain"
    return "Wintry Mix"


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct AWS S3 ECMWF IFS 0.25° Upper-Air/Warm-Nose/PWAT Extractor")
    ap.add_argument("--cache-dir", required=False, default="/tmp")
    _args = ap.parse_args()

    sess = make_session()
    cyc_dt, prefix, stamp = discover_latest_ecmwf_cycle(sess)

    def _fetch_idx(step: int):
        grib_url = f"{prefix}/{stamp}-{step}h-oper-fc.grib2"
        idx_url = f"{prefix}/{stamp}-{step}h-oper-fc.index"
        for attempt in range(4):
            try:
                r = sess.get(idx_url, timeout=12)
                if r.status_code == 200:
                    return step, grib_url, parse_ecmwf_index(r.text)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(0.4 * (2 ** attempt))
                    continue
                return step, grib_url, {}
            except Exception:
                time.sleep(0.4 * (2 ** attempt))
        return step, grib_url, {}

    step_idxs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_fetch_idx, STEPS):
            if res[2]:
                step_idxs.append(res)

    if not step_idxs:
        raise RuntimeError("No ECMWF IFS 0.25° index records matched")

    jobs = []
    for step, url, fld_map in step_idxs:
        for fld, rng in fld_map.items():
            jobs.append((step, fld, url, rng))

    blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18, 3): (step, fld) for step, fld, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                blobs[key] = fut.result()
            except Exception:
                continue

    # step -> fld -> array[49] (decoded in parallel across 8 Ryzen cores!)
    grid_vals: Dict[int, Dict[str, np.ndarray]] = {}
    decoded_map = parallel_decode_regular_grid_blobs(sorted(blobs.items()), max_workers=8)
    decoded_count = len(decoded_map)
    for (step, fld), arr in decoded_map.items():
        grid_vals.setdefault(step, {})[fld] = arr

    if not grid_vals:
        raise RuntimeError("No ECMWF IFS 0.25° GRIB2 messages decoded")

    climo_pwat = AR_MONTHLY_CLIMO_PWAT_IN.get(cyc_dt.month, 1.0)
    cities_out: Dict[str, Dict[str, Any]] = {}
    ar_max_pwat_in = 0.0
    ar_max_pwat_city: Optional[str] = None
    ar_max_llj_kt = 0
    ar_max_lapse = 0.0
    ar_warm_nose_cities: List[str] = []

    for hi, (hub_id, hub_name, _lat, _lon, in_ar) in enumerate(AR_HUBS):
        peak_pwat_in = 0.0
        peak_llj_kt = 0.0
        peak_lapse_c_km = 0.0
        min_t_sfc_c = 99.0
        warm_nose_at_coldest_c: Optional[float] = None
        winter_col = "Rain"
        day_profiles: Dict[str, Dict[str, Any]] = {}

        for step in sorted(grid_vals.keys()):
            fm = grid_vals[step]
            def _g(k: str) -> Optional[float]:
                arr = fm.get(k)
                if arr is None:
                    return None
                v = float(arr[hi])
                return v if math.isfinite(v) else None

            t2m_k = _g("t2m")
            t925_k = _g("t925")
            t850_k = _g("t850")
            t700_k = _g("t700")
            t500_k = _g("t500")
            gh700 = _g("gh700")
            gh500 = _g("gh500")
            u850 = _g("u850") or 0.0
            v850 = _g("v850") or 0.0
            tcwv = _g("tcwv")

            t2m_c = (t2m_k - 273.15) if t2m_k is not None else 15.0
            t925_c = (t925_k - 273.15) if t925_k is not None else t2m_c - 3.0
            t850_c = (t850_k - 273.15) if t850_k is not None else t2m_c - 6.0
            t700_c = (t700_k - 273.15) if t700_k is not None else t2m_c - 14.0
            t500_c = (t500_k - 273.15) if t500_k is not None else t2m_c - 28.0

            pwat_in = (max(0.0, tcwv) / 25.4) if tcwv is not None else 0.0
            llj_kt = math.hypot(u850, v850) * 1.94384

            lapse = 5.5
            if gh500 is not None and gh700 is not None:
                dz = gh500 - gh700
                if dz > 15000.0:
                    dz /= 9.80665
                if dz > 500.0:
                    lapse = (t700_c - t500_c) / (dz / 1000.0)

            step_col = classify_winter_column(t2m_c, t925_c, t850_c, t700_c)
            warm_nose_c = max(t925_c, t850_c, t700_c)

            if step <= 72:
                peak_pwat_in = max(peak_pwat_in, pwat_in)
                peak_llj_kt = max(peak_llj_kt, llj_kt)
                peak_lapse_c_km = max(peak_lapse_c_km, lapse)
                if t2m_c < min_t_sfc_c:
                    min_t_sfc_c = t2m_c
                    warm_nose_at_coldest_c = warm_nose_c
                    winter_col = step_col
                elif step_col == "Freezing Rain" and winter_col != "Freezing Rain":
                    winter_col = "Freezing Rain"
                    warm_nose_at_coldest_c = warm_nose_c

            valid_ct = (cyc_dt + dt.timedelta(hours=step)).astimezone(CT)
            d_iso = valid_ct.strftime("%Y-%m-%d")
            prev = day_profiles.get(d_iso)
            priority = {"Freezing Rain": 4, "Sleet": 3, "Wintry Mix": 2, "Snow": 1, "Rain": 0}
            if prev is None or priority.get(step_col, 0) > priority.get(prev["winter_profile"], 0):
                day_profiles[d_iso] = {
                    "date": d_iso,
                    "winter_profile": step_col,
                    "t850_c": round(t850_c, 1),
                    "t925_c": round(t925_c, 1),
                    "warm_nose_c": round(warm_nose_c, 1),
                    "pwat_in": round(pwat_in, 2),
                    "llj_850_kt": int(round(llj_kt)),
                    "lapse_700_500_c_km": round(lapse, 2),
                }
            else:
                prev["pwat_in"] = round(max(prev["pwat_in"], pwat_in), 2)
                prev["llj_850_kt"] = max(prev["llj_850_kt"], int(round(llj_kt)))
                prev["lapse_700_500_c_km"] = round(max(prev["lapse_700_500_c_km"], lapse), 2)

        pwat_pct = int(round((peak_pwat_in / max(0.2, climo_pwat)) * 100.0))
        cities_out[hub_id] = {
            "pwat_max_in": round(peak_pwat_in, 2),
            "pwat_pct_normal": pwat_pct,
            "llj_850_max_kt": int(round(peak_llj_kt)),
            "lapse_700_500_max_c_km": round(peak_lapse_c_km, 2),
            "min_sfc_c": round(min_t_sfc_c, 1) if min_t_sfc_c < 90.0 else None,
            "warm_nose_c": finite_or_none(warm_nose_at_coldest_c, 1),
            "winter_profile": winter_col,
            "days": [day_profiles[k] for k in sorted(day_profiles.keys())],
        }
        if in_ar:
            if peak_pwat_in > ar_max_pwat_in:
                ar_max_pwat_in = peak_pwat_in
                ar_max_pwat_city = hub_name
            ar_max_llj_kt = max(ar_max_llj_kt, int(round(peak_llj_kt)))
            ar_max_lapse = max(ar_max_lapse, peak_lapse_c_km)
            if winter_col in ("Freezing Rain", "Sleet", "Wintry Mix", "Snow") and min_t_sfc_c <= 1.5:
                ar_warm_nose_cities.append(f"{hub_name} ({winter_col})")

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ ECMWF IFS 0.25°"),
        "resolution_km": 25.0,
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "ar_summary": {
            "pwat_max_in": round(ar_max_pwat_in, 2),
            "pwat_pct_normal": int(round((ar_max_pwat_in / max(0.2, climo_pwat)) * 100.0)),
            "top_pwat_city": ar_max_pwat_city,
            "llj_850_max_kt": ar_max_llj_kt,
            "lapse_700_500_max_c_km": round(ar_max_lapse, 2),
            "winter_column_cities": ar_warm_nose_cities[:8],
        },
        "cities": cities_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
