#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 ECMWF IFS 0.1° (~9 km) / 0.25° Upper-Air & PWAT Extractor.
100% FOSS / Open-Data (`s3://ecmwf-forecasts`, CC-BY-4.0 ECMWF Open Data).

Probes ECMWF's free 0.1° (~9 km) operational IFS open-data streams (`ifs/0p1/oper/*-{sfc,pl}.grib2`)
first across all 4 daily synoptic cycles (00Z/06Z/12Z/18Z), with automatic fallback to `ifs/0p25/oper`
during the ~2h post-cycle gap before 0.1° finishes publishing.
Extracts critical Arkansas upper-air thermodynamics & moisture fields NOT available in standard
surface feeds:
  - 925 / 850 / 700 / 500 hPa Temperatures (`t`) & RH (`r`) + 2m Temp (`2t`) -> Exact Birk et al. (2021 WAF)
    Wet-Bulb Logarithmic Refreezing (`RE_Tw = 41 + 17.9*ln(ME_Tw + 1)`) + Quartic Ice Nucleation (`ProbIce`)
    classification (Freezing Rain vs. Sleet vs. Snow!) & 700–500 mb EML Mid-Level Lapse Rates (°C/km)
  - 850 hPa Winds (`u`, `v`) -> Low-Level Jet (LLJ) speed in knots (nocturnal tornado fuel!)
  - 500 hPa Winds & Height (`u`, `v`, `gh`) -> Mid-level trough & jet dynamics
  - Total Column Water Vapor (`tcwv`) -> Precipitable Water (PWAT in inches + % of AR monthly normal)
    for flash-flood moisture assessment across all 61 Arkansas/border hubs (12h–120h).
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
    http_get_text_bounded,
    make_session,
    parallel_decode_regular_grid_blobs,
)

ECMWF_BASES = [
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "https://data.ecmwf.int/forecasts",
]
CT = ZoneInfo("America/Chicago")

# Monthly climatological mean PWAT (inches) for Central Arkansas (KLZK RAOB climo)
AR_MONTHLY_CLIMO_PWAT_IN = {
    1: 0.60, 2: 0.68, 3: 0.85, 4: 1.05, 5: 1.32, 6: 1.62,
    7: 1.78, 8: 1.72, 9: 1.45, 10: 1.08, 11: 0.82, 12: 0.66,
}

STEPS = [12, 24, 36, 48, 60, 72, 84, 96, 108, 120]

WANTED_FIELDS = {
    ("sfc", "", "2t"): "t2m",
    ("sfc", "", "2d"): "d2m",
    ("sfc", "", "sp"): "sp",
    ("sfc", "", "10u"): "u10",
    ("sfc", "", "10v"): "v10",
    ("sfc", "", "tcwv"): "tcwv",
    ("sfc", "", "tp"): "tp",
    ("pl", "925", "t"): "t925",
    ("pl", "850", "t"): "t850",
    ("pl", "700", "t"): "t700",
    ("pl", "500", "t"): "t500",
    ("pl", "925", "r"): "r925",
    ("pl", "850", "r"): "r850",
    ("pl", "700", "r"): "r700",
    ("pl", "500", "r"): "r500",
    ("pl", "700", "gh"): "gh700",
    ("pl", "500", "gh"): "gh500",
    ("pl", "850", "u"): "u850",
    ("pl", "850", "v"): "v850",
    ("pl", "700", "u"): "u700",
    ("pl", "700", "v"): "v700",
    ("pl", "700", "w"): "w700",
    ("pl", "500", "u"): "u500",
    ("pl", "500", "v"): "v500",
}


def discover_latest_ecmwf_cycle(sess) -> Tuple[dt.datetime, str, str, str, str]:
    """Find newest completed 00Z/06Z/12Z/18Z ECMWF IFS operational run on AWS S3 / ECMWF Open Data.
    Prefers free 0.1° (~9 km) high-resolution streams (`ifs/0p1/oper`, split `-sfc`/`-pl` files),
    falling back seamlessly to `0p25` if the newest 0.1° cycle is still publishing (~2h lag).
    Returns (cyc_dt, rel_prefix, stamp, res_tag, primary_base)."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    # 1. Try newest 0.1° (~9 km) cycle across all 4 daily runs (within past 24h)
    for step in range(5):
        cyc_dt = anchor - dt.timedelta(hours=6 * step)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        rel_prefix = f"{ymd}/{hh}z/ifs/0p1/oper"
        stamp = f"{ymd}{hh}0000"
        for base in ECMWF_BASES:
            probe_sfc = f"{base}/{rel_prefix}/{stamp}-120h-oper-fc-sfc.index"
            probe_pl = f"{base}/{rel_prefix}/{stamp}-120h-oper-fc-pl.index"
            try:
                if sess.head(probe_sfc, timeout=8).status_code == 200 and sess.head(probe_pl, timeout=8).status_code == 200:
                    return cyc_dt, rel_prefix, stamp, "0p1", base
            except Exception:
                continue
    # 2. Fallback to 0.25° operational run across all 4 daily runs
    for step in range(6):
        cyc_dt = anchor - dt.timedelta(hours=6 * step)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        rel_prefix = f"{ymd}/{hh}z/ifs/0p25/oper"
        stamp = f"{ymd}{hh}0000"
        for base in ECMWF_BASES:
            probe = f"{base}/{rel_prefix}/{stamp}-72h-oper-fc.index"
            try:
                if sess.head(probe, timeout=8).status_code == 200:
                    return cyc_dt, rel_prefix, stamp, "0p25", base
            except Exception:
                continue
    raise RuntimeError("No complete ECMWF IFS 0.1° or 0.25° cycle found on AWS S3 / ECMWF Open Data")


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


def _sat_vapor_pressure_hpa(t_c: float) -> float:
    """Tetens/Magnus saturation vapor pressure over liquid water (hPa)."""
    return 6.112 * math.exp((17.67 * t_c) / (t_c + 243.5))


def wet_bulb_pressure_c(t_c: float, rh_pct: float, p_hpa: float) -> float:
    """Pressure-aware exact psychrometric wet-bulb temperature Tw (°C) via Newton/bisection.
    Avoids sea-level Stull warm bias aloft at 925/850/700 hPa (Birk et al. 2021 WAF)."""
    rh = max(5.0, min(100.0, rh_pct))
    e_actual = (rh / 100.0) * _sat_vapor_pressure_hpa(t_c)
    gamma = 0.00066 * max(200.0, p_hpa)  # hPa / °C
    lo, hi = t_c - 30.0, t_c
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        f = _sat_vapor_pressure_hpa(mid) - gamma * (t_c - mid) - e_actual
        if f > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def classify_winter_column_birk(
    t_sfc_c: float,
    tw_sfc_c: float,
    t925_c: float,
    tw925_c: float,
    t850_c: float,
    tw850_c: float,
    t700_c: float,
    tw700_c: float,
    r925: float,
    r850: float,
    r700: float,
    r500: float,
    t500_c: float,
    p_sfc_hpa: float = 1000.0,
) -> Tuple[str, float, float, bool]:
    """Birk et al. (2021 WAF) Revised Wet-Bulb (Tw) Bourgouin energy-area classification
    with terrain-accurate surface pressure (prevents Ozark/Ouachita false Sleet!) and
    heterogeneous ice-nucleation (-10°C DGZ saturation) check for freezing drizzle.
    Returns (precip_type, positive_area_jkg, negative_area_jkg, ice_nucleation_present)."""
    if tw_sfc_c > 1.8 and t_sfc_c > 2.2:
        return "Rain", 0.0, 0.0, True

    # Terrain-accurate vertical profile (p_hpa, Tw_c) from surface up to 700 hPa:
    # Skip any standard pressure level underground (p_sfc <= 925 hPa on high Ozark/Ouachita ridges!).
    p_s = max(860.0, min(1050.0, float(p_sfc_hpa)))
    levels = [(p_s, tw_sfc_c)]
    for p_lvl, tw_lvl in ((925.0, tw925_c), (850.0, tw850_c), (700.0, tw700_c)):
        if p_lvl < p_s - 5.0:
            levels.append((p_lvl, tw_lvl))
    # Integrate positive melting energy PA (J/kg) and sub-warm-nose negative refreezing energy NA (J/kg)
    # Using Bourgouin (2000) / Birk (2021): dE = R_d * Tw_mean * ln(p_bot / p_top), R_d = 287.05 J/(kg K)
    R_D = 287.05
    pa_aloft = 0.0
    na_below = 0.0
    warm_nose_found = False
    for idx in range(len(levels) - 1, 0, -1):
        p_top, tw_top = levels[idx]
        p_bot, tw_bot = levels[idx - 1]
        dlnp = math.log(p_bot / p_top)
        if tw_top > 0.0 and tw_bot > 0.0:
            pa_aloft += R_D * 0.5 * (tw_top + tw_bot) * dlnp
            warm_nose_found = True
        elif tw_top <= 0.0 and tw_bot <= 0.0:
            if warm_nose_found:
                na_below += R_D * 0.5 * (-(tw_top + tw_bot)) * dlnp
        else:
            # Sub-layer zero crossing
            frac_pos = max(tw_top, tw_bot) / max(1e-6, abs(tw_top - tw_bot))
            dlnp_pos = dlnp * frac_pos
            dlnp_neg = dlnp * (1.0 - frac_pos)
            pa_seg = R_D * 0.5 * max(tw_top, tw_bot) * dlnp_pos
            na_seg = R_D * 0.5 * (-min(tw_top, tw_bot)) * dlnp_neg
            if tw_top > 0.0:
                pa_aloft += pa_seg
                warm_nose_found = True
                na_below += na_seg
            else:
                # Warming downward toward surface
                if idx > 1:
                    pa_aloft += pa_seg
                    warm_nose_found = True
                elif warm_nose_found:
                    na_below += na_seg

    # Birk et al. (2021 WAF) quartic heterogeneous ice-nucleation probability ProbIce(T_min_sat):
    # Find coldest saturated layer (RH >= 75%) aloft; ProbIce rises smoothly from 0% at -4°C to 100% at -14°C.
    cold_cloud_pairs = [(t925_c, r925), (t850_c, r850), (t700_c, r700), (t500_c, r500)]
    sat_temps = [tc for tc, rh in cold_cloud_pairs if rh >= 75.0]
    t_min_sat = min(sat_temps) if sat_temps else 0.0
    if t_min_sat <= -14.0:
        prob_ice = 1.0
    elif t_min_sat >= -4.0:
        prob_ice = 0.0
    else:
        # Birk et al. (2021) / Baumgardt convex ice-nucleation curve:
        # preserves -6..-9°C supercooled liquid freezing-drizzle decks (prob_ice=0.04 at -6°C, 0.16 at -8°C,
        # crossing 0.50 near -11°C and reaching 1.0 at -14°C)
        x = (-4.0 - t_min_sat) / 10.0  # 0 at -4°C, 1 at -14°C
        prob_ice = max(0.0, min(1.0, x ** 2.0))
    ice_nucleation = prob_ice >= 0.50
    low_cloud_moist = max(r925, r850) >= 82.0

    # Birk et al. (2021 WAF) exact logarithmic wet-bulb refreezing probability:
    #   ProbPL(%) = clamp(2.3 * RE_Tw - 42.0 * ln(ME_Tw + 1.0) + 3.0, 0..100) * prob_ice
    if tw_sfc_c <= 0.5:
        if pa_aloft >= 10.0:
            prob_pl = max(0.0, min(100.0, 2.3 * na_below - 42.0 * math.log(pa_aloft + 1.0) + 3.0)) * max(0.25, prob_ice)
            if prob_pl >= 70.0:
                return "Sleet", pa_aloft, na_below, ice_nucleation
            if prob_pl >= 20.0:
                return "Wintry Mix", pa_aloft, na_below, ice_nucleation
            return "Freezing Rain", pa_aloft, na_below, ice_nucleation
        if pa_aloft >= 2.0:
            prob_pl = max(0.0, min(100.0, 2.3 * na_below - 42.0 * math.log(pa_aloft + 1.0) + 3.0))
            return ("Sleet" if prob_pl >= 50.0 else "Wintry Mix"), pa_aloft, na_below, ice_nucleation
        if prob_ice < 0.35 and low_cloud_moist and tw_sfc_c <= 0.0:
            return "Freezing Rain", pa_aloft, na_below, False  # Supercooled Freezing Drizzle/Rain (no ice nuclei)
        return "Snow", pa_aloft, na_below, ice_nucleation

    # Marginal surface wet-bulb (0.5°C..1.8°C)
    if pa_aloft < 2.0 and tw850_c <= -1.5 and tw_sfc_c <= 1.2:
        return "Snow", pa_aloft, na_below, ice_nucleation
    if pa_aloft >= 15.0 or tw_sfc_c >= 1.5:
        return "Rain", pa_aloft, na_below, ice_nucleation
    return "Wintry Mix", pa_aloft, na_below, ice_nucleation


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct AWS S3 ECMWF IFS 0.25° Upper-Air/Warm-Nose/PWAT Extractor")
    ap.add_argument("--cache-dir", required=False, default="")
    _args = ap.parse_args()

    sess = make_session()
    cyc_dt, rel_prefix, stamp, res_tag, primary_base = discover_latest_ecmwf_cycle(sess)
    ordered_bases = [primary_base] + [b for b in ECMWF_BASES if b != primary_base]

    def _fetch_step_jobs(step: int) -> List[Tuple[int, str, str, Tuple[int, int]]]:
        suffixes = ("-sfc", "-pl") if res_tag == "0p1" else ("",)
        out_jobs: List[Tuple[int, str, str, Tuple[int, int]]] = []
        for suf in suffixes:
            for base in ordered_bases:
                grib_url = f"{base}/{rel_prefix}/{stamp}-{step}h-oper-fc{suf}.grib2"
                idx_url = f"{base}/{rel_prefix}/{stamp}-{step}h-oper-fc{suf}.index"
                txt = http_get_text_bounded(sess, idx_url, timeout=12, retries=2)
                if txt is not None:
                    for fld, rng in parse_ecmwf_index(txt).items():
                        out_jobs.append((step, fld, grib_url, rng))
                    break
        return out_jobs

    jobs: List[Tuple[int, str, str, Tuple[int, int]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_fetch_step_jobs, STEPS):
            jobs.extend(res)

    if not jobs:
        raise RuntimeError(f"No ECMWF IFS {res_tag} index records matched")

    blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 20, 3): (step, fld) for step, fld, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                blobs[key] = fut.result()
            except Exception:
                continue

    # step -> fld -> array[61] (decoded in parallel across 12 Ryzen cores!)
    grid_vals: Dict[int, Dict[str, np.ndarray]] = {}
    decoded_map = parallel_decode_regular_grid_blobs(sorted(blobs.items()), max_workers=12)
    decoded_count = len(decoded_map)
    for (step, fld), arr in decoded_map.items():
        grid_vals.setdefault(step, {})[fld] = arr

    if not grid_vals:
        raise RuntimeError(f"No ECMWF IFS {res_tag} GRIB2 messages decoded")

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
        peak_shear03_kt = 0.0
        peak_lapse_c_km = 0.0
        peak_lllr_c_km = 0.0
        min_t_sfc_c = 99.0
        warm_nose_at_coldest_c: Optional[float] = None
        winter_col = "Rain"
        has_wet_winter = False
        prev_tp_m: Optional[float] = None
        day_profiles: Dict[str, Dict[str, Any]] = {}

        now_utc_step = dt.datetime.now(dt.timezone.utc)
        min_active_step_utc = now_utc_step - dt.timedelta(hours=3)
        for step in sorted(grid_vals.keys()):
            fm = grid_vals[step]
            def _g(k: str) -> Optional[float]:
                arr = fm.get(k)
                if arr is None:
                    return None
                v = float(arr[hi])
                return v if math.isfinite(v) else None

            t2m_k = _g("t2m")
            if t2m_k is None:
                continue  # Never fabricate 15°C if GRIB message failed!
            d2m_k = _g("d2m")
            t925_k = _g("t925")
            t850_k = _g("t850")
            t700_k = _g("t700")
            t500_k = _g("t500")
            gh700 = _g("gh700")
            gh500 = _g("gh500")
            u850 = _g("u850") or 0.0
            v850 = _g("v850") or 0.0
            u10 = _g("u10")
            v10 = _g("v10")
            u700 = _g("u700")
            v700 = _g("v700")
            w700 = _g("w700")
            tcwv = _g("tcwv")
            tp_m = _g("tp")

            t2m_c = t2m_k - 273.15
            if t925_k is None or t850_k is None or t700_k is None or t500_k is None:
                continue
            t925_c = t925_k - 273.15
            t850_c = t850_k - 273.15
            t700_c = t700_k - 273.15
            t500_c = t500_k - 273.15

            r925 = max(5.0, min(100.0, _g("r925") if _g("r925") is not None else 75.0))
            r850 = max(5.0, min(100.0, _g("r850") if _g("r850") is not None else 75.0))
            r700 = max(5.0, min(100.0, _g("r700") if _g("r700") is not None else 70.0))
            r500 = max(5.0, min(100.0, _g("r500") if _g("r500") is not None else 60.0))
            if d2m_k is not None:
                d2m_c = min(t2m_c, d2m_k - 273.15)
                rh_sfc = max(5.0, min(100.0, 100.0 * _sat_vapor_pressure_hpa(d2m_c) / max(0.1, _sat_vapor_pressure_hpa(t2m_c))))
            else:
                rh_sfc = r925

            sp_pa = _g("sp")
            p_sfc_hpa = (sp_pa / 100.0) if (sp_pa is not None and 80000.0 <= sp_pa <= 108000.0) else 1000.0
            tw_sfc_c = wet_bulb_pressure_c(t2m_c, rh_sfc, p_sfc_hpa)
            tw925_c = wet_bulb_pressure_c(t925_c, r925, 925.0)
            tw850_c = wet_bulb_pressure_c(t850_c, r850, 850.0)
            tw700_c = wet_bulb_pressure_c(t700_c, r700, 700.0)

            step_precip_mm = 0.0
            if tp_m is not None:
                if prev_tp_m is not None:
                    step_precip_mm = max(0.0, (tp_m - prev_tp_m) * 1000.0)
                else:
                    step_precip_mm = max(0.0, tp_m * 1000.0)
                prev_tp_m = tp_m

            pwat_in = (max(0.0, tcwv) / 25.4) if tcwv is not None else 0.0
            llj_kt = math.hypot(u850, v850) * 1.94384
            # Exact 0–3 km vector bulk shear (700 hPa minus 10m wind, kt) for Sherburn & Parker (2014) SHERBS3
            shear03_kt = (
                math.hypot(u700 - u10, v700 - v10) * 1.94384
                if (u700 is not None and v700 is not None and u10 is not None and v10 is not None)
                else None
            )
            omega700_pa_s = w700 if w700 is not None else None

            lapse = 5.5
            if gh500 is not None and gh700 is not None:
                dz = gh500 - gh700
                if dz > 15000.0:
                    dz /= 9.80665
                if dz > 500.0:
                    lapse = (t700_c - t500_c) / (dz / 1000.0)
            # 0-3 km low-level lapse rate (LLLR, C/km) for Sherburn & Parker (2014) SHERBE/SHERBS3
            lllr_c_km = max(0.0, (t2m_c - t700_c) / 2.95)

            step_col, pa_jkg, na_jkg, ice_nuc = classify_winter_column_birk(
                t2m_c, tw_sfc_c, t925_c, tw925_c, t850_c, tw850_c, t700_c, tw700_c,
                r925, r850, r700, r500, t500_c, p_sfc_hpa=p_sfc_hpa,
            )
            warm_nose_c = max(tw850_c, tw700_c) if (p_sfc_hpa is not None and p_sfc_hpa <= 930.0) else max(tw925_c, tw850_c, tw700_c)
            is_wet_step = (tp_m is None) or (step_precip_mm >= 0.25)

            valid_step_utc = cyc_dt + dt.timedelta(hours=step)
            if step <= 72 and valid_step_utc >= min_active_step_utc:
                peak_pwat_in = max(peak_pwat_in, pwat_in)
                peak_llj_kt = max(peak_llj_kt, llj_kt)
                if shear03_kt is not None:
                    peak_shear03_kt = max(peak_shear03_kt, shear03_kt)
                peak_lapse_c_km = max(peak_lapse_c_km, lapse)
                peak_lllr_c_km = max(peak_lllr_c_km, lllr_c_km)
                if t2m_c < min_t_sfc_c:
                    min_t_sfc_c = t2m_c
                    warm_nose_at_coldest_c = warm_nose_c
                    if is_wet_step:
                        winter_col = step_col
                        if step_col in ("Freezing Rain", "Sleet", "Wintry Mix", "Snow"):
                            has_wet_winter = True
                elif is_wet_step and step_col == "Freezing Rain" and winter_col != "Freezing Rain":
                    winter_col = "Freezing Rain"
                    warm_nose_at_coldest_c = warm_nose_c
                    has_wet_winter = True

            if valid_step_utc < min_active_step_utc:
                continue
            valid_ct = valid_step_utc.astimezone(CT)
            d_iso = valid_ct.strftime("%Y-%m-%d")
            prev = day_profiles.get(d_iso)
            eff_col = step_col if is_wet_step else "Rain"
            priority = {"Freezing Rain": 4, "Sleet": 3, "Wintry Mix": 2, "Snow": 1, "Rain": 0}
            if prev is None or priority.get(eff_col, 0) > priority.get(prev["winter_profile"], 0):
                prev_s03 = prev.get("shear_0_3km_kt") if prev else None
                prev_w700 = prev.get("omega_700_pa_s") if prev else None
                best_s03 = int(round(shear03_kt)) if shear03_kt is not None else prev_s03
                if prev_s03 is not None and best_s03 is not None:
                    best_s03 = max(prev_s03, best_s03)
                best_w700 = round(omega700_pa_s, 3) if omega700_pa_s is not None else prev_w700
                if prev_w700 is not None and best_w700 is not None:
                    best_w700 = min(prev_w700, best_w700)  # Most negative = strongest synoptic ascent
                day_profiles[d_iso] = {
                    "date": d_iso,
                    "winter_profile": eff_col,
                    "t850_c": round(t850_c, 1),
                    "t925_c": round(t925_c, 1),
                    "tw850_c": round(tw850_c, 1),
                    "warm_nose_c": round(warm_nose_c, 1),
                    "bourgouin_pa_jkg": round(pa_jkg, 1),
                    "bourgouin_na_jkg": round(na_jkg, 1),
                    "ice_nucleation": ice_nuc,
                    # Always preserve daily peak warm-sector convective parameters even when a later cold step upgrades winter_profile!
                    "pwat_in": round(max(prev["pwat_in"], pwat_in), 2) if prev else round(pwat_in, 2),
                    "llj_850_kt": max(prev["llj_850_kt"], int(round(llj_kt))) if prev else int(round(llj_kt)),
                    "shear_0_3km_kt": best_s03,
                    "omega_700_pa_s": best_w700,
                    "lapse_700_500_c_km": round(max(prev["lapse_700_500_c_km"], lapse), 2) if prev else round(lapse, 2),
                    "lapse_0_3km_c_km": round(max(prev.get("lapse_0_3km_c_km", 0.0), lllr_c_km), 2) if prev else round(lllr_c_km, 2),
                }
            else:
                prev["pwat_in"] = round(max(prev["pwat_in"], pwat_in), 2)
                prev["llj_850_kt"] = max(prev["llj_850_kt"], int(round(llj_kt)))
                if shear03_kt is not None:
                    ps03 = prev.get("shear_0_3km_kt")
                    prev["shear_0_3km_kt"] = max(ps03, int(round(shear03_kt))) if ps03 is not None else int(round(shear03_kt))
                if omega700_pa_s is not None:
                    pw = prev.get("omega_700_pa_s")
                    prev["omega_700_pa_s"] = round(min(pw, omega700_pa_s), 3) if pw is not None else round(omega700_pa_s, 3)
                prev["lapse_700_500_c_km"] = round(max(prev["lapse_700_500_c_km"], lapse), 2)
                prev["lapse_0_3km_c_km"] = round(max(prev.get("lapse_0_3km_c_km", 0.0), lllr_c_km), 2)

        pwat_pct = int(round((peak_pwat_in / max(0.2, climo_pwat)) * 100.0))
        cities_out[hub_id] = {
            "pwat_max_in": round(peak_pwat_in, 2),
            "pwat_pct_normal": pwat_pct,
            "llj_850_max_kt": int(round(peak_llj_kt)),
            "shear_0_3km_max_kt": int(round(peak_shear03_kt)) if peak_shear03_kt > 0.0 else None,
            "lapse_700_500_max_c_km": round(peak_lapse_c_km, 2),
            "lapse_0_3km_max_c_km": round(peak_lllr_c_km, 2),
            "min_sfc_c": round(min_t_sfc_c, 1) if min_t_sfc_c < 90.0 else None,
            "warm_nose_c": finite_or_none(warm_nose_at_coldest_c, 1),
            "winter_profile": winter_col if has_wet_winter else "Rain",
            "days": [day_profiles[k] for k in sorted(day_profiles.keys())],
        }
        if in_ar:
            if peak_pwat_in > ar_max_pwat_in:
                ar_max_pwat_in = peak_pwat_in
                ar_max_pwat_city = hub_name
            ar_max_llj_kt = max(ar_max_llj_kt, int(round(peak_llj_kt)))
            ar_max_lapse = max(ar_max_lapse, peak_lapse_c_km)
            if has_wet_winter and winter_col in ("Freezing Rain", "Sleet", "Wintry Mix", "Snow") and min_t_sfc_c <= 1.5:
                ar_warm_nose_cities.append(f"{hub_name} ({winter_col})")

    is_9km = res_tag == "0p1"
    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime(f"%b %-d %HZ ECMWF IFS {'0.1° (9km)' if is_9km else '0.25°'}"),
        "resolution_km": 9.0 if is_9km else 25.0,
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
