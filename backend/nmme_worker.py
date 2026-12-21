#!/usr/bin/env python3
"""
Heeler Weather Network — Official Hindcast-Debiased NOAA NMME Seasonal Outlook Worker.
100% FOSS / Open-Data (`https://ftp.cpc.ncep.noaa.gov/NMME/`, US Public Domain).

Eliminates coupled climate-model drift from 1-month and 3-month Arkansas seasonal outlooks
(Johnson et al. 2019; Kirtman et al. 2014; Becker et al. 2022) by ingesting:
  1. Official reliability-adjusted, hindcast-debiased NMME tercile probabilities:
     - `prob/netcdf/tmp2m.<YYYYMM>.prob.adj.mon.nc` & `tmp2m.<YYYYMM>.prob.adj.seas.nc`
     - `prob/netcdf/prate.<YYYYMM>.prob.adj.mon.nc` & `prate.<YYYYMM>.prob.adj.seas.nc`
  2. Individual hindcast-debiased NMME multi-model ensemble-mean anomalies (`realtime_anom/ENSMEAN/`):
     - CFSv2, CanESM5, GEM5.2_NEMO, GFDL_SPEAR, NASA_GEOS5v2, NCAR_CCSM4 (tmp2m K -> °F, prate mm/day -> % normal)

Samples all 3 Arkansas seasonal climate zones (North AR Ozarks 36.06°N, Central AR 34.75°N,
South AR & Delta 33.21°N) via bilinear interpolation on the 1° NMME grid and prints JSON to stdout.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import netCDF4
import numpy as np
import requests

NMME_PROB_BASE = "https://ftp.cpc.ncep.noaa.gov/NMME/prob/netcdf"
NMME_ANOM_BASE = "https://ftp.cpc.ncep.noaa.gov/NMME/realtime_anom/ENSMEAN"

# 3 Arkansas seasonal zones matching `backend-rs/src/services/long_range.rs`
AR_REGIONS = [
    ("North AR (Ozarks)", 36.06, -94.16),
    ("Central Arkansas", 34.75, -92.29),
    ("South AR & Delta", 33.21, -92.67),
]

# Monthly normal precip (inches/month) for Central AR (NOAA 1991-2020) for converting mm/day anomaly -> % normal
AR_NORMAL_MONTHLY_PRECIP_IN = {
    1: 3.55, 2: 3.90, 3: 4.85, 4: 5.30, 5: 5.15, 6: 3.90,
    7: 3.45, 8: 3.15, 9: 3.40, 10: 4.45, 11: 4.85, 12: 4.65,
}

NMME_MODELS = ["CFSv2", "CanESM5", "GEM5.2_NEMO", "GFDL_SPEAR", "NASA_GEOS5v2", "NCAR_CCSM4"]


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)"
    return s


def bilinear_sample(field_2d: np.ndarray, lats: np.ndarray, lons: np.ndarray, lat_q: float, lon_q: float) -> Optional[float]:
    """Bilinear interpolation on 1° global lat/lon grid (handles 0..360 or -180..180 longitude)."""
    lq = (lon_q % 360.0) if float(lons.max()) > 180.0 else lon_q
    # Ensure ascending latitude search
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        field_2d = field_2d[::-1, :]
    i1 = int(np.searchsorted(lats, lat_q))
    i0 = max(0, min(len(lats) - 2, i1 - 1))
    i1 = i0 + 1
    j1 = int(np.searchsorted(lons, lq))
    j0 = max(0, min(len(lons) - 2, j1 - 1))
    j1 = j0 + 1

    fy = (lat_q - float(lats[i0])) / max(1e-6, float(lats[i1] - lats[i0]))
    fx = (lq - float(lons[j0])) / max(1e-6, float(lons[j1] - lons[j0]))
    fy = max(0.0, min(1.0, fy))
    fx = max(0.0, min(1.0, fx))

    vals = [
        float(field_2d[i0, j0]),
        float(field_2d[i0, j1]),
        float(field_2d[i1, j0]),
        float(field_2d[i1, j1]),
    ]
    if any((not math.isfinite(v)) or abs(v) > 1e10 for v in vals):
        valid = [v for v in vals if math.isfinite(v) and abs(v) < 1e10]
        return float(np.mean(valid)) if valid else None
    top = vals[0] * (1.0 - fx) + vals[1] * fx
    bot = vals[2] * (1.0 - fx) + vals[3] * fx
    return top * (1.0 - fy) + bot * fy


def discover_latest_ym(sess: requests.Session) -> str:
    """Find newest published NMME init YYYYMM in `prob/netcdf/`."""
    r = sess.get(NMME_PROB_BASE + "/", timeout=15)
    r.raise_for_status()
    matches = sorted(set(re.findall(r"tmp2m\.(\d{6})\.prob\.adj\.seas\.nc", r.text)))
    if not matches:
        raise RuntimeError("No NMME probability NetCDF files found on ftp.cpc.ncep.noaa.gov")
    return matches[-1]


def discover_latest_anom_dir(sess: requests.Session, ym: str) -> Optional[str]:
    try:
        r = sess.get(NMME_ANOM_BASE + "/", timeout=15)
        r.raise_for_status()
        dirs = sorted(set(re.findall(r'href="(\d{10})/"', r.text)))
        matching = [d for d in dirs if d.startswith(ym)]
        return matching[-1] if matching else (dirs[-1] if dirs else None)
    except Exception:
        return None


def fetch_nc_bytes(sess: requests.Session, url: str) -> Optional[bytes]:
    try:
        r = sess.get(url, timeout=25)
        if r.status_code == 200 and len(r.content) > 4096:
            return r.content
    except Exception:
        pass
    return None


def parse_prob_nc(raw: bytes) -> Dict[str, List[Dict[str, float]]]:
    """Extracts bilinear-interpolated calibrated probabilities [above, near, below] per lead & AR region."""
    out: Dict[str, List[Dict[str, float]]] = {}
    with tempfile.NamedTemporaryFile(suffix=".nc", delete=True) as tf:
        tf.write(raw)
        tf.flush()
        ds = netCDF4.Dataset(tf.name)
        try:
            lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
            lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
            pa = np.asarray(ds.variables["prob_above"][:], dtype=np.float64)
            pn = np.asarray(ds.variables["prob_norm"][:], dtype=np.float64)
            pb = np.asarray(ds.variables["prob_below"][:], dtype=np.float64)
            n_leads = pa.shape[0]
            for rname, rlat, rlon in AR_REGIONS:
                leads = []
                for li in range(min(n_leads, 6)):
                    va = bilinear_sample(pa[li], lats, lons, rlat, rlon)
                    vn = bilinear_sample(pn[li], lats, lons, rlat, rlon)
                    vb = bilinear_sample(pb[li], lats, lons, rlat, rlon)
                    if va is None or vb is None:
                        continue
                    # NMME files store 0..1 fractions (normalize if >1.5)
                    scale = 100.0 if (va <= 1.05 and vb <= 1.05) else 1.0
                    a_pct = max(0.0, min(100.0, va * scale))
                    b_pct = max(0.0, min(100.0, vb * scale))
                    n_pct = max(0.0, min(100.0, (vn * scale) if vn is not None else (100.0 - a_pct - b_pct)))
                    s_tot = a_pct + n_pct + b_pct
                    if s_tot > 1.0:
                        a_pct = a_pct * 100.0 / s_tot
                        b_pct = b_pct * 100.0 / s_tot
                        n_pct = max(0.0, 100.0 - a_pct - b_pct)
                    leads.append({
                        "lead_idx": li,
                        "prob_above_pct": round(a_pct, 1),
                        "prob_near_pct": round(n_pct, 1),
                        "prob_below_pct": round(b_pct, 1),
                    })
                out[rname] = leads
        finally:
            ds.close()
    return out


def parse_anom_nc(raw: bytes) -> Optional[Tuple[Dict[str, List[float]], str]]:
    """Extracts bilinear-interpolated hindcast-debiased monthly anomalies per lead & AR region + units string."""
    out: Dict[str, List[float]] = {}
    units = ""
    with tempfile.NamedTemporaryFile(suffix=".nc", delete=True) as tf:
        tf.write(raw)
        tf.flush()
        ds = netCDF4.Dataset(tf.name)
        try:
            lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
            lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
            var_name = "fcst" if "fcst" in ds.variables else [k for k in ds.variables if ds.variables[k].ndim >= 3][0]
            v_obj = ds.variables[var_name]
            units = str(getattr(v_obj, "units", "")).strip().lower()
            arr = np.asarray(v_obj[:], dtype=np.float64)
            # Squeeze singleton initial_time dim if present
            while arr.ndim > 3:
                arr = arr[0]
            n_leads = arr.shape[0]
            for rname, rlat, rlon in AR_REGIONS:
                vals = []
                for li in range(min(n_leads, 6)):
                    v = bilinear_sample(arr[li], lats, lons, rlat, rlon)
                    vals.append(float(v) if v is not None else float("nan"))
                out[rname] = vals
        finally:
            ds.close()
    return out, units


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Official Hindcast-Debiased NOAA NMME Seasonal Outlook Worker")
    ap.add_argument("--cache-dir", required=False, default="/tmp")
    _args = ap.parse_args()

    sess = make_session()
    ym = discover_latest_ym(sess)
    init_yr = int(ym[:4])
    init_mo = int(ym[4:6])
    anom_dir = discover_latest_anom_dir(sess, ym)

    prob_urls = {
        "t_mon": f"{NMME_PROB_BASE}/tmp2m.{ym}.prob.adj.mon.nc",
        "t_seas": f"{NMME_PROB_BASE}/tmp2m.{ym}.prob.adj.seas.nc",
        "p_mon": f"{NMME_PROB_BASE}/prate.{ym}.prob.adj.mon.nc",
        "p_seas": f"{NMME_PROB_BASE}/prate.{ym}.prob.adj.seas.nc",
    }

    anom_urls: Dict[Tuple[str, str], str] = {}
    constituent_models: List[str] = []
    if anom_dir:
        r_dir = sess.get(f"{NMME_ANOM_BASE}/{anom_dir}/", timeout=15)
        listing = r_dir.text if r_dir.status_code == 200 else ""
        for mdl in ("CFSv2", "CanESM5", "GEM5.2_NEMO", "GFDL_SPEAR", "NASA_GEOS5v2", "NCAR_CCSM4", "NCAR_CESM1"):
            if f"{mdl}.tmp2m.{ym}.ENSMEAN.anom.nc" in listing:
                constituent_models.append(mdl)
        # Prefer official NOAA grand NMME ensemble-mean NetCDF (1 file per variable, ~2.2 MB!)
        if f"NMME.tmp2m.{ym}.ENSMEAN.anom.nc" in listing and f"NMME.prate.{ym}.ENSMEAN.anom.nc" in listing:
            anom_urls[("NMME", "tmp2m")] = f"{NMME_ANOM_BASE}/{anom_dir}/NMME.tmp2m.{ym}.ENSMEAN.anom.nc"
            anom_urls[("NMME", "prate")] = f"{NMME_ANOM_BASE}/{anom_dir}/NMME.prate.{ym}.ENSMEAN.anom.nc"
        else:
            for mdl in constituent_models:
                for vtag in ("tmp2m", "prate"):
                    fname = f"{mdl}.{vtag}.{ym}.ENSMEAN.anom.nc"
                    if fname in listing:
                        anom_urls[(mdl, vtag)] = f"{NMME_ANOM_BASE}/{anom_dir}/{fname}"

    raw_probs: Dict[str, Optional[bytes]] = {}
    raw_anoms: Dict[Tuple[str, str], Optional[bytes]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        f_p = {ex.submit(fetch_nc_bytes, sess, u): k for k, u in prob_urls.items()}
        f_a = {ex.submit(fetch_nc_bytes, sess, u): k for k, u in anom_urls.items()}
        for fut, k in f_p.items():
            raw_probs[k] = fut.result()
        for fut, k in f_a.items():
            raw_anoms[k] = fut.result()

    if not raw_probs.get("t_seas") and not raw_probs.get("t_mon"):
        raise RuntimeError(f"Failed fetching NOAA NMME probability NetCDFs for {ym}")

    probs_parsed = {k: parse_prob_nc(b) for k, b in raw_probs.items() if b is not None}

    # Aggregate hindcast-debiased multi-model mean anomalies across NMME grand mean (or available models)
    t_anoms_by_reg: Dict[str, List[List[float]]] = {r[0]: [[] for _ in range(6)] for r in AR_REGIONS}
    p_anoms_by_reg: Dict[str, List[List[float]]] = {r[0]: [[] for _ in range(6)] for r in AR_REGIONS}
    models_used: set[str] = set(constituent_models)
    for (mdl, vtag), raw in raw_anoms.items():
        if raw is None:
            continue
        res = parse_anom_nc(raw)
        if not res:
            continue
        parsed, units = res
        if mdl != "NMME":
            models_used.add(mdl)
        # Convert prate to mm/day (NOAA NMME ENSMEAN stores mm/s or kg m-2 s-1 -> * 86400)
        pr_sec_scale = 86400.0 if ("/s" in units or "s-1" in units or "s^-1" in units) else 1.0
        for rname, vals in parsed.items():
            for li, v in enumerate(vals[:6]):
                if math.isfinite(v):
                    if vtag == "tmp2m":
                        # Kelvin/Celsius anomaly -> Fahrenheit anomaly
                        t_anoms_by_reg[rname][li].append(v * 1.8)
                    else:
                        # mm/day anomaly -> monthly inches anomaly (~30.4375 days/mo / 25.4 mm/in)
                        p_anoms_by_reg[rname][li].append(v * pr_sec_scale * 30.4375 / 25.4)

    # Determine which lead index corresponds to "next 1 month" and "next 3 months" relative to today!
    today = dt.datetime.now(dt.timezone.utc).date()
    # Lead 0 in NMME initialized in YYYYMM is the init month itself (or 3-month season starting init month);
    # If we are past day 15 of the init month, lead 1 (next full calendar month / next 3-mo season) aligns best with 1–30d / 1–90d forward windows.
    months_since_init = (today.year - init_yr) * 12 + (today.month - init_mo)
    lead_1m = max(0, min(4, months_since_init + (1 if today.day >= 15 else 0)))
    lead_3m = max(0, min(4, months_since_init + (1 if today.day >= 15 else 0)))

    def _get_prob(kind: str, rname: str, lead_i: int) -> Tuple[int, int, int]:
        lst = probs_parsed.get(kind, {}).get(rname, [])
        if not lst:
            return (33, 34, 33)
        idx = min(lead_i, len(lst) - 1)
        row = lst[idx]
        ab = int(round(row["prob_above_pct"]))
        bl = int(round(row["prob_below_pct"]))
        nr = max(0, 100 - ab - bl)
        return (ab, nr, bl)

    def _mean_temp_anom_f(rname: str, start_l: int, n_mo: int) -> Optional[float]:
        pts = []
        for l in range(start_l, min(6, start_l + n_mo)):
            if t_anoms_by_reg[rname][l]:
                pts.append(float(np.mean(t_anoms_by_reg[rname][l])))
        return round(float(np.mean(pts)), 2) if pts else None

    def _mean_precip_anom_pct(rname: str, start_l: int, n_mo: int) -> Optional[int]:
        anom_in = 0.0
        norm_in = 0.0
        got = 0
        for l in range(start_l, min(6, start_l + n_mo)):
            if p_anoms_by_reg[rname][l]:
                mo_num = ((init_mo - 1 + l) % 12) + 1
                anom_in += float(np.mean(p_anoms_by_reg[rname][l]))
                norm_in += AR_NORMAL_MONTHLY_PRECIP_IN.get(mo_num, 4.0)
                got += 1
        if got == 0 or norm_in <= 0.1:
            return None
        return int(round(max(-65.0, min(85.0, (anom_in / norm_in) * 100.0))))

    regions_1m = {}
    regions_3m = {}
    for rname, _, _ in AR_REGIONS:
        t1_ab, t1_nr, t1_bl = _get_prob("t_mon", rname, lead_1m)
        p1_ab, p1_nr, p1_bl = _get_prob("p_mon", rname, lead_1m)
        t3_ab, t3_nr, t3_bl = _get_prob("t_seas", rname, lead_3m)
        p3_ab, p3_nr, p3_bl = _get_prob("p_seas", rname, lead_3m)
        regions_1m[rname] = {
            "temp_anomaly_f": _mean_temp_anom_f(rname, lead_1m, 1),
            "precip_anomaly_pct": _mean_precip_anom_pct(rname, lead_1m, 1),
            "prob_above_temp_pct": t1_ab,
            "prob_near_temp_pct": t1_nr,
            "prob_below_temp_pct": t1_bl,
            "prob_above_precip_pct": p1_ab,
            "prob_near_precip_pct": p1_nr,
            "prob_below_precip_pct": p1_bl,
        }
        regions_3m[rname] = {
            "temp_anomaly_f": _mean_temp_anom_f(rname, lead_3m, 3),
            "precip_anomaly_pct": _mean_precip_anom_pct(rname, lead_3m, 3),
            "prob_above_temp_pct": t3_ab,
            "prob_near_temp_pct": t3_nr,
            "prob_below_temp_pct": t3_bl,
            "prob_above_precip_pct": p3_ab,
            "prob_near_precip_pct": p3_nr,
            "prob_below_precip_pct": p3_bl,
        }

    # Monthly slice breakdown for Central Arkansas (leads lead_3m, lead_3m+1, lead_3m+2)
    monthly_slices = []
    for off in range(3):
        li = min(5, lead_3m + off)
        mo_num = ((init_mo - 1 + li) % 12) + 1
        yr_num = init_yr + ((init_mo - 1 + li) // 12)
        t_ab, t_nr, t_bl = _get_prob("t_mon", "Central Arkansas", li)
        p_ab, p_nr, p_bl = _get_prob("p_mon", "Central Arkansas", li)
        monthly_slices.append({
            "lead_idx": li,
            "month": mo_num,
            "year": yr_num,
            "month_label": dt.date(yr_num, mo_num, 1).strftime("%b %Y"),
            "temp_anomaly_f": _mean_temp_anom_f("Central Arkansas", li, 1),
            "precip_anomaly_pct": _mean_precip_anom_pct("Central Arkansas", li, 1),
            "prob_above_temp_pct": t_ab,
            "prob_near_temp_pct": t_nr,
            "prob_below_temp_pct": t_bl,
            "prob_above_precip_pct": p_ab,
            "prob_near_precip_pct": p_nr,
            "prob_below_precip_pct": p_bl,
        })

    out = {
        "init_ym": ym,
        "init_label": dt.date(init_yr, init_mo, 1).strftime("%b %Y NOAA NMME"),
        "models_used": sorted(models_used),
        "model_count": len(models_used),
        "lead_1m_idx": lead_1m,
        "lead_3m_idx": lead_3m,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "horizon_1m": regions_1m,
        "horizon_3m": regions_3m,
        "monthly_slices": monthly_slices,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
