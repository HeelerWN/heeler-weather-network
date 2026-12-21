#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 NOAA HRRR 3 km Storm & Winter Extractor.
100% FOSS / Open-Data (`s3://noaa-hrrr-bdp-pds`).

Extracts high-resolution 3 km convective, winter p-type, and smoke diagnostics across all 49 AR hubs:
  - MLCAPE (90-0 mb), MLCIN (90-0 mb), MUCAPE (255-0 mb), MUCIN (255-0 mb), SBCAPE
  - 0-1 km SRH & 0-3 km SRH (`HLCY`), 0-6 km bulk wind shear (`VUCSH`/`VVCSH`)
  - Exact Significant Tornado Parameter (STP) & Supercell Composite Parameter (SCP)
  - 2-5 km Max Updraft Helicity (`MXUPHL`), Composite Reflectivity (`REFC`), 10m Gust (`GUST`)
  - Categorical Winter Precip-Type flags (`CSNOW`, `CICEP`, `CFRZR`, `CRAIN`)
  - Near-Surface Smoke Concentration (`MASSDEN` at 8 m AGL in ug/m^3 -> HRRR-Smoke!)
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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    build_or_load_hub_lut,
    decode_grib_message,
    finite_or_none,
    http_get_range,
    make_session,
    parse_idx,
)

S3_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
CT = ZoneInfo("America/Chicago")


def discover_latest_hrrr_cycle(sess) -> Tuple[dt.datetime, str, List[int]]:
    """Find newest completed HRRR cycle with f01..f18 (plus f24/f30/f36 on 00/06/12/18Z)."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    for dh in range(1, 7):
        cyc_dt = (now_utc - dt.timedelta(hours=dh)).replace(minute=0, second=0, microsecond=0)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        base_url = f"{S3_BASE}/hrrr.{ymd}/conus"
        probe = f"{base_url}/hrrr.t{hh}z.wrfsfcf18.grib2.idx"
        try:
            r = sess.head(probe, timeout=8)
            if r.status_code == 200:
                fhs = [1, 3, 6, 9, 12, 15, 18]
                if cyc_dt.hour in (0, 6, 12, 18):
                    try:
                        if sess.head(f"{base_url}/hrrr.t{hh}z.wrfsfcf36.grib2.idx", timeout=6).status_code == 200:
                            fhs.extend([24, 30, 36])
                    except Exception:
                        pass
                return cyc_dt, base_url, fhs
        except Exception:
            continue
    raise RuntimeError("No completed NOAA HRRR 3km cycle found on AWS S3")


def select_hrrr_records(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    wanted: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        v, lvl = e["var"], e["level"]
        if v == "CAPE" and lvl == "90-0 mb above ground":
            wanted.setdefault("mlcape", e)
        elif v == "CIN" and lvl == "90-0 mb above ground":
            wanted.setdefault("mlcin", e)
        elif v == "CAPE" and lvl == "255-0 mb above ground":
            wanted.setdefault("mucape", e)
        elif v == "CIN" and lvl == "255-0 mb above ground":
            wanted.setdefault("mucin", e)
        elif v == "HLCY" and lvl == "1000-0 m above ground":
            wanted.setdefault("srh01", e)
        elif v == "HLCY" and lvl == "3000-0 m above ground":
            wanted.setdefault("srh03", e)
        elif v == "VUCSH" and lvl == "0-6000 m above ground":
            wanted.setdefault("ush06", e)
        elif v == "VVCSH" and lvl == "0-6000 m above ground":
            wanted.setdefault("vsh06", e)
        elif v == "MXUPHL" and lvl == "5000-2000 m above ground":
            wanted.setdefault("uh25", e)
        elif v == "GUST" and lvl == "surface":
            wanted.setdefault("gust", e)
        elif v == "REFC" and lvl == "entire atmosphere":
            wanted.setdefault("refc", e)
        elif v == "CSNOW" and lvl == "surface":
            wanted.setdefault("csnow", e)
        elif v == "CICEP" and lvl == "surface":
            wanted.setdefault("cicep", e)
        elif v == "CFRZR" and lvl == "surface":
            wanted.setdefault("cfrzr", e)
        elif v == "CRAIN" and lvl == "surface":
            wanted.setdefault("crain", e)
        elif v == "MASSDEN" and lvl == "8 m above ground":
            wanted.setdefault("smoke", e)
        elif v == "TMP" and lvl == "2 m above ground":
            wanted.setdefault("tmp2m", e)
        elif v == "DPT" and lvl == "2 m above ground":
            wanted.setdefault("dpt2m", e)
        elif v == "TCDC" and lvl == "entire atmosphere":
            wanted.setdefault("tcdc", e)
        elif v == "UGRD" and lvl == "10 m above ground":
            wanted.setdefault("u10", e)
        elif v == "VGRD" and lvl == "10 m above ground":
            wanted.setdefault("v10", e)
        elif v == "APCP" and lvl == "surface" and "hour acc" in e.get("time", ""):
            wanted.setdefault("apcp", e)
        elif v == "PRES" and lvl == "surface":
            wanted.setdefault("pres", e)
        elif v == "SNOD" and lvl == "surface":
            wanted.setdefault("snod", e)
        elif v == "MSTAV" and "underground" in lvl:
            wanted.setdefault("mstav", e)
    return wanted


def compute_stp(mlcape: float, mlcin: float, srh01: float, shear06_ms: float) -> float:
    """Fixed-layer Significant Tornado Parameter (STP) with CIN cap suppression."""
    if mlcape < 100.0 or srh01 <= 0.0 or shear06_ms < 12.5:
        return 0.0
    cape_t = mlcape / 1500.0
    srh_t = srh01 / 150.0
    shr_t = min(shear06_ms, 30.0) / 20.0
    if mlcin <= -200.0:
        cin_t = 0.0
    elif mlcin >= -50.0:
        cin_t = 1.0
    else:
        cin_t = (200.0 + mlcin) / 150.0
    return max(0.0, cape_t * srh_t * shr_t * cin_t)


def compute_scp(mucape: float, srh03: float, shear06_ms: float) -> float:
    if mucape < 150.0 or srh03 <= 0.0 or shear06_ms < 10.0:
        return 0.0
    return max(0.0, (mucape / 1000.0) * (srh03 / 50.0) * (min(shear06_ms, 20.0) / 20.0))


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct AWS S3 NOAA HRRR 3km Arkansas Storm/Winter/Smoke Extractor")
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sess = make_session()
    cyc_dt, base_url, fhs = discover_latest_hrrr_cycle(sess)
    hh = cyc_dt.strftime("%H")
    lut_name = "hrrr_conus_3km_hubs_lut_v1.npz"
    lut_exists = (cache_dir / lut_name).exists()

    def _fetch_idx(fh: int):
        grib_url = f"{base_url}/hrrr.t{hh}z.wrfsfcf{fh:02d}.grib2"
        r = sess.get(f"{grib_url}.idx", timeout=12)
        if r.status_code != 200:
            return fh, grib_url, {}
        return fh, grib_url, select_hrrr_records(parse_idx(r.text))

    idx_list = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_fetch_idx, fhs):
            if res[2]:
                idx_list.append(res)

    jobs = []
    for fh, grib_url, sel in idx_list:
        for fld, rec in sel.items():
            jobs.append((fh, fld, grib_url, (rec["offset"], rec["end"])))

    blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18): (fh, fld) for fh, fld, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                blobs[key] = fut.result()
            except Exception:
                continue

    hub_idxs: Optional[np.ndarray] = None
    decoded_count = 0
    # fh -> fld -> array[49]
    grid_vals: Dict[int, Dict[str, np.ndarray]] = {}

    for (fh, fld), blob in sorted(blobs.items()):
        need_coords = (hub_idxs is None) and (not lut_exists)
        try:
            vals, lats, lons = decode_grib_message(blob, need_coords=need_coords)
        except Exception:
            continue
        if hub_idxs is None:
            try:
                hub_idxs = build_or_load_hub_lut(cache_dir, lut_name, lats, lons, len(vals))
            except Exception:
                vals, lats, lons = decode_grib_message(blob, need_coords=True)
                hub_idxs = build_or_load_hub_lut(cache_dir, lut_name, lats, lons, len(vals))
        decoded_count += 1
        grid_vals.setdefault(fh, {})[fld] = vals[hub_idxs]

    if not grid_vals:
        raise RuntimeError("No HRRR 3km GRIB2 messages decoded")

    cities_out: Dict[str, Dict[str, Any]] = {}
    hourly_out: Dict[str, List[Dict[str, Any]]] = {}
    ar_peak_stp = 0.0
    ar_peak_scp = 0.0
    ar_peak_mlcape = 0
    ar_peak_mucape = 0
    ar_peak_srh01 = 0
    ar_peak_srh03 = 0
    ar_peak_shear06 = 0
    ar_peak_uh25 = 0.0
    ar_peak_smoke = 0.0
    ar_top_stp_city: Optional[str] = None
    ar_top_smoke_city: Optional[str] = None
    ar_winter_cities: List[str] = []
    ar_max_snow_depth_in = 0.0
    ar_top_snow_city: Optional[str] = None
    ar_min_soil_moist_pct = 100.0
    ar_driest_soil_city: Optional[str] = None

    for hi, (hub_id, hub_name, _lat, _lon, in_ar) in enumerate(AR_HUBS):
        best_stp = 0.0
        best_scp = 0.0
        best_mlcape = 0.0
        best_mlcin_at_peak = 0.0
        best_mucape = 0.0
        best_srh01 = 0.0
        best_srh03 = 0.0
        best_shear06_kt = 0.0
        best_uh25 = 0.0
        best_gust_mph = 0.0
        best_refc = 0.0
        peak_smoke_ugm3 = 0.0
        has_snow = False
        has_sleet = False
        has_frzr = False
        has_rain = False
        init_snod_in = 0.0
        init_soil_pct: Optional[float] = None
        first_fh = sorted(grid_vals.keys())[0]
        if "snod" in grid_vals[first_fh]:
            sv = float(grid_vals[first_fh]["snod"][hi])
            if math.isfinite(sv) and sv >= 0.0:
                init_snod_in = sv * 39.3701
        if "mstav" in grid_vals[first_fh]:
            mv = float(grid_vals[first_fh]["mstav"][hi])
            # Reject water-masked cells (0.0% or >= 99.5%) so river hubs like West Memphis never false-trigger drought!
            if math.isfinite(mv) and 1.5 <= mv <= 99.0:
                init_soil_pct = mv

        for fh in sorted(grid_vals.keys()):
            fm = grid_vals[fh]
            def _g(k: str) -> float:
                arr = fm.get(k)
                if arr is None:
                    return 0.0
                v = float(arr[hi])
                return v if math.isfinite(v) else 0.0

            mlcape = max(0.0, _g("mlcape"))
            mlcin = _g("mlcin")
            mucape = max(0.0, _g("mucape"))
            srh01 = max(0.0, _g("srh01"))
            srh03 = max(0.0, _g("srh03"))
            ush06 = _g("ush06")
            vsh06 = _g("vsh06")
            shear06_ms = math.hypot(ush06, vsh06)
            shear06_kt = shear06_ms * 1.94384
            uh25 = max(0.0, _g("uh25"))
            gust_mph = max(0.0, _g("gust") * 2.23694)
            refc = _g("refc")
            # HRRR MASSDEN is in kg/m^3 -> convert to ug/m^3 (* 1e9)
            smoke_raw = max(0.0, _g("smoke"))
            smoke_ug = smoke_raw * 1e9 if smoke_raw < 1e-2 else smoke_raw

            stp = compute_stp(mlcape, mlcin, srh01, shear06_ms)
            scp = compute_scp(mucape, srh03, shear06_ms)

            if stp > best_stp:
                best_stp = stp
                best_mlcin_at_peak = mlcin
            if scp > best_scp:
                best_scp = scp
            if mlcape > best_mlcape:
                best_mlcape = mlcape
                if best_stp == 0.0:
                    best_mlcin_at_peak = mlcin
            if mucape > best_mucape:
                best_mucape = mucape
            if srh01 > best_srh01:
                best_srh01 = srh01
            if srh03 > best_srh03:
                best_srh03 = srh03
            if shear06_kt > best_shear06_kt:
                best_shear06_kt = shear06_kt
            if uh25 > best_uh25:
                best_uh25 = uh25
            if gust_mph > best_gust_mph:
                best_gust_mph = gust_mph
            if refc > best_refc:
                best_refc = refc
            if smoke_ug > peak_smoke_ugm3:
                peak_smoke_ugm3 = smoke_ug
            if _g("csnow") >= 0.5:
                has_snow = True
            if _g("cicep") >= 0.5:
                has_sleet = True
            if _g("cfrzr") >= 0.5:
                has_frzr = True
            if _g("crain") >= 0.5:
                has_rain = True

        winter_ptype = (
            "Freezing Rain" if has_frzr else
            "Sleet" if has_sleet else
            "Snow" if has_snow else
            "Rain" if has_rain else "None"
        )
        cities_out[hub_id] = {
            "mlcape_jkg": int(round(best_mlcape)),
            "mlcin_jkg": int(round(best_mlcin_at_peak)),
            "mucape_jkg": int(round(best_mucape)),
            "srh_0_1km": int(round(best_srh01)),
            "srh_0_3km": int(round(best_srh03)),
            "shear_0_6km_kt": int(round(best_shear06_kt)),
            "stp": round(best_stp, 2),
            "scp": round(best_scp, 2),
            "uh25_max": round(best_uh25, 1),
            "gust_mph": int(round(best_gust_mph)),
            "refc_dbz": round(best_refc, 1),
            "smoke_ugm3": round(peak_smoke_ugm3, 1),
            "winter_ptype": winter_ptype,
            "snow_depth_in": round(init_snod_in, 2),
            "soil_moisture_pct": round(init_soil_pct, 1) if init_soil_pct is not None else None,
        }

        # Build 3 km hourly surface timeline (TMP/DPT/WIND/WDIR/CLOUD/QPF/PRES) interpolated onto 1h CT grid
        fh_pts: Dict[int, Dict[str, Any]] = {}
        for fh in sorted(grid_vals.keys()):
            fm = grid_vals[fh]
            if "tmp2m" not in fm:
                continue
            t_k = float(fm["tmp2m"][hi])
            if not math.isfinite(t_k):
                continue
            d_k = float(fm["dpt2m"][hi]) if "dpt2m" in fm and math.isfinite(float(fm["dpt2m"][hi])) else t_k - 5.0
            u10 = float(fm["u10"][hi]) if "u10" in fm and math.isfinite(float(fm["u10"][hi])) else 0.0
            v10 = float(fm["v10"][hi]) if "v10" in fm and math.isfinite(float(fm["v10"][hi])) else 0.0
            w_mph = math.hypot(u10, v10) * 2.23694
            w_dir = (math.degrees(math.atan2(-u10, -v10)) + 360.0) % 360.0
            cld = float(fm["tcdc"][hi]) if "tcdc" in fm and math.isfinite(float(fm["tcdc"][hi])) else 0.0
            qpf = max(0.0, float(fm["apcp"][hi])) / 25.4 if "apcp" in fm and math.isfinite(float(fm["apcp"][hi])) else 0.0
            pres = float(fm["pres"][hi]) / 100.0 if "pres" in fm and math.isfinite(float(fm["pres"][hi])) else 1013.2
            step_ptype = (
                "Freezing Rain" if ("cfrzr" in fm and float(fm["cfrzr"][hi]) >= 0.5) else
                "Sleet" if ("cicep" in fm and float(fm["cicep"][hi]) >= 0.5) else
                "Snow" if ("csnow" in fm and float(fm["csnow"][hi]) >= 0.5) else
                "Rain" if ("crain" in fm and float(fm["crain"][hi]) >= 0.5) else "None"
            )
            fh_pts[fh] = {
                "temp_f": (t_k - 273.15) * 9.0 / 5.0 + 32.0,
                "dew_f": (d_k - 273.15) * 9.0 / 5.0 + 32.0,
                "u10": u10,
                "v10": v10,
                "wind_mph": w_mph,
                "wind_dir_deg": w_dir,
                "cloud_pct": max(0.0, min(100.0, cld)),
                "qpf_in": qpf,
                "pres_hpa": pres,
                "winter_ptype": step_ptype,
            }
        avail = sorted(fh_pts.keys())
        if avail:
            h_list: List[Dict[str, Any]] = []
            for h_step in range(avail[0], avail[-1] + 1):
                if h_step in fh_pts:
                    p0 = p1 = fh_pts[h_step]
                    frac = 0.0
                else:
                    lo_fh = max(k for k in avail if k <= h_step)
                    hi_fh = min(k for k in avail if k >= h_step)
                    p0, p1 = fh_pts[lo_fh], fh_pts[hi_fh]
                    frac = (h_step - lo_fh) / max(1, hi_fh - lo_fh)
                u_i = p0["u10"] + (p1["u10"] - p0["u10"]) * frac
                v_i = p0["v10"] + (p1["v10"] - p0["v10"]) * frac
                valid_ct = (cyc_dt + dt.timedelta(hours=h_step)).astimezone(CT)
                h_list.append(
                    {
                        "time_ct": valid_ct.strftime("%Y-%m-%dT%H:00"),
                        "temp_f": finite_or_none(p0["temp_f"] + (p1["temp_f"] - p0["temp_f"]) * frac, 1),
                        "dew_f": finite_or_none(p0["dew_f"] + (p1["dew_f"] - p0["dew_f"]) * frac, 1),
                        "wind_mph": finite_or_none(math.hypot(u_i, v_i) * 2.23694, 1),
                        "wind_dir_deg": int(round((math.degrees(math.atan2(-u_i, -v_i)) + 360.0) % 360.0)),
                        "cloud_pct": finite_or_none(p0["cloud_pct"] + (p1["cloud_pct"] - p0["cloud_pct"]) * frac, 0),
                        "qpf_in": finite_or_none((p0["qpf_in"] + (p1["qpf_in"] - p0["qpf_in"]) * frac) / max(1, 3 if h_step > 1 else 1), 3),
                        "pres_hpa": finite_or_none(p0["pres_hpa"] + (p1["pres_hpa"] - p0["pres_hpa"]) * frac, 1),
                        "winter_ptype": p0["winter_ptype"] if frac < 0.5 else p1["winter_ptype"],
                    }
                )
            hourly_out[hub_id] = h_list

        if in_ar:
            if best_stp > ar_peak_stp:
                ar_peak_stp = best_stp
                ar_top_stp_city = hub_name
            ar_peak_scp = max(ar_peak_scp, best_scp)
            ar_peak_mlcape = max(ar_peak_mlcape, int(round(best_mlcape)))
            ar_peak_mucape = max(ar_peak_mucape, int(round(best_mucape)))
            ar_peak_srh01 = max(ar_peak_srh01, int(round(best_srh01)))
            ar_peak_srh03 = max(ar_peak_srh03, int(round(best_srh03)))
            ar_peak_shear06 = max(ar_peak_shear06, int(round(best_shear06_kt)))
            ar_peak_uh25 = max(ar_peak_uh25, best_uh25)
            if peak_smoke_ugm3 > ar_peak_smoke:
                ar_peak_smoke = peak_smoke_ugm3
                ar_top_smoke_city = hub_name
            if winter_ptype in ("Freezing Rain", "Sleet", "Snow"):
                ar_winter_cities.append(f"{hub_name} ({winter_ptype})")
            if init_snod_in > ar_max_snow_depth_in:
                ar_max_snow_depth_in = init_snod_in
                ar_top_snow_city = hub_name
            if init_soil_pct is not None and init_soil_pct < ar_min_soil_moist_pct:
                ar_min_soil_moist_pct = init_soil_pct
                ar_driest_soil_city = hub_name

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ HRRR 3km"),
        "resolution_km": 3.0,
        "max_forecast_hour": max(grid_vals.keys()),
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "ar_peaks": {
            "stp": round(ar_peak_stp, 2),
            "top_stp_city": ar_top_stp_city if ar_peak_stp >= 0.3 else None,
            "scp": round(ar_peak_scp, 2),
            "mlcape_jkg": ar_peak_mlcape,
            "mucape_jkg": ar_peak_mucape,
            "srh_0_1km": ar_peak_srh01,
            "srh_0_3km": ar_peak_srh03,
            "shear_0_6km_kt": ar_peak_shear06,
            "uh25_max": round(ar_peak_uh25, 1),
            "smoke_ugm3": round(ar_peak_smoke, 1),
            "top_smoke_city": ar_top_smoke_city if ar_peak_smoke >= 15.0 else None,
            "winter_cities": ar_winter_cities[:8],
            "max_snow_depth_in": round(ar_max_snow_depth_in, 2),
            "top_snow_city": ar_top_snow_city if ar_max_snow_depth_in >= 0.5 else None,
            "min_soil_moisture_pct": round(ar_min_soil_moist_pct, 1) if ar_min_soil_moist_pct < 100.0 else None,
            "driest_soil_city": ar_driest_soil_city if ar_min_soil_moist_pct <= 25.0 else None,
        },
        "cities": cities_out,
        "hourly": hourly_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
