#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Operational 3 km NOAA RRFS v1 CONUS Extractor.
100% FOSS / Open-Data (AWS `s3://noaa-rrfs-ops-pds` primary + NOAA/NCEP NOMADS fallback, zero Open-Meteo quota).

Extracts high-resolution 3 km CONUS RRFS surface, hourly, daily, soil moisture, snow depth,
and convective storm diagnostics across all 61 Arkansas/border hubs out to 18–84 hours:
  - 2m Temp (`TMP`), 2m Dewpoint (`DPT`), 10m Winds (`UGRD`/`VGRD`), Surface Gust (`GUST`),
    Total Cloud Cover (`TCDC`), Hourly/Step Precip (`APCP`)
  - Convective: 90-0 mb MLCAPE, 0-1 km & 0-3 km SRH (`HLCY`), 2-5 km Max Updraft Helicity (`MXUPHL`), `REFC`
  - Land Surface: 3 km Snow Depth (`SNOD`) & 10 cm Volumetric Soil Moisture (`SOILW`)
  - Note: Per NWS SCN 26-048 (.aaf), operational RRFS v1 does not output freezing rain / sleet accumulations.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    RASTER_N,
    build_or_load_grid_lut,
    build_or_load_hub_lut,
    decode_grib_message,
    finite_or_none,
    http_get_range,
    http_get_text_bounded,
    make_session,
    parallel_decode_grib_blobs,
    parse_idx,
    write_ar_raster_bundle,
)

S3_RRFS_BASE = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"
NOMADS_RRFS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/rrfs/prod"
RRFS_BASES = [S3_RRFS_BASE, NOMADS_RRFS_BASE]
CT = ZoneInfo("America/Chicago")


def discover_latest_rrfs_cycle(sess) -> Tuple[dt.datetime, str, List[int]]:
    """Find newest completed operational NOAA RRFS v1 3 km CONUS cycle (AWS S3 primary, NOMADS fallback).
    Synoptic 00/06/12/18Z cycles extend through 84h (f084); hourly off-synoptic cycles run through 18h."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    for dh in range(1, 10):
        cyc_dt = (now_utc - dt.timedelta(hours=dh)).replace(minute=0, second=0, microsecond=0)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        for root in RRFS_BASES:
            base_url = f"{root}/rrfs.{ymd}/{hh}"
            probe = f"{base_url}/rrfs.t{hh}z.2dfld.3km.f018.conus.grib2.idx"
            try:
                r = sess.head(probe, timeout=8)
                if r.status_code == 200:
                    fhs = [1, 3, 6, 9, 12, 15, 18]
                    if cyc_dt.hour in (0, 6, 12, 18):
                        for ext in (24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84):
                            try:
                                if sess.head(
                                    f"{base_url}/rrfs.t{hh}z.2dfld.3km.f{ext:03d}.conus.grib2.idx",
                                    timeout=6,
                                ).status_code == 200:
                                    fhs.append(ext)
                                else:
                                    break
                            except Exception:
                                break
                    return cyc_dt, base_url, fhs
            except Exception:
                continue
    raise RuntimeError("No complete operational NOAA RRFS 3km CONUS cycle found on AWS S3 or NOMADS")


def select_rrfs_records(entries: List[Dict[str, Any]], include_land: bool) -> Dict[str, Dict[str, Any]]:
    wanted: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        v, lvl, tm = e["var"], e["level"], e.get("time", "")
        if v == "TMP" and lvl == "2 m above ground":
            wanted.setdefault("tmp2m", e)
        elif v == "DPT" and lvl == "2 m above ground":
            wanted.setdefault("dpt2m", e)
        elif v == "UGRD" and lvl == "10 m above ground":
            wanted.setdefault("u10", e)
        elif v == "VGRD" and lvl == "10 m above ground":
            wanted.setdefault("v10", e)
        elif v == "GUST" and lvl == "surface":
            wanted.setdefault("gust", e)
        elif v == "TCDC" and "entire atmosphere" in lvl and "ave" not in tm:
            wanted.setdefault("tcdc", e)
        elif v == "APCP" and lvl == "surface" and "hour acc" in tm:
            m_acc = re.search(r"(\d+)-(\d+)\s+hour\s+acc", tm)
            span = (int(m_acc.group(2)) - int(m_acc.group(1))) if m_acc else 99
            prev_apcp = wanted.get("apcp")
            prev_span = int(prev_apcp.get("_span", 99)) if prev_apcp else 99
            # Strictly prefer 1-hour step accumulation (span==1) so 3-6h or 0-N never overwrites 1h!
            if prev_apcp is None or span < prev_span:
                ec = dict(e)
                ec["_span"] = max(1, span)
                wanted["apcp"] = ec
        elif v == "REFC" and "entire atmosphere" in lvl:
            wanted.setdefault("refc", e)
        elif v == "MXUPHL" and lvl == "5000-2000 m above ground":
            wanted.setdefault("uh25", e)
        elif v == "CAPE" and lvl == "90-0 mb above ground":
            wanted.setdefault("mlcape", e)
        elif v == "HLCY" and lvl == "1000-0 m above ground":
            wanted.setdefault("srh01", e)
        elif include_land and v == "SNOD" and lvl == "surface":
            wanted.setdefault("snod", e)
        elif include_land and v == "SOILW" and "0.1-0.1 m" in lvl:
            wanted.setdefault("soilw", e)
        elif include_land and v == "MSTAV" and "underground" in lvl:
            wanted.setdefault("mstav", e)
    return wanted


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct Operational 3km NOAA RRFS CONUS Arkansas Extractor")
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sess = make_session()
    cyc_dt, base_url, fhs = discover_latest_rrfs_cycle(sess)
    hh = cyc_dt.strftime("%H")
    lut_name = "rrfs_conus_3km_hubs_lut_v1.npz"
    grid_lut_name = f"rrfs_conus_3km_grid{RASTER_N}_lut_v1.npz"
    lut_exists = (cache_dir / lut_name).exists() and (cache_dir / grid_lut_name).exists()

    def _fetch_idx(fh: int):
        grib_url = f"{base_url}/rrfs.t{hh}z.2dfld.3km.f{fh:03d}.conus.grib2"
        txt = http_get_text_bounded(sess, f"{grib_url}.idx", timeout=12, retries=2)
        if txt is None:
            return fh, grib_url, {}
        return fh, grib_url, select_rrfs_records(parse_idx(txt), include_land=(fh == fhs[0]))

    idx_list = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_fetch_idx, fhs):
            if res[2]:
                idx_list.append(res)

    jobs = []
    fh_apcp_span: Dict[int, int] = {}
    for fh, grib_url, sel in idx_list:
        if "apcp" in sel:
            fh_apcp_span[fh] = max(1, int(sel["apcp"].get("_span", 1)))
        for fld, rec in sel.items():
            jobs.append((fh, fld, grib_url, (rec["offset"], rec["end"])))

    blobs: Dict[Tuple[int, str], bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 20, 3): (fh, fld) for fh, fld, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                blobs[key] = fut.result()
            except Exception:
                continue

    if not blobs:
        raise RuntimeError("No NOAA RRFS 3km CONUS GRIB2 messages downloaded")

    sorted_items = sorted(blobs.items())
    first_key, first_blob = sorted_items[0]
    vals0, lats0, lons0 = decode_grib_message(first_blob, need_coords=(not lut_exists))
    try:
        hub_idxs = build_or_load_hub_lut(cache_dir, lut_name, lats0, lons0, len(vals0))
        grid_idxs = build_or_load_grid_lut(cache_dir, grid_lut_name, lats0, lons0, len(vals0), grid_n=RASTER_N)
    except Exception:
        vals0, lats0, lons0 = decode_grib_message(first_blob, need_coords=True)
        hub_idxs = build_or_load_hub_lut(cache_dir, lut_name, lats0, lons0, len(vals0))
        grid_idxs = build_or_load_grid_lut(cache_dir, grid_lut_name, lats0, lons0, len(vals0), grid_n=RASTER_N)

    decoded_map: Dict[Tuple[int, str], Tuple[np.ndarray, Optional[np.ndarray]]] = {
        first_key: (vals0[hub_idxs].copy(), vals0[grid_idxs].copy())
    }
    if len(sorted_items) > 1:
        decoded_map.update(parallel_decode_grib_blobs(sorted_items[1:], hub_idxs, grid_idxs, max_workers=8))
    decoded_count = len(decoded_map)

    grid_vals: Dict[int, Dict[str, np.ndarray]] = {}
    raster_vals: Dict[int, Dict[str, np.ndarray]] = {}
    for (fh, fld), (hv, gv) in decoded_map.items():
        grid_vals.setdefault(fh, {})[fld] = hv
        if gv is not None:
            raster_vals.setdefault(fh, {})[fld] = gv

    if not grid_vals:
        raise RuntimeError("No NOAA RRFS 3km CONUS GRIB2 messages decoded")

    cities_out: Dict[str, Dict[str, Any]] = {}
    hourly_out: Dict[str, List[Dict[str, Any]]] = {}
    ar_peak_uh25 = 0.0
    ar_peak_mlcape = 0
    ar_peak_srh01 = 0
    all_fhs_sorted = sorted(grid_vals.keys())
    first_fh = all_fhs_sorted[0]
    now_utc = dt.datetime.now(dt.timezone.utc)
    d1_date_utc = (now_utc - dt.timedelta(hours=6)).date()
    d1_end_utc = dt.datetime.combine(
        d1_date_utc + dt.timedelta(days=1),
        dt.time(12, 0),
        tzinfo=dt.timezone.utc,
    )
    max_valid_utc = cyc_dt + dt.timedelta(hours=all_fhs_sorted[-1])
    min_active_utc = min(now_utc - dt.timedelta(minutes=45), max_valid_utc - dt.timedelta(minutes=1))

    for hi, (hub_id, _hub_name, _lat, _lon, in_ar) in enumerate(AR_HUBS):
        best_mlcape = 0.0
        best_srh01 = 0.0
        best_uh25 = 0.0
        best_gust = 0.0
        best_refc = 0.0
        fh_pts: Dict[int, Dict[str, Any]] = {}

        for fh in sorted(grid_vals.keys()):
            fm = grid_vals[fh]
            valid_utc = cyc_dt + dt.timedelta(hours=fh)
            in_spc_day1 = (valid_utc >= min_active_utc) and (valid_utc <= d1_end_utc)
            def _g(k: str) -> Optional[float]:
                arr = fm.get(k)
                if arr is None:
                    return None
                v = float(arr[hi])
                return v if math.isfinite(v) else None

            if in_spc_day1:
                mlc_v = max(0.0, _g("mlcape") or 0.0)
                best_mlcape = max(best_mlcape, mlc_v)
                if mlc_v >= 100.0:
                    best_srh01 = max(best_srh01, max(0.0, _g("srh01") or 0.0))
                best_uh25 = max(best_uh25, max(0.0, _g("uh25") or 0.0))
                best_gust = max(best_gust, max(0.0, (_g("gust") or 0.0) * 2.23694))
                best_refc = max(best_refc, _g("refc") or 0.0)

            t_k = _g("tmp2m")
            if t_k is None:
                continue
            d_k = _g("dpt2m") or (t_k - 5.0)
            u10 = _g("u10") or 0.0
            v10 = _g("v10") or 0.0
            cld = _g("tcdc") or 0.0
            apcp_span = max(1, int(fh_apcp_span.get(fh, 1)))
            qpf = max(0.0, _g("apcp") or 0.0) / (25.4 * apcp_span)
            fh_pts[fh] = {
                "temp_f": (t_k - 273.15) * 9.0 / 5.0 + 32.0,
                "dew_f": (d_k - 273.15) * 9.0 / 5.0 + 32.0,
                "u10": u10,
                "v10": v10,
                "cloud_pct": max(0.0, min(100.0, cld)),
                "qpf_in": qpf,
            }

        snod_in = 0.0
        if "snod" in grid_vals[first_fh]:
            sv = float(grid_vals[first_fh]["snod"][hi])
            if math.isfinite(sv) and sv >= 0.0:
                snod_in = sv * 39.3701
        soilw_10cm: Optional[float] = None
        if "soilw" in grid_vals[first_fh]:
            sw = float(grid_vals[first_fh]["soilw"][hi])
            if math.isfinite(sw) and 0.0 <= sw <= 1.0:
                soilw_10cm = sw
        soil_moisture_pct: Optional[float] = None
        if "mstav" in grid_vals[first_fh]:
            mv = float(grid_vals[first_fh]["mstav"][hi])
            if math.isfinite(mv) and 1.5 <= mv <= 99.0:
                soil_moisture_pct = mv
        elif soilw_10cm is not None and soilw_10cm > 0.02:
            # Map volumetric water content (wilting ~0.08 to field capacity ~0.38 m3/m3) to 0-100% availability
            soil_moisture_pct = max(0.0, min(100.0, (soilw_10cm - 0.08) / 0.30 * 100.0))

        cities_out[hub_id] = {
            "mlcape_jkg": int(round(best_mlcape)),
            "srh_0_1km": int(round(best_srh01)),
            "uh25_max": round(best_uh25, 1),
            "gust_mph": int(round(best_gust)),
            "refc_dbz": round(best_refc, 1),
            "snow_depth_in": round(snod_in, 2),
            "soilw_10cm": round(soilw_10cm, 3) if soilw_10cm is not None else None,
            "soil_moisture_pct": round(soil_moisture_pct, 1) if soil_moisture_pct is not None else None,
        }
        if in_ar:
            ar_peak_uh25 = max(ar_peak_uh25, best_uh25)
            ar_peak_mlcape = max(ar_peak_mlcape, int(round(best_mlcape)))
            ar_peak_srh01 = max(ar_peak_srh01, int(round(best_srh01)))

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
                        "cloud_pct": finite_or_none(p0["cloud_pct"] + (p1["cloud_pct"] - p0["cloud_pct"]) * frac, 0),
                        "qpf_in": finite_or_none(p0["qpf_in"] + (p1["qpf_in"] - p0["qpf_in"]) * frac, 3),
                    }
                )
            hourly_out[hub_id] = h_list

    # Build & atomically write native 3 km 128x128 Arkansas statewide RRFS raster bundle
    if raster_vals:
        g_sz = RASTER_N * RASTER_N
        r_fhs = sorted(raster_vals.keys())
        r_mlcape = np.zeros(g_sz, dtype=np.float32)
        r_srh01 = np.zeros(g_sz, dtype=np.float32)
        r_uh25 = np.zeros(g_sz, dtype=np.float32)
        r_gust = np.zeros(g_sz, dtype=np.float32)
        r_refc = np.zeros(g_sz, dtype=np.float32)
        r_snod = np.zeros(g_sz, dtype=np.float32)
        r_soilw = np.full(g_sz, np.nan, dtype=np.float32)
        r_soil_pct = np.full(g_sz, np.nan, dtype=np.float32)

        first_rf = raster_vals[r_fhs[0]]
        if "snod" in first_rf:
            s_arr = first_rf["snod"]
            r_snod = np.where(np.isfinite(s_arr) & (s_arr >= 0.0), s_arr * 39.3701, 0.0).astype(np.float32)
        if "soilw" in first_rf:
            sw_arr = first_rf["soilw"]
            r_soilw = np.where(np.isfinite(sw_arr) & (sw_arr > 0.02) & (sw_arr <= 1.0), sw_arr, np.nan).astype(np.float32)
        if "mstav" in first_rf:
            mv_arr = first_rf["mstav"]
            r_soil_pct = np.where(np.isfinite(mv_arr) & (mv_arr >= 1.5) & (mv_arr <= 99.0), mv_arr, np.nan).astype(np.float32)
        elif "soilw" in first_rf:
            r_soil_pct = np.where(np.isfinite(r_soilw), np.clip((r_soilw - 0.08) / 0.30 * 100.0, 0.0, 100.0), np.nan).astype(np.float32)

        r_layers: Dict[str, np.ndarray] = {}
        r_hourly_times: List[str] = []
        for fh in r_fhs:
            fm = raster_vals[fh]
            valid_utc = cyc_dt + dt.timedelta(hours=fh)
            in_spc_day1_r = (valid_utc >= min_active_utc) and (valid_utc <= d1_end_utc)
            def _ra(k: str) -> np.ndarray:
                a = fm.get(k)
                if a is None:
                    return np.zeros(g_sz, dtype=np.float32)
                return np.where(np.isfinite(a), a, 0.0).astype(np.float32)

            if in_spc_day1_r:
                mlc_r = np.maximum(0.0, _ra("mlcape"))
                r_mlcape = np.maximum(r_mlcape, mlc_r)
                r_srh01 = np.where(mlc_r >= 100.0, np.maximum(r_srh01, np.maximum(0.0, _ra("srh01"))), r_srh01)
                r_uh25 = np.maximum(r_uh25, np.maximum(0.0, _ra("uh25")))
                r_gust = np.maximum(r_gust, np.maximum(0.0, _ra("gust") * 2.23694))
                r_refc = np.maximum(r_refc, _ra("refc"))

            if "tmp2m" in fm:
                t_ct = (cyc_dt + dt.timedelta(hours=fh)).astimezone(CT).strftime("%Y-%m-%dT%H:00")
                r_hourly_times.append(t_ct)
                tk = fm["tmp2m"]
                r_layers[f"h:{t_ct}:temp_f"] = np.where(np.isfinite(tk), (tk - 273.15) * 9.0 / 5.0 + 32.0, np.nan).astype(np.float32)
                if "dpt2m" in fm:
                    dk = fm["dpt2m"]
                    r_layers[f"h:{t_ct}:dew_f"] = np.where(np.isfinite(dk), (dk - 273.15) * 9.0 / 5.0 + 32.0, np.nan).astype(np.float32)
                if "u10" in fm and "v10" in fm:
                    r_layers[f"h:{t_ct}:wind_mph"] = (np.hypot(_ra("u10"), _ra("v10")) * 2.23694).astype(np.float32)
                if "tcdc" in fm:
                    r_layers[f"h:{t_ct}:cloud_pct"] = np.clip(_ra("tcdc"), 0.0, 100.0).astype(np.float32)
                if "apcp" in fm:
                    apcp_span_r = max(1, int(fh_apcp_span.get(fh, 1)))
                    r_layers[f"h:{t_ct}:qpf_in"] = (np.maximum(0.0, _ra("apcp")) / (25.4 * apcp_span_r)).astype(np.float32)

        r_layers.update(
            {
                "mlcape": r_mlcape,
                "srh01": r_srh01,
                "uh25": r_uh25,
                "gust_mph": r_gust,
                "soil_pct": r_soil_pct,
                "refc_dbz": r_refc,
                "snod_in": r_snod,
                "soilw": r_soilw,
            }
        )
        try:
            write_ar_raster_bundle(
                cache_dir / "rasters" / "rrfs_ar128.bin",
                {
                    "model": "noaa_rrfs_3km",
                    "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "hourly_times": r_hourly_times,
                },
                r_layers,
                grid_n=RASTER_N,
            )
        except Exception:
            pass

    out = {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ RRFS 3km"),
        "resolution_km": 3.0,
        "raster_grid_n": RASTER_N,
        "max_forecast_hour": max(grid_vals.keys()),
        "records_decoded": decoded_count,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "ar_peaks": {
            "mlcape_jkg": ar_peak_mlcape,
            "srh_0_1km": ar_peak_srh01,
            "uh25_max": round(ar_peak_uh25, 1),
        },
        "cities": cities_out,
        "hourly": hourly_out,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
