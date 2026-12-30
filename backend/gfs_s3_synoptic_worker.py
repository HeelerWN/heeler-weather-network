#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 NOAA GFS 0.25° Synoptic, Severe & Stratosphere Extractor.
100% FOSS / Open-Data (`s3://noaa-gfs-bdp-pds`, US Public Domain).

Permanently replaces all operational UCAR/NSF Unidata THREDDS calls AND migrates Stratospheric Polar
Vortex (10 hPa / 100 hPa) & 500 hPa CONUS synoptic backup off Open-Meteo onto zero-quota AWS S3!

Modes:
  --mode severe   : Day 1–2 Arkansas severe backup (CAPE, 0°C freezing level, surface gust, 0–1/0–3 km SRH,
                    0–6 km bulk shear) across all 61 Arkansas/border hubs in ~2s.
  --mode synoptic : Days 1–14 3×4 CONUS 500 hPa HGT/U/V + 250 hPa Jet + 850 hPa T + PRMSL grid AND
                    Northern Hemisphere 10 hPa / 100 hPa Stratospheric Polar Vortex (60°N zonal wind u10,
                    60–90°N polar cap T10, 45–75°N eddy meridional heat flux v'T' at 100 hPa for SSW &
                    Planetary Wave Reflection diagnostics, plus 100 hPa NA/Siberia dipole!).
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

import eccodes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    finite_or_none,
    http_get_range,
    http_get_text_bounded,
    make_session,
    parse_idx,
)

S3_GFS_BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
NOMADS_GFS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"
GFS_BASES = [S3_GFS_BASE, NOMADS_GFS_BASE]

SYNOPTIC_LATS = [28.0, 35.0, 42.0]
SYNOPTIC_LONS = [-105.0, -98.0, -91.0, -84.0]


def _weighted_nanmean(vals: np.ndarray, weights: np.ndarray) -> Optional[float]:
    fin = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(fin):
        return None
    w_sum = float(np.sum(weights[fin]))
    if w_sum <= 0.0:
        return None
    return float(np.sum(vals[fin] * weights[fin]) / w_sum)


def _compute_bunkers_srh_0_1km(
    u10: float,
    v10: float,
    u925: float,
    v925: float,
    u850: float,
    v850: float,
    u500: float,
    v500: float,
) -> float:
    """Right-moving Bunkers ID 0–1 km Storm-Relative Helicity (m^2/s^2) from GFS 10m/925/850/500 mb winds."""
    # Deep 0–6 km bulk shear & approximate mean wind (10m -> 500 mb ~ 5.5 km AGL)
    su, sv = u500 - u10, v500 - v10
    smag = math.hypot(su, sv)
    mean_u = 0.25 * u10 + 0.20 * u925 + 0.20 * u850 + 0.35 * u500
    mean_v = 0.25 * v10 + 0.20 * v925 + 0.20 * v850 + 0.35 * v500
    if smag >= 1.0:
        cu = mean_u + 7.5 * (sv / smag)
        cv = mean_v - 7.5 * (su / smag)
    else:
        cu, cv = mean_u, mean_v
    # Interpolate 1,000 m AGL between ~750 m (925 mb) and ~1,450 m (850 mb)
    u1k = 0.64 * u925 + 0.36 * u850
    v1k = 0.64 * v925 + 0.36 * v850
    pts = [(u10, v10), (u925, v925), (u1k, v1k)]
    srh = 0.0
    for (ua, va), (ub, vb) in zip(pts[:-1], pts[1:]):
        srh += (ub - cu) * (va - cv) - (ua - cu) * (vb - cv)
    return max(0.0, srh)


def discover_latest_gfs_cycle(sess, check_fh: int = 36) -> Tuple[dt.datetime, str, str]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for step in range(8):
        cyc_dt = anchor - dt.timedelta(hours=6 * step)
        ymd = cyc_dt.strftime("%Y%m%d")
        hh = cyc_dt.strftime("%H")
        for root in GFS_BASES:
            prefix = f"{root}/gfs.{ymd}/{hh}/atmos"
            probe = f"{prefix}/gfs.t{hh}z.pgrb2.0p25.f{check_fh:03d}.idx"
            try:
                if sess.head(probe, timeout=8).status_code == 200:
                    return cyc_dt, prefix, hh
            except Exception:
                continue
    raise RuntimeError(f"No complete NOAA GFS 0.25° cycle (f{check_fh:03d}) found on AWS S3 or NOMADS")


def decode_regular_grib_grid(raw: bytes) -> Tuple[np.ndarray, float, float, float, float, int]:
    """Decode regular 0.25° GFS grid into (2D float32 [nj, ni], lat0, lon0, dlat, dlon, j_pos)."""
    gid = eccodes.codes_new_from_message(raw)
    if gid is None:
        raise RuntimeError("ecCodes returned null GRIB handle")
    try:
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
        lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
        dlat = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
        dlon = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
        j_pos = int(eccodes.codes_get(gid, "jScansPositively"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32)
        try:
            mv = float(eccodes.codes_get(gid, "missingValue"))
            n_miss = int(eccodes.codes_get(gid, "numberOfMissing"))
        except Exception:
            mv, n_miss = 9999.0, 0
        bad = (~np.isfinite(vals)) | (np.abs(vals) > 1e18)
        if n_miss > 0:
            bad |= np.isclose(vals, mv, rtol=0.0, atol=1e-5)
        if np.any(bad):
            vals = vals.copy()
            vals[bad] = np.nan
        return vals.reshape((nj, ni)), lat0, lon0, dlat, dlon, j_pos
    finally:
        eccodes.codes_release(gid)


def sample_point(grid: np.ndarray, lat0: float, lon0: float, dlat: float, dlon: float, j_pos: int, lat: float, lon: float) -> Optional[float]:
    nj, ni = grid.shape
    c_f = (((lon % 360.0) - lon0) / dlon) if lon0 >= 0.0 else ((lon - lon0) / dlon)
    r_f = ((lat - lat0) / dlat) if j_pos else ((lat0 - lat) / dlat)
    r0 = max(0, min(nj - 2, int(math.floor(r_f))))
    c0 = int(math.floor(c_f)) % ni
    c1 = (c0 + 1) % ni
    fr = max(0.0, min(1.0, r_f - r0))
    fc = max(0.0, min(1.0, c_f - math.floor(c_f)))
    pts = (
        (float(grid[r0, c0]), (1.0 - fr) * (1.0 - fc)),
        (float(grid[r0, c1]), (1.0 - fr) * fc),
        (float(grid[r0 + 1, c0]), fr * (1.0 - fc)),
        (float(grid[r0 + 1, c1]), fr * fc),
    )
    vs, ws = 0.0, 0.0
    for v, w in pts:
        if math.isfinite(v):
            vs += v * w
            ws += w
    return (vs / ws) if ws > 0.0 else None


def run_severe_mode(sess) -> Dict[str, Any]:
    t0 = time.time()
    cyc_dt, prefix, hh = discover_latest_gfs_cycle(sess, check_fh=36)
    fhs = [6, 12, 18, 24, 30, 36]
    matchers = {
        "cape": ("CAPE", "surface"),
        "frz_m": ("HGT", "0C isotherm"),
        "gust": ("GUST", "surface"),
        "srh01": ("HLCY", "1000-0 m above ground"),
        "srh03": ("HLCY", "3000-0 m above ground"),
        "u10": ("UGRD", "10 m above ground"),
        "v10": ("VGRD", "10 m above ground"),
        "u925": ("UGRD", "925 mb"),
        "v925": ("VGRD", "925 mb"),
        "u850": ("UGRD", "850 mb"),
        "v850": ("VGRD", "850 mb"),
        "u500": ("UGRD", "500 mb"),
        "v500": ("VGRD", "500 mb"),
    }

    def _fetch_idx(fh: int):
        url = f"{prefix}/gfs.t{hh}z.pgrb2.0p25.f{fh:03d}"
        txt = http_get_text_bounded(sess, f"{url}.idx", timeout=10, retries=2)
        if not txt:
            return fh, url, {}
        sel: Dict[str, Tuple[int, Optional[int]]] = {}
        for e in parse_idx(txt):
            for k, (wv, wl) in matchers.items():
                if k not in sel and e["var"] == wv and e["level"] == wl:
                    sel[k] = (e["offset"], e["end"])
        return fh, url, sel

    jobs: List[Tuple[int, str, str, Tuple[int, Optional[int]]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for fh, url, sel in ex.map(_fetch_idx, fhs):
            for k, rng in sel.items():
                jobs.append((fh, k, url, rng))

    decoded: Dict[Tuple[int, str], np.ndarray] = {}
    grid_meta: Optional[Tuple[float, float, float, float, int]] = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18, 2): (fh, k) for fh, k, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                g, lat0, lon0, dlat, dlon, j_pos = decode_regular_grib_grid(fut.result())
                decoded[key] = g
                if grid_meta is None:
                    grid_meta = (lat0, lon0, dlat, dlon, j_pos)
            except Exception:
                continue

    if not decoded or grid_meta is None:
        raise RuntimeError("No GFS 0.25° severe GRIB2 fields decoded")
    lat0, lon0, dlat, dlon, j_pos = grid_meta

    cities_out: Dict[str, Dict[str, Any]] = {}
    ar_frz_vals: List[float] = []
    ar_peak_srh01 = 0
    ar_peak_srh03 = 0
    for hub_id, _name, lat, lon, in_ar in AR_HUBS:
        peak_cape = 0.0
        peak_gust_mph = 0.0
        min_frz_ft = 18000.0
        frz_samples: List[float] = []
        peak_srh01 = 0.0
        peak_srh03 = 0.0
        peak_sh06 = 0.0
        for fh in fhs:
            c = sample_point(decoded[(fh, "cape")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "cape") in decoded else None
            if c is not None:
                peak_cape = max(peak_cape, max(0.0, c))
            g = sample_point(decoded[(fh, "gust")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "gust") in decoded else None
            if g is not None:
                peak_gust_mph = max(peak_gust_mph, max(0.0, g * 2.23694))
            fz = sample_point(decoded[(fh, "frz_m")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "frz_m") in decoded else None
            if fz is not None and fz >= 0.0:
                ft = fz * 3.28084
                frz_samples.append(ft)
                min_frz_ft = min(min_frz_ft, ft)
            s1 = sample_point(decoded[(fh, "srh01")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "srh01") in decoded else None
            if s1 is not None:
                peak_srh01 = max(peak_srh01, max(0.0, s1))
            s3 = sample_point(decoded[(fh, "srh03")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "srh03") in decoded else None
            if s3 is not None:
                peak_srh03 = max(peak_srh03, max(0.0, s3))
            if all((fh, k) in decoded for k in ("u10", "v10", "u500", "v500")):
                u10 = sample_point(decoded[(fh, "u10")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                v10 = sample_point(decoded[(fh, "v10")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                u500 = sample_point(decoded[(fh, "u500")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                v500 = sample_point(decoded[(fh, "v500")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                if None not in (u10, v10, u500, v500):
                    peak_sh06 = max(peak_sh06, math.hypot(u500 - u10, v500 - v10) * 1.94384)
                    # GFS pgrb2.0p25 omits HLCY:1000-0 m -> compute right-moving Bunkers 0–1 km SRH directly!
                    if s1 is None and all((fh, k) in decoded for k in ("u925", "v925", "u850", "v850")):
                        u925 = sample_point(decoded[(fh, "u925")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                        v925 = sample_point(decoded[(fh, "v925")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                        u850 = sample_point(decoded[(fh, "u850")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                        v850 = sample_point(decoded[(fh, "v850")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                        if None not in (u925, v925, u850, v850):
                            peak_srh01 = max(
                                peak_srh01,
                                _compute_bunkers_srh_0_1km(u10, v10, u925, v925, u850, v850, u500, v500),
                            )
        avg_frz = (sum(frz_samples) / len(frz_samples)) if frz_samples else 12000.0
        if in_ar:
            ar_frz_vals.append(avg_frz)
            ar_peak_srh01 = max(ar_peak_srh01, int(round(peak_srh01)))
            ar_peak_srh03 = max(ar_peak_srh03, int(round(peak_srh03)))
        cities_out[hub_id] = {
            "peak_cape": int(round(peak_cape)),
            "peak_gust_mph": int(round(peak_gust_mph)),
            "min_frz_ft": int(round(min_frz_ft if frz_samples else 12000.0)),
            "srh_0_1km": int(round(peak_srh01)),
            "srh_0_3km": int(round(peak_srh03)),
            "shear_0_6km_kt": int(round(peak_sh06)),
        }
    reg_frz = int(round((sum(ar_frz_vals) / len(ar_frz_vals)) / 100.0) * 100) if ar_frz_vals else 12000
    return {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ NOAA GFS 0.25° (AWS S3)"),
        "regional_frz_ft": reg_frz,
        "ar_peak_srh_0_1km": ar_peak_srh01,
        "ar_peak_srh_0_3km": ar_peak_srh03,
        "records_decoded": len(decoded),
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "cities": cities_out,
    }


def _row_idx_for_lat(lat0: float, dlat: float, j_pos: int, nj: int, lat: float) -> int:
    r = ((lat - lat0) / dlat) if j_pos else ((lat0 - lat) / dlat)
    return max(0, min(nj - 1, int(round(r))))


def run_synoptic_mode(sess) -> Dict[str, Any]:
    """Direct zero-quota AWS S3 GFS 0.25° Days 1–14 500 hPa synoptic backup + 10 hPa/100 hPa SPV & Wave Reflection."""
    t0 = time.time()
    cyc_dt, prefix, hh = discover_latest_gfs_cycle(sess, check_fh=336)
    # Daily 12Z valid steps through Day 14 (step by 6h so 06Z/18Z cycles align cleanly to 12Z valid times!)
    fhs = [fh for fh in range(6, 349, 6) if ((cyc_dt.hour + fh) % 24) == 12][:14]
    if not fhs:
        fhs = list(range(24, 337, 24))
    spv_fhs = {
        fhs[0],
        fhs[min(2, len(fhs) - 1)],
        fhs[min(5, len(fhs) - 1)],
        fhs[min(7, len(fhs) - 1)],
        fhs[min(9, len(fhs) - 1)],
    }

    def _fetch_idx(fh: int):
        url = f"{prefix}/gfs.t{hh}z.pgrb2.0p25.f{fh:03d}"
        txt = http_get_text_bounded(sess, f"{url}.idx", timeout=10, retries=2)
        if not txt:
            return fh, url, {}
        matchers = {
            "z500": ("HGT", "500 mb"),
            "u500": ("UGRD", "500 mb"),
            "v500": ("VGRD", "500 mb"),
            "t850": ("TMP", "850 mb"),
            "u250": ("UGRD", "250 mb"),
            "v250": ("VGRD", "250 mb"),
            "prmsl": ("PRMSL", "mean sea level"),
        }
        if fh in spv_fhs:
            matchers.update({
                "u10mb": ("UGRD", "10 mb"),
                "t10mb": ("TMP", "10 mb"),
                "t100mb": ("TMP", "100 mb"),
                "v100mb": ("VGRD", "100 mb"),
            })
        sel: Dict[str, Tuple[int, Optional[int]]] = {}
        for e in parse_idx(txt):
            for k, (wv, wl) in matchers.items():
                if k not in sel and e["var"] == wv and e["level"] == wl:
                    sel[k] = (e["offset"], e["end"])
        return fh, url, sel

    jobs: List[Tuple[int, str, str, Tuple[int, Optional[int]]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for fh, url, sel in ex.map(_fetch_idx, fhs):
            for k, rng in sel.items():
                jobs.append((fh, k, url, rng))

    decoded: Dict[Tuple[int, str], np.ndarray] = {}
    grid_meta: Optional[Tuple[float, float, float, float, int]] = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        fmap = {ex.submit(http_get_range, sess, url, rng, 18, 2): (fh, k) for fh, k, url, rng in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            key = fmap[fut]
            try:
                g, lat0, lon0, dlat, dlon, j_pos = decode_regular_grib_grid(fut.result())
                decoded[key] = g
                if grid_meta is None:
                    grid_meta = (lat0, lon0, dlat, dlon, j_pos)
            except Exception:
                continue

    if not decoded or grid_meta is None:
        raise RuntimeError("No GFS 0.25° synoptic/SPV GRIB2 fields decoded")
    lat0, lon0, dlat, dlon, j_pos = grid_meta

    # 1. Build 3x4 CONUS regional daily synoptic snapshots
    synoptic_days: Dict[str, List[Dict[str, Any]]] = {}
    for fh in sorted(fhs):
        if (fh, "z500") not in decoded:
            continue
        day_iso = (cyc_dt + dt.timedelta(hours=fh)).strftime("%Y-%m-%d")
        pts = []
        for lat in SYNOPTIC_LATS:
            for lon in SYNOPTIC_LONS:
                z500_m = sample_point(decoded[(fh, "z500")], lat0, lon0, dlat, dlon, j_pos, lat, lon)
                u500 = sample_point(decoded[(fh, "u500")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "u500") in decoded else None
                v500 = sample_point(decoded[(fh, "v500")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "v500") in decoded else None
                t850_k = sample_point(decoded[(fh, "t850")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "t850") in decoded else None
                u250 = sample_point(decoded[(fh, "u250")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "u250") in decoded else None
                v250 = sample_point(decoded[(fh, "v250")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "v250") in decoded else None
                prmsl_pa = sample_point(decoded[(fh, "prmsl")], lat0, lon0, dlat, dlon, j_pos, lat, lon) if (fh, "prmsl") in decoded else None
                if z500_m is None:
                    continue
                pts.append({
                    "lat": lat,
                    "lon": lon,
                    "z500_dam": finite_or_none(z500_m / 10.0, 1),
                    "u500_kt": finite_or_none(u500 * 1.94384, 1) if u500 is not None else None,
                    "v500_kt": finite_or_none(v500 * 1.94384, 1) if v500 is not None else None,
                    "t850_c": finite_or_none(t850_k - 273.15, 1) if t850_k is not None else None,
                    "jet250_kt": finite_or_none(math.hypot(u250, v250) * 1.94384, 1) if (u250 is not None and v250 is not None) else None,
                    "prmsl_hpa": finite_or_none(prmsl_pa / 100.0, 1) if prmsl_pa is not None else None,
                })
        if pts:
            synoptic_days[day_iso] = pts

    # 2. Exact Northern Hemisphere 10 hPa / 100 hPa SPV & Planetary Wave Reflection (v'T') diagnostics
    spv_series: List[Dict[str, Any]] = []
    for fh in sorted(spv_fhs):
        u10_g = decoded.get((fh, "u10mb"))
        t10_g = decoded.get((fh, "t10mb"))
        t100_g = decoded.get((fh, "t100mb"))
        v100_g = decoded.get((fh, "v100mb"))
        if u10_g is None or t10_g is None:
            continue
        nj, ni = u10_g.shape
        r60 = _row_idx_for_lat(lat0, dlat, j_pos, nj, 60.0)
        u10_60n_ms = float(np.nanmean(u10_g[r60, :]))

        # Area-weighted (cos lat) 60-90N polar cap 10 hPa temperature (°C)
        r_lo = _row_idx_for_lat(lat0, dlat, j_pos, nj, 60.0)
        r_hi = _row_idx_for_lat(lat0, dlat, j_pos, nj, 89.5)
        r_start, r_end = min(r_lo, r_hi), max(r_lo, r_hi)
        lat_rows = np.arange(r_start, r_end + 1)
        row_lats = np.array([(lat0 + r * dlat) if j_pos else (lat0 - r * dlat) for r in lat_rows], dtype=np.float64)
        cos_w = np.maximum(0.01, np.cos(np.radians(row_lats)))
        t10_zonal = np.nanmean(t10_g[lat_rows, :], axis=1) - 273.15
        t10_polar_c = _weighted_nanmean(t10_zonal, cos_w)
        if t10_polar_c is None:
            continue

        # 100 hPa 45-75°N Eddy Meridional Heat Flux [v'T'] (K·m/s) + regional NA (220-310E) vs Siberia (60-150E)
        # Positive [v'T'] = upward wave-1/2 Eliassen-Palm flux (destabilizes SPV / SSW risk);
        # Negative NA [v'T'] coupled with positive Siberia [v'T'] = Planetary Wave Reflection (Messori/Cohen/Perlwitz)!
        vt100_hem = None
        vt100_na = None
        vt100_sib = None
        if t100_g is not None and v100_g is not None:
            r45 = _row_idx_for_lat(lat0, dlat, j_pos, nj, 45.0)
            r75 = _row_idx_for_lat(lat0, dlat, j_pos, nj, 75.0)
            rs, re_ = min(r45, r75), max(r45, r75)
            band = np.arange(rs, re_ + 1)
            blats = np.array([(lat0 + r * dlat) if j_pos else (lat0 - r * dlat) for r in band], dtype=np.float64)
            bw = np.maximum(0.01, np.cos(np.radians(blats)))
            t_band = t100_g[band, :].astype(np.float64)
            v_band = v100_g[band, :].astype(np.float64)
            t_prime = t_band - np.nanmean(t_band, axis=1, keepdims=True)
            v_prime = v_band - np.nanmean(v_band, axis=1, keepdims=True)
            vt = v_prime * t_prime
            vt100_hem = _weighted_nanmean(np.nanmean(vt, axis=1), bw)
            # Column longitudes in 0..360E
            lons_col = (lon0 + np.arange(ni) * dlon) % 360.0
            na_mask = (lons_col >= 220.0) & (lons_col <= 310.0)   # 140°W..50°W (Canada/US)
            sib_mask = (lons_col >= 60.0) & (lons_col <= 150.0)   # 60°E..150°E (Siberia/Eurasia)
            if np.any(na_mask):
                vt100_na = _weighted_nanmean(np.nanmean(vt[:, na_mask], axis=1), bw)
            if np.any(sib_mask):
                vt100_sib = _weighted_nanmean(np.nanmean(vt[:, sib_mask], axis=1), bw)

        spv_series.append({
            "fh": fh,
            "date": (cyc_dt + dt.timedelta(hours=fh)).strftime("%Y-%m-%d"),
            "u10_60n_ms": finite_or_none(u10_60n_ms, 1),
            "t10_polar_c": finite_or_none(t10_polar_c, 1),
            "vt100_hem_kms": finite_or_none(vt100_hem, 1) if vt100_hem is not None else None,
            "vt100_na_kms": finite_or_none(vt100_na, 1) if vt100_na is not None else None,
            "vt100_sib_kms": finite_or_none(vt100_sib, 1) if vt100_sib is not None else None,
        })

    return {
        "cycle_utc": cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cyc_dt.strftime("%b %-d %HZ NOAA GFS 0.25° (AWS S3)"),
        "lats": SYNOPTIC_LATS,
        "lons": SYNOPTIC_LONS,
        "records_decoded": len(decoded),
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "synoptic_days": synoptic_days,
        "spv_series": spv_series,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct AWS S3 NOAA GFS 0.25° Severe & Synoptic/SPV Worker")
    ap.add_argument("--mode", choices=["severe", "synoptic"], default="severe")
    ap.add_argument("--cache-dir", required=False, default="")
    args = ap.parse_args()
    sess = make_session()
    out = run_severe_mode(sess) if args.mode == "severe" else run_synoptic_mode(sess)
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
