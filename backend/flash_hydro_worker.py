#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 NOAA NSSL FLASH 1 km Hydrology Extractor.
100% FOSS / Open-Data (`s3://noaa-mrms-pds`).

Decodes live 2–10 minute operational 1 km NSSL FLASH grids over Arkansas + 50-mile buffer:
  - `FLASH_QPE_FFGMAX_00.00` — Peak Ratio of MRMS QPE to NWS Flash Flood Guidance (%)
  - `FLASH_CREST_MAXUNITSTREAMFLOW_00.00` — CREST 1 km Unit Streamflow (m^3/s/km^2)
  - `FLASH_CREST_MAXSOILSAT_00.00` — CREST 1 km Topsoil Saturation (0..100%, feeds both flash-flood runoff & flash-drought warning!)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import io
import json
import math
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eccodes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import (
    AR_HUBS,
    DOM_EAST,
    DOM_NORTH,
    DOM_SOUTH,
    DOM_WEST,
    SHM_TMP_DIR,
    make_session,
    nearest_hub_name,
    safe_parse_xml,
)

S3_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
MAX_GZ_BYTES = 25 * 1024 * 1024
MAX_GRIB_BYTES = 128 * 1024 * 1024
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

FLASH_PRODUCTS = {
    "ffg": "FLASH_QPE_FFGMAX_00.00",
    "crest_q": "FLASH_CREST_MAXUNITSTREAMFLOW_00.00",
    "soil_sat": "FLASH_CREST_MAXSOILSAT_00.00",
}


def _read_bounded(resp, max_bytes: int, label: str = "FLASH response") -> bytes:
    chunks = []
    total = 0
    for chunk in resp.iter_content(chunk_size=65536):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"{label} exceeds safety limit ({max_bytes} bytes)")
        chunks.append(chunk)
    return b"".join(chunks)


def find_latest_flash_key(sess, product: str) -> Optional[str]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    for d_off in (0, 1):
        ymd = (now_utc - dt.timedelta(days=d_off)).strftime("%Y%m%d")
        prefix = f"CONUS/{product}/{ymd}/"
        if d_off == 0:
            start_hr = max(0, now_utc.hour - 3)
            start_after = f"{prefix}MRMS_{product}_{ymd}-{start_hr:02d}0000.grib2.gz"
        else:
            start_after = f"{prefix}MRMS_{product}_{ymd}-200000.grib2.gz"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&start-after={start_after}&max-keys=400"
        try:
            with sess.get(url, timeout=10, stream=True) as r:
                r.raise_for_status()
                raw_xml = _read_bounded(r, 4 * 1024 * 1024, "FLASH S3 XML")
            root = safe_parse_xml(raw_xml)
            keys = sorted(
                el.text for el in root.findall(".//s3:Contents/s3:Key", NS)
                if el.text and el.text.endswith(".grib2.gz")
            )
            if keys:
                return keys[-1]
        except Exception:
            continue
    return None


def decode_flash_gz_subgrid_worker(
    item: Tuple[str, bytes],
) -> Tuple[str, Optional[Tuple[np.ndarray, float, float, float, float]]]:
    name, gz_bytes = item
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes)) as gz:
            grib_bytes = gz.read(MAX_GRIB_BYTES + 1)
        if len(grib_bytes) > MAX_GRIB_BYTES:
            return name, None
        gid = None
        try:
            if hasattr(eccodes, "codes_new_from_message"):
                gid = eccodes.codes_new_from_message(grib_bytes)
            else:
                with tempfile.NamedTemporaryFile(suffix=".grib2", dir=SHM_TMP_DIR) as tf:
                    tf.write(grib_bytes)
                    tf.flush()
                    with open(tf.name, "rb") as gf:
                        gid = eccodes.codes_grib_new_from_file(gf)
            if gid is None:
                return name, None
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            lat_first = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lon_first = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            if lon_first > 180.0:
                lon_first -= 360.0
            di = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
            dj = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
            vals = np.asarray(eccodes.codes_get_array(gid, "values"), dtype=np.float32).reshape((nj, ni))
            missing = float(eccodes.codes_get(gid, "missingValue"))
        finally:
            if gid is not None:
                try:
                    eccodes.codes_release(gid)
                except Exception:
                    pass

        r0 = max(0, int(math.floor((lat_first - DOM_NORTH) / dj)))
        r1 = min(nj, int(math.ceil((lat_first - DOM_SOUTH) / dj)) + 1)
        c0 = max(0, int(math.floor((DOM_WEST - lon_first) / di)))
        c1 = min(ni, int(math.ceil((DOM_EAST - lon_first) / di)) + 1)
        sub = vals[r0:r1, c0:c1].copy()
        sub = np.where((sub == missing) | (sub < -90.0) | ~np.isfinite(sub), np.nan, sub)
        return name, (sub, lat_first - r0 * dj, lon_first + c0 * di, dj, di)
    except Exception:
        return name, None


def sample_window_max(
    sub: np.ndarray,
    lat0: float,
    lon0: float,
    dj: float,
    di: float,
    lat: float,
    lon: float,
    radius_deg: float = 0.06,
    vmax: float = 500.0,
) -> Optional[float]:
    r_c = int(round((lat0 - lat) / dj))
    c_c = int(round((lon - lon0) / di))
    dr = max(1, int(round(radius_deg / dj)))
    dc = max(1, int(round(radius_deg / di)))
    r0 = max(0, min(sub.shape[0], r_c - dr))
    r1 = max(0, min(sub.shape[0], r_c + dr + 1))
    c0 = max(0, min(sub.shape[1], c_c - dc))
    c1 = max(0, min(sub.shape[1], c_c + dc + 1))
    if r0 >= r1 or c0 >= c1:
        return None
    patch = sub[r0:r1, c0:c1]
    valid = patch[np.isfinite(patch) & (patch >= 0.0) & (patch <= vmax)]
    if valid.size == 0:
        return None
    return float(np.max(valid))


def sample_window_mean(
    sub: np.ndarray,
    lat0: float,
    lon0: float,
    dj: float,
    di: float,
    lat: float,
    lon: float,
    radius_deg: float = 0.08,
    vmax: float = 100.0,
) -> Optional[float]:
    r_c = int(round((lat0 - lat) / dj))
    c_c = int(round((lon - lon0) / di))
    dr = max(1, int(round(radius_deg / dj)))
    dc = max(1, int(round(radius_deg / di)))
    r0 = max(0, min(sub.shape[0], r_c - dr))
    r1 = max(0, min(sub.shape[0], r_c + dr + 1))
    c0 = max(0, min(sub.shape[1], c_c - dc))
    c1 = max(0, min(sub.shape[1], c_c + dc + 1))
    if r0 >= r1 or c0 >= c1:
        return None
    patch = sub[r0:r1, c0:c1]
    valid = patch[np.isfinite(patch) & (patch >= 1.0) & (patch <= vmax)]
    if valid.size == 0:
        return None
    return float(np.mean(valid))


def parse_scan_utc(key: str) -> str:
    # e.g. MRMS_FLASH_QPE_FFGMAX_00.00_20261230-054000.grib2.gz
    stem = key.split("/")[-1]
    parts = stem.replace(".grib2.gz", "").split("_")
    ts = parts[-1]
    try:
        parsed = dt.datetime.strptime(ts, "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc)
        return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_worker() -> Dict[str, Any]:
    t0 = time.time()
    sess = make_session()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        key_futs = {name: ex.submit(find_latest_flash_key, sess, prod) for name, prod in FLASH_PRODUCTS.items()}
        keys = {name: fut.result() for name, fut in key_futs.items()}

    found_keys = {k: v for k, v in keys.items() if v}
    if not found_keys:
        raise RuntimeError("No live NSSL FLASH GRIB2 files found on AWS s3://noaa-mrms-pds")

    def _download(item: Tuple[str, str]) -> Tuple[str, Optional[bytes]]:
        name, key = item
        try:
            with sess.get(f"{S3_BASE}/{key}", timeout=20, stream=True) as r:
                r.raise_for_status()
                return name, _read_bounded(r, MAX_GZ_BYTES, f"FLASH {name} gz")
        except Exception:
            return name, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        raw_blobs = dict(ex.map(_download, found_keys.items()))
    decode_items = [(k, b) for k, b in raw_blobs.items() if b]
    if not decode_items:
        raise RuntimeError("Failed downloading NSSL FLASH GRIB2 payloads")

    try:
        ctx = mp.get_context("forkserver")
        with ctx.Pool(processes=min(3, len(decode_items))) as pool:
            decoded = dict(pool.map(decode_flash_gz_subgrid_worker, decode_items))
    except Exception:
        decoded = dict(decode_flash_gz_subgrid_worker(it) for it in decode_items)
    if not any(v is not None for v in decoded.values()):
        raise RuntimeError("Failed decoding any NSSL FLASH GRIB2 subgrid")

    decoded_keys = [found_keys[k] for k in ("ffg", "crest_q", "soil_sat") if decoded.get(k) is not None and k in found_keys]
    scan_utc = parse_scan_utc(decoded_keys[0]) if decoded_keys else parse_scan_utc(next(iter(found_keys.values())))

    # Restrict statewide Arkansas summary & hotspots strictly to Arkansas state box (33.0-36.5N, -94.62..-89.64W)
    # so border-state floods (e.g. Tulsa, OK) never inflate Arkansas's statewide tier or get mislabeled near AR hubs!
    def _ar_mask(sub: np.ndarray, lat0: float, lon0: float, dj: float, di: float) -> np.ndarray:
        lats = lat0 - np.arange(sub.shape[0], dtype=np.float64) * dj
        lons = lon0 + np.arange(sub.shape[1], dtype=np.float64) * di
        return (lats[:, None] >= 33.0) & (lats[:, None] <= 36.5) & (lons[None, :] >= -94.62) & (lons[None, :] <= -89.64)

    def _coarse_top_cells(
        sub: np.ndarray,
        lat0: float,
        lon0: float,
        dj: float,
        di: float,
        mask: np.ndarray,
    ) -> List[Tuple[float, float, float]]:
        """Deduplicate dense 1 km cores into 0.05° coarse cells before sorting so one county never starves other counties."""
        ys, xs = np.where(mask)
        if ys.size == 0:
            return []
        vals_hot = sub[ys, xs]
        lats_hot = lat0 - ys.astype(np.float64) * dj
        lons_hot = lon0 + xs.astype(np.float64) * di
        best_by_cell: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        for v, la, lo in zip(vals_hot.tolist(), lats_hot.tolist(), lons_hot.tolist()):
            ck = (int(math.floor(la * 20.0)), int(math.floor(lo * 20.0)))
            prev = best_by_cell.get(ck)
            if prev is None or v > prev[0]:
                best_by_cell[ck] = (v, la, lo)
        return sorted(best_by_cell.values(), key=lambda t: t[0], reverse=True)

    # Analyze FFG Max Ratio (%) — allow catastrophic >500% flash floods up to 1500%
    max_ffg_pct = 0.0
    hotspots: List[Dict[str, Any]] = []
    ffg_dec = decoded.get("ffg")
    if ffg_dec is not None:
        sub, lat0, lon0, dj, di = ffg_dec
        in_ar = _ar_mask(sub, lat0, lon0, dj, di)
        valid = sub[in_ar & np.isfinite(sub) & (sub >= 0.0) & (sub <= 1500.0)]
        if valid.size > 0:
            max_ffg_pct = float(np.max(valid))
        # Identify distinct >= 65% FFG ratio Arkansas flood hotspots spaced >= 0.25 deg apart
        hot_mask = in_ar & np.isfinite(sub) & (sub >= 65.0) & (sub <= 1500.0)
        for v, hlat, hlon in _coarse_top_cells(sub, lat0, lon0, dj, di, hot_mask):
            if any(abs(hlat - h["lat"]) < 0.25 and abs(hlon - h["lon"]) < 0.25 for h in hotspots):
                continue
            hotspots.append({
                "lat": round(hlat, 3),
                "lon": round(hlon, 3),
                "ffg_ratio_pct": round(v, 1),
                "crest_unit_q": 0.0,
                "nearest_hub": nearest_hub_name(hlat, hlon),
            })
            if len(hotspots) >= 6:
                break

    # Analyze CREST Max Unit Streamflow (m^3/s/km^2)
    max_crest_q = 0.0
    crest_dec = decoded.get("crest_q")
    if crest_dec is not None:
        sub, lat0, lon0, dj, di = crest_dec
        in_ar = _ar_mask(sub, lat0, lon0, dj, di)
        valid = sub[in_ar & np.isfinite(sub) & (sub >= 0.0) & (sub <= 200.0)]
        if valid.size > 0:
            max_crest_q = float(np.max(valid))
        # Populate crest_unit_q on existing hotspots & add any pure-CREST >= 1.5 hotspots
        for h in hotspots:
            q_val = sample_window_max(sub, lat0, lon0, dj, di, h["lat"], h["lon"], 0.05)
            if q_val is not None:
                h["crest_unit_q"] = round(q_val, 2)
        if len(hotspots) < 6:
            q_mask = in_ar & np.isfinite(sub) & (sub >= 1.5) & (sub <= 200.0)
            for q, hlat, hlon in _coarse_top_cells(sub, lat0, lon0, dj, di, q_mask):
                if any(abs(hlat - h["lat"]) < 0.25 and abs(hlon - h["lon"]) < 0.25 for h in hotspots):
                    continue
                ffg_v = 0.0
                if ffg_dec is not None:
                    fv = sample_window_max(*ffg_dec, hlat, hlon, 0.05, 1500.0)
                    if fv is not None:
                        ffg_v = fv
                hotspots.append({
                    "lat": round(hlat, 3),
                    "lon": round(hlon, 3),
                    "ffg_ratio_pct": round(ffg_v, 1),
                    "crest_unit_q": round(q, 2),
                    "nearest_hub": nearest_hub_name(hlat, hlon),
                })
                if len(hotspots) >= 6:
                    break

    # Analyze CREST Soil Saturation (%) strictly inside Arkansas — feeds both runoff readiness & 3-tier Flash Drought Early Warning
    mean_soil_sat: Optional[float] = None
    min_soil_sat: Optional[float] = None
    max_soil_sat: Optional[float] = None
    soil_dec = decoded.get("soil_sat")
    if soil_dec is not None:
        sub, lat0, lon0, dj, di = soil_dec
        in_ar = _ar_mask(sub, lat0, lon0, dj, di)
        # Exclude water/unmodeled pixels (<= 0.5% or > 100%)
        valid = sub[in_ar & np.isfinite(sub) & (sub >= 1.0) & (sub <= 100.0)]
        if valid.size > 0:
            mean_soil_sat = round(float(np.mean(valid)), 1)
            min_soil_sat = round(float(np.percentile(valid, 5)), 1)
            max_soil_sat = round(float(np.percentile(valid, 95)), 1)

    # Sample per-hub hydrology metrics (all 61 Arkansas + border hubs)
    cities: Dict[str, Any] = {}
    for hub in AR_HUBS:
        slug, _name, hlat, hlon = hub[0], hub[1], float(hub[2]), float(hub[3])
        c_ffg = sample_window_max(*ffg_dec, hlat, hlon, 0.08, 1500.0) if ffg_dec is not None else None
        c_q = sample_window_max(*crest_dec, hlat, hlon, 0.08, 200.0) if crest_dec is not None else None
        c_soil = sample_window_mean(*soil_dec, hlat, hlon, 0.10, 100.0) if soil_dec is not None else None
        cities[slug] = {
            "ffg_ratio_pct": round(c_ffg, 1) if c_ffg is not None else 0.0,
            "crest_unit_q": round(c_q, 2) if c_q is not None else 0.0,
            "soil_sat_pct": round(c_soil, 1) if c_soil is not None and c_soil >= 1.0 else None,
        }

    if max_ffg_pct >= 120.0 or max_crest_q >= 4.0:
        tier = "High Flash Flood Risk"
    elif max_ffg_pct >= 90.0 or max_crest_q >= 2.0:
        tier = "Flash Flood Threat"
    elif max_ffg_pct >= 60.0 or max_crest_q >= 1.0:
        tier = "Elevated Runoff"
    else:
        tier = "None"

    return {
        "scan_utc": scan_utc,
        "max_ffg_ratio_pct": round(max_ffg_pct, 1),
        "max_crest_unit_q_cms_km2": round(max_crest_q, 2),
        "mean_soil_sat_pct": mean_soil_sat,
        "p05_soil_sat_pct": min_soil_sat,
        "p95_soil_sat_pct": max_soil_sat,
        "flash_flood_tier": tier,
        "hotspots": hotspots,
        "cities": cities,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NOAA NSSL FLASH 1 km Hydrology S3 Worker")
    ap.add_argument("--cache-dir", "--lut-dir", dest="cache_dir", default="", help="Accepted for uniform worker CLI")
    ap.parse_args()
    out = run_worker()
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
