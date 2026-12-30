#!/usr/bin/env python3
"""
Heeler Weather Network — Direct Zero-Quota AWS S3 NSSL MRMS 1 km Severe & PrecipFlag Extractor.
100% FOSS / Open-Data (`s3://noaa-mrms-pds`).

Decodes live 2-minute NSSL MRMS 1 km operational severe/hydrometeor products over Arkansas:
  - `MESH_Max_60min_00.50` — 60-minute Maximum Expected Size of Hail (mm -> inches!)
  - `MergedAzShear_0-2kmAGL_00.50` — 0-2 km AGL low-level mesocyclone azimuthal shear (s^-1)
  - `PrecipFlag_00.00` — Live 1 km surface precipitation type (Snow / Hail / Convective / Stratiform)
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
import os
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
    RASTER_N,
    SHM_TMP_DIR,
    _ECCODES_LOCK,
    make_session,
    nearest_hub_name,
    safe_parse_xml,
    write_ar_raster_bundle,
)

S3_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
MAX_GZ_BYTES = 25 * 1024 * 1024
MAX_GRIB_BYTES = 128 * 1024 * 1024
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def _read_bounded(resp, max_bytes: int, label: str = "MRMS response") -> bytes:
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


def find_latest_mrms_key(sess, product: str) -> Optional[str]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    for d_off in (0, 1):
        ymd = (now_utc - dt.timedelta(days=d_off)).strftime("%Y%m%d")
        prefix = f"CONUS/{product}/{ymd}/"
        # Paginate using start-after near recent hour so we always land at the very tail of the day!
        if d_off == 0:
            start_hr = max(0, now_utc.hour - 2)
            start_after = f"{prefix}MRMS_{product}_{ymd}-{start_hr:02d}0000.grib2.gz"
        else:
            start_after = f"{prefix}MRMS_{product}_{ymd}-210000.grib2.gz"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&start-after={start_after}&max-keys=400"
        try:
            with sess.get(url, timeout=10, stream=True) as r:
                r.raise_for_status()
                raw_xml = _read_bounded(r, 4 * 1024 * 1024, "MRMS S3 XML")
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


def download_and_decode_mrms_subgrid(sess, key: str) -> Optional[Tuple[np.ndarray, float, float, float, float]]:
    """Downloads a gzipped MRMS CONUS GRIB2 and slices strictly to Arkansas + 50-mile bbox."""
    with sess.get(f"{S3_BASE}/{key}", timeout=20, stream=True) as r:
        r.raise_for_status()
        gz_raw = _read_bounded(r, MAX_GZ_BYTES, "MRMS gz")
    with gzip.GzipFile(fileobj=io.BytesIO(gz_raw)) as gz:
        grib_bytes = gz.read(MAX_GRIB_BYTES + 1)
    if len(grib_bytes) > MAX_GRIB_BYTES:
        raise ValueError("Decompressed MRMS GRIB2 exceeds safety limit")

    with _ECCODES_LOCK:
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
                return None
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

    # Standard MRMS CONUS regular lat/lon grid: North -> South (lat_first ~ 54.995, dj = 0.01 or 0.005)
    r0 = max(0, int(math.floor((lat_first - DOM_NORTH) / dj)))
    r1 = min(nj, int(math.ceil((lat_first - DOM_SOUTH) / dj)) + 1)
    c0 = max(0, int(math.floor((DOM_WEST - lon_first) / di)))
    c1 = min(ni, int(math.ceil((DOM_EAST - lon_first) / di)) + 1)
    sub = vals[r0:r1, c0:c1].copy()
    sub = np.where((sub == missing) | (sub < -90.0) | ~np.isfinite(sub), np.nan, sub)
    sub_lat0 = lat_first - r0 * dj
    sub_lon0 = lon_first + c0 * di
    return sub, sub_lat0, sub_lon0, dj, di


def decode_mrms_gz_subgrid_worker(item: Tuple[str, bytes]) -> Tuple[str, Optional[Tuple[np.ndarray, float, float, float, float]]]:
    """Isolated multi-process MRMS 1km gzip+GRIB2 decoder (zero _ECCODES_LOCK contention across 3 products)."""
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
        sub_lat0 = lat_first - r0 * dj
        sub_lon0 = lon_first + c0 * di
        return name, (sub, sub_lat0, sub_lon0, dj, di)
    except Exception:
        return name, None


def _downsample_mrms_128(sub: np.ndarray, mode: str = "max") -> np.ndarray:
    """Block-pools a high-res ~500x680 1km MRMS Arkansas subgrid onto exact 128x128 preserving peak hail/AzShear."""
    h, w = sub.shape
    out = np.zeros((RASTER_N, RASTER_N), dtype=np.float32)
    r_edges = np.linspace(0, h, RASTER_N + 1, dtype=np.int32)
    c_edges = np.linspace(0, w, RASTER_N + 1, dtype=np.int32)
    clean = np.where(np.isfinite(sub) & (sub > 0.0), sub, 0.0)
    for r in range(RASTER_N):
        rs, re = int(r_edges[r]), max(int(r_edges[r]) + 1, int(r_edges[r + 1]))
        row_band = clean[rs:re, :]
        if mode == "nearest":
            mid_r = min(h - 1, (rs + re) // 2)
            mid_c = np.minimum(w - 1, (c_edges[:-1] + c_edges[1:]) // 2)
            out[r, :] = clean[mid_r, mid_c]
        else:
            for c in range(RASTER_N):
                cs, ce = int(c_edges[c]), max(int(c_edges[c]) + 1, int(c_edges[c + 1]))
                out[r, c] = float(row_band[:, cs:ce].max())
    return out.reshape(-1)


def _download_mrms_gz(sess, key: str) -> bytes:
    with sess.get(f"{S3_BASE}/{key}", timeout=20, stream=True) as r:
        r.raise_for_status()
        return _read_bounded(r, MAX_GZ_BYTES, "MRMS gz")


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Direct AWS S3 NSSL MRMS 1km Severe Extractor")
    ap.add_argument("--cache-dir", default=os.path.join(os.environ.get("HEELER_DATA_DIR", "/mnt/heeler-data/heeler-weather/data"), "radar_cache"))
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)

    sess = make_session()
    products = {
        "mesh": "MESH_Max_60min_00.50",
        "azshear": "MergedAzShear_0-2kmAGL_00.50",
        "azshear_mid": "MergedAzShear_3-6kmAGL_00.50",
        "pflag": "PrecipFlag_00.00",
    }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        key_futs = {name: ex.submit(find_latest_mrms_key, sess, prod) for name, prod in products.items()}
        keys = {name: f.result() for name, f in key_futs.items()}

    gz_blobs: List[Tuple[str, bytes]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        dl_futs = {name: ex.submit(_download_mrms_gz, sess, k) for name, k in keys.items() if k}
        for name, fut in dl_futs.items():
            try:
                gz_blobs.append((name, fut.result()))
            except Exception:
                continue

    decoded: Dict[str, Tuple[np.ndarray, float, float, float, float]] = {}
    if len(gz_blobs) >= 2:
        try:
            ctx = mp.get_context("forkserver")
            ctx.set_forkserver_preload(["eccodes", "numpy"])
            with ctx.Pool(processes=min(4, len(gz_blobs))) as pool:
                for name, res in pool.map(decode_mrms_gz_subgrid_worker, gz_blobs):
                    if res is not None:
                        decoded[name] = res
        except Exception:
            for item in gz_blobs:
                name, res = decode_mrms_gz_subgrid_worker(item)
                if res is not None:
                    decoded[name] = res
    else:
        for item in gz_blobs:
            name, res = decode_mrms_gz_subgrid_worker(item)
            if res is not None:
                decoded[name] = res

    if not decoded:
        raise RuntimeError("No MRMS severe products could be decoded from AWS S3")

    # Extract scan timestamp from first available key
    scan_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for k in keys.values():
        if k and "-" in k:
            try:
                ts_part = k.split("_")[-1].replace(".grib2.gz", "")
                sdt = dt.datetime.strptime(ts_part, "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc)
                scan_iso = sdt.strftime("%Y-%m-%dT%H:%M:%SZ")
                break
            except Exception:
                pass

    # Fast coarse-cell max pooling (0.167° bins) prevents a single large 0.5–1 km storm core from exhausting
    # any pixel-iteration cap and starving secondary Arkansas supercells during multi-cell outbreaks!
    def _top_distinct_hotspots(arr: np.ndarray, lat0: float, lon0: float, dj: float, di: float, thresh: float, limit: int) -> List[Tuple[float, float, float]]:
        hy, hx = np.nonzero(arr >= thresh)
        if len(hy) == 0:
            return []
        vals_h = arr[hy, hx]
        lats_h = lat0 - hy.astype(np.float64) * dj
        lons_h = lon0 + hx.astype(np.float64) * di
        best_by_bin: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        for v, la, lo in zip(vals_h.tolist(), lats_h.tolist(), lons_h.tolist()):
            bkey = (round(la * 6.0), round(lo * 6.0))
            prev = best_by_bin.get(bkey)
            if prev is None or v > prev[0]:
                best_by_bin[bkey] = (v, la, lo)
        return sorted(best_by_bin.values(), key=lambda t: t[0], reverse=True)[:limit]

    # 1. MESH 60-min max hail (mm -> inches; >= 0.50" notable, >= 1.00" severe!)
    max_mesh_in = 0.0
    hail_hotspots: List[Dict[str, Any]] = []
    if "mesh" in decoded:
        sub, lat0, lon0, dj, di = decoded["mesh"]
        valid = np.where(np.isfinite(sub) & (sub > 0.0), sub, 0.0)
        max_mm = float(valid.max()) if valid.size else 0.0
        max_mesh_in = round(max_mm / 25.4, 2)
        if max_mesh_in >= 0.50:
            for v_mm, la, lo in _top_distinct_hotspots(valid, lat0, lon0, dj, di, 12.7, 12):
                hail_hotspots.append(
                    {
                        "lat": round(la, 3),
                        "lon": round(lo, 3),
                        "mesh_in": round(v_mm / 25.4, 2),
                        "nearest_hub": nearest_hub_name(la, lo),
                    }
                )

    # 2. 0-2 km AGL Azimuthal Shear (low-level rotation; MRMS units are s^-1 or 0.001 s^-1 -> normalize to 0.001 s^-1)
    max_azshear_e3 = 0.0
    rotation_hotspots: List[Dict[str, Any]] = []
    if "azshear" in decoded:
        sub, lat0, lon0, dj, di = decoded["azshear"]
        valid = np.where(np.isfinite(sub) & (sub > 0.0), sub, 0.0)
        raw_max = float(valid.max()) if valid.size else 0.0
        # MRMS MergedAzShear is typically stored in s^-1 (e.g. 0.006 = 6.0 x10^-3 s^-1); detect scale cleanly
        scale = 1000.0 if raw_max < 0.25 else 1.0
        az_e3 = valid * scale
        max_azshear_e3 = round(float(az_e3.max()) if az_e3.size else 0.0, 2)
        if max_azshear_e3 >= 4.0:
            for v_az, la, lo in _top_distinct_hotspots(az_e3, lat0, lon0, dj, di, 4.0, 12):
                rotation_hotspots.append(
                    {
                        "lat": round(la, 3),
                        "lon": round(lo, 3),
                        "azshear_e3": round(v_az, 2),
                        "nearest_hub": nearest_hub_name(la, lo),
                    }
                )

    # 2b. 3-6 km AGL Mid-Level Mesocyclone Azimuthal Shear (early supercell precursor!)
    max_azshear_3_6km_e3 = 0.0
    mid_rotation_hotspots: List[Dict[str, Any]] = []
    if "azshear_mid" in decoded:
        sub, lat0, lon0, dj, di = decoded["azshear_mid"]
        valid = np.where(np.isfinite(sub) & (sub > 0.0), sub, 0.0)
        raw_max = float(valid.max()) if valid.size else 0.0
        scale = 1000.0 if raw_max < 0.25 else 1.0
        az_e3 = valid * scale
        max_azshear_3_6km_e3 = round(float(az_e3.max()) if az_e3.size else 0.0, 2)
        if max_azshear_3_6km_e3 >= 5.0:
            for v_az, la, lo in _top_distinct_hotspots(az_e3, lat0, lon0, dj, di, 5.0, 8):
                mid_rotation_hotspots.append(
                    {
                        "lat": round(la, 3),
                        "lon": round(lo, 3),
                        "azshear_e3": round(v_az, 2),
                        "nearest_hub": nearest_hub_name(la, lo),
                    }
                )

    # 3. Live MRMS PrecipFlag (1=Warm Stratiform, 2=Cool Stratiform, 3=Snow, 6=Convective, 7=Hail, 10=Tropical/Warm Rain, 91=Tropical Convective)
    snow_pct = 0.0
    hail_flag_pct = 0.0
    convective_pct = 0.0
    stratiform_pct = 0.0
    if "pflag" in decoded:
        sub, _lat0, _lon0, _dj, _di = decoded["pflag"]
        total_px = max(sub.size, 1)
        pf = np.rint(np.nan_to_num(sub, nan=0.0)).astype(np.int32)
        snow_pct = round(float(np.sum(pf == 3) / total_px * 100.0), 2)
        hail_flag_pct = round(float(np.sum(pf == 7) / total_px * 100.0), 2)
        convective_pct = round(float(np.sum((pf == 6) | (pf == 91) | (pf == 96)) / total_px * 100.0), 2)
        stratiform_pct = round(float(np.sum((pf == 1) | (pf == 2) | (pf == 10)) / total_px * 100.0), 2)

    # Write native max-pooled 128x128 Arkansas MRMS Severe raster bundle (exact hail/AzShear/pflag for all 3,605 towns!)
    mrms_layers: Dict[str, np.ndarray] = {}
    if "mesh" in decoded:
        mrms_layers["mesh_in"] = (_downsample_mrms_128(decoded["mesh"][0], mode="max") / 25.4).astype(np.float32)
    else:
        mrms_layers["mesh_in"] = np.zeros(RASTER_N * RASTER_N, dtype=np.float32)
    if "azshear" in decoded:
        sub_az = decoded["azshear"][0]
        raw_az = np.where(np.isfinite(sub_az) & (sub_az > 0.0), sub_az, 0.0)
        sc = 1000.0 if (float(raw_az.max()) if raw_az.size else 0.0) < 0.25 else 1.0
        mrms_layers["azshear_e3"] = (_downsample_mrms_128(raw_az * sc, mode="max")).astype(np.float32)
    else:
        mrms_layers["azshear_e3"] = np.zeros(RASTER_N * RASTER_N, dtype=np.float32)
    if "pflag" in decoded:
        mrms_layers["pflag"] = _downsample_mrms_128(decoded["pflag"][0], mode="nearest")
    else:
        mrms_layers["pflag"] = np.zeros(RASTER_N * RASTER_N, dtype=np.float32)
    try:
        write_ar_raster_bundle(
            cache_dir / "rasters" / "mrms_ar128.bin",
            {"model": "nssl_mrms_1km", "scan_utc": scan_iso},
            mrms_layers,
            grid_n=RASTER_N,
        )
    except Exception:
        pass

    out = {
        "scan_utc": scan_iso,
        "raster_grid_n": RASTER_N,
        "max_mesh_in": max_mesh_in,
        "max_azshear_0_2km_e3": max_azshear_e3,
        "max_azshear_3_6km_e3": max_azshear_3_6km_e3,
        "hail_hotspots": hail_hotspots,
        "rotation_hotspots": rotation_hotspots,
        "mid_rotation_hotspots": mid_rotation_hotspots,
        "precip_flag_pct": {
            "snow": snow_pct,
            "hail": hail_flag_pct,
            "convective": convective_pct,
            "stratiform": stratiform_pct,
        },
        "keys": {k: v for k, v in keys.items() if v},
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
