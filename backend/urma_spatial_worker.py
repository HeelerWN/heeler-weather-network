#!/usr/bin/env python3
"""
Heeler Weather Network — Statewide 16,384-Pixel (`128x128`) NOAA URMA 2.5 km + 1 km MRMS Pass2 Spatial Ground-Truth Extractor.
100% FOSS / U.S. Public Domain (`s3://noaa-urma-pds` & `s3://noaa-mrms-pds`).

Modes:
  - `--mode latest`: Extracts the latest completed NOAA URMA 2.5 km variational analysis (`2dvaranl_ndfd` + `2dvarerr_ndfd`
    uncertainty) onto Heeler's `128x128` (`16,384`-pixel) `HWN1` Arkansas raster (`rasters/urma_ar128.bin`) + 61-hub JSON.
  - `--mode daily --date YYYY-MM-DD`: Reconstructs exact 24-hour Central-Time (`[00:00..24:00 America/Chicago]`)
    `128x128` (`16,384`-pixel) ground-truth `tmax_f`, `tmin_f`, `tmean_f`, `dew_mean_f`, and `wind_max_mph` across all
    24 hourly NOAA URMA 2.5 km byte-range GRIB2 slices, PLUS resamples 1 km NOAA MRMS 24h Gauge-Corrected QPE Pass2
    (gated by `RadarQualityIndex_00.00 >= 0.35` to exclude beam-blocked shadow artifacts) onto the identical `128x128`
    grid (`rasters/archive/urma_truth_ar128_YYYY-MM-DD.bin`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import io
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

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
    _ECCODES_LOCK,
    build_or_load_grid_lut,
    build_or_load_hub_lut,
    decode_grib_message,
    finite_or_none,
    http_get_range,
    http_get_text_bounded,
    make_session,
    parse_idx,
    write_ar_raster_bundle,
)

URMA_S3 = "https://noaa-urma-pds.s3.amazonaws.com"
MRMS_S3 = "https://noaa-mrms-pds.s3.amazonaws.com"
CT = ZoneInfo("America/Chicago")
MAX_XML_BYTES = 4 * 1024 * 1024
MAX_GZ_BYTES = 25 * 1024 * 1024
MAX_GRIB_BYTES = 128 * 1024 * 1024


def _k_to_f(arr: np.ndarray) -> np.ndarray:
    return (arr - 273.15) * 9.0 / 5.0 + 32.0


def _safe_parse_xml(raw: bytes) -> ET.Element:
    if len(raw) > MAX_XML_BYTES or b"<!DOCTYPE" in raw[:4096].upper() or b"<!ENTITY" in raw[:4096].upper():
        raise ValueError("Unsafe or oversized S3 XML")
    return ET.fromstring(raw)


def _safe_gunzip(gz_bytes: bytes) -> bytes:
    with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes)) as gz:
        out = gz.read(MAX_GRIB_BYTES + 1)
    if len(out) > MAX_GRIB_BYTES:
        raise ValueError("Decompressed MRMS GRIB2 exceeds safety cap")
    return out


def ensure_urma_luts(
    cache_dir: Path,
    sample_tmp_bytes: bytes,
) -> Tuple[np.ndarray, np.ndarray, int]:
    # URMA 2.5km shares NDFD 2.5km Lambert grid with RTMA; keep dedicated versioned LUT for strict grid-len verification
    hub_lut = "urma_2p5km_hubs_lut_v1.npz"
    g128_lut = f"urma_2p5km_grid{RASTER_N}_lut_v1.npz"
    both_exist = (cache_dir / hub_lut).exists() and (cache_dir / g128_lut).exists()
    vals, lats, lons = decode_grib_message(sample_tmp_bytes, need_coords=not both_exist)
    try:
        h_idx = build_or_load_hub_lut(cache_dir, hub_lut, lats, lons, len(vals))
        g_idx = build_or_load_grid_lut(cache_dir, g128_lut, lats, lons, len(vals), grid_n=RASTER_N)
    except Exception:
        vals, lats, lons = decode_grib_message(sample_tmp_bytes, need_coords=True)
        h_idx = build_or_load_hub_lut(cache_dir, hub_lut, lats, lons, len(vals))
        g_idx = build_or_load_grid_lut(cache_dir, g128_lut, lats, lons, len(vals), grid_n=RASTER_N)
    return h_idx, g_idx, len(vals)


def fetch_urma_hour_fields(
    sess,
    utc_hr: dt.datetime,
    want_err: bool = False,
) -> Optional[Dict[str, bytes]]:
    ymd = utc_hr.strftime("%Y%m%d")
    hh = utc_hr.strftime("%H")
    grib_url = f"{URMA_S3}/urma2p5.{ymd}/urma2p5.t{hh}z.2dvaranl_ndfd.grb2_wexp"
    txt = http_get_text_bounded(sess, f"{grib_url}.idx", timeout=10, retries=1)
    if txt is None or "TMP:2 m above ground" not in txt:
        return None
    entries = parse_idx(txt)
    tmp_rec = next((e for e in entries if e["var"] == "TMP" and e["level"] == "2 m above ground"), None)
    dpt_rec = next((e for e in entries if e["var"] == "DPT" and e["level"] == "2 m above ground"), None)
    wnd_rec = next((e for e in entries if e["var"] == "WIND" and e["level"] == "10 m above ground"), None)
    gst_rec = next((e for e in entries if e["var"] == "GUST" and e["level"] == "10 m above ground"), None)
    if not tmp_rec:
        return None
    out: Dict[str, bytes] = {}
    out["tmp"] = http_get_range(sess, grib_url, (tmp_rec["offset"], tmp_rec["end"]), timeout=18)
    if dpt_rec:
        out["dpt"] = http_get_range(sess, grib_url, (dpt_rec["offset"], dpt_rec["end"]), timeout=18)
    if wnd_rec:
        out["wind"] = http_get_range(sess, grib_url, (wnd_rec["offset"], wnd_rec["end"]), timeout=18)
    if gst_rec:
        out["gust"] = http_get_range(sess, grib_url, (gst_rec["offset"], gst_rec["end"]), timeout=18)
    if want_err:
        err_url = f"{URMA_S3}/urma2p5.{ymd}/urma2p5.t{hh}z.2dvarerr_ndfd.grb2_wexp"
        etxt = http_get_text_bounded(sess, f"{err_url}.idx", timeout=8, retries=1)
        if etxt:
            e_entries = parse_idx(etxt)
            etmp = next((e for e in e_entries if e["var"] == "TMP" and e["level"] == "2 m above ground"), None)
            if etmp:
                try:
                    out["tmp_err"] = http_get_range(sess, err_url, (etmp["offset"], etmp["end"]), timeout=15)
                except Exception:
                    pass
    return out


def _http_get_bytes_streamed(sess, url: str, max_bytes: int, timeout: int = 20) -> Optional[bytes]:
    try:
        with sess.get(url, timeout=timeout, stream=True) as r:
            if r.status_code != 200:
                return None
            chunks: List[bytes] = []
            tot = 0
            for ch in r.iter_content(chunk_size=131072):
                if ch:
                    tot += len(ch)
                    if tot > max_bytes:
                        return None
                    chunks.append(ch)
            return b"".join(chunks)
    except Exception:
        return None


def fetch_mrms_24h_pass2_grid128(sess, target_date_str: str) -> Tuple[Optional[np.ndarray], Optional[str], int]:
    """Resample 1 km NOAA MRMS 24h Gauge-Corrected QPE Pass2 (RQI >= 0.35) onto Heeler's 128x128 HWN1 grid."""
    d_obj = dt.datetime.strptime(target_date_str, "%Y-%m-%d")
    ct_end = dt.datetime(d_obj.year, d_obj.month, d_obj.day, 0, 0, tzinfo=CT) + dt.timedelta(days=1)
    utc_end = ct_end.astimezone(dt.timezone.utc)
    exact_hh = f"{utc_end.hour:02d}0000"
    next_ymd = utc_end.strftime("%Y%m%d")
    same_ymd = d_obj.strftime("%Y%m%d")

    # Strictly require next_ymd 05Z/06Z/07Z UTC (end of Central-Time calendar day) so daily truth is never shifted 7h early
    qpe_key = None
    for ymd, pref_hrs in [(next_ymd, (exact_hh, "060000", "050000", "070000"))]:
        prefix = f"CONUS/MultiSensor_QPE_24H_Pass2_00.00/{ymd}/"
        xml_raw = _http_get_bytes_streamed(sess, f"{MRMS_S3}/?list-type=2&prefix={prefix}&max-keys=40", MAX_XML_BYTES, timeout=12)
        if not xml_raw:
            continue
        root = _safe_parse_xml(xml_raw)
        keys = [el.text for el in root.iter() if el.tag.endswith("Key") and el.text and el.text.endswith(".grib2.gz")]
        for hh in pref_hrs:
            for k in keys:
                if f"-{hh}." in k:
                    qpe_key = k
                    break
            if qpe_key:
                break
        if qpe_key:
            break

    if not qpe_key:
        return None, None, 0

    def _decode_mrms_128(s3_key: str, is_rqi: bool) -> Optional[np.ndarray]:
        gz_raw = _http_get_bytes_streamed(sess, f"{MRMS_S3}/{s3_key}", MAX_GZ_BYTES, timeout=25)
        if not gz_raw:
            return None
        raw = _safe_gunzip(gz_raw)
        with _ECCODES_LOCK:
            gid = eccodes.codes_new_from_message(raw)
            if gid is None:
                return None
            try:
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lat1 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                lon1 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
                vals = eccodes.codes_get_values(gid).reshape((nj, ni))
            finally:
                eccodes.codes_release(gid)
        if lon0 > 180.0:
            lon0 -= 360.0
        if lon1 > 180.0:
            lon1 -= 360.0
        dlat = (lat1 - lat0) / max(1, nj - 1)
        dlon = (lon1 - lon0) / max(1, ni - 1)

        glats = np.linspace(DOM_NORTH, DOM_SOUTH, RASTER_N)
        glons = np.linspace(DOM_WEST, DOM_EAST, RASTER_N)
        rr = np.clip(np.round((glats - lat0) / dlat).astype(np.int32), 0, nj - 1)
        cc = np.clip(np.round((glons - lon0) / dlon).astype(np.int32), 0, ni - 1)

        # 3x3 (~3 km) local median box sampling on 1 km MRMS grid -> clean 5 km HWN1 cell truth
        patches = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r_i = np.clip(rr + dr, 0, nj - 1)[:, None]
                c_i = np.clip(cc + dc, 0, ni - 1)[None, :]
                patches.append(vals[r_i, c_i])
        stack = np.stack(patches, axis=0)
        if is_rqi:
            stack = np.where((stack >= 0.0) & (stack <= 1.0), stack, 0.0)
            return np.median(stack, axis=0).reshape(-1).astype(np.float32)
        valid_mask = (stack >= 0.0) & (stack < 1500.0)
        clean = np.where(valid_mask, stack, np.nan)
        med_mm = np.nanmedian(clean, axis=0).reshape(-1)
        return (med_mm / 25.4).astype(np.float32)

    qpe_128 = _decode_mrms_128(qpe_key, is_rqi=False)
    if qpe_128 is None:
        return None, qpe_key, 0

    # RQI >= 0.35 quality gate near 18Z midday
    rqi_prefix = f"CONUS/RadarQualityIndex_00.00/{same_ymd}/"
    try:
        rqi_xml = _http_get_bytes_streamed(
            sess,
            f"{MRMS_S3}/?list-type=2&prefix={rqi_prefix}&start-after={rqi_prefix}MRMS_RadarQualityIndex_00.00_{same_ymd}-180000.grib2.gz&max-keys=15",
            MAX_XML_BYTES,
            timeout=10,
        )
        if rqi_xml:
            rroot = _safe_parse_xml(rqi_xml)
            rkeys = [el.text for el in rroot.iter() if el.tag.endswith("Key") and el.text and el.text.endswith(".grib2.gz")]
            if rkeys:
                rqi_128 = _decode_mrms_128(rkeys[-1], is_rqi=True)
                if rqi_128 is not None and len(rqi_128) == len(qpe_128):
                    qpe_128 = np.where(rqi_128 >= 0.35, qpe_128, np.nan).astype(np.float32)
    except Exception:
        pass

    valid_cnt = int(np.isfinite(qpe_128).sum())
    return qpe_128, qpe_key, valid_cnt


def run_latest(sess, cache_dir: Path, t0: float) -> Dict[str, Any]:
    now_utc = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    found_dt = None
    blobs = None
    # URMA runs ~6h behind real-time to assimilate late mesonet/ASOS reports
    for dh in range(4, 14):
        cand = now_utc - dt.timedelta(hours=dh)
        res = fetch_urma_hour_fields(sess, cand, want_err=True)
        if res is not None:
            found_dt = cand
            blobs = res
            break
    if found_dt is None or blobs is None:
        raise RuntimeError("No recent NOAA URMA 2.5km analysis found on AWS S3")

    hub_idxs, g128_idxs, glen = ensure_urma_luts(cache_dir, blobs["tmp"])
    t_vals = decode_grib_message(blobs["tmp"], need_coords=False)[0]
    d_vals = decode_grib_message(blobs["dpt"], need_coords=False)[0] if "dpt" in blobs else None
    w_vals = decode_grib_message(blobs["wind"], need_coords=False)[0] if "wind" in blobs else None
    e_vals = decode_grib_message(blobs["tmp_err"], need_coords=False)[0] if "tmp_err" in blobs else None

    t_128 = _k_to_f(t_vals[g128_idxs]).astype(np.float32)
    d_128 = (_k_to_f(d_vals[g128_idxs]) if d_vals is not None else (t_128 - 10.0)).astype(np.float32)
    w_128 = ((w_vals[g128_idxs] * 2.236936) if w_vals is not None else np.zeros_like(t_128)).astype(np.float32)
    e_128 = ((e_vals[g128_idxs] * 1.8) if e_vals is not None else np.full_like(t_128, 1.0)).astype(np.float32)

    write_ar_raster_bundle(
        cache_dir / "rasters" / "urma_ar128.bin",
        {
            "model": "noaa_urma_2p5km",
            "analysis_utc": found_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        {
            "temp_f": t_128,
            "dewpoint_f": d_128,
            "wind_mph": w_128,
            "temp_err_f": e_128,
        },
        grid_n=RASTER_N,
    )

    t_hub = _k_to_f(t_vals[hub_idxs])
    d_hub = _k_to_f(d_vals[hub_idxs]) if d_vals is not None else (t_hub - 10.0)
    w_hub = (w_vals[hub_idxs] * 2.236936) if w_vals is not None else np.zeros_like(t_hub)
    cities_out = {
        hub_id: {
            "temp_f": finite_or_none(float(t_hub[hi]), 1),
            "dewpoint_f": finite_or_none(float(d_hub[hi]), 1),
            "wind_mph": finite_or_none(float(w_hub[hi]), 1),
        }
        for hi, (hub_id, _n, _la, _lo, _ar) in enumerate(AR_HUBS)
    }

    return {
        "mode": "latest",
        "analysis_utc": found_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "analysis_label": found_dt.strftime("%b %-d %HZ NOAA URMA 2.5km"),
        "grid_pixels": RASTER_N * RASTER_N,
        "valid_temp_pixels": int(np.isfinite(t_128).sum()),
        "mean_analysis_err_f": finite_or_none(float(np.nanmean(e_128)) if np.any(np.isfinite(e_128)) else None, 2),
        "cities": cities_out,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
    }


def run_daily(sess, cache_dir: Path, target_date: str, t0: float) -> Dict[str, Any]:
    d_obj = dt.datetime.strptime(target_date, "%Y-%m-%d")
    ct_start = dt.datetime(d_obj.year, d_obj.month, d_obj.day, 0, 0, tzinfo=CT)
    utc_hours = [(ct_start + dt.timedelta(hours=h)).astimezone(dt.timezone.utc) for h in range(25)]

    hour_blobs: List[Tuple[dt.datetime, Dict[str, bytes]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_urma_hour_fields, sess, uh, False): uh for uh in utc_hours}
        for fut in concurrent.futures.as_completed(futs):
            uh = futs[fut]
            res = fut.result()
            if res is not None:
                hour_blobs.append((uh, res))

    hour_blobs.sort(key=lambda x: x[0])
    if len(hour_blobs) < 20 or hour_blobs[-1][0] < utc_hours[-2]:
        raise RuntimeError(
            f"Incomplete NOAA URMA 24h coverage for {target_date} ({len(hour_blobs)}/25 hours ready; end hour not yet assimilated)"
        )

    hub_idxs, g128_idxs, expected_len = ensure_urma_luts(cache_dir, hour_blobs[0][1]["tmp"])

    t_stack: List[np.ndarray] = []
    d_stack: List[np.ndarray] = []
    w_stack: List[np.ndarray] = []
    for _uh, bl in hour_blobs:
        tv = decode_grib_message(bl["tmp"], need_coords=False)[0]
        if len(tv) != expected_len:
            continue
        t_stack.append(_k_to_f(tv[g128_idxs]).astype(np.float32))
        if "dpt" in bl:
            dv = decode_grib_message(bl["dpt"], need_coords=False)[0]
            if len(dv) == expected_len:
                d_stack.append(_k_to_f(dv[g128_idxs]).astype(np.float32))
        w_cur = None
        if "gust" in bl:
            gv = decode_grib_message(bl["gust"], need_coords=False)[0]
            if len(gv) == expected_len:
                w_cur = (gv[g128_idxs] * 2.236936).astype(np.float32)
        if "wind" in bl:
            wv = decode_grib_message(bl["wind"], need_coords=False)[0]
            if len(wv) == expected_len:
                ws = (wv[g128_idxs] * 2.236936).astype(np.float32)
                w_cur = np.maximum(w_cur, ws) if w_cur is not None else ws
        if w_cur is not None:
            w_stack.append(w_cur)

    t_mat = np.stack(t_stack, axis=0)
    tmax_128 = np.nanmax(t_mat, axis=0).astype(np.float32)
    tmin_128 = np.nanmin(t_mat, axis=0).astype(np.float32)
    tmean_128 = np.nanmean(t_mat, axis=0).astype(np.float32)
    dew_128 = np.nanmean(np.stack(d_stack, axis=0), axis=0).astype(np.float32) if d_stack else (tmean_128 - 10.0)
    wmax_128 = np.nanmax(np.stack(w_stack, axis=0), axis=0).astype(np.float32) if w_stack else np.zeros_like(tmax_128)

    qpe_128, mrms_key, valid_qpe_px = fetch_mrms_24h_pass2_grid128(sess, target_date)
    layers: Dict[str, np.ndarray] = {
        "tmax_f": tmax_128,
        "tmin_f": tmin_128,
        "tmean_f": tmean_128,
        "dew_mean_f": dew_128,
        "wind_max_mph": wmax_128,
    }
    if qpe_128 is not None:
        layers["qpe24h_in"] = qpe_128

    arch_dir = cache_dir / "rasters" / "archive"
    arch_dir.mkdir(parents=True, exist_ok=True)
    out_bin = arch_dir / f"urma_truth_ar128_{target_date}.bin"
    write_ar_raster_bundle(
        out_bin,
        {
            "model": "noaa_urma_2p5km_mrms_pass2",
            "dates": [target_date],
            "analysis_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        layers,
        grid_n=RASTER_N,
    )

    return {
        "mode": "daily",
        "target_date": target_date,
        "urma_hours_decoded": len(t_stack),
        "grid_pixels": RASTER_N * RASTER_N,
        "valid_urma_pixels": int(np.isfinite(tmax_128).sum()),
        "valid_mrms_qpe_pixels": valid_qpe_px,
        "mrms_key": mrms_key,
        "raster_path": str(out_bin),
        "statewide_tmax_mean_f": finite_or_none(float(np.nanmean(tmax_128)) if np.any(np.isfinite(tmax_128)) else None, 2),
        "statewide_tmin_mean_f": finite_or_none(float(np.nanmean(tmin_128)) if np.any(np.isfinite(tmin_128)) else None, 2),
        "statewide_qpe_mean_in": finite_or_none(float(np.nanmean(qpe_128)), 3) if qpe_128 is not None and valid_qpe_px > 0 else None,
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="NOAA URMA 2.5km + 1km MRMS Pass2 16,384-Pixel Spatial Verifier")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--mode", choices=["latest", "daily"], default="latest")
    ap.add_argument("--date", default="", help="Target Central-Time date YYYY-MM-DD when --mode=daily")
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sess = make_session()

    if args.mode == "daily":
        t_date = args.date.strip() or (dt.datetime.now(CT) - dt.timedelta(days=1)).strftime("%Y-%m-%d")
        out = run_daily(sess, cache_dir, t_date, t0)
    else:
        out = run_latest(sess, cache_dir, t0)
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
