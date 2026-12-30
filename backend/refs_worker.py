#!/usr/bin/env python3
"""
Heeler Weather Network — Native 3 km NOAA REFS v1.0 (14 Time-Lagged CONUS Members) Extractor.
100% FOSS / Open-Data (AWS `s3://noaa-rrfs-ops-pds` primary + NOAA/NCEP NOMADS fallback + ecCodes + NumPy + Pillow).

NOAA REFS v1.0 (Rapid Refresh Forecast System Ensemble, operational Nov 3, 2026 per NWS SCN 26-048)
is NOAA's operational 3 km successor to HREF, running 14 time-lagged CONUS storm-scale members
(1 RRFS det + 5 fresh RRFS ens + 6 6h-lagged RRFS + 2 HRRR) every 6 hours (00Z/06Z/12Z/18Z) out to 60 hours.
Note: Per SCN 26-048 (.aaf), REFS v1.0 does not output freezing rain / sleet accumulation fields.

This worker:
1. Discovers the newest completed 6-hour REFS cycle on NOMADS (with .grib2.idx byte-range indices).
2. Downloads ONLY the tiny byte ranges (~10-200 KB each) for Arkansas storm-scale variables:
   - 2-5 km Updraft Helicity Neighborhood Prob (MXUPHL >25, >75, >150 m^2/s^2) — supercell tracks
   - Flash Flood & Intense Rainfall Index (FFRI: PPFFG >1h/>3h/>6h FFG + 10-yr/100-yr ARI)
   - Localized Probability-Matched Mean QPF (LPMM 24h sum in inches)
   - 24h/48h Heavy Rain (>1", >2", >3", >5") & Heavy Snow (>1", >3", >6") Neighborhood Probs
   - 3 km Storm Cores (MAXREF >50 dBZ), Lightning, CAPE (>1000/>2000), 0-3 km Helicity (>200)
3. Projects Arkansas + 50-mile buffer onto crisp Web-Mercator transparent 3 km PNG overlays
   saved to <data_dir>/radar_cache/images/ and returns exact domain peaks & per-city metrics JSON.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eccodes
import numpy as np
import requests
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_hubs import SHM_TMP_DIR, parallel_decode_subgrid_blobs

_ECCODES_LOCK = threading.Lock()
_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update({"User-Agent": "HeelerWeatherNetwork/1.0 (https://heelerwn.com; admin@heelerwn.com)"})
_HTTP_SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=16))

S3_REFS_BASE = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"
NOMADS_REFS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/refs/prod"
REFS_BASES = [S3_REFS_BASE, NOMADS_REFS_BASE]
USER_AGENT = "HeelerWeatherNetwork/1.0 (https://heelerwn.com; admin@heelerwn.com)"

# Geographic overlay bounds covering all of Arkansas + 100–125 mile border anchor ring cleanly
SOUTH_LAT = 31.80
NORTH_LAT = 37.80
WEST_LON = -96.40
EAST_LON = -88.20

# Output PNG dimensions (Web-Mercator aligned, ~2.1 km/px for crisp 3 km rendering)
IMG_W = 360
IMG_H = 300


def http_get(
    url: str,
    byte_range: Optional[Tuple[int, Optional[int]]] = None,
    timeout: int = 18,
    max_bytes: int = 16 * 1024 * 1024,
) -> bytes:
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}" if end is not None else f"bytes={start}-"
    resp = _HTTP_SESSION.get(url, headers=headers, timeout=timeout, stream=True)
    try:
        if byte_range is not None:
            if resp.status_code != 206:
                raise RuntimeError(f"Expected HTTP 206 Partial Content for GRIB2 byte range, got {resp.status_code}")
        else:
            resp.raise_for_status()
        chunks: List[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError(f"REFS response exceeded {max_bytes} byte safety cap")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        resp.close()


def http_exists(url: str, timeout: int = 8) -> bool:
    try:
        resp = _HTTP_SESSION.head(url, timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def discover_latest_cycle() -> Tuple[str, str, str, bool, bool]:
    """Returns (date_str YYYYMMDD, cycle HH, base_ensprod_url, has_day2_f48, has_ext_f60).
    Uses AWS `s3://noaa-rrfs-ops-pds` as primary (zero NOMADS rate limits) with NOMADS fallback."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    candidate_days = [
        now_utc.strftime("%Y%m%d"),
        (now_utc - dt.timedelta(days=1)).strftime("%Y%m%d"),
    ]
    for day_str in candidate_days:
        for cyc in ("18", "12", "06", "00"):
            cyc_dt = dt.datetime.strptime(f"{day_str}{cyc}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
            if cyc_dt > now_utc:
                continue
            for root in REFS_BASES:
                base = f"{root}/refs.{day_str}/{cyc}/ensprod"
                prob_f24_idx = f"{base}/refs.t{cyc}z.prob.f24.conus.grib2.idx"
                ffri_f24_idx = f"{base}/refs.t{cyc}z.ffri.f24.conus.grib2.idx"
                lpmm_f24_idx = f"{base}/refs.t{cyc}z.lpmm.f24.conus.grib2.idx"
                if http_exists(prob_f24_idx) and http_exists(ffri_f24_idx) and http_exists(lpmm_f24_idx):
                    has_d2 = http_exists(f"{base}/refs.t{cyc}z.prob.f48.conus.grib2.idx")
                    has_60 = has_d2 and http_exists(f"{base}/refs.t{cyc}z.prob.f60.conus.grib2.idx")
                    return day_str, cyc, base, has_d2, has_60
    raise RuntimeError("No complete NOAA REFS cycle (f24 prob+ffri+lpmm) found on AWS S3 or NOMADS")


def parse_idx(idx_text: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split(":")
        if len(parts) < 6:
            continue
        try:
            offset = int(parts[1])
        except ValueError:
            continue
        entries.append(
            {
                "offset": offset,
                "var": parts[3],
                "level": parts[4],
                "time": parts[5],
                "meta": ":".join(parts[6:]),
                "raw": ln,
            }
        )
    for i, e in enumerate(entries):
        e["end"] = (entries[i + 1]["offset"] - 1) if (i + 1 < len(entries)) else None
    return entries


def decode_grib_values(raw_bytes: bytes, need_coords: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Decodes a single GRIB2 message directly from bytes via ecCodes (serialized under _ECCODES_LOCK)."""
    with _ECCODES_LOCK:
        gid = None
        try:
            if hasattr(eccodes, "codes_new_from_message"):
                gid = eccodes.codes_new_from_message(raw_bytes)
            else:
                with tempfile.NamedTemporaryFile(suffix=".grib2", dir=SHM_TMP_DIR) as tf:
                    tf.write(raw_bytes)
                    tf.flush()
                    with open(tf.name, "rb") as gf:
                        gid = eccodes.codes_grib_new_from_file(gf)
            if gid is None:
                raise RuntimeError("ecCodes returned null GRIB handle")
            vals = np.asarray(eccodes.codes_get_array(gid, "values"), dtype=np.float32)
            missing = eccodes.codes_get(gid, "missingValue")
            vals = np.where((vals == missing) | ~np.isfinite(vals) | (vals > 1e10), 0.0, vals)
            if need_coords:
                lats = np.asarray(eccodes.codes_get_array(gid, "latitudes"), dtype=np.float32)
                lons = np.asarray(eccodes.codes_get_array(gid, "longitudes"), dtype=np.float32)
                lons = np.where(lons > 180.0, lons - 360.0, lons)
                return vals, lats, lons
            return vals, None, None
        finally:
            if gid is not None:
                try:
                    eccodes.codes_release(gid)
                except Exception:
                    pass


def lat_to_merc_y(lat_deg: float) -> float:
    rad = math.radians(lat_deg)
    return math.log(math.tan(math.pi / 4.0 + rad / 2.0))


def merc_y_to_lat(y: float) -> float:
    return math.degrees(2.0 * math.atan(math.exp(y)) - math.pi / 2.0)


def load_or_build_grid_mapping(cache_npz: Path, sample_bytes: bytes) -> Dict[str, np.ndarray]:
    """
    Precomputes & caches:
      - sub_flat_idx: 1D flat indices into CONUS 3km grid for the Arkansas bounding box
      - sub_lats, sub_lons: coords of those subgrid points
      - img_sub_idx: shape (IMG_H, IMG_W) index into sub_flat_idx for instant Web-Mercator PNG rendering
    """
    if cache_npz.exists():
        try:
            with np.load(cache_npz, allow_pickle=False) as d:
                if (
                    int(d["img_w"]) == IMG_W
                    and int(d["img_h"]) == IMG_H
                    and "src_grid_size" in d
                    and abs(float(d["south"]) - SOUTH_LAT) < 1e-4
                    and abs(float(d["west"]) - WEST_LON) < 1e-4
                    and ("north" not in d or abs(float(d["north"]) - NORTH_LAT) < 1e-4)
                    and ("east" not in d or abs(float(d["east"]) - EAST_LON) < 1e-4)
                ):
                    return {
                        "sub_flat_idx": d["sub_flat_idx"].copy(),
                        "sub_lats": d["sub_lats"].copy(),
                        "sub_lons": d["sub_lons"].copy(),
                        "img_sub_idx": d["img_sub_idx"].copy(),
                        "src_grid_size": int(d["src_grid_size"]),
                    }
        except Exception:
            pass

    raw_bytes = sample_bytes() if callable(sample_bytes) else sample_bytes
    if not raw_bytes:
        raise RuntimeError("Missing REFS sample GRIB2 record to build Arkansas 3 km grid index")
    vals_sample, lats, lons = decode_grib_values(raw_bytes, need_coords=True)
    assert lats is not None and lons is not None
    src_grid_size = int(vals_sample.size)

    mask = (
        (lats >= SOUTH_LAT - 0.35)
        & (lats <= NORTH_LAT + 0.35)
        & (lons >= WEST_LON - 0.35)
        & (lons <= EAST_LON + 0.35)
    )
    sub_flat_idx = np.nonzero(mask)[0].astype(np.int32)
    sub_lats = lats[sub_flat_idx].astype(np.float32)
    sub_lons = lons[sub_flat_idx].astype(np.float32)

    # Build exact Web-Mercator pixel grid (IMG_H, IMG_W)
    y_north = lat_to_merc_y(NORTH_LAT)
    y_south = lat_to_merc_y(SOUTH_LAT)
    ys = np.linspace(y_north, y_south, IMG_H, dtype=np.float64)
    pix_lats = np.array([merc_y_to_lat(y) for y in ys], dtype=np.float32)
    pix_lons = np.linspace(WEST_LON, EAST_LON, IMG_W, dtype=np.float32)

    # Spatial bin lookup for fast nearest-neighbor projection without scipy
    cos_mid = math.cos(math.radians(34.7))
    # Compute nearest subgrid index row by row in vectorized numpy (~0.25s once, then cached forever)
    img_sub_idx = np.zeros((IMG_H, IMG_W), dtype=np.int32)
    for r in range(IMG_H):
        rlat = pix_lats[r]
        band = np.nonzero(np.abs(sub_lats - rlat) <= 0.12)[0]
        if band.size == 0:
            band = np.arange(sub_lats.size)
        blat = sub_lats[band]
        blon = sub_lons[band]
        dy2 = (blat[:, None] - rlat) ** 2
        dx2 = ((blon[:, None] - pix_lons[None, :]) * cos_mid) ** 2
        nearest_in_band = np.argmin(dy2 + dx2, axis=0)
        img_sub_idx[r, :] = band[nearest_in_band]

    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = cache_npz.parent / f".{cache_npz.stem}.{os.getpid()}.tmp.npz"
    try:
        np.savez_compressed(
            tmp_npz,
            sub_flat_idx=sub_flat_idx,
            sub_lats=sub_lats,
            sub_lons=sub_lons,
            img_sub_idx=img_sub_idx,
            src_grid_size=np.int64(src_grid_size),
            img_w=np.int32(IMG_W),
            img_h=np.int32(IMG_H),
            south=np.float32(SOUTH_LAT),
            west=np.float32(WEST_LON),
            north=np.float32(NORTH_LAT),
            east=np.float32(EAST_LON),
        )
        os.replace(tmp_npz, cache_npz)
    except Exception:
        try:
            tmp_npz.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {
        "sub_flat_idx": sub_flat_idx,
        "sub_lats": sub_lats,
        "sub_lons": sub_lons,
        "img_sub_idx": img_sub_idx,
        "src_grid_size": src_grid_size,
    }


def fetch_idx_map(url: str) -> List[Dict[str, Any]]:
    raw = http_get(url, timeout=12)
    return parse_idx(raw.decode("utf-8", errors="ignore"))


def find_entry(
    entries: List[Dict[str, Any]],
    var: str,
    level_sub: Optional[str] = None,
    time_sub: Optional[str] = None,
    meta_sub: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    for e in entries:
        if e["var"] != var:
            continue
        if level_sub and level_sub not in e["level"]:
            continue
        if time_sub and time_sub not in e["time"]:
            continue
        if meta_sub and meta_sub not in e["meta"]:
            continue
        return e
    return None


def fetch_subgrid_record(
    grib_url: str,
    entry: Dict[str, Any],
    sub_flat_idx: np.ndarray,
    expected_grid_size: Optional[int] = None,
) -> np.ndarray:
    raw = http_get(grib_url, byte_range=(entry["offset"], entry["end"]), timeout=20)
    vals, _, _ = decode_grib_values(raw, need_coords=False)
    if expected_grid_size is not None and int(vals.size) != expected_grid_size:
        raise RuntimeError(
            f"REFS upstream grid size changed ({vals.size} vs cached {expected_grid_size}); delete refs_ar_grid_v1.npz to rebuild"
        )
    return vals[sub_flat_idx]


def render_overlay_png(
    field_sub: np.ndarray,
    img_sub_idx: np.ndarray,
    ramp: List[Tuple[float, Tuple[int, int, int, int]]],
    out_path: Path,
) -> bool:
    """Renders a smooth, crisp transparent 3 km RGBA PNG overlay. Returns True if signal >= first stop."""
    grid = field_sub[img_sub_idx]  # (IMG_H, IMG_W)
    if grid.size == 0 or not np.any(np.isfinite(grid)):
        return False
    max_val = float(np.nanmax(grid))
    if not np.isfinite(max_val) or max_val < ramp[0][0]:
        return False

    rgba = np.zeros((IMG_H, IMG_W, 4), dtype=np.uint8)
    for thresh, color in ramp:
        m = grid >= thresh
        if np.any(m):
            rgba[m] = color

    # Blur in premultiplied RGBa space so transparent pixels never bleed black fringes around contour edges
    img = Image.fromarray(rgba, mode="RGBA").convert("RGBa")
    img = img.filter(ImageFilter.GaussianBlur(radius=1.1)).convert("RGBA")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp.png"
    try:
        img.save(tmp_path, format="PNG", compress_level=1)
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return True


def cleanup_old_overlays(img_dir: Path, keep_names: set[str]) -> None:
    now = time.time()
    try:
        for p in img_dir.glob("refs_*.png"):
            if p.name in keep_names:
                continue
            if now - p.stat().st_mtime > 18 * 3600:
                p.unlink(missing_ok=True)
        for p in img_dir.glob(".refs_*.tmp*"):
            if now - p.stat().st_mtime > 600:
                p.unlink(missing_ok=True)
        for p in img_dir.parent.glob(".refs_*.tmp*"):
            if now - p.stat().st_mtime > 600:
                p.unlink(missing_ok=True)
    except Exception:
        pass


def main() -> None:
    t0 = time.time()
    payload = json.load(sys.stdin)
    data_dir = Path(payload["data_dir"])
    cities: List[Dict[str, Any]] = payload.get("cities", [])

    day_str, cyc, base_url, has_d2, has_60 = discover_latest_cycle()
    cycle_id = f"{day_str}{cyc}"
    cycle_label = f"{day_str[:4]}-{day_str[4:6]}-{day_str[6:8]} {cyc}Z"

    # Fetch .idx manifests in parallel across full 3h cadence (f03..f60 when 60h horizon available)
    # so every forecast hour is bucketed strictly into its true SPC 12Z–12Z convective date!
    d1_prob_hours = ["03", "06", "09", "12", "15", "18", "21", "24"]
    d1_6h_hours = ["06", "12", "18", "24"]
    d2_prob_hours = ["27", "30", "33", "36", "39", "42", "45", "48"] if has_d2 else []
    d3_prob_hours = ["51", "54", "57", "60"] if has_60 else []
    d2_ffri_hours = ["30", "36", "42", "48"] if has_d2 else []
    all_prob_hours = d1_prob_hours + d2_prob_hours + d3_prob_hours

    cycle_dt = dt.datetime.strptime(cycle_id, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    now_utc = dt.datetime.now(dt.timezone.utc)
    min_active_utc = now_utc - dt.timedelta(minutes=30)
    # Active SPC Day 1 convective date (rolls cleanly at 06Z, while keeping active 06Z–12Z nocturnal hours in Day 1!)
    active_d1_date = (now_utc - dt.timedelta(hours=6)).strftime("%Y-%m-%d")
    active_d2_date = (dt.datetime.strptime(active_d1_date, "%Y-%m-%d") + dt.timedelta(days=1)).strftime("%Y-%m-%d")
    d1_end_utc = dt.datetime.strptime(active_d2_date + "T12:00:00Z", "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)

    def conv_date_for_fh(fh_str: str) -> str:
        valid_utc = cycle_dt + dt.timedelta(hours=int(fh_str))
        # SPC convective day D runs D 12:00Z -> (D+1) 12:00Z; subtracting 12h01m maps 15Z..12Z(+1) cleanly to D!
        return (valid_utc - dt.timedelta(hours=12, minutes=1)).strftime("%Y-%m-%d")

    hour_to_conv_date: Dict[str, str] = {h: conv_date_for_fh(h) for h in all_prob_hours}

    idx_urls: Dict[str, str] = {}
    for h in all_prob_hours:
        idx_urls[f"prob_{h}"] = f"{base_url}/refs.t{cyc}z.prob.f{h}.conus.grib2.idx"
    for h in d1_6h_hours + d2_ffri_hours:
        idx_urls[f"ffri_{h}"] = f"{base_url}/refs.t{cyc}z.ffri.f{h}.conus.grib2.idx"
    for h in d1_6h_hours:
        idx_urls[f"lpmm_{h}"] = f"{base_url}/refs.t{cyc}z.lpmm.f{h}.conus.grib2.idx"

    idx_maps: Dict[str, List[Dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_idx_map, u): k for k, u in idx_urls.items()}
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            try:
                idx_maps[k] = fut.result()
            except Exception:
                idx_maps[k] = []

    # Detect exact ensemble member count from prob_24 idx (e.g. "prob fcst 0/14")
    members = 14
    for e in idx_maps.get("prob_24", []):
        m = re.search(r"prob fcst \d+/(\d+)", e["meta"])
        if m:
            members = int(m.group(1))
            break

    # Ensure Arkansas 3 km grid index cache exists (fetch one tiny ~10 KB record lazily if cache missing/corrupt)
    cache_npz = data_dir / "radar_cache" / "refs_ar_grid_v1.npz"

    def _fetch_sample_record() -> bytes:
        for h_try in ["24", "18", "12", "06", "03"]:
            entries = idx_maps.get(f"prob_{h_try}", [])
            if entries:
                e0 = entries[0]
                g0_url = f"{base_url}/refs.t{cyc}z.prob.f{h_try}.conus.grib2"
                return http_get(g0_url, byte_range=(e0["offset"], e0["end"]), timeout=20)
        raise RuntimeError("No REFS prob .idx manifests available from NOMADS")

    grid_map = load_or_build_grid_mapping(cache_npz, _fetch_sample_record)
    sub_flat_idx = grid_map["sub_flat_idx"]
    sub_lats = grid_map["sub_lats"]
    sub_lons = grid_map["sub_lons"]
    img_sub_idx = grid_map["img_sub_idx"]
    expected_grid_size = grid_map.get("src_grid_size")
    n_sub = int(sub_flat_idx.size)

    # Queue all byte-range fetches
    # Each task: (logical_key, grib_url, idx_entry)
    tasks: List[Tuple[str, str, Dict[str, Any]]] = []

    def add_task(key: str, prod: str, hr: str, var: str, level: Optional[str] = None, time_sub: Optional[str] = None, meta_sub: Optional[str] = None) -> None:
        entries = idx_maps.get(f"{prod}_{hr}", [])
        e = find_entry(entries, var, level, time_sub, meta_sub)
        if e is not None:
            gurl = f"{base_url}/refs.t{cyc}z.{prod}.f{hr}.conus.grib2"
            tasks.append((key, gurl, e))

    # Unified 3-hourly severe sweep across all available forecast hours (bucketed by exact SPC 12Z–12Z convective date!)
    for h in all_prob_hours:
        add_task(f"uh25_h_{h}", "prob", h, "MXUPHL", "5000-2000", meta_sub="prob >25:")
        add_task(f"uh75_h_{h}", "prob", h, "MXUPHL", "5000-2000", meta_sub="prob >75:")
        add_task(f"uh150_h_{h}", "prob", h, "MXUPHL", "5000-2000", meta_sub="prob >150:")
        add_task(f"maxref50_h_{h}", "prob", h, "MAXREF", "1000 m", meta_sub="prob >50:")
        add_task(f"cape1000_h_{h}", "prob", h, "CAPE", "90-0 mb", meta_sub="prob >1000:")
        add_task(f"hlcy200_h_{h}", "prob", h, "HLCY", "3000-0 m", meta_sub="prob >200:")
        if h in d1_prob_hours:
            add_task(f"ltng_h_{h}", "prob", h, "LTNG", meta_sub="prob >0.08")
            add_task(f"cape2000_h_{h}", "prob", h, "CAPE", "90-0 mb", meta_sub="prob >2000:")

    # Day 1 24h precip & snow probabilities (single f24 file)
    add_task("apcp1_d1", "prob", "24", "APCP", "surface", "0-1 day", "prob >25.4:")
    add_task("apcp2_d1", "prob", "24", "APCP", "surface", "0-1 day", "prob >50.8:")
    add_task("apcp3_d1", "prob", "24", "APCP", "surface", "0-1 day", "prob >76.2:")
    add_task("apcp5_d1", "prob", "24", "APCP", "surface", "0-1 day", "prob >127:")
    add_task("asnow1_d1", "prob", "24", "ASNOW", "surface", "0-1 day", "prob >0.025:")
    add_task("asnow3_d1", "prob", "24", "ASNOW", "surface", "0-1 day", "prob >0.076:")
    add_task("asnow6_d1", "prob", "24", "ASNOW", "surface", "0-1 day", "prob >0.152:")

    # Day 1 FFRI (Flash Flood Guidance exceedance across 6h windows + 24h ARI) & 6h LPMM QPF
    for h in d1_6h_hours:
        add_task(f"ppffg1_d1_{h}", "ffri", h, "PPFFG", "surface", meta_sub="prob >1:")
        add_task(f"ppffg3_d1_{h}", "ffri", h, "PPFFG", "surface", meta_sub="prob >3:")
        add_task(f"ppffg6_d1_{h}", "ffri", h, "PPFFG", "surface", meta_sub="prob >6:")
        # 6-hour accumulation in LPMM: e.g. "0-6 hour", "6-12 hour", "12-18 hour", "18-24 hour"
        h_int = int(h)
        add_task(f"lpmm6_d1_{h}", "lpmm", h, "APCP", "surface", f"{h_int - 6}-{h_int} hour")
    add_task("ari10_d1", "ffri", "24", "APCP", "surface", "0-1 day", "prob >10:")
    add_task("ari100_d1", "ffri", "24", "APCP", "surface", "0-1 day", "prob >100:")

    # Day 2 (24-48h) precip/FFRI sweep if f48 available
    if has_d2:
        for h in d2_ffri_hours:
            add_task(f"ppffg6_d2_{h}", "ffri", h, "PPFFG", "surface", meta_sub="prob >6:")
        add_task("apcp1_d2", "prob", "48", "APCP", "surface", "1-2 day", "prob >25.4:")
        add_task("apcp3_d2", "prob", "48", "APCP", "surface", "1-2 day", "prob >76.2:")
        add_task("asnow1_d2", "prob", "48", "ASNOW", "surface", "1-2 day", "prob >0.025:")
        add_task("asnow3_d2", "prob", "48", "ASNOW", "surface", "1-2 day", "prob >0.076:")

    # Download all byte ranges concurrently in threads, then decode all GRIB2 messages in parallel across 8 Ryzen cores!
    raw_items: List[Tuple[str, bytes]] = []
    failed_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {
            ex.submit(http_get, gurl, (entry["offset"], entry["end"]), 20): key
            for (key, gurl, entry) in tasks
        }
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            try:
                raw_items.append((k, fut.result()))
            except Exception as exc:
                failed_count += 1
                if failed_count <= 3:
                    print(f"[refs_worker] subgrid download failed for {k}: {exc}", file=sys.stderr)

    fetched: Dict[str, np.ndarray] = parallel_decode_subgrid_blobs(
        raw_items,
        sub_flat_idx,
        int(expected_grid_size or 0),
        max_workers=12,
    )
    failed_count += max(0, len(raw_items) - len(fetched))

    if not tasks or len(fetched) < max(1, int(0.5 * len(tasks))):
        raise RuntimeError(
            f"NOMADS REFS fetch degraded: only {len(fetched)}/{len(tasks)} records decoded ({failed_count} failed); preserving stale cache"
        )

    def max_group_hours(var_prefix: str, hours: List[str]) -> np.ndarray:
        arrs = [fetched[f"{var_prefix}_h_{h}"] for h in hours if f"{var_prefix}_h_{h}" in fetched]
        if not arrs:
            return np.zeros(n_sub, dtype=np.float32)
        out = arrs[0].copy()
        for a in arrs[1:]:
            np.maximum(out, a, out=out)
        return np.clip(out, 0.0, 100.0)

    def max_group(prefix: str) -> np.ndarray:
        arrs = [v for k, v in fetched.items() if k.startswith(prefix)]
        if not arrs:
            return np.zeros(n_sub, dtype=np.float32)
        out = arrs[0].copy()
        for a in arrs[1:]:
            np.maximum(out, a, out=out)
        return np.clip(out, 0.0, 100.0)

    def get_prob(key: str) -> np.ndarray:
        a = fetched.get(key)
        return np.clip(a, 0.0, 100.0) if a is not None else np.zeros(n_sub, dtype=np.float32)

    # Group forecast hours strictly by SPC 12Z–12Z convective date (eliminates Day 1/Day 2 cycle-hour shift!)
    date_to_hours: Dict[str, List[str]] = {}
    for h in all_prob_hours:
        cd = hour_to_conv_date[h]
        date_to_hours.setdefault(cd, []).append(h)

    date_fields: Dict[str, Dict[str, np.ndarray]] = {}
    for cd, hrs in sorted(date_to_hours.items()):
        date_fields[cd] = {
            "uh25": max_group_hours("uh25", hrs),
            "uh75": max_group_hours("uh75", hrs),
            "uh150": max_group_hours("uh150", hrs),
            "maxref50": max_group_hours("maxref50", hrs),
            "ltng": max_group_hours("ltng", hrs),
            "cape1000": max_group_hours("cape1000", hrs),
            "cape2000": max_group_hours("cape2000", hrs),
            "hlcy200": max_group_hours("hlcy200", hrs),
        }

    # Align Day 1 / Day 2 composites strictly to active non-expired forecast hours (`valid_utc >= min_active_utc`),
    # including active 06Z–12Z pre-dawn nocturnal hours in Day 1 across the 06Z rollover!
    d1_active_live = [
        h for h in all_prob_hours
        if min_active_utc <= (cycle_dt + dt.timedelta(hours=int(h))) <= d1_end_utc
    ]
    d1_hrs_aligned = d1_active_live or (date_to_hours.get(active_d1_date) or d1_prob_hours)[-1:]
    d2_hrs_aligned = [
        h for h in (date_to_hours.get(active_d2_date) or ([] if not has_d2 else d2_prob_hours))
        if (cycle_dt + dt.timedelta(hours=int(h))) > d1_end_utc
    ]
    has_d2_aligned = bool(d2_hrs_aligned)

    uh25_d1 = max_group_hours("uh25", d1_hrs_aligned)
    uh75_d1 = max_group_hours("uh75", d1_hrs_aligned)
    uh150_d1 = max_group_hours("uh150", d1_hrs_aligned)
    maxref50_d1 = max_group_hours("maxref50", d1_hrs_aligned)
    ltng_d1 = max_group_hours("ltng", d1_hrs_aligned)
    cape1000_d1 = max_group_hours("cape1000", d1_hrs_aligned)
    cape2000_d1 = max_group_hours("cape2000", d1_hrs_aligned)
    hlcy200_d1 = max_group_hours("hlcy200", d1_hrs_aligned)

    apcp1_d1 = get_prob("apcp1_d1")
    apcp2_d1 = get_prob("apcp2_d1")
    apcp3_d1 = get_prob("apcp3_d1")
    apcp5_d1 = get_prob("apcp5_d1")
    asnow1_d1 = get_prob("asnow1_d1")
    asnow3_d1 = get_prob("asnow3_d1")
    asnow6_d1 = get_prob("asnow6_d1")

    ffri_d1 = np.maximum.reduce([max_group("ppffg1_d1_"), max_group("ppffg3_d1_"), max_group("ppffg6_d1_")])
    ari10_d1 = get_prob("ari10_d1")
    ari100_d1 = get_prob("ari100_d1")

    # 24h Localized Probability-Matched Mean QPF (mm -> inches)
    lpmm_mm = np.zeros(n_sub, dtype=np.float32)
    for h in d1_6h_hours:
        a = fetched.get(f"lpmm6_d1_{h}")
        if a is not None:
            lpmm_mm += np.clip(a, 0.0, 500.0)
    lpmm_qpf_d1 = lpmm_mm / 25.4

    uh25_d2 = max_group_hours("uh25", d2_hrs_aligned) if has_d2_aligned else np.zeros(n_sub, dtype=np.float32)
    uh75_d2 = max_group_hours("uh75", d2_hrs_aligned) if has_d2_aligned else np.zeros(n_sub, dtype=np.float32)
    uh150_d2 = max_group_hours("uh150", d2_hrs_aligned) if has_d2_aligned else np.zeros(n_sub, dtype=np.float32)
    maxref50_d2 = max_group_hours("maxref50", d2_hrs_aligned) if has_d2_aligned else np.zeros(n_sub, dtype=np.float32)
    cape1000_d2 = max_group_hours("cape1000", d2_hrs_aligned) if has_d2_aligned else np.zeros(n_sub, dtype=np.float32)
    hlcy200_d2 = max_group_hours("hlcy200", d2_hrs_aligned) if has_d2_aligned else np.zeros(n_sub, dtype=np.float32)
    ffri_d2 = max_group("ppffg6_d2_") if has_d2 else np.zeros(n_sub, dtype=np.float32)
    apcp1_d2 = get_prob("apcp1_d2") if has_d2 else np.zeros(n_sub, dtype=np.float32)
    apcp3_d2 = get_prob("apcp3_d2") if has_d2 else np.zeros(n_sub, dtype=np.float32)
    asnow1_d2 = get_prob("asnow1_d2") if has_d2 else np.zeros(n_sub, dtype=np.float32)
    asnow3_d2 = get_prob("asnow3_d2") if has_d2 else np.zeros(n_sub, dtype=np.float32)

    # Render crisp 3 km PNG overlays into radar_cache/images/
    img_dir = data_dir / "radar_cache" / "images"
    uh_ramp = [
        (5.0, (6, 182, 212, 115)),     # cyan (5-15%)
        (15.0, (234, 179, 8, 150)),    # yellow (15-30%)
        (30.0, (249, 115, 22, 178)),   # orange (30-50%)
        (50.0, (239, 68, 68, 200)),    # red (50-70%)
        (70.0, (217, 70, 239, 220)),   # magenta (70%+)
    ]
    ffri_ramp = [
        (10.0, (34, 197, 94, 115)),    # emerald (10-25%)
        (25.0, (234, 179, 8, 155)),    # amber (25-45%)
        (45.0, (249, 115, 22, 185)),   # orange (45-65%)
        (65.0, (239, 68, 68, 205)),    # red (65-80%)
        (80.0, (217, 70, 239, 225)),   # magenta (80%+)
    ]
    snow_ramp = [
        (10.0, (125, 211, 252, 115)),  # sky
        (30.0, (56, 189, 248, 155)),   # bright sky
        (50.0, (59, 130, 246, 185)),   # blue
        (70.0, (139, 92, 246, 205)),   # violet
        (85.0, (217, 70, 239, 220)),   # fuchsia
    ]

    # Composite UH overlay emphasizes UH>75 (supercells) boosted over UH>25 (rotating storms)
    uh_vis_d1 = np.maximum(uh25_d1 * 0.65, np.maximum(uh75_d1 * 1.15, uh150_d1 * 1.5))
    uh_vis_d2 = np.maximum(uh25_d2 * 0.65, np.maximum(uh75_d2 * 1.15, uh150_d2 * 1.5))
    ff_vis_d1 = np.maximum(ffri_d1, np.maximum(apcp2_d1 * 0.85, apcp3_d1 * 1.15))
    sn_vis_d1 = np.maximum(asnow1_d1 * 0.75, np.maximum(asnow3_d1 * 1.1, asnow6_d1 * 1.35))

    overlays: Dict[str, Optional[str]] = {
        "uh_day1": None,
        "uh_day2": None,
        "ffri_day1": None,
        "snow_day1": None,
    }
    keep_names: set[str] = set()

    for key, arr, ramp, fname in [
        ("uh_day1", uh_vis_d1, uh_ramp, f"refs_uh_d1_{cycle_id}.png"),
        ("uh_day2", uh_vis_d2, uh_ramp, f"refs_uh_d2_{cycle_id}.png"),
        ("ffri_day1", ff_vis_d1, ffri_ramp, f"refs_ffri_d1_{cycle_id}.png"),
        ("snow_day1", sn_vis_d1, snow_ramp, f"refs_snow_d1_{cycle_id}.png"),
    ]:
        out_p = img_dir / fname
        if render_overlay_png(arr, img_sub_idx, ramp, out_p):
            overlays[key] = f"/api/radar/image/{fname}"
            keep_names.add(fname)

    # Render per-convective-date UH overlays so exact date_iso lookups always match the true SPC convective day!
    date_overlays: Dict[str, Optional[str]] = {}
    for cd, df in sorted(date_fields.items()):
        uh_vis_cd = np.maximum(df["uh25"] * 0.65, np.maximum(df["uh75"] * 1.15, df["uh150"] * 1.5))
        fname_cd = f"refs_uh_{cd.replace('-', '')}_{cycle_id}.png"
        out_p = img_dir / fname_cd
        if render_overlay_png(uh_vis_cd, img_sub_idx, uh_ramp, out_p):
            date_overlays[cd] = f"/api/radar/image/{fname_cd}"
            keep_names.add(fname_cd)
        else:
            date_overlays[cd] = None

    cleanup_old_overlays(img_dir, keep_names)

    # Precompute city neighborhood indices once so both legacy d1/d2 and severe_by_date sample identically
    cos_mid = math.cos(math.radians(34.7))
    city_nbrs: Dict[str, np.ndarray] = {}
    city_metrics: Dict[str, Dict[str, Any]] = {}
    ar_city_ids: List[str] = []

    for c in cities:
        cid = c["id"]
        clat = float(c["lat"])
        clon = float(c["lon"])
        d2 = (sub_lats - clat) ** 2 + ((sub_lons - clon) * cos_mid) ** 2
        # ~9 km radius neighborhood (0.08 deg^2 = 0.0064) for storm-scale cells, fallback to nearest point
        nbr = np.nonzero(d2 <= 0.0064)[0]
        if nbr.size == 0:
            nbr = np.array([int(np.argmin(d2))])
        city_nbrs[cid] = nbr

        def pmax(arr: np.ndarray) -> int:
            return int(round(float(np.max(arr[nbr]))))

        def qmax(arr: np.ndarray) -> float:
            return round(float(np.max(arr[nbr])), 2)

        m = {
            "uh25_d1": pmax(uh25_d1),
            "uh75_d1": pmax(uh75_d1),
            "uh150_d1": pmax(uh150_d1),
            "maxref50_d1": pmax(maxref50_d1),
            "ltng_d1": pmax(ltng_d1),
            "cape1000_d1": pmax(cape1000_d1),
            "cape2000_d1": pmax(cape2000_d1),
            "hlcy200_d1": pmax(hlcy200_d1),
            "ffri_d1": pmax(ffri_d1),
            "ari10_d1": pmax(ari10_d1),
            "ari100_d1": pmax(ari100_d1),
            "apcp1_d1": pmax(apcp1_d1),
            "apcp2_d1": pmax(apcp2_d1),
            "apcp3_d1": pmax(apcp3_d1),
            "apcp5_d1": pmax(apcp5_d1),
            "asnow1_d1": pmax(asnow1_d1),
            "asnow3_d1": pmax(asnow3_d1),
            "asnow6_d1": pmax(asnow6_d1),
            "lpmm_qpf_d1_in": qmax(lpmm_qpf_d1),
            "uh25_d2": pmax(uh25_d2),
            "uh75_d2": pmax(uh75_d2),
            "uh150_d2": pmax(uh150_d2),
            "maxref50_d2": pmax(maxref50_d2),
            "cape1000_d2": pmax(cape1000_d2),
            "hlcy200_d2": pmax(hlcy200_d2),
            "ffri_d2": pmax(ffri_d2),
            "apcp1_d2": pmax(apcp1_d2),
            "apcp3_d2": pmax(apcp3_d2),
            "asnow1_d2": pmax(asnow1_d2),
            "asnow3_d2": pmax(asnow3_d2),
        }
        city_metrics[cid] = m
        if c.get("in_arkansas", True):
            ar_city_ids.append(cid)

    # Compute Arkansas-wide domain peaks (strictly inside Arkansas box: 33.0..36.5N, -94.6..-89.6W)
    ar_mask = (
        (sub_lats >= 33.0)
        & (sub_lats <= 36.5)
        & (sub_lons >= -94.62)
        & (sub_lons <= -89.64)
    )

    def ar_peak_int(arr: np.ndarray) -> int:
        return int(round(float(np.max(arr[ar_mask])))) if np.any(ar_mask) else 0

    def ar_peak_f(arr: np.ndarray) -> float:
        return round(float(np.max(arr[ar_mask])), 2) if np.any(ar_mask) else 0.0

    def top_city_for(field_key: str) -> Optional[str]:
        best_name = None
        best_val = 0.0
        for c in cities:
            if not c.get("in_arkansas", True):
                continue
            v = float(city_metrics[c["id"]].get(field_key, 0))
            if v > best_val:
                best_val = v
                best_name = c["name"]
        return best_name if best_val > 0 else None

    severe_by_date: Dict[str, Dict[str, Any]] = {}
    for cd, df in sorted(date_fields.items()):
        cd_cities: Dict[str, Dict[str, int]] = {}
        best_uh75_name, best_uh75_val = None, 0
        best_uh25_name, best_uh25_val = None, 0
        for c in cities:
            cid = c["id"]
            nbr = city_nbrs[cid]
            u25 = int(round(float(np.max(df["uh25"][nbr]))))
            u75 = int(round(float(np.max(df["uh75"][nbr]))))
            u150 = int(round(float(np.max(df["uh150"][nbr]))))
            mr50 = int(round(float(np.max(df["maxref50"][nbr]))))
            c1000 = int(round(float(np.max(df["cape1000"][nbr]))))
            h200 = int(round(float(np.max(df["hlcy200"][nbr]))))
            cd_cities[cid] = {
                "uh25": u25,
                "uh75": u75,
                "uh150": u150,
                "maxref50": mr50,
                "cape1000": c1000,
                "hlcy200": h200,
            }
            if c.get("in_arkansas", True):
                if u75 > best_uh75_val:
                    best_uh75_val, best_uh75_name = u75, c["name"]
                if u25 > best_uh25_val:
                    best_uh25_val, best_uh25_name = u25, c["name"]
        severe_by_date[cd] = {
            "date": cd,
            "hours_count": len(date_to_hours.get(cd, [])),
            "uh25_peak_pct": ar_peak_int(df["uh25"]),
            "uh75_peak_pct": ar_peak_int(df["uh75"]),
            "uh150_peak_pct": ar_peak_int(df["uh150"]),
            "top_city": best_uh75_name or best_uh25_name,
            "maxref50_peak_pct": ar_peak_int(df["maxref50"]),
            "ltng_peak_pct": ar_peak_int(df["ltng"]),
            "cape1000_peak_pct": ar_peak_int(df["cape1000"]),
            "cape2000_peak_pct": ar_peak_int(df["cape2000"]),
            "hlcy200_peak_pct": ar_peak_int(df["hlcy200"]),
            "overlay_url": date_overlays.get(cd),
            "cities": cd_cities,
        }

    result = {
        "cycle_id": cycle_id,
        "cycle_label": cycle_label,
        "members": members,
        "resolution_km": 3,
        "has_day2": has_d2_aligned,
        "d1_date": active_d1_date,
        "d2_date": active_d2_date if has_d2_aligned else None,
        "severe_by_date": severe_by_date,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_ms": int((time.time() - t0) * 1000),
        "records_decoded": len(fetched),
        "bounds": [[SOUTH_LAT, WEST_LON], [NORTH_LAT, EAST_LON]],
        "overlays": overlays,
        "peaks": {
            "uh25_d1_pct": ar_peak_int(uh25_d1),
            "uh75_d1_pct": ar_peak_int(uh75_d1),
            "uh150_d1_pct": ar_peak_int(uh150_d1),
            "uh_d1_top_city": top_city_for("uh75_d1") or top_city_for("uh25_d1"),
            "maxref50_d1_pct": ar_peak_int(maxref50_d1),
            "ltng_d1_pct": ar_peak_int(ltng_d1),
            "cape1000_d1_pct": ar_peak_int(cape1000_d1),
            "cape2000_d1_pct": ar_peak_int(cape2000_d1),
            "hlcy200_d1_pct": ar_peak_int(hlcy200_d1),
            "ffri_d1_pct": ar_peak_int(ffri_d1),
            "ffri_d1_top_city": top_city_for("ffri_d1") or top_city_for("apcp2_d1"),
            "ari10_d1_pct": ar_peak_int(ari10_d1),
            "ari100_d1_pct": ar_peak_int(ari100_d1),
            "apcp1_d1_pct": ar_peak_int(apcp1_d1),
            "apcp2_d1_pct": ar_peak_int(apcp2_d1),
            "apcp3_d1_pct": ar_peak_int(apcp3_d1),
            "apcp5_d1_pct": ar_peak_int(apcp5_d1),
            "asnow1_d1_pct": ar_peak_int(asnow1_d1),
            "asnow3_d1_pct": ar_peak_int(asnow3_d1),
            "asnow6_d1_pct": ar_peak_int(asnow6_d1),
            "lpmm_qpf_d1_in": ar_peak_f(lpmm_qpf_d1),
            "lpmm_d1_top_city": top_city_for("lpmm_qpf_d1_in"),
            "uh25_d2_pct": ar_peak_int(uh25_d2),
            "uh75_d2_pct": ar_peak_int(uh75_d2),
            "uh150_d2_pct": ar_peak_int(uh150_d2),
            "uh_d2_top_city": top_city_for("uh75_d2") or top_city_for("uh25_d2"),
            "maxref50_d2_pct": ar_peak_int(maxref50_d2),
            "cape1000_d2_pct": ar_peak_int(cape1000_d2),
            "hlcy200_d2_pct": ar_peak_int(hlcy200_d2),
            "ffri_d2_pct": ar_peak_int(ffri_d2),
            "apcp1_d2_pct": ar_peak_int(apcp1_d2),
            "apcp3_d2_pct": ar_peak_int(apcp3_d2),
            "asnow1_d2_pct": ar_peak_int(asnow1_d2),
            "asnow3_d2_pct": ar_peak_int(asnow3_d2),
        },
        "cities": city_metrics,
    }
    json.dump(result, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
