"""
Shared Arkansas + 50-mile border hub catalog & thread-safe GRIB2 byte-range helpers
for Heeler Weather Network's direct zero-quota AWS S3 open-data workers (NBM, HRRR, RTMA, MRMS).
"""

from __future__ import annotations

import math
import os
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eccodes
import numpy as np
import requests

USER_AGENT = "HeelerWeatherNetwork/2.0 (https://heelerwn.com; admin@heelerwn.com)"
_ECCODES_LOCK = threading.Lock()

# Exact 1:1 mirror of backend-rs/src/config.rs::domain_locations() (49 hubs)
AR_HUBS: List[Tuple[str, str, float, float, bool]] = [
    ("beebe-ar", "Beebe", 35.0864096, -91.9042742, True),
    ("little-rock-ar", "Little Rock", 34.7465, -92.2896, True),
    ("north-little-rock-ar", "North Little Rock", 34.7695, -92.2671, True),
    ("conway-ar", "Conway", 35.0887, -92.4421, True),
    ("searcy-ar", "Searcy", 35.2506, -91.7363, True),
    ("cabot-ar", "Cabot", 34.9745, -92.0165, True),
    ("jacksonville-ar", "Jacksonville", 34.8662, -92.1101, True),
    ("benton-ar", "Benton", 34.5645, -92.5868, True),
    ("heber-springs-ar", "Heber Springs", 35.4915, -92.0327, True),
    ("morrilton-ar", "Morrilton", 35.1512, -92.7421, True),
    ("hot-springs-ar", "Hot Springs", 34.5037, -93.0552, True),
    ("malvern-ar", "Malvern", 34.3623, -92.8130, True),
    ("arkadelphia-ar", "Arkadelphia", 34.1209, -93.0538, True),
    ("mena-ar", "Mena", 34.5862, -94.2397, True),
    ("de-queen-ar", "De Queen", 34.0379, -94.3413, True),
    ("hope-ar", "Hope", 33.6671, -93.5916, True),
    ("texarkana-ar", "Texarkana", 33.4418, -94.0377, True),
    ("camden-ar", "Camden", 33.5846, -92.8343, True),
    ("magnolia-ar", "Magnolia", 33.2671, -93.2393, True),
    ("el-dorado-ar", "El Dorado", 33.2076, -92.6663, True),
    ("pine-bluff-ar", "Pine Bluff", 34.2284, -92.0032, True),
    ("stuttgart-ar", "Stuttgart", 34.5004, -91.5526, True),
    ("monticello-ar", "Monticello", 33.6290, -91.7910, True),
    ("crossett-ar", "Crossett", 33.1287, -91.9646, True),
    ("helena-ar", "Helena-West Helena", 34.5295, -90.5918, True),
    ("forrest-city-ar", "Forrest City", 35.0081, -90.7898, True),
    ("west-memphis-ar", "West Memphis", 35.1465, -90.1848, True),
    ("jonesboro-ar", "Jonesboro", 35.8423, -90.7043, True),
    ("paragould-ar", "Paragould", 36.0584, -90.4973, True),
    ("blytheville-ar", "Blytheville", 35.9273, -89.9190, True),
    ("pocahontas-ar", "Pocahontas", 36.2615, -90.9712, True),
    ("batesville-ar", "Batesville", 35.7698, -91.6410, True),
    ("mountain-home-ar", "Mountain Home", 36.3353, -92.3852, True),
    ("harrison-ar", "Harrison", 36.2298, -93.1077, True),
    ("russellville-ar", "Russellville", 35.2784, -93.1338, True),
    ("clarksville-ar", "Clarksville", 35.4715, -93.4666, True),
    ("fort-smith-ar", "Fort Smith", 35.3859, -94.3985, True),
    ("van-buren-ar", "Van Buren", 35.4368, -94.3483, True),
    ("fayetteville-ar", "Fayetteville", 36.0626, -94.1574, True),
    ("springdale-ar", "Springdale", 36.1867, -94.1288, True),
    ("rogers-ar", "Rogers", 36.3320, -94.1185, True),
    ("bentonville-ar", "Bentonville", 36.3729, -94.2088, True),
    ("siloam-springs-ar", "Siloam Springs", 36.1881, -94.5405, True),
    ("memphis-tn", "Memphis", 35.1495, -90.0490, False),
    ("shreveport-la", "Shreveport", 32.5252, -93.7502, False),
    ("branson-mo", "Branson", 36.6437, -93.2185, False),
    ("springfield-mo", "Springfield", 37.2090, -93.2923, False),
    ("greenville-ms", "Greenville", 33.4101, -91.0618, False),
    ("muskogee-ok", "Muskogee", 35.7479, -95.3697, False),
]

DOM_SOUTH = 32.25
DOM_NORTH = 37.25
DOM_WEST = -95.55
DOM_EAST = -88.75


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=24)
    s.mount("https://", adapter)
    return s


def safe_parse_xml(raw: bytes, max_bytes: int = 4 * 1024 * 1024) -> ET.Element:
    if len(raw) > max_bytes or b"<!DOCTYPE" in raw[:4096].upper() or b"<!ENTITY" in raw[:4096].upper():
        raise ValueError("Unsafe or oversized S3 XML response")
    return ET.fromstring(raw)


def parse_idx(idx_text: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for ln in idx_text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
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


def http_get_range(
    sess: requests.Session,
    url: str,
    byte_range: Optional[Tuple[int, Optional[int]]] = None,
    timeout: int = 18,
    retries: int = 3,
) -> bytes:
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}" if end is not None else f"bytes={start}-"
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = sess.get(url, headers=headers, timeout=timeout, stream=(byte_range is not None))
            try:
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.35 * (2 ** attempt))
                    continue
                if byte_range is not None:
                    if resp.status_code != 206:
                        raise RuntimeError(f"Expected HTTP 206 for GRIB2 byte range, got {resp.status_code}")
                else:
                    resp.raise_for_status()
                return resp.content
            finally:
                resp.close()
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.35 * (2 ** attempt))
    raise RuntimeError(f"Range fetch failed on {url}: {last_err}")


def decode_grib_message(
    raw_bytes: bytes,
    need_coords: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Thread-safe ecCodes single-message decoder returning (values, lats, lons)."""
    with _ECCODES_LOCK:
        gid = None
        try:
            if hasattr(eccodes, "codes_new_from_message"):
                gid = eccodes.codes_new_from_message(raw_bytes)
            else:
                with tempfile.NamedTemporaryFile(suffix=".grib2") as tf:
                    tf.write(raw_bytes)
                    tf.flush()
                    with open(tf.name, "rb") as gf:
                        gid = eccodes.codes_grib_new_from_file(gf)
            if gid is None:
                raise RuntimeError("ecCodes returned null GRIB handle")
            vals = np.asarray(eccodes.codes_get_array(gid, "values"), dtype=np.float32)
            missing = float(eccodes.codes_get(gid, "missingValue"))
            vals = np.where((vals == missing) | ~np.isfinite(vals) | (np.abs(vals) > 1e10), np.nan, vals)
            # NDFD / NOAA NBM v4.3 GRIB2 files use scanningMode=80 (alternativeRowScanning=1 / boustrophedon):
            # ecCodes returns `latitudes`/`longitudes` in normal left-to-right order, while `values` has
            # every odd row (1, 3, 5, ...) stored right-to-left! Un-flip odd rows so every city maps to its true cell!
            try:
                alt_scan = int(eccodes.codes_get(gid, "alternativeRowScanning"))
            except Exception:
                alt_scan = 0
            if alt_scan == 1:
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                if ni * nj == len(vals):
                    v2d = vals.reshape((nj, ni)).copy()
                    v2d[1::2, :] = v2d[1::2, ::-1]
                    vals = v2d.reshape(-1)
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


def build_or_load_hub_lut(
    cache_dir: Path,
    lut_name: str,
    lats: Optional[np.ndarray],
    lons: Optional[np.ndarray],
    expected_len: int,
) -> np.ndarray:
    """Build or load cached flat nearest-grid-cell indices for all 49 AR hubs."""
    lut_path = cache_dir / lut_name
    if lut_path.exists():
        try:
            with np.load(lut_path) as z:
                idxs = z["idxs"].copy()
                grid_len = int(z["grid_len"])
            if grid_len == expected_len and len(idxs) == len(AR_HUBS):
                return idxs
        except Exception:
            try:
                lut_path.unlink()
            except OSError:
                pass

    if lats is None or lons is None:
        raise RuntimeError(f"LUT {lut_name} missing and coordinates not decoded")

    # Pre-filter grid points to Arkansas + 1° margin so nearest-neighbor search takes <30ms
    mask = (
        (lats >= DOM_SOUTH - 0.5)
        & (lats <= DOM_NORTH + 0.5)
        & (lons >= DOM_WEST - 0.5)
        & (lons <= DOM_EAST + 0.5)
    )
    sub_idx = np.nonzero(mask)[0]
    if len(sub_idx) == 0:
        raise RuntimeError(f"No grid points found inside Arkansas domain for {lut_name}")
    sub_lat = lats[sub_idx]
    sub_lon = lons[sub_idx]
    cos_lat = math.cos(math.radians(34.8))

    out_idxs = np.zeros(len(AR_HUBS), dtype=np.int32)
    for hi, (_hid, _name, hlat, hlon, _in_ar) in enumerate(AR_HUBS):
        d2 = (sub_lat - hlat) ** 2 + ((sub_lon - hlon) * cos_lat) ** 2
        out_idxs[hi] = int(sub_idx[int(np.argmin(d2))])

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f".{lut_name}.{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp, idxs=out_idxs, grid_len=np.int64(expected_len))
        os.replace(tmp, lut_path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
    return out_idxs


def finite_or_none(v: float, ndigits: int = 2) -> Optional[float]:
    if v is None or not math.isfinite(float(v)):
        return None
    return round(float(v), ndigits)


def nearest_hub_name(lat: float, lon: float) -> str:
    cos_lat = math.cos(math.radians(34.8))
    best_name = "Little Rock"
    best_d2 = 1e9
    for _hid, name, hlat, hlon, in_ar in AR_HUBS:
        if not in_ar:
            continue
        d2 = (lat - hlat) ** 2 + ((lon - hlon) * cos_lat) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_name = name
    return best_name
