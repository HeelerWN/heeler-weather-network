"""
Shared Arkansas + 50-mile border hub catalog & thread-safe GRIB2 byte-range helpers
for Heeler Weather Network's direct zero-quota AWS S3 open-data workers (NBM, HRRR, RTMA, MRMS).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import stat
import struct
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
RASTER_N = 128


def private_ram_tmp_dir(min_free_bytes: int = 128_000_000) -> Optional[str]:
    """Return a user-private (0700) RAM-backed temp directory — never bare world-writable /dev/shm or /tmp."""
    uid = os.getuid()
    candidates: List[Path] = []
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        candidates.append(Path(xdg))
    candidates.append(Path("/dev/shm"))
    for base in candidates:
        if not (base.is_dir() and os.access(base, os.W_OK)):
            continue
        try:
            st = os.statvfs(base)
            if (st.f_bavail * st.f_frsize) < min_free_bytes:
                continue
            priv = base / "heeler-radar-cache"
            if priv.exists() or priv.is_symlink():
                ls = os.lstat(priv)
                if not stat.S_ISDIR(ls.st_mode) or ls.st_uid != uid or (ls.st_mode & 0o077) != 0:
                    continue
            else:
                priv.mkdir(mode=0o700, parents=True, exist_ok=True)
                ls = os.lstat(priv)
                if not stat.S_ISDIR(ls.st_mode) or ls.st_uid != uid:
                    continue
                os.chmod(priv, 0o700)
            return str(priv)
        except OSError:
            continue
    return None


SHM_TMP_DIR: Optional[str] = private_ram_tmp_dir(min_free_bytes=128_000_000)

# Worker-process globals initialized once per forkserver worker (zero per-message LUT serialization!)
_MP_HUB_IDXS: Optional[np.ndarray] = None
_MP_GRID_IDXS: Optional[np.ndarray] = None
_MP_SUB_IDXS: Optional[np.ndarray] = None
_MP_EXPECTED_LEN: int = 0

# Exact 1:1 mirror of backend-rs/src/config.rs::domain_locations() (61 hubs: 43 AR + 18 50–125mi border ring)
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
    ("joplin-mo", "Joplin", 37.0842, -94.5133, False),
    ("west-plains-mo", "West Plains", 36.7281, -91.8524, False),
    ("poplar-bluff-mo", "Poplar Bluff", 36.7570, -90.3929, False),
    ("cape-girardeau-mo", "Cape Girardeau", 37.3059, -89.5181, False),
    ("jackson-tn", "Jackson", 35.6145, -88.8139, False),
    ("tupelo-ms", "Tupelo", 34.2576, -88.7034, False),
    ("jackson-ms", "Jackson", 32.2988, -90.1848, False),
    ("monroe-la", "Monroe", 32.5093, -92.1193, False),
    ("longview-tx", "Longview", 32.5007, -94.7405, False),
    ("paris-tx", "Paris", 33.6609, -95.5555, False),
    ("mcalester-ok", "McAlester", 34.9334, -95.7697, False),
    ("tulsa-ok", "Tulsa", 36.1540, -95.9928, False),
]

DOM_SOUTH = 31.80
DOM_NORTH = 37.80
DOM_WEST = -96.40
DOM_EAST = -88.20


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
    max_bytes: int = 128 * 1024 * 1024,
) -> bytes:
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}" if end is not None else f"bytes={start}-"
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = sess.get(url, headers=headers, timeout=timeout, stream=True)
            try:
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.35 * (2 ** attempt))
                    continue
                if byte_range is not None:
                    if resp.status_code != 206:
                        raise RuntimeError(f"Expected HTTP 206 for GRIB2 byte range, got {resp.status_code}")
                else:
                    resp.raise_for_status()
                chunks: List[bytes] = []
                total = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise RuntimeError(f"Response exceeded {max_bytes} byte safety limit on {url}")
                    chunks.append(chunk)
                return b"".join(chunks)
            finally:
                resp.close()
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.35 * (2 ** attempt))
    raise RuntimeError(f"Range fetch failed on {url}: {last_err}")


def http_get_text_bounded(
    sess: requests.Session,
    url: str,
    timeout: int = 12,
    retries: int = 2,
    max_bytes: int = 4 * 1024 * 1024,
) -> Optional[str]:
    """Bounded streaming text fetch (e.g. GRIB2 .idx manifests) with transient-error retries."""
    try:
        raw = http_get_range(sess, url, byte_range=None, timeout=timeout, retries=retries, max_bytes=max_bytes)
        return raw.decode("utf-8", errors="replace")
    except Exception:
        return None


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
                with tempfile.NamedTemporaryFile(suffix=".grib2", dir=SHM_TMP_DIR) as tf:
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
            with np.load(lut_path, allow_pickle=False) as z:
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


def build_or_load_grid_lut(
    cache_dir: Path,
    lut_name: str,
    lats: Optional[np.ndarray],
    lons: Optional[np.ndarray],
    expected_len: int,
    grid_n: int = RASTER_N,
) -> np.ndarray:
    """
    Build or load cached flat nearest-grid-cell indices for a uniform `(grid_n x grid_n)`
    Arkansas statewide raster (`DOM_NORTH -> DOM_SOUTH`, `DOM_WEST -> DOM_EAST`).
    Vectorized spatial-band lookup builds a 128x128 LUT in ~0.12s once and caches forever.
    """
    lut_path = cache_dir / lut_name
    if lut_path.exists():
        try:
            with np.load(lut_path, allow_pickle=False) as z:
                idxs = z["idxs"].copy()
                glen = int(z["grid_len"])
                gn = int(z["grid_n"]) if "grid_n" in z else int(round(math.sqrt(len(idxs))))
                b_ok = (
                    "dom_south" in z
                    and abs(float(z["dom_south"]) - DOM_SOUTH) < 1e-4
                    and abs(float(z["dom_north"]) - DOM_NORTH) < 1e-4
                    and abs(float(z["dom_west"]) - DOM_WEST) < 1e-4
                    and abs(float(z["dom_east"]) - DOM_EAST) < 1e-4
                )
            if b_ok and glen == expected_len and gn == grid_n and len(idxs) == grid_n * grid_n:
                return idxs
        except Exception:
            try:
                lut_path.unlink()
            except OSError:
                pass

    if lats is None or lons is None:
        raise RuntimeError(f"Raster LUT {lut_name} missing and coordinates not decoded")

    mask = (
        (lats >= DOM_SOUTH - 0.5)
        & (lats <= DOM_NORTH + 0.5)
        & (lons >= DOM_WEST - 0.5)
        & (lons <= DOM_EAST + 0.5)
    )
    sub_idx = np.nonzero(mask)[0].astype(np.int32)
    if sub_idx.size == 0:
        raise RuntimeError(f"No grid points found inside Arkansas domain for {lut_name}")
    sub_lat = lats[sub_idx].astype(np.float32)
    sub_lon = lons[sub_idx].astype(np.float32)
    cos_lat = math.cos(math.radians(34.8))

    glats = np.linspace(DOM_NORTH, DOM_SOUTH, grid_n, dtype=np.float32)
    glons = np.linspace(DOM_WEST, DOM_EAST, grid_n, dtype=np.float32)
    out = np.zeros((grid_n, grid_n), dtype=np.int32)
    for r in range(grid_n):
        rlat = glats[r]
        band = np.nonzero(np.abs(sub_lat - rlat) <= 0.15)[0]
        if band.size == 0:
            band = np.arange(sub_lat.size)
        blat = sub_lat[band]
        blon = sub_lon[band]
        dy2 = (blat[:, None] - rlat) ** 2
        dx2 = ((blon[:, None] - glons[None, :]) * cos_lat) ** 2
        nearest = np.argmin(dy2 + dx2, axis=0)
        out[r, :] = sub_idx[band[nearest]]

    flat_out = out.reshape(-1)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f".{lut_name}.{os.getpid()}.npz"
    try:
        np.savez_compressed(
            tmp,
            idxs=flat_out,
            grid_len=np.int64(expected_len),
            grid_n=np.int32(grid_n),
            dom_south=np.float32(DOM_SOUTH),
            dom_north=np.float32(DOM_NORTH),
            dom_west=np.float32(DOM_WEST),
            dom_east=np.float32(DOM_EAST),
        )
        os.replace(tmp, lut_path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
    return flat_out


def write_ar_raster_bundle(
    out_path: Path,
    meta: Dict[str, Any],
    layers: Dict[str, np.ndarray],
    grid_n: int = RASTER_N,
) -> Path:
    """
    Atomically writes a compact `HWN1` binary Arkansas statewide raster bundle:
      - bytes 0..4: b'HWN1'
      - bytes 4..8: uint32 LE header JSON byte length
      - header JSON: metadata + grid geometry + ordered layer names
      - payload: contiguous float32 LE planes (`len(layers) * grid_n * grid_n * 4` bytes)
    Rust reads this once into RAM (~4-11 MB) and does <50ns bilinear lookups for all 3,605 towns.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layer_names = list(layers.keys())
    header_obj = dict(meta)
    header_obj.update(
        {
            "grid_n": int(grid_n),
            "dom_south": float(DOM_SOUTH),
            "dom_north": float(DOM_NORTH),
            "dom_west": float(DOM_WEST),
            "dom_east": float(DOM_EAST),
            "layers": layer_names,
        }
    )
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    expected_sz = grid_n * grid_n

    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(b"HWN1")
            fh.write(struct.pack("<I", len(header_bytes)))
            fh.write(header_bytes)
            for name in layer_names:
                arr = np.asarray(layers[name], dtype="<f4").reshape(-1)
                if arr.size != expected_sz:
                    raise ValueError(f"Raster layer {name} has size {arr.size}, expected {expected_sz}")
                fh.write(arr.tobytes())
            fh.flush()
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    return out_path


def _mp_init_hub_grid(hub_idxs: np.ndarray, grid_idxs: Optional[np.ndarray]) -> None:
    global _MP_HUB_IDXS, _MP_GRID_IDXS
    _MP_HUB_IDXS = hub_idxs
    _MP_GRID_IDXS = grid_idxs


def _mp_decode_one_hub_grid(item: Tuple[Any, bytes]) -> Optional[Tuple[Any, np.ndarray, Optional[np.ndarray]]]:
    key, blob = item
    try:
        vals, _, _ = decode_grib_message(blob, need_coords=False)
        h_vals = vals[_MP_HUB_IDXS].copy() if _MP_HUB_IDXS is not None else vals
        g_vals = vals[_MP_GRID_IDXS].copy() if _MP_GRID_IDXS is not None else None
        return key, h_vals, g_vals
    except Exception:
        return None


def parallel_decode_grib_blobs(
    items: List[Tuple[Any, bytes]],
    hub_idxs: np.ndarray,
    grid_idxs: Optional[np.ndarray] = None,
    max_workers: int = 12,
) -> Dict[Any, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """
    Multi-core parallel ecCodes GRIB2 decoding across independent forkserver worker processes
    (zero GIL, zero _ECCODES_LOCK contention, zero giant CONUS arrays returned over IPC!).
    """
    out: Dict[Any, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    if not items:
        return out
    n_workers = min(max_workers, len(items), max(1, (os.cpu_count() or 4) // 2))
    if len(items) <= 3 or n_workers <= 1:
        for key, blob in items:
            try:
                vals, _, _ = decode_grib_message(blob, need_coords=False)
                out[key] = (
                    vals[hub_idxs].copy(),
                    vals[grid_idxs].copy() if grid_idxs is not None else None,
                )
            except Exception:
                continue
        return out

    try:
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["eccodes", "numpy"])
        chunksize = max(1, len(items) // (n_workers * 3))
        with ctx.Pool(
            processes=n_workers,
            initializer=_mp_init_hub_grid,
            initargs=(hub_idxs, grid_idxs),
        ) as pool:
            for res in pool.imap_unordered(_mp_decode_one_hub_grid, items, chunksize=chunksize):
                if res is not None:
                    k, hv, gv = res
                    out[k] = (hv, gv)
        return out
    except Exception:
        # Clean sequential fallback if forkserver is ever unavailable
        for key, blob in items:
            try:
                vals, _, _ = decode_grib_message(blob, need_coords=False)
                out[key] = (
                    vals[hub_idxs].copy(),
                    vals[grid_idxs].copy() if grid_idxs is not None else None,
                )
            except Exception:
                continue
        return out


def decode_regular_latlon_hubs(blob: bytes) -> np.ndarray:
    """Decode a single regular lat/lon GRIB2 message (ECMWF IFS/AIFS 0.25°) and bilinearly sample all 49 AR hubs."""
    with _ECCODES_LOCK:
        gid = None
        try:
            gid = eccodes.codes_new_from_message(blob)
            if gid is None:
                raise RuntimeError("ecCodes returned null GRIB handle")
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            dlat = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
            dlon = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
            j_pos = int(eccodes.codes_get(gid, "jScansPositively"))
            try:
                n_missing = int(eccodes.codes_get(gid, "numberOfMissing"))
            except Exception:
                n_missing = 0
            try:
                missing_val = float(eccodes.codes_get(gid, "missingValue"))
            except Exception:
                missing_val = 9999.0
            vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
            bad = (~np.isfinite(vals)) | (np.abs(vals) > 1e18)
            if n_missing > 0:
                bad |= np.isclose(vals, missing_val, rtol=0.0, atol=1e-6)
            if np.any(bad):
                vals = vals.copy()
                vals[bad] = np.nan
            grid = vals.reshape((nj, ni))
        finally:
            if gid is not None:
                eccodes.codes_release(gid)

    out = np.empty(len(AR_HUBS), dtype=np.float64)
    for idx, (_hid, _name, lat, lon, _in_ar) in enumerate(AR_HUBS):
        if lon0 >= 0.0:
            c_f = ((lon % 360.0) - lon0) / dlon
        else:
            c_f = (lon - lon0) / dlon
        r_f = ((lat - lat0) / dlat) if j_pos else ((lat0 - lat) / dlat)
        r0 = max(0, min(nj - 2, int(math.floor(r_f))))
        c0 = int(math.floor(c_f)) % ni
        c1 = (c0 + 1) % ni
        fr = max(0.0, min(1.0, r_f - r0))
        fc = max(0.0, min(1.0, c_f - math.floor(c_f)))
        corners = (grid[r0, c0], grid[r0, c1], grid[r0 + 1, c0], grid[r0 + 1, c1])
        weights = ((1.0 - fr) * (1.0 - fc), (1.0 - fr) * fc, fr * (1.0 - fc), fr * fc)
        if all(math.isfinite(v) for v in corners):
            out[idx] = sum(v * w for v, w in zip(corners, weights))
        else:
            v_sum = 0.0
            w_sum = 0.0
            for v, w in zip(corners, weights):
                if math.isfinite(v):
                    v_sum += v * w
                    w_sum += w
            out[idx] = (v_sum / w_sum) if w_sum > 0.0 else float("nan")
    return out


def _mp_decode_one_regular(item: Tuple[Any, bytes]) -> Optional[Tuple[Any, np.ndarray]]:
    key, blob = item
    try:
        return key, decode_regular_latlon_hubs(blob)
    except Exception:
        return None


def parallel_decode_regular_grid_blobs(
    items: List[Tuple[Any, bytes]],
    max_workers: int = 12,
) -> Dict[Any, np.ndarray]:
    """Multi-core parallel decoding for regular 0.25° ECMWF IFS / AIFS GRIB2 messages."""
    out: Dict[Any, np.ndarray] = {}
    if not items:
        return out
    n_workers = min(max_workers, len(items), max(1, (os.cpu_count() or 4) // 2))
    if len(items) <= 4 or n_workers <= 1:
        for key, blob in items:
            try:
                out[key] = decode_regular_latlon_hubs(blob)
            except Exception:
                continue
        return out
    try:
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["eccodes", "numpy"])
        chunksize = max(1, len(items) // (n_workers * 3))
        with ctx.Pool(processes=n_workers) as pool:
            for res in pool.imap_unordered(_mp_decode_one_regular, items, chunksize=chunksize):
                if res is not None:
                    out[res[0]] = res[1]
        return out
    except Exception:
        for key, blob in items:
            try:
                out[key] = decode_regular_latlon_hubs(blob)
            except Exception:
                continue
        return out


def _mp_init_subgrid(sub_idxs: np.ndarray, expected_len: int) -> None:
    global _MP_SUB_IDXS, _MP_EXPECTED_LEN
    _MP_SUB_IDXS = sub_idxs
    _MP_EXPECTED_LEN = expected_len


def _mp_decode_one_subgrid(item: Tuple[Any, bytes]) -> Optional[Tuple[Any, np.ndarray]]:
    key, blob = item
    try:
        vals, _, _ = decode_grib_message(blob, need_coords=False)
        if _MP_EXPECTED_LEN > 0 and vals.size != _MP_EXPECTED_LEN:
            return None
        vals = np.where(np.isfinite(vals), vals, 0.0).astype(np.float32, copy=False)
        return key, vals[_MP_SUB_IDXS].copy() if _MP_SUB_IDXS is not None else vals
    except Exception:
        return None


def parallel_decode_subgrid_blobs(
    items: List[Tuple[Any, bytes]],
    sub_flat_idx: np.ndarray,
    expected_grid_size: int,
    max_workers: int = 12,
) -> Dict[Any, np.ndarray]:
    """Multi-core parallel CONUS->Arkansas subgrid GRIB2 decoder for NOAA REFS 3 km."""
    out: Dict[Any, np.ndarray] = {}
    if not items:
        return out
    n_workers = min(max_workers, len(items), max(1, (os.cpu_count() or 4) // 2))
    if len(items) <= 3 or n_workers <= 1:
        for key, blob in items:
            try:
                vals, _, _ = decode_grib_message(blob, need_coords=False)
                if expected_grid_size > 0 and vals.size != expected_grid_size:
                    continue
                vals = np.where(np.isfinite(vals), vals, 0.0).astype(np.float32, copy=False)
                out[key] = vals[sub_flat_idx].copy()
            except Exception:
                continue
        return out
    try:
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["eccodes", "numpy"])
        chunksize = max(1, len(items) // (n_workers * 3))
        with ctx.Pool(
            processes=n_workers,
            initializer=_mp_init_subgrid,
            initargs=(sub_flat_idx, expected_grid_size),
        ) as pool:
            for res in pool.imap_unordered(_mp_decode_one_subgrid, items, chunksize=chunksize):
                if res is not None:
                    out[res[0]] = res[1]
        return out
    except Exception:
        for key, blob in items:
            try:
                vals, _, _ = decode_grib_message(blob, need_coords=False)
                if expected_grid_size > 0 and vals.size != expected_grid_size:
                    continue
                vals = np.where(np.isfinite(vals), vals, 0.0).astype(np.float32, copy=False)
                out[key] = vals[sub_flat_idx].copy()
            except Exception:
                continue
        return out
