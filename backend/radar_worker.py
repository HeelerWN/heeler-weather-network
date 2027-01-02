#!/usr/bin/env python3
"""
Heeler Weather Network — High-Efficiency NEXRAD Level II Volumetric Radar Renderer.
100% FOSS stack (Py-ART BSD-3, NumPy, Pillow, Python stdlib) reading U.S. Public Domain
NOAA/Unidata NEXRAD Level II volume scans via direct anonymous HTTPS S3 (zero s3fs/matplotlib).

Optimizations:
  - Disk-cache fast-path checked BEFORE importing Py-ART/NumPy/Pillow (~25ms cache hit!)
  - Direct stdlib HTTPS S3 download (eliminates s3fs/botocore ~45 MB RAM & ~140ms import)
  - Pure-NumPy 256-entry uint8 RGBA LUT (eliminates matplotlib ~35 MB RAM & ~70ms import)
  - Vectorized float32 Web Mercator polar reprojection & fast zlib level-3 PNG encoding
  - Automatic bounded disk cache pruning (keeps volumes & PNGs compact during 24/7 operation)
"""

import argparse
import hashlib
import json
import math
import os
import re
import stat
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

S3_BASE_URL = "https://unidata-nexrad-level2.s3.amazonaws.com"

RADAR_SITES = {
    "KLZK": {"name": "Little Rock, AR", "lat": 34.8364, "lon": -92.2622, "region": "Central AR"},
    "KSRX": {"name": "Fort Smith / W AR", "lat": 35.2906, "lon": -94.3619, "region": "West AR / Ozarks"},
    "KNQA": {"name": "Memphis / E AR", "lat": 35.3447, "lon": -89.8733, "region": "East AR / Delta"},
    "KSHV": {"name": "Shreveport / SW AR", "lat": 32.4508, "lon": -93.8414, "region": "Southwest AR"},
    "KSGF": {"name": "Springfield / N AR", "lat": 37.2353, "lon": -93.4006, "region": "North AR / Ozarks"},
    "KDGX": {"name": "Jackson / SE AR", "lat": 32.2800, "lon": -89.9844, "region": "Southeast AR"},
    "KPAH": {"name": "Paducah / NE AR", "lat": 37.0683, "lon": -88.7719, "region": "Far NE AR"},
}

PRODUCTS = {
    "reflectivity": {
        "field": "reflectivity",
        "extra_fields": ["cross_correlation_ratio", "differential_reflectivity"],
        "label": "Base Reflectivity",
        "unit": "dBZ",
        "vmin": -10.0,
        "vmax": 75.0,
        "min_visible": 5.0,
        "scale": 1.0,
    },
    "velocity": {
        "field": "velocity",
        "extra_fields": ["reflectivity", "cross_correlation_ratio"],
        "label": "Base Velocity",
        "unit": "kt",
        "vmin": -65.0,
        "vmax": 65.0,
        "min_visible": None,
        "scale": 1.94384,
    },
    "srv": {
        "field": "velocity",
        "extra_fields": ["reflectivity", "cross_correlation_ratio", "differential_reflectivity"],
        "label": "Storm-Relative Velocity",
        "unit": "kt",
        "vmin": -65.0,
        "vmax": 65.0,
        "min_visible": None,
        "scale": 1.94384,
        "storm_relative": True,
    },
    "cc": {
        "field": "cross_correlation_ratio",
        "extra_fields": ["reflectivity", "differential_reflectivity"],
        "label": "Correlation Coefficient (CC)",
        "unit": "",
        "vmin": 0.20,
        "vmax": 1.05,
        "min_visible": None,
        "scale": 1.0,
    },
    "zdr": {
        "field": "differential_reflectivity",
        "label": "Differential Reflectivity (ZDR)",
        "unit": "dB",
        "vmin": -2.0,
        "vmax": 6.0,
        "min_visible": None,
        "scale": 1.0,
    },
    "sw": {
        "field": "spectrum_width",
        "label": "Spectrum Width",
        "unit": "kt",
        "vmin": 0.0,
        "vmax": 30.0,
        "min_visible": 1.0,
        "scale": 1.94384,
    },
    "zdr_col": {
        "field": "differential_reflectivity",
        "extra_fields": ["reflectivity", "cross_correlation_ratio"],
        "label": "3D ZDR Column Depth (Updraft)",
        "unit": "km",
        "vmin": 0.0,
        "vmax": 4.5,
        "min_visible": 0.4,
        "scale": 1.0,
        "volumetric_zdr_col": True,
    },
    "qpe_ra": {
        "field": "reflectivity",
        "extra_fields": ["differential_phase", "cross_correlation_ratio", "differential_reflectivity"],
        "label": "Hybrid Rain Rate R(A)/R(KDP)",
        "unit": "in/hr",
        "vmin": 0.0,
        "vmax": 5.0,
        "min_visible": 0.05,
        "scale": 1.0,
        "specific_atten_qpe": True,
    },
    "kdp": {
        "field": "differential_phase",
        "extra_fields": ["reflectivity", "cross_correlation_ratio"],
        "label": "Specific Differential Phase (KDP)",
        "unit": "deg/km",
        "vmin": -0.5,
        "vmax": 6.0,
        "min_visible": 0.3,
        "scale": 1.0,
        "derived_kdp": True,
    },
}

COLOR_STOPS = {
    # RadarScope / NWS Super-Res Base Reflectivity (BR) high-contrast table
    "reflectivity": [
        (0.00, (0, 0, 0)),
        (0.18, (88, 165, 200)),   # ~5 dBZ light mist/clutter (softer alpha below)
        (0.26, (4, 156, 232)),    # ~12 dBZ light rain
        (0.35, (0, 236, 236)),    # ~20 dBZ steady light rain
        (0.41, (0, 230, 0)),      # ~25 dBZ moderate rain
        (0.47, (0, 185, 0)),      # ~30 dBZ
        (0.53, (0, 130, 0)),      # ~35 dBZ heavy rain
        (0.59, (255, 255, 0)),    # ~40 dBZ very heavy rain
        (0.66, (235, 190, 0)),    # ~46 dBZ
        (0.71, (255, 130, 0)),    # ~50 dBZ intense rain / small hail
        (0.76, (255, 0, 0)),      # ~55 dBZ severe core
        (0.83, (195, 0, 0)),      # ~61 dBZ
        (0.89, (255, 0, 255)),    # ~66 dBZ large hail
        (0.95, (153, 85, 201)),   # ~71 dBZ giant hail
        (1.00, (255, 255, 255)),  # 75+ dBZ
    ],
    # RadarScope-style high-contrast Base Velocity / SRV (couplets pop immediately)
    "velocity": [
        (0.00, (0, 255, 255)),    # -65 kt strong inbound
        (0.15, (0, 255, 120)),
        (0.30, (0, 215, 0)),
        (0.42, (0, 130, 0)),
        (0.47, (28, 74, 48)),
        (0.50, (58, 68, 82)),     # 0 kt zero-isodop
        (0.53, (96, 36, 44)),
        (0.58, (175, 0, 0)),
        (0.70, (245, 20, 20)),
        (0.85, (255, 75, 165)),
        (1.00, (255, 160, 255)),  # +65 kt strong outbound
    ],
    "cc": [
        (0.00, (15, 23, 42)),
        (0.35, (2, 132, 199)),
        (0.58, (34, 211, 238)),
        (0.72, (250, 204, 21)),
        (0.83, (249, 115, 22)),
        (0.90, (220, 38, 38)),
        (0.95, (147, 51, 234)),
        (1.00, (245, 208, 254)),
    ],
    "zdr": [
        (0.00, (49, 46, 129)),
        (0.25, (56, 189, 248)),
        (0.45, (34, 197, 94)),
        (0.65, (234, 179, 8)),
        (0.82, (239, 68, 68)),
        (1.00, (232, 121, 249)),
    ],
    "sw": [
        (0.00, (30, 41, 59)),
        (0.25, (14, 165, 233)),
        (0.50, (34, 197, 94)),
        (0.75, (245, 158, 11)),
        (1.00, (236, 72, 153)),
    ],
    # 3D ZDR Column Depth above 0°C freezing level (km): validated 10–25 min hail/tornado updraft precursor
    "zdr_col": [
        (0.00, (14, 165, 233)),   # 0.4 km shallow updraft
        (0.25, (34, 211, 238)),   # 1.1 km developing updraft
        (0.45, (250, 204, 21)),   # 2.0 km strong supercell updraft
        (0.68, (249, 115, 22)),   # 3.0 km intense hail/tornado precursor
        (0.85, (236, 72, 153)),   # 3.8 km extreme lofted supercooled drops
        (1.00, (255, 255, 255)),  # 4.5+ km violent updraft
    ],
    # Specific Attenuation R(A) / Hybrid R(KDP) rain rate (0.05..5.0 in/hr flash-flood palette)
    "qpe_ra": [
        (0.00, (56, 189, 248)),   # 0.05 in/hr light rain
        (0.10, (34, 197, 94)),    # 0.50 in/hr steady rain
        (0.25, (250, 204, 21)),   # 1.25 in/hr heavy rain
        (0.45, (249, 115, 22)),   # 2.25 in/hr torrential / flash-flood watch
        (0.70, (239, 68, 68)),    # 3.50 in/hr extreme flash-flood rate
        (1.00, (217, 70, 239)),   # 5.0+ in/hr life-threatening rainfall
    ],
    # Specific Differential Phase KDP (-0.5..6.0 deg/km — heavy liquid water & hail-core rain!)
    "kdp": [
        (0.00, (30, 41, 59)),
        (0.18, (56, 189, 248)),   # 0.7 deg/km moderate liquid rain
        (0.35, (34, 197, 94)),    # 1.8 deg/km heavy rain
        (0.55, (250, 204, 21)),   # 3.1 deg/km torrential liquid core
        (0.75, (249, 115, 22)),   # 4.4 deg/km extreme liquid water content
        (0.90, (239, 68, 68)),    # 5.4 deg/km flash-flood / wet-hail core
        (1.00, (217, 70, 239)),   # 6.0+ deg/km extreme core
    ],
}

SCAN_KEY_RE = re.compile(
    r"^unidata-nexrad-level2/\d{4}/\d{2}/\d{2}/[A-Z0-9]{4}/(?!.*\.\.)[A-Z0-9_.-]+$"
)


def parse_scan_time_from_key(s3_key: str) -> str:
    fname = os.path.basename(s3_key)
    try:
        ts_part = fname[4:19]  # YYYYMMDD_HHMMSS
        dt = datetime.strptime(ts_part, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return fname


def list_recent_scans(site: str, count: int, cache_dir: Path) -> list[dict]:
    count = max(3, min(16, count))
    list_dir = cache_dir / "scan_lists"
    list_dir.mkdir(parents=True, exist_ok=True)
    cache_file = list_dir / f"{site}_scans.json"

    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text())
            if (time.time() - cached.get("fetched_at", 0)) < 90 and len(cached.get("scans", [])) >= count:
                return cached["scans"][-count:]
        except Exception:
            pass

    now = datetime.now(timezone.utc)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    collected = []
    for day_offset in (0, 1):
        d = now - timedelta(days=day_offset)
        prefix = f"{d.year}/{d.month:02d}/{d.day:02d}/{site}/"
        day_found: list[str] = []
        token: str | None = None
        try:
            for _page in range(6):
                url = f"{S3_BASE_URL}/?list-type=2&prefix={prefix}"
                if token:
                    url += f"&continuation-token={urllib.parse.quote(token, safe='')}"
                req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
                with urllib.request.urlopen(req, timeout=12) as resp:
                    raw_xml = resp.read(4 * 1024 * 1024 + 1)
                    if len(raw_xml) > 4 * 1024 * 1024 or b"<!DOCTYPE" in raw_xml[:4096].upper() or b"<!ENTITY" in raw_xml[:4096].upper():
                        break
                    root = ET.fromstring(raw_xml)
                for el in root.findall("s3:Contents/s3:Key", ns):
                    if el.text and not el.text.endswith("_MDM"):
                        day_found.append(f"unidata-nexrad-level2/{el.text}")
                trunc_el = root.find("s3:IsTruncated", ns)
                next_tok_el = root.find("s3:NextContinuationToken", ns)
                if trunc_el is not None and (trunc_el.text or "").lower() == "true" and next_tok_el is not None and next_tok_el.text:
                    token = next_tok_el.text
                else:
                    break
            found = sorted(day_found)
            collected = found + collected
            if len(collected) >= 16:
                break
        except Exception:
            continue

    if not collected:
        raise RuntimeError(
            f"{site} is currently offline on NOAA's NEXRAD Level II feed (likely NWS radar maintenance). Please try a neighboring site (KLZK, KSRX, KNQA) or Regional Mosaic."
        )

    unique_sorted = sorted(set(collected))[-16:]
    scans = [{"scan_key": k, "scan_time": parse_scan_time_from_key(k)} for k in unique_sorted]
    _atomic_write_text(cache_file, json.dumps({"fetched_at": time.time(), "scans": scans}))
    return scans[-count:]


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _shm_radar_root(fallback_dir: Path) -> Path:
    uid = os.getuid()
    candidates: list[Path] = []
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        candidates.append(Path(xdg))
    candidates.append(Path("/dev/shm"))
    for base in candidates:
        if not (base.is_dir() and os.access(base, os.W_OK)):
            continue
        try:
            st = os.statvfs(base)
            if (st.f_bavail * st.f_frsize) < 512_000_000:
                continue
            root = base / "heeler-radar-cache"
            if root.exists() or root.is_symlink():
                ls = os.lstat(root)
                if not (stat.S_ISDIR(ls.st_mode) and ls.st_uid == uid and (ls.st_mode & 0o077) == 0):
                    continue
            else:
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                ls = os.lstat(root)
                if not (stat.S_ISDIR(ls.st_mode) and ls.st_uid == uid):
                    continue
                os.chmod(root, 0o700)
            return root
        except OSError:
            continue
    return fallback_dir


def prune_cache(vol_dir: Path, img_dir: Path, site: str) -> None:
    """Keep disk usage lean: max 12 recent volumes per site (<90m) and radar sweep PNGs <2h old."""
    now = time.time()
    try:
        site_vols = []
        for p in vol_dir.glob(f"{site}_*"):
            if not p.is_file() or p.name.endswith(".json"):
                continue
            try:
                site_vols.append((p.stat().st_mtime, p))
            except FileNotFoundError:
                continue
        site_vols.sort(key=lambda t: t[0], reverse=True)
        for idx, (mtime, p) in enumerate(site_vols):
            if idx >= 12 or (now - mtime) > 5400:
                p.unlink(missing_ok=True)
    except Exception:
        pass

    try:
        img_cutoff = now - 7200
        tmp_cutoff = now - 600
        for p in img_dir.iterdir():
            if p.name.startswith("."):
                try:
                    if p.is_file() and p.stat().st_mtime < tmp_cutoff:
                        p.unlink(missing_ok=True)
                except FileNotFoundError:
                    pass
                continue
            # Never prune 3 km REFS, GOES-19 satellite, or Phase 3 AI Nowcast overlays (they manage their own TTLs!)
            if p.name.startswith(("refs_", "nowcast_", "goes_")):
                continue
            try:
                if p.is_file() and p.stat().st_mtime < img_cutoff:
                    p.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
        for p in vol_dir.glob(".*.tmp*"):
            try:
                if p.is_file() and p.stat().st_mtime < tmp_cutoff:
                    p.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
    except Exception:
        pass


def fetch_volume_for_key(site: str, s3_key: str, cache_dir: Path) -> tuple[Path, str]:
    if not SCAN_KEY_RE.match(s3_key) or f"/{site}/" not in s3_key:
        raise ValueError(f"Invalid scan_key for {site}: {s3_key}")

    vol_dir = cache_dir / "volumes"
    vol_dir.mkdir(parents=True, exist_ok=True)

    fname = os.path.basename(s3_key)
    scan_time = parse_scan_time_from_key(s3_key)
    vol_path = vol_dir / f"{site}_{fname}"

    if not vol_path.exists():
        rel_key = s3_key.removeprefix("unidata-nexrad-level2/")
        url = f"{S3_BASE_URL}/{rel_key}"
        tmp_path = vol_dir / f".{site}_{fname}.{os.getpid()}.tmp"
        req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
        try:
            max_vol_bytes = 64 * 1024 * 1024
            written = 0
            with urllib.request.urlopen(req, timeout=20) as src, open(tmp_path, "wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_vol_bytes:
                        raise RuntimeError(f"NEXRAD volume exceeded {max_vol_bytes} byte safety limit")
                    dst.write(chunk)
            os.replace(tmp_path, vol_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    return vol_path, scan_time


def build_lut_rgba(np, product: str):
    """256-entry uint8 RGBA palette: index 0 = transparent, indices 1..255 = RadarScope colors."""
    key = "velocity" if product in ("velocity", "srv") else product
    stops = COLOR_STOPS[key]
    xp = np.array([s[0] for s in stops], dtype=np.float32)
    t = np.linspace(0.0, 1.0, 255, dtype=np.float32)
    lut = np.zeros((256, 4), dtype=np.uint8)
    for ch in range(3):
        fp = np.array([s[1][ch] for s in stops], dtype=np.float32)
        lut[1:, ch] = np.clip(np.rint(np.interp(t, xp, fp)), 0, 255).astype(np.uint8)
    if product == "reflectivity":
        # Keep light 5-18 dBZ mist/clutter clean & semi-transparent; make heavy rain & storm cores vivid
        alpha_xp = np.array([0.0, 0.18, 0.30, 0.42, 0.72, 1.0], dtype=np.float32)
        alpha_fp = np.array([150.0, 165.0, 215.0, 245.0, 255.0, 255.0], dtype=np.float32)
        lut[1:, 3] = np.clip(np.rint(np.interp(t, alpha_xp, alpha_fp)), 0, 255).astype(np.uint8)
    else:
        lut[1:, 3] = 245
    return lut


def discover_tilts_for_field(np, radar, field_name: str) -> list[dict]:
    if field_name not in radar.fields:
        return []
    tilts = []
    seen_angles = []
    for sw in range(radar.nsweeps):
        ang = float(radar.fixed_angle["data"][sw])
        sl = radar.get_slice(sw)
        data = radar.fields[field_name]["data"][sl]
        valid_count = int(data.count()) if np.ma.isMaskedArray(data) else int(np.isfinite(data).sum())
        if valid_count < 40:
            continue
        dup_idx = next((i for i, a in enumerate(seen_angles) if abs(a - ang) < 0.15), None)
        if dup_idx is not None:
            if valid_count > tilts[dup_idx]["valid_count"]:
                tilts[dup_idx] = {
                    "sweep_index": sw,
                    "angle_deg": round(ang, 1),
                    "valid_count": valid_count,
                }
        else:
            seen_angles.append(ang)
            tilts.append({
                "sweep_index": sw,
                "angle_deg": round(ang, 1),
                "valid_count": valid_count,
            })
        if len(tilts) >= 14:
            break

    return [
        {
            "tilt": i + 1,
            "sweep_index": t["sweep_index"],
            "angle_deg": t["angle_deg"],
            "label": f"Tilt {i + 1} ({t['angle_deg']:.1f}°)",
        }
        for i, t in enumerate(tilts)
    ]


def compute_qvp_and_melting_layer(np, radar, site: str, scan_time: str, frz_km: float, shm_root: Path) -> dict:
    """
    Quasi-Vertical Profile (QVP) & Bright-Band Melting-Layer Descent Tracker (Ryzhkov et al. 2016 JTECH).
    Computes 360° azimuthal-median vertical profiles of Z (dBZ), ZDR (dB), and CC (rho_hv) from high-elevation
    dual-pol surveillance sweeps (preferring 6°-20° within 5-75 km range, falling back to 2.4°-6° on shallow VCPs),
    detects the stratiform/mixed-phase melting layer (colocated CC dip + Z/ZDR bright-band peak), and tracks
    real-time melting-layer descent rate (m/hr & ft/hr) across rolling site history.
    """
    site_alt_km = float(radar.altitude["data"][0]) / 1000.0 if hasattr(radar, "altitude") else 0.15
    empty_res = {
        "available": False,
        "heights_km": [],
        "z_dbz": [],
        "zdr_db": [],
        "cc": [],
        "bright_band_detected": False,
        "bright_band_km": None,
        "bright_band_agl_ft": None,
        "bright_band_cc_min": None,
        "bright_band_z_max_dbz": None,
        "descent_rate_m_hr": None,
        "descent_rate_ft_hr": None,
        "rapid_collapse": False,
        "elev_used_deg": None,
    }
    if "reflectivity" not in radar.fields or "cross_correlation_ratio" not in radar.fields:
        return empty_res

    rng_km = np.asarray(radar.range["data"], dtype=np.float32) / np.float32(1000.0)
    re_eff_km = 8495.0
    has_zdr = "differential_reflectivity" in radar.fields

    # Select candidate dual-pol surveillance sweeps (prefer 6.0°-20.0° for compact <25 km QVP cone; fallback 2.2°-6.0°)
    cand_sweeps: list[tuple[int, int, float]] = []
    for sw in range(radar.nsweeps):
        elev_deg = float(radar.fixed_angle["data"][sw])
        if elev_deg < 2.2 or elev_deg > 21.0:
            continue
        sl = radar.get_slice(sw)
        z_r = radar.fields["reflectivity"]["data"][sl]
        c_r = radar.fields["cross_correlation_ratio"]["data"][sl]
        z_a = z_r.filled(np.nan) if np.ma.isMaskedArray(z_r) else np.asarray(z_r, dtype=np.float32)
        c_a = c_r.filled(np.nan) if np.ma.isMaskedArray(c_r) else np.asarray(c_r, dtype=np.float32)
        if z_a.shape != c_a.shape:
            continue
        valid_gates = int(np.sum(np.isfinite(z_a) & np.isfinite(c_a) & (z_a >= 5.0)))
        if valid_gates < 180:
            continue
        tier = 0 if elev_deg >= 6.0 else 1
        cand_sweeps.append((tier, -valid_gates, elev_deg, sw))

    if not cand_sweeps:
        return empty_res

    cand_sweeps.sort()
    # Combine up to 3 top distinct-elevation sweeps onto uniform 100 m vertical bins (0.20 .. 8.00 km MSL)
    h_bins = np.round(np.arange(0.20, 8.05, 0.10), 2)
    n_bins = len(h_bins)
    bin_z: list[list[float]] = [[] for _ in range(n_bins)]
    bin_zdr: list[list[float]] = [[] for _ in range(n_bins)]
    bin_cc: list[list[float]] = [[] for _ in range(n_bins)]
    used_elevs: list[float] = []

    for _tier, _neg_v, elev_deg, sw in cand_sweeps:
        if any(abs(elev_deg - ue) < 0.8 for ue in used_elevs):
            continue
        used_elevs.append(round(elev_deg, 1))
        sl = radar.get_slice(sw)
        z_r = radar.fields["reflectivity"]["data"][sl]
        c_r = radar.fields["cross_correlation_ratio"]["data"][sl]
        z_a = (z_r.filled(np.nan) if np.ma.isMaskedArray(z_r) else np.asarray(z_r)).astype(np.float32)
        c_a = (c_r.filled(np.nan) if np.ma.isMaskedArray(c_r) else np.asarray(c_r)).astype(np.float32)
        zdr_a = None
        if has_zdr:
            zd_r = radar.fields["differential_reflectivity"]["data"][sl]
            zd_tmp = (zd_r.filled(np.nan) if np.ma.isMaskedArray(zd_r) else np.asarray(zd_r)).astype(np.float32)
            if zd_tmp.shape == z_a.shape:
                zdr_a = zd_tmp

        sin_e = math.sin(math.radians(elev_deg))
        h_gate = np.sqrt(rng_km * rng_km + re_eff_km * re_eff_km + 2.0 * rng_km * re_eff_km * sin_e) - re_eff_km + site_alt_km
        max_rng = 85.0 if elev_deg >= 6.0 else 115.0
        gate_idxs = np.nonzero((rng_km >= 4.0) & (rng_km <= max_rng) & (h_gate >= 0.20) & (h_gate <= 8.00))[0]
        min_az_valid = max(36, int(0.18 * z_a.shape[0]))
        for gi in gate_idxs:
            bi = int(round((float(h_gate[gi]) - 0.20) / 0.10))
            if bi < 0 or bi >= n_bins:
                continue
            z_col = z_a[:, gi]
            c_col = c_a[:, gi]
            met = np.isfinite(z_col) & np.isfinite(c_col) & (z_col >= 5.0) & (c_col >= 0.60) & (c_col <= 1.05)
            if int(np.sum(met)) < min_az_valid:
                continue
            bin_z[bi].append(float(np.median(z_col[met])))
            bin_cc[bi].append(float(np.median(np.clip(c_col[met], 0.0, 1.0))))
            if zdr_a is not None:
                zd_col = zdr_a[:, gi]
                zd_ok = met & np.isfinite(zd_col)
                if int(np.sum(zd_ok)) >= min_az_valid:
                    bin_zdr[bi].append(float(np.median(zd_col[zd_ok])))
        if len(used_elevs) >= 3:
            break

    q_h: list[float] = []
    q_z: list[float] = []
    q_zdr: list[float | None] = []
    q_cc: list[float] = []
    for bi in range(n_bins):
        if not bin_z[bi] or not bin_cc[bi]:
            continue
        q_h.append(round(float(h_bins[bi]), 2))
        q_z.append(round(float(np.median(bin_z[bi])), 2))
        q_cc.append(round(float(np.median(bin_cc[bi])), 4))
        q_zdr.append(round(float(np.median(bin_zdr[bi])), 2) if bin_zdr[bi] else None)

    if len(q_h) < 5:
        return empty_res

    # Bright-band detection within plausible thermodynamic window [max(0.25, frz_km - 1.5), frz_km + 1.0]
    bb_lo = max(0.25, frz_km - 1.5)
    bb_hi = max(bb_lo + 0.6, frz_km + 1.0)
    h_arr = np.array(q_h, dtype=np.float64)
    z_arr = np.array(q_z, dtype=np.float64)
    cc_arr = np.array(q_cc, dtype=np.float64)
    win_idx = np.nonzero((h_arr >= bb_lo) & (h_arr <= bb_hi) & (z_arr >= 15.0))[0]

    bb_detected = False
    bb_km: float | None = None
    bb_agl_ft: int | None = None
    bb_cc_min: float | None = None
    bb_z_max: float | None = None

    if len(win_idx) >= 3:
        best_i = int(win_idx[int(np.argmin(cc_arr[win_idx]))])
        c_min = float(cc_arr[best_i])
        # Compare against pure-rain / pure-ice ambient CC outside ±0.35 km of candidate bright band
        outside = np.abs(h_arr - h_arr[best_i]) >= 0.35
        ambient_cc = float(np.percentile(cc_arr[outside], 75)) if int(np.sum(outside)) >= 2 else 0.985
        near = np.abs(h_arr - h_arr[best_i]) <= 0.30
        z_peak = float(np.max(z_arr[near]))
        zdr_vals_near = [q_zdr[k] for k in range(len(q_h)) if near[k] and q_zdr[k] is not None]
        zdr_peak = max(zdr_vals_near) if zdr_vals_near else 0.8
        if 0.84 <= c_min <= 0.972 and (ambient_cc - c_min) >= 0.012 and z_peak >= 16.0 and zdr_peak >= 0.45:
            bb_detected = True
            bb_km = round(float(h_arr[best_i]), 2)
            bb_agl_ft = max(0, int(round((bb_km - site_alt_km) * 3280.84)))
            bb_cc_min = round(c_min, 3)
            bb_z_max = round(z_peak, 1)

    # Rolling 12-scan QVP bright-band descent history per site (private 0700 shm_root)
    descent_m_hr: float | None = None
    descent_ft_hr: int | None = None
    rapid_collapse = False
    hist_path = shm_root / f"qvp_{site}_history.json"
    history_out: list[dict] = []
    try:
        prev_hist = json.loads(hist_path.read_text()) if hist_path.exists() else []
        if not isinstance(prev_hist, list):
            prev_hist = []
    except Exception:
        prev_hist = []

    if bb_detected and bb_km is not None:
        try:
            cur_dt = datetime.fromisoformat(scan_time.replace("Z", "+00:00"))
            cur_ep = cur_dt.timestamp()
            valid_prev = [
                e for e in prev_hist
                if isinstance(e, dict)
                and isinstance(e.get("ep"), (int, float))
                and isinstance(e.get("bb_km"), (int, float))
            ]
            newest_ep = max([cur_ep] + [float(e["ep"]) for e in valid_prev])
            cleaned = [
                e for e in valid_prev
                if abs(cur_ep - float(e["ep"])) > 1.0 and (newest_ep - float(e["ep"])) <= 10800
            ]
            if (newest_ep - cur_ep) <= 10800:
                cleaned.append({"scan_time": scan_time, "ep": cur_ep, "bb_km": bb_km, "agl_ft": bb_agl_ft})
            cleaned.sort(key=lambda x: float(x["ep"]))
            cleaned = cleaned[-16:]
            _atomic_write_text(hist_path, json.dumps(cleaned, allow_nan=False))
            past_for_scan = [e for e in cleaned if float(e["ep"]) <= cur_ep + 1.0][-12:]
            history_out = [{"scan_time": e["scan_time"], "bb_km": e["bb_km"], "agl_ft": e.get("agl_ft")} for e in past_for_scan]
            # Fit causal linear slope strictly across scans <= current scan_time spanning >= 10 minutes
            if len(past_for_scan) >= 2 and (float(past_for_scan[-1]["ep"]) - float(past_for_scan[0]["ep"])) >= 600.0:
                t_hrs = np.array([(float(e["ep"]) - float(past_for_scan[0]["ep"])) / 3600.0 for e in past_for_scan], dtype=np.float64)
                y_m = np.array([float(e["bb_km"]) * 1000.0 for e in past_for_scan], dtype=np.float64)
                t_mean = float(np.mean(t_hrs))
                denom = float(np.sum((t_hrs - t_mean) ** 2))
                if denom > 1e-5:
                    slope_m_hr = float(np.sum((t_hrs - t_mean) * (y_m - float(np.mean(y_m)))) / denom)
                    descent_m_hr = round(slope_m_hr, 0)
                    descent_ft_hr = int(round(slope_m_hr * 3.28084))
                    rapid_collapse = slope_m_hr <= -250.0
        except Exception:
            pass
    elif prev_hist:
        history_out = [{"scan_time": e.get("scan_time"), "bb_km": e.get("bb_km"), "agl_ft": e.get("agl_ft")} for e in prev_hist[-6:] if isinstance(e, dict)]

    return {
        "available": True,
        "heights_km": q_h,
        "z_dbz": q_z,
        "zdr_db": q_zdr,
        "cc": q_cc,
        "bright_band_detected": bb_detected,
        "bright_band_km": bb_km,
        "bright_band_agl_ft": bb_agl_ft,
        "bright_band_cc_min": bb_cc_min,
        "bright_band_z_max_dbz": bb_z_max,
        "descent_rate_m_hr": descent_m_hr,
        "descent_rate_ft_hr": descent_ft_hr,
        "rapid_collapse": rapid_collapse,
        "elev_used_deg": used_elevs[0] if used_elevs else None,
        "history": history_out,
    }


def compute_volumetric_zdr_column(
    np,
    radar,
    base_sw: int,
    frz_km: float,
    tw_m10_km: float = -1.0,
    qvp_bb_km: float | None = None,
    meta_out: dict | None = None,
):
    """
    Zero-download 3D ZDR Column Depth (km above live 0°C wet-bulb / QVP bright-band top; Snyder et al. 2015; Kuster et al. 2019).
    Anchors column base to live QVP bright-band top (if active) or 0°C wet-bulb height `frz_km`, tracks supercooled liquid
    penetration through the 0°C to -10°C wet-bulb hail-growth layer (`tw_m10_km`), suppresses upper anvil crystal noise
    above `tw_m10_km + 3.5 km`, and projects maximum depth above 0°C onto the lowest sweep grid.
    """
    eff_tw0_km = max(0.0, float(qvp_bb_km) + 0.20) if (qvp_bb_km is not None and qvp_bb_km > 0.2) else max(0.0, float(frz_km))
    eff_tw_m10_km = float(tw_m10_km) if tw_m10_km > eff_tw0_km + 0.3 else (eff_tw0_km + 1.65)
    frz_km = eff_tw0_km
    sl0 = radar.get_slice(base_sw)
    az0 = np.asarray(radar.azimuth["data"][sl0], dtype=np.float32)
    rng_m = np.asarray(radar.range["data"], dtype=np.float32)
    rng_km = rng_m / np.float32(1000.0)
    site_alt_km = float(radar.altitude["data"][0]) / 1000.0 if hasattr(radar, "altitude") else 0.15
    re_eff_km = 8495.0  # 4/3 effective Earth radius (km)

    has_z = "reflectivity" in radar.fields
    has_zdr = "differential_reflectivity" in radar.fields
    has_cc = "cross_correlation_ratio" in radar.fields
    if not (has_z and has_zdr):
        return az0, rng_m, np.full((len(az0), len(rng_m)), np.nan, dtype=np.float32)

    order0 = np.argsort(az0)
    az0_sorted = az0[order0]
    n_rays0 = len(az0_sorted)
    az0_ext = np.empty(n_rays0 + 2, dtype=np.float32)
    az0_ext[0] = az0_sorted[-1] - np.float32(360.0)
    az0_ext[1:-1] = az0_sorted
    az0_ext[-1] = az0_sorted[0] + np.float32(360.0)
    max_h_sorted = np.zeros((n_rays0, len(rng_m)), dtype=np.float32)
    min_h_sorted = np.full((n_rays0, len(rng_m)), np.float32(99.0), dtype=np.float32)
    tilt_hits_sorted = np.zeros((n_rays0, len(rng_m)), dtype=np.uint8)

    # Estimate per-volume ZDR calibration bias from light stratiform rain (20<=Z<=28 dBZ, CC>=0.98, below frz-0.5 km)
    # where intrinsic S-band rain ZDR ≈ +0.25 dB (Ryzhkov et al. 2005 / Snyder et al. 2015).
    zdr_bias_db = 0.0
    try:
        z0_raw = radar.fields["reflectivity"]["data"][sl0]
        zdr0_raw = radar.fields["differential_reflectivity"]["data"][sl0]
        z0_a = z0_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(z0_raw) else np.asarray(z0_raw, dtype=np.float32)
        zdr0_a = zdr0_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(zdr0_raw) else np.asarray(zdr0_raw, dtype=np.float32)
        e0_deg = float(radar.fixed_angle["data"][base_sw])
        h0_km = (np.sqrt(rng_km * rng_km + re_eff_km * re_eff_km + 2.0 * rng_km * re_eff_km * math.sin(math.radians(e0_deg))) - re_eff_km + site_alt_km)
        lr_mask = np.isfinite(z0_a) & np.isfinite(zdr0_a) & (z0_a >= 20.0) & (z0_a <= 28.0) & (h0_km[None, :] < max(0.5, frz_km - 0.5))
        if has_cc:
            cc0_raw = radar.fields["cross_correlation_ratio"]["data"][sl0]
            cc0_a = cc0_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(cc0_raw) else np.asarray(cc0_raw, dtype=np.float32)
            if cc0_a.shape == lr_mask.shape:
                lr_mask &= np.isfinite(cc0_a) & (cc0_a >= 0.98)
        if int(np.sum(lr_mask)) >= 120:
            est_bias = float(np.nanmedian(zdr0_a[lr_mask])) - 0.25
            if abs(est_bias) <= 1.2:
                zdr_bias_db = est_bias
    except Exception:
        zdr_bias_db = 0.0

    from scipy.ndimage import uniform_filter1d

    # Deduplicate SAILS / MRLE repeated elevation cuts (e.g. multiple 0.5° sweeps per volume)
    # so detached far-range echoes never double-count `tilt_hits_sorted >= 2`!
    seen_elevs: set[float] = set()
    for sw in range(radar.nsweeps):
        elev_deg = float(radar.fixed_angle["data"][sw])
        if elev_deg < 0.3 or elev_deg > 22.0:
            continue
        elev_key = round(elev_deg, 1)
        if elev_key in seen_elevs:
            continue
        sl = radar.get_slice(sw)
        z_raw = radar.fields["reflectivity"]["data"][sl]
        zdr_raw = radar.fields["differential_reflectivity"]["data"][sl]
        z_arr = z_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(z_raw) else np.asarray(z_raw, dtype=np.float32)
        zdr_arr = zdr_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(zdr_raw) else np.asarray(zdr_raw, dtype=np.float32)
        if z_arr.shape != zdr_arr.shape:
            continue
        if int(np.sum(np.isfinite(z_arr) & np.isfinite(zdr_arr))) < 50:
            continue
        seen_elevs.add(elev_key)

        # 5-gate radial ZDR smoothing (Snyder et al. 2015) + per-volume ZDR bias correction
        zdr_cal = zdr_arr - np.float32(zdr_bias_db)
        valid_zdr = np.isfinite(zdr_cal)
        zdr_num = uniform_filter1d(np.where(valid_zdr, zdr_cal, 0.0).astype(np.float32), size=5, axis=1, mode="nearest")
        zdr_den = uniform_filter1d(valid_zdr.astype(np.float32), size=5, axis=1, mode="nearest")
        zdr_sm = np.where(zdr_den >= 0.4, zdr_num / np.maximum(zdr_den, 1e-4), np.nan)

        hit = np.isfinite(z_arr) & np.isfinite(zdr_sm) & (z_arr >= 30.0) & (zdr_sm >= 1.0)
        if has_cc:
            cc_raw = radar.fields["cross_correlation_ratio"]["data"][sl]
            cc_arr = cc_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(cc_raw) else np.asarray(cc_raw, dtype=np.float32)
            if cc_arr.shape == hit.shape:
                # Tighter CC >= 0.85 suppresses stratiform melting-layer bright-band contamination (Snyder et al. 2015)
                hit &= np.isfinite(cc_arr) & (cc_arr >= 0.85)
        if not np.any(hit):
            continue

        # 4/3 Earth radius beam altitude (km MSL) for each gate at this elevation angle
        sin_e = math.sin(math.radians(elev_deg))
        cos_e = max(math.cos(math.radians(elev_deg)), 0.5)
        h_km = (np.sqrt(rng_km * rng_km + re_eff_km * re_eff_km + 2.0 * rng_km * re_eff_km * sin_e) - re_eff_km + site_alt_km).astype(np.float32)
        # Require >= 0.40 km above live 0°C Tw / QVP bright-band top to eliminate melting-layer false columns
        above_frz = h_km >= (frz_km + 0.40)
        if not np.any(above_frz):
            continue
        hit &= above_frz[None, :]
        # Upper-tropospheric ice-crystal / anvil suppression above -10°C Tw + 3.5 km unless high-Z/high-CC updraft core
        high_anvil = h_km > (eff_tw_m10_km + 3.5)
        if np.any(high_anvil):
            strong_core = z_arr >= 38.0
            if has_cc and cc_arr.shape == hit.shape:
                strong_core &= cc_arr >= 0.91
            hit &= (~high_anvil[None, :]) | strong_core
        if not np.any(hit):
            continue

        # Reject isolated 1-2 gate far-range AP speckles (require >= 3 hits in 3x3 circular azimuth x range neighborhood)
        h_u8 = hit.astype(np.uint8)
        n_az_s, n_rng_s = h_u8.shape
        nbr = np.zeros_like(h_u8)
        for dr_off in (-1, 0, 1):
            shifted_az = np.roll(h_u8, dr_off, axis=0)
            nbr += shifted_az
            if n_rng_s > 1:
                nbr[:, 1:] += shifted_az[:, :-1]
                nbr[:, :-1] += shifted_az[:, 1:]
        hit &= nbr >= 3
        if not np.any(hit):
            continue

        # Map this tilt's azimuths (true circular nearest-azimuth lookup, zero half-radial/wraparound bias)
        # & true ground range (accounting for first-gate offset r0) onto sorted base sweep
        az_sw = np.asarray(radar.azimuth["data"][sl], dtype=np.float32)
        hit_rays, hit_gates = np.nonzero(hit)
        if len(hit_rays) == 0:
            continue
        r0 = float(rng_m[0])
        dr = float(rng_m[1] - rng_m[0]) if len(rng_m) > 1 else 250.0
        target_r_idx = np.clip(np.rint((rng_m[hit_gates] * cos_e - r0) / max(dr, 1.0)).astype(np.int32), 0, len(rng_m) - 1)
        az_q = az_sw[hit_rays]
        r_idx = np.searchsorted(az0_ext, az_q)
        l_idx = np.clip(r_idx - 1, 0, n_rays0 + 1)
        r_idx = np.clip(r_idx, 0, n_rays0 + 1)
        use_r = (az0_ext[r_idx] - az_q) < (az_q - az0_ext[l_idx])
        idx_az = (np.where(use_r, r_idx, l_idx) - 1) % n_rays0
        vals_h = h_km[hit_gates]
        np.maximum.at(max_h_sorted, (idx_az, target_r_idx), vals_h)
        np.minimum.at(min_h_sorted, (idx_az, target_r_idx), vals_h)
        # Count distinct elevation hits for vertical continuity check
        tilt_hit_mask = np.zeros((n_rays0, len(rng_m)), dtype=np.uint8)
        tilt_hit_mask[idx_az, target_r_idx] = 1
        # Fill 0.5° Super-Res adjacent radial when projecting 1.0° (360-ray) elevated tilts into 720-ray base sweep
        # (eliminates the 50% radial pinstripe NaN comb artifacts!)
        if len(az_sw) < int(n_rays0 * 0.75):
            np.maximum.at(max_h_sorted, ((idx_az - 1) % n_rays0, target_r_idx), vals_h)
            np.maximum.at(max_h_sorted, ((idx_az + 1) % n_rays0, target_r_idx), vals_h)
            np.minimum.at(min_h_sorted, ((idx_az - 1) % n_rays0, target_r_idx), vals_h)
            np.minimum.at(min_h_sorted, ((idx_az + 1) % n_rays0, target_r_idx), vals_h)
            tilt_hit_mask[(idx_az - 1) % n_rays0, target_r_idx] = 1
            tilt_hit_mask[(idx_az + 1) % n_rays0, target_r_idx] = 1
        tilt_hits_sorted += tilt_hit_mask

    # Enforce vertical continuity (Snyder et al. 2015): either confirmed across >= 2 tilts OR rooted inside 0°C..-10°C Tw layer
    vert_ok = (tilt_hits_sorted >= 2) | (min_h_sorted <= np.float32(min(frz_km + 1.6, eff_tw_m10_km + 0.3)))
    depth_sorted = np.where((max_h_sorted > frz_km) & vert_ok, np.clip(max_h_sorted - np.float32(frz_km), 0.0, 5.5), np.nan)
    above_m10_sorted = np.where((max_h_sorted > eff_tw_m10_km) & vert_ok, np.clip(max_h_sorted - np.float32(eff_tw_m10_km), 0.0, 4.5), np.nan)
    if isinstance(meta_out, dict):
        fin_d = np.isfinite(depth_sorted)
        fin_m10 = np.isfinite(above_m10_sorted)
        meta_out["tw0_km"] = round(float(eff_tw0_km), 2)
        meta_out["tw_minus10_km"] = round(float(eff_tw_m10_km), 2)
        meta_out["zdr_bias_db"] = round(float(zdr_bias_db), 2)
        meta_out["max_depth_km"] = round(float(np.nanmax(depth_sorted)), 2) if np.any(fin_d) else 0.0
        meta_out["max_above_minus10_km"] = round(float(np.nanmax(above_m10_sorted)), 2) if np.any(fin_m10) else 0.0
        meta_out["active_updraft_gates"] = int(np.sum(fin_d))
    # Restore original base_sw ray ordering
    inv_order = np.empty_like(order0)
    inv_order[order0] = np.arange(n_rays0)
    return az0, rng_m, depth_sorted[inv_order]


def compute_smoothed_kdp(np, radar, sw: int):
    """Computes S-band Specific Differential Phase KDP (deg/km) via 360° unwrap + 11-gate median + least-squares radial slope."""
    from scipy.ndimage import median_filter

    sl = radar.get_slice(sw)
    az = np.asarray(radar.azimuth["data"][sl], dtype=np.float32)
    rng = np.asarray(radar.range["data"], dtype=np.float32)
    if "differential_phase" not in radar.fields:
        return az, rng, np.full((len(az), len(rng)), np.nan, dtype=np.float32)
    phi_raw = radar.fields["differential_phase"]["data"][sl]
    phi_arr = phi_raw.filled(np.nan).astype(np.float64) if np.ma.isMaskedArray(phi_raw) else np.asarray(phi_raw, dtype=np.float64)
    z_arr = None
    if "reflectivity" in radar.fields:
        z_raw = radar.fields["reflectivity"]["data"][sl]
        z_arr = z_raw.filled(np.nan).astype(np.float64) if np.ma.isMaskedArray(z_raw) else np.asarray(z_raw, dtype=np.float64)
    cc_arr = None
    if "cross_correlation_ratio" in radar.fields:
        cc_raw = radar.fields["cross_correlation_ratio"]["data"][sl]
        cc_arr = cc_raw.filled(np.nan).astype(np.float64) if np.ma.isMaskedArray(cc_raw) else np.asarray(cc_raw, dtype=np.float64)

    dr_km = float(rng[1] - rng[0]) / 1000.0 if len(rng) > 1 else 0.25
    dr_km = max(0.05, dr_km)
    # Use a 9-gate (~2.25 km) centered linear regression slope for noise-robust S-band KDP (0.5 * dPhiDP/dr)
    win = 9
    half = win // 2
    x_k = np.arange(-half, half + 1, dtype=np.float64) * dr_km
    kdp_out = np.full(phi_arr.shape, np.nan, dtype=np.float32)

    valid_met = np.isfinite(phi_arr)
    if z_arr is not None and z_arr.shape == phi_arr.shape:
        valid_met &= np.isfinite(z_arr) & (z_arr >= 20.0)
    if cc_arr is not None and cc_arr.shape == phi_arr.shape:
        # Relax CC to >= 0.70 inside intense >= 42 dBZ cores so giant wet hail retains valid KDP!
        if z_arr is not None and z_arr.shape == phi_arr.shape:
            valid_met &= np.isfinite(cc_arr) & ((cc_arr >= 0.85) | ((z_arr >= 42.0) & (cc_arr >= 0.70)))
        else:
            valid_met &= np.isfinite(cc_arr) & (cc_arr >= 0.85)

    # Unwrap and median-filter each contiguous echo segment independently (never bridging clear-air gaps!)
    full_phi = np.full(phi_arr.shape, np.nan, dtype=np.float64)
    for ri in range(phi_arr.shape[0]):
        idx_m = np.nonzero(valid_met[ri])[0]
        if len(idx_m) < 7:
            continue
        # Split only across gaps > half so two independently unwrapped PhiDP segments can never share a 9-gate OLS window
        splits = np.where(np.diff(idx_m) > half)[0] + 1
        for seg_idx in np.split(idx_m, splits):
            if len(seg_idx) < 5:
                continue
            p_unw = np.rad2deg(np.unwrap(np.deg2rad(phi_arr[ri, seg_idx])))
            p_med = median_filter(p_unw, size=min(11, len(seg_idx)), mode="nearest")
            full_phi[ri, seg_idx] = p_med

    # Fully vectorized 9-gate masked OLS linear regression (~15 ms vs 5-10s Python loop!)
    if phi_arr.shape[1] >= win:
        w_view = np.lib.stride_tricks.sliding_window_view(full_phi, window_shape=win, axis=1)
        fin = np.isfinite(w_view)
        cnt = np.sum(fin, axis=-1)
        x_b = x_k[None, None, :]
        x_m = np.where(fin, x_b, 0.0)
        y_m = np.where(fin, w_view, 0.0)
        cnt_f = np.maximum(cnt.astype(np.float64), 1.0)
        xm = np.sum(x_m, axis=-1) / cnt_f
        ym = np.sum(y_m, axis=-1) / cnt_f
        dx = np.where(fin, x_b - xm[:, :, None], 0.0)
        dy = np.where(fin, w_view - ym[:, :, None], 0.0)
        den = np.sum(dx * dx, axis=-1)
        num = np.sum(dx * dy, axis=-1)
        slope = np.where((cnt >= 5) & (den > 1e-4), num / np.maximum(den, 1e-4), np.nan)
        kdp_mid = 0.5 * slope
        kdp_valid = np.where(
            np.isfinite(kdp_mid) & (kdp_mid >= -1.0) & (kdp_mid <= 10.0) & valid_met[:, half : phi_arr.shape[1] - half],
            kdp_mid,
            np.nan,
        )
        kdp_out[:, half : phi_arr.shape[1] - half] = kdp_valid.astype(np.float32)
    return az, rng, kdp_out


def detect_tornado_debris_signatures(np, radar, sw: int, frz_km: float = 3.5) -> list[dict]:
    """
    Automated Quantitative Tornado Debris Signature (TDS) Verifier (Ryzhkov et al. 2005; Van Den Broeke 2015):
    Flags colocated low-level debris lofting strictly BELOW the melting layer (h < frz_km - 0.5 km, frz_km >= 1.0):
      - Z >= 38 dBZ, CC <= 0.72 (and >= 0.15), optional ZDR <= 0.8 dB
      - >= 4 contiguous gates inside a 3x3 neighborhood (eliminates 1-2 gate tower/bird/range-fold speckles)
    Automatically resolves split-cut Doppler sweeps (such as SRV) to their paired surveillance cut!
    """
    if "reflectivity" not in radar.fields or "cross_correlation_ratio" not in radar.fields:
        return []
    if frz_km < 1.0:
        return []
    try:
        elev_deg = float(radar.fixed_angle["data"][sw])
        if elev_deg > 3.5:
            return []
        eval_sw = sw
        sl = radar.get_slice(eval_sw)
        z_raw = radar.fields["reflectivity"]["data"][sl]
        cc_raw = radar.fields["cross_correlation_ratio"]["data"][sl]
        z_a = z_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(z_raw) else np.asarray(z_raw, dtype=np.float32)
        cc_a = cc_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(cc_raw) else np.asarray(cc_raw, dtype=np.float32)
        # On split-cut Doppler sweeps (SRV / Base Velocity), reflectivity & CC are masked -> resolve closest-in-time paired surveillance sweep
        if z_a.shape != cc_a.shape or int(np.sum(np.isfinite(z_a) & np.isfinite(cc_a))) < 50:
            found_pair = None
            best_score = (99.0, 9999)
            for cand_sw in range(radar.nsweeps):
                c_elev = float(radar.fixed_angle["data"][cand_sw])
                de = abs(c_elev - elev_deg)
                if de > 0.25:
                    continue
                score = (round(de, 2), abs(cand_sw - sw))
                if score >= best_score:
                    continue
                c_sl = radar.get_slice(cand_sw)
                cz_r = radar.fields["reflectivity"]["data"][c_sl]
                ccc_r = radar.fields["cross_correlation_ratio"]["data"][c_sl]
                cz = cz_r.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(cz_r) else np.asarray(cz_r, dtype=np.float32)
                ccc = ccc_r.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(ccc_r) else np.asarray(ccc_r, dtype=np.float32)
                if cz.shape == ccc.shape and int(np.sum(np.isfinite(cz) & np.isfinite(ccc))) >= 50:
                    best_score = score
                    found_pair = (cand_sw, c_sl, c_elev, cz, ccc)
            if found_pair is None:
                return []
            eval_sw, sl, elev_deg, z_a, cc_a = found_pair

        az = np.asarray(radar.azimuth["data"][sl], dtype=np.float32)
        rng_m = np.asarray(radar.range["data"], dtype=np.float32)
        rng_km = rng_m / np.float32(1000.0)
        site_alt_km = float(radar.altitude["data"][0]) / 1000.0 if hasattr(radar, "altitude") else 0.15
        rlat = float(radar.latitude["data"][0])
        rlon = float(radar.longitude["data"][0])
        h_km = np.sqrt(rng_km * rng_km + 8495.0 ** 2 + 2.0 * rng_km * 8495.0 * math.sin(math.radians(elev_deg))) - 8495.0 + site_alt_km

        # Strictly below melting layer (0.5 km safety buffer, no artificial 0.8 km floor!) and outside 5 km clutter cone
        geom_ok = (rng_km >= 5.0) & (rng_km <= 140.0) & (h_km < (frz_km - 0.5))
        cand = geom_ok[None, :] & np.isfinite(z_a) & np.isfinite(cc_a) & (z_a >= 38.0) & (cc_a >= 0.15) & (cc_a <= 0.72)
        if "differential_reflectivity" in radar.fields:
            zdr_raw = radar.fields["differential_reflectivity"]["data"][sl]
            zdr_a = zdr_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(zdr_raw) else np.asarray(zdr_raw, dtype=np.float32)
            if zdr_a.shape == cand.shape:
                cand &= (~np.isfinite(zdr_a)) | (zdr_a <= 0.8)
        if not np.any(cand):
            return []
        c_u8 = cand.astype(np.uint8)
        nbr = np.zeros_like(c_u8)
        for dr_off in (-1, 0, 1):
            sh = np.roll(c_u8, dr_off, axis=0)
            nbr += sh
            if c_u8.shape[1] > 1:
                nbr[:, 1:] += sh[:, :-1]
                nbr[:, :-1] += sh[:, 1:]
        cand &= nbr >= 4
        if not np.any(cand):
            return []

        ry, rx = np.nonzero(cand)
        order = np.argsort(cc_a[ry, rx])  # Lowest CC (strongest debris ball) first
        out: list[dict] = []
        cos_rlat = math.cos(math.radians(rlat))
        for idx in order[:5000]:
            r_i, g_i = int(ry[idx]), int(rx[idx])
            az_rad = math.radians(float(az[r_i]))
            rk = float(rng_km[g_i])
            dlat = (rk * math.cos(az_rad)) / 111.32
            dlon = (rk * math.sin(az_rad)) / (111.32 * max(cos_rlat, 0.3))
            la, lo = rlat + dlat, rlon + dlon
            if any(abs(la - h["lat"]) < 0.06 and abs(lo - h["lon"]) < 0.07 for h in out):
                continue
            out.append({
                "lat": round(la, 4),
                "lon": round(lo, 4),
                "min_cc": round(float(cc_a[r_i, g_i]), 2),
                "max_dbz": round(float(z_a[r_i, g_i]), 1),
                "height_km": round(float(h_km[g_i]), 2),
            })
            if len(out) >= 5:
                break
        return out
    except Exception:
        return []


def compute_specific_attenuation_qpe(np, pyart, radar, sw: int, frz_km: float = 3.5):
    """
    Zero-download Hail-Immune Specific Attenuation R(A) QPE (Ryzhkov et al. 2014 / NOAA NSSL).
    Properly subtracts per-ray NEXRAD system PhiDP baseline + unfolds 360° wrap + applies CC/Z GateFilter,
    passes explicit S-band ZPHI coefficients (a_coef=0.02, beta=0.64884) and freezing level in METERS,
    and unpacks index 0 (`spec_at`, dB/km) into `est_rain_rate_a(alpha=4120, beta=1.03)` (`in/hr`).
    """
    sl = radar.get_slice(sw)
    az = np.asarray(radar.azimuth["data"][sl], dtype=np.float32)
    rng = np.asarray(radar.range["data"], dtype=np.float32)
    z_raw = radar.fields["reflectivity"]["data"][sl]
    z_vals = z_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(z_raw) else np.asarray(z_raw, dtype=np.float32)

    cc_vals = None
    if "cross_correlation_ratio" in radar.fields:
        cc_sl = radar.fields["cross_correlation_ratio"]["data"][sl]
        cc_tmp = cc_sl.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(cc_sl) else np.asarray(cc_sl, dtype=np.float32)
        if cc_tmp.shape == z_vals.shape and int(np.sum(np.isfinite(cc_tmp))) > 0:
            cc_vals = cc_tmp

    # Hail-capped NWS convective Z-R fallback (53 dBZ cap prevents giant hail from producing fake 10+ in/hr;
    # excludes low-CC ground/biological/tower clutter unless Z >= 45 dBZ giant hail core)
    def _fallback_zr():
        zc = np.minimum(z_vals, np.float32(53.0))
        met_ok = np.isfinite(zc) & (zc >= 18.0)
        if cc_vals is not None:
            met_ok &= (np.isfinite(cc_vals) & (cc_vals >= 0.85)) | (zc >= 45.0)
        z_lin = np.where(met_ok, np.power(10.0, zc / np.float32(10.0)), np.nan)
        return (np.power(z_lin / np.float32(300.0), np.float32(1.0 / 1.4)) / np.float32(25.4)).astype(np.float32)

    if (
        frz_km < 1.0
        or "differential_phase" not in radar.fields
        or cc_vals is None
        or int(np.sum(np.isfinite(z_vals) & np.isfinite(cc_vals) & (z_vals >= 30.0) & (cc_vals >= 0.90))) < 100
    ):
        return az, rng, _fallback_zr()

    try:
        from scipy.ndimage import median_filter
        sub = radar.extract_sweeps([sw])

        # Unwrap, median-smooth, & zero-baseline raw NEXRAD Level II differential_phase per ray
        phi_raw = sub.fields["differential_phase"]["data"]
        phi_arr = phi_raw.filled(np.nan).astype(np.float64) if np.ma.isMaskedArray(phi_raw) else np.asarray(phi_raw, dtype=np.float64)
        cc_raw = sub.fields["cross_correlation_ratio"]["data"]
        cc_arr = cc_raw.filled(np.nan).astype(np.float64) if np.ma.isMaskedArray(cc_raw) else np.asarray(cc_raw, dtype=np.float64)
        z_sub = sub.fields["reflectivity"]["data"]
        z_arr = z_sub.filled(np.nan).astype(np.float64) if np.ma.isMaskedArray(z_sub) else np.asarray(z_sub, dtype=np.float64)
        valid_met = np.isfinite(phi_arr) & np.isfinite(cc_arr) & np.isfinite(z_arr) & (cc_arr >= 0.90) & (z_arr >= 20.0)

        phi_clean = np.full_like(phi_arr, np.nan)
        for ri in range(phi_arr.shape[0]):
            m = valid_met[ri]
            n_m = int(np.sum(m))
            if n_m < 12:
                continue
            p_ray = phi_arr[ri, m]
            # Unwrap 360° phase wrapping, apply 11-gate running median filter to kill clutter noise spikes
            # before Py-ART's monotonic maximum.accumulate, then subtract near-range baseline
            p_unw = np.rad2deg(np.unwrap(np.deg2rad(p_ray)))
            p_med = median_filter(p_unw, size=min(11, n_m), mode="nearest")
            base = float(np.percentile(p_med[: min(15, n_m)], 15))
            delta = p_med - base
            # Ryzhkov et al. (2014) Sec. 4: rays with smoothed total Delta-PhiDP < 3.0° lack sufficient
            # path attenuation signal for ZPHI -> leave masked so they cleanly fall back to hail-capped Z-R
            far_delta = float(np.percentile(delta[-min(15, n_m) :], 85))
            if far_delta < 3.0:
                continue
            phi_clean[ri, m] = np.clip(delta, 0.0, 180.0)
        sub.add_field(
            "phidp_clean",
            {"data": np.ma.masked_invalid(phi_clean.astype(np.float32)), "units": "degrees"},
            replace_existing=True,
        )

        # Build aligned meteorological GateFilter (CC >= 0.90, Z >= 20 dBZ, valid smoothed phidp_clean)
        gf = pyart.filters.GateFilter(sub)
        gf.exclude_below("cross_correlation_ratio", 0.90)
        gf.exclude_below("reflectivity", 20.0)
        gf.exclude_invalid("reflectivity")
        gf.exclude_invalid("phidp_clean")
        if int(np.sum(gf.gate_included)) < 100:
            return az, rng, _fallback_zr()

        # Dynamic tilt-level alpha(K) per Wang et al. (2019 JTECH Eq. 10, beta=0.62) + 700 m melting-layer
        # + half-beamwidth ceiling buffer so ZPHI never integrates through the melting bright band!
        elev_deg = float(radar.fixed_angle["data"][sw])
        rng_km_a = rng / np.float32(1000.0)
        site_alt_km = float(radar.altitude["data"][0]) / 1000.0 if hasattr(radar, "altitude") else 0.15
        beam_top_km = (
            np.sqrt(rng_km_a ** 2 + 8495.0 ** 2 + 2.0 * rng_km_a * 8495.0 * math.sin(math.radians(elev_deg + 0.5)))
            - 8495.0
            + site_alt_km
        )
        below_ml = beam_top_km < (frz_km - 0.70)

        # Estimate physical S-band ZPHI alpha(K) via ZDR-Z DSD drop-size regime (Ryzhkov et al. 2014 / Wang et al. 2019):
        # At S-band, larger drops (higher ZDR ~2.2-3.0 dB at 35-45 dBZ) yield lower alpha (~0.015-0.017 dB/deg),
        # continental mixed rain (ZDR ~1.5 dB) yields ~0.020 dB/deg, and tropical small-drop warm rain (ZDR ~0.7 dB)
        # yields ~0.024-0.026 dB/deg. Strictly bounded in [0.015, 0.028] (eliminates saturation bias!).
        dyn_alpha = 0.020
        try:
            if "differential_reflectivity" in radar.fields:
                zdr_raw = radar.fields["differential_reflectivity"]["data"][sl]
                zdr_arr = zdr_raw.filled(np.nan).astype(np.float64) if np.ma.isMaskedArray(zdr_raw) else np.asarray(zdr_raw, dtype=np.float64)
                if zdr_arr.shape == z_arr.shape:
                    clean_rain = (
                        np.isfinite(z_arr)
                        & np.isfinite(cc_arr)
                        & np.isfinite(zdr_arr)
                        & (z_arr >= 35.0)
                        & (z_arr <= 45.0)
                        & (cc_arr >= 0.96)
                        & (zdr_arr >= 0.2)
                        & (zdr_arr <= 3.5)
                        & below_ml[None, :]
                    )
                    if int(np.sum(clean_rain)) >= 40:
                        med_zdr = float(np.median(zdr_arr[clean_rain]))
                        if math.isfinite(med_zdr):
                            dyn_alpha = float(np.clip(0.028 - 0.005 * med_zdr, 0.015, 0.028))
        except Exception:
            dyn_alpha = 0.020

        # Py-ART returns (spec_at, pia_dict, cor_z, spec_diff_at, pida_dict, cor_zdr):
        # Enforce 700 m melting-layer safety buffer on fzl_m, S-band Wang et al. (2019) beta=0.62 & dynamic alpha!
        fzl_m = float(max(0.3, min(6.0, frz_km - 0.70)) * 1000.0)
        spec_at, _pia, _cor_z, _sd, _pida, _cor_zdr = pyart.correct.calculate_attenuation_zphi(
            sub,
            doc=15,
            fzl=fzl_m,
            a_coef=dyn_alpha,
            beta=0.62,
            gatefilter=gf,
            refl_field="reflectivity",
            phidp_field="phidp_clean",
            temp_ref="fixed_fzl",
        )
        sub.add_field("specific_attenuation", spec_at, replace_existing=True)
        rain_dict = pyart.retrieve.est_rain_rate_a(
            sub,
            alpha=4120.0,
            beta=1.03,
            a_field="specific_attenuation",
        )
        r_raw = rain_dict["data"]
        r_mm_hr = r_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(r_raw) else np.asarray(r_raw, dtype=np.float32)
        r_in_hr = np.clip(r_mm_hr / np.float32(25.4), 0.0, 8.0)

        # Hybrid R(KDP) Hail/Mixed-Core Switch (Ryzhkov et al. 2005 / Wang et al. 2019):
        # In severe hail/mixed cores (Z >= 48 dBZ or CC < 0.90), specific attenuation suffers giant-hail resonance;
        # switch to S-band R(KDP) = 44.0 * |KDP|^0.822 (mm/hr -> in/hr) where KDP >= 0.3 deg/km!
        _, _, kdp_vals = compute_smoothed_kdp(np, radar, sw)
        r_kdp_in = np.where(
            np.isfinite(kdp_vals) & (kdp_vals >= 0.30),
            np.clip((44.0 * np.power(np.maximum(kdp_vals, 0.0), 0.822)) / 25.4, 0.0, 8.0),
            np.nan,
        ).astype(np.float32)

        zr_fb = _fallback_zr()
        r_safe = np.where(
            (z_vals < 35.0) & np.isfinite(zr_fb),
            np.minimum(r_in_hr, np.maximum(zr_fb * np.float32(2.5), np.float32(0.35))),
            r_in_hr,
        )
        hail_core = np.isfinite(z_vals) & ((z_vals >= 48.0) | (np.isfinite(cc_vals) & (cc_vals < 0.90) & (z_vals >= 40.0)))
        use_kdp = hail_core & np.isfinite(r_kdp_in) & below_ml[None, :]
        use_ra = (~use_kdp) & below_ml[None, :] & np.isfinite(r_safe) & (r_safe >= 0.05) & np.isfinite(z_vals) & (z_vals >= 25.0) & np.isfinite(cc_vals) & (cc_vals >= 0.88)
        out = np.where(use_kdp, r_kdp_in, np.where(use_ra, r_safe, zr_fb))
        return az, rng, out.astype(np.float32)
    except Exception:
        return az, rng, _fallback_zr()


def render_sweep_png(
    np,
    Image,
    pyart,
    radar,
    product: str,
    tilt_info: dict,
    out_png: Path,
    img_size: int = 2048,
    frz_km: float = 3.5,
    tw_m10_km: float = -1.0,
    qvp_bb_km: float | None = None,
    zdr_meta_out: dict | None = None,
) -> list[list[float]]:
    spec = PRODUCTS[product]
    field_name = spec["field"]
    sw = tilt_info["sweep_index"]
    sl = radar.get_slice(sw)

    rlat = float(radar.latitude["data"][0])
    rlon = float(radar.longitude["data"][0])

    if spec.get("volumetric_zdr_col"):
        az, rng, vals = compute_volumetric_zdr_column(
            np, radar, sw, frz_km, tw_m10_km=tw_m10_km, qvp_bb_km=qvp_bb_km, meta_out=zdr_meta_out
        )
    elif spec.get("specific_atten_qpe"):
        eff_qpe_frz = float(qvp_bb_km) if qvp_bb_km is not None else frz_km
        az, rng, vals = compute_specific_attenuation_qpe(np, pyart, radar, sw, frz_km=eff_qpe_frz)
    elif spec.get("derived_kdp"):
        az, rng, vals = compute_smoothed_kdp(np, radar, sw)
    else:
        az = np.asarray(radar.azimuth["data"][sl], dtype=np.float32)
        rng = np.asarray(radar.range["data"], dtype=np.float32)
        # Region-based Doppler velocity dealiasing gated by CC/Z GateFilter so clear-air birds/clutter
        # NEVER trigger false +118 kt Nyquist flips on quiet days, while split-cut low-level Doppler tilts
        # (where CC is 100% masked on the Doppler sweep) cross-match CC from the paired surveillance sweep
        # and ALWAYS protect supercell cores & Tornado Debris Signatures (Z >= 35 dBZ)!
        raw = None
        if field_name == "velocity":
            raw_v = radar.fields[field_name]["data"][sl]
            try:
                sub_v = radar.extract_sweeps([sw])
                # On WSR-88D split-cut precipitation VCPs (Tilts 1-4: 0.3°-1.3°), the Doppler sweep has 0 valid CC
                # gates; borrow CC from the paired same-elevation surveillance sweep via circular nearest azimuth.
                valid_cc_cnt = 0
                if "cross_correlation_ratio" in sub_v.fields:
                    cc_d = sub_v.fields["cross_correlation_ratio"]["data"]
                    valid_cc_cnt = int(np.sum(~np.ma.getmaskarray(cc_d))) if np.ma.isMaskedArray(cc_d) else int(np.sum(np.isfinite(cc_d)))
                if valid_cc_cnt == 0 and "cross_correlation_ratio" in radar.fields:
                    cur_elev = float(radar.fixed_angle["data"][sw])
                    best_pair = None
                    best_score = (99.0, 9999)
                    for cand_sw in range(radar.nsweeps):
                        if cand_sw == sw:
                            continue
                        de = abs(float(radar.fixed_angle["data"][cand_sw]) - cur_elev)
                        if de > 0.25:
                            continue
                        score = (round(de, 2), abs(cand_sw - sw))
                        if score < best_score:
                            c_sl = radar.get_slice(cand_sw)
                            c_cc = radar.fields["cross_correlation_ratio"]["data"][c_sl]
                            c_ok = int(np.sum(~np.ma.getmaskarray(c_cc))) if np.ma.isMaskedArray(c_cc) else int(np.sum(np.isfinite(c_cc)))
                            if c_ok > 0:
                                best_score = score
                                best_pair = cand_sw
                    if best_pair is not None:
                        p_sl = radar.get_slice(best_pair)
                        p_az = np.asarray(radar.azimuth["data"][p_sl], dtype=np.float32)
                        p_cc_raw = radar.fields["cross_correlation_ratio"]["data"][p_sl]
                        p_cc = p_cc_raw.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(p_cc_raw) else np.asarray(p_cc_raw, dtype=np.float32)
                        p_ord = np.argsort(p_az)
                        p_az_s = p_az[p_ord]
                        p_cc_s = p_cc[p_ord]
                        n_p = len(p_az_s)
                        p_ext = np.empty(n_p + 2, dtype=np.float32)
                        p_ext[0] = p_az_s[-1] - np.float32(360.0)
                        p_ext[1:-1] = p_az_s
                        p_ext[-1] = p_az_s[0] + np.float32(360.0)
                        ri = np.searchsorted(p_ext, az)
                        li = np.clip(ri - 1, 0, n_p + 1)
                        ri = np.clip(ri, 0, n_p + 1)
                        use_r = (p_ext[ri] - az) < (az - p_ext[li])
                        p_ray = (np.where(use_r, ri, li) - 1) % n_p
                        matched_cc = p_cc_s[p_ray]
                        if matched_cc.shape == sub_v.fields["velocity"]["data"].shape:
                            sub_v.add_field(
                                "cross_correlation_ratio",
                                {"data": np.ma.masked_invalid(matched_cc)},
                                replace_existing=True,
                            )
                            valid_cc_cnt = int(np.sum(np.isfinite(matched_cc)))

                gf_v = pyart.filters.GateFilter(sub_v)
                if "reflectivity" in sub_v.fields:
                    # Exclude masked & weak clear-air reflectivity (< 12 dBZ) so birds/clutter cannot trigger Nyquist flips
                    gf_v.exclude_below("reflectivity", 12.0, exclude_masked=True)
                if valid_cc_cnt > 0:
                    # Paired surveillance CC is populated on split-cut tilts -> require real hydrometeors (CC >= 0.78)
                    gf_v.exclude_below("cross_correlation_ratio", 0.78, exclude_masked=True)
                # Always protect supercell storm cores & Tornado Debris Signatures (TDS: Z >= 38 dBZ, CC 0.25-0.65)
                if "reflectivity" in sub_v.fields:
                    gf_v.include_above("reflectivity", 38.0)
                # Exclude invalid/masked velocity gates LAST so include_above never re-includes missing velocities
                gf_v.exclude_invalid("velocity")

                # Gate dealiasing on genuine contiguous precipitation/storm echoes (prevents clear-air mountain/tower
                # clutter from stacking multi-Nyquist 150-300 kt false wraps on dry days!)
                v_arr_check = sub_v.fields["velocity"]["data"]
                v_ok = (~np.ma.getmaskarray(v_arr_check)) if np.ma.isMaskedArray(v_arr_check) else np.isfinite(v_arr_check)
                has_precip_echo = False
                if "reflectivity" in sub_v.fields and valid_cc_cnt > 0:
                    z_chk = sub_v.fields["reflectivity"]["data"]
                    z_chk_f = z_chk.filled(np.nan) if np.ma.isMaskedArray(z_chk) else np.asarray(z_chk, dtype=np.float32)
                    c_chk = sub_v.fields["cross_correlation_ratio"]["data"]
                    c_chk_f = c_chk.filled(np.nan) if np.ma.isMaskedArray(c_chk) else np.asarray(c_chk, dtype=np.float32)
                    met_20 = int(np.sum(v_ok & np.isfinite(z_chk_f) & (z_chk_f >= 20.0) & np.isfinite(c_chk_f) & (c_chk_f >= 0.85)))
                    met_35 = int(np.sum(v_ok & np.isfinite(z_chk_f) & (z_chk_f >= 35.0) & np.isfinite(c_chk_f) & (c_chk_f >= 0.85)))
                    has_precip_echo = (met_20 >= 600) or (met_35 >= 80)
                elif int(np.sum(gf_v.gate_included)) >= 1200:
                    has_precip_echo = True

                if has_precip_echo and int(np.sum(gf_v.gate_included)) >= 250:
                    dealiased = pyart.correct.dealias_region_based(
                        sub_v, vel_field="velocity", gatefilter=gf_v, keep_original=True
                    )
                    d_arr = dealiased["data"]
                    # Reject single-pixel multi-Nyquist runaway spikes (> 82 m/s ≈ 160 kt) back to raw_v
                    d_f = d_arr.filled(np.nan) if np.ma.isMaskedArray(d_arr) else np.asarray(d_arr, dtype=np.float32)
                    r_f = raw_v.filled(np.nan) if np.ma.isMaskedArray(raw_v) else np.asarray(raw_v, dtype=np.float32)
                    raw = np.ma.masked_invalid(np.where(np.isfinite(d_f) & (np.abs(d_f) <= 82.0), d_f, r_f))
                else:
                    raw = raw_v
            except Exception:
                raw = raw_v
        else:
            raw = radar.fields[field_name]["data"][sl]
        if np.ma.isMaskedArray(raw):
            vals = raw.filled(np.nan).astype(np.float32)
        else:
            vals = np.asarray(raw, dtype=np.float32)

        if spec["scale"] != 1.0:
            vals = vals * np.float32(spec["scale"])

    if spec.get("storm_relative"):
        # Fast closed-form 2x2 normal-equations VAD fit on the 15-120 km storm annulus
        # (avoids near-radar ground clutter & distant beam widening; capped <= 65 kt)
        rng_annulus = (rng >= 15_000.0) & (rng <= 120_000.0)
        annulus_mask = np.isfinite(vals) & rng_annulus[None, :]
        if int(annulus_mask.sum()) < 200:
            annulus_mask = np.isfinite(vals)
        if int(annulus_mask.sum()) > 200:
            az_rad = np.radians(az).astype(np.float64)
            az_rad_2d = np.broadcast_to(az_rad[:, None], vals.shape)
            v_f = vals[annulus_mask].astype(np.float64)
            s_f = np.sin(az_rad_2d[annulus_mask])
            c_f = np.cos(az_rad_2d[annulus_mask])
            s11 = float(np.dot(s_f, s_f))
            s12 = float(np.dot(s_f, c_f))
            s22 = float(np.dot(c_f, c_f))
            b1 = float(np.dot(s_f, v_f))
            b2 = float(np.dot(c_f, v_f))
            det = s11 * s22 - s12 * s12
            if abs(det) > 1e-6:
                u_mot = (s22 * b1 - s12 * b2) / det
                v_mot = (-s12 * b1 + s11 * b2) / det
                spd = math.hypot(u_mot, v_mot)
                if spd > 65.0:
                    scale_c = 65.0 / spd
                    u_mot *= scale_c
                    v_mot *= scale_c
                storm_vr = (u_mot * np.sin(az_rad) + v_mot * np.cos(az_rad)).astype(np.float32)[:, None]
                vals = vals - storm_vr

    if spec["min_visible"] is not None:
        vals = np.where(vals < np.float32(spec["min_visible"]), np.nan, vals)

    elev_rad = math.radians(max(0.0, float(tilt_info.get("angle_deg", 0.5))))
    cos_elev = max(math.cos(elev_rad), 0.5)
    max_range_m = min(float(rng[-1]) * cos_elev, 250_000.0)
    cos_lat = math.cos(math.radians(rlat))
    # WGS84 meridian meters/degree at ~35°N Arkansas = 110,941 m (vs 111,320 m equatorial)
    deg_lat = max_range_m / 110_941.0
    deg_lon = max_range_m / (111_320.0 * cos_lat)

    south = rlat - deg_lat
    north = rlat + deg_lat
    west = rlon - deg_lon
    east = rlon + deg_lon

    y_south = 6378137.0 * math.log(math.tan(math.pi / 4.0 + math.radians(south) / 2.0))
    y_north = 6378137.0 * math.log(math.tan(math.pi / 4.0 + math.radians(north) / 2.0))
    ys = np.linspace(y_north, y_south, img_size, dtype=np.float32)
    lats_grid = np.degrees(2.0 * np.arctan(np.exp(ys / np.float32(6378137.0))) - np.float32(math.pi / 2.0))[:, None]
    lons_grid = np.linspace(west, east, img_size, dtype=np.float32)[None, :]

    # Per-row exact cos(lat) + WGS84 meridian scale eliminates E-W & N-S distortion at distant counties
    cos_lat_grid = np.cos(np.radians(lats_grid)).astype(np.float32)
    dx = (lons_grid - np.float32(rlon)) * (np.float32(111_320.0) * cos_lat_grid)
    dy = (lats_grid - np.float32(rlat)) * np.float32(110_941.0)
    pixel_rng_ground = np.hypot(dx, dy)
    pixel_rng = pixel_rng_ground / np.float32(cos_elev)
    pixel_az = (np.degrees(np.arctan2(dx, dy)) + np.float32(360.0)) % np.float32(360.0)

    # True nearest-azimuth lookup with circular 360°/0° wraparound (zero half-radial shift or north seam)
    order = np.argsort(az)
    az_sorted = az[order]
    vals_sorted = vals[order]
    n_rays = len(az_sorted)
    az_ext = np.empty(n_rays + 2, dtype=np.float32)
    az_ext[0] = az_sorted[-1] - np.float32(360.0)
    az_ext[1:-1] = az_sorted
    az_ext[-1] = az_sorted[0] + np.float32(360.0)

    right_idx = np.searchsorted(az_ext, pixel_az)
    left_idx = np.clip(right_idx - 1, 0, n_rays + 1)
    right_idx = np.clip(right_idx, 0, n_rays + 1)
    use_right = (az_ext[right_idx] - pixel_az) < (pixel_az - az_ext[left_idx])
    ext_nearest = np.where(use_right, right_idx, left_idx)
    ray_idx = (ext_nearest - 1) % n_rays

    r0 = float(rng[0])
    dr = float(rng[1] - rng[0]) if len(rng) > 1 else 250.0
    if not math.isfinite(dr) or dr <= 0.0:
        dr = 250.0
    gate_idx = np.rint((pixel_rng - np.float32(r0)) / np.float32(dr)).astype(np.int32)
    in_bounds = (pixel_rng_ground <= np.float32(max_range_m)) & (gate_idx >= 0) & (gate_idx < len(rng))
    gate_idx_safe = np.clip(gate_idx, 0, len(rng) - 1)

    grid_vals = np.where(in_bounds, vals_sorted[ray_idx, gate_idx_safe], np.nan)

    # Lossless 256-entry indexed-palette PNG (mode="P" + tRNS): 1:1 250m Super-Res at ~115 KB!
    vmin = np.float32(spec["vmin"])
    inv_span = np.float32(254.0 / (spec["vmax"] - spec["vmin"]))
    valid = np.isfinite(grid_vals)
    idx_u8 = np.where(
        valid,
        np.clip(np.rint((np.where(valid, grid_vals, vmin) - vmin) * inv_span), 0, 254).astype(np.uint8) + np.uint8(1),
        np.uint8(0),
    )
    lut = build_lut_rgba(np, product)
    pal_rgb = lut[:, :3].flatten().tolist()
    pal_a = bytes(lut[:, 3].tolist())

    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.parent / f".{out_png.name}.{os.getpid()}.tmp.png"
    pim = Image.fromarray(idx_u8, mode="P")
    pim.putpalette(pal_rgb)
    pim.save(tmp_png, format="PNG", transparency=pal_a, compress_level=1)
    os.replace(tmp_png, out_png)
    return [[south, west], [north, east]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["list", "render"], default="render")
    parser.add_argument("--site", default="KLZK")
    parser.add_argument("--product", default="reflectivity")
    parser.add_argument("--tilt", type=int, default=1)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--scan-key", default="")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--frz-km", type=float, default=-1.0)
    parser.add_argument("--tw-m10-km", type=float, default=-1.0)
    args = parser.parse_args()

    site = args.site.upper()
    if site not in RADAR_SITES:
        raise ValueError(f"Unsupported radar site: {site}")

    cache_dir = Path(args.cache_dir)

    if args.action == "list":
        scans = list_recent_scans(site, args.frames, cache_dir)
        print(json.dumps({
            "site": site,
            "site_name": RADAR_SITES[site]["name"],
            "site_lat": RADAR_SITES[site]["lat"],
            "site_lon": RADAR_SITES[site]["lon"],
            "scans": scans,
        }, allow_nan=False))
        return

    product = args.product.lower()
    if product not in PRODUCTS:
        raise ValueError(f"Unsupported radar product: {product}")

    shm_root = _shm_radar_root(cache_dir)
    img_dir = shm_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    vol_dir = shm_root / "volumes"
    vol_dir.mkdir(parents=True, exist_ok=True)

    scan_key = args.scan_key.strip()
    if not scan_key:
        latest_list = list_recent_scans(site, 3, cache_dir)
        scan_key = latest_list[-1]["scan_key"]

    scan_time = parse_scan_time_from_key(scan_key)
    spec = PRODUCTS[product]
    req_tilt = max(1, min(14, args.tilt))
    # Default seasonal Arkansas 0°C freezing-level altitude (km MSL) when --frz-km not supplied
    # Accept >= 0.0 km so cold winter outbreaks down to surface freeze are never discarded!
    if args.frz_km >= 0.0:
        frz_km = float(args.frz_km)
    else:
        doy = datetime.now(timezone.utc).timetuple().tm_yday
        frz_km = round(3.45 + 1.05 * math.cos(2.0 * math.pi * (doy - 205.0) / 365.25), 2)
    tw_m10_km = float(args.tw_m10_km) if args.tw_m10_km > frz_km + 0.2 else round(frz_km + 1.65, 2)

    frz_tag = f"_fz{frz_km:.1f}_m{tw_m10_km:.1f}" if (spec.get("volumetric_zdr_col") or spec.get("specific_atten_qpe") or product in ("cc", "reflectivity", "srv")) else ""
    # Fast-path disk cache check BEFORE importing Py-ART / NumPy / Pillow (~25ms, ~12 MB RAM!)
    req_key_str = f"sr6_{site}_{product}_reqt{req_tilt}{frz_tag}_{scan_time}"
    req_hash = hashlib.md5(req_key_str.encode()).hexdigest()[:12]
    req_meta_file = img_dir / f"{site}_{product}_sr6_reqt{req_tilt}_{req_hash}.meta.json"
    if req_meta_file.exists():
        try:
            cached_res = json.loads(req_meta_file.read_text())
            if (img_dir / cached_res["image_filename"]).exists():
                print(json.dumps(cached_res, allow_nan=False))
                return
        except Exception:
            pass

    # Lazy heavy imports only on actual cache miss
    os.environ["PYART_QUIET"] = "1"
    import numpy as np
    import pyart
    from PIL import Image

    vol_path, scan_time = fetch_volume_for_key(site, scan_key, shm_root)
    inc_fields = list(
        dict.fromkeys(
            [spec["field"]]
            + list(spec.get("extra_fields", []))
            + ["reflectivity", "cross_correlation_ratio", "differential_reflectivity"]
        )
    )
    try:
        radar = pyart.io.read_nexrad_archive(str(vol_path), include_fields=inc_fields)
    except Exception:
        # Cached volume may have been truncated/corrupted — delete once and re-download cleanly
        try:
            vol_path.unlink(missing_ok=True)
        except OSError:
            pass
        vol_path, scan_time = fetch_volume_for_key(site, scan_key, shm_root)
        radar = pyart.io.read_nexrad_archive(str(vol_path), include_fields=inc_fields)
    tilts = discover_tilts_for_field(np, radar, spec["field"])
    if not tilts:
        raise RuntimeError(f"Product {product} not available in {site} scan {scan_time}")

    qvp_info = compute_qvp_and_melting_layer(np, radar, site, scan_time, frz_km, shm_root)
    qvp_bb_km = qvp_info.get("bright_band_km") if qvp_info.get("bright_band_detected") else None

    req_idx = 0 if spec.get("volumetric_zdr_col") else max(0, min(req_tilt - 1, len(tilts) - 1))
    chosen = tilts[req_idx]
    if spec.get("volumetric_zdr_col"):
        eff_lbl_km = round(float(qvp_bb_km) + 0.20, 1) if qvp_bb_km is not None else round(frz_km, 1)
        eff_m10_lbl = tw_m10_km if tw_m10_km > eff_lbl_km + 0.3 else round(eff_lbl_km + 1.65, 1)
        tilts = [{"tilt": 1, "sweep_index": chosen["sweep_index"], "angle_deg": chosen["angle_deg"], "label": f"3D Volume (0°C Tw≈{eff_lbl_km:.1f} km, -10°C≈{eff_m10_lbl:.1f} km)"}]
        chosen = tilts[0]

    key_str = f"sr6_{site}_{product}_t{chosen['tilt']}{frz_tag}_{scan_time}"
    img_hash = hashlib.md5(key_str.encode()).hexdigest()[:12]
    filename = f"{site}_{product}_sr6_t{chosen['tilt']}_{img_hash}.png"
    out_png = img_dir / filename

    bounds_file = img_dir / f"{filename}.bounds.json"
    zdr_meta_file = img_dir / f"{filename}.zdrmeta.json"
    bounds = None
    zdr_column_meta: dict = {}
    if out_png.exists() and bounds_file.exists():
        try:
            bounds = json.loads(bounds_file.read_text())
            if zdr_meta_file.exists():
                zdr_column_meta = json.loads(zdr_meta_file.read_text())
        except Exception:
            bounds = None
    if bounds is None:
        bounds = render_sweep_png(
            np,
            Image,
            pyart,
            radar,
            product,
            chosen,
            out_png,
            frz_km=frz_km,
            tw_m10_km=tw_m10_km,
            qvp_bb_km=qvp_bb_km,
            zdr_meta_out=zdr_column_meta,
        )
        _atomic_write_text(bounds_file, json.dumps(bounds, allow_nan=False))
        if zdr_column_meta:
            _atomic_write_text(zdr_meta_file, json.dumps(zdr_column_meta, allow_nan=False))

    eff_tds_frz = float(qvp_bb_km) if qvp_bb_km is not None else frz_km
    tds_detections = detect_tornado_debris_signatures(np, radar, chosen["sweep_index"], frz_km=eff_tds_frz) if product in ("cc", "reflectivity", "srv") else []

    result = {
        "site": site,
        "site_name": RADAR_SITES[site]["name"],
        "site_lat": RADAR_SITES[site]["lat"],
        "site_lon": RADAR_SITES[site]["lon"],
        "product": product,
        "product_label": spec["label"],
        "unit": spec["unit"],
        "tilt": chosen["tilt"],
        "tilt_deg": chosen["angle_deg"],
        "tilt_label": chosen["label"],
        "tilts": tilts,
        "scan_key": scan_key,
        "scan_time": scan_time,
        "image_filename": filename,
        "image_url": f"/api/radar/image/{filename}",
        "bounds": bounds,
        "tds_detections": tds_detections,
        "qvp": qvp_info,
        "zdr_column_meta": zdr_column_meta if zdr_column_meta else None,
    }
    _atomic_write_text(req_meta_file, json.dumps(result, allow_nan=False))

    prune_cache(vol_dir, img_dir, site)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
