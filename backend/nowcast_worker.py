#!/usr/bin/env python3
"""
Phase 3 Live Production Worker: Heeler AI 0–2 Hour Arkansas NEXRAD Storm Nowcaster.

Runs cleanly on CPU (~0.25s forward pass — ZERO GPU VRAM conflict with Ollama!) or GPU:
1. Fetches the 4 latest 15-minute live 1 km NOAA MRMS `ReflectivityAtLowestAltitude` (RALA)
   GRIB2 scans from `https://mrms.ncep.noaa.gov/2D/ReflectivityAtLowestAltitude/` (exact 1-to-1
   match with our AWS MRMS training pipeline; falls back to live IEM `N0Q` 5-min mosaic if MRMS
   HTTP is momentarily unavailable).
2. Runs `ArkansasRadarNowcastNet` (`ar_radar_nowcast_v1.pt`) to generate 8 crisp future 15-min
   reflectivity frames (+15m .. +120m) plus AI-derived storm motion vector & 2-hr rainfall estimate.
3. Renders 9 Web-Mercator transparent NWS Base Reflectivity PNGs (Now + 8 future frames) cropped
   cleanly to Arkansas + 55-mile border buffer (`32.2°N..37.3°N`, `-95.6°W..-88.7°W`) into
   `<out_dir>/images/nowcast_*.png` and prints compact JSON to stdout for `backend-rs`.
"""

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import stat
import struct
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes
import netCDF4
import numpy as np
import requests
from scipy.ndimage import gaussian_filter, uniform_filter
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# Exact training grid geometry (Arkansas + 120-mile storm-approach domain on 3500×7000 0.01° MRMS grid)


def _private_ram_cache_dir(min_free_bytes: int = 512_000_000) -> Path | None:
    """Return user-private (0700) RAM cache root in $XDG_RUNTIME_DIR or /dev/shm (never world-writable bare /tmp or /dev/shm)."""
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
            if (st.f_bavail * st.f_frsize) < min_free_bytes:
                continue
            cand = base / "heeler-radar-cache"
            if cand.exists() or cand.is_symlink():
                ls = os.lstat(cand)
                if not (stat.S_ISDIR(ls.st_mode) and ls.st_uid == uid and (ls.st_mode & 0o077) == 0):
                    continue
            else:
                cand.mkdir(mode=0o700, parents=True, exist_ok=True)
                ls = os.lstat(cand)
                if not (stat.S_ISDIR(ls.st_mode) and ls.st_uid == uid):
                    continue
                os.chmod(cand, 0o700)
            return cand
        except OSError:
            continue
    return None


def _read_resp_bounded(resp: requests.Response, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=65536):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise RuntimeError(f"HTTP response exceeded {max_bytes} byte safety limit")
        chunks.append(chunk)
    return b"".join(chunks)


_PRIVATE_TMP_DIR: str | None = (
    str(_d) if (_d := _private_ram_cache_dir(min_free_bytes=128_000_000)) is not None else None
)


def _safe_private_tmp_dir() -> str:
    if _PRIVATE_TMP_DIR is not None:
        return _PRIVATE_TMP_DIR
    fb = Path.home() / ".cache" / "heeler-weather" / "tmp"
    fb.mkdir(mode=0o700, parents=True, exist_ok=True)
    return str(fb)
LAT_MAX = 38.005
LAT_MIN = 31.605
LON_MIN = -96.405
LON_MAX = -87.605
R0, R1 = 1699, 2339
C0, C1 = 3359, 4239
GRID_SIZE = 256
DBZ_MAX = 75.0
IN_STEPS = 4
OUT_STEPS = 8

# Crisp Leaflet Web-Mercator display overlay bounds (Arkansas + 55-mile border buffer)
DISP_SOUTH = 32.20
DISP_NORTH = 37.30
DISP_WEST = -95.60
DISP_EAST = -88.70
DISP_W = 1120
DISP_H = 960

MRMS_S3_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
MRMS_LIVE_URL = "https://mrms.ncep.noaa.gov/2D/ReflectivityAtLowestAltitude/"
MRMS_PRECIP_RATE_URL = "https://mrms.ncep.noaa.gov/2D/PrecipRate/"
IEM_LIVE_BASE = "https://mesonet.agron.iastate.edu/data/gis/images/4326/USCOMP"
_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_FNAME_RE = re.compile(r'href="(MRMS_ReflectivityAtLowestAltitude_00\.50_(\d{8})-(\d{6})\.grib2\.gz)"')
_S3_RALA_RE = re.compile(r"(MRMS_ReflectivityAtLowestAltitude_00\.50_(\d{8})-(\d{6})\.grib2\.gz)$")
_PR_FNAME_RE = re.compile(r'href="(MRMS_PrecipRate_00\.00_(\d{8})-(\d{6})\.grib2\.gz)"')
_S3_PR_RE = re.compile(r"(MRMS_PrecipRate_00\.00_(\d{8})-(\d{6})\.grib2\.gz)$")

# Official NWS WSR-88D Base Reflectivity Colormap (dBZ -> RGBA)
_NWS_STOPS = [
    (12.0, (0, 236, 236, 0)),
    (15.0, (0, 236, 236, 150)),
    (20.0, (1, 160, 246, 185)),
    (25.0, (0, 0, 246, 200)),
    (30.0, (0, 255, 0, 210)),
    (35.0, (0, 200, 0, 220)),
    (40.0, (0, 144, 0, 230)),
    (45.0, (255, 255, 0, 238)),
    (50.0, (231, 192, 0, 244)),
    (55.0, (255, 144, 0, 248)),
    (60.0, (255, 0, 0, 252)),
    (65.0, (214, 0, 0, 255)),
    (70.0, (255, 0, 255, 255)),
    (75.0, (153, 85, 201, 255)),
]


def build_nws_lut() -> np.ndarray:
    """Build 256×4 RGBA lookup table mapping dBZ (0..75 in 256 bins) to NWS colors."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        dbz = i * (DBZ_MAX / 255.0)
        if dbz < 12.0:
            continue
        for k in range(len(_NWS_STOPS) - 1):
            d0, c0 = _NWS_STOPS[k]
            d1, c1 = _NWS_STOPS[k + 1]
            if d0 <= dbz <= d1:
                t = (dbz - d0) / max(d1 - d0, 1e-6)
                lut[i] = [int(round(c0[c] + t * (c1[c] - c0[c]))) for c in range(4)]
                break
        else:
            lut[i] = _NWS_STOPS[-1][1]
    return lut


NWS_LUT = build_nws_lut()
NWS_PALETTE_RGB = NWS_LUT[:, :3].reshape(-1).tolist()
NWS_PALETTE_ALPHA = bytes(NWS_LUT[:, 3].tolist())

_PROB35_STOPS = [
    (8.0, (16, 185, 129, 0)),
    (15.0, (16, 185, 129, 105)),
    (30.0, (6, 182, 212, 155)),
    (50.0, (250, 204, 21, 195)),
    (70.0, (249, 115, 22, 225)),
    (85.0, (239, 68, 68, 245)),
    (95.0, (217, 70, 239, 255)),
    (100.0, (255, 255, 255, 255)),
]


def build_prob35_lut() -> np.ndarray:
    """Build 256x4 RGBA lookup table mapping LINDA-P P(Z >= 35 dBZ) (0..100%) to calibrated hazard colors."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        pct = i * (100.0 / 255.0)
        if pct < 8.0:
            continue
        for k in range(len(_PROB35_STOPS) - 1):
            p0, c0 = _PROB35_STOPS[k]
            p1, c1 = _PROB35_STOPS[k + 1]
            if p0 <= pct <= p1:
                t = (pct - p0) / max(p1 - p0, 1e-6)
                lut[i] = [int(round(c0[c] + t * (c1[c] - c0[c]))) for c in range(4)]
                break
        else:
            lut[i] = _PROB35_STOPS[-1][1]
    return lut


PROB35_LUT = build_prob35_lut()
PROB35_PALETTE_RGB = PROB35_LUT[:, :3].reshape(-1).tolist()
PROB35_PALETTE_ALPHA = bytes(PROB35_LUT[:, 3].tolist())


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_c)
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class ArkansasRadarNowcastNet(nn.Module):
    def __init__(self, in_ch: int = 9, out_steps: int = OUT_STEPS, base_c: int = 32):
        super().__init__()
        self.out_steps = out_steps
        self.enc1 = ResBlock(in_ch, base_c)
        self.enc2 = ResBlock(base_c, base_c * 2)
        self.enc3 = ResBlock(base_c * 2, base_c * 4)
        self.enc4 = ResBlock(base_c * 4, base_c * 6)
        self.bot = ResBlock(base_c * 6, base_c * 6)

        self.dec4 = ResBlock(base_c * 12, base_c * 4)
        self.dec3 = ResBlock(base_c * 8, base_c * 3)
        self.dec2 = ResBlock(base_c * 5, base_c * 2)
        self.dec1 = ResBlock(base_c * 3, base_c)

        self.flow_head = nn.Sequential(
            nn.Conv2d(base_c * 3, base_c * 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_c * 2, out_steps * 2, 3, padding=1),
        )
        self.resid_head = nn.Sequential(
            nn.Conv2d(base_c + out_steps, base_c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_c, out_steps, 3, padding=1),
        )
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, GRID_SIZE),
            torch.linspace(-1.0, 1.0, GRID_SIZE),
            indexing="ij",
        )
        self.register_buffer("base_grid", torch.stack([xx, yy], dim=-1).unsqueeze(0), persistent=False)

    def forward(self, x):
        B, _, H, W = x.shape
        x_cur = x[:, 3:4]
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))
        b = self.bot(F.avg_pool2d(e4, 2))

        d4 = self.dec4(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, scale_factor=2, mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))

        vel_64 = 0.075 * torch.tanh(self.flow_head(d3)).view(B, self.out_steps, 2, 64, 64)
        cum_flow_64 = torch.cumsum(vel_64, dim=1)
        cum_flow = F.interpolate(
            cum_flow_64.reshape(B * self.out_steps, 2, 64, 64),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        ).view(B, self.out_steps, 2, H, W)

        x_rep = x_cur.expand(B, self.out_steps, H, W).reshape(B * self.out_steps, 1, H, W)
        grid = self.base_grid.to(dtype=cum_flow.dtype).expand(B * self.out_steps, H, W, 2) + cum_flow.permute(0, 1, 3, 4, 2).reshape(B * self.out_steps, H, W, 2)
        warped = F.grid_sample(x_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=False).view(B, self.out_steps, H, W)

        resid = self.resid_head(torch.cat([d1, warped], dim=1))
        pred = torch.clamp(warped + resid, 0.0, 1.0)
        return pred, vel_64


class ArkansasMultiSensorNowcastNet(nn.Module):
    """Phase 3 v2: Frozen v1 Radar Backbone + Multi-Scale GOES-19 IR/GLM Residual Fusion Branch."""

    def __init__(self, out_steps: int = OUT_STEPS, goes_c: int = 24):
        super().__init__()
        self.v1 = ArkansasRadarNowcastNet(in_ch=9, out_steps=out_steps, base_c=32)
        self.g_enc1 = ResBlock(out_steps + 1 + 10, goes_c)
        self.g_enc2 = ResBlock(goes_c, goes_c * 2)
        self.g_enc3 = ResBlock(goes_c * 2, goes_c * 3)
        self.g_dec2 = ResBlock(goes_c * 5, goes_c * 2)
        self.g_dec1 = ResBlock(goes_c * 3, goes_c)
        self.g_head = nn.Sequential(
            nn.Conv2d(goes_c, goes_c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(goes_c, out_steps, 3, padding=1),
        )

    def forward(self, x_radar: torch.Tensor, x_goes: torch.Tensor, goes_mask: torch.Tensor | None = None):
        pred_v1, vel_64 = self.v1(x_radar)
        x_cur = x_radar[:, 3:4]
        g_in = torch.cat([pred_v1, x_cur, x_goes], dim=1)
        e1 = self.g_enc1(g_in)
        e2 = self.g_enc2(F.avg_pool2d(e1, 2))
        e3 = self.g_enc3(F.avg_pool2d(e2, 2))
        d2 = self.g_dec2(torch.cat([F.interpolate(e3, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.g_dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))
        delta = 0.35 * torch.tanh(self.g_head(d1))
        if goes_mask is not None:
            delta = delta * goes_mask.view(-1, 1, 1, 1)
        pred_v2 = torch.clamp(pred_v1 + delta, 0.0, 1.0)
        return pred_v2, vel_64


def load_dem_256(dem_path: Path) -> np.ndarray:
    if not dem_path.exists():
        return np.full((GRID_SIZE, GRID_SIZE), 0.15, dtype=np.float32)
    raw = dem_path.read_bytes()
    rows, cols = struct.unpack_from("<II", raw, 8)
    lat_min_d, lon_min_d, dlat, dlon = struct.unpack_from("<ffff", raw, 16)
    elev = np.frombuffer(raw, dtype="<i2", offset=32, count=rows * cols).reshape((rows, cols)).astype(np.float32)
    lats = np.linspace(LAT_MAX, LAT_MIN, GRID_SIZE, dtype=np.float32)
    lons = np.linspace(LON_MIN, LON_MAX, GRID_SIZE, dtype=np.float32)
    rf = np.clip((lats - lat_min_d) / dlat, 0.0, rows - 1.001)
    cf = np.clip((lons - lon_min_d) / dlon, 0.0, cols - 1.001)
    r0 = np.floor(rf).astype(np.int32)
    c0 = np.floor(cf).astype(np.int32)
    return np.clip(elev[r0[:, None], c0[None, :]] / 2500.0, 0.0, 1.2).astype(np.float32)


def decode_mrms_grib2_gz(content: bytes, return_native: bool = False):
    max_grib = 128 * 1024 * 1024
    with gzip.GzipFile(fileobj=io.BytesIO(content)) as gz:
        raw = gz.read(max_grib + 1)
    if len(raw) > max_grib:
        raise RuntimeError("Decompressed MRMS GRIB2 exceeds safety limit")
    gid = None
    tpath = None
    try:
        if hasattr(eccodes, "codes_new_from_message"):
            gid = eccodes.codes_new_from_message(raw)
        else:
            with tempfile.NamedTemporaryFile(suffix=".grib2", dir=_safe_private_tmp_dir(), delete=False) as tf:
                tf.write(raw)
                tpath = tf.name
            with open(tpath, "rb") as gf:
                gid = eccodes.codes_grib_new_from_file(gf)
        if gid is None:
            raise RuntimeError("Empty or corrupt MRMS GRIB2 message")
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        missing_val = float(eccodes.codes_get(gid, "missingValue"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32).reshape((nj, ni))
    finally:
        if gid is not None:
            try:
                eccodes.codes_release(gid)
            except Exception:
                pass
        if tpath:
            try:
                os.unlink(tpath)
            except OSError:
                pass
    if nj < R1 or ni < C1:
        raise RuntimeError(f"Unexpected MRMS grid shape ({nj}x{ni})")
    sub = vals[R0:R1, C0:C1]
    bad = (~np.isfinite(sub)) | (sub == missing_val) | (sub > 1e5) | (sub < -90.0)
    sub = np.where(bad, 0.0, sub)
    crop = np.clip(sub, 0.0, DBZ_MAX).astype(np.float32)
    img = Image.fromarray(crop, mode="F").resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BILINEAR)
    out = np.asarray(img, dtype=np.float32)
    arr_256 = np.clip(np.where(np.isfinite(out), out, 0.0), 0.0, DBZ_MAX)
    if return_native:
        return arr_256, crop
    return arr_256


def decode_mrms_precip_rate_gz(content: bytes) -> np.ndarray:
    """Decode live 1 km NOAA MRMS Dual-Pol PrecipRate (mm/hr) GRIB2.gz into 256×256 AR domain."""
    max_grib = 64 * 1024 * 1024
    with gzip.GzipFile(fileobj=io.BytesIO(content)) as gz:
        raw = gz.read(max_grib + 1)
    if len(raw) > max_grib:
        raise RuntimeError("Decompressed MRMS PrecipRate GRIB2 exceeds safety limit")
    gid = None
    tpath = None
    try:
        if hasattr(eccodes, "codes_new_from_message"):
            gid = eccodes.codes_new_from_message(raw)
        else:
            with tempfile.NamedTemporaryFile(suffix=".grib2", dir=_safe_private_tmp_dir(), delete=False) as tf:
                tf.write(raw)
                tpath = tf.name
            with open(tpath, "rb") as gf:
                gid = eccodes.codes_grib_new_from_file(gf)
        if gid is None:
            raise RuntimeError("Empty or corrupt MRMS PrecipRate GRIB2 message")
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        missing_val = float(eccodes.codes_get(gid, "missingValue"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32).reshape((nj, ni))
    finally:
        if gid is not None:
            try:
                eccodes.codes_release(gid)
            except Exception:
                pass
        if tpath:
            try:
                os.unlink(tpath)
            except OSError:
                pass
    if nj < R1 or ni < C1:
        raise RuntimeError(f"Unexpected MRMS PrecipRate grid shape ({nj}x{ni})")
    sub = vals[R0:R1, C0:C1]
    bad = (~np.isfinite(sub)) | (sub == missing_val) | (sub < 0.0) | (sub > 400.0)
    crop = np.where(bad, 0.0, sub).astype(np.float32)
    img = Image.fromarray(crop, mode="F").resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BILINEAR)
    out = np.asarray(img, dtype=np.float32)
    return np.clip(np.where(np.isfinite(out), out, 0.0), 0.0, 300.0)


def _list_mrms_s3_recent(prod_dir: str, fname_re: re.Pattern, lookback_min: int = 95) -> list[tuple[datetime, str, str]]:
    """Fast AWS S3 `noaa-mrms-pds` ListObjectsV2 with `start-after` (~150 ms vs 5–10s mrms.ncep HTML index!)."""
    now_utc = datetime.now(timezone.utc)
    start_utc = now_utc - timedelta(minutes=lookback_min)
    days = sorted({start_utc.strftime("%Y%m%d"), now_utc.strftime("%Y%m%d")})
    out: list[tuple[datetime, str, str]] = []
    with requests.Session() as sess:
        sess.headers.update({"User-Agent": "HeelerWeatherNetwork/1.0 (+https://heelerwn.com)"})
        for ymd in days:
            prefix = f"CONUS/{prod_dir}/{ymd}/"
            url = f"{MRMS_S3_BASE}/?list-type=2&prefix={prefix}"
            if ymd == start_utc.strftime("%Y%m%d"):
                after_key = f"{prefix}MRMS_{prod_dir}_{start_utc.strftime('%Y%m%d-%H%M%S')}.grib2.gz"
                url += f"&start-after={after_key}"
            with sess.get(url, timeout=8, stream=True) as r:
                r.raise_for_status()
                raw_xml = _read_resp_bounded(r, 4 * 1024 * 1024)
            if b"<!DOCTYPE" in raw_xml[:4096].upper() or b"<!ENTITY" in raw_xml[:4096].upper():
                continue
            root = ET.fromstring(raw_xml)
            for c in root.findall("s3:Contents", _S3_NS):
                k_el = c.find("s3:Key", _S3_NS)
                if k_el is None or not k_el.text:
                    continue
                key = k_el.text
                m = fname_re.search(key)
                if m:
                    fname, d_s, t_s = m.groups()
                    dt_v = datetime.strptime(f"{d_s}{t_s}", "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                    out.append((dt_v, fname, f"{MRMS_S3_BASE}/{key}"))
    out.sort(key=lambda x: x[0])
    return out


def _load_or_cache_npy(
    cache_dir: Path | None,
    cache_name: str,
    fetch_fn,
    expected_shape: tuple[int, int] | None = (GRID_SIZE, GRID_SIZE),
) -> np.ndarray:
    """Atomic, thread-safe float32 on-disk frame cache (sanitized keys + clean temp unlink)."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", cache_name)
    if cache_dir is not None:
        cpath = cache_dir / f"{safe_name}.npy"
        if cpath.exists():
            try:
                arr = np.load(cpath, allow_pickle=False)
                if expected_shape is None or arr.shape == expected_shape:
                    return arr.astype(np.float32, copy=False)
            except Exception:
                try:
                    cpath.unlink()
                except OSError:
                    pass
    arr = fetch_fn()
    if cache_dir is not None:
        tmp = cache_dir / f".{safe_name}.{os.getpid()}.{threading.get_ident()}.tmp.npy"
        try:
            np.save(tmp, arr.astype(np.float32, copy=False))
            os.replace(tmp, cache_dir / f"{safe_name}.npy")
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return arr


def fetch_live_mrms_precip_rate(target_dt: datetime, frame_cache_dir: Path | None = None):
    """Fetch latest live 1 km MRMS Dual-Pol Specific Attenuation R(A) PrecipRate scan (AWS S3 primary, NCEP fallback)."""
    try:
        entries: list[tuple[datetime, str, str]] = []
        try:
            entries = _list_mrms_s3_recent("PrecipRate_00.00", _S3_PR_RE, lookback_min=45)
        except Exception:
            entries = []
        if not entries:
            with requests.get(MRMS_PRECIP_RATE_URL, timeout=10, stream=True) as r:
                r.raise_for_status()
                listing_html = _read_resp_bounded(r, 2 * 1024 * 1024).decode("utf-8", errors="replace")
            for fname, ymd, hms in _PR_FNAME_RE.findall(listing_html):
                dt = datetime.strptime(f"{ymd}{hms}", "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                entries.append((dt, fname, MRMS_PRECIP_RATE_URL + fname))
        if not entries:
            return None
        best_dt, best_fname, best_url = min(entries, key=lambda e: abs((e[0] - target_dt).total_seconds()))
        if abs((best_dt - target_dt).total_seconds()) > 15 * 60:
            return None

        def _fetch():
            with requests.get(best_url, timeout=15, stream=True) as resp:
                resp.raise_for_status()
                return decode_mrms_precip_rate_gz(_read_resp_bounded(resp, 16 * 1024 * 1024))

        return _load_or_cache_npy(frame_cache_dir, f"pr_{best_fname}", _fetch)
    except Exception as exc:
        print(f"[nowcast_worker] MRMS PrecipRate live fetch skipped ({exc}); using convective Z-R fallback", file=sys.stderr)
        return None


def dbz_to_zr_mm_hr(dbz: np.ndarray) -> np.ndarray:
    """Convective Marshall-Palmer Z-R relation (Z = 300 R^1.4) with official NWS 53 dBZ hail cap."""
    rain_dbz = np.minimum(dbz, 53.0)
    z_lin = np.where(rain_dbz >= 18.0, np.power(10.0, rain_dbz / 10.0), 0.0)
    return np.power(z_lin / 300.0, 1.0 / 1.4).astype(np.float32)


def compute_dualpol_nowcast_rain_rates(
    cur_dbz: np.ndarray,
    pred_dbz: np.ndarray,
    vel_np: np.ndarray,
    live_pr_mm_hr,
) -> tuple[list[np.ndarray], bool]:
    """
    PySTEPS / MRMS Q3 Dual-Pol seamless 0-2 hr QPF calibration (Zhang et al. 2016/2020; Pulkkinen et al. 2019):
    - Frame 0 uses exact live MRMS Dual-Pol Specific Attenuation R(A) PrecipRate (mm/hr).
    - Future frames (+15m..+120m) blend semi-Lagrangian advected Dual-Pol PrecipRate along `vel_64`
      with a spatially smoothed, bounded t=0 Dual-Pol regime calibration factor `kappa = R_mrms / R_zr`
      so warm-rain tropical remnants aren't under-estimated by 30-50% and hail/bright-band cores aren't blown up!
    """
    zr_cur = dbz_to_zr_mm_hr(cur_dbz)
    zr_fut = [dbz_to_zr_mm_hr(pred_dbz[i]) for i in range(pred_dbz.shape[0])]
    if live_pr_mm_hr is None:
        return [zr_cur] + zr_fut, False

    # 1. Spatially smoothed regional Dual-Pol calibration ratio kappa(x,y) in [0.45, 2.25]
    wet_mask = (zr_cur >= 1.0) & (live_pr_mm_hr >= 0.25)
    if wet_mask.sum() >= 12:
        raw_ratio = np.where(wet_mask, np.clip(live_pr_mm_hr / np.maximum(zr_cur, 0.5), 0.45, 2.25), 0.0).astype(np.float32)
        w_f = wet_mask.astype(np.float32)
        num = gaussian_filter(raw_ratio * w_f, sigma=8.0)
        den = gaussian_filter(w_f, sigma=8.0)
        kappa = np.clip((num + 0.15 * 1.0) / (den + 0.15), 0.45, 2.25).astype(np.float32)
    else:
        kappa = np.ones_like(cur_dbz, dtype=np.float32)

    # 2. Semi-Lagrangian advection of BOTH live MRMS Dual-Pol PrecipRate AND kappa calibration field along vel_64
    #    using exact align_corners=False (matching ArkansasRadarNowcastNet.forward!) so moving storm regimes keep their kappa!
    cum_flow_64 = torch.cumsum(torch.from_numpy(vel_np).unsqueeze(0), dim=1)  # [1, 8, 2, 64, 64]
    pr_t = torch.from_numpy(live_pr_mm_hr).unsqueeze(0).unsqueeze(0)          # [1, 1, 256, 256]
    kappa_t = torch.from_numpy(kappa).unsqueeze(0).unsqueeze(0)               # [1, 1, 256, 256]
    ys = torch.linspace(-1.0, 1.0, GRID_SIZE)
    xs = torch.linspace(-1.0, 1.0, GRID_SIZE)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)                    # [1, 256, 256, 2]

    rates: list[np.ndarray] = [live_pr_mm_hr.astype(np.float32)]
    with torch.no_grad():
        for i in range(pred_dbz.shape[0]):
            flow_256 = F.interpolate(
                cum_flow_64[:, i], size=(GRID_SIZE, GRID_SIZE), mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1)
            warp_grid = base_grid + flow_256
            adv_pr = F.grid_sample(
                pr_t, warp_grid, mode="bilinear", padding_mode="zeros", align_corners=False
            )[0, 0].numpy()
            adv_kappa = F.grid_sample(
                kappa_t, warp_grid, mode="bilinear", padding_mode="border", align_corners=False
            )[0, 0].numpy()
            lead_min = float((i + 1) * 15)
            w_adv = 0.65 * math.exp(-lead_min / 60.0)
            cal_zr = zr_fut[i] * adv_kappa
            blended = w_adv * adv_pr + (1.0 - w_adv) * cal_zr
            blended = np.where(pred_dbz[i] >= 15.0, np.clip(blended, 0.0, 300.0), 0.0).astype(np.float32)
            rates.append(blended)
    return rates, True


def fetch_live_mrms_4frames(
    frame_cache_dir: Path | None = None,
) -> tuple[list[np.ndarray], datetime, str, np.ndarray | None]:
    """Fetch 4 live 15-min NOAA MRMS RALA frames (t-45m, t-30m, t-15m, t=0m): AWS S3 primary + disk frame cache + NCEP fallback.
    Also returns the native 1 km (640×880) latest scan for crisp Now (+0m) display rendering without altering the 256×256 AI inputs."""
    entries: list[tuple[datetime, str, str]] = []
    src_tag = "NOAA MRMS 1km RALA (Live S3)"
    try:
        entries = _list_mrms_s3_recent("ReflectivityAtLowestAltitude_00.50", _S3_RALA_RE, lookback_min=95)
    except Exception as exc:
        print(f"[nowcast_worker] AWS S3 MRMS list failed ({exc}); falling back to mrms.ncep.noaa.gov", file=sys.stderr)
        entries = []

    if len(entries) < 4:
        src_tag = "NOAA MRMS 1km RALA (Live)"
        with requests.get(MRMS_LIVE_URL, timeout=15, stream=True) as r:
            r.raise_for_status()
            listing_html = _read_resp_bounded(r, 2 * 1024 * 1024).decode("utf-8", errors="replace")
        entries = []
        for fname, ymd, hms in _FNAME_RE.findall(listing_html):
            dt = datetime.strptime(f"{ymd}{hms}", "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            entries.append((dt, fname, MRMS_LIVE_URL + fname))

    if len(entries) < 4:
        raise RuntimeError(f"Too few live MRMS RALA files ({len(entries)})")
    entries.sort(key=lambda x: x[0])
    latest_dt = entries[-1][0]
    age_s = (datetime.now(timezone.utc) - latest_dt).total_seconds()
    if age_s > 30 * 60:
        raise RuntimeError(f"Live MRMS RALA feed is stale ({age_s / 60:.1f} min old); falling back to IEM")

    # Space all 4 input MRMS targets at exact 15.0-minute steps anchored to `latest_dt` (matching training Δt=15m
    # so `x_in[3] - x_in[2]` never suffers 15–21 min non-uniform step storm-speed inflation!).
    targets = [latest_dt - timedelta(minutes=45), latest_dt - timedelta(minutes=30), latest_dt - timedelta(minutes=15), latest_dt]
    chosen: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for t in targets:
        best = min(entries, key=lambda e: abs((e[0] - t).total_seconds()))
        if abs((best[0] - t).total_seconds()) > 9 * 60 or best[1] in seen_names:
            raise RuntimeError("Live MRMS RALA has a frame gap >9 min; falling back to IEM for clean motion vectors")
        seen_names.add(best[1])
        chosen.append((best[1], best[2]))

    _ecc_lock = threading.Lock()
    native_latest_box: list[np.ndarray | None] = [None]
    with requests.Session() as sess:
        sess.headers.update({"User-Agent": "HeelerWeatherNetwork/1.0 (+https://heelerwn.com)"})

        def dl(item: tuple[int, tuple[str, str]]) -> np.ndarray:
            idx, (fname, url) = item
            is_latest = idx == len(chosen) - 1
            if is_latest:
                hr_cache_key = f"rala_hr_{fname}"
                if frame_cache_dir is not None:
                    safe_hr = re.sub(r"[^A-Za-z0-9._-]", "_", hr_cache_key)
                    hr_path = frame_cache_dir / f"{safe_hr}.npy"
                    if hr_path.exists():
                        try:
                            arr_hr = np.load(hr_path, allow_pickle=False)
                            if arr_hr.shape == (R1 - R0, C1 - C0):
                                native_latest_box[0] = arr_hr.astype(np.float32, copy=False)
                        except Exception:
                            try:
                                hr_path.unlink()
                            except OSError:
                                pass

                def _fetch_latest():
                    with sess.get(url, timeout=20, stream=True) as resp:
                        resp.raise_for_status()
                        raw_gz = _read_resp_bounded(resp, 16 * 1024 * 1024)
                    with _ecc_lock:
                        arr_256, arr_hr = decode_mrms_grib2_gz(raw_gz, return_native=True)
                    native_latest_box[0] = arr_hr
                    if frame_cache_dir is not None:
                        _load_or_cache_npy(frame_cache_dir, hr_cache_key, lambda: arr_hr, expected_shape=(R1 - R0, C1 - C0))
                    return arr_256

                if native_latest_box[0] is None:
                    # Force decode once to populate both exact 256×256 AI input and native 1 km Now display frame
                    arr_256 = _fetch_latest()
                    if frame_cache_dir is not None:
                        _load_or_cache_npy(frame_cache_dir, f"rala_{fname}", lambda: arr_256)
                    return arr_256
                return _load_or_cache_npy(frame_cache_dir, f"rala_{fname}", _fetch_latest)

            def _fetch():
                with sess.get(url, timeout=20, stream=True) as resp:
                    resp.raise_for_status()
                    raw_gz = _read_resp_bounded(resp, 16 * 1024 * 1024)
                with _ecc_lock:
                    return decode_mrms_grib2_gz(raw_gz)

            return _load_or_cache_npy(frame_cache_dir, f"rala_{fname}", _fetch)

        with ThreadPoolExecutor(max_workers=4) as ex:
            frames = list(ex.map(dl, list(enumerate(chosen))))
    return frames, latest_dt, src_tag, native_latest_box[0]


def fetch_iem_fallback_4frames() -> tuple[list[np.ndarray], datetime, str, np.ndarray | None]:
    """Tier-2 backup: Live IEM N0Q 5-min NEXRAD mosaic (n0q_9=-45m, n0q_6=-30m, n0q_3=-15m, n0q_0=now)."""
    import io

    # IEM N0Q world file: 0.005 deg, origin (-126.0, 50.0)
    r0 = int(round((50.0 - LAT_MAX) / 0.005))
    r1 = int(round((50.0 - LAT_MIN) / 0.005))
    c0 = int(round((LON_MIN - (-126.0)) / 0.005))
    c1 = int(round((LON_MAX - (-126.0)) / 0.005))
    native_latest_box: list[np.ndarray | None] = [None]
    latest_iem_dt_box: list[datetime | None] = [None]

    def dl_idx(idx: int) -> np.ndarray:
        with requests.get(f"{IEM_LIVE_BASE}/n0q_{idx}.png", timeout=20, stream=True) as resp:
            resp.raise_for_status()
            if idx == 0:
                lm_hdr = resp.headers.get("Last-Modified")
                if lm_hdr:
                    try:
                        import email.utils
                        parsed_lm = email.utils.parsedate_to_datetime(lm_hdr)
                        if parsed_lm.tzinfo is None:
                            parsed_lm = parsed_lm.replace(tzinfo=timezone.utc)
                        latest_iem_dt_box[0] = parsed_lm.astimezone(timezone.utc)
                    except Exception:
                        pass
            raw_png = _read_resp_bounded(resp, 16 * 1024 * 1024)
        im = Image.open(io.BytesIO(raw_png))
        if im.mode != "P":
            im = im.convert("L")
        arr = np.asarray(im, dtype=np.float32)[r0:r1, c0:c1]
        # IEM N0Q 8-bit palette: index 255 = missing/range-folded (MUST be 0 dBZ, never 75 dBZ hail!),
        # valid indices 65..254 map to dBZ = (idx - 65) * 0.5.
        valid = (arr >= 65.0) & (arr < 255.0)
        dbz = np.where(valid, np.clip((arr - 65.0) * 0.5, 0.0, DBZ_MAX), 0.0).astype(np.float32)
        if idx == 0:
            native_latest_box[0] = dbz
        out = Image.fromarray(dbz, mode="F").resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BILINEAR)
        return np.clip(np.asarray(out, dtype=np.float32), 0.0, DBZ_MAX)

    with ThreadPoolExecutor(max_workers=4) as ex:
        frames = list(ex.map(dl_idx, [9, 6, 3, 0]))
    now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    base_iem_dt = latest_iem_dt_box[0] or now_utc
    iem_age_min = (datetime.now(timezone.utc) - base_iem_dt).total_seconds() / 60.0
    if iem_age_min > 35.0:
        raise RuntimeError(f"IEM N0Q backup mosaic is stale ({iem_age_min:.1f} min old)")
    return frames, base_iem_dt, "IEM NEXRAD N0Q Mosaic (Backup)", native_latest_box[0]


def mercator_y(lat_deg: float) -> float:
    rad = math.radians(lat_deg)
    return math.log(math.tan(math.pi / 4.0 + rad / 2.0))


def _build_mercator_grid() -> torch.Tensor:
    """Build reusable [1, DISP_H, DISP_W, 2] Web-Mercator sampling grid in [-1, 1] (align_corners=True)."""
    y_n = mercator_y(DISP_NORTH)
    y_s = mercator_y(DISP_SOUTH)
    ys = np.linspace(y_n, y_s, DISP_H, dtype=np.float64)
    lats = np.degrees(2.0 * np.arctan(np.exp(ys)) - math.pi / 2.0)
    lons = np.linspace(DISP_WEST, DISP_EAST, DISP_W, dtype=np.float64)
    ny = np.clip(2.0 * (LAT_MAX - lats) / (LAT_MAX - LAT_MIN) - 1.0, -1.0, 1.0).astype(np.float32)
    nx = np.clip(2.0 * (lons - LON_MIN) / (LON_MAX - LON_MIN) - 1.0, -1.0, 1.0).astype(np.float32)
    gy, gx = np.meshgrid(ny, nx, indexing="ij")
    return torch.from_numpy(np.stack([gx, gy], axis=-1)[None, ...])


def render_web_mercator_png(
    dbz_grid: np.ndarray,
    out_path: Path,
    merc_grid: torch.Tensor | None = None,
    bicubic: bool = True,
):
    """Project equirectangular dBZ array (native 1 km or 256×256) into a crisp 1120×960 Web-Mercator
    lossless 8-bit indexed NWS palette PNG (`mode="P"` + `tRNS`) with zero alteration of forecast values."""
    grid = merc_grid if merc_grid is not None else _build_mercator_grid()
    src = torch.from_numpy(np.ascontiguousarray(dbz_grid, dtype=np.float32))[None, None, :, :]
    with torch.no_grad():
        mode = "bicubic" if bicubic else "bilinear"
        sampled_t = F.grid_sample(src, grid, mode=mode, padding_mode="border", align_corners=True)[0, 0]
        if bicubic:
            # Clamp bicubic overshoot strictly to the bilinear non-wet footprint so clear sky stays 100% clean
            bilin_t = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            sampled_t = torch.where(bilin_t >= 10.0, sampled_t, bilin_t)
    sampled = np.clip(sampled_t.numpy(), 0.0, DBZ_MAX)
    idx = np.clip(np.rint(sampled * (255.0 / DBZ_MAX)), 0, 255).astype(np.uint8)

    im = Image.fromarray(idx, mode="P")
    im.putpalette(NWS_PALETTE_RGB)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.png"
    try:
        im.save(tmp_path, format="PNG", transparency=NWS_PALETTE_ALPHA, compress_level=1)
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def render_prob_web_mercator_png(
    prob_grid: np.ndarray,
    out_path: Path,
    merc_grid: torch.Tensor | None = None,
):
    """Project 256x256 LINDA-P exceedance probability [0..1] into a crisp 1120x960 Web-Mercator indexed PNG."""
    grid = merc_grid if merc_grid is not None else _build_mercator_grid()
    src = torch.from_numpy(np.ascontiguousarray(prob_grid * 100.0, dtype=np.float32))[None, None, :, :]
    with torch.no_grad():
        sampled_t = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
    sampled = np.clip(sampled_t.numpy(), 0.0, 100.0)
    idx = np.clip(np.rint(sampled * (255.0 / 100.0)), 0, 255).astype(np.uint8)
    im = Image.fromarray(idx, mode="P")
    im.putpalette(PROB35_PALETTE_RGB)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.png"
    try:
        im.save(tmp_path, format="PNG", transparency=PROB35_PALETTE_ALPHA, compress_level=1)
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def anisotropic_flow_stats(field_2d: np.ndarray, u_px: float, v_px: float, lead_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """LINDA-P flow-aligned anisotropic neighborhood envelope along mean storm motion vector (Pulkkinen et al. 2019, 2021)."""
    spd = math.hypot(u_px, v_px)
    if spd > 0.25:
        ux, uy = u_px / spd, v_px / spd
    else:
        ux, uy = 1.0, 0.0
    px, py = -uy, ux

    r_par = min(10, 1 + lead_idx)
    r_perp = min(6, 1 + lead_idx // 2)

    acc_sum = np.zeros_like(field_2d, dtype=np.float32)
    acc_w = 0.0
    acc_max = field_2d.copy()
    offsets = [(-1.0, 0.0), (-0.5, 0.0), (0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (0.6, 0.6), (-0.6, -0.6)]
    H, W = field_2d.shape
    for a_par, a_perp in offsets:
        dc = int(round(a_par * r_par * ux + a_perp * r_perp * px))
        dr = int(round(a_par * r_par * uy + a_perp * r_perp * py))
        w = math.exp(-0.5 * (a_par * a_par + a_perp * a_perp))
        shifted = np.pad(field_2d, ((max(0, dr), max(0, -dr)), (max(0, dc), max(0, -dc))), mode="edge")
        r0 = max(0, -dr)
        c0 = max(0, -dc)
        view = shifted[r0 : r0 + H, c0 : c0 + W]
        acc_sum += w * view
        acc_w += w
        acc_max = np.maximum(acc_max, view)

    return (acc_sum / max(acc_w, 1e-5)).astype(np.float32), acc_max.astype(np.float32)


def compute_lindap_exceedance_grids(
    cur_dbz: np.ndarray,
    ens_mean_dbz: np.ndarray,
    ens_std_dbz: np.ndarray,
    vel_np: np.ndarray,
    x_in: np.ndarray,
    lindap_cfg: dict | None,
) -> tuple[list[np.ndarray], list[np.ndarray], bool]:
    """Compute calibrated LINDA-P exceedance probability grids P(Z >= 35 dBZ) & P(Z >= 45 dBZ) in [0..1] for Now + 8 future frames."""
    p35_0 = (cur_dbz >= 35.0).astype(np.float32)
    p45_0 = (cur_dbz >= 45.0).astype(np.float32)
    prob35_list: list[np.ndarray] = [p35_0]
    prob45_list: list[np.ndarray] = [p45_0]

    coefs_35 = (lindap_cfg or {}).get("coefs_35dbz") if lindap_cfg and lindap_cfg.get("enabled") else None
    coefs_45 = (lindap_cfg or {}).get("coefs_45dbz") if lindap_cfg and lindap_cfg.get("enabled") else None
    lagr_innov = uniform_filter(np.abs((x_in[3] - x_in[2]) * DBZ_MAX), size=7, mode="nearest").astype(np.float32)

    # Echo-weighted forward displacement in true 256x256 pixels per 15m step (`vel_np` is backward normalized [-1, 1])
    w_64 = np.clip((cur_dbz.reshape(64, 4, 64, 4).mean(axis=(1, 3)) - 20.0) / 30.0, 0.0, 1.0).astype(np.float32)
    w_sum = float(w_64.sum())
    px_scale = GRID_SIZE / 2.0  # 128.0 pixels per 1.0 normalized grid_sample unit

    def _step_flow_px(step_k: int) -> tuple[float, float]:
        if w_sum >= 1.0:
            vx_n = -float((vel_np[step_k, 0] * w_64).sum() / w_sum)
            vy_n = -float((vel_np[step_k, 1] * w_64).sum() / w_sum)
        else:
            vx_n = -float(np.mean(vel_np[step_k, 0]))
            vy_n = -float(np.mean(vel_np[step_k, 1]))
        return vx_n * px_scale, vy_n * px_scale

    if not coefs_35 or not coefs_45 or len(coefs_35) < OUT_STEPS or len(coefs_45) < OUT_STEPS:
        for k in range(OUT_STEPS):
            u_m, v_m = _step_flow_px(k)
            an_m, an_x = anisotropic_flow_stats(ens_mean_dbz[k], u_m, v_m, k + 1)
            clear_ramp = np.clip((an_x - 6.0) / 8.0, 0.0, 1.0)
            p35 = (1.0 / (1.0 + np.exp(-np.clip(0.22 * (0.6 * ens_mean_dbz[k] + 0.4 * an_m - 35.0), -20.0, 20.0)))) * clear_ramp
            p45 = (1.0 / (1.0 + np.exp(-np.clip(0.24 * (0.6 * ens_mean_dbz[k] + 0.4 * an_m - 45.0), -20.0, 20.0)))) * clear_ramp
            prob35_list.append(p35.astype(np.float32))
            prob45_list.append(p45.astype(np.float32))
        return prob35_list, prob45_list, False

    for k in range(OUT_STEPS):
        u_mean, v_mean = _step_flow_px(k)
        an_mean, an_max = anisotropic_flow_stats(ens_mean_dbz[k], u_mean, v_mean, k + 1)
        sp_sm = uniform_filter(ens_std_dbz[k], size=5, mode="nearest").astype(np.float32)
        # Smooth zero-echo damping so completely echo-free air (<5 dBZ across entire anisotropic envelope) reports 0.0%
        clear_ramp = np.clip((an_max - 5.0) / 7.0, 0.0, 1.0).astype(np.float32)

        w35 = coefs_35[k]
        z35 = (
            w35[0] * (ens_mean_dbz[k] - 35.0)
            + w35[1] * (an_mean - 35.0)
            + w35[2] * (an_max - 35.0)
            + w35[3] * sp_sm
            + w35[4] * lagr_innov
            + w35[5]
        )
        p35 = (1.0 / (1.0 + np.exp(-np.clip(z35, -20.0, 20.0)))).astype(np.float32) * clear_ramp

        w45 = coefs_45[k]
        z45 = (
            w45[0] * (ens_mean_dbz[k] - 45.0)
            + w45[1] * (an_mean - 45.0)
            + w45[2] * (an_max - 45.0)
            + w45[3] * sp_sm
            + w45[4] * lagr_innov
            + w45[5]
        )
        p45 = np.minimum(p35, (1.0 / (1.0 + np.exp(-np.clip(z45, -20.0, 20.0)))).astype(np.float32) * clear_ramp)
        prob35_list.append(p35)
        prob45_list.append(p45)

    return prob35_list, prob45_list, True


def estimate_storm_motion(vel_64: np.ndarray, dbz_cur: np.ndarray) -> tuple[str, float]:
    """Derive human-readable storm motion vector from the neural network's own velocity field."""
    # vel_64 is backward displacement per 15-min step in normalized [-1, 1] grid coords -> forward motion is -vel!
    # Average over steps 0..3 (first hour) weighted by active storm cells (>= 25 dBZ)
    w_256 = np.clip((dbz_cur - 20.0) / 30.0, 0.0, 1.0)
    w_64 = np.asarray(Image.fromarray(w_256, mode="F").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    if float(w_64.sum()) < 2.0:
        return "Quiet / No Organized Storm Motion", 0.0

    # vel_64 shape: [8, 2, 64, 64], channel 0 = dx (east+), channel 1 = dy (south+)
    # Backward sample at x + dx -> storm actually moved by (-dx, -dy)!
    vx_norm = -float((vel_64[:4, 0].mean(axis=0) * w_64).sum() / w_64.sum())
    vy_norm = -float((vel_64[:4, 1].mean(axis=0) * w_64).sum() / w_64.sum())

    # Convert normalized [-1, 1] displacement (full width = 2.0) per 15 min -> mph
    domain_w_mi = (LON_MAX - LON_MIN) * 56.7   # ~499 mi
    domain_h_mi = (LAT_MAX - LAT_MIN) * 69.0   # ~442 mi
    vx_mph = (vx_norm * 0.5 * domain_w_mi) * 4.0  # east+ mph
    vy_mph = (-vy_norm * 0.5 * domain_h_mi) * 4.0 # north+ mph
    speed = math.hypot(vx_mph, vy_mph)
    if speed < 3.0:
        return "Nearly Stationary (<5 mph)", round(speed, 1)

    # Bearing toward which storms are moving (0° = N, 90° = E)
    brg = (math.degrees(math.atan2(vx_mph, vy_mph)) + 360.0) % 360.0
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    compass = dirs[int((brg + 11.25) // 22.5) % 16]
    return f"Moving {compass} ~{int(round(speed))} mph", round(speed, 1)


def format_ct_time(dt_utc: datetime) -> str:
    from zoneinfo import ZoneInfo

    ct = dt_utc.astimezone(ZoneInfo("America/Chicago"))
    tz_lbl = ct.tzname() or "CST"
    hr12 = ct.hour % 12 or 12
    ampm = "AM" if ct.hour < 12 else "PM"
    return f"{hr12}:{ct.minute:02d} {ampm} {tz_lbl}"


def fetch_live_goes_4frames(
    base_dt: datetime,
    cache_dir: Path,
    frame_cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Fetch the 4 live 15-minute GOES-19 Band 13 Clean IR + GLM Total Lightning grids aligned
    to `(base_dt - 45m, base_dt - 30m, base_dt - 15m, base_dt)` on the exact 256×256 MRMS grid.
    Caches each projected 256×256 IR & GLM frame on disk (cutting consecutive S3 egress ~75-100%!).
    """
    goes_base = "https://noaa-goes19.s3.amazonaws.com"
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    ts_re = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")
    with requests.Session() as sess:
        sess.headers.update({"User-Agent": "HeelerWeatherNetwork/1.0 (+https://heelerwn.com)"})

        def _parse_ts(k: str) -> float | None:
            m = ts_re.search(k)
            if not m:
                return None
            yr, doy, hh, mm, ss = (int(v) for v in m.groups())
            return (datetime(yr, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)).timestamp()

        # Only list hour - 1 when lookback (-45m - 10m GLM = -55m) crosses into the prior UTC hour!
        mins_lookback = (0,) if base_dt.minute >= 55 else (0, 60)
        hours = sorted({(base_dt - timedelta(minutes=m)).replace(minute=0, second=0, microsecond=0) for m in mins_lookback})
        c13_all: list[tuple[float, str]] = []
        glm_all: list[tuple[float, str]] = []

        def _list_goes_prefix(args: tuple[str, datetime, tuple[str, ...]]) -> tuple[str, list[tuple[float, str]]]:
            prod, hdt, filts = args
            prefix = f"{prod}/{hdt.year}/{hdt.timetuple().tm_yday:03d}/{hdt.hour:02d}/"
            found: list[tuple[float, str]] = []
            try:
                with sess.get(f"{goes_base}/?list-type=2&prefix={prefix}", timeout=8, stream=True) as r:
                    r.raise_for_status()
                    raw_xml = _read_resp_bounded(r, 4 * 1024 * 1024)
                if b"<!DOCTYPE" in raw_xml[:4096].upper() or b"<!ENTITY" in raw_xml[:4096].upper():
                    return prod, found
                root = ET.fromstring(raw_xml)
                for c in root.findall("s3:Contents", ns):
                    k = c.find("s3:Key", ns)
                    if k is not None and k.text and (not filts or any(ft in k.text for ft in filts)):
                        ts = _parse_ts(k.text)
                        if ts is not None:
                            found.append((ts, k.text))
            except Exception:
                pass
            return prod, found

        tasks = []
        for hdt in hours:
            tasks.append(("ABI-L2-CMIPC", hdt, ("M6C13", "M3C13", "M4C13")))
            tasks.append(("GLM-L2-LCFA", hdt, ()))
        with ThreadPoolExecutor(max_workers=4) as ex:
            for prod, found in ex.map(_list_goes_prefix, tasks):
                if prod == "ABI-L2-CMIPC":
                    c13_all.extend(found)
                else:
                    glm_all.extend(found)

        if not c13_all:
            return np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32), np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32), False

        c13_all.sort()
        glm_all.sort()
        c13_ts = np.array([t for t, _ in c13_all], dtype=np.float64)
        glm_ts = np.array([t for t, _ in glm_all], dtype=np.float64)
        anchor_5m = base_dt.replace(minute=(base_dt.minute // 5) * 5, second=0, microsecond=0)
        targets = [
            (anchor_5m - timedelta(minutes=45)).timestamp(),
            (anchor_5m - timedelta(minutes=30)).timestamp(),
            (anchor_5m - timedelta(minutes=15)).timestamp(),
            base_dt.timestamp(),
        ]

        c13_keys = []
        glm_slot_keys = []
        for t_want in targets:
            idx = int(np.searchsorted(c13_ts, t_want))
            best_i = min((c for c in (idx - 1, idx) if 0 <= c < len(c13_ts)), key=lambda c: abs(c13_ts[c] - t_want))
            if abs(c13_ts[best_i] - t_want) > 900.0:
                return np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32), np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32), False
            c13_keys.append(c13_all[best_i][1])

            picked = []
            if len(glm_ts) > 0:
                for off in (-600.0, -300.0, 0.0):
                    tw = t_want + off
                    gi = int(np.searchsorted(glm_ts, tw))
                    cands = [c for c in (gi - 1, gi) if 0 <= c < len(glm_ts)]
                    if cands:
                        bi = min(cands, key=lambda c: abs(glm_ts[c] - tw))
                        if abs(glm_ts[bi] - tw) <= 120.0:
                            picked.append(glm_all[bi][1])
            glm_slot_keys.append(picked)

        # Check on-disk 256×256 frame cache FIRST so cached GOES-19 IR & GLM slots incur ZERO S3 download or NetCDF decode!
        ir_cache_names = [f"goes_ir_{Path(k).name}" for k in c13_keys]
        glm_cache_names = [
            f"goes_glm_{hashlib.sha1('|'.join(ks).encode()).hexdigest()[:14]}" if ks else "goes_glm_empty"
            for ks in glm_slot_keys
        ]

        def _try_cached(cname: str) -> np.ndarray | None:
            if frame_cache_dir is None:
                return None
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", cname)
            cp = frame_cache_dir / f"{safe}.npy"
            if cp.exists():
                try:
                    a = np.load(cp, allow_pickle=False)
                    if a.shape == (GRID_SIZE, GRID_SIZE):
                        return a.astype(np.float32, copy=False)
                except Exception:
                    try:
                        cp.unlink()
                    except OSError:
                        pass
            return None

        ir_cached = [_try_cached(cn) for cn in ir_cache_names]
        glm_cached = [
            (np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32) if not ks else _try_cached(cn))
            for ks, cn in zip(glm_slot_keys, glm_cache_names)
        ]

        def _dl(key: str) -> bytes | None:
            try:
                with sess.get(f"{goes_base}/{key}", timeout=12, stream=True) as r:
                    if r.status_code != 200:
                        return None
                    return _read_resp_bounded(r, 64 * 1024 * 1024)
            except Exception:
                return None

        # Only download NetCDF files for cache-missed slots!
        ir_raws: list[bytes | None] = [None] * IN_STEPS
        glm_raws: list[list[bytes | None]] = [[] for _ in range(IN_STEPS)]
        need_any_dl = any(x is None for x in ir_cached) or any(x is None for x in glm_cached)
        if need_any_dl:
            with ThreadPoolExecutor(max_workers=12) as ex:
                ir_futs = {i: ex.submit(_dl, c13_keys[i]) for i in range(IN_STEPS) if ir_cached[i] is None}
                glm_futs = {
                    i: [ex.submit(_dl, k) for k in glm_slot_keys[i]]
                    for i in range(IN_STEPS)
                    if glm_cached[i] is None
                }
                for i, fut in ir_futs.items():
                    ir_raws[i] = fut.result()
                for i, fl in glm_futs.items():
                    glm_raws[i] = [f.result() for f in fl]

        if any(ir_cached[i] is None and ir_raws[i] is None for i in range(IN_STEPS)):
            return np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32), np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32), False

        # Load or build cached GOES-19 -> 256×256 MRMS grid LUT only if at least 1 IR frame missed cache
        lut_path = cache_dir / "goes_mrms256_lut_v1.npz"
        rel_r = rel_c = r0 = r1 = c0 = c1 = None
        if any(x is None for x in ir_cached) and lut_path.exists():
            try:
                with np.load(lut_path, allow_pickle=False) as z:
                    rel_r, rel_c = z["rel_r"].copy(), z["rel_c"].copy()
                    r0, r1, c0, c1 = int(z["r0"]), int(z["r1"]), int(z["c0"]), int(z["c1"])
            except Exception:
                try:
                    lut_path.unlink()
                except OSError:
                    pass
                rel_r = rel_c = r0 = r1 = c0 = c1 = None

        ir_arr = np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        for i in range(IN_STEPS):
            if ir_cached[i] is not None:
                ir_arr[i] = ir_cached[i]
                continue
            raw = ir_raws[i]
            with netCDF4.Dataset(f"ir_{i}.nc", memory=raw) as ds:
                if rel_r is None:
                    x_arr = np.asarray(ds.variables["x"][:], dtype=np.float64)
                    y_arr = np.asarray(ds.variables["y"][:], dtype=np.float64)
                    proj = ds.variables["goes_imager_projection"]
                    h = float(proj.getncattr("perspective_point_height"))
                    a = float(proj.getncattr("semi_major_axis"))
                    b = float(proj.getncattr("semi_minor_axis"))
                    lon0 = math.radians(float(proj.getncattr("longitude_of_projection_origin")))
                    H = h + a
                    e2 = 1.0 - (b * b) / (a * a)
                    lats = np.linspace(LAT_MAX, LAT_MIN, GRID_SIZE, dtype=np.float64)
                    lons = np.linspace(LON_MIN, LON_MAX, GRID_SIZE, dtype=np.float64)
                    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
                    phi_c = np.arctan((b * b / (a * a)) * np.tan(np.deg2rad(lat2d)))
                    r_c = b / np.sqrt(1.0 - e2 * (np.cos(phi_c) ** 2))
                    sx = H - r_c * np.cos(phi_c) * np.cos(np.deg2rad(lon2d) - lon0)
                    sy = -r_c * np.cos(phi_c) * np.sin(np.deg2rad(lon2d) - lon0)
                    sz = r_c * np.sin(phi_c)
                    denom = np.sqrt(sx * sx + sy * sy + sz * sz)
                    xr, yr = np.arcsin(-sy / denom), np.arctan(sz / sx)
                    cols = np.clip(np.rint((xr - float(x_arr[0])) / float(x_arr[1] - x_arr[0])).astype(np.int32), 0, len(x_arr) - 1)
                    rows = np.clip(np.rint((yr - float(y_arr[0])) / float(y_arr[1] - y_arr[0])).astype(np.int32), 0, len(y_arr) - 1)
                    r0, r1, c0, c1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
                    rel_r, rel_c = rows - r0, cols - c0
                    tmp = cache_dir / f".goes_mrms256_lut_{os.getpid()}.npz"
                    np.savez_compressed(tmp, rel_r=rel_r, rel_c=rel_c, r0=r0, r1=r1, c0=c0, c1=c1)
                    os.replace(tmp, lut_path)
                sub = np.ma.filled(ds.variables["CMI"][r0:r1, c0:c1], np.nan).astype(np.float32) - 273.15
                grid_c = sub[rel_r, rel_c]
                grid_norm = np.clip((20.0 - np.nan_to_num(grid_c, nan=20.0)) / 100.0, 0.0, 1.0).astype(np.float32)
                ir_arr[i] = _load_or_cache_npy(frame_cache_dir, ir_cache_names[i], lambda g=grid_norm: g)

        glm_arr = np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        for i in range(IN_STEPS):
            if glm_cached[i] is not None:
                glm_arr[i] = glm_cached[i]
                continue
            counts = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            for raw in glm_raws[i]:
                if not raw:
                    continue
                try:
                    with netCDF4.Dataset(f"glm_{i}.nc", memory=raw) as ds:
                        fl_lat = np.asarray(ds.variables["flash_lat"][:], dtype=np.float32)
                        fl_lon = np.asarray(ds.variables["flash_lon"][:], dtype=np.float32)
                    m = (fl_lat >= LAT_MIN) & (fl_lat <= LAT_MAX) & (fl_lon >= LON_MIN) & (fl_lon <= LON_MAX)
                    if np.any(m):
                        rr = np.clip(((LAT_MAX - fl_lat[m]) / (LAT_MAX - LAT_MIN) * (GRID_SIZE - 1)).astype(np.int32), 0, GRID_SIZE - 1)
                        cc = np.clip(((fl_lon[m] - LON_MIN) / (LON_MAX - LON_MIN) * (GRID_SIZE - 1)).astype(np.int32), 0, GRID_SIZE - 1)
                        np.add.at(counts, (rr, cc), 1.0)
                except Exception:
                    continue
            smooth = gaussian_filter(counts, sigma=1.5)
            g_norm = np.clip(np.log1p(smooth * 6.0) / math.log1p(30.0), 0.0, 1.0).astype(np.float32)
            glm_arr[i] = _load_or_cache_npy(frame_cache_dir, glm_cache_names[i], lambda g=g_norm: g)

    return ir_arr, glm_arr, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to ar_radar_nowcast_v2.pt or v1.pt")
    ap.add_argument("--dem", required=True, help="Path to ar_dem_grid.bin")
    ap.add_argument("--metrics", default="", help="Optional path to ar_nowcast_metrics.json")
    ap.add_argument("--out-dir", required=True, help="Radar cache dir (PNGs written to <out-dir>/images)")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shm_root = _private_ram_cache_dir(min_free_bytes=512_000_000) or out_dir
    img_dir = shm_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    frame_cache_dir = shm_root / "nowcast_frames"
    frame_cache_dir.mkdir(parents=True, exist_ok=True)
    # Prune old cached decoded MRMS frames (> 90 min old)
    for cf in frame_cache_dir.glob("*.npy"):
        try:
            if t0 - cf.stat().st_mtime > 5400:
                cf.unlink()
        except OSError:
            pass

    # 1. Fetch 4 live 15-minute radar scans (AWS S3 primary + disk cache -> ~1-2s!)
    try:
        frames_dbz, base_dt, source_lbl, native_now_dbz = fetch_live_mrms_4frames(frame_cache_dir)
    except Exception as exc:
        print(f"[nowcast_worker] MRMS live fetch failed ({exc}), falling back to IEM N0Q", file=sys.stderr)
        frames_dbz, base_dt, source_lbl, native_now_dbz = fetch_iem_fallback_4frames()

    # 2. Load lightweight PyTorch checkpoint metadata FIRST (~28 ms) so we ONLY submit GOES-19
    #    when the checkpoint actually uses it, and manage io_ex via deterministic context manager!
    try:
        omp_threads = int(os.environ.get("OMP_NUM_THREADS", "0") or 0)
    except ValueError:
        omp_threads = 0
    torch.set_num_threads(max(1, min(omp_threads, 16)) if omp_threads > 0 else min(16, os.cpu_count() or 8))
    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    arch = str(ckpt.get("arch", "v1"))
    model_ver = int(ckpt.get("version", 1))
    need_goes = arch in ("multi_sensor_ensemble_v3", "multi_sensor_residual_v2") and bool(ckpt.get("enabled", True))

    with ThreadPoolExecutor(max_workers=2) as io_ex:
        pr_fut = io_ex.submit(fetch_live_mrms_precip_rate, base_dt, frame_cache_dir)
        goes_fut = io_ex.submit(fetch_live_goes_4frames, base_dt, out_dir, frame_cache_dir) if need_goes else None

        x_in = np.stack([f / DBZ_MAX for f in frames_dbz], axis=0).astype(np.float32)  # [4, 256, 256]
        dem_256 = load_dem_256(Path(args.dem))
        ang = 2.0 * math.pi * (base_dt.timetuple().tm_yday / 365.25)
        sd = np.full((1, GRID_SIZE, GRID_SIZE), math.sin(ang), dtype=np.float32)
        cd = np.full((1, GRID_SIZE, GRID_SIZE), math.cos(ang), dtype=np.float32)

        x_radar = np.concatenate(
            [
                x_in,
                x_in[3:4] - x_in[2:3],
                x_in[3:4] - x_in[0:1],
                dem_256[None, :, :],
                sd,
                cd,
            ],
            axis=0,
        )[None, ...]  # [1, 9, 256, 256]

        # Default to CPU for v3 3-model ensemble (0 MB GPU VRAM conflict with Ollama, <400 ms on 12 Ryzen threads!)
        default_dev = "cpu" if arch == "multi_sensor_ensemble_v3" else "auto"
        want_dev = os.environ.get("HEELER_NOWCAST_DEVICE", default_dev).strip().lower()
        use_cuda = want_dev in ("auto", "cuda", "gpu") and torch.cuda.is_available()
        device = torch.device("cuda:0" if use_cuda else "cpu")

        goes_fused_live = False
        if goes_fut is not None:
            try:
                ir_in, glm_in, goes_ok = goes_fut.result()
                goes_fused_live = bool(goes_ok)
            except Exception as exc:
                print(f"[nowcast_worker] GOES-19 live fetch degraded ({exc}), running radar-only ensemble", file=sys.stderr)
                ir_in = np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
                glm_in = np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        else:
            ir_in = np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
            glm_in = np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32)

        try:
            live_pr_256 = pr_fut.result()
        except Exception:
            live_pr_256 = None

    if arch == "multi_sensor_ensemble_v3":
        members_cfg = ckpt.get("members") or []
        weights = ckpt.get("weights") or [1.0 / max(len(members_cfg), 1)] * len(members_cfg)
        core_alpha = float(ckpt.get("core_sharp_alpha", 0.0))
        if goes_fused_live:
            source_lbl = f"{source_lbl} + GOES-19 IR/GLM (3-Model Ensemble)"
        x_goes = np.concatenate(
            [ir_in, ir_in[3:4] - ir_in[2:3], ir_in[3:4] - ir_in[0:1], glm_in],
            axis=0,
        )[None, ...]

        def _run_v3_on_device(run_dev: torch.device):
            t_rad = torch.from_numpy(x_radar).to(run_dev)
            t_goes = torch.from_numpy(x_goes).to(run_dev)
            g_mask = torch.tensor([[1.0 if goes_fused_live else 0.0]], dtype=torch.float32, device=run_dev)

            ens_models = []
            for mc in members_cfg:
                m_inst = ArkansasMultiSensorNowcastNet(out_steps=OUT_STEPS, goes_c=int(mc.get("goes_c", 24)))
                m_inst.load_state_dict(mc["state_dict"])
                m_inst.eval()
                ens_models.append(m_inst.to(run_dev))

            t_inf_loc = time.time()
            p_sum_loc = None
            p_sq_sum_loc = None
            p_max_loc = None
            v_sum_loc = None
            agree_cnt = None
            w_tot = max(float(sum(float(w) for w in weights)), 1e-6)
            norm_ws = [float(w) / w_tot for w in weights]
            with torch.no_grad():
                for m_inst, nw in zip(ens_models, norm_ws):
                    pm, vm = m_inst(t_rad, t_goes, g_mask)
                    p_sum_loc = (pm * nw) if p_sum_loc is None else (p_sum_loc + pm * nw)
                    p_sq_sum_loc = ((pm * pm) * nw) if p_sq_sum_loc is None else (p_sq_sum_loc + (pm * pm) * nw)
                    p_max_loc = pm if p_max_loc is None else torch.maximum(p_max_loc, pm)
                    v_sum_loc = (vm * nw) if v_sum_loc is None else (v_sum_loc + vm * nw)
                    m_hi = (pm >= (32.0 / DBZ_MAX)).to(pm.dtype)
                    agree_cnt = m_hi if agree_cnt is None else (agree_cnt + m_hi)
            ens_std_loc = torch.sqrt(torch.clamp(p_sq_sum_loc - p_sum_loc * p_sum_loc, min=0.0))
            if core_alpha > 0.0 and p_sum_loc is not None and p_max_loc is not None and agree_cnt is not None:
                # Gate core sharpening smoothly (35..50 dBZ) AND require >=2 member agreement (or single member)
                # so one outlier model never inflates false localized reflectivity spikes!
                min_agree = 2.0 if len(ens_models) >= 2 else 1.0
                ramp = torch.clamp((p_max_loc * DBZ_MAX - 35.0) / 15.0, 0.0, 1.0)
                eff_alpha = min(core_alpha, 0.35) * ramp * (agree_cnt >= min_agree).to(p_sum_loc.dtype)
                pred_loc = p_sum_loc * (1.0 - eff_alpha) + p_max_loc * eff_alpha
            else:
                pred_loc = p_sum_loc
            return pred_loc, p_sum_loc, ens_std_loc, v_sum_loc, int(round((time.time() - t_inf_loc) * 1000))

        try:
            pred, ens_mean_t, ens_std_t, vel_64, inf_ms = _run_v3_on_device(device)
        except RuntimeError as exc:
            if device.type == "cuda":
                print(f"[nowcast_worker] CUDA inference failed on v3 ({exc}); falling back to CPU", file=sys.stderr)
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                device = torch.device("cpu")
                pred, ens_mean_t, ens_std_t, vel_64, inf_ms = _run_v3_on_device(device)
            else:
                raise
    elif arch == "multi_sensor_residual_v2":
        model = ArkansasMultiSensorNowcastNet(out_steps=OUT_STEPS, goes_c=int(ckpt.get("goes_c", 24)))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        if goes_fused_live:
            source_lbl = f"{source_lbl} + GOES-19 IR/GLM"
        x_goes = np.concatenate(
            [
                ir_in,
                ir_in[3:4] - ir_in[2:3],
                ir_in[3:4] - ir_in[0:1],
                glm_in,
            ],
            axis=0,
        )[None, ...]  # [1, 10, 256, 256]
        try:
            model = model.to(device)
            t_rad = torch.from_numpy(x_radar).to(device)
            t_goes = torch.from_numpy(x_goes).to(device)
            g_mask = torch.tensor([[1.0 if goes_fused_live else 0.0]], dtype=torch.float32, device=device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_inf = time.time()
            with torch.no_grad():
                pred, vel_64 = model(t_rad, t_goes, g_mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_ms = int(round((time.time() - t_inf) * 1000))
        except Exception as cuda_exc:
            if device.type != "cuda":
                raise
            print(f"[nowcast_worker] CUDA inference fallback to CPU ({cuda_exc})", file=sys.stderr)
            # Rebuild a fresh CPU model from CPU state_dict rather than moving tensors off a poisoned CUDA context
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            model = ArkansasMultiSensorNowcastNet(out_steps=OUT_STEPS, goes_c=int(ckpt.get("goes_c", 24)))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            g_mask = torch.tensor([[1.0 if goes_fused_live else 0.0]], dtype=torch.float32)
            t_inf = time.time()
            with torch.no_grad():
                pred, vel_64 = model(torch.from_numpy(x_radar), torch.from_numpy(x_goes), g_mask)
            inf_ms = int(round((time.time() - t_inf) * 1000))
    else:
        in_ch = int(ckpt.get("in_ch", 9))
        model = ArkansasRadarNowcastNet(in_ch=in_ch, out_steps=OUT_STEPS, base_c=32)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        try:
            model = model.to(device)
            t_rad = torch.from_numpy(x_radar).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_inf = time.time()
            with torch.no_grad():
                pred, vel_64 = model(t_rad)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_ms = int(round((time.time() - t_inf) * 1000))
        except Exception as cuda_exc:
            if device.type != "cuda":
                raise
            print(f"[nowcast_worker] CUDA inference fallback to CPU ({cuda_exc})", file=sys.stderr)
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            model = ArkansasRadarNowcastNet(in_ch=in_ch, out_steps=OUT_STEPS, base_c=32)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            t_inf = time.time()
            with torch.no_grad():
                pred, vel_64 = model(torch.from_numpy(x_radar))
            inf_ms = int(round((time.time() - t_inf) * 1000))
    pred_dbz = (pred[0].detach().cpu().numpy() * DBZ_MAX).astype(np.float32)  # [8, 256, 256]
    if arch == "multi_sensor_ensemble_v3":
        ens_mean_dbz = (ens_mean_t[0].detach().cpu().numpy() * DBZ_MAX).astype(np.float32)
        ens_std_dbz = (ens_std_t[0].detach().cpu().numpy() * DBZ_MAX).astype(np.float32)
    else:
        ens_mean_dbz = pred_dbz
        ens_std_dbz = np.zeros_like(pred_dbz, dtype=np.float32)
    vel_np = vel_64[0].detach().cpu().numpy()                                  # [8, 2, 64, 64]

    # Load LINDA-P flow-aligned anisotropic exceedance calibrator (`ar_goes_ci_lindap.json`)
    lindap_cfg = None
    ci_lindap_candidates = [Path(__file__).resolve().parents[1] / "backend-rs" / "data" / "ar_goes_ci_lindap.json"]
    if args.metrics:
        ci_lindap_candidates.insert(0, Path(args.metrics).resolve().parent / "ar_goes_ci_lindap.json")
    for cand_p in ci_lindap_candidates:
        if cand_p.exists():
            try:
                lindap_cfg = json.loads(cand_p.read_text(encoding="utf-8")).get("linda_p_stochastic")
                if lindap_cfg:
                    break
            except Exception:
                pass
    all_prob35, all_prob45, lindap_live = compute_lindap_exceedance_grids(
        frames_dbz[-1], ens_mean_dbz, ens_std_dbz, vel_np, x_in, lindap_cfg
    )
    if lindap_live:
        source_lbl = f"{source_lbl} + LINDA-P Probabilistic"

    # 3. Clean orphaned temp dotfiles (> 10 min old); old nowcast_*.png cleanup runs AFTER new PNGs render (>=70m retention)
    now_ts = time.time()
    for tmpf in img_dir.glob(".nowcast_*.tmp*"):
        try:
            if now_ts - tmpf.stat().st_mtime > 600:
                tmpf.unlink()
        except OSError:
            pass
    for tmpf in out_dir.glob(".goes_mrms256_lut_*.npz"):
        try:
            if now_ts - tmpf.stat().st_mtime > 600:
                tmpf.unlink()
        except OSError:
            pass

    run_tag = hashlib.sha1(base_dt.isoformat().encode()).hexdigest()[:10]
    all_frames = [(0, frames_dbz[-1])] + [((i + 1) * 15, pred_dbz[i]) for i in range(OUT_STEPS)]

    # Dual-Pol PrecipRate already collected cleanly inside io_ex context manager above!
    all_rain_rates_mm_hr, dualpol_qpf_live = compute_dualpol_nowcast_rain_rates(
        frames_dbz[-1], pred_dbz, vel_np, live_pr_256
    )
    if dualpol_qpf_live:
        source_lbl = f"{source_lbl} + Dual-Pol QPF"

    # Arkansas inner slice mask (32.8°N..36.6°N, -94.6°W..-89.6°W) for accurate statewide stats
    ar_r0 = int((LAT_MAX - 36.6) / (LAT_MAX - LAT_MIN) * GRID_SIZE)
    ar_r1 = int((LAT_MAX - 32.8) / (LAT_MAX - LAT_MIN) * GRID_SIZE)
    ar_c0 = int((-94.6 - LON_MIN) / (LON_MAX - LON_MIN) * GRID_SIZE)
    ar_c1 = int((-89.6 - LON_MIN) / (LON_MAX - LON_MIN) * GRID_SIZE)

    # 3b. Write compact HWN1 binary raster bundle (`nowcast_ar128.bin`, ~1.18 MB) for
    #     <50ns IMPROVER/PySTEPS seamless 0–2 hr radar-to-NWP hourly blending & 25-mile
    #     point-scoped local nowcast AI notes across all 3,605 Arkansas towns.
    try:
        # Full 100–125 mi extended forecast domain (`31.80..37.80°N, -96.40..-87.605°W` clipped to DOM_EAST=-88.20)
        # so outer border-ring hubs (Tulsa, Muskogee, McAlester, Monroe, etc.) get seamless 0–2h radar nowcast!
        r_dom_south, r_dom_north, r_dom_west, r_dom_east = 31.80, 37.80, -96.40, -88.20
        r_top = max(0, min(GRID_SIZE - 2, int(round((LAT_MAX - r_dom_north) / (LAT_MAX - LAT_MIN) * (GRID_SIZE - 1)))))
        r_bot = max(r_top + 1, min(GRID_SIZE - 1, int(round((LAT_MAX - r_dom_south) / (LAT_MAX - LAT_MIN) * (GRID_SIZE - 1)))))
        c_lft = max(0, min(GRID_SIZE - 2, int(round((r_dom_west - LON_MIN) / (LON_MAX - LON_MIN) * (GRID_SIZE - 1)))))
        c_rgt = max(c_lft + 1, min(GRID_SIZE - 1, int(round((r_dom_east - LON_MIN) / (LON_MAX - LON_MIN) * (GRID_SIZE - 1)))))
        raster_n = 128
        raster_layers: list[tuple[str, np.ndarray]] = []
        for idx_f, (offset_min, arr) in enumerate(all_frames):
            sub = arr[r_top : r_bot + 1, c_lft : c_rgt + 1].astype(np.float32)
            # Bilinear resample to 128x128 (~4.4 km) preserving both storm-core intensity and spatial continuity
            dbz_128 = np.asarray(
                Image.fromarray(sub, mode="F").resize((raster_n, raster_n), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            dbz_128 = np.clip(np.where(np.isfinite(dbz_128), dbz_128, 0.0), 0.0, DBZ_MAX)
            pr_sub = all_rain_rates_mm_hr[idx_f][r_top : r_bot + 1, c_lft : c_rgt + 1].astype(np.float32)
            pr_128 = np.asarray(
                Image.fromarray(pr_sub, mode="F").resize((raster_n, raster_n), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            pr_128 = np.clip(np.where(np.isfinite(pr_128), pr_128, 0.0), 0.0, 300.0)
            qpf_15m = ((pr_128 * 0.25) / 25.4).astype(np.float32)
            p35_sub = all_prob35[idx_f][r_top : r_bot + 1, c_lft : c_rgt + 1].astype(np.float32)
            p35_128 = np.clip(
                np.asarray(Image.fromarray(p35_sub, mode="F").resize((raster_n, raster_n), Image.Resampling.BILINEAR), dtype=np.float32),
                0.0,
                1.0,
            )
            p45_sub = all_prob45[idx_f][r_top : r_bot + 1, c_lft : c_rgt + 1].astype(np.float32)
            p45_128 = np.clip(
                np.asarray(Image.fromarray(p45_sub, mode="F").resize((raster_n, raster_n), Image.Resampling.BILINEAR), dtype=np.float32),
                0.0,
                1.0,
            )
            raster_layers.append((f"f:{offset_min:03d}:dbz", dbz_128))
            raster_layers.append((f"f:{offset_min:03d}:qpf_in", qpf_15m))
            raster_layers.append((f"f:{offset_min:03d}:prob35", p35_128))
            raster_layers.append((f"f:{offset_min:03d}:prob45", p45_128))

        rasters_dir = out_dir / "rasters"
        rasters_dir.mkdir(parents=True, exist_ok=True)
        raster_out = rasters_dir / "nowcast_ar128.bin"
        hdr_bytes = json.dumps(
            {
                "model": "ar_radar_nowcast",
                "scan_utc": base_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "grid_n": raster_n,
                "dom_south": float(r_dom_south),
                "dom_north": float(r_dom_north),
                "dom_west": float(r_dom_west),
                "dom_east": float(r_dom_east),
                "layers": [k for k, _ in raster_layers],
            },
            separators=(",", ":"),
        ).encode("utf-8")
        tmp_raster: Path | None = None
        try:
            tmp_raster = rasters_dir / f".nowcast_ar128.bin.{os.getpid()}.tmp"
            with open(tmp_raster, "wb") as rfh:
                rfh.write(b"HWN1")
                rfh.write(struct.pack("<I", len(hdr_bytes)))
                rfh.write(hdr_bytes)
                for _k, plane in raster_layers:
                    rfh.write(np.asarray(plane, dtype="<f4").reshape(-1).tobytes())
                rfh.flush()
            os.replace(tmp_raster, raster_out)
            tmp_raster = None
        finally:
            if tmp_raster is not None:
                try:
                    tmp_raster.unlink(missing_ok=True)
                except OSError:
                    pass
    except Exception as rexc:
        print(f"[nowcast_worker] warning: failed writing nowcast_ar128.bin: {rexc}", file=sys.stderr)

    frame_meta = []
    max_dbz_2h_ar = 0.0
    max_prob35_2h_ar = 0.0
    max_prob45_2h_ar = 0.0
    rain_2h_acc = np.zeros((ar_r1 - ar_r0, ar_c1 - ar_c0), dtype=np.float32)

    # Hoist Web-Mercator sampling grid ONCE and render all 9 HD 1120×960 indexed PNGs (+ 8 LINDA-P P(Z>=35) PNGs) concurrently!
    # Frame 0 ("Now") renders from native 1 km MRMS (640×880) when available; future frames render exact AI outputs with smooth bicubic upsampling.
    merc_grid = _build_mercator_grid()
    png_jobs = [
        (
            "dbz",
            native_now_dbz if (offset_min == 0 and native_now_dbz is not None) else arr,
            img_dir / f"nowcast_{run_tag}_p{offset_min:03d}.png",
            offset_min > 0,
        )
        for offset_min, arr in all_frames
    ] + [
        (
            "prob35",
            all_prob35[idx_f],
            img_dir / f"nowcast_{run_tag}_prob35_p{offset_min:03d}.png",
            False,
        )
        for idx_f, (offset_min, _arr) in enumerate(all_frames)
        if offset_min > 0
    ]

    def _exec_png_job(job):
        kind, grid_arr, path_out, bic = job
        if kind == "prob35":
            render_prob_web_mercator_png(grid_arr, path_out, merc_grid)
        else:
            render_web_mercator_png(grid_arr, path_out, merc_grid, bicubic=bic)

    with ThreadPoolExecutor(max_workers=4) as png_ex:
        list(png_ex.map(_exec_png_job, png_jobs))

    # Prune old nowcast PNGs (> 70 min old, safely exceeding Rust's 60m bounded-stale fallback!) AFTER rendering new tiles
    post_ts = time.time()
    for old in img_dir.glob("nowcast_*.png"):
        try:
            if post_ts - old.stat().st_mtime > 4200:
                old.unlink()
        except OSError:
            pass

    for idx_f, (offset_min, arr) in enumerate(all_frames):
        fname = f"nowcast_{run_tag}_p{offset_min:03d}.png"
        prob_fname = f"nowcast_{run_tag}_prob35_p{offset_min:03d}.png" if offset_min > 0 else None

        ar_sub = arr[ar_r0:ar_r1, ar_c0:ar_c1]
        f_max = float(ar_sub.max())
        p35_max = round(float(all_prob35[idx_f][ar_r0:ar_r1, ar_c0:ar_c1].max()) * 100.0, 1)
        p45_max = round(float(all_prob45[idx_f][ar_r0:ar_r1, ar_c0:ar_c1].max()) * 100.0, 1)
        if offset_min > 0:
            max_dbz_2h_ar = max(max_dbz_2h_ar, f_max)
            max_prob35_2h_ar = max(max_prob35_2h_ar, p35_max)
            max_prob45_2h_ar = max(max_prob45_2h_ar, p45_max)
            r_mm_hr = all_rain_rates_mm_hr[idx_f][ar_r0:ar_r1, ar_c0:ar_c1]
            rain_2h_acc += (r_mm_hr * 0.25) / 25.4

        vdt = base_dt + timedelta(minutes=offset_min)
        frame_meta.append({
            "offset_min": offset_min,
            "label": "Now" if offset_min == 0 else f"+{offset_min}m",
            "valid_time_utc": vdt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "valid_label_ct": format_ct_time(vdt),
            "image_url": f"/api/radar/image/{fname}",
            "prob35_image_url": f"/api/radar/image/{prob_fname}" if prob_fname else None,
            "max_dbz": round(f_max, 1),
            "max_prob_35dbz_pct": p35_max,
            "max_prob_45dbz_pct": p45_max,
        })

    motion_label, motion_mph = estimate_storm_motion(vel_np, frames_dbz[-1])
    ar_cur = frames_dbz[-1][ar_r0:ar_r1, ar_c0:ar_c1]
    ar_fut_max = pred_dbz[:, ar_r0:ar_r1, ar_c0:ar_c1].max(axis=0)
    rain_cov_pct = round(float((ar_fut_max >= 20.0).mean() * 100.0), 1)
    storm_cov_pct = round(float((ar_fut_max >= 35.0).mean() * 100.0), 1)
    peak_rain_2h = round(float(rain_2h_acc.max()), 2)

    verified = None
    if args.metrics and Path(args.metrics).exists():
        try:
            m = json.loads(Path(args.metrics).read_text())
            verified = {
                "unseen_csi_20": m.get("heeler_ai", {}).get("csi_20"),
                "unseen_csi_35": m.get("heeler_ai", {}).get("csi_35"),
                "unseen_csi_45": m.get("heeler_ai", {}).get("csi_45"),
                "optical_flow_csi_20": m.get("optical_flow", {}).get("csi_20"),
                "optical_flow_csi_35": m.get("optical_flow", {}).get("csi_35"),
                "wet_mae_dbz": m.get("heeler_ai", {}).get("wet_mae_dbz"),
                "outbreaks_trained": m.get("train_days"),
                "ci_recall_35": m.get("heeler_ai", {}).get("ci_recall_35"),
                "v1_csi_20": m.get("heeler_ai_v1", {}).get("csi_20"),
                "v1_csi_35": m.get("heeler_ai_v1", {}).get("csi_35"),
                "v1_csi_45": m.get("heeler_ai_v1", {}).get("csi_45"),
                "v1_ci_recall_35": m.get("heeler_ai_v1", {}).get("ci_recall_35"),
                "goes_pre_radar_ci_auc": m.get("goes_pre_radar_ci", {}).get("ml_auc"),
                "linda_p_bss_35": m.get("linda_p_stochastic", {}).get("bss_35_vs_det"),
                "linda_p_auc_35": m.get("linda_p_stochastic", {}).get("auc_35"),
                "linda_p_bss_45": m.get("linda_p_stochastic", {}).get("bss_45_vs_det"),
                "linda_p_auc_45": m.get("linda_p_stochastic", {}).get("auc_45"),
            }
        except Exception:
            pass

    result = {
        "model": (
            f"ArkansasRadarNowcastNet v{model_ver} (Heeler AI 0–2 Hr 3-Model Ensemble Multi-Sensor Nowcaster)"
            if model_ver >= 3
            else (
                f"ArkansasRadarNowcastNet v{model_ver} (Heeler AI 0–2 Hr Multi-Sensor NEXRAD + GOES-19 Nowcaster)"
                if model_ver >= 2
                else "ArkansasRadarNowcastNet v1 (Heeler AI 0–2 Hr NEXRAD Nowcaster)"
            )
        ),
        "source": source_lbl,
        "goes_fused": goes_fused_live,
        "base_time_utc": base_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_label_ct": format_ct_time(base_dt),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inference_ms": inf_ms,
        "total_ms": int(round((time.time() - t0) * 1000)),
        "bounds": [[DISP_SOUTH, DISP_WEST], [DISP_NORTH, DISP_EAST]],
        "summary": {
            "storm_motion": motion_label,
            "storm_speed_mph": motion_mph,
            "current_max_dbz_ar": round(float(ar_cur.max()), 1),
            "forecast_max_dbz_ar": round(max_dbz_2h_ar, 1),
            "max_prob_35dbz_2h_pct": round(max_prob35_2h_ar, 1),
            "max_prob_45dbz_2h_pct": round(max_prob45_2h_ar, 1),
            "rain_coverage_2h_pct": rain_cov_pct,
            "storm_coverage_2h_pct": storm_cov_pct,
            "peak_2h_rain_in": peak_rain_2h,
        },
        "verified_metrics": verified,
        "frames": frame_meta,
    }
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
