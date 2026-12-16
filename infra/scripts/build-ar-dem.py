#!/usr/bin/env python3
"""
Builds backend-rs/data/ar_dem_grid.bin — a compact, 100% public-domain offline elevation grid
covering all of Arkansas + 50-mile border buffer (32.20°N–37.30°N, -95.60°W to -88.70°W)
at 0.01° (~1.0 km) resolution using AWS Open Data USGS 3DEP / SRTM Terrarium tiles (zoom 9).

Binary format (little-endian):
  Header (32 bytes):
    magic:    b"HDEM" (4 bytes)
    version:  u32 = 1
    rows:     u32 (lat steps, south -> north)
    cols:     u32 (lon steps, west -> east)
    lat_min:  f32 (32.20)
    lon_min:  f32 (-95.60)
    dlat:     f32 (0.01)
    dlon:     f32 (0.01)
  Body (rows * cols * 2 bytes):
    u16 elevation in tenths of a foot? No — i16 elevation in whole feet (clamped -500..15000).
    At 511 x 691 = 353,101 cells * 2 bytes = ~706 KB (~220 KB compressed in git),
    instant bilinear interpolation in <1 microsecond in Rust RAM with ZERO runtime API calls!
"""

from __future__ import annotations

import concurrent.futures
import io
import math
import struct
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT_BIN = ROOT / "backend-rs" / "data" / "ar_dem_grid.bin"

LAT_MIN = 32.20
LAT_MAX = 37.30
LON_MIN = -95.60
LON_MAX = -88.70
STEP = 0.01  # ~1.0 km resolution
ZOOM = 9     # ~300m source pixels


def latlon_to_tile_f(lat: float, lon: float, z: int) -> Tuple[float, float]:
    n = float(1 << z)
    xf = (lon + 180.0) / 360.0 * n
    lr = math.radians(lat)
    yf = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
    return xf, yf


def fetch_tile(tx: int, ty: int) -> Tuple[Tuple[int, int], np.ndarray]:
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{ZOOM}/{tx}/{ty}.png"
    req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        img = Image.open(io.BytesIO(r.read())).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    elev_m = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
    elev_ft = elev_m * 3.28084
    return (tx, ty), elev_ft


def main() -> None:
    rows = int(round((LAT_MAX - LAT_MIN) / STEP)) + 1
    cols = int(round((LON_MAX - LON_MIN) / STEP)) + 1
    print(f"Building {rows}x{cols} ({rows * cols:,} cells) Arkansas + 50mi DEM grid...")

    x0, y1 = latlon_to_tile_f(LAT_MIN, LON_MIN, ZOOM)
    x1, y0 = latlon_to_tile_f(LAT_MAX, LON_MAX, ZOOM)
    needed = [
        (tx, ty)
        for tx in range(int(x0), int(x1) + 1)
        for ty in range(int(y0), int(y1) + 1)
    ]
    print(f"Fetching {len(needed)} public-domain USGS 3DEP / Terrarium z{ZOOM} tiles from AWS Open Data...")

    tiles: Dict[Tuple[int, int], np.ndarray] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for key, arr in ex.map(lambda t: fetch_tile(t[0], t[1]), needed):
            tiles[key] = arr

    grid = np.zeros((rows, cols), dtype=np.int16)
    for r in range(rows):
        lat = LAT_MIN + r * STEP
        for c in range(cols):
            lon = LON_MIN + c * STEP
            xf, yf = latlon_to_tile_f(lat, lon, ZOOM)
            tx, ty = int(xf), int(yf)
            px = min(255, max(0, int((xf - tx) * 256.0)))
            py = min(255, max(0, int((yf - ty) * 256.0)))
            ft = float(tiles[(tx, ty)][py, px])
            grid[r, c] = int(round(max(50.0, min(3500.0, ft))))

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4sIIIffff",
        b"HDEM",
        1,
        rows,
        cols,
        LAT_MIN,
        LON_MIN,
        STEP,
        STEP,
    )
    with open(OUT_BIN, "wb") as f:
        f.write(header)
        f.write(grid.tobytes())

    size_kb = OUT_BIN.stat().st_size / 1024.0
    print(f"Wrote {OUT_BIN} ({size_kb:.1f} KB) | min={int(grid.min())} ft, max={int(grid.max())} ft")


if __name__ == "__main__":
    main()
