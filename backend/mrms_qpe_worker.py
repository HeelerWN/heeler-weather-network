#!/usr/bin/env python3
"""
NOAA MRMS 1 km Multi-Sensor QPE (24-Hour Pass2 Radar+Gauge Rainfall) Sampler.
100% FOSS / Open AWS Data (`noaa-mrms-pds`) for Arkansas QPF Verification (#6).

Usage:
  python3 mrms_qpe_worker.py YYYY-MM-DD

Outputs JSON to stdout:
  {
    "target_date": "2026-12-19",
    "mrms_key": "CONUS/MultiSensor_QPE_24H_Pass2_00.00/...",
    "stations": { "KLIT": 0.00, "KSRC": 0.00, ... }
  }
"""

import gzip
import io
import json
import os
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import eccodes
import numpy as np

MAX_XML_BYTES = 4 * 1024 * 1024
MAX_GRIB_BYTES = 128 * 1024 * 1024


def _safe_parse_xml(raw: bytes) -> ET.Element:
    if len(raw) > MAX_XML_BYTES or b"<!DOCTYPE" in raw[:4096].upper() or b"<!ENTITY" in raw[:4096].upper():
        raise ValueError("Unsafe or oversized S3 XML response")
    return ET.fromstring(raw)


def _safe_gunzip(gz_bytes: bytes) -> bytes:
    with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes)) as gz:
        out = gz.read(MAX_GRIB_BYTES + 1)
    if len(out) > MAX_GRIB_BYTES:
        raise ValueError("Decompressed GRIB2 exceeds safety limit")
    return out

HUBS = {
    "KLIT": (34.727, -92.236),
    "KSRC": (35.211, -91.737),
    "KXNA": (36.282, -94.307),
    "KFSM": (35.337, -94.367),
    "KJBR": (35.836, -90.644),
    "KHOT": (34.478, -93.096),
    "KPBF": (34.175, -91.935),
    "KTXK": (33.454, -93.991),
    "KELD": (33.221, -92.813),
    "KHRO": (36.262, -93.155),
}

S3_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"


def find_mrms_24h_key(target_date_str: str) -> str | None:
    """
    For an Arkansas CST/CDT calendar date (YYYY-MM-DD), the 24-hour QPE ending at
    06:00 UTC the next morning (midnight CST) matches the local calendar day best.
    Falls back to the latest available Pass2 file on that next morning (05Z-12Z) or late target_date.
    """
    dt = datetime.strptime(target_date_str, "%Y-%m-%d")
    next_day = (dt + timedelta(days=1)).strftime("%Y%m%d")
    same_day = dt.strftime("%Y%m%d")

    for ymd, prefer_hours in [
        (next_day, ("060000", "050000", "070000", "120000")),
        (same_day, ("230000", "220000", "180000")),
    ]:
        prefix = f"CONUS/MultiSensor_QPE_24H_Pass2_00.00/{ymd}/"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=40"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                xml_bytes = resp.read(MAX_XML_BYTES + 1)
        except Exception:
            continue
        root = _safe_parse_xml(xml_bytes)
        keys = []
        for elem in root.iter():
            if elem.tag.endswith("Key") and elem.text and elem.text.endswith(".grib2.gz"):
                keys.append(elem.text)
        if not keys:
            continue
        for hh in prefer_hours:
            for k in keys:
                if f"-{hh}." in k:
                    return k
        return keys[-1]
    return None


def sample_mrms_grib2(key: str) -> dict[str, float]:
    url = f"{S3_BASE}/{key}"
    req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        gz_bytes = resp.read()

    raw_grib = _safe_gunzip(gz_bytes)
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
        tf.write(raw_grib)
        tmp_path = tf.name

    try:
        with open(tmp_path, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                raise RuntimeError("Empty MRMS GRIB2 file")
            try:
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                lat_first = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lat_last = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                lon_first = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                lon_last = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
                vals = eccodes.codes_get_values(gid).reshape((nj, ni))
            finally:
                eccodes.codes_release(gid)

        # Normalize longitudes to [-180, 180]
        if lon_first > 180.0:
            lon_first -= 360.0
        if lon_last > 180.0:
            lon_last -= 360.0

        dlat = (lat_last - lat_first) / max(1, nj - 1)
        dlon = (lon_last - lon_first) / max(1, ni - 1)

        out: dict[str, float] = {}
        for stn, (lat, lon) in HUBS.items():
            r = int(round((lat - lat_first) / dlat))
            c = int(round((lon - lon_first) / dlon))
            if 0 <= r < nj and 0 <= c < ni:
                # Sample 3x3 (~3 km) neighborhood median to suppress single-pixel radar clutter
                r0, r1 = max(0, r - 1), min(nj, r + 2)
                c0, c1 = max(0, c - 1), min(ni, c + 2)
                patch = vals[r0:r1, c0:c1]
                valid = patch[(patch >= 0.0) & (patch < 1500.0)]
                if valid.size == 0:
                    continue
                mm = float(np.median(valid))
                out[stn] = round(mm / 25.4, 3)
        return out
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: mrms_qpe_worker.py YYYY-MM-DD"}))
        return 1
    target_date = sys.argv[1].strip()
    key = find_mrms_24h_key(target_date)
    if not key:
        print(json.dumps({"target_date": target_date, "mrms_key": None, "stations": {}}))
        return 0
    stations = sample_mrms_grib2(key)
    print(json.dumps({"target_date": target_date, "mrms_key": key, "stations": stations}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
