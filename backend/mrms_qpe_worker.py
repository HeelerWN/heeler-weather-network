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
    "KORK": (34.833, -92.259),
    "KCXW": (35.019, -92.558),
    "KLRF": (34.917, -92.147),
    "KSUZ": (34.591, -92.479),
    "KBDQ": (35.137, -92.710),
    "KHOT": (34.478, -93.096),
    "KADF": (34.100, -93.066),
    "KMEZ": (34.545, -94.203),
    "KDEQ": (34.047, -94.399),
    "KTXK": (33.454, -93.991),
    "KCDH": (33.623, -92.763),
    "KELD": (33.221, -92.813),
    "KPBF": (34.175, -91.935),
    "KSGT": (34.599, -91.575),
    "KLLQ": (33.636, -91.751),
    "KDRP": (35.140, -90.674),
    "KAWM": (35.135, -90.234),
    "KJBR": (35.836, -90.644),
    "KHKA": (35.940, -89.831),
    "KARG": (36.125, -90.925),
    "KBVX": (35.726, -91.647),
    "KBPK": (36.369, -92.470),
    "KHRO": (36.262, -93.155),
    "KRUE": (35.258, -93.095),
    "KFSM": (35.337, -94.367),
    "KFYV": (36.005, -94.170),
    "KASG": (36.176, -94.119),
    "KROG": (36.372, -94.107),
    "KXNA": (36.282, -94.307),
    "KSLG": (36.192, -94.491),
}

S3_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
MAX_GZ_BYTES = 25 * 1024 * 1024


def find_mrms_24h_key(target_date_str: str) -> str | None:
    """
    For an Arkansas CST/CDT calendar date (YYYY-MM-DD), the 24-hour QPE ending at
    midnight Central Time (05:00 UTC during CDT Mar-Nov, 06:00 UTC during CST Nov-Mar)
    matches the local calendar day exactly. Never falls back to late next-day hours!
    """
    from zoneinfo import ZoneInfo

    dt = datetime.strptime(target_date_str, "%Y-%m-%d")
    ct_end = datetime(dt.year, dt.month, dt.day, 0, 0, tzinfo=ZoneInfo("America/Chicago")) + timedelta(days=1)
    utc_end = ct_end.astimezone(ZoneInfo("UTC"))
    exact_hh = f"{utc_end.hour:02d}0000"
    next_day = utc_end.strftime("%Y%m%d")
    same_day = dt.strftime("%Y%m%d")
    prefer_next = (exact_hh, "050000", "060000", "070000", "040000", "080000")

    for ymd, prefer_hours in [
        (next_day, prefer_next),
        (same_day, ("230000", "220000", "210000")),
    ]:
        prefix = f"CONUS/MultiSensor_QPE_24H_Pass2_00.00/{ymd}/"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=40"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                xml_bytes = resp.read(MAX_XML_BYTES + 1)
            root = _safe_parse_xml(xml_bytes)
        except Exception:
            continue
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
    return None


def sample_mrms_grib2(key: str) -> dict[str, float]:
    url = f"{S3_BASE}/{key}"
    req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        gz_bytes = resp.read(MAX_GZ_BYTES + 1)
    if len(gz_bytes) > MAX_GZ_BYTES:
        raise ValueError(f"MRMS gzip payload exceeded safety cap ({MAX_GZ_BYTES} bytes)")

    raw_grib = _safe_gunzip(gz_bytes)
    gid = eccodes.codes_new_from_message(raw_grib)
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


def find_mrms_rqi_key(target_date_str: str) -> str | None:
    """Locate MRMS 1 km RadarQualityIndex_00.00 (RQI in [0, 1]) near midday CT (18Z) of target_date
    to guard against Ozark/Ouachita beam-blockage contamination in QPF verification."""
    dt = datetime.strptime(target_date_str, "%Y-%m-%d")
    ymd = dt.strftime("%Y%m%d")
    prefix = f"CONUS/RadarQualityIndex_00.00/{ymd}/"
    urls = [
        f"{S3_BASE}/?list-type=2&prefix={prefix}&start-after={prefix}MRMS_RadarQualityIndex_00.00_{ymd}-180000.grib2.gz&max-keys=30",
        f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=30",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                xml_bytes = resp.read(MAX_XML_BYTES + 1)
            root = _safe_parse_xml(xml_bytes)
            keys = [el.text for el in root.iter() if el.tag.endswith("Key") and el.text and el.text.endswith(".grib2.gz")]
            if keys:
                return keys[-1]
        except Exception:
            continue
    return None


def sample_mrms_rqi(key: str) -> dict[str, float]:
    """Sample MRMS Radar Quality Index (0.0=blocked, 1.0=unobstructed) at each Arkansas hub."""
    url = f"{S3_BASE}/{key}"
    req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        gz_bytes = resp.read(MAX_GZ_BYTES + 1)
    if len(gz_bytes) > MAX_GZ_BYTES:
        return {}
    raw_grib = _safe_gunzip(gz_bytes)
    gid = eccodes.codes_new_from_message(raw_grib)
    if gid is None:
        return {}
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
            v = float(vals[r, c])
            if 0.0 <= v <= 1.0:
                out[stn] = round(v, 2)
            elif math.isfinite(v) and v < 0.0:
                # MRMS -3.0 sentinel marks complete radar-coverage blockage/holes -> reject cleanly under >= 0.35 gate!
                out[stn] = 0.0
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: mrms_qpe_worker.py YYYY-MM-DD"}, allow_nan=False))
        return 1
    target_date = sys.argv[1].strip()
    key = find_mrms_24h_key(target_date)
    if not key:
        print(json.dumps({"target_date": target_date, "mrms_key": None, "stations": {}, "station_rqi": {}}, allow_nan=False))
        return 0
    stations = sample_mrms_grib2(key)
    rqi_key = find_mrms_rqi_key(target_date)
    try:
        station_rqi = sample_mrms_rqi(rqi_key) if rqi_key else {}
    except Exception:
        station_rqi = {}
    # Guard against severely beam-blocked Ozark/Ouachita pixels (RQI < 0.35) where QPE underestimates by >40%
    filtered_stations = {
        stn: val for stn, val in stations.items()
        if station_rqi.get(stn, 1.0) >= 0.35
    }
    print(json.dumps({
        "target_date": target_date,
        "mrms_key": key,
        "rqi_key": rqi_key,
        "stations": filtered_stations,
        "station_rqi": station_rqi,
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
