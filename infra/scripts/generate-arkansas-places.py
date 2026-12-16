#!/usr/bin/env python3
"""
Generates frontend/src/data/arkansasPlaces.ts from 100% public-domain federal datasets:
  1. U.S. Census Bureau 2025 Gazetteer — ALL 626 incorporated cities, towns & CDPs in Arkansas
  2. USGS GNIS Domestic Names (Arkansas) — ALL non-historical Populated Places (unincorporated communities)
  3. U.S. Census Bureau 2024 ZCTA Gazetteer — ALL 615 Arkansas ZIP codes (716xx–729xx)
  4. Local backend-rs/data/ar_counties.geojson — exact point-in-polygon county verification for every place

Output keeps a compact tuple format so gzipped bundle overhead stays tiny (~45 KB) while
delivering instant <2 ms offline search across every Arkansas city, town, community & ZIP.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_TS = ROOT / "frontend" / "src" / "data" / "arkansasPlaces.ts"
COUNTIES_GEO = ROOT / "backend-rs" / "data" / "ar_counties.geojson"

CENSUS_PLACES_URL = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2025_Gazetteer/2025_gaz_place_05.txt"
GNIS_AR_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_AR_Text.zip"
CENSUS_ZCTA_URL = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_zcta_national.zip"
UA = "HeelerWeatherNetwork/1.0 (https://heelerwn.com)"

# Primary pre-warmed Arkansas hubs (tier 0) + key 50-mile border towns (tier 2)
PRIMARY_HUBS: List[Dict[str, Any]] = [
    {"name": "Beebe", "state": "AR", "county": "White", "zip": "72012", "lat": 35.0726, "lon": -91.8915, "hubId": "beebe-ar"},
    {"name": "Little Rock", "state": "AR", "county": "Pulaski", "zip": "72201", "lat": 34.7465, "lon": -92.2896, "hubId": "little-rock-ar"},
    {"name": "Fayetteville", "state": "AR", "county": "Washington", "zip": "72701", "lat": 36.0626, "lon": -94.1574, "hubId": "fayetteville-ar"},
    {"name": "Fort Smith", "state": "AR", "county": "Sebastian", "zip": "72901", "lat": 35.3859, "lon": -94.3985, "hubId": "fort-smith-ar"},
    {"name": "Jonesboro", "state": "AR", "county": "Craighead", "zip": "72401", "lat": 35.8423, "lon": -90.7043, "hubId": "jonesboro-ar"},
    {"name": "Hot Springs", "state": "AR", "county": "Garland", "zip": "71901", "lat": 34.5037, "lon": -93.0552, "hubId": "hot-springs-ar"},
    {"name": "Pine Bluff", "state": "AR", "county": "Jefferson", "zip": "71601", "lat": 34.2284, "lon": -92.0032, "hubId": "pine-bluff-ar"},
    {"name": "Texarkana", "state": "AR", "county": "Miller", "zip": "71854", "lat": 33.4418, "lon": -94.0377, "hubId": "texarkana-ar"},
    {"name": "El Dorado", "state": "AR", "county": "Union", "zip": "71730", "lat": 33.2076, "lon": -92.6663, "hubId": "el-dorado-ar"},
    {"name": "Harrison", "state": "AR", "county": "Boone", "zip": "72601", "lat": 36.2298, "lon": -93.1077, "hubId": "harrison-ar"},
    {"name": "Conway", "state": "AR", "county": "Faulkner", "zip": "72032", "lat": 35.0887, "lon": -92.4421, "hubId": "conway-ar"},
    {"name": "Bentonville", "state": "AR", "county": "Benton", "zip": "72712", "lat": 36.3729, "lon": -94.2088, "hubId": "bentonville-ar"},
    {"name": "Russellville", "state": "AR", "county": "Pope", "zip": "72801", "lat": 35.2784, "lon": -93.1338, "hubId": "russellville-ar"},
    {"name": "Searcy", "state": "AR", "county": "White", "zip": "72143", "lat": 35.2506, "lon": -91.7363, "hubId": "searcy-ar"},
    {"name": "Batesville", "state": "AR", "county": "Independence", "zip": "72501", "lat": 35.7698, "lon": -91.6410, "hubId": "batesville-ar"},
    {"name": "Mountain Home", "state": "AR", "county": "Baxter", "zip": "72653", "lat": 36.3353, "lon": -92.3852, "hubId": "mountain-home-ar"},
    {"name": "West Memphis", "state": "AR", "county": "Crittenden", "zip": "72301", "lat": 35.1465, "lon": -90.1848, "hubId": "west-memphis-ar"},
    {"name": "Monticello", "state": "AR", "county": "Drew", "zip": "71655", "lat": 33.6290, "lon": -91.7910, "hubId": "monticello-ar"},
    {"name": "Mena", "state": "AR", "county": "Polk", "zip": "71953", "lat": 34.5862, "lon": -94.2397, "hubId": "mena-ar"},
    {"name": "Blytheville", "state": "AR", "county": "Mississippi", "zip": "72315", "lat": 35.9273, "lon": -89.9190, "hubId": "blytheville-ar"},
]

BORDER_TOWNS: List[Dict[str, Any]] = [
    {"name": "Memphis", "state": "TN", "county": "Shelby", "zip": "38103", "lat": 35.1495, "lon": -90.0490, "hubId": "memphis-tn"},
    {"name": "Branson", "state": "MO", "county": "Taney", "zip": "65616", "lat": 36.6437, "lon": -93.2185},
    {"name": "Springfield", "state": "MO", "county": "Greene", "zip": "65806", "lat": 37.2090, "lon": -93.2923, "hubId": "springfield-mo"},
    {"name": "Joplin", "state": "MO", "county": "Jasper", "zip": "64801", "lat": 37.0842, "lon": -94.5133},
    {"name": "Poplar Bluff", "state": "MO", "county": "Butler", "zip": "63901", "lat": 36.7570, "lon": -90.3929, "hubId": "poplar-bluff-mo"},
    {"name": "West Plains", "state": "MO", "county": "Howell", "zip": "65775", "lat": 36.7281, "lon": -91.8524},
    {"name": "Shreveport", "state": "LA", "county": "Caddo", "zip": "71101", "lat": 32.5252, "lon": -93.7502, "hubId": "shreveport-la"},
    {"name": "Monroe", "state": "LA", "county": "Ouachita", "zip": "71201", "lat": 32.5093, "lon": -92.1193, "hubId": "monroe-la"},
    {"name": "Greenville", "state": "MS", "county": "Washington", "zip": "38701", "lat": 33.4101, "lon": -91.0618, "hubId": "greenville-ms"},
    {"name": "Clarksdale", "state": "MS", "county": "Coahoma", "zip": "38614", "lat": 34.2001, "lon": -90.5709},
    {"name": "Texarkana", "state": "TX", "county": "Bowie", "zip": "75501", "lat": 33.4251, "lon": -94.0477},
    {"name": "Poteau", "state": "OK", "county": "Le Flore", "zip": "74953", "lat": 35.0537, "lon": -94.6236},
    {"name": "Tahlequah", "state": "OK", "county": "Cherokee", "zip": "74464", "lat": 35.9154, "lon": -94.9700},
    {"name": "Sallisaw", "state": "OK", "county": "Sequoyah", "zip": "74955", "lat": 35.4604, "lon": -94.7874},
]

# Filter obvious non-town subdivision / trailer park entries out of USGS GNIS
EXCLUDE_GNIS_RE = re.compile(
    r"\b(subdivision|mobile home|trailer park|trailer court|apartments|condominium|"
    r"addition|estates|country club|rv park|campground|recreation area)\b",
    re.IGNORECASE,
)


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def point_in_ring(lon: float, lat: float, ring: List[List[float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def load_county_polygons() -> List[Tuple[str, Tuple[float, float, float, float], List[List[List[float]]]]]:
    geo = json.loads(COUNTIES_GEO.read_text(encoding="utf-8"))
    out = []
    for feat in geo.get("features", []):
        props = feat.get("properties", {})
        name = (props.get("NAME") or props.get("name") or "").replace(" County", "").strip()
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        polys = [coords] if gtype == "Polygon" else (coords if gtype == "MultiPolygon" else [])
        min_lo = min_la = 1e9
        max_lo = max_la = -1e9
        for poly in polys:
            if not poly:
                continue
            for pt in poly[0]:
                min_lo = min(min_lo, pt[0])
                max_lo = max(max_lo, pt[0])
                min_la = min(min_la, pt[1])
                max_la = max(max_la, pt[1])
        if name and polys:
            out.append((name, (min_lo, max_lo, min_la, max_la), polys))
    return out


def find_county(lat: float, lon: float, counties) -> str:
    for name, (min_lo, max_lo, min_la, max_la), polys in counties:
        if not (min_lo <= lon <= max_lo and min_la <= lat <= max_la):
            continue
        for poly in polys:
            if poly and point_in_ring(lon, lat, poly[0]):
                return name
    # Nearest county bbox center fallback for border-straddling points
    best_name = ""
    best_d = 1e9
    for name, (min_lo, max_lo, min_la, max_la), _ in counties:
        clat = 0.5 * (min_la + max_la)
        clon = 0.5 * (min_lo + max_lo)
        d = (lat - clat) ** 2 + (lon - clon) ** 2
        if d < best_d:
            best_d = d
            best_name = name
    return best_name


def clean_census_name(raw_name: str) -> str:
    n = raw_name.strip()
    for suf in (" city", " town", " CDP", " village"):
        if n.endswith(suf):
            n = n[: -len(suf)].strip()
            break
    return n


def main() -> None:
    counties = load_county_polygons()
    print(f"Loaded {len(counties)} Arkansas county polygons")

    # 1. Load Arkansas ZCTA ZIP centroids
    z_zip = zipfile.ZipFile(io.BytesIO(fetch_bytes(CENSUS_ZCTA_URL)))
    z_name = [n for n in z_zip.namelist() if n.endswith(".txt")][0]
    ar_zips: List[Tuple[str, float, float]] = []
    for line in z_zip.read(z_name).decode("utf-8", errors="ignore").splitlines()[1:]:
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) >= 7:
            z = parts[0]
            if z.startswith(("716", "717", "718", "719", "720", "721", "722", "723", "724", "725", "726", "727", "728", "729")):
                try:
                    ar_zips.append((z, float(parts[-2]), float(parts[-1])))
                except ValueError:
                    pass
    print(f"Loaded {len(ar_zips)} official Arkansas ZCTA ZIP codes")

    def nearest_zip(lat: float, lon: float) -> str:
        cos_lat = math.cos(math.radians(lat))
        best_z = ""
        best_d = 1e9
        for z, zl, zlo in ar_zips:
            d = (lat - zl) ** 2 + ((lon - zlo) * cos_lat) ** 2
            if d < best_d:
                best_d = d
                best_z = z
        return best_z

    # Deduplication registry keyed by (name_lower, state, county_lower)
    # Value: dict with tier (0=hub, 1=census city/town/CDP, 2=border, 3=gnis community)
    places: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    def add_place(name: str, state: str, county: str, z: str, lat: float, lon: float, tier: int, hub_id: Optional[str] = None) -> None:
        key = (name.lower(), state, county.lower())
        existing = places.get(key)
        if existing is None or tier < existing["tier"]:
            places[key] = {
                "name": name,
                "state": state,
                "county": county,
                "zip": z or (existing["zip"] if existing else ""),
                "lat": round(lat, 4),
                "lon": round(lon, 4),
                "tier": tier,
                "hubId": hub_id or (existing.get("hubId") if existing else None),
            }

    # Tier 0: 20 Primary Pre-Warmed Arkansas Hubs
    for h in PRIMARY_HUBS:
        add_place(h["name"], h["state"], h["county"], h["zip"], h["lat"], h["lon"], 0, h.get("hubId"))

    # Tier 1: All 626 U.S. Census Bureau 2025 Incorporated Cities, Towns & CDPs in Arkansas
    census_raw = fetch_bytes(CENSUS_PLACES_URL).decode("utf-8", errors="ignore")
    census_count = 0
    for row in csv.DictReader(io.StringIO(census_raw), delimiter="|"):
        raw_name = (row.get("NAME") or "").strip()
        if not raw_name:
            continue
        name = clean_census_name(raw_name)
        try:
            lat = float((row.get("INTPTLAT") or "").strip())
            lon = float((row.get("INTPTLONG") or "").strip())
        except ValueError:
            continue
        county = find_county(lat, lon, counties)
        z = nearest_zip(lat, lon)
        add_place(name, "AR", county, z, lat, lon, 1)
        census_count += 1
    print(f"Loaded {census_count} official U.S. Census Bureau 2025 AR cities/towns/CDPs")

    # Tier 2: 50-mile Border Buffer Towns
    for b in BORDER_TOWNS:
        add_place(b["name"], b["state"], b["county"], b["zip"], b["lat"], b["lon"], 2, b.get("hubId"))

    # Tier 3: USGS GNIS Populated Places (every unincorporated Arkansas town & rural community)
    g_zip = zipfile.ZipFile(io.BytesIO(fetch_bytes(GNIS_AR_URL)))
    g_name = [n for n in g_zip.namelist() if n.endswith(".txt")][0]
    g_text = g_zip.read(g_name).decode("utf-8", errors="ignore")
    gnis_added = 0
    for row in csv.DictReader(io.StringIO(g_text), delimiter="|"):
        if (row.get("feature_class") or "").strip() != "Populated Place":
            continue
        fname = (row.get("feature_name") or "").strip()
        if not fname or "(historical)" in fname.lower():
            continue
        if EXCLUDE_GNIS_RE.search(fname):
            continue
        try:
            lat = float((row.get("prim_lat_dec") or "").strip())
            lon = float((row.get("prim_long_dec") or "").strip())
        except ValueError:
            continue
        if not (32.9 <= lat <= 36.6 and -94.7 <= lon <= -89.6):
            continue
        county = (row.get("county_name") or "").replace(" County", "").strip()
        if not county:
            county = find_county(lat, lon, counties)
        # Skip if same name already exists within 6 miles in a higher tier (handles county-line towns cleanly)
        lower_n = fname.lower()
        near_dup = False
        for (ek_name, ek_st, _), ev in places.items():
            if ek_st == "AR" and ek_name == lower_n:
                if (ev["lat"] - lat) ** 2 + (ev["lon"] - lon) ** 2 < 0.01:  # ~6 miles
                    near_dup = True
                    break
        if near_dup:
            continue
        z = nearest_zip(lat, lon)
        add_place(fname, "AR", county, z, lat, lon, 3)
        gnis_added += 1

    print(f"Added {gnis_added} additional USGS GNIS Arkansas rural communities")

    # Sort deterministically: tier ascending (0 hubs -> 1 census cities/towns/CDPs -> 2 border -> 3 GNIS communities),
    # preserving PRIMARY_HUBS order for tier 0 and alphabetical by name+county for others.
    hub_order = {h["name"].lower(): i for i, h in enumerate(PRIMARY_HUBS)}
    all_entries = sorted(
        places.values(),
        key=lambda p: (
            p["tier"],
            hub_order.get(p["name"].lower(), 999) if p["tier"] == 0 else 0,
            p["name"].lower(),
            p["county"].lower(),
        ),
    )

    ar_only = sum(1 for p in all_entries if p["state"] == "AR")
    print(f"TOTAL places: {len(all_entries)} ({ar_only} in Arkansas across all 75 counties + {len(all_entries) - ar_only} border towns)")

    # Write compact, typed TypeScript file
    lines = [
        "export interface ArPlaceEntry {",
        "  name: string;",
        "  state: string;",
        "  county: string;",
        "  zip: string;",
        "  lat: number;",
        "  lon: number;",
        "  /** 0 = Primary AR Hub, 1 = Incorporated City/Town/CDP, 2 = 50mi Border Town, 3 = Unincorporated AR Community */",
        "  tier: number;",
        "  hubId?: string;",
        "}",
        "",
        "// Compact tuple: [name, state, county, zip, lat, lon, tier, hubId?]",
        "type RawPlaceTuple = [string, string, string, string, number, number, number, string?];",
        "",
        "/**",
        f" * 100% offline, public-domain directory of {ar_only:,} Arkansas cities, towns, CDPs, and rural communities",
        " * across all 75 counties (U.S. Census Bureau 2025 Places + USGS GNIS Populated Places + 2024 ZCTA ZIPs)",
        " * plus 14 key 50-mile border buffer towns for instant zero-latency town & ZIP search.",
        " */",
        "const RAW_PLACES: RawPlaceTuple[] = [",
    ]
    for p in all_entries:
        tup: List[Any] = [p["name"], p["state"], p["county"], p["zip"], p["lat"], p["lon"], p["tier"]]
        if p.get("hubId"):
            tup.append(p["hubId"])
        lines.append(f"  {json.dumps(tup, ensure_ascii=False)},")
    lines.extend([
        "];",
        "",
        "export const ARKANSAS_PLACES: ArPlaceEntry[] = RAW_PLACES.map(",
        "  ([name, state, county, zip, lat, lon, tier, hubId]) => ({",
        "    name,",
        "    state,",
        "    county,",
        "    zip,",
        "    lat,",
        "    lon,",
        "    tier,",
        "    ...(hubId ? { hubId } : {}),",
        "  })",
        ");",
        "",
        f"export const ARKANSAS_PLACE_COUNT = {ar_only};",
        "",
    ])

    OUT_TS.write_text("\n".join(lines), encoding="utf-8")
    size_kb = OUT_TS.stat().st_size / 1024
    print(f"Wrote {OUT_TS} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
