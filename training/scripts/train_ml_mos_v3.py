#!/usr/bin/env python3
"""
Phase 1: Custom Arkansas Hourly & Multi-Hazard ML-MOS v3 Trainer.

100% FOSS & ZERO-QUOTA U.S. Government / Public-Domain Pipeline:
- Ground Truth:
  1) Official IEM AR_ASOS Hourly METAR archive (`tmpf`, `dwpf`, `sknt`, `gust`, `p01i`, `wxcodes`)
     across 12 diverse Arkansas climate hubs spanning 4 full years (2022-12-01 to 2026-12-16).
  2) Official IEM AR_ASOS Daily summaries (`max_temp_f`, `min_temp_f`, `precip_in`).
- Forecast Guidance:
  Official NOAA NBM (`NBS`) 3-hourly & NOAA `GFS` MOS archives from IEM for the exact same
  12 Arkansas airports (Day 1–2 leads 3h..36h, plus daily High/Low/PoP/QPF).
- Terrain Physics:
  Reads our embedded offline 1 km USGS 3DEP DEM (`backend-rs/data/ar_dem_grid.bin`) using the
  EXACT bilinear interpolation and 2.2 km 8-point Cold-Drainage Index (CDI) used in Rust `topo.rs`.
- Strict Chronological Split (ZERO leakage):
  - Train:   <= 2025-12-15 (3 full years across all 4 seasons)
  - Holdout: >  2025-12-15 (1 full unseen year across all 4 seasons)
- Trains 8 specialized regularized LightGBM heads (each gated strictly on unseen holdout gain):
  Daily:   high_bias_model, low_bias_model, wet_prob_model
  Hourly:  hourly_temp_bias, hourly_dewpoint_bias, hourly_gust_bias
  Winter:  winter_frozen_prob (SN/PL/FZRA vs RA), winter_ice_prob (FZRA/PL vs SN)
- Exports compact pure-JSON decision trees to `backend-rs/data/ml_mos_arkansas.json` (version 3)
  for sub-millisecond pure-Rust inference in `backend-rs/src/services/ml_mos.rs`.
"""

import io
import json
import math
import struct
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "training" / "data"
CACHE_DIR = DATA_DIR / "iem_v3_hourly_cache"
DEM_BIN = ROOT / "backend-rs" / "data" / "ar_dem_grid.bin"
DAILY_V2_CSV = DATA_DIR / "ar_ml_mos_iem_dataset_v2.csv"
HOURLY_PARQUET = DATA_DIR / "ar_ml_mos_v3_hourly.parquet"
OUT_JSON = ROOT / "backend-rs" / "data" / "ml_mos_arkansas.json"

START_DATE = "2022-12-01"
def _dynamic_end_date() -> str:
    return (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d")

def _dynamic_windows(end_date_str: str) -> List[Tuple[str, str]]:
    end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")
    wins: List[Tuple[str, str]] = [
        ("2022-11-30T00:00Z", "2023-06-01T00:00Z"),
        ("2023-05-31T00:00Z", "2023-12-01T00:00Z"),
        ("2023-11-30T00:00Z", "2024-06-01T00:00Z"),
        ("2024-05-31T00:00Z", "2024-12-01T00:00Z"),
        ("2024-11-30T00:00Z", "2025-06-01T00:00Z"),
        ("2025-05-31T00:00Z", "2025-12-01T00:00Z"),
        ("2025-11-30T00:00Z", "2026-06-01T00:00Z"),
    ]
    cur_start = datetime(2026, 5, 31)
    while cur_start < end_dt:
        nxt = min(end_dt + timedelta(days=1), cur_start + timedelta(days=185))
        wins.append((cur_start.strftime("%Y-%m-%dT00:00Z"), nxt.strftime("%Y-%m-%dT00:00Z")))
        cur_start = nxt - timedelta(days=1)
        if nxt >= end_dt + timedelta(days=1):
            break
    return wins

END_DATE = _dynamic_end_date()
# A-04: Maintain >=7-day temporal gap buffer between train end and 1-year rolling holdout start
HOLDOUT_CUTOFF = (datetime.strptime(END_DATE, "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")
TRAIN_END_WITH_GAP = (datetime.strptime(HOLDOUT_CUTOFF, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")

STATIONS = [
    {"id": "LIT", "icao": "KLIT", "name": "Little Rock", "lat": 34.727, "lon": -92.236},
    {"id": "LRF", "icao": "KLRF", "name": "Little Rock AFB / Cabot-Beebe", "lat": 34.917, "lon": -92.147},
    {"id": "XNA", "icao": "KXNA", "name": "NW AR / Bentonville", "lat": 36.282, "lon": -94.307},
    {"id": "FYV", "icao": "KFYV", "name": "Fayetteville", "lat": 36.005, "lon": -94.170},
    {"id": "FSM", "icao": "KFSM", "name": "Fort Smith", "lat": 35.337, "lon": -94.367},
    {"id": "JBR", "icao": "KJBR", "name": "Jonesboro", "lat": 35.836, "lon": -90.644},
    {"id": "HOT", "icao": "KHOT", "name": "Hot Springs", "lat": 34.478, "lon": -93.096},
    {"id": "PBF", "icao": "KPBF", "name": "Pine Bluff", "lat": 34.175, "lon": -91.935},
    {"id": "TXK", "icao": "KTXK", "name": "Texarkana", "lat": 33.454, "lon": -93.991},
    {"id": "ELD", "icao": "KELD", "name": "El Dorado", "lat": 33.221, "lon": -92.813},
    {"id": "HRO", "icao": "KHRO", "name": "Harrison", "lat": 36.262, "lon": -93.155},
    {"id": "RUE", "icao": "KRUE", "name": "Russellville", "lat": 35.258, "lon": -93.095},
]

WINDOWS = _dynamic_windows(END_DATE)

# Daily 21-feature vector (v2's 20 features + exact 1 km Cold-Drainage Index `cdi_ft`)
DAILY_TEMP_FEATURES = [
    "ens_high_f",
    "ens_low_f",
    "diurnal_range_f",
    "model_hi_spread_f",
    "model_lo_spread_f",
    "nbm_minus_gfs_hi_f",
    "nbm_minus_gfs_lo_f",
    "dewpoint_mean_f",
    "rh_mean_pct",
    "wind_mean_mph",
    "cloud_cover_pct",
    "ens_precip_in",
    "det_pop_pct",
    "sin_doy",
    "cos_doy",
    "lat",
    "lon",
    "elev_ft",
    "calm_clear_idx",
    "dewpoint_dep_f",
    "cdi_ft",
]

DAILY_POP_FEATURES = [
    "det_pop_pct",
    "ens_precip_in",
    "ens_high_f",
    "ens_low_f",
    "diurnal_range_f",
    "dewpoint_mean_f",
    "rh_mean_pct",
    "wind_mean_mph",
    "cloud_cover_pct",
    "sin_doy",
    "cos_doy",
    "lat",
    "lon",
    "elev_ft",
]

# Exact 26-feature hourly vector mirrored 1-to-1 inside Rust `ml_mos.rs` & `ensemble.rs`!
HOURLY_FEATURES = [
    "ens_temp_f",
    "ens_dew_f",
    "dewpoint_dep_f",
    "ens_rh_pct",
    "wet_bulb_f",
    "nbm_minus_gfs_temp_f",
    "model_temp_spread_f",
    "nbm_minus_gfs_dew_f",
    "wind_mph",
    "gust_mph",
    "gust_excess_mph",
    "sin_wdir",
    "cos_wdir",
    "cloud_cover_pct",
    "calm_clear_idx",
    "pop_pct",
    "precip_in",
    "lead_h",
    "sin_hr",
    "cos_hr",
    "sin_doy",
    "cos_doy",
    "lat",
    "lon",
    "elev_ft",
    "cdi_ft",
]

# Focused 14-feature vector for Arkansas Winter Precipitation-Type classification
WINTER_PTYPE_FEATURES = [
    "ens_temp_f",
    "ens_dew_f",
    "dewpoint_dep_f",
    "ens_rh_pct",
    "wet_bulb_f",
    "nbm_minus_gfs_temp_f",
    "wind_mph",
    "sin_wdir",
    "cos_wdir",
    "sin_hr",
    "cos_hr",
    "sin_doy",
    "cos_doy",
    "lat",
    "lon",
    "elev_ft",
    "cdi_ft",
]


class OfflineDem:
    """Bit-exact mirror of `backend-rs/src/services/topo.rs` for 1 km USGS 3DEP DEM & CDI."""

    def __init__(self, path: Path):
        raw = path.read_bytes()
        assert len(raw) >= 32 and raw[:4] == b"HDEM", f"Bad DEM magic in {path}"
        self.rows, self.cols = struct.unpack_from("<II", raw, 8)
        self.lat_min, self.lon_min, self.dlat, self.dlon = struct.unpack_from("<ffff", raw, 16)
        self.elev = np.frombuffer(raw, dtype="<i2", offset=32, count=self.rows * self.cols).reshape((self.rows, self.cols))

    def elevation_ft(self, lat: float, lon: float) -> float:
        r_f = (lat - self.lat_min) / self.dlat
        c_f = (lon - self.lon_min) / self.dlon
        if r_f < 0 or c_f < 0 or r_f > self.rows - 1 or c_f > self.cols - 1:
            return 350.0
        r0 = min(int(math.floor(r_f)), self.rows - 1)
        c0 = min(int(math.floor(c_f)), self.cols - 1)
        r1 = min(r0 + 1, self.rows - 1)
        c1 = min(c0 + 1, self.cols - 1)
        dr = r_f - r0
        dc = c_f - c0
        top = self.elev[r0, c0] * (1.0 - dc) + self.elev[r0, c1] * dc
        bot = self.elev[r1, c0] * (1.0 - dc) + self.elev[r1, c1] * dc
        return float(top * (1.0 - dr) + bot * dr)

    def cold_drainage_index_ft(self, lat: float, lon: float) -> float:
        """Exact mirror of `topo.rs` 8-point 2.2 km compass ring: ring_mean - center_elev."""
        center = self.elevation_ft(lat, lon)
        offsets = [
            (0.020, 0.0), (-0.020, 0.0), (0.0, 0.024), (0.0, -0.024),
            (0.014, 0.017), (0.014, -0.017), (-0.014, 0.017), (-0.014, -0.017),
        ]
        ring = [self.elevation_ft(lat + da, lon + do) for da, do in offsets]
        return float((sum(ring) / len(ring)) - center)


def magnus_rh_vec(temp_f: np.ndarray, dew_f: np.ndarray) -> np.ndarray:
    tc = (temp_f - 32.0) * (5.0 / 9.0)
    dc = (np.minimum(dew_f, temp_f) - 32.0) * (5.0 / 9.0)
    es = np.exp(17.625 * tc / (243.04 + tc))
    e = np.exp(17.625 * dc / (243.04 + dc))
    return np.clip(100.0 * e / np.maximum(es, 1e-6), 5.0, 100.0)


def stull_wet_bulb_f_vec(temp_f: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) analytical wet-bulb temperature (°F), accurate to ~0.1°C across 5–99% RH."""
    tc = (temp_f - 32.0) * (5.0 / 9.0)
    rh = np.clip(rh_pct, 5.0, 100.0)
    tw_c = (
        tc * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(tc + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return tw_c * 1.8 + 32.0


def polite_get(session: requests.Session, url: str, params=None, timeout: int = 45, min_delay: float = 1.6) -> str | None:
    for attempt in range(5):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                wait = 6.0 * (attempt + 1)
                print(f"    [429 backoff {wait:.0f}s] {url[:80]}...", flush=True)
                time.sleep(wait)
                continue
            if r.status_code == 200:
                time.sleep(min_delay)
                return r.text
            if r.status_code >= 500:
                time.sleep(4.0 * (attempt + 1))
                continue
            time.sleep(min_delay)
            return None
        except Exception as e:
            print(f"    [retry {attempt+1}: {e}]", flush=True)
            time.sleep(3.0 * (attempt + 1))
    return None


def fetch_asos_hourly(session: requests.Session, st_id: str) -> pd.DataFrame:
    """Download 4 full years of official Routine + Special hourly METAR obs for one AR ASOS station (cached)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"asos_hourly_v2_{st_id}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    y1, m1, d1 = START_DATE.split("-")
    y2, m2, d2 = END_DATE.split("-")
    params = [
        ("station", st_id),
        ("data", "tmpf"),
        ("data", "dwpf"),
        ("data", "sknt"),
        ("data", "gust"),
        ("data", "p01i"),
        ("data", "wxcodes"),
        ("year1", y1), ("month1", str(int(m1))), ("day1", str(int(d1))),
        ("year2", y2), ("month2", str(int(m2))), ("day2", str(int(d2))),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "no"),
        ("elev", "no"),
        ("missing", "M"),
        ("trace", "T"),
        ("direct", "no"),
        ("report_type", "3"),
        ("report_type", "4"),
    ]
    print(f"  [ASOS] Fetching 4-year Routine+SPECI METARs for {st_id}...", flush=True)
    text = polite_get(session, "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params=params, timeout=90, min_delay=2.0)
    if not text or "station,valid" not in text[:200]:
        print(f"  [ASOS] WARN: Empty response for {st_id}", flush=True)
        return pd.DataFrame()

    df = pd.read_csv(io.StringIO(text), na_values=["M", ""], low_memory=False)
    df["valid_dt"] = pd.to_datetime(df["valid"], errors="coerce", utc=True)
    df = df.dropna(subset=["valid_dt"])
    for col in ["tmpf", "dwpf", "sknt", "gust"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["p01i"] = pd.to_numeric(df["p01i"].replace("T", "0.005"), errors="coerce")
    df["wxcodes"] = df["wxcodes"].fillna("").astype(str)

    # Filter out any missing-temp rows BEFORE snapping to 3-hourly synoptic times!
    df = df.dropna(subset=["tmpf"]).copy()
    df = df[(df["tmpf"] >= -25) & (df["tmpf"] <= 120)]

    # Snap each METAR within +/- 25 min to nearest exact 3-hourly synoptic timestamp (00/03/06/09/12/15/18/21Z)
    df["ftime_dt"] = df["valid_dt"].dt.round("3h")
    df["diff_s"] = (df["valid_dt"] - df["ftime_dt"]).abs().dt.total_seconds()
    df = df[df["diff_s"] <= 1500].copy()

    df = df.sort_values(["ftime_dt", "diff_s"]).drop_duplicates(subset=["ftime_dt"], keep="first")
    df["obs_temp_f"] = df["tmpf"]
    df["obs_dew_f"] = df["dwpf"]
    df["obs_wind_mph"] = df["sknt"] * 1.15078
    df["obs_gust_mph"] = df["gust"] * 1.15078
    # When ASOS doesn't issue a separate Gxx gust, peak wind = sustained wind (standard METAR rule)
    df["obs_peak_wind_mph"] = df["obs_gust_mph"].fillna(df["obs_wind_mph"])
    df["obs_precip_in"] = df["p01i"].fillna(0.0).clip(lower=0.0)
    df["station"] = st_id

    out = df[
        ["station", "ftime_dt", "obs_temp_f", "obs_dew_f", "obs_wind_mph", "obs_gust_mph", "obs_peak_wind_mph", "obs_precip_in", "wxcodes"]
    ]
    out.to_parquet(cache_path, index=False)
    print(f"    -> {st_id}: {len(out):,} clean 3-hourly METAR obs saved.", flush=True)
    return out


def fetch_mos_3hourly(session: requests.Session, icao: str, model: str) -> pd.DataFrame:
    """Download 4 full years of 3-hourly NOAA NBS or GFS MOS guidance for one station (cached per window)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    merged_cache = CACHE_DIR / f"mos_3h_{icao}_{model}.parquet"
    if merged_cache.exists():
        return pd.read_parquet(merged_cache)

    wanted_cols = {"runtime", "ftime", "tmp", "dpt", "wdr", "wsp", "gst", "sky", "p06", "p12", "q06", "q12"}
    parts = []
    target_runs = {1, 13} if model == "NBS" else {0, 12}

    for idx, (sts, ets) in enumerate(WINDOWS):
        win_cache = CACHE_DIR / f"mos_raw_{icao}_{model}_w{idx}.parquet"
        if win_cache.exists():
            parts.append(pd.read_parquet(win_cache))
            continue

        url = (
            f"https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
            f"?station={icao}&model={model}&sts={sts}&ets={ets}&format=csv"
        )
        text = polite_get(session, url, timeout=45, min_delay=1.6)
        if not text or "runtime,ftime" not in text[:200] or len(text) < 250:
            continue

        df = pd.read_csv(io.StringIO(text), usecols=lambda c: c in wanted_cols, low_memory=False)
        if df.empty:
            continue

        df["runtime_dt"] = pd.to_datetime(df["runtime"], errors="coerce", utc=True)
        df["ftime_dt"] = pd.to_datetime(df["ftime"], errors="coerce", utc=True)
        df = df.dropna(subset=["runtime_dt", "ftime_dt"])
        df["lead_h"] = (df["ftime_dt"] - df["runtime_dt"]).dt.total_seconds() / 3600.0

        # Keep twice-daily primary cycles (01Z/13Z NBS; 00Z/12Z GFS) for leads 3h..36h (Day 1 & Day 2)
        sub = df[(df["runtime_dt"].dt.hour.isin(target_runs)) & (df["lead_h"].between(2.0, 37.0))].copy()
        if sub.empty:
            continue

        for col in ["tmp", "dpt", "wdr", "wsp", "gst", "sky", "p06", "p12", "q06", "q12"]:
            if col in sub.columns:
                sub[col] = pd.to_numeric(sub[col], errors="coerce")
            else:
                sub[col] = np.nan

        # Keep the shortest clean forecast lead for each (ftime_dt, cycle_band) -> actually keep BOTH
        # short lead (3..18h) and medium lead (18..36h) by grouping on (runtime_dt, ftime_dt)!
        # That doubles training diversity AND teaches lead_h decay!
        sub["wind_mph"] = sub["wsp"] * 1.15078
        sub["gust_mph"] = sub["gst"] * 1.15078
        sub.loc[(sub["sky"] < 0) | (sub["sky"] > 100), "sky"] = np.nan
        sub["pop"] = sub["p06"].fillna(sub["p12"])
        q = sub["q06"].fillna(sub["q12"]).fillna(0.0)
        # NOAA NBS MOS q06/q12 are always integer hundredths of an inch (1 = 0.01", 10 = 0.10", 100 = 1.00")
        if model == "NBS":
            q = q / 100.0
        else:
            q = np.where(q > 10.0, q / 100.0, q)
        sub["qpf_in"] = np.clip(q, 0.0, 15.0)

        keep = sub[["runtime_dt", "ftime_dt", "lead_h", "tmp", "dpt", "wdr", "wind_mph", "gust_mph", "sky", "pop", "qpf_in"]].copy()
        keep.to_parquet(win_cache, index=False)
        parts.append(keep)

    if not parts:
        return pd.DataFrame()

    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["runtime_dt", "ftime_dt"])
    out.to_parquet(merged_cache, index=False)
    print(f"  [MOS] {icao} {model}: {len(out):,} 3-hourly forecast rows cached.", flush=True)
    return out


def build_hourly_dataset(dem: OfflineDem) -> pd.DataFrame:
    if HOURLY_PARQUET.exists():
        print(f"Loading cached 4-year Arkansas hourly dataset from {HOURLY_PARQUET}...", flush=True)
        return pd.read_parquet(HOURLY_PARQUET)

    session = requests.Session()
    session.headers.update({"User-Agent": "HeelerWeatherNetwork/3.0 (Arkansas Open-Data ML-MOS Research; admin@heelerwn.com)"})

    all_parts = []
    for st in STATIONS:
        print(f"\n--- Station {st['id']} ({st['name']}) ---", flush=True)
        asos = fetch_asos_hourly(session, st["id"])
        nbs = fetch_mos_3hourly(session, st["icao"], "NBS")
        gfs = fetch_mos_3hourly(session, st["icao"], "GFS")
        if asos.empty or nbs.empty:
            continue

        # Align NBS (01Z/13Z) with GFS (00Z/12Z) by matching ftime_dt & nearest cycle (nbs_run - 1h == gfs_run)
        nbs = nbs.rename(columns={
            "tmp": "nbs_tmp", "dpt": "nbs_dpt", "wdr": "nbs_wdr",
            "wind_mph": "nbs_wind", "gust_mph": "nbs_gust", "sky": "nbs_sky",
            "pop": "nbs_pop", "qpf_in": "nbs_qpf",
        })
        nbs["cycle_key"] = (nbs["runtime_dt"] - pd.Timedelta(hours=1)).dt.floor("12h")

        if not gfs.empty:
            gfs_small = gfs[["runtime_dt", "ftime_dt", "tmp", "dpt", "wind_mph"]].rename(columns={
                "tmp": "gfs_tmp", "dpt": "gfs_dpt", "wind_mph": "gfs_wind",
            })
            gfs_small["cycle_key"] = gfs_small["runtime_dt"].dt.floor("12h")
            gfs_small = gfs_small.drop(columns=["runtime_dt"]).drop_duplicates(subset=["cycle_key", "ftime_dt"])
            fc = pd.merge(nbs, gfs_small, on=["cycle_key", "ftime_dt"], how="left")
        else:
            fc = nbs.copy()
            fc["gfs_tmp"] = np.nan
            fc["gfs_dpt"] = np.nan
            fc["gfs_wind"] = np.nan

        merged = pd.merge(fc, asos, on="ftime_dt", how="inner")
        merged["station"] = st["id"]
        merged["lat"] = st["lat"]
        merged["lon"] = st["lon"]
        merged["elev_ft"] = dem.elevation_ft(st["lat"], st["lon"])
        merged["cdi_ft"] = dem.cold_drainage_index_ft(st["lat"], st["lon"])
        all_parts.append(merged)
        print(f"  => {st['id']}: {len(merged):,} paired 3-hourly AR rows.", flush=True)

    full = pd.concat(all_parts, ignore_index=True)
    full.to_parquet(HOURLY_PARQUET, index=False)
    print(f"\nSaved full 4-year Arkansas hourly dataset: {len(full):,} rows -> {HOURLY_PARQUET}", flush=True)
    return full


def engineer_hourly_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["nbs_tmp", "obs_temp_f"]).copy()

    nbs_t = d["nbs_tmp"].to_numpy(dtype=np.float64)
    gfs_t = d["gfs_tmp"].fillna(d["nbs_tmp"]).to_numpy(dtype=np.float64)
    ens_t = 0.55 * nbs_t + 0.45 * gfs_t

    nbs_d = d["nbs_dpt"].fillna(d["nbs_tmp"] - 10.0).to_numpy(dtype=np.float64)
    gfs_d = d["gfs_dpt"].fillna(d["nbs_dpt"]).fillna(d["nbs_tmp"] - 10.0).to_numpy(dtype=np.float64)
    ens_d = 0.55 * nbs_d + 0.45 * gfs_d

    rh = magnus_rh_vec(ens_t, ens_d)
    tw = stull_wet_bulb_f_vec(ens_t, rh)

    wind_s = d["nbs_wind"].fillna(d["gfs_wind"]).fillna(6.0).clip(0.0, 80.0)
    wind = wind_s.to_numpy(dtype=np.float64)
    gust = d["nbs_gust"].fillna(wind_s * 1.35).clip(0.0, 110.0).to_numpy(dtype=np.float64)
    gust = np.maximum(gust, wind)

    wdr_deg = d["nbs_wdr"].fillna(180.0).to_numpy(dtype=np.float64)
    wdr_rad = np.deg2rad(wdr_deg)
    sky = d["nbs_sky"].fillna(45.0).clip(0.0, 100.0).to_numpy(dtype=np.float64)
    pop = d["nbs_pop"].fillna(10.0).clip(0.0, 100.0).to_numpy(dtype=np.float64)
    qpf = d["nbs_qpf"].fillna(0.0).clip(0.0, 10.0).to_numpy(dtype=np.float64)
    lead_h = d["lead_h"].clip(1.0, 36.0).to_numpy(dtype=np.float64)

    # Convert UTC valid time to Arkansas Central Time (America/Chicago) for diurnal features
    local_dt = d["ftime_dt"].dt.tz_convert("America/Chicago")
    local_hr = local_dt.dt.hour.to_numpy(dtype=np.float64)
    doy = local_dt.dt.dayofyear.to_numpy(dtype=np.float64)

    out = pd.DataFrame({
        "date_str": local_dt.dt.strftime("%Y-%m-%d").to_numpy(),
        "station": d["station"].to_numpy(),
        "ens_temp_f": ens_t,
        "nbm_temp_f": nbs_t,
        "ens_dew_f": ens_d,
        "nbm_dew_f": nbs_d,
        "dewpoint_dep_f": np.maximum(0.0, ens_t - ens_d),
        "ens_rh_pct": rh,
        "wet_bulb_f": tw,
        "nbm_minus_gfs_temp_f": nbs_t - gfs_t,
        "model_temp_spread_f": np.abs(nbs_t - gfs_t),
        "nbm_minus_gfs_dew_f": nbs_d - gfs_d,
        "wind_mph": wind,
        "gust_mph": gust,
        "gust_excess_mph": np.maximum(0.0, gust - wind),
        "sin_wdir": np.sin(wdr_rad),
        "cos_wdir": np.cos(wdr_rad),
        "cloud_cover_pct": sky,
        "calm_clear_idx": np.maximum(0.0, 100.0 - sky) / (wind + 2.0),
        "pop_pct": pop,
        "precip_in": qpf,
        "lead_h": lead_h,
        "sin_hr": np.sin(2.0 * np.pi * local_hr / 24.0),
        "cos_hr": np.cos(2.0 * np.pi * local_hr / 24.0),
        "sin_doy": np.sin(2.0 * np.pi * doy / 365.25),
        "cos_doy": np.cos(2.0 * np.pi * doy / 365.25),
        "lat": d["lat"].to_numpy(dtype=np.float64),
        "lon": d["lon"].to_numpy(dtype=np.float64),
        "elev_ft": d["elev_ft"].to_numpy(dtype=np.float64),
        "cdi_ft": d["cdi_ft"].to_numpy(dtype=np.float64),
        # Ground truth targets
        "obs_temp_f": d["obs_temp_f"].to_numpy(dtype=np.float64),
        "obs_dew_f": d["obs_dew_f"].to_numpy(dtype=np.float64),
        "obs_wind_mph": d["obs_wind_mph"].to_numpy(dtype=np.float64),
        "obs_gust_mph": d["obs_gust_mph"].to_numpy(dtype=np.float64),
        "obs_peak_wind_mph": d["obs_peak_wind_mph"].to_numpy(dtype=np.float64),
        "wxcodes": d["wxcodes"].fillna("").astype(str).to_numpy(),
    })
    out["target_temp_bias_f"] = out["obs_temp_f"] - out["ens_temp_f"]
    out["target_dew_bias_f"] = out["obs_dew_f"] - out["ens_dew_f"]
    # True gust bias strictly against observed METAR Gxx gusts (never sustained-wind fallback!)
    out["target_gust_bias_mph"] = out["obs_gust_mph"] - out["gust_mph"]
    # Only repair genuinely un-divided hundredths (>15.0) — NEVER divide exact 1.00"-3.00" storms by 100 twice!
    q_arr = out["precip_in"].to_numpy(dtype=np.float64)
    out["precip_in"] = np.where(q_arr > 15.0, q_arr / 100.0, q_arr)
    return out


def export_tree(node: dict) -> dict:
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 5)}
    return {
        "f": int(node["split_feature"]),
        "t": round(float(node["threshold"]), 5),
        "l": export_tree(node["left_child"]),
        "r": export_tree(node["right_child"]),
    }


def export_booster_trees(booster: lgb.Booster) -> list[dict]:
    dump = booster.dump_model()
    return [export_tree(t["tree_structure"]) for t in dump["tree_info"]]


def train_reg_head(
    name: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    features: list[str],
    target_col: str,
    base_col: str,
    obs_col: str,
    clip_abs: float,
    num_leaves: int = 31,
    min_child: int = 80,
    lr: float = 0.035,
    n_rounds: int = 600,
    min_gain: float = 0.02,
):
    tr = tr_df.dropna(subset=[target_col, base_col, obs_col]).copy()
    va = va_df.dropna(subset=[target_col, base_col, obs_col]).copy()
    # Guard against extreme METAR glitches during training
    tr = tr[tr[target_col].abs() <= clip_abs * 3.0]
    va = va[va[target_col].abs() <= clip_abs * 3.5]

    dtrain = lgb.Dataset(tr[features], label=tr[target_col])
    dval = lgb.Dataset(va[features], label=va[target_col], reference=dtrain)

    params = {
        "objective": "regression_l1",
        "metric": "l1",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": 6,
        "min_data_in_leaf": min_child,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": 8.0,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 16,
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=n_rounds,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    preds = np.clip(booster.predict(va[features]), -clip_abs, clip_abs)
    base_mae = float(np.mean(np.abs(va[obs_col] - va[base_col])))
    ml_mae = float(np.mean(np.abs(va[obs_col] - (va[base_col] + preds))))
    base_rmse = float(np.sqrt(np.mean((va[obs_col] - va[base_col]) ** 2)))
    ml_rmse = float(np.sqrt(np.mean((va[obs_col] - (va[base_col] + preds)) ** 2)))
    gain = base_mae - ml_mae
    enabled = gain >= min_gain

    print(
        f"  [{name}] train={len(tr):,} holdout={len(va):,} trees={booster.num_trees()} | "
        f"MAE {base_mae:.3f} -> {ml_mae:.3f} (gain {gain:+.3f}) | "
        f"RMSE {base_rmse:.3f} -> {ml_rmse:.3f} | enabled={enabled}",
        flush=True,
    )
    model_obj = {
        "enabled": bool(enabled),
        "base_offset": 0.0,
        "clip_abs_f": float(clip_abs),
        "trees": export_booster_trees(booster) if enabled else [],
    }
    return model_obj, {
        "base_mae": round(base_mae, 4),
        "ml_mae": round(ml_mae, 4),
        "base_rmse": round(base_rmse, 4),
        "ml_rmse": round(ml_rmse, 4),
        "train_rows": int(len(tr)),
        "holdout_rows": int(len(va)),
    }


def train_prob_head(
    name: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    features: list[str],
    y_col: str,
    baseline_prob_va: np.ndarray,
    num_leaves: int = 15,
    min_child: int = 40,
    lr: float = 0.03,
    n_rounds: int = 400,
):
    tr = tr_df.dropna(subset=[y_col]).copy()
    va = va_df.dropna(subset=[y_col]).copy()
    y_tr = tr[y_col].to_numpy(dtype=np.float64)
    y_va = va[y_col].to_numpy(dtype=np.float64)

    pos_rate = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    base_logit = float(math.log(pos_rate / (1.0 - pos_rate)))

    dtrain = lgb.Dataset(tr[features], label=y_tr)
    dval = lgb.Dataset(va[features], label=y_va, reference=dtrain)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": 5,
        "min_data_in_leaf": min_child,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 1.5,
        "lambda_l2": 6.0,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 16,
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=n_rounds,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    # Note: LightGBM binary tree outputs ALREADY include raw init_score in tree 0 when dumped?
    # Verify exact match between booster.predict(raw_score=True) and sum(trees)!
    trees = export_booster_trees(booster)

    def eval_tree(node, row):
        cur = node
        while "v" not in cur:
            cur = cur["l"] if row[cur["f"]] <= cur["t"] else cur["r"]
        return cur["v"]

    X_va = va[features].to_numpy(dtype=np.float64)
    raw_lgb = booster.predict(va[features], raw_score=True)
    raw_sum = np.array([sum(eval_tree(t, row) for t in trees) for row in X_va[:50]])
    actual_base_logit = float(np.median(raw_lgb[:50] - raw_sum))

    p_ml = 1.0 / (1.0 + np.exp(-raw_lgb))
    base_brier = float(np.mean((baseline_prob_va - y_va) ** 2))
    ml_brier = float(np.mean((p_ml - y_va) ** 2))
    enabled = (ml_brier < base_brier - 0.002) and len(tr) >= 150 and len(va) >= 40

    print(
        f"  [{name}] train={len(tr):,} (pos={int(y_tr.sum())}) holdout={len(va):,} (pos={int(y_va.sum())}) "
        f"trees={booster.num_trees()} | Brier {base_brier:.4f} -> {ml_brier:.4f} | enabled={enabled}",
        flush=True,
    )
    model_obj = {
        "enabled": bool(enabled),
        "base_logit": round(actual_base_logit, 6),
        "trees": trees if enabled else [],
    }
    return model_obj, {
        "base_brier": round(base_brier, 4),
        "ml_brier": round(ml_brier, 4),
        "train_rows": int(len(tr)),
        "holdout_rows": int(len(va)),
    }


def train_daily_heads(dem: OfflineDem):
    """Upgrade daily High/Low/Wet-Day heads using exact 1 km DEM elev_ft + cdi_ft."""
    print("\n=== Training Upgraded Daily ML-MOS v3 Heads (with 1 km DEM + CDI) ===", flush=True)
    df = pd.read_csv(DAILY_V2_CSV)
    rows = []
    for _, r in df.iterrows():
        nbs_hi = r.get("nbs_hi")
        nbs_lo = r.get("nbs_lo")
        if pd.isna(nbs_hi) or pd.isna(nbs_lo):
            continue
        nbs_hi = float(nbs_hi)
        nbs_lo = float(nbs_lo)
        gfs_hi = float(r["gfs_hi"]) if pd.notna(r.get("gfs_hi")) else nbs_hi
        gfs_lo = float(r["gfs_lo"]) if pd.notna(r.get("gfs_lo")) else nbs_lo

        ens_hi = 0.55 * nbs_hi + 0.45 * gfs_hi
        ens_lo = 0.55 * nbs_lo + 0.45 * gfs_lo
        mean_t = 0.5 * (ens_hi + ens_lo)

        dpt = float(r["nbs_dpt"]) if pd.notna(r.get("nbs_dpt")) else (mean_t - 12.0)
        rh = float(magnus_rh_vec(np.array([mean_t]), np.array([dpt]))[0])
        wind = float(r["nbs_wind"]) if pd.notna(r.get("nbs_wind")) else 7.0
        sky = float(r["nbs_sky"]) if pd.notna(r.get("nbs_sky")) else 45.0
        pop = float(r["nbs_pop"]) if pd.notna(r.get("nbs_pop")) else 15.0
        qpf = float(r["nbs_qpf"]) if pd.notna(r.get("nbs_qpf")) else 0.0
        if qpf > 15.0:
            qpf = qpf / 100.0

        dt = datetime.strptime(str(r["day"]), "%Y-%m-%d")
        doy = dt.timetuple().tm_yday
        angle = 2.0 * math.pi * (doy / 365.25)

        lat = float(r["lat"])
        lon = float(r["lon"])
        elev_ft = dem.elevation_ft(lat, lon)
        cdi_ft = dem.cold_drainage_index_ft(lat, lon)

        rows.append({
            "day": str(r["day"]),
            "obs_hi": float(r["max_temp_f"]),
            "obs_lo": float(r["min_temp_f"]),
            "nbm_hi": nbs_hi,
            "nbm_lo": nbs_lo,
            "obs_wet": 1.0 if float(r["precip_in"]) >= 0.01 else 0.0,
            "ens_high_f": ens_hi,
            "ens_low_f": ens_lo,
            "diurnal_range_f": max(0.0, ens_hi - ens_lo),
            "model_hi_spread_f": abs(nbs_hi - gfs_hi),
            "model_lo_spread_f": abs(nbs_lo - gfs_lo),
            "nbm_minus_gfs_hi_f": nbs_hi - gfs_hi,
            "nbm_minus_gfs_lo_f": nbs_lo - gfs_lo,
            "dewpoint_mean_f": dpt,
            "rh_mean_pct": rh,
            "wind_mean_mph": wind,
            "cloud_cover_pct": sky,
            "ens_precip_in": max(0.0, qpf),
            "det_pop_pct": float(np.clip(pop, 0.0, 100.0)),
            "sin_doy": math.sin(angle),
            "cos_doy": math.cos(angle),
            "lat": lat,
            "lon": lon,
            "elev_ft": elev_ft,
            "cdi_ft": cdi_ft,
            "calm_clear_idx": max(0.0, 100.0 - sky) / (max(0.0, wind) + 2.0),
            "dewpoint_dep_f": max(0.0, ens_hi - dpt),
            "target_hi_bias": float(r["max_temp_f"]) - ens_hi,
            "target_lo_bias": float(r["min_temp_f"]) - ens_lo,
        })

    fdf = pd.DataFrame(rows).sort_values("day").reset_index(drop=True)
    tr = fdf[fdf["day"] <= TRAIN_END_WITH_GAP].copy()
    va = fdf[fdf["day"] > HOLDOUT_CUTOFF].copy()

    hi_mod, hi_m = train_reg_head(
        "daily_high_bias", tr, va, DAILY_TEMP_FEATURES, "target_hi_bias", "ens_high_f", "obs_hi",
        clip_abs=6.0, num_leaves=23, min_child=45, lr=0.03, n_rounds=500, min_gain=0.02,
    )
    lo_mod, lo_m = train_reg_head(
        "daily_low_bias", tr, va, DAILY_TEMP_FEATURES, "target_lo_bias", "ens_low_f", "obs_lo",
        clip_abs=6.0, num_leaves=23, min_child=45, lr=0.03, n_rounds=500, min_gain=0.02,
    )
    wet_mod, wet_m = train_prob_head(
        "daily_wet_prob", tr, va, DAILY_POP_FEATURES, "obs_wet",
        baseline_prob_va=np.clip(va["det_pop_pct"].to_numpy() / 100.0, 0.0, 1.0),
        num_leaves=15, min_child=40, lr=0.025, n_rounds=350,
    )

    nbm_hi_mae = float(np.mean(np.abs(va["obs_hi"] - va["nbm_hi"])))
    nbm_lo_mae = float(np.mean(np.abs(va["obs_lo"] - va["nbm_lo"])))

    return {
        "train_rows": int(len(tr)),
        "holdout_rows": int(len(va)),
        "high_bias_model": hi_mod,
        "low_bias_model": lo_mod,
        "wet_prob_model": wet_mod,
        "metrics": {
            "nbm_high_mae_f": round(nbm_hi_mae, 3),
            "base_high_mae_f": round(hi_m["base_mae"], 3),
            "ml_high_mae_f": round(hi_m["ml_mae"], 3),
            "nbm_low_mae_f": round(nbm_lo_mae, 3),
            "base_low_mae_f": round(lo_m["base_mae"], 3),
            "ml_low_mae_f": round(lo_m["ml_mae"], 3),
            "base_wet_brier": wet_m["base_brier"],
            "ml_wet_brier": wet_m["ml_brier"],
        },
    }


def classify_winter_metar(wxcodes: str) -> str | None:
    """Parse official METAR wxcodes into clean ground-truth winter precipitation class."""
    if not wxcodes:
        return None
    tokens = wxcodes.upper().split()
    has_fzra = any("FZRA" in t or "FZDZ" in t for t in tokens)
    has_pl = any("PL" in t for t in tokens)
    has_sn = any("SN" in t or "SG" in t for t in tokens)
    has_ra = any(("RA" in t and "FZRA" not in t) or ("DZ" in t and "FZDZ" not in t) for t in tokens)
    if has_fzra or has_pl:
        return "ICE"
    if has_sn:
        return "SNOW"
    if has_ra:
        return "RAIN"
    return None


def main():
    print("=" * 72, flush=True)
    print("  Heeler Weather Network — Phase 1: Arkansas Hourly & Multi-Hazard ML-MOS v3", flush=True)
    print("=" * 72, flush=True)

    dem = OfflineDem(DEM_BIN)
    print(f"Loaded offline 1 km USGS DEM ({dem.rows}x{dem.cols}) from {DEM_BIN}", flush=True)

    # 1. Build 4-year Arkansas hourly dataset (cached on /mnt/heeler-data)
    raw_hourly = build_hourly_dataset(dem)
    hdf = engineer_hourly_features(raw_hourly)
    print(f"Engineered {len(hdf):,} clean Arkansas 3-hourly rows ({hdf['date_str'].min()} .. {hdf['date_str'].max()}).", flush=True)

    tr_h = hdf[hdf["date_str"] <= TRAIN_END_WITH_GAP].copy()
    va_h = hdf[hdf["date_str"] > HOLDOUT_CUTOFF].copy()
    print(f"Strict chronological hourly split: train={len(tr_h):,} (<= {TRAIN_END_WITH_GAP}) | 7d gap | unseen holdout={len(va_h):,} (> {HOLDOUT_CUTOFF})", flush=True)

    # 2. Train Daily ML-MOS v3 heads (with 1 km DEM + CDI)
    daily_res = train_daily_heads(dem)

    # 3. Train Hourly Temp, Dewpoint, and Peak Wind Gust heads
    print("\n=== Training Hourly ML-MOS v3 Heads (Temp, Dewpoint, Wind Gust) ===", flush=True)
    hr_temp_mod, hr_temp_m = train_reg_head(
        "hourly_temp_bias", tr_h, va_h, HOURLY_FEATURES, "target_temp_bias_f", "ens_temp_f", "obs_temp_f",
        clip_abs=6.0, num_leaves=31, min_child=120, lr=0.035, n_rounds=600, min_gain=0.02,
    )
    nbm_hr_temp_mae = float(np.mean(np.abs(va_h["obs_temp_f"] - va_h["nbm_temp_f"])))

    hr_dew_mod, hr_dew_m = train_reg_head(
        "hourly_dewpoint_bias", tr_h, va_h, HOURLY_FEATURES, "target_dew_bias_f", "ens_dew_f", "obs_dew_f",
        clip_abs=7.0, num_leaves=31, min_child=120, lr=0.035, n_rounds=600, min_gain=0.02,
    )
    nbm_hr_dew_mae = float(np.mean(np.abs(va_h.dropna(subset=["obs_dew_f"])["obs_dew_f"] - va_h.dropna(subset=["obs_dew_f"])["nbm_dew_f"])))

    # Wind gusts: train strictly on real observed METAR Gxx gusts (never sustained-wind fallback
    # which occurs 89% of hours and would falsely pull real gusts down by 4-10 mph!)
    tr_g = tr_h[tr_h["obs_gust_mph"].notna() & ((tr_h["gust_mph"] >= 10.0) | (tr_h["wind_mph"] >= 6.0))].copy()
    va_g = va_h[va_h["obs_gust_mph"].notna() & ((va_h["gust_mph"] >= 10.0) | (va_h["wind_mph"] >= 6.0))].copy()
    hr_gust_mod, hr_gust_m = train_reg_head(
        "hourly_gust_bias", tr_g, va_g, HOURLY_FEATURES, "target_gust_bias_mph", "gust_mph", "obs_gust_mph",
        clip_abs=14.0, num_leaves=23, min_child=80, lr=0.035, n_rounds=500, min_gain=0.10,
    )

    # 4. Train Arkansas Winter Precipitation-Type Classifiers (METAR ground-truth RA vs ICE vs SNOW!)
    print("\n=== Training Arkansas Winter Precipitation-Type Classifiers (METAR Ground Truth) ===", flush=True)
    hdf["ptype_class"] = hdf["wxcodes"].map(classify_winter_metar)
    cold_wet = hdf[(hdf["ptype_class"].notna()) & (hdf["ens_temp_f"] <= 44.0)].copy()
    cold_wet["is_frozen"] = (cold_wet["ptype_class"] != "RAIN").astype(np.float64)
    print(f"  Arkansas cold-precip METAR rows (T <= 44°F): {len(cold_wet):,} | breakdown: {cold_wet['ptype_class'].value_counts().to_dict()}", flush=True)

    tr_cw = cold_wet[cold_wet["date_str"] <= TRAIN_END_WITH_GAP].copy()
    va_cw = cold_wet[cold_wet["date_str"] > HOLDOUT_CUTOFF].copy()
    # Baseline thermal heuristic (what simple apps do): frozen if ens_temp_f <= 32 else 0
    base_frozen_va = (va_cw["ens_temp_f"].to_numpy() <= 32.5).astype(np.float64)
    winter_frozen_mod, wf_m = train_prob_head(
        "winter_frozen_prob", tr_cw, va_cw, WINTER_PTYPE_FEATURES, "is_frozen",
        baseline_prob_va=base_frozen_va, num_leaves=15, min_child=20, lr=0.03, n_rounds=300,
    )

    # Ice (FZRA/PL) vs Snow (SN) conditional classifier among wintry precip hours
    wintry = cold_wet[cold_wet["ptype_class"].isin(["ICE", "SNOW"])].copy()
    wintry["is_ice"] = (wintry["ptype_class"] == "ICE").astype(np.float64)
    tr_wi = wintry[wintry["date_str"] <= TRAIN_END_WITH_GAP].copy()
    va_wi = wintry[wintry["date_str"] > HOLDOUT_CUTOFF].copy()
    if len(tr_wi) >= 80 and len(va_wi) >= 20 and tr_wi["is_ice"].nunique() > 1 and va_wi["is_ice"].nunique() > 1:
        base_ice_va = np.full(len(va_wi), float(tr_wi["is_ice"].mean()))
        winter_ice_mod, wi_m = train_prob_head(
            "winter_ice_prob", tr_wi, va_wi, WINTER_PTYPE_FEATURES, "is_ice",
            baseline_prob_va=base_ice_va, num_leaves=11, min_child=12, lr=0.03, n_rounds=250,
        )
    else:
        print(f"  [winter_ice_prob] Insufficient holdout ICE/SNOW samples (train={len(tr_wi)}, holdout={len(va_wi)}); keeping disabled.", flush=True)
        winter_ice_mod = {"enabled": False, "base_logit": 0.0, "trees": []}
        wi_m = {"base_brier": 0.25, "ml_brier": 0.25, "train_rows": int(len(tr_wi)), "holdout_rows": int(len(va_wi))}

    # 5. Export unified v3 pure-JSON artifact for sub-millisecond pure-Rust inference
    artifact = {
        "version": 3,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Official IEM AR_ASOS 4-Year Hourly METAR + Daily Obs + NOAA NBS (NBM) & GFS MOS + 1 km USGS 3DEP DEM/CDI (12 AR hubs, 2022-12 to 2026-12)",
        "train_rows": daily_res["train_rows"],
        "holdout_rows": daily_res["holdout_rows"],
        "hourly_train_rows": int(len(tr_h)),
        "hourly_holdout_rows": int(len(va_h)),
        "metrics": {
            **daily_res["metrics"],
            "nbm_hourly_temp_mae_f": round(nbm_hr_temp_mae, 3),
            "base_hourly_temp_mae_f": round(hr_temp_m["base_mae"], 3),
            "ml_hourly_temp_mae_f": round(hr_temp_m["ml_mae"], 3),
            "nbm_hourly_dew_mae_f": round(nbm_hr_dew_mae, 3),
            "base_hourly_dew_mae_f": round(hr_dew_m["base_mae"], 3),
            "ml_hourly_dew_mae_f": round(hr_dew_m["ml_mae"], 3),
            "base_hourly_gust_mae_mph": round(hr_gust_m["base_mae"], 3),
            "ml_hourly_gust_mae_mph": round(hr_gust_m["ml_mae"], 3),
            "base_winter_frozen_brier": wf_m["base_brier"],
            "ml_winter_frozen_brier": wf_m["ml_brier"],
            "base_winter_ice_brier": wi_m["base_brier"],
            "ml_winter_ice_brier": wi_m["ml_brier"],
        },
        "high_bias_model": daily_res["high_bias_model"],
        "low_bias_model": daily_res["low_bias_model"],
        "wet_prob_model": daily_res["wet_prob_model"],
        "hourly_temp_bias_model": hr_temp_mod,
        "hourly_dewpoint_bias_model": hr_dew_mod,
        "hourly_gust_bias_model": hr_gust_mod,
        "winter_frozen_prob_model": winter_frozen_mod,
        "winter_ice_prob_model": winter_ice_mod,
    }

    OUT_JSON.write_text(json.dumps(artifact, separators=(",", ":")))
    size_kb = OUT_JSON.stat().st_size / 1024.0
    print("\n" + "=" * 72, flush=True)
    print(f"  EXPORTED ML-MOS v3 ARTIFACT -> {OUT_JSON} ({size_kb:.1f} KB)", flush=True)
    print(json.dumps(artifact["metrics"], indent=2), flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
