# Heeler Weather Network

Independent, 100% Free & Open-Source Software (FOSS) AI-calibrated probabilistic weather forecasting web platform and native desktop application for the **State of Arkansas plus a 50-mile border buffer in all directions** — live at **[heelerwn.com](https://heelerwn.com)**.

## Highlights
- **8-Model Physics + Dual-AI Hybrid + 203-Member & Seasonal Climate Ensembles:** Blends NOAA GFS+HRRR, NOAA NBM 2.5km, NOAA AI-GFS, ECMWF IFS, ECMWF AIFS AI, UK Met Office 10km, DWD ICON, and CMC RDPS+GEM with 203-member Days 6–14 ensembles, 51-member ECMWF EC46 (1-Month) & SEAS5 (3-Month Seasonal) climate ensembles + live ENSO ONI & NOAA CPC outlooks, Low-specific nocturnal inversion priors, real continuous cloud cover, diurnal-aware live 5-minute ASOS/AWOS/ARDOT RWIS/USCRN/CWOP calibration, and rolling 30-day Arkansas & MRMS QPE / SPC storm verification (`backend-rs/`).
- **Custom In-House Arkansas AI Weather Model Suite (Phases 1–3 + Dual LLMs):** 4-year Arkansas Hourly & Multi-Hazard LightGBM **ML-MOS v3** (321,141 AR METARs + 1 km USGS DEM topography + monthly 1st-of-month safe auto-retrainer; Daily High MAE 2.29°F, Low MAE 2.87°F, Peak Gust MAE 2.80 mph, Winter Frozen Brier 0.0199), PyTorch **3D Neural Terrain Kriging** microclimate model (compiled to `<25 µs` pure Rust), and **Phase 3 v2 AI Future Radar (+2 hr)** 1 km NOAA MRMS + GOES-19 IR/GLM storm nowcaster (running in ~118 ms on CPU with zero GPU VRAM contention) + dual custom QLoRA Arkansas meteorologist LLMs (**`heeler-met:14b-v3`** `Q8_0` primary across 4× parallel slots + **`heeler-met-surge:7b`** `Q5_K_M` across 4× dedicated storm-surge overflow slots) with 42-playbook 6-WFO Arkansas Meteorology RAG.
- **2048×2048 Super-Resolution Live NEXRAD Dual Radar + GOES-19 Satellite + AI Future (+2 hr):** Single, Dual side-by-side, and AI Future (+2 hr) radar monitors with Base Reflectivity, Base Velocity, SRV, CC, ZDR, and Spectrum Width across elevation tilts, time-synced 90-minute GOES-19 IR/Fog/Visible satellite & GLM lightning, native 3 km NOAA REFS storm-scale overlays, live NWS warning polygons, and confirmed SPC storm reports (`backend/{radar,goes,refs,nowcast,mrms_qpe}_worker.py`).
- **Space Weather, Arkansas Aurora, Meteor Showers & 7-Day Moon Phases (`/space-weather`):** Live NOAA SWPC G/R/S storm scales, OVATION aurora oval, GOES-19 SUVI sun imagery, plain-English AI space weather briefing, 100% local spherical-astronomy Arkansas Star Dome & Constellation Finder, 7-Day Moon Phase & Moonrise/Moonset Calendar (also shown across the Home 7-Day Forecast), and a 13-shower Arkansas Meteor Shower Forecast with dynamically calculated Central Time viewing windows.
- **Automatic NWS & Cloudflare Redundant Failover:** Hardened Cloudflare Edge caching, strict CSP/HSTS security headers, and automatic edge-level live NOAA/NWS + NEXRAD Mosaic failover if local FOSS AI hardware is offline or unreachable (`edge-worker/` + `backend-rs/`).
- **Native Desktop App (Linux & Windows) + Autonomous Facebook Page:** Lightweight Tauri v2 desktop client in `desktop/` with 24/7 system-tray mode, native OS severe weather warning alerts, and GitHub Releases update checker, plus an autonomous AI Facebook Page poster (`infra/scripts/fb-autoposter.py`) publishing to [Heeler Weather Network on Facebook](https://www.facebook.com/1573147412540180).

## Project Structure
- `backend-rs/` — Rust (`axum` + `tokio` + SQLite) API server, autonomous scheduler, ML-MOS v3 / 3D Neural Kriging / verification engines, RFC 8291/8292 Web Push, and local FOSS Ollama integration.
- `backend/` — Python NEXRAD Level II super-resolution radar, GOES-19 satellite/GLM lightning, 3 km NOAA REFS GRIB2, Phase 3 v2 AI 0–2 hr radar nowcast, and 1 km NOAA MRMS QPE verification workers.
- `training/` — Reproducible ML/LLM training & auto-retraining scripts (`train_ml_mos_v3.py`, `auto_retrain_ml_mos.py`, `train_spatial_microclimate.py`, `train_radar_nowcaster_v2.py`, `train_qlora_meteorologist.py`, `build_meteorology_rag.py`).
- `frontend/` — Shared React + TypeScript + Tailwind + Leaflet web UI (also bundled into the desktop app).
- `desktop/` — Tauri v2 Rust native desktop app for Linux (`.rpm`, `.deb`, `.AppImage`) and Windows (`.exe`, `.msi`).
- `edge-worker/` — Cloudflare Worker for edge SEO/caching, strict security headers, and edge-level NWS failover.
- `infra/` — Hardened systemd user services/timers, Podman Quadlets, Cloudflare Tunnel setup, autonomous Facebook poster, and desktop build scripts.

## Desktop Downloads (Linux & Windows)
Pre-built native installers for Linux (`.rpm`, `.deb`, `.AppImage`) and Windows (`.exe`, `.msi`) plus `SHA256SUMS.txt` verification checksums are built automatically via SHA-pinned GitHub Actions on every release tag (`v*`) and published at **[GitHub Releases](https://github.com/HeelerWN/heeler-weather-network/releases/latest)** (`v1.1.2` latest).

## Disclaimer
Heeler Weather Network provides independent probabilistic weather guidance. For life-safety decisions during tornadoes, flash floods, or severe weather, always follow official National Weather Service warnings and local emergency management.
