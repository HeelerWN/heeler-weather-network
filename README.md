# Heeler Weather Network

Independent, 100% Free & Open-Source Software (FOSS) AI-calibrated probabilistic weather forecasting web platform and native desktop application for the **State of Arkansas plus a 50-mile border buffer in all directions** — live at **[heelerwn.com](https://heelerwn.com)**.

## Highlights
- **8-Model Physics + Dual-AI Hybrid + 203-Member Ensembles:** Blends NOAA GFS+HRRR, NOAA NBM 2.5km, NOAA AI-GFS, ECMWF IFS, ECMWF AIFS AI, UK Met Office 10km, DWD ICON, and CMC RDPS+GEM with 203 probabilistic ensemble members, audited against live 5-minute 110+ station ASOS/AWOS/ARDOT RWIS/USCRN/CWOP observations and rolling 30-day Arkansas verification (`backend-rs/`).
- **Custom In-House Arkansas AI Weather Model Suite (Phases 1–3 + Dual LLMs):** 4-year Arkansas Hourly & Multi-Hazard LightGBM **ML-MOS v3** (321,141 AR METARs + 1 km USGS DEM topography), PyTorch **3D Neural Terrain Kriging** microclimate model (compiled to `<25 µs` pure Rust), and **Phase 3 v2 AI Future Radar (+2 hr)** 1 km NOAA MRMS + GOES-19 IR/GLM storm nowcaster + dual custom QLoRA Arkansas meteorologist LLMs (**`heeler-met:14b-v3`** `Q8_0` primary across 4× parallel slots + **`heeler-met-surge:7b`** `Q5_K_M` across 4× dedicated storm-surge overflow slots) with 52-chunk 6-WFO Arkansas RAG.
- **Automatic NWS & Cloudflare Redundant Failover:** Seamlessly falls over to live official NOAA/NWS data if local FOSS AI hardware is offline or unreachable (`edge-worker/` + `backend-rs/`).
- **2048×2048 Super-Resolution Live NEXRAD Dual Radar + AI Future (+2 hr):** Single, Dual side-by-side, and AI Future (+2 hr) radar monitors with Base Reflectivity, Base Velocity, SRV, CC, ZDR, and Spectrum Width across elevation tilts, plus native 3 km NOAA REFS storm-scale overlays, live NWS warning polygons, and confirmed SPC storm reports (`backend/{radar,refs,nowcast}_worker.py`).
- **Native Desktop App for Linux & Windows (Tauri v2 / Rust):** Lightweight (~5–8 MB native installer) desktop client in `desktop/` featuring **24/7 system-tray mode** and **native OS severe weather warning notifications** (with automatic direct NWS failover).

## Project Structure
- `backend-rs/` — Rust (`axum` + `tokio` + SQLite) API server, autonomous scheduler, ML-MOS v3 / 3D Neural Kriging / verification engines, and local FOSS Ollama integration.
- `backend/` — Python NEXRAD Level II super-resolution radar, 3 km NOAA REFS GRIB2, and Phase 3 AI 0–2 hr radar nowcast workers.
- `training/` — Reproducible ML/LLM training scripts (`train_ml_mos_v3.py`, `train_spatial_microclimate.py`, `train_radar_nowcaster.py`, `train_qlora_meteorologist.py`, `build_meteorology_rag.py`).
- `frontend/` — Shared React + TypeScript + Tailwind + Leaflet web UI (also bundled into the desktop app).
- `desktop/` — Tauri v2 Rust native desktop app for Linux (`.rpm`, `.deb`, `.AppImage`) and Windows (`.exe`, `.msi`).
- `edge-worker/` — Cloudflare Worker for edge caching and edge-level NWS failover.
- `infra/` — Systemd user services, Podman Quadlets, Cloudflare Tunnel setup, and desktop build scripts.

## Desktop Downloads (Linux & Windows)
Pre-built native installers for Linux (`.rpm`, `.deb`, `.AppImage`) and Windows (`.exe`, `.msi`) are built automatically via GitHub Actions on every release tag (`v*`) and published at **[GitHub Releases](https://github.com/HeelerWN/heeler-weather-network/releases/latest)**.

## Disclaimer
Heeler Weather Network provides independent probabilistic weather guidance. For life-safety decisions during tornadoes, flash floods, or severe weather, always follow official National Weather Service warnings and local emergency management.
