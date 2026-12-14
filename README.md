# Heeler Weather Network

Independent, 100% Free & Open-Source Software (FOSS) AI-calibrated probabilistic weather forecasting web platform and native desktop application for the **State of Arkansas plus a 50-mile border buffer in all directions** — live at **[heelerwn.com](https://heelerwn.com)**.

## Highlights
- **6-Model Physics + AI Hybrid + 133-Member Ensembles:** Blends NOAA GFS+HRRR, NOAA NBM 2.5km, ECMWF IFS, ECMWF AIFS AI, DWD ICON, and CMC RDPS+GEM with 133 probabilistic ensemble members, audited against live ASOS/METAR observations and rolling 30-day Arkansas verification (`backend-rs/`).
- **Automatic NWS & Cloudflare Redundant Failover:** Seamlessly falls over to live official NOAA/NWS data if local FOSS AI hardware is offline or unreachable (`edge-worker/` + `backend-rs/`).
- **2048×2048 Super-Resolution Live NEXRAD Dual Radar:** Single or side-by-side Full-Screen radar monitor with Base Reflectivity, Base Velocity, Storm-Relative Velocity (SRV), Correlation Coefficient (CC), Differential Reflectivity (ZDR), and Spectrum Width across elevation tilts, plus live NWS warning polygons and confirmed SPC storm reports (`backend/radar_worker.py`).
- **Native Desktop App for Linux & Windows (Tauri v2 / Rust):** Lightweight (~5–8 MB native installer) desktop client in `desktop/` featuring **24/7 system-tray mode** and **native OS severe weather warning notifications** (with automatic direct NWS failover).

## Project Structure
- `backend-rs/` — Rust (`axum` + `tokio` + SQLite) API server, autonomous scheduler, verification engine, and local FOSS Ollama integration.
- `backend/` — Python NEXRAD Level II super-resolution radar worker.
- `frontend/` — Shared React + TypeScript + Tailwind + Leaflet web UI (also bundled into the desktop app).
- `desktop/` — Tauri v2 Rust native desktop app for Linux (`.rpm`, `.deb`, `.AppImage`) and Windows (`.exe`, `.msi`).
- `edge-worker/` — Cloudflare Worker for edge caching and edge-level NWS failover.
- `infra/` — Systemd user services, Podman Quadlets, Cloudflare Tunnel setup, and desktop build scripts.

## Desktop Downloads (Linux & Windows)
Pre-built native installers for Linux (`.rpm`, `.deb`, `.AppImage`) and Windows (`.exe`, `.msi`) are built automatically via GitHub Actions on every release tag (`v*`) and published at **[GitHub Releases](https://github.com/HeelerWN/heeler-weather-network/releases/latest)**.

## Disclaimer
Heeler Weather Network provides independent probabilistic weather guidance. For life-safety decisions during tornadoes, flash floods, or severe weather, always follow official National Weather Service warnings and local emergency management.
