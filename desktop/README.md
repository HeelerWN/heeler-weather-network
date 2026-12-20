# Heeler Weather Network — Native Desktop App (Linux & Windows)

100% FOSS, Rust-powered native desktop client built with **Tauri v2**, sharing the exact same React/TypeScript frontend as `https://heelerwn.com`.

## Key Features
- **Default Server (`https://heelerwn.com`):** Connects directly to your Cloudflare-hosted Heeler Weather Network server for AI probabilistic forecasts and 2048×2048 NEXRAD dual radar.
- **24/7 System-Tray Background Mode:** Closing the window minimizes it to the system tray instead of exiting. Left-click the tray icon to show/hide; right-click for quick actions or **Quit**.
- **Native OS Severe Weather Warning Notifications:** A lightweight background Rust task polls `https://heelerwn.com/api/alerts` every 90 seconds — and automatically fails over directly to `https://api.weather.gov/alerts/active?area=AR` if `heelerwn.com` is unreachable. Sends native Linux (`libnotify`/KDE Plasma/GNOME) and Windows Action Center alerts for Tornado, Severe Thunderstorm, Flash Flood, Ice/Winter Storm Warnings, and alerts in your selected Arkansas county.
- **Tray Controls:** Switch between `heelerwn.com` and `Local Dev (127.0.0.1:8000)`, toggle **All AR Severe + My County** vs **My County Only**, test native notifications, open Live Radar, check for GitHub Releases updates (with expandable plain-English "See changes" notes), or enable **Launch at Login**.
- **Security Hardening:** Explicit Tauri v2 CSP, least-privilege `core:event:default` capabilities, validated server/release URLs, Pango-escaped Linux notifications with outbreak toast capping, and `SHA256SUMS.txt` checksums published on every release.

## Building Locally on Fedora Linux
Install the one-time Fedora Tauri v2 development headers:
```bash
sudo dnf install -y webkit2gtk4.1-devel gtk3-devel libsoup3-devel libappindicator-gtk3-devel librsvg2-devel openssl-devel patchelf
```
Then build the native `.rpm` and `.AppImage` installers:
```bash
chmod +x infra/scripts/build-desktop.sh
./infra/scripts/build-desktop.sh
```
Installers are written to `desktop/src-tauri/target/release/bundle/`.

## Building Windows (`.exe` & `.msi`) + Linux (`.AppImage`, `.rpm`, `.deb`)
- **Automated (Recommended):** Push a version tag (e.g. `git tag v1.0.0 && git push --tags`) or manually trigger `.github/workflows/build-desktop.yml` in GitHub Actions to produce signed-ready native Linux and Windows installers on native runners.
- **Local Cross-Compile from Fedora:** Install `nsis`, `lld`, `llvm`, `rustup target add x86_64-pc-windows-msvc`, and `cargo install cargo-xwin`, then run:
  ```bash
  ./infra/scripts/build-desktop.sh --windows
  ```
