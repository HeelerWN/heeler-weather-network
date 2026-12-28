#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — GMKtec K1 (Fedora + Radeon 680M + 40 GB RAM) Blackout/Failover Node Setup
# Safe to run alongside Podman Home Assistant (leaves port 8123 and Podman completely untouched!).
#
# Run as your regular Fedora user (will prompt for sudo only for dnf / grubby / linger):
#   bash infra/k1-failover/setup-k1-node.sh

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_DIR="$HOME/heeler-data/data"
MODELS_DIR="$HOME/heeler-data/models"
CONF_DIR="$HOME/.config/heeler-weather"
UNIT_DIR="$HOME/.config/systemd/user"

echo "=== Heeler Weather Network — GMKtec K1 Failover Node Setup ==="
echo "Repo: $REPO_DIR"
echo "Data: $DATA_DIR"
echo ""

echo "==> [1/7] Installing Fedora build & weather runtime packages (preserving Home Assistant/Podman)..."
sudo dnf install -y \
  gcc gcc-c++ pkg-config openssl-devel sqlite sqlite-devel \
  python3 python3-devel eccodes eccodes-devel \
  rsync curl jq mesa-vulkan-drivers vulkan-tools

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "==> Installing cloudflared..."
  sudo dnf install -y https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-x86_64.rpm
else
  echo "    cloudflared already installed: $(cloudflared --version | head -n 1)"
fi

echo "==> [2/7] Checking Ollama installation..."
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi
# Disable system-wide ollama.service so K1 runs our on-demand standby user unit (0% GPU/RAM in standby!)
if systemctl list-unit-files ollama.service &>/dev/null; then
  sudo systemctl disable --now ollama.service 2>/dev/null || true
fi

echo "==> [3/7] Tuning Linux amdgpu dynamic GTT pool (20 GB for Radeon 680M on 40 GB RAM)..."
# 20 GiB in 4 KiB pages = 5242880 pages; safe, dynamic (RAM stays free for Home Assistant when GPU is idle!)
if command -v grubby >/dev/null 2>&1; then
  CURRENT_ARGS="$(sudo grubby --info=DEFAULT | grep '^args=' || true)"
  if [[ "$CURRENT_ARGS" != *"ttm.pages_limit="* ]]; then
    sudo grubby --update-kernel=ALL --args="ttm.pages_limit=5242880 ttm.page_pool_size=5242880"
    echo "    Added dynamic 20 GB Radeon 680M GTT pool to kernel args (active after next reboot)."
  else
    echo "    ttm.pages_limit already configured."
  fi
fi

echo "==> [4/7] Installing Rust toolchain & building backend-rs (--release)..."
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
(cd "$REPO_DIR/backend-rs" && cargo build --release)

echo "==> [5/7] Setting up Python weather worker venv (uv)..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
(cd "$REPO_DIR/backend" && uv sync)
# Install lightweight CPU-only PyTorch (~180 MB) so Phase 3 AI Future Radar Nowcast (ar_radar_nowcast_v3.pt) runs on K1
uv pip install --python "$REPO_DIR/backend/.venv/bin/python" --index-url https://download.pytorch.org/whl/cpu torch

echo "==> [6/7] Preparing directories, default config, and K1 systemd user units..."
mkdir -p "$DATA_DIR" "$MODELS_DIR" "$CONF_DIR" "$UNIT_DIR" "$REPO_DIR/frontend/dist"
chmod 700 "$CONF_DIR" "$DATA_DIR" "$MODELS_DIR"

if [[ ! -f "$CONF_DIR/k1-failover.env" ]]; then
  (
    umask 077
    cat > "$CONF_DIR/k1-failover.env" <<EOF
# Heeler Weather Network — GMKtec K1 Failover Node Configuration (chmod 600)
PRIMARY_HEALTH_URL=https://origin.heelerwn.com/api/health
CHECK_INTERVAL_SEC=30
FAILOVER_AFTER_FAILS=3
FAILBACK_AFTER_OK=6
ENABLE_FB_POSTER_ON_FAILOVER=1
FB_FAILOVER_DELAY_SEC=300
KEEP_TUNNEL_ALWAYS_ON=1
WARM_LLM_MODEL=heeler-met-surge:7b-v4

# Co-hosted Home Assistant / Cortana Ollama GPU handoff (unloads pinned GPU model on failover, reloads on standby)
COHOST_OLLAMA_URL=http://127.0.0.1:11435
COHOST_RELOAD_ON_STANDBY=1

# Home Assistant local REST sensor endpoint (loopback only — never bind 0.0.0.0 on LAN!)
STATUS_HTTP_BIND=127.0.0.1
STATUS_HTTP_PORT=8790
HA_STATUS_FILE=$HOME/heeler-data/failover_status.json

# Optional LAN standby sync over SSH (leave blank to run 100% standalone live mode)
# Example: PRIMARY_SSH_TARGET=HeelerWN@192.168.1.121
PRIMARY_SSH_TARGET=
PRIMARY_SYNC_RESTRICTED=0
PRIMARY_DATA_DIR="/mnt/heeler-data/heeler-weather/data"
PRIMARY_MODELS_DIR="/mnt/heeler-data/heeler-weather/training/models"
PRIMARY_REPO_DIR="/home/HeelerWN/Desktop/HeelerWN AI systm"
LOCAL_DATA_DIR="$DATA_DIR"
LOCAL_MODELS_DIR="$MODELS_DIR"
LOCAL_REPO_DIR="$REPO_DIR"
EOF
  )
  chmod 600 "$CONF_DIR/k1-failover.env"
  echo "    Created $CONF_DIR/k1-failover.env (0600)."
fi

# Render systemd templates with the exact local REPO_DIR path (safe for any path characters)
for unit_file in "$SCRIPT_DIR"/systemd/*; do
  base="$(basename "$unit_file")"
  python3 -c 'import pathlib,sys; pathlib.Path(sys.argv[2]).write_text(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").replace("__REPO_DIR__", sys.argv[3]), encoding="utf-8")' "$unit_file" "$UNIT_DIR/$base" "$REPO_DIR"
done

echo "==> [7/7] Enabling user lingering and STANDBY watchdog/sync services..."
sudo loginctl enable-linger "$USER"
systemctl --user daemon-reload

# Keep active weather stack STOPPED/DISABLED in standby — NEVER disrupt an active live failover!
if systemctl --user is-active --quiet heeler-weather-k1.service; then
  echo "    NOTE: K1 failover is currently ACTIVE — skipping disable/stop of active failover services."
else
  systemctl --user disable --now \
    ollama-k1.service \
    heeler-weather-k1.service \
    heeler-fb-poster-k1.timer \
    heeler-fb-poster-k1.service 2>/dev/null || true
fi

# Enable lightweight watchdog (15 MB RAM) + 30-min standby sync timer (+ K1 monitor & tunnel if configured)
systemctl --user enable --now heeler-failover-watchdog.service heeler-k1-sync.timer
systemctl --user try-restart heeler-failover-watchdog.service 2>/dev/null || true
if [[ -f "$REPO_DIR/infra/scripts/ai-monitor.py" ]]; then
  systemctl --user enable --now heeler-ai-monitor-k1.service
  systemctl --user try-restart heeler-ai-monitor-k1.service 2>/dev/null || true
fi
if [[ -f "$CONF_DIR/cloudflared-failover.env" ]]; then
  KEEP_TUNNEL_ALWAYS_ON=1
  if [[ -f "$CONF_DIR/k1-failover.env" ]]; then
    # shellcheck disable=SC1090
    source "$CONF_DIR/k1-failover.env"
  fi
  if [[ "${KEEP_TUNNEL_ALWAYS_ON:-1}" == "1" ]]; then
    systemctl --user enable --now cloudflared-failover.service
    systemctl --user try-restart cloudflared-failover.service 2>/dev/null || true
  elif ! systemctl --user is-active --quiet heeler-weather-k1.service; then
    systemctl --user disable --now cloudflared-failover.service 2>/dev/null || true
  fi
fi

echo ""
echo "=== K1 Failover Node Setup Complete! ==="
echo "Next steps (see infra/k1-failover/README.md):"
echo "  1. Copy ~/.config/heeler-weather/origin-secret.env from your main rig (chmod 600)."
echo "  2. Copy heeler-met-surge-7b-v4-q6_k.gguf + Modelfile.surge7b-v4 and register with Ollama."
echo "  3. Run: bash infra/k1-failover/setup-k1-tunnel.sh  (for failover.heelerwn.com)"
echo "  4. Check watchdog status: python3 infra/k1-failover/failover-watchdog.py --status"
echo "  5. Enable Fedora security-only auto-updates: sudo bash infra/scripts/setup-os-security-updates.sh"
