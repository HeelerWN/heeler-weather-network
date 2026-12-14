#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — One-Command Cloudflare Tunnel Setup (Fedora 45, Rootless User Service)
# Usage: ./setup-cloudflare-tunnel.sh <YOUR_CLOUDFLARE_TUNNEL_TOKEN>
#
# Prerequisites in Cloudflare Zero Trust Dashboard (https://one.dash.cloudflare.com):
#   1. Networks -> Tunnels -> Create a Tunnel (Cloudflared) -> Name: "heeler-weather"
#   2. Copy the Tunnel Token
#   3. Under Public Hostname, point your domain (heelerwn.com and/or origin.heelerwn.com)
#      to HTTP service: http://127.0.0.1:8000

TOKEN="${1:-}"
if [[ -z "$TOKEN" ]]; then
    echo "Usage: $0 <CLOUDFLARE_TUNNEL_TOKEN>" >&2
    echo "" >&2
    echo "Get your token from Cloudflare Zero Trust -> Networks -> Tunnels -> Create a Tunnel." >&2
    echo "Map your public hostname to: http://127.0.0.1:8000" >&2
    exit 1
fi

if ! command -v cloudflared >/dev/null 2>&1; then
    echo "cloudflared is not installed yet. Install it on Fedora with:" >&2
    echo "  sudo dnf install -y https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-x86_64.rpm" >&2
    exit 1
fi

CONF_DIR="$HOME/.config/heeler-weather"
UNIT_DIR="$HOME/.config/systemd/user"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE="$SCRIPT_DIR/../systemd/cloudflared.service.template"

mkdir -p "$CONF_DIR" "$UNIT_DIR"
chmod 700 "$CONF_DIR"

printf 'CLOUDFLARE_TUNNEL_TOKEN=%s\n' "$TOKEN" > "$CONF_DIR/cloudflared.env"
chmod 600 "$CONF_DIR/cloudflared.env"

cp "$TEMPLATE" "$UNIT_DIR/cloudflared.service"

systemctl --user daemon-reload
systemctl --user enable --now cloudflared.service

echo ""
echo "Cloudflare Tunnel (cloudflared.service) is enabled and running!"
echo "Your Desktop 'Start Heeler Weather Network' launcher will also automatically manage it."
systemctl --user status cloudflared.service --no-pager -l | head -n 15
