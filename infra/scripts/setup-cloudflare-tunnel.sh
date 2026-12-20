#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — One-Command Cloudflare Tunnel Setup (Fedora 45, Rootless User Service)
# Usage: ./setup-cloudflare-tunnel.sh   (prompts securely without storing token in shell history)
#
# Prerequisites in Cloudflare Zero Trust Dashboard (https://one.dash.cloudflare.com):
#   1. Networks -> Tunnels -> Create a Tunnel (Cloudflared) -> Name: "heeler-weather"
#   2. Copy the Tunnel Token
#   3. Under Public Hostname, point your domain (heelerwn.com and/or origin.heelerwn.com)
#      to HTTP service: http://127.0.0.1:8000

RAW_INPUT="${*:-}"
if [[ -z "$RAW_INPUT" ]]; then
    read -r -s -p "Paste Cloudflare Tunnel Token (or full install line, hidden): " RAW_INPUT
    echo ""
fi
if [[ -z "$RAW_INPUT" ]]; then
    echo "ERROR: A Cloudflare Tunnel token is required." >&2
    exit 1
fi

# Auto-extract the base64 eyJ... token even if the user pasted the full Cloudflare install command
TOKEN="$(printf '%s' "$RAW_INPUT" | grep -oE 'eyJ[A-Za-z0-9_=-]+' | head -n 1 || true)"
if [[ -z "$TOKEN" || ${#TOKEN} -lt 40 ]]; then
    echo "ERROR: That does not look like a valid Cloudflare Tunnel token (it should start with 'eyJ...')." >&2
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

# Write atomically with mode 0600 using TUNNEL_TOKEN so cloudflared never exposes the secret in ps/cmdline
(
  umask 077
  TMP_FILE="$(mktemp "$CONF_DIR/.cloudflared.env.XXXXXX")"
  printf 'TUNNEL_TOKEN=%s\n' "$TOKEN" > "$TMP_FILE"
  mv -f "$TMP_FILE" "$CONF_DIR/cloudflared.env"
)
chmod 600 "$CONF_DIR/cloudflared.env"

cp "$TEMPLATE" "$UNIT_DIR/cloudflared.service"

systemctl --user daemon-reload
systemctl --user enable --now cloudflared.service

echo ""
echo "Cloudflare Tunnel (cloudflared.service) is enabled and running!"
echo "Your Desktop 'Start Heeler Weather Network' launcher will also automatically manage it."
systemctl --user status cloudflared.service -n 10 --no-pager -l || true
