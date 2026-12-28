#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — GMKtec K1 Failover Tunnel Setup (failover.heelerwn.com)
# Saves the Cloudflare Tunnel token atomically with chmod 600 and installs
# cloudflared-failover.service in STANDBY mode (started automatically by watchdog).

if [[ $# -gt 0 ]]; then
  echo "ERROR: Do not pass the Cloudflare Tunnel token on the command line (it leaks into shell history and /proc/cmdline)." >&2
  echo "Run without arguments for a hidden prompt, or pipe via stdin: bash infra/k1-failover/setup-k1-tunnel.sh" >&2
  exit 1
fi

if [[ -t 0 ]]; then
  read -r -s -p "Paste Cloudflare Failover Tunnel Token (failover.heelerwn.com, hidden): " RAW_INPUT
  echo ""
else
  IFS= read -r RAW_INPUT || true
fi
if [[ -z "$RAW_INPUT" ]]; then
  echo "ERROR: A Cloudflare Tunnel token is required." >&2
  exit 1
fi

TOKEN="$(printf '%s' "$RAW_INPUT" | grep -oE 'eyJ[A-Za-z0-9+/=_-]+' | head -n 1 || true)"
if [[ -z "$TOKEN" || ${#TOKEN} -lt 40 ]]; then
  echo "ERROR: Token does not look like a valid Cloudflare Tunnel token (expected eyJ...)." >&2
  exit 1
fi
if ! python3 -c 'import base64,json,sys; t=sys.stdin.read().strip().replace("+","-").replace("/","_"); pad="="*((4-len(t)%4)%4); d=json.loads(base64.urlsafe_b64decode(t+pad)); assert isinstance(d,dict) and all(k in d for k in ("a","t","s"))' <<<"$TOKEN" 2>/dev/null; then
  echo "ERROR: Cloudflare Tunnel token failed Base64/JSON structure validation (expected {\"a\",\"t\",\"s\"})." >&2
  exit 1
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "ERROR: cloudflared is not installed. Run setup-k1-node.sh first." >&2
  exit 1
fi

CONF_DIR="$HOME/.config/heeler-weather"
UNIT_DIR="$HOME/.config/systemd/user"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$CONF_DIR" "$UNIT_DIR"
chmod 700 "$CONF_DIR"

(
  umask 077
  TMP_FILE="$(mktemp "$CONF_DIR/.cloudflared-failover.env.XXXXXX")"
  printf 'TUNNEL_TOKEN=%s\n' "$TOKEN" > "$TMP_FILE"
  mv -f "$TMP_FILE" "$CONF_DIR/cloudflared-failover.env"
)
chmod 600 "$CONF_DIR/cloudflared-failover.env"

cp "$SCRIPT_DIR/systemd/cloudflared-failover.service" "$UNIT_DIR/cloudflared-failover.service"
systemctl --user daemon-reload
KEEP_TUNNEL_ALWAYS_ON=1
if [[ -f "$CONF_DIR/k1-failover.env" ]]; then
  # shellcheck disable=SC1090
  source "$CONF_DIR/k1-failover.env"
fi
if [[ "${KEEP_TUNNEL_ALWAYS_ON:-1}" == "1" ]]; then
  systemctl --user enable --now cloudflared-failover.service
  echo ""
  echo "Failover tunnel configured at ~/.config/heeler-weather/cloudflared-failover.env (0600)."
  echo "Service cloudflared-failover.service is ENABLED & RUNNING (instant monitor failover; weather :8000 sleeps in STANDBY)."
else
  systemctl --user disable --now cloudflared-failover.service 2>/dev/null || true
  echo ""
  echo "Failover tunnel configured at ~/.config/heeler-weather/cloudflared-failover.env (0600)."
  echo "Service cloudflared-failover.service is installed in STANDBY (auto-started on primary outage)."
fi
echo "To test manually anytime: python3 infra/k1-failover/failover-watchdog.py --force-failover"
