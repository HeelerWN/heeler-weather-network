#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Fedora 45 Default-Deny Firewall, SSH & LLMNR Host Hardening
#
# Replaces FedoraWorkstation's wide-open 1025-65535/tcp,udp default ports with explicit
# Private-LAN allowlists, refreshes peer-only SSH hardening (including AllowStreamLocalForwarding no),
# and disables LLMNR (UDP/TCP 5355) in systemd-resolved.
#
# Usage:
#   # Node 1 (HeelerWN Main PC — 192.168.1.121):
#   sudo bash infra/scripts/harden-fedora-host.sh --node1
#
#   # Node 2 (GMKtec K1 Failover + Cortana — 192.168.1.36):
#   sudo bash ~/heeler-weather-network/infra/scripts/harden-fedora-host.sh --node2
#
# Add --dry-run to preview every command without modifying the system.

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
SSH_HARDEN_SCRIPT="$(cd "${SCRIPT_DIR}/../k1-failover" && pwd)/harden-host-ssh.sh"

ROLE=""
LAN_CIDR="192.168.1.0/24"
DRY_RUN=0
SKIP_KDECONNECT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --node1) ROLE="node1"; shift ;;
    --node2) ROLE="node2"; shift ;;
    --lan-cidr)
      [[ $# -ge 2 ]] || { echo "ERROR: --lan-cidr requires a CIDR value." >&2; exit 1; }
      LAN_CIDR="$2"
      shift 2
      ;;
    --no-kdeconnect) SKIP_KDECONNECT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '3,19p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$ROLE" != "node1" && "$ROLE" != "node2" ]]; then
  echo "ERROR: Specify --node1 or --node2 (use --dry-run to preview)." >&2
  exit 1
fi

if ! python3 -c 'import ipaddress,sys; ipaddress.IPv4Network(sys.argv[1], strict=False)' "$LAN_CIDR" 2>/dev/null; then
  echo "ERROR: Invalid --lan-cidr: $LAN_CIDR" >&2
  exit 1
fi

if [[ "$ROLE" == "node1" ]]; then
  PEER_IP="192.168.1.36"
  ALLOW_USER="HeelerWN"
  LAN_TCP_PORTS=("8090") # Offline local wikidown
  ROLE_LABEL="Node 1 (HeelerWN Main PC)"
else
  PEER_IP="192.168.1.121"
  ALLOW_USER="HEELER_2"
  LAN_TCP_PORTS=("8123") # Cortana ha-bridge + Fire HD 10 / Moto MC36F tablets
  ROLE_LABEL="Node 2 (GMKtec K1 Failover + Cortana)"
fi

if [[ ! -f "$SSH_HARDEN_SCRIPT" ]]; then
  echo "ERROR: Missing $SSH_HARDEN_SCRIPT" >&2
  exit 1
fi

echo "=== Heeler Fedora Host Hardening — ${ROLE_LABEL} ==="
echo "  SSH peer allowlist : ${ALLOW_USER}@${PEER_IP}/32"
echo "  Private LAN CIDR   : ${LAN_CIDR}"
echo "  LAN TCP allowlist  : ${LAN_TCP_PORTS[*]}"
echo "  LAN KDE Connect    : $([[ "$SKIP_KDECONNECT" == "1" ]] && echo disabled || echo "enabled (${LAN_CIDR})")"
echo "  LLMNR (port 5355)  : disabled"
echo ""

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[DRY RUN] 1. Refresh peer-only SSH hardening:"
  bash "$SSH_HARDEN_SCRIPT" --peer-ip "$PEER_IP" --allow-user "$ALLOW_USER" --dry-run
  echo ""
  echo "[DRY RUN] 2. Tighten firewalld default zone (close 1025-65535/tcp,udp & samba-client):"
  echo "  firewall-cmd --permanent --remove-port=1025-65535/tcp"
  echo "  firewall-cmd --permanent --remove-port=1025-65535/udp"
  echo "  firewall-cmd --permanent --remove-service=samba-client"
  for p in "${LAN_TCP_PORTS[@]}"; do
    echo "  firewall-cmd --permanent --add-rich-rule='rule family=\"ipv4\" source address=\"${LAN_CIDR}\" port port=\"${p}\" protocol=\"tcp\" accept'"
  done
  if [[ "$SKIP_KDECONNECT" != "1" ]]; then
    echo "  firewall-cmd --permanent --add-rich-rule='rule family=\"ipv4\" source address=\"${LAN_CIDR}\" service name=\"kdeconnect\" accept'"
  fi
  echo "  firewall-cmd --reload"
  echo ""
  echo "[DRY RUN] 3. Disable LLMNR in /etc/systemd/resolved.conf.d/99-heeler-no-llmnr.conf:"
  printf '[Resolve]\nLLMNR=no\n'
  echo "  systemctl restart systemd-resolved"
  exit 0
fi

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "ERROR: Run with sudo (or pass --dry-run to preview)." >&2
  exit 1
fi

echo "==> [1/3] Refreshing peer-only SSH hardening (${ALLOW_USER}@${PEER_IP})..."
bash "$SSH_HARDEN_SCRIPT" --peer-ip "$PEER_IP" --allow-user "$ALLOW_USER"

echo ""
echo "==> [2/3] Tightening firewalld default zone (closing wide-open 1025-65535/tcp,udp)..."
if ! command -v firewall-cmd >/dev/null 2>&1 || ! systemctl is-active --quiet firewalld; then
  echo "ERROR: firewalld is not active!" >&2
  exit 1
fi

# Add explicit LAN allowlists BEFORE removing the broad high-port range so active LAN flows never blip
for p in "${LAN_TCP_PORTS[@]}"; do
  firewall-cmd --permanent --add-rich-rule="rule family=\"ipv4\" source address=\"${LAN_CIDR}\" port port=\"${p}\" protocol=\"tcp\" accept" >/dev/null
done
if [[ "$SKIP_KDECONNECT" != "1" ]]; then
  firewall-cmd --permanent --add-rich-rule="rule family=\"ipv4\" source address=\"${LAN_CIDR}\" service name=\"kdeconnect\" accept" >/dev/null
fi

firewall-cmd --permanent --remove-port=1025-65535/tcp 2>/dev/null || true
firewall-cmd --permanent --remove-port=1025-65535/udp 2>/dev/null || true
firewall-cmd --permanent --remove-service=samba-client 2>/dev/null || true
firewall-cmd --reload

echo "    Active firewalld configuration:"
firewall-cmd --list-all

echo ""
echo "==> [3/3] Disabling LLMNR (UDP/TCP 5355) in systemd-resolved..."
install -d -m 755 /etc/systemd/resolved.conf.d
TMP_RES="$(mktemp /etc/systemd/resolved.conf.d/.99-heeler-no-llmnr.XXXXXX)"
printf '# Managed by Heeler Weather Network (infra/scripts/harden-fedora-host.sh)\n[Resolve]\nLLMNR=no\n' > "$TMP_RES"
chmod 644 "$TMP_RES"
mv -f "$TMP_RES" /etc/systemd/resolved.conf.d/99-heeler-no-llmnr.conf
systemctl restart systemd-resolved

echo ""
echo "=== Verification Snapshot (${ROLE_LABEL}) ==="
echo "  SSH forwarding flags :"
sshd -T 2>/dev/null | grep -E '^(allowtcpforwarding|allowstreamlocalforwarding|allowagentforwarding|passwordauthentication|permitrootlogin) ' || true
echo "  Port 5355 listeners  : $(ss -tulpn 2>/dev/null | grep -c ':5355 ' || true)"
echo "  LLMNR status         :"
resolvectl status 2>/dev/null | grep -i 'LLMNR' | head -n 3 || true
echo "=== Hardening Complete! ==="
