#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Hardened Peer-Only LAN SSH & Firewall Setup
# Applies strict key-only sshd drop-in (/etc/ssh/sshd_config.d/00-heeler-hardening.conf)
# so Heeler's rules win OpenSSH's first-match-wins precedence over vendor 40-*/50-* drop-ins,
# and locks firewalld port 22/tcp strictly to the peer machine's static LAN IP.
#
# Examples:
#   # Main PC (192.168.1.121) allowing ONLY K1 (192.168.1.36):
#   sudo bash infra/k1-failover/harden-host-ssh.sh \
#     --peer-ip 192.168.1.36 --allow-user HeelerWN
#
#   # K1 (192.168.1.36) allowing ONLY Main PC (192.168.1.121):
#   sudo bash infra/k1-failover/harden-host-ssh.sh \
#     --peer-ip 192.168.1.121 --allow-user HEELER_2
#
# Add --dry-run to preview without changing anything.

LISTEN_IP=""
PEER_IP=""
ALLOW_USER=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --listen-ip)
      [[ $# -ge 2 ]] || { echo "ERROR: --listen-ip requires a value." >&2; exit 1; }
      LISTEN_IP="$2"
      shift 2
      ;;
    --peer-ip)
      [[ $# -ge 2 ]] || { echo "ERROR: --peer-ip requires a value." >&2; exit 1; }
      PEER_IP="$2"
      shift 2
      ;;
    --allow-user)
      [[ $# -ge 2 ]] || { echo "ERROR: --allow-user requires a value." >&2; exit 1; }
      ALLOW_USER="$2"
      shift 2
      ;;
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

USER_RE='^[A-Za-z0-9._-]+$'
is_valid_ipv4() {
  python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "$1" 2>/dev/null
}

if [[ -n "$LISTEN_IP" ]]; then
  if ! is_valid_ipv4 "$LISTEN_IP"; then
    echo "ERROR: Invalid --listen-ip (must be a valid IPv4 address if specified)." >&2
    exit 1
  fi
  echo "WARNING: --listen-ip is deprecated and ignored (sshd intentionally omits ListenAddress for Wi-Fi boot resilience; firewalld + AllowUsers restrict access to --peer-ip)." >&2
fi
if [[ -z "$PEER_IP" ]] || ! is_valid_ipv4 "$PEER_IP" || [[ ! "$ALLOW_USER" =~ $USER_RE ]]; then
  echo "ERROR: Valid --peer-ip (IPv4) and --allow-user are required." >&2
  exit 1
fi

DROPIN_PATH="/etc/ssh/sshd_config.d/00-heeler-hardening.conf"
LEGACY_DROPIN_PATH="/etc/ssh/sshd_config.d/99-heeler-hardening.conf"
# Note: Intentionally omit ListenAddress <LAN_IP> so sshd starts cleanly at boot on Wi-Fi hosts
# BEFORE NetworkManager finishes DHCP; firewalld rich rules + AllowUsers strictly restrict access to PEER_IP.
DROPIN_CONTENT="$(cat <<EOF
# Managed by Heeler Weather Network (infra/k1-failover/harden-host-ssh.sh)
AddressFamily inet
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AuthenticationMethods publickey
AllowUsers ${ALLOW_USER}@${PEER_IP}
X11Forwarding no
AllowTcpForwarding no
AllowStreamLocalForwarding no
AllowAgentForwarding no
PermitTunnel no
MaxAuthTries 3
LoginGraceTime 20
ClientAliveInterval 300
ClientAliveCountMax 2
EOF
)"

RICH_RULE="rule family=\"ipv4\" source address=\"${PEER_IP}/32\" service name=\"ssh\" accept"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "=== DRY RUN: Would write ${DROPIN_PATH} ==="
  printf '%s\n' "$DROPIN_CONTENT"
  echo ""
  echo "=== DRY RUN: Would update firewalld default zone ==="
  echo "  firewall-cmd --permanent --remove-service=ssh"
  echo "  firewall-cmd --permanent --add-rich-rule='${RICH_RULE}'"
  echo "  firewall-cmd --reload"
  exit 0
fi

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "ERROR: Run with sudo (or pass --dry-run to preview)." >&2
  exit 1
fi

# Safety check: verify target user has at least one authorized SSH key before disabling password auth!
USER_HOME="$(getent passwd "$ALLOW_USER" | cut -d: -f6 || true)"
if [[ -z "$USER_HOME" || ! -s "$USER_HOME/.ssh/authorized_keys" ]]; then
  echo "ERROR: Refusing to disable password authentication because $USER_HOME/.ssh/authorized_keys is missing or empty!" >&2
  echo "Copy your SSH public key first (ssh-copy-id), then re-run this script." >&2
  exit 1
fi

echo "==> Writing hardened sshd drop-in: ${DROPIN_PATH}"
install -d -m 700 /etc/ssh/sshd_config.d
BACKUP_CONF=""
if [[ -f "$DROPIN_PATH" ]]; then
  BACKUP_CONF="$(mktemp /etc/ssh/sshd_config.d/.00-heeler-backup.XXXXXX)"
  cp -p "$DROPIN_PATH" "$BACKUP_CONF"
fi
TMP_CONF="$(mktemp /etc/ssh/sshd_config.d/.00-heeler-hardening.XXXXXX)"
printf '%s\n' "$DROPIN_CONTENT" > "$TMP_CONF"
chmod 600 "$TMP_CONF"
mv -f "$TMP_CONF" "$DROPIN_PATH"

echo "==> Validating sshd configuration (sshd -t)..."
if ! sshd -t; then
  echo "ERROR: sshd -t validation failed! Restoring previous sshd configuration." >&2
  if [[ -n "$BACKUP_CONF" && -f "$BACKUP_CONF" ]]; then
    mv -f "$BACKUP_CONF" "$DROPIN_PATH"
  else
    rm -f "$DROPIN_PATH"
  fi
  exit 1
fi
[[ -n "$BACKUP_CONF" ]] && rm -f "$BACKUP_CONF"
rm -f "$LEGACY_DROPIN_PATH"

systemctl reload-or-restart sshd
echo "    sshd reloaded cleanly."

if command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active --quiet firewalld; then
  echo "==> Locking firewalld SSH access strictly to ${PEER_IP}/32..."
  firewall-cmd --permanent --remove-service=ssh 2>/dev/null || true
  # Prune any stale peer-IP SSH rich rules before adding the current PEER_IP rule
  while IFS= read -r existing_rule; do
    if [[ "$existing_rule" == *'service name="ssh"'* && "$existing_rule" != "$RICH_RULE" ]]; then
      firewall-cmd --permanent --remove-rich-rule="$existing_rule" 2>/dev/null || true
    fi
  done < <(firewall-cmd --permanent --list-rich-rules 2>/dev/null || true)
  firewall-cmd --permanent --add-rich-rule="$RICH_RULE"
  firewall-cmd --reload
  echo "    Active firewalld rich rules:"
  firewall-cmd --list-rich-rules
else
  echo "WARNING: firewalld is not active; configure host firewall manually to restrict port 22 to ${PEER_IP}/32."
fi

echo ""
echo "=== SSH & Firewall Hardening Complete! ==="
echo "Listening sockets:"
ss -tlnp | grep ':22 ' || true
