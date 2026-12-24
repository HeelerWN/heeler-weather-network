#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Usage: sudo bash \"$0\"" >&2
  echo "Installs and enables weekly Fedora 45 security-only OS & cloudflared RPM updates (never auto-reboots)." >&2
  exit 1
fi

echo "[1/4] Installing dnf5-plugin-automatic..."
dnf install -y dnf5-plugin-automatic

echo "[2/4] Configuring /etc/dnf/automatic.conf (security-only, apply weekly, never auto-reboot)..."
install -d -m 0755 /etc/dnf
cat > /etc/dnf/automatic.conf <<'EOF'
[commands]
upgrade_type = security
download_updates = yes
apply_updates = yes
reboot = never
EOF
chmod 0644 /etc/dnf/automatic.conf

echo "[3/4] Scheduling dnf5-automatic.timer weekly on Sundays at 03:00 CT..."
install -d -m 0755 /etc/systemd/system/dnf5-automatic.timer.d
cat > /etc/systemd/system/dnf5-automatic.timer.d/weekly.conf <<'EOF'
[Timer]
OnCalendar=
OnCalendar=Sun *-*-* 03:00:00
RandomizedDelaySec=10min
Persistent=true
EOF
chmod 0644 /etc/systemd/system/dnf5-automatic.timer.d/weekly.conf

echo "[4/4] Reloading systemd and enabling dnf5-automatic.timer..."
systemctl daemon-reload
systemctl enable --now dnf5-automatic.timer
systemctl list-timers dnf5-automatic.timer --no-pager

echo "Done! Fedora 45 security-only updates will run every Sunday at 03:00 CT (with reboot = never)."
