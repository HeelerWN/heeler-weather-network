#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Node 2 (GMKtec K1 / Ryzen 7 6800H) 24/7 Reliability & Stability Upgrades (v4)
#
# Hardens Node 2 against:
#   1. AMD Ryzen 7 6800H deep C3 idle-voltage resets (processor.max_cstate=2)
#   2. AMD Radeon 680M (Rembrandt / gfx1035 / DCN 3.1) Data Fabric Sync Floods (0x08000800) & compute ring hangs:
#      - iommu=pt                     (passthrough host DMA; eliminates AMD-Vi DMA-FQ lazy-TLB Sync Flood races)
#      - amdgpu.gpu_recovery=1
#      - amdgpu.sg_display=0          (ban Scatter-Gather GTT display scanout across asymmetric DDR5 DIMMs)
#      - amdgpu.dcdebugmask=0x10      (disable DCN 3.1 PSR / display power-gating glitches)
#      - amdgpu.ppfeaturemask=0xfff73fff (disable GFXOFF 0x8000 core power-gating transitions during Vulkan compute)
#      - amdgpu.cwsr_enable=0         (disable RDNA2 Compute Wave Save/Restore preemption deadlocks)
#      - amdgpu.runpm=0               (disable amdgpu runtime PM suspend/resume transitions on active iGPU)
#      - ttm.pages_limit=4194304 ttm.page_pool_size=4194304 (16 GiB GTT cap instead of 24 GiB across 32GB+8GB flex RAM)
#   3. MAXIO MAP1202 DRAM-less NVMe APST deep-sleep drops (nvme_core.default_ps_max_latency_us=0)
#   4. PCIe ASPM L1/L1SS stalls across NVMe, MT7921K Wi-Fi, RTL8125 2.5GbE & USB4 (pcie_aspm=off + udev PM pin)
#   5. MediaTek MT7921K Wi-Fi power-save drops & reconnect give-ups (disable_aspm=1, powersave=2, infinite retries)
#   6. Accidental sleep/suspend/hibernate at the login greeter or idle timeouts
#   7. Hard OS freezes without recovery (AMD sp5100_tco hardware watchdog /dev/watchdog0)
#   8. Kernel panic/oops hangs, DRAM-less SSD multi-GB dirty write stalls, zram latency, pasta ENOBUFS & inotify limits
#   9. Pre-crash log loss & journal corruption (journald 10s sync + systemd-pstore)
#  10. RTC local-time 6-hour early-boot log shift (UTC RTC)
#  11. Single-point-of-failure router DNS stalls (systemd-resolved FallbackDNS 1.1.1.1 / 9.9.9.9)
#  12. Unattended Wi-Fi firmware wedging (self-healing 2-min gateway watchdog timer)
#  13. Silent Btrfs bitrot after power events (monthly idle-priority Btrfs scrub timer + smartd check)
#
# Usage (on Node 2, or via ssh -t k1):
#   sudo bash ~/heeler-weather-network/infra/scripts/harden-node2-stability.sh
#   sudo bash ~/heeler-weather-network/infra/scripts/harden-node2-stability.sh --reboot
#   bash ~/heeler-weather-network/infra/scripts/harden-node2-stability.sh --dry-run
#
# Idempotent: safe to re-run at any time.

DRY_RUN=0
DO_REBOOT=0
WIFI_IFACE="wlp3s0"
ETH_IFACE="enp2s0"
WIFI_CON="NightHawk"
GATEWAY_IP="192.168.1.1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --reboot) DO_REBOOT=1; shift ;;
    --wifi-iface)
      [[ $# -ge 2 ]] || { echo "ERROR: --wifi-iface requires a value." >&2; exit 1; }
      WIFI_IFACE="$2"
      shift 2
      ;;
    --wifi-con)
      [[ $# -ge 2 ]] || { echo "ERROR: --wifi-con requires a value." >&2; exit 1; }
      WIFI_CON="$2"
      shift 2
      ;;
    --gateway)
      [[ $# -ge 2 ]] || { echo "ERROR: --gateway requires an IPv4 address." >&2; exit 1; }
      GATEWAY_IP="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,26p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if ! python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "$GATEWAY_IP" 2>/dev/null; then
  echo "ERROR: Invalid --gateway IPv4 address: $GATEWAY_IP" >&2
  exit 1
fi

write_atomic() {
  local dest="$1"
  local mode="$2"
  local content="$3"
  local dir tmp
  dir="$(dirname "$dest")"
  install -d -m 755 "$dir"
  tmp="$(mktemp "${dir}/.$(basename "$dest").XXXXXX")"
  printf '%s' "$content" > "$tmp"
  chmod "$mode" "$tmp"
  mv -f "$tmp" "$dest"
}

echo "=== Heeler Weather Network — Node 2 (GMKtec K1) Reliability Upgrades (v4) ==="
echo "  Host           : $(hostname)"
echo "  Kernel         : $(uname -r)"
echo "  Wi-Fi iface/AP : ${WIFI_IFACE} / ${WIFI_CON} (eth fallback: ${ETH_IFACE})"
echo "  Gateway probe  : ${GATEWAY_IP}"
echo "  Reboot after   : $([[ "$DO_REBOOT" == "1" ]] && echo yes || echo no)"
echo ""

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[DRY RUN] 1. Kernel boot flags (grubby --update-kernel=ALL):"
  echo "  --remove-args=\"ttm.pages_limit ttm.page_pool_size pcie_aspm.policy\""
  echo "  --args=\"processor.max_cstate=2 iommu=pt amdgpu.gpu_recovery=1 amdgpu.sg_display=0 amdgpu.dcdebugmask=0x10 amdgpu.ppfeaturemask=0xfff73fff amdgpu.cwsr_enable=0 amdgpu.runpm=0 ttm.pages_limit=4194304 ttm.page_pool_size=4194304 nvme_core.default_ps_max_latency_us=0 pcie_aspm=off\""
  echo "  + live disable cpuidle C3 (IOPORT 0x415) on all online CPUs"
  echo ""
  echo "[DRY RUN] 2. MediaTek MT7921K Wi-Fi & PCIe Runtime PM pin:"
  echo "  /etc/modprobe.d/99-heeler-mt7921e.conf -> options mt7921e disable_aspm=1"
  echo "  /etc/NetworkManager/conf.d/90-heeler-wifi-reliability.conf -> [connection] wifi.powersave = 2"
  echo "  /etc/udev/rules.d/90-heeler-pci-pm-on.rules -> power/control=on for MAXIO NVMe (1e4b:1202), MT7921K (14c3:0608), RTL8125 (10ec:8125)"
  echo "  nmcli connection modify '${WIFI_CON}' 802-11-wireless.powersave 2 connection.autoconnect yes connection.autoconnect-retries 0"
  echo "  iw dev '${WIFI_IFACE}' set power_save off"
  echo ""
  echo "[DRY RUN] 3. Mask sleep/suspend/hibernate targets (24/7 server mode)"
  echo "[DRY RUN] 4. Hardware watchdog auto-recovery (sp5100_tco -> /dev/watchdog0, RuntimeWatchdogSec=60s)"
  echo "[DRY RUN] 5. Sysctl stability, DRAM-less SSD dirty write caps (64M/256M), zram page-cluster=0, pasta netlink buffers & inotify"
  echo "[DRY RUN] 6. Journald fast 10s sync & systemd-pstore crash forensics"
  echo "[DRY RUN] 7. Hardware clock (RTC) to UTC"
  echo "[DRY RUN] 8. DNS resilience (/etc/systemd/resolved.conf.d/90-heeler-dns-fallback.conf -> FallbackDNS=1.1.1.1 9.9.9.9)"
  echo "[DRY RUN] 9. Self-healing Wi-Fi gateway watchdog (/usr/local/sbin/heeler-wifi-watchdog.sh + 2-min timer)"
  echo "[DRY RUN] 10. Monthly idle-priority Btrfs checksum scrub timer (heeler-btrfs-scrub.timer) & smartd check"
  exit 0
fi

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "ERROR: Run with sudo (or pass --dry-run to preview)." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 1. Ryzen 7 6800H C-States, AMDGPU Recovery, MAXIO NVMe APST & PCIe ASPM
# ---------------------------------------------------------------------------
echo "==> [1/10] Updating kernel boot flags (Ryzen C-state, IOMMU passthrough, Rembrandt AMDGPU Sync-Flood & runtime-PM hardening, 16 GiB TTM cap, MAXIO NVMe APST off, PCIe ASPM off)..."
if ! command -v grubby >/dev/null 2>&1; then
  echo "ERROR: grubby not found!" >&2
  exit 1
fi
grubby --update-kernel=ALL --remove-args="ttm.pages_limit ttm.page_pool_size pcie_aspm.policy"
grubby --update-kernel=ALL --args="processor.max_cstate=2 iommu=pt amdgpu.gpu_recovery=1 amdgpu.sg_display=0 amdgpu.dcdebugmask=0x10 amdgpu.ppfeaturemask=0xfff73fff amdgpu.cwsr_enable=0 amdgpu.runpm=0 ttm.pages_limit=4194304 ttm.page_pool_size=4194304 nvme_core.default_ps_max_latency_us=0 pcie_aspm=off"

c3_disabled=0
for state_dir in /sys/devices/system/cpu/cpu*/cpuidle/state*; do
  [[ -f "${state_dir}/name" && -f "${state_dir}/disable" ]] || continue
  if [[ "$(cat "${state_dir}/name" 2>/dev/null || true)" == "C3" ]]; then
    echo 1 > "${state_dir}/disable"
    c3_disabled=$((c3_disabled + 1))
  fi
done
echo "    Boot args updated for all kernels; live C3 state disabled on ${c3_disabled} logical CPUs."

# ---------------------------------------------------------------------------
# 2. MediaTek MT7921K Wi-Fi & PCIe Runtime PM Pinning
# ---------------------------------------------------------------------------
echo ""
echo "==> [2/10] Hardening MediaTek MT7921K Wi-Fi & pinning PCIe runtime PM (NVMe/Wi-Fi/2.5GbE)..."
write_atomic /etc/modprobe.d/99-heeler-mt7921e.conf 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
# Prevents PCIe ASPM L1 stalls/disconnects on MediaTek MT7921K + AMD Rembrandt.
options mt7921e disable_aspm=1
"

write_atomic /etc/NetworkManager/conf.d/90-heeler-wifi-reliability.conf 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
# 2 = NM_SETTING_WIRELESS_POWERSAVE_DISABLE
[connection]
wifi.powersave = 2
"

write_atomic /etc/udev/rules.d/90-heeler-pci-pm-on.rules 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
# Keep PCIe runtime PM strictly ON for MAXIO MAP1202 NVMe, MediaTek MT7921K Wi-Fi, and Realtek RTL8125 2.5GbE.
ACTION==\"add|change\", SUBSYSTEM==\"pci\", ATTR{vendor}==\"0x1e4b\", ATTR{device}==\"0x1202\", ATTR{power/control}=\"on\"
ACTION==\"add|change\", SUBSYSTEM==\"pci\", ATTR{vendor}==\"0x14c3\", ATTR{device}==\"0x0608\", ATTR{power/control}=\"on\"
ACTION==\"add|change\", SUBSYSTEM==\"pci\", ATTR{vendor}==\"0x10ec\", ATTR{device}==\"0x8125\", ATTR{power/control}=\"on\"
"
udevadm control --reload-rules >/dev/null 2>&1 || true

for pci_dev in 0000:01:00.0 0000:02:00.0 0000:03:00.0; do
  if [[ -w "/sys/bus/pci/devices/${pci_dev}/power/control" ]]; then
    echo on > "/sys/bus/pci/devices/${pci_dev}/power/control" || true
  fi
done

if command -v nmcli >/dev/null 2>&1 && nmcli -t -f NAME connection show | grep -Fxq "$WIFI_CON"; then
  nmcli connection modify "$WIFI_CON" \
    802-11-wireless.powersave 2 \
    connection.autoconnect yes \
    connection.autoconnect-retries 0
  echo "    Updated NetworkManager profile '${WIFI_CON}' (powersave=disable, autoconnect-retries=infinite)."
else
  echo "    NOTE: NetworkManager profile '${WIFI_CON}' not found; global conf.d drop-in still installed."
fi

if command -v iw >/dev/null 2>&1 && ip link show "$WIFI_IFACE" >/dev/null 2>&1; then
  iw dev "$WIFI_IFACE" set power_save off || echo "    WARNING: could not toggle live power_save on ${WIFI_IFACE}"
  echo "    Live Wi-Fi power_save on ${WIFI_IFACE}: $(iw dev "$WIFI_IFACE" get power_save 2>/dev/null || echo unknown)"
fi

# ---------------------------------------------------------------------------
# 3. Mask Sleep / Suspend / Hibernate Targets
# ---------------------------------------------------------------------------
echo ""
echo "==> [3/10] Masking sleep/suspend/hibernate targets (prevent greeter/idle sleep)..."
systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target >/dev/null
echo "    Masked: sleep.target, suspend.target, hibernate.target, hybrid-sleep.target."

# ---------------------------------------------------------------------------
# 4. Hardware Watchdog Auto-Recovery (AMD sp5100_tco)
# ---------------------------------------------------------------------------
echo ""
echo "==> [4/10] Enabling systemd hardware watchdog (RuntimeWatchdogSec=60s via /dev/watchdog0)..."
write_atomic /etc/systemd/system.conf.d/90-heeler-watchdog.conf 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
# Uses AMD sp5100_tco hardware watchdog (/dev/watchdog0) to auto-reboot if OS ever hard-freezes.
[Manager]
RuntimeWatchdogSec=60s
RebootWatchdogSec=5min
"
systemctl daemon-reload
echo "    Hardware watchdog configured and systemd reloaded."

# ---------------------------------------------------------------------------
# 5. Sysctl: Panic Auto-Reboot, DRAM-less SSD Write Caps, ZRAM, Pasta & Inotify
# ---------------------------------------------------------------------------
echo ""
echo "==> [5/10] Writing sysctl stability, DRAM-less SSD write-cache caps, zram & netlink buffer tuning..."
write_atomic /etc/sysctl.d/90-heeler-node2-stability.conf 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
# Auto-reboot 10s after kernel panic or oops instead of hanging indefinitely.
kernel.panic = 10
kernel.panic_on_oops = 1

# Cap dirty filesystem write cache (64 MiB background / 256 MiB hard cap instead of 10%/20% = 3.4-6.8 GiB)
# so the DRAM-less MAXIO MAP1202 NVMe SSD never stalls on multi-GB flush bursts or loses large dirty buffers.
vm.dirty_background_bytes = 67108864
vm.dirty_bytes = 268435456

# Optimal zero-readahead single-page paging for /dev/zram0 compressed RAM swap.
vm.page-cluster = 0

# Larger socket receive/send buffers to prevent rootless Podman pasta netlink ENOBUFS warnings.
net.core.rmem_max = 16777216
net.core.rmem_default = 1048576
net.core.wmem_max = 16777216

# Prevent inotify exhaustion under KDE Plasma + Podman + dev tools.
fs.inotify.max_user_instances = 1024
fs.inotify.max_user_watches = 524288
"
sysctl --system >/dev/null
echo "    Applied /etc/sysctl.d/90-heeler-node2-stability.conf."

# ---------------------------------------------------------------------------
# 6. Journald Fast Disk Flush & Crash Forensics (pstore)
# ---------------------------------------------------------------------------
echo ""
echo "==> [6/10] Hardening journald flush interval (10s) & enabling systemd-pstore..."
write_atomic /etc/systemd/journald.conf.d/90-heeler-persistence.conf 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
# Flush logs every 10s so pre-crash warnings survive sudden resets and avoid journal corruption.
[Journal]
Storage=persistent
SyncIntervalSec=10s
SystemMaxUse=1G
"
systemctl restart systemd-journald
if systemctl list-unit-files systemd-pstore.service >/dev/null 2>&1; then
  systemctl enable systemd-pstore.service >/dev/null 2>&1 || true
fi
echo "    journald restarted with 10s sync interval; systemd-pstore enabled."

# ---------------------------------------------------------------------------
# 7. Hardware Clock (RTC) in UTC
# ---------------------------------------------------------------------------
echo ""
echo "==> [7/10] Setting hardware clock (RTC) to UTC..."
timedatectl set-local-rtc 0
echo "    RTC set to UTC."

# ---------------------------------------------------------------------------
# 8. DNS Fallback Resilience (Separate from 99-heeler-no-llmnr.conf)
# ---------------------------------------------------------------------------
echo ""
echo "==> [8/10] Configuring systemd-resolved fallback DNS (1.1.1.1 / 9.9.9.9)..."
write_atomic /etc/systemd/resolved.conf.d/90-heeler-dns-fallback.conf 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
# Keeps LAN router (192.168.1.1) as primary DNS while adding Cloudflare/Quad9 fallback if router DNS stalls.
[Resolve]
FallbackDNS=1.1.1.1 9.9.9.9
"
systemctl restart systemd-resolved
echo "    systemd-resolved restarted with FallbackDNS=1.1.1.1 9.9.9.9."

# ---------------------------------------------------------------------------
# 9. Self-Healing Wi-Fi Connectivity Watchdog (Every 2 Minutes)
# ---------------------------------------------------------------------------
echo ""
echo "==> [9/10] Installing self-healing Wi-Fi gateway watchdog (heeler-wifi-watchdog.timer)..."
write_atomic /usr/local/sbin/heeler-wifi-watchdog.sh 755 \
"#!/usr/bin/env bash
set -euo pipefail

WIFI_IFACE='${WIFI_IFACE}'
ETH_IFACE='${ETH_IFACE}'
GATEWAY_IP='${GATEWAY_IP}'
STATE_DIR='/run/heeler-wifi-watchdog'
FAIL_FILE=\"\${STATE_DIR}/fail_count\"

install -d -m 700 \"\${STATE_DIR}\"

# If wired Ethernet is active with an IPv4 address, do nothing.
if ip -4 -o addr show dev \"\${ETH_IFACE}\" scope global 2>/dev/null | grep -q 'inet '; then
  echo 0 > \"\${FAIL_FILE}\"
  exit 0
fi

# Fast gateway reachability check (2 pings, 2s timeout).
if ping -c 2 -W 2 -q \"\${GATEWAY_IP}\" >/dev/null 2>&1; then
  prev=0
  [[ -f \"\${FAIL_FILE}\" ]] && prev=\"\$(cat \"\${FAIL_FILE}\" 2>/dev/null || echo 0)\"
  if [[ \"\${prev}\" =~ ^[0-9]+$ ]] && (( prev > 0 )); then
    logger -t heeler-wifi-watchdog \"Gateway \${GATEWAY_IP} reachable again after \${prev} failed check(s).\"
  fi
  echo 0 > \"\${FAIL_FILE}\"
  exit 0
fi

fails=0
[[ -f \"\${FAIL_FILE}\" ]] && fails=\"\$(cat \"\${FAIL_FILE}\" 2>/dev/null || echo 0)\"
[[ \"\${fails}\" =~ ^[0-9]+$ ]] || fails=0
fails=\$((fails + 1))
echo \"\${fails}\" > \"\${FAIL_FILE}\"

logger -t heeler-wifi-watchdog \"Gateway \${GATEWAY_IP} unreachable (consecutive failure \${fails}).\"

if (( fails == 3 )); then
  logger -t heeler-wifi-watchdog \"Triggering gentle NetworkManager reconnect on \${WIFI_IFACE}...\"
  nmcli device connect \"\${WIFI_IFACE}\" >/dev/null 2>&1 || true
elif (( fails >= 6 && fails % 3 == 0 )); then
  logger -t heeler-wifi-watchdog \"Cycling Wi-Fi radio to recover wedged MT7921K firmware (failure \${fails})...\"
  nmcli radio wifi off >/dev/null 2>&1 || true
  sleep 2
  nmcli radio wifi on >/dev/null 2>&1 || true
  sleep 3
  nmcli device connect \"\${WIFI_IFACE}\" >/dev/null 2>&1 || true
fi
"

write_atomic /etc/systemd/system/heeler-wifi-watchdog.service 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
[Unit]
Description=Heeler Node 2 — Self-Healing Wi-Fi Gateway Watchdog
After=NetworkManager.service

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/heeler-wifi-watchdog.sh
MemoryMax=32M
CPUQuota=10%
"

write_atomic /etc/systemd/system/heeler-wifi-watchdog.timer 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
[Unit]
Description=Heeler Node 2 — Run Wi-Fi Gateway Watchdog Every 2 Minutes

[Timer]
OnBootSec=2min
OnUnitActiveSec=2min
AccuracySec=15s
Unit=heeler-wifi-watchdog.service

[Install]
WantedBy=timers.target
"

# ---------------------------------------------------------------------------
# 10. Monthly Btrfs Data & Metadata Checksum Scrub + SMART Monitoring
# ---------------------------------------------------------------------------
echo ""
echo "==> [10/10] Installing monthly Btrfs integrity scrub timer & verifying smartd..."
write_atomic /etc/systemd/system/heeler-btrfs-scrub.service 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
[Unit]
Description=Heeler Node 2 — Monthly Btrfs Checksum Integrity Scrub (/)

[Service]
Type=oneshot
Nice=19
IOSchedulingClass=idle
ExecStart=/usr/sbin/btrfs scrub start -Bd /
"

write_atomic /etc/systemd/system/heeler-btrfs-scrub.timer 644 \
"# Managed by Heeler Weather Network (infra/scripts/harden-node2-stability.sh)
[Unit]
Description=Heeler Node 2 — Monthly Btrfs Checksum Scrub Timer (1st at 04:00)

[Timer]
OnCalendar=*-*-01 04:00:00
RandomizedDelaySec=15min
Persistent=true
Unit=heeler-btrfs-scrub.service

[Install]
WantedBy=timers.target
"

systemctl daemon-reload
systemctl enable --now heeler-wifi-watchdog.timer heeler-btrfs-scrub.timer >/dev/null
systemctl enable --now smartd.service >/dev/null 2>&1 || true
echo "    Enabled: heeler-wifi-watchdog.timer (every 2m), heeler-btrfs-scrub.timer (monthly), smartd.service."

# ---------------------------------------------------------------------------
# Verification Snapshot (Includes NVMe SMART & Btrfs Health)
# ---------------------------------------------------------------------------
echo ""
echo "=== Node 2 Deep Reliability Verification Snapshot ==="
echo "  Default kernel args  :"
grubby --info=DEFAULT | grep -E '^(kernel|args)=' || true
echo "  Live C3 disabled     : $(cat /sys/devices/system/cpu/cpu0/cpuidle/state3/disable 2>/dev/null || echo 'gone (max_cstate=2 active)')"
echo "  Wi-Fi power_save     : $(iw dev "$WIFI_IFACE" get power_save 2>/dev/null || echo n/a)"
echo "  Wi-Fi NM profile     :"
nmcli -f 802-11-wireless.powersave,connection.autoconnect,connection.autoconnect-retries con show "$WIFI_CON" 2>/dev/null || true
echo "  Sleep targets        : $((systemctl is-enabled sleep.target suspend.target hibernate.target hybrid-sleep.target 2>/dev/null || true) | tr '\n' ' ')"
echo "  Watchdog config      : $((systemctl show -p RuntimeWatchdogUSec -p RebootWatchdogUSec --value 2>/dev/null || true) | tr '\n' ' ')"
echo "  Fallback DNS         :"
resolvectl status 2>/dev/null | grep -iE "Current DNS|Fallback DNS|LLMNR" | head -n 5 || true
echo "  Sysctl values        :"
sysctl kernel.panic kernel.panic_on_oops vm.dirty_background_bytes vm.dirty_bytes vm.page-cluster net.core.rmem_max net.core.rmem_default fs.inotify.max_user_instances
echo "  RTC in local TZ      : $(timedatectl show -p LocalRTC --value 2>/dev/null || echo unknown)"
echo "  New timers           :"
systemctl list-timers heeler-wifi-watchdog.timer heeler-btrfs-scrub.timer --no-pager 2>/dev/null | head -n 6 || true
echo "  NVMe SMART health    :"
if command -v nvme >/dev/null 2>&1 && [[ -e /dev/nvme0 ]]; then
  nvme smart-log /dev/nvme0 2>/dev/null | grep -iE "critical_warning|temperature|available_spare|percentage_used|unsafe_shutdowns|media_errors|num_err_log_entries" || true
elif command -v smartctl >/dev/null 2>&1; then
  smartctl -H -A /dev/nvme0n1 2>/dev/null | grep -iE "PASSED|FAILED|Critical|Temperature|Available Spare|Percentage Used|Unsafe Shutdowns|Media and Data Integrity" || true
fi
echo "  Btrfs device stats   :"
btrfs device stats / 2>/dev/null || true
echo ""
echo "=== All Node 2 Deep Reliability Upgrades Applied! ==="
echo "NOTE: Reboot once when ready so 'iommu=pt', 'amdgpu.sg_display=0', 'amdgpu.dcdebugmask=0x10', 'amdgpu.ppfeaturemask=0xfff73fff', 'amdgpu.cwsr_enable=0', 'amdgpu.runpm=0', 'pcie_aspm=off', and the 16 GiB TTM cap activate on the kernel."

if [[ "$DO_REBOOT" == "1" ]]; then
  echo ""
  echo "==> --reboot requested: rebooting Node 2 cleanly in 3 seconds..."
  sleep 3
  systemctl reboot
fi
