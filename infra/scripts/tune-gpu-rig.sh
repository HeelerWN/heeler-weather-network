#!/usr/bin/env bash
# Conservative 24/7 GPU + CPU performance tuner for Heeler Weather Network (Fedora 45, Wayland-native NVML).
# Usage:
#   sudo ./infra/scripts/tune-gpu-rig.sh                 # Apply now
#   sudo ./infra/scripts/tune-gpu-rig.sh --install       # Apply now + install boot systemd service
#   sudo ./infra/scripts/tune-gpu-rig.sh --reset         # Revert all GPUs & CPU governor to stock defaults
set -euo pipefail

MODE="${1:-apply}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run with sudo: sudo $0 $*"
  exit 1
fi

apply_tuning() {
  local reset_flag="$1"

  # 1. CPU Governor & AMD P-State EPP (Ryzen 9 5900XT)
  local avail_govs=""
  avail_govs="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors 2>/dev/null || true)"
  if [[ -f /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference ]]; then
    local target_epp="balance_performance"
    [[ "${reset_flag}" == "reset" ]] && target_epp="power"
    for epp_f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/energy_performance_preference; do
      echo "${target_epp}" > "${epp_f}" 2>/dev/null || true
    done
  fi
  if command -v cpupower >/dev/null 2>&1; then
    if [[ "${reset_flag}" == "reset" ]]; then
      cpupower frequency-set -g powersave >/dev/null 2>&1 || true
    elif [[ " ${avail_govs} " == *" schedutil "* ]]; then
      cpupower frequency-set -g schedutil >/dev/null 2>&1 || true
    else
      cpupower frequency-set -g powersave >/dev/null 2>&1 || true
    fi
  fi

  # 2. Wayland-native NVML VRAM clock offsets + power ceilings (zero X11/Coolbits required)
  python3 - "${reset_flag}" <<'PY'
import ctypes, sys

reset = (len(sys.argv) > 1 and sys.argv[1] == "reset")
nvml = ctypes.CDLL("libnvidia-ml.so.1")
rc = nvml.nvmlInit_v2()
if rc != 0:
    raise SystemExit(f"nvmlInit_v2 failed: {rc}")

class ClockOffset(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("type", ctypes.c_int),
        ("pstate", ctypes.c_int),
        ("clockOffsetMHz", ctypes.c_int),
        ("minClockOffsetMHz", ctypes.c_int),
        ("maxClockOffsetMHz", ctypes.c_int),
    ]

NVML_CLOCK_OFFSET_V1 = (1 << 24) | ctypes.sizeof(ClockOffset)
NVML_CLOCK_MEM = 2

# Conservative 24/7 NVML memory offsets (effective data rate; half of this shows on nvidia-smi):
#   RTX 4080 / 4070 Ti (GDDR6X): +1600 MHz NVML (+800 MHz nvidia-smi, ~+7.5% bandwidth)
#   RTX 4060 Ti (GDDR6):         +1200 MHz NVML (+600 MHz nvidia-smi, ~+6.7% bandwidth)
PROFILES = {
    "RTX 4080":    {"mem_offset": 1600, "power_w": 355, "default_w": 320},
    "RTX 4070 Ti": {"mem_offset": 1600, "power_w": 305, "default_w": 285},
    "RTX 4060 Ti": {"mem_offset": 1200, "power_w": 160, "default_w": 160},
}

count = ctypes.c_uint(0)
if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
    nvml.nvmlShutdown()
    raise SystemExit("nvmlDeviceGetCount_v2 failed")

any_err = False
for i in range(count.value):
    h = ctypes.c_void_p()
    if nvml.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) != 0:
        print(f"GPU {i}: failed to get handle", file=sys.stderr)
        any_err = True
        continue
    buf = ctypes.create_string_buffer(96)
    nvml.nvmlDeviceGetName(h, buf, 96)
    name = buf.value.decode("utf-8", "replace")

    prof = None
    for key, p in PROFILES.items():
        if key in name:
            prof = p
            break
    if not prof:
        print(f"GPU {i} ({name}): skipped (no profile)")
        continue

    target_off = 0 if reset else prof["mem_offset"]
    target_mw = (prof["default_w"] if reset else prof["power_w"]) * 1000

    # Query allowed power range and clamp safely
    pmin = ctypes.c_uint(0)
    pmax = ctypes.c_uint(0)
    if nvml.nvmlDeviceGetPowerManagementLimitConstraints(h, ctypes.byref(pmin), ctypes.byref(pmax)) == 0:
        target_mw = max(pmin.value, min(pmax.value, target_mw))

    rc_p = nvml.nvmlDeviceSetPowerManagementLimit(h, ctypes.c_uint(target_mw))

    # Query allowed clock offset bounds before applying so we never exceed driver limits
    bounds = ClockOffset()
    bounds.version = NVML_CLOCK_OFFSET_V1
    bounds.type = NVML_CLOCK_MEM
    bounds.pstate = 0
    if nvml.nvmlDeviceGetClockOffsets(h, ctypes.byref(bounds)) == 0:
        if bounds.minClockOffsetMHz <= bounds.maxClockOffsetMHz and bounds.maxClockOffsetMHz > 0:
            target_off = max(bounds.minClockOffsetMHz, min(bounds.maxClockOffsetMHz, target_off))

    co = ClockOffset()
    co.version = NVML_CLOCK_OFFSET_V1
    co.type = NVML_CLOCK_MEM
    co.pstate = 0
    co.clockOffsetMHz = target_off
    rc_m = nvml.nvmlDeviceSetClockOffsets(h, ctypes.byref(co))

    # Read back applied offset
    chk = ClockOffset()
    chk.version = NVML_CLOCK_OFFSET_V1
    chk.type = NVML_CLOCK_MEM
    chk.pstate = 0
    nvml.nvmlDeviceGetClockOffsets(h, ctypes.byref(chk))

    cur_p = ctypes.c_uint(0)
    nvml.nvmlDeviceGetPowerManagementLimit(h, ctypes.byref(cur_p))

    if rc_p != 0 or rc_m != 0:
        any_err = True
    print(
        f"GPU {i} ({name}): mem_offset={chk.clockOffsetMHz:+d} MHz (rc={rc_m}) | "
        f"power_limit={cur_p.value/1000:.0f} W (rc={rc_p})"
    )

nvml.nvmlShutdown()
if any_err:
    raise SystemExit(1)
PY

  echo "CPU governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown) | EPP: $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || echo n/a)"
}

case "${MODE}" in
  --reset)
    apply_tuning reset
    ;;
  --install)
    apply_tuning apply
    install -m 0755 -o root -g root "$0" /usr/local/sbin/heeler-gpu-tune
    cat >/etc/systemd/system/heeler-gpu-tune.service <<'EOF'
[Unit]
Description=Heeler Weather Network Conservative GPU & CPU Tuner
After=nvidia-persistenced.service multi-user.target
Wants=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/heeler-gpu-tune
RemainAfterExit=yes
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
ReadWritePaths=/sys/devices/system/cpu /dev
RestrictAddressFamilies=none
RestrictNamespaces=yes
LockPersonality=yes
UMask=0077

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable --now heeler-gpu-tune.service
    echo "Installed and started /etc/systemd/system/heeler-gpu-tune.service (/usr/local/sbin/heeler-gpu-tune)"
    ;;
  apply|"")
    apply_tuning apply
    ;;
  *)
    echo "Usage: sudo $0 [--install|--reset]"
    exit 2
    ;;
esac
