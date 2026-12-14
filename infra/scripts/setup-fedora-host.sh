#!/usr/bin/env bash
set -euo pipefail

# One-time privileged host setup for Rootless Podman Quadlet + NVIDIA CDI on Fedora 45.
# Run with: sudo bash infra/scripts/setup-fedora-host.sh

TARGET_USER="${SUDO_USER:-HeelerWN}"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "ERROR: Please run this script with sudo:"
  echo "  sudo bash \"$0\""
  exit 1
fi

echo "==> [1/5] Stopping and disabling native host ollama.service (frees port 11434)..."
if systemctl list-unit-files ollama.service &>/dev/null; then
  systemctl disable --now ollama.service || true
  echo "    Disabled native host ollama.service. (/usr/local/bin/ollama CLI remains usable.)"
else
  echo "    Native host ollama.service not present; skipping."
fi

echo "==> [2/5] Installing NVIDIA Container Toolkit via dnf5..."
if ! command -v nvidia-ctk &>/dev/null; then
  dnf config-manager addrepo --overwrite \
    --from-repofile=https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo
  dnf install --assumeyes nvidia-container-toolkit
else
  echo "    nvidia-ctk already installed: $(nvidia-ctk --version | head -n 1)"
fi

echo "==> [3/5] Generating NVIDIA CDI spec at /etc/cdi/nvidia.yaml..."
mkdir -p /etc/cdi
nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
echo "    Registered CDI devices:"
nvidia-ctk cdi list

echo "==> [4/5] Enabling SELinux boolean container_use_devices..."
setsebool -P container_use_devices true
echo "    SELinux status: $(getenforce) | $(getsebool container_use_devices)"

echo "==> [5/5] Enabling systemd user lingering for ${TARGET_USER}..."
loginctl enable-linger "${TARGET_USER}"
loginctl show-user "${TARGET_USER}" -p Linger

echo ""
echo "Host prerequisites complete! Next, as your regular user (${TARGET_USER}), run:"
echo "  systemctl --user daemon-reload"
echo "  systemctl --user start ollama.service"
echo "  bash infra/scripts/verify-ollama-stack.sh"
echo ""
echo "Reminder: Re-run 'sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml' after any future NVIDIA driver upgrade."
