#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. NVIDIA CDI Check ==="
if ! command -v nvidia-ctk &>/dev/null; then
  echo "FAIL: nvidia-ctk not found. Run: sudo bash infra/scripts/setup-fedora-host.sh"
  exit 1
fi
nvidia-ctk cdi list

echo ""
echo "=== 2. SELinux Check ==="
echo "Mode: $(getenforce)"
getsebool container_use_devices

echo ""
echo "=== 3. Quadlet Service Status ==="
systemctl --user status ollama.service --no-pager

echo ""
echo "=== 4. GPU Isolation Verification Inside Container ==="
echo "Expected ONLY RTX 4080 (16GB) + RTX 4070 Ti (12GB) — RTX 4060 Ti must NOT appear:"
podman exec ollama nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv

echo ""
echo "=== 5. Loopback Binding Verification ==="
ss -tlnp | grep -E '11434|11435' || true

echo ""
echo "=== 6. Ollama API Smoke Test ==="
curl -sf http://127.0.0.1:11434/api/version
echo ""
podman exec ollama ollama ps

echo ""
echo "=== 7. Host Display GPU Check ==="
nvidia-smi --query-gpu=index,name,display_active,memory.used,memory.total --format=csv
echo "Tip: Make sure 'display_active' is Enabled on RTX 4060 Ti and Disabled on RTX 4080 & RTX 4070 Ti."
