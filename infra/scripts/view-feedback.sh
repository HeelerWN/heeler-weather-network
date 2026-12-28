#!/usr/bin/env bash
set -euo pipefail

# View incoming user suggestions & feedback saved in Heeler Weather Network's local SQLite DB
# Usage: ./infra/scripts/view-feedback.sh

TOKEN_FILE="${HOME}/.config/heeler-weather/admin.token"
TOKEN="${HEELER_ADMIN_TOKEN:-}"
if [[ -z "${TOKEN}" && -r "${TOKEN_FILE}" ]]; then
  TOKEN="$(<"${TOKEN_FILE}")"
fi
if [[ -z "${TOKEN}" ]]; then
  echo "ERROR: Admin token not found at ${TOKEN_FILE}. Start heeler-weather.service first." >&2
  exit 1
fi
printf 'header = "X-Heeler-Admin-Token: %s"\n' "${TOKEN}" | curl --noproxy '*' -fsS -K - "http://127.0.0.1:8000/api/admin/feedback" | python3 -m json.tool
