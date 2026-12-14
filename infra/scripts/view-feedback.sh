#!/usr/bin/env bash
set -euo pipefail

# View incoming user suggestions & feedback saved in Heeler Weather Network's local SQLite DB
# Usage: ./infra/scripts/view-feedback.sh

curl -fsS "http://127.0.0.1:8000/api/admin/feedback" | python3 -m json.tool
