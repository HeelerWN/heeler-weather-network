#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Interactive Meta Facebook Page Token Setup
# Converts a temporary Graph API Explorer User Token into a NEVER-EXPIRING
# Facebook Page Access Token and saves it strictly locally at:
#   ~/.config/heeler-weather/facebook.env (chmod 600, outside git repo)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="$REPO_ROOT/backend/.venv/bin/python"
POSTER_SCRIPT="$SCRIPT_DIR/fb-autoposter.py"
ENV_DIR="$HOME/.config/heeler-weather"
ENV_FILE="$ENV_DIR/facebook.env"
GRAPH_VER="v22.0"

echo "================================================================="
echo " Heeler Weather Network — Facebook AI Auto-Poster Setup ($0/mo)"
echo "================================================================="
echo ""
echo "Before continuing, make sure you have:"
echo "  1. A Meta Developer App (Business type) at https://developers.facebook.com/apps"
echo "  2. App ID & App Secret (App Settings -> Basic)"
echo "  3. A temporary User Access Token from https://developers.facebook.com/tools/explorer/"
echo "     with permissions: pages_show_list, pages_read_engagement, pages_manage_posts"
echo ""

read -r -p "Meta App ID: " APP_ID
read -r -s -p "Meta App Secret (hidden): " APP_SECRET
echo ""
read -r -s -p "Temporary User Access Token (hidden): " SHORT_TOKEN
echo ""
echo ""

if [[ -z "$APP_ID" || -z "$APP_SECRET" || -z "$SHORT_TOKEN" ]]; then
  echo "ERROR: App ID, App Secret, and User Token are all required." >&2
  exit 1
fi

echo "[1/3] Exchanging short-lived token for never-expiring Page Access Token..."
RESULT="$("$PYTHON_BIN" - "$APP_ID" "$APP_SECRET" "$SHORT_TOKEN" "$GRAPH_VER" <<'PY'
import json, sys, urllib.error, urllib.parse, urllib.request

app_id, app_secret, short_tok, ver = sys.argv[1:5]

def get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print("META_ERROR:" + e.read().decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(2)

# Step A: Exchange for 60-day User Token
q1 = urllib.parse.urlencode({
    "grant_type": "fb_exchange_token",
    "client_id": app_id,
    "client_secret": app_secret,
    "fb_exchange_token": short_tok,
})
long_user = get_json(f"https://graph.facebook.com/{ver}/oauth/access_token?{q1}")
long_user_tok = long_user.get("access_token")
if not long_user_tok:
    print("Failed to get long-lived user token:", long_user, file=sys.stderr)
    sys.exit(2)

# Step B: Fetch Pages & Never-Expiring Page Access Tokens
q2 = urllib.parse.urlencode({"fields": "id,name,access_token", "access_token": long_user_tok})
pages = get_json(f"https://graph.facebook.com/{ver}/me/accounts?{q2}").get("data", [])

# Fallback: if Page is owned by a Meta Business Portfolio, check /me/businesses
if not pages:
    try:
        qb = urllib.parse.urlencode({
            "fields": "id,name,owned_pages{id,name,access_token},client_pages{id,name,access_token}",
            "access_token": long_user_tok,
        })
        biz_data = get_json(f"https://graph.facebook.com/{ver}/me/businesses?{qb}").get("data", [])
        seen = set()
        for b in biz_data:
            for grp in ("owned_pages", "client_pages"):
                for p in (b.get(grp) or {}).get("data", []):
                    if p.get("id") and p.get("access_token") and p["id"] not in seen:
                        seen.add(p["id"])
                        pages.append(p)
    except SystemExit:
        pass
    except Exception:
        pass

if not pages:
    try:
        qp = urllib.parse.urlencode({"access_token": long_user_tok})
        perms = get_json(f"https://graph.facebook.com/{ver}/me/permissions?{qp}").get("data", [])
        granted = [p["permission"] for p in perms if p.get("status") == "granted"]
        print(f"Granted permissions on this token: {', '.join(granted) or 'none'}", file=sys.stderr)
    except Exception:
        pass
    print(
        "No Facebook Pages returned.\n"
        "Fix in Graph API Explorer:\n"
        "  1. Add 'business_management' to Permissions too (if your Page is in a Business Portfolio).\n"
        "  2. Click 'User or Page' dropdown -> 'Get Page Access Token' (this opens the Page checkbox popup).\n"
        "  3. In the popup, click 'Edit previous settings' and CHECK your Heeler Weather Network Page (or 'Opt in to all current and future Pages').\n"
        "  4. After approving, switch 'User or Page' back to 'User Token', copy that token, and re-run this script!",
        file=sys.stderr,
    )
    sys.exit(3)

print(json.dumps(pages))
PY
)"

PAGE_COUNT="$("$PYTHON_BIN" -c 'import json,sys; print(len(json.loads(sys.argv[1])))' "$RESULT")"
echo "Found $PAGE_COUNT Facebook Page(s):"
"$PYTHON_BIN" - "$RESULT" <<'PY'
import json, sys
for i, p in enumerate(json.loads(sys.argv[1]), 1):
    print(f"  [{i}] {p['name']} (ID: {p['id']})")
PY

IDX=1
if [[ "$PAGE_COUNT" -gt 1 ]]; then
  read -r -p "Choose Page number [1-$PAGE_COUNT]: " IDX
fi

PAGE_ID="$("$PYTHON_BIN" -c 'import json,sys; print(json.loads(sys.argv[1])[int(sys.argv[2])-1]["id"])' "$RESULT" "$IDX")"
PAGE_NAME="$("$PYTHON_BIN" -c 'import json,sys; print(json.loads(sys.argv[1])[int(sys.argv[2])-1]["name"])' "$RESULT" "$IDX")"
PAGE_TOKEN="$("$PYTHON_BIN" -c 'import json,sys; print(json.loads(sys.argv[1])[int(sys.argv[2])-1]["access_token"])' "$RESULT" "$IDX")"

mkdir -p "$ENV_DIR"
chmod 700 "$ENV_DIR"
cat > "$ENV_FILE" <<EOF
# Heeler Weather Network — Strictly Local Meta Facebook Page Credentials
# NEVER commit this file to git.
FB_ENABLED=1
FB_DRY_RUN=0
FB_GRAPH_VERSION=$GRAPH_VER
FB_MORNING_HOUR=6
FB_MORNING_MIN=30
FB_PAGE_ID=$PAGE_ID
FB_PAGE_ACCESS_TOKEN=$PAGE_TOKEN
EOF
chmod 600 "$ENV_FILE"

echo ""
echo "[2/3] Verifying live connection to Facebook Page '$PAGE_NAME'..."
"$PYTHON_BIN" "$POSTER_SCRIPT" --verify-token

echo ""
echo "[3/3] Enabling 5-minute background systemd user timer..."
systemctl --user daemon-reload
systemctl --user enable --now heeler-fb-poster.timer
systemctl --user status --no-pager heeler-fb-poster.timer | head -n 8

echo ""
echo "ALL SET! Your AI auto-poster is live for '$PAGE_NAME'."
echo "  • Test a live morning post right now:"
echo "      \"$PYTHON_BIN\" \"$POSTER_SCRIPT\" --post-now morning"
echo "  • Pause auto-posting anytime: set FB_ENABLED=0 in $ENV_FILE"
