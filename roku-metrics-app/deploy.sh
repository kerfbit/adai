#!/bin/bash
#
# Package roku-metrics-app/ and install it on the Roku in developer mode, then launch it (TD-608).
#
#   ./deploy.sh              install and launch
#   ./deploy.sh --no-launch  install only
#
# The Roku is roku_target.sh's (ROKU_IP from the environment overrides it). The developer password is the one set
# when developer mode was turned on, read from ROKU_DEV_PASSWORD or from .roku_dev_password beside this script
# (mode 600; git ignores it). It goes to curl on standard input, never in its arguments, and is never printed.
# The zip is built in ADAI_ROKU_STAGE_DIR (default /tmp/adai-roku-stage). Exit codes: 0 installed (a refused
# launch only warns), 1 the install failed, 2 a usage or setup error.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/roku_target.sh"
STAGE_DIR="${ADAI_ROKU_STAGE_DIR:-/tmp/adai-roku-stage}"
PASSWORD_FILE="$SCRIPT_DIR/.roku_dev_password"
APP_CONTENTS=(manifest source components images)

LAUNCH=true
for arg in "$@"; do
    case "$arg" in
        --no-launch) LAUNCH=false ;;
        -h|--help) sed -n '3,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
    esac
done

# --- The developer password -------------------------------------------------------------------------------
if [[ -n "${ROKU_DEV_PASSWORD:-}" ]]; then
    password="$ROKU_DEV_PASSWORD"
elif [[ -f "$PASSWORD_FILE" ]]; then
    if [[ -n "$(find "$PASSWORD_FILE" -perm /077 2>/dev/null)" ]]; then
        echo "Refusing to use $PASSWORD_FILE: other users can read it. Run: chmod 600 \"$PASSWORD_FILE\"" >&2
        exit 2
    fi
    password="$(head -n 1 "$PASSWORD_FILE" | tr -d '\r\n')"
else
    password=""
fi
if [[ -z "$password" ]]; then
    cat >&2 <<EOF
No Roku developer password. Set ROKU_DEV_PASSWORD for this run, or put it in
  $PASSWORD_FILE
(one line, then chmod 600; git ignores the file). It is the password chosen when developer mode was turned on.
EOF
    exit 2
fi

# --- Package ----------------------------------------------------------------------------------------------
mkdir -p "$STAGE_DIR"
ZIP="$STAGE_DIR/adai-roku.zip"
rm -f "$ZIP"
(cd "$SCRIPT_DIR" && zip -q -r -X "$ZIP" "${APP_CONTENTS[@]}" -x '*/.DS_Store')
echo "Packaged $(unzip -Z1 "$ZIP" | grep -vc '/$') files into $ZIP"

# --- Install ----------------------------------------------------------------------------------------------
# curl's config syntax: inside double quotes, a backslash and a double quote must be escaped.
escaped="${password//\\/\\\\}"
escaped="${escaped//\"/\\\"}"

echo "Installing on $ROKU_IP ..."
set +e
reply="$(printf 'user = "rokudev:%s"\n' "$escaped" | curl -sS -m 120 --digest --config - \
    -F "mysubmit=Install" -F "archive=@$ZIP" -w '\n%{http_code}' "http://$ROKU_IP/plugin_install")"
curl_status=$?
set -e
unset password escaped

code="${reply##*$'\n'}"
body="${reply%$'\n'*}"
if [[ $curl_status -ne 0 ]]; then
    echo "Couldn't reach the Roku's installer at http://$ROKU_IP/ (curl exit $curl_status). Is the TV on, in developer mode, at that address?" >&2
    exit 1
fi
if [[ "$code" == "401" ]]; then
    echo "The Roku refused the developer password (HTTP 401)." >&2
    exit 1
fi
# The installer answers 200 with an HTML page; its message is the part that matters.
message="$(printf '%s' "$body" | grep -oE '(Install Success|Identical to previous version[^<"]*|Install Failure[^<"]*|[A-Za-z ]*[Ff]ailed[^<"]*)' | head -n 1 || true)"
if [[ "$code" != "200" ]] || ! grep -qE '^(Install Success|Identical to previous version)' <<<"$message"; then
    echo "Install failed (HTTP $code): ${message:-the installer gave no message}" >&2
    exit 1
fi
echo "$message"

# --- Launch -----------------------------------------------------------------------------------------------
if [[ "$LAUNCH" == true ]]; then
    launch_code="$(curl -sS -m 10 -X POST -o /dev/null -w '%{http_code}' "http://$ROKU_IP:8060/launch/dev" || true)"
    if [[ "$launch_code" == "200" || "$launch_code" == "204" ]]; then
        echo "Launched."
    else
        cat >&2 <<EOF
Installed, but the Roku refused to launch it over ECP (HTTP ${launch_code:-none}). Its "Control by mobile apps"
setting (Settings > System > Advanced system settings) is probably limited or off: allow network access there,
or open the app from the Home screen, where a sideloaded app shows as "dev".
EOF
    fi
fi
