#!/bin/bash
#
# Tests for roku-metrics-app/tools/test_server.sh (TD-615): the throwaway metrics_api_server the on-TV walk-through
# watches.
#
# Runs a real metrics_api_server (the first one built under build/, or METRICS_API_SERVER) on a free loopback port,
# with its state in a temp dir, so nothing touches the real server or the default /tmp state dir. Exits 77 (ctest
# reports a skip) when no metrics_api_server is built.

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TOOL="${REPO_ROOT}/roku-metrics-app/tools/test_server.sh"
RESPONSES="${REPO_ROOT}/tests/fixtures/metrics_dashboard/responses"
source "${SCRIPT_DIR}/harness.sh"

SERVER="${METRICS_API_SERVER:-}"
if [[ -z "$SERVER" ]]; then
    for c in "$REPO_ROOT"/build/{debug,portable,release}/bin/metrics_api_server; do
        [[ -x "$c" ]] && SERVER="$c" && break
    done
fi
if [[ ! -x "$SERVER" ]]; then
    echo "SKIP: no metrics_api_server built (set METRICS_API_SERVER)"
    exit 77
fi

STATE="$(mktemp_dir)"
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
BASE="http://127.0.0.1:$PORT"
tool() {  # tool ARGS... — with this test's server, state dir, port and a short eviction delay
    run env METRICS_API_SERVER="$SERVER" ADAI_ROKU_WALK_DIR="$STATE" ADAI_ROKU_WALK_PORT="$PORT" \
        ADAI_ROKU_WALK_TTL=2 ADAI_ROKU_WALK_SWEEP=1 bash "$TOOL" "$@"
}
cleanup() { env ADAI_ROKU_WALK_DIR="$STATE" bash "$TOOL" stop >/dev/null 2>&1; harness_cleanup; }
trap cleanup EXIT
status_of() { curl -s -o /dev/null -w '%{http_code}' "$BASE$1"; }
json_field() {  # json_field URL-PATH PYTHON-EXPR (d is the parsed body)
    curl -sf "$BASE$1" | python3 -c "import json,sys; d=json.load(sys.stdin); print($2)"
}
recorded() {  # recorded FILE PYTHON-EXPR
    python3 -c "import json; d=json.load(open('$RESPONSES/$1.json')); print($2)"
}

t "no command is a usage error"
tool
assert_exit 2
assert_contains "usage"

t "an unknown command is a usage error"
tool bogus
assert_exit 2

t "a missing server binary is a setup error"
run env METRICS_API_SERVER=/nonexistent/metrics_api_server ADAI_ROKU_WALK_DIR="$STATE" ADAI_ROKU_WALK_PORT="$PORT" \
    bash "$TOOL" start
assert_exit 2
assert_contains "metrics_api_server"

t "status before start says it isn't running"
tool status
assert_exit 1
assert_contains "not running"

t "start runs the server and pushes the six walk sessions"
tool start
assert_exit 0
assert_contains ":$PORT"
# The server's own idle 0-default session is listed too.
keys="$(json_field /api/sessions "' '.join(sorted(s['key'] for s in d['sessions']))")"
assert_eq "0-default lejepa-walk lejepa-walk-first walk-big walk-chatbot walk-long walk-precise" "$keys" "the session keys"
assert_eq "True True True True True True" "$(json_field /api/sessions "' '.join(str(s['is_training']) for s in sorted(d['sessions'], key=lambda s: s['key']) if s['key'] != '0-default')")" \
    "every walk session shows as training"

t "the walk sessions repeat the recorded fixture sessions, so the off-TV results apply"
for f in current_loss current_learning_rate current_validation_loss current_gradient_norm weight_update_ratio current_epoch; do
    assert_eq "$(recorded chatbot/metrics_current "d['$f']")" "$(json_field /api/sessions/walk-chatbot/metrics/current "d['$f']")" \
        "walk-chatbot $f"
done
for f in current_loss current_epoch; do
    assert_eq "$(recorded lejepa-later/metrics_current "d['$f']")" "$(json_field /api/sessions/lejepa-walk/metrics/current "d['$f']")" \
        "lejepa-walk $f"
    assert_eq "$(recorded lejepa-first/metrics_current "d['$f']")" "$(json_field /api/sessions/lejepa-walk-first/metrics/current "d['$f']")" \
        "lejepa-walk-first $f"
done
assert_eq "$(recorded chatbot/metrics_sample-quality "len(d['reports'])")" \
    "$(json_field /api/sessions/walk-chatbot/metrics/sample-quality "len(d['reports'])")" "walk-chatbot's quality reports"

t "walk-long has enough samples for a full samples-mode chart"
n="$(json_field "/api/sessions/walk-long/metrics/history?max_records=200" "len(d['records'])")"
assert_eq 200 "$n" "history records at the app's max_records"
assert_eq 3 "$(json_field /api/sessions/walk-long/epochs "len(d['epoch_losses'])")" "walk-long's epochs"
assert_eq 8 "$(json_field /api/sessions/walk-long/metrics/sample-quality "len([r for r in d['reports'] if r['split'] == 'validation'][0]['lowest'])")" \
    "walk-long's validation report has eight pairs for the panel"
assert_eq "café, naïve, über" "$(json_field /api/sessions/walk-long/metrics/sample-quality "[r for r in d['reports'] if r['split'] == 'validation'][0]['lowest'][2]['input_text']")" \
    "accented text arrives intact"

t "walk-big holds values past 2^31 at the dashboard's decimals (TD-616)"
assert_eq 250000.5 "$(json_field /api/sessions/walk-big/metrics/current "d['current_loss']")" "walk-big's loss"
assert_eq 1234567.875 "$(json_field /api/sessions/walk-big/metrics/current "d['current_gradient_norm']")" "walk-big's gradient norm"

t "walk-precise's values reach the app as six decimals ending in 50 (TD-619)"
# metrics_api_server keeps metrics as 32-bit floats and sends them with six decimals; the precision step's values
# are ones whose text a double and a 32-bit float round differently at four.
raw="$(curl -sf "$BASE/api/sessions/walk-precise/metrics/current")"
for want in current_loss:2.345650 current_validation_loss:1.234550 current_gradient_norm:0.987650; do
    if grep -Eq "\"${want%%:*}\": *${want#*:}[,}]" <<<"$raw"; then pass; else fail "the response has ${want%%:*} ${want#*:}"; fi
done

t "status reports it running, with the address for the app's Settings"
tool status
assert_exit 0
assert_contains "running"
assert_contains "Port: $PORT"
assert_contains "walk-long"

t "end makes a session disappear (404) after the eviction delay"
tool end walk-long
assert_exit 0
gone=""
for _ in $(seq 40); do
    [[ "$(status_of /api/sessions/walk-long/metrics/current)" == 404 ]] && gone=yes && break
    sleep 0.25
done
assert_eq yes "$gone" "walk-long answers 404"
assert_eq 200 "$(status_of /api/sessions/walk-chatbot/metrics/current)" "the other sessions stay"

t "end needs a session key"
tool end
assert_exit 2

t "stop takes the server away"
tool stop
assert_exit 0
assert_eq 000 "$(status_of /api/sessions)" "nothing answers"

t "stop when already stopped is fine"
tool stop
assert_exit 0
assert_contains "not running"

t "start again brings the same sessions back (the app's recovery)"
tool start
assert_exit 0
assert_eq 200 "$(status_of /api/sessions/walk-long/metrics/current)" "walk-long is back"
assert_eq 7 "$(json_field /api/sessions "len(d['sessions'])")" "the six walk sessions and 0-default, no leftovers"

t "start while running restarts it rather than starting a second server"
tool start
assert_exit 0
assert_eq 1 "$(pgrep -fc -- "--port $PORT")" "one server on the port"

tool stop
harness_report
exit $?
