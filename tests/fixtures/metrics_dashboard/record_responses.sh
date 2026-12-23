#!/bin/bash
#
# Record the metrics_api_server responses the shared dashboard fixtures use (TD-609).
#
#   tests/fixtures/metrics_dashboard/record_responses.sh [path/to/metrics_api_server]
#
# Starts a throwaway metrics_api_server (temp directory, a free loopback port, no name service, its own empty
# config), pushes three sessions the way incremental_trainer does (fixture_sessions.sh, which TD-615's
# roku-metrics-app/tools/test_server.sh pushes too), and saves what the dashboards read into
# responses/<session>/<route>.json, pretty-printed with sorted keys:
#   chatbot      "chat-fixture": 3 epochs, validation, gate values, a tiny weight update ratio, samples, and
#                per-sample quality reports (loss train+validation for epochs 1-3, then generation for train only)
#   lejepa-first "lejepa-fixture-a": a LeJEPA pass still in its first epoch (no epoch end yet)
#   lejepa-later "lejepa-fixture-b": a LeJEPA pass with two epochs ended, the second carrying the advanced bundle
# plus the session list. Each lowest-scoring pair is {quality, input_text, target_text}, as the trainer sends it
# (TD-614 found the first recording used other names). Re-recording rewrites the files; volatile fields (timestamps, rates) will differ, and the
# fixtures only use the fields the helpers read. Hand-made inputs (a null statistic) live in responses/handmade/.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
SERVER="${1:-}"
if [[ -z "$SERVER" ]]; then
    for c in "$REPO/build/debug/bin/metrics_api_server" "$REPO/build/portable/bin/metrics_api_server" "$REPO/build/release/bin/metrics_api_server"; do
        [[ -x "$c" ]] && SERVER="$c" && break
    done
fi
[[ -x "$SERVER" ]] || { echo "No metrics_api_server found; build one or pass its path." >&2; exit 2; }

WORK="$(mktemp -d)"
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
BASE="http://127.0.0.1:$PORT"
: > "$WORK/config.metrics.conf"
(cd "$WORK" && exec "$SERVER" --config "$WORK/config.metrics.conf" --port "$PORT" --no-name-service \
    --storage-backend sqlite --db-path "$WORK/metrics.db" --metrics-file "$WORK/metrics.jsonl" \
    --summary-file "$WORK/summary.json" --staleness-threshold-seconds 3600 >"$WORK/server.log" 2>&1) &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; rm -rf "$WORK"' EXIT
for _ in $(seq 50); do curl -sf "$BASE/api/sessions" >/dev/null 2>&1 && break; sleep 0.1; done

post() {  # post KEY ROUTE JSON
    curl -sf -X POST -H 'Content-Type: application/json' --data "$3" "$BASE/api/sessions/$1/$2" >/dev/null \
        || { echo "POST $1/$2 failed" >&2; cat "$WORK/server.log" >&2; exit 1; }
}
save() {  # save DIR NAME URL-PATH
    mkdir -p "$HERE/responses/$1"
    curl -sf "$BASE$3" | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin), indent=1, sort_keys=True))' \
        > "$HERE/responses/$1/$2.json"
}

source "$HERE/fixture_sessions.sh"

push_chatbot_fixture chat-fixture
for r in metrics/current epochs "metrics/history?max_records=200" metrics/sample-quality; do
    save chatbot "$(echo "$r" | sed 's/?.*//; s#/#_#g')" "/api/sessions/chat-fixture/$r"
done

push_lejepa_first_fixture lejepa-fixture-a
for r in metrics/current epochs metrics/lejepa; do save lejepa-first "${r//\//_}" "/api/sessions/lejepa-fixture-a/$r"; done

push_lejepa_later_fixture lejepa-fixture-b
for r in metrics/current epochs metrics/lejepa "metrics/history?max_records=200"; do
    save lejepa-later "$(echo "$r" | sed 's/?.*//; s#/#_#g')" "/api/sessions/lejepa-fixture-b/$r"
done

save sessions list "/api/sessions"
echo "Recorded into $HERE/responses with $SERVER"
