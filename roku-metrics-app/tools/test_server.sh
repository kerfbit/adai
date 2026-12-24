#!/bin/bash
#
# A throwaway metrics_api_server for checking the Roku app on the TV (TD-615), so the check never touches the real
# server.
#
#   roku-metrics-app/tools/test_server.sh start     start it (a fresh one if it's already running) and push the sessions
#   roku-metrics-app/tools/test_server.sh stop      stop it: the app should show the server offline
#   roku-metrics-app/tools/test_server.sh end KEY   end a session; the server drops it after a short delay, and the
#                                                   app, getting 404, should open the picker
#   roku-metrics-app/tools/test_server.sh status    whether it's running, the address for the app's Settings, and the
#                                                   sessions
#
# `stop` then `start` is the recovery check: the same sessions come back, so the app should pick up where it was.
#
# The sessions, all shown as training:
#   walk-chatbot       the chatbot fixture session (tests/fixtures/metrics_dashboard/fixture_sessions.sh), the same
#                      data the off-TV tests use, so their results are what the TV should show
#   lejepa-walk        the LeJEPA fixture session with two epochs ended (the LeJEPA layout)
#   lejepa-walk-first  the LeJEPA fixture session still in its first epoch
#   walk-long          a chatbot session with 300 samples over 3 epochs, so the samples-mode chart has its full
#                      200 points a series (about 800 nodes) for timing the redraw, and a loss quality report whose eight
#                      lowest pairs scroll, include a long input to clip, markup, and accented characters
#   walk-big           a diverging chatbot run whose numbers pass 2^31 at the dashboard's decimals (TD-616): a loss
#                      of 250000.5, a gradient norm of 1234567.875 and two billion samples (the server keeps counts in
#                      32 bits, so a count can't pass 2^31)
#   walk-precise       a chatbot run for the walk's precision step (TD-619): the server keeps metrics as 32-bit floats
#                      and sends six decimals, and this loss (2.34565), validation loss (1.23455) and gradient norm
#                      (0.98765) arrive as text ending in 50, which a double and a 32-bit float round differently at four
#
# The server also lists its own idle "0-default" session (the legacy routes'), so the picker shows seven rows. Every
# sample goes into its history (--persist-samples 1; a trainer's default keeps every 100th), so walk-long's history
# has 300 records. metrics_api_server listens on every interface, so the TV can reach it across the LAN. Settings:
#   METRICS_API_SERVER     the binary (default: the first built under build/debug, build/portable, build/release)
#   ADAI_ROKU_WALK_PORT    its port (default 18081, away from the real server's 8081)
#   ADAI_ROKU_WALK_DIR     its state: database, logs, pid file (default /tmp/adai-roku-walk-<uid>)
#   ADAI_ROKU_WALK_TTL     seconds an ended session is kept before it's dropped (default 20)
#   ADAI_ROKU_WALK_SWEEP   seconds between the server's eviction sweeps (default 5)
#   ROKU_IP                the TV, for working out which of this machine's addresses it can reach (roku_target.sh)
# Exit codes: 0 done; 1 it failed, or (status) it isn't running; 2 a usage or setup error.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="$(cd "$APP_DIR/.." && pwd)"
source "$APP_DIR/roku_target.sh"
PORT="${ADAI_ROKU_WALK_PORT:-18081}"
STATE="${ADAI_ROKU_WALK_DIR:-/tmp/adai-roku-walk-$(id -u)}"
TTL="${ADAI_ROKU_WALK_TTL:-20}"
SWEEP="${ADAI_ROKU_WALK_SWEEP:-5}"
PIDFILE="$STATE/server.pid"
BASE="http://127.0.0.1:$PORT"

usage() {
    echo "usage: $0 start | stop | end <session-key> | status" >&2
    exit 2
}

find_server() {
    SERVER="${METRICS_API_SERVER:-}"
    if [[ -z "$SERVER" ]]; then
        for c in "$REPO"/build/{debug,portable,release}/bin/metrics_api_server; do
            [[ -x "$c" ]] && SERVER="$c" && break
        done
    fi
    if [[ ! -x "$SERVER" ]]; then
        echo "No metrics_api_server found${SERVER:+ at $SERVER}. Build one (cmake --build --preset=debug --target metrics_api_server) or set METRICS_API_SERVER." >&2
        exit 2
    fi
    SERVER="$(cd "$(dirname "$SERVER")" && pwd)/$(basename "$SERVER")"
}

running_pid() {  # the server's pid, if the pid file names a live metrics_api_server
    [[ -f "$PIDFILE" ]] || return 1
    local pid
    pid="$(cat "$PIDFILE")"
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && grep -q metrics_api_server "/proc/$pid/cmdline" 2>/dev/null \
        && echo "$pid"
}

stop_server() {
    local pid
    if ! pid="$(running_pid)"; then
        rm -f "$PIDFILE"
        return 1
    fi
    kill "$pid" 2>/dev/null
    for _ in $(seq 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
    rm -f "$PIDFILE"
    return 0
}

post() {  # post KEY ROUTE JSON — fixture_sessions.sh's contract
    curl -sf -X POST -H 'Content-Type: application/json' --data "$3" "$BASE/api/sessions/$1/$2" >/dev/null \
        || { echo "POST $1/$2 failed; the server's log is $STATE/server.log" >&2; exit 1; }
}

push_big() {  # push_big KEY — TD-616: values a 32-bit integer can't round at four decimals
    local K="$1"
    post $K start '{"session_id": 5, "total_epochs": 2, "total_samples": 2000000000, "label": "walk: big numbers"}'
    post $K epoch/start '{"epoch": 1, "total_samples": 2000000000}'
    post $K metrics/sample '{"sample": 1, "loss": 300000.25, "gradient_norm": 2147483648, "learning_rate": 0.0001}'
    post $K metrics/sample '{"sample": 2, "loss": 250000.5, "gradient_norm": 1234567.875, "learning_rate": 0.0001}'
    post $K metrics/validation '{"validation_loss": 214749.5, "validation_accuracy": 0.1, "validation_perplexity": 0.0}'
    post $K epoch/end '{"epoch": 1, "loss": 250000.5, "validation_loss": 214749.5, "learning_rate": 0.0001, "perplexity": 0, "gradient_norm": 1234567.875, "epoch_time": 30, "gradient_variance": 4294967296, "weight_update_ratio": 0.5, "compute_time_ratio": 0.9}'
    post $K epoch/start '{"epoch": 2, "total_samples": 2000000000}'
    post $K metrics/sample '{"sample": 1, "loss": 250000.5, "gradient_norm": 1234567.875, "learning_rate": 0.0001}'
}

push_precise() {  # push_precise KEY — TD-619: values whose six-decimal text a double and a 32-bit float round apart
    local K="$1"
    post $K start '{"session_id": 6, "total_epochs": 2, "total_samples": 20, "label": "walk: precision"}'
    post $K epoch/start '{"epoch": 1, "total_samples": 10}'
    post $K metrics/sample '{"sample": 1, "loss": 2.34565, "gradient_norm": 0.98765, "learning_rate": 0.0001}'
    post $K metrics/validation '{"validation_loss": 1.23455, "validation_accuracy": 0.1, "validation_perplexity": 0.0}'
}

push_long() {  # push_long KEY — 3 epochs of 100 samples, a loss falling from about 4 with a little noise
    local K="$1" e s loss val
    post $K start '{"session_id": 4, "total_epochs": 3, "total_samples": 300, "label": "walk: long chatbot"}'
    for e in 1 2 3; do
        post $K epoch/start "{\"epoch\": $e, \"total_samples\": 100}"
        for s in $(seq 1 100); do
            loss="$(awk -v n=$(( (e - 1) * 100 + s )) 'BEGIN { printf "%.4f", 4.0 * exp(-n / 150) + 0.4 + 0.15 * sin(n * 1.7) }')"
            post $K metrics/sample "{\"sample\": $s, \"loss\": $loss, \"gradient_norm\": 1.1, \"learning_rate\": 0.0002}"
        done
        val="$(awk -v l="$loss" 'BEGIN { printf "%.4f", l + 0.25 }')"
        post $K metrics/validation "{\"validation_loss\": $val, \"validation_accuracy\": 0.5, \"validation_perplexity\": 0.0}"
        post $K epoch/end "{\"epoch\": $e, \"loss\": $loss, \"validation_loss\": $val, \"learning_rate\": 0.0002, \"perplexity\": 0, \"gradient_norm\": 1.1, \"epoch_time\": 30, \"gradient_variance\": 0.001, \"weight_update_ratio\": 0.0001, \"compute_time_ratio\": 0.9}"
    done
    # The pairs panel's cases, in the validation report (the panel shows its pairs when there is one): eight pairs
    # to scroll, a long input to clip, markup and accents shown as plain text.
    local long; long="$(printf 'a very long training input %.0s' $(seq 12))"
    post $K metrics/sample-quality "{\"epoch\": 3, \"source\": \"loss\", \"split\": \"validation\", \"count\": 30, \"mean\": 0.55, \"min\": 0.05, \"p10\": 0.28, \"median\": 0.57, \"p90\": 0.8, \"max\": 0.9, \"lowest\": [{\"quality\": 0.05, \"input_text\": \"$long\", \"target_text\": \"A short reply.\"}, {\"quality\": 0.09, \"input_text\": \"<script>alert(1)</script>\", \"target_text\": \"<b>not bold</b>\"}, {\"quality\": 0.12, \"input_text\": \"caf\u00e9, na\u00efve, \u00fcber\", \"target_text\": \"accents \u2014 and a dash\"}, {\"quality\": 0.15, \"input_text\": \"pair four\", \"target_text\": \"reply four\"}, {\"quality\": 0.18, \"input_text\": \"pair five\", \"target_text\": \"reply five\"}, {\"quality\": 0.21, \"input_text\": \"pair six\", \"target_text\": \"reply six\"}, {\"quality\": 0.24, \"input_text\": \"pair seven\", \"target_text\": \"reply seven\"}, {\"quality\": 0.27, \"input_text\": \"pair eight\", \"target_text\": \"reply eight\"}]}"
    post $K metrics/sample-quality '{"epoch": 3, "source": "loss", "split": "train", "count": 300, "mean": 0.62, "min": 0.1, "p10": 0.31, "median": 0.66, "p90": 0.88, "max": 0.97, "lowest": [{"quality": 0.1, "input_text": "a training pair", "target_text": "its reply"}]}'
}

lan_address() {  # this machine's address on the route to the TV, else its first address
    local a
    a="$(ip -4 route get "$ROKU_IP" 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -n 1)"
    [[ -n "$a" ]] || a="$(hostname -I 2>/dev/null | awk '{print $1}')"
    echo "${a:-<this machine>}"
}

start_server() {
    find_server
    stop_server
    rm -rf "$STATE"
    mkdir -p "$STATE"
    : > "$STATE/config.metrics.conf"
    # setsid: the server outlives this script, until `stop`.
    (cd "$STATE" && exec setsid "$SERVER" --config "$STATE/config.metrics.conf" --port "$PORT" --no-name-service \
        --storage-backend sqlite --db-path "$STATE/metrics.db" --metrics-file "$STATE/metrics.jsonl" \
        --summary-file "$STATE/summary.json" --staleness-threshold-seconds 86400 --persist-samples 1 \
        --completed-ttl-seconds "$TTL" --sweep-interval-seconds "$SWEEP" </dev/null >"$STATE/server.log" 2>&1) &
    echo $! > "$PIDFILE"
    local up=""
    for _ in $(seq 100); do
        curl -sf "$BASE/api/sessions" >/dev/null 2>&1 && up=yes && break
        kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
        sleep 0.1
    done
    if [[ -z "$up" ]]; then
        echo "metrics_api_server didn't start on port $PORT; its log:" >&2
        cat "$STATE/server.log" >&2
        stop_server
        exit 1
    fi
    source "$REPO/tests/fixtures/metrics_dashboard/fixture_sessions.sh"
    push_chatbot_fixture walk-chatbot
    push_lejepa_later_fixture lejepa-walk
    push_lejepa_first_fixture lejepa-walk-first
    push_long walk-long
    push_big walk-big
    push_precise walk-precise
}

print_status() {
    echo "Test metrics_api_server running on port $PORT (pid $(cat "$PIDFILE"), state in $STATE)."
    echo "The TV reaches it at http://$(lan_address):$PORT"
    echo "In the app's Settings (*): Server: $(lan_address)  Port: $PORT"
    echo "Sessions:"
    curl -sf "$BASE/api/sessions" | python3 -c '
import json, sys
for s in json.load(sys.stdin).get("sessions", []):
    state = "training" if s.get("is_training") else "idle"
    print("  %s  (%s, epoch %s of %s)" % (s.get("key"), state, s.get("current_epoch"), s.get("total_epochs")))'
}

case "${1:-}" in
    start)
        [[ $# -eq 1 ]] || usage
        start_server
        print_status
        ;;
    stop)
        [[ $# -eq 1 ]] || usage
        if stop_server; then echo "Stopped the test metrics_api_server."; else echo "The test metrics_api_server is not running."; fi
        ;;
    end)
        [[ $# -eq 2 && -n "$2" ]] || usage
        running_pid >/dev/null || { echo "The test metrics_api_server is not running." >&2; exit 1; }
        post "$2" end '{}'
        echo "Ended $2; the server drops it within about $((TTL + SWEEP)) s, then the app gets 404."
        ;;
    status)
        [[ $# -eq 1 ]] || usage
        if running_pid >/dev/null && curl -sf "$BASE/api/sessions" >/dev/null 2>&1; then
            print_status
        else
            echo "The test metrics_api_server is not running."
            exit 1
        fi
        ;;
    *) usage ;;
esac
