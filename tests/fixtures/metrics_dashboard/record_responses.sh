#!/bin/bash
#
# Record the metrics_api_server responses the shared dashboard fixtures use (TD-609).
#
#   tests/fixtures/metrics_dashboard/record_responses.sh [path/to/metrics_api_server]
#
# Starts a throwaway metrics_api_server (temp directory, a free loopback port, no name service, its own empty
# config), pushes three sessions the way incremental_trainer does, and saves what the dashboards read into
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

# --- chatbot -------------------------------------------------------------------------------------------------
K=chat-fixture
post $K start '{"session_id": 1, "total_epochs": 4, "total_samples": 6, "label": "fixture chatbot"}'
losses=(3.10 2.40 1.85); vals=(3.30 2.70 2.20)
for e in 1 2 3; do
    i=$((e - 1))
    post $K epoch/start "{\"epoch\": $e, \"total_samples\": 2}"
    post $K metrics/sample "{\"sample\": 1, \"loss\": ${losses[$i]}, \"gradient_norm\": 1.5, \"learning_rate\": 0.0001}"
    post $K metrics/sample "{\"sample\": 2, \"loss\": ${losses[$i]}, \"gradient_norm\": 1.2, \"learning_rate\": 0.0001}"
    post $K metrics/validation "{\"validation_loss\": ${vals[$i]}, \"validation_accuracy\": 0.$((40 + e)), \"validation_perplexity\": 0.0}"
    post $K metrics/gate-values '{"world_model_gates": [0.25, null, 0.031], "memory_gates": [null, null, -0.5]}'
    post $K metrics/sample-quality "{\"epoch\": $e, \"source\": \"loss\", \"split\": \"train\", \"count\": 4, \"mean\": 0.$((50 + e * 5)), \"min\": 0.1, \"p10\": 0.$((20 + e)), \"median\": 0.$((55 + e * 5)), \"p90\": 0.9, \"max\": 0.95, \"lowest\": [{\"quality\": 0.1, \"input_text\": \"what is the capital of france\", \"target_text\": \"Paris.\"}, {\"quality\": 0.34, \"input_text\": \"$(printf 'long %.0s' $(seq 60))\", \"target_text\": \"A reply.\"}]}"
    post $K metrics/sample-quality "{\"epoch\": $e, \"source\": \"loss\", \"split\": \"validation\", \"count\": 2, \"mean\": 0.$((40 + e * 5)), \"min\": 0.2, \"p10\": 0.$((15 + e)), \"median\": 0.$((45 + e * 5)), \"p90\": 0.8, \"max\": 0.85, \"lowest\": [{\"quality\": 0.2, \"input_text\": \"<script>alert(1)</script>\", \"target_text\": \"Plain text.\"}]}"
    post $K epoch/end "{\"epoch\": $e, \"loss\": ${losses[$i]}, \"validation_loss\": ${vals[$i]}, \"learning_rate\": 0.0001, \"perplexity\": 0, \"gradient_norm\": 1.2, \"epoch_time\": 12.5, \"gradient_variance\": 0.00123, \"weight_update_ratio\": 0.0000456, \"compute_time_ratio\": 0.8}"
done
post $K metrics/sample-quality '{"epoch": 3, "source": "generation", "split": "train", "count": 4, "mean": 0.12, "min": 0.0, "p10": 0.0, "median": 0.1, "p90": 0.3, "max": 0.4, "lowest": [{"quality": 0.0, "input_text": "hello", "target_text": "Hi there."}]}'
for r in metrics/current epochs "metrics/history?max_records=200" metrics/sample-quality; do
    save chatbot "$(echo "$r" | sed 's/?.*//; s#/#_#g')" "/api/sessions/$K/$r"
done

# --- LeJEPA, still in its first epoch -----------------------------------------------------------------------
K=lejepa-fixture-a
post $K start '{"session_id": 2, "total_epochs": 5, "total_samples": 4, "label": "fixture lejepa (first epoch)"}'
post $K epoch/start '{"epoch": 1, "total_samples": 4}'
post $K metrics/sample '{"sample": 1, "loss": 0.91, "gradient_norm": 0.8, "learning_rate": 0.0003}'
post $K metrics/sample '{"sample": 2, "loss": 0.84, "gradient_norm": 0.7, "learning_rate": 0.0003}'
for r in metrics/current epochs metrics/lejepa; do save lejepa-first "${r//\//_}" "/api/sessions/$K/$r"; done

# --- LeJEPA, two epochs ended -------------------------------------------------------------------------------
K=lejepa-fixture-b
post $K start '{"session_id": 3, "total_epochs": 5, "total_samples": 4, "label": "fixture lejepa"}'
post $K epoch/start '{"epoch": 1, "total_samples": 2}'
post $K metrics/sample '{"sample": 1, "loss": 0.70, "gradient_norm": 0.8, "learning_rate": 0.0003}'
post $K epoch/end '{"epoch": 1, "loss": 0.70, "validation_loss": 0, "learning_rate": 0.0003, "perplexity": 0, "gradient_norm": 0.8, "epoch_time": 9.0, "gradient_variance": 0, "weight_update_ratio": 0, "predictor_loss": 0.62, "sigreg_loss": -0.0021}'
post $K epoch/start '{"epoch": 2, "total_samples": 2}'
post $K metrics/sample '{"sample": 1, "loss": 0.45, "gradient_norm": 0.6, "learning_rate": 0.0003}'
post $K epoch/end '{"epoch": 2, "loss": 0.45, "validation_loss": 0, "learning_rate": 0.0003, "perplexity": 0, "gradient_norm": 0.6, "epoch_time": 9.0, "gradient_variance": 0, "weight_update_ratio": 0, "predictor_loss": 0.41, "sigreg_loss": 0.0132, "masking_ratio": 0.6, "predictor_target_cosine_sim": 0.873, "sigreg_variance_mean": 0.98, "sigreg_variance_stddev": 0.044}'
for r in metrics/current epochs metrics/lejepa "metrics/history?max_records=200"; do
    save lejepa-later "$(echo "$r" | sed 's/?.*//; s#/#_#g')" "/api/sessions/$K/$r"
done

save sessions list "/api/sessions"
echo "Recorded into $HERE/responses with $SERVER"
