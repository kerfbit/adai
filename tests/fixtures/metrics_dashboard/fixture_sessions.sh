# The sessions behind the shared dashboard fixtures (TD-609), pushed the way incremental_trainer does. Sourced, not
# run, by record_responses.sh (which records what the dashboards then read) and by roku-metrics-app/tools/
# test_server.sh (TD-615: the same data on a server the TV can watch, so the off-TV results apply on the TV).
#
# The caller defines post KEY ROUTE JSON, which POSTs JSON to /api/sessions/KEY/ROUTE and stops on a failure.
#   push_chatbot_fixture KEY       3 epochs, validation, gate values, a tiny weight update ratio, samples, and per-sample
#                                  quality reports (loss train+validation for epochs 1-3, then generation for train only)
#   push_lejepa_first_fixture KEY  a LeJEPA pass still in its first epoch (no epoch end yet)
#   push_lejepa_later_fixture KEY  a LeJEPA pass with two epochs ended, the second carrying the advanced bundle
# Each lowest-scoring pair is {quality, input_text, target_text}, as the trainer sends it.

push_chatbot_fixture() {
    local K="$1" e i
    local losses=(3.10 2.40 1.85) vals=(3.30 2.70 2.20)
    post $K start '{"session_id": 1, "total_epochs": 4, "total_samples": 6, "label": "fixture chatbot"}'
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
}

push_lejepa_first_fixture() {
    local K="$1"
    post $K start '{"session_id": 2, "total_epochs": 5, "total_samples": 4, "label": "fixture lejepa (first epoch)"}'
    post $K epoch/start '{"epoch": 1, "total_samples": 4}'
    post $K metrics/sample '{"sample": 1, "loss": 0.91, "gradient_norm": 0.8, "learning_rate": 0.0003}'
    post $K metrics/sample '{"sample": 2, "loss": 0.84, "gradient_norm": 0.7, "learning_rate": 0.0003}'
}

push_lejepa_later_fixture() {
    local K="$1"
    post $K start '{"session_id": 3, "total_epochs": 5, "total_samples": 4, "label": "fixture lejepa"}'
    post $K epoch/start '{"epoch": 1, "total_samples": 2}'
    post $K metrics/sample '{"sample": 1, "loss": 0.70, "gradient_norm": 0.8, "learning_rate": 0.0003}'
    post $K epoch/end '{"epoch": 1, "loss": 0.70, "validation_loss": 0, "learning_rate": 0.0003, "perplexity": 0, "gradient_norm": 0.8, "epoch_time": 9.0, "gradient_variance": 0, "weight_update_ratio": 0, "predictor_loss": 0.62, "sigreg_loss": -0.0021}'
    post $K epoch/start '{"epoch": 2, "total_samples": 2}'
    post $K metrics/sample '{"sample": 1, "loss": 0.45, "gradient_norm": 0.6, "learning_rate": 0.0003}'
    post $K epoch/end '{"epoch": 2, "loss": 0.45, "validation_loss": 0, "learning_rate": 0.0003, "perplexity": 0, "gradient_norm": 0.6, "epoch_time": 9.0, "gradient_variance": 0, "weight_update_ratio": 0, "predictor_loss": 0.41, "sigreg_loss": 0.0132, "masking_ratio": 0.6, "predictor_target_cosine_sim": 0.873, "sigreg_variance_mean": 0.98, "sigreg_variance_stddev": 0.044}'
}
