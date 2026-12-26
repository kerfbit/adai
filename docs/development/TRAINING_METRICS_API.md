# Training Metrics REST API

The `metrics_api_server` is a standalone HTTP daemon that receives real-time training metrics pushed by `incremental_trainer` and exposes them for dashboards, monitoring, and external integrations.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Architecture](#architecture)
3. [Full Endpoint Reference](#full-endpoint-reference)
4. [Consumer Endpoints](#consumer-endpoints)
5. [Push Endpoints](#push-endpoints)
6. [Command-Line Options](#command-line-options)
7. [Integration Examples](#integration-examples)
8. [Prometheus Integration](#prometheus-integration)
9. [Security Notes](#security-notes)
10. [See Also](#see-also)

---

## Quick Start

### 1. Build

```bash
cd /home/rodney/Repos/adai
mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j$(nproc)
```

### 2. Start the Server

```bash
# Default settings (port 8081, persists to training_sessions/)
./build/bin/metrics_api_server

# Custom port and persistence frequency
./build/bin/metrics_api_server --port 9090 --persist-samples 50 --persist-seconds 15

# Disable persistence (in-memory only)
./build/bin/metrics_api_server --no-persistence
```

### 3. Enable Metric Pushing from the Trainer

In `config.conf`:

```ini
ENABLE_METRICS_SERVICE=true
METRICS_SERVER_URL=http://localhost:8081
```

Start the server **before** training. `incremental_trainer` connects at startup and pushes metrics throughout the run.

### 4. Query Metrics

```bash
# Health check
curl http://localhost:8081/health

# Current snapshot (0-default session)
curl http://localhost:8081/api/sessions/0-default/metrics/current | jq

# Session list
curl http://localhost:8081/api/sessions | jq
```

---

## Architecture

The server uses a session-keyed design. Each training run opens a named **session** before it starts and closes it when finished. Monitoring clients poll the session for live data.

**Session key format:** 1–64 characters; must start with an alphanumeric character; may contain alphanumerics, `_`, and `-`. Example keys: `0-default`, `42-finetune-gpu0`, `run_2026-06-15`.

**Default session (`0-default`):** Created automatically at startup. `incremental_trainer` pushes to this session by default when `METRICS_SERVER_URL` is set.

**Legacy paths:** All pre-multi-session endpoints (`/api/metrics/current`, `/api/session/status`, etc.) are backwards-compatible aliases for the `0-default` session. They work identically but include a `Deprecation: true` response header and a `Link:` header pointing to the canonical session-scoped URL. New integrations should use the session-scoped paths.

---

## Full Endpoint Reference

### Consumer endpoints (monitoring dashboards)

| Method | Endpoint | Description |
|--------|----------|-------------|
| **GET** | `/api/sessions` | List all sessions with status |
| **GET** | `/api/sessions/{key}/metrics/current` | Real-time snapshot |
| **GET** | `/api/sessions/{key}/metrics/summary` | Aggregated session summary |
| **GET** | `/api/sessions/{key}/metrics/history` | Historical records (`max_records`, `session_id`) |
| **GET** | `/api/sessions/{key}/metrics/abnormal` | Anomalous samples flagged by outlier detection |
| **GET** | `/api/sessions/{key}/metrics/sample-quality` | TD-273: per-sample quality distributions and lowest-scoring pairs, per epoch and split |
| **GET** | `/api/sessions/{key}/metrics/generation-quality` | BLEU/ROUGE scores per epoch |
| **GET** | `/api/sessions/{key}/metrics/padding-efficiency` | Padding efficiency per epoch |
| **GET** | `/api/sessions/{key}/metrics/lejepa` | TD-178: LeJEPA predictor/SIGReg loss per epoch |
| **GET** | `/api/sessions/{key}/metrics/prometheus` | Prometheus text format |
| **GET** | `/api/sessions/{key}/metrics/csv` | CSV format |
| **GET** | `/api/sessions/{key}/status` | Session status and ETA |
| **GET** | `/api/sessions/{key}/epochs` | Per-epoch history |
| **GET** | `/api/metrics/aggregate` | Compact JSON of all live sessions |
| **GET** | `/api/metrics/prometheus/aggregate` | Prometheus text for all live sessions with `session=` labels |
| **GET** | `/api/sessions/{key}/metrics/db-history` | DB-backed time-range history (`from`, `to`, `limit`) |
| **GET** | `/api/sessions/{key}/metrics/db-gradient-variance` | Per-optimizer-step gradient variance from the DB (`limit` = newest N) |
| **GET** | `/api/sessions/{key}/metrics/db-generation-quality` | Per-epoch BLEU/ROUGE scores from the DB |
| **GET** | `/api/sessions/{key}/metrics/db-sample-quality` | TD-273: per-sample quality reports from the DB (`limit` = newest N) |
| **GET** | `/api/sessions/{key}/metrics/export` | History export, newest 200,000 records (`format=csv\|json`) |
| **GET** | `/api/metrics/compare` | Cross-session metric comparison (`keys`, `metric`) |
| **GET** | `/health` | Server health and active session count |

### Push endpoints (trainer → server)

| Method | Endpoint | Description |
|--------|----------|-------------|
| **POST** | `/api/sessions/{key}/start` | Create / start a training session |
| **POST** | `/api/sessions/{key}/end` | End and finalize a session |
| **POST** | `/api/sessions/{key}/epoch/start` | Signal epoch start |
| **POST** | `/api/sessions/{key}/epoch/end` | Report epoch results (optionally carries `predictor_loss`/`sigreg_loss`, TD-178) |
| **POST** | `/api/sessions/{key}/metrics/sample` | Push per-sample loss/gradient metrics |
| **POST** | `/api/sessions/{key}/metrics/validation` | Push validation metrics |
| **POST** | `/api/sessions/{key}/metrics/best` | Record best epoch checkpoint |
| **POST** | `/api/sessions/{key}/metrics/advanced` | Push advanced diagnostic metrics |
| **POST** | `/api/sessions/{key}/metrics/layer-gradients` | Push per-layer gradient norms (once per epoch) |
| **POST** | `/api/sessions/{key}/metrics/gate-values` | TD-341: push per-layer `tanh(gate)` of the gated world-model and memory paths (once per epoch) |
| **POST** | `/api/sessions/{key}/metrics/generation-quality` | Push BLEU/ROUGE scores |
| **POST** | `/api/sessions/{key}/metrics/sample-quality` | TD-273: push a per-sample quality report |
| **POST** | `/api/sessions/{key}/control/flush` | Force flush to disk |
| **POST** | `/api/sessions/{key}/control/clear` | Clear in-memory history |

### Legacy aliases (deprecated, 0-default session only)

These paths work identically to their session-scoped equivalents but include `Deprecation: true` in the response header.

| Legacy path | Canonical path |
|---|---|
| `GET /api/metrics/current` | `GET /api/sessions/0-default/metrics/current` |
| `GET /api/metrics/summary` | `GET /api/sessions/0-default/metrics/summary` |
| `GET /api/metrics/history` | `GET /api/sessions/0-default/metrics/history` |
| `GET /api/metrics/abnormal` | `GET /api/sessions/0-default/metrics/abnormal` |
| `GET /api/metrics/generation-quality` | `GET /api/sessions/0-default/metrics/generation-quality` |
| `GET /api/metrics/padding-efficiency` | `GET /api/sessions/0-default/metrics/padding-efficiency` |
| `GET /api/metrics/lejepa` | `GET /api/sessions/0-default/metrics/lejepa` |
| `GET /api/metrics/prometheus` | `GET /api/sessions/0-default/metrics/prometheus` |
| `GET /api/metrics/csv` | `GET /api/sessions/0-default/metrics/csv` |
| `GET /api/session/status` | `GET /api/sessions/0-default/status` |
| `GET /api/session/epochs` | `GET /api/sessions/0-default/epochs` |
| `POST /api/session/start` | `POST /api/sessions/0-default/start` |
| `POST /api/session/end` | `POST /api/sessions/0-default/end` |
| `POST /api/epoch/start` | `POST /api/sessions/0-default/epoch/start` |
| `POST /api/epoch/end` | `POST /api/sessions/0-default/epoch/end` |
| `POST /api/metrics/sample` | `POST /api/sessions/0-default/metrics/sample` |
| `POST /api/metrics/validation` | `POST /api/sessions/0-default/metrics/validation` |
| `POST /api/metrics/best` | `POST /api/sessions/0-default/metrics/best` |
| `POST /api/metrics/advanced` | `POST /api/sessions/0-default/metrics/advanced` |
| `POST /api/metrics/generation-quality` | `POST /api/sessions/0-default/metrics/generation-quality` |
| `POST /api/control/flush` | `POST /api/sessions/0-default/control/flush` |
| `POST /api/control/clear` | `POST /api/sessions/0-default/control/clear` |

---

## Consumer Endpoints

### `GET /api/sessions`

Lists all registered sessions.

Response:

```json
{
  "sessions": [
    {
      "key": "42-finetune-gpu0",
      "session_id": 42,
      "is_training": true,
      "current_epoch": 3,
      "total_epochs": 10,
      "current_loss": 2.1234,
      "best_validation_loss": 2.0501,
      "session_start_time": 1748720400,
      "last_update_time": 1748721234,
      "metrics_url": "/api/sessions/42-finetune-gpu0/metrics/current"
    }
  ],
  "total": 1,
  "live": 1
}
```

---

### `GET /api/sessions/{key}/metrics/current`

Real-time training snapshot.

Response:

```json
{
  "session_id": 1,
  "is_training": true,
  "current_epoch": 2,
  "total_epochs": 10,
  "current_sample": 450,
  "total_samples": 1000,
  "current_loss": 2.3456,
  "current_validation_loss": 2.4123,
  "current_learning_rate": 0.001,
  "current_gradient_norm": 1.234,
  "current_perplexity": 10.43,
  "running_loss": 2.4001,
  "running_validation_loss": 2.5012,
  "samples_per_second": 12.5,
  "estimated_time_remaining_seconds": 120.5,
  "best_validation_loss": 2.3001,
  "best_epoch": 1,
  "total_samples_trained": 2450,
  "total_training_time_seconds": 196.0,
  "gradient_variance": 0.0123,
  "compute_time_ratio": 0.8234,
  "weight_update_ratio": 0.000456,
  "activation_saturation_ratio": 0.1234,
  "attention_entropy": 2.31,
  "encoder_layer_grad_norms": [0.91, 0.84],
  "decoder_layer_grad_norms": [1.12, 0.97],
  "world_model_gates": [0.214, null],
  "memory_gates": [null, -0.031],
  "current_validation_perplexity": 11.23,
  "current_validation_accuracy": -1.0,
  "current_bleu4": -1.0,
  "current_rouge1": -1.0,
  "current_rouge2": -1.0,
  "current_rougeL": -1.0
}
```

**Field notes:**

- `best_validation_loss`, `best_epoch` — the lowest validation loss so far and its epoch (counted from 1), set only by
  `update_best_metrics()`, which `ChatbotTrainer` calls after an epoch with validation data. `best_epoch` is 0 until then.
  A `--objective=lejepa` pass has no validation split and never calls it, so on a `lejepa-<model>` session `best_epoch`
  stays 0 however many epochs complete (the owner's decision, December 25, 2026: left as it is). The pass's own lowest
  epoch-average predictor loss goes to the trainer's `/admin/status` as `best_loss`, with no epoch.
- `encoder_layer_grad_norms`, `decoder_layer_grad_norms` — the last epoch's per-layer gradient norms, in layer order; empty until
  an epoch reports them.
- `world_model_gates`, `memory_gates` — TD-341 (November 14, 2026): each decoder layer's `tanh(gate)` for the gated world-model
  and hippocampal-memory paths after the last epoch, `null` where the layer has no such path or nothing is attached. Empty for a
  model without gated paths. A gate that stays near 0 means its path isn't learning and changes nothing; the Android ops
  dashboard and the Tizen dashboard show them.
- `current_validation_perplexity` — `0.0` if not yet computed this epoch.
- `current_validation_accuracy` — token-level accuracy: the share of validation target tokens the model ranks first (`incremental_trainer` sends it since TD-276, November 4, 2026). `-1.0` if the trainer did not push `validation_accuracy`.
- `current_bleu4`, `current_rouge1`, `current_rouge2`, `current_rougeL` — `-1.0` when `ENABLE_GENERATION_QUALITY_METRICS=false` in `config.conf` or before the first scored epoch. Since TD-561 (November 4, 2026) BLEU ignores letter case for a model whose vocabulary lowercases; before that such a model's BLEU was biased low by every capitalized reference word, so earlier BLEU values aren't comparable.

---

### `GET /api/sessions/{key}/metrics/summary`

Aggregated session summary.

Response:

```json
{
  "session_id": 1,
  "total_epochs_completed": 2,
  "total_samples_trained": 2000,
  "total_training_time_seconds": 160.5,
  "average_loss": 2.5,
  "best_validation_loss": 2.3,
  "best_epoch": 1,
  "average_samples_per_second": 12.5
}
```

---

### `GET /api/sessions/{key}/metrics/history`

Historical per-sample records.

Query parameters:

- `max_records` (default: 1000, at most 10,000) — Maximum records to return.
- `session_id` — Filter by numeric session ID.

Each record's `timestamp` is whole seconds (a string, as before); `timestamp_ms` (a number, TD-527) has milliseconds.

**History is sampled (TD-530).** A history record is written once every `persist_every_samples` samples (default 100,
`METRICS_PERSIST_EVERY_SAMPLES`), plus one at every epoch end. It is not one per sample. The epoch-level fields (diagnostics,
LeJEPA losses, layer gradient norms, gate values) are filled on the epoch-end records and are -1 or absent on the others. The same records go to
`/history`, to the DB's `metrics_history` (`db-history`, `export`) and to the session's JSONL file. Per-step gradient variance has its
own unsampled table (`db-gradient-variance`).

**JSONL file.** One JSON object per line with every record field: `loss`, `validation_loss`, `learning_rate`, `gradient_norm`,
`perplexity`, the TD-013 diagnostics, the LeJEPA fields, and `layer_gradient_norms` and `gate_values`
(`{"world_model":[…],"memory":[…]}`, TD-341) when set. Non-finite values are `null`. Before
TD-530 the file had only the first five metrics, wrote NaN as `nan` (invalid JSON) and rounded small values to `0.000000`.

**Request bodies (TD-527, October 25, 2026).** Every POST body is parsed as a JSON object. Absent fields take their defaults,
`null` in a number field means NaN, and a field of the wrong type is a `400` naming it (`{"error":"field 'sample' must be an
integer"}`). Invalid JSON is a `400` too.

```bash
curl "http://localhost:8081/api/sessions/0-default/metrics/history"
curl "http://localhost:8081/api/sessions/0-default/metrics/history?max_records=100"
curl "http://localhost:8081/api/sessions/0-default/metrics/history?session_id=1"
```

Response:

```json
{
  "records": [
    {
      "timestamp": "1678123456",
      "timestamp_ms": 1678123456789,
      "session_id": 1,
      "epoch": 0,
      "sample": 100,
      "loss": 3.2,
      "validation_loss": 3.3,
      "learning_rate": 0.001,
      "gradient_norm": 1.5,
      "perplexity": 24.5
    }
  ],
  "count": 1
}
```

---

### `GET /api/sessions/{key}/status`

Session status and progress estimate.

Response:

```json
{
  "is_training": true,
  "session_id": 1,
  "current_epoch": 2,
  "total_epochs": 10,
  "current_sample": 450,
  "total_samples": 1000,
  "progress_percent": 45.00,
  "samples_per_second": 12.5,
  "estimated_time_remaining_seconds": 120.5,
  "is_stale": false,
  "seconds_since_last_update": 1.2,
  "effective_is_training": true
}
```

**Field notes:**

- `is_stale` — `true` when the session has not received a metrics push within the staleness threshold. A stale session may have completed or crashed.
- `seconds_since_last_update` — wall-clock seconds since the last push from the trainer.
- `effective_is_training` — `is_training && !is_stale`; use this field to determine whether the session is actually live.

---

### `GET /api/sessions/{key}/epochs`

Per-epoch history for the session.

Response:

```json
{
  "current_epoch": 2,
  "total_epochs": 10,
  "epoch_losses": [3.5, 2.8, 2.4],
  "epoch_validation_losses": [3.6, 2.9, 2.5],
  "epoch_learning_rates": [0.001, 0.001, 0.0009],
  "epoch_perplexities": [33.1, 16.4, 11.0],
  "epoch_durations": [45.2, 44.8, 45.1],
  "epoch_gradient_norms": [2.1, 1.8, 1.5],
  "epoch_adaptive_clip_thresholds": [-1.0, -1.0, -1.0],
  "epoch_validation_perplexities": [34.2, 17.1, 11.8],
  "epoch_validation_accuracies": [-1.0, -1.0, -1.0],
  "best_validation_loss": 2.5,
  "best_epoch": 2
}
```

**Field notes:**

- `epoch_adaptive_clip_thresholds` — average adaptive gradient clip threshold per epoch. `-1.0` entries mean fixed-clip mode was active for that epoch (no adaptive clipping). See `GRADIENT_CLIP_ADAPTIVE` in `config.conf`.
- `epoch_validation_perplexities` — validation perplexity recorded at end of each epoch.
- `epoch_validation_accuracies` — token-level validation accuracy per epoch; `-1.0` when not computed.

See also [`GET /api/sessions/{key}/metrics/generation-quality`](#get-apisessionskeymetricsgeneration-quality) for per-epoch BLEU/ROUGE arrays.

---

### `GET /api/sessions/{key}/metrics/abnormal`

Samples flagged as anomalous by the outlier-detection subsystem (e.g., loss spikes, extreme gradient norms).

Response:

```json
{
  "abnormal_samples": [
    {
      "epoch": 3,
      "sample_id": 214,
      "loss": 9.871200,
      "grad_norm": 15.320000,
      "reason": "loss_spike",
      "input_text": "Hello",
      "target_text": "Hi there",
      "timestamp": 1748721234
    }
  ],
  "count": 1
}
```

Returns an empty `abnormal_samples` array when no anomalies have been detected.

### `GET /api/sessions/{key}/metrics/sample-quality`

TD-273 (November 4, 2026). Per-sample quality reports the trainer sent for this session, oldest first, as this server holds
them (the newest 500; `…/metrics/db-sample-quality[?limit=N]` reads the database copy). Each report covers one epoch, one
`source` and one `split`:

- `source` `"loss"`: every pair scored `exp(-loss)` with its training or validation loss that epoch (`LOSS_QUALITY_BACKFILL`,
  on by default), sent after each epoch;
- `source` `"generation"`: every pair's sentence BLEU-4 / 100 for a reply generated after training
  (`GENERATION_QUALITY_BACKFILL`, off by default: one generation per pair), sent once after training.

Both are in [0, 1], higher is better. `count` is the number of pairs scored; `mean`, `min`, `p10`, `median`, `p90`, `max`
describe their distribution (null when not finite); `lowest` lists the lowest-scoring pairs, lowest first (the trainer sends 5,
the server keeps at most 20, texts cut to 4 KiB).

```json
{"session_key":"1-Alexandrite","count":1,"reports":[
  {"timestamp":1793830000,"epoch":2,"source":"loss","split":"validation","count":2,
   "mean":0.0127,"min":0.0089,"p10":0.0096,"median":0.0127,"p90":0.0157,"max":0.0164,
   "lowest":[{"quality":0.0089,"input_text":"question 9 about item 27","target_text":"answer 9 for item 63"}]}]}
```

**Shown by** the Android ops dashboard's session detail screen (Sample Quality section, TD-558: the latest epoch's rows per source
and split, per-epoch p10 and mean charts of the loss score, and the lowest-scoring pairs, tap to expand) and the Tizen TV dashboard
(Sample Quality card and Lowest-Scoring Pairs panel, TD-559). Both show nothing for a LeJEPA session, which sends no reports, and
treat a 404 from an older server as no reports.

---

### `GET /api/sessions/{key}/metrics/generation-quality`

BLEU-4 and ROUGE scores for the session. All values are `-1.0` by default; opt in via `config.conf`.

Scores are on a 0–100 scale and match sacreBLEU (13a tokens, `exp` smoothing) and rouge-score (lowercase `[a-z0-9]` tokens, no
stemming) on the same text (TD-380). Before October 25, 2026 they were on 0–1 with a different tokenizer. Each epoch's value
comes from `generation_quality_sample_size` (default 10) validation pairs, so it is noisy.

**Enable in `config.conf`:**

```ini
ENABLE_GENERATION_QUALITY_METRICS=true
GENERATION_QUALITY_SAMPLE_SIZE=10    # validation pairs scored per epoch
GENERATION_QUALITY_MAX_TOKENS=50     # max tokens per generation call
```

Enabling this adds overhead per epoch proportional to `GENERATION_QUALITY_SAMPLE_SIZE`. Keep `SAMPLE_SIZE` ≤ 20 for routine training; use larger values for final evaluation passes.

Response:

```json
{
  "current_bleu4": 0.312500,
  "current_rouge1": 0.487654,
  "current_rouge2": 0.281234,
  "current_rougeL": 0.421875,
  "epoch_bleu4":   [0.210000, 0.265000, 0.312500],
  "epoch_rouge1":  [0.380000, 0.440000, 0.487654],
  "epoch_rouge2":  [0.190000, 0.235000, 0.281234],
  "epoch_rougeL":  [0.330000, 0.380000, 0.421875]
}
```

| Metric | Range | Description |
|--------|-------|-------------|
| `current_bleu4` | 0–1 | Corpus BLEU-4 with brevity penalty (Lin & Och add-1 smoothing) |
| `current_rouge1` | 0–1 | Macro-averaged ROUGE-1 F1 (unigram overlap) |
| `current_rouge2` | 0–1 | Macro-averaged ROUGE-2 F1 (bigram overlap) |
| `current_rougeL` | 0–1 | Macro-averaged ROUGE-L F1 (rolling 2-row DP LCS) |

A `-1.0` entry in a per-epoch array means that epoch was not scored (e.g., the feature was enabled mid-training).

---

### `GET /api/sessions/{key}/metrics/padding-efficiency`

Token padding efficiency per epoch. Values near `1.0` mean minimal wasted padding tokens relative to actual sequence content.

Response:

```json
{
  "current_padding_efficiency": 0.873214,
  "epoch_padding_efficiencies": [0.841234, 0.856781, 0.873214]
}
```

---

### `GET /api/sessions/{key}/metrics/lejepa`

TD-178: LeJEPA world-model pretraining metrics (`incremental_trainer --objective=lejepa`).
`predictor_loss` and `sigreg_loss` are `LeJEPAEncoder::train_step()`'s two independent loss
components, reported as two separate series rather than summed into one number. Pushed as
optional fields on `POST .../epoch/end`; a `-1.0` entry means that epoch didn't report them
(not a `--objective=lejepa` run, or an epoch before this metric existed).

Response:

```json
{
  "current_predictor_loss": 0.4213,
  "current_sigreg_loss": 0.1327,
  "epoch_predictor_losses": [0.62, 0.51, 0.4213],
  "epoch_sigreg_losses": [0.30, 0.21, 0.1327]
}
```

---

### `GET /api/sessions/{key}/metrics/prometheus`

Metrics in Prometheus text format for scraping.

Response (`Content-Type: text/plain`):

```text
# HELP training_loss Current training loss
# TYPE training_loss gauge
training_loss{session="0-default"} 2.3456
# HELP validation_loss Current validation loss
# TYPE validation_loss gauge
validation_loss{session="0-default"} 2.4123
...
```

---

### `GET /api/sessions/{key}/metrics/csv`

Current metric snapshot as a CSV row (header + current values).

Response (`Content-Type: text/csv`):

```csv
session_id,epoch,sample,loss,validation_loss,learning_rate,gradient_norm,perplexity
1,2,450,2.3456,2.4123,0.001,1.234,10.43
```

---

### `GET /api/metrics/aggregate`

Compact JSON summary of all currently **active** (training, not stale) sessions. Idle and completed sessions are omitted.

Response:

```json
{
  "live_sessions": 2,
  "sessions": [
    {"key": "42-finetune-gpu0", "epoch": 3, "loss": 2.1234, "validation_loss": 2.2010},
    {"key": "43-finetune-gpu1", "epoch": 3, "loss": 2.0981, "validation_loss": 2.1750}
  ]
}
```

---

### `GET /api/metrics/prometheus/aggregate`

Prometheus exposition for **all live sessions**, each labelled with `session=`. Use this endpoint for multi-run Prometheus scraping.

Response (`Content-Type: text/plain`):

```text
# HELP training_loss Current training loss
# TYPE training_loss gauge
training_loss{session="42-finetune-gpu0"} 2.123400 1748721234000
training_loss{session="43-finetune-gpu1"} 2.098100 1748721235000
...
```

---

### `GET /health`

Server health status.

Response:

```json
{
  "status": "ok",
  "service": "TrainingMetricsAPI",
  "is_training": true,
  "any_stale": false
}
```

**Field notes:**

- `is_training` — `true` if at least one session is active and has received a push within the last 60 seconds.
- `any_stale` — `true` if any session is in `is_training` state but has not received an update in the last 60 seconds, indicating the trainer may have hung or crashed.

---

### Control Endpoints

Enabled by default; disable with `--no-control`.

#### `POST /api/sessions/{key}/control/flush`

Forces immediate flush of all in-memory metrics to disk.

Response: `{"status":"success","message":"Metrics flushed to disk"}`

#### `POST /api/sessions/{key}/control/clear`

Clears the in-memory metrics history for the session. Does not affect persisted files.

Response: `{"status":"success","message":"Metrics history cleared"}`

---

### `GET /api/sessions/{key}/metrics/db-history`

Time-range history query served from the SQL database. Not limited to the 10,000-record in-memory ring buffer.

Query parameters:

| Param | Type | Description |
|-------|------|-------------|
| `from` | ISO 8601 | Start of time range (inclusive) |
| `to` | ISO 8601 | End of time range (inclusive) |
| `limit` | int | Return only the newest N records, still oldest first (0 = all). Before TD-441 (October 25, 2026) it returned a run's first N |

```bash
curl "http://localhost:8081/api/sessions/42-gpu0/metrics/db-history?from=2026-06-25T10:00:00Z&to=2026-06-25T12:00:00Z&limit=500"
```

Response:

```json
{
  "session_key": "42-gpu0",
  "count": 500,
  "records": [
    {"timestamp": "2026-06-25T10:00:01.234Z", "epoch": 1, "sample": 100, "loss": 2.34, ...},
    ...
  ]
}
```

Returns an error response if no database backend is configured (`METRICS_STORAGE_BACKEND=file`).

---

### `GET /api/sessions/{key}/metrics/db-gradient-variance`

The per-optimizer-step gradient variance the trainer pushes with `/metrics/advanced` (TD-440; stored since TD-013, readable
since October 25, 2026). Rows come oldest first; `limit=N` returns only the newest N.

```bash
curl "http://localhost:8081/api/sessions/42-gpu0/metrics/db-gradient-variance?limit=1000"
```

```json
{"session_key":"42-gpu0","count":2,"records":[
  {"timestamp":"2026-10-25T22:08:23.717Z","step":2999,"epoch":1,"value":0.00299900002},
  {"timestamp":"2026-10-25T22:08:23.719Z","step":3000,"epoch":1,"value":0.00300000003}]}
```

### `GET /api/sessions/{key}/metrics/db-generation-quality`

The per-epoch generation quality scores (`epoch`, `bleu1`, `bleu2`, `bleu4`, `rouge1`, `rouge2`, `rougeL`), oldest first.
Both routes return an error response when no database backend is configured.

---

### `GET /api/sessions/{key}/metrics/export`

History export from the database: the newest 200,000 records, oldest first (TD-441; it used to read the whole history per
request). The JSON form has `"truncated": true` when older records were left out. Per-session retention (TD-440,
`max_records_on_disk`, default 100,000) normally keeps a session under the bound.

Query parameters:

| Param | Type | Description |
|-------|------|-------------|
| `format` | string | `json` (default) or `csv` |

```bash
# CSV export for spreadsheet analysis
curl -o session.csv "http://localhost:8081/api/sessions/42-gpu0/metrics/export?format=csv"

# JSON export
curl "http://localhost:8081/api/sessions/42-gpu0/metrics/export?format=json"
```

CSV response:

```csv
timestamp,epoch,sample,loss,validation_loss,learning_rate,gradient_norm,perplexity
2026-06-25T10:00:01.234Z,1,100,2.340000,0.000000,0.001000,1.500000,10.381237
...
```

---

### `GET /api/metrics/compare`

Cross-session metric comparison. Returns parallel per-epoch value arrays for the specified metric from each session, useful for loss-curve overlays.
At most 16 sessions per request; each is read from its newest 200,000 records (TD-441).

Query parameters:

| Param | Type | Description |
|-------|------|-------------|
| `keys` | string | Comma-separated session keys (required) |
| `metric` | string | Field name: `loss`, `validation_loss`, `learning_rate`, `gradient_norm`, `perplexity` (default: `loss`) |

```bash
curl "http://localhost:8081/api/metrics/compare?keys=run-a,run-b&metric=loss"
```

Response:

```json
{
  "metric": "loss",
  "sessions": {
    "run-a": [2.5, 2.1, 1.8, 1.5],
    "run-b": [2.3, 1.9, 1.6, 1.3]
  }
}
```

---

### `GET /api/sessions` (filtered)

The existing sessions list endpoint now supports optional query-string filters backed by the database.

Query parameters:

| Param | Type | Description |
|-------|------|-------------|
| `status` | string | `active` / `training` or `completed` |
| `from` | ISO 8601 | Only sessions created after this time |

```bash
# All completed sessions from the last week
curl "http://localhost:8081/api/sessions?status=completed&from=2026-06-18T00:00:00Z"
```

When no filters are provided, the endpoint returns the same in-memory session list as before. When filters are present and a database backend is configured, results are served from the database and include evicted completed sessions that are no longer in memory.

---

## Push Endpoints

These endpoints are called by `incremental_trainer` (via `MetricsPushClient`) to push training state to the server. They are also useful for custom trainers or test harnesses.

### Session lifecycle

#### `POST /api/sessions/{key}/start`

Creates the session if it does not exist, then starts a training run for it. Returns `409 Conflict` if the session is already active and not stale. Returns `503 Service Unavailable` with `{"error":"metrics_server_full","max_live_sessions":N}` only if `--max-live-sessions` sessions are all live (finished or stale ones are archived to make room, TD-445).

Request body:

```json
{
  "session_id":    42,
  "total_epochs":  10,
  "total_samples": 5000,
  "label":  "#42: wiki-finetune (gpu0, 2026-06-15)",
  "config": {"LEARNING_RATE": 0.0003, "BATCH_SIZE": 32}
}
```

| Field | Required | Description |
|---|---|---|
| `session_id` | yes | Numeric identifier |
| `total_epochs` | no | Used for progress calculation |
| `total_samples` | no | Used for ETA estimation |
| `label` | no | Human-readable label shown in `GET /api/sessions` |
| `config` | no | Training config snapshot stored with the session for audit |

Response: `{"status":"ok","message":"Session started"}`

#### `POST /api/sessions/{key}/end`

Marks the session as complete and writes its final summary to disk.

Response: `{"status":"ok","message":"Session ended"}`

---

### Epoch lifecycle

#### `POST /api/sessions/{key}/epoch/start`

Signals that an epoch has begun.

Request body:

```json
{"epoch": 2, "total_samples": 1000}
```

Response: `{"status":"ok","message":"Epoch started"}`

#### `POST /api/sessions/{key}/epoch/end`

Reports epoch results. Core fields are required; advanced fields are optional.

Request body:

```json
{
  "epoch":              2,
  "loss":               2.3456,
  "validation_loss":    2.4123,
  "learning_rate":      0.001,
  "perplexity":         10.43,
  "gradient_norm":      1.234,
  "epoch_time":         44.8,
  "gradient_variance":  0.0123,
  "compute_time_ratio": 0.823,
  "weight_update_ratio": 0.000456,
  "activation_saturation_ratio": 0.1234,
  "attention_entropy": 2.31,
  "current_padding_efficiency": 0.873,
  "predictor_loss": 0.4213,
  "sigreg_loss": 0.1327
}
```

Required: `epoch`, `loss`, `validation_loss`, `learning_rate`, `perplexity`, `gradient_norm`.
Optional: all remaining fields. Omit or set to `-1.0` if not computed. `predictor_loss`/
`sigreg_loss` (TD-178) are LeJEPA-specific and only sent by `--objective=lejepa` passes;
they're applied as a pair — both must be present (and `>= 0.0`) or neither is recorded.

Response: `{"status":"ok","message":"Epoch ended"}`

---

### Per-sample and validation pushes

#### `POST /api/sessions/{key}/metrics/sample`

Push metrics for a single training sample.

```json
{"sample": 450, "loss": 2.3456, "gradient_norm": 1.234, "learning_rate": 0.001}
```

Response: `{"status":"ok"}`

#### `POST /api/sessions/{key}/metrics/validation`

Push validation metrics mid-epoch or at epoch end.

```json
{
  "validation_loss":       2.4123,
  "validation_accuracy":   -1.0,
  "validation_perplexity": 11.23
}
```

`validation_accuracy` — optional; pass `-1.0` if not computed. `ChatbotTrainer` sends the token accuracy of each validation (TD-276).
`validation_perplexity` — optional; the server derives `exp(validation_loss)` when `0.0`.

Response: `{"status":"ok"}`

#### `POST /api/sessions/{key}/metrics/best`

Records the best checkpoint seen so far.

```json
{"validation_loss": 2.3001, "epoch": 1}
```

Response: `{"status":"ok"}`

#### `POST /api/sessions/{key}/metrics/generation-quality`

Push BLEU/ROUGE scores for the current epoch.

```json
{"bleu4": 0.3125, "rouge1": 0.4876, "rouge2": 0.2812, "rougeL": 0.4218, "bleu1": 0.61, "bleu2": 0.44}
```

`bleu1`/`bleu2` are optional (TD-379, October 25, 2026). They're stored in the DB's generation quality row, served by
`…/metrics/db-generation-quality`; when absent they're stored as -1.

Response: `{"status":"ok"}`

#### `POST /api/sessions/{key}/metrics/sample-quality`

TD-273: one per-sample quality report, the shape the GET above returns without `timestamp` (the server sets it). `source`
must be `"loss"` or `"generation"` and `split` `"train"` or `"validation"`, `epoch` and `count` can't be negative, and
`lowest` must be an array of objects; anything else is a 400 naming the field. Stored in the `sample_quality` table.

Response: `{"status":"ok"}`

#### `POST /api/sessions/{key}/metrics/layer-gradients`

Once per epoch, before `epoch/end`: each layer's gradient norm, in layer order. Shown in `metrics/current` and stored with the
epoch's record (`layer_gradient_norms_json`).

```json
{"encoder_layer_grad_norms": [0.91, 0.84], "decoder_layer_grad_norms": [1.12, 0.97]}
```

Response: `{"status":"ok"}`

#### `POST /api/sessions/{key}/metrics/gate-values`

TD-341 (November 14, 2026). Once per epoch, before `epoch/end`, for a model with a gated world-model or hippocampal-memory path:
each decoder layer's `tanh(gate)`, in layer order, `null` where the layer has no such path or nothing is attached to it. Shown in
`metrics/current` and stored with the epoch's record (the `gate_values_json` column, and `gate_values` in the JSONL file). A field
that isn't an array of numbers and nulls is a 400.

```json
{"world_model_gates": [0.214, null], "memory_gates": [null, -0.031]}
```

Response: `{"status":"ok"}`

#### `POST /api/sessions/{key}/metrics/advanced`

Push advanced diagnostic metrics independently of epoch end (for trainers that compute these asynchronously).

```json
{
  "gradient_variance":   0.0123,
  "compute_time_ratio":  0.823,
  "weight_update_ratio": 0.000456
}
```

Response: `{"status":"ok"}`

---

## Command-Line Options

```text
Training Metrics REST API Server
Usage: metrics_api_server [OPTIONS]

Options:
  --port PORT                  Port number (default: 8081)
  --metrics-file FILE          Metrics JSONL file path
                               (default: training_sessions/metrics.jsonl)
  --summary-file FILE          Summary JSON file path
                               (default: training_sessions/metrics_summary.json)
  --prometheus-file FILE       Prometheus file path
                               (default: training_sessions/metrics.prom)
  --persist-samples N          Persist every N samples (default: 100)
  --persist-seconds N          Persist every N seconds (default: 30)
  --max-memory-records N       Max records in memory (default: 10000)
  --max-disk-records N         Max DB rows per session; older rows are thinned
                               (default: 100000, 0 = no cap)
  --retention-days N           Delete sessions not updated for N days
                               (default: 90, 0 = keep forever)
  --metrics-file-max-mb N      Rotate a session's JSONL file at N MB (default: 100, 0 = never)
  --metrics-file-backups N     Rotated JSONL files kept per session (default: 3)
  --max-live-sessions N        Max concurrent live sessions (default: 16)
  --completed-ttl-seconds N    Seconds to retain completed sessions in memory
                               (default: 3600)
  --sweep-interval-seconds N   Seconds between background eviction sweeps
                               (default: 60; 0 disables)
  --no-persistence             Disable persistence to disk
  --enable-prometheus          Enable Prometheus format output
  --no-control                 Disable control endpoints (flush, clear)
  --name-service-url URL       MNS daemon URL for /api/models (default: http://localhost:8083)
  --no-name-service            Disable MNS integration
  --storage-backend BACKEND    file | sqlite | postgres | sqlite+file | postgres+file
                               (default: sqlite+file)
  --db-path PATH               SQLite database file (default: training_sessions/metrics.db)
  --db-url URL                 PostgreSQL connection URL
  --db-pool-size N             PostgreSQL connection pool size (default: 4)
  --help                       Show this help message
```

**Capacity limits:** `--max-live-sessions` limits sessions that are training. When the registry is full and a new key starts, the least recently updated finished or stale session is archived (to the metrics DB, as on key reuse) to make room. Never-started placeholders aren't evicted, and the legacy `0-default` session doesn't count toward the limit (TD-528). Only when every slot holds a live session does `POST /api/sessions/{key}/start` return `503 Service Unavailable` with body `{"error":"metrics_server_full","max_live_sessions":N}` (TD-445; finished sessions used to hold their slot until `--completed-ttl-seconds`, so more than N passes an hour got 503). Completed sessions are still evicted after `--completed-ttl-seconds`; the sweep runs every `--sweep-interval-seconds`.

**Storage retention (TD-440, October 25, 2026).** Storage used to grow for as long as the server ran: nothing deleted rows, the
JSONL files were appended to forever, and `--max-disk-records` was read by nothing. Now:
- **Per-session row cap** (`--max-disk-records`, `METRICS_MAX_RECORDS_ON_DISK`, admin key `max_records_on_disk`). After each
  persist, a session's `metrics_history` and `gradient_variance_history` rows are each kept at or below the cap. Once a table goes
  over, it is trimmed to 3/4 of the cap by deleting every second row among the oldest rows, so older history gets progressively
  sparser while the start and the recent end of the run stay. Only when more than half the rows must go are the oldest deleted.
- **Age retention** (`--retention-days`, `METRICS_RETENTION_DAYS`, admin key `retention_days`). Once an hour the sweep deletes every
  session whose `last_update_at` is older than this, with all its rows (history, gradient variance, generation quality, abnormal
  samples), and every archived session file (`*_archived_*`, rotated backups included) last written before the same cutoff. A live
  session updates its row at every persist, so only dead and archived sessions get that old.
- **JSONL rotation** (`--metrics-file-max-mb`/`--metrics-file-backups`, `METRICS_FILE_MAX_MB`/`METRICS_FILE_BACKUPS`, admin keys
  `metrics_file_max_mb`/`metrics_file_backups`). A session's JSONL file moves to `<file>.1` at the size limit (older backups shift
  up, the oldest is deleted), and archiving a session renames its backups with it.

---

## Integration Examples

### Python monitoring client

```python
import requests
import time

api_url = "http://localhost:8081"
session = "0-default"

while True:
    status = requests.get(f"{api_url}/api/sessions/{session}/status").json()

    if status.get("effective_is_training"):
        metrics = requests.get(f"{api_url}/api/sessions/{session}/metrics/current").json()
        print(f"Epoch {status['current_epoch']} ({status['progress_percent']:.1f}%) "
              f"| loss={metrics['current_loss']:.4f} val_loss={metrics['current_validation_loss']:.4f}")
    elif status.get("is_stale"):
        print("Warning: session is stale — training may have completed or crashed")

    time.sleep(2)
```

### JavaScript monitoring client

```javascript
const apiUrl = 'http://localhost:8081';
const session = '0-default';

async function pollMetrics() {
    const metrics = await fetch(`${apiUrl}/api/sessions/${session}/metrics/current`)
        .then(r => r.json());
    console.log(`Loss: ${metrics.current_loss} | Epoch: ${metrics.current_epoch}/${metrics.total_epochs}`);
}

setInterval(pollMetrics, 1000);
```

### Bash monitoring script

```bash
#!/bin/bash
API_URL="http://localhost:8081"
SESSION="0-default"

while true; do
    STATUS=$(curl -s "$API_URL/api/sessions/$SESSION/status")
    if [ "$(echo "$STATUS" | jq -r '.effective_is_training')" = "true" ]; then
        METRICS=$(curl -s "$API_URL/api/sessions/$SESSION/metrics/current")
        echo "Epoch $(echo "$STATUS" | jq -r '.current_epoch') | Loss: $(echo "$METRICS" | jq -r '.current_loss')"
    fi
    sleep 2
done
```

---

## Prometheus Integration

```bash
./build/bin/metrics_api_server --enable-prometheus
```

### Single session

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'training_metrics'
    static_configs:
      - targets: ['localhost:8081']
    metrics_path: '/api/sessions/0-default/metrics/prometheus'
    scrape_interval: 5s
```

### All live sessions

```yaml
scrape_configs:
  - job_name: 'training_metrics_all'
    static_configs:
      - targets: ['localhost:8081']
    metrics_path: '/api/metrics/prometheus/aggregate'
    scrape_interval: 5s
```

---

## Security Notes

- The server binds to `0.0.0.0` (all interfaces) by default.
- No authentication is built in. Add a reverse proxy (nginx, Caddy) for production access control.
- **Cross-origin access is off by default (TD-526).** There's no authentication, so a wildcard CORS policy let any web page open in an
  operator's browser clear or inject metrics and read every response, including abnormal samples' training text; a reverse proxy
  doesn't help against a browser already behind it. List the browser dashboards that need access in `METRICS_API_CORS_ALLOWED_ORIGINS`
  (`config.metrics.conf`, comma-separated, e.g. `https://dash.example:8443`) or `--cors-allowed-origins`. A listed origin may read and
  write; `*` lets any origin read, never write.
- Writes (POST/PUT) carrying an `Origin` that isn't listed get `403`. Writes with a `Content-Type` a browser can send without a
  preflight (`text/plain`, form-encoded, multipart) get `415`; send `application/json`. Clients that aren't browsers (the trainer,
  the Android app, `curl`) send no `Origin` and are unaffected.
- Control endpoints (`flush`, `clear`) can be disabled with `--no-control` to make the server read-only for external clients.
- Session key format is validated on all push endpoints (1–64 chars, alphanumeric start, alphanumerics/`_`/`-` only). Invalid keys return `400 Bad Request`.

---

## See Also

- [Server Bundle Deployment](../operations/deployment/SERVER_BUNDLE_DEPLOYMENT.md) — Installing, packaging, and configuring the metrics server with SQLite or PostgreSQL
- [setup_postgres.sql](../../scripts/setup_postgres.sql) — PostgreSQL schema for metrics and MNS tables
- [MetricsDatabase.hpp](../../src/MetricsDatabase.hpp) — `IMetricsDatabase` interface and `SessionRecord` struct
- [SQLiteMetricsDatabase.hpp](../../src/SQLiteMetricsDatabase.hpp) — SQLite backend implementation
- [PostgresMetricsDatabase.hpp](../../src/PostgresMetricsDatabase.hpp) — PostgreSQL backend implementation
- [TrainingMetricsService.hpp](../../src/TrainingMetricsService.hpp) — Core metrics service and snapshot structs
- [TrainingMetricsAPI.hpp](../../src/TrainingMetricsAPI.hpp) — REST API implementation
- [MetricsPushClient.hpp](../../src/MetricsPushClient.hpp) — Client used by `incremental_trainer` to push metrics
- [MetricsSessionRegistry.hpp](../../src/MetricsSessionRegistry.hpp) — Session lifecycle and eviction
- [OPERATIONS_MANUAL.md §5.3](../operations/OPERATIONS_MANUAL.md#53-training-metrics-service) — Operational overview and `config.conf` reference
