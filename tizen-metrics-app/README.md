# ADAI Training Metrics — Tizen TV App

Real-time training metrics dashboard for Samsung Smart TV (Tizen OS).  
Connects to the ADAI `metrics_api_server` over your local network and displays live training progress.

## Screenshot Layout

```
┌─────────────────────────────────────────────────────────────────────────┐
│ ■ ADAI  Training Metrics Dashboard   [SESSION 1 ACTIVE]   ●Connected  │
├────────────────┬────────────────────────────────┬──────────────────────┤
│ EPOCH PROGRESS │  TRAINING LOSS                 │ LEARNING RATE        │
│   2 / 10       │      2.3456                    │  0.0009500           │
│ ████░░░░ 20%  │  Running: 2.4001  Best Ep: 1   │ PERPLEXITY           │
├────────────────│                                │  10.4300             │
│ SAMPLE PROGRESS│  VALIDATION LOSS               │ GRADIENT NORM        │
│  450 / 1000    │      2.4123                    │  1.2340              │
│ ██████░░ 45%  │  Best Val: 2.3001              │ SESSION TOTALS       │
├────────────────│                                │  Total: 2,450        │
│ TIME REMAINING │  LOSS HISTORY                  │  Session ID: 1       │
│  2m 00s        │  [line chart]                  │  Time: 3m 16s        │
│ Elapsed: 3m 16s│  ─── Train  ─── Validation    │  Best Epoch: 1       │
├────────────────│                                ├──────────────────────┤
│ THROUGHPUT     │                                │ ⚙ Settings           │
│  12.5          │                                │                      │
│ samples/second │                                │ Press OK to configure│
└────────────────┴────────────────────────────────┴──────────────────────┘
│ ▲▼◄► Navigate  OK Select  BACK Back  EXIT Exit  │ Last update: 13:45:02│
└─────────────────────────────────────────────────────────────────────────┘
```

## Features

- **Live metrics**: loss, validation loss, learning rate, perplexity, gradient norm
- **Progress bars**: epoch and sample progress with percentage
- **Epoch loss chart**: smooth bezier curves for training and validation loss history
- **Session stats**: total samples trained, best epoch, elapsed/remaining time
- **Per-sample quality** (chatbot sessions): the latest epoch's train and validation mean, p10 and median of the trainer's
  per-pair scores (exp(−loss), or BLEU-4 after training), on 0–100 and coloured like generation quality. Press **OK** on
  the Sample Quality card to list the lowest-scoring pairs; **Back** closes the list
- **Remote-friendly**: full D-pad navigation, no mouse/keyboard needed
- **Settings overlay**: configure API host, port, poll interval and chart mode via TV remote. The poll interval is
  **Auto** by default (it follows the trainer's throughput, between 0.2 and 5 s) or a fixed 1, 2, 5 or 10 s, which is kept
- **Auto-reconnect**: retries on connection loss with visual status indicator
- **LeJEPA world-model sessions** (`incremental_trainer --objective=lejepa`, session key
  `lejepa-<model>`): the dashboard switches layout. The loss card shows the predictor loss; SIGReg
  loss (with predictor/target cosine similarity and masking ratio) replaces validation loss, SIGReg
  projection variance replaces perplexity, and the generation-quality card is hidden, since such a
  pass has no validation split and generates no text. Gradient variance and weight update ratio
  show `—` (the pass sends placeholder zeros). The chart's epoch view plots predictor against
  SIGReg loss. The session picker marks these sessions `WORLD MODEL`. SIGReg loss and the
  diagnostics arrive once per epoch, so they show `—` until the first epoch ends. Best Epoch
  stays `0`: it comes from the lowest validation loss, and such a pass has none, so 0 means
  none recorded, not the first epoch.

## Prerequisites

### On the training machine

Start the metrics API server (built from the ADAI project):

```bash
cd /path/to/adai/build
cmake .. -DBUILD_METRICS_API_SERVER=ON
make metrics_api_server
./src/metrics_api_server --port 8081
```

The server must be reachable from the TV over the local network.  
Check that port `8081` is not blocked by a firewall:

```bash
sudo ufw allow 8081/tcp   # Ubuntu/Debian
```

### On the Samsung TV

- Tizen Studio (6.x or later) with TV Extension SDK
- Samsung Smart TV in Developer Mode (Settings → Device Info → Enable Developer Mode)
- TV and development machine on the same Wi-Fi/LAN

## Project Structure

```
tizen-metrics-app/
├── config.xml          # Tizen app manifest
├── icon.png            # App icon (512×512, see note below)
├── index.html          # Dashboard HTML
├── css/
│   └── style.css       # TV-optimised styles (1920×1080)
└── js/
    ├── chart.js        # Canvas loss chart renderer
    ├── navigation.js   # D-pad / remote key handler
    └── app.js          # Metrics polling & UI update
```

## Building & Deploying

### 1. Import into Tizen Studio

1. Open Tizen Studio
2. **File → Import → Tizen → Tizen Project**
3. Select this `tizen-metrics-app/` folder
4. Choose **TV** profile, version **6.0+**

Use the project for editing and the emulator; package for a TV with `deploy.sh` (step 4), which leaves out `certs/`.

### 2. Generate Icon

Create a 512×512 PNG icon and save as `icon.png` in this folder.  
Quick placeholder using ImageMagick:

```bash
convert -size 512x512 xc:#0d1117 \
    -fill '#58a6ff' -font DejaVu-Sans-Bold -pointsize 120 \
    -gravity center -annotate 0 'ADAI' \
    icon.png
```

### 3. Configure API Host

Set the host and port in the in-app Settings (press **Blue**); they are kept in the TV's `localStorage`. The built-in default,
used until then, is in `js/app.js`:

```js
// js/app.js, top of file
var Config = {
    host:         localStorage.getItem('adai_host')     || '192.168.1.16',   // ← your metrics_api_server
    port:         localStorage.getItem('adai_port')     || '8081',
    ...
};
```

### 4. Package & Deploy

Use the provided `deploy.sh` script, which handles staging, signing, renaming (spaces in the WGT filename break `pkgcmd` on the TV), connecting via `sdb`, permit-to-install, and launching:

```bash
bash deploy.sh
# To install without auto-launching:
bash deploy.sh --no-launch
```

The script targets the TV at `192.168.1.17:26101`, set in `tv_target.sh` (shared with `get_tv_duid.sh`). Edit it there to change
the target device, or set `TV_IP` (and `TV_PORT`) for one run: `TV_IP=10.0.0.10 bash deploy.sh`.
Build with `deploy.sh` rather than by importing this folder into Tizen Studio: the script packages only the app's files, while a
project built from the whole folder also packages `certs/`, including the local signing keys.

### 5. Run via Browser (testing)

Open `index.html` in Chrome/Edge with CORS disabled for local testing:

```bash
# Linux
google-chrome --disable-web-security --user-data-dir=/tmp/chrome-test \
    --app=file:///path/to/tizen-metrics-app/index.html
```

## Remote Control Mapping

| Key         | Action                        |
|-------------|-------------------------------|
| ▲ ▼ ◄ ►   | Move focus between cards      |
| OK          | Select / open settings        |
| BACK        | Close settings overlay        |
| EXIT        | Exit application              |
| Blue (F3)   | Open settings                 |
| Green (F1)  | Force refresh                 |

## Settings (In-App)

Press **Blue** or navigate to the **⚙ Settings** card and press **OK**:

- **API Host / IP** — IP address of the training machine
- **API Port** — Port of `metrics_api_server` (default: 8081)
- **Poll Interval** — How often to refresh: Auto (the default: follows the trainer's throughput) or a fixed 1s / 2s / 5s / 10s
- **Chart Mode** — By Epoch or By Sample

Settings are persisted in `localStorage` across app restarts.

## API Endpoints Used

| Endpoint                    | Purpose                         |
|-----------------------------|---------------------------------|
| `GET /health`               | Initial connectivity check      |
| `GET /api/metrics/current`  | All real-time metrics           |
| `GET /api/session/epochs`   | Per-epoch loss history (chart)  |
| `GET /api/sessions/{key}/metrics/sample-quality` | Chatbot sessions: per-sample quality reports, on a new epoch or every 30 s |
| `GET /api/sessions/{key}/metrics/lejepa` | LeJEPA sessions only: SIGReg loss, diagnostics and their per-epoch history |

See [TRAINING_METRICS_API.md](../docs/development/TRAINING_METRICS_API.md) for full API reference, and
[TizenMetricsApp.md](../docs/development/reference/source/TizenMetricsApp.md) for a code-traced reference to this app.

## Troubleshooting

| Symptom                 | Fix                                                      |
|-------------------------|----------------------------------------------------------|
| "Disconnected" status   | Check `metrics_api_server` is running; check IP/port     |
| Chart empty             | Training session not started yet; epoch data arrives after epoch 1 |
| Values show "—"         | `is_training` is false; server is idle                   |
| App won't install       | Sign the `.wgt` package with a valid Samsung certificate |
| Black screen on TV      | Check config.xml `content src` path is correct           |

## License

Same as the main ADAI project.
