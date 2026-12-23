# `roku-metrics-app` — Source File Reference

- **Files:** [`roku-metrics-app/manifest`](../../../../roku-metrics-app/manifest) (11 lines), [`source/main.brs`](../../../../roku-metrics-app/source/main.brs) (20); `source/logic/` (pure BrightScript): [`clock.brs`](../../../../roku-metrics-app/source/logic/clock.brs) (17), [`format.brs`](../../../../roku-metrics-app/source/logic/format.brs) (128), [`settings.brs`](../../../../roku-metrics-app/source/logic/settings.brs) (50), [`display.brs`](../../../../roku-metrics-app/source/logic/display.brs) (265), [`polling.brs`](../../../../roku-metrics-app/source/logic/polling.brs) (112), [`poll_run.brs`](../../../../roku-metrics-app/source/logic/poll_run.brs) (70); `components/`: [`MainScene.xml`](../../../../roku-metrics-app/components/MainScene.xml) (39), [`MainScene.brs`](../../../../roku-metrics-app/components/MainScene.brs) (142), [`MetricsTask.xml`](../../../../roku-metrics-app/components/MetricsTask.xml) (19), [`MetricsTask.brs`](../../../../roku-metrics-app/components/MetricsTask.brs) (42); [`images/`](../../../../roku-metrics-app/images/) (three PNGs); packaging and install: [`deploy.sh`](../../../../roku-metrics-app/deploy.sh) (102), [`roku_target.sh`](../../../../roku-metrics-app/roku_target.sh) (3); [`tools/make_images.py`](../../../../roku-metrics-app/tools/make_images.py) (82)
- **Built into:** nothing in CMake. It is a Roku SceneGraph app: a zip of `manifest`, `source/`, `components/` and `images/`, installed in developer mode by `deploy.sh` (§7)
- **Status tags:** every `.brs` file `experimental`: `MainScene.brs` 0.2.0, the rest 0.1.0 (in the file status standard's scope since TD-608: `roku-metrics-app/source/**/*.brs`, `components/*.brs`)
- **Tests:** [`tests/scripts/roku_deploy_test.sh`](../../../../tests/scripts/roku_deploy_test.sh) → ctest `ScriptsTests_roku_deploy_test` (15 cases, 48 checks: `deploy.sh` and `roku_target.sh` against a stub `curl`); [`tests/scripts/test_roku_app_folder.py`](../../../../tests/scripts/test_roku_app_folder.py) → ctest `ScriptsTests_roku_app_folder` (9 tests: the manifest, image sizes, components and the scripts they load, and git hygiene); [`tests/scripts/test_check_file_status.py`](../../../../tests/scripts/test_check_file_status.py) covers the `.brs` scope. Off the device ([`tests/roku/`](../../../../tests/roku/), TD-609; ctest when `npm ci` has been run in `tests/roku/`, else skipped), each a BrightScript suite run against the real `source/logic/` with the pinned `brs-cli`: `RokuBrsTests_shared_fixtures` (12: eleven helpers against the [shared dashboard fixtures](../../../../tests/fixtures/metrics_dashboard/) the Tizen tests also run; four more are pending until TD-613/TD-614 port them), `RokuBrsTests_settings` (5), `RokuBrsTests_display` (6), `RokuBrsTests_polling` (11), `RokuBrsTests_poll_run` (8); `RokuTests_bsc` checks every file with the pinned `bsc`; `RokuTests_runner` (9) tests the runner. The components are checked by `bsc` and in the simulator (§6), not by a test
- **User guide:** [roku-metrics-app/README.md](../../../../roku-metrics-app/README.md)
- **Plan:** [roku_metrics_app_plan.md](../../../proposals/roku_metrics_app_plan.md) (TD-608 to TD-615)
- **Server side:** [TrainingMetricsAPI](TrainingMetricsAPI.md); the Tizen app this ports is traced in [TizenMetricsApp.md](TizenMetricsApp.md)
- **Last traced against the code:** 2026-12-22 (TD-608: the first files, installed on the owner's Roku; TD-609: off-device tests; TD-610: settings, polling and the display rules)

> Code-traced reference. **Checked on a Roku** (December 22, 2026, TD-608): the owner ran `deploy.sh` against the 55R6A5R
> (Roku OS 16.0.4); it installed, launched over ECP, and showed the title and clock correctly. TD-610's poll loop ran in the
> `brs-cli` simulator against a throwaway `metrics_api_server` (§6); it hasn't run on the TV yet.

---

## 1. What this app is

The Roku port of the Tizen training dashboard ([TizenMetricsApp.md](TizenMetricsApp.md)). A Roku has no browser engine,
so it is written in BrightScript with SceneGraph components, not HTML and JavaScript ([plan §2](../../../proposals/roku_metrics_app_plan.md#2-why-this-is-a-port-not-a-copy)).

What it does today:
- **TD-608:** the title and the clock.
- **TD-610:** polls one session's metrics the way the Tizen app does. It shows the connection status, the session badge, a
  few headline values (loss, epoch, sample, validation loss or SIGReg loss, learning rate, gradient norm, throughput), each
  coloured by the Tizen bands, and the poll footer.
- **Until the session picker (TD-612):** it watches the stored session, or the first session that is training.

The cards, Settings, the chart, the gauges and the sample-quality views come with TD-611 to TD-614. All of the rules live
in `source/logic/` as pure BrightScript (no SceneGraph calls), so the off-device tests run them; the components only wire
them to nodes, timers and the network.

---

## 2. Startup (`manifest`, `source/main.brs`)

**`manifest`:**
- title `ADAI Training Metrics`, version 0.1.0 (`major_version`/`minor_version`/`build_version`);
- the focused channel icons `pkg:/images/icon_focus_fhd.png` (540×405) and `icon_focus_hd.png` (290×218);
- the splash `splash_fhd.png` (1920×1080) on `#0D1117` for at least 1000 ms;
- `ui_resolutions=fhd`, so every coordinate in the components is in a 1920×1080 space.

The images use the Tizen app's colours. `tools/make_images.py` draws them with Pillow and the DejaVu fonts; they are
committed, so it only runs to change them, and it isn't packaged.

**`Main()`** creates an `roSGScreen` with a message port, creates the `MainScene` scene, shows it, and waits on the port
until an `roSGScreenEvent` reports the screen closed, then returns, which ends the app.

---

## 3. The rules (`source/logic/`)

### `clock.brs`

`clockText(h, m, s)` returns `HH:MM:SS`, each part through `pad2()`, the Tizen app's `clockText()`. **Tested** by the shared
`clock_text.json` fixture.

### `format.brs`

The Tizen app's number formatting, which BrightScript lacks:
- **`toFixed(v, d)`** is JavaScript's `toFixed`: a negative that rounds to zero keeps its sign (`-0.00`), and half rounds
  away from zero.
- **`toExponential(v, d)`** gives `4.560e-5`, `1.234e+5` and `0.000e+0`.

On top of them:
- **`fmt(val, decimals = 4)`:** a number to that many decimals, a boolean as `true`/`false`, a numeric string as is, anything
  else the dash (`dash()`, U+2014).
- **`fmtInt()`:** rounds half up, as `Math.round`, and adds thousands separators.
- **`fmtTime()`:** `1h 02m 05s`, `02m 05s` or `45s`; a negative or no value is the dash.
- **`fmtLR()`:** scientific notation below 1e-4, else up to seven decimals with trailing zeros removed.
- **`isNum()`:** tells numbers of every BrightScript type from everything else.

**Tested** against the Tizen functions by the shared fixtures `fmt.json`, `fmt_int.json`, `fmt_time.json` and `fmt_lr.json`,
41 cases. **Limit:** `toFixed()` rounds through a 32-bit integer. A value whose scaled form passes 2^31 is shown with
BrightScript's own `toStr()`, not JavaScript's digits; for example 3.4e38, the server's "no best validation loss yet".

### `settings.brs`

The Tizen app's settings, with its keys and defaults (TizenMetricsApp.md §2), kept in a registry section rather than
`localStorage`.

- **`settingsDefaults()`:** `{host: "192.168.1.16", port: "8081", poll: 0, chart: "epochs", sessionKey: ""}`.
- **`loadSettings(section)`:** reads `adai_host`, `adai_port`, `adai_poll`, `adai_chart` and `adai_session_key`.
  - An empty host or port keeps the default.
  - The poll setting goes through `parsePollSetting()`: 1000, 2000, 5000 or 10000, anything else 0 for Auto (TD-598).
  - Only `samples` changes the chart mode.
- **`saveSettings(section, s)`:** writes all five keys and flushes.
- **`apiBase()`** gives `http://host:port`, and **`sessionRoute(key, route)`** gives `/api/sessions/<key><route>`.
- On the TV, `section` is `roRegistrySection("adai")`.

**Tested** with a stand-in section (`settings_test.brs`), and `parsePollSetting()` by its shared fixture.

### `display.brs`

What the dashboard shows: strings and colour levels, never nodes.

**Held to the Tizen helpers by the shared fixtures:**
- `isLejepaSession()`: a predictor loss >= 0, or a `lejepa-` key;
- `lejepaDisplay()`;
- `advancedText()`;
- `gateSummary()`.

**Colour levels** (`"good"`, `"warn"`, `"error"`, or `""` for none):
- `rangeLevel(v, warn, err)`: lower is better;
- `genQualLevel()`: >= 30, >= 10;
- `lrLevel()`: 1e-5 to 1e-3 good, up to 1e-2 amber;
- `entropyLevel()`: >= 0.5, >= 0.1;
- `paddingLevel()`: >= 0.85, >= 0.60;
- `clipThresholdLevel()`: 0.3–4, then up to 8;
- `clipSpikesLevel()`: 0, then up to 5.

`levelColor()` maps a level to the Tizen palette: `0x3FB950FF`, `0xD29922FF`, `0xF85149FF`, or `0xE6EDF3FF` for none.

**`cardsDisplay(current, lejepaData, isLejepa, sessionKey)`** gives every card's `{text, level}` for one poll, as
`applyMetrics()` sets them on Tizen (TizenMetricsApp.md §4):
- samples, epochs and their percentages, the latter for the progress bars;
- ETA and elapsed time, and throughput;
- loss (`TRAINING LOSS` coloured at 2/4, or `PREDICTOR LOSS` uncoloured), running loss and best epoch;
- validation loss (2.5/5), best and running;
- the five LeJEPA values;
- learning rate, perplexity (50/500) and gradient norm (1/10);
- validation perplexity (only when > 0) and accuracy (only when >= 0);
- gradient variance, compute ratio and weight update ratio;
- saturation, attention entropy, gates and padding efficiency;
- adaptive clip threshold and spikes;
- generation quality (`ENABLED`/`DISABLED`, then the four scores, or dashes);
- the session totals;
- the badge: `<key>  ACTIVE`/`IDLE`, or `SESSION <id>` with no key.

**One deliberate difference from Tizen:** a dash is never coloured. Tizen colours a missing activation saturation green.

**Tested** with the recorded chatbot and LeJEPA sessions and an empty response (`display_test.brs`).

### `polling.brs`

The poller: the Tizen polling rules (TizenMetricsApp.md §3; TD-598, TD-599) on a plain object.

**The interval:**
- **`newPoller(pollSetting)`:** starts at 2 s under Auto, else at the fixed interval.
- **`nextPollDelay()`:** the interval, or at least 5 s after `maxRetry` (10) failures in a row.
- **`adaptPollInterval(p, sps)`:** Auto only; `round(1000 / sps)` clamped to 200–5000 ms, taken when it is more than 10% away
  from the interval in use.
- **`pollLabel()`:** `Polling: 2.00s  (0.50 polls/s, auto)`.

**The poll cycle:**
- **`beginPoll(p, settings, key, now)`:** returns the request, `{generation, base, key, mode, sqLast, now}`. It returns
  invalid with no session or with a poll already in flight, so polls run one at a time.
- **`finishPoll(p, result)`** reads a result:
  - an older generation is `{stale: true}` and changes nothing;
  - otherwise the in-flight flag clears, and the result's sample-quality fetch record is kept even from a failed poll (Tizen
    sets it before fetching);
  - a success resets the retry count, adapts the interval to the reported `samples_per_second`, and returns `connected`,
    `Connected` and the next delay;
  - a 404 returns `lost`, `Session lost` and delay −1, without counting a retry;
  - any other failure counts a retry: `connecting`, `Reconnecting (N)`, then from the 10th `disconnected`,
    `Offline — retrying (N)`.
- **`stopPolling()`:** moves the generation on and clears the in-flight flag.
- **`forgetSession()`:** forgets the sample-quality record.

**Helpers:**
- `sampleQualityDue()` (shared fixture);
- `nowMs()`, the wall clock in ms;
- `firstTrainingSession(list)`, the interim choice until TD-612: the first session whose `is_training` is true, else the
  first, else `""`.

**Tested** in `polling_test.brs`.

### `poll_run.brs`

One poll's requests, in Tizen's order and with its failure rules:

| # | Route | When | A failure |
|---|---|---|---|
| 1 | `…/metrics/current` | always | fails the poll (a 404: the session is lost) |
| 2 | `…/epochs` | always | `invalid` |
| 3 | `…/metrics/history?max_records=200` | samples mode | fails the poll (a 404 too) |
| 4 | `…/metrics/lejepa` | LeJEPA session | `invalid` |
| 5 | `…/metrics/sample-quality` | chatbot session, when due | `invalid` (keep what is shown), the attempt still recorded |

How it works:
- **`runPoll(request, fetch)`** returns `{generation, ok, lost, httpStatus, isLejepa, current, epochs, history, lejepa,
  sampleQuality, sqFetched}`.
- **`fetch(url)`** returns `{status, body}`.
- **`fetchJson()`:**
  - treats anything outside 200–299, a status of 0 (a timeout or connection error), or a body that isn't JSON as a failure;
  - a body that isn't JSON prints the interpreter's `ParseJSON` error to the console.
- Unlike Tizen's concurrent `fetch`es, the requests run one after another, inside the Task.

**Tested** with a fake `fetch` serving the recorded responses (`poll_run_test.brs`).

---

## 4. The scene (`components/MainScene.xml`, `MainScene.brs`)

`MainScene` extends `Scene` and loads `MainScene.brs` and `clock`, `format`, `settings`, `display` and `polling` from
`source/logic/`.

**Children:**
- the background (`0x0D1117FF`);
- the title at (96, 56);
- the badge at (96, 128);
- the connection dot (18 px) and its label at (1100–1490, 64–76);
- the clock right-aligned at (1424, 64);
- a status line at (96, 240);
- a `LayoutGroup` of seven summary lines at (96, 320);
- the footer at (96, 1000);
- two `Timer`s: the clock (1 s, repeating) and the next poll (one-shot).

**`init()`** starts the clock, then:
- loads the settings from `roRegistrySection("adai")`;
- makes a poller with the stored poll setting;
- either starts polling the stored session or, with none, calls `chooseSession()`.

**`chooseSession()`** (interim, until TD-612):
1. stops polling and asks `MetricsTask` for the session list;
2. `onSessions()` takes `firstTrainingSession()`;
3. with none, it says so, or that the server can't be reached, sets the dot, and tries again in 5 s on the poll timer;
4. otherwise it stores the key and starts polling.

**The poll loop:**
- **`startPolling()`** stops any poll still on its way, forgets the sample-quality record, points the timer at `poll()` and
  polls at once.
- **`poll()`** asks `beginPoll()` for a request. With one, it starts a new `MetricsTask` and updates the footer.
- **`onPollResult()`** passes the result to `finishPoll()`:
  - drops a stale answer and sets the dot and label;
  - after a lost session, clears the stored key and goes back to `chooseSession()`;
  - after a success, `showSummary()` sets the badge and the seven lines from `cardsDisplay()`, each coloured with
    `levelColor()`;
  - in every case except a lost session, schedules the next poll after `finishPoll()`'s delay.

**Keys.** `onKeyEvent()` returns `false` for every key, so Back on this scene leaves the app, the plan's key map for the
bare dashboard ([plan §5](../../../proposals/roku_metrics_app_plan.md#5-the-remote)). The full key map is TD-611.

---

## 5. HTTP (`components/MetricsTask.xml`, `MetricsTask.brs`)

`roUrlTransfer` can't run on SceneGraph's render thread, so the requests run in a `Task`. Its `request` and `result`
fields are `assocarray`, and it loads `MetricsTask.brs` and `clock`, `format`, `settings`, `display`, `polling` and
`poll_run`. `clock` is there because `format.brs`'s `fmtTime()` needs `pad2()`; `bsc` caught it missing.

**`runTask()`** handles two kinds of request:
- `kind: "sessions"`: reads `GET /api/sessions` and returns `{kind, generation, ok, httpStatus, data}`;
- anything else: returns `runPoll(request, httpGet)`.

**`httpGet(url)`:**
- makes one `roUrlTransfer` with its own port, keeping the body on errors;
- for `https://`, uses Roku's CA bundle (`common:/certs/ca-bundle.crt`), though nothing uses https yet;
- waits 5 s for the `roUrlEvent`, and returns `{status, body}` with a negative (curl) code as 0;
- on a timeout, calls `AsyncCancel()` and returns status 0.

MainScene makes a new Task for each request.

---

## 6. Checked in the simulator (TD-610)

On December 22, 2026, a copy of the app ran in `brs-cli` for 20 s. Its default address pointed at a logging proxy in
front of a throwaway `metrics_api_server`, holding one chatbot session (`sim-chat`); your real server wasn't used.

**What it requested:**
1. `GET /api/sessions` once, then `sim-chat` chosen;
2. `…/metrics/current`, `…/epochs` and `…/metrics/sample-quality` on the first poll;
3. then `…/metrics/current` and `…/epochs` every 2 s.

That is the Tizen app's order, with sample quality not due again within 30 s at the same epoch.

The simulator's ECP doesn't serve `query/sgnodes`, and its ASCII screen only showed rows where the text sits. So what the
labels say has been checked in the tests (`cardsDisplay()`), not on a screen.

---

## 7. Packaging and installing (`deploy.sh`, `roku_target.sh`)

A Roku in developer mode installs an unsigned zip with the `manifest` at its root through a web installer on port 80. Only
one sideloaded app is held; installing another replaces it. All of this is **tested** against a stub `curl` unless noted.

**`roku_target.sh`** sets `ROKU_IP` to `192.168.1.35` (the owner's Roku Plus Series 55R6A5R, Roku OS 16.0.4) unless the
environment already has one. `deploy.sh` sources it.

**`deploy.sh [--no-launch]`** runs under `set -euo pipefail`:
1. **Options:** `--no-launch`, `-h`/`--help` (prints the header); anything else exits 2 before any request.
2. **The password:**
   - `ROKU_DEV_PASSWORD` if set, else the first line of `.roku_dev_password` beside the script, with `\r` and `\n` removed;
   - a password file with any group or other permission bit set is refused: exit 2, with the `chmod 600` to run;
   - with neither, it exits 2 and says where to put one.
3. **Package:**
   - `zip -q -r -X` of `manifest`, `source/`, `components/` and `images/`, with `.DS_Store` excluded;
   - into `$ADAI_ROKU_STAGE_DIR/adai-roku.zip` (default `/tmp/adai-roku-stage`), removing the previous zip first;
   - nothing else in the folder, the password file included, can reach the package. **Tested:** the zip's file list equals
     those four paths' files.
4. **Install:** `curl -sS -m 120 --digest --config - -F mysubmit=Install -F archive=@<zip> -w '\n%{http_code}'
   http://$ROKU_IP/plugin_install`.
   - `user = "rokudev:<password>"` is written to curl's standard input, the password's backslashes and double quotes
     escaped for curl's config syntax.
   - The password never appears in curl's arguments, where other users could see it in the process list, or in the
     output. The variables holding it are unset after the request.
   - **Tested**, including a password with a quote, a backslash and a space.
5. **The reply:**
   - a curl failure (unreachable) exits 1 naming the address;
   - HTTP 401 exits 1 as a refused password;
   - otherwise it takes the installer page's message, the first of `Install Success`, `Identical to previous version…`,
     `Install Failure…` or `…failed…`;
   - only HTTP 200 with `Install Success` or `Identical to previous version` counts as installed; anything else exits 1
     with the message;
   - `Install Success` is confirmed from the owner's TV. The other phrases are Roku's documented ones, not yet seen from
     it.
6. **Launch** (unless `--no-launch`): `POST http://$ROKU_IP:8060/launch/dev`.
   - A 200 or 204 prints `Launched.`.
   - Any other answer explains that the TV's "Control by mobile apps" setting is probably limited and that the app can be
     opened from the Home screen. It still exits 0, since the install worked.
   - The owner's TV reports ECP in `limited` mode and accepted `launch/dev` in it (`Launched.`, December 22, 2026).

---

## 8. Known gaps

| Gap | Where | Tracked |
|---|---|---|
| The poll loop hasn't run on the Roku; the summary lines' text has been checked only in tests | `MainScene.brs` | TD-615 |
| The installer's failure phrases are unconfirmed on the TV | `deploy.sh` | TD-615 |
| The cards, overlays, chart, gauges and sample-quality views; until TD-612 the session is chosen automatically | — | TD-611 to TD-614 |
| `chartSeries`, `clipText`, `latestSampleQuality`, `sampleQualityDisplay` aren't ported yet (pending in the shared fixtures) | `source/logic/` | TD-613, TD-614 |
| `toFixed()` falls back to `toStr()` for values past 2^31 when scaled (e.g. the server's 3.4e38 "no best validation loss") | `format.brs` | — (Tizen shows that sentinel's 39 digits) |
| `deploy.sh` doesn't check that `zip` and `unzip` are installed; `set -e` stops it with the shell's own error if they aren't | `deploy.sh` | — (cosmetic) |

---

## 9. History

- **2026-12-22 — TD-608:** the folder's first files: the manifest, images, `main.brs`, `MainScene`, `logic/clock.brs`,
  `deploy.sh`, `roku_target.sh` and the README.
  - `.gitignore` covers `.roku_dev_password` and any zip under the folder.
  - The file status standard and the reference-doc rule in `CLAUDE.md` cover the folder.
  - Tests first: `roku_deploy_test.sh` failed 38 of 48 checks and `test_roku_app_folder.py` 8 of 9 tests before the files
    existed.
  - While it was being written, the deploy test found a bash quoting bug: an apostrophe inside a `${var:-…}` default in a
    double-quoted string turned the rest of the script into a string. So it stopped after the install without launching
    or printing the result.
- **2026-12-22 — TD-608 closed:** the owner's first install.
  - `deploy.sh` refused the new password file at mode 644, as designed.
  - At 600, it packaged 8 files and printed `Install Success` and `Launched.`.
  - The TV showed the title and clock correctly, and ECP's `limited` mode accepts `launch/dev`.
- **2026-12-22 — TD-609:** off-device tests. `tests/roku/` runs BrightScript test files against `source/logic/` with the
  pinned `brs-cli` and checks the app with the pinned `bsc`; the shared dashboard fixtures hold `clockText()` to the Tizen
  app's clock. Tests first: the runner's self-tests failed 7 of 7, then 2 more for `run_bsc.js`, before either existed.
- **2026-12-22 — TD-610:** settings, formatting, the display rules, the poller, the poll runner, `MetricsTask` and
  MainScene's poll loop.
  - Six shared fixtures gained their Roku helper, and four new ones hold the formatters to Tizen's.
  - Four Roku-only suites were added.
  - The runner gained `--logic`, a dispatch per argument count (for optional parameters) and `fixtureResponse()`.
  - Tests first: every new suite failed before its file existed.
  - The four formatters and the card text matched the Tizen rules on their first run.
  - `bsc` caught `MetricsTask` missing `clock.brs`.
