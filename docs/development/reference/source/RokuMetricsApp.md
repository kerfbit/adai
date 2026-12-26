# `roku-metrics-app` — Source File Reference

- **Files:** [`roku-metrics-app/manifest`](../../../../roku-metrics-app/manifest) (11 lines), [`source/main.brs`](../../../../roku-metrics-app/source/main.brs) (27); `source/logic/` (pure BrightScript): [`clock.brs`](../../../../roku-metrics-app/source/logic/clock.brs) (17), [`format.brs`](../../../../roku-metrics-app/source/logic/format.brs) (210), [`settings.brs`](../../../../roku-metrics-app/source/logic/settings.brs) (62), [`display.brs`](../../../../roku-metrics-app/source/logic/display.brs) (273), [`polling.brs`](../../../../roku-metrics-app/source/logic/polling.brs) (97), [`poll_run.brs`](../../../../roku-metrics-app/source/logic/poll_run.brs) (70), [`dashboard.brs`](../../../../roku-metrics-app/source/logic/dashboard.brs) (265), [`picker.brs`](../../../../roku-metrics-app/source/logic/picker.brs) (81), [`settings_form.brs`](../../../../roku-metrics-app/source/logic/settings_form.brs) (131), [`chart_math.brs`](../../../../roku-metrics-app/source/logic/chart_math.brs) (183), [`gauge_math.brs`](../../../../roku-metrics-app/source/logic/gauge_math.brs) (71), [`sample_quality.brs`](../../../../roku-metrics-app/source/logic/sample_quality.brs) (81), [`awake.brs`](../../../../roku-metrics-app/source/logic/awake.brs) (24); `components/`: [`MainScene.xml`](../../../../roku-metrics-app/components/MainScene.xml) (41), [`MainScene.brs`](../../../../roku-metrics-app/components/MainScene.brs) (362), [`LowestPairsPanel.xml`](../../../../roku-metrics-app/components/LowestPairsPanel.xml) (23), [`LowestPairsPanel.brs`](../../../../roku-metrics-app/components/LowestPairsPanel.brs) (31), [`PairRow.xml`](../../../../roku-metrics-app/components/PairRow.xml) (24), [`PairRow.brs`](../../../../roku-metrics-app/components/PairRow.brs) (34), [`LossChart.xml`](../../../../roku-metrics-app/components/LossChart.xml) (31), [`LossChart.brs`](../../../../roku-metrics-app/components/LossChart.brs) (151), [`Gauge.xml`](../../../../roku-metrics-app/components/Gauge.xml) (29), [`Gauge.brs`](../../../../roku-metrics-app/components/Gauge.brs) (79), [`SessionPicker.xml`](../../../../roku-metrics-app/components/SessionPicker.xml) (33), [`SessionPicker.brs`](../../../../roku-metrics-app/components/SessionPicker.brs) (61), [`SessionRow.xml`](../../../../roku-metrics-app/components/SessionRow.xml) (22), [`SessionRow.brs`](../../../../roku-metrics-app/components/SessionRow.brs) (53), [`SettingsDialog.xml`](../../../../roku-metrics-app/components/SettingsDialog.xml) (26), [`SettingsDialog.brs`](../../../../roku-metrics-app/components/SettingsDialog.brs) (131), [`MetricCard.xml`](../../../../roku-metrics-app/components/MetricCard.xml) (32), [`MetricCard.brs`](../../../../roku-metrics-app/components/MetricCard.brs) (233), [`MetricsTask.xml`](../../../../roku-metrics-app/components/MetricsTask.xml) (19), [`MetricsTask.brs`](../../../../roku-metrics-app/components/MetricsTask.brs) (42); [`images/`](../../../../roku-metrics-app/images/) (three PNGs); packaging and install: [`deploy.sh`](../../../../roku-metrics-app/deploy.sh) (102), [`roku_target.sh`](../../../../roku-metrics-app/roku_target.sh) (3); [`tools/make_images.py`](../../../../roku-metrics-app/tools/make_images.py) (82); checking on the TV (TD-615, TD-619): [`tools/test_server.sh`](../../../../roku-metrics-app/tools/test_server.sh) (216), [`tools/ecp_walk.py`](../../../../roku-metrics-app/tools/ecp_walk.py) (1302), the shared [`tests/fixtures/metrics_dashboard/fixture_sessions.sh`](../../../../tests/fixtures/metrics_dashboard/fixture_sessions.sh), and a screen recorded on the TV in [`tests/fixtures/roku_walk/`](../../../../tests/fixtures/roku_walk/)
- **Built into:** nothing in CMake. It is a Roku SceneGraph app: a zip of `manifest`, `source/`, `components/` and `images/`, installed in developer mode by `deploy.sh` (§7)
- **Status tags:** every `.brs` file `stable`. The 13 `source/logic/` files 1.0.0 (December 23, 2026, after TD-616 and TD-617; each exercised by its own suite or the shared fixtures, in `brs-cli` and as on a Roku), except `format.brs` 1.0.1 (TD-619's fix for a Roku's `Int()`) and `chart_math.brs` 1.1.0 (that fix, then slanted x labels). `main.brs` and the 10 components 1.0.0 since TD-619 closed the same day: the walk checks them on the TV from its screen, and its third run passed every step (`beta` from TD-615's check, `experimental` before). In the file status standard's scope since TD-608: `roku-metrics-app/source/**/*.brs`, `components/*.brs`
- **Tests:** [`tests/scripts/roku_deploy_test.sh`](../../../../tests/scripts/roku_deploy_test.sh) → ctest `ScriptsTests_roku_deploy_test` (15 cases, 48 checks: `deploy.sh` and `roku_target.sh` against a stub `curl`); [`tests/scripts/test_roku_app_folder.py`](../../../../tests/scripts/test_roku_app_folder.py) → ctest `ScriptsTests_roku_app_folder` (17 tests: the manifest, image sizes, components and the scripts they load, the keep-awake loop, the chart's console timing line and the echoed-OK line, the focus guards, and git hygiene); [`tests/scripts/roku_test_server_test.sh`](../../../../tests/scripts/roku_test_server_test.sh) → ctest `ScriptsTests_roku_test_server_test` (16 cases, 48 checks against a real `metrics_api_server`; skipped when none is built); [`tests/scripts/test_roku_walk.py`](../../../../tests/scripts/test_roku_walk.py) → ctest `ScriptsTests_roku_walk` (72 tests against stand-in ECP and metrics servers, the screen ones on a dump recorded on the TV; the expected-screen tests need `brs-cli`); [`tests/scripts/test_check_file_status.py`](../../../../tests/scripts/test_check_file_status.py) covers the `.brs` scope. Off the device ([`tests/roku/`](../../../../tests/roku/), TD-609; ctest when `npm ci` has been run in `tests/roku/`, else skipped), each a BrightScript suite run against the real `source/logic/` with the pinned `brs-cli`: `RokuBrsTests_shared_fixtures` (16: all fifteen helpers in the [shared dashboard fixtures](../../../../tests/fixtures/metrics_dashboard/) the Tizen tests also run, none pending), `RokuBrsTests_settings` (7), `RokuBrsTests_display` (6), `RokuBrsTests_polling` (10), `RokuBrsTests_poll_run` (8), `RokuBrsTests_dashboard` (14), `RokuBrsTests_picker` (6), `RokuBrsTests_settings_form` (8), `RokuBrsTests_chart_math` (8), `RokuBrsTests_gauge` (6), `RokuBrsTests_sample_quality` (4), `RokuBrsTests_awake` (3), and each again as on a Roku (`RokuBrsTests_<suite>_tv`: `run_brs_tests.js --tv`, TD-619, below); `RokuTests_bsc` checks every file with the pinned `bsc`; `RokuTests_runner` (11) tests the runner, `--tv` included. The components are checked by `bsc` and in the simulator, with screenshots (§6), not by a test
- **User guides:** [roku-metrics-app/README.md](../../../../roku-metrics-app/README.md), and [ROKU_INSTALL_GUIDE.md](../../../../roku-metrics-app/ROKU_INSTALL_GUIDE.md) (TD-615; a draft until the check on the TV)
- **Plan:** [roku_metrics_app_plan.md](../../../proposals/roku_metrics_app_plan.md) (TD-608 to TD-615)
- **Server side:** [TrainingMetricsAPI](TrainingMetricsAPI.md); the Tizen app this ports is traced in [TizenMetricsApp.md](TizenMetricsApp.md)
- **Last traced against the code:** 2026-12-22 (TD-608: the first files, installed on the owner's Roku; TD-609: off-device tests; TD-610: settings, polling and the display rules; TD-611: the cards, layouts, focus and key map; TD-612: the session picker and Settings; TD-613: the loss chart and gauges; TD-614: sample quality and the pairs panel; December 23: keeping the screensaver away, then TD-615's walk-through tools and the three fixes their simulator run found, then the first walk on the TV and its two focus fixes, then TD-616/617 and the rules files `stable`; TD-619: the walk reads the screen itself; December 24: TD-620's Tizen note dropped from the walk)

> Code-traced reference. **Checked on a Roku** (December 22, 2026, TD-608): the owner ran `deploy.sh` against the 55R6A5R
> (Roku OS 16.0.4); it installed, launched over ECP, and showed the title and clock correctly. TD-610's poll loop, TD-611's
> screen, TD-612's picker and Settings, TD-613's chart and gauges and TD-614's sample-quality views ran in the `brs-cli` simulator against a throwaway `metrics_api_server`, with
> screenshots (§6). On December 23, 2026 TD-615's walk-through (§7) passed every view on the TV, after the two focus fixes
> it found (§4). The same day TD-619's walk, which reads the TV's screen and checks it, passed all 20 steps on its third
> run, after a Roku `Int()` fix it found (§3).

---

## 1. What this app is

The Roku port of the Tizen training dashboard ([TizenMetricsApp.md](TizenMetricsApp.md)). A Roku has no browser engine,
so it is written in BrightScript with SceneGraph components, not HTML and JavaScript ([plan §2](../../../proposals/roku_metrics_app_plan.md#2-why-this-is-a-port-not-a-copy)).

What it does today:
- **TD-608:** the title and the clock.
- **TD-610:** polls one session's metrics the way the Tizen app does, with the connection status and the poll footer.
- **TD-611:** the Tizen dashboard's header and three columns of cards, in both layouts (chatbot and LeJEPA), fitted to
  1920×1080 with no scrolling. Focus moves between cards with the arrows, and the remote's other keys follow plan §5.
- **TD-612:** the session picker (at startup with no stored session, on Rewind, on OK on Session Totals, and when the
  watched session is lost) and Settings (on `*`), as the Tizen app has them. OK on Sample Quality shows a notice until
  TD-614.

- **TD-613:** the loss chart and the three dial gauges.
- **TD-614:** the Sample Quality card's report and the lowest-scoring pairs panel (OK on the card).

That completes the Tizen dashboard's features. One Roku-only addition, at the owner's request: while the app is open it
keeps the TV's screensaver from starting (§2, `awake.brs`). TD-615 checked it all on the TV (December 23, 2026). All of the rules live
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

**`Main()`** creates an `roSGScreen` with a message port, creates the `MainScene` scene and shows it. It then waits on the
port until an `roSGScreenEvent` reports the screen closed, and returns, which ends the app.

**Keeping the screensaver away.** A dashboard is watched, not used, so the remote sits idle and the Roku's screensaver would
start after its wait, one minute at the shortest.
- `Main()` makes an `roAppManager` and calls `keepScreenAwake()` once at the start.
- It then waits with a timeout of `keepAwakeSeconds() * 1000`, 30 s, rather than forever.
- Each timeout with no message calls `keepScreenAwake()` again, which reports a key press to the TV
  (`UpdateLastKeyPressTime()`), so the idle timer never reaches the screensaver.
- It runs in the main thread, the one that owns the app's lifetime, so it stops when the app closes.

### `awake.brs`

- **`keepAwakeSeconds()`:** 30, at least twice per minute.
- **`keepScreenAwake(appManager)`:** calls `appManager.UpdateLastKeyPressTime()` inside `try`/`catch`. It returns `false`,
  and nothing else happens, with no app manager or one without the call, so a Roku lacking it carries on rather than
  ending the app.

**Tested:** `awake_test.brs` with a stand-in app manager, plus `test_roku_app_folder.py`, which checks that `main.brs` waits
with the timeout and calls it.
- **In the simulator** (`brs-cli`, December 23, 2026), a copy that printed each call reported it at 1, 31 and 61 s.
- **On the TV** (December 23, 2026): on the owner's 55R6A5R, the screensaver no longer starts while the app is open. That
  confirms the call, which Roku's documentation pages, refusing automated fetches, couldn't.
- **Power-off, on the TV** (December 23–24, 2026): left open overnight, the owner's TV did not power off. The keep-awake
  holds off the TV's power-saving switch-off as well as the screensaver, so the TV stays on for as long as the app is open.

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

**Large numbers (TD-616).** `Int()` stops at 2^31 - 1, so the rounding works in doubles:
- **`floorNum(v)`** is the floor of a value of any size: `Int()` below 2^31, otherwise nine digits at a time, with each
  step corrected for the division's rounding.
- **`wholeDigits(n)`** gives a whole number's digits the same way.
- `toFixed()` rounds `x · 10^d + 0.5` down with `floorNum()`, then splits it into whole and fraction parts. `fmtInt()` and
  `fmtTime()` round with `floorNum()` too.
- Before this, a value past 2^31 once scaled (from about 214,748 at four decimals) came out as `250000`, `1.23457e+06` or
  `-250000` (a lost half), and counts stopped at 2,147,483,647.
- From 1e21 `toFixed()` returns `toStr()`, since JavaScript switches to exponent form there too. The server's 3.4e38 "no
  best validation loss yet" never reaches it: `display.brs` shows it as a dash.
- The digits are exact up to 2^53. Past that, a double's chunks may round, where JavaScript prints the exact decimal.

**A Roku's `Int()` (TD-619).** On the owner's TV, `Int()` takes a Float: a Double passes through a 32-bit float first.
That holds every whole number below 2^24 but can round a fraction up to the next one, and above 2^24 it drops the last
digits. TD-616's version, exact in `brs-cli`, showed 250000.5 as 250000.4992, 214749.5 as 214749.5008 and 1234567.875 as
1234567.8752 on the TV, and would have shown a loss of 4321.9873 as 4321.9872 and an odd count past 2^24 one too high
(19,989,975 as 19,989,976). Now:
- **`floorSmall(x)`**, for |x| < 2^23, takes `Int(x)` (at most one off there) and corrects it with exact comparisons;
- **`floorNum(v)`** uses it below 2^23 and splits larger values into millions;
- **`wholeDigits(n)`** gives `Int()` only whole numbers below a million, which a 32-bit float holds exactly, and six
  digits at a time above.

**Tested** against the Tizen functions by the shared fixtures `fmt.json`, `fmt_int.json`, `fmt_time.json` and `fmt_lr.json`,
59 cases, in both runner modes. The 19 TD-616 cases are values a 32-bit float holds exactly, because `ParseJson` gives a
32-bit float for a number with a fraction, in `brs-cli` and on a Roku alike (the walk's precision step, second run).
`--tv` runs them with a Roku's `Int()`. It failed 11 cases before the TD-619 fix, among them the four TD-619 cases (just
past 2^24), and none without `--tv`.

### `settings.brs`

The Tizen app's settings, with its keys and defaults (TizenMetricsApp.md §2), kept in a registry section rather than
`localStorage`.

- **`settingsDefaults()`:** `{host: "192.168.1.16", port: "8081", poll: 0, chart: "epochs", sessionKey: ""}`.
- **`loadSettings(section)`:** reads `adai_host`, `adai_port`, `adai_poll`, `adai_chart` and `adai_session_key`.
  - An empty host keeps the default, and so does a port that `validPort()` refuses (TD-617: older builds saved whatever
    was typed).
  - The poll setting goes through `parsePollSetting()`: 1000, 2000, 5000 or 10000, anything else 0 for Auto (TD-598).
  - Only `samples` changes the chart mode.
- **`saveSettings(section, s)`:** writes all five keys and flushes.
- **`validPort(text)`** (TD-617): one to five digits from 1 to 65535, with no sign, space or point. The caller trims.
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
- loss (`TRAINING LOSS` coloured at 2/4, or `PREDICTOR LOSS` uncoloured), running loss and best epoch (always `0` on a
  LeJEPA session, §8);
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

**Two deliberate differences from Tizen:**
- A dash is never coloured. Tizen colours a missing activation saturation green.
- `gaugeValues` (TD-613) carries the raw loss, perplexity and gradient norm for the gauges.
- The server reports "no best validation loss yet" as FLT_MAX (3.4e38), so best validation loss from 1e15 up is the dash.
  The live server's long decimal form of it overflows to 9.2e18 when parsed, which the simulator showed on screen. Tizen
  shows the raw number.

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
- `nowMs()`, the wall clock in ms.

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

### `dashboard.brs`

The screen's decisions, as data (TD-611):

- **`dashboardColumns()`:** three columns, at x 64 (520 wide), 616 (688) and 1336 (520).
- **`dashboardCards()`:** the cards in `index.html`'s order:
  - left: `epoch`, `sample`, `eta`, `throughput`, `advanced`;
  - middle: `loss`, `validation`, `sigreg`, `chart`;
  - right: `lr`, `perplexity`, `variance`, `gradNorm`, `session`, `genQuality`, `sampleQuality`.
  Each has a height and `only` (`chatbot`, `lejepa` or `""`). There's no Settings card, since Settings has its own key
  (plan §4).
- **`cardLayout(isLejepa)`:** stacks each column's visible cards from y 168 with 16 px gaps, ending at most at 1036.
  - A hidden card sits where its twin is (`cardTwins()`: validation/sigreg, perplexity/variance), so a layout change
    moves nothing else.
  - The LeJEPA layout drops generation and sample quality.
- **`cardContent(id, d)`** gives one card's `{title, hint, value, big, sub, bar, stats, gauge}` from `cardsDisplay()`, with
  `index.html`'s titles and stat labels:
  - the progress cards carry a bar;
  - Advanced Diagnostics has nine stat rows;
  - loss, validation and SIGReg have big values;
  - Session Totals and Sample Quality have `OK ▸` hints;
  - Generation Quality's hint is `ENABLED`/`DISABLED`;
  - Sample Quality has `sub` (the report's label) and a `table`: heads MEAN, P10 and MEDIAN, then Train and Val rows of
    three cells coloured by `genQualLevel()`, from `d.sampleQuality`, which MainScene sets (TD-614);
  - loss, perplexity and gradient norm carry `gauge: {name, value}`. Perplexity (and its LeJEPA twin) is 156 px tall to
    fit its stats under the value, beside the gauge. Session Totals and Generation Quality gave up 10 px each for it.
- **`focusMap(layout)`:** each visible card's up and down within its column, and its left and right to the card in the
  next column whose middle is nearest. An edge is `invalid`.
- **`keepFocus(id, layout)`:** after a layout change, keeps the same card, else its twin, else the nearest in its column;
  the first card when nothing was focused.
- **`keyAction(key, overlay, hasSession)`:** the plan's key map. On the dashboard:
  - Options → `openSettings`, Play → `refresh`, Rewind → `openPicker`, Fast-forward → `toggleChart`;
  - OK → `activate`, the arrows → `move`;
  - Back → `exit`: the scene doesn't handle it, so Roku leaves the app.

  With an overlay open:
  - picker: Back closes it only with a session chosen; Options opens Settings; Play refreshes the list;
  - Settings: Back closes it;
  - the pairs panel: Back closes it, and Options and Rewind open Settings and the picker.

  Everything else is `none`.
- **`activateAction(card)`:** Session Totals → `openPicker`, Sample Quality → `openPairs`.
- **`okEchoed(key, now, closedAt)`** (TD-615): whether an OK is the echo of the OK that just closed the picker or
  Settings, which is when it comes less than `okEchoMs()` (500) after `closedAt`. Any other key, or no `closedAt`
  yet, is not. In the simulator the OK that chose a session went on to the scene too and pressed the focused card;
  with Session Totals focused that reopened the picker, so the new session never loaded.

**Tested** in `dashboard_test.brs`:
- every visible card fits the screen and no two overlap, in both layouts;
- the contents for the recorded chatbot and LeJEPA sessions;
- the focus map, and that every neighbour is visible;
- `keepFocus()`;
- the whole key map;
- `okEchoed()`'s window.

### `chart_math.brs`

The loss chart's maths (TD-613):

- **`chartSeries(mode, epochs, history, lejepa, isLejepa)`** picks what to plot, as Tizen's does. It is held to it by the
  shared `chart_series.json` fixture.
- **`chartGeometry(train, val, labels, emptyText, w, h)`** lays it out as `chart.js` draws it:
  - padding 20 (top), 30 (right), 48 (bottom) and 64 (left);
  - the y range over both series' finite values plus 12%, negatives kept, or 1 when all are equal;
  - six grid lines with their values to three decimals;
  - x labels, at most ten, every `ceil(n / 10)`th point: the series' own labels (samples mode, `E<epoch>:<sample>`) or
    `E1`, `E2`, ...;
  - per series, a point for each finite value at its own x, and straight segments joining consecutive finite points (a
    gap keeps its x position and the line joins across it, as in `chart.js`).
  - Each segment is a start, a length and a rotation, counter-clockwise radians, as `-atan2(dy, dx)`. Coordinates are
    rounded to four decimals, so single-precision noise never reaches the screen. With nothing finite the result is
    `empty`, carrying the series' text, or `No epoch data yet`.
- **Slanted x labels** (December 23, 2026, at the owner's request): the samples view's labels (`E5:2711840` once a run
  passes a million samples) overlapped when flat. A label is taken as 10 px a character (font size 18) plus 10. When
  the longest won't fit between two neighbouring labels with 6 px to spare, `xLabelSlant` is set, `xLabelWidth` is that
  width, and the plot leaves `8 + (width + 22) · sin 45° + 4` px below it (at most 40% of the chart) instead of 48.
  Epoch labels (`E1`, `E2`, …) stay flat. The Tizen app draws its labels flat and has the same overlap.
- **Dropped from Tizen:** the Bézier smoothing and the filled areas, which need per-pixel drawing.
- **Helpers:**
  - `atan2()`: BrightScript has only `Atn()`;
  - `round4()`: through `floorNum()` since TD-619. `Int()` stopped it at 214748.3647 (a diverging run's axis) and,
    on a Roku, cost it a digit past 2^24;
  - `chartSignature(series)`: a JSON string of what is drawn, so an unchanged poll redraws nothing.

**Tested** in `chart_math_test.brs`, with coordinates worked out from the `chart.js` formulas, and `round4()` at sizes
past 2^24 and 2^31 (TD-619), and when labels slant and how much room they take.

### `gauge_math.brs`

The dial gauges' maths (TD-613), as Tizen's `initGauge()` and `updateGauge()`:

- **`gaugeSpec(name)`:**

  | Gauge | Range | Bands at | Ticks |
  |---|---|---|---|
  | `loss` | 0–6 | 2, 4 | 0, 2, 4, 6 |
  | `perplexity` | 0–750 | 50, 500 | 0, 50, 500, 750 |
  | `gradNorm` | 0–20 | 1, 10 | 0, 1, 10, 20 |

- **`gaugeAngle(value, spec)`:** π at the minimum and 0 at the maximum, clamped. No value reads as the minimum, as on
  Tizen.
- **`gaugeDuration(from, to)`:** `|change| / π × 0.9` s, clamped to 0.3–0.8 s. It is 0 for a change under 0.001.
- **`gaugeBands(spec, r, n)`:** n chords of the half circle, left to right, each `{x, y, length, rotation, level}`. The
  level is the band of the chord's middle value (`rangeLevel()`).
- **`gaugeTicks(spec, r)`:** each tick's label place, 20 px outside the dial, and its angle.
  - **A deliberate difference from Tizen:** a label within 0.35 rad of the next tick's is blank. So 0 doesn't overlap 50
    (perplexity) or 1 (gradient norm); Tizen draws both, overlapping.

**Tested** in `gauge_test.brs`.

### `sample_quality.brs`

Per-sample quality (TD-614), as Tizen's §5:

- **Held to the Tizen functions by the shared fixtures:**
  - `latestSampleQuality(data)`: the newest report's source and epoch, that epoch's train and validation reports, and the
    lowest pairs from the validation report, else the train one;
  - `sampleQualityDisplay(sq)`: the label `LOSS · EPOCH 3` (or `NOT REPORTED`), and each mean, p10 and median on 0–100 to one
    decimal with its score, or the dash;
  - `clipText(s, n)`: at most n characters, ending in `…` when cut.
- **`pairsView(sq)`:** the panel's subtitle (`LOSS · epoch 3 · validation split, lowest first`, or `No report yet`) and its
  rows.
  - Each row is `{score, input, target}`: `quality × 100` to one decimal, and `input_text` and `target_text` clipped to 160.
  - The rows keep the report's order, lowest first.
  - With no rows, the message is `No pairs reported yet.`
  - A `Label` never interprets markup, so unlike Tizen's `escapeHtml()`, nothing needs escaping.

**Tested:** the three shared fixtures, and `sample_quality_test.brs` for the card's table and the panel.

### `picker.brs`

The session picker's rules (TD-612), as the Tizen app's `renderSessionList()` and `fetchAndRenderSessions()` have them:

- **`sessionRows(list, activeKey)`:** one row per session in `GET /api/sessions`. Training sessions come first, with the
  server's order kept within each group. Each row is `{key, watching, worldModel, training, status, epoch, lossLabel, loss,
  val}`:
  - `WORLD MODEL` comes from a `lejepa-` key;
  - the status is `TRAINING` or `IDLE`;
  - the epoch is `current / total`, or the dash when `total_epochs` is 0;
  - the loss label is `Pred` for a world model, else `Loss`;
  - the loss and validation loss have four decimals when positive, else the dash.
- **`newPickerState(base)`** and **`pickerRefresh(p, result, activeKey)`:** a refresh returns `{rows, message, subtitle,
  status, label}`.
  - A success replaces the rows. With none, the message is `No sessions available. Waiting for a trainer to connect…`.
  - A failure keeps the last rows, with the dot `disconnected` and `Offline`. Only with no rows does it show `Cannot reach
    <base>. Press * to change the server address.`
- **`pickerFocusRow(rows, key)`:** the row to focus: the given session's, else the first.
- **`sameRowKeys(shown, rows)`** (TD-615): whether a refresh lists the same sessions in the same order as the rows on
  screen. Nothing shown yet counts as different. Then the picker updates the rows in place and leaves the focus alone.
  Rebuilding the list and jumping to the focused key lost a Down pressed during a refresh in the simulator, because
  the list's focus had moved but the key it reports hadn't yet.
- **A deliberate difference from Tizen:** a refresh keeps focus on the session that had it. Tizen moves focus back to the
  first row on every 5-second refresh.

**Tested** with the recorded session list (`picker_test.brs`).

### `settings_form.brs`

The Settings dialog's rules (TD-612), as the Tizen app's `openSettings()`, `saveSettings()`, `closeSettings()` and
`updateUrlPreview()` have them (TD-598, TD-601):

- **`settingsForm(s)`:** a copy to edit, `{host, port, poll, chart, row}`. It opens on the interval chosen (0 for Auto), not
  the one the poller has adapted to.
- **The choices:** `intervalChoices()` (Auto, 1 s, 2 s, 5 s, 10 s) and `chartChoices()` (By Epoch, By Sample).
- **`urlPreview(f)`:** `http://host:port`, with `…` for a blank host and 8081 for a blank port.
- **`settingsFormRows()`:** `host`, `port`, `interval`, `chart`, `save`, `cancel`.
- **`settingsFormKey(f, key)`** handles one key:
  - up and down move between rows;
  - left, right and OK step the interval or chart choice, round the end;
  - OK returns `editHost`/`editPort` on those rows, `save` on Save and `cancel` on Cancel. Save with a port that
    isn't blank and fails `validPort()` returns `none` and moves the focus to Port (TD-617);
  - Back is `cancel`, and anything else `none`.
- **`setFormText(f, action, text)`:** stores what was typed.
- **`settingsPreviewLine(f)`** (TD-617): the dialog's address line, `Address: ` and `urlPreview(f)`, or for a bad port
  `Port must be a number from 1 to 65535`.
- **`applySettingsForm(s, f, p)`** saves:
  - host and port are trimmed, and a blank one falls back to its default; a port `validPort()` refuses keeps the
    old one, though `settingsFormKey()` refuses Save first;
  - the poller follows the interval chosen: a fixed one is used as is, switching to Auto starts from 2 s, and staying on
    Auto keeps the interval it has adapted to;
  - the session key is kept.
- **`afterSettings(action, openedFrom, hasSession)`** says what comes next:
  - with no session, both Save and Cancel go to the picker (TD-601);
  - otherwise Save is `poll`, and Cancel returns to where Settings was opened from (`dashboard` or `picker`).

**Tested** in `settings_form_test.brs`.

---

## 4. The scene (`components/MainScene.xml`, `MainScene.brs`) and the cards (`MetricCard.*`)

`MainScene` extends `Scene` and loads `MainScene.brs` and `clock`, `format`, `settings`, `display`, `polling`,
`dashboard`, `picker` and `settings_form` from `source/logic/`.

**Children:**
- the background;
- `keys`, an empty focusable `Group` that holds the focus on the dashboard (TD-615, below);
- the header: the title (64, 36; bold 40), the session badge (64, 100; bold 24, green while training), the connection dot
  and label (1180–1610, 48–58), and the clock right-aligned at (1556, 44);
- a `cards` group holding one `MetricCard` per card;
- the footer: a notice line on the left and the poll label on the right, at y 1046;
- a `LossChart`, placed inside the chart card by `applyLayout()` (16 px in, 56 px down);
- the overlays, `SessionPicker`, `SettingsDialog` and `LowestPairsPanel`, hidden until opened;
- four `Timer`s: the clock (1 s), the next poll (one-shot), the notice (4 s) and the picker's refresh (5 s, repeating).

Every label gets a named system font (`font:MediumSystemFont` or `font:MediumBoldSystemFont`) and then its own size
(`setFont()`). A `Font` node with a file URI (`font:SystemFontFile`) drew no text in the simulator.

**`init()`:**
- starts the clock and creates the cards;
- `applyLayout(false)`;
- shows empty contents (`cardsDisplay(invalid, …)`, dashes);
- gives the focus to `keys` (`focusDashboard()`);
- loads the settings, makes a poller, and either starts polling the stored session or, with none, opens the picker.

**Focus.** `focusDashboard()` focuses `keys`, which handles no key, so every key bubbles to `MainScene`'s
`onKeyEvent()`. `init()`, `hidePicker()`, `closePairs()` and `onSettingsAction()` all use it. Focusing the scene itself
(`m.top`) is what the code did before, and on the owner's TV it didn't take the focus from a hidden overlay below it
(TD-615, ECP `query/sgnodes`). The picker's hidden `MarkupList` kept it, so it took Up and Down (the dashboard seemed to
miss presses until the list reached its end) and OK (which chose its focused row, switching session). The simulator
moves the focus to the scene, so it never showed this. The folder test `DashboardFocusTests` checks for the holder and
that nothing focuses `m.top`.

**`applyLayout(isLejepa)`** works only on a change: it moves and sizes every card from `cardLayout()`, hides the other
layout's cards, rebuilds the focus map and moves focus with `keepFocus()`. **`showCards(d)`** sets each visible card's
`content` from `cardContent()` and the badge.

**The poll loop** (TD-610):
- `startPolling()`, `poll()`, `runTask()` and `onPollResult()`.
- After a successful poll: `applyLayout(result.isLejepa)`, then `showCards(cardsDisplay(…))`, then the chart's `series`
  from `chartSeries()` (left as it was when there's nothing to plot, as on Tizen).
- **Sample quality (TD-614):**
  - a report fetched this poll replaces `m.sampleQuality` (`latestSampleQuality()`), and none fetched (not due, or failed)
    keeps it;
  - the cards get `d.sampleQuality = sampleQualityDisplay(m.sampleQuality)`;
  - `startPolling()` forgets the report, so a new session starts empty.

**The pairs panel** (TD-614) is `m.overlay = "pairs"`:
- **`openPairs()`**, from OK on the Sample Quality card, shows `pairsView(m.sampleQuality)` and focuses the list, or the
  panel when empty.
- **`closePairs()`**, on Back, returns to the dashboard with the card still focused.
- **Options and Rewind** close it first, then open Settings or the picker.
- A lost session opens the picker. As on Tizen, the stored key stays.

**The picker** (TD-612) is `m.overlay = "picker"`:
- **`openPicker()`:**
  - stops polling and makes a fresh `newPickerState()`;
  - shows `Fetching sessions from …` and `Loading…`, and sets the dot to `Connecting…`;
  - focuses the list, or the picker itself when the list is empty;
  - fetches at once, then every 5 s.
- **`refreshPicker()`:**
  - runs a `kind: "sessions"` `MetricsTask`, one at a time;
  - its result goes through `pickerRefresh()`, dropped if the picker has closed or reopened since (the picker's own
    generation).
  - The focused row is kept through `currentKey` and `focusKey`.
- **OK on a row** sets the picker's `selected`. MainScene records the time (`m.overlayClosedAt`), stores the key,
  closes the picker and starts polling.
- **Back** (only with a session chosen) closes it, and polling restarts.

**Settings** (TD-612) is `m.overlay = "settings"`:
- **`openSettings()`:**
  - remembers where it was opened from (the dashboard or the picker), closing the picker if open;
  - gives the dialog `settingsForm(m.settings)` and focuses it.
- **`onSettingsAction()`:**
  - records the time in `m.overlayClosedAt`, as a picker choice does;
  - on Save, applies `applySettingsForm()` and stores the result;
  - closes the dialog and follows `afterSettings()`: start polling, open the picker, or just return to the dashboard,
    which kept polling meanwhile.
- `notice()` writes the footer's left line for 4 s.

**Keys** (`onKeyEvent()`, on a press) first drop an OK that `okEchoed()` says is the echo of the OK that closed an
overlay, printing `MainScene: swallowed an echoed OK` on the debug console (TD-619: the walk counts them); the rest go through `keyAction()` with the open overlay. Keys an overlay's list takes (the
arrows, OK) never get here; Settings takes every key itself.
- `move` follows the focus map;
- `activate` becomes `activateAction()` of the focused card;
- `close` closes the picker and restarts polling;
- `refresh` refreshes the picker's list when it is open, else polls at once if a session is chosen (an in-flight poll
  makes it a no-op, as on Tizen);
- `toggleChart` flips `epochs`/`samples`, saves it and says so (`Chart: by samples`). The next poll fetches and draws
  the new mode;
- `openSettings` and `openPicker` open them;
- `openPairs` opens the pairs panel;
- `exit` and `none` return `false`, so Back on the dashboard leaves the app.

### `MetricCard`

A `Group` with `content` (`cardContent()`'s result), `w`, `h` and `focused` fields. It draws:
- a 2 px border, `#30363D`, or `#58A6FF` when focused;
- the card background `#161B22`;
- the title (bold 22, `#8B949E`) and a right-aligned hint (20; green for `ENABLED`);
- the value, coloured by `levelColor()`:
  - bold 64 for big cards, 36 when the card also has a sub line or bar, else 44;
  - an `Animation` fades it in from 35% opacity over 0.5 s when its text changes, and only then;
- the sub line (22, or 18 on a card with a table, TD-615: stopped 20 px short of the first column head's text, so a
  long label such as `GENERATION · EPOCH 3` is cut short rather than running into `MEAN`);
- a 6 px progress bar 18 px from the bottom;
- the stats, one label/value row each, reusing their `Label` nodes:
  - below the value (or below the title, with no value), 26 px apart, or 29 px with more than four;
  - in the right half beside a normal value when every label is at most 16 characters and the card has no gauge;
  - 24 px apart for four rows.
- **A table (TD-614)** when the content has one: the column heads at the right of the sub line's row, then one row per
  split, with its label at the left and three cells right-aligned in 100 px columns.
- **A gauge (TD-613)** when the content has one: a `Gauge` child, made once, at the card's right edge.
  - Its radius is 78 in big cards, 50 in cards 150 px or taller, else 44.
  - The value and stats stop 20 px short of it.

### `LowestPairsPanel` and `PairRow`

**`LowestPairsPanel`** has the picker's frame: `LOWEST-SCORING PAIRS`, the subtitle, a message line, a `MarkupList` of
`PairRow`s (1120×148, four on screen) and a hint line. Its `view` field takes `pairsView()`'s result, and focus starts on
the first pair.

**`PairRow`** shows:
- the score (bold 30) at the left;
- `IN` and `OUT` with the input and target, two lines each (`wrap`, `maxLines` 2);
- the picker rows' focus border.

### `LossChart`

A `Group` with `series`, `w` and `h`. On a new series whose `chartSignature()` changed, it redraws:
- the grid (1 px, 6% white) and the y labels, which extend 16 px into the card's margin so `-0.090` fits;
- the x labels and the axes. The labels sit flat and centred under their points, 90 px wide, or, with `xLabelSlant`,
  `xLabelWidth` wide, right-aligned and turned 45° (`rotation` π/4), each hanging down to the left of its point. A
  Label turns about its top-left corner unless `scaleRotateCenter` moves it, and `brs-cli` ignores
  `scaleRotateCenter`, so the corner is placed where the turned label's right end lands under the point (checked in
  `brs-cli` with a session past 2.7 million samples: ten labels, none overlapping);
- the legend (`● Train`/`● Validation`, or `● Predictor`/`● SIGReg`) above the plot at the right;
- each series' segments as 3 px `Rectangle`s rotated about their left middle (blue `#58A6FF`, green `#3FB950`);
- its points as 8 px squares;
- with nothing to plot, the empty text, centred.

Nodes are pooled: each group keeps its children and hides the extra ones, so a redraw doesn't create nodes each poll.

**Timing (TD-615):** `render()` times `draw()` with an `roTimespan` and prints `LossChart: redrew N nodes in M ms` to
the debug console. N counts the grid lines and their labels, the x labels, the two axes and legend labels, and every
segment and point (1 for the empty text). It times setting up the nodes, not the frame they are drawn in.
`ecp_walk.py --console` reads these lines. In the simulator, a samples-mode chart of 200 points a series drew 824
nodes in 300–334 ms, and an epochs chart drew 29 nodes in 5–30 ms.

### `Gauge`

A `Group` with `radius` and `reading` (`{name, value}`). It reports `boxWidth` (2r + 80) and `boxHeight`. It draws:
- the dial once per gauge kind: 48 band chords as 8 px `Rectangle`s at 70% opacity in the band colours, and tick labels
  (16 px);
- a needle `Rectangle` (r − 6 long, 4 px) rotated about the dial's centre, and a hub.

**On each reading**, an `Animation` with a `FloatFieldInterpolator` on `needle.rotation` runs from the needle's current
rotation to `gaugeAngle()` over `gaugeDuration()`. An animation still running is stopped and replaced. The ease is
`inOutCubic`, Roku's nearest built-in to Tizen's smoothstep.

### `SessionPicker` and `SessionRow`

**`SessionPicker`** is a full-screen dim over a 1200×840 panel. It holds the title `SELECT SESSION`, the subtitle, a
message line, a `MarkupList` of `SessionRow`s (1120×96 each, 12 px apart, six on screen) and a hint line for the keys.

Its fields:
- `rows`: `sessionRows()`'s result. Each becomes a `ContentNode` whose `rowData` field holds it. When
  `sameRowKeys()` says the sessions are unchanged, each `rowData` is replaced in place and the list's content and focus
  are left alone (TD-615).
- `message` and `subtitle`.
- `focusKey`: the session to focus after the rows change, through `pickerFocusRow()`.
- `currentKey`: the focused session, updated as focus moves.
- `selected`: set on OK.

The list draws no focus of its own (`drawFocusFeedback="false"`). Keys it doesn't take go on to MainScene.

**`SessionRow`** redraws when its `itemContent` changes, and when that node's `rowData` changes: it observes the
field on the current content node only. It draws a row:
- the key, in blue when watched;
- the badges joined right-aligned, green while training;
- `Epoch …  Loss/Pred …  Val …` below;
- a blue border and a lighter background when focused (`focusPercent` > 0.5).

### `SettingsDialog`

A full-screen dim over a 900×700 panel: `SETTINGS`, then the six rows from `settingsFormRows()`.
- **The rows:**
  - Server and Port with their values;
  - the address line between Port and the poll interval, `settingsPreviewLine()`: grey, or red when it names a bad
    port (TD-617);
  - the interval and chart choices, with the chosen one in brackets;
  - Save and Cancel.
- The focused row has a blue border. A hint line at the bottom gives the keys.
- **Keys:** `onKeyEvent()` takes every key. It runs `settingsFormKey()` on a copy of `form`, stores the copy back, and acts
  on the result:
  - `editHost`/`editPort` open Roku's `StandardKeyboardDialog` (Roku OS 10+; the owner's TV runs 16.0.4) through the
    scene's `dialog` field, holding the current text. OK stores what was typed with `setFormText()`, then the keyboard
    closes and focus returns to the dialog, but only while the dialog is still showing.
  - `save` and `cancel` set `action`.
  - Hidden, `onKeyEvent()` returns false, so it passes every key on. TD-615, on the owner's TV: the hidden dialog still
    had the focus after Settings closed and took every key, so the app looked frozen. The folder test
    `SettingsFocusTests` checks both guards.

---

## 5. HTTP (`components/MetricsTask.xml`, `MetricsTask.brs`)

`roUrlTransfer` can't run on SceneGraph's render thread, so the requests run in a `Task`. Its `request` and `result`
fields are `assocarray`, and it loads `MetricsTask.brs` and `clock`, `format`, `settings`, `display`, `polling` and
`poll_run`. `clock` is there because `format.brs`'s `fmtTime()` needs `pad2()`; `bsc` caught it missing.

**`runTask()`** handles two kinds of request:
- `kind: "sessions"`: reads `GET /api/sessions` for the picker and returns `{kind, generation, ok, httpStatus, data}`;
- anything else: returns `runPoll(request, httpGet)`.

**`httpGet(url)`:**
- makes one `roUrlTransfer` with its own port, keeping the body on errors;
- for `https://`, uses Roku's CA bundle (`common:/certs/ca-bundle.crt`), though nothing uses https yet;
- waits 5 s for the `roUrlEvent`, and returns `{status, body}` with a negative (curl) code as 0;
- on a timeout, calls `AsyncCancel()` and returns status 0.

MainScene makes a new Task for each request.

---

## 6. Checked in the simulator (TD-610 to TD-615)

On December 22, 2026, a copy of the app ran in `brs-cli`. Its default address pointed at a throwaway
`metrics_api_server`; your real server wasn't used.

**TD-610**, through a logging proxy:
- it asked for `GET /api/sessions` once and chose `sim-chat`;
- the first poll read `…/metrics/current`, `…/epochs` and `…/metrics/sample-quality`;
- then `…/metrics/current` and `…/epochs` every 2 s.

**TD-611**, with screenshots (`brs-cli -s`, Ctrl+S sent through a pseudo-terminal) and keys sent over the simulator's
ECP server:
- **A chatbot session** (6 epochs, generation quality on): every card in place, values and colours as the tests expect,
  nothing clipped.
  - The first shots showed three problems, now fixed: sub lines running into the progress bars, the last rows of Session
    Totals and Generation Quality clipped, and best validation loss as `9223372036854775807`.
- **Keys:**
  - Down, Down, Right moved focus from Epoch Progress to Validation Loss;
  - Fast-forward switched the chart to samples, showed the notice, and the next poll fetched the history.
- **A LeJEPA session:** SIGReg Loss and Projection Variance in the chatbot cards' places, PREDICTOR LOSS uncoloured,
  Generation and Sample Quality gone.
  - The variance card's long stat label first overlapped its value, which is why long labels go below.

**TD-612**, against a server with two training sessions, an ended one and the default:
- **At startup** (no stored session), the picker opened: `lejepa-wm` (WORLD MODEL, TRAINING) and `chat-a` (TRAINING)
  first, then `old-run` and `0-default` (IDLE), with dashes for what isn't reported.
- **Down and OK** watched `chat-a`, and the dashboard filled in.
- **In Settings,** `*` opened it, and Down, Down, Right, Right stepped the interval from Auto to 2 s.
- **Back** cancelled, then **Rewind** reopened the picker focused on `chat-a`, marked WATCHING.
- **OK on Server** opened the `StandardKeyboardDialog` holding `127.0.0.1`.

Save, a lost session and typing on the keyboard weren't driven; their rules are tested.

**TD-613:**
- **A chatbot session** with five finished epochs: train and validation lines over the five epochs, six labelled grid
  lines, the legend, and needles in coloured bands. Fast-forward switched to samples mode (x labels `E1:40` …).
- **A LeJEPA session:** predictor against SIGReg loss, with a negative SIGReg value in range.
- **Problems found and fixed:**
  - the perplexity and gradient norm dials' crowded 0 labels;
  - the lowest y label cut to `-0.0…`.

**TD-614**, a chatbot session with loss reports for both splits:
- the card showed `LOSS · EPOCH 2`, the column heads, and the train and validation cells in their band colours;
- Right, Right, then Down five times moved focus to Sample Quality, and OK opened the panel with the validation pairs:
  - lowest first;
  - a `<script>` input shown as text;
  - a 190-character input cut to two lines ending in `…`;
- Back returned to the focused card.
- The first rows let a two-line input crowd the OUT line, so the rows grew from 128 to 148 px.

**TD-615** (December 23, 2026): `ecp_walk.py`'s whole walk, unattended, against `tools/test_server.sh` on this
machine, with a screenshot after each step. The simulator's ECP answers `query/device-info` and `keypress`, but it
reports no `dev` app in front, so the launch step fails there and the last step quits the simulator.
- The chatbot cards matched the expected text the walk printed, line for line.
- Offline showed `Reconnecting (4)`, and the app recovered when the server came back. The dropped `walk-long` opened
  the picker with it gone.
- The pairs panel scrolled eight pairs: the long input was cut short, `<script>` and `<b>` showed as text, and the
  accents were drawn.
- Both LeJEPA layouts showed, with the WORLD MODEL badge.
- **Three problems found and fixed:**
  - the OK that chose a session also pressed the focused card (`okEchoed()`);
  - a picker refresh lost a Down (`sameRowKeys()`);
  - Sample Quality's `GENERATION · EPOCH 3` ran into `MEAN` (the smaller sub line).

The simulator's ECP doesn't serve `query/sgnodes`, so the screenshots are the only check of what the screen shows.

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
     Limited refuses key presses with 403, though (December 23). The walk needs the setting on Permissive.

### Checking on the TV (`tools/test_server.sh`, `tools/ecp_walk.py`, TD-615, TD-619)

[ROKU_INSTALL_GUIDE.md](../../../../roku-metrics-app/ROKU_INSTALL_GUIDE.md) §5 says how to run them. Neither goes into the package.

**`test_server.sh start | stop | end <key> | status`** runs a throwaway `metrics_api_server` for the TV to watch:
- **Where:** `METRICS_API_SERVER`, else the first one built under `build/debug`, `build/portable` or `build/release`.
  Its port is `ADAI_ROKU_WALK_PORT` (default 18081), and its state goes in `ADAI_ROKU_WALK_DIR` (default
  `/tmp/adai-roku-walk-<uid>`, wiped on each start).
- **How it runs:** under `setsid`, so it outlives the script, with its own empty config, no name service, SQLite, and
  staleness at a day so the sessions stay training. Every sample goes into history (`--persist-samples 1`). An ended
  session is dropped after `ADAI_ROKU_WALK_TTL` s (default 20) and sweeps run every `ADAI_ROKU_WALK_SWEEP` s
  (default 5).
- **`start`** stops a running one first. It waits for the server to answer, then pushes six sessions:
  - `walk-chatbot`, `lejepa-walk` and `lejepa-walk-first` through `fixture_sessions.sh`: the same pushes
    `record_responses.sh` records the shared fixtures from, so the off-TV results apply;
  - `walk-long`: 300 samples over three epochs, validation 0.25 above training, and loss quality reports. The
    validation report's eight pairs are a long input, `<script>` and `<b>` text, accents, and five more to scroll;
  - `walk-big` (TD-616): a diverging run with a loss of 250000.5, a gradient norm of 1234567.875, a gradient variance of
    2^32 and two billion samples a pass. The server keeps counts in 32 bits, so a count can't go past 2^31;
  - `walk-precise` (TD-619): a loss of 2.34565, a validation loss of 1.23455 and a gradient norm of 0.98765. The server
    keeps metrics as 32-bit floats and sends six decimals (`std::fixed`), so they arrive as 2.345650, 1.234550 and
    0.987650: text a double rounds up at four decimals (the Tizen app's 2.3457, 1.2346, 0.9877) and a 32-bit float
    down (a Roku's and `brs-cli`'s 2.3456, 1.2345, 0.9876: back as a float, the value is the stored one, just under
    the tie).

  The server's own idle `0-default` is listed too.
- **`status`** prints the address the TV reaches it at (this machine's source address on the route to `ROKU_IP`) and
  the sessions.
- **`end`** posts the session's `end`. **`stop`** kills the pid in the pid file, but only if it is a live
  `metrics_api_server`, with a `SIGKILL` after 5 s.
- **Exit codes:** 0 done; 1 failed, or not running for `status`; 2 a usage error or no binary.
- **Tested** against a real server: the sessions and their recorded values, 200 history records, the pairs,
  `walk-precise`'s six-decimal text, `end` turning into 404, `stop`, a restart, and one server per port.

**`ecp_walk.py`** walks the app over ECP, checks what it shows, and asks you only what the screen's text can't show:
- **ECP:** `Ecp` sends `GET /query/device-info`, `GET /query/active-app`, `POST /launch/dev` and
  `POST /keypress/<key>` (0.6 s apart).
  - `screen()` (TD-619) sends `GET /query/sgnodes/all` (read-only; a TV in developer mode answers it) and
    `parse_screen()` reads the scene's tree: the visible cards in order (`Card`: title, hint, value, sub, the stats as
    label/text pairs, Sample Quality's table texts, and whether its border has the focus colour), the badge, the
    connection label, the status line, the open overlay with its visible text, the picker's rows and focused row, the
    pairs panel's subtitle and rows, and the chart's labels. A hidden node and everything under it is left out, so
    the hidden overlays' rows aren't on the screen. Any other answer reads as no screen.
  - A 403 stops the walk. If the TV's ECP mode is permissive (or enabled) and the app isn't in front, the message says
    so, since an earlier Back may have left the app (`_refused_why()`). Otherwise it names "Control by mobile apps".
  - An unreachable TV also stops it.
- **The picker:** `picker_rows()` mirrors `sessionRows()`'s order. `picker_keys()` presses Up once per row (the list
  doesn't wrap), then Down to the session, then Select. Every pick opens the picker with Rewind first, which does
  nothing when it's already open. With the screen (TD-619), `Context.pick()` first waits for the picker to list the
  server's sessions (a picker just opened after Settings still listed the old server's on the TV), then checks the
  dashboard shows the session, trying once more if not.
- **The steps**, in order (`--list`):
  - `probe`: the device, its OS and its ECP mode;
  - `launch`: checks `dev` is in front;
  - `settings`: you set the test server's address;
  - `bad-port` (TD-617): you type `abc` as the port and check that Save refuses it. After your answer to either,
    `_settings_after()` reads the screen: if Settings is still open it asks you to close it and checks again, and a
    picker naming another server than the test server's fails the step;
  - `picker`: the picker open, its rows the server's sessions (at least six, none twice; the list reuses row nodes,
    so their order in the tree isn't checked);
  - `chatbot`: every card against the expected view (`check_cards()`: the badge, `compare_cards()`, no overlay);
  - `focus`: reads the screen before the five arrows and after each, and `check_focus()` follows `focusMap()` from
    the focused card (an arrow at an edge keeps it); without the expected view, each arrow must move it;
  - `refresh`: still connected after Play, no overlay;
  - `sample-quality`, `session-totals` (on `walk-long`): the cards with the pairs panel open, its subtitle, and its
    drawn rows among the report's (at least four); then the picker open with walk-long focused;
  - `chart-samples`, `chart-epochs`: the status line's `Chart: by samples` or `by epochs` (pressing Fast-forward again
    when the chart was already in that mode); in samples mode, the x labels slanted or flat by the chart's own rule,
    from their text and positions on screen (`Screen.chart_x_labels`, with each label's `rotation`, and
    `chart_x_positions`). walk-long's `E2:3` … `E3:82`, 56.5 px apart, fit flat;
  - `lejepa`, `lejepa-first`: the cards, and for the first epoch the chart's `No epoch data yet`;
  - `big-numbers` (TD-616): `walk-big`'s cards;
  - `precision` (TD-619): `walk-precise`'s Training Loss, Validation Loss and Gradient Norm against the stored float
    each response value stands for, rounded (`precise_expected()`: `js_to_fixed()` of `as_float32()`), which the Tizen
    app shows too since TD-620;
  - `offline`, `recovery`, `evicted`: pick `lejepa-walk-first` (pushed early, so the restarted server has it back
    before the app's next poll; watching the last one pushed, the app got a 404 and opened the picker), run
    `test_server.sh stop`, `start` and `end walk-long`, then check the
    connection label (`Offline…` or `Reconnecting…` with the last values kept; `Connected` on lejepa-walk-first, or
    the picker listing it: the restarted server restores sessions as idle and answers 404 until they're pushed again,
    so a poll in that window finds the session lost and the app opens the picker, as for any lost session), and the
    picker opened without walk-long;
  - `leave`: checks `dev` is no longer in front.

  `probe`, `launch` and `leave` check over ECP; `settings` and `bad-port`, where you type, are asked. The rest are
  checked on the screen, and some then ask what only eyes can see (`Step.eyes`: clipping, the gauges and chart drawn,
  glyphs). Without a screen (no answer to the query) or, for the card steps, without `brs-cli`, a step is asked as
  before TD-619. `--unattended` records asked steps as not checked, a screen pass as passed with the look unchecked,
  and closes Settings itself.
- **Safety:** the three server steps run only when `--server` is on loopback (`test_server.sh`'s). Against any
  other server they are skipped, so the walk never stops a real one.
- **Expected view:** `expected_view()` runs `source/logic/` in the pinned `brs-cli` on the server's current responses,
  through `ParseJson` as the app reads them (a number with a fraction is a Float there and on a Roku):
  `isLejepaSession()`, `cardsDisplay()`, `sampleQualityDisplay(latestSampleQuality())`, `cardLayout()`, then
  `cardContent()` for each visible card, and prints `FormatJson()` of the badge, the cards (their table texts in
  MetricCard's order), `focusMap()` and `pairsView()`. `Context.view()` keeps one per session for the walk, so the
  offline step can compare after the server has gone. `expected_screen()`/`view_lines()` print it for you to read.
  `compare_cards()` leaves out what moves on between the fetch and the screen: Time Remaining, Throughput and Session
  Totals' Total Time.
- **Chart timing and echoed OKs:** `--console` reads the debug console (port 8085) in the background.
  `chart_timing()` summarizes the `LossChart` lines, and `echoed_oks()` counts MainScene's swallowed-OK lines against
  the picker choices the walk made with OK.
- **The report:** names the TV even when `--only` leaves `probe` out (it reads `device-info` itself then), and holds a Markdown table of every step's result, how it was checked (ECP, screen, screen + eyes, eyes, or eyes + screen for a Settings step) and note, the counts, the chart timing and the echoed OKs, written to
  `--report` (default `./roku_walk_report.md`) even when the walk stops part-way.
- **Exit codes:** 0 finished; 1 the TV was unreachable or refused, or the walk was interrupted; 2 a usage error.
- **Tested** with stand-in ECP and metrics servers: the picker keys, refusals, answers, unattended Settings, skipped
  server steps, the partial report, and (with `brs-cli`) the expected text against the shared fixtures. The screen
  parts (TD-619) use a dump recorded on the owner's TV (`tests/fixtures/roku_walk/`), and copies of it with a value
  changed or an overlay shown: the cards, the hidden overlays left out, the comparisons and their notes, the focus
  check, the echoed-OK count, the precision values, and screen steps passing, failing and falling back to asking.

---

## 8. Known gaps

| Gap | Where | Tracked |
|---|---|---|
| A LeJEPA session's Best Epoch (loss card and Session Totals) always shows `0`, as on Tizen: the server sets `best_epoch` only from a validation loss, and a `--objective=lejepa` pass has none ([LeJEPATrainingPass.md](LeJEPATrainingPass.md) §4). 0 means "none recorded", not the first epoch. Left as it is, the owner's decision (December 25, 2026) | `metrics_api_server`, `LeJEPATrainingPass.cpp` | — |
| The installer's failure phrases are Roku's documented ones, not yet seen from a Roku | `deploy.sh` | — |
| A samples-mode chart sets up 824 nodes (two series of 200 points) on every redraw: 119 ms on the owner's TV (300 ms in the simulator), with no visible pause, so it isn't capped | `LossChart.brs` | — |
| The chart has no smoothing or filled area (both need per-pixel drawing) | `LossChart.brs` | — (plan §6) |
| `metrics_api_server` keeps metrics as 32-bit floats and sends six decimals. The Roku's `ParseJson` reads that text back into the float it came from and rounds that; the Tizen app rounded the text, a last digit higher when it ends in 50 (2.345650: 2.3457 on Tizen, 2.3456 here; the stored float is 2.3456499…). The owner's decision (December 23, 2026): the Roku is correct. The Tizen app's `fmt()` rounds the float since December 24, 2026; it hasn't been checked on a Samsung TV | `tizen-metrics-app/js/app.js` | [TD-620](../../guides/TECHNICAL_DEBT.md#td-620-tizen-dashboard-rounds-the-servers-six-decimal-text-not-the-stored-value) |
| `brs-cli` differs from a Roku: its `Int()` is exact, a Roku's takes a Float. The off-TV suites run both ways (`--tv`), but only that difference is imitated; others may exist | `tests/roku/run_brs_tests.js` | — |
| The digits of a number past 2^53 may round, where JavaScript prints the exact decimal (TD-616's fix is exact below 2^53) | `format.brs` | — |
| The Tizen app's Settings also saves a port that isn't a number (TD-617 fixed the Roku's) | `tizen-metrics-app/js/app.js` | [TD-618](../../guides/TECHNICAL_DEBT.md#td-618-tizen-settings-accepts-a-port-that-isnt-a-number) |
| No automated test drives the components off the TV: the folder tests check their structure and `bsc` their code, and the walk (TD-619) checks them on the TV, which takes the owner and the TV | `components/`, `main.brs` | — |
| The slanted x labels have been seen only in `brs-cli`: the TV's walks drew walk-long's flat ones, and the walk has no session with labels long enough to slant | `LossChart.brs` | — |
| The keep-awake also holds off the TV's power-saving switch-off, so a TV left on the app stays on until someone closes it (the owner's choice for a dashboard, December 23, 2026; there is no idle limit) | `awake.brs` | — (ROKU_INSTALL_GUIDE.md §4 says so) |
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
- **2026-12-22 — TD-611:** `dashboard.brs` (the cards, their contents, the two layouts, the focus map, the key map),
  `MetricCard`, and MainScene rebuilt around them.
  - Tests first: `dashboard_test.brs` failed before the file existed, and passed on the first run after.
  - `display_test.brs` gained the best-validation-loss sentinel after the simulator showed it.
  - `bsc` caught `MetricCard` missing `clock.brs`, the same mistake TD-610 made in the Task.
  - The simulator's screenshots found what the tests couldn't: text missing with a file-URI `Font`, overlapping sub lines,
    clipped rows and a long label over its value. All are fixed.
- **2026-12-22 — TD-612:** the session picker (`picker.brs`, `SessionPicker`, `SessionRow`) and Settings
  (`settings_form.brs`, `SettingsDialog` with `StandardKeyboardDialog`).
  - MainScene opens them from their keys, at startup with no session and on a lost session.
  - The interim `chooseSession()` and `firstTrainingSession()` are gone.
  - Tests first: `picker_test.brs` and `settings_form_test.brs` failed before their files existed, and passed on the first
    run after.
  - `bsc` caught a local variable named `poll` in `applySettingsForm()` shadowing MainScene's `poll()` function.
  - The simulator showed the picker, choosing a session, Settings, Rewind back to the picker and the keyboard.
- **2026-12-22 — TD-613:** the loss chart (`chart_math.brs`, `LossChart`) and the gauges (`gauge_math.brs`, `Gauge`, in
  their `MetricCard`s).
  - `chartSeries()` joined the shared fixtures' Roku side.
  - Tests first: `chart_math_test.brs` and `gauge_test.brs` failed before their files existed, as did the dashboard tests'
    new gauge cases.
  - Two test expectations were corrected while it was written: a mistyped chord length, and an end-point check too strict
    for rounded pixels.
  - The plan's statement about gaps was wrong (`chart.js` joins across them); the code follows `chart.js`, and the plan is
    corrected.
  - The simulator found the crowded tick labels (now blanked, a deliberate difference) and the cut negative y label.
- **2026-12-22 — TD-614:** sample quality (`sample_quality.brs`, the card's table in `MetricCard`) and the lowest-scoring
  pairs panel (`LowestPairsPanel`, `PairRow`).
  - All fifteen shared fixtures now run on both apps.
  - Tests first: `sample_quality_test.brs` and the three fixtures' Roku side failed before the file existed.
  - The first recording (TD-609) had pushed pairs as `score`/`input`/`target`, not the trainer's
    `quality`/`input_text`/`target_text`. The server accepted them, and nothing read them until now. `record_responses.sh`
    is fixed and the responses re-recorded, adding a 300-character input for clipping.
  - Re-recording changed the timing fields two TD-611 tests compared against, so those tests now pin them.
- **2026-12-23 — keeping the screensaver away** (the owner's request): `awake.brs`.
  - `main.brs`'s loop waits 30 s at a time and reports a key press to the TV (`roAppManager.UpdateLastKeyPressTime()`,
    guarded by `try`/`catch`).
  - Tests first: `awake_test.brs` and a folder-test check failed before the files changed.
  - The folder test's "every file is loaded" check now also accepts a `source/logic/` file whose functions `main.brs`
    calls, since everything under `source/` is in the main thread's scope.
  - Checked firing every 30 s in the simulator; not yet on the TV.
- **2026-12-23 — keep-awake on the TV:** the owner confirmed the screensaver no longer starts while the app is open.
  Overnight, the TV did not power off either: the keep-awake holds off the power-saving switch-off too.
- **2026-12-23 — TD-615's walk-through tools and a draft install guide:** `tools/test_server.sh`, `tools/ecp_walk.py`,
  `ROKU_INSTALL_GUIDE.md`, and `fixture_sessions.sh`, which now holds the fixture sessions' pushes for both
  `record_responses.sh` and the test server. Re-recording through it changed only timestamps and rates.
  - Tests first: `roku_test_server_test.sh`, `test_roku_walk.py`, a folder-test check for the chart's timing line, and
    `dashboard_test.brs`'s and `picker_test.brs`'s new cases, each failing before its code.
  - The chart prints its redraw time for the debug console.
  - The walk's simulator run found three problems, now fixed: the echoed OK (`okEchoed()`), the lost Down in the picker
    (`sameRowKeys()`, rows updated in place), and Sample Quality's sub line overlapping its column heads.
  - Nothing new has run on the TV yet.
- **2026-12-23 — the first walk on the owner's TV** (Roku OS 16.0.4):
  - ECP in Limited mode refused every key press (403), so the owner set it to Permissive.
  - After Settings, the hidden `SettingsDialog` still had the focus (ECP `query/sgnodes`) and took every key. Fixed: hidden,
    it passes keys on, and the keyboard closing refocuses it only while it is showing.
  - On the second run, Settings, the picker, the chatbot cards (matching the expected text) and Refresh passed. Up and
    Down sometimes missed, and OK on Sample Quality switched to `0-default`. The node tree showed the hidden picker's
    list holding the focus, so it took those keys. Fixed with `focusDashboard()` and the `keys` holder. The walk then
    stopped when Back on the bare dashboard left the app and the next key was refused, and `ecp_walk.py` now explains
    that case.
  - Chart redraws in epochs mode: at most 34 nodes, 8 ms.
  - Tests first: `SettingsFocusTests`, `DashboardFocusTests` and the walk's permissive-refusal case, each failing before
    its fix.  - The rest of the walk, rerun with the fixes (`--only focus,…,leave`): all 12 steps passed. Focus, Refresh, Sample
    Quality and its pairs panel, Session Totals, the chart in both modes, both LeJEPA layouts (their cards matching the
    expected text), offline, recovery, eviction and leaving. With the first run's five passes, every step has passed on
    the TV.
  - Chart redraws on the TV: 10, median 9.5 ms; the samples-mode chart's 824 nodes took 119 ms.
  - That run's report had no TV details, since `--only` skipped `probe`. The report now reads them itself (a walk test
    first).
- **2026-12-23 — TD-615 closed:** with the walk passed on the TV, every `.brs` file goes from `experimental` to `beta`
  (the owner's choice); versions are unchanged. The install guide is no longer a draft.
- **2026-12-23 — TD-616 and TD-617, then the rules files `stable`:**
  - TD-616: `format.brs` rounds in doubles (`floorNum()`, `wholeDigits()`), so values past 2^31 at their decimals keep
    them. 19 shared-fixture cases first; Tizen passed them and the Roku failed 14 before the fix.
  - TD-617: `validPort()`. Save refuses a bad port and goes to it, the address line names the problem, and a stored bad
    port reads as 8081. Four suite tests first, failing before the code.
  - The walk gained `bad-port` and `big-numbers`, and the test server `walk-big`; their tests came first.
  - Then the 13 `source/logic/` files went to `stable` 1.0.0, by the owner's choice. The components and `main.brs` stay
    `beta`.
  - Both new walk steps passed on the TV (55R6A5R, Roku OS 16.0.4), so TD-616 closed. TD-617 closed too, once the owner
    chose to give the Tizen app the same check as TD-618.
- **2026-12-23 — TD-619, the walk reads the screen:**
  - `ecp_walk.py` reads `query/sgnodes/all` after each step and compares the cards, focus, overlays, picker and pairs
    with the app's own logic run off the TV. It asks only what text can't show, plus the two typing steps, and the
    report says how each step was checked. Tests first, on a dump recorded on the owner's TV.
  - The `precision` step and `walk-precise`. Writing it showed that `metrics_api_server` sends 32-bit floats as six
    decimals, so the earlier §8 row overstated the gap: the two apps can differ only in the last digit, for text
    ending in 50.
  - `MainScene.brs` 0.8.0 prints a line when it swallows an echoed OK, and the walk counts them.
- **2026-12-23 — Slanted x labels** (the owner: in samples mode past a million samples the x labels overlapped):
  `chartGeometry()` sets `xLabelSlant` and makes room below the plot, `LossChart` turns the labels 45°, and the walk's
  `chart-samples` step checks them. Tests first in `chart_math_test.brs` and `test_roku_walk.py`. The first `brs-cli`
  screenshot showed the labels rising into the plot, since `brs-cli` ignores `scaleRotateCenter`; they are now placed
  without it. `chart_math.brs` 1.1.0, `LossChart.brs` 0.3.0.
- **2026-12-23 — TD-619's first walk on the TV:** 13 passed, 7 failed.
  - The TV passed the list's OK on to the scene after 8 of 9 picks, so `okEchoed()` is needed there. The precision step
    passed, which I first read as a Roku's `ParseJson` giving a Double; the second run showed that wrong (below).
  - It found a Roku's `Int()` taking a Float (big-numbers showed 250000.4992, where the eye-checked TD-616 step had
    passed). Fixed in `format.brs` (`floorSmall()`) and `chart_math.brs`'s `round4()`, both 1.0.1, tests first in the
    runner's new `--tv` mode and four fixture cases past 2^24; `round4()` also stopped at 2^31 off the TV.
  - The walk's own problems, fixed with tests: the expected view now reads numbers as a Roku does; `offline` and
    `recovery` watch `lejepa-walk-first`; a pick waits for the server's rows and checks it landed; the Settings steps
    check Settings closed on the test server. The runner also resolves a relative `--logic`, which it passed to
    `brs-cli` unresolved.
- **2026-12-23 — TD-619's second walk on the TV:** 17 passed, 3 failed. Every step that had failed for the first walk's
  reasons passed, big-numbers included (250000.5000 on the TV), and the TV passed the list's OK on after 10 of 10 picks.
  - precision failed: 2.3456 where the Tizen app shows 2.3457. A Roku's `ParseJson` gives a Float, as `brs-cli`'s does.
    The first walk's pass came from TD-616's `Int()` rounding 23456.9995 through a float, up to 23457. The runner's
    `--tv` mode and the walk's expected view, which had read numbers as doubles on that evidence, read them as floats
    again. The difference is the server's: it sends a float's value rounded to six decimals, and the Tizen app rounds
    that text, while the Roku rounds the float it came from (§8). The owner decided the Roku is correct: the step now
    expects the stored float's digits (`precise_expected()`, with `tizen_shows()` printing the Tizen app's), and
    TD-620 brings the Tizen app in line.
  - chart-samples failed on the walk's own rule: it wanted walk-long's labels slanted, but `E2:3` … `E3:82` fit flat.
    It now applies the chart's rule to what is on screen.
  - recovery failed again with the picker open: the restarted server restores sessions as idle and answers 404 until
    they are pushed again, so the app rightly found the session lost. The step accepts the picker listing it.
- **2026-12-23 — TD-619's third walk, and every file `stable`:** all 20 steps passed, the precision step expecting the
  stored value's digits by the owner's decision (TD-620 brings the Tizen app in line). Then, by the owner's choice,
  `main.brs` and the 10 components went to `stable` 1.0.0, and TD-619 closed. The slanted x labels, added that day, have
  been seen only in `brs-cli` (§8).
- **2026-12-24 — TD-620's code:** the Tizen app's `fmt()` rounds a fraction as a 32-bit float, as this app does, and four
  shared `fmt.json` cases hold both apps to it (this app passed them already, in both test modes). The walk no longer
  prints the Tizen app's digits (`tizen_shows()` removed). The check on a Samsung TV is left.
