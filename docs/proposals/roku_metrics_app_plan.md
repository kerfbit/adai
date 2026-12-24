# Roku TV Metrics Dashboard (`roku-metrics-app/`)

**Status:** Implemented. Proposed December 22, 2026; TD-608 to TD-614 done the same day, and TD-615, the check on the owner's
Roku, on December 23, 2026: every step of the walk passed there, the install guide is final, and since TD-619 (the same day, a walk that checks the screen itself) every file is `stable`.
Implementation was tracked as TD-608 to TD-615, now in
[TECHNICAL_DEBT_RESOLVED.md](../development/archive/TECHNICAL_DEBT_RESOLVED.md).
**Source app:** [`tizen-metrics-app/`](../../tizen-metrics-app/), traced in
[TizenMetricsApp.md](../development/reference/source/TizenMetricsApp.md).

## 1. Goal

Run the training dashboard that the Samsung TV has today on a Roku TV, too. The Roku app should show the same thing as the
Tizen one: a read-only 1920×1080 view of one `metrics_api_server` session, driven by the remote, polling the same
session-scoped routes. It has the same cards, the same two layouts (chatbot and LeJEPA), the session picker, Settings, the
loss chart, the gauges and the per-sample quality views. It lives in a new top-level folder, `roku-metrics-app/`, beside
`tizen-metrics-app/`. The Tizen app is left unchanged.

## 2. Why this is a port, not a copy

A Roku can't run the Tizen app's files. Roku apps have no browser engine, so there is no HTML, CSS, JavaScript, DOM or
canvas. A Roku app is written in **BrightScript**, with screens built from **SceneGraph** XML components. So "duplicate"
here means a rewrite: the same behaviour and the same tests of that behaviour, in Roku's language. None of the Tizen files
can be reused as they are.

| Concern | Tizen app | Roku app |
|---|---|---|
| Language | JavaScript (ES5-ish IIFEs) | BrightScript (`.brs`) |
| UI | `index.html` + `css/style.css`, DOM updates | SceneGraph components (`components/*.xml`), node fields |
| Charts and gauges | `<canvas>` 2D drawing (`chart.js`, `initGauge()`) | No canvas: line segments are `Rectangle` nodes rotated about one end, points and needles are nodes too (§6) |
| HTTP | `fetch` with CORS, `AbortController` | `roUrlTransfer` inside a `Task` node (it can't run on the render thread); no CORS, since it isn't a browser |
| JSON | `JSON.parse` | `ParseJson()` |
| Stored settings | `localStorage` | `roRegistrySection` |
| Timers | `setTimeout`, `requestAnimationFrame` | `Timer` nodes, `Animation`/`FloatFieldInterpolator` |
| Text injection risk | Real: `innerHTML`, hence `escapeHtml()` (TD-153) | None: a `Label` shows text as text, so there is nothing to escape |
| Focus | `navigation.js`'s nearest-neighbour search | SceneGraph focus (`setFocus`, `onKeyEvent`); the plan keeps a small grid map instead of a geometric search (§5) |
| Remote | Colour keys, Info, media keys, Exit | **No colour keys.** Back, Home (not given to the app), arrows, OK, Replay, Options (`*`), Rewind, Play/Pause, Fast-forward. Some remotes have no Replay |
| Packaging | Signed `.wgt` (author + Samsung distributor signature, DUID-bound) | A plain `.zip` with a `manifest` at its root. In developer mode it installs unsigned |
| Install | `sdb` + `tizen` CLI, Samsung extension's permit-to-install | The TV's own developer web installer (`http://<roku>/plugin_install`, HTTP digest auth, user `rokudev`); launched over ECP (`POST http://<roku>:8060/launch/dev`) |
| Debug output | Web Inspector (when available) | BrightScript debug console, `telnet <roku> 8085` |

The server needs no change. Roku requests aren't cross-origin, so `METRICS_API_CORS_ALLOWED_ORIGINS` (TD-526) doesn't
apply to them.

## 3. Folder layout

```
roku-metrics-app/
  manifest                    title, version, icons, splash, ui_resolutions=fhd
  source/
    main.brs                  creates the screen and MainScene, runs the event loop
    logic/                    pure BrightScript, no SceneGraph: everything the tests run off the device (§7)
      settings.brs            defaults, parsePollSetting, apiBase
      polling.brs             nextPollDelay, adaptPollInterval, sampleQualityDue
      display.brs             isLejepaSession, lejepaDisplay, advancedText, gateSummary, colour bands, number formats
      sample_quality.brs      latestSampleQuality, sampleQualityDisplay, clipText
      chart_math.brs          chartSeries, the y range, grid, x labels, point positions, segment length and angle
  components/
    MainScene.xml/.brs        layout, key handling, overlays, state
    MetricsTask.xml/.brs      the HTTP Task: one request batch per poll, the generation counter, timeouts
    LossChart.xml/.brs        the chart, drawn from chart_math's output
    Gauge.xml/.brs            the dial, its bands and needle animation
    MetricCard.xml/.brs       one card: label, value, sub-values, colour, the change flash
    SessionPicker.xml/.brs    the session list overlay
    SettingsDialog.xml/.brs   host, port, interval, chart mode
    LowestPairsPanel.xml/.brs the lowest-scoring pairs overlay
  images/                     icon_focus_fhd.png (540×405), splash_fhd.jpg (1920×1080), gauge dial art if used
  deploy.sh                   zip the folder and install it on the Roku in developer mode, then launch it (§8)
  roku_target.sh              the Roku's address (ROKU_IP), as tv_target.sh is for the Samsung TV
  README.md                   what it is, how to install it, the key map
  ROKU_INSTALL_GUIDE.md       developer mode, the installer, troubleshooting
tests/roku/                   the off-device tests (§7)
tests/fixtures/metrics_dashboard/   server responses and expected display values, shared with tests/tizen (§7)
```

## 4. Feature parity

Every row is in the Tizen app today ([TizenMetricsApp.md](../development/reference/source/TizenMetricsApp.md) §1–§7). The
last column says which TD builds it.

| Feature | Tizen behaviour to match | Roku notes | TD |
|---|---|---|---|
| Settings storage | host `192.168.1.16`, port `8081`, poll Auto/1/2/5/10 s (`0` = Auto, anything else reads as Auto), chart mode, session key | `roRegistrySection("adai")`, same keys and defaults | TD-610 |
| Polling | `…/metrics/current` always; `…/epochs`; `…/metrics/history?max_records=200` in samples mode; `…/metrics/lejepa` for LeJEPA; `…/metrics/sample-quality` when due | One `MetricsTask` run per poll, requests one after another in the Task, the same failure rules (#1 and #3 fail the poll, the rest are `invalid`) | TD-610 |
| One poll at a time, generation counter | A poll asked for during one returns; a stale generation's answer is dropped | The Task carries the generation it was started for; MainScene ignores a result for an older one | TD-610 |
| Timeouts, 404, offline | 5 s per request; a 404 reopens the picker; after 10 failures `Offline — retrying (N)` and at least 5 s between polls | `roUrlTransfer.AsyncGetToString()` with a 5 s wait on the port, then `AsyncCancel()` | TD-610 |
| Auto interval | `1000 / sps` ms, clamped 200–5000, changed when off by more than 10%, starting at 2 s; the footer shows the delay | Same | TD-610 |
| Layouts | chatbot vs. LeJEPA (`current_predictor_loss >= 0` or a key starting `lejepa-`); `chatbot-only`/`lejepa-only` cards; `PREDICTOR LOSS` | Cards' `visible` fields; focus skips hidden cards | TD-611 |
| Cards and colours | the left, middle and right columns and their colour bands; `—` rules; `DISABLED` generation quality; text flashes when it changes | Same values from `logic/display.brs`; the flash is a short colour `Animation` | TD-611 |
| Header | session badge `ACTIVE`/`IDLE`, connection dot and label, clock | Same | TD-611 |
| Session picker | `GET /api/sessions`, training first, `WATCHING`, `WORLD MODEL`, refreshed every 5 s, the last list kept on a failed refresh | A `MarkupList` or `LabelList` | TD-612 |
| Settings | host and port typed in, interval and chart mode toggles, Save reconnects, Cancel/Back returns to the picker when no session is selected | Host and port through a `StandardKeyboardDialog` (or `KeyboardDialog` on older firmware) | TD-612 |
| Loss chart | `chartSeries()`'s modes and legends, 12% padding, five grid lines to three decimals, at most ten x labels, gaps for non-finite values, a lone point drawn, empty-state text | No Bézier smoothing or area fill: straight segments and point markers (§6) | TD-613 |
| Gauges | loss 0–6 (bands at 2, 4), perplexity 0–750 (50, 500), gradient norm 0–20 (1, 10), the needle eased over 300–800 ms | Band arcs as a pre-drawn dial image or segment rings; the needle is a rotated `Rectangle` animated with a `FloatFieldInterpolator` | TD-613 |
| Sample quality | the card's label and train/validation mean, p10, median on 0–100; refetched on the first poll, an epoch change or after 30 s | Same | TD-614 |
| Lowest-scoring pairs | OK on the card opens a panel; validation pairs, else train; input and target cut to 160 characters, two lines | Two-line `Label`s with `wrap` and `maxLines`; no escaping needed | TD-614 |

**Left out on purpose:** the Tizen app's Exit key (Roku's Home leaves an app; the app never sees it) and the HTTPS option
the Tizen app doesn't have either. Using the Cloudflare tunnel (`metrics.kerfbit.dev`) would need an Access service token
on the TV; that is a separate decision, not part of this plan (§10).

**Fitting the screen.** On the Tizen app the right column is taller than 1080 px, and focus scrolls `#main`. SceneGraph has
no page scroll, so the Roku layout must fit 1080 px or scroll the column itself. The plan is to fit: Advanced Diagnostics and
Session Totals become shorter cards, and the right column's Settings card goes, since Settings has its own key (§5).

## 5. The remote

Roku remotes have no colour keys, so the Tizen app's Blue, Green and Yellow need new keys. Every Roku remote has Back, the
arrows, OK, Options (`*`), Rewind, Play/Pause and Fast-forward; Replay is missing on some.

| Action | Tizen key | Roku key |
|---|---|---|
| Open Settings | Blue, or OK on the Settings card | Options (`*`) |
| Refresh now (the picker's list, or one poll) | Green | Play/Pause |
| Open the session picker | Yellow, or OK on the Session card | Rewind, or OK on the Session card |
| Toggle chart mode (epochs/samples) | (Settings only) | Fast-forward (it also saves the mode, as Settings does) |
| Lowest-scoring pairs | OK on the Sample Quality card | Same |
| Close an overlay | Back | Back, as on Tizen: the pairs panel, then Settings, then the picker when a session is selected |
| Leave the app | Exit | Back on the dashboard with no overlay open. This is how Roku apps exit; the plan asks for no confirmation (owner decision 4) |

**Focus.** The cards sit in a fixed grid (three columns), so MainScene keeps a small map: for each card, its neighbour to
the left, right, up and down, recomputed when the layout changes and hidden cards drop out. This replaces
`navigation.js`'s geometric search, which needed measured element rectangles that SceneGraph doesn't give the same way.
The map is pure logic (`logic/` or MainScene's own helper) and is tested off the device.

## 6. Drawing the chart and the gauges

SceneGraph has `Rectangle`, `Poster` (images), `Label` and `Group`, but nothing that draws a line between two points or a
curve. The chart is built from what there is:

- **Line segments:** a `Rectangle` 3 px high, as long as the distance between two points, placed at the first point and
  rotated by `atan2(dy, dx)` about its left end. `logic/chart_math.brs` turns the series into a list of
  `{x, y, length, angle}`; `LossChart.brs` only reuses or creates nodes to match. Reusing nodes keeps a redraw from
  allocating hundreds of nodes every poll.
- **Points:** small square `Rectangle`s, or a round `Poster`.
- **Grid and labels:** `Rectangle` lines and `Label`s, as in `chart.js`.
- **Gaps:** a non-finite value is skipped and keeps its x position, and the line joins the points either side of it,
  as `chart.js` does. (This plan first said a gap ends the line; TD-613 found `chart.js` joins across it.)
- **Dropped:** the Bézier smoothing and the filled area under each line. Either needs per-pixel drawing. A Roku can draw
  pixels into an `roBitmap`, but SceneGraph screens can't show an `roBitmap` directly, so this plan doesn't use one. If the
  owner wants the filled area, it can be revisited on the device as its own item.
- **Gauges:** the band arcs as a dial image (one per gauge, made once, kept in `images/`) or as rings of short rotated
  segments, and the needle as a rotated `Rectangle`, eased with a `FloatFieldInterpolator` over 300–800 ms.

A redraw happens only when the series changed (the Tizen app's `setText()` has the same rule). A 200-point samples chart is
at most about 400 nodes (segments and points) a series, about 800 with both; a low-end Roku should be checked for that on
the device (TD-615; 824 nodes took 300 ms in the simulator).

## 7. Testing

The Tizen app's behaviour is pinned by 101 Node tests (`tests/tizen/`). The Roku app should be pinned as closely, without
needing a Roku for most of it. Three layers:

1. **Pure logic off the device.** Everything that decides *what* to show is in `source/logic/`, plain BrightScript with no
   SceneGraph calls, so an off-device BrightScript interpreter can run it. The candidate was `brs-engine` (an npm package:
   a BrightScript interpreter); since its v1.9 the Node command line ships separately as `brs-node`, from the same
   project, which is what TD-609 uses (`brs-cli`, owner-approved December 22, 2026). The tests in `tests/roku/` load the real `logic/*.brs` files and check them, as
   `tests/tizen/` runs the real `app.js`.
2. **Shared fixtures.** `tests/fixtures/metrics_dashboard/` holds recorded server responses (a chatbot session, a LeJEPA
   session in its first epoch and later, sample-quality reports with `null` statistics, a session list) and what each
   display helper must produce for them. The Tizen tests and the Roku tests both run against these fixtures. That way the
   two apps can't drift apart without a test failing, and a change to one app's display rules shows up as a fixture change
   the other app must follow.
3. **Syntax and component checks.** BrighterScript's compiler (`bsc`, npm `brighterscript`) checks every `.brs` and `.xml`
   file for syntax and undefined names, including the SceneGraph components the interpreter can't run.

**The npm question (owner decision 1; decided December 22, 2026: allowed, as recommended).** The Tizen tests deliberately use no npm packages (TD-049: Node's built-in
`node:test` only). Layers 1 and 3 need two npm packages. The recommended rule: allow them for this folder only, pinned by
exact version in `tests/roku/package.json` with its lock file, installed by hand (`npm ci` in `tests/roku/`, into an
ignored `node_modules/`), and run by ctest only when they are installed, as the Tizen tests run only when `node` is found.
The fixture checks for the Tizen side still use no packages. The alternative, with no npm at all, is to test the logic only
on a Roku with Rooibos (a BrightScript test framework that runs inside the app), which needs the device for every run.

4. **On the device.** What only a Roku can show: drawing, focus, the keyboard dialog, timing, a real `metrics_api_server`
   over the LAN. TD-615 does this walk-through, scripted over ECP where it can be (keypresses and `query/active-app`), and
   records what was checked, as TD-559's browser check is recorded.

## 8. Packaging, install and secrets

**Developer mode.** On the Roku: Home three times, Up twice, Right, Left, Right, Left, Right. The TV shows its IP address,
asks for the developer password to set and restarts. The installer then answers at `http://<roku>/` (port 80).

**`deploy.sh`** will:
1. zip `manifest`, `source/`, `components/` and `images/` into a staging directory (`ADAI_ROKU_STAGE_DIR`, default under
   `/tmp`, overridable for tests as `deploy.sh`'s is since TD-607);
2. upload it to `http://$ROKU_IP/plugin_install` with digest auth as `rokudev`
   (`curl --digest --user rokudev:… -F mysubmit=Install -F archive=@…`) and check the reply for success;
3. launch it over ECP (`POST http://$ROKU_IP:8060/launch/dev`) unless given `--no-launch`.

**The developer password is a secret.** TD-602 to TD-606 were a long clean-up of signing secrets in tracked files. This app
must not start one. `deploy.sh` reads the password from `ROKU_DEV_PASSWORD` or from an ignored file,
`roku-metrics-app/.roku_dev_password` (mode 600), and never prints it or puts it on a command line that other users could
see: it hands it to `curl` through a config file on standard input, not `--user` in `argv`. `.gitignore` covers the password
file and the built zip, and a test like `test_tizen_app_folder.py` checks that neither is tracked and both are ignored.

**Only one sideloaded app at a time.** A Roku holds one developer app. Installing another one replaces this one; the README
says so.

**No signing for now.** A Roku signs a package only for the Channel Store or a beta channel (a key made on the device with
`genkey` over telnet port 8080). Sideloading needs none. If the owner wants a beta channel later (owner decision 3), the key
and its password follow the same rules as the developer password, and that is its own item.

## 9. Documentation and conventions

- **Reference doc:** `docs/development/reference/source/RokuMetricsApp.md`, one doc for the whole folder, as
  [TizenMetricsApp.md](../development/reference/source/TizenMetricsApp.md) is for `tizen-metrics-app/`. `CLAUDE.md`'s
  reference-doc rule gains `roku-metrics-app/` beside `tizen-metrics-app/`.
- **File status tags:** `roku-metrics-app/source/**/*.brs` and `components/*.brs` carry `@adai-status`, `@adai-version`
  and `@adai-reviewed` in a BrightScript comment (`'`). `scripts/check_file_status.py` gains the globs and BrightScript's
  comment marker; new files start at `experimental` 0.1.0.
- **User guides:** `roku-metrics-app/README.md` and `ROKU_INSTALL_GUIDE.md`, written from what was done on the device.
- **Proposals index:** this file is listed in [README.md](README.md).

### Added after the plan: keeping the screen awake

At the owner's request (December 23, 2026), while the app is open it keeps the TV's screensaver from starting. `main.brs`
reports a key press to the TV every 30 seconds (`roAppManager.UpdateLastKeyPressTime()`, `source/logic/awake.brs`). On the
owner's TV the screensaver no longer starts, and left open overnight the TV did not power off: the power-saving switch-off is
held off too, so the TV stays on while the app is open.

## 10. Owner decisions

1. **Test tooling (TD-609):** allow two pinned npm dev packages (`brs-engine`, `brighterscript`) for the Roku tests
   only (recommended), or test the logic on the device only with Rooibos. §7. **Decided December 22, 2026:** allowed, for the
   Roku tests only; the Tizen tests keep using no packages. The same day, with TD-609, the owner also allowed `brs-node`
   (brs-engine's Node half, which bundles the engine) in place of `brs-engine` itself, so the pinned pair is `brs-node`
   and `brighterscript`.
2. **The Roku (blocks TD-608's install and TD-615):** which Roku TV or stick, its OS version and its address for
   `roku_target.sh`; developer mode enabled and its password set by the owner, kept only on this machine. **Given December
   22, 2026:** a Roku Plus Series 55" TV, model 55R6A5R, made October 2023, at `192.168.1.35`. Read from the TV the same day
   (`curl http://192.168.1.35:8060/query/device-info`, after a first try found it asleep): model number G851X, **Roku OS
   16.0.4** (build 853), 1080p UI, on Wi-Fi, **developer mode on** (the installer on port 80 asks for digest auth, as
   expected). ECP's setting is `limited` (the TV's "Control by mobile apps" option): device-info answers in that mode; the first
   install (TD-608, the same day) showed it accepts `launch/dev` from the LAN too; `keypress` is still to be tried (TD-615).
3. **Distribution:** sideloading in developer mode only (recommended for one household TV), or a private beta channel,
   which needs a Roku developer account, a signing key and an item of its own.
4. **The key map in §5**, including Back on the dashboard leaving the app without asking.
5. **Out of scope unless asked:** HTTPS and the Cloudflare tunnel (needs an Access service token stored on the TV), the
   filled chart area (§6), and any write action (the dashboard stays read-only, as on Tizen).

## 11. Implementation order

| # | TD | What | Depends on |
|---|---|---|---|
| 1 | [TD-608](../development/archive/TECHNICAL_DEBT_RESOLVED.md#td-608-roku-metrics-app-skeleton-packaging-and-sideload-install) (done) | Folder, manifest, an empty MainScene, `deploy.sh`, `roku_target.sh`, the password handling and its folder test, README, the reference doc and the conventions (§9) | Decision 2 for the first install |
| 2 | [TD-609](../development/archive/TECHNICAL_DEBT_RESOLVED.md#td-609-off-device-tests-for-the-roku-app-and-shared-dashboard-fixtures) (done) | `tests/roku/`, the shared fixtures, the Tizen tests run against the fixtures, ctest entries | Decision 1 (made) |
| 3 | [TD-610](../development/archive/TECHNICAL_DEBT_RESOLVED.md#td-610-roku-app-settings-polling-and-display-logic) (done) | `logic/*.brs` (settings, polling, display rules) and `MetricsTask`, tests first | 1, 2 |
| 4 | [TD-611](../development/archive/TECHNICAL_DEBT_RESOLVED.md#td-611-roku-dashboard-screen-both-layouts-and-the-remote) (done) | MainScene's layout, the cards, both layouts, the header, the key map and focus map | 3 |
| 5 | [TD-612](../development/archive/TECHNICAL_DEBT_RESOLVED.md#td-612-roku-session-picker-and-settings) (done) | The session picker and Settings | 3, 4 |
| 6 | [TD-613](../development/archive/TECHNICAL_DEBT_RESOLVED.md#td-613-roku-loss-chart-and-gauges) (done) | The loss chart and the gauges | 3, 4 |
| 7 | [TD-614](../development/archive/TECHNICAL_DEBT_RESOLVED.md#td-614-roku-sample-quality-card-and-lowest-scoring-pairs) (done) | The Sample Quality card and the lowest-scoring pairs panel | 3, 4 |
| 8 | [TD-615](../development/archive/TECHNICAL_DEBT_RESOLVED.md#td-615-check-the-roku-app-on-a-roku-and-write-its-install-guide) (done) | The walk-through on a Roku against a real `metrics_api_server`, the install guide, status tags | 1–7, decision 2 |

TD-612, TD-613 and TD-614 touch different components and can be done in any order, or side by side, once TD-611 is in.

## 12. Risks

- **Drawing cost on a low-end Roku.** A few hundred `Rectangle` nodes redrawn every poll may be slow. Mitigations: reuse
  nodes, redraw only on change, cap the samples chart's points (the 200 `max_records` already caps it), measure in TD-615.
- **`brs-node` coverage.** An interpreter that isn't the Roku's own can differ in corner cases (number formatting, integer
  division, `Str()` padding). The display rules that format numbers are the most exposed; TD-615 compares a fixture's
  strings on the device with the off-device results.
- **Two apps to keep in step.** Every later change to the dashboard's behaviour has to be made twice. The shared fixtures
  (§7) make a missed side fail a test; a change's TD lists both apps.
- **Firmware differences.** `StandardKeyboardDialog` needs Roku OS 10 or later; older firmware gets `KeyboardDialog`. The
  owner's TV runs Roku OS 16.0.4, so the app uses `StandardKeyboardDialog`; the fallback is kept only if it costs little.
- **ECP in `limited` mode.** `launch/dev` works in it (TD-608's install). If the TV refuses `keypress` from the LAN, `deploy.sh` can't launch the app and
  TD-615 can't script the walk-through until the owner enables "Control by mobile apps"; `deploy.sh` should say so rather
  than fail silently.
