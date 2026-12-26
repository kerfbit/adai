# `tizen-metrics-app` — Source File Reference

- **Files:** [`tizen-metrics-app/js/app.js`](../../../../tizen-metrics-app/js/app.js) (1,415 lines), [`js/chart.js`](../../../../tizen-metrics-app/js/chart.js) (229), [`js/navigation.js`](../../../../tizen-metrics-app/js/navigation.js) (249), [`index.html`](../../../../tizen-metrics-app/index.html) (413), [`css/style.css`](../../../../tizen-metrics-app/css/style.css) (961), [`config.xml`](../../../../tizen-metrics-app/config.xml) (33); packaging and install: [`deploy.sh`](../../../../tizen-metrics-app/deploy.sh) (69), [`get_samsung_dist_cert.py`](../../../../tizen-metrics-app/get_samsung_dist_cert.py) (472), [`get_tv_duid.sh`](../../../../tizen-metrics-app/get_tv_duid.sh) (204), [`tv_target.sh`](../../../../tizen-metrics-app/tv_target.sh) (4), [`certs/`](../../../../tizen-metrics-app/certs/) (`gen_distributor.sh` 194, `rekey_live_keystores.sh` 167, `rebuild_p12.sh` 33, `rebuild_p12_legacy.sh` 40, `register_profile.sh` 18, `register_profile_official.sh` 26, `profiles.xml` 32, the public `.crt` certificates, `tv_duid.txt`)
- **Built into:** nothing in CMake. It is a Tizen TV web app (`config.xml`: TV profile, `required_version` 3.0, the `internet` privilege, `<access origin="*">`), packaged and installed with the Tizen tools ([`deploy.sh`](../../../../tizen-metrics-app/deploy.sh), [SAMSUNG_TV_INSTALL_GUIDE.md](../../../../tizen-metrics-app/SAMSUNG_TV_INSTALL_GUIDE.md)); `index.html` also opens in a desktop browser for testing
- **Status tags:** `app.js` `beta` 0.12.2 (capped by TD-559 until its sample-quality view is checked on a TV); `chart.js` `stable` 1.1.0; `navigation.js` `stable` 1.0.0
- **Tests:** [`tests/tizen/`](../../../../tests/tizen/) with Node's built-in `node:test` (no npm packages; TD-049), one ctest entry per file when `node` is found: `TizenJsTests_chart` (9), `TizenJsTests_navigation` (19), `TizenJsTests_app` (44, `app.js`'s helpers extracted from the real file), `TizenJsTests_app_dashboard` (29, the whole of `app.js` run against stub `fetch`, timers, DOM and remote keys), `TizenJsTests_shared_fixtures` (18: eleven helpers run against the [shared dashboard fixtures](../../../../tests/fixtures/metrics_dashboard/), recorded `metrics_api_server` responses that the Roku app's tests run too, TD-609). The DOM and canvas stubs are [`tests/tizen/dom_stub.js`](../../../../tests/tizen/dom_stub.js)
- **User guides:** [tizen-metrics-app/README.md](../../../../tizen-metrics-app/README.md), [SAMSUNG_TV_INSTALL_GUIDE.md](../../../../tizen-metrics-app/SAMSUNG_TV_INSTALL_GUIDE.md)
- **Scope:** the whole folder, under the reference-doc convention in `CLAUDE.md` since December 20, 2026. Of the scripts, `certs/rekey_live_keystores.sh` is tested ([`tests/scripts/rekey_live_keystores_test.sh`](../../../../tests/scripts/rekey_live_keystores_test.sh) → ctest `ScriptsTests_rekey_live_keystores_test`, 16 checks against throwaway keystores and a stub `tizen`) and tagged, and `get_samsung_dist_cert.py`'s Samsung request is tested ([`tests/scripts/test_get_samsung_dist_cert.py`](../../../../tests/scripts/test_get_samsung_dist_cert.py) → ctest `ScriptsTests_get_samsung_dist_cert`, 10 tests: the TLS checks against a local HTTPS server, TD-604; the key, CSR and keystore steps run with real `openssl`, checking that no unencrypted key reaches disk, and the `.gitignore` coverage, TD-605); [`tests/scripts/test_tizen_app_folder.py`](../../../../tests/scripts/test_tizen_app_folder.py) → ctest `ScriptsTests_tizen_app_folder` (3 tests) checks that no signing output is tracked in the folder (TD-606); [`tests/scripts/get_tv_duid_test.sh`](../../../../tests/scripts/get_tv_duid_test.sh) → ctest `ScriptsTests_get_tv_duid_test` (21 checks) runs `get_tv_duid.sh` and `deploy.sh` from a scratch copy against stub `sdb` and `tizen` (TD-607); the file status standard covers `tizen-metrics-app/js/` only
- **Server side:** [TrainingMetricsAPI](TrainingMetricsAPI.md); endpoint catalogue in [TRAINING_METRICS_API.md](../../TRAINING_METRICS_API.md)
- **Last traced against the code:** 2026-12-24 (`fmt()` and `toFloat32()`, TD-620; `clockText()`, TD-609 on 2026-12-22; the packaging, signing and install files first traced 2026-12-21)

> Code-traced reference. Behaviour marked **tested** is covered by `tests/tizen/`. Nothing here has been checked on a TV
> or the Tizen emulator; the gaps in §9 come from reading the code.

---

## 1. What this app is

A read-only 1920×1080 dashboard for `metrics_api_server` (port 8081), driven by a TV remote. It polls one training
session's metrics and shows them in three columns of cards, plus a loss chart. It never writes to the server.

| Area | Contents | Requests |
|---|---|---|
| Header | Session badge (`<key>  ACTIVE` / `IDLE`), connection dot and label, clock | — |
| Left column | Epoch and sample progress bars, ETA and elapsed time, throughput, the Advanced Diagnostics card | `…/metrics/current` |
| Middle column | Training (or predictor) loss with a dial gauge, validation loss *or* SIGReg loss, the loss chart | `…/metrics/current`, `…/epochs`, `…/metrics/history`, `…/metrics/lejepa` |
| Right column | Learning rate, perplexity *or* SIGReg variance, gradient norm, session totals (OK opens the picker), generation quality, sample quality (OK lists the lowest-scoring pairs; §5), Settings | `…/metrics/current`, `…/metrics/sample-quality` |
| Session picker | Every session the server holds, training ones first | `GET /api/sessions` |
| Lowest-scoring pairs | The latest sample-quality report's worst pairs (§5) | — |
| Settings | Host, port, poll interval, chart mode | — |

Every route is session-scoped, `/api/sessions/{key}/…`. Keys are inserted into paths unencoded; the server's routes only
match `[A-Za-z0-9][A-Za-z0-9_-]{0,63}`, so a key can't carry anything that needs encoding.

The three scripts load at the end of `<body>`, in the order `chart.js`, `navigation.js`, `app.js`. `chart.js` and
`navigation.js` export `window.LossChart` and `window.TVNav`/`window.TV_KEY`. `app.js` is one IIFE that exports nothing:
it looks up every element by id as it loads, starts the clock (`HH:MM:SS` from `clockText()`, each part through `pad2()`,
every second), and runs `init()` on `DOMContentLoaded`.

---

## 2. Startup, settings and the session picker (`app.js`)

**Configuration** lives in `localStorage`: `adai_host` (default `192.168.1.16`), `adai_port` (`8081`), `adai_poll` (the
poll interval chosen in Settings: `0` for Auto, the default, or 1000, 2000, 5000 or 10000 ms; anything else, such as an
adapted interval the code saved before TD-598, reads as Auto: `parsePollSetting()`, **tested**), `adai_chart` (`epochs` or `samples`) and `adai_session_key`. `apiBase()` is `http://host:port`; there is no
`https://` option.

**`init()`** draws the three dial gauges (`initGauge()`: loss 0–6 with bands at 2 and 4, perplexity 0–750 at 50 and 500,
gradient norm 0–20 at 1 and 10), creates the chart, wires the settings inputs and the remote, and registers the colour,
Info and media keys with `tizen.tvinputdevice` (skipped outside Tizen). With a stored session key it starts polling,
otherwise it opens the picker.

**Session picker.** `openPicker()` stops polling, locks D-pad navigation to the picker panel, fetches `GET /api/sessions`
and refetches it every 5 s while the picker is open, so a trainer that starts later appears. `renderSessionList()` sorts
training sessions first and draws one item per session: key, `WATCHING` for the current one, `WORLD MODEL` for a LeJEPA
session (key starting `lejepa-`, §4), `TRAINING`/`IDLE`, and epoch, loss (`Pred` for LeJEPA) and validation loss (`—` when
0), each through `fmt()` (§4) since TD-620. The key and any error message go through `escapeHtml()` (TD-153; **tested**), which assigns `textContent` and reads
back `innerHTML`. Focus moves to the first item on the next animation frame, because Tizen's WebKit reports zero-size
rectangles for elements measured straight after insertion. Selecting an item stores the key and starts polling. A fetch
failure on a refresh keeps the last list on screen; only an empty list is replaced by the error.

**Settings.** Blue, or OK on the Settings card, opens it. The host and port fields update the URL preview as you type;
the interval (Auto, 1, 2, 5, 10 s) and chart-mode buttons are toggled by the remote's OK handler, and opening Settings
highlights the interval chosen, not the one in use (TD-598). Save stores all four values (the interval as chosen, `0` for
Auto) and reconnects, or opens the picker when no session is selected. Cancel and Back close it, returning to the picker
when no session is selected, as after Blue in the picker (`closeSettings()`; TD-601). All of this is **tested**. The Save/Cancel buttons are handled only by their
own click listeners, since `TVNav` already calls `.click()` on OK (TD-133: they used to fire twice).

**Remote keys** (`initNavigation()`): OK on the Settings or Session card opens that overlay, on the Sample Quality card the
lowest-pairs panel (§5); Back closes that panel, then Settings, or the
picker when a session is already selected (then polling restarts); Blue opens Settings, from the picker too, so a wrong
address can be fixed; Green refreshes (the picker's list, or one immediate poll); Yellow opens the picker.

---

## 3. Polling (`app.js`)

`poll()` reads one session's routes, `/api/sessions/{key}/…`; with no session selected it does nothing ([TD-601](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-601-cancelling-settings-from-the-session-picker-leaves-the-tizen-dashboard-on-no-session)
removed the branch that read the deprecated pre-session routes). It starts up to five requests through `fetchJSON()` (a
`fetch` with `mode: 'cors'`, `cache: 'no-cache'`, rejected after 5 s or on a non-2xx status, and on timeout aborted through
`AbortController` where the runtime has one):

| # | Route | When | On failure |
|---|---|---|---|
| 1 | `…/metrics/current` | always | the poll fails |
| 2 | `…/epochs` | always | `null` (no chart update) |
| 3 | `…/metrics/history?max_records=200` | chart mode `samples` | the poll fails |
| 4 | `…/metrics/lejepa` | after #1, when the session is LeJEPA (§4) | `null` |
| 5 | `…/metrics/sample-quality` | after #1, for a chatbot session, when due (§5) | keep what is shown |

**One poll at a time** ([TD-599](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-599-tizen-dashboard-polls-overlap-pile-up-and-can-show-older-results-over-newer-ones)). A poll asked for while one is in flight (the timer, or Green) returns at once.
When a poll settles, `scheduleNextPoll()` sets a `setTimeout` for the next one. `stopPolling()` (opening the picker,
selecting a session, saving Settings) clears it and bumps `State.pollGen`, so an answer that arrives for an earlier
generation, such as the previous session's, is dropped without touching the screen or scheduling a poll. All **tested**,
including the abort on timeout. Whether the TV's runtime has `AbortController` hasn't been checked; without it the request
runs to its own end, as before.

On success the connection dot turns green, the loading overlay hides, and `applyMetrics(current, epochs, history,
lejepa)` updates the screen. On failure the last values stay on screen. A 404 (the server evicted the session) reopens
the picker. Otherwise the label counts the retries; after 10 failures in a row it reads `Offline — retrying (N)` and the
next poll waits at least 5 s (`nextPollDelay()`), until a poll succeeds.

**Interval** ([TD-598](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-598-tizen-dashboard-overrides-and-then-saves-over-the-chosen-poll-interval)). With **Auto**, `adaptPollInterval(samples_per_second)` sets the interval in use to
`1000 / sps` ms, clamped to 200–5000 ms, whenever that differs from the current one by more than 10% (starting from 2 s).
A fixed interval chosen in Settings is used as is. The footer shows the next poll's delay, with `auto` under Auto
(**tested**).

---

## 4. The dashboard update and the two layouts (`app.js`)

`applyMetrics()` first decides the layout with `isLejepaSession(current, key)`: a reported `current_predictor_loss >= 0`,
or a key starting `lejepa-`, the stable key `LeJEPATrainingPass.cpp` pushes under. The key matters because a LeJEPA pass
reports its predictor and SIGReg losses only at epoch end, so `current_predictor_loss` is −1 throughout the first epoch
(**tested**, including that `my-lejepa-ish` is not a match).

`setObjective()` toggles `objective-lejepa` on `<body>` when the layout changes. CSS hides `.lejepa-only` cards by default
and `.chatbot-only` cards under `objective-lejepa`; `nav.refresh()` then drops the hidden cards from D-pad navigation
(skipped while an overlay owns the navigation scope). The loss card's label becomes `PREDICTOR LOSS`.

| Card | Chatbot session | LeJEPA session |
|---|---|---|
| Loss | `current_loss`, coloured green < 2 ≤ amber < 4 ≤ red | `current_loss` (the live per-sample predictor loss), no colour: the bands are for token cross-entropy |
| Middle, second | Validation loss, best, running average (`chatbot-only`) | SIGReg loss, predictor/target cosine similarity, masking ratio (`lejepa-only`) |
| Right, second | Perplexity with gauge, validation perplexity and accuracy (`chatbot-only`) | SIGReg projection variance mean and its stddev across directions (`lejepa-only`) |
| Generation quality | BLEU-4, ROUGE-1/2/L (`chatbot-only`) | hidden: the pass generates no text |
| Sample quality | §5 (`chatbot-only`) | hidden: the pass sends no sample-quality reports |
| Gradient variance, weight update ratio | measured values; a real 0 is shown (TD-132) | `—`: the pass sends placeholder zeros |
| Best epoch (loss card and Session Totals) | `best_epoch`: the epoch with the lowest validation loss, from 1 (0 until one is reported) | `0`, always: the pass has no validation split, so the server never sets it (§9) |
| Chart | §6 | §6 |

The LeJEPA values come from `lejepaDisplay(current, lejepa)` (**tested**). SIGReg loss is an unbiased estimate that can be
slightly negative (TD-503), so −1 isn't a sentinel for it: it is shown whenever a predictor loss is present. The
diagnostics are shown when `current_masking_ratio >= 0`, since the cosine similarity's range [−1, 1] contains its own
sentinel. Before the first epoch ends, all of them are `—`. `advancedText()` gives the gradient-variance and weight-update
strings for both layouts (**tested**; the weight update ratio below 1e−4 is shown in scientific notation). The layout
behaviour as a whole is **tested** end to end in `app_dashboard_test.js`, for one session of each kind.

Every other card is shared. The colour helpers are `applyRangeColor()` (lower is better), `applyGenQualColor()` (BLEU/ROUGE
on 0–100 since TD-380: ≥ 30 green, ≥ 10 amber), `applyLRColor()` (1e−5 to 1e−3 green, up to 1e−2 amber) and fixed bands
for saturation, attention entropy, padding efficiency, adaptive clip threshold and clip spikes; all are **tested** except
the inline bands. `gateSummary()` shows each decoder layer's world-model/memory gate as `L0 0.25/—` (TD-341; **tested**).
Validation perplexity and accuracy show `—` unless positive / non-negative; generation quality is `DISABLED` unless
`current_bleu4 >= 0`.

**Numbers.** `fmt(val, decimals)` shows a number to `decimals` places (4 by default) with `toFixed`, and no value as `—`
(**tested**, shared `fmt.json`). Since TD-620 (December 24, 2026) a fraction goes through a 32-bit float first
(`toFloat32()`, a `Float32Array`, since Tizen 3.0's WebKit has no `Math.fround()`): `metrics_api_server` stores
metrics as floats and sends six decimals, so a loss stored as 2.3456499… arrives as `2.345650`, and rounding that text as
a double showed 2.3457 where the Roku app, whose `ParseJson` reads it back into the float, shows 2.3456 (the owner's
choice for both apps). A percentage (`v * 100`) goes through the float too, as on the Roku, where a Float times a whole
number stays a Float; a whole number stays exact, past 2^24 too. `fmtLR()` is unchanged: the server's six decimals never
reach its seventh, and a float compared with `0.0001` as a double would put a learning rate of 1e−4 into scientific
notation. `fmtInt()` rounds to a whole number and is unaffected. `setText()` only touches an element whose text changed, and flashes it.

The gauges animate the needle with `requestAnimationFrame` over 300–800 ms (smoothstep), cancelling any animation in
progress.

---

## 5. Per-sample quality (`app.js`, TD-559)

The trainer reports how well it does on each training pair (TD-273): `source` `loss` scores every pair `exp(-loss)` after each
epoch, and `source` `generation` scores a generated reply's BLEU-4 / 100 once after training (off by default). Each report covers
one epoch, source and split, with `count`, `mean`, `min`, `p10`, `median`, `p90`, `max` (in [0, 1], higher is better, `null` when
not finite) and the lowest-scoring pairs. `GET …/metrics/sample-quality` returns them oldest first.

**Fetching.** `poll()` asks for them for a chatbot session only, as a fifth request after `…/metrics/current`, when
`sampleQualityDue(last, current_epoch, now)` says so: the first poll, a change of epoch, or 30 s after the last fetch (a
generation report arrives after training, when the epoch no longer changes). A failure, a 404 from a server without the route
included, keeps what is shown and never counts as a lost session. `startPolling()` forgets the last report, so a new session
starts empty. All **tested**, including the 404.

**The card** (`card-sample-quality`, after Generation Quality, `chatbot-only`). `latestSampleQuality()` takes the newest report's
source and epoch, and finds that epoch's train and validation reports. `sampleQualityDisplay()` labels it `LOSS · EPOCH 2` or
`GENERATION · EPOCH 9` (`NOT REPORTED` with none) and gives each mean, p10 and median on 0–100 with one decimal, coloured by
`applyGenQualColor()` (≥ 30 green, ≥ 10 amber, else red); a `null` statistic or a missing split is `—`. All **tested**.

**Lowest-scoring pairs.** OK on the card opens an overlay (`lowest-pairs-overlay`) listing the pairs of that epoch's validation
report, or its train report when there is no validation one, lowest first: the score on 0–100, then the input and target, each cut
to 160 characters by `clipText()` and then escaped with `escapeHtml()`, and clamped to two lines by CSS. Each pair is a focusable
item; D-pad navigation is confined to the panel, the first pair is focused on the next animation frame (as for the picker), and
Back closes it and returns to the card (Blue and Yellow close it first). With no pairs it says `No pairs reported yet.` All
**tested**; the escaping with a `<script>` input.

**Checked in a browser, not on a TV** (December 20, 2026): `index.html` in a desktop browser at 1920×1080 against a real
`metrics_api_server` started with `--cors-allowed-origins` set to the page's origin, with a session and reports pushed by `curl`.
The card, its colours, the panel (a `<script>` input shown as text, a 400-character target clipped), D-pad and Back, and a new
epoch's report picked up on the next poll all behaved as above (3 report fetches in 24 polls). As every column was before, the
right column is taller than the screen; focusing a card scrolls `#main` to it.

---

## 6. The loss chart (`chart.js`, `chartSeries()` in `app.js`)

`chartSeries(mode, epochs, history, lejepa, isLejepa)` (**tested**) picks what to plot, the legend names and the empty-state text, which
`applyMetrics()` writes into `#legend-train`/`#legend-val`:

| Mode | Chatbot | LeJEPA |
|---|---|---|
| `samples`, with history records | per-sample `loss`; `validation_loss` where > 0, else a gap; x labels `E<epoch>:<sample>` | per-sample predictor loss alone |
| `epochs` (or no records) | `epoch_losses` against `epoch_validation_losses` | `epoch_predictor_losses` against `epoch_sigreg_losses` from `/metrics/lejepa`; an epoch with predictor loss −1 is a gap in both. Before that route answers, the predictor loss alone from `/epochs` |

`LossChart` draws into the canvas at the device pixel ratio. `update(train, val, labels)` redraws: the y range is the
finite values of both series plus 12% padding (negative values included), five grid lines labelled to three decimals, at
most ten x labels (`E1`, `E2`, … unless labels are given), and each series as a filled area under a smoothed Bézier line
with point markers. Non-finite values are skipped, keeping their x position; a series with a single finite point gets its
marker alone ([TD-600](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-600-tizen-loss-chart-draws-nothing-for-a-single-point)). With no finite value at all it writes the empty-state text `update()` was given,
`chartSeries()`'s `No sample data yet` in samples mode and `No epoch data yet` otherwise (the default). The coordinate maths is **tested** against a recording canvas context.

---

## 7. Remote navigation (`navigation.js`)

`TVNav` listens for `keydown` on the document. `refresh(scope)` collects the `.focusable` elements in `scope` (or the
document) that have a size, measured with `offsetWidth`/`offsetHeight` first, since Tizen's WebKit can report zero
`getBoundingClientRect()` sizes inside fixed-position overlays; it focuses the first one if nothing focused is still in
the document. The arrow keys move to the nearest element in that direction (centre more than 10 px away along the axis,
scored `primary + 2.5 × off-axis` distance). OK emits `ok` and then clicks the focused element; Back (10009), the colour
keys (403–406) and Info (457) emit events; Exit (10182) emits `exit` and closes the app through `tizen.application`. The
focused element carries the `focused` class. All of this is **tested** with fake elements and key events.

---

## 8. Packaging, signing and installing

A Tizen TV installs a signed `.wgt` package. It carries two signatures, made by the `tizen` CLI from a *security profile*: an
author signature (the developer's key, the same one for every upgrade of the app) and a distributor signature, which a retail TV
in developer mode accepts only from a certificate Samsung issued for that TV's DUID. Nothing here is checked by a test, so all of
this section is from reading the files.

**`config.xml`** (the widget manifest): application id `AdaiMtrcs1.trainingmetrics` in package `AdaiMtrcs1`, TV profile,
`required_version` 3.0, `index.html` as content, `icon.png`, the `internet` privilege, `<access origin="*" subdomains="true"/>`
(network access to any host, which the `metrics_api_server` address in Settings needs), landscape, no context menu, no background
running, and `hwkey-event="enable"` so the remote's keys reach the page (§7).

**`deploy.sh`** is the route the README gives, and the one with a recorded install (its header: a Samsung UN55DU7200DXZA on
Tizen 8.0). With Tizen Studio's CLI and the Samsung Tizen extension installed, it:
1. points the CLI at the extension's `profiles.xml`;
2. copies only `config.xml`, `index.html`, `icon.png`, `css/` and `js/` to `/tmp/adai-stage` (`ADAI_STAGE_DIR` overrides it), and
   deletes any old signatures there;
3. packages and signs that directory with the `ADAI Samsung` profile into `/tmp/adai-wgt` (`ADAI_WGT_DIR`), then renames the result to `adai.wgt`
   (a space in the file name makes the TV's `pkgcmd` fail);
4. connects `sdb` to `TV_IP:TV_PORT`, by default `192.168.1.17:26101` from [`tv_target.sh`](../../../../tizen-metrics-app/tv_target.sh),
   which it sources (TD-607; the environment overrides both), asks the extension's local service (`localhost:45653`) to
   *permit-to-install* with the author `.p12` in the extension's keystore, installs, and launches the app unless given `--no-launch`.

It stops at the first failing command (`set -e`), except the rename and permit-to-install steps, whose failures it ignores.

**Getting a distributor certificate.** Two routes are in the folder:
- **`get_samsung_dist_cert.py`**, Samsung's own: it opens a Samsung account login in the browser and takes the OAuth code on a
  local callback server; makes an RSA-2048 key and a CSR with the TV's DUID (`2DCIFS3MMTRFM`, hard-coded) as a subject
  alternative name, under `certs/samsung_dist/` (made mode 700): the key is generated already encrypted, as `distributor.pri` (mode 600), so it is
  never on disk in the clear (TD-605); posts the CSR to
  Samsung's certificate service (`svdca.samsungqbe.com`, `v1` for the device profile, then `v3` for the certificate) with the
  access token; builds `samsung-distributor.p12` (mode 600) from the encrypted key directly, with no decrypted copy, using SHA1
  and 3DES as `rekey_live_keystores.sh` does (before TD-605 it used `-legacy` alone, which encrypts the certificates with RC2-40,
  and its own read-back check, run without `-legacy`, then failed on OpenSSL 3.0); registers an `AdaiSamsung` profile with it and the extension's author `.p12`;
  then stages, packages and installs as `deploy.sh` does, to `10.0.0.10:26101`. The Samsung request goes through
  `samsung_ca_context()`, Python's default verified context (TD-604): the service's certificate chains to a public CA in the
  system store, so no CA file is needed, and a certificate or hostname that fails stops the run with a `RuntimeError` before the
  token is sent. It reads the author keystore's password from `ADAI_AUTHOR_PASSWORD` or the `.pwd` file beside the keystore, and
  the new distributor keystore's from `ADAI_DIST_PASSWORD` or its `.pwd` file, creating a random one there (mode 600) if there is
  none; it gives them to `openssl` as `env:ADAI_KEYSTORE_PW` (TD-603), and to `tizen security-profiles add` as arguments, the
  only way that CLI takes them.
- **`certs/gen_distributor.sh [DUID]`** makes a key and a *self-signed* ten-year distributor certificate (CN `ADAI Distributor
  (<DUID>)`, or `(dev)` without one) and a `.p12` that appends the Tizen SDK's distributor CA to the chain without being signed by
  it. A retail TV checks the distributor against Samsung's CA, which is why the Python route exists.

**`get_tv_duid.sh [TV_IP]`** asks the TV for its DUID through `sdb`. The address is the argument, else `TV_IP`, else
`tv_target.sh`'s, the same TV `deploy.sh` uses; `sdb` is `$SDB`, else the Samsung extension's under `$HOME`. It tries `sdb duid`,
then a probe script pushed to and run on the TV (`duid`, `/etc/duid`, the network interfaces' MAC addresses), and takes the first
DUID-shaped word in either's output (`extract_duid()`): 13 upper-case letters and digits, this TV's form (`2DCIFS3MMTRFM`), or 40
hex digits. It writes that to `certs/tv_duid.txt`. With neither, it prints the SHA-1 of the TV's MAC address from the local ARP
table as a guess, never saved, then the manual ways to read the DUID, and exits 1 (TD-607; before it, it accepted only 40 hex
digits and saved the guess).

**Which keys sign the app** (checked December 20, 2026 by signing a package with the live profile). The `ADAI Samsung` profile
signs with the Samsung extension's author keystore (`~/.tizen-extension-platform/…/keystore/author/ADAI Dashboard_auth.p12`,
certificate `CN = Rodney Vanmarter`) and the Samsung-issued distributor keystore (`~/SamsungCertificate/AdaiDashboard/distributor.p12`).
Neither file has ever been in the repository. The `certs/` keys (`ADAI Author`, the self-signed `ADAI Distributor` ones) are from
abandoned early attempts, sign nothing installed, and are retired: don't use them. Both live keystores use the legacy PKCS#12
encryption (3DES, SHA-1 MAC) the Tizen tools read.

**`certs/rekey_live_keystores.sh`** (TD-602) puts both live keystores under a new password without changing their keys, so the
installed app keeps upgrading normally. Run by the owner: it asks for the current password (hidden, a second one if the
distributor's differs), backs up both keystores, their `.pwd` files and the extension's `profiles.xml`, re-exports each keystore
with the same key, certificates and friendly name under a random 24-character password (the decrypted PEM goes through a
private temporary directory, since OpenSSL 3.0's `-export` reads it twice), checks both public keys are unchanged, writes the
password to mode-600 `.pwd` files beside the keystores, re-adds the `ADAI Samsung` profile (kept active only if it was), and signs a
test package with it. Any failure restores everything; on success it deletes the backups, which open with the old password. It
never prints a password. Overridable: `AUTHOR_P12`, `DIST_P12`, `PROFILE_NAME`, `TIZEN`, `PROFILES_XML`, `KEEP_BACKUPS=1`.

**`certs/`, the rest.** `rebuild_p12.sh` and `rebuild_p12_legacy.sh` rebuild the author and `90629FEC` distributor `.p12` files from
their `.key` and `.crt` (the legacy one with SHA-1/3DES, for older tools) and rewrite their `.pwd` files, taking the password from
`ADAI_CERT_PASSWORD` or `adai-author.pwd` and giving it to `openssl` as `env:PASS` (TD-603); `register_profile.sh`
registers an `AdaiTV` profile from those, and `register_profile_official.sh` one that uses the Tizen SDK's public distributor
signer instead. `profiles.xml` is such a profile file: one profile, `AdaiTV` (active), with the author `.p12`, the `90629FEC`
distributor `.p12` and an empty second distributor, by absolute path, and empty passwords (TD-603). The `.key`, `.p12` and `.pwd` files are local
and gitignored since September 10, 2026; they were committed before that, and were purged from both remotes' history on December
20, 2026 (TD-602). Since TD-605 the rules cover `*.key`, `*.pri`, `*.p12` and `*.pwd` at any depth under `certs/`, and the whole of
`certs/samsung_dist/`.
The profile names differ by script (`ADAI Samsung`, `AdaiSamsung`, `AdaiTV`), and so do the TV addresses: `deploy.sh` and
`get_tv_duid.sh` share `tv_target.sh`'s (`192.168.1.17`), while `get_samsung_dist_cert.py` has its own (`10.0.0.10`); every script uses absolute paths under one user's home directory.

**Signing the folder itself.** Package with `deploy.sh`, not from the folder: it and the Python script stage only the app's files,
while `tizen package` run on `tizen-metrics-app/` signs and packs everything there, `certs/` and its private keys included, and
leaves `author-signature.xml`, `signature1.xml` and `.manifest.tmp` behind. Those three were tracked, from an early run like that,
until TD-606 removed them; `.gitignore` now covers them.

---

## 9. Known gaps and gotchas

| Item | Status | Tracked as |
|---|---|---|
| The sample-quality card and panel haven't been checked on a TV or the Tizen emulator (§5: a desktop browser against a real server) | Code landed | [TD-559](../../guides/TECHNICAL_DEBT.md#td-559-tizen-dashboard-doesnt-show-per-sample-quality-reports) |
| Whether the TV's runtime enforces CORS, and which `Origin` it sends, hasn't been checked on a device. If it does, that origin must be in `METRICS_API_CORS_ALLOWED_ORIGINS`, which is empty by default | Unverified | [TD-526](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-526-metrics-api-accepts-cross-origin-writes-and-reads-from-any-web-page) (resolved; its note on the Tizen app) |
| The keystores' old password is public: until the owner runs `certs/rekey_live_keystores.sh`, the live keystores still open with it (their files never left this machine). The dead `certs/` keys were in history until December 20, 2026, when both remotes were purged; GitHub's `refs/pull/1/head` on `rjv717/adai` still reaches those commits until GitHub Support removes it, and old clones keep them | Open: re-key and GitHub Support left | [TD-602](../../guides/TECHNICAL_DEBT.md#td-602-tizen-signing-keys-and-keystore-passwords-are-in-public-git-history) |
| `get_samsung_dist_cert.py` has its own TV address, not `tv_target.sh`'s; the scripts disagree on the profile name and use absolute paths under one home directory (§8) | Cosmetic | — |
| Red, Info and the media keys are registered and emitted but nothing handles them | Harmless | — |
| A LeJEPA session's Best Epoch always shows `0`: the server sets `best_epoch` only from a validation loss, and a `--objective=lejepa` pass has none ([LeJEPATrainingPass.md](LeJEPATrainingPass.md) §4). 0 means "none recorded", not the first epoch | Left as it is, the owner's decision (December 25, 2026) | — |
| `fmt()` rounded the server's six-decimal text as a double, so for text ending in 50 it showed a last digit one higher than the stored value (`2.345650` → 2.3457, stored 2.3456499…), where the Roku app shows 2.3456. Fixed December 24, 2026 (§4, Numbers): it rounds the float. Not yet checked on a TV or the Tizen emulator | Code landed | [TD-620](../../guides/TECHNICAL_DEBT.md#td-620-tizen-dashboard-rounds-the-servers-six-decimal-text-not-the-stored-value) |
| Settings saves a port that isn't a number: `saveSettings()` only trims it, so a bad port is stored and every request fails (the Roku app refuses one since TD-617) | Open | [TD-618](../../guides/TECHNICAL_DEBT.md#td-618-tizen-settings-accepts-a-port-that-isnt-a-number) |
| `index.html`'s default host field and loading URL say `192.168.1.100`; `openSettings()` and `init()` overwrite both with the stored host | Cosmetic | — |
| The session picker's rendering and the 404/slow-retry paths aren't tested; `tests/tizen/` covers the helpers, the dashboard update, polling, Settings, the picker's Cancel/Back and sample quality | Partly tested | TD-559 caps `app.js` at `beta` |

Fixed earlier: keystore passwords in tracked files, taken out December 20, 2026 ([TD-603](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-603-tizen-keystore-passwords-are-still-in-tracked-files));
the Samsung OAuth token sent without TLS verification, fixed December 20, 2026 ([TD-604](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-604-get_samsung_dist_certpy-sends-the-samsung-oauth-token-without-verifying-tls));
the distributor key written unencrypted and outside `.gitignore`, fixed December 20, 2026 ([TD-605](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-605-get_samsung_dist_certpy-writes-its-private-key-where-gitignore-doesnt-reach));
stale signing output tracked at the top of the folder, removed December 21, 2026 ([TD-606](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-606-stale-tizen-signing-output-is-tracked-at-the-top-of-the-app-folder));
`get_tv_duid.sh` rejecting this TV's DUID and saving a MAC-derived guess, fixed December 21, 2026 ([TD-607](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-607-get_tv_duidsh-rejects-this-tvs-duid-and-can-save-a-guessed-one));
settings buttons firing twice (TD-133), a real 0 weight update ratio shown as `—` (TD-132), session-key
XSS in the picker (TD-153), no tests (TD-049), BLEU/ROUGE bands on 0–1 (TD-380); December 20, 2026: LeJEPA sessions
shown with the chatbot layout (§4), and the four gaps this trace found: the chosen poll interval overridden and saved over
([TD-598](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-598-tizen-dashboard-overrides-and-then-saves-over-the-chosen-poll-interval)), overlapping polls ([TD-599](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-599-tizen-dashboard-polls-overlap-pile-up-and-can-show-older-results-over-newer-ones)), a one-point chart drawn empty ([TD-600](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-600-tizen-loss-chart-draws-nothing-for-a-single-point)) and no session after
Cancel ([TD-601](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-601-cancelling-settings-from-the-session-picker-leaves-the-tizen-dashboard-on-no-session)).

---

## 10. History

- **June 2026:** session picker, picker polling, navigation scope locked to overlays.
- **September 10–12, 2026:** TD-132 and TD-133 fixed; TD-153 (XSS) fixed; TD-049 added the `tests/tizen/` suite and
  promoted `chart.js` and `navigation.js` to `stable`.
- **October 25, 2026 (TD-380):** generation-quality colours at 30/10, two decimals.
- **November 14, 2026 (TD-341):** the gates row in Advanced Diagnostics.
- **December 20, 2026:** LeJEPA world-model layout (`isLejepaSession()`, `lejepaDisplay()`, `advancedText()`,
  `chartSeries()`, the SIGReg cards, `/metrics/lejepa`), `app_dashboard_test.js`, `app.js` 0.10.0. First traced the
  same day; this document was written then, and the trace filed TD-598 to TD-601.
- **December 20, 2026 (TD-598 to TD-601):** an Auto poll interval with a fixed choice kept and stored as chosen; one poll at a
  time on a `setTimeout` chain, stale answers dropped, timed-out requests aborted; a lone chart point drawn and the empty
  text following the mode; Settings closed with no session returns to the picker, and the pre-session routes are no longer
  read. `app.js` 0.11.0, `chart.js` 1.1.0; `app_dashboard_test.js` grew to 21 tests. This document was re-traced then.
- **December 20, 2026 (TD-559):** per-sample quality: the Sample Quality card, the Lowest-Scoring Pairs panel and their fetch
  (§5), checked in a desktop browser against a real `metrics_api_server`. `app.js` 0.12.0; `app_test.js` 44 and
  `app_dashboard_test.js` 29 tests. This document was re-traced then.
- **December 20, 2026 (scope):** the reference-doc convention in `CLAUDE.md` now covers `tizen-metrics-app/`, and this document the
  whole folder: §8 traces the manifest and the packaging, signing and install scripts, and §9 gains their gaps (the committed keys
  found on September 10, the passwords still tracked, the unverified TLS request, the stale signing output, the DUID script). The
  README's build steps were corrected the same day (`deploy.sh`'s TV address, where the host is set, and building with `deploy.sh`).
- **December 20, 2026 (TD-602, TD-603):** the live signing keys identified (§8; the committed ones never signed the app); the
  password literals taken out of every tracked file and given to `openssl` by `env:`; `certs/rekey_live_keystores.sh` and its test
  added; both remotes' history purged of the keys and passwords (old-to-new hashes in
  `docs/development/archive/td602-commit-map.txt`).
- **December 20, 2026 (TD-604):** `get_samsung_dist_cert.py` verifies the Samsung CA service's certificate and hostname
  (`samsung_ca_context()`), and refuses with a `RuntimeError` before sending the token; `test_get_samsung_dist_cert.py` added.
- **December 20, 2026 (TD-605):** `get_samsung_dist_cert.py` generates the distributor key encrypted and builds the keystore from it
  with no decrypted copy, in a mode-700 directory, and its keystore check works on OpenSSL 3.0 (SHA1 + 3DES); `.gitignore` covers
  every key file under `certs/` and all of `certs/samsung_dist/`. `test_get_samsung_dist_cert.py` grew to 10 tests.
- **December 21, 2026 (TD-606):** the stale `author-signature.xml`, `signature1.xml` and `.manifest.tmp` removed and ignored;
  `test_tizen_app_folder.py` added.
- **December 21, 2026 (TD-607):** `get_tv_duid.sh` accepts this TV's 13-character DUID, never saves the MAC-derived guess and
  exits 1 without a DUID; it and `deploy.sh` take the TV's address from the new `tv_target.sh` (or `TV_IP`); `deploy.sh`'s staging
  directories can be overridden. `get_tv_duid_test.sh` added.
- **December 22, 2026 (TD-609):** the header clock's format moved into `clockText(h, m, s)` (0.12.1, no change on
  screen), so the shared dashboard fixtures can hold the Roku app's `clockText()` to it. `tests/tizen/shared_fixtures_test.js`
  runs eleven helpers against those fixtures; every expected value was worked out by hand from this document and matched
  the code on the first run, except `clockText`, which didn't exist yet.
- **December 24, 2026 (TD-620):** `fmt()` rounds a fraction as a 32-bit float (`toFloat32()`, 0.12.2), as the Roku app does,
  and the session picker's loss and validation loss go through it instead of their own `toFixed(4)`. Tests first: four
  shared `fmt.json` cases (2.34565, 1.23455 and 0.98765, server texts ending in 50, and 16777217 staying exact); the first
  three failed here and passed on the Roku, in both of its test modes.
