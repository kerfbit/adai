# `tizen-metrics-app` — Source File Reference

- **Files:** [`tizen-metrics-app/js/app.js`](../../../../tizen-metrics-app/js/app.js) (1,245 lines), [`js/chart.js`](../../../../tizen-metrics-app/js/chart.js) (229), [`js/navigation.js`](../../../../tizen-metrics-app/js/navigation.js) (249), [`index.html`](../../../../tizen-metrics-app/index.html) (380), [`css/style.css`](../../../../tizen-metrics-app/css/style.css) (883), [`config.xml`](../../../../tizen-metrics-app/config.xml) (33)
- **Built into:** nothing in CMake. It is a Tizen TV web app (`config.xml`: TV profile, `required_version` 3.0, the `internet` privilege, `<access origin="*">`), packaged and installed with the Tizen tools ([`deploy.sh`](../../../../tizen-metrics-app/deploy.sh), [SAMSUNG_TV_INSTALL_GUIDE.md](../../../../tizen-metrics-app/SAMSUNG_TV_INSTALL_GUIDE.md)); `index.html` also opens in a desktop browser for testing
- **Status tags:** `app.js` `beta` 0.11.0 (capped by TD-559); `chart.js` `stable` 1.1.0; `navigation.js` `stable` 1.0.0
- **Tests:** [`tests/tizen/`](../../../../tests/tizen/) with Node's built-in `node:test` (no npm packages; TD-049), one ctest entry per file when `node` is found: `TizenJsTests_chart` (9), `TizenJsTests_navigation` (19), `TizenJsTests_app` (38, `app.js`'s helpers extracted from the real file), `TizenJsTests_app_dashboard` (21, the whole of `app.js` run against stub `fetch`, timers, DOM and remote keys). The DOM and canvas stubs are [`tests/tizen/dom_stub.js`](../../../../tests/tizen/dom_stub.js)
- **User guide:** [tizen-metrics-app/README.md](../../../../tizen-metrics-app/README.md)
- **Server side:** [TrainingMetricsAPI](TrainingMetricsAPI.md); endpoint catalogue in [TRAINING_METRICS_API.md](../../TRAINING_METRICS_API.md)
- **Last traced against the code:** 2026-12-20

> Code-traced reference. Behaviour marked **tested** is covered by `tests/tizen/`. Nothing here has been checked on a TV
> or the Tizen emulator; the gaps in §7 come from reading the code.

---

## 1. What this app is

A read-only 1920×1080 dashboard for `metrics_api_server` (port 8081), driven by a TV remote. It polls one training
session's metrics and shows them in three columns of cards, plus a loss chart. It never writes to the server.

| Area | Contents | Requests |
|---|---|---|
| Header | Session badge (`<key>  ACTIVE` / `IDLE`), connection dot and label, clock | — |
| Left column | Epoch and sample progress bars, ETA and elapsed time, throughput, the Advanced Diagnostics card | `…/metrics/current` |
| Middle column | Training (or predictor) loss with a dial gauge, validation loss *or* SIGReg loss, the loss chart | `…/metrics/current`, `…/epochs`, `…/metrics/history`, `…/metrics/lejepa` |
| Right column | Learning rate, perplexity *or* SIGReg variance, gradient norm, session totals (OK opens the picker), generation quality, Settings | `…/metrics/current` |
| Session picker | Every session the server holds, training ones first | `GET /api/sessions` |
| Settings | Host, port, poll interval, chart mode | — |

Every route is session-scoped, `/api/sessions/{key}/…`. Keys are inserted into paths unencoded; the server's routes only
match `[A-Za-z0-9][A-Za-z0-9_-]{0,63}`, so a key can't carry anything that needs encoding.

The three scripts load at the end of `<body>`, in the order `chart.js`, `navigation.js`, `app.js`. `chart.js` and
`navigation.js` export `window.LossChart` and `window.TVNav`/`window.TV_KEY`. `app.js` is one IIFE that exports nothing:
it looks up every element by id as it loads, starts the clock, and runs `init()` on `DOMContentLoaded`.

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
0). The key and any error message go through `escapeHtml()` (TD-153; **tested**), which assigns `textContent` and reads
back `innerHTML`. Focus moves to the first item on the next animation frame, because Tizen's WebKit reports zero-size
rectangles for elements measured straight after insertion. Selecting an item stores the key and starts polling. A fetch
failure on a refresh keeps the last list on screen; only an empty list is replaced by the error.

**Settings.** Blue, or OK on the Settings card, opens it. The host and port fields update the URL preview as you type;
the interval (Auto, 1, 2, 5, 10 s) and chart-mode buttons are toggled by the remote's OK handler, and opening Settings
highlights the interval chosen, not the one in use (TD-598). Save stores all four values (the interval as chosen, `0` for
Auto) and reconnects, or opens the picker when no session is selected. Cancel and Back close it, returning to the picker
when no session is selected, as after Blue in the picker (`closeSettings()`; TD-601). All of this is **tested**. The Save/Cancel buttons are handled only by their
own click listeners, since `TVNav` already calls `.click()` on OK (TD-133: they used to fire twice).

**Remote keys** (`initNavigation()`): OK on the Settings or Session card opens that overlay; Back closes Settings, or the
picker when a session is already selected (then polling restarts); Blue opens Settings, from the picker too, so a wrong
address can be fixed; Green refreshes (the picker's list, or one immediate poll); Yellow opens the picker.

---

## 3. Polling (`app.js`)

`poll()` reads one session's routes, `/api/sessions/{key}/…`; with no session selected it does nothing ([TD-601](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-601-cancelling-settings-from-the-session-picker-leaves-the-tizen-dashboard-on-no-session)
removed the branch that read the deprecated pre-session routes). It starts up to four requests through `fetchJSON()` (a
`fetch` with `mode: 'cors'`, `cache: 'no-cache'`, rejected after 5 s or on a non-2xx status, and on timeout aborted through
`AbortController` where the runtime has one):

| # | Route | When | On failure |
|---|---|---|---|
| 1 | `…/metrics/current` | always | the poll fails |
| 2 | `…/epochs` | always | `null` (no chart update) |
| 3 | `…/metrics/history?max_records=200` | chart mode `samples` | the poll fails |
| 4 | `…/metrics/lejepa` | after #1, when the session is LeJEPA (§4) | `null` |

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
| Gradient variance, weight update ratio | measured values; a real 0 is shown (TD-132) | `—`: the pass sends placeholder zeros |
| Chart | §5 | §5 |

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
`current_bleu4 >= 0`. `setText()` only touches an element whose text changed, and flashes it.

The gauges animate the needle with `requestAnimationFrame` over 300–800 ms (smoothstep), cancelling any animation in
progress.

---

## 5. The loss chart (`chart.js`, `chartSeries()` in `app.js`)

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

## 6. Remote navigation (`navigation.js`)

`TVNav` listens for `keydown` on the document. `refresh(scope)` collects the `.focusable` elements in `scope` (or the
document) that have a size, measured with `offsetWidth`/`offsetHeight` first, since Tizen's WebKit can report zero
`getBoundingClientRect()` sizes inside fixed-position overlays; it focuses the first one if nothing focused is still in
the document. The arrow keys move to the nearest element in that direction (centre more than 10 px away along the axis,
scored `primary + 2.5 × off-axis` distance). OK emits `ok` and then clicks the focused element; Back (10009), the colour
keys (403–406) and Info (457) emit events; Exit (10182) emits `exit` and closes the app through `tizen.application`. The
focused element carries the `focused` class. All of this is **tested** with fake elements and key events.

---

## 7. Known gaps and gotchas

| Item | Status | Tracked as |
|---|---|---|
| Per-sample quality reports (`…/metrics/sample-quality`) aren't shown | Open | [TD-559](../../guides/TECHNICAL_DEBT.md#td-559-tizen-dashboard-doesnt-show-per-sample-quality-reports) |
| Whether the TV's runtime enforces CORS, and which `Origin` it sends, hasn't been checked on a device. If it does, that origin must be in `METRICS_API_CORS_ALLOWED_ORIGINS`, which is empty by default | Unverified | [TD-526](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-526-metrics-api-accepts-cross-origin-writes-and-reads-from-any-web-page) (resolved; its note on the Tizen app) |
| Red, Info and the media keys are registered and emitted but nothing handles them | Harmless | — |
| `index.html`'s default host field and loading URL say `192.168.1.100`; `openSettings()` and `init()` overwrite both with the stored host | Cosmetic | — |
| The session picker's rendering and the 404/slow-retry paths aren't tested; `tests/tizen/` covers the helpers, the dashboard update, polling, Settings and the picker's Cancel/Back | Partly tested | TD-559 caps `app.js` at `beta` |

Fixed earlier: settings buttons firing twice (TD-133), a real 0 weight update ratio shown as `—` (TD-132), session-key
XSS in the picker (TD-153), no tests (TD-049), BLEU/ROUGE bands on 0–1 (TD-380); December 20, 2026: LeJEPA sessions
shown with the chatbot layout (§4), and the four gaps this trace found: the chosen poll interval overridden and saved over
([TD-598](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-598-tizen-dashboard-overrides-and-then-saves-over-the-chosen-poll-interval)), overlapping polls ([TD-599](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-599-tizen-dashboard-polls-overlap-pile-up-and-can-show-older-results-over-newer-ones)), a one-point chart drawn empty ([TD-600](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-600-tizen-loss-chart-draws-nothing-for-a-single-point)) and no session after
Cancel ([TD-601](../../archive/TECHNICAL_DEBT_RESOLVED.md#td-601-cancelling-settings-from-the-session-picker-leaves-the-tizen-dashboard-on-no-session)).

---

## 8. History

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
