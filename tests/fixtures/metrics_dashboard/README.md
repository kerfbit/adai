# Shared dashboard fixtures (TD-609)

The Tizen dashboard (`tizen-metrics-app/`) and its Roku port (`roku-metrics-app/`) show the same data by the
same rules, written twice: in JavaScript and in BrightScript. These files are those rules as data. Each one is a
display helper's cases: the arguments, usually real `metrics_api_server` responses, and what the helper must give.
Both apps' tests run them:

- `tests/tizen/shared_fixtures_test.js` (ctest `TizenJsTests_shared_fixtures`) against `app.js`'s helpers;
- `tests/roku/shared_fixtures_test.brs` (ctest `RokuBrsTests_shared_fixtures`) against `source/logic/`.

A change to one app's display rules changes a fixture, and the other app's tests then fail until it follows.

## A fixture file

```json
{
 "helper": "lejepaDisplay",
 "description": "What the helper is for.",
 "tizen": { "function": "lejepaDisplay", "needs": ["fmt"] },
 "roku": null,
 "cases": [ { "name": "...", "args": [ { "$response": "lejepa-later/metrics_current" }, null ], "expected": { "...": "..." } } ]
}
```

- `tizen`: the function in `app.js`, and the helpers it calls (`needs`), extracted from the real file.
- `roku`: the function in `roku-metrics-app/source/logic/`, or `null` while it isn't ported (the Roku suite lists
  those as pending). Since TD-614 every fixture names both, and a new one should too.
- `{ "$response": "<dir>/<file>" }` anywhere in `args` or `expected` is replaced by `responses/<dir>/<file>.json`;
  `"$field": "reports.4.lowest"` picks part of it.

Results compare as JSON: a missing key, `undefined` and BrightScript's `invalid` are all `null`; object keys ignore
case (BrightScript lower-cases literal keys); numbers match within a relative 1e-6. The server sends
single-precision floats, so `0.65` arrives as `0.6499999761581421`. `load_fixtures.js` implements this for Node, and
`tests/roku/harness.brs` for BrightScript.

The expected values are worked out from the rules in
[TizenMetricsApp.md](../../../docs/development/reference/source/TizenMetricsApp.md), not copied from a run of
either app.

## Responses

`responses/chatbot`, `lejepa-first`, `lejepa-later` and `sessions` were recorded from a real `metrics_api_server`
by `record_responses.sh`, which starts a throwaway server and pushes three sessions the way `incremental_trainer`
does. See the script's header for what each session contains. Re-record after a change to the server's responses:

```bash
tests/fixtures/metrics_dashboard/record_responses.sh
```

The sessions' pushes are in `fixture_sessions.sh`, which `roku-metrics-app/tools/test_server.sh` also pushes
(TD-615), so the Roku walk-through on the TV shows the same data the tests use.

Volatile fields (timestamps, rates, ETA, elapsed time) change with each recording. The fixtures don't use them,
and a Roku test that does pins them first (`pinnedCurrent()` in `display_test.brs` and `dashboard_test.brs`). Each
lowest-scoring pair is `{quality, input_text, target_text}`, as the trainer sends it.

`responses/handmade/` holds inputs a recording can't give. `sample_quality_loss_only.json` is the recorded epoch-3
loss reports without the later generation report.

The poll-delay helpers (`nextPollDelay()`, `adaptPollInterval()`) aren't here: they read and change the app's own
state, so each app tests them on its own (TD-610).
