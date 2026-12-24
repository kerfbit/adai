'use strict';

// Tests for tizen-metrics-app/js/app.js's pure helper functions (TD-049). Unlike chart.js/
// navigation.js, app.js exports nothing onto `window` and its whole IIFE executes top-level
// browser calls (localStorage, document.getElementById for every UI element, setInterval,
// document.addEventListener('DOMContentLoaded', ...)) the moment it loads — running the entire
// file would need a much larger stub for very little payoff, since none of that startup wiring
// is pure logic. Instead, this extracts the real, unmodified source of specific standalone
// helper functions (see extractFunctions in dom_stub.js — walks brace depth from the real file,
// not a reimplementation) that don't close over app.js's own Config/State/UI module state, and
// evaluates just those against a minimal stub.

const test = require('node:test');
const assert = require('node:assert/strict');
const { createFakeElement, extractFunctions } = require('./dom_stub');

const APP_JS = 'tizen-metrics-app/js/app.js';

test('fmt: formats numbers to the given decimal places, defaulting to 4', () => {
    const { fmt } = extractFunctions(APP_JS, ['fmt', 'toFloat32']);
    assert.equal(fmt(1.23456), '1.2346');
    assert.equal(fmt(1.23456, 2), '1.23');
    assert.equal(fmt(0, 2), '0.00');
});

test('fmt: null/undefined/NaN all render as the em-dash placeholder', () => {
    const { fmt } = extractFunctions(APP_JS, ['fmt', 'toFloat32']);
    assert.equal(fmt(null), '—');
    assert.equal(fmt(undefined), '—');
    assert.equal(fmt(NaN), '—');
});

test('fmt: non-number values that are not NaN-ish pass through via String()', () => {
    // fmt()'s own isNaN(val) check uses the global isNaN, which coerces its argument first —
    // isNaN('training') is true (Number('training') is NaN), so a non-numeric string like that
    // actually hits the '—' branch, not this one. Only a value that survives the coercion (a
    // boolean, or a numeric-looking string) reaches the String(val) fallback.
    const { fmt } = extractFunctions(APP_JS, ['fmt', 'toFloat32']);
    assert.equal(fmt(true), 'true');
    assert.equal(fmt('42'), '42', 'a numeric-looking string is not NaN-ish, so it also passes through unformatted');
});

test('fmt: a non-numeric, non-coercible string reads as "no data", not the literal string', () => {
    const { fmt } = extractFunctions(APP_JS, ['fmt', 'toFloat32']);
    assert.equal(fmt('training'), '—');
});

test('fmtInt: rounds and adds thousands separators', () => {
    const { fmtInt } = extractFunctions(APP_JS, ['fmtInt']);
    assert.equal(fmtInt(1234567.6), '1,234,568');
    assert.equal(fmtInt(0), '0');
});

test('fmtInt: null/undefined/NaN render as the em-dash placeholder', () => {
    const { fmtInt } = extractFunctions(APP_JS, ['fmtInt']);
    assert.equal(fmtInt(null), '—');
    assert.equal(fmtInt(NaN), '—');
});

test('pad2: zero-pads single digits, leaves two-plus-digit numbers alone', () => {
    const { pad2 } = extractFunctions(APP_JS, ['pad2']);
    assert.equal(pad2(0), '00');
    assert.equal(pad2(9), '09');
    assert.equal(pad2(10), '10');
    assert.equal(pad2(59), '59');
});

test('fmtTime: formats seconds as Hh MMm SSs, dropping leading zero units', () => {
    const { fmtTime } = extractFunctions(APP_JS, ['fmtTime', 'pad2']);
    assert.equal(fmtTime(45), '45s');
    assert.equal(fmtTime(125), '02m 05s');
    assert.equal(fmtTime(3725), '1h 02m 05s');
});

test('fmtTime: null/undefined/NaN/negative all render as the em-dash placeholder', () => {
    const { fmtTime } = extractFunctions(APP_JS, ['fmtTime', 'pad2']);
    assert.equal(fmtTime(null), '—');
    assert.equal(fmtTime(undefined), '—');
    assert.equal(fmtTime(NaN), '—');
    assert.equal(fmtTime(-5), '—');
});

test('fmtLR: uses scientific notation below 1e-4, fixed notation (trimmed) above it', () => {
    const { fmtLR } = extractFunctions(APP_JS, ['fmtLR']);
    assert.equal(fmtLR(0.00001234), '1.234e-5');
    assert.equal(fmtLR(0.001), '0.001');
    assert.equal(fmtLR(0.0001234567), '0.0001235');
});

test('fmtLR: falsy-but-not-zero values render as the em-dash; a real zero does not', () => {
    const { fmtLR } = extractFunctions(APP_JS, ['fmtLR']);
    assert.equal(fmtLR(null), '—');
    assert.equal(fmtLR(undefined), '—');
    assert.notEqual(fmtLR(0), '—', 'a genuine learning rate of exactly 0 must not read as "no data"');
});

test('gaugeArcPath: builds an SVG arc "M x y A r r 0 large-arc 1 x y" path', () => {
    const { gaugeArcPath } = extractFunctions(APP_JS, ['gaugeArcPath']);
    // From 180deg to 0deg around (0,0) r=10: start (-10,0), end (10,-0) -- screen-space y is
    // inverted (y = cy - r*sin), and a 180-degree sweep is exactly the "large arc" boundary
    // (fromDeg - toDeg > 180 is false at exactly 180, so large-arc-flag is 0).
    const path = gaugeArcPath(0, 0, 10, 180, 0);
    assert.equal(path, 'M -10.00 -0.00 A 10 10 0 0 1 10.00 0.00');
});

test('gaugeArcPath: sets the large-arc-flag when the sweep exceeds 180 degrees', () => {
    const { gaugeArcPath } = extractFunctions(APP_JS, ['gaugeArcPath']);
    const path = gaugeArcPath(0, 0, 10, 359, 0);
    assert.ok(path.includes(' A 10 10 0 1 1 '), 'sweep > 180deg must set the large-arc flag to 1');
});

test('escapeHtml: neutralizes markup via the DOM serializer (textContent round-trip)', () => {
    const document = {
        createElement() {
            return createFakeElement();
        },
    };
    // The fake element's .innerHTML is never derived from .textContent by our stub (it doesn't
    // implement a real serializer) — so this test uses a slightly smarter local stub that does,
    // to actually exercise escapeHtml()'s real behavior (assigning textContent, reading back
    // innerHTML) rather than trivially short-circuiting.
    const el = {
        set textContent(v) {
            this._text = v;
        },
        get textContent() {
            return this._text;
        },
        get innerHTML() {
            return String(this._text)
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;');
        },
    };
    document.createElement = () => el;
    const { escapeHtml } = extractFunctions(APP_JS, ['escapeHtml'], { document });
    assert.equal(escapeHtml('<img src=x onerror="alert(1)">'),
                '&lt;img src=x onerror="alert(1)"&gt;');
    assert.equal(escapeHtml('plain text'), 'plain text');
});

test('applyRangeColor: green below warn, amber below error, red at/above error', () => {
    const { applyRangeColor } = extractFunctions(APP_JS, ['applyRangeColor']);
    const el = createFakeElement();
    applyRangeColor(el, 1.0, 2.0, 4.0);
    assert.ok(el.classList.contains('val-good'));

    applyRangeColor(el, 3.0, 2.0, 4.0);
    assert.ok(el.classList.contains('val-warn'));
    assert.ok(!el.classList.contains('val-good'));

    applyRangeColor(el, 5.0, 2.0, 4.0);
    assert.ok(el.classList.contains('val-error'));
    assert.ok(!el.classList.contains('val-warn'));
});

test('applyRangeColor: null/NaN clears all color classes and sets none', () => {
    const { applyRangeColor } = extractFunctions(APP_JS, ['applyRangeColor']);
    const el = createFakeElement();
    el.classList.add('val-good');
    applyRangeColor(el, NaN, 2.0, 4.0);
    assert.ok(!el.classList.contains('val-good'));
    assert.ok(!el.classList.contains('val-warn'));
    assert.ok(!el.classList.contains('val-error'));
});

// TD-380: BLEU/ROUGE are on 0-100 (sacreBLEU/rouge-score), so the bands are 30 and 10.
test('applyGenQualColor: higher BLEU/ROUGE is better (>=30 good, >=10 warn, else error)', () => {
    const { applyGenQualColor } = extractFunctions(APP_JS, ['applyGenQualColor']);
    const el = createFakeElement();
    applyGenQualColor(el, 35);
    assert.ok(el.classList.contains('val-good'));
    applyGenQualColor(el, 15);
    assert.ok(el.classList.contains('val-warn'));
    applyGenQualColor(el, 5);
    assert.ok(el.classList.contains('val-error'));
    applyGenQualColor(el, 0.35);
    assert.ok(el.classList.contains('val-error'), 'a 0-1 value is now a very low score');
});

test('applyLRColor: the healthy learning-rate band is [1e-5, 1e-3]', () => {
    const { applyLRColor } = extractFunctions(APP_JS, ['applyLRColor']);
    const el = createFakeElement();
    applyLRColor(el, 1e-4);
    assert.ok(el.classList.contains('val-good'));
    applyLRColor(el, 5e-3);
    assert.ok(el.classList.contains('val-warn'));
    applyLRColor(el, 5e-2);
    assert.ok(el.classList.contains('val-error'));
});

test('gateSummary (TD-341): one entry per layer with a gated path, world/memory, a missing path as the dash', () => {
    const { gateSummary } = extractFunctions(APP_JS, ['fmt', 'toFloat32', 'gateSummary']);
    assert.equal(gateSummary([0.25, null, null], [null, -0.5, null]), 'L0 0.25/— L1 —/-0.50');
    assert.equal(gateSummary([0.1234], [0.5]), 'L0 0.12/0.50');
});

test('gateSummary (TD-341): no gated path, or an older server without the fields, is the dash', () => {
    const { gateSummary } = extractFunctions(APP_JS, ['fmt', 'toFloat32', 'gateSummary']);
    assert.equal(gateSummary([], []), '—');
    assert.equal(gateSummary(undefined, undefined), '—');
    assert.equal(gateSummary([null, null], [null]), '—');
    assert.equal(gateSummary([], [null, 0.1]), 'L1 —/0.10', 'arrays of different lengths are read to the longer one');
});

// ---------------------------------------------------------------------------------------------
// LeJEPA world-model sessions (--objective=lejepa). LeJEPATrainingPass.cpp pushes under the
// stable key "lejepa-<model>", reports predictor_loss as the per-sample and per-epoch loss,
// validation_loss and perplexity as 0 (the server turns a 0 perplexity into exp(loss)),
// gradient_variance/weight_update_ratio as literal 0, and SIGReg loss plus the advanced
// diagnostics only per epoch (current_predictor_loss stays -1 until the first epoch ends).
// SIGReg loss is an unbiased estimate that can be slightly negative (TD-503), so its -1 is not
// a sentinel on its own: predictor_loss >= 0 says the pair arrived. The cosine similarity's
// range [-1, 1] contains its sentinel, so masking_ratio >= 0 says the advanced bundle arrived.
// ---------------------------------------------------------------------------------------------

// Arrays built in the vm context have another realm's Array.prototype; compare plain copies.
const plain = (x) => JSON.parse(JSON.stringify(x));

const LEJEPA_HELPERS = ['fmt', 'toFloat32', 'isLejepaSession', 'lejepaDisplay', 'advancedText', 'chartSeries'];

test('isLejepaSession: a reported predictor loss marks the session as LeJEPA', () => {
    const { isLejepaSession } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    assert.equal(isLejepaSession({ current_predictor_loss: 0.42 }, '3-host'), true);
    assert.equal(isLejepaSession({ current_predictor_loss: 0 }, null), true, 'a real zero loss counts');
});

test('isLejepaSession: the lejepa- session key marks it before the first epoch ends', () => {
    const { isLejepaSession } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    assert.equal(isLejepaSession({ current_predictor_loss: -1 }, 'lejepa-world-model-v1'), true);
    assert.equal(isLejepaSession(null, 'lejepa-world-model'), true);
});

test('isLejepaSession: an ordinary chatbot session is not LeJEPA', () => {
    const { isLejepaSession } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    assert.equal(isLejepaSession({ current_predictor_loss: -1 }, '1-ai-machi'), false);
    assert.equal(isLejepaSession({}, null), false, 'an older server without the field');
    assert.equal(isLejepaSession(null, null), false);
    assert.equal(isLejepaSession({ current_predictor_loss: -1 }, 'my-lejepa-ish'), false,
                 'only the prefix the trainer uses counts');
});

test('lejepaDisplay: formats the SIGReg loss and advanced diagnostics', () => {
    const { lejepaDisplay } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const d = lejepaDisplay(
        { current_predictor_loss: 0.5, current_sigreg_loss: 0.0123 },
        {
            current_masking_ratio: 0.25,
            current_predictor_target_cosine_sim: 0.875,
            current_sigreg_variance_mean: 1.01,
            current_sigreg_variance_stddev: 0.05,
        });
    assert.equal(d.sigregLoss, '0.0123');
    assert.equal(d.maskingRatio, '25.0%');
    assert.equal(d.cosineSim, '0.8750');
    assert.equal(d.varianceMean, '1.0100');
    assert.equal(d.varianceStddev, '0.0500');
});

test('lejepaDisplay: a slightly negative SIGReg loss is a real value, not missing', () => {
    const { lejepaDisplay } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    assert.equal(lejepaDisplay({ current_predictor_loss: 0.5, current_sigreg_loss: -0.002 }, null).sigregLoss,
                 '-0.0020');
    assert.equal(lejepaDisplay({ current_predictor_loss: 0.5, current_sigreg_loss: -1 }, null).sigregLoss,
                 '-1.0000', 'with a predictor loss present, -1 is a measured value');
});

test('lejepaDisplay: before the first epoch ends everything is the dash', () => {
    const { lejepaDisplay } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const d = lejepaDisplay({ current_predictor_loss: -1, current_sigreg_loss: -1 }, null);
    assert.equal(d.sigregLoss, '—');
    assert.equal(d.maskingRatio, '—');
    assert.equal(d.cosineSim, '—');
    assert.equal(d.varianceMean, '—');
    assert.equal(d.varianceStddev, '—');
    const none = lejepaDisplay(null, undefined);
    assert.equal(none.sigregLoss, '—');
});

test('lejepaDisplay: a -1 cosine similarity is shown when the advanced bundle arrived', () => {
    const { lejepaDisplay } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const shown = lejepaDisplay({ current_predictor_loss: 0.5, current_sigreg_loss: 0.1 },
                                { current_masking_ratio: 0.3, current_predictor_target_cosine_sim: -1,
                                  current_sigreg_variance_mean: 1, current_sigreg_variance_stddev: 0 });
    assert.equal(shown.cosineSim, '-1.0000');
    const notSent = lejepaDisplay({ current_predictor_loss: 0.5, current_sigreg_loss: 0.1 },
                                  { current_masking_ratio: -1, current_predictor_target_cosine_sim: -1,
                                    current_sigreg_variance_mean: -1, current_sigreg_variance_stddev: -1 });
    assert.equal(notSent.cosineSim, '—');
    assert.equal(notSent.maskingRatio, '—');
    assert.equal(notSent.varianceMean, '—');
});

test('advancedText: a chatbot session shows gradient variance and weight update ratio', () => {
    const { advancedText } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const t = advancedText({ gradient_variance: 0.00012, weight_update_ratio: 0.002 }, false);
    assert.equal(t.gradVariance, '0.000120');
    assert.equal(t.weightUpdate, '0.002000');
    assert.equal(advancedText({ gradient_variance: 0, weight_update_ratio: 0 }, false).weightUpdate, '0.000000',
                 'TD-132: a real zero is not "no data"');
    assert.equal(advancedText({ weight_update_ratio: 0.00001234 }, false).weightUpdate, '1.234e-5');
    assert.equal(advancedText({}, false).weightUpdate, '—');
});

test('advancedText: a LeJEPA session never shows its placeholder zeros', () => {
    const { advancedText } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const t = advancedText({ gradient_variance: 0, weight_update_ratio: 0 }, true);
    assert.equal(t.gradVariance, '—');
    assert.equal(t.weightUpdate, '—');
});

test('chartSeries: chatbot epochs mode plots train and validation epoch losses', () => {
    const { chartSeries } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const s = chartSeries('epochs', { epoch_losses: [3, 2], epoch_validation_losses: [3.5, 2.5] }, null, null, false);
    assert.deepEqual(plain(s.train), [3, 2]);
    assert.deepEqual(plain(s.val), [3.5, 2.5]);
    assert.equal(s.labels, undefined);
    assert.equal(s.trainName, 'Train');
    assert.equal(s.valName, 'Validation');
});

test('chartSeries: chatbot samples mode plots per-sample loss, dropping uncomputed validation', () => {
    const { chartSeries } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const s = chartSeries('samples', null,
                          { records: [{ epoch: 1, sample: 1, loss: 4, validation_loss: 0 },
                                      { epoch: 1, sample: 2, loss: 3.5, validation_loss: 3.9 }] },
                          null, false);
    assert.deepEqual(plain(s.train), [4, 3.5]);
    assert.deepEqual(plain(s.val), [null, 3.9]);
    assert.deepEqual(plain(s.labels), ['E1:1', 'E1:2']);
});

test('chartSeries: nothing to plot yields null', () => {
    const { chartSeries } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    assert.equal(chartSeries('epochs', null, null, null, false), null);
    assert.equal(chartSeries('epochs', null, null, null, true), null);
});

test('chartSeries: LeJEPA epochs mode plots predictor against SIGReg loss, not the zero validation', () => {
    const { chartSeries } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const s = chartSeries('epochs',
                          { epoch_losses: [0.9, 0.7, 0.5], epoch_validation_losses: [0, 0, 0] },
                          null,
                          { epoch_predictor_losses: [0.9, -1, 0.5], epoch_sigreg_losses: [0.02, -1, -0.001] },
                          true);
    assert.deepEqual(plain(s.train), [0.9, null, 0.5], 'an epoch that reported nothing is a gap');
    assert.deepEqual(plain(s.val), [0.02, null, -0.001], 'a negative SIGReg loss is plotted');
    assert.equal(s.trainName, 'Predictor');
    assert.equal(s.valName, 'SIGReg');
});

test('chartSeries: LeJEPA epochs mode before /metrics/lejepa answers plots the predictor loss alone', () => {
    const { chartSeries } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const s = chartSeries('epochs', { epoch_losses: [0.9, 0.7], epoch_validation_losses: [0, 0] }, null, null, true);
    assert.deepEqual(plain(s.train), [0.9, 0.7]);
    assert.deepEqual(plain(s.val), []);
    assert.equal(s.trainName, 'Predictor');
});

test('chartSeries: LeJEPA samples mode plots per-sample predictor loss with no second series', () => {
    const { chartSeries } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    const s = chartSeries('samples', null,
                          { records: [{ epoch: 1, sample: 1, loss: 0.8, validation_loss: 0 },
                                      { epoch: 1, sample: 2, loss: 0.7, validation_loss: 0 }] },
                          { epoch_predictor_losses: [], epoch_sigreg_losses: [] }, true);
    assert.deepEqual(plain(s.train), [0.8, 0.7]);
    assert.deepEqual(plain(s.val), []);
    assert.equal(s.trainName, 'Predictor');
});

// The dashboard swaps chatbot-only cards for LeJEPA ones; every element it writes must exist.
test('index.html: the LeJEPA cards and relabelled elements exist, marked for the objective swap', () => {
    const html = require('fs').readFileSync(
        require('path').resolve(__dirname, '..', '..', 'tizen-metrics-app', 'index.html'), 'utf8');
    ['loss-label', 'card-sigreg', 'sigreg-loss-value', 'masking-ratio-value', 'cosine-sim-value',
     'card-sigreg-variance', 'sigreg-variance-mean-value', 'sigreg-variance-stddev-value',
     'legend-train', 'legend-val'].forEach((id) => {
        assert.ok(html.includes('id="' + id + '"'), 'missing id ' + id);
    });
    const classOf = (id) => {
        const m = html.match(new RegExp('<[^>]*id="' + id + '"[^>]*>'));
        assert.ok(m, 'missing element ' + id);
        return m[0];
    };
    ['card-sigreg', 'card-sigreg-variance'].forEach((id) => {
        assert.ok(/class="[^"]*lejepa-only/.test(classOf(id)), id + ' must be lejepa-only');
    });
    ['card-val-loss', 'card-perplexity', 'card-gen-quality'].forEach((id) => {
        assert.ok(/class="[^"]*chatbot-only/.test(classOf(id)), id + ' must be chatbot-only');
    });
    const css = require('fs').readFileSync(
        require('path').resolve(__dirname, '..', '..', 'tizen-metrics-app', 'css', 'style.css'), 'utf8');
    assert.ok(/\.lejepa-only\s*\{[^}]*display:\s*none/.test(css), 'lejepa-only hidden by default');
    assert.ok(/\.objective-lejepa\s+\.chatbot-only\s*\{[^}]*display:\s*none/.test(css),
              'chatbot-only hidden in a LeJEPA session');
});

// TD-598: the stored poll setting. 0 = Auto (follow the throughput); a fixed interval is one of the
// Settings buttons; anything else (unset, or a value the old bug saved, TD-598) reads as Auto.
test('parsePollSetting (TD-598): the Settings buttons are fixed intervals, anything else is Auto', () => {
    const { parsePollSetting } = extractFunctions(APP_JS, ['parsePollSetting']);
    assert.equal(parsePollSetting('1000'), 1000);
    assert.equal(parsePollSetting('2000'), 2000);
    assert.equal(parsePollSetting('5000'), 5000);
    assert.equal(parsePollSetting('10000'), 10000);
    assert.equal(parsePollSetting('0'), 0);
    assert.equal(parsePollSetting(null), 0, 'unset: Auto');
    assert.equal(parsePollSetting('437'), 0, 'an adapted value the old bug saved: Auto');
    assert.equal(parsePollSetting('banana'), 0);
});

test('chartSeries (TD-600): the empty-state text follows the chart mode', () => {
    const { chartSeries } = extractFunctions(APP_JS, LEJEPA_HELPERS);
    assert.equal(chartSeries('samples', { epoch_losses: [] }, { records: [] }, null, false).emptyText,
                 'No sample data yet');
    assert.equal(chartSeries('epochs', { epoch_losses: [] }, null, null, false).emptyText, 'No epoch data yet');
    assert.equal(chartSeries('epochs', null, null, { epoch_predictor_losses: [0.5], epoch_sigreg_losses: [0.1] }, true)
        .emptyText, 'No epoch data yet');
});

// ---------------------------------------------------------------------------------------------
// TD-559: per-sample quality reports. Reports come oldest first, one per epoch, source ("loss":
// exp(-loss) each epoch; "generation": BLEU-4/100 once after training) and split; scores are in
// [0, 1], statistics null when not finite. The card shows the newest report's source and epoch.
// ---------------------------------------------------------------------------------------------

const SQ_HELPERS = ['fmt', 'toFloat32', 'latestSampleQuality', 'sampleQualityDisplay', 'sampleQualityDue', 'clipText'];
const rep = (epoch, source, split, mean) => ({ epoch, source, split, count: 10, mean, min: 0, p10: mean / 2,
                                                 median: mean, p90: mean, max: 1, lowest: [{ quality: 0.01 }] });

test('latestSampleQuality (TD-559): nothing reported is null', () => {
    const { latestSampleQuality } = extractFunctions(APP_JS, SQ_HELPERS);
    assert.equal(latestSampleQuality(null), null);
    assert.equal(latestSampleQuality({ reports: [] }), null);
    assert.equal(latestSampleQuality({}), null);
});

test('latestSampleQuality (TD-559): the newest report picks the source and epoch; both splits of it are found', () => {
    const { latestSampleQuality } = extractFunctions(APP_JS, SQ_HELPERS);
    const genTrain = rep(2, 'generation', 'train', 0.3);
    const genVal = rep(2, 'generation', 'validation', 0.2);
    const sq = latestSampleQuality({ reports: [rep(1, 'loss', 'train', 0.1), rep(2, 'loss', 'validation', 0.2),
                                              rep(2, 'loss', 'train', 0.25), genTrain, genVal] });
    assert.equal(sq.source, 'generation');
    assert.equal(sq.epoch, 2);
    assert.equal(sq.train.mean, 0.3);
    assert.equal(sq.validation.mean, 0.2);
    assert.equal(sq.lowestSplit, 'validation', 'the lowest pairs come from validation when there is one');
});

test('latestSampleQuality (TD-559): without a validation report the train one supplies the lowest pairs', () => {
    const { latestSampleQuality } = extractFunctions(APP_JS, SQ_HELPERS);
    const sq = latestSampleQuality({ reports: [rep(3, 'loss', 'train', 0.4)] });
    assert.equal(sq.validation, null);
    assert.equal(sq.lowestSplit, 'train');
    assert.equal(sq.lowest.length, 1);
});

test('sampleQualityDisplay (TD-559): scores on 0-100, nulls as the dash, the source labelled', () => {
    const { sampleQualityDisplay } = extractFunctions(APP_JS, SQ_HELPERS);
    const d = sampleQualityDisplay({ source: 'loss', epoch: 4,
                                     train: { mean: 0.0127, p10: null, median: 0.5 }, validation: null });
    assert.equal(d.label, 'LOSS · EPOCH 4');
    assert.equal(d.trainMean.text, '1.3');
    assert.ok(Math.abs(d.trainMean.score - 1.27) < 1e-9, 'the 0-100 score, for colouring');
    assert.equal(d.trainP10.text, '—');
    assert.equal(d.trainP10.score, null);
    assert.equal(d.trainMedian.text, '50.0');
    assert.equal(d.valMean.text, '—');
    assert.equal(sampleQualityDisplay({ source: 'generation', epoch: 9, train: null, validation: null }).label,
                 'GENERATION · EPOCH 9');
    const none = sampleQualityDisplay(null);
    assert.equal(none.label, 'NOT REPORTED');
    assert.equal(none.valMedian.text, '—');
});

test('sampleQualityDue (TD-559): first time, a new epoch, or 30 s later', () => {
    const { sampleQualityDue } = extractFunctions(APP_JS, SQ_HELPERS);
    assert.equal(sampleQualityDue(null, 1, 1000), true);
    assert.equal(sampleQualityDue({ epoch: 1, time: 1000 }, 1, 20000), false);
    assert.equal(sampleQualityDue({ epoch: 1, time: 1000 }, 2, 2000), true);
    assert.equal(sampleQualityDue({ epoch: 1, time: 1000 }, 1, 31000), true);
});

test('clipText (TD-559): long text is cut with an ellipsis, short text and nulls pass', () => {
    const { clipText } = extractFunctions(APP_JS, SQ_HELPERS);
    assert.equal(clipText('short', 10), 'short');
    assert.equal(clipText('abcdefghij', 10), 'abcdefghij');
    assert.equal(clipText('abcdefghijk', 10), 'abcdefghi…');
    assert.equal(clipText(null, 10), '');
    assert.equal(clipText(undefined, 10), '');
});
