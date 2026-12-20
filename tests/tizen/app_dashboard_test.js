'use strict';

// End-to-end tests of tizen-metrics-app/js/app.js: the real, unmodified file runs in a vm context
// whose document hands out a fake element for any id (plus the settings buttons parsed from the real
// index.html), whose fetch answers from a per-route table (or holds an answer until the test releases
// it), whose timers only fire when the test fires them, and whose TVNav stub lets the test press
// remote keys. DOMContentLoaded starts the app; the test reads what landed in the DOM.

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const { createFakeElement, ClassList, runAppFile } = require('./dom_stub');

const INDEX_HTML = fs.readFileSync(
    path.resolve(__dirname, '..', '..', 'tizen-metrics-app', 'index.html'), 'utf8');

const HOLD = Symbol('hold');

function flush() {
    return new Promise((resolve) => setImmediate(resolve));
}
async function settle() {
    for (let i = 0; i < 12; i++) await flush();
}

// The settings buttons as index.html declares them: data-interval / data-chart and their classes.
function settingsButtons() {
    const re = /<button class="([^"]*)" data-(interval|chart)="([^"]*)"/g;
    const buttons = [];
    let m;
    while ((m = re.exec(INDEX_HTML)) !== null) {
        const b = createFakeElement({ dataset: { ['data-' + m[2]]: m[3] } });
        m[1].split(/\s+/).forEach((c) => c && b.classList.add(c));
        b._kind = m[2];
        buttons.push(b);
    }
    return buttons;
}

async function startApp(opts) {
    opts = opts || {};
    const routes = opts.routes || {};
    const elements = {};
    const el = (id) => (elements[id] = elements[id] || createFakeElement({ id }));
    const docListeners = {};
    const requests = [];
    const held = {};
    const charted = [];
    const timers = [];
    let nextTimer = 1;
    const buttons = settingsButtons();
    const clock = { now: 1700000000000 };
    class FakeDate extends Date {
        static now() { return clock.now; }
    }
    // An element whose innerHTML reflects escaped textContent, so escapeHtml() really escapes.
    const createElement = () => {
        const e = createFakeElement();
        let text = '';
        Object.defineProperty(e, 'textContent', {
            get() { return text; },
            set(v) {
                text = String(v);
                e.innerHTML = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
            },
        });
        return e;
    };

    function selectButtons(selector, firstOnly) {
        const m = /^\.settings-btn(\.selected)?\[data-(interval|chart)\]$/.exec(selector);
        if (!m) return firstOnly ? null : [];
        const found = buttons.filter((b) => b._kind === m[2] && (!m[1] || b.classList.contains('selected')));
        return firstOnly ? (found[0] || null) : found;
    }

    const document = {
        body: { classList: new ClassList() },
        getElementById: el,
        querySelectorAll: (sel) => selectButtons(sel, false),
        querySelector: (sel) => selectButtons(sel, true),
        createElement,
        addEventListener(type, cb) { (docListeners[type] = docListeners[type] || []).push(cb); },
    };
    const store = Object.assign({}, opts.store);
    if (opts.key) store.adai_session_key = opts.key;

    const navHandlers = {};
    function TVNav() {}
    TVNav.prototype.refresh = function() {};
    TVNav.prototype.on = function(evt, cb) { (navHandlers[evt] = navHandlers[evt] || []).push(cb); };
    TVNav.prototype.focusById = function() {};
    function LossChart() {}
    LossChart.prototype.update = function(train, val, labels, emptyText) {
        charted.push({ train: JSON.parse(JSON.stringify(train || [])),
                       val: JSON.parse(JSON.stringify(val || [])), labels, emptyText });
    };
    function AbortController() {
        this.signal = { aborted: false };
    }
    AbortController.prototype.abort = function() { this.signal.aborted = true; };

    const addTimer = (kind) => (cb, delay) => {
        const t = { id: nextTimer++, cb, delay, kind, cleared: false };
        timers.push(t);
        return t.id;
    };
    const clearTimer = (id) => {
        const t = timers.find((x) => x.id === id);
        if (t) t.cleared = true;
    };

    const fetch = (url, init) => {
        const p = url.replace(/^http:\/\/[^/]+/, '');
        const rec = { path: p, signal: init && init.signal };
        requests.push(rec);
        const body = routes[p];
        if (body === HOLD) {
            return new Promise((resolve, reject) => {
                (held[p] = held[p] || []).push({ resolve, reject });
            });
        }
        if (body === undefined) return Promise.resolve({ ok: false, status: 404 });
        return Promise.resolve({ ok: true, json: () => Promise.resolve(body) });
    };

    runAppFile('tizen-metrics-app/js/app.js', {
        document,
        localStorage: { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } },
        setInterval: addTimer('interval'),
        clearInterval: clearTimer,
        setTimeout: addTimer('timeout'),
        clearTimeout: clearTimer,
        requestAnimationFrame: () => 1,
        cancelAnimationFrame: () => {},
        fetch,
        AbortController,
        TVNav,
        LossChart,
        Promise,
        Date: FakeDate,
    });
    (docListeners.DOMContentLoaded || []).forEach((cb) => cb());
    await settle();

    const d = {
        el, store, requests, charted, buttons, document, clock, routes,
        text: (id) => el(id).textContent,
        count: (p) => requests.filter((r) => r.path === p).length,
        activeTimers: () => timers.filter((t) => !t.cleared),
        // Fire every active timer with this delay (a timeout once; an interval stays active).
        async fire(delay) {
            const due = timers.filter((t) => !t.cleared && t.delay === delay);
            due.forEach((t) => { if (t.kind === 'timeout') t.cleared = true; });
            due.forEach((t) => t.cb());
            await settle();
        },
        async release(p, body) {
            const h = (held[p] || []).shift();
            h.resolve({ ok: true, json: () => Promise.resolve(body) });
            await settle();
        },
        async key(evt, arg) {
            (navHandlers[evt] || []).forEach((cb) => cb(arg));
            await settle();
        },
        async ok(target) {
            (navHandlers.ok || []).forEach((cb) => cb(target));
            target.click();
            await settle();
        },
        async click(id) {
            el(id).click();
            await settle();
        },
        intervalButton: (v) => buttons.find((b) => b.getAttribute('data-interval') === String(v)),
    };
    return d;
}

const isHidden = (d, id) => d.el(id).classList.contains('hidden');
const legacy = (p) => p.indexOf('/api/metrics/') === 0 || p.indexOf('/api/session/') === 0;

// ------------------------------------------------------------------------------------------------
// LeJEPA and chatbot layouts
// ------------------------------------------------------------------------------------------------

const LEJEPA_KEY = 'lejepa-world-model-v1';
const lejepaRoutes = {
    ['/api/sessions/' + LEJEPA_KEY + '/metrics/current']: {
        current_epoch: 3, total_epochs: 5, current_loss: 0.41, current_predictor_loss: 0.45,
        current_sigreg_loss: -0.0021, current_validation_loss: 0, current_perplexity: Math.exp(0.45),
        gradient_variance: 0, weight_update_ratio: 0, compute_time_ratio: 0.8, is_training: true,
    },
    ['/api/sessions/' + LEJEPA_KEY + '/epochs']: {
        epoch_losses: [0.9, 0.6, 0.45], epoch_validation_losses: [0, 0, 0],
    },
    ['/api/sessions/' + LEJEPA_KEY + '/metrics/lejepa']: {
        current_predictor_loss: 0.45, current_sigreg_loss: -0.0021,
        epoch_predictor_losses: [0.9, 0.6, 0.45], epoch_sigreg_losses: [0.05, 0.01, -0.0021],
        current_masking_ratio: 0.3, current_predictor_target_cosine_sim: 0.92,
        current_sigreg_variance_mean: 1.02, current_sigreg_variance_stddev: 0.04,
    },
};

test('LeJEPA session: switches to the world-model layout and fills its cards', async () => {
    const d = await startApp({ key: LEJEPA_KEY, routes: lejepaRoutes });
    assert.ok(d.document.body.classList.contains('objective-lejepa'));
    assert.equal(d.count('/api/sessions/' + LEJEPA_KEY + '/metrics/lejepa'), 1);
    assert.equal(d.text('loss-label'), 'PREDICTOR LOSS');
    assert.equal(d.text('loss-value'), '0.4100', 'the live per-sample predictor loss');
    assert.equal(d.text('sigreg-loss-value'), '-0.0021');
    assert.equal(d.text('cosine-sim-value'), '0.9200');
    assert.equal(d.text('masking-ratio-value'), '30.0%');
    assert.equal(d.text('sigreg-variance-mean-value'), '1.0200');
    assert.equal(d.text('sigreg-variance-stddev-value'), '0.0400');
    assert.equal(d.text('gradient-variance-value'), '—', 'placeholder zero, not measured');
    assert.equal(d.text('weight-update-value'), '—', 'placeholder zero, not measured');
    assert.equal(d.text('compute-ratio-value'), '80.0%');
});

test('LeJEPA session: the chart plots predictor against SIGReg loss, with matching legend', async () => {
    const d = await startApp({ key: LEJEPA_KEY, routes: lejepaRoutes });
    const last = d.charted[d.charted.length - 1];
    assert.deepEqual(last.train, [0.9, 0.6, 0.45]);
    assert.deepEqual(last.val, [0.05, 0.01, -0.0021]);
    assert.equal(d.text('legend-train'), '● Predictor');
    assert.equal(d.text('legend-val'), '● SIGReg');
});

test('LeJEPA session: the loss gets no cross-entropy colour band', async () => {
    const routes = Object.assign({}, lejepaRoutes);
    routes['/api/sessions/' + LEJEPA_KEY + '/metrics/current'] =
        Object.assign({}, lejepaRoutes['/api/sessions/' + LEJEPA_KEY + '/metrics/current'], { current_loss: 5.5 });
    const d = await startApp({ key: LEJEPA_KEY, routes });
    const cls = d.el('loss-value').classList;
    assert.ok(!cls.contains('val-good') && !cls.contains('val-warn') && !cls.contains('val-error'));
});

const CHAT_KEY = '1-ai-machi';
const chatRoutes = (current) => ({
    ['/api/sessions/' + CHAT_KEY + '/metrics/current']: Object.assign({
        current_loss: 2.5, current_predictor_loss: -1, current_sigreg_loss: -1,
        current_validation_loss: 2.9, gradient_variance: 0.0002, weight_update_ratio: 0.001,
    }, current),
    ['/api/sessions/' + CHAT_KEY + '/epochs']: { epoch_losses: [3, 2.5], epoch_validation_losses: [3.2, 2.9] },
    ['/api/sessions/' + CHAT_KEY + '/metrics/history?max_records=200']: { records: [] },
});

test('chatbot session: keeps the chatbot layout and never asks for LeJEPA metrics', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: chatRoutes() });
    assert.ok(!d.document.body.classList.contains('objective-lejepa'));
    assert.ok(!d.requests.some((r) => r.path.indexOf('/metrics/lejepa') !== -1));
    assert.equal(d.text('val-loss-value'), '2.9000');
    assert.equal(d.text('gradient-variance-value'), '0.000200');
    assert.equal(d.text('weight-update-value'), '0.001000');
    const last = d.charted[d.charted.length - 1];
    assert.deepEqual(last.val, [3.2, 2.9]);
    assert.equal(d.text('legend-val'), '● Validation');
    assert.ok(d.el('loss-value').classList.contains('val-warn'));
});

// ------------------------------------------------------------------------------------------------
// TD-598: the poll interval chosen in Settings, and Auto
// ------------------------------------------------------------------------------------------------

test('TD-598: index.html offers an Auto poll interval', () => {
    assert.ok(/data-interval="0"[^>]*>\s*Auto\s*</.test(INDEX_HTML), 'an Auto button with data-interval="0"');
});

test('TD-598: with Auto (the default) the interval follows the throughput', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: chatRoutes({ samples_per_second: 4 }) });
    assert.ok(d.activeTimers().some((t) => t.delay === 250), 'next poll in 1000 / 4 ms');
});

test('TD-598: a fixed interval chosen in Settings is not replaced by the throughput', async () => {
    const d = await startApp({ key: CHAT_KEY, store: { adai_poll: '5000' },
                               routes: chatRoutes({ samples_per_second: 4 }) });
    assert.ok(!d.activeTimers().some((t) => t.delay === 250), 'not adapted');
    assert.ok(d.activeTimers().some((t) => t.delay === 5000),
              'next poll in 5 s (the fetch timeouts were cleared when it answered)');
    assert.match(d.text('poll-interval-label'), /^Polling: 5\.00s/);
});

test('TD-598: saving Settings after the interval adapted keeps Auto, not the adapted value', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: chatRoutes({ samples_per_second: 4 }) });
    await d.key('blue');
    assert.ok(d.intervalButton(0).classList.contains('selected'), 'Auto is highlighted');
    await d.click('settings-save-btn');
    assert.equal(d.store.adai_poll, '0');
});

test('TD-598: saving Settings with a fixed interval keeps that interval', async () => {
    const d = await startApp({ key: CHAT_KEY, store: { adai_poll: '5000' },
                               routes: chatRoutes({ samples_per_second: 4 }) });
    await d.key('blue');
    assert.ok(d.intervalButton(5000).classList.contains('selected'));
    assert.ok(!d.intervalButton(0).classList.contains('selected'));
    await d.click('settings-save-btn');
    assert.equal(d.store.adai_poll, '5000');
});

test('TD-598: an interval saved by the old bug (no button of its own) reads as Auto', async () => {
    const d = await startApp({ key: CHAT_KEY, store: { adai_poll: '437' },
                               routes: chatRoutes({ samples_per_second: 4 }) });
    await d.key('blue');
    assert.ok(d.intervalButton(0).classList.contains('selected'));
    assert.ok(d.activeTimers().some((t) => t.delay === 250), 'and adapts');
});

test('TD-598: choosing 10 s in Settings polls every 10 s from then on, whatever the throughput', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: chatRoutes({ samples_per_second: 4 }) });
    await d.key('blue');
    await d.ok(d.intervalButton(10000));
    await d.click('settings-save-btn');
    assert.equal(d.store.adai_poll, '10000');
    const delays = d.activeTimers().map((t) => t.delay);
    assert.ok(delays.includes(10000), 'next poll in 10 s');
    assert.ok(!delays.includes(250), 'no adapted poll left behind');
});

// ------------------------------------------------------------------------------------------------
// TD-599: one poll at a time, stale answers dropped, requests aborted on timeout
// ------------------------------------------------------------------------------------------------

const CURRENT = '/api/sessions/' + CHAT_KEY + '/metrics/current';

test('TD-599: no second poll starts while one is in flight', async () => {
    const routes = chatRoutes();
    routes[CURRENT] = HOLD;
    const d = await startApp({ key: CHAT_KEY, routes });
    assert.equal(d.count(CURRENT), 1);
    await d.fire(2000);
    await d.fire(2000);
    assert.equal(d.count(CURRENT), 1, 'the interval timer must not start another poll');
    await d.key('green');
    assert.equal(d.count(CURRENT), 1, 'nor Green');
});

test('TD-599: the next poll is scheduled once the current one settles', async () => {
    const routes = chatRoutes();
    routes[CURRENT] = HOLD;
    const d = await startApp({ key: CHAT_KEY, routes });
    await d.release(CURRENT, { current_loss: 2.0 });
    assert.equal(d.text('loss-value'), '2.0000');
    await d.fire(2000);
    assert.equal(d.count(CURRENT), 2);
});

test('TD-599: a late answer for a session no longer watched is dropped', async () => {
    const routes = chatRoutes();
    routes[CURRENT] = HOLD;
    routes['/api/sessions'] = { sessions: [{ key: 'b-2', is_training: true, total_epochs: 0 }] };
    routes['/api/sessions/b-2/metrics/current'] = { current_loss: 1.0 };
    routes['/api/sessions/b-2/epochs'] = { epoch_losses: [1.0], epoch_validation_losses: [] };
    const d = await startApp({ key: CHAT_KEY, routes });
    await d.key('yellow');                       // open the picker
    const item = d.el('session-list')._children[0];
    assert.ok(item, 'the picker lists b-2');
    item.click();
    await settle();
    assert.equal(d.text('loss-value'), '1.0000');
    await d.release(CURRENT, { current_loss: 9.0 });
    assert.equal(d.text('loss-value'), '1.0000', 'the old session\'s answer must not overwrite b-2');
});

test('TD-599: a request that times out is aborted, not left running', async () => {
    const routes = chatRoutes();
    routes[CURRENT] = HOLD;
    const d = await startApp({ key: CHAT_KEY, routes });
    const rec = d.requests.find((r) => r.path === CURRENT);
    assert.ok(rec.signal, 'fetch gets an abort signal');
    assert.equal(rec.signal.aborted, false);
    await d.fire(5000);                          // the 5 s fetch timeout
    assert.equal(rec.signal.aborted, true);
});

// ------------------------------------------------------------------------------------------------
// TD-600: the chart's empty-state text follows the chart mode
// ------------------------------------------------------------------------------------------------

test('TD-600: samples mode tells the chart its empty state is about samples', async () => {
    const d = await startApp({ key: CHAT_KEY, store: { adai_chart: 'samples' }, routes: chatRoutes() });
    const last = d.charted[d.charted.length - 1];
    assert.equal(last.emptyText, 'No sample data yet');
});

test('TD-600: epochs mode keeps the epoch empty-state text', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: chatRoutes() });
    const last = d.charted[d.charted.length - 1];
    assert.equal(last.emptyText, 'No epoch data yet');
});

// ------------------------------------------------------------------------------------------------
// TD-601: Settings closed with no session selected goes back to the picker
// ------------------------------------------------------------------------------------------------

test('TD-601: Blue in the picker then Cancel returns to the picker', async () => {
    const d = await startApp({ routes: { '/api/sessions': { sessions: [] } } });
    assert.ok(!isHidden(d, 'session-picker-overlay'), 'no stored session: the picker is open');
    await d.key('blue');
    assert.ok(isHidden(d, 'session-picker-overlay'));
    assert.ok(!isHidden(d, 'settings-overlay'));
    await d.click('settings-cancel-btn');
    assert.ok(isHidden(d, 'settings-overlay'));
    assert.ok(!isHidden(d, 'session-picker-overlay'), 'back on the picker, not a dashboard with no session');
});

test('TD-601: Back from Settings with no session also returns to the picker', async () => {
    const d = await startApp({ routes: { '/api/sessions': { sessions: [] } } });
    await d.key('blue');
    await d.key('back');
    assert.ok(!isHidden(d, 'session-picker-overlay'));
});

test('TD-601: nothing ever reads the deprecated pre-session routes', async () => {
    const d = await startApp({ routes: { '/api/sessions': { sessions: [] } } });
    await d.key('blue');
    await d.click('settings-cancel-btn');
    await d.key('green');
    await d.key('blue');
    await d.key('back');
    await d.key('green');
    const old = d.requests.filter((r) => legacy(r.path)).map((r) => r.path);
    assert.deepEqual(old, []);
});

test('TD-601: Saving Settings with no session opens the picker once', async () => {
    const d = await startApp({ routes: { '/api/sessions': { sessions: [] } } });
    const before = d.count('/api/sessions');
    await d.key('blue');
    await d.click('settings-save-btn');
    assert.ok(!isHidden(d, 'session-picker-overlay'));
    assert.equal(d.count('/api/sessions') - before, 1, 'one session-list fetch, not two');
});

// ------------------------------------------------------------------------------------------------
// TD-559: per-sample quality reports (GET …/metrics/sample-quality)
// ------------------------------------------------------------------------------------------------

const SQ = '/api/sessions/' + CHAT_KEY + '/metrics/sample-quality';
const sqReport = (epoch, split, mean, lowest) => ({
    timestamp: 1793830000, epoch, source: 'loss', split, count: 40,
    mean, min: mean / 2, p10: mean * 0.7, median: mean * 1.1, p90: mean * 1.5, max: mean * 2, lowest: lowest || [],
});
const sqRoutes = (extra) => Object.assign(chatRoutes({ current_epoch: 2 }), {
    [SQ]: {
        session_key: CHAT_KEY, count: 4, reports: [
            sqReport(1, 'train', 0.2), sqReport(1, 'validation', 0.15),
            sqReport(2, 'train', 0.45),
            sqReport(2, 'validation', 0.05, [
                { quality: 0.011, input_text: '<b>bold</b> question', target_text: 'an answer' },
                { quality: 0.02, input_text: 'second', target_text: 'x'.repeat(500) },
            ]),
        ],
    },
}, extra);

test('TD-559: index.html has the sample-quality card and the lowest-pairs panel', () => {
    ['card-sample-quality', 'sq-source-label', 'sq-train-mean', 'sq-train-p10', 'sq-train-median',
     'sq-val-mean', 'sq-val-p10', 'sq-val-median', 'lowest-pairs-overlay', 'lowest-pairs-panel',
     'lowest-pairs-subtitle', 'lowest-pairs-list'].forEach((id) => {
        assert.ok(INDEX_HTML.includes('id="' + id + '"'), 'missing id ' + id);
    });
    const card = INDEX_HTML.match(/<[^>]*id="card-sample-quality"[^>]*>/)[0];
    assert.ok(/class="[^"]*focusable/.test(card), 'reachable with the remote');
    assert.ok(/class="[^"]*chatbot-only/.test(card), 'a LeJEPA pass sends no sample-quality reports');
});

test('TD-559: a chatbot session shows the latest epoch\'s train and validation scores on 0-100', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: sqRoutes() });
    assert.equal(d.count(SQ), 1);
    assert.equal(d.text('sq-source-label'), 'LOSS · EPOCH 2');
    assert.equal(d.text('sq-train-mean'), '45.0');
    assert.equal(d.text('sq-train-p10'), '31.5');
    assert.equal(d.text('sq-train-median'), '49.5');
    assert.equal(d.text('sq-val-mean'), '5.0');
    assert.ok(d.el('sq-train-mean').classList.contains('val-good'), '>= 30 is good, as for BLEU/ROUGE');
    assert.ok(d.el('sq-val-mean').classList.contains('val-error'), '< 10 is poor');
});

test('TD-559: the report is fetched again only when the epoch changes or 30 s have passed', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: sqRoutes() });
    await d.fire(2000);
    assert.equal(d.count(SQ), 1, 'same epoch, 2 s later: not again');
    d.routes['/api/sessions/' + CHAT_KEY + '/metrics/current'] =
        Object.assign({}, d.routes['/api/sessions/' + CHAT_KEY + '/metrics/current'], { current_epoch: 3 });
    await d.fire(2000);
    assert.equal(d.count(SQ), 2, 'a new epoch');
    await d.fire(2000);
    assert.equal(d.count(SQ), 2);
    d.clock.now += 30000;
    await d.fire(2000);
    assert.equal(d.count(SQ), 3, '30 s later');
});

test('TD-559: an older server without the route (404) leaves the dashboard working', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: chatRoutes() });   // no sample-quality route
    assert.equal(d.count(SQ), 1);
    assert.equal(d.text('loss-value'), '2.5000', 'the poll still succeeded');
    assert.ok(!d.requests.some((r) => r.path === '/api/sessions'), 'a 404 here is not a lost session (no picker)');
    assert.equal(d.text('sq-source-label'), 'NOT REPORTED');
    assert.equal(d.text('sq-val-mean'), '—');
});

test('TD-559: a failed refetch keeps the last report on screen', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: sqRoutes() });
    delete d.routes[SQ];
    d.clock.now += 30000;
    await d.fire(2000);
    assert.equal(d.count(SQ), 2);
    assert.equal(d.text('sq-train-mean'), '45.0');
});

test('TD-559: a LeJEPA session never asks for sample-quality reports', async () => {
    const d = await startApp({ key: LEJEPA_KEY, routes: lejepaRoutes });
    assert.ok(!d.requests.some((r) => r.path.indexOf('/metrics/sample-quality') !== -1));
});

test('TD-559: OK on the card lists the lowest-scoring pairs, escaped and clipped; Back closes it', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: sqRoutes() });
    await d.ok(d.el('card-sample-quality'));
    assert.ok(!isHidden(d, 'lowest-pairs-overlay'));
    assert.match(d.text('lowest-pairs-subtitle'), /validation/i);
    const items = d.el('lowest-pairs-list')._children;
    assert.equal(items.length, 2);
    assert.match(items[0].innerHTML, /1\.1/, 'the score on 0-100');
    assert.ok(items[0].innerHTML.includes('&lt;b&gt;bold&lt;/b&gt;'), 'input text escaped');
    assert.ok(!items[0].innerHTML.includes('<b>bold'), 'no markup from the server');
    assert.ok(items[0].className.includes('focusable'), 'each pair is reachable with the remote');
    assert.ok(!items[1].innerHTML.includes('x'.repeat(300)), 'long text clipped');
    assert.ok(items[1].innerHTML.includes('\u2026'));
    await d.key('back');
    assert.ok(isHidden(d, 'lowest-pairs-overlay'));
});

test('TD-559: the panel says so when no pairs were reported', async () => {
    const d = await startApp({ key: CHAT_KEY, routes: chatRoutes() });
    await d.ok(d.el('card-sample-quality'));
    assert.ok(!isHidden(d, 'lowest-pairs-overlay'));
    assert.match(d.el('lowest-pairs-list').innerHTML, /No pairs reported yet/);
});
