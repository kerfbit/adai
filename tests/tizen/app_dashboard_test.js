'use strict';

// End-to-end tests of tizen-metrics-app/js/app.js's dashboard update: the real, unmodified file
// runs in a vm context whose document hands out a fake element for any id, whose fetch answers
// from a per-route table, and whose timers never fire on their own. DOMContentLoaded starts it
// with a stored session key, the first poll runs, and the test reads what landed in the DOM.

const test = require('node:test');
const assert = require('node:assert/strict');
const { createFakeElement, ClassList, runAppFile } = require('./dom_stub');

function flush() {
    return new Promise((resolve) => setImmediate(resolve));
}

async function runDashboard(sessionKey, routes) {
    const elements = {};
    const el = (id) => (elements[id] = elements[id] || createFakeElement({ id }));
    const docListeners = {};
    const requested = [];
    const charted = [];
    const document = {
        body: { classList: new ClassList() },
        getElementById: el,
        querySelectorAll: () => [],
        querySelector: () => null,
        createElement: () => createFakeElement(),
        addEventListener(type, cb) { (docListeners[type] = docListeners[type] || []).push(cb); },
    };
    const store = { adai_session_key: sessionKey };
    function TVNav() {}
    TVNav.prototype.refresh = function() { this.refreshes = (this.refreshes || 0) + 1; };
    TVNav.prototype.on = function() {};
    TVNav.prototype.focusById = function() {};
    function LossChart() {}
    LossChart.prototype.update = function(train, val, labels) {
        charted.push({ train: JSON.parse(JSON.stringify(train)),
                       val: JSON.parse(JSON.stringify(val)), labels });
    };
    const fetch = (url) => {
        const path = url.replace(/^http:\/\/[^/]+/, '');
        requested.push(path);
        const body = routes[path];
        if (body === undefined) return Promise.resolve({ ok: false, status: 404 });
        return Promise.resolve({ ok: true, json: () => Promise.resolve(body) });
    };
    runAppFile('tizen-metrics-app/js/app.js', {
        document,
        localStorage: { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = v; } },
        setInterval: () => 1,
        clearInterval: () => {},
        setTimeout: () => 1,
        clearTimeout: () => {},
        requestAnimationFrame: () => 1,
        cancelAnimationFrame: () => {},
        fetch,
        TVNav,
        LossChart,
        Promise,
    });
    (docListeners.DOMContentLoaded || []).forEach((cb) => cb());
    for (let i = 0; i < 10; i++) await flush();
    return { text: (id) => el(id).textContent, el, document, requested, charted };
}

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
    const d = await runDashboard(LEJEPA_KEY, lejepaRoutes);
    assert.ok(d.document.body.classList.contains('objective-lejepa'));
    assert.ok(d.requested.includes('/api/sessions/' + LEJEPA_KEY + '/metrics/lejepa'));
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
    const d = await runDashboard(LEJEPA_KEY, lejepaRoutes);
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
    const d = await runDashboard(LEJEPA_KEY, routes);
    const cls = d.el('loss-value').classList;
    assert.ok(!cls.contains('val-good') && !cls.contains('val-warn') && !cls.contains('val-error'));
});

test('chatbot session: keeps the chatbot layout and never asks for LeJEPA metrics', async () => {
    const key = '1-ai-machi';
    const d = await runDashboard(key, {
        ['/api/sessions/' + key + '/metrics/current']: {
            current_loss: 2.5, current_predictor_loss: -1, current_sigreg_loss: -1,
            current_validation_loss: 2.9, gradient_variance: 0.0002, weight_update_ratio: 0.001,
        },
        ['/api/sessions/' + key + '/epochs']: { epoch_losses: [3, 2.5], epoch_validation_losses: [3.2, 2.9] },
    });
    assert.ok(!d.document.body.classList.contains('objective-lejepa'));
    assert.ok(!d.requested.some((p) => p.indexOf('/metrics/lejepa') !== -1));
    assert.equal(d.text('val-loss-value'), '2.9000');
    assert.equal(d.text('gradient-variance-value'), '0.000200');
    assert.equal(d.text('weight-update-value'), '0.001000');
    const last = d.charted[d.charted.length - 1];
    assert.deepEqual(last.val, [3.2, 2.9]);
    assert.equal(d.text('legend-val'), '● Validation');
    assert.ok(d.el('loss-value').classList.contains('val-warn'));
});
