'use strict';

// TD-609: the shared dashboard fixtures (tests/fixtures/metrics_dashboard/), run against tizen-metrics-app's own
// helpers. The Roku app's tests run the same files (tests/roku/shared_fixtures_test.brs), so the two dashboards
// can't drift apart without one side failing. Each helper is extracted from the real app.js, unmodified, as in
// app_test.js. Node built-ins only, like the rest of tests/tizen/.

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { extractFunctions } = require('./dom_stub');
const { loadFixtures, jsonDifference } = require(path.join(__dirname, '..', 'fixtures', 'metrics_dashboard', 'load_fixtures.js'));

const APP_JS = 'tizen-metrics-app/js/app.js';
const fixtures = loadFixtures();

test('the shared fixtures are there, each with cases', () => {
    assert.ok(fixtures.length >= 10, `only ${fixtures.length} fixture files`);
    for (const f of fixtures) assert.ok(f.cases.length > 0, `${f.file} has no cases`);
});

test('every fixture names its Tizen helper (the Tizen app is the reference until the Roku port catches up)', () => {
    for (const f of fixtures) assert.ok(f.tizen && f.tizen.function, `${f.file} has no "tizen" helper`);
});

for (const f of fixtures.filter((x) => x.tizen)) {
    test(`${f.file}: ${f.tizen.function}() gives what the fixture says`, () => {
        const fns = extractFunctions(APP_JS, [f.tizen.function, ...(f.tizen.needs || [])]);
        const fn = fns[f.tizen.function];
        assert.equal(typeof fn, 'function', `${f.tizen.function} not found in app.js`);
        for (const c of f.cases) {
            const actual = JSON.parse(JSON.stringify(fn(...c.args) ?? null));
            const diff = jsonDifference(actual, c.expected);
            assert.equal(diff, null, `${c.name}: ${diff}\n  got ${JSON.stringify(actual)}`);
        }
    });
}

test('jsonDifference: equal JSON, within tolerance and ignoring key case, is no difference', () => {
    assert.equal(jsonDifference({ a: 64.99999761581421, B: [1, null] }, { a: 65, b: [1, null] }), null);
    assert.equal(jsonDifference({ a: 1, gone: undefined }, { a: 1 }), null);
    assert.notEqual(jsonDifference({ a: [1, 2] }, { a: [1, 3] }), null);
    assert.notEqual(jsonDifference('1', 1), null);
    assert.notEqual(jsonDifference([], null), null);
});
