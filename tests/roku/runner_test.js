'use strict';

// Self-tests for the Roku BrightScript test runner (TD-609): run_brs_tests.js must report a passing suite as
// passing, and a failing assertion, an interpreter crash or an empty suite as failing, naming what failed. Uses
// Node's built-in node:test; the runner itself needs the pinned brs-node package (`npm ci` in tests/roku/), and
// this file exits 77 (ctest's skip code here) without it.

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const HERE = __dirname;
const RUNNER = path.join(HERE, 'run_brs_tests.js');
const SELF = path.join(HERE, 'selftest');
const BRS_CLI = path.join(HERE, 'node_modules', '.bin', 'brs-cli');

if (!fs.existsSync(BRS_CLI)) {
    console.log('SKIP: brs-cli not installed (run `npm ci` in tests/roku/)');
    process.exit(77);
}

function runSuite(file, extra = []) {
    const r = spawnSync(process.execPath, [RUNNER, path.join(SELF, file), '--fixtures', path.join(SELF, 'fixtures'),
        '--logic', path.join(SELF, 'logic'), ...extra],
        { encoding: 'utf8', timeout: 120000 });
    return { code: r.status, out: (r.stdout || '') + (r.stderr || '') };
}

test('a suite whose assertions all hold passes, and reports each test', () => {
    const r = runSuite('pass_test.brs');
    assert.equal(r.code, 0, r.out);
    assert.match(r.out, /^ok 1 - strings and numbers$/m);
    assert.match(r.out, /^ok 2 - arrays and objects compare by value$/m);
    assert.match(r.out, /^1\.\.2$/m);
});

test('a failing assertion fails the run and names the test and the difference', () => {
    const r = runSuite('fail_test.brs');
    assert.equal(r.code, 1, r.out);
    assert.match(r.out, /^ok 1 - this one passes$/m);
    assert.match(r.out, /^not ok 2 - this one fails$/m);
    assert.match(r.out, /nested mismatch/);
    assert.match(r.out, /\[1,3\]/, 'shows what was expected');
});

test('an interpreter crash fails the run even though no assertion failed', () => {
    const r = runSuite('crash_test.brs');
    assert.equal(r.code, 1, r.out);
    assert.match(r.out, /crash|did not finish/i);
});

test('a suite with no tests fails', () => {
    const r = runSuite('empty_test.brs');
    assert.equal(r.code, 1, r.out);
    assert.match(r.out, /no tests/i);
});

test('fixtures are inlined and their Roku helpers are callable from BrightScript', () => {
    const r = runSuite('fixture_test.brs');
    assert.equal(r.code, 0, r.out);
    assert.match(r.out, /^ok 1 - fixtures are loaded and dispatchable$/m);
});

test('--tv runs the logic as a Roku does: Int() takes a Float (TD-619)', () => {
    const r = runSuite('tv_test.brs', ['--tv']);
    assert.equal(r.code, 0, r.out);
    assert.match(r.out, /^ok 1 - Int\(\) takes a Float$/m);
    assert.match(r.out, /^ok 2 - a number with a fraction is a Float$/m);
    assert.match(r.out, /as on a Roku/);
});

test('without --tv the Int() test fails: brs-cli differs from a Roku there', () => {
    const r = runSuite('tv_test.brs');
    assert.equal(r.code, 1, r.out);
    assert.match(r.out, /^not ok 1 - /m);
    assert.match(r.out, /^ok 2 - /m);
});

test('a missing test file is a usage error, not a pass', () => {
    const r = runSuite('no_such_test.brs');
    assert.equal(r.code, 2, r.out);
});

test('the runner loads the real app logic, not a copy', () => {
    const src = fs.readFileSync(RUNNER, 'utf8');
    assert.match(src, /roku-metrics-app/);
    assert.match(src, /source[\\/'", ]+logic/);
});

// run_bsc.js: BrighterScript's compiler over the whole app (syntax, undefined names, SceneGraph XML).
const RUN_BSC = path.join(HERE, 'run_bsc.js');
const APP = path.resolve(HERE, '..', '..', 'roku-metrics-app');

function runBsc(root) {
    const r = spawnSync(process.execPath, [RUN_BSC, ...(root ? ['--root', root] : [])], { encoding: 'utf8', timeout: 180000 });
    return { code: r.status, out: (r.stdout || '') + (r.stderr || '') };
}

test('run_bsc.js passes the real app', () => {
    const r = runBsc();
    assert.equal(r.code, 0, r.out);
});

test('run_bsc.js fails a copy of the app with a broken function, naming the file', () => {
    const copy = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'adai-bsc-'));
    try {
        fs.cpSync(APP, copy, { recursive: true });
        const clock = path.join(copy, 'source', 'logic', 'clock.brs');
        fs.writeFileSync(clock, fs.readFileSync(clock, 'utf8').replace('end function', 'end sub'));
        const r = runBsc(copy);
        assert.equal(r.code, 1, r.out);
        assert.match(r.out, /clock\.brs/);
        assert.ok(!fs.existsSync(path.join(APP, 'out')), 'bsc wrote nothing into the app folder');
    } finally {
        fs.rmSync(copy, { recursive: true, force: true });
    }
});
