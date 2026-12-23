#!/usr/bin/env node
'use strict';

// Checks roku-metrics-app with BrighterScript's compiler (TD-609): syntax, undefined names and the SceneGraph
// XML of every component, including the parts the off-device interpreter can't run.
//
//   node tests/roku/run_bsc.js [--root <app dir>]
//
// Uses the pinned bsc (`npm ci` in tests/roku/). It runs in a temporary directory, so its staging output never
// lands in the app or the checkout. Exit codes: 0 no diagnostics at error level; 1 errors (bsc's own list is
// printed); 2 a usage error; 77 bsc isn't installed (ctest reports a skip).

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const HERE = __dirname;
const BSC = path.join(HERE, 'node_modules', '.bin', 'bsc');
let root = path.resolve(HERE, '..', '..', 'roku-metrics-app');

const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--root' && argv[i + 1]) root = path.resolve(argv[++i]);
    else { console.error('usage: node run_bsc.js [--root <app dir>]'); process.exit(2); }
}
if (!fs.existsSync(path.join(root, 'manifest'))) { console.error(`no Roku app (manifest) in ${root}`); process.exit(2); }
if (!fs.existsSync(BSC)) { console.log('SKIP: bsc not installed (run `npm ci` in tests/roku/)'); process.exit(77); }

const work = fs.mkdtempSync(path.join(os.tmpdir(), 'adai-bsc-'));
try {
    const r = spawnSync(BSC, ['--rootDir', root, '--createPackage', 'false', '--stagingDir', path.join(work, 'stage'),
        '--files', 'manifest', 'source/**/*.brs', 'components/**/*', '--logLevel', 'error'],
    { cwd: work, encoding: 'utf8', timeout: 170000 });
    process.stdout.write((r.stdout || '') + (r.stderr || ''));
    if (r.status === 0) {
        console.log(`PASS bsc: no errors in ${root}`);
        process.exit(0);
    }
    console.log(`FAIL bsc: errors in ${root} (exit ${r.status ?? r.error})`);
    process.exit(1);
} finally {
    fs.rmSync(work, { recursive: true, force: true });
}
