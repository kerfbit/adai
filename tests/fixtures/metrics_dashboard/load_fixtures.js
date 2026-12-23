'use strict';

// Loads the shared dashboard fixtures (TD-609) for both test suites: tests/tizen/shared_fixtures_test.js runs
// them against tizen-metrics-app/js/app.js, and tests/roku/run_brs_tests.js inlines them for the BrightScript
// tests. Node built-ins only.
//
// A fixture file (*.json here) is one display helper's contract:
//   { "helper": "<name>", "description": "...",
//     "tizen": { "function": "<name in app.js>", "needs": ["<helpers it calls>"] } or null,
//     "roku":  "<function name in roku-metrics-app/source/logic/>" or null (not ported yet),
//     "cases": [ { "name": "...", "args": [...], "expected": ... } ] }
// Anywhere in "args" or "expected", { "$response": "<dir>/<file>" } is replaced by responses/<dir>/<file>.json
// (recorded from a real metrics_api_server by record_responses.sh, or hand-made under responses/handmade/), and
// an added "$field": "a.b.0" picks a part of it.
//
// Results are compared as JSON: a key whose value is undefined (JS) or invalid (BrightScript) counts as absent,
// object keys ignore case (BrightScript lower-cases literal keys), and numbers match within a relative 1e-6 (the
// server sends single-precision floats, so 0.65 arrives as 0.6499999761581421).

const fs = require('node:fs');
const path = require('node:path');

const FIXTURE_DIR = __dirname;

function pick(value, fieldPath, where) {
    if (!fieldPath) return value;
    for (const part of String(fieldPath).split('.')) {
        if (value === null || value === undefined || !(part in Object(value))) {
            throw new Error(`${where}: no field "${fieldPath}"`);
        }
        value = value[part];
    }
    return value;
}

function resolve(node, dir, where) {
    if (Array.isArray(node)) return node.map((v) => resolve(v, dir, where));
    if (node && typeof node === 'object') {
        if (typeof node.$response === 'string') {
            const file = path.join(dir, 'responses', node.$response + '.json');
            if (!fs.existsSync(file)) throw new Error(`${where}: no response file ${node.$response}.json`);
            // A hand-made response may itself refer to recorded ones.
            const loaded = resolve(JSON.parse(fs.readFileSync(file, 'utf8')), dir, `${where} (${node.$response})`);
            return pick(loaded, node.$field, `${where} (${node.$response})`);
        }
        const out = {};
        for (const [k, v] of Object.entries(node)) out[k] = resolve(v, dir, where);
        return out;
    }
    return node;
}

/** Every fixture in `dir` (default: this directory), sorted by file name, with references resolved. */
function loadFixtures(dir = FIXTURE_DIR) {
    return fs.readdirSync(dir).filter((f) => f.endsWith('.json')).sort().map((f) => {
        const raw = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
        for (const key of ['helper', 'cases']) {
            if (!(key in raw)) throw new Error(`${f}: missing "${key}"`);
        }
        return Object.assign(resolve(raw, dir, f), { file: f });
    });
}

/** Every response under `dir`/responses, keyed "<dir>/<file>" without .json, references resolved. */
function loadResponses(dir = FIXTURE_DIR) {
    const root = path.join(dir, 'responses');
    const out = {};
    const walk = (sub) => {
        for (const e of fs.readdirSync(path.join(root, sub), { withFileTypes: true })) {
            const rel = sub ? `${sub}/${e.name}` : e.name;
            if (e.isDirectory()) walk(rel);
            else if (e.name.endsWith('.json')) {
                const name = rel.slice(0, -'.json'.length);
                out[name] = resolve({ $response: name }, dir, name);
            }
        }
    };
    if (fs.existsSync(root)) walk('');
    return out;
}

/** JSON-style equality, as described above. Returns null when equal, else a short description of the first difference. */
function jsonDifference(actual, expected, at = '') {
    const norm = (v) => (v === undefined || (typeof v === 'number' && !Number.isFinite(v)) ? null : v);
    actual = norm(actual);
    expected = norm(expected);
    if (typeof actual === 'number' && typeof expected === 'number') {
        const scale = Math.max(1, Math.abs(expected));
        return Math.abs(actual - expected) <= 1e-6 * scale ? null : `${at || 'value'}: ${actual} != ${expected}`;
    }
    if (Array.isArray(actual) || Array.isArray(expected)) {
        if (!Array.isArray(actual) || !Array.isArray(expected)) return `${at || 'value'}: ${JSON.stringify(actual)} != ${JSON.stringify(expected)}`;
        if (actual.length !== expected.length) return `${at || 'value'}: length ${actual.length} != ${expected.length}`;
        for (let i = 0; i < actual.length; i++) {
            const d = jsonDifference(actual[i], expected[i], `${at}[${i}]`);
            if (d) return d;
        }
        return null;
    }
    if (actual && expected && typeof actual === 'object' && typeof expected === 'object') {
        const present = (o) => {
            const m = new Map();
            for (const [k, v] of Object.entries(o)) if (norm(v) !== null || v === null) m.set(k.toLowerCase(), v);
            return m;
        };
        const a = present(actual);
        const e = present(expected);
        for (const k of new Set([...a.keys(), ...e.keys()])) {
            const av = a.has(k) ? a.get(k) : null;
            const ev = e.has(k) ? e.get(k) : null;
            const d = jsonDifference(av, ev, at ? `${at}.${k}` : k);
            if (d) return d;
        }
        return null;
    }
    return actual === expected ? null : `${at || 'value'}: ${JSON.stringify(actual)} != ${JSON.stringify(expected)}`;
}

module.exports = { FIXTURE_DIR, loadFixtures, loadResponses, jsonDifference };
