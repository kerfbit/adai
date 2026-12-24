/* ============================================================
   app.js — Main application controller
   ADAI Training Metrics Dashboard — Tizen TV
   ============================================================
   Polls the ADAI metrics REST API and updates the dashboard.
   API docs: /docs/TRAINING_METRICS_API.md
   ============================================================ */

// @adai-status: beta        (capped by TD-559 until its sample-quality view is checked on a TV; tests/tizen covers its helpers, the dashboard update, polling, Settings and sample quality, not the picker's rendering or the retry paths — see TECHNICAL_DEBT.md)
// @adai-version: 0.12.2
// @adai-reviewed: 2026-12-24

(function(window) {
    'use strict';

    /* -------------------------------------------------------
       Config & State
    ------------------------------------------------------- */
    var Config = {
        host:         localStorage.getItem('adai_host')     || '192.168.1.16',
        port:         localStorage.getItem('adai_port')     || '8081',
        /* TD-598: the interval chosen in Settings, 0 = Auto (follow the throughput); only this is
           stored. pollInterval is the interval in use: the fixed choice, or Auto's adapted one. */
        pollSetting:  parsePollSetting(localStorage.getItem('adai_poll')),
        pollInterval: 0,
        chartMode:    localStorage.getItem('adai_chart')    || 'epochs',
    };

    Config.pollInterval = Config.pollSetting || 2000;

    var State = {
        connected:        false,
        training:         false,
        settingsOpen:     false,
        pickerOpen:       false,
        pollTimer:        null,   /* the next poll's setTimeout (TD-599: one poll at a time) */
        pollInFlight:     false,
        pollGen:          0,      /* bumped by stopPolling(): answers from an older generation are dropped */
        pickerPollTimer:  null,
        retryCount:       0,
        maxRetry:         10,   // after this many failures, slow-poll at 5 s but keep trying
        currentMetrics:   null,
        epochLosses:      [],
        epochValLosses:   [],
        activeSessionKey: localStorage.getItem('adai_session_key') || null,
        objectiveLejepa:  false,  /* the layout currently shown: LeJEPA world model or chatbot */
        sampleQuality:    null,   /* TD-559: latestSampleQuality() of the last report fetched */
        sqFetch:          null,   /* {epoch, time} of the last sample-quality fetch */
        pairsOpen:        false,  /* the lowest-pairs panel */
    };

    /* -------------------------------------------------------
       DOM references
    ------------------------------------------------------- */
    var $ = function(id) { return document.getElementById(id); };

    var UI = {
        /* Header */
        sessionBadge:       $('session-badge'),
        connectionStatus:   $('connection-status'),
        connectionLabel:    $('connection-label'),
        clock:              $('clock'),

        /* Primary metrics */
        epochValue:         $('epoch-value'),
        epochSub:           $('epoch-sub'),
        epochProgressBar:   $('epoch-progress-bar'),
        sampleValue:        $('sample-value'),
        sampleSub:          $('sample-sub'),
        sampleProgressBar:  $('sample-progress-bar'),
        etaValue:           $('eta-value'),
        etaSub:             $('eta-sub'),
        throughputValue:    $('throughput-value'),

        /* Loss metrics */
        lossLabel:          $('loss-label'),
        lossValue:          $('loss-value'),
        runningLossValue:   $('running-loss-value'),
        bestEpochValue:     $('best-epoch-value'),
        valLossValue:       $('val-loss-value'),
        bestValLossValue:   $('best-val-loss-value'),
        runningValLossValue:$('running-val-loss-value'),

        /* LeJEPA world-model cards (shown instead of validation loss / perplexity) */
        sigregLossValue:    $('sigreg-loss-value'),
        cosineSimValue:     $('cosine-sim-value'),
        maskingRatioValue:  $('masking-ratio-value'),
        sigregVarMeanValue: $('sigreg-variance-mean-value'),
        sigregVarStdValue:  $('sigreg-variance-stddev-value'),
        legendTrain:        $('legend-train'),
        legendVal:          $('legend-val'),

        /* Per-sample quality (TD-559) */
        sqSourceLabel:      $('sq-source-label'),
        sqTrainMean:        $('sq-train-mean'),
        sqTrainP10:         $('sq-train-p10'),
        sqTrainMedian:      $('sq-train-median'),
        sqValMean:          $('sq-val-mean'),
        sqValP10:           $('sq-val-p10'),
        sqValMedian:        $('sq-val-median'),
        lowestPairsOverlay: $('lowest-pairs-overlay'),
        lowestPairsSubtitle:$('lowest-pairs-subtitle'),
        lowestPairsList:    $('lowest-pairs-list'),

        /* Aux metrics */
        lrValue:            $('lr-value'),
        perplexityValue:    $('perplexity-value'),
        gradNormValue:      $('grad-norm-value'),

        /* Validation perplexity & accuracy (TD-015) */
        valPerplexityValue: $('val-perplexity-value'),
        valAccuracyValue:   $('val-accuracy-value'),

        /* Generation quality (TD-016) */
        genQualityStatus:   $('gen-quality-status'),
        bleu4Value:         $('bleu4-value'),
        rouge1Value:        $('rouge1-value'),
        rouge2Value:        $('rouge2-value'),
        rougeLValue:        $('rougeL-value'),

        /* Advanced diagnostics (TD-013) */
        gradVarianceValue:  $('gradient-variance-value'),
        computeRatioValue:  $('compute-ratio-value'),
        weightUpdateValue:  $('weight-update-value'),
        saturationValue:    $('activation-saturation-value'),
        attnEntropyValue:   $('attention-entropy-value'),
        gateValuesValue:    $('gate-values-value'),  /* TD-341 */
        paddingEffValue:    $('padding-efficiency-value'),

        /* Adaptive gradient clipping (TD-017) */
        adaptiveClipValue:  $('adaptive-clip-value'),
        clipSpikesValue:    $('clip-spikes-value'),

        /* Session stats */
        totalSamplesValue:  $('total-samples-value'),
        sessionIdValue:     $('session-id-value'),
        totalTimeValue:     $('total-time-value'),
        bestEpochStatValue: $('best-epoch-stat-value'),

        /* Footer */
        lastUpdate:         $('last-update'),
        pollIntervalLabel:  $('poll-interval-label'),

        /* Overlays */
        settingsOverlay:      $('settings-overlay'),
        loadingOverlay:       $('loading-overlay'),
        loadingUrl:           $('loading-url'),
        sessionPickerOverlay: $('session-picker-overlay'),
        sessionList:          $('session-list'),
        sessionPickerSubtitle:$('session-picker-subtitle'),

        /* Settings inputs */
        apiHostInput:       $('api-host-input'),
        apiPortInput:       $('api-port-input'),
        settingsSaveBtn:    $('settings-save-btn'),
        settingsCancelBtn:  $('settings-cancel-btn'),
        apiUrlPreview:      $('api-url-preview'),
    };

    /* -------------------------------------------------------
       Utilities
    ------------------------------------------------------- */
    function apiBase() {
        return 'http://' + Config.host + ':' + Config.port;
    }

    /* TD-153: renderSessionList() and fetchAndRenderSessions()'s error path both
       concatenate externally-sourced strings (a session key from the server's
       /api/sessions response; apiBase()/err.message) directly into an HTML
       string before assigning it via .innerHTML — with no escaping, any HTML
       markup in those strings is parsed as real DOM, not displayed as text.
       Confirmed exploitable directly in a real browser: a session key of
       '<img src=x onerror="...">' had its onerror handler actually fire the
       moment the session list rendered. escapeHtml() leans on the DOM's own
       serializer (setting textContent then reading back innerHTML) rather than
       a hand-rolled replace() chain, so it can't itself miss a character class
       the browser's own parser cares about. */
    function escapeHtml(str) {
        var div = document.createElement('div');
        div.textContent = String(str);
        return div.innerHTML;
    }

    /* TD-620: x as the nearest 32-bit float. metrics_api_server stores metrics as floats and sends six decimals,
       so a loss stored as 2.3456499… arrives as 2.345650; rounding that text as a double shows 2.3457. The Roku
       app reads it back into the float (its ParseJson) and shows 2.3456, the owner's choice for both apps.
       Float32Array, not Math.fround(), for Tizen 3.0's ES5 WebKit. */
    function toFloat32(x) {
        return new Float32Array([x])[0];
    }

    /* A number to `decimals` places (4 by default), as toFixed; no value is the dash. A fraction goes through a
       32-bit float first (toFloat32()), as on the Roku, where every fraction the server sends is a Float and so is
       a Float times a whole number (a percentage); a whole number stays exact, past 2^24 too. */
    function fmt(val, decimals) {
        if (val === null || val === undefined || isNaN(val)) return '—';
        if (typeof val === 'number') {
            var x = (val % 1 === 0) ? val : toFloat32(val);
            return x.toFixed(decimals !== undefined ? decimals : 4);
        }
        return String(val);
    }

    /* TD-341: each decoder layer's tanh(gate) as "L0 0.25/— L1 —/-0.50" (world/memory, a path the layer
       lacks as —), or — when no layer has a gated path. Uses fmt(). */
    function gateSummary(world, memory) {
        world = world || [];
        memory = memory || [];
        var parts = [];
        var layers = Math.max(world.length, memory.length);
        for (var l = 0; l < layers; l++) {
            var w = world[l], m = memory[l];
            if ((w === null || w === undefined) && (m === null || m === undefined)) continue;
            parts.push('L' + l + ' ' + fmt(w, 2) + '/' + fmt(m, 2));
        }
        return parts.length ? parts.join(' ') : '—';
    }

    /* TD-598: the stored poll setting. 0 = Auto; a fixed interval is one of the Settings buttons.
       Anything else, unset or a value the old code saved after adapting (it stored the adapted
       interval as the user's choice), reads as Auto. */
    function parsePollSetting(stored) {
        var v = parseInt(stored, 10);
        return [1000, 2000, 5000, 10000].indexOf(v) !== -1 ? v : 0;
    }

    /* LeJEPA world-model sessions (--objective=lejepa, LeJEPATrainingPass.cpp). Such a pass pushes
       under the stable key "lejepa-<model>" and reports predictor_loss as its loss; it has no
       validation split (validation_loss 0, so the server's perplexity is exp(predictor_loss),
       meaningless here), sends gradient_variance/weight_update_ratio as literal 0, and reports
       SIGReg loss plus the advanced diagnostics only at epoch end (GET .../metrics/lejepa).
       current_predictor_loss stays -1 until the first epoch ends, hence the key check too. */
    function isLejepaSession(current, sessionKey) {
        if (current && typeof current.current_predictor_loss === 'number' &&
                current.current_predictor_loss >= 0) return true;
        return typeof sessionKey === 'string' && sessionKey.indexOf('lejepa-') === 0;
    }

    /* Display strings for the LeJEPA cards. SIGReg loss can be slightly negative (TD-503), so
       its -1 isn't a sentinel: a predictor loss >= 0 says the pair arrived. The cosine
       similarity's range [-1, 1] holds its own sentinel, so masking_ratio >= 0 says the
       advanced bundle arrived (the server gates on the same fields). Uses fmt(). */
    function lejepaDisplay(current, lejepa) {
        var hasPair = !!(current && current.current_predictor_loss >= 0);
        var hasAdv  = !!(lejepa && lejepa.current_masking_ratio >= 0);
        return {
            sigregLoss:     hasPair ? fmt(current.current_sigreg_loss) : '—',
            maskingRatio:   hasAdv ? fmt(lejepa.current_masking_ratio * 100, 1) + '%' : '—',
            cosineSim:      hasAdv ? fmt(lejepa.current_predictor_target_cosine_sim) : '—',
            varianceMean:   hasAdv ? fmt(lejepa.current_sigreg_variance_mean) : '—',
            varianceStddev: hasAdv ? fmt(lejepa.current_sigreg_variance_stddev) : '—',
        };
    }

    /* Gradient variance and weight update ratio. TD-132: a real 0 isn't "no data" for a chatbot
       session; a LeJEPA pass sends both as placeholder zeros, so they read as not measured.
       Uses fmt(). */
    function advancedText(current, lejepa) {
        if (lejepa) return { gradVariance: '—', weightUpdate: '—' };
        var wur = current.weight_update_ratio;
        return {
            gradVariance: fmt(current.gradient_variance, 6),
            weightUpdate: (wur != null && !isNaN(wur))
                ? (wur !== 0 && wur < 0.0001 ? wur.toExponential(3) : fmt(wur, 6))
                : '—',
        };
    }

    /* What the loss chart plots: {train, val, labels, trainName, valName}, or null with
       nothing to plot. A LeJEPA session's epoch_validation_losses are all 0, so its epochs
       view plots predictor against SIGReg loss from /metrics/lejepa (an epoch that reported
       neither, -1 predictor loss, is a gap) and its samples view the predictor loss alone. */
    function chartSeries(mode, epochData, historyData, lejepaData, lejepa) {
        var trainName = lejepa ? 'Predictor' : 'Train';
        var valName   = lejepa ? 'SIGReg'    : 'Validation';
        /* TD-600: what the chart says with nothing to plot follows the mode asked for */
        var emptyText = mode === 'samples' ? 'No sample data yet' : 'No epoch data yet';
        if (mode === 'samples' && historyData && historyData.records && historyData.records.length > 0) {
            var records = historyData.records;
            return {
                train: records.map(function(r) { return typeof r.loss === 'number' ? r.loss : null; }),
                /* validation_loss is 0 when not yet computed for that sample, and always for LeJEPA */
                val: lejepa ? [] : records.map(function(r) {
                    return (typeof r.validation_loss === 'number' && r.validation_loss > 0)
                        ? r.validation_loss : null;
                }),
                labels: records.map(function(r) { return 'E' + r.epoch + ':' + r.sample; }),
                trainName: trainName,
                valName: valName,
                emptyText: emptyText,
            };
        }
        if (lejepa && lejepaData && lejepaData.epoch_predictor_losses &&
                lejepaData.epoch_predictor_losses.length > 0) {
            var pred = lejepaData.epoch_predictor_losses;
            var sig  = lejepaData.epoch_sigreg_losses || [];
            return {
                train: pred.map(function(v) { return v >= 0 ? v : null; }),
                val: pred.map(function(v, i) {
                    return (v >= 0 && typeof sig[i] === 'number') ? sig[i] : null;
                }),
                labels: undefined,
                trainName: trainName,
                valName: valName,
                emptyText: emptyText,
            };
        }
        if (epochData) {
            return {
                train: epochData.epoch_losses || [],
                val: lejepa ? [] : (epochData.epoch_validation_losses || []),
                labels: undefined,
                trainName: trainName,
                valName: valName,
                emptyText: emptyText,
            };
        }
        return null;
    }

    /* TD-559: per-sample quality reports (GET .../metrics/sample-quality), oldest first, one per
       epoch, source ("loss": exp(-loss) every epoch; "generation": BLEU-4 / 100, once after
       training) and split ("train"/"validation"). Scores are in [0, 1], higher is better; a
       statistic that wasn't finite is null. The newest report picks the source and epoch shown; the
       lowest-scoring pairs come from its validation report when there is one. */
    function latestSampleQuality(data) {
        var reports = (data && data.reports) || [];
        if (reports.length === 0) return null;
        var newest = reports[reports.length - 1];
        var find = function(split) {
            for (var i = reports.length - 1; i >= 0; i--) {
                var r = reports[i];
                if (r.epoch === newest.epoch && r.source === newest.source && r.split === split) return r;
            }
            return null;
        };
        var train = find('train');
        var validation = find('validation');
        var from = validation || train || newest;
        return {
            source: newest.source,
            epoch: newest.epoch,
            train: train,
            validation: validation,
            lowestSplit: from.split,
            lowest: from.lowest || [],
        };
    }

    /* The card's strings, scores shown on 0-100 like BLEU/ROUGE (one decimal), with the 0-100
       score kept for applyGenQualColor(); a null statistic or missing split is the dash. Uses fmt(). */
    function sampleQualityDisplay(sq) {
        var cell = function(report, field) {
            var v = report ? report[field] : null;
            if (typeof v !== 'number' || !isFinite(v)) return { text: '—', score: null };
            return { text: fmt(v * 100, 1), score: v * 100 };
        };
        var t = sq ? sq.train : null;
        var v = sq ? sq.validation : null;
        return {
            label: sq ? String(sq.source).toUpperCase() + ' · EPOCH ' + sq.epoch : 'NOT REPORTED',
            trainMean: cell(t, 'mean'), trainP10: cell(t, 'p10'), trainMedian: cell(t, 'median'),
            valMean:   cell(v, 'mean'), valP10:   cell(v, 'p10'), valMedian:   cell(v, 'median'),
        };
    }

    /* Reports arrive once per epoch, so fetch on the first poll, when the epoch changes, or every
       30 s (a generation report comes after training, when the epoch no longer changes). */
    function sampleQualityDue(last, epoch, now) {
        if (!last) return true;
        return last.epoch !== epoch || now - last.time >= 30000;
    }

    /* Cut text to at most n characters, the last an ellipsis, for a 10-foot UI. */
    function clipText(str, n) {
        if (str === null || str === undefined) return '';
        str = String(str);
        return str.length <= n ? str : str.slice(0, n - 1) + '\u2026';
    }

    function fmtInt(val) {
        if (val === null || val === undefined || isNaN(val)) return '—';
        return Math.round(val).toLocaleString();
    }

    function fmtTime(seconds) {
        if (seconds === null || seconds === undefined || isNaN(seconds) || seconds < 0) return '—';
        seconds = Math.round(seconds);
        var h = Math.floor(seconds / 3600);
        var m = Math.floor((seconds % 3600) / 60);
        var s = seconds % 60;
        if (h > 0) return h + 'h ' + pad2(m) + 'm ' + pad2(s) + 's';
        if (m > 0) return pad2(m) + 'm ' + pad2(s) + 's';
        return s + 's';
    }

    function pad2(n) { return n < 10 ? '0' + n : String(n); }

    /* -------------------------------------------------------
       Dial Gauge helpers
    ------------------------------------------------------- */
    function gaugeArcPath(cx, cy, r, fromDeg, toDeg) {
        /* SVG sweep-flag=1 (CW in screen space) curves UPWARD through top of dial */
        var x1  = cx + r * Math.cos(fromDeg * Math.PI / 180);
        var y1  = cy - r * Math.sin(fromDeg * Math.PI / 180);
        var x2  = cx + r * Math.cos(toDeg   * Math.PI / 180);
        var y2  = cy - r * Math.sin(toDeg   * Math.PI / 180);
        var big = (fromDeg - toDeg > 180) ? 1 : 0;
        return 'M ' + x1.toFixed(2) + ' ' + y1.toFixed(2) +
               ' A ' + r + ' ' + r + ' 0 ' + big + ' 1 ' +
               x2.toFixed(2) + ' ' + y2.toFixed(2);
    }

    /* Build static gauge SVG into container div.
       ticks: [{val, label}] positioned within [min, max]. */
    function initGauge(containerId, min, max, warnThresh, errThresh, ticks) {
        var el = document.getElementById(containerId);
        if (!el) return;
        var cx = 100, cy = 92, R = 70;
        var wDeg = 180 - ((warnThresh - min) / (max - min)) * 180;
        var eDeg = 180 - ((errThresh  - min) / (max - min)) * 180;

        var tickSvg = '';
        if (ticks) {
            for (var i = 0; i < ticks.length; i++) {
                var pct = (ticks[i].val - min) / (max - min);
                var deg = 180 - pct * 180;
                var rad = deg * Math.PI / 180;
                var lx1 = cx + (R - 8)  * Math.cos(rad);
                var ly1 = cy - (R - 8)  * Math.sin(rad);
                var lx2 = cx + (R + 8)  * Math.cos(rad);
                var ly2 = cy - (R + 8)  * Math.sin(rad);
                var tx  = cx + (R + 20) * Math.cos(rad);
                var ty  = cy - (R + 20) * Math.sin(rad);
                tickSvg += '<line class="gauge-tick"' +
                    ' x1="' + lx1.toFixed(1) + '" y1="' + ly1.toFixed(1) + '"' +
                    ' x2="' + lx2.toFixed(1) + '" y2="' + ly2.toFixed(1) + '"/>';
                tickSvg += '<text x="' + tx.toFixed(1) + '" y="' + (ty + 5).toFixed(1) +
                    '" text-anchor="middle" class="gauge-tick-label">' + ticks[i].label + '</text>';
            }
        }

        el.innerHTML =
            '<svg viewBox="0 0 200 108" xmlns="http://www.w3.org/2000/svg">' +
            '<path class="gauge-band-green" d="' + gaugeArcPath(cx, cy, R, 180, wDeg) + '"/>' +
            '<path class="gauge-band-amber" d="' + gaugeArcPath(cx, cy, R, wDeg, eDeg)+ '"/>' +
            '<path class="gauge-band-red"   d="' + gaugeArcPath(cx, cy, R, eDeg, 0)   + '"/>' +
            '<g>' + tickSvg + '</g>' +
            '<line class="gauge-needle" id="' + containerId + '-needle"' +
              ' x1="' + cx + '" y1="' + cy + '" x2="' + (cx - R + 8) + '" y2="' + cy + '"/>' +
            '<circle class="gauge-center" cx="' + cx + '" cy="' + cy + '" r="6"/>' +
            '</svg>';
    }

    /* Rotate needle to current value */
    var gaugeState = {}; /* {containerId: {currentRad, animId}} */

    /* Ease-in-out (smoothstep) lerp */
    function easeInOut(t) {
        return t * t * (3 - 2 * t);
    }

    function setNeedleRad(needle, rad, cx, cy, R) {
        needle.setAttribute('x2', (cx + R * Math.cos(rad)).toFixed(2));
        needle.setAttribute('y2', (cy - R * Math.sin(rad)).toFixed(2));
    }

    function updateGauge(containerId, value, min, max) {
        var needle = document.getElementById(containerId + '-needle');
        if (!needle) return;
        var cx = 100, cy = 92, R = 63;
        var pct    = (value == null || isNaN(value)) ? 0
                   : Math.max(0, Math.min(1, (value - min) / (max - min)));
        var target = (1 - pct) * Math.PI; /* 180°→0° in radians */

        var gs = gaugeState[containerId];
        if (!gs) {
            gs = { currentRad: Math.PI, animId: null };
            gaugeState[containerId] = gs;
        }

        /* Cancel any running animation */
        if (gs.animId) {
            cancelAnimationFrame(gs.animId);
            gs.animId = null;
        }

        var startRad = gs.currentRad;
        var delta    = target - startRad;
        if (Math.abs(delta) < 0.001) return; /* nothing to animate */

        var duration = Math.min(800, Math.max(300, Math.abs(delta) / Math.PI * 900));
        var startTime = null;

        function step(ts) {
            if (!startTime) startTime = ts;
            var elapsed = ts - startTime;
            var t = Math.min(elapsed / duration, 1);
            var rad = startRad + delta * easeInOut(t);
            gs.currentRad = rad;
            setNeedleRad(needle, rad, cx, cy, R);
            if (t < 1) {
                gs.animId = requestAnimationFrame(step);
            } else {
                gs.animId = null;
            }
        }

        gs.animId = requestAnimationFrame(step);
    }

    /* -------------------------------------------------------
       Range-colour helpers
       applyRangeColor: green < warnThresh, amber < errThresh, else red
       applyLRColor:    green 1e-5..1e-3, amber nearby, else red
    ------------------------------------------------------- */
    /* Higher = better (BLEU/ROUGE, 0-100 since TD-380): green >= 30, amber >= 10, else red */
    function applyGenQualColor(el, val) {
        el.classList.remove('val-good', 'val-warn', 'val-error');
        if (val == null || isNaN(val) || val < 0) return;
        if      (val >= 30) el.classList.add('val-good');
        else if (val >= 10) el.classList.add('val-warn');
        else                 el.classList.add('val-error');
    }

    function applyRangeColor(el, val, warnThresh, errThresh) {
        el.classList.remove('val-good', 'val-warn', 'val-error');
        if (val == null || isNaN(val)) return;
        if (val < warnThresh)     el.classList.add('val-good');
        else if (val < errThresh) el.classList.add('val-warn');
        else                      el.classList.add('val-error');
    }

    function applyLRColor(el, lr) {
        el.classList.remove('val-good', 'val-warn', 'val-error');
        if (lr == null || isNaN(lr)) return;
        if (lr >= 1e-5 && lr <= 1e-3)     el.classList.add('val-good');
        else if (lr > 0  && lr <= 1e-2)   el.classList.add('val-warn');
        else                              el.classList.add('val-error');
    }

    function fmtLR(lr) {
        if (!lr && lr !== 0) return '—';
        /* Scientific notation for very small values */
        if (lr < 0.0001) return lr.toExponential(3);
        return lr.toFixed(7).replace(/0+$/, '').replace(/\.$/, '');
    }

    function nowString() {
        var d = new Date();
        return d.toLocaleTimeString();
    }

    function flash(el) {
        if (!el) return;
        el.classList.remove('flash');
        /* Force reflow */
        void el.offsetWidth;
        el.classList.add('flash');
    }

    /* -------------------------------------------------------
       Clock
    ------------------------------------------------------- */
    /* HH:MM:SS. TD-609: a helper of its own, so the shared fixtures can hold the Roku app's
       clockText() (roku-metrics-app/source/logic/clock.brs) to the same format. */
    function clockText(h, m, s) {
        return pad2(h) + ':' + pad2(m) + ':' + pad2(s);
    }

    function updateClock() {
        var d = new Date();
        UI.clock.textContent = clockText(d.getHours(), d.getMinutes(), d.getSeconds());
    }

    setInterval(updateClock, 1000);
    updateClock();

    /* -------------------------------------------------------
       Connection status
    ------------------------------------------------------- */
    function setConnected(status, label) {
        UI.connectionStatus.className = 'status-dot ' + status;
        UI.connectionLabel.textContent = label;
    }

    /* -------------------------------------------------------
       Fetch helpers
    ------------------------------------------------------- */
    function fetchJSON(endpoint, timeout) {
        timeout = timeout || 5000;
        var url = apiBase() + endpoint;

        /* TD-599: abort the request on timeout where the runtime has AbortController, so a
           stalled request doesn't keep its connection; the reject alone is the fallback. */
        var controller = (typeof AbortController === 'function') ? new AbortController() : null;
        var init = { mode: 'cors', cache: 'no-cache' };
        if (controller) init.signal = controller.signal;

        return new Promise(function(resolve, reject) {
            var abortTimer = setTimeout(function() {
                if (controller) controller.abort();
                reject(new Error('Timeout: ' + url));
            }, timeout);

            fetch(url, init)
                .then(function(r) {
                    clearTimeout(abortTimer);
                    if (!r.ok) throw new Error('HTTP ' + r.status);
                    return r.json();
                })
                .then(resolve)
                .catch(function(err) {
                    clearTimeout(abortTimer);
                    reject(err);
                });
        });
    }

    /* -------------------------------------------------------
       Dashboard update
    ------------------------------------------------------- */
    /* Swap the card layout between a chatbot and a LeJEPA world-model session. Hidden cards
       leave D-pad navigation at nav.refresh(); not while an overlay owns the nav scope. */
    function setObjective(lejepa) {
        if (lejepa === State.objectiveLejepa) return;
        State.objectiveLejepa = lejepa;
        document.body.classList.toggle('objective-lejepa', lejepa);
        setText(UI.lossLabel, lejepa ? 'PREDICTOR LOSS' : 'TRAINING LOSS');
        if (!State.settingsOpen && !State.pickerOpen) nav.refresh();
    }

    function applyMetrics(current, epochData, historyData, lejepaData) {
        var lejepa = isLejepaSession(current, State.activeSessionKey);
        setObjective(lejepa);

        /* --- Sample progress --- */
        var sample    = current.current_sample  || 0;
        var totSample = current.total_samples   || 0;
        var samplePct = totSample > 0 ? (sample / totSample) : 0;

        setText(UI.sampleValue, totSample > 0 ? fmtInt(sample) + ' / ' + fmtInt(totSample) : fmtInt(sample));
        setText(UI.sampleSub,   (totSample > 0 ? Math.round(samplePct * 100) + '% —' : '') + ' total: ' + fmtInt(current.total_samples_trained));
        UI.sampleProgressBar.style.width = Math.min(samplePct * 100, 100) + '%';

        /* --- Epoch progress --- */
        var epoch     = current.current_epoch      || 0;
        var totEpoch  = current.total_epochs       || 0;
        var epochPct  = totEpoch > 0 ? (((Math.max(0, epoch - 1) + samplePct) / totEpoch) * 100) : 0;

        setText(UI.epochValue, totEpoch > 0 ? epoch + ' / ' + totEpoch : fmt(epoch, 0));
        setText(UI.epochSub,   totEpoch > 0 ? Math.round(epochPct) + '%  complete' : 'Epoch ' + epoch);
        UI.epochProgressBar.style.width = Math.min(epochPct, 100) + '%';

        /* --- ETA & time --- */
        setText(UI.etaValue, fmtTime(current.estimated_time_remaining_seconds));
        setText(UI.etaSub,   'Elapsed: ' + fmtTime(current.total_training_time_seconds));

        /* --- Throughput --- */
        var sps = current.samples_per_second;
        setText(UI.throughputValue, sps ? fmt(sps, 3) : '—');
        adaptPollInterval(sps);

        /* --- Loss --- */
        setText(UI.lossValue,          fmt(current.current_loss));
        setText(UI.runningLossValue,   fmt(current.running_loss));
        setText(UI.bestEpochValue,     fmt(current.best_epoch, 0));
        /* The bands are for token cross-entropy; a LeJEPA embedding-space loss has no such scale */
        if (lejepa) UI.lossValue.classList.remove('val-good', 'val-warn', 'val-error');
        else        applyRangeColor(UI.lossValue, current.current_loss, 2.0, 4.0);
        updateGauge('gauge-loss', current.current_loss, 0, 6);

        /* --- Validation Loss --- */
        setText(UI.valLossValue,           fmt(current.current_validation_loss));
        setText(UI.bestValLossValue,       fmt(current.best_validation_loss));
        setText(UI.runningValLossValue,    fmt(current.running_validation_loss));
        applyRangeColor(UI.valLossValue, current.current_validation_loss, 2.5, 5.0);

        /* --- LeJEPA: SIGReg loss and advanced diagnostics (per epoch) --- */
        if (lejepa) {
            var lj = lejepaDisplay(current, lejepaData);
            setText(UI.sigregLossValue,    lj.sigregLoss);
            setText(UI.cosineSimValue,     lj.cosineSim);
            setText(UI.maskingRatioValue,  lj.maskingRatio);
            setText(UI.sigregVarMeanValue, lj.varianceMean);
            setText(UI.sigregVarStdValue,  lj.varianceStddev);
        }

        /* --- Aux --- */
        setText(UI.lrValue,            fmtLR(current.current_learning_rate));
        setText(UI.perplexityValue,    fmt(current.current_perplexity, 2));
        setText(UI.gradNormValue,      fmt(current.current_gradient_norm, 4));
        applyLRColor(UI.lrValue,          current.current_learning_rate);
        applyRangeColor(UI.perplexityValue, current.current_perplexity,    50,  500);
        applyRangeColor(UI.gradNormValue,   current.current_gradient_norm, 1.0, 10.0);
        updateGauge('gauge-perplexity', current.current_perplexity,    0, 750);
        updateGauge('gauge-grad-norm',  current.current_gradient_norm, 0,  20);

        /* --- Validation Perplexity & Accuracy (TD-015) --- */
        var valPerplx = current.current_validation_perplexity;
        setText(UI.valPerplexityValue, (valPerplx && valPerplx > 0) ? fmt(valPerplx, 2) : '—');
        var valAcc = current.current_validation_accuracy;
        setText(UI.valAccuracyValue, (valAcc !== undefined && valAcc !== null && valAcc >= 0) ? fmt(valAcc * 100, 1) + '%' : '—');

        /* --- Advanced Diagnostics (TD-013) --- */
        var adv = advancedText(current, lejepa);
        setText(UI.gradVarianceValue, adv.gradVariance);
        var ctr = current.compute_time_ratio;
        setText(UI.computeRatioValue, (ctr != null && !isNaN(ctr)) ? fmt(ctr * 100, 1) + '%' : '—');
        /* TD-132: a genuine weight_update_ratio of 0 is shown, not read as "no data" (advancedText) */
        setText(UI.weightUpdateValue, adv.weightUpdate);

        /* --- Activation Saturation (TD-013) --- */
        var sat = current.activation_saturation_ratio;
        var satStr = (sat !== null && sat !== undefined && sat >= 0)
            ? fmt(sat * 100, 1) + '%'
            : '—';
        setText(UI.saturationValue, satStr);
        applyRangeColor(UI.saturationValue, sat, 0.20, 0.50);

        /* --- Attention Entropy (TD-013) --- */
        var ent = current.attention_entropy;
        var entStr = (ent !== null && ent !== undefined && ent >= 0)
            ? fmt(ent, 4)
            : '—';
        setText(UI.attnEntropyValue, entStr);
        /* High entropy = spread/uniform attention (good). Low entropy = spiky/concentrated.
           Amber below 0.5 nats, red below 0.1 nats (possible attention collapse). */
        if (UI.attnEntropyValue && ent >= 0) {
            UI.attnEntropyValue.classList.remove('val-good', 'val-warn', 'val-error');
            if      (ent >= 0.5) UI.attnEntropyValue.classList.add('val-good');
            else if (ent >= 0.1) UI.attnEntropyValue.classList.add('val-warn');
            else                 UI.attnEntropyValue.classList.add('val-error');
        }

        /* --- Gates (TD-341): a gate near 0 means its path isn't learning --- */
        setText(UI.gateValuesValue, gateSummary(current.world_model_gates, current.memory_gates));

        /* --- Batch Padding Efficiency --- */
        var padEff = current.current_padding_efficiency;
        var padEffStr = (padEff !== null && padEff !== undefined && padEff >= 0)
            ? fmt(padEff * 100, 1) + '%'
            : '—';
        setText(UI.paddingEffValue, padEffStr);
        /* Higher efficiency is better: green >= 85%, amber >= 60%, red below 60% */
        if (UI.paddingEffValue && padEff >= 0) {
            UI.paddingEffValue.classList.remove('val-good', 'val-warn', 'val-error');
            if      (padEff >= 0.85) UI.paddingEffValue.classList.add('val-good');
            else if (padEff >= 0.60) UI.paddingEffValue.classList.add('val-warn');
            else                     UI.paddingEffValue.classList.add('val-error');
        }

        /* --- Adaptive Gradient Clipping (TD-017) --- */
        var clipThresh = current.current_adaptive_clip_threshold;
        var clipActive = (clipThresh !== null && clipThresh !== undefined && clipThresh >= 0);
        setText(UI.adaptiveClipValue, clipActive ? fmt(clipThresh, 4) : '—');
        /* Reasonable range: green 0.5–4.0, amber 4.0–8.0, red > 8.0 or near-zero */
        if (UI.adaptiveClipValue) {
            UI.adaptiveClipValue.classList.remove('val-good', 'val-warn', 'val-error');
            if (clipActive) {
                if      (clipThresh >= 0.3 && clipThresh <= 4.0) UI.adaptiveClipValue.classList.add('val-good');
                else if (clipThresh > 4.0  && clipThresh <= 8.0) UI.adaptiveClipValue.classList.add('val-warn');
                else                                              UI.adaptiveClipValue.classList.add('val-error');
            }
        }
        var clipSpikes = current.current_adaptive_clip_spikes;
        var spikesActive = (clipSpikes !== null && clipSpikes !== undefined);
        setText(UI.clipSpikesValue, spikesActive ? fmtInt(clipSpikes) : '—');
        /* Zero spikes = green, a few = amber, many = red */
        if (UI.clipSpikesValue && spikesActive) {
            UI.clipSpikesValue.classList.remove('val-good', 'val-warn', 'val-error');
            if      (clipSpikes === 0)  UI.clipSpikesValue.classList.add('val-good');
            else if (clipSpikes <= 5)   UI.clipSpikesValue.classList.add('val-warn');
            else                        UI.clipSpikesValue.classList.add('val-error');
        }

        /* --- Generation Quality (TD-016) --- */
        var bleu4  = current.current_bleu4;
        var rouge1 = current.current_rouge1;
        var rouge2 = current.current_rouge2;
        var rougeL = current.current_rougeL;
        var genEnabled = (bleu4 !== undefined && bleu4 !== null && bleu4 >= 0);

        if (UI.genQualityStatus) {
            UI.genQualityStatus.textContent = genEnabled ? 'ENABLED' : 'DISABLED';
            UI.genQualityStatus.className = 'gen-quality-badge ' + (genEnabled ? 'enabled' : 'disabled');
        }

        if (genEnabled) {
            /* 0-100 scale (TD-380): two decimals */
            setText(UI.bleu4Value,  fmt(bleu4,  2));
            setText(UI.rouge1Value, fmt(rouge1, 2));
            setText(UI.rouge2Value, fmt(rouge2, 2));
            setText(UI.rougeLValue, fmt(rougeL, 2));
            /* Higher BLEU/ROUGE is better: green > 0.3, amber > 0.1, red below 0.1 */
            applyGenQualColor(UI.bleu4Value,  bleu4);
            applyGenQualColor(UI.rouge1Value, rouge1);
            applyGenQualColor(UI.rouge2Value, rouge2);
            applyGenQualColor(UI.rougeLValue, rougeL);
        } else {
            setText(UI.bleu4Value,  '—');
            setText(UI.rouge1Value, '—');
            setText(UI.rouge2Value, '—');
            setText(UI.rougeLValue, '—');
            [UI.bleu4Value, UI.rouge1Value, UI.rouge2Value, UI.rougeLValue].forEach(function(el) {
                if (el) el.classList.remove('val-good', 'val-warn', 'val-error');
            });
        }

        /* --- Session stats --- */
        setText(UI.totalSamplesValue,  fmtInt(current.total_samples_trained));
        setText(UI.sessionIdValue,     fmt(current.session_id, 0));
        setText(UI.totalTimeValue,     fmtTime(current.total_training_time_seconds));
        setText(UI.bestEpochStatValue, fmt(current.best_epoch, 0));

        /* --- Session badge --- */
        var badgeKey = State.activeSessionKey || ('SESSION ' + (current.session_id || '—'));
        if (current.is_training) {
            UI.sessionBadge.textContent = badgeKey + '  ACTIVE';
            UI.sessionBadge.className   = 'badge badge-active';
        } else {
            UI.sessionBadge.textContent = badgeKey + '  IDLE';
            UI.sessionBadge.className   = 'badge badge-done';
        }

        /* --- Chart --- */
        var series = chartSeries(Config.chartMode, epochData, historyData, lejepaData, lejepa);
        if (chart && series) chart.update(series.train, series.val, series.labels, series.emptyText);
        setText(UI.legendTrain, '\u25CF ' + (series ? series.trainName : (lejepa ? 'Predictor' : 'Train')));
        setText(UI.legendVal,   '\u25CF ' + (series ? series.valName   : (lejepa ? 'SIGReg' : 'Validation')));

        /* Footer */
        UI.lastUpdate.textContent = 'Last update: ' + nowString();
    }

    function applySampleQuality() {
        var d = sampleQualityDisplay(State.sampleQuality);
        setText(UI.sqSourceLabel, d.label);
        [[UI.sqTrainMean, d.trainMean], [UI.sqTrainP10, d.trainP10], [UI.sqTrainMedian, d.trainMedian],
         [UI.sqValMean, d.valMean], [UI.sqValP10, d.valP10], [UI.sqValMedian, d.valMedian]].forEach(function(c) {
            if (!c[0]) return;
            setText(c[0], c[1].text);
            applyGenQualColor(c[0], c[1].score);
        });
    }

    /* TD-559: the lowest-scoring pairs of the latest report, one focusable item each; Back closes. */
    function openLowestPairs() {
        var sq = State.sampleQuality;
        State.pairsOpen = true;
        UI.lowestPairsOverlay.classList.remove('hidden');
        UI.lowestPairsSubtitle.textContent = sq
            ? String(sq.source).toUpperCase() + ' · epoch ' + sq.epoch + ' · ' + sq.lowestSplit + ' split, lowest first'
            : 'No report yet';
        var list = UI.lowestPairsList;
        list.innerHTML = '';
        var pairs = sq ? sq.lowest : [];
        var panel = document.getElementById('lowest-pairs-panel');
        nav.refresh(panel);
        if (pairs.length === 0) {
            list.innerHTML = '<div class="session-empty">No pairs reported yet.</div>';
            return;
        }
        pairs.forEach(function(pair, i) {
            var el = document.createElement('div');
            el.id        = 'pair-item-' + i;
            el.className = 'pair-item focusable';
            el.tabIndex  = 0;
            el.innerHTML =
                '<div class="pair-score">' + fmt(pair.quality * 100, 1) + '</div>' +
                '<div class="pair-body">' +
                  '<div class="pair-line"><span class="pair-label">IN</span>' + escapeHtml(clipText(pair.input_text, 160)) + '</div>' +
                  '<div class="pair-line"><span class="pair-label">OUT</span>' + escapeHtml(clipText(pair.target_text, 160)) + '</div>' +
                '</div>';
            list.appendChild(el);
        });
        /* As for the session picker: measure after the next paint (Tizen's WebKit) */
        requestAnimationFrame(function() {
            nav.refresh(panel);
            nav.focusById('pair-item-0');
        });
    }

    function closeLowestPairs() {
        State.pairsOpen = false;
        UI.lowestPairsOverlay.classList.add('hidden');
        nav.refresh();
        nav.focusById('card-sample-quality');
    }

    function setText(el, val) {
        if (!el) return;
        var s = (val === null || val === undefined) ? '—' : String(val);
        if (el.textContent !== s) {
            el.textContent = s;
            flash(el);
        }
    }

    /* -------------------------------------------------------
       Polling
    ------------------------------------------------------- */
    /* TD-599: polls run one at a time. The next one is scheduled when the current one settles
       (scheduleNextPoll()), a poll asked for while one is in flight (Green) is skipped, and
       stopPolling() bumps State.pollGen so an answer for a session no longer watched is dropped.
       TD-601: only session-scoped routes are read; with no session there is nothing to poll. */
    function poll() {
        var key = State.activeSessionKey;
        if (!key || State.pollInFlight) return;
        State.pollInFlight = true;
        var gen  = State.pollGen;
        var base = '/api/sessions/' + key;

        var p1 = fetchJSON(base + '/metrics/current');
        var p2 = fetchJSON(base + '/epochs').catch(function() { return null; });
        /* Only fetch per-sample history when the chart is in samples mode */
        var p3 = Config.chartMode === 'samples'
            ? fetchJSON(base + '/metrics/history?max_records=200')
            : Promise.resolve(null);

        /* A LeJEPA session's SIGReg loss history and advanced diagnostics live on their own route */
        var p4 = p1.then(function(current) {
            if (!isLejepaSession(current, key)) return null;
            return fetchJSON(base + '/metrics/lejepa').catch(function() { return null; });
        });

        /* TD-559: a chatbot session's sample-quality reports, now and then. undefined = not
           fetched this time or failed (a 404 from an older server too): keep what is shown. */
        var p5 = p1.then(function(current) {
            if (isLejepaSession(current, key)) return undefined;
            if (!sampleQualityDue(State.sqFetch, current.current_epoch, Date.now())) return undefined;
            State.sqFetch = { epoch: current.current_epoch, time: Date.now() };
            return fetchJSON(base + '/metrics/sample-quality').catch(function() { return undefined; });
        });

        Promise.all([p1, p2, p3, p4, p5])
            .then(function(results) {
                if (gen !== State.pollGen) return;
                State.retryCount = 0;   /* also ends the slow-retry delay (nextPollDelay()) */
                State.connected  = true;
                setConnected('connected', 'Connected');

                if (UI.loadingOverlay) {
                    UI.loadingOverlay.classList.add('hidden');
                }

                applyMetrics(results[0], results[1], results[2], results[3]);
                if (results[4] !== undefined) State.sampleQuality = latestSampleQuality(results[4]);
                applySampleQuality();
            })
            .catch(function(err) {
                if (gen !== State.pollGen) return;
                State.connected = false;

                /* Session evicted on server — re-open picker */
                if (err.message && err.message.indexOf('HTTP 404') !== -1) {
                    setConnected('disconnected', 'Session lost');
                    openPicker();
                    return;
                }

                State.retryCount++;

                if (State.retryCount < State.maxRetry) {
                    // Fast-retry phase: show countdown
                    setConnected('connecting', 'Reconnecting (' + State.retryCount + ')');
                } else {
                    // Slow-retry phase: keep polling at 5 s at most, display offline + attempt count
                    setConnected('disconnected', 'Offline — retrying (' + State.retryCount + ')');
                }
                // Last-known data remains on screen — do NOT call applyMetrics here.

                console.warn('[ADAI] Poll error:', err.message);
            })
            .then(function() {
                if (gen !== State.pollGen) return;
                State.pollInFlight = false;
                scheduleNextPoll();
            });
    }

    /* The delay before the next poll: the interval in use, or at least 5 s once maxRetry polls in a
       row have failed (until one succeeds). */
    function nextPollDelay() {
        return State.retryCount >= State.maxRetry
            ? Math.max(5000, Config.pollInterval)
            : Config.pollInterval;
    }

    function scheduleNextPoll() {
        if (State.pollTimer) clearTimeout(State.pollTimer);
        State.pollTimer = setTimeout(function() {
            State.pollTimer = null;
            poll();
        }, nextPollDelay());
        updatePollLabel();
    }

    /* Auto only (TD-598): follow the data production rate, 1000 / sps ms clamped to [200 ms,
       5000 ms], when that differs from the interval in use by more than 10 %. The next poll is
       scheduled with it. A fixed interval chosen in Settings is kept. */
    function adaptPollInterval(sps) {
        if (Config.pollSetting !== 0) return;
        if (!sps || sps <= 0 || isNaN(sps)) return;
        var newInterval = Math.max(200, Math.min(5000, Math.round(1000 / sps)));
        if (Math.abs(newInterval - Config.pollInterval) / Config.pollInterval > 0.10) {
            Config.pollInterval = newInterval;
        }
    }

    function updatePollLabel() {
        var delay = nextPollDelay();
        UI.pollIntervalLabel.textContent =
            'Polling: ' + (delay / 1000).toFixed(2) + 's  (' + (1000 / delay).toFixed(2) + ' polls/s' +
            (Config.pollSetting === 0 ? ', auto' : '') + ')';
    }

    function startPolling() {
        stopPolling();
        State.sqFetch = null;          /* a new session (or server): fetch its reports afresh */
        State.sampleQuality = null;
        poll(); /* immediate first poll; the next is scheduled when it settles */
        updatePollLabel();
    }

    function stopPolling() {
        if (State.pollTimer) {
            clearTimeout(State.pollTimer);
            State.pollTimer = null;
        }
        State.pollGen++;
        State.pollInFlight = false;
    }

    function stopPickerPoll() {
        if (State.pickerPollTimer) {
            clearInterval(State.pickerPollTimer);
            State.pickerPollTimer = null;
        }
    }

    /* -------------------------------------------------------
       Settings overlay
    ------------------------------------------------------- */
    function openSettings() {
        State.settingsOpen = true;
        UI.settingsOverlay.classList.remove('hidden');

        /* Populate current values */
        UI.apiHostInput.value = Config.host;
        UI.apiPortInput.value = Config.port;
        updateUrlPreview();

        /* Highlight current interval */
        document.querySelectorAll('.settings-btn[data-interval]').forEach(function(btn) {
            var iv = parseInt(btn.getAttribute('data-interval'), 10);
            btn.classList.toggle('selected', iv === Config.pollSetting);   /* the choice, not the interval in use */
        });

        /* Highlight current chart mode */
        document.querySelectorAll('.settings-btn[data-chart]').forEach(function(btn) {
            btn.classList.toggle('selected', btn.getAttribute('data-chart') === Config.chartMode);
        });

        nav.refresh(document.getElementById('settings-panel'));
        nav.focusById('api-host-input');
    }

    function hideSettings() {
        State.settingsOpen = false;
        UI.settingsOverlay.classList.add('hidden');
        nav.refresh();
        nav.focusById('card-settings');
    }

    /* Cancel or Back. TD-601: with no session selected (Settings opened from the picker with Blue)
       go back to the picker, as Save does, rather than to a dashboard with nothing to show. */
    function closeSettings() {
        hideSettings();
        if (!State.activeSessionKey) openPicker();
    }

    function saveSettings() {
        Config.host         = UI.apiHostInput.value.trim() || '192.168.1.16';
        Config.port         = UI.apiPortInput.value.trim() || '8081';

        /* Read selected interval */
        var selInterval = document.querySelector('.settings-btn.selected[data-interval]');
        if (selInterval) {
            var wasAuto = Config.pollSetting === 0;
            Config.pollSetting = parsePollSetting(selInterval.getAttribute('data-interval'));
            /* A fixed choice is used as is; switching to Auto starts from 2 s, staying on it keeps
               the interval it has adapted to. */
            Config.pollInterval = Config.pollSetting || (wasAuto ? Config.pollInterval : 2000);
        }

        /* Read selected chart mode */
        var selChart = document.querySelector('.settings-btn.selected[data-chart]');
        if (selChart) Config.chartMode = selChart.getAttribute('data-chart');

        localStorage.setItem('adai_host',  Config.host);
        localStorage.setItem('adai_port',  Config.port);
        localStorage.setItem('adai_poll',  String(Config.pollSetting));
        localStorage.setItem('adai_chart', Config.chartMode);

        hideSettings();

        /* Reconnect — if no session is selected, go back to the picker so it
           fetches the session list from the (possibly new) host. */
        State.retryCount = 0;
        if (State.activeSessionKey) {
            setConnected('connecting', 'Connecting…');
            UI.loadingOverlay.classList.remove('hidden');
            UI.loadingUrl.textContent = apiBase();
            startPolling();
        } else {
            openPicker();
        }
    }

    function updateUrlPreview() {
        var h = UI.apiHostInput.value.trim() || '…';
        var p = UI.apiPortInput.value.trim() || '8081';
        UI.apiUrlPreview.textContent = 'http://' + h + ':' + p;
    }

    /* -------------------------------------------------------
       Session Picker
    ------------------------------------------------------- */
    function fetchAndRenderSessions() {
        fetchJSON('/api/sessions')
            .then(function(data) {
                setConnected('connected', 'Connected');
                State.retryCount = 0;
                renderSessionList(data.sessions || []);
            })
            .catch(function(err) {
                setConnected('disconnected', 'Offline');
                /* On the initial open the list already shows "Loading…"; on
                   periodic refreshes keep the last-known list visible instead
                   of replacing it with an error. */
                if (UI.sessionList.innerHTML.indexOf('session-item') === -1) {
                    UI.sessionList.innerHTML =
                        '<div class="session-error">Cannot reach ' + escapeHtml(apiBase()) +
                        '<br>' + escapeHtml(err.message) +
                        '<br><span style="opacity:0.6;font-size:0.85em">Press ■ (Blue) to change server address</span></div>';
                    nav.refresh(document.getElementById('session-picker-panel'));
                }
            });
    }

    function openPicker() {
        State.pickerOpen = true;
        stopPolling();
        stopPickerPoll();
        if (UI.loadingOverlay) UI.loadingOverlay.classList.add('hidden');
        UI.sessionPickerOverlay.classList.remove('hidden');
        UI.sessionPickerSubtitle.textContent = 'Fetching sessions from ' + apiBase() + '…';
        UI.sessionList.innerHTML = '<div class="session-loading">Loading…</div>';
        setConnected('connecting', 'Connecting…');

        /* Lock nav scope to the picker panel immediately so D-pad doesn't
           navigate dashboard cards hidden behind the overlay during the fetch. */
        nav.refresh(document.getElementById('session-picker-panel'));

        fetchAndRenderSessions();

        /* Keep the list current while the picker stays open — poll every 5 s
           so a newly-started trainer session appears without user interaction. */
        State.pickerPollTimer = setInterval(fetchAndRenderSessions, 5000);
    }

    function closePicker() {
        State.pickerOpen = false;
        stopPickerPoll();
        UI.sessionPickerOverlay.classList.add('hidden');
        nav.refresh();
        nav.focusById('card-session');
    }

    function renderSessionList(sessions) {
        var list = UI.sessionList;
        list.innerHTML = '';

        if (sessions.length === 0) {
            list.innerHTML = '<div class="session-empty">No sessions available.<br>Waiting for a trainer to connect…</div>';
            requestAnimationFrame(function() {
                nav.refresh(document.getElementById('session-picker-panel'));
            });
            return;
        }

        /* Sort: actively training first */
        sessions.sort(function(a, b) {
            if (a.is_training !== b.is_training) return a.is_training ? -1 : 1;
            return 0;
        });

        var activeKey = State.activeSessionKey;

        sessions.forEach(function(s, i) {
            var el = document.createElement('div');
            el.id        = 'session-item-' + i;
            el.className = 'session-item focusable' + (s.key === activeKey ? ' session-item-current' : '');
            el.tabIndex  = 0;
            el.setAttribute('data-key', s.key);
            el.addEventListener('click', function() { selectSession(s.key); });

            var statusClass = s.is_training ? 'badge-active' : 'badge-done';
            var statusText  = s.is_training ? 'TRAINING' : 'IDLE';
            var worldModel  = isLejepaSession(null, s.key);
            var epochStr    = s.total_epochs > 0 ? (s.current_epoch + ' / ' + s.total_epochs) : '—';
            var lossStr     = (s.current_loss   && s.current_loss   > 0) ? fmt(s.current_loss)   : '—';
            var valStr      = (s.current_validation_loss && s.current_validation_loss > 0)
                              ? fmt(s.current_validation_loss) : '—';

            el.innerHTML =
                '<div class="session-item-header">' +
                  '<span class="session-item-key">' + escapeHtml(s.key) + '</span>' +
                  '<div class="session-item-badges">' +
                    (s.key === activeKey ? '<span class="session-current-label">WATCHING</span>' : '') +
                    (worldModel ? '<span class="badge badge-objective">WORLD MODEL</span>' : '') +
                    '<span class="badge ' + statusClass + '">' + statusText + '</span>' +
                  '</div>' +
                '</div>' +
                '<div class="session-item-stats">' +
                  '<span class="session-stat"><span class="session-stat-label">Epoch</span>' + epochStr + '</span>' +
                  '<span class="session-stat"><span class="session-stat-label">' + (worldModel ? 'Pred' : 'Loss') + '</span>' + lossStr + '</span>' +
                  '<span class="session-stat"><span class="session-stat-label">Val</span>'   + valStr   + '</span>' +
                '</div>';

            list.appendChild(el);
        });

        /* Defer until next paint — Tizen's WebKit returns zero-dimension rects
           for freshly-inserted elements if measured synchronously, which would
           filter out all session items and leave D-pad with nothing to navigate. */
        var panel = document.getElementById('session-picker-panel');
        requestAnimationFrame(function() {
            nav.refresh(panel);
            nav.focusById('session-item-0');
        });
    }

    function selectSession(key) {
        State.activeSessionKey = key;
        localStorage.setItem('adai_session_key', key);
        closePicker();
        State.retryCount = 0;
        startPolling();
    }

    /* -------------------------------------------------------
       Chart
    ------------------------------------------------------- */
    var chart = null;

    function initChart() {
        try {
            chart = new LossChart('loss-chart');
        } catch (e) {
            console.warn('[ADAI] Chart init failed:', e);
        }
    }

    /* -------------------------------------------------------
       Navigation wiring
    ------------------------------------------------------- */
    var nav = new TVNav();

    function initNavigation() {
        nav.refresh();

        /* OK on settings card → open settings */
        nav.on('ok', function(el) {
            if (!el) return;
            if (el.id === 'card-settings') {
                openSettings();
                return;
            }
            if (el.id == 'card-session') {
                openPicker();
                return;
            }
            if (el.id === 'card-sample-quality') {
                openLowestPairs();
                return;
            }
            /* TD-133: settings-save-btn/settings-cancel-btn deliberately have NO
               special case here, unlike card-settings/card-session above. TVNav's
               own _onKeyDown (navigation.js) already calls the focused element's
               native .click() on every OK press (so a keyboard/remote OK and an
               actual mouse/touch click behave identically) — these two buttons
               also carry their own addEventListener('click', ...) wiring
               (initSettingsInputs(), below), which that .click() already fires.
               Handling them here too used to run saveSettings()/closeSettings()
               TWICE per OK press: once from this handler, once from the native
               click listener — for saveSettings(), that meant two full
               startPolling()/openPicker() cycles (an extra, wasted poll or
               /api/sessions fetch) every single time Settings was saved via the
               remote. card-settings/card-session have no native click listener
               of their own, so they still need to be special-cased here. */

            /* Interval buttons */
            var interval = el.getAttribute('data-interval');
            if (interval) {
                document.querySelectorAll('.settings-btn[data-interval]').forEach(function(b) {
                    b.classList.remove('selected');
                });
                el.classList.add('selected');
                updateUrlPreview();
            }

            /* Chart mode buttons */
            var chartMode = el.getAttribute('data-chart');
            if (chartMode) {
                document.querySelectorAll('.settings-btn[data-chart]').forEach(function(b) {
                    b.classList.remove('selected');
                });
                el.classList.add('selected');
            }
        });

        nav.on('back', function() {
            if (State.pairsOpen) { closeLowestPairs(); return; }
            if (State.pickerOpen) {
                /* Only leave picker if a session is already selected */
                if (State.activeSessionKey) { closePicker(); startPolling(); }
                return;
            }
            if (State.settingsOpen) closeSettings();
        });

        nav.on('blue', function() {
            if (State.pairsOpen) closeLowestPairs();
            if (State.pickerOpen) {
                /* Allow settings access from within the picker so the user
                   can correct the server address when the picker can't connect. */
                closePicker();
            }
            if (!State.settingsOpen) openSettings();
        });

        nav.on('green', function() {
            if (State.pickerOpen) { openPicker(); return; } /* refresh session list */
            poll();
        });

        nav.on('yellow', function() {
            if (State.pairsOpen) closeLowestPairs();
            if (!State.settingsOpen) openPicker();
        });
    }

    /* Update URL preview live as user types (host/port fields) */
    function initSettingsInputs() {
        [UI.apiHostInput, UI.apiPortInput].forEach(function(input) {
            if (!input) return;
            input.addEventListener('input', updateUrlPreview);
            input.addEventListener('focus', function() { input.classList.add('focused'); });
            input.addEventListener('blur',  function() { input.classList.remove('focused'); });
        });

        UI.settingsSaveBtn.addEventListener('click', saveSettings);
        UI.settingsCancelBtn.addEventListener('click', closeSettings);
    }

    /* -------------------------------------------------------
       Init
    ------------------------------------------------------- */
    function init() {
        /* Show loading */
        UI.loadingUrl.textContent = apiBase();

        /* Init dial gauges */
        initGauge('gauge-loss', 0, 6, 2.0, 4.0,
            [{val:0,label:'0'},{val:2,label:'2'},{val:4,label:'4'},{val:6,label:'6'}]);
        initGauge('gauge-perplexity', 0, 750, 50, 500,
            [{val:0,label:'0'},{val:50,label:'50'},{val:500,label:'500'},{val:750,label:'750'}]);
        initGauge('gauge-grad-norm', 0, 20, 1.0, 10.0,
            [{val:0,label:'0'},{val:1,label:'1'},{val:10,label:'10'},{val:20,label:'20'}]);

        /* Init chart */
        initChart();

        /* Wire settings inputs */
        initSettingsInputs();

        /* Init navigation */
        initNavigation();

        /* Footer */
        updatePollLabel();

        /* Register Tizen key events (required on Samsung TV) */
        try {
            tizen.tvinputdevice.registerKeyBatch([
                'ColorF0Red', 'ColorF1Green', 'ColorF2Yellow', 'ColorF3Blue',
                'Info', 'MediaPlay', 'MediaPause'
            ]);
        } catch (e) {
            /* Not running on Tizen — browser preview mode */
        }

        /* Open session picker on startup, or resume polling a previously selected session */
        if (State.activeSessionKey) {
            startPolling();
        } else {
            openPicker();
        }
    }

    document.addEventListener('DOMContentLoaded', init);

})(window);
