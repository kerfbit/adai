' @adai-status: experimental
' @adai-version: 0.3.0
' @adai-reviewed: 2026-12-22
'
' What the dashboard shows (TD-610): the Tizen app's display rules (tizen-metrics-app/js/app.js, TizenMetricsApp.md
' §4) as strings and colour levels, not nodes. isLejepaSession(), lejepaDisplay(), advancedText() and gateSummary()
' are held to the Tizen helpers by the shared fixtures; cardsDisplay() and the bands are applyMetrics()'s rules,
' tested in tests/roku/display_test.brs. Two deliberate differences: a dash is never coloured (Tizen colours a
' missing activation saturation green), and the server's FLT_MAX "no best validation loss yet" is a dash (Tizen shows
' the number). Pure BrightScript, no SceneGraph; uses format.brs.

' A LeJEPA world-model session: a predictor loss >= 0, or a key starting "lejepa-" (a LeJEPA pass reports its
' predictor loss only at epoch end, so it is -1 through the first epoch).
function isLejepaSession(current as dynamic, sessionKey as dynamic) as boolean
    if type(current) = "roAssociativeArray" and isNum(current.current_predictor_loss)
        if current.current_predictor_loss >= 0 then return true
    end if
    k = type(sessionKey)
    if k = "String" or k = "roString" then return Left(sessionKey, 7) = "lejepa-"
    return false
end function

function fieldNum(o as dynamic, key as string) as dynamic
    if type(o) <> "roAssociativeArray" then return invalid
    v = o[key]
    if isNum(v) then return v
    return invalid
end function

' The LeJEPA cards: SIGReg loss once a predictor loss arrived (it can be slightly negative, TD-503); the advanced
' bundle once masking_ratio >= 0 (the cosine similarity's range holds its own sentinel).
function lejepaDisplay(current as dynamic, lejepa as dynamic) as object
    pred = fieldNum(current, "current_predictor_loss")
    mask = fieldNum(lejepa, "current_masking_ratio")
    hasPair = pred <> invalid
    if hasPair then hasPair = pred >= 0
    hasAdv = mask <> invalid
    if hasAdv then hasAdv = mask >= 0
    d = { sigregLoss: dash(), maskingRatio: dash(), cosineSim: dash(), varianceMean: dash(), varianceStddev: dash() }
    if hasPair then d.sigregLoss = fmt(fieldNum(current, "current_sigreg_loss"))
    if hasAdv
        d.maskingRatio = fmt(mask * 100, 1) + "%"
        d.cosineSim = fmt(fieldNum(lejepa, "current_predictor_target_cosine_sim"))
        d.varianceMean = fmt(fieldNum(lejepa, "current_sigreg_variance_mean"))
        d.varianceStddev = fmt(fieldNum(lejepa, "current_sigreg_variance_stddev"))
    end if
    return d
end function

' Gradient variance (6 decimals) and weight update ratio (scientific below 1e-4); a real 0 is shown (TD-132), a
' LeJEPA session's placeholder zeros are the dash.
function advancedText(current as dynamic, lejepa as boolean) as object
    if lejepa then return { gradVariance: dash(), weightUpdate: dash() }
    wur = fieldNum(current, "weight_update_ratio")
    w = dash()
    if wur <> invalid
        if wur <> 0 and wur < 0.0001 then w = toExponential(wur, 3) else w = fmt(wur, 6)
    end if
    return { gradVariance: fmt(fieldNum(current, "gradient_variance"), 6), weightUpdate: w }
end function

' TD-341: each decoder layer's world/memory gate as "L0 0.25/— L2 0.03/-0.50"; layers with neither are left out.
function gateSummary(world as dynamic, memory as dynamic) as string
    if type(world) <> "roArray" then world = []
    if type(memory) <> "roArray" then memory = []
    layers = world.count()
    if memory.count() > layers then layers = memory.count()
    parts = []
    for l = 0 to layers - 1
        w = world[l]
        mm = memory[l]
        if isNum(w) or isNum(mm) then parts.push("L" + l.toStr() + " " + fmt(w, 2) + "/" + fmt(mm, 2))
    end for
    if parts.count() = 0 then return dash()
    return parts.join(" ")
end function

' --- Colour levels: "good", "warn", "error", or "" for no colour ------------------------------------------------

function rangeLevel(v as dynamic, warn as float, err as float) as string
    if not isNum(v) then return ""
    if v < warn then return "good"
    if v < err then return "warn"
    return "error"
end function

' BLEU/ROUGE on 0-100 (TD-380): higher is better.
function genQualLevel(v as dynamic) as string
    if not isNum(v) then return ""
    if v < 0 then return ""
    if v >= 30 then return "good"
    if v >= 10 then return "warn"
    return "error"
end function

function lrLevel(lr as dynamic) as string
    if not isNum(lr) then return ""
    if lr >= 0.00001 and lr <= 0.001 then return "good"
    if lr > 0 and lr <= 0.01 then return "warn"
    return "error"
end function

' Attention entropy: spread attention is good; amber below 0.5 nats, red below 0.1 (possible collapse).
function entropyLevel(v as dynamic) as string
    if not isNum(v) then return ""
    if v < 0 then return ""
    if v >= 0.5 then return "good"
    if v >= 0.1 then return "warn"
    return "error"
end function

function paddingLevel(v as dynamic) as string
    if not isNum(v) then return ""
    if v < 0 then return ""
    if v >= 0.85 then return "good"
    if v >= 0.6 then return "warn"
    return "error"
end function

' Adaptive clip threshold (TD-017): 0.3-4 is a reasonable range, up to 8 a warning, else (or near zero) red.
function clipThresholdLevel(v as dynamic) as string
    if not isNum(v) then return ""
    if v < 0 then return ""
    if v >= 0.3 and v <= 4 then return "good"
    if v > 4 and v <= 8 then return "warn"
    return "error"
end function

function clipSpikesLevel(v as dynamic) as string
    if not isNum(v) then return ""
    if v = 0 then return "good"
    if v <= 5 then return "warn"
    return "error"
end function

' The Tizen palette (tizen-metrics-app/css/style.css).
function levelColor(level as string) as string
    if level = "good" then return "0x3FB950FF"
    if level = "warn" then return "0xD29922FF"
    if level = "error" then return "0xF85149FF"
    return "0xE6EDF3FF"
end function

function cardText(text as string, level = "" as string) as object
    if text = dash() then level = ""
    return { text: text, level: level }
end function

' Every card's text and colour level for one poll, as applyMetrics() sets them on Tizen. samplePct is 0-1 and
' epochPct 0-100, for the progress bars.
function cardsDisplay(current as dynamic, lejepaData as dynamic, lejepa as boolean, sessionKey as string) as object
    c = current
    if type(c) <> "roAssociativeArray" then c = {}
    num = function(o as object, k as string) as dynamic
        v = o[k]
        if isNum(v) then return v
        return invalid
    end function
    d = {}

    sample = num(c, "current_sample")
    if sample = invalid then sample = 0
    totSample = num(c, "total_samples")
    if totSample = invalid then totSample = 0
    samplePct = 0
    if totSample > 0 then samplePct = sample / totSample
    if totSample > 0 then d.sample = cardText(fmtInt(sample) + " / " + fmtInt(totSample)) else d.sample = cardText(fmtInt(sample))
    sub1 = ""
    if totSample > 0 then sub1 = Int(samplePct * 100 + 0.5).toStr() + "% " + dash()
    d.sampleSub = cardText(sub1 + " total: " + fmtInt(num(c, "total_samples_trained")))
    d.samplePct = samplePct

    epoch = num(c, "current_epoch")
    if epoch = invalid then epoch = 0
    totEpoch = num(c, "total_epochs")
    if totEpoch = invalid then totEpoch = 0
    epochPct = 0
    if totEpoch > 0
        done = epoch - 1
        if done < 0 then done = 0
        epochPct = ((done + samplePct) / totEpoch) * 100
        d.epoch = cardText(epoch.toStr() + " / " + totEpoch.toStr())
        d.epochSub = cardText(Int(epochPct + 0.5).toStr() + "%  complete")
    else
        d.epoch = cardText(fmt(epoch, 0))
        d.epochSub = cardText("Epoch " + epoch.toStr())
    end if
    d.epochPct = epochPct

    d.eta = cardText(fmtTime(num(c, "estimated_time_remaining_seconds")))
    d.etaSub = cardText("Elapsed: " + fmtTime(num(c, "total_training_time_seconds")))
    sps = num(c, "samples_per_second")
    if sps <> invalid and sps <> 0 then d.throughput = cardText(fmt(sps, 3)) else d.throughput = cardText(dash())

    if lejepa then d.lossLabel = cardText("PREDICTOR LOSS") else d.lossLabel = cardText("TRAINING LOSS")
    loss = num(c, "current_loss")
    if lejepa then d.loss = cardText(fmt(loss)) else d.loss = cardText(fmt(loss), rangeLevel(loss, 2.0, 4.0))
    d.runningLoss = cardText(fmt(num(c, "running_loss")))
    d.bestEpoch = cardText(fmt(num(c, "best_epoch"), 0))

    vl = num(c, "current_validation_loss")
    d.valLoss = cardText(fmt(vl), rangeLevel(vl, 2.5, 5.0))
    ' The server reports "no best validation loss yet" as FLT_MAX (3.4e38); a long decimal form of it can overflow to
    ' 9.2e18 when parsed. No real loss is that large, so anything from 1e15 up is the dash (Tizen shows the raw number).
    bvl = num(c, "best_validation_loss")
    if bvl <> invalid and bvl >= 1e15 then bvl = invalid
    d.bestValLoss = cardText(fmt(bvl))
    d.runningValLoss = cardText(fmt(num(c, "running_validation_loss")))

    lj = lejepaDisplay(c, lejepaData)
    d.sigregLoss = cardText(lj.sigregLoss)
    d.maskingRatio = cardText(lj.maskingRatio)
    d.cosineSim = cardText(lj.cosineSim)
    d.varianceMean = cardText(lj.varianceMean)
    d.varianceStddev = cardText(lj.varianceStddev)

    lr = num(c, "current_learning_rate")
    d.lr = cardText(fmtLR(lr), lrLevel(lr))
    ppl = num(c, "current_perplexity")
    d.perplexity = cardText(fmt(ppl, 2), rangeLevel(ppl, 50, 500))
    gn = num(c, "current_gradient_norm")
    d.gradNorm = cardText(fmt(gn, 4), rangeLevel(gn, 1.0, 10.0))

    vp = num(c, "current_validation_perplexity")
    if vp <> invalid and vp > 0 then d.valPerplexity = cardText(fmt(vp, 2)) else d.valPerplexity = cardText(dash())
    va = num(c, "current_validation_accuracy")
    if va <> invalid and va >= 0 then d.valAccuracy = cardText(fmt(va * 100, 1) + "%") else d.valAccuracy = cardText(dash())

    adv = advancedText(c, lejepa)
    d.gradVariance = cardText(adv.gradVariance)
    d.weightUpdate = cardText(adv.weightUpdate)
    ctr = num(c, "compute_time_ratio")
    if ctr <> invalid then d.computeRatio = cardText(fmt(ctr * 100, 1) + "%") else d.computeRatio = cardText(dash())

    sat = num(c, "activation_saturation_ratio")
    if sat <> invalid and sat >= 0 then d.saturation = cardText(fmt(sat * 100, 1) + "%", rangeLevel(sat, 0.2, 0.5)) else d.saturation = cardText(dash())
    ent = num(c, "attention_entropy")
    if ent <> invalid and ent >= 0 then d.attnEntropy = cardText(fmt(ent, 4), entropyLevel(ent)) else d.attnEntropy = cardText(dash())
    d.gates = cardText(gateSummary(c.world_model_gates, c.memory_gates))
    pe = num(c, "current_padding_efficiency")
    if pe <> invalid and pe >= 0 then d.paddingEff = cardText(fmt(pe * 100, 1) + "%", paddingLevel(pe)) else d.paddingEff = cardText(dash())
    ct = num(c, "current_adaptive_clip_threshold")
    if ct <> invalid and ct >= 0 then d.adaptiveClip = cardText(fmt(ct, 4), clipThresholdLevel(ct)) else d.adaptiveClip = cardText(dash())
    cs = num(c, "current_adaptive_clip_spikes")
    if cs <> invalid then d.clipSpikes = cardText(fmtInt(cs), clipSpikesLevel(cs)) else d.clipSpikes = cardText(dash())

    bleu4 = num(c, "current_bleu4")
    genEnabled = bleu4 <> invalid
    if genEnabled then genEnabled = bleu4 >= 0
    if genEnabled then d.genQuality = cardText("ENABLED") else d.genQuality = cardText("DISABLED")
    for each pair in [["bleu4", "current_bleu4"], ["rouge1", "current_rouge1"], ["rouge2", "current_rouge2"], ["rougeL", "current_rougeL"]]
        v = num(c, pair[1])
        if genEnabled then d[pair[0]] = cardText(fmt(v, 2), genQualLevel(v)) else d[pair[0]] = cardText(dash())
    end for

    d.totalSamples = cardText(fmtInt(num(c, "total_samples_trained")))
    d.sessionId = cardText(fmt(num(c, "session_id"), 0))
    d.totalTime = cardText(fmtTime(num(c, "total_training_time_seconds")))
    d.bestEpochStat = cardText(fmt(num(c, "best_epoch"), 0))

    badgeKey = sessionKey
    if badgeKey = ""
        sid = num(c, "session_id")
        if sid <> invalid and sid <> 0 then badgeKey = "SESSION " + fmt(sid, 0) else badgeKey = "SESSION " + dash()
    end if
    ' The gauges' raw values (TD-613): the loss gauge shows the predictor loss in a LeJEPA session too, as on Tizen.
    d.gaugeValues = { loss: num(c, "current_loss"), perplexity: num(c, "current_perplexity"), gradNorm: num(c, "current_gradient_norm") }

    active = false
    if type(c.is_training) = "Boolean" or type(c.is_training) = "roBoolean" then active = c.is_training
    if active then d.badge = { text: badgeKey + "  ACTIVE", active: true } else d.badge = { text: badgeKey + "  IDLE", active: false }
    return d
end function
