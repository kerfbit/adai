' @adai-status: experimental
' @adai-version: 0.4.0
' @adai-reviewed: 2026-12-23
'
' The dashboard screen's decisions (TD-611), as data: its cards (tizen-metrics-app/index.html's, in the same order and
' wording), what each shows from cardsDisplay(), where each sits for the chatbot and LeJEPA layouts at 1920x1080 with
' no scrolling (plan §4: no Settings card, Settings has its own key), the focus map between them, and the remote's key
' map (plan §5: a Roku remote has no colour keys). MainScene and MetricCard only draw it. Pure BrightScript, no
' SceneGraph; uses display.brs and format.brs.

' Columns: x and width. Cards stack from CARD_TOP with CARD_GAP between them.
function dashboardColumns() as object
    return [{ x: 64, w: 520 }, { x: 616, w: 688 }, { x: 1336, w: 520 }]
end function

' id, column, height, and "chatbot"/"lejepa" for a card only one layout shows ("" for both). A chatbot-only card and
' the LeJEPA-only card after it share a place (validation/sigreg, perplexity/variance).
function dashboardCards() as object
    return [
        { id: "epoch", column: 0, h: 128, only: "" },
        { id: "sample", column: 0, h: 128, only: "" },
        { id: "eta", column: 0, h: 112, only: "" },
        { id: "throughput", column: 0, h: 112, only: "" },
        { id: "advanced", column: 0, h: 324, only: "" },
        { id: "loss", column: 1, h: 240, only: "" },
        { id: "validation", column: 1, h: 176, only: "chatbot" },
        { id: "sigreg", column: 1, h: 176, only: "lejepa" },
        { id: "chart", column: 1, h: 420, only: "" },
        { id: "lr", column: 2, h: 96, only: "" },
        { id: "perplexity", column: 2, h: 156, only: "chatbot" },
        { id: "variance", column: 2, h: 156, only: "lejepa" },
        { id: "gradNorm", column: 2, h: 112, only: "" },
        { id: "session", column: 2, h: 150, only: "" },
        { id: "genQuality", column: 2, h: 150, only: "chatbot" },
        { id: "sampleQuality", column: 2, h: 124, only: "chatbot" },
    ]
end function

' Each card's place and visibility for one layout: { <id>: { id, column, x, y, w, h, visible } }. Hidden cards keep a
' place (at the card they replace) so a layout change never moves the others.
function cardLayout(isLejepa as boolean) as object
    top = 168
    gap = 16
    cols = dashboardColumns()
    y = [top, top, top]
    out = {}
    for each c in dashboardCards()
        shown = c.only = "" or (c.only = "lejepa") = isLejepa
        out[c.id] = { id: c.id, column: c.column, x: cols[c.column].x, y: y[c.column], w: cols[c.column].w, h: c.h, visible: shown }
        if shown then y[c.column] = y[c.column] + c.h + gap
    end for
    ' A hidden card sits where its visible twin is (same column, the card before or after it in the list).
    twins = cardTwins()
    for each id in twins
        if not out[id].visible then out[id].y = out[twins[id]].y
    end for
    return out
end function

function cardTwins() as object
    return { validation: "sigreg", sigreg: "validation", perplexity: "variance", variance: "perplexity" }
end function

function statRow(label as string, card as object) as object
    return { label: label, text: card.text, level: card.level }
end function

' What one card shows: { title, hint, value ({text, level} or invalid), big (a large value), sub, bar (0-1, or -1 for
' none), stats ([{label, text, level}]), gauge ({name, value} for the loss, perplexity and gradient norm cards, TD-613),
' table ({head, rows [{label, cells [{text, level}]}]} for Sample Quality, TD-614) }.
' d is cardsDisplay()'s result.
function cardContent(id as string, d as object) as object
    c = { title: "", hint: "", value: invalid, big: false, sub: "", bar: -1, stats: [], gauge: invalid, table: invalid }
    if id = "loss" or id = "perplexity" or id = "gradNorm" then c.gauge = { name: id, value: d.gaugeValues[id] }
    ok = "OK " + Chr(9656) + " "
    if id = "epoch"
        c.title = "EPOCH PROGRESS"
        c.value = d.epoch
        c.sub = d.epochSub.text
        c.bar = d.epochPct / 100
    else if id = "sample"
        c.title = "SAMPLE PROGRESS"
        c.value = d.sample
        c.sub = d.sampleSub.text
        c.bar = d.samplePct
    else if id = "eta"
        c.title = "TIME REMAINING"
        c.value = d.eta
        c.sub = d.etaSub.text
    else if id = "throughput"
        c.title = "THROUGHPUT"
        c.value = d.throughput
        c.sub = "samples / second"
    else if id = "advanced"
        c.title = "ADVANCED DIAGNOSTICS"
        c.stats = [statRow("Gradient Variance", d.gradVariance), statRow("Compute Ratio", d.computeRatio), statRow("Weight Update", d.weightUpdate), statRow("Act. Saturation", d.saturation), statRow("Attn Entropy", d.attnEntropy), statRow("Gates (world/mem)", d.gates), statRow("Padding Eff.", d.paddingEff), statRow("Grad Clip", d.adaptiveClip), statRow("Clip Spikes", d.clipSpikes)]
    else if id = "loss"
        c.title = d.lossLabel.text
        c.value = d.loss
        c.big = true
        c.stats = [statRow("RUNNING AVG", d.runningLoss), statRow("BEST EPOCH", d.bestEpoch)]
    else if id = "validation"
        c.title = "VALIDATION LOSS"
        c.value = d.valLoss
        c.big = true
        c.stats = [statRow("BEST VAL LOSS", d.bestValLoss), statRow("RUNNING AVG", d.runningValLoss)]
    else if id = "sigreg"
        c.title = "SIGREG LOSS"
        c.value = d.sigregLoss
        c.big = true
        c.stats = [statRow("PRED/TARGET COS", d.cosineSim), statRow("MASKING RATIO", d.maskingRatio)]
    else if id = "chart"
        c.title = "LOSS HISTORY"
    else if id = "lr"
        c.title = "LEARNING RATE"
        c.value = d.lr
    else if id = "perplexity"
        c.title = "PERPLEXITY"
        c.value = d.perplexity
        c.stats = [statRow("VAL PERPLEXITY", d.valPerplexity), statRow("VAL ACCURACY", d.valAccuracy)]
    else if id = "variance"
        c.title = "SIGREG PROJECTION VARIANCE"
        c.value = d.varianceMean
        c.stats = [statRow("STDDEV ACROSS DIRECTIONS", d.varianceStddev)]
    else if id = "gradNorm"
        c.title = "GRADIENT NORM"
        c.value = d.gradNorm
    else if id = "session"
        c.title = "SESSION TOTALS"
        c.hint = ok + "Switch"
        c.stats = [statRow("Total Samples", d.totalSamples), statRow("Session ID", d.sessionId), statRow("Total Time", d.totalTime), statRow("Best Epoch", d.bestEpochStat)]
    else if id = "genQuality"
        c.title = "GENERATION QUALITY"
        c.hint = d.genQuality.text
        c.stats = [statRow("BLEU-4", d.bleu4), statRow("ROUGE-1", d.rouge1), statRow("ROUGE-2", d.rouge2), statRow("ROUGE-L", d.rougeL)]
    else if id = "sampleQuality"
        ' TD-614: d.sampleQuality is sampleQualityDisplay() of the session's latest report, set by MainScene.
        c.title = "SAMPLE QUALITY"
        c.hint = ok + "Lowest pairs"
        sqd = d.sampleQuality
        if sqd = invalid then sqd = sampleQualityDisplay(invalid)
        c.sub = sqd.label
        sqRow = function(label as string, cells as object) as object
            out = []
            for each x in cells
                out.push({ text: x.text, level: genQualLevel(x.score) })
            end for
            return { label: label, cells: out }
        end function
        c.table = { head: ["MEAN", "P10", "MEDIAN"], rows: [sqRow("Train", [sqd.trainMean, sqd.trainP10, sqd.trainMedian]), sqRow("Val", [sqd.valMean, sqd.valP10, sqd.valMedian])] }
    end if
    return c
end function

' The visible cards' neighbours: { <id>: { up, down, left, right } }, each a card id or invalid at an edge. Up and down
' stay in the column; left and right go to the card in the next column whose middle is nearest (the upper one on a tie).
function focusMap(layout as object) as object
    cols = [[], [], []]
    for each c in dashboardCards()
        if layout[c.id].visible then cols[c.column].push(layout[c.id])
    end for
    out = {}
    for ci = 0 to 2
        col = cols[ci]
        for i = 0 to col.count() - 1
            me = col[i]
            n = { up: invalid, down: invalid, left: invalid, right: invalid }
            if i > 0 then n.up = col[i - 1].id
            if i < col.count() - 1 then n.down = col[i + 1].id
            if ci > 0 then n.left = nearestCard(cols[ci - 1], me)
            if ci < 2 then n.right = nearestCard(cols[ci + 1], me)
            out[me.id] = n
        end for
    end for
    return out
end function

function nearestCard(col as object, me as object) as dynamic
    best = invalid
    bestDist = 0
    mid = me.y + me.h / 2
    for each c in col
        dist = Abs(c.y + c.h / 2 - mid)
        if best = invalid or dist < bestDist
            best = c.id
            bestDist = dist
        end if
    end for
    return best
end function

' The card to focus after a layout change: the same one if still visible, else the one taking its place, else the
' nearest visible card in its column; the first card when nothing was focused.
function keepFocus(id as string, layout as object) as string
    if id = "" or not layout.DoesExist(id) then return "epoch"
    if layout[id].visible then return id
    twins = cardTwins()
    if twins.DoesExist(id) and layout[twins[id]].visible then return twins[id]
    me = layout[id]
    col = []
    for each c in dashboardCards()
        if c.column = me.column and layout[c.id].visible then col.push(layout[c.id])
    end for
    near = nearestCard(col, me)
    if near = invalid then return "epoch"
    return near
end function

' What a remote key does (plan §5). overlay is "" (the dashboard), "picker", "settings" or "pairs"; hasSession says
' whether a session is chosen (Back can't leave the picker without one). Actions: openSettings, refresh, openPicker,
' toggleChart, activate (OK on the focused card), move (an arrow), close, exit (Back on the bare dashboard: the
' scene doesn't handle it, so Roku leaves the app), none (the overlay's own list handles it, or nothing).
function keyAction(key as string, overlay as string, hasSession as boolean) as string
    k = LCase(key)
    if overlay = ""
        if k = "options" then return "openSettings"
        if k = "play" then return "refresh"
        if k = "rewind" then return "openPicker"
        if k = "fastforward" then return "toggleChart"
        if k = "ok" then return "activate"
        if k = "back" then return "exit"
        if k = "up" or k = "down" or k = "left" or k = "right" then return "move"
        return "none"
    end if
    if overlay = "picker"
        if k = "back"
            if hasSession then return "close"
            return "none"
        end if
        if k = "options" then return "openSettings"
        if k = "play" then return "refresh"
        return "none"
    end if
    if overlay = "settings"
        if k = "back" then return "close"
        return "none"
    end if
    if overlay = "pairs"
        if k = "back" then return "close"
        if k = "options" then return "openSettings"
        if k = "rewind" then return "openPicker"
        return "none"
    end if
    return "none"
end function

' TD-615: the OK that chose a session or saved Settings can reach the scene too once the overlay has closed (the
' simulator passes it on), and would press the focused card: on Session Totals, reopening the picker. An OK within
' this many milliseconds of an overlay closing is taken as that echo and ignored; a second press takes longer.
function okEchoMs() as integer
    return 500
end function

' Whether key is the echo of the OK that closed an overlay at closedAt (nowMs() values, or invalid for none yet).
function okEchoed(key as string, now as dynamic, closedAt as dynamic) as boolean
    if closedAt = invalid or LCase(key) <> "ok" then return false
    return now - closedAt < okEchoMs()
end function

' OK on a card: Session Totals opens the picker, Sample Quality the lowest-scoring pairs; the rest do nothing.
function activateAction(cardId as string) as string
    if cardId = "session" then return "openPicker"
    if cardId = "sampleQuality" then return "openPairs"
    return "none"
end function
