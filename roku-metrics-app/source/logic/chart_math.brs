' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' The loss chart's maths (TD-613): chartSeries() picks what to plot, as the Tizen app's does (held to it by the shared
' chart_series.json fixture), and chartGeometry() lays it out as tizen-metrics-app/js/chart.js draws it: padding
' 20/30/48/64, the y range over both series' finite values plus 12% (negatives kept), six grid lines labelled to three
' decimals, at most ten x labels, a point per finite value at its own x, and straight segments joining the finite
' points (a gap is skipped, not broken; Tizen's smoothing and filled area need per-pixel drawing SceneGraph doesn't
' have). Each segment is a start, a length and a rotation (radians, counter-clockwise) for a thin Rectangle.
' Coordinates (not lengths) are rounded to four decimals. Pure BrightScript, no SceneGraph; uses format.brs.

function atan2(y as dynamic, x as dynamic) as dynamic
    pi = 3.14159265358979#
    if x > 0 then return Atn(y / x)
    if x < 0
        if y >= 0 then return Atn(y / x) + pi
        return Atn(y / x) - pi
    end if
    if y > 0 then return pi / 2
    if y < 0 then return -pi / 2
    return 0
end function

function round4(v as dynamic) as dynamic
    if v < 0 then return -Int(-v * 10000 + 0.5) / 10000#
    return Int(v * 10000 + 0.5) / 10000#
end function

' What the chart plots: { train, val, labels (invalid: the chart's own E1, E2, ...), trainName, valName, emptyText }, or
' invalid with nothing to plot. A LeJEPA session's epochs view plots predictor against SIGReg loss (an epoch with
' neither is a gap), its samples view the predictor loss alone.
function chartSeries(mode as string, epochData as dynamic, historyData as dynamic, lejepaData as dynamic, lejepa as boolean) as dynamic
    trainName = "Train"
    valName = "Validation"
    if lejepa
        trainName = "Predictor"
        valName = "SIGReg"
    end if
    emptyText = "No epoch data yet"
    if mode = "samples" then emptyText = "No sample data yet"
    if mode = "samples" and type(historyData) = "roAssociativeArray" and type(historyData.records) = "roArray" and historyData.records.count() > 0
        train = []
        val = []
        labels = []
        for each r in historyData.records
            if isNum(r.loss) then train.push(r.loss) else train.push(invalid)
            if not lejepa
                if isNum(r.validation_loss) and r.validation_loss > 0 then val.push(r.validation_loss) else val.push(invalid)
            end if
            labels.push("E" + fmt(r.epoch, 0) + ":" + fmt(r.sample, 0))
        end for
        return { train: train, val: val, labels: labels, trainName: trainName, valName: valName, emptyText: emptyText }
    end if
    if lejepa and type(lejepaData) = "roAssociativeArray" and type(lejepaData.epoch_predictor_losses) = "roArray" and lejepaData.epoch_predictor_losses.count() > 0
        pred = lejepaData.epoch_predictor_losses
        sig = lejepaData.epoch_sigreg_losses
        if type(sig) <> "roArray" then sig = []
        train = []
        val = []
        for i = 0 to pred.count() - 1
            v = pred[i]
            if isNum(v) and v >= 0
                train.push(v)
                if isNum(sig[i]) then val.push(sig[i]) else val.push(invalid)
            else
                train.push(invalid)
                val.push(invalid)
            end if
        end for
        return { train: train, val: val, labels: invalid, trainName: trainName, valName: valName, emptyText: emptyText }
    end if
    if type(epochData) = "roAssociativeArray"
        train = epochData.epoch_losses
        if type(train) <> "roArray" then train = []
        val = []
        if not lejepa and type(epochData.epoch_validation_losses) = "roArray" then val = epochData.epoch_validation_losses
        return { train: train, val: val, labels: invalid, trainName: trainName, valName: valName, emptyText: emptyText }
    end if
    return invalid
end function

' The chart laid out in a w x h box: { empty, emptyText, plot {left, top, width, height}, grid [{y, text}],
' xLabels [{x, text}], series [train, val] each { points [{x, y}], segments [{x, y, length, rotation}] } }.
function chartGeometry(train as dynamic, val as dynamic, labels as dynamic, emptyText as string, w as integer, h as integer) as object
    if type(train) <> "roArray" then train = []
    if type(val) <> "roArray" then val = []
    if emptyText = "" then emptyText = "No epoch data yet"
    left = 64
    top = 20
    plotW = w - left - 30
    plotH = h - top - 48
    g = { empty: true, emptyText: emptyText, plot: { left: left, top: top, width: plotW, height: plotH }, grid: [], xLabels: [], series: [{ points: [], segments: [] }, { points: [], segments: [] }] }

    found = false
    minV = 0#
    maxV = 0#
    for each list in [train, val]
        for each v in list
            if isNum(v)
                if not found or v < minV then minV = v * 1#
                if not found or v > maxV then maxV = v * 1#
                found = true
            end if
        end for
    end for
    if not found then return g
    g.empty = false
    rng = maxV - minV
    if rng = 0 then rng = 1#
    padV = rng * 0.12
    minV = minV - padV
    maxV = maxV + padV
    rng = maxV - minV
    n = train.count()
    if val.count() > n then n = val.count()
    if n < 2 then n = 2

    for gi = 0 to 5
        g.grid.push({ y: round4(top + (gi / 5#) * plotH), text: toFixed(maxV - (gi / 5#) * rng, 3) })
    end for

    maxLabels = n
    if maxLabels > 10 then maxLabels = 10
    stepBy = n \ maxLabels
    if n mod maxLabels <> 0 then stepBy = stepBy + 1
    xi = 1
    while xi <= n
        text = "E" + xi.toStr()
        if type(labels) = "roArray"
            l = labels[xi - 1]
            if l <> invalid and l <> "" then text = l
        end if
        g.xLabels.push({ x: round4(left + ((xi - 1) / (n - 1#)) * plotW), text: text })
        xi = xi + stepBy
    end while

    lists = [train, val]
    for si = 0 to 1
        pts = []
        for i = 0 to lists[si].count() - 1
            v = lists[si][i]
            if isNum(v) then pts.push({ x: round4(left + (i / (n - 1#)) * plotW), y: round4(top + plotH - ((v - minV) / rng) * plotH) })
        end for
        segs = []
        for i = 1 to pts.count() - 1
            a = pts[i - 1]
            b = pts[i]
            dx = b.x - a.x
            dy = b.y - a.y
            segs.push({ x: a.x, y: a.y, length: Sqr(dx * dx + dy * dy), rotation: -atan2(dy, dx) })
        end for
        g.series[si] = { points: pts, segments: segs }
    end for
    return g
end function

' A string that changes when, and only when, what the chart draws changes, so a poll that brings nothing new redraws
' nothing.
function chartSignature(series as dynamic) as string
    if type(series) <> "roAssociativeArray" then return ""
    return FormatJson([series.train, series.val, series.labels, series.emptyText])
end function
