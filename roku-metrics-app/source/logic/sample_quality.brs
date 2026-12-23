' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' Per-sample quality (TD-614), as the Tizen app's latestSampleQuality(), sampleQualityDisplay(), clipText() and
' openLowestPairs() have it (TizenMetricsApp.md §5); the first three are held to Tizen's by the shared fixtures. Reports
' (GET .../metrics/sample-quality) come oldest first, one per epoch, source ("loss" or "generation") and split; scores
' are in [0, 1], higher is better, null when not finite. The newest report picks the source and epoch shown; the
' lowest-scoring pairs come from its validation report when there is one. Pure BrightScript, no SceneGraph; uses
' format.brs.

function latestSampleQuality(data as dynamic) as dynamic
    if type(data) <> "roAssociativeArray" then return invalid
    reports = data.reports
    if type(reports) <> "roArray" or reports.count() = 0 then return invalid
    newest = reports[reports.count() - 1]
    train = invalid
    validation = invalid
    for i = reports.count() - 1 to 0 step -1
        r = reports[i]
        if r.epoch = newest.epoch and r.source = newest.source
            if r.split = "train" and train = invalid then train = r
            if r.split = "validation" and validation = invalid then validation = r
        end if
    end for
    from = newest
    if train <> invalid then from = train
    if validation <> invalid then from = validation
    lowest = from.lowest
    if type(lowest) <> "roArray" then lowest = []
    return { source: newest.source, epoch: newest.epoch, train: train, validation: validation, lowestSplit: from.split, lowest: lowest }
end function

function sqCell(report as dynamic, field as string) as object
    if type(report) <> "roAssociativeArray" then return { text: dash(), score: invalid }
    v = report[field]
    if not isNum(v) then return { text: dash(), score: invalid }
    return { text: fmt(v * 100, 1), score: v * 100 }
end function

' The card's strings, scores on 0-100 with one decimal (the score kept for the colour); a null statistic or a missing
' split is the dash.
function sampleQualityDisplay(sq as dynamic) as object
    t = invalid
    v = invalid
    label = "NOT REPORTED"
    if type(sq) = "roAssociativeArray"
        t = sq.train
        v = sq.validation
        label = UCase(sq.source.toStr()) + " " + Chr(183) + " EPOCH " + fmt(sq.epoch, 0)
    end if
    return { label: label, trainMean: sqCell(t, "mean"), trainP10: sqCell(t, "p10"), trainMedian: sqCell(t, "median"), valMean: sqCell(v, "mean"), valP10: sqCell(v, "p10"), valMedian: sqCell(v, "median") }
end function

' At most n characters, the last an ellipsis.
function clipText(s as dynamic, n as integer) as string
    if s = invalid then return ""
    if isNum(s) then s = s.toStr()
    s = s.toStr()
    if Len(s) <= n then return s
    return Left(s, n - 1) + Chr(8230)
end function

' The lowest-scoring pairs panel: { subtitle, message ("" when there are rows), rows [{ score, input, target }] }, in
' the report's order (lowest first), input and target cut to 160 characters.
function pairsView(sq as dynamic) as object
    if type(sq) <> "roAssociativeArray" then return { subtitle: "No report yet", message: "No pairs reported yet.", rows: [] }
    dot = " " + Chr(183) + " "
    subtitle = UCase(sq.source.toStr()) + dot + "epoch " + fmt(sq.epoch, 0) + dot + sq.lowestSplit + " split, lowest first"
    rows = []
    for each p in sq.lowest
        if type(p) = "roAssociativeArray"
            score = dash()
            if isNum(p.quality) then score = fmt(p.quality * 100, 1)
            rows.push({ score: score, input: clipText(p.input_text, 160), target: clipText(p.target_text, 160) })
        end if
    end for
    msg = ""
    if rows.count() = 0 then msg = "No pairs reported yet."
    return { subtitle: subtitle, message: msg, rows: rows }
end function
