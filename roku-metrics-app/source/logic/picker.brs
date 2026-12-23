' @adai-status: experimental
' @adai-version: 0.2.0
' @adai-reviewed: 2026-12-23
'
' The session picker's rules (TD-612), as the Tizen app's renderSessionList() and fetchAndRenderSessions() behave
' (TizenMetricsApp.md §2): training sessions first (the server's order kept within each group); WATCHING for the
' session being watched, WORLD MODEL for a LeJEPA key, TRAINING or IDLE; epoch, loss ("Pred" for a world model) and
' validation loss, the dash where nothing is reported. A failed refresh keeps the last list; only an empty one is
' replaced by the error. One deliberate difference: a refresh keeps focus on the same session (Tizen moves it back
' to the first row every 5 s). Pure BrightScript, no SceneGraph; uses format.brs and display.brs.

function sessionRows(list as dynamic, activeKey as string) as object
    if type(list) <> "roAssociativeArray" then return []
    sessions = list.sessions
    if type(sessions) <> "roArray" then return []
    training = []
    idle = []
    for each s in sessions
        if type(s) = "roAssociativeArray" and s.key <> invalid
            row = sessionRow(s, activeKey)
            if row.training then training.push(row) else idle.push(row)
        end if
    end for
    training.append(idle)
    return training
end function

function positiveFixed(v as dynamic) as string
    if isNum(v) and v > 0 then return fmt(v, 4)
    return dash()
end function

function sessionRow(s as object, activeKey as string) as object
    training = (type(s.is_training) = "Boolean" or type(s.is_training) = "roBoolean") and s.is_training
    worldModel = isLejepaSession(invalid, s.key)
    epoch = dash()
    if isNum(s.total_epochs) and s.total_epochs > 0 then epoch = fmt(s.current_epoch, 0) + " / " + fmt(s.total_epochs, 0)
    status = "IDLE"
    if training then status = "TRAINING"
    lossLabel = "Loss"
    if worldModel then lossLabel = "Pred"
    return { key: s.key, watching: s.key = activeKey, worldModel: worldModel, training: training, status: status, epoch: epoch, lossLabel: lossLabel, loss: positiveFixed(s.current_loss), val: positiveFixed(s.current_validation_loss) }
end function

function newPickerState(base as string) as object
    return { base: base, rows: [] }
end function

' One refresh's result ({ ok, data }): the rows to show, a message over them ("" for none), the subtitle and the
' connection dot and label.
function pickerRefresh(p as object, result as object, activeKey as string) as object
    if result.ok
        p.rows = sessionRows(result.data, activeKey)
        msg = ""
        if p.rows.count() = 0 then msg = "No sessions available. Waiting for a trainer to connect" + Chr(8230)
        return { rows: p.rows, message: msg, subtitle: "Sessions on " + p.base, status: "connected", label: "Connected" }
    end if
    msg = ""
    if p.rows.count() = 0 then msg = "Cannot reach " + p.base + ". Press * to change the server address."
    return { rows: p.rows, message: msg, subtitle: "Sessions on " + p.base, status: "disconnected", label: "Offline" }
end function

' Whether a refresh lists the same sessions in the same order as the rows shown (TD-615): then the picker updates the
' rows in place and leaves the focus where it is, rather than rebuilding the list and jumping to the focused key, which
' lost a key pressed during the refresh. Nothing shown yet counts as different.
function sameRowKeys(shown as dynamic, rows as dynamic) as boolean
    if type(shown) <> "roArray" or type(rows) <> "roArray" then return false
    if shown.count() = 0 or shown.count() <> rows.count() then return false
    for i = 0 to rows.count() - 1
        if shown[i].key <> rows[i].key then return false
    end for
    return true
end function

' The row to focus after a refresh: the given session's (the one focused before, or the one watched), else the first.
function pickerFocusRow(rows as object, preferKey as string) as integer
    for i = 0 to rows.count() - 1
        if rows[i].key = preferKey then return i
    end for
    return 0
end function
