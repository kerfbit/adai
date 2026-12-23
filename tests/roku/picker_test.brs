' TD-612: roku-metrics-app/source/logic/picker.brs: the session picker's rows and what a refresh does to them, as the
' Tizen app's renderSessionList() and fetchAndRenderSessions() behave (TizenMetricsApp.md §2): training sessions
' first, WATCHING for the one being watched, WORLD MODEL for a LeJEPA key, TRAINING/IDLE, then epoch, loss (Pred for a
' world model) and validation loss, a dash where the server reports nothing. A failed refresh keeps the last list.

function testSuite() as object
    return [
        { name: "rows from the recorded list: training first, in the server's order", run: testOrder },
        { name: "each row's badges and stats", run: testRowText },
        { name: "a successful refresh shows the rows, or says there are none", run: testRefreshOk },
        { name: "a failed refresh keeps the last list; with none it says the server can't be reached", run: testRefreshFails },
        { name: "the row to focus: the watched session, else the first", run: testFocusRow },
        { name: "a refresh with the same sessions in the same order keeps the rows in place", run: testSameRowKeys },
    ]
end function

function keysOf(rows as object) as object
    out = []
    for each r in rows
        out.push(r.key)
    end for
    return out
end function

sub testOrder(t as object)
    list = { sessions: [ { key: "idle-a", is_training: false }, { key: "train-b", is_training: true }, { key: "idle-c", is_training: false }, { key: "train-d", is_training: true } ] }
    assertEqual(t, keysOf(sessionRows(list, "")), ["train-b", "train-d", "idle-a", "idle-c"], "training first, order kept within each group")
    assertEqual(t, keysOf(sessionRows(fixtureResponse("sessions/list"), "")), ["lejepa-fixture-b", "lejepa-fixture-a", "chat-fixture", "0-default"], "the recorded list")
    assertEqual(t, sessionRows({ sessions: [] }, ""), [], "none")
    assertEqual(t, sessionRows(invalid, ""), [], "no answer")
end sub

sub testRowText(t as object)
    dash = Chr(8212)
    rows = sessionRows(fixtureResponse("sessions/list"), "chat-fixture")
    assertEqual(t, rows[0], { key: "lejepa-fixture-b", watching: false, worldModel: true, training: true, status: "TRAINING", epoch: "2 / 5", lossLabel: "Pred", loss: "0.4500", val: dash }, "a world model")
    assertEqual(t, rows[2], { key: "chat-fixture", watching: true, worldModel: false, training: true, status: "TRAINING", epoch: "3 / 4", lossLabel: "Loss", loss: "1.8500", val: dash }, "the watched chatbot session")
    assertEqual(t, rows[3], { key: "0-default", watching: false, worldModel: false, training: false, status: "IDLE", epoch: dash, lossLabel: "Loss", loss: dash, val: dash }, "an idle session with nothing reported")
    one = sessionRows({ sessions: [ { key: "k", is_training: true, current_epoch: 1, total_epochs: 2, current_loss: 2.5, current_validation_loss: 2.75 } ] }, "")
    assertEqual(t, one[0].val, "2.7500", "a reported validation loss")
end sub

sub testRefreshOk(t as object)
    p = newPickerState("http://h:1")
    out = pickerRefresh(p, { ok: true, data: fixtureResponse("sessions/list") }, "")
    assertEqual(t, out.rows.count(), 4, "four rows")
    assertEqual(t, out.message, "", "no message")
    assertEqual(t, out.subtitle, "Sessions on http://h:1", "subtitle")
    assertEqual(t, [out.status, out.label], ["connected", "Connected"], "connection")
    out = pickerRefresh(p, { ok: true, data: { sessions: [] } }, "")
    assertEqual(t, out.rows, [], "empty")
    assertEqual(t, out.message, "No sessions available. Waiting for a trainer to connect" + Chr(8230), "says so")
end sub

sub testRefreshFails(t as object)
    p = newPickerState("http://h:1")
    out = pickerRefresh(p, { ok: false, data: invalid }, "")
    assertEqual(t, out.rows, [], "nothing to keep")
    assertEqual(t, out.message, "Cannot reach http://h:1. Press * to change the server address.", "the error, with the way out")
    assertEqual(t, [out.status, out.label], ["disconnected", "Offline"], "connection")
    pickerRefresh(p, { ok: true, data: fixtureResponse("sessions/list") }, "")
    out = pickerRefresh(p, { ok: false, data: invalid }, "")
    assertEqual(t, out.rows.count(), 4, "the last list stays")
    assertEqual(t, out.message, "", "no error over it")
    assertEqual(t, out.label, "Offline", "but the connection says so")
end sub

sub testFocusRow(t as object)
    rows = sessionRows(fixtureResponse("sessions/list"), "chat-fixture")
    assertEqual(t, pickerFocusRow(rows, "chat-fixture"), 2, "the watched session")
    assertEqual(t, pickerFocusRow(rows, "gone"), 0, "else the first")
    assertEqual(t, pickerFocusRow([], ""), 0, "empty")
end sub

' TD-615: the picker refreshes every 5 s. Rebuilding the list and jumping to the focused key lost a Down pressed during
' the refresh in the simulator walk-through (the list's focus had moved on, its reported key not yet), so a refresh
' that lists the same sessions in the same order updates the rows in place and leaves the focus alone.
sub testSameRowKeys(t as object)
    a = [{ key: "x", loss: "1" }, { key: "y", loss: "2" }]
    assertTrue(t, sameRowKeys(a, [{ key: "x", loss: "9" }, { key: "y", loss: "8" }]), "same keys, new numbers")
    assertTrue(t, not sameRowKeys(a, [{ key: "y" }, { key: "x" }]), "reordered")
    assertTrue(t, not sameRowKeys(a, [{ key: "x" }]), "one gone")
    assertTrue(t, not sameRowKeys(a, [{ key: "x" }, { key: "y" }, { key: "z" }]), "one new")
    assertTrue(t, not sameRowKeys([], []), "nothing shown yet: build the list")
    assertTrue(t, not sameRowKeys(invalid, a), "no earlier rows")
end sub
