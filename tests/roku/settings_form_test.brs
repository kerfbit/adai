' TD-612: roku-metrics-app/source/logic/settings_form.brs: the Settings dialog's rules, as the Tizen app's
' openSettings(), saveSettings(), closeSettings() and updateUrlPreview() behave (TizenMetricsApp.md §2; TD-598,
' TD-601): it opens on the interval chosen (not the one in use), Save trims and falls back to the defaults, the
' poller's interval follows the choice, and with no session chosen both Save and Cancel go to the session picker.

function testSuite() as object
    return [
        { name: "the form opens on the stored values and the chosen interval", run: testOpen },
        { name: "the URL preview", run: testPreview },
        { name: "remote keys move between rows, change choices and pick actions", run: testKeys },
        { name: "edited text lands in the form", run: testEdit },
        { name: "Save: trimmed values, defaults for blanks, the poller follows the choice", run: testSave },
        { name: "where Save and Cancel go", run: testAfter },
        { name: "TD-617: Save refuses a port that isn't a number and goes to it", run: testSaveBadPort },
        { name: "TD-617: the address line names a bad port instead of an address", run: testPreviewLine },
    ]
end function

sub testOpen(t as object)
    f = settingsForm({ host: "10.0.0.5", port: "9090", poll: 5000, chart: "samples", sessionKey: "k" })
    assertEqual(t, f, { host: "10.0.0.5", port: "9090", poll: 5000, chart: "samples", row: 0 }, "a copy to edit, on the first row")
    assertEqual(t, settingsForm({ host: "h", port: "1", poll: 0, chart: "epochs", sessionKey: "" }).poll, 0, "Auto stays Auto, whatever interval the poller has adapted to")
    labels = []
    for each c in intervalChoices()
        labels.push(c.label)
    end for
    assertEqual(t, labels, ["Auto", "1 s", "2 s", "5 s", "10 s"], "interval choices")
    assertEqual(t, chartChoices(), [{ value: "epochs", label: "By Epoch" }, { value: "samples", label: "By Sample" }], "chart choices")
end sub

sub testPreview(t as object)
    assertEqual(t, urlPreview({ host: " 10.0.0.5 ", port: "9090" }), "http://10.0.0.5:9090", "trimmed")
    assertEqual(t, urlPreview({ host: "", port: "" }), "http://" + Chr(8230) + ":8081", "blank host and port")
end sub

sub testKeys(t as object)
    f = settingsForm({ host: "h", port: "1", poll: 0, chart: "epochs", sessionKey: "" })
    assertEqual(t, settingsFormRows(), ["host", "port", "interval", "chart", "save", "cancel"], "rows")
    assertEqual(t, settingsFormKey(f, "OK"), "editHost", "OK on the host edits it")
    assertEqual(t, settingsFormKey(f, "up"), "none", "nothing above the host")
    assertEqual(t, f.row, 0, "still on the host")
    settingsFormKey(f, "down")
    assertEqual(t, settingsFormKey(f, "OK"), "editPort", "OK on the port edits it")
    settingsFormKey(f, "down")
    settingsFormKey(f, "right")
    assertEqual(t, f.poll, 1000, "right: the next interval")
    settingsFormKey(f, "OK")
    assertEqual(t, f.poll, 2000, "OK also moves to the next one")
    settingsFormKey(f, "left")
    settingsFormKey(f, "left")
    assertEqual(t, f.poll, 0, "back to Auto")
    settingsFormKey(f, "left")
    assertEqual(t, f.poll, 10000, "and round to the last")
    settingsFormKey(f, "down")
    settingsFormKey(f, "OK")
    assertEqual(t, f.chart, "samples", "OK switches the chart mode")
    settingsFormKey(f, "right")
    assertEqual(t, f.chart, "epochs", "and so does right")
    settingsFormKey(f, "down")
    assertEqual(t, settingsFormKey(f, "OK"), "save", "Save")
    settingsFormKey(f, "down")
    assertEqual(t, settingsFormKey(f, "OK"), "cancel", "Cancel")
    assertEqual(t, settingsFormKey(f, "down"), "none", "nothing below Cancel")
    assertEqual(t, settingsFormKey(f, "back"), "cancel", "Back cancels")
    assertEqual(t, settingsFormKey(f, "options"), "none", "other keys do nothing")
end sub

sub testEdit(t as object)
    f = settingsForm({ host: "h", port: "1", poll: 0, chart: "epochs", sessionKey: "" })
    setFormText(f, "editHost", "192.168.1.20")
    setFormText(f, "editPort", "8082")
    assertEqual(t, [f.host, f.port], ["192.168.1.20", "8082"], "edited")
end sub

sub testSave(t as object)
    s = { host: "h", port: "1", poll: 0, chart: "epochs", sessionKey: "k" }
    p = newPoller(0)
    p.pollInterval = 700
    f = settingsForm(s)
    f.host = "  10.0.0.5 "
    f.port = ""
    saved = applySettingsForm(s, f, p)
    assertEqual(t, saved, { host: "10.0.0.5", port: "8081", poll: 0, chart: "epochs", sessionKey: "k" }, "trimmed, blank port to 8081")
    assertEqual(t, p.pollInterval, 700, "staying on Auto keeps the adapted interval")
    f.host = ""
    f.poll = 5000
    saved = applySettingsForm(saved, f, p)
    assertEqual(t, saved.host, "192.168.1.16", "a blank host is the default")
    assertEqual(t, [p.pollSetting, p.pollInterval], [5000, 5000], "a fixed choice is used as is")
    f.poll = 0
    applySettingsForm(saved, f, p)
    assertEqual(t, [p.pollSetting, p.pollInterval], [0, 2000], "switching to Auto starts from 2 s")
end sub

sub testAfter(t as object)
    assertEqual(t, afterSettings("save", "", true), "poll", "Save with a session: back to the dashboard, polling")
    assertEqual(t, afterSettings("save", "picker", true), "poll", "even when opened from the picker")
    assertEqual(t, afterSettings("save", "", false), "picker", "Save with no session: the picker, from the new server")
    assertEqual(t, afterSettings("cancel", "", true), "dashboard", "Cancel with a session: where it was opened from")
    assertEqual(t, afterSettings("cancel", "picker", true), "picker", "from the picker: the picker")
    assertEqual(t, afterSettings("cancel", "", false), "picker", "Cancel with no session: the picker (TD-601)")
end sub

sub testSaveBadPort(t as object)
    f = settingsForm({ host: "h", port: "8081", poll: 0, chart: "epochs", sessionKey: "" })
    f.port = "abc"
    f.row = 4
    assertEqual(t, settingsFormRows()[f.row], "save", "on Save")
    assertEqual(t, settingsFormKey(f, "OK"), "none", "Save doesn't close the dialog")
    assertEqual(t, settingsFormRows()[f.row], "port", "the focus moves to Port")
    f.port = " 9090 "
    f.row = 4
    assertEqual(t, settingsFormKey(f, "OK"), "save", "a good port (trimmed) saves")
    f.port = ""
    f.row = 4
    assertEqual(t, settingsFormKey(f, "OK"), "save", "a blank port saves (it means 8081)")
    s = { host: "h", port: "9090", poll: 0, chart: "epochs", sessionKey: "k" }
    f = settingsForm(s)
    f.port = "70000"
    assertEqual(t, applySettingsForm(s, f, newPoller(0)).port, "9090", "applySettingsForm keeps the old port for a bad one")
end sub

sub testPreviewLine(t as object)
    f = settingsForm({ host: "10.0.0.5", port: "9090", poll: 0, chart: "epochs", sessionKey: "" })
    assertEqual(t, settingsPreviewLine(f), "Address: http://10.0.0.5:9090", "a good port")
    f.port = "abc"
    assertEqual(t, settingsPreviewLine(f), "Port must be a number from 1 to 65535", "a bad one")
    f.port = ""
    assertEqual(t, settingsPreviewLine(f), "Address: http://10.0.0.5:8081", "blank is 8081")
end sub
