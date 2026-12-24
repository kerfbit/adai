' @adai-status: stable
' @adai-version: 1.0.0
' @adai-reviewed: 2026-12-23
'
' The Settings dialog's rules (TD-612), as the Tizen app's openSettings(), saveSettings(), closeSettings() and
' updateUrlPreview() behave (TizenMetricsApp.md §2; TD-598, TD-601). The form is a copy of the settings with the row
' in focus; settingsFormKey() moves between rows and changes the choices, applySettingsForm() saves, and
' afterSettings() says where the dashboard goes next. Pure BrightScript, no SceneGraph; uses settings.brs.

function intervalChoices() as object
    return [{ value: 0, label: "Auto" }, { value: 1000, label: "1 s" }, { value: 2000, label: "2 s" }, { value: 5000, label: "5 s" }, { value: 10000, label: "10 s" }]
end function

function chartChoices() as object
    return [{ value: "epochs", label: "By Epoch" }, { value: "samples", label: "By Sample" }]
end function

function settingsFormRows() as object
    return ["host", "port", "interval", "chart", "save", "cancel"]
end function

' Opens on the interval chosen (0 for Auto), not the one the poller has adapted to (TD-598).
function settingsForm(s as object) as object
    return { host: s.host, port: s.port, poll: s.poll, chart: s.chart, row: 0 }
end function

function urlPreview(f as object) as string
    h = f.host.Trim()
    p = f.port.Trim()
    if h = "" then h = Chr(8230)
    if p = "" then p = "8081"
    return "http://" + h + ":" + p
end function

' The dialog's address line (TD-617): the address the form makes, or, for a port that isn't one, what is wrong
' with it, so a bad port never looks as if it would work. Blank means 8081.
function settingsPreviewLine(f as object) as string
    p = f.port.Trim()
    if p <> "" and not validPort(p) then return "Port must be a number from 1 to 65535"
    return "Address: " + urlPreview(f)
end function

function choiceIndex(choices as object, value as dynamic) as integer
    for i = 0 to choices.count() - 1
        if choices[i].value = value then return i
    end for
    return 0
end function

' A remote key in the dialog. Up/down move between rows; left/right, and OK, step the interval or chart choice (round
' the end); OK on the host or port returns "editHost"/"editPort" (the dialog opens a keyboard), on Save "save", on
' Cancel "cancel"; Back is "cancel". Everything else is "none".
function settingsFormKey(f as object, key as string) as string
    k = LCase(key)
    rows = settingsFormRows()
    row = rows[f.row]
    if k = "back" then return "cancel"
    if k = "up"
        if f.row > 0 then f.row = f.row - 1
        return "none"
    end if
    if k = "down"
        if f.row < rows.count() - 1 then f.row = f.row + 1
        return "none"
    end if
    stepBy = 0
    if k = "right" or k = "ok" then stepBy = 1
    if k = "left" then stepBy = -1
    if row = "interval" and stepBy <> 0
        c = intervalChoices()
        f.poll = c[(choiceIndex(c, f.poll) + stepBy + c.count()) mod c.count()].value
        return "none"
    end if
    if row = "chart" and stepBy <> 0
        c = chartChoices()
        f.chart = c[(choiceIndex(c, f.chart) + stepBy + c.count()) mod c.count()].value
        return "none"
    end if
    if k <> "ok" then return "none"
    if row = "host" then return "editHost"
    if row = "port" then return "editPort"
    if row = "save"
        ' TD-617: a port that isn't one can't be saved; the focus goes to it.
        p = f.port.Trim()
        if p <> "" and not validPort(p)
            for i = 0 to rows.count() - 1
                if rows[i] = "port" then f.row = i
            end for
            return "none"
        end if
        return "save"
    end if
    if row = "cancel" then return "cancel"
    return "none"
end function

sub setFormText(f as object, action as string, text as string)
    if action = "editHost" then f.host = text
    if action = "editPort" then f.port = text
end sub

' Save: trimmed host and port, blanks back to the defaults; the poller follows the interval chosen: a fixed one is used
' as is, switching to Auto starts from 2 s, staying on Auto keeps the interval it has adapted to. Returns the new
' settings (the session key is kept).
function applySettingsForm(s as object, f as object, p as object) as object
    d = settingsDefaults()
    host = f.host.Trim()
    if host = "" then host = d.host
    port = f.port.Trim()
    if port = "" then port = d.port
    if not validPort(port) then port = s.port  ' settingsFormKey() refuses it first (TD-617)
    choice = parsePollSetting(f.poll)
    wasAuto = p.pollSetting = 0
    p.pollSetting = choice
    if choice > 0
        p.pollInterval = choice
    else if not wasAuto
        p.pollInterval = 2000
    end if
    return { host: host, port: port, poll: choice, chart: f.chart, sessionKey: s.sessionKey }
end function

' Where the dashboard goes after Save or Cancel: "poll" (back to the dashboard, polling afresh), "dashboard" (back,
' as it was) or "picker". With no session chosen both go to the picker (TD-601); Cancel returns to where Settings was
' opened from ("" for the dashboard, or "picker").
function afterSettings(action as string, openedFrom as string, hasSession as boolean) as string
    if not hasSession then return "picker"
    if action = "save" then return "poll"
    if openedFrom = "picker" then return "picker"
    return "dashboard"
end function
