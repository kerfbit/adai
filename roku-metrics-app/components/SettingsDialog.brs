' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.2.0
' @adai-reviewed: 2026-12-23
'
' SettingsDialog's drawing and keys (TD-612). The rules (rows, choices, the URL preview) are in
' source/logic/settings_form.brs, tested off the device; this file draws the rows and opens the keyboard.

sub init()
    setFont(m.top.findNode("title"), true, 36)
    setFont(m.top.findNode("preview"), false, 24)
    setFont(m.top.findNode("hint"), false, 20)
    m.rowsGroup = m.top.findNode("rows")
    m.preview = m.top.findNode("preview")
    ' Each row: y offset inside the rows group, its label, and what it shows.
    m.rowY = { host: 0, port: 76, interval: 196, chart: 272, save: 372, cancel: 444 }
    m.rowNodes = {}
    labels = { host: "Server", port: "Port", interval: "Poll interval", chart: "Chart", save: "Save", cancel: "Cancel" }
    for each id in settingsFormRows()
        g = CreateObject("roSGNode", "Group")
        g.translation = [0, m.rowY[id]]
        border = g.createChild("Rectangle")
        border.width = 820
        border.height = 60
        bg = g.createChild("Rectangle")
        bg.translation = [2, 2]
        bg.width = 816
        bg.height = 56
        name = g.createChild("Label")
        name.translation = [20, 14]
        name.width = 300
        name.text = labels[id]
        setFont(name, id = "save" or id = "cancel", 24)
        value = g.createChild("Label")
        value.translation = [300, 14]
        value.width = 500
        value.horizAlign = "right"
        setFont(value, false, 24)
        m.rowsGroup.appendChild(g)
        m.rowNodes[id] = { border: border, bg: bg, name: name, value: value }
    end for
    m.keyboard = invalid
end sub

sub setFont(label as object, bold as boolean, size as integer)
    if bold then label.font = "font:MediumBoldSystemFont" else label.font = "font:MediumSystemFont"
    label.font.size = size
end sub

function choiceText(choices as object, value as dynamic) as string
    parts = []
    for each c in choices
        if c.value = value then parts.push("[ " + c.label + " ]") else parts.push(c.label)
    end for
    return parts.join("   ")
end function

sub render()
    f = m.top.form
    if f = invalid or f.row = invalid then return
    rows = settingsFormRows()
    values = { host: f.host, port: f.port, interval: choiceText(intervalChoices(), f.poll), chart: choiceText(chartChoices(), f.chart), save: "", cancel: "" }
    for i = 0 to rows.count() - 1
        id = rows[i]
        n = m.rowNodes[id]
        n.value.text = values[id]
        focused = i = f.row
        if focused
            n.border.color = "0x58A6FFFF"
            n.bg.color = "0x1C2330FF"
        else
            n.border.color = "0x30363DFF"
            n.bg.color = "0x0D1117FF"
        end if
        n.name.color = "0xE6EDF3FF"
        n.value.color = "0xE6EDF3FF"
    end for
    ' TD-617: a bad port shows what is wrong with it, in the warning colour, instead of an address.
    m.preview.text = settingsPreviewLine(f)
    if Left(m.preview.text, 8) = "Address:" then m.preview.color = "0x8B949EFF" else m.preview.color = "0xF85149FF"
end sub

function onKeyEvent(key as string, press as boolean) as boolean
    ' TD-615, on the owner's TV: the hidden dialog kept the focus after closing and swallowed every key. Hidden, it
    ' passes them on to MainScene.
    if not m.top.visible then return false
    if not press then return true
    f = m.top.form
    action = settingsFormKey(f, key)
    m.top.form = f
    if action = "editHost" or action = "editPort"
        openKeyboard(action, f)
    else if action = "save" or action = "cancel"
        m.top.action = action
    end if
    return true
end function

sub openKeyboard(action as string, f as object)
    kb = CreateObject("roSGNode", "StandardKeyboardDialog")
    if action = "editHost"
        kb.title = "Server address"
        kb.text = f.host
    else
        kb.title = "Port"
        kb.text = f.port
    end if
    kb.buttons = ["OK", "Cancel"]
    kb.observeField("buttonSelected", "onKeyboardButton")
    kb.observeField("wasClosed", "onKeyboardClosed")
    m.keyboard = kb
    m.keyboardAction = action
    m.top.getScene().dialog = kb
end sub

sub onKeyboardButton()
    kb = m.keyboard
    if kb = invalid then return
    if kb.buttonSelected = 0
        f = m.top.form
        setFormText(f, m.keyboardAction, kb.text)
        m.top.form = f
    end if
    kb.close = true
end sub

sub onKeyboardClosed()
    m.keyboard = invalid
    ' Take the focus back from the keyboard only while Settings is still showing: if it has closed meanwhile, the
    ' focus belongs to MainScene (TD-615).
    if m.top.visible then m.top.setFocus(true)
end sub
