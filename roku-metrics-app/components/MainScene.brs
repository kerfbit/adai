' @adai-status: stable
' @adai-version: 1.0.0
' @adai-reviewed: 2026-12-23
'
' MainScene's behaviour. TD-608: the clock. TD-610: the poll loop. TD-611: the cards, both layouts, focus and the
' remote. TD-612: the session picker and Settings. TD-613: the loss chart. TD-614: sample quality and the pairs panel.
' The rules are in source/logic/ (settings, polling, display, dashboard, picker, settings_form, chart_math,
' sample_quality), tested off the device; this file wires them to nodes, timers and MetricsTask.
' Back on the bare dashboard isn't handled, so Roku leaves the app.

sub init()
    setFont(m.top.findNode("title"), true, 40)
    m.badge = m.top.findNode("badge")
    setFont(m.badge, true, 24)
    m.dot = m.top.findNode("connectionDot")
    m.connection = m.top.findNode("connectionLabel")
    setFont(m.connection, false, 24)
    m.clock = m.top.findNode("clock")
    setFont(m.clock, false, 32)
    m.status = m.top.findNode("status")
    setFont(m.status, false, 20)
    m.footer = m.top.findNode("footer")
    setFont(m.footer, false, 20)

    m.clockTimer = m.top.findNode("clockTimer")
    m.clockTimer.observeField("fire", "updateClock")
    updateClock()
    m.clockTimer.control = "start"
    m.noticeTimer = m.top.findNode("noticeTimer")
    m.noticeTimer.observeField("fire", "clearNotice")

    m.cards = {}
    group = m.top.findNode("cards")
    for each c in dashboardCards()
        card = CreateObject("roSGNode", "MetricCard")
        group.appendChild(card)
        m.cards[c.id] = card
    end for
    m.chart = m.top.findNode("chart")
    m.isLejepa = invalid
    m.focusId = ""
    applyLayout(false)
    showCards(cardsDisplay(invalid, invalid, false, ""))
    m.keys = m.top.findNode("keys")
    focusDashboard()

    m.registry = CreateObject("roRegistrySection", "adai")
    m.settings = loadSettings(m.registry)
    m.poller = newPoller(m.settings.poll)
    m.pollTimer = m.top.findNode("pollTimer")
    m.pollTimer.observeField("fire", "poll")
    m.task = invalid

    m.overlay = ""
    m.overlayClosedAt = invalid  ' when an OK last closed the picker or Settings (okEchoed(), TD-615)
    m.picker = m.top.findNode("picker")
    m.pickerList = m.picker.findNode("list")
    m.picker.observeField("selected", "onSessionSelected")
    m.pickerTimer = m.top.findNode("pickerTimer")
    m.pickerTimer.observeField("fire", "refreshPicker")
    m.pickerGen = 0
    m.pickerTask = invalid
    m.dialog = m.top.findNode("settingsDialog")
    m.dialog.observeField("action", "onSettingsAction")
    m.settingsFrom = ""
    m.pairs = m.top.findNode("pairs")
    m.pairsList = m.pairs.findNode("list")
    m.sampleQuality = invalid

    ' With a stored session, watch it; else the picker.
    if m.settings.sessionKey = "" then openPicker() else startPolling()
end sub

' A named system font at a given size: the label gets its own Font node, whose size is then set.
sub setFont(label as object, bold as boolean, size as integer)
    if bold then label.font = "font:MediumBoldSystemFont" else label.font = "font:MediumSystemFont"
    label.font.size = size
end sub

sub updateClock()
    now = CreateObject("roDateTime")
    now.ToLocalTime()
    m.clock.text = clockText(now.GetHours(), now.GetMinutes(), now.GetSeconds())
end sub

' --- Cards, layout and focus --------------------------------------------------------------------------------------

sub applyLayout(isLejepa as boolean)
    if m.isLejepa = isLejepa then return
    m.isLejepa = isLejepa
    m.layout = cardLayout(isLejepa)
    m.focus = focusMap(m.layout)
    for each id in m.cards
        place = m.layout[id]
        card = m.cards[id]
        card.translation = [place.x, place.y]
        card.w = place.w
        card.h = place.h
        card.visible = place.visible
    end for
    ' The chart sits inside its card, below the title.
    c = m.layout.chart
    m.chart.translation = [c.x + 16, c.y + 56]
    m.chart.w = c.w - 32
    m.chart.h = c.h - 72
    setFocusCard(keepFocus(m.focusId, m.layout))
end sub

' The dashboard's focus sits on the keys Group, which handles no key, so every key reaches onKeyEvent below. TD-615,
' on the owner's TV: focusing the scene itself left the focus on the hidden picker's list, a descendant of the scene, which
' then took Up/Down and OK. Focusing a sibling of the overlays takes it from them.
sub focusDashboard()
    m.keys.setFocus(true)
end sub

sub setFocusCard(id as string)
    if m.focusId <> "" and m.cards.DoesExist(m.focusId) then m.cards[m.focusId].focused = false
    m.focusId = id
    m.cards[id].focused = true
end sub

sub showCards(d as object)
    for each id in m.cards
        if m.layout[id].visible then m.cards[id].content = cardContent(id, d)
    end for
    m.badge.text = d.badge.text
    if d.badge.active then m.badge.color = levelColor("good") else m.badge.color = "0x8B949EFF"
end sub

sub notice(text as string)
    m.status.text = text
    m.noticeTimer.control = "stop"
    m.noticeTimer.control = "start"
end sub

sub clearNotice()
    m.status.text = ""
end sub

' --- Connection and polling (TD-610) ------------------------------------------------------------------------------

sub setConnection(status as string, label as string)
    colors = { connected: "0x3FB950FF", connecting: "0xD29922FF", disconnected: "0xF85149FF" }
    m.dot.color = colors[status]
    m.connection.text = label
end sub

sub startPolling()
    stopPolling(m.poller)
    forgetSession(m.poller)
    m.sampleQuality = invalid
    m.pollTimer.control = "stop"
    notice("Watching " + m.settings.sessionKey + " on " + apiBase(m.settings))
    poll()
end sub

sub poll()
    req = beginPoll(m.poller, m.settings, m.settings.sessionKey, nowMs())
    if req = invalid then return
    runTask(req, "onPollResult")
    m.footer.text = pollLabel(m.poller)
end sub

sub runTask(request as object, handler as string)
    m.task = CreateObject("roSGNode", "MetricsTask")
    m.task.observeField("result", handler)
    m.task.request = request
    m.task.control = "RUN"
end sub

sub onPollResult(event as object)
    result = event.getData()
    out = finishPoll(m.poller, result)
    if out.stale then return
    setConnection(out.status, out.label)
    if out.outcome = "lost"
        openPicker()
        return
    end if
    if out.outcome = "ok"
        applyLayout(result.isLejepa)
        ' TD-614: a report fetched this poll replaces the one shown; none fetched (not due, or failed) keeps it.
        if result.sampleQuality <> invalid then m.sampleQuality = latestSampleQuality(result.sampleQuality)
        d = cardsDisplay(result.current, result.lejepa, result.isLejepa, m.settings.sessionKey)
        d.sampleQuality = sampleQualityDisplay(m.sampleQuality)
        showCards(d)
        series = chartSeries(m.settings.chart, result.epochs, result.history, result.lejepa, result.isLejepa)
        if series <> invalid then m.chart.series = series
    end if
    m.pollTimer.duration = out.delay / 1000
    m.pollTimer.control = "start"
    m.footer.text = pollLabel(m.poller)
end sub

' --- The session picker (TD-612) ---------------------------------------------------------------------------------

sub openPicker()
    if m.overlay = "pairs" then closePairs()
    stopPolling(m.poller)
    m.pollTimer.control = "stop"
    m.overlay = "picker"
    m.pickerState = newPickerState(apiBase(m.settings))
    m.pickerGen = m.pickerGen + 1
    m.pickerTask = invalid
    m.picker.focusKey = m.settings.sessionKey
    m.picker.rows = []
    m.picker.subtitle = "Fetching sessions from " + apiBase(m.settings) + Chr(8230)
    m.picker.message = "Loading" + Chr(8230)
    m.picker.visible = true
    setConnection("connecting", "Connecting" + Chr(8230))
    focusPicker()
    refreshPicker()
    m.pickerTimer.control = "start"
end sub

sub focusPicker()
    if m.pickerList.visible then m.pickerList.setFocus(true) else m.picker.setFocus(true)
end sub

' Every 5 s while open, and on Play. One request at a time.
sub refreshPicker()
    if m.overlay <> "picker" or m.pickerTask <> invalid then return
    m.pickerTask = CreateObject("roSGNode", "MetricsTask")
    m.pickerTask.observeField("result", "onPickerSessions")
    m.pickerTask.request = { kind: "sessions", base: apiBase(m.settings), generation: m.pickerGen }
    m.pickerTask.control = "RUN"
end sub

sub onPickerSessions(event as object)
    r = event.getData()
    if r.generation <> m.pickerGen then return
    m.pickerTask = invalid
    if m.overlay <> "picker" then return
    out = pickerRefresh(m.pickerState, r, m.settings.sessionKey)
    setConnection(out.status, out.label)
    keep = m.picker.currentKey
    if keep = "" then keep = m.settings.sessionKey
    m.picker.focusKey = keep
    m.picker.rows = out.rows
    m.picker.message = out.message
    m.picker.subtitle = out.subtitle
    focusPicker()
end sub

sub hidePicker()
    m.pickerGen = m.pickerGen + 1
    m.pickerTask = invalid
    m.pickerTimer.control = "stop"
    m.picker.visible = false
    m.picker.currentKey = ""
    m.overlay = ""
    focusDashboard()
end sub

sub onSessionSelected()
    m.overlayClosedAt = nowMs()
    m.settings.sessionKey = m.picker.selected
    saveSettings(m.registry, m.settings)
    hidePicker()
    startPolling()
end sub

' --- The lowest-scoring pairs (TD-614) ---------------------------------------------------------------------------

sub openPairs()
    m.overlay = "pairs"
    m.pairs.view = pairsView(m.sampleQuality)
    m.pairs.visible = true
    if m.pairsList.visible then m.pairsList.setFocus(true) else m.pairs.setFocus(true)
end sub

' Back returns to the Sample Quality card, which still has the dashboard's focus.
sub closePairs()
    m.pairs.visible = false
    m.overlay = ""
    focusDashboard()
end sub

' --- Settings (TD-612) --------------------------------------------------------------------------------------------

sub openSettings()
    if m.overlay = "pairs" then closePairs()
    m.settingsFrom = m.overlay
    if m.overlay = "picker" then hidePicker()
    m.overlay = "settings"
    m.dialog.form = settingsForm(m.settings)
    m.dialog.visible = true
    m.dialog.setFocus(true)
end sub

sub onSettingsAction()
    m.overlayClosedAt = nowMs()
    action = m.dialog.action
    if action = "save"
        m.settings = applySettingsForm(m.settings, m.dialog.form, m.poller)
        saveSettings(m.registry, m.settings)
    end if
    m.dialog.visible = false
    m.overlay = ""
    focusDashboard()
    nextStep = afterSettings(action, m.settingsFrom, m.settings.sessionKey <> "")
    if nextStep = "poll"
        startPolling()
    else if nextStep = "picker"
        openPicker()
    end if
end sub

' --- The remote (plan §5) -----------------------------------------------------------------------------------------

function onKeyEvent(key as string, press as boolean) as boolean
    if not press then return false
    if okEchoed(key, nowMs(), m.overlayClosedAt)
        ' TD-619: the walk counts these on the debug console, to learn whether a Roku passes a list's OK on.
        print "MainScene: swallowed an echoed OK"
        return true
    end if
    action = keyAction(key, m.overlay, m.settings.sessionKey <> "")
    if action = "close"
        if m.overlay = "picker"
            hidePicker()
            startPolling()
        else if m.overlay = "pairs"
            closePairs()
        end if
        return true
    end if
    if action = "move"
        target = m.focus[m.focusId][LCase(key)]
        if target <> invalid then setFocusCard(target)
        return true
    end if
    if action = "activate" then action = activateAction(m.focusId)
    if action = "refresh"
        if m.overlay = "picker"
            refreshPicker()
        else if m.settings.sessionKey <> ""
            m.pollTimer.control = "stop"
            poll()
        end if
        return true
    end if
    if action = "toggleChart"
        if m.settings.chart = "samples" then m.settings.chart = "epochs" else m.settings.chart = "samples"
        saveSettings(m.registry, m.settings)
        notice("Chart: by " + m.settings.chart)
        return true
    end if
    if action = "openSettings"
        openSettings()
        return true
    end if
    if action = "openPicker"
        openPicker()
        return true
    end if
    if action = "openPairs"
        openPairs()
        return true
    end if
    return false
end function
