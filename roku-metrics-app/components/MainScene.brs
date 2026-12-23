' @adai-status: experimental
' @adai-version: 0.3.0
' @adai-reviewed: 2026-12-22
'
' MainScene's behaviour. TD-608: the clock. TD-610: the poll loop. TD-611: the cards, both layouts, focus and the
' remote. The rules are in source/logic/ (settings, polling, display, dashboard), tested off the device; this file
' wires them to nodes, timers and MetricsTask. Back on the bare dashboard isn't handled, so Roku leaves the app.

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
    m.isLejepa = invalid
    m.focusId = ""
    applyLayout(false)
    showCards(cardsDisplay(invalid, invalid, false, ""))
    m.top.setFocus(true)

    m.registry = CreateObject("roRegistrySection", "adai")
    m.settings = loadSettings(m.registry)
    m.poller = newPoller(m.settings.poll)
    m.pollTimer = m.top.findNode("pollTimer")
    m.pollTimer.observeField("fire", "poll")
    m.task = invalid

    if m.settings.sessionKey = "" then chooseSession() else startPolling()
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
    setFocusCard(keepFocus(m.focusId, m.layout))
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

' Until the session picker (TD-612): ask for the session list and watch the first one training.
sub chooseSession()
    stopPolling(m.poller)
    m.pollTimer.control = "stop"
    m.status.text = "Looking for a training session on " + apiBase(m.settings) + " ..."
    runTask({ kind: "sessions", base: apiBase(m.settings), generation: m.poller.pollGen }, "onSessions")
end sub

sub onSessions(event as object)
    r = event.getData()
    if r.generation <> m.poller.pollGen then return
    key = ""
    if r.ok then key = firstTrainingSession(r.data)
    if key = ""
        if r.ok then setConnection("connected", "Connected") else setConnection("disconnected", "Offline")
        if r.ok then m.status.text = "No sessions on " + apiBase(m.settings) + "; trying again." else m.status.text = "Can't reach " + apiBase(m.settings) + "; trying again."
        m.pollTimer.unobserveField("fire")
        m.pollTimer.observeField("fire", "chooseSession")
        m.pollTimer.duration = 5
        m.pollTimer.control = "start"
        return
    end if
    m.settings.sessionKey = key
    saveSettings(m.registry, m.settings)
    startPolling()
end sub

sub startPolling()
    stopPolling(m.poller)
    forgetSession(m.poller)
    m.pollTimer.control = "stop"
    m.pollTimer.unobserveField("fire")
    m.pollTimer.observeField("fire", "poll")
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
        m.settings.sessionKey = ""
        saveSettings(m.registry, m.settings)
        chooseSession()
        return
    end if
    if out.outcome = "ok"
        applyLayout(result.isLejepa)
        showCards(cardsDisplay(result.current, result.lejepa, result.isLejepa, m.settings.sessionKey))
    end if
    m.pollTimer.duration = out.delay / 1000
    m.pollTimer.control = "start"
    m.footer.text = pollLabel(m.poller)
end sub

' --- The remote (plan §5) -----------------------------------------------------------------------------------------

function onKeyEvent(key as string, press as boolean) as boolean
    if not press then return false
    action = keyAction(key, "", m.settings.sessionKey <> "")
    if action = "move"
        target = m.focus[m.focusId][LCase(key)]
        if target <> invalid then setFocusCard(target)
        return true
    end if
    if action = "activate" then action = activateAction(m.focusId)
    if action = "refresh"
        if m.settings.sessionKey <> ""
            m.pollTimer.control = "stop"
            poll()
        end if
        return true
    end if
    if action = "toggleChart"
        if m.settings.chart = "samples" then m.settings.chart = "epochs" else m.settings.chart = "samples"
        saveSettings(m.registry, m.settings)
        notice("Chart: " + m.settings.chart + " (the chart itself is TD-613)")
        return true
    end if
    if action = "openSettings"
        notice("Settings isn't built yet (TD-612)")
        return true
    end if
    if action = "openPicker"
        notice("The session picker isn't built yet (TD-612)")
        return true
    end if
    if action = "openPairs"
        notice("The lowest-scoring pairs aren't built yet (TD-614)")
        return true
    end if
    return false
end function
