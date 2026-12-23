' @adai-status: experimental
' @adai-version: 0.2.0
' @adai-reviewed: 2026-12-22
'
' MainScene's behaviour. TD-608: the clock. TD-610: the poll loop. The rules are in source/logic/ (settings.brs,
' polling.brs, display.brs), tested off the device; this file wires them to a Timer and MetricsTask: one poll at a
' time, the next scheduled when it settles, an answer for an older generation dropped, a lost session (404) sends it
' back to choosing a session. Back isn't handled, so on the bare dashboard it leaves the app (plan §5).

sub init()
    m.clock = m.top.findNode("clock")
    m.clockTimer = m.top.findNode("clockTimer")
    m.clockTimer.observeField("fire", "updateClock")
    updateClock()
    m.clockTimer.control = "start"

    m.badge = m.top.findNode("badge")
    m.dot = m.top.findNode("connectionDot")
    m.connection = m.top.findNode("connectionLabel")
    m.status = m.top.findNode("status")
    m.footer = m.top.findNode("footer")
    m.lines = {}
    for each id in ["lossLine", "epochLine", "sampleLine", "secondLine", "lrLine", "gradLine", "throughputLine"]
        m.lines[id] = m.top.findNode(id)
    end for

    m.registry = CreateObject("roRegistrySection", "adai")
    m.settings = loadSettings(m.registry)
    m.poller = newPoller(m.settings.poll)
    m.pollTimer = m.top.findNode("pollTimer")
    m.pollTimer.observeField("fire", "poll")
    m.task = invalid

    if m.settings.sessionKey = "" then chooseSession() else startPolling()
end sub

sub updateClock()
    now = CreateObject("roDateTime")
    now.ToLocalTime()
    m.clock.text = clockText(now.GetHours(), now.GetMinutes(), now.GetSeconds())
end sub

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
    m.status.text = "Watching " + m.settings.sessionKey + " on " + apiBase(m.settings)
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
    if out.outcome = "ok" then showSummary(result)
    m.pollTimer.duration = out.delay / 1000
    m.pollTimer.control = "start"
    m.footer.text = pollLabel(m.poller)
end sub

' A few headline values until the cards (TD-611).
sub showSummary(result as object)
    d = cardsDisplay(result.current, result.lejepa, result.isLejepa, m.settings.sessionKey)
    m.badge.text = d.badge.text
    setLine("lossLine", d.lossLabel.text + "  " + d.loss.text, d.loss.level)
    setLine("epochLine", "Epoch " + d.epoch.text + "    " + d.epochSub.text, "")
    setLine("sampleLine", "Sample " + d.sample.text + "    " + d.sampleSub.text, "")
    if result.isLejepa
        setLine("secondLine", "SIGReg loss  " + d.sigregLoss.text + "    masking " + d.maskingRatio.text, "")
    else
        setLine("secondLine", "Validation loss  " + d.valLoss.text, d.valLoss.level)
    end if
    setLine("lrLine", "Learning rate  " + d.lr.text, d.lr.level)
    setLine("gradLine", "Gradient norm  " + d.gradNorm.text, d.gradNorm.level)
    setLine("throughputLine", "Throughput  " + d.throughput.text + " samples/s    ETA " + d.eta.text, "")
end sub

sub setLine(id as string, text as string, level as string)
    label = m.lines[id]
    label.text = text
    label.color = levelColor(level)
end sub

function onKeyEvent(key as string, press as boolean) as boolean
    return false
end function
