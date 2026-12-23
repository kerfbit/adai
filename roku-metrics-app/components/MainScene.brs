' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' MainScene's behaviour (TD-608): ticks the header clock once a second. Back isn't handled, so
' on the bare dashboard it leaves the app, as the plan's key map says (docs/proposals/roku_metrics_app_plan.md §5).

sub init()
    m.clock = m.top.findNode("clock")
    m.clockTimer = m.top.findNode("clockTimer")
    m.clockTimer.observeField("fire", "updateClock")
    updateClock()
    m.clockTimer.control = "start"
end sub

sub updateClock()
    now = CreateObject("roDateTime")
    now.ToLocalTime()
    m.clock.text = clockText(now.GetHours(), now.GetMinutes(), now.GetSeconds())
end sub

function onKeyEvent(key as string, press as boolean) as boolean
    return false
end function
