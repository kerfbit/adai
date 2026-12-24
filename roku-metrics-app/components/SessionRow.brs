' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.2.0
' @adai-reviewed: 2026-12-23
'
' SessionRow's drawing (TD-612). What it says comes from sessionRow() (source/logic/picker.brs), tested off the device.

sub init()
    m.border = m.top.findNode("border")
    m.bg = m.top.findNode("bg")
    m.key = m.top.findNode("key")
    m.badges = m.top.findNode("badges")
    m.stats = m.top.findNode("stats")
    m.key.font = "font:MediumBoldSystemFont"
    m.key.font.size = 28
    m.badges.font = "font:MediumBoldSystemFont"
    m.badges.font.size = 20
    m.stats.font = "font:MediumSystemFont"
    m.stats.font.size = 22
    m.watched = invalid
end sub

sub show()
    c = m.top.itemContent
    if c = invalid then return
    ' SessionPicker updates a row's rowData in place when a refresh lists the same sessions (TD-615): redraw on that
    ' too, watching only the current content node.
    if m.watched = invalid or not m.watched.isSameNode(c)
        if m.watched <> invalid then m.watched.unobserveField("rowData")
        c.observeField("rowData", "show")
        m.watched = c
    end if
    r = c.rowData
    if r = invalid then return
    m.key.text = r.key
    parts = []
    if r.watching then parts.push("WATCHING")
    if r.worldModel then parts.push("WORLD MODEL")
    parts.push(r.status)
    m.badges.text = parts.join("   ")
    if r.training then m.badges.color = "0x3FB950FF" else m.badges.color = "0x8B949EFF"
    m.stats.text = "Epoch " + r.epoch + "      " + r.lossLabel + " " + r.loss + "      Val " + r.val
    if r.watching then m.key.color = "0x58A6FFFF" else m.key.color = "0xE6EDF3FF"
end sub

sub showFocus()
    if m.top.focusPercent > 0.5
        m.border.color = "0x58A6FFFF"
        m.bg.color = "0x1C2330FF"
    else
        m.border.color = "0x30363DFF"
        m.bg.color = "0x0D1117FF"
    end if
end sub
