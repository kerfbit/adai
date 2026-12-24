' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-23
'
' PairRow's drawing (TD-614). What it says comes from pairsView() (source/logic/sample_quality.brs), tested off the device.

sub init()
    for each pair in [["score", true, 30], ["inLabel", true, 16], ["outLabel", true, 16], ["input", false, 21], ["target", false, 21]]
        l = m.top.findNode(pair[0])
        if pair[1] then l.font = "font:MediumBoldSystemFont" else l.font = "font:MediumSystemFont"
        l.font.size = pair[2]
    end for
    m.border = m.top.findNode("border")
    m.bg = m.top.findNode("bg")
end sub

sub show()
    c = m.top.itemContent
    if c = invalid or c.rowData = invalid then return
    r = c.rowData
    m.top.findNode("score").text = r.score
    m.top.findNode("input").text = r.input
    m.top.findNode("target").text = r.target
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
