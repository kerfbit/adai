' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-23
'
' LowestPairsPanel's drawing (TD-614). The subtitle, rows and message come from pairsView(), tested off the device.

sub init()
    for each pair in [["title", true, 36], ["subtitle", false, 24], ["message", false, 26], ["hint", false, 20]]
        l = m.top.findNode(pair[0])
        if pair[1] then l.font = "font:MediumBoldSystemFont" else l.font = "font:MediumSystemFont"
        l.font.size = pair[2]
    end for
    m.list = m.top.findNode("list")
end sub

sub showView()
    v = m.top.view
    if v = invalid or v.rows = invalid then return
    m.top.findNode("subtitle").text = v.subtitle
    msg = m.top.findNode("message")
    msg.text = v.message
    msg.visible = v.message <> ""
    root = CreateObject("roSGNode", "ContentNode")
    for each r in v.rows
        item = root.createChild("ContentNode")
        item.addFields({ rowData: r })
    end for
    m.list.content = root
    m.list.visible = v.rows.count() > 0
    if v.rows.count() > 0 then m.list.jumpToItem = 0
end sub
