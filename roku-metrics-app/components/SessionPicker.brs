' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.2.0
' @adai-reviewed: 2026-12-23
'
' SessionPicker's drawing (TD-612). The rows, the message and the focus rule come from source/logic/picker.brs, tested
' off the device; MainScene does the fetching.

sub init()
    m.list = m.top.findNode("list")
    m.message = m.top.findNode("message")
    m.subtitleLabel = m.top.findNode("subtitle")
    for each pair in [["title", true, 36], ["subtitle", false, 24], ["message", false, 26], ["hint", false, 20]]
        l = m.top.findNode(pair[0])
        if pair[1] then l.font = "font:MediumBoldSystemFont" else l.font = "font:MediumSystemFont"
        l.font.size = pair[2]
    end for
    m.list.observeField("itemSelected", "onSelected")
    m.list.observeField("itemFocused", "onFocused")
    m.shown = []
end sub

sub showRows()
    rows = m.top.rows
    if rows = invalid then rows = []
    if sameRowKeys(m.shown, rows) and m.list.content <> invalid
        ' The same sessions in the same order: new numbers in place, the focus left alone (TD-615).
        for i = 0 to rows.count() - 1
            m.list.content.getChild(i).rowData = rows[i]
        end for
        m.shown = rows
        return
    end if
    m.shown = rows
    root = CreateObject("roSGNode", "ContentNode")
    for each r in rows
        item = root.createChild("ContentNode")
        item.addFields({ rowData: r })
    end for
    m.list.content = root
    m.list.visible = rows.count() > 0
    if rows.count() > 0 then m.list.jumpToItem = pickerFocusRow(rows, m.top.focusKey)
end sub

sub showMessage()
    m.message.text = m.top.message
    m.message.visible = m.top.message <> ""
end sub

sub showSubtitle()
    m.subtitleLabel.text = m.top.subtitle
end sub

sub onFocused()
    i = m.list.itemFocused
    if i >= 0 and i < m.shown.count() then m.top.currentKey = m.shown[i].key
end sub

sub onSelected()
    i = m.list.itemSelected
    if i >= 0 and i < m.shown.count() then m.top.selected = m.shown[i].key
end sub
