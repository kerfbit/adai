' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.3.1
' @adai-reviewed: 2026-12-23
'
' MetricCard's drawing (TD-611). What to show comes from cardContent() (source/logic/dashboard.brs), tested off the
' device; this file only places labels. Fonts are sized for the 1920x1080 (fhd) coordinate space.

sub init()
    m.border = m.top.findNode("border")
    m.bg = m.top.findNode("bg")
    m.title = m.top.findNode("title")
    m.hint = m.top.findNode("hint")
    m.value = m.top.findNode("value")
    m.sub = m.top.findNode("sub")
    m.barTrack = m.top.findNode("barTrack")
    m.barFill = m.top.findNode("barFill")
    m.stats = m.top.findNode("stats")
    m.flash = m.top.findNode("flash")
    m.lastValue = invalid
    m.gauge = invalid
    setFont(m.title, true, 22)
    setFont(m.hint, false, 20)
    setFont(m.sub, false, 22)
    resize()
end sub

' A named system font at a given size: the label gets its own Font node, whose size is then set.
sub setFont(label as object, bold as boolean, size as integer)
    if bold then label.font = "font:MediumBoldSystemFont" else label.font = "font:MediumSystemFont"
    label.font.size = size
end sub

sub resize()
    w = m.top.w
    h = m.top.h
    m.border.width = w
    m.border.height = h
    m.bg.width = w - 4
    m.bg.height = h - 4
    m.title.width = w - 40
    m.hint.width = w - 40
    m.value.width = w - 40
    m.sub.width = w - 40
    m.barTrack.translation = [20, h - 18]
    m.barTrack.width = w - 40
    m.barFill.translation = [20, h - 18]
    render()
end sub

sub showFocus()
    if m.top.focused then m.border.color = "0x58A6FFFF" else m.border.color = "0x30363DFF"
end sub

sub render()
    c = m.top.content
    if c = invalid or c.title = invalid then return
    w = m.top.w
    m.title.text = c.title
    m.hint.text = c.hint
    if c.hint = "ENABLED" then m.hint.color = levelColor("good") else m.hint.color = "0x484F58FF"

    ' A gauge (TD-613) sits at the right; the value and stats keep clear of it.
    textRight = w - 20
    hasGauge = type(c.gauge) = "roAssociativeArray"
    if hasGauge
        if m.gauge = invalid
            m.gauge = m.top.createChild("Gauge")
            if c.big
                m.gauge.radius = 78
            else if m.top.h >= 150
                m.gauge.radius = 50
            else
                m.gauge.radius = 44
            end if
        end if
        gx = w - m.gauge.boxWidth - 12
        if c.big
            gy = 46
        else if m.top.h >= 150
            gy = 40
        else
            gy = Int((m.top.h - m.gauge.boxHeight) / 2)
        end if
        m.gauge.translation = [gx, gy]
        m.gauge.reading = c.gauge
        textRight = gx - 20
    end if
    if m.gauge <> invalid then m.gauge.visible = hasGauge

    y = 46
    hasValue = type(c.value) = "roAssociativeArray"
    m.value.visible = hasValue
    if hasValue
        compact = c.sub <> "" or c.bar >= 0
        if c.big
            setFont(m.value, true, 64)
        else if compact
            setFont(m.value, true, 36)
        else
            setFont(m.value, true, 44)
        end if
        m.value.text = c.value.text
        m.value.color = levelColor(c.value.level)
        if m.lastValue <> invalid and m.lastValue <> c.value.text then m.flash.control = "start"
        m.lastValue = c.value.text
        if c.big
            y = 118
        else if compact
            y = 90
        else
            y = 98
        end if
    end if

    m.sub.text = c.sub
    m.sub.visible = c.sub <> ""
    m.sub.translation = [20, y - 6]
    if c.table <> invalid
        ' TD-615: the table's heads share this row at the right, and "GENERATION · EPOCH 3" at 22 px ran into
        ' "MEAN" (the simulator walk-through). Smaller, and stopped short of the first head's text (right-aligned
        ' in its 90 px box, so it starts about 50 px in), so a longer label is cut short rather than overlapping.
        setFont(m.sub, false, 18)
        m.sub.width = w - 20 - (c.table.head.count() - 1) * 100 - 90 + 30 - 20
    else
        setFont(m.sub, false, 22)
        m.sub.width = w - 40
    end if

    showBar = c.bar >= 0
    m.barTrack.visible = showBar
    m.barFill.visible = showBar
    if showBar
        fill = c.bar
        if fill > 1 then fill = 1
        m.barFill.width = (w - 40) * fill
    end if

    ' Stats: below the value for big cards and cards with no value; in the right half beside a normal value, unless a
    ' label is too long for half a card ("STDDEV ACROSS DIRECTIONS").
    longest = 0
    for each s in c.stats
        if Len(s.label) > longest then longest = Len(s.label)
    end for
    beside = hasValue and not c.big and c.stats.count() > 0 and longest <= 16 and not hasGauge
    if beside then left = Int(w / 2) else left = 20
    if beside then top = 50 else top = y
    rowH = 26
    if c.stats.count() > 4 then rowH = 29
    if not hasValue then top = 50
    if c.stats.count() = 4 then rowH = 24
    drawStats(c.stats, left, top, Int(textRight - left), rowH)
    drawTable(c.table, w)
end sub

' TD-614: Sample Quality's table: column heads on the sub line's row, at the right; then one row per split, its label
' at the left and three cells right-aligned in 100 px columns, each coloured by its level.
sub drawTable(table as dynamic, w as integer)
    g = m.top.findNode("table")
    if table = invalid
        if g <> invalid then g.visible = false
        return
    end if
    if g = invalid
        g = m.top.createChild("Group")
        g.id = "table"
    end if
    g.visible = true
    need = table.head.count() + table.rows.count() * (1 + table.head.count())
    while g.getChildCount() < need
        l = g.createChild("Label")
        l.width = 90
    end while
    k = 0
    for i = 0 to table.head.count() - 1
        l = g.getChild(k)
        k = k + 1
        setFont(l, true, 16)
        l.text = table.head[i]
        l.color = "0x8B949EFF"
        l.horizAlign = "right"
        l.width = 90
        l.translation = [w - 20 - (table.head.count() - 1 - i) * 100 - 90, 46]
    end for
    for r = 0 to table.rows.count() - 1
        row = table.rows[r]
        y = 72 + r * 24
        l = g.getChild(k)
        k = k + 1
        setFont(l, false, 20)
        l.text = row.label
        l.color = "0x8B949EFF"
        l.horizAlign = "left"
        l.width = 120
        l.translation = [20, y]
        for i = 0 to row.cells.count() - 1
            l = g.getChild(k)
            k = k + 1
            setFont(l, false, 20)
            l.text = row.cells[i].text
            l.color = levelColor(row.cells[i].level)
            l.horizAlign = "right"
            l.width = 90
            l.translation = [w - 20 - (row.cells.count() - 1 - i) * 100 - 90, y]
        end for
    end for
end sub

' One label/value row per stat, reusing the Label nodes between redraws.
sub drawStats(stats as object, left as integer, top as integer, width as integer, rowH as integer)
    need = stats.count() * 2
    while m.stats.getChildCount() < need
        l = CreateObject("roSGNode", "Label")
        setFont(l, false, 21)
        m.stats.appendChild(l)
    end while
    for i = 0 to m.stats.getChildCount() - 1
        m.stats.getChild(i).visible = i < need
    end for
    for i = 0 to stats.count() - 1
        s = stats[i]
        name = m.stats.getChild(i * 2)
        val = m.stats.getChild(i * 2 + 1)
        name.text = s.label
        name.color = "0x8B949EFF"
        name.translation = [left, top + i * rowH]
        name.width = width
        val.text = s.text
        val.color = levelColor(s.level)
        val.translation = [left, top + i * rowH]
        val.width = width
        val.horizAlign = "right"
    end for
end sub
