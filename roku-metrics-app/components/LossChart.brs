' @adai-status: stable
' @adai-version: 1.0.0
' @adai-reviewed: 2026-12-23
'
' LossChart's drawing (TD-613). What to draw and where is source/logic/chart_math.brs's, tested off the device; this
' file reuses Rectangle and Label nodes to match, so a redraw doesn't allocate hundreds of nodes every poll.

sub init()
    m.lastSig = invalid
    m.colors = [{ line: "0x58A6FFFF", dot: "0x58A6FFFF" }, { line: "0x3FB950FF", dot: "0x3FB950FF" }]
    for each id in ["legendTrain", "legendVal"]
        l = m.top.findNode(id)
        l.font = "font:MediumSystemFont"
        l.font.size = 20
    end for
    e = m.top.findNode("empty")
    e.font = "font:MediumSystemFont"
    e.font.size = 26
end sub

' Make group hold at least n children of the given type, hide the ones past n, and return it.
function pool(id as string, n as integer, kind as string) as object
    g = m.top.findNode(id)
    while g.getChildCount() < n
        c = g.createChild(kind)
        if kind = "Label"
            c.font = "font:MediumSystemFont"
            c.font.size = 18
            c.color = "0x8B949EFF"
        end if
    end while
    for i = 0 to g.getChildCount() - 1
        g.getChild(i).visible = i < n
    end for
    return g
end function

sub render()
    s = m.top.series
    if s = invalid or s.train = invalid then return
    sig = chartSignature(s)
    if m.lastSig <> invalid and sig = m.lastSig then return
    m.lastSig = sig
    ' TD-615: how long a redraw takes on the TV, for the debug console (port 8085); ecp_walk.py's chart_timing()
    ' reads this line. It times setting up the nodes, not the frame they are drawn in.
    t = CreateObject("roTimespan")
    n = draw(s)
    print "LossChart: redrew " + n.toStr() + " nodes in " + t.TotalMilliseconds().toStr() + " ms"
end sub

' Lay the chart out for series s, reusing the pooled nodes; returns how many nodes it shows.
function draw(s as object) as integer
    w = m.top.w
    h = m.top.h

    lt = m.top.findNode("legendTrain")
    lv = m.top.findNode("legendVal")
    lt.text = Chr(9679) + " " + s.trainName
    lv.text = Chr(9679) + " " + s.valName
    lv.translation = [w - 230, -36]
    lv.width = 200
    lt.translation = [w - 440, -36]
    lt.width = 200

    g = chartGeometry(s.train, s.val, s.labels, s.emptyText, w, h)
    empty = m.top.findNode("empty")
    empty.visible = g.empty
    if g.empty
        empty.text = g.emptyText
        empty.width = w
        empty.height = h
        for each id in ["grid", "yLabels", "xLabels", "lines0", "lines1", "dots0", "dots1"]
            pool(id, 0, "Rectangle")
        end for
        m.top.findNode("yAxis").visible = false
        m.top.findNode("xAxis").visible = false
        return 1
    end if

    p = g.plot
    ' The grid lines and their labels, the x labels, both axes and both legend labels, then each series'.
    nodes = 2 * g.grid.count() + g.xLabels.count() + 4
    grid = pool("grid", g.grid.count(), "Rectangle")
    ylab = pool("yLabels", g.grid.count(), "Label")
    for i = 0 to g.grid.count() - 1
        line = grid.getChild(i)
        line.translation = [p.left, g.grid[i].y]
        line.width = p.width
        line.height = 1
        line.color = "0xFFFFFF10"
        l = ylab.getChild(i)
        l.text = g.grid[i].text
        ' Wider than the left padding, into the card's margin, so a negative label ("-0.090") isn't cut.
        l.width = p.left + 8
        l.horizAlign = "right"
        l.translation = [-16, g.grid[i].y - 11]
    end for
    ' Flat and centred under their points, or, when chartGeometry() says they're too long for that, slanted 45 degrees,
    ' each hanging down to the left from its point. A Label turns about its top-left corner unless scaleRotateCenter
    ' says otherwise, and brs-cli ignores scaleRotateCenter, so the corner is placed where the turned label's right end
    ' lands under the point (0.7071 = sin 45 = cos 45), 6 px left and below to centre the text's line on it.
    xlab = pool("xLabels", g.xLabels.count(), "Label")
    lw = g.xLabelWidth
    for i = 0 to g.xLabels.count() - 1
        l = xlab.getChild(i)
        l.text = g.xLabels[i].text
        l.width = lw
        if g.xLabelSlant
            l.horizAlign = "right"
            l.translation = [g.xLabels[i].x - lw * 0.7071 - 6, p.top + p.height + 6 + lw * 0.7071]
            l.rotation = 0.7853982
        else
            l.horizAlign = "center"
            l.translation = [g.xLabels[i].x - lw / 2, p.top + p.height + 8]
            l.rotation = 0
        end if
    end for
    ya = m.top.findNode("yAxis")
    ya.visible = true
    ya.translation = [p.left - 1, p.top]
    ya.height = p.height
    xa = m.top.findNode("xAxis")
    xa.visible = true
    xa.translation = [p.left, p.top + p.height - 1]
    xa.width = p.width

    for si = 0 to 1
        ser = g.series[si]
        lines = pool("lines" + si.toStr(), ser.segments.count(), "Rectangle")
        for i = 0 to ser.segments.count() - 1
            seg = ser.segments[i]
            r = lines.getChild(i)
            r.width = seg.length + 1
            r.height = 3
            r.color = m.colors[si].line
            r.translation = [seg.x, seg.y - 1.5]
            r.scaleRotateCenter = [0, 1.5]
            r.rotation = seg.rotation
        end for
        dots = pool("dots" + si.toStr(), ser.points.count(), "Rectangle")
        for i = 0 to ser.points.count() - 1
            d = dots.getChild(i)
            d.width = 8
            d.height = 8
            d.color = m.colors[si].dot
            d.translation = [ser.points[i].x - 4, ser.points[i].y - 4]
        end for
        nodes = nodes + ser.segments.count() + ser.points.count()
    end for
    return nodes
end function
