' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-23
'
' Gauge's drawing (TD-613). The geometry (bands, ticks, angles, animation time) is source/logic/gauge_math.brs's,
' tested off the device. Tizen eases the needle with smoothstep; here Roku's inOutCubic, the nearest built-in ease.

sub init()
    m.needle = m.top.findNode("needle")
    m.hub = m.top.findNode("hub")
    m.sweep = m.top.findNode("sweep")
    m.sweepValue = m.top.findNode("sweepValue")
    m.name = ""
    m.needle.rotation = 3.14159265
    build()
end sub

sub build()
    r = m.top.radius
    m.cx = r + 40
    m.cy = 0.866 * (r + 20) + 16
    m.top.boxWidth = 2 * r + 80
    m.top.boxHeight = m.cy + 14
    m.needle.width = r - 6
    m.needle.translation = [m.cx, m.cy - 2]
    m.needle.scaleRotateCenter = [0, 2]
    m.hub.translation = [m.cx - 6, m.cy - 6]
    m.name = ""
end sub

' Draw the bands and ticks for a gauge kind (once per kind and radius).
sub drawDial(name as string)
    spec = gaugeSpec(name)
    r = m.top.radius
    bands = m.top.findNode("bands")
    while bands.getChildCount() > 0
        bands.removeChildIndex(0)
    end while
    colors = { good: "0x3FB950B0", warn: "0xD29922B0", error: "0xF85149B0" }
    for each s in gaugeBands(spec, r, 48)
        seg = bands.createChild("Rectangle")
        seg.width = s.length + 1
        seg.height = 8
        seg.color = colors[s.level]
        seg.translation = [m.cx + s.x, m.cy + s.y - 4]
        seg.scaleRotateCenter = [0, 4]
        seg.rotation = s.rotation
    end for
    ticks = m.top.findNode("ticks")
    while ticks.getChildCount() > 0
        ticks.removeChildIndex(0)
    end while
    for each k in gaugeTicks(spec, r)
        l = ticks.createChild("Label")
        l.font = "font:MediumSystemFont"
        l.font.size = 16
        l.color = "0x8B949EFF"
        l.width = 48
        l.horizAlign = "center"
        l.text = k.label
        l.translation = [m.cx + k.x - 24, m.cy + k.y - 10]
    end for
    m.name = name
end sub

' Move the needle to the reading's angle, from wherever it is now (an animation still running is replaced).
sub update()
    rd = m.top.reading
    if rd = invalid or rd.name = invalid then return
    if rd.name <> m.name then drawDial(rd.name)
    target = gaugeAngle(rd.value, gaugeSpec(rd.name))
    from = m.needle.rotation
    d = gaugeDuration(from, target)
    if d = 0 then return
    m.sweep.control = "stop"
    m.sweepValue.keyValue = [from, target]
    m.sweep.duration = d
    m.sweep.control = "start"
end sub
