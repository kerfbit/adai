' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' The dial gauges' maths (TD-613), as the Tizen app's initGauge() and updateGauge() draw them: a half dial from the
' minimum (left) to the maximum (right), green/amber/red bands split at the warn and error values, ticks at the given
' values, and a needle eased to its angle over |change| / pi * 900 ms, clamped to 300-800 ms. SceneGraph has no arcs:
' the bands are short segments for thin Rectangles, with their colour level. Positions are relative to the dial's
' centre, y down; angles and rotations are radians, counter-clockwise, 0 pointing right. Pure BrightScript, no
' SceneGraph; uses chart_math.brs (atan2, round4) and display.brs (rangeLevel).

function gaugeSpec(name as string) as object
    if name = "perplexity" then return { min: 0, max: 750, warn: 50, err: 500, ticks: [0, 50, 500, 750] }
    if name = "gradNorm" then return { min: 0, max: 20, warn: 1, err: 10, ticks: [0, 1, 10, 20] }
    return { min: 0, max: 6, warn: 2, err: 4, ticks: [0, 2, 4, 6] }
end function

' pi at the minimum, 0 at the maximum, clamped; no value reads as the minimum, as on Tizen.
function gaugeAngle(value as dynamic, spec as object) as dynamic
    pi = 3.14159265358979#
    pct = 0#
    if isNum(value) then pct = (value - spec.min) / (spec.max - spec.min)
    if pct < 0 then pct = 0
    if pct > 1 then pct = 1
    return (1 - pct) * pi
end function

' Seconds for the needle to move: 0 when the move is too small to animate.
function gaugeDuration(fromAngle as dynamic, toAngle as dynamic) as dynamic
    d = Abs(toAngle - fromAngle)
    if d < 0.001 then return 0
    t = d / 3.14159265358979# * 0.9
    if t < 0.3 then return 0.3
    if t > 0.8 then return 0.8
    return t
end function

' n chords around a half circle of radius r, left to right, each { x, y, length, rotation, level }.
function gaugeBands(spec as object, r as dynamic, n as integer) as object
    pi = 3.14159265358979#
    out = []
    for k = 0 to n - 1
        a0 = pi - k * pi / n
        a1 = pi - (k + 1) * pi / n
        x0 = r * Cos(a0)
        y0 = -r * Sin(a0)
        dx = r * Cos(a1) - x0
        dy = -r * Sin(a1) - y0
        mid = spec.min + ((k + 0.5) / n) * (spec.max - spec.min)
        out.push({ x: round4(x0), y: round4(y0), length: Sqr(dx * dx + dy * dy), rotation: -atan2(dy, dx), level: rangeLevel(mid, spec.warn, spec.err) })
    end for
    return out
end function

' The ticks: { value, label, x, y (the label's place, 20 px outside the dial), rotation (the tick's angle) }. A label
' within 0.35 rad of the next tick's is left blank, so 0 doesn't sit on 50 (perplexity) or 1 (gradient norm): the
' threshold is the one worth reading. Tizen draws both, overlapping.
function gaugeTicks(spec as object, r as dynamic) as object
    out = []
    ticks = spec.ticks
    for i = 0 to ticks.count() - 1
        v = ticks[i]
        a = gaugeAngle(v, spec)
        label = v.toStr()
        if i < ticks.count() - 1
            if Abs(a - gaugeAngle(ticks[i + 1], spec)) < 0.35 then label = ""
        end if
        out.push({ value: v, label: label, x: round4((r + 20) * Cos(a)), y: round4(-(r + 20) * Sin(a)), rotation: a })
    end for
    return out
end function
