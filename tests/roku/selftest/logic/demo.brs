' Runner self-test logic (TD-610), loaded with --logic in place of roku-metrics-app/source/logic/: a clockText
' whose seconds are optional, so a fixture case with fewer arguments can be checked.
function clockText(hours as integer, minutes as integer, seconds = -1 as integer) as string
    if seconds < 0 then return pad2(hours) + ":" + pad2(minutes)
    return pad2(hours) + ":" + pad2(minutes) + ":" + pad2(seconds)
end function

function pad2(n as integer) as string
    s = n.toStr()
    if Len(s) < 2 then s = "0" + s
    return s
end function

' TD-619: Int() as the logic calls it, for the --tv self-test.
function demoInt(x as dynamic) as dynamic
    return Int(x)
end function

' The value times 10^4, floored exactly in doubles (not through Int()), as text.
function toFixedProbe(x as dynamic) as string
    v = x * 10000#
    f = 0#
    while f + 1# <= v
        f = f + 1#
    end while
    return f.toStr()
end function
