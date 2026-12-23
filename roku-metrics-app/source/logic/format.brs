' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' Number and time formatting for the dashboard (TD-610), matching the Tizen app's fmt(), fmtInt(), fmtTime() and
' fmtLR() (tizen-metrics-app/js/app.js): the shared fixtures fmt.json, fmt_int.json, fmt_time.json and
' fmt_lr.json hold both apps to the same strings. BrightScript has no toFixed() or toExponential(), so they are
' written here. Pure BrightScript, no SceneGraph.
'
' Limit: toFixed() rounds through a 32-bit integer, so a value whose scaled form passes 2^31 (for example
' 3.4e38, the server's "no best validation loss yet") is shown with BrightScript's own toStr(), not JavaScript's
' digits.

function dash() as string
    return Chr(8212)
end function

function isNum(v as dynamic) as boolean
    k = type(v)
    return k = "Integer" or k = "roInt" or k = "roInteger" or k = "Float" or k = "roFloat" or k = "Double" or k = "roDouble" or k = "LongInteger" or k = "roLongInteger"
end function

' JavaScript's Number.prototype.toFixed(d): the sign of a negative value is kept even when it rounds to zero.
function toFixed(v as dynamic, d as integer) as string
    x = v * 1#
    neg = x < 0
    if neg then x = -x
    p = 1
    for i = 1 to d
        p = p * 10
    end for
    scaled = x * p + 0.5
    if scaled >= 2147483647 then return v.toStr()
    n = Int(scaled)
    whole = (n \ p).toStr()
    out = whole
    if d > 0
        frac = (n mod p).toStr()
        while Len(frac) < d
            frac = "0" + frac
        end while
        out = whole + "." + frac
    end if
    if neg then out = "-" + out
    return out
end function

' JavaScript's Number.prototype.toExponential(d): "4.560e-5", "1.234e+5", "0.000e+0".
function toExponential(v as dynamic, d as integer) as string
    x = v * 1#
    sign = ""
    if x < 0
        sign = "-"
        x = -x
    end if
    e = 0
    if x > 0
        e = Int(Log(x) / Log(10))
        m = x / (10 ^ e)
        if m >= 10
            e = e + 1
        else if m < 1
            e = e - 1
        end if
    end if
    if x > 0 then m = x / (10 ^ e) else m = 0
    mant = toFixed(m, d)
    if Left(mant, 2) = "10"
        e = e + 1
        mant = toFixed(m / 10, d)
    end if
    if e < 0 then ex = "e-" + (-e).toStr() else ex = "e+" + e.toStr()
    return sign + mant + ex
end function

' fmt(): no value is the dash; a number to `decimals` places (4 by default).
function fmt(val as dynamic, decimals = 4 as integer) as string
    if isNum(val) then return toFixed(val, decimals)
    k = type(val)
    if k = "Boolean" or k = "roBoolean"
        if val then return "true"
        return "false"
    end if
    if (k = "String" or k = "roString") and val <> "" and val.toStr() = Val(val).toStr() then return val
    return dash()
end function

' fmtInt(): rounded half up (JavaScript's Math.round), with thousands separators.
function fmtInt(val as dynamic) as string
    if not isNum(val) then return dash()
    n = Int(val * 1# + 0.5)
    neg = n < 0
    if neg then n = -n
    digits = n.toStr()
    out = ""
    while Len(digits) > 3
        out = "," + Right(digits, 3) + out
        digits = Left(digits, Len(digits) - 3)
    end while
    out = digits + out
    if neg then out = "-" + out
    return out
end function

' fmtTime(): seconds as "1h 02m 05s", "02m 05s" or "45s"; no value or a negative is the dash.
function fmtTime(seconds as dynamic) as string
    if not isNum(seconds) then return dash()
    if seconds < 0 then return dash()
    s = Int(seconds * 1# + 0.5)
    h = s \ 3600
    mi = (s mod 3600) \ 60
    se = s mod 60
    if h > 0 then return h.toStr() + "h " + pad2(mi) + "m " + pad2(se) + "s"
    if mi > 0 then return pad2(mi) + "m " + pad2(se) + "s"
    return se.toStr() + "s"
end function

' fmtLR(): scientific notation below 1e-4, else up to seven decimals without trailing zeros.
function fmtLR(lr as dynamic) as string
    if not isNum(lr) then return dash()
    if lr < 0.0001 then return toExponential(lr, 3)
    s = toFixed(lr, 7)
    while Right(s, 1) = "0"
        s = Left(s, Len(s) - 1)
    end while
    if Right(s, 1) = "." then s = Left(s, Len(s) - 1)
    return s
end function
