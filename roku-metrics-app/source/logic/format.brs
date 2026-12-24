' @adai-status: stable
' @adai-version: 1.0.1
' @adai-reviewed: 2026-12-23
'
' Number and time formatting for the dashboard (TD-610), matching the Tizen app's fmt(), fmtInt(), fmtTime() and
' fmtLR() (tizen-metrics-app/js/app.js): the shared fixtures fmt.json, fmt_int.json, fmt_time.json and
' fmt_lr.json hold both apps to the same strings. BrightScript has no toFixed() or toExponential(), so they are
' written here. Pure BrightScript, no SceneGraph.
'
' TD-616: Int() stops at 2^31 - 1, so the rounding works in doubles (floorNum(), wholeDigits()) and a value of any
' size below 1e21 keeps its decimals. From 1e21 JavaScript itself switches to exponent form; toFixed() then returns
' BrightScript's toStr() (a value the dashboard shows as a dash or never meets, e.g. the server's 3.4e38 "no best
' validation loss yet", which display.brs already turns into a dash).
'
' TD-619, seen on the owner's TV: a Roku's Int() takes a Float, so a Double passes through a 32-bit float first. That
' holds every whole number below 2^24 but can round a fraction up to the next one, and above 2^24 it loses the last
' digits (250000.5 showed as 250000.4992). brs-cli's Int() is exact, so the off-TV suites also run with a Roku's
' (run_brs_tests.js --tv). Here Int() is used only below 2^23, then corrected by exact comparisons (floorSmall()), and
' larger values are split into millions.

function dash() as string
    return Chr(8212)
end function

function isNum(v as dynamic) as boolean
    k = type(v)
    return k = "Integer" or k = "roInt" or k = "roInteger" or k = "Float" or k = "roFloat" or k = "Double" or k = "roDouble" or k = "LongInteger" or k = "roLongInteger"
end function

' The largest whole number not above x, for |x| < 2^23. A Roku's Int() rounds x to a 32-bit float first, which is
' within a quarter of x there, so Int() is at most one off; the loops correct it exactly (TD-619).
function floorSmall(x as double) as double
    f = Int(x) * 1#
    while f > x
        f = f - 1#
    end while
    while f + 1# <= x
        f = f + 1#
    end while
    return f
end function

' The largest whole number not above x, as a double, for any size (TD-616: Int() stops at 2^31 - 1; TD-619: and on
' a Roku it takes a Float).
function floorNum(v as dynamic) as double
    x = v * 1#
    if x > -8388608# and x < 8388608# then return floorSmall(x)
    if x < 0
        f = -floorNum(-x)
        if f <> x then f = f - 1#
        return f
    end if
    h = floorNum(x / 1000000#)
    r = x - h * 1000000#
    while r < 0
        h = h - 1#
        r = r + 1000000#
    end while
    while r >= 1000000#
        h = h + 1#
        r = r - 1000000#
    end while
    return h * 1000000# + floorSmall(r)
end function

' The digits of a whole number n >= 0 given as a double, six at a time from a million (TD-616, TD-619: a whole
' number below a million is exact in a 32-bit float, so Int() gives it on a Roku too).
function wholeDigits(n as double) as string
    if n < 1000000# then return Int(n).toStr()
    h = floorNum(n / 1000000#)
    r = n - h * 1000000#
    while r < 0
        h = h - 1#
        r = r + 1000000#
    end while
    while r >= 1000000#
        h = h + 1#
        r = r - 1000000#
    end while
    lo = Int(r).toStr()
    while Len(lo) < 6
        lo = "0" + lo
    end while
    return wholeDigits(h) + lo
end function

' JavaScript's Number.prototype.toFixed(d): the sign of a negative value is kept even when it rounds to zero.
function toFixed(v as dynamic, d as integer) as string
    x = v * 1#
    neg = x < 0
    if neg then x = -x
    if x >= 1e21 then return v.toStr()
    p = 1#
    for i = 1 to d
        p = p * 10#
    end for
    n = floorNum(x * p + 0.5#)
    whole = floorNum(n / p)
    frac = n - whole * p
    while frac < 0
        whole = whole - 1#
        frac = frac + p
    end while
    while frac >= p
        whole = whole + 1#
        frac = frac - p
    end while
    out = wholeDigits(whole)
    if d > 0
        f = wholeDigits(frac)
        while Len(f) < d
            f = "0" + f
        end while
        out = out + "." + f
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
    n = floorNum(val * 1# + 0.5#)
    neg = n < 0
    if neg then n = -n
    digits = wholeDigits(n)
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
    s = floorNum(seconds * 1# + 0.5#)
    h = floorNum(s / 3600#)
    rest = s - h * 3600#
    while rest < 0
        h = h - 1#
        rest = rest + 3600#
    end while
    while rest >= 3600
        h = h + 1#
        rest = rest - 3600#
    end while
    r = Int(rest)
    mi = r \ 60
    se = r mod 60
    if h > 0 then return wholeDigits(h) + "h " + pad2(mi) + "m " + pad2(se) + "s"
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
