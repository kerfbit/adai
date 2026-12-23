' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' The header clock's text (TD-608). Pure BrightScript with no SceneGraph calls, like everything in
' source/logic/, so TD-609's off-device tests can run it. Matches the Tizen app's clock (app.js,
' pad2(h) + ':' + pad2(m) + ':' + pad2(s)).

function clockText(hours as integer, minutes as integer, seconds as integer) as string
    return pad2(hours) + ":" + pad2(minutes) + ":" + pad2(seconds)
end function

function pad2(n as integer) as string
    s = n.toStr()
    if Len(s) < 2 then s = "0" + s
    return s
end function
