' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' Keeping the TV awake (the owner's request, December 22, 2026). A dashboard is watched, not used, so the remote sits
' idle and the Roku's screensaver would start after its wait (one minute at the shortest). While the app is open,
' main.brs calls keepScreenAwake() every keepAwakeSeconds(), which tells the TV a key was pressed
' (roAppManager.UpdateLastKeyPressTime()). The call is guarded, so a Roku without it carries on rather than ending the
' app. Pure BrightScript, no SceneGraph.

function keepAwakeSeconds() as integer
    return 30
end function

' True when the TV took the report; false (and nothing else happens) without an app manager or the call.
function keepScreenAwake(appManager as dynamic) as boolean
    if appManager = invalid then return false
    try
        appManager.UpdateLastKeyPressTime()
        return true
    catch e
        return false
    end try
end function
