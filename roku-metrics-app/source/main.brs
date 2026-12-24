' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.2.0
' @adai-reviewed: 2026-12-23
'
' Entry point of the Roku training-metrics dashboard (roku-metrics-app/, TD-608).
' Creates the SceneGraph screen, shows MainScene, and runs until the screen closes
' (Back on the bare dashboard, or Home). Everything else happens in components/.
' While it runs, the loop wakes every keepAwakeSeconds() to keep the screensaver away (source/logic/awake.brs).

sub Main()
    screen = CreateObject("roSGScreen")
    port = CreateObject("roMessagePort")
    screen.setMessagePort(port)
    screen.CreateScene("MainScene")
    screen.show()

    appManager = CreateObject("roAppManager")
    keepScreenAwake(appManager)
    while true
        msg = wait(keepAwakeSeconds() * 1000, port)
        if msg = invalid
            keepScreenAwake(appManager)
        else if type(msg) = "roSGScreenEvent" and msg.isScreenClosed()
            return
        end if
    end while
end sub
