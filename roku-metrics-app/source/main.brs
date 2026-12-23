' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' Entry point of the Roku training-metrics dashboard (roku-metrics-app/, TD-608).
' Creates the SceneGraph screen, shows MainScene, and runs until the screen closes
' (Back on the bare dashboard, or Home). Everything else happens in components/.

sub Main()
    screen = CreateObject("roSGScreen")
    port = CreateObject("roMessagePort")
    screen.setMessagePort(port)
    screen.CreateScene("MainScene")
    screen.show()

    while true
        msg = wait(0, port)
        if type(msg) = "roSGScreenEvent" and msg.isScreenClosed() then return
    end while
end sub
