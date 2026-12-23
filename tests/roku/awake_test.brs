' The keep-awake: roku-metrics-app/source/logic/awake.brs. While the app is open, main.brs tells the TV every
' keepAwakeSeconds() that the user is still there (roAppManager.UpdateLastKeyPressTime()), so the screensaver,
' whose shortest wait a Roku offers is one minute, never starts. A Roku that lacks the call mustn't crash the app.

function testSuite() as object
    return [
        { name: "the interval is well under the shortest screensaver wait (1 minute)", run: testInterval },
        { name: "keepScreenAwake() reports a key press to the app manager", run: testCalls },
        { name: "an app manager without the call is survived, not a crash", run: testMissing },
    ]
end function

sub testInterval(t as object)
    assertEqual(t, keepAwakeSeconds(), 30, "every 30 s")
    assertTrue(t, keepAwakeSeconds() * 2 <= 60, "at least twice a minute")
end sub

sub testCalls(t as object)
    fake = { presses: 0 }
    fake.UpdateLastKeyPressTime = function() as void
        m.presses = m.presses + 1
    end function
    assertEqual(t, keepScreenAwake(fake), true, "reported")
    keepScreenAwake(fake)
    assertEqual(t, fake.presses, 2, "once per call")
end sub

sub testMissing(t as object)
    assertEqual(t, keepScreenAwake({}), false, "no such call: false, and the app carries on")
    assertEqual(t, keepScreenAwake(invalid), false, "no app manager at all")
end sub
