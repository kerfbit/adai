' Runner self-test (TD-619): --tv runs the logic as a Roku does where brs-cli differs. Int() takes a Float, so a
' Double passes through a 32-bit float first (the owner's TV showed 250000.5 as 250000.4992 that way); without --tv
' that test fails. A JSON number with a fraction is a Float on both, as the TV's precision step showed.
function testSuite() as object
    return [
        { name: "Int() takes a Float", run: testInt },
        { name: "a number with a fraction is a Float", run: testFloat },
    ]
end function

sub testInt(t as object)
    ' The harness compares numbers to about seven significant digits, so compare the text.
    assertEqual(t, demoInt(500005000.5#).toStr(), "500004992", "500005000.5 through a 32-bit float")
end sub

sub testFloat(t as object)
    ' 2.34565 as a Float rounds down at four decimals; as a Double it would round up.
    assertEqual(t, toFixedProbe(fixtureResponse("demo/precise").loss), "23456", "2.34565 as a Float")
end sub
