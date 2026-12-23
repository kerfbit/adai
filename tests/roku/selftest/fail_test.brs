' Runner self-test (TD-609): one test passes, one fails with a message the runner must show.
function testSuite() as object
    return [
        { name: "this one passes", run: testGood },
        { name: "this one fails", run: testBad },
    ]
end function

sub testGood(t as object)
    assertEqual(t, 1, 1, "one")
end sub

sub testBad(t as object)
    assertEqual(t, { a: [1, 2] }, { a: [1, 3] }, "nested mismatch")
end sub
