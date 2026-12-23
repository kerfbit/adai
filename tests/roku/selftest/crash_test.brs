' Runner self-test (TD-609): the interpreter crashes partway; the runner must fail, not count it a pass.
function testSuite() as object
    return [ { name: "calls something that doesn't exist", run: testCrash } ]
end function

sub testCrash(t as object)
    f = invalid
    f()
end sub
