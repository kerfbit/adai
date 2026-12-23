' Runner self-test (TD-609): a suite with no tests must fail, so a broken file can't pass by saying nothing.
function testSuite() as object
    return []
end function
