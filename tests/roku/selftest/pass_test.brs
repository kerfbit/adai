' Runner self-test (TD-609): every assertion holds, including the JSON-style comparisons.
function testSuite() as object
    return [
        { name: "strings and numbers", run: testScalars },
        { name: "arrays and objects compare by value", run: testDeep },
    ]
end function

sub testScalars(t as object)
    assertEqual(t, "a" + "b", "ab", "concatenation")
    assertEqual(t, 1 + 1, 2, "an integer")
    assertEqual(t, 0.1 + 0.2, 0.3, "floats within tolerance")
    assertEqual(t, 2, 2.0, "an integer equals the same float")
    assertTrue(t, true, "true is true")
end sub

sub testDeep(t as object)
    assertEqual(t, [1, "x", invalid], ParseJson("[1, ""x"", null]"), "an array with a null")
    actual = { trainMean: { text: "61.2", score: 61.2 }, missing: invalid }
    assertEqual(t, actual, ParseJson("{""trainMean"": {""text"": ""61.2"", ""score"": 61.2}}"), "keys ignore case; an invalid value counts as absent")
end sub
