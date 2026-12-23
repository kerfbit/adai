' Runner self-test (TD-609): fixtures arrive with their $response references inlined, and a helper
' named in a fixture can be called through callFixtureHelper().
function testSuite() as object
    return [ { name: "fixtures are loaded and dispatchable", run: testFixtures } ]
end function

sub testFixtures(t as object)
    fx = sharedFixtures()
    assertEqual(t, fx.count(), 2, "two fixture files")
    byHelper = {}
    for each f in fx
        byHelper[f.helper] = f
    end for
    c = byHelper["clockText"].cases[0]
    assertEqual(t, callFixtureHelper("clockText", c.args), c.expected, "dispatch to the logic file's clockText")
    assertEqual(t, byHelper["echoResponse"].cases[0].args[0], { epoch: 3, loss: 1.5 }, "a $response reference is inlined")
    assertEqual(t, byHelper["echoResponse"].cases[0].args[1], 1.5, "a $field picks part of a response")
    assertEqual(t, byHelper["echoResponse"].roku, invalid, "a fixture with no Roku helper yet")
end sub
