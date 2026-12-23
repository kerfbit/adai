' TD-609: the shared dashboard fixtures (tests/fixtures/metrics_dashboard/), run against roku-metrics-app's
' own logic. tests/tizen/shared_fixtures_test.js runs the same files against the Tizen app. A fixture whose
' "roku" helper is still null (not ported yet, TD-610 to TD-614) is listed as pending, not failed.

function testSuite() as object
    suite = []
    for each f in sharedFixtures()
        if f.roku <> invalid
            suite.push({ name: f.file + ": " + f.roku + "() gives what the fixture says", run: runFixture, fixture: f })
        else
            print "# pending: " + f.file + " (" + f.helper + " has no Roku helper yet)"
        end if
    end for
    suite.push({ name: "at least one fixture runs on the Roku side", run: testSomethingRuns, count: suite.count() })
    return suite
end function

sub runFixture(t as object)
    f = t.test.fixture
    for each c in f.cases
        assertEqual(t, callFixtureHelper(f.roku, c.args), c.expected, c.name)
    end for
end sub

sub testSomethingRuns(t as object)
    assertTrue(t, t.test.count > 0, "no fixture has a Roku helper")
end sub
