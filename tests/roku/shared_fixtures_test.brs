' TD-609: the shared dashboard fixtures (tests/fixtures/metrics_dashboard/), run against roku-metrics-app's
' own logic. tests/tizen/shared_fixtures_test.js runs the same files against the Tizen app. Since TD-614 every
' fixture names its Roku helper, and one that doesn't fails here, as one without a Tizen helper fails there.

function testSuite() as object
    suite = []
    pending = []
    for each f in sharedFixtures()
        if f.roku <> invalid
            suite.push({ name: f.file + ": " + f.roku + "() gives what the fixture says", run: runFixture, fixture: f })
        else
            print "# pending: " + f.file + " (" + f.helper + " has no Roku helper yet)"
            pending.push(f.file)
        end if
    end for
    suite.push({ name: "every fixture names its Roku helper", run: testNonePending, pending: pending })
    return suite
end function

sub runFixture(t as object)
    f = t.test.fixture
    for each c in f.cases
        assertEqual(t, callFixtureHelper(f.roku, c.args), c.expected, c.name)
    end for
end sub

sub testNonePending(t as object)
    assertEqual(t, t.test.pending, [], "fixtures with no Roku helper")
end sub
