' TD-610: roku-metrics-app/source/logic/polling.brs: the poll interval, its label, and the poller's state between
' polls, as the Tizen dashboard's poll(), nextPollDelay(), adaptPollInterval() and updatePollLabel() behave
' (TizenMetricsApp.md §3, TD-598, TD-599). The poller is a plain object, so its rules are tested without timers.

function testSuite() as object
    return [
        { name: "a new poller starts at 2 s under Auto, or at the fixed interval", run: testNew },
        { name: "nextPollDelay: the interval, or at least 5 s after 10 failures", run: testNextDelay },
        { name: "adaptPollInterval: Auto follows 1000/sps, clamped, past a 10% change", run: testAdapt },
        { name: "pollLabel matches the Tizen footer", run: testLabel },
        { name: "one poll at a time, and none without a session", run: testOneAtATime },
        { name: "a success connects and resets the retry count", run: testSuccess },
        { name: "failures count up: Reconnecting, then Offline after 10", run: testFailures },
        { name: "a 404 is a lost session", run: testLost },
        { name: "an answer for an older generation is dropped", run: testStale },
        { name: "the sample-quality fetch time is kept, even from a failed poll", run: testSqLast },
        { name: "until the picker (TD-612): the first training session, else the first", run: testInterimSession },
    ]
end function

function okResult(gen as integer, sps as dynamic) as object
    return { generation: gen, ok: true, lost: false, current: { samples_per_second: sps, current_epoch: 1 }, sqFetched: invalid }
end function

function failResult(gen as integer, status as integer) as object
    return { generation: gen, ok: false, lost: status = 404, httpStatus: status, sqFetched: invalid }
end function

sub testNew(t as object)
    p = newPoller(0)
    assertEqual(t, p.pollInterval, 2000, "Auto starts at 2 s")
    assertEqual(t, p.retryCount, 0, "no retries")
    assertEqual(t, newPoller(5000).pollInterval, 5000, "a fixed interval")
end sub

sub testNextDelay(t as object)
    p = newPoller(1000)
    assertEqual(t, nextPollDelay(p), 1000, "the interval")
    p.retryCount = 9
    assertEqual(t, nextPollDelay(p), 1000, "9 failures")
    p.retryCount = 10
    assertEqual(t, nextPollDelay(p), 5000, "10 failures: at least 5 s")
    p.pollInterval = 10000
    assertEqual(t, nextPollDelay(p), 10000, "a longer interval stays")
end sub

sub testAdapt(t as object)
    p = newPoller(0)
    assertEqual(t, adaptPollInterval(p, 2), 500, "2 samples/s")
    assertEqual(t, adaptPollInterval(p, 1000), 200, "clamped at 200 ms")
    assertEqual(t, adaptPollInterval(p, 0.1), 5000, "clamped at 5 s")
    p.pollInterval = 2000
    assertEqual(t, adaptPollInterval(p, 0.52), 2000, "1923 ms is within 10% of 2000: unchanged")
    assertEqual(t, adaptPollInterval(p, 0), 2000, "no rate: unchanged")
    assertEqual(t, adaptPollInterval(p, invalid), 2000, "no value: unchanged")
    f = newPoller(5000)
    assertEqual(t, adaptPollInterval(f, 2), 5000, "a fixed interval is kept")
end sub

sub testLabel(t as object)
    assertEqual(t, pollLabel(newPoller(0)), "Polling: 2.00s  (0.50 polls/s, auto)", "Auto")
    assertEqual(t, pollLabel(newPoller(1000)), "Polling: 1.00s  (1.00 polls/s)", "fixed")
    p = newPoller(1000)
    p.retryCount = 10
    assertEqual(t, pollLabel(p), "Polling: 5.00s  (0.20 polls/s)", "slowed after failures")
end sub

sub testOneAtATime(t as object)
    p = newPoller(0)
    s = { host: "h", port: "1", chart: "samples" }
    assertEqual(t, beginPoll(p, s, "", 0), invalid, "no session, no poll")
    r = beginPoll(p, s, "chat-fixture", 1234)
    assertEqual(t, r, { generation: 0, base: "http://h:1", key: "chat-fixture", mode: "samples", sqLast: invalid, now: 1234 }, "the request")
    assertEqual(t, beginPoll(p, s, "chat-fixture", 1300), invalid, "one already in flight")
    finishPoll(p, okResult(0, invalid))
    assertTrue(t, beginPoll(p, s, "chat-fixture", 1400) <> invalid, "the next poll after the first settled")
end sub

sub testSuccess(t as object)
    p = newPoller(0)
    p.retryCount = 4
    beginPoll(p, { host: "h", port: "1", chart: "epochs" }, "k", 0)
    out = finishPoll(p, okResult(0, 2))
    assertEqual(t, out.stale, false, "not stale")
    assertEqual(t, out.outcome, "ok", "ok")
    assertEqual(t, out.status, "connected", "dot")
    assertEqual(t, out.label, "Connected", "label")
    assertEqual(t, p.retryCount, 0, "retries reset")
    assertEqual(t, out.delay, 500, "the interval adapted to 2 samples/s")
    assertEqual(t, p.inFlight, false, "settled")
end sub

sub testFailures(t as object)
    p = newPoller(1000)
    s = { host: "h", port: "1", chart: "epochs" }
    for i = 1 to 9
        beginPoll(p, s, "k", 0)
        out = finishPoll(p, failResult(0, 500))
    end for
    assertEqual(t, out.outcome, "failed", "failed")
    assertEqual(t, out.status, "connecting", "amber dot while retrying fast")
    assertEqual(t, out.label, "Reconnecting (9)", "the count")
    assertEqual(t, out.delay, 1000, "fast retry")
    beginPoll(p, s, "k", 0)
    out = finishPoll(p, failResult(0, 0))
    assertEqual(t, out.status, "disconnected", "red after 10")
    assertEqual(t, out.label, "Offline " + Chr(8212) + " retrying (10)", "offline")
    assertEqual(t, out.delay, 5000, "slow retry")
    beginPoll(p, s, "k", 0)
    out = finishPoll(p, okResult(0, invalid))
    assertEqual(t, out.label, "Connected", "recovered")
    assertEqual(t, out.delay, 1000, "back to the interval")
end sub

sub testLost(t as object)
    p = newPoller(0)
    beginPoll(p, { host: "h", port: "1", chart: "epochs" }, "k", 0)
    out = finishPoll(p, failResult(0, 404))
    assertEqual(t, out.outcome, "lost", "lost")
    assertEqual(t, out.label, "Session lost", "label")
    assertEqual(t, out.status, "disconnected", "dot")
    assertEqual(t, p.retryCount, 0, "not counted as a retry")
    assertEqual(t, p.inFlight, false, "settled")
end sub

sub testStale(t as object)
    p = newPoller(0)
    beginPoll(p, { host: "h", port: "1", chart: "epochs" }, "k", 0)
    stopPolling(p)
    assertEqual(t, p.pollGen, 1, "the generation moved on")
    assertEqual(t, p.inFlight, false, "stopping clears the in-flight poll")
    out = finishPoll(p, failResult(0, 500))
    assertEqual(t, out.stale, true, "dropped")
    assertEqual(t, p.retryCount, 0, "nothing counted")
end sub

sub testSqLast(t as object)
    p = newPoller(0)
    beginPoll(p, { host: "h", port: "1", chart: "epochs" }, "k", 0)
    r = failResult(0, 500)
    r.sqFetched = { epoch: 2, time: 5000 }
    finishPoll(p, r)
    assertEqual(t, p.sqLast, { epoch: 2, time: 5000 }, "kept from a failed poll, as Tizen sets it before fetching")
    req = beginPoll(p, { host: "h", port: "1", chart: "epochs" }, "k", 6000)
    assertEqual(t, req.sqLast, { epoch: 2, time: 5000 }, "passed to the next request")
    forgetSession(p)
    assertEqual(t, p.sqLast, invalid, "a new session starts empty")
end sub

sub testInterimSession(t as object)
    assertEqual(t, firstTrainingSession(fixtureResponse("sessions/list")), "lejepa-fixture-b", "the recorded list: a training session")
    idle = { sessions: [ { key: "a", is_training: false }, { key: "b", is_training: false } ] }
    assertEqual(t, firstTrainingSession(idle), "a", "none training: the first")
    mixed = { sessions: [ { key: "a", is_training: false }, { key: "b", is_training: true } ] }
    assertEqual(t, firstTrainingSession(mixed), "b", "the training one")
    assertEqual(t, firstTrainingSession({ sessions: [ { key: "x" }, { key: "y", is_training: true } ] }), "y", "a session without is_training is skipped")
    assertEqual(t, firstTrainingSession({ sessions: [] }), "", "none")
    assertEqual(t, firstTrainingSession(invalid), "", "no answer")
end sub
