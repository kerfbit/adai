' TD-610: roku-metrics-app/source/logic/poll_run.brs: one poll's requests and how their failures count, as the
' Tizen dashboard's poll() does (TizenMetricsApp.md §3): /metrics/current always (its failure fails the poll),
' /epochs (a failure is invalid), /metrics/history in samples mode (its failure fails the poll), /metrics/lejepa
' for a LeJEPA session (a failure is invalid), /metrics/sample-quality for a chatbot session when due (a failure
' keeps what is shown). A fake fetch serves recorded responses and logs every URL; no network is involved.

function testSuite() as object
    return [
        { name: "a chatbot session in epochs mode: current, epochs, then sample quality (first poll)", run: testChatbotEpochs },
        { name: "samples mode adds the history", run: testSamplesMode },
        { name: "a LeJEPA session reads its own route and no sample quality", run: testLejepa },
        { name: "sample quality isn't fetched when not due", run: testSqNotDue },
        { name: "current: a 404 is a lost session, another failure a failed poll", run: testCurrentFails },
        { name: "an epochs failure doesn't fail the poll; a history failure does", run: testOtherFailures },
        { name: "lejepa and sample-quality failures keep the poll ok", run: testOptionalFailures },
        { name: "a reply that isn't JSON is a failure", run: testBadJson },
    ]
end function

sub serve(routes as object)
    g = GetGlobalAA()
    g.fakeRoutes = routes
    g.fakeLog = []
end sub

function fakeFetch(url as string) as object
    g = GetGlobalAA()
    g.fakeLog.push(url)
    r = g.fakeRoutes[url]
    if r = invalid then return { status: 404, body: "{" + Chr(34) + "error" + Chr(34) + ":" + Chr(34) + "not found" + Chr(34) + "}" }
    return r
end function

function recorded(name as string) as object
    return { status: 200, body: FormatJson(fixtureResponse(name)) }
end function

function req(key as string, mode as string, sqLast as dynamic) as object
    return { generation: 7, base: "http://h:1", key: key, mode: mode, sqLast: sqLast, now: 100000 }
end function

function url(key as string, route as string) as string
    return "http://h:1/api/sessions/" + key + route
end function

function chatRoutes() as object
    k = "chat-fixture"
    r = {}
    r[url(k, "/metrics/current")] = recorded("chatbot/metrics_current")
    r[url(k, "/epochs")] = recorded("chatbot/epochs")
    r[url(k, "/metrics/history?max_records=200")] = recorded("chatbot/metrics_history")
    r[url(k, "/metrics/sample-quality")] = recorded("chatbot/metrics_sample-quality")
    return r
end function

sub testChatbotEpochs(t as object)
    serve(chatRoutes())
    r = runPoll(req("chat-fixture", "epochs", invalid), fakeFetch)
    k = "chat-fixture"
    assertEqual(t, GetGlobalAA().fakeLog, [url(k, "/metrics/current"), url(k, "/epochs"), url(k, "/metrics/sample-quality")], "requests")
    assertEqual(t, r.generation, 7, "the generation comes back")
    assertEqual(t, r.ok, true, "ok")
    assertEqual(t, r.lost, false, "not lost")
    assertEqual(t, r.isLejepa, false, "chatbot")
    assertEqual(t, r.current.current_epoch, 3, "current")
    assertEqual(t, r.epochs.epoch_losses, [3.1, 2.4, 1.85], "epochs")
    assertEqual(t, r.history, invalid, "no history in epochs mode")
    assertEqual(t, r.lejepa, invalid, "no lejepa route")
    assertEqual(t, r.sampleQuality.reports.count(), 7, "sample quality")
    assertEqual(t, r.sqFetched, { epoch: 3, time: 100000 }, "fetch time and epoch")
end sub

sub testSamplesMode(t as object)
    serve(chatRoutes())
    r = runPoll(req("chat-fixture", "samples", invalid), fakeFetch)
    assertTrue(t, GetGlobalAA().fakeLog.count() = 4, "four requests")
    assertEqual(t, r.ok, true, "ok")
    assertEqual(t, r.history.records.count(), 3, "history")
end sub

sub testLejepa(t as object)
    k = "lejepa-fixture-b"
    routes = {}
    routes[url(k, "/metrics/current")] = recorded("lejepa-later/metrics_current")
    routes[url(k, "/epochs")] = recorded("lejepa-later/epochs")
    routes[url(k, "/metrics/lejepa")] = recorded("lejepa-later/metrics_lejepa")
    serve(routes)
    r = runPoll(req(k, "epochs", invalid), fakeFetch)
    assertEqual(t, GetGlobalAA().fakeLog, [url(k, "/metrics/current"), url(k, "/epochs"), url(k, "/metrics/lejepa")], "requests")
    assertEqual(t, r.isLejepa, true, "LeJEPA")
    assertEqual(t, r.lejepa.epoch_predictor_losses, [0.62, 0.41], "lejepa route")
    assertEqual(t, r.sampleQuality, invalid, "no sample quality")
    assertEqual(t, r.sqFetched, invalid, "nothing fetched")
end sub

sub testSqNotDue(t as object)
    serve(chatRoutes())
    r = runPoll(req("chat-fixture", "epochs", { epoch: 3, time: 90000 }), fakeFetch)
    assertTrue(t, GetGlobalAA().fakeLog.count() = 2, "current and epochs only")
    assertEqual(t, r.ok, true, "ok")
    assertEqual(t, r.sampleQuality, invalid, "not fetched: keep what is shown")
    assertEqual(t, r.sqFetched, invalid, "the last fetch stands")
end sub

sub testCurrentFails(t as object)
    serve({})
    r = runPoll(req("gone", "epochs", invalid), fakeFetch)
    assertEqual(t, r.ok, false, "failed")
    assertEqual(t, r.lost, true, "a 404 is a lost session")
    assertEqual(t, r.httpStatus, 404, "status")
    assertTrue(t, GetGlobalAA().fakeLog.count() = 1, "nothing else is asked for")
    routes = chatRoutes()
    routes[url("chat-fixture", "/metrics/current")] = { status: 500, body: "" }
    serve(routes)
    r = runPoll(req("chat-fixture", "epochs", invalid), fakeFetch)
    assertEqual(t, r.ok, false, "failed")
    assertEqual(t, r.lost, false, "a 500 isn't a lost session")
    routes[url("chat-fixture", "/metrics/current")] = { status: 0, body: invalid }
    serve(routes)
    r = runPoll(req("chat-fixture", "epochs", invalid), fakeFetch)
    assertEqual(t, r.ok, false, "a timeout (status 0) fails")
    assertEqual(t, r.lost, false, "and isn't lost")
end sub

sub testOtherFailures(t as object)
    routes = chatRoutes()
    routes[url("chat-fixture", "/epochs")] = { status: 503, body: "" }
    serve(routes)
    r = runPoll(req("chat-fixture", "epochs", invalid), fakeFetch)
    assertEqual(t, r.ok, true, "ok without epochs")
    assertEqual(t, r.epochs, invalid, "epochs invalid")
    routes = chatRoutes()
    routes.Delete(url("chat-fixture", "/metrics/history?max_records=200"))
    serve(routes)
    r = runPoll(req("chat-fixture", "samples", invalid), fakeFetch)
    assertEqual(t, r.ok, false, "a history failure fails the poll")
    assertEqual(t, r.lost, true, "and its 404 counts as lost, as on Tizen")
end sub

sub testOptionalFailures(t as object)
    k = "lejepa-fixture-b"
    routes = {}
    routes[url(k, "/metrics/current")] = recorded("lejepa-later/metrics_current")
    routes[url(k, "/epochs")] = recorded("lejepa-later/epochs")
    serve(routes)
    r = runPoll(req(k, "epochs", invalid), fakeFetch)
    assertEqual(t, r.ok, true, "ok without the lejepa route")
    assertEqual(t, r.lejepa, invalid, "lejepa invalid")
    routes = chatRoutes()
    routes.Delete(url("chat-fixture", "/metrics/sample-quality"))
    serve(routes)
    r = runPoll(req("chat-fixture", "epochs", invalid), fakeFetch)
    assertEqual(t, r.ok, true, "ok without sample quality (an older server's 404)")
    assertEqual(t, r.sampleQuality, invalid, "keep what is shown")
    assertEqual(t, r.sqFetched, { epoch: 3, time: 100000 }, "the attempt still counts, as on Tizen")
end sub

sub testBadJson(t as object)
    routes = chatRoutes()
    routes[url("chat-fixture", "/metrics/current")] = { status: 200, body: "<html>proxy error</html>" }
    serve(routes)
    r = runPoll(req("chat-fixture", "epochs", invalid), fakeFetch)
    assertEqual(t, r.ok, false, "failed")
    assertEqual(t, r.lost, false, "not lost")
end sub
