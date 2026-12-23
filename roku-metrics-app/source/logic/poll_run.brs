' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' One poll's requests (TD-610), as the Tizen dashboard's poll() makes them (TizenMetricsApp.md §3):
'   1. .../metrics/current          always; a failure fails the poll (a 404: the session is lost)
'   2. .../epochs                   always; a failure is invalid
'   3. .../metrics/history?max_records=200   in samples mode; a failure fails the poll (a 404 too)
'   4. .../metrics/lejepa           for a LeJEPA session; a failure is invalid
'   5. .../metrics/sample-quality   for a chatbot session when sampleQualityDue(); a failure is invalid
'                                   (keep what is shown), but the attempt still counts, as on Tizen
' fetch is a function(url) returning { status, body }: MetricsTask passes one built on roUrlTransfer (status 0 for a
' timeout or a connection error), tests pass a fake. Requests run one after another inside the Task. Pure
' BrightScript, no SceneGraph; uses settings.brs, display.brs and polling.brs.

function fetchJson(fetch as dynamic, url as string) as object
    r = fetch(url)
    status = 0
    if type(r) = "roAssociativeArray" and isNum(r.status) then status = r.status
    if status < 200 or status > 299 then return { ok: false, status: status, data: invalid }
    data = invalid
    k = type(r.body)
    if k = "String" or k = "roString" then data = ParseJson(r.body)
    if data = invalid then return { ok: false, status: status, data: invalid }
    return { ok: true, status: status, data: data }
end function

function runPoll(request as object, fetch as dynamic) as object
    base = request.base
    key = request.key
    url = function(base as string, key as string, route as string) as string
        return base + sessionRoute(key, route)
    end function
    result = { generation: request.generation, ok: false, lost: false, httpStatus: 0, isLejepa: false, current: invalid, epochs: invalid, history: invalid, lejepa: invalid, sampleQuality: invalid, sqFetched: invalid }

    cur = fetchJson(fetch, url(base, key, "/metrics/current"))
    if not cur.ok
        result.httpStatus = cur.status
        result.lost = cur.status = 404
        return result
    end if
    result.current = cur.data

    ep = fetchJson(fetch, url(base, key, "/epochs"))
    if ep.ok then result.epochs = ep.data

    if request.mode = "samples"
        hi = fetchJson(fetch, url(base, key, "/metrics/history?max_records=200"))
        if not hi.ok
            result.httpStatus = hi.status
            result.lost = hi.status = 404
            return result
        end if
        result.history = hi.data
    end if

    result.isLejepa = isLejepaSession(cur.data, key)
    if result.isLejepa
        lj = fetchJson(fetch, url(base, key, "/metrics/lejepa"))
        if lj.ok then result.lejepa = lj.data
    else if sampleQualityDue(request.sqLast, cur.data.current_epoch, request.now)
        result.sqFetched = { epoch: cur.data.current_epoch, time: request.now }
        sq = fetchJson(fetch, url(base, key, "/metrics/sample-quality"))
        if sq.ok then result.sampleQuality = sq.data
    end if

    result.ok = true
    result.httpStatus = 200
    return result
end function
