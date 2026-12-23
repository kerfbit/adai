' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' The poller (TD-610): the Tizen dashboard's polling rules (TizenMetricsApp.md §3; TD-598, TD-599) on a plain
' object, so MainScene only wires them to a Timer and a Task, and tests need neither. One poll at a time; an
' answer for an older generation (stopPolling() moves it on) is dropped; a 404 is a lost session; after 10
' failures in a row the next poll waits at least 5 s; under Auto the interval follows the trainer's rate.
' Pure BrightScript, no SceneGraph; uses settings.brs and format.brs.

function newPoller(pollSetting as integer) as object
    interval = 2000
    if pollSetting > 0 then interval = pollSetting
    return { pollGen: 0, inFlight: false, retryCount: 0, maxRetry: 10, pollSetting: pollSetting, pollInterval: interval, sqLast: invalid }
end function

' The delay before the next poll: the interval, or at least 5 s once maxRetry polls in a row have failed.
function nextPollDelay(p as object) as integer
    if p.retryCount >= p.maxRetry
        if p.pollInterval > 5000 then return p.pollInterval
        return 5000
    end if
    return p.pollInterval
end function

' Auto only: 1000 / sps ms, clamped to 200-5000, when that differs from the interval by more than 10%.
function adaptPollInterval(p as object, sps as dynamic) as integer
    if p.pollSetting <> 0 then return p.pollInterval
    if not isNum(sps) then return p.pollInterval
    if sps <= 0 then return p.pollInterval
    n = Int(1000 / sps + 0.5)
    if n < 200 then n = 200
    if n > 5000 then n = 5000
    if Abs(n - p.pollInterval) / p.pollInterval > 0.10 then p.pollInterval = n
    return p.pollInterval
end function

' The footer: "Polling: 2.00s  (0.50 polls/s, auto)".
function pollLabel(p as object) as string
    delay = nextPollDelay(p)
    s = "Polling: " + toFixed(delay / 1000, 2) + "s  (" + toFixed(1000 / delay, 2) + " polls/s"
    if p.pollSetting = 0 then s = s + ", auto"
    return s + ")"
end function

' Reports arrive once per epoch: fetch on the first poll, a new epoch, or 30 s after the last fetch.
function sampleQualityDue(last as dynamic, epoch as dynamic, now as dynamic) as boolean
    if type(last) <> "roAssociativeArray" then return true
    if last.epoch <> epoch then return true
    return now - last.time >= 30000
end function

' Milliseconds on the wall clock, for sampleQualityDue().
function nowMs() as dynamic
    t = CreateObject("roDateTime")
    return t.AsSeconds() * 1000# + t.GetMilliseconds()
end function

' The request for one poll, or invalid when there is no session or a poll is already in flight.
function beginPoll(p as object, settings as object, key as string, now as dynamic) as dynamic
    if key = "" or p.inFlight then return invalid
    p.inFlight = true
    return { generation: p.pollGen, base: apiBase(settings), key: key, mode: settings.chart, sqLast: p.sqLast, now: now }
end function

' What a poll's result means: { stale } for an older generation, else outcome "ok", "failed" or "lost", the
' connection dot ("connected", "connecting", "disconnected") and label, and the delay before the next poll
' (-1 after a lost session: the caller opens the session picker instead).
function finishPoll(p as object, result as object) as object
    if result.generation <> p.pollGen then return { stale: true }
    p.inFlight = false
    if result.sqFetched <> invalid then p.sqLast = result.sqFetched
    if result.ok
        p.retryCount = 0
        sps = invalid
        if type(result.current) = "roAssociativeArray" then sps = result.current.samples_per_second
        adaptPollInterval(p, sps)
        return { stale: false, outcome: "ok", status: "connected", label: "Connected", delay: nextPollDelay(p) }
    end if
    if result.lost then return { stale: false, outcome: "lost", status: "disconnected", label: "Session lost", delay: -1 }
    p.retryCount = p.retryCount + 1
    if p.retryCount < p.maxRetry
        return { stale: false, outcome: "failed", status: "connecting", label: "Reconnecting (" + p.retryCount.toStr() + ")", delay: nextPollDelay(p) }
    end if
    return { stale: false, outcome: "failed", status: "disconnected", label: "Offline " + dash() + " retrying (" + p.retryCount.toStr() + ")", delay: nextPollDelay(p) }
end function

' Opening the picker, choosing a session or saving Settings: drop any answer still on its way.
sub stopPolling(p as object)
    p.pollGen = p.pollGen + 1
    p.inFlight = false
end sub

' A new session (or server): fetch its sample-quality reports afresh.
sub forgetSession(p as object)
    p.sqLast = invalid
end sub

' Until the session picker (TD-612): the first session that is training, else the first, from GET /api/sessions;
' "" with none.
function firstTrainingSession(list as dynamic) as string
    if type(list) <> "roAssociativeArray" then return ""
    sessions = list.sessions
    if type(sessions) <> "roArray" or sessions.count() = 0 then return ""
    for each s in sessions
        if type(s) = "roAssociativeArray"
            if (type(s.is_training) = "Boolean" or type(s.is_training) = "roBoolean") and s.is_training then return s.key
        end if
    end for
    if type(sessions[0]) = "roAssociativeArray" and sessions[0].key <> invalid then return sessions[0].key
    return ""
end function
