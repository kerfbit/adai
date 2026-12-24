' @adai-status: beta        (capped by TD-619: no self-checking test drives it)
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-23
'
' MetricsTask's behaviour (TD-610). The request rules live in source/logic/poll_run.brs, tested off the device;
' this file only supplies the real fetch: roUrlTransfer, 5 s per request (then cancelled), status 0 for a timeout
' or a connection error.

sub init()
    m.top.functionName = "runTask"
end sub

sub runTask()
    req = m.top.request
    if req.kind = "sessions"
        r = fetchJson(httpGet, req.base + "/api/sessions")
        m.top.result = { kind: "sessions", generation: req.generation, ok: r.ok, httpStatus: r.status, data: r.data }
    else
        m.top.result = runPoll(req, httpGet)
    end if
end sub

function httpGet(url as string) as object
    transfer = CreateObject("roUrlTransfer")
    port = CreateObject("roMessagePort")
    transfer.SetMessagePort(port)
    transfer.SetUrl(url)
    transfer.RetainBodyOnError(true)
    if LCase(Left(url, 8)) = "https://"
        transfer.SetCertificatesFile("common:/certs/ca-bundle.crt")
        transfer.InitClientCertificates()
    end if
    if not transfer.AsyncGetToString() then return { status: 0, body: invalid }
    msg = wait(5000, port)
    if type(msg) = "roUrlEvent"
        code = msg.GetResponseCode()
        if code < 0 then code = 0
        return { status: code, body: msg.GetString() }
    end if
    transfer.AsyncCancel()
    return { status: 0, body: invalid }
end function
