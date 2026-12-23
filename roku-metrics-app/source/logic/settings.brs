' @adai-status: experimental
' @adai-version: 0.1.0
' @adai-reviewed: 2026-12-22
'
' The dashboard's stored settings (TD-610): the Tizen app's keys and defaults (TizenMetricsApp.md §2), kept in a
' registry section instead of localStorage. loadSettings()/saveSettings() take the section (roRegistrySection("adai")
' on the TV; a stand-in in tests). Pure BrightScript, no SceneGraph.

function settingsDefaults() as object
    return { host: "192.168.1.16", port: "8081", poll: 0, chart: "epochs", sessionKey: "" }
end function

' TD-598: 0 = Auto; a fixed interval is one of the Settings choices. Anything else, unset or an adapted interval an
' old build saved, reads as Auto.
function parsePollSetting(stored as dynamic) as integer
    if stored = invalid then return 0
    v = Val(stored.toStr())
    for each choice in [1000, 2000, 5000, 10000]
        if v = choice then return choice
    end for
    return 0
end function

function loadSettings(section as object) as object
    s = settingsDefaults()
    if section.Exists("adai_host") and section.Read("adai_host") <> "" then s.host = section.Read("adai_host")
    if section.Exists("adai_port") and section.Read("adai_port") <> "" then s.port = section.Read("adai_port")
    if section.Exists("adai_poll") then s.poll = parsePollSetting(section.Read("adai_poll"))
    if section.Exists("adai_chart") and section.Read("adai_chart") = "samples" then s.chart = "samples"
    if section.Exists("adai_session_key") then s.sessionKey = section.Read("adai_session_key")
    return s
end function

sub saveSettings(section as object, s as object)
    section.Write("adai_host", s.host)
    section.Write("adai_port", s.port)
    section.Write("adai_poll", s.poll.toStr())
    section.Write("adai_chart", s.chart)
    section.Write("adai_session_key", s.sessionKey)
    section.Flush()
end sub

function apiBase(s as object) as string
    return "http://" + s.host + ":" + s.port
end function

' Every metrics route is session-scoped. Keys can't need escaping: the server only matches [A-Za-z0-9][A-Za-z0-9_-]{0,63}.
function sessionRoute(key as string, route as string) as string
    return "/api/sessions/" + key + route
end function
