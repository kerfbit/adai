' TD-610: roku-metrics-app/source/logic/settings.brs: the stored settings, with the Tizen app's keys and defaults
' (TizenMetricsApp.md §2), read from and written to a registry section. A fake section stands in for
' roRegistrySection, so the test doesn't depend on the simulator's registry.

function testSuite() as object
    return [
        { name: "defaults match the Tizen app", run: testDefaults },
        { name: "stored values are read back, the poll setting through parsePollSetting", run: testLoad },
        { name: "an unknown chart mode reads as epochs", run: testChartMode },
        { name: "saving writes every key under the Tizen names and flushes", run: testSave },
        { name: "apiBase and session routes", run: testRoutes },
        { name: "TD-617: a port is digits from 1 to 65535", run: testValidPort },
        { name: "TD-617: a stored port that isn't one reads as the default", run: testStoredBadPort },
    ]
end function

function fakeSection(stored as object) as object
    return {
        data: stored, flushed: false,
        Exists: function(k as string) as boolean
            return m.data.DoesExist(k)
        end function,
        Read: function(k as string) as string
            if m.data.DoesExist(k) then return m.data[k]
            return ""
        end function,
        Write: function(k as string, v as string) as boolean
            m.data[k] = v
            return true
        end function,
        Flush: function() as boolean
            m.flushed = true
            return true
        end function,
    }
end function

sub testDefaults(t as object)
    assertEqual(t, settingsDefaults(), { host: "192.168.1.16", port: "8081", poll: 0, chart: "epochs", sessionKey: "" }, "defaults")
    assertEqual(t, loadSettings(fakeSection({})), settingsDefaults(), "an empty section reads as the defaults")
end sub

sub testLoad(t as object)
    s = loadSettings(fakeSection({ adai_host: "10.0.0.5", adai_port: "9090", adai_poll: "5000", adai_chart: "samples", adai_session_key: "chat-fixture" }))
    assertEqual(t, s, { host: "10.0.0.5", port: "9090", poll: 5000, chart: "samples", sessionKey: "chat-fixture" }, "every key")
    s = loadSettings(fakeSection({ adai_poll: "3000" }))
    assertEqual(t, s.poll, 0, "an adapted interval the old code saved reads as Auto")
end sub

sub testChartMode(t as object)
    assertEqual(t, loadSettings(fakeSection({ adai_chart: "bars" })).chart, "epochs", "unknown mode")
end sub

sub testSave(t as object)
    sec = fakeSection({})
    saveSettings(sec, { host: "10.0.0.5", port: "9090", poll: 2000, chart: "samples", sessionKey: "k-1" })
    assertEqual(t, sec.data, { adai_host: "10.0.0.5", adai_port: "9090", adai_poll: "2000", adai_chart: "samples", adai_session_key: "k-1" }, "written")
    assertTrue(t, sec.flushed, "flushed")
    assertEqual(t, loadSettings(sec), { host: "10.0.0.5", port: "9090", poll: 2000, chart: "samples", sessionKey: "k-1" }, "read back")
end sub

sub testRoutes(t as object)
    assertEqual(t, apiBase({ host: "192.168.1.16", port: "8081" }), "http://192.168.1.16:8081", "base")
    assertEqual(t, sessionRoute("chat-fixture", "/metrics/current"), "/api/sessions/chat-fixture/metrics/current", "route")
end sub

sub testValidPort(t as object)
    for each p in ["1", "80", "8081", "18081", "65535", "08081"]
        assertEqual(t, validPort(p), true, p + " is a port")
    end for
    for each p in ["", "0", "65536", "99999", "abc", "80 81", "-1", "+80", "8.0", " 80", "123456789012"]
        assertEqual(t, validPort(p), false, "'" + p + "' isn't a port")
    end for
end sub

sub testStoredBadPort(t as object)
    assertEqual(t, loadSettings(fakeSection({ adai_port: "abc" })).port, "8081", "letters")
    assertEqual(t, loadSettings(fakeSection({ adai_port: "70000" })).port, "8081", "out of range")
    assertEqual(t, loadSettings(fakeSection({ adai_port: "9090" })).port, "9090", "a good one is kept")
end sub
