' TD-611: roku-metrics-app/source/logic/dashboard.brs: the dashboard's cards, what each shows (from cardsDisplay()),
' where each sits for each layout, the focus map between them, and what each remote key does. The cards and their
' wording follow tizen-metrics-app/index.html; the screen fits 1920x1080 without scrolling (plan §4); the key map is
' the plan's §5 (a Roku remote has no colour keys).

function testSuite() as object
    return [
        { name: "three columns of cards, in the Tizen order, with the layout-only ones marked", run: testCards },
        { name: "chatbot layout: every chatbot card on screen, none overlapping", run: testChatbotLayout },
        { name: "LeJEPA layout: its cards take the chatbot cards' places, generation and sample quality go", run: testLejepaLayout },
        { name: "card contents for a recorded chatbot session", run: testChatbotContent },
        { name: "card contents for a recorded LeJEPA session", run: testLejepaContent },
        { name: "the loss, perplexity and gradient norm cards carry their gauges", run: testGauges },
        { name: "cards with a gauge are tall enough for it", run: testGaugeRoom },
        { name: "focus moves within a column and to the nearest card across", run: testFocusMap },
        { name: "hidden cards drop out of the focus map", run: testFocusMapLejepa },
        { name: "focus survives a layout change", run: testKeepFocus },
        { name: "keys on the dashboard", run: testDashboardKeys },
        { name: "keys with an overlay open", run: testOverlayKeys },
        { name: "OK on a card", run: testActivate },
        { name: "the OK that closed an overlay doesn't also press the focused card", run: testOkEcho },
    ]
end function

function idsOf(cards as object, column as integer) as object
    out = []
    for each c in cards
        if c.column = column then out.push(c.id)
    end for
    return out
end function

sub testCards(t as object)
    cards = dashboardCards()
    assertEqual(t, idsOf(cards, 0), ["epoch", "sample", "eta", "throughput", "advanced"], "left column")
    assertEqual(t, idsOf(cards, 1), ["loss", "validation", "sigreg", "chart"], "middle column")
    assertEqual(t, idsOf(cards, 2), ["lr", "perplexity", "variance", "gradNorm", "session", "genQuality", "sampleQuality"], "right column")
    only = {}
    for each c in cards
        only[c.id] = c.only
    end for
    assertEqual(t, only, { epoch: "", sample: "", eta: "", throughput: "", advanced: "", loss: "", validation: "chatbot", sigreg: "lejepa", chart: "", lr: "", perplexity: "chatbot", variance: "lejepa", gradNorm: "", session: "", genQuality: "chatbot", sampleQuality: "chatbot" }, "layout-only cards")
end sub

sub checkFits(t as object, layout as object, label as string)
    columns = [[], [], []]
    for each id in layout
        c = layout[id]
        if c.visible
            assertTrue(t, c.x >= 0 and c.x + c.w <= 1920, label + ": " + id + " fits across")
            assertTrue(t, c.y >= 160 and c.y + c.h <= 1048, label + ": " + id + " fits down (" + c.y.toStr() + "+" + c.h.toStr() + ")")
            columns[c.column].push(c)
        end if
    end for
    for each col in columns
        for i = 0 to col.count() - 1
            for j = 0 to col.count() - 1
                if i <> j
                    a = col[i]
                    b = col[j]
                    assertTrue(t, a.y + a.h <= b.y or b.y + b.h <= a.y, label + ": " + a.id + " and " + b.id + " don't overlap")
                end if
            end for
        end for
    end for
end sub

sub testChatbotLayout(t as object)
    layout = cardLayout(false)
    checkFits(t, layout, "chatbot")
    visible = []
    for each c in dashboardCards()
        if layout[c.id].visible then visible.push(c.id)
    end for
    assertEqual(t, visible, ["epoch", "sample", "eta", "throughput", "advanced", "loss", "validation", "chart", "lr", "perplexity", "gradNorm", "session", "genQuality", "sampleQuality"], "visible")
    assertTrue(t, layout.epoch.x < layout.loss.x and layout.loss.x < layout.lr.x, "columns left to right")
    assertTrue(t, layout.epoch.y < layout.sample.y, "stacked down")
end sub

sub testLejepaLayout(t as object)
    chat = cardLayout(false)
    lj = cardLayout(true)
    checkFits(t, lj, "lejepa")
    assertEqual(t, lj.validation.visible, false, "no validation card")
    assertEqual(t, lj.sigreg.visible, true, "SIGReg card")
    assertEqual(t, lj.sigreg.y, chat.validation.y, "in the validation card's place")
    assertEqual(t, lj.variance.y, chat.perplexity.y, "variance in perplexity's place")
    assertEqual(t, lj.genQuality.visible, false, "no generation quality")
    assertEqual(t, lj.sampleQuality.visible, false, "no sample quality")
    assertEqual(t, chat.sigreg.visible, false, "the chatbot layout has no SIGReg card")
end sub

function stat(label as string, text as string, level = "" as string) as object
    return { label: label, text: text, level: level }
end function

sub testChatbotContent(t as object)
    d = cardsDisplay(pinnedCurrent("chatbot/metrics_current"), invalid, false, "chat-fixture")
    dash = Chr(8212)
    c = cardContent("epoch", d)
    assertEqual(t, [c.title, c.value.text, c.sub], ["EPOCH PROGRESS", "3 / 4", "75%  complete"], "epoch")
    assertEqual(t, c.bar, 0.75, "epoch bar")
    c = cardContent("sample", d)
    assertEqual(t, [c.title, c.value.text, c.sub, c.bar], ["SAMPLE PROGRESS", "2 / 2", "100% " + dash + " total: 6", 1], "sample")
    c = cardContent("eta", d)
    assertEqual(t, [c.title, c.value.text, c.sub, c.bar], ["TIME REMAINING", "0s", "Elapsed: 0s", -1], "eta, no bar")
    c = cardContent("throughput", d)
    assertEqual(t, [c.title, c.value.text, c.sub], ["THROUGHPUT", "26.549", "samples / second"], "throughput")
    c = cardContent("advanced", d)
    assertEqual(t, c.title, "ADVANCED DIAGNOSTICS", "advanced")
    assertEqual(t, c.value, invalid, "no headline value")
    assertEqual(t, c.stats, [stat("Gradient Variance", "0.001230"), stat("Compute Ratio", "80.0%"), stat("Weight Update", "4.560e-5"), stat("Act. Saturation", dash), stat("Attn Entropy", dash), stat("Gates (world/mem)", "L0 0.25/" + dash + " L2 0.03/-0.50"), stat("Padding Eff.", dash), stat("Grad Clip", dash), stat("Clip Spikes", "0", "good")], "the nine diagnostics")
    c = cardContent("loss", d)
    assertEqual(t, [c.title, c.value.text, c.value.level, c.big], ["TRAINING LOSS", "1.8500", "good", true], "loss")
    assertEqual(t, c.stats, [stat("RUNNING AVG", "1.8500"), stat("BEST EPOCH", "0")], "loss stats")
    c = cardContent("validation", d)
    assertEqual(t, [c.title, c.value.text, c.value.level], ["VALIDATION LOSS", "2.2000", "good"], "validation")
    assertEqual(t, c.stats[1], stat("RUNNING AVG", dash), "validation running average")
    c = cardContent("chart", d)
    assertEqual(t, c.title, "LOSS HISTORY", "chart title")
    c = cardContent("lr", d)
    assertEqual(t, [c.title, c.value.text, c.value.level], ["LEARNING RATE", "0.0001", "good"], "learning rate")
    c = cardContent("perplexity", d)
    assertEqual(t, [c.title, c.value.text], ["PERPLEXITY", "6.36"], "perplexity")
    assertEqual(t, c.stats, [stat("VAL PERPLEXITY", "9.03"), stat("VAL ACCURACY", "43.0%")], "perplexity stats")
    c = cardContent("gradNorm", d)
    assertEqual(t, [c.title, c.value.text, c.value.level], ["GRADIENT NORM", "1.2000", "warn"], "gradient norm")
    c = cardContent("session", d)
    assertEqual(t, [c.title, c.hint], ["SESSION TOTALS", "OK " + Chr(9656) + " Switch"], "session")
    assertEqual(t, c.stats, [stat("Total Samples", "6"), stat("Session ID", "1"), stat("Total Time", "0s"), stat("Best Epoch", "0")], "session stats")
    c = cardContent("genQuality", d)
    assertEqual(t, [c.title, c.hint], ["GENERATION QUALITY", "DISABLED"], "generation quality")
    assertEqual(t, c.stats[0], stat("BLEU-4", dash), "BLEU-4")
    c = cardContent("sampleQuality", d)
    assertEqual(t, [c.title, c.hint], ["SAMPLE QUALITY", "OK " + Chr(9656) + " Lowest pairs"], "sample quality")
end sub

sub testLejepaContent(t as object)
    d = cardsDisplay(fixtureResponse("lejepa-later/metrics_current"), fixtureResponse("lejepa-later/metrics_lejepa"), true, "lejepa-fixture-b")
    c = cardContent("loss", d)
    assertEqual(t, [c.title, c.value.text, c.value.level], ["PREDICTOR LOSS", "0.4500", ""], "predictor loss, uncoloured")
    c = cardContent("sigreg", d)
    assertEqual(t, [c.title, c.value.text], ["SIGREG LOSS", "0.0132"], "SIGReg loss")
    assertEqual(t, c.stats, [stat("PRED/TARGET COS", "0.8730"), stat("MASKING RATIO", "60.0%")], "SIGReg stats")
    c = cardContent("variance", d)
    assertEqual(t, [c.title, c.value.text], ["SIGREG PROJECTION VARIANCE", "0.9800"], "variance")
    assertEqual(t, c.stats, [stat("STDDEV ACROSS DIRECTIONS", "0.0440")], "stddev")
end sub

sub testFocusMap(t as object)
    f = focusMap(cardLayout(false))
    assertEqual(t, f.epoch, { up: invalid, down: "sample", left: invalid, right: "loss" }, "top left")
    assertEqual(t, f.sample.up, "epoch", "up")
    assertEqual(t, f.loss.left, "epoch", "back across to the nearest")
    assertEqual(t, f.loss.down, "validation", "down the middle")
    assertEqual(t, f.chart.right <> invalid, true, "the chart reaches the right column")
    assertEqual(t, f.sampleQuality.down, invalid, "bottom of the right column")
    assertEqual(t, f.lr.right, invalid, "right edge")
    for each id in f
        for each dir in ["up", "down", "left", "right"]
            target = f[id][dir]
            if target <> invalid then assertTrue(t, cardLayout(false)[target].visible, id + " " + dir + " goes to a visible card")
        end for
    end for
end sub

sub testFocusMapLejepa(t as object)
    f = focusMap(cardLayout(true))
    assertEqual(t, f.validation, invalid, "a hidden card has no entry")
    assertEqual(t, f.loss.down, "sigreg", "down to the SIGReg card")
    assertEqual(t, f.lr.down, "variance", "down to the variance card")
    assertEqual(t, f.session.down, invalid, "generation and sample quality are gone")
end sub

sub testKeepFocus(t as object)
    lj = cardLayout(true)
    assertEqual(t, keepFocus("loss", lj), "loss", "a visible card keeps focus")
    assertEqual(t, keepFocus("validation", lj), "sigreg", "the card taking its place")
    assertEqual(t, keepFocus("perplexity", lj), "variance", "likewise")
    assertEqual(t, keepFocus("sampleQuality", lj), "session", "the nearest visible card in its column")
    assertEqual(t, keepFocus("", lj), "epoch", "nothing focused yet: the first card")
    assertEqual(t, keepFocus("sigreg", cardLayout(false)), "validation", "and back")
end sub

sub testDashboardKeys(t as object)
    expect = { options: "openSettings", play: "refresh", rewind: "openPicker", fastforward: "toggleChart", OK: "activate", back: "exit", up: "move", down: "move", left: "move", right: "move", replay: "none", info: "none" }
    for each key in expect
        assertEqual(t, keyAction(key, "", true), expect[key], "dashboard: " + key)
    end for
end sub

sub testOverlayKeys(t as object)
    assertEqual(t, keyAction("back", "picker", true), "close", "picker with a session: Back closes it")
    assertEqual(t, keyAction("back", "picker", false), "none", "picker with no session: Back stays")
    assertEqual(t, keyAction("options", "picker", false), "openSettings", "Settings from the picker, to fix a wrong address")
    assertEqual(t, keyAction("play", "picker", false), "refresh", "refresh the list")
    assertEqual(t, keyAction("OK", "picker", true), "none", "the list handles OK")
    assertEqual(t, keyAction("up", "picker", true), "none", "and the arrows")
    assertEqual(t, keyAction("back", "settings", true), "close", "Settings: Back closes it")
    assertEqual(t, keyAction("back", "settings", false), "close", "even with no session (it returns to the picker)")
    assertEqual(t, keyAction("options", "settings", true), "none", "Settings is already open")
    assertEqual(t, keyAction("back", "pairs", true), "close", "pairs panel: Back closes it")
    assertEqual(t, keyAction("options", "pairs", true), "openSettings", "Options closes the panel and opens Settings")
    assertEqual(t, keyAction("rewind", "pairs", true), "openPicker", "Rewind closes the panel and opens the picker")
end sub

sub testActivate(t as object)
    assertEqual(t, activateAction("session"), "openPicker", "Session Totals opens the picker")
    assertEqual(t, activateAction("sampleQuality"), "openPairs", "Sample Quality opens the lowest pairs")
    assertEqual(t, activateAction("loss"), "none", "other cards do nothing")
end sub

' TD-615: in the simulator the OK that chose a session (or saved Settings) went on to the dashboard, which pressed
' the focused card: Session Totals reopened the picker. An OK within okEchoMs() of the overlay closing is that echo.
sub testOkEcho(t as object)
    assertTrue(t, okEchoMs() > 0 and okEchoMs() <= 1000, "a short window, well under a deliberate second press")
    assertTrue(t, okEchoed("OK", 1000100#, 1000000#), "OK 100 ms after the overlay closed is the echo")
    assertTrue(t, okEchoed("ok", 1000000#, 1000000#), "the same instant, any case")
    assertTrue(t, not okEchoed("OK", 1000000# + okEchoMs(), 1000000#), "at the window's end it's a new press")
    assertTrue(t, not okEchoed("OK", 1005000#, 1000000#), "OK five seconds later is a new press")
    assertTrue(t, not okEchoed("down", 1000100#, 1000000#), "only OK echoes")
    assertTrue(t, not okEchoed("OK", 1000100#, invalid), "no overlay closed yet")
end sub

sub testGauges(t as object)
    d = cardsDisplay(pinnedCurrent("chatbot/metrics_current"), invalid, false, "chat-fixture")
    assertEqual(t, cardContent("loss", d).gauge, { name: "loss", value: 1.85 }, "loss")
    assertEqual(t, cardContent("perplexity", d).gauge, { name: "perplexity", value: 6.35982 }, "perplexity")
    assertEqual(t, cardContent("gradNorm", d).gauge, { name: "gradNorm", value: 1.2 }, "gradient norm")
    assertEqual(t, cardContent("lr", d).gauge, invalid, "no gauge elsewhere")
    lj = cardsDisplay(fixtureResponse("lejepa-later/metrics_current"), invalid, true, "lejepa-fixture-b")
    assertEqual(t, cardContent("loss", lj).gauge, { name: "loss", value: 0.45 }, "the predictor loss has the loss gauge, as on Tizen")
    empty = cardsDisplay(invalid, invalid, false, "")
    assertEqual(t, cardContent("loss", empty).gauge, { name: "loss", value: invalid }, "no value yet")
end sub

sub testGaugeRoom(t as object)
    layout = cardLayout(false)
    assertTrue(t, layout.perplexity.h >= 156, "perplexity: value, two stats below it, and the gauge")
    assertTrue(t, layout.loss.h >= 200, "loss")
    assertTrue(t, layout.gradNorm.h >= 104, "gradient norm")
end sub

' The recorded response with its timing fields pinned: samples_per_second, the ETA and the elapsed time change with every
' recording (record_responses.sh), so the tests fix them to the values first recorded.
function pinnedCurrent(name as string) as object
    c = fixtureResponse(name)
    c.samples_per_second = 26.548672
    c.estimated_time_remaining_seconds = 0.075333
    c.total_training_time_seconds = 0.226
    return c
end function
