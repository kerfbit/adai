' TD-610: roku-metrics-app/source/logic/display.brs beyond the shared fixtures: the colour bands and every card's
' text for a recorded chatbot session and a recorded LeJEPA session. The rules are the Tizen dashboard's
' (applyMetrics() in tizen-metrics-app/js/app.js, traced in TizenMetricsApp.md §4); one difference is deliberate:
' a dash is never coloured.

function testSuite() as object
    return [
        { name: "range bands: green below warn, amber below error, red above", run: testRangeLevel },
        { name: "generation quality, learning rate and the fixed bands", run: testOtherLevels },
        { name: "level colours are the Tizen palette", run: testLevelColor },
        { name: "chatbot cards from the recorded session", run: testChatbotCards },
        { name: "LeJEPA cards from the recorded session", run: testLejepaCards },
        { name: "an empty response shows dashes, not errors", run: testEmptyCards },
    ]
end function

sub testRangeLevel(t as object)
    assertEqual(t, rangeLevel(1.99, 2, 4), "good", "below warn")
    assertEqual(t, rangeLevel(2, 2, 4), "warn", "at warn")
    assertEqual(t, rangeLevel(4, 2, 4), "error", "at error")
    assertEqual(t, rangeLevel(invalid, 2, 4), "", "no value")
end sub

sub testOtherLevels(t as object)
    assertEqual(t, genQualLevel(30), "good", "BLEU 30")
    assertEqual(t, genQualLevel(10), "warn", "BLEU 10")
    assertEqual(t, genQualLevel(9.99), "error", "BLEU under 10")
    assertEqual(t, genQualLevel(-1), "", "not reported")
    assertEqual(t, genQualLevel(invalid), "", "no value")
    assertEqual(t, lrLevel(0.00001), "good", "lr 1e-5")
    assertEqual(t, lrLevel(0.001), "good", "lr 1e-3")
    assertEqual(t, lrLevel(0.005), "warn", "lr 5e-3")
    assertEqual(t, lrLevel(0.02), "error", "lr 2e-2")
    assertEqual(t, lrLevel(0), "error", "lr 0")
    assertEqual(t, lrLevel(invalid), "", "lr none")
    assertEqual(t, entropyLevel(0.5), "good", "entropy 0.5")
    assertEqual(t, entropyLevel(0.1), "warn", "entropy 0.1")
    assertEqual(t, entropyLevel(0.05), "error", "entropy 0.05")
    assertEqual(t, entropyLevel(-1), "", "entropy not reported")
    assertEqual(t, paddingLevel(0.85), "good", "padding 85%")
    assertEqual(t, paddingLevel(0.6), "warn", "padding 60%")
    assertEqual(t, paddingLevel(0.5), "error", "padding 50%")
    assertEqual(t, paddingLevel(-1), "", "padding not reported")
    assertEqual(t, clipThresholdLevel(0.3), "good", "clip 0.3")
    assertEqual(t, clipThresholdLevel(4), "good", "clip 4")
    assertEqual(t, clipThresholdLevel(4.5), "warn", "clip 4.5")
    assertEqual(t, clipThresholdLevel(8), "warn", "clip 8")
    assertEqual(t, clipThresholdLevel(9), "error", "clip 9")
    assertEqual(t, clipThresholdLevel(0.1), "error", "clip 0.1")
    assertEqual(t, clipThresholdLevel(-1), "", "clip off")
    assertEqual(t, clipSpikesLevel(0), "good", "no spikes")
    assertEqual(t, clipSpikesLevel(5), "warn", "5 spikes")
    assertEqual(t, clipSpikesLevel(6), "error", "6 spikes")
    assertEqual(t, clipSpikesLevel(invalid), "", "spikes none")
end sub

sub testLevelColor(t as object)
    assertEqual(t, levelColor("good"), "0x3FB950FF", "green")
    assertEqual(t, levelColor("warn"), "0xD29922FF", "amber")
    assertEqual(t, levelColor("error"), "0xF85149FF", "red")
    assertEqual(t, levelColor(""), "0xE6EDF3FF", "no level: primary text")
end sub

function card(text as string, level = "" as string) as object
    return { text: text, level: level }
end function

sub testChatbotCards(t as object)
    d = cardsDisplay(pinnedCurrent("chatbot/metrics_current"), invalid, false, "chat-fixture")
    dash = Chr(8212)
    assertEqual(t, d.lossLabel, card("TRAINING LOSS"), "loss label")
    assertEqual(t, d.sample, card("2 / 2"), "sample")
    assertEqual(t, d.sampleSub, card("100% " + dash + " total: 6"), "sample sub")
    assertEqual(t, d.samplePct, 1, "sample bar")
    assertEqual(t, d.epoch, card("3 / 4"), "epoch")
    assertEqual(t, d.epochSub, card("75%  complete"), "epoch sub")
    assertEqual(t, d.epochPct, 75, "epoch bar")
    assertEqual(t, d.eta, card("0s"), "eta")
    assertEqual(t, d.etaSub, card("Elapsed: 0s"), "elapsed")
    assertEqual(t, d.throughput, card("26.549"), "throughput")
    assertEqual(t, d.loss, card("1.8500", "good"), "loss")
    assertEqual(t, d.runningLoss, card("1.8500"), "running loss")
    assertEqual(t, d.bestEpoch, card("0"), "best epoch")
    assertEqual(t, d.valLoss, card("2.2000", "good"), "validation loss")
    assertEqual(t, d.bestValLoss, card(dash), "the server's 3.4e38 for no best validation loss yet is a dash")
    assertEqual(t, d.lr, card("0.0001", "good"), "learning rate")
    assertEqual(t, d.perplexity, card("6.36", "good"), "perplexity")
    assertEqual(t, d.gradNorm, card("1.2000", "warn"), "gradient norm")
    assertEqual(t, d.valPerplexity, card("9.03"), "validation perplexity")
    assertEqual(t, d.valAccuracy, card("43.0%"), "validation accuracy")
    assertEqual(t, d.gradVariance, card("0.001230"), "gradient variance")
    assertEqual(t, d.weightUpdate, card("4.560e-5"), "weight update ratio")
    assertEqual(t, d.computeRatio, card("80.0%"), "compute ratio")
    assertEqual(t, d.saturation, card(dash), "saturation not reported: a dash, uncoloured")
    assertEqual(t, d.attnEntropy, card(dash), "entropy not reported")
    assertEqual(t, d.gates, card("L0 0.25/" + dash + " L2 0.03/-0.50"), "gates")
    assertEqual(t, d.paddingEff, card(dash), "padding not reported")
    assertEqual(t, d.adaptiveClip, card(dash), "clip off")
    assertEqual(t, d.clipSpikes, card("0", "good"), "no clip spikes")
    assertEqual(t, d.genQuality, card("DISABLED"), "generation quality off")
    assertEqual(t, d.bleu4, card(dash), "BLEU-4")
    assertEqual(t, d.rougeL, card(dash), "ROUGE-L")
    assertEqual(t, d.totalSamples, card("6"), "total samples")
    assertEqual(t, d.sessionId, card("1"), "session id")
    assertEqual(t, d.totalTime, card("0s"), "total time")
    assertEqual(t, d.badge, { text: "chat-fixture  ACTIVE", active: true }, "badge")
end sub

sub testLejepaCards(t as object)
    d = cardsDisplay(fixtureResponse("lejepa-later/metrics_current"), fixtureResponse("lejepa-later/metrics_lejepa"), true, "lejepa-fixture-b")
    dash = Chr(8212)
    assertEqual(t, d.lossLabel, card("PREDICTOR LOSS"), "loss label")
    assertEqual(t, d.loss, card("0.4500"), "the predictor loss isn't coloured")
    assertEqual(t, d.sample, card("1 / 2"), "sample")
    assertEqual(t, d.sampleSub, card("50% " + dash + " total: 2"), "sample sub")
    assertEqual(t, d.epoch, card("2 / 5"), "epoch")
    assertEqual(t, d.epochSub, card("30%  complete"), "epoch sub")
    assertEqual(t, d.sigregLoss, card("0.0132"), "SIGReg loss")
    assertEqual(t, d.maskingRatio, card("60.0%"), "masking ratio")
    assertEqual(t, d.cosineSim, card("0.8730"), "cosine similarity")
    assertEqual(t, d.varianceMean, card("0.9800"), "variance mean")
    assertEqual(t, d.varianceStddev, card("0.0440"), "variance stddev")
    assertEqual(t, d.gradVariance, card(dash), "placeholder gradient variance")
    assertEqual(t, d.weightUpdate, card(dash), "placeholder weight update ratio")
    assertEqual(t, d.computeRatio, card("0.0%"), "compute ratio")
    assertEqual(t, d.valAccuracy, card(dash), "no validation accuracy")
    assertEqual(t, d.valPerplexity, card(dash), "no validation perplexity")
    assertEqual(t, d.gates, card(dash), "no gates")
    assertEqual(t, d.badge, { text: "lejepa-fixture-b  ACTIVE", active: true }, "badge")
end sub

sub testEmptyCards(t as object)
    d = cardsDisplay({}, invalid, false, "")
    dash = Chr(8212)
    assertEqual(t, d.sample, card("0"), "no sample count")
    assertEqual(t, d.epoch, card("0"), "no epoch")
    assertEqual(t, d.loss, card(dash), "no loss, uncoloured")
    assertEqual(t, d.lr, card(dash), "no learning rate")
    assertEqual(t, d.throughput, card(dash), "no throughput")
    assertEqual(t, d.clipSpikes, card(dash), "no clip spikes")
    assertEqual(t, d.badge, { text: "SESSION " + dash + "  IDLE", active: false }, "badge with no key or session id")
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
