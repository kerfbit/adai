' TD-614: the Sample Quality card and the lowest-scoring pairs panel, as the Tizen app's applySampleQuality() and
' openLowestPairs() show them (TizenMetricsApp.md §5). latestSampleQuality(), sampleQualityDisplay() and clipText()
' themselves are held to Tizen's by the shared fixtures; this suite covers what the Roku card and panel make of them.

function testSuite() as object
    return [
        { name: "the card: the report's label, then mean, p10 and median for train and validation, coloured", run: testCard },
        { name: "the card with no report", run: testCardEmpty },
        { name: "the pairs panel: subtitle and rows, lowest first, input and target clipped", run: testPairs },
        { name: "the pairs panel with no report, or a report with no pairs", run: testPairsEmpty },
    ]
end function

function cell(text as string, level = "" as string) as object
    return { text: text, level: level }
end function

sub testCard(t as object)
    d = cardsDisplay(fixtureResponse("chatbot/metrics_current"), invalid, false, "chat-fixture")
    d.sampleQuality = sampleQualityDisplay(latestSampleQuality(fixtureResponse("chatbot/metrics_sample-quality")))
    c = cardContent("sampleQuality", d)
    dash = Chr(8212)
    assertEqual(t, [c.title, c.sub], ["SAMPLE QUALITY", "GENERATION " + Chr(183) + " EPOCH 3"], "title and the report's label")
    assertEqual(t, c.table.head, ["MEAN", "P10", "MEDIAN"], "columns")
    assertEqual(t, c.table.rows[0], { label: "Train", cells: [cell("12.0", "warn"), cell("0.0", "error"), cell("10.0", "warn")] }, "train, coloured like generation quality")
    assertEqual(t, c.table.rows[1], { label: "Val", cells: [cell(dash), cell(dash), cell(dash)] }, "no validation report: dashes, uncoloured")
    d.sampleQuality = sampleQualityDisplay(latestSampleQuality(fixtureResponse("handmade/sample_quality_loss_only")))
    c = cardContent("sampleQuality", d)
    assertEqual(t, c.sub, "LOSS " + Chr(183) + " EPOCH 3", "a loss report")
    assertEqual(t, c.table.rows[1].cells[0], cell("55.0", "good"), "validation mean")
end sub

sub testCardEmpty(t as object)
    d = cardsDisplay(invalid, invalid, false, "")
    c = cardContent("sampleQuality", d)
    assertEqual(t, c.sub, "NOT REPORTED", "no report yet")
    assertEqual(t, c.table.rows[0].cells[1], cell(Chr(8212)), "dashes")
end sub

sub testPairs(t as object)
    sq = latestSampleQuality(fixtureResponse("handmade/sample_quality_loss_only"))
    v = pairsView(sq)
    assertEqual(t, v.subtitle, "LOSS " + Chr(183) + " epoch 3 " + Chr(183) + " validation split, lowest first", "subtitle")
    assertEqual(t, v.message, "", "no message")
    assertEqual(t, v.rows, [{ score: "20.0", input: "<script>alert(1)</script>", target: "Plain text." }], "the validation pair, as text")
    gen = latestSampleQuality(fixtureResponse("chatbot/metrics_sample-quality"))
    assertEqual(t, pairsView(gen).subtitle, "GENERATION " + Chr(183) + " epoch 3 " + Chr(183) + " train split, lowest first", "no validation report: the train split")
    train = { source: "loss", epoch: 3, lowestSplit: "train", lowest: fixtureResponse("chatbot/metrics_sample-quality").reports[4].lowest }
    rows = pairsView(train).rows
    assertEqual(t, rows.count(), 2, "two pairs, in the report's order")
    assertEqual(t, rows[0].score, "10.0", "the lowest first")
    assertEqual(t, Len(rows[1].input), 160, "a long input is cut to 160 characters")
    assertEqual(t, Right(rows[1].input, 1), Chr(8230), "ending in an ellipsis")
end sub

sub testPairsEmpty(t as object)
    v = pairsView(invalid)
    assertEqual(t, [v.subtitle, v.message, v.rows], ["No report yet", "No pairs reported yet.", []], "no report")
    v = pairsView({ source: "loss", epoch: 1, lowestSplit: "train", lowest: [] })
    assertEqual(t, [v.message, v.rows], ["No pairs reported yet.", []], "a report with no pairs")
end sub
