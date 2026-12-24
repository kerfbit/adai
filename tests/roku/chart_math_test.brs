' TD-613: roku-metrics-app/source/logic/chart_math.brs: the loss chart's geometry, as tizen-metrics-app/js/chart.js
' draws it (TizenMetricsApp.md §6): padding 20/30/48/64, the y range over both series' finite values plus 12%,
' six grid lines labelled to three decimals, at most ten x labels, a point per finite value at its own x, and the line
' joining the finite points (a gap is skipped, not broken). SceneGraph has no lines, so each segment comes out as a
' start, a length and a rotation (radians, counter-clockwise) for a thin Rectangle. chartSeries() itself is held to
' Tizen's by the shared chart_series.json fixture.

function testSuite() as object
    return [
        { name: "atan2 in all four quadrants", run: testAtan2 },
        { name: "a three-point series: points, grid, y labels and segments", run: testThreePoints },
        { name: "x labels: the chart's own E1, E2, ... or the series' labels, at most ten", run: testXLabels },
        { name: "a gap keeps its x position and the line joins across it", run: testGap },
        { name: "negative values stay in range", run: testNegative },
        { name: "a lone point gets its marker and no line", run: testLonePoint },
        { name: "nothing finite: the empty state with the series' text", run: testEmpty },
        { name: "the signature changes only when what is drawn changes", run: testSignature },
        { name: "round4 keeps four decimals at any size (TD-619)", run: testRound4 },
        { name: "x labels too long for their spacing slant at 45 degrees, with room below", run: testSlantedLabels },
    ]
end function

sub testAtan2(t as object)
    assertEqual(t, atan2(0, 1), 0, "east")
    assertEqual(t, atan2(1, 0), 1.5707963, "north")
    assertEqual(t, atan2(0, -1), 3.1415927, "west")
    assertEqual(t, atan2(-1, 0), -1.5707963, "south")
    assertEqual(t, atan2(1, 1), 0.78539816, "north-east")
    assertEqual(t, atan2(-1, -1), -2.3561945, "south-west")
end sub

sub testThreePoints(t as object)
    g = chartGeometry([3, 2, 1], [], invalid, "", 600, 300)
    assertEqual(t, g.empty, false, "not empty")
    assertEqual(t, g.plot, { left: 64, top: 20, width: 506, height: 232 }, "the plot area")
    assertEqual(t, g.series[0].points, [{ x: 64, y: 42.4516129 }, { x: 317, y: 136 }, { x: 570, y: 229.5483871 }], "train points")
    assertEqual(t, g.series[1].points, [], "no validation points")
    labels = []
    ys = []
    for each line in g.grid
        labels.push(line.text)
        ys.push(line.y)
    end for
    assertEqual(t, labels, ["3.240", "2.744", "2.248", "1.752", "1.256", "0.760"], "y labels to three decimals")
    assertEqual(t, ys, [20, 66.4, 112.8, 159.2, 205.6, 252], "grid lines")
    assertEqual(t, g.series[0].segments.count(), 2, "two segments")
    s = g.series[0].segments[0]
    assertEqual(t, [s.x, s.y, s.length, s.rotation], [64, 42.4516129, 269.7411736, -0.3541657], "first segment: start, length, rotation")
end sub

function xLabelTexts(g as object) as object
    out = []
    for each l in g.xLabels
        out.push(l.text)
    end for
    return out
end function

sub testXLabels(t as object)
    g = chartGeometry([3, 2, 1], [], invalid, "", 600, 300)
    assertEqual(t, xLabelTexts(g), ["E1", "E2", "E3"], "E1 to E3")
    assertEqual(t, [g.xLabels[0].x, g.xLabels[2].x], [64, 570], "under their points")
    many = []
    for i = 1 to 25
        many.push(i)
    end for
    g = chartGeometry(many, [], invalid, "", 600, 300)
    assertEqual(t, xLabelTexts(g), ["E1", "E4", "E7", "E10", "E13", "E16", "E19", "E22", "E25"], "every third of 25")
    g = chartGeometry([3, 2], [3.5, invalid], ["E1:2", "E2:2"], "", 600, 300)
    assertEqual(t, xLabelTexts(g), ["E1:2", "E2:2"], "the series' own labels")
end sub

sub testGap(t as object)
    g = chartGeometry([3, invalid, 1], [], invalid, "", 600, 300)
    assertEqual(t, g.series[0].points, [{ x: 64, y: 42.4516129 }, { x: 570, y: 229.5483871 }], "the gap's x is kept")
    assertEqual(t, g.series[0].segments.count(), 1, "one segment across it")
    assertEqual(t, g.series[0].segments[0].length, 539.4823472, "spanning the gap")
end sub

sub testNegative(t as object)
    g = chartGeometry([-0.5, 0.5], [], invalid, "", 600, 300)
    assertEqual(t, [g.series[0].points[0].y, g.series[0].points[1].y], [229.5483871, 42.4516129], "both inside the plot")
    assertEqual(t, [g.grid[0].text, g.grid[5].text], ["0.620", "-0.620"], "the range runs negative")
end sub

sub testLonePoint(t as object)
    g = chartGeometry([2], [], invalid, "", 600, 300)
    assertEqual(t, g.series[0].points, [{ x: 64, y: 136 }], "one marker")
    assertEqual(t, g.series[0].segments, [], "no line")
end sub

sub testEmpty(t as object)
    g = chartGeometry([], [invalid], invalid, "No sample data yet", 600, 300)
    assertEqual(t, g.empty, true, "empty")
    assertEqual(t, g.emptyText, "No sample data yet", "the series' text")
    assertEqual(t, chartGeometry([], [], invalid, "", 600, 300).emptyText, "No epoch data yet", "the default")
end sub

sub testSignature(t as object)
    a = chartSignature({ train: [3, 2], val: [3.5], labels: invalid, emptyText: "No epoch data yet" })
    b = chartSignature({ train: [3, 2], val: [3.5], labels: invalid, emptyText: "No epoch data yet" })
    c = chartSignature({ train: [3, 2.1], val: [3.5], labels: invalid, emptyText: "No epoch data yet" })
    d = chartSignature({ train: [3, 2], val: [3.5], labels: ["E1:2", "E2:2"], emptyText: "No epoch data yet" })
    assertEqual(t, a, b, "the same series")
    assertTrue(t, a <> c, "a changed value")
    assertTrue(t, a <> d, "changed labels")
    assertEqual(t, chartSignature(invalid), "", "no series")
end sub

' TD-619: round4() rounded through Int(), which stops at 2^31 - 1 and, on a Roku, takes a Float (the owner's TV).
' The harness compares numbers to about seven significant digits, so compare the text.
sub testRound4(t as object)
    assertEqual(t, toFixed(round4(0.123456#), 4), "0.1235", "a small value")
    assertEqual(t, toFixed(round4(1677.7217#), 4), "1677.7217", "past 2^24 when scaled")
    assertEqual(t, toFixed(round4(250000.12345#), 4), "250000.1235", "past 2^31 when scaled")
    assertEqual(t, toFixed(round4(-250000.12345#), 4), "-250000.1235", "a negative past 2^31")
end sub

' The samples view's x labels ("E5:2711840" once a run passes a million samples) overlapped when drawn flat. A label
' is taken as 10 px a character (MediumSystemFont at 18) plus 10; when the longest won't fit between two neighbouring
' labels (with 6 px to spare), every label slants 45 degrees, and the plot gives up the height they need below the axis:
' 8 + (width + 22) * sin 45 + 4, at most 40% of the chart.
sub testSlantedLabels(t as object)
    flat = chartGeometry([3, 2, 1], [], invalid, "", 600, 300)
    assertEqual(t, flat.xLabelSlant, false, "E1, E2, E3 fit flat")
    assertEqual(t, flat.plot.height, 232, "the usual 48 px below")

    labels = []
    vals = []
    for i = 1 to 10
        labels.push("E5:27118" + (10 + i).toStr())
        vals.push(1 + i / 10#)
    end for
    g = chartGeometry(vals, [], labels, "", 600, 300)
    assertEqual(t, g.xLabelSlant, true, "ten millions-sized labels 56 px apart")
    assertEqual(t, g.xLabelWidth, 110, "ten characters")
    assertEqual(t, g.plot.height, 175, "105 px below for the slanted labels")
    assertEqual(t, g.grid[5].y, 195, "the bottom grid line moves up with the plot")
    assertEqual(t, g.series[0].points[0].y, 178.0645161, "so do the points: 195 - (0.108 / 1.116) * 175")
    assertEqual(t, [g.xLabels[0].x, g.xLabels[9].x], [64, 570], "under their points as before")

    few = chartGeometry([3, 2, 1], [], ["E1:2711840", "E2:2711840", "E3:2711840"], "", 600, 300)
    assertEqual(t, few.xLabelSlant, false, "three long labels 253 px apart fit flat")

    tall = chartGeometry(vals, [], labels, "", 600, 200)
    assertEqual(t, tall.plot.height, 100, "never more than 40% of the chart below")
end sub
