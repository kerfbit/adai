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
