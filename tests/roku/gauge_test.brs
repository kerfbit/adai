' TD-613: roku-metrics-app/source/logic/gauge_math.brs: the dial gauges, as the Tizen app's initGauge() and
' updateGauge() draw them (tizen-metrics-app/js/app.js): a half dial from the minimum on the left to the maximum on the
' right, green, amber and red bands split at the warn and error values, ticks at the given values, and a needle eased to
' its new angle over 300-800 ms (|change| / pi * 900 ms, clamped). SceneGraph has no arcs, so the bands come out as short
' segments for thin Rectangles, each with its colour level.

function testSuite() as object
    return [
        { name: "the three gauges' ranges, bands and ticks", run: testSpecs },
        { name: "the needle's angle: pi at the minimum, 0 at the maximum, clamped", run: testAngle },
        { name: "the needle's animation time", run: testDuration },
        { name: "band segments run from the left end to the right end", run: testArcShape },
        { name: "band colours split at the warn and error values", run: testArcColours },
        { name: "ticks sit on the dial with their labels outside it", run: testTicks },
    ]
end function

sub testSpecs(t as object)
    assertEqual(t, gaugeSpec("loss"), { min: 0, max: 6, warn: 2, err: 4, ticks: [0, 2, 4, 6] }, "loss")
    assertEqual(t, gaugeSpec("perplexity"), { min: 0, max: 750, warn: 50, err: 500, ticks: [0, 50, 500, 750] }, "perplexity")
    assertEqual(t, gaugeSpec("gradNorm"), { min: 0, max: 20, warn: 1, err: 10, ticks: [0, 1, 10, 20] }, "gradient norm")
end sub

sub testAngle(t as object)
    loss = gaugeSpec("loss")
    assertEqual(t, gaugeAngle(0, loss), 3.1415927, "minimum: left")
    assertEqual(t, gaugeAngle(6, loss), 0, "maximum: right")
    assertEqual(t, gaugeAngle(3, loss), 1.5707963, "middle: up")
    assertEqual(t, gaugeAngle(-1, loss), 3.1415927, "below the range")
    assertEqual(t, gaugeAngle(10, loss), 0, "above the range")
    assertEqual(t, gaugeAngle(invalid, loss), 3.1415927, "no value: the minimum, as Tizen")
end sub

sub testDuration(t as object)
    pi = 3.1415927
    assertEqual(t, gaugeDuration(pi, 0), 0.8, "a full sweep: capped at 800 ms")
    assertEqual(t, gaugeDuration(pi, pi * 0.9), 0.3, "a small move: at least 300 ms")
    assertEqual(t, gaugeDuration(pi, pi * 0.5), 0.45, "half a sweep: 450 ms")
    assertEqual(t, gaugeDuration(1, 1.0005), 0, "no move worth animating")
end sub

sub testArcShape(t as object)
    segs = gaugeBands(gaugeSpec("loss"), 60, 36)
    assertEqual(t, segs.count(), 36, "36 segments")
    assertEqual(t, [segs[0].x, segs[0].y], [-60, 0], "starting at the left end")
    last = segs[35]
    endX = last.x + last.length * Cos(last.rotation)
    endY = last.y - last.length * Sin(last.rotation)
    assertTrue(t, Abs(endX - 60) < 0.01 and Abs(endY) < 0.01, "ending at the right end (to a hundredth of a pixel)")
    assertEqual(t, segs[0].length, 5.2343265, "each a chord of the half circle")
    assertTrue(t, segs[0].rotation > 0, "the first rises (counter-clockwise)")
    assertTrue(t, segs[35].rotation < 0, "the last falls")
end sub

function levelCounts(segs as object) as object
    n = { good: 0, warn: 0, error: 0 }
    for each s in segs
        n[s.level] = n[s.level] + 1
    end for
    return n
end function

sub testArcColours(t as object)
    assertEqual(t, levelCounts(gaugeBands(gaugeSpec("loss"), 60, 36)), { good: 12, warn: 12, error: 12 }, "loss: thirds")
    assertEqual(t, levelCounts(gaugeBands(gaugeSpec("perplexity"), 60, 36)), { good: 2, warn: 22, error: 12 }, "perplexity")
    segs = gaugeBands(gaugeSpec("loss"), 60, 36)
    assertEqual(t, [segs[11].level, segs[12].level, segs[23].level, segs[24].level], ["good", "warn", "warn", "error"], "in order, left to right")
end sub

sub testTicks(t as object)
    ticks = gaugeTicks(gaugeSpec("loss"), 60)
    labels = []
    for each k in ticks
        labels.push(k.label)
    end for
    assertEqual(t, labels, ["0", "2", "4", "6"], "labels")
    assertEqual(t, [ticks[0].x, ticks[0].y], [-80, 0], "0: left, outside the dial")
    assertEqual(t, [ticks[3].x, ticks[3].y], [80, 0], "6: right")
    assertEqual(t, ticks[1].rotation, 2.0943951, "2: a third of the way round")
    labelsOf = function(ticks as object) as object
        out = []
        for each k in ticks
            out.push(k.label)
        end for
        return out
    end function
    assertEqual(t, labelsOf(gaugeTicks(gaugeSpec("perplexity"), 50)), ["", "50", "500", "750"], "perplexity: 0 is too close to 50 to label (the Tizen labels overlap)")
    assertEqual(t, labelsOf(gaugeTicks(gaugeSpec("gradNorm"), 44)), ["", "1", "10", "20"], "gradient norm: likewise 0 and 1")
end sub
