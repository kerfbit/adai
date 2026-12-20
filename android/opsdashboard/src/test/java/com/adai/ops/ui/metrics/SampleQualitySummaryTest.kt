package com.adai.ops.ui.metrics

import com.adai.ops.network.dto.LowQualitySampleDto
import com.adai.ops.network.dto.SampleQualityReportDto
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

// TD-558: what the session detail screen's Sample Quality section shows, from the reports
// GET …/metrics/sample-quality returns oldest first.
class SampleQualitySummaryTest {

    private fun report(
        epoch: Int,
        split: String,
        mean: Double?,
        source: String = "loss",
        p10: Double? = mean?.let { it / 2 },
        lowest: List<LowQualitySampleDto> = emptyList(),
    ) = SampleQualityReportDto(
        epoch = epoch, source = source, split = split, count = 10,
        mean = mean, min = 0.0, p10 = p10, median = mean, p90 = mean, max = 1.0, lowest = lowest,
    )

    private val pair = LowQualitySampleDto(quality = 0.01, input_text = "in", target_text = "out")

    @Test
    fun `no reports is no summary`() {
        assertNull(summarizeSampleQuality(emptyList()))
    }

    @Test
    fun `the latest epoch gets a row per split, train first, and a per-epoch history`() {
        val s = summarizeSampleQuality(
            listOf(
                report(1, "train", 0.1), report(1, "validation", 0.08),
                report(2, "validation", 0.12, lowest = listOf(pair)), report(2, "train", 0.2),
            ),
        )!!
        assertEquals(2, s.epoch)
        assertEquals(listOf("train", "validation"), s.rows.map { it.split })
        assertEquals(listOf("loss", "loss"), s.rows.map { it.source })
        assertEquals("0.2000", s.rows[0].mean)
        assertEquals("0.1000", s.rows[0].p10)
        assertEquals(10, s.rows[0].count)
        assertEquals(listOf(0.05, 0.1), s.trainP10)
        assertEquals(listOf(0.04, 0.06), s.validationP10)
        assertEquals(listOf(0.1, 0.2), s.trainMean)
        assertEquals(listOf(0.08, 0.12), s.validationMean)
        assertEquals("validation", s.lowestSplit)
        assertEquals("loss", s.lowestSource)
        assertEquals(listOf(pair), s.lowest)
    }

    @Test
    fun `with only a train split the validation history is gaps and the lowest pairs come from train`() {
        val s = summarizeSampleQuality(
            listOf(report(1, "train", 0.1), report(2, "train", 0.3, lowest = listOf(pair))),
        )!!
        assertEquals(listOf("train"), s.rows.map { it.split })
        assertEquals(2, s.validationP10.size)
        assertTrue(s.validationP10.all { it.isNaN() })
        assertEquals("train", s.lowestSplit)
        assertEquals(listOf(pair), s.lowest)
    }

    @Test
    fun `a generation report after training joins the latest epoch's rows and supplies the lowest pairs`() {
        val genPair = pair.copy(quality = 0.002)
        val s = summarizeSampleQuality(
            listOf(
                report(3, "train", 0.2), report(3, "validation", 0.1),
                report(3, "train", 0.25, source = "generation"),
                report(3, "validation", 0.15, source = "generation", lowest = listOf(genPair)),
            ),
        )!!
        assertEquals(
            listOf("loss/train", "loss/validation", "generation/train", "generation/validation"),
            s.rows.map { it.source + "/" + it.split },
        )
        assertEquals("generation", s.lowestSource)
        assertEquals(listOf(genPair), s.lowest)
        assertEquals("the history follows the per-epoch loss score only", listOf(0.1), s.trainP10)
    }

    @Test
    fun `a null statistic shows as a dash and charts as a gap`() {
        val s = summarizeSampleQuality(listOf(report(1, "train", null, p10 = null)))!!
        assertEquals("—", s.rows[0].mean)
        assertEquals("—", s.rows[0].p10)
        assertTrue(s.trainP10.single().isNaN())
    }

    @Test
    fun `a later report for the same epoch and split replaces the earlier one`() {
        val s = summarizeSampleQuality(listOf(report(1, "train", 0.1), report(1, "train", 0.3)))!!
        assertEquals(1, s.rows.size)
        assertEquals("0.3000", s.rows[0].mean)
    }

    @Test
    fun `scores are formatted to four decimals`() {
        assertEquals("0.0123", formatQuality(0.012345))
        assertEquals("—", formatQuality(null))
        assertEquals("—", formatQuality(Double.NaN))
    }

    @Test
    fun `long text is clipped with an ellipsis`() {
        assertEquals("short", clipText("short", 10))
        assertEquals("abcdefghi…", clipText("abcdefghijk", 10))
        assertEquals("abcdefghij", clipText("abcdefghij", 10))
    }
}

