package com.adai.ops.ui.metrics

// @adai-status: experimental
// @adai-version: 0.1.0
// @adai-reviewed: 2026-12-20

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.adai.ops.network.dto.LowQualitySampleDto
import com.adai.ops.network.dto.SampleQualityReportDto
import com.adai.ops.network.dto.SampleQualityResponseDto
import com.adai.ops.ui.common.MetricHistoryChart
import java.util.Locale

/*
 * TD-558: the session detail screen's Sample Quality section, from GET …/metrics/sample-quality
 * (TD-273). The trainer scores every pair after each epoch (source "loss": exp(-loss)) and, opt-in,
 * once after training (source "generation": a generated reply's BLEU-4 / 100), per split, and sends
 * the distribution and the lowest-scoring pairs. Scores are in [0, 1], higher is better.
 */

internal data class SampleQualityRow(
    val source: String,
    val split: String,
    val count: Int,
    val mean: String,
    val p10: String,
    val median: String,
)

internal data class SampleQualitySummary(
    /** The newest report's epoch: the rows are that epoch's reports. */
    val epoch: Int,
    /** One per source and split of [epoch], loss before generation, train before validation. */
    val rows: List<SampleQualityRow>,
    /** Per epoch of the loss score, in report order; NaN where a split or statistic is missing. */
    val trainP10: List<Double>,
    val validationP10: List<Double>,
    val trainMean: List<Double>,
    val validationMean: List<Double>,
    /** The lowest pairs: the newest report's source, its validation report when there is one. */
    val lowestSource: String,
    val lowestSplit: String,
    val lowest: List<LowQualitySampleDto>,
)

private val SOURCE_ORDER = listOf("loss", "generation")
private val SPLIT_ORDER = listOf("train", "validation")

private fun orderOf(list: List<String>, value: String): Int = list.indexOf(value).let { if (it < 0) list.size else it }

/** What the section shows, or null with no reports. A later report for the same epoch, source and split replaces an earlier one. */
internal fun summarizeSampleQuality(reports: List<SampleQualityReportDto>): SampleQualitySummary? {
    if (reports.isEmpty()) return null
    val newest = reports.last()
    val latest = LinkedHashMap<Pair<String, String>, SampleQualityReportDto>()
    reports.filter { it.epoch == newest.epoch }.forEach { latest[it.source to it.split] = it }
    val rows = latest.values
        .sortedWith(compareBy({ orderOf(SOURCE_ORDER, it.source) }, { orderOf(SPLIT_ORDER, it.split) }))
        .map { SampleQualityRow(it.source, it.split, it.count, formatQuality(it.mean), formatQuality(it.p10), formatQuality(it.median)) }

    // Per-epoch history of the loss score (generation comes once, after training).
    val byEpoch = LinkedHashMap<Int, MutableMap<String, SampleQualityReportDto>>()
    reports.filter { it.source == "loss" }.forEach { byEpoch.getOrPut(it.epoch) { mutableMapOf() }[it.split] = it }
    fun series(split: String, stat: (SampleQualityReportDto) -> Double?) =
        byEpoch.values.map { stat(it[split] ?: return@map Double.NaN) ?: Double.NaN }

    val lowestFrom = latest[newest.source to "validation"] ?: latest[newest.source to "train"] ?: newest
    return SampleQualitySummary(
        epoch = newest.epoch,
        rows = rows,
        trainP10 = series("train") { it.p10 },
        validationP10 = series("validation") { it.p10 },
        trainMean = series("train") { it.mean },
        validationMean = series("validation") { it.mean },
        lowestSource = lowestFrom.source,
        lowestSplit = lowestFrom.split,
        lowest = lowestFrom.lowest,
    )
}

/** A score to four decimals; a missing or non-finite one as "—". */
internal fun formatQuality(value: Double?): String =
    if (value == null || !value.isFinite()) "—" else String.format(Locale.US, "%.4f", value)

/** [text] cut to at most [max] characters, the last an ellipsis. */
internal fun clipText(text: String, max: Int): String =
    if (text.length <= max) text else text.take(max - 1) + "…"

private fun splitLabel(split: String) = split.replaceFirstChar { it.uppercase() }

private const val CLIPPED_CHARS = 120

/**
 * The section's items, added to the screen's LazyColumn (chatbot sessions only: a LeJEPA pass sends
 * no reports). [response] null = not read yet (nothing shown); empty = none, or a server without the route.
 */
internal fun LazyListScope.sampleQualityItems(response: SampleQualityResponseDto?) {
    if (response == null) return
    item { Text("Sample Quality", style = MaterialTheme.typography.titleLarge) }
    val summary = summarizeSampleQuality(response.reports)
    if (summary == null) {
        item {
            Column {
                Text("No sample-quality reports", style = MaterialTheme.typography.bodyLarge)
                Text(
                    "An older trainer or metrics_api_server, or LOSS_QUALITY_BACKFILL=false.",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
        return
    }
    item {
        Text(
            "Epoch ${summary.epoch} · per-pair scores in [0, 1], higher is better",
            style = MaterialTheme.typography.bodyMedium,
        )
    }
    summary.rows.forEach { row ->
        item {
            Column(Modifier.fillMaxWidth()) {
                Text("${splitLabel(row.split)} · ${row.source} score", style = MaterialTheme.typography.bodyLarge)
                Text(
                    "${row.count} pairs · mean ${row.mean} · p10 ${row.p10} · median ${row.median}",
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
        }
    }
    val sources = summary.rows.map { it.source }.distinct()
    item {
        Column {
            if ("loss" in sources) Text("Loss score: exp(−loss) of each pair", style = MaterialTheme.typography.bodySmall)
            if ("generation" in sources) {
                Text("Generation score: BLEU-4 / 100 of a generated reply", style = MaterialTheme.typography.bodySmall)
            }
        }
    }
    if (summary.trainP10.size >= 2) {
        item {
            MetricHistoryChart(
                title = "Sample Quality p10 (per epoch)",
                trainValues = summary.trainP10,
                validationValues = summary.validationP10,
            )
        }
        item {
            MetricHistoryChart(
                title = "Sample Quality mean (per epoch)",
                trainValues = summary.trainMean,
                validationValues = summary.validationMean,
            )
        }
    }
    if (summary.lowest.isNotEmpty()) {
        item {
            Text(
                "Lowest-scoring pairs (${summary.lowestSplit}, ${summary.lowestSource} score)",
                style = MaterialTheme.typography.titleMedium,
            )
        }
        itemsIndexed(summary.lowest) { i, pair -> LowestPairCard(i, pair) }
    }
}

/** One pair: the score, input and target clipped; a tap shows the full texts (the server caps them at 4 KiB). */
@Composable
private fun LowestPairCard(index: Int, pair: LowQualitySampleDto) {
    var expanded by rememberSaveable { mutableStateOf(false) }
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("lowest-pair-$index")
            .clickable { expanded = !expanded },
    ) {
        Row(Modifier.padding(12.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Text(formatQuality(pair.quality), style = MaterialTheme.typography.titleMedium)
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                val input = if (expanded) pair.input_text else clipText(pair.input_text, CLIPPED_CHARS)
                val target = if (expanded) pair.target_text else clipText(pair.target_text, CLIPPED_CHARS)
                Text("In: $input", style = MaterialTheme.typography.bodyMedium)
                Text("Out: $target", style = MaterialTheme.typography.bodyMedium)
            }
        }
    }
}
