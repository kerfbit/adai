package com.adai.ops.ui.metrics

// @adai-status: experimental        (capped by TD-048 — see TECHNICAL_DEBT.md)
// @adai-version: 0.1.0
// @adai-reviewed: 2026-09-13


import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.performClick
import com.adai.ops.data.metrics.MetricsRepository
import com.adai.ops.network.dto.CurrentMetricsDto
import com.adai.ops.network.dto.LowQualitySampleDto
import com.adai.ops.network.dto.SampleQualityReportDto
import com.adai.ops.network.dto.SampleQualityResponseDto
import com.adai.ops.network.dto.SessionStatusDto
import com.adai.ops.testutil.FakeApiClientProvider
import com.adai.ops.testutil.FakeMetricsApiService
import com.adai.ops.testutil.FakeSettingsRepository
import com.adai.ops.testutil.httpException
import com.adai.ops.testutil.onNodeWithContentDescriptionScrolled
import com.adai.ops.testutil.onNodeWithTextScrolled
import com.adai.ops.testutil.scrollToNode
import java.io.IOException
import org.junit.Rule
import org.junit.Test

/**
 * TD-048: SessionDetailScreen had zero coverage. Reuses SessionDetailViewModelTest's own
 * real-repository Fixture shape (MetricsRepository backed by the shared src/sharedTest fakes)
 * rather than a real network. AdaptivePoller.run() calls poll() immediately before any delay
 * (confirmed by reading AdaptivePoller.kt directly) -- same "first tick lands synchronously
 * enough for waitUntil() to observe" shape as the FixedIntervalPoller-based list screens, so no
 * virtual time control is needed here either, including for the eviction test below (a 404 on
 * the very first tick makes AdaptivePoller.run() return immediately, with zero delay, since
 * EVICTED short-circuits the loop before ever reaching its delay() call).
 *
 * Deliberately out of scope for this pass: the "End session" admin-action confirm-dialog flow --
 * same ConfirmActionDialog/FragmentActivity/LocalAdminAuthGate infrastructure gap already flagged
 * for ModelDetailScreenTest (see TECHNICAL_DEBT.md and that file's own doc comment for the full
 * explanation) -- only the button's default-enabled rendering is checked here, not the click.
 *
 * Runs on the Medium_Phone_API_35 AVD (`./gradlew :opsdashboard:connectedDebugAndroidTest`); it was
 * only compiled until November 21, 2026, when the APK stopped requiring `wear-sdk`.
 */
class SessionDetailScreenTest {

    @get:Rule
    val composeTestRule = createComposeRule()

    private fun viewModel(service: FakeMetricsApiService) = SessionDetailViewModel(
        sessionKey = "session-1",
        metricsRepository = MetricsRepository(FakeApiClientProvider(service), FakeSettingsRepository()),
        settingsRepository = FakeSettingsRepository(),
    )

    // Scrolls the screen's LazyColumn to the text first: items below the fold aren't composed.
    private fun textIsShowing(text: String): Boolean =
        composeTestRule.scrollToNode(hasText(text, substring = true)) ||
            composeTestRule.onAllNodesWithText(text, substring = true).fetchSemanticsNodes().isNotEmpty()

    private fun status(
        epoch: Int = 3,
        totalEpochs: Int = 10,
        sample: Int = 500,
        totalSamples: Int = 1000,
        effectiveTraining: Boolean = true,
        stale: Boolean = false,
    ) = SessionStatusDto(
        current_epoch = epoch,
        total_epochs = totalEpochs,
        current_sample = sample,
        total_samples = totalSamples,
        progress_percent = 50.0,
        samples_per_second = 0.0, // avoid AdaptivePoller's interval re-tuning entirely
        estimated_time_remaining_seconds = 120.0,
        effective_is_training = effectiveTraining,
        is_stale = stale,
    )

    private fun current(bleu4: Double = -1.0) = CurrentMetricsDto(
        current_loss = 0.1234,
        current_learning_rate = 0.000123,
        current_bleu4 = bleu4,
        current_rouge1 = 0.6,
        current_rouge2 = 0.4,
        current_rougeL = 0.5,
    )

    @Test
    fun liveSession_rendersPollerStatusProgressAndMetrics() {
        val vm = viewModel(
            FakeMetricsApiService(
                sessionStatusResponse = { status() },
                currentMetricsResponse = { current() },
            ),
        )

        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = {}, onEvicted = {})
        }

        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("Live · polling every 2000ms") }
        composeTestRule.onNodeWithTextScrolled("3/10").assertExists()
        composeTestRule.onNodeWithTextScrolled("500/1000").assertExists()
        composeTestRule.onNodeWithTextScrolled("yes").assertExists()
        composeTestRule.onNodeWithTextScrolled("0.1234").assertExists()
    }

    @Test
    fun staleAndNotEffectivelyTraining_showsStaleReason() {
        val vm = viewModel(
            FakeMetricsApiService(
                sessionStatusResponse = { status(effectiveTraining = false, stale = true) },
                currentMetricsResponse = { current() },
            ),
        )

        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = {}, onEvicted = {})
        }

        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("no — stale") }
    }

    @Test
    fun generationQualityDisabled_showsDisabledMessage() {
        val vm = viewModel(
            FakeMetricsApiService(
                sessionStatusResponse = { status() },
                currentMetricsResponse = { current(bleu4 = -1.0) },
            ),
        )

        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = {}, onEvicted = {})
        }

        composeTestRule.waitUntil(timeoutMillis = 5_000) {
            textIsShowing("Disabled (ENABLE_GENERATION_QUALITY_METRICS=false)")
        }
        composeTestRule.onNodeWithTextScrolled("BLEU-4").assertDoesNotExist()
    }

    @Test
    fun generationQualityEnabled_showsBleuAndRougeMetrics() {
        val vm = viewModel(
            FakeMetricsApiService(
                sessionStatusResponse = { status() },
                // TD-380: BLEU is on the 0-100 scale, shown with two decimals.
                currentMetricsResponse = { current(bleu4 = 70.0) },
            ),
        )

        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = {}, onEvicted = {})
        }

        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("BLEU-4") }
        composeTestRule.onNodeWithTextScrolled("70.00").assertExists()
        composeTestRule.onNodeWithTextScrolled("ROUGE-1").assertExists()
    }

    @Test
    fun fetchFailsWithNoPriorStatus_showsFullScreenError() {
        val vm = viewModel(
            FakeMetricsApiService(sessionStatusResponse = { throw IOException("connection refused") }),
        )

        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = {}, onEvicted = {})
        }

        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("Couldn't load data") }
        composeTestRule.onNodeWithTextScrolled("connection refused").assertExists()
    }

    @Test
    fun sessionEvicted_invokesOnEvictedCallback() {
        val vm = viewModel(
            FakeMetricsApiService(sessionStatusResponse = { throw httpException(404) }),
        )
        var evicted = false

        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = {}, onEvicted = { evicted = true })
        }

        composeTestRule.waitUntil(timeoutMillis = 5_000) { evicted }
    }

    @Test
    fun endSessionButton_visibleAndEnabledByDefault() {
        val vm = viewModel(
            FakeMetricsApiService(sessionStatusResponse = { status() }, currentMetricsResponse = { current() }),
        )

        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = {}, onEvicted = {})
        }

        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("End session") }
        composeTestRule.onNodeWithTextScrolled("End session", substring = true).assertIsEnabled()
    }

    @Test
    fun clickingBack_invokesOnBack() {
        val vm = viewModel(
            FakeMetricsApiService(sessionStatusResponse = { status() }, currentMetricsResponse = { current() }),
        )
        var backInvoked = false

        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = { backInvoked = true }, onEvicted = {})
        }

        composeTestRule.onNodeWithContentDescriptionScrolled("Back").performClick()

        assert(backInvoked) { "expected onBack() to have been invoked" }
    }

    // ---- TD-558: the Sample Quality section --------------------------------------------------

    private fun report(
        epoch: Int,
        split: String,
        mean: Double,
        source: String = "loss",
        lowest: List<LowQualitySampleDto> = emptyList(),
    ) = SampleQualityReportDto(
        epoch = epoch, source = source, split = split, count = 10,
        mean = mean, min = 0.0, p10 = mean / 2, median = mean, p90 = mean, max = 1.0, lowest = lowest,
    )

    private fun showWith(reports: List<SampleQualityReportDto>?, current: CurrentMetricsDto = current()) {
        val vm = viewModel(
            FakeMetricsApiService(
                sessionStatusResponse = { status() },
                currentMetricsResponse = { current },
                sampleQualityResponse = {
                    if (reports == null) throw httpException(404) else SampleQualityResponseDto(reports = reports)
                },
            ),
        )
        composeTestRule.setContent {
            SessionDetailScreen(sessionKey = "session-1", viewModel = vm, onBack = {}, onEvicted = {})
        }
    }

    @Test
    fun sampleQuality_noReports_saysSo() {
        showWith(emptyList())
        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("No sample-quality reports") }
        composeTestRule.onNodeWithTextScrolled("Sample Quality").assertExists()
    }

    @Test
    fun sampleQuality_olderServerWithoutTheRoute_saysNoReports() {
        showWith(null)
        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("No sample-quality reports") }
    }

    @Test
    fun sampleQuality_oneSplit_showsItsRowAndWhatTheScoreMeans() {
        showWith(listOf(report(2, "train", 0.2)))
        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("Train · loss score") }
        composeTestRule.onNodeWithTextScrolled("10 pairs · mean 0.2000 · p10 0.1000 · median 0.2000").assertExists()
        composeTestRule.onNodeWithTextScrolled("Epoch 2 · per-pair scores in [0, 1], higher is better").assertExists()
        composeTestRule.onNodeWithTextScrolled("Loss score: exp(−loss) of each pair").assertExists()
        composeTestRule.onNodeWithTextScrolled("Validation · loss score").assertDoesNotExist()
    }

    @Test
    fun sampleQuality_bothSplits_showsBothRows() {
        showWith(listOf(report(1, "train", 0.1), report(1, "validation", 0.05), report(2, "train", 0.2), report(2, "validation", 0.08)))
        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("Validation · loss score") }
        composeTestRule.onNodeWithTextScrolled("Train · loss score").assertExists()
        composeTestRule.onNodeWithTextScrolled("10 pairs · mean 0.0800 · p10 0.0400 · median 0.0800").assertExists()
        composeTestRule.onNodeWithTextScrolled("Sample Quality p10 (per epoch)").assertExists()
    }

    @Test
    fun sampleQuality_generationReport_isLabelledAsGenerationScore() {
        showWith(listOf(report(3, "validation", 0.15, source = "generation")))
        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("Validation · generation score") }
        composeTestRule.onNodeWithTextScrolled("Generation score: BLEU-4 / 100 of a generated reply").assertExists()
    }

    @Test
    fun sampleQuality_lowestPair_isClippedThenExpandsToTheFullText() {
        val longTarget = "The answer, " + "and then a great deal more explanation, ".repeat(10) + "END-OF-TARGET"
        showWith(
            listOf(
                report(2, "validation", 0.05, lowest = listOf(LowQualitySampleDto(quality = 0.0089, input_text = "what is 2+2?", target_text = longTarget))),
            ),
        )
        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("Lowest-scoring pairs (validation, loss score)") }
        composeTestRule.scrollToNode(hasTestTag("lowest-pair-0"))
        composeTestRule.onNodeWithTextScrolled("0.0089").assertExists()
        composeTestRule.onNodeWithTextScrolled("In: what is 2+2?").assertExists()
        composeTestRule.onNodeWithTextScrolled("END-OF-TARGET", substring = true).assertDoesNotExist()

        composeTestRule.onNode(hasTestTag("lowest-pair-0")).performClick()

        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("END-OF-TARGET") }
    }

    @Test
    fun lejepaSession_hasNoSampleQualitySection() {
        showWith(listOf(report(2, "train", 0.2)), current = CurrentMetricsDto(current_predictor_loss = 0.4, current_sigreg_loss = 0.01))
        composeTestRule.waitUntil(timeoutMillis = 5_000) { textIsShowing("LeJEPA World-Model Training") }
        composeTestRule.onNodeWithTextScrolled("Sample Quality").assertDoesNotExist()
    }
}
