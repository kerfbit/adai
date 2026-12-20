package com.adai.ops.ui.metrics

// @adai-status: beta        (TD-048 — SessionDetailScreenConfirmActionTest.kt now covers the admin-action confirm-dialog flow; real-device run still unverified, see below)
// @adai-version: 0.5.0
// @adai-reviewed: 2026-12-20


import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Snackbar
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.repeatOnLifecycle
import com.adai.ops.network.dto.CurrentMetricsDto
import com.adai.ops.network.dto.LejepaMetricsDto
import com.adai.ops.network.dto.SessionStatusDto
import com.adai.ops.polling.PollerPhase
import com.adai.ops.ui.common.AdminActionButton
import com.adai.ops.ui.common.ConfirmActionDialog
import com.adai.ops.ui.common.FullScreenError
import com.adai.ops.ui.common.FullScreenLoading
import com.adai.ops.ui.common.MetricHistoryChart
import com.adai.ops.ui.common.StatusBadge
import java.util.Locale
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SessionDetailScreen(
    sessionKey: String,
    viewModel: SessionDetailViewModel,
    onBack: () -> Unit,
    onEvicted: () -> Unit,
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    val lifecycleOwner = LocalLifecycleOwner.current
    val snackbarHostState = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    var showEndSessionConfirm by remember { mutableStateOf(false) }

    LaunchedEffect(viewModel) {
        lifecycleOwner.lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            viewModel.poll()
        }
    }

    LaunchedEffect(viewModel) {
        viewModel.events.collect { event ->
            when (event) {
                SessionDetailEvent.SessionEvicted -> onEvicted()
            }
        }
    }

    LaunchedEffect(state.actionMessage) {
        state.actionMessage?.let {
            scope.launch { snackbarHostState.showSnackbar(it) }
            viewModel.dismissActionMessage()
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(sessionKey) },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                },
            )
        },
        snackbarHost = { SnackbarHost(snackbarHostState) { Snackbar(it) } },
    ) { padding ->
        when {
            state.isLoading && state.status == null -> FullScreenLoading(Modifier.padding(padding))
            state.error != null && state.status == null ->
                FullScreenError(state.error ?: "Unknown error", Modifier.padding(padding))
            else -> SessionDetailContent(
                state = state,
                modifier = Modifier.padding(padding).fillMaxSize(),
                onRequestEndSession = { showEndSessionConfirm = true },
            )
        }
    }

    if (showEndSessionConfirm) {
        ConfirmActionDialog(
            title = "End this session?",
            httpCallDescription = "POST /api/sessions/$sessionKey/end",
            effectDescription = "Marks the session as complete and writes its final summary to " +
                "disk. Use this when the trainer crashed or hung and never called /end itself — " +
                "the session's last known data stays visible, but it will no longer be treated as " +
                "live/training.",
            confirmLabel = "End session",
            onConfirm = {
                showEndSessionConfirm = false
                viewModel.endSession()
            },
            onDismiss = { showEndSessionConfirm = false },
        )
    }
}

@Composable
private fun SessionDetailContent(
    state: SessionDetailUiState,
    modifier: Modifier,
    onRequestEndSession: () -> Unit,
) {
    val status = state.status
    val current = state.current
    val epochs = state.epochs
    val lejepa = state.lejepa

    // A LeJEPA world-model session (--objective=lejepa) reports predictor_loss/sigreg_loss;
    // an ordinary chatbot (encoder+decoder) session never does — the same discriminator TD-208/
    // TD-210's own sections already used, now promoted to branch the WHOLE metrics layout rather
    // than bolting LeJEPA sections onto a chatbot-shaped screen. The two objectives don't share a
    // meaningful "validation loss"/"perplexity"/generation-quality story — a LeJEPA session's
    // validation_loss/perplexity are hardcoded 0 and its BLEU/ROUGE are permanently N/A (it never
    // generates text), so showing those chatbot fields for it was pure noise, not just an
    // incomplete view.
    val isLejepaSession = current != null && current.current_predictor_loss >= 0.0

    LazyColumn(
        modifier = modifier.padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        item { PollerStatusRow(state) }

        status?.let {
            item { ProgressSection(it) }
            item { HorizontalDivider() }
        }

        if (isLejepaSession) {
            current?.let {
                item { LejepaMetricsSection(it) }
                item { HorizontalDivider() }
                item { LejepaDiagnosticsSection(it) }
            }

            if (lejepa != null && lejepa.current_masking_ratio >= 0.0) {
                item { HorizontalDivider() }
                item { LejepaAdvancedSection(lejepa) }
            }

            if (lejepa != null && lejepa.epoch_predictor_losses.size >= 2) {
                item {
                    MetricHistoryChart(
                        title = "LeJEPA Loss Components (per epoch)",
                        trainValues = lejepa.epoch_predictor_losses,
                        validationValues = lejepa.epoch_sigreg_losses,
                        trainLabel = "Predictor loss",
                        validationLabel = "SIGReg loss",
                    )
                }
            }

            if (lejepa != null && lejepa.epoch_sigreg_variance_means.size >= 2) {
                item {
                    MetricHistoryChart(
                        title = "SIGReg Per-Direction Variance (per epoch)",
                        trainValues = lejepa.epoch_sigreg_variance_means,
                        validationValues = lejepa.epoch_sigreg_variance_stddevs,
                        trainLabel = "Variance mean",
                        validationLabel = "Variance stddev",
                    )
                }
            }
        } else {
            current?.let {
                item { MetricsSection(it) }
                item { HorizontalDivider() }
                item { AdvancedDiagnosticsSection(it) }
                item { HorizontalDivider() }
                item { GenerationQualitySection(it) }
                item { HorizontalDivider() }
            }

            // TD-558: per-sample quality reports (chatbot sessions only).
            sampleQualityItems(state.sampleQuality)

            if (epochs != null && epochs.epoch_losses.size >= 2) {
                item {
                    MetricHistoryChart(
                        title = "Loss History (per epoch)",
                        trainValues = epochs.epoch_losses,
                        validationValues = epochs.epoch_validation_losses,
                    )
                }
            }

            if (epochs != null && epochs.epoch_perplexities.size >= 2) {
                item {
                    MetricHistoryChart(
                        title = "Perplexity History (per epoch)",
                        trainValues = epochs.epoch_perplexities,
                        validationValues = epochs.epoch_validation_perplexities,
                    )
                }
            }
        }

        item { HorizontalDivider() }
        item { Text("Admin Actions", style = MaterialTheme.typography.titleLarge) }
        item {
            AdminActionButton(
                label = "End session",
                enabled = !state.actionInProgress,
                onClick = onRequestEndSession,
            )
        }
    }
}

@Composable
private fun PollerStatusRow(state: SessionDetailUiState) {
    val label = when (state.pollerPhase) {
        PollerPhase.LIVE -> "Live · polling every ${state.pollIntervalMs}ms"
        PollerPhase.RECONNECTING -> "Reconnecting (${state.retryCount})"
        PollerPhase.OFFLINE -> "Offline — retrying (${state.retryCount})"
        PollerPhase.EVICTED -> "Session ended"
    }
    StatusBadge(label = label, isPositive = state.pollerPhase == PollerPhase.LIVE)
}

@Composable
private fun ProgressSection(status: SessionStatusDto) {
    Text("Progress", style = MaterialTheme.typography.titleLarge)
    LinearProgressIndicator(
        progress = { (status.progress_percent / 100.0).toFloat().coerceIn(0f, 1f) },
        modifier = Modifier.fillMaxWidth(),
    )
    MetricRow("Epoch", "${status.current_epoch}/${status.total_epochs}")
    MetricRow("Sample", "${status.current_sample}/${status.total_samples}")
    MetricRow("Samples/sec", String.format(Locale.US, "%.2f", status.samples_per_second))
    MetricRow("ETA (s)", String.format(Locale.US, "%.0f", status.estimated_time_remaining_seconds))
    MetricRow(
        "Effective training",
        if (status.effective_is_training) "yes" else if (status.is_stale) "no — stale" else "no",
    )
}

@Composable
private fun MetricsSection(current: CurrentMetricsDto) {
    Text("Training Metrics", style = MaterialTheme.typography.titleLarge)
    MetricRow("Loss", String.format(Locale.US, "%.4f", current.current_loss))
    MetricRow("Validation loss", String.format(Locale.US, "%.4f", current.current_validation_loss))
    MetricRow("Running loss (avg)", String.format(Locale.US, "%.4f", current.running_loss))
    MetricRow("Best validation loss", String.format(Locale.US, "%.4f", current.best_validation_loss) + " (epoch ${current.best_epoch})")
    MetricRow("Learning rate", String.format(Locale.US, "%.6f", current.current_learning_rate))
    MetricRow("Perplexity", String.format(Locale.US, "%.2f", current.current_perplexity))
    MetricRow("Gradient norm", String.format(Locale.US, "%.4f", current.current_gradient_norm))
    if (current.current_validation_accuracy >= 0.0) {
        MetricRow("Validation accuracy", String.format(Locale.US, "%.4f", current.current_validation_accuracy))
    }
}

@Composable
private fun AdvancedDiagnosticsSection(current: CurrentMetricsDto) {
    Text("Advanced Diagnostics", style = MaterialTheme.typography.titleLarge)
    MetricRow("Gradient variance", String.format(Locale.US, "%.6f", current.gradient_variance))
    MetricRow("Compute time ratio", String.format(Locale.US, "%.4f", current.compute_time_ratio))
    MetricRow("Weight update ratio", String.format(Locale.US, "%.3e", current.weight_update_ratio))
    MetricRow("Activation saturation", String.format(Locale.US, "%.4f", current.activation_saturation_ratio))
    if (current.attention_entropy >= 0.0) {
        MetricRow("Attention entropy", String.format(Locale.US, "%.4f", current.attention_entropy))
    }
    // TD-341: a gate near 0 means its path isn't learning and does nothing.
    for ((label, value) in gateRows(current.world_model_gates, current.memory_gates)) {
        MetricRow(label, value)
    }
}

/**
 * TD-341: one row per decoder layer with a gated path, as ("Gate L<n> tanh", "world 0.1234 · memory 0.5678"),
 * a path the layer lacks shown as "—". Empty when no layer has one (a model without gated paths).
 */
internal fun gateRows(world: List<Double?>, memory: List<Double?>): List<Pair<String, String>> {
    fun fmt(v: Double?) = if (v == null) "—" else String.format(Locale.US, "%.4f", v)
    val layers = maxOf(world.size, memory.size)
    return (0 until layers).mapNotNull { l ->
        val w = world.getOrNull(l)
        val m = memory.getOrNull(l)
        if (w == null && m == null) null else "Gate L$l tanh" to "world ${fmt(w)} · memory ${fmt(m)}"
    }
}

@Composable
private fun GenerationQualitySection(current: CurrentMetricsDto) {
    if (current.current_bleu4 < 0.0) {
        Text("Generation Quality", style = MaterialTheme.typography.titleLarge)
        Text("Disabled (ENABLE_GENERATION_QUALITY_METRICS=false)", style = MaterialTheme.typography.bodyLarge)
        return
    }
    Text("Generation Quality", style = MaterialTheme.typography.titleLarge)
    // TD-380: sacreBLEU/rouge-score values on 0-100 (0-1 before October 25, 2026).
    MetricRow("BLEU-4", String.format(Locale.US, "%.2f", current.current_bleu4))
    MetricRow("ROUGE-1", String.format(Locale.US, "%.2f", current.current_rouge1))
    MetricRow("ROUGE-2", String.format(Locale.US, "%.2f", current.current_rouge2))
    MetricRow("ROUGE-L", String.format(Locale.US, "%.2f", current.current_rougeL))
}

/** TD-178/TD-210: the LeJEPA-shaped replacement for MetricsSection — a world-model session has
 * no validation split (validation_loss/perplexity/validation_accuracy stay hardcoded at their
 * "not applicable" values, see run_lejepa_training_pass()'s own comment), so those chatbot-only
 * fields are dropped rather than shown as misleading zeros. */
@Composable
private fun LejepaMetricsSection(current: CurrentMetricsDto) {
    Text("LeJEPA World-Model Training", style = MaterialTheme.typography.titleLarge)
    MetricRow("Predictor loss", String.format(Locale.US, "%.4f", current.current_predictor_loss))
    MetricRow("SIGReg loss", String.format(Locale.US, "%.4f", current.current_sigreg_loss))
    MetricRow("Learning rate", String.format(Locale.US, "%.6f", current.current_learning_rate))
    MetricRow("Gradient norm", String.format(Locale.US, "%.4f", current.current_gradient_norm))
}

/** LeJEPA-relevant subset of AdvancedDiagnosticsSection above. gradient_variance and
 * weight_update_ratio are deliberately omitted — IncrementalTrainingTool.cpp's LeJEPA path always
 * reports them as literal 0.0 (TrainingMetricsAPI's own bundled-3-field gating quirk, see TD-210),
 * not the -1 "not applicable" sentinel every other N/A field in this screen uses, so showing them
 * here would read as a genuine measured zero rather than "not computed for this objective".
 * compute_time_ratio also means something different for LeJEPA than the chatbot-path label
 * implies — see LeJEPAEncoder's own training-loop comment — hence the more specific label below. */
@Composable
private fun LejepaDiagnosticsSection(current: CurrentMetricsDto) {
    Text("LeJEPA Diagnostics", style = MaterialTheme.typography.titleLarge)
    MetricRow(
        "Compute time ratio (in train_step)",
        String.format(Locale.US, "%.4f", current.compute_time_ratio),
    )
    MetricRow(
        "Activation saturation",
        String.format(Locale.US, "%.4f", current.activation_saturation_ratio),
    )
    if (current.attention_entropy >= 0.0) {
        MetricRow("Attention entropy", String.format(Locale.US, "%.4f", current.attention_entropy))
    }
}

/** LeJEPA "advanced" diagnostics — signals with no chatbot-path equivalent, read from the
 * dedicated LejepaMetricsDto (not CurrentMetricsDto — deliberately not duplicated there, unlike
 * predictor_loss/sigreg_loss above). Only rendered once a --objective=lejepa pass has actually
 * reported these fields (current_masking_ratio stays -1 otherwise). */
@Composable
private fun LejepaAdvancedSection(lejepa: LejepaMetricsDto) {
    if (lejepa.current_masking_ratio < 0.0) return
    Text("LeJEPA Advanced Diagnostics", style = MaterialTheme.typography.titleLarge)
    MetricRow("Masking ratio", String.format(Locale.US, "%.4f", lejepa.current_masking_ratio))
    MetricRow(
        "Predictor/target cosine sim",
        String.format(Locale.US, "%.4f", lejepa.current_predictor_target_cosine_sim),
    )
    MetricRow(
        "SIGReg variance mean",
        String.format(Locale.US, "%.4f", lejepa.current_sigreg_variance_mean),
    )
    MetricRow(
        "SIGReg variance stddev",
        String.format(Locale.US, "%.4f", lejepa.current_sigreg_variance_stddev),
    )
}

@Composable
private fun MetricRow(label: String, value: String) {
    Row(
        horizontalArrangement = Arrangement.SpaceBetween,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Text(label, style = MaterialTheme.typography.bodyLarge)
        Text(value, style = MaterialTheme.typography.bodyLarge)
    }
}
