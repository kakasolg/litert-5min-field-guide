package io.github.kakasolg.truthprobe

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.platform.LocalView
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// ── Theme ──

@Composable
fun TruthProbeTheme(content: @Composable () -> Unit) {
    val ctx = LocalContext.current
    val scheme = if (isSystemInDarkTheme()) dynamicDarkColorScheme(ctx) else dynamicLightColorScheme(ctx)
    MaterialTheme(colorScheme = scheme, content = content)
}

private data class Tone(val container: Color, val content: Color)

@Composable
private fun tone(severity: Severity): Tone {
    val dark = isSystemInDarkTheme()
    val cs = MaterialTheme.colorScheme
    return when (severity) {
        Severity.OK -> if (dark) Tone(Color(0xFF1D4A2A), Color(0xFFB6F2C4)) else Tone(Color(0xFFD5F5DD), Color(0xFF0A5321))
        Severity.WARN -> if (dark) Tone(Color(0xFF574200), Color(0xFFFFE08F)) else Tone(Color(0xFFFFEDBF), Color(0xFF654500))
        Severity.BAD -> Tone(cs.errorContainer, cs.onErrorContainer)
        Severity.FAIL -> Tone(cs.surfaceContainerHighest, cs.error)
    }
}

private val Mono = FontFamily.Monospace

// ── Screen ──

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ProbeScreen(c: ProbeController) {
    val ctx = LocalContext.current
    val pickers = FileSlot.entries.associateWith { slot ->
        rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) c.importDocument(slot, uri)
        }
    }

    // Keep the screen on while a probe runs: a locked phone can throttle or pause long LLM runs.
    val view = LocalView.current
    DisposableEffect(c.running) {
        view.keepScreenOn = c.running
        onDispose { view.keepScreenOn = false }
    }

    // When a run starts, bring the run button and the result cards below it into view.
    val listState = rememberLazyListState()
    // Items: device strip, files, [model check], settings, run bar, ...
    val runBarIndex = if (c.preflight != null) 4 else 3
    val stagesShown = c.running && c.rows.isNotEmpty()
    LaunchedEffect(stagesShown) {
        if (stagesShown) listState.animateScrollToItem(runBarIndex)
    }
    // At run start the list may be too short to reach the run bar; scroll again once results exist.
    LaunchedEffect(c.report) {
        if (c.report != null) listState.animateScrollToItem(runBarIndex)
    }
    // A refused run: show the problem list in Model check (item 2).
    val blocked = c.preflight?.canRun == false && c.error != null
    LaunchedEffect(blocked) {
        if (blocked) listState.animateScrollToItem(2)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("LiteRT Truth Probe", fontWeight = FontWeight.SemiBold)
                        Text(
                            "Silent-failure check for CPU · GPU · NPU",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
            )
        },
    ) { inner ->
        LazyColumn(
            state = listState,
            contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = inner.calculateTopPadding() + 12.dp,
                bottom = inner.calculateBottomPadding() + 24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item { DeviceStrip(c) }
            item { FilesCard(c) { slot -> pickers.getValue(slot).launch(arrayOf("*/*")) } }
            c.preflight?.let { pf -> item { PreflightCard(pf) } }
            item { SettingsCard(c) }
            item { RunBar(c) }
            c.error?.let { msg -> item { Banner(Severity.BAD, "Error", msg) } }
            c.report?.let { r -> item { SummaryBanner(r) } }
            if (c.rows.isNotEmpty()) {
                val maxP50 = c.rows.mapNotNull { it.result?.p50LatencyMs?.takeIf { v -> v.isFinite() } }.maxOrNull() ?: 0.0
                // Finished results keep their own layout even when a later setting change clears the preflight.
                val shown = c.report?.preflight ?: c.preflight
                itemsIndexed(c.rows, key = { i, _ -> i }) { _, row ->
                    StageCard(row, maxP50, hasReference = shown?.referenceSource != null,
                        kind = shown?.kind ?: ProbeKind.EMBEDDING)
                }
            }
            c.report?.let { r -> item { ExportCard(ctx, r, c.savedDir) } }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun DeviceStrip(c: ProbeController) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Pill(android.os.Build.MODEL)
        if (c.socLine.isNotEmpty()) Pill(c.socLine)
        Pill("Android ${android.os.Build.VERSION.RELEASE} · API ${android.os.Build.VERSION.SDK_INT}")
        Pill("LiteRT ${BuildConfig.LITERT_VERSION}")
        Pill("LiteRT-LM ${BuildConfig.LITERTLM_VERSION}")
    }
}

@Composable
private fun Pill(text: String) {
    Surface(shape = RoundedCornerShape(50), color = MaterialTheme.colorScheme.secondaryContainer) {
        Text(
            text, modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
            style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSecondaryContainer,
        )
    }
}

@Composable
private fun SectionCard(title: String, trailing: @Composable (() -> Unit)? = null, content: @Composable () -> Unit) {
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(title, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                trailing?.invoke()
            }
            content()
        }
    }
}

// ── 1. Files ──

@Composable
private fun FilesCard(c: ProbeController, browse: (FileSlot) -> Unit) {
    SectionCard("Model & data") {
        FileField(
            label = "Model (.tflite / .litertlm)", value = c.modelPath, enabled = !c.busy,
            hint = "adb push model.tflite /data/local/tmp/ or browse",
            onChange = { c.setPath(FileSlot.MODEL, it) }, onBrowse = { browse(FileSlot.MODEL) }, onClear = null,
        )
        FileField(
            label = "CPU baseline model (optional)", value = c.baselinePath, enabled = !c.busy,
            hint = "Same model for CPU, when the model itself is NPU-only",
            onChange = { c.setPath(FileSlot.BASELINE, it) }, onBrowse = { browse(FileSlot.BASELINE) },
            onClear = { c.setPath(FileSlot.BASELINE, "") },
        )
        if (c.isLiteRtLm) {
            OutlinedTextField(
                value = c.probeText,
                onValueChange = { c.probeText = it },
                label = { Text(if (c.kind == ProbeKind.LLM) "Prompt (.litertlm LLM)" else "Probe text (.litertlm)") },
                supportingText = {
                    Text(
                        if (c.kind == ProbeKind.LLM) "Leave the default to use ${LLM_PROMPTS.size} built-in prompts"
                        else "LiteRT-LM tokenizes and embeds this text on every backend",
                    )
                },
                singleLine = true,
                enabled = !c.busy,
                modifier = Modifier.fillMaxWidth(),
            )
        }
        FileField(
            label = "Inputs .npz (optional)", value = c.inputsPath, enabled = !c.busy,
            hint = "Real inputs; keys = signature input names. Empty = synthetic",
            onChange = { c.setPath(FileSlot.INPUTS, it) }, onBrowse = { browse(FileSlot.INPUTS) },
            onClear = { c.setPath(FileSlot.INPUTS, "") },
        )
        FileField(
            label = "Reference .npz (optional)", value = c.referencePath, enabled = !c.busy,
            hint = "Trusted outputs for those inputs (e.g. PyTorch)",
            onChange = { c.setPath(FileSlot.REFERENCE, it) }, onBrowse = { browse(FileSlot.REFERENCE) },
            onClear = { c.setPath(FileSlot.REFERENCE, "") },
        )
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            FilledTonalButton(onClick = { c.check() }, enabled = !c.busy) { Text("Check model") }
            c.busyMessage?.takeIf { !c.running }?.let {
                CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
                Text(it, style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
private fun FileField(
    label: String, value: String, enabled: Boolean, hint: String,
    onChange: (String) -> Unit, onBrowse: () -> Unit, onClear: (() -> Unit)?,
) {
    OutlinedTextField(
        value = value,
        onValueChange = onChange,
        label = { Text(label) },
        supportingText = { Text(hint) },
        singleLine = true,
        enabled = enabled,
        textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = Mono),
        trailingIcon = {
            Row {
                if (onClear != null && value.isNotEmpty()) TextButton(onClick = onClear, enabled = enabled) { Text("Clear") }
                TextButton(onClick = onBrowse, enabled = enabled) { Text("Browse") }
            }
        },
        modifier = Modifier.fillMaxWidth(),
    )
}

// ── 2. Preflight ──

@Composable
private fun PreflightCard(pf: Preflight) {
    SectionCard(
        "Model check",
        trailing = {
            if (pf.canRun) StatusChip("READY", Severity.OK)
            else StatusChip("${pf.problems.size} PROBLEM${if (pf.problems.size > 1) "S" else ""}", Severity.BAD)
        },
    ) {
        KeyValue("File", pf.modelFile.name)
        if (pf.sizeBytes > 0) KeyValue("Size · SHA-256", "${Report.mb(pf.sizeBytes)} · ${pf.sha256.take(12)}")
        pf.spec?.let { spec ->
            KeyValue("Signature", spec.signatureKey ?: "(none, by index)")
            TensorTable("Inputs", spec.inputs.map { Triple(it.name, "${it.dataType} ${it.shapeText}", null) })
            TensorTable(
                "Outputs",
                spec.outputs.map {
                    Triple(
                        it.name, "${if (it.isQuantized) "${it.dataType}→float" else "${it.dataType}"} ${it.shapeText}",
                        if (it.isCompared) Severity.OK to "compared" else Severity.WARN to "skipped",
                    )
                },
            )
        }
        pf.baselineFile?.let {
            KeyValue("CPU baseline", "${it.name}" + (pf.baselineSha256?.let { h -> " · ${h.take(12)}" } ?: ""))
        }
        KeyValue("Mode", pf.kind.label)
        KeyValue("Input data", pf.inputSource)
        KeyValue("Reference", pf.referenceSource ?: "none (CPU is the only yardstick)")
        KeyValue("Stages", pf.stageNames.joinToString(" → "))
        pf.problems.forEach { Message(Severity.BAD, it) }
        pf.warnings.forEach { Message(Severity.WARN, it) }
        pf.notes.forEach { Note(it) }
    }
}

@Composable
private fun KeyValue(key: String, value: String) {
    Row {
        Text(key, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.width(110.dp))
        Text(value, style = MaterialTheme.typography.bodySmall, fontFamily = Mono, modifier = Modifier.weight(1f))
    }
}

@Composable
private fun TensorTable(title: String, rows: List<Triple<String, String, Pair<Severity, String>?>>) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(title, style = MaterialTheme.typography.labelLarge)
        rows.forEach { (name, type, tag) ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(name, style = MaterialTheme.typography.bodySmall, fontFamily = Mono, fontWeight = FontWeight.Medium,
                    maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
                Text(type, style = MaterialTheme.typography.bodySmall, fontFamily = Mono,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
                tag?.let { (sev, label) -> Spacer(Modifier.width(8.dp)); StatusChip(label, sev, small = true) }
            }
        }
    }
}

@Composable
private fun Message(severity: Severity, text: String) {
    val t = tone(severity)
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(t.container).padding(horizontal = 10.dp, vertical = 8.dp),
    ) {
        Text(if (severity == Severity.WARN) "!" else "✕", color = t.content, fontWeight = FontWeight.Bold,
            modifier = Modifier.width(16.dp))
        Text(text, color = t.content, style = MaterialTheme.typography.bodySmall)
    }
}

/** Neutral explanation: nothing is wrong, the run just works a certain way. */
@Composable
private fun Note(text: String) {
    val cs = MaterialTheme.colorScheme
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(cs.secondaryContainer)
            .padding(horizontal = 10.dp, vertical = 8.dp),
    ) {
        Text("i", color = cs.onSecondaryContainer, fontWeight = FontWeight.Bold, fontFamily = Mono,
            modifier = Modifier.width(16.dp))
        Text(text, color = cs.onSecondaryContainer, style = MaterialTheme.typography.bodySmall)
    }
}

// ── 3. Settings ──

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SettingsCard(c: ProbeController) {
    SectionCard("Run settings") {
        Text("Stages", style = MaterialTheme.typography.labelLarge)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(selected = true, onClick = {}, enabled = false, label = { Text("✓ CPU baseline") })
            listOf(Stage.GPU_DEFAULT to "GPU default", Stage.GPU_FP32 to "GPU FP32", Stage.NPU to "NPU").forEach { (s, label) ->
                val on = s in c.stages
                FilterChip(selected = on, onClick = { c.toggleStage(s) }, enabled = !c.busy,
                    label = { Text(if (on) "✓ $label" else label) })
            }
        }
        Text("Model type", style = MaterialTheme.typography.labelLarge)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            ProbeKind.entries.forEach { k ->
                val on = c.kind == k
                FilterChip(selected = on, onClick = { c.selectKind(k) }, enabled = !c.busy,
                    label = { Text(if (on) "✓ ${k.label}" else k.label) })
            }
        }
        Stepper("CPU threads", c.threads, 1..8, !c.busy) { c.threads = it }
        Stepper("Measured runs (p50)", c.measureRuns, 3..30, !c.busy) { c.measureRuns = it }
    }
}

@Composable
private fun Stepper(label: String, value: Int, range: IntRange, enabled: Boolean, onChange: (Int) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(label, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
        OutlinedButton(onClick = { onChange(value - 1) }, enabled = enabled && value > range.first,
            contentPadding = PaddingValues(0.dp), modifier = Modifier.size(36.dp)) { Text("−") }
        Text("$value", fontFamily = Mono, fontWeight = FontWeight.SemiBold, modifier = Modifier.width(40.dp),
            textAlign = androidx.compose.ui.text.style.TextAlign.Center)
        OutlinedButton(onClick = { onChange(value + 1) }, enabled = enabled && value < range.last,
            contentPadding = PaddingValues(0.dp), modifier = Modifier.size(36.dp)) { Text("+") }
    }
}

// ── 4. Run ──

@Composable
private fun RunBar(c: ProbeController) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        val done = c.rows.count { it.result != null }
        val current = c.rows.firstOrNull { it.running && it.result == null }
        Button(onClick = { c.run() }, enabled = !c.busy, modifier = Modifier.fillMaxWidth().height(52.dp)) {
            if (c.running) {
                CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp, color = MaterialTheme.colorScheme.onPrimary)
                Spacer(Modifier.width(10.dp))
                Text(current?.let { "Running ${done + 1}/${c.rows.size} · ${it.name}" } ?: (c.busyMessage ?: "Preparing…"))
            } else {
                Text(if (c.report == null) "Run probe" else "Run again", style = MaterialTheme.typography.titleSmall)
            }
        }
        if (c.running && c.rows.isNotEmpty()) {
            LinearProgressIndicator(progress = { done / c.rows.size.toFloat() }, modifier = Modifier.fillMaxWidth())
        }
    }
}

// ── 5. Results ──

@Composable
private fun SummaryBanner(r: TruthProbeReport) {
    val bad = r.results.filter { it.status.severity == Severity.BAD }
    val failed = r.results.filter { it.status.severity == Severity.FAIL }
    val warn = r.results.filter { it.status.severity == Severity.WARN }
    val fastest = r.results.filter { it.status.severity == Severity.OK && it.p50LatencyMs?.isFinite() == true }
        .minByOrNull { it.p50LatencyMs!! }
    val (sev, title) = when {
        bad.isNotEmpty() -> Severity.BAD to "${bad.size} of ${r.results.size} backends returned wrong output without an error"
        failed.isNotEmpty() -> Severity.FAIL to "${failed.size} backend${if (failed.size > 1) "s" else ""} failed to run"
        warn.any { it.status == ProbeStatus.SKIPPED || it.status == ProbeStatus.WRONG_LIKE_CPU } ->
            Severity.WARN to "${warn.size} backend${if (warn.size > 1) "s" else ""} with caveats: see the cards"
        warn.isNotEmpty() -> Severity.WARN to "Outputs are correct, with ${warn.size} caveat${if (warn.size > 1) "s" else ""}"
        else -> Severity.OK to "All backends agree"
    }
    val unit = if (r.preflight.kind == ProbeKind.LLM) "ms/tok" else "ms"
    val detail = buildList {
        if (bad.isNotEmpty()) add("Wrong: " + bad.joinToString { "${it.backendName} (${it.status})" })
        fastest?.let { add("Fastest correct: ${it.backendName}, ${Report.fmt(it.p50LatencyMs)} $unit") }
        add("Inputs: ${r.preflight.inputSource}" + (r.preflight.referenceSource?.let { " · reference: $it" } ?: ""))
    }.joinToString("\n")
    Banner(sev, title, detail)
}

@Composable
private fun Banner(severity: Severity, title: String, detail: String) {
    val t = tone(severity)
    Surface(color = t.container, shape = RoundedCornerShape(16.dp), modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(title, color = t.content, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
            Text(detail, color = t.content, style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
private fun StatusChip(text: String, severity: Severity, small: Boolean = false) {
    val t = tone(severity)
    Surface(color = t.container, shape = RoundedCornerShape(6.dp)) {
        Text(
            text, color = t.content, fontFamily = Mono, fontWeight = FontWeight.Bold,
            fontSize = if (small) 10.sp else 11.sp,
            modifier = Modifier.padding(horizontal = if (small) 6.dp else 8.dp, vertical = if (small) 1.dp else 3.dp),
        )
    }
}

@Composable
private fun StageCard(row: StageRow, maxP50: Double, hasReference: Boolean, kind: ProbeKind) {
    val r = row.result
    val accent = r?.let { tone(it.status.severity).content } ?: MaterialTheme.colorScheme.outlineVariant
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow)) {
        Column(
            Modifier.fillMaxWidth()
                .drawBehind { drawRect(accent, size = Size(4.dp.toPx(), size.height)) }
                .padding(start = 18.dp, end = 14.dp, top = 14.dp, bottom = 14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(row.name, style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f))
                    when {
                        r != null -> StatusChip(r.status.name, r.status.severity)
                        row.running -> CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
                        else -> Text("waiting", style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
                if (r != null) {
                    Text(r.status.meaning, style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                    if (r.status.severity != Severity.FAIL) {
                        LatencyBar(r, maxP50, kind)
                        MetricGrid(r, hasReference, kind)
                    }
                    r.sampleText?.let {
                        Text("“$it”", style = MaterialTheme.typography.bodySmall, maxLines = 3, overflow = TextOverflow.Ellipsis)
                    }
                    if (r.note.isNotEmpty()) {
                        Text(r.note, style = MaterialTheme.typography.labelSmall, fontFamily = Mono,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
        }
    }
}

@Composable
private fun LatencyBar(r: ProbeBackendResult, maxP50: Double, kind: ProbeKind) {
    val p50 = r.p50LatencyMs?.takeIf { it.isFinite() } ?: return
    val fraction = if (maxP50 > 0) (p50 / maxP50).toFloat().coerceIn(0.03f, 1f) else 0f
    val unit = if (kind == ProbeKind.LLM) "ms/tok" else "ms"
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.weight(1f).height(8.dp).clip(RoundedCornerShape(4.dp)).background(MaterialTheme.colorScheme.surfaceContainerHighest)) {
            Box(Modifier.fillMaxWidth(fraction).fillMaxHeight().clip(RoundedCornerShape(4.dp))
                .background(tone(r.status.severity).content.copy(alpha = 0.8f)))
        }
        Spacer(Modifier.width(10.dp))
        Text("${Report.fmt(p50)} $unit", fontFamily = Mono, fontWeight = FontWeight.SemiBold,
            style = MaterialTheme.typography.bodyMedium)
        r.speedVsCpu?.let {
            Text("  ${Report.fmt(it, 2)}×", fontFamily = Mono, style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun MetricGrid(r: ProbeBackendResult, hasReference: Boolean, kind: ProbeKind) {
    fun pct(v: Double?) = if (v == null) "-" else "${Report.fmt(v * 100, 0)}%"
    val cells = buildList {
        add("init" to "${Report.fmt(r.initMs)} ms")
        if (kind == ProbeKind.CLASSIFIER) {
            add("top-1 vs CPU" to pct(r.top1VsCpu))
            add("top-5 overlap" to pct(r.top5Overlap))
            add("max KL" to Report.fmt(r.maxKl, 4))
            r.top1VsReference?.let { add("top-1 vs ref" to pct(it)) }
            r.accuracy?.let { add("accuracy" to pct(it)) }
        } else if (kind == ProbeKind.LLM) {
            add("TTFT" to "${Report.fmt(r.ttftMs)} ms")
            add("prefill" to "${Report.fmt(r.prefillTps)} tok/s")
            add("decode" to "${Report.fmt(r.decodeTps)} tok/s")
            add("answers ok" to pct(r.answersOk))
            add("same chunks" to (r.sameChunks?.toString() ?: "-"))
            add("text match" to pct(r.textMatch))
        } else {
            add("L2 (min)" to Report.fmt(r.l2Norm, 4))
            add("cos vs CPU" to Report.fmt(r.cosineVsCpu, 4))
            if (hasReference) add("cos vs ref" to Report.fmt(r.cosineVsReference, 4))
        }
        add("PSS Δ" to "${Report.fmt(r.pssDeltaMb)} MB")
    }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        cells.chunked(3).forEach { line ->
            Row(Modifier.fillMaxWidth()) {
                line.forEach { (k, v) ->
                    Column(Modifier.weight(1f)) {
                        Text(k, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Text(v, fontFamily = Mono, style = MaterialTheme.typography.bodySmall)
                    }
                }
                repeat(3 - line.size) { Spacer(Modifier.weight(1f)) }
            }
        }
    }
}

// ── 6. Export ──

@Composable
private fun ExportCard(ctx: Context, r: TruthProbeReport, savedDir: String?) {
    SectionCard("Export") {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilledTonalButton(onClick = {
                val cm = ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("LiteRT Truth Probe Report", Report.markdown(r)))
                Toast.makeText(ctx, "Markdown report copied", Toast.LENGTH_SHORT).show()
            }) { Text("Copy Markdown") }
            OutlinedButton(onClick = {
                val send = Intent(Intent.ACTION_SEND).apply {
                    type = "application/json"
                    putExtra(Intent.EXTRA_SUBJECT, "LiteRT Truth Probe – ${r.preflight.modelFile.name}")
                    putExtra(Intent.EXTRA_TEXT, Report.json(r))
                }
                ctx.startActivity(Intent.createChooser(send, "Share JSON report"))
            }) { Text("Share JSON") }
        }
        if (savedDir != null) {
            HorizontalDivider()
            Text("Saved report.md, report.json and outputs_*.npz to", style = MaterialTheme.typography.bodySmall)
            Text(savedDir, style = MaterialTheme.typography.bodySmall, fontFamily = Mono)
            Text("adb pull \"$savedDir\"", style = MaterialTheme.typography.labelSmall, fontFamily = Mono,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}
