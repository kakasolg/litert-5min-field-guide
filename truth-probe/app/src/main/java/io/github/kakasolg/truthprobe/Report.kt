package io.github.kakasolg.truthprobe

import android.os.Build
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Where a report was made. Passed in so report formatting can be unit-tested off-device. */
data class RunEnv(val api: Int, val android: String, val litert: String, val litertLm: String) {
    companion object {
        fun current() = RunEnv(
            Build.VERSION.SDK_INT, Build.VERSION.RELEASE ?: "?", BuildConfig.LITERT_VERSION, BuildConfig.LITERTLM_VERSION,
        )
    }
}

object Report {

    fun markdown(r: TruthProbeReport, env: RunEnv = RunEnv.current()): String = buildString {
        val pf = r.preflight
        appendLine("### LiteRT Truth Probe Report")
        appendLine("- **Device:** `${r.device}` (Android ${env.android}, API ${env.api})")
        appendLine("- **Model:** `${pf.modelFile.name}` (${mb(pf.sizeBytes)}, sha256 `${pf.sha256.take(12)}`)")
        pf.baselineFile?.let { appendLine("- **CPU baseline model:** `${it.name}` (sha256 `${pf.baselineSha256?.take(12)}`)") }
        appendLine("- **Runtime:** LiteRT `${env.litert}`, LiteRT-LM `${env.litertLm}`")
        appendLine("- **Inputs:** ${pf.inputSource}" + (pf.referenceSource?.let { " · **Reference:** $it" } ?: ""))
        val settingsLine = when {
            pf.kind == ProbeKind.LLM -> r.config.run {
                "${pf.kind.label} mode, $warmupRuns warm-up, greedy (max $LLM_MAX_OUTPUT_TOKENS tokens), " +
                    "gpuUseIrModel ${gpuIrModel ?: "default"}, benchmark ${if (benchmark) "on" else "off"}, " +
                    "compile cache ${if (freshCache) "cleared first" else "reused if present"}, " +
                    "limits $initTimeoutS/$firstTokenTimeoutS/$generationTimeoutS s (init/first token/rest)"
            }
            pf.isLiteRtLm -> "${pf.kind.label} mode, ${r.config.warmupRuns} warm-up, p50 of ${r.config.measureRuns} runs"
            else -> "${pf.kind.label} mode, CPU ${r.config.threads} threads, ${r.config.warmupRuns} warm-up, p50 of ${r.config.measureRuns} runs"
        }
        appendLine("- **Settings:** $settingsLine")
        r.partial?.let { appendLine("- **Partial report:** written during the run; $it") }
        r.stalledStage?.let { appendLine("- **Stalled:** $it") }
        appendLine()
        val cols = columns(pf, r.results)
        appendLine("| " + cols.joinToString(" | ") { it.header } + " |")
        appendLine("| " + cols.joinToString(" | ") { it.align } + " |")
        for (x in r.results) {
            // One table row: a pipe or line break in a native error message must not split it.
            appendLine("| " + cols.joinToString(" | ") { it.value(x).replace("|", "/").replace(Regex("\\s+"), " ") } + " |")
        }
        if (pf.warnings.isNotEmpty() || pf.notes.isNotEmpty()) {
            appendLine()
            pf.warnings.forEach { appendLine("> **Warning:** $it") }
            pf.notes.forEach { appendLine("> $it") }
        }
    }

    private class Column(val header: String, val align: String, val value: (ProbeBackendResult) -> String)

    private fun pct(v: Double?): String = if (v == null || v.isNaN()) "-" else String.format(Locale.US, "%.0f%%", v * 100)

    /** Embedding mode compares vectors (L2, cosine); classifier mode compares class scores (top-1, top-5, KL). */
    private fun columns(pf: Preflight, results: List<ProbeBackendResult>): List<Column> = buildList {
        add(Column("Backend", ":---") { it.backendName })
        add(Column("Status", ":---:") { "**${it.status}**" })
        add(Column("Init (ms)", "---:") { fmt(it.initMs) })
        // LLM mode: p50 is the median decode time per token.
        add(Column(if (pf.kind == ProbeKind.LLM) "ms/token" else "p50 (ms)", "---:") { fmt(it.p50LatencyMs) })
        if (pf.kind == ProbeKind.LLM) {
            add(Column("TTFT (ms)", "---:") { fmt(it.ttftMs) })
            add(Column("Prefill tok/s", "---:") { fmt(it.prefillTps) })
            add(Column("Decode tok/s", "---:") { fmt(it.decodeTps) })
            add(Column("Answers ok", "---:") { pct(it.answersOk) })
            add(Column("Same chunks vs CPU", "---:") { it.sameChunks?.toString() ?: "-" })
            add(Column("Text match", "---:") { pct(it.textMatch) })
        } else if (pf.kind == ProbeKind.CLASSIFIER) {
            add(Column("Top-1 vs CPU", "---:") { pct(it.top1VsCpu) })
            add(Column("Top-5 overlap", "---:") { pct(it.top5Overlap) })
            add(Column("max KL", "---:") { fmt(it.maxKl, 4) })
            if (results.any { it.top1VsReference != null }) add(Column("Top-1 vs Ref", "---:") { pct(it.top1VsReference) })
            if (results.any { it.accuracy != null }) add(Column("Accuracy", "---:") { pct(it.accuracy) })
        } else {
            add(Column("L2 Norm", "---:") { fmt(it.l2Norm, 4) })
            add(Column("Cos vs CPU", "---:") { fmt(it.cosineVsCpu, 4) })
            if (pf.referenceSource != null) add(Column("Cos vs Ref", "---:") { fmt(it.cosineVsReference, 4) })
        }
        add(Column("PSS Δ (MB)", "---:") { fmt(it.pssDeltaMb) })
        add(Column("Note", ":---") { x ->
            listOfNotNull(x.speedVsCpu?.let { fmt(it, 2) + "x vs CPU" }, x.note.ifEmpty { null }).joinToString("; ")
        })
    }

    fun json(r: TruthProbeReport, env: RunEnv = RunEnv.current()): String = buildString {
        val pf = r.preflight
        append("{")
        append("\"device\":${str(r.device)},\"api\":${env.api},\"android\":${str(env.android)},")
        append("\"litert\":${str(env.litert)},\"litertlm\":${str(env.litertLm)},")
        append("\"model\":${str(pf.modelFile.name)},\"modelBytes\":${pf.sizeBytes},\"modelSha256\":${str(pf.sha256)},")
        append("\"baselineModel\":${pf.baselineFile?.let { str(it.name) } ?: "null"},")
        append("\"baselineSha256\":${pf.baselineSha256?.let { str(it) } ?: "null"},")
        append("\"signature\":${pf.spec?.signatureKey?.let { str(it) } ?: "null"},")
        append("\"inputs\":${str(pf.inputSource)},\"reference\":${pf.referenceSource?.let { str(it) } ?: "null"},")
        append("\"samples\":${pf.sampleCount},\"kind\":\"${pf.kind}\",")
        r.config.run {
            append("\"settings\":{\"threads\":$threads,\"warmupRuns\":$warmupRuns,\"measureRuns\":$measureRuns,")
            append("\"gpuIrModel\":$gpuIrModel,\"benchmark\":$benchmark,\"freshCache\":$freshCache,")
            append("\"initTimeoutS\":$initTimeoutS,\"firstTokenTimeoutS\":$firstTokenTimeoutS,\"generationTimeoutS\":$generationTimeoutS},")
        }
        append("\"partial\":${r.partial?.let { str(it) } ?: "null"},\"stalledStage\":${r.stalledStage?.let { str(it) } ?: "null"},")
        append("\"warnings\":[${pf.warnings.joinToString(",") { str(it) }}],")
        append("\"notes\":[${pf.notes.joinToString(",") { str(it) }}],")
        append("\"results\":[")
        r.results.forEachIndexed { i, x ->
            if (i > 0) append(",")
            append("{\"backend\":${str(x.backendName)},\"status\":\"${x.status}\",\"initMs\":${num(x.initMs)},")
            append("\"p50Ms\":${num(x.p50LatencyMs)},\"l2Norm\":${num(x.l2Norm)},\"cosineVsCpu\":${num(x.cosineVsCpu)},")
            append("\"cosineVsReference\":${num(x.cosineVsReference)},\"speedVsCpu\":${num(x.speedVsCpu)},")
            append("\"top1VsCpu\":${num(x.top1VsCpu)},\"top5Overlap\":${num(x.top5Overlap)},\"maxKl\":${num(x.maxKl)},")
            append("\"top1VsReference\":${num(x.top1VsReference)},\"accuracy\":${num(x.accuracy)},")
            append("\"ttftMs\":${num(x.ttftMs)},\"prefillTps\":${num(x.prefillTps)},\"decodeTps\":${num(x.decodeTps)},")
            append("\"sameChunks\":${x.sameChunks ?: "null"},\"textMatch\":${num(x.textMatch)},\"answersOk\":${num(x.answersOk)},")
            append("\"pssDeltaMb\":${num(x.pssDeltaMb)},\"note\":${str(x.note)}}")
        }
        append("]}")
    }

    /** A new run folder, `<external files>/runs/<timestamp>/`, readable with `adb pull` and no permission. */
    fun newRunDir(baseDir: File): File {
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        return File(baseDir, "runs/$stamp").apply { mkdirs() }
    }

    /** Writes report.md, report.json and one outputs file per backend into [dir], replacing earlier partial ones. */
    fun write(dir: File, r: TruthProbeReport, env: RunEnv = RunEnv.current()) {
        writeAtomically(File(dir, "report.md"), markdown(r, env))
        writeAtomically(File(dir, "report.json"), json(r, env))
        for ((backend, runs) in r.texts) {
            writeAtomically(File(dir, "outputs_${slug(backend)}.txt"), llmText(runs))
        }
        for ((backend, arrays) in r.outputs) {
            File(dir, "outputs_${slug(backend)}.npz").outputStream().use { Npz.writeFloat32(it, arrays) }
        }
    }

    /** A process killed mid-write leaves the previous file, not half of the new one. */
    fun writeAtomically(file: File, text: String) {
        val tmp = File(file.parentFile, "${file.name}.tmp")
        tmp.writeText(text)
        if (!tmp.renameTo(file)) error("could not replace ${file.name}")
    }

    /** Prompts and greedy answers of one backend, with the chunk boundaries kept visible as '|'. */
    fun llmText(runs: List<Verdict.LlmRun>): String = buildString {
        runs.forEachIndexed { i, r ->
            appendLine("### Prompt ${i + 1}: ${r.prompt}")
            appendLine(r.text)
            appendLine()
            r.answerOk?.let { appendLine("answer check: ${if (it) "pass" else "FAIL"}") }
            appendLine("chunks (${r.chunks.size}): " + r.chunks.joinToString("|"))
            appendLine("ttft ${fmt(r.ttftMs)} ms, prefill ${fmt(r.prefillTps)} tok/s, decode ${fmt(r.decodeTps)} tok/s, ${r.decodeTokens ?: "-"} tokens")
            appendLine("wall clock: first callback ${fmt(r.firstCallbackMs)} ms, done ${fmt(r.totalMs)} ms")
            appendLine()
        }
    }

    fun slug(s: String): String = s.lowercase(Locale.US).replace(Regex("[^a-z0-9]+"), "_").trim('_')

    fun fmt(v: Double?, digits: Int = 1): String =
        if (v == null || v.isNaN() || v.isInfinite()) "-" else String.format(Locale.US, "%.${digits}f", v)

    fun mb(bytes: Long): String = String.format(Locale.US, "%.1f MB", bytes / 1_048_576.0)

    // JSON has no NaN/Infinity literals: write null so a NAN_INF report still parses.
    private fun num(v: Double?): String = if (v == null || v.isNaN() || v.isInfinite()) "null" else v.toString()

    private fun str(s: String): String = buildString {
        append('"')
        for (c in s) {
            when {
                c == '\\' -> append("\\\\")
                c == '"' -> append("\\\"")
                c == '\n' -> append("\\n")
                c == '\r' -> append("\\r")
                c == '\t' -> append("\\t")
                c < ' ' -> append(String.format(Locale.US, "\\u%04x", c.code))
                else -> append(c)
            }
        }
        append('"')
    }
}
