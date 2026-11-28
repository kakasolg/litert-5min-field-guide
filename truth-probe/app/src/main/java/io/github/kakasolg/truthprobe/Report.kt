package io.github.kakasolg.truthprobe

import android.os.Build
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object Report {

    fun markdown(r: TruthProbeReport): String = buildString {
        val pf = r.preflight
        val hasRef = pf.referenceSource != null
        appendLine("### LiteRT Truth Probe Report")
        appendLine("- **Device:** `${r.device}` (Android ${Build.VERSION.RELEASE}, API ${Build.VERSION.SDK_INT})")
        appendLine("- **Model:** `${pf.modelFile.name}` (${mb(pf.sizeBytes)}, sha256 `${pf.sha256.take(12)}`)")
        pf.baselineFile?.let { appendLine("- **CPU baseline model:** `${it.name}` (sha256 `${pf.baselineSha256?.take(12)}`)") }
        appendLine("- **Runtime:** LiteRT `${BuildConfig.LITERT_VERSION}`, LiteRT-LM `${BuildConfig.LITERTLM_VERSION}`")
        appendLine("- **Inputs:** ${pf.inputSource}" + (pf.referenceSource?.let { " · **Reference:** $it" } ?: ""))
        appendLine("- **Settings:** CPU ${r.config.threads} threads, ${r.config.warmupRuns} warm-up, p50 of ${r.config.measureRuns} runs")
        appendLine()
        append("| Backend | Status | Init (ms) | p50 (ms) | L2 Norm | Cos vs CPU |")
        if (hasRef) append(" Cos vs Ref |")
        appendLine(" PSS Δ (MB) | Note |")
        append("| :--- | :---: | ---: | ---: | ---: | ---: |")
        if (hasRef) append(" ---: |")
        appendLine(" ---: | :--- |")
        for (x in r.results) {
            val note = listOfNotNull(x.speedVsCpu?.let { fmt(it, 2) + "x vs CPU" }, x.note.ifEmpty { null }).joinToString("; ")
            append("| ${x.backendName} | **${x.status}** | ${fmt(x.initMs)} | ${fmt(x.p50LatencyMs)} | ${fmt(x.l2Norm, 4)} | ${fmt(x.cosineVsCpu, 4)} |")
            if (hasRef) append(" ${fmt(x.cosineVsReference, 4)} |")
            appendLine(" ${fmt(x.pssDeltaMb)} | ${note.replace("|", "/")} |")
        }
        if (pf.warnings.isNotEmpty() || pf.notes.isNotEmpty()) {
            appendLine()
            pf.warnings.forEach { appendLine("> **Warning:** $it") }
            pf.notes.forEach { appendLine("> $it") }
        }
    }

    fun json(r: TruthProbeReport): String = buildString {
        val pf = r.preflight
        append("{")
        append("\"device\":${str(r.device)},\"api\":${Build.VERSION.SDK_INT},\"android\":${str(Build.VERSION.RELEASE)},")
        append("\"litert\":${str(BuildConfig.LITERT_VERSION)},\"litertlm\":${str(BuildConfig.LITERTLM_VERSION)},")
        append("\"model\":${str(pf.modelFile.name)},\"modelBytes\":${pf.sizeBytes},\"modelSha256\":${str(pf.sha256)},")
        append("\"baselineModel\":${pf.baselineFile?.let { str(it.name) } ?: "null"},")
        append("\"baselineSha256\":${pf.baselineSha256?.let { str(it) } ?: "null"},")
        append("\"signature\":${pf.spec?.signatureKey?.let { str(it) } ?: "null"},")
        append("\"inputs\":${str(pf.inputSource)},\"reference\":${pf.referenceSource?.let { str(it) } ?: "null"},")
        append("\"samples\":${pf.sampleCount},")
        append("\"settings\":{\"threads\":${r.config.threads},\"warmupRuns\":${r.config.warmupRuns},\"measureRuns\":${r.config.measureRuns}},")
        append("\"warnings\":[${pf.warnings.joinToString(",") { str(it) }}],")
        append("\"notes\":[${pf.notes.joinToString(",") { str(it) }}],")
        append("\"results\":[")
        r.results.forEachIndexed { i, x ->
            if (i > 0) append(",")
            append("{\"backend\":${str(x.backendName)},\"status\":\"${x.status}\",\"initMs\":${num(x.initMs)},")
            append("\"p50Ms\":${num(x.p50LatencyMs)},\"l2Norm\":${num(x.l2Norm)},\"cosineVsCpu\":${num(x.cosineVsCpu)},")
            append("\"cosineVsReference\":${num(x.cosineVsReference)},\"speedVsCpu\":${num(x.speedVsCpu)},")
            append("\"pssDeltaMb\":${num(x.pssDeltaMb)},\"note\":${str(x.note)}}")
        }
        append("]}")
    }

    /**
     * Saves report.md, report.json and one outputs_<backend>.npz per backend under
     * `<external files>/runs/<timestamp>/`, readable with `adb pull` and no permission.
     */
    fun save(baseDir: File, r: TruthProbeReport): File {
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val dir = File(baseDir, "runs/$stamp").apply { mkdirs() }
        File(dir, "report.md").writeText(markdown(r))
        File(dir, "report.json").writeText(json(r))
        for ((backend, arrays) in r.outputs) {
            File(dir, "outputs_${slug(backend)}.npz").outputStream().use { Npz.writeFloat32(it, arrays) }
        }
        return dir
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
