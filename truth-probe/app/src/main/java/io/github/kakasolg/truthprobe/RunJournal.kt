package io.github.kakasolg.truthprobe

import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Writes a run's evidence while it runs, so a stall or a native crash leaves something behind:
 * `progress.log` (one flushed line per phase), each backend's answers as they arrive, and a partial report
 * after every backend. A write failure never stops the run.
 */
class RunJournal(val dir: File) {
    private val startNs = System.nanoTime()
    private val clock = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)

    @Synchronized
    fun log(line: String) {
        runCatching {
            val elapsed = String.format(Locale.US, "%.3f", (System.nanoTime() - startNs) / 1e9)
            File(dir, "progress.log").appendText("${clock.format(Date())} +${elapsed}s ${line.replace(Regex("\\s+"), " ")}\n")
        }
    }

    @Synchronized
    fun saveTexts(backend: String, runs: List<Verdict.LlmRun>) {
        runCatching { Report.writeAtomically(File(dir, "outputs_${Report.slug(backend)}.txt"), Report.llmText(runs)) }
    }

    @Synchronized
    fun saveReport(report: TruthProbeReport, env: RunEnv) {
        runCatching { Report.write(dir, report, env) }.onFailure { log("could not write the report: $it") }
    }
}
