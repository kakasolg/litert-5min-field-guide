package io.github.kakasolg.truthprobe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

/** adb extras, compile cache folders and the files a run writes while it is still going. */
class RetestSupportTest {

    @get:Rule
    val folder = TemporaryFolder()

    // ── Extras ──

    @Test
    fun stagesAlwaysIncludeCpuAndDefaultToAll() {
        assertEquals(Stage.entries.toSet(), Extras.stages(null))
        assertEquals(setOf(Stage.CPU, Stage.GPU_FP32), Extras.stages(" gpu_fp32 "))
        assertEquals(setOf(Stage.CPU, Stage.GPU_DEFAULT, Stage.NPU), Extras.stages("GPU_DEFAULT,npu,"))
    }

    @Test
    fun misspelledValuesAreErrorsNotDefaults() {
        assertThrows(IllegalArgumentException::class.java) { Extras.stages("gpu_fp23") }
        assertThrows(IllegalArgumentException::class.java) { Extras.stages("gpu_default,oops") }
        assertThrows(IllegalArgumentException::class.java) { Extras.stages(" , ") }
        assertThrows(IllegalArgumentException::class.java) { Extras.kind("lmm") }
        assertThrows(IllegalArgumentException::class.java) { Extras.gpuIrModel("yes") }
        assertEquals(ProbeKind.LLM, Extras.kind("llm"))
        assertEquals(ProbeKind.EMBEDDING, Extras.kind(null))
    }

    @Test
    fun irModelIsThreeValued() {
        assertNull(Extras.gpuIrModel(null))
        assertNull(Extras.gpuIrModel("default"))
        assertEquals(true, Extras.gpuIrModel("ON"))
        assertEquals(false, Extras.gpuIrModel("off"))
    }

    // ── Compile cache ──

    @Test
    fun eachExperimentCellGetsItsOwnCache() {
        val a = "d3cfec6ae2e027a9"
        val b = "181938105e0eefd1"
        fun path(runtime: String = "0.20.0", sha: String = a, stage: Stage = Stage.GPU_DEFAULT, ir: Boolean? = null) =
            compileCachePath("llm", runtime, sha, stage, ir)
        assertEquals("litertlm/llm/0.20.0/d3cfec6ae2e0/gpu_default", path())
        assertNotEquals(path(), path(sha = b))
        assertNotEquals(path(), path(runtime = "0.19.1"))
        assertNotEquals(path(), path(stage = Stage.GPU_FP32))
        assertEquals(3, setOf(path(), path(ir = true), path(ir = false)).size)
        // The flag only reaches GPU stages.
        assertEquals(path(stage = Stage.CPU), path(stage = Stage.CPU, ir = true))
    }

    // ── Run journal ──

    private val env = RunEnv(37, "17", "2.3.2", "0.20.0")
    private val pf = Preflight(
        File("m.litertlm"), true, 10, "abc", null, 1, "4 prompts", null, null, null,
        listOf("CPU (LLM)"), emptyList(), emptyList(), kind = ProbeKind.LLM,
    )

    private fun run(text: String) = Verdict.LlmRun("p", listOf(text), Double.NaN, Double.NaN, Double.NaN, null, totalMs = 12.0)

    @Test
    fun journalWritesProgressAnswersAndAPartialReport() {
        val dir = folder.newFolder("runs")
        val journal = RunJournal(dir)
        journal.log("GPU_FP32 phase: warm-up 1: waiting for first token")
        journal.log("two\nlines")
        journal.saveTexts("GPU (LLM, FP32 activations)", listOf(run("first")))
        journal.saveTexts("GPU (LLM, FP32 activations)", listOf(run("first"), run("second")))
        journal.saveReport(
            TruthProbeReport("d", pf, ProbeConfig(kind = ProbeKind.LLM), emptyList(), emptyMap(), partial = "no backend has finished yet"),
            env,
        )

        val log = File(dir, "progress.log").readLines()
        assertEquals(2, log.size)
        assertTrue(log[0].endsWith("GPU_FP32 phase: warm-up 1: waiting for first token"))
        assertTrue(log[1].endsWith("two lines"))
        val answers = File(dir, "outputs_gpu_llm_fp32_activations.txt").readText()
        assertTrue(answers.contains("second"))
        assertTrue(answers.contains("decode - tok/s, - tokens"))
        assertTrue(answers.contains("done 12.0 ms"))
        assertTrue(File(dir, "report.md").readText().contains("**Partial report:** written during the run"))
        assertTrue(File(dir, "report.json").readText().contains("\"partial\":\"no backend has finished yet\""))
        assertFalse(dir.listFiles()!!.any { it.name.endsWith(".tmp") })
    }

    @Test
    fun finalReportReplacesThePartialOneAndRecordsTheSettings() {
        val dir = folder.newFolder("runs")
        val config = ProbeConfig(kind = ProbeKind.LLM, gpuIrModel = true, benchmark = false, freshCache = true, warmupRuns = 0)
        Report.write(dir, TruthProbeReport("d", pf, config, emptyList(), emptyMap(), partial = "x"), env)
        Report.write(dir, TruthProbeReport("d", pf, config, emptyList(), emptyMap(), stalledStage = "GPU (LLM, FP32 activations)"), env)
        val md = File(dir, "report.md").readText()
        assertFalse(md.contains("Partial report"))
        assertTrue(md.contains("**Stalled:** GPU (LLM, FP32 activations)"))
        assertTrue(md.contains("0 warm-up"))
        assertTrue(md.contains("gpuUseIrModel true, benchmark off, compile cache cleared first, limits 300/60/180 s"))
        val json = File(dir, "report.json").readText()
        assertTrue(json.contains("\"gpuIrModel\":true,\"benchmark\":false,\"freshCache\":true"))
        assertTrue(json.contains("\"partial\":null"))
    }

    @Test
    fun aJournalThatCannotWriteDoesNotStopTheRun() {
        val journal = RunJournal(File(folder.root, "missing/dir"))
        journal.log("x")
        journal.saveTexts("CPU", listOf(run("a")))
        journal.saveReport(TruthProbeReport("d", pf, ProbeConfig(), emptyList(), emptyMap()), env)
    }
}
