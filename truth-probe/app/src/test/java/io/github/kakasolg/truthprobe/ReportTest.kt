package io.github.kakasolg.truthprobe

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ReportTest {

    private val env = RunEnv(api = 37, android = "17", litert = "2.3.2", litertLm = "0.18.0")

    private fun preflight(reference: String? = null, baseline: File? = null, notes: List<String> = emptyList()) = Preflight(
        modelFile = File("/data/local/tmp/model \"q\".tflite"),
        isLiteRtLm = false,
        sizeBytes = 179_131_736,
        sha256 = "37115ef7bff7" + "0".repeat(52),
        spec = null,
        sampleCount = 8,
        inputSource = "tp_inputs.npz (8 samples)",
        referenceSource = reference,
        baselineFile = baseline,
        baselineSha256 = baseline?.let { "92dcbea10889" + "0".repeat(52) },
        stageNames = listOf("CPU (4T)", "GPU (Default/FP16)"),
        problems = emptyList(),
        warnings = listOf("Output 'ids' is INT32 [1, 4]: not compared."),
        notes = notes,
    )

    private fun report(pf: Preflight) = TruthProbeReport(
        device = "Google Pixel 10 Pro XL (mustang)",
        preflight = pf,
        config = ProbeConfig(),
        results = listOf(
            ProbeBackendResult("CPU (4T)", ProbeStatus.BASE, 200.0, 85.7, 1.0, 1.0, 0.9986, null, 146.7),
            ProbeBackendResult(
                "GPU (Default/FP16)", ProbeStatus.NAN_INF, 3262.9, 80.8, Double.NaN, null, null, 1.06, 911.6,
                note = "line one\nline \"two\" | pipe\ttab\u0001",
            ),
        ),
        outputs = emptyMap(),
    )

    @Test
    fun jsonParsesAndWritesNanAsNull() {
        val j = JSONObject(Report.json(report(preflight()), env))
        assertEquals(37, j.getInt("api"))
        assertEquals("2.3.2", j.getString("litert"))
        val gpu = j.getJSONArray("results").getJSONObject(1)
        assertEquals("NAN_INF", gpu.getString("status"))
        assertTrue(gpu.isNull("l2Norm"))
        assertTrue(gpu.isNull("cosineVsCpu"))
        assertEquals(80.8, gpu.getDouble("p50Ms"), 0.0)
    }

    @Test
    fun jsonEscapesQuotesNewlinesAndControlCharacters() {
        val j = JSONObject(Report.json(report(preflight()), env))
        assertEquals("model \"q\".tflite", j.getString("model"))
        assertEquals("line one\nline \"two\" | pipe\ttab\u0001", j.getJSONArray("results").getJSONObject(1).getString("note"))
    }

    @Test
    fun jsonCarriesBaselineWarningsAndNotes() {
        val pf = preflight(baseline = File("/data/local/tmp/cpu.litertlm"), notes = listOf("CPU stage runs the baseline"))
        val j = JSONObject(Report.json(report(pf), env))
        assertEquals("cpu.litertlm", j.getString("baselineModel"))
        assertEquals(1, j.getJSONArray("warnings").length())
        assertEquals("CPU stage runs the baseline", j.getJSONArray("notes").getString(0))
        assertTrue(JSONObject(Report.json(report(preflight()), env)).isNull("baselineModel"))
    }

    @Test
    fun markdownAddsReferenceColumnOnlyWithReference() {
        val without = Report.markdown(report(preflight()), env)
        assertFalse(without.contains("Cos vs Ref"))
        val with = Report.markdown(report(preflight(reference = "tp_reference.npz")), env)
        assertTrue(with.contains("| Cos vs Ref |"))
        assertTrue(with.contains("| 0.9986 |"))
    }

    @Test
    fun markdownTableStaysIntact() {
        val md = Report.markdown(report(preflight()), env)
        val gpuRow = md.lines().first { it.startsWith("| GPU (Default/FP16)") }
        // A pipe in a note must not add a column; NaN prints as "-".
        assertEquals(md.lines().first { it.startsWith("| Backend") }.count { it == '|' }, gpuRow.count { it == '|' })
        assertTrue(gpuRow.contains("| - |"))
        assertTrue(md.contains("(Android 17, API 37)"))
        assertTrue(md.contains("> **Warning:** Output 'ids'"))
    }

    @Test
    fun formatHelpers() {
        assertEquals("-", Report.fmt(Double.NaN))
        assertEquals("-", Report.fmt(null))
        assertEquals("1.23", Report.fmt(1.234, 2))
        assertEquals("170.8 MB", Report.mb(179_131_736))
        assertEquals("gpu_fp32_enforced", Report.slug("GPU (FP32 Enforced)"))
        assertEquals("cpu_embeddingengine_baseline_file", Report.slug("CPU (EmbeddingEngine) · baseline file"))
    }

    @Test
    fun classifierModeUsesTopKColumns() {
        val pf = preflight().copy(kind = ProbeKind.CLASSIFIER, referenceSource = "labels.npz (class labels)")
        val r = TruthProbeReport(
            device = "d", preflight = pf, config = ProbeConfig(kind = ProbeKind.CLASSIFIER),
            results = listOf(
                ProbeBackendResult("CPU (4T)", ProbeStatus.BASE, 1.0, 9.0, 1.0, null, null, null, 1.0, accuracy = 0.875),
                ProbeBackendResult(
                    "GPU (Default/FP16)", ProbeStatus.TOP1_FLIP, 1.0, 5.0, 1.0, null, null, 1.8, 1.0,
                    top1VsCpu = 0.75, top5Overlap = 0.95, maxKl = 0.0123, accuracy = 0.625,
                ),
            ),
            outputs = emptyMap(),
        )
        val md = Report.markdown(r, env)
        assertTrue(md.contains("| Top-1 vs CPU | Top-5 overlap | max KL | Accuracy |"))
        assertFalse(md.contains("Cos vs CPU"))
        assertFalse(md.contains("Top-1 vs Ref"))
        assertTrue(md.contains("| 75% | 95% | 0.0123 | 63% |"))
        assertTrue(md.contains("Classifier mode"))
        val j = JSONObject(Report.json(r, env))
        assertEquals("CLASSIFIER", j.getString("kind"))
        assertEquals(0.75, j.getJSONArray("results").getJSONObject(1).getDouble("top1VsCpu"), 0.0)
        assertTrue(j.getJSONArray("results").getJSONObject(0).isNull("top1VsCpu"))
    }

    @Test
    fun llmModeSettingsOmitsTfliteOnlySettings() {
        val pf = preflight().copy(isLiteRtLm = true, kind = ProbeKind.LLM, inputSource = "4 prompts")
        val r = TruthProbeReport(
            device = "d", preflight = pf, config = ProbeConfig(kind = ProbeKind.LLM),
            results = listOf(
                ProbeBackendResult(
                    "CPU (LLM)", ProbeStatus.BASE, 100.0, 50.0, null, null, null, null, 10.0,
                    ttftMs = 300.0, prefillTps = 60.0, decodeTps = 20.0, answersOk = 1.0,
                ),
            ),
            outputs = emptyMap(),
        )
        val md = Report.markdown(r, env)
        assertTrue(md.contains("LLM (greedy) mode"))
        assertTrue(md.contains("greedy (max $LLM_MAX_OUTPUT_TOKENS tokens)"))
        assertFalse(md.contains("CPU 4 threads"))
        assertFalse(md.contains("p50 of 5 runs"))
    }
}
