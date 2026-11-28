package io.github.kakasolg.truthprobe

import android.os.Build
import android.os.Debug
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.InputData
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.util.Locale
import kotlin.math.sqrt
import kotlin.random.Random

enum class ProbeStatus {
    BASE,
    PASS,
    SILENT_ZERO,
    NAN_INF,
    COSINE_DRIFT,
    SLOWER_THAN_CPU,
    /** NPU request finished, but the output is identical to the CPU baseline: most likely a silent CPU fallback. */
    CPU_FALLBACK_SUSPECTED,
    /** The CPU baseline failed or was unhealthy, so this backend could not be compared against it. */
    NO_BASELINE,
    INIT_FAILED,
}

data class ProbeBackendResult(
    val backendName: String,
    val status: ProbeStatus,
    val initMs: Double?,
    val p50LatencyMs: Double?,
    val l2Norm: Double?,
    val cosineVsCpu: Double?,
    val pssDeltaMb: Double?,
    val note: String = "",
)

data class TruthProbeReport(
    val device: String,
    val modelPath: String,
    val results: List<ProbeBackendResult>,
) {
    fun toMarkdown(): String = buildString {
        appendLine("### LiteRT Truth Probe Report")
        appendLine("- **Device:** `$device` (Android ${Build.VERSION.RELEASE}, API ${Build.VERSION.SDK_INT})")
        appendLine("- **Model:** `${File(modelPath).name}`")
        appendLine()
        appendLine("| Backend | Status | Init (ms) | p50 (ms) | L2 Norm | Cos vs CPU | PSS Δ (MB) | Note |")
        appendLine("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for (r in results) {
            appendLine(
                "| ${r.backendName} | **${r.status}** | ${fmt(r.initMs)} | ${fmt(r.p50LatencyMs)} | " +
                    "${fmt(r.l2Norm, 4)} | ${fmt(r.cosineVsCpu, 4)} | ${fmt(r.pssDeltaMb, 1)} | ${r.note} |",
            )
        }
    }

    fun toJson(): String = buildString {
        append("""{"device":"${esc(device)}","api":${Build.VERSION.SDK_INT},"model":"${esc(File(modelPath).name)}","results":[""")
        results.forEachIndexed { idx, r ->
            if (idx > 0) append(",")
            append(
                """{"backend":"${esc(r.backendName)}","status":"${r.status}","initMs":${num(r.initMs)},""" +
                    """"p50Ms":${num(r.p50LatencyMs)},"l2Norm":${num(r.l2Norm)},""" +
                    """"cosineVsCpu":${num(r.cosineVsCpu)},"pssDeltaMb":${num(r.pssDeltaMb)},""" +
                    """"note":"${esc(r.note)}"}""",
            )
        }
        append("]}")
    }

    private fun fmt(v: Double?, digits: Int = 1): String =
        if (v == null || v.isNaN() || v.isInfinite()) "-" else String.format(Locale.US, "%.${digits}f", v)

    // JSON has no NaN/Infinity literals: emit null so a NAN_INF report still parses.
    private fun num(v: Double?): String =
        if (v == null || v.isNaN() || v.isInfinite()) "null" else v.toString()

    private fun esc(s: String): String = buildString {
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
    }
}

/**
 * Runs sequential hardware probes with identical deterministic inputs and NO automatic retry.
 * `.tflite` (CompiledModel) runs 4 stages:
 *   1) CPU (4 Threads)         — baseline; later stages are compared only if it is healthy
 *   2) GPU (Default / FP16)    — detects silent zero vectors & NaN/Inf
 *   3) GPU (FP32 Enforced)     — verifies precision recovery vs latency regression
 *   4) NPU (Explicit)          — an output identical to CPU is flagged as a suspected CPU fallback
 * `.litertlm` (LiteRT-LM EmbeddingEngine) runs 3 stages: CPU, GPU, NPU (Explicit).
 */
class TruthProbeRunner(
    private val cacheDir: File,
    private val nativeLibraryDir: String,
    private val cpuThreads: Int = 4,
    private val warmupRuns: Int = 1,
    private val measureRuns: Int = 5,
) {
    companion object {
        private const val MIN_NORM = 1e-4
        private const val MIN_COSINE = 0.99
        private const val CPU_MATCH_MAX_ABS_DIFF = 1e-6
        private const val DETERMINISTIC_SEED = 42
        private const val PROBE_TEXT = "LiteRT truth probe deterministic verification text."
    }

    private data class TensorSpec(val name: String, val dataType: DataType, val numElements: Int) {
        val isMask: Boolean get() = name.contains("mask", ignoreCase = true)
    }
    private sealed class SyntheticInput {
        class Int32(val data: IntArray) : SyntheticInput()
        class Int64(val data: LongArray) : SyntheticInput()
        class Float32(val data: FloatArray) : SyntheticInput()
    }

    suspend fun run(modelFile: File): TruthProbeReport = withContext(Dispatchers.Default) {
        val device = "${Build.MANUFACTURER} ${Build.MODEL} (${Build.HARDWARE})"
        val results = if (modelFile.name.endsWith(".litertlm", ignoreCase = true)) {
            runLiteRtLmProbes(modelFile)
        } else {
            runTfliteProbes(modelFile)
        }
        TruthProbeReport(device = device, modelPath = modelFile.absolutePath, results = results)
    }

    // ── .tflite path: CompiledModel (CPU 4T -> GPU Default -> GPU FP32 -> NPU Explicit) ──

    private fun runTfliteProbes(modelFile: File): List<ProbeBackendResult> {
        // Frame 02 rule: inspect tensor specs via Interpreter, then close() BEFORE creating CompiledModel
        // to avoid the +366 MB simultaneous-load PSS spike.
        val specs = inspectSpecsAndClose(modelFile)
        val inputs = buildDeterministicInputs(specs)

        val candidates: List<Pair<String, () -> CompiledModel.Options>> = listOf(
            "CPU (${cpuThreads}T)" to {
                CompiledModel.Options(Accelerator.CPU).apply {
                    cpuOptions = CompiledModel.CpuOptions(cpuThreads, null, null)
                }
            },
            "GPU (Default/FP16)" to {
                // Single Accelerator.GPU only — no automatic CPU fallback.
                CompiledModel.Options(Accelerator.GPU)
            },
            "GPU (FP32 Enforced)" to {
                CompiledModel.Options(Accelerator.GPU).apply {
                    gpuOptions = CompiledModel.GpuOptions(
                        precision = CompiledModel.GpuOptions.Precision.FP32,
                    )
                }
            },
            "NPU (Explicit)" to {
                // Single Accelerator.NPU only — failures are reported as INIT_FAILED.
                CompiledModel.Options(Accelerator.NPU)
            },
        )

        var cpuBaselineVec: FloatArray? = null
        var cpuBaselineP50: Double? = null
        val out = mutableListOf<ProbeBackendResult>()

        for ((index, candidate) in candidates.withIndex()) {
            val (name, optionsFactory) = candidate
            val isBase = index == 0
            val pssBefore = currentPssKb()
            var model: CompiledModel? = null

            val result = try {
                val tInit0 = System.nanoTime()
                model = CompiledModel.create(modelFile.absolutePath, optionsFactory())
                val inputBuffers = model.createInputBuffers()
                val outputBuffers = model.createOutputBuffers()
                val initMs = (System.nanoTime() - tInit0) / 1e6

                inputs.forEachIndexed { i, input ->
                    if (i < inputBuffers.size) {
                        when (input) {
                            is SyntheticInput.Int32 -> inputBuffers[i].writeInt(input.data)
                            is SyntheticInput.Int64 -> inputBuffers[i].writeLong(input.data)
                            is SyntheticInput.Float32 -> inputBuffers[i].writeFloat(input.data)
                        }
                    }
                }

                repeat(warmupRuns) {
                    model.run(inputBuffers, outputBuffers)
                    outputBuffers[0].readFloat()
                }
                lateinit var vector: FloatArray
                val latencies = DoubleArray(measureRuns) {
                    val t0 = System.nanoTime()
                    model.run(inputBuffers, outputBuffers)
                    // Force host sync: OpenCL GPU run() enqueues asynchronously (~0.2 ms)
                    // and only waits for completion when readFloat() maps the output buffer.
                    vector = outputBuffers[0].readFloat()
                    (System.nanoTime() - t0) / 1e6
                }
                val p50Ms = median(latencies)
                val pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0

                val verdict = evaluate(
                    backendName = name,
                    isBase = isBase,
                    isNpu = name.startsWith("NPU"),
                    initMs = initMs,
                    p50Ms = p50Ms,
                    pssDeltaMb = pssDeltaMb,
                    vector = vector,
                    cpuBaselineVec = cpuBaselineVec,
                    cpuBaselineP50 = cpuBaselineP50,
                )
                // Only a healthy CPU result may serve as the baseline for later backends.
                if (isBase && verdict.status == ProbeStatus.BASE) {
                    cpuBaselineVec = vector
                    cpuBaselineP50 = p50Ms
                }
                verdict
            } catch (t: Throwable) {
                ProbeBackendResult(
                    backendName = name,
                    status = ProbeStatus.INIT_FAILED,
                    initMs = null,
                    p50LatencyMs = null,
                    l2Norm = null,
                    cosineVsCpu = null,
                    pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0,
                    note = t::class.java.simpleName,
                )
            } finally {
                runCatching { model?.close() }
            }
            out += result
        }
        return out
    }

    // ── .litertlm path: LiteRT-LM EmbeddingEngine (CPU -> GPU -> NPU Explicit) ──

    private fun runLiteRtLmProbes(modelFile: File): List<ProbeBackendResult> {
        val candidates: List<Pair<String, Backend>> = listOf(
            "CPU (EmbeddingEngine)" to Backend.CPU(),
            "GPU (EmbeddingEngine)" to Backend.GPU(),
            // Frame 01 rule: explicit NPU request with nativeLibraryDir, no silent CPU retry.
            "NPU (Explicit)" to Backend.NPU(nativeLibraryDir = nativeLibraryDir),
        )

        var cpuBaselineVec: FloatArray? = null
        var cpuBaselineP50: Double? = null
        val out = mutableListOf<ProbeBackendResult>()

        for ((index, candidate) in candidates.withIndex()) {
            val (name, backend) = candidate
            val isBase = index == 0
            val pssBefore = currentPssKb()
            var engine: EmbeddingEngine? = null

            val result = try {
                val tInit0 = System.nanoTime()
                val config = EmbeddingEngineConfig(
                    modelPath = modelFile.absolutePath,
                    backend = backend,
                    visionBackend = backend,
                    cacheDir = cacheDir.absolutePath,
                    maxInputLength = 256,
                )
                engine = EmbeddingEngine(config).apply { initialize() }
                val initMs = (System.nanoTime() - tInit0) / 1e6

                val input = listOf(InputData.Text(PROBE_TEXT))
                repeat(warmupRuns) { engine.computeEmbedding(input) }
                lateinit var vector: FloatArray
                val latencies = DoubleArray(measureRuns) {
                    val t0 = System.nanoTime()
                    vector = engine.computeEmbedding(input).embedding
                    (System.nanoTime() - t0) / 1e6
                }
                val p50Ms = median(latencies)
                val pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0

                val verdict = evaluate(
                    backendName = name,
                    isBase = isBase,
                    isNpu = name.startsWith("NPU"),
                    initMs = initMs,
                    p50Ms = p50Ms,
                    pssDeltaMb = pssDeltaMb,
                    vector = vector,
                    cpuBaselineVec = cpuBaselineVec,
                    cpuBaselineP50 = cpuBaselineP50,
                )
                if (isBase && verdict.status == ProbeStatus.BASE) {
                    cpuBaselineVec = vector
                    cpuBaselineP50 = p50Ms
                }
                verdict
            } catch (t: Throwable) {
                ProbeBackendResult(
                    backendName = name,
                    status = ProbeStatus.INIT_FAILED,
                    initMs = null,
                    p50LatencyMs = null,
                    l2Norm = null,
                    cosineVsCpu = null,
                    pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0,
                    note = t::class.java.simpleName,
                )
            } finally {
                runCatching { engine?.close() }
            }
            out += result
        }
        return out
    }

    // ── Precision & Performance Verdict (Frame 03 rules) ──

    private fun evaluate(
        backendName: String,
        isBase: Boolean,
        isNpu: Boolean,
        initMs: Double,
        p50Ms: Double,
        pssDeltaMb: Double,
        vector: FloatArray,
        cpuBaselineVec: FloatArray?,
        cpuBaselineP50: Double?,
    ): ProbeBackendResult {
        val hasNanOrInf = vector.any { it.isNaN() || it.isInfinite() }
        val norm = if (hasNanOrInf) Double.NaN else l2Norm(vector)
        val sizeMismatch = cpuBaselineVec != null && cpuBaselineVec.size != vector.size
        val cosine = when {
            hasNanOrInf -> Double.NaN
            isBase -> 1.0
            cpuBaselineVec != null && !sizeMismatch -> cosineSimilarity(cpuBaselineVec, vector)
            else -> null
        }
        // Neither LiteRT CompiledModel nor LiteRT-LM reports the device that actually ran the graph.
        // An NPU result that matches the CPU baseline to float rounding is treated as a likely CPU fallback.
        val matchesCpu = isNpu && cpuBaselineVec != null && !sizeMismatch && !hasNanOrInf &&
            maxAbsDiff(cpuBaselineVec, vector) <= CPU_MATCH_MAX_ABS_DIFF

        val status = when {
            hasNanOrInf -> ProbeStatus.NAN_INF
            norm < MIN_NORM -> ProbeStatus.SILENT_ZERO
            isBase -> ProbeStatus.BASE
            cpuBaselineVec == null -> ProbeStatus.NO_BASELINE
            sizeMismatch -> ProbeStatus.COSINE_DRIFT
            cosine != null && cosine < MIN_COSINE -> ProbeStatus.COSINE_DRIFT
            matchesCpu -> ProbeStatus.CPU_FALLBACK_SUSPECTED
            cpuBaselineP50 != null && p50Ms > cpuBaselineP50 -> ProbeStatus.SLOWER_THAN_CPU
            else -> ProbeStatus.PASS
        }

        val speedNote = if (!isBase && cpuBaselineP50 != null && p50Ms > 0.0) {
            String.format(Locale.US, "%.2fx vs CPU", cpuBaselineP50 / p50Ms)
        } else {
            ""
        }
        val notes = listOf(
            speedNote,
            if (sizeMismatch) "output size ${vector.size} vs CPU ${cpuBaselineVec?.size}" else "",
            if (matchesCpu) "output identical to CPU; check logcat for the real backend" else "",
            if (isNpu && !matchesCpu) "actual backend not reported; check logcat" else "",
            // Stages share one process: memory freed late by an earlier stage can make this negative.
            if (pssDeltaMb < 0.0) "PSS Δ<0: earlier stage released memory late" else "",
        )
        val note = notes.filter { it.isNotEmpty() }.joinToString("; ")

        return ProbeBackendResult(
            backendName = backendName,
            status = status,
            initMs = initMs,
            p50LatencyMs = p50Ms,
            l2Norm = norm,
            cosineVsCpu = cosine,
            pssDeltaMb = pssDeltaMb,
            note = note,
        )
    }

    private fun inspectSpecsAndClose(modelFile: File): List<TensorSpec> {
        val itp = Interpreter(modelFile)
        return try {
            List(itp.inputTensorCount) { i ->
                val t = itp.getInputTensor(i)
                TensorSpec(t.name().orEmpty(), t.dataType(), t.numElements())
            }
        } finally {
            itp.close()
        }
    }

    /**
     * Integer inputs get token IDs in [1, 500); an input whose tensor name contains "mask" gets all 1s
     * (every position attended) instead of random values. Converters sometimes rename inputs to
     * `serving_default_args_N`, in which case a mask cannot be recognised and is filled like token IDs.
     */
    private fun buildDeterministicInputs(specs: List<TensorSpec>): List<SyntheticInput> {
        val rng = Random(DETERMINISTIC_SEED)
        return specs.map { spec ->
            when (spec.dataType) {
                DataType.INT32 -> SyntheticInput.Int32(
                    if (spec.isMask) IntArray(spec.numElements) { 1 } else IntArray(spec.numElements) { rng.nextInt(1, 500) },
                )
                DataType.INT64 -> SyntheticInput.Int64(
                    if (spec.isMask) LongArray(spec.numElements) { 1L } else LongArray(spec.numElements) { rng.nextLong(1, 500) },
                )
                else -> SyntheticInput.Float32(
                    if (spec.isMask) FloatArray(spec.numElements) { 1f } else FloatArray(spec.numElements) { rng.nextFloat() - 0.5f },
                )
            }
        }
    }

    private fun maxAbsDiff(a: FloatArray, b: FloatArray): Double {
        var max = 0.0
        for (i in a.indices) {
            val d = kotlin.math.abs(a[i].toDouble() - b[i].toDouble())
            if (d > max) max = d
        }
        return max
    }

    private fun l2Norm(v: FloatArray): Double {
        var sum = 0.0
        for (x in v) sum += x.toDouble() * x.toDouble()
        return sqrt(sum)
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Double {
        val n = minOf(a.size, b.size)
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in 0 until n) {
            val av = a[i].toDouble()
            val bv = b[i].toDouble()
            dot += av * bv
            normA += av * av
            normB += bv * bv
        }
        val denom = sqrt(normA) * sqrt(normB)
        return if (denom < 1e-12) 0.0 else dot / denom
    }

    private fun median(values: DoubleArray): Double {
        val sorted = values.sortedArray()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 0) (sorted[mid - 1] + sorted[mid]) / 2.0 else sorted[mid]
    }

    private fun currentPssKb(): Int {
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        return info.totalPss
    }
}
