package io.github.kakasolg.truthprobe

import android.os.Debug
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litertlm.ActivationDataType
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.InputData
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.security.MessageDigest
import java.util.Collections
import java.util.Locale
import kotlin.random.Random

enum class Severity { OK, WARN, BAD, FAIL }

enum class ProbeStatus(val severity: Severity, val meaning: String) {
    BASE(Severity.OK, "Healthy CPU baseline. Later backends are compared with it."),
    PASS(Severity.OK, "Output matches CPU and is not slower than CPU (LLM mode allows 5% for decode speed)."),
    SLOWER_THAN_CPU(Severity.WARN, "Output is correct, but slower than the CPU baseline."),
    SPEED_UNKNOWN(Severity.WARN, "Output is correct, but a decode speed is missing, so speed was not compared."),
    WRONG_LIKE_CPU(Severity.WARN, "An answer fails its check, and CPU fails the same one: not blamed on this backend, and not a pass."),
    SKIPPED(Severity.WARN, "Not run, because an earlier backend stalled in this process."),
    CPU_FALLBACK_SUSPECTED(Severity.WARN, "The NPU request finished, but the output is identical to CPU: it most likely ran on CPU."),
    NO_BASELINE(Severity.WARN, "The CPU baseline failed or was unhealthy, so there is nothing to compare against."),
    NAN_INF(Severity.BAD, "Output contains NaN or Inf, and no error was raised."),
    SILENT_ZERO(Severity.BAD, "Output is all zeros (L2 < 1e-4), and no error was raised."),
    COSINE_DRIFT(Severity.BAD, "Output differs from CPU (cosine < 0.99, or a different size)."),
    REFERENCE_MISMATCH(Severity.BAD, "Output differs from the reference .npz (cosine < 0.99, or another top-1 class)."),
    TOP1_FLIP(Severity.BAD, "The top-1 class differs from CPU on at least one sample, and no error was raised."),
    WRONG_ANSWER(Severity.BAD, "A built-in prompt's answer fails its check (e.g. the capital of Korea is not Seoul) where CPU's passes."),
    DEGENERATE_OUTPUT(Severity.BAD, "Generated text is empty, repeats itself, or contains broken characters, and no error was raised."),
    INIT_FAILED(Severity.FAIL, "The backend could not be created: it threw an exception during setup."),
    RUN_FAILED(Severity.FAIL, "The backend was created, but running the model threw an exception."),
    TIMED_OUT(Severity.FAIL, "A model call made no progress within its time limit. The report keeps what finished before that."),
}

enum class Stage(val tfliteOnly: Boolean = false) {
    CPU, GPU_DEFAULT, GPU_FP32(tfliteOnly = true), NPU;

    fun label(threads: Int, liteRtLm: Boolean, llm: Boolean = false): String = when (this) {
        CPU -> if (llm) "CPU (LLM)" else if (liteRtLm) "CPU (EmbeddingEngine)" else "CPU (${threads}T)"
        GPU_DEFAULT -> if (llm) "GPU (LLM, default activations)" else if (liteRtLm) "GPU (EmbeddingEngine)" else "GPU (Default/FP16)"
        GPU_FP32 -> if (llm) "GPU (LLM, FP32 activations)" else "GPU (FP32 Enforced)"
        NPU -> "NPU (Explicit)"
    }
}

data class ProbeConfig(
    val threads: Int = 4,
    val warmupRuns: Int = 1,
    val measureRuns: Int = 5,
    val stages: Set<Stage> = Stage.entries.toSet(),
    /** Text embedded by the .litertlm (LiteRT-LM EmbeddingEngine) path. */
    val text: String = DEFAULT_PROBE_TEXT,
    /** How a .tflite output is compared: as a vector (cosine) or as class scores (top-1, top-5, KL). */
    val kind: ProbeKind = ProbeKind.EMBEDDING,
    /** LLM mode: `ExperimentalFlags.gpuUseIrModel` for the GPU stages; null leaves the runtime default. */
    val gpuIrModel: Boolean? = null,
    /** LLM mode: LiteRT-LM benchmark info. Off leaves speeds empty (only wall-clock times are saved). */
    val benchmark: Boolean = true,
    /** .litertlm: delete a backend's compile cache before creating its engine. */
    val freshCache: Boolean = false,
    /** LLM mode time limits, in seconds: engine creation, waiting for the first token, and the rest of a reply. */
    val initTimeoutS: Int = 300,
    val firstTokenTimeoutS: Int = 60,
    val generationTimeoutS: Int = 180,
)

enum class ProbeKind(val label: String) {
    EMBEDDING("Embedding / vector"),
    CLASSIFIER("Classifier"),
    /** .litertlm only: greedy text generation with LiteRT-LM Engine, compared with CPU, plus speed. */
    LLM("LLM (greedy)"),
}

const val DEFAULT_PROBE_TEXT = "LiteRT truth probe deterministic verification text."

data class TensorInfo(
    val name: String,
    val tensorName: String,
    val dataType: DataType,
    val shape: IntArray,
    /** Quantization of an INT8/UINT8 tensor; scale 0 means not quantized. */
    val scale: Float = 0f,
    val zeroPoint: Int = 0,
) {
    val numElements: Int get() = shape.fold(1) { acc, d -> acc * d }
    val shapeText: String get() = shape.joinToString(prefix = "[", postfix = "]")
    val isFloat: Boolean get() = dataType == DataType.FLOAT32
    val isQuantized: Boolean get() = (dataType == DataType.INT8 || dataType == DataType.UINT8) && scale > 0f
    /** Float outputs, and quantized INT8/UINT8 outputs after dequantizing, can be compared. */
    val isCompared: Boolean get() = isFloat || isQuantized
    val typeText: String get() = if (isQuantized) "$dataType (scale $scale, zp $zeroPoint)" else "$dataType"
}

data class ModelSpec(val signatureKey: String?, val inputs: List<TensorInfo>, val outputs: List<TensorInfo>) {
    val comparedOutputs: List<TensorInfo> get() = outputs.filter { it.isCompared }
}

/** Everything known before any backend runs. [problems] block the run, [warnings] may affect the result, [notes] only explain. */
data class Preflight(
    val modelFile: File,
    val isLiteRtLm: Boolean,
    val sizeBytes: Long,
    val sha256: String,
    val spec: ModelSpec?,
    val sampleCount: Int,
    val inputSource: String,
    val referenceSource: String?,
    /** Optional second model whose CPU output is the yardstick (e.g. the CPU file next to an NPU-only file). */
    val baselineFile: File?,
    val baselineSha256: String?,
    val stageNames: List<String>,
    val problems: List<String>,
    val warnings: List<String>,
    val notes: List<String> = emptyList(),
    val kind: ProbeKind = ProbeKind.EMBEDDING,
) {
    val canRun: Boolean get() = problems.isEmpty()
}

data class ProbeBackendResult(
    val backendName: String,
    val status: ProbeStatus,
    val initMs: Double?,
    val p50LatencyMs: Double?,
    val l2Norm: Double?,
    val cosineVsCpu: Double?,
    val cosineVsReference: Double?,
    val speedVsCpu: Double?,
    val pssDeltaMb: Double?,
    val note: String = "",
    /** Classifier mode only: share of samples whose CPU top-1 class is also this backend's top-1. */
    val top1VsCpu: Double? = null,
    /** Classifier mode only: mean overlap of the top-5 classes with CPU (1.0 = same five). */
    val top5Overlap: Double? = null,
    /** Classifier mode only: largest KL(CPU || backend) over samples, on softmax probabilities. */
    val maxKl: Double? = null,
    /** Classifier mode only: share of samples whose top-1 matches the reference scores. */
    val top1VsReference: Double? = null,
    /** Classifier mode only: share of samples whose top-1 equals the reference label. */
    val accuracy: Double? = null,
    /** LLM mode only: median time to first token over prompts. */
    val ttftMs: Double? = null,
    /** LLM mode only: median prefill and decode speed over prompts (tokens per second, LiteRT-LM benchmark). */
    val prefillTps: Double? = null,
    val decodeTps: Double? = null,
    /** LLM mode only: fewest leading stream chunks equal to CPU's, over prompts. */
    val sameChunks: Int? = null,
    /** LLM mode only: smallest shared text prefix with CPU, as a share of the longer text, over prompts. */
    val textMatch: Double? = null,
    /** LLM mode only: the first prompt's generated text, shortened. */
    val sampleText: String? = null,
    /** LLM mode only: share of built-in prompts whose answer passes its check. */
    val answersOk: Double? = null,
)

sealed interface ProbeEvent {
    data class StageStarted(val index: Int, val name: String) : ProbeEvent
    data class StageFinished(val index: Int, val result: ProbeBackendResult) : ProbeEvent
}

data class TruthProbeReport(
    val device: String,
    val preflight: Preflight,
    val config: ProbeConfig,
    val results: List<ProbeBackendResult>,
    /** backend name -> output name -> (shape, values); shape gets a leading sample axis when there are several samples. */
    val outputs: Map<String, Map<String, Pair<IntArray, FloatArray>>>,
    /** LLM mode: backend name -> one greedy run per prompt. */
    val texts: Map<String, List<Verdict.LlmRun>> = emptyMap(),
    /** Set on a report written while the run was still going. */
    val partial: String? = null,
    /** The backend that stalled; nothing else should run in this process afterwards. */
    val stalledStage: String? = null,
)

/**
 * LiteRT-LM compile cache for one experiment cell. Model, runtime version, mode, backend stage and the IrModel
 * request each get their own folder, so no run can pick up what another one compiled.
 */
fun compileCachePath(mode: String, runtime: String, modelSha256: String, stage: Stage, gpuIrModel: Boolean?): String {
    val ir = if (gpuIrModel == null || !(stage == Stage.GPU_DEFAULT || stage == Stage.GPU_FP32)) "" else "-ir-" + if (gpuIrModel) "on" else "off"
    return "litertlm/$mode/$runtime/${modelSha256.take(12)}/${stage.name.lowercase(Locale.US)}$ir"
}

/** Fixed prompts for LLM mode (short answers in English and Korean); see [Verdict.BUILTIN_PROMPTS]. */
val LLM_PROMPTS = Verdict.BUILTIN_PROMPTS.map { it.text }
const val LLM_MAX_OUTPUT_TOKENS = 64

class ProbeAbortedException(val problems: List<String>) : Exception(problems.joinToString("; "))

/**
 * Runs sequential hardware probes with identical inputs and NO automatic retry.
 * `.tflite` (CompiledModel): CPU baseline -> GPU default precision -> GPU FP32 -> NPU explicit.
 * `.litertlm` (LiteRT-LM EmbeddingEngine): CPU -> GPU -> NPU explicit, on a built-in text.
 *
 * Inputs come from an optional `.npz` (keys = signature input names, an optional leading sample axis),
 * or are generated deterministically. An optional reference `.npz` (keys = output names) is compared with
 * every backend, the CPU included. Only FLOAT32 outputs are checked; other outputs are reported and skipped.
 */
class TruthProbeRunner(
    private val cacheDir: File,
    private val nativeLibraryDir: String,
    private val config: ProbeConfig = ProbeConfig(),
) {
    companion object {
        private const val DETERMINISTIC_SEED = 42
        private const val LOGGED_CALLBACKS = 3

        /** path|size|mtime -> sha256, so checking a model twice does not hash 100+ MB twice. */
        private val shaCache = java.util.concurrent.ConcurrentHashMap<String, String>()
    }

    private sealed class InputValue {
        class Int32(val data: IntArray) : InputValue()
        class Int64(val data: LongArray) : InputValue()
        class Int8(val data: ByteArray) : InputValue()
        class Bool(val data: BooleanArray) : InputValue()
        class Float32(val data: FloatArray) : InputValue()
    }

    private class Prepared(
        val preflight: Preflight,
        /** Signature of the baseline .tflite (same tensors as the model, possibly another signature key). */
        val baselineSpec: ModelSpec?,
        /** [sample] -> input name -> value */
        val samples: List<Map<String, InputValue>>,
        /** [sample][compared output] -> expected values, or null when that output has no reference */
        val reference: List<List<FloatArray?>>?,
        /** Classifier mode: one reference class index per sample, from an integer reference array. */
        val labels: IntArray? = null,
    )

    /** [sample][compared output] */
    private class Baseline(val outputs: List<List<FloatArray>>, val p50Ms: Double)

    suspend fun preflight(modelFile: File, inputsNpz: File?, referenceNpz: File?, baselineModel: File? = null): Preflight =
        withContext(Dispatchers.IO) { prepare(modelFile, inputsNpz, referenceNpz, baselineModel).preflight }

    suspend fun run(
        modelFile: File,
        inputsNpz: File?,
        referenceNpz: File?,
        device: String,
        baselineModel: File? = null,
        journal: RunJournal? = null,
        onEvent: suspend (ProbeEvent) -> Unit = {},
    ): TruthProbeReport = withContext(Dispatchers.Default) {
        val prepared = prepare(modelFile, inputsNpz, referenceNpz, baselineModel)
        val pf = prepared.preflight
        if (!pf.canRun) throw ProbeAbortedException(pf.problems)

        val isLlm = pf.kind == ProbeKind.LLM
        val stages = stagesFor(pf.isLiteRtLm, isLlm)
        var baseline: Baseline? = null
        var llmBaseline: List<Verdict.LlmRun>? = null
        val texts = linkedMapOf<String, List<Verdict.LlmRun>>()
        val results = mutableListOf<ProbeBackendResult>()
        val outputs = linkedMapOf<String, Map<String, Pair<IntArray, FloatArray>>>()

        var stalled: String? = null
        val env = RunEnv.current()
        fun snapshot(partial: String?) = TruthProbeReport(
            device, pf, config, results.toList(), outputs.toMap(), texts.toMap(), partial, stalled,
        )
        journal?.log("run started: ${pf.modelFile.name} sha256 ${pf.sha256}, LiteRT-LM ${env.litertLm}, stages $stages, $config")
        journal?.saveReport(snapshot("no backend has finished yet"), env)

        for ((index, stage) in stages.withIndex()) {
            val name = stageName(stage, pf.isLiteRtLm, pf.baselineFile != null, isLlm)
            if (stalled != null) {
                val skipped = ProbeBackendResult(
                    backendName = name, status = ProbeStatus.SKIPPED, initMs = null, p50LatencyMs = null, l2Norm = null,
                    cosineVsCpu = null, cosineVsReference = null, speedVsCpu = null, pssDeltaMb = null,
                    note = "$stalled stalled earlier in this process; force-stop the app and run this backend alone",
                )
                results += skipped
                journal?.log("$name skipped")
                journal?.saveReport(snapshot("${results.size} of ${stages.size} backends listed"), env)
                onEvent(ProbeEvent.StageFinished(index, skipped))
                continue
            }
            // With a baseline model, the CPU stage runs that file instead of the model under test.
            val stageFile = if (stage == Stage.CPU && pf.baselineFile != null) pf.baselineFile else modelFile
            val stageSha = if (stageFile == pf.baselineFile) pf.baselineSha256.orEmpty() else pf.sha256
            // LLM mode: prompts that finished, kept even when a later one stalls or throws.
            val finished = CopyOnWriteArrayList<Verdict.LlmRun>()
            journal?.log("stage ${index + 1}/${stages.size} started: $name")
            onEvent(ProbeEvent.StageStarted(index, name))
            Log.i("TruthProbe", "stage ${index + 1}/${stages.size} started: $name")
            val pssBefore = currentPssKb()
            val result = try {
                if (isLlm) {
                    val outcome = measureLlm(stageFile, stageSha, stage, journal) { run ->
                        finished += run
                        journal?.saveTexts(name, finished)
                    }
                    val (initMs, runs) = outcome.value
                    val pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0
                    var verdict = Verdict.judgeLlm(name, stage, initMs, runs, pssDeltaMb, llmBaseline)
                    outcome.cleanupStall?.let { stall ->
                        stalled = name
                        verdict = verdict.copy(
                            note = listOf(verdict.note, "${stall.message} after all prompts finished")
                                .filter { it.isNotEmpty() }.joinToString("; "),
                        )
                        journal?.log("$name: ${stall.message}")
                    }
                    if (stage == Stage.CPU && runs.any { Verdict.degenerateReason(it) == null }) llmBaseline = runs
                    texts[name] = runs
                    results += verdict
                    journal?.log("$name finished: ${verdict.status}")
                    journal?.saveReport(snapshot("${results.size} of ${stages.size} backends listed"), env)
                    onEvent(ProbeEvent.StageFinished(index, verdict))
                    continue
                }
                val measured = if (pf.isLiteRtLm) measureLiteRtLm(stageFile, stageSha, stage) else {
                    val spec = if (stageFile == modelFile) pf.spec!! else prepared.baselineSpec!!
                    measureTflite(stageFile, spec, prepared.samples, stage)
                }
                val pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0
                val verdict = if (pf.kind == ProbeKind.CLASSIFIER) {
                    // The classifier's scores are the first compared output of each sample.
                    Verdict.judgeClassifier(
                        name, stage, measured.initMs, measured.p50Ms, measured.outputs.map { it[0] }, pssDeltaMb,
                        baseline?.outputs?.map { it[0] }, baseline?.p50Ms,
                        prepared.reference?.map { it[0] }?.takeIf { r -> r.all { it != null } }?.map { it!! },
                        prepared.labels,
                    )
                } else {
                    Verdict.judge(
                        name, stage, measured.initMs, measured.p50Ms, measured.outputs, pssDeltaMb,
                        baseline?.outputs, baseline?.p50Ms, prepared.reference,
                    )
                }
                if (stage == Stage.CPU && Verdict.isHealthy(measured.outputs)) baseline = Baseline(measured.outputs, measured.p50Ms)
                outputs[name] = packOutputs(pf, measured.outputs)
                verdict
            } catch (failure: Throwable) {
                // RunFailure marks an exception after the backend was created; anything else failed in setup.
                val t = if (failure is RunFailure) failure.cause ?: failure else failure
                Log.w("TruthProbe", "$name failed", t)
                journal?.log("$name failed: ${t::class.java.simpleName}: ${t.message}")
                if (t is StallException) stalled = name
                if (finished.isNotEmpty()) texts[name] = finished.toList()
                ProbeBackendResult(
                    backendName = name,
                    status = when {
                        t is StallException -> ProbeStatus.TIMED_OUT
                        failure is RunFailure -> ProbeStatus.RUN_FAILED
                        else -> ProbeStatus.INIT_FAILED
                    },
                    initMs = null, p50LatencyMs = null, l2Norm = null, cosineVsCpu = null,
                    cosineVsReference = null, speedVsCpu = null,
                    pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0,
                    // Keep the whole message: the useful part of a native error is often at the end.
                    note = listOfNotNull(t::class.java.simpleName, t.message?.replace(Regex("\\s+"), " ")?.take(600))
                        .joinToString(": ") + if (isLlm) " (${finished.size} of ${llmPrompts().size} prompts finished)" else "",
                )
            }
            results += result
            journal?.log("$name finished: ${result.status}")
            journal?.saveReport(snapshot("${results.size} of ${stages.size} backends listed"), env)
            onEvent(ProbeEvent.StageFinished(index, result))
        }
        snapshot(null)
    }

    private fun stageName(stage: Stage, liteRtLm: Boolean, hasBaseline: Boolean, llm: Boolean = false): String =
        stage.label(config.threads, liteRtLm, llm) + if (hasBaseline && stage == Stage.CPU) " · baseline file" else ""

    /** GPU FP32 exists for .tflite (GpuOptions) and for LLMs (activation type), not for EmbeddingEngine. */
    private fun stagesFor(liteRtLm: Boolean, llm: Boolean = false): List<Stage> =
        Stage.entries.filter { (it == Stage.CPU || it in config.stages) && !(liteRtLm && !llm && it.tfliteOnly) }

    private fun llmPrompts(): List<Verdict.LlmPrompt> =
        if (config.text != DEFAULT_PROBE_TEXT) listOf(Verdict.LlmPrompt(config.text, "", null)) else Verdict.BUILTIN_PROMPTS

    // ── Preflight: model signature, output types, .npz inputs and reference ──

    private fun prepare(modelFile: File, inputsNpz: File?, referenceNpz: File?, baselineModel: File?): Prepared {
        val problems = mutableListOf<String>()
        val warnings = mutableListOf<String>()
        val notes = mutableListOf<String>()
        val isLiteRtLm = modelFile.name.endsWith(".litertlm", ignoreCase = true)
        val isLlm = isLiteRtLm && config.kind == ProbeKind.LLM
        val stageNames = stagesFor(isLiteRtLm, isLlm).map { stageName(it, isLiteRtLm, baselineModel != null, isLlm) }
        var baselineSpec: ModelSpec? = null
        var labels: IntArray? = null
        // Class scores only make sense for a .tflite output; .litertlm embeds text.
        val kind = when {
            isLlm -> ProbeKind.LLM
            isLiteRtLm -> ProbeKind.EMBEDDING
            config.kind == ProbeKind.LLM -> ProbeKind.EMBEDDING
            else -> config.kind
        }

        fun result(spec: ModelSpec?, samples: List<Map<String, InputValue>>, source: String, refSource: String?,
                   reference: List<List<FloatArray?>>?) = Prepared(
            Preflight(modelFile, isLiteRtLm, modelFile.length(), sha256(modelFile), spec, samples.size.coerceAtLeast(1),
                source, refSource, baselineModel, baselineModel?.takeIf { it.isFile }?.let(::sha256),
                stageNames, problems.toList(), warnings.toList(), notes.toList(), kind),
            baselineSpec, samples, reference, labels,
        )

        if (!modelFile.isFile) {
            problems += "Model file not found: ${modelFile.path}"
            return Prepared(
                Preflight(modelFile, isLiteRtLm, 0, "", null, 0, "-", null, baselineModel, null, stageNames, problems, warnings),
                null, emptyList(), null,
            )
        }

        if (baselineModel != null) {
            when {
                !baselineModel.isFile -> problems += "Baseline model not found: ${baselineModel.path}"
                baselineModel.name.endsWith(".litertlm", ignoreCase = true) != isLiteRtLm ->
                    problems += "The baseline model must have the same format as the model (.tflite or .litertlm)."
                else -> notes += "The CPU stage runs the baseline model ${baselineModel.name}; " +
                    "GPU and NPU run ${modelFile.name}. Use this when the model itself cannot run on CPU."
            }
        }

        if (isLiteRtLm) {
            if (isLlm) {
                if (inputsNpz != null || referenceNpz != null) warnings += ".npz inputs and references are not used in LLM mode."
                val prompts = llmPrompts()
                notes += "LLM mode: greedy decoding (top-k 1, temperature 0), up to $LLM_MAX_OUTPUT_TOKENS tokens per prompt. " +
                    "Answers are judged by a simple check per built-in prompt, not by matching CPU text: other " +
                    "backends usually word the answer differently after a few tokens. Speed comes from LiteRT-LM's benchmark info."
                notes += "GPU FP32 sets the LLM's activation type to FLOAT32; the default lets LiteRT-LM choose (usually FP16 on GPU)."
                return result(null, listOf(emptyMap()), "${prompts.size} prompt${if (prompts.size == 1) "" else "s"}", null, null)
            }
            if (config.kind == ProbeKind.CLASSIFIER) {
                warnings += "Classifier mode applies to .tflite models only; this .litertlm run compares embeddings."
            }
            if (inputsNpz != null || referenceNpz != null) {
                warnings += ".npz inputs and references apply to .tflite models only; this .litertlm run embeds the probe text."
            }
            notes += "LiteRT-LM embeds the text itself: the GPU FP32 stage is not available for .litertlm."
            return result(null, listOf(emptyMap()), "text \"${config.text.take(60)}\"", null, null)
        }

        val spec = try {
            inspect(modelFile, warnings)
        } catch (t: Throwable) {
            problems += "Cannot read the model: ${t::class.java.simpleName}: ${t.message}"
            return result(null, emptyList(), "-", null, null)
        }

        // The baseline .tflite must take the same inputs and give the same float outputs.
        if (baselineModel != null && baselineModel.isFile && problems.isEmpty()) {
            val b = try {
                inspect(baselineModel, mutableListOf())
            } catch (t: Throwable) {
                problems += "Cannot read the baseline model: ${t::class.java.simpleName}: ${t.message}"
                null
            }
            if (b != null) {
                fun ins(m: ModelSpec) = m.inputs.map { "${it.name} ${it.dataType} ${it.shapeText}" }
                fun outs(m: ModelSpec) = m.comparedOutputs.map { "${it.name} ${it.shapeText}" }
                if (ins(b) != ins(spec)) problems += "Baseline model inputs ${ins(b)} differ from the model's ${ins(spec)}."
                if (outs(b) != outs(spec)) problems += "Baseline model float outputs ${outs(b)} differ from the model's ${outs(spec)}."
                baselineSpec = b
            }
        }

        // Output type check: precision checks need float values, or quantized values that can be dequantized.
        if (spec.comparedOutputs.isEmpty()) {
            problems += "No FLOAT32 or quantized INT8/UINT8 output (" +
                spec.outputs.joinToString { "${it.name} ${it.dataType} ${it.shapeText}" } +
                "). Zero/NaN/cosine checks need float values: export the model with float or quantized outputs."
        }
        spec.outputs.filter { !it.isCompared }.forEach {
            warnings += "Output '${it.name}' is ${it.dataType} ${it.shapeText} without quantization: not compared."
        }
        spec.outputs.filter { it.isQuantized }.forEach {
            notes += "Output '${it.name}' is ${it.typeText}: dequantized to float before comparing."
        }
        val first = spec.comparedOutputs.firstOrNull()
        if (kind == ProbeKind.CLASSIFIER && first != null) {
            if (first.numElements < 2) problems += "Classifier mode needs a score per class, but '${first.name}' has ${first.numElements} value."
            notes += "Classifier mode compares '${first.name}' ${first.shapeText} as class scores: top-1, top-5 and KL " +
                "on softmax probabilities (used as-is when they already sum to 1)."
            if (spec.comparedOutputs.size > 1) notes += "Only the first compared output is treated as class scores."
        }
        if (kind == ProbeKind.EMBEDDING && first != null && first.shape.lastOrNull() in setOf(1000, 1001)) {
            notes += "'${first.name}' ${first.shapeText} looks like ImageNet class scores: Classifier mode " +
                "(--es kind classifier) checks top-1 flips that cosine can miss."
        }
        val supportedInputs = setOf(DataType.FLOAT32, DataType.INT32, DataType.INT64, DataType.INT8, DataType.UINT8, DataType.BOOL)
        spec.inputs.filter { it.dataType !in supportedInputs }.forEach {
            problems += "Input '${it.name}' has type ${it.dataType}, which this probe cannot fill."
        }
        spec.inputs.filter { it.shape.any { d -> d <= 0 } }.forEach {
            problems += "Input '${it.name}' has dynamic shape ${it.shapeText}, which this probe cannot allocate."
        }
        if (problems.isNotEmpty()) return result(spec, emptyList(), "-", null, null)

        // Inputs
        val samples: List<Map<String, InputValue>>
        val inputSource: String
        if (inputsNpz == null) {
            samples = listOf(syntheticInputs(spec))
            inputSource = "synthetic (seed $DETERMINISTIC_SEED)"
            if (referenceNpz != null) problems += "A reference .npz needs the inputs .npz it was produced from."
        } else {
            val arrays = try {
                Npz.read(inputsNpz)
            } catch (t: Throwable) {
                problems += "Cannot read ${inputsNpz.name}: ${t.message}"
                return result(spec, emptyList(), inputsNpz.name, null, null)
            }
            val matched = spec.inputs.associateWith { info -> matchArray(arrays, info, spec.inputs.size) }
            matched.filterValues { it == null }.keys.forEach {
                problems += "${inputsNpz.name} has no array for input '${it.name}' (keys: ${arrays.keys.joinToString()})."
            }
            val used = matched.values.filterNotNull().map { it.name }.toSet()
            (arrays.keys - used).forEach { warnings += "${inputsNpz.name}: array '$it' is not a model input and was ignored." }

            val counts = mutableSetOf<Int>()
            for ((info, arr) in matched) {
                if (arr == null) continue
                if (arr.size == 0 || arr.size % info.numElements != 0) {
                    problems += "'${arr.name}' ${arr.shapeText} does not fit input '${info.name}' ${info.shapeText} " +
                        "(need ${info.numElements} values per sample)."
                } else {
                    counts += arr.size / info.numElements
                }
                if (arr.isFloat && info.dataType != DataType.FLOAT32) {
                    problems += "'${arr.name}' is ${arr.dtype} but input '${info.name}' is ${info.dataType}."
                }
            }
            if (counts.size > 1) problems += "Input arrays have different sample counts: ${counts.sorted().joinToString()}."
            if (problems.isNotEmpty()) return result(spec, emptyList(), inputsNpz.name, null, null)

            val n = counts.firstOrNull() ?: 1
            samples = List(n) { s ->
                spec.inputs.associate { info -> info.name to toInputValue(matched.getValue(info)!!, info, s) }
            }
            inputSource = "${inputsNpz.name} ($n sample${if (n == 1) "" else "s"})"
        }

        // Reference
        var reference: List<List<FloatArray?>>? = null
        var referenceSource: String? = null
        if (referenceNpz != null && problems.isEmpty()) {
            val arrays = try {
                Npz.read(referenceNpz)
            } catch (t: Throwable) {
                problems += "Cannot read ${referenceNpz.name}: ${t.message}"
                null
            }
            if (arrays != null) {
                val n = samples.size
                val compared = spec.comparedOutputs
                val perOutput = compared.mapIndexed { o, info ->
                    val arr = matchArray(arrays, info, compared.size)
                    when {
                        // Classifier mode: an integer array with one value per sample is a list of class labels.
                        kind == ProbeKind.CLASSIFIER && o == 0 && arr != null && !arr.isFloat && arr.size == n -> {
                            labels = arr.toIntArray(0, n)
                            null
                        }
                        arr == null -> {
                            warnings += "${referenceNpz.name} has no array for output '${info.name}': not checked against the reference."
                            null
                        }
                        arr.size != n * info.numElements -> {
                            problems += "'${arr.name}' ${arr.shapeText} does not match output '${info.name}' " +
                                "${info.shapeText} x $n sample${if (n == 1) "" else "s"}."
                            null
                        }
                        else -> arr
                    }
                }
                if (perOutput.all { it == null } && labels == null && problems.isEmpty()) {
                    problems += "${referenceNpz.name} matches none of the outputs (keys: ${arrays.keys.joinToString()})."
                }
                if (perOutput.any { it != null }) {
                    reference = List(n) { s ->
                        compared.mapIndexed { o, info -> perOutput[o]?.toFloatArray(s * info.numElements, info.numElements) }
                    }
                }
                referenceSource = if (labels != null) "${referenceNpz.name} (class labels)" else referenceNpz.name
            }
        }
        return result(spec, samples, inputSource, referenceSource, reference)
    }

    /** Exact key match on the signature name, then the tensor name; a lone array on both sides matches anything. */
    private fun matchArray(arrays: Map<String, NpyArray>, info: TensorInfo, slotCount: Int): NpyArray? =
        arrays[info.name] ?: arrays[info.tensorName] ?: if (arrays.size == 1 && slotCount == 1) arrays.values.first() else null

    private fun toInputValue(arr: NpyArray, info: TensorInfo, sample: Int): InputValue {
        val from = sample * info.numElements
        val n = info.numElements
        return when (info.dataType) {
            DataType.INT32 -> InputValue.Int32(arr.toIntArray(from, n))
            DataType.INT64 -> InputValue.Int64(arr.toLongArray(from, n))
            DataType.INT8, DataType.UINT8 -> InputValue.Int8(arr.toByteArray(from, n))
            DataType.BOOL -> InputValue.Bool(arr.toBooleanArray(from, n))
            else -> InputValue.Float32(arr.toFloatArray(from, n))
        }
    }

    private fun tensorInfo(name: String, t: org.tensorflow.lite.Tensor): TensorInfo {
        val q = runCatching { t.quantizationParams() }.getOrNull()
        return TensorInfo(name, t.name(), t.dataType(), t.shape(), q?.scale ?: 0f, q?.zeroPoint ?: 0)
    }

    private fun inspect(modelFile: File, warnings: MutableList<String>): ModelSpec {
        val itp = Interpreter(modelFile)
        try {
            val keys = itp.signatureKeys
            if (keys.isNotEmpty()) {
                val key = keys[0]
                if (keys.size > 1) warnings += "The model has ${keys.size} signatures (${keys.joinToString()}); using '$key'."
                val inputs = itp.getSignatureInputs(key).map { n ->
                    val t = itp.getInputTensorFromSignature(n, key)
                    tensorInfo(n, t)
                }
                val outputs = itp.getSignatureOutputs(key).map { n ->
                    val t = itp.getOutputTensorFromSignature(n, key)
                    tensorInfo(n, t)
                }
                return ModelSpec(key, inputs, outputs)
            }
            warnings += "The model has no signature: inputs and outputs are matched by index."
            val inputs = List(itp.inputTensorCount) { i ->
                itp.getInputTensor(i).let { tensorInfo(it.name(), it) }
            }
            val outputs = List(itp.outputTensorCount) { i ->
                itp.getOutputTensor(i).let { tensorInfo(it.name(), it) }
            }
            return ModelSpec(null, inputs, outputs)
        } finally {
            // Close before any CompiledModel is created: both loaded at once spiked PSS to +366 MB (Frame 02).
            itp.close()
        }
    }

    /**
     * Integer inputs get token IDs in [1, 500); an input whose name contains "mask" gets all 1s.
     * Converters sometimes rename inputs to `serving_default_args_N`; then a mask cannot be recognised.
     */
    private fun syntheticInputs(spec: ModelSpec): Map<String, InputValue> {
        val rng = Random(DETERMINISTIC_SEED)
        return spec.inputs.associate { info ->
            val n = info.numElements
            val mask = info.name.contains("mask", ignoreCase = true) || info.tensorName.contains("mask", ignoreCase = true)
            info.name to when (info.dataType) {
                DataType.INT32 -> InputValue.Int32(IntArray(n) { if (mask) 1 else rng.nextInt(1, 500) })
                DataType.INT64 -> InputValue.Int64(LongArray(n) { if (mask) 1L else rng.nextLong(1, 500) })
                DataType.INT8, DataType.UINT8 -> InputValue.Int8(ByteArray(n) { if (mask) 1 else rng.nextInt(0, 100).toByte() })
                DataType.BOOL -> InputValue.Bool(BooleanArray(n) { true })
                else -> InputValue.Float32(FloatArray(n) { if (mask) 1f else rng.nextFloat() - 0.5f })
            }
        }
    }

    // ── Measurement ──

    private class RunFailure(cause: Throwable) : Exception(cause)

    private inline fun <T> runPhase(block: () -> T): T = try {
        block()
    } catch (t: Throwable) {
        throw RunFailure(t)
    }

    private class Measured(val initMs: Double, val p50Ms: Double, val outputs: List<List<FloatArray>>)

    private fun options(stage: Stage): CompiledModel.Options = when (stage) {
        Stage.CPU -> CompiledModel.Options(Accelerator.CPU).apply {
            cpuOptions = CompiledModel.CpuOptions(config.threads, null, null)
        }
        // A single accelerator each: no automatic CPU fallback is configured.
        Stage.GPU_DEFAULT -> CompiledModel.Options(Accelerator.GPU)
        Stage.GPU_FP32 -> CompiledModel.Options(Accelerator.GPU).apply {
            gpuOptions = CompiledModel.GpuOptions(precision = CompiledModel.GpuOptions.Precision.FP32)
        }
        Stage.NPU -> CompiledModel.Options(Accelerator.NPU)
    }

    private fun measureTflite(file: File, spec: ModelSpec, samples: List<Map<String, InputValue>>, stage: Stage): Measured {
        val key = spec.signatureKey
        val t0 = System.nanoTime()
        val model = CompiledModel.create(file.absolutePath, options(stage))
        val buffers = mutableListOf<TensorBuffer>()
        try {
            val inBufs: List<TensorBuffer>
            val outBufs: List<TensorBuffer>
            val runOnce: () -> Unit
            if (key != null) {
                // Bind by signature name so the input order never has to match the Interpreter's tensor order.
                inBufs = spec.inputs.map { model.createInputBuffer(it.name, key) }
                outBufs = spec.outputs.map { model.createOutputBuffer(it.name, key) }
                val inMap = spec.inputs.map { it.name }.zip(inBufs).toMap()
                val outMap = spec.outputs.map { it.name }.zip(outBufs).toMap()
                runOnce = { model.run(inMap, outMap, key) }
            } else {
                inBufs = model.createInputBuffers()
                outBufs = model.createOutputBuffers()
                runOnce = { model.run(inBufs, outBufs) }
            }
            buffers += inBufs
            buffers += outBufs
            val initMs = (System.nanoTime() - t0) / 1e6
            return runPhase { measureCompiled(initMs, spec, samples, inBufs, outBufs, runOnce) }
        } finally {
            buffers.forEach { runCatching { it.close() } }
            runCatching { model.close() }
        }
    }

    private fun measureCompiled(
        initMs: Double,
        spec: ModelSpec,
        samples: List<Map<String, InputValue>>,
        inBufs: List<TensorBuffer>,
        outBufs: List<TensorBuffer>,
        runOnce: () -> Unit,
    ): Measured {
        run {
            val comparedIdx = spec.outputs.indices.filter { spec.outputs[it].isCompared }
            fun write(sample: Map<String, InputValue>) = spec.inputs.forEachIndexed { i, info ->
                when (val v = sample.getValue(info.name)) {
                    is InputValue.Int32 -> inBufs[i].writeInt(v.data)
                    is InputValue.Int64 -> inBufs[i].writeLong(v.data)
                    is InputValue.Int8 -> inBufs[i].writeInt8(v.data)
                    is InputValue.Bool -> inBufs[i].writeBoolean(v.data)
                    is InputValue.Float32 -> inBufs[i].writeFloat(v.data)
                }
            }
            // readFloat() maps the output buffer, which also waits for an asynchronous (OpenCL) run to finish.
            fun read(): List<FloatArray> = comparedIdx.map { i ->
                val info = spec.outputs[i]
                if (info.isFloat) outBufs[i].readFloat()
                else Verdict.dequantize(outBufs[i].readInt8(), info.scale, info.zeroPoint, unsigned = info.dataType == DataType.UINT8)
            }

            repeat(config.warmupRuns) {
                write(samples[0]); runOnce(); read()
            }
            val outputs = samples.map { s -> write(s); runOnce(); read() }
            val runs = maxOf(config.measureRuns, samples.size)
            val latencies = DoubleArray(runs) { i ->
                write(samples[i % samples.size])
                val r0 = System.nanoTime()
                runOnce()
                read()
                (System.nanoTime() - r0) / 1e6
            }
            return Measured(initMs, Verdict.median(latencies), outputs)
        }
    }

    private fun stageCacheDir(mode: String, modelSha256: String, stage: Stage): File {
        val dir = File(cacheDir, compileCachePath(mode, BuildConfig.LITERTLM_VERSION, modelSha256, stage, config.gpuIrModel))
        if (config.freshCache) dir.deleteRecursively()
        return dir.apply { mkdirs() }
    }

    /**
     * One engine per backend; each prompt gets a fresh conversation so earlier answers do not leak in.
     * Native calls run under a [Watchdog]; [onRun] receives each measured prompt as soon as it is complete.
     */
    @OptIn(ExperimentalApi::class)
    private fun measureLlm(
        file: File,
        modelSha256: String,
        stage: Stage,
        journal: RunJournal?,
        onRun: (Verdict.LlmRun) -> Unit,
    ): Watchdog.Outcome<Pair<Double, List<Verdict.LlmRun>>> {
        val watchdog = Watchdog(onPhase = {
            Log.i("TruthProbe", "$stage phase: $it")
            journal?.log("$stage phase: $it")
        })
        return watchdog.run {
            val gpu = stage == Stage.GPU_DEFAULT || stage == Stage.GPU_FP32
            // Both flags are process-wide: set them for every engine so one run's choice cannot leak into the next.
            ExperimentalFlags.enableBenchmark = config.benchmark
            ExperimentalFlags.gpuUseIrModel = if (gpu) config.gpuIrModel else null
            val backend = when (stage) {
                Stage.CPU -> Backend.CPU()
                Stage.GPU_DEFAULT, Stage.GPU_FP32 -> Backend.GPU()
                Stage.NPU -> Backend.NPU(nativeLibraryDir = nativeLibraryDir)
            }
            val cache = stageCacheDir("llm", modelSha256, stage)
            journal?.log(
                "$stage engine config: cacheDir ${cache.path} (${cache.list()?.size ?: 0} files), " +
                    "gpuUseIrModel ${ExperimentalFlags.gpuUseIrModel}, benchmark ${config.benchmark}",
            )
            enter("engine init", config.initTimeoutS * 1000L)
            val t0 = System.nanoTime()
            val engine = Engine(
                EngineConfig(
                    modelPath = file.absolutePath,
                    backend = backend,
                    cacheDir = cache.absolutePath,
                    // Prompts are short and answers capped; a small KV cache keeps memory down on 8-12 GB phones.
                    maxNumTokens = 1024,
                    activationDataType = if (stage == Stage.GPU_FP32) ActivationDataType.FLOAT32 else null,
                ),
            )
            try {
                engine.initialize()
                val initMs = (System.nanoTime() - t0) / 1e6
                Log.i("TruthProbe", "LLM engine ready on $stage in ${initMs.toInt()} ms")
                journal?.log("$stage engine ready in ${initMs.toInt()} ms")
                runPhase {
                    val prompts = llmPrompts()
                    repeat(config.warmupRuns) { generate(engine, prompts[0].text, 8, "warm-up ${it + 1}", journal) {} }
                    val runs = prompts.mapIndexed { i, p ->
                        val label = "prompt ${i + 1}/${prompts.size}"
                        generate(engine, p.text, LLM_MAX_OUTPUT_TOKENS, label, journal) { run ->
                            Log.i(
                                "TruthProbe",
                                "LLM $stage $label: ${run.chunks.size} chunks, " +
                                    "ttft ${Report.fmt(run.ttftMs, 0)} ms, decode ${Report.fmt(run.decodeTps)} tok/s",
                            )
                            if (!abandoned) onRun(run.copy(check = p.check))
                        }.copy(check = p.check)
                    }
                    (initMs to runs).also { publish(it) }
                }
            } finally {
                // An abandoned engine is left alone: closing it could block or touch a call that is still running.
                if (!abandoned) {
                    enter("engine close", config.generationTimeoutS * 1000L)
                    runCatching { engine.close() }
                }
            }
        }
    }

    /** One greedy reply. [onComplete] gets the run before the conversation is closed. */
    @OptIn(ExperimentalApi::class)
    private fun Watchdog.Scope<*>.generate(
        engine: Engine,
        prompt: String,
        maxTokens: Int,
        label: String,
        journal: RunJournal?,
        onComplete: (Verdict.LlmRun) -> Unit,
    ): Verdict.LlmRun {
        val stepMs = config.generationTimeoutS * 1000L
        enter("$label: create conversation", stepMs)
        val conversation = engine.createConversation(
            ConversationConfig(samplerConfig = SamplerConfig(1, 1.0, 0.0, 0), maxOutputToken = maxTokens),
        )
        try {
            val chunks = Collections.synchronizedList(mutableListOf<String>())
            val answer = StringBuffer()
            val done = CountDownLatch(1)
            var error: Throwable? = null
            var firstMs = Double.NaN
            // Started before the send call, so a call that never returns is caught too.
            enter("$label: waiting for first token", config.firstTokenTimeoutS * 1000L)
            val t0 = System.nanoTime()
            conversation.sendMessageAsync(prompt, object : MessageCallback {
                override fun onMessage(message: Message) {
                    if (firstMs.isNaN()) {
                        firstMs = (System.nanoTime() - t0) / 1e6
                        advance("$label: generating", stepMs)
                    }
                    val content = message.contents.toString()
                    val channels = message.channels.values.joinToString("")
                    // The first callbacks as received, before any joining, to tell a recording bug from model output.
                    if (chunks.size < LOGGED_CALLBACKS) {
                        journal?.log("$label callback ${chunks.size + 1}: content '${content.take(80)}' channels '${channels.take(80)}'")
                    }
                    // Keep channels in chunks so degenerate loops or diffs there remain visible,
                    // while answer checks inspect only the final response contents.
                    answer.append(content)
                    chunks += content + channels
                }
                override fun onDone() = done.countDown()
                override fun onError(throwable: Throwable) {
                    error = throwable
                    done.countDown()
                }
            })
            // No timeout here: the watchdog gives up on this thread if the reply never ends.
            done.await()
            error?.let { throw it }
            val totalMs = (System.nanoTime() - t0) / 1e6
            enter("$label: benchmark info", stepMs)
            val bench = if (config.benchmark) runCatching { conversation.getBenchmarkInfo() }.getOrNull() else null
            // Speeds come from the benchmark only: callbacks are not tokens, so they give no comparable rate.
            val run = Verdict.LlmRun(
                prompt = prompt,
                chunks = chunks.toList(),
                ttftMs = bench?.timeToFirstTokenInSecond?.times(1000) ?: Double.NaN,
                prefillTps = bench?.lastPrefillTokensPerSecond ?: Double.NaN,
                decodeTps = bench?.lastDecodeTokensPerSecond ?: Double.NaN,
                decodeTokens = bench?.lastDecodeTokenCount,
                answerText = answer.toString(),
                firstCallbackMs = firstMs,
                totalMs = totalMs,
            )
            onComplete(run)
            return run
        } finally {
            if (!abandoned) {
                enter("$label: close conversation", stepMs)
                runCatching { conversation.close() }
            }
        }
    }

    private fun measureLiteRtLm(modelFile: File, modelSha256: String, stage: Stage): Measured {
        val backend = when (stage) {
            Stage.CPU -> Backend.CPU()
            Stage.GPU_DEFAULT -> Backend.GPU()
            Stage.NPU -> Backend.NPU(nativeLibraryDir = nativeLibraryDir)
            Stage.GPU_FP32 -> error("GPU FP32 is not available for .litertlm")
        }
        val t0 = System.nanoTime()
        val engine = EmbeddingEngine(
            EmbeddingEngineConfig(
                modelPath = modelFile.absolutePath,
                backend = backend,
                visionBackend = backend,
                cacheDir = stageCacheDir("embedding", modelSha256, stage).absolutePath,
                // No maxInputLength: the engine picks from the model's own signatures. A fixed 256
                // fails on models whose longest text signature is shorter (e.g. 128).
            ),
        ).apply { initialize() }
        try {
            val initMs = (System.nanoTime() - t0) / 1e6
            return runPhase {
                val input = listOf(InputData.Text(config.text))
                repeat(config.warmupRuns) { engine.computeEmbedding(input) }
                lateinit var vector: FloatArray
                val latencies = DoubleArray(config.measureRuns) {
                    val r0 = System.nanoTime()
                    vector = engine.computeEmbedding(input).embedding
                    (System.nanoTime() - r0) / 1e6
                }
                Measured(initMs, Verdict.median(latencies), listOf(listOf(vector)))
            }
        } finally {
            runCatching { engine.close() }
        }
    }

    private fun packOutputs(pf: Preflight, outputs: List<List<FloatArray>>): Map<String, Pair<IntArray, FloatArray>> {
        val names = pf.spec?.comparedOutputs ?: listOf(TensorInfo("embedding", "embedding", DataType.FLOAT32, intArrayOf(outputs[0][0].size)))
        val n = outputs.size
        return names.mapIndexed { o, info ->
            val shape = if (n == 1) info.shape else intArrayOf(n) + info.shape
            val per = outputs[0][o].size
            val data = FloatArray(n * per)
            outputs.forEachIndexed { s, outs -> outs[o].copyInto(data, s * per) }
            info.name to (shape to data)
        }.toMap()
    }

    // ── Math & memory ──

    private fun currentPssKb(): Int = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }.totalPss

    private fun sha256(file: File): String {
        val cacheKey = "${file.absolutePath}|${file.length()}|${file.lastModified()}"
        shaCache[cacheKey]?.let { return it }
        return computeSha256(file).also { shaCache[cacheKey] = it }
    }

    private fun computeSha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { String.format(Locale.US, "%02x", it) }
    }
}
