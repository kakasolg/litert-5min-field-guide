package io.github.kakasolg.truthprobe

import android.os.Debug
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.InputData
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

enum class Severity { OK, WARN, BAD, FAIL }

enum class ProbeStatus(val severity: Severity, val meaning: String) {
    BASE(Severity.OK, "Healthy CPU baseline. Later backends are compared with it."),
    PASS(Severity.OK, "Output matches CPU and runs faster than CPU."),
    SLOWER_THAN_CPU(Severity.WARN, "Output is correct, but slower than the CPU baseline."),
    CPU_FALLBACK_SUSPECTED(Severity.WARN, "The NPU request finished, but the output is identical to CPU: it most likely ran on CPU."),
    NO_BASELINE(Severity.WARN, "The CPU baseline failed or was unhealthy, so there is nothing to compare against."),
    NAN_INF(Severity.BAD, "Output contains NaN or Inf, and no error was raised."),
    SILENT_ZERO(Severity.BAD, "Output is all zeros (L2 < 1e-4), and no error was raised."),
    COSINE_DRIFT(Severity.BAD, "Output differs from CPU (cosine < 0.99, or a different size)."),
    REFERENCE_MISMATCH(Severity.BAD, "Output differs from the reference .npz (cosine < 0.99)."),
    INIT_FAILED(Severity.FAIL, "The backend could not be created: it threw an exception during setup."),
    RUN_FAILED(Severity.FAIL, "The backend was created, but running the model threw an exception."),
}

enum class Stage(val tfliteOnly: Boolean = false) {
    CPU, GPU_DEFAULT, GPU_FP32(tfliteOnly = true), NPU;

    fun label(threads: Int, liteRtLm: Boolean): String = when (this) {
        CPU -> if (liteRtLm) "CPU (EmbeddingEngine)" else "CPU (${threads}T)"
        GPU_DEFAULT -> if (liteRtLm) "GPU (EmbeddingEngine)" else "GPU (Default/FP16)"
        GPU_FP32 -> "GPU (FP32 Enforced)"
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
)

const val DEFAULT_PROBE_TEXT = "LiteRT truth probe deterministic verification text."

data class TensorInfo(val name: String, val tensorName: String, val dataType: DataType, val shape: IntArray) {
    val numElements: Int get() = shape.fold(1) { acc, d -> acc * d }
    val shapeText: String get() = shape.joinToString(prefix = "[", postfix = "]")
    val isFloat: Boolean get() = dataType == DataType.FLOAT32
}

data class ModelSpec(val signatureKey: String?, val inputs: List<TensorInfo>, val outputs: List<TensorInfo>) {
    val comparedOutputs: List<TensorInfo> get() = outputs.filter { it.isFloat }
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
)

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
        const val MIN_NORM = 1e-4
        const val MIN_COSINE = 0.99
        private const val CPU_MATCH_MAX_ABS_DIFF = 1e-6
        private const val DETERMINISTIC_SEED = 42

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
        onEvent: suspend (ProbeEvent) -> Unit = {},
    ): TruthProbeReport = withContext(Dispatchers.Default) {
        val prepared = prepare(modelFile, inputsNpz, referenceNpz, baselineModel)
        val pf = prepared.preflight
        if (!pf.canRun) throw ProbeAbortedException(pf.problems)

        val stages = stagesFor(pf.isLiteRtLm)
        var baseline: Baseline? = null
        val results = mutableListOf<ProbeBackendResult>()
        val outputs = linkedMapOf<String, Map<String, Pair<IntArray, FloatArray>>>()

        for ((index, stage) in stages.withIndex()) {
            val name = stageName(stage, pf.isLiteRtLm, pf.baselineFile != null)
            // With a baseline model, the CPU stage runs that file instead of the model under test.
            val stageFile = if (stage == Stage.CPU && pf.baselineFile != null) pf.baselineFile else modelFile
            onEvent(ProbeEvent.StageStarted(index, name))
            val pssBefore = currentPssKb()
            val result = try {
                val measured = if (pf.isLiteRtLm) measureLiteRtLm(stageFile, stage) else {
                    val spec = if (stageFile == modelFile) pf.spec!! else prepared.baselineSpec!!
                    measureTflite(stageFile, spec, prepared.samples, stage)
                }
                val pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0
                val verdict = evaluate(name, stage, measured, pssDeltaMb, baseline, prepared.reference)
                if (stage == Stage.CPU && isHealthy(measured.outputs)) baseline = Baseline(measured.outputs, measured.p50Ms)
                outputs[name] = packOutputs(pf, measured.outputs)
                verdict
            } catch (failure: Throwable) {
                // RunFailure marks an exception after the backend was created; anything else failed in setup.
                val t = if (failure is RunFailure) failure.cause ?: failure else failure
                Log.w("TruthProbe", "$name failed", t)
                ProbeBackendResult(
                    backendName = name,
                    status = if (failure is RunFailure) ProbeStatus.RUN_FAILED else ProbeStatus.INIT_FAILED,
                    initMs = null, p50LatencyMs = null, l2Norm = null, cosineVsCpu = null,
                    cosineVsReference = null, speedVsCpu = null,
                    pssDeltaMb = (currentPssKb() - pssBefore) / 1024.0,
                    // Keep the whole message: the useful part of a native error is often at the end.
                    note = listOfNotNull(t::class.java.simpleName, t.message?.replace(Regex("\\s+"), " ")?.take(600))
                        .joinToString(": "),
                )
            }
            results += result
            onEvent(ProbeEvent.StageFinished(index, result))
        }
        TruthProbeReport(device, pf, config, results, outputs)
    }

    private fun stageName(stage: Stage, liteRtLm: Boolean, hasBaseline: Boolean): String =
        stage.label(config.threads, liteRtLm) + if (hasBaseline && stage == Stage.CPU) " · baseline file" else ""

    private fun stagesFor(liteRtLm: Boolean): List<Stage> =
        Stage.entries.filter { (it == Stage.CPU || it in config.stages) && !(liteRtLm && it.tfliteOnly) }

    // ── Preflight: model signature, output types, .npz inputs and reference ──

    private fun prepare(modelFile: File, inputsNpz: File?, referenceNpz: File?, baselineModel: File?): Prepared {
        val problems = mutableListOf<String>()
        val warnings = mutableListOf<String>()
        val notes = mutableListOf<String>()
        val isLiteRtLm = modelFile.name.endsWith(".litertlm", ignoreCase = true)
        val stageNames = stagesFor(isLiteRtLm).map { stageName(it, isLiteRtLm, baselineModel != null) }
        var baselineSpec: ModelSpec? = null

        fun result(spec: ModelSpec?, samples: List<Map<String, InputValue>>, source: String, refSource: String?,
                   reference: List<List<FloatArray?>>?) = Prepared(
            Preflight(modelFile, isLiteRtLm, modelFile.length(), sha256(modelFile), spec, samples.size.coerceAtLeast(1),
                source, refSource, baselineModel, baselineModel?.takeIf { it.isFile }?.let(::sha256),
                stageNames, problems.toList(), warnings.toList(), notes.toList()),
            baselineSpec, samples, reference,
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

        // Output type check: precision checks need float values.
        if (spec.comparedOutputs.isEmpty()) {
            problems += "No FLOAT32 output (" + spec.outputs.joinToString { "${it.name} ${it.dataType} ${it.shapeText}" } +
                "). Zero/NaN/cosine checks need float output: export the model with dequantized float outputs."
        }
        spec.outputs.filter { !it.isFloat }.forEach {
            warnings += "Output '${it.name}' is ${it.dataType} ${it.shapeText}: not compared."
        }
        val supportedInputs = setOf(DataType.FLOAT32, DataType.INT32, DataType.INT64, DataType.INT8, DataType.UINT8, DataType.BOOL)
        spec.inputs.filter { it.dataType !in supportedInputs }.forEach {
            problems += "Input '${it.name}' has type ${it.dataType}, which this probe cannot fill."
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
                val perOutput = compared.map { info ->
                    val arr = matchArray(arrays, info, compared.size)
                    when {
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
                if (perOutput.all { it == null } && problems.isEmpty()) {
                    problems += "${referenceNpz.name} matches none of the outputs (keys: ${arrays.keys.joinToString()})."
                }
                reference = List(n) { s ->
                    compared.mapIndexed { o, info -> perOutput[o]?.toFloatArray(s * info.numElements, info.numElements) }
                }
                referenceSource = referenceNpz.name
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

    private fun inspect(modelFile: File, warnings: MutableList<String>): ModelSpec {
        val itp = Interpreter(modelFile)
        try {
            val keys = itp.signatureKeys
            if (keys.isNotEmpty()) {
                val key = keys[0]
                if (keys.size > 1) warnings += "The model has ${keys.size} signatures (${keys.joinToString()}); using '$key'."
                val inputs = itp.getSignatureInputs(key).map { n ->
                    val t = itp.getInputTensorFromSignature(n, key)
                    TensorInfo(n, t.name(), t.dataType(), t.shape())
                }
                val outputs = itp.getSignatureOutputs(key).map { n ->
                    val t = itp.getOutputTensorFromSignature(n, key)
                    TensorInfo(n, t.name(), t.dataType(), t.shape())
                }
                return ModelSpec(key, inputs, outputs)
            }
            warnings += "The model has no signature: inputs and outputs are matched by index."
            val inputs = List(itp.inputTensorCount) { i ->
                itp.getInputTensor(i).let { TensorInfo(it.name(), it.name(), it.dataType(), it.shape()) }
            }
            val outputs = List(itp.outputTensorCount) { i ->
                itp.getOutputTensor(i).let { TensorInfo(it.name(), it.name(), it.dataType(), it.shape()) }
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
            val comparedIdx = spec.outputs.indices.filter { spec.outputs[it].isFloat }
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
            fun read(): List<FloatArray> = comparedIdx.map { outBufs[it].readFloat() }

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
            return Measured(initMs, median(latencies), outputs)
        }
    }

    private fun measureLiteRtLm(modelFile: File, stage: Stage): Measured {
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
                cacheDir = cacheDir.absolutePath,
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
                Measured(initMs, median(latencies), listOf(listOf(vector)))
            }
        } finally {
            runCatching { engine.close() }
        }
    }

    // ── Verdict ──

    private fun isHealthy(outputs: List<List<FloatArray>>): Boolean =
        outputs.all { s -> s.all { v -> v.none { it.isNaN() || it.isInfinite() } && l2Norm(v) >= MIN_NORM } }

    private fun evaluate(
        name: String,
        stage: Stage,
        m: Measured,
        pssDeltaMb: Double,
        baseline: Baseline?,
        reference: List<List<FloatArray?>>?,
    ): ProbeBackendResult {
        val isBase = stage == Stage.CPU
        val tensors = m.outputs.flatMapIndexed { s, outs -> outs.mapIndexed { o, v -> Triple(s, o, v) } }
        val hasNanOrInf = tensors.any { (_, _, v) -> v.any { it.isNaN() || it.isInfinite() } }
        val minNorm = if (hasNanOrInf) Double.NaN else tensors.minOf { l2Norm(it.third) }
        // Zero counts as a failure only where the CPU output for the same tensor is not zero as well.
        val silentZero = !hasNanOrInf && tensors.any { (s, o, v) ->
            l2Norm(v) < MIN_NORM && (baseline == null || l2Norm(baseline.outputs[s][o]) >= MIN_NORM)
        }
        val sizeMismatch = baseline != null && tensors.any { (s, o, v) -> baseline.outputs[s][o].size != v.size }

        val cosineVsCpu = when {
            hasNanOrInf -> null
            isBase -> 1.0
            baseline != null && !sizeMismatch -> tensors.minOf { (s, o, v) -> cosineSimilarity(baseline.outputs[s][o], v) }
            else -> null
        }
        var worstRefSample = -1
        val cosineVsRef = if (reference == null || hasNanOrInf) null else {
            var worst = Double.POSITIVE_INFINITY
            for ((s, o, v) in tensors) {
                val ref = reference[s][o] ?: continue
                val c = if (ref.size == v.size) cosineSimilarity(ref, v) else 0.0
                if (c < worst) { worst = c; worstRefSample = s }
            }
            if (worst.isInfinite()) null else worst
        }
        // Neither CompiledModel nor LiteRT-LM reports the device that actually ran the graph.
        val matchesCpu = stage == Stage.NPU && baseline != null && !sizeMismatch && !hasNanOrInf &&
            tensors.all { (s, o, v) -> maxAbsDiff(baseline.outputs[s][o], v) <= CPU_MATCH_MAX_ABS_DIFF }
        val refBad = cosineVsRef != null && cosineVsRef < MIN_COSINE

        val status = when {
            hasNanOrInf -> ProbeStatus.NAN_INF
            silentZero -> ProbeStatus.SILENT_ZERO
            isBase && refBad -> ProbeStatus.REFERENCE_MISMATCH
            isBase -> ProbeStatus.BASE
            baseline == null -> ProbeStatus.NO_BASELINE
            sizeMismatch -> ProbeStatus.COSINE_DRIFT
            cosineVsCpu != null && cosineVsCpu < MIN_COSINE -> ProbeStatus.COSINE_DRIFT
            refBad -> ProbeStatus.REFERENCE_MISMATCH
            matchesCpu -> ProbeStatus.CPU_FALLBACK_SUSPECTED
            m.p50Ms > baseline.p50Ms -> ProbeStatus.SLOWER_THAN_CPU
            else -> ProbeStatus.PASS
        }
        val speed = if (!isBase && baseline != null && m.p50Ms > 0.0) baseline.p50Ms / m.p50Ms else null
        val samples = m.outputs.size
        val notes = listOf(
            if (sizeMismatch) "output size differs from CPU" else "",
            if (isBase && refBad) "CPU itself disagrees with the reference: conversion or model error" else "",
            if (refBad && samples > 1 && worstRefSample >= 0) "worst sample #$worstRefSample of $samples" else "",
            if (matchesCpu) "output identical to CPU; check logcat for the real backend" else "",
            if (stage == Stage.NPU && !matchesCpu) "actual backend not reported; check logcat" else "",
            // Stages share one process: memory freed late by an earlier stage can make this negative.
            if (pssDeltaMb < 0.0) "PSS Δ<0: earlier stage released memory late" else "",
        )
        return ProbeBackendResult(
            backendName = name,
            status = status,
            initMs = m.initMs,
            p50LatencyMs = m.p50Ms,
            l2Norm = minNorm,
            cosineVsCpu = cosineVsCpu,
            cosineVsReference = cosineVsRef,
            speedVsCpu = speed,
            pssDeltaMb = pssDeltaMb,
            note = notes.filter { it.isNotEmpty() }.joinToString("; "),
        )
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

    private fun l2Norm(v: FloatArray): Double {
        var sum = 0.0
        for (x in v) sum += x.toDouble() * x.toDouble()
        return sqrt(sum)
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Double {
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for (i in a.indices) {
            val x = a[i].toDouble()
            val y = b[i].toDouble()
            dot += x * y; na += x * x; nb += y * y
        }
        val denom = sqrt(na) * sqrt(nb)
        return if (denom < 1e-12) 0.0 else dot / denom
    }

    private fun maxAbsDiff(a: FloatArray, b: FloatArray): Double {
        var max = 0.0
        for (i in a.indices) {
            val d = abs(a[i].toDouble() - b[i].toDouble())
            if (d > max) max = d
        }
        return max
    }

    private fun median(values: DoubleArray): Double {
        val sorted = values.sortedArray()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 0) (sorted[mid - 1] + sorted[mid]) / 2.0 else sorted[mid]
    }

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
