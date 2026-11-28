package io.github.kakasolg.truthprobe

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * The status rules, kept free of Android and LiteRT calls so they can be unit-tested on the JVM.
 *
 * Outputs are indexed `[sample][compared output]`.
 */
object Verdict {
    const val MIN_NORM = 1e-4
    const val MIN_COSINE = 0.99
    /** An NPU output this close to CPU, element by element, is treated as a CPU fallback. */
    const val CPU_MATCH_MAX_ABS_DIFF = 1e-6

    /** A CPU result may serve as the baseline only when every tensor is finite and not all zeros. */
    fun isHealthy(outputs: List<List<FloatArray>>): Boolean =
        outputs.all { s -> s.all { v -> v.none { it.isNaN() || it.isInfinite() } && l2Norm(v) >= MIN_NORM } }

    fun judge(
        name: String,
        stage: Stage,
        initMs: Double,
        p50Ms: Double,
        outputs: List<List<FloatArray>>,
        pssDeltaMb: Double,
        baselineOutputs: List<List<FloatArray>>?,
        baselineP50Ms: Double?,
        reference: List<List<FloatArray?>>?,
    ): ProbeBackendResult {
        val isBase = stage == Stage.CPU
        val tensors = outputs.flatMapIndexed { s, outs -> outs.mapIndexed { o, v -> Triple(s, o, v) } }
        val hasNanOrInf = tensors.any { (_, _, v) -> v.any { it.isNaN() || it.isInfinite() } }
        val minNorm = if (hasNanOrInf) Double.NaN else tensors.minOf { l2Norm(it.third) }
        // Zero counts as a failure only where the CPU output for the same tensor is not zero as well.
        val silentZero = !hasNanOrInf && tensors.any { (s, o, v) ->
            l2Norm(v) < MIN_NORM && (baselineOutputs == null || l2Norm(baselineOutputs[s][o]) >= MIN_NORM)
        }
        val sizeMismatch = baselineOutputs != null && tensors.any { (s, o, v) -> baselineOutputs[s][o].size != v.size }

        val cosineVsCpu = when {
            hasNanOrInf -> null
            isBase -> 1.0
            baselineOutputs != null && !sizeMismatch ->
                tensors.minOf { (s, o, v) -> cosineSimilarity(baselineOutputs[s][o], v) }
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
        val matchesCpu = stage == Stage.NPU && baselineOutputs != null && !sizeMismatch && !hasNanOrInf &&
            tensors.all { (s, o, v) -> maxAbsDiff(baselineOutputs[s][o], v) <= CPU_MATCH_MAX_ABS_DIFF }
        val refBad = cosineVsRef != null && cosineVsRef < MIN_COSINE

        val status = when {
            hasNanOrInf -> ProbeStatus.NAN_INF
            silentZero -> ProbeStatus.SILENT_ZERO
            isBase && refBad -> ProbeStatus.REFERENCE_MISMATCH
            isBase -> ProbeStatus.BASE
            baselineOutputs == null -> ProbeStatus.NO_BASELINE
            sizeMismatch -> ProbeStatus.COSINE_DRIFT
            cosineVsCpu != null && cosineVsCpu < MIN_COSINE -> ProbeStatus.COSINE_DRIFT
            refBad -> ProbeStatus.REFERENCE_MISMATCH
            matchesCpu -> ProbeStatus.CPU_FALLBACK_SUSPECTED
            baselineP50Ms != null && p50Ms > baselineP50Ms -> ProbeStatus.SLOWER_THAN_CPU
            else -> ProbeStatus.PASS
        }
        val speed = if (!isBase && baselineP50Ms != null && p50Ms > 0.0) baselineP50Ms / p50Ms else null
        val samples = outputs.size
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
            initMs = initMs,
            p50LatencyMs = p50Ms,
            l2Norm = minNorm,
            cosineVsCpu = cosineVsCpu,
            cosineVsReference = cosineVsRef,
            speedVsCpu = speed,
            pssDeltaMb = pssDeltaMb,
            note = notes.filter { it.isNotEmpty() }.joinToString("; "),
        )
    }

    // ── Classifier ──

    /** Two scores within this of each other count as a tie for top-1 (quantized outputs tie often). */
    const val TIE_EPS = 1e-6
    /** KL(CPU || backend) above this is noted even when every top-1 class agrees. */
    const val KL_NOTE = 0.05

    /** Scores that are non-negative and sum to 1 are probabilities (a softmax inside the model). */
    fun looksLikeProbabilities(scores: FloatArray): Boolean =
        scores.all { it >= -1e-6f } && abs(scores.sumOf { it.toDouble() } - 1.0) < 1e-3

    /**
     * Class scores as probabilities. [asProbabilities] is decided once per model from the CPU output, not
     * per backend: a GPU whose fp16 softmax sums to 0.98 must be renormalized, not passed through a second
     * softmax (which flattens it and inflates KL).
     */
    fun toProbabilities(scores: FloatArray, asProbabilities: Boolean = looksLikeProbabilities(scores)): DoubleArray {
        if (asProbabilities) {
            val clipped = DoubleArray(scores.size) { maxOf(scores[it].toDouble(), 0.0) }
            val sum = clipped.sum()
            return if (sum > 0.0) DoubleArray(scores.size) { clipped[it] / sum } else DoubleArray(scores.size) { 1.0 / scores.size }
        }
        val max = scores.maxOf { it.toDouble() }
        val exp = DoubleArray(scores.size) { kotlin.math.exp(scores[it] - max) }
        val total = exp.sum()
        return DoubleArray(scores.size) { exp[it] / total }
    }

    fun argmax(p: DoubleArray): Int {
        var best = 0
        for (i in p.indices) if (p[i] > p[best]) best = i
        return best
    }

    fun topK(p: DoubleArray, k: Int): Set<Int> = p.indices.sortedByDescending { p[it] }.take(k).toSet()

    /** True when [cls] is (one of) the highest-scoring classes in [p], so ties are not counted as flips. */
    fun isTop1(p: DoubleArray, cls: Int): Boolean = p[cls] >= p.max() - TIE_EPS

    fun klDivergence(p: DoubleArray, q: DoubleArray): Double {
        var kl = 0.0
        for (i in p.indices) {
            if (p[i] <= 0.0) continue
            kl += p[i] * kotlin.math.ln(p[i] / maxOf(q[i], 1e-12))
        }
        return kl
    }

    /**
     * Verdict for one backend of a classifier. [outputs], [baselineOutputs] and [reference] hold one
     * score vector per sample (the classifier's output). [labels] holds one class index per sample.
     */
    fun judgeClassifier(
        name: String,
        stage: Stage,
        initMs: Double,
        p50Ms: Double,
        outputs: List<FloatArray>,
        pssDeltaMb: Double,
        baselineOutputs: List<FloatArray>?,
        baselineP50Ms: Double?,
        reference: List<FloatArray>?,
        labels: IntArray?,
    ): ProbeBackendResult {
        val isBase = stage == Stage.CPU
        val hasNanOrInf = outputs.any { v -> v.any { it.isNaN() || it.isInfinite() } }
        val minNorm = if (hasNanOrInf) Double.NaN else outputs.minOf { l2Norm(it) }
        val silentZero = !hasNanOrInf && outputs.indices.any { s ->
            l2Norm(outputs[s]) < MIN_NORM && (baselineOutputs == null || l2Norm(baselineOutputs[s]) >= MIN_NORM)
        }
        val sizeMismatch = baselineOutputs != null && outputs.indices.any { outputs[it].size != baselineOutputs[it].size }
        // Probabilities or logits: decided from the CPU output when there is one, so every backend is read alike.
        val asProbs = (baselineOutputs ?: outputs).all(::looksLikeProbabilities)
        val probs = if (hasNanOrInf) null else outputs.map { toProbabilities(it, asProbs) }
        // A softmax output that no longer sums to 1 lost (or gained) probability mass, e.g. fp16 underflow.
        val worstMass = if (!asProbs || hasNanOrInf) null else outputs.map { v -> v.sumOf { it.toDouble() } }
            .maxByOrNull { abs(it - 1.0) }?.takeIf { abs(it - 1.0) > 0.01 }

        var top1VsCpu: Double? = null
        var top5: Double? = null
        var maxKl: Double? = null
        var flips = 0
        if (probs != null && baselineOutputs != null && !sizeMismatch) {
            val cpuProbs = baselineOutputs.map { toProbabilities(it, asProbs) }
            val k = minOf(5, cpuProbs[0].size)
            var agree = 0
            var overlap = 0.0
            var kl = 0.0
            for (s in probs.indices) {
                if (isTop1(probs[s], argmax(cpuProbs[s]))) agree++ else flips++
                overlap += (topK(probs[s], k) intersect topK(cpuProbs[s], k)).size.toDouble() / k
                kl = maxOf(kl, klDivergence(cpuProbs[s], probs[s]))
            }
            top1VsCpu = agree.toDouble() / probs.size
            top5 = overlap / probs.size
            maxKl = kl
        }
        val top1VsRef = if (probs == null || reference == null) null else
            probs.indices.count { s -> isTop1(probs[s], argmax(toProbabilities(reference[s], asProbs))) }.toDouble() / probs.size
        val accuracy = if (probs == null || labels == null) null else
            probs.indices.count { s -> labels[s] in probs[s].indices && isTop1(probs[s], labels[s]) }.toDouble() / probs.size
        val refBad = top1VsRef != null && top1VsRef < 1.0
        val matchesCpu = stage == Stage.NPU && baselineOutputs != null && !sizeMismatch && !hasNanOrInf &&
            outputs.indices.all { maxAbsDiff(baselineOutputs[it], outputs[it]) <= CPU_MATCH_MAX_ABS_DIFF }

        val status = when {
            hasNanOrInf -> ProbeStatus.NAN_INF
            silentZero -> ProbeStatus.SILENT_ZERO
            isBase && refBad -> ProbeStatus.REFERENCE_MISMATCH
            isBase -> ProbeStatus.BASE
            baselineOutputs == null -> ProbeStatus.NO_BASELINE
            sizeMismatch -> ProbeStatus.COSINE_DRIFT
            flips > 0 -> ProbeStatus.TOP1_FLIP
            refBad -> ProbeStatus.REFERENCE_MISMATCH
            matchesCpu -> ProbeStatus.CPU_FALLBACK_SUSPECTED
            baselineP50Ms != null && p50Ms > baselineP50Ms -> ProbeStatus.SLOWER_THAN_CPU
            else -> ProbeStatus.PASS
        }
        val speed = if (!isBase && baselineP50Ms != null && p50Ms > 0.0) baselineP50Ms / p50Ms else null
        val notes = listOf(
            if (sizeMismatch) "output size differs from CPU" else "",
            if (flips > 0) "top-1 differs on $flips of ${outputs.size} sample${if (outputs.size == 1) "" else "s"}" else "",
            if (isBase && refBad) "CPU itself disagrees with the reference: conversion or model error" else "",
            if (flips == 0 && maxKl != null && maxKl > KL_NOTE) "same top-1, but probabilities shifted (max KL ${String.format(java.util.Locale.US, "%.3f", maxKl)})" else "",
            worstMass?.let { "probabilities sum to ${String.format(java.util.Locale.US, "%.3f", it)}, not 1: renormalized" } ?: "",
            if (matchesCpu) "output identical to CPU; check logcat for the real backend" else "",
            if (stage == Stage.NPU && !matchesCpu) "actual backend not reported; check logcat" else "",
            if (pssDeltaMb < 0.0) "PSS Δ<0: earlier stage released memory late" else "",
        )
        return ProbeBackendResult(
            backendName = name,
            status = status,
            initMs = initMs,
            p50LatencyMs = p50Ms,
            l2Norm = minNorm,
            cosineVsCpu = null,
            cosineVsReference = null,
            speedVsCpu = speed,
            pssDeltaMb = pssDeltaMb,
            note = notes.filter { it.isNotEmpty() }.joinToString("; "),
            top1VsCpu = top1VsCpu,
            top5Overlap = top5,
            maxKl = maxKl,
            top1VsReference = top1VsRef,
            accuracy = accuracy,
        )
    }

    /** Dequantizes INT8 (signed) or UINT8 (unsigned) bytes: value = scale * (q - zeroPoint). */
    fun dequantize(bytes: ByteArray, scale: Float, zeroPoint: Int, unsigned: Boolean): FloatArray =
        FloatArray(bytes.size) {
            val q = if (unsigned) bytes[it].toInt() and 0xff else bytes[it].toInt()
            scale * (q - zeroPoint)
        }

    fun l2Norm(v: FloatArray): Double {
        var sum = 0.0
        for (x in v) sum += x.toDouble() * x.toDouble()
        return sqrt(sum)
    }

    /** 0.0 when either vector is (near) zero, so a zero output never looks similar. */
    fun cosineSimilarity(a: FloatArray, b: FloatArray): Double {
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

    fun maxAbsDiff(a: FloatArray, b: FloatArray): Double {
        var max = 0.0
        for (i in a.indices) {
            val d = abs(a[i].toDouble() - b[i].toDouble())
            if (d > max) max = d
        }
        return max
    }

    fun median(values: DoubleArray): Double {
        val sorted = values.sortedArray()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 0) (sorted[mid - 1] + sorted[mid]) / 2.0 else sorted[mid]
    }
}
