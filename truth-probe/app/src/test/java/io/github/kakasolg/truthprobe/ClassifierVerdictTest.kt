package io.github.kakasolg.truthprobe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.ln

class ClassifierVerdictTest {

    // Logits for 6 classes: class 2 wins clearly, class 4 is second.
    private val cpuLogits = floatArrayOf(0.1f, -1f, 4f, 0.5f, 3f, -2f)
    private val cpu = listOf(cpuLogits)

    private fun judge(
        stage: Stage,
        outputs: List<FloatArray>,
        p50: Double = 10.0,
        baseline: List<FloatArray>? = cpu,
        reference: List<FloatArray>? = null,
        labels: IntArray? = null,
    ) = Verdict.judgeClassifier("x", stage, 1.0, p50, outputs, 0.0, baseline, 20.0, reference, labels)

    // ── Probabilities ──

    @Test
    fun logitsGoThroughSoftmax() {
        val p = Verdict.toProbabilities(floatArrayOf(0f, ln(3.0).toFloat()))
        assertEquals(0.25, p[0], 1e-6)
        assertEquals(0.75, p[1], 1e-6)
    }

    @Test
    fun probabilitiesAreUsedAsIs() {
        val p = Verdict.toProbabilities(floatArrayOf(0.1f, 0.6f, 0.3f))
        assertArrayEquals(doubleArrayOf(0.1, 0.6, 0.3), p, 1e-6)
    }

    @Test
    fun softmaxIsStableForLargeLogits() {
        val p = Verdict.toProbabilities(floatArrayOf(1000f, 999f))
        assertFalse(p.any { it.isNaN() })
        assertEquals(1.0, p.sum(), 1e-9)
    }

    @Test
    fun klIsZeroForSameDistributionAndPositiveOtherwise() {
        val p = doubleArrayOf(0.5, 0.5)
        assertEquals(0.0, Verdict.klDivergence(p, p), 1e-12)
        assertEquals(0.5 * ln(0.5 / 0.25) + 0.5 * ln(0.5 / 0.75), Verdict.klDivergence(p, doubleArrayOf(0.25, 0.75)), 1e-12)
    }

    @Test
    fun topKAndTies() {
        val p = doubleArrayOf(0.1, 0.4, 0.4, 0.1)
        assertEquals(setOf(1, 2), Verdict.topK(p, 2))
        assertTrue(Verdict.isTop1(p, 1))
        assertTrue(Verdict.isTop1(p, 2))
        assertFalse(Verdict.isTop1(p, 0))
    }

    // ── Statuses ──

    @Test
    fun cpuIsBase() {
        val r = judge(Stage.CPU, cpu, baseline = null)
        assertEquals(ProbeStatus.BASE, r.status)
        assertNull(r.top1VsCpu)
    }

    @Test
    fun sameScoresPass() {
        val r = judge(Stage.GPU_FP32, listOf(cpuLogits.copyOf()))
        assertEquals(ProbeStatus.PASS, r.status)
        assertEquals(1.0, r.top1VsCpu!!, 0.0)
        assertEquals(1.0, r.top5Overlap!!, 0.0)
        assertEquals(0.0, r.maxKl!!, 1e-12)
    }

    @Test
    fun differentTop1IsFlipEvenWithHighCosine() {
        // Swapping the two leaders keeps the vector very similar (cosine ~0.97) but changes the answer.
        val swapped = floatArrayOf(0.1f, -1f, 3f, 0.5f, 4f, -2f)
        assertTrue(Verdict.cosineSimilarity(cpuLogits, swapped) > 0.95)
        val r = judge(Stage.GPU_DEFAULT, listOf(swapped))
        assertEquals(ProbeStatus.TOP1_FLIP, r.status)
        assertEquals(0.0, r.top1VsCpu!!, 0.0)
        assertTrue(r.note.contains("top-1 differs on 1 of 1 sample"))
    }

    @Test
    fun aTieWithTheCpuWinnerIsNotAFlip() {
        // Quantized outputs often tie; CPU's class is still (one of) the best.
        val tied = floatArrayOf(0.1f, -1f, 4f, 0.5f, 4f, -2f)
        assertEquals(ProbeStatus.PASS, judge(Stage.GPU_DEFAULT, listOf(tied)).status)
    }

    @Test
    fun flipOnOneOfSeveralSamples() {
        val other = floatArrayOf(5f, 0f, 0f, 0f, 0f, 0f)
        val baseline = listOf(cpuLogits, other)
        val outputs = listOf(cpuLogits.copyOf(), floatArrayOf(0f, 5f, 0f, 0f, 0f, 0f))
        val r = judge(Stage.GPU_DEFAULT, outputs, baseline = baseline)
        assertEquals(ProbeStatus.TOP1_FLIP, r.status)
        assertEquals(0.5, r.top1VsCpu!!, 0.0)
        assertTrue(r.note.contains("1 of 2 samples"))
    }

    @Test
    fun shiftedProbabilitiesWithSameTop1AreNoted() {
        val flatter = floatArrayOf(0.1f, -1f, 2f, 0.5f, 1.9f, -2f)
        val r = judge(Stage.GPU_DEFAULT, listOf(flatter))
        assertEquals(ProbeStatus.PASS, r.status)
        assertTrue(r.maxKl!! > Verdict.KL_NOTE)
        assertTrue(r.note.contains("probabilities shifted"))
    }

    @Test
    fun probabilitiesThatLostMassAreRenormalizedNotSoftmaxedAgain() {
        // Seen on Adreno 730 fp16: a softmax output summing to ~0.98. Treating it as logits would flatten it
        // (second softmax) and report KL ~4.8; renormalizing gives the real, small shift.
        val cpuProbs = floatArrayOf(0.70f, 0.20f, 0.05f, 0.05f)
        val gpuProbs = floatArrayOf(0.69f, 0.19f, 0.05f, 0.05f) // sums to 0.98
        val r = judge(Stage.GPU_DEFAULT, listOf(gpuProbs), baseline = listOf(cpuProbs))
        assertEquals(ProbeStatus.PASS, r.status)
        assertTrue("KL ${r.maxKl}", r.maxKl!! < 0.01)
        assertTrue(r.note.contains("probabilities sum to 0.980"))
        // The old per-backend rule would have softmaxed the GPU scores: far larger KL.
        val flattened = Verdict.klDivergence(
            Verdict.toProbabilities(cpuProbs, asProbabilities = true), Verdict.toProbabilities(gpuProbs, asProbabilities = false),
        )
        assertTrue(flattened > 0.1)
    }

    @Test
    fun nanAndZeroAreStillCaught() {
        assertEquals(ProbeStatus.NAN_INF, judge(Stage.GPU_DEFAULT, listOf(floatArrayOf(Float.NaN, 0f, 0f, 0f, 0f, 0f))).status)
        // All-zero logits give a uniform softmax; that must not pass as a tie with the CPU winner or report 100% accuracy.
        val zero = judge(Stage.GPU_DEFAULT, listOf(FloatArray(6)), reference = cpu, labels = intArrayOf(2))
        assertEquals(ProbeStatus.SILENT_ZERO, zero.status)
        assertNull(zero.top1VsCpu)
        assertNull(zero.top1VsReference)
        assertNull(zero.accuracy)
    }

    @Test
    fun npuIdenticalToCpuIsSuspectedFallback() {
        assertEquals(ProbeStatus.CPU_FALLBACK_SUSPECTED, judge(Stage.NPU, listOf(cpuLogits.copyOf())).status)
    }

    @Test
    fun slowerButCorrect() {
        assertEquals(ProbeStatus.SLOWER_THAN_CPU, judge(Stage.GPU_FP32, listOf(cpuLogits.copyOf()), p50 = 50.0).status)
    }

    @Test
    fun noBaselineAndSizeMismatch() {
        assertEquals(ProbeStatus.NO_BASELINE, judge(Stage.GPU_DEFAULT, cpu, baseline = null).status)
        assertEquals(ProbeStatus.COSINE_DRIFT, judge(Stage.GPU_DEFAULT, listOf(floatArrayOf(1f, 2f))).status)
    }

    // ── Reference ──

    @Test
    fun referenceScoresWithAnotherTop1() {
        val ref = listOf(floatArrayOf(9f, 0f, 0f, 0f, 0f, 0f))
        val cpuR = judge(Stage.CPU, cpu, baseline = null, reference = ref)
        assertEquals(ProbeStatus.REFERENCE_MISMATCH, cpuR.status)
        assertEquals(0.0, cpuR.top1VsReference!!, 0.0)
        assertTrue(cpuR.note.contains("CPU itself disagrees"))
    }

    @Test
    fun labelsGiveAccuracyWithoutChangingStatus() {
        val outputs = listOf(cpuLogits, floatArrayOf(5f, 0f, 0f, 0f, 0f, 0f))
        val r = judge(Stage.GPU_FP32, outputs, baseline = outputs, labels = intArrayOf(2, 3))
        assertEquals(0.5, r.accuracy!!, 0.0)
        assertEquals(ProbeStatus.PASS, r.status)
        // A label outside the class range simply counts as wrong.
        assertEquals(0.0, judge(Stage.CPU, cpu, baseline = null, labels = intArrayOf(99)).accuracy!!, 0.0)
    }

    // ── Dequantization ──

    @Test
    fun dequantizesSignedAndUnsigned() {
        val bytes = byteArrayOf(0, 10, -1, -128)
        assertArrayEquals(floatArrayOf(0f, 0.5f, -0.05f, -6.4f), Verdict.dequantize(bytes, 0.05f, 0, unsigned = false), 1e-6f)
        // UINT8: -1 is 255, -128 is 128.
        assertArrayEquals(floatArrayOf(-0.5f, 0f, 12.25f, 5.9f), Verdict.dequantize(bytes, 0.05f, 10, unsigned = true), 1e-5f)
    }
}
