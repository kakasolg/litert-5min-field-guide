package io.github.kakasolg.truthprobe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VerdictTest {

    private val cpuVec = floatArrayOf(0.6f, 0.8f, 0f)
    private val cpu = listOf(listOf(cpuVec))

    private fun one(vararg v: Float) = listOf(listOf(floatArrayOf(*v)))

    private fun judge(
        stage: Stage,
        outputs: List<List<FloatArray>>,
        p50: Double = 10.0,
        baseline: List<List<FloatArray>>? = cpu,
        baselineP50: Double? = 20.0,
        reference: List<List<FloatArray?>>? = null,
        pss: Double = 1.0,
    ) = Verdict.judge("x", stage, 1.0, p50, outputs, pss, baseline, baselineP50, reference)

    // ── CPU baseline ──

    @Test
    fun healthyCpuIsBase() {
        val r = judge(Stage.CPU, cpu, baseline = null, baselineP50 = null)
        assertEquals(ProbeStatus.BASE, r.status)
        assertEquals(1.0, r.cosineVsCpu!!, 0.0)
        assertNull(r.speedVsCpu)
    }

    @Test
    fun cpuThatDisagreesWithReferenceIsReferenceMismatch() {
        val r = judge(Stage.CPU, cpu, baseline = null, baselineP50 = null, reference = listOf(listOf(floatArrayOf(0f, 0f, 1f))))
        assertEquals(ProbeStatus.REFERENCE_MISMATCH, r.status)
        assertTrue(r.note.contains("CPU itself disagrees"))
    }

    @Test
    fun isHealthyRejectsNanAndZero() {
        assertTrue(Verdict.isHealthy(cpu))
        assertFalse(Verdict.isHealthy(one(1f, Float.NaN)))
        assertFalse(Verdict.isHealthy(one(0f, 0f)))
        assertFalse(Verdict.isHealthy(listOf(listOf(cpuVec), listOf(floatArrayOf(0f)))))
    }

    // ── Numerical failures ──

    @Test
    fun nanOrInfWins() {
        val r = judge(Stage.GPU_DEFAULT, one(0.6f, Float.NaN, 0f))
        assertEquals(ProbeStatus.NAN_INF, r.status)
        assertNull(r.cosineVsCpu)
        assertTrue(r.l2Norm!!.isNaN())
        assertEquals(ProbeStatus.NAN_INF, judge(Stage.GPU_DEFAULT, one(Float.POSITIVE_INFINITY, 0f, 0f)).status)
    }

    @Test
    fun zeroOutputIsSilentZeroWhenCpuIsNot() {
        val r = judge(Stage.GPU_DEFAULT, one(0f, 0f, 0f))
        assertEquals(ProbeStatus.SILENT_ZERO, r.status)
        assertEquals(0.0, r.cosineVsCpu!!, 0.0)
    }

    @Test
    fun zeroOutputIsNotSilentZeroWhenCpuIsZeroToo() {
        // e.g. a padding tensor that is legitimately all zeros: compared like any other output.
        val zero = one(0f, 0f, 0f)
        val r = judge(Stage.GPU_DEFAULT, zero, baseline = zero)
        assertTrue(r.status != ProbeStatus.SILENT_ZERO)
    }

    @Test
    fun oneZeroSampleAmongManyIsCaught() {
        val baseline = listOf(listOf(cpuVec), listOf(cpuVec))
        val outputs = listOf(listOf(cpuVec), listOf(floatArrayOf(0f, 0f, 0f)))
        assertEquals(ProbeStatus.SILENT_ZERO, judge(Stage.GPU_FP32, outputs, baseline = baseline).status)
    }

    // ── Comparison with CPU and reference ──

    @Test
    fun missingBaselineIsNoBaseline() {
        val r = judge(Stage.GPU_DEFAULT, cpu, baseline = null, baselineP50 = null)
        assertEquals(ProbeStatus.NO_BASELINE, r.status)
        assertNull(r.cosineVsCpu)
    }

    @Test
    fun differentSizeIsDrift() {
        val r = judge(Stage.GPU_DEFAULT, one(0.6f, 0.8f))
        assertEquals(ProbeStatus.COSINE_DRIFT, r.status)
        assertTrue(r.note.contains("size differs"))
    }

    @Test
    fun lowCosineIsDrift() {
        // cos = 0.6 against (0.6, 0.8, 0)
        assertEquals(ProbeStatus.COSINE_DRIFT, judge(Stage.GPU_DEFAULT, one(1f, 0f, 0f)).status)
    }

    @Test
    fun cosineAtThresholdPasses() {
        // Slightly perturbed: cosine well above 0.99 and faster than CPU.
        val r = judge(Stage.GPU_DEFAULT, one(0.61f, 0.79f, 0.01f))
        assertTrue(r.cosineVsCpu!! > Verdict.MIN_COSINE)
        assertEquals(ProbeStatus.PASS, r.status)
        assertEquals(2.0, r.speedVsCpu!!, 1e-9)
    }

    @Test
    fun referenceMismatchOnAgreeingBackend() {
        val ref = listOf(listOf<FloatArray?>(floatArrayOf(0f, 0f, 1f)))
        val r = judge(Stage.GPU_FP32, cpu, reference = ref)
        assertEquals(ProbeStatus.REFERENCE_MISMATCH, r.status)
        assertEquals(0.0, r.cosineVsReference!!, 1e-12)
    }

    @Test
    fun referenceReportsWorstSampleOnlyOnMismatch() {
        val baseline = listOf(listOf(cpuVec), listOf(cpuVec))
        val good = listOf(listOf<FloatArray?>(cpuVec), listOf<FloatArray?>(cpuVec))
        assertFalse(judge(Stage.GPU_FP32, baseline, baseline = baseline, reference = good).note.contains("worst sample"))
        val bad = listOf(listOf<FloatArray?>(cpuVec), listOf<FloatArray?>(floatArrayOf(0f, 0f, 1f)))
        val r = judge(Stage.GPU_FP32, baseline, baseline = baseline, reference = bad)
        assertEquals(ProbeStatus.REFERENCE_MISMATCH, r.status)
        assertTrue(r.note.contains("worst sample #1 of 2"))
    }

    @Test
    fun outputWithoutReferenceEntryIsSkipped() {
        val r = judge(Stage.GPU_FP32, cpu, reference = listOf(listOf<FloatArray?>(null)))
        assertNull(r.cosineVsReference)
        assertEquals(ProbeStatus.PASS, r.status)
    }

    // ── Speed and NPU fallback ──

    @Test
    fun correctButSlowerIsSlowerThanCpu() {
        val r = judge(Stage.GPU_FP32, cpu, p50 = 40.0)
        assertEquals(ProbeStatus.SLOWER_THAN_CPU, r.status)
        assertEquals(0.5, r.speedVsCpu!!, 1e-9)
    }

    @Test
    fun npuIdenticalToCpuIsSuspectedFallback() {
        val r = judge(Stage.NPU, listOf(listOf(cpuVec.copyOf())), p50 = 40.0)
        assertEquals(ProbeStatus.CPU_FALLBACK_SUSPECTED, r.status)
        assertTrue(r.note.contains("identical to CPU"))
    }

    @Test
    fun npuWithinRoundingIsStillFallback() {
        val r = judge(Stage.NPU, one(0.6f + 5e-7f, 0.8f, 0f))
        assertEquals(ProbeStatus.CPU_FALLBACK_SUSPECTED, r.status)
    }

    @Test
    fun npuThatDiffersSlightlyAndIsFasterPasses() {
        // Like the Tensor G5 file: cosine ~0.9996, small but real differences.
        val r = judge(Stage.NPU, one(0.603f, 0.797f, 0.004f), p50 = 7.0)
        assertEquals(ProbeStatus.PASS, r.status)
        assertTrue(r.note.contains("actual backend not reported"))
    }

    @Test
    fun gpuIdenticalToCpuIsNotCalledFallback() {
        assertEquals(ProbeStatus.PASS, judge(Stage.GPU_DEFAULT, listOf(listOf(cpuVec.copyOf()))).status)
    }

    @Test
    fun negativePssIsNoted() {
        assertTrue(judge(Stage.GPU_FP32, cpu, pss = -12.0).note.contains("PSS Δ<0"))
        assertFalse(judge(Stage.GPU_FP32, cpu, pss = 12.0).note.contains("PSS"))
    }

    // ── Math helpers ──

    @Test
    fun cosineOfZeroVectorIsZero() {
        assertEquals(0.0, Verdict.cosineSimilarity(floatArrayOf(0f, 0f), floatArrayOf(1f, 0f)), 0.0)
        assertEquals(1.0, Verdict.cosineSimilarity(floatArrayOf(2f, 0f), floatArrayOf(5f, 0f)), 1e-12)
        assertEquals(-1.0, Verdict.cosineSimilarity(floatArrayOf(1f, 1f), floatArrayOf(-1f, -1f)), 1e-12)
    }

    @Test
    fun medianOfOddAndEvenCounts() {
        assertEquals(3.0, Verdict.median(doubleArrayOf(5.0, 1.0, 3.0)), 0.0)
        assertEquals(2.5, Verdict.median(doubleArrayOf(4.0, 1.0, 2.0, 3.0)), 0.0)
        assertEquals(20.0, Verdict.median(doubleArrayOf(10.0, Double.NaN, 30.0, 20.0)), 0.0)
        assertTrue(Verdict.median(doubleArrayOf(Double.NaN)).isNaN())
    }

    @Test
    fun maxAbsDiffAndNorm() {
        assertEquals(0.5, Verdict.maxAbsDiff(floatArrayOf(1f, 2f), floatArrayOf(1.5f, 2f)), 1e-7)
        assertEquals(5.0, Verdict.l2Norm(floatArrayOf(3f, 4f)), 1e-12)
    }
}
