package io.github.kakasolg.truthprobe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LlmVerdictTest {

    private val prompts = Verdict.BUILTIN_PROMPTS

    /** Splits text into word chunks, like a streamed answer. */
    private fun run(text: String, prompt: Int = 0, decodeTps: Double = 10.0, chunks: List<String>? = null) = Verdict.LlmRun(
        prompt = prompts[prompt].text,
        chunks = chunks ?: text.split(" ").mapIndexed { i, w -> if (i == 0) w else " $w" },
        ttftMs = 100.0,
        prefillTps = 200.0,
        decodeTps = decodeTps,
        decodeTokens = 20,
        check = prompts[prompt].check,
    )

    // Real Gemma 4 E2B answers from a Galaxy Z Fold4 run (2026-11-28): CPU vs GPU, worded differently, all correct.
    private val cpuSky = "The sky appears blue because of a phenomenon called Rayleigh scattering, where sunlight is " +
        "scattered by the Earth's atmosphere."
    private val gpuSky = "The sky appears blue because of a phenomenon called Rayleigh scattering, where the Earth's " +
        "atmosphere scatters shorter, blue wavelengths of sunlight more effectively."
    private val cpu = listOf(
        run(cpuSky, 0), run("한국의 수도는 서울입니다.", 1), run("11, 13, 17", 2),
        run("The phone's battery icon flashes a desperate red warning as the screen dims.", 3),
    )
    private val gpu = listOf(
        run(gpuSky, 0, 25.0), run("한국의 수도는 서울특별시입니다.", 1, 25.0), run("11, 13, 17", 2, 25.0),
        run("The phone's screen flickers erratically as the battery life dwindles.", 3, 25.0),
    )

    private fun judge(stage: Stage, runs: List<Verdict.LlmRun>, baseline: List<Verdict.LlmRun>?) =
        Verdict.judgeLlm("x", stage, 500.0, runs, 0.0, baseline)

    // ── Answer checks ──

    @Test
    fun builtinChecksAcceptTheRealAnswers() {
        (cpu + gpu).forEach { assertEquals(it.text, true, it.answerOk) }
    }

    @Test
    fun builtinChecksRejectWrongAnswers() {
        assertFalse(prompts[0].check!!("Because the ocean reflects onto it."))
        assertFalse(prompts[1].check!!("한국의 수도는 부산입니다."))
        assertFalse(prompts[2].check!!("11, 15, 17")) // 15 is not prime
        assertFalse(prompts[2].check!!("2, 3, 5")) // not greater than 10
        assertFalse(prompts[2].check!!("11 and 13")) // only two
        assertFalse(prompts[2].check!!("11, 1 lottery, 13")) // Pixel PowerVR fp16 silent failure
        assertFalse(prompts[2].check!!("99999999999999999999999, 11, 13, 17")) // overflows Long without throwing
        assertTrue(prompts[2].check!!("Sure: 23, 29, 31."))
        assertTrue(prompts[2].check!!("Three prime numbers greater than 10 are: 11, 13, 17."))
        assertTrue(prompts[2].check!!("1. 11\n2. 13\n3. 17"))
        assertFalse(prompts[3].check!!("The phone is old."))
    }

    @Test
    fun answerCheckUsesAnswerTextWithoutThinkingChannel() {
        val withThinking = Verdict.LlmRun(
            prompt = prompts[2].text,
            chunks = listOf("Let me think: 2, 4, 6 are not valid. ", "11, 13, 17"),
            ttftMs = 100.0, prefillTps = 200.0, decodeTps = 10.0, decodeTokens = 20,
            check = prompts[2].check,
            answerText = "11, 13, 17",
        )
        assertEquals(true, withThinking.answerOk)
    }

    @Test
    fun customPromptHasNoCheck() {
        val r = Verdict.LlmRun("hi", listOf("hello"), 1.0, 1.0, 1.0, 1)
        assertNull(r.answerOk)
        assertNull(judge(Stage.CPU, listOf(r), null).answersOk)
    }

    // ── Helpers ──

    @Test
    fun leadingChunksAndTextPrefix() {
        assertEquals(2, Verdict.sameLeadingChunks(listOf("a", "b", "c"), listOf("a", "b", "x")))
        assertEquals(0, Verdict.sameLeadingChunks(emptyList(), listOf("a")))
        assertEquals(1.0, Verdict.textPrefixMatch("abc", "abc"), 0.0)
        assertEquals(0.5, Verdict.textPrefixMatch("abcd", "abxy"), 0.0)
        assertEquals(1.0, Verdict.textPrefixMatch("", ""), 0.0)
    }

    @Test
    fun degenerateOutputs() {
        assertEquals("empty output", Verdict.degenerateReason(run("", chunks = listOf("", " "))))
        assertTrue(Verdict.degenerateReason(run("x", chunks = listOf("ok", "�")))!!.contains("broken"))
        val loop = List(10) { " the" }
        assertTrue(Verdict.degenerateReason(run("x", chunks = listOf("And") + loop))!!.contains("repeated 10 times"))
        assertNull(Verdict.degenerateReason(run(cpuSky)))
        // Seven repeats is still allowed (e.g. a row of dashes).
        assertNull(Verdict.degenerateReason(run("x", chunks = List(7) { "-" } + listOf("done"))))
    }

    // ── Statuses ──

    @Test
    fun cpuIsBaseAndReportsSpeed() {
        val r = judge(Stage.CPU, listOf(run(cpuSky, decodeTps = 12.5)), null)
        assertEquals(ProbeStatus.BASE, r.status)
        assertEquals(12.5, r.decodeTps!!, 0.0)
        assertEquals(80.0, r.p50LatencyMs!!, 1e-9) // ms per token
        assertEquals(1.0, r.answersOk!!, 0.0)
        assertTrue(r.sampleText!!.startsWith("The sky appears blue"))
    }

    @Test
    fun differentWordingWithCorrectAnswersPasses() {
        val r = judge(Stage.GPU_DEFAULT, gpu, cpu)
        assertEquals(ProbeStatus.PASS, r.status)
        assertEquals(1.0, r.answersOk!!, 0.0)
        assertTrue(r.sameChunks!! < 16) // diverges early, as seen on the Fold4
        assertTrue(r.note.contains("worded differently from CPU on 3 of 4 prompts"))
        assertEquals(2.5, r.speedVsCpu!!, 1e-9)
    }

    @Test
    fun correctButSlowerIsSlowerThanCpu() {
        val slow = gpu.map { it.copy(decodeTps = 5.0) }
        assertEquals(ProbeStatus.SLOWER_THAN_CPU, judge(Stage.GPU_FP32, slow, cpu).status)
    }

    @Test
    fun wrongAnswerWhereCpuIsRightIsCaught() {
        val broken = gpu.toMutableList().apply { this[1] = run("한국의 수도는 부산입니다.", 1, 25.0) }
        val r = judge(Stage.GPU_DEFAULT, broken, cpu)
        assertEquals(ProbeStatus.WRONG_ANSWER, r.status)
        assertEquals(0.75, r.answersOk!!, 0.0)
        assertTrue(r.note.contains("wrong answer on prompt 2"))
        assertEquals("prompt 2: 한국의 수도는 부산입니다.", r.sampleText)
    }

    @Test
    fun wrongOnCpuTooIsNotBlamedOnTheBackend() {
        val cpuWrong = cpu.toMutableList().apply { this[2] = run("11, 15, 17", 2) }
        val gpuWrong = gpu.toMutableList().apply { this[2] = run("11, 15, 17", 2, 25.0) }
        assertEquals(ProbeStatus.WRONG_ANSWER, judge(Stage.CPU, cpuWrong, null).status)
        assertTrue(judge(Stage.CPU, cpuWrong, null).note.contains("CPU too"))
        assertEquals(ProbeStatus.PASS, judge(Stage.GPU_DEFAULT, gpuWrong, cpuWrong).status)
    }

    @Test
    fun degenerateBackendWhenCpuIsFine() {
        val broken = gpu.toMutableList().apply { this[0] = run("x", 0, chunks = List(12) { "<pad>" }) }
        val r = judge(Stage.GPU_DEFAULT, broken, cpu)
        assertEquals(ProbeStatus.DEGENERATE_OUTPUT, r.status)
        assertTrue(r.note.contains("prompt 1"))
    }

    @Test
    fun degenerateOnCpuTooIsNotBlamedOnTheBackend() {
        val stuck = run("x", chunks = List(12) { " scatter" })
        val r = judge(Stage.GPU_DEFAULT, listOf(stuck.copy(decodeTps = 20.0)), listOf(stuck))
        assertFalse(r.status == ProbeStatus.DEGENERATE_OUTPUT)
    }

    @Test
    fun noBaselineWhenCpuFailed() {
        assertEquals(ProbeStatus.NO_BASELINE, judge(Stage.NPU, gpu, null).status)
    }

    @Test
    fun npuWithIdenticalTextGetsANote() {
        val r = judge(Stage.NPU, cpu.map { it.copy(decodeTps = 5.0) }, cpu)
        assertEquals(ProbeStatus.SLOWER_THAN_CPU, r.status)
        assertTrue(r.note.contains("text identical to CPU"))
        assertEquals(1.0, r.textMatch!!, 0.0)
    }

    @Test
    fun medianOverPrompts() {
        val runs = listOf(run(cpuSky, decodeTps = 10.0), run(cpuSky, decodeTps = 30.0), run(cpuSky, decodeTps = 20.0))
        assertEquals(20.0, judge(Stage.CPU, runs, null).decodeTps!!, 0.0)
    }
}
