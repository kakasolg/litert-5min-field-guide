package io.github.kakasolg.truthprobe

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class WatchdogTest {

    private val phases: MutableList<String> = Collections.synchronizedList(mutableListOf<String>())
    private val watchdog = Watchdog(pollMs = 5, onPhase = { phases += it })

    /** Stands in for a native call that never returns; released after each test so no thread outlives it. */
    private val stuck = CountDownLatch(1)

    @After
    fun release() = stuck.countDown()

    @Test
    fun returnsTheValueOfABlockThatFinishes() {
        val outcome = watchdog.run<Int> {
            enter("a", 5_000)
            enter("b", 5_000)
            7
        }
        assertEquals(7, outcome.value)
        assertNull(outcome.cleanupStall)
        assertEquals(listOf("a", "b"), phases)
    }

    @Test
    fun rethrowsTheBlocksException() {
        val e = assertThrows(IllegalStateException::class.java) {
            watchdog.run<Int> { enter("a", 5_000); error("boom") }
        }
        assertEquals("boom", e.message)
    }

    @Test
    fun aCallThatNeverReturnsIsReportedWithItsPhase() {
        val e = assertThrows(StallException::class.java) {
            watchdog.run<Int> {
                enter("engine init", 5_000)
                enter("prompt 1/4: waiting for first token", 50)
                stuck.await()
                1
            }
        }
        assertEquals("prompt 1/4: waiting for first token", e.phase)
        assertEquals(50, e.limitMs)
        assertTrue(e.message!!.contains("stalled in 'prompt 1/4: waiting for first token'"))
    }

    @Test
    fun aStallInCleanupKeepsThePublishedValue() {
        val outcome = watchdog.run<String> {
            enter("work", 5_000)
            publish("results")
            enter("engine close", 50)
            stuck.await()
            "results"
        }
        assertEquals("results", outcome.value)
        assertEquals("engine close", outcome.cleanupStall!!.phase)
    }

    @Test
    fun progressFromACallbackStartsANewLimit() {
        val outcome = watchdog.run<Int> {
            enter("waiting for first token", 60)
            // The first token arrives; generating may take longer than the first-token limit.
            Thread { advance("generating", 5_000) }.apply { start(); join() }
            Thread.sleep(150)
            2
        }
        assertEquals(2, outcome.value)
        assertEquals(listOf("waiting for first token", "generating"), phases)
    }

    @Test
    fun aLateWorkerStopsAndLateCallbacksAreIgnored() {
        val wake = CountDownLatch(1)
        val stopped = CountDownLatch(1)
        var lateStep = false
        assertThrows(StallException::class.java) {
            watchdog.run<Int> {
                enter("slow call", 30)
                wake.await()
                advance("late callback", 5_000)
                try {
                    enter("next prompt", 5_000)
                    lateStep = true
                } catch (e: StallException) {
                    stopped.countDown()
                }
                3
            }
        }
        wake.countDown()
        assertTrue(stopped.await(5, TimeUnit.SECONDS))
        assertEquals(false, lateStep)
        assertEquals(listOf("slow call"), phases)
    }
}
