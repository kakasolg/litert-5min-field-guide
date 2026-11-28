package io.github.kakasolg.truthprobe

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/** A phase ran past its time limit. */
class StallException(val phase: String, val limitMs: Long) :
    Exception("stalled in '$phase': no progress within ${limitMs / 1000.0} s")

/**
 * Runs native model calls on a separate thread and gives up when one phase takes too long.
 *
 * A blocked JNI call cannot be stopped from Kotlin, so a stalled worker is abandoned, not interrupted: it keeps
 * its thread and native memory until the process is killed. The caller should save what it has and run nothing
 * else on the same hardware in this process.
 */
class Watchdog(private val pollMs: Long = 100, private val onPhase: (String) -> Unit = {}) {

    /** [cleanupStall] is set when the block published its value and then stalled while releasing resources. */
    class Outcome<T>(val value: T, val cleanupStall: StallException? = null)

    private class Phase(val name: String, val limitMs: Long, val deadlineNs: Long)

    class Scope<T : Any> internal constructor(private val onPhase: (String) -> Unit) {
        private val phase = AtomicReference<Phase?>(null)
        internal val published = AtomicReference<T?>(null)
        private val lock = Any()

        @Volatile
        var abandoned = false
            private set

        /** From the worker: starts a phase. Throws if the watchdog already gave up, so a late worker stops here. */
        fun enter(name: String, limitMs: Long) {
            synchronized(lock) {
                phase.get()?.let { if (abandoned) throw StallException(it.name, it.limitMs) }
                set(name, limitMs)
            }
        }

        /** From a callback thread: like [enter], but ignored (never throws) once the watchdog gave up. */
        fun advance(name: String, limitMs: Long) {
            synchronized(lock) { if (!abandoned) set(name, limitMs) }
        }

        /** The result is ready; a stall after this point only affects cleanup. */
        fun publish(value: T) {
            published.set(value)
        }

        private fun set(name: String, limitMs: Long) {
            phase.set(Phase(name, limitMs, System.nanoTime() + limitMs * 1_000_000))
            onPhase(name)
        }

        /** Marks the scope abandoned if the current phase is overdue, and returns why. */
        internal fun expire(): StallException? = synchronized(lock) {
            val p = phase.get() ?: return null
            if (System.nanoTime() - p.deadlineNs < 0) return null
            abandoned = true
            StallException(p.name, p.limitMs)
        }
    }

    /**
     * Runs [block] on a daemon thread and waits for it. [block] must call [Scope.enter] before each step that can
     * hang; time before the first call is not limited. Its exceptions are rethrown here.
     *
     * @throws StallException when a phase is overdue and no value was published.
     */
    fun <T : Any> run(block: Scope<T>.() -> T): Outcome<T> {
        val scope = Scope<T>(onPhase)
        val done = CountDownLatch(1)
        var value: T? = null
        var failure: Throwable? = null
        Thread({
            try {
                value = scope.block()
            } catch (t: Throwable) {
                failure = t
            } finally {
                done.countDown()
            }
        }, "probe-worker").apply { isDaemon = true }.start()

        while (!done.await(pollMs, TimeUnit.MILLISECONDS)) {
            val stall = scope.expire() ?: continue
            return scope.published.get()?.let { Outcome(it, stall) } ?: throw stall
        }
        failure?.let { throw it }
        return Outcome(value!!)
    }
}
