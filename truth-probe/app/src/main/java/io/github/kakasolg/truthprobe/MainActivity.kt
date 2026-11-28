package io.github.kakasolg.truthprobe

import android.content.Intent
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.lifecycle.lifecycleScope

/**
 * Single-screen diagnostic tool (zero permissions, no overlays).
 *
 * ADB / CI automation (every extra is optional except auto_run):
 *   adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity \
 *     --es model_path /data/local/tmp/model.tflite \
 *     --es inputs_npz /data/local/tmp/inputs.npz \
 *     --es reference_npz /data/local/tmp/reference.npz \
 *     --ei threads 4 --ei runs 5 --ez auto_run true
 * For a .litertlm model, --es text "..." sets the text LiteRT-LM embeds.
 * --es baseline_model <file> runs the CPU stage on that file instead (for NPU-only model files).
 * --es kind classifier compares a .tflite output as class scores (top-1, top-5, KL); default embedding.
 * --es kind llm runs a .litertlm LLM greedily on fixed prompts and compares text and speed with CPU.
 * --es stages gpu_default,gpu_fp32,npu limits the backends (CPU always runs).
 * LLM mode: --es gpu_ir_model on|off|default, --ez benchmark false, --ei warmup 0, and the time limits
 * --ei init_timeout_s / first_token_timeout_s / generation_timeout_s. --ez fresh_cache true clears a backend's
 * compile cache first (.litertlm). A misspelled value stops the request instead of falling back to a default.
 * Results go to Logcat (tag TruthProbe: Markdown, "JSON: ...", "SAVED: <dir>") and to
 * /sdcard/Android/data/io.github.kakasolg.truthprobe/files/runs/<timestamp>/, written while the run goes.
 */
class MainActivity : ComponentActivity() {

    companion object {
        private const val EXTRA_MODEL_PATH = "model_path"
        private const val EXTRA_INPUTS_NPZ = "inputs_npz"
        private const val EXTRA_REFERENCE_NPZ = "reference_npz"
        private const val EXTRA_TEXT = "text"
        private const val EXTRA_KIND = "kind"
        private const val EXTRA_BASELINE_MODEL = "baseline_model"
        private const val EXTRA_THREADS = "threads"
        private const val EXTRA_RUNS = "runs"
        private const val EXTRA_STAGES = "stages"
        private const val EXTRA_AUTO_RUN = "auto_run"
        private const val EXTRA_GPU_IR_MODEL = "gpu_ir_model"
        private const val EXTRA_BENCHMARK = "benchmark"
        private const val EXTRA_WARMUP = "warmup"
        private const val EXTRA_FRESH_CACHE = "fresh_cache"
        private const val EXTRA_INIT_TIMEOUT = "init_timeout_s"
        private const val EXTRA_FIRST_TOKEN_TIMEOUT = "first_token_timeout_s"
        private const val EXTRA_GENERATION_TIMEOUT = "generation_timeout_s"

        private val OPTION_EXTRAS = listOf(
            EXTRA_GPU_IR_MODEL, EXTRA_BENCHMARK, EXTRA_WARMUP, EXTRA_FRESH_CACHE,
            EXTRA_INIT_TIMEOUT, EXTRA_FIRST_TOKEN_TIMEOUT, EXTRA_GENERATION_TIMEOUT,
        )
        private val ALL_EXTRAS = OPTION_EXTRAS + listOf(
            EXTRA_MODEL_PATH, EXTRA_INPUTS_NPZ, EXTRA_REFERENCE_NPZ, EXTRA_TEXT, EXTRA_KIND, EXTRA_BASELINE_MODEL,
            EXTRA_THREADS, EXTRA_RUNS, EXTRA_STAGES, EXTRA_AUTO_RUN,
        )
    }

    private lateinit var controller: ProbeController

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        controller = ProbeController(applicationContext, lifecycleScope)
        setContent { TruthProbeTheme { ProbeScreen(controller) } }
        handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(intent: Intent?) {
        if (intent == null) return
        val autoRun = intent.getBooleanExtra(EXTRA_AUTO_RUN, false)
        // Do not mutate controller paths/settings while a probe is already running.
        if (controller.busy && ALL_EXTRAS.any(intent::hasExtra)) {
            Log.w(ProbeController.TAG, "A run is in progress: this intent's extras were ignored.")
            return
        }
        // Validate every text value before changing anything, so a typo cannot start a run with defaults.
        val kind: ProbeKind
        val stages: Set<Stage>
        val gpuIrModel: Boolean?
        try {
            kind = Extras.kind(intent.getStringExtra(EXTRA_KIND))
            stages = Extras.stages(intent.getStringExtra(EXTRA_STAGES))
            gpuIrModel = Extras.gpuIrModel(intent.getStringExtra(EXTRA_GPU_IR_MODEL))
        } catch (e: IllegalArgumentException) {
            controller.reject("Intent ignored: ${e.message}")
            return
        }
        intent.getStringExtra(EXTRA_MODEL_PATH)?.takeIf { it.isNotBlank() }?.let { controller.setPath(FileSlot.MODEL, it) }
        // An auto-run resets optional extras that were not supplied, so an earlier run's settings do not leak in.
        if (intent.hasExtra(EXTRA_INPUTS_NPZ) || autoRun) {
            controller.setPath(FileSlot.INPUTS, intent.getStringExtra(EXTRA_INPUTS_NPZ).orEmpty())
        }
        if (intent.hasExtra(EXTRA_REFERENCE_NPZ) || autoRun) {
            controller.setPath(FileSlot.REFERENCE, intent.getStringExtra(EXTRA_REFERENCE_NPZ).orEmpty())
        }
        if (intent.hasExtra(EXTRA_BASELINE_MODEL) || autoRun) {
            controller.setPath(FileSlot.BASELINE, intent.getStringExtra(EXTRA_BASELINE_MODEL).orEmpty())
        }
        if (intent.hasExtra(EXTRA_KIND) || autoRun) controller.selectKind(kind)
        if (intent.hasExtra(EXTRA_TEXT) || autoRun) {
            controller.probeText = intent.getStringExtra(EXTRA_TEXT)?.takeIf { it.isNotBlank() } ?: DEFAULT_PROBE_TEXT
        }
        if (intent.hasExtra(EXTRA_THREADS) || autoRun) {
            controller.threads = intent.getIntExtra(EXTRA_THREADS, 4).coerceIn(1, 8)
        }
        if (intent.hasExtra(EXTRA_RUNS) || autoRun) {
            controller.measureRuns = intent.getIntExtra(EXTRA_RUNS, 5).coerceIn(1, 100)
        }
        if (intent.hasExtra(EXTRA_STAGES) || autoRun) controller.stages = stages
        if (OPTION_EXTRAS.any(intent::hasExtra) || autoRun) {
            val d = ProbeConfig()
            fun seconds(extra: String, default: Int) = intent.getIntExtra(extra, default).coerceIn(1, 3600)
            controller.options = d.copy(
                gpuIrModel = gpuIrModel,
                benchmark = intent.getBooleanExtra(EXTRA_BENCHMARK, d.benchmark),
                warmupRuns = intent.getIntExtra(EXTRA_WARMUP, d.warmupRuns).coerceIn(0, 5),
                freshCache = intent.getBooleanExtra(EXTRA_FRESH_CACHE, d.freshCache),
                initTimeoutS = seconds(EXTRA_INIT_TIMEOUT, d.initTimeoutS),
                firstTokenTimeoutS = seconds(EXTRA_FIRST_TOKEN_TIMEOUT, d.firstTokenTimeoutS),
                generationTimeoutS = seconds(EXTRA_GENERATION_TIMEOUT, d.generationTimeoutS),
            )
        }
        if (autoRun) controller.run() else if (intent.hasExtra(EXTRA_MODEL_PATH)) controller.check()
    }
}
