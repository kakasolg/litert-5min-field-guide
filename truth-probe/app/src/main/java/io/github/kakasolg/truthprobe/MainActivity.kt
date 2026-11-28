package io.github.kakasolg.truthprobe

import android.content.Intent
import android.os.Bundle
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
 * Results go to Logcat (tag TruthProbe: Markdown, "JSON: ...", "SAVED: <dir>") and to
 * /sdcard/Android/data/io.github.kakasolg.truthprobe/files/runs/<timestamp>/.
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
        if (controller.busy && (autoRun || intent.hasExtra(EXTRA_MODEL_PATH))) return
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
        if (intent.hasExtra(EXTRA_KIND) || autoRun) {
            val parsed = intent.getStringExtra(EXTRA_KIND)?.let { k ->
                ProbeKind.entries.firstOrNull { it.name.equals(k, ignoreCase = true) }
            }
            controller.selectKind(parsed ?: ProbeKind.EMBEDDING)
        }
        if (intent.hasExtra(EXTRA_TEXT) || autoRun) {
            controller.probeText = intent.getStringExtra(EXTRA_TEXT)?.takeIf { it.isNotBlank() } ?: DEFAULT_PROBE_TEXT
        }
        if (intent.hasExtra(EXTRA_THREADS) || autoRun) {
            controller.threads = intent.getIntExtra(EXTRA_THREADS, 4).coerceIn(1, 8)
        }
        if (intent.hasExtra(EXTRA_RUNS) || autoRun) {
            controller.measureRuns = intent.getIntExtra(EXTRA_RUNS, 5).coerceIn(1, 100)
        }
        if (intent.hasExtra(EXTRA_STAGES) || autoRun) {
            val parsed = intent.getStringExtra(EXTRA_STAGES)?.split(',')?.mapNotNull { token ->
                Stage.entries.firstOrNull { it.name.equals(token.trim(), ignoreCase = true) }
            }?.toSet()
            controller.stages = if (parsed.isNullOrEmpty()) Stage.entries.toSet() else parsed + Stage.CPU
        }
        if (autoRun) controller.run() else if (intent.hasExtra(EXTRA_MODEL_PATH)) controller.check()
    }
}
