package io.github.kakasolg.truthprobe

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Typeface
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.io.File

/**
 * Single-screen diagnostic Activity (zero permissions, no overlays).
 *
 * ADB CLI automation:
 *   adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity \
 *     --es model_path /data/local/tmp/model.tflite --ez auto_run true
 */
class MainActivity : Activity() {

    companion object {
        private const val TAG = "TruthProbe"
        private const val EXTRA_MODEL_PATH = "model_path"
        private const val EXTRA_AUTO_RUN = "auto_run"
        private const val DEFAULT_MODEL_PATH = "/data/local/tmp/model.tflite"
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private lateinit var pathInput: EditText
    private lateinit var runButton: Button
    private lateinit var copyButton: Button
    private lateinit var outputView: TextView

    private var lastMarkdown: String = ""
    private var running: Boolean = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val dp = resources.displayMetrics.density
        val pad = (16 * dp).toInt()

        pathInput = EditText(this).apply {
            hint = DEFAULT_MODEL_PATH
            setText(DEFAULT_MODEL_PATH)
            setSingleLine(true)
        }
        runButton = Button(this).apply {
            text = "Run Truth Probe"
            setOnClickListener { startProbe(pathInput.text.toString().trim()) }
        }
        copyButton = Button(this).apply {
            text = "Copy Markdown Report"
            isEnabled = false
            setOnClickListener { copyMarkdown() }
        }
        outputView = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 12f
            text = "Place a .tflite or .litertlm model at /data/local/tmp/model.tflite (or assets/model.tflite) and tap Run Truth Probe."
        }

        val buttonRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(runButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(copyButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        }
        val scrollBox = ScrollView(this).apply {
            addView(HorizontalScrollView(this@MainActivity).apply { addView(outputView) })
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
            addView(pathInput)
            addView(buttonRow)
            addView(scrollBox, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        }
        setContentView(root)

        handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    private fun handleIntent(intent: Intent?) {
        val extraPath = intent?.getStringExtra(EXTRA_MODEL_PATH)?.takeIf { it.isNotBlank() }
        if (extraPath != null) pathInput.setText(extraPath)
        if (intent?.getBooleanExtra(EXTRA_AUTO_RUN, false) == true) {
            startProbe(pathInput.text.toString().trim())
        }
    }

    private fun startProbe(rawPath: String) {
        if (running) return
        val modelFile = resolveModelFile(rawPath)
        if (modelFile == null) {
            outputView.text = "Model file not found: $rawPath\nPush with: adb push model.tflite /data/local/tmp/model.tflite"
            return
        }

        running = true
        runButton.isEnabled = false
        copyButton.isEnabled = false
        val stages = if (modelFile.name.endsWith(".litertlm", ignoreCase = true)) {
            "3-stage Truth Probe on ${modelFile.name}...\n(CPU -> GPU -> NPU Explicit, LiteRT-LM EmbeddingEngine)"
        } else {
            "4-stage Truth Probe on ${modelFile.name}...\n(CPU 4T -> GPU Default -> GPU FP32 -> NPU Explicit)"
        }
        outputView.text = "Running $stages"

        val runner = TruthProbeRunner(
            cacheDir = cacheDir,
            nativeLibraryDir = applicationInfo.nativeLibraryDir,
        )
        scope.launch {
            try {
                val report = runner.run(modelFile)
                val md = report.toMarkdown()
                val json = report.toJson()
                lastMarkdown = md
                outputView.text = md
                copyButton.isEnabled = true

                // Emit both Markdown and JSON to Logcat for ADB/CI parsing
                Log.i(TAG, "\n$md")
                Log.i(TAG, "JSON: $json")
            } catch (t: Throwable) {
                val msg = "Probe aborted: ${t::class.java.simpleName}: ${t.message}"
                outputView.text = msg
                Log.e(TAG, msg, t)
            } finally {
                running = false
                runButton.isEnabled = true
            }
        }
    }

    /**
     * Resolves an absolute file path first; if missing, checks assets/<filename> and copies once to cacheDir.
     */
    private fun resolveModelFile(path: String): File? {
        val direct = File(path)
        if (direct.exists() && direct.isFile) return direct

        val assetName = direct.name
        val cached = File(cacheDir, assetName)
        return runCatching {
            assets.open(assetName).use { input ->
                cached.outputStream().use { output -> input.copyTo(output) }
            }
            cached
        }.getOrNull()
    }

    private fun copyMarkdown() {
        if (lastMarkdown.isEmpty()) return
        val cm = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("LiteRT Truth Probe Report", lastMarkdown))
        Toast.makeText(this, "Markdown report copied", Toast.LENGTH_SHORT).show()
    }
}
