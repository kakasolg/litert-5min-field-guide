package io.github.kakasolg.truthprobe

import android.content.Context
import android.net.Uri
import android.os.Build
import android.provider.OpenableColumns
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

enum class FileSlot { MODEL, BASELINE, INPUTS, REFERENCE }

/** One row of the run timeline: waiting, running, or finished with a result. */
data class StageRow(val name: String, val running: Boolean = false, val result: ProbeBackendResult? = null)

/** UI state and actions. Lives as long as the Activity (config changes are handled in the manifest). */
class ProbeController(private val context: Context, private val scope: CoroutineScope) {

    companion object {
        const val TAG = "TruthProbe"
        const val DEFAULT_MODEL_PATH = "/data/local/tmp/model.tflite"

        /** Set once a backend stalls: its native call is still running, so this process must not start another run. */
        @Volatile
        private var stalledInThisProcess: String? = null
    }

    val device: String = "${Build.MANUFACTURER} ${Build.MODEL} (${Build.HARDWARE})"
    val socLine: String = listOf(Build.SOC_MANUFACTURER, Build.SOC_MODEL)
        .filter { it.isNotBlank() && it != Build.UNKNOWN }.joinToString(" ")

    var modelPath by mutableStateOf(DEFAULT_MODEL_PATH)
        private set
    var inputsPath by mutableStateOf("")
        private set
    var referencePath by mutableStateOf("")
        private set
    var baselinePath by mutableStateOf("")
        private set

    var probeText by mutableStateOf(DEFAULT_PROBE_TEXT)
    var kind by mutableStateOf(ProbeKind.EMBEDDING)
        private set

    fun selectKind(k: ProbeKind) {
        kind = k
        preflight = null
    }
    val isLiteRtLm: Boolean get() = modelPath.trim().endsWith(".litertlm", ignoreCase = true)

    var threads by mutableStateOf(4)
    var measureRuns by mutableStateOf(5)
    var stages by mutableStateOf(Stage.entries.toSet())

    /** Retest options, set through adb extras only; [ProbeConfig] documents them. */
    var options = ProbeConfig()

    var busyMessage by mutableStateOf<String?>(null)
        private set
    var preflight by mutableStateOf<Preflight?>(null)
        private set
    var running by mutableStateOf(false)
        private set
    val rows = mutableStateListOf<StageRow>()
    var report by mutableStateOf<TruthProbeReport?>(null)
        private set
    var savedDir by mutableStateOf<String?>(null)
        private set
    var error by mutableStateOf<String?>(null)
        private set

    private var job: Job? = null

    val busy: Boolean get() = running || busyMessage != null

    fun setPath(slot: FileSlot, value: String) {
        when (slot) {
            FileSlot.MODEL -> modelPath = value
            FileSlot.INPUTS -> inputsPath = value
            FileSlot.REFERENCE -> referencePath = value
            FileSlot.BASELINE -> baselinePath = value
        }
        preflight = null
        error = null
    }

    /** Shows why a request was not carried out, for example a misspelled adb extra. */
    fun reject(message: String) {
        error = message
        Log.e(TAG, message)
    }

    fun toggleStage(stage: Stage) {
        if (stage == Stage.CPU) return
        stages = if (stage in stages) stages - stage else stages + stage
        preflight = null
    }

    private fun runner() = TruthProbeRunner(
        cacheDir = context.cacheDir,
        nativeLibraryDir = context.applicationInfo.nativeLibraryDir,
        config = options.copy(
            threads = threads, measureRuns = measureRuns, stages = stages,
            text = probeText.ifBlank { DEFAULT_PROBE_TEXT },
            kind = kind,
        ),
    )

    private fun fileOrNull(path: String): File? = path.trim().takeIf { it.isNotEmpty() }?.let(::File)

    /** Copies a picked document into the app cache so LiteRT can open it by path (no storage permission). */
    fun importDocument(slot: FileSlot, uri: Uri) {
        if (busy) return
        job = scope.launch {
            val name = displayName(uri) ?: "picked_${slot.name.lowercase()}"
            busyMessage = "Copying $name…"
            try {
                val dest = withContext(Dispatchers.IO) {
                    val dir = File(context.cacheDir, "picked/${slot.name.lowercase()}").apply {
                        deleteRecursively(); mkdirs()
                    }
                    File(dir, name).also { out ->
                        context.contentResolver.openInputStream(uri)!!.use { input ->
                            out.outputStream().use { input.copyTo(it, 1 shl 20) }
                        }
                    }
                }
                setPath(slot, dest.absolutePath)
                if (slot == FileSlot.MODEL || preflight == null) check()
            } catch (t: Throwable) {
                error = "Could not copy $name: ${t.message}"
            } finally {
                busyMessage = null
            }
        }
    }

    private fun displayName(uri: Uri): String? = runCatching {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull()?.replace('/', '_')

    fun check() {
        if (running) return
        job = scope.launch {
            busyMessage = "Checking model…"
            error = null
            try {
                preflight = runner().preflight(
                    File(modelPath.trim()), fileOrNull(inputsPath), fileOrNull(referencePath), fileOrNull(baselinePath),
                )
            } catch (t: Throwable) {
                error = "Check failed: ${t::class.java.simpleName}: ${t.message}"
            } finally {
                busyMessage = null
            }
        }
    }

    fun run() {
        if (busy) return
        stalledInThisProcess?.let {
            reject("$it stalled in an earlier run and may still hold the GPU. Force-stop the app, then run again.")
            return
        }
        job = scope.launch {
            running = true
            error = null
            report = null
            savedDir = null
            rows.clear()
            var journal: RunJournal? = null
            try {
                val runner = runner()
                busyMessage = "Checking model…"
                val pf = runner.preflight(
                    File(modelPath.trim()), fileOrNull(inputsPath), fileOrNull(referencePath), fileOrNull(baselinePath),
                )
                preflight = pf
                busyMessage = null
                if (!pf.canRun) {
                    error = "Fix the problems in Model check before running."
                    Log.e(TAG, "Preflight failed: ${pf.problems.joinToString("; ")}")
                    return@launch
                }
                rows.addAll(pf.stageNames.map { StageRow(it) })
                // The run folder exists before the first backend, so a stall or crash leaves evidence in it.
                val dir = withContext(Dispatchers.IO) {
                    runCatching { Report.newRunDir(context.getExternalFilesDir(null) ?: context.filesDir) }.getOrNull()
                }
                journal = dir?.let(::RunJournal)
                dir?.let { Log.i(TAG, "RUN DIR: ${it.absolutePath}") }
                val r = runner.run(
                    File(modelPath.trim()), fileOrNull(inputsPath), fileOrNull(referencePath), device,
                    fileOrNull(baselinePath), journal,
                ) { event ->
                    withContext(Dispatchers.Main) {
                        when (event) {
                            is ProbeEvent.StageStarted -> rows[event.index] = rows[event.index].copy(running = true)
                            is ProbeEvent.StageFinished -> rows[event.index] = StageRow(event.result.backendName, result = event.result)
                        }
                    }
                }
                report = r
                r.stalledStage?.let {
                    stalledInThisProcess = it
                    error = "$it stalled. The report is saved; force-stop the app before running again."
                }
                val md = Report.markdown(r)
                val json = Report.json(r)
                val saved = dir != null && withContext(Dispatchers.IO) { runCatching { Report.write(dir, r) }.isSuccess }
                journal?.log(if (saved) "run complete" else "final report could not be written")
                savedDir = dir?.takeIf { saved }?.absolutePath
                // Markdown, JSON and the saved folder also go to Logcat for adb / CI parsing.
                Log.i(TAG, "\n$md")
                Log.i(TAG, "JSON: $json")
                savedDir?.let { Log.i(TAG, "SAVED: $it") }
            } catch (t: Throwable) {
                error = "Probe aborted: ${t::class.java.simpleName}: ${t.message}"
                journal?.log(error!!)
                Log.e(TAG, error!!, t)
            } finally {
                busyMessage = null
                running = false
            }
        }
    }
}
