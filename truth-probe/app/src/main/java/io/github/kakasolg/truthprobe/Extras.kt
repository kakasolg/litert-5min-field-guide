package io.github.kakasolg.truthprobe

/**
 * Parses the text values of the adb intent extras. A misspelled value is an error rather than a silent default:
 * `stages=gpu_fp23` must not quietly run every backend.
 */
object Extras {

    /** Comma-separated stage names; absent means all. CPU, the baseline, is always included. */
    fun stages(value: String?): Set<Stage> {
        if (value == null) return Stage.entries.toSet()
        val tokens = value.split(',').map { it.trim() }.filter { it.isNotEmpty() }
        require(tokens.isNotEmpty()) { "stages is empty" }
        return tokens.map { token ->
            requireNotNull(Stage.entries.firstOrNull { it.name.equals(token, ignoreCase = true) }) {
                "Unknown stage '$token' (use ${Stage.entries.joinToString { it.name.lowercase() }})"
            }
        }.toSet() + Stage.CPU
    }

    fun kind(value: String?): ProbeKind {
        if (value == null) return ProbeKind.EMBEDDING
        return requireNotNull(ProbeKind.entries.firstOrNull { it.name.equals(value.trim(), ignoreCase = true) }) {
            "Unknown kind '$value' (use ${ProbeKind.entries.joinToString { it.name.lowercase() }})"
        }
    }

    /** `on`, `off`, or `default` (also absent): null leaves the runtime's own choice. */
    fun gpuIrModel(value: String?): Boolean? = when (value?.trim()?.lowercase()) {
        null, "default" -> null
        "on" -> true
        "off" -> false
        else -> throw IllegalArgumentException("Unknown gpu_ir_model '$value' (use on, off, default)")
    }
}
