package de.rtr.mobile.network

import de.rtr.mobile.domain.BerlinClock
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.serialization.json.Json

val RtrJson: Json = Json {
    ignoreUnknownKeys = true
    isLenient = false
}

object EndpointDefaults {
    const val DEBUG_TAILSCALE_URL = "http://100.83.241.12:8084"
    const val DEBUG_AVD_HOST_URL = "http://10.0.2.2:8084"
    const val DEBUG_LOCALHOST_URL = "http://127.0.0.1:8084"
    const val RELEASE_DEFAULT_URL = "https://"

    fun defaultUrl(isDebug: Boolean): String =
        if (isDebug) DEBUG_TAILSCALE_URL else RELEASE_DEFAULT_URL

    fun normalize(raw: String): String =
        raw.trim().trimEnd('/')

    fun validateEndpoint(raw: String, isDebug: Boolean): String? {
        val trimmed = normalize(raw)
        if (trimmed.isEmpty()) return "Server URL cannot be empty."
        val lower = trimmed.lowercase()
        return if (isDebug) {
            if (!lower.startsWith("https://") && !lower.startsWith("http://")) {
                "URL must start with https:// or http://"
            } else null
        } else {
            if (!lower.startsWith("https://")) {
                "Release builds require HTTPS (cleartext http:// is disabled)."
            } else null
        }
    }
}

interface EndpointProvider {
    val baseUrl: String
    val isDebug: Boolean
}

class MutableEndpointProvider(
    initialUrl: String = EndpointDefaults.DEBUG_TAILSCALE_URL,
    override val isDebug: Boolean = true,
) : EndpointProvider {
    private val _baseUrlFlow = MutableStateFlow(EndpointDefaults.normalize(initialUrl))
    val baseUrlFlow: StateFlow<String> = _baseUrlFlow.asStateFlow()

    override val baseUrl: String
        get() = _baseUrlFlow.value

    fun updateBaseUrl(raw: String): Boolean {
        if (EndpointDefaults.validateEndpoint(raw, isDebug) != null) return false
        _baseUrlFlow.value = EndpointDefaults.normalize(raw)
        return true
    }
}

enum class DiagnosticCategory {
    HTTP,
    SSE,
    SYNC,
    CACHE,
    LOCATION_STATE,
    ONBOARD_WIFI,
}

data class DiagnosticEntry(
    val timestampMs: Long,
    val category: DiagnosticCategory,
    val summary: String,
)

/**
 * Redacted in-memory diagnostic ring buffer. Never logs GPS coordinates or PII.
 */
class RedactedDiagnosticLog(private val maxEntries: Int = 200) {
    private val entries = ArrayDeque<DiagnosticEntry>(maxEntries)
    private val _snapshot = MutableStateFlow<List<DiagnosticEntry>>(emptyList())
    val snapshot: StateFlow<List<DiagnosticEntry>> = _snapshot.asStateFlow()

    private val coordQueryParamRe = Regex("""([?&](?:lat|lon)=)[^&\s]+""", RegexOption.IGNORE_CASE)
    private val sensitiveFieldKvRe = Regex(
        """(["']?(?:latitude|longitude|speed|speedMps)["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|-?\d+(?:\.\d+)?)""",
        RegexOption.IGNORE_CASE,
    )
    private val shortCoordKvRe = Regex(
        """(\b(?:lat|lon)\b\s*[:=]\s*)-?\d+(?:\.\d+)?""",
        RegexOption.IGNORE_CASE,
    )

    fun redact(text: String): String {
        val step1 = coordQueryParamRe.replace(text, "$1[REDACTED]")
        val step2 = sensitiveFieldKvRe.replace(step1, "$1[REDACTED]")
        return shortCoordKvRe.replace(step2, "$1[REDACTED]")
    }

    fun record(
        category: DiagnosticCategory,
        summary: String,
        timestampMs: Long = BerlinClock.nowMs(),
    ) {
        val clean = redact(summary)
        if (entries.size >= maxEntries) {
            entries.removeFirst()
        }
        entries.addLast(DiagnosticEntry(timestampMs = timestampMs, category = category, summary = clean))
        _snapshot.value = entries.toList()
    }

    fun clear() {
        entries.clear()
        _snapshot.value = emptyList()
    }
}
