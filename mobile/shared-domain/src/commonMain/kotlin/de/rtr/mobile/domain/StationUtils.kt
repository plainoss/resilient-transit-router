package de.rtr.mobile.domain

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive

const val DEFAULT_FROM = "Schifferstadt"
const val DEFAULT_TO = "Bondorf (b Herrenberg)"

@Serializable
data class PopularRoute(
    val from: String,
    val to: String,
    val label: String,
)

val POPULAR_ROUTES: List<PopularRoute> = listOf(
    PopularRoute(from = "Schifferstadt", to = "Bondorf (b Herrenberg)", label = "Schifferstadt → Bondorf"),
    PopularRoute(from = "München Hbf", to = "Hamburg Hbf", label = "München → Hamburg"),
    PopularRoute(from = "Berlin Hbf", to = "Köln Hbf", label = "Berlin → Köln"),
    PopularRoute(from = "Freiburg (Breisgau) Hbf", to = "Berlin Hbf", label = "Freiburg → Berlin"),
    PopularRoute(from = "Frankfurt (Main) Hbf", to = "Stuttgart Hbf", label = "Frankfurt → Stuttgart"),
)

object StationUtils {
    private val RAW_STATION_ID_RE = Regex("""^e\d+:\S+$""", RegexOption.IGNORE_CASE)
    private val UNKNOWN_STATION_RE = Regex("""unknown\s+`?(from|to)`?\s+station\s+["“]?([^"”]+)["”]?""", RegexOption.IGNORE_CASE)
    private val INVALID_QUERY_PREFIX_RE = Regex("""^invalid query request:\s*""", RegexOption.IGNORE_CASE)

    private fun stripLatinAccents(ch: Char): String = when (ch) {
        'à', 'á', 'â', 'ã', 'ä', 'å', 'ā', 'ă', 'ą' -> "a"
        'ç', 'ć', 'ĉ', 'ċ', 'č' -> "c"
        'ď', 'đ' -> "d"
        'è', 'é', 'ê', 'ë', 'ē', 'ĕ', 'ė', 'ę', 'ě' -> "e"
        'ĝ', 'ğ', 'ġ', 'ģ' -> "g"
        'ĥ', 'ħ' -> "h"
        'ì', 'í', 'î', 'ï', 'ĩ', 'ī', 'ĭ', 'į', 'ı' -> "i"
        'ĵ' -> "j"
        'ķ' -> "k"
        'ĺ', 'ļ', 'ľ', 'ŀ', 'ł' -> "l"
        'ñ', 'ń', 'ņ', 'ň' -> "n"
        'ò', 'ó', 'ô', 'õ', 'ö', 'ø', 'ō', 'ŏ', 'ő' -> "o"
        'ŕ', 'ŗ', 'ř' -> "r"
        'ś', 'ŝ', 'ş', 'š', 'ß' -> if (ch == 'ß') "ss" else "s"
        'ţ', 'ť', 'ŧ' -> "t"
        'ù', 'ú', 'û', 'ü', 'ũ', 'ū', 'ŭ', 'ů', 'ű', 'ų' -> "u"
        'ŵ' -> "w"
        'ý', 'ÿ', 'ŷ' -> "y"
        'ź', 'ż', 'ž' -> "z"
        else -> if (ch.code in 0x0300..0x036F) "" else ch.toString()
    }

    /**
     * Normalize text for umlaut-free station/hotspot matching.
     * Supports both `wurzburg` and `wuerzburg` matching `Würzburg`.
     */
    fun normalizeStationFold(s: String?): String {
        if (s.isNullOrEmpty()) return ""
        val sb = StringBuilder(s.length)
        for (ch in s.lowercase()) {
            when (ch) {
                'ä' -> sb.append("ae")
                'ö' -> sb.append("oe")
                'ü' -> sb.append("ue")
                'ß' -> sb.append("ss")
                else -> sb.append(stripLatinAccents(ch))
            }
        }
        return sb.toString()
    }

    fun normalizeStationPlain(s: String?): String {
        if (s.isNullOrEmpty()) return ""
        val sb = StringBuilder(s.length)
        for (ch in s.lowercase()) {
            if (ch == 'ß') {
                sb.append("ss")
            } else {
                sb.append(stripLatinAccents(ch))
            }
        }
        return sb.toString()
    }

    fun matchesStationFilter(name: String, query: String): Boolean {
        val qRaw = query.trim().lowercase()
        if (qRaw.isEmpty()) return true
        if (name.lowercase().contains(qRaw)) return true
        val qPlain = normalizeStationPlain(qRaw)
        val qFold = normalizeStationFold(qRaw)
        val nPlain = normalizeStationPlain(name)
        val nFold = normalizeStationFold(name)
        return nPlain.contains(qPlain) || nFold.contains(qFold) || nFold.contains(qPlain) || nPlain.contains(qFold)
    }

    private val jsonParser = Json { ignoreUnknownKeys = true; isLenient = true }

    /** Convert raw `/api/route` error bodies (often JSON) into concise plain English. */
    fun extractApiErrorMessage(status: Int, body: String): String {
        if (status >= 500) return "Couldn't load connections. Try again in a moment."
        val trimmed = body.trim()
        if (trimmed.isEmpty()) return "Couldn't load connections. Try again in a moment."
        var rawMsg = trimmed
        if (trimmed.startsWith("{")) {
            val parsed = runCatching { jsonParser.parseToJsonElement(trimmed) as? JsonObject }.getOrNull()
            val msg = parsed?.get("message")?.jsonPrimitive?.contentOrNull?.trim()
            val err = parsed?.get("error")?.jsonPrimitive?.contentOrNull?.trim()
            if (!msg.isNullOrEmpty()) rawMsg = msg
            else if (!err.isNullOrEmpty()) rawMsg = err
        }
        val lower = rawMsg.lowercase()
        if ("origin and destination" in lower && "differ" in lower) {
            return "Origin and destination must be different stations."
        }
        val unknownMatch = UNKNOWN_STATION_RE.find(rawMsg)
        if (unknownMatch != null) {
            val side = if (unknownMatch.groupValues[1].equals("from", ignoreCase = true)) "origin" else "destination"
            val st = unknownMatch.groupValues[2].trim()
            return "We couldn't find the $side station “$st”. Try choosing a station from the suggestions."
        }
        val cleaned = rawMsg.replace(INVALID_QUERY_PREFIX_RE, "").replace("`", "").trim()
        if (cleaned.isEmpty() || cleaned.length > 160) {
            return "Couldn't load connections. Try again in a moment."
        }
        return cleaned.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
    }

    fun isRawStationId(raw: String?): Boolean =
        RAW_STATION_ID_RE.matches(raw?.trim().orEmpty())

    /**
     * Replaces an opaque internal station/cluster ID (e.g. `e1:4030`) with the
     * server-resolved human name (`Berlin Hbf`) whenever available.
     */
    fun displayEndpointName(raw: String, resolvedName: String? = null): String {
        if (isRawStationId(raw) && !resolvedName.isNullOrBlank() && !isRawStationId(resolvedName)) {
            return resolvedName.trim()
        }
        return raw
    }

    private val MAIN_PAREN_RE = Regex("""\s*\(Main\)\s*""")
    private val BONDORF_PAREN_RE = Regex("""\s*\(b Herrenberg\)\s*""")
    private val BREISGAU_PAREN_RE = Regex("""\s*\(Breisgau\)\s*""")
    private val MULTI_SPACE_RE = Regex("""\s{2,}""")
    private val SPACE_BEFORE_PUNCT_RE = Regex("""\s+(,|-(?!\s))""")
    private val TRAILING_COMMA_RE = Regex(""",\s*$""")
    private val TRAILING_HBF_RE = Regex(""",?\s+Hbf$""", RegexOption.IGNORE_CASE)
    private val TRAILING_HAUPTBAHNHOF_RE = Regex(""",?\s+Hauptbahnhof$""", RegexOption.IGNORE_CASE)
    private val TRAILING_BAHNHOF_RE = Regex(""",?\s+Bahnhof$""", RegexOption.IGNORE_CASE)

    fun shortHubName(name: String?): String {
        if (name.isNullOrEmpty()) return ""
        return name
            .replace(MAIN_PAREN_RE, " ")
            .replace(BONDORF_PAREN_RE, " ")
            .replace(BREISGAU_PAREN_RE, " ")
            .replace(MULTI_SPACE_RE, " ")
            .replace(SPACE_BEFORE_PUNCT_RE, "$1")
            .replace(TRAILING_COMMA_RE, "")
            .trim()
            .replace(TRAILING_HBF_RE, "")
            .replace(TRAILING_HAUPTBAHNHOF_RE, "")
            .replace(TRAILING_BAHNHOF_RE, "")
            .replace(TRAILING_COMMA_RE, "")
            .trim()
    }
}
