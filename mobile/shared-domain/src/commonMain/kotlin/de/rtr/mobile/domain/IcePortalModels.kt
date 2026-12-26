package de.rtr.mobile.domain

import kotlinx.serialization.Serializable
import kotlin.math.roundToInt

@Serializable
data class IcePortalCoordsDto(
    val latitude: Double? = null,
    val longitude: Double? = null,
)

@Serializable
data class IcePortalStatusDto(
    val speed: Double? = null,
    val gpsStatus: String? = null,
    val latitude: Double? = null,
    val longitude: Double? = null,
    val serverTime: Long? = null,
    val tzn: String? = null,
    val trainType: String? = null,
    val series: String? = null,
    val wagonClass: String? = null,
    val internet: String? = null,
)

@Serializable
data class IcePortalStopInfoDto(
    val scheduledNext: String? = null,
    val actualNext: String? = null,
    val actualLast: String? = null,
    val actualLastStarted: String? = null,
    val finalStationName: String? = null,
    val finalStationEvaNr: String? = null,
)

@Serializable
data class IcePortalStationDto(
    val evaNr: String? = null,
    val name: String? = null,
    val geocoordinates: IcePortalCoordsDto? = null,
    val coordinate: IcePortalCoordsDto? = null,
) {
    val effectiveCoords: IcePortalCoordsDto?
        get() = geocoordinates ?: coordinate
}

@Serializable
data class IcePortalTimetableDto(
    val scheduledArrivalTime: Long? = null,
    val actualArrivalTime: Long? = null,
    val scheduledDepartureTime: Long? = null,
    val actualDepartureTime: Long? = null,
    val scheduledArrivalTrack: String? = null,
    val actualArrivalTrack: String? = null,
    val scheduledDepartureTrack: String? = null,
    val actualDepartureTrack: String? = null,
)

@Serializable
data class IcePortalTrackDto(
    val scheduled: String? = null,
    val actual: String? = null,
    val changed: Boolean? = null,
)

@Serializable
data class IcePortalStopRunInfoDto(
    val status: Int? = null,
    val passed: Boolean? = null,
    val positionStatus: String? = null,
    val distance: Double? = null,
    val distanceFromStart: Double? = null,
)

@Serializable
data class IcePortalStopEntryDto(
    val station: IcePortalStationDto? = null,
    val timetable: IcePortalTimetableDto? = null,
    val track: IcePortalTrackDto? = null,
    val info: IcePortalStopRunInfoDto? = null,
)

@Serializable
data class IcePortalTripDto(
    val trainType: String? = null,
    val vzn: String? = null,
    val actualPosition: Double? = null,
    val totalDistance: Double? = null,
    val stopInfo: IcePortalStopInfoDto? = null,
    val stops: List<IcePortalStopEntryDto> = emptyList(),
)

@Serializable
data class IcePortalTripResponseDto(
    val trip: IcePortalTripDto? = null,
)

enum class OnboardGpsValidity {
    VALID,
    INVALID,
    UNKNOWN,
}

enum class OnboardInternetQuality {
    HIGH,
    MEDIUM,
    LOW,
    UNAVAILABLE,
    UNKNOWN,
}

enum class IcePortalProbeErrorKind {
    NO_WIFI_NETWORK,
    DNS_ERROR,
    TIMEOUT,
    TLS_ERROR,
    HTTP_ERROR,
    CAPTIVE_PORTAL_OR_INVALID_JSON,
    UNKNOWN_ERROR,
}

data class OnboardNextStopSummary(
    val name: String,
    val evaNr: String? = null,
    val scheduledArrivalMs: Long? = null,
    val actualArrivalMs: Long? = null,
    val delayMin: Int? = null,
    val track: String? = null,
    val trackChanged: Boolean = false,
)

data class OnboardTrainTelemetry(
    val trainLabel: String,
    val trainType: String,
    val trainNumber: String,
    val speedKmh: Double?,
    val gpsValidity: OnboardGpsValidity,
    val internetQuality: OnboardInternetQuality,
    val tzn: String? = null,
    val series: String? = null,
    val wagonClass: String? = null,
    val nextStop: OnboardNextStopSummary? = null,
    val finalStationName: String? = null,
)

data class IcePortalAnchorStop(
    val name: String,
    val evaNr: String? = null,
    val lat: Double? = null,
    val lon: Double? = null,
    val schedDepEpochSec: Long? = null,
    val actualDepEpochSec: Long? = null,
    val isTerminus: Boolean = false,
)

/**
 * Volatile in-memory onboard location snapshot — never logged or persisted.
 */
data class IcePortalStatusLocationSnapshot(
    val lat: Double?,
    val lon: Double?,
    val speedMps: Double?,
    val gpsValid: Boolean,
    val observedAtMs: Long,
)

data class IcePortalProbeResult(
    val connected: Boolean,
    val wifiBound: Boolean,
    val latencyMs: Long,
    val errorKind: IcePortalProbeErrorKind? = null,
    val httpStatus: Int? = null,
    val telemetry: OnboardTrainTelemetry? = null,
    val anchorStops: List<IcePortalAnchorStop> = emptyList(),
    val statusLocation: IcePortalStatusLocationSnapshot? = null,
)

object IcePortalDomain {
    private val MULTI_SPACE_RE = Regex("""\s+""")
    private val LEADING_TYPE_RE = Regex("""^([A-Za-z]+)[\s-]*(.+)$""")
    private val KNOWN_BRAND_PREFIX_RE = Regex(
        """^(ICE|IC|EC|ECE|TGV|THA|RJX|RJ|NJ|EN|WB|FLX|EST)([\s-]*\d.*|$)""",
        RegexOption.IGNORE_CASE,
    )

    fun normalizeEvaNr(raw: String?): String? =
        raw?.substringBefore('_')?.trim()?.takeIf { it.isNotEmpty() }

    fun normalizeTrainType(raw: String?): String {
        val cleaned = raw.orEmpty().trim().replace(MULTI_SPACE_RE, " ").uppercase()
        if (cleaned.isEmpty()) return ""
        return when {
            cleaned == "ICE SPRINTER" || cleaned == "ICE-SPRINTER" || cleaned.startsWith("ICE ") -> "ICE"
            cleaned == "IC2" || cleaned == "IC 2" || cleaned == "IC-2" -> "IC"
            else -> cleaned
        }
    }

    fun formatTrainLabel(trainType: String?, vzn: String?): String {
        val normType = normalizeTrainType(trainType)
        val rawVzn = vzn.orEmpty().trim().replace(MULTI_SPACE_RE, " ")
        if (rawVzn.isEmpty()) return normType

        if (normType.isNotEmpty()) {
            val upperVzn = rawVzn.uppercase()
            if (upperVzn.startsWith(normType)) {
                val tail = rawVzn.substring(normType.length)
                if (tail.isEmpty()) return normType
                val firstTail = tail[0]
                if (firstTail.isWhitespace() || firstTail.isDigit() || firstTail == '-') {
                    val numberPart = tail.trimStart('-', ' ')
                    return if (numberPart.isEmpty()) normType else "$normType $numberPart"
                }
            }
        }

        val brandMatch = KNOWN_BRAND_PREFIX_RE.matchEntire(rawVzn)
        if (brandMatch != null) {
            val brand = brandMatch.groupValues[1].uppercase()
            val numberPart = brandMatch.groupValues[2].trimStart('-', ' ')
            return if (numberPart.isEmpty()) brand else "$brand $numberPart"
        }

        return if (normType.isNotEmpty()) "$normType $rawVzn" else rawVzn
    }

    fun canonicalTrainKey(raw: String?): String =
        raw.orEmpty().filter { it.isLetterOrDigit() }.uppercase()

    private fun expandSlashTrainKeys(raw: String?): Set<String> {
        val cleaned = raw.orEmpty().trim().replace(MULTI_SPACE_RE, " ")
        if (cleaned.isEmpty()) return emptySet()
        val parts = cleaned.split('/').map { it.trim() }.filter { it.isNotEmpty() }
        if (parts.isEmpty()) return emptySet()
        val firstMatch = LEADING_TYPE_RE.matchEntire(parts[0])
        val inheritedPrefix = firstMatch?.groupValues?.getOrNull(1)?.uppercase().orEmpty()
        val keys = LinkedHashSet<String>(parts.size)
        parts.forEachIndexed { idx, part ->
            val candidate = if (idx > 0 && inheritedPrefix.isNotEmpty() && part[0].isDigit()) {
                "$inheritedPrefix $part"
            } else {
                part
            }
            val key = canonicalTrainKey(candidate)
            if (key.isNotEmpty()) keys.add(key)
        }
        return keys
    }

    fun matchesTrain(onboardLabel: String, routeShort: String, trainCat: String = ""): Boolean {
        val onboardKeys = expandSlashTrainKeys(onboardLabel)
        if (onboardKeys.isEmpty()) return false
        val formattedRtr = TransitProductHelper.formatTrainLabel(routeShort, trainCat)
        val rtrKeys = expandSlashTrainKeys(formattedRtr) + expandSlashTrainKeys(routeShort)
        return onboardKeys.any { it in rtrKeys }
    }

    private fun extractTrainNumber(trainType: String, vzn: String): String {
        val cleanedVzn = vzn.trim().replace(MULTI_SPACE_RE, " ")
        if (cleanedVzn.isEmpty()) return ""
        if (trainType.isNotEmpty() && cleanedVzn.uppercase().startsWith(trainType)) {
            val rest = cleanedVzn.substring(trainType.length).trimStart('-', ' ')
            if (rest.isNotEmpty()) return rest
        }
        val brandMatch = KNOWN_BRAND_PREFIX_RE.matchEntire(cleanedVzn)
        if (brandMatch != null) {
            val rest = brandMatch.groupValues[2].trimStart('-', ' ')
            if (rest.isNotEmpty()) return rest
        }
        return cleanedVzn
    }

    private fun isValidCoords(lat: Double?, lon: Double?): Boolean {
        if (lat == null || lon == null) return false
        if (!lat.isFinite() || !lon.isFinite()) return false
        if (lat !in -90.0..90.0 || lon !in -180.0..180.0) return false
        if (lat == 0.0 && lon == 0.0) return false
        return true
    }

    private fun parseGpsValidity(raw: String?): OnboardGpsValidity = when (raw?.trim()?.uppercase()) {
        "VALID" -> OnboardGpsValidity.VALID
        "INVALID" -> OnboardGpsValidity.INVALID
        else -> OnboardGpsValidity.UNKNOWN
    }

    private fun parseInternetQuality(raw: String?): OnboardInternetQuality = when (raw?.trim()?.uppercase()) {
        "HIGH" -> OnboardInternetQuality.HIGH
        "MEDIUM" -> OnboardInternetQuality.MEDIUM
        "LOW" -> OnboardInternetQuality.LOW
        "UNAVAILABLE" -> OnboardInternetQuality.UNAVAILABLE
        else -> OnboardInternetQuality.UNKNOWN
    }

    private fun resolveTrackAndChanged(entry: IcePortalStopEntryDto): Pair<String?, Boolean> {
        val tt = entry.timetable
        val tr = entry.track
        val scheduled = tt?.scheduledArrivalTrack?.takeIf { it.isNotBlank() }
            ?: tt?.scheduledDepartureTrack?.takeIf { it.isNotBlank() }
            ?: tr?.scheduled?.takeIf { it.isNotBlank() }
        val actual = tt?.actualArrivalTrack?.takeIf { it.isNotBlank() }
            ?: tt?.actualDepartureTrack?.takeIf { it.isNotBlank() }
            ?: tr?.actual?.takeIf { it.isNotBlank() }
        val display = actual ?: scheduled
        val changed = (tr?.changed == true) ||
            (scheduled != null && actual != null && !scheduled.equals(actual, ignoreCase = true))
        return display to changed
    }

    private fun toAnchorStop(entry: IcePortalStopEntryDto, isTerminus: Boolean): IcePortalAnchorStop? {
        val name = entry.station?.name?.trim()?.takeIf { it.isNotEmpty() } ?: return null
        val eva = normalizeEvaNr(entry.station.evaNr)
        val coords = entry.station.effectiveCoords
        val coordsOk = isValidCoords(coords?.latitude, coords?.longitude)
        val lat = if (coordsOk) coords?.latitude else null
        val lon = if (coordsOk) coords?.longitude else null
        val schedDepSec = entry.timetable?.scheduledDepartureTime?.let { it / 1000L }
        val actualDepSec = entry.timetable?.actualDepartureTime?.let { it / 1000L }
        return IcePortalAnchorStop(
            name = name,
            evaNr = eva,
            lat = lat,
            lon = lon,
            schedDepEpochSec = schedDepSec,
            actualDepEpochSec = actualDepSec,
            isTerminus = isTerminus,
        )
    }

    fun toTelemetryAndAnchors(
        status: IcePortalStatusDto?,
        tripResp: IcePortalTripResponseDto?,
        nowMs: Long,
    ): Triple<OnboardTrainTelemetry?, List<IcePortalAnchorStop>, IcePortalStatusLocationSnapshot?> {
        val gpsValidity = parseGpsValidity(status?.gpsStatus)
        val internetQuality = parseInternetQuality(status?.internet)
        val speedKmh = status?.speed?.takeIf { it.isFinite() && it >= 0.0 }
        val speedMps = speedKmh?.let { it / 3.6 }
        val statusCoordsValid = gpsValidity == OnboardGpsValidity.VALID &&
            isValidCoords(status?.latitude, status?.longitude)

        val statusLocation = if (status != null) {
            IcePortalStatusLocationSnapshot(
                lat = if (statusCoordsValid) status.latitude else null,
                lon = if (statusCoordsValid) status.longitude else null,
                speedMps = speedMps,
                gpsValid = statusCoordsValid,
                observedAtMs = status.serverTime ?: nowMs,
            )
        } else {
            null
        }

        val trip = tripResp?.trip
        val rawTrainType = trip?.trainType?.takeIf { it.isNotBlank() } ?: status?.trainType
        val effectiveType = normalizeTrainType(rawTrainType)
        val vzn = trip?.vzn?.trim().orEmpty()
        val trainLabel = formatTrainLabel(effectiveType, vzn)
        val trainNumber = extractTrainNumber(effectiveType, vzn)

        val stops = trip?.stops.orEmpty()
        val stopInfo = trip?.stopInfo
        val actualNextEva = normalizeEvaNr(stopInfo?.actualNext)
        val scheduledNextEva = normalizeEvaNr(stopInfo?.scheduledNext)
        val actualLastEva = normalizeEvaNr(stopInfo?.actualLast ?: stopInfo?.actualLastStarted)
        val finalEva = normalizeEvaNr(stopInfo?.finalStationEvaNr)
        val finalNameFromInfo = stopInfo?.finalStationName?.trim()?.takeIf { it.isNotEmpty() }
        val finalNameFromStops = stops.lastOrNull()?.station?.name?.trim()?.takeIf { it.isNotEmpty() }
        val finalStationName = finalNameFromInfo ?: finalNameFromStops

        val nextStopIndex = when {
            stops.isEmpty() -> -1
            actualNextEva != null -> stops.indexOfFirst { normalizeEvaNr(it.station?.evaNr) == actualNextEva }
            else -> -1
        }.let { idx ->
            if (idx >= 0) idx
            else if (scheduledNextEva != null) {
                stops.indexOfFirst { normalizeEvaNr(it.station?.evaNr) == scheduledNextEva }
            } else -1
        }.let { idx ->
            if (idx >= 0) idx
            else stops.indexOfFirst { it.info?.passed == false }
        }.let { idx ->
            if (idx >= 0) idx
            else stops.indexOfFirst { entry ->
                val tt = entry.timetable
                val ts = tt?.actualArrivalTime ?: tt?.scheduledArrivalTime ?: tt?.actualDepartureTime ?: tt?.scheduledDepartureTime
                ts != null && ts >= nowMs
            }
        }

        val nextStopSummary = if (nextStopIndex in stops.indices) {
            val entry = stops[nextStopIndex]
            val name = entry.station?.name?.trim()?.takeIf { it.isNotEmpty() }
            if (name != null) {
                val tt = entry.timetable
                val schedArr = tt?.scheduledArrivalTime
                val actualArr = tt?.actualArrivalTime
                val delayMin = if (schedArr != null && actualArr != null) {
                    ((actualArr - schedArr) / 60_000.0).roundToInt()
                } else {
                    null
                }
                val (track, trackChanged) = resolveTrackAndChanged(entry)
                OnboardNextStopSummary(
                    name = name,
                    evaNr = normalizeEvaNr(entry.station.evaNr),
                    scheduledArrivalMs = schedArr,
                    actualArrivalMs = actualArr,
                    delayMin = delayMin,
                    track = track,
                    trackChanged = trackChanged,
                )
            } else {
                null
            }
        } else {
            null
        }

        val hasAnyTelemetrySignal = trainLabel.isNotEmpty() ||
            !status?.tzn.isNullOrBlank() ||
            speedKmh != null ||
            stops.isNotEmpty()

        val telemetry = if (hasAnyTelemetrySignal) {
            OnboardTrainTelemetry(
                trainLabel = trainLabel,
                trainType = effectiveType,
                trainNumber = trainNumber,
                speedKmh = speedKmh,
                gpsValidity = gpsValidity,
                internetQuality = internetQuality,
                tzn = status?.tzn?.trim()?.takeIf { it.isNotEmpty() },
                series = status?.series?.trim()?.takeIf { it.isNotEmpty() },
                wagonClass = status?.wagonClass?.trim()?.takeIf { it.isNotEmpty() },
                nextStop = nextStopSummary,
                finalStationName = finalStationName,
            )
        } else {
            null
        }

        val anchorStops = buildList {
            if (stops.isEmpty()) return@buildList
            val seenKeys = HashSet<String>()

            fun isStopTerminus(index: Int, entry: IcePortalStopEntryDto): Boolean {
                if (index == stops.lastIndex) return true
                val eva = normalizeEvaNr(entry.station?.evaNr)
                if (finalEva != null && eva != null && eva == finalEva) return true
                return false
            }

            fun addIfPresent(index: Int) {
                if (index !in stops.indices) return
                val entry = stops[index]
                val anchor = toAnchorStop(entry, isTerminus = isStopTerminus(index, entry)) ?: return
                val dedupKey = "${anchor.evaNr.orEmpty()}|${anchor.name.lowercase()}"
                if (seenKeys.add(dedupKey)) {
                    add(anchor)
                }
            }

            val lastPassedIdx = when {
                actualLastEva != null -> stops.indexOfFirst { normalizeEvaNr(it.station?.evaNr) == actualLastEva }
                else -> -1
            }.let { idx ->
                if (idx >= 0) idx
                else if (nextStopIndex > 0) nextStopIndex - 1
                else stops.indexOfLast { it.info?.passed == true }
            }

            // 1. Last passed stop (if non-terminus)
            if (lastPassedIdx in stops.indices && !isStopTerminus(lastPassedIdx, stops[lastPassedIdx])) {
                addIfPresent(lastPassedIdx)
            }
            // 2. Next upcoming stop (if non-terminus)
            if (nextStopIndex in stops.indices && !isStopTerminus(nextStopIndex, stops[nextStopIndex])) {
                addIfPresent(nextStopIndex)
            }
            // 3. Earlier passed intermediate stops (nearest first)
            if (lastPassedIdx > 0) {
                for (i in (lastPassedIdx - 1) downTo 0) {
                    if (!isStopTerminus(i, stops[i])) {
                        addIfPresent(i)
                    }
                }
            }
            // 4. Remaining non-terminus stops
            for (i in stops.indices) {
                if (!isStopTerminus(i, stops[i])) {
                    addIfPresent(i)
                }
            }
            // 5. Terminus fallback (marked isTerminus = true)
            for (i in stops.indices) {
                addIfPresent(i)
            }
        }

        return Triple(telemetry, anchorStops, statusLocation)
    }
}
