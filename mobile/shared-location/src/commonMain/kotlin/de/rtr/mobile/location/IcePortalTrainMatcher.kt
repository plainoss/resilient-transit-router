package de.rtr.mobile.location

import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.IcePortalAnchorStop
import de.rtr.mobile.domain.IcePortalDomain
import de.rtr.mobile.domain.IcePortalProbeResult
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.StationUtils
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class IcePortalTrainMatcher(
    private val lookup: ModeBTransitLookup,
) {
    companion object {
        const val ANCHOR_NEARBY_RADIUS_M = 2_000.0
        const val ANCHOR_STATION_LIMIT = 3
        const val MAX_ANCHOR_STOPS = 2
        const val DEPARTURE_LOOKBACK_SEC = 300L
        const val DEPARTURE_WINDOW_MIN = 180
        const val DEPARTURE_LIMIT = 100
        const val TIME_MATCH_TOLERANCE_SEC = 1_800L
        const val CONFIDENCE_TRAIN_AND_CORROBORATED = 0.98
        const val CONFIDENCE_TRAIN_ONLY = 0.90
    }

    suspend fun matchOnboardTrain(
        probe: IcePortalProbeResult,
        nowMs: Long,
    ): ModeBMatchResult {
        val telemetry = probe.telemetry
        if (!probe.connected || telemetry == null || telemetry.trainLabel.isBlank()) {
            return ModeBMatchResult(
                primaryMatch = null,
                candidates = emptyList(),
                abstainReason = null,
                searchedRadiusM = 0.0,
                matchSource = ModeBMatchSource.WIFI_ON_ICE,
                onboardTelemetry = telemetry,
            )
        }

        val nonTerminalAnchors = probe.anchorStops
            .filter { !it.isTerminus }
            .take(MAX_ANCHOR_STOPS)

        if (nonTerminalAnchors.isEmpty()) {
            return ModeBMatchResult(
                primaryMatch = null,
                candidates = emptyList(),
                abstainReason = null,
                searchedRadiusM = 0.0,
                matchSource = ModeBMatchSource.WIFI_ON_ICE,
                onboardTelemetry = telemetry,
            )
        }

        var searchedRadiusM = 0.0
        val seenStationIds = HashSet<String>()
        val bestByTripId = LinkedHashMap<String, ScoredOnboardCandidate>()

        nonTerminalAnchors.forEachIndexed { anchorIdx, anchor ->
            val (station, radiusUsed) = resolveAnchorStation(anchor)
            searchedRadiusM = max(searchedRadiusM, radiusUsed)
            if (station == null || !seenStationIds.add(station.id)) {
                return@forEachIndexed
            }

            val schedDep = anchor.schedDepEpochSec
            val actualDep = anchor.actualDepEpochSec
            val refDepSec = when {
                schedDep != null && actualDep != null -> min(schedDep, actualDep)
                schedDep != null -> schedDep
                actualDep != null -> actualDep
                else -> nowMs / 1000L
            }
            val fromTs = refDepSec - DEPARTURE_LOOKBACK_SEC

            val board = lookup.getDepartures(
                stationId = station.id,
                fromTs = fromTs,
                windowMin = DEPARTURE_WINDOW_MIN,
                limit = DEPARTURE_LIMIT,
            ) ?: return@forEachIndexed

            val stationRank = stationNameMatchRank(station.name, anchor.name)
            val onboardTerminus = telemetry.finalStationName?.trim().orEmpty()

            fun collectMatches(departures: List<DepartureItem>): Int {
                var matchedCount = 0
                for (dep in departures) {
                    if (dep.liveCanceled) continue
                    if (!IcePortalDomain.matchesTrain(telemetry.trainLabel, dep.routeShort, dep.trainCat)) continue
                    matchedCount++

                    val terminusMatches = onboardTerminus.isNotEmpty() &&
                        dep.terminusName.isNotBlank() &&
                        stationNameMatchRank(dep.terminusName, onboardTerminus) <= 1

                    val depEffSec = dep.depRt ?: dep.depSched
                    val diffs = buildList {
                        actualDep?.let { add(abs(depEffSec - it)) }
                        schedDep?.let {
                            add(abs(dep.depSched - it))
                            add(abs(depEffSec - it))
                        }
                    }
                    val anchorDepDiffSec = diffs.minOrNull()
                    val timeMatches = anchorDepDiffSec != null && anchorDepDiffSec <= TIME_MATCH_TOLERANCE_SEC
                    val tieBreakTimeDiffSec = anchorDepDiffSec ?: abs(depEffSec - (nowMs / 1000L))

                    val confidence = if (terminusMatches || timeMatches) {
                        CONFIDENCE_TRAIN_AND_CORROBORATED
                    } else {
                        CONFIDENCE_TRAIN_ONLY
                    }

                    val candidate = ScoredOnboardCandidate(
                        match = TrainCandidateMatch(
                            departure = dep,
                            station = station,
                            confidence = confidence,
                            bearingDiffDeg = null,
                            crossTrackM = null,
                            speedMismatchRatio = null,
                        ),
                        terminusMatches = terminusMatches,
                        timeMatches = timeMatches,
                        timeDiffSec = tieBreakTimeDiffSec,
                        anchorIdx = anchorIdx,
                        stationRank = stationRank,
                        stationDistanceM = station.distanceM,
                    )

                    val existing = bestByTripId[dep.tripId]
                    if (existing == null || CANDIDATE_COMPARATOR.compare(candidate, existing) < 0) {
                        bestByTripId[dep.tripId] = candidate
                    }
                }
                return matchedCount
            }

            val initialMatches = collectMatches(board.departures)
            if (
                initialMatches == 0 &&
                board.departures.size >= DEPARTURE_LIMIT &&
                actualDep != null &&
                schedDep != null &&
                (actualDep - DEPARTURE_LOOKBACK_SEC) > fromTs
            ) {
                val fallbackBoard = lookup.getDepartures(
                    stationId = station.id,
                    fromTs = actualDep - DEPARTURE_LOOKBACK_SEC,
                    windowMin = DEPARTURE_WINDOW_MIN,
                    limit = DEPARTURE_LIMIT,
                )
                if (fallbackBoard != null) {
                    collectMatches(fallbackBoard.departures)
                }
            }
        }

        val ranked = bestByTripId.values
            .sortedWith(CANDIDATE_COMPARATOR)
            .map { it.match }

        return ModeBMatchResult(
            primaryMatch = ranked.firstOrNull(),
            candidates = ranked,
            abstainReason = null,
            searchedRadiusM = searchedRadiusM,
            matchSource = ModeBMatchSource.WIFI_ON_ICE,
            onboardTelemetry = telemetry,
        )
    }

    private suspend fun resolveAnchorStation(
        anchor: IcePortalAnchorStop,
    ): Pair<NearbyStationItem?, Double> {
        val lat = anchor.lat
        val lon = anchor.lon
        val hasCoords = lat != null && lon != null &&
            lat.isFinite() && lon.isFinite() &&
            lat in -90.0..90.0 && lon in -180.0..180.0 &&
            !(lat == 0.0 && lon == 0.0)

        var radiusUsed = 0.0
        if (hasCoords) {
            radiusUsed = ANCHOR_NEARBY_RADIUS_M
            val nearby = lookup.getNearbyStations(
                lat = lat,
                lon = lon,
                radiusM = ANCHOR_NEARBY_RADIUS_M,
                limit = ANCHOR_STATION_LIMIT,
            )
            if (nearby.isNotEmpty()) {
                val best = nearby.minWith(
                    compareBy<NearbyStationItem>(
                        { stationNameMatchRank(it.name, anchor.name) },
                        { it.distanceM },
                        { -it.departureCount },
                    )
                )
                return best to radiusUsed
            }
        }

        val searched = lookup.searchStations(anchor.name, limit = ANCHOR_STATION_LIMIT)
        if (searched.isNotEmpty()) {
            val best = searched.minWith(
                compareBy<StationSearchItem>(
                    { stationNameMatchRank(it.name, anchor.name) },
                    { -(it.departureCount ?: it.dailyDepartures) },
                )
            )
            val stationId = best.id?.takeIf { it.isNotBlank() }
                ?: best.anchorStopId?.takeIf { it.isNotBlank() }
                ?: best.gtfsId.takeIf { it.isNotBlank() }
                ?: best.name
            val asNearby = NearbyStationItem(
                id = stationId,
                anchorStopId = best.anchorStopId?.takeIf { it.isNotBlank() } ?: best.gtfsId.ifBlank { stationId },
                name = best.name,
                lat = best.lat ?: lat ?: 0.0,
                lon = best.lon ?: lon ?: 0.0,
                distanceM = 0.0,
                departureCount = best.departureCount ?: best.dailyDepartures,
            )
            return asNearby to radiusUsed
        }

        val direct = NearbyStationItem(
            id = anchor.name,
            anchorStopId = anchor.evaNr?.takeIf { it.isNotBlank() } ?: anchor.name,
            name = anchor.name,
            lat = lat ?: 0.0,
            lon = lon ?: 0.0,
            distanceM = 0.0,
            departureCount = 0,
        )
        return direct to radiusUsed
    }

    private fun foldTokensKey(raw: String): String =
        StationUtils.normalizeStationFold(raw).filter { it.isLetterOrDigit() }

    private fun foldNormalizedWords(raw: String): String =
        StationUtils.normalizeStationFold(raw)
            .map { if (it.isLetterOrDigit()) it else ' ' }
            .joinToString("")
            .trim()
            .replace(MULTI_SPACE_RE, " ")

    private fun stationNameMatchRank(candidateName: String, targetName: String): Int {
        val candWords = foldNormalizedWords(candidateName)
        val targWords = foldNormalizedWords(targetName)
        if (candWords.isEmpty() || targWords.isEmpty()) return 2
        if (candWords == targWords || foldTokensKey(candidateName) == foldTokensKey(targetName)) {
            return 0
        }
        if (
            StationUtils.matchesStationFilter(candidateName, targetName) ||
            StationUtils.matchesStationFilter(targetName, candidateName)
        ) {
            return 1
        }
        val candShort = foldTokensKey(StationUtils.shortHubName(candidateName))
        val targShort = foldTokensKey(StationUtils.shortHubName(targetName))
        if (
            candShort.isNotEmpty() &&
            targShort.isNotEmpty() &&
            (candShort == targShort || candShort.contains(targShort) || targShort.contains(candShort))
        ) {
            return 1
        }
        return 2
    }

    private data class ScoredOnboardCandidate(
        val match: TrainCandidateMatch,
        val terminusMatches: Boolean,
        val timeMatches: Boolean,
        val timeDiffSec: Long,
        val anchorIdx: Int,
        val stationRank: Int,
        val stationDistanceM: Double,
    )

    private val MULTI_SPACE_RE = Regex("""\s+""")

    private val CANDIDATE_COMPARATOR = Comparator<ScoredOnboardCandidate> { a, b ->
        b.match.confidence.compareTo(a.match.confidence).takeIf { it != 0 }?.let { return@Comparator it }
        b.terminusMatches.compareTo(a.terminusMatches).takeIf { it != 0 }?.let { return@Comparator it }
        b.timeMatches.compareTo(a.timeMatches).takeIf { it != 0 }?.let { return@Comparator it }
        a.timeDiffSec.compareTo(b.timeDiffSec).takeIf { it != 0 }?.let { return@Comparator it }
        a.anchorIdx.compareTo(b.anchorIdx).takeIf { it != 0 }?.let { return@Comparator it }
        a.stationRank.compareTo(b.stationRank).takeIf { it != 0 }?.let { return@Comparator it }
        a.stationDistanceM.compareTo(b.stationDistanceM)
    }
}
