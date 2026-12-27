package de.rtr.mobile.location

import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.DeparturesResponse
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.OnboardTrainTelemetry
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.network.ApiResult
import de.rtr.mobile.network.RtrApiClient
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max

enum class AbstainReason {
    INSUFFICIENT_FIXES,
    STATIONARY_AT_HUB,
    NO_NEARBY_STATIONS,
    NO_DEPARTURES,
    LOW_CONFIDENCE,
}

enum class ModeBMatchSource {
    GPS,
    WIFI_ON_ICE,
}

data class TrainCandidateMatch(
    val departure: DepartureItem,
    val station: NearbyStationItem,
    val confidence: Double,
    val bearingDiffDeg: Double?,
    val crossTrackM: Double?,
    val speedMismatchRatio: Double?,
)

data class ModeBMatchResult(
    val primaryMatch: TrainCandidateMatch?,
    val candidates: List<TrainCandidateMatch>,
    val abstainReason: AbstainReason?,
    val searchedRadiusM: Double,
    val matchSource: ModeBMatchSource = ModeBMatchSource.GPS,
    val onboardTelemetry: OnboardTrainTelemetry? = null,
)

interface ModeBTransitLookup {
    suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int): List<NearbyStationItem>
    suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int): DeparturesResponse?
    suspend fun searchStations(query: String, limit: Int): List<StationSearchItem> = emptyList()
}

class ApiModeBTransitLookup(
    private val apiClient: RtrApiClient,
) : ModeBTransitLookup {
    override suspend fun getNearbyStations(
        lat: Double,
        lon: Double,
        radiusM: Double,
        limit: Int,
    ): List<NearbyStationItem> = when (val res = apiClient.getNearbyStations(lat, lon, radiusM, limit)) {
        is ApiResult.Success -> res.data
        else -> emptyList()
    }

    override suspend fun getDepartures(
        stationId: String,
        fromTs: Long,
        windowMin: Int,
        limit: Int,
    ): DeparturesResponse? = when (val res = apiClient.getDepartures(stationId, fromTs, windowMin, limit)) {
        is ApiResult.Success -> res.data
        else -> null
    }

    override suspend fun searchStations(
        query: String,
        limit: Int,
    ): List<StationSearchItem> = when (val res = apiClient.searchStations(query, limit)) {
        is ApiResult.Success -> res.data
        else -> emptyList()
    }
}

class UnpinnedTrainMatcher(
    private val lookup: ModeBTransitLookup,
    private val policy: QualityPolicy = QualityPolicy(),
) {
    companion object {
        val ESCALATING_RADII_M = doubleArrayOf(5_000.0, 20_000.0, 50_000.0)
        const val STATIONARY_SPEED_MPS = 3.0
        const val MAX_BEARING_DIFF_DEG = 55.0
        const val MAX_SPEED_DIVERGENCE_RATIO = 0.60
        const val MIN_TOP_CONFIDENCE = 0.65
        const val MIN_MARGIN_OVER_SECOND = 0.15

        /**
         * Returns true when a single fused/GNSS fix already carries enough Doppler motion
         * metadata (speed, plus bearing if moving) and acceptable accuracy to classify
         * stationary vs. moving without forcing the user to wait for a second fix.
         */
        fun canResolveWithSingleFix(gated: GatedLocationFix, policy: QualityPolicy): Boolean {
            val speed = gated.fix.speedMps?.takeIf { it.isFinite() && it >= 0.0 } ?: return false
            if (gated.fix.accuracyM > policy.downgradeAccuracyM) return false
            return if (speed < STATIONARY_SPEED_MPS) {
                // Wi-Fi/cell fixes often report synthetic speed = 0.0 with coarse accuracy;
                // only trust a single-fix stationary verdict when accuracy indicates GNSS lock.
                gated.fix.accuracyM <= policy.multipathAccuracyThresholdM
            } else {
                gated.effectiveBearingDeg != null
            }
        }
    }

    suspend fun identifyTrain(
        rawFixes: List<LocationFix>,
        nowMs: Long,
    ): ModeBMatchResult {
        val gate = LocationQualityGate(policy)
        val accepted = rawFixes
            .sortedBy { it.timestampMs }
            .mapNotNull { fix ->
                when (val res = gate.evaluate(fix, nowMs)) {
                    is QualityGateOutcome.Accepted -> res.gated
                    is QualityGateOutcome.Rejected -> null
                }
            }

        if (accepted.isEmpty()) {
            return ModeBMatchResult(null, emptyList(), AbstainReason.INSUFFICIENT_FIXES, 0.0)
        }

        val isSingleFix = accepted.size == 1
        if (isSingleFix && !canResolveWithSingleFix(accepted.first(), policy)) {
            return ModeBMatchResult(null, emptyList(), AbstainReason.INSUFFICIENT_FIXES, 0.0)
        }

        val latest = accepted.last()
        if (latest.smoothedSpeedMps < STATIONARY_SPEED_MPS) {
            return ModeBMatchResult(null, emptyList(), AbstainReason.STATIONARY_AT_HUB, 0.0)
        }

        // Escalating radius search: 5km -> 20km -> 50km
        var nearby: List<NearbyStationItem> = emptyList()
        var usedRadius = ESCALATING_RADII_M.first()
        for (radius in ESCALATING_RADII_M) {
            usedRadius = radius
            val found = lookup.getNearbyStations(latest.fix.lat, latest.fix.lon, radius, limit = 5)
            if (found.isNotEmpty()) {
                nearby = found
                break
            }
        }
        if (nearby.isEmpty()) {
            return ModeBMatchResult(null, emptyList(), AbstainReason.NO_NEARBY_STATIONS, usedRadius)
        }

        val fromTs = (nowMs / 1000L) - 1800L
        val departureBoards = nearby.take(3).mapNotNull { st ->
            val resp = lookup.getDepartures(st.id, fromTs = fromTs, windowMin = 60, limit = 25)
            if (resp != null) st to resp else null
        }

        val rawCandidates = ArrayList<ScoredCandidate>()
        val firstFix = accepted.first().fix
        val lastFix = latest.fix
        val userBearing = latest.effectiveBearingDeg
            ?: if (!isSingleFix) {
                GeoMath.initialBearingDeg(firstFix.lat, firstFix.lon, lastFix.lat, lastFix.lon)
            } else {
                return ModeBMatchResult(null, emptyList(), AbstainReason.INSUFFICIENT_FIXES, 0.0)
            }
        val nowSec = nowMs / 1000L

        for ((station, board) in departureBoards) {
            for (dep in board.departures) {
                if (dep.liveCanceled) continue
                val nLat = dep.nextStopLat ?: continue
                val nLon = dep.nextStopLon ?: continue

                val projLast = GeoMath.projectOntoSegment(lastFix.lat, lastFix.lon, station.lat, station.lon, nLat, nLon)
                val projFirst = GeoMath.projectOntoSegment(firstFix.lat, firstFix.lon, station.lat, station.lon, nLat, nLon)
                val bearingDiff = GeoMath.angularDiffDeg(userBearing, projLast.segmentBearingDeg)

                // Highway / off-corridor bearing guard
                if (bearingDiff > MAX_BEARING_DIFF_DEG) continue
                // Cross-track corridor guard (allow up to 4km or scaled radius)
                if (projLast.crossTrackM > max(4_000.0, latest.fix.accuracyM * 5.0)) continue
                // Stop-sequence progression check: moving forward along station -> next_stop
                if (!isSingleFix && projLast.rawFraction + 0.01 < projFirst.rawFraction) continue

                // Speed consistency vs scheduled leg speed
                var speedMismatch: Double? = null
                val nextArr = dep.nextArrSched
                val effDep = dep.depRt ?: dep.depSched
                if (nextArr != null && nextArr > effDep && projLast.segmentLengthM > 500.0) {
                    val schedSpeedMps = (projLast.segmentLengthM * PinnedTripTracker.RAIL_CURVATURE_FACTOR) /
                        (nextArr - effDep).toDouble()
                    if (schedSpeedMps > 2.0) {
                        val ratio = abs(latest.smoothedSpeedMps - schedSpeedMps) / schedSpeedMps
                        speedMismatch = ratio
                        if (ratio > MAX_SPEED_DIVERGENCE_RATIO) continue
                    }
                }

                // Feature scoring (higher = better)
                val headingScore = cos(bearingDiff * kotlin.math.PI / 180.0).coerceAtLeast(0.0) * 3.0
                val crossTrackScore = exp(-projLast.crossTrackM / 800.0) * 2.5
                val progressionScore = if (isSingleFix) {
                    0.0
                } else {
                    ((projLast.rawFraction - projFirst.rawFraction).coerceIn(0.0, 0.5)) * 2.0
                }
                val speedScore = if (speedMismatch != null) (1.0 - speedMismatch).coerceIn(0.0, 1.0) * 1.5 else 0.75
                // Departure recency: train departed shortly before now or matching progress fraction
                val timeSinceDepSec = (nowSec - effDep).toDouble()
                val timeScore = if (timeSinceDepSec in -120.0..2400.0) {
                    val expectedFrac = if (nextArr != null && nextArr > effDep) {
                        (timeSinceDepSec / (nextArr - effDep).toDouble()).coerceIn(0.0, 1.0)
                    } else 0.3
                    exp(-abs(projLast.projectedFraction - expectedFrac) * 2.0) * 1.5
                } else {
                    0.2
                }
                val totalLogit = headingScore + crossTrackScore + progressionScore + speedScore + timeScore

                rawCandidates.add(
                    ScoredCandidate(
                        dep = dep,
                        station = station,
                        logit = totalLogit,
                        bearingDiffDeg = bearingDiff,
                        crossTrackM = projLast.crossTrackM,
                        speedMismatchRatio = speedMismatch,
                    )
                )
            }
        }

        if (rawCandidates.isEmpty()) {
            return ModeBMatchResult(null, emptyList(), AbstainReason.LOW_CONFIDENCE, usedRadius)
        }

        // Softmax normalization
        val maxLogit = rawCandidates.maxOf { it.logit }
        val expScores = rawCandidates.map { exp(it.logit - maxLogit) }
        val sumExp = expScores.sum().coerceAtLeast(1e-9)

        // When only 1 geometric candidate passes, calibrate against a baseline uncertainty prior
        // so single-candidate noise cannot trivially score 1.0 unless alignment/corridor quality is strong.
        val denom = if (rawCandidates.size == 1) {
            sumExp + exp(3.5 - maxLogit)
        } else {
            sumExp
        }

        val ranked = rawCandidates.mapIndexed { idx, sc ->
            TrainCandidateMatch(
                departure = sc.dep,
                station = sc.station,
                confidence = (expScores[idx] / denom).coerceIn(0.0, 1.0),
                bearingDiffDeg = sc.bearingDiffDeg,
                crossTrackM = sc.crossTrackM,
                speedMismatchRatio = sc.speedMismatchRatio,
            )
        }.sortedByDescending { it.confidence }

        val top = ranked.firstOrNull()
        val second = ranked.getOrNull(1)
        val margin = if (top != null && second != null) top.confidence - second.confidence else (top?.confidence ?: 0.0)
        val primary = if (top != null && top.confidence >= MIN_TOP_CONFIDENCE && margin >= MIN_MARGIN_OVER_SECOND) {
            top
        } else null

        return ModeBMatchResult(
            primaryMatch = primary,
            candidates = ranked,
            abstainReason = if (primary == null) AbstainReason.LOW_CONFIDENCE else null,
            searchedRadiusM = usedRadius,
        )
    }

    private data class ScoredCandidate(
        val dep: DepartureItem,
        val station: NearbyStationItem,
        val logit: Double,
        val bearingDiffDeg: Double,
        val crossTrackM: Double,
        val speedMismatchRatio: Double?,
    )
}
