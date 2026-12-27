package de.rtr.mobile.location

import de.rtr.mobile.domain.ForecastDomain
import de.rtr.mobile.domain.IcePortalStatusLocationSnapshot
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.TransferNode
import de.rtr.mobile.domain.TripStopInfo
import de.rtr.mobile.domain.TripStops
import de.rtr.mobile.domain.TripTrajectoryResponse
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.roundToLong

enum class TrackingState {
    PRE_BOARDING,
    AT_STATION,
    IN_TRANSIT,
    APPROACHING_STOP,
    TRANSFER_WALK,
    ARRIVED,
    GPS_LOST_DEGRADED,
    OFF_ROUTE,
}

data class TrackedLegSpec(
    val legIndex: Int,
    val leg: LegInfo,
    val trip: TripTrajectoryResponse,
    val transferAfter: TransferNode? = null,
    val nextLeg: LegInfo? = null,
) {
    val riddenStops: List<TripStopInfo> by lazy {
        TripStops.sliceTripStopsBySegment(trip.stops, leg.fromId, leg.toId).ridden
    }
}

data class TransferRiskAlert(
    val missedLikely: Boolean,
    val marginMin: Double,
    val effectiveBufferMin: Int,
    val minTransferMin: Int,
    val stationName: String,
    val fallbackSummary: String?,
)

data class PinnedTripProgress(
    val state: TrackingState,
    val activeLegIndex: Int,
    val activeStopIndex: Int,
    val nextStopIndex: Int,
    val currentStopName: String,
    val nextStopName: String?,
    val segmentProgress: Double,
    val remainingDistanceM: Double?,
    val gpsEtaSec: Long?,
    val scheduleEtaEpochSec: Long?,
    val smoothedSpeedMps: Double,
    val sourceBadge: GpsSourceBadge,
    val transferRiskAlert: TransferRiskAlert?,
    val approachingStopNudge: Boolean,
    val recommendedIntervalMs: Long,
    val isMockUsed: Boolean,
)

class PinnedTripTracker(
    private val legs: List<TrackedLegSpec>,
    private val itinerary: ResilientItinerary? = null,
    private val policy: QualityPolicy = QualityPolicy(),
) {
    companion object {
        const val GPS_LOST_THRESHOLD_MS = 45_000L
        const val TUNNEL_FALLBACK_LIVE_ONLY_MS = 180_000L
        const val TUNNEL_DECAY_TAU_SEC = 120.0
        const val RAIL_CURVATURE_FACTOR = 1.15
        const val APPROACHING_DIST_M = 1_500.0
        const val APPROACHING_ETA_SEC = 120L
        const val ARRIVED_DIST_M = 300.0
        const val OFF_ROUTE_CONSECUTIVE_REQUIRED = 3
        const val OFF_ROUTE_SPAN_MS = 20_000L
        const val AT_STATION_LEAVE_CONFIRM_FIXES = 2
        const val ONBOARD_TELEMETRY_ACTIVE_WINDOW_MS = 25_000L
        const val ONBOARD_GPS_PRIORITY_WINDOW_MS = 20_000L
        const val ONBOARD_ROOF_GPS_ACCURACY_M = 25.0
        const val ONBOARD_ODOMETRY_MAX_DT_SEC = 30.0
        const val ONBOARD_TRANSIT_SPEED_THRESHOLD_MPS = 5.0
    }

    private val gate = LocationQualityGate(policy)
    private val onboardGate = LocationQualityGate(policy)
    private var state: TrackingState = TrackingState.PRE_BOARDING
    private var activeLegIdx: Int = 0
    private var activeStopIdx: Int = 0
    private var segmentProgress: Double = 0.0
    private var lastValidFix: GpsFixAnchor? = null
    private var lastValidFixMs: Long = 0L
    private var lastSmoothedSpeedMps: Double = 0.0
    private var leaveStationStreak: Int = 0
    private var transitBearingStreak: Int = 0
    private var offRouteStreak: Int = 0
    private var offRouteFirstMs: Long = 0L
    private var hasUsedMock: Boolean = false
    private var tunnelAnchorRemainingDistM: Double? = null
    private var lastOnboardTelemetryMs: Long = 0L
    private var lastOnboardGpsValidMs: Long = 0L
    private var lastOnboardOdometryMs: Long = 0L
    private var lastProgress: PinnedTripProgress = initialProgress()

    private data class GpsFixAnchor(
        val fix: LocationFix,
        val isDowngraded: Boolean,
        val smoothedSpeedMps: Double,
        val bearingDeg: Double?,
    )

    private fun TripStopInfo.coordsOrNull(): Pair<Double, Double>? {
        val la = lat
        val lo = lon
        return if (la != null && lo != null && la.isFinite() && lo.isFinite()) la to lo else null
    }

    private fun currentLeg(): TrackedLegSpec = legs[activeLegIdx]

    private fun currentRiddenStops(): List<TripStopInfo> = currentLeg().riddenStops

    private fun targetEpochSec(stop: TripStopInfo, isArrival: Boolean): Long? {
        val base = if (isArrival) (stop.arrSched ?: stop.depSched) else (stop.depSched ?: stop.arrSched)
        if (base == null) return null
        val delayMin = if (isArrival) {
            stop.liveArrDelayMin ?: stop.liveDelayMin ?: if (stop.hasForecast) stop.expectedArrDelayMin ?: stop.expectedDelayMin else null
        } else {
            stop.liveDepDelayMin ?: stop.liveDelayMin ?: if (stop.hasForecast) stop.expectedDepDelayMin ?: stop.expectedDelayMin else null
        }
        return base + ((delayMin ?: 0.0) * 60.0).roundToLong()
    }

    private fun initialProgress(): PinnedTripProgress {
        if (legs.isEmpty()) {
            return PinnedTripProgress(
                state = TrackingState.ARRIVED,
                activeLegIndex = 0,
                activeStopIndex = 0,
                nextStopIndex = 0,
                currentStopName = "",
                nextStopName = null,
                segmentProgress = 1.0,
                remainingDistanceM = null,
                gpsEtaSec = null,
                scheduleEtaEpochSec = null,
                smoothedSpeedMps = 0.0,
                sourceBadge = GpsSourceBadge.LIVE_ONLY,
                transferRiskAlert = null,
                approachingStopNudge = false,
                recommendedIntervalMs = 10_000L,
                isMockUsed = false,
            )
        }
        val stops = currentRiddenStops()
        val curStop = stops.getOrNull(0)
        val nextStop = stops.getOrNull(1)
        val hasCoords = curStop?.lat != null && curStop.lon != null &&
            (nextStop == null || (nextStop.lat != null && nextStop.lon != null))
        val schedEta = nextStop?.let { targetEpochSec(it, isArrival = true) }
        return PinnedTripProgress(
            state = TrackingState.PRE_BOARDING,
            activeLegIndex = 0,
            activeStopIndex = 0,
            nextStopIndex = if (nextStop != null) 1 else 0,
            currentStopName = curStop?.stationName.orEmpty(),
            nextStopName = nextStop?.stationName,
            segmentProgress = 0.0,
            remainingDistanceM = null,
            gpsEtaSec = null,
            scheduleEtaEpochSec = schedEta,
            smoothedSpeedMps = 0.0,
            sourceBadge = if (hasCoords) GpsSourceBadge.LIVE_ONLY else GpsSourceBadge.LIVE_ONLY,
            transferRiskAlert = null,
            approachingStopNudge = false,
            recommendedIntervalMs = 10_000L,
            isMockUsed = false,
        )
    }

    fun currentProgress(): PinnedTripProgress = lastProgress

    /** Explicit manual confirmation when the user taps "Boarded next train" during `TRANSFER_WALK`. */
    fun markBoardedNextTrain(nowMs: Long): PinnedTripProgress {
        if (activeLegIdx < legs.lastIndex) {
            activeLegIdx += 1
            activeStopIdx = 0
            segmentProgress = 0.0
            state = TrackingState.AT_STATION
            leaveStationStreak = 0
            transitBearingStreak = 0
            offRouteStreak = 0
            tunnelAnchorRemainingDistM = null
            onboardGate.reset()
            lastOnboardTelemetryMs = 0L
            lastOnboardGpsValidMs = 0L
            lastOnboardOdometryMs = 0L
            lastProgress = buildProgress(
                nowMs = nowMs,
                remainingDistM = null,
                badge = GpsSourceBadge.LIVE_ONLY,
            )
        }
        return lastProgress
    }

    fun onOnboardTelemetry(
        snapshot: IcePortalStatusLocationSnapshot,
        nowMs: Long = snapshot.observedAtMs,
    ): PinnedTripProgress {
        val lat = snapshot.lat
        val lon = snapshot.lon
        val hasValidCoords = snapshot.gpsValid &&
            lat != null && lon != null &&
            lat.isFinite() && lon.isFinite() &&
            lat in -90.0..90.0 && lon in -180.0..180.0 &&
            !(lat == 0.0 && lon == 0.0)

        if (hasValidCoords) {
            val synthesizedFix = LocationFix(
                lat = lat,
                lon = lon,
                accuracyM = ONBOARD_ROOF_GPS_ACCURACY_M,
                speedMps = snapshot.speedMps?.takeIf { it.isFinite() && it >= 0.0 },
                timestampMs = nowMs,
                isMock = false,
            )
            val outcome = onboardGate.evaluate(synthesizedFix, nowMs)
            if (outcome is QualityGateOutcome.Rejected) {
                return lastProgress
            }
            val gated = (outcome as QualityGateOutcome.Accepted).gated
            lastOnboardTelemetryMs = nowMs
            lastOnboardGpsValidMs = nowMs
            lastOnboardOdometryMs = 0L
            return applyGatedFix(gated, nowMs, badgeOverride = GpsSourceBadge.ONBOARD_WIFI)
        }

        val rawSpeed = snapshot.speedMps
        if (rawSpeed != null && rawSpeed.isFinite() && rawSpeed >= 0.0) {
            lastOnboardTelemetryMs = nowMs
            val speedMps = rawSpeed.coerceIn(0.0, policy.multipathMaxImpliedSpeedMps)
            lastSmoothedSpeedMps = speedMps
            tunnelAnchorRemainingDistM = null

            if (legs.isEmpty()) {
                lastOnboardOdometryMs = nowMs
                return lastProgress
            }

            if ((state == TrackingState.PRE_BOARDING || state == TrackingState.AT_STATION) &&
                speedMps >= ONBOARD_TRANSIT_SPEED_THRESHOLD_MPS
            ) {
                state = TrackingState.IN_TRANSIT
                leaveStationStreak = 0
            } else if (state == TrackingState.GPS_LOST_DEGRADED) {
                state = TrackingState.IN_TRANSIT
            }

            val stops = currentRiddenStops()
            val curACoords = stops.getOrNull(activeStopIdx)?.coordsOrNull()
            val curBCoords = stops.getOrNull(activeStopIdx + 1)?.coordsOrNull()
            val dtSec = if (lastOnboardOdometryMs > 0L) {
                ((nowMs - lastOnboardOdometryMs) / 1000.0).coerceIn(0.0, ONBOARD_ODOMETRY_MAX_DT_SEC)
            } else {
                0.0
            }
            lastOnboardOdometryMs = nowMs

            val newRemDist: Double? = if (curACoords != null && curBCoords != null) {
                val totalSegLen = GeoMath.haversineM(
                    curACoords.first,
                    curACoords.second,
                    curBCoords.first,
                    curBCoords.second,
                )
                val baseRemDist = if (lastValidFix == null || lastProgress.remainingDistanceM == null) {
                    totalSegLen * (1.0 - segmentProgress)
                } else {
                    lastProgress.remainingDistanceM!!
                }
                val travelledM = (speedMps * dtSec) / RAIL_CURVATURE_FACTOR
                if (totalSegLen > 1.0) {
                    val rem = max(totalSegLen * 0.02, baseRemDist - travelledM).coerceAtMost(totalSegLen)
                    segmentProgress = (1.0 - rem / totalSegLen).coerceIn(0.0, 0.98)
                    rem
                } else {
                    0.0
                }
            } else {
                null
            }

            lastProgress = buildProgress(
                nowMs = nowMs,
                remainingDistM = newRemDist,
                badge = GpsSourceBadge.ONBOARD_WIFI,
                overrideSpeedMps = speedMps,
            )
            return lastProgress
        }

        return lastProgress
    }

    fun onLocationFix(fix: LocationFix, nowMs: Long = fix.timestampMs): PinnedTripProgress {
        if (lastOnboardGpsValidMs > 0L && (nowMs - lastOnboardGpsValidMs) <= ONBOARD_GPS_PRIORITY_WINDOW_MS) {
            return lastProgress
        }
        val outcome = gate.evaluate(fix, nowMs)
        if (outcome is QualityGateOutcome.Rejected) {
            return tick(nowMs)
        }
        val gated = (outcome as QualityGateOutcome.Accepted).gated
        return applyGatedFix(gated, nowMs, badgeOverride = null)
    }

    private fun applyGatedFix(
        gated: GatedLocationFix,
        nowMs: Long,
        badgeOverride: GpsSourceBadge?,
    ): PinnedTripProgress {
        val fix = gated.fix
        if (fix.isMock) hasUsedMock = true

        val anchor = GpsFixAnchor(
            fix = fix,
            isDowngraded = gated.isDowngraded,
            smoothedSpeedMps = gated.smoothedSpeedMps,
            bearingDeg = gated.effectiveBearingDeg,
        )
        val firstFix = lastValidFix == null
        val recoveringFromBlackout = state == TrackingState.GPS_LOST_DEGRADED
        lastValidFix = anchor
        lastValidFixMs = fix.timestampMs
        lastSmoothedSpeedMps = gated.smoothedSpeedMps
        tunnelAnchorRemainingDistM = null

        if (legs.isEmpty()) return lastProgress

        // Check multi-leg transfer handoff if currently in TRANSFER_WALK
        if (state == TrackingState.TRANSFER_WALK && activeLegIdx < legs.lastIndex) {
            val nextSpec = legs[activeLegIdx + 1]
            val nextStops = nextSpec.riddenStops
            val n0c = nextStops.getOrNull(0)?.coordsOrNull()
            val n1c = nextStops.getOrNull(1)?.coordsOrNull()
            if (n0c != null && n1c != null) {
                val nextProj = GeoMath.projectOntoSegment(fix.lat, fix.lon, n0c.first, n0c.second, n1c.first, n1c.second)
                val distFromTransfer = GeoMath.haversineM(fix.lat, fix.lon, n0c.first, n0c.second)
                if (
                    (nextProj.alongTrackM > 250.0 || gated.smoothedSpeedMps >= 5.0 || distFromTransfer > 800.0) &&
                    nextProj.crossTrackM <= max(1_500.0, fix.accuracyM * 3.0)
                ) {
                    activeLegIdx += 1
                    activeStopIdx = 0
                    segmentProgress = nextProj.projectedFraction
                    state = if (nextProj.alongTrackM > 250.0 || gated.smoothedSpeedMps >= 7.0) {
                        TrackingState.IN_TRANSIT
                    } else {
                        TrackingState.AT_STATION
                    }
                    leaveStationStreak = 0
                    offRouteStreak = 0
                }
            }
        }

        val stops = currentRiddenStops()
        if (stops.isEmpty()) {
            lastProgress = buildProgress(nowMs, null, badgeOverride ?: GpsSourceBadge.LIVE_ONLY)
            return lastProgress
        }

        // Check missing coordinates on active segment -> graceful LIVE_ONLY fallback (or ONBOARD_WIFI if onboard)
        val curStop = stops.getOrNull(activeStopIdx)
        val nextStop = stops.getOrNull(activeStopIdx + 1)
        val activeCoordsMissing = curStop?.lat == null || curStop.lon == null ||
            (nextStop != null && (nextStop.lat == null || nextStop.lon == null))
        if (activeCoordsMissing) {
            if (recoveringFromBlackout) {
                state = TrackingState.IN_TRANSIT
            }
            lastProgress = buildProgress(nowMs, null, badgeOverride ?: GpsSourceBadge.LIVE_ONLY)
            return lastProgress
        }

        // On mid-trip start or post-tunnel recovery, lock/re-anchor forward onto best matching segment
        if (firstFix || recoveringFromBlackout) {
            val startIdx = if (recoveringFromBlackout) activeStopIdx else 0
            val matched = findBestDownstreamSegment(stops, startIdx, fix.lat, fix.lon, anchor.bearingDeg)
            if (matched != null && matched >= activeStopIdx) {
                activeStopIdx = matched
            }
        }

        // Re-evaluate stops after potential re-anchor
        val segA = stops[activeStopIdx]
        val segB = stops.getOrNull(activeStopIdx + 1)
        if (segB == null) {
            val segACoords = segA.coordsOrNull()
            val distFinal = segACoords?.let { GeoMath.haversineM(fix.lat, fix.lon, it.first, it.second) }
            updateTerminalOrTransferState(distFinal, gated.smoothedSpeedMps)
            lastProgress = buildProgress(nowMs, distFinal, badgeOverride ?: badgeForFix(fix, nowMs))
            return lastProgress
        }

        val segACoords = segA.coordsOrNull()
        val segBCoords = segB.coordsOrNull()
        if (segACoords == null || segBCoords == null) {
            lastProgress = buildProgress(nowMs, null, badgeOverride ?: GpsSourceBadge.LIVE_ONLY)
            return lastProgress
        }

        // Advance activeStopIdx monotonically whenever projectedFraction >= 1.0 or past perpendicular bisector
        // (only while within the current OR next rail segment's corridor so off-route fixes never fast-forward stops,
        // while curved rail bends at intermediate hubs advance smoothly).
        val corridorLimitM = max(1_500.0, fix.accuracyM * 3.0)
        var proj = GeoMath.projectOntoSegment(
            fix.lat, fix.lon, segACoords.first, segACoords.second, segBCoords.first, segBCoords.second
        )
        while (proj.passedEndBisector && activeStopIdx + 1 < stops.lastIndex) {
            val cNext = stops[activeStopIdx + 2].coordsOrNull() ?: break
            val sNextA = stops[activeStopIdx + 1].coordsOrNull() ?: break
            val nextProj = GeoMath.projectOntoSegment(fix.lat, fix.lon, sNextA.first, sNextA.second, cNext.first, cNext.second)
            val onCurOrNextCorridor = proj.crossTrackM <= corridorLimitM ||
                (nextProj.crossTrackM <= corridorLimitM && nextProj.rawFraction >= -0.05)
            if (!onCurOrNextCorridor) break
            activeStopIdx += 1
            proj = nextProj
        }
        // Also check if we arrived at the final stop of the leg (never trigger arrival when far off-route)
        val curBCoords = stops.getOrNull(activeStopIdx + 1)?.coordsOrNull()
        if (curBCoords != null && activeStopIdx + 1 == stops.lastIndex) {
            val finalDist = GeoMath.haversineM(fix.lat, fix.lon, curBCoords.first, curBCoords.second)
            val nearTransferOrArrival = finalDist <= ARRIVED_DIST_M ||
                (activeLegIdx < legs.lastIndex && finalDist <= 800.0 && gated.smoothedSpeedMps < 3.5)
            if (nearTransferOrArrival) {
                activeStopIdx = stops.lastIndex
                segmentProgress = 1.0
                updateTerminalOrTransferState(finalDist, gated.smoothedSpeedMps)
                lastProgress = buildProgress(nowMs, finalDist, badgeOverride ?: badgeForFix(fix, nowMs))
                return lastProgress
            }
        }

        val sACoords = stops[activeStopIdx].coordsOrNull()
        val sB = stops.getOrNull(activeStopIdx + 1)
        val sBCoords = sB?.coordsOrNull()
        if (sB == null || sACoords == null || sBCoords == null) {
            lastProgress = buildProgress(nowMs, null, badgeOverride ?: GpsSourceBadge.LIVE_ONLY)
            return lastProgress
        }

        proj = GeoMath.projectOntoSegment(fix.lat, fix.lon, sACoords.first, sACoords.second, sBCoords.first, sBCoords.second)
        segmentProgress = proj.projectedFraction
        val distToOrigin = GeoMath.haversineM(fix.lat, fix.lon, sACoords.first, sACoords.second)
        val distToNext = GeoMath.haversineM(fix.lat, fix.lon, sBCoords.first, sBCoords.second)

        // Check OFF_ROUTE: crossTrack > max(3500, accuracy*4) for 3 consecutive fixes spanning >= 20s
        val offRouteThreshold = max(3_500.0, fix.accuracyM * 4.0)
        if (proj.crossTrackM > offRouteThreshold) {
            if (offRouteStreak == 0) offRouteFirstMs = fix.timestampMs
            offRouteStreak += 1
            if (offRouteStreak >= OFF_ROUTE_CONSECUTIVE_REQUIRED && (fix.timestampMs - offRouteFirstMs) >= OFF_ROUTE_SPAN_MS) {
                state = TrackingState.OFF_ROUTE
                lastProgress = buildProgress(nowMs, distToNext, badgeOverride ?: badgeForFix(fix, nowMs))
                return lastProgress
            }
        } else {
            offRouteStreak = 0
            offRouteFirstMs = 0L
        }

        // State transitions with hysteresis
        val atStationRadius = max(250.0, fix.accuracyM * 1.5)
        val onCorridor = proj.crossTrackM <= max(1_500.0, fix.accuracyM * 3.0)
        val bearingAligned = anchor.bearingDeg != null &&
            GeoMath.angularDiffDeg(anchor.bearingDeg, proj.segmentBearingDeg) <= 60.0
        if (gated.smoothedSpeedMps >= 7.0 && bearingAligned && !gated.isDowngraded) {
            transitBearingStreak += 1
        } else {
            transitBearingStreak = 0
        }

        if (state == TrackingState.TRANSFER_WALK) {
            lastProgress = buildProgress(nowMs, distToNext, badgeOverride ?: badgeForFix(fix, nowMs))
            return lastProgress
        }

        if (distToOrigin <= atStationRadius && gated.smoothedSpeedMps < 5.0) {
            leaveStationStreak = 0
            if (state == TrackingState.PRE_BOARDING || state == TrackingState.AT_STATION || recoveringFromBlackout) {
                state = TrackingState.AT_STATION
            }
        } else if (state == TrackingState.PRE_BOARDING || state == TrackingState.AT_STATION) {
            val clearlyDepartedWithCoarseFix = gated.isDowngraded &&
                fix.accuracyM <= 500.0 &&
                onCorridor &&
                proj.alongTrackM > max(1_000.0, fix.accuracyM * 2.5)
            val departedWithGoodFix = !gated.isDowngraded &&
                onCorridor &&
                (proj.alongTrackM > 250.0 || transitBearingStreak >= 2)
            if (departedWithGoodFix || clearlyDepartedWithCoarseFix) {
                leaveStationStreak += 1
                if (leaveStationStreak >= AT_STATION_LEAVE_CONFIRM_FIXES || firstFix) {
                    state = TrackingState.IN_TRANSIT
                    leaveStationStreak = 0
                }
            } else {
                leaveStationStreak = 0
            }
        } else if (recoveringFromBlackout) {
            // Any valid non-off-route fix (or first strike prior to 3-fix OFF_ROUTE confirmation) exits GPS_LOST_DEGRADED.
            state = TrackingState.IN_TRANSIT
        } else if (state == TrackingState.OFF_ROUTE) {
            if (onCorridor) {
                state = TrackingState.IN_TRANSIT
            }
        }

        // Approaching stop transition while IN_TRANSIT
        if (state == TrackingState.IN_TRANSIT || state == TrackingState.APPROACHING_STOP) {
            val etaSec = computeGpsEtaSec(distToNext, gated.smoothedSpeedMps, sB, nowMs)
            val canTriggerApproach = !gated.isDowngraded &&
                (distToNext <= APPROACHING_DIST_M || (etaSec != null && etaSec <= APPROACHING_ETA_SEC))
            state = if (canTriggerApproach) TrackingState.APPROACHING_STOP else TrackingState.IN_TRANSIT
        }

        // Arrival check at final stop of leg
        if (activeStopIdx + 1 == stops.lastIndex && distToNext <= ARRIVED_DIST_M && gated.smoothedSpeedMps < 5.0) {
            activeStopIdx = stops.lastIndex
            segmentProgress = 1.0
            updateTerminalOrTransferState(distToNext, gated.smoothedSpeedMps)
        }

        lastProgress = buildProgress(nowMs, distToNext, badgeOverride ?: badgeForFix(fix, nowMs))
        return lastProgress
    }

    /**
     * Advances time-dependent tunnel dead-reckoning decay and GPS-lost transitions when no new fix arrives.
     */
    fun tick(nowMs: Long): PinnedTripProgress {
        if (legs.isEmpty()) return lastProgress
        if (lastOnboardTelemetryMs > 0L && (nowMs - lastOnboardTelemetryMs) <= ONBOARD_TELEMETRY_ACTIVE_WINDOW_MS) {
            return lastProgress
        }
        val anchor = lastValidFix
        if (anchor == null) {
            if (lastOnboardTelemetryMs > 0L &&
                (nowMs - lastOnboardTelemetryMs) > GPS_LOST_THRESHOLD_MS &&
                lastProgress.sourceBadge == GpsSourceBadge.ONBOARD_WIFI
            ) {
                if (state == TrackingState.IN_TRANSIT || state == TrackingState.APPROACHING_STOP) {
                    state = TrackingState.GPS_LOST_DEGRADED
                }
                val dtOverThresholdSec = max(0.0, ((nowMs - lastOnboardTelemetryMs) - GPS_LOST_THRESHOLD_MS) / 1000.0)
                val decayedSpeed = lastSmoothedSpeedMps * exp(-dtOverThresholdSec / TUNNEL_DECAY_TAU_SEC)
                lastProgress = buildProgress(
                    nowMs = nowMs,
                    remainingDistM = null,
                    badge = GpsSourceBadge.LIVE_ONLY,
                    overrideSpeedMps = decayedSpeed,
                )
            }
            return lastProgress
        }
        val ageMs = nowMs - lastValidFixMs
        if (ageMs <= GPS_LOST_THRESHOLD_MS) {
            return lastProgress
        }

        val stops = currentRiddenStops()
        val curACoords = stops.getOrNull(activeStopIdx)?.coordsOrNull()
        val curBCoords = stops.getOrNull(activeStopIdx + 1)?.coordsOrNull()

        if (state == TrackingState.IN_TRANSIT || state == TrackingState.APPROACHING_STOP || state == TrackingState.GPS_LOST_DEGRADED) {
            state = TrackingState.GPS_LOST_DEGRADED
        }

        val dtOverThresholdSec = max(0.0, (ageMs - GPS_LOST_THRESHOLD_MS) / 1000.0)
        val decayedSpeed = lastSmoothedSpeedMps * exp(-dtOverThresholdSec / TUNNEL_DECAY_TAU_SEC)

        val badge = if (ageMs <= TUNNEL_FALLBACK_LIVE_ONLY_MS && curACoords != null && curBCoords != null) {
            GpsSourceBadge.TUNNEL_ESTIMATED
        } else {
            GpsSourceBadge.LIVE_ONLY
        }

        var remDist: Double? = lastProgress.remainingDistanceM
        if (badge == GpsSourceBadge.TUNNEL_ESTIMATED && curACoords != null && curBCoords != null) {
            val totalSegLen = GeoMath.haversineM(curACoords.first, curACoords.second, curBCoords.first, curBCoords.second)
            // Anchor remaining distance when entering tunnel dead-reckoning so repeated tick() calls integrate from lastValidFixMs without compounding.
            val baseDistAtLoss = tunnelAnchorRemainingDistM
                ?: (lastProgress.remainingDistanceM ?: (totalSegLen * (1.0 - segmentProgress))).also {
                    tunnelAnchorRemainingDistM = it
                }
            // Analytical integral of v_last * exp(-t / 120) from lastValidFixMs to nowMs, capped at remaining segment length
            val totalTravelledSinceLossM = lastSmoothedSpeedMps * TUNNEL_DECAY_TAU_SEC * (1.0 - exp(-(ageMs / 1000.0) / TUNNEL_DECAY_TAU_SEC))
            val estRem = max(0.0, baseDistAtLoss - (totalTravelledSinceLossM / RAIL_CURVATURE_FACTOR))
            // Cap tunnel progression at 98% of segment so we never falsely claim arrival inside a tunnel
            remDist = max(totalSegLen * 0.02, estRem)
            if (totalSegLen > 1.0) {
                segmentProgress = (1.0 - remDist / totalSegLen).coerceIn(0.0, 0.98)
            }
        } else if (badge == GpsSourceBadge.LIVE_ONLY) {
            remDist = null
        }

        lastProgress = buildProgress(
            nowMs = nowMs,
            remainingDistM = remDist,
            badge = badge,
            overrideSpeedMps = decayedSpeed,
        )
        return lastProgress
    }

    private fun updateTerminalOrTransferState(distToFinalM: Double?, smoothedSpeedMps: Double) {
        if (activeLegIdx < legs.lastIndex) {
            val d = distToFinalM ?: 0.0
            if (d <= 800.0 && smoothedSpeedMps < 3.5) {
                state = TrackingState.TRANSFER_WALK
            } else if (d <= 800.0) {
                state = TrackingState.APPROACHING_STOP
            }
        } else if (distToFinalM == null || distToFinalM <= ARRIVED_DIST_M) {
            state = TrackingState.ARRIVED
        }
    }

    private fun findBestDownstreamSegment(
        stops: List<TripStopInfo>,
        fromIdx: Int,
        lat: Double,
        lon: Double,
        bearingDeg: Double?,
    ): Int? {
        var bestIdx: Int? = null
        var bestCost = Double.POSITIVE_INFINITY
        for (i in fromIdx until stops.size - 1) {
            val aCoords = stops[i].coordsOrNull() ?: continue
            val bCoords = stops[i + 1].coordsOrNull() ?: continue
            val proj = GeoMath.projectOntoSegment(lat, lon, aCoords.first, aCoords.second, bCoords.first, bCoords.second)
            val bearingPenalty = if (bearingDeg != null) {
                GeoMath.angularDiffDeg(bearingDeg, proj.segmentBearingDeg) * 10.0
            } else 0.0
            val offSegmentPenalty = if (proj.rawFraction < -0.1 || proj.rawFraction > 1.1) 500.0 else 0.0
            val cost = proj.crossTrackM + bearingPenalty + offSegmentPenalty
            if (cost < bestCost) {
                bestCost = cost
                bestIdx = i
            }
        }
        return bestIdx
    }

    private fun badgeForFix(fix: LocationFix, nowMs: Long): GpsSourceBadge {
        val age = nowMs - fix.timestampMs
        return if (age <= GPS_LOST_THRESHOLD_MS && fix.accuracyM <= policy.downgradeAccuracyM) {
            GpsSourceBadge.GPS_LIVE
        } else {
            GpsSourceBadge.LIVE_ONLY
        }
    }

    private fun computeGpsEtaSec(
        remainingDistM: Double?,
        smoothedSpeedMps: Double,
        nextStop: TripStopInfo?,
        nowMs: Long = lastValidFixMs,
    ): Long? {
        val schedTargetSec = nextStop?.let { targetEpochSec(it, isArrival = true) }
        val schedEtaSec = schedTargetSec?.let { max(0L, it - (nowMs / 1000L)) }
        if (remainingDistM == null) return schedEtaSec

        val effectiveSpeed = smoothedSpeedMps.coerceIn(3.0, 92.0)
        val railDistM = remainingDistM * RAIL_CURVATURE_FACTOR
        val kinematicEtaSec = (railDistM / effectiveSpeed).roundToLong()
        return if (schedEtaSec != null) {
            // Blend kinematic ETA with live schedule ETA (more kinematic weight close to stop)
            val kinWeight = if (remainingDistM <= 5_000.0) 0.7 else 0.5
            (kinWeight * kinematicEtaSec + (1.0 - kinWeight) * schedEtaSec).roundToLong()
        } else {
            kinematicEtaSec
        }
    }

    private fun computeTransferRiskAlert(
        nowMs: Long,
        remainingDistM: Double?,
        smoothedSpeedMps: Double,
    ): TransferRiskAlert? {
        val spec = currentLeg()
        val tn = spec.transferAfter ?: return null
        val alightStop = currentRiddenStops().lastOrNull() ?: return null
        val nextSpec = legs.getOrNull(activeLegIdx + 1)
        val nextBoardStop = nextSpec?.riddenStops?.firstOrNull()

        val effBufMin = tn.effectiveBufferMin ?: tn.scheduledBufferMin
        val minTransferMin = max(1, tn.minTransferMin)

        // Determine GPS-informed arrival at transfer stop
        val nextStopIsAlight = activeStopIdx + 1 >= currentRiddenStops().lastIndex
        val etaToTransferSec: Long? = when {
            state == TrackingState.TRANSFER_WALK -> 0L
            nextStopIsAlight && remainingDistM != null -> computeGpsEtaSec(remainingDistM, smoothedSpeedMps, alightStop, nowMs)
            else -> targetEpochSec(alightStop, isArrival = true)?.let { max(0L, it - nowMs / 1000L) }
        }

        val nextDepEpochSec = nextBoardStop?.let { targetEpochSec(it, isArrival = false) }
        val marginMin: Double = if (etaToTransferSec != null && nextDepEpochSec != null) {
            val gpsArrEpochSec = (nowMs / 1000L) + etaToTransferSec
            val gapMin = (nextDepEpochSec - gpsArrEpochSec) / 60.0
            gapMin - minTransferMin.toDouble()
        } else {
            (effBufMin - minTransferMin).toDouble()
        }

        val missedLikely = marginMin < 0.0
        val fbSummary = tn.fallbacks.firstOrNull()?.let { fb ->
            val planSchedArr = itinerary?.scheduledArrMin ?: 0
            val later = ForecastDomain.fbLaterMin(fb, planSchedArr)
            val laterTxt = later?.let { " (${ForecastDomain.fmtLater(it)})" }.orEmpty()
            "${fb.nextRouteShort} ${de.rtr.mobile.domain.BerlinClock.fmtTime(fb.nextDepMin)}$laterTxt"
        }

        return TransferRiskAlert(
            missedLikely = missedLikely,
            marginMin = marginMin,
            effectiveBufferMin = effBufMin,
            minTransferMin = minTransferMin,
            stationName = tn.stationName,
            fallbackSummary = fbSummary,
        )
    }

    private fun buildProgress(
        nowMs: Long,
        remainingDistM: Double?,
        badge: GpsSourceBadge,
        overrideSpeedMps: Double? = null,
    ): PinnedTripProgress {
        val stops = currentRiddenStops()
        val curStop = stops.getOrNull(activeStopIdx)
        val nextStop = stops.getOrNull(activeStopIdx + 1)
        val speed = overrideSpeedMps ?: lastSmoothedSpeedMps
        val gpsEtaSec = computeGpsEtaSec(remainingDistM, speed, nextStop, nowMs)
        val schedEtaEpoch = nextStop?.let { targetEpochSec(it, isArrival = true) }
        val approachingNudge = state == TrackingState.APPROACHING_STOP
        val recommendedInterval = when (state) {
            TrackingState.APPROACHING_STOP, TrackingState.TRANSFER_WALK -> 5_000L
            TrackingState.PRE_BOARDING,
            TrackingState.AT_STATION,
            TrackingState.IN_TRANSIT,
            TrackingState.GPS_LOST_DEGRADED,
            TrackingState.OFF_ROUTE -> 10_000L
            TrackingState.ARRIVED -> 30_000L
        }
        return PinnedTripProgress(
            state = state,
            activeLegIndex = activeLegIdx,
            activeStopIndex = activeStopIdx,
            nextStopIndex = if (nextStop != null) activeStopIdx + 1 else activeStopIdx,
            currentStopName = curStop?.stationName.orEmpty(),
            nextStopName = nextStop?.stationName,
            segmentProgress = segmentProgress,
            remainingDistanceM = remainingDistM,
            gpsEtaSec = gpsEtaSec,
            scheduleEtaEpochSec = schedEtaEpoch,
            smoothedSpeedMps = speed,
            sourceBadge = badge,
            transferRiskAlert = computeTransferRiskAlert(nowMs, remainingDistM, speed),
            approachingStopNudge = approachingNudge,
            recommendedIntervalMs = recommendedInterval,
            isMockUsed = hasUsedMock,
        )
    }
}
