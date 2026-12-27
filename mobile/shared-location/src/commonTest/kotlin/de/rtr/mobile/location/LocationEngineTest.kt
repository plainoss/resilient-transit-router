package de.rtr.mobile.location

import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.DeparturesResponse
import de.rtr.mobile.domain.FallbackOption
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.TransferNode
import de.rtr.mobile.domain.TripStopInfo
import de.rtr.mobile.domain.TripTrajectoryResponse
import kotlinx.coroutines.test.runTest
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class LocationEngineTest {
    private val baseEpochSec = 1_798_191_000L
    private val baseMs = baseEpochSec * 1000L

    @Test
    fun geoMathHaversineBearingAndSegmentProjection() {
        // Berlin Hbf -> Berlin Südkreuz (~5.6 km south)
        val dist = GeoMath.haversineM(52.525589, 13.369548, 52.4750, 13.3653)
        assertTrue(dist in 5_400.0..5_800.0)
        val bearing = GeoMath.initialBearingDeg(52.525589, 13.369548, 52.4750, 13.3653)
        assertTrue(bearing in 175.0..190.0)
        assertEquals(20.0, GeoMath.angularDiffDeg(350.0, 10.0), 1e-6)

        val midProj = GeoMath.projectOntoSegment(52.5003, 13.3674, 52.525589, 13.369548, 52.4750, 13.3653)
        assertTrue(midProj.projectedFraction in 0.45..0.55)
        assertTrue(midProj.crossTrackM < 100.0)
        assertFalse(midProj.passedEndBisector)

        val pastProj = GeoMath.projectOntoSegment(52.4600, 13.3640, 52.525589, 13.369548, 52.4750, 13.3653)
        assertTrue(pastProj.passedEndBisector)
        assertEquals(1.0, pastProj.projectedFraction)
    }

    @Test
    fun qualityGateRejectsStaleInvalidMockAndMultipathSpikes() {
        val gateProd = LocationQualityGate(QualityPolicy(allowMockFixes = false))
        assertEquals(
            RejectionReason.NON_FINITE_COORDS,
            assertIs<QualityGateOutcome.Rejected>(
                gateProd.evaluate(LocationFix(Double.NaN, 13.37, 10.0, timestampMs = baseMs), baseMs)
            ).reason,
        )
        assertEquals(
            RejectionReason.STALE_FIX,
            assertIs<QualityGateOutcome.Rejected>(
                gateProd.evaluate(LocationFix(52.52, 13.37, 10.0, timestampMs = baseMs - 31_000L), baseMs)
            ).reason,
        )
        assertEquals(
            RejectionReason.INVALID_ACCURACY,
            assertIs<QualityGateOutcome.Rejected>(
                gateProd.evaluate(LocationFix(52.52, 13.37, 0.0, timestampMs = baseMs), baseMs)
            ).reason,
        )
        assertEquals(
            RejectionReason.MOCK_DISALLOWED,
            assertIs<QualityGateOutcome.Rejected>(
                gateProd.evaluate(LocationFix(52.52, 13.37, 10.0, timestampMs = baseMs, isMock = true), baseMs)
            ).reason,
        )

        val gateDebug = LocationQualityGate(QualityPolicy(allowMockFixes = true))
        val first = assertIs<QualityGateOutcome.Accepted>(
            gateDebug.evaluate(LocationFix(52.5255, 13.3695, 12.0, speedMps = 30.0, timestampMs = baseMs, isMock = true), baseMs)
        )
        assertFalse(first.gated.isDowngraded)

        // Roof multipath spike: ~20km jump in 10s (2000 m/s > 110 m/s) with accuracy 60m (> 35m)
        val spike = gateDebug.evaluate(
            LocationFix(52.7055, 13.3695, 60.0, timestampMs = baseMs + 10_000L, isMock = true),
            baseMs + 10_000L,
        )
        assertEquals(RejectionReason.MULTIPATH_SPIKE, assertIs<QualityGateOutcome.Rejected>(spike).reason)

        // Low-accuracy fix (> 150m) is accepted but downgraded
        val downgraded = assertIs<QualityGateOutcome.Accepted>(
            gateDebug.evaluate(
                LocationFix(52.5200, 13.3690, 220.0, speedMps = 30.0, timestampMs = baseMs + 20_000L, isMock = true),
                baseMs + 20_000L,
            )
        )
        assertTrue(downgraded.gated.isDowngraded)
    }

    @Test
    fun pinnedTripMissingCoordinatesFallsBackToLiveOnly() {
        val stopsNoCoords = listOf(
            TripStopInfo(0, "s_ma", "Mannheim Hbf", arrMin = 600, depMin = 600, arrSched = baseEpochSec, depSched = baseEpochSec),
            TripStopInfo(1, "s_st", "Stuttgart Hbf", arrMin = 640, depMin = 640, arrSched = baseEpochSec + 2400L, depSched = baseEpochSec + 2400L),
        )
        val leg = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 640)
        val trip = TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim Hbf", terminusName = "Stuttgart Hbf", stops = stopsNoCoords)
        val tracker = PinnedTripTracker(
            legs = listOf(TrackedLegSpec(0, leg, trip)),
            policy = QualityPolicy(allowMockFixes = true),
        )
        val p = tracker.onLocationFix(LocationFix(49.4796, 8.4694, 10.0, speedMps = 0.5, timestampMs = baseMs, isMock = true), baseMs)
        assertEquals(GpsSourceBadge.LIVE_ONLY, p.sourceBadge)
        assertNull(p.remainingDistanceM)
        assertNotNull(p.gpsEtaSec)
    }

    @Test
    fun pinnedTripFullMultiLegLifecycleApproachingTransferAndArrived() {
        val leg1Stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val leg2Stops = listOf(
            TripStopInfo(0, "s_st", "Stuttgart Hbf", arrMin = 650, depMin = 650, arrSched = baseEpochSec + 3000L, depSched = baseEpochSec + 3000L, lat = 48.7840, lon = 9.1816),
            TripStopInfo(1, "s_bon", "Bondorf (b Herrenberg)", arrMin = 685, depMin = 685, arrSched = baseEpochSec + 5100L, depSched = baseEpochSec + 5100L, lat = 48.5229, lon = 8.8337),
        )
        val leg1 = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val leg2 = LegInfo(tripId = "t2", routeShort = "RE 14", fromId = "s_st", toId = "s_bon", depMin = 650, arrMin = 685)
        val tn = TransferNode(stationId = "s_st", stationName = "Stuttgart Hbf", scheduledBufferMin = 8, effectiveBufferMin = 8, minTransferMin = 6)

        val tracker = PinnedTripTracker(
            legs = listOf(
                TrackedLegSpec(0, leg1, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = leg1Stops), tn, leg2),
                TrackedLegSpec(1, leg2, TripTrajectoryResponse("t2", routeShort = "RE 14", originName = "Stuttgart", terminusName = "Bondorf", stops = leg2Stops)),
            ),
            policy = QualityPolicy(allowMockFixes = true),
        )

        // At Mannheim Hbf
        var prog = tracker.onLocationFix(LocationFix(49.4796, 8.4694, 10.0, speedMps = 0.2, timestampMs = baseMs, isMock = true), baseMs)
        assertEquals(TrackingState.AT_STATION, prog.state)
        assertEquals(0, prog.activeStopIndex)
        assertEquals(GpsSourceBadge.GPS_LIVE, prog.sourceBadge)

        // Departing Mannheim (requires 2 confirming fixes to leave AT_STATION)
        val b = GeoMath.initialBearingDeg(49.4796, 8.4694, 48.9436, 8.9531)
        prog = tracker.onLocationFix(LocationFix(49.465, 8.483, 10.0, speedMps = 25.0, bearingDeg = b, timestampMs = baseMs + 10_000L, isMock = true), baseMs + 10_000L)
        assertEquals(TrackingState.AT_STATION, prog.state)
        prog = tracker.onLocationFix(LocationFix(49.440, 8.506, 10.0, speedMps = 35.0, bearingDeg = b, timestampMs = baseMs + 20_000L, isMock = true), baseMs + 20_000L)
        assertEquals(TrackingState.IN_TRANSIT, prog.state)

        // Bypass Vaihingen (Enz) -> monotonic advancement to activeStopIndex == 1
        prog = tracker.onLocationFix(LocationFix(48.880, 9.035, 10.0, speedMps = 40.0, timestampMs = baseMs + 60_000L, isMock = true), baseMs + 60_000L)
        assertEquals(1, prog.activeStopIndex)
        assertEquals("Stuttgart Hbf", prog.nextStopName)

        // Approaching Stuttgart Hbf (within 1,000 m)
        prog = tracker.onLocationFix(LocationFix(48.7915, 9.1740, 10.0, speedMps = 18.0, timestampMs = baseMs + 90_000L, isMock = true), baseMs + 90_000L)
        assertEquals(TrackingState.APPROACHING_STOP, prog.state)
        assertTrue(prog.approachingStopNudge)
        assertEquals(5_000L, prog.recommendedIntervalMs)

        // Arrived at Stuttgart transfer hub -> decelerate & walk onto platform -> TRANSFER_WALK
        prog = tracker.onLocationFix(LocationFix(48.7845, 9.1812, 10.0, speedMps = 2.0, timestampMs = baseMs + 105_000L, isMock = true), baseMs + 105_000L)
        prog = tracker.onLocationFix(LocationFix(48.7840, 9.1816, 10.0, speedMps = 1.0, timestampMs = baseMs + 110_000L, isMock = true), baseMs + 110_000L)
        prog = tracker.onLocationFix(LocationFix(48.7840, 9.1817, 10.0, speedMps = 1.0, timestampMs = baseMs + 115_000L, isMock = true), baseMs + 115_000L)
        prog = tracker.onLocationFix(LocationFix(48.7840, 9.1818, 10.0, speedMps = 0.8, timestampMs = baseMs + 120_000L, isMock = true), baseMs + 120_000L)
        assertEquals(TrackingState.TRANSFER_WALK, prog.state)

        // Boarded leg 2 moving south-west towards Bondorf -> automatic handoff to legIndex 1
        val b2 = GeoMath.initialBearingDeg(48.7840, 9.1816, 48.5229, 8.8337)
        prog = tracker.onLocationFix(LocationFix(48.760, 9.150, 10.0, speedMps = 22.0, bearingDeg = b2, timestampMs = baseMs + 130_000L, isMock = true), baseMs + 130_000L)
        assertEquals(1, prog.activeLegIndex)
        assertEquals(TrackingState.IN_TRANSIT, prog.state)

        // Arrive at Bondorf (decelerate into stop)
        prog = tracker.onLocationFix(LocationFix(48.5235, 8.8342, 10.0, speedMps = 2.0, timestampMs = baseMs + 190_000L, isMock = true), baseMs + 190_000L)
        prog = tracker.onLocationFix(LocationFix(48.5229, 8.8337, 10.0, speedMps = 0.2, timestampMs = baseMs + 200_000L, isMock = true), baseMs + 200_000L)
        prog = tracker.onLocationFix(LocationFix(48.5229, 8.8337, 10.0, speedMps = 0.0, timestampMs = baseMs + 205_000L, isMock = true), baseMs + 205_000L)
        assertEquals(TrackingState.ARRIVED, prog.state)
    }

    @Test
    fun pinnedTripMidTripStartTunnelDecayOffRouteAndTransferRiskAlert() {
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val nextLeg = LegInfo(tripId = "t2", routeShort = "RE 14", fromId = "s_st", toId = "s_bon", depMin = 650, arrMin = 685)
        val leg1 = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val tn = TransferNode(
            stationId = "s_st",
            stationName = "Stuttgart Hbf",
            scheduledBufferMin = 8,
            effectiveBufferMin = 8,
            minTransferMin = 6,
            fallbacks = listOf(
                FallbackOption(
                    nextRouteShort = "RE 14",
                    nextDepMin = 710,
                    scheduledFinalArrMin = 745,
                )
            ),
        )
        val nextTripStops = listOf(
            TripStopInfo(0, "s_st", "Stuttgart Hbf", arrMin = 650, depMin = 650, arrSched = baseEpochSec + 3000L, depSched = baseEpochSec + 3000L, lat = 48.7840, lon = 9.1816),
            TripStopInfo(1, "s_bon", "Bondorf", arrMin = 685, depMin = 685, arrSched = baseEpochSec + 5100L, depSched = baseEpochSec + 5100L, lat = 48.5229, lon = 8.8337),
        )
        val tracker = PinnedTripTracker(
            legs = listOf(
                TrackedLegSpec(0, leg1, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = stops), tn, nextLeg),
                TrackedLegSpec(1, nextLeg, TripTrajectoryResponse("t2", routeShort = "RE 14", originName = "Stuttgart", terminusName = "Bondorf", stops = nextTripStops)),
            ),
            itinerary = ResilientItinerary(id = "it1", depMin = 600, scheduledArrMin = 685),
            policy = QualityPolicy(allowMockFixes = true),
        )

        // Mid-trip start on segment 1 (Vaihingen -> Stuttgart) at late timestamp -> triggers transfer risk alert!
        val lateStartMs = (baseEpochSec + 2950L) * 1000L
        val midStart = tracker.onLocationFix(LocationFix(48.850, 9.080, 12.0, speedMps = 25.0, timestampMs = lateStartMs, isMock = true), lateStartMs)
        assertEquals(1, midStart.activeStopIndex)
        assertEquals(TrackingState.IN_TRANSIT, midStart.state)
        assertNotNull(midStart.transferRiskAlert)
        assertTrue(midStart.transferRiskAlert.missedLikely)

        // Tunnel blackout at 60s -> TUNNEL_ESTIMATED with exponential decay; at 200s -> LIVE_ONLY
        val tunnel60 = tracker.tick(lateStartMs + 60_000L)
        assertEquals(TrackingState.GPS_LOST_DEGRADED, tunnel60.state)
        assertEquals(GpsSourceBadge.TUNNEL_ESTIMATED, tunnel60.sourceBadge)
        assertTrue(tunnel60.smoothedSpeedMps < 25.0)
        val tunnel200 = tracker.tick(lateStartMs + 200_000L)
        assertEquals(GpsSourceBadge.LIVE_ONLY, tunnel200.sourceBadge)

        // Off-route detection: 3 consecutive fixes > 5km off corridor spanning >= 20s
        tracker.onLocationFix(LocationFix(48.850, 9.350, 10.0, speedMps = 30.0, timestampMs = lateStartMs + 210_000L, isMock = true), lateStartMs + 210_000L)
        tracker.onLocationFix(LocationFix(48.850, 9.360, 10.0, speedMps = 30.0, timestampMs = lateStartMs + 220_000L, isMock = true), lateStartMs + 220_000L)
        val offRoute = tracker.onLocationFix(LocationFix(48.850, 9.370, 10.0, speedMps = 30.0, timestampMs = lateStartMs + 235_000L, isMock = true), lateStartMs + 235_000L)
        assertEquals(TrackingState.OFF_ROUTE, offRoute.state)
    }

    @Test
    fun modeBMatcherAbstainsStationaryAndHighwayAndMatchesMovingTrain() = runTest {
        val berlinHbf = NearbyStationItem("e1:4030", "4030", "Berlin Hbf", 52.525589, 13.369548, 250.0, 5558)
        val bearingSouth = GeoMath.initialBearingDeg(52.525589, 13.369548, 52.4750, 13.3653)
        val bearingEast = GeoMath.initialBearingDeg(52.525589, 13.369548, 52.5100, 13.4500)

        val iceSouth = DepartureItem(
            tripId = "10sf2",
            routeShort = "ICE 1007",
            trainCat = "ICE",
            terminusName = "München Hbf",
            stopId = "5600",
            stopName = "Berlin Hbf",
            stopSeq = 1,
            depSched = baseEpochSec - 120L,
            depRt = baseEpochSec - 120L,
            nextStopId = "3o5r",
            nextStopName = "Berlin Südkreuz",
            nextStopLat = 52.4750,
            nextStopLon = 13.3653,
            nextArrSched = baseEpochSec + 120L,
        )
        val sEast = DepartureItem(
            tripId = "s3_east",
            routeShort = "S3",
            trainCat = "S",
            terminusName = "Erkner",
            stopId = "5601",
            stopName = "Berlin Hbf",
            stopSeq = 1,
            depSched = baseEpochSec - 60L,
            nextStopId = "ost",
            nextStopName = "Alexanderplatz",
            nextStopLat = 52.5100,
            nextStopLon = 13.4500,
            nextArrSched = baseEpochSec + 240L,
        )

        val radiiQueried = mutableListOf<Double>()
        val fakeLookup = object : ModeBTransitLookup {
            override suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int): List<NearbyStationItem> {
                radiiQueried.add(radiusM)
                return if (radiusM >= 20_000.0) listOf(berlinHbf) else emptyList()
            }

            override suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int): DeparturesResponse =
                DeparturesResponse(
                    stationId = stationId,
                    stationName = "Berlin Hbf",
                    lat = 52.525589,
                    lon = 13.369548,
                    fromTs = fromTs,
                    windowMin = windowMin.toLong(),
                    departures = listOf(iceSouth, sEast),
                )
        }

        val matcher = UnpinnedTrainMatcher(fakeLookup, QualityPolicy(allowMockFixes = true))

        // 1. Stationary guard: speed < 3.0 m/s -> STATIONARY_AT_HUB
        val stationaryRes = matcher.identifyTrain(
            listOf(
                LocationFix(52.5255, 13.3695, 8.0, speedMps = 0.5, timestampMs = baseMs - 10_000L, isMock = true),
                LocationFix(52.5255, 13.3695, 8.0, speedMps = 0.4, timestampMs = baseMs, isMock = true),
            ),
            nowMs = baseMs,
        )
        assertNull(stationaryRes.primaryMatch)
        assertEquals(AbstainReason.STATIONARY_AT_HUB, stationaryRes.abstainReason)

        // 2. Highway / off-corridor guard: driving north-west (~310 deg), >55 deg off both south & east lines
        val highwayRes = matcher.identifyTrain(
            listOf(
                LocationFix(52.530, 13.360, 10.0, speedMps = 28.0, bearingDeg = 310.0, timestampMs = baseMs - 10_000L, isMock = true),
                LocationFix(52.532, 13.356, 10.0, speedMps = 28.0, bearingDeg = 310.0, timestampMs = baseMs, isMock = true),
            ),
            nowMs = baseMs,
        )
        assertNull(highwayRes.primaryMatch)
        assertEquals(AbstainReason.LOW_CONFIDENCE, highwayRes.abstainReason)

        // 3. Moving south along Berlin Hbf -> Südkreuz at ~27 m/s (matches ICE 1007 schedule & escalating 5km->20km)
        radiiQueried.clear()
        val movingRes = matcher.identifyTrain(
            listOf(
                LocationFix(52.510, 13.3682, 10.0, speedMps = 27.0, bearingDeg = bearingSouth, timestampMs = baseMs - 10_000L, isMock = true),
                LocationFix(52.500, 13.3674, 10.0, speedMps = 27.0, bearingDeg = bearingSouth, timestampMs = baseMs, isMock = true),
            ),
            nowMs = baseMs,
        )
        assertEquals(listOf(5_000.0, 20_000.0), radiiQueried)
        assertNotNull(movingRes.primaryMatch)
        assertEquals("10sf2", movingRes.primaryMatch.departure.tripId)
        assertTrue(movingRes.primaryMatch.confidence >= 0.65)
        assertTrue(abs(bearingEast - bearingSouth) > 55.0)
    }

    @Test
    fun modeBSingleFusedFixResolvesWhenDopplerMetadataPresentAndGuardsMissingFields() = runTest {
        val berlinHbf = NearbyStationItem("e1:4030", "4030", "Berlin Hbf", 52.525589, 13.369548, 250.0, 5558)
        val bearingSouth = GeoMath.initialBearingDeg(52.525589, 13.369548, 52.4750, 13.3653)
        val iceSouth = DepartureItem(
            tripId = "10sf2",
            routeShort = "ICE 1007",
            trainCat = "ICE",
            terminusName = "München Hbf",
            stopId = "5600",
            stopName = "Berlin Hbf",
            stopSeq = 1,
            depSched = baseEpochSec - 120L,
            depRt = baseEpochSec - 120L,
            nextStopId = "3o5r",
            nextStopName = "Berlin Südkreuz",
            nextStopLat = 52.4750,
            nextStopLon = 13.3653,
            nextArrSched = baseEpochSec + 120L,
        )
        val fakeLookup = object : ModeBTransitLookup {
            override suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int): List<NearbyStationItem> =
                listOf(berlinHbf)

            override suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int): DeparturesResponse =
                DeparturesResponse(
                    stationId = stationId,
                    stationName = "Berlin Hbf",
                    lat = 52.525589,
                    lon = 13.369548,
                    fromTs = fromTs,
                    windowMin = windowMin.toLong(),
                    departures = listOf(iceSouth),
                )
        }
        val matcher = UnpinnedTrainMatcher(fakeLookup, QualityPolicy.forModeBIdentify(allowMockFixes = true))

        // 1. Single fused moving fix with speed + bearing + good accuracy -> matches immediately
        val singleMoving = matcher.identifyTrain(
            listOf(LocationFix(52.500, 13.3674, 25.0, speedMps = 27.0, bearingDeg = bearingSouth, timestampMs = baseMs, isMock = true)),
            nowMs = baseMs,
        )
        assertNotNull(singleMoving.primaryMatch)
        assertEquals("10sf2", singleMoving.primaryMatch.departure.tripId)
        assertNull(singleMoving.abstainReason)

        // 2. Single fused stationary fix -> STATIONARY_AT_HUB immediately
        val singleStationary = matcher.identifyTrain(
            listOf(LocationFix(52.5255, 13.3695, 25.0, speedMps = 0.3, timestampMs = baseMs, isMock = true)),
            nowMs = baseMs,
        )
        assertEquals(AbstainReason.STATIONARY_AT_HUB, singleStationary.abstainReason)

        // 3. Single fix missing speed -> INSUFFICIENT_FIXES
        val noSpeed = matcher.identifyTrain(
            listOf(LocationFix(52.500, 13.3674, 25.0, speedMps = null, bearingDeg = bearingSouth, timestampMs = baseMs, isMock = true)),
            nowMs = baseMs,
        )
        assertEquals(AbstainReason.INSUFFICIENT_FIXES, noSpeed.abstainReason)

        // 4. Single moving fix missing bearing -> INSUFFICIENT_FIXES
        val noBearing = matcher.identifyTrain(
            listOf(LocationFix(52.500, 13.3674, 25.0, speedMps = 27.0, bearingDeg = null, timestampMs = baseMs, isMock = true)),
            nowMs = baseMs,
        )
        assertEquals(AbstainReason.INSUFFICIENT_FIXES, noBearing.abstainReason)

        // 5. Single moving fix with poor accuracy (> 200m downgradeAccuracyM) -> INSUFFICIENT_FIXES
        val poorAccuracy = matcher.identifyTrain(
            listOf(LocationFix(52.500, 13.3674, 300.0, speedMps = 27.0, bearingDeg = bearingSouth, timestampMs = baseMs, isMock = true)),
            nowMs = baseMs,
        )
        assertEquals(AbstainReason.INSUFFICIENT_FIXES, poorAccuracy.abstainReason)

        // 6. Single coarse Wi-Fi/cell fix reporting synthetic speed = 0.0 (accuracy > 35m) -> INSUFFICIENT_FIXES (not false STATIONARY_AT_HUB)
        val coarseZeroSpeed = matcher.identifyTrain(
            listOf(LocationFix(52.5255, 13.3695, 60.0, speedMps = 0.0, timestampMs = baseMs, isMock = true)),
            nowMs = baseMs,
        )
        assertEquals(AbstainReason.INSUFFICIENT_FIXES, coarseZeroSpeed.abstainReason)
    }

    @Test
    fun qualityGateMissingSpeedDoesNotPoisonSecondFixEmaSpeed() {
        val gate = LocationQualityGate(QualityPolicy.forModeBIdentify(allowMockFixes = true))
        val first = assertIs<QualityGateOutcome.Accepted>(
            gate.evaluate(LocationFix(52.5255, 13.3695, 25.0, speedMps = null, timestampMs = baseMs, isMock = true), baseMs)
        )
        assertEquals(0.0, first.gated.smoothedSpeedMps, 1e-6)

        // Second fix 2s later at 30 m/s with 40m accuracy must initialize EMA at 30.0 (not 0.30 * 30.0 = 9.0)
        val second = assertIs<QualityGateOutcome.Accepted>(
            gate.evaluate(LocationFix(52.5250, 13.3695, 40.0, speedMps = 30.0, timestampMs = baseMs + 2_000L, isMock = true), baseMs + 2_000L)
        )
        assertEquals(30.0, second.gated.smoothedSpeedMps, 1e-6)
    }

    @Test
    fun railTrackingPolicyAndIntervalsAvoidLongWaitsAndCoarseStationStall() {
        val trackingPolicy = QualityPolicy.forRailTracking(allowMockFixes = true)
        val gate = LocationQualityGate(trackingPolicy)
        // 45s-old fix and 180m rail-car fix are accepted without downgrade under rail policy
        val accepted = assertIs<QualityGateOutcome.Accepted>(
            gate.evaluate(LocationFix(49.4796, 8.4694, 180.0, speedMps = 0.5, timestampMs = baseMs - 45_000L, isMock = true), baseMs)
        )
        assertFalse(accepted.gated.isDowngraded)

        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val leg = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val tracker = PinnedTripTracker(
            legs = listOf(TrackedLegSpec(0, leg, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = stops))),
            policy = trackingPolicy,
        )
        assertEquals(10_000L, tracker.currentProgress().recommendedIntervalMs)

        // At Mannheim station -> stays at 10s interval (not 30s!)
        val atStation = tracker.onLocationFix(LocationFix(49.4796, 8.4694, 15.0, speedMps = 0.2, timestampMs = baseMs, isMock = true), baseMs)
        assertEquals(TrackingState.AT_STATION, atStation.state)
        assertEquals(10_000L, atStation.recommendedIntervalMs)

        // Coarse cell/Wi-Fi fixes (300m, downgraded > 250m) ~2.5km then ~5km down corridor at realistic ICE speed (~51-57 m/s) exit AT_STATION cleanly
        tracker.onLocationFix(LocationFix(49.460, 8.488, 300.0, speedMps = 50.0, timestampMs = baseMs + 50_000L, isMock = true), baseMs + 50_000L)
        val departed = tracker.onLocationFix(LocationFix(49.440, 8.506, 300.0, speedMps = 55.0, timestampMs = baseMs + 95_000L, isMock = true), baseMs + 95_000L)
        assertEquals(TrackingState.IN_TRANSIT, departed.state)
        assertEquals(10_000L, departed.recommendedIntervalMs)
    }
}
