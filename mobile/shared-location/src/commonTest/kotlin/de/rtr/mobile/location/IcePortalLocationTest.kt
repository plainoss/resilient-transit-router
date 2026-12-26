package de.rtr.mobile.location

import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.DeparturesResponse
import de.rtr.mobile.domain.FallbackOption
import de.rtr.mobile.domain.IcePortalAnchorStop
import de.rtr.mobile.domain.IcePortalProbeResult
import de.rtr.mobile.domain.IcePortalStatusLocationSnapshot
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.OnboardGpsValidity
import de.rtr.mobile.domain.OnboardInternetQuality
import de.rtr.mobile.domain.OnboardNextStopSummary
import de.rtr.mobile.domain.OnboardTrainTelemetry
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.TransferNode
import de.rtr.mobile.domain.TripStopInfo
import de.rtr.mobile.domain.TripTrajectoryResponse
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class IcePortalLocationTest {
    private val baseEpochSec = 1_766_750_000L
    private val baseMs = baseEpochSec * 1000L

    private fun sampleTelemetry(
        trainLabel: String = "ICE 881",
        trainType: String = "ICE",
        trainNumber: String = "881",
        finalStationName: String? = "München Hbf",
    ) = OnboardTrainTelemetry(
        trainLabel = trainLabel,
        trainType = trainType,
        trainNumber = trainNumber,
        speedKmh = 216.0,
        gpsValidity = OnboardGpsValidity.VALID,
        internetQuality = OnboardInternetQuality.HIGH,
        tzn = "Tz9007",
        series = "412",
        wagonClass = "SECOND",
        nextStop = OnboardNextStopSummary(name = "München Hbf", evaNr = "8000261"),
        finalStationName = finalStationName,
    )

    @Test
    fun icePortalMatcherResolvesNonTerminalAnchorViaNearbyAndMatchesIce881() = runTest {
        val capturedStationQueries = mutableListOf<String>()
        val capturedFromTs = mutableListOf<Long>()
        val capturedWindowMin = mutableListOf<Int>()

        val wuerzburgAnchorDepSec = baseEpochSec - 900L
        val wuerzburgActualDepSec = baseEpochSec - 600L

        val probe = IcePortalProbeResult(
            connected = true,
            wifiBound = true,
            latencyMs = 85L,
            telemetry = sampleTelemetry(finalStationName = "München Hbf"),
            anchorStops = listOf(
                // First stop in list is non-terminal last passed stop; second is terminal stop (should be skipped)
                IcePortalAnchorStop(
                    name = "Würzburg Hbf",
                    evaNr = "8000260",
                    lat = 49.8018,
                    lon = 9.9358,
                    schedDepEpochSec = wuerzburgAnchorDepSec,
                    actualDepEpochSec = wuerzburgActualDepSec,
                    isTerminus = false,
                ),
                IcePortalAnchorStop(
                    name = "München Hbf",
                    evaNr = "8000261",
                    lat = 48.1402,
                    lon = 11.5583,
                    schedDepEpochSec = null,
                    actualDepEpochSec = null,
                    isTerminus = true,
                ),
            ),
        )

        val nearbyHits = listOf(
            // Closer bus/tram stop with non-matching name should lose to folded station name match "Würzburg Hbf"
            NearbyStationItem("e1:bus1", "bus1", "Würzburg Busbahnhof", 49.8015, 9.9355, distanceM = 40.0, departureCount = 200),
            NearbyStationItem("e1:wue", "wue", "Würzburg Hbf", 49.8018, 9.9358, distanceM = 90.0, departureCount = 900),
        )

        val matchingDep = DepartureItem(
            tripId = "trip_ice881",
            routeShort = "ICE 881",
            trainCat = "ICE",
            terminusName = "München Hbf",
            stopId = "e1:wue",
            stopName = "Würzburg Hbf",
            stopSeq = 4,
            depSched = wuerzburgAnchorDepSec,
            depRt = wuerzburgActualDepSec,
        )
        val unrelatedDep = DepartureItem(
            tripId = "trip_re10",
            routeShort = "RE 10",
            trainCat = "RE",
            terminusName = "Nürnberg Hbf",
            stopId = "e1:wue",
            stopName = "Würzburg Hbf",
            stopSeq = 1,
            depSched = wuerzburgAnchorDepSec,
        )

        val lookup = object : ModeBTransitLookup {
            override suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int): List<NearbyStationItem> {
                assertEquals(2_000.0, radiusM)
                return nearbyHits
            }

            override suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int): DeparturesResponse {
                capturedStationQueries.add(stationId)
                capturedFromTs.add(fromTs)
                capturedWindowMin.add(windowMin)
                return DeparturesResponse(
                    stationId = stationId,
                    stationName = "Würzburg Hbf",
                    fromTs = fromTs,
                    windowMin = windowMin.toLong(),
                    departures = listOf(unrelatedDep, matchingDep),
                )
            }
        }

        val result = IcePortalTrainMatcher(lookup).matchOnboardTrain(probe, baseMs)
        assertEquals(ModeBMatchSource.WIFI_ON_ICE, result.matchSource)
        assertNull(result.abstainReason)
        assertNotNull(result.onboardTelemetry)
        assertEquals(listOf("e1:wue"), capturedStationQueries)
        assertEquals(listOf(wuerzburgAnchorDepSec - 300L), capturedFromTs)
        assertEquals(listOf(180), capturedWindowMin)

        val primary = assertNotNull(result.primaryMatch)
        assertEquals("trip_ice881", primary.departure.tripId)
        assertEquals("e1:wue", primary.station.id)
        assertEquals(0.98, primary.confidence, 1e-6)
    }

    @Test
    fun icePortalMatcherFallsBackToSearchStationsAndTieBreaksByTerminusAndProximity() = runTest {
        val anchorDepSec = baseEpochSec - 300L
        val probe = IcePortalProbeResult(
            connected = true,
            wifiBound = true,
            latencyMs = 50L,
            telemetry = sampleTelemetry(
                trainLabel = "ICE 541/551",
                trainType = "ICE",
                trainNumber = "541/551",
                finalStationName = "Köln Hbf",
            ),
            anchorStops = listOf(
                // No coordinates -> forces searchStations fallback
                IcePortalAnchorStop(
                    name = "Hannover Hbf",
                    evaNr = "8000152",
                    lat = null,
                    lon = null,
                    schedDepEpochSec = anchorDepSec,
                    actualDepEpochSec = null,
                    isTerminus = false,
                ),
            ),
        )

        val wrongTerminus = DepartureItem(
            tripId = "trip_541_old",
            routeShort = "ICE 541",
            trainCat = "ICE",
            terminusName = "Düsseldorf Hbf",
            stopId = "e1:han",
            stopName = "Hannover Hbf",
            stopSeq = 2,
            depSched = anchorDepSec - 100L,
        )
        val rightTerminus = DepartureItem(
            tripId = "trip_541_koeln",
            routeShort = "541",
            trainCat = "ICE",
            terminusName = "Köln Hbf",
            stopId = "e1:han",
            stopName = "Hannover Hbf",
            stopSeq = 2,
            depSched = anchorDepSec + 60L,
        )

        var searchedQuery: String? = null
        val lookup = object : ModeBTransitLookup {
            override suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int): List<NearbyStationItem> =
                emptyList()

            override suspend fun searchStations(query: String, limit: Int): List<StationSearchItem> {
                searchedQuery = query
                return listOf(StationSearchItem(id = "e1:han", gtfsId = "han", name = "Hannover Hbf", dailyDepartures = 3000))
            }

            override suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int): DeparturesResponse =
                DeparturesResponse(
                    stationId = stationId,
                    stationName = "Hannover Hbf",
                    fromTs = fromTs,
                    windowMin = windowMin.toLong(),
                    departures = listOf(wrongTerminus, rightTerminus),
                )
        }

        val result = IcePortalTrainMatcher(lookup).matchOnboardTrain(probe, baseMs)
        assertEquals("Hannover Hbf", searchedQuery)
        assertEquals(ModeBMatchSource.WIFI_ON_ICE, result.matchSource)
        assertNull(result.abstainReason)
        val primary = assertNotNull(result.primaryMatch)
        assertEquals("trip_541_koeln", primary.departure.tripId)
        assertEquals(0.98, primary.confidence, 1e-6)
        assertEquals(2, result.candidates.size)
    }

    @Test
    fun icePortalMatcherGives090ConfidenceWhenTrainMatchesAloneAndNullAbstainWhenUnmatched() = runTest {
        val probe = IcePortalProbeResult(
            connected = true,
            wifiBound = true,
            latencyMs = 40L,
            telemetry = sampleTelemetry(
                trainLabel = "ICE 881",
                finalStationName = "Basel SBB",
            ),
            anchorStops = listOf(
                IcePortalAnchorStop(
                    name = "Göttingen",
                    evaNr = "8000128",
                    lat = 51.5366,
                    lon = 9.9261,
                    schedDepEpochSec = null,
                    actualDepEpochSec = null,
                    isTerminus = false,
                ),
            ),
        )

        // Train label matches, but terminus differs and anchor had no dep times (and depSched is > 30min from anchor)
        val trainOnlyDep = DepartureItem(
            tripId = "trip_881_other_terminus",
            routeShort = "ICE 881",
            trainCat = "ICE",
            terminusName = "München Hbf",
            stopId = "e1:goe",
            stopName = "Göttingen",
            stopSeq = 3,
            depSched = baseEpochSec - 300L,
        )

        val lookupTrainOnly = object : ModeBTransitLookup {
            override suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int) =
                listOf(NearbyStationItem("e1:goe", "goe", "Göttingen", 51.5366, 9.9261, 30.0, 400))

            override suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int) =
                DeparturesResponse(stationId, "Göttingen", 51.5366, 9.9261, fromTs, windowMin.toLong(), departures = listOf(trainOnlyDep))
        }

        val resTrainOnly = IcePortalTrainMatcher(lookupTrainOnly).matchOnboardTrain(probe, baseMs)
        assertNotNull(resTrainOnly.primaryMatch)
        assertEquals(0.90, resTrainOnly.primaryMatch.confidence, 1e-6)
        assertNull(resTrainOnly.abstainReason)

        // Unmatched on rtr server -> primaryMatch == null, abstainReason == null, telemetry preserved
        val lookupEmpty = object : ModeBTransitLookup {
            override suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int) =
                listOf(NearbyStationItem("e1:goe", "goe", "Göttingen", 51.5366, 9.9261, 30.0, 400))

            override suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int) =
                DeparturesResponse(stationId, "Göttingen", 51.5366, 9.9261, fromTs, windowMin.toLong(), departures = emptyList())
        }
        val resUnmatched = IcePortalTrainMatcher(lookupEmpty).matchOnboardTrain(probe, baseMs)
        assertNull(resUnmatched.primaryMatch)
        assertNull(resUnmatched.abstainReason)
        assertEquals(ModeBMatchSource.WIFI_ON_ICE, resUnmatched.matchSource)
        assertEquals("ICE 881", resUnmatched.onboardTelemetry?.trainLabel)
    }

    @Test
    fun pinnedTripOnboardRoofGpsAdvancesStopsPrioritizesOverPhoneGpsAndResumesAfterStale() {
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val leg = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val tracker = PinnedTripTracker(
            legs = listOf(TrackedLegSpec(0, leg, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = stops))),
            policy = QualityPolicy(allowMockFixes = false),
        )

        // Initial phone GPS at Mannheim Hbf
        val p0 = tracker.onLocationFix(
            LocationFix(49.4796, 8.4694, accuracyM = 12.0, speedMps = 0.3, timestampMs = baseMs),
            baseMs,
        )
        assertEquals(GpsSourceBadge.GPS_LIVE, p0.sourceBadge)
        assertEquals(TrackingState.AT_STATION, p0.state)

        // Simultaneous onboard roof GPS even at same/close timestamp uses separate onboardGate (never rejected as STALE_FIX)
        val roof1 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(
                lat = 49.465,
                lon = 8.483,
                speedMps = 30.0,
                gpsValid = true,
                observedAtMs = baseMs,
            ),
            nowMs = baseMs,
        )
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, roof1.sourceBadge)

        val roof2 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(
                lat = 49.440,
                lon = 8.506,
                speedMps = 40.0,
                gpsValid = true,
                observedAtMs = baseMs + 10_000L,
            ),
            nowMs = baseMs + 10_000L,
        )
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, roof2.sourceBadge)
        assertEquals(TrackingState.IN_TRANSIT, roof2.state)

        // Weaker phone GPS arriving within 20_000L ms is ignored so pocket GPS does not overwrite roof GPS
        val ignoredPhone = tracker.onLocationFix(
            LocationFix(49.4790, 8.4700, accuracyM = 180.0, speedMps = 1.0, timestampMs = baseMs + 25_000L),
            nowMs = baseMs + 25_000L,
        )
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, ignoredPhone.sourceBadge)
        assertEquals(TrackingState.IN_TRANSIT, ignoredPhone.state)

        // tick() while onboard telemetry <= 25_000L ms skips GPS_LOST_DEGRADED and TUNNEL_ESTIMATED
        val tickActive = tracker.tick(baseMs + 34_000L)
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, tickActive.sourceBadge)
        assertEquals(TrackingState.IN_TRANSIT, tickActive.state)

        // Once onboard GPS is > 25_000L ms stale, phone GPS resumes seamlessly
        val resumedPhone = tracker.onLocationFix(
            LocationFix(48.880, 9.035, accuracyM = 10.0, speedMps = 40.0, timestampMs = baseMs + 38_000L),
            nowMs = baseMs + 38_000L,
        )
        assertEquals(GpsSourceBadge.GPS_LIVE, resumedPhone.sourceBadge)
        assertEquals(1, resumedPhone.activeStopIndex)
    }

    @Test
    fun pinnedTripTunnelOdometryIntegratesBoundedDistanceTransitionsAndBlocksTunnelDecay() {
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val leg1 = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val leg2 = LegInfo(tripId = "t2", routeShort = "RE 14", fromId = "s_st", toId = "s_bon", depMin = 650, arrMin = 685)
        val tn = TransferNode(
            stationId = "s_st",
            stationName = "Stuttgart Hbf",
            scheduledBufferMin = 8,
            effectiveBufferMin = 8,
            minTransferMin = 6,
            fallbacks = listOf(FallbackOption(nextRouteShort = "RE 14", nextDepMin = 710, scheduledFinalArrMin = 745)),
        )
        val leg2Stops = listOf(
            TripStopInfo(0, "s_st", "Stuttgart Hbf", arrMin = 650, depMin = 650, arrSched = baseEpochSec + 3000L, depSched = baseEpochSec + 3000L, lat = 48.7840, lon = 9.1816),
            TripStopInfo(1, "s_bon", "Bondorf", arrMin = 685, depMin = 685, arrSched = baseEpochSec + 5100L, depSched = baseEpochSec + 5100L, lat = 48.5229, lon = 8.8337),
        )

        val tracker = PinnedTripTracker(
            legs = listOf(
                TrackedLegSpec(0, leg1, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = stops), tn, leg2),
                TrackedLegSpec(1, leg2, TripTrajectoryResponse("t2", routeShort = "RE 14", originName = "Stuttgart", terminusName = "Bondorf", stops = leg2Stops)),
            ),
            itinerary = ResilientItinerary(id = "it1", depMin = 600, scheduledArrMin = 685),
            policy = QualityPolicy(allowMockFixes = false),
        )

        // Start in tunnel with NO prior GPS fix (`lastValidFix == null`) and wheel-odometry speed >= 5.0 m/s
        val t0 = baseMs
        val p1 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(
                lat = null,
                lon = null,
                speedMps = 50.0,
                gpsValid = false,
                observedAtMs = t0,
            ),
            nowMs = t0,
        )
        assertEquals(TrackingState.IN_TRANSIT, p1.state)
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, p1.sourceBadge)
        assertEquals(50.0, p1.smoothedSpeedMps, 1e-6)
        val initialRem = assertNotNull(p1.remainingDistanceM)
        assertTrue(initialRem > 60_000.0)
        assertNotNull(p1.gpsEtaSec)
        assertNotNull(p1.transferRiskAlert)

        // Advance 10s -> integrates (50 * 10) / 1.15 ~= 434.78 m
        val p2 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = null, lon = null, speedMps = 50.0, gpsValid = false, observedAtMs = t0 + 10_000L),
            nowMs = t0 + 10_000L,
        )
        val remAfter10s = assertNotNull(p2.remainingDistanceM)
        val delta10s = initialRem - remAfter10s
        assertTrue(delta10s in 400.0..460.0, "Expected ~434.8m delta in 10s, got $delta10s")
        assertTrue(p2.segmentProgress > p1.segmentProgress)

        // Large gap (120s) is bounded by dtSec <= 30.0 (<= 50 * 30 / 1.15 = 1304.35 m)
        val p3 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = null, lon = null, speedMps = 50.0, gpsValid = false, observedAtMs = t0 + 130_000L),
            nowMs = t0 + 130_000L,
        )
        val remAfterGap = assertNotNull(p3.remainingDistanceM)
        val deltaGap = remAfter10s - remAfterGap
        assertTrue(deltaGap in 1_250.0..1_350.0, "Expected bounded 30s delta (~1304m), got $deltaGap")

        // tick() within 25s keeps ONBOARD_WIFI & IN_TRANSIT without GPS_LOST_DEGRADED or speed decay
        val tickActive = tracker.tick(t0 + 150_000L)
        assertEquals(TrackingState.IN_TRANSIT, tickActive.state)
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, tickActive.sourceBadge)
        assertEquals(50.0, tickActive.smoothedSpeedMps, 1e-6)

        // Once > 45s stale with no prior GPS fix, degrades cleanly from ONBOARD_WIFI -> LIVE_ONLY
        val tickStale = tracker.tick(t0 + 180_000L)
        assertEquals(TrackingState.GPS_LOST_DEGRADED, tickStale.state)
        assertEquals(GpsSourceBadge.LIVE_ONLY, tickStale.sourceBadge)
    }

    @Test
    fun pinnedTripTunnelOdometryCapsProgressAt098() {
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val leg = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val tracker = PinnedTripTracker(
            legs = listOf(TrackedLegSpec(0, leg, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = stops))),
            policy = QualityPolicy(allowMockFixes = false),
        )

        // Place roof GPS 1,000m before Vaihingen (Enz)
        tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = 48.951, lon = 8.946, speedMps = 60.0, gpsValid = true, observedAtMs = baseMs),
            nowMs = baseMs,
        )
        // First tunnel odometry tick initializes dtSec = 0
        tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = null, lon = null, speedMps = 80.0, gpsValid = false, observedAtMs = baseMs + 5_000L),
            nowMs = baseMs + 5_000L,
        )
        // Subsequent tunnel odometry tick at 80 m/s for 30s (2087m > remaining ~1000m) must cap at 0.98
        val capped = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = null, lon = null, speedMps = 80.0, gpsValid = false, observedAtMs = baseMs + 35_000L),
            nowMs = baseMs + 35_000L,
        )
        assertEquals(0.98, capped.segmentProgress, 1e-6)
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, capped.sourceBadge)
    }

    @Test
    fun icePortalMatcherQueriesActualDepartureFallbackWhenDenseHubTruncatesInitial100() = runTest {
        val schedDepSec = baseEpochSec - 2_400L
        val actualDepSec = baseEpochSec // +40 min delay at busy hub
        val probe = IcePortalProbeResult(
            connected = true,
            wifiBound = true,
            latencyMs = 55L,
            telemetry = sampleTelemetry(trainLabel = "ICE 881", finalStationName = "München Hbf"),
            anchorStops = listOf(
                IcePortalAnchorStop(
                    name = "Frankfurt (Main) Hbf",
                    evaNr = "8000105",
                    lat = 50.1071,
                    lon = 8.6638,
                    schedDepEpochSec = schedDepSec,
                    actualDepEpochSec = actualDepSec,
                    isTerminus = false,
                ),
            ),
        )

        val densePriorDepartures = (0 until 100).map { idx ->
            DepartureItem(
                tripId = "sbahn-$idx",
                routeShort = "S ${idx % 9 + 1}",
                trainCat = "S",
                terminusName = "Frankfurt Süd",
                stopId = "e1:ffm",
                stopName = "Frankfurt (Main) Hbf",
                stopSeq = 1,
                depSched = (schedDepSec - 300L) + idx * 20L,
            )
        }
        val delayedIce = DepartureItem(
            tripId = "trip_ice881_delayed",
            routeShort = "ICE 881",
            trainCat = "ICE",
            terminusName = "München Hbf",
            stopId = "e1:ffm",
            stopName = "Frankfurt (Main) Hbf",
            stopSeq = 2,
            depSched = schedDepSec,
            depRt = actualDepSec,
            depDelayMin = 40.0,
        )

        val capturedFromTs = mutableListOf<Long>()
        val capturedLimits = mutableListOf<Int>()
        val lookup = object : ModeBTransitLookup {
            override suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int) =
                listOf(NearbyStationItem("e1:ffm", "ffm", "Frankfurt (Main) Hbf", 50.1071, 8.6638, 50.0, 5000))

            override suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int): DeparturesResponse {
                capturedFromTs.add(fromTs)
                capturedLimits.add(limit)
                val deps = if (fromTs < actualDepSec - 300L) {
                    densePriorDepartures
                } else {
                    listOf(delayedIce)
                }
                return DeparturesResponse(
                    stationId = stationId,
                    stationName = "Frankfurt (Main) Hbf",
                    fromTs = fromTs,
                    windowMin = windowMin.toLong(),
                    departures = deps,
                )
            }
        }

        val result = IcePortalTrainMatcher(lookup).matchOnboardTrain(probe, baseMs + 60_000L)
        assertEquals(listOf(schedDepSec - 300L, actualDepSec - 300L), capturedFromTs)
        assertEquals(listOf(100, 100), capturedLimits)
        assertNull(result.abstainReason)
        val primary = assertNotNull(result.primaryMatch)
        assertEquals("trip_ice881_delayed", primary.departure.tripId)
        assertEquals(0.98, primary.confidence, 1e-6)
    }
}
