package de.rtr.mobile.location

import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.DeparturesResponse
import de.rtr.mobile.domain.IcePortalAnchorStop
import de.rtr.mobile.domain.IcePortalProbeResult
import de.rtr.mobile.domain.IcePortalStatusLocationSnapshot
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.OnboardGpsValidity
import de.rtr.mobile.domain.OnboardInternetQuality
import de.rtr.mobile.domain.OnboardTrainTelemetry
import de.rtr.mobile.domain.TripTrajectoryResponse
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class IcePortalLocationChallengerTest {
    private val baseEpochSec = 1_798_441_800L // 2026-12-28 08:30 CET
    private val baseMs = baseEpochSec * 1000L

    /**
     * Regression probe derived from live rtr-serve (http://100.83.241.12:8084) behavior at München Hbf (e1:11vv):
     * At peak morning hours, ~50 S-Bahn/RE/RB departures depart within the 30 minutes BEFORE an ICE's scheduled departure.
     * Querying `fromTs = schedDep - 1800` with `limit = 50` fills all 50 slots before/at `schedDep` and truncates out
     * the target ICE (especially when on-time after 50 earlier departures or delayed by >= 5 min).
     */
    @Test
    fun highFrequencyHubDoesNotTruncateTargetIceBehindPriorHalfHourDepartures() = runTest {
        val anchorSchedSec = baseEpochSec // 08:30:00
        val anchorActualSec = baseEpochSec + 420L // +7 min delay (08:37:00)

        val probe = IcePortalProbeResult(
            connected = true,
            wifiBound = true,
            latencyMs = 45L,
            telemetry = OnboardTrainTelemetry(
                trainLabel = "ICE 60",
                trainType = "ICE",
                trainNumber = "60",
                speedKmh = 180.0,
                gpsValidity = OnboardGpsValidity.VALID,
                internetQuality = OnboardInternetQuality.HIGH,
                finalStationName = "Basel SBB",
            ),
            anchorStops = listOf(
                IcePortalAnchorStop(
                    name = "München Hbf",
                    evaNr = "8000261",
                    lat = 48.140232,
                    lon = 11.558335,
                    schedDepEpochSec = anchorSchedSec,
                    actualDepEpochSec = anchorActualSec,
                    isTerminus = false,
                ),
            ),
        )

        // Simulate realistic rtr-serve /api/departures density at München Hbf (e1:11vv):
        // ~1.7 S-Bahn/RE/RB departures per minute -> 52 departures in [08:00, 08:31), plus ICE 60 at 08:37.
        val allDepartures = (0 until 52).map { idx ->
            val depTs = anchorSchedSec - 1800L + (idx * 35L) // spans 08:00:00 .. 08:29:45
            DepartureItem(
                tripId = "sbahn-$idx",
                routeShort = "S ${idx % 8 + 1}",
                trainCat = "S",
                terminusName = "München Ost",
                stopId = "e1:11vv",
                stopName = "München Hbf",
                stopSeq = 1,
                depSched = depTs,
            )
        } + DepartureItem(
            tripId = "trip-ice-60",
            routeShort = "ICE 60",
            trainCat = "ICE",
            terminusName = "Basel SBB",
            stopId = "e1:11vv",
            stopName = "München Hbf",
            stopSeq = 1,
            depSched = anchorSchedSec,
            depRt = anchorActualSec,
            depDelayMin = 7.0,
        )

        val lookup = object : ModeBTransitLookup {
            override suspend fun getNearbyStations(lat: Double, lon: Double, radiusM: Double, limit: Int) =
                listOf(NearbyStationItem("e1:11vv", "11vv", "München Hbf", 48.140232, 11.558335, 94.0, 6467))

            override suspend fun getDepartures(stationId: String, fromTs: Long, windowMin: Int, limit: Int): DeparturesResponse {
                val endTs = fromTs + windowMin * 60L
                val serverCap = limit.coerceIn(1, 100)
                val filtered = allDepartures
                    .filter { (it.depRt ?: it.depSched) in fromTs..endTs }
                    .sortedBy { it.depRt ?: it.depSched }
                    .take(serverCap)
                return DeparturesResponse(
                    stationId = stationId,
                    stationName = "München Hbf",
                    fromTs = fromTs,
                    windowMin = windowMin.toLong(),
                    departures = filtered,
                )
            }
        }

        val result = IcePortalTrainMatcher(lookup).matchOnboardTrain(probe, baseMs + 600_000L)
        val primary = assertNotNull(
            result.primaryMatch,
            "Expected ICE 60 to be matched at busy hub München Hbf without being truncated by 50 prior S-Bahn departures",
        )
        assertEquals("trip-ice-60", primary.departure.tripId)
    }

    @Test
    fun rapidInterleavedPhoneGpsOnboardRoofAndTunnelOdometryHandover() {
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val leg = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val tracker = PinnedTripTracker(
            legs = listOf(TrackedLegSpec(0, leg, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = stops))),
            policy = QualityPolicy(allowMockFixes = false),
        )

        // 1. Phone GPS at station
        val p0 = tracker.onLocationFix(LocationFix(49.4796, 8.4694, accuracyM = 15.0, speedMps = 0.5, timestampMs = baseMs), baseMs)
        assertEquals(GpsSourceBadge.GPS_LIVE, p0.sourceBadge)

        // 2. Rapid onboard roof GPS at same timestamp -> uses onboardGate, succeeds
        val p1 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = 49.460, lon = 8.488, speedMps = 35.0, gpsValid = true, observedAtMs = baseMs),
            nowMs = baseMs,
        )
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, p1.sourceBadge)

        // 3. Enter tunnel (gpsValid=false, odometry speed=60 m/s) -> advances monotonically, stays IN_TRANSIT
        val p2 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = null, lon = null, speedMps = 60.0, gpsValid = false, observedAtMs = baseMs + 10_000L),
            nowMs = baseMs + 10_000L,
        )
        val p3 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = null, lon = null, speedMps = 60.0, gpsValid = false, observedAtMs = baseMs + 20_000L),
            nowMs = baseMs + 20_000L,
        )
        assertEquals(TrackingState.IN_TRANSIT, p3.state)
        assertTrue(p3.segmentProgress > p2.segmentProgress)

        // 4. Exit tunnel -> roof GPS resumes cleanly without STALE_FIX
        val p4 = tracker.onOnboardTelemetry(
            IcePortalStatusLocationSnapshot(lat = 49.350, lon = 8.587, speedMps = 65.0, gpsValid = true, observedAtMs = baseMs + 30_000L),
            nowMs = baseMs + 30_000L,
        )
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, p4.sourceBadge)
        assertTrue(p4.segmentProgress > p3.segmentProgress)

        // 5. Phone GPS within 20s window is suppressed; after >25s stale onboard, phone GPS takes over cleanly
        val suppressed = tracker.onLocationFix(
            LocationFix(49.4796, 8.4694, accuracyM = 120.0, speedMps = 1.0, timestampMs = baseMs + 40_000L),
            nowMs = baseMs + 40_000L,
        )
        assertEquals(GpsSourceBadge.ONBOARD_WIFI, suppressed.sourceBadge)

        val handover = tracker.onLocationFix(
            LocationFix(49.250, 8.678, accuracyM = 10.0, speedMps = 60.0, timestampMs = baseMs + 60_000L),
            nowMs = baseMs + 60_000L,
        )
        assertEquals(GpsSourceBadge.GPS_LIVE, handover.sourceBadge)
        assertEquals(TrackingState.IN_TRANSIT, handover.state)
    }
}
