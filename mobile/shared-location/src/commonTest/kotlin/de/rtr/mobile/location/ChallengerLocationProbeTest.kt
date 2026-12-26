package de.rtr.mobile.location

import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.TripStopInfo
import de.rtr.mobile.domain.TripTrajectoryResponse
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

class ChallengerLocationProbeTest {
    private val baseEpochSec = 1_798_191_000L
    private val baseMs = baseEpochSec * 1000L

    @Test
    fun probeTunnelRepeatedTicksDoNotCompoundCumulativeDistance() {
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val leg = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val tracker = PinnedTripTracker(
            legs = listOf(TrackedLegSpec(0, leg, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = stops))),
            policy = QualityPolicy(allowMockFixes = true),
        )

        // Start mid-segment ~5km out from Mannheim at 40 m/s (~71 km straight-line segment)
        val bearing = GeoMath.initialBearingDeg(49.4796, 8.4694, 48.9436, 8.9531)
        tracker.onLocationFix(LocationFix(49.440, 8.506, 10.0, speedMps = 40.0, bearingDeg = bearing, timestampMs = baseMs, isMock = true), baseMs)
        val preTunnel = tracker.onLocationFix(LocationFix(49.436, 8.510, 10.0, speedMps = 40.0, bearingDeg = bearing, timestampMs = baseMs + 10_000L, isMock = true), baseMs + 10_000L)
        assertEquals(TrackingState.IN_TRANSIT, preTunnel.state)
        val remAtLoss = preTunnel.remainingDistanceM!!

        // Repeatedly tick every 10s from 50s to 180s after lastValidFix (realistic FGS/UI polling)
        val lastFixMs = baseMs + 10_000L
        var latest = preTunnel
        for (sec in 50..180 step 10) {
            latest = tracker.tick(lastFixMs + sec * 1000L)
        }
        assertEquals(GpsSourceBadge.TUNNEL_ESTIMATED, latest.sourceBadge)
        // Analytical upper bound of distance travelled in 180s at 40 m/s with exp(-t/120) decay / 1.15 curvature:
        // <= 40 * 120 * (1 - exp(-1.5)) / 1.15 ~= 3,243 m.
        val consumedM = remAtLoss - latest.remainingDistanceM!!
        assertTrue(
            consumedM <= 3_500.0,
            "Expected <= 3500m consumed in 180s tunnel decay, but consumed ${consumedM}m (remAtLoss=$remAtLoss, finalRem=${latest.remainingDistanceM})",
        )
    }

    @Test
    fun probePostTunnelRecoveryWithModerateCrossTrackDoesNotStayStuckInGpsLost() {
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(baseEpochSec)
        val leg = LegInfo(tripId = "t1", routeShort = "ICE 47", fromId = "s_ma", toId = "s_st", depMin = 600, arrMin = 642)
        val tracker = PinnedTripTracker(
            legs = listOf(TrackedLegSpec(0, leg, TripTrajectoryResponse("t1", routeShort = "ICE 47", originName = "Mannheim", terminusName = "Stuttgart", stops = stops))),
            policy = QualityPolicy(allowMockFixes = true),
        )

        val bearing = GeoMath.initialBearingDeg(49.4796, 8.4694, 48.9436, 8.9531)
        tracker.onLocationFix(LocationFix(49.440, 8.506, 10.0, speedMps = 40.0, bearingDeg = bearing, timestampMs = baseMs, isMock = true), baseMs)
        tracker.onLocationFix(LocationFix(49.436, 8.510, 10.0, speedMps = 40.0, bearingDeg = bearing, timestampMs = baseMs + 10_000L, isMock = true), baseMs + 10_000L)

        // Enter GPS_LOST_DEGRADED
        val lost = tracker.tick(baseMs + 70_000L)
        assertEquals(TrackingState.GPS_LOST_DEGRADED, lost.state)

        // Valid high-accuracy GPS_LIVE fix arrives, ~2.1 km cross-track from straight-line chord (curved track, < 3.5km off-route threshold)
        val recovered = tracker.onLocationFix(
            LocationFix(49.250, 8.710, 10.0, speedMps = 40.0, bearingDeg = bearing, timestampMs = baseMs + 80_000L, isMock = true),
            baseMs + 80_000L,
        )
        assertEquals(GpsSourceBadge.GPS_LIVE, recovered.sourceBadge)
        assertNotEquals(
            TrackingState.GPS_LOST_DEGRADED,
            recovered.state,
            "Tracker received a valid GPS_LIVE fix but remained in ${recovered.state}",
        )
    }
}
