package de.rtr.mobile.domain

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ChallengerDomainProbeTest {
    @Test
    fun probeTransferRecoveryMergeLateServiceDayPast0600AndDst() {
        // Service day 2026-12-25, transfer scheduled at +1d 05:30 (29:30 = 1770)
        // Live departure at +1d 05:45 (1785) and +1d 06:10 (1810)
        val dep0545Epoch = kotlin.time.Instant.parse("2026-12-26T04:45:00Z").toEpochMilliseconds() / 1000L
        val dep0610Epoch = kotlin.time.Instant.parse("2026-12-26T05:10:00Z").toEpochMilliseconds() / 1000L
        val merged = TransferRecoveryMerge.mergeRecoveryCandidates(
            departures = listOf(
                DepartureItem("t_0610", "ICE 2", "ICE", "München", "s", "Hbf", 1, depSched = dep0610Epoch),
                DepartureItem("t_0545", "ICE 1", "ICE", "München", "s", "Hbf", 1, depSched = dep0545Epoch),
            ),
            scheduledTransferDepMin = 29 * 60 + 30,
            includeUnmatchedDepartures = true,
        )
        assertEquals(
            listOf("t_0545", "t_0610"),
            merged.map { it.tripId },
            "Expected 05:45 before 06:10 on same extended service day, got ${merged.map { it.tripId to it.effectiveDepMin }}",
        )
    }
}
