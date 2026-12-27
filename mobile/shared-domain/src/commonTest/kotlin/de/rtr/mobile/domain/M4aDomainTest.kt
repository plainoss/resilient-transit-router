package de.rtr.mobile.domain

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class M4aDomainTest {
    private fun mkLeg(
        tripId: String = "t1",
        routeShort: String = "ICE 47",
        fromName: String = "Mannheim Hbf",
        toName: String = "Stuttgart Hbf",
        depMin: Int = 600,
        arrMin: Int = 640,
        liveDelayMin: Double? = null,
        liveCanceled: Boolean = false,
        depTrack: String? = "3",
        arrTrack: String? = "7",
    ) = LegInfo(
        tripId = tripId,
        rawTripId = tripId,
        routeShort = routeShort,
        trainCat = "ICE",
        fromName = fromName,
        toName = toName,
        depMin = depMin,
        arrMin = arrMin,
        liveDelayMin = liveDelayMin,
        liveCanceled = liveCanceled,
        depTrack = depTrack,
        arrTrack = arrTrack,
    )

    @Test
    fun transferRecoveryMergeDeduplicatesEnrichesAndSortsNonCanceledFirst() {
        // 2026-12-25 11:20 CET (Berlin = UTC+1) -> 10:20 UTC
        val dep1120Epoch = kotlin.time.Instant.parse("2026-12-25T10:20:00Z").toEpochMilliseconds() / 1000L
        // 11:05 CET (canceled)
        val dep1105Epoch = kotlin.time.Instant.parse("2026-12-25T10:05:00Z").toEpochMilliseconds() / 1000L
        // 11:12 CET (live-only extra departure)
        val dep1112Epoch = kotlin.time.Instant.parse("2026-12-25T10:12:00Z").toEpochMilliseconds() / 1000L

        val fbMatched = FallbackOption(
            triggerLabel = "miss",
            nextTripId = "fb_1120",
            nextRouteShort = "ICE 593",
            nextDepMin = 680,
            nextEffDepMin = 680.0,
            scheduledFinalArrMin = 790,
            expectedFinalArrMin = 795.0,
            laterThanPlanMin = 60,
            triggerProb = 0.4,
            jointProb = 0.28,
            isRecoveryFallback = true,
            isCrowdedFallback = true,
            fallbackLegs = listOf(
                FallbackLeg(
                    tripId = "fb_1120",
                    fromId = "s2",
                    toId = "s3",
                    routeShort = "ICE 593",
                    fromName = "Stuttgart Hbf",
                    toName = "München Hbf",
                    depMin = 680,
                    arrMin = 790,
                )
            ),
        )
        val fbServerOnly = FallbackOption(
            triggerLabel = "miss",
            nextTripId = "fb_1140",
            nextRouteShort = "RE 1",
            nextDepMin = 700,
            nextEffDepMin = 705.0,
            scheduledFinalArrMin = 830,
            expectedFinalArrMin = 830.0,
            laterThanPlanMin = 100,
            jointProb = 0.12,
        )

        val tn = TransferNode(
            stationId = "s2",
            stationName = "Stuttgart Hbf",
            fallbacks = listOf(fbMatched, fbServerOnly),
        )

        val departures = listOf(
            // Earlier departure that is canceled -> must sort AFTER viable options
            DepartureItem(
                tripId = "canc_1105",
                routeShort = "IC 2013",
                trainCat = "IC",
                terminusName = "Oberstdorf",
                stopId = "s2a",
                stopName = "Stuttgart Hbf",
                stopSeq = 4,
                depSched = dep1105Epoch,
                track = "11",
                liveCanceled = true,
            ),
            // Matches fb_1120 with +4m live delay and track change
            DepartureItem(
                tripId = "fb_1120",
                routeShort = "ICE 593",
                trainCat = "ICE",
                terminusName = "München Hbf",
                stopId = "s2b",
                stopName = "Stuttgart Hbf",
                stopSeq = 3,
                depSched = dep1120Epoch,
                depRt = dep1120Epoch + 240L,
                depDelayMin = 4.0,
                track = "9",
                trackChanged = true,
                liveCanceled = false,
            ),
            // Live-only departure at 11:12
            DepartureItem(
                tripId = "live_1112",
                routeShort = "MEX 16",
                trainCat = "MEX",
                terminusName = "Ulm Hbf",
                stopId = "s2c",
                stopName = "Stuttgart Hbf",
                stopSeq = 1,
                depSched = dep1112Epoch,
                track = "5",
                liveCanceled = false,
            ),
        )

        val merged = TransferRecoveryMerge.mergeRecoveryCandidates(
            transferNode = tn,
            departures = departures,
            scheduledTransferDepMin = 660,
            planScheduledArrMin = 730,
            includeUnmatchedDepartures = true,
        )

        assertEquals(4, merged.size)
        // Non-canceled viable candidates sorted by effectiveDepMin ascending, canceled last
        assertEquals(listOf("live_1112", "fb_1120", "fb_1140", "canc_1105"), merged.map { it.tripId })

        val matched = merged[1]
        assertEquals(RecoverySource.MATCHED_BOTH, matched.source)
        assertEquals(0.28, matched.jointProb)
        assertTrue(matched.isRecoveryFallback)
        assertTrue(matched.isCrowdedFallback)
        assertEquals("9", matched.track)
        assertTrue(matched.trackChanged)
        assertEquals(4.0, matched.depDelayMin)
        assertEquals(684, matched.effectiveDepMin)
        assertEquals(60, matched.laterThanPlanMin)
        assertEquals("München Hbf", matched.terminusName)
        assertEquals(1, matched.fallbackLegs.size)

        val serverOnly = merged[2]
        assertEquals(RecoverySource.SERVER_FALLBACK, serverOnly.source)
        assertNull(serverOnly.track)

        // Empty inputs return empty cleanly
        assertTrue(TransferRecoveryMerge.mergeRecoveryCandidates().isEmpty())
    }

    @Test
    fun multiLegFallbackUsesFirstLegStopNotFinalDestinationWhenUnmatched() {
        val multiLegFb = FallbackOption(
            nextTripId = "s6_1644",
            nextRouteShort = "S6",
            nextDepMin = 1004,
            expectedFinalArrMin = 1024.0,
            scheduledFinalArrMin = 1024,
            jointProb = 0.21,
            fallbackLegs = listOf(
                FallbackLeg(
                    tripId = "s6_1644",
                    routeShort = "S6",
                    fromName = "Mannheim Hbf",
                    toName = "Ludwigshafen(Rh)Hbf",
                    depMin = 1004,
                    arrMin = 1010,
                ),
                FallbackLeg(
                    tripId = "re4_1655",
                    routeShort = "RE4",
                    fromName = "Ludwigshafen(Rh)Hbf",
                    toName = "Schifferstadt",
                    depMin = 1015,
                    arrMin = 1024,
                ),
            ),
        )
        val tn = TransferNode(
            stationId = "e1:ma",
            stationName = "Mannheim Hbf",
            scheduledBufferMin = 8,
            minTransferMin = 5,
            walkMinBound = 4,
            walkMaxBound = 10,
            fallbacks = listOf(multiLegFb),
        )

        val unmatched = TransferRecoveryMerge.mergeRecoveryCandidates(
            transferNode = tn,
            departures = emptyList(),
            scheduledTransferDepMin = 1000,
            serviceDate = "2026-12-26",
        ).single()
        assertEquals("Ludwigshafen(Rh)Hbf", unmatched.terminusName)
        assertEquals(false, unmatched.terminusIsLiveHeadsign)
        assertEquals(2, unmatched.fallbackLegs.size)

        val s6Epoch = TransferRecoveryMerge.serviceMinToEpochSec("2026-12-26", 1004)!!
        val matched = TransferRecoveryMerge.mergeRecoveryCandidates(
            transferNode = tn,
            departures = listOf(
                DepartureItem(
                    tripId = "s6_1644",
                    routeShort = "S6",
                    trainCat = "S",
                    terminusName = "Mainz Hbf",
                    stopId = "s_ma",
                    stopName = "Mannheim Hbf",
                    stopSeq = 1,
                    depSched = s6Epoch,
                )
            ),
            scheduledTransferDepMin = 1000,
            serviceDate = "2026-12-26",
        ).single()
        assertEquals("Mainz Hbf", matched.terminusName)
        assertEquals(true, matched.terminusIsLiveHeadsign)
        assertEquals(RecoverySource.MATCHED_BOTH, matched.source)
    }

    @Test
    fun hubWalkStepHelpersAndWindowRankingMatchOriginMain() {
        assertTrue(PlannerDomain.shouldResetHubWalkOnStep(7, 7))
        assertEquals(false, PlannerDomain.shouldResetHubWalkOnStep(8, 7))
        val defTn = TransferNode(
            stationId = "s",
            stationName = "Hub",
            scheduledBufferMin = 10,
            minTransferMin = 7,
            walkMinBound = 4,
            walkMaxBound = 15,
            isUserOverride = false,
        )
        val ovTn = defTn.copy(minTransferMin = 9, isUserOverride = true)
        assertTrue(PlannerDomain.isTransferWalkPending(defTn, 9, isLoading = false))
        assertEquals(false, PlannerDomain.isTransferWalkPending(ovTn, 9, isLoading = false))
        assertTrue(PlannerDomain.isTransferWalkPending(ovTn, null, isLoading = true))
        assertEquals(false, PlannerDomain.isTransferWalkPending(ovTn, null, isLoading = false))

        // Unforecasted faster row must NOT steal Window best from forecasted row (a255729)
        val unforecasted = ResilientItinerary(
            id = "u1",
            depMin = 600,
            scheduledArrMin = 650,
            scheduledDurationMin = 50.0,
            transfers = 0,
            legs = emptyList(),
            metrics = McMetrics(hasForecast = false),
        )
        val forecasted = ResilientItinerary(
            id = "f1",
            depMin = 605,
            scheduledArrMin = 665,
            scheduledDurationMin = 60.0,
            transfers = 1,
            legs = emptyList(),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 62.0,
                cvar90DurationMin = 70.0,
                expectedArrMin = 667.0,
                cvar90ArrMin = 675.0,
                probNoMissedTransfer = 0.9,
            ),
        )
        val ranking = PlannerDomain.computeWindowRanking(listOf(unforecasted, forecasted), wActive = true)
        assertEquals("f1", ranking.bestInWinId)
        assertEquals(false, "f1" in ranking.arrivalDominatedBy)

        // Direct (0 transfers) beats 1-transfer on equal winScore tie-break
        val direct = forecasted.copy(id = "d1", transfers = 0, depMin = 610)
        val tieRank = PlannerDomain.computeWindowRanking(listOf(forecasted, direct), wActive = false)
        assertEquals("d1", tieRank.bestInWinId)
    }

    @Test
    fun savedCorridorBuildsFoldedIdAndReversesCleanly() {
        val corr = SavedCorridor(
            id = SavedCorridor.buildId("München Hbf", "Würzburg Hbf"),
            label = "Work commute",
            fromName = "München Hbf",
            toName = "Würzburg Hbf",
            mode = TicketMode.SPARPREIS,
            walkPace = WalkPace.RELAXED3,
            preset = StylePreset.SAFE,
            maxTransfers = 1,
        )
        assertTrue(corr.id.contains("muenchen"))
        assertTrue(corr.id.contains("wuerzburg"))
        val rev = corr.reversed()
        assertEquals("Würzburg Hbf", rev.fromName)
        assertEquals("München Hbf", rev.toName)
        assertEquals(TicketMode.SPARPREIS, rev.mode)
    }
}
