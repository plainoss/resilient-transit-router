package de.rtr.mobile.domain

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class OriginMainParityTest {
    private fun makeLeg(
        tripId: String = "t1",
        routeShort: String = "ICE 47",
        trainCat: String = "ICE",
        depMin: Int = 600,
        arrMin: Int = 640,
        liveDelayMin: Double? = null,
        liveDepDelayMin: Double? = null,
        expectedDepDelayMin: Double? = null,
        expectedArrDelayMin: Double? = 0.0,
        liveCanceled: Boolean = false,
        isTelemetryMissing: Boolean? = null,
    ) = LegInfo(
        tripId = tripId,
        rawTripId = tripId,
        routeShort = routeShort,
        trainCat = trainCat,
        isLongDistance = true,
        fromId = "s1",
        fromName = "Mannheim Hbf",
        toId = "s2",
        toName = "Stuttgart Hbf",
        depMin = depMin,
        arrMin = arrMin,
        liveDelayMin = liveDelayMin,
        liveDepDelayMin = liveDepDelayMin,
        expectedDepDelayMin = expectedDepDelayMin,
        expectedArrDelayMin = expectedArrDelayMin,
        liveCanceled = liveCanceled,
        isTelemetryMissing = isTelemetryMissing,
    )

    private fun makeMetrics(
        expectedArrMin: Double? = 740.0,
        expectedDurationMin: Double? = 140.0,
        cvar90DurationMin: Double? = 170.0,
        cvar90ArrMin: Double? = 770.0,
        deltaVsFastestMin: Double? = 0.0,
        probNoMissedTransfer: Double? = 0.82,
        isParetoOptimal: Boolean = true,
        isFsdDominated: Boolean = false,
    ) = McMetrics(
        hasForecast = true,
        expectedArrMin = expectedArrMin,
        expectedDurationMin = expectedDurationMin,
        cvar90DurationMin = cvar90DurationMin,
        cvar90ArrMin = cvar90ArrMin,
        deltaVsFastestMin = deltaVsFastestMin,
        probNoMissedTransfer = probNoMissedTransfer,
        isParetoOptimal = isParetoOptimal,
        isFsdDominated = isFsdDominated,
    )

    private fun makeItinerary(
        id: String,
        depMin: Int = 600,
        scheduledArrMin: Int = 730,
        scheduledDurationMin: Double = 130.0,
        effectiveDepMin: Double? = null,
        effectiveArrMin: Double? = null,
        effectiveDurationMin: Double? = null,
        transfers: Int = 0,
        legs: List<LegInfo> = listOf(makeLeg()),
        metrics: McMetrics = makeMetrics(),
        forecastStatus: ForecastStatus? = null,
    ) = ResilientItinerary(
        id = id,
        depMin = depMin,
        scheduledArrMin = scheduledArrMin,
        scheduledDurationMin = scheduledDurationMin,
        effectiveDepMin = effectiveDepMin,
        effectiveArrMin = effectiveArrMin,
        effectiveDurationMin = effectiveDurationMin,
        transfers = transfers,
        legs = legs,
        metrics = metrics,
        forecastStatus = forecastStatus,
    )

    @Test
    fun inProgressDetectionAndWindowRankingParity() {
        val today = "2026-04-19"
        val nowMin = 630 // 10:30
        val pastIt = makeItinerary(
            id = "past",
            depMin = 540,
            scheduledArrMin = 620,
            effectiveDepMin = 540.0,
            effectiveArrMin = 620.0,
        )
        val runningIt = makeItinerary(
            id = "running",
            depMin = 620,
            scheduledArrMin = 690,
            effectiveDepMin = 620.0,
            effectiveArrMin = 690.0,
            metrics = makeMetrics(
                expectedArrMin = 690.0,
                expectedDurationMin = 70.0,
                cvar90ArrMin = 695.0,
                cvar90DurationMin = 75.0,
            ),
        )
        val justLeavingIt = makeItinerary(
            id = "just_leaving",
            depMin = 630,
            scheduledArrMin = 700,
            effectiveDepMin = 630.0,
            effectiveArrMin = 700.0,
        )
        val upcomingIt = makeItinerary(
            id = "upcoming",
            depMin = 645,
            scheduledArrMin = 715,
            effectiveDepMin = 645.0,
            effectiveArrMin = 715.0,
            metrics = makeMetrics(
                expectedArrMin = 715.0,
                expectedDurationMin = 70.0,
                cvar90ArrMin = 720.0,
                cvar90DurationMin = 75.0,
            ),
        )

        assertFalse(PlannerDomain.isItineraryInProgress(pastIt, today, today, nowMin))
        assertTrue(PlannerDomain.isItineraryInProgress(runningIt, today, today, nowMin))
        assertFalse(PlannerDomain.isItineraryInProgress(justLeavingIt, today, today, nowMin))
        assertFalse(PlannerDomain.isItineraryInProgress(upcomingIt, today, today, nowMin))
        assertFalse(PlannerDomain.isItineraryInProgress(runningIt, "2026-04-20", today, nowMin))

        val isPastFn: (ResilientItinerary) -> Boolean = { it ->
            PlannerDomain.isItineraryPast(it, today, today, nowMin)
        }
        val isIpFn: (ResilientItinerary) -> Boolean = { it ->
            PlannerDomain.isItineraryInProgress(it, today, today, nowMin)
        }

        val rank = PlannerDomain.computeWindowRanking(
            shown = listOf(runningIt, upcomingIt),
            wActive = true,
            isPastFn = isPastFn,
            isInProgressFn = isIpFn,
        )
        // Running train must not take bestInWinId or dominate upcomingIt.
        assertEquals("upcoming", rank.bestInWinId)
        assertNull(rank.arrivalDominatedBy["upcoming"])

        // When sorting, upcomingIt sorts strictly ahead of runningIt.
        val sorted = listOf(runningIt, upcomingIt).sortedWith { a, b ->
            PlannerDomain.compareItinerariesByBest(
                a = a,
                b = b,
                isPast = isPastFn,
                arrivalDominatedBy = rank.arrivalDominatedBy.keys,
                winScore = rank.winScore,
                isInProgress = isIpFn,
            )
        }
        assertEquals(listOf("upcoming", "running"), sorted.map { it.id })
    }

    @Test
    fun detailVerdictSuppressesWinnerForPastOrInProgressUnlessDeadlineImpossible() {
        val it = makeItinerary(
            id = "best_1",
            metrics = makeMetrics(deltaVsFastestMin = 0.0, isParetoOptimal = true, isFsdDominated = false),
        )
        val other = makeItinerary(id = "other_2")
        val routeData = RouteApiResponse(
            originName = "Mannheim Hbf",
            destName = "Stuttgart Hbf",
            date = "2026-04-19",
            itineraries = listOf(it, other),
            bestTradeoffId = "best_1",
        )

        val upcomingVerdict = PlannerDomain.detailVerdict(it, routeData, dlImpossible = false, dlStr = "12:00")
        assertNotNull(upcomingVerdict)
        assertEquals(DetailVerdictKind.BEST, upcomingVerdict.kind)

        assertNull(
            PlannerDomain.detailVerdict(it, routeData, dlImpossible = false, dlStr = "12:00", isPast = true),
        )
        assertNull(
            PlannerDomain.detailVerdict(it, routeData, dlImpossible = false, dlStr = "12:00", isInProgress = true),
        )

        val dlWarn = PlannerDomain.detailVerdict(
            it,
            routeData,
            dlImpossible = true,
            dlStr = "12:00",
            isInProgress = true,
        )
        assertNotNull(dlWarn)
        assertEquals(DetailVerdictKind.WARN, dlWarn.kind)
        assertEquals("Cannot arrive by 12:00", dlWarn.text)
    }

    @Test
    fun signedEarlyRealtimeAndForecastOffsetsPreserved() {
        val earlyLeg = makeLeg(
            routeShort = "ICE 614",
            trainCat = "ICE",
            liveDelayMin = -7.2,
            liveDepDelayMin = -2.6,
            expectedDepDelayMin = -2.1,
            expectedArrDelayMin = -4.4,
        )
        assertEquals(-7, PlannerDomain.legDbArrDelay(earlyLeg))
        assertEquals(-3, PlannerDomain.legDbDepDelay(earlyLeg))
        assertEquals(-4, PlannerDomain.legEstArrDelay(earlyLeg))
        assertEquals(-2, PlannerDomain.legEstDepDelay(earlyLeg))
        assertTrue(PlannerDomain.legDbDiffers(earlyLeg))
        assertFalse(PlannerDomain.legDbAgrees(earlyLeg))

        val smallEarlyLeg = makeLeg(
            liveDelayMin = -0.3,
            liveDepDelayMin = -0.4,
            expectedDepDelayMin = -0.2,
            expectedArrDelayMin = 0.0,
        )
        assertEquals(0, PlannerDomain.legDbArrDelay(smallEarlyLeg))
        assertEquals(0, PlannerDomain.legDbDepDelay(smallEarlyLeg))
        assertEquals(0, PlannerDomain.legEstDepDelay(smallEarlyLeg))
        assertEquals("on time", PlannerDomain.fmtDbStatus(-0.3))
        assertEquals("on time", PlannerDomain.fmtDbStatus(0))
        assertEquals("-7m", PlannerDomain.fmtDbStatus(-7))
        assertEquals("-3m", PlannerDomain.fmtDbStatus(-2.6))
        assertEquals("+4m", PlannerDomain.fmtDbStatus(4))

        val divItin = makeItinerary(
            id = "early_div",
            legs = listOf(
                makeLeg(
                    routeShort = "ICE 614",
                    trainCat = "ICE",
                    liveDelayMin = -7.0,
                    expectedArrDelayMin = 0.0,
                ),
            ),
        )
        val topDiv = PlannerDomain.itinTopDbDivergence(divItin)
        assertNotNull(topDiv)
        assertNotEquals(0, topDiv.dbArrD)
        assertEquals(-7, topDiv.dbArrD)
        assertEquals(0, topDiv.estArrD)
    }
}
