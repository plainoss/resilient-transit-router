package de.rtr.mobile.domain

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class DomainParityTest {
    private fun makeLeg(
        tripId: String = "t1",
        routeShort: String = "ICE 47",
        trainCat: String = "ICE",
        depMin: Int = 600,
        arrMin: Int = 640,
        liveDelayMin: Double? = null,
        liveDepDelayMin: Double? = null,
        isMlForecast: Boolean? = true,
        liveCanceled: Boolean = false,
        expectedArrDelayMin: Double? = 0.0,
        pCancel: Double? = 0.0,
        isDelayedEarlierCatch: Boolean? = null,
        isTelemetryMissing: Boolean? = null,
        boardingSuggestion: BoardingPositionSuggestion? = null,
        portionWarning: String? = null,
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
        isMlForecast = isMlForecast,
        liveCanceled = liveCanceled,
        expectedArrDelayMin = expectedArrDelayMin,
        pDelayGt5 = 0.1,
        pDelayGt15 = 0.02,
        pCancel = pCancel,
        isDelayedEarlierCatch = isDelayedEarlierCatch,
        isTelemetryMissing = isTelemetryMissing,
        boardingSuggestion = boardingSuggestion,
        portionWarning = portionWarning,
    )

    private fun makeTransfer(
        stationId: String = "s2",
        stationName: String = "Stuttgart Hbf",
        overrideKey: String? = null,
        scheduledBufferMin: Int = 34,
        effectiveBufferMin: Int? = 21,
        minTransferMin: Int = 7,
        maxCatchDelayMin: Int? = 14,
        catchProb: Double? = 0.85,
        guidedCatchProb: Double? = null,
        isUserOverride: Boolean? = null,
        boardingSuggestion: BoardingPositionSuggestion? = null,
        fallbacks: List<FallbackOption> = emptyList(),
    ) = TransferNode(
        stationId = stationId,
        stationName = stationName,
        overrideKey = overrideKey,
        scheduledBufferMin = scheduledBufferMin,
        effectiveBufferMin = effectiveBufferMin,
        minTransferMin = minTransferMin,
        maxCatchDelayMin = maxCatchDelayMin,
        catchProb = catchProb,
        guidedCatchProb = guidedCatchProb,
        isUserOverride = isUserOverride,
        boardingSuggestion = boardingSuggestion,
        fallbacks = fallbacks,
    )

    private fun makeMetrics(
        hasForecast: Boolean? = true,
        expectedArrMin: Double? = 740.0,
        expectedDurationMin: Double? = 140.0,
        cvar90DurationMin: Double? = 170.0,
        cvar90ArrMin: Double? = 770.0,
        deltaVsFastestMin: Double? = 0.0,
        probArriveByDeadline: Double? = null,
        probNoMissedTransfer: Double? = 0.82,
        isParetoOptimal: Boolean = true,
        isFsdDominated: Boolean = false,
    ) = McMetrics(
        hasForecast = hasForecast,
        expectedArrMin = expectedArrMin,
        expectedDurationMin = expectedDurationMin,
        p10DurationMin = 130.0,
        p50DurationMin = 136.0,
        p80DurationMin = 145.0,
        p90DurationMin = 155.0,
        p95DurationMin = 165.0,
        p90ArrMin = 755.0,
        cvar90DurationMin = cvar90DurationMin,
        cvar90ArrMin = cvar90ArrMin,
        entropicScoreMin = 142.0,
        deltaVsFastestMin = deltaVsFastestMin,
        probWithinFastest20m = 0.85,
        probOnTime10m = 0.8,
        probOnTime15m = 0.84,
        probArriveByDeadline = probArriveByDeadline,
        probNoMissedTransfer = probNoMissedTransfer,
        probZugbindungLifted20m = 0.1,
        probFahrgastrechte60m = 0.01,
        isParetoOptimal = isParetoOptimal,
        isFsdDominated = isFsdDominated,
    )

    private fun makeItinerary(
        id: String = "it_test",
        depMin: Int = 600,
        scheduledDepMin: Int? = null,
        scheduledArrMin: Int = 730,
        scheduledDurationMin: Double = 130.0,
        effectiveDepMin: Double? = null,
        effectiveArrMin: Double? = null,
        effectiveDurationMin: Double? = null,
        hasDelayedEarlierCatch: Boolean? = null,
        transfers: Int = 1,
        legs: List<LegInfo> = listOf(
            makeLeg(),
            makeLeg(tripId = "t2", routeShort = "RE 1", trainCat = "RE", depMin = 674, arrMin = 730),
        ),
        transferNodes: List<TransferNode> = listOf(makeTransfer()),
        originCancelFallbacks: List<FallbackOption> = emptyList(),
        isCanceled: Boolean? = null,
        canceledReason: String? = null,
        metrics: McMetrics = makeMetrics(),
        score: Double? = 142.0,
        forecastStatus: ForecastStatus? = null,
    ) = ResilientItinerary(
        id = id,
        depMin = depMin,
        scheduledDepMin = scheduledDepMin,
        scheduledArrMin = scheduledArrMin,
        scheduledDurationMin = scheduledDurationMin,
        scheduledWaitMin = 34.0,
        hasDelayedEarlierCatch = hasDelayedEarlierCatch,
        effectiveDepMin = effectiveDepMin,
        effectiveArrMin = effectiveArrMin,
        effectiveDurationMin = effectiveDurationMin,
        transfers = transfers,
        legs = legs,
        transferNodes = transferNodes,
        originCancelFallbacks = originCancelFallbacks,
        isCanceled = isCanceled,
        canceledReason = canceledReason,
        metrics = metrics,
        score = score,
        forecastStatus = forecastStatus,
    )

    @Test
    fun legResidualOverrunDoesNotDoubleCountLiveDelay() {
        val lg = makeLeg(liveDelayMin = 13.0, expectedArrDelayMin = 19.0, isDelayedEarlierCatch = false)
        assertEquals(6, PlannerDomain.legResidualOverrun(lg))

        val delayedCatchLeg = makeLeg(
            liveDelayMin = null,
            liveDepDelayMin = 10.0,
            expectedArrDelayMin = 14.0,
            isDelayedEarlierCatch = true,
        )
        assertEquals(4, PlannerDomain.legResidualOverrun(delayedCatchLeg))
    }

    @Test
    fun m1Reproducer85PctCatchIsGood() {
        val leg0 = makeLeg(liveDelayMin = 13.0, expectedArrDelayMin = 19.0, isDelayedEarlierCatch = false)
        val tn0 = makeTransfer(scheduledBufferMin = 34, effectiveBufferMin = 21, minTransferMin = 7, catchProb = 0.85)
        val it = makeItinerary(
            legs = listOf(leg0, makeLeg(tripId = "t2", routeShort = "MEX 12", depMin = 674, arrMin = 730)),
            transferNodes = listOf(tn0),
        )
        val risk85 = PlannerDomain.transferRiskAssessment(it, tn0, 0)
        assertEquals(RiskLevel.GOOD, risk85.level)
        assertFalse(PlannerDomain.hasUnabsorbedChronicTrain(it))

        val tn849 = tn0.copy(catchProb = 0.849)
        val it849 = it.copy(transferNodes = listOf(tn849))
        assertEquals(RiskLevel.MID, PlannerDomain.transferRiskAssessment(it849, tn849, 0).level)
        assertEquals(SemanticTone.GOOD, PlannerDomain.connectionOkTone(it))
    }

    @Test
    fun healthyMcCatchOverridesPointEstimates() {
        val leg0 = makeLeg(liveDelayMin = 10.0, expectedArrDelayMin = 24.0)
        val tn0 = makeTransfer(scheduledBufferMin = 14, effectiveBufferMin = 4, minTransferMin = 6, catchProb = 0.82)
        val it = makeItinerary(
            legs = listOf(leg0, makeLeg(tripId = "t2", depMin = 654, arrMin = 730)),
            transferNodes = listOf(tn0),
        )
        val risk = PlannerDomain.transferRiskAssessment(it, tn0, 0)
        assertNotEquals(RiskLevel.BAD, risk.level)
        assertEquals(RiskLevel.MID, risk.level)
        assertFalse(PlannerDomain.hasUnabsorbedChronicTrain(it))
        assertEquals(SemanticTone.GOOD, PlannerDomain.connectionOkTone(it))
    }

    @Test
    fun transferRiskUsesFbLaterMinAndSimTag() {
        val fb = FallbackOption(
            triggerLabel = "miss",
            nextTripId = "fb1",
            nextRouteShort = "ICE 49",
            nextDepMin = 720,
            waitAddedMin = 10.0,
            scheduledFinalArrMin = 790,
            expectedFinalArrMin = 795.0,
            laterThanPlanMin = 60,
            triggerProb = 0.35,
            jointProb = 0.35,
            minTriggerDelayMin = 15,
            maxTriggerDelayMin = 120,
            missedRouteShort = "RE 1",
            missedDepMin = 674,
        )
        val tn = makeTransfer(catchProb = 0.65, fallbacks = listOf(fb))
        val it = makeItinerary(scheduledArrMin = 730, transferNodes = listOf(tn))
        val risk = PlannerDomain.transferRiskAssessment(it, tn, 0)
        assertEquals(RiskLevel.BAD, risk.level)
        assertEquals("tight · fallback +60m later", risk.reason)

        val legSim = makeLeg(tripId = "fdss", routeShort = "RE2", trainCat = "RE", liveDelayMin = 15.0, expectedArrDelayMin = 15.0)
        val tnSim = makeTransfer(scheduledBufferMin = 17, effectiveBufferMin = 2, minTransferMin = 5, catchProb = 0.0)
        val itSim = makeItinerary(legs = listOf(legSim, makeLeg(tripId = "t2", routeShort = "RB77")), transferNodes = listOf(tnSim))
        assertTrue(PlannerDomain.transferRiskAssessment(itSim, tnSim, 0, listOf("fdss")).reason.contains("RE2 sim +15m breaks 17m gap"))
        assertTrue(PlannerDomain.transferRiskAssessment(itSim, tnSim, 0, emptyList()).reason.contains("RE2 live +15m breaks 17m gap"))
    }

    @Test
    fun classifyTransitProductAndFormatTrainLabel() {
        assertEquals(TransitProduct.ICE, TransitProductHelper.classifyTransitProduct("THA 9400", "THA"))
        assertEquals(TransitProduct.ICE, TransitProductHelper.classifyTransitProduct("EST 9000", "EST"))
        assertEquals(TransitProduct.ICE, TransitProductHelper.classifyTransitProduct("WB 900", "WB"))
        assertEquals(TransitProduct.IC, TransitProductHelper.classifyTransitProduct("ECM 1", "ECM"))
        assertEquals(TransitProduct.IC, TransitProductHelper.classifyTransitProduct("FV 82", "FV"))
        assertEquals(TransitProduct.IC, TransitProductHelper.classifyTransitProduct("82", "FV"))
        assertEquals(TransitProduct.IC, TransitProductHelper.classifyTransitProduct("IRX 100", "IRX"))
        assertEquals(TransitProduct.RE, TransitProductHelper.classifyTransitProduct("IRE 1", "IRE"))

        assertEquals("IC", TransitProductHelper.formatTrainLabel("IC IC", "IC"))
        assertEquals("ECM", TransitProductHelper.formatTrainLabel("EC ECM", "EC"))
        assertEquals("ICE 11", TransitProductHelper.formatTrainLabel("11", "ICE"))
        assertEquals("ICE 11", TransitProductHelper.formatTrainLabel("ICE ICE 11", "ICE"))
        assertEquals("EC8", TransitProductHelper.formatTrainLabel("EC EC8", "EC"))
        assertEquals("TGV 9552", TransitProductHelper.formatTrainLabel("TGV 9552", "FV"))
        assertEquals("RS4", TransitProductHelper.formatTrainLabel("RS4", "REG"))
    }

    @Test
    fun berlinClockAndTimeFormatting() {
        assertEquals("23:12", BerlinClock.fmtTime(1392))
        assertEquals("+1d 00:00", BerlinClock.fmtTime(1440))
        assertEquals("+1d 07:20", BerlinClock.fmtTime(1880))
        assertEquals("+2d 00:00", BerlinClock.fmtTime(2880))
        assertEquals("+3d 00:05", BerlinClock.fmtTime(4325))
        assertEquals("25:30", BerlinClock.fmtApiClock(25 * 60 + 30))
        assertEquals("29:59", BerlinClock.fmtApiClock(31 * 60))

        // 2026-12-24T23:30:00Z is 2026-12-25 00:30 CET
        val winterInstant = kotlin.time.Instant.parse("2026-12-24T23:30:00Z").toEpochMilliseconds()
        assertEquals("2026-12-25", BerlinClock.berlinTodayISO(winterInstant))
        assertEquals(30, BerlinClock.berlinCurrentMin(winterInstant))

        val summerInstant = kotlin.time.Instant.parse("2026-07-10T22:15:00Z").toEpochMilliseconds()
        assertEquals("2026-07-11", BerlinClock.berlinTodayISO(summerInstant))
        assertEquals(15, BerlinClock.berlinCurrentMin(summerInstant))
        assertEquals("Thu 24 Dec", BerlinClock.fmtDayLabel("2026-12-24"))
        assertEquals("2026-12-26", BerlinClock.addDaysISO("2026-12-24", 2))
    }

    @Test
    fun stationFoldingAndApiErrorExtraction() {
        assertTrue(StationUtils.matchesStationFilter("Würzburg Hbf", "wurzburg"))
        assertTrue(StationUtils.matchesStationFilter("Würzburg Hbf", "wuerzburg"))
        assertTrue(StationUtils.matchesStationFilter("Köln Hbf", "koln"))
        assertTrue(StationUtils.matchesStationFilter("Köln Hbf", "koeln"))
        assertTrue(StationUtils.matchesStationFilter("München Hbf", "munchen"))
        assertTrue(StationUtils.matchesStationFilter("Düsseldorf Hbf", "dusseldorf"))
        assertTrue(StationUtils.matchesStationFilter("Gießen Bahnhof", "giessen"))
        assertFalse(StationUtils.matchesStationFilter("Hamburg Hbf", "munich"))

        assertEquals(
            "Origin and destination must be different stations.",
            StationUtils.extractApiErrorMessage(400, """{"error":"invalid_query","message":"invalid query request: origin and destination clusters must differ"}"""),
        )
        assertEquals(
            "We couldn't find the origin station “zzzznotastation”. Try choosing a station from the suggestions.",
            StationUtils.extractApiErrorMessage(404, """{"error":"not_found","message":"unknown `from` station \"zzzznotastation\""}"""),
        )
        assertEquals(
            "Couldn't load connections. Try again in a moment.",
            StationUtils.extractApiErrorMessage(500, """{"error":"internal"}"""),
        )
        assertEquals("Berlin Hbf", StationUtils.displayEndpointName("e1:4030", "  Berlin Hbf  "))
        assertEquals("Bondorf", StationUtils.shortHubName("Bondorf (b Herrenberg)"))
        assertEquals("Frankfurt", StationUtils.shortHubName("Frankfurt(Main)Hbf"))
    }

    @Test
    fun windowRankingAndPruneSlowerConnections() {
        val doomed = makeItinerary(
            id = "it_hro_0pct",
            depMin = 544,
            scheduledArrMin = 743,
            transfers = 1,
            metrics = makeMetrics(
                expectedDurationMin = 228.0,
                cvar90DurationMin = 245.0,
                expectedArrMin = 772.0,
                cvar90ArrMin = 789.0,
                probNoMissedTransfer = 0.0,
            ),
        )
        val viable = makeItinerary(
            id = "it_hro_88pct",
            depMin = 544,
            scheduledArrMin = 758,
            transfers = 1,
            metrics = makeMetrics(
                expectedDurationMin = 229.0,
                cvar90DurationMin = 246.0,
                expectedArrMin = 773.0,
                cvar90ArrMin = 790.0,
                probNoMissedTransfer = 0.88,
            ),
        )
        assertEquals("it_hro_88pct", PlannerDomain.computeWindowRanking(listOf(doomed, viable), true).bestInWinId)

        val rank = PlannerDomain.computeWindowRanking(listOf(doomed, viable), true)
        val sorted = listOf(doomed, viable).sortedWith { a, b ->
            PlannerDomain.compareItinerariesByBest(
                a = a,
                b = b,
                isPast = { false },
                arrivalDominatedBy = rank.arrivalDominatedBy.keys,
                winScore = rank.winScore,
            )
        }
        assertEquals(listOf("it_hro_88pct", "it_hro_0pct"), sorted.map { it.id })

        val normal = makeItinerary(
            id = "it_normal",
            depMin = 500,
            scheduledArrMin = 580,
            scheduledDurationMin = 80.0,
            effectiveArrMin = 580.0,
            effectiveDurationMin = 80.0,
            hasDelayedEarlierCatch = false,
            metrics = makeMetrics(expectedArrMin = 580.0, expectedDurationMin = 80.0, cvar90ArrMin = 590.0, cvar90DurationMin = 90.0, probNoMissedTransfer = 0.9),
        )
        val lateCatch = normal.copy(
            id = "it_late_catch",
            hasDelayedEarlierCatch = true,
            metrics = normal.metrics.copy(probNoMissedTransfer = 0.85),
        )
        val prunedRes = PlannerDomain.pruneSlowerConnections(listOf(normal, lateCatch))
        assertEquals(listOf("it_late_catch", "it_normal"), prunedRes.kept.map { it.id }.sorted())
    }

    @Test
    fun cascadeForecastAndLiveBadge() {
        val tn = makeTransfer(
            catchProb = null,
            fallbacks = listOf(
                FallbackOption(
                    triggerLabel = "miss",
                    nextTripId = "fb1",
                    nextRouteShort = "IC 55",
                    nextDepMin = 658,
                    scheduledFinalArrMin = 1096,
                    expectedFinalArrMin = 1096.0,
                    laterThanPlanMin = 61,
                    triggerProb = 0.0,
                    jointProb = 0.0,
                    minTriggerDelayMin = 10,
                    maxTriggerDelayMin = 120,
                    missedRouteShort = "ICE 10",
                    missedDepMin = 674,
                    fallbackLegs = listOf(FallbackLeg("fb1", "s2", "s3", "IC 55", "Stuttgart Hbf", "Ulm Hbf", 658, 1096)),
                )
            ),
        )
        val it = makeItinerary(
            forecastStatus = ForecastStatus.BEYOND_HORIZON,
            transferNodes = listOf(tn),
            metrics = makeMetrics(hasForecast = false, probNoMissedTransfer = null),
        )
        val scens = PlannerDomain.buildCascadeScenarios(it)
        assertEquals("Holds if you catch Stuttgart", scens[0].impact)
        assertEquals("—", scens[0].prob)
        assertEquals("—", scens[1].prob)

        val beyond = ForecastDomain.forecastLabel(ForecastStatus.BEYOND_HORIZON, 892.0)
        assertEquals("Forecast in 14h 52m", beyond.short)
        assertFalse(beyond.hasMetrics)

        val liveFuture = LiveOverlay(dateStr = "2026-12-24", lastRefreshSource = "none")
        val badge = PlannerDomain.liveBadgeState(
            live = liveFuture,
            routeDate = "2026-12-24",
            hasForecast = false,
            sims = 0,
            nowMs = kotlin.time.Instant.parse("2026-12-23T21:00:00Z").toEpochMilliseconds(),
            todayISO = "2026-12-23",
        )
        assertEquals(LiveBadgeKind.SCHEDULED, badge.kind)
        assertEquals("Scheduled", badge.fullLabel)
    }

    @Test
    fun tripStopsAndCurves() {
        fun mkStop(seq: Int, id: String, name: String) = TripStopInfo(
            seq = seq,
            stationId = id,
            stationName = name,
            arrMin = 600 + seq * 10,
            depMin = 602 + seq * 10,
        )
        val stops = listOf(
            mkStop(1, "de:08111:100", "Basel SBB"),
            mkStop(2, "de:08111:200", "Freiburg"),
            mkStop(3, "de:08111:300", "Karlsruhe"),
            mkStop(4, "de:08111:400", "Mannheim"),
            mkStop(5, "de:08111:500", "Frankfurt"),
        )
        val seg = TripStops.sliceTripStopsBySegment(stops, "de:08111:200", "de:08111:400")
        assertEquals(listOf("Basel SBB"), seg.upstream.map { it.stationName })
        assertEquals(listOf("Freiburg", "Karlsruhe", "Mannheim"), seg.ridden.map { it.stationName })
        assertEquals(listOf("Karlsruhe"), seg.mid.map { it.stationName })
        assertEquals(listOf("Frankfurt"), seg.onward.map { it.stationName })

        val density = ArrivalDensity(
            startMin = 730.0,
            stepMin = 2.0,
            bins = listOf(5.0, 20.0, 40.0, 20.0, 5.0, 0.0, 2.0, 8.0, 10.0, 5.0),
            tailProb = 0.02,
        )
        val peaks = listOf(
            ArrivalPeak(arrMin = 735.0, minArrMin = 730.0, maxArrMin = 740.0, durMin = 135.0, prob = 0.75, isPlanA = true),
            ArrivalPeak(arrMin = 747.0, minArrMin = 742.0, maxArrMin = 754.0, durMin = 147.0, prob = 0.23, isPlanA = false),
        )
        val kde = Curves.buildArrivalDensityCurve(density, peaks, 730, 755.0, 760)
        assertNotNull(kde)
        assertEquals(97, kde.points.size)
        assertEquals(2, kde.lobes.size)
        assertTrue(kde.points.all { it.y in 0.0..1.0 })

        val pmf15 = listOf(0.55, 0.15, 0.10, 0.08, 0.04, 0.03, 0.02, 0.01, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0)
        val pdf = Curves.buildDelayPdfCurve(pmf15, null, 10)
        assertNotNull(pdf)
        assertEquals(97, pdf.points.size)
        assertTrue(pdf.points.all { it.y >= 0.0 && it.y <= 1.0 + 1e-9 })
        assertTrue(abs(Curves.collapsePmf10(pmf15)!!.sum() - 1.0) < 1e-6)
    }

    @Test
    fun codecsAndRouteQueryAlwaysSendBalancedRisk() {
        val sims = mapOf(
            "t2" to SimOverride(delayMin = 15, canceled = false),
            "t1" to SimOverride(delayMin = 0, canceled = true),
        )
        val simStr = PlannerDomain.serializeSimParam(sims)
        assertEquals("t1:cancel,t2:15", simStr)
        assertEquals(sims, PlannerDomain.parseSimParam(simStr))

        val walks = mapOf("hh" to HubWalkOverride(12, "Hamburg"), "ma" to HubWalkOverride(9, "Mannheim"))
        val query = PlannerDomain.buildRouteQueryParams(
            search = PlannerSearch(
                from = "Schifferstadt",
                to = "Bondorf (b Herrenberg)",
                style = StylePreset.SAFE,
                timeMode = TimeMode.ARR,
                time = "18:30",
            ),
            date = "2026-12-25",
            minDepMin = 300,
            maxDepMin = 1410,
            walks = walks,
            sims = sims,
        )
        // CRITICAL: risk is ALWAYS balanced on wire, never fast or safe!
        assertEquals("balanced", query.risk)
        assertEquals(0.06, query.theta)
        assertEquals(25, query.missPenalty)
        assertEquals("18:30", query.deadline)
        assertEquals("hh=12,ma=9", query.hubWalks)
        assertEquals("t1:cancel,t2:15", query.sim)
        assertNull(PlannerDomain.resetSearchToNow(PlannerSearch(from = "A", to = "B", date = "2026-12-26", winStart = 300)).date)
    }
}
