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
        // Mirrors web utils.test.mjs: a higher-prob delayed earlier catch (0.92) must NOT prune
        // the normal same-minute sibling (0.90), while a lower-prob late catch (0.85) IS pruned behind normal.
        val lateCatch = normal.copy(
            id = "it_late_catch",
            hasDelayedEarlierCatch = true,
            metrics = normal.metrics.copy(probNoMissedTransfer = 0.92),
        )
        val prunedRes = PlannerDomain.pruneSlowerConnections(listOf(normal, lateCatch))
        assertEquals(listOf("it_late_catch", "it_normal"), prunedRes.kept.map { it.id }.sorted())
        val weakerLateCatch = lateCatch.copy(metrics = normal.metrics.copy(probNoMissedTransfer = 0.85))
        val weakerRes = PlannerDomain.pruneSlowerConnections(listOf(normal, weakerLateCatch))
        assertEquals(listOf("it_normal"), weakerRes.kept.map { it.id })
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

    @Test
    fun pruneSlowerConnectionsParityBackPruneAndResolvePruning() {
        // Bondorf -> Schifferstadt 13:47 reliability inversion + witness redirection
        val noisy = makeItinerary(
            id = "it_a2eecf978efe",
            depMin = 827,
            scheduledArrMin = 976,
            scheduledDurationMin = 149.0,
            effectiveArrMin = 976.0,
            effectiveDurationMin = 149.0,
            transfers = 2,
            metrics = makeMetrics(
                expectedArrMin = 982.4,
                cvar90ArrMin = 1009.7,
                expectedDurationMin = 155.4,
                probNoMissedTransfer = 0.112,
            ),
        )
        val slower = makeItinerary(
            id = "it_9e2104de73e2",
            depMin = 827,
            scheduledArrMin = 983,
            scheduledDurationMin = 156.0,
            effectiveArrMin = 983.0,
            effectiveDurationMin = 156.0,
            transfers = 2,
            metrics = makeMetrics(
                expectedArrMin = 983.2,
                cvar90ArrMin = 1010.8,
                expectedDurationMin = 156.2,
                probNoMissedTransfer = 0.128,
            ),
        )
        val reliable = makeItinerary(
            id = "it_c1ebb711f91c",
            depMin = 827,
            scheduledArrMin = 976,
            scheduledDurationMin = 149.0,
            effectiveArrMin = 976.0,
            effectiveDurationMin = 149.0,
            transfers = 2,
            metrics = makeMetrics(
                expectedArrMin = 983.3,
                cvar90ArrMin = 1008.4,
                expectedDurationMin = 156.3,
                probNoMissedTransfer = 0.865,
            ),
        )
        for (order in listOf(listOf(noisy, slower, reliable), listOf(reliable, slower, noisy))) {
            val res = PlannerDomain.pruneSlowerConnections(order)
            assertEquals(listOf("it_c1ebb711f91c"), res.kept.map { it.id })
            assertEquals("it_c1ebb711f91c", res.hiddenBy["it_a2eecf978efe"]?.witness?.id)
            assertEquals("it_c1ebb711f91c", res.hiddenBy["it_9e2104de73e2"]?.witness?.id)
        }

        // Symmetric late-catch guard: reliable normal back-prunes noisy late-catch,
        // while strong late-catch never back-prunes noisy normal.
        val noisyLate = noisy.copy(id = "it_late_noisy", hasDelayedEarlierCatch = true)
        val normOverLc = PlannerDomain.pruneSlowerConnections(listOf(noisyLate, reliable))
        assertEquals(listOf("it_c1ebb711f91c"), normOverLc.kept.map { it.id })
        assertEquals("it_c1ebb711f91c", normOverLc.hiddenBy["it_late_noisy"]?.witness?.id)

        val strongLate = reliable.copy(id = "it_late_strong", hasDelayedEarlierCatch = true)
        val lcOverNorm = PlannerDomain.pruneSlowerConnections(listOf(noisy, strongLate))
        assertEquals(2, lcOverNorm.kept.size)

        // Guard: higher-transfer sibling must NEVER back-prune a viable fewer-transfer sibling.
        val fast1tr = makeItinerary(
            id = "it_1tr_fast",
            depMin = 827,
            scheduledArrMin = 976,
            scheduledDurationMin = 149.0,
            effectiveArrMin = 976.0,
            effectiveDurationMin = 149.0,
            transfers = 1,
            metrics = makeMetrics(
                expectedArrMin = 980.0,
                cvar90ArrMin = 1005.0,
                expectedDurationMin = 153.0,
                probNoMissedTransfer = 0.80,
            ),
        )
        val slower3tr = makeItinerary(
            id = "it_3tr_slower",
            depMin = 827,
            scheduledArrMin = 978,
            scheduledDurationMin = 151.0,
            effectiveArrMin = 978.0,
            effectiveDurationMin = 151.0,
            transfers = 3,
            metrics = makeMetrics(
                expectedArrMin = 982.0,
                cvar90ArrMin = 1010.0,
                expectedDurationMin = 155.0,
                probNoMissedTransfer = 0.91,
            ),
        )
        for (pair in listOf(listOf(fast1tr, slower3tr), listOf(slower3tr, fast1tr))) {
            val res = PlannerDomain.pruneSlowerConnections(pair)
            assertTrue(res.hiddenBy.isEmpty())
            assertEquals(2, res.kept.size)
            val resBest = PlannerDomain.pruneSlowerConnections(pair, bestTradeoffId = "it_3tr_slower")
            assertTrue(resBest.hiddenBy.isEmpty())
        }

        // Unviable (<5%) fewer-transfer sibling IS still pruned by a viable higher-transfer sibling.
        val unviable1tr = fast1tr.copy(
            id = "it_1tr_unviable",
            metrics = fast1tr.metrics.copy(probNoMissedTransfer = 0.02),
        )
        val resUnviable = PlannerDomain.pruneSlowerConnections(listOf(unviable1tr, slower3tr))
        assertEquals(listOf("it_3tr_slower"), resUnviable.kept.map { it.id })
        assertEquals("it_3tr_slower", resUnviable.hiddenBy["it_1tr_unviable"]?.witness?.id)

        // sameMinStochDom parity (later scheduled safe 2-tx dominates earlier fragile 3-tx & 0% ghost)
        val s2Safe = makeItinerary(
            id = "it_s2_safe",
            depMin = 887,
            scheduledArrMin = 1035,
            effectiveArrMin = 1035.0,
            transfers = 2,
            metrics = makeMetrics(expectedArrMin = 1035.6, cvar90ArrMin = 1039.1, expectedDurationMin = 148.6, probNoMissedTransfer = 0.993),
        )
        val s6Tx3 = makeItinerary(
            id = "it_s6_re4_tx3",
            depMin = 887,
            scheduledArrMin = 1024,
            effectiveArrMin = 1024.0,
            transfers = 3,
            metrics = makeMetrics(expectedArrMin = 1037.0, cvar90ArrMin = 1055.9, expectedDurationMin = 150.0, probNoMissedTransfer = 0.421),
        )
        val stochRes = PlannerDomain.pruneSlowerConnections(listOf(s6Tx3, s2Safe), bestTradeoffId = "it_s2_safe")
        assertEquals(listOf("it_s2_safe"), stochRes.kept.map { it.id })
        assertEquals("it_s2_safe", stochRes.hiddenBy["it_s6_re4_tx3"]?.witness?.id)

        // resolvePruning falls back to local pruning when prunedBy is null (e.g. after pagination merge)
        val mergedRoute = RouteApiResponse(
            originName = "Bondorf (b Herrenberg)",
            destName = "Schifferstadt",
            date = "2026-12-27",
            itineraries = listOf(noisy, slower, reliable),
            prunedBy = null,
        )
        val resolved = PlannerDomain.resolvePruning(mergedRoute.itineraries, mergedRoute)
        assertEquals(listOf("it_c1ebb711f91c"), resolved.kept.map { it.id })
    }

    @Test
    fun condenseSameDepartureRowsAndSummary() {
        val fast1347 = makeItinerary(
            id = "it_fast",
            depMin = 827,
            scheduledArrMin = 976,
            transfers = 2,
            metrics = makeMetrics(probNoMissedTransfer = 0.865),
        )
        val safe1347 = makeItinerary(
            id = "it_safe",
            depMin = 827,
            scheduledArrMin = 1001,
            transfers = 2,
            metrics = makeMetrics(probNoMissedTransfer = 0.976),
        )
        val afterDl1347 = makeItinerary(
            id = "it_after_dl",
            depMin = 827,
            scheduledArrMin = 1020,
            transfers = 2,
            metrics = makeMetrics(probNoMissedTransfer = 0.99),
        )
        val canc1347 = makeItinerary(
            id = "it_canc",
            depMin = 827,
            scheduledArrMin = 970,
            transfers = 1,
            isCanceled = true,
        )
        val next1447 = makeItinerary(
            id = "it_next",
            depMin = 887,
            scheduledArrMin = 1036,
            transfers = 2,
            metrics = makeMetrics(probNoMissedTransfer = 0.92),
        )

        val ordered = listOf(fast1347, safe1347, canc1347, next1447, afterDl1347)
        val flat = PlannerDomain.condenseSameDepartureRows(
            ordered = ordered,
            enabled = false,
            isPast = { false },
            isAfterDeadline = { it.id == "it_after_dl" },
        )
        assertEquals(5, flat.size)
        assertTrue(flat.all { it.alternatives.isEmpty() })

        val grouped = PlannerDomain.condenseSameDepartureRows(
            ordered = ordered,
            enabled = true,
            isPast = { false },
            isAfterDeadline = { it.id == "it_after_dl" },
        )
        assertEquals(
            listOf(
                "it_fast" to listOf("it_safe"),
                "it_canc" to emptyList(),
                "it_next" to emptyList(),
                "it_after_dl" to emptyList(),
            ),
            grouped.map { it.primary.id to it.alternatives.map { a -> a.id } },
        )

        assertEquals(
            "1 slower alternative · 16:41 (98%)",
            PlannerDomain.formatCondensedAlternativesSummary(fast1347, listOf(safe1347)),
        )
        assertEquals(
            "1 slower alternative · 16:41 (98% · Best)",
            PlannerDomain.formatCondensedAlternativesSummary(fast1347, listOf(safe1347), bestTradeoffId = "it_safe"),
        )
        assertEquals(
            "1 faster alternative · 16:16 (87%)",
            PlannerDomain.formatCondensedAlternativesSummary(safe1347, listOf(fast1347)),
        )

        // Live arrival delay honesty: delayed primary (sched 16:16, eff 16:36) with on-time 16:25 alt
        val delayedPrimary = fast1347.copy(effectiveArrMin = 996.0)
        val onTime1625 = makeItinerary(
            id = "it_1625",
            depMin = 827,
            scheduledArrMin = 985,
            effectiveArrMin = 985.0,
            transfers = 1,
            metrics = makeMetrics(probNoMissedTransfer = 0.94),
        )
        assertEquals(
            "1 faster alternative · 16:25 (94%)",
            PlannerDomain.formatCondensedAlternativesSummary(delayedPrimary, listOf(onTime1625)),
        )
    }

    @Test
    fun boardingExitLabelAndFormatBoardingCloser() {
        assertEquals(
            "head concourse",
            PlannerDomain.boardingExitLabel("Stuttgart Hbf is a terminus station (head concourse at buffer stop)"),
        )
        assertEquals(
            "central underpass",
            PlannerDomain.boardingExitLabel("Mannheim Hbf transfer central underpass is centrally positioned along the platform"),
        )
        assertEquals(
            "underpass",
            PlannerDomain.boardingExitLabel("Front coaches exit directly to Vaihingen underpass."),
        )
        assertEquals(
            "overpass",
            PlannerDomain.boardingExitLabel("Shortest walk to station overpass"),
        )
        assertEquals(
            "escalator",
            PlannerDomain.boardingExitLabel("Close to escalator at Vaihingen"),
        )
        assertEquals(
            "elevator",
            PlannerDomain.boardingExitLabel("Near elevator"),
        )
        assertEquals(
            "stairs",
            PlannerDomain.boardingExitLabel("Closest to stairs"),
        )
        assertEquals(
            "ramp",
            PlannerDomain.boardingExitLabel("Direct access via ramp"),
        )
        assertEquals(
            "exit",
            PlannerDomain.boardingExitLabel("No portal keyword here"),
        )
        assertEquals(
            "exit",
            PlannerDomain.boardingExitLabel("Trampoline park complexity"),
        )

        fun sug(m: Int, sec: Int, rationale: String) = BoardingPositionSuggestion(
            bucket = BoardingBucket.FRONT,
            estimatedSavingsM = m,
            estimatedSavingsSec = sec,
            tier = BoardingTier.TIER_B,
            confidence = 0.85,
            rationale = rationale,
        )

        assertEquals(
            "76m closer to head concourse (~1 min)",
            PlannerDomain.formatBoardingCloser(sug(76, 65, "Stuttgart Hbf is a terminus station (head concourse at buffer stop)")),
        )
        assertEquals(
            "153m closer to central underpass (~2 min)",
            PlannerDomain.formatBoardingCloser(sug(153, 115, "Mannheim Hbf transfer central underpass is centrally positioned along the platform")),
        )
        assertEquals(
            "50m closer to exit (~45s)",
            PlannerDomain.formatBoardingCloser(sug(50, 45, "Shortest walk to exit")),
        )
        assertEquals(
            "0m closer to exit (~0s)",
            PlannerDomain.formatBoardingCloser(sug(-10, -5, "")),
        )
    }

    @Test
    fun shouldShowBoardingBadgeOnLegOnlyForTightTransfers() {
        val sug = BoardingPositionSuggestion(
            bucket = BoardingBucket.MIDDLE,
            estimatedSavingsM = 120,
            estimatedSavingsSec = 90,
            tier = BoardingTier.TIER_B,
            confidence = 0.85,
            rationale = "Mannheim Hbf transfer central underpass is centrally positioned along the platform",
        )
        val comfortable = makeItinerary(
            id = "it_comf",
            depMin = 600,
            scheduledArrMin = 700,
            transfers = 1,
            legs = listOf(
                makeLeg(tripId = "t1", depMin = 600, arrMin = 640, boardingSuggestion = sug),
                makeLeg(tripId = "t2", depMin = 650, arrMin = 700, boardingSuggestion = sug),
            ),
            transferNodes = listOf(
                makeTransfer(stationId = "s_hub", scheduledBufferMin = 10, effectiveBufferMin = 10, minTransferMin = 5, catchProb = 0.89),
            ),
        )
        // Comfortable transfer (0.89) -> badge hidden on collapsed leg row
        assertEquals(false, PlannerDomain.isTightTransfer(comfortable, comfortable.transferNodes[0], 0))
        assertEquals(false, PlannerDomain.shouldShowBoardingBadgeOnLeg(comfortable, 0, sug))
        // Final leg (no following transfer) -> badge hidden on collapsed leg row
        assertEquals(false, PlannerDomain.shouldShowBoardingBadgeOnLeg(comfortable, 1, sug))
        // Overriding walk time past buffer -> tight!
        assertEquals(true, PlannerDomain.shouldShowBoardingBadgeOnLeg(comfortable, 0, sug, activeWalkMin = 11))

        val tight = comfortable.copy(
            id = "it_tight",
            transferNodes = listOf(
                makeTransfer(stationId = "s_hub", scheduledBufferMin = 5, effectiveBufferMin = 5, minTransferMin = 3, catchProb = 0.43),
            ),
        )
        assertEquals(true, PlannerDomain.isTightTransfer(tight, tight.transferNodes[0], 0))
        assertEquals(true, PlannerDomain.shouldShowBoardingBadgeOnLeg(tight, 0, sug))
        assertEquals(false, PlannerDomain.shouldShowBoardingBadgeOnLeg(tight, 0, null))
        assertEquals(false, PlannerDomain.shouldShowBoardingBadgeOnLeg(tight, 1, sug))

        val moderate = comfortable.copy(
            id = "it_mod",
            transferNodes = listOf(
                makeTransfer(stationId = "s_hub", scheduledBufferMin = 10, effectiveBufferMin = 10, minTransferMin = 4, catchProb = 0.78),
            ),
        )
        // Moderate transfer (0.78 >= 0.72) stays calm when collapsed; expanded drawer still shows guidance.
        assertEquals(false, PlannerDomain.shouldShowBoardingBadgeOnLeg(moderate, 0, sug))

        val borderlineTight = comfortable.copy(
            id = "it_tight_71",
            transferNodes = listOf(
                makeTransfer(stationId = "s_hub", scheduledBufferMin = 6, effectiveBufferMin = 6, minTransferMin = 4, catchProb = 0.71),
            ),
        )
        assertEquals(true, PlannerDomain.shouldShowBoardingBadgeOnLeg(borderlineTight, 0, sug))

        val delayedEarlierCatchRisky = comfortable.copy(
            id = "it_dec_risky",
            transferNodes = listOf(
                makeTransfer(
                    stationId = "s_hub",
                    scheduledBufferMin = 10,
                    effectiveBufferMin = 10,
                    minTransferMin = 4,
                    catchProb = 0.80,
                ).copy(isDelayedEarlierCatch = true, recoveryMissProb = 0.20),
            ),
        )
        assertEquals(true, PlannerDomain.shouldShowBoardingBadgeOnLeg(delayedEarlierCatchRisky, 0, sug))

        val noForecastLiveBroken = comfortable.copy(
            id = "it_nf_live_broken",
            legs = listOf(
                makeLeg(tripId = "t1", depMin = 600, arrMin = 640, liveDelayMin = 8.0, boardingSuggestion = sug),
                makeLeg(tripId = "t2", depMin = 650, arrMin = 700, boardingSuggestion = sug),
            ),
            transferNodes = listOf(
                makeTransfer(stationId = "s_hub", scheduledBufferMin = 10, effectiveBufferMin = 10, minTransferMin = 5, catchProb = null),
            ),
        )
        assertEquals(true, PlannerDomain.shouldShowBoardingBadgeOnLeg(noForecastLiveBroken, 0, sug))

        val noForecastTight = comfortable.copy(
            id = "it_nf_tight",
            transferNodes = listOf(
                makeTransfer(stationId = "s_hub", scheduledBufferMin = 6, effectiveBufferMin = 6, minTransferMin = 4, catchProb = null),
            ),
        )
        assertEquals(true, PlannerDomain.shouldShowBoardingBadgeOnLeg(noForecastTight, 0, sug))

        val noForecastLoose = comfortable.copy(
            id = "it_nf_loose",
            transferNodes = listOf(
                makeTransfer(stationId = "s_hub", scheduledBufferMin = 20, effectiveBufferMin = 20, minTransferMin = 5, catchProb = null),
            ),
        )
        assertEquals(false, PlannerDomain.shouldShowBoardingBadgeOnLeg(noForecastLoose, 0, sug))
    }

    @Test
    fun fmtOpensInFormatsMinutesHoursDaysAndClampsNegatives() {
        assertEquals("0m", ForecastDomain.fmtOpensIn(0))
        assertEquals("35m", ForecastDomain.fmtOpensIn(35))
        assertEquals("1h", ForecastDomain.fmtOpensIn(60))
        assertEquals("14h 52m", ForecastDomain.fmtOpensIn(892))
        assertEquals("24h 25m", ForecastDomain.fmtOpensIn(1465))
        assertEquals("2d", ForecastDomain.fmtOpensIn(2880))
        assertEquals("2d 2h", ForecastDomain.fmtOpensIn(3000))
        assertEquals("5d 2h", ForecastDomain.fmtOpensIn(7320))
        assertEquals("0m", ForecastDomain.fmtOpensIn(-5))
    }

    @Test
    fun partitionAlternativesForFallbackAndMiniCascadeHelpers() {
        val leg0 = makeLeg(tripId = "t_mex14", routeShort = "MEX14", trainCat = "MEX", depMin = 827, arrMin = 852)
        val leg1 = makeLeg(tripId = "t_ice596", routeShort = "ICE 596", trainCat = "ICE", depMin = 873, arrMin = 928)
        val leg2 = makeLeg(tripId = "t_s3", routeShort = "S3", trainCat = "S", depMin = 933, arrMin = 946)
        val fbS2Leg = FallbackLeg(tripId = "t_s2", routeShort = "S2", depMin = 963, arrMin = 976)
        val fbS2 = FallbackOption(
            triggerLabel = "If +2..30m late",
            nextTripId = "t_s2",
            nextRouteShort = "S2",
            nextDepMin = 963,
            nextEffDepMin = 963.0,
            waitAddedMin = 30.0,
            scheduledFinalArrMin = 976,
            expectedFinalArrMin = 978.0,
            jointProb = 0.30,
            triggerProb = 0.30,
            catchProb = 0.92,
            fallbackLegs = listOf(fbS2Leg),
        )
        val primary = makeItinerary(
            id = "it_plan_a",
            depMin = 827,
            scheduledArrMin = 946,
            transfers = 2,
            legs = listOf(leg0, leg1, leg2),
            transferNodes = listOf(
                makeTransfer(stationId = "s_st", stationName = "Stuttgart Hbf", scheduledBufferMin = 21, effectiveBufferMin = 21, catchProb = 0.98),
                makeTransfer(stationId = "s_ma", stationName = "Mannheim Hbf", scheduledBufferMin = 5, effectiveBufferMin = 5, catchProb = 0.63, fallbacks = listOf(fbS2)),
            ),
            metrics = makeMetrics(probNoMissedTransfer = 0.61),
        )
        val topFb = PlannerDomain.topFallbackOf(primary)
        assertNotNull(topFb)
        assertEquals(1, topFb.transferIdx)
        assertEquals(1, PlannerDomain.resolveTopFallbackIndex(primary, topFb))

        // Exact matching Plan B alt (same prefix t_mex14 -> t_ice596, onward leg t_s2)
        val planBAlt = makeItinerary(
            id = "it_plan_b",
            depMin = 827,
            scheduledArrMin = 976,
            transfers = 2,
            legs = listOf(
                leg0,
                leg1,
                makeLeg(tripId = "t_s2", routeShort = "S2", trainCat = "S", depMin = 963, arrMin = 976),
            ),
            metrics = makeMetrics(probNoMissedTransfer = 0.91),
        )
        // Distinct extra slower alt (onward leg RE4)
        val extraAlt = makeItinerary(
            id = "it_extra_re4",
            depMin = 827,
            scheduledArrMin = 1005,
            transfers = 2,
            legs = listOf(
                leg0,
                leg1,
                makeLeg(tripId = "t_re4", routeShort = "RE4", trainCat = "RE", depMin = 975, arrMin = 1005),
            ),
            metrics = makeMetrics(probNoMissedTransfer = 0.95),
        )
        // Same onward leg t_s2 but DIFFERENT earlier train -> must NOT dedupe
        val diffPrefixAlt = makeItinerary(
            id = "it_diff_prefix",
            depMin = 827,
            scheduledArrMin = 976,
            transfers = 2,
            legs = listOf(
                leg0,
                makeLeg(tripId = "t_ice_other", routeShort = "ICE 1072", trainCat = "ICE", depMin = 875, arrMin = 930),
                makeLeg(tripId = "t_s2", routeShort = "S2", trainCat = "S", depMin = 963, arrMin = 976),
            ),
            metrics = makeMetrics(probNoMissedTransfer = 0.88),
        )
        // Duplicate of Plan B should also be deduplicated out of extraAlternatives
        val dupPlanBAlt = planBAlt.copy(id = "it_plan_b_dup")
        // Canceled alt matching tripIds should NOT be picked as matchedFallbackAlt
        val cancAlt = planBAlt.copy(id = "it_plan_b_canc", isCanceled = true)

        val partitioned = PlannerDomain.partitionAlternativesForFallback(
            primary = primary,
            alternatives = listOf(cancAlt, planBAlt, dupPlanBAlt, extraAlt, diffPrefixAlt),
            topFallback = topFb,
        )
        assertEquals("it_plan_b", partitioned.matchedFallbackAlt?.id)
        assertEquals(listOf("it_plan_b_canc", "it_extra_re4", "it_diff_prefix"), partitioned.extraAlternatives.map { it.id })

        // Empty fallbackLegs falls back to nextTripId + arrival tolerance, without dropping distinct multi-leg alts
        val fbNoLegs = fbS2.copy(fallbackLegs = emptyList())
        val primaryNoFbLegs = primary.copy(
            transferNodes = listOf(
                primary.transferNodes[0],
                primary.transferNodes[1].copy(fallbacks = listOf(fbNoLegs)),
            ),
        )
        val noLegsMultiA = planBAlt.copy(
            id = "it_no_legs_multi_a",
            scheduledArrMin = 976,
            legs = listOf(
                leg0,
                leg1,
                makeLeg(tripId = "t_s2", routeShort = "S2", depMin = 963, arrMin = 970),
                makeLeg(tripId = "t_bus_a", routeShort = "Bus 1", depMin = 971, arrMin = 976),
            ),
        )
        val noLegsMultiB = planBAlt.copy(
            id = "it_no_legs_multi_b",
            scheduledArrMin = 977,
            legs = listOf(
                leg0,
                leg1,
                makeLeg(tripId = "t_s2", routeShort = "S2", depMin = 963, arrMin = 970),
                makeLeg(tripId = "t_bus_b", routeShort = "Bus 2", depMin = 972, arrMin = 977),
            ),
        )
        val pNoLegs = PlannerDomain.partitionAlternativesForFallback(
            primary = primaryNoFbLegs,
            alternatives = listOf(noLegsMultiA, noLegsMultiB, extraAlt),
            topFallback = PlannerDomain.topFallbackOf(primaryNoFbLegs),
        )
        assertEquals("it_no_legs_multi_a", pNoLegs.matchedFallbackAlt?.id)
        assertEquals(listOf("it_no_legs_multi_b", "it_extra_re4"), pNoLegs.extraAlternatives.map { it.id })

        // Stale transferIdx mismatching incTripId must resolve to incTripId index
        val staleTopFb = topFb.copy(transferIdx = 0)
        assertEquals(1, PlannerDomain.resolveTopFallbackIndex(primary, staleTopFb))

        // Multi-leg fallback: partial onward match must NOT dedupe
        val twoLegFb = fbS2.copy(
            fallbackLegs = listOf(
                FallbackLeg(tripId = "t_re40", routeShort = "RE40", depMin = 960, arrMin = 990),
                FallbackLeg(tripId = "t_re14b", routeShort = "RE14b", depMin = 998, arrMin = 1020),
            ),
        )
        val primaryTwoLegFb = primary.copy(
            transferNodes = listOf(
                primary.transferNodes[0],
                primary.transferNodes[1].copy(fallbacks = listOf(twoLegFb)),
            ),
        )
        val partialTailAlt = planBAlt.copy(
            id = "it_partial_tail",
            legs = listOf(leg0, leg1, makeLeg(tripId = "t_re40", routeShort = "RE40", depMin = 960, arrMin = 1015)),
        )
        val fullTwoLegAlt = planBAlt.copy(
            id = "it_full_two_leg",
            scheduledArrMin = 1020,
            legs = listOf(
                leg0,
                leg1,
                makeLeg(tripId = "t_re40", routeShort = "RE40", depMin = 960, arrMin = 990),
                makeLeg(tripId = "t_re14b", routeShort = "RE14b", depMin = 998, arrMin = 1020),
            ),
        )
        val pTwoLeg = PlannerDomain.partitionAlternativesForFallback(
            primary = primaryTwoLegFb,
            alternatives = listOf(partialTailAlt, fullTwoLegAlt),
            topFallback = PlannerDomain.topFallbackOf(primaryTwoLegFb),
        )
        assertEquals("it_full_two_leg", pTwoLeg.matchedFallbackAlt?.id)
        assertEquals(listOf("it_partial_tail"), pTwoLeg.extraAlternatives.map { it.id })

        // Stay-on-board fallback matches prefix before splitIdx + incLeg onward
        val stayFb = FallbackOption(
            nextTripId = "t_ice596",
            nextRouteShort = "ICE 596",
            nextDepMin = 928,
            scheduledFinalArrMin = 980,
            expectedFinalArrMin = 980.0,
            jointProb = 0.25,
            fallbackLegs = listOf(
                FallbackLeg(tripId = "t_ice596", routeShort = "ICE 596", depMin = 873, arrMin = 980),
            ),
        )
        val primaryStay = primary.copy(
            transferNodes = listOf(
                primary.transferNodes[0],
                primary.transferNodes[1].copy(fallbacks = listOf(stayFb)),
            ),
        )
        val stayAlt = makeItinerary(
            id = "it_stay",
            depMin = 827,
            scheduledArrMin = 980,
            transfers = 1,
            legs = listOf(leg0, makeLeg(tripId = "t_ice596", routeShort = "ICE 596", depMin = 873, arrMin = 980)),
        )
        val pStay = PlannerDomain.partitionAlternativesForFallback(
            primary = primaryStay,
            alternatives = listOf(stayAlt, extraAlt),
            topFallback = PlannerDomain.topFallbackOf(primaryStay),
        )
        assertEquals("it_stay", pStay.matchedFallbackAlt?.id)
        assertEquals(listOf("it_extra_re4"), pStay.extraAlternatives.map { it.id })

        // Canceled primary and null topFallback never deduplicate
        val pNull = PlannerDomain.partitionAlternativesForFallback(primary, listOf(planBAlt), null)
        assertNull(pNull.matchedFallbackAlt)
        assertEquals(listOf("it_plan_b"), pNull.extraAlternatives.map { it.id })
        val pCanc = PlannerDomain.partitionAlternativesForFallback(primary.copy(isCanceled = true), listOf(planBAlt), topFb)
        assertNull(pCanc.matchedFallbackAlt)
        assertEquals(listOf("it_plan_b"), pCanc.extraAlternatives.map { it.id })

        // Wait formatting including >=120m
        assertEquals("", PlannerDomain.formatFallbackWaitDelta(0))
        assertEquals("", PlannerDomain.formatFallbackWaitDelta(-5))
        assertEquals("+28m", PlannerDomain.formatFallbackWaitDelta(28))
        assertEquals("+119m", PlannerDomain.formatFallbackWaitDelta(119))
        assertEquals("+2h", PlannerDomain.formatFallbackWaitDelta(120))
        assertEquals("+2h 25m", PlannerDomain.formatFallbackWaitDelta(145))

        // Summary wording with otherPrefix
        assertEquals(
            "1 other slower alt · 16:45 (95%)",
            PlannerDomain.formatCondensedAlternativesSummary(primary, listOf(extraAlt), otherPrefix = true),
        )
        assertEquals(
            "2 other slower alts · 16:16–16:45 (up to 95%)",
            PlannerDomain.formatCondensedAlternativesSummary(primary, listOf(diffPrefixAlt, extraAlt), otherPrefix = true),
        )
        assertEquals(
            "1 other slower alt · 16:45 (95% · Best)",
            PlannerDomain.formatCondensedAlternativesSummary(primary, listOf(extraAlt), bestTradeoffId = "it_extra_re4", otherPrefix = true),
        )

        // Cumulative fallback probability helpers
        assertEquals(0.98, PlannerDomain.cumulativeFallbackProb(0.46, 0.52)!!, 1e-9)
        assertEquals(1.0, PlannerDomain.cumulativeFallbackProb(0.79, 0.25)!!, 1e-9)
        assertEquals(0.85, PlannerDomain.cumulativeFallbackProb(0.0, 0.85)!!, 1e-9)
        assertEquals(0.50, PlannerDomain.cumulativeFallbackProb(-0.1, 0.50)!!, 1e-9)
        assertEquals(0.46, PlannerDomain.cumulativeFallbackProb(0.46, -0.05)!!, 1e-9)
        assertNull(PlannerDomain.cumulativeFallbackProb(null, 0.52))
        assertNull(PlannerDomain.cumulativeFallbackProb(0.46, null))
        assertNull(PlannerDomain.cumulativeFallbackProb(Double.NaN, 0.52))
        assertNull(PlannerDomain.cumulativeFallbackProb(0.46, Double.POSITIVE_INFINITY))

        // Arrival-ordered cumulative probability helpers
        val cumArr = PlannerDomain.cumulativeProbsByArrival(
            listOf(
                PlannerDomain.TimedProbability(arrMin = 941.0, prob = 0.30, isPrimary = true),
                PlannerDomain.TimedProbability(arrMin = 976.0, prob = 0.33),
                PlannerDomain.TimedProbability(arrMin = 946.0, prob = 0.27),
                PlannerDomain.TimedProbability(arrMin = 983.0, prob = 0.08),
                PlannerDomain.TimedProbability(arrMin = 995.0, prob = null),
            )
        )
        assertEquals(0.30, cumArr[0]!!, 1e-9)
        assertEquals(0.90, cumArr[1]!!, 1e-9)
        assertEquals(0.57, cumArr[2]!!, 1e-9)
        assertEquals(0.98, cumArr[3]!!, 1e-9)
        assertNull(cumArr[4])

        // buildCascadeScenarios attaches consistent cumulative odds in arrival order (including rare scenarios)
        val scA = CascadeScenario(
            id = "A", title = "Plan A", sub = "On schedule", probVal = 0.30, prob = "30%",
            cumProbVal = 0.30, cumProb = "30%", arrMin = 941, totalDurMin = 147, delta = "On plan",
            isRare = false, impact = "Holds", segs = emptyList(), waits = emptyList(),
        )
        val scB = scA.copy(id = "T0F0", title = "S3 15:31", probVal = 0.27, prob = "27%", cumProbVal = 0.57, cumProb = "57%", arrMin = 946, delta = "+5m later")
        assertEquals("30%", PlannerDomain.formatCascadeProbLabel(scA))
        assertEquals("30%", PlannerDomain.formatCascadeProbLabel(scA, compact = true))
        assertEquals("57% (+27%)", PlannerDomain.formatCascadeProbLabel(scB))
        assertEquals("57%", PlannerDomain.formatCascadeProbLabel(scB, compact = true))
        assertEquals("15:46 · +5m (+27%)", PlannerDomain.formatCascadeChipSub(scB))
        assertEquals("15:41 · On plan", PlannerDomain.formatCascadeChipSub(scA))
        assertEquals("—", PlannerDomain.formatCascadeProbLabel(scB.copy(prob = "—", cumProbVal = null, cumProb = null)))
    }

    @Test
    fun cascadeScenariosAttachCumulativeProbabilitiesAcrossRareAndOutOfOrderFallbacks() {
        val tn = TransferNode(
            stationId = "s2",
            stationName = "Mannheim Hbf",
            minTransferMin = 4,
            scheduledBufferMin = 5,
            effectiveBufferMin = 5,
            catchProb = 0.30,
            fallbacks = listOf(
                FallbackOption(
                    triggerLabel = "Miss S1",
                    nextTripId = "fb_rare",
                    nextRouteShort = "RE 1",
                    nextDepMin = 928,
                    waitAddedMin = 2.0,
                    scheduledFinalArrMin = 944, // earlier than S3 15:31, rare (1%)
                    expectedFinalArrMin = 944.0,
                    expectedAddedDelayMin = 3.0,
                    triggerProb = 0.014,
                    jointProb = 0.01,
                    catchProb = 1.0,
                    fallbackLegs = listOf(FallbackLeg("fb_rare", "s2", "s3", "RE 1", "Mannheim Hbf", "Schifferstadt", 928, 944)),
                ),
                FallbackOption(
                    triggerLabel = "Miss S1",
                    nextTripId = "fb_s3",
                    nextRouteShort = "S3",
                    nextDepMin = 931,
                    waitAddedMin = 5.0,
                    scheduledFinalArrMin = 946,
                    expectedFinalArrMin = 948.0,
                    expectedAddedDelayMin = 7.0,
                    triggerProb = 0.39,
                    jointProb = 0.27,
                    catchProb = 1.0,
                    fallbackLegs = listOf(FallbackLeg("fb_s3", "s2", "s3", "S3", "Mannheim Hbf", "Schifferstadt", 931, 946)),
                ),
                FallbackOption(
                    triggerLabel = "Miss S1",
                    nextTripId = "fb_s2",
                    nextRouteShort = "S2",
                    nextDepMin = 956,
                    waitAddedMin = 30.0,
                    scheduledFinalArrMin = 976,
                    expectedFinalArrMin = 978.0,
                    expectedAddedDelayMin = 37.0,
                    triggerProb = 0.47,
                    jointProb = 0.33,
                    catchProb = 1.0,
                    fallbackLegs = listOf(FallbackLeg("fb_s2", "s2", "s3", "S2", "Mannheim Hbf", "Schifferstadt", 956, 976)),
                ),
            ),
        )
        val it = makeItinerary(
            depMin = 794,
            scheduledArrMin = 941,
            transferNodes = listOf(tn),
            metrics = makeMetrics(hasForecast = true, probNoMissedTransfer = 0.30),
        )
        val scens = PlannerDomain.buildCascadeScenarios(it)
        val planA = scens.first { it.id == "A" }
        val rare = scens.first { it.arrMin == 944 }
        val s3 = scens.first { it.arrMin == 946 }
        val s2 = scens.first { it.arrMin == 976 }
        assertEquals("30%", planA.cumProb)
        assertEquals("31%", rare.cumProb)
        assertTrue(rare.isRare)
        assertEquals("58%", s3.cumProb)
        assertEquals("91%", s2.cumProb)
        assertTrue(s3.impact.startsWith("58% by 15:46 (+27%"))
        assertEquals("58% (+27%)", PlannerDomain.formatCascadeProbLabel(s3))
    }

    @Test
    fun buildMiniCascadeBranchesFoldsAndOrdersChronologically() {
        val ic = makeLeg(tripId = "t_ic2044", routeShort = "IC 2044", trainCat = "IC", depMin = 794, arrMin = 921)
        val s1 = makeLeg(tripId = "t_s1", routeShort = "S1", trainCat = "S", depMin = 926, arrMin = 941)
        val fbS3 = FallbackOption(
            triggerLabel = "Miss S1",
            nextTripId = "t_s3",
            nextRouteShort = "S3",
            nextDepMin = 931,
            waitAddedMin = 5.0,
            scheduledFinalArrMin = 946,
            expectedFinalArrMin = 948.0,
            triggerProb = 0.39,
            jointProb = 0.27,
            catchProb = 1.0,
            fallbackLegs = listOf(FallbackLeg(tripId = "t_s3", routeShort = "S3", depMin = 931, arrMin = 946)),
        )
        val fbS2 = FallbackOption(
            triggerLabel = "Miss S1",
            nextTripId = "t_s2",
            nextRouteShort = "S2",
            nextDepMin = 956,
            waitAddedMin = 30.0,
            scheduledFinalArrMin = 976,
            expectedFinalArrMin = 978.0,
            triggerProb = 0.47,
            jointProb = 0.33,
            catchProb = 1.0,
            fallbackLegs = listOf(FallbackLeg(tripId = "t_s2", routeShort = "S2", depMin = 956, arrMin = 976)),
        )
        val fbRe4 = FallbackOption(
            triggerLabel = "Miss S1",
            nextTripId = "t_re4",
            nextRouteShort = "RE 4",
            nextDepMin = 962,
            waitAddedMin = 36.0,
            scheduledFinalArrMin = 983,
            expectedFinalArrMin = 985.0,
            triggerProb = 0.11,
            jointProb = 0.08,
            catchProb = 0.99,
            fallbackLegs = listOf(FallbackLeg(tripId = "t_re4", routeShort = "RE 4", depMin = 962, arrMin = 983)),
        )
        val primary = makeItinerary(
            id = "it_s1",
            depMin = 794,
            scheduledArrMin = 941,
            transfers = 1,
            legs = listOf(ic, s1),
            transferNodes = listOf(
                makeTransfer(
                    stationId = "s_ma",
                    stationName = "Mannheim Hbf",
                    scheduledBufferMin = 5,
                    effectiveBufferMin = 5,
                    catchProb = 0.30,
                    fallbacks = listOf(fbS2, fbS3, fbRe4),
                ),
            ),
            metrics = makeMetrics(hasForecast = true, probNoMissedTransfer = 0.30),
        )
        val altS3 = makeItinerary(
            id = "it_s3",
            depMin = 794,
            scheduledArrMin = 946,
            transfers = 1,
            legs = listOf(ic, makeLeg(tripId = "t_s3", routeShort = "S3", trainCat = "S", depMin = 931, arrMin = 946)),
            metrics = makeMetrics(hasForecast = true, probNoMissedTransfer = 0.55),
        )
        val altS2 = makeItinerary(
            id = "it_s2",
            depMin = 794,
            scheduledArrMin = 976,
            transfers = 1,
            legs = listOf(ic, makeLeg(tripId = "t_s2", routeShort = "S2", trainCat = "S", depMin = 956, arrMin = 976)),
            metrics = makeMetrics(hasForecast = true, probNoMissedTransfer = 0.90),
        )
        val altS2Dup = altS2.copy(id = "it_s2_dup")
        val altRe4 = makeItinerary(
            id = "it_re4",
            depMin = 794,
            scheduledArrMin = 983,
            transfers = 1,
            legs = listOf(ic, makeLeg(tripId = "t_re4", routeShort = "RE 4", trainCat = "RE", depMin = 962, arrMin = 983)),
            metrics = makeMetrics(hasForecast = true, probNoMissedTransfer = 0.98),
        )

        val topFb = PlannerDomain.topFallbackOf(primary)
        assertNotNull(topFb)
        assertEquals("t_s2", topFb.option.nextTripId) // highest mass is S2 (0.33)

        // Screenshot scenario: topFallback is S2, S3 is in alternatives -> S3 comes FIRST chronologically!
        val model2 = PlannerDomain.buildMiniCascadeBranches(primary, listOf(altS3), topFb)
        assertNotNull(model2)
        assertEquals(2, model2.branches.size)
        assertEquals(listOf(946, 976), model2.branches.map { it.arrMin })
        assertEquals(listOf("S3", "S2"), model2.branches.map { it.legItems.first().label })
        assertEquals(listOf("+5m", "+30m"), model2.branches.map { it.waitText })
        assertEquals(0.57, model2.branches[0].cumProb!!, 1e-9)
        assertEquals(0.27, model2.branches[0].jointProb!!, 1e-9)
        assertEquals(0.90, model2.branches[1].cumProb!!, 1e-9)
        assertEquals(0.33, model2.branches[1].jointProb!!, 1e-9)
        assertEquals(0, model2.collapsedBranchIndex)
        assertEquals(1, model2.extraBranchCount)
        assertEquals("it_s3", model2.branches[0].openDepId)
        assertNull(model2.branches[1].openDepId) // S2 unbacked when not in alternatives

        // 3-branch scenario with duplicate S2 filtered out
        val model3 = PlannerDomain.buildMiniCascadeBranches(primary, listOf(altRe4, altS2, altS2Dup, altS3), topFb)
        assertNotNull(model3)
        assertEquals(3, model3.branches.size)
        assertEquals(listOf("S3", "S2", "RE 4"), model3.branches.map { it.legItems.first().label })
        assertEquals(0.57, model3.branches[0].cumProb!!, 1e-9)
        assertEquals(0.90, model3.branches[1].cumProb!!, 1e-9)
        assertEquals(0.98, model3.branches[2].cumProb!!, 1e-9)
        assertEquals(listOf("it_s3", "it_s2", "it_re4"), model3.branches.map { it.openDepId })
        assertEquals(2, model3.extraBranchCount)

        // Unmatched same-departure alt (different first train) stays separate from cumulative odds
        val diffFirst = makeItinerary(
            id = "it_diff",
            depMin = 794,
            scheduledArrMin = 950,
            transfers = 0,
            legs = listOf(makeLeg(tripId = "t_ice999", routeShort = "ICE 999", trainCat = "ICE", depMin = 794, arrMin = 950)),
        )
        val modelDiff = PlannerDomain.buildMiniCascadeBranches(primary, listOf(diffFirst), topFb)
        assertNotNull(modelDiff)
        assertEquals(2, modelDiff.branches.size)
        assertEquals("it_diff", modelDiff.branches[0].openDepId)
        assertTrue(modelDiff.branches[0].isDifferentFirstTrain)
        assertNull(modelDiff.branches[0].cumProb)
        assertNull(modelDiff.branches[0].jointProb)
        assertTrue(modelDiff.branches[0].isDirect)
        assertEquals(1, modelDiff.collapsedBranchIndex) // prefers primary fallback with cumulative %
        assertEquals(0.63, modelDiff.branches[1].cumProb!!, 1e-9)

        // No topFallback + alternatives still builds expandable MiniCascadeModel
        val noFbPrimary = primary.copy(
            transferNodes = listOf(primary.transferNodes[0].copy(fallbacks = emptyList())),
        )
        val modelNoFb = PlannerDomain.buildMiniCascadeBranches(noFbPrimary, listOf(altS3), null)
        assertNotNull(modelNoFb)
        assertEquals(1, modelNoFb.branches.size)
        assertEquals("it_s3", modelNoFb.branches[0].openDepId)
        assertEquals(0, modelNoFb.extraBranchCount)
        assertEquals(0, modelNoFb.trunkSplitIdx)
        assertEquals("+5m", modelNoFb.branches[0].waitText)
        assertNull(modelNoFb.branches[0].cumProb)

        // Canceled primary or empty alternatives without topFallback returns null
        assertNull(PlannerDomain.buildMiniCascadeBranches(primary.copy(isCanceled = true), listOf(altS3), topFb))
        assertNull(PlannerDomain.buildMiniCascadeBranches(noFbPrimary, emptyList(), null))

        // triggerProb-only fallback must NOT sum into cumProb
        val trigOnlyFb = fbS2.copy(jointProb = null, triggerProb = 0.45)
        val trigPrimary = primary.copy(
            transferNodes = listOf(primary.transferNodes[0].copy(fallbacks = listOf(trigOnlyFb))),
        )
        val modelTrig = PlannerDomain.buildMiniCascadeBranches(trigPrimary, emptyList(), PlannerDomain.topFallbackOf(trigPrimary))
        assertNotNull(modelTrig)
        assertNull(modelTrig.branches[0].cumProb)
        assertEquals(0.45, modelTrig.branches[0].triggerProb!!, 1e-9)

        // Unknown primary okProb must yield null cumProb on all branches
        val noFcPrimary = primary.copy(metrics = makeMetrics(hasForecast = false, probNoMissedTransfer = null))
        val modelNoFc = PlannerDomain.buildMiniCascadeBranches(noFcPrimary, listOf(altS3), PlannerDomain.topFallbackOf(noFcPrimary))
        assertNotNull(modelNoFc)
        assertTrue(modelNoFc.branches.all { it.cumProb == null })
    }

    @Test
    fun buildMiniCascadeBranchesPopulatesSharedPrefixLegsForMultiSplit() {
        val ice = makeLeg(tripId = "mt_ice", routeShort = "ICE 596", trainCat = "ICE", depMin = 900, arrMin = 960)
        val re1 = makeLeg(tripId = "mt_re1", routeShort = "RE 1", trainCat = "RE", depMin = 966, arrMin = 990)
        val s1 = makeLeg(tripId = "mt_s1", routeShort = "S1", trainCat = "S", depMin = 996, arrMin = 1020)
        val fb0 = FallbackOption(
            triggerLabel = "Miss RE 1",
            nextTripId = "mt_re2",
            nextRouteShort = "RE 2",
            nextDepMin = 980,
            waitAddedMin = 14.0,
            scheduledFinalArrMin = 1035,
            expectedFinalArrMin = 1037.0,
            triggerProb = 0.3,
            jointProb = 0.25,
            catchProb = 0.95,
            fallbackLegs = listOf(
                FallbackLeg(tripId = "mt_re2", routeShort = "RE 2", depMin = 980, arrMin = 1010),
                FallbackLeg(tripId = "mt_s9", routeShort = "S9", depMin = 1015, arrMin = 1035),
            ),
        )
        val fb1 = FallbackOption(
            triggerLabel = "Miss S1",
            nextTripId = "mt_s3",
            nextRouteShort = "S3",
            nextDepMin = 1026,
            waitAddedMin = 30.0,
            scheduledFinalArrMin = 1050,
            expectedFinalArrMin = 1052.0,
            triggerProb = 0.4,
            jointProb = 0.2,
            catchProb = 0.98,
            fallbackLegs = listOf(FallbackLeg(tripId = "mt_s3", routeShort = "S3", depMin = 1026, arrMin = 1050)),
        )
        val fb1Stay = FallbackOption(
            triggerLabel = "Stay on RE 1",
            nextTripId = "mt_re1",
            nextRouteShort = "RE 1",
            nextDepMin = 990,
            waitAddedMin = 0.0,
            scheduledFinalArrMin = 1045,
            expectedFinalArrMin = 1045.0,
            triggerProb = 0.1,
            jointProb = 0.05,
            catchProb = 1.0,
            fallbackLegs = listOf(FallbackLeg(tripId = "mt_re1", routeShort = "RE 1", depMin = 966, arrMin = 1045)),
        )
        val primary = makeItinerary(
            id = "it_ms_a",
            depMin = 900,
            scheduledArrMin = 1020,
            transfers = 2,
            legs = listOf(ice, re1, s1),
            transferNodes = listOf(
                makeTransfer(stationId = "s_ma", stationName = "Mannheim Hbf", scheduledBufferMin = 6, effectiveBufferMin = 6, catchProb = 0.7, fallbacks = listOf(fb0)),
                makeTransfer(stationId = "s_hd", stationName = "Heidelberg Hbf", scheduledBufferMin = 6, effectiveBufferMin = 6, catchProb = 0.7, fallbacks = listOf(fb1, fb1Stay)),
            ),
            metrics = makeMetrics(hasForecast = true, probNoMissedTransfer = 0.49),
        )
        val altS3 = makeItinerary(
            id = "it_ms_s3",
            depMin = 900,
            scheduledArrMin = 1050,
            transfers = 2,
            legs = listOf(ice, re1, makeLeg(tripId = "mt_s3", routeShort = "S3", trainCat = "S", depMin = 1026, arrMin = 1050)),
        )
        val altStay = makeItinerary(
            id = "it_ms_stay",
            depMin = 900,
            scheduledArrMin = 1045,
            transfers = 1,
            legs = listOf(ice, makeLeg(tripId = "mt_re1", routeShort = "RE 1", trainCat = "RE", depMin = 966, arrMin = 1045)),
        )
        val m = PlannerDomain.buildMiniCascadeBranches(primary, listOf(altS3, altStay), PlannerDomain.topFallbackOf(primary))
        assertNotNull(m)
        assertEquals(0, m.trunkSplitIdx)
        val b0 = m.branches.first { it.splitIdx == 0 }
        val b1 = m.branches.first { it.openDepId == "it_ms_s3" }
        val bStay = m.branches.first { it.openDepId == "it_ms_stay" }
        assertEquals(emptyList(), b0.sharedPrefixLegs)
        assertEquals(listOf("RE 1"), b1.sharedPrefixLegs.map { it.label })
        assertEquals(listOf("S3"), b1.legItems.map { it.label })
        assertEquals(emptyList(), bStay.sharedPrefixLegs)
        assertEquals(listOf("RE 1"), bStay.legItems.map { it.label })
    }

    @Test
    fun miniCascadeOptionCLayoutScalesLegsAndCapsGaps() {
        assertEquals(6f, PlannerDomain.miniCascadeGapDp(-5))
        assertEquals(6f, PlannerDomain.miniCascadeGapDp(0))
        assertEquals(6f, PlannerDomain.miniCascadeGapDp(5))
        assertEquals(10f, PlannerDomain.miniCascadeGapDp(10))
        assertEquals(22f, PlannerDomain.miniCascadeGapDp(22))
        assertEquals(46f, PlannerDomain.miniCascadeGapDp(46))
        assertEquals(46f, PlannerDomain.miniCascadeGapDp(90))

        assertTrue(PlannerDomain.shouldShowMiniCascadeGapLabel(-2))
        assertTrue(PlannerDomain.shouldShowMiniCascadeGapLabel(0))
        assertTrue(PlannerDomain.shouldShowMiniCascadeGapLabel(5))
        assertTrue(PlannerDomain.shouldShowMiniCascadeGapLabel(10))
        assertFalse(PlannerDomain.shouldShowMiniCascadeGapLabel(11))
        assertFalse(PlannerDomain.shouldShowMiniCascadeGapLabel(22))
        assertFalse(PlannerDomain.shouldShowMiniCascadeGapLabel(29))
        assertTrue(PlannerDomain.shouldShowMiniCascadeGapLabel(30))
        assertTrue(PlannerDomain.shouldShowMiniCascadeGapLabel(46))

        // Empty and single-leg cases.
        val empty = PlannerDomain.computeMiniCascadeRowLayout(260, emptyList(), emptyList(), emptyList())
        assertEquals(emptyList(), empty.legWidths)
        assertEquals(emptyList(), empty.gapWidths)
        val single = PlannerDomain.computeMiniCascadeRowLayout(260, listOf(80.0), listOf(52), emptyList())
        assertEquals(listOf(260), single.legWidths)
        assertEquals(emptyList(), single.gapWidths)

        // Bonn -> Schifferstadt 13:14-15:41: IC 2044 (127m) -> 5m -> S1 (15m).
        val icS1 = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 260,
            legDurations = listOf(127.0, 15.0),
            legMinWidths = listOf(52, 24),
            gapBuffers = listOf(5),
        )
        assertEquals(listOf(6), icS1.gapWidths)
        assertEquals(listOf(227, 27), icS1.legWidths)
        assertEquals(260, icS1.legWidths.sum() + icS1.gapWidths.sum())

        // Long transfer capped at 46dp (never stretches across card).
        val iceRe = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 260,
            legDurations = listOf(85.0, 51.0),
            legMinWidths = listOf(52, 32),
            gapBuffers = listOf(90),
        )
        assertEquals(listOf(46), iceRe.gapWidths)
        assertEquals(260, iceRe.legWidths.sum() + iceRe.gapWidths.sum())
        assertTrue(iceRe.legWidths[0] > iceRe.legWidths[1])

        // 3-leg RB26 (35m) -> 22m -> ICE 919 (83m) -> 11m -> S3 (19m).
        val threeLeg = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 260,
            legDurations = listOf(35.0, 83.0, 19.0),
            legMinWidths = listOf(36, 52, 24),
            gapBuffers = listOf(22, 11),
        )
        assertEquals(listOf(22, 11), threeLeg.gapWidths)
        assertEquals(260, threeLeg.legWidths.sum() + threeLeg.gapWidths.sum())
        assertTrue(threeLeg.legWidths[1] > threeLeg.legWidths[0])
        assertTrue(threeLeg.legWidths[0] > threeLeg.legWidths[2])

        // Water-fill keeps tiny leg legible at minW when paired with very long leg.
        val tinyLeg = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 260,
            legDurations = listOf(180.0, 3.0),
            legMinWidths = listOf(52, 28),
            gapBuffers = listOf(5),
        )
        assertEquals(listOf(6), tinyLeg.gapWidths)
        assertEquals(listOf(226, 28), tinyLeg.legWidths)

        // Narrow viewport compresses large gaps first so pills keep their natural minimums.
        val narrow = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 200,
            legDurations = listOf(40.0, 80.0, 30.0, 20.0),
            legMinWidths = listOf(36, 44, 34, 24),
            gapBuffers = listOf(46, 20, 6),
        )
        assertEquals(200, narrow.legWidths.sum() + narrow.gapWidths.sum())
        assertEquals(listOf(36, 44, 34, 24), narrow.legWidths)
        assertEquals(62, narrow.gapWidths.sum())
        assertTrue(narrow.gapWidths[0] >= narrow.gapWidths[1])
        assertTrue(narrow.gapWidths[1] >= narrow.gapWidths[2])

        // Extreme squeeze: all widths remain >= 1 and fit total width exactly.
        val squeezed = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 80,
            legDurations = listOf(40.0, 80.0, 30.0, 20.0),
            legMinWidths = listOf(40, 50, 40, 20),
            gapBuffers = listOf(46, 46, 46),
        )
        assertEquals(80, squeezed.legWidths.sum() + squeezed.gapWidths.sum())
        assertTrue(squeezed.legWidths.all { it >= 1 })
        assertTrue(squeezed.gapWidths.all { it >= 1 })

        // Density scale parity and degenerate durations.
        val scaled = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 520,
            legDurations = listOf(0.0, -5.0, Double.NaN),
            legMinWidths = listOf(80, 80, 80),
            gapBuffers = listOf(5, 90),
            scale = 2f,
        )
        assertEquals(listOf(12, 92), scaled.gapWidths)
        assertEquals(520, scaled.legWidths.sum() + scaled.gapWidths.sum())

        // Gap compression never stretches a tight gap above its cap or exceeds 46dp max cap.
        val tightNotStretched = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 389,
            legDurations = listOf(30.0, 30.0, 30.0, 30.0, 30.0, 30.0),
            legMinWidths = listOf(40, 40, 40, 40, 40, 40),
            gapBuffers = listOf(46, 46, 46, 46, 5),
        )
        assertEquals(389, tightNotStretched.legWidths.sum() + tightNotStretched.gapWidths.sum())
        assertEquals(6, tightNotStretched.gapWidths[4])
        val caps = listOf(46, 46, 46, 46, 5).map { PlannerDomain.miniCascadeGapDp(it).toInt() }
        assertTrue(tightNotStretched.gapWidths.indices.all { tightNotStretched.gapWidths[it] <= caps[it] })

        val threeMaxCaps = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 287,
            legDurations = listOf(30.0, 30.0, 30.0, 30.0),
            legMinWidths = listOf(50, 50, 50, 50),
            gapBuffers = listOf(46, 46, 46),
        )
        assertEquals(287, threeMaxCaps.legWidths.sum() + threeMaxCaps.gapWidths.sum())
        assertEquals(listOf(29, 29, 29), threeMaxCaps.gapWidths)

        // Gap compression preserves relative ordering across density scales.
        val orderedGaps = PlannerDomain.computeMiniCascadeRowLayout(
            chainWidth = 1314,
            legDurations = listOf(207.0, 2.0, 87.0, 161.0, 74.0, 108.0, 227.0),
            legMinWidths = listOf(252, 165, 219, 105, 114, 63, 257),
            gapBuffers = listOf(23, 15, -10, 61, 86, 21),
            scale = 3f,
        )
        assertEquals(1314, orderedGaps.legWidths.sum() + orderedGaps.gapWidths.sum())
        assertTrue(orderedGaps.gapWidths[0] >= orderedGaps.gapWidths[5])
        assertEquals(18, orderedGaps.gapWidths[2])
        assertTrue(orderedGaps.gapWidths[3] >= orderedGaps.gapWidths[0])
        assertTrue(orderedGaps.gapWidths[4] >= orderedGaps.gapWidths[3])
    }
}
