package de.rtr.mobile.ui

import de.rtr.mobile.data.OfflineSnapshotCache
import de.rtr.mobile.data.PinnedTripMetadata
import de.rtr.mobile.data.UserPreferencesRepository
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.BoardingBucket
import de.rtr.mobile.domain.BoardingPositionSuggestion
import de.rtr.mobile.domain.BoardingTier
import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.DeparturesResponse
import de.rtr.mobile.domain.FallbackLeg
import de.rtr.mobile.domain.FallbackOption
import de.rtr.mobile.domain.ForecastStatus
import de.rtr.mobile.domain.Generations
import de.rtr.mobile.domain.HealthResponse
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.LiveOverlay
import de.rtr.mobile.domain.McMetrics
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.PrunedByWitness
import de.rtr.mobile.domain.ReadyzResponse
import de.rtr.mobile.domain.RecoverySource
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.domain.SortMode
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.TicketMode
import de.rtr.mobile.domain.TransferNode
import de.rtr.mobile.domain.TripStopInfo
import de.rtr.mobile.domain.TripStopSegment
import de.rtr.mobile.domain.TripTrajectoryResponse
import de.rtr.mobile.location.AbstainReason
import de.rtr.mobile.location.GeoMath
import de.rtr.mobile.location.GermanRailTraceSimulator
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.LocationProvider
import de.rtr.mobile.location.LocationRequestConfig
import de.rtr.mobile.location.TrackingState
import de.rtr.mobile.network.LiveSyncEngine
import de.rtr.mobile.network.MutableEndpointProvider
import de.rtr.mobile.network.RedactedDiagnosticLog
import de.rtr.mobile.network.RtrApiClient
import de.rtr.mobile.network.RtrJson
import de.rtr.mobile.network.createRtrHttpClient
import de.rtr.mobile.ui.state.LocationPermissionStatus
import de.rtr.mobile.ui.state.PlatformServices
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrRoute
import de.rtr.mobile.ui.state.RtrTab
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.encodeToString
import okio.Path.Companion.toPath
import okio.fakefilesystem.FakeFileSystem
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

private class FakeLocationProvider : LocationProvider {
    private val _fixes = MutableSharedFlow<LocationFix>(extraBufferCapacity = 32)
    var lastKnown: LocationFix? = null
    var locationEnabled: Boolean = true
    var currentFixOverride: (suspend () -> LocationFix?)? = null
    val subscriberCount: Int get() = _fixes.subscriptionCount.value

    fun emit(fix: LocationFix) {
        lastKnown = fix
        _fixes.tryEmit(fix)
    }

    override fun isLocationEnabled(): Boolean = locationEnabled
    override fun observeFixes(config: LocationRequestConfig): Flow<LocationFix> = _fixes.asSharedFlow()
    override suspend fun getLastKnownFix(allowMock: Boolean): LocationFix? = lastKnown
    override suspend fun getCurrentFix(maxAgeMs: Long, timeoutMs: Long, allowMock: Boolean): LocationFix? =
        currentFixOverride?.invoke() ?: super.getCurrentFix(maxAgeMs, timeoutMs, allowMock)
}

private class TestPlatformServices(
    override val isDebug: Boolean = true,
    var startFgsResult: Boolean = true,
    var locationPermission: LocationPermissionStatus = LocationPermissionStatus.GRANTED_FINE,
    var onRequestLocation: (suspend () -> LocationPermissionStatus)? = null,
) : PlatformServices {
    var fgsStartedCount = 0
    var fgsUpdateCount = 0
    var fgsStoppedCount = 0
    var locationPermissionRequestCount = 0
    var notificationPermissionRequestCount = 0
    var syncedCorridors: List<SavedCorridor> = emptyList()
    var syncedHasActivePinned: Boolean = false
    override fun hasLocationPermission(): LocationPermissionStatus = locationPermission
    override suspend fun requestLocationPermission(requireFine: Boolean): LocationPermissionStatus {
        locationPermissionRequestCount++
        return onRequestLocation?.invoke() ?: locationPermission
    }
    override suspend fun requestNotificationPermissionIfNeeded(): Boolean {
        notificationPermissionRequestCount++
        return true
    }
    override fun startTripTrackingService(routeTitle: String, nextStopSummary: String): Boolean {
        fgsStartedCount++
        return startFgsResult
    }
    override fun updateTripTrackingNotification(routeTitle: String, nextStopSummary: String) {
        fgsUpdateCount++
    }
    override fun stopTripTrackingService() { fgsStoppedCount++ }
    override fun notifyTransferAlert(alert: de.rtr.mobile.location.TransferRiskAlert) {}
    override fun triggerHapticClick() {}
    override fun openExternalUrl(url: String) {}
    override fun syncDynamicShortcuts(corridors: List<SavedCorridor>, hasActivePinnedTrip: Boolean) {
        syncedCorridors = corridors
        syncedHasActivePinned = hasActivePinnedTrip
    }
}

class RtrAppControllerTest {

    private companion object {
        var dsCounter = 0
    }

    private suspend fun awaitCondition(timeoutMs: Long = 6_000L, check: () -> Boolean) {
        var elapsed = 0L
        while (!check() && elapsed < timeoutMs) {
            delay(20L)
            elapsed += 20L
        }
    }

    private fun sampleRouteResponse(): RouteApiResponse {
        val it1 = ResilientItinerary(
            id = "dep-1",
            depMin = 600,
            scheduledArrMin = 690,
            scheduledDurationMin = 90.0,
            transfers = 1,
            legs = listOf(
                LegInfo(
                    tripId = "t1",
                    routeShort = "ICE 1007",
                    trainCat = "ICE",
                    fromId = "s_ma",
                    fromName = "Mannheim Hbf",
                    toId = "s_vai",
                    toName = "Vaihingen (Enz)",
                    depMin = 600,
                    arrMin = 625,
                    depTrack = "4",
                    arrTrack = "2",
                    boardingSuggestion = BoardingPositionSuggestion(
                        bucket = BoardingBucket.FRONT,
                        sectorRange = "A–B",
                        coachRange = "11–12",
                        estimatedSavingsM = 95,
                        estimatedSavingsSec = 70,
                        tier = BoardingTier.TIER_B,
                        confidence = 0.85,
                        rationale = "Close to escalator at Vaihingen",
                    ),
                ),
                LegInfo(
                    tripId = "t2",
                    routeShort = "RE 1",
                    trainCat = "RE",
                    fromId = "s_vai",
                    fromName = "Vaihingen (Enz)",
                    toId = "s_st",
                    toName = "Stuttgart Hbf",
                    depMin = 635,
                    arrMin = 690,
                    depTrack = "3",
                    arrTrack = "10",
                ),
            ),
            transferNodes = listOf(
                TransferNode(
                    stationId = "s_vai",
                    stationName = "Vaihingen (Enz)",
                    overrideKey = "vai",
                    scheduledBufferMin = 10,
                    effectiveBufferMin = 10,
                    minTransferMin = 5,
                    catchProb = 0.88,
                )
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 92.0,
                cvar90DurationMin = 108.0,
                probNoMissedTransfer = 0.88,
                probZugbindungLifted20m = 0.14,
                probFahrgastrechte60m = 0.02,
                isParetoOptimal = true,
            ),
            forecastStatus = ForecastStatus.FULL,
        )
        return RouteApiResponse(
            originName = "Mannheim Hbf",
            destName = "Stuttgart Hbf",
            date = BerlinClock.berlinTodayISO(),
            itineraries = listOf(it1),
            bestTradeoffId = "dep-1",
            generations = Generations(1, 10, 5),
            live = LiveOverlay(matchedTrips = 1200, delayedTrips = 90, lastRefreshSource = "live:realtime.gtfs.de"),
        )
    }

    private fun sampleTripResponse(): TripTrajectoryResponse {
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(BerlinClock.nowMs() / 1000L)
        return TripTrajectoryResponse(
            tripId = "t1",
            routeShort = "ICE 1007",
            trainCat = "ICE",
            originName = "Mannheim Hbf",
            terminusName = "Stuttgart Hbf",
            totalStops = stops.size,
            stops = stops,
        )
    }

    private fun createController(
        isDebug: Boolean = true,
        locProvider: FakeLocationProvider = FakeLocationProvider(),
        platform: TestPlatformServices = TestPlatformServices(isDebug),
    ): Triple<RtrAppController, CoroutineScope, FakeFileSystem> {
        val (controller, scope, fs, _) = createControllerWithRepo(isDebug, locProvider, platform)
        return Triple(controller, scope, fs)
    }

    private data class TestSetup(
        val controller: RtrAppController,
        val scope: CoroutineScope,
        val fs: FakeFileSystem,
        val prefsRepo: UserPreferencesRepository,
    )

    private fun createControllerWithRepo(
        isDebug: Boolean = true,
        locProvider: FakeLocationProvider = FakeLocationProvider(),
        platform: TestPlatformServices = TestPlatformServices(isDebug),
    ): TestSetup {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = isDebug)

        val routeJson = RtrJson.encodeToString(sampleRouteResponse())
        val tripJson = RtrJson.encodeToString(sampleTripResponse())
        val stationsJson = RtrJson.encodeToString(
            listOf(
                StationSearchItem(id = "e1:4030", name = "Berlin Hbf", dailyDepartures = 5558, lat = 52.525589, lon = 13.369548)
            )
        )
        val nearbyJson = RtrJson.encodeToString(
            listOf(
                NearbyStationItem(
                    id = "e1:4030",
                    anchorStopId = "4030",
                    name = "Berlin Hbf",
                    lat = 52.525589,
                    lon = 13.369548,
                    distanceM = 120.0,
                    departureCount = 5558,
                )
            )
        )
        val depJson = RtrJson.encodeToString(
            DeparturesResponse(
                stationId = "e1:4030",
                stationName = "Berlin Hbf",
                lat = 52.525589,
                lon = 13.369548,
                fromTs = (BerlinClock.nowMs() / 1000L) - 300L,
                windowMin = 60,
                departures = listOf(
                    DepartureItem(
                        tripId = "10sf2",
                        routeShort = "ICE 1007",
                        trainCat = "ICE",
                        terminusName = "München Hbf",
                        stopId = "5600",
                        stopName = "Berlin Hbf",
                        stopSeq = 1,
                        depSched = (BerlinClock.nowMs() / 1000L) - 120L,
                        depRt = (BerlinClock.nowMs() / 1000L) - 120L,
                        depDelayMin = 0.0,
                        track = "4",
                        nextStopId = "3o5r",
                        nextStopName = "Berlin Südkreuz",
                        nextStopLat = 52.4750,
                        nextStopLon = 13.3653,
                        nextArrSched = (BerlinClock.nowMs() / 1000L) + 120L,
                    )
                ),
            )
        )
        val healthJson = RtrJson.encodeToString(
            HealthResponse(status = "ok", defaultDate = "2026-12-25", buildSha = "abc123", ready = true)
        )
        val readyzJson = RtrJson.encodeToString(ReadyzResponse(ready = true, timetableLoaded = true))
        val bottlenecksJson = """{"generations":{"timetable":1,"overlay":1,"forecast":1},"min_events_used":100,"rows":[{"station_key":"e1:1ok1","name":"München Hbf","n_events":250,"avg_delay":2.1,"avg_added_delay":0.7,"p_gt5":0.1,"p_gt15":0.03,"cancel_rate":0.01,"rho":0.0}]}"""

        val engine = MockEngine { request ->
            val path = request.url.encodedPath
            val jsonHeaders = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when {
                path == "/api/route" -> respond(routeJson, HttpStatusCode.OK, jsonHeaders)
                path == "/api/trip" -> respond(tripJson, HttpStatusCode.OK, jsonHeaders)
                path == "/api/stations" -> respond(stationsJson, HttpStatusCode.OK, jsonHeaders)
                path == "/api/stations/nearby" -> respond(nearbyJson, HttpStatusCode.OK, jsonHeaders)
                path == "/api/departures" -> respond(depJson, HttpStatusCode.OK, jsonHeaders)
                path == "/api/health" -> respond(healthJson, HttpStatusCode.OK, jsonHeaders)
                path == "/readyz" -> respond(readyzJson, HttpStatusCode.OK, jsonHeaders)
                path == "/api/bottlenecks" -> respond(bottlenecksJson, HttpStatusCode.OK, jsonHeaders)
                else -> respond("{}", HttpStatusCode.NotFound, jsonHeaders)
            }
        }

        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val id = ++dsCounter
        val ds = UserPreferencesRepository.createDataStore(
            fileSystem = fs,
            scope = scope,
            producePath = { "/test_prefs_$id.preferences_pb".toPath() },
        )
        val prefsRepo = UserPreferencesRepository(ds, isDebug = isDebug)
        val cache = OfflineSnapshotCache(baseDir = "/test_cache_$id".toPath(), fileSystem = fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = locProvider,
            diagnosticLog = diag,
            platformServices = platform,
        )
        return TestSetup(controller, scope, fs, prefsRepo)
    }

    @Test
    fun plannerSearchNavigationAndWhatIfFlow() = runBlocking {
        val (controller, scope, _) = createController()
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }
            val st = controller.state.value
            assertNotNull(st.planner.routeData)
            assertEquals("Mannheim Hbf", st.planner.routeData.originName)

            controller.updateSearch { it.copy(sort = SortMode.BEST, pareto = true) }
            assertEquals(SortMode.BEST, controller.state.value.planner.search.sort)
            assertEquals(true, controller.state.value.planner.search.pareto)

            controller.openConnectionDetail("dep-1")
            assertTrue(controller.state.value.activeRoute is RtrRoute.ConnectionDetail)

            controller.injectDisruption("t1", delayMin = 15, canceled = false)
            assertEquals(15, controller.state.value.simOverrides["t1"]?.delayMin)
            controller.clearSim()
            assertTrue(controller.state.value.simOverrides.isEmpty())

            controller.openTripTrajectory("dep-1", "t1")
            assertTrue(controller.state.value.activeRoute is RtrRoute.TripTrajectory)
            assertTrue(controller.navigateBack())
            assertTrue(controller.state.value.activeRoute is RtrRoute.ConnectionDetail)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun nearestStationAndModeAAndModeBAndSettings() = runBlocking {
        val loc = FakeLocationProvider()
        val platform = TestPlatformServices(isDebug = true)
        val (controller, scope, _) = createController(isDebug = true, locProvider = loc, platform = platform)
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }
            loc.emit(LocationFix(lat = 52.5250, lon = 13.3690, accuracyM = 10.0, timestampMs = BerlinClock.nowMs(), isMock = true))

            controller.pickNearestStation("from")
            awaitCondition { controller.state.value.planner.search.from == "Berlin Hbf" }
            assertEquals("Berlin Hbf", controller.state.value.planner.search.from)

            // Mode B stationary guard
            val nowMs = BerlinClock.nowMs()
            controller.runModeBIdentification(
                listOf(
                    LocationFix(52.5255, 13.3695, 10.0, speedMps = 0.2, timestampMs = nowMs - 10_000L, isMock = true),
                    LocationFix(52.5255, 13.3695, 10.0, speedMps = 0.4, timestampMs = nowMs, isMock = true),
                )
            )
            awaitCondition { controller.state.value.modeB.result != null }
            assertEquals(AbstainReason.STATIONARY_AT_HUB, controller.state.value.modeB.result?.abstainReason)

            // Mode B moving along Berlin Hbf -> Berlin Südkreuz
            val bearing = GeoMath.initialBearingDeg(52.525589, 13.369548, 52.4750, 13.3653)
            controller.runModeBIdentification(
                listOf(
                    LocationFix(52.5150, 13.3687, 10.0, speedMps = 26.0, bearingDeg = bearing, timestampMs = nowMs - 10_000L, isMock = true),
                    LocationFix(52.5000, 13.3674, 10.0, speedMps = 28.0, bearingDeg = bearing, timestampMs = nowMs, isMock = true),
                )
            )
            awaitCondition { controller.state.value.modeB.result?.primaryMatch != null }
            assertEquals("ICE 1007", controller.state.value.modeB.result?.primaryMatch?.departure?.routeShort)

            // Mode A start/stop tracking
            val itin = controller.state.value.planner.routeData!!.itineraries.first()
            controller.startTrackingItinerary(itin)
            awaitCondition { controller.state.value.tracking != null }
            assertEquals(1, platform.fgsStartedCount)
            assertNotNull(controller.state.value.tracking)
            assertEquals(TrackingState.PRE_BOARDING, controller.state.value.tracking?.progress?.state)
            controller.stopTracking()
            assertEquals(1, platform.fgsStoppedCount)
            assertNull(controller.state.value.tracking)

            // Hotspots tab & Health diagnostics
            controller.selectTab(RtrTab.HOTSPOTS)
            awaitCondition { controller.state.value.hotspots.rows.isNotEmpty() }
            assertFalse(controller.state.value.hotspots.rows.isEmpty())
            assertEquals("München Hbf", controller.state.value.hotspots.rows.first().name)

            controller.selectTab(RtrTab.SETTINGS)
            awaitCondition { controller.state.value.healthDiagnostics.readyz != null }
            assertEquals(true, controller.state.value.healthDiagnostics.readyz?.ready)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun releaseEndpointRejectsHttp() = runBlocking {
        val (controller, scope, _) = createController(isDebug = false)
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }
            controller.saveEndpointUrl("http://100.83.241.12:8084")
            assertNotNull(controller.state.value.endpointSaveError)
            assertTrue(controller.state.value.endpointSaveError!!.contains("HTTPS", ignoreCase = true))

            controller.saveEndpointUrl("https://rtr.example.de")
            awaitCondition { controller.state.value.prefs.endpointUrl == "https://rtr.example.de" }
            assertNull(controller.state.value.endpointSaveError)
            assertEquals("https://rtr.example.de", controller.state.value.prefs.endpointUrl)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun s101RecoveryMergeAndRerouteFlow() = runBlocking {
        val (controller, scope, _) = createController()
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }

            val fallback = FallbackOption(
                nextTripId = "10sf2",
                nextRouteShort = "ICE 1007",
                nextDepMin = 640,
                expectedFinalArrMin = 710.0,
                scheduledFinalArrMin = 700,
                jointProb = 0.25,
                isRecoveryFallback = true,
                fallbackLegs = listOf(
                    FallbackLeg(
                        tripId = "10sf2",
                        fromId = "s_vai",
                        toId = "s_st",
                        routeShort = "ICE 1007",
                        fromName = "Vaihingen (Enz)",
                        toName = "Stuttgart Hbf",
                        depMin = 640,
                        arrMin = 700,
                    )
                ),
            )
            controller.openRecoverySheet(
                stationId = "e1:4030",
                stationName = "Vaihingen (Enz)",
                scheduledTransferDepMin = 635,
                fallbacks = listOf(fallback),
                planScheduledArrMin = 690,
                destName = "Stuttgart Hbf",
            )
            awaitCondition { !controller.state.value.recovery.loading }
            val rec = controller.state.value.recovery
            assertTrue(rec.visible)
            assertTrue(rec.mergedCandidates.any { it.tripId == "10sf2" && it.source == RecoverySource.MATCHED_BOTH })

            controller.inspectRecoveryTrip("10sf2")
            assertFalse(controller.state.value.recovery.visible)
            assertTrue(controller.state.value.activeRoute is RtrRoute.TripTrajectory)

            controller.rerouteFromRecoveryHub("Vaihingen (Enz)", "Stuttgart Hbf")
            assertEquals("Vaihingen (Enz)", controller.state.value.planner.search.from)
            assertEquals("Stuttgart Hbf", controller.state.value.planner.search.to)
            assertEquals(RtrTab.PLANNER, controller.state.value.currentTab)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun s201SavedCorridorsShortcutSyncAndReverseFlow() = runBlocking {
        val platform = TestPlatformServices(isDebug = true)
        val (controller, scope, _) = createController(platform = platform)
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }
            controller.updateSearch { it.copy(from = "Mannheim Hbf", to = "Stuttgart Hbf") }

            controller.saveCurrentCorridor("Home ↔ Uni")
            awaitCondition { controller.state.value.prefs.savedCorridors.isNotEmpty() }
            val saved = controller.state.value.prefs.savedCorridors.first()
            assertEquals("Home ↔ Uni", saved.label)
            assertEquals("Mannheim Hbf", saved.fromName)
            assertEquals("Stuttgart Hbf", saved.toName)
            assertTrue(platform.syncedCorridors.any { it.id == saved.id })

            controller.launchCorridor(saved, reverse = true)
            assertEquals("Stuttgart Hbf", controller.state.value.planner.search.from)
            assertEquals("Mannheim Hbf", controller.state.value.planner.search.to)

            controller.openCorridorById(saved.id)
            assertEquals("Mannheim Hbf", controller.state.value.planner.search.from)
            assertEquals("Stuttgart Hbf", controller.state.value.planner.search.to)

            controller.deleteCorridor(saved.id)
            awaitCondition { controller.state.value.prefs.savedCorridors.isEmpty() }
            assertTrue(platform.syncedCorridors.isEmpty())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun coldStartShortcutResumeStartsTrackingAndFgsGuardSkipsNotificationWhenInactive() = runBlocking {
        val loc = FakeLocationProvider()
        val platform = TestPlatformServices(isDebug = true, startFgsResult = true)
        val (controller, scope, _, prefsRepo) = createControllerWithRepo(locProvider = loc, platform = platform)
        try {
            prefsRepo.setPinnedTrip(
                PinnedTripMetadata(
                    tripId = "t1",
                    date = BerlinClock.berlinTodayISO(),
                    depId = "dep-1",
                    fromId = "s_ma",
                    toId = "s_st",
                    routeTitle = "Mannheim → Stuttgart",
                )
            )
            // Invoke shortcut BEFORE start() (cold start)
            controller.openCorridorById(RtrAppController.SHORTCUT_RESUME_TRIP_ID)
            controller.start()

            awaitCondition { controller.state.value.tracking != null }
            assertEquals(1, platform.fgsStartedCount)
            assertTrue(controller.state.value.activeRoute is RtrRoute.TripTrajectory)

            // Unknown shortcut after prefs loaded safely does nothing
            val routeBefore = controller.state.value.activeRoute
            controller.openCorridorById("nonexistent_corridor_id")
            assertEquals(routeBefore, controller.state.value.activeRoute)
            controller.stopTracking()
        } finally {
            scope.cancel()
        }

        // Now verify fgsActive == false suppresses updateTripTrackingNotification
        val loc2 = FakeLocationProvider()
        val platformNoFgs = TestPlatformServices(isDebug = true, startFgsResult = false)
        val (controller2, scope2, _) = createController(locProvider = loc2, platform = platformNoFgs)
        try {
            controller2.start()
            awaitCondition { controller2.state.value.planner.routeData != null }
            val itin = controller2.state.value.planner.routeData!!.itineraries.first()
            controller2.startTrackingItinerary(itin)
            awaitCondition { controller2.state.value.tracking != null }
            assertFalse(controller2.state.value.tracking!!.fgsActive)

            val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(BerlinClock.nowMs() / 1000L)
            val trace = GermanRailTraceSimulator.generateCorridorTrace(stops, BerlinClock.nowMs() - 10_000L, stepMs = 5_000L)
            loc2.emit(trace[1])
            delay(50L)
            assertEquals(0, platformNoFgs.fgsUpdateCount)
            controller2.stopTracking()
        } finally {
            scope2.cancel()
        }
    }

    @Test
    fun modeBAwaitsPermissionWithoutShowingSpinner() = runBlocking {
        val loc = FakeLocationProvider()
        val permDeferred = CompletableDeferred<LocationPermissionStatus>()
        val platform = TestPlatformServices(
            isDebug = true,
            locationPermission = LocationPermissionStatus.DENIED,
        )
        platform.onRequestLocation = {
            val granted = permDeferred.await()
            platform.locationPermission = granted
            granted
        }
        val (controller, scope, _) = createController(isDebug = true, locProvider = loc, platform = platform)
        try {
            controller.openModeBSheet(autoIdentify = true)
            val awaiting = controller.state.value.modeB
            assertTrue(awaiting.visible)
            assertTrue(awaiting.awaitingPermission)
            assertFalse(awaiting.loading)
            assertNull(awaiting.error)

            // Deny permission -> exits awaitingPermission and loading, shows error
            permDeferred.complete(LocationPermissionStatus.DENIED)
            awaitCondition { !controller.state.value.modeB.awaitingPermission && controller.state.value.modeB.error != null }
            assertFalse(controller.state.value.modeB.loading)
            assertNotNull(controller.state.value.modeB.error)

            // Grant permission on retry -> leaves awaitingPermission, enters loading, completes with result
            val grantDeferred = CompletableDeferred<LocationPermissionStatus>()
            val nowMs = BerlinClock.nowMs()
            loc.emit(LocationFix(52.5255, 13.3695, 10.0, speedMps = 0.2, timestampMs = nowMs - 10_000L, isMock = true))
            platform.onRequestLocation = {
                val granted = grantDeferred.await()
                platform.locationPermission = granted
                granted
            }
            controller.runModeBIdentification()
            awaitCondition { controller.state.value.modeB.awaitingPermission }
            assertFalse(controller.state.value.modeB.loading)

            grantDeferred.complete(LocationPermissionStatus.GRANTED_FINE)
            awaitCondition { controller.state.value.modeB.result != null }
            assertFalse(controller.state.value.modeB.awaitingPermission)
            assertFalse(controller.state.value.modeB.loading)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun startTrackingSkipsNotificationPermissionWhenLocationDenied() = runBlocking {
        val locDenied = FakeLocationProvider()
        val platformDenied = TestPlatformServices(
            isDebug = true,
            locationPermission = LocationPermissionStatus.DENIED,
        )
        val (controllerDenied, scopeDenied, _) = createController(
            isDebug = true,
            locProvider = locDenied,
            platform = platformDenied,
        )
        try {
            controllerDenied.start()
            awaitCondition { controllerDenied.state.value.planner.routeData != null }
            val itin = controllerDenied.state.value.planner.routeData!!.itineraries.first()
            controllerDenied.startTrackingItinerary(itin)
            awaitCondition { controllerDenied.state.value.tracking != null }
            assertEquals(1, platformDenied.locationPermissionRequestCount)
            assertEquals(0, platformDenied.notificationPermissionRequestCount)
            assertEquals(0, platformDenied.fgsStartedCount)
            assertFalse(controllerDenied.state.value.tracking!!.fgsActive)
            controllerDenied.stopTracking()
        } finally {
            scopeDenied.cancel()
        }

        val locGranted = FakeLocationProvider()
        val platformGranted = TestPlatformServices(
            isDebug = true,
            locationPermission = LocationPermissionStatus.GRANTED_FINE,
        )
        val (controllerGranted, scopeGranted, _) = createController(
            isDebug = true,
            locProvider = locGranted,
            platform = platformGranted,
        )
        try {
            controllerGranted.start()
            awaitCondition { controllerGranted.state.value.planner.routeData != null }
            val itin = controllerGranted.state.value.planner.routeData!!.itineraries.first()
            controllerGranted.startTrackingItinerary(itin)
            awaitCondition { controllerGranted.state.value.tracking != null }
            assertEquals(0, platformGranted.locationPermissionRequestCount)
            assertEquals(1, platformGranted.notificationPermissionRequestCount)
            assertEquals(1, platformGranted.fgsStartedCount)
            assertTrue(controllerGranted.state.value.tracking!!.fgsActive)
            controllerGranted.stopTracking()
        } finally {
            scopeGranted.cancel()
        }
    }

    @Test
    fun loadLaterClearsStalePrunedBySoMergedPageItinerariesArePruned() = runBlocking {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = true)
        val today = BerlinClock.berlinTodayISO()

        val page1Fast = ResilientItinerary(
            id = "p1_fast",
            depMin = 600,
            scheduledArrMin = 700,
            scheduledDurationMin = 100.0,
            effectiveArrMin = 700.0,
            effectiveDurationMin = 100.0,
            transfers = 1,
            metrics = McMetrics(
                hasForecast = true,
                expectedArrMin = 702.0,
                cvar90ArrMin = 710.0,
                expectedDurationMin = 102.0,
                probNoMissedTransfer = 0.92,
            ),
        )
        val page1Slow = ResilientItinerary(
            id = "p1_slow",
            depMin = 600,
            scheduledArrMin = 720,
            scheduledDurationMin = 120.0,
            effectiveArrMin = 720.0,
            effectiveDurationMin = 120.0,
            transfers = 2,
            metrics = McMetrics(
                hasForecast = true,
                expectedArrMin = 722.0,
                cvar90ArrMin = 735.0,
                expectedDurationMin = 122.0,
                probNoMissedTransfer = 0.70,
            ),
        )
        val page2Fast = ResilientItinerary(
            id = "p2_fast",
            depMin = 827,
            scheduledArrMin = 976,
            scheduledDurationMin = 149.0,
            effectiveArrMin = 976.0,
            effectiveDurationMin = 149.0,
            transfers = 2,
            metrics = McMetrics(
                hasForecast = true,
                expectedArrMin = 983.0,
                cvar90ArrMin = 1008.0,
                expectedDurationMin = 156.0,
                probNoMissedTransfer = 0.88,
            ),
        )
        val page2Overtaken = ResilientItinerary(
            id = "p2_overtaken",
            depMin = 827,
            scheduledArrMin = 1004,
            scheduledDurationMin = 177.0,
            effectiveArrMin = 1004.0,
            effectiveDurationMin = 177.0,
            transfers = 3,
            metrics = McMetrics(
                hasForecast = true,
                expectedArrMin = 1005.0,
                cvar90ArrMin = 1025.0,
                expectedDurationMin = 178.0,
                probNoMissedTransfer = 0.73,
            ),
        )

        val page1Resp = RouteApiResponse(
            originName = "Bondorf (b Herrenberg)",
            destName = "Schifferstadt",
            date = today,
            itineraries = listOf(page1Fast, page1Slow),
            bestTradeoffId = "p1_fast",
            prunedBy = mapOf("p1_slow" to PrunedByWitness(witnessId = "p1_fast", reason = "overtaken")),
            truncated = false,
            generations = Generations(1, 1, 1),
        )
        val page2Resp = RouteApiResponse(
            originName = "Bondorf (b Herrenberg)",
            destName = "Schifferstadt",
            date = today,
            itineraries = listOf(page2Fast, page2Overtaken),
            bestTradeoffId = "p2_fast",
            prunedBy = mapOf("p2_overtaken" to PrunedByWitness(witnessId = "p2_fast", reason = "overtaken")),
            truncated = false,
            generations = Generations(1, 1, 1),
        )

        val engine = MockEngine { request ->
            val path = request.url.encodedPath
            val jsonHeaders = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (path) {
                "/api/route" -> {
                    val minDep = request.url.parameters["min_dep"]
                    val body = if (minDep == "10:00") RtrJson.encodeToString(page1Resp) else RtrJson.encodeToString(page2Resp)
                    respond(body, HttpStatusCode.OK, jsonHeaders)
                }
                else -> respond("{}", HttpStatusCode.OK, jsonHeaders)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val id = ++dsCounter
        val ds = UserPreferencesRepository.createDataStore(
            fileSystem = fs,
            scope = scope,
            producePath = { "/test_prefs_$id.preferences_pb".toPath() },
        )
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache(baseDir = "/test_cache_$id".toPath(), fileSystem = fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = FakeLocationProvider(),
            diagnosticLog = diag,
            platformServices = TestPlatformServices(true),
        )
        try {
            controller.start()
            controller.updateSearch {
                it.copy(from = "Bondorf (b Herrenberg)", to = "Schifferstadt", time = "10:00", winStart = 600, winSpan = 180)
            }
            awaitCondition { controller.state.value.planner.routeData?.itineraries?.map { it.id } == listOf("p1_fast", "p1_slow") }
            // Page 1 keeps server prunedBy
            assertEquals(setOf("p1_slow"), controller.state.value.planner.routeData?.prunedBy?.keys)

            // Tapping loadLater merges Page 2 and MUST clear stale Page-1 prunedBy so Page 2 rows are pruned locally!
            controller.loadLater()
            awaitCondition { (controller.state.value.planner.routeData?.itineraries?.size ?: 0) >= 4 }
            val merged = controller.state.value.planner.routeData!!
            assertNull(merged.prunedBy, "merged multi-page routeData must clear stale Page-1 prunedBy")

            val resolved = PlannerDomain.resolvePruning(merged.itineraries, merged)
            assertEquals(listOf("p1_fast", "p2_fast"), resolved.kept.map { it.id })
            assertTrue("p2_overtaken" in resolved.hiddenBy)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun gpsLocationDisabledFailsFastAndStaleCacheIsIgnored() = runBlocking {
        val loc = FakeLocationProvider()
        loc.locationEnabled = false
        val platform = TestPlatformServices(isDebug = true, locationPermission = LocationPermissionStatus.GRANTED_FINE)
        val (controller, scope, _) = createController(isDebug = true, locProvider = loc, platform = platform)
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }

            // 1. pickNearestStation fails fast when device location toggle is off
            controller.pickNearestStation("from")
            awaitCondition { controller.state.value.planner.nearestError != null }
            assertTrue(controller.state.value.planner.nearestError!!.contains("turned off", ignoreCase = true))

            // 2. Mode B fails fast with locationDisabled = true
            controller.openModeBSheet(autoIdentify = true)
            awaitCondition { controller.state.value.modeB.error != null }
            assertTrue(controller.state.value.modeB.locationDisabled)
            assertFalse(controller.state.value.modeB.loading)

            // 3. Turn location back on, seed a stale (>60s) cached fix, then emit 2 fresh live fixes -> exits early without hanging!
            loc.locationEnabled = true
            val nowMs = BerlinClock.nowMs()
            loc.lastKnown = LocationFix(52.5255, 13.3695, 10.0, speedMps = 0.2, timestampMs = nowMs - 120_000L, isMock = true)
            controller.runModeBIdentification()
            awaitCondition { loc.subscriberCount > 0 }
            val bearing = GeoMath.initialBearingDeg(52.525589, 13.369548, 52.4750, 13.3653)
            loc.emit(LocationFix(52.5150, 13.3687, 10.0, speedMps = 26.0, bearingDeg = bearing, timestampMs = nowMs - 5_000L, isMock = true))
            loc.emit(LocationFix(52.5000, 13.3674, 10.0, speedMps = 28.0, bearingDeg = bearing, timestampMs = nowMs, isMock = true))
            awaitCondition(timeoutMs = 2_500L) { controller.state.value.modeB.result != null }
            assertEquals("ICE 1007", controller.state.value.modeB.result?.primaryMatch?.departure?.routeShort)

            // 4. A 40s-old stationary cached fix (<60s policy max age, >15s MODE_B_FRESH_CACHE_MS) must NOT poison EMA speed or short-circuit!
            val now2Ms = BerlinClock.nowMs()
            loc.lastKnown = LocationFix(52.5255, 13.3695, 10.0, speedMps = 0.2, timestampMs = now2Ms - 40_000L, isMock = true)
            controller.runModeBIdentification()
            awaitCondition { loc.subscriberCount > 0 }
            // Emit 1 fresh moving fix with speed+bearing; if 40s cached fix had been kept, EMA speed would drop to 0.45*20+0.55*0.2 = 9.11 m/s
            loc.emit(LocationFix(52.5000, 13.3674, 10.0, speedMps = 24.0, bearingDeg = bearing, timestampMs = now2Ms, isMock = true))
            awaitCondition(timeoutMs = 3_000L) { controller.state.value.modeB.result != null }
            assertEquals("ICE 1007", controller.state.value.modeB.result?.primaryMatch?.departure?.routeShort)

            // 5. A fresh (5s old) stationary cached fix must NOT short-circuit to STATIONARY_AT_HUB without listening for a live fix
            val now3Ms = BerlinClock.nowMs()
            loc.lastKnown = LocationFix(52.5255, 13.3695, 10.0, speedMps = 0.2, timestampMs = now3Ms - 5_000L, isMock = true)
            controller.runModeBIdentification()
            awaitCondition { loc.subscriberCount > 0 }
            loc.emit(LocationFix(52.5000, 13.3674, 10.0, speedMps = 26.0, bearingDeg = bearing, timestampMs = now3Ms, isMock = true))
            awaitCondition(timeoutMs = 2_500L) { controller.state.value.modeB.result != null }
            assertEquals("ICE 1007", controller.state.value.modeB.result?.primaryMatch?.departure?.routeShort)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun modeBReportsCoarsePermissionOnlyFlagWithoutReprompting() = runBlocking {
        val loc = FakeLocationProvider()
        val platform = TestPlatformServices(isDebug = true, locationPermission = LocationPermissionStatus.GRANTED_COARSE)
        val (controller, scope, _) = createController(isDebug = true, locProvider = loc, platform = platform)
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }
            val nowMs = BerlinClock.nowMs()
            controller.openModeBSheet(autoIdentify = true)
            awaitCondition { loc.subscriberCount > 0 }
            // Coarse fix (~1500m) with no Doppler speed -> returns INSUFFICIENT_FIXES quickly once stream emits? Wait, emit none?
            // Actually verify coarsePermissionOnly is set while loading and preserved after result
            assertTrue(controller.state.value.modeB.coarsePermissionOnly)
            assertEquals(0, platform.locationPermissionRequestCount)
            val bearing = GeoMath.initialBearingDeg(52.525589, 13.369548, 52.4750, 13.3653)
            loc.emit(LocationFix(52.5000, 13.3674, 1500.0, speedMps = null, bearingDeg = bearing, timestampMs = nowMs, isMock = true))
            awaitCondition(timeoutMs = 8_000L) { controller.state.value.modeB.result != null }
            assertTrue(controller.state.value.modeB.coarsePermissionOnly)
            assertEquals(AbstainReason.INSUFFICIENT_FIXES, controller.state.value.modeB.result?.abstainReason)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun modeARespectsCoarsePermissionWithoutReprompting() = runBlocking {
        val loc = FakeLocationProvider()
        val platform = TestPlatformServices(isDebug = true, locationPermission = LocationPermissionStatus.GRANTED_COARSE)
        val (controller, scope, _) = createController(isDebug = true, locProvider = loc, platform = platform)
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }
            val itin = controller.state.value.planner.routeData!!.itineraries.first()
            controller.startTrackingItinerary(itin)
            awaitCondition { controller.state.value.tracking != null }
            assertEquals(0, platform.locationPermissionRequestCount)
            assertTrue(controller.state.value.tracking!!.fgsActive)
            controller.stopTracking()
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun plannerScrollDoesNotDeferLiveUpdatesAndUnchangedItinerariesShareReference() = runBlocking {
        val baseRoute = sampleRouteResponse()
        val sampleHotspots = """{"generations":{"timetable":1,"overlay":1,"forecast":1},"min_events_used":25,"rows":[{"station_key":"s_ma","name":"Mannheim Hbf","n_events":120,"avg_added_delay":2.4,"avg_delay":4.1,"p_gt5":0.2,"p_gt15":0.05,"cancel_rate":0.01,"rho":0.0}]}"""
        var routeCalls = 0
        var hotspotCalls = 0

        val engine = MockEngine { req ->
            when (req.url.encodedPath) {
                "/api/route" -> {
                    routeCalls += 1
                    respond(
                        content = RtrJson.encodeToString(baseRoute),
                        status = HttpStatusCode.OK,
                        headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                    )
                }
                "/api/bottlenecks" -> {
                    hotspotCalls += 1
                    respond(
                        content = sampleHotspots,
                        status = HttpStatusCode.OK,
                        headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                    )
                }
                "/api/health" -> respond(
                    content = RtrJson.encodeToString(
                        HealthResponse(status = "ok", defaultDate = BerlinClock.berlinTodayISO(), live = LiveOverlay(matchedTrips = 100))
                    ),
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                )
                else -> respond("{}", HttpStatusCode.NotFound)
            }
        }

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fs = FakeFileSystem()
        val dir = "/rtr_smooth_test".toPath()
        fs.createDirectories(dir)
        val endpoint = MutableEndpointProvider("http://127.0.0.1:8084")
        val client = createRtrHttpClient(engine)
        val api = RtrApiClient(endpoint, client)
        val diag = RedactedDiagnosticLog()
        val liveSync = LiveSyncEngine(api, endpoint, scope, client, diag, coalesceMinMs = 0L, coalesceMaxMs = 0L)
        val prefs = UserPreferencesRepository(
            UserPreferencesRepository.createDataStore(
                fileSystem = fs,
                scope = scope,
                producePath = { dir / "prefs.preferences_pb" },
            ),
            isDebug = true,
        )
        val cache = OfflineSnapshotCache(dir / "cache", fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = api,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefs,
            offlineCache = cache,
            locationProvider = FakeLocationProvider(),
            diagnosticLog = diag,
            platformServices = TestPlatformServices(isDebug = true),
        )
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }
            val initialItins = controller.state.value.planner.routeData!!.itineraries
            assertEquals(1, routeCalls)

            // Load hotspots and scroll BOTH planner and hotspots
            controller.selectTab(RtrTab.HOTSPOTS)
            awaitCondition { controller.state.value.hotspots.rows.isNotEmpty() }
            assertEquals(1, hotspotCalls)

            // Scroll on planner must NOT defer live updates (matches web).
            controller.setListScrolled(true)
            controller.setHotspotsScrolled(false)
            val wm1 = de.rtr.mobile.domain.WorldEventSnapshot(
                bootId = "b1", ttGen = 1, overlayGen = 10, forecastGen = 5, berlinDate = BerlinClock.berlinTodayISO(),
            )
            liveSync.applyWorldSnapshot(wm1, immediate = true)
            liveSync.applyWorldSnapshot(wm1.copy(overlayGen = 11), immediate = true)
            awaitCondition { routeCalls >= 2 && hotspotCalls >= 2 }
            awaitCondition { !controller.state.value.planner.isRevalidating }
            assertFalse(controller.state.value.planner.hasDeferredLiveUpdate)
            assertFalse(controller.state.value.hotspots.hasDeferredUpdate)
            // Identical response -> structural sharing keeps exact same itineraries list reference!
            assertTrue(controller.state.value.planner.routeData!!.itineraries === initialItins)

            // Scrolling hotspots MUST defer hotspots update independently of planner scroll
            controller.setListScrolled(false)
            controller.setHotspotsScrolled(true)
            liveSync.applyWorldSnapshot(wm1.copy(overlayGen = 12), immediate = true)
            awaitCondition { controller.state.value.hotspots.hasDeferredUpdate }
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun silentFetchIsBlockedWhileLoudFetchIsPendingAndBootChangeClearsTripCache() = runBlocking {
        val baseRoute = sampleRouteResponse()
        val trip1 = sampleTripResponse().copy(tripDataHash = "hash-v1", generations = Generations(1, 10, 5))
        var routeCalls = 0
        var tripCalls = 0
        val holdLoud = CompletableDeferred<Unit>()
        val loudStarted = CompletableDeferred<Unit>()

        val engine = MockEngine { req ->
            when (req.url.encodedPath) {
                "/api/route" -> {
                    routeCalls += 1
                    val callNum = routeCalls
                    if (callNum == 2) {
                        loudStarted.complete(Unit)
                        holdLoud.await()
                    }
                    respond(
                        content = RtrJson.encodeToString(baseRoute),
                        status = HttpStatusCode.OK,
                        headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                    )
                }
                "/api/trip" -> {
                    tripCalls += 1
                    respond(
                        content = RtrJson.encodeToString(trip1),
                        status = HttpStatusCode.OK,
                        headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                    )
                }
                "/api/health" -> respond(
                    content = RtrJson.encodeToString(
                        HealthResponse(status = "ok", defaultDate = BerlinClock.berlinTodayISO(), live = LiveOverlay(matchedTrips = 100))
                    ),
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                )
                else -> respond("{}", HttpStatusCode.NotFound)
            }
        }

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fs = FakeFileSystem()
        val dir = "/rtr_guard_test".toPath()
        fs.createDirectories(dir)
        val endpoint = MutableEndpointProvider("http://127.0.0.1:8084")
        val client = createRtrHttpClient(engine)
        val api = RtrApiClient(endpoint, client)
        val diag = RedactedDiagnosticLog()
        val liveSync = LiveSyncEngine(api, endpoint, scope, client, diag, coalesceMinMs = 0L, coalesceMaxMs = 0L)
        val prefs = UserPreferencesRepository(
            UserPreferencesRepository.createDataStore(
                fileSystem = fs,
                scope = scope,
                producePath = { dir / "prefs.preferences_pb" },
            ),
            isDebug = true,
        )
        val cache = OfflineSnapshotCache(dir / "cache", fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = api,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefs,
            offlineCache = cache,
            locationProvider = FakeLocationProvider(),
            diagnosticLog = diag,
            platformServices = TestPlatformServices(isDebug = true),
        )
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }

            // Seed trip cache and verify tripDataHash reuses exact data instance on re-fetch
            val today = BerlinClock.berlinTodayISO()
            controller.loadTrip("t1", today, force = true)
            awaitCondition { controller.state.value.tripCache.values.firstOrNull()?.data != null }
            val cachedRef = controller.state.value.tripCache.values.first().data
            assertNotNull(cachedRef)
            controller.loadTrip("t1", today, force = true)
            awaitCondition { tripCalls >= 2 && controller.state.value.tripCache.values.firstOrNull()?.isRevalidating == false }
            assertTrue(controller.state.value.tripCache.values.first().data === cachedRef)

            // Start a loud fetch that blocks, then fire silent fetches -> silent must be ignored!
            controller.fetchRoutes(silent = false, fresh = true)
            loudStarted.await()
            val callsDuringLoud = routeCalls
            controller.fetchRoutes(silent = true, carryOver = true)
            delay(50L)
            assertEquals(callsDuringLoud, routeCalls)
            assertTrue(controller.state.value.planner.loading)
            holdLoud.complete(Unit)
            awaitCondition { !controller.state.value.planner.loading }

            // Boot change must clear tripCache
            val wm1 = de.rtr.mobile.domain.WorldEventSnapshot(
                bootId = "boot-a", ttGen = 1, overlayGen = 10, forecastGen = 5, berlinDate = today,
            )
            liveSync.applyWorldSnapshot(wm1, immediate = true)
            delay(30L)
            assertTrue(controller.state.value.tripCache.isNotEmpty())
            liveSync.applyWorldSnapshot(wm1.copy(bootId = "boot-b", overlayGen = 1), immediate = true)
            awaitCondition { controller.state.value.tripCache.isEmpty() }
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun tripCacheGuardsBootEpochLaggingOverlayGenTtChangeAndHotspotRace() = runBlocking {
        val today = BerlinClock.berlinTodayISO()
        val tomorrow = BerlinClock.addDaysISO(today, 1)
        val baseRoute = sampleRouteResponse()
        var tripCalls = 0
        val holdStaleTrip = CompletableDeferred<Unit>()
        val staleTripStarted = CompletableDeferred<Unit>()
        var nextTripResp = sampleTripResponse().copy(tripDataHash = "h1", generations = Generations(1, 5, 1))
        var hotspotCalls = 0
        val holdSlowHotspot = CompletableDeferred<Unit>()
        val slowHotspotStarted = CompletableDeferred<Unit>()

        val engine = MockEngine { req ->
            when (req.url.encodedPath) {
                "/api/route" -> respond(
                    content = RtrJson.encodeToString(baseRoute),
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                )
                "/api/trip" -> {
                    val call = ++tripCalls
                    if (call == 2) {
                        staleTripStarted.complete(Unit)
                        holdStaleTrip.await()
                    }
                    respond(
                        content = RtrJson.encodeToString(nextTripResp),
                        status = HttpStatusCode.OK,
                        headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                    )
                }
                "/api/bottlenecks" -> {
                    val call = ++hotspotCalls
                    if (call == 1) {
                        slowHotspotStarted.complete(Unit)
                        holdSlowHotspot.await()
                        respond(
                            content = """{"generations":{"timetable":1,"overlay":1,"forecast":1},"min_events_used":10,"rows":[{"station_key":"old","name":"Old Hub","n_events":50,"avg_added_delay":1.0,"avg_delay":2.0,"p_gt5":0.1,"p_gt15":0.02,"cancel_rate":0.0,"rho":0.0}]}""",
                            status = HttpStatusCode.OK,
                            headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                        )
                    } else {
                        respond(
                            content = """{"generations":{"timetable":1,"overlay":2,"forecast":1},"min_events_used":25,"rows":[{"station_key":"new","name":"New Hub","n_events":120,"avg_added_delay":3.0,"avg_delay":5.0,"p_gt5":0.25,"p_gt15":0.08,"cancel_rate":0.01,"rho":0.0}]}""",
                            status = HttpStatusCode.OK,
                            headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                        )
                    }
                }
                "/api/health" -> respond(
                    content = RtrJson.encodeToString(
                        HealthResponse(status = "ok", defaultDate = today, live = LiveOverlay(matchedTrips = 100))
                    ),
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                )
                else -> respond("{}", HttpStatusCode.NotFound)
            }
        }

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fs = FakeFileSystem()
        val dir = "/rtr_epoch_test".toPath()
        fs.createDirectories(dir)
        val endpoint = MutableEndpointProvider("http://127.0.0.1:8084")
        val client = createRtrHttpClient(engine)
        val api = RtrApiClient(endpoint, client)
        val diag = RedactedDiagnosticLog()
        val liveSync = LiveSyncEngine(api, endpoint, scope, client, diag, coalesceMinMs = 0L, coalesceMaxMs = 0L)
        val prefs = UserPreferencesRepository(
            UserPreferencesRepository.createDataStore(
                fileSystem = fs,
                scope = scope,
                producePath = { dir / "prefs.preferences_pb" },
            ),
            isDebug = true,
        )
        val cache = OfflineSnapshotCache(dir / "cache", fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = api,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefs,
            offlineCache = cache,
            locationProvider = FakeLocationProvider(),
            diagnosticLog = diag,
            platformServices = TestPlatformServices(isDebug = true),
        )
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }

            val wm1 = de.rtr.mobile.domain.WorldEventSnapshot(
                bootId = "b1", ttGen = 1, overlayGen = 10, forecastGen = 1, berlinDate = today,
            )
            liveSync.applyWorldSnapshot(wm1, immediate = true)
            awaitCondition { controller.state.value.worldMeta?.bootId == "b1" }

            // 1. checkedOverlayGen must NOT regress downward when response overlay (5) lags worldMeta (10)
            controller.loadTrip("t1", today, force = true)
            awaitCondition { controller.state.value.tripCache.values.firstOrNull()?.data != null }
            assertEquals(10L, controller.state.value.tripCache.values.first().checkedOverlayGen)

            // 2. ttChanged with unchanged overlayGen MUST revalidate open TripTrajectory
            controller.openTripTrajectory(depId = null, tripId = "t1", date = today)
            nextTripResp = sampleTripResponse().copy(tripDataHash = "h2", generations = Generations(2, 10, 1))
            val beforeTtCall = tripCalls
            // Launch a slow pre-reboot call first, then verify bootChanged drops it!
            controller.loadTrip("t1", today, force = true)
            staleTripStarted.await()
            liveSync.applyWorldSnapshot(wm1.copy(bootId = "b2", ttGen = 2, overlayGen = 1), immediate = true)
            awaitCondition { controller.state.value.worldMeta?.bootId == "b2" && controller.state.value.tripCache.isEmpty() }
            // Release stale pre-reboot call -> must NOT resurrect tripCache!
            holdStaleTrip.complete(Unit)
            delay(60L)
            // After bootChanged triggered a fresh loadTrip on b2, wait for it and verify it has h2/b2 (not overwritten by stale).
            awaitCondition { controller.state.value.tripCache.values.firstOrNull()?.bootId == "b2" }
            assertTrue(tripCalls > beforeTtCall)

            // Verify ttChanged with unchanged overlayGen revalidates open TripTrajectory
            val callsBeforeTtBump = tripCalls
            liveSync.applyWorldSnapshot(wm1.copy(bootId = "b2", ttGen = 3, overlayGen = 1), immediate = true)
            awaitCondition { tripCalls > callsBeforeTtBump }

            // 3. onAppForegrounded on a future-date TripTrajectory skips RT catch-up
            controller.openTripTrajectory(depId = null, tripId = "t-future", date = tomorrow)
            awaitCondition { controller.state.value.tripCache["t-future|$tomorrow"]?.data != null }
            val callsBeforeFg = tripCalls
            controller.onAppForegrounded()
            delay(50L)
            assertEquals(callsBeforeFg, tripCalls)

            // 4. Stale slow silent loadHotspots must NOT overwrite newer loud loadHotspots response
            controller.loadHotspots(silent = true)
            slowHotspotStarted.await()
            controller.loadHotspots(silent = false)
            awaitCondition { controller.state.value.hotspots.rows.firstOrNull()?.stationKey == "new" }
            holdSlowHotspot.complete(Unit)
            delay(60L)
            assertEquals("new", controller.state.value.hotspots.rows.firstOrNull()?.stationKey)
            awaitCondition { !controller.state.value.hotspots.isRevalidating }
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun loadEarlierPrependsAtTopUnderSortBestAndSortTimeAndMultiTap() = runBlocking {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = true)
        val today = "2099-01-15"

        fun itin(
            id: String,
            depMin: Int,
            arrMin: Int,
            expArr: Double,
            cvarArr: Double,
            okProb: Double,
            transfers: Int = 1,
        ) = ResilientItinerary(
            id = id,
            depMin = depMin,
            scheduledArrMin = arrMin,
            scheduledDurationMin = (arrMin - depMin).toDouble(),
            effectiveArrMin = arrMin.toDouble(),
            effectiveDurationMin = (arrMin - depMin).toDouble(),
            transfers = transfers,
            metrics = McMetrics(
                hasForecast = true,
                expectedArrMin = expArr,
                cvar90ArrMin = cvarArr,
                expectedDurationMin = expArr - depMin,
                cvar90DurationMin = cvarArr - depMin,
                probNoMissedTransfer = okProb,
            ),
        )

        // Initial window: 12:00..15:00 (720..900)
        val curA = itin("cur_720", depMin = 720, arrMin = 840, expArr = 855.0, cvarArr = 880.0, okProb = 0.75)
        val curB = itin("cur_750", depMin = 750, arrMin = 840, expArr = 842.0, cvarArr = 850.0, okProb = 0.96, transfers = 0)
        // Earlier tap 1: 10:00..12:00 (600..720) — past / in-progress relative to nowMin=720
        val e1Late = itin("e1_660", depMin = 660, arrMin = 760, expArr = 762.0, cvarArr = 770.0, okProb = 0.90)
        val e1Early = itin("e1_600", depMin = 600, arrMin = 700, expArr = 702.0, cvarArr = 710.0, okProb = 0.88)
        // Earlier tap 2: 08:00..10:00 (480..600)
        val e2Mid = itin("e2_540", depMin = 540, arrMin = 630, expArr = 632.0, cvarArr = 640.0, okProb = 0.92)
        val e2First = itin("e2_480", depMin = 480, arrMin = 570, expArr = 572.0, cvarArr = 580.0, okProb = 0.85)
        // Later tap: 15:00+ (900+)
        val later1 = itin("later_960", depMin = 960, arrMin = 1050, expArr = 1052.0, cvarArr = 1060.0, okProb = 0.94, transfers = 0)

        fun resp(items: List<ResilientItinerary>) = RtrJson.encodeToString(
            RouteApiResponse(
                originName = "Mannheim Hbf",
                destName = "Stuttgart Hbf",
                date = today,
                itineraries = items,
                bestTradeoffId = items.firstOrNull()?.id,
                truncated = false,
                generations = Generations(1, 1, 1),
            )
        )

        val engine = MockEngine { request ->
            val jsonHeaders = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (request.url.encodedPath) {
                "/api/route" -> {
                    val minDep = request.url.parameters["min_dep"]
                    val maxDep = request.url.parameters["max_dep"]
                    val body = when {
                        minDep == "10:00" && maxDep == "12:00" -> resp(listOf(e1Late, e1Early))
                        minDep == "08:00" && maxDep == "10:00" -> resp(listOf(e2Mid, e2First))
                        minDep == "12:00" -> resp(listOf(curA, curB))
                        else -> resp(listOf(later1))
                    }
                    respond(body, HttpStatusCode.OK, jsonHeaders)
                }
                else -> respond("{}", HttpStatusCode.OK, jsonHeaders)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val id = ++dsCounter
        val ds = UserPreferencesRepository.createDataStore(
            fileSystem = fs,
            scope = scope,
            producePath = { "/test_prefs_$id.preferences_pb".toPath() },
        )
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache(baseDir = "/test_cache_$id".toPath(), fileSystem = fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = FakeLocationProvider(),
            diagnosticLog = diag,
            platformServices = TestPlatformServices(true),
        )
        try {
            controller.start()
            controller.updateSearch {
                it.copy(
                    from = "Mannheim Hbf",
                    to = "Stuttgart Hbf",
                    date = today,
                    time = "12:00",
                    winStart = 720,
                    winSpan = 180,
                    sort = SortMode.BEST,
                    fastest = false,
                )
            }
            awaitCondition { controller.state.value.planner.routeData?.itineraries?.size == 2 }
            assertNull(controller.state.value.planner.earlierPrependedCutoffMin)

            // Simulate nowMin = 720 so all earlier rows (dep < 720) are past or in-progress.
            val nowMin = 720
            val isPast: (ResilientItinerary) -> Boolean = { it.scheduledArrMin < nowMin }
            val isInProgress: (ResilientItinerary) -> Boolean = { it.scheduledArrMin >= nowMin && it.depMin < nowMin - 1 }
            val noDeadline: (ResilientItinerary) -> Boolean = { false }

            val initial = PlannerDomain.orderPlannerItineraries(
                shown = controller.state.value.planner.routeData!!.itineraries,
                sortMode = SortMode.BEST,
                dlCutoffMin = null,
                winRank = null,
                isPast = isPast,
                isInProgress = isInProgress,
                isPastDeadline = noDeadline,
            )
            val frozenBefore = initial.nextFrozenIds

            // Tap 1: loadEarlier (10:00..12:00)
            controller.loadEarlier()
            awaitCondition { controller.state.value.planner.earlierPrependedCutoffMin == 720 }
            val afterTap1 = controller.state.value.planner
            assertEquals(600, afterTap1.search.winStart)
            assertEquals(300, afterTap1.search.winSpan)
            assertEquals(720, afterTap1.earlierPrependedCutoffMin)

            // Unscrolled sort=best: past/in-progress earlier rows MUST appear at TOP in chronological order
            val orderedUnscrolled = PlannerDomain.orderPlannerItineraries(
                shown = afterTap1.routeData!!.itineraries,
                sortMode = SortMode.BEST,
                dlCutoffMin = null,
                winRank = null,
                isPast = isPast,
                isInProgress = isInProgress,
                isPastDeadline = noDeadline,
                earlierPrependedCutoffMin = afterTap1.earlierPrependedCutoffMin,
                isScrolled = false,
                frozenIds = emptyList(),
            )
            assertEquals(
                listOf("e1_600", "e1_660"),
                orderedUnscrolled.ordered.take(2).map { it.id },
            )

            // Scrolled sort=best (freeze active): earlier rows MUST STILL prepend at TOP and keep frozen main order
            val orderedScrolled = PlannerDomain.orderPlannerItineraries(
                shown = afterTap1.routeData!!.itineraries,
                sortMode = SortMode.BEST,
                dlCutoffMin = null,
                winRank = null,
                isPast = isPast,
                isInProgress = isInProgress,
                isPastDeadline = noDeadline,
                earlierPrependedCutoffMin = afterTap1.earlierPrependedCutoffMin,
                isScrolled = true,
                frozenIds = frozenBefore,
            )
            assertEquals(
                listOf("e1_600", "e1_660") + frozenBefore,
                orderedScrolled.ordered.map { it.id },
            )
            assertFalse(orderedScrolled.rankingsPendingResort)

            // Tap 2: loadEarlier (08:00..10:00) — stacks chronologically above tap 1
            controller.loadEarlier()
            awaitCondition { controller.state.value.planner.search.winStart == 480 }
            val afterTap2 = controller.state.value.planner
            assertEquals(720, afterTap2.earlierPrependedCutoffMin)
            val orderedTap2 = PlannerDomain.orderPlannerItineraries(
                shown = afterTap2.routeData!!.itineraries,
                sortMode = SortMode.BEST,
                dlCutoffMin = null,
                winRank = null,
                isPast = isPast,
                isInProgress = isInProgress,
                isPastDeadline = noDeadline,
                earlierPrependedCutoffMin = afterTap2.earlierPrependedCutoffMin,
                isScrolled = true,
                frozenIds = orderedScrolled.nextFrozenIds,
            )
            assertEquals(
                listOf("e2_480", "e2_540", "e1_600", "e1_660") + frozenBefore,
                orderedTap2.ordered.map { it.id },
            )

            // sort=time: chronological order puts earlier rows at the top as well
            val orderedTime = PlannerDomain.orderPlannerItineraries(
                shown = afterTap2.routeData!!.itineraries,
                sortMode = SortMode.TIME,
                dlCutoffMin = null,
                winRank = null,
                isPast = isPast,
                isInProgress = isInProgress,
                isPastDeadline = noDeadline,
                earlierPrependedCutoffMin = afterTap2.earlierPrependedCutoffMin,
            )
            assertEquals(
                listOf("e2_480", "e2_540", "e1_600", "e1_660", "cur_720", "cur_750"),
                orderedTime.ordered.map { it.id },
            )

            // Arrive-by invariant: on-time rows remain before late rows even if earlierPrependedCutoffMin is set
            val isLate: (ResilientItinerary) -> Boolean = { it.scheduledArrMin > 700 }
            val orderedArr = PlannerDomain.orderPlannerItineraries(
                shown = afterTap2.routeData!!.itineraries,
                sortMode = SortMode.TIME,
                dlCutoffMin = 700,
                winRank = null,
                isPast = isPast,
                isInProgress = isInProgress,
                isPastDeadline = isLate,
                earlierPrependedCutoffMin = afterTap2.earlierPrependedCutoffMin,
                isArriveBy = true,
            )
            assertEquals(
                listOf("e2_480", "e2_540", "e1_600"),
                orderedArr.ordered.take(3).map { it.id },
            )

            // Silent live update preserves earlierPrependedCutoffMin
            controller.fetchRoutes(silent = true, carryOver = true)
            awaitCondition { !controller.state.value.planner.isRevalidating }
            assertEquals(720, controller.state.value.planner.earlierPrependedCutoffMin)

            // loadLater keeps earlierPrependedCutoffMin and appends later row to main pool (not top)
            controller.loadLater()
            awaitCondition { controller.state.value.planner.routeData!!.itineraries.any { it.id == "later_960" } }
            val afterLater = controller.state.value.planner
            assertEquals(720, afterLater.earlierPrependedCutoffMin)
            val orderedAfterLater = PlannerDomain.orderPlannerItineraries(
                shown = afterLater.routeData!!.itineraries,
                sortMode = SortMode.BEST,
                dlCutoffMin = null,
                winRank = null,
                isPast = isPast,
                isInProgress = isInProgress,
                isPastDeadline = noDeadline,
                earlierPrependedCutoffMin = afterLater.earlierPrependedCutoffMin,
                isScrolled = true,
                frozenIds = orderedTap2.nextFrozenIds,
            )
            assertEquals(
                listOf("e2_480", "e2_540", "e1_600", "e1_660") + frozenBefore + "later_960",
                orderedAfterLater.ordered.map { it.id },
            )

            // Resort (clearEarlierPrepend) restores full compareItinerariesByBest ordering (past rows drop after upcoming)
            controller.clearEarlierPrepend()
            assertNull(controller.state.value.planner.earlierPrependedCutoffMin)
            val afterResort = PlannerDomain.orderPlannerItineraries(
                shown = afterLater.routeData!!.itineraries,
                sortMode = SortMode.BEST,
                dlCutoffMin = null,
                winRank = null,
                isPast = isPast,
                isInProgress = isInProgress,
                isPastDeadline = noDeadline,
                earlierPrependedCutoffMin = null,
                isScrolled = false,
                frozenIds = emptyList(),
            )
            assertTrue(afterResort.ordered.first().depMin >= nowMin)

            // Re-load earlier, then toggling sort mode clears earlierPrependedCutoffMin
            controller.updateSearch { it.copy(winStart = 720, winSpan = 180) }
            controller.loadEarlier()
            awaitCondition { controller.state.value.planner.earlierPrependedCutoffMin == 720 }
            controller.updateSearch { it.copy(sort = SortMode.TIME) }
            assertNull(controller.state.value.planner.earlierPrependedCutoffMin)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun loadEarlierEmptyWindowStepsBackWithoutSkippingUnfetchedGap() = runBlocking {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = true)
        val today = BerlinClock.berlinTodayISO()
        val requestedRanges = mutableListOf<Pair<String?, String?>>()

        val cur = ResilientItinerary(
            id = "cur_1080",
            depMin = 1080,
            scheduledArrMin = 1140,
            scheduledDurationMin = 60.0,
            effectiveArrMin = 1140.0,
            effectiveDurationMin = 60.0,
            transfers = 0,
            metrics = McMetrics(hasForecast = true, expectedArrMin = 1140.0, expectedDurationMin = 60.0),
        )
        fun resp(items: List<ResilientItinerary>) = RtrJson.encodeToString(
            RouteApiResponse(
                originName = "Mannheim Hbf",
                destName = "Stuttgart Hbf",
                date = today,
                itineraries = items,
                truncated = false,
                generations = Generations(1, 1, 1),
            )
        )
        val engine = MockEngine { request ->
            val jsonHeaders = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (request.url.encodedPath) {
                "/api/route" -> {
                    val minDep = request.url.parameters["min_dep"]
                    val maxDep = request.url.parameters["max_dep"]
                    requestedRanges.add(minDep to maxDep)
                    val body = if (minDep == "18:00") resp(listOf(cur)) else resp(emptyList())
                    respond(body, HttpStatusCode.OK, jsonHeaders)
                }
                else -> respond("{}", HttpStatusCode.OK, jsonHeaders)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val id = ++dsCounter
        val ds = UserPreferencesRepository.createDataStore(
            fileSystem = fs,
            scope = scope,
            producePath = { "/test_prefs_$id.preferences_pb".toPath() },
        )
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache(baseDir = "/test_cache_$id".toPath(), fileSystem = fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = FakeLocationProvider(),
            diagnosticLog = diag,
            platformServices = TestPlatformServices(true),
        )
        try {
            controller.start()
            controller.updateSearch {
                it.copy(from = "Mannheim Hbf", to = "Stuttgart Hbf", time = "18:00", winStart = 1080, winSpan = 180)
            }
            awaitCondition { controller.state.value.planner.routeData?.itineraries?.size == 1 }
            requestedRanges.clear()

            controller.loadEarlier()
            awaitCondition { controller.state.value.planner.pagerBusy == null && requestedRanges.size == 4 }
            // 4 steps back from 18:00 (1080): 16:00..18:00, 14:00..16:00, 12:00..14:00, 10:00..12:00
            assertEquals(
                listOf<Pair<String?, String?>>("16:00" to "18:00", "14:00" to "16:00", "12:00" to "14:00", "10:00" to "12:00"),
                requestedRanges,
            )
            // Must NOT decrement loadedMinDepMin past 10:00 (600) to an unfetched 08:00 (480)!
            assertEquals(600, controller.state.value.planner.loadedMinDepMin)
            assertNull(controller.state.value.planner.earlierPrependedCutoffMin)
        } finally {
            scope.cancel()
        }
    }
}
