package de.rtr.mobile

import androidx.compose.foundation.layout.width
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import de.rtr.mobile.data.OfflineSnapshotCache
import de.rtr.mobile.data.UserPreferencesRepository
import de.rtr.mobile.domain.ArrivalDensity
import de.rtr.mobile.domain.ArrivalPeak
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
import de.rtr.mobile.domain.LiveSourceFreshness
import de.rtr.mobile.domain.LiveSourcesMap
import de.rtr.mobile.domain.McMetrics
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.ReadyzResponse
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.TicketMode
import de.rtr.mobile.domain.TransferNode
import de.rtr.mobile.domain.TripStopInfo
import de.rtr.mobile.domain.TripTrajectoryResponse
import de.rtr.mobile.location.GeoMath
import de.rtr.mobile.location.GermanRailTraceSimulator
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.LocationProvider
import de.rtr.mobile.location.LocationRequestConfig
import de.rtr.mobile.location.TransferRiskAlert
import de.rtr.mobile.network.LiveSyncEngine
import de.rtr.mobile.network.MutableEndpointProvider
import de.rtr.mobile.network.RedactedDiagnosticLog
import de.rtr.mobile.network.RtrApiClient
import de.rtr.mobile.network.RtrJson
import de.rtr.mobile.network.createRtrHttpClient
import de.rtr.mobile.ui.RtrRootApp
import de.rtr.mobile.ui.state.LocationPermissionStatus
import de.rtr.mobile.ui.state.PlatformServices
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrTab
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.serialization.encodeToString
import okio.Path.Companion.toPath
import okio.fakefilesystem.FakeFileSystem
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

private class UiTestLocationProvider : LocationProvider {
    private val _fixes = MutableSharedFlow<LocationFix>(extraBufferCapacity = 16)
    var lastFix: LocationFix? = null

    fun emit(fix: LocationFix) {
        lastFix = fix
        _fixes.tryEmit(fix)
    }

    override fun observeFixes(config: LocationRequestConfig): Flow<LocationFix> = _fixes.asSharedFlow()
    override suspend fun getLastKnownFix(allowMock: Boolean): LocationFix? = lastFix
}

private class UiTestPlatformServices(
    override val isDebug: Boolean = true,
) : PlatformServices {
    var syncedCorridors: List<SavedCorridor> = emptyList()
    override fun hasLocationPermission(): LocationPermissionStatus = LocationPermissionStatus.GRANTED_FINE
    override suspend fun requestLocationPermission(requireFine: Boolean): LocationPermissionStatus = LocationPermissionStatus.GRANTED_FINE
    override suspend fun requestNotificationPermissionIfNeeded(): Boolean = true
    override fun startTripTrackingService(routeTitle: String, nextStopSummary: String): Boolean = true
    override fun updateTripTrackingNotification(routeTitle: String, nextStopSummary: String) {}
    override fun stopTripTrackingService() {}
    override fun notifyTransferAlert(alert: TransferRiskAlert) {}
    override fun triggerHapticClick() {}
    override fun openExternalUrl(url: String) {}
    override fun syncDynamicShortcuts(corridors: List<SavedCorridor>, hasActivePinnedTrip: Boolean) {
        syncedCorridors = corridors
    }
}

@RunWith(AndroidJUnit4::class)
class RtrComposeUiTest {

    @get:Rule
    val composeRule = createComposeRule()

    private companion object {
        val dsCounter = java.util.concurrent.atomic.AtomicInteger(0)
    }

    private fun scrollLazyToText(text: String, substring: Boolean = false) {
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText(text, substring = substring))
        composeRule.waitForIdle()
    }

    private fun buildTestController(
        isDebug: Boolean = true,
        locProvider: UiTestLocationProvider = UiTestLocationProvider(),
        platform: UiTestPlatformServices = UiTestPlatformServices(isDebug),
        baseDepMin: Int = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 15,
        extraDelayMin: Int = 0,
    ): RtrAppController {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = isDebug)

        val nowSec = BerlinClock.nowMs() / 1000L
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(nowSec)
        val itin = ResilientItinerary(
            id = "dep-ui-1",
            depMin = baseDepMin,
            scheduledArrMin = baseDepMin + 90,
            effectiveArrMin = if (extraDelayMin > 0) (baseDepMin + 90 + extraDelayMin).toDouble() else null,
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
                    depMin = baseDepMin,
                    arrMin = baseDepMin + 25,
                    depTrack = "4",
                    depTrackChanged = true,
                    arrTrack = "2",
                    expectedArrDelayMin = 4.0,
                    arrDelayPmf = listOf(0.50, 0.15, 0.10, 0.08, 0.06, 0.04, 0.03, 0.02, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0),
                    boardingSuggestion = BoardingPositionSuggestion(
                        bucket = BoardingBucket.FRONT,
                        sectorRange = "A–B",
                        coachRange = "11–12",
                        estimatedSavingsM = 90,
                        estimatedSavingsSec = 65,
                        tier = BoardingTier.TIER_B,
                        confidence = 0.86,
                        rationale = "Front coaches exit directly to Vaihingen underpass.",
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
                    depMin = baseDepMin + 35,
                    arrMin = baseDepMin + 90,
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
                    walkMinBound = 4,
                    walkMaxBound = 7,
                    catchProb = 0.89,
                    guidedCatchProb = 0.94,
                    isTier1Systemanschluss = true,
                    likelyHoldMaxMin = 5,
                    platformWalkLabel = "2 min via underpass",
                    fallbacks = listOf(
                        FallbackOption(
                            nextTripId = "t_fb",
                            nextRouteShort = "RE 1",
                            nextDepMin = baseDepMin + 65,
                            expectedFinalArrMin = (baseDepMin + 120).toDouble(),
                            scheduledFinalArrMin = baseDepMin + 120,
                            triggerProb = 0.11,
                            jointProb = 0.11,
                            minTriggerDelayMin = 6,
                            maxTriggerDelayMin = 35,
                            missedRouteShort = "RE 1",
                            missedDepMin = baseDepMin + 35,
                            fallbackLegs = listOf(
                                FallbackLeg(
                                    tripId = "t_fb",
                                    fromId = "s_vai",
                                    toId = "s_st",
                                    routeShort = "RE 1",
                                    fromName = "Vaihingen (Enz)",
                                    toName = "Stuttgart Hbf",
                                    depMin = baseDepMin + 65,
                                    arrMin = baseDepMin + 120,
                                )
                            ),
                        )
                    ),
                )
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 93.0,
                expectedArrMin = (baseDepMin + 93).toDouble(),
                p10DurationMin = 89.0,
                p90DurationMin = 105.0,
                p90ArrMin = (baseDepMin + 105).toDouble(),
                cvar90DurationMin = 112.0,
                cvar90ArrMin = (baseDepMin + 112).toDouble(),
                probOnTime15m = 0.89,
                probNoMissedTransfer = 0.89,
                probZugbindungLifted20m = 0.12,
                probFahrgastrechte60m = 0.02,
                isParetoOptimal = true,
                arrivalPeaks = listOf(
                    ArrivalPeak(arrMin = (baseDepMin + 90).toDouble(), durMin = 90.0, prob = 0.89, isPlanA = true),
                    ArrivalPeak(arrMin = (baseDepMin + 120).toDouble(), durMin = 120.0, prob = 0.11, isPlanA = false),
                ),
                arrivalDensity = ArrivalDensity(
                    startMin = (baseDepMin + 85).toDouble(),
                    stepMin = 2.0,
                    bins = listOf(0.05, 0.25, 0.45, 0.14, 0.0, 0.0, 0.02, 0.06, 0.03),
                ),
            ),
            forecastStatus = ForecastStatus.FULL,
        )
        val liveOverlay = LiveOverlay(
            matchedTrips = 5000,
            delayedTrips = 420,
            lastRefreshSource = "live:openboards+siri+gtfs-rt",
        )
        val routeJson = RtrJson.encodeToString(
            RouteApiResponse(
                originName = "Mannheim Hbf",
                destName = "Stuttgart Hbf",
                date = BerlinClock.berlinTodayISO(),
                itineraries = listOf(itin),
                bestTradeoffId = "dep-ui-1",
                fastestExpectedDurationMin = 93.0,
                generations = Generations(1, 10, 5),
                live = liveOverlay,
            )
        )
        val tripJson = RtrJson.encodeToString(
            TripTrajectoryResponse(
                tripId = "t1",
                routeShort = "ICE 1007",
                trainCat = "ICE",
                originName = "Mannheim Hbf",
                terminusName = "Stuttgart Hbf",
                totalStops = stops.size,
                stops = stops,
            )
        )
        val bottlenecksJson = """{"generations":{"timetable":1,"overlay":1,"forecast":1},"min_events_used":100,"rows":[{"station_key":"e1:1ok1","name":"München Hbf","n_events":250,"avg_delay":2.1,"avg_added_delay":0.75,"p_gt5":0.10,"p_gt15":0.04,"cancel_rate":0.01,"rho":0.0}]}"""
        val healthJson = RtrJson.encodeToString(
            HealthResponse(
                status = "ok",
                defaultDate = "2026-12-25",
                buildSha = "sha21d",
                ready = true,
                sources = LiveSourcesMap(
                    gtfsRt = LiveSourceFreshness(fresh = true, ts = nowSec - 10, matchedTrips = 4000),
                    openboards = LiveSourceFreshness(fresh = true, ts = nowSec - 20, matchedTrips = 1000),
                ),
                live = liveOverlay,
            )
        )
        val readyzJson = RtrJson.encodeToString(ReadyzResponse(ready = true, timetableLoaded = true))
        val nearbyJson = RtrJson.encodeToString(
            listOf(
                NearbyStationItem("e1:4030", "4030", "Berlin Hbf", 52.525589, 13.369548, 120.0, 5558)
            )
        )
        val depJson = RtrJson.encodeToString(
            DeparturesResponse(
                stationId = "e1:4030",
                stationName = "Berlin Hbf",
                lat = 52.525589,
                lon = 13.369548,
                fromTs = nowSec - 300L,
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
                        depSched = nowSec - 120L,
                        depRt = nowSec - 120L,
                        depDelayMin = 0.0,
                        track = "4",
                        nextStopId = "3o5r",
                        nextStopName = "Berlin Südkreuz",
                        nextStopLat = 52.4750,
                        nextStopLon = 13.3653,
                        nextArrSched = nowSec + 120L,
                    )
                ),
            )
        )
        val stationsJson = RtrJson.encodeToString(
            listOf(StationSearchItem(id = "e1:4030", name = "Berlin Hbf", dailyDepartures = 5558))
        )

        val engine = MockEngine { req ->
            val path = req.url.encodedPath
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (path) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                "/api/trip" -> respond(tripJson, HttpStatusCode.OK, hdr)
                "/api/bottlenecks" -> respond(bottlenecksJson, HttpStatusCode.OK, hdr)
                "/api/health" -> respond(healthJson, HttpStatusCode.OK, hdr)
                "/readyz" -> respond(readyzJson, HttpStatusCode.OK, hdr)
                "/api/stations/nearby" -> respond(nearbyJson, HttpStatusCode.OK, hdr)
                "/api/departures" -> respond(depJson, HttpStatusCode.OK, hdr)
                "/api/stations" -> respond(stationsJson, HttpStatusCode.OK, hdr)
                else -> respond("{}", HttpStatusCode.NotFound, hdr)
            }
        }

        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val dsId = dsCounter.incrementAndGet()
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/ui_test_$dsId.preferences_pb".toPath() }
        val prefsRepo = UserPreferencesRepository(ds, isDebug = isDebug)
        val cache = OfflineSnapshotCache("/ui_cache_$dsId".toPath(), fs)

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
        controller.start()
        return controller
    }

    @Test
    fun allFourScreensAndSettingsAndModeBAt145xFontScale() {
        val loc = UiTestLocationProvider()
        val baseDepMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 15
        val windowLabel = "${BerlinClock.fmtTime(baseDepMin)} – ${BerlinClock.fmtTime(baseDepMin + 90)}"
        val controller = buildTestController(isDebug = true, locProvider = loc, baseDepMin = baseDepMin)

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(
                LocalDensity provides Density(density = baseDensity.density, fontScale = 1.45f)
            ) {
                RtrRootApp(controller = controller, reducedMotion = true)
            }
        }

        // 1. Planner screen + 24h chart + Live diagnostics popover
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText(windowLabel).fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText(windowLabel).assertIsDisplayed()
        // Rule: ZERO `Gl.` platform pills in Planner list view
        composeRule.onAllNodesWithText("Gl.", substring = true).assertCountEquals(0)
        composeRule.onNodeWithText("24h chart").performClick()
        composeRule.onNodeWithText("24h reliability profile").assertIsDisplayed()

        // TalkBack semantics check on LiveStatusPill
        composeRule.onNodeWithContentDescription("Live feed status: 420 delayed").assertIsDisplayed()

        // 2. Navigate to Connection Detail
        scrollLazyToText(windowLabel)
        composeRule.onNodeWithText(windowLabel).performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Track this trip").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Track this trip").assertIsDisplayed()
        // Detail View keeps BOTH dep and arr `Gl.` platform pills
        scrollLazyToText("Gl. 4 ⇄")
        composeRule.onNodeWithText("Gl. 4 ⇄").assertIsDisplayed()
        scrollLazyToText("Gl. 2")
        composeRule.onNodeWithText("Gl. 2").assertIsDisplayed()
        // Comfortable transfer (89%): collapsed list hides boarding badge pill by default
        composeRule.onAllNodesWithText("Board front").assertCountEquals(0)
        // 1 tap on leg row expands boarding details + stops + Full trip
        composeRule.onNodeWithText("ICE 1007").performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("90m closer to underpass", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Board front · 90m closer to underpass (~1 min)").assertIsDisplayed()
        composeRule.onNodeWithText("Full trip").assertIsDisplayed()
        // 1 tap on transfer band expands Systemanschluss, walk stepper, and Plan B recovery
        scrollLazyToText("10m at Vaihingen", substring = true)
        composeRule.onNodeWithText("10m at Vaihingen", substring = true).performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Systemanschluss").fetchSemanticsNodes().isNotEmpty()
        }
        scrollLazyToText("Systemanschluss")
        composeRule.onNodeWithText("Systemanschluss").assertIsDisplayed()
        scrollLazyToText("Plan B recovery")
        composeRule.onNodeWithText("Plan B recovery").assertIsDisplayed()
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(
            androidx.compose.ui.test.hasContentDescription("Decrease walk time at Vaihingen (Enz)")
        )
        composeRule.onNodeWithContentDescription("Decrease walk time at Vaihingen (Enz)").assertIsDisplayed()
        composeRule.onNodeWithContentDescription("Increase walk time at Vaihingen (Enz)").assertIsDisplayed()
        scrollLazyToText("Fallback scenarios")
        composeRule.onNodeWithText("Fallback scenarios").assertIsDisplayed()
        scrollLazyToText("Probability analysis")
        composeRule.onNodeWithText("Probability analysis").assertIsDisplayed()

        // 3. Start GPS tracking & open Trip Trajectory
        scrollLazyToText("Track this trip")
        composeRule.onNodeWithText("Track this trip").performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Live GPS Trip Overlay").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Live GPS Trip Overlay").assertIsDisplayed()
        composeRule.onNodeWithText("Wrong train? Identify my train").assertIsDisplayed()

        // Feed a real GPS fix along Mannheim -> Vaihingen
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops()
        val trace = GermanRailTraceSimulator.generateCorridorTrace(stops, BerlinClock.nowMs() - 20_000L, stepMs = 5_000L)
        loc.emit(trace[2])
        composeRule.waitForIdle()
        composeRule.onNodeWithText("GPS + Live").assertIsDisplayed()

        // 4. Open Mode B sheet & test candidate identification + single-close icon invariant
        val nowMs = BerlinClock.nowMs()
        val bearing = GeoMath.initialBearingDeg(52.525589, 13.369548, 52.4750, 13.3653)
        controller.openModeBSheet(autoIdentify = false)
        controller.runModeBIdentification(
            listOf(
                LocationFix(52.5150, 13.3687, 10.0, speedMps = 25.0, bearingDeg = bearing, timestampMs = nowMs - 10_000L, isMock = true),
                LocationFix(52.5000, 13.3674, 10.0, speedMps = 26.0, bearingDeg = bearing, timestampMs = nowMs, isMock = true),
            )
        )
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Which train am I on?").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Which train am I on?").assertIsDisplayed()
        composeRule.onAllNodesWithText("Cancel").assertCountEquals(0)
        composeRule.onAllNodesWithText("Close").assertCountEquals(0)
        composeRule.onNodeWithContentDescription("Close").assertIsDisplayed()
        composeRule.onNodeWithText("Pin & track this train").assertIsDisplayed()
        controller.closeModeBSheet()

        // 5. Navigate back to Planner -> Hotspots tab (verify umlaut search & NO rho displayed)
        controller.selectTab(RtrTab.HOTSPOTS)
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("München Hbf").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("München Hbf").assertIsDisplayed()
        assertTrue(composeRule.onAllNodesWithText("rho", substring = true, ignoreCase = true).fetchSemanticsNodes().isEmpty())

        composeRule.onNodeWithText("Filter stations…").performTextInput("munchen")
        composeRule.onNodeWithText("München Hbf").assertIsDisplayed()

        // 6. Navigate to Settings & verify disclaimer + OpenBoards WBT notice
        controller.selectTab(RtrTab.SETTINGS)
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Settings, Privacy & Licenses").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Settings, Privacy & Licenses").assertIsDisplayed()
        scrollLazyToText("Non-Affiliation Notice")
        composeRule.onNodeWithText("Non-Affiliation Notice").assertIsDisplayed()
        scrollLazyToText("open-boards/v1", substring = true)
        composeRule.onAllNodesWithText("open-boards/v1", substring = true).onFirst().assertIsDisplayed()
    }

    @Test
    fun releaseSettingsRejectsCleartextHttpInline() {
        val controller = buildTestController(isDebug = false)
        composeRule.setContent {
            RtrRootApp(controller = controller, reducedMotion = true)
        }
        controller.selectTab(RtrTab.SETTINGS)
        composeRule.waitForIdle()
        controller.saveEndpointUrl("http://100.83.241.12:8084")
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Release builds require HTTPS", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Release builds require HTTPS", substring = true).assertIsDisplayed()
    }

    @Test
    fun m4bRecoveryAndSavedCorridorsAt145xFontScale() {
        val platform = UiTestPlatformServices(isDebug = true)
        val baseDepMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 15
        val windowLabel = "${BerlinClock.fmtTime(baseDepMin)} – ${BerlinClock.fmtTime(baseDepMin + 90)}"
        val controller = buildTestController(
            isDebug = true,
            platform = platform,
            baseDepMin = baseDepMin,
            extraDelayMin = 65,
        )

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(
                LocalDensity provides Density(density = baseDensity.density, fontScale = 1.45f)
            ) {
                RtrRootApp(controller = controller, reducedMotion = true)
            }
        }

        // 1. S2-01: Wait for itinerary -> Save commute corridor -> Verify shortcut sync + Reverse toggle
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText(windowLabel).fetchSemanticsNodes().isNotEmpty()
        }
        controller.updateSearch {
            it.copy(from = "Mannheim Hbf", to = "Stuttgart Hbf", mode = TicketMode.SPARPREIS)
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Save commute").performClick()
        composeRule.onNodeWithText("Corridor label").performTextClearance()
        composeRule.onNodeWithText("Corridor label").performTextInput("Home ↔ Work")
        composeRule.onNodeWithText("Save").performClick()

        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Home ↔ Work").fetchSemanticsNodes().isNotEmpty() &&
                platform.syncedCorridors.any { it.label == "Home ↔ Work" }
        }
        composeRule.onNodeWithText("Home ↔ Work").performScrollTo().assertIsDisplayed()

        composeRule.onNodeWithText("⇄ Reverse").performScrollTo().performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            controller.state.value.planner.search.from == "Stuttgart Hbf"
        }

        // 2. Open Connection Detail & expand transfer band -> verify Plan B recovery anti-collapse + Recovery Sheet
        scrollLazyToText(windowLabel)
        composeRule.onNodeWithText(windowLabel).performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("10m at Vaihingen", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        scrollLazyToText("10m at Vaihingen", substring = true)
        composeRule.onNodeWithText("10m at Vaihingen", substring = true).performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Plan B recovery").fetchSemanticsNodes().isNotEmpty()
        }
        scrollLazyToText("Plan B recovery")
        val planBBounds = composeRule.onNodeWithText("Plan B recovery").fetchSemanticsNode().boundsInRoot
        assertTrue(
            "Plan B recovery button must not collapse vertically (got ${planBBounds.width}x${planBBounds.height})",
            planBBounds.width > planBBounds.height
        )
        composeRule.onNodeWithText("Plan B recovery").performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Transfer Recovery").fetchSemanticsNodes().isNotEmpty() &&
                composeRule.onAllNodesWithText("Server Plan B").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Server Plan B").assertIsDisplayed()
        // Unrelated live station departures must never appear inside Transfer Recovery
        assertTrue(composeRule.onAllNodesWithText("Live board").fetchSemanticsNodes().isEmpty())
        composeRule.onAllNodesWithText("Inspect stops").onFirst().performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Missed / Reroute").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Missed / Reroute").assertIsDisplayed()

        // 3. Verify Settings controls do not collapse vertically at 1.45x font scale
        controller.selectTab(RtrTab.SETTINGS)
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Test connection").fetchSemanticsNodes().isNotEmpty()
        }
        val testConnBounds = composeRule.onNodeWithText("Test connection").fetchSemanticsNode().boundsInRoot
        assertTrue(
            "Test connection button must not collapse vertically (got ${testConnBounds.width}x${testConnBounds.height})",
            testConnBounds.width > testConnBounds.height
        )
        scrollLazyToText("Normal")
        val normalBounds = composeRule.onNodeWithText("Normal").fetchSemanticsNode().boundsInRoot
        assertTrue(
            "Normal walk pace chip must not wrap vertically (got ${normalBounds.width}x${normalBounds.height})",
            normalBounds.width > normalBounds.height
        )
    }

    @Test
    fun condensedSameDepartureAlternativesExpandTapAndNoClippingAt145xFontScale() {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = true)
        val loc = UiTestLocationProvider()
        val platform = UiTestPlatformServices(isDebug = true)
        val baseDepMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 15
        val fastArrMin = baseDepMin + 90
        val safeArrMin = baseDepMin + 115
        val overtakenArrMin = baseDepMin + 125

        val fastItin = ResilientItinerary(
            id = "dep-fast",
            depMin = baseDepMin,
            scheduledArrMin = fastArrMin,
            scheduledDurationMin = 90.0,
            effectiveArrMin = fastArrMin.toDouble(),
            effectiveDurationMin = 90.0,
            transfers = 2,
            legs = listOf(
                LegInfo(
                    tripId = "t_mex",
                    routeShort = "MEX 14",
                    trainCat = "MEX",
                    fromId = "s_bon",
                    fromName = "Bondorf",
                    toId = "s_st",
                    toName = "Stuttgart Hbf",
                    depMin = baseDepMin,
                    arrMin = baseDepMin + 35,
                    depTrack = "1",
                    arrTrack = "9",
                ),
                LegInfo(
                    tripId = "t_ice596",
                    routeShort = "ICE 596",
                    trainCat = "ICE",
                    fromId = "s_st",
                    fromName = "Stuttgart Hbf",
                    toId = "s_ma",
                    toName = "Mannheim Hbf",
                    depMin = baseDepMin + 42,
                    arrMin = baseDepMin + 75,
                    depTrack = "5",
                    arrTrack = "3",
                ),
                LegInfo(
                    tripId = "t_s3",
                    routeShort = "S3",
                    trainCat = "S",
                    fromId = "s_ma",
                    fromName = "Mannheim Hbf",
                    toId = "s_sch",
                    toName = "Schifferstadt",
                    depMin = baseDepMin + 80,
                    arrMin = fastArrMin,
                    depTrack = "4",
                    arrTrack = "2",
                ),
            ),
            transferNodes = listOf(
                TransferNode(
                    stationId = "s_st",
                    stationName = "Stuttgart Hbf",
                    scheduledBufferMin = 7,
                    effectiveBufferMin = 7,
                    minTransferMin = 5,
                    catchProb = 0.72,
                ),
                TransferNode(
                    stationId = "s_ma",
                    stationName = "Mannheim Hbf",
                    scheduledBufferMin = 5,
                    effectiveBufferMin = 5,
                    minTransferMin = 4,
                    catchProb = 0.86,
                ),
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 99.0,
                expectedArrMin = (baseDepMin + 99).toDouble(),
                cvar90DurationMin = 126.0,
                cvar90ArrMin = (baseDepMin + 126).toDouble(),
                probNoMissedTransfer = 0.62,
                isParetoOptimal = true,
            ),
            forecastStatus = ForecastStatus.FULL,
        )
        val safeItin = fastItin.copy(
            id = "dep-safe",
            scheduledArrMin = safeArrMin,
            scheduledDurationMin = 115.0,
            effectiveArrMin = safeArrMin.toDouble(),
            effectiveDurationMin = 115.0,
            legs = listOf(
                fastItin.legs[0],
                fastItin.legs[1].copy(
                    tripId = "t_ice218",
                    routeShort = "ICE 218",
                    depMin = baseDepMin + 60,
                    arrMin = baseDepMin + 95,
                    depTrack = "7",
                    arrTrack = "4",
                ),
                fastItin.legs[2].copy(
                    tripId = "t_s1",
                    routeShort = "S1",
                    depMin = baseDepMin + 102,
                    arrMin = safeArrMin,
                ),
            ),
            transferNodes = listOf(
                TransferNode(
                    stationId = "s_st",
                    stationName = "Stuttgart Hbf",
                    scheduledBufferMin = 25,
                    effectiveBufferMin = 25,
                    minTransferMin = 5,
                    catchProb = 0.99,
                ),
                TransferNode(
                    stationId = "s_ma",
                    stationName = "Mannheim Hbf",
                    scheduledBufferMin = 7,
                    effectiveBufferMin = 7,
                    minTransferMin = 4,
                    catchProb = 0.99,
                ),
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 118.0,
                expectedArrMin = (baseDepMin + 118).toDouble(),
                cvar90DurationMin = 130.0,
                cvar90ArrMin = (baseDepMin + 130).toDouble(),
                probNoMissedTransfer = 0.98,
                isParetoOptimal = true,
            ),
        )
        val overtakenItin = fastItin.copy(
            id = "dep-overtaken",
            scheduledArrMin = overtakenArrMin,
            scheduledDurationMin = 125.0,
            effectiveArrMin = overtakenArrMin.toDouble(),
            effectiveDurationMin = 125.0,
            transfers = 3,
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 126.0,
                expectedArrMin = (baseDepMin + 126).toDouble(),
                cvar90DurationMin = 148.0,
                cvar90ArrMin = (baseDepMin + 148).toDouble(),
                probNoMissedTransfer = 0.70,
                isParetoOptimal = false,
            ),
        )
        val routeJson = RtrJson.encodeToString(
            RouteApiResponse(
                originName = "Bondorf",
                destName = "Schifferstadt",
                date = BerlinClock.berlinTodayISO(),
                itineraries = listOf(fastItin, safeItin, overtakenItin),
                bestTradeoffId = "dep-safe",
                prunedBy = null,
                fastestExpectedDurationMin = 99.0,
                generations = Generations(1, 1, 1),
            )
        )
        val engine = MockEngine { req ->
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (req.url.encodedPath) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                else -> respond("{}", HttpStatusCode.OK, hdr)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val dsId = dsCounter.incrementAndGet()
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/ui_cond_$dsId.preferences_pb".toPath() }
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache("/ui_cond_cache_$dsId".toPath(), fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = loc,
            diagnosticLog = diag,
            platformServices = platform,
        )
        controller.start()

        val primaryWindow = "${BerlinClock.fmtTime(baseDepMin)} – ${BerlinClock.fmtTime(fastArrMin)}"
        val safeWindow = "${BerlinClock.fmtTime(baseDepMin)} – ${BerlinClock.fmtTime(safeArrMin)}"
        val expectedSummary = "1 slower alternative · ${BerlinClock.fmtTime(safeArrMin)} (98% · Best)"

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(
                LocalDensity provides Density(density = baseDensity.density, fontScale = 1.45f)
            ) {
                RtrRootApp(controller = controller, reducedMotion = true)
            }
        }

        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText(primaryWindow).fetchSemanticsNodes().isNotEmpty()
        }
        // Only the primary card renders initially; slower safe alternative is condensed, overtaken is hidden.
        composeRule.onNodeWithText(primaryWindow).assertIsDisplayed()
        composeRule.onAllNodesWithText(safeWindow).assertCountEquals(0)
        composeRule.onAllNodesWithText("Gl.", substring = true).assertCountEquals(0)
        composeRule.onNodeWithText(expectedSummary).assertIsDisplayed()

        // Expand condensed alternatives inside the card and assert non-clipped layout at 1.45x font scale.
        composeRule.onNodeWithText(expectedSummary).performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText(safeWindow).fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText(safeWindow).assertIsDisplayed()
        composeRule.onNodeWithText("(+25m)").assertIsDisplayed()
        composeRule.onNodeWithText("98%").assertIsDisplayed()
        composeRule.onNodeWithText("Best").assertIsDisplayed()
        composeRule.onAllNodesWithText("Gl.", substring = true).assertCountEquals(0)

        val deltaBounds = composeRule.onNodeWithText("(+25m)").fetchSemanticsNode().boundsInRoot
        val bestBounds = composeRule.onNodeWithText("Best").fetchSemanticsNode().boundsInRoot
        assertTrue(
            "Delta label (+25m) must not clip vertically (got ${deltaBounds.width}x${deltaBounds.height})",
            deltaBounds.width > deltaBounds.height
        )
        assertTrue(
            "Best badge inside condensed alternative must not collapse vertically (got ${bestBounds.width}x${bestBounds.height})",
            bestBounds.width > bestBounds.height
        )

        // Tapping the expanded alternative opens its Connection Detail screen (with Gl. pills kept in Detail).
        composeRule.onNodeWithText(safeWindow).performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Track this trip").fetchSemanticsNodes().isNotEmpty()
        }
        scrollLazyToText("Gl. 7")
        composeRule.onNodeWithText("Gl. 7").assertIsDisplayed()
    }

    @Test
    fun tightTransferShowsBoardingBadgeAndRiskyPillOpensPlanB() {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = true)
        val loc = UiTestLocationProvider()
        val platform = UiTestPlatformServices(isDebug = true)
        val baseDepMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 15
        val nowSec = BerlinClock.nowMs() / 1000L
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(nowSec)

        val itin = ResilientItinerary(
            id = "dep-tight-1",
            depMin = baseDepMin,
            scheduledArrMin = baseDepMin + 60,
            scheduledDurationMin = 60.0,
            transfers = 1,
            legs = listOf(
                LegInfo(
                    tripId = "t_ice598",
                    routeShort = "ICE 598",
                    trainCat = "ICE",
                    fromId = "s_st",
                    fromName = "Stuttgart Hbf",
                    toId = "s_ma",
                    toName = "Mannheim Hbf",
                    depMin = baseDepMin,
                    arrMin = baseDepMin + 37,
                    depTrack = "10",
                    arrTrack = "2",
                    boardingSuggestion = BoardingPositionSuggestion(
                        bucket = BoardingBucket.MIDDLE,
                        estimatedSavingsM = 153,
                        estimatedSavingsSec = 115,
                        tier = BoardingTier.TIER_B,
                        confidence = 0.85,
                        rationale = "Mannheim Hbf transfer central underpass is centrally positioned along the platform",
                    ),
                ),
                LegInfo(
                    tripId = "t_s3",
                    routeShort = "S3",
                    trainCat = "S",
                    fromId = "s_ma",
                    fromName = "Mannheim Hbf",
                    toId = "s_sch",
                    toName = "Schifferstadt",
                    depMin = baseDepMin + 42,
                    arrMin = baseDepMin + 60,
                    depTrack = "1",
                    arrTrack = "2",
                    boardingSuggestion = BoardingPositionSuggestion(
                        bucket = BoardingBucket.MIDDLE,
                        estimatedSavingsM = 67,
                        estimatedSavingsSec = 55,
                        tier = BoardingTier.TIER_B,
                        confidence = 0.82,
                        rationale = "Schifferstadt exit underpass sits near the middle of the platform.",
                    ),
                ),
            ),
            transferNodes = listOf(
                TransferNode(
                    stationId = "s_ma",
                    stationName = "Mannheim Hbf",
                    overrideKey = "ma",
                    scheduledBufferMin = 5,
                    effectiveBufferMin = 5,
                    minTransferMin = 3,
                    catchProb = 0.43,
                    fallbacks = listOf(
                        FallbackOption(
                            nextTripId = "t_fb_s3",
                            nextRouteShort = "S3",
                            nextDepMin = baseDepMin + 62,
                            expectedFinalArrMin = (baseDepMin + 80).toDouble(),
                            scheduledFinalArrMin = baseDepMin + 80,
                            triggerProb = 0.57,
                            jointProb = 0.57,
                            minTriggerDelayMin = 3,
                            maxTriggerDelayMin = 30,
                            missedRouteShort = "S3",
                            missedDepMin = baseDepMin + 42,
                        )
                    ),
                )
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 71.0,
                expectedArrMin = (baseDepMin + 71).toDouble(),
                cvar90DurationMin = 84.0,
                cvar90ArrMin = (baseDepMin + 84).toDouble(),
                probNoMissedTransfer = 0.43,
                isParetoOptimal = true,
            ),
            forecastStatus = ForecastStatus.FULL,
        )
        val routeJson = RtrJson.encodeToString(
            RouteApiResponse(
                originName = "Stuttgart Hbf",
                destName = "Schifferstadt",
                date = BerlinClock.berlinTodayISO(),
                itineraries = listOf(itin),
                bestTradeoffId = "dep-tight-1",
                fastestExpectedDurationMin = 71.0,
                generations = Generations(1, 1, 1),
            )
        )
        val tripJson = RtrJson.encodeToString(
            TripTrajectoryResponse(
                tripId = "t_s3",
                routeShort = "S3",
                trainCat = "S",
                originName = "Mannheim Hbf",
                terminusName = "Germersheim",
                totalStops = stops.size,
                stops = stops,
            )
        )
        val engine = MockEngine { req ->
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (req.url.encodedPath) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                "/api/trip" -> respond(tripJson, HttpStatusCode.OK, hdr)
                else -> respond("{}", HttpStatusCode.OK, hdr)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val dsId = dsCounter.incrementAndGet()
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/ui_tight_$dsId.preferences_pb".toPath() }
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache("/ui_tight_cache_$dsId".toPath(), fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = loc,
            diagnosticLog = diag,
            platformServices = platform,
        )
        controller.start()

        val windowLabel = "${BerlinClock.fmtTime(baseDepMin)} – ${BerlinClock.fmtTime(baseDepMin + 60)}"
        composeRule.setContent {
            RtrRootApp(controller = controller, reducedMotion = true)
        }
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText(windowLabel).fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText(windowLabel).performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("43% · Alt").fetchSemanticsNodes().isNotEmpty()
        }
        // Only the tight-transfer leg (ICE 598) shows "Board middle" when collapsed; final leg (S3) does not.
        composeRule.onAllNodesWithText("Board middle").assertCountEquals(1)
        composeRule.onNodeWithText("Board middle").assertIsDisplayed()

        // 1 tap on final leg expands its boarding box with "<distance>m closer to <exit> (~<time>)"
        scrollLazyToText("S3")
        composeRule.onNodeWithText("S3").performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("67m closer to underpass", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Board middle · 67m closer to underpass (~55s)").assertIsDisplayed()

        // 1 tap on risky "43% · Alt" catch pill opens Plan B Recovery Sheet directly
        scrollLazyToText("43% · Alt")
        composeRule.onNodeWithText("43% · Alt").performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Transfer Recovery").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Transfer Recovery").assertIsDisplayed()
        composeRule.onNodeWithText("Server Plan B").assertIsDisplayed()
    }

    @Test
    fun walkStepperCrossesBufferAndResetAndPortionWarningDoesNotCrushProductPill() {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = true)
        val loc = UiTestLocationProvider()
        val platform = UiTestPlatformServices(isDebug = true)
        val baseDepMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 15

        val itin = ResilientItinerary(
            id = "dep-walk-portion-1",
            depMin = baseDepMin,
            scheduledArrMin = baseDepMin + 80,
            scheduledDurationMin = 80.0,
            transfers = 1,
            legs = listOf(
                LegInfo(
                    tripId = "t_ice_walk",
                    routeShort = "ICE 598",
                    trainCat = "ICE",
                    fromId = "s_st",
                    fromName = "Stuttgart Hbf",
                    toId = "s_ma",
                    toName = "Mannheim Hbf",
                    depMin = baseDepMin,
                    arrMin = baseDepMin + 35,
                    depTrack = "10",
                    arrTrack = "2",
                    boardingSuggestion = BoardingPositionSuggestion(
                        bucket = BoardingBucket.FRONT,
                        estimatedSavingsM = 95,
                        estimatedSavingsSec = 70,
                        tier = BoardingTier.TIER_B,
                        confidence = 0.85,
                        rationale = "Mannheim Hbf transfer central underpass is centrally positioned along the platform",
                        portionNote = "Coupled 2-unit train (~100 m each, no cross-unit walk); board the front of your unit",
                    ),
                ),
                LegInfo(
                    tripId = "t_re_split",
                    routeShort = "RE 1",
                    trainCat = "RE",
                    fromId = "s_ma",
                    fromName = "Mannheim Hbf",
                    toId = "s_du",
                    toName = "Düsseldorf Hbf",
                    terminusName = "Frankfurt (Main) Flughafen Fernbahnhof",
                    depMin = baseDepMin + 41,
                    arrMin = baseDepMin + 80,
                    depTrack = "1",
                    arrTrack = "4",
                    portionWarning = "Train splits at Hamm (Westf) Hbf; board the section signed for Düsseldorf Hbf",
                ),
            ),
            transferNodes = listOf(
                TransferNode(
                    stationId = "s_ma",
                    stationName = "Mannheim Hbf",
                    overrideKey = "ma",
                    scheduledBufferMin = 6,
                    effectiveBufferMin = 6,
                    minTransferMin = 5,
                    defaultWalkMin = 5,
                    floorWalkMin = 3,
                    catchProb = 0.91,
                ),
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 81.0,
                expectedArrMin = (baseDepMin + 81).toDouble(),
                cvar90DurationMin = 90.0,
                cvar90ArrMin = (baseDepMin + 90).toDouble(),
                probNoMissedTransfer = 0.91,
                isParetoOptimal = true,
            ),
            forecastStatus = ForecastStatus.FULL,
        )
        val routeJson = RtrJson.encodeToString(
            RouteApiResponse(
                originName = "Stuttgart Hbf",
                destName = "Düsseldorf Hbf",
                date = BerlinClock.berlinTodayISO(),
                itineraries = listOf(itin),
                bestTradeoffId = "dep-walk-portion-1",
                fastestExpectedDurationMin = 81.0,
                generations = Generations(1, 1, 1),
            ),
        )
        val engine = MockEngine { req ->
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (req.url.encodedPath) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                else -> respond("{}", HttpStatusCode.OK, hdr)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val dsId = dsCounter.incrementAndGet()
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/ui_walk_$dsId.preferences_pb".toPath() }
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache("/ui_walk_cache_$dsId".toPath(), fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = loc,
            diagnosticLog = diag,
            platformServices = platform,
        )
        controller.start()

        val windowLabel = "${BerlinClock.fmtTime(baseDepMin)} – ${BerlinClock.fmtTime(baseDepMin + 80)}"
        composeRule.setContent {
            RtrRootApp(controller = controller, reducedMotion = true)
        }
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText(windowLabel).fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText(windowLabel).performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("6m at Mannheim · 5m walk").fetchSemanticsNodes().isNotEmpty()
        }

        // Initially comfortable (91%): "Board front" pill hidden.
        composeRule.onAllNodesWithText("Board front").assertCountEquals(0)

        // Long portionWarning wraps cleanly without crushing RE 1 ProductPill.
        scrollLazyToText("RE 1")
        val re1Bounds = composeRule.onNodeWithText("RE 1").fetchSemanticsNode().boundsInRoot
        assertTrue("RE 1 pill must remain visible next to portionWarning (width=${re1Bounds.width})", re1Bounds.width > 30f)
        scrollLazyToText("Train splits at Hamm", substring = true)
        composeRule.onNodeWithText("Train splits at Hamm", substring = true).assertIsDisplayed()

        // Expand transfer drawer and step walk from 5m -> 7m (> 6m buffer)
        scrollLazyToText("6m at Mannheim · 5m walk")
        composeRule.onNodeWithText("6m at Mannheim · 5m walk").performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithContentDescription("Increase walk time at Mannheim").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithContentDescription("Increase walk time at Mannheim").performClick()
        composeRule.onNodeWithContentDescription("Increase walk time at Mannheim").performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Too tight · Alt").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Too tight · Alt").assertIsDisplayed()
        composeRule.onNodeWithText("Walk (7m) exceeds 6m buffer", substring = true).assertIsDisplayed()
        scrollLazyToText("Board front")
        composeRule.onNodeWithText("Board front").assertIsDisplayed()

        // Reset restores default 5m walk and hides "Board front" + "Too tight · Alt"
        scrollLazyToText("Reset to 5m")
        composeRule.onNodeWithText("Reset to 5m").performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Board front").fetchSemanticsNodes().isEmpty() &&
                composeRule.onAllNodesWithText("Too tight · Alt").fetchSemanticsNodes().isEmpty()
        }
        composeRule.onAllNodesWithText("Board front").assertCountEquals(0)
        composeRule.onNodeWithText("6m at Mannheim · 5m walk").assertIsDisplayed()

        // Expand first leg to confirm long portionNote inside BoardingGuidanceBox wraps cleanly.
        scrollLazyToText("ICE 598")
        composeRule.onNodeWithText("ICE 598").performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText("Coupled 2-unit train", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        scrollLazyToText("Coupled 2-unit train", substring = true)
        composeRule.onNodeWithText("Coupled 2-unit train", substring = true).assertIsDisplayed()
    }

    @Test
    fun miniCascadeDedupesPlanBAndExpandsFullTripDrawerAtLargeFontScale() {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        val fs = FakeFileSystem()
        val diag = RedactedDiagnosticLog()
        val loc = UiTestLocationProvider()
        val platform = UiTestPlatformServices(isDebug = true)
        val endpoint = MutableEndpointProvider(isDebug = true)
        val baseDepMin = ((BerlinClock.berlinCurrentMin() + 25).coerceAtMost(20 * 60))
        val planAArrMin = baseDepMin + 119
        val planBArrMin = baseDepMin + 147
        val extraArrMin = baseDepMin + 178

        val leg0 = LegInfo(
            tripId = "t_re14a",
            routeShort = "RE14a",
            trainCat = "RE",
            fromId = "s_bo",
            fromName = "Bondorf",
            toId = "s_st",
            toName = "Stuttgart Hbf",
            depMin = baseDepMin,
            arrMin = baseDepMin + 25,
        )
        val leg1 = LegInfo(
            tripId = "t_ice1074",
            routeShort = "ICE 1074",
            trainCat = "ICE",
            isLongDistance = true,
            fromId = "s_st",
            fromName = "Stuttgart Hbf",
            toId = "s_ma",
            toName = "Mannheim Hbf",
            depMin = baseDepMin + 46,
            arrMin = baseDepMin + 101,
            expectedArrDelayMin = 4.0,
            liveDelayMin = 4.0,
        )
        val leg2S3 = LegInfo(
            tripId = "t_s3",
            routeShort = "S3",
            trainCat = "S",
            fromId = "s_ma",
            fromName = "Mannheim Hbf",
            toId = "s_sc",
            toName = "Schifferstadt",
            depMin = baseDepMin + 106,
            arrMin = planAArrMin,
        )
        val leg2S2 = LegInfo(
            tripId = "t_s2",
            routeShort = "S2",
            trainCat = "S",
            fromId = "s_ma",
            fromName = "Mannheim Hbf",
            toId = "s_sc",
            toName = "Schifferstadt",
            depMin = baseDepMin + 134,
            arrMin = planBArrMin,
        )
        val leg2Re4 = LegInfo(
            tripId = "t_re4",
            routeShort = "RE4",
            trainCat = "RE",
            fromId = "s_ma",
            fromName = "Mannheim Hbf",
            toId = "s_sc",
            toName = "Schifferstadt",
            depMin = baseDepMin + 148,
            arrMin = extraArrMin,
        )

        val fbS2 = FallbackOption(
            triggerLabel = "If +2..30m late",
            nextTripId = "t_s2",
            nextRouteShort = "S2",
            nextDepMin = baseDepMin + 134,
            nextEffDepMin = (baseDepMin + 134).toDouble(),
            waitAddedMin = 28.0,
            scheduledFinalArrMin = planBArrMin,
            expectedFinalArrMin = (planBArrMin + 2).toDouble(),
            triggerProb = 0.52,
            jointProb = 0.52,
            catchProb = 0.98,
            missedRouteShort = "S3",
            missedDepMin = baseDepMin + 106,
            fallbackLegs = listOf(
                FallbackLeg(tripId = "t_s2", routeShort = "S2", depMin = baseDepMin + 134, arrMin = planBArrMin),
            ),
        )
        val planA = ResilientItinerary(
            id = "it-plan-a",
            depMin = baseDepMin,
            scheduledArrMin = planAArrMin,
            scheduledDurationMin = 119.0,
            effectiveDepMin = baseDepMin.toDouble(),
            effectiveArrMin = planAArrMin.toDouble(),
            effectiveDurationMin = 119.0,
            transfers = 2,
            legs = listOf(leg0, leg1, leg2S3),
            transferNodes = listOf(
                TransferNode(
                    stationId = "s_st",
                    stationName = "Stuttgart Hbf",
                    scheduledBufferMin = 21,
                    effectiveBufferMin = 21,
                    minTransferMin = 5,
                    catchProb = 0.99,
                ),
                TransferNode(
                    stationId = "s_ma",
                    stationName = "Mannheim Hbf",
                    scheduledBufferMin = 5,
                    effectiveBufferMin = 5,
                    minTransferMin = 4,
                    catchProb = 0.47,
                    fallbacks = listOf(fbS2),
                ),
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 140.0,
                expectedArrMin = (baseDepMin + 140).toDouble(),
                cvar90DurationMin = 152.0,
                cvar90ArrMin = (baseDepMin + 152).toDouble(),
                probNoMissedTransfer = 0.46,
                isParetoOptimal = true,
            ),
            forecastStatus = ForecastStatus.FULL,
        )
        val planBAlt = planA.copy(
            id = "it-plan-b",
            scheduledArrMin = planBArrMin,
            scheduledDurationMin = 147.0,
            effectiveArrMin = planBArrMin.toDouble(),
            effectiveDurationMin = 147.0,
            legs = listOf(leg0, leg1, leg2S2),
            transferNodes = listOf(
                planA.transferNodes[0],
                TransferNode(
                    stationId = "s_ma",
                    stationName = "Mannheim Hbf",
                    scheduledBufferMin = 30,
                    effectiveBufferMin = 30,
                    minTransferMin = 4,
                    catchProb = 0.85,
                ),
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 149.0,
                expectedArrMin = (planBArrMin + 2).toDouble(),
                cvar90DurationMin = 165.0,
                cvar90ArrMin = (planBArrMin + 18).toDouble(),
                probNoMissedTransfer = 0.84,
                isParetoOptimal = true,
            ),
        )
        val extraRe4Alt = planA.copy(
            id = "it-extra-re4",
            scheduledArrMin = extraArrMin,
            scheduledDurationMin = 178.0,
            effectiveArrMin = extraArrMin.toDouble(),
            effectiveDurationMin = 178.0,
            legs = listOf(leg0, leg1, leg2Re4),
            transferNodes = listOf(
                planA.transferNodes[0],
                TransferNode(
                    stationId = "s_ma",
                    stationName = "Mannheim Hbf",
                    scheduledBufferMin = 45,
                    effectiveBufferMin = 45,
                    minTransferMin = 4,
                    catchProb = 0.99,
                ),
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 179.0,
                expectedArrMin = (extraArrMin + 1).toDouble(),
                cvar90DurationMin = 185.0,
                cvar90ArrMin = (extraArrMin + 7).toDouble(),
                probNoMissedTransfer = 0.98,
                isParetoOptimal = true,
            ),
        )

        val routeJson = RtrJson.encodeToString(
            RouteApiResponse(
                originName = "Bondorf",
                destName = "Schifferstadt",
                date = BerlinClock.berlinTodayISO(),
                itineraries = listOf(planA, planBAlt, extraRe4Alt),
                bestTradeoffId = "it-plan-b",
                prunedBy = null,
                fastestExpectedDurationMin = 140.0,
                generations = Generations(1, 1, 1),
            )
        )
        val engine = MockEngine { req ->
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (req.url.encodedPath) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                else -> respond("{}", HttpStatusCode.OK, hdr)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val dsId = dsCounter.incrementAndGet()
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/ui_mc_$dsId.preferences_pb".toPath() }
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache("/ui_mc_cache_$dsId".toPath(), fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = loc,
            diagnosticLog = diag,
            platformServices = platform,
        )
        controller.start()

        val planAWindow = "${BerlinClock.fmtTime(baseDepMin)} – ${BerlinClock.fmtTime(planAArrMin)}"
        val planBDrawerTitle = "Plan B · S2 (${BerlinClock.fmtTime(planBArrMin)}, +28m)"
        val expectedExtraFooter = "1 other slower alt · ${BerlinClock.fmtTime(extraArrMin)} (98%)"

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(
                LocalDensity provides Density(density = baseDensity.density, fontScale = 1.45f)
            ) {
                RtrRootApp(controller = controller, reducedMotion = true)
            }
        }

        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText(planAWindow).fetchSemanticsNodes().isNotEmpty()
        }
        // Mini Cascade shows Plan A and Plan B inline; old "Fallback:" text is gone.
        composeRule.onNodeWithText(planAWindow).assertIsDisplayed()
        composeRule.onAllNodesWithText("Fallback:", substring = true).assertCountEquals(0)
        composeRule.onNodeWithText("+28m").assertIsDisplayed()
        composeRule.onNodeWithText("S2").assertIsDisplayed()
        // Cumulative probability on Row 2: 46% (Plan A) + 52% (Plan B) = 98%
        composeRule.onNodeWithText("98%").assertIsDisplayed()
        composeRule.onAllNodesWithText("52%").assertCountEquals(0)
        // Deduplicated Plan B Best badge remains discoverable while collapsed.
        scrollLazyToText("Plan B · Best")
        composeRule.onNodeWithText("Plan B · Best").assertIsDisplayed()
        scrollLazyToText("+28m")

        // Assert zero horizontal/vertical overlap between Mini Cascade pills and probabilities at 1.45x font scale.
        val re14aBounds = composeRule.onNodeWithText("RE14a", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val iceBounds = composeRule.onNodeWithText("ICE1074", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val s3Bounds = composeRule.onNodeWithText("S3", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val row1PctBounds = composeRule.onAllNodesWithText("46%", useUnmergedTree = true).fetchSemanticsNodes()
            .maxBy { it.boundsInRoot.top }.boundsInRoot
        val waitBounds = composeRule.onNodeWithText("+28m", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val s2Bounds = composeRule.onNodeWithText("S2", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val fbPctBounds = composeRule.onAllNodesWithText("98%", useUnmergedTree = true).fetchSemanticsNodes()
            .minBy { it.boundsInRoot.top }.boundsInRoot
        assertTrue("RE14a must sit left of ICE1074 ($re14aBounds vs $iceBounds)", re14aBounds.right <= iceBounds.left + 1f)
        assertTrue("ICE1074 must sit left of S3 ($iceBounds vs $s3Bounds)", iceBounds.right <= s3Bounds.left + 1f)
        assertTrue("S3 must sit left of 46% ($s3Bounds vs $row1PctBounds)", s3Bounds.right <= row1PctBounds.left + 1f)
        assertTrue("+28m must sit left of S2 ($waitBounds vs $s2Bounds)", waitBounds.right <= s2Bounds.left + 1f)
        assertTrue("S2 must sit left of 98% ($s2Bounds vs $fbPctBounds)", s2Bounds.right <= fbPctBounds.left + 1f)
        assertTrue("Row 1 must sit above Row 2 ($iceBounds vs $s2Bounds)", iceBounds.bottom <= s2Bounds.top + 1f)

        // Verify TalkBack semantics announce both branch and cumulative probability
        composeRule.onNodeWithContentDescription("52% chance, 98% cumulative", substring = true).assertIsDisplayed()

        // Matching S2 alt is deduped from footer; only distinct extra RE4 remains.
        scrollLazyToText(expectedExtraFooter)
        composeRule.onNodeWithText(expectedExtraFooter).assertIsDisplayed()
        composeRule.onAllNodesWithText("2 slower", substring = true).assertCountEquals(0)

        // Tap Plan B row to expand inline full-trip drawer (must NOT navigate to Plan A detail!).
        scrollLazyToText("+28m")
        composeRule.onNodeWithContentDescription("Plan B fallback:", substring = true).performClick()
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText(planBDrawerTitle).fetchSemanticsNodes().isNotEmpty()
        }
        assertTrue(
            "Tapping Plan B row must stay on planner list (got ${controller.state.value.activeRoute})",
            controller.state.value.activeRoute is de.rtr.mobile.ui.state.RtrRoute.Tab,
        )
        scrollLazyToText(planBDrawerTitle)
        composeRule.onNodeWithText(planBDrawerTitle).assertIsDisplayed()
        composeRule.onNodeWithText("84% full").assertIsDisplayed()
        composeRule.onNodeWithText("Best").assertIsDisplayed()
        composeRule.onNodeWithText("Mannheim 30m (85%)", substring = true).assertIsDisplayed()

        // Tapping the expanded drawer opens Plan B's detail screen.
        composeRule.onNodeWithText(planBDrawerTitle).performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            controller.state.value.activeRoute == de.rtr.mobile.ui.state.RtrRoute.ConnectionDetail("it-plan-b")
        }
    }

    @Test
    fun miniCascadeFourLegMidSplitTwoLegFallbackNoOverlapAt145xFontScale() {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        val fs = FakeFileSystem()
        val diag = RedactedDiagnosticLog()
        val loc = UiTestLocationProvider()
        val platform = UiTestPlatformServices(isDebug = true)
        val endpoint = MutableEndpointProvider(isDebug = true)
        val baseDepMin = ((BerlinClock.berlinCurrentMin() + 20).coerceAtMost(19 * 60))
        val planAArrMin = baseDepMin + 179
        val fbArrMin = baseDepMin + 215

        val fourLeg = ResilientItinerary(
            id = "it-4leg-mid-split",
            depMin = baseDepMin,
            scheduledArrMin = planAArrMin,
            scheduledDurationMin = 179.0,
            effectiveDepMin = baseDepMin.toDouble(),
            effectiveArrMin = planAArrMin.toDouble(),
            effectiveDurationMin = 179.0,
            transfers = 3,
            legs = listOf(
                LegInfo(tripId = "l0", routeShort = "S3", trainCat = "S", fromId = "a", fromName = "Schifferstadt", toId = "b", toName = "Mannheim Hbf", depMin = baseDepMin, arrMin = baseDepMin + 15),
                LegInfo(tripId = "l1", routeShort = "ICE 101", trainCat = "ICE", isLongDistance = true, fromId = "b", fromName = "Mannheim Hbf", toId = "c", toName = "Karlsruhe Hbf", depMin = baseDepMin + 26, arrMin = baseDepMin + 48),
                LegInfo(tripId = "l2", routeShort = "IC 2067", trainCat = "IC", isLongDistance = true, fromId = "c", fromName = "Karlsruhe Hbf", toId = "d", toName = "Stuttgart Hbf", depMin = baseDepMin + 55, arrMin = baseDepMin + 112),
                LegInfo(tripId = "l3", routeShort = "MEX14", trainCat = "MEX", fromId = "d", fromName = "Stuttgart Hbf", toId = "e", toName = "Bondorf", depMin = baseDepMin + 138, arrMin = planAArrMin),
            ),
            transferNodes = listOf(
                TransferNode(stationId = "b", stationName = "Mannheim Hbf", scheduledBufferMin = 11, effectiveBufferMin = 9, minTransferMin = 7, catchProb = 1.0),
                TransferNode(
                    stationId = "c",
                    stationName = "Karlsruhe Hbf",
                    scheduledBufferMin = 7,
                    effectiveBufferMin = 7,
                    minTransferMin = 6,
                    catchProb = 0.79,
                    fallbacks = listOf(
                        FallbackOption(
                            triggerLabel = "If +2..8m late",
                            nextTripId = "f0",
                            nextRouteShort = "RE40",
                            nextDepMin = baseDepMin + 61,
                            nextEffDepMin = (baseDepMin + 62).toDouble(),
                            waitAddedMin = 7.0,
                            scheduledFinalArrMin = fbArrMin,
                            expectedFinalArrMin = (fbArrMin + 1).toDouble(),
                            triggerProb = 0.21,
                            jointProb = 0.21,
                            catchProb = 0.99,
                            missedRouteShort = "IC 2067",
                            missedDepMin = baseDepMin + 55,
                            walkMin = 6,
                            fallbackLegs = listOf(
                                FallbackLeg(tripId = "f0", routeShort = "RE40", depMin = baseDepMin + 61, arrMin = baseDepMin + 154),
                                FallbackLeg(tripId = "f1", routeShort = "RE14b", depMin = baseDepMin + 172, arrMin = fbArrMin),
                            ),
                        ),
                    ),
                ),
                TransferNode(stationId = "d", stationName = "Stuttgart Hbf", scheduledBufferMin = 26, effectiveBufferMin = 26, minTransferMin = 7, catchProb = 0.99),
            ),
            metrics = McMetrics(
                hasForecast = true,
                expectedDurationMin = 191.0,
                expectedArrMin = (baseDepMin + 191).toDouble(),
                cvar90DurationMin = 217.0,
                cvar90ArrMin = (baseDepMin + 217).toDouble(),
                probNoMissedTransfer = 0.79,
                isParetoOptimal = true,
            ),
            forecastStatus = ForecastStatus.FULL,
        )

        val routeJson = RtrJson.encodeToString(
            RouteApiResponse(
                originName = "Schifferstadt",
                destName = "Bondorf",
                date = BerlinClock.berlinTodayISO(),
                itineraries = listOf(fourLeg),
                bestTradeoffId = fourLeg.id,
                fastestExpectedDurationMin = 191.0,
                generations = Generations(1, 1, 1),
            )
        )
        val engine = MockEngine { req ->
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (req.url.encodedPath) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                else -> respond("{}", HttpStatusCode.OK, hdr)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val dsId = dsCounter.incrementAndGet()
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/ui_mc4_$dsId.preferences_pb".toPath() }
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache("/ui_mc4_cache_$dsId".toPath(), fs)
        val controller = RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = loc,
            diagnosticLog = diag,
            platformServices = platform,
        )
        controller.start()

        val planAWindow = "${BerlinClock.fmtTime(baseDepMin)} – ${BerlinClock.fmtTime(planAArrMin)}"
        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(
                LocalDensity provides Density(density = baseDensity.density, fontScale = 1.45f)
            ) {
                RtrRootApp(controller = controller, reducedMotion = true)
            }
        }
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText(planAWindow).fetchSemanticsNodes().isNotEmpty()
        }
        // Compact pill labels for 4-leg trip; both fallback legs fit so no "+1" badge should appear.
        composeRule.onNodeWithText("S3").assertIsDisplayed()
        composeRule.onNodeWithText("ICE101").assertIsDisplayed()
        composeRule.onNodeWithText("IC2067").assertIsDisplayed()
        composeRule.onNodeWithText("MEX14").assertIsDisplayed()
        composeRule.onNodeWithText("+7m").assertIsDisplayed()
        composeRule.onNodeWithText("RE40").assertIsDisplayed()
        composeRule.onNodeWithText("RE14b").assertIsDisplayed()
        composeRule.onAllNodesWithText("+1", useUnmergedTree = true).assertCountEquals(0)
        // Cumulative probability on Row 2: 79% (Plan A) + 21% (Plan B) = 100%
        composeRule.onNodeWithText("100%").assertIsDisplayed()
        composeRule.onAllNodesWithText("21%").assertCountEquals(0)

        val s3 = composeRule.onNodeWithText("S3", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val ice = composeRule.onNodeWithText("ICE101", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val ic = composeRule.onNodeWithText("IC2067", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val mex = composeRule.onNodeWithText("MEX14", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val r1Pct = composeRule.onAllNodesWithText("79%", useUnmergedTree = true).fetchSemanticsNodes().maxBy { it.boundsInRoot.top }.boundsInRoot
        val wait = composeRule.onNodeWithText("+7m", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val re40 = composeRule.onNodeWithText("RE40", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val re14b = composeRule.onNodeWithText("RE14b", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val fbPct = composeRule.onNodeWithText("100%", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot

        assertTrue("S3 < ICE101 ($s3 vs $ice)", s3.right <= ice.left + 1f)
        assertTrue("ICE101 < IC2067 ($ice vs $ic)", ice.right <= ic.left + 1f)
        assertTrue("IC2067 < MEX14 ($ic vs $mex)", ic.right <= mex.left + 1f)
        assertTrue("MEX14 < 79% ($mex vs $r1Pct)", mex.right <= r1Pct.left + 1f)
        assertTrue("+7m < RE40 ($wait vs $re40)", wait.right <= re40.left + 1f)
        assertTrue("RE40 < RE14b ($re40 vs $re14b)", re40.right <= re14b.left + 1f)
        assertTrue("RE14b < 100% ($re14b vs $fbPct)", re14b.right <= fbPct.left + 1f)
        assertTrue("Row 1 above Row 2 ($ic vs $re40)", ic.bottom <= re40.top + 1f)

        // Expand non-matched FallbackOption drawer (shows catch prob & walk note)
        val fbNodeBefore = composeRule.onNodeWithContentDescription("Plan B fallback:", substring = true).fetchSemanticsNode()
        val fbBoundsBefore = fbNodeBefore.boundsInRoot
        composeRule.onNodeWithContentDescription("Plan B fallback:", substring = true).performClick()
        composeRule.waitForIdle()
        assertTrue(
            "Plan B click must stay on planner list (bounds=$fbBoundsBefore, activeRoute=${controller.state.value.activeRoute})",
            controller.state.value.activeRoute is de.rtr.mobile.ui.state.RtrRoute.Tab,
        )
        val fbNodeAfter = composeRule.onNodeWithContentDescription("Plan B fallback:", substring = true).fetchSemanticsNode()
        assertEquals(
            "Plan B row should toggle to Expanded (bounds=$fbBoundsBefore, activeRoute=${controller.state.value.activeRoute})",
            "Expanded",
            fbNodeAfter.config.getOrNull(SemanticsProperties.StateDescription),
        )
        val drawerTitle = "Plan B · RE40 (${BerlinClock.fmtTime(fbArrMin)}, +36m)"
        composeRule.waitUntil(timeoutMillis = 3_000L) {
            composeRule.onAllNodesWithText(drawerTitle).fetchSemanticsNodes().isNotEmpty()
        }
        scrollLazyToText(drawerTitle)
        composeRule.onNodeWithText(drawerTitle).assertIsDisplayed()
        composeRule.onNodeWithText("99% catch").assertIsDisplayed()
        composeRule.onNodeWithText("RE40 → RE14b", substring = true).assertIsDisplayed()
        composeRule.onNodeWithText("Karlsruhe 6m walk", substring = true).assertIsDisplayed()

        // Tapping directly on the RE40 pill collapses the drawer instead of opening Plan A.
        scrollLazyToText("+7m")
        composeRule.onNodeWithText("RE40", useUnmergedTree = true).performClick()
        composeRule.waitForIdle()
        assertTrue(
            "Tapping RE40 pill must stay on planner list (got ${controller.state.value.activeRoute})",
            controller.state.value.activeRoute is de.rtr.mobile.ui.state.RtrRoute.Tab,
        )
        assertEquals(
            "Collapsed",
            composeRule.onNodeWithContentDescription("Plan B fallback:", substring = true)
                .fetchSemanticsNode().config.getOrNull(SemanticsProperties.StateDescription),
        )
    }

    @Test
    fun miniCascadeNarrow320dpAt145xDoesNotDoubleMeasureAndStayOnBoardOmitsWalk() {
        val stayItin = ResilientItinerary(
            id = "stay-on-board",
            depMin = 827,
            scheduledArrMin = 946,
            scheduledDurationMin = 119.0,
            effectiveDepMin = 827.0,
            effectiveArrMin = 946.0,
            effectiveDurationMin = 119.0,
            transfers = 2,
            legs = listOf(
                LegInfo(tripId = "s0", routeShort = "MEX14", trainCat = "MEX", fromId = "a", fromName = "Bondorf", toId = "b", toName = "Stuttgart Hbf", depMin = 827, arrMin = 852),
                LegInfo(tripId = "s1", routeShort = "ICE 596", trainCat = "ICE", isLongDistance = true, fromId = "b", fromName = "Stuttgart Hbf", toId = "c", toName = "Mannheim Hbf", depMin = 873, arrMin = 928, expectedArrDelayMin = 3.0),
                LegInfo(tripId = "s2", routeShort = "S3", trainCat = "S", fromId = "c", fromName = "Mannheim Hbf", toId = "d", toName = "Schifferstadt", depMin = 933, arrMin = 946),
            ),
            transferNodes = listOf(
                TransferNode(stationId = "b", stationName = "Stuttgart Hbf", scheduledBufferMin = 21, effectiveBufferMin = 21, catchProb = 0.98),
                TransferNode(
                    stationId = "c",
                    stationName = "Mannheim Hbf",
                    scheduledBufferMin = 5,
                    effectiveBufferMin = 5,
                    minTransferMin = 6,
                    catchProb = 0.70,
                    fallbacks = listOf(
                        FallbackOption(
                            nextTripId = "s1",
                            nextRouteShort = "ICE 596",
                            nextDepMin = 928,
                            nextEffDepMin = 928.0,
                            waitAddedMin = 0.0,
                            scheduledFinalArrMin = 980,
                            expectedFinalArrMin = 980.0,
                            jointProb = 0.25,
                            triggerProb = 0.25,
                            catchProb = 0.95,
                            walkMin = 6,
                            fallbackLegs = listOf(FallbackLeg(tripId = "s1", routeShort = "ICE 596", depMin = 873, arrMin = 980)),
                        ),
                    ),
                ),
            ),
            metrics = McMetrics(expectedDurationMin = 126.0, probNoMissedTransfer = 0.70),
        )
        val fourLeg = ResilientItinerary(
            id = "four-leg-narrow",
            depMin = 800,
            scheduledArrMin = 960,
            scheduledDurationMin = 160.0,
            effectiveDepMin = 800.0,
            effectiveArrMin = 960.0,
            effectiveDurationMin = 160.0,
            transfers = 3,
            legs = listOf(
                LegInfo(tripId = "f0", routeShort = "S3", trainCat = "S", fromId = "a", fromName = "A", toId = "b", toName = "Mannheim Hbf", depMin = 800, arrMin = 818),
                LegInfo(tripId = "f1", routeShort = "ICE 101", trainCat = "ICE", isLongDistance = true, fromId = "b", fromName = "Mannheim Hbf", toId = "c", toName = "Karlsruhe Hbf", depMin = 826, arrMin = 852, expectedArrDelayMin = 14.0),
                LegInfo(tripId = "f2", routeShort = "IC 2067", trainCat = "IC", isLongDistance = true, fromId = "c", fromName = "Karlsruhe Hbf", toId = "d", toName = "Pforzheim Hbf", depMin = 861, arrMin = 886),
                LegInfo(tripId = "f3", routeShort = "MEX14", trainCat = "MEX", fromId = "d", fromName = "Pforzheim Hbf", toId = "e", toName = "Bondorf", depMin = 895, arrMin = 960),
            ),
            transferNodes = listOf(
                TransferNode(stationId = "b", stationName = "Mannheim Hbf", scheduledBufferMin = 8, effectiveBufferMin = 8, catchProb = 0.98),
                TransferNode(
                    stationId = "c",
                    stationName = "Karlsruhe Hbf",
                    scheduledBufferMin = 9,
                    effectiveBufferMin = 5,
                    minTransferMin = 6,
                    catchProb = 0.79,
                    fallbacks = listOf(
                        FallbackOption(
                            nextTripId = "fb_re40",
                            nextRouteShort = "RE40",
                            nextDepMin = 868,
                            nextEffDepMin = 868.0,
                            waitAddedMin = 7.0,
                            scheduledFinalArrMin = 996,
                            expectedFinalArrMin = 998.0,
                            jointProb = 0.21,
                            triggerProb = 0.21,
                            catchProb = 0.99,
                            walkMin = 6,
                            fallbackLegs = listOf(
                                FallbackLeg(tripId = "fb_re40", routeShort = "RE40", depMin = 868, arrMin = 910),
                                FallbackLeg(tripId = "fb_re14b", routeShort = "RE14b", depMin = 920, arrMin = 996),
                            ),
                        ),
                    ),
                ),
                TransferNode(stationId = "d", stationName = "Pforzheim Hbf", scheduledBufferMin = 9, effectiveBufferMin = 9, catchProb = 0.99),
            ),
            metrics = McMetrics(expectedDurationMin = 169.0, probNoMissedTransfer = 0.79),
        )

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(LocalDensity provides Density(baseDensity.density, 1.45f)) {
                de.rtr.mobile.ui.theme.RtrTheme {
                    androidx.compose.foundation.layout.Column(
                        modifier = androidx.compose.ui.Modifier.width(320.dp),
                    ) {
                        de.rtr.mobile.ui.components.ItineraryRowCard(
                            itinerary = fourLeg,
                            loading = false,
                            isPast = false,
                            afterDeadline = false,
                            showDeadlineDivider = false,
                            dlCutoffMin = null,
                            isGlobalBest = false,
                            isWinBest = false,
                            prunedReason = null,
                            fastestOnly = false,
                            showDelayShadows = true,
                            simOverrides = emptyMap(),
                            onOpen = {},
                        )
                        de.rtr.mobile.ui.components.ItineraryRowCard(
                            itinerary = stayItin,
                            fbExpanded = true,
                            onToggleFb = {},
                            loading = false,
                            isPast = false,
                            afterDeadline = false,
                            showDeadlineDivider = false,
                            dlCutoffMin = null,
                            isGlobalBest = false,
                            isWinBest = false,
                            prunedReason = null,
                            fastestOnly = false,
                            showDelayShadows = true,
                            simOverrides = emptyMap(),
                            onOpen = {},
                        )
                    }
                }
            }
        }
        composeRule.waitForIdle()
        // Short pill "S3" must remain visible on both cards at 320dp + 1.45x (no IllegalStateException double-measure).
        composeRule.onAllNodesWithText("S3", useUnmergedTree = true).assertCountEquals(2)
        // Stay-on-board drawer must not display a bogus walk instruction.
        composeRule.onNodeWithText("stay on board at Mannheim", substring = true).assertIsDisplayed()
        composeRule.onAllNodesWithText("Mannheim 6m walk", substring = true).assertCountEquals(0)
        // Cumulative probability on stay-on-board card: 70% + 25% = 95%.
        composeRule.onNodeWithText("95%").assertIsDisplayed()
        // Cumulative probability on fourLeg card: 79% + 21% = 100%.
        composeRule.onNodeWithText("100%").assertIsDisplayed()
    }

    @Test
    fun miniCascadeCompactsFallbackLegsOnlyWhenNeededAtNarrow320dpAndExpandsWhenWide() {
        val threeLegFallbackItin = ResilientItinerary(
            id = "three-leg-fb",
            depMin = 800,
            scheduledArrMin = 960,
            scheduledDurationMin = 160.0,
            effectiveDepMin = 800.0,
            effectiveArrMin = 960.0,
            effectiveDurationMin = 160.0,
            transfers = 1,
            legs = listOf(
                LegInfo(tripId = "a0", routeShort = "ICE 101", trainCat = "ICE", fromId = "a", fromName = "A", toId = "b", toName = "Karlsruhe Hbf", depMin = 800, arrMin = 860),
                LegInfo(tripId = "a1", routeShort = "IC 2067", trainCat = "IC", fromId = "b", fromName = "Karlsruhe Hbf", toId = "c", toName = "Bondorf", depMin = 867, arrMin = 960),
            ),
            transferNodes = listOf(
                TransferNode(
                    stationId = "b",
                    stationName = "Karlsruhe Hbf",
                    scheduledBufferMin = 7,
                    effectiveBufferMin = 7,
                    minTransferMin = 6,
                    catchProb = 0.65,
                    fallbacks = listOf(
                        FallbackOption(
                            nextTripId = "fb0",
                            nextRouteShort = "ICE 1074",
                            nextDepMin = 875,
                            nextEffDepMin = 875.0,
                            waitAddedMin = 12.0,
                            scheduledFinalArrMin = 1005,
                            expectedFinalArrMin = 1006.0,
                            jointProb = 0.30,
                            triggerProb = 0.30,
                            catchProb = 0.96,
                            fallbackLegs = listOf(
                                FallbackLeg(tripId = "fb0", routeShort = "ICE 1074", depMin = 875, arrMin = 920),
                                FallbackLeg(tripId = "fb1", routeShort = "IC 2069", depMin = 930, arrMin = 975),
                                FallbackLeg(tripId = "fb2", routeShort = "RE 14b", depMin = 982, arrMin = 1005),
                            ),
                        ),
                    ),
                ),
            ),
            metrics = McMetrics(expectedDurationMin = 175.0, probNoMissedTransfer = 0.65),
        )

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(LocalDensity provides Density(baseDensity.density, 1.45f)) {
                de.rtr.mobile.ui.theme.RtrTheme {
                    androidx.compose.foundation.layout.Column {
                        // Narrow 320dp at 1.45x: 3 long fallback legs must compact with "+1" or "+2".
                        androidx.compose.foundation.layout.Box(
                            modifier = androidx.compose.ui.Modifier.width(320.dp),
                        ) {
                            de.rtr.mobile.ui.components.ItineraryRowCard(
                                itinerary = threeLegFallbackItin,
                                loading = false,
                                isPast = false,
                                afterDeadline = false,
                                showDeadlineDivider = false,
                                dlCutoffMin = null,
                                isGlobalBest = false,
                                isWinBest = false,
                                prunedReason = null,
                                fastestOnly = false,
                                showDelayShadows = false,
                                simOverrides = emptyMap(),
                                onOpen = {},
                            )
                        }
                    }
                }
            }
        }
        composeRule.waitForIdle()
        val hasPlusBadge = composeRule.onAllNodesWithText("+1", useUnmergedTree = true).fetchSemanticsNodes().isNotEmpty() ||
            composeRule.onAllNodesWithText("+2", useUnmergedTree = true).fetchSemanticsNodes().isNotEmpty()
        assertTrue("Expected +1 or +2 compaction badge for 3 long fallback legs at 320dp/1.45x", hasPlusBadge)
        composeRule.onNodeWithText("95%").assertIsDisplayed()
        composeRule.onAllNodesWithText("30%").assertCountEquals(0)
        // Verify RE 14b is compacted away and not left as an unplaced phantom semantics node.
        composeRule.onAllNodesWithText("RE 14b", useUnmergedTree = true).assertCountEquals(0)
        composeRule.onAllNodesWithText("RE14b", useUnmergedTree = true).assertCountEquals(0)
        // Verify cumulative bounds remain strictly non-overlapping.
        val fbFirst = composeRule.onAllNodesWithText("ICE 1074", useUnmergedTree = true).fetchSemanticsNodes()
            .firstOrNull()?.boundsInRoot
            ?: composeRule.onNodeWithText("ICE1074", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val badge = (composeRule.onAllNodesWithText("+1", useUnmergedTree = true).fetchSemanticsNodes() +
            composeRule.onAllNodesWithText("+2", useUnmergedTree = true).fetchSemanticsNodes())
            .single().boundsInRoot
        val pct95 = composeRule.onNodeWithText("95%", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        assertTrue("ICE 1074 < badge ($fbFirst vs $badge)", fbFirst.right <= badge.left + 1f)
        assertTrue("badge < 95% ($badge vs $pct95)", badge.right <= pct95.left + 1f)
    }

    @Test
    fun miniCascadeWideTwoLegFallbackShowsAllLabelsWithoutBadgeAtNormalScale() {
        val twoLegFbItin = ResilientItinerary(
            id = "two-leg-fb-wide",
            depMin = 800,
            scheduledArrMin = 920,
            scheduledDurationMin = 120.0,
            effectiveDepMin = 800.0,
            effectiveArrMin = 920.0,
            effectiveDurationMin = 120.0,
            transfers = 1,
            legs = listOf(
                LegInfo(tripId = "w0", routeShort = "ICE 596", trainCat = "ICE", fromId = "a", fromName = "A", toId = "b", toName = "Mannheim Hbf", depMin = 800, arrMin = 860),
                LegInfo(tripId = "w1", routeShort = "S3", trainCat = "S", fromId = "b", fromName = "Mannheim Hbf", toId = "c", toName = "Schifferstadt", depMin = 868, arrMin = 920),
            ),
            transferNodes = listOf(
                TransferNode(
                    stationId = "b",
                    stationName = "Mannheim Hbf",
                    scheduledBufferMin = 8,
                    effectiveBufferMin = 8,
                    minTransferMin = 5,
                    catchProb = 0.62,
                    fallbacks = listOf(
                        FallbackOption(
                            nextTripId = "wf0",
                            nextRouteShort = "RE 40",
                            nextDepMin = 880,
                            nextEffDepMin = 880.0,
                            waitAddedMin = 12.0,
                            scheduledFinalArrMin = 955,
                            expectedFinalArrMin = 955.0,
                            jointProb = 0.34,
                            triggerProb = 0.34,
                            catchProb = 0.99,
                            fallbackLegs = listOf(
                                FallbackLeg(tripId = "wf0", routeShort = "RE 40", depMin = 880, arrMin = 918),
                                FallbackLeg(tripId = "wf1", routeShort = "RE 14b", depMin = 926, arrMin = 955),
                            ),
                        ),
                    ),
                ),
            ),
            metrics = McMetrics(expectedDurationMin = 132.0, probNoMissedTransfer = 0.62),
        )

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(LocalDensity provides Density(baseDensity.density, 1.0f)) {
                de.rtr.mobile.ui.theme.RtrTheme {
                    de.rtr.mobile.ui.components.ItineraryRowCard(
                        itinerary = twoLegFbItin,
                        loading = false,
                        isPast = false,
                        afterDeadline = false,
                        showDeadlineDivider = false,
                        dlCutoffMin = null,
                        isGlobalBest = false,
                        isWinBest = false,
                        prunedReason = null,
                        fastestOnly = false,
                        showDelayShadows = false,
                        simOverrides = emptyMap(),
                        onOpen = {},
                    )
                }
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("RE 40").assertIsDisplayed()
        composeRule.onNodeWithText("RE 14b").assertIsDisplayed()
        composeRule.onAllNodesWithText("+1", useUnmergedTree = true).assertCountEquals(0)
        // Cumulative probability: 62% + 34% = 96%
        composeRule.onNodeWithText("96%").assertIsDisplayed()
        composeRule.onAllNodesWithText("34%").assertCountEquals(0)
        val re40 = composeRule.onNodeWithText("RE 40", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val re14b = composeRule.onNodeWithText("RE 14b", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        val pct96 = composeRule.onNodeWithText("96%", useUnmergedTree = true).fetchSemanticsNode().boundsInRoot
        assertTrue("RE 40 < RE 14b ($re40 vs $re14b)", re40.right <= re14b.left + 1f)
        assertTrue("RE 14b < 96% ($re14b vs $pct96)", re14b.right <= pct96.left + 1f)
    }

    @Test
    fun miniCascadeNullJointProbShowsDashAndBareRouteShortUsesTrainCat() {
        val bareLeg0 = LegInfo(tripId = "b0", routeShort = "S3", trainCat = "S", fromId = "a", fromName = "A", toId = "b", toName = "Mannheim Hbf", depMin = 800, arrMin = 820)
        val bareLeg1 = LegInfo(tripId = "b1", routeShort = "ICE 596", trainCat = "ICE", fromId = "b", fromName = "Mannheim Hbf", toId = "c", toName = "Stuttgart Hbf", depMin = 830, arrMin = 870)
        val bareLeg2 = LegInfo(tripId = "b2", routeShort = "S1", trainCat = "S", fromId = "c", fromName = "Stuttgart Hbf", toId = "d", toName = "Bondorf", depMin = 876, arrMin = 920)
        val barePrimary = ResilientItinerary(
            id = "bare-null-jp",
            depMin = 800,
            scheduledArrMin = 920,
            scheduledDurationMin = 120.0,
            effectiveDepMin = 800.0,
            effectiveArrMin = 920.0,
            effectiveDurationMin = 120.0,
            transfers = 2,
            legs = listOf(bareLeg0, bareLeg1, bareLeg2),
            transferNodes = listOf(
                TransferNode(stationId = "b", stationName = "Mannheim Hbf", scheduledBufferMin = 10, effectiveBufferMin = 10, minTransferMin = 5, catchProb = 0.50),
                TransferNode(
                    stationId = "c",
                    stationName = "Stuttgart Hbf",
                    scheduledBufferMin = 6,
                    effectiveBufferMin = 6,
                    minTransferMin = 5,
                    catchProb = 0.20,
                    fallbacks = listOf(
                        FallbackOption(
                            nextTripId = "bf0",
                            nextRouteShort = "1072",
                            nextDepMin = 890,
                            nextEffDepMin = 890.0,
                            waitAddedMin = 14.0,
                            scheduledFinalArrMin = 945,
                            expectedFinalArrMin = 945.0,
                            jointProb = null,
                            triggerProb = 0.80,
                            catchProb = 0.99,
                            fallbackLegs = listOf(
                                FallbackLeg(tripId = "bf0", routeShort = "1072", depMin = 890, arrMin = 945),
                            ),
                        ),
                    ),
                ),
            ),
            metrics = McMetrics(expectedDurationMin = 140.0, probNoMissedTransfer = 0.30),
        )
        val matchedAlt = barePrimary.copy(
            id = "bare-matched-alt",
            scheduledArrMin = 945,
            scheduledDurationMin = 145.0,
            effectiveArrMin = 945.0,
            effectiveDurationMin = 145.0,
            legs = listOf(
                bareLeg0,
                bareLeg1,
                LegInfo(tripId = "bf0", routeShort = "1072", trainCat = "ICE", fromId = "c", fromName = "Stuttgart Hbf", toId = "d", toName = "Bondorf", depMin = 890, arrMin = 945),
            ),
        )

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(LocalDensity provides Density(baseDensity.density, 1.0f)) {
                de.rtr.mobile.ui.theme.RtrTheme {
                    de.rtr.mobile.ui.components.ItineraryRowCard(
                        itinerary = barePrimary,
                        alternatives = listOf(matchedAlt),
                        loading = false,
                        isPast = false,
                        afterDeadline = false,
                        showDeadlineDivider = false,
                        dlCutoffMin = null,
                        isGlobalBest = false,
                        isWinBest = false,
                        prunedReason = null,
                        fastestOnly = false,
                        showDelayShadows = false,
                        simOverrides = emptyMap(),
                        onOpen = {},
                    )
                }
            }
        }
        composeRule.waitForIdle()
        // Bare routeShort "1072" must adopt trainCat "ICE" from matchedFallbackAlt.
        composeRule.onNodeWithText("ICE 1072").assertIsDisplayed()
        // Null jointProb on multi-transfer itinerary must NOT add conditional triggerProb (0.30 + 0.80 -> 100%).
        composeRule.onNodeWithText("—").assertIsDisplayed()
        composeRule.onAllNodesWithText("100%").assertCountEquals(0)
        composeRule.onNodeWithContentDescription("80% chance if reached", substring = true).assertIsDisplayed()
    }
}
