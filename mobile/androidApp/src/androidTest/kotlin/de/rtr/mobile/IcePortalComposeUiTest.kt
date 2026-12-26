package de.rtr.mobile

import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.unit.Density
import androidx.test.ext.junit.runners.AndroidJUnit4
import de.rtr.mobile.data.OfflineSnapshotCache
import de.rtr.mobile.data.UserPreferencesRepository
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.DeparturesResponse
import de.rtr.mobile.domain.Generations
import de.rtr.mobile.domain.HealthResponse
import de.rtr.mobile.domain.IcePortalAnchorStop
import de.rtr.mobile.domain.IcePortalProbeErrorKind
import de.rtr.mobile.domain.IcePortalProbeResult
import de.rtr.mobile.domain.IcePortalStatusLocationSnapshot
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.LiveOverlay
import de.rtr.mobile.domain.McMetrics
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.OnboardGpsValidity
import de.rtr.mobile.domain.OnboardInternetQuality
import de.rtr.mobile.domain.OnboardNextStopSummary
import de.rtr.mobile.domain.OnboardTrainTelemetry
import de.rtr.mobile.domain.ReadyzResponse
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.TripTrajectoryResponse
import de.rtr.mobile.location.GermanRailTraceSimulator
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.LocationProvider
import de.rtr.mobile.location.LocationRequestConfig
import de.rtr.mobile.location.TransferRiskAlert
import de.rtr.mobile.network.IcePortalClient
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
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

private class IceUiLocationProvider : LocationProvider {
    private val _fixes = MutableSharedFlow<LocationFix>(extraBufferCapacity = 8)
    override fun observeFixes(config: LocationRequestConfig): Flow<LocationFix> = _fixes.asSharedFlow()
    override suspend fun getLastKnownFix(allowMock: Boolean): LocationFix? = null
}

private class IceUiPlatformServices(
    var permission: LocationPermissionStatus = LocationPermissionStatus.DENIED,
) : PlatformServices {
    override val isDebug: Boolean = true
    override fun hasLocationPermission(): LocationPermissionStatus = permission
    override suspend fun requestLocationPermission(requireFine: Boolean): LocationPermissionStatus = permission
    override suspend fun requestNotificationPermissionIfNeeded(): Boolean = false
    override fun startTripTrackingService(routeTitle: String, nextStopSummary: String): Boolean = false
    override fun updateTripTrackingNotification(routeTitle: String, nextStopSummary: String) {}
    override fun stopTripTrackingService() {}
    override fun notifyTransferAlert(alert: TransferRiskAlert) {}
    override fun triggerHapticClick() {}
    override fun openExternalUrl(url: String) {}
    override fun syncDynamicShortcuts(corridors: List<SavedCorridor>, hasActivePinnedTrip: Boolean) {}
}

private class StubIcePortalClient(
    var wifiAvailable: Boolean = true,
    var probeProvider: (Long) -> IcePortalProbeResult,
) : IcePortalClient {
    override fun isWifiCandidateAvailable(): Boolean = wifiAvailable
    override suspend fun probe(nowMs: Long): IcePortalProbeResult = probeProvider(nowMs)
    override suspend fun fetchStatusOnly(nowMs: Long): IcePortalStatusLocationSnapshot? =
        probeProvider(nowMs).statusLocation
}

@RunWith(AndroidJUnit4::class)
class IcePortalComposeUiTest {

    @get:Rule
    val composeRule = createComposeRule()

    private companion object {
        val dsCounter = java.util.concurrent.atomic.AtomicInteger(0)
    }

    private fun sampleConnectedProbe(nowMs: Long = BerlinClock.nowMs()): IcePortalProbeResult {
        val nowSec = nowMs / 1000L
        return IcePortalProbeResult(
            connected = true,
            wifiBound = true,
            latencyMs = 92L,
            telemetry = OnboardTrainTelemetry(
                trainLabel = "ICE 881",
                trainType = "ICE",
                trainNumber = "881",
                speedKmh = 187.0,
                gpsValidity = OnboardGpsValidity.VALID,
                internetQuality = OnboardInternetQuality.HIGH,
                tzn = "Tz9007",
                series = "412",
                wagonClass = "SECOND",
                nextStop = OnboardNextStopSummary(
                    name = "Kassel-Wilhelmshöhe",
                    evaNr = "8003200",
                    delayMin = 4,
                    track = "3",
                    trackChanged = false,
                ),
                finalStationName = "München Hbf",
            ),
            anchorStops = listOf(
                IcePortalAnchorStop(
                    name = "Göttingen",
                    evaNr = "8000128",
                    lat = 51.5366,
                    lon = 9.9261,
                    schedDepEpochSec = nowSec - 600L,
                    actualDepEpochSec = nowSec - 480L,
                    isTerminus = false,
                ),
            ),
            statusLocation = IcePortalStatusLocationSnapshot(
                lat = 49.4796,
                lon = 8.4694,
                speedMps = 187.0 / 3.6,
                gpsValid = true,
                observedAtMs = nowMs,
            ),
        )
    }

    private fun buildController(
        iceClient: IcePortalClient,
        departures: List<DepartureItem>,
    ): RtrAppController {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = true)
        val nowSec = BerlinClock.nowMs() / 1000L
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(nowSec)

        val itin = ResilientItinerary(
            id = "dep-ui-ice",
            depMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 10,
            scheduledArrMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 70,
            scheduledDurationMin = 60.0,
            transfers = 0,
            legs = listOf(
                LegInfo(
                    tripId = "trip-ice-881",
                    routeShort = "ICE 881",
                    trainCat = "ICE",
                    fromId = stops.first().stationId,
                    fromName = stops.first().stationName,
                    toId = stops.last().stationId,
                    toName = stops.last().stationName,
                    depMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 10,
                    arrMin = BerlinClock.berlinCurrentMin(BerlinClock.nowMs()) + 70,
                )
            ),
            metrics = McMetrics(hasForecast = false),
        )
        val routeJson = RtrJson.encodeToString(
            RouteApiResponse(
                originName = stops.first().stationName,
                destName = stops.last().stationName,
                date = BerlinClock.berlinTodayISO(),
                itineraries = listOf(itin),
                bestTradeoffId = "dep-ui-ice",
                generations = Generations(1, 1, 1),
                live = LiveOverlay(matchedTrips = 100, delayedTrips = 2, lastRefreshSource = "live:realtime.gtfs.de"),
            )
        )
        val tripJson = RtrJson.encodeToString(
            TripTrajectoryResponse(
                tripId = "trip-ice-881",
                routeShort = "ICE 881",
                trainCat = "ICE",
                originName = stops.first().stationName,
                terminusName = stops.last().stationName,
                totalStops = stops.size,
                stops = stops,
            )
        )
        val nearbyJson = RtrJson.encodeToString(
            listOf(NearbyStationItem("e1:goettingen", "goettingen", "Göttingen", 51.5366, 9.9261, 80.0, 400))
        )
        val stationsJson = RtrJson.encodeToString(
            listOf(StationSearchItem(id = "e1:goettingen", name = "Göttingen", dailyDepartures = 400))
        )
        val depJson = RtrJson.encodeToString(
            DeparturesResponse(
                stationId = "e1:goettingen",
                stationName = "Göttingen",
                lat = 51.5366,
                lon = 9.9261,
                fromTs = nowSec - 1800L,
                windowMin = 180,
                departures = departures,
            )
        )
        val healthJson = RtrJson.encodeToString(HealthResponse(status = "ok", defaultDate = "2026-12-25", ready = true))
        val readyzJson = RtrJson.encodeToString(ReadyzResponse(ready = true, timetableLoaded = true))

        val engine = MockEngine { req ->
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (req.url.encodedPath) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                "/api/trip" -> respond(tripJson, HttpStatusCode.OK, hdr)
                "/api/stations/nearby" -> respond(nearbyJson, HttpStatusCode.OK, hdr)
                "/api/stations" -> respond(stationsJson, HttpStatusCode.OK, hdr)
                "/api/departures" -> respond(depJson, HttpStatusCode.OK, hdr)
                "/api/health" -> respond(healthJson, HttpStatusCode.OK, hdr)
                "/readyz" -> respond(readyzJson, HttpStatusCode.OK, hdr)
                else -> respond("{}", HttpStatusCode.NotFound, hdr)
            }
        }

        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val id = dsCounter.incrementAndGet()
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/ice_ui_$id.preferences_pb".toPath() }
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache("/ice_ui_cache_$id".toPath(), fs)

        return RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = prefsRepo,
            offlineCache = cache,
            locationProvider = IceUiLocationProvider(),
            diagnosticLog = diag,
            platformServices = IceUiPlatformServices(),
            icePortalClient = iceClient,
        ).also { it.start() }
    }

    @Test
    fun modeBWifiOnIceMatchAndNoMatchAndTrajectoryBadgeAt145xFontScale() {
        val nowSec = BerlinClock.nowMs() / 1000L
        val dep = DepartureItem(
            tripId = "trip-ice-881",
            routeShort = "ICE 881",
            trainCat = "ICE",
            terminusName = "München Hbf",
            stopId = "e1:goettingen",
            stopName = "Göttingen",
            stopSeq = 4,
            depSched = nowSec - 600L,
            depRt = nowSec - 480L,
            depDelayMin = 2.0,
            track = "4",
            nextStopName = "Kassel-Wilhelmshöhe",
        )
        val stub = StubIcePortalClient(wifiAvailable = true) { nowMs -> sampleConnectedProbe(nowMs) }
        val controller = buildController(stub, listOf(dep))

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(
                LocalDensity provides Density(density = baseDensity.density, fontScale = 1.45f)
            ) {
                RtrRootApp(controller = controller, reducedMotion = true)
            }
        }

        // 1. Open Mode B sheet -> connected WIFIonICE match
        controller.openModeBSheet(autoIdentify = true)
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Connected to WIFIonICE").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Connected to WIFIonICE").assertIsDisplayed()
        composeRule.onNodeWithText("187 km/h").assertIsDisplayed()
        composeRule.onNodeWithText("Next stop: Kassel-Wilhelmshöhe", substring = true).assertIsDisplayed()
        composeRule.onNodeWithText("Pin & track this train").assertIsDisplayed()
        composeRule.onAllNodesWithText("Cancel").assertCountEquals(0)
        composeRule.onAllNodesWithText("Close").assertCountEquals(0)
        composeRule.onNodeWithContentDescription("Close").assertIsDisplayed()

        val pinBounds = composeRule.onNodeWithText("Pin & track this train").fetchSemanticsNode().boundsInRoot
        assertTrue("Pin CTA must not collapse", pinBounds.width > pinBounds.height)

        // 2. Tap Pin & track -> TripTrajectory shows WIFIonICE badge
        composeRule.onNodeWithText("Pin & track this train").performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Live GPS Trip Overlay").fetchSemanticsNodes().isNotEmpty() &&
                composeRule.onAllNodesWithText("WIFIonICE").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("WIFIonICE").assertIsDisplayed()
        controller.stopTracking()

        // 3. Settings ICE Portal card: Probe connected + unconnected
        controller.selectTab(RtrTab.SETTINGS)
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Onboard Train Wi-Fi (ICE Portal)").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Probe ICE Portal"))
        composeRule.waitForIdle()
        val probeBounds = composeRule.onNodeWithText("Probe ICE Portal").fetchSemanticsNode().boundsInRoot
        assertTrue("Probe ICE Portal button must not collapse", probeBounds.width > probeBounds.height)

        composeRule.onNodeWithText("Probe ICE Portal").performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Bound to TRANSPORT_WIFI").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Onboard GPS / Wi-Fi"))
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Connected").assertIsDisplayed()
        composeRule.onNodeWithText("ICE 881 · Tz9007 (BR 412)").assertIsDisplayed()

        // Switch stub to NO_WIFI_NETWORK and probe again
        stub.wifiAvailable = false
        stub.probeProvider = {
            IcePortalProbeResult(
                connected = false,
                wifiBound = false,
                latencyMs = 0L,
                errorKind = IcePortalProbeErrorKind.NO_WIFI_NETWORK,
            )
        }
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Probe ICE Portal"))
        composeRule.onNodeWithText("Probe ICE Portal").performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Not on train Wi-Fi").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("NO_WIFI_NETWORK"))
        composeRule.waitForIdle()
        composeRule.onNodeWithText("NO_WIFI_NETWORK").assertIsDisplayed()
    }

    @Test
    fun modeBWifiOnIceNoRtrMatchShowsOnboardTelemetryWithoutAbstainError() {
        val stub = StubIcePortalClient(wifiAvailable = true) { nowMs -> sampleConnectedProbe(nowMs) }
        val controller = buildController(stub, emptyList())

        composeRule.setContent {
            val baseDensity = LocalDensity.current
            CompositionLocalProvider(
                LocalDensity provides Density(density = baseDensity.density, fontScale = 1.45f)
            ) {
                RtrRootApp(controller = controller, reducedMotion = true)
            }
        }

        controller.openModeBSheet(autoIdentify = true)
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            composeRule.onAllNodesWithText("Connected to WIFIonICE").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Connected to WIFIonICE").assertIsDisplayed()
        composeRule.onNodeWithText("Detected ICE 881 via WIFIonICE", substring = true).assertIsDisplayed()
        composeRule.onAllNodesWithText("Abstained:", substring = true).assertCountEquals(0)
    }
}
