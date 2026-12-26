package de.rtr.mobile.ui

import de.rtr.mobile.data.OfflineSnapshotCache
import de.rtr.mobile.data.UserPreferencesRepository
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.DeparturesResponse
import de.rtr.mobile.domain.Generations
import de.rtr.mobile.domain.HealthResponse
import de.rtr.mobile.domain.IcePortalAnchorStop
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
import de.rtr.mobile.location.GpsSourceBadge
import de.rtr.mobile.location.GermanRailTraceSimulator
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.LocationProvider
import de.rtr.mobile.location.LocationRequestConfig
import de.rtr.mobile.location.ModeBMatchSource
import de.rtr.mobile.location.TransferRiskAlert
import de.rtr.mobile.network.IcePortalClient
import de.rtr.mobile.network.LiveSyncEngine
import de.rtr.mobile.network.MutableEndpointProvider
import de.rtr.mobile.network.RedactedDiagnosticLog
import de.rtr.mobile.network.RtrApiClient
import de.rtr.mobile.network.RtrJson
import de.rtr.mobile.network.createRtrHttpClient
import de.rtr.mobile.ui.state.LocationPermissionStatus
import de.rtr.mobile.ui.state.PlatformServices
import de.rtr.mobile.ui.state.RtrAppController
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.encodeToString
import okio.Path.Companion.toPath
import okio.fakefilesystem.FakeFileSystem
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

private class ChallengerLocationProvider : LocationProvider {
    private val _fixes = MutableSharedFlow<LocationFix>(extraBufferCapacity = 16)
    var lastKnown: LocationFix? = null
    suspend fun emit(fix: LocationFix) = _fixes.emit(fix)
    override fun observeFixes(config: LocationRequestConfig): Flow<LocationFix> = _fixes.asSharedFlow()
    override suspend fun getLastKnownFix(allowMock: Boolean): LocationFix? = lastKnown
}

private class ChallengerPlatformServices(
    override val isDebug: Boolean = true,
    var locationPermission: LocationPermissionStatus = LocationPermissionStatus.GRANTED_FINE,
) : PlatformServices {
    override fun hasLocationPermission(): LocationPermissionStatus = locationPermission
    override suspend fun requestLocationPermission(requireFine: Boolean): LocationPermissionStatus = locationPermission
    override suspend fun requestNotificationPermissionIfNeeded(): Boolean = true
    override fun startTripTrackingService(routeTitle: String, nextStopSummary: String): Boolean = true
    override fun updateTripTrackingNotification(routeTitle: String, nextStopSummary: String) {}
    override fun stopTripTrackingService() {}
    override fun notifyTransferAlert(alert: TransferRiskAlert) {}
    override fun triggerHapticClick() {}
    override fun openExternalUrl(url: String) {}
    override fun syncDynamicShortcuts(corridors: List<SavedCorridor>, hasActivePinnedTrip: Boolean) {}
}

@OptIn(ExperimentalCoroutinesApi::class)
class IcePortalControllerChallengerTest {

    private companion object {
        var dsCounter = 0
    }

    private suspend fun awaitCondition(timeoutMs: Long = 5_000L, check: () -> Boolean) {
        var elapsed = 0L
        while (!check() && elapsed < timeoutMs) {
            delay(20L)
            elapsed += 20L
        }
    }

    private fun sampleIce881Probe(nowMs: Long = BerlinClock.nowMs()): IcePortalProbeResult {
        val nowSec = nowMs / 1000L
        return IcePortalProbeResult(
            connected = true,
            wifiBound = true,
            latencyMs = 45L,
            telemetry = OnboardTrainTelemetry(
                trainLabel = "ICE 881",
                trainType = "ICE",
                trainNumber = "881",
                speedKmh = 180.0,
                gpsValidity = OnboardGpsValidity.VALID,
                internetQuality = OnboardInternetQuality.HIGH,
                nextStop = OnboardNextStopSummary(name = "Kassel-Wilhelmshöhe", evaNr = "8003200"),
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
                lat = 51.40,
                lon = 9.48,
                speedMps = 50.0,
                gpsValid = true,
                observedAtMs = nowMs,
            ),
        )
    }

    private fun buildController(
        scope: CoroutineScope,
        iceClient: IcePortalClient,
        platform: ChallengerPlatformServices = ChallengerPlatformServices(),
        locProvider: ChallengerLocationProvider = ChallengerLocationProvider(),
    ): RtrAppController {
        val fs = FakeFileSystem()
        val diag = RedactedDiagnosticLog()
        val endpoint = MutableEndpointProvider(isDebug = true)
        val nowSec = BerlinClock.nowMs() / 1000L
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(nowSec)
        val itin = ResilientItinerary(
            id = "dep-ice-1",
            depMin = 600,
            scheduledArrMin = 710,
            scheduledDurationMin = 110.0,
            transfers = 1,
            legs = listOf(
                LegInfo(
                    tripId = "trip-ice-881",
                    routeShort = "ICE 881",
                    trainCat = "ICE",
                    fromId = stops.first().stationId,
                    fromName = stops.first().stationName,
                    toId = stops[1].stationId,
                    toName = stops[1].stationName,
                    depMin = 600,
                    arrMin = 635,
                ),
                LegInfo(
                    tripId = "trip-re-1",
                    routeShort = "RE 1",
                    trainCat = "RE",
                    fromId = stops[1].stationId,
                    fromName = stops[1].stationName,
                    toId = stops.last().stationId,
                    toName = stops.last().stationName,
                    depMin = 645,
                    arrMin = 710,
                ),
            ),
            metrics = McMetrics(hasForecast = false),
        )
        val routeJson = RtrJson.encodeToString(
            RouteApiResponse(
                originName = stops.first().stationName,
                destName = stops.last().stationName,
                date = BerlinClock.berlinTodayISO(),
                itineraries = listOf(itin),
                bestTradeoffId = "dep-ice-1",
                generations = Generations(1, 1, 1),
                live = LiveOverlay(matchedTrips = 10),
            )
        )
        val trip1Json = RtrJson.encodeToString(
            TripTrajectoryResponse("trip-ice-881", routeShort = "ICE 881", trainCat = "ICE", originName = stops.first().stationName, terminusName = "München Hbf", totalStops = stops.size, stops = stops)
        )
        val trip2Json = RtrJson.encodeToString(
            TripTrajectoryResponse("trip-re-1", routeShort = "RE 1", trainCat = "RE", originName = stops[1].stationName, terminusName = stops.last().stationName, totalStops = 2, stops = stops.drop(1).take(2))
        )
        val nearbyJson = RtrJson.encodeToString(listOf(NearbyStationItem("e1:goe", "goe", "Göttingen", 51.5366, 9.9261, 40.0, 400)))
        val stationsJson = RtrJson.encodeToString(listOf(StationSearchItem(id = "e1:goe", name = "Göttingen", dailyDepartures = 400)))
        val depJson = RtrJson.encodeToString(
            DeparturesResponse(
                stationId = "e1:goe",
                stationName = "Göttingen",
                fromTs = nowSec - 1800L,
                windowMin = 180,
                departures = listOf(
                    DepartureItem(
                        tripId = "trip-ice-881",
                        routeShort = "ICE 881",
                        trainCat = "ICE",
                        terminusName = "München Hbf",
                        stopId = "e1:goe",
                        stopName = "Göttingen",
                        stopSeq = 1,
                        depSched = nowSec - 600L,
                    )
                ),
            )
        )
        val engine = MockEngine { req ->
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (req.url.encodedPath) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                "/api/trip" -> respond(if (req.url.parameters["trip_id"] == "trip-re-1") trip2Json else trip1Json, HttpStatusCode.OK, hdr)
                "/api/stations/nearby" -> respond(nearbyJson, HttpStatusCode.OK, hdr)
                "/api/stations" -> respond(stationsJson, HttpStatusCode.OK, hdr)
                "/api/departures" -> respond(depJson, HttpStatusCode.OK, hdr)
                "/api/health" -> respond(RtrJson.encodeToString(HealthResponse(status = "ok", defaultDate = "2026-12-26", ready = true)), HttpStatusCode.OK, hdr)
                "/readyz" -> respond(RtrJson.encodeToString(ReadyzResponse(ready = true, timetableLoaded = true)), HttpStatusCode.OK, hdr)
                else -> respond("{}", HttpStatusCode.NotFound, hdr)
            }
        }
        val apiClient = RtrApiClient(endpoint, createRtrHttpClient(engine), diag)
        val liveSync = LiveSyncEngine(apiClient, endpoint, scope, diagnosticLog = diag)
        val id = ++dsCounter
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/chal_ctrl_$id.preferences_pb".toPath() }
        return RtrAppController(
            scope = scope,
            apiClient = apiClient,
            endpointProvider = endpoint,
            liveSync = liveSync,
            prefsRepo = UserPreferencesRepository(ds, isDebug = true),
            offlineCache = OfflineSnapshotCache("/chal_cache_$id".toPath(), fs),
            locationProvider = locProvider,
            diagnosticLog = diag,
            platformServices = platform,
            icePortalClient = iceClient,
        )
    }

    @Test
    fun rapidProbeIcePortalDoubleTapOnlyFiresSingleInFlightProbe() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val childScope = CoroutineScope(SupervisorJob() + dispatcher)
        val gate = CompletableDeferred<Unit>()
        var probeCount = 0
        val fakeClient = object : IcePortalClient {
            override fun isWifiCandidateAvailable(): Boolean = true
            override suspend fun probe(nowMs: Long): IcePortalProbeResult {
                probeCount++
                gate.await()
                return sampleIce881Probe(nowMs)
            }
            override suspend fun fetchStatusOnly(nowMs: Long): IcePortalStatusLocationSnapshot? = null
        }
        val controller = buildController(childScope, fakeClient)
        try {
            // Double-tap before dispatcher runs the launched coroutine
            controller.probeIcePortal()
            controller.probeIcePortal()
            runCurrent()
            assertEquals(1, probeCount, "Double-tapping probeIcePortal() must NOT start two concurrent probes")

            gate.complete(Unit)
            runCurrent()
            assertFalse(controller.state.value.icePortalDiagnostics.checking)
            assertNotNull(controller.state.value.icePortalDiagnostics.result)
        } finally {
            childScope.cancel()
        }
    }

    @Test
    fun rapidModeBOpenDismissMidProbeReopenCancellationSafety() = runBlocking {
        val childScope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val firstStarted = CompletableDeferred<Unit>()
        val firstGate = CompletableDeferred<Unit>()
        val secondGate = CompletableDeferred<Unit>()
        var callNum = 0
        val fakeClient = object : IcePortalClient {
            override fun isWifiCandidateAvailable(): Boolean = true
            override suspend fun probe(nowMs: Long): IcePortalProbeResult {
                val n = ++callNum
                if (n == 1) {
                    firstStarted.complete(Unit)
                    firstGate.await()
                } else {
                    secondGate.await()
                }
                return sampleIce881Probe(nowMs)
            }
            override suspend fun fetchStatusOnly(nowMs: Long): IcePortalStatusLocationSnapshot? = null
        }
        val controller = buildController(childScope, fakeClient)
        try {
            controller.openModeBSheet(autoIdentify = true)
            firstStarted.await()
            assertTrue(controller.state.value.modeB.visible)
            assertTrue(controller.state.value.modeB.checkingOnboardWifi)

            // Dismiss mid-probe
            controller.closeModeBSheet()
            assertFalse(controller.state.value.modeB.visible)
            firstGate.complete(Unit)
            delay(50L)
            assertFalse(controller.state.value.modeB.visible)
            assertNull(controller.state.value.modeB.result)

            // Reopen and succeed cleanly
            controller.openModeBSheet(autoIdentify = true)
            assertTrue(controller.state.value.modeB.visible)
            secondGate.complete(Unit)
            awaitCondition { controller.state.value.modeB.result != null }
            assertTrue(controller.state.value.modeB.visible)
            assertEquals(ModeBMatchSource.WIFI_ON_ICE, controller.state.value.modeB.result?.matchSource)
            assertEquals("trip-ice-881", controller.state.value.modeB.result?.primaryMatch?.departure?.tripId)
        } finally {
            childScope.cancel()
        }
    }

    @Test
    fun trackingLifecycleWifiActiveSwitchLegMismatchCellularFallbackStopTracking() = runBlocking {
        val childScope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val locProvider = ChallengerLocationProvider()
        val platform = ChallengerPlatformServices(locationPermission = LocationPermissionStatus.GRANTED_FINE)
        var wifiAvailable = true
        var probeCalls = 0
        var statusCalls = 0

        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(BerlinClock.nowMs() / 1000L)
        val midLat = (stops[0].lat!! + stops[1].lat!!) / 2.0
        val midLon = (stops[0].lon!! + stops[1].lon!!) / 2.0

        val fakeClient = object : IcePortalClient {
            override fun isWifiCandidateAvailable(): Boolean = wifiAvailable
            override suspend fun probe(nowMs: Long): IcePortalProbeResult {
                probeCalls++
                return sampleIce881Probe(nowMs).copy(
                    statusLocation = IcePortalStatusLocationSnapshot(midLat, midLon, 50.0, true, nowMs)
                )
            }
            override suspend fun fetchStatusOnly(nowMs: Long): IcePortalStatusLocationSnapshot? {
                statusCalls++
                return IcePortalStatusLocationSnapshot(midLat, midLon, 52.0, true, nowMs)
            }
        }
        val controller = buildController(childScope, fakeClient, platform, locProvider)
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }
            val itin = assertNotNull(controller.state.value.planner.routeData?.itineraries?.firstOrNull())

            // 1. Start tracking -> WIFIonICE active on Leg 0 (ICE 881)
            controller.startTrackingItinerary(itin)
            awaitCondition { controller.state.value.tracking?.progress?.sourceBadge == GpsSourceBadge.ONBOARD_WIFI }
            assertEquals(GpsSourceBadge.ONBOARD_WIFI, controller.state.value.tracking?.progress?.sourceBadge)

            // 2. Switch active leg to Leg 1 (RE 1) -> WIFIonICE reports ICE 881 (train mismatch!)
            controller.markBoardedNextTrain()
            assertEquals(1, controller.state.value.tracking?.progress?.activeLegIndex)
            assertEquals(GpsSourceBadge.LIVE_ONLY, controller.state.value.tracking?.progress?.sourceBadge)

            // 3. Cellular / phone GPS fallback takes over cleanly
            wifiAvailable = false
            val leg2Origin = stops[1]
            val tCellular = BerlinClock.nowMs()
            locProvider.emit(LocationFix(leg2Origin.lat!!, leg2Origin.lon!!, accuracyM = 10.0, speedMps = 0.5, timestampMs = tCellular, isMock = true))
            awaitCondition { controller.state.value.tracking?.progress?.sourceBadge == GpsSourceBadge.GPS_LIVE }
            assertEquals(GpsSourceBadge.GPS_LIVE, controller.state.value.tracking?.progress?.sourceBadge)

            // 4. stopTracking cancels all jobs and stops polling
            val probesBeforeStop = probeCalls
            val statusBeforeStop = statusCalls
            controller.stopTracking()
            assertNull(controller.state.value.tracking)
            delay(50L)
            assertEquals(probesBeforeStop, probeCalls)
            assertEquals(statusBeforeStop, statusCalls)
        } finally {
            childScope.cancel()
        }
    }
}
