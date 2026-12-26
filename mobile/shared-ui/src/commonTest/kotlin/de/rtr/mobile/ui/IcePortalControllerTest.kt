package de.rtr.mobile.ui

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
import de.rtr.mobile.location.AbstainReason
import de.rtr.mobile.location.GpsSourceBadge
import de.rtr.mobile.location.GermanRailTraceSimulator
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.LocationProvider
import de.rtr.mobile.location.LocationRequestConfig
import de.rtr.mobile.location.ModeBMatchSource
import de.rtr.mobile.location.TrackingState
import de.rtr.mobile.location.TransferRiskAlert
import de.rtr.mobile.network.DiagnosticCategory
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

private class IceFakeLocationProvider : LocationProvider {
    private val _fixes = MutableSharedFlow<LocationFix>(extraBufferCapacity = 16)
    var lastKnown: LocationFix? = null

    override fun observeFixes(config: LocationRequestConfig): Flow<LocationFix> = _fixes.asSharedFlow()
    override suspend fun getLastKnownFix(allowMock: Boolean): LocationFix? = lastKnown
}

private class IceTestPlatformServices(
    override val isDebug: Boolean = true,
    var locationPermission: LocationPermissionStatus = LocationPermissionStatus.DENIED,
) : PlatformServices {
    var locationPermissionRequestCount = 0
    override fun hasLocationPermission(): LocationPermissionStatus = locationPermission
    override suspend fun requestLocationPermission(requireFine: Boolean): LocationPermissionStatus {
        locationPermissionRequestCount++
        return locationPermission
    }
    override suspend fun requestNotificationPermissionIfNeeded(): Boolean = true
    override fun startTripTrackingService(routeTitle: String, nextStopSummary: String): Boolean = false
    override fun updateTripTrackingNotification(routeTitle: String, nextStopSummary: String) {}
    override fun stopTripTrackingService() {}
    override fun notifyTransferAlert(alert: TransferRiskAlert) {}
    override fun triggerHapticClick() {}
    override fun openExternalUrl(url: String) {}
    override fun syncDynamicShortcuts(corridors: List<SavedCorridor>, hasActivePinnedTrip: Boolean) {}
}

private class FakeIcePortalClient(
    var wifiAvailable: Boolean = true,
    var probeHandler: suspend (Long) -> IcePortalProbeResult = {
        IcePortalProbeResult(
            connected = false,
            wifiBound = false,
            latencyMs = 0L,
            errorKind = IcePortalProbeErrorKind.NO_WIFI_NETWORK,
        )
    },
    var statusHandler: suspend (Long) -> IcePortalStatusLocationSnapshot? = { null },
) : IcePortalClient {
    var probeCalls = 0
    var statusCalls = 0

    override fun isWifiCandidateAvailable(): Boolean = wifiAvailable

    override suspend fun probe(nowMs: Long): IcePortalProbeResult {
        probeCalls++
        return probeHandler(nowMs)
    }

    override suspend fun fetchStatusOnly(nowMs: Long): IcePortalStatusLocationSnapshot? {
        statusCalls++
        return statusHandler(nowMs)
    }
}

class IcePortalControllerTest {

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

    private fun sampleIce881Probe(
        trainLabel: String = "ICE 881",
        trainNumber: String = "881",
        speedKmh: Double = 187.0,
        gpsValid: Boolean = true,
        lat: Double? = 51.40,
        lon: Double? = 9.48,
        nowMs: Long = BerlinClock.nowMs(),
    ): IcePortalProbeResult {
        val nowSec = nowMs / 1000L
        return IcePortalProbeResult(
            connected = true,
            wifiBound = true,
            latencyMs = 84L,
            telemetry = OnboardTrainTelemetry(
                trainLabel = trainLabel,
                trainType = "ICE",
                trainNumber = trainNumber,
                speedKmh = speedKmh,
                gpsValidity = if (gpsValid) OnboardGpsValidity.VALID else OnboardGpsValidity.INVALID,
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
                IcePortalAnchorStop(
                    name = "Kassel-Wilhelmshöhe",
                    evaNr = "8003200",
                    lat = 51.3125,
                    lon = 9.4465,
                    schedDepEpochSec = nowSec + 300L,
                    actualDepEpochSec = nowSec + 420L,
                    isTerminus = false,
                ),
            ),
            statusLocation = IcePortalStatusLocationSnapshot(
                lat = lat,
                lon = lon,
                speedMps = speedKmh / 3.6,
                gpsValid = gpsValid,
                observedAtMs = nowMs,
            ),
        )
    }

    private fun createTestEnv(
        iceClient: IcePortalClient,
        platform: IceTestPlatformServices = IceTestPlatformServices(),
        locProvider: IceFakeLocationProvider = IceFakeLocationProvider(),
        departuresForLookup: List<DepartureItem>? = null,
    ): Triple<RtrAppController, CoroutineScope, RedactedDiagnosticLog> {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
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
                live = LiveOverlay(matchedTrips = 100, delayedTrips = 5, lastRefreshSource = "live:realtime.gtfs.de"),
            )
        )
        val trip1Json = RtrJson.encodeToString(
            TripTrajectoryResponse(
                tripId = "trip-ice-881",
                routeShort = "ICE 881",
                trainCat = "ICE",
                originName = stops.first().stationName,
                terminusName = "München Hbf",
                totalStops = stops.size,
                stops = stops,
            )
        )
        val trip2Json = RtrJson.encodeToString(
            TripTrajectoryResponse(
                tripId = "trip-re-1",
                routeShort = "RE 1",
                trainCat = "RE",
                originName = stops[1].stationName,
                terminusName = stops.last().stationName,
                totalStops = 2,
                stops = stops.drop(1).take(2),
            )
        )
        val nearbyJson = RtrJson.encodeToString(
            listOf(
                NearbyStationItem(
                    id = "e1:goettingen",
                    anchorStopId = "goettingen",
                    name = "Göttingen",
                    lat = 51.5366,
                    lon = 9.9261,
                    distanceM = 95.0,
                    departureCount = 400,
                )
            )
        )
        val stationsJson = RtrJson.encodeToString(
            listOf(
                StationSearchItem(
                    id = "e1:goettingen",
                    name = "Göttingen",
                    dailyDepartures = 400,
                    lat = 51.5366,
                    lon = 9.9261,
                )
            )
        )
        val deps = departuresForLookup ?: listOf(
            DepartureItem(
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
                nextStopLat = 51.3125,
                nextStopLon = 9.4465,
                nextArrSched = nowSec + 300L,
            )
        )
        val depJson = RtrJson.encodeToString(
            DeparturesResponse(
                stationId = "e1:goettingen",
                stationName = "Göttingen",
                lat = 51.5366,
                lon = 9.9261,
                fromTs = nowSec - 1800L,
                windowMin = 180,
                departures = deps,
            )
        )
        val healthJson = RtrJson.encodeToString(HealthResponse(status = "ok", defaultDate = "2026-12-25", ready = true))
        val readyzJson = RtrJson.encodeToString(ReadyzResponse(ready = true, timetableLoaded = true))

        val engine = MockEngine { req ->
            val hdr = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
            when (req.url.encodedPath) {
                "/api/route" -> respond(routeJson, HttpStatusCode.OK, hdr)
                "/api/trip" -> {
                    val tid = req.url.parameters["trip_id"]
                    if (tid == "trip-re-1") respond(trip2Json, HttpStatusCode.OK, hdr)
                    else respond(trip1Json, HttpStatusCode.OK, hdr)
                }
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
        val id = ++dsCounter
        val ds = UserPreferencesRepository.createDataStore(fs, scope) { "/ice_ctrl_$id.preferences_pb".toPath() }
        val prefsRepo = UserPreferencesRepository(ds, isDebug = true)
        val cache = OfflineSnapshotCache("/ice_cache_$id".toPath(), fs)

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
            icePortalClient = iceClient,
        )
        return Triple(controller, scope, diag)
    }

    @Test
    fun modeBWifiOnIceFastPathWorksWithDeniedLocationPermission() = runBlocking {
        val platform = IceTestPlatformServices(locationPermission = LocationPermissionStatus.DENIED)
        val fakeClient = FakeIcePortalClient(
            wifiAvailable = true,
            probeHandler = { nowMs -> sampleIce881Probe(nowMs = nowMs) },
        )
        val (controller, scope, diag) = createTestEnv(fakeClient, platform)
        try {
            controller.openModeBSheet(autoIdentify = true)
            awaitCondition { controller.state.value.modeB.result != null }

            val mb = controller.state.value.modeB
            assertTrue(mb.visible)
            assertFalse(mb.awaitingPermission)
            assertFalse(mb.loading)
            assertFalse(mb.checkingOnboardWifi)
            assertNull(mb.error)
            assertEquals(0, platform.locationPermissionRequestCount)

            val res = mb.result!!
            assertEquals(ModeBMatchSource.WIFI_ON_ICE, res.matchSource)
            assertEquals("ICE 881", res.onboardTelemetry?.trainLabel)
            assertNotNull(res.primaryMatch)
            assertEquals("trip-ice-881", res.primaryMatch?.departure?.tripId)
            assertTrue(diag.snapshot.value.any { it.category == DiagnosticCategory.ONBOARD_WIFI && it.summary.contains("ICE 881") })
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun modeBWifiOnIceFallsBackToGpsWhenProbeFails() = runBlocking {
        val platform = IceTestPlatformServices(locationPermission = LocationPermissionStatus.DENIED)
        val fakeClient = FakeIcePortalClient(
            wifiAvailable = true,
            probeHandler = {
                IcePortalProbeResult(
                    connected = false,
                    wifiBound = true,
                    latencyMs = 1500L,
                    errorKind = IcePortalProbeErrorKind.TIMEOUT,
                )
            },
        )
        val (controller, scope, _) = createTestEnv(fakeClient, platform)
        try {
            controller.openModeBSheet(autoIdentify = true)
            awaitCondition { !controller.state.value.modeB.loading && controller.state.value.modeB.error != null }

            assertEquals(1, fakeClient.probeCalls)
            assertEquals(1, platform.locationPermissionRequestCount)
            assertFalse(controller.state.value.modeB.checkingOnboardWifi)
            assertEquals("Location permission is required to match nearby trains.", controller.state.value.modeB.error)

            // Also verify injected GPS fixes work directly without touching ICE Portal
            val nowMs = BerlinClock.nowMs()
            controller.runModeBIdentification(
                listOf(
                    LocationFix(51.5366, 9.9261, 10.0, speedMps = 0.2, timestampMs = nowMs - 10_000L, isMock = true),
                    LocationFix(51.5366, 9.9261, 10.0, speedMps = 0.3, timestampMs = nowMs, isMock = true),
                )
            )
            awaitCondition { controller.state.value.modeB.result != null }
            assertEquals(ModeBMatchSource.GPS, controller.state.value.modeB.result?.matchSource)
            assertEquals(AbstainReason.STATIONARY_AT_HUB, controller.state.value.modeB.result?.abstainReason)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun modeBWifiOnIceShowsTelemetryEvenWhenRtrReturnsNoMatch() = runBlocking {
        val fakeClient = FakeIcePortalClient(
            wifiAvailable = true,
            probeHandler = { nowMs -> sampleIce881Probe(nowMs = nowMs) },
        )
        val (controller, scope, _) = createTestEnv(
            iceClient = fakeClient,
            departuresForLookup = emptyList(),
        )
        try {
            controller.openModeBSheet(autoIdentify = true)
            awaitCondition { controller.state.value.modeB.result != null }

            val res = controller.state.value.modeB.result!!
            assertEquals(ModeBMatchSource.WIFI_ON_ICE, res.matchSource)
            assertNotNull(res.onboardTelemetry)
            assertEquals("ICE 881", res.onboardTelemetry?.trainLabel)
            assertNull(res.primaryMatch)
            assertNull(res.abstainReason)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun settingsProbeIcePortalUpdatesDiagnosticsState() = runBlocking {
        var nextResult = sampleIce881Probe()
        val fakeClient = FakeIcePortalClient(
            wifiAvailable = true,
            probeHandler = { nextResult },
        )
        val (controller, scope, _) = createTestEnv(fakeClient)
        try {
            assertFalse(controller.state.value.icePortalDiagnostics.checking)
            assertNull(controller.state.value.icePortalDiagnostics.result)

            controller.probeIcePortal()
            awaitCondition { !controller.state.value.icePortalDiagnostics.checking && controller.state.value.icePortalDiagnostics.result != null }

            val connectedDiag = controller.state.value.icePortalDiagnostics.result!!
            assertTrue(connectedDiag.connected)
            assertTrue(connectedDiag.wifiBound)
            assertEquals("ICE 881", connectedDiag.telemetry?.trainLabel)

            nextResult = IcePortalProbeResult(
                connected = false,
                wifiBound = false,
                latencyMs = 0L,
                errorKind = IcePortalProbeErrorKind.NO_WIFI_NETWORK,
            )
            controller.probeIcePortal()
            awaitCondition { controller.state.value.icePortalDiagnostics.result?.connected == false }
            assertEquals(IcePortalProbeErrorKind.NO_WIFI_NETWORK, controller.state.value.icePortalDiagnostics.result?.errorKind)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun pinnedTripOnboardLoopRefinesProgressOnlyForMatchingActiveLegEvenWhenLocationDenied() = runBlocking {
        val platform = IceTestPlatformServices(locationPermission = LocationPermissionStatus.DENIED)
        val stops = GermanRailTraceSimulator.sampleMannheimStuttgartUlmStops(BerlinClock.nowMs() / 1000L)
        val midLat = (stops[0].lat!! + stops[1].lat!!) / 2.0
        val midLon = (stops[0].lon!! + stops[1].lon!!) / 2.0

        var onboardLabel = "ICE 999"
        val fakeClient = FakeIcePortalClient(
            wifiAvailable = true,
            probeHandler = { nowMs ->
                sampleIce881Probe(
                    trainLabel = onboardLabel,
                    trainNumber = onboardLabel.substringAfter(' '),
                    speedKmh = 160.0,
                    gpsValid = true,
                    lat = midLat,
                    lon = midLon,
                    nowMs = nowMs,
                )
            },
        )
        val (controller, scope, _) = createTestEnv(fakeClient, platform)
        try {
            controller.start()
            awaitCondition { controller.state.value.planner.routeData != null }

            // Start tracking with DENIED location permission while onboard train is a DIFFERENT train (ICE 999)
            val itin = controller.state.value.planner.routeData!!.itineraries.first()
            controller.startTrackingItinerary(itin)
            awaitCondition { controller.state.value.tracking != null && fakeClient.probeCalls >= 1 }

            val mismatched = controller.state.value.tracking!!
            assertEquals(GpsSourceBadge.LIVE_ONLY, mismatched.progress?.sourceBadge)
            assertEquals("Location permission denied — running in live-only timetable mode.", mismatched.statusNote)

            // Stop and restart on matching train ICE 881
            controller.stopTracking()
            onboardLabel = "ICE 881"
            controller.startTrackingItinerary(itin)
            awaitCondition { controller.state.value.tracking?.progress?.sourceBadge == GpsSourceBadge.ONBOARD_WIFI }

            val matched = controller.state.value.tracking!!
            assertEquals(GpsSourceBadge.ONBOARD_WIFI, matched.progress?.sourceBadge)
            assertEquals(TrackingState.IN_TRANSIT, matched.progress?.state)
            assertNull(matched.statusNote)

            // Advance to leg 1 (RE 1): tracker switches activeLegIndex to 1 -> ICE 881 must NOT match RE 1
            controller.markBoardedNextTrain()
            assertEquals(1, controller.state.value.tracking?.progress?.activeLegIndex)
            assertEquals(GpsSourceBadge.LIVE_ONLY, controller.state.value.tracking?.progress?.sourceBadge)

            controller.stopTracking()
        } finally {
            scope.cancel()
        }
    }
}
