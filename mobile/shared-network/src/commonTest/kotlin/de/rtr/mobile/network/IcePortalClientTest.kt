package de.rtr.mobile.network

import de.rtr.mobile.domain.IcePortalProbeErrorKind
import de.rtr.mobile.domain.OnboardGpsValidity
import de.rtr.mobile.domain.OnboardInternetQuality
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.client.plugins.HttpRequestTimeoutException
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class IcePortalClientTest {
    private val jsonHeaders = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())
    private val htmlHeaders = headersOf(HttpHeaders.ContentType, ContentType.Text.Html.toString())

    @Test
    fun decodesValidStatusAndGeocoordinatesTripAndRedactsDiagnostics() = runTest {
        val statusJson = readTestFixture("iceportal_status_valid.json")
        val tripJson = readTestFixture("iceportal_trip_geocoordinates.json")
        val log = RedactedDiagnosticLog()

        val engine = MockEngine { request ->
            when (request.url.encodedPath) {
                "/api1/rs/status" -> respond(statusJson, HttpStatusCode.OK, jsonHeaders)
                "/api1/rs/tripInfo/trip" -> respond(tripJson, HttpStatusCode.OK, jsonHeaders)
                else -> respond("{}", HttpStatusCode.NotFound, jsonHeaders)
            }
        }
        val client = DefaultIcePortalClient(
            transport = createKtorIcePortalTransport(engine, wifiAvailable = true),
            diagnosticLog = log,
        )

        assertTrue(client.isWifiCandidateAvailable())
        val result = client.probe(nowMs = 1_766_750_000_000L)
        assertTrue(result.connected)
        assertTrue(result.wifiBound)
        assertNull(result.errorKind)

        val telemetry = assertNotNull(result.telemetry)
        assertEquals("ICE 881", telemetry.trainLabel)
        assertEquals("Tz9007", telemetry.tzn)
        assertEquals("412", telemetry.series)
        assertEquals("SECOND", telemetry.wagonClass)
        assertEquals(247.5, telemetry.speedKmh!!, 0.01)
        assertEquals(OnboardGpsValidity.VALID, telemetry.gpsValidity)
        assertEquals(OnboardInternetQuality.HIGH, telemetry.internetQuality)
        assertEquals("Hannover Hbf", telemetry.nextStop?.name)
        assertEquals("8000152", telemetry.nextStop?.evaNr)
        assertEquals(5, telemetry.nextStop?.delayMin)
        assertEquals("9", telemetry.nextStop?.track)
        assertTrue(telemetry.nextStop?.trackChanged == true)
        assertEquals("München Hbf", telemetry.finalStationName)

        assertEquals(3, result.anchorStops.size)
        assertEquals("Berlin Hbf", result.anchorStops[0].name)
        assertEquals(52.525592, result.anchorStops[0].lat!!, 1e-6)
        assertFalse(result.anchorStops[0].isTerminus)
        assertTrue(result.anchorStops.last().isTerminus)

        val statusLoc = assertNotNull(result.statusLocation)
        assertTrue(statusLoc.gpsValid)
        assertEquals(52.37675, statusLoc.lat!!, 1e-5)
        assertEquals(9.74102, statusLoc.lon!!, 1e-5)

        // Privacy check: RedactedDiagnosticLog must never record raw lat/lon/speed/JSON.
        val entries = log.snapshot.value
        assertEquals(1, entries.size)
        assertEquals(DiagnosticCategory.ONBOARD_WIFI, entries[0].category)
        assertTrue("ICE 881" in entries[0].summary)
        assertFalse("52.37675" in entries[0].summary)
        assertFalse("9.74102" in entries[0].summary)
        assertFalse("247.5" in entries[0].summary)
        assertFalse("serviceLevel" in entries[0].summary)
    }

    @Test
    fun decodesInvalidGpsAndCoordinateAndTrackObjectFixture() = runTest {
        val statusJson = readTestFixture("iceportal_status_invalid_gps.json")
        val tripJson = readTestFixture("iceportal_trip_coordinate.json")

        val engine = MockEngine { request ->
            when (request.url.encodedPath) {
                "/api1/rs/status" -> respond(statusJson, HttpStatusCode.OK, jsonHeaders)
                "/api1/rs/tripInfo/trip" -> respond(tripJson, HttpStatusCode.OK, jsonHeaders)
                else -> respond("{}", HttpStatusCode.NotFound, jsonHeaders)
            }
        }
        val client = DefaultIcePortalClient(createKtorIcePortalTransport(engine))
        val result = client.probe(nowMs = 1_766_750_120_000L)

        assertTrue(result.connected)
        val telemetry = assertNotNull(result.telemetry)
        assertEquals("ICE 541/551", telemetry.trainLabel)
        assertEquals(OnboardGpsValidity.INVALID, telemetry.gpsValidity)
        assertEquals(OnboardInternetQuality.LOW, telemetry.internetQuality)
        assertEquals(248.4, telemetry.speedKmh!!, 0.01)
        assertEquals("Erfurt Hbf", telemetry.nextStop?.name)
        assertEquals("2", telemetry.nextStop?.track)
        assertTrue(telemetry.nextStop?.trackChanged == true)

        val statusLoc = assertNotNull(result.statusLocation)
        assertFalse(statusLoc.gpsValid)
        assertNull(statusLoc.lat)
        assertNull(statusLoc.lon)
        assertEquals(248.4 / 3.6, statusLoc.speedMps!!, 0.01)

        // Check fetchStatusOnly returns invalid-GPS odometry snapshot too
        val snapOnly = client.fetchStatusOnly(nowMs = 1_766_750_120_000L)
        assertNotNull(snapOnly)
        assertFalse(snapOnly.gpsValid)
        assertEquals(248.4 / 3.6, snapOnly.speedMps!!, 0.01)
    }

    @Test
    fun rejectsCaptivePortalHtmlAndEmptyOrProxyJson() = runTest {
        val html = readTestFixture("iceportal_captive_portal.html")
        val htmlEngine = MockEngine { respond(html, HttpStatusCode.OK, htmlHeaders) }
        val htmlClient = DefaultIcePortalClient(createKtorIcePortalTransport(htmlEngine))
        val htmlRes = htmlClient.probe()
        assertFalse(htmlRes.connected)
        assertEquals(IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON, htmlRes.errorKind)

        val emptyJsonEngine = MockEngine { respond("{}", HttpStatusCode.OK, jsonHeaders) }
        val emptyJsonClient = DefaultIcePortalClient(createKtorIcePortalTransport(emptyJsonEngine))
        val emptyRes = emptyJsonClient.probe()
        assertFalse(emptyRes.connected)
        assertEquals(IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON, emptyRes.errorKind)
        assertNull(emptyJsonClient.fetchStatusOnly())

        val proxyErrorEngine = MockEngine {
            respond("""{"error":"portal_login_required","status":"ok"}""", HttpStatusCode.OK, jsonHeaders)
        }
        val proxyClient = DefaultIcePortalClient(createKtorIcePortalTransport(proxyErrorEngine))
        val proxyRes = proxyClient.probe()
        assertFalse(proxyRes.connected)
        assertEquals(IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON, proxyRes.errorKind)
    }

    @Test
    fun mapsHttpTimeoutDnsTlsAndNoWifiErrors() = runTest {
        val noWifiClient = DefaultIcePortalClient(
            createKtorIcePortalTransport(MockEngine { respond("{}", HttpStatusCode.OK) }, wifiAvailable = false),
        )
        assertFalse(noWifiClient.isWifiCandidateAvailable())
        val noWifiRes = noWifiClient.probe()
        assertFalse(noWifiRes.connected)
        assertFalse(noWifiRes.wifiBound)
        assertEquals(IcePortalProbeErrorKind.NO_WIFI_NETWORK, noWifiRes.errorKind)
        assertNull(noWifiClient.fetchStatusOnly())

        val http503Engine = MockEngine { respond("Service Unavailable", HttpStatusCode.ServiceUnavailable) }
        val httpRes = DefaultIcePortalClient(createKtorIcePortalTransport(http503Engine)).probe()
        assertFalse(httpRes.connected)
        assertEquals(IcePortalProbeErrorKind.HTTP_ERROR, httpRes.errorKind)
        assertEquals(503, httpRes.httpStatus)

        val timeoutEngine = MockEngine {
            throw HttpRequestTimeoutException("https://iceportal.de/api1/rs/status", 1500L)
        }
        val timeoutRes = DefaultIcePortalClient(createKtorIcePortalTransport(timeoutEngine)).probe()
        assertFalse(timeoutRes.connected)
        assertEquals(IcePortalProbeErrorKind.TIMEOUT, timeoutRes.errorKind)

        val dnsEngine = MockEngine {
            throw RuntimeException("UnknownHostException: Unable to resolve host \"iceportal.de\"")
        }
        val dnsRes = DefaultIcePortalClient(createKtorIcePortalTransport(dnsEngine)).probe()
        assertFalse(dnsRes.connected)
        assertEquals(IcePortalProbeErrorKind.DNS_ERROR, dnsRes.errorKind)

        val tlsEngine = MockEngine {
            throw RuntimeException("SSLHandshakeException: CertPathValidatorException")
        }
        val tlsRes = DefaultIcePortalClient(createKtorIcePortalTransport(tlsEngine)).probe()
        assertFalse(tlsRes.connected)
        assertEquals(IcePortalProbeErrorKind.TLS_ERROR, tlsRes.errorKind)
    }

    @Test
    fun diagnosticLogRedactsLatitudeLongitudeAndSpeedFields() {
        val log = RedactedDiagnosticLog()
        log.record(
            DiagnosticCategory.ONBOARD_WIFI,
            """probe payload {"latitude":52.525,"longitude":13.369,"speed":245.5} lat=52.5 lon: 13.3""",
        )
        val logged = log.snapshot.value.single().summary
        assertFalse("52.525" in logged)
        assertFalse("13.369" in logged)
        assertFalse("245.5" in logged)
        assertFalse("52.5" in logged)
        assertFalse("13.3" in logged)
        assertTrue("[REDACTED]" in logged)
    }
}
