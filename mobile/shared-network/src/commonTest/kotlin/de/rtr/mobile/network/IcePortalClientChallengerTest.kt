package de.rtr.mobile.network

import de.rtr.mobile.domain.IcePortalProbeErrorKind
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class IcePortalClientChallengerTest {
    private val jsonHeaders = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())

    @Test
    fun rejectsTruncatedJsonArrayPayloadAndInvalidSignalOnlyStatus() = runTest {
        // 1. Truncated mid-stream JSON
        val truncatedEngine = MockEngine {
            respond("""{"speed":216.0,"gpsStatus":"VAL""", HttpStatusCode.OK, jsonHeaders)
        }
        val truncatedRes = DefaultIcePortalClient(createKtorIcePortalTransport(truncatedEngine)).probe()
        assertFalse(truncatedRes.connected)
        assertEquals(IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON, truncatedRes.errorKind)

        // 2. JSON array / non-object payload
        val arrayEngine = MockEngine { respond("""[{"speed":200}]""", HttpStatusCode.OK, jsonHeaders) }
        val arrayRes = DefaultIcePortalClient(createKtorIcePortalTransport(arrayEngine)).probe()
        assertFalse(arrayRes.connected)
        assertEquals(IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON, arrayRes.errorKind)

        // 3. Negative speed + out-of-range coords only (no valid portal signal)
        val badValuesEngine = MockEngine { req ->
            when (req.url.encodedPath) {
                "/api1/rs/status" -> respond(
                    """{"speed":-12.0,"gpsStatus":"VALID","latitude":91.0,"longitude":181.0}""",
                    HttpStatusCode.OK,
                    jsonHeaders,
                )
                else -> respond("""{"trip":{"stops":[]}}""", HttpStatusCode.OK, jsonHeaders)
            }
        }
        val badValuesRes = DefaultIcePortalClient(createKtorIcePortalTransport(badValuesEngine)).probe()
        assertFalse(badValuesRes.connected)
        assertEquals(IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON, badValuesRes.errorKind)
        val badValuesSnap = DefaultIcePortalClient(createKtorIcePortalTransport(badValuesEngine)).fetchStatusOnly()
        assertTrue(badValuesSnap == null || (!badValuesSnap.gpsValid && badValuesSnap.lat == null && badValuesSnap.lon == null && badValuesSnap.speedMps == null))
    }

    @Test
    fun ktorTransportDisablesRedirectsAndReturnsHttp302ForCaptivePortalRedirect() = runTest {
        var requestedUrls = 0
        val redirectEngine = MockEngine { req ->
            requestedUrls++
            if (req.url.host == "iceportal.de") {
                respond(
                    content = "",
                    status = HttpStatusCode.Found,
                    headers = headersOf(HttpHeaders.Location, "https://captive.portal.local/login"),
                )
            } else {
                respond("<html>login</html>", HttpStatusCode.OK)
            }
        }
        val redirectRes = DefaultIcePortalClient(createKtorIcePortalTransport(redirectEngine)).probe()
        assertFalse(redirectRes.connected)
        assertEquals(1, requestedUrls, "Transport must not follow 302 redirect to captive portal")
        assertEquals(IcePortalProbeErrorKind.HTTP_ERROR, redirectRes.errorKind)
        assertEquals(302, redirectRes.httpStatus)
    }

    @Test
    fun adversarialNumericTelemetryNeverLeaksIntoDiagnosticLog() = runTest {
        val log = RedactedDiagnosticLog()
        val adversarialStatus = """
            {"speed":273.42,"gpsStatus":"VALID","latitude":51.123456,"longitude":9.876543,"tzn":"Tz9901","trainType":"ICE","internet":"HIGH"}
        """.trimIndent()
        val adversarialTrip = """
            {"trip":{"trainType":"ICE","vzn":"lat=51.123456 lon=9.876543 speed=273.42 ICE 777","stops":[]}}
        """.trimIndent()
        val engine = MockEngine { req ->
            when (req.url.encodedPath) {
                "/api1/rs/status" -> respond(adversarialStatus, HttpStatusCode.OK, jsonHeaders)
                else -> respond(adversarialTrip, HttpStatusCode.OK, jsonHeaders)
            }
        }
        val client = DefaultIcePortalClient(createKtorIcePortalTransport(engine), diagnosticLog = log)
        val res = client.probe(nowMs = 1_766_750_000_000L)
        assertTrue(res.connected)

        val entries = log.snapshot.value
        assertEquals(1, entries.size)
        val summary = entries.single().summary
        assertFalse("51.123456" in summary, "Latitude leaked into diagnostic log: $summary")
        assertFalse("9.876543" in summary, "Longitude leaked into diagnostic log: $summary")
        assertFalse("273.42" in summary, "Speed leaked into diagnostic log: $summary")
        assertFalse("gpsStatus" in summary, "Raw JSON leaked into diagnostic log: $summary")
    }
}
