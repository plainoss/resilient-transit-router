package de.rtr.mobile.network

import de.rtr.mobile.domain.HubWalkOverride
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.PlannerSearch
import de.rtr.mobile.domain.SimOverride
import de.rtr.mobile.domain.StylePreset
import de.rtr.mobile.domain.TimeMode
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpMethod
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class RtrApiContractTest {
    private val jsonHeaders = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString())

    @Test
    fun decodesAllRealCapturedFixturesFromLiveServer() = runTest {
        val healthJson = readTestFixture("health.json")
        val readyzJson = readTestFixture("readyz.json")
        val stationsJson = readTestFixture("stations_berlin.json")
        val routeJson = readTestFixture("route_schifferstadt_bondorf.json")
        val tripJson = readTestFixture("trip_dwye.json")
        val bottlenecksJson = readTestFixture("bottlenecks.json")
        val nearbyJson = readTestFixture("nearby_berlin.json")
        val departuresJson = readTestFixture("departures_berlin.json")

        val engine = MockEngine { request ->
            when (request.url.encodedPath) {
                "/api/health" -> respond(healthJson, HttpStatusCode.OK, jsonHeaders)
                "/readyz" -> respond(readyzJson, HttpStatusCode.OK, jsonHeaders)
                "/api/stations" -> respond(stationsJson, HttpStatusCode.OK, jsonHeaders)
                "/api/stations/nearby" -> respond(nearbyJson, HttpStatusCode.OK, jsonHeaders)
                "/api/departures" -> respond(departuresJson, HttpStatusCode.OK, jsonHeaders)
                "/api/route" -> {
                    assertEquals(HttpMethod.Get, request.method)
                    respond(routeJson, HttpStatusCode.OK, jsonHeaders)
                }
                "/api/trip" -> respond(tripJson, HttpStatusCode.OK, jsonHeaders)
                "/api/bottlenecks" -> respond(bottlenecksJson, HttpStatusCode.OK, jsonHeaders)
                else -> respond("{}", HttpStatusCode.NotFound, jsonHeaders)
            }
        }
        val log = RedactedDiagnosticLog()
        val api = RtrApiClient(
            endpointProvider = MutableEndpointProvider(EndpointDefaults.DEBUG_TAILSCALE_URL),
            httpClient = createRtrHttpClient(engine),
            diagnosticLog = log,
        )

        val health = assertIs<ApiResult.Success<*>>(api.getHealth()).data
        assertIs<de.rtr.mobile.domain.HealthResponse>(health)
        assertTrue(health.ready == true)
        assertTrue(health.stations > 0)

        val readyz = assertIs<ApiResult.Success<*>>(api.getReadyz()).data
        assertIs<de.rtr.mobile.domain.ReadyzResponse>(readyz)
        assertTrue(readyz.ready)

        val stations = assertIs<ApiResult.Success<List<de.rtr.mobile.domain.StationSearchItem>>>(
            api.searchStations("Berlin", 5)
        ).data
        assertEquals(5, stations.size)
        assertEquals("Berlin Hbf", stations[0].name)

        val nearby = assertIs<ApiResult.Success<List<de.rtr.mobile.domain.NearbyStationItem>>>(
            api.getNearbyStations(52.525, 13.369)
        ).data
        assertEquals("Berlin Hbf", nearby[0].name)
        // Privacy check: RedactedDiagnosticLog must never record raw lat/lon coordinates.
        assertTrue(log.snapshot.value.none { "52.525" in it.summary || "13.369" in it.summary })

        val deps = assertIs<ApiResult.Success<de.rtr.mobile.domain.DeparturesResponse>>(
            api.getDepartures("e1:4030")
        ).data
        assertEquals("Berlin Hbf", deps.stationName)
        assertEquals("ICE 1007", deps.departures[0].routeShort)
        assertNull(deps.departures[0].depRt)

        val query = PlannerDomain.buildRouteQueryParams(
            search = PlannerSearch(from = "Schifferstadt", to = "Bondorf (b Herrenberg)"),
            date = "2026-12-25",
            minDepMin = 480,
            maxDepMin = 1410,
        )
        val route = assertIs<ApiResult.Success<de.rtr.mobile.domain.RouteApiResponse>>(api.getRoute(query)).data
        assertEquals(40, route.itineraries.size)
        assertNotNull(route.bestTradeoffId)

        val trip = assertIs<ApiResult.Success<de.rtr.mobile.domain.TripTrajectoryResponse>>(
            api.getTrip("dwye", "2026-12-25", "ajk6", "9oiy")
        ).data
        assertEquals("dwye", trip.tripId)
        assertTrue(trip.stops.isNotEmpty())

        val bottlenecks = assertIs<ApiResult.Success<de.rtr.mobile.domain.BottlenecksResponse>>(
            api.getBottlenecks(limit = 10, autoThreshold = true)
        ).data
        assertTrue(bottlenecks.rows.isNotEmpty())
    }

    @Test
    fun routeQueryEncodingAndEtag304AndSimEtagSuppression() = runTest {
        val routeJson = readTestFixture("route_schifferstadt_bondorf.json")
        var callCount = 0
        val capturedRequests = mutableListOf<io.ktor.client.request.HttpRequestData>()
        val engine = MockEngine { request ->
            callCount++
            capturedRequests.add(request)
            assertEquals(HttpMethod.Get, request.method)
            val inm = request.headers[HttpHeaders.IfNoneMatch]
            if (inm == "W/\"etag-1\"" && request.url.parameters["sim"].isNullOrBlank()) {
                respond(
                    content = "",
                    status = HttpStatusCode.NotModified,
                    headers = headersOf(HttpHeaders.ETag, "W/\"etag-1\""),
                )
            } else {
                respond(
                    content = routeJson,
                    status = HttpStatusCode.OK,
                    headers = headersOf(
                        HttpHeaders.ContentType to listOf(ContentType.Application.Json.toString()),
                        HttpHeaders.ETag to listOf("W/\"etag-1\""),
                    ),
                )
            }
        }
        val api = RtrApiClient(
            endpointProvider = MutableEndpointProvider(EndpointDefaults.DEBUG_AVD_HOST_URL),
            httpClient = createRtrHttpClient(engine),
        )
        val baseQuery = PlannerDomain.buildRouteQueryParams(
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
            walks = mapOf("e1:4030" to HubWalkOverride(12, "Berlin")),
        )

        val first = assertIs<ApiResult.Success<*>>(api.getRoute(baseQuery, ifNoneMatch = null))
        assertEquals("W/\"etag-1\"", first.etag)
        assertEquals("balanced", capturedRequests[0].url.parameters["risk"])
        assertEquals("0.06", capturedRequests[0].url.parameters["theta"])
        assertEquals("25", capturedRequests[0].url.parameters["miss_penalty"])
        assertEquals("18:30", capturedRequests[0].url.parameters["deadline"])
        assertEquals("e1:4030=12", capturedRequests[0].url.parameters["hub_walks"])

        // With ETag and no sim -> 304 NotModified
        val second = assertIs<ApiResult.NotModified>(api.getRoute(baseQuery, ifNoneMatch = first.etag))
        assertEquals("W/\"etag-1\"", second.etag)

        // When sim is non-empty, If-None-Match MUST be skipped even if caller passes one!
        val simQuery = baseQuery.copy(
            sim = PlannerDomain.serializeSimParam(mapOf("dwye" to SimOverride(15, false)))
        )
        val third = assertIs<ApiResult.Success<*>>(api.getRoute(simQuery, ifNoneMatch = first.etag))
        assertEquals(200, third.statusCode)
        assertNull(capturedRequests[2].headers[HttpHeaders.IfNoneMatch])
        assertEquals("dwye:15", capturedRequests[2].url.parameters["sim"])
    }

    @Test
    fun endpointValidationRejectsHttpInRelease() {
        assertNull(EndpointDefaults.validateEndpoint("http://100.83.241.12:8084", isDebug = true))
        assertNull(EndpointDefaults.validateEndpoint("https://rtr.example.com", isDebug = false))
        assertNotNull(EndpointDefaults.validateEndpoint("http://100.83.241.12:8084", isDebug = false))
        val prodProvider = MutableEndpointProvider("https://rtr.example.com", isDebug = false)
        assertFalse(prodProvider.updateBaseUrl("http://100.83.241.12:8084"))
        assertEquals("https://rtr.example.com", prodProvider.baseUrl)
    }

    @Test
    fun routeResponseParsesFloatActiveHubWalks() {
        val raw = """
            {
              "origin": "e1:c7b",
              "destination": "e1:bmf0",
              "origin_name": "Bondorf (b Herrenberg)",
              "dest_name": "Schifferstadt",
              "date": "2026-12-27",
              "active_hub_walks": {"mannheim hbf": 3.0, "stuttgart hbf": 5},
              "itineraries": []
            }
        """.trimIndent()
        val decoded = RtrJson.decodeFromString(de.rtr.mobile.domain.RouteApiResponse.serializer(), raw)
        assertEquals(3.0, decoded.activeHubWalks?.get("mannheim hbf"))
        assertEquals(5.0, decoded.activeHubWalks?.get("stuttgart hbf"))
    }
}
