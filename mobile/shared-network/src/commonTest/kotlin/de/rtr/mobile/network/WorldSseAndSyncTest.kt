package de.rtr.mobile.network

import de.rtr.mobile.domain.WorldEventSnapshot
import io.ktor.client.engine.HttpClientEngineCapability
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.MockEngineConfig
import io.ktor.client.engine.mock.respond
import io.ktor.client.plugins.sse.DefaultClientSSESession
import io.ktor.client.plugins.sse.SSECapability
import io.ktor.client.plugins.sse.SSEClientContent
import io.ktor.client.request.HttpRequestData
import io.ktor.client.request.HttpResponseData
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import io.ktor.utils.io.ByteReadChannel
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class WorldSseAndSyncTest {
    @OptIn(io.ktor.utils.io.InternalAPI::class)
    @Suppress("DEPRECATION")
    private class SseMockEngine(config: MockEngineConfig) : MockEngine(config) {
        override val supportedCapabilities: Set<HttpClientEngineCapability<out Any>> =
            super.supportedCapabilities + SSECapability

        override suspend fun execute(data: HttpRequestData): HttpResponseData {
            val response = super.execute(data)
            val sseContent = data.body as? SSEClientContent
            val channel = response.body as? ByteReadChannel
            return if (sseContent != null && channel != null && response.statusCode == HttpStatusCode.OK) {
                HttpResponseData(
                    statusCode = response.statusCode,
                    requestTime = response.requestTime,
                    headers = response.headers,
                    version = response.version,
                    body = DefaultClientSSESession(sseContent, channel, SupervisorJob() + Dispatchers.Default),
                    callContext = response.callContext,
                )
            } else {
                response
            }
        }
    }

    private fun sseMockEngine(
        handler: suspend io.ktor.client.engine.mock.MockRequestHandleScope.(io.ktor.client.request.HttpRequestData) -> io.ktor.client.request.HttpResponseData,
    ): MockEngine = SseMockEngine(MockEngineConfig().apply { addHandler(handler) })
    private fun sampleWorldJson(
        bootId: String = "boot-1",
        ttGen: Long = 1L,
        overlayGen: Long = 10L,
        forecastGen: Long = 5L,
    ): String = """{"boot_id":"$bootId","tt_gen":$ttGen,"overlay_gen":$overlayGen,"forecast_gen":$forecastGen,"calib_wal_offset":100,"health_rev":1,"server_ts":1798190928,"berlin_date":"2026-12-25","feed_ts":1798190895,"rt_changed_ts":1798190895,"matched_trips":11326,"delayed_trips":1509,"canceled_trips":2,"source":"live:openboards","ready":true,"degraded":false,"degraded_reason":"none","degraded_flags":[],"forecast_warming":false,"sources":{},"refresh_in_flight":false,"last_refresh_seq":1,"last_refresh_outcome":"updated"}"""

    @Test
    fun monotonicGenerationOrderingRejectsStaleAndAcceptsBootChange() {
        val snap10 = RtrJson.decodeFromString<WorldEventSnapshot>(sampleWorldJson(overlayGen = 10))
        val snap9 = RtrJson.decodeFromString<WorldEventSnapshot>(sampleWorldJson(overlayGen = 9))
        val snap11 = RtrJson.decodeFromString<WorldEventSnapshot>(sampleWorldJson(overlayGen = 11))
        val snapReboot = RtrJson.decodeFromString<WorldEventSnapshot>(sampleWorldJson(bootId = "boot-2", overlayGen = 1))

        assertTrue(WorldSnapshotOrdering.isMonotonicallyNewer(null, snap10))
        assertFalse(WorldSnapshotOrdering.isMonotonicallyNewer(snap10, snap9))
        assertTrue(WorldSnapshotOrdering.isMonotonicallyNewer(snap10, snap11))
        assertTrue(WorldSnapshotOrdering.isMonotonicallyNewer(snap11, snapReboot))
    }

    @Test
    fun sseSubscribesExplicitlyToNamedEventWorldAndHandles503RetryAfter() = runTest {
        var eventRequests = 0
        val sseConnected = CompletableDeferred<Unit>()
        val world1 = sampleWorldJson(overlayGen = 10)
        val world2 = sampleWorldJson(overlayGen = 11)
        val ssePayload = buildString {
            append(": ping\n\n")
            // Unnamed message event must NOT trigger world snapshot decoding
            append("data: {\"boot_id\":\"wrong\"}\n\n")
            append("event: world\n")
            append("data: $world1\n\n")
            append("event: world\n")
            append("data: $world2\n\n")
        }

        val engine = sseMockEngine { request ->
            when (request.url.encodedPath) {
                "/api/events" -> {
                    eventRequests++
                    if (eventRequests == 1) {
                        respond(
                            content = "busy",
                            status = HttpStatusCode.ServiceUnavailable,
                            headers = headersOf(HttpHeaders.RetryAfter, "0"),
                        )
                    } else {
                        sseConnected.complete(Unit)
                        respond(
                            content = ByteReadChannel(ssePayload),
                            status = HttpStatusCode.OK,
                            headers = headersOf(
                                HttpHeaders.ContentType,
                                ContentType.Text.EventStream.toString(),
                            ),
                        )
                    }
                }
                else -> respond("{}", HttpStatusCode.NotFound)
            }
        }

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val diag = RedactedDiagnosticLog()
        try {
            val client = createRtrHttpClient(engine)
            val endpoint = MutableEndpointProvider(EndpointDefaults.DEBUG_TAILSCALE_URL)
            val api = RtrApiClient(endpoint, client, diag)
            val sync = LiveSyncEngine(
                apiClient = api,
                endpointProvider = endpoint,
                scope = scope,
                httpClient = client,
                diagnosticLog = diag,
                silenceWatchdogMs = 5_000L,
                initialBackoffMs = 20L,
                maxBackoffMs = 50L,
            )

            val changeDeferred = CompletableDeferred<WorldChangeMeta>()
            val collectJob = launch(start = CoroutineStart.UNDISPATCHED) {
                val meta = sync.worldChanges.first()
                changeDeferred.complete(meta)
            }

            sync.start()
            try {
                withContext(Dispatchers.Default.limitedParallelism(1)) {
                    withTimeout(2_000L) {
                        sseConnected.await()
                        val change = changeDeferred.await()
                        assertTrue(change.overlayChanged)
                        assertEquals(11L, change.snap.overlayGen)
                        assertEquals("boot-1", sync.worldMeta.value?.bootId)
                    }
                }
            } catch (t: Throwable) {
                val logs = diag.snapshot.value.joinToString(" | ") { "${it.category}:${it.summary}" }
                throw AssertionError(
                    "SSE test failed: state=${sync.connectionState.value}, worldMeta=${sync.worldMeta.value}, logs=[$logs]",
                    t,
                )
            }
            collectJob.cancel()
            sync.stop()
            assertTrue(eventRequests >= 2)
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun sseSwitchesToHealthFallbackPollingAfterThreeFailures() = runTest {
        var eventRequests = 0
        var healthRequests = 0
        val healthJson = readTestFixture("health.json")
        val fallbackHit = CompletableDeferred<Unit>()

        val engine = sseMockEngine { request ->
            when (request.url.encodedPath) {
                "/api/events" -> {
                    eventRequests++
                    respond("unavailable", HttpStatusCode.ServiceUnavailable)
                }
                "/api/health" -> {
                    healthRequests++
                    fallbackHit.complete(Unit)
                    respond(
                        content = healthJson,
                        status = HttpStatusCode.OK,
                        headers = headersOf(HttpHeaders.ContentType, ContentType.Application.Json.toString()),
                    )
                }
                else -> respond("{}", HttpStatusCode.NotFound)
            }
        }

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val client = createRtrHttpClient(engine)
            val endpoint = MutableEndpointProvider(EndpointDefaults.DEBUG_TAILSCALE_URL)
            val api = RtrApiClient(endpoint, client)
            val sync = LiveSyncEngine(
                apiClient = api,
                endpointProvider = endpoint,
                scope = scope,
                httpClient = client,
                initialBackoffMs = 5L,
                maxBackoffMs = 10L,
                initialPollMs = 20L,
                maxPollMs = 50L,
                sseRetryFromPollMs = 5_000L,
            )

            sync.start()
            withContext(Dispatchers.Default.limitedParallelism(1)) {
                withTimeout(5_000L) {
                    fallbackHit.await()
                    // Wait briefly for state update after health response
                    while (sync.connectionState.value != LiveConnectionState.FALLBACK_POLL) {
                        kotlinx.coroutines.delay(5L)
                    }
                    while (sync.worldMeta.value == null) {
                        kotlinx.coroutines.delay(5L)
                    }
                }
            }
            assertEquals(LiveConnectionState.FALLBACK_POLL, sync.connectionState.value)
            assertEquals(StreamMode.POLL, sync.streamMode.value)
            assertTrue(eventRequests >= 3)
            assertTrue(healthRequests >= 1)
            assertNotNull(sync.worldMeta.value)
            sync.stop()
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun silenceWatchdogReconnectsWhenStreamStopsEmitting() = runTest {
        var eventRequests = 0
        val reconnected = CompletableDeferred<Unit>()
        val world1 = sampleWorldJson(overlayGen = 21)

        val engine = sseMockEngine { request ->
            when (request.url.encodedPath) {
                "/api/events" -> {
                    eventRequests++
                    if (eventRequests == 1) {
                        // Open stream that emits nothing until cancelled by silenceWatchdogMs
                        val ch = io.ktor.utils.io.ByteChannel(autoFlush = true)
                        respond(
                            content = ch,
                            status = HttpStatusCode.OK,
                            headers = headersOf(HttpHeaders.ContentType, ContentType.Text.EventStream.toString()),
                        )
                    } else {
                        reconnected.complete(Unit)
                        respond(
                            content = ByteReadChannel("event: world\ndata: $world1\n\n"),
                            status = HttpStatusCode.OK,
                            headers = headersOf(HttpHeaders.ContentType, ContentType.Text.EventStream.toString()),
                        )
                    }
                }
                else -> respond("{}", HttpStatusCode.NotFound)
            }
        }

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val diag = RedactedDiagnosticLog()
        try {
            val client = createRtrHttpClient(engine)
            val endpoint = MutableEndpointProvider(EndpointDefaults.DEBUG_TAILSCALE_URL)
            val api = RtrApiClient(endpoint, client, diag)
            val sync = LiveSyncEngine(
                apiClient = api,
                endpointProvider = endpoint,
                scope = scope,
                httpClient = client,
                diagnosticLog = diag,
                silenceWatchdogMs = 60L,
                initialBackoffMs = 10L,
                maxBackoffMs = 20L,
            )

            sync.start()
            withContext(Dispatchers.Default.limitedParallelism(1)) {
                withTimeout(3_000L) {
                    reconnected.await()
                    while (sync.worldMeta.value == null) {
                        kotlinx.coroutines.delay(5L)
                    }
                }
            }
            assertEquals(21L, sync.worldMeta.value?.overlayGen)
            assertTrue(diag.snapshot.value.any { "silence watchdog" in it.summary })
            sync.stop()
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun healthFallbackPollingConvertsHealthFixtureToWorldSnapshot() {
        val health = RtrJson.decodeFromString<de.rtr.mobile.domain.HealthResponse>(readTestFixture("health.json"))
        val snap = WorldSnapshotOrdering.healthToWorldSnapshot(health)
        assertNotNull(snap)
        assertEquals(health.bootId, snap.bootId)
        assertEquals(health.generations?.overlay, snap.overlayGen)
        assertEquals(health.live.matchedTrips, snap.matchedTrips)
    }
}
