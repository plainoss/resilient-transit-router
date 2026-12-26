package de.rtr.mobile.network

import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.BottlenecksResponse
import de.rtr.mobile.domain.DeparturesResponse
import de.rtr.mobile.domain.HealthResponse
import de.rtr.mobile.domain.NearbyStationItem
import de.rtr.mobile.domain.ReadyzResponse
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.domain.RouteQueryParams
import de.rtr.mobile.domain.RtRefreshResponse
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.TripTrajectoryResponse
import io.ktor.client.HttpClient
import io.ktor.client.engine.HttpClientEngine
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.plugins.sse.SSE
import io.ktor.client.request.get
import io.ktor.client.request.header
import io.ktor.client.request.parameter
import io.ktor.client.request.post
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsText
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.isSuccess
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.CancellationException

sealed interface ApiResult<out T> {
    data class Success<T>(
        val data: T,
        val etag: String? = null,
        val statusCode: Int = 200,
    ) : ApiResult<T>

    data class NotModified(
        val etag: String? = null,
    ) : ApiResult<Nothing>

    data class HttpError(
        val statusCode: Int,
        val message: String,
        val retryAfterSec: Int? = null,
    ) : ApiResult<Nothing>

    data class NetworkError(
        val message: String,
        val cause: Throwable? = null,
    ) : ApiResult<Nothing>
}

fun createRtrHttpClient(
    engine: HttpClientEngine = createPlatformHttpEngine(),
): HttpClient = HttpClient(engine) {
    expectSuccess = false
    install(ContentNegotiation) {
        json(RtrJson)
    }
    install(HttpTimeout) {
        connectTimeoutMillis = 10_000L
    }
    install(SSE) {
        showCommentEvents()
        showRetryEvents()
    }
}

class RtrApiClient(
    private val endpointProvider: EndpointProvider,
    val httpClient: HttpClient = createRtrHttpClient(),
    private val diagnosticLog: RedactedDiagnosticLog? = null,
    private val ownsClient: Boolean = false,
) {
    private fun baseUrl(): String = EndpointDefaults.normalize(endpointProvider.baseUrl)

    private inline fun <reified T> decodeOrHttpError(
        response: HttpResponse,
        bodyText: String,
        fallbackEtag: String? = null,
    ): ApiResult<T> {
        val status = response.status.value
        val etag = response.headers[HttpHeaders.ETag] ?: fallbackEtag
        if (response.status == HttpStatusCode.NotModified) {
            return ApiResult.NotModified(etag = etag)
        }
        if (!response.status.isSuccess()) {
            val retryAfter = response.headers[HttpHeaders.RetryAfter]?.trim()?.toIntOrNull()
            return ApiResult.HttpError(
                statusCode = status,
                message = StationUtils.extractApiErrorMessage(status, bodyText),
                retryAfterSec = retryAfter,
            )
        }
        val decoded = RtrJson.decodeFromString<T>(bodyText)
        return ApiResult.Success(data = decoded, etag = etag, statusCode = status)
    }

    private suspend inline fun <reified T> executeGet(
        path: String,
        ifNoneMatch: String? = null,
        crossinline configure: io.ktor.client.request.HttpRequestBuilder.() -> Unit = {},
    ): ApiResult<T> {
        val url = "${baseUrl()}$path"
        val startMs = BerlinClock.nowMs()
        return try {
            val response = httpClient.get(url) {
                header(HttpHeaders.CacheControl, "no-cache")
                if (!ifNoneMatch.isNullOrBlank()) {
                    header(HttpHeaders.IfNoneMatch, ifNoneMatch)
                }
                configure()
            }
            val elapsedMs = BerlinClock.nowMs() - startMs
            val bodyText = if (response.status == HttpStatusCode.NotModified) "" else response.bodyAsText()
            diagnosticLog?.record(
                DiagnosticCategory.HTTP,
                "GET $path -> ${response.status.value} (${elapsedMs}ms)",
            )
            decodeOrHttpError(response, bodyText, fallbackEtag = ifNoneMatch)
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            diagnosticLog?.record(
                DiagnosticCategory.HTTP,
                "GET $path -> error: ${t.message ?: t::class.simpleName}",
            )
            ApiResult.NetworkError(
                message = "Couldn't reach the routing service. Check your connection and try again.",
                cause = t,
            )
        }
    }

    suspend fun getHealth(): ApiResult<HealthResponse> =
        executeGet("/api/health")

    suspend fun getReadyz(): ApiResult<ReadyzResponse> =
        executeGet("/readyz")

    suspend fun searchStations(query: String, limit: Int = 12): ApiResult<List<StationSearchItem>> =
        executeGet("/api/stations") {
            parameter("q", query)
            parameter("limit", limit.coerceIn(1, 50))
        }

    suspend fun getNearbyStations(
        lat: Double,
        lon: Double,
        radiusM: Double = 5_000.0,
        limit: Int = 10,
    ): ApiResult<List<NearbyStationItem>> =
        executeGet("/api/stations/nearby") {
            parameter("lat", lat)
            parameter("lon", lon)
            parameter("radius_m", radiusM.coerceIn(100.0, 50_000.0))
            parameter("limit", limit.coerceIn(1, 50))
        }

    suspend fun getDepartures(
        station: String,
        fromTs: Long? = null,
        windowMin: Int = 90,
        limit: Int = 30,
    ): ApiResult<DeparturesResponse> =
        executeGet("/api/departures") {
            parameter("station", station)
            if (fromTs != null) parameter("from_ts", fromTs)
            parameter("window_min", windowMin.coerceIn(5, 360))
            parameter("limit", limit.coerceIn(1, 100))
        }

    /**
     * Always uses `GET /api/route` (never `POST`).
     * ETag `If-None-Match` is automatically suppressed whenever `params.sim` is non-empty.
     */
    suspend fun getRoute(
        params: RouteQueryParams,
        ifNoneMatch: String? = null,
    ): ApiResult<RouteApiResponse> {
        val effectiveEtag = if (params.sim.isNullOrBlank()) ifNoneMatch else null
        return executeGet("/api/route", ifNoneMatch = effectiveEtag) {
            parameter("from", params.from)
            parameter("to", params.to)
            parameter("date", params.date)
            parameter("mode", params.mode.wireValue)
            parameter("risk", "balanced")
            parameter("theta", params.theta)
            parameter("miss_penalty", params.missPenalty)
            parameter("walk_pace", params.walkPace.wireValue)
            parameter("min_dep", params.minDep)
            parameter("max_dep", params.maxDep)
            if (params.maxTransfers != null) parameter("max_transfers", params.maxTransfers)
            if (!params.hubWalks.isNullOrBlank()) parameter("hub_walks", params.hubWalks)
            if (!params.sim.isNullOrBlank()) parameter("sim", params.sim)
            if (!params.deadline.isNullOrBlank()) parameter("deadline", params.deadline)
        }
    }

    suspend fun getTrip(
        tripId: String,
        date: String,
        fromId: String? = null,
        toId: String? = null,
        ifNoneMatch: String? = null,
    ): ApiResult<TripTrajectoryResponse> =
        executeGet("/api/trip", ifNoneMatch = ifNoneMatch) {
            parameter("trip_id", tripId)
            parameter("date", date)
            if (!fromId.isNullOrBlank()) parameter("from_id", fromId)
            if (!toId.isNullOrBlank()) parameter("to_id", toId)
        }

    suspend fun getBottlenecks(
        limit: Int = 50,
        autoThreshold: Boolean = true,
        ifNoneMatch: String? = null,
    ): ApiResult<BottlenecksResponse> =
        executeGet("/api/bottlenecks", ifNoneMatch = ifNoneMatch) {
            parameter("limit", limit.coerceIn(1, 200))
            parameter("auto_threshold", autoThreshold)
        }

    suspend fun refreshRt(): ApiResult<RtRefreshResponse> {
        val url = "${baseUrl()}/api/rt/refresh"
        val startMs = BerlinClock.nowMs()
        return try {
            val response = httpClient.post(url) {
                header(HttpHeaders.CacheControl, "no-cache")
            }
            val elapsedMs = BerlinClock.nowMs() - startMs
            val bodyText = response.bodyAsText()
            diagnosticLog?.record(
                DiagnosticCategory.HTTP,
                "POST /api/rt/refresh -> ${response.status.value} (${elapsedMs}ms)",
            )
            decodeOrHttpError(response, bodyText)
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            diagnosticLog?.record(
                DiagnosticCategory.HTTP,
                "POST /api/rt/refresh -> error: ${t.message ?: t::class.simpleName}",
            )
            ApiResult.NetworkError(
                message = "Couldn't refresh feed.",
                cause = t,
            )
        }
    }

    fun close() {
        if (ownsClient) httpClient.close()
    }
}
