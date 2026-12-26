package de.rtr.mobile.network

import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.IcePortalDomain
import de.rtr.mobile.domain.IcePortalProbeErrorKind
import de.rtr.mobile.domain.IcePortalProbeResult
import de.rtr.mobile.domain.IcePortalStatusDto
import de.rtr.mobile.domain.IcePortalStatusLocationSnapshot
import de.rtr.mobile.domain.IcePortalTripResponseDto
import io.ktor.client.HttpClient
import io.ktor.client.engine.HttpClientEngine
import io.ktor.client.plugins.HttpRequestTimeoutException
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.request.get
import io.ktor.client.request.header
import io.ktor.client.statement.bodyAsText
import io.ktor.http.HttpHeaders
import io.ktor.http.isSuccess
import kotlinx.coroutines.CancellationException
import kotlinx.serialization.json.JsonObject

const val ICE_PORTAL_STATUS_URL = "https://iceportal.de/api1/rs/status"
const val ICE_PORTAL_TRIP_URL = "https://iceportal.de/api1/rs/tripInfo/trip"
const val ICE_PORTAL_TIMEOUT_MS = 1_500L

sealed interface IcePortalHttpOutcome {
    data class Success(
        val body: String,
        val latencyMs: Long,
        val wifiBound: Boolean,
    ) : IcePortalHttpOutcome

    data class Failure(
        val errorKind: IcePortalProbeErrorKind,
        val httpStatus: Int? = null,
        val latencyMs: Long,
        val wifiBound: Boolean,
    ) : IcePortalHttpOutcome
}

interface IcePortalTransport {
    fun isWifiNetworkAvailable(): Boolean
    suspend fun getJson(url: String): IcePortalHttpOutcome
}

interface IcePortalClient {
    fun isWifiCandidateAvailable(): Boolean
    suspend fun probe(nowMs: Long = BerlinClock.nowMs()): IcePortalProbeResult
    suspend fun fetchStatusOnly(nowMs: Long = BerlinClock.nowMs()): IcePortalStatusLocationSnapshot?
}

object NoOpIcePortalClient : IcePortalClient {
    override fun isWifiCandidateAvailable(): Boolean = false

    override suspend fun probe(nowMs: Long): IcePortalProbeResult =
        IcePortalProbeResult(
            connected = false,
            wifiBound = false,
            latencyMs = 0L,
            errorKind = IcePortalProbeErrorKind.NO_WIFI_NETWORK,
        )

    override suspend fun fetchStatusOnly(nowMs: Long): IcePortalStatusLocationSnapshot? = null
}

class DefaultIcePortalClient(
    private val transport: IcePortalTransport,
    private val diagnosticLog: RedactedDiagnosticLog? = null,
) : IcePortalClient {

    override fun isWifiCandidateAvailable(): Boolean = transport.isWifiNetworkAvailable()

    override suspend fun probe(nowMs: Long): IcePortalProbeResult {
        if (!transport.isWifiNetworkAvailable()) {
            diagnosticLog?.record(
                DiagnosticCategory.ONBOARD_WIFI,
                "ICE Portal probe -> NO_WIFI_NETWORK (wifi_bound=false, 0ms)",
                timestampMs = nowMs,
            )
            return IcePortalProbeResult(
                connected = false,
                wifiBound = false,
                latencyMs = 0L,
                errorKind = IcePortalProbeErrorKind.NO_WIFI_NETWORK,
            )
        }

        val statusOutcome = transport.getJson(ICE_PORTAL_STATUS_URL)
        if (statusOutcome is IcePortalHttpOutcome.Failure) {
            logFailure(statusOutcome.errorKind, statusOutcome.httpStatus, statusOutcome.wifiBound, statusOutcome.latencyMs, nowMs)
            return IcePortalProbeResult(
                connected = false,
                wifiBound = statusOutcome.wifiBound,
                latencyMs = statusOutcome.latencyMs,
                errorKind = statusOutcome.errorKind,
                httpStatus = statusOutcome.httpStatus,
            )
        }
        statusOutcome as IcePortalHttpOutcome.Success

        val statusDto = decodeStatusDto(statusOutcome.body)
        if (statusDto == null) {
            logFailure(
                IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON,
                null,
                statusOutcome.wifiBound,
                statusOutcome.latencyMs,
                nowMs,
            )
            return IcePortalProbeResult(
                connected = false,
                wifiBound = statusOutcome.wifiBound,
                latencyMs = statusOutcome.latencyMs,
                errorKind = IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON,
            )
        }

        val tripOutcome = transport.getJson(ICE_PORTAL_TRIP_URL)
        val totalLatencyMs = statusOutcome.latencyMs + when (tripOutcome) {
            is IcePortalHttpOutcome.Success -> tripOutcome.latencyMs
            is IcePortalHttpOutcome.Failure -> tripOutcome.latencyMs
        }

        if (tripOutcome is IcePortalHttpOutcome.Failure) {
            val wifiBound = statusOutcome.wifiBound && tripOutcome.wifiBound
            logFailure(tripOutcome.errorKind, tripOutcome.httpStatus, wifiBound, totalLatencyMs, nowMs)
            return IcePortalProbeResult(
                connected = false,
                wifiBound = wifiBound,
                latencyMs = totalLatencyMs,
                errorKind = tripOutcome.errorKind,
                httpStatus = tripOutcome.httpStatus,
            )
        }
        tripOutcome as IcePortalHttpOutcome.Success
        val wifiBound = statusOutcome.wifiBound && tripOutcome.wifiBound

        val tripResp = decodeTripResponseDto(tripOutcome.body)
        if (tripResp == null || !hasValidPortalSignal(statusDto, tripResp)) {
            logFailure(
                IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON,
                null,
                wifiBound,
                totalLatencyMs,
                nowMs,
            )
            return IcePortalProbeResult(
                connected = false,
                wifiBound = wifiBound,
                latencyMs = totalLatencyMs,
                errorKind = IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON,
            )
        }

        val (telemetry, anchors, statusLocation) = IcePortalDomain.toTelemetryAndAnchors(
            status = statusDto,
            tripResp = tripResp,
            nowMs = nowMs,
        )
        if (telemetry == null) {
            logFailure(
                IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON,
                null,
                wifiBound,
                totalLatencyMs,
                nowMs,
            )
            return IcePortalProbeResult(
                connected = false,
                wifiBound = wifiBound,
                latencyMs = totalLatencyMs,
                errorKind = IcePortalProbeErrorKind.CAPTIVE_PORTAL_OR_INVALID_JSON,
            )
        }

        val trainLabel = telemetry.trainLabel.ifBlank { "unknown" }
        diagnosticLog?.record(
            DiagnosticCategory.ONBOARD_WIFI,
            "ICE Portal probe -> connected (train=$trainLabel, gps=${telemetry.gpsValidity.name}, wifi_bound=$wifiBound, ${totalLatencyMs}ms)",
            timestampMs = nowMs,
        )
        return IcePortalProbeResult(
            connected = true,
            wifiBound = wifiBound,
            latencyMs = totalLatencyMs,
            errorKind = null,
            httpStatus = null,
            telemetry = telemetry,
            anchorStops = anchors,
            statusLocation = statusLocation,
        )
    }

    override suspend fun fetchStatusOnly(nowMs: Long): IcePortalStatusLocationSnapshot? {
        if (!transport.isWifiNetworkAvailable()) return null
        val outcome = transport.getJson(ICE_PORTAL_STATUS_URL) as? IcePortalHttpOutcome.Success ?: return null
        val statusDto = decodeStatusDto(outcome.body) ?: return null
        if (!hasValidStatusSignal(statusDto)) return null
        return IcePortalDomain.toTelemetryAndAnchors(
            status = statusDto,
            tripResp = null,
            nowMs = nowMs,
        ).third
    }

    private fun logFailure(
        errorKind: IcePortalProbeErrorKind,
        httpStatus: Int?,
        wifiBound: Boolean,
        latencyMs: Long,
        nowMs: Long,
    ) {
        val statusPart = httpStatus?.let { "($it)" }.orEmpty()
        diagnosticLog?.record(
            DiagnosticCategory.ONBOARD_WIFI,
            "ICE Portal probe -> ${errorKind.name}$statusPart (wifi_bound=$wifiBound, ${latencyMs}ms)",
            timestampMs = nowMs,
        )
    }

    private fun looksLikeNonJsonObject(body: String): Boolean {
        val trimmed = body.trimStart()
        return trimmed.isEmpty() || trimmed.startsWith("<") || !trimmed.startsWith("{")
    }

    private fun decodeStatusDto(body: String): IcePortalStatusDto? {
        if (looksLikeNonJsonObject(body)) return null
        return runCatching {
            val element = RtrJson.parseToJsonElement(body)
            if (element !is JsonObject) return null
            RtrJson.decodeFromString<IcePortalStatusDto>(body)
        }.getOrNull()
    }

    private fun decodeTripResponseDto(body: String): IcePortalTripResponseDto? {
        if (looksLikeNonJsonObject(body)) return null
        return runCatching {
            val element = RtrJson.parseToJsonElement(body)
            if (element !is JsonObject) return null
            RtrJson.decodeFromString<IcePortalTripResponseDto>(body)
        }.getOrNull()
    }

    private fun hasValidPortalSignal(
        status: IcePortalStatusDto?,
        tripResp: IcePortalTripResponseDto?,
    ): Boolean {
        val trip = tripResp?.trip
        return !trip?.vzn.isNullOrBlank() ||
            !trip?.trainType.isNullOrBlank() ||
            !status?.trainType.isNullOrBlank() ||
            !status?.tzn.isNullOrBlank() ||
            status?.speed?.let { it.isFinite() && it >= 0.0 } == true ||
            trip?.stops?.isNotEmpty() == true
    }

    private fun hasValidStatusSignal(status: IcePortalStatusDto): Boolean =
        !status.trainType.isNullOrBlank() ||
            !status.tzn.isNullOrBlank() ||
            status.speed?.let { it.isFinite() && it >= 0.0 } == true ||
            !status.gpsStatus.isNullOrBlank()
}

internal fun classifyIcePortalThrowable(t: Throwable): IcePortalProbeErrorKind {
    if (t is HttpRequestTimeoutException) return IcePortalProbeErrorKind.TIMEOUT
    var cur: Throwable? = t
    var depth = 0
    while (cur != null && depth < 8) {
        val name = cur::class.simpleName.orEmpty().lowercase()
        val msg = cur.message.orEmpty().lowercase()
        when {
            "timeout" in name || "timed out" in msg || "timeout" in msg ->
                return IcePortalProbeErrorKind.TIMEOUT
            "unknownhost" in name || "unresolvedaddress" in name || "unable to resolve host" in msg || "nodename nor servname" in msg ->
                return IcePortalProbeErrorKind.DNS_ERROR
            "ssl" in name || "tls" in name || "certpath" in name || "handshake" in msg || "certificate" in msg ->
                return IcePortalProbeErrorKind.TLS_ERROR
        }
        cur = cur.cause
        depth++
    }
    return IcePortalProbeErrorKind.UNKNOWN_ERROR
}

fun createKtorIcePortalTransport(
    engine: HttpClientEngine,
    wifiAvailable: Boolean = true,
    timeoutMs: Long = ICE_PORTAL_TIMEOUT_MS,
): IcePortalTransport {
    val client = HttpClient(engine) {
        expectSuccess = false
        followRedirects = false
        install(HttpTimeout) {
            connectTimeoutMillis = timeoutMs
            requestTimeoutMillis = timeoutMs + 500L
            socketTimeoutMillis = timeoutMs
        }
    }
    return object : IcePortalTransport {
        override fun isWifiNetworkAvailable(): Boolean = wifiAvailable

        override suspend fun getJson(url: String): IcePortalHttpOutcome {
            if (!wifiAvailable) {
                return IcePortalHttpOutcome.Failure(
                    errorKind = IcePortalProbeErrorKind.NO_WIFI_NETWORK,
                    latencyMs = 0L,
                    wifiBound = false,
                )
            }
            val startMs = BerlinClock.nowMs()
            return try {
                val response = client.get(url) {
                    header(HttpHeaders.CacheControl, "no-cache")
                    header(HttpHeaders.Accept, "application/json")
                }
                val elapsedMs = (BerlinClock.nowMs() - startMs).coerceAtLeast(0L)
                if (!response.status.isSuccess()) {
                    IcePortalHttpOutcome.Failure(
                        errorKind = IcePortalProbeErrorKind.HTTP_ERROR,
                        httpStatus = response.status.value,
                        latencyMs = elapsedMs,
                        wifiBound = true,
                    )
                } else {
                    IcePortalHttpOutcome.Success(
                        body = response.bodyAsText(),
                        latencyMs = elapsedMs,
                        wifiBound = true,
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                val elapsedMs = (BerlinClock.nowMs() - startMs).coerceAtLeast(0L)
                IcePortalHttpOutcome.Failure(
                    errorKind = classifyIcePortalThrowable(t),
                    latencyMs = elapsedMs,
                    wifiBound = true,
                )
            }
        }
    }
}
