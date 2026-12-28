package de.rtr.mobile.network

import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.HealthResponse
import de.rtr.mobile.domain.LiveSourceFreshness
import de.rtr.mobile.domain.LiveSourcesMap
import de.rtr.mobile.domain.RtRefreshResponse
import de.rtr.mobile.domain.WorldEventSnapshot
import io.ktor.client.HttpClient
import io.ktor.client.plugins.sse.SSEClientException
import io.ktor.client.plugins.sse.sseSession
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.getAndUpdate
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong
import kotlin.random.Random

enum class LiveConnectionState {
    CONNECTING,
    LIVE,
    RECONNECTING,
    OFFLINE,
    FALLBACK_POLL,
}

enum class StreamMode {
    SSE,
    POLL,
    IDLE,
}

data class WorldChangeMeta(
    val bootChanged: Boolean,
    val ttChanged: Boolean,
    val overlayChanged: Boolean,
    val forecastChanged: Boolean,
    val calibChanged: Boolean,
    val healthChanged: Boolean,
    val immediate: Boolean,
    val snap: WorldEventSnapshot,
)

object WorldSnapshotOrdering {
    private fun sameSourceFreshness(a: LiveSourceFreshness?, b: LiveSourceFreshness?): Boolean {
        if (a === b) return true
        if (a == null || b == null) return false
        return a.fresh == b.fresh &&
            a.ts == b.ts &&
            (a.matchedTrips ?: 0) == (b.matchedTrips ?: 0) &&
            (a.degraded ?: false) == (b.degraded ?: false) &&
            (a.circuitOpen ?: false) == (b.circuitOpen ?: false)
    }

    fun sameSources(a: LiveSourcesMap?, b: LiveSourcesMap?): Boolean {
        if (a === b) return true
        return sameSourceFreshness(a?.gtfsRt, b?.gtfsRt) &&
            sameSourceFreshness(a?.openboards, b?.openboards) &&
            sameSourceFreshness(a?.siri, b?.siri)
    }

    fun isMonotonicallyNewer(prev: WorldEventSnapshot?, next: WorldEventSnapshot): Boolean {
        if (prev == null) return true
        if (prev.bootId != next.bootId) return true
        if (
            next.ttGen < prev.ttGen ||
            next.overlayGen < prev.overlayGen ||
            next.forecastGen < prev.forecastGen ||
            next.calibWalOffset < prev.calibWalOffset ||
            next.healthRev < prev.healthRev ||
            next.lastRefreshSeq < prev.lastRefreshSeq
        ) {
            return false
        }
        return next.ttGen > prev.ttGen ||
            next.overlayGen > prev.overlayGen ||
            next.forecastGen > prev.forecastGen ||
            next.calibWalOffset > prev.calibWalOffset ||
            next.healthRev > prev.healthRev ||
            next.feedTs > prev.feedTs ||
            next.rtChangedTs > prev.rtChangedTs ||
            next.lastRefreshSeq > prev.lastRefreshSeq ||
            next.refreshInFlight != prev.refreshInFlight ||
            next.lastRefreshOutcome != prev.lastRefreshOutcome ||
            next.berlinDate != prev.berlinDate ||
            next.delayedTrips != prev.delayedTrips ||
            next.canceledTrips != prev.canceledTrips ||
            next.matchedTrips != prev.matchedTrips ||
            next.source != prev.source ||
            next.ready != prev.ready ||
            next.degraded != prev.degraded ||
            next.degradedReason != prev.degradedReason ||
            next.degradedFlags != prev.degradedFlags ||
            next.forecastWarming != prev.forecastWarming ||
            !sameSources(next.sources, prev.sources)
    }

    fun healthToWorldSnapshot(
        h: HealthResponse,
        nowMs: Long = BerlinClock.nowMs(),
    ): WorldEventSnapshot? {
        if (h.bootId == null && h.generations == null) return null
        return WorldEventSnapshot(
            bootId = h.bootId ?: "legacy",
            ttGen = h.generations?.timetable ?: 0L,
            overlayGen = h.generations?.overlay ?: 0L,
            forecastGen = h.generations?.forecast ?: 0L,
            calibWalOffset = h.calibWalOffset ?: 0L,
            healthRev = h.healthRev ?: 0L,
            serverTs = nowMs / 1000L,
            berlinDate = h.berlinDate ?: h.defaultDate.ifEmpty { BerlinClock.berlinTodayISO(nowMs) },
            feedTs = h.live.feedTimestamp,
            rtChangedTs = h.rtChangedTs ?: h.live.feedTimestamp,
            matchedTrips = h.live.matchedTrips,
            delayedTrips = h.live.delayedTrips,
            canceledTrips = h.live.canceledTrips,
            source = h.live.lastRefreshSource,
            ready = h.ready ?: (h.status == "ok"),
            degraded = h.degraded ?: (h.status != "ok"),
            degradedReason = h.degradedReason ?: "none",
            degradedFlags = h.degradedFlags ?: emptyList(),
            forecastWarming = h.forecastWarming ?: false,
            sources = h.sources ?: LiveSourcesMap(),
            refreshInFlight = h.refreshInFlight ?: false,
            lastRefreshSeq = h.lastRefreshSeq ?: 0L,
            lastRefreshOutcome = h.lastRefreshOutcome ?: "idle",
        )
    }
}

class LiveSyncEngine(
    private val apiClient: RtrApiClient,
    private val endpointProvider: EndpointProvider,
    private val scope: CoroutineScope,
    private val httpClient: HttpClient = apiClient.httpClient,
    private val diagnosticLog: RedactedDiagnosticLog? = null,
    private val silenceWatchdogMs: Long = DEFAULT_SILENCE_WATCHDOG_MS,
    private val initialBackoffMs: Long = 1_000L,
    private val maxBackoffMs: Long = 30_000L,
    private val initialPollMs: Long = 15_000L,
    private val maxPollMs: Long = 60_000L,
    private val sseRetryFromPollMs: Long = 60_000L,
    private val coalesceMinMs: Long = DEFAULT_COALESCE_MIN_MS,
    private val coalesceMaxMs: Long = DEFAULT_COALESCE_MAX_MS,
    private val random: Random = Random.Default,
) {
    companion object {
        const val DEFAULT_SILENCE_WATCHDOG_MS = 50_000L
        const val MAX_CONSECUTIVE_SSE_FAILURES = 3
        const val DEFAULT_COALESCE_MIN_MS = 200L
        const val DEFAULT_COALESCE_MAX_MS = 1_000L
    }

    private val _connectionState = MutableStateFlow(LiveConnectionState.CONNECTING)
    val connectionState: StateFlow<LiveConnectionState> = _connectionState.asStateFlow()

    private val _streamMode = MutableStateFlow(StreamMode.IDLE)
    val streamMode: StateFlow<StreamMode> = _streamMode.asStateFlow()

    private val _worldMeta = MutableStateFlow<WorldEventSnapshot?>(null)
    val worldMeta: StateFlow<WorldEventSnapshot?> = _worldMeta.asStateFlow()

    private val _worldChanges = MutableSharedFlow<WorldChangeMeta>(
        extraBufferCapacity = 32,
        onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )
    val worldChanges: SharedFlow<WorldChangeMeta> = _worldChanges.asSharedFlow()

    private val _overlayPulseSeq = MutableStateFlow(0)
    val overlayPulseSeq: StateFlow<Int> = _overlayPulseSeq.asStateFlow()

    private var runnerJob: Job? = null
    private val activeCoalesceJob = MutableStateFlow<Job?>(null)
    private val pendingWorldChange = MutableStateFlow<WorldChangeMeta?>(null)
    private var online: Boolean = true

    fun start() {
        if (runnerJob?.isActive == true) return
        runnerJob = scope.launch {
            runLoop()
        }
    }

    fun stop() {
        runnerJob?.cancel()
        runnerJob = null
        activeCoalesceJob.getAndUpdate { null }?.cancel()
        pendingWorldChange.value = null
        _streamMode.value = StreamMode.IDLE
    }

    fun setOnline(isOnline: Boolean) {
        if (online == isOnline) return
        online = isOnline
        if (!isOnline) {
            stop()
            _connectionState.value = LiveConnectionState.OFFLINE
            _streamMode.value = StreamMode.IDLE
            diagnosticLog?.record(DiagnosticCategory.SYNC, "Network offline")
        } else {
            _connectionState.value = LiveConnectionState.CONNECTING
            diagnosticLog?.record(DiagnosticCategory.SYNC, "Network back online")
            start()
        }
    }

    fun reconnectNow() {
        stop()
        if (online) {
            _connectionState.value = LiveConnectionState.CONNECTING
            start()
        }
    }

    fun applyWorldSnapshot(snap: WorldEventSnapshot, immediate: Boolean = false): Boolean {
        val prev = _worldMeta.value
        if (!WorldSnapshotOrdering.isMonotonicallyNewer(prev, snap)) {
            return false
        }
        val bootChanged = prev != null && prev.bootId != snap.bootId
        val ttChanged = prev != null && prev.ttGen != snap.ttGen
        val overlayChanged = prev != null && prev.overlayGen != snap.overlayGen
        val forecastChanged = prev != null && prev.forecastGen != snap.forecastGen
        val calibChanged = prev != null && prev.calibWalOffset != snap.calibWalOffset
        val healthChanged = prev != null &&
            (prev.healthRev != snap.healthRev || !WorldSnapshotOrdering.sameSources(prev.sources, snap.sources))

        _worldMeta.value = snap
        if (overlayChanged) {
            _overlayPulseSeq.value += 1
        }
        val dataChanged = bootChanged || ttChanged || overlayChanged || forecastChanged || calibChanged
        if (prev != null && (dataChanged || healthChanged)) {
            val meta = WorldChangeMeta(
                bootChanged = bootChanged,
                ttChanged = ttChanged,
                overlayChanged = overlayChanged,
                forecastChanged = forecastChanged,
                calibChanged = calibChanged,
                healthChanged = healthChanged,
                immediate = immediate || bootChanged,
                snap = snap,
            )
            dispatchWorldChange(meta)
        }
        return true
    }

    private fun dispatchWorldChange(meta: WorldChangeMeta) {
        if (meta.immediate || coalesceMaxMs <= 0L) {
            activeCoalesceJob.getAndUpdate { null }?.cancel()
            pendingWorldChange.value = null
            _worldChanges.tryEmit(meta)
            return
        }
        pendingWorldChange.update { prev ->
            if (prev == null) {
                meta
            } else {
                WorldChangeMeta(
                    bootChanged = prev.bootChanged || meta.bootChanged,
                    ttChanged = prev.ttChanged || meta.ttChanged,
                    overlayChanged = prev.overlayChanged || meta.overlayChanged,
                    forecastChanged = prev.forecastChanged || meta.forecastChanged,
                    calibChanged = prev.calibChanged || meta.calibChanged,
                    healthChanged = prev.healthChanged || meta.healthChanged,
                    immediate = false,
                    snap = meta.snap,
                )
            }
        }
        if (activeCoalesceJob.value?.isActive == true) return
        val minDelay = coalesceMinMs.coerceAtLeast(0L)
        val maxDelay = coalesceMaxMs.coerceAtLeast(minDelay)
        val delayMs = if (maxDelay > minDelay) {
            random.nextLong(minDelay, maxDelay + 1L)
        } else {
            minDelay
        }
        lateinit var candidate: Job
        candidate = scope.launch(start = CoroutineStart.LAZY) {
            try {
                delay(delayMs)
                // Release slot BEFORE draining so concurrent writers never suffer a lost wakeup.
                if (activeCoalesceJob.compareAndSet(candidate, null)) {
                    val payload = pendingWorldChange.getAndUpdate { null }
                    if (payload != null) {
                        _worldChanges.tryEmit(payload)
                    }
                }
            } finally {
                activeCoalesceJob.compareAndSet(candidate, null)
            }
        }
        if (activeCoalesceJob.compareAndSet(null, candidate)) {
            candidate.start()
        } else {
            candidate.cancel()
        }
    }

    suspend fun requestManualRefresh(): ApiResult<RtRefreshResponse> =
        apiClient.refreshRt()

    private suspend fun runLoop() {
        var backoffMs = initialBackoffMs
        var consecutiveFailures = 0

        while (scope.isActive && online) {
            if (consecutiveFailures >= MAX_CONSECUTIVE_SSE_FAILURES) {
                runFallbackPollWindow()
                consecutiveFailures = 0
                backoffMs = initialBackoffMs
                continue
            }

            val eventsUrl = "${EndpointDefaults.normalize(endpointProvider.baseUrl)}/api/events"
            _connectionState.value = if (consecutiveFailures == 0) {
                LiveConnectionState.CONNECTING
            } else {
                LiveConnectionState.RECONNECTING
            }
            _streamMode.value = StreamMode.SSE

            var retryAfterMs: Long? = null
            var receivedWorld = false

            try {
                val session = httpClient.sseSession(urlString = eventsUrl)
                _connectionState.value = LiveConnectionState.LIVE
                diagnosticLog?.record(DiagnosticCategory.SSE, "SSE connected")

                var watchdogJob: Job? = null
                fun resetWatchdog() {
                    watchdogJob?.cancel()
                    watchdogJob = scope.launch {
                        delay(silenceWatchdogMs)
                        diagnosticLog?.record(
                            DiagnosticCategory.SSE,
                            "SSE silence watchdog expired (${silenceWatchdogMs}ms)",
                        )
                        session.cancel("SSE silence watchdog expired")
                    }
                }

                resetWatchdog()
                try {
                    session.incoming.collect { ev ->
                        resetWatchdog()
                        if (ev.event == "world") {
                            val rawData = ev.data
                            if (!rawData.isNullOrBlank()) {
                                val decoded = runCatching {
                                    RtrJson.decodeFromString<WorldEventSnapshot>(rawData)
                                }
                                decoded.onSuccess { snap ->
                                    receivedWorld = true
                                    consecutiveFailures = 0
                                    backoffMs = initialBackoffMs
                                    applyWorldSnapshot(snap)
                                }.onFailure { err ->
                                    diagnosticLog?.record(
                                        DiagnosticCategory.SSE,
                                        "SSE decode error: ${err.message}",
                                    )
                                }
                            }
                        }
                    }
                    diagnosticLog?.record(DiagnosticCategory.SSE, "SSE stream ended")
                } finally {
                    watchdogJob?.cancel()
                    session.cancel()
                }
                consecutiveFailures += 1
            } catch (e: CancellationException) {
                throw e
            } catch (e: SSEClientException) {
                consecutiveFailures += 1
                val resp = e.response
                if (resp?.status == HttpStatusCode.ServiceUnavailable) {
                    val retrySec = resp.headers[HttpHeaders.RetryAfter]?.trim()?.toLongOrNull()
                    if (retrySec != null && retrySec > 0L) {
                        retryAfterMs = retrySec * 1_000L
                    }
                }
                diagnosticLog?.record(
                    DiagnosticCategory.SSE,
                    "SSE error status=${resp?.status?.value ?: -1}: ${e.message ?: "disconnected"}",
                )
            } catch (t: Throwable) {
                consecutiveFailures += 1
                diagnosticLog?.record(
                    DiagnosticCategory.SSE,
                    "SSE error: ${t.message ?: t::class.simpleName}",
                )
            }

            if (!online || !scope.isActive) break
            if (consecutiveFailures < MAX_CONSECUTIVE_SSE_FAILURES) {
                _connectionState.value = LiveConnectionState.RECONNECTING
                val jitter = random.nextLong(0L, 600L)
                val waitMs = max(retryAfterMs ?: 0L, min(maxBackoffMs, backoffMs) + jitter)
                backoffMs = min(maxBackoffMs, backoffMs * 2L)
                delay(waitMs)
            }
        }
    }

    private suspend fun runFallbackPollWindow() {
        _connectionState.value = LiveConnectionState.FALLBACK_POLL
        _streamMode.value = StreamMode.POLL
        diagnosticLog?.record(DiagnosticCategory.SYNC, "Switching to /api/health fallback polling")

        var pollMs = initialPollMs
        var elapsedMs = 0L
        while (scope.isActive && online && elapsedMs < sseRetryFromPollMs) {
            when (val res = apiClient.getHealth()) {
                is ApiResult.Success -> {
                    val snap = WorldSnapshotOrdering.healthToWorldSnapshot(res.data)
                    if (snap != null) applyWorldSnapshot(snap)
                    pollMs = min(maxPollMs, (pollMs * 1.5).roundToLong())
                }
                else -> {
                    pollMs = min(maxPollMs, pollMs * 2L)
                }
            }
            val stepMs = min(pollMs, max(1_000L, sseRetryFromPollMs - elapsedMs))
            delay(stepMs)
            elapsedMs += stepMs
        }
    }
}
