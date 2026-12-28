package de.rtr.mobile.ui.state

import androidx.compose.runtime.Immutable
import de.rtr.mobile.data.OfflineSnapshotCache
import de.rtr.mobile.data.PinnedTripMetadata
import de.rtr.mobile.data.RecentSearchEntry
import de.rtr.mobile.data.ThemePreference
import de.rtr.mobile.data.UserPreferencesRepository
import de.rtr.mobile.data.UserPreferencesState
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.BottleneckRow
import de.rtr.mobile.domain.DEFAULT_FROM
import de.rtr.mobile.domain.DEFAULT_TO
import de.rtr.mobile.domain.DepartureItem
import de.rtr.mobile.domain.FallbackOption
import de.rtr.mobile.domain.Generations
import de.rtr.mobile.domain.HealthResponse
import de.rtr.mobile.domain.HubWalkOverride
import de.rtr.mobile.domain.IcePortalDomain
import de.rtr.mobile.domain.IcePortalProbeErrorKind
import de.rtr.mobile.domain.IcePortalProbeResult
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.LiveOverlay
import de.rtr.mobile.domain.McMetrics
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.PlannerDomain.API_ITINERARY_CAP
import de.rtr.mobile.domain.PlannerDomain.DEFAULT_WIN_SPAN
import de.rtr.mobile.domain.PlannerDomain.REVEAL_ROWS
import de.rtr.mobile.domain.PlannerSearch
import de.rtr.mobile.domain.PruneWitness
import de.rtr.mobile.domain.ReadyzResponse
import de.rtr.mobile.domain.RecoveryCandidate
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.domain.RtRefreshResponse
import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.domain.SimOverride
import de.rtr.mobile.domain.SortMode
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.TicketMode
import de.rtr.mobile.domain.TimeMode
import de.rtr.mobile.domain.TransferNode
import de.rtr.mobile.domain.TransferRecoveryMerge
import de.rtr.mobile.domain.TripStops
import de.rtr.mobile.domain.TripTrajectoryResponse
import de.rtr.mobile.domain.WalkPace
import de.rtr.mobile.domain.WorldEventSnapshot
import de.rtr.mobile.location.ApiModeBTransitLookup
import de.rtr.mobile.location.GpsSourceBadge
import de.rtr.mobile.location.IcePortalTrainMatcher
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.LocationPriority
import de.rtr.mobile.location.LocationProvider
import de.rtr.mobile.location.LocationQualityGate
import de.rtr.mobile.location.LocationRequestConfig
import de.rtr.mobile.location.ModeBMatchResult
import de.rtr.mobile.location.ModeBMatchSource
import de.rtr.mobile.location.ModeBTransitLookup
import de.rtr.mobile.location.PinnedTripProgress
import de.rtr.mobile.location.PinnedTripTracker
import de.rtr.mobile.location.QualityGateOutcome
import de.rtr.mobile.location.QualityPolicy
import de.rtr.mobile.location.TrackedLegSpec
import de.rtr.mobile.location.TrackingState
import de.rtr.mobile.location.UnpinnedTrainMatcher
import de.rtr.mobile.network.ApiResult
import de.rtr.mobile.network.DiagnosticCategory
import de.rtr.mobile.network.DiagnosticEntry
import de.rtr.mobile.network.EndpointDefaults
import de.rtr.mobile.network.IcePortalClient
import de.rtr.mobile.network.LiveConnectionState
import de.rtr.mobile.network.LiveSyncEngine
import de.rtr.mobile.network.MutableEndpointProvider
import de.rtr.mobile.network.NoOpIcePortalClient
import de.rtr.mobile.network.RedactedDiagnosticLog
import de.rtr.mobile.network.RtrApiClient
import de.rtr.mobile.network.StreamMode
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.merge
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

enum class RtrTab {
    PLANNER,
    HOTSPOTS,
    SETTINGS,
}

sealed interface RtrRoute {
    data class Tab(val tab: RtrTab) : RtrRoute
    data class ConnectionDetail(val depId: String) : RtrRoute
    data class TripTrajectory(val depId: String?, val tripId: String, val date: String) : RtrRoute
}

enum class HotspotSortKey(val wireKey: String, val label: String) {
    AVG_ADDED_DELAY("avg_added_delay", "Added delay"),
    AVG_DELAY("avg_delay", "Avg delay"),
    P_GT15("p_gt15", ">15m late"),
    CANCEL_RATE("cancel_rate", "Cancel rate"),
}

@Immutable
data class TripCacheEntry(
    val data: TripTrajectoryResponse? = null,
    val etag: String? = null,
    val isRevalidating: Boolean = false,
    val error: String? = null,
    val checkedOverlayGen: Long? = null,
    val bootId: String? = null,
)

@Immutable
data class HealthDiagnosticsUi(
    val checking: Boolean = false,
    val latencyMs: Long? = null,
    val readyz: ReadyzResponse? = null,
    val health: HealthResponse? = null,
    val error: String? = null,
)

@Immutable
data class IcePortalDiagnosticsUi(
    val checking: Boolean = false,
    val result: IcePortalProbeResult? = null,
)

@Immutable
data class ActiveTrackingUi(
    val metadata: PinnedTripMetadata,
    val itinerary: ResilientItinerary? = null,
    val legs: List<TrackedLegSpec> = emptyList(),
    val progress: PinnedTripProgress? = null,
    val fgsActive: Boolean = false,
    val statusNote: String? = null,
)

@Immutable
data class ModeBUiState(
    val visible: Boolean = false,
    val awaitingPermission: Boolean = false,
    val loading: Boolean = false,
    val checkingOnboardWifi: Boolean = false,
    val statusHint: String? = null,
    val locationDisabled: Boolean = false,
    val coarsePermissionOnly: Boolean = false,
    val result: ModeBMatchResult? = null,
    val error: String? = null,
)

@Immutable
data class RecoveryUiState(
    val visible: Boolean = false,
    val stationId: String = "",
    val stationName: String = "",
    val scheduledTransferDepMin: Int? = null,
    val planScheduledArrMin: Int? = null,
    val destName: String? = null,
    val date: String = BerlinClock.berlinTodayISO(),
    val depId: String? = null,
    val transferNode: TransferNode? = null,
    val originCancelFallbacks: List<FallbackOption> = emptyList(),
    val departures: List<DepartureItem> = emptyList(),
    val mergedCandidates: List<RecoveryCandidate> = emptyList(),
    val loading: Boolean = false,
    val error: String? = null,
    val errorRetryable: Boolean = true,
)

@Immutable
data class AutocompleteUiState(
    val items: List<StationSearchItem> = emptyList(),
    val loading: Boolean = false,
    val hasSearched: Boolean = false,
    val fromCache: Boolean = false,
)

@Immutable
data class PlannerUiState(
    val search: PlannerSearch = PlannerSearch(from = DEFAULT_FROM, to = DEFAULT_TO),
    val routeData: RouteApiResponse? = null,
    val loading: Boolean = false,
    val isRevalidating: Boolean = false,
    val showingCachedOffline: Boolean = false,
    val error: String? = null,
    val pagerBusy: String? = null, // "earlier" | "later"
    val pagerError: String? = null,
    val laterExhausted: Boolean = false,
    val hasDeferredLiveUpdate: Boolean = false,
    val dayRolloverPending: Boolean = false,
    val loadedMinDepMin: Int? = null,
    val earlierPrependedCutoffMin: Int? = null,
    val dataKey: String? = null,
    val nowMs: Long = BerlinClock.nowMs(),
    val berlinDate: String = BerlinClock.berlinTodayISO(),
    val fromAc: AutocompleteUiState = AutocompleteUiState(),
    val toAc: AutocompleteUiState = AutocompleteUiState(),
    val nearestLoadingSide: String? = null,
    val nearestError: String? = null,
    val isScrolled: Boolean = false,
)

@Immutable
data class HotspotsUiState(
    val rows: List<BottleneckRow> = emptyList(),
    val loading: Boolean = false,
    val isRevalidating: Boolean = false,
    val hasDeferredUpdate: Boolean = false,
    val error: String? = null,
    val query: String = "",
    val sortBy: HotspotSortKey = HotspotSortKey.AVG_ADDED_DELAY,
    val minEventsUsed: Int? = null,
    val showingCachedOffline: Boolean = false,
    val isScrolled: Boolean = false,
)

@Immutable
data class RtrAppUiState(
    val currentTab: RtrTab = RtrTab.PLANNER,
    val backStack: List<RtrRoute> = listOf(RtrRoute.Tab(RtrTab.PLANNER)),
    val prefs: UserPreferencesState = UserPreferencesState(endpointUrl = EndpointDefaults.DEBUG_TAILSCALE_URL),
    val isDebug: Boolean = true,
    val planner: PlannerUiState = PlannerUiState(),
    val hotspots: HotspotsUiState = HotspotsUiState(),
    val liveConnectionState: LiveConnectionState = LiveConnectionState.CONNECTING,
    val streamMode: StreamMode = StreamMode.IDLE,
    val worldMeta: WorldEventSnapshot? = null,
    val liveOverlay: LiveOverlay? = null,
    val refreshFeedback: String? = null,
    val refreshFeedbackIsError: Boolean = false,
    val isRefreshingRt: Boolean = false,
    val simOverrides: Map<String, SimOverride> = emptyMap(),
    val tripCache: Map<String, TripCacheEntry> = emptyMap(),
    val tracking: ActiveTrackingUi? = null,
    val pendingResumeTrip: PinnedTripMetadata? = null,
    val modeB: ModeBUiState = ModeBUiState(),
    val recovery: RecoveryUiState = RecoveryUiState(),
    val healthDiagnostics: HealthDiagnosticsUi = HealthDiagnosticsUi(),
    val icePortalDiagnostics: IcePortalDiagnosticsUi = IcePortalDiagnosticsUi(),
    val diagnosticEntries: List<DiagnosticEntry> = emptyList(),
    val cacheClearedBanner: String? = null,
    val endpointSaveError: String? = null,
    val endpointSavedBanner: String? = null,
) {
    val activeRoute: RtrRoute get() = backStack.lastOrNull() ?: RtrRoute.Tab(currentTab)
}

class RtrAppController(
    private val scope: CoroutineScope,
    private val apiClient: RtrApiClient,
    private val endpointProvider: MutableEndpointProvider,
    private val liveSync: LiveSyncEngine,
    private val prefsRepo: UserPreferencesRepository,
    private val offlineCache: OfflineSnapshotCache,
    private val locationProvider: LocationProvider,
    private val diagnosticLog: RedactedDiagnosticLog,
    private val platformServices: PlatformServices = NoOpPlatformServices,
    private val modeBLookup: ModeBTransitLookup = ApiModeBTransitLookup(apiClient),
    private val icePortalClient: IcePortalClient = NoOpIcePortalClient,
) {
    private val _state = MutableStateFlow(
        RtrAppUiState(
            isDebug = platformServices.isDebug,
            prefs = UserPreferencesState(endpointUrl = EndpointDefaults.defaultUrl(platformServices.isDebug)),
        )
    )
    val state: StateFlow<RtrAppUiState> = _state.asStateFlow()

    companion object {
        const val SHORTCUT_RESUME_TRIP_ID = "__rtr_resume_pinned__"
        const val NEAREST_MAX_CACHE_AGE_MS = 5 * 60_000L
        const val NEAREST_FIX_TIMEOUT_MS = 8_000L
        const val MODE_B_FRESH_CACHE_MS = 15_000L
        const val MODE_B_TOTAL_TIMEOUT_MS = 6_000L
        const val MODE_B_SINGLE_FIX_GRACE_MS = 1_500L
    }

    private var fetchSeq: Long = 0L
    private var loudPendingSeq: Long? = null
    private var silentPendingCount: Int = 0
    private var hotspotsSilentPendingCount: Int = 0
    private var hotspotsReqSeq: Long = 0L
    private var bootEpoch: Long = 0L
    private var lastObservedBootId: String? = null
    private var activeRouteJob: Job? = null
    private var fromAcJob: Job? = null
    private var toAcJob: Job? = null
    private var hubWalkDebounceJob: Job? = null
    private var startTrackingJob: Job? = null
    private var trackingJob: Job? = null
    private var trackingTickJob: Job? = null
    private var onboardTelemetryJob: Job? = null
    private var probeIcePortalJob: Job? = null
    private var modeBJob: Job? = null
    private var recoveryJob: Job? = null
    private var initialPrefsLoaded: Boolean = false
    private var pendingShortcutCorridorId: String? = null
    private var lastSyncedShortcutsKey: Pair<List<SavedCorridor>, Boolean>? = null

    private var loadedThroughMin: Int? = null
    private var loadedMinDepMin: Int? = null
    private var dataSearch: PlannerSearch? = null
    private var dataDate: String? = null
    private var dataSearchKey: String? = null
    private var lastFetchedQueryKey: String = ""
    private var minDepOverride: Int? = null
    private var lastRouteEtag: Pair<String, String>? = null
    private var healthReqSeq: Long = 0L
    private var lastCommittedGen: Triple<String, Generations, Long>? = null
    private var hotspotsEtag: String? = null
    private var initialBerlinDate: String = BerlinClock.berlinTodayISO()
    private val deferReasons = LinkedHashSet<String>()
    private var trackerInstance: PinnedTripTracker? = null
    private var lastNotifiedAlertStop: String? = null
    private var started = false

    fun start() {
        if (started) return
        started = true

        // 1. Observe preferences
        scope.launch {
            var initialLoaded = false
            prefsRepo.stateFlow.collectLatest { prefs ->
                if (prefs.endpointUrl != endpointProvider.baseUrl) {
                    endpointProvider.updateBaseUrl(prefs.endpointUrl)
                }
                _state.update { cur ->
                    val resumeCandidate = if (!initialLoaded && cur.tracking == null) prefs.pinnedTrip else cur.pendingResumeTrip
                    cur.copy(
                        prefs = prefs,
                        pendingResumeTrip = resumeCandidate,
                    )
                }
                syncShortcutsIfChanged(prefs)
                if (!initialLoaded) {
                    initialLoaded = true
                    initialPrefsLoaded = true
                    val pendingShortcut = pendingShortcutCorridorId
                    pendingShortcutCorridorId = null
                    val initialSearch = when {
                        pendingShortcut != null && pendingShortcut != SHORTCUT_RESUME_TRIP_ID -> {
                            val match = prefs.savedCorridors.firstOrNull { it.id == pendingShortcut }
                            if (match != null) {
                                PlannerSearch(
                                    from = match.fromName,
                                    to = match.toName,
                                    mode = match.mode.takeIf { it != TicketMode.FLEX },
                                    pace = match.walkPace.takeIf { it != WalkPace.NORMAL },
                                    style = match.preset.takeIf { it != de.rtr.mobile.domain.StylePreset.BALANCED },
                                    transfers = match.maxTransfers,
                                )
                            } else {
                                prefs.lastSearch?.takeIf { !it.from.isNullOrBlank() || !it.to.isNullOrBlank() }?.copy(sort = null)
                                    ?: PlannerSearch(from = DEFAULT_FROM, to = DEFAULT_TO, pace = prefs.defaultWalkPace)
                            }
                        }
                        else -> prefs.lastSearch?.takeIf { !it.from.isNullOrBlank() || !it.to.isNullOrBlank() }?.copy(sort = null)
                            ?: PlannerSearch(from = DEFAULT_FROM, to = DEFAULT_TO, pace = prefs.defaultWalkPace)
                    }
                    _state.update { it.copy(planner = it.planner.copy(search = initialSearch)) }
                    liveSync.start()
                    fetchInitialHealth()
                    fetchRoutes(initialSearch, fresh = true)
                    if (pendingShortcut == SHORTCUT_RESUME_TRIP_ID) {
                        val pinned = prefs.pinnedTrip
                        if (pinned != null) {
                            resumePendingTrip()
                            openTripTrajectory(depId = pinned.depId, tripId = pinned.tripId, date = pinned.date)
                        }
                    }
                }
            }
        }

        // 2. Observe diagnostic log
        scope.launch {
            diagnosticLog.snapshot.collectLatest { entries ->
                _state.update { it.copy(diagnosticEntries = entries) }
            }
        }

        // 3. Observe SSE live sync state & worldMeta
        scope.launch {
            liveSync.connectionState.collectLatest { conn ->
                _state.update { it.copy(liveConnectionState = conn) }
            }
        }
        scope.launch {
            liveSync.streamMode.collectLatest { mode ->
                _state.update { it.copy(streamMode = mode) }
            }
        }
        scope.launch {
            liveSync.worldMeta.collectLatest { wm ->
                if (wm != null) {
                    val wmBootId = wm.bootId
                    val prevObservedBoot = lastObservedBootId
                    val observedEpoch = bootEpoch
                    lastObservedBootId = wmBootId
                    scope.launch {
                        val flushed = offlineCache.onBootIdChanged(wmBootId)
                        if (flushed && observedEpoch == bootEpoch && (prevObservedBoot == null || lastObservedBootId == wmBootId)) {
                            // Never wipe fresh in-memory entries already fetched for wmBootId.
                            if (_state.value.tripCache.values.any { it.bootId != wmBootId }) {
                                _state.update { cur ->
                                    cur.copy(tripCache = cur.tripCache.filterValues { it.bootId == wmBootId })
                                }
                            }
                            if (prevObservedBoot == null) {
                                bootEpoch += 1L
                                lastRouteEtag = null
                                hotspotsEtag = null
                                lastCommittedGen = null
                            }
                        }
                    }
                    if (wm.berlinDate.isNotBlank() && wm.berlinDate > initialBerlinDate) {
                        _state.update { it.copy(planner = it.planner.copy(dayRolloverPending = true)) }
                    } else if (wm.berlinDate.isNotBlank() && _state.value.worldMeta == null) {
                        initialBerlinDate = wm.berlinDate
                    }
                }
                _state.update { cur ->
                    val viewDate = cur.planner.search.date ?: cur.planner.routeData?.date
                    val nextLive = if (wm != null && (viewDate == null || wm.berlinDate.isBlank() || viewDate == wm.berlinDate)) {
                        LiveOverlay(
                            dateStr = wm.berlinDate,
                            feedTimestamp = wm.feedTs,
                            totalEntities = cur.liveOverlay?.totalEntities ?: wm.matchedTrips,
                            matchedTrips = wm.matchedTrips,
                            delayedTrips = wm.delayedTrips,
                            canceledTrips = wm.canceledTrips,
                            lastRefreshSource = wm.source,
                            simulatedTripIds = cur.simOverrides.keys.toList(),
                        )
                    } else cur.liveOverlay
                    cur.copy(
                        worldMeta = wm,
                        liveOverlay = nextLive,
                        planner = cur.planner.copy(
                            berlinDate = wm?.berlinDate?.takeIf { it.isNotBlank() } ?: cur.planner.berlinDate
                        ),
                    )
                }
            }
        }

        // 4. React to SSE world changes
        scope.launch {
            liveSync.worldChanges.collect { meta ->
                if (meta.bootChanged) {
                    bootEpoch += 1L
                    lastRouteEtag = null
                    lastCommittedGen = null
                    hotspotsEtag = null
                    _state.update { it.copy(tripCache = emptyMap()) }
                }
                if (meta.bootChanged || meta.ttChanged) {
                    fetchInitialHealth()
                }
                val cur = _state.value
                val activeDate = cur.planner.search.date ?: cur.planner.berlinDate
                val isFutureDate = activeDate > (meta.snap.berlinDate.ifBlank { cur.planner.berlinDate })
                val warmingChanged = cur.planner.routeData != null &&
                    (cur.planner.routeData.forecastWarming ?: false) != meta.snap.forecastWarming
                val needsRouteRefetch = meta.bootChanged ||
                    meta.ttChanged ||
                    meta.forecastChanged ||
                    meta.calibChanged ||
                    warmingChanged ||
                    (meta.overlayChanged && !isFutureDate)

                if (needsRouteRefetch && lastFetchedQueryKey.isNotEmpty()) {
                    if (deferReasons.isNotEmpty() && !meta.bootChanged) {
                        _state.update { it.copy(planner = it.planner.copy(hasDeferredLiveUpdate = true)) }
                    } else {
                        _state.update { it.copy(planner = it.planner.copy(hasDeferredLiveUpdate = false)) }
                        fetchRoutes(cur.planner.search, minDepOverride = minDepOverride, silent = true, carryOver = true)
                    }
                }

                // Revalidate cached trips that might be open
                val activeRoute = cur.activeRoute
                if (activeRoute is RtrRoute.TripTrajectory) {
                    val tripIsFuture = activeRoute.date > (meta.snap.berlinDate.ifBlank { cur.planner.berlinDate })
                    val tripNeedsRefresh = meta.bootChanged ||
                        meta.ttChanged ||
                        meta.forecastChanged ||
                        (meta.overlayChanged && !tripIsFuture)
                    if (tripNeedsRefresh) {
                        loadTrip(
                            tripId = activeRoute.tripId,
                            date = activeRoute.date,
                            force = false,
                            bypassOverlayCheck = meta.bootChanged || meta.ttChanged || meta.forecastChanged,
                        )
                    }
                }

                // Revalidate hotspots if on hotspots tab or loaded
                if (meta.bootChanged || meta.ttChanged || meta.overlayChanged) {
                    if (cur.hotspots.rows.isNotEmpty()) {
                        if (cur.hotspots.query.isNotBlank() || cur.hotspots.isScrolled) {
                            _state.update { it.copy(hotspots = it.hotspots.copy(hasDeferredUpdate = true)) }
                        } else if (cur.currentTab == RtrTab.HOTSPOTS) {
                            loadHotspots(silent = true)
                        }
                    }
                }
            }
        }

        // 5. Clock ticker (15s)
        scope.launch {
            while (isActive) {
                delay(15_000L)
                val now = BerlinClock.nowMs()
                _state.update { cur ->
                    cur.copy(
                        planner = cur.planner.copy(
                            nowMs = now,
                            berlinDate = cur.worldMeta?.berlinDate?.takeIf { it.isNotBlank() }
                                ?: BerlinClock.berlinTodayISO(now),
                        )
                    )
                }
            }
        }
    }

    private fun fetchInitialHealth() {
        val seq = ++healthReqSeq
        scope.launch {
            when (val res = apiClient.getHealth()) {
                is ApiResult.Success -> {
                    if (seq != healthReqSeq) return@launch
                    _state.update { cur ->
                        val viewDate = cur.planner.search.date
                        val live = if (viewDate == null || res.data.live.dateStr == null || viewDate == res.data.live.dateStr) {
                            res.data.live
                        } else cur.liveOverlay
                        cur.copy(
                            liveOverlay = live ?: cur.liveOverlay,
                            healthDiagnostics = cur.healthDiagnostics.copy(health = res.data),
                        )
                    }
                }
                else -> Unit
            }
        }
    }

    // ---- Navigation ----

    fun selectTab(tab: RtrTab) {
        _state.update { cur ->
            cur.copy(
                currentTab = tab,
                backStack = listOf(RtrRoute.Tab(tab)),
            )
        }
        if (tab == RtrTab.HOTSPOTS && _state.value.hotspots.rows.isEmpty() && !_state.value.hotspots.loading) {
            loadHotspots(silent = false)
        }
        if (tab == RtrTab.SETTINGS && _state.value.healthDiagnostics.readyz == null) {
            runHealthCheck()
        }
    }

    fun openConnectionDetail(depId: String) {
        _state.update { cur ->
            val base = listOf(RtrRoute.Tab(RtrTab.PLANNER))
            cur.copy(
                currentTab = RtrTab.PLANNER,
                backStack = base + RtrRoute.ConnectionDetail(depId),
            )
        }
    }

    fun openTripTrajectory(depId: String?, tripId: String, date: String? = null) {
        val effDate = date ?: _state.value.planner.search.date ?: _state.value.planner.berlinDate
        _state.update { cur ->
            val stack = if (depId != null) {
                listOf(
                    RtrRoute.Tab(RtrTab.PLANNER),
                    RtrRoute.ConnectionDetail(depId),
                    RtrRoute.TripTrajectory(depId, tripId, effDate),
                )
            } else {
                listOf(
                    RtrRoute.Tab(cur.currentTab),
                    RtrRoute.TripTrajectory(null, tripId, effDate),
                )
            }
            cur.copy(backStack = stack)
        }
        loadTrip(tripId, effDate, force = false)
    }

    fun navigateBack(): Boolean {
        val cur = _state.value
        if (cur.recovery.visible) {
            closeRecoverySheet()
            return true
        }
        if (cur.modeB.visible) {
            closeModeBSheet()
            return true
        }
        if (cur.backStack.size > 1) {
            _state.update { it.copy(backStack = it.backStack.dropLast(1)) }
            return true
        }
        if (cur.currentTab != RtrTab.PLANNER) {
            selectTab(RtrTab.PLANNER)
            return true
        }
        return false
    }

    fun restoreNavRoute(depId: String?, tripId: String?, tabName: String?) {
        val tab = RtrTab.entries.firstOrNull { it.name == tabName } ?: RtrTab.PLANNER
        if (tripId != null) {
            openTripTrajectory(depId, tripId)
        } else if (depId != null) {
            openConnectionDetail(depId)
        } else {
            selectTab(tab)
        }
    }

    // ---- Defer / Scroll tracking ----

    fun setListScrolled(scrolled: Boolean) {
        val prev = _state.value.planner.isScrolled
        if (prev == scrolled) return
        _state.update { it.copy(planner = it.planner.copy(isScrolled = scrolled)) }
    }

    fun setHotspotsScrolled(scrolled: Boolean) {
        val prev = _state.value.hotspots.isScrolled
        if (prev == scrolled) return
        _state.update { it.copy(hotspots = it.hotspots.copy(isScrolled = scrolled)) }
    }

    fun onAppForegrounded() {
        val now = BerlinClock.nowMs()
        _state.update { cur ->
            val nextDate = cur.worldMeta?.berlinDate?.takeIf { it.isNotBlank() }
                ?: BerlinClock.berlinTodayISO(now)
            cur.copy(planner = cur.planner.copy(nowMs = now, berlinDate = nextDate))
        }
        val cur = _state.value
        val today = cur.planner.berlinDate
        if (lastFetchedQueryKey.isNotEmpty()) {
            val activeDate = cur.planner.search.date ?: today
            if (activeDate <= today) {
                if (deferReasons.isNotEmpty()) {
                    _state.update { it.copy(planner = it.planner.copy(hasDeferredLiveUpdate = true)) }
                } else {
                    fetchRoutes(cur.planner.search, minDepOverride = minDepOverride, silent = true, carryOver = true)
                }
            }
        }
        val activeRoute = cur.activeRoute
        if (activeRoute is RtrRoute.TripTrajectory && activeRoute.date <= today) {
            loadTrip(activeRoute.tripId, activeRoute.date, force = false)
        }
        if (cur.currentTab == RtrTab.HOTSPOTS && cur.hotspots.rows.isNotEmpty()) {
            if (cur.hotspots.query.isNotBlank() || cur.hotspots.isScrolled) {
                _state.update { it.copy(hotspots = it.hotspots.copy(hasDeferredUpdate = true)) }
            } else {
                loadHotspots(silent = true)
            }
        }
    }

    fun setDeferLiveUpdate(reason: String, defer: Boolean) {
        if (defer) deferReasons.add(reason) else deferReasons.remove(reason)
    }

    fun applyDeferredLiveUpdate() {
        _state.update { it.copy(planner = it.planner.copy(hasDeferredLiveUpdate = false)) }
        val cur = _state.value
        fetchRoutes(cur.planner.search, minDepOverride = minDepOverride, silent = true, carryOver = true)
    }

    fun dismissDayRolloverAndJumpNow() {
        initialBerlinDate = _state.value.worldMeta?.berlinDate?.takeIf { it.isNotBlank() }
            ?: BerlinClock.berlinTodayISO()
        _state.update { it.copy(planner = it.planner.copy(dayRolloverPending = false)) }
        jumpToNow()
    }

    // ---- Search & Pagination ----

    private fun buildSearchDataKey(search: PlannerSearch, date: String): String {
        val eff = PlannerDomain.effectiveStyleParams(search)
        return listOf(
            (search.from ?: DEFAULT_FROM).trim(),
            (search.to ?: DEFAULT_TO).trim(),
            date,
            search.time ?: "now",
            (search.timeMode ?: TimeMode.DEP).wireValue,
            (search.mode ?: de.rtr.mobile.domain.TicketMode.FLEX).wireValue,
            search.transfers?.toString() ?: "any",
            PlannerDomain.resolveWalkPace(search).wireValue,
            eff.theta.toString(),
            eff.miss.toString(),
        ).joinToString("|")
    }

    private fun buildQueryKey(
        search: PlannerSearch,
        walks: Map<String, HubWalkOverride>,
        sims: Map<String, SimOverride>,
    ): String = listOf(
        buildSearchDataKey(search, search.date ?: _state.value.planner.berlinDate),
        PlannerDomain.serializeHubWalksParam(walks),
        PlannerDomain.serializeSimParam(sims),
    ).joinToString("#")

    fun clearEarlierPrepend() {
        if (_state.value.planner.earlierPrependedCutoffMin == null) return
        _state.update { it.copy(planner = it.planner.copy(earlierPrependedCutoffMin = null)) }
    }

    fun updateSearch(transform: (PlannerSearch) -> PlannerSearch) {
        val prev = _state.value.planner.search
        val next = normalizeSearch(transform(prev))
        val sims = if (next.sim != prev.sim) PlannerDomain.parseSimParam(next.sim) else _state.value.simOverrides
        val sortChanged = next.sort != prev.sort
        _state.update {
            it.copy(
                simOverrides = sims,
                planner = it.planner.copy(
                    search = next,
                    earlierPrependedCutoffMin = if (sortChanged) null else it.planner.earlierPrependedCutoffMin,
                ),
            )
        }
        scope.launch {
            prefsRepo.saveLastSearch(next.copy(sort = null))
            if (!next.from.isNullOrBlank() && !next.to.isNullOrBlank()) {
                prefsRepo.recordRecentSearch(next.from!!, next.to!!)
            }
        }
        val queryKey = buildQueryKey(next, _state.value.prefs.hubWalks, sims)
        val clearedToNow = prev.winStart != null &&
            next.winStart == null &&
            next.time == null &&
            (next.date == null || next.date == _state.value.planner.berlinDate) &&
            (next.timeMode ?: TimeMode.DEP) == TimeMode.DEP

        if (queryKey == lastFetchedQueryKey && !clearedToNow) {
            val loadedMin = loadedMinDepMin
            if (
                next.timeMode != TimeMode.ARR &&
                next.winStart != null &&
                loadedMin != null &&
                next.winStart!! < loadedMin
            ) {
                minDepOverride = max(0, next.winStart!!)
                fetchRoutes(next, minDepOverride = minDepOverride, silent = false, fresh = false)
            }
            return
        }
        minDepOverride = null
        fetchRoutes(next, minDepOverride = null, silent = false, fresh = true)
    }

    private fun normalizeSearch(s: PlannerSearch): PlannerSearch {
        val today = _state.value.planner.berlinDate
        return s.copy(
            time = s.time?.takeIf { it.isNotBlank() },
            date = s.date?.takeIf { it.isNotBlank() && it != today },
            timeMode = s.timeMode?.takeIf { it == TimeMode.ARR },
            mode = s.mode?.takeIf { it != de.rtr.mobile.domain.TicketMode.FLEX },
            pace = s.pace?.takeIf { it != WalkPace.NORMAL },
            sort = s.sort?.takeIf { it == SortMode.BEST },
            pareto = s.pareto?.takeIf { it },
            fastest = s.fastest?.takeIf { !it },
            chart = s.chart?.takeIf { it },
            shadows = s.shadows?.takeIf { it },
            sim = s.sim?.takeIf { it.isNotBlank() },
        )
    }

    fun swapStations() {
        platformServices.triggerHapticClick()
        val cur = _state.value.planner.search
        val from = cur.from ?: DEFAULT_FROM
        val to = cur.to ?: DEFAULT_TO
        updateSearch {
            it.copy(
                from = to,
                to = from,
                winStart = null,
                winSpan = null,
            )
        }
    }

    fun jumpToNow() {
        updateSearch { PlannerDomain.resetSearchToNow(it) }
    }

    fun refreshRoute() {
        val cur = _state.value
        fetchRoutes(cur.planner.search, minDepOverride = minDepOverride, silent = false, fresh = true)
        scope.launch {
            liveSync.requestManualRefresh()
        }
    }

    fun fetchRoutes(
        search: PlannerSearch = _state.value.planner.search,
        minDepOverride: Int? = this.minDepOverride,
        walksOverride: Map<String, HubWalkOverride> = _state.value.prefs.hubWalks,
        simsOverride: Map<String, SimOverride> = _state.value.simOverrides,
        silent: Boolean = false,
        fresh: Boolean = false,
        carryOver: Boolean = false,
    ) {
        val fromName = (search.from ?: DEFAULT_FROM).trim()
        val toName = (search.to ?: DEFAULT_TO).trim()
        val todayISO = _state.value.planner.berlinDate
        val date = search.date ?: todayISO
        val isToday = date == todayISO
        val dKey = buildSearchDataKey(search, date)
        val qKey = buildQueryKey(search, walksOverride, simsOverride)

        if (fromName.isNotEmpty() && toName.isNotEmpty() && fromName.equals(toName, ignoreCase = true)) {
            if (!silent) {
                activeRouteJob?.cancel()
                dataSearchKey = null
                loadedThroughMin = null
                _state.update {
                    it.copy(
                        planner = it.planner.copy(
                            routeData = null,
                            loading = false,
                            error = "Origin and destination must be different stations.",
                            dataKey = null,
                            laterExhausted = false,
                            earlierPrependedCutoffMin = null,
                        )
                    )
                }
            }
            return
        }

        // A silent live poll must never supersede a pending user-visible fetch
        // (it would drop that fetch's result and leave `loading` stuck).
        if (silent && loudPendingSeq != null) return

        if (!silent) {
            activeRouteJob?.cancel()
        }
        val mySeq = ++fetchSeq
        if (!silent) {
            loudPendingSeq = mySeq
        }
        lastFetchedQueryKey = qKey

        val job = scope.launch {
            if (silent) {
                silentPendingCount += 1
            }
            try {
            val (minDepMin, firstEndMin) = PlannerDomain.computeFirstPageBounds(
                search = search,
                todayISO = todayISO,
                nowBerlinMin = BerlinClock.berlinCurrentMin(),
                minDepOverride = minDepOverride,
            )

            val winBase = search.winStart ?: minDepMin
            val urlCoverTarget = if (search.timeMode != TimeMode.ARR && (search.winSpan ?: 0) > DEFAULT_WIN_SPAN) {
                min(BerlinClock.SERVICE_DAY_END_MIN, max(0, winBase) + search.winSpan!!)
            } else null
            val refreshCoverTarget = if (!fresh && dataSearchKey == dKey && _state.value.planner.routeData != null) {
                loadedThroughMin
            } else null
            val coverTarget = when {
                refreshCoverTarget != null && urlCoverTarget != null -> max(refreshCoverTarget, urlCoverTarget)
                else -> refreshCoverTarget ?: urlCoverTarget
            }

            val isSinglePage = coverTarget == null || coverTarget <= firstEndMin
            val etagKey = "$dKey|$minDepMin|$firstEndMin|${PlannerDomain.serializeHubWalksParam(walksOverride)}"
            val canUseEtag = silent && simsOverride.isEmpty() && isSinglePage && lastRouteEtag?.first == etagKey
            val ifNoneMatch = if (canUseEtag) lastRouteEtag?.second else null

            _state.update { cur ->
                cur.copy(
                    planner = cur.planner.copy(
                        loading = if (!silent) true else cur.planner.loading,
                        isRevalidating = if (silent) true else cur.planner.isRevalidating,
                        error = if (!silent) null else cur.planner.error,
                        pagerError = null,
                    )
                )
            }

            val firstParams = PlannerDomain.buildRouteQueryParams(
                search = search,
                date = date,
                minDepMin = minDepMin,
                maxDepMin = firstEndMin,
                walks = walksOverride,
                sims = simsOverride,
            )
            val firstRes = apiClient.getRoute(firstParams, ifNoneMatch = ifNoneMatch)
            if (mySeq != fetchSeq) return@launch

            when (firstRes) {
                is ApiResult.NotModified -> {
                    if (firstRes.etag != null) {
                        lastRouteEtag = etagKey to firstRes.etag!!
                    }
                    return@launch
                }
                is ApiResult.HttpError, is ApiResult.NetworkError -> {
                    val errMsg = when (firstRes) {
                        is ApiResult.HttpError -> firstRes.message
                        is ApiResult.NetworkError -> firstRes.message
                    }
                    if (!silent) {
                        // Offline fallback from Okio cache if matching corridor
                        val cached = offlineCache.loadRouteSnapshot()
                        if (
                            cached != null &&
                            cached.data.originName.equals(fromName, ignoreCase = true) &&
                            cached.data.destName.equals(toName, ignoreCase = true)
                        ) {
                            _state.update {
                                it.copy(
                                    planner = it.planner.copy(
                                        routeData = cached.data,
                                        loading = false,
                                        showingCachedOffline = true,
                                        error = "$errMsg Showing saved offline snapshot.",
                                        dataKey = dKey,
                                        earlierPrependedCutoffMin = null,
                                    ),
                                    liveOverlay = cached.data.live,
                                )
                            }
                        } else {
                            dataSearchKey = null
                            loadedThroughMin = null
                            _state.update {
                                it.copy(
                                    planner = it.planner.copy(
                                        routeData = null,
                                        loading = false,
                                        showingCachedOffline = false,
                                        error = errMsg,
                                        dataKey = null,
                                        laterExhausted = false,
                                        earlierPrependedCutoffMin = null,
                                    )
                                )
                            }
                        }
                    }
                    return@launch
                }
                is ApiResult.Success -> {
                    val firstData = firstRes.data
                    val worldSnap = _state.value.worldMeta
                    val respGen = firstData.generations
                    val prevCommit = lastCommittedGen
                    if (
                        silent &&
                        respGen != null &&
                        prevCommit != null &&
                        worldSnap != null &&
                        prevCommit.first == worldSnap.bootId &&
                        (
                            respGen.timetable < prevCommit.second.timetable ||
                                (respGen.timetable == prevCommit.second.timetable && respGen.overlay < prevCommit.second.overlay) ||
                                (respGen.timetable == prevCommit.second.timetable && respGen.overlay == prevCommit.second.overlay && respGen.forecast < prevCommit.second.forecast)
                            )
                    ) {
                        return@launch
                    }

                    var itineraries = PlannerDomain.deduplicateItineraries(firstData.itineraries)
                    var through = PlannerDomain.pageCoveredThrough(
                        data = firstData,
                        rawCount = firstData.itineraries.size,
                        windowEndMin = firstEndMin,
                        fromMin = minDepMin,
                    )
                    var didPaginate = false
                    var didMerge = false
                    if (coverTarget != null) {
                        var page = 0
                        while (page < 12 && through < coverTarget && through < BerlinClock.SERVICE_DAY_END_MIN) {
                            didPaginate = true
                            val moreParams = PlannerDomain.buildRouteQueryParams(
                                search = search,
                                date = date,
                                minDepMin = through,
                                maxDepMin = BerlinClock.SERVICE_DAY_END_MIN,
                                walks = walksOverride,
                                sims = simsOverride,
                            )
                            val more = apiClient.getRoute(moreParams)
                            if (mySeq != fetchSeq) return@launch
                            if (more !is ApiResult.Success || more.data.date != firstData.date) break
                            val merged = PlannerDomain.mergeItineraries(itineraries, more.data.itineraries)
                            if (merged.second > 0) didMerge = true
                            itineraries = merged.first
                            through = PlannerDomain.pageCoveredThrough(
                                data = more.data,
                                rawCount = more.data.itineraries.size,
                                windowEndMin = BerlinClock.SERVICE_DAY_END_MIN,
                                fromMin = through,
                            )
                            page++
                        }
                    }

                    val prevRouteData = _state.value.planner.routeData
                    val prevItins = prevRouteData?.itineraries
                    if (carryOver && !fresh && dataSearchKey == dKey && prevItins != null) {
                        val cutoffMin = BerlinClock.berlinCurrentMin() - 30
                        val kept = prevItins.filter { !(isToday && it.depMin < cutoffMin) }
                        val merged = PlannerDomain.mergeItineraries(itineraries, kept)
                        if (merged.second > 0) didMerge = true
                        itineraries = merged.first
                    }

                    val sharedItins = if (!fresh && dataSearchKey == dKey && prevRouteData != null) {
                        shareUnchangedItineraries(prevItins, itineraries)
                    } else {
                        itineraries
                    }

                    val finalData = firstData.copy(
                        itineraries = sharedItins,
                        prunedBy = if (didMerge) null else firstData.prunedBy,
                    )
                    if (firstRes.etag != null && simsOverride.isEmpty() && isSinglePage && !didPaginate) {
                        lastRouteEtag = etagKey to firstRes.etag!!
                    } else {
                        lastRouteEtag = null
                    }
                    if (respGen != null && worldSnap != null) {
                        lastCommittedGen = Triple(worldSnap.bootId, respGen, worldSnap.calibWalOffset)
                    }

                    val itinsChanged = prevItins !== sharedItins
                    val prevLive = prevRouteData?.live
                    val liveChanged = prevLive?.feedTimestamp != finalData.live.feedTimestamp ||
                        prevLive.delayedTrips != finalData.live.delayedTrips ||
                        prevLive.canceledTrips != finalData.live.canceledTrips ||
                        prevLive.matchedTrips != finalData.live.matchedTrips ||
                        prevLive.lastRefreshSource != finalData.live.lastRefreshSource
                    val winnersChanged = prevRouteData?.bestTradeoffId != finalData.bestTradeoffId ||
                        prevRouteData?.bestReliableId != finalData.bestReliableId ||
                        prevRouteData?.bestMeanId != finalData.bestMeanId ||
                        prevRouteData?.bestCvar90Id != finalData.bestCvar90Id ||
                        prevRouteData?.bestP90Id != finalData.bestP90Id
                    val metaChanged = prevRouteData?.forecastWarming != finalData.forecastWarming ||
                        prevRouteData?.truncated != finalData.truncated ||
                        prevRouteData?.totalCandidates != finalData.totalCandidates
                    val anyRouteChange = itinsChanged || liveChanged || winnersChanged || metaChanged

                    if (silent && dataSearchKey == dKey && prevRouteData != null && !anyRouteChange) {
                        return@launch
                    }

                    val exhausted = through >= BerlinClock.SERVICE_DAY_END_MIN
                    dataSearch = search
                    dataDate = date
                    dataSearchKey = dKey
                    loadedThroughMin = through
                    loadedMinDepMin = minDepMin

                    offlineCache.saveRouteSnapshot(
                        queryKey = qKey,
                        data = finalData,
                        etag = firstRes.etag,
                        bootId = worldSnap?.bootId,
                    )

                    _state.update { cur ->
                        cur.copy(
                            planner = cur.planner.copy(
                                routeData = finalData,
                                loading = if (!silent) false else cur.planner.loading,
                                showingCachedOffline = false,
                                error = null,
                                laterExhausted = exhausted,
                                loadedMinDepMin = minDepMin,
                                earlierPrependedCutoffMin = if (cur.planner.dataKey == dKey && (!fresh || minDepOverride != null)) {
                                    cur.planner.earlierPrependedCutoffMin
                                } else {
                                    null
                                },
                                dataKey = dKey,
                            ),
                            liveOverlay = finalData.live,
                        )
                    }
                }
            }
            } finally {
                if (loudPendingSeq == mySeq) {
                    loudPendingSeq = null
                }
                if (!silent && mySeq == fetchSeq) {
                    _state.update { it.copy(planner = it.planner.copy(loading = false)) }
                }
                if (silent) {
                    silentPendingCount = max(0, silentPendingCount - 1)
                    if (silentPendingCount == 0) {
                        _state.update { it.copy(planner = it.planner.copy(isRevalidating = false)) }
                    }
                }
            }
        }
        if (!silent) {
            activeRouteJob = job
        }
    }

    /**
     * Structural sharing by itinerary id so Compose skips unchanged row cards on live updates.
     */
    private fun shareUnchangedItineraries(
        prev: List<ResilientItinerary>?,
        next: List<ResilientItinerary>,
    ): List<ResilientItinerary> {
        if (prev.isNullOrEmpty()) return next
        val prevById = HashMap<String, ResilientItinerary>(prev.size)
        for (item in prev) prevById[item.id] = item
        var allSame = prev.size == next.size
        val out = ArrayList<ResilientItinerary>(next.size)
        for (idx in next.indices) {
            val item = next[idx]
            val old = prevById[item.id]
            if (old != null && old == item) {
                if (idx >= prev.size || prev[idx].id != item.id) {
                    allSame = false
                }
                out.add(old)
            } else {
                allSame = false
                out.add(item)
            }
        }
        return if (allSame) prev else out
    }

    fun loadLater() {
        val cur = _state.value.planner
        if (cur.loading || cur.pagerBusy != null) return
        val search = cur.search
        val routeData = cur.routeData ?: return
        val activeDataDate = routeData.date
        val todayISO = cur.berlinDate
        val nowMin = BerlinClock.berlinCurrentMin(cur.nowMs)
        val parsedTime = BerlinClock.parseHHMM(search.time)
        val isToday = (search.date ?: todayISO) == todayISO
        val defaultAnchor = when {
            search.timeMode == TimeMode.ARR -> if (parsedTime != null && parsedTime < 360) max(0, parsedTime - 180) else 300
            parsedTime != null -> parsedTime
            isToday -> nowMin
            else -> 300
        }
        val baseStart = search.winStart ?: defaultAnchor
        val baseSpan = search.winSpan ?: DEFAULT_WIN_SPAN
        val fastestOnly = search.fastest != false

        val allItins = PlannerDomain.deduplicateItineraries(routeData.itineraries)
        val poolNow = if (fastestOnly) {
            PlannerDomain.resolvePruning(allItins, routeData).kept
        } else allItins

        val winMax = baseStart + baseSpan
        val inWin = poolNow.filter { it.depMin in baseStart..winMax }
        val lastShownDep = inWin.maxOfOrNull { it.depMin } ?: winMax
        val moreLoadedLater = poolNow.filter { it.depMin > lastShownDep }.sortedBy { it.depMin }

        if (moreLoadedLater.isNotEmpty()) {
            val revealIdx = min(REVEAL_ROWS, moreLoadedLater.size) - 1
            val revealTo = moreLoadedLater[revealIdx].depMin
            val nextEnd = max(lastShownDep + 150, max(moreLoadedLater[0].depMin + 1, min(revealTo + 1, lastShownDep + 360)))
            updateSearch { it.copy(winStart = baseStart, winSpan = max(baseSpan, nextEnd - baseStart)) }
            return
        }

        val currentSearch = dataSearch ?: search
        val date = dataDate ?: activeDataDate
        val expectedSeq = fetchSeq
        val expectedSearchKey = dataSearchKey
        scope.launch {
            _state.update { it.copy(planner = it.planner.copy(pagerBusy = "later", pagerError = null)) }
            try {
                var currentList = allItins
                var through = loadedThroughMin ?: currentList.maxOfOrNull { it.depMin } ?: 0
                var revealTo: Int? = null
                var exhausted = through >= BerlinClock.SERVICE_DAY_END_MIN

                for (page in 0 until 4) {
                    if (through >= BerlinClock.SERVICE_DAY_END_MIN) {
                        exhausted = true
                        break
                    }
                    val params = PlannerDomain.buildRouteQueryParams(
                        search = currentSearch,
                        date = date,
                        minDepMin = through,
                        maxDepMin = BerlinClock.SERVICE_DAY_END_MIN,
                        walks = _state.value.prefs.hubWalks,
                        sims = _state.value.simOverrides,
                    )
                    when (val res = apiClient.getRoute(params)) {
                        is ApiResult.Success -> {
                            if (fetchSeq != expectedSeq || dataSearchKey != expectedSearchKey) return@launch
                            if (res.data.date != routeData.date) {
                                through = BerlinClock.SERVICE_DAY_END_MIN
                                exhausted = true
                                break
                            }
                            currentList = PlannerDomain.mergeItineraries(currentList, res.data.itineraries).first
                            through = PlannerDomain.pageCoveredThrough(
                                data = res.data,
                                rawCount = res.data.itineraries.size,
                                windowEndMin = BerlinClock.SERVICE_DAY_END_MIN,
                                fromMin = through,
                            )
                            exhausted = through >= BerlinClock.SERVICE_DAY_END_MIN
                            val pool = if (fastestOnly) {
                                PlannerDomain.pruneSlowerConnections(currentList, routeData.bestTradeoffId, routeData.deadlineMin).kept
                            } else currentList
                            val freshDeps = pool.map { it.depMin }.filter { it > lastShownDep }.sorted()
                            if (freshDeps.isNotEmpty()) {
                                revealTo = freshDeps[min(REVEAL_ROWS, freshDeps.size) - 1]
                                break
                            }
                            if (exhausted) break
                        }
                        is ApiResult.HttpError -> {
                            if (fetchSeq != expectedSeq || dataSearchKey != expectedSearchKey) return@launch
                            _state.update {
                                it.copy(planner = it.planner.copy(pagerBusy = null, pagerError = "Couldn't load later connections: ${res.message}"))
                            }
                            return@launch
                        }
                        is ApiResult.NetworkError -> {
                            if (fetchSeq != expectedSeq || dataSearchKey != expectedSearchKey) return@launch
                            _state.update {
                                it.copy(planner = it.planner.copy(pagerBusy = null, pagerError = "Couldn't load later connections: ${res.message}"))
                            }
                            return@launch
                        }
                        is ApiResult.NotModified -> break
                    }
                }

                if (fetchSeq != expectedSeq || dataSearchKey != expectedSearchKey) return@launch
                loadedThroughMin = through
                val updatedRoute = routeData.copy(itineraries = currentList, prunedBy = null)
                _state.update {
                    it.copy(
                        planner = it.planner.copy(
                            routeData = updatedRoute,
                            laterExhausted = exhausted,
                            pagerBusy = null,
                        )
                    )
                }
                if (revealTo != null) {
                    updateSearch { it.copy(winStart = baseStart, winSpan = max(baseSpan, revealTo + 1 - baseStart)) }
                } else if (!exhausted) {
                    _state.update {
                        it.copy(
                            planner = it.planner.copy(
                                pagerError = "No faster connections up to ${BerlinClock.fmtShortTime(through)} yet. Tap again to search further."
                            )
                        )
                    }
                }
            } finally {
                if (fetchSeq == expectedSeq && dataSearchKey == expectedSearchKey) {
                    _state.update { it.copy(planner = it.planner.copy(pagerBusy = null)) }
                }
            }
        }
    }

    fun loadEarlier() {
        val cur = _state.value.planner
        if (cur.loading || cur.pagerBusy != null) return
        val search = cur.search
        val routeData = cur.routeData ?: return
        val todayISO = cur.berlinDate
        val nowMin = BerlinClock.berlinCurrentMin(cur.nowMs)
        val parsedTime = BerlinClock.parseHHMM(search.time)
        val isToday = (search.date ?: todayISO) == todayISO
        val defaultAnchor = when {
            search.timeMode == TimeMode.ARR -> if (parsedTime != null && parsedTime < 360) max(0, parsedTime - 180) else 300
            parsedTime != null -> parsedTime
            isToday -> nowMin
            else -> 300
        }
        val baseStart = search.winStart ?: defaultAnchor
        val baseSpan = search.winSpan ?: DEFAULT_WIN_SPAN
        if (baseStart <= 0) return

        val currentSearch = dataSearch ?: search
        val date = dataDate ?: routeData.date
        val fastestOnly = search.fastest != false
        val expectedSeq = fetchSeq
        val expectedSearchKey = dataSearchKey

        scope.launch {
            _state.update { it.copy(planner = it.planner.copy(pagerBusy = "earlier", pagerError = null)) }
            try {
                var target = max(0, baseStart - 120)
                var currentList = PlannerDomain.deduplicateItineraries(routeData.itineraries)
                val upper = loadedMinDepMin ?: currentList.minOfOrNull { it.depMin } ?: target

                var foundVisible = false
                var fetchedTarget = upper
                var incompleteGap = false
                for (step in 0 until 4) {
                    val stepUpper = min(upper, fetchedTarget)
                    if (target >= stepUpper) {
                        val pool = if (fastestOnly) {
                            PlannerDomain.pruneSlowerConnections(currentList, routeData.bestTradeoffId, routeData.deadlineMin).kept
                        } else currentList
                        if (pool.any { it.depMin in target until baseStart } || target == 0) {
                            foundVisible = true
                            break
                        }
                        if (step < 3) {
                            target = max(0, target - 120)
                            continue
                        }
                        break
                    }
                    var cursor = target
                    var working = currentList
                    var page = 0
                    while (page < 12 && cursor < stepUpper) {
                        val params = PlannerDomain.buildRouteQueryParams(
                            search = currentSearch,
                            date = date,
                            minDepMin = cursor,
                            maxDepMin = stepUpper,
                            walks = _state.value.prefs.hubWalks,
                            sims = _state.value.simOverrides,
                        )
                        when (val res = apiClient.getRoute(params)) {
                            is ApiResult.Success -> {
                                if (fetchSeq != expectedSeq || dataSearchKey != expectedSearchKey) return@launch
                                working = PlannerDomain.mergeItineraries(working, res.data.itineraries).first
                                cursor = PlannerDomain.pageCoveredThrough(res.data, res.data.itineraries.size, stepUpper, cursor)
                            }
                            is ApiResult.HttpError -> {
                                if (fetchSeq != expectedSeq || dataSearchKey != expectedSearchKey) return@launch
                                _state.update {
                                    it.copy(planner = it.planner.copy(pagerBusy = null, pagerError = "Couldn't load earlier connections: ${res.message}"))
                                }
                                return@launch
                            }
                            is ApiResult.NetworkError -> {
                                if (fetchSeq != expectedSeq || dataSearchKey != expectedSearchKey) return@launch
                                _state.update {
                                    it.copy(planner = it.planner.copy(pagerBusy = null, pagerError = "Couldn't load earlier connections: ${res.message}"))
                                }
                                return@launch
                            }
                            is ApiResult.NotModified -> break
                        }
                        page++
                    }
                    if (cursor < stepUpper) {
                        incompleteGap = true
                        break
                    }
                    currentList = working
                    fetchedTarget = target
                    val pool = if (fastestOnly) {
                        PlannerDomain.pruneSlowerConnections(currentList, routeData.bestTradeoffId, routeData.deadlineMin).kept
                    } else currentList
                    if (pool.any { it.depMin in target until baseStart } || target == 0) {
                        foundVisible = true
                        break
                    }
                    if (step < 3) {
                        target = max(0, target - 120)
                    }
                }

                if (fetchSeq != expectedSeq || dataSearchKey != expectedSearchKey) return@launch
                if (incompleteGap) {
                    _state.update {
                        it.copy(planner = it.planner.copy(pagerBusy = null, pagerError = "Too many departures in that period. Please try again."))
                    }
                    return@launch
                }
                val newLoadedMin = min(upper, fetchedTarget)
                loadedMinDepMin = newLoadedMin
                minDepOverride = newLoadedMin
                val nextEarlierCutoff = if (foundVisible) {
                    max(_state.value.planner.earlierPrependedCutoffMin ?: baseStart, baseStart)
                } else {
                    _state.value.planner.earlierPrependedCutoffMin
                }
                val updated = routeData.copy(itineraries = currentList, prunedBy = null)
                _state.update {
                    it.copy(
                        planner = it.planner.copy(
                            routeData = updated,
                            loadedMinDepMin = newLoadedMin,
                            earlierPrependedCutoffMin = nextEarlierCutoff,
                            pagerBusy = null,
                        )
                    )
                }
                if (foundVisible) {
                    updateSearch { it.copy(winStart = target, winSpan = baseSpan + max(0, baseStart - target)) }
                }
            } finally {
                if (fetchSeq == expectedSeq && dataSearchKey == expectedSearchKey) {
                    _state.update { it.copy(planner = it.planner.copy(pagerBusy = null)) }
                }
            }
        }
    }

    fun goToDay(iso: String, winStart: Int? = null, winSpan: Int? = null) {
        updateSearch {
            it.copy(
                date = iso,
                time = null,
                timeMode = TimeMode.DEP,
                winStart = winStart,
                winSpan = winSpan,
            )
        }
    }

    // ---- Station Autocomplete & Nearest GPS ----

    fun queryStations(side: String, rawQuery: String) {
        val jobRef = if (side == "from") fromAcJob else toAcJob
        jobRef?.cancel()
        val trimmed = rawQuery.trim()
        if (trimmed.length < 2) {
            _state.update { cur ->
                val empty = AutocompleteUiState()
                cur.copy(
                    planner = if (side == "from") cur.planner.copy(fromAc = empty) else cur.planner.copy(toAc = empty)
                )
            }
            return
        }
        val newJob = scope.launch {
            _state.update { cur ->
                val loading = AutocompleteUiState(loading = true)
                cur.copy(
                    planner = if (side == "from") cur.planner.copy(fromAc = loading) else cur.planner.copy(toAc = loading)
                )
            }
            delay(140L)
            when (val res = apiClient.searchStations(trimmed, limit = 8)) {
                is ApiResult.Success -> {
                    offlineCache.saveStationSearch(trimmed, res.data, bootId = _state.value.worldMeta?.bootId)
                    _state.update { cur ->
                        val next = AutocompleteUiState(items = res.data, loading = false, hasSearched = true)
                        cur.copy(
                            planner = if (side == "from") cur.planner.copy(fromAc = next) else cur.planner.copy(toAc = next)
                        )
                    }
                }
                else -> {
                    val cached = offlineCache.loadStationSearch(trimmed)
                    val next = AutocompleteUiState(
                        items = cached?.items.orEmpty(),
                        loading = false,
                        hasSearched = true,
                        fromCache = cached != null,
                    )
                    _state.update { cur ->
                        cur.copy(
                            planner = if (side == "from") cur.planner.copy(fromAc = next) else cur.planner.copy(toAc = next)
                        )
                    }
                }
            }
        }
        if (side == "from") fromAcJob = newJob else toAcJob = newJob
    }

    private fun isUsableFix(fix: LocationFix?, nowMs: Long, maxAgeMs: Long): Boolean {
        if (fix == null) return false
        if (!fix.lat.isFinite() || !fix.lon.isFinite()) return false
        if (fix.lat !in -90.0..90.0 || fix.lon !in -180.0..180.0) return false
        if (fix.lat == 0.0 && fix.lon == 0.0) return false
        if (!fix.accuracyM.isFinite() || fix.accuracyM <= 0.0) return false
        if (fix.timestampMs <= 0L || (nowMs - fix.timestampMs) > maxAgeMs) return false
        if (fix.isMock && !platformServices.isDebug) return false
        return true
    }

    fun pickNearestStation(side: String) {
        scope.launch {
            _state.update { it.copy(planner = it.planner.copy(nearestLoadingSide = side, nearestError = null)) }
            try {
                var perm = platformServices.hasLocationPermission()
                if (perm == LocationPermissionStatus.DENIED) {
                    perm = platformServices.requestLocationPermission(requireFine = false)
                }
                if (perm == LocationPermissionStatus.DENIED) {
                    _state.update {
                        it.copy(planner = it.planner.copy(nearestLoadingSide = null, nearestError = "Location permission denied. Enable location to pick nearest station."))
                    }
                    return@launch
                }
                if (!locationProvider.isLocationEnabled()) {
                    _state.update {
                        it.copy(
                            planner = it.planner.copy(
                                nearestLoadingSide = null,
                                nearestError = "Location is turned off on your device. Turn on Location or type a station name.",
                            )
                        )
                    }
                    return@launch
                }
                val allowMock = platformServices.isDebug
                val nowMs = BerlinClock.nowMs()
                val cachedFix = locationProvider.getLastKnownFix(allowMock = allowMock)
                    ?.takeIf { isUsableFix(it, nowMs, NEAREST_MAX_CACHE_AGE_MS) }
                val fix = if (cachedFix != null) {
                    cachedFix
                } else {
                    val waitStartMs = BerlinClock.nowMs()
                    val currentFix = locationProvider.getCurrentFix(
                        maxAgeMs = 60_000L,
                        timeoutMs = NEAREST_FIX_TIMEOUT_MS,
                        allowMock = allowMock,
                    )?.takeIf { isUsableFix(it, BerlinClock.nowMs(), NEAREST_MAX_CACHE_AGE_MS) }
                    if (currentFix != null) {
                        currentFix
                    } else {
                        val elapsedMs = (BerlinClock.nowMs() - waitStartMs).coerceAtLeast(0L)
                        val remainingMs = (NEAREST_FIX_TIMEOUT_MS - elapsedMs).coerceAtLeast(0L)
                        if (remainingMs > 0L) {
                            platformServices.fetchFreshLocationFixes(count = 1, timeoutMs = remainingMs)
                                .firstOrNull { isUsableFix(it, BerlinClock.nowMs(), NEAREST_MAX_CACHE_AGE_MS) }
                        } else {
                            null
                        }
                    }
                }
                if (fix == null) {
                    _state.update {
                        it.copy(planner = it.planner.copy(nearestLoadingSide = null, nearestError = "Couldn't get a recent GPS fix yet. Try again near a window or type a station name."))
                    }
                    return@launch
                }
                when (val res = apiClient.getNearbyStations(fix.lat, fix.lon, radiusM = 15_000.0, limit = 5)) {
                    is ApiResult.Success -> {
                        val best = res.data.firstOrNull()
                        if (best == null) {
                            _state.update {
                                it.copy(planner = it.planner.copy(nearestLoadingSide = null, nearestError = "No stations found within 15 km."))
                            }
                        } else {
                            _state.update { it.copy(planner = it.planner.copy(nearestLoadingSide = null, nearestError = null)) }
                            updateSearch { s ->
                                if (side == "from") s.copy(from = best.name, winStart = null, winSpan = null)
                                else s.copy(to = best.name, winStart = null, winSpan = null)
                            }
                        }
                    }
                    is ApiResult.HttpError -> {
                        _state.update {
                            it.copy(planner = it.planner.copy(nearestLoadingSide = null, nearestError = res.message))
                        }
                    }
                    is ApiResult.NetworkError -> {
                        _state.update {
                            it.copy(planner = it.planner.copy(nearestLoadingSide = null, nearestError = res.message))
                        }
                    }
                    is ApiResult.NotModified -> Unit
                }
            } catch (t: Throwable) {
                _state.update {
                    it.copy(planner = it.planner.copy(nearestLoadingSide = null, nearestError = "Location unavailable: ${t.message ?: "error"}"))
                }
            }
        }
    }

    // ---- Hub Walks & What-If Sim ----

    fun setHubWalk(key: String, walkMin: Int, label: String) {
        val clamped = walkMin.coerceIn(2, 45)
        scope.launch {
            prefsRepo.setHubWalk(key, clamped, label)
            val updated = _state.value.prefs.hubWalks.toMutableMap().apply {
                this[key] = HubWalkOverride(clamped, label.ifBlank { key })
            }
            hubWalkDebounceJob?.cancel()
            hubWalkDebounceJob = launch {
                delay(250L)
                fetchRoutes(_state.value.planner.search, minDepOverride = minDepOverride, walksOverride = updated)
            }
        }
    }

    fun resetHubWalk(key: String) {
        scope.launch {
            prefsRepo.removeHubWalk(key)
            val updated = _state.value.prefs.hubWalks.toMutableMap().apply { remove(key) }
            hubWalkDebounceJob?.cancel()
            fetchRoutes(_state.value.planner.search, minDepOverride = minDepOverride, walksOverride = updated)
        }
    }

    fun clearAllHubWalks() {
        scope.launch {
            prefsRepo.clearHubWalks()
            hubWalkDebounceJob?.cancel()
            fetchRoutes(_state.value.planner.search, minDepOverride = minDepOverride, walksOverride = emptyMap())
        }
    }

    fun injectDisruption(tripId: String, delayMin: Int, canceled: Boolean) {
        val next = _state.value.simOverrides.toMutableMap()
        next[tripId] = SimOverride(delayMin = delayMin.coerceIn(-60, 360), canceled = canceled)
        val simStr = PlannerDomain.serializeSimParam(next)
        _state.update {
            it.copy(
                simOverrides = next,
                planner = it.planner.copy(search = it.planner.search.copy(sim = simStr)),
            )
        }
        fetchRoutes(_state.value.planner.search, minDepOverride = minDepOverride, simsOverride = next)
    }

    fun clearSim() {
        _state.update {
            it.copy(
                simOverrides = emptyMap(),
                planner = it.planner.copy(search = it.planner.search.copy(sim = null)),
            )
        }
        fetchRoutes(_state.value.planner.search, minDepOverride = minDepOverride, simsOverride = emptyMap())
    }

    // ---- RT Refresh ----

    fun refreshRtFeed() {
        scope.launch {
            _state.update { it.copy(isRefreshingRt = true, refreshFeedback = "Checking…", refreshFeedbackIsError = false) }
            when (val res = liveSync.requestManualRefresh()) {
                is ApiResult.Success -> {
                    val outcome = res.data.status
                    val msg = when {
                        res.data.triggered -> "Feed refresh triggered (${res.data.matchedTrips} trips)"
                        outcome.contains("ok", ignoreCase = true) -> "Already up to date"
                        else -> "Status: $outcome"
                    }
                    _state.update { it.copy(isRefreshingRt = false, refreshFeedback = msg, refreshFeedbackIsError = false) }
                    if (res.data.triggered) {
                        val cur = _state.value
                        fetchRoutes(cur.planner.search, minDepOverride = minDepOverride, silent = true, carryOver = true)
                    }
                }
                is ApiResult.HttpError -> {
                    _state.update { it.copy(isRefreshingRt = false, refreshFeedback = res.message, refreshFeedbackIsError = true) }
                }
                is ApiResult.NetworkError -> {
                    _state.update { it.copy(isRefreshingRt = false, refreshFeedback = res.message, refreshFeedbackIsError = true) }
                }
                is ApiResult.NotModified -> {
                    _state.update { it.copy(isRefreshingRt = false, refreshFeedback = "Already up to date", refreshFeedbackIsError = false) }
                }
            }
        }
    }

    // ---- Trip Cache & Trajectory ----

    fun loadTrip(
        tripId: String,
        date: String,
        force: Boolean = false,
        fromId: String? = null,
        toId: String? = null,
        bypassOverlayCheck: Boolean = false,
    ) {
        val key = TripStops.tripCacheKey(tripId, date)
        val existing = _state.value.tripCache[key]
        if (existing?.isRevalidating == true && !force) return
        val curOverlay = _state.value.worldMeta?.overlayGen
        if (!force && !bypassOverlayCheck && existing?.data != null && (curOverlay == null || (existing.checkedOverlayGen ?: -1L) >= curOverlay)) {
            return
        }
        val reqBootEpoch = bootEpoch
        val reqBootId = _state.value.worldMeta?.bootId

        scope.launch {
            _state.update { cur ->
                val curEntry = cur.tripCache[key] ?: TripCacheEntry(bootId = reqBootId)
                cur.copy(tripCache = cur.tripCache + (key to curEntry.copy(isRevalidating = true, error = null)))
            }
            val etag = if (force) null else existing?.etag
            when (val res = apiClient.getTrip(tripId, date, fromId, toId, ifNoneMatch = etag)) {
                is ApiResult.Success -> {
                    if (reqBootEpoch != bootEpoch) return@launch
                    val unchangedHash = existing?.data != null &&
                        !existing.data.tripDataHash.isNullOrBlank() &&
                        existing.data.tripDataHash == res.data.tripDataHash
                    val resolvedData = if (unchangedHash) existing.data else res.data
                    if (!unchangedHash) {
                        offlineCache.saveTripSnapshot(tripId, date, resolvedData, res.etag, reqBootId)
                    }
                    val respOv = res.data.generations?.overlay
                    val nextCheckedOverlay = if (respOv != null || curOverlay != null) {
                        max(respOv ?: 0L, curOverlay ?: 0L)
                    } else existing?.checkedOverlayGen
                    _state.update { cur ->
                        val nextEntry = TripCacheEntry(
                            data = resolvedData,
                            etag = res.etag ?: existing?.etag,
                            isRevalidating = false,
                            error = null,
                            checkedOverlayGen = nextCheckedOverlay,
                            bootId = reqBootId,
                        )
                        cur.copy(tripCache = cur.tripCache + (key to nextEntry))
                    }
                }
                is ApiResult.NotModified -> {
                    if (reqBootEpoch != bootEpoch) return@launch
                    val nextCheckedOverlay = if (curOverlay != null || existing?.checkedOverlayGen != null) {
                        max(curOverlay ?: 0L, existing?.checkedOverlayGen ?: 0L)
                    } else null
                    _state.update { cur ->
                        val curEntry = cur.tripCache[key] ?: TripCacheEntry(bootId = reqBootId)
                        cur.copy(
                            tripCache = cur.tripCache + (
                                key to curEntry.copy(
                                    etag = res.etag ?: curEntry.etag,
                                    isRevalidating = false,
                                    error = null,
                                    checkedOverlayGen = nextCheckedOverlay ?: curEntry.checkedOverlayGen,
                                    bootId = reqBootId ?: curEntry.bootId,
                                )
                                )
                        )
                    }
                }
                is ApiResult.HttpError, is ApiResult.NetworkError -> {
                    if (reqBootEpoch != bootEpoch) return@launch
                    val errMsg = when (res) {
                        is ApiResult.HttpError -> res.message
                        is ApiResult.NetworkError -> res.message
                    }
                    val cached = offlineCache.loadTripSnapshot(tripId, date)
                    _state.update { cur ->
                        val curEntry = cur.tripCache[key] ?: TripCacheEntry(bootId = reqBootId)
                        val nextEntry = if (cached != null && curEntry.data == null) {
                            TripCacheEntry(
                                data = cached.data,
                                etag = cached.etag,
                                isRevalidating = false,
                                error = "$errMsg (showing cached)",
                                bootId = cached.bootId,
                            )
                        } else {
                            curEntry.copy(isRevalidating = false, error = errMsg)
                        }
                        cur.copy(tripCache = cur.tripCache + (key to nextEntry))
                    }
                }
            }
        }
    }

    // ---- Mode A: Pinned Trip GPS Tracking ----

    fun startTrackingItinerary(itinerary: ResilientItinerary) {
        val date = _state.value.planner.routeData?.date ?: _state.value.planner.search.date ?: _state.value.planner.berlinDate
        val firstLeg = itinerary.legs.firstOrNull() ?: return
        val lastLeg = itinerary.legs.lastOrNull() ?: firstLeg
        val routeTitle = "${StationUtils.shortHubName(firstLeg.fromName)} → ${StationUtils.shortHubName(lastLeg.toName)}"
        val meta = PinnedTripMetadata(
            tripId = firstLeg.tripId,
            date = date,
            depId = itinerary.id,
            fromId = firstLeg.fromId,
            toId = lastLeg.toId,
            routeTitle = routeTitle,
        )
        startTrackingInternal(meta, itinerary)
    }

    fun startTrackingSingleTrip(trip: TripTrajectoryResponse, depId: String? = null) {
        val date = trip.serviceDate ?: _state.value.planner.search.date ?: _state.value.planner.berlinDate
        val meta = PinnedTripMetadata(
            tripId = trip.tripId,
            date = date,
            depId = depId,
            fromId = trip.stops.firstOrNull()?.stationId,
            toId = trip.stops.lastOrNull()?.stationId,
            routeTitle = "${trip.routeShort} · ${StationUtils.shortHubName(trip.originName)} → ${StationUtils.shortHubName(trip.terminusName)}",
        )
        startTrackingInternal(meta, null, prefetchedTrip = trip)
    }

    fun startTrackingDeparture(
        dep: DepartureItem,
        stationName: String,
        dateOverride: String? = null,
        toIdOverride: String? = null,
    ) {
        val date = dateOverride?.takeIf { it.isNotBlank() } ?: _state.value.planner.berlinDate
        val meta = PinnedTripMetadata(
            tripId = dep.tripId,
            date = date,
            depId = null,
            fromId = dep.stopId,
            toId = toIdOverride?.takeIf { it.isNotBlank() },
            routeTitle = "${dep.routeShort} · ${StationUtils.shortHubName(stationName)} → ${StationUtils.shortHubName(dep.terminusName)}",
        )
        startTrackingInternal(meta, null)
    }

    fun resumePendingTrip() {
        val pending = _state.value.pendingResumeTrip ?: return
        val it = _state.value.planner.routeData?.itineraries?.firstOrNull { it.id == pending.depId }
        startTrackingInternal(pending, it)
    }

    fun dismissPendingResumeTrip() {
        _state.update { it.copy(pendingResumeTrip = null) }
        scope.launch { prefsRepo.setPinnedTrip(null) }
    }

    private fun startTrackingInternal(
        meta: PinnedTripMetadata,
        itinerary: ResilientItinerary?,
        prefetchedTrip: TripTrajectoryResponse? = null,
    ) {
        startTrackingJob?.cancel()
        trackingJob?.cancel()
        trackingTickJob?.cancel()
        onboardTelemetryJob?.cancel()
        onboardTelemetryJob = null
        lastNotifiedAlertStop = null

        startTrackingJob = scope.launch {
            prefsRepo.setPinnedTrip(meta)
            prefsRepo.setGpsConsentAcknowledged(true)

            var perm = platformServices.hasLocationPermission()
            if (perm == LocationPermissionStatus.DENIED) {
                perm = platformServices.requestLocationPermission(requireFine = true)
            }
            if (perm != LocationPermissionStatus.DENIED) {
                platformServices.requestNotificationPermissionIfNeeded()
            }

            // Load trip specs for all legs
            val legSpecs = ArrayList<TrackedLegSpec>()
            if (itinerary != null && itinerary.legs.isNotEmpty()) {
                itinerary.legs.forEachIndexed { idx, lg ->
                    val cached = _state.value.tripCache[TripStops.tripCacheKey(lg.tripId, meta.date)]?.data
                    val tripData = cached ?: when (val res = apiClient.getTrip(lg.tripId, meta.date, lg.fromId, lg.toId)) {
                        is ApiResult.Success -> {
                            offlineCache.saveTripSnapshot(lg.tripId, meta.date, res.data, res.etag, _state.value.worldMeta?.bootId)
                            _state.update { cur ->
                                val k = TripStops.tripCacheKey(lg.tripId, meta.date)
                                cur.copy(tripCache = cur.tripCache + (k to TripCacheEntry(res.data, res.etag)))
                            }
                            res.data
                        }
                        else -> offlineCache.loadTripSnapshot(lg.tripId, meta.date)?.data
                    }
                    if (tripData != null) {
                        legSpecs.add(
                            TrackedLegSpec(
                                legIndex = idx,
                                leg = lg,
                                trip = tripData,
                                transferAfter = itinerary.transferNodes.getOrNull(idx),
                                nextLeg = itinerary.legs.getOrNull(idx + 1),
                            )
                        )
                    }
                }
            } else {
                val tripData = prefetchedTrip
                    ?: _state.value.tripCache[TripStops.tripCacheKey(meta.tripId, meta.date)]?.data
                    ?: when (val res = apiClient.getTrip(meta.tripId, meta.date, meta.fromId, meta.toId)) {
                        is ApiResult.Success -> res.data
                        else -> offlineCache.loadTripSnapshot(meta.tripId, meta.date)?.data
                    }
                if (tripData != null) {
                    val ridden = TripStops.sliceTripStopsBySegment(tripData.stops, meta.fromId, meta.toId).ridden
                    val firstS = ridden.firstOrNull() ?: tripData.stops.firstOrNull()
                    val lastS = ridden.lastOrNull() ?: tripData.stops.lastOrNull()
                    val synthLeg = de.rtr.mobile.domain.LegInfo(
                        tripId = tripData.tripId,
                        routeShort = tripData.routeShort,
                        trainCat = tripData.trainCat,
                        fromId = firstS?.stationId.orEmpty(),
                        fromName = firstS?.stationName ?: tripData.originName,
                        toId = lastS?.stationId.orEmpty(),
                        toName = lastS?.stationName ?: tripData.terminusName,
                        depMin = firstS?.depMin ?: 0,
                        arrMin = lastS?.arrMin ?: 0,
                    )
                    legSpecs.add(TrackedLegSpec(legIndex = 0, leg = synthLeg, trip = tripData))
                }
            }

            val locationEnabled = locationProvider.isLocationEnabled()
            val tracker = PinnedTripTracker(
                legs = legSpecs,
                itinerary = itinerary,
                policy = QualityPolicy.forRailTracking(allowMockFixes = platformServices.isDebug),
            )
            trackerInstance = tracker
            val initProgress = tracker.currentProgress()

            val fgsStarted = if (perm != LocationPermissionStatus.DENIED && locationEnabled) {
                platformServices.startTripTrackingService(
                    routeTitle = meta.routeTitle,
                    nextStopSummary = initProgress.nextStopName?.let { "Next: $it" } ?: "Tracking active",
                )
            } else {
                false
            }
            val note = when {
                perm == LocationPermissionStatus.DENIED -> "Location permission denied — running in live-only timetable mode."
                !locationEnabled -> "Device Location is turned off — running in live-only timetable mode."
                !fgsStarted -> "Foreground service restricted — live-only tracking active while app is open."
                else -> null
            }

            diagnosticLog.record(DiagnosticCategory.LOCATION_STATE, "Trip tracking started (${if (fgsStarted) "gps+live" else "live_only"})")

            _state.update {
                it.copy(
                    pendingResumeTrip = null,
                    tracking = ActiveTrackingUi(
                        metadata = meta,
                        itinerary = itinerary,
                        legs = legSpecs,
                        progress = initProgress,
                        fgsActive = fgsStarted,
                        statusNote = note,
                    ),
                )
            }
            syncShortcutsIfChanged(_state.value.prefs, forcePinned = true)

            if (perm != LocationPermissionStatus.DENIED && locationEnabled) {
                launchLocationCollectionLoop(tracker, meta)
            }
            launchOnboardTelemetryLoop(
                tracker = tracker,
                meta = meta,
                hasLocationPermission = perm != LocationPermissionStatus.DENIED,
            )
        }
    }

    private fun launchOnboardTelemetryLoop(
        tracker: PinnedTripTracker,
        meta: PinnedTripMetadata,
        hasLocationPermission: Boolean,
    ) {
        onboardTelemetryJob?.cancel()
        onboardTelemetryJob = scope.launch {
            var lastProbeMs = 0L
            var lastProbedLegIdx = -1
            var matchedOnboardTrain = false

            while (isActive) {
                val nowMs = BerlinClock.nowMs()
                if (icePortalClient.isWifiCandidateAvailable()) {
                    val progressNow = tracker.currentProgress()
                    val activeLegIdx = progressNow.activeLegIndex
                    val activeLeg = _state.value.tracking?.legs?.getOrNull(activeLegIdx)?.leg
                    if (activeLeg != null) {
                        val needsIdentityProbe = activeLegIdx != lastProbedLegIdx ||
                            lastProbeMs == 0L ||
                            (nowMs - lastProbeMs) >= 60_000L
                        if (needsIdentityProbe) {
                            lastProbedLegIdx = activeLegIdx
                            val probe = icePortalClient.probe(nowMs)
                            lastProbeMs = if (probe.connected) nowMs else 0L
                            val trainLabel = probe.telemetry?.trainLabel.orEmpty()
                            matchedOnboardTrain = probe.connected &&
                                trainLabel.isNotBlank() &&
                                IcePortalDomain.matchesTrain(trainLabel, activeLeg.routeShort, activeLeg.trainCat)
                            if (matchedOnboardTrain && probe.statusLocation != null) {
                                val updated = tracker.onOnboardTelemetry(probe.statusLocation!!, nowMs)
                                applyTrackingProgress(meta, updated)
                            } else if (!hasLocationPermission) {
                                val ticked = tracker.tick(nowMs)
                                applyTrackingProgress(meta, ticked)
                            }
                        } else if (matchedOnboardTrain) {
                            val snapshot = icePortalClient.fetchStatusOnly(nowMs)
                            if (snapshot != null) {
                                val updated = tracker.onOnboardTelemetry(snapshot, nowMs)
                                applyTrackingProgress(meta, updated)
                            } else if (!hasLocationPermission) {
                                val ticked = tracker.tick(nowMs)
                                applyTrackingProgress(meta, ticked)
                            }
                        } else if (!hasLocationPermission) {
                            val ticked = tracker.tick(nowMs)
                            applyTrackingProgress(meta, ticked)
                        }
                    }
                } else {
                    matchedOnboardTrain = false
                    lastProbeMs = 0L
                    if (!hasLocationPermission) {
                        val ticked = tracker.tick(nowMs)
                        applyTrackingProgress(meta, ticked)
                    }
                }
                delay(10_000L)
            }
        }
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    private fun launchLocationCollectionLoop(tracker: PinnedTripTracker, meta: PinnedTripMetadata) {
        trackingJob?.cancel()
        trackingTickJob?.cancel()

        val initialIntervalMs = tracker.currentProgress().recommendedIntervalMs.coerceAtMost(10_000L)
        val intervalFlow = MutableStateFlow(initialIntervalMs)
        trackingJob = scope.launch {
            val seedFlow = flow {
                val seed = locationProvider.getCurrentFix(
                    maxAgeMs = 60_000L,
                    timeoutMs = 4_000L,
                    allowMock = platformServices.isDebug,
                )
                if (seed != null) emit(seed)
            }
            val updatesFlow = intervalFlow
                .flatMapLatest { intervalMs ->
                    val priority = if (intervalMs <= 10_000L) {
                        LocationPriority.HIGH_ACCURACY
                    } else {
                        LocationPriority.BALANCED_POWER
                    }
                    val maxAgeMs = if (intervalMs <= 5_000L) 5_000L else 15_000L
                    locationProvider.observeFixes(
                        LocationRequestConfig(
                            intervalMs = intervalMs,
                            priority = priority,
                            waitForAccurate = false,
                            maxUpdateAgeMs = maxAgeMs,
                        )
                    )
                }
            merge(seedFlow, updatesFlow)
                .collect { fix ->
                    val progress = tracker.onLocationFix(fix, BerlinClock.nowMs())
                    applyTrackingProgress(meta, progress)
                    if (progress.recommendedIntervalMs != intervalFlow.value) {
                        intervalFlow.value = progress.recommendedIntervalMs
                    }
                }
        }

        trackingTickJob = scope.launch {
            while (isActive) {
                delay(10_000L)
                val progress = tracker.tick(BerlinClock.nowMs())
                applyTrackingProgress(meta, progress)
            }
        }
    }

    fun markBoardedNextTrain() {
        val tracker = trackerInstance ?: return
        val tracking = _state.value.tracking ?: return
        val progress = tracker.markBoardedNextTrain(BerlinClock.nowMs())
        applyTrackingProgress(tracking.metadata, progress)
    }

    private fun applyTrackingProgress(meta: PinnedTripMetadata, progress: PinnedTripProgress) {
        val summary = buildString {
            progress.nextStopName?.let { append("Next: $it") } ?: append(progress.currentStopName)
            progress.gpsEtaSec?.let { sec ->
                val mins = max(0, (sec / 60.0).roundToInt())
                append(" · ~${mins}m")
            }
        }
        if (_state.value.tracking?.fgsActive == true) {
            platformServices.updateTripTrackingNotification(meta.routeTitle, summary)
        }

        val alert = progress.transferRiskAlert
        if (alert != null && alert.missedLikely && lastNotifiedAlertStop != alert.stationName) {
            lastNotifiedAlertStop = alert.stationName
            platformServices.notifyTransferAlert(alert)
        }

        _state.update { cur ->
            val t = cur.tracking ?: return@update cur
            val updatedNote = if (
                progress.sourceBadge == GpsSourceBadge.ONBOARD_WIFI &&
                (
                    t.statusNote == "Location permission denied — running in live-only timetable mode." ||
                        t.statusNote == "Device Location is turned off — running in live-only timetable mode." ||
                        t.statusNote == "Foreground service restricted — live-only tracking active while app is open."
                    )
            ) {
                null
            } else {
                t.statusNote
            }
            cur.copy(tracking = t.copy(progress = progress, statusNote = updatedNote))
        }
    }

    fun stopTracking() {
        startTrackingJob?.cancel()
        startTrackingJob = null
        trackingJob?.cancel()
        trackingTickJob?.cancel()
        onboardTelemetryJob?.cancel()
        trackingJob = null
        trackingTickJob = null
        onboardTelemetryJob = null
        trackerInstance = null
        lastNotifiedAlertStop = null
        platformServices.stopTripTrackingService()
        diagnosticLog.record(DiagnosticCategory.LOCATION_STATE, "Trip tracking stopped")
        _state.update { it.copy(tracking = null, pendingResumeTrip = null) }
        syncShortcutsIfChanged(_state.value.prefs, forcePinned = false)
        scope.launch { prefsRepo.setPinnedTrip(null) }
    }

    // ---- Mode B: Which train am I on? ----

    fun openModeBSheet(autoIdentify: Boolean = true) {
        if (autoIdentify) {
            if (icePortalClient.isWifiCandidateAvailable()) {
                _state.update {
                    it.copy(
                        modeB = ModeBUiState(
                            visible = true,
                            awaitingPermission = false,
                            loading = true,
                            checkingOnboardWifi = true,
                        )
                    )
                }
            } else {
                val hasPerm = platformServices.hasLocationPermission() != LocationPermissionStatus.DENIED
                _state.update {
                    it.copy(
                        modeB = ModeBUiState(
                            visible = true,
                            awaitingPermission = !hasPerm,
                            loading = hasPerm,
                            checkingOnboardWifi = false,
                        )
                    )
                }
            }
            runModeBIdentification()
        } else {
            _state.update {
                it.copy(
                    modeB = ModeBUiState(
                        visible = true,
                        awaitingPermission = false,
                        loading = false,
                        checkingOnboardWifi = false,
                    )
                )
            }
        }
    }

    fun closeModeBSheet() {
        modeBJob?.cancel()
        _state.update { it.copy(modeB = ModeBUiState(visible = false)) }
    }

    fun runModeBIdentification(injectedFixes: List<LocationFix>? = null) {
        modeBJob?.cancel()
        modeBJob = scope.launch {
            if (injectedFixes == null && icePortalClient.isWifiCandidateAvailable()) {
                _state.update {
                    it.copy(
                        modeB = ModeBUiState(
                            visible = true,
                            awaitingPermission = false,
                            loading = true,
                            checkingOnboardWifi = true,
                            error = null,
                        )
                    )
                }
                val nowMs = BerlinClock.nowMs()
                val probe = icePortalClient.probe(nowMs)
                if (probe.connected && probe.telemetry != null) {
                    val result = IcePortalTrainMatcher(modeBLookup).matchOnboardTrain(probe, nowMs)
                    val trainLabel = probe.telemetry?.trainLabel?.ifBlank { "unknown" } ?: "unknown"
                    diagnosticLog.record(
                        DiagnosticCategory.ONBOARD_WIFI,
                        "Mode B WIFIonICE identify: train=$trainLabel candidates=${result.candidates.size}",
                    )
                    _state.update {
                        it.copy(
                            modeB = ModeBUiState(
                                visible = true,
                                awaitingPermission = false,
                                loading = false,
                                checkingOnboardWifi = false,
                                result = result,
                            )
                        )
                    }
                    return@launch
                }
            }

            val modeBPolicy = QualityPolicy.forModeBIdentify(allowMockFixes = platformServices.isDebug)
            var coarseOnly = false
            val fixes = if (injectedFixes != null) {
                _state.update {
                    it.copy(
                        modeB = ModeBUiState(
                            visible = true,
                            awaitingPermission = false,
                            loading = true,
                            checkingOnboardWifi = false,
                            statusHint = "Matching nearby departures…",
                            error = null,
                        )
                    )
                }
                injectedFixes
            } else {
                var perm = platformServices.hasLocationPermission()
                if (perm == LocationPermissionStatus.DENIED) {
                    _state.update {
                        it.copy(
                            modeB = ModeBUiState(
                                visible = true,
                                awaitingPermission = true,
                                loading = false,
                                checkingOnboardWifi = false,
                                error = null,
                            )
                        )
                    }
                    perm = platformServices.requestLocationPermission(requireFine = true)
                }
                if (perm == LocationPermissionStatus.DENIED) {
                    _state.update {
                        it.copy(
                            modeB = ModeBUiState(
                                visible = true,
                                awaitingPermission = false,
                                loading = false,
                                checkingOnboardWifi = false,
                                error = "Location permission is required to match nearby trains.",
                            )
                        )
                    }
                    return@launch
                }
                if (!locationProvider.isLocationEnabled()) {
                    _state.update {
                        it.copy(
                            modeB = ModeBUiState(
                                visible = true,
                                awaitingPermission = false,
                                loading = false,
                                checkingOnboardWifi = false,
                                locationDisabled = true,
                                error = "Location is turned off on your device. Turn on Location in Quick Settings and tap Scan again.",
                            )
                        )
                    }
                    return@launch
                }
                coarseOnly = perm == LocationPermissionStatus.GRANTED_COARSE
                _state.update {
                    it.copy(
                        modeB = ModeBUiState(
                            visible = true,
                            awaitingPermission = false,
                            loading = true,
                            checkingOnboardWifi = false,
                            coarsePermissionOnly = coarseOnly,
                            statusHint = "Acquiring GPS fix…",
                            error = null,
                        )
                    )
                }

                val preGate = LocationQualityGate(modeBPolicy)
                val acceptedFixes = ArrayList<de.rtr.mobile.location.GatedLocationFix>()
                val nowStartMs = BerlinClock.nowMs()
                val cached = locationProvider.getLastKnownFix(allowMock = platformServices.isDebug)
                // Only seed Mode B with a genuinely fresh cached fix (<= MODE_B_FRESH_CACHE_MS);
                // older platform fixes would poison EMA speed or expire before identifyTrain() runs.
                val cachedFreshEnough = cached != null && (nowStartMs - cached.timestampMs) <= MODE_B_FRESH_CACHE_MS
                if (cachedFreshEnough) {
                    val outcome = preGate.evaluate(cached, nowStartMs)
                    if (outcome is QualityGateOutcome.Accepted) {
                        acceptedFixes.add(outcome.gated)
                    }
                }

                // Never short-circuit to STATIONARY_AT_HUB from a cached fix alone — the train may have just departed.
                val resolvedFromFreshCache = acceptedFixes.size == 1 &&
                    acceptedFixes.first().smoothedSpeedMps >= UnpinnedTrainMatcher.STATIONARY_SPEED_MPS &&
                    UnpinnedTrainMatcher.canResolveWithSingleFix(acceptedFixes.first(), modeBPolicy)

                if (!resolvedFromFreshCache && acceptedFixes.size < 2) {
                    if (acceptedFixes.size == 1) {
                        _state.update {
                            it.copy(modeB = it.modeB.copy(statusHint = "Got 1 fix — confirming speed & heading…"))
                        }
                    }
                    val reqConfig = LocationRequestConfig(
                        intervalMs = 1_000L,
                        priority = LocationPriority.HIGH_ACCURACY,
                        waitForAccurate = false,
                        maxUpdateAgeMs = 15_000L,
                    )
                    coroutineScope {
                        val done = CompletableDeferred<Unit>()
                        var graceJob: Job? = null
                        val collectorJob = launch {
                            locationProvider.observeFixes(reqConfig).collect { fix ->
                                val outcome = preGate.evaluate(fix, BerlinClock.nowMs())
                                if (outcome !is QualityGateOutcome.Accepted) return@collect
                                val gated = outcome.gated
                                acceptedFixes.add(gated)
                                if (acceptedFixes.size >= 2) {
                                    graceJob?.cancel()
                                    done.complete(Unit)
                                } else if (UnpinnedTrainMatcher.canResolveWithSingleFix(gated, modeBPolicy)) {
                                    _state.update {
                                        it.copy(modeB = it.modeB.copy(statusHint = "Got 1 fix — confirming speed & heading…"))
                                    }
                                    if (graceJob == null) {
                                        graceJob = launch {
                                            delay(MODE_B_SINGLE_FIX_GRACE_MS)
                                            done.complete(Unit)
                                        }
                                    }
                                } else {
                                    _state.update {
                                        it.copy(modeB = it.modeB.copy(statusHint = "Got 1 fix — waiting for motion fix…"))
                                    }
                                }
                            }
                        }
                        try {
                            withTimeoutOrNull(MODE_B_TOTAL_TIMEOUT_MS) {
                                done.await()
                            }
                        } finally {
                            graceJob?.cancel()
                            collectorJob.cancelAndJoin()
                        }
                    }
                }
                _state.update {
                    it.copy(modeB = it.modeB.copy(statusHint = "Matching nearby departures…"))
                }
                acceptedFixes.map { it.fix }
            }

            val matcher = UnpinnedTrainMatcher(
                lookup = modeBLookup,
                policy = modeBPolicy,
            )
            val result = matcher.identifyTrain(fixes, BerlinClock.nowMs())
            diagnosticLog.record(
                DiagnosticCategory.LOCATION_STATE,
                "Mode B identify: candidates=${result.candidates.size} abstain=${result.abstainReason ?: "none"}",
            )
            _state.update {
                it.copy(
                    modeB = ModeBUiState(
                        visible = true,
                        loading = false,
                        checkingOnboardWifi = false,
                        coarsePermissionOnly = coarseOnly,
                        result = result,
                    )
                )
            }
        }
    }

    fun pinModeBCandidate(dep: DepartureItem, stationName: String) {
        closeModeBSheet()
        val date = _state.value.planner.berlinDate
        startTrackingDeparture(dep, stationName)
        openTripTrajectory(depId = null, tripId = dep.tripId, date = date)
    }

    // ---- Hotspots ----

    fun loadHotspots(silent: Boolean = false) {
        val myHsSeq = ++hotspotsReqSeq
        val reqBootEpoch = bootEpoch
        val reqBootId = _state.value.worldMeta?.bootId
        scope.launch {
            if (silent) hotspotsSilentPendingCount += 1
            _state.update { cur ->
                cur.copy(
                    hotspots = cur.hotspots.copy(
                        loading = if (!silent && cur.hotspots.rows.isEmpty()) true else cur.hotspots.loading,
                        isRevalidating = if (silent) true else cur.hotspots.isRevalidating,
                        error = if (!silent) null else cur.hotspots.error,
                    )
                )
            }
            try {
                val etag = if (silent) hotspotsEtag else null
                when (val res = apiClient.getBottlenecks(limit = 50, autoThreshold = true, ifNoneMatch = etag)) {
                    is ApiResult.Success -> {
                        if (reqBootEpoch != bootEpoch || myHsSeq < hotspotsReqSeq) return@launch
                        hotspotsEtag = res.etag
                        val prevHs = _state.value.hotspots
                        val unchanged = silent &&
                            prevHs.rows == res.data.rows &&
                            prevHs.minEventsUsed == res.data.minEventsUsed &&
                            !prevHs.showingCachedOffline
                        if (!unchanged) {
                            offlineCache.saveBottlenecksSnapshot(res.data, res.etag, reqBootId)
                        }
                        _state.update { cur ->
                            cur.copy(
                                hotspots = cur.hotspots.copy(
                                    rows = if (unchanged) cur.hotspots.rows else res.data.rows,
                                    minEventsUsed = res.data.minEventsUsed,
                                    loading = if (!silent) false else cur.hotspots.loading,
                                    hasDeferredUpdate = false,
                                    error = null,
                                    showingCachedOffline = false,
                                )
                            )
                        }
                    }
                    is ApiResult.NotModified -> {
                        if (reqBootEpoch != bootEpoch || myHsSeq < hotspotsReqSeq) return@launch
                        _state.update { cur ->
                            cur.copy(hotspots = cur.hotspots.copy(loading = if (!silent) false else cur.hotspots.loading, hasDeferredUpdate = false))
                        }
                    }
                    is ApiResult.HttpError, is ApiResult.NetworkError -> {
                        if (reqBootEpoch != bootEpoch || myHsSeq < hotspotsReqSeq) return@launch
                        val errMsg = when (res) {
                            is ApiResult.HttpError -> res.message
                            is ApiResult.NetworkError -> res.message
                        }
                        val cached = offlineCache.loadBottlenecksSnapshot()
                        _state.update { cur ->
                            if (cached != null && cur.hotspots.rows.isEmpty()) {
                                cur.copy(
                                    hotspots = cur.hotspots.copy(
                                        rows = cached.data.rows,
                                        minEventsUsed = cached.data.minEventsUsed,
                                        loading = false,
                                        error = null,
                                        showingCachedOffline = true,
                                    )
                                )
                            } else {
                                cur.copy(
                                    hotspots = cur.hotspots.copy(
                                        loading = false,
                                        error = if (cur.hotspots.rows.isEmpty()) "Couldn't load delay hotspots. $errMsg" else null,
                                    )
                                )
                            }
                        }
                    }
                }
            } finally {
                if (silent) {
                    hotspotsSilentPendingCount = max(0, hotspotsSilentPendingCount - 1)
                    if (hotspotsSilentPendingCount == 0) {
                        _state.update { cur ->
                            cur.copy(hotspots = cur.hotspots.copy(isRevalidating = false))
                        }
                    }
                }
            }
        }
    }

    fun setHotspotsQuery(q: String) {
        _state.update { it.copy(hotspots = it.hotspots.copy(query = q)) }
    }

    fun setHotspotsSort(sort: HotspotSortKey) {
        _state.update { it.copy(hotspots = it.hotspots.copy(sortBy = sort)) }
    }

    // ---- Settings & Diagnostics ----

    fun saveEndpointUrl(raw: String) {
        val err = EndpointDefaults.validateEndpoint(raw, platformServices.isDebug)
        if (err != null) {
            _state.update { it.copy(endpointSaveError = err, endpointSavedBanner = null) }
            return
        }
        scope.launch {
            val saveErr = prefsRepo.setEndpointUrl(raw)
            if (saveErr != null) {
                _state.update { it.copy(endpointSaveError = saveErr, endpointSavedBanner = null) }
                return@launch
            }
            val normalized = EndpointDefaults.normalize(raw)
            endpointProvider.updateBaseUrl(normalized)
            lastRouteEtag = null
            hotspotsEtag = null
            lastCommittedGen = null
            _state.update {
                it.copy(
                    endpointSaveError = null,
                    endpointSavedBanner = "Saved endpoint: $normalized",
                    tripCache = emptyMap(),
                )
            }
            liveSync.reconnectNow()
            runHealthCheck()
            fetchRoutes(_state.value.planner.search, fresh = true)
        }
    }

    fun setThemePreference(theme: ThemePreference) {
        scope.launch { prefsRepo.setTheme(theme) }
    }

    fun setDefaultWalkPace(pace: WalkPace) {
        scope.launch { prefsRepo.setDefaultWalkPace(pace) }
        updateSearch { it.copy(pace = pace) }
    }

    fun setShowBoardingTips(enabled: Boolean) {
        scope.launch { prefsRepo.setShowBoardingTips(enabled) }
    }

    fun clearOfflineCache() {
        scope.launch {
            offlineCache.clearAll()
            _state.update { it.copy(tripCache = emptyMap(), cacheClearedBanner = "Offline cache cleared.") }
        }
    }

    fun clearDiagnosticLogs() {
        diagnosticLog.clear()
    }

    fun runHealthCheck() {
        scope.launch {
            _state.update { it.copy(healthDiagnostics = it.healthDiagnostics.copy(checking = true, error = null)) }
            val startMs = BerlinClock.nowMs()
            val readyRes = apiClient.getReadyz()
            val healthRes = apiClient.getHealth()
            val elapsedMs = max(1L, BerlinClock.nowMs() - startMs)

            val readyData = (readyRes as? ApiResult.Success)?.data
            val healthData = (healthRes as? ApiResult.Success)?.data
            val err = when {
                readyData != null || healthData != null -> null
                readyRes is ApiResult.HttpError -> readyRes.message
                readyRes is ApiResult.NetworkError -> readyRes.message
                healthRes is ApiResult.HttpError -> healthRes.message
                healthRes is ApiResult.NetworkError -> healthRes.message
                else -> "Health check failed"
            }
            _state.update {
                it.copy(
                    healthDiagnostics = HealthDiagnosticsUi(
                        checking = false,
                        latencyMs = elapsedMs,
                        readyz = readyData,
                        health = healthData,
                        error = err,
                    )
                )
            }
        }
    }

    fun probeIcePortal() {
        var shouldLaunch = false
        _state.update { cur ->
            if (cur.icePortalDiagnostics.checking) {
                cur
            } else {
                shouldLaunch = true
                cur.copy(icePortalDiagnostics = cur.icePortalDiagnostics.copy(checking = true))
            }
        }
        if (!shouldLaunch) return
        probeIcePortalJob = scope.launch {
            try {
                val result = icePortalClient.probe(BerlinClock.nowMs())
                _state.update {
                    it.copy(
                        icePortalDiagnostics = IcePortalDiagnosticsUi(
                            checking = false,
                            result = result,
                        )
                    )
                }
            } catch (e: CancellationException) {
                _state.update {
                    it.copy(icePortalDiagnostics = it.icePortalDiagnostics.copy(checking = false))
                }
                throw e
            } catch (_: Throwable) {
                _state.update {
                    it.copy(
                        icePortalDiagnostics = IcePortalDiagnosticsUi(
                            checking = false,
                            result = IcePortalProbeResult(
                                connected = false,
                                wifiBound = false,
                                latencyMs = 0L,
                                errorKind = IcePortalProbeErrorKind.UNKNOWN_ERROR,
                            ),
                        )
                    )
                }
            }
        }
    }

    // ---- S1-01: Live Missed-Connection Recovery Sheet & Hub Departures ----

    fun openRecoverySheet(
        stationId: String,
        stationName: String,
        scheduledTransferDepMin: Int?,
        fallbacks: List<FallbackOption>,
        planScheduledArrMin: Int?,
        originCancelFallbacks: List<FallbackOption> = emptyList(),
        transferNode: TransferNode? = null,
        destName: String? = null,
        depId: String? = null,
    ) {
        val date = _state.value.planner.routeData?.date
            ?: _state.value.planner.search.date
            ?: _state.value.planner.berlinDate
        val effTransferNode = transferNode ?: if (fallbacks.isNotEmpty()) {
            TransferNode(
                stationId = stationId,
                stationName = stationName,
                scheduledBufferMin = 0,
                minTransferMin = 0,
                walkMinBound = 0,
                walkMaxBound = 0,
                fallbacks = fallbacks,
            )
        } else null
        val initialMerged = TransferRecoveryMerge.mergeRecoveryCandidates(
            transferNode = effTransferNode,
            originCancelFallbacks = originCancelFallbacks,
            departures = emptyList(),
            scheduledTransferDepMin = scheduledTransferDepMin,
            planScheduledArrMin = planScheduledArrMin,
            serviceDate = date,
        )
        val effDest = destName
            ?: _state.value.planner.routeData?.destName
            ?: _state.value.planner.search.to

        _state.update {
            it.copy(
                recovery = RecoveryUiState(
                    visible = true,
                    stationId = stationId,
                    stationName = stationName,
                    scheduledTransferDepMin = scheduledTransferDepMin,
                    planScheduledArrMin = planScheduledArrMin,
                    destName = effDest,
                    date = date,
                    depId = depId,
                    transferNode = effTransferNode,
                    originCancelFallbacks = originCancelFallbacks,
                    departures = emptyList(),
                    mergedCandidates = initialMerged,
                    loading = true,
                    error = null,
                    errorRetryable = true,
                )
            )
        }
        loadRecoveryDepartures()
    }

    fun loadRecoveryDepartures() {
        val rec = _state.value.recovery
        if (!rec.visible) return
        recoveryJob?.cancel()
        recoveryJob = scope.launch {
            _state.update { it.copy(recovery = it.recovery.copy(loading = true, error = null)) }
            var resolvedStationId = rec.stationId.trim()
            if (resolvedStationId.isBlank() && rec.stationName.isNotBlank()) {
                val stRes = apiClient.searchStations(rec.stationName, limit = 5)
                if (stRes is ApiResult.Success) {
                    resolvedStationId = stRes.data.firstOrNull()?.id.orEmpty()
                }
            }
            if (resolvedStationId.isBlank()) {
                _state.update {
                    it.copy(
                        recovery = it.recovery.copy(
                            loading = false,
                            error = if (it.recovery.mergedCandidates.isEmpty()) "Station ID unavailable for live departures." else null,
                        )
                    )
                }
                return@launch
            }
            val nowSec = _state.value.planner.nowMs / 1000L
            val queryFromTs = rec.scheduledTransferDepMin?.let { schedMin ->
                val schedEpoch = TransferRecoveryMerge.serviceMinToEpochSec(rec.date, schedMin)
                if (schedEpoch != null && schedEpoch > nowSec - 900L) {
                    maxOf(nowSec - 300L, schedEpoch - 300L)
                } else {
                    null
                }
            }
            when (val res = apiClient.getDepartures(resolvedStationId, fromTs = queryFromTs, windowMin = 120, limit = 100)) {
                is ApiResult.Success -> {
                    _state.update { cur ->
                        val r = cur.recovery
                        val fused = TransferRecoveryMerge.mergeRecoveryCandidates(
                            transferNode = r.transferNode,
                            originCancelFallbacks = r.originCancelFallbacks,
                            departures = res.data.departures,
                            scheduledTransferDepMin = r.scheduledTransferDepMin,
                            planScheduledArrMin = r.planScheduledArrMin,
                            serviceDate = r.date,
                        )
                        cur.copy(
                            recovery = r.copy(
                                stationId = resolvedStationId,
                                departures = res.data.departures,
                                mergedCandidates = fused,
                                loading = false,
                                error = null,
                                errorRetryable = true,
                            )
                        )
                    }
                }
                is ApiResult.HttpError, is ApiResult.NetworkError -> {
                    val errMsg = when (res) {
                        is ApiResult.HttpError -> res.message
                        is ApiResult.NetworkError -> res.message
                    }
                    val isUnsupportedEndpoint =
                        errMsg.contains("Unknown API endpoint", ignoreCase = true) ||
                            (res is ApiResult.HttpError && res.statusCode == 404 && !errMsg.contains("unknown station", ignoreCase = true))
                    val isUnknownStation =
                        res is ApiResult.HttpError && res.statusCode == 404 && errMsg.contains("unknown station", ignoreCase = true)
                    val (friendlyErr, retryable) = when {
                        isUnsupportedEndpoint ->
                            "Live departures aren't available on this server yet — showing scheduled Plan B options." to false
                        isUnknownStation ->
                            "Live departures aren't available for this station." to false
                        else ->
                            "Couldn't load live departures: $errMsg" to true
                    }
                    _state.update { cur ->
                        cur.copy(
                            recovery = cur.recovery.copy(
                                loading = false,
                                error = friendlyErr,
                                errorRetryable = retryable,
                            )
                        )
                    }
                }
                is ApiResult.NotModified -> {
                    _state.update { cur -> cur.copy(recovery = cur.recovery.copy(loading = false)) }
                }
            }
        }
    }

    fun closeRecoverySheet() {
        recoveryJob?.cancel()
        _state.update { it.copy(recovery = RecoveryUiState(visible = false)) }
    }

    fun inspectRecoveryTrip(tripId: String, date: String? = null) {
        val effDate = date ?: _state.value.recovery.date
        closeRecoverySheet()
        openTripTrajectory(depId = null, tripId = tripId, date = effDate)
    }

    fun rerouteFromRecoveryHub(stationName: String, overrideDestName: String? = null) {
        val dest = (overrideDestName ?: _state.value.recovery.destName ?: _state.value.planner.search.to ?: DEFAULT_TO).trim()
        closeRecoverySheet()
        selectTab(RtrTab.PLANNER)
        updateSearch { cur ->
            cur.copy(
                from = stationName.trim().ifBlank { cur.from ?: DEFAULT_FROM },
                to = dest.ifBlank { DEFAULT_TO },
                time = null,
                timeMode = TimeMode.DEP,
                winStart = null,
                winSpan = null,
            )
        }
    }

    fun switchActiveLegToRecovery(candidate: RecoveryCandidate, stationName: String) {
        val date = _state.value.recovery.date
        val matchedDep = _state.value.recovery.departures.firstOrNull { it.tripId == candidate.tripId }
        closeRecoverySheet()
        if (matchedDep != null) {
            startTrackingDeparture(
                dep = matchedDep,
                stationName = stationName,
                dateOverride = date,
                toIdOverride = candidate.fallbackLegs.lastOrNull()?.toId,
            )
            openTripTrajectory(depId = null, tripId = matchedDep.tripId, date = date)
            return
        }
        val synthMeta = PinnedTripMetadata(
            tripId = candidate.tripId,
            date = date,
            depId = null,
            fromId = candidate.stopId,
            toId = candidate.fallbackLegs.lastOrNull()?.toId,
            routeTitle = "${candidate.displayLabel} · ${StationUtils.shortHubName(stationName)} → ${StationUtils.shortHubName(candidate.terminusName ?: "Destination")}",
        )
        startTrackingInternal(synthMeta, itinerary = null)
        openTripTrajectory(depId = null, tripId = candidate.tripId, date = date)
    }

    // ---- S2-01: Saved Commute Corridors & Dynamic Android Shortcuts ----

    private fun syncShortcutsIfChanged(prefs: UserPreferencesState, forcePinned: Boolean? = null) {
        val hasPinned = forcePinned ?: (_state.value.tracking != null || prefs.pinnedTrip != null)
        val key = prefs.savedCorridors to hasPinned
        if (lastSyncedShortcutsKey != key) {
            lastSyncedShortcutsKey = key
            platformServices.syncDynamicShortcuts(prefs.savedCorridors, hasActivePinnedTrip = hasPinned)
        }
    }

    fun saveCurrentCorridor(label: String) {
        val search = _state.value.planner.search
        val from = (search.from ?: _state.value.planner.routeData?.originName ?: DEFAULT_FROM).trim()
        val to = (search.to ?: _state.value.planner.routeData?.destName ?: DEFAULT_TO).trim()
        if (from.isBlank() || to.isBlank() || from.equals(to, ignoreCase = true)) return
        val corridor = SavedCorridor(
            id = SavedCorridor.buildId(from, to),
            label = label.trim().ifBlank { "${StationUtils.shortHubName(from)} → ${StationUtils.shortHubName(to)}" },
            fromName = from,
            toName = to,
            mode = search.mode ?: TicketMode.FLEX,
            walkPace = PlannerDomain.resolveWalkPace(search),
            preset = search.style ?: de.rtr.mobile.domain.StylePreset.BALANCED,
            maxTransfers = search.transfers,
        )
        scope.launch { prefsRepo.upsertSavedCorridor(corridor) }
    }

    fun deleteCorridor(id: String) {
        scope.launch { prefsRepo.deleteSavedCorridor(id) }
    }

    fun launchCorridor(corridor: SavedCorridor, reverse: Boolean = false) {
        val effective = if (reverse) corridor.reversed() else corridor
        selectTab(RtrTab.PLANNER)
        updateSearch { cur ->
            cur.copy(
                from = effective.fromName,
                to = effective.toName,
                mode = effective.mode,
                pace = effective.walkPace,
                style = effective.preset,
                theta = null,
                miss = null,
                transfers = effective.maxTransfers,
                winStart = null,
                winSpan = null,
            )
        }
    }

    fun openCorridorById(id: String) {
        if (id.isBlank()) return
        if (id == SHORTCUT_RESUME_TRIP_ID) {
            val active = _state.value.tracking
            if (active != null) {
                openTripTrajectory(active.metadata.depId, active.metadata.tripId, active.metadata.date)
                return
            }
            val pending = _state.value.pendingResumeTrip ?: _state.value.prefs.pinnedTrip
            if (pending != null) {
                resumePendingTrip()
                openTripTrajectory(pending.depId, pending.tripId, pending.date)
                return
            }
            if (!initialPrefsLoaded) {
                pendingShortcutCorridorId = id
            }
            return
        }
        val match = _state.value.prefs.savedCorridors.firstOrNull { it.id == id }
        if (match != null) {
            launchCorridor(match, reverse = false)
        } else if (!initialPrefsLoaded) {
            // May still be loading DataStore preferences on cold start
            pendingShortcutCorridorId = id
        }
    }
}
