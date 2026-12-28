package de.rtr.mobile.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DatePicker
import androidx.compose.material3.DatePickerDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SheetValue
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TimePicker
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.material3.rememberBottomSheetState
import androidx.compose.material3.rememberDatePickerState
import androidx.compose.material3.rememberTimePickerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import de.rtr.mobile.data.RecentSearchEntry
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.DEFAULT_FROM
import de.rtr.mobile.domain.DEFAULT_TO
import de.rtr.mobile.domain.DeadlineBannerKind
import de.rtr.mobile.domain.FORECAST_WARMING_BANNER
import de.rtr.mobile.domain.ForecastDomain
import de.rtr.mobile.domain.ForecastStatus
import de.rtr.mobile.domain.HubWalkOverride
import de.rtr.mobile.domain.POPULAR_ROUTES
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.PlannerDomain.DEFAULT_WIN_SPAN
import de.rtr.mobile.domain.PlannerSearch
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.domain.SortMode
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.StylePreset
import de.rtr.mobile.domain.TicketMode
import de.rtr.mobile.domain.TimeMode
import de.rtr.mobile.domain.WalkPace
import de.rtr.mobile.ui.charts.ResilienceChart
import de.rtr.mobile.ui.components.ItineraryRowCard
import de.rtr.mobile.ui.components.RtrCompactPillButton
import de.rtr.mobile.ui.components.RtrDeferredUpdatePill
import de.rtr.mobile.ui.components.RtrFloatingPillOverlay
import de.rtr.mobile.ui.components.RtrRevalidateHairline
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.AutocompleteUiState
import de.rtr.mobile.ui.state.PlannerUiState
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrAppUiState
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.rtrSpring
import de.rtr.mobile.ui.theme.tnum
import kotlinx.datetime.TimeZone
import kotlinx.datetime.toLocalDateTime
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.time.Instant

private class PlannerFreezeRef(var key: String = "", var ids: List<String> = emptyList())
private class PlannerPinnedRef(var key: String = "", val ids: LinkedHashSet<String> = LinkedHashSet())

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun PlannerScreen(
    uiState: RtrAppUiState,
    controller: RtrAppController,
    modifier: Modifier = Modifier,
) {
    val planner = uiState.planner
    val search = planner.search
    val routeData = planner.routeData
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current

    var searchExpanded by remember { mutableStateOf(false) }
    var optionsSheetOpen by remember { mutableStateOf(false) }
    var datePickerOpen by remember { mutableStateOf(false) }
    var timePickerOpen by remember { mutableStateOf(false) }
    var saveCorridorDialogOpen by remember { mutableStateOf(false) }
    val freezeRef = remember { PlannerFreezeRef() }
    val pinnedRef = remember { PlannerPinnedRef() }
    var sortTick by remember { mutableIntStateOf(0) }

    val listState = rememberLazyListState()
    val isScrolled by remember {
        derivedStateOf {
            listState.firstVisibleItemIndex > 0 || listState.firstVisibleItemScrollOffset > 120
        }
    }
    LaunchedEffect(isScrolled) {
        controller.setListScrolled(isScrolled)
    }

    LaunchedEffect(optionsSheetOpen) {
        controller.setDeferLiveUpdate("options-sheet", optionsSheetOpen)
    }

    val allItins = remember(routeData?.itineraries) {
        PlannerDomain.deduplicateItineraries(routeData?.itineraries.orEmpty())
    }
    val fastestOnly = search.fastest != false
    val paretoOnly = search.pareto == true
    val showShadows = search.shadows == true
    val showChart = search.chart == true
    val sortMode = search.sort ?: SortMode.TIME

    val pruneResult = remember(allItins, routeData) {
        PlannerDomain.resolvePruning(allItins, routeData)
    }
    val fastestPool = pruneResult.kept
    val hiddenBy = pruneResult.hiddenBy

    val todayISO = planner.berlinDate
    val isToday = (search.date ?: todayISO) == todayISO
    val activeDataDate = routeData?.date ?: search.date ?: todayISO
    val nowMin = BerlinClock.berlinCurrentMin(planner.nowMs)
    val parsedTime = BerlinClock.parseHHMM(search.time)
    val defaultAnchor = when {
        search.timeMode == TimeMode.ARR -> if (parsedTime != null && parsedTime < 360) max(0, parsedTime - 180) else 300
        parsedTime != null -> parsedTime
        isToday -> nowMin
        else -> 300
    }
    val baseStart = search.winStart ?: defaultAnchor
    val baseSpan = search.winSpan ?: DEFAULT_WIN_SPAN
    val winMin = baseStart
    var winMax = baseStart + baseSpan

    var fastestInWin = if (search.timeMode == TimeMode.ARR) {
        fastestPool.filter { it.depMin >= (search.winStart ?: 0) }
    } else {
        fastestPool.filter { it.depMin in baseStart..(baseStart + baseSpan) }
    }
    val afterFastStart = fastestPool.filter { it.depMin >= baseStart }
    if (search.timeMode != TimeMode.ARR && fastestInWin.size < min(6, afterFastStart.size)) {
        val expandedEnd = afterFastStart[min(6, afterFastStart.size) - 1].depMin
        winMax = max(winMax, expandedEnd)
        fastestInWin = afterFastStart.filter { it.depMin <= winMax }
    }

    val allInWin = if (search.timeMode == TimeMode.ARR) {
        allItins.filter { it.depMin >= (search.winStart ?: 0) }
    } else {
        allItins.filter { it.depMin in winMin..winMax }
    }

    val shownBase = if (fastestOnly) fastestInWin else allInWin
    val shownFiltered = if (paretoOnly) shownBase.filter { PlannerDomain.isTopTier(it) } else shownBase
    val pinKey = "${planner.dataKey}|$fastestOnly|$paretoOnly"
    if (pinnedRef.key != pinKey) {
        pinnedRef.key = pinKey
        pinnedRef.ids.clear()
    }
    val baseIdSet = remember(shownFiltered) { shownFiltered.mapTo(HashSet(shownFiltered.size)) { it.id } }
    val followsClock = search.winStart == null
    val pinnedExtra = remember(pinKey, allItins, baseIdSet, fastestOnly, hiddenBy, paretoOnly, followsClock, baseStart) {
        allItins.filter { r ->
            r.id in pinnedRef.ids &&
                r.id !in baseIdSet &&
                !(fastestOnly && r.id in hiddenBy) &&
                !(paretoOnly && !PlannerDomain.isTopTier(r)) &&
                !(followsClock && r.depMin < baseStart)
        }
    }
    val shown = if (pinnedExtra.isNotEmpty()) shownFiltered + pinnedExtra else shownFiltered
    SideEffect {
        for (it in shown) pinnedRef.ids.add(it.id)
    }
    val shownIds = remember(shown) { shown.mapTo(HashSet(shown.size)) { it.id } }
    val hiddenInWin = allInWin.count { it.id !in shownIds }

    val dlState = PlannerDomain.deadlineBannerState(routeData?.deadlineMin, allItins)
    val dlCutoffMin = dlState.cutoffMin
    val isPastRow: (ResilientItinerary) -> Boolean = { it ->
        PlannerDomain.isItineraryPast(it, activeDataDate, todayISO, nowMin)
    }
    val isInProgressRow: (ResilientItinerary) -> Boolean = { it ->
        PlannerDomain.isItineraryInProgress(it, activeDataDate, todayISO, nowMin)
    }
    val isPastDeadline: (ResilientItinerary) -> Boolean = { it ->
        dlCutoffMin != null && !PlannerDomain.isItineraryCanceled(it) && PlannerDomain.itinEffArr(it) > dlCutoffMin
    }

    val winRank = remember(shown, activeDataDate, todayISO, nowMin) {
        if (shown.isNotEmpty()) PlannerDomain.computeWindowRanking(shown, true, isPastRow, isInProgressRow) else null
    }

    val freshOrdered = remember(shown, sortMode, dlCutoffMin, winRank, activeDataDate, nowMin) {
        shown.sortedWith { a, b ->
            if (sortMode == SortMode.TIME) {
                if (dlCutoffMin != null) {
                    val aLate = if (isPastDeadline(a)) 1 else 0
                    val bLate = if (isPastDeadline(b)) 1 else 0
                    if (aLate != bLate) return@sortedWith aLate - bLate
                }
                PlannerDomain.compareItinerariesByTime.compare(a, b)
            } else {
                PlannerDomain.compareItinerariesByBest(
                    a = a,
                    b = b,
                    isPast = isPastRow,
                    isLate = if (dlCutoffMin != null) isPastDeadline else null,
                    arrivalDominatedBy = winRank?.arrivalDominatedBy?.keys ?: emptySet(),
                    winScore = winRank?.winScore ?: { 0.0 },
                    isInProgress = isInProgressRow,
                )
            }
        }
    }

    val freezeKey = "${planner.dataKey}|$sortMode|$fastestOnly|$paretoOnly"
    val freshIds = remember(freshOrdered) { freshOrdered.map { it.id } }
    val (ordered, rankingsPendingResort) = remember(freshOrdered, freshIds, sortMode, isScrolled, freezeKey, sortTick) {
        if (sortMode == SortMode.BEST && isScrolled && freezeRef.key == freezeKey && freezeRef.ids.isNotEmpty()) {
            val frozenIds = freezeRef.ids
            val frozenSet = frozenIds.toSet()
            val freshSet = freshIds.toSet()
            val commonFresh = freshIds.filter { it in frozenSet }
            val commonFrozen = frozenIds.filter { it in freshSet }
            val pending = commonFresh != commonFrozen
            val rankMap = frozenIds.withIndex().associate { (i, id) -> id to i }
            val sorted = freshOrdered.sortedBy { rankMap[it.id] ?: Int.MAX_VALUE }
            sorted to pending
        } else {
            freezeRef.key = freezeKey
            freezeRef.ids = freshIds
            freshOrdered to false
        }
    }

    val condensedGroups = remember(ordered, fastestOnly, activeDataDate, todayISO, nowMin, dlCutoffMin) {
        PlannerDomain.condenseSameDepartureRows(
            ordered = ordered,
            enabled = fastestOnly,
            isPast = isPastRow,
            isInProgress = isInProgressRow,
            isAfterDeadline = isPastDeadline,
        )
    }
    val condensedAltCount = ordered.size - condensedGroups.size
    var expandedAltIds by rememberSaveable(planner.dataKey, fastestOnly) {
        mutableStateOf(emptyList<String>())
    }
    var expandedFbIds by rememberSaveable(planner.dataKey) {
        mutableStateOf(emptyList<String>())
    }

    val hasResults = routeData != null && allItins.isNotEmpty()
    val isMobileCollapsed = hasResults && !searchExpanded
    val rangeLabel = BerlinClock.computeTimeRangeLabelFromItineraries(ordered, baseStart)
    val canEarlier = baseStart > 0
    val lastShownDep = ordered.maxOfOrNull { it.depMin } ?: winMax
    val laterPool = if (fastestOnly) fastestPool else allItins
    val moreLoadedLater = laterPool.any { it.depMin > lastShownDep }
    val pagingEnabled = search.timeMode != TimeMode.ARR
    val showLaterBtn = pagingEnabled && ordered.isNotEmpty() && (moreLoadedLater || !planner.laterExhausted)
    val showLaterEnd = pagingEnabled && ordered.isNotEmpty() && !moreLoadedLater && planner.laterExhausted
    val showEarlierEnd = pagingEnabled && ordered.isNotEmpty() && !canEarlier
    val dayLabel = BerlinClock.fmtDayLabel(activeDataDate)
    val nextDayISO = BerlinClock.addDaysISO(activeDataDate, 1)
    val prevDayISO = BerlinClock.addDaysISO(activeDataDate, -1)
    val canPrevDay = prevDayISO >= todayISO
    val busy = planner.loading || planner.pagerBusy != null

    val beyondHorizonRows = ordered.filter { it.forecastStatus == ForecastStatus.BEYOND_HORIZON }
    val partialRows = ordered.filter { it.forecastStatus == ForecastStatus.PARTIAL }
    val minOpensIn = beyondHorizonRows.mapNotNull { it.forecastOpensInMin }.minOrNull()
    val maxOpensIn = beyondHorizonRows.mapNotNull { it.forecastOpensInMin }.maxOrNull()
    val horizonNotice = ForecastDomain.horizonNoticeText(
        orderedCount = ordered.size,
        beyondHorizonCount = beyondHorizonRows.size,
        partialCount = partialRows.size,
        minOpensInMin = minOpensIn,
        maxOpensInMin = maxOpensIn,
    )
    val health = uiState.healthDiagnostics.health
    val horizonEndISO = health?.serviceDateMax?.takeIf { it.isNotBlank() }
        ?: health?.loadedServiceDates?.maxOrNull()?.takeIf { it.isNotBlank() }
        ?: BerlinClock.addDaysISO(todayISO, 2)
    val isLikelyBeyondTimetable = allItins.isEmpty() && !planner.loading && planner.error == null && activeDataDate > horizonEndISO
    val isDefaultNowView = isToday && search.time == null && (search.timeMode ?: TimeMode.DEP) == TimeMode.DEP &&
        search.winStart == null && search.winSpan == null

    val hasFloatingPill = planner.dayRolloverPending || planner.hasDeferredLiveUpdate || rankingsPendingResort

    PullToRefreshBox(
        isRefreshing = planner.loading && hasResults,
        onRefresh = { controller.refreshRoute() },
        modifier = modifier.fillMaxSize(),
    ) {
        Box(modifier = Modifier.fillMaxSize()) {
        LazyColumn(
            state = listState,
            contentPadding = PaddingValues(
                start = RtrTokens.ScreenPadding,
                top = RtrTokens.ScreenPadding,
                end = RtrTokens.ScreenPadding,
                bottom = if (hasFloatingPill) 84.dp else RtrTokens.ScreenPadding,
            ),
            verticalArrangement = Arrangement.spacedBy(RtrTokens.ScreenItemSpacing),
            modifier = Modifier.fillMaxSize(),
        ) {
            // Search Card (Collapsible summary pill or expanded form)
            item(key = "search-card") {
                PlannerSearchCard(
                    search = search,
                    isCollapsed = isMobileCollapsed,
                    canCollapse = hasResults,
                    fromAc = planner.fromAc,
                    toAc = planner.toAc,
                    recentSearches = uiState.prefs.recentSearches,
                    hubWalks = uiState.prefs.hubWalks,
                    showBoardingTips = uiState.prefs.showBoardingTips,
                    nearestLoadingSide = planner.nearestLoadingSide,
                    nearestError = planner.nearestError,
                    berlinDate = planner.berlinDate,
                    onExpandToggle = { searchExpanded = it },
                    onQueryStations = { side, q -> controller.queryStations(side, q) },
                    onPickNearest = { side -> controller.pickNearestStation(side) },
                    onSwap = { controller.swapStations() },
                    onOpenDatePicker = { datePickerOpen = true },
                    onOpenTimePicker = { timePickerOpen = true },
                    onOpenOptions = { optionsSheetOpen = true },
                    onOpenModeB = { controller.openModeBSheet(true) },
                    onUpdateSearch = { patch ->
                        controller.updateSearch(patch)
                        searchExpanded = false
                    },
                )
            }

            // S2-01: Saved Commute Corridors Strip + Return Toggle + Save Chip
            item(key = "saved-corridors-strip") {
                val activeFrom = (search.from ?: routeData?.originName ?: DEFAULT_FROM).trim()
                val activeTo = (search.to ?: routeData?.destName ?: DEFAULT_TO).trim()
                val activeCorridorId = SavedCorridor.buildId(activeFrom, activeTo)
                val isSaved = uiState.prefs.savedCorridors.any { it.id == activeCorridorId }
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FilterChip(
                        selected = isSaved,
                        onClick = { saveCorridorDialogOpen = true },
                        leadingIcon = {
                            Icon(
                                RtrIcons.Bookmark,
                                contentDescription = null,
                                modifier = Modifier.size(15.dp),
                            )
                        },
                        label = {
                            Text(
                                if (isSaved) "Saved commute" else strings.saveCommuteChip,
                                maxLines = 1,
                                softWrap = false,
                            )
                        },
                    )
                    FilterChip(
                        selected = false,
                        onClick = { controller.swapStations() },
                        label = { Text(strings.reverseCommuteChip, maxLines = 1, softWrap = false) },
                    )
                    uiState.prefs.savedCorridors.forEach { corr ->
                        val active = corr.id == activeCorridorId
                        FilterChip(
                            selected = active,
                            onClick = { controller.launchCorridor(corr, reverse = false) },
                            label = { Text(corr.label, maxLines = 1, softWrap = false) },
                        )
                    }
                }
            }

            // Active custom hub walks bar
            if (uiState.prefs.hubWalks.isNotEmpty() && !optionsSheetOpen) {
                item(key = "custom-walks-bar") {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        color = cs.secondaryContainer,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            val summary = uiState.prefs.hubWalks.values.joinToString(" · ") { "${it.label} ${it.walkMin}m" }
                            Text(
                                text = "Custom walks: $summary",
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = cs.onSecondaryContainer,
                                modifier = Modifier.weight(1f),
                            )
                            RtrCompactPillButton(
                                text = "Reset",
                                onClick = { controller.clearAllHubWalks() },
                                containerColor = cs.surface.copy(alpha = if (rtr.isDark) 0.24f else 0.55f),
                                contentColor = cs.onSecondaryContainer,
                                border = BorderStroke(1.dp, cs.outlineVariant),
                                minHeight = 32.dp,
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                            )
                        }
                    }
                }
            }

            // Error / Offline / Deadline / Warming / Horizon Banners
            if (planner.error != null) {
                item(key = "error-banner") {
                    Surface(
                        shape = RoundedCornerShape(12.dp),
                        color = rtr.badContainer,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Row(
                            modifier = Modifier.padding(12.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Icon(RtrIcons.Warning, contentDescription = null, tint = rtr.onBadContainer, modifier = Modifier.size(18.dp))
                            Text(
                                text = planner.error,
                                style = MaterialTheme.typography.bodySmall,
                                color = rtr.onBadContainer,
                                modifier = Modifier.weight(1f),
                            )
                            TextButton(onClick = { controller.refreshRoute() }) {
                                Text("Retry", color = rtr.onBadContainer)
                            }
                        }
                    }
                }
            }

            if (dlState.kind == DeadlineBannerKind.NO_FORECAST && routeData?.deadlineMin != null) {
                item(key = "dl-noforecast") {
                    BannerCard(
                        text = "Forecast unavailable for this window — showing scheduled arrivals relative to ${BerlinClock.fmtTime(routeData.deadlineMin!!)}.",
                        isWarn = false,
                    )
                }
            }

            if (dlState.kind == DeadlineBannerKind.IMPOSSIBLE && routeData?.deadlineMin != null) {
                item(key = "dl-impossible") {
                    BannerCard(
                        text = "No departure can reliably arrive at ${routeData.destName} by ${BerlinClock.fmtTime(routeData.deadlineMin!!)} — showing fastest & safest departures overall.",
                        isWarn = true,
                    )
                }
            }

            if (routeData?.forecastWarming == true && !planner.loading) {
                item(key = "warming-banner") {
                    BannerCard(text = FORECAST_WARMING_BANNER, isWarn = false)
                }
            }

            if (routeData?.truncated == true && !planner.loading) {
                item(key = "truncated-banner") {
                    val totalCand = routeData.totalCandidates
                    val bannerText = if (totalCand != null && totalCand > allItins.size) {
                        PlannerDomain.truncationBannerText(
                            ordered.size,
                            allItins.size,
                            totalCand,
                        ).replace("or click ", "or tap ") + "Later."
                    } else {
                        "Showing ${ordered.size} ${if (ordered.size == 1) "connection" else "connections"} (${allItins.size} loaded) — narrow the time window or tap Later."
                    }
                    BannerCard(text = bannerText, isWarn = false)
                }
            }

            if (horizonNotice != null && !planner.loading) {
                item(key = "horizon-banner") {
                    BannerCard(text = horizonNotice, isWarn = false)
                }
            }

            // 24h Resilience Chart
            if (showChart && routeData != null) {
                item(key = "resilience-chart") {
                    ResilienceChart(
                        data = routeData,
                        onSelectDep = { depId -> controller.openConnectionDetail(depId) },
                    )
                }
            }

            // Toolbar
            item(key = "toolbar") {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    val countLabel = when {
                        planner.loading && ordered.isEmpty() -> "Searching…"
                        planner.loading -> "Searching… · $rangeLabel"
                        fastestOnly && (hiddenInWin > 0 || condensedAltCount > 0) -> {
                            val detail = if (condensedAltCount > 0) {
                                val altTxt = "+$condensedAltCount ${if (condensedAltCount == 1) "alt" else "alts"}"
                                if (hiddenInWin > 0) "$altTxt, $hiddenInWin slower hidden" else altTxt
                            } else {
                                "$hiddenInWin slower hidden"
                            }
                            "${condensedGroups.size} fastest ($detail) · $rangeLabel"
                        }
                        else -> "${condensedGroups.size} ${if (condensedGroups.size == 1) "connection" else "connections"} · $rangeLabel"
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = countLabel,
                            style = MaterialTheme.typography.bodySmall.tnum(),
                            color = cs.onSurfaceVariant,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.weight(1f).padding(end = 8.dp),
                        )
                        FilterChip(
                            selected = sortMode == SortMode.BEST,
                            onClick = {
                                controller.updateSearch {
                                    it.copy(sort = if (sortMode == SortMode.TIME) SortMode.BEST else SortMode.TIME)
                                }
                            },
                            leadingIcon = { Icon(RtrIcons.SwapVert, contentDescription = null, modifier = Modifier.size(16.dp)) },
                            label = {
                                Text(
                                    if (sortMode == SortMode.TIME) strings.sortTimeLabel else strings.sortBestLabel,
                                    maxLines = 1,
                                    softWrap = false,
                                )
                            },
                        )
                    }

                    FlowRow(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        FilterChip(
                            selected = fastestOnly,
                            onClick = {
                                controller.updateSearch { it.copy(fastest = if (fastestOnly) false else null) }
                            },
                            leadingIcon = if (fastestOnly) {
                                { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                            } else null,
                            label = {
                                Text(
                                    PlannerDomain.fastestFilterLabel(fastestOnly, hiddenInWin, routeData?.truncated == true),
                                    style = MaterialTheme.typography.labelLarge.tnum(),
                                    maxLines = 1,
                                    softWrap = false,
                                )
                            },
                        )
                        FilterChip(
                            selected = paretoOnly,
                            onClick = {
                                controller.updateSearch { it.copy(pareto = if (paretoOnly) null else true) }
                            },
                            leadingIcon = if (paretoOnly) {
                                { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                            } else null,
                            label = { Text(strings.paretoChip, maxLines = 1, softWrap = false) },
                        )
                        FilterChip(
                            selected = showChart,
                            onClick = {
                                controller.updateSearch { it.copy(chart = if (showChart) null else true) }
                            },
                            leadingIcon = {
                                Icon(
                                    if (showChart) RtrIcons.Check else RtrIcons.ShowChart,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp),
                                )
                            },
                            label = { Text(strings.chart24hChip, maxLines = 1, softWrap = false) },
                        )
                    }
                }
            }

            // Earlier + Now pager row
            if (canEarlier || ordered.isNotEmpty()) {
                item(key = "pager-top") {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        if (canEarlier) {
                            OutlinedButton(
                                onClick = { controller.loadEarlier() },
                                enabled = !busy,
                                shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                                modifier = Modifier
                                    .weight(1f)
                                    .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                            ) {
                                Icon(RtrIcons.ExpandLess, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(4.dp))
                                Text(
                                    if (planner.pagerBusy == "earlier") strings.loadingEarlier else strings.earlierConnections,
                                    maxLines = 1,
                                    softWrap = false,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                        FilledTonalButton(
                            onClick = { controller.jumpToNow() },
                            enabled = !busy && !isDefaultNowView,
                            shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                            modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        ) {
                            Icon(RtrIcons.Schedule, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text(strings.nowLabel, maxLines = 1, softWrap = false)
                        }
                    }
                }
            }

            if (showEarlierEnd) {
                item(key = "earlier-end") {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            "No earlier connections on $dayLabel.",
                            style = MaterialTheme.typography.bodySmall,
                            color = cs.onSurfaceVariant,
                            modifier = Modifier.weight(1f).padding(end = 8.dp),
                        )
                        if (canPrevDay) {
                            TextButton(
                                onClick = { controller.goToDay(prevDayISO, winStart = 1200, winSpan = 240) },
                                modifier = Modifier.defaultMinSize(minHeight = 36.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                            ) {
                                Text(
                                    "Late on ${BerlinClock.fmtDayLabel(prevDayISO)}",
                                    maxLines = 1,
                                    softWrap = false,
                                )
                            }
                        }
                    }
                }
            }

            // Skeleton loaders when initial load
            if (planner.loading && ordered.isEmpty()) {
                items(4, key = { "skel-$it" }) {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.CardRadius),
                        color = rtr.cardSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(108.dp),
                    ) {}
                }
            }

            // Empty state
            if (!planner.loading && planner.error == null && ordered.isEmpty()) {
                item(key = "empty-state") {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.CardRadius),
                        color = rtr.cardSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(18.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            val msg = when {
                                isLikelyBeyondTimetable -> "No timetable is loaded for $dayLabel yet — schedules currently run through ${BerlinClock.fmtDayLabel(horizonEndISO)}."
                                search.timeMode != TimeMode.ARR && isToday && search.time == null -> "No remaining departures after ${BerlinClock.fmtShortTime(baseStart)} today."
                                else -> "No departures match this time window."
                            }
                            Text(msg, style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                if (isLikelyBeyondTimetable) {
                                    FilledTonalButton(
                                        onClick = { controller.goToDay(horizonEndISO) },
                                        modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                                    ) {
                                        Text("Back to ${BerlinClock.fmtDayLabel(horizonEndISO)}", maxLines = 1, softWrap = false)
                                    }
                                } else if (canEarlier) {
                                    FilledTonalButton(
                                        onClick = { controller.loadEarlier() },
                                        modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                                    ) {
                                        Text("Load earlier departures", maxLines = 1, softWrap = false)
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Itinerary cards
            itemsIndexed(condensedGroups, key = { _, grp -> grp.primary.id }) { rowIdx, group ->
                val item = group.primary
                val isCanceled = PlannerDomain.isItineraryCanceled(item)
                val isPast = isPastRow(item)
                val isInProgress = isInProgressRow(item)
                val afterDeadline = isPastDeadline(item)
                val showDeadlineDivider = dlCutoffMin != null && afterDeadline && (rowIdx == 0 || !isPastDeadline(condensedGroups[rowIdx - 1].primary))
                val isGlobalBest = !isCanceled && !isPast && !isInProgress && !afterDeadline && item.id == routeData?.bestTradeoffId
                val isWinBest = !isCanceled && !isPast && !isInProgress && !afterDeadline && !isGlobalBest && item.id == winRank?.bestInWinId
                val prunedInfo = hiddenBy[item.id]

                ItineraryRowCard(
                    itinerary = item,
                    alternatives = group.alternatives,
                    altsExpanded = item.id in expandedAltIds,
                    onToggleAlts = {
                        expandedAltIds = if (item.id in expandedAltIds) {
                            expandedAltIds - item.id
                        } else {
                            expandedAltIds + item.id
                        }
                    },
                    fbExpanded = item.id in expandedFbIds,
                    onToggleFb = {
                        expandedFbIds = if (item.id in expandedFbIds) {
                            expandedFbIds - item.id
                        } else {
                            expandedFbIds + item.id
                        }
                    },
                    bestTradeoffId = routeData?.bestTradeoffId,
                    bestInWinId = winRank?.bestInWinId,
                    loading = planner.loading,
                    isPast = isPast,
                    isInProgress = isInProgress,
                    afterDeadline = afterDeadline,
                    showDeadlineDivider = showDeadlineDivider,
                    dlCutoffMin = dlCutoffMin,
                    isGlobalBest = isGlobalBest,
                    isWinBest = isWinBest,
                    prunedReason = prunedInfo?.reason,
                    fastestOnly = fastestOnly,
                    showDelayShadows = showShadows,
                    simOverrides = uiState.simOverrides,
                    onOpen = { depId -> controller.openConnectionDetail(depId) },
                    modifier = Modifier.animateItem(
                        placementSpec = rtrSpring(),
                    ),
                )
            }

            if (planner.pagerError != null) {
                item(key = "pager-error") {
                    Text(
                        text = planner.pagerError,
                        style = MaterialTheme.typography.bodySmall,
                        color = rtr.bad,
                    )
                }
            }

            // Later connections + Day rollover
            if (showLaterBtn) {
                item(key = "later-btn") {
                    OutlinedButton(
                        onClick = { controller.loadLater() },
                        enabled = !busy,
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                    ) {
                        Icon(RtrIcons.ExpandMore, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text(
                            if (planner.pagerBusy == "later") strings.loadingLater else strings.laterConnections,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }

            if (showLaterEnd) {
                item(key = "later-end") {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            "No later connections on $dayLabel.",
                            style = MaterialTheme.typography.bodySmall,
                            color = cs.onSurfaceVariant,
                            modifier = Modifier.weight(1f).padding(end = 8.dp),
                        )
                        FilledTonalButton(
                            onClick = { controller.goToDay(nextDayISO) },
                            shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                            modifier = Modifier.defaultMinSize(minHeight = 38.dp),
                        ) {
                            Text(
                                "Next day (${BerlinClock.fmtDayLabel(nextDayISO)})",
                                maxLines = 1,
                                softWrap = false,
                            )
                        }
                    }
                }
            }
        }

        // Overlaid non-shifting loading hairline for loud searches
        RtrRevalidateHairline(
            visible = planner.loading,
            immediate = true,
            modifier = Modifier.align(Alignment.TopCenter),
        )

        // Floating deferred update / rollover / re-sort pills (always visible while scrolled)
        RtrFloatingPillOverlay(
            visible = hasFloatingPill,
            modifier = Modifier.align(Alignment.BottomCenter),
        ) {
            if (planner.dayRolloverPending) {
                RtrDeferredUpdatePill(
                    text = strings.newDayRollover,
                    onClick = { controller.dismissDayRolloverAndJumpNow() },
                )
            }
            if (planner.hasDeferredLiveUpdate) {
                RtrDeferredUpdatePill(
                    text = strings.liveUpdateApply,
                    onClick = { controller.applyDeferredLiveUpdate() },
                )
            }
            if (rankingsPendingResort) {
                RtrDeferredUpdatePill(
                    text = strings.rankingsUpdatedResort,
                    onClick = {
                        freezeRef.key = freezeKey
                        freezeRef.ids = freshIds
                        sortTick += 1
                    },
                )
            }
        }
        }
    }

    // Options Modal Bottom Sheet
    if (optionsSheetOpen) {
        OptionsBottomSheet(
            search = search,
            hubWalks = uiState.prefs.hubWalks,
            showBoardingTips = uiState.prefs.showBoardingTips,
            onUpdateSearch = { controller.updateSearch(it) },
            onSetBoardingTips = { controller.setShowBoardingTips(it) },
            onResetHubWalk = { controller.resetHubWalk(it) },
            onClearAllHubWalks = { controller.clearAllHubWalks() },
            onDismiss = { optionsSheetOpen = false },
        )
    }

    // Date Picker Dialog
    if (datePickerOpen) {
        val datePickerState = rememberDatePickerState(initialSelectedDateMillis = planner.nowMs)
        DatePickerDialog(
            onDismissRequest = { datePickerOpen = false },
            confirmButton = {
                TextButton(
                    onClick = {
                        val ms = datePickerState.selectedDateMillis
                        if (ms != null) {
                            val picked = Instant.fromEpochMilliseconds(ms).toLocalDateTime(TimeZone.UTC).date.toString()
                            controller.updateSearch { it.copy(date = picked, winStart = null, winSpan = null) }
                        }
                        datePickerOpen = false
                    },
                ) {
                    Text("OK")
                }
            },
            dismissButton = {
                TextButton(onClick = { datePickerOpen = false }) { Text("Cancel") }
            },
        ) {
            DatePicker(state = datePickerState)
        }
    }

    // Time Picker Dialog
    if (timePickerOpen) {
        val curParsed = BerlinClock.parseHHMM(search.time) ?: BerlinClock.berlinCurrentMin(planner.nowMs)
        val timePickerState = rememberTimePickerState(
            initialHour = (curParsed / 60).coerceIn(0, 23),
            initialMinute = (curParsed % 60).coerceIn(0, 59),
            is24Hour = true,
        )
        AlertDialog(
            onDismissRequest = { timePickerOpen = false },
            title = { Text(if (search.timeMode == TimeMode.ARR) strings.arriveByLabel else strings.departureLabel) },
            text = { TimePicker(state = timePickerState) },
            confirmButton = {
                TextButton(
                    onClick = {
                        val hh = timePickerState.hour.toString().padStart(2, '0')
                        val mm = timePickerState.minute.toString().padStart(2, '0')
                        controller.updateSearch { it.copy(time = "$hh:$mm", winStart = null, winSpan = null) }
                        timePickerOpen = false
                    },
                ) {
                    Text("Set time")
                }
            },
            dismissButton = {
                Row {
                    if (search.time != null) {
                        TextButton(
                            onClick = {
                                controller.updateSearch {
                                    it.copy(time = null, timeMode = TimeMode.DEP, winStart = null, winSpan = null)
                                }
                                timePickerOpen = false
                            },
                        ) {
                            Text(if (isToday) "Now" else "Clear")
                        }
                    }
                    TextButton(onClick = { timePickerOpen = false }) { Text("Cancel") }
                }
            },
        )
    }

    // S2-01: Save Commute Corridor Dialog
    if (saveCorridorDialogOpen) {
        val activeFrom = (search.from ?: routeData?.originName ?: DEFAULT_FROM).trim()
        val activeTo = (search.to ?: routeData?.destName ?: DEFAULT_TO).trim()
        val defaultLabel = "${StationUtils.shortHubName(activeFrom)} → ${StationUtils.shortHubName(activeTo)}"
        var corridorLabel by remember(activeFrom, activeTo) { mutableStateOf(defaultLabel) }
        AlertDialog(
            onDismissRequest = { saveCorridorDialogOpen = false },
            title = { Text("Save commute corridor") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = "$activeFrom → $activeTo",
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                    )
                    OutlinedTextField(
                        value = corridorLabel,
                        onValueChange = { corridorLabel = it },
                        label = { Text("Corridor label") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        controller.saveCurrentCorridor(corridorLabel)
                        saveCorridorDialogOpen = false
                    },
                ) {
                    Text("Save")
                }
            },
            dismissButton = {
                TextButton(onClick = { saveCorridorDialogOpen = false }) { Text("Cancel") }
            },
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun PlannerSearchCard(
    search: PlannerSearch,
    isCollapsed: Boolean,
    canCollapse: Boolean,
    fromAc: AutocompleteUiState,
    toAc: AutocompleteUiState,
    recentSearches: List<RecentSearchEntry>,
    hubWalks: Map<String, HubWalkOverride>,
    showBoardingTips: Boolean,
    nearestLoadingSide: String?,
    nearestError: String?,
    berlinDate: String,
    onExpandToggle: (Boolean) -> Unit,
    onQueryStations: (String, String) -> Unit,
    onPickNearest: (String) -> Unit,
    onSwap: () -> Unit,
    onOpenDatePicker: () -> Unit,
    onOpenTimePicker: () -> Unit,
    onOpenOptions: () -> Unit,
    onOpenModeB: () -> Unit,
    onUpdateSearch: ((PlannerSearch) -> PlannerSearch) -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    val rtr = LocalRtrColors.current
    val strings = LocalRtrStrings.current

    var fromText by remember(search.from) { mutableStateOf(search.from ?: DEFAULT_FROM) }
    var toText by remember(search.to) { mutableStateOf(search.to ?: DEFAULT_TO) }
    var activeAcSide by remember { mutableStateOf<String?>(null) }
    var swapRotated by remember { mutableStateOf(false) }
    val swapAngle by animateFloatAsState(
        targetValue = if (swapRotated) 180f else 0f,
        animationSpec = rtrSpring(),
    )

    if (isCollapsed) {
        val fromShort = StationUtils.shortHubName(fromText)
        val toShort = StationUtils.shortHubName(toText)
        val isToday = (search.date ?: berlinDate) == berlinDate
        val whenSummary = buildString {
            append(if (isToday) "Today" else BerlinClock.fmtDayLabel(search.date ?: berlinDate))
            append(", ")
            append(
                when {
                    search.timeMode == TimeMode.ARR -> "Arrive ${search.time ?: "18:00"}"
                    !search.time.isNullOrBlank() -> search.time
                    else -> "Now"
                }
            )
        }
        val modeTxt = (search.mode ?: TicketMode.FLEX).let {
            when (it) {
                TicketMode.FLEX -> "Flexpreis"
                TicketMode.SPARPREIS -> "Sparpreis"
                TicketMode.REGIONAL -> "Deutschlandticket"
            }
        }
        val collapsedMaxLines = if (LocalDensity.current.fontScale >= 1.25f) 2 else 1
        Surface(
            onClick = { onExpandToggle(true) },
            shape = RoundedCornerShape(RtrTokens.CardRadius),
            color = rtr.cardSurface,
            border = BorderStroke(1.dp, rtr.cardBorder),
            modifier = Modifier
                .fillMaxWidth()
                .defaultMinSize(minHeight = 56.dp),
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Icon(RtrIcons.Search, contentDescription = null, tint = cs.primary, modifier = Modifier.size(20.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "$fromShort → $toShort",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = collapsedMaxLines,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = "$whenSummary · $modeTxt · ${if (search.fastest != false) "Fastest" else "All trains"}",
                        style = MaterialTheme.typography.bodySmall.tnum(),
                        color = cs.onSurfaceVariant,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                RtrCompactPillButton(
                    text = "Edit",
                    onClick = { onExpandToggle(true) },
                    minHeight = RtrTokens.CompactPillMinHeight,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                )
            }
        }
        return
    }

    Surface(
        shape = RoundedCornerShape(RtrTokens.CardRadius),
        color = rtr.cardSurface,
        border = BorderStroke(1.dp, rtr.cardBorder),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(strings.editTrip, style = MaterialTheme.typography.titleSmall)
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    TextButton(onClick = onOpenModeB) {
                        Icon(RtrIcons.MyLocation, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("On a train?")
                    }
                    if (canCollapse) {
                        TextButton(onClick = { onExpandToggle(false) }) {
                            Text(strings.doneLabel)
                        }
                    }
                }
            }

            // From input + Nearest station chip
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedTextField(
                    value = fromText,
                    onValueChange = {
                        fromText = it
                        activeAcSide = "from"
                        onQueryStations("from", it)
                    },
                    label = { Text(strings.fromLabel) },
                    placeholder = { Text(strings.originPlaceholder) },
                    singleLine = true,
                    trailingIcon = {
                        if (fromText.isNotEmpty()) {
                            IconButton(
                                onClick = {
                                    fromText = ""
                                    activeAcSide = "from"
                                    onQueryStations("from", "")
                                },
                            ) {
                                Icon(RtrIcons.Close, contentDescription = "Clear origin")
                            }
                        }
                    },
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                    keyboardActions = KeyboardActions(onSearch = {
                        activeAcSide = null
                        onUpdateSearch { it.copy(from = fromText.trim().ifBlank { DEFAULT_FROM }, to = toText.trim().ifBlank { DEFAULT_TO }, winStart = null, winSpan = null) }
                    }),
                    modifier = Modifier.weight(1f),
                )
                FilledTonalIconButton(
                    onClick = {
                        swapRotated = !swapRotated
                        val oldFrom = fromText
                        fromText = toText
                        toText = oldFrom
                        activeAcSide = null
                        onSwap()
                    },
                    modifier = Modifier
                        .size(48.dp)
                        .semantics { contentDescription = strings.swapStationsLabel },
                ) {
                    Icon(
                        RtrIcons.SwapVert,
                        contentDescription = null,
                        modifier = Modifier.rotate(swapAngle),
                    )
                }
            }

            // Nearest station GPS quick-pick chip
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                FilterChip(
                    selected = false,
                    enabled = nearestLoadingSide == null,
                    onClick = { onPickNearest("from") },
                    leadingIcon = {
                        if (nearestLoadingSide == "from") {
                            CircularProgressIndicator(modifier = Modifier.size(14.dp), strokeWidth = 2.dp)
                        } else {
                            Icon(RtrIcons.MapPin, contentDescription = null, modifier = Modifier.size(16.dp))
                        }
                    },
                    label = {
                        Text(if (nearestLoadingSide == "from") strings.searchingNearestStation else "${strings.nearestStationChip} (From)")
                    },
                )
            }

            if (nearestError != null) {
                Text(nearestError, style = MaterialTheme.typography.bodySmall, color = rtr.bad)
            }

            // From Autocomplete dropdown
            AnimatedVisibility(visible = activeAcSide == "from") {
                StationSuggestionList(
                    queryText = fromText,
                    acState = fromAc,
                    recentSearches = recentSearches,
                    onPickStation = { name ->
                        fromText = name
                        activeAcSide = null
                        onUpdateSearch { it.copy(from = name, winStart = null, winSpan = null) }
                    },
                    onPickRoute = { f, t ->
                        fromText = f
                        toText = t
                        activeAcSide = null
                        onUpdateSearch { it.copy(from = f, to = t, winStart = null, winSpan = null) }
                    },
                )
            }

            // To input
            OutlinedTextField(
                value = toText,
                onValueChange = {
                    toText = it
                    activeAcSide = "to"
                    onQueryStations("to", it)
                },
                label = { Text(strings.toLabel) },
                placeholder = { Text(strings.destinationPlaceholder) },
                singleLine = true,
                trailingIcon = {
                    if (toText.isNotEmpty()) {
                        IconButton(
                            onClick = {
                                toText = ""
                                activeAcSide = "to"
                                onQueryStations("to", "")
                            },
                        ) {
                            Icon(RtrIcons.Close, contentDescription = "Clear destination")
                        }
                    }
                },
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                keyboardActions = KeyboardActions(onSearch = {
                    activeAcSide = null
                    onUpdateSearch { it.copy(from = fromText.trim().ifBlank { DEFAULT_FROM }, to = toText.trim().ifBlank { DEFAULT_TO }, winStart = null, winSpan = null) }
                }),
                modifier = Modifier.fillMaxWidth(),
            )

            AnimatedVisibility(visible = activeAcSide == "to") {
                StationSuggestionList(
                    queryText = toText,
                    acState = toAc,
                    recentSearches = recentSearches,
                    onPickStation = { name ->
                        toText = name
                        activeAcSide = null
                        onUpdateSearch { it.copy(to = name, winStart = null, winSpan = null) }
                    },
                    onPickRoute = { f, t ->
                        fromText = f
                        toText = t
                        activeAcSide = null
                        onUpdateSearch { it.copy(from = f, to = t, winStart = null, winSpan = null) }
                    },
                )
            }

            // Date / Time / Dep|Arr
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedButton(
                    onClick = onOpenDatePicker,
                    modifier = Modifier.defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                ) {
                    Text(
                        text = if ((search.date ?: berlinDate) == berlinDate) "Today" else BerlinClock.fmtDayLabel(search.date!!),
                        style = MaterialTheme.typography.labelLarge.tnum(),
                    )
                }
                OutlinedButton(
                    onClick = onOpenTimePicker,
                    modifier = Modifier.defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                ) {
                    val tTxt = when {
                        !search.time.isNullOrBlank() -> search.time!!
                        (search.date ?: berlinDate) == berlinDate -> "Now"
                        else -> "05:00"
                    }
                    Text(tTxt, style = MaterialTheme.typography.labelLarge.tnum())
                }
                val timeMode = search.timeMode ?: TimeMode.DEP
                SingleChoiceSegmentedButtonRow {
                    SegmentedButton(
                        selected = timeMode == TimeMode.DEP,
                        onClick = {
                            onUpdateSearch { it.copy(timeMode = TimeMode.DEP, winStart = null, winSpan = null) }
                        },
                        shape = SegmentedButtonDefaults.itemShape(index = 0, count = 2),
                    ) { Text("Dep") }
                    SegmentedButton(
                        selected = timeMode == TimeMode.ARR,
                        onClick = {
                            val fallbackTime = search.time ?: "18:00"
                            onUpdateSearch { it.copy(timeMode = TimeMode.ARR, time = fallbackTime, winStart = null, winSpan = null) }
                        },
                        shape = SegmentedButtonDefaults.itemShape(index = 1, count = 2),
                    ) { Text("Arr") }
                }
            }

            val styleLbl = PlannerDomain.effectiveStyleParams(search).style.label
            val extraWalk = if (hubWalks.isNotEmpty()) " · ${hubWalks.size} walks" else ""
            val tipsNote = if (!showBoardingTips) " · No tips" else ""
            val optionsLabel = "$styleLbl$extraWalk$tipsNote"
            val fontScaleActions = LocalDensity.current.fontScale
            val triggerSearch = {
                activeAcSide = null
                onUpdateSearch {
                    it.copy(
                        from = fromText.trim().ifBlank { DEFAULT_FROM },
                        to = toText.trim().ifBlank { DEFAULT_TO },
                        winStart = null,
                        winSpan = null,
                    )
                }
            }

            BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
                val stackActions = fontScaleActions >= 1.25f && maxWidth < 340.dp
                if (stackActions) {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        OutlinedButton(
                            onClick = onOpenOptions,
                            contentPadding = RtrTokens.PrimaryButtonPadding,
                            modifier = Modifier
                                .fillMaxWidth()
                                .defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                        ) {
                            Icon(RtrIcons.Tune, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(optionsLabel, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }
                        Button(
                            onClick = triggerSearch,
                            contentPadding = RtrTokens.PrimaryButtonPadding,
                            modifier = Modifier
                                .fillMaxWidth()
                                .defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                        ) {
                            Icon(RtrIcons.Search, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(strings.searchCta, maxLines = 1, softWrap = false)
                        }
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        OutlinedButton(
                            onClick = onOpenOptions,
                            contentPadding = RtrTokens.PrimaryButtonPadding,
                            modifier = Modifier
                                .weight(1f)
                                .defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                        ) {
                            Icon(RtrIcons.Tune, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(optionsLabel, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }
                        Button(
                            onClick = triggerSearch,
                            contentPadding = RtrTokens.PrimaryButtonPadding,
                            modifier = Modifier.defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                        ) {
                            Icon(RtrIcons.Search, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(strings.searchCta, maxLines = 1, softWrap = false)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun StationSuggestionList(
    queryText: String,
    acState: AutocompleteUiState,
    recentSearches: List<RecentSearchEntry>,
    onPickStation: (String) -> Unit,
    onPickRoute: (String, String) -> Unit,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    Surface(
        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
        color = rtr.cardAltSurface,
        border = BorderStroke(1.dp, rtr.cardBorder),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column {
            val trimmed = queryText.trim()
            if (trimmed.length < 2) {
                if (recentSearches.isNotEmpty()) {
                    Text(
                        "Recent routes",
                        style = MaterialTheme.typography.labelSmall,
                        color = cs.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    )
                    recentSearches.take(3).forEach { rec ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { onPickRoute(rec.from, rec.to) }
                                .padding(horizontal = 12.dp, vertical = 10.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text("${StationUtils.shortHubName(rec.from)} → ${StationUtils.shortHubName(rec.to)}", style = MaterialTheme.typography.bodyMedium)
                            Text("Recent", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                        }
                        HorizontalDivider()
                    }
                }
                Text(
                    "Popular routes",
                    style = MaterialTheme.typography.labelSmall,
                    color = cs.onSurfaceVariant,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                )
                POPULAR_ROUTES.forEach { r ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { onPickRoute(r.from, r.to) }
                            .padding(horizontal = 12.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Text(r.label, style = MaterialTheme.typography.bodyMedium)
                        Text("Popular", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                    }
                    HorizontalDivider()
                }
            } else if (acState.loading) {
                Row(
                    modifier = Modifier.padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                    Text("Searching stations…", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                }
            } else if (acState.items.isEmpty() && acState.hasSearched) {
                Text(
                    "No stations found",
                    style = MaterialTheme.typography.bodySmall,
                    color = cs.onSurfaceVariant,
                    modifier = Modifier.padding(12.dp),
                )
            } else {
                acState.items.forEach { st ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { onPickStation(st.name) }
                            .padding(horizontal = 12.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Text(st.name, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                        Text("${st.dailyDepartures} deps/day", style = MaterialTheme.typography.bodySmall.tnum(), color = cs.onSurfaceVariant)
                    }
                    HorizontalDivider()
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun OptionsBottomSheet(
    search: PlannerSearch,
    hubWalks: Map<String, HubWalkOverride>,
    showBoardingTips: Boolean,
    onUpdateSearch: ((PlannerSearch) -> PlannerSearch) -> Unit,
    onSetBoardingTips: (Boolean) -> Unit,
    onResetHubWalk: (String) -> Unit,
    onClearAllHubWalks: () -> Unit,
    onDismiss: () -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current
    val effStyle = PlannerDomain.effectiveStyleParams(search)
    val pace = PlannerDomain.resolveWalkPace(search)
    val mode = search.mode ?: TicketMode.FLEX
    val transfers = search.transfers

    val sheetState = rememberBottomSheetState(
        initialValue = SheetValue.Hidden,
        enabledValues = setOf(SheetValue.Hidden, SheetValue.Expanded),
    )
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 18.dp, vertical = 8.dp)
                .navigationBarsPadding(),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(strings.optionsLabel, style = MaterialTheme.typography.titleLarge)
                TextButton(onClick = onDismiss) { Text(strings.doneLabel) }
            }

            // Ticket mode
            Text(strings.ticketModeLabel, style = MaterialTheme.typography.titleSmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                TicketMode.entries.forEach { tm ->
                    FilterChip(
                        selected = mode == tm,
                        onClick = { onUpdateSearch { it.copy(mode = tm) } },
                        label = { Text(tm.label, maxLines = 1, softWrap = false) },
                    )
                }
            }

            // Max transfers
            Text(strings.maxTransfersLabel, style = MaterialTheme.typography.titleSmall)
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                listOf<Int?>(null, 0, 1, 2, 3).forEach { maxT ->
                    val lbl = when (maxT) {
                        null -> "Any"
                        0 -> "Direct only"
                        else -> "Max $maxT"
                    }
                    FilterChip(
                        selected = transfers == maxT,
                        onClick = { onUpdateSearch { it.copy(transfers = maxT) } },
                        label = { Text(lbl, style = MaterialTheme.typography.labelLarge.tnum(), maxLines = 1, softWrap = false) },
                    )
                }
            }

            // Walk pace
            Text(strings.walkPaceLabel, style = MaterialTheme.typography.titleSmall)
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                WalkPace.entries.forEach { wp ->
                    val selected = pace == wp
                    FilterChip(
                        selected = selected,
                        onClick = { onUpdateSearch { it.copy(pace = wp, walk = 0) } },
                        leadingIcon = if (selected) {
                            { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                        } else null,
                        label = {
                            Text(
                                when (wp) {
                                    WalkPace.FAST -> "Fast"
                                    WalkPace.NORMAL -> "Normal"
                                    WalkPace.RELAXED3 -> "+3m"
                                    WalkPace.RELAXED5 -> "+5m"
                                },
                                maxLines = 1,
                                softWrap = false,
                            )
                        },
                    )
                }
            }

            // Style preset
            Text(strings.resilienceStyleLabel, style = MaterialTheme.typography.titleSmall)
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                StylePreset.entries.forEach { st ->
                    val selected = effStyle.style == st
                    FilterChip(
                        selected = selected,
                        onClick = {
                            onUpdateSearch { it.copy(style = st, theta = st.theta, miss = st.missPenalty) }
                        },
                        leadingIcon = if (selected) {
                            { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                        } else null,
                        label = { Text(st.label, maxLines = 1, softWrap = false) },
                    )
                }
            }

            // Switches
            SwitchRow(
                label = strings.fastestOnlySwitch,
                checked = search.fastest != false,
                onCheckedChange = { c -> onUpdateSearch { it.copy(fastest = if (c) null else false) } },
            )
            SwitchRow(
                label = strings.delayShadowsSwitch,
                checked = search.shadows == true,
                onCheckedChange = { c -> onUpdateSearch { it.copy(shadows = if (c) true else null) } },
            )
            SwitchRow(
                label = strings.boardingTipsSwitch,
                checked = showBoardingTips,
                onCheckedChange = onSetBoardingTips,
            )

            // Fine-tune sliders
            val thetaState = remember(effStyle.theta) {
                SliderState(
                    value = effStyle.theta.toFloat().coerceIn(0f, 0.1f),
                    steps = 19,
                    trackRange = 0f..0.1f,
                )
            }
            val missState = remember(effStyle.miss) {
                SliderState(
                    value = effStyle.miss.toFloat().coerceIn(0f, 45f),
                    steps = 8,
                    trackRange = 0f..45f,
                )
            }
            val liveTheta = ((thetaState.value / 0.005f).roundToInt() * 0.005).coerceIn(0.0, 0.1)
            val liveMiss = ((missState.value / 5f).roundToInt() * 5).coerceIn(0, 45)
            Text(
                text = "Fine-tune risk (θ=${((liveTheta * 1000).roundToInt() / 1000.0)}, hassle=${liveMiss}m)",
                style = MaterialTheme.typography.titleSmall.tnum(),
            )
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Bad-day weight θ: ${((liveTheta * 1000).roundToInt() / 1000.0)}", style = MaterialTheme.typography.bodySmall.tnum())
                Slider(
                    state = thetaState,
                    onValueChange = { v ->
                        thetaState.value = v
                        val snapped = ((v / 0.005f).roundToInt() * 0.005).coerceIn(0.0, 0.1)
                        onUpdateSearch { it.copy(theta = snapped) }
                    },
                )
                Spacer(Modifier.height(4.dp))
                Text("Missed transfer hassle: +${liveMiss}m", style = MaterialTheme.typography.bodySmall.tnum())
                Slider(
                    state = missState,
                    onValueChange = { v ->
                        missState.value = v
                        val snapped = ((v / 5f).roundToInt() * 5).coerceIn(0, 45)
                        onUpdateSearch { it.copy(miss = snapped) }
                    },
                )
            }

            // Saved hub walks
            if (hubWalks.isNotEmpty()) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("Custom hub walks", style = MaterialTheme.typography.titleSmall)
                    TextButton(onClick = onClearAllHubWalks) { Text("Reset all") }
                }
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    hubWalks.forEach { (key, item) ->
                        FilterChip(
                            selected = true,
                            onClick = { onResetHubWalk(key) },
                            trailingIcon = { Icon(RtrIcons.Close, contentDescription = "Reset ${item.label}", modifier = Modifier.size(14.dp)) },
                            label = { Text("${item.label}: ${item.walkMin}m", style = MaterialTheme.typography.labelLarge.tnum(), maxLines = 1, softWrap = false) },
                        )
                    }
                }
            }

            Spacer(Modifier.height(16.dp))
        }
    }
}

@Composable
private fun SwitchRow(
    label: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onCheckedChange(!checked) }
            .padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(label, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f).padding(end = 12.dp))
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

@Composable
private fun BannerCard(
    text: String,
    isWarn: Boolean,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    Surface(
        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
        color = if (isWarn) rtr.warnContainer else rtr.cardAltSurface,
        border = if (isWarn) null else BorderStroke(1.dp, rtr.cardBorder),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier.padding(RtrTokens.InnerCardPadding),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.Top,
        ) {
            if (isWarn) {
                Icon(RtrIcons.Warning, contentDescription = null, tint = rtr.onWarnContainer, modifier = Modifier.size(16.dp))
            }
            Text(
                text = text,
                style = MaterialTheme.typography.bodySmall.tnum(),
                color = if (isWarn) rtr.onWarnContainer else cs.onSurfaceVariant,
            )
        }
    }
}
