package de.rtr.mobile.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.CascadeScenario
import de.rtr.mobile.domain.DeadlineBannerKind
import de.rtr.mobile.domain.DetailVerdictKind
import de.rtr.mobile.domain.ForecastDomain
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.RiskLevel
import de.rtr.mobile.domain.SemanticTone
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.TicketMode
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.domain.TripStops
import de.rtr.mobile.ui.charts.CascadeSection
import de.rtr.mobile.ui.charts.HistogramTab
import de.rtr.mobile.ui.charts.UnifiedHistograms
import de.rtr.mobile.ui.components.BadgeTone
import de.rtr.mobile.ui.components.BoardingGuidanceBox
import de.rtr.mobile.ui.components.BoardingPositionPill
import de.rtr.mobile.ui.components.PortionWarningNote
import de.rtr.mobile.ui.components.ProductPill
import de.rtr.mobile.ui.components.RtrCompactPillButton
import de.rtr.mobile.ui.components.RtrDeferredUpdatePill
import de.rtr.mobile.ui.components.RtrFloatingPillOverlay
import de.rtr.mobile.ui.components.RtrRevalidateHairline
import de.rtr.mobile.ui.components.TonalBadge
import de.rtr.mobile.ui.components.TrackBadge
import de.rtr.mobile.ui.components.formatFeedAge
import de.rtr.mobile.ui.components.liveFlashHighlight
import de.rtr.mobile.ui.components.rememberLiveFlashMap
import de.rtr.mobile.ui.components.semanticToneColors
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrAppUiState
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.rtrTween
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun ConnectionDetailScreen(
    depId: String,
    uiState: RtrAppUiState,
    controller: RtrAppController,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current

    val routeData = uiState.planner.routeData
    val search = uiState.planner.search
    val tripDate = search.date ?: uiState.planner.berlinDate
    val hubWalks = uiState.prefs.hubWalks
    val simOverrides = uiState.simOverrides

    val rawIt = remember(routeData?.itineraries, depId) {
        routeData?.itineraries?.firstOrNull { it.id == depId }
    }
    val it = remember(rawIt, simOverrides) {
        rawIt?.let { PlannerDomain.applyOptimisticSimCancel(it, simOverrides) }
    }

    var simOpen by remember { mutableStateOf(false) }
    var simLegIdx by remember { mutableStateOf(0) }
    var selectedTransferIdx by remember(depId) { mutableStateOf(0) }
    var selectedCaseId by remember(depId) { mutableStateOf("A") }
    var selectedHistOutcome by remember(depId) { mutableStateOf(0) }
    var showRare by remember(depId) { mutableStateOf(false) }
    var histTab by remember(depId) { mutableStateOf(HistogramTab.ARRIVAL) }
    val expandedInlineLegs = remember(depId) { mutableStateMapOf<Int, Boolean>() }
    val expandedTransfers = remember(depId) { mutableStateMapOf<Int, Boolean>() }
    val listState = rememberLazyListState()

    LaunchedEffect(simOpen) {
        if (simOpen) {
            listState.animateScrollToItem(0)
        }
    }

    LaunchedEffect(it?.id) {
        val tns = it?.transferNodes.orEmpty()
        if (tns.isNotEmpty()) {
            var worstIdx = 0
            var worstProb = 2.0
            tns.forEachIndexed { idx, tn ->
                val cp = tn.catchProb
                if (cp != null && cp < worstProb) {
                    worstProb = cp
                    worstIdx = idx
                }
            }
            selectedTransferIdx = worstIdx
        }
    }

    val hasOpenTransferDrawer = expandedTransfers.values.any { it }
    LaunchedEffect(simOpen, hasOpenTransferDrawer) {
        controller.setDeferLiveUpdate("detail-edit", simOpen || hasOpenTransferDrawer)
    }
    DisposableEffect(Unit) {
        onDispose { controller.setDeferLiveUpdate("detail-edit", false) }
    }

    val scenarios: List<CascadeScenario> = remember(it) {
        if (it == null) emptyList() else PlannerDomain.buildCascadeScenarios(it)
    }

    val hasSimCancel = simOverrides.values.any { o -> o.canceled }
    val isInfeasibleCustomWalk = it == null && !uiState.planner.loading && hubWalks.isNotEmpty() && !hasSimCancel
    val hasSim = simOverrides.isNotEmpty() || (uiState.liveOverlay?.simulatedTripIds?.isNotEmpty() == true)
    val dlMin = routeData?.deadlineMin
    val dlMode = dlMin != null
    val dlStr = if (dlMin != null) BerlinClock.fmtTime(dlMin) else ""
    val dlState = PlannerDomain.deadlineBannerState(routeData?.deadlineMin, routeData?.itineraries.orEmpty())
    val dlImpossible = dlState.kind == DeadlineBannerKind.IMPOSSIBLE
    val nowMin = BerlinClock.berlinCurrentMin(uiState.planner.nowMs)
    val activeDataDate = routeData?.date ?: tripDate
    val isDetailPast = if (it != null) PlannerDomain.isItineraryPast(it, activeDataDate, uiState.planner.berlinDate, nowMin) else false
    val isDetailInProgress = if (it != null) PlannerDomain.isItineraryInProgress(it, activeDataDate, uiState.planner.berlinDate, nowMin) else false
    val verdict = if (isInfeasibleCustomWalk) {
        null
    } else {
        PlannerDomain.detailVerdict(
            it = it,
            routeData = routeData,
            dlImpossible = dlImpossible,
            dlStr = dlStr,
            isPast = isDetailPast,
            isInProgress = isDetailInProgress,
        )
    }
    val fcLabel = if (it != null) ForecastDomain.forecastLabel(it) else ForecastDomain.forecastLabel(null)
    val isTrackingThis = uiState.tracking?.metadata?.depId == depId

    Column(modifier = modifier.fillMaxSize()) {
        Box(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.fillMaxWidth()) {
                TopAppBar(
                    windowInsets = WindowInsets(0, 0, 0, 0),
                    colors = TopAppBarDefaults.topAppBarColors(containerColor = rtr.cardSurface),
                    navigationIcon = {
                        IconButton(
                            onClick = onBack,
                            modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp),
                        ) {
                            Icon(RtrIcons.ArrowBack, contentDescription = strings.backToConnections)
                        }
                    },
                    title = {
                        val title = if (routeData != null) {
                            "${StationUtils.shortHubName(routeData.originName)} → ${StationUtils.shortHubName(routeData.destName)}"
                        } else {
                            strings.connectionDetailsTitle
                        }
                        Text(
                            title,
                            style = MaterialTheme.typography.titleMedium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    },
                    actions = {
                        if (it != null && it.legs.isNotEmpty()) {
                            val activeSim = simOpen || hasSim
                            RtrCompactPillButton(
                                text = strings.whatIfLabel,
                                onClick = { simOpen = !simOpen },
                                leadingIcon = RtrIcons.Bolt,
                                containerColor = if (activeSim) cs.primaryContainer else rtr.cardAltSurface,
                                contentColor = if (activeSim) cs.onPrimaryContainer else cs.onSurface,
                                border = BorderStroke(1.dp, if (activeSim) cs.primary else rtr.cardBorder),
                                minHeight = RtrTokens.CompactChipHeight,
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                                modifier = Modifier.padding(end = 8.dp),
                            )
                        }
                    },
                )
                HorizontalDivider(thickness = 1.dp, color = rtr.subtleDivider)
            }
            RtrRevalidateHairline(
                visible = uiState.planner.loading || uiState.planner.isRevalidating,
                immediate = uiState.planner.loading,
                modifier = Modifier.align(Alignment.BottomCenter),
            )
        }

        if (it == null || routeData == null) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(24.dp),
                contentAlignment = Alignment.Center,
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    if (uiState.planner.loading) {
                        CircularProgressIndicator()
                        Text("Loading route details…", style = MaterialTheme.typography.bodyMedium)
                    } else {
                        val msg = when {
                            hasSim && hasSimCancel ->
                                "This connection is canceled under your active what-if simulation."
                            hasSim ->
                                "This connection shifted out of the current window under your active what-if delay simulation."
                            hubWalks.isNotEmpty() ->
                                "Departure unavailable for the selected filters or custom walk times."
                            else -> "Departure unavailable for the selected filters."
                        }
                        Text(
                            msg,
                            style = MaterialTheme.typography.bodyMedium,
                            color = cs.onSurfaceVariant,
                            textAlign = TextAlign.Center,
                        )
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            if (hasSim) {
                                FilledTonalButton(onClick = { controller.clearSim() }) {
                                    Text("Reset simulation", maxLines = 1, softWrap = false)
                                }
                            }
                            if (hubWalks.isNotEmpty()) {
                                FilledTonalButton(onClick = { controller.clearAllHubWalks() }) {
                                    Text("Reset custom walks", maxLines = 1, softWrap = false)
                                }
                            }
                            OutlinedButton(onClick = onBack) {
                                Text(strings.backToConnections, maxLines = 1, softWrap = false)
                            }
                        }
                    }
                }
            }
            return
        }

        val hasRealLiveLeg = it.legs.any { lg ->
            val isSim = lg.tripId in simOverrides || lg.tripId in uiState.liveOverlay?.simulatedTripIds.orEmpty()
            !isSim && (
                lg.liveDelayMin != null || lg.liveDepDelayMin != null ||
                    lg.liveArrDelayMin != null || lg.liveUpstreamDelayMin != null || lg.liveCanceled
                )
        }
        val isCanceled = PlannerDomain.isItineraryCanceled(it)
        val cancelFlags = PlannerDomain.canceledTimeFlags(it)
        val fontScale = LocalDensity.current.fontScale
        val isCompactFont = fontScale >= 1.25f
        val screenHorizPad = if (isCompactFont) 10.dp else RtrTokens.ScreenPadding
        val okTone = when {
            isCanceled -> SemanticTone.BAD
            it.transfers == 0 -> SemanticTone.GOOD
            else -> PlannerDomain.connectionOkTone(it)
        }
        val (okBg, okFg) = semanticToneColors(okTone)
        val detailSimKey = remember(simOverrides) {
            PlannerDomain.serializeSimParam(simOverrides)
        }
        val isFutureTripDate = tripDate > uiState.planner.berlinDate
        val detailFlashValues = remember(
            it,
            isCanceled,
            uiState.tripCache,
            expandedInlineLegs.toMap(),
            tripDate,
        ) {
            buildMap {
                put("hero:canceled", if (isCanceled) "1" else "0")
                put("hero:ok", "${it.transfers}:${it.metrics.probNoMissedTransfer?.let { p -> (p * 100.0).roundToInt() } ?: -1}:$isCanceled")
                it.legs.forEachIndexed { li, lg ->
                    val dbDep = PlannerDomain.legDbDepDelay(lg)
                    val estDep = PlannerDomain.legEstDepDelay(lg)
                    val dbArr = PlannerDomain.legDbArrDelay(lg)
                    val estArr = PlannerDomain.legEstArrDelay(lg)
                    put("ep:$li:canceled", if (lg.liveCanceled) "1" else "0")
                    put("ep:$li:dep", "${dbDep ?: ""}:${if (dbDep == null) estDep else ""}")
                    put("ep:$li:dep:est", "$estDep")
                    put("ep:$li:arr", "${dbArr ?: ""}:${if (dbArr == null) estArr else ""}")
                    put("ep:$li:arr:est", "$estArr")
                    put("ep:$li:dep:track", "${lg.depTrack.orEmpty()}:${PlannerDomain.legTrackChanged(lg).dep}")
                    put("ep:$li:arr:track", "${lg.arrTrack.orEmpty()}:${PlannerDomain.legTrackChanged(lg).arr}")
                    if (expandedInlineLegs[li] == true) {
                        val entry = uiState.tripCache[TripStops.tripCacheKey(lg.tripId, tripDate)]?.data
                        entry?.stops?.forEach { st ->
                            val stopDb = (st.liveArrDelayMin ?: st.liveDelayMin)?.roundToInt()
                            val stopEst = (st.expectedArrDelayMin ?: st.expectedDelayMin ?: 0.0).roundToInt()
                            put("stop:${lg.tripId}:${st.seq}:db", "${stopDb ?: ""}")
                            put("stop:${lg.tripId}:${st.seq}:est", "$stopEst")
                            put("stop:${lg.tripId}:${st.seq}:track", "${st.track.orEmpty()}:${st.trackChanged == true}")
                            put("stop:${lg.tripId}:${st.seq}:skipped", if (st.liveCanceled) "1" else "0")
                        }
                    }
                }
            }
        }
        val detailFlashMap = rememberLiveFlashMap(
            resetKey = "$depId|$tripDate|$detailSimKey",
            values = detailFlashValues,
        )
        fun dTok(key: String): Int = detailFlashMap[key] ?: 0

        val bootIdKey = uiState.worldMeta?.bootId
        val ttGenKey = uiState.worldMeta?.ttGen
        val fcGenKey = uiState.worldMeta?.forecastGen
        val overlayGenKey = if (isFutureTripDate) null else uiState.worldMeta?.overlayGen
        val inlineWorldRef = remember(depId, tripDate) {
            object {
                var bootId: String? = bootIdKey
                var ttGen: Long? = ttGenKey
                var fcGen: Long? = fcGenKey
            }
        }
        LaunchedEffect(bootIdKey, ttGenKey, fcGenKey, overlayGenKey, depId, tripDate) {
            val semanticChanged = (inlineWorldRef.bootId != null && inlineWorldRef.bootId != bootIdKey) ||
                (inlineWorldRef.ttGen != null && inlineWorldRef.ttGen != ttGenKey) ||
                (inlineWorldRef.fcGen != null && inlineWorldRef.fcGen != fcGenKey)
            inlineWorldRef.bootId = bootIdKey
            inlineWorldRef.ttGen = ttGenKey
            inlineWorldRef.fcGen = fcGenKey
            if (bootIdKey == null && overlayGenKey == null && !semanticChanged) return@LaunchedEffect
            expandedInlineLegs.entries.forEach { (li, open) ->
                if (open) {
                    val lg = it.legs.getOrNull(li) ?: return@forEach
                    controller.loadTrip(
                        tripId = lg.tripId,
                        date = tripDate,
                        force = false,
                        fromId = lg.fromId,
                        toId = lg.toId,
                        bypassOverlayCheck = semanticChanged,
                    )
                }
            }
        }

        val hasDeferredPill = uiState.planner.hasDeferredLiveUpdate

        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
        LazyColumn(
            state = listState,
            contentPadding = PaddingValues(
                start = screenHorizPad,
                top = RtrTokens.ScreenPadding,
                end = screenHorizPad,
                bottom = when {
                    uiState.tracking != null -> 96.dp
                    hasDeferredPill -> 76.dp
                    else -> 20.dp
                },
            ),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            modifier = Modifier.fillMaxSize(),
        ) {
            // What-if simulator drawer
            if (hasSim || simOpen) {
                item(key = "sim-drawer") {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        color = rtr.warnContainer.copy(alpha = 0.55f),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            if (!simOpen) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(
                                        "What-if simulation active (${simOverrides.size})",
                                        style = MaterialTheme.typography.titleSmall.tnum(),
                                        color = rtr.onWarnContainer,
                                        modifier = Modifier.weight(1f).padding(end = 8.dp),
                                    )
                                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                        RtrCompactPillButton(
                                            text = "Edit",
                                            onClick = { simOpen = true },
                                            containerColor = cs.surface.copy(alpha = if (rtr.isDark) 0.25f else 0.55f),
                                            contentColor = rtr.onWarnContainer,
                                            border = BorderStroke(1.dp, rtr.onWarnContainer.copy(alpha = 0.3f)),
                                            minHeight = 32.dp,
                                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                        )
                                        RtrCompactPillButton(
                                            text = "Reset",
                                            onClick = { controller.clearSim() },
                                            containerColor = cs.surface.copy(alpha = if (rtr.isDark) 0.25f else 0.55f),
                                            contentColor = rtr.onWarnContainer,
                                            border = BorderStroke(1.dp, rtr.onWarnContainer.copy(alpha = 0.3f)),
                                            minHeight = 32.dp,
                                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                        )
                                    }
                                }
                            } else {
                                Text(
                                    "Simulate live delay or cancellation on leg:",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = rtr.onWarnContainer,
                                )
                                if (it.legs.size > 1) {
                                    Row(
                                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    ) {
                                        it.legs.forEachIndexed { li, lg ->
                                            FilterChip(
                                                selected = li == simLegIdx,
                                                onClick = { simLegIdx = li },
                                                label = { Text(TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)) },
                                            )
                                        }
                                    }
                                }
                                val simLeg = it.legs.getOrNull(simLegIdx.coerceIn(0, it.legs.lastIndex))
                                if (simLeg != null) {
                                    val legName = TransitProductHelper.formatTrainLabel(simLeg.routeShort, simLeg.trainCat)
                                    val activeOv = simOverrides[simLeg.tripId]
                                    FlowRow(
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        verticalArrangement = Arrangement.spacedBy(6.dp),
                                    ) {
                                        FilterChip(
                                            selected = activeOv != null && !activeOv.canceled && activeOv.delayMin == 15,
                                            onClick = { controller.injectDisruption(simLeg.tripId, 15, false) },
                                            label = { Text("+15m") },
                                        )
                                        FilterChip(
                                            selected = activeOv != null && !activeOv.canceled && activeOv.delayMin == 30,
                                            onClick = { controller.injectDisruption(simLeg.tripId, 30, false) },
                                            label = { Text("+30m") },
                                        )
                                        FilterChip(
                                            selected = activeOv?.canceled == true,
                                            onClick = { controller.injectDisruption(simLeg.tripId, 0, true) },
                                            label = { Text("Cancel leg") },
                                        )
                                        if (hasSim) {
                                            OutlinedButton(onClick = { controller.clearSim() }) {
                                                Text("Reset")
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ZONE 1: Hero Summary Card
            item(key = "hero-card") {
                Surface(
                    shape = RoundedCornerShape(RtrTokens.CardRadius),
                    color = rtr.cardSurface,
                    border = BorderStroke(1.dp, rtr.cardBorder),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(if (isCompactFont) 10.dp else RtrTokens.CardPadding),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        if (isCanceled) {
                            Surface(
                                shape = RoundedCornerShape(10.dp),
                                color = rtr.badContainer,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .liveFlashHighlight(dTok("hero:canceled"), cornerRadius = 10.dp, maxAlpha = 0.2f, tintOverride = rtr.bad),
                            ) {
                                Row(
                                    modifier = Modifier.padding(10.dp),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Icon(RtrIcons.Warning, contentDescription = null, tint = rtr.onBadContainer, modifier = Modifier.size(16.dp))
                                    Text(
                                        text = PlannerDomain.canceledReasonCopy(it, simOverrides).label,
                                        style = MaterialTheme.typography.bodySmall,
                                        color = rtr.onBadContainer,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                }
                            }
                        }

                        // Verdict + on-plan pill
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                            itemVerticalAlignment = Alignment.CenterVertically,
                        ) {
                            if (verdict != null) {
                                val vTone = when (verdict.kind) {
                                    DetailVerdictKind.BEST -> BadgeTone.BRAND
                                    DetailVerdictKind.GOOD -> BadgeTone.GOOD
                                    DetailVerdictKind.WARN -> BadgeTone.MID
                                }
                                TonalBadge(
                                    text = verdict.text,
                                    tone = vTone,
                                    leadingSparkle = verdict.kind == DetailVerdictKind.BEST,
                                )
                            }
                            if (!isCanceled && it.hasDelayedEarlierCatch == true) {
                                TonalBadge("Late catch", BadgeTone.MID)
                            }
                            val okTxt = when {
                                isCanceled -> "Canceled"
                                it.transfers == 0 -> "Direct train"
                                it.metrics.probNoMissedTransfer != null -> "${PlannerDomain.pct(it.metrics.probNoMissedTransfer)} on plan"
                                else -> fcLabel.short
                            }
                            Surface(
                                shape = RoundedCornerShape(RtrTokens.PillRadius),
                                color = okBg,
                                modifier = Modifier.liveFlashHighlight(dTok("hero:ok"), cornerRadius = RtrTokens.PillRadius, maxAlpha = 0.28f),
                            ) {
                                Text(
                                    text = okTxt,
                                    style = MaterialTheme.typography.labelMedium.tnum(),
                                    color = okFg,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    softWrap = false,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                )
                            }
                        }

                        // Hero Times
                        Column {
                            val timeHeadline = if (isCanceled) {
                                "${BerlinClock.fmtTime(it.depMin)} → ${BerlinClock.fmtTime(it.scheduledArrMin)}"
                            } else if (it.metrics.expectedArrMin != null) {
                                "${BerlinClock.fmtTime(PlannerDomain.itinEstDepMin(it))} → ~${BerlinClock.fmtTime(it.metrics.expectedArrMin)}"
                            } else {
                                "${BerlinClock.fmtTime(PlannerDomain.itinEstDepMin(it))} → ${BerlinClock.fmtTime(it.scheduledArrMin)}"
                            }
                            Text(
                                text = timeHeadline,
                                style = MaterialTheme.typography.headlineSmall.tnum(),
                                textDecoration = if (isCanceled && cancelFlags.strikeArr) TextDecoration.LineThrough else null,
                            )
                            Text(
                                text = "sched ${BerlinClock.fmtTime(it.depMin)}–${BerlinClock.fmtTime(it.scheduledArrMin)} · ${BerlinClock.fmtDur(PlannerDomain.itinPlanDur(it))} ${if (it.hasDelayedEarlierCatch == true) "live plan" else "plan"}",
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = cs.onSurfaceVariant,
                            )
                        }

                        if (!isCanceled && !fcLabel.hasMetrics && it.metrics.hasForecast != true && it.transfers > 0) {
                            Surface(
                                shape = RoundedCornerShape(RtrTokens.StripRadius),
                                color = rtr.cardAltSurface,
                                border = BorderStroke(1.dp, rtr.cardBorder),
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Row(
                                    modifier = Modifier.padding(10.dp),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    Icon(RtrIcons.Warning, contentDescription = null, modifier = Modifier.size(16.dp), tint = cs.onSurfaceVariant)
                                    Text(fcLabel.long, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                                }
                            }
                        }

                        // Unified 3-Column KPI Strip
                        if (!isCanceled) {
                            Surface(
                                shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                                color = rtr.cardAltSurface,
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(IntrinsicSize.Min),
                                ) {
                                    KpiColumn(
                                        label = if (it.metrics.expectedDurationMin != null) "Expected" else "Planned",
                                        value = BerlinClock.fmtDur(it.metrics.expectedDurationMin ?: PlannerDomain.itinPlanDur(it)),
                                        sub = it.metrics.expectedArrMin?.let { arr ->
                                            val arrInt = arr.roundToInt()
                                            if (arrInt !in 0..1439 || isCompactFont) "~${BerlinClock.fmtTime(arr)}" else "arr ~${BerlinClock.fmtTime(arr)}"
                                        } ?: "sched ${BerlinClock.fmtTime(it.scheduledArrMin)}",
                                        modifier = Modifier.weight(1f).fillMaxHeight(),
                                    )
                                    VerticalDivider(
                                        thickness = 1.dp,
                                        color = rtr.subtleDivider,
                                        modifier = Modifier.fillMaxHeight().padding(vertical = 8.dp),
                                    )
                                    KpiColumn(
                                        label = "Worst 10%",
                                        value = it.metrics.cvar90DurationMin?.let { d -> BerlinClock.fmtDur(d) } ?: "—",
                                        sub = it.metrics.cvar90ArrMin?.let { arr ->
                                            val arrInt = arr.roundToInt()
                                            if (arrInt !in 0..1439 || isCompactFont) "~${BerlinClock.fmtTime(arr)}" else "arr ~${BerlinClock.fmtTime(arr)}"
                                        } ?: fcLabel.short,
                                        modifier = Modifier.weight(1f).fillMaxHeight(),
                                    )
                                    VerticalDivider(
                                        thickness = 1.dp,
                                        color = rtr.subtleDivider,
                                        modifier = Modifier.fillMaxHeight().padding(vertical = 8.dp),
                                    )
                                    val deltaSub = it.metrics.deltaVsFastestMin?.let { d ->
                                        val txt = BerlinClock.fmtDelta(d)
                                        if (txt == "Fastest") "Fastest" else txt
                                    }
                                    KpiColumn(
                                        label = if (dlMode) "By $dlStr" else "On time",
                                        value = if (dlMode) {
                                            PlannerDomain.pct1(PlannerDomain.targetProb(it, routeData))
                                        } else {
                                            it.metrics.probOnTime15m?.let { p -> PlannerDomain.pct(p) } ?: "—"
                                        },
                                        sub = if (dlMode) {
                                            deltaSub ?: "—"
                                        } else if (deltaSub != null) {
                                            "≤15m · $deltaSub"
                                        } else {
                                            "≤15m"
                                        },
                                        modifier = Modifier.weight(1f).fillMaxHeight(),
                                    )
                                }
                            }

                            // Passenger rights KPIs (Zugbindung & Fahrgastrechte)
                            val pZug = it.metrics.probZugbindungLifted20m
                            val pFgr = it.metrics.probFahrgastrechte60m
                            if ((pZug != null && pZug >= 0.01) || (pFgr != null && pFgr >= 0.01)) {
                                FlowRow(
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    if (pZug != null && pZug >= 0.01) {
                                        TonalBadge(
                                            text = "Zugbindung lifted (≥20m): ${PlannerDomain.pct(pZug)}",
                                            tone = BadgeTone.MID,
                                        )
                                    }
                                    if (pFgr != null && pFgr >= 0.01) {
                                        TonalBadge(
                                            text = "Fahrgastrechte (≥60m): ${PlannerDomain.pct(pFgr)}",
                                            tone = BadgeTone.BAD,
                                        )
                                    }
                                }
                            }
                        }

                        if (it.bottleneckWarnings.isNotEmpty()) {
                            TonalBadge(
                                text = it.bottleneckWarnings.joinToString(" · "),
                                tone = BadgeTone.MID,
                            )
                        }

                        // Primary CTA: Track this trip (starts foreground GPS tracking on user tap)
                        if (!isCanceled) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Button(
                                    onClick = {
                                        if (isTrackingThis) {
                                            val firstTripId = it.legs.firstOrNull()?.tripId
                                            if (firstTripId != null) {
                                                controller.openTripTrajectory(it.id, firstTripId, tripDate)
                                            }
                                        } else {
                                            controller.startTrackingItinerary(it)
                                            val firstTripId = it.legs.firstOrNull()?.tripId
                                            if (firstTripId != null) {
                                                controller.openTripTrajectory(it.id, firstTripId, tripDate)
                                            }
                                        }
                                    },
                                    contentPadding = RtrTokens.PrimaryButtonPadding,
                                    modifier = Modifier
                                        .weight(1f)
                                        .defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                                ) {
                                    Icon(RtrIcons.MyLocation, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(8.dp))
                                    Text(
                                        text = if (isTrackingThis) strings.liveTrackingLabel else strings.trackThisTripCta,
                                        maxLines = 1,
                                        softWrap = false,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                }
                                if (isTrackingThis) {
                                    OutlinedButton(
                                        onClick = { controller.stopTracking() },
                                        colors = ButtonDefaults.outlinedButtonColors(contentColor = rtr.bad),
                                        border = BorderStroke(1.dp, rtr.bad.copy(alpha = 0.55f)),
                                        contentPadding = RtrTokens.PrimaryButtonPadding,
                                        modifier = Modifier.defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                                    ) {
                                        Text(strings.stopShortLabel, maxLines = 1, softWrap = false)
                                    }
                                }
                            }
                        } else if (it.originCancelFallbacks.isNotEmpty() || it.legs.isNotEmpty()) {
                            val firstLeg = it.legs.firstOrNull()
                            if (firstLeg != null) {
                                FilledTonalButton(
                                    onClick = {
                                        controller.openRecoverySheet(
                                            stationId = firstLeg.fromId,
                                            stationName = firstLeg.fromName,
                                            scheduledTransferDepMin = firstLeg.depMin,
                                            fallbacks = emptyList(),
                                            planScheduledArrMin = it.scheduledArrMin,
                                            originCancelFallbacks = it.originCancelFallbacks,
                                            destName = it.legs.lastOrNull()?.toName,
                                            depId = it.id,
                                        )
                                    },
                                    contentPadding = RtrTokens.PrimaryButtonPadding,
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
                                ) {
                                    Text(strings.exploreRecoveryCta, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                }
                            }
                        }
                    }
                }
            }

            // ZONE 2: Calm Continuous Rail Spine (Option B + C hybrid)
            item(key = "itinerary-spine") {
                val spineHasOvernight = it.legs.any { lg ->
                    val dbDep = PlannerDomain.legDbDepDelay(lg) ?: 0
                    val dbArr = PlannerDomain.legDbArrDelay(lg) ?: 0
                    val simD = PlannerDomain.simulatedLegDelayMin(lg, simOverrides, uiState.liveOverlay?.simulatedTripIds.orEmpty())
                    val depEst = if (simD != null && simD > 0) max(PlannerDomain.legEstDepDelay(lg), simD) else PlannerDomain.legEstDepDelay(lg)
                    val arrEst = PlannerDomain.displayLegEstArrDelay(
                        lg = lg,
                        simDelayMin = simD,
                        isSingleDirectNoDb = it.transfers == 0 && it.legs.size == 1 && !lg.liveCanceled && PlannerDomain.legDbArrDelay(lg) == null,
                        heroExpectedArrMin = it.metrics.expectedArrMin,
                    )
                    lg.depMin !in 0..1439 ||
                        lg.arrMin !in 0..1439 ||
                        (lg.depMin + dbDep) !in 0..1439 ||
                        (lg.arrMin + dbArr) !in 0..1439 ||
                        (lg.depMin + depEst) !in 0..1439 ||
                        (lg.arrMin + arrEst) !in 0..1439
                }
                val density = LocalDensity.current
                val textMeasurer = rememberTextMeasurer()
                val timeStyle = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.SemiBold).tnum()
                val sampleTimeWidth = with(density) {
                    textMeasurer.measure(
                        if (spineHasOvernight) "~+1d 23:59" else "~23:59",
                        style = timeStyle,
                    ).size.width.toDp()
                }
                val timeColWidth = maxOf(if (spineHasOvernight) 66.dp else 52.dp, sampleTimeWidth + 2.dp)
                val endpointStationStyle = if (isCompactFont) {
                    MaterialTheme.typography.bodyMedium.copy(
                        fontSize = 13.sp,
                        lineHeight = 17.sp,
                        fontWeight = FontWeight.SemiBold,
                    )
                } else {
                    MaterialTheme.typography.titleSmall
                }
                val inlineStopStyle = if (isCompactFont) {
                    MaterialTheme.typography.bodySmall.copy(
                        fontSize = 12.5.sp,
                        lineHeight = 16.sp,
                    )
                } else {
                    MaterialTheme.typography.bodySmall
                }
                val simTripIds = uiState.liveOverlay?.simulatedTripIds.orEmpty()
                val combinedSimIds = remember(simOverrides, simTripIds) {
                    (simOverrides.keys + simTripIds).toList()
                }

                Column(
                    modifier = Modifier.fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    FlowRow(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 2.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                        itemVerticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            "Itinerary & transfers",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(end = 8.dp),
                        )
                        val age = if (hasRealLiveLeg) formatFeedAge(uiState.liveOverlay?.feedTimestamp, uiState.planner.nowMs) else ""
                        Text(
                            text = listOfNotNull(age.takeIf { it.isNotEmpty() }, "Tap any leg for stops").joinToString(" · "),
                            style = MaterialTheme.typography.labelSmall.tnum(),
                            color = cs.onSurfaceVariant,
                        )
                    }

                    Surface(
                        shape = RoundedCornerShape(RtrTokens.CardRadius),
                        color = rtr.cardSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(if (isCompactFont) 8.dp else 10.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            it.legs.forEachIndexed { li, lg ->
                                val tn = it.transferNodes.getOrNull(li)
                                val prod = TransitProductHelper.classifyTransitProduct(lg.routeShort, lg.trainCat)
                                val prodColor = rtr.productColors(prod)
                                val dbDepD = PlannerDomain.legDbDepDelay(lg)?.toDouble()
                                val dbArrD = PlannerDomain.legDbArrDelay(lg)?.toDouble()
                                val simDelayMin = PlannerDomain.simulatedLegDelayMin(lg, simOverrides, simTripIds)
                                val depEstD = if (simDelayMin != null && simDelayMin > 0) {
                                    max(PlannerDomain.legEstDepDelay(lg), simDelayMin).toDouble()
                                } else {
                                    PlannerDomain.legEstDepDelay(lg).toDouble()
                                }
                                val arrEstD = PlannerDomain.displayLegEstArrDelay(
                                    lg = lg,
                                    simDelayMin = simDelayMin,
                                    isSingleDirectNoDb = it.transfers == 0 && it.legs.size == 1 && !lg.liveCanceled && dbArrD == null,
                                    heroExpectedArrMin = it.metrics.expectedArrMin,
                                ).toDouble()
                                val depDisplayDelay = (dbDepD ?: depEstD).roundToInt()
                                val arrDisplayDelay = (dbArrD ?: arrEstD).roundToInt()
                                val hasLiveOnLeg = !lg.liveCanceled && (
                                    dbDepD != null || dbArrD != null || lg.liveUpstreamDelayMin != null ||
                                        (simDelayMin != null && simDelayMin > 0)
                                    )
                                val depAgrees = if (dbDepD != null) abs(depEstD - dbDepD) < 2.0 else depEstD < 2.0
                                val arrAgrees = if (dbArrD != null) abs(arrEstD - dbArrD) < 2.0 else arrEstD < 2.0
                                val hasEstDivergence = !lg.liveCanceled && (!depAgrees || !arrAgrees)
                                val arrTimeColor = when {
                                    lg.liveCanceled -> rtr.bad
                                    arrDisplayDelay >= 10 -> rtr.bad
                                    arrDisplayDelay >= 1 -> rtr.warn
                                    hasLiveOnLeg -> rtr.good
                                    else -> cs.onSurfaceVariant
                                }
                                val depTimeColor = when {
                                    lg.liveCanceled -> cs.onSurfaceVariant
                                    depDisplayDelay >= 10 -> rtr.bad
                                    depDisplayDelay >= 1 -> rtr.warn
                                    else -> cs.onSurface
                                }
                                val trackChg = PlannerDomain.legTrackChanged(lg)
                                val boardingSug = PlannerDomain.effectiveLegBoardingSuggestion(
                                    legs = it.legs,
                                    legIdx = li,
                                    showBoardingTips = uiState.prefs.showBoardingTips,
                                    simOverrides = simOverrides,
                                )
                                val portionWarn = if (simOverrides[lg.tripId]?.canceled == true) {
                                    null
                                } else {
                                    PlannerDomain.legPortionWarningText(lg, boardingSug != null)
                                }
                                val isDetailLoading = uiState.planner.loading
                                val ovKeyForLeg = tn?.overrideKey ?: tn?.stationId
                                val ovWalkForLeg = ovKeyForLeg?.let { hubWalks[it]?.walkMin }
                                val defWalkForLeg = tn?.defaultWalkMin ?: tn?.minTransferMin
                                val isResettingForLeg = tn != null && ovWalkForLeg == null && tn.isUserOverride == true && isDetailLoading
                                val activeWalkForLeg = if (tn != null) {
                                    ovWalkForLeg ?: if (isResettingForLeg) defWalkForLeg else tn.minTransferMin
                                } else {
                                    null
                                }
                                val showCollapsedBoardingBadge = PlannerDomain.shouldShowBoardingBadgeOnLeg(
                                    it = it,
                                    legIdx = li,
                                    boardingSuggestion = boardingSug,
                                    activeWalkMin = activeWalkForLeg,
                                    simulatedTripIds = combinedSimIds,
                                )

                                val tripKey = TripStops.tripCacheKey(lg.tripId, tripDate)
                                val inlineEntry = uiState.tripCache[tripKey]
                                val isInlineOpen = expandedInlineLegs[li] == true
                                val interCount = lg.intermediateStopsCount
                                val legDurationMin = max(1, lg.arrMin - lg.depMin)
                                val toggleLegExpand: () -> Unit = {
                                    val nextOpen = !isInlineOpen
                                    expandedInlineLegs[li] = nextOpen
                                    if (nextOpen) {
                                        controller.loadTrip(lg.tripId, tripDate, false, lg.fromId, lg.toId)
                                    }
                                }

                                Column(modifier = Modifier.fillMaxWidth()) {
                                    // 1-tap leg row (calm continuous vertical spine)
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .clip(RoundedCornerShape(10.dp))
                                            .clickable(
                                                role = Role.Button,
                                                onClickLabel = if (isInlineOpen) "Collapse stops for ${StationUtils.shortHubName(lg.fromName)} to ${StationUtils.shortHubName(lg.toName)}" else "Expand stops for ${StationUtils.shortHubName(lg.fromName)} to ${StationUtils.shortHubName(lg.toName)}",
                                                onClick = toggleLegExpand,
                                            )
                                            .semantics {
                                                stateDescription = if (isInlineOpen) "Expanded" else "Collapsed"
                                            }
                                            .padding(horizontal = 4.dp, vertical = 6.dp)
                                            .height(IntrinsicSize.Min),
                                        horizontalArrangement = Arrangement.spacedBy(7.dp),
                                        verticalAlignment = Alignment.Top,
                                    ) {
                                        // Time column (dep / optional ML est / arr)
                                        val depEstInt = depEstD.roundToInt()
                                        val arrEstInt = arrEstD.roundToInt()
                                        val depIsMlOnly = !lg.liveCanceled && dbDepD == null && depEstInt >= 1
                                        val arrIsMlOnly = !lg.liveCanceled && dbArrD == null && arrEstInt >= 1
                                        val showDepEstDiverge = !lg.liveCanceled && dbDepD != null && !depAgrees
                                        val showArrEstDiverge = !lg.liveCanceled && dbArrD != null && !arrAgrees
                                        val estDepColor = when {
                                            depEstInt >= 10 -> rtr.bad
                                            depEstInt >= 1 -> rtr.warn
                                            else -> cs.onSurfaceVariant
                                        }
                                        val estArrColor = when {
                                            arrEstInt >= 10 -> rtr.bad
                                            arrEstInt >= 1 -> rtr.warn
                                            else -> cs.onSurfaceVariant
                                        }
                                        Column(
                                            modifier = Modifier
                                                .width(timeColWidth)
                                                .fillMaxHeight(),
                                            horizontalAlignment = Alignment.End,
                                            verticalArrangement = Arrangement.SpaceBetween,
                                        ) {
                                            Column(horizontalAlignment = Alignment.End) {
                                                val depTimeStr = BerlinClock.fmtTime(lg.depMin + if (!lg.liveCanceled) depDisplayDelay else 0)
                                                Text(
                                                    text = if (depIsMlOnly) "~$depTimeStr" else depTimeStr,
                                                    style = timeStyle,
                                                    color = depTimeColor,
                                                    textDecoration = if (lg.liveCanceled) TextDecoration.LineThrough else null,
                                                    maxLines = 1,
                                                    softWrap = false,
                                                    textAlign = TextAlign.End,
                                                    modifier = Modifier.liveFlashHighlight(
                                                        if (lg.liveCanceled) dTok("ep:$li:canceled") else dTok("ep:$li:dep"),
                                                    ),
                                                )
                                                if (showDepEstDiverge) {
                                                    Text(
                                                        text = "~${BerlinClock.fmtTime(lg.depMin + depEstInt)}",
                                                        style = MaterialTheme.typography.labelSmall.copy(
                                                            fontSize = 10.sp,
                                                            lineHeight = 12.sp,
                                                            fontWeight = FontWeight.Medium,
                                                        ).tnum(),
                                                        color = estDepColor,
                                                        maxLines = 1,
                                                        softWrap = false,
                                                        textAlign = TextAlign.End,
                                                        modifier = Modifier.liveFlashHighlight(dTok("ep:$li:dep:est")),
                                                    )
                                                }
                                            }
                                            Column(horizontalAlignment = Alignment.End) {
                                                if (showArrEstDiverge) {
                                                    Text(
                                                        text = "~${BerlinClock.fmtTime(lg.arrMin + arrEstInt)}",
                                                        style = MaterialTheme.typography.labelSmall.copy(
                                                            fontSize = 10.sp,
                                                            lineHeight = 12.sp,
                                                            fontWeight = FontWeight.Medium,
                                                        ).tnum(),
                                                        color = estArrColor,
                                                        maxLines = 1,
                                                        softWrap = false,
                                                        textAlign = TextAlign.End,
                                                        modifier = Modifier.liveFlashHighlight(dTok("ep:$li:arr:est")),
                                                    )
                                                }
                                                Text(
                                                    text = if (lg.liveCanceled) {
                                                        "skip"
                                                    } else {
                                                        val arrTimeStr = BerlinClock.fmtTime(lg.arrMin + arrDisplayDelay)
                                                        if (arrIsMlOnly) "~$arrTimeStr" else arrTimeStr
                                                    },
                                                    style = MaterialTheme.typography.labelSmall.copy(
                                                        fontSize = 11.sp,
                                                        fontWeight = if (arrDisplayDelay >= 1 || lg.liveCanceled) FontWeight.SemiBold else FontWeight.Medium,
                                                    ).tnum(),
                                                    color = arrTimeColor,
                                                    maxLines = 1,
                                                    softWrap = false,
                                                    textAlign = TextAlign.End,
                                                    modifier = Modifier.liveFlashHighlight(
                                                        if (lg.liveCanceled) dTok("ep:$li:canceled") else dTok("ep:$li:arr"),
                                                    ),
                                                )
                                            }
                                        }

                                        // Continuous vertical rail spine (hollow top dot -> line -> filled bottom dot)
                                        Box(
                                            modifier = Modifier
                                                .width(12.dp)
                                                .fillMaxHeight(),
                                            contentAlignment = Alignment.Center,
                                        ) {
                                            Box(
                                                modifier = Modifier
                                                    .padding(top = 6.dp, bottom = 6.dp)
                                                    .width(2.5.dp)
                                                    .fillMaxHeight()
                                                    .background(prodColor.stroke),
                                            )
                                            Box(
                                                modifier = Modifier
                                                    .align(Alignment.TopCenter)
                                                    .padding(top = 3.dp)
                                                    .size(9.dp)
                                                    .clip(CircleShape)
                                                    .background(rtr.cardSurface)
                                                    .border(2.dp, prodColor.stroke, CircleShape),
                                            )
                                            Box(
                                                modifier = Modifier
                                                    .align(Alignment.BottomCenter)
                                                    .padding(bottom = 3.dp)
                                                    .size(9.dp)
                                                    .clip(CircleShape)
                                                    .background(prodColor.stroke),
                                            )
                                        }

                                        // Main column: from / product+badge / to+chevron
                                        Column(
                                            modifier = Modifier.weight(1f),
                                            verticalArrangement = Arrangement.spacedBy(4.dp),
                                        ) {
                                            // From station row
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.SpaceBetween,
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                FlowRow(
                                                    modifier = Modifier.weight(1f).padding(end = 6.dp),
                                                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                                                    verticalArrangement = Arrangement.spacedBy(2.dp),
                                                    itemVerticalAlignment = Alignment.CenterVertically,
                                                ) {
                                                    Text(
                                                        text = StationUtils.shortHubName(lg.fromName),
                                                        style = endpointStationStyle,
                                                        maxLines = 1,
                                                        overflow = TextOverflow.Ellipsis,
                                                    )
                                                    if (!lg.depTrack.isNullOrBlank()) {
                                                        TrackBadge(
                                                            track = lg.depTrack!!,
                                                            changed = trackChg.dep,
                                                            flashToken = dTok("ep:$li:dep:track"),
                                                        )
                                                    }
                                                }
                                                Text(
                                                    text = BerlinClock.fmtDur(legDurationMin),
                                                    style = MaterialTheme.typography.labelSmall.tnum(),
                                                    color = cs.onSurfaceVariant,
                                                    maxLines = 1,
                                                    softWrap = false,
                                                )
                                            }

                                            // Product + destination + tight-transfer-only boarding pill
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.SpaceBetween,
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                Row(
                                                    modifier = Modifier.weight(1f).padding(end = 6.dp),
                                                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                                                    verticalAlignment = Alignment.CenterVertically,
                                                ) {
                                                    ProductPill(lg.routeShort, lg.trainCat)
                                                    if (!lg.terminusName.isNullOrBlank()) {
                                                        Text(
                                                            text = "→ ${StationUtils.shortHubName(lg.terminusName)}",
                                                            style = MaterialTheme.typography.bodySmall,
                                                            color = cs.onSurfaceVariant,
                                                            maxLines = 1,
                                                            overflow = TextOverflow.Ellipsis,
                                                            modifier = Modifier.weight(1f, fill = false),
                                                        )
                                                    }
                                                    if (lg.liveCanceled) {
                                                        TonalBadge(
                                                            "Canceled",
                                                            BadgeTone.BAD,
                                                            modifier = Modifier.liveFlashHighlight(
                                                                dTok("ep:$li:canceled"),
                                                                cornerRadius = 8.dp,
                                                                maxAlpha = 0.25f,
                                                                tintOverride = rtr.bad,
                                                            ),
                                                        )
                                                    }
                                                }
                                                if (showCollapsedBoardingBadge && boardingSug != null) {
                                                    BoardingPositionPill(suggestion = boardingSug)
                                                }
                                            }
                                            if (boardingSug == null && portionWarn != null) {
                                                PortionWarningNote(text = portionWarn)
                                            }

                                            // To station row + delay delta + chevron
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.SpaceBetween,
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                FlowRow(
                                                    modifier = Modifier.weight(1f).padding(end = 6.dp),
                                                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                                                    verticalArrangement = Arrangement.spacedBy(2.dp),
                                                    itemVerticalAlignment = Alignment.CenterVertically,
                                                ) {
                                                    Text(
                                                        text = StationUtils.shortHubName(lg.toName),
                                                        style = endpointStationStyle,
                                                        maxLines = 1,
                                                        overflow = TextOverflow.Ellipsis,
                                                    )
                                                    if (!lg.arrTrack.isNullOrBlank()) {
                                                        TrackBadge(
                                                            track = lg.arrTrack!!,
                                                            changed = trackChg.arr,
                                                            flashToken = dTok("ep:$li:arr:track"),
                                                        )
                                                    }
                                                    if (!lg.liveCanceled && arrDisplayDelay >= 1) {
                                                        val prefix = if (dbArrD == null) "Est " else ""
                                                        Text(
                                                            text = "$prefix+${arrDisplayDelay}m",
                                                            style = MaterialTheme.typography.labelSmall.copy(fontSize = 11.sp).tnum(),
                                                            color = if (arrDisplayDelay >= 10) rtr.bad else rtr.warn,
                                                            fontWeight = FontWeight.SemiBold,
                                                            maxLines = 1,
                                                            softWrap = false,
                                                            modifier = Modifier.liveFlashHighlight(dTok("ep:$li:arr")),
                                                        )
                                                    }
                                                    if (!lg.liveCanceled && dbArrD != null && !arrAgrees) {
                                                        val estTag = if (arrEstInt >= 1) "Est ~+${arrEstInt}m" else "Est ~on time"
                                                        Text(
                                                            text = estTag,
                                                            style = MaterialTheme.typography.labelSmall.copy(fontSize = 11.sp).tnum(),
                                                            color = estArrColor,
                                                            fontWeight = FontWeight.Medium,
                                                            maxLines = 1,
                                                            softWrap = false,
                                                            modifier = Modifier.liveFlashHighlight(dTok("ep:$li:arr:est")),
                                                        )
                                                    }
                                                }
                                                Icon(
                                                    imageVector = if (isInlineOpen) RtrIcons.ExpandLess else RtrIcons.ExpandMore,
                                                    contentDescription = null,
                                                    tint = if (isInlineOpen) cs.primary else cs.onSurfaceVariant,
                                                    modifier = Modifier.size(18.dp),
                                                )
                                            }
                                        }
                                    }

                                    // 1-tap expanded leg drawer: boarding details + intermediate stops + Full trip ↗
                                    AnimatedVisibility(
                                        visible = isInlineOpen,
                                        enter = expandVertically(animationSpec = rtrTween<IntSize>(180)) + fadeIn(animationSpec = rtrTween(180)),
                                        exit = shrinkVertically(animationSpec = rtrTween<IntSize>(160)) + fadeOut(animationSpec = rtrTween(160)),
                                    ) {
                                        val drawerIndent = if (isCompactFont) 6.dp else (timeColWidth + 7.dp + 12.dp + 7.dp)
                                        Surface(
                                            shape = RoundedCornerShape(11.dp),
                                            color = rtr.cardAltSurface,
                                            border = BorderStroke(1.dp, rtr.cardBorder),
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(start = drawerIndent, top = 2.dp, bottom = 6.dp),
                                        ) {
                                            Column(
                                                modifier = Modifier.padding(if (isCompactFont) 8.dp else 10.dp),
                                                verticalArrangement = Arrangement.spacedBy(6.dp),
                                            ) {
                                                if (boardingSug != null) {
                                                    BoardingGuidanceBox(suggestion = boardingSug)
                                                } else if (portionWarn != null) {
                                                    PortionWarningNote(text = portionWarn)
                                                }

                                                if (hasEstDivergence || lg.isTelemetryMissing == true) {
                                                    val telemetryLine = when {
                                                        lg.isTelemetryMissing == true ->
                                                            ForecastDomain.legNoLiveText(lg, arrEstD.roundToInt())
                                                        else -> buildString {
                                                            val dbLabel = if (dbDepD != null || dbArrD != null) {
                                                                "DB ${BerlinClock.fmtTime(lg.depMin + (dbDepD?.roundToInt() ?: 0))}–${BerlinClock.fmtTime(lg.arrMin + (dbArrD?.roundToInt() ?: 0))}"
                                                            } else {
                                                                "Sched ${BerlinClock.fmtTime(lg.depMin)}–${BerlinClock.fmtTime(lg.arrMin)}"
                                                            }
                                                            append(dbLabel)
                                                            append(" · Est ~${BerlinClock.fmtTime(lg.depMin + depEstD.roundToInt())}–~${BerlinClock.fmtTime(lg.arrMin + arrEstD.roundToInt())}")
                                                        }
                                                    }
                                                    Text(
                                                        text = telemetryLine,
                                                        style = MaterialTheme.typography.labelSmall.tnum(),
                                                        color = cs.onSurfaceVariant,
                                                    )
                                                }

                                                if (boardingSug != null || portionWarn != null || hasEstDivergence || lg.isTelemetryMissing == true) {
                                                    HorizontalDivider(color = rtr.subtleDivider)
                                                }

                                                val seg = inlineEntry?.data?.let { data ->
                                                    TripStops.sliceTripStopsBySegment(data.stops, lg.fromId, lg.toId)
                                                }
                                                when {
                                                    inlineEntry?.isRevalidating == true && inlineEntry.data == null -> {
                                                        Row(
                                                            verticalAlignment = Alignment.CenterVertically,
                                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                        ) {
                                                            CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                                                            Text("Loading intermediate stops…", style = MaterialTheme.typography.bodySmall)
                                                        }
                                                    }
                                                    inlineEntry?.data == null && inlineEntry?.error != null -> {
                                                        Row(
                                                            horizontalArrangement = Arrangement.SpaceBetween,
                                                            verticalAlignment = Alignment.CenterVertically,
                                                            modifier = Modifier.fillMaxWidth(),
                                                        ) {
                                                            Text(
                                                                inlineEntry.error,
                                                                style = MaterialTheme.typography.bodySmall,
                                                                color = rtr.bad,
                                                                modifier = Modifier.weight(1f).padding(end = 8.dp),
                                                            )
                                                            RtrCompactPillButton(
                                                                text = "Retry",
                                                                onClick = { controller.loadTrip(lg.tripId, tripDate, true, lg.fromId, lg.toId) },
                                                                minHeight = 32.dp,
                                                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                                            )
                                                        }
                                                    }
                                                    seg != null && seg.mid.isEmpty() -> {
                                                        Text(
                                                            "Nonstop between ${StationUtils.shortHubName(lg.fromName)} and ${StationUtils.shortHubName(lg.toName)}.",
                                                            style = MaterialTheme.typography.bodySmall,
                                                            color = cs.onSurfaceVariant,
                                                        )
                                                    }
                                                    seg != null -> {
                                                        seg.mid.forEach { st ->
                                                            val arrDb = st.liveArrDelayMin ?: st.liveDelayMin
                                                            val arrEst = st.expectedArrDelayMin ?: st.expectedDelayMin ?: 0.0
                                                            val stopDelay = (arrDb ?: arrEst).roundToInt()
                                                            val stopIsMlOnly = !st.liveCanceled && arrDb == null && arrEst.roundToInt() >= 1
                                                            val stopEstDiverges = !st.liveCanceled && arrDb != null && abs(arrEst - arrDb) >= 2.0
                                                            val stopColor = when {
                                                                st.liveCanceled -> rtr.bad
                                                                stopDelay >= 10 -> rtr.bad
                                                                stopDelay >= 1 -> rtr.warn
                                                                else -> cs.onSurfaceVariant
                                                            }
                                                            Row(
                                                                verticalAlignment = Alignment.CenterVertically,
                                                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                                modifier = Modifier.fillMaxWidth(),
                                                            ) {
                                                                Column(
                                                                    horizontalAlignment = Alignment.End,
                                                                    modifier = Modifier
                                                                        .defaultMinSize(minWidth = 42.dp)
                                                                        .liveFlashHighlight(
                                                                            if (st.liveCanceled) dTok("stop:${lg.tripId}:${st.seq}:skipped")
                                                                            else dTok("stop:${lg.tripId}:${st.seq}:db"),
                                                                        ),
                                                                ) {
                                                                    Text(
                                                                        text = when {
                                                                            st.liveCanceled -> "skip"
                                                                            stopIsMlOnly -> "~${BerlinClock.fmtTime(st.arrMin + stopDelay)}"
                                                                            else -> BerlinClock.fmtTime(st.arrMin + stopDelay)
                                                                        },
                                                                        style = MaterialTheme.typography.labelSmall.tnum(),
                                                                        color = stopColor,
                                                                        maxLines = 1,
                                                                        softWrap = false,
                                                                    )
                                                                    if (stopEstDiverges) {
                                                                        val estInt = arrEst.roundToInt()
                                                                        Text(
                                                                            text = "~${BerlinClock.fmtTime(st.arrMin + estInt)}",
                                                                            style = MaterialTheme.typography.labelSmall.copy(
                                                                                fontSize = 10.sp,
                                                                                lineHeight = 12.sp,
                                                                            ).tnum(),
                                                                            color = when {
                                                                                estInt >= 10 -> rtr.bad
                                                                                estInt >= 1 -> rtr.warn
                                                                                else -> cs.onSurfaceVariant
                                                                            },
                                                                            maxLines = 1,
                                                                            softWrap = false,
                                                                            modifier = Modifier.liveFlashHighlight(dTok("stop:${lg.tripId}:${st.seq}:est")),
                                                                        )
                                                                    }
                                                                }
                                                                Text(
                                                                    text = st.stationName,
                                                                    style = inlineStopStyle,
                                                                    color = cs.onSurface,
                                                                    textDecoration = if (st.liveCanceled) TextDecoration.LineThrough else null,
                                                                    maxLines = 1,
                                                                    overflow = TextOverflow.Ellipsis,
                                                                    modifier = Modifier.weight(1f),
                                                                )
                                                                if (!st.track.isNullOrBlank()) {
                                                                    TrackBadge(
                                                                        track = st.track!!,
                                                                        changed = st.trackChanged == true,
                                                                        flashToken = dTok("stop:${lg.tripId}:${st.seq}:track"),
                                                                    )
                                                                }
                                                            }
                                                        }
                                                    }
                                                }

                                                val shownStopCount = seg?.mid?.size ?: interCount
                                                val stopCountLabel = when (shownStopCount) {
                                                    null -> "Intermediate stops"
                                                    0 -> "Direct · no intermediate stops"
                                                    1 -> "1 intermediate stop"
                                                    else -> "$shownStopCount intermediate stops"
                                                }
                                                FlowRow(
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .padding(top = 2.dp),
                                                    horizontalArrangement = Arrangement.SpaceBetween,
                                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                                    itemVerticalAlignment = Alignment.CenterVertically,
                                                ) {
                                                    Text(
                                                        text = stopCountLabel,
                                                        style = MaterialTheme.typography.labelSmall.tnum(),
                                                        color = cs.onSurfaceVariant,
                                                        modifier = Modifier.padding(end = 8.dp),
                                                    )
                                                    RtrCompactPillButton(
                                                        text = "Full trip",
                                                        onClick = { controller.openTripTrajectory(it.id, lg.tripId, tripDate) },
                                                        trailingIcon = RtrIcons.OpenInNew,
                                                        containerColor = rtr.cardHighestSurface,
                                                        contentColor = cs.primary,
                                                        border = BorderStroke(1.dp, cs.primary.copy(alpha = 0.28f)),
                                                        minHeight = RtrTokens.CompactChipHeight,
                                                        contentPadding = RtrTokens.CompactChipPadding,
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }

                                // Compact Transfer Band (1 tap band -> stepper + Plan B + Reset; 1 tap risky pill -> Plan B recovery)
                                if (tn != null) {
                                    val hubShort = StationUtils.shortHubName(tn.hubName ?: tn.stationName)
                                    val ovKey = tn.overrideKey ?: tn.stationId
                                    val defWalk = tn.defaultWalkMin ?: tn.minTransferMin
                                    val floorWalk = tn.floorWalkMin ?: defWalk
                                    val ovWalkMin = ovWalkForLeg
                                    val isResettingWalk = isResettingForLeg
                                    val isWalkPending = PlannerDomain.isTransferWalkPending(tn, ovWalkMin, isDetailLoading)
                                    val activeWalkMin = ovWalkMin ?: if (isResettingWalk) defWalk else tn.minTransferMin
                                    val isCustomWalk = ovWalkMin != null || (tn.isUserOverride == true && !isDetailLoading)
                                    val stepWalk: (Int) -> Unit = { nextMin ->
                                        if (PlannerDomain.shouldResetHubWalkOnStep(nextMin, defWalk)) {
                                            controller.resetHubWalk(ovKey)
                                        } else {
                                            controller.setHubWalk(ovKey, nextMin, hubShort)
                                        }
                                    }
                                    val effBuf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
                                    val isWalkTooLong = activeWalkMin > effBuf
                                    val risk = PlannerDomain.transferRiskAssessment(it, tn, li, combinedSimIds)
                                    val isBadRisk = isWalkTooLong || risk.level == RiskLevel.BAD
                                    val isMidRisk = !isBadRisk && risk.level == RiskLevel.MID
                                    val isRisky = isBadRisk || isMidRisk
                                    val isXferOpen = expandedTransfers[li] == true
                                    val toggleTransfer: () -> Unit = {
                                        expandedTransfers[li] = !isXferOpen
                                        selectedTransferIdx = li
                                        selectedHistOutcome = 0
                                        histTab = HistogramTab.TRANSFER
                                    }
                                    val openRecovery: () -> Unit = {
                                        val nextLegDep = it.legs.getOrNull(li + 1)?.depMin
                                        controller.openRecoverySheet(
                                            stationId = tn.stationId,
                                            stationName = tn.hubName ?: tn.stationName,
                                            scheduledTransferDepMin = nextLegDep,
                                            fallbacks = tn.fallbacks,
                                            planScheduledArrMin = it.scheduledArrMin,
                                            originCancelFallbacks = emptyList(),
                                            transferNode = tn,
                                            destName = it.legs.lastOrNull()?.toName,
                                            depId = it.id,
                                        )
                                    }
                                    val bandBg = when {
                                        isBadRisk -> rtr.badContainer.copy(alpha = if (rtr.isDark) 0.28f else 0.45f)
                                        isMidRisk -> rtr.warnContainer.copy(alpha = if (rtr.isDark) 0.24f else 0.40f)
                                        else -> rtr.cardAltSurface
                                    }
                                    val bandBorder = when {
                                        isXferOpen -> cs.primary
                                        isBadRisk -> rtr.bad.copy(alpha = 0.50f)
                                        li == selectedTransferIdx && it.transferNodes.size > 1 -> cs.primary.copy(alpha = 0.65f)
                                        else -> rtr.cardBorder
                                    }
                                    val (pillBg, pillFg) = when {
                                        isBadRisk -> rtr.badContainer to rtr.onBadContainer
                                        isMidRisk -> rtr.warnContainer to rtr.onWarnContainer
                                        risk.level == RiskLevel.NONE -> rtr.cardHighestSurface to cs.onSurfaceVariant
                                        else -> rtr.goodContainer to rtr.onGoodContainer
                                    }
                                    val catchPillText = when {
                                        isWalkTooLong -> "Too tight · Alt"
                                        tn.catchProb != null && isRisky -> "${PlannerDomain.pct(tn.catchProb)} · Alt"
                                        tn.catchProb != null -> PlannerDomain.pct(tn.catchProb)
                                        isBadRisk -> "At risk · Alt"
                                        isRisky -> "${fcLabel.short} · Alt"
                                        else -> fcLabel.short
                                    }

                                    Column(
                                        modifier = Modifier.fillMaxWidth(),
                                        verticalArrangement = Arrangement.spacedBy(4.dp),
                                    ) {
                                        Surface(
                                            shape = RoundedCornerShape(11.dp),
                                            color = bandBg,
                                            border = BorderStroke(1.dp, bandBorder),
                                            modifier = Modifier.fillMaxWidth(),
                                        ) {
                                            Row(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(start = 6.dp, end = 4.dp, top = 2.dp, bottom = 2.dp),
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                            ) {
                                                Row(
                                                    modifier = Modifier
                                                        .weight(1f)
                                                        .defaultMinSize(minHeight = 44.dp)
                                                        .clip(RoundedCornerShape(8.dp))
                                                        .clickable(
                                                            role = Role.Button,
                                                            onClickLabel = if (isXferOpen) "Collapse transfer options at $hubShort" else "Expand transfer options at $hubShort",
                                                            onClick = toggleTransfer,
                                                        )
                                                        .semantics {
                                                            stateDescription = if (isXferOpen) "Expanded" else "Collapsed"
                                                        }
                                                        .padding(horizontal = 4.dp, vertical = 6.dp),
                                                    verticalAlignment = Alignment.CenterVertically,
                                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                ) {
                                                    Icon(
                                                        RtrIcons.Walk,
                                                        contentDescription = null,
                                                        modifier = Modifier.size(14.dp),
                                                        tint = when {
                                                            isBadRisk -> rtr.bad
                                                            isMidRisk -> rtr.warn
                                                            else -> cs.onSurfaceVariant
                                                        },
                                                    )
                                                    Text(
                                                        text = "${effBuf}m at $hubShort · ${activeWalkMin}m walk${if (isCustomWalk) "*" else ""}",
                                                        style = MaterialTheme.typography.bodySmall.tnum(),
                                                        fontWeight = FontWeight.SemiBold,
                                                        color = cs.onSurface,
                                                        maxLines = 1,
                                                        overflow = TextOverflow.Ellipsis,
                                                        modifier = Modifier.weight(1f, fill = false),
                                                    )
                                                    Icon(
                                                        imageVector = if (isXferOpen) RtrIcons.ExpandLess else RtrIcons.ExpandMore,
                                                        contentDescription = null,
                                                        tint = if (isXferOpen) cs.primary else cs.onSurfaceVariant,
                                                        modifier = Modifier.size(16.dp),
                                                    )
                                                }
                                                Surface(
                                                    onClick = if (isRisky) openRecovery else toggleTransfer,
                                                    shape = RoundedCornerShape(RtrTokens.PillRadius),
                                                    color = pillBg,
                                                    modifier = Modifier
                                                        .defaultMinSize(minHeight = 32.dp)
                                                        .semantics {
                                                            contentDescription = if (isRisky) {
                                                                "Open Plan B recovery for $hubShort ($catchPillText)"
                                                            } else {
                                                                "Transfer catch probability $catchPillText at $hubShort"
                                                            }
                                                        },
                                                ) {
                                                    Box(
                                                        contentAlignment = Alignment.Center,
                                                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 5.dp),
                                                    ) {
                                                        Text(
                                                            text = catchPillText,
                                                            style = MaterialTheme.typography.labelSmall.copy(fontSize = 11.5.sp).tnum(),
                                                            color = pillFg,
                                                            fontWeight = FontWeight.Bold,
                                                            maxLines = 1,
                                                            softWrap = false,
                                                        )
                                                    }
                                                }
                                            }
                                        }

                                        AnimatedVisibility(
                                            visible = isXferOpen,
                                            enter = expandVertically(animationSpec = rtrTween<IntSize>(180)) + fadeIn(animationSpec = rtrTween(180)),
                                            exit = shrinkVertically(animationSpec = rtrTween<IntSize>(160)) + fadeOut(animationSpec = rtrTween(160)),
                                        ) {
                                            Surface(
                                                shape = RoundedCornerShape(11.dp),
                                                color = rtr.cardAltSurface,
                                                border = BorderStroke(1.dp, rtr.cardBorder),
                                                modifier = Modifier.fillMaxWidth(),
                                            ) {
                                                Column(
                                                    modifier = Modifier.padding(if (isCompactFont) 8.dp else 10.dp),
                                                    verticalArrangement = Arrangement.spacedBy(8.dp),
                                                ) {
                                                    val walkLabelTxt = if (isWalkPending) {
                                                        "Walk time (updating… · default ${defWalk}m · min ~${floorWalk}m)"
                                                    } else {
                                                        "Walk time (default ${defWalk}m · min ~${floorWalk}m)"
                                                    }
                                                    FlowRow(
                                                        modifier = Modifier.fillMaxWidth(),
                                                        horizontalArrangement = Arrangement.SpaceBetween,
                                                        verticalArrangement = Arrangement.spacedBy(6.dp),
                                                        itemVerticalAlignment = Alignment.CenterVertically,
                                                    ) {
                                                        Text(
                                                            text = walkLabelTxt,
                                                            style = MaterialTheme.typography.bodySmall.tnum(),
                                                            color = cs.onSurfaceVariant,
                                                            modifier = Modifier.padding(end = 8.dp),
                                                        )
                                                        Row(
                                                            verticalAlignment = Alignment.CenterVertically,
                                                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                        ) {
                                                            OutlinedButton(
                                                                onClick = { stepWalk(max(2, activeWalkMin - 1)) },
                                                                enabled = activeWalkMin > 2,
                                                                shape = CircleShape,
                                                                contentPadding = PaddingValues(0.dp),
                                                                modifier = Modifier
                                                                    .size(40.dp)
                                                                    .semantics { contentDescription = "Decrease walk time at $hubShort" },
                                                            ) { Text("−", fontSize = 16.sp, maxLines = 1, softWrap = false) }
                                                            Text(
                                                                text = "${activeWalkMin}m",
                                                                style = MaterialTheme.typography.titleSmall.tnum(),
                                                                fontWeight = FontWeight.Bold,
                                                                modifier = Modifier.defaultMinSize(minWidth = 30.dp),
                                                                textAlign = TextAlign.Center,
                                                            )
                                                            OutlinedButton(
                                                                onClick = { stepWalk(min(45, activeWalkMin + 1)) },
                                                                enabled = activeWalkMin < 45,
                                                                shape = CircleShape,
                                                                contentPadding = PaddingValues(0.dp),
                                                                modifier = Modifier
                                                                    .size(40.dp)
                                                                    .semantics { contentDescription = "Increase walk time at $hubShort" },
                                                            ) { Text("+", fontSize = 16.sp, maxLines = 1, softWrap = false) }
                                                        }
                                                    }

                                                    if (tn.isTier1Systemanschluss == true ||
                                                        (tn.likelyHoldMaxMin != null && tn.likelyHoldMaxMin!! > 0) ||
                                                        !tn.platformWalkLabel.isNullOrBlank() ||
                                                        (!isWalkTooLong && uiState.prefs.showBoardingTips && PlannerDomain.shouldShowGuidedCatchHint(tn))
                                                    ) {
                                                        FlowRow(
                                                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                            verticalArrangement = Arrangement.spacedBy(4.dp),
                                                        ) {
                                                            if (tn.isTier1Systemanschluss == true) {
                                                                TonalBadge("Systemanschluss", BadgeTone.BRAND)
                                                            }
                                                            if (tn.likelyHoldMaxMin != null && tn.likelyHoldMaxMin!! > 0) {
                                                                TonalBadge("Likely held up to ~${tn.likelyHoldMaxMin}m", BadgeTone.GOOD)
                                                            }
                                                            if (!tn.platformWalkLabel.isNullOrBlank()) {
                                                                TonalBadge(tn.platformWalkLabel!!, BadgeTone.NEUTRAL)
                                                            }
                                                            if (!isWalkTooLong && uiState.prefs.showBoardingTips && PlannerDomain.shouldShowGuidedCatchHint(tn)) {
                                                                TonalBadge("${PlannerDomain.pct(tn.guidedCatchProb)} w/ boarding tip", BadgeTone.GOOD)
                                                            }
                                                        }
                                                    }

                                                    val transferReasonTxt = when {
                                                        isWalkTooLong && !risk.reason.contains("walk", ignoreCase = true) ->
                                                            listOfNotNull(
                                                                "Walk (${activeWalkMin}m) exceeds ${effBuf}m buffer",
                                                                risk.reason.takeIf { it.isNotBlank() },
                                                            ).joinToString(" · ")
                                                        else -> risk.reason
                                                    }
                                                    if (transferReasonTxt.isNotBlank()) {
                                                        Text(
                                                            text = transferReasonTxt,
                                                            style = MaterialTheme.typography.bodySmall.tnum(),
                                                            color = if (isBadRisk) rtr.bad else cs.onSurfaceVariant,
                                                        )
                                                    }

                                                    FlowRow(
                                                        modifier = Modifier.fillMaxWidth(),
                                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                        verticalArrangement = Arrangement.spacedBy(6.dp),
                                                    ) {
                                                        RtrCompactPillButton(
                                                            text = "Plan B recovery",
                                                            onClick = openRecovery,
                                                            leadingIcon = RtrIcons.Info,
                                                            containerColor = cs.secondaryContainer,
                                                            contentColor = cs.onSecondaryContainer,
                                                            minHeight = RtrTokens.CompactPillMinHeight,
                                                            contentPadding = RtrTokens.CompactPillPadding,
                                                        )
                                                        if (isCustomWalk) {
                                                            RtrCompactPillButton(
                                                                text = "Reset to ${defWalk}m",
                                                                onClick = { controller.resetHubWalk(ovKey) },
                                                                containerColor = Color.Transparent,
                                                                contentColor = rtr.bad,
                                                                border = BorderStroke(1.dp, rtr.bad.copy(alpha = 0.45f)),
                                                                minHeight = RtrTokens.CompactPillMinHeight,
                                                                contentPadding = RtrTokens.CompactPillPadding,
                                                            )
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ZONE 3: Cascade Section
            if (!isCanceled && !isInfeasibleCustomWalk && scenarios.size > 1) {
                item(key = "cascade-section") {
                    CascadeSection(
                        itinerary = it,
                        scenarios = scenarios,
                        selectedCaseId = selectedCaseId,
                        onSelectCase = { caseId ->
                            selectedCaseId = caseId
                            if (caseId == "A") {
                                selectedHistOutcome = 0
                            } else {
                                val match = Regex("""^T(\d+)F(\d+)$""").matchEntire(caseId)
                                if (match != null) {
                                    selectedTransferIdx = match.groupValues[1].toIntOrNull() ?: 0
                                    selectedHistOutcome = (match.groupValues[2].toIntOrNull() ?: 0) + 1
                                }
                            }
                        },
                        showRare = showRare,
                        onToggleRare = { showRare = !showRare },
                        showDelayShadows = search.shadows == true,
                    )
                }
            }

            // ZONE 4: Unified Histograms
            if (!isCanceled && !isInfeasibleCustomWalk) {
                item(key = "unified-histograms") {
                    UnifiedHistograms(
                        itinerary = it,
                        data = routeData,
                        transferIdx = selectedTransferIdx,
                        outcomeIdx = selectedHistOutcome,
                        activeTab = histTab,
                        onTabChange = { histTab = it },
                        onSelectTransfer = { hi ->
                            selectedTransferIdx = hi
                            selectedHistOutcome = 0
                        },
                        onSelectOutcome = { oid, syncCase ->
                            selectedHistOutcome = oid
                            selectedCaseId = syncCase
                        },
                        onSelectPeak = { peakIdx ->
                            val peaks = it.metrics.arrivalPeaks
                            val pk = peaks.getOrNull(peakIdx) ?: return@UnifiedHistograms
                            if (pk.isPlanA) {
                                selectedHistOutcome = 0
                                selectedCaseId = "A"
                            } else {
                                var bestHi = -1
                                var bestFi = -1
                                var bestScore = Double.POSITIVE_INFINITY
                                it.transferNodes.forEachIndexed { hi, n ->
                                    n.fallbacks.forEachIndexed { fi, fb ->
                                        val diff = abs(fb.expectedFinalArrMin - pk.arrMin)
                                        val score = diff + if (hi == selectedTransferIdx) -1.0 else 0.0
                                        if (score < bestScore) {
                                            bestScore = score
                                            bestHi = hi
                                            bestFi = fi
                                        }
                                    }
                                }
                                if (bestHi >= 0) {
                                    selectedTransferIdx = bestHi
                                    selectedHistOutcome = bestFi + 1
                                    selectedCaseId = "T${bestHi}F$bestFi"
                                }
                            }
                        },
                    )
                }
            }
        }

        RtrFloatingPillOverlay(
            visible = hasDeferredPill,
            modifier = Modifier.align(Alignment.BottomCenter),
        ) {
            RtrDeferredUpdatePill(
                text = strings.liveUpdateApply,
                onClick = { controller.applyDeferredLiveUpdate() },
            )
        }
        }
    }
}

@Composable
private fun KpiColumn(
    label: String,
    value: String,
    sub: String,
    modifier: Modifier = Modifier,
) {
    val cs = MaterialTheme.colorScheme
    Column(
        modifier = modifier.padding(horizontal = 4.dp, vertical = 10.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Top,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = cs.onSurfaceVariant,
            textAlign = TextAlign.Center,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Spacer(Modifier.height(2.dp))
        Text(
            text = value,
            style = MaterialTheme.typography.titleMedium.tnum(),
            fontWeight = FontWeight.Bold,
            textAlign = TextAlign.Center,
            maxLines = 1,
            softWrap = false,
        )
        Text(
            text = sub,
            style = MaterialTheme.typography.bodySmall.copy(lineHeight = 14.sp).tnum(),
            color = cs.onSurfaceVariant,
            textAlign = TextAlign.Center,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
