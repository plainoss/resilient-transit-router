package de.rtr.mobile.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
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
import androidx.compose.material3.LinearProgressIndicator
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
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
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
import de.rtr.mobile.ui.components.BoardingPositionStrip
import de.rtr.mobile.ui.components.LedgerTimeCells
import de.rtr.mobile.ui.components.ProductPill
import de.rtr.mobile.ui.components.RtrCompactPillButton
import de.rtr.mobile.ui.components.RtrDeferredUpdatePill
import de.rtr.mobile.ui.components.TonalBadge
import de.rtr.mobile.ui.components.TrackBadge
import de.rtr.mobile.ui.components.formatFeedAge
import de.rtr.mobile.ui.components.rememberLedgerColumnMetrics
import de.rtr.mobile.ui.components.semanticToneColors
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrAppUiState
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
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
    var editingWalkIdx by remember(depId) { mutableStateOf<Int?>(null) }
    val expandedInlineLegs = remember(depId) { mutableStateMapOf<Int, Boolean>() }
    val expandedBoardingLegs = remember(depId) { mutableStateMapOf<Int, Boolean>() }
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

    LaunchedEffect(simOpen, editingWalkIdx) {
        controller.setDeferLiveUpdate("detail-edit", simOpen || editingWalkIdx != null)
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

        if (uiState.planner.loading || uiState.planner.isRevalidating) {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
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
        val ledgerLabels = PlannerDomain.ledgerColumnLabels(hasRealLiveLeg, hasSim)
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

        LazyColumn(
            state = listState,
            contentPadding = PaddingValues(
                start = screenHorizPad,
                top = RtrTokens.ScreenPadding,
                end = screenHorizPad,
                bottom = if (uiState.tracking != null) 96.dp else 20.dp,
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

            // Deferred live update pill
            if (uiState.planner.hasDeferredLiveUpdate) {
                item(key = "detail-deferred") {
                    RtrDeferredUpdatePill(
                        text = strings.liveUpdateApply,
                        onClick = { controller.applyDeferredLiveUpdate() },
                    )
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
                                modifier = Modifier.fillMaxWidth(),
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
                            Surface(shape = RoundedCornerShape(RtrTokens.PillRadius), color = okBg) {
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

            // ZONE 2: Unified Vertical Itinerary Spine (DB | Est Ledger)
            item(key = "itinerary-spine") {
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
                        FlowRow(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalArrangement = Arrangement.spacedBy(2.dp),
                            itemVerticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                "Itinerary & transfers",
                                style = MaterialTheme.typography.titleMedium,
                                modifier = Modifier.padding(end = 8.dp),
                            )
                            val age = if (hasRealLiveLeg) formatFeedAge(uiState.liveOverlay?.feedTimestamp, uiState.planner.nowMs) else ""
                            Text(
                                text = listOfNotNull(age.takeIf { it.isNotEmpty() }, ledgerLabels.keyHint).joinToString(" · "),
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = cs.onSurfaceVariant,
                            )
                        }

                        // Column headers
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
                        val legCardPad = if (isCompactFont) 8.dp else RtrTokens.InnerCardPadding
                        val ledgerRowGap = if (isCompactFont) 4.dp else 6.dp
                        val ledgerMetrics = rememberLedgerColumnMetrics(hasKind = false, hasOvernight = spineHasOvernight)
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = legCardPad),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(ledgerRowGap),
                        ) {
                            Text(
                                ledgerLabels.leftCol,
                                style = MaterialTheme.typography.labelSmall,
                                color = cs.onSurfaceVariant,
                                textAlign = TextAlign.End,
                                modifier = Modifier.width(ledgerMetrics.leftWidth),
                            )
                            Text(
                                "Est",
                                style = MaterialTheme.typography.labelSmall,
                                color = cs.onSurfaceVariant,
                                textAlign = TextAlign.End,
                                modifier = Modifier.width(ledgerMetrics.estWidth),
                            )
                            Spacer(Modifier.width(12.dp))
                            Text(
                                "Leg / Gl.",
                                style = MaterialTheme.typography.labelSmall,
                                color = cs.onSurfaceVariant,
                                modifier = Modifier.padding(start = 2.dp),
                            )
                        }
                        HorizontalDivider(color = rtr.subtleDivider)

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
                        it.legs.forEachIndexed { li, lg ->
                            val tn = it.transferNodes.getOrNull(li)
                            val prod = TransitProductHelper.classifyTransitProduct(lg.routeShort, lg.trainCat)
                            val prodColor = rtr.productColors(prod)
                            val dbDepD = PlannerDomain.legDbDepDelay(lg)?.toDouble()
                            val dbArrD = PlannerDomain.legDbArrDelay(lg)?.toDouble()
                            val simDelayMin = PlannerDomain.simulatedLegDelayMin(lg, simOverrides, uiState.liveOverlay?.simulatedTripIds.orEmpty())
                            val depEstD = if (simDelayMin != null && simDelayMin > 0) max(PlannerDomain.legEstDepDelay(lg), simDelayMin).toDouble() else PlannerDomain.legEstDepDelay(lg).toDouble()
                            val arrEstD = PlannerDomain.displayLegEstArrDelay(
                                lg = lg,
                                simDelayMin = simDelayMin,
                                isSingleDirectNoDb = it.transfers == 0 && it.legs.size == 1 && !lg.liveCanceled && dbArrD == null,
                                heroExpectedArrMin = it.metrics.expectedArrMin,
                            ).toDouble()
                            val trackChg = PlannerDomain.legTrackChanged(lg)
                            val boardingSug = PlannerDomain.effectiveLegBoardingSuggestion(
                                legs = it.legs,
                                legIdx = li,
                                showBoardingTips = uiState.prefs.showBoardingTips,
                                simOverrides = simOverrides,
                            )
                            val portionWarn = if (simOverrides[lg.tripId]?.canceled == true) null else PlannerDomain.legPortionWarningText(lg, boardingSug != null)

                            val tripKey = TripStops.tripCacheKey(lg.tripId, tripDate)
                            val inlineEntry = uiState.tripCache[tripKey]
                            val isInlineOpen = expandedInlineLegs[li] == true
                            val interCount = lg.intermediateStopsCount
                            val hasInlineStops = interCount == null || interCount > 0

                            Surface(
                                shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                                color = rtr.cardAltSurface,
                                border = BorderStroke(1.dp, rtr.cardBorder),
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
                                    val remainingWidth = maxWidth - (legCardPad * 2) - ledgerMetrics.leftWidth - ledgerRowGap - ledgerMetrics.estWidth - (ledgerRowGap * 2) - 12.dp - 2.dp
                                    val canSpineAlignBoarding = remainingWidth >= 190.dp && !isCompactFont

                                    Column(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(legCardPad),
                                    ) {
                                        // Departure stop row with continuous downward spine
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .height(IntrinsicSize.Min),
                                            horizontalArrangement = Arrangement.spacedBy(ledgerRowGap),
                                        ) {
                                            Box(
                                                modifier = Modifier.padding(bottom = 6.dp),
                                                contentAlignment = Alignment.Center,
                                            ) {
                                                LedgerTimeCells(
                                                    schedMin = lg.depMin,
                                                    estDelayRaw = depEstD,
                                                    dbDelayRaw = dbDepD,
                                                    canceled = lg.liveCanceled,
                                                    hasOvernight = spineHasOvernight,
                                                )
                                            }
                                            Box(
                                                modifier = Modifier
                                                    .width(12.dp)
                                                    .fillMaxHeight(),
                                                contentAlignment = Alignment.TopCenter,
                                            ) {
                                                Box(
                                                    modifier = Modifier
                                                        .padding(top = 10.dp)
                                                        .width(2.5.dp)
                                                        .fillMaxHeight()
                                                        .background(prodColor.stroke),
                                                )
                                                Box(
                                                    modifier = Modifier
                                                        .padding(top = 5.dp)
                                                        .size(10.dp)
                                                        .clip(CircleShape)
                                                        .background(rtr.cardAltSurface)
                                                        .border(2.5.dp, prodColor.stroke, CircleShape),
                                                )
                                            }
                                            FlowRow(
                                                modifier = Modifier
                                                    .weight(1f)
                                                    .padding(start = 2.dp, bottom = 8.dp),
                                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                verticalArrangement = Arrangement.spacedBy(4.dp),
                                                itemVerticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                Text(
                                                    text = StationUtils.shortHubName(lg.fromName),
                                                    style = endpointStationStyle,
                                                )
                                                if (!lg.depTrack.isNullOrBlank()) {
                                                    TrackBadge(track = lg.depTrack!!, changed = trackChg.dep)
                                                }
                                            }
                                        }

                                        if (boardingSug != null || portionWarn != null) {
                                            val isBoardingExpanded = expandedBoardingLegs[li] == true
                                            val onToggleBoarding: () -> Unit = {
                                                expandedBoardingLegs[li] = !isBoardingExpanded
                                            }
                                            if (canSpineAlignBoarding) {
                                                val spineOffsetX = ledgerMetrics.leftWidth + ledgerRowGap + ledgerMetrics.estWidth + ledgerRowGap + 6.dp
                                                Row(
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .drawBehind {
                                                            val strokeW = 2.5.dp.toPx()
                                                            val centerX = spineOffsetX.toPx()
                                                            drawRect(
                                                                color = prodColor.stroke,
                                                                topLeft = Offset(centerX - strokeW / 2f, 0f),
                                                                size = Size(strokeW, size.height),
                                                            )
                                                        },
                                                    horizontalArrangement = Arrangement.spacedBy(ledgerRowGap),
                                                ) {
                                                    Spacer(Modifier.width(ledgerMetrics.leftWidth + ledgerRowGap + ledgerMetrics.estWidth))
                                                    Spacer(Modifier.width(12.dp))
                                                    Box(
                                                        modifier = Modifier
                                                            .weight(1f)
                                                            .padding(start = 2.dp, bottom = 8.dp),
                                                    ) {
                                                        if (boardingSug != null) {
                                                            BoardingPositionStrip(
                                                                suggestion = boardingSug,
                                                                expanded = isBoardingExpanded,
                                                                onToggleExpanded = onToggleBoarding,
                                                            )
                                                        } else if (portionWarn != null) {
                                                            TonalBadge(text = portionWarn, tone = BadgeTone.MID)
                                                        }
                                                    }
                                                }
                                            } else {
                                                Box(
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .padding(bottom = 8.dp),
                                                ) {
                                                    if (boardingSug != null) {
                                                        BoardingPositionStrip(
                                                            suggestion = boardingSug,
                                                            expanded = isBoardingExpanded,
                                                            onToggleExpanded = onToggleBoarding,
                                                        )
                                                    } else if (portionWarn != null) {
                                                        TonalBadge(text = portionWarn, tone = BadgeTone.MID)
                                                    }
                                                }
                                            }
                                        }

                                        // Train mid row with continuous vertical spine track
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .height(IntrinsicSize.Min),
                                            horizontalArrangement = Arrangement.spacedBy(ledgerRowGap),
                                        ) {
                                            Box(
                                                modifier = Modifier
                                                    .width(ledgerMetrics.leftWidth + 6.dp + ledgerMetrics.estWidth)
                                                    .padding(top = 2.dp, bottom = 8.dp),
                                                contentAlignment = Alignment.CenterEnd,
                                            ) {
                                                Text(
                                                    text = "${BerlinClock.fmtDur(max(1, lg.arrMin - lg.depMin))} sched",
                                                    style = MaterialTheme.typography.bodySmall.tnum(),
                                                    color = cs.onSurfaceVariant,
                                                    textAlign = TextAlign.End,
                                                    maxLines = 1,
                                                    softWrap = false,
                                                    overflow = TextOverflow.Ellipsis,
                                                )
                                            }
                                            Box(
                                                modifier = Modifier
                                                    .width(12.dp)
                                                    .fillMaxHeight(),
                                                contentAlignment = Alignment.Center,
                                            ) {
                                                Box(
                                                    modifier = Modifier
                                                        .width(2.5.dp)
                                                        .fillMaxHeight()
                                                        .background(prodColor.stroke),
                                                )
                                            }
                                            Column(
                                                modifier = Modifier
                                                    .weight(1f)
                                                    .padding(start = 2.dp, bottom = 8.dp),
                                                verticalArrangement = Arrangement.spacedBy(6.dp),
                                            ) {
                                                FlowRow(
                                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                                    itemVerticalAlignment = Alignment.CenterVertically,
                                                ) {
                                                    ProductPill(lg.routeShort, lg.trainCat)
                                                    if (!lg.terminusName.isNullOrBlank()) {
                                                        Text(
                                                            "→ ${StationUtils.shortHubName(lg.terminusName)}",
                                                            style = MaterialTheme.typography.bodySmall,
                                                            color = cs.onSurfaceVariant,
                                                        )
                                                    }
                                                    if (lg.liveCanceled) {
                                                        TonalBadge("Canceled", BadgeTone.BAD)
                                                    } else if (lg.isTelemetryMissing == true) {
                                                        Text(
                                                            ForecastDomain.legNoLiveText(lg, arrEstD.roundToInt()),
                                                            style = MaterialTheme.typography.bodySmall.tnum(),
                                                            color = cs.onSurfaceVariant,
                                                        )
                                                    }
                                                }
                                                FlowRow(
                                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                                ) {
                                                    if (hasInlineStops) {
                                                        RtrCompactPillButton(
                                                            text = interCount?.let { "$it ${if (it == 1) "stop" else "stops"}" } ?: "Stops",
                                                            onClick = {
                                                                val nextOpen = !isInlineOpen
                                                                expandedInlineLegs[li] = nextOpen
                                                                if (nextOpen) {
                                                                    controller.loadTrip(lg.tripId, tripDate, false, lg.fromId, lg.toId)
                                                                }
                                                            },
                                                            trailingIcon = if (isInlineOpen) RtrIcons.ExpandLess else RtrIcons.ExpandMore,
                                                            containerColor = rtr.cardHighestSurface,
                                                            contentColor = cs.primary,
                                                            border = BorderStroke(1.dp, cs.primary.copy(alpha = 0.28f)),
                                                            minHeight = RtrTokens.CompactChipHeight,
                                                            contentPadding = RtrTokens.CompactChipPadding,
                                                        )
                                                    }
                                                    RtrCompactPillButton(
                                                        text = "Full trip →",
                                                        onClick = { controller.openTripTrajectory(it.id, lg.tripId, tripDate) },
                                                        containerColor = rtr.cardHighestSurface,
                                                        contentColor = cs.primary,
                                                        border = BorderStroke(1.dp, cs.primary.copy(alpha = 0.28f)),
                                                        minHeight = RtrTokens.CompactChipHeight,
                                                        contentPadding = RtrTokens.CompactChipPadding,
                                                    )
                                                }
                                            }
                                        }

                                        // Inline expanded intermediate stops
                                        AnimatedVisibility(visible = isInlineOpen) {
                                            Surface(
                                                shape = RoundedCornerShape(RtrTokens.StripRadius),
                                                color = rtr.cardHighestSurface,
                                                border = BorderStroke(1.dp, rtr.cardBorder),
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(vertical = 4.dp),
                                            ) {
                                                Column(
                                                    modifier = Modifier.padding(if (isCompactFont) 8.dp else 10.dp),
                                                    verticalArrangement = Arrangement.spacedBy(6.dp),
                                                ) {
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
                                                                Text(inlineEntry.error, style = MaterialTheme.typography.bodySmall, color = rtr.bad, modifier = Modifier.weight(1f))
                                                                RtrCompactPillButton(
                                                                    text = "Retry",
                                                                    onClick = { controller.loadTrip(lg.tripId, tripDate, true, lg.fromId, lg.toId) },
                                                                    minHeight = 32.dp,
                                                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                                                )
                                                            }
                                                        }
                                                        inlineEntry?.data != null -> {
                                                            val seg = TripStops.sliceTripStopsBySegment(inlineEntry.data.stops, lg.fromId, lg.toId)
                                                            if (seg.mid.isEmpty()) {
                                                                Text(
                                                                    "Nonstop between ${StationUtils.shortHubName(lg.fromName)} and ${StationUtils.shortHubName(lg.toName)}.",
                                                                    style = MaterialTheme.typography.bodySmall,
                                                                    color = cs.onSurfaceVariant,
                                                                )
                                                            } else {
                                                                seg.mid.forEach { st ->
                                                                    val arrDb = st.liveArrDelayMin ?: st.liveDelayMin
                                                                    val arrEst = st.expectedArrDelayMin ?: st.expectedDelayMin ?: 0.0
                                                                    Row(
                                                                        verticalAlignment = Alignment.CenterVertically,
                                                                        horizontalArrangement = Arrangement.spacedBy(if (isCompactFont) 4.dp else 8.dp),
                                                                        modifier = Modifier.fillMaxWidth(),
                                                                    ) {
                                                                        LedgerTimeCells(
                                                                            kind = null,
                                                                            schedMin = st.arrMin,
                                                                            estDelayRaw = arrEst,
                                                                            dbDelayRaw = arrDb,
                                                                            canceled = st.liveCanceled,
                                                                            hasOvernight = spineHasOvernight,
                                                                        )
                                                                        FlowRow(
                                                                            modifier = Modifier.weight(1f),
                                                                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                                            verticalArrangement = Arrangement.spacedBy(2.dp),
                                                                            itemVerticalAlignment = Alignment.CenterVertically,
                                                                        ) {
                                                                            Text(
                                                                                text = st.stationName,
                                                                                style = inlineStopStyle,
                                                                            )
                                                                            if (!st.track.isNullOrBlank()) {
                                                                                TrackBadge(st.track!!, st.trackChanged == true)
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

                                        // Arrival stop row with continuous upward spine into filled dot
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .height(IntrinsicSize.Min),
                                            horizontalArrangement = Arrangement.spacedBy(ledgerRowGap),
                                        ) {
                                            LedgerTimeCells(
                                                schedMin = lg.arrMin,
                                                estDelayRaw = arrEstD,
                                                dbDelayRaw = dbArrD,
                                                canceled = lg.liveCanceled,
                                                hasOvernight = spineHasOvernight,
                                            )
                                            Box(
                                                modifier = Modifier
                                                    .width(12.dp)
                                                    .fillMaxHeight(),
                                                contentAlignment = Alignment.TopCenter,
                                            ) {
                                                Box(
                                                    modifier = Modifier
                                                        .width(2.5.dp)
                                                        .height(10.dp)
                                                        .background(prodColor.stroke),
                                                )
                                                Box(
                                                    modifier = Modifier
                                                        .padding(top = 5.dp)
                                                        .size(10.dp)
                                                        .clip(CircleShape)
                                                        .background(prodColor.stroke),
                                                )
                                            }
                                            FlowRow(
                                                modifier = Modifier
                                                    .weight(1f)
                                                    .padding(start = 2.dp),
                                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                verticalArrangement = Arrangement.spacedBy(4.dp),
                                                itemVerticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                Text(
                                                    text = StationUtils.shortHubName(lg.toName),
                                                    style = endpointStationStyle,
                                                )
                                                if (!lg.arrTrack.isNullOrBlank()) {
                                                    TrackBadge(track = lg.arrTrack!!, changed = trackChg.arr)
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Interactive Transfer Node
                            if (tn != null) {
                                val hubShort = StationUtils.shortHubName(tn.hubName ?: tn.stationName)
                                val ovKey = tn.overrideKey ?: tn.stationId
                                val defWalk = tn.defaultWalkMin ?: tn.minTransferMin
                                val floorWalk = tn.floorWalkMin ?: defWalk
                                val ovWalkMin = hubWalks[ovKey]?.walkMin
                                val isDetailLoading = uiState.planner.loading || uiState.planner.isRevalidating
                                val isResettingWalk = ovWalkMin == null && tn.isUserOverride == true && isDetailLoading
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
                                val risk = PlannerDomain.transferRiskAssessment(it, tn, li, simOverrides.keys.toList())
                                val riskTone = when {
                                    isWalkTooLong -> BadgeTone.BAD
                                    risk.level == RiskLevel.BAD -> BadgeTone.BAD
                                    risk.level == RiskLevel.MID -> BadgeTone.MID
                                    risk.level == RiskLevel.NONE -> BadgeTone.NEUTRAL
                                    else -> BadgeTone.GOOD
                                }
                                val isEditingWalk = editingWalkIdx == li

                                Surface(
                                    shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                                    color = rtr.cardAltSurface,
                                    border = BorderStroke(
                                        width = if (li == selectedTransferIdx) 1.5.dp else 1.dp,
                                        color = if (li == selectedTransferIdx) cs.primary else rtr.cardBorder,
                                    ),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clickable {
                                            selectedTransferIdx = li
                                            selectedHistOutcome = 0
                                            histTab = HistogramTab.TRANSFER
                                        },
                                ) {
                                    Column(
                                        modifier = Modifier.padding(RtrTokens.InnerCardPadding),
                                        verticalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                            verticalAlignment = Alignment.CenterVertically,
                                        ) {
                                            Row(
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                                modifier = Modifier.weight(1f).padding(end = 8.dp),
                                            ) {
                                                Icon(RtrIcons.Walk, contentDescription = null, modifier = Modifier.size(15.dp), tint = cs.onSurfaceVariant)
                                                Text(
                                                    text = "${effBuf}m transfer at $hubShort",
                                                    style = MaterialTheme.typography.titleSmall.tnum(),
                                                )
                                            }
                                            TonalBadge(
                                                text = when {
                                                    isWalkTooLong -> "Too tight"
                                                    tn.catchProb != null -> "${PlannerDomain.pct(tn.catchProb)} catch"
                                                    else -> fcLabel.short
                                                },
                                                tone = riskTone,
                                            )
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

                                        if (risk.reason.isNotBlank()) {
                                            Text(
                                                text = risk.reason,
                                                style = MaterialTheme.typography.bodySmall.tnum(),
                                                color = if (risk.level == RiskLevel.BAD) rtr.bad else cs.onSurfaceVariant,
                                            )
                                        }

                                        // Walk-vs-margin split bar + concise summary
                                        Column(
                                            modifier = Modifier.fillMaxWidth(),
                                            verticalArrangement = Arrangement.spacedBy(5.dp),
                                        ) {
                                            val totalSpan = max(effBuf, activeWalkMin).coerceAtLeast(1)
                                            val walkFraction = (activeWalkMin.toFloat() / totalSpan.toFloat()).coerceIn(0.12f, 1f)
                                            val marginColor = when {
                                                isWalkTooLong || risk.level == RiskLevel.BAD -> rtr.bad
                                                risk.level == RiskLevel.MID -> rtr.warn
                                                else -> rtr.good
                                            }
                                            Box(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .height(6.dp)
                                                    .clip(RoundedCornerShape(RtrTokens.PillRadius))
                                                    .background(rtr.cardHighestSurface),
                                            ) {
                                                Row(modifier = Modifier.fillMaxSize()) {
                                                    Box(
                                                        modifier = Modifier
                                                            .weight(walkFraction)
                                                            .fillMaxHeight()
                                                            .background(cs.outline.copy(alpha = 0.65f)),
                                                    )
                                                    val marginFraction = (1f - walkFraction).coerceAtLeast(0f)
                                                    if (marginFraction > 0.01f && !isWalkTooLong) {
                                                        Box(
                                                            modifier = Modifier
                                                                .weight(marginFraction)
                                                                .fillMaxHeight()
                                                                .background(marginColor),
                                                        )
                                                    }
                                                }
                                            }
                                            Text(
                                                text = if (isWalkPending) {
                                                    "Walk: ${activeWalkMin}m (updating… · default ${defWalk}m · min ~${floorWalk}m)"
                                                } else {
                                                    "Walk: ${activeWalkMin}m (default ${defWalk}m · min ~${floorWalk}m)"
                                                },
                                                style = MaterialTheme.typography.bodySmall.tnum(),
                                                color = cs.onSurfaceVariant,
                                            )
                                            FlowRow(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                verticalArrangement = Arrangement.spacedBy(6.dp),
                                            ) {
                                                RtrCompactPillButton(
                                                    text = "Recovery options",
                                                    onClick = {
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
                                                    },
                                                    containerColor = cs.secondaryContainer,
                                                    contentColor = cs.onSecondaryContainer,
                                                    minHeight = RtrTokens.CompactPillMinHeight,
                                                    contentPadding = RtrTokens.CompactPillPadding,
                                                )
                                                RtrCompactPillButton(
                                                    text = if (isEditingWalk) "Done" else "Edit walk",
                                                    onClick = { editingWalkIdx = if (isEditingWalk) null else li },
                                                    containerColor = Color.Transparent,
                                                    contentColor = cs.primary,
                                                    border = BorderStroke(1.dp, cs.outlineVariant),
                                                    minHeight = RtrTokens.CompactPillMinHeight,
                                                    contentPadding = RtrTokens.CompactPillPadding,
                                                )
                                                if (isCustomWalk) {
                                                    RtrCompactPillButton(
                                                        text = "Reset",
                                                        onClick = {
                                                            controller.resetHubWalk(ovKey)
                                                            editingWalkIdx = null
                                                        },
                                                        containerColor = Color.Transparent,
                                                        contentColor = rtr.bad,
                                                        border = BorderStroke(1.dp, rtr.bad.copy(alpha = 0.45f)),
                                                        minHeight = RtrTokens.CompactPillMinHeight,
                                                        contentPadding = RtrTokens.CompactPillPadding,
                                                    )
                                                }
                                            }
                                        }

                                        AnimatedVisibility(visible = isEditingWalk) {
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                OutlinedButton(
                                                    onClick = { stepWalk(max(2, activeWalkMin - 1)) },
                                                    enabled = activeWalkMin > 2,
                                                    shape = CircleShape,
                                                    contentPadding = PaddingValues(0.dp),
                                                    modifier = Modifier
                                                        .size(40.dp)
                                                        .semantics { contentDescription = "Decrease walk time at $hubShort" },
                                                ) { Text("−", fontSize = 18.sp, maxLines = 1, softWrap = false) }
                                                Text(
                                                    text = "${activeWalkMin}m",
                                                    style = MaterialTheme.typography.titleMedium.tnum(),
                                                    fontWeight = FontWeight.Bold,
                                                    modifier = Modifier.defaultMinSize(minWidth = 40.dp),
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
                                                ) { Text("+", fontSize = 18.sp, maxLines = 1, softWrap = false) }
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
