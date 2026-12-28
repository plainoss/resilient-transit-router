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
import androidx.compose.foundation.lazy.itemsIndexed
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
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.TicketMode
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.domain.TripStopInfo
import de.rtr.mobile.domain.TripStops
import de.rtr.mobile.location.GpsSourceBadge
import de.rtr.mobile.location.PinnedTripProgress
import de.rtr.mobile.location.TrackingState
import de.rtr.mobile.ui.components.BadgeTone
import de.rtr.mobile.ui.components.LedgerTimeCells
import de.rtr.mobile.ui.components.ProductPill
import de.rtr.mobile.ui.components.RtrCompactPillButton
import de.rtr.mobile.ui.components.RtrRevalidateHairline
import de.rtr.mobile.ui.components.TonalBadge
import de.rtr.mobile.ui.components.TrackBadge
import de.rtr.mobile.ui.components.displayLabel
import de.rtr.mobile.ui.components.formatFeedAge
import de.rtr.mobile.ui.components.liveFlashHighlight
import de.rtr.mobile.ui.components.rememberLedgerColumnMetrics
import de.rtr.mobile.ui.components.rememberLiveFlashMap
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.ActiveTrackingUi
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrAppUiState
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.rtrSpring
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.max
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun TripTrajectoryScreen(
    depId: String?,
    tripId: String,
    date: String,
    uiState: RtrAppUiState,
    controller: RtrAppController,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current

    val it = remember(uiState.planner.routeData?.itineraries, depId) {
        if (depId != null) uiState.planner.routeData?.itineraries?.firstOrNull { x -> x.id == depId } else null
    }
    val leg = remember(it, tripId) { it?.legs?.firstOrNull { l -> l.tripId == tripId } }
    val tripKey = TripStops.tripCacheKey(tripId, date)
    val tripEntry = uiState.tripCache[tripKey]
    val trajectory = tripEntry?.data
    val loading = trajectory == null && (tripEntry == null || tripEntry.isRevalidating)

    LaunchedEffect(tripId, date) {
        controller.loadTrip(tripId, date, false, leg?.fromId, leg?.toId)
    }

    var showUpstream by remember(tripId, date) { mutableStateOf(false) }
    var showOnward by remember(tripId, date) { mutableStateOf(false) }
    var expandedStopSeq by remember(tripId, date) { mutableStateOf<Int?>(null) }

    val stops = trajectory?.stops.orEmpty()
    val skippedStops = stops.filter { it.liveCanceled }
    val isAllStopsSkipped = trajectory?.liveCanceled != true && stops.isNotEmpty() && skippedStops.size >= stops.size
    val hasPartialBypass = trajectory?.liveCanceled != true && skippedStops.isNotEmpty() && !isAllStopsSkipped
    val seg = remember(stops, leg?.fromId, leg?.toId) {
        TripStops.sliceTripStopsBySegment(stops, leg?.fromId, leg?.toId)
    }
    val visibleStops = remember(seg, showUpstream, showOnward) {
        buildList {
            if (showUpstream) addAll(seg.upstream)
            addAll(seg.ridden)
            if (showOnward) addAll(seg.onward)
        }
    }

    val tracking = uiState.tracking
    val isTrackingThisTrip = tracking != null &&
        (tracking.metadata.tripId == tripId || (depId != null && tracking.metadata.depId == depId))

    val tripFlashValues = remember(trajectory, stops, seg.ridden, leg, isAllStopsSkipped) {
        val boardSeq = seg.ridden.firstOrNull()?.seq
        val alightSeq = seg.ridden.lastOrNull()?.seq
        buildMap {
            put("trip:canceled", if (trajectory?.liveCanceled == true || isAllStopsSkipped) "1" else "0")
            stops.forEach { st ->
                val isBoard = boardSeq == st.seq
                val isAlight = alightSeq == st.seq
                val arrLive = if (isAlight && leg != null) {
                    PlannerDomain.legDbArrDelay(leg)?.toDouble()
                } else {
                    st.liveArrDelayMin ?: st.liveDelayMin
                }
                val arrEst = if (isAlight && leg != null) {
                    PlannerDomain.legEstArrDelay(leg).toDouble()
                } else {
                    st.expectedArrDelayMin ?: st.liveArrDelayMin ?: st.expectedDelayMin ?: 0.0
                }
                val depLive = if (isBoard && leg != null) {
                    PlannerDomain.legDbDepDelay(leg)?.toDouble()
                } else {
                    st.liveDepDelayMin ?: st.liveDelayMin
                }
                val depEst = if (isBoard && leg != null) {
                    PlannerDomain.legEstDepDelay(leg).toDouble()
                } else {
                    st.expectedDepDelayMin ?: st.liveDepDelayMin ?: st.expectedDelayMin ?: 0.0
                }
                put("stop:${st.seq}:arrDb", "${arrLive?.roundToInt() ?: ""}")
                put("stop:${st.seq}:arrEst", "${arrEst.roundToInt()}")
                put("stop:${st.seq}:depDb", "${depLive?.roundToInt() ?: ""}")
                put("stop:${st.seq}:depEst", "${depEst.roundToInt()}")
                put("stop:${st.seq}:track", "${st.track.orEmpty()}:${st.trackChanged == true}")
                put("stop:${st.seq}:canceled", if (st.liveCanceled) "1" else "0")
            }
        }
    }
    val tripFlashMap = rememberLiveFlashMap(
        resetKey = "$tripId|$date",
        values = tripFlashValues,
    )
    fun tfTok(key: String): Int = tripFlashMap[key] ?: 0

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
                            Icon(RtrIcons.ArrowBack, contentDescription = "Back")
                        }
                    },
                    title = {
                        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            val rShort = trajectory?.routeShort ?: leg?.routeShort ?: tripId
                            val cat = trajectory?.trainCat ?: leg?.trainCat ?: ""
                            ProductPill(rShort, cat)
                            val sub = when {
                                trajectory != null -> "${StationUtils.shortHubName(trajectory.originName)} → ${StationUtils.shortHubName(trajectory.terminusName)} (${trajectory.totalStops} stops)"
                                leg != null -> "${BerlinClock.fmtTime(leg.depMin)} ${StationUtils.shortHubName(leg.fromName)} → ${BerlinClock.fmtTime(leg.arrMin)} ${StationUtils.shortHubName(leg.toName)}"
                                else -> "Loading stop sequence…"
                            }
                            Text(
                                text = sub,
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = cs.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    },
                    actions = {
                        if (!isTrackingThisTrip && trajectory != null) {
                            RtrCompactPillButton(
                                text = "Track",
                                onClick = {
                                    if (it != null) controller.startTrackingItinerary(it)
                                    else controller.startTrackingSingleTrip(trajectory, depId)
                                },
                                leadingIcon = RtrIcons.MyLocation,
                                containerColor = cs.primaryContainer,
                                contentColor = cs.onPrimaryContainer,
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
                visible = trajectory != null && tripEntry.isRevalidating,
                modifier = Modifier.align(Alignment.BottomCenter),
            )
        }

        // Multi-leg switcher tabs
        if (it != null && it.legs.size > 1) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(horizontal = 14.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                it.legs.forEach { lg ->
                    val selected = lg.tripId == tripId
                    FilterChip(
                        selected = selected,
                        onClick = { controller.openTripTrajectory(depId, lg.tripId, date) },
                        leadingIcon = if (selected) {
                            { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(15.dp)) }
                        } else null,
                        label = { Text(TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)) },
                    )
                }
            }
        }

        LazyColumn(
            contentPadding = PaddingValues(12.dp, 12.dp, 12.dp, 96.dp),
            verticalArrangement = Arrangement.spacedBy(RtrTokens.ScreenItemSpacing),
            modifier = Modifier.fillMaxSize(),
        ) {
            // Live GPS Overlay Panel
            if (isTrackingThisTrip) {
                item(key = "gps-overlay-panel") {
                    LiveGpsOverlayPanel(
                        tracking = tracking,
                        onBoardedNextTrain = { controller.markBoardedNextTrain() },
                        onExploreRecovery = { hubName ->
                            val transferIdx = tracking.progress?.activeLegIndex ?: 0
                            val tn = it?.transferNodes?.getOrNull(transferIdx)
                                ?: it?.transferNodes?.firstOrNull { node ->
                                    StationUtils.shortHubName(node.hubName ?: node.stationName).equals(hubName, ignoreCase = true) ||
                                        node.stationName.equals(hubName, ignoreCase = true)
                                }
                            val stId = tn?.stationId
                                ?: leg?.toId
                                ?: trajectory?.stops?.lastOrNull()?.stationId
                                ?: ""
                            val nextLegDep = it?.legs?.getOrNull(transferIdx + 1)?.depMin
                            controller.openRecoverySheet(
                                stationId = stId,
                                stationName = tn?.hubName ?: tn?.stationName ?: hubName,
                                scheduledTransferDepMin = nextLegDep,
                                fallbacks = tn?.fallbacks.orEmpty(),
                                planScheduledArrMin = it?.scheduledArrMin,
                                originCancelFallbacks = if (tn == null) it?.originCancelFallbacks.orEmpty() else emptyList(),
                                transferNode = tn,
                                destName = it?.legs?.lastOrNull()?.toName ?: trajectory?.terminusName,
                                depId = depId,
                            )
                        },
                        onWrongTrainModeB = { controller.openModeBSheet(true) },
                        onStopTracking = { controller.stopTracking() },
                    )
                }
            } else {
                item(key = "mode-b-quick-trigger") {
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        OutlinedButton(
                            onClick = { controller.openModeBSheet(true) },
                            contentPadding = RtrTokens.SecondaryButtonPadding,
                            modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        ) {
                            Icon(RtrIcons.MyLocation, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(
                                strings.identifyMyTrainCta,
                                textAlign = TextAlign.Center,
                                maxLines = 2,
                            )
                        }
                        if (trajectory != null || it != null) {
                            FilledTonalButton(
                                onClick = {
                                    val viewedLegIdx = it?.legs?.indexOfFirst { l -> l.tripId == tripId }?.takeIf { idx -> idx >= 0 } ?: 0
                                    val tn = it?.transferNodes?.getOrNull(viewedLegIdx)
                                    val stId = tn?.stationId
                                        ?: leg?.toId
                                        ?: trajectory?.stops?.lastOrNull { s -> !s.liveCanceled }?.stationId
                                        ?: ""
                                    val stName = tn?.hubName ?: tn?.stationName ?: leg?.toName ?: trajectory?.originName ?: "Station"
                                    val nextDep = it?.legs?.getOrNull(viewedLegIdx + 1)?.depMin ?: leg?.depMin
                                    controller.openRecoverySheet(
                                        stationId = stId,
                                        stationName = stName,
                                        scheduledTransferDepMin = nextDep,
                                        fallbacks = tn?.fallbacks.orEmpty(),
                                        planScheduledArrMin = it?.scheduledArrMin,
                                        originCancelFallbacks = if (tn == null) it?.originCancelFallbacks.orEmpty() else emptyList(),
                                        transferNode = tn,
                                        destName = it?.legs?.lastOrNull()?.toName ?: trajectory?.terminusName,
                                        depId = depId,
                                    )
                                },
                                contentPadding = RtrTokens.SecondaryButtonPadding,
                                modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                            ) {
                                Text(strings.missedRerouteCta, maxLines = 1, softWrap = false)
                            }
                        }
                    }
                }
            }

            // Cancellation / diversion banners
            if (trajectory?.liveCanceled == true || isAllStopsSkipped) {
                item(key = "cancel-banner") {
                    Surface(
                        shape = RoundedCornerShape(12.dp),
                        color = rtr.badContainer,
                        modifier = Modifier
                            .fillMaxWidth()
                            .liveFlashHighlight(tfTok("trip:canceled"), cornerRadius = 12.dp, maxAlpha = 0.2f, tintOverride = rtr.bad),
                    ) {
                        Row(modifier = Modifier.padding(12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(RtrIcons.Warning, contentDescription = null, tint = rtr.onBadContainer, modifier = Modifier.size(18.dp))
                            Text(
                                text = if (trajectory?.liveCanceled == true) {
                                    "This train is marked canceled in live feeds."
                                } else {
                                    "Full cancellation: all ${stops.size} stops skipped / canceled."
                                },
                                style = MaterialTheme.typography.bodyMedium,
                                color = rtr.onBadContainer,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    }
                }
            } else if (hasPartialBypass) {
                item(key = "bypass-banner") {
                    Surface(shape = RoundedCornerShape(12.dp), color = rtr.warnContainer, modifier = Modifier.fillMaxWidth()) {
                        Row(modifier = Modifier.padding(12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(RtrIcons.Warning, contentDescription = null, tint = rtr.onWarnContainer, modifier = Modifier.size(18.dp))
                            Text(
                                text = "Partial diversion: ${skippedStops.size} of ${stops.size} stops skipped / bypassed.",
                                style = MaterialTheme.typography.bodySmall,
                                color = rtr.onWarnContainer,
                            )
                        }
                    }
                }
            }

            // Loading / Error
            if (loading) {
                item(key = "trip-loading") {
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(20.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        CircularProgressIndicator()
                        Spacer(Modifier.width(12.dp))
                        Text("Loading stop sequence…", style = MaterialTheme.typography.bodyMedium)
                    }
                }
            } else if (trajectory == null && tripEntry.error != null) {
                item(key = "trip-error") {
                    Surface(
                        shape = RoundedCornerShape(12.dp),
                        color = rtr.badContainer,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Row(
                            modifier = Modifier.padding(12.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(tripEntry.error, style = MaterialTheme.typography.bodySmall, color = rtr.onBadContainer, modifier = Modifier.weight(1f))
                            TextButton(onClick = { controller.loadTrip(tripId, date, true, leg?.fromId, leg?.toId) }) {
                                Text("Try again", color = rtr.onBadContainer)
                            }
                        }
                    }
                }
            }

            if (trajectory != null && stops.isNotEmpty()) {
                val hasAnyLiveStop = stops.any { it.liveDepDelayMin != null || it.liveArrDelayMin != null || it.liveCanceled }
                val stopLabels = PlannerDomain.ledgerColumnLabels(hasAnyLiveStop)
                val trajectoryHasOvernight = visibleStops.any { st ->
                    val arrD = (st.liveArrDelayMin ?: st.liveDelayMin)?.roundToInt() ?: 0
                    val arrE = (st.expectedArrDelayMin ?: st.liveArrDelayMin ?: st.expectedDelayMin ?: 0.0).roundToInt()
                    val depD = (st.liveDepDelayMin ?: st.liveDelayMin)?.roundToInt() ?: 0
                    val depE = (st.expectedDepDelayMin ?: st.liveDepDelayMin ?: st.expectedDelayMin ?: 0.0).roundToInt()
                    st.arrMin !in 0..1439 ||
                        st.depMin !in 0..1439 ||
                        (st.arrMin + arrD) !in 0..1439 ||
                        (st.arrMin + arrE) !in 0..1439 ||
                        (st.depMin + depD) !in 0..1439 ||
                        (st.depMin + depE) !in 0..1439
                }

                item(key = "ledger-hdr") {
                    val ledgerMetrics = rememberLedgerColumnMetrics(hasKind = true, hasOvernight = trajectoryHasOvernight)
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(horizontal = RtrTokens.InnerCardPadding),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            stopLabels.leftCol,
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
                        Spacer(Modifier.width(11.dp))
                        Text(
                            "Stop (arr / dep)",
                            style = MaterialTheme.typography.labelSmall,
                            color = cs.onSurfaceVariant,
                            modifier = Modifier.padding(start = 2.dp),
                        )
                    }
                }

                if (seg.upstream.isNotEmpty()) {
                    item(key = "upstream-toggle") {
                        Surface(
                            onClick = { showUpstream = !showUpstream },
                            shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                            color = rtr.cardAltSurface,
                            border = BorderStroke(1.dp, rtr.cardBorder),
                            modifier = Modifier
                                .fillMaxWidth()
                                .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 12.dp, vertical = 10.dp),
                                horizontalArrangement = Arrangement.Center,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Icon(
                                    if (showUpstream) RtrIcons.ExpandMore else RtrIcons.ExpandLess,
                                    contentDescription = null,
                                    tint = cs.primary,
                                    modifier = Modifier.size(18.dp),
                                )
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = if (showUpstream) {
                                        "Hide ${seg.upstream.size} earlier ${if (seg.upstream.size == 1) "stop" else "stops"}"
                                    } else {
                                        "${seg.upstream.size} earlier ${if (seg.upstream.size == 1) "stop" else "stops"} from ${trajectory.originName}"
                                    },
                                    style = MaterialTheme.typography.labelLarge.tnum(),
                                    color = cs.primary,
                                    textAlign = TextAlign.Center,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f, fill = false),
                                )
                            }
                        }
                    }
                }

                val riddenSeqs = seg.ridden.map { it.seq }.toSet()
                itemsIndexed(visibleStops, key = { idx, st -> "${st.seq}-${st.stationId}-$idx" }) { _, st ->
                    val isBoard = seg.ridden.firstOrNull()?.seq == st.seq
                    val isAlight = seg.ridden.lastOrNull()?.seq == st.seq
                    val isRidden = st.seq in riddenSeqs
                    val isOrigin = stops.firstOrNull()?.seq == st.seq
                    val isTerminus = stops.lastOrNull()?.seq == st.seq
                    val isExpanded = expandedStopSeq == st.seq && !st.liveCanceled

                    val arrSched = if (isAlight && leg != null) leg.arrMin else st.arrMin
                    val arrLive = if (isAlight && leg != null) PlannerDomain.legDbArrDelay(leg)?.toDouble() else (st.liveArrDelayMin ?: st.liveDelayMin)
                    val arrEst = if (isAlight && leg != null) PlannerDomain.legEstArrDelay(leg).toDouble() else (st.expectedArrDelayMin ?: st.liveArrDelayMin ?: st.expectedDelayMin ?: 0.0)

                    val depSched = if (isBoard && leg != null) leg.depMin else st.depMin
                    val depLive = if (isBoard && leg != null) PlannerDomain.legDbDepDelay(leg)?.toDouble() else (st.liveDepDelayMin ?: st.liveDelayMin)
                    val depEst = if (isBoard && leg != null) PlannerDomain.legEstDepDelay(leg).toDouble() else (st.expectedDepDelayMin ?: st.liveDepDelayMin ?: st.expectedDelayMin ?: 0.0)

                    val showArr = !isOrigin && !(isBoard && !showUpstream)
                    val showDep = !isTerminus
                    val isGpsActiveStop = isTrackingThisTrip && tracking.progress?.nextStopName == st.stationName
                    val cardBg = if (isGpsActiveStop) {
                        cs.primaryContainer.copy(alpha = if (rtr.isDark) 0.22f else 0.35f)
                    } else {
                        rtr.cardSurface
                    }
                    val spineColor = if (isRidden) cs.primary else cs.outlineVariant

                    Surface(
                        onClick = {
                            if (!st.liveCanceled) {
                                expandedStopSeq = if (isExpanded) null else st.seq
                            }
                        },
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        color = cardBg,
                        border = BorderStroke(1.dp, if (isGpsActiveStop) cs.primary else rtr.cardBorder),
                        modifier = Modifier
                            .fillMaxWidth()
                            .animateItem(placementSpec = rtrSpring()),
                    ) {
                        Column(
                            modifier = Modifier.padding(RtrTokens.InnerCardPadding),
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(IntrinsicSize.Min),
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Box(
                                    modifier = Modifier.padding(bottom = if (showArr && showDep) 4.dp else 0.dp),
                                    contentAlignment = Alignment.Center,
                                ) {
                                    LedgerTimeCells(
                                        kind = if (showArr) "arr" else "dep",
                                        schedMin = if (showArr) arrSched else depSched,
                                        estDelayRaw = if (showArr) arrEst else depEst,
                                        dbDelayRaw = if (showArr) arrLive else depLive,
                                        canceled = st.liveCanceled,
                                        hasOvernight = trajectoryHasOvernight,
                                        flashDb = tfTok(if (showArr) "stop:${st.seq}:arrDb" else "stop:${st.seq}:depDb"),
                                        flashEst = tfTok(if (showArr) "stop:${st.seq}:arrEst" else "stop:${st.seq}:depEst"),
                                        flashCanceled = tfTok("stop:${st.seq}:canceled"),
                                    )
                                }
                                Box(
                                    modifier = Modifier
                                        .width(11.dp)
                                        .fillMaxHeight(),
                                    contentAlignment = Alignment.TopCenter,
                                ) {
                                    if (showArr && showDep) {
                                        Box(
                                            modifier = Modifier
                                                .padding(top = 9.dp)
                                                .width(2.5.dp)
                                                .fillMaxHeight()
                                                .background(spineColor),
                                        )
                                    }
                                    if (isBoard || isAlight) {
                                        Box(
                                            modifier = Modifier
                                                .padding(top = 4.dp)
                                                .size(11.dp)
                                                .clip(CircleShape)
                                                .background(cardBg)
                                                .border(2.5.dp, cs.primary, CircleShape),
                                        )
                                    } else {
                                        Box(
                                            modifier = Modifier
                                                .padding(top = 5.dp)
                                                .size(9.dp)
                                                .clip(CircleShape)
                                                .background(if (isRidden) cs.primary else cs.outline),
                                        )
                                    }
                                }
                                Column(
                                    modifier = Modifier
                                        .weight(1f)
                                        .padding(start = 2.dp, bottom = if (showArr && showDep) 4.dp else 0.dp),
                                ) {
                                    FlowRow(
                                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                                        verticalArrangement = Arrangement.spacedBy(4.dp),
                                        itemVerticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Text(
                                            text = st.stationName,
                                            style = MaterialTheme.typography.titleSmall,
                                            fontWeight = if (isBoard || isAlight || isGpsActiveStop) FontWeight.Bold else FontWeight.Medium,
                                        )
                                        if (isBoard) TonalBadge("Board", BadgeTone.BRAND)
                                        if (isAlight) TonalBadge("Get off", BadgeTone.NEUTRAL)
                                        if (isGpsActiveStop) TonalBadge("Next stop", BadgeTone.GOOD)
                                        if (!st.track.isNullOrBlank()) {
                                            TrackBadge(
                                                track = st.track!!,
                                                changed = st.trackChanged == true,
                                                flashToken = tfTok("stop:${st.seq}:track"),
                                            )
                                        }
                                        if (st.liveCanceled) {
                                            TonalBadge(
                                                text = if (trajectory.liveCanceled) "Canceled" else "Skipped",
                                                tone = BadgeTone.BAD,
                                                modifier = Modifier.liveFlashHighlight(tfTok("stop:${st.seq}:canceled"), cornerRadius = 8.dp, maxAlpha = 0.25f, tintOverride = rtr.bad),
                                            )
                                        }
                                    }
                                }
                            }

                            if (showArr && showDep) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(IntrinsicSize.Min),
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    LedgerTimeCells(
                                        kind = "dep",
                                        schedMin = depSched,
                                        estDelayRaw = depEst,
                                        dbDelayRaw = depLive,
                                        canceled = st.liveCanceled,
                                        hasOvernight = trajectoryHasOvernight,
                                        flashDb = tfTok("stop:${st.seq}:depDb"),
                                        flashEst = tfTok("stop:${st.seq}:depEst"),
                                        flashCanceled = tfTok("stop:${st.seq}:canceled"),
                                    )
                                    Box(
                                        modifier = Modifier
                                            .width(11.dp)
                                            .fillMaxHeight(),
                                        contentAlignment = Alignment.Center,
                                    ) {
                                        Box(
                                            modifier = Modifier
                                                .width(2.5.dp)
                                                .fillMaxHeight()
                                                .background(spineColor),
                                        )
                                    }
                                    val dwell = max(0, depSched - arrSched)
                                    Text(
                                        text = if (dwell > 0) "${dwell}m dwell" else "brief stop",
                                        style = MaterialTheme.typography.bodySmall.tnum(),
                                        color = cs.onSurfaceVariant,
                                        modifier = Modifier.padding(start = 2.dp),
                                    )
                                }
                            }

                            AnimatedVisibility(visible = isExpanded) {
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(top = 6.dp)
                                        .background(rtr.cardAltSurface, RoundedCornerShape(8.dp))
                                        .padding(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(2.dp),
                                ) {
                                    if (showArr) {
                                        val expD = arrEst.roundToInt()
                                        val dbD = arrLive?.roundToInt()
                                        Text(
                                            text = "Arr Sched ${BerlinClock.fmtTime(arrSched)} · ${if (dbD != null) "DB ${BerlinClock.fmtTime(arrSched + dbD)} (${PlannerDomain.fmtDbStatus(dbD)})" else "no DB"} · Est ~${BerlinClock.fmtTime(arrSched + expD)} (${PlannerDomain.fmtDbStatus(expD)})",
                                            style = MaterialTheme.typography.bodySmall.tnum(),
                                            color = cs.onSurfaceVariant,
                                        )
                                    }
                                    if (showDep) {
                                        val expD = depEst.roundToInt()
                                        val dbD = depLive?.roundToInt()
                                        Text(
                                            text = "Dep Sched ${BerlinClock.fmtTime(depSched)} · ${if (dbD != null) "DB ${BerlinClock.fmtTime(depSched + dbD)} (${PlannerDomain.fmtDbStatus(dbD)})" else "no DB"} · Est ~${BerlinClock.fmtTime(depSched + expD)} (${PlannerDomain.fmtDbStatus(expD)})",
                                            style = MaterialTheme.typography.bodySmall.tnum(),
                                            color = cs.onSurfaceVariant,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                if (seg.onward.isNotEmpty()) {
                    item(key = "onward-toggle") {
                        Surface(
                            onClick = { showOnward = !showOnward },
                            shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                            color = rtr.cardAltSurface,
                            border = BorderStroke(1.dp, rtr.cardBorder),
                            modifier = Modifier
                                .fillMaxWidth()
                                .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 12.dp, vertical = 10.dp),
                                horizontalArrangement = Arrangement.Center,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Icon(
                                    if (showOnward) RtrIcons.ExpandLess else RtrIcons.ExpandMore,
                                    contentDescription = null,
                                    tint = cs.primary,
                                    modifier = Modifier.size(18.dp),
                                )
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = if (showOnward) {
                                        "Hide ${seg.onward.size} onward ${if (seg.onward.size == 1) "stop" else "stops"}"
                                    } else {
                                        "${seg.onward.size} onward ${if (seg.onward.size == 1) "stop" else "stops"} to ${trajectory.terminusName}"
                                    },
                                    style = MaterialTheme.typography.labelLarge.tnum(),
                                    color = cs.primary,
                                    textAlign = TextAlign.Center,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f, fill = false),
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun LiveGpsOverlayPanel(
    tracking: ActiveTrackingUi,
    onBoardedNextTrain: () -> Unit,
    onExploreRecovery: (String) -> Unit,
    onWrongTrainModeB: () -> Unit,
    onStopTracking: () -> Unit,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current
    val prog: PinnedTripProgress? = tracking.progress

    val badgeTone = when (prog?.sourceBadge) {
        GpsSourceBadge.GPS_LIVE, GpsSourceBadge.ONBOARD_WIFI -> BadgeTone.GOOD
        GpsSourceBadge.TUNNEL_ESTIMATED -> BadgeTone.MID
        GpsSourceBadge.LIVE_ONLY, null -> BadgeTone.NEUTRAL
    }
    val stateLabel = when (prog?.state) {
        TrackingState.PRE_BOARDING -> "Pre-boarding"
        TrackingState.AT_STATION -> "At station"
        TrackingState.IN_TRANSIT -> "In transit"
        TrackingState.APPROACHING_STOP -> "Approaching stop"
        TrackingState.TRANSFER_WALK -> "Transfer walk"
        TrackingState.ARRIVED -> "Arrived"
        TrackingState.GPS_LOST_DEGRADED -> "Tunnel / GPS degraded"
        TrackingState.OFF_ROUTE -> "Off route"
        null -> "Initializing"
    }

    Surface(
        shape = RoundedCornerShape(RtrTokens.CardRadius),
        color = cs.primaryContainer.copy(alpha = if (rtr.isDark) 0.25f else 0.40f),
        border = BorderStroke(1.5.dp, cs.primary),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(RtrTokens.CardPadding),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier.weight(1f),
                ) {
                    Icon(RtrIcons.MyLocation, contentDescription = null, tint = cs.primary, modifier = Modifier.size(18.dp))
                    Text("Live GPS Trip Overlay", style = MaterialTheme.typography.titleSmall)
                }
                TonalBadge(
                    text = prog?.sourceBadge?.displayLabel() ?: "Live only",
                    tone = badgeTone,
                )
            }

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                TonalBadge(stateLabel, BadgeTone.BRAND)
                if (prog?.approachingStopNudge == true) {
                    TonalBadge("Prepare to alight", BadgeTone.MID)
                }
                if (prog?.isMockUsed == true) {
                    TonalBadge("Mock GPS", BadgeTone.NEUTRAL)
                }
            }

            if (prog != null) {
                Text(
                    text = buildString {
                        append(prog.currentStopName)
                        prog.nextStopName?.let { append(" → $it") }
                    },
                    style = MaterialTheme.typography.bodyMedium,
                    fontWeight = FontWeight.SemiBold,
                )

                LinearProgressIndicator(
                    progress = { prog.segmentProgress.toFloat().coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth(),
                )

                FlowRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    val distStr = prog.remainingDistanceM?.let { d ->
                        if (d >= 1000.0) "${((d / 100.0).roundToInt() / 10.0)} km" else "${d.roundToInt()} m"
                    } ?: "—"
                    val etaStr = prog.gpsEtaSec?.let { sec ->
                        if (sec < 60L) "<1 min" else "${(sec / 60.0).roundToInt()} min"
                    } ?: "—"
                    val spdKmh = (prog.smoothedSpeedMps * 3.6).roundToInt()
                    Text(
                        "Remaining: $distStr",
                        style = MaterialTheme.typography.bodySmall.tnum(),
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(end = 8.dp),
                    )
                    Text(
                        if (prog.sourceBadge == GpsSourceBadge.ONBOARD_WIFI) "Onboard ETA: $etaStr" else "GPS ETA: $etaStr",
                        style = MaterialTheme.typography.bodySmall.tnum(),
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(end = 8.dp),
                    )
                    Text(
                        "$spdKmh km/h",
                        style = MaterialTheme.typography.bodySmall.tnum(),
                        color = cs.onSurfaceVariant,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
            }

            if (tracking.statusNote != null) {
                Text(tracking.statusNote, style = MaterialTheme.typography.bodySmall, color = rtr.warn)
            } else if (prog?.state == TrackingState.PRE_BOARDING && prog.sourceBadge == GpsSourceBadge.LIVE_ONLY) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    CircularProgressIndicator(modifier = Modifier.size(12.dp), strokeWidth = 1.75.dp)
                    Text(
                        "Acquiring initial GPS fix…",
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                    )
                }
            }

            // Transfer Risk Alert / Countdown
            val alert = prog?.transferRiskAlert
            if (alert != null) {
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = if (alert.missedLikely) rtr.badContainer else rtr.goodContainer,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(
                            text = if (alert.missedLikely) {
                                "Proactive Plan B Alert: Transfer at ${alert.stationName} likely missed (${alert.marginMin.roundToInt()}m margin)"
                            } else {
                                "Transfer at ${alert.stationName}: +${alert.marginMin.roundToInt()}m margin (${alert.effectiveBufferMin}m buffer)"
                            },
                            style = MaterialTheme.typography.bodySmall.tnum(),
                            color = if (alert.missedLikely) rtr.onBadContainer else rtr.onGoodContainer,
                            fontWeight = FontWeight.Bold,
                        )
                        if (alert.missedLikely && !alert.fallbackSummary.isNullOrBlank()) {
                            Text(
                                text = "Next option: ${alert.fallbackSummary}",
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = rtr.onBadContainer,
                            )
                        }
                        if (alert.missedLikely) {
                            FilledTonalButton(
                                onClick = { onExploreRecovery(alert.stationName) },
                                contentPadding = RtrTokens.SecondaryButtonPadding,
                                modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                            ) {
                                Text(strings.exploreRecoveryCta, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            }
                        }
                    }
                }
            }

            if (prog?.state == TrackingState.OFF_ROUTE) {
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = rtr.warnContainer,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        "GPS position is off the scheduled corridor — you may be on a different train.",
                        style = MaterialTheme.typography.bodySmall,
                        color = rtr.onWarnContainer,
                        modifier = Modifier.padding(10.dp),
                    )
                }
            }

            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                if (prog?.state == TrackingState.TRANSFER_WALK) {
                    Button(
                        onClick = onBoardedNextTrain,
                        contentPadding = RtrTokens.SecondaryButtonPadding,
                        modifier = Modifier
                            .fillMaxWidth()
                            .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                    ) {
                        Text("Boarded next train", maxLines = 1, softWrap = false)
                    }
                }
                val fontScale = LocalDensity.current.fontScale
                BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
                    val stackSecondaryActions = maxWidth < 330.dp || fontScale >= 1.25f
                    if (stackSecondaryActions) {
                        Column(
                            modifier = Modifier.fillMaxWidth(),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            OutlinedButton(
                                onClick = {
                                    val hub = prog?.transferRiskAlert?.stationName
                                        ?: tracking.legs.getOrNull(prog?.activeLegIndex ?: 0)?.leg?.toName
                                        ?: prog?.nextStopName
                                        ?: prog?.currentStopName
                                        ?: ""
                                    onExploreRecovery(hub)
                                },
                                contentPadding = RtrTokens.SecondaryButtonPadding,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                            ) {
                                Text(
                                    strings.missedRerouteCta,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                            OutlinedButton(
                                onClick = onStopTracking,
                                colors = ButtonDefaults.outlinedButtonColors(contentColor = rtr.bad),
                                border = BorderStroke(1.dp, rtr.bad.copy(alpha = 0.55f)),
                                contentPadding = RtrTokens.SecondaryButtonPadding,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                            ) {
                                Text(
                                    strings.stopTrackingCta,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    } else {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            OutlinedButton(
                                onClick = {
                                    val hub = prog?.transferRiskAlert?.stationName
                                        ?: tracking.legs.getOrNull(prog?.activeLegIndex ?: 0)?.leg?.toName
                                        ?: prog?.nextStopName
                                        ?: prog?.currentStopName
                                        ?: ""
                                    onExploreRecovery(hub)
                                },
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp),
                                modifier = Modifier
                                    .weight(1f)
                                    .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                            ) {
                                Text(
                                    strings.missedRerouteCta,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                            OutlinedButton(
                                onClick = onStopTracking,
                                colors = ButtonDefaults.outlinedButtonColors(contentColor = rtr.bad),
                                border = BorderStroke(1.dp, rtr.bad.copy(alpha = 0.55f)),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp),
                                modifier = Modifier
                                    .weight(1f)
                                    .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                            ) {
                                Text(
                                    strings.stopTrackingCta,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }
                FilledTonalButton(
                    onClick = onWrongTrainModeB,
                    shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                    contentPadding = RtrTokens.SecondaryButtonPadding,
                    modifier = Modifier
                        .fillMaxWidth()
                        .defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                ) {
                    Text(
                        strings.identifyMyTrainCta,
                        textAlign = TextAlign.Center,
                    )
                }
            }
        }
    }
}
