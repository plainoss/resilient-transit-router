package de.rtr.mobile.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import de.rtr.mobile.domain.ForecastStatus
import de.rtr.mobile.ui.components.LiveDiagnosticsDialog
import de.rtr.mobile.ui.components.LiveStatusPill
import de.rtr.mobile.ui.components.ResumeTrackingBanner
import de.rtr.mobile.ui.components.RtrRevalidateHairline
import de.rtr.mobile.ui.components.StickyActiveTripMiniCard
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.screens.ConnectionDetailScreen
import de.rtr.mobile.ui.screens.HotspotsScreen
import de.rtr.mobile.ui.screens.ModeBSheet
import de.rtr.mobile.ui.screens.PlannerScreen
import de.rtr.mobile.ui.screens.RecoverySheet
import de.rtr.mobile.ui.screens.SettingsPrivacyScreen
import de.rtr.mobile.ui.screens.TripTrajectoryScreen
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrAppUiState
import de.rtr.mobile.ui.state.RtrRoute
import de.rtr.mobile.ui.state.RtrTab
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTheme
import de.rtr.mobile.ui.theme.ScrollChromeAccumulator
import de.rtr.mobile.ui.theme.rtrTween

@Composable
fun RtrRootApp(
    controller: RtrAppController,
    reducedMotion: Boolean = false,
) {
    val uiState by controller.state.collectAsState()
    RtrRootAppContent(
        uiState = uiState,
        controller = controller,
        reducedMotion = reducedMotion,
    )
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RtrRootAppContent(
    uiState: RtrAppUiState,
    controller: RtrAppController,
    reducedMotion: Boolean = false,
) {
    RtrTheme(
        themePreference = uiState.prefs.theme,
        reducedMotion = reducedMotion,
    ) {
        val cs = MaterialTheme.colorScheme
        val rtr = LocalRtrColors.current
        val strings = LocalRtrStrings.current
        var liveDialogOpen by remember { mutableStateOf(false) }

        val activeRoute = uiState.activeRoute
        val isTabRoot = activeRoute is RtrRoute.Tab
        val density = LocalDensity.current
        val hideThresholdPx = with(density) { 36.dp.toPx() }
        val showThresholdPx = with(density) { 18.dp.toPx() }
        val scrollChrome = remember(hideThresholdPx, showThresholdPx) {
            ScrollChromeAccumulator(
                hideThresholdPx = hideThresholdPx,
                showThresholdPx = showThresholdPx,
            )
        }
        var barsVisible by remember { mutableStateOf(true) }
        LaunchedEffect(activeRoute, liveDialogOpen, scrollChrome) {
            scrollChrome.show()
            barsVisible = true
        }
        val chromeNestedScroll = remember(scrollChrome, isTabRoot) {
            object : NestedScrollConnection {
                override fun onPostScroll(
                    consumed: Offset,
                    available: Offset,
                    source: NestedScrollSource,
                ): Offset {
                    if (isTabRoot) {
                        val next = scrollChrome.onPostScroll(consumed.y, available.y)
                        if (next != barsVisible) {
                            barsVisible = next
                        }
                    }
                    return Offset.Zero
                }
            }
        }
        val barSizeSpec = rtrTween<IntSize>(if (barsVisible) 220 else 190)
        val barFadeSpec = rtrTween<Float>(if (barsVisible) 180 else 150)
        val topInsetBg by animateColorAsState(
            targetValue = if (barsVisible) rtr.cardSurface else cs.surface,
            animationSpec = rtrTween(180),
        )
        val baseNavBarColor = if (rtr.isDark) cs.surfaceContainer else cs.surfaceContainerLow
        val navInsetBg by animateColorAsState(
            targetValue = if (barsVisible) baseNavBarColor else cs.surface,
            animationSpec = rtrTween(180),
        )

        val routeDate = uiState.planner.routeData?.date
        val routeMatchesView = uiState.planner.search.date == null ||
            routeDate == null ||
            routeDate == uiState.planner.search.date
        val hasForecast = routeMatchesView && uiState.planner.routeData?.itineraries?.any {
            it.metrics.hasForecast == true || it.forecastStatus == ForecastStatus.FULL
        } == true

        Scaffold(
            contentWindowInsets = WindowInsets.safeDrawing,
            topBar = {
                if (isTabRoot) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(topInsetBg)
                            .windowInsetsPadding(
                                WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.Horizontal)
                            ),
                    ) {
                        Column(modifier = Modifier.fillMaxWidth()) {
                            AnimatedVisibility(
                                visible = barsVisible,
                                enter = expandVertically(barSizeSpec, expandFrom = Alignment.Bottom) + fadeIn(barFadeSpec),
                                exit = shrinkVertically(barSizeSpec, shrinkTowards = Alignment.Bottom) + fadeOut(barFadeSpec),
                            ) {
                                Column(modifier = Modifier.fillMaxWidth()) {
                                    TopAppBar(
                                        windowInsets = WindowInsets(0, 0, 0, 0),
                                        colors = TopAppBarDefaults.topAppBarColors(containerColor = rtr.cardSurface),
                                        title = {
                                            Row(
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                            ) {
                                                Box(
                                                    modifier = Modifier
                                                        .size(30.dp)
                                                        .clip(RoundedCornerShape(9.dp))
                                                        .background(cs.primary),
                                                    contentAlignment = Alignment.Center,
                                                ) {
                                                    Icon(
                                                        RtrIcons.Bolt,
                                                        contentDescription = null,
                                                        tint = cs.onPrimary,
                                                        modifier = Modifier.size(17.dp),
                                                    )
                                                }
                                                Text(
                                                    text = strings.appName,
                                                    style = MaterialTheme.typography.titleLarge,
                                                    fontWeight = FontWeight.SemiBold,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis,
                                                )
                                            }
                                        },
                                        actions = {
                                            LiveStatusPill(
                                                live = uiState.liveOverlay,
                                                worldMeta = uiState.worldMeta,
                                                connectionState = uiState.liveConnectionState,
                                                isRevalidating = uiState.planner.isRevalidating,
                                                routeDate = uiState.planner.routeData?.date,
                                                searchDate = uiState.planner.search.date,
                                                hasForecast = hasForecast,
                                                simsCount = maxOf(
                                                    uiState.liveOverlay?.simulatedTripIds?.size ?: 0,
                                                    uiState.simOverrides.size,
                                                ),
                                                nowMs = uiState.planner.nowMs,
                                                berlinDate = uiState.planner.berlinDate,
                                                onClick = { liveDialogOpen = true },
                                                modifier = Modifier.padding(end = 10.dp),
                                            )
                                        },
                                    )
                                    HorizontalDivider(thickness = 1.dp, color = rtr.subtleDivider)
                                }
                            }
                        }
                        RtrRevalidateHairline(
                            visible = uiState.currentTab == RtrTab.PLANNER && uiState.planner.isRevalidating,
                            modifier = Modifier.align(Alignment.BottomCenter),
                        )
                    }
                }
            },
            bottomBar = {
                val tracking = uiState.tracking
                val showMiniCard = tracking != null && activeRoute !is RtrRoute.TripTrajectory
                if (showMiniCard || isTabRoot) {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        if (showMiniCard) {
                            StickyActiveTripMiniCard(
                                tracking = tracking,
                                onOpenTrajectory = {
                                    controller.openTripTrajectory(
                                        depId = tracking.metadata.depId,
                                        tripId = tracking.metadata.tripId,
                                        date = tracking.metadata.date,
                                    )
                                },
                                onStop = { controller.stopTracking() },
                                applyNavigationBarPadding = !isTabRoot,
                            )
                        }
                        if (isTabRoot) {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(navInsetBg)
                                    .windowInsetsPadding(
                                        WindowInsets.safeDrawing.only(WindowInsetsSides.Bottom + WindowInsetsSides.Horizontal)
                                    ),
                            ) {
                                Column(modifier = Modifier.fillMaxWidth()) {
                                    AnimatedVisibility(
                                        visible = barsVisible,
                                        enter = expandVertically(barSizeSpec, expandFrom = Alignment.Top) + fadeIn(barFadeSpec),
                                        exit = shrinkVertically(barSizeSpec, shrinkTowards = Alignment.Top) + fadeOut(barFadeSpec),
                                    ) {
                                        Column(modifier = Modifier.fillMaxWidth()) {
                                            HorizontalDivider(thickness = 1.dp, color = rtr.subtleDivider)
                                            NavigationBar(
                                                windowInsets = WindowInsets(0, 0, 0, 0),
                                                containerColor = baseNavBarColor,
                                            ) {
                                                NavigationBarItem(
                                                    selected = uiState.currentTab == RtrTab.PLANNER,
                                                    onClick = { controller.selectTab(RtrTab.PLANNER) },
                                                    icon = { Icon(RtrIcons.Train, contentDescription = null) },
                                                    label = { Text(strings.navPlanner, maxLines = 1, softWrap = false) },
                                                )
                                                NavigationBarItem(
                                                    selected = uiState.currentTab == RtrTab.HOTSPOTS,
                                                    onClick = { controller.selectTab(RtrTab.HOTSPOTS) },
                                                    icon = { Icon(RtrIcons.TrendingUp, contentDescription = null) },
                                                    label = { Text(strings.navHotspots, maxLines = 1, softWrap = false) },
                                                )
                                                NavigationBarItem(
                                                    selected = uiState.currentTab == RtrTab.SETTINGS,
                                                    onClick = { controller.selectTab(RtrTab.SETTINGS) },
                                                    icon = { Icon(RtrIcons.Settings, contentDescription = null) },
                                                    label = { Text(strings.navSettings, maxLines = 1, softWrap = false) },
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            },
        ) { innerPadding ->
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
                    .nestedScroll(chromeNestedScroll),
            ) {
                // Process-death resume banner if a pinned trip was persisted and tracking is not yet active
                val pendingResume = uiState.pendingResumeTrip
                if (pendingResume != null && uiState.tracking == null && isTabRoot) {
                    ResumeTrackingBanner(
                        pending = pendingResume,
                        onResume = { controller.resumePendingTrip() },
                        onDismiss = { controller.dismissPendingResumeTrip() },
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp),
                    )
                }

                val tweenSpec = rtrTween<Float>(160)
                AnimatedContent(
                    targetState = activeRoute,
                    transitionSpec = { fadeIn(tweenSpec) togetherWith fadeOut(tweenSpec) },
                    modifier = Modifier.weight(1f),
                ) { route ->
                    when (route) {
                        is RtrRoute.Tab -> when (route.tab) {
                            RtrTab.PLANNER -> PlannerScreen(uiState = uiState, controller = controller)
                            RtrTab.HOTSPOTS -> HotspotsScreen(uiState = uiState, controller = controller)
                            RtrTab.SETTINGS -> SettingsPrivacyScreen(uiState = uiState, controller = controller)
                        }
                        is RtrRoute.ConnectionDetail -> ConnectionDetailScreen(
                            depId = route.depId,
                            uiState = uiState,
                            controller = controller,
                            onBack = { controller.navigateBack() },
                        )
                        is RtrRoute.TripTrajectory -> TripTrajectoryScreen(
                            depId = route.depId,
                            tripId = route.tripId,
                            date = route.date,
                            uiState = uiState,
                            controller = controller,
                            onBack = { controller.navigateBack() },
                        )
                    }
                }
            }
        }

        if (liveDialogOpen) {
            LiveDiagnosticsDialog(
                live = uiState.liveOverlay,
                worldMeta = uiState.worldMeta,
                connectionState = uiState.liveConnectionState,
                streamMode = uiState.streamMode,
                simsCount = maxOf(
                    uiState.liveOverlay?.simulatedTripIds?.size ?: 0,
                    uiState.simOverrides.size,
                ),
                nowMs = uiState.planner.nowMs,
                berlinDate = uiState.planner.berlinDate,
                isRefreshing = uiState.isRefreshingRt,
                refreshFeedback = uiState.refreshFeedback,
                refreshFeedbackIsError = uiState.refreshFeedbackIsError,
                onRefreshFeed = { controller.refreshRtFeed() },
                onClearSim = { controller.clearSim() },
                onDismiss = { liveDialogOpen = false },
            )
        }

        ModeBSheet(
            state = uiState.modeB,
            onRetryIdentify = { controller.runModeBIdentification() },
            onSelectCandidate = { cand ->
                controller.pinModeBCandidate(cand.departure, cand.station.name)
            },
            onDismiss = { controller.closeModeBSheet() },
        )

        RecoverySheet(
            state = uiState.recovery,
            onRetryDepartures = { controller.loadRecoveryDepartures() },
            onInspectTrip = { cand -> controller.inspectRecoveryTrip(cand.tripId, uiState.recovery.date) },
            onSwitchTracking = { cand -> controller.switchActiveLegToRecovery(cand, uiState.recovery.stationName) },
            onRerouteFromHub = { stationName -> controller.rerouteFromRecoveryHub(stationName) },
            onDismiss = { controller.closeRecoverySheet() },
        )
    }
}
