package de.rtr.mobile.ui.screens

import androidx.compose.foundation.BorderStroke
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
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.ui.components.BadgeTone
import de.rtr.mobile.ui.components.RtrDeferredUpdatePill
import de.rtr.mobile.ui.components.RtrFloatingPillOverlay
import de.rtr.mobile.ui.components.RtrRevalidateHairline
import de.rtr.mobile.ui.components.TonalBadge
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.HotspotSortKey
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrAppUiState
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.rtrSpring
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.max
import kotlin.math.roundToInt

private fun fmtOneDecimal(v: Double): String {
    val tenths = (v * 10.0).roundToInt()
    return "${tenths / 10}.${kotlin.math.abs(tenths % 10)}"
}

private fun fmtTwoDecimals(v: Double): String {
    val hundredths = (v * 100.0).roundToInt()
    val frac = kotlin.math.abs(hundredths % 100).toString().padStart(2, '0')
    return "${hundredths / 100}.$frac"
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun HotspotsScreen(
    uiState: RtrAppUiState,
    controller: RtrAppController,
    modifier: Modifier = Modifier,
) {
    val hs = uiState.hotspots
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current

    val filtered = remember(hs.rows, hs.query, hs.sortBy) {
        val list = if (hs.query.isNotBlank()) {
            hs.rows.filter { StationUtils.matchesStationFilter(it.name, hs.query) }
        } else {
            hs.rows
        }
        list.sortedByDescending { row ->
            when (hs.sortBy) {
                HotspotSortKey.AVG_ADDED_DELAY -> row.avgAddedDelay
                HotspotSortKey.AVG_DELAY -> row.avgDelay
                HotspotSortKey.P_GT15 -> row.pGt15
                HotspotSortKey.CANCEL_RATE -> row.cancelRate
            }
        }
    }

    val maxAdded = remember(hs.rows) {
        max(0.4, hs.rows.maxOfOrNull { it.avgAddedDelay } ?: 0.4)
    }

    val listState = rememberLazyListState()
    val isScrolled by remember {
        derivedStateOf {
            listState.firstVisibleItemIndex > 0 || listState.firstVisibleItemScrollOffset > 120
        }
    }
    LaunchedEffect(isScrolled) {
        controller.setHotspotsScrolled(isScrolled)
    }

    PullToRefreshBox(
        isRefreshing = hs.loading && hs.rows.isNotEmpty(),
        onRefresh = { controller.loadHotspots(silent = false) },
        modifier = modifier.fillMaxSize(),
    ) {
        Box(modifier = Modifier.fillMaxSize()) {
        LazyColumn(
            state = listState,
            contentPadding = PaddingValues(
                start = RtrTokens.ScreenPadding,
                top = RtrTokens.ScreenPadding,
                end = RtrTokens.ScreenPadding,
                bottom = if (hs.hasDeferredUpdate) 84.dp else RtrTokens.ScreenPadding,
            ),
            verticalArrangement = Arrangement.spacedBy(RtrTokens.ScreenItemSpacing),
            modifier = Modifier.fillMaxSize(),
        ) {
            item(key = "hotspots-header") {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(strings.hotspotsTitle, style = MaterialTheme.typography.titleLarge)
                    val subtitle = if (hs.minEventsUsed != null) {
                        "Stations ranked by incremental delay added per train (n ≥ ${PlannerDomain.formatGroupedInt(hs.minEventsUsed)} events, live rolling window)."
                    } else {
                        strings.hotspotsSubtitle
                    }
                    Text(subtitle, style = MaterialTheme.typography.bodySmall.tnum(), color = cs.onSurfaceVariant)
                    if (hs.showingCachedOffline) {
                        TonalBadge("Showing cached offline snapshot", BadgeTone.MID)
                    }

                    OutlinedTextField(
                        value = hs.query,
                        onValueChange = { controller.setHotspotsQuery(it) },
                        placeholder = { Text(strings.filterStationsPlaceholder) },
                        leadingIcon = { Icon(RtrIcons.Search, contentDescription = null) },
                        trailingIcon = {
                            if (hs.query.isNotEmpty()) {
                                IconButton(onClick = { controller.setHotspotsQuery("") }) {
                                    Icon(RtrIcons.Close, contentDescription = "Clear filter")
                                }
                            }
                        },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        HotspotSortKey.entries.forEach { key ->
                            val selected = hs.sortBy == key
                            FilterChip(
                                selected = selected,
                                onClick = { controller.setHotspotsSort(key) },
                                leadingIcon = if (selected) {
                                    { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(15.dp)) }
                                } else null,
                                label = {
                                    Text(
                                        text = "Sort: ${key.label}",
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                },
                            )
                        }
                    }
                }
            }

            if (hs.loading && hs.rows.isEmpty()) {
                items(6, key = { "hs-skel-$it" }) {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.CardRadius),
                        color = rtr.cardSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(88.dp),
                    ) {}
                }
            } else if (hs.error != null && hs.rows.isEmpty()) {
                item(key = "hs-err") {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.CardRadius),
                        color = rtr.badContainer,
                        border = BorderStroke(1.dp, rtr.bad.copy(alpha = 0.35f)),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(modifier = Modifier.padding(RtrTokens.CardPadding), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text(hs.error, style = MaterialTheme.typography.bodyMedium, color = rtr.onBadContainer)
                            FilledTonalButton(onClick = { controller.loadHotspots(silent = false) }) {
                                Text("Try again", maxLines = 1, softWrap = false)
                            }
                        }
                    }
                }
            } else if (filtered.isEmpty()) {
                item(key = "hs-empty") {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.CardRadius),
                        color = rtr.cardSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text(
                                text = if (hs.query.isNotBlank()) "No stations match “${hs.query}”." else "No delay hotspot data available right now.",
                                style = MaterialTheme.typography.bodyMedium,
                                color = cs.onSurfaceVariant,
                            )
                            if (hs.query.isNotBlank()) {
                                FilledTonalButton(onClick = { controller.setHotspotsQuery("") }) {
                                    Text("Clear filter", maxLines = 1, softWrap = false)
                                }
                            }
                        }
                    }
                }
            } else {
                itemsIndexed(filtered, key = { _, row -> row.stationKey }) { idx, row ->
                    val p5 = row.pGt5 * 100.0
                    val p15 = row.pGt15 * 100.0
                    val cr = row.cancelRate * 100.0
                    val barFrac = (row.avgAddedDelay / maxAdded).toFloat().coerceIn(0f, 1f)
                    val eventsLabel = if (row.nEvents >= 1000) "${fmtOneDecimal(row.nEvents / 1000.0)}k" else row.nEvents.toString()

                    Surface(
                        shape = RoundedCornerShape(RtrTokens.CardRadius),
                        color = rtr.cardSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier
                            .fillMaxWidth()
                            .animateItem(placementSpec = rtrSpring()),
                    ) {
                        Column(
                            modifier = Modifier.padding(RtrTokens.CardPadding),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Text(
                                    text = "#${idx + 1}",
                                    style = MaterialTheme.typography.labelMedium.tnum(),
                                    color = cs.onSurfaceVariant,
                                    maxLines = 1,
                                    softWrap = false,
                                )
                                Text(
                                    text = row.name,
                                    style = MaterialTheme.typography.titleSmall,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f),
                                )
                                TonalBadge(
                                    text = "+${fmtTwoDecimals(row.avgAddedDelay)}m added",
                                    tone = BadgeTone.MID,
                                )
                            }

                            LinearProgressIndicator(
                                progress = { barFrac },
                                color = rtr.warn,
                                trackColor = rtr.cardHighestSurface,
                                gapSize = 0.dp,
                                drawStopIndicator = {},
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                                    .clip(RoundedCornerShape(3.dp)),
                            )

                            val fontScale = LocalDensity.current.fontScale
                            BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
                                val useTwoRowGrid = fontScale >= 1.25f || maxWidth < 330.dp
                                if (!useTwoRowGrid) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        StatPair("Avg delay", "+${fmtOneDecimal(row.avgDelay)}m", modifier = Modifier.weight(1f))
                                        StatPair(">5m late", "${fmtOneDecimal(p5)}%", modifier = Modifier.weight(1f))
                                        StatPair(
                                            ">15m late",
                                            "${fmtOneDecimal(p15)}%",
                                            highlightBad = p15 >= 20.0,
                                            modifier = Modifier.weight(1f),
                                        )
                                        StatPair(
                                            "Cancel",
                                            "${fmtOneDecimal(cr)}%",
                                            highlightBad = cr >= 6.0,
                                            modifier = Modifier.weight(1f),
                                        )
                                        StatPair("Events", eventsLabel, modifier = Modifier.weight(1f))
                                    }
                                } else {
                                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        ) {
                                            StatPair("Avg delay", "+${fmtOneDecimal(row.avgDelay)}m", modifier = Modifier.weight(1f))
                                            StatPair(">5m late", "${fmtOneDecimal(p5)}%", modifier = Modifier.weight(1f))
                                            StatPair(
                                                ">15m late",
                                                "${fmtOneDecimal(p15)}%",
                                                highlightBad = p15 >= 20.0,
                                                modifier = Modifier.weight(1f),
                                            )
                                        }
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        ) {
                                            StatPair(
                                                "Cancel",
                                                "${fmtOneDecimal(cr)}%",
                                                highlightBad = cr >= 6.0,
                                                modifier = Modifier.weight(1f),
                                            )
                                            StatPair("Events", eventsLabel, modifier = Modifier.weight(1f))
                                            Spacer(modifier = Modifier.weight(1f))
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        RtrRevalidateHairline(
            visible = hs.isRevalidating,
            modifier = Modifier.align(Alignment.TopCenter),
        )

        RtrFloatingPillOverlay(
            visible = hs.hasDeferredUpdate,
            modifier = Modifier.align(Alignment.BottomCenter),
        ) {
            RtrDeferredUpdatePill(
                text = "Live rankings updated · Refresh",
                onClick = { controller.loadHotspots(silent = true) },
            )
        }
        }
    }
}

@Composable
private fun StatPair(
    label: String,
    value: String,
    highlightBad: Boolean = false,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    Column(modifier = modifier) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = cs.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Text(
            text = value,
            style = MaterialTheme.typography.bodySmall.tnum(),
            fontWeight = FontWeight.Bold,
            color = if (highlightBad) rtr.bad else cs.onSurface,
            maxLines = 1,
            softWrap = false,
        )
    }
}
