package de.rtr.mobile.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.RecoveryCandidate
import de.rtr.mobile.domain.RecoverySource
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.ui.components.BadgeTone
import de.rtr.mobile.ui.components.ProductPill
import de.rtr.mobile.ui.components.TonalBadge
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.RecoveryUiState
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun RecoverySheet(
    state: RecoveryUiState,
    onRetryDepartures: () -> Unit,
    onInspectTrip: (RecoveryCandidate) -> Unit,
    onSwitchTracking: (RecoveryCandidate) -> Unit,
    onRerouteFromHub: (String) -> Unit,
    onDismiss: () -> Unit,
) {
    if (!state.visible) return

    val cs = MaterialTheme.colorScheme
    val rtr = LocalRtrColors.current
    val strings = LocalRtrStrings.current
    val hubShort = StationUtils.shortHubName(state.stationName).ifBlank { "Transfer hub" }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp)
                .navigationBarsPadding()
                .padding(top = 4.dp, bottom = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = strings.recoverySheetTitle,
                        style = MaterialTheme.typography.titleLarge,
                        modifier = Modifier.semantics { heading() },
                    )
                    val subParts = buildList {
                        add(hubShort)
                        state.scheduledTransferDepMin?.let { add("Planned dep ${BerlinClock.fmtTime(it)}") }
                        state.destName?.takeIf { it.isNotBlank() }?.let { add("→ ${StationUtils.shortHubName(it)}") }
                    }
                    Text(
                        text = subParts.joinToString(" · "),
                        style = MaterialTheme.typography.bodySmall.tnum(),
                        color = cs.onSurfaceVariant,
                    )
                }
                IconButton(
                    onClick = onDismiss,
                    modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp),
                ) {
                    Icon(RtrIcons.Close, contentDescription = "Close recovery options")
                }
            }

            Button(
                onClick = { onRerouteFromHub(state.stationName) },
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
            ) {
                Icon(RtrIcons.Search, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Text(
                    text = "Plan new route from $hubShort",
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                    textAlign = TextAlign.Center,
                )
            }

            if (state.loading) {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
                    Text(
                        text = "Loading live departures at $hubShort…",
                        style = MaterialTheme.typography.bodyMedium,
                        color = cs.onSurfaceVariant,
                    )
                }
            }

            if (state.error != null) {
                Surface(
                    shape = RoundedCornerShape(12.dp),
                    color = if (state.errorRetryable) rtr.warnContainer else rtr.cardAltSurface,
                    border = if (state.errorRetryable) null else BorderStroke(1.dp, rtr.cardBorder),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = state.error,
                            style = MaterialTheme.typography.bodySmall,
                            color = if (state.errorRetryable) rtr.onWarnContainer else cs.onSurfaceVariant,
                            modifier = Modifier.weight(1f),
                        )
                        if (state.errorRetryable) {
                            TextButton(onClick = onRetryDepartures) {
                                Text("Retry", color = rtr.onWarnContainer, maxLines = 1, softWrap = false)
                            }
                        }
                    }
                }
            }

            val recoveryOptions = remember(state.mergedCandidates) {
                state.mergedCandidates.filter {
                    it.source == RecoverySource.MATCHED_BOTH || it.source == RecoverySource.SERVER_FALLBACK
                }
            }
            val destShort = state.destName?.takeIf { it.isNotBlank() }?.let { StationUtils.shortHubName(it) }

            if (recoveryOptions.isEmpty() && !state.loading) {
                Surface(
                    shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                    color = rtr.cardAltSurface,
                    border = BorderStroke(1.dp, rtr.cardBorder),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = "No precomputed Plan B recovery options found for this transfer. Use \"Plan new route from $hubShort\" above to search onward trains.",
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                        modifier = Modifier.padding(14.dp),
                    )
                }
            } else if (recoveryOptions.isNotEmpty()) {
                val headingText = if (!destShort.isNullOrBlank()) {
                    "${recoveryOptions.size} recovery option${if (recoveryOptions.size == 1) "" else "s"} to $destShort"
                } else {
                    "${recoveryOptions.size} recovery option${if (recoveryOptions.size == 1) "" else "s"}"
                }
                Text(
                    text = headingText,
                    style = MaterialTheme.typography.labelLarge.tnum(),
                    color = cs.onSurfaceVariant,
                )

                val serverFbProbs = remember(state.transferNode, state.planScheduledArrMin) {
                    val tn = state.transferNode
                    val planArr = state.planScheduledArrMin?.toDouble()
                    if (tn?.catchProb != null && planArr != null) {
                        val timed = listOf(
                            PlannerDomain.TimedProbability(arrMin = planArr, prob = tn.catchProb, isPrimary = true),
                        ) + tn.fallbacks.map { fb ->
                            PlannerDomain.TimedProbability(
                                arrMin = fb.scheduledFinalArrMin?.toDouble() ?: fb.expectedFinalArrMin,
                                prob = fb.triggerProb,
                            )
                        }
                        val cumList = PlannerDomain.cumulativeProbsByArrival(timed)
                        val byTripId = HashMap<String, Double>()
                        tn.fallbacks.forEachIndexed { idx, fb ->
                            val tid = fb.nextTripId.ifBlank { fb.fallbackLegs.firstOrNull()?.tripId.orEmpty() }
                            val c = cumList.getOrNull(idx + 1)
                            if (tid.isNotBlank() && c != null) {
                                byTripId[tid] = c
                            }
                        }
                        byTripId
                    } else {
                        emptyMap()
                    }
                }

                recoveryOptions.forEach { cand ->
                    val isMatched = cand.source == RecoverySource.MATCHED_BOTH && !cand.liveCanceled
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        color = rtr.cardAltSurface,
                        border = BorderStroke(
                            width = if (isMatched) 1.5.dp else 1.dp,
                            color = if (isMatched) cs.primary else rtr.cardBorder,
                        ),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            FlowRow(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalArrangement = Arrangement.spacedBy(4.dp),
                                itemVerticalAlignment = Alignment.CenterVertically,
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    modifier = Modifier.padding(end = 8.dp),
                                ) {
                                    ProductPill(cand.routeShort, cand.trainCat)
                                    val destLabel = cand.terminusName?.let { "→ ${StationUtils.shortHubName(it)}" } ?: ""
                                    if (destLabel.isNotBlank()) {
                                        Text(
                                            text = destLabel,
                                            style = MaterialTheme.typography.titleSmall,
                                            fontWeight = FontWeight.SemiBold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                    }
                                }
                                val delayInt = cand.depDelayMin?.roundToInt() ?: 0
                                val depTimeText = BerlinClock.fmtTime(
                                    if (!cand.liveCanceled && delayInt > 0) cand.scheduledDepMin else cand.effectiveDepMin
                                )
                                val delaySuffix = if (!cand.liveCanceled && delayInt > 0) " (+${delayInt}m)" else ""
                                Text(
                                    text = "$depTimeText$delaySuffix",
                                    style = MaterialTheme.typography.titleSmall.tnum(),
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    softWrap = false,
                                    color = when {
                                        cand.liveCanceled -> cs.onSurfaceVariant
                                        delayInt >= 15 -> rtr.bad
                                        delayInt >= 5 -> rtr.warn
                                        else -> cs.onSurface
                                    },
                                    textDecoration = if (cand.liveCanceled) TextDecoration.LineThrough else null,
                                )
                            }

                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                when (cand.source) {
                                    RecoverySource.MATCHED_BOTH -> TonalBadge("Plan B + Live", BadgeTone.GOOD)
                                    RecoverySource.SERVER_FALLBACK -> TonalBadge("Server Plan B", BadgeTone.BRAND)
                                    RecoverySource.LIVE_DEPARTURE -> TonalBadge("Live board", BadgeTone.NEUTRAL)
                                }
                                if (cand.fallbackLegs.size > 1) {
                                    TonalBadge("${cand.fallbackLegs.size} legs", BadgeTone.NEUTRAL)
                                }
                                if (cand.liveCanceled) {
                                    TonalBadge("Canceled", BadgeTone.BAD)
                                }
                                if (cand.isRecoveryFallback) {
                                    TonalBadge("Recovery", BadgeTone.GOOD)
                                }
                                if (cand.isDelayedEarlierCatch) {
                                    TonalBadge("Delayed earlier", BadgeTone.MID)
                                }
                                if (cand.isCrowdedFallback) {
                                    TonalBadge("Busy", BadgeTone.MID)
                                }
                                cand.laterThanPlanMin?.let { m ->
                                    TonalBadge(if (m >= 0) "+${m}m vs plan" else "${m}m vs plan", BadgeTone.NEUTRAL)
                                }
                                val cumCond = serverFbProbs[cand.tripId]
                                val probBadgeText = when {
                                    cumCond != null && cand.triggerProb != null -> {
                                        val arrMin = cand.scheduledFinalArrMin?.toDouble() ?: cand.expectedFinalArrMin
                                        val byTxt = arrMin?.let { " by ${BerlinClock.fmtTime(it)}" }.orEmpty()
                                        "${PlannerDomain.fmtScenarioProb(cumCond)}$byTxt (+${PlannerDomain.fmtScenarioProb(cand.triggerProb)})"
                                    }
                                    cand.jointProb != null -> "${PlannerDomain.fmtScenarioProb(cand.jointProb)} overall"
                                    else -> null
                                }
                                probBadgeText?.let { txt ->
                                    TonalBadge(txt, BadgeTone.NEUTRAL)
                                }
                                cand.track?.takeIf { it.isNotBlank() }?.let { tr ->
                                    TonalBadge(
                                        text = if (cand.trackChanged) "Pl. $tr ⇄" else "Pl. $tr",
                                        tone = if (cand.trackChanged) BadgeTone.MID else BadgeTone.NEUTRAL,
                                    )
                                }
                            }

                            if (cand.fallbackLegs.size > 1) {
                                Surface(
                                    shape = RoundedCornerShape(10.dp),
                                    color = rtr.cardSurface,
                                    border = BorderStroke(1.dp, rtr.cardBorder),
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Column(
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                                        verticalArrangement = Arrangement.spacedBy(6.dp),
                                    ) {
                                        cand.fallbackLegs.forEachIndexed { idx, lg ->
                                            val fromShort = StationUtils.shortHubName(lg.fromName)
                                            val toShort = StationUtils.shortHubName(lg.toName)
                                            val depDelay = lg.liveDepDelayMin?.roundToInt() ?: 0
                                            val arrDelay = lg.liveArrDelayMin?.roundToInt() ?: 0
                                            val timeText = buildString {
                                                append(BerlinClock.fmtTime(lg.depMin))
                                                if (depDelay > 0) append(" (+${depDelay}m)")
                                                append(" → ")
                                                append(BerlinClock.fmtTime(lg.arrMin))
                                                if (arrDelay > 0) append(" (+${arrDelay}m)")
                                            }
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                verticalAlignment = Alignment.Top,
                                            ) {
                                                ProductPill(lg.routeShort, "")
                                                Column(
                                                    modifier = Modifier.weight(1f),
                                                    verticalArrangement = Arrangement.spacedBy(1.dp),
                                                ) {
                                                    Text(
                                                        text = "$fromShort → $toShort",
                                                        style = MaterialTheme.typography.bodySmall,
                                                        fontWeight = FontWeight.Medium,
                                                        color = cs.onSurface,
                                                    )
                                                    Text(
                                                        text = timeText,
                                                        style = MaterialTheme.typography.labelSmall.tnum(),
                                                        color = cs.onSurfaceVariant,
                                                    )
                                                }
                                            }
                                            if (idx < cand.fallbackLegs.lastIndex) {
                                                HorizontalDivider(color = rtr.subtleDivider)
                                            }
                                        }
                                        val finalLeg = cand.fallbackLegs.last()
                                        val finalArrDelay = finalLeg.liveArrDelayMin?.roundToInt() ?: 0
                                        val finalArrText = buildString {
                                            append(BerlinClock.fmtTime(finalLeg.arrMin))
                                            if (finalArrDelay > 0) append(" (+${finalArrDelay}m)")
                                        }
                                        val transfers = cand.fallbackLegs.size - 1
                                        Text(
                                            text = "Arrives ${StationUtils.shortHubName(finalLeg.toName)} $finalArrText · $transfers transfer${if (transfers == 1) "" else "s"}",
                                            style = MaterialTheme.typography.labelSmall.tnum(),
                                            color = cs.onSurfaceVariant,
                                        )
                                    }
                                }
                            }

                            HorizontalDivider(color = rtr.subtleDivider)
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                OutlinedButton(
                                    onClick = { onInspectTrip(cand) },
                                    contentPadding = RtrTokens.SecondaryButtonPadding,
                                    modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                                ) {
                                    Text("Inspect stops", maxLines = 1, softWrap = false)
                                }
                                if (!cand.liveCanceled) {
                                    FilledTonalButton(
                                        onClick = { onSwitchTracking(cand) },
                                        contentPadding = RtrTokens.SecondaryButtonPadding,
                                        modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                                    ) {
                                        Icon(RtrIcons.MyLocation, contentDescription = null, modifier = Modifier.size(16.dp))
                                        Spacer(Modifier.width(6.dp))
                                        Text("Switch & track", maxLines = 1, softWrap = false)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Spacer(Modifier.height(4.dp))
        }
    }
}
