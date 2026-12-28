package de.rtr.mobile.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.compositeOver
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.ForecastDomain
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.PruneReason
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RiskLevel
import de.rtr.mobile.domain.SemanticTone
import de.rtr.mobile.domain.SimOverride
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.ui.charts.OverviewTimeline
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.rtrTween
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.abs
import kotlin.math.roundToInt

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ItineraryRowCard(
    itinerary: ResilientItinerary,
    alternatives: List<ResilientItinerary> = emptyList(),
    altsExpanded: Boolean? = null,
    onToggleAlts: (() -> Unit)? = null,
    fbExpanded: Boolean? = null,
    onToggleFb: (() -> Unit)? = null,
    bestTradeoffId: String? = null,
    bestInWinId: String? = null,
    loading: Boolean,
    isPast: Boolean,
    isInProgress: Boolean = false,
    afterDeadline: Boolean,
    showDeadlineDivider: Boolean,
    dlCutoffMin: Int?,
    isGlobalBest: Boolean,
    isWinBest: Boolean,
    prunedReason: PruneReason?,
    fastestOnly: Boolean,
    showDelayShadows: Boolean,
    simOverrides: Map<String, SimOverride>,
    onOpen: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme

    val isCanceled = PlannerDomain.isItineraryCanceled(itinerary)
    val cancelFlags = PlannerDomain.canceledTimeFlags(itinerary)
    val dominated = isCanceled || isPast || afterDeadline || (!isGlobalBest && itinerary.metrics.isFsdDominated) || prunedReason != null

    val firstLeg = itinerary.legs.firstOrNull()
    val lastLeg = itinerary.legs.lastOrNull()
    val firstLegDbDepD = if (firstLeg != null && !firstLeg.liveCanceled) PlannerDomain.legDbDepDelay(firstLeg) else null
    val dbDepD = if (!isCanceled) firstLegDbDepD else null
    val dbArrD = if (!isCanceled && lastLeg != null) PlannerDomain.legDbArrDelay(lastLeg) else null
    val estDepD = if (!isCanceled && firstLeg != null) PlannerDomain.legEstDepDelay(firstLeg) else 0
    val estArrD = if (!isCanceled && lastLeg != null) PlannerDomain.legEstArrDelay(lastLeg) else 0
    val depHasDb = dbDepD != null
    val arrHasDb = dbArrD != null
    val upstreamLeg = if (!isCanceled) {
        itinerary.legs.firstOrNull { lg ->
            lg.liveUpstreamDelayMin != null && lg.liveDepDelayMin == null && lg.liveDelayMin == null
        }
    } else null
    val hasLive = !isCanceled && (depHasDb || arrHasDb || upstreamLeg != null)
    val depAgrees = if (dbDepD != null) abs(estDepD - dbDepD) < 2 else estDepD < 2
    val arrAgrees = if (dbArrD != null) abs(estArrD - dbArrD) < 2 else estArrD < 2
    val needEstRow = !isCanceled && !(depAgrees && arrAgrees)

    val schedDepMin = itinerary.depMin
    val schedArrMin = itinerary.scheduledArrMin
    val planDur = PlannerDomain.itinPlanDur(itinerary).roundToInt()
    val rawExpDur = itinerary.metrics.expectedDurationMin
    val hasExpDur = rawExpDur != null && rawExpDur.isFinite()
    val expDur = if (rawExpDur != null && rawExpDur.isFinite()) rawExpDur.roundToInt() else planDur
    val durExcess = if (!isCanceled && hasExpDur) expDur - planDur else 0
    val showDualDur = !isCanceled && hasExpDur && abs(durExcess) >= 1
    val durColor = when {
        durExcess >= 30 -> rtr.bad
        durExcess >= 4 -> rtr.warn
        else -> cs.onSurface
    }
    var localFbExpanded by remember(itinerary.id) { mutableStateOf(false) }
    val isFbExpanded = fbExpanded ?: localFbExpanded
    val toggleFb: () -> Unit = onToggleFb ?: { localFbExpanded = !localFbExpanded }
    val topFallback = remember(itinerary, isCanceled) {
        if (isCanceled) null else PlannerDomain.topFallbackOf(itinerary)
    }
    val miniCascade = remember(itinerary, alternatives, topFallback) {
        PlannerDomain.buildMiniCascadeBranches(itinerary, alternatives, topFallback)
    }
    val hasMiniCascade = miniCascade != null
    val partitionedAlts = remember(itinerary, alternatives, topFallback) {
        PlannerDomain.partitionAlternativesForFallback(itinerary, alternatives, topFallback)
    }
    val matchedFallbackAlt = miniCascade?.matchedTopFallbackAlt ?: partitionedAlts.matchedFallbackAlt
    val extraAlternatives = if (hasMiniCascade) emptyList() else partitionedAlts.extraAlternatives

    var localAltsExpanded by remember(itinerary.id, fastestOnly) { mutableStateOf(false) }
    val isAltsExpanded = altsExpanded ?: localAltsExpanded
    val toggleAlts: () -> Unit = onToggleAlts ?: { localAltsExpanded = !localAltsExpanded }
    val allowAltBest = !isPast && !isInProgress && !afterDeadline
    val effBestTradeoffId = if (allowAltBest) bestTradeoffId else null
    val effBestInWinId = if (allowAltBest) bestInWinId else null
    val primaryEffArrMin = PlannerDomain.itinEffArr(itinerary).roundToInt()
    val altsSummary = remember(itinerary, extraAlternatives, effBestTradeoffId, effBestInWinId) {
        if (extraAlternatives.isNotEmpty()) {
            PlannerDomain.formatCondensedAlternativesSummary(
                primary = itinerary,
                alternatives = extraAlternatives,
                bestTradeoffId = effBestTradeoffId,
                bestInWinId = effBestInWinId,
                otherPrefix = false,
            )
        } else ""
    }

    val okTone = when {
        isCanceled -> SemanticTone.BAD
        isPast -> SemanticTone.MUTED
        itinerary.transfers == 0 -> SemanticTone.GOOD
        else -> PlannerDomain.connectionOkTone(itinerary)
    }
    val (okBg, okFg) = semanticToneColors(okTone)

    val okPillText = when {
        isCanceled -> "Canceled"
        itinerary.transfers == 0 -> "Direct"
        itinerary.metrics.probNoMissedTransfer != null -> PlannerDomain.pct(itinerary.metrics.probNoMissedTransfer)
        else -> "${itinerary.transfers} chg"
    }

    val rowSimKey = remember(itinerary.legs, simOverrides) {
        itinerary.legs.mapNotNull { lg ->
            val ov = simOverrides[lg.tripId]
            ov?.let { "${lg.tripId}:${if (it.canceled) "x" else it.delayMin}" }
        }.joinToString(",")
    }
    val upstreamDelayRounded = if (!isCanceled && !depHasDb && !arrHasDb) {
        upstreamLeg?.liveUpstreamDelayMin?.roundToInt()
    } else null
    val flashValues = remember(
        itinerary,
        isCanceled,
        dbDepD,
        dbArrD,
        estDepD,
        estArrD,
        planDur,
        expDur,
        okPillText,
        hasExpDur,
        upstreamDelayRounded,
    ) {
        buildMap {
            put("canceled", if (isCanceled) "1" else "0")
            put("dbDep", dbDepD?.toString() ?: "")
            put("dbArr", dbArrD?.toString() ?: "")
            put("estDep", estDepD.toString())
            put("estArr", estArrD.toString())
            put("dur", if (hasExpDur) expDur.toString() else planDur.toString())
            put("ok", okPillText)
            put("upstream", upstreamDelayRounded?.toString() ?: "")
            itinerary.transferNodes.forEachIndexed { idx, tn ->
                val buf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
                val cp = tn.catchProb?.let { (it * 100.0).roundToInt() } ?: -1
                put("tn:$idx", "$buf:$cp:${tn.isDelayedEarlierCatch == true}")
            }
        }
    }
    val flashMap = rememberLiveFlashMap(
        resetKey = "${itinerary.id}|$rowSimKey",
        values = flashValues,
    )
    fun fTok(key: String): Int = flashMap[key] ?: 0

    Column(modifier = modifier.fillMaxWidth()) {
        if (showDeadlineDivider && dlCutoffMin != null) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                HorizontalDivider(modifier = Modifier.weight(1f))
                Text(
                    text = "After ${BerlinClock.fmtTime(dlCutoffMin)} deadline",
                    style = MaterialTheme.typography.labelSmall,
                    color = rtr.warn,
                )
                HorizontalDivider(modifier = Modifier.weight(1f))
            }
        }

        val targetCardBg = if (isGlobalBest || isWinBest) {
            cs.primaryContainer.copy(alpha = if (rtr.isDark) 0.18f else 0.22f)
        } else if (dominated) {
            rtr.cardAltSurface.copy(alpha = 0.88f)
        } else {
            rtr.cardSurface
        }
        val cardBg by animateColorAsState(targetCardBg, animationSpec = rtrTween(220))
        val targetBorderColor = if (isGlobalBest || isWinBest) cs.primary else rtr.cardBorder
        val cardBorderColor by animateColorAsState(targetBorderColor, animationSpec = rtrTween(220))
        Surface(
            shape = RoundedCornerShape(RtrTokens.CardRadius),
            color = cardBg,
            border = BorderStroke(
                width = if (isGlobalBest || isWinBest) 1.5.dp else 1.dp,
                color = cardBorderColor,
            ),
            modifier = Modifier
                .fillMaxWidth()
                .liveFlashHighlight(fTok("canceled"), cornerRadius = RtrTokens.CardRadius, maxAlpha = 0.14f, tintOverride = rtr.bad),
        ) {
            Column(modifier = Modifier.fillMaxWidth()) {
                val cardA11y = "Connection ${BerlinClock.fmtTime(schedDepMin)} to ${BerlinClock.fmtTime(schedArrMin)}, ${BerlinClock.fmtDur(planDur)}, $okPillText"
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable(enabled = !loading) { onOpen(itinerary.id) }
                        .semantics { contentDescription = cardA11y }
                        .padding(RtrTokens.CardPadding),
                ) {
                val fontScale = LocalDensity.current.fontScale
                val primaryTimeContent: @Composable (Modifier, Boolean) -> Unit = { mod, compact ->
                    if (isCanceled) {
                        val canceledText = buildAnnotatedString {
                            if (cancelFlags.strikeDep) {
                                withStyle(SpanStyle(textDecoration = TextDecoration.LineThrough)) {
                                    append(BerlinClock.fmtTime(schedDepMin))
                                }
                            } else {
                                append(BerlinClock.fmtTime(schedDepMin))
                            }
                            append(" – ")
                            withStyle(SpanStyle(textDecoration = TextDecoration.LineThrough)) {
                                append(BerlinClock.fmtTime(schedArrMin))
                            }
                        }
                        Text(
                            text = canceledText,
                            style = MaterialTheme.typography.titleMedium.tnum(),
                            color = cs.onSurfaceVariant,
                            maxLines = if (compact) 2 else 1,
                            softWrap = compact,
                            overflow = TextOverflow.Ellipsis,
                            modifier = mod,
                        )
                    } else {
                        Text(
                            text = "${BerlinClock.fmtTime(schedDepMin)} – ${BerlinClock.fmtTime(schedArrMin)}",
                            style = MaterialTheme.typography.titleMedium.tnum(),
                            color = cs.onSurface,
                            fontWeight = FontWeight.Bold,
                            maxLines = if (compact) 2 else 1,
                            softWrap = compact,
                            overflow = TextOverflow.Ellipsis,
                            modifier = mod,
                        )
                    }
                }
                val liveEstSubRows: @Composable () -> Unit = {
                    if (!isCanceled && hasLive) {
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(3.dp),
                            verticalArrangement = Arrangement.spacedBy(0.dp),
                            itemVerticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text("DB", style = MaterialTheme.typography.labelSmall, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                            val depStr = if (dbDepD != null) BerlinClock.fmtTime(schedDepMin + dbDepD) else BerlinClock.fmtTime(schedDepMin)
                            val depClr = if (dbDepD != null) delayToneColor(PlannerDomain.delayTone(dbDepD.toDouble())) else cs.onSurfaceVariant
                            Text(
                                depStr,
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = depClr,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.liveFlashHighlight(fTok("dbDep")),
                            )
                            Text("–", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                            val arrStr = if (dbArrD != null) BerlinClock.fmtTime(schedArrMin + dbArrD) else BerlinClock.fmtTime(schedArrMin)
                            val arrClr = if (dbArrD != null) delayToneColor(PlannerDomain.delayTone(dbArrD.toDouble())) else cs.onSurfaceVariant
                            Text(
                                arrStr,
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = arrClr,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.liveFlashHighlight(fTok("dbArr")),
                            )
                        }
                    }
                    if (!isCanceled && needEstRow) {
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(3.dp),
                            verticalArrangement = Arrangement.spacedBy(0.dp),
                            itemVerticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text("Est", style = MaterialTheme.typography.labelSmall, color = cs.primary, maxLines = 1, softWrap = false)
                            val estDepStr = if (depAgrees) {
                                BerlinClock.fmtTime(schedDepMin + (dbDepD ?: 0))
                            } else {
                                "~${BerlinClock.fmtTime(schedDepMin + estDepD)}"
                            }
                            val estDepClr = if (depAgrees) cs.onSurfaceVariant else delayToneColor(PlannerDomain.delayTone(estDepD.toDouble()))
                            Text(
                                estDepStr,
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = estDepClr,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.liveFlashHighlight(fTok("estDep")),
                            )
                            Text("–", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                            val estArrStr = if (arrAgrees) {
                                BerlinClock.fmtTime(schedArrMin + (dbArrD ?: 0))
                            } else {
                                "~${BerlinClock.fmtTime(schedArrMin + estArrD)}"
                            }
                            val estArrClr = if (arrAgrees) cs.onSurfaceVariant else delayToneColor(PlannerDomain.delayTone(estArrD.toDouble()))
                            Text(
                                estArrStr,
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = estArrClr,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.liveFlashHighlight(fTok("estArr")),
                            )
                        }
                    }
                }
                val durationTexts: @Composable () -> Unit = {
                    val animDurColor by animateColorAsState(
                        targetValue = if (isCanceled) cs.onSurfaceVariant else durColor,
                        animationSpec = rtrTween(200),
                    )
                    Text(
                        text = if (showDualDur) "${BerlinClock.fmtDur(expDur)} est" else BerlinClock.fmtDur(planDur),
                        style = MaterialTheme.typography.titleSmall.tnum(),
                        color = animDurColor,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.liveFlashHighlight(fTok("dur")),
                    )
                    if (showDualDur) {
                        Text(
                            text = "${BerlinClock.fmtDur(planDur)} ${if (itinerary.hasDelayedEarlierCatch == true) "live plan" else "plan"}",
                            style = MaterialTheme.typography.bodySmall.tnum(),
                            color = cs.onSurfaceVariant,
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                }
                val okPillBadge: @Composable () -> Unit = {
                    val animOkBg by animateColorAsState(okBg, animationSpec = rtrTween(220))
                    val animOkFg by animateColorAsState(okFg, animationSpec = rtrTween(220))
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.PillRadius),
                        color = animOkBg,
                        modifier = Modifier.liveFlashHighlight(fTok("ok"), cornerRadius = RtrTokens.PillRadius, maxAlpha = 0.28f),
                    ) {
                        Text(
                            text = okPillText,
                            style = MaterialTheme.typography.labelMedium.tnum(),
                            color = animOkFg,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                }

                // Header: Times & Duration + On-plan pill
                BoxWithConstraints(
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    val isCompactHeader = maxWidth < 340.dp || (fontScale >= 1.25f && maxWidth < 380.dp)
                    if (isCompactHeader) {
                        Column(
                            modifier = Modifier.fillMaxWidth(),
                            verticalArrangement = Arrangement.spacedBy(3.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                primaryTimeContent(Modifier.weight(1f), true)
                                okPillBadge()
                            }
                            if ((!isCanceled && (hasLive || needEstRow)) || planDur > 0) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                                    verticalAlignment = Alignment.Top,
                                ) {
                                    Column(modifier = Modifier.weight(1f)) {
                                        liveEstSubRows()
                                    }
                                    Column(horizontalAlignment = Alignment.End) {
                                        durationTexts()
                                    }
                                }
                            }
                        }
                    } else {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalAlignment = Alignment.Top,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                primaryTimeContent(Modifier, false)
                                liveEstSubRows()
                            }
                            Column(horizontalAlignment = Alignment.End) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    val animDurColor by animateColorAsState(
                                        targetValue = if (isCanceled) cs.onSurfaceVariant else durColor,
                                        animationSpec = rtrTween(200),
                                    )
                                    Text(
                                        text = if (showDualDur) "${BerlinClock.fmtDur(expDur)} est" else BerlinClock.fmtDur(planDur),
                                        style = MaterialTheme.typography.titleSmall.tnum(),
                                        color = animDurColor,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        softWrap = false,
                                        modifier = Modifier.liveFlashHighlight(fTok("dur")),
                                    )
                                    okPillBadge()
                                }
                                if (showDualDur) {
                                    Text(
                                        text = "${BerlinClock.fmtDur(planDur)} ${if (itinerary.hasDelayedEarlierCatch == true) "live plan" else "plan"}",
                                        style = MaterialTheme.typography.bodySmall.tnum(),
                                        color = cs.onSurfaceVariant,
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                }
                            }
                        }
                    }
                }

                Spacer(Modifier.height(8.dp))

                OverviewTimeline(
                    itinerary = itinerary,
                    showDelayShadows = showDelayShadows,
                    warpMaskColor = cardBg.compositeOver(rtr.cardSurface),
                    fbExpanded = isFbExpanded,
                    onToggleFb = if (hasMiniCascade) toggleFb else null,
                    miniCascade = miniCascade,
                    onOpenBranch = onOpen,
                    bestTradeoffId = effBestTradeoffId,
                    bestInWinId = effBestInWinId,
                    isPast = isPast,
                    loading = loading,
                )

                Spacer(Modifier.height(8.dp))

                // Footer badges, track & transfer summary + inline compact expand pill (0dp extra height)
                val mcTotal = miniCascade?.branches?.size ?: 0
                val mcHasTopFb = miniCascade?.branches?.any { it.isTopFallback } == true
                val mcExtraCount = (mcTotal - 1).coerceAtLeast(0)
                val mcA11yLabel = when {
                    isFbExpanded && mcHasTopFb && mcTotal == 1 -> "Hide fallback"
                    isFbExpanded -> "Hide alternatives"
                    mcHasTopFb && mcTotal > 1 -> "Show Plan B and $mcExtraCount more"
                    mcHasTopFb -> "Show Plan B fallback"
                    mcTotal == 1 -> "Show 1 alternative"
                    else -> "Show $mcTotal alternatives"
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (isCanceled) {
                        Text(
                            text = PlannerDomain.canceledReasonCopy(itinerary, simOverrides).label,
                            style = MaterialTheme.typography.bodySmall,
                            color = rtr.bad,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.weight(1f),
                        )
                    } else {
                        FlowRow(
                            modifier = Modifier.weight(1f),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                            itemVerticalAlignment = Alignment.CenterVertically,
                        ) {
                        when {
                            isPast -> TonalBadge("Already ran", BadgeTone.NEUTRAL)
                            afterDeadline && dlCutoffMin != null -> TonalBadge("After ${BerlinClock.fmtTime(dlCutoffMin)} deadline", BadgeTone.MID)
                            isInProgress -> TonalBadge("In progress", BadgeTone.NEUTRAL)
                            isGlobalBest -> TonalBadge("Best", BadgeTone.BRAND, leadingSparkle = true)
                            isWinBest -> TonalBadge("Window best", BadgeTone.BRAND)
                            !fastestOnly && prunedReason != null -> TonalBadge(
                                if (prunedReason == PruneReason.OVERTAKEN) "Overtaken" else "Slower",
                                BadgeTone.NEUTRAL,
                            )
                        }

                        val fbIsGlobalBest = matchedFallbackAlt != null && allowAltBest &&
                            matchedFallbackAlt.id == bestTradeoffId && !isGlobalBest
                        val fbIsWinBest = matchedFallbackAlt != null && allowAltBest &&
                            matchedFallbackAlt.id == bestInWinId && !isWinBest && !isGlobalBest
                        val otherBranchGlobalBest = !fbIsGlobalBest && allowAltBest && !isGlobalBest &&
                            miniCascade?.branches?.any { !it.isTopFallback && it.openDepId == bestTradeoffId } == true
                        val otherBranchWinBest = !fbIsGlobalBest && !fbIsWinBest && !otherBranchGlobalBest &&
                            allowAltBest && !isWinBest && !isGlobalBest &&
                            miniCascade?.branches?.any { !it.isTopFallback && it.openDepId == bestInWinId } == true
                        if (fbIsGlobalBest) {
                            TonalBadge("Plan B · Best", BadgeTone.BRAND, leadingSparkle = true)
                        } else if (fbIsWinBest) {
                            TonalBadge("Plan B · Window best", BadgeTone.BRAND)
                        } else if (otherBranchGlobalBest) {
                            TonalBadge("Alt · Best", BadgeTone.BRAND, leadingSparkle = true)
                        } else if (otherBranchWinBest) {
                            TonalBadge("Alt · Window best", BadgeTone.BRAND)
                        }

                        if (itinerary.hasDelayedEarlierCatch == true) {
                            TonalBadge("Late catch", BadgeTone.MID)
                        }

                        if (!depHasDb && !arrHasDb && upstreamLeg?.liveUpstreamDelayMin != null) {
                            val upD = upstreamLeg.liveUpstreamDelayMin!!.roundToInt()
                            val upClr = when {
                                upD >= 10 -> BadgeTone.BAD
                                upD >= 4 -> BadgeTone.MID
                                else -> BadgeTone.GOOD
                            }
                            val upTxt = if (upD == 0) "on time" else if (upD > 0) "+${upD}m" else "${upD}m"
                            TonalBadge(
                                "${TransitProductHelper.formatTrainLabel(upstreamLeg.routeShort, upstreamLeg.trainCat)} $upTxt live",
                                upClr,
                                modifier = Modifier.liveFlashHighlight(fTok("upstream"), cornerRadius = 8.dp, maxAlpha = 0.28f),
                            )
                        }

                        if (itinerary.transfers == 0) {
                            Text(
                                text = "Direct · no changes",
                                style = MaterialTheme.typography.bodySmall,
                                color = cs.onSurfaceVariant,
                            )
                        } else {
                            itinerary.transferNodes.forEachIndexed { idx, tn ->
                                val risk = PlannerDomain.transferRiskAssessment(itinerary, tn, idx)
                                val clr = when (risk.level) {
                                    RiskLevel.BAD -> rtr.bad
                                    RiskLevel.MID -> rtr.warn
                                    else -> cs.onSurfaceVariant
                                }
                                val buf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
                                val bufTxt = if (tn.isDelayedEarlierCatch == true) "~${buf}m*" else "${buf}m"
                                val cpTxt = tn.catchProb?.let { " (${PlannerDomain.pct(it)})" }.orEmpty()
                                Text(
                                    text = "${StationUtils.shortHubName(tn.stationName)} $bufTxt$cpTxt",
                                    style = MaterialTheme.typography.bodySmall.tnum(),
                                    color = clr,
                                    fontWeight = if (risk.level == RiskLevel.BAD || risk.level == RiskLevel.MID) FontWeight.SemiBold else FontWeight.Normal,
                                    modifier = Modifier.liveFlashHighlight(fTok("tn:$idx")),
                                )
                            }
                        }

                        val fc = ForecastDomain.forecastLabel(itinerary)
                        if (!fc.hasMetrics && itinerary.transfers > 0) {
                            TonalBadge(fc.short, BadgeTone.NEUTRAL)
                        }
                    }
                    }
                    if (hasMiniCascade && miniCascade != null) {
                        val showCount = !isFbExpanded && mcExtraCount > 0
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = cs.primary.copy(alpha = if (rtr.isDark) 0.16f else 0.12f),
                            modifier = Modifier
                                .height(24.dp)
                                .defaultMinSize(minWidth = 28.dp)
                                .clickable(role = Role.Button, onClick = toggleFb)
                                .semantics {
                                    contentDescription = mcA11yLabel
                                    stateDescription = if (isFbExpanded) "Expanded" else "Collapsed"
                                },
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(2.dp),
                                modifier = Modifier.padding(
                                    start = if (showCount) 8.dp else 6.dp,
                                    end = 6.dp,
                                ),
                            ) {
                                if (showCount) {
                                    Text(
                                        text = "+$mcExtraCount",
                                        style = MaterialTheme.typography.labelSmall.tnum(),
                                        color = cs.primary,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                }
                                Icon(
                                    imageVector = if (isFbExpanded) RtrIcons.ExpandLess else RtrIcons.ExpandMore,
                                    contentDescription = null,
                                    tint = cs.primary,
                                    modifier = Modifier.size(15.dp),
                                )
                            }
                        }
                    } else if (extraAlternatives.isNotEmpty()) {
                        val altCount = extraAlternatives.size
                        val altA11y = if (isAltsExpanded) "Hide alternatives" else altsSummary.ifBlank { "Show $altCount alternatives" }
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = cs.primary.copy(alpha = if (rtr.isDark) 0.16f else 0.12f),
                            modifier = Modifier
                                .height(24.dp)
                                .defaultMinSize(minWidth = 28.dp)
                                .clickable(role = Role.Button, onClick = toggleAlts)
                                .semantics {
                                    contentDescription = altA11y
                                    stateDescription = if (isAltsExpanded) "Expanded" else "Collapsed"
                                },
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(2.dp),
                                modifier = Modifier.padding(
                                    start = if (!isAltsExpanded) 8.dp else 6.dp,
                                    end = 6.dp,
                                ),
                            ) {
                                if (!isAltsExpanded) {
                                    Text(
                                        text = "+$altCount",
                                        style = MaterialTheme.typography.labelSmall.tnum(),
                                        color = cs.primary,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                }
                                Icon(
                                    imageVector = if (isAltsExpanded) RtrIcons.ExpandLess else RtrIcons.ExpandMore,
                                    contentDescription = null,
                                    tint = cs.primary,
                                    modifier = Modifier.size(15.dp),
                                )
                            }
                        }
                    }
                }
                }

                if (!hasMiniCascade && extraAlternatives.isNotEmpty()) {
                    AnimatedVisibility(visible = isAltsExpanded) {
                        Column(modifier = Modifier.fillMaxWidth()) {
                            extraAlternatives.forEach { alt ->
                                HorizontalDivider(color = rtr.cardBorder.copy(alpha = 0.5f))
                                CondensedAlternativeRow(
                                    primaryEffArrMin = primaryEffArrMin,
                                    alt = alt,
                                    isPast = isPast,
                                    isBest = allowAltBest &&
                                        (alt.id == bestTradeoffId || alt.id == bestInWinId),
                                    isGlobalBest = alt.id == bestTradeoffId,
                                    loading = loading,
                                    onOpen = onOpen,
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
private fun CondensedAlternativeRow(
    primaryEffArrMin: Int,
    alt: ResilientItinerary,
    isPast: Boolean,
    isBest: Boolean,
    isGlobalBest: Boolean,
    loading: Boolean,
    onOpen: (String) -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    val rtr = LocalRtrColors.current
    val altPlanDur = PlannerDomain.itinPlanDur(alt).roundToInt()
    val rawExpDur = alt.metrics.expectedDurationMin
    val expDurOrNull = rawExpDur?.takeIf { it.isFinite() }?.roundToInt()
    val altExpDur = expDurOrNull ?: altPlanDur
    val dualDur = expDurOrNull != null && abs(altExpDur - altPlanDur) >= 1
    val altOkTone = when {
        isPast -> SemanticTone.MUTED
        alt.transfers == 0 -> SemanticTone.GOOD
        else -> PlannerDomain.connectionOkTone(alt)
    }
    val (altOkBg, altOkFg) = semanticToneColors(altOkTone)
    val altOkTxt = when {
        alt.transfers == 0 -> "Direct"
        alt.metrics.probNoMissedTransfer != null -> PlannerDomain.pct(alt.metrics.probNoMissedTransfer)
        else -> "${alt.transfers} chg"
    }
    val altEffArrMin = PlannerDomain.itinEffArr(alt).roundToInt()
    val altArrDelay = altEffArrMin - alt.scheduledArrMin
    val arrDelta = altEffArrMin - primaryEffArrMin
    val arrDeltaTxt = when {
        arrDelta > 0 -> "+${arrDelta}m"
        arrDelta < 0 -> "${arrDelta}m"
        else -> "same arr"
    }
    val altDelayColor = when {
        altArrDelay >= 10 -> rtr.bad
        altArrDelay >= 1 -> rtr.warn
        else -> rtr.good
    }
    val trainChain = alt.legs
        .map { TransitProductHelper.formatTrainLabel(it.routeShort, it.trainCat) }
        .filter { it.isNotEmpty() }
        .joinToString(" → ")
    val transferSummary = if (alt.transfers == 0) {
        "Direct · no changes"
    } else {
        alt.transferNodes.joinToString(" · ") { tn ->
            val buf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
            val bufTxt = if (tn.isDelayedEarlierCatch == true) "~${buf}m*" else "${buf}m"
            val cpTxt = tn.catchProb?.let { " (${PlannerDomain.pct(it)})" }.orEmpty()
            "${StationUtils.shortHubName(tn.stationName)} $bufTxt$cpTxt"
        }
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .defaultMinSize(minHeight = 48.dp)
            .clickable(enabled = !loading) { onOpen(alt.id) }
            .padding(horizontal = RtrTokens.CardPadding, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(3.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            FlowRow(
                modifier = Modifier.weight(1f).padding(end = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(2.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "${BerlinClock.fmtTime(alt.depMin)} – ${BerlinClock.fmtTime(altEffArrMin)}",
                    style = MaterialTheme.typography.bodyMedium.tnum(),
                    color = cs.onSurface,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    softWrap = false,
                )
                if (altArrDelay != 0) {
                    Text(
                        text = if (altArrDelay > 0) "+${altArrDelay}m" else "${altArrDelay}m",
                        style = MaterialTheme.typography.labelSmall.tnum(),
                        color = altDelayColor,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
                Text(
                    text = "($arrDeltaTxt)",
                    style = MaterialTheme.typography.labelSmall.tnum(),
                    color = cs.onSurfaceVariant,
                    maxLines = 1,
                    softWrap = false,
                )
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Surface(
                    shape = RoundedCornerShape(RtrTokens.PillRadius),
                    color = altOkBg,
                ) {
                    Text(
                        text = altOkTxt,
                        style = MaterialTheme.typography.labelSmall.tnum(),
                        color = altOkFg,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                    )
                }
                Icon(
                    imageVector = RtrIcons.ChevronRight,
                    contentDescription = null,
                    tint = cs.onSurfaceVariant,
                    modifier = Modifier.size(16.dp),
                )
            }
        }
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(3.dp),
            itemVerticalAlignment = Alignment.CenterVertically,
        ) {
            if (isBest) {
                TonalBadge(
                    text = if (isGlobalBest) "Best" else "Window best",
                    tone = BadgeTone.BRAND,
                    leadingSparkle = isGlobalBest,
                )
            }
            Text(
                text = if (dualDur) "${BerlinClock.fmtDur(altExpDur)} est" else BerlinClock.fmtDur(altPlanDur),
                style = MaterialTheme.typography.labelMedium.tnum(),
                color = cs.onSurface,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                softWrap = false,
            )
            if (trainChain.isNotEmpty()) {
                Text(
                    text = trainChain,
                    style = MaterialTheme.typography.bodySmall,
                    color = cs.onSurface,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
        Text(
            text = transferSummary,
            style = MaterialTheme.typography.labelSmall.tnum(),
            color = cs.onSurfaceVariant,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
