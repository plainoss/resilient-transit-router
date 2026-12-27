package de.rtr.mobile.ui.components

import androidx.compose.animation.AnimatedVisibility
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
import de.rtr.mobile.domain.TopFallback
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.ui.charts.OverviewTimeline
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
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
    val topFbSplitIdx = remember(itinerary, topFallback) {
        if (topFallback != null) PlannerDomain.resolveTopFallbackIndex(itinerary, topFallback) else -1
    }
    val hasMiniCascade = topFallback != null && topFbSplitIdx >= 0 && itinerary.legs.isNotEmpty()
    val partitionedAlts = remember(itinerary, alternatives, topFallback) {
        PlannerDomain.partitionAlternativesForFallback(itinerary, alternatives, topFallback)
    }
    val matchedFallbackAlt = partitionedAlts.matchedFallbackAlt
    val extraAlternatives = partitionedAlts.extraAlternatives
    val fbStayOnBoard = topFallback != null && topFbSplitIdx >= 0 &&
        PlannerDomain.isStayOnBoardFallback(itinerary.legs.getOrNull(topFbSplitIdx), topFallback.option)
    val fbTrainCats = remember(itinerary, topFbSplitIdx, matchedFallbackAlt, fbStayOnBoard) {
        when {
            topFbSplitIdx < 0 -> emptyList()
            matchedFallbackAlt != null -> {
                val prefixEnd = if (fbStayOnBoard) topFbSplitIdx else topFbSplitIdx + 1
                if (prefixEnd < matchedFallbackAlt.legs.size) {
                    matchedFallbackAlt.legs.subList(prefixEnd, matchedFallbackAlt.legs.size).map { it.trainCat }
                } else {
                    emptyList()
                }
            }
            fbStayOnBoard -> listOfNotNull(itinerary.legs.getOrNull(topFbSplitIdx)?.trainCat)
            else -> emptyList()
        }
    }
    val fbTrainCat = fbTrainCats.firstOrNull()

    var localAltsExpanded by remember(itinerary.id, fastestOnly) { mutableStateOf(false) }
    val isAltsExpanded = altsExpanded ?: localAltsExpanded
    val toggleAlts: () -> Unit = onToggleAlts ?: { localAltsExpanded = !localAltsExpanded }
    val allowAltBest = !isPast && !isInProgress && !afterDeadline
    val effBestTradeoffId = if (allowAltBest) bestTradeoffId else null
    val effBestInWinId = if (allowAltBest) bestInWinId else null
    val primaryEffArrMin = PlannerDomain.itinEffArr(itinerary).roundToInt()
    val altsSummary = remember(itinerary, extraAlternatives, effBestTradeoffId, effBestInWinId, hasMiniCascade) {
        if (extraAlternatives.isNotEmpty()) {
            PlannerDomain.formatCondensedAlternativesSummary(
                primary = itinerary,
                alternatives = extraAlternatives,
                bestTradeoffId = effBestTradeoffId,
                bestInWinId = effBestInWinId,
                otherPrefix = hasMiniCascade,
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

        val cardBg = if (isGlobalBest || isWinBest) {
            cs.primaryContainer.copy(alpha = if (rtr.isDark) 0.18f else 0.22f)
        } else if (dominated) {
            rtr.cardAltSurface.copy(alpha = 0.88f)
        } else {
            rtr.cardSurface
        }
        Surface(
            shape = RoundedCornerShape(RtrTokens.CardRadius),
            color = cardBg,
            border = BorderStroke(
                width = if (isGlobalBest || isWinBest) 1.5.dp else 1.dp,
                color = if (isGlobalBest || isWinBest) cs.primary else rtr.cardBorder,
            ),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable(enabled = !loading) { onOpen(itinerary.id) }
                        .semantics {
                            contentDescription = "Connection ${BerlinClock.fmtTime(schedDepMin)} to ${BerlinClock.fmtTime(schedArrMin)}, ${BerlinClock.fmtDur(planDur)}, $okPillText"
                        }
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
                            Text(depStr, style = MaterialTheme.typography.bodySmall.tnum(), color = depClr, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                            Text("–", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                            val arrStr = if (dbArrD != null) BerlinClock.fmtTime(schedArrMin + dbArrD) else BerlinClock.fmtTime(schedArrMin)
                            val arrClr = if (dbArrD != null) delayToneColor(PlannerDomain.delayTone(dbArrD.toDouble())) else cs.onSurfaceVariant
                            Text(arrStr, style = MaterialTheme.typography.bodySmall.tnum(), color = arrClr, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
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
                            Text(estDepStr, style = MaterialTheme.typography.bodySmall.tnum(), color = estDepClr, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                            Text("–", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                            val estArrStr = if (arrAgrees) {
                                BerlinClock.fmtTime(schedArrMin + (dbArrD ?: 0))
                            } else {
                                "~${BerlinClock.fmtTime(schedArrMin + estArrD)}"
                            }
                            val estArrClr = if (arrAgrees) cs.onSurfaceVariant else delayToneColor(PlannerDomain.delayTone(estArrD.toDouble()))
                            Text(estArrStr, style = MaterialTheme.typography.bodySmall.tnum(), color = estArrClr, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                        }
                    }
                }
                val durationTexts: @Composable () -> Unit = {
                    Text(
                        text = if (showDualDur) "${BerlinClock.fmtDur(expDur)} est" else BerlinClock.fmtDur(planDur),
                        style = MaterialTheme.typography.titleSmall.tnum(),
                        color = if (isCanceled) cs.onSurfaceVariant else durColor,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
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
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.PillRadius),
                        color = okBg,
                    ) {
                        Text(
                            text = okPillText,
                            style = MaterialTheme.typography.labelMedium.tnum(),
                            color = okFg,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                }

                // Header: Times & Duration + On-plan pill
                BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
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
                                    Text(
                                        text = if (showDualDur) "${BerlinClock.fmtDur(expDur)} est" else BerlinClock.fmtDur(planDur),
                                        style = MaterialTheme.typography.titleSmall.tnum(),
                                        color = if (isCanceled) cs.onSurfaceVariant else durColor,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        softWrap = false,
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
                    fbTrainCat = fbTrainCat,
                    fbTrainCats = fbTrainCats,
                )

                Spacer(Modifier.height(8.dp))

                // Footer badges, track & transfer summary
                if (isCanceled) {
                    Text(
                        text = PlannerDomain.canceledReasonCopy(itinerary, simOverrides).label,
                        style = MaterialTheme.typography.bodySmall,
                        color = rtr.bad,
                        fontWeight = FontWeight.SemiBold,
                    )
                } else {
                    FlowRow(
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
                        if (fbIsGlobalBest) {
                            TonalBadge("Plan B · Best", BadgeTone.BRAND, leadingSparkle = true)
                        } else if (fbIsWinBest) {
                            TonalBadge("Plan B · Window best", BadgeTone.BRAND)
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
                                )
                            }
                        }

                        val fc = ForecastDomain.forecastLabel(itinerary)
                        if (!fc.hasMetrics && itinerary.transfers > 0) {
                            TonalBadge(fc.short, BadgeTone.NEUTRAL)
                        }
                    }
                }
                }

                if (topFallback != null && topFbSplitIdx >= 0 && itinerary.legs.isNotEmpty()) {
                    AnimatedVisibility(visible = isFbExpanded) {
                        Column(modifier = Modifier.fillMaxWidth()) {
                            HorizontalDivider(color = rtr.cardBorder.copy(alpha = 0.55f))
                            PlanBFallbackDrawer(
                                primary = itinerary,
                                topFallback = topFallback,
                                splitIdx = topFbSplitIdx,
                                matchedAlt = matchedFallbackAlt,
                                isPast = isPast,
                                isBest = matchedFallbackAlt != null && allowAltBest &&
                                    (matchedFallbackAlt.id == bestTradeoffId || matchedFallbackAlt.id == bestInWinId),
                                isGlobalBest = matchedFallbackAlt != null && matchedFallbackAlt.id == bestTradeoffId,
                                loading = loading,
                                onOpen = onOpen,
                            )
                        }
                    }
                }

                if (extraAlternatives.isNotEmpty()) {
                    HorizontalDivider(color = rtr.cardBorder.copy(alpha = 0.7f))
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .defaultMinSize(minHeight = 48.dp)
                            .clickable(role = Role.Button, onClick = toggleAlts)
                            .padding(horizontal = RtrTokens.CardPadding, vertical = 8.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = altsSummary,
                            style = MaterialTheme.typography.labelLarge.tnum(),
                            color = cs.primary,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f).padding(end = 8.dp),
                        )
                        Icon(
                            imageVector = if (isAltsExpanded) RtrIcons.ExpandLess else RtrIcons.ExpandMore,
                            contentDescription = if (isAltsExpanded) "Hide alternatives" else "Show alternatives",
                            tint = cs.primary,
                            modifier = Modifier.size(18.dp),
                        )
                    }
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

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PlanBFallbackDrawer(
    primary: ResilientItinerary,
    topFallback: TopFallback,
    splitIdx: Int,
    matchedAlt: ResilientItinerary?,
    isPast: Boolean,
    isBest: Boolean,
    isGlobalBest: Boolean,
    loading: Boolean,
    onOpen: (String) -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    val rtr = LocalRtrColors.current
    val fb = topFallback.option
    val effDep = PlannerDomain.itinEffDep(primary)
    val effArr = PlannerDomain.itinEffArr(primary)
    val planSchedArr = if (primary.hasDelayedEarlierCatch == true) effArr.roundToInt() else primary.scheduledArrMin
    val incLeg = primary.legs.getOrNull(splitIdx)
    val stayOnBoard = PlannerDomain.isStayOnBoardFallback(incLeg, fb)
    val fbTrainRaw = fb.fallbackLegs.firstOrNull()?.let { TransitProductHelper.formatTrainLabel(it.routeShort) }
        ?.takeIf { it.isNotEmpty() }
        ?: TransitProductHelper.formatTrainLabel(fb.nextRouteShort)
            .ifEmpty { "Fallback" }
    val fbTitleTrain = if (stayOnBoard) "stay on board $fbTrainRaw" else fbTrainRaw

    val fbSchedArr = matchedAlt?.scheduledArrMin ?: fb.scheduledFinalArrMin ?: fb.expectedFinalArrMin.roundToInt()
    val fbExpArr = matchedAlt?.metrics?.expectedArrMin?.roundToInt() ?: fb.expectedFinalArrMin.roundToInt()
    val slip = ForecastDomain.fbLaterMin(fbSchedArr, fb.laterThanPlanMin, planSchedArr)
    val slipPart = when {
        slip == null || slip == 0 -> ""
        slip > 0 -> ", +${slip}m"
        else -> ", ${slip}m"
    }
    val showExpNote = abs(fbExpArr - fbSchedArr) >= 2

    val pillTone = when {
        isPast -> SemanticTone.MUTED
        matchedAlt != null -> when {
            matchedAlt.transfers == 0 -> SemanticTone.GOOD
            else -> PlannerDomain.connectionOkTone(matchedAlt)
        }
        fb.catchProb >= 0.8 -> SemanticTone.GOOD
        fb.catchProb >= 0.5 -> SemanticTone.MID
        else -> SemanticTone.BAD
    }
    val (pillBg, pillFg) = semanticToneColors(pillTone)
    val pillText = when {
        matchedAlt != null -> when {
            matchedAlt.transfers == 0 -> "Direct"
            matchedAlt.metrics.probNoMissedTransfer != null -> "${PlannerDomain.pct(matchedAlt.metrics.probNoMissedTransfer)} full"
            else -> "${matchedAlt.transfers} chg"
        }
        else -> "${PlannerDomain.pct(fb.catchProb)} catch"
    }

    val durText = if (matchedAlt != null) {
        val altPlanDur = PlannerDomain.itinPlanDur(matchedAlt).roundToInt()
        BerlinClock.fmtDur(maxOf(1, altPlanDur))
    } else {
        BerlinClock.fmtDur(maxOf(1, (fbSchedArr - effDep).roundToInt()))
    }

    val legChain = if (matchedAlt != null) {
        matchedAlt.legs
            .map { TransitProductHelper.formatTrainLabel(it.routeShort, it.trainCat) }
            .filter { it.isNotEmpty() }
            .joinToString(" → ")
    } else {
        val prefixEnd = if (stayOnBoard) splitIdx else splitIdx + 1
        val prefixNames = primary.legs.take(prefixEnd.coerceIn(0, primary.legs.size))
            .map { TransitProductHelper.formatTrainLabel(it.routeShort, it.trainCat) }
        val tailNames = if (fb.fallbackLegs.isNotEmpty()) {
            fb.fallbackLegs.map { TransitProductHelper.formatTrainLabel(it.routeShort) }
        } else {
            listOf(fbTrainRaw)
        }
        (prefixNames + tailNames).filter { it.isNotEmpty() }.joinToString(" → ")
    }

    val detailTail = if (matchedAlt != null) {
        buildString {
            append(durText)
            if (showExpNote) append(" · exp ~${BerlinClock.fmtTime(fbExpArr)}")
            if (legChain.isNotEmpty()) append(" · $legChain")
            if (matchedAlt.transferNodes.isNotEmpty()) {
                val xfers = matchedAlt.transferNodes.joinToString(" · ") { tn ->
                    val buf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
                    val bufTxt = if (tn.isDelayedEarlierCatch == true) "~${buf}m*" else "${buf}m"
                    val cpTxt = tn.catchProb?.let { " (${PlannerDomain.pct(it)})" }.orEmpty()
                    "${StationUtils.shortHubName(tn.stationName)} $bufTxt$cpTxt"
                }
                append(" · $xfers")
            }
        }
    } else {
        val splitTn = primary.transferNodes.getOrNull(splitIdx)
        val hubNote = splitTn?.let { tn ->
            val hub = StationUtils.shortHubName(tn.stationName)
            if (stayOnBoard) {
                "stay on board at $hub"
            } else {
                val walk = fb.walkMin ?: tn.minTransferMin
                if (walk > 0) "$hub ${walk}m walk" else hub
            }
        }.orEmpty()
        buildString {
            append(durText)
            if (showExpNote) append(" · exp ~${BerlinClock.fmtTime(fbExpArr)}")
            if (legChain.isNotEmpty()) append(" · $legChain")
            if (hubNote.isNotEmpty()) append(" · $hubNote")
        }
    }

    val drawerBg = if (rtr.isDark) cs.background else rtr.cardAltSurface
    val rowModifier = if (matchedAlt != null) {
        Modifier
            .fillMaxWidth()
            .defaultMinSize(minHeight = 48.dp)
            .clickable(enabled = !loading) { onOpen(matchedAlt.id) }
            .padding(horizontal = RtrTokens.CardPadding, vertical = 10.dp)
    } else {
        Modifier
            .fillMaxWidth()
            .padding(horizontal = RtrTokens.CardPadding, vertical = 10.dp)
    }

    Surface(color = drawerBg, modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = rowModifier,
            verticalArrangement = Arrangement.spacedBy(4.dp),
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
                        text = "Plan B · $fbTitleTrain (${BerlinClock.fmtTime(fbSchedArr)}$slipPart)",
                        style = MaterialTheme.typography.bodySmall.tnum(),
                        color = cs.onSurface,
                        fontWeight = FontWeight.Bold,
                    )
                    if (isBest) {
                        TonalBadge(
                            text = if (isGlobalBest) "Best" else "Window best",
                            tone = BadgeTone.BRAND,
                            leadingSparkle = isGlobalBest,
                        )
                    }
                }
                Row(
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.PillRadius),
                        color = pillBg,
                    ) {
                        Text(
                            text = pillText,
                            style = MaterialTheme.typography.labelSmall.tnum(),
                            color = pillFg,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                        )
                    }
                    if (matchedAlt != null) {
                        Icon(
                            imageVector = RtrIcons.ChevronRight,
                            contentDescription = "Open Plan B details",
                            tint = cs.onSurfaceVariant,
                            modifier = Modifier.size(16.dp),
                        )
                    }
                }
            }
            Text(
                text = detailTail,
                style = MaterialTheme.typography.bodySmall.tnum(),
                color = cs.onSurfaceVariant,
            )
        }
    }
}
