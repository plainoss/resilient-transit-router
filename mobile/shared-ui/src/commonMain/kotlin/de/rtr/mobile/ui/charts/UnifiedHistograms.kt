package de.rtr.mobile.ui.charts

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.Curves
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RiskLevel
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

enum class HistogramTab {
    ARRIVAL,
    TRANSFER,
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun UnifiedHistograms(
    itinerary: ResilientItinerary,
    data: RouteApiResponse,
    transferIdx: Int,
    outcomeIdx: Int,
    activeTab: HistogramTab,
    onTabChange: (HistogramTab) -> Unit,
    onSelectTransfer: (Int) -> Unit,
    onSelectOutcome: (Int, String) -> Unit,
    onSelectPeak: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val peaks = itinerary.metrics.arrivalPeaks
    val peakCumProbs = remember(peaks) {
        PlannerDomain.cumulativeProbsByArrival(
            peaks.map { pk ->
                PlannerDomain.TimedProbability(
                    arrMin = pk.arrMin,
                    prob = pk.prob,
                    isPrimary = pk.isPlanA,
                )
            }
        )
    }
    val tns = itinerary.transferNodes
    if (peaks.isEmpty() && tns.isEmpty()) return

    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val textMeasurer = rememberTextMeasurer()

    val hi = min(transferIdx, max(0, tns.lastIndex))
    val tn = tns.getOrNull(hi)
    val maxOut = if (tn != null) 1 + tn.fallbacks.size else 1
    val activeOut = min(max(0, outcomeIdx), max(0, maxOut - 1))
    val activePeak = Curves.matchPeakIdx(peaks, tn, activeOut)
    val selPk = peaks.getOrNull(activePeak) ?: peaks.firstOrNull()
    val hasBoth = peaks.isNotEmpty() && tn != null

    val worstRiskColor = when {
        tns.indices.any { PlannerDomain.transferRiskAssessment(itinerary, tns[it], it).level == RiskLevel.BAD } -> rtrColors.bad
        tns.indices.any { PlannerDomain.transferRiskAssessment(itinerary, tns[it], it).level == RiskLevel.MID } -> rtrColors.warn
        else -> rtrColors.good
    }

    val maxCatch = tn?.let {
        it.maxCatchDelayMin ?: max(0, it.scheduledBufferMin - it.minTransferMin)
    } ?: 0

    val effArr = PlannerDomain.itinEffArr(itinerary)
    val arrCurve = remember(itinerary.metrics.arrivalDensity, peaks, effArr, itinerary.metrics.p90ArrMin, data.deadlineMin) {
        Curves.buildArrivalDensityCurve(
            density = itinerary.metrics.arrivalDensity,
            peaks = peaks,
            scheduledArrMin = effArr.roundToInt(),
            p90ArrMin = itinerary.metrics.p90ArrMin ?: effArr,
            deadlineMin = data.deadlineMin,
        )
    }

    val incLeg = tn?.let { itinerary.legs.getOrNull(hi) }
    val liveObsDelay = incLeg?.liveDelayMin?.takeIf { it > 0.0 }
    val delayCurve = remember(incLeg?.arrDelayPmf, data.delayBinUpper, maxCatch, tn?.fallbacks, liveObsDelay) {
        if (tn != null) {
            Curves.buildDelayPdfCurve(
                pmf15 = incLeg?.arrDelayPmf,
                binUpper = data.delayBinUpper,
                maxCatch = maxCatch,
                fallbacks = tn.fallbacks,
                liveObs = liveObsDelay,
            )
        } else null
    }

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(RtrTokens.CardRadius),
        color = rtrColors.cardSurface,
        border = BorderStroke(1.dp, rtrColors.cardBorder),
    ) {
        Column(modifier = Modifier.padding(RtrTokens.CardPadding)) {
            Text("Probability analysis", style = MaterialTheme.typography.titleMedium)
            Text(
                "Tap any curve zone to cross-highlight cascades",
                style = MaterialTheme.typography.bodySmall,
                color = cs.onSurfaceVariant,
            )

            if (hasBoth) {
                Spacer(Modifier.height(8.dp))
                val tabIndex = if (activeTab == HistogramTab.ARRIVAL) 0 else 1
                PrimaryTabRow(selectedTabIndex = tabIndex) {
                    Tab(
                        selected = activeTab == HistogramTab.ARRIVAL,
                        onClick = { onTabChange(HistogramTab.ARRIVAL) },
                        text = { Text("Arrival odds") },
                    )
                    Tab(
                        selected = activeTab == HistogramTab.TRANSFER,
                        onClick = { onTabChange(HistogramTab.TRANSFER) },
                        text = {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Box(
                                    modifier = Modifier
                                        .size(8.dp)
                                        .clip(CircleShape)
                                        .background(worstRiskColor),
                                )
                                Text("Transfer risk")
                            }
                        },
                    )
                }
            }

            Spacer(Modifier.height(10.dp))

            if (arrCurve != null && (!hasBoth || activeTab == HistogramTab.ARRIVAL)) {
                val p90Min = itinerary.metrics.p90ArrMin
                val dlMin = data.deadlineMin
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        "Arrival at ${StationUtils.shortHubName(data.destName.ifBlank { "Dest" })}",
                        style = MaterialTheme.typography.titleSmall,
                        modifier = Modifier.weight(1f).padding(end = 8.dp),
                    )
                    if (p90Min != null) {
                        Text(
                            "P90 ${BerlinClock.fmtTime(p90Min)}",
                            style = MaterialTheme.typography.bodySmall.tnum(),
                            color = cs.onSurfaceVariant,
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                }
                Spacer(Modifier.height(6.dp))

                val vbW = 360f
                val vbH = 152f
                val padX = 12f
                val padTop = 28f
                val padBot = 26f
                val pw = vbW - padX * 2f
                val ph = vbH - padTop - padBot
                val baseY = padTop + ph
                val span = max(1.0, arrCurve.xMax - arrCurve.xMin)
                val inRangeLobes = arrCurve.lobes.filter { !it.outOfRange }
                val outTailLobe = arrCurve.lobes.firstOrNull { it.outOfRange }
                val tailBadgeProb = outTailLobe?.peak?.prob ?: arrCurve.tailProb

                Canvas(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(168.dp)
                        .semantics {
                            contentDescription = "Destination arrival probability density curve. Tap a lobe to highlight fallback scenario."
                        }
                        .pointerInput(arrCurve, activePeak) {
                            detectTapGestures { offset ->
                                val sx = size.width / vbW
                                val tapMin = arrCurve.xMin + ((offset.x / sx - padX) / pw) * span
                                val hit = inRangeLobes.firstOrNull { tapMin in it.startMin..it.endMin }
                                    ?: inRangeLobes.minByOrNull { abs(it.peak.arrMin - tapMin) }
                                if (hit != null) {
                                    onSelectPeak(hit.peakIdx)
                                }
                            }
                        },
                ) {
                    val sx = size.width / vbW
                    val sy = size.height / vbH
                    fun xOf(m: Double): Float = (padX + ((m - arrCurve.xMin) / span).toFloat() * pw) * sx
                    fun yOf(v: Double): Float = (baseY - v.coerceIn(0.0, 1.0).toFloat() * (ph - 8f)) * sy

                    val linePath = Path()
                    val areaPath = Path()
                    arrCurve.points.forEachIndexed { idx, pt ->
                        val px = xOf(pt.x)
                        val py = yOf(pt.y)
                        if (idx == 0) {
                            linePath.moveTo(px, py)
                            areaPath.moveTo(px, baseY * sy)
                            areaPath.lineTo(px, py)
                        } else {
                            linePath.lineTo(px, py)
                            areaPath.lineTo(px, py)
                        }
                    }
                    if (arrCurve.points.isNotEmpty()) {
                        areaPath.lineTo(xOf(arrCurve.points.last().x), baseY * sy)
                        areaPath.close()
                    }

                    // 50% guide + baseline
                    drawLine(
                        color = cs.outlineVariant.copy(alpha = 0.55f),
                        start = Offset(padX * sx, (padTop + ph * 0.5f) * sy),
                        end = Offset((vbW - padX) * sx, (padTop + ph * 0.5f) * sy),
                        strokeWidth = 0.8f * sy,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(2f * sx, 3f * sx)),
                    )
                    drawLine(
                        color = cs.outlineVariant,
                        start = Offset(padX * sx, baseY * sy),
                        end = Offset((vbW - padX) * sx, baseY * sy),
                        strokeWidth = 1f * sy,
                    )

                    // Lobe slices
                    for (lobe in inRangeLobes) {
                        val lit = activePeak == lobe.peakIdx
                        val lx1 = max(padX * sx, xOf(lobe.startMin))
                        val lx2 = min((vbW - padX) * sx, xOf(lobe.endMin))
                        val clr = rtrColors.toneColor(lobe.tone, cs.primary, cs.onSurfaceVariant)
                        clipRect(left = lx1, top = (padTop - 4f) * sy, right = lx2, bottom = baseY * sy + 4f * sy) {
                            drawPath(areaPath, color = clr.copy(alpha = if (lit) 0.42f else 0.14f))
                            drawPath(
                                linePath,
                                color = clr.copy(alpha = if (lit) 1f else 0.55f),
                                style = Stroke(width = (if (lit) 2.2f else 1.3f) * sy, join = StrokeJoin.Round),
                            )
                        }
                        val tx = xOf(lobe.peak.arrMin.coerceIn(arrCurve.xMin, arrCurve.xMax))
                        drawLine(
                            color = clr,
                            start = Offset(tx, (baseY - 2f) * sy),
                            end = Offset(tx, (baseY + 5f) * sy),
                            strokeWidth = (if (lit) 2.2f else 1.5f) * sy,
                        )
                        drawCircle(color = clr, radius = (if (lit) 3f else 2.2f) * sy, center = Offset(tx, baseY * sy))

                        if (lobe.peak.prob >= 0.015 || inRangeLobes.size <= 2) {
                            val pctTxt = if (lobe.peak.prob > 0.0 && lobe.peak.prob < 0.005) "<1%" else PlannerDomain.pct(lobe.peak.prob)
                            val m = textMeasurer.measure(
                                pctTxt,
                                style = TextStyle(
                                    color = if (lit) cs.onSurface else cs.onSurfaceVariant,
                                    fontSize = 11.sp,
                                    fontWeight = if (lit) FontWeight.Bold else FontWeight.SemiBold,
                                ),
                            )
                            val cx = xOf(lobe.crestMin).coerceIn(padX * sx + m.size.width / 2f, (vbW - padX) * sx - m.size.width / 2f)
                            val cy = max(4f * sy, yOf(lobe.crestY) - m.size.height - 4f * sy)
                            drawText(m, topLeft = Offset(cx - m.size.width / 2f, cy))
                        }
                    }

                    // P90 marker
                    if (p90Min != null && p90Min in arrCurve.xMin..arrCurve.xMax) {
                        val px = xOf(p90Min)
                        drawLine(
                            color = cs.onSurfaceVariant,
                            start = Offset(px, (padTop - 4f) * sy),
                            end = Offset(px, (baseY + 2f) * sy),
                            strokeWidth = 1.2f * sy,
                            pathEffect = PathEffect.dashPathEffect(floatArrayOf(3f * sx, 2f * sx)),
                        )
                        val m = textMeasurer.measure("P90", style = TextStyle(color = cs.onSurfaceVariant, fontSize = 10.sp, fontWeight = FontWeight.SemiBold))
                        drawText(m, topLeft = Offset((px - m.size.width / 2f).coerceIn(padX * sx, size.width - padX * sx - m.size.width), 2f * sy))
                    }

                    // Deadline marker
                    if (dlMin != null && dlMin.toDouble() in arrCurve.xMin..arrCurve.xMax) {
                        val dx = xOf(dlMin.toDouble())
                        drawLine(
                            color = cs.primary,
                            start = Offset(dx, (padTop - 6f) * sy),
                            end = Offset(dx, (baseY + 2f) * sy),
                            strokeWidth = 1.6f * sy,
                            pathEffect = PathEffect.dashPathEffect(floatArrayOf(4f * sx, 2f * sx)),
                        )
                        val m = textMeasurer.measure(
                            "Due ${BerlinClock.fmtTime(dlMin)}",
                            style = TextStyle(color = cs.primary, fontSize = 10.sp, fontWeight = FontWeight.Bold),
                        )
                        drawText(m, topLeft = Offset((dx - m.size.width / 2f).coerceIn(padX * sx, size.width - padX * sx - m.size.width), 2f * sy))
                    }

                    // Out-of-range tail chip
                    if (tailBadgeProb >= 0.005) {
                        val tm = textMeasurer.measure(
                            "+${PlannerDomain.pct(tailBadgeProb)} tail",
                            style = TextStyle(
                                color = rtrColors.onBadContainer,
                                fontSize = 9.5.sp,
                                fontWeight = FontWeight.Bold,
                            ).tnum(),
                        )
                        val chipW = max(58f * sx, tm.size.width + 12f * density)
                        val chipH = max(16f * sy, tm.size.height + 4f * density)
                        val chipY = 3f * sy
                        val chipX = ((vbW - padX) * sx - chipW).coerceIn(0f, (size.width - chipW).coerceAtLeast(0f))
                        drawRoundRect(
                            color = rtrColors.badContainer,
                            topLeft = Offset(chipX, chipY),
                            size = Size(chipW, chipH),
                            cornerRadius = CornerRadius(4f * sx, 4f * sy),
                        )
                        drawText(
                            tm,
                            topLeft = Offset(chipX + (chipW - tm.size.width) / 2f, chipY + (chipH - tm.size.height) / 2f),
                        )
                    }

                    // X-axis ticks
                    var lastTickRight = -99f
                    for (t in arrCurve.ticks) {
                        val tx = xOf(t.toDouble())
                        val lbl = BerlinClock.fmtTime(t)
                        val m = textMeasurer.measure(lbl, style = TextStyle(color = cs.onSurfaceVariant, fontSize = 10.5.sp))
                        val leftEdge = when {
                            tx < (padX + 28f) * sx -> tx
                            tx > (vbW - padX - 28f) * sx -> tx - m.size.width
                            else -> tx - m.size.width / 2f
                        }
                        if (leftEdge < lastTickRight + 8f * sx) continue
                        lastTickRight = leftEdge + m.size.width
                        drawLine(
                            color = cs.outlineVariant,
                            start = Offset(tx, baseY * sy),
                            end = Offset(tx, (baseY + 3f) * sy),
                            strokeWidth = 1f * sy,
                        )
                        drawText(m, topLeft = Offset(leftEdge, (baseY + 5f) * sy))
                    }
                }

                if (selPk != null) {
                    Spacer(Modifier.height(4.dp))
                    val prefix = when {
                        selPk.isPlanA -> "Plan A window"
                        selPk.isTail -> "Severe fallback tail"
                        else -> "Fallback arrival"
                    }
                    val selCumP = peakCumProbs.getOrNull(activePeak)
                    val cumSuffix = if (selCumP != null && selCumP - selPk.prob >= 0.005) {
                        " · ${PlannerDomain.fmtScenarioProb(selCumP)} by here"
                    } else ""
                    Text(
                        text = "$prefix: ${PlannerDomain.pct(selPk.prob)} arrive ~${BerlinClock.fmtTime(selPk.arrMin)}$cumSuffix (${BerlinClock.fmtDur(selPk.durMin)})",
                        style = MaterialTheme.typography.bodySmall.tnum(),
                        color = cs.onSurfaceVariant,
                    )
                }
            }

            if (tn != null && (!hasBoth || activeTab == HistogramTab.TRANSFER)) {
                val legTitle = TransitProductHelper.formatTrainLabel(incLeg?.routeShort, incLeg?.trainCat)
                FlowRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    Text(
                        "${StationUtils.shortHubName(tn.stationName)}: $legTitle arrival delay",
                        style = MaterialTheme.typography.titleSmall,
                        modifier = Modifier.padding(end = 8.dp),
                    )
                    val walkStr = if (tn.walkMinBound != null && tn.walkMaxBound != null) {
                        "walk ${tn.walkMinBound}–${tn.walkMaxBound}m · "
                    } else ""
                    Text(
                        "${walkStr}max +${maxCatch}m buffer",
                        style = MaterialTheme.typography.bodySmall.tnum(),
                        color = cs.onSurfaceVariant,
                    )
                }

                if (tns.size > 1) {
                    Spacer(Modifier.height(6.dp))
                    FlowRow(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        tns.forEachIndexed { idx, node ->
                            val selected = idx == hi
                            FilterChip(
                                selected = selected,
                                onClick = { onSelectTransfer(idx) },
                                leadingIcon = if (selected) {
                                    { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(15.dp)) }
                                } else null,
                                label = {
                                    val cp = node.catchProb?.let { " ${PlannerDomain.pct(it)}" }.orEmpty()
                                    Text(
                                        "${StationUtils.shortHubName(node.stationName)}$cp",
                                        style = MaterialTheme.typography.labelMedium.tnum(),
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                },
                            )
                        }
                    }
                }

                if (delayCurve != null) {
                    Spacer(Modifier.height(6.dp))
                    val vbW = 360f
                    val vbH = 152f
                    val padX = 12f
                    val padTop = 28f
                    val padBot = 26f
                    val pw = vbW - padX * 2f
                    val ph = vbH - padTop - padBot
                    val baseY = padTop + ph

                    Canvas(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(168.dp)
                            .semantics {
                                contentDescription = "${tn.stationName} incoming arrival delay probability density curve. Max catch buffer +${maxCatch}m."
                            }
                            .pointerInput(delayCurve, hi) {
                                detectTapGestures { offset ->
                                    val sx = size.width / vbW
                                    val tapMin = ((offset.x / sx - padX) / pw) * delayCurve.maxX
                                    val zone = delayCurve.zones.firstOrNull { tapMin in it.startMin..it.endMin }
                                    if (zone != null) {
                                        val syncCase = if (zone.outcomeIdx == 0) "A" else "T${hi}F${zone.outcomeIdx - 1}"
                                        onSelectOutcome(zone.outcomeIdx, syncCase)
                                    }
                                }
                            },
                    ) {
                        val sx = size.width / vbW
                        val sy = size.height / vbH
                        fun xOf(m: Double): Float = (padX + (m.coerceIn(0.0, delayCurve.maxX.toDouble()) / delayCurve.maxX).toFloat() * pw) * sx
                        fun yOf(v: Double): Float = (baseY - v.coerceIn(0.0, 1.0).toFloat() * (ph - 8f)) * sy

                        val linePath = Path()
                        val areaPath = Path()
                        delayCurve.points.forEachIndexed { idx, pt ->
                            val px = xOf(pt.x)
                            val py = yOf(pt.y)
                            if (idx == 0) {
                                linePath.moveTo(px, py)
                                areaPath.moveTo(px, baseY * sy)
                                areaPath.lineTo(px, py)
                            } else {
                                linePath.lineTo(px, py)
                                areaPath.lineTo(px, py)
                            }
                        }
                        if (delayCurve.points.isNotEmpty()) {
                            areaPath.lineTo(xOf(delayCurve.points.last().x), baseY * sy)
                            areaPath.close()
                        }

                        // Zone background bands
                        for (z in delayCurve.zones) {
                            val zx1 = xOf(z.startMin)
                            val zx2 = xOf(z.endMin)
                            val clr = rtrColors.toneColor(z.tone, cs.primary, cs.onSurfaceVariant)
                            drawRect(
                                color = clr.copy(alpha = 0.06f),
                                topLeft = Offset(zx1, padTop * sy),
                                size = Size(max(0f, zx2 - zx1), ph * sy),
                            )
                        }

                        drawLine(
                            color = cs.outlineVariant.copy(alpha = 0.55f),
                            start = Offset(padX * sx, (padTop + ph * 0.5f) * sy),
                            end = Offset((vbW - padX) * sx, (padTop + ph * 0.5f) * sy),
                            strokeWidth = 0.8f * sy,
                            pathEffect = PathEffect.dashPathEffect(floatArrayOf(2f * sx, 3f * sx)),
                        )
                        drawLine(
                            color = cs.outlineVariant,
                            start = Offset(padX * sx, baseY * sy),
                            end = Offset((vbW - padX) * sx, baseY * sy),
                            strokeWidth = 1f * sy,
                        )

                        // Clipped PCHIP PDF zones
                        for (z in delayCurve.zones) {
                            val lit = activeOut == z.outcomeIdx
                            val zx1 = xOf(z.startMin)
                            val zx2 = xOf(z.endMin)
                            val clr = rtrColors.toneColor(z.tone, cs.primary, cs.onSurfaceVariant)
                            clipRect(left = zx1, top = (padTop - 4f) * sy, right = zx2, bottom = baseY * sy + 4f * sy) {
                                drawPath(areaPath, color = clr.copy(alpha = if (lit) 0.42f else 0.14f))
                                drawPath(
                                    linePath,
                                    color = clr.copy(alpha = if (lit) 1f else 0.55f),
                                    style = Stroke(width = (if (lit) 2.2f else 1.3f) * sy, join = StrokeJoin.Round),
                                )
                            }
                        }

                        // Walk uncertainty band around Buffer
                        val pufCut = if (maxCatch <= 0) 0.5 else maxCatch.toDouble()
                        val hasWalkBounds = tn.walkMinBound != null && tn.walkMaxBound != null
                        if (hasWalkBounds) {
                            val bandLo = max(0.0, maxCatch.toDouble() - (tn.walkMaxBound!! - tn.minTransferMin))
                            val bandHi = min(delayCurve.maxX.toDouble(), max(0.0, maxCatch.toDouble() + (tn.minTransferMin - tn.walkMinBound!!)))
                            if (bandHi - bandLo >= 0.4) {
                                val bx1 = xOf(bandLo)
                                val bx2 = xOf(bandHi)
                                drawRect(
                                    color = rtrColors.warn.copy(alpha = 0.16f),
                                    topLeft = Offset(bx1, (padTop - 2f) * sy),
                                    size = Size(max(1f, bx2 - bx1), (ph + 4f) * sy),
                                )
                            }
                        }

                        // Buffer cutoff line & label
                        val pufX = xOf(pufCut)
                        drawLine(
                            color = cs.onSurface,
                            start = Offset(pufX, 18f * sy),
                            end = Offset(pufX, (baseY + 2f) * sy),
                            strokeWidth = 1.6f * sy,
                            pathEffect = PathEffect.dashPathEffect(floatArrayOf(3f * sx, 3f * sx)),
                        )
                        val bufMeasure = textMeasurer.measure(
                            "Buffer +${maxCatch}m",
                            style = TextStyle(color = cs.onSurface, fontSize = 11.sp, fontWeight = FontWeight.Bold),
                        )
                        val bufLblX = (pufX - bufMeasure.size.width / 2f).coerceIn(padX * sx, size.width - padX * sx - bufMeasure.size.width)
                        drawText(bufMeasure, topLeft = Offset(bufLblX, 2f * sy))

                        // Live observed delay pin
                        if (liveObsDelay != null && liveObsDelay <= delayCurve.maxX) {
                            val lx = xOf(liveObsDelay)
                            val pinClr = if (liveObsDelay >= 10.0) rtrColors.bad else rtrColors.warn
                            drawLine(
                                color = pinClr,
                                start = Offset(lx, padTop * sy),
                                end = Offset(lx, (baseY + 2f) * sy),
                                strokeWidth = 1.3f * sy,
                                pathEffect = PathEffect.dashPathEffect(floatArrayOf(2f * sx, 2f * sx)),
                            )
                            drawCircle(color = pinClr, radius = 3.2f * sy, center = Offset(lx, baseY * sy))
                        }

                        // X-axis ticks
                        for (t in delayCurve.ticks) {
                            val tx = xOf(t.toDouble())
                            val m = textMeasurer.measure("${t}m", style = TextStyle(color = cs.onSurfaceVariant, fontSize = 10.5.sp))
                            val leftEdge = (tx - m.size.width / 2f).coerceIn(padX * sx, size.width - padX * sx - m.size.width)
                            drawLine(
                                color = cs.outlineVariant,
                                start = Offset(tx, baseY * sy),
                                end = Offset(tx, (baseY + 3f) * sy),
                                strokeWidth = 1f * sy,
                            )
                            drawText(m, topLeft = Offset(leftEdge, (baseY + 5f) * sy))
                        }
                    }

                    Spacer(Modifier.height(4.dp))
                    val activeOutcomeText = if (activeOut == 0) {
                        "Plan A catches ${TransitProductHelper.formatTrainLabel(itinerary.legs.getOrNull(hi + 1)?.routeShort)} if arrival delay ≤ +${maxCatch}m"
                    } else {
                        val fb = tn.fallbacks.getOrNull(activeOut - 1)
                        if (fb != null) {
                            val planSchedArr = if (itinerary.hasDelayedEarlierCatch == true) effArr else itinerary.scheduledArrMin.toDouble()
                            val cumCondList = if (tn.catchProb != null) {
                                PlannerDomain.cumulativeProbsByArrival(
                                    listOf(
                                        PlannerDomain.TimedProbability(
                                            arrMin = planSchedArr,
                                            prob = tn.catchProb,
                                            isPrimary = true,
                                        )
                                    ) + tn.fallbacks.map { f ->
                                        PlannerDomain.TimedProbability(
                                            arrMin = (f.scheduledFinalArrMin?.toDouble() ?: f.expectedFinalArrMin),
                                            prob = f.triggerProb,
                                        )
                                    }
                                )
                            } else emptyList()
                            val fbCum = cumCondList.getOrNull(activeOut)
                            val fbArr = fb.scheduledFinalArrMin?.toDouble() ?: fb.expectedFinalArrMin
                            val probDetail = if (fbCum != null && fb.triggerProb != null) {
                                "${PlannerDomain.fmtScenarioProb(fbCum)} by ${BerlinClock.fmtTime(fbArr)} · +${PlannerDomain.fmtScenarioProb(fb.triggerProb)}"
                            } else {
                                PlannerDomain.fmtScenarioProb(fb.triggerProb ?: fb.jointProb)
                            }
                            "Fallback $activeOut: ${PlannerDomain.formatFallbackTitle(fb)} ($probDetail)"
                        } else {
                            "Fallback scenario $activeOut"
                        }
                    }
                    Text(activeOutcomeText, style = MaterialTheme.typography.bodySmall.tnum(), color = cs.onSurfaceVariant)
                }
            }
        }
    }
}
