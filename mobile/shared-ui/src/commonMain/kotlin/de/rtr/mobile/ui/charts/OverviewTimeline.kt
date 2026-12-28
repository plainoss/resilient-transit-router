package de.rtr.mobile.ui.charts

import androidx.compose.animation.animateContentSize
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.layout.Placeable
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.hideFromAccessibility
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.MiniCascadeBranch
import de.rtr.mobile.domain.MiniCascadeModel
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RiskLevel
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.rtrTween
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

private data class LegEstIndicator(
    val text: String,
    val isCanceled: Boolean,
    val severe: Boolean,
    val agreed: Boolean,
)

private fun legEstIndicator(lg: LegInfo): LegEstIndicator? {
    if (lg.liveCanceled) {
        return LegEstIndicator(text = "CANCEL", isCanceled = true, severe = true, agreed = false)
    }
    val d = PlannerDomain.legEstArrDelay(lg)
    if (d >= 1) {
        val agreed = PlannerDomain.legDbAgrees(lg)
        return LegEstIndicator(
            text = if (agreed) "+$d" else "~+$d",
            isCanceled = false,
            severe = d >= 10,
            agreed = agreed,
        )
    }
    return null
}

private fun estTextUnits(text: String, fontSize: Float, fontScale: Float = 1f): Float {
    var units = 0f
    for (ch in text) {
        units += when {
            ch == ' ' -> 0.32f
            ch in 'A'..'Z' -> if (ch == 'I') 0.34f else if (ch == 'W' || ch == 'M') 0.86f else 0.66f
            ch in '0'..'9' -> 0.58f
            else -> 0.52f
        }
    }
    return units * fontSize * fontScale
}

private data class CompactInterval(
    val a: Double,
    val b: Double,
    var minW: Float,
    var w: Float = 0f,
    var x1: Float = 0f,
    var x2: Float = 0f,
)

private fun buildCompactTimeMapper(
    it: ResilientItinerary,
    showDelayShadows: Boolean,
    padX: Float,
    endCap: Float,
    whEnd: Double,
    fontScale: Float = 1f,
): Pair<(Double) -> Float, Boolean> {
    val legs = it.legs
    val effDep = PlannerDomain.itinEffDep(it)
    val effArr = PlannerDomain.itinEffArr(it)
    val maxOverrunEnd = legs.fold(effArr) { mx, lg ->
        val live = legEstIndicator(lg)
        val ov = if (showDelayShadows && live?.isCanceled != true) PlannerDomain.legShadowOverrun(lg) else 0
        max(mx, PlannerDomain.legEffArr(lg) + ov)
    }
    val baseEnd = max(effDep + 15.0, max(effArr, maxOverrunEnd))
    val planSpan = max(15.0, effArr - effDep)
    val tailExtra = max(0.0, whEnd - baseEnd)
    val cappedTail = min(tailExtra, max(18.0, planSpan * 0.25))
    val isTailWarped = tailExtra > cappedTail + 10.0
    val connEnd = baseEnd + cappedTail
    val plotW = max(100f, endCap - padX)

    val intervals = ArrayList<CompactInterval>()
    var cursor = effDep
    for (lg in legs) {
        val dep = max(cursor, PlannerDomain.legEffDep(lg))
        val arr = max(dep + 1.0, PlannerDomain.legEffArr(lg))
        if (dep > cursor) {
            intervals.add(CompactInterval(cursor, dep, minW = 5f))
        }
        val label = TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)
        val minLegW = min(64f, max(26f, estTextUnits(label, 10f, fontScale) + 8f))
        intervals.add(CompactInterval(dep, arr, minW = minLegW))
        cursor = arr
    }
    if (connEnd > cursor) {
        intervals.add(CompactInterval(cursor, connEnd, minW = 8f))
    }
    if (intervals.isEmpty()) {
        return { _: Double -> padX } to false
    }

    val totalDur = max(1.0, intervals.sumOf { it.b - it.a })
    val rawMinSum = intervals.sumOf { it.minW.toDouble() }.toFloat()
    val budget = plotW * 0.88f
    if (rawMinSum > budget) {
        val floors = intervals.map { if (it.minW >= 20f) 18f else min(it.minW, 3.5f) }
        val floorSum = floors.sum()
        if (floorSum <= budget) {
            val excessSum = max(1f, rawMinSum - floorSum)
            val excessScale = (budget - floorSum) / excessSum
            for (i in intervals.indices) {
                intervals[i].minW = floors[i] + (intervals[i].minW - floors[i]) * excessScale
            }
        } else {
            val scale = budget / max(1f, floorSum)
            for (i in intervals.indices) {
                intervals[i].minW = floors[i] * scale
            }
        }
    }

    for (iv in intervals) {
        iv.w = (((iv.b - iv.a) / totalDur) * plotW).toFloat()
    }
    repeat(4) {
        var deficit = 0f
        var surplus = 0f
        for (iv in intervals) {
            if (iv.w < iv.minW) {
                deficit += iv.minW - iv.w
                iv.w = iv.minW
            } else {
                surplus += iv.w - iv.minW
            }
        }
        if (deficit > 0.01f && surplus > 0.01f) {
            val takeRatio = min(1f, deficit / surplus)
            for (iv in intervals) {
                if (iv.w > iv.minW) {
                    iv.w -= (iv.w - iv.minW) * takeRatio
                }
            }
        }
    }

    var xCursor = padX
    for (iv in intervals) {
        iv.x1 = xCursor
        iv.x2 = xCursor + iv.w
        xCursor = iv.x2
    }

    val xFn: (Double) -> Float = { m ->
        if (m <= intervals.first().a) {
            padX
        } else {
            var res = endCap
            for (iv in intervals) {
                if (m <= iv.b) {
                    val frac = ((m - iv.a) / max(0.001, iv.b - iv.a)).toFloat()
                    res = min(endCap, iv.x1 + frac * (iv.x2 - iv.x1))
                    break
                }
            }
            res
        }
    }
    return xFn to isTailWarped
}

@Composable
fun OverviewTimeline(
    itinerary: ResilientItinerary,
    showDelayShadows: Boolean,
    modifier: Modifier = Modifier,
    warpMaskColor: Color? = null,
    fbExpanded: Boolean = false,
    onToggleFb: (() -> Unit)? = null,
    fbTrainCat: String? = null,
    fbTrainCats: List<String> = emptyList(),
    miniCascade: MiniCascadeModel? = null,
    onOpenBranch: ((String) -> Unit)? = null,
    bestTradeoffId: String? = null,
    bestInWinId: String? = null,
    isPast: Boolean = false,
    loading: Boolean = false,
) {
    val isCanceled = PlannerDomain.isItineraryCanceled(itinerary)
    val resolvedModel = remember(itinerary, miniCascade, isCanceled) {
        if (miniCascade != null) {
            miniCascade
        } else if (!isCanceled && itinerary.legs.isNotEmpty()) {
            val fb = PlannerDomain.topFallbackOf(itinerary)
            if (fb != null) PlannerDomain.buildMiniCascadeBranches(itinerary, emptyList(), fb) else null
        } else {
            null
        }
    }
    if (resolvedModel != null && itinerary.legs.isNotEmpty()) {
        MiniCascadeTimeline(
            itinerary = itinerary,
            model = resolvedModel,
            showDelayShadows = showDelayShadows,
            fbExpanded = fbExpanded,
            onToggleFb = onToggleFb,
            onOpenBranch = onOpenBranch,
            bestTradeoffId = bestTradeoffId,
            bestInWinId = bestInWinId,
            isPast = isPast,
            loading = loading,
            modifier = modifier,
        )
        return
    }

    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val textMeasurer = rememberTextMeasurer()
    val fontScale = max(1f, LocalDensity.current.fontScale)

    val effDep = PlannerDomain.itinEffDep(itinerary)
    val effArr = PlannerDomain.itinEffArr(itinerary)
    val whEnd = 0.0

    val a11yDesc = remember(itinerary.id, itinerary.legs) {
        val legSummary = itinerary.legs.joinToString(", ") { lg ->
            val lbl = TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)
            val d = PlannerDomain.legEstArrDelay(lg)
            if (lg.liveCanceled) "$lbl canceled" else if (d > 0) "$lbl +${d}m" else lbl
        }
        "Timeline: $legSummary."
    }

    val vbW = 344f
    val endCap = 340f
    val (xFn, isTailWarped) = remember(itinerary, showDelayShadows, fontScale) {
        buildCompactTimeMapper(itinerary, showDelayShadows, 2f, endCap, whEnd, fontScale)
    }

    data class LegGeom(
        val lg: LegInfo,
        val label: String,
        val compactRoute: String,
        val x1: Float,
        val x2: Float,
        val drawW: Float,
        val live: LegEstIndicator?,
        val dotW: Float,
        val badgeBoxW: Float,
        val badgeW: Float,
        val routeW: Float,
        val canFitInline: Boolean,
        var liveInline: Boolean = false,
        var liveAbove: Boolean = false,
        var aboveBadgeX: Float = 0f,
    )

    val legGeoms = remember(itinerary, xFn, fontScale) {
        val legs = itinerary.legs
        val list = legs.mapIndexed { i, lg ->
            val x1 = xFn(PlannerDomain.legEffDep(lg))
            val x2 = xFn(PlannerDomain.legEffArr(lg))
            val rawW = x2 - x1
            val nextStart = if (i < legs.lastIndex) xFn(PlannerDomain.legEffDep(legs[i + 1])) - 1.5f else vbW
            val maxAvail = if (i < legs.lastIndex) max(10f, nextStart - x1) else vbW - x1
            val label = TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)
            val compactRoute = label.replace(Regex("""\s+"""), "")
            val drawW = max(min(22f, maxAvail), min(rawW, maxAvail))
            val live = legEstIndicator(lg)
            val dotW = if (live?.agreed == true) 8f else 0f
            val badgeBoxW = if (live != null) max(24f * fontScale, live.text.length * 6f * fontScale + 8f) else 0f
            val badgeW = badgeBoxW + dotW
            val routeW = estTextUnits(label, 11.5f, fontScale)
            val canFitInline = live != null && drawW >= routeW + badgeW + 11f
            val idealAboveX = max(2f, min(vbW - badgeW - 2f, x1 + drawW / 2f - badgeW / 2f))
            LegGeom(
                lg = lg,
                label = label,
                compactRoute = compactRoute,
                x1 = x1,
                x2 = x2,
                drawW = drawW,
                live = live,
                dotW = dotW,
                badgeBoxW = badgeBoxW,
                badgeW = badgeW,
                routeW = routeW,
                canFitInline = canFitInline,
                aboveBadgeX = idealAboveX,
            )
        }
        val anyAboveNeeded = list.any { it.live != null && !it.canFitInline }
        for (g in list) {
            g.liveInline = g.live != null && !anyAboveNeeded
            g.liveAbove = g.live != null && anyAboveNeeded
        }
        list
    }

    val anyTinyAbove = legGeoms.any { g ->
        val fitsLarge = g.drawW >= g.routeW + 7f
        val fitsSmall = !fitsLarge && g.drawW >= estTextUnits(g.label, 10f, fontScale) + 5f
        val fitsTiny = !fitsLarge && !fitsSmall && g.drawW >= estTextUnits(g.compactRoute, 8.5f, fontScale) + 3f
        !fitsLarge && !fitsSmall && !fitsTiny && !g.liveAbove
    }
    val anyAboveBadge = legGeoms.any { it.liveAbove } || anyTinyAbove

    // De-overlap above items
    val tinyAboveX = remember(legGeoms, fontScale) {
        data class AboveItem(val idx: Int, var left: Float, val w: Float, val isLiveAbove: Boolean)
        val items = ArrayList<AboveItem>()
        legGeoms.forEachIndexed { idx, g ->
            if (g.liveAbove) {
                items.add(AboveItem(idx, g.aboveBadgeX, g.badgeW, true))
            } else {
                val fitsLarge = g.drawW >= g.routeW + 7f
                val fitsSmall = !fitsLarge && g.drawW >= estTextUnits(g.label, 10f, fontScale) + 5f
                val fitsTiny = !fitsLarge && !fitsSmall && g.drawW >= estTextUnits(g.compactRoute, 8.5f, fontScale) + 3f
                if (!fitsLarge && !fitsSmall && !fitsTiny) {
                    val tw = estTextUnits(g.compactRoute, 9.5f, fontScale) + 4f
                    val left = max(2f, min(vbW - tw - 2f, g.x1 + g.drawW / 2f - tw / 2f))
                    items.add(AboveItem(idx, left, tw, false))
                }
            }
        }
        val gap = 3f
        for (k in 1 until items.size) {
            val minLeft = items[k - 1].left + items[k - 1].w + gap
            if (items[k].left < minLeft) items[k].left = minLeft
        }
        if (items.isNotEmpty()) {
            val last = items.last()
            val overflow = last.left + last.w - (vbW - 2f)
            if (overflow > 0f) {
                last.left = max(2f, last.left - overflow)
                for (k in items.size - 2 downTo 0) {
                    val maxLeft = items[k + 1].left - items[k].w - gap
                    if (items[k].left > maxLeft) items[k].left = max(2f, maxLeft)
                }
            }
        }
        val tinyMap = HashMap<Int, Float>()
        for (item in items) {
            if (item.isLiveAbove) {
                legGeoms[item.idx].aboveBadgeX = item.left
            } else {
                tinyMap[item.idx] = item.left + item.w / 2f
            }
        }
        tinyMap
    }

    var lane0End = Float.NEGATIVE_INFINITY
    var lane1End = Float.NEGATIVE_INFINITY
    val overrunMeta = legGeoms.map { g ->
        val overrun = if (showDelayShadows && g.live?.isCanceled != true) PlannerDomain.legShadowOverrun(g.lg) else 0
        if (overrun < 2) {
            Triple(0, 0f, 0)
        } else {
            val pillEnd = g.x1 + g.drawW
            val rawSx2 = xFn(PlannerDomain.legEffArr(g.lg) + overrun)
            val sx2 = min(endCap, pillEnd + max(0f, rawSx2 - g.x2))
            val barW = max(4f, sx2 - pillEnd)
            val barEnd = pillEnd + barW
            val lane = when {
                pillEnd >= lane0End + 1.5f -> { lane0End = barEnd; 0 }
                pillEnd >= lane1End + 1.5f -> { lane1End = barEnd; 1 }
                lane0End <= lane1End -> { lane0End = barEnd; 0 }
                else -> { lane1End = barEnd; 1 }
            }
            Triple(overrun, barW, lane)
        }
    }
    val hasAnyOverrun = overrunMeta.any { it.first >= 2 }
    val hasSecondLane = overrunMeta.any { it.first >= 2 && it.third == 1 }
    val barY = if (anyAboveBadge) 18f else 3f
    val barH = 26f
    val svgH = barY + barH + if (hasSecondLane) 13.5f else if (hasAnyOverrun) 9f else 4f

    Column(
        modifier = modifier
            .fillMaxWidth()
            .semantics(mergeDescendants = true) { contentDescription = a11yDesc },
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(svgH.dp),
        ) {
            val sxScale = size.width / vbW
            val syScale = size.height / svgH
            fun px(x: Float) = x * sxScale
            fun py(y: Float) = y * syScale

            // Transfer dashed connectors
            itinerary.transferNodes.forEachIndexed { i, tn ->
                val g0 = legGeoms.getOrNull(i) ?: return@forEachIndexed
                val g1 = legGeoms.getOrNull(i + 1) ?: return@forEachIndexed
                val a = g0.x1 + g0.drawW
                val b = g1.x1
                if (b - a >= 1f) {
                    val risk = PlannerDomain.transferRiskAssessment(itinerary, tn, i)
                    val clr = when (risk.level) {
                        RiskLevel.BAD -> rtrColors.bad
                        RiskLevel.MID -> rtrColors.warn
                        else -> cs.onSurfaceVariant
                    }
                    val sw = if (risk.level == RiskLevel.BAD) 2.4f else 1.6f
                    drawLine(
                        color = clr,
                        start = Offset(px(a), py(barY + barH / 2f)),
                        end = Offset(px(b), py(barY + barH / 2f)),
                        strokeWidth = sw * syScale,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(3f * sxScale, 2f * sxScale)),
                    )
                }
            }

            // Leg pills + delay badges + overrun bars
            legGeoms.forEachIndexed { i, g ->
                val prod = TransitProductHelper.classifyTransitProduct(g.label, g.lg.trainCat)
                val clr = rtrColors.productColors(prod)
                val (overrun, barW, lane) = overrunMeta[i]
                val shClr = if (overrun >= 12) rtrColors.bad else rtrColors.warn
                val fitsLarge = g.drawW >= g.routeW + 7f
                val fitsSmall = !fitsLarge && g.drawW >= estTextUnits(g.label, 10f, fontScale) + 5f
                val fitsTiny = !fitsLarge && !fitsSmall && g.drawW >= estTextUnits(g.compactRoute, 8.5f, fontScale) + 3f
                val fitsMicro = !fitsLarge && !fitsSmall && !fitsTiny && g.liveAbove && g.drawW >= estTextUnits(g.compactRoute, 7.5f, fontScale) + 1f

                val badgeFill = when {
                    g.live?.severe == true -> rtrColors.badContainer
                    g.live?.agreed == true -> rtrColors.goodContainer
                    else -> rtrColors.warnContainer
                }
                val badgeFg = when {
                    g.live?.severe == true -> rtrColors.onBadContainer
                    g.live?.agreed == true -> rtrColors.onGoodContainer
                    else -> rtrColors.onWarnContainer
                }

                // Pill background
                drawRoundRect(
                    color = clr.bg.copy(alpha = if (g.live?.isCanceled == true) 0.85f else 1f),
                    topLeft = Offset(px(g.x1), py(barY)),
                    size = Size(px(g.drawW), py(barH)),
                    cornerRadius = CornerRadius(px(7f), py(7f)),
                )
                if (g.live?.isCanceled == true || g.lg.isDelayedEarlierCatch == true) {
                    val strokeClr = if (g.live?.isCanceled == true) rtrColors.bad else rtrColors.warn
                    drawRoundRect(
                        color = strokeClr,
                        topLeft = Offset(px(g.x1), py(barY)),
                        size = Size(px(g.drawW), py(barH)),
                        cornerRadius = CornerRadius(px(7f), py(7f)),
                        style = Stroke(
                            width = 1.6f * syScale,
                            pathEffect = PathEffect.dashPathEffect(floatArrayOf(3f * sxScale, 2f * sxScale)),
                        ),
                    )
                }

                val pillEnd = g.x1 + g.drawW
                if (g.liveInline && g.live != null) {
                    val inlineGap = 4f
                    val inlineTotalW = g.routeW + inlineGap + g.badgeW
                    val inlineStartX = g.x1 + (g.drawW - inlineTotalW) / 2f
                    val inlineBadgeX = inlineStartX + g.routeW + inlineGap
                    val routeStyle = TextStyle(
                        color = clr.fg,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Bold,
                    )
                    val measuredRoute = textMeasurer.measure(g.label, style = routeStyle)
                    drawText(
                        textLayoutResult = measuredRoute,
                        topLeft = Offset(
                            px(inlineStartX + g.routeW / 2f) - measuredRoute.size.width / 2f,
                            py(barY + barH / 2f) - measuredRoute.size.height / 2f,
                        ),
                    )
                    if (g.live.agreed) {
                        drawCircle(
                            color = rtrColors.good,
                            radius = 3.2f * syScale,
                            center = Offset(px(inlineBadgeX + 3.5f), py(barY + 13f)),
                        )
                    }
                    drawRoundRect(
                        color = badgeFill,
                        topLeft = Offset(px(inlineBadgeX + g.dotW), py(barY + 5f)),
                        size = Size(px(g.badgeBoxW), py(16f)),
                        cornerRadius = CornerRadius(px(4f), py(4f)),
                    )
                    val badgeStyle = TextStyle(color = badgeFg, fontSize = 10.sp, fontWeight = FontWeight.Bold)
                    val measuredBadge = textMeasurer.measure(g.live.text, style = badgeStyle)
                    drawText(
                        textLayoutResult = measuredBadge,
                        topLeft = Offset(
                            px(inlineBadgeX + g.dotW + g.badgeBoxW / 2f) - measuredBadge.size.width / 2f,
                            py(barY + 13f) - measuredBadge.size.height / 2f,
                        ),
                    )
                } else {
                    if (fitsLarge || fitsSmall || fitsTiny || fitsMicro) {
                        val fs = when {
                            fitsLarge -> 11.5f
                            fitsSmall -> 10f
                            fitsTiny -> 8.5f
                            else -> 7.5f
                        }
                        val txt = if (fitsTiny || fitsMicro) g.compactRoute else g.label
                        val style = TextStyle(color = clr.fg, fontSize = fs.sp, fontWeight = FontWeight.Bold)
                        val m = textMeasurer.measure(txt, style = style)
                        drawText(
                            textLayoutResult = m,
                            topLeft = Offset(
                                px(g.x1 + g.drawW / 2f) - m.size.width / 2f,
                                py(barY + barH / 2f) - m.size.height / 2f,
                            ),
                        )
                    } else if (!g.liveAbove) {
                        val cx = tinyAboveX[i] ?: max(12f, min(vbW - 12f, g.x1 + g.drawW / 2f))
                        val style = TextStyle(color = cs.onSurfaceVariant, fontSize = 9.5.sp, fontWeight = FontWeight.SemiBold)
                        val m = textMeasurer.measure(g.compactRoute, style = style)
                        drawText(
                            textLayoutResult = m,
                            topLeft = Offset(px(cx) - m.size.width / 2f, py(2f)),
                        )
                    }

                    if (g.liveAbove && g.live != null) {
                        val legCenterX = g.x1 + g.drawW / 2f
                        val badgeCenterX = g.aboveBadgeX + g.badgeW / 2f
                        if (abs(badgeCenterX - legCenterX) >= 6f) {
                            drawLine(
                                color = badgeFill,
                                start = Offset(px(legCenterX), py(barY)),
                                end = Offset(
                                    px(max(g.aboveBadgeX + g.dotW + 4f, min(g.aboveBadgeX + g.badgeW - 4f, legCenterX))),
                                    py(16f),
                                ),
                                strokeWidth = 1.4f * syScale,
                            )
                        }
                        if (g.live.agreed) {
                            drawCircle(
                                color = rtrColors.good,
                                radius = 3f * syScale,
                                center = Offset(px(g.aboveBadgeX + 3f), py(8.5f)),
                            )
                        }
                        drawRoundRect(
                            color = badgeFill,
                            topLeft = Offset(px(g.aboveBadgeX + g.dotW), py(1f)),
                            size = Size(px(g.badgeBoxW), py(15f)),
                            cornerRadius = CornerRadius(px(4f), py(4f)),
                        )
                        val bStyle = TextStyle(color = badgeFg, fontSize = 10.sp, fontWeight = FontWeight.Bold)
                        val m = textMeasurer.measure(g.live.text, style = bStyle)
                        drawText(
                            textLayoutResult = m,
                            topLeft = Offset(
                                px(g.aboveBadgeX + g.dotW + g.badgeBoxW / 2f) - m.size.width / 2f,
                                py(8.5f) - m.size.height / 2f,
                            ),
                        )
                    }
                }

                if (overrun >= 2) {
                    drawRoundRect(
                        color = shClr.copy(alpha = if (overrun >= 12) 0.92f else 0.70f),
                        topLeft = Offset(px(pillEnd), py(barY + barH + 2.4f + lane * 4.5f)),
                        size = Size(px(barW), py(3.2f)),
                        cornerRadius = CornerRadius(px(1.6f), py(1.6f)),
                    )
                }
            }
        }
    }
}

@Composable
private fun MiniProductPill(
    label: String,
    trainCat: String,
    modifier: Modifier = Modifier,
    compact: Boolean = false,
    dashedBorderColor: Color? = null,
    textStyle: TextStyle? = null,
) {
    val rtrColors = LocalRtrColors.current
    val prod = TransitProductHelper.classifyTransitProduct(label, trainCat)
    val clr = rtrColors.productColors(prod)
    val shape = RoundedCornerShape(6.dp)
    val resolvedStyle = textStyle ?: MaterialTheme.typography.labelSmall.tnum().copy(
        fontSize = if (compact) 9.5.sp else 11.sp,
        lineHeight = if (compact) 12.sp else 13.5.sp,
        fontWeight = FontWeight.Bold,
    )
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .background(color = clr.bg, shape = shape)
            .then(
                if (dashedBorderColor != null) {
                    Modifier.drawBehind {
                        drawRoundRect(
                            color = dashedBorderColor,
                            cornerRadius = CornerRadius(6.dp.toPx(), 6.dp.toPx()),
                            style = Stroke(
                                width = 1.4.dp.toPx(),
                                pathEffect = PathEffect.dashPathEffect(floatArrayOf(3.dp.toPx(), 2.dp.toPx())),
                            ),
                        )
                    }
                } else {
                    Modifier
                }
            ),
    ) {
        Text(
            text = label,
            style = resolvedStyle,
            color = clr.fg,
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = if (compact) 4.dp else 6.dp, vertical = 2.5.dp),
        )
    }
}

@Composable
private fun FallbackLegsRow(
    waitText: String,
    visibleItems: List<Pair<String, String>>,
    hiddenCount: Int,
    compactPills: Boolean,
    waitStyle: TextStyle,
    pillStyle: TextStyle,
    badgeStyle: TextStyle,
    modifier: Modifier = Modifier,
    leadingTag: String = "",
    sharedPrefixItems: List<Pair<String, String>> = emptyList(),
    trailingText: String = "",
    trailingStyle: TextStyle = waitStyle,
    trailingColor: Color? = null,
) {
    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val density = LocalDensity.current
    val tagGapPx = with(density) { 4.dp.roundToPx() }
    val waitGapPx = with(density) { 4.dp.roundToPx() }
    val dashPx = with(density) { 8.dp.roundToPx() }
    val badgeGapPx = with(density) { 4.dp.roundToPx() }
    val trailingGapPx = with(density) { 5.dp.roundToPx() }
    val minPillReservePx = with(density) { 36.dp.roundToPx() }
    val hasTag = leadingTag.isNotEmpty()
    val prefixCount = sharedPrefixItems.size
    val hasWait = waitText.isNotEmpty()
    val visibleCount = visibleItems.size
    val showBadge = hiddenCount > 0
    val hasTrailing = trailingText.isNotEmpty()
    val connectorColor = cs.outline

    val layoutGeom = remember(prefixCount, visibleCount, hasWait) {
        object {
            var connectors: List<Pair<Float, Float>> = emptyList()
            var midY: Float = 0f
        }
    }

    Layout(
        modifier = modifier.drawBehind {
            val conns = layoutGeom.connectors
            if (conns.isEmpty()) return@drawBehind
            val dashEffect = PathEffect.dashPathEffect(floatArrayOf(3.dp.toPx(), 2.dp.toPx()))
            val sw = 1.5.dp.toPx()
            for ((x1, x2) in conns) {
                if (x2 - x1 >= 2f) {
                    drawLine(
                        color = connectorColor,
                        start = Offset(x1, layoutGeom.midY),
                        end = Offset(x2, layoutGeom.midY),
                        strokeWidth = sw,
                        pathEffect = dashEffect,
                    )
                }
            }
        },
        content = {
            if (hasTag) {
                Text(
                    text = leadingTag,
                    style = badgeStyle.copy(fontWeight = FontWeight.Bold),
                    color = cs.onSurfaceVariant,
                    maxLines = 1,
                    softWrap = false,
                )
            }
            sharedPrefixItems.forEach { (label, trainCat) ->
                MiniProductPill(
                    label = label,
                    trainCat = trainCat,
                    compact = compactPills,
                    textStyle = pillStyle,
                )
            }
            if (hasWait) {
                Text(
                    text = waitText,
                    style = waitStyle,
                    color = cs.onSurfaceVariant,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            visibleItems.forEach { (label, trainCat) ->
                MiniProductPill(
                    label = label,
                    trainCat = trainCat,
                    compact = compactPills,
                    textStyle = pillStyle,
                )
            }
            if (showBadge) {
                Box(
                    modifier = Modifier.background(
                        color = rtrColors.cardHighestSurface,
                        shape = RoundedCornerShape(5.dp),
                    ),
                ) {
                    Text(
                        text = "+$hiddenCount",
                        style = badgeStyle,
                        color = cs.onSurfaceVariant,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 4.dp, vertical = 1.5.dp),
                    )
                }
            }
            if (hasTrailing) {
                Text(
                    text = trailingText,
                    style = trailingStyle,
                    color = trailingColor ?: cs.onSurface,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        },
    ) { measurables, constraints ->
        val maxW = constraints.maxWidth.coerceAtLeast(1)
        val tagIdx = if (hasTag) 0 else -1
        val prefixStart = if (hasTag) 1 else 0
        val waitIdx = if (hasWait) prefixStart + prefixCount else -1
        val pillStart = prefixStart + prefixCount + (if (hasWait) 1 else 0)
        val badgeIdx = if (showBadge) pillStart + visibleCount else -1
        val trailingIdx = if (hasTrailing) (if (showBadge) badgeIdx + 1 else pillStart + visibleCount) else -1

        val firstPillReserve = if (visibleCount > 0) {
            min(
                measurables[pillStart].maxIntrinsicWidth(Constraints.Infinity).coerceAtLeast(1),
                minPillReservePx,
            ).coerceAtMost((maxW * 0.45f).roundToInt().coerceAtLeast(1))
        } else 0

        val tagP = if (hasTag) measurables[tagIdx].measure(Constraints(0, (maxW - firstPillReserve).coerceAtLeast(1))) else null
        val tagPart = if (tagP != null) tagP.width + tagGapPx else 0

        val trailingMaxW = (maxW - tagPart - firstPillReserve - if (hasTrailing) trailingGapPx else 0).coerceAtLeast(1)
        val trailingP = if (hasTrailing) measurables[trailingIdx].measure(Constraints(0, trailingMaxW)) else null
        val trailingPart = if (trailingP != null) trailingGapPx + trailingP.width else 0

        val badgeMaxW = (maxW - tagPart - trailingPart - firstPillReserve - if (showBadge) badgeGapPx else 0).coerceAtLeast(1)
        val badgeP = if (showBadge) measurables[badgeIdx].measure(Constraints(0, badgeMaxW)) else null
        val badgePart = if (badgeP != null) badgeGapPx + badgeP.width else 0

        val prefixPs = ArrayList<Placeable>(prefixCount)
        var prefixUsedW = 0
        if (prefixCount > 0) {
            val prefixBudget = (maxW - tagPart - trailingPart - badgePart - firstPillReserve - (if (hasWait) waitGapPx else dashPx))
                .coerceAtLeast(prefixCount)
            val pNatWs = IntArray(prefixCount) { i ->
                measurables[prefixStart + i].maxIntrinsicWidth(Constraints.Infinity).coerceAtLeast(1)
            }
            val pGapTotal = max(0, prefixCount - 1) * dashPx
            val pAvail = (prefixBudget - pGapTotal).coerceAtLeast(prefixCount)
            val pSum = pNatWs.sum().coerceAtLeast(1)
            for (i in 0 until prefixCount) {
                val cap = if (pSum <= pAvail) pNatWs[i] else max(1, (pNatWs[i].toLong() * pAvail / pSum).toInt())
                val p = measurables[prefixStart + i].measure(Constraints(0, cap))
                prefixPs.add(p)
                prefixUsedW += p.width
            }
            prefixUsedW += pGapTotal + if (hasWait) waitGapPx else dashPx
        }

        val waitMaxW = (maxW - tagPart - prefixUsedW - trailingPart - badgePart - firstPillReserve - if (hasWait) waitGapPx else 0).coerceAtLeast(1)
        val waitP = if (hasWait) {
            measurables[waitIdx].measure(Constraints(0, waitMaxW))
        } else {
            null
        }
        val waitPart = if (waitP != null) waitP.width + waitGapPx else 0
        val availForPills = (maxW - tagPart - prefixUsedW - waitPart - badgePart - trailingPart - max(0, visibleCount - 1) * dashPx)
            .coerceAtLeast(visibleCount)

        val pillPs = ArrayList<Placeable>(visibleCount)
        if (visibleCount == 1) {
            pillPs.add(measurables[pillStart].measure(Constraints(0, availForPills)))
        } else {
            val pillNatWs = IntArray(visibleCount) { i ->
                measurables[pillStart + i].maxIntrinsicWidth(Constraints.Infinity).coerceAtLeast(1)
            }
            val natSum = pillNatWs.sum()
            if (natSum <= availForPills) {
                for (i in 0 until visibleCount) {
                    pillPs.add(measurables[pillStart + i].measure(Constraints(0, availForPills)))
                }
            } else {
                val caps = IntArray(visibleCount) { pillNatWs[it] }
                var remaining = availForPills
                val active = BooleanArray(visibleCount) { true }
                while (true) {
                    val activeIdxs = (0 until visibleCount).filter { active[it] }
                    if (activeIdxs.isEmpty()) break
                    val fairShare = max(1, remaining / activeIdxs.size)
                    var lockedAny = false
                    for (idx in activeIdxs) {
                        if (pillNatWs[idx] <= fairShare) {
                            caps[idx] = pillNatWs[idx]
                            remaining = (remaining - pillNatWs[idx]).coerceAtLeast(0)
                            active[idx] = false
                            lockedAny = true
                        }
                    }
                    if (!lockedAny) {
                        val activeNatSum = max(1, activeIdxs.sumOf { pillNatWs[it] })
                        var used = 0
                        activeIdxs.forEachIndexed { pos, idx ->
                            val share = if (pos == activeIdxs.lastIndex) {
                                (remaining - used).coerceAtLeast(1)
                            } else {
                                max(1, (pillNatWs[idx].toLong() * remaining / activeNatSum).toInt())
                            }
                            caps[idx] = share
                            used += share
                        }
                        break
                    }
                }
                for (i in 0 until visibleCount) {
                    pillPs.add(measurables[pillStart + i].measure(Constraints(0, max(1, caps[i]))))
                }
            }
        }

        val rowH = maxOf(
            tagP?.height ?: 0,
            prefixPs.maxOfOrNull { it.height } ?: 0,
            waitP?.height ?: 0,
            pillPs.maxOfOrNull { it.height } ?: 0,
            badgeP?.height ?: 0,
            trailingP?.height ?: 0,
        )
        var cursor = 0
        val newConnectors = ArrayList<Pair<Float, Float>>(max(0, prefixCount + visibleCount - 1))
        val tagX = 0
        if (tagP != null) {
            cursor += tagP.width + tagGapPx
        }
        val prefixXs = IntArray(prefixCount)
        for (i in 0 until prefixCount) {
            prefixXs[i] = cursor
            cursor += prefixPs[i].width
            if (i < prefixCount - 1) {
                newConnectors.add(cursor.toFloat() to (cursor + dashPx).toFloat())
                cursor += dashPx
            }
        }
        if (prefixCount > 0) {
            if (waitP != null) {
                cursor += waitGapPx
            } else {
                newConnectors.add(cursor.toFloat() to (cursor + dashPx).toFloat())
                cursor += dashPx
            }
        }
        val waitX = cursor
        if (waitP != null) {
            cursor += waitP.width + waitGapPx
        }
        val pillXs = IntArray(visibleCount)
        for (i in 0 until visibleCount) {
            pillXs[i] = cursor
            cursor += pillPs[i].width
            if (i < visibleCount - 1) {
                newConnectors.add(cursor.toFloat() to (cursor + dashPx).toFloat())
                cursor += dashPx
            }
        }
        val badgeX = if (badgeP != null) {
            val bx = cursor + badgeGapPx
            cursor = bx + badgeP.width
            bx
        } else 0
        val trailingX = if (trailingP != null) {
            val tx = cursor + trailingGapPx
            cursor = tx + trailingP.width
            tx
        } else 0
        layoutGeom.connectors = newConnectors
        layoutGeom.midY = rowH / 2f

        val totalW = cursor.coerceAtMost(maxW)
        layout(totalW, rowH) {
            tagP?.placeRelative(tagX, (rowH - tagP.height) / 2)
            for (i in 0 until prefixCount) {
                prefixPs[i].placeRelative(prefixXs[i], (rowH - prefixPs[i].height) / 2)
            }
            waitP?.placeRelative(waitX, (rowH - waitP.height) / 2)
            for (i in 0 until visibleCount) {
                pillPs[i].placeRelative(pillXs[i], (rowH - pillPs[i].height) / 2)
            }
            badgeP?.placeRelative(badgeX, (rowH - badgeP.height) / 2)
            trailingP?.placeRelative(trailingX, (rowH - trailingP.height) / 2)
        }
    }
}

private fun buildStaticFallbackSubline(
    primary: ResilientItinerary,
    branch: MiniCascadeBranch,
): String {
    val fb = branch.fallbackOption ?: return ""
    val effDep = PlannerDomain.itinEffDep(primary)
    val durText = BerlinClock.fmtDur(max(1, (branch.arrMin - effDep).roundToInt()))
    val fbExpArr = fb.expectedFinalArrMin.roundToInt()
    val showExp = abs(fbExpArr - branch.arrMin) >= 2
    val splitTn = primary.transferNodes.getOrNull(branch.splitIdx)
    val hubNote = splitTn?.let { tn ->
        val hub = StationUtils.shortHubName(tn.stationName)
        if (branch.stayOnBoard) {
            "stay at $hub"
        } else {
            val walk = fb.walkMin ?: tn.minTransferMin
            if (walk > 0) "$hub ${walk}m walk" else hub
        }
    }.orEmpty()
    val parts = ArrayList<String>(3)
    parts.add(durText)
    if (showExp) parts.add("exp ~${BerlinClock.fmtTime(fbExpArr)}")
    if (hubNote.isNotEmpty()) parts.add(hubNote)
    return parts.joinToString(" · ")
}

private data class MiniGapMeta(
    val buf: Int,
    val showLabel: Boolean,
    val label: String,
    val color: Color,
    val labelColor: Color,
    val isBad: Boolean,
)

@Composable
private fun MiniCascadeTimeline(
    itinerary: ResilientItinerary,
    model: MiniCascadeModel,
    showDelayShadows: Boolean,
    fbExpanded: Boolean,
    onToggleFb: (() -> Unit)?,
    onOpenBranch: ((String) -> Unit)?,
    bestTradeoffId: String?,
    bestInWinId: String?,
    isPast: Boolean,
    loading: Boolean,
    modifier: Modifier = Modifier,
) {
    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val density = LocalDensity.current

    val legs = itinerary.legs
    val tns = itinerary.transferNodes
    val okProb = model.okProb
    val isInteractive = onToggleFb != null
    val displayBranches = remember(model, fbExpanded) {
        if (fbExpanded) {
            model.branches.withIndex().sortedWith(
                compareBy<IndexedValue<MiniCascadeBranch>>(
                    { if (it.value.isDifferentFirstTrain || it.value.splitIdx < 0) 1 else 0 },
                    { it.index },
                )
            ).map { it.value }
        } else {
            listOf(model.branches[model.collapsedBranchIndex.coerceIn(0, model.branches.lastIndex)])
        }
    }
    val hasAnyTrunkBranch = remember(displayBranches) {
        displayBranches.any { !it.isDifferentFirstTrain && it.splitIdx >= 0 }
    }
    val extraBranchCount = model.extraBranchCount
    val trunkSplitIdx = model.trunkSplitIdx

    val okPctTxt = when {
        itinerary.transfers == 0 -> "Direct"
        okProb != null -> PlannerDomain.pct(okProb)
        else -> "—"
    }

    val legA11y = remember(itinerary.id, legs, okPctTxt) {
        val chain = legs.joinToString(", ") { lg ->
            val lbl = TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)
            val d = PlannerDomain.legEstArrDelay(lg)
            if (d > 0) "$lbl +${d}m" else lbl
        }
        "Plan A: $chain, $okPctTxt on plan."
    }

    val boxBg = if (rtrColors.isDark) cs.background else rtrColors.cardAltSurface
    val boxBorder = when {
        fbExpanded -> cs.outline
        rtrColors.isDark -> rtrColors.cardHighestSurface
        else -> rtrColors.cardBorder.copy(alpha = 0.7f)
    }
    val elbowColor = when {
        model.isHotRisk -> rtrColors.bad.copy(alpha = 0.85f)
        fbExpanded -> cs.primary
        else -> cs.outline
    }

    val legDurations = remember(legs) {
        legs.map { lg -> max(1.0, PlannerDomain.legEffArr(lg) - PlannerDomain.legEffDep(lg)) }
    }
    val gapMetas = remember(itinerary, legs, tns, rtrColors, cs) {
        List(max(0, legs.size - 1)) { i ->
            val tn = tns.getOrNull(i)
            val risk = if (tn != null) PlannerDomain.transferRiskAssessment(itinerary, tn, i) else null
            val clr = when (risk?.level) {
                RiskLevel.BAD -> rtrColors.bad
                RiskLevel.MID -> rtrColors.warn
                else -> cs.outline
            }
            val lblClr = when (risk?.level) {
                RiskLevel.BAD -> rtrColors.bad
                RiskLevel.MID -> rtrColors.warn
                else -> cs.onSurfaceVariant
            }
            val buf = tn?.let { it.effectiveBufferMin ?: it.scheduledBufferMin }
            val showLbl = buf != null && PlannerDomain.shouldShowMiniCascadeGapLabel(buf)
            val lbl = if (showLbl) {
                if (tn.isDelayedEarlierCatch == true) "~${buf}m" else "${buf}m"
            } else ""
            MiniGapMeta(
                buf = buf ?: 10,
                showLabel = showLbl,
                label = lbl,
                color = clr,
                labelColor = lblClr,
                isBad = risk?.level == RiskLevel.BAD,
            )
        }
    }
    val hasAnyGapLabel = gapMetas.any { it.showLabel }
    val legOverruns = remember(legs, showDelayShadows) {
        legs.map { lg ->
            if (showDelayShadows && !lg.liveCanceled) PlannerDomain.legShadowOverrun(lg) else 0
        }
    }
    val hasAnyOverrun = legOverruns.any { it >= 4 }
    val legIndicators = remember(legs) { legs.map { legEstIndicator(it) } }
    val hasAnyDelayBadge = legIndicators.any { it != null }

    Surface(
        modifier = modifier
            .fillMaxWidth()
            .animateContentSize(animationSpec = rtrTween(180)),
        shape = RoundedCornerShape(RtrTokens.StripRadius),
        color = boxBg,
        border = BorderStroke(1.dp, boxBorder),
    ) {
        val geom = remember(legs.size, trunkSplitIdx, displayBranches.size, fbExpanded) {
            object {
                var legXs = IntArray(legs.size)
                var legWs = IntArray(legs.size)
                var gapLabelXs = FloatArray(max(0, legs.size - 1)) { Float.NaN }
                var row1Top = 0
                var row1Bottom = 0
                var splitLegBottom = 0f
                var row1MidY = 0f
                var branchMidYs = FloatArray(displayBranches.size)
                var branchIsTrunk = BooleanArray(displayBranches.size)
                var branchLeftXs = FloatArray(displayBranches.size)
                var splitAnchorX = 0f
                var elbowX = 0f
                var ready = false
            }
        }

        val pctGapPx = with(density) { 8.dp.roundToPx() }
        val elbowWPx = with(density) { 14.dp.roundToPx() }
        val elbowGapPx = with(density) { 5.dp.roundToPx() }
        val rowGapPx = with(density) { (if (hasAnyOverrun) 10.dp else 6.dp).roundToPx() }
        val branchGapPx = with(density) { 2.dp.roundToPx() }
        val textMeasurer = rememberTextMeasurer()
        val fontScale = density.fontScale
        val gapLabelStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 9.sp,
            lineHeight = 10.sp,
            fontWeight = FontWeight.SemiBold,
        )
        val gapLabelLayouts = remember(gapMetas, gapLabelStyle, textMeasurer) {
            gapMetas.map { gm ->
                if (gm.showLabel) {
                    textMeasurer.measure(
                        gm.label,
                        style = gapLabelStyle,
                        maxLines = 1,
                        softWrap = false,
                    )
                } else null
            }
        }
        val gapLabelH = gapLabelLayouts.maxOfOrNull { it?.size?.height ?: 0 } ?: 0
        val delayBadgeStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 9.sp,
            lineHeight = 10.sp,
            fontWeight = FontWeight.Bold,
        )
        val legDelayLayouts = remember(legIndicators, delayBadgeStyle, textMeasurer) {
            legIndicators.map { ind ->
                if (ind != null) {
                    val txt = if (ind.isCanceled) "Canc" else ind.text
                    textMeasurer.measure(
                        txt,
                        style = delayBadgeStyle,
                        maxLines = 1,
                        softWrap = false,
                    )
                } else null
            }
        }
        val delayPadV = with(density) { 1.dp.roundToPx() }
        val delayPadH = with(density) { 4.dp.roundToPx() }
        val delayBadgeH = if (hasAnyDelayBadge) {
            (legDelayLayouts.maxOfOrNull { it?.size?.height ?: 0 } ?: 0) + delayPadV * 2
        } else 0
        val topMetaH = max(gapLabelH, delayBadgeH)
        val padTopPx = if (hasAnyGapLabel || hasAnyDelayBadge) {
            with(density) { 4.dp.roundToPx() } + topMetaH + with(density) { 2.dp.roundToPx() }
        } else {
            with(density) { 7.dp.roundToPx() }
        }
        val padBottomPx = with(density) { (if (fbExpanded) 2.dp else 5.dp).roundToPx() }
        val sidePadPx = with(density) { 8.dp.roundToPx() }
        val fbTouchMinHPx = with(density) { (if (fbExpanded) 36.dp else 32.dp).roundToPx() }
        val collapseMinHPx = with(density) { 32.dp.roundToPx() }

        val pctStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
        )
        val margStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 10.sp,
            fontWeight = FontWeight.Medium,
        )
        val waitStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 10.5.sp,
            fontWeight = FontWeight.Medium,
        )
        val arrStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 10.5.sp,
            fontWeight = FontWeight.SemiBold,
        )
        val badgeStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 10.sp,
            fontWeight = FontWeight.SemiBold,
        )
        val plusBadgeStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 10.sp,
            fontWeight = FontWeight.Bold,
        )
        val subLineStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 10.sp,
            lineHeight = 13.sp,
            fontWeight = FontWeight.Normal,
        )
        val waitGapPx = with(density) { 4.dp.roundToPx() }
        val fbDashPx = with(density) { 8.dp.roundToPx() }
        val badgeGapPx = with(density) { 4.dp.roundToPx() }
        val arrGapPx = with(density) { 5.dp.roundToPx() }
        val badgePadHPx = with(density) { 4.dp.roundToPx() }
        val minElbowOffsetPx = with(density) { 2.dp.roundToPx() }
        val chevronGapPx = with(density) { 3.dp.roundToPx() }
        val chevronPx = with(density) { 13.dp.roundToPx() }
        val plusGapPx = with(density) { 4.dp.roundToPx() }
        val plusPadHPx = with(density) { 5.dp.roundToPx() }

        val whitespaceRe = remember { Regex("""\s+""") }

        BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
            val useCompactLabels = legs.size >= 4 || (legs.size >= 3 && (maxWidth < 310.dp || fontScale >= 1.25f))
            val compactFbPills = useCompactLabels && legs.size >= 4
            val fbPillStyle = MaterialTheme.typography.labelSmall.tnum().copy(
                fontSize = if (compactFbPills) 9.5.sp else 11.sp,
                lineHeight = if (compactFbPills) 12.sp else 13.5.sp,
                fontWeight = FontWeight.Bold,
            )
            val fbPillPadHPx = with(density) { (if (compactFbPills) 4.dp else 6.dp).roundToPx() }
            val innerW = (constraints.maxWidth - sidePadPx * 2).coerceAtLeast(1)

            data class BranchRenderSpec(
                val branch: MiniCascadeBranch,
                val pctTxt: String,
                val margTxt: String,
                val pctColor: Color,
                val showChevron: Boolean,
                val canTap: Boolean,
                val isBest: Boolean,
                val arrTxt: String,
                val subTxt: String,
                val leadingTag: String,
                val sharedPrefixItems: List<Pair<String, String>>,
                val visibleItems: List<Pair<String, String>>,
                val hiddenCount: Int,
                val showMarg: Boolean,
                val isDiffFirst: Boolean,
                val showAltSep: Boolean,
                val a11y: String,
            )

            val showPlusBadge = !fbExpanded && extraBranchCount > 0
            val plusBadgeTxt = "+$extraBranchCount"
            val plusBadgeW = if (showPlusBadge) {
                textMeasurer.measure(plusBadgeTxt, style = plusBadgeStyle, maxLines = 1, softWrap = false).size.width + plusPadHPx * 2 + plusGapPx
            } else 0

            val chevronSlotW = if (fbExpanded && displayBranches.any { it.openDepId != null && onOpenBranch != null }) {
                chevronGapPx + chevronPx
            } else 0
            val okPctW = textMeasurer.measure(okPctTxt, style = pctStyle, maxLines = 1, softWrap = false).size.width

            data class RawBranchSpec(
                val branch: MiniCascadeBranch,
                val pctTxt: String,
                val margTxt: String,
                val arrTxt: String,
                val subTxt: String,
                val pctColor: Color,
                val canTap: Boolean,
                val showChevron: Boolean,
                val isBest: Boolean,
            )

            val rawSpecs = displayBranches.map { b ->
                val pctTxt = when {
                    b.isCanceled -> "Canc"
                    b.cumProb != null -> PlannerDomain.pct(b.cumProb)
                    b.isDirect -> "Direct"
                    b.ownOkProb != null -> PlannerDomain.pct(b.ownOkProb)
                    b.ownTransfers != null -> "${b.ownTransfers} chg"
                    else -> "—"
                }
                val margTxt = ""
                val pctColor = when {
                    b.isCanceled -> rtrColors.bad
                    isPast -> cs.onSurfaceVariant
                    b.cumProb != null && model.isHotRisk -> cs.onSurface
                    fbExpanded -> cs.onSurface
                    b.isDirect -> rtrColors.good
                    else -> cs.onSurfaceVariant
                }
                val canTap = fbExpanded && b.openDepId != null && onOpenBranch != null && !loading
                val showChevron = fbExpanded && b.openDepId != null && onOpenBranch != null
                val isBest = b.openDepId != null && !isPast && (b.openDepId == bestTradeoffId || b.openDepId == bestInWinId)
                val arrTxt = if (fbExpanded) BerlinClock.fmtTime(b.arrMin) else ""
                val subTxt = if (fbExpanded && b.openDepId == null) buildStaticFallbackSubline(itinerary, b) else ""
                RawBranchSpec(
                    branch = b,
                    pctTxt = pctTxt,
                    margTxt = margTxt,
                    arrTxt = arrTxt,
                    subTxt = subTxt,
                    pctColor = pctColor,
                    canTap = canTap,
                    showChevron = showChevron,
                    isBest = isBest,
                )
            }

            // Decide whether marginal "+X%" fits comfortably alongside pills + arrTime on narrow screens / large font scales.
            val hideMargGlobal = fbExpanded && (innerW < with(density) { 265.dp.roundToPx() } || fontScale >= 1.45f)
            val margGapPx = with(density) { 4.dp.roundToPx() }
            val rightColEst = max(
                okPctW + chevronSlotW,
                rawSpecs.maxOfOrNull { spec ->
                    val pW = textMeasurer.measure(spec.pctTxt, style = pctStyle, maxLines = 1, softWrap = false).size.width
                    val mW = if (!hideMargGlobal && spec.margTxt.isNotEmpty()) {
                        textMeasurer.measure(spec.margTxt, style = margStyle, maxLines = 1, softWrap = false).size.width + margGapPx
                    } else 0
                    val plusPart = if (!fbExpanded && showPlusBadge) plusBadgeW else 0
                    mW + pW + plusPart + chevronSlotW
                } ?: 0,
            )
            val chainEstW = (innerW - rightColEst - pctGapPx).coerceAtLeast(1)
            val maxFbLeftEstW = if (hasAnyTrunkBranch) {
                (sidePadPx + chainEstW - (sidePadPx + minElbowOffsetPx) - elbowWPx - elbowGapPx).coerceAtLeast(1)
            } else {
                chainEstW
            }

            val branchSpecs = rawSpecs.mapIndexed { rIdx, spec ->
                val b = spec.branch
                val isDiffFirst = b.isDifferentFirstTrain || b.splitIdx < 0
                val prevDiff = rIdx > 0 && (rawSpecs[rIdx - 1].branch.isDifferentFirstTrain || rawSpecs[rIdx - 1].branch.splitIdx < 0)
                val showAltSep = fbExpanded && isDiffFirst && !prevDiff && rIdx > 0
                val leadingTag = if (isDiffFirst) "Alt" else ""
                val pctTxt = spec.pctTxt
                val margTxt = if (!hideMargGlobal) spec.margTxt else ""
                val arrTxt = spec.arrTxt
                val subTxt = spec.subTxt
                val pctColor = spec.pctColor
                val canTap = spec.canTap
                val showChevron = spec.showChevron
                val isBest = spec.isBest

                val tagTotalPx = if (leadingTag.isNotEmpty()) {
                    textMeasurer.measure(leadingTag, style = badgeStyle.copy(fontWeight = FontWeight.Bold), maxLines = 1, softWrap = false).size.width + with(density) { 4.dp.roundToPx() }
                } else 0
                val sharedPrefixItems = b.sharedPrefixLegs.map { item ->
                    (if (useCompactLabels) item.label.replace(whitespaceRe, "") else item.label) to item.trainCat
                }
                val prefixTotalPx = if (sharedPrefixItems.isNotEmpty()) {
                    val pWs = sharedPrefixItems.sumOf { (lbl, _) ->
                        textMeasurer.measure(lbl, style = fbPillStyle, maxLines = 1, softWrap = false).size.width + fbPillPadHPx * 2
                    }
                    pWs + max(0, sharedPrefixItems.size - 1) * fbDashPx + (if (b.waitText.isNotEmpty()) waitGapPx else fbDashPx)
                } else 0
                val waitTotalPx = if (b.waitText.isNotEmpty()) {
                    textMeasurer.measure(b.waitText, style = waitStyle, maxLines = 1, softWrap = false).size.width + waitGapPx
                } else 0
                val arrTotalPx = if (arrTxt.isNotEmpty()) {
                    textMeasurer.measure(arrTxt, style = arrStyle, maxLines = 1, softWrap = false).size.width + arrGapPx
                } else 0

                fun measureChainLabels(labels: List<String>): Pair<Int, Boolean> {
                    val widths = labels.map { lbl ->
                        textMeasurer.measure(lbl, style = fbPillStyle, maxLines = 1, softWrap = false).size.width + fbPillPadHPx * 2
                    }
                    val m = labels.size
                    val rowBudget = if (isDiffFirst) chainEstW else maxFbLeftEstW
                    for (cand in m downTo 1) {
                        var needed = tagTotalPx + prefixTotalPx + waitTotalPx + arrTotalPx
                        for (i in 0 until cand) needed += widths[i]
                        needed += max(0, cand - 1) * fbDashPx
                        if (cand < m) {
                            val badgeW = textMeasurer.measure("+${m - cand}", style = badgeStyle, maxLines = 1, softWrap = false).size.width + badgePadHPx * 2
                            needed += badgeGapPx + badgeW
                        }
                        if (needed <= rowBudget) {
                            return cand to (cand == m)
                        }
                    }
                    return 1 to (m == 1)
                }

                val baseLabels = b.legItems.map { item ->
                    if (useCompactLabels) item.label.replace(whitespaceRe, "") else item.label
                }
                val compactLabels = b.legItems.map { item -> item.label.replace(whitespaceRe, "") }
                val (baseVis, baseAllFit) = measureChainLabels(baseLabels)
                val (chosenLabels, visibleCount) = if (!useCompactLabels && !baseAllFit) {
                    val (compactVis, compactAllFit) = measureChainLabels(compactLabels)
                    if (compactAllFit || compactVis > baseVis) compactLabels to compactVis else baseLabels to baseVis
                } else {
                    baseLabels to baseVis
                }
                val visibleItems = b.legItems.take(visibleCount).mapIndexed { i, item ->
                    chosenLabels[i] to item.trainCat
                }
                val hiddenCount = b.legItems.size - visibleCount

                val viaPart = if (b.sharedPrefixLegs.isNotEmpty()) {
                    "via ${b.sharedPrefixLegs.joinToString(", ") { it.label }}, "
                } else ""
                val waitPart = if (b.waitText.isNotEmpty()) "${b.waitText} wait, " else ""
                val chainPart = b.legItems.joinToString(", ") { it.label }
                val probPart = when {
                    b.isCanceled -> ", canceled"
                    b.cumProb != null && b.jointProb != null ->
                        ", ${PlannerDomain.fmtScenarioProb(b.jointProb)} chance, ${PlannerDomain.pct(b.cumProb)} cumulative"
                    b.triggerProb != null && b.openDepId == null ->
                        ", ${PlannerDomain.pct(b.triggerProb)} chance if reached"
                    b.isDirect -> ", direct"
                    b.ownOkProb != null -> ", ${PlannerDomain.pct(b.ownOkProb)} on plan"
                    else -> ""
                }
                val actPart = if (fbExpanded && canTap) " Tap to open details." else ""
                val a11y = "${if (b.isTopFallback) "Plan B fallback" else "Alternative"}: $viaPart$waitPart$chainPart$probPart, arrives ${BerlinClock.fmtTime(b.arrMin)}.$actPart"

                BranchRenderSpec(
                    branch = b,
                    pctTxt = pctTxt,
                    margTxt = margTxt,
                    pctColor = pctColor,
                    showChevron = showChevron,
                    canTap = canTap,
                    isBest = isBest,
                    arrTxt = arrTxt,
                    subTxt = subTxt,
                    leadingTag = leadingTag,
                    sharedPrefixItems = sharedPrefixItems,
                    visibleItems = visibleItems,
                    hiddenCount = hiddenCount,
                    showMarg = margTxt.isNotEmpty(),
                    isDiffFirst = isDiffFirst,
                    showAltSep = showAltSep,
                    a11y = a11y,
                )
            }

            val rowCount = branchSpecs.size
            val hasCollapseFooter = false

            Layout(
                modifier = Modifier
                    .fillMaxWidth()
                    .drawBehind {
                        if (!geom.ready) return@drawBehind
                        val dashOn = 3.dp.toPx()
                        val dashOff = 2.dp.toPx()
                        val dashEffect = PathEffect.dashPathEffect(floatArrayOf(dashOn, dashOff))

                        // Row 1 dashed transfer connectors (Option C: capped gaps, zero slack stretching)
                        for (i in 0 until min(geom.legXs.size - 1, gapMetas.size)) {
                            val x1 = (geom.legXs[i] + geom.legWs[i]).toFloat()
                            val x2 = geom.legXs[i + 1].toFloat()
                            if (x2 - x1 >= 2f) {
                                val gm = gapMetas[i]
                                drawLine(
                                    color = gm.color,
                                    start = Offset(x1, geom.row1MidY),
                                    end = Offset(x2, geom.row1MidY),
                                    strokeWidth = (if (gm.isBad) 2.2.dp else 1.5.dp).toPx(),
                                    pathEffect = dashEffect,
                                )
                            }
                        }

                        // Compact inline minute labels above tight (<= 10m) or long (>= 30m) transfers
                        if (hasAnyGapLabel) {
                            val gapOffY = 1.5.dp.toPx()
                            for (i in gapLabelLayouts.indices) {
                                val layout = gapLabelLayouts[i] ?: continue
                                val x = geom.gapLabelXs.getOrNull(i) ?: continue
                                if (x.isNaN()) continue
                                val yTop = (geom.row1Top - gapOffY - layout.size.height).coerceAtLeast(1f)
                                drawText(
                                    textLayoutResult = layout,
                                    color = gapMetas[i].labelColor,
                                    topLeft = Offset(x, yTop),
                                )
                            }
                        }

                        // Per-leg live/estimated delay badges centered above Plan A pills
                        if (hasAnyDelayBadge) {
                            val badgeGapY = 2.dp.toPx()
                            val padHF = delayPadH.toFloat()
                            val padVF = delayPadV.toFloat()
                            for (i in legDelayLayouts.indices) {
                                val layout = legDelayLayouts[i] ?: continue
                                val ind = legIndicators.getOrNull(i) ?: continue
                                val lx = geom.legXs.getOrNull(i) ?: continue
                                val lw = geom.legWs.getOrNull(i) ?: continue
                                val pillW = layout.size.width + padHF * 2f
                                val pillH = layout.size.height + padVF * 2f
                                val cx = lx + lw / 2f
                                val px = (cx - pillW / 2f).coerceIn(0f, (size.width - pillW).coerceAtLeast(0f))
                                val py = (geom.row1Top - badgeGapY - pillH).coerceAtLeast(1f)
                                val bg = if (ind.isCanceled || ind.severe) {
                                    rtrColors.badContainer
                                } else {
                                    rtrColors.warnContainer
                                }
                                val fg = if (ind.isCanceled || ind.severe) {
                                    rtrColors.bad
                                } else {
                                    rtrColors.warn
                                }
                                drawRoundRect(
                                    color = bg,
                                    topLeft = Offset(px, py),
                                    size = Size(pillW, pillH),
                                    cornerRadius = CornerRadius(pillH / 2f, pillH / 2f),
                                )
                                drawText(
                                    textLayoutResult = layout,
                                    color = fg,
                                    topLeft = Offset(px + padHF, py + padVF),
                                )
                            }
                        }

                        // Delay overrun shadow bars beneath delayed legs when enabled
                        if (hasAnyOverrun) {
                            val barH = 2.5.dp.toPx()
                            val barY = geom.row1Bottom + 2.dp.toPx()
                            for (i in legs.indices) {
                                val ov = legOverruns.getOrNull(i) ?: 0
                                if (ov < 4) continue
                                val right = (geom.legXs[i] + geom.legWs[i]).toFloat()
                                val maxEnd = if (i < legs.lastIndex) geom.legXs[i + 1].toFloat() - 2.dp.toPx() else size.width - sidePadPx
                                val targetW = (ov.coerceAtMost(24) * 0.9f).dp.toPx()
                                val barW = min(max(6.dp.toPx(), targetW), max(0f, maxEnd - right))
                                val shClr = if (ov >= 12) rtrColors.bad else rtrColors.warn
                                if (barW >= 6.dp.toPx()) {
                                    drawRoundRect(
                                        color = shClr.copy(alpha = if (ov >= 12) 0.92f else 0.75f),
                                        topLeft = Offset(right, barY),
                                        size = Size(barW, barH),
                                        cornerRadius = CornerRadius(barH / 2f, barH / 2f),
                                    )
                                } else {
                                    val ulW = min(geom.legWs[i].toFloat(), max(8.dp.toPx(), targetW))
                                    drawRoundRect(
                                        color = shClr.copy(alpha = if (ov >= 12) 0.92f else 0.75f),
                                        topLeft = Offset(right - ulW, barY),
                                        size = Size(ulW, barH),
                                        cornerRadius = CornerRadius(barH / 2f, barH / 2f),
                                    )
                                }
                            }
                        }

                        // Dashed vertical trunk + rounded elbow stubs into each connected branch row
                        val trunkIndices = geom.branchIsTrunk.indices.filter { geom.branchIsTrunk[it] }
                        if (trunkIndices.isNotEmpty()) {
                            val anchorX = geom.splitAnchorX
                            val ex = geom.elbowX
                            val eyStart = geom.splitLegBottom
                            val lastEy = geom.branchMidYs[trunkIndices.last()]
                            val firstEy = geom.branchMidYs[trunkIndices.first()]
                            val cornerR = 5.dp.toPx()

                            val trunkPath = Path()
                            if (anchorX > ex + 2.dp.toPx()) {
                                val yMid = (geom.row1Bottom + (if (hasAnyOverrun) 6.5.dp else 3.5.dp).toPx())
                                    .coerceAtMost(firstEy - 4.dp.toPx())
                                    .coerceAtLeast(eyStart + 2.dp.toPx())
                                val r1 = min(3.dp.toPx(), min((yMid - eyStart) * 0.5f, (anchorX - ex) * 0.5f)).coerceAtLeast(1f)
                                val r2 = min(4.dp.toPx(), min((firstEy - yMid) * 0.5f, (anchorX - ex) * 0.5f)).coerceAtLeast(1f)
                                trunkPath.moveTo(anchorX, eyStart)
                                trunkPath.lineTo(anchorX, yMid - r1)
                                trunkPath.quadraticTo(anchorX, yMid, anchorX - r1, yMid)
                                trunkPath.lineTo(ex + r2, yMid)
                                trunkPath.quadraticTo(ex, yMid, ex, yMid + r2)
                                trunkPath.lineTo(ex, (lastEy - cornerR).coerceAtLeast(yMid + r2))
                            } else {
                                trunkPath.moveTo(ex, eyStart)
                                trunkPath.lineTo(ex, (lastEy - cornerR).coerceAtLeast(eyStart))
                            }
                            drawPath(
                                path = trunkPath,
                                color = elbowColor,
                                style = Stroke(
                                    width = 1.5.dp.toPx(),
                                    cap = StrokeCap.Round,
                                    pathEffect = dashEffect,
                                ),
                            )

                            for (bi in trunkIndices) {
                                val ey = geom.branchMidYs[bi]
                                val targetX = geom.branchLeftXs[bi] - 3.dp.toPx()
                                if (targetX > ex + 2.dp.toPx()) {
                                    val r = min(cornerR, min((targetX - ex) * 0.5f, 6.dp.toPx())).coerceAtLeast(1f)
                                    val stub = Path().apply {
                                        moveTo(ex, ey - r)
                                        quadraticTo(ex, ey, ex + r, ey)
                                        lineTo(targetX, ey)
                                    }
                                    drawPath(
                                        path = stub,
                                        color = elbowColor,
                                        style = Stroke(
                                            width = 1.5.dp.toPx(),
                                            cap = StrokeCap.Round,
                                            pathEffect = dashEffect,
                                        ),
                                    )
                                }
                            }
                        }
                    },
                content = {
                    // Children 0 until nLegs: Row 1 leg pills
                    legs.forEach { lg ->
                        val rawLabel = TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)
                        val compactLabel = rawLabel.replace(whitespaceRe, "")
                        MiniProductPill(
                            label = if (useCompactLabels) compactLabel else rawLabel,
                            trainCat = lg.trainCat,
                            compact = useCompactLabels && legs.size >= 4,
                            dashedBorderColor = when {
                                lg.liveCanceled -> rtrColors.bad
                                lg.isDelayedEarlierCatch == true -> rtrColors.warn
                                else -> null
                            },
                        )
                    }

                    // Child nLegs: Row 1 right-aligned probability
                    Text(
                        text = okPctTxt,
                        style = pctStyle,
                        color = cs.onSurface,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.semantics { contentDescription = legA11y },
                    )

                    // Children per branch row (4 children per row): left pills, right pct, optional full-width subline, clickable overlay
                    branchSpecs.forEach { spec ->
                        FallbackLegsRow(
                            waitText = spec.branch.waitText,
                            visibleItems = spec.visibleItems,
                            hiddenCount = spec.hiddenCount,
                            compactPills = compactFbPills,
                            waitStyle = waitStyle,
                            pillStyle = fbPillStyle,
                            badgeStyle = badgeStyle,
                            leadingTag = spec.leadingTag,
                            sharedPrefixItems = spec.sharedPrefixItems,
                            trailingText = spec.arrTxt,
                            trailingStyle = arrStyle,
                            trailingColor = if (spec.branch.isCanceled) rtrColors.bad else cs.onSurface,
                            modifier = Modifier.semantics { hideFromAccessibility() },
                        )

                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(3.dp),
                            modifier = Modifier.semantics { hideFromAccessibility() },
                        ) {
                            if (spec.showMarg) {
                                Text(
                                    text = spec.margTxt,
                                    style = margStyle,
                                    color = cs.onSurfaceVariant,
                                    maxLines = 1,
                                    softWrap = false,
                                )
                            }
                            Text(
                                text = spec.pctTxt,
                                style = pctStyle,
                                color = spec.pctColor,
                                maxLines = 1,
                                softWrap = false,
                            )
                            if (!fbExpanded && showPlusBadge) {
                                Box(
                                    modifier = Modifier.background(
                                        color = cs.primaryContainer,
                                        shape = RoundedCornerShape(999.dp),
                                    ),
                                ) {
                                    Text(
                                        text = plusBadgeTxt,
                                        style = plusBadgeStyle,
                                        color = cs.onPrimaryContainer,
                                        maxLines = 1,
                                        softWrap = false,
                                        modifier = Modifier.padding(horizontal = 5.dp, vertical = 1.dp),
                                    )
                                }
                            }
                            if (fbExpanded && spec.showChevron) {
                                Icon(
                                    imageVector = RtrIcons.ChevronRight,
                                    contentDescription = null,
                                    tint = cs.onSurfaceVariant,
                                    modifier = Modifier.size(13.dp),
                                )
                            } else if (chevronSlotW > 0) {
                                Box(modifier = Modifier.size(13.dp))
                            }
                        }

                        if (spec.subTxt.isNotEmpty()) {
                            Text(
                                text = spec.subTxt,
                                style = subLineStyle,
                                color = cs.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.semantics { hideFromAccessibility() },
                            )
                        } else {
                            Box(modifier = Modifier.size(0.dp))
                        }

                        val openId = spec.branch.openDepId
                        val rowClickModifier = if (fbExpanded && spec.canTap && openId != null) {
                            Modifier.clickable(role = Role.Button) {
                                onOpenBranch?.invoke(openId)
                            }
                        } else {
                            Modifier
                        }
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .then(rowClickModifier)
                                .then(
                                    if (spec.showAltSep) {
                                        Modifier.drawBehind {
                                            drawLine(
                                                color = cs.outlineVariant.copy(alpha = 0.45f),
                                                start = Offset(sidePadPx.toFloat(), 0f),
                                                end = Offset(size.width - sidePadPx.toFloat(), 0f),
                                                strokeWidth = 1.dp.toPx(),
                                            )
                                        }
                                    } else {
                                        Modifier
                                    }
                                )
                                .then(
                                    if (fbExpanded) {
                                        Modifier.semantics { contentDescription = spec.a11y }
                                    } else {
                                        Modifier
                                    }
                                ),
                        )
                    }

                    // Optional final child: "Hide branches" footer button when expanded
                    if (hasCollapseFooter) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .drawBehind {
                                    drawLine(
                                        color = cs.outlineVariant.copy(alpha = 0.55f),
                                        start = Offset(0f, 0f),
                                        end = Offset(size.width, 0f),
                                        strokeWidth = 1.dp.toPx(),
                                    )
                                }
                                .clickable(role = Role.Button, onClick = { onToggleFb?.invoke() })
                                .semantics {
                                    contentDescription = "Hide fallback and alternative branches"
                                    stateDescription = "Expanded"
                                }
                                .padding(vertical = 5.dp),
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Icon(
                                imageVector = RtrIcons.ExpandLess,
                                contentDescription = null,
                                tint = cs.primary,
                                modifier = Modifier.size(14.dp),
                            )
                            Text(
                                text = "Hide branches",
                                style = MaterialTheme.typography.labelSmall.copy(
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.SemiBold,
                                ),
                                color = cs.primary,
                                maxLines = 1,
                                softWrap = false,
                                modifier = Modifier.padding(start = 3.dp),
                            )
                        }
                    }
                },
            ) { measurables, constraints ->
                val nLegs = legs.size
                val maxW = (constraints.maxWidth - sidePadPx * 2).coerceAtLeast(1)
                val loose = Constraints(minWidth = 0, maxWidth = maxW)

                val okPctP = measurables[nLegs].measure(loose)
                val rightPs = (0 until rowCount).map { rIdx ->
                    measurables[nLegs + 1 + rIdx * 4 + 1].measure(loose)
                }
                val rightColW = max(
                    okPctP.width + chevronSlotW,
                    rightPs.maxOfOrNull { it.width } ?: 0,
                )
                val chainW = (maxW - rightColW - pctGapPx).coerceAtLeast(1)

                // Option C ("Ride-scaled + capped gaps"): pills scale by effective ride duration with
                // natural-width floors; transfer connectors stay capped at 6..46dp and never stretch.
                val natLegWs = (0 until nLegs).map { i ->
                    measurables[i].maxIntrinsicWidth(Constraints.Infinity).coerceIn(1, chainW)
                }
                val rowLayout = PlannerDomain.computeMiniCascadeRowLayout(
                    chainWidth = chainW,
                    legDurations = legDurations,
                    legMinWidths = natLegWs,
                    gapBuffers = gapMetas.map { it.buf },
                    scale = density.density,
                )
                val legPs = (0 until nLegs).map { i ->
                    val targetW = rowLayout.legWidths[i].coerceIn(1, chainW)
                    measurables[i].measure(Constraints.fixedWidth(targetW))
                }

                val row1H = max(legPs.maxOfOrNull { it.height } ?: 0, okPctP.height)
                val xs = IntArray(nLegs)
                val ws = IntArray(nLegs)
                var cursor = sidePadPx
                for (i in 0 until nLegs) {
                    xs[i] = cursor
                    ws[i] = legPs[i].width
                    cursor += ws[i]
                    if (i < rowLayout.gapWidths.size) {
                        cursor += rowLayout.gapWidths[i]
                    }
                }

                // Measure all branch left contents capped to fit after elbow (for trunked rows) & right column.
                val minElbowX = sidePadPx + 2.dp.roundToPx()
                val maxFbLeftW = if (hasAnyTrunkBranch) {
                    (sidePadPx + chainW - minElbowX - elbowWPx - elbowGapPx).coerceAtLeast(1)
                } else {
                    chainW
                }
                val leftPs = (0 until rowCount).map { rIdx ->
                    val cap = if (branchSpecs[rIdx].isDiffFirst) chainW else maxFbLeftW
                    measurables[nLegs + 1 + rIdx * 4 + 0].measure(Constraints(0, cap))
                }
                val maxTrunkLeftW = leftPs.indices
                    .filter { !branchSpecs[it].isDiffFirst }
                    .maxOfOrNull { leftPs[it].width } ?: 0

                // Anchor elbow under trunkSplitIdx (or left edge of leg 0 if no trunked branch).
                val idealElbowX = if (trunkSplitIdx >= 0) {
                    val safeSplit = trunkSplitIdx.coerceIn(0, nLegs - 1)
                    val splitLeft = xs[safeSplit]
                    val splitRight = xs[safeSplit] + ws[safeSplit]
                    (splitRight - 3.dp.roundToPx()).coerceAtLeast(splitLeft + 4.dp.roundToPx())
                } else {
                    xs[0] + 6.dp.roundToPx()
                }
                val maxElbowX = (sidePadPx + chainW - elbowWPx - elbowGapPx - maxTrunkLeftW).coerceAtLeast(minElbowX)
                val elbowX = min(idealElbowX, maxElbowX)
                val fbLeftX = if (hasAnyTrunkBranch) {
                    (elbowX + elbowWPx + elbowGapPx).coerceAtMost(sidePadPx + chainW - maxTrunkLeftW).coerceAtLeast(minElbowX + elbowWPx + 2)
                } else {
                    sidePadPx
                }

                val row1Top = padTopPx
                val row1Bottom = row1Top + row1H
                val splitLegH = if (trunkSplitIdx >= 0) legPs[trunkSplitIdx.coerceIn(0, nLegs - 1)].height else legPs[0].height
                val splitLegBottom = row1Top + (row1H + splitLegH) / 2f

                val branchTops = IntArray(rowCount)
                val branchMainHs = IntArray(rowCount)
                val branchHeights = IntArray(rowCount)
                val branchLeftXs = FloatArray(rowCount)
                val branchMidYs = FloatArray(rowCount)
                val branchIsTrunk = BooleanArray(rowCount)
                val subPs = ArrayList<Placeable?>(rowCount)
                val subGapPx = with(density) { 2.dp.roundToPx() }
                val altSepPadPx = with(density) { 4.dp.roundToPx() }
                val hitPs = ArrayList<Placeable>(rowCount)

                var yCursor = row1Bottom + rowGapPx
                for (rIdx in 0 until rowCount) {
                    val spec = branchSpecs[rIdx]
                    val lp = leftPs[rIdx]
                    val rp = rightPs[rIdx]
                    val rowStartX = if (spec.isDiffFirst) sidePadPx else fbLeftX
                    val subMaxW = (constraints.maxWidth - sidePadPx - rowStartX).coerceAtLeast(1)
                    val subP = if (spec.subTxt.isNotEmpty()) {
                        measurables[nLegs + 1 + rIdx * 4 + 2].measure(Constraints(0, subMaxW))
                    } else null
                    subPs.add(subP)
                    val mainContentH = max(lp.height, rp.height)
                    val subPart = if (subP != null) subGapPx + subP.height else 0
                    val sepExtra = if (spec.showAltSep) altSepPadPx else 0
                    val rowContentH = mainContentH + subPart
                    val rowBoxH = max(fbTouchMinHPx, rowContentH + if (fbExpanded) with(density) { 4.dp.roundToPx() } else padBottomPx) + sepExtra
                    branchTops[rIdx] = yCursor
                    branchMainHs[rIdx] = mainContentH
                    branchHeights[rIdx] = rowBoxH
                    val contentTop = yCursor + sepExtra + (rowBoxH - sepExtra - rowContentH) / 2
                    val lpTop = contentTop + (mainContentH - lp.height) / 2
                    branchMidYs[rIdx] = lpTop + lp.height / 2f
                    branchLeftXs[rIdx] = rowStartX.toFloat()
                    branchIsTrunk[rIdx] = !spec.isDiffFirst
                    hitPs.add(
                        measurables[nLegs + 1 + rIdx * 4 + 3].measure(
                            Constraints.fixed(constraints.maxWidth, rowBoxH),
                        ),
                    )
                    yCursor += rowBoxH + if (rIdx < rowCount - 1) branchGapPx else 0
                }

                val collapseP = if (hasCollapseFooter) {
                    yCursor += with(density) { 2.dp.roundToPx() }
                    measurables[nLegs + 1 + rowCount * 4].measure(
                        Constraints(minWidth = constraints.maxWidth, maxWidth = constraints.maxWidth, minHeight = collapseMinHPx),
                    )
                } else null
                val collapseTop = yCursor
                val totalH = if (collapseP != null) collapseTop + collapseP.height else yCursor + if (fbExpanded) padBottomPx else 0

                val gapLabelXs = FloatArray(max(0, nLegs - 1)) { Float.NaN }
                if (hasAnyGapLabel && nLegs >= 2) {
                    val minLeftBound = sidePadPx.toFloat()
                    val maxRightBound = (sidePadPx + chainW).toFloat().coerceAtLeast(minLeftBound + 1f)
                    val visIdxs = ArrayList<Int>(gapLabelLayouts.size)
                    val widths = FloatArray(gapLabelLayouts.size)
                    for (i in 0 until min(nLegs - 1, gapLabelLayouts.size)) {
                        val layout = gapLabelLayouts[i] ?: continue
                        val x1 = (xs[i] + ws[i]).toFloat()
                        val x2 = xs[i + 1].toFloat()
                        val lw = layout.size.width.toFloat()
                        widths[i] = lw
                        gapLabelXs[i] = ((x1 + x2) / 2f - lw / 2f).coerceIn(
                            minLeftBound,
                            max(minLeftBound, maxRightBound - lw),
                        )
                        visIdxs.add(i)
                    }
                    val lblGap = with(density) { 3.dp.toPx() }
                    for (k in 1 until visIdxs.size) {
                        val prevI = visIdxs[k - 1]
                        val curI = visIdxs[k]
                        val minL = gapLabelXs[prevI] + widths[prevI] + lblGap
                        if (gapLabelXs[curI] < minL) gapLabelXs[curI] = minL
                    }
                    if (visIdxs.isNotEmpty()) {
                        val lastI = visIdxs.last()
                        val overflow = gapLabelXs[lastI] + widths[lastI] - maxRightBound
                        if (overflow > 0f) {
                            gapLabelXs[lastI] = max(minLeftBound, gapLabelXs[lastI] - overflow)
                            for (k in visIdxs.size - 2 downTo 0) {
                                val curI = visIdxs[k]
                                val nextI = visIdxs[k + 1]
                                val maxL = gapLabelXs[nextI] - widths[curI] - lblGap
                                if (gapLabelXs[curI] > maxL) gapLabelXs[curI] = max(minLeftBound, maxL)
                            }
                        }
                    }
                }

                geom.legXs = xs
                geom.legWs = ws
                geom.gapLabelXs = gapLabelXs
                geom.row1Top = row1Top
                geom.row1Bottom = row1Bottom
                geom.splitLegBottom = splitLegBottom
                geom.row1MidY = row1Top + row1H / 2f
                geom.branchMidYs = branchMidYs
                geom.branchIsTrunk = branchIsTrunk
                geom.branchLeftXs = branchLeftXs
                geom.splitAnchorX = idealElbowX.toFloat()
                geom.elbowX = elbowX.toFloat()
                geom.ready = true

                layout(constraints.maxWidth, totalH) {
                    for (i in 0 until nLegs) {
                        legPs[i].placeRelative(xs[i], row1Top + (row1H - legPs[i].height) / 2)
                    }
                    okPctP.placeRelative(
                        x = constraints.maxWidth - sidePadPx - chevronSlotW - okPctP.width,
                        y = row1Top + (row1H - okPctP.height) / 2,
                    )
                    for (rIdx in 0 until rowCount) {
                        val spec = branchSpecs[rIdx]
                        val bTop = branchTops[rIdx]
                        val bH = branchHeights[rIdx]
                        val mainH = branchMainHs[rIdx]
                        val lp = leftPs[rIdx]
                        val rp = rightPs[rIdx]
                        val subP = subPs[rIdx]
                        val rowStartX = if (spec.isDiffFirst) sidePadPx else fbLeftX
                        val sepExtra = if (spec.showAltSep) altSepPadPx else 0
                        val subPart = if (subP != null) subGapPx + subP.height else 0
                        val contentTop = bTop + sepExtra + (bH - sepExtra - (mainH + subPart)) / 2
                        lp.placeRelative(rowStartX, contentTop + (mainH - lp.height) / 2)
                        rp.placeRelative(
                            x = constraints.maxWidth - sidePadPx - rp.width,
                            y = contentTop + (mainH - rp.height) / 2,
                        )
                        subP?.placeRelative(rowStartX, contentTop + mainH + subGapPx)
                        hitPs[rIdx].placeRelative(0, bTop)
                    }
                    collapseP?.placeRelative(0, collapseTop)
                }
            }
        }
    }
}
