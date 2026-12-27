package de.rtr.mobile.ui.charts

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
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RiskLevel
import de.rtr.mobile.domain.TopFallback
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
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
) {
    val isCanceled = PlannerDomain.isItineraryCanceled(itinerary)
    val fb = if (isCanceled) null else PlannerDomain.topFallbackOf(itinerary)
    val splitIdx = if (fb != null) PlannerDomain.resolveTopFallbackIndex(itinerary, fb) else -1
    if (fb != null && splitIdx >= 0 && itinerary.legs.isNotEmpty()) {
        MiniCascadeTimeline(
            itinerary = itinerary,
            topFallback = fb,
            splitIdx = splitIdx,
            showDelayShadows = showDelayShadows,
            fbExpanded = fbExpanded,
            onToggleFb = onToggleFb,
            fbTrainCat = fbTrainCat,
            fbTrainCats = fbTrainCats,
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
) {
    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val density = LocalDensity.current
    val waitGapPx = with(density) { 4.dp.roundToPx() }
    val dashPx = with(density) { 8.dp.roundToPx() }
    val badgeGapPx = with(density) { 4.dp.roundToPx() }
    val hasWait = waitText.isNotEmpty()
    val visibleCount = visibleItems.size
    val showBadge = hiddenCount > 0
    val connectorColor = cs.outline

    val layoutGeom = remember(visibleCount) {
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
            if (hasWait) {
                Text(
                    text = waitText,
                    style = waitStyle,
                    color = cs.onSurfaceVariant,
                    maxLines = 1,
                    softWrap = false,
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
        },
    ) { measurables, constraints ->
        val maxW = constraints.maxWidth.coerceAtLeast(1)
        val waitIdx = if (hasWait) 0 else -1
        val pillStart = if (hasWait) 1 else 0
        val badgeIdx = if (showBadge) pillStart + visibleCount else -1

        val badgeP = if (showBadge) measurables[badgeIdx].measure(Constraints(0, maxW)) else null
        val badgePart = if (badgeP != null) badgeGapPx + badgeP.width else 0

        val waitNatW = if (hasWait) {
            measurables[waitIdx].maxIntrinsicWidth(Constraints.Infinity).coerceIn(0, maxW)
        } else {
            0
        }
        val waitP = if (hasWait) {
            val waitMax = if (waitNatW + waitGapPx + badgePart + visibleCount <= maxW) {
                maxW
            } else {
                (maxW - badgePart - visibleCount).coerceAtLeast(1)
            }
            measurables[waitIdx].measure(Constraints(0, waitMax))
        } else {
            null
        }
        val waitPart = if (waitP != null) waitP.width + waitGapPx else 0
        val availForPills = (maxW - waitPart - badgePart - max(0, visibleCount - 1) * dashPx)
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
            waitP?.height ?: 0,
            pillPs.maxOfOrNull { it.height } ?: 0,
            badgeP?.height ?: 0,
        )
        var cursor = 0
        val waitX = 0
        if (waitP != null) {
            cursor += waitP.width + waitGapPx
        }
        val pillXs = IntArray(visibleCount)
        val newConnectors = ArrayList<Pair<Float, Float>>(max(0, visibleCount - 1))
        for (i in 0 until visibleCount) {
            pillXs[i] = cursor
            cursor += pillPs[i].width
            if (i < visibleCount - 1) {
                newConnectors.add(cursor.toFloat() to (cursor + dashPx).toFloat())
                cursor += dashPx
            }
        }
        val badgeX = if (badgeP != null) {
            val rawBx = cursor + badgeGapPx
            val clampedBx = rawBx.coerceAtMost((maxW - badgeP.width).coerceAtLeast(0))
            cursor = clampedBx + badgeP.width
            clampedBx
        } else {
            0
        }
        layoutGeom.connectors = newConnectors
        layoutGeom.midY = rowH / 2f

        val totalW = cursor.coerceAtMost(maxW)
        layout(totalW, rowH) {
            waitP?.placeRelative(waitX, (rowH - waitP.height) / 2)
            for (i in 0 until visibleCount) {
                pillPs[i].placeRelative(pillXs[i], (rowH - pillPs[i].height) / 2)
            }
            badgeP?.placeRelative(badgeX, (rowH - badgeP.height) / 2)
        }
    }
}

@Composable
private fun MiniCascadeTimeline(
    itinerary: ResilientItinerary,
    topFallback: TopFallback,
    splitIdx: Int,
    showDelayShadows: Boolean,
    fbExpanded: Boolean,
    onToggleFb: (() -> Unit)?,
    fbTrainCat: String?,
    fbTrainCats: List<String> = emptyList(),
    modifier: Modifier = Modifier,
) {
    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val density = LocalDensity.current

    val legs = itinerary.legs
    val tns = itinerary.transferNodes
    val fb = topFallback.option
    val incLeg = legs[splitIdx]
    val missedLeg = legs.getOrNull(splitIdx + 1)
    val stayOnBoard = PlannerDomain.isStayOnBoardFallback(incLeg, fb)

    val effArr = PlannerDomain.itinEffArr(itinerary)
    val planSchedArr = if (itinerary.hasDelayedEarlierCatch == true) effArr.roundToInt() else itinerary.scheduledArrMin
    val fbSchedArr = fb.scheduledFinalArrMin ?: fb.expectedFinalArrMin.roundToInt()
    val slip = fbSchedArr - planSchedArr
    val fbJointProb = fb.jointProb
    val jp = fbJointProb ?: fb.triggerProb ?: 0.0
    val okProb = if (itinerary.transfers == 0) 1.0 else itinerary.metrics.probNoMissedTransfer
    // Only sum unconditional jointProb onto on-plan probability; triggerProb is conditional on reaching this transfer.
    val cumulProb = PlannerDomain.cumulativeFallbackProb(okProb, fbJointProb)
    val fbDominates = okProb != null && fbJointProb != null && fbJointProb > okProb
    val isHotRisk = fbDominates || (jp >= 0.25 && slip >= 50) || PlannerDomain.hasUnabsorbedChronicTrain(itinerary)

    val okPctTxt = when {
        itinerary.transfers == 0 -> "Direct"
        okProb != null -> PlannerDomain.pct(okProb)
        else -> "—"
    }
    val fbPctTxt = when {
        cumulProb != null -> PlannerDomain.pct(cumulProb)
        else -> "—"
    }

    val fbEffDep = fb.nextEffDepMin ?: fb.nextDepMin.toDouble()
    val missedDep = fb.missedDepMin ?: missedLeg?.let { PlannerDomain.legEffDep(it).roundToInt() }
    val addedWaitMin = when {
        fb.waitAddedMin.isFinite() && fb.waitAddedMin.roundToInt() > 0 -> fb.waitAddedMin.roundToInt()
        missedDep != null -> max(0, (fbEffDep - missedDep).roundToInt())
        else -> 0
    }
    val waitText = when {
        stayOnBoard -> "stay"
        addedWaitMin > 0 -> PlannerDomain.formatFallbackWaitDelta(addedWaitMin)
        else -> ""
    }

    val fbLegItems = remember(fb, fbTrainCat, fbTrainCats, stayOnBoard, incLeg.trainCat) {
        val fallbackFirstCat = fbTrainCat.orEmpty().ifEmpty { if (stayOnBoard) incLeg.trainCat else "" }
        if (fb.fallbackLegs.isNotEmpty()) {
            val paired = fb.fallbackLegs.mapIndexedNotNull { idx, fl ->
                val cat = fbTrainCats.getOrNull(idx).orEmpty()
                    .ifEmpty { if (idx == 0) fallbackFirstCat else "" }
                val lbl = TransitProductHelper.formatTrainLabel(fl.routeShort, cat)
                if (lbl.isEmpty()) null else lbl to cat
            }
            if (paired.isNotEmpty()) paired else listOf("Alt" to fallbackFirstCat)
        } else {
            val lbl = TransitProductHelper.formatTrainLabel(fb.nextRouteShort, fallbackFirstCat)
            listOf((lbl.ifEmpty { "Alt" }) to fallbackFirstCat)
        }
    }
    val isInteractive = onToggleFb != null

    val legA11y = remember(itinerary.id, legs, okPctTxt) {
        val chain = legs.joinToString(", ") { lg ->
            val lbl = TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)
            val d = PlannerDomain.legEstArrDelay(lg)
            if (d > 0) "$lbl +${d}m" else lbl
        }
        "Plan A: $chain, $okPctTxt on plan."
    }
    val fbA11y = remember(fb, fbJointProb, cumulProb, waitText, fbLegItems, fbSchedArr, fbExpanded, isInteractive) {
        val waitPart = if (waitText.isNotEmpty()) "$waitText wait, " else ""
        val chainPart = fbLegItems.joinToString(", ") { it.first }
        val probPart = when {
            fbJointProb != null && cumulProb != null -> ", ${PlannerDomain.pct(fbJointProb)} chance, ${PlannerDomain.pct(cumulProb)} cumulative"
            fbJointProb != null -> ", ${PlannerDomain.pct(fbJointProb)} chance"
            fb.triggerProb != null -> ", ${PlannerDomain.pct(fb.triggerProb)} chance if reached"
            else -> ""
        }
        val actPart = when {
            !isInteractive -> ""
            fbExpanded -> " Tap to hide full trip details."
            else -> " Tap for full trip details."
        }
        "Plan B fallback: $waitPart$chainPart$probPart, arrives ${BerlinClock.fmtTime(fbSchedArr)}.$actPart"
    }

    val boxBg = if (rtrColors.isDark) cs.background else rtrColors.cardAltSurface
    val boxBorder = if (rtrColors.isDark) rtrColors.cardHighestSurface else rtrColors.cardBorder.copy(alpha = 0.7f)
    val elbowColor = if (isHotRisk) rtrColors.bad.copy(alpha = 0.85f) else cs.outline
    val fbPctColor = if (isHotRisk) cs.onSurface else cs.onSurfaceVariant

    val connectorColors = remember(itinerary, tns, rtrColors, cs) {
        tns.mapIndexed { i, tn ->
            val risk = PlannerDomain.transferRiskAssessment(itinerary, tn, i)
            val clr = when (risk.level) {
                RiskLevel.BAD -> rtrColors.bad
                RiskLevel.MID -> rtrColors.warn
                else -> cs.outline
            }
            clr to (risk.level == RiskLevel.BAD)
        }
    }
    val connectorWeights = remember(tns) {
        tns.map { tn ->
            val buf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
            buf.coerceIn(6, 32).toFloat()
        }
    }
    val legOverruns = remember(legs, showDelayShadows) {
        legs.map { lg ->
            if (showDelayShadows && !lg.liveCanceled) PlannerDomain.legShadowOverrun(lg) else 0
        }
    }
    val hasAnyOverrun = legOverruns.any { it >= 4 }

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(RtrTokens.StripRadius),
        color = boxBg,
        border = BorderStroke(1.dp, boxBorder),
    ) {
        // Store computed coordinates between measure/layout and drawBehind.
        val geom = remember(legs.size, splitIdx) {
            object {
                var legXs = IntArray(legs.size)
                var legWs = IntArray(legs.size)
                var row1Top = 0
                var row1Bottom = 0
                var splitLegBottom = 0f
                var row1MidY = 0f
                var row2MidY = 0f
                var splitAnchorX = 0f
                var elbowX = 0f
                var fbContentLeft = 0f
                var ready = false
            }
        }

        val minDashPx = with(density) { 8.dp.roundToPx() }
        val pctGapPx = with(density) { 8.dp.roundToPx() }
        val elbowWPx = with(density) { 14.dp.roundToPx() }
        val elbowGapPx = with(density) { 5.dp.roundToPx() }
        val rowGapPx = with(density) { (if (hasAnyOverrun) 10.dp else 7.dp).roundToPx() }
        val padTopPx = with(density) { 7.dp.roundToPx() }
        val padBottomPx = with(density) { 5.dp.roundToPx() }
        val sidePadPx = with(density) { 8.dp.roundToPx() }
        val fbTouchMinHPx = with(density) { 32.dp.roundToPx() }
        val chevronReservePx = with(density) { (if (isInteractive) 15.dp else 0.dp).roundToPx() }
        val textMeasurer = rememberTextMeasurer()
        val fontScale = density.fontScale

        val pctStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
        )
        val waitStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 10.5.sp,
            fontWeight = FontWeight.Medium,
        )
        val badgeStyle = MaterialTheme.typography.labelSmall.tnum().copy(
            fontSize = 10.sp,
            fontWeight = FontWeight.SemiBold,
        )
        val waitGapPx = with(density) { 4.dp.roundToPx() }
        val fbDashPx = with(density) { 8.dp.roundToPx() }
        val badgeGapPx = with(density) { 4.dp.roundToPx() }
        val badgePadHPx = with(density) { 4.dp.roundToPx() }
        val minElbowOffsetPx = with(density) { 2.dp.roundToPx() }
        val chevronGapPx = if (isInteractive) with(density) { 2.dp.roundToPx() } else 0
        val chevronPx = if (isInteractive) with(density) { 13.dp.roundToPx() } else 0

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
            val okPctW = textMeasurer.measure(okPctTxt, style = pctStyle, maxLines = 1, softWrap = false).size.width
            val fbPctW = textMeasurer.measure(fbPctTxt, style = pctStyle, maxLines = 1, softWrap = false).size.width
            val rightColW = max(okPctW + chevronReservePx, fbPctW + chevronGapPx + chevronPx)
            val chainW = (innerW - rightColW - pctGapPx).coerceAtLeast(1)
            val maxFbLeftW = (sidePadPx + chainW - (sidePadPx + minElbowOffsetPx) - elbowWPx - elbowGapPx).coerceAtLeast(1)
            val waitTotalPx = if (waitText.isNotEmpty()) {
                textMeasurer.measure(waitText, style = waitStyle, maxLines = 1, softWrap = false).size.width + waitGapPx
            } else {
                0
            }
            val whitespaceRe = remember { Regex("""\s+""") }
            fun measureChainLabels(labels: List<String>): Pair<Int, Boolean> {
                val widths = labels.map { lbl ->
                    textMeasurer.measure(lbl, style = fbPillStyle, maxLines = 1, softWrap = false).size.width + fbPillPadHPx * 2
                }
                val m = labels.size
                for (cand in m downTo 1) {
                    var needed = waitTotalPx
                    for (i in 0 until cand) needed += widths[i]
                    needed += max(0, cand - 1) * fbDashPx
                    if (cand < m) {
                        val badgeW = textMeasurer.measure("+${m - cand}", style = badgeStyle, maxLines = 1, softWrap = false).size.width + badgePadHPx * 2
                        needed += badgeGapPx + badgeW
                    }
                    if (needed <= maxFbLeftW) {
                        return cand to (cand == m)
                    }
                }
                return 1 to (m == 1)
            }
            val baseLabels = fbLegItems.map { (raw, _) ->
                if (useCompactLabels) raw.replace(whitespaceRe, "") else raw
            }
            val compactLabels = fbLegItems.map { (raw, _) -> raw.replace(whitespaceRe, "") }
            val (baseVis, baseAllFit) = measureChainLabels(baseLabels)
            val (chosenLabels, visibleFbCount) = if (!useCompactLabels && !baseAllFit) {
                val (compactVis, compactAllFit) = measureChainLabels(compactLabels)
                if (compactAllFit || compactVis > baseVis) compactLabels to compactVis else baseLabels to baseVis
            } else {
                baseLabels to baseVis
            }
            val visibleFbItems = fbLegItems.take(visibleFbCount).mapIndexed { i, (_, cat) ->
                chosenLabels[i] to cat
            }
            val hiddenFbCount = fbLegItems.size - visibleFbCount

            Layout(
                modifier = Modifier
                    .fillMaxWidth()
                    .drawBehind {
                        if (!geom.ready) return@drawBehind
                        val dashOn = 3.dp.toPx()
                        val dashOff = 2.dp.toPx()
                        val dashEffect = PathEffect.dashPathEffect(floatArrayOf(dashOn, dashOff))

                        // Row 1 dashed transfer connectors
                        for (i in 0 until min(geom.legXs.size - 1, connectorColors.size)) {
                            val x1 = (geom.legXs[i] + geom.legWs[i]).toFloat()
                            val x2 = geom.legXs[i + 1].toFloat()
                            if (x2 - x1 >= 2f) {
                                val (clr, isBad) = connectorColors[i]
                                drawLine(
                                    color = clr,
                                    start = Offset(x1, geom.row1MidY),
                                    end = Offset(x2, geom.row1MidY),
                                    strokeWidth = (if (isBad) 2.2.dp else 1.5.dp).toPx(),
                                    pathEffect = dashEffect,
                                )
                            }
                        }

                        // Delay overrun shadow bars beneath delayed legs when enabled (matching CascadeSection >= 4m threshold)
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
                                    // Tight gap: tuck a crisp underline bar along the leg bottom edge.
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

                        // Rounded dashed L-elbow (or dogleg if slid left) connecting Plan A split leg to Plan B row
                        val anchorX = geom.splitAnchorX
                        val ex = geom.elbowX
                        val eyStart = geom.splitLegBottom
                        val eyEnd = geom.row2MidY
                        val targetX = geom.fbContentLeft - 3.dp.toPx()
                        val elbowPath = Path().apply {
                            if (anchorX > ex + 2.dp.toPx()) {
                                val yMid = (geom.row1Bottom + (if (hasAnyOverrun) 6.5.dp else 3.5.dp).toPx())
                                    .coerceAtMost(eyEnd - 4.dp.toPx())
                                    .coerceAtLeast(eyStart + 2.dp.toPx())
                                val r1 = min(3.dp.toPx(), min((yMid - eyStart) * 0.5f, (anchorX - ex) * 0.5f)).coerceAtLeast(1f)
                                val r2 = min(4.dp.toPx(), min((eyEnd - yMid) * 0.5f, (anchorX - ex) * 0.5f)).coerceAtLeast(1f)
                                moveTo(anchorX, eyStart)
                                lineTo(anchorX, yMid - r1)
                                quadraticTo(anchorX, yMid, anchorX - r1, yMid)
                                lineTo(ex + r2, yMid)
                                quadraticTo(ex, yMid, ex, yMid + r2)
                                if (targetX > ex + 2.dp.toPx()) {
                                    val r3 = min(5.dp.toPx(), min((eyEnd - yMid - r2) * 0.5f, (targetX - ex) * 0.5f)).coerceAtLeast(1f)
                                    lineTo(ex, eyEnd - r3)
                                    quadraticTo(ex, eyEnd, ex + r3, eyEnd)
                                    lineTo(targetX, eyEnd)
                                } else {
                                    lineTo(ex, eyEnd)
                                }
                            } else {
                                moveTo(ex, eyStart)
                                if (targetX > ex + 2.dp.toPx()) {
                                    val r = min(5.dp.toPx(), min((eyEnd - eyStart) * 0.5f, (targetX - ex) * 0.5f)).coerceAtLeast(1f)
                                    lineTo(ex, eyEnd - r)
                                    quadraticTo(ex, eyEnd, ex + r, eyEnd)
                                    lineTo(targetX, eyEnd)
                                } else {
                                    lineTo(ex, eyEnd)
                                }
                            }
                        }
                        drawPath(
                            path = elbowPath,
                            color = elbowColor,
                            style = Stroke(
                                width = 1.5.dp.toPx(),
                                cap = StrokeCap.Round,
                                pathEffect = dashEffect,
                            ),
                        )
                    },
                content = {
                    // Child legs.size: Row 1 leg pills
                    legs.forEach { lg ->
                        val rawLabel = TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)
                        val compactLabel = rawLabel.replace(Regex("""\s+"""), "")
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

                    // Child legs.size: Row 1 right-aligned probability
                    Text(
                        text = okPctTxt,
                        style = pctStyle,
                        color = cs.onSurface,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.semantics { contentDescription = legA11y },
                    )

                    // Child legs.size + 1: Row 2 fallback left content (+wait + pills, compacting with +N only if tight)
                    FallbackLegsRow(
                        waitText = waitText,
                        visibleItems = visibleFbItems,
                        hiddenCount = hiddenFbCount,
                        compactPills = compactFbPills,
                        waitStyle = waitStyle,
                        pillStyle = fbPillStyle,
                        badgeStyle = badgeStyle,
                        modifier = if (isInteractive) Modifier.semantics { hideFromAccessibility() } else Modifier,
                    )

                    // Child legs.size + 2: Row 2 right-aligned probability + optional chevron affordance
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(2.dp),
                        modifier = if (isInteractive) Modifier.semantics { hideFromAccessibility() } else Modifier,
                    ) {
                        Text(
                            text = fbPctTxt,
                            style = pctStyle,
                            color = fbPctColor,
                            maxLines = 1,
                            softWrap = false,
                        )
                        if (isInteractive) {
                            Icon(
                                imageVector = if (fbExpanded) RtrIcons.ExpandLess else RtrIcons.ExpandMore,
                                contentDescription = null,
                                tint = if (fbExpanded) cs.primary else cs.onSurfaceVariant,
                                modifier = Modifier.size(13.dp),
                            )
                        }
                    }

                    // Child legs.size + 3: Row 2 full-width clickable overlay ON TOP of Row 2 visuals
                    // so tapping pills/wait/pct/whitespace always toggles Plan B (never bubbles to Plan A).
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .then(
                                if (onToggleFb != null) {
                                    Modifier.clickable(
                                        role = Role.Button,
                                        onClick = onToggleFb,
                                    )
                                } else {
                                    Modifier
                                }
                            )
                            .semantics {
                                contentDescription = fbA11y
                                if (onToggleFb != null) {
                                    stateDescription = if (fbExpanded) "Expanded" else "Collapsed"
                                }
                            },
                    )
                },
            ) { measurables, constraints ->
                val nLegs = legs.size
                val innerW = (constraints.maxWidth - sidePadPx * 2).coerceAtLeast(1)
                val loose = Constraints(minWidth = 0, maxWidth = innerW)

                val okPctP = measurables[nLegs].measure(loose)
                val fbRightP = measurables[nLegs + 2].measure(loose)
                val rightColW = max(okPctP.width + chevronReservePx, fbRightP.width)
                val chainW = (innerW - rightColW - pctGapPx).coerceAtLeast(1)

                // Measure each leg pill exactly once using intrinsic widths to cap proportionally if tight.
                val natLegWs = (0 until nLegs).map { i ->
                    measurables[i].maxIntrinsicWidth(Constraints.Infinity).coerceIn(1, chainW)
                }
                val minTotalGaps = max(0, nLegs - 1) * minDashPx
                val natLegSum = natLegWs.sum()
                val legPs = if (natLegSum + minTotalGaps <= chainW) {
                    (0 until nLegs).map { i -> measurables[i].measure(Constraints(0, chainW)) }
                } else {
                    val tightDash = min(minDashPx, max(4, (chainW / max(1, nLegs * 6))))
                    val availForPills = (chainW - max(0, nLegs - 1) * tightDash).coerceAtLeast(nLegs)
                    // Water-fill allocate so short pills (e.g. "S3") keep their natural width instead of collapsing to "...".
                    val caps = IntArray(nLegs) { natLegWs[it] }
                    var remaining = availForPills
                    val active = BooleanArray(nLegs) { true }
                    while (true) {
                        val activeIdxs = (0 until nLegs).filter { active[it] }
                        if (activeIdxs.isEmpty()) break
                        val fairShare = max(1, remaining / activeIdxs.size)
                        var lockedAny = false
                        for (idx in activeIdxs) {
                            if (natLegWs[idx] <= fairShare) {
                                caps[idx] = natLegWs[idx]
                                remaining = (remaining - natLegWs[idx]).coerceAtLeast(0)
                                active[idx] = false
                                lockedAny = true
                            }
                        }
                        if (!lockedAny) {
                            val activeNatSum = max(1, activeIdxs.sumOf { natLegWs[it] })
                            var used = 0
                            activeIdxs.forEachIndexed { pos, idx ->
                                val share = if (pos == activeIdxs.lastIndex) {
                                    (remaining - used).coerceAtLeast(1)
                                } else {
                                    max(1, (natLegWs[idx].toLong() * remaining / activeNatSum).toInt())
                                }
                                caps[idx] = share
                                used += share
                            }
                            break
                        }
                    }
                    (0 until nLegs).map { i ->
                        measurables[i].measure(Constraints(0, max(1, caps[i])))
                    }
                }

                val row1H = max(legPs.maxOfOrNull { it.height } ?: 0, okPctP.height)
                val legSum = legPs.sumOf { it.width }
                val gapCount = max(0, nLegs - 1)
                val slack = (chainW - legSum).coerceAtLeast(0)
                val minGap = if (gapCount > 0) min(minDashPx, slack / gapCount) else 0
                val extraSlack = (slack - minGap * gapCount).coerceAtLeast(0)
                val weightSum = max(1f, connectorWeights.take(gapCount).sum())

                val xs = IntArray(nLegs)
                val ws = IntArray(nLegs)
                var cursor = sidePadPx
                for (i in 0 until nLegs) {
                    xs[i] = cursor
                    ws[i] = legPs[i].width
                    cursor += ws[i]
                    if (i < gapCount) {
                        val wFrac = (connectorWeights.getOrNull(i) ?: 10f) / weightSum
                        val gW = if (i == gapCount - 1) {
                            (sidePadPx + chainW - legPs.drop(i + 1).sumOf { it.width } - cursor).coerceAtLeast(minGap)
                        } else {
                            minGap + (extraSlack * wFrac).roundToInt()
                        }
                        cursor += gW
                    }
                }

                // Measure Row 2 fallback left content, capped so it fits inside chainW after elbow.
                val minElbowX = sidePadPx + 2.dp.roundToPx()
                val maxFbLeftW = (sidePadPx + chainW - minElbowX - elbowWPx - elbowGapPx).coerceAtLeast(1)
                val fbLeftP = measurables[nLegs + 1].measure(Constraints(0, maxFbLeftW))
                val row2ContentH = max(fbLeftP.height, fbRightP.height)
                val row2BoxH = max(fbTouchMinHPx, row2ContentH + padBottomPx)
                val hitP = measurables[nLegs + 3].measure(
                    Constraints.fixed(constraints.maxWidth, row2BoxH),
                )

                // Dynamically anchor elbow under split leg, sliding left if needed so Row 2 never clips.
                val safeSplit = splitIdx.coerceIn(0, nLegs - 1)
                val splitLeft = xs[safeSplit]
                val splitRight = xs[safeSplit] + ws[safeSplit]
                val idealElbowX = (splitRight - 3.dp.roundToPx()).coerceAtLeast(splitLeft + 4.dp.roundToPx())
                val maxElbowX = (sidePadPx + chainW - elbowWPx - elbowGapPx - fbLeftP.width).coerceAtLeast(minElbowX)
                val elbowX = min(idealElbowX, maxElbowX)
                val fbLeftX = (elbowX + elbowWPx + elbowGapPx).coerceAtMost(sidePadPx + chainW - fbLeftP.width)

                val row1Top = padTopPx
                val row1Bottom = row1Top + row1H
                val splitLegH = legPs[safeSplit].height
                val splitLegBottom = row1Top + (row1H + splitLegH) / 2f
                val row2Top = row1Bottom + rowGapPx
                val totalH = row2Top + row2BoxH

                geom.legXs = xs
                geom.legWs = ws
                geom.row1Top = row1Top
                geom.row1Bottom = row1Bottom
                geom.splitLegBottom = splitLegBottom
                geom.row1MidY = row1Top + row1H / 2f
                geom.row2MidY = row2Top + row2BoxH / 2f
                geom.splitAnchorX = idealElbowX.toFloat()
                geom.elbowX = elbowX.toFloat()
                geom.fbContentLeft = fbLeftX.toFloat()
                geom.ready = true

                layout(constraints.maxWidth, totalH) {
                    for (i in 0 until nLegs) {
                        legPs[i].placeRelative(xs[i], row1Top + (row1H - legPs[i].height) / 2)
                    }
                    okPctP.placeRelative(
                        x = constraints.maxWidth - sidePadPx - chevronReservePx - okPctP.width,
                        y = row1Top + (row1H - okPctP.height) / 2,
                    )
                    fbLeftP.placeRelative(fbLeftX, row2Top + (row2BoxH - fbLeftP.height) / 2)
                    fbRightP.placeRelative(
                        x = constraints.maxWidth - sidePadPx - fbRightP.width,
                        y = row2Top + (row2BoxH - fbRightP.height) / 2,
                    )
                    hitP.placeRelative(0, row2Top)
                }
            }
        }
    }
}
