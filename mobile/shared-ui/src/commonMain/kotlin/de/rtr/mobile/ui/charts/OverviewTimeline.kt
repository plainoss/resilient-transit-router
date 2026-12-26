package de.rtr.mobile.ui.charts

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import de.rtr.mobile.domain.LegInfo
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RiskLevel
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.ui.theme.LocalRtrColors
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
) {
    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val textMeasurer = rememberTextMeasurer()
    val fontScale = max(1f, LocalDensity.current.fontScale)

    val effDep = PlannerDomain.itinEffDep(itinerary)
    val effArr = PlannerDomain.itinEffArr(itinerary)
    val fb = if (PlannerDomain.isItineraryCanceled(itinerary)) null else PlannerDomain.topFallbackOf(itinerary)
    val fbStayOnBoard = fb != null && PlannerDomain.isStayOnBoardFallback(
        itinerary.legs.firstOrNull { l -> l.tripId == fb.incTripId },
        fb.option,
    )
    val whEnd = fb?.let { it.option.expectedFinalArrMin.roundToInt().toDouble() } ?: 0.0
    val slip = fb?.let { whEnd - effArr } ?: 0.0
    val jp = fb?.let { it.option.jointProb ?: it.option.triggerProb ?: 0.0 } ?: 0.0
    val isHotRisk = (jp >= 0.25 && slip >= 50.0) || PlannerDomain.hasUnabsorbedChronicTrain(itinerary)
    val whColor = if (isHotRisk) rtrColors.bad else cs.onSurfaceVariant

    val a11yDesc = remember(itinerary.id, itinerary.legs, fb) {
        val legSummary = itinerary.legs.joinToString(", ") { lg ->
            val lbl = TransitProductHelper.formatTrainLabel(lg.routeShort, lg.trainCat)
            val d = PlannerDomain.legEstArrDelay(lg)
            if (lg.liveCanceled) "$lbl canceled" else if (d > 0) "$lbl +${d}m" else lbl
        }
        val fbNote = fb?.let {
            " Fallback: " + PlannerDomain.formatOverviewFallbackLabel(
                itinerary, effArr, effDep, it.option, jp, prefixFallback = false, stayOnBoard = fbStayOnBoard
            )
        }.orEmpty()
        "Timeline: $legSummary.$fbNote"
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
    val whiskerY = barY + barH + if (hasSecondLane) 19.5f else 15f
    val svgH = if (fb != null) {
        whiskerY + 6f
    } else {
        barY + barH + if (hasSecondLane) 13.5f else if (hasAnyOverrun) 9f else 4f
    }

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

            // Fallback whisker
            if (fb != null) {
                val fbLegIdx = itinerary.legs.indexOfFirst { lg ->
                    PlannerDomain.legEffArr(lg) == fb.splitArr
                }
                val sx = if (fbLegIdx >= 0) {
                    min(endCap, max(xFn(fb.splitArr), legGeoms[fbLegIdx].x1 + legGeoms[fbLegIdx].drawW))
                } else {
                    xFn(fb.splitArr)
                }
                val rawEx = xFn(whEnd)
                val ex = min(endCap, max(sx + 6f, rawEx))
                val path = Path().apply {
                    moveTo(px(sx), py(barY + barH))
                    lineTo(px(sx), py(whiskerY))
                    lineTo(px(ex), py(whiskerY))
                }
                drawPath(
                    path = path,
                    color = whColor,
                    style = Stroke(
                        width = 1.5f * syScale,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(3f * sxScale, 2f * sxScale)),
                    ),
                )
                if (isTailWarped && ex - sx >= 28f) {
                    val mx = (sx + ex) / 2f
                    drawRoundRect(
                        color = warpMaskColor ?: rtrColors.cardSurface,
                        topLeft = Offset(px(mx - 7f), py(whiskerY - 5f)),
                        size = Size(px(14f), py(10f)),
                        cornerRadius = CornerRadius(px(2f), py(2f)),
                    )
                    val wStyle = TextStyle(color = whColor, fontSize = 9.5.sp, fontWeight = FontWeight.Bold)
                    val wm = textMeasurer.measure("//", style = wStyle)
                    drawText(
                        textLayoutResult = wm,
                        topLeft = Offset(px(mx) - wm.size.width / 2f, py(whiskerY) - wm.size.height / 2f),
                    )
                }
                drawCircle(
                    color = whColor,
                    radius = 3f * syScale,
                    center = Offset(px(ex), py(whiskerY)),
                )
            }
        }

        if (fb != null) {
            Text(
                text = PlannerDomain.formatOverviewFallbackLabel(
                    it = itinerary,
                    effArr = effArr,
                    effDep = effDep,
                    fb = fb.option,
                    jp = jp,
                    prefixFallback = true,
                    stayOnBoard = fbStayOnBoard,
                ),
                style = MaterialTheme.typography.bodySmall,
                color = whColor,
                modifier = Modifier.padding(top = 2.dp),
            )
        }
    }
}
