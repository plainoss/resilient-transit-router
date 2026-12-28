package de.rtr.mobile.ui.charts

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.CascadeScenario
import de.rtr.mobile.domain.CascadeSeg
import de.rtr.mobile.domain.ForecastDomain
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

private data class WarpSegment(
    val a: Double,
    val b: Double,
    val wt: Double,
    var x1: Float = 0f,
    var x2: Float = 0f,
)

private data class WarpMapperResult(
    val xFn: (Double) -> Float,
    val warpZones: List<Double>,
    val maxT: Double,
)

private fun buildWarpMapper(
    vis: List<CascadeScenario>,
    vbW: Float,
    pad: Float,
    baseMarks: List<Double>,
): WarpMapperResult {
    val knots = ArrayList<Double>(baseMarks)
    for (sc in vis) {
        sc.branchMin?.let { knots.add(it) }
        for (s in sc.segs) {
            if (!s.dim) {
                knots.add(s.a)
                knots.add(s.b)
            }
        }
    }
    val uniq = knots.filter { it.isFinite() }.distinct().sorted()
    if (uniq.size < 2) {
        val t0 = uniq.firstOrNull() ?: 0.0
        return WarpMapperResult(xFn = { pad }, warpZones = emptyList(), maxT = t0 + 30.0)
    }

    val segs = ArrayList<WarpSegment>()
    val warpZones = ArrayList<Double>()
    for (i in 0 until uniq.size - 1) {
        val a = uniq[i]
        val b = uniq[i + 1]
        val dt = b - a
        if (dt <= 0.0) continue
        val isWaitOnly = !vis.any { sc -> sc.segs.any { s -> !s.dim && s.a <= a && s.b >= b } }
        var wt = dt
        if (isWaitOnly && dt >= 40.0) {
            wt = 11.0 + sqrt(dt)
            warpZones.add((a + b) / 2.0)
        } else if (dt <= 16.0) {
            wt = max(dt, 14.0)
        }
        segs.add(WarpSegment(a, b, wt))
    }

    val totW = max(1.0, segs.sumOf { it.wt })
    val usW = max(40f, vbW - pad * 2f)
    var cx = pad
    for (s in segs) {
        s.x1 = cx
        s.x2 = cx + ((s.wt / totW) * usW).toFloat()
        cx = s.x2
    }

    val xFn: (Double) -> Float = { m ->
        if (m <= segs.first().a) {
            pad
        } else {
            var res = vbW - pad
            for (s in segs) {
                if (m <= s.b) {
                    res = s.x1 + (((m - s.a) / max(0.01, s.b - s.a)) * (s.x2 - s.x1)).toFloat()
                    break
                }
            }
            res
        }
    }
    return WarpMapperResult(xFn = xFn, warpZones = warpZones, maxT = uniq.last())
}

private data class DrawCascadeSeg(
    val seg: CascadeSeg,
    var x1: Float,
    var x2: Float,
    var sw: Float,
)

@Composable
fun CascadeSection(
    itinerary: ResilientItinerary,
    scenarios: List<CascadeScenario>,
    selectedCaseId: String,
    onSelectCase: (String) -> Unit,
    showRare: Boolean,
    onToggleRare: () -> Unit,
    showDelayShadows: Boolean,
    modifier: Modifier = Modifier,
) {
    val nonRare = remember(scenarios) { scenarios.filter { !it.isRare }.toMutableList() }
    val rareScens = remember(scenarios) { scenarios.filter { it.isRare }.toMutableList() }
    if (nonRare.size <= 1 && rareScens.isNotEmpty()) {
        nonRare.add(rareScens.removeAt(0))
    }
    val rareSum = rareScens.sumOf { it.probVal }
    val rareSelected = rareScens.any { it.id == selectedCaseId }
    val visible = if (showRare || rareSelected) scenarios else nonRare

    if (scenarios.size <= 1 || (visible.size <= 1 && rareScens.isEmpty())) {
        return
    }

    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val textMeasurer = rememberTextMeasurer()
    val fontScale = max(1f, LocalDensity.current.fontScale)

    val activeSc = visible.firstOrNull { it.id == selectedCaseId } ?: visible.first()
    val effDep = PlannerDomain.itinEffDep(itinerary)
    val effArr = PlannerDomain.itinEffArr(itinerary)
    val planSchedArr = if (itinerary.hasDelayedEarlierCatch == true) effArr else itinerary.scheduledArrMin.toDouble()

    val vbW = 320f
    val padX = 8f
    val legMarks = itinerary.legs.map { PlannerDomain.legEffDep(it) }
    val warp = remember(visible, itinerary) {
        buildWarpMapper(visible, vbW, padX, listOf(effDep) + legMarks + listOf(planSchedArr))
    }

    val rawTicks = remember(visible, warp, effDep, planSchedArr) {
        (listOf(effDep) + legMarks + listOf(planSchedArr) + visible.filter { it.id != "A" }.map { it.arrMin.toDouble() })
            .distinct()
            .filter { it <= warp.maxT + 5.0 }
            .sorted()
    }
    val guides = remember(warp, effDep, planSchedArr) {
        (listOf(effDep) + legMarks + listOf(planSchedArr))
            .distinct()
            .filter { it <= warp.maxT + 2.0 }
            .sorted()
    }

    val planASegsLen = visible.firstOrNull()?.segs?.size ?: itinerary.legs.size
    val trunkPrefix = if (activeSc.id == "A") planASegsLen else (activeSc.keepPrefix ?: -1)

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(RtrTokens.CardRadius),
        color = rtrColors.cardSurface,
        border = BorderStroke(1.dp, rtrColors.cardBorder),
    ) {
        Column(modifier = Modifier.padding(RtrTokens.CardPadding)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    "Fallback scenarios",
                    style = MaterialTheme.typography.titleMedium,
                    modifier = Modifier.weight(1f).padding(end = 8.dp),
                )
                if (rareScens.isNotEmpty()) {
                    TextButton(
                        onClick = onToggleRare,
                        modifier = Modifier.defaultMinSize(minHeight = RtrTokens.CompactChipHeight),
                        contentPadding = RtrTokens.CompactChipPadding,
                    ) {
                        val txt = when {
                            showRare || rareSelected -> "Hide ${rareScens.size} rare"
                            rareSum == 0.0 -> "+${rareScens.size} rare"
                            else -> "+${rareScens.size} rare (${if (rareSum < 0.005) "<1%" else PlannerDomain.pct(rareSum)})"
                        }
                        Text(txt, style = MaterialTheme.typography.labelMedium.tnum(), maxLines = 1, softWrap = false)
                    }
                }
            }

            val hasAnyProb = itinerary.metrics.hasForecast == true || itinerary.metrics.probNoMissedTransfer != null
            val noteText = if (!hasAnyProb) {
                "Forecast unavailable — fallback odds are not shown."
            } else {
                val rest = ForecastDomain.uncoveredMass(scenarios.map { it.probVal })
                val over = scenarios.sumOf { it.probVal } - 1.0
                val base = "Cumulative % = chance of arriving by that option (+X% = that option alone); \"later\" = scheduled arrival minus Plan A's"
                when {
                    over > 0.03 -> "$base (scenarios overlap slightly: rounding or correlated delays)."
                    rest >= 0.02 -> "$base · other outcomes (cancellations etc.) ${PlannerDomain.pct(rest)}."
                    else -> "$base."
                }
            }
            Text(noteText, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)

            Spacer(Modifier.height(10.dp))

            // Quick-select horizontal scenario chips
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                for (sc in visible) {
                    val isSel = activeSc.id == sc.id
                    Surface(
                        onClick = { onSelectCase(sc.id) },
                        shape = RoundedCornerShape(RtrTokens.StripRadius),
                        color = if (isSel) cs.secondaryContainer else rtrColors.cardAltSurface,
                        border = BorderStroke(
                            width = 1.dp,
                            color = if (isSel) cs.primary else rtrColors.cardBorder,
                        ),
                    ) {
                        Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp)) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                if (isSel) {
                                    Icon(
                                        RtrIcons.Check,
                                        contentDescription = null,
                                        modifier = Modifier.size(14.dp),
                                        tint = cs.onSecondaryContainer,
                                    )
                                }
                                Text(
                                    text = sc.title,
                                    style = MaterialTheme.typography.labelMedium,
                                    color = if (isSel) cs.onSecondaryContainer else cs.onSurface,
                                    maxLines = 1,
                                    softWrap = false,
                                )
                                Text(
                                    text = PlannerDomain.formatCascadeProbLabel(sc, compact = true),
                                    style = MaterialTheme.typography.labelMedium.tnum(),
                                    color = cs.primary,
                                    maxLines = 1,
                                    softWrap = false,
                                )
                            }
                            Text(
                                text = PlannerDomain.formatCascadeChipSub(sc),
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = cs.onSurfaceVariant,
                                maxLines = 1,
                                softWrap = false,
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(10.dp))

            // Shared warp ruler
            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(max(20f, 16f * fontScale).dp),
            ) {
                val sx = size.width / vbW
                val warpIntervals = ArrayList<ClosedFloatingPointRange<Float>>(warp.warpZones.size)
                val warpStyle = TextStyle(color = rtrColors.warn, fontSize = 9.5.sp, fontWeight = FontWeight.Bold).tnum()
                for (wm in warp.warpZones) {
                    val m = textMeasurer.measure("//", style = warpStyle)
                    val maxLeft = (size.width - m.size.width).coerceAtLeast(0f)
                    val left = (warp.xFn(wm) * sx - m.size.width / 2f).coerceIn(0f, maxLeft)
                    drawText(m, topLeft = Offset(left, 2f))
                    warpIntervals.add((left - 4f * sx)..(left + m.size.width + 4f * sx))
                }

                var lastRight = -99f
                for (t in rawTicks) {
                    val x = min(vbW - 4f, max(4f, warp.xFn(t)))
                    val label = BerlinClock.fmtTime(t)
                    val clr = when {
                        t == effDep -> rtrColors.good
                        t == planSchedArr -> cs.primary
                        else -> cs.onSurfaceVariant
                    }
                    val style = TextStyle(
                        color = clr,
                        fontSize = 9.5.sp,
                        fontWeight = if (t == effDep || t == planSchedArr) FontWeight.SemiBold else FontWeight.Medium,
                    ).tnum()
                    val measured = textMeasurer.measure(label, style = style)
                    val xPx = x * sx
                    val rawLeft = when {
                        x > vbW - 36f -> xPx - measured.size.width
                        x < 36f -> xPx
                        else -> xPx - measured.size.width / 2f
                    }
                    val leftEdge = rawLeft.coerceIn(0f, (size.width - measured.size.width).coerceAtLeast(0f))
                    val rightEdge = leftEdge + measured.size.width
                    if (leftEdge < lastRight + 6f * density) continue
                    val hitsWarp = warpIntervals.any { wRange ->
                        rightEdge >= wRange.start && leftEdge <= wRange.endInclusive
                    }
                    if (hitsWarp) continue
                    lastRight = rightEdge
                    drawText(measured, topLeft = Offset(leftEdge, 2f))
                }
            }

            Spacer(Modifier.height(4.dp))

            // Scenario branch tree cards
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                for (sc in visible) {
                    val isSel = activeSc.id == sc.id
                    val isTrunk = sc.id == "A"
                    val isGreenArr = isTrunk || sc.delta == "On plan" || sc.delta == "Same arrival" || "earlier" in sc.delta
                    val segsSrc = if (isTrunk) sc.segs else sc.segs.filter { !it.dim }
                    val minActiveW = if (fontScale > 1.15f) 30f else 26f
                    val drawSegs = segsSrc.map { s ->
                        val x1 = warp.xFn(s.a)
                        val x2 = min(vbW - 2f, max(x1 + (if (s.dim) 18f else minActiveW), warp.xFn(s.b)))
                        DrawCascadeSeg(s, x1, x2, x2 - x1)
                    }.toMutableList()
                    for (i in 0 until drawSegs.size - 1) {
                        if (drawSegs[i].x2 > drawSegs[i + 1].x1 - 2f) {
                            drawSegs[i].x2 = max(drawSegs[i].x1 + 18f, drawSegs[i + 1].x1 - 2f)
                            drawSegs[i].sw = drawSegs[i].x2 - drawSegs[i].x1
                        }
                    }
                    val branchX = if (!isTrunk && sc.branchMin != null) warp.xFn(sc.branchMin!!) else null
                    val branchWaits = if (isTrunk) sc.waits else sc.waits.filter { !it.dim }

                    Surface(
                        onClick = { onSelectCase(sc.id) },
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        color = if (isSel) cs.secondaryContainer.copy(alpha = 0.55f) else rtrColors.cardAltSurface,
                        border = BorderStroke(
                            width = if (isSel) 1.5.dp else 1.dp,
                            color = if (isSel) cs.primary else rtrColors.cardBorder,
                        ),
                        modifier = Modifier
                            .fillMaxWidth()
                            .semantics {
                                val probA11y = if (sc.cumProb != null && !(sc.id == "A" && sc.cumProb == sc.prob)) {
                                    "${sc.cumProb} cumulative, ${sc.prob} chance"
                                } else {
                                    sc.prob
                                }
                                contentDescription = "${sc.title}, $probA11y, arrives ${BerlinClock.fmtTime(sc.arrMin)}, ${sc.delta}"
                            },
                    ) {
                        Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Row(
                                    modifier = Modifier.weight(1f).padding(end = 8.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                                ) {
                                    if (isSel) {
                                        Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(14.dp), tint = cs.primary)
                                    }
                                    Text(
                                        text = "${sc.title} · ${PlannerDomain.formatCascadeProbLabel(sc)}",
                                        style = MaterialTheme.typography.titleSmall.tnum(),
                                    )
                                }
                                Column(horizontalAlignment = Alignment.End) {
                                    Text(
                                        text = "${BerlinClock.fmtTime(sc.arrMin)} · ${sc.delta}",
                                        style = MaterialTheme.typography.labelMedium.tnum(),
                                        color = if (isGreenArr) rtrColors.good else cs.onSurface,
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                    if (sc.expArrMin != null) {
                                        Text(
                                            text = "~${BerlinClock.fmtTime(sc.expArrMin!!)} exp.",
                                            style = MaterialTheme.typography.bodySmall.tnum(),
                                            color = cs.onSurfaceVariant,
                                            maxLines = 1,
                                            softWrap = false,
                                        )
                                    }
                                }
                            }

                            Spacer(Modifier.height(4.dp))

                            Canvas(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(40.dp),
                            ) {
                                val sx = size.width / vbW
                                val sy = size.height / 40f
                                val cy = 23f * sy
                                val pillH = 21f * sy
                                val pillR = 6.5f * sy

                                for (gm in guides) {
                                    val gx = warp.xFn(gm) * sx
                                    drawLine(
                                        color = cs.outlineVariant.copy(alpha = 0.7f),
                                        start = Offset(gx, 0f),
                                        end = Offset(gx, size.height),
                                        strokeWidth = 1f * sy,
                                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(2f * sx, 2f * sx)),
                                    )
                                }

                                val firstActive = drawSegs.firstOrNull()
                                if (branchX != null && firstActive != null) {
                                    val p = Path().apply {
                                        moveTo(branchX * sx, 1f * sy)
                                        lineTo(branchX * sx, cy)
                                        lineTo(firstActive.x1 * sx, cy)
                                    }
                                    drawPath(
                                        path = p,
                                        color = cs.primary.copy(alpha = 0.85f),
                                        style = Stroke(
                                            width = 1.4f * sy,
                                            pathEffect = PathEffect.dashPathEffect(floatArrayOf(3f * sx, 2f * sx)),
                                        ),
                                    )
                                }

                                for (w in branchWaits) {
                                    val prev = drawSegs.firstOrNull { abs(it.seg.b - w.a) < 1.0 }
                                    val wx1 = (prev?.x2 ?: warp.xFn(w.a)) * sx
                                    val wx2 = warp.xFn(w.b) * sx
                                    if (wx2 <= wx1 + 4f * sx) continue
                                    val clr = if (w.err) rtrColors.bad else cs.onSurfaceVariant
                                    drawLine(
                                        color = clr,
                                        start = Offset(wx1, cy),
                                        end = Offset(wx2, cy),
                                        strokeWidth = 1.4f * sy,
                                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(2f * sx, 2f * sx)),
                                    )
                                    if (w.txt.isNotEmpty() && (wx2 - wx1) >= 26f * sx) {
                                        val m = textMeasurer.measure(
                                            w.txt,
                                            style = TextStyle(color = clr, fontSize = 9.sp, fontWeight = FontWeight.Medium),
                                        )
                                        drawText(
                                            textLayoutResult = m,
                                            topLeft = Offset((wx1 + wx2) / 2f - m.size.width / 2f, cy - pillH / 2f - m.size.height - 1f),
                                        )
                                    }
                                }

                                drawSegs.forEachIndexed { idx, ds ->
                                    val s = ds.seg
                                    val prod = rtrColors.productColors(TransitProductHelper.classifyTransitProduct(s.t))
                                    val hl = if (isTrunk && trunkPrefix >= 0) {
                                        if (idx < trunkPrefix) 1f else 0.35f
                                    } else if (s.dim) {
                                        0.35f
                                    } else {
                                        1f
                                    }
                                    val compactTxt = s.t.replace(Regex("""\s+"""), "")
                                    val lbl = if (ds.sw >= 44f) s.t else compactTxt
                                    val ov = if (isTrunk && showDelayShadows) s.overrun else 0
                                    val ovEnd = if (ov >= 4) min(vbW - 2f, ds.x2 + min(18f, ov.toFloat())) else 0f
                                    val pillLeftPx = ds.x1 * sx
                                    val pillTopPx = cy - pillH / 2f
                                    val pillPxW = ds.sw * sx
                                    val pillPxH = pillH

                                    drawRoundRect(
                                        color = prod.bg.copy(alpha = hl),
                                        topLeft = Offset(pillLeftPx, pillTopPx),
                                        size = Size(pillPxW, pillPxH),
                                        cornerRadius = CornerRadius(pillR, pillR),
                                    )
                                    if (ov >= 4 && ovEnd > ds.x2) {
                                        drawLine(
                                            color = if (ov >= 12) rtrColors.bad else rtrColors.warn,
                                            start = Offset(ds.x2 * sx, cy + pillH / 2f + 2.5f * sy),
                                            end = Offset(ovEnd * sx, cy + pillH / 2f + 2.5f * sy),
                                            strokeWidth = 2.3f * sy,
                                            cap = StrokeCap.Round,
                                        )
                                    }
                                    val fgColor = prod.fg.copy(alpha = if (hl < 1f) 0.72f else 1f)
                                    val maxTextW = pillPxW - 4f * density
                                    val candidates = buildList {
                                        add(lbl to 10.sp)
                                        add(lbl to 8.5.sp)
                                        if (compactTxt != lbl) {
                                            add(compactTxt to 9.sp)
                                        }
                                        add(compactTxt to 8.sp)
                                    }
                                    var fittedResult: TextLayoutResult? = null
                                    for ((candText, candSize) in candidates) {
                                        val m = textMeasurer.measure(
                                            candText,
                                            style = TextStyle(
                                                color = fgColor,
                                                fontSize = candSize,
                                                fontWeight = FontWeight.Bold,
                                            ).tnum(),
                                        )
                                        if (m.size.width <= maxTextW && m.size.height <= pillPxH) {
                                            fittedResult = m
                                            break
                                        }
                                    }
                                    if (fittedResult != null) {
                                        clipRect(
                                            left = pillLeftPx,
                                            top = pillTopPx,
                                            right = pillLeftPx + pillPxW,
                                            bottom = pillTopPx + pillPxH,
                                        ) {
                                            drawText(
                                                textLayoutResult = fittedResult,
                                                topLeft = Offset(
                                                    pillLeftPx + pillPxW / 2f - fittedResult.size.width / 2f,
                                                    cy - fittedResult.size.height / 2f,
                                                ),
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Spacer(Modifier.height(8.dp))
            Text(activeSc.impact, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
        }
    }
}
