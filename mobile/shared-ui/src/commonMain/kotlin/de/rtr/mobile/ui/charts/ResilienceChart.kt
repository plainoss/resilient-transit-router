package de.rtr.mobile.ui.charts

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.FilterChip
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.ForecastDomain
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.ResilientItinerary
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.ui.components.RtrCompactPillButton
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ResilienceChart(
    data: RouteApiResponse,
    onSelectDep: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val itins = remember(data.itineraries) {
        data.itineraries.filter { !PlannerDomain.isItineraryCanceled(it) }
    }
    if (itins.isEmpty()) return

    val rtrColors = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val textMeasurer = rememberTextMeasurer()

    var allWhiskers by remember { mutableStateOf(false) }
    var selectedId by remember(data.bestTradeoffId) { mutableStateOf(data.bestTradeoffId) }

    val dlMode = data.deadlineMin != null
    val dlStr = if (dlMode && data.deadlineMin != null) BerlinClock.fmtTime(data.deadlineMin!!) else ""
    val hasAnyForecast = itins.any {
        it.metrics.hasForecast == true || it.metrics.expectedDurationMin != null || it.metrics.cvar90DurationMin != null
    }
    val topTierCount = itins.count { PlannerDomain.isTopTier(it) }
    val rawParetoCount = itins.count { it.metrics.isParetoOptimal }
    val paretoCount = if (hasAnyForecast) { if (topTierCount > 0) topTierCount else rawParetoCount } else 0

    val rawMin = max(
        0.0,
        min(
            itins.minOf { PlannerDomain.itinEffDur(it) },
            data.fastestExpectedDurationMin ?: 9999.0,
        ) - 10.0,
    )
    val sortedCvars = itins.map { it.metrics.cvar90DurationMin ?: PlannerDomain.itinEffDur(it) }.sorted()
    val p85Cvar = sortedCvars[min(sortedCvars.lastIndex, (sortedCvars.size * 0.85).toInt())]
    val rawMax = sortedCvars.last()
    val smartCap = max((data.fastestExpectedDurationMin ?: rawMin) + 135.0, p85Cvar + 20.0)
    val targetMax = min(rawMax + 10.0, smartCap)
    val span = max(45.0, targetMax - rawMin)
    val yCandidates = intArrayOf(15, 30, 60, 120, 180, 240, 360, 480, 720, 960)
    val step = yCandidates.firstOrNull { span / it <= 5.0 } ?: yCandidates.last()
    val minDur = max(0, (floor(rawMin / step) * step).toInt())
    val maxDur = max(minDur + step * 2, (ceil(targetMax / step) * step).toInt())

    val firstDep = itins.minOf { it.depMin }
    val lastDep = itins.maxOf { it.depMin }
    val minDep = if (firstDep > 360) max(300, (floor((firstDep - 15) / 30.0) * 30).toInt()) else min(firstDep, 300)
    val maxDep = max(lastDep + 15, minDep + 60)

    val yTicks = remember(minDur, maxDur, step) {
        buildList {
            var d = minDur
            while (d <= maxDur) {
                add(d)
                d += step
            }
        }
    }
    val spanMin = maxDep - minDep
    val tickStep = when {
        spanMin <= 240 -> 60
        spanMin <= 480 -> 120
        spanMin <= 960 -> 240
        else -> 240
    }
    val xTicks = remember(minDep, maxDep, tickStep) {
        buildList {
            var m = (ceil(minDep.toDouble() / tickStep) * tickStep).toInt()
            while (m <= maxDep) {
                add(m)
                m += tickStep
            }
        }
    }

    val activeIt: ResilientItinerary? = (selectedId?.let { id -> itins.firstOrNull { it.id == id } })
        ?: (data.bestTradeoffId?.let { id -> itins.firstOrNull { it.id == id } })
        ?: itins.firstOrNull()

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(RtrTokens.CardRadius),
        color = rtrColors.cardSurface,
        border = BorderStroke(1.dp, rtrColors.cardBorder),
    ) {
        Column(modifier = Modifier.padding(RtrTokens.CardPadding)) {
            val density = LocalDensity.current
            val fontScaleHdr = max(1f, density.fontScale)
            val subtitle = buildString {
                if (dlMode) append("Deadline ≤ $dlStr")
                else if (data.fastestExpectedDurationMin != null) append("Fast target ≤ ${BerlinClock.fmtDur(data.fastestExpectedDurationMin!! + 20.0).replace(' ', '\u00A0')}")
                else append("Scheduled duration")
                append(" · ")
                append(if (hasAnyForecast) "$paretoCount/${itins.size} frontier" else "${itins.size} scheduled")
            }
            BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
                val stackChip = maxWidth < 280.dp
                val separateSubtitle = !stackChip && maxWidth < 340.dp && fontScaleHdr >= 1.25f
                if (stackChip) {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Column(modifier = Modifier.fillMaxWidth()) {
                            Text("24h reliability profile", style = MaterialTheme.typography.titleMedium)
                            Text(subtitle, style = MaterialTheme.typography.bodySmall.tnum(), color = cs.onSurfaceVariant)
                        }
                        FilterChip(
                            selected = allWhiskers && hasAnyForecast,
                            enabled = hasAnyForecast,
                            onClick = { allWhiskers = !allWhiskers },
                            leadingIcon = if (allWhiskers && hasAnyForecast) {
                                { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                            } else null,
                            label = { Text("All whiskers", maxLines = 1, softWrap = false) },
                        )
                    }
                } else if (separateSubtitle) {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                "24h reliability profile",
                                style = MaterialTheme.typography.titleMedium,
                                modifier = Modifier.weight(1f),
                            )
                            Spacer(Modifier.width(8.dp))
                            FilterChip(
                                selected = allWhiskers && hasAnyForecast,
                                enabled = hasAnyForecast,
                                onClick = { allWhiskers = !allWhiskers },
                                leadingIcon = if (allWhiskers && hasAnyForecast) {
                                    { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                                } else null,
                                label = { Text("All whiskers", maxLines = 1, softWrap = false) },
                            )
                        }
                        Text(
                            subtitle,
                            style = MaterialTheme.typography.bodySmall.tnum(),
                            color = cs.onSurfaceVariant,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("24h reliability profile", style = MaterialTheme.typography.titleMedium)
                            Text(subtitle, style = MaterialTheme.typography.bodySmall.tnum(), color = cs.onSurfaceVariant)
                        }
                        Spacer(Modifier.width(8.dp))
                        FilterChip(
                            selected = allWhiskers && hasAnyForecast,
                            enabled = hasAnyForecast,
                            onClick = { allWhiskers = !allWhiskers },
                            leadingIcon = if (allWhiskers && hasAnyForecast) {
                                { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                            } else null,
                            label = { Text("All whiskers", maxLines = 1, softWrap = false) },
                        )
                    }
                }
            }

            Spacer(Modifier.height(8.dp))

            val yAxisStyle = TextStyle(color = cs.onSurfaceVariant, fontSize = 10.sp).tnum()
            val maxYLabelPx = yTicks.maxOfOrNull { dur ->
                textMeasurer.measure(BerlinClock.fmtDur(dur), style = yAxisStyle).size.width
            } ?: 0
            val maxYLabelDp = with(density) { maxYLabelPx.toDp().value }
            val padLeft = max(54f * fontScaleHdr, maxYLabelDp + 10f)
            val padRight = 12f
            val padTop = 14f
            val padBottom = 24f * fontScaleHdr

            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(200.dp)
                    .semantics {
                        contentDescription = "24-hour departure resilience scatter chart with ${itins.size} connections. Tap to inspect."
                    }
                    .pointerInput(itins, minDep, maxDep, padLeft) {
                        detectTapGestures { offset ->
                            val d = this.density
                            val pl = padLeft * d
                            val pr = padRight * d
                            val pw = max(1f, size.width - pl - pr)
                            var best: ResilientItinerary? = null
                            var bestDist = Float.POSITIVE_INFINITY
                            for (it in itins) {
                                val ix = pl + ((it.depMin - minDep).toFloat() / max(1, maxDep - minDep)) * pw
                                val dist = abs(ix - offset.x)
                                if (dist < bestDist) {
                                    bestDist = dist
                                    best = it
                                }
                            }
                            if (best != null) {
                                if (best.id == activeIt?.id) {
                                    onSelectDep(best.id)
                                } else {
                                    selectedId = best.id
                                }
                            }
                        }
                    },
            ) {
                val pl = padLeft * this.density
                val pr = padRight * this.density
                val pt = padTop * this.density
                val pb = padBottom * this.density
                val pw = max(1f, size.width - pl - pr)
                val ph = max(1f, size.height - pt - pb)

                fun xOf(d: Int): Float = pl + ((d - minDep).toFloat() / max(1, maxDep - minDep)) * pw
                fun yOf(dur: Double): Float = pt + ph - (((dur - minDur) / max(1, maxDur - minDur)).toFloat()) * ph

                // Fast band
                val fastestExp = data.fastestExpectedDurationMin
                if (!dlMode && fastestExp != null && fastestExp > 0.0) {
                    val yTop = yOf(min(maxDur.toDouble(), fastestExp + 20.0))
                    val yBot = yOf(max(minDur.toDouble(), fastestExp))
                    drawRect(
                        color = rtrColors.good.copy(alpha = 0.10f),
                        topLeft = Offset(pl, yTop),
                        size = Size(pw, max(4f, yBot - yTop)),
                    )
                    drawLine(
                        color = rtrColors.good.copy(alpha = 0.70f),
                        start = Offset(pl, yTop),
                        end = Offset(size.width - pr, yTop),
                        strokeWidth = 1.2f * this.density,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(4f * this.density, 4f * this.density)),
                    )
                }

                // Y ticks
                for (dur in yTicks) {
                    val y = yOf(dur.toDouble())
                    drawLine(
                        color = cs.outlineVariant.copy(alpha = 0.35f),
                        start = Offset(pl, y),
                        end = Offset(size.width - pr, y),
                        strokeWidth = 1f,
                    )
                    val label = BerlinClock.fmtDur(dur)
                    val m = textMeasurer.measure(label, style = yAxisStyle)
                    drawText(
                        textLayoutResult = m,
                        topLeft = Offset(pl - 6f * this.density - m.size.width, y - m.size.height / 2f),
                    )
                }

                // X ticks
                for (m in xTicks) {
                    val x = xOf(m)
                    if (x < pl + 12f * this.density || x > size.width - pr - 12f * this.density) continue
                    drawLine(
                        color = cs.outlineVariant.copy(alpha = 0.25f),
                        start = Offset(x, pt),
                        end = Offset(x, size.height - pb),
                        strokeWidth = 1f,
                    )
                    val lbl = BerlinClock.fmtTime(m).replace("+1d ", "")
                    val tm = textMeasurer.measure(
                        lbl,
                        style = TextStyle(color = cs.onSurfaceVariant, fontSize = 10.5.sp).tnum(),
                    )
                    drawText(
                        textLayoutResult = tm,
                        topLeft = Offset(x - tm.size.width / 2f, size.height - pb + 4f * this.density),
                    )
                }

                // Points & whiskers
                for (it in itins) {
                    val isBest = it.id == data.bestTradeoffId
                    val isTop = PlannerDomain.isTopTier(it)
                    val isSel = it.id == activeIt?.id
                    val showW = (allWhiskers && hasAnyForecast) || isBest || isTop || isSel
                    val x = xOf(it.depMin)
                    val effDur = PlannerDomain.itinEffDur(it)
                    val yExp = yOf(min(maxDur.toDouble(), max(minDur.toDouble(), it.metrics.expectedDurationMin ?: effDur)))
                    val y10 = yOf(min(maxDur.toDouble(), max(minDur.toDouble(), it.metrics.p10DurationMin ?: effDur)))
                    val yCvar = yOf(min(maxDur.toDouble(), it.metrics.cvar90DurationMin ?: effDur))
                    val ySched = yOf(min(maxDur.toDouble(), max(minDur.toDouble(), effDur)))
                    val tone = PlannerDomain.targetTone(PlannerDomain.targetProb(it, data))
                    val col = rtrColors.toneColor(tone, cs.primary, cs.onSurfaceVariant)

                    if (showW) {
                        drawLine(
                            color = col.copy(alpha = 0.72f),
                            start = Offset(x, yCvar),
                            end = Offset(x, y10),
                            strokeWidth = (if (isBest || isSel) 2.4f else 1.6f) * this.density,
                        )
                        drawLine(
                            color = col,
                            start = Offset(x - 3.5f * this.density, yCvar),
                            end = Offset(x + 3.5f * this.density, yCvar),
                            strokeWidth = 1.8f * this.density,
                        )
                        drawCircle(
                            color = rtrColors.cardSurface,
                            radius = 2.6f * this.density,
                            center = Offset(x, ySched),
                        )
                        drawCircle(
                            color = cs.onSurfaceVariant,
                            radius = 2.6f * this.density,
                            center = Offset(x, ySched),
                            style = Stroke(width = 1.2f * this.density),
                        )
                    }
                    val r = when {
                        isSel -> 5.8f
                        isBest -> 5.5f
                        isTop -> 4.4f
                        else -> 2.8f
                    } * this.density
                    drawCircle(
                        color = col.copy(alpha = if (showW) 1f else 0.45f),
                        radius = r,
                        center = Offset(x, yExp),
                    )
                    if (isSel || isBest || isTop) {
                        drawCircle(
                            color = if (isSel || isBest) cs.primary else rtrColors.cardSurface,
                            radius = r,
                            center = Offset(x, yExp),
                            style = Stroke(width = (if (isSel || isBest) 2.2f else 1.4f) * this.density),
                        )
                    }
                }
            }

            Spacer(Modifier.height(4.dp))
            FlowRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                val legendStyle = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium).tnum()
                Text("● Mean", style = legendStyle, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                Text("○ Plan", style = legendStyle, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                Text("⊤ Worst 10%", style = legendStyle, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(width = 10.dp, height = 8.dp)
                            .background(rtrColors.good.copy(alpha = 0.25f), RoundedCornerShape(2.dp)),
                    )
                    Text("Fast band", style = legendStyle, color = cs.onSurfaceVariant, maxLines = 1, softWrap = false)
                }
            }

            if (activeIt != null) {
                Spacer(Modifier.height(8.dp))
                val durTxt = activeIt.metrics.expectedDurationMin?.let { "${BerlinClock.fmtDur(it).replace(' ', '\u00A0')} exp." }
                    ?: "${BerlinClock.fmtDur(PlannerDomain.itinEffDur(activeIt)).replace(' ', '\u00A0')} sched."
                val cvarTxt = activeIt.metrics.cvar90DurationMin?.let { BerlinClock.fmtDur(it).replace(' ', '\u00A0') } ?: "—"
                val onPlanTxt = when {
                    activeIt.transfers == 0 -> "Direct"
                    activeIt.metrics.probNoMissedTransfer != null -> "${(activeIt.metrics.probNoMissedTransfer!! * 100).roundToInt()}%\u00A0on\u00A0plan"
                    else -> ForecastDomain.forecastLabel(activeIt).short
                }
                val summaryTitle = "${BerlinClock.fmtTime(activeIt.depMin)} → ${BerlinClock.fmtTime(activeIt.metrics.expectedArrMin ?: activeIt.scheduledArrMin.toDouble())}"
                val summaryDetail = "$durTxt · Worst 10% $cvarTxt · $onPlanTxt"

                Surface(
                    shape = RoundedCornerShape(12.dp),
                    color = rtrColors.cardAltSurface,
                    border = BorderStroke(1.dp, rtrColors.cardBorder),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    BoxWithConstraints(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 10.dp),
                    ) {
                        val stackButton = maxWidth < 250.dp
                        if (stackButton) {
                            Column(
                                modifier = Modifier.fillMaxWidth(),
                                verticalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Column(modifier = Modifier.fillMaxWidth()) {
                                    Text(text = summaryTitle, style = MaterialTheme.typography.titleSmall.tnum())
                                    Text(text = summaryDetail, style = MaterialTheme.typography.bodySmall.tnum(), color = cs.onSurfaceVariant)
                                }
                                RtrCompactPillButton(
                                    text = "Inspect",
                                    onClick = { onSelectDep(activeIt.id) },
                                    trailingIcon = RtrIcons.ChevronRight,
                                    modifier = Modifier.align(Alignment.End),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                                )
                            }
                        } else {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = summaryTitle,
                                        style = MaterialTheme.typography.titleSmall.tnum(),
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                    Text(
                                        text = summaryDetail,
                                        style = MaterialTheme.typography.bodySmall.tnum(),
                                        color = cs.onSurfaceVariant,
                                    )
                                }
                                Spacer(Modifier.width(8.dp))
                                RtrCompactPillButton(
                                    text = "Inspect",
                                    onClick = { onSelectDep(activeIt.id) },
                                    trailingIcon = RtrIcons.ChevronRight,
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}
