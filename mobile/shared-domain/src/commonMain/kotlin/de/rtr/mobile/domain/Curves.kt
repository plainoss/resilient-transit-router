package de.rtr.mobile.domain

import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

enum class SemanticTone {
    GOOD,
    MID,
    BAD,
    BRAND,
    MUTED,
}

data class CurvePoint(
    val x: Double,
    val y: Double,
)

data class ArrivalLobeZone(
    val peakIdx: Int,
    val peak: ArrivalPeak,
    val startMin: Double,
    val endMin: Double,
    val crestMin: Double,
    val crestY: Double,
    val tone: SemanticTone,
    val outOfRange: Boolean,
)

data class ArrivalDensityCurve(
    val xMin: Double,
    val xMax: Double,
    val points: List<CurvePoint>,
    val lobes: List<ArrivalLobeZone>,
    val ticks: List<Int>,
    val tailProb: Double,
)

data class DelayPdfZone(
    val outcomeIdx: Int,
    val startMin: Double,
    val endMin: Double,
    val tone: SemanticTone,
)

data class DelayPdfCurve(
    val maxX: Int,
    val points: List<CurvePoint>,
    val zones: List<DelayPdfZone>,
    val ticks: List<Int>,
    val tailProb: Double,
)

data class Hist10ZoneResult(
    val outcomeIdx: Int,
    val tone: SemanticTone,
)

object Curves {
    val HIST10_GROUPS: List<List<Int>> = listOf(
        listOf(0), listOf(1, 2), listOf(3), listOf(4, 5), listOf(6),
        listOf(7), listOf(8), listOf(9), listOf(10), listOf(11, 12, 13, 14),
    )
    val HIST10_CENTERS: List<Double> = listOf(0.0, 1.5, 3.5, 7.0, 11.5, 16.0, 22.0, 30.0, 43.0, 58.0)
    val HIST10_EDGES: List<Double> = listOf(0.0, 0.5, 2.5, 4.5, 9.5, 14.0, 19.0, 26.0, 36.0, 50.0, 70.0)
    private val DEFAULT_DELAY_BIN_UPPER = listOf(
        0.0, 1.0, 2.0, 4.0, 6.0, 9.0, 13.0, 18.0, 25.0, 35.0, 50.0, 70.0, 95.0, 130.0, 10000.0
    )

    fun hist10XFrac(minutes: Double): Double {
        val m = max(0.0, min(70.0, minutes))
        val n = HIST10_CENTERS.size
        for (i in 0 until n) {
            val lo = HIST10_EDGES[i]
            val hi = HIST10_EDGES[i + 1]
            if (m <= hi || i == n - 1) {
                val local = (m - lo) / max(0.5, hi - lo)
                return (i + max(0.0, min(1.0, local))) / n
            }
        }
        return 1.0
    }

    fun collapsePmf10(pmf15: List<Double>?): List<Double>? {
        if (pmf15 == null || pmf15.size < 15) return null
        return HIST10_GROUPS.map { idxs -> idxs.sumOf { idx -> pmf15.getOrElse(idx) { 0.0 } } }
    }

    fun hist10Zone(tn: TransferNode, centerMin: Double): Hist10ZoneResult {
        val maxCatch = (tn.maxCatchDelayMin ?: max(0, tn.scheduledBufferMin - tn.minTransferMin)).toDouble()
        if (centerMin <= maxCatch) return Hist10ZoneResult(outcomeIdx = 0, tone = SemanticTone.GOOD)
        val fbs = tn.fallbacks
        for (fi in fbs.indices) {
            val maxD = (fbs[fi].maxTriggerDelayMin ?: 999).toDouble()
            if (centerMin <= maxD || fi == fbs.lastIndex) {
                return Hist10ZoneResult(
                    outcomeIdx = fi + 1,
                    tone = if (fi == 0) SemanticTone.MID else SemanticTone.BAD,
                )
            }
        }
        return Hist10ZoneResult(outcomeIdx = 1, tone = SemanticTone.BAD)
    }

    fun matchPeakIdx(peaks: List<ArrivalPeak>, tn: TransferNode?, outcomeIdx: Int): Int {
        if (peaks.isEmpty()) return 0
        if (outcomeIdx == 0) {
            val idx = peaks.indexOfFirst { it.isPlanA }
            return if (idx >= 0) idx else 0
        }
        val fb = tn?.fallbacks?.getOrNull(outcomeIdx - 1) ?: return 0
        var bestIdx = 0
        var bestDiff = Double.POSITIVE_INFINITY
        peaks.forEachIndexed { pi, p ->
            val diff = kotlin.math.abs(p.arrMin - fb.expectedFinalArrMin)
            if (diff < bestDiff) {
                bestDiff = diff
                bestIdx = pi
            }
        }
        return bestIdx
    }

    /**
     * Build a smooth continuous multimodal density curve on a true linear clock-time axis
     * using boundary-reflected Gaussian KDE over the 2-minute Monte Carlo arrival_density bins.
     */
    fun buildArrivalDensityCurve(
        density: ArrivalDensity?,
        peaks: List<ArrivalPeak>,
        scheduledArrMin: Int,
        p90ArrMin: Double,
        deadlineMin: Int? = null,
    ): ArrivalDensityCurve? {
        val hasBins = density != null && density.bins.isNotEmpty() && density.stepMin > 0.0
        if (!hasBins && peaks.isEmpty()) return null

        val schedArr = scheduledArrMin.toDouble()
        val loBound: Double
        val dataEnd: Double
        var tailProb = 0.0

        if (hasBins) {
            val d = density
            loBound = min(d.startMin, schedArr)
            var lastNz = 0
            for (i in d.bins.indices.reversed()) {
                if (d.bins[i] > 0.0) {
                    lastNz = i
                    break
                }
            }
            dataEnd = d.startMin + (lastNz + 1) * d.stepMin
            tailProb = d.tailProb
        } else {
            loBound = min(schedArr, peaks.minOf { it.minArrMin ?: it.arrMin })
            dataEnd = max(schedArr + 12.0, peaks.maxOf { it.maxArrMin ?: (it.arrMin + 8.0) })
        }

        val xMin = loBound
        var xMax = max(xMin + 24.0, max(dataEnd + 6.0, min(dataEnd + 36.0, p90ArrMin + 4.0)))
        if (deadlineMin != null && deadlineMin >= xMin - 6.0 && deadlineMin <= dataEnd + 45.0) {
            xMax = max(xMax, deadlineMin + 4.0)
        }
        val span = max(24.0, xMax - xMin)
        val h = max(1.8, min(4.2, span * 0.032))
        val inv2h2 = 1.0 / (2.0 * h * h)

        val nSamples = 96
        val xs = DoubleArray(nSamples + 1)
        val rawYs = DoubleArray(nSamples + 1)

        for (i in 0..nSamples) {
            val t = xMin + (span * i) / nSamples
            xs[i] = t
            var value = 0.0
            if (hasBins) {
                val bins = density.bins
                val step = density.stepMin
                val start = density.startMin
                for (k in bins.indices) {
                    val cnt = bins[k]
                    if (cnt <= 0.0) continue
                    val c = start + (k + 0.5) * step
                    val d1 = t - c
                    val d2 = t - (2.0 * loBound - c)
                    value += cnt * (exp(-d1 * d1 * inv2h2) + exp(-d2 * d2 * inv2h2))
                }
            } else {
                for (pk in peaks) {
                    val c = pk.arrMin
                    val d1 = t - c
                    val d2 = t - (2.0 * loBound - c)
                    value += pk.prob * (exp(-d1 * d1 * inv2h2) + exp(-d2 * d2 * inv2h2))
                }
            }
            rawYs[i] = value
        }

        val maxY = max(1e-9, rawYs.max())
        val points = (0..nSamples).map { i -> CurvePoint(xs[i], rawYs[i] / maxY) }
        fun evalIdx(t: Double): Int = max(0, min(nSamples, (((t - xMin) / span) * nSamples).roundToInt()))

        data class PeakEntry(val peakIdx: Int, val peak: ArrivalPeak)
        val visibleEntries = ArrayList<PeakEntry>()
        val outOfRangeEntries = ArrayList<PeakEntry>()
        peaks.forEachIndexed { pi, pk ->
            val pkStart = pk.minArrMin ?: pk.arrMin
            if (pk.isTail && pkStart >= xMax - 1.0 && pk.arrMin > xMax) {
                outOfRangeEntries.add(PeakEntry(pi, pk))
            } else {
                visibleEntries.add(PeakEntry(pi, pk))
            }
        }
        visibleEntries.sortBy { it.peak.arrMin }

        val splits = ArrayList<Double>()
        for (i in 0 until visibleEntries.size - 1) {
            val a = visibleEntries[i].peak
            val b = visibleEntries[i + 1].peak
            val loS = max(xMin, min(a.arrMin, b.arrMin))
            val hiS = min(xMax, max(a.arrMin, b.arrMin))
            if (hiS - loS <= 2.0) {
                splits.add((loS + hiS) / 2.0)
                continue
            }
            val gapLo = max(loS + 1.0, min(hiS - 1.0, (a.maxArrMin ?: a.arrMin) - 3.0))
            val gapHi = min(hiS - 1.0, max(gapLo, (b.minArrMin ?: b.arrMin) + 3.0))
            val i0 = evalIdx(gapLo)
            val i1 = evalIdx(gapHi)
            var minIdx = (i0 + i1) / 2
            var minVal = Double.POSITIVE_INFINITY
            for (idx in i0..i1) {
                if (points[idx].y < minVal) {
                    minVal = points[idx].y
                    minIdx = idx
                }
            }
            splits.add(points[minIdx].x)
        }

        val lobes = visibleEntries.mapIndexed { vi, (peakIdx, peak) ->
            val startMin = if (vi == 0) xMin else splits[vi - 1]
            val endMin = if (vi == visibleEntries.lastIndex) xMax else splits[vi]
            val i0 = evalIdx(startMin)
            val i1 = max(i0, evalIdx(endMin))
            var crestIdx = -1
            var crestY = -1.0
            for (idx in i0..i1) {
                val y = points[idx].y
                val isLeftOk = idx == 0 || y >= points[idx - 1].y - 1e-6
                val isRightOk = idx == nSamples || y >= points[idx + 1].y - 1e-6
                val isInteriorPeak = idx > i0 && idx < i1 && isLeftOk && isRightOk
                val isOuterEdgePeak =
                    (vi == 0 && idx == i0 && isRightOk) || (vi == visibleEntries.lastIndex && idx == i1 && isLeftOk)
                if ((isInteriorPeak || isOuterEdgePeak) && y > crestY) {
                    crestY = y
                    crestIdx = idx
                }
            }
            if (crestIdx < 0) {
                val margin = (endMin - startMin) * 0.2
                val clampedArr = max(startMin + margin, min(endMin - margin, peak.arrMin))
                crestIdx = max(i0, min(i1, evalIdx(clampedArr)))
                crestY = points.getOrNull(crestIdx)?.y ?: 0.0
            }
            val tone = when {
                peak.isPlanA -> SemanticTone.GOOD
                peak.isTail || vi >= 2 -> SemanticTone.BAD
                else -> SemanticTone.MID
            }
            ArrivalLobeZone(
                peakIdx = peakIdx,
                peak = peak,
                startMin = startMin,
                endMin = endMin,
                crestMin = points[crestIdx].x,
                crestY = max(0.0, crestY),
                tone = tone,
                outOfRange = false,
            )
        }.toMutableList()

        for ((peakIdx, peak) in outOfRangeEntries) {
            lobes.add(
                ArrivalLobeZone(
                    peakIdx = peakIdx,
                    peak = peak,
                    startMin = xMax,
                    endMin = xMax,
                    crestMin = xMax,
                    crestY = 0.0,
                    tone = SemanticTone.BAD,
                    outOfRange = true,
                )
            )
        }

        val tickStep = when {
            span <= 35.0 -> 10
            span <= 65.0 -> 15
            span <= 95.0 -> 20
            span <= 150.0 -> 30
            else -> 60
        }
        val firstTick = (ceil(xMin / tickStep) * tickStep).toInt()
        val ticks = ArrayList<Int>()
        var t = firstTick
        while (t <= xMax + 0.01) {
            ticks.add(t)
            t += tickStep
        }
        if (ticks.isEmpty() || ticks[0] - xMin > tickStep * 0.65) {
            ticks.add(0, xMin.roundToInt())
        }

        return ArrivalDensityCurve(
            xMin = xMin,
            xMax = xMax,
            points = points,
            lobes = lobes,
            ticks = ticks,
            tailProb = tailProb,
        )
    }

    /**
     * Reconstruct a smooth, non-negative continuous delay PDF from the 15-bin empirical PMF
     * via Fritsch-Carlson monotone cubic Hermite (PCHIP) spline differentiation of the CDF.
     */
    fun buildDelayPdfCurve(
        pmf15: List<Double>?,
        binUpper: List<Double>?,
        maxCatch: Int,
        fallbacks: List<FallbackOption> = emptyList(),
        liveObs: Double? = null,
    ): DelayPdfCurve? {
        if (pmf15 == null || pmf15.size < 15) return null
        val upper = if (binUpper != null && binUpper.size >= 15) binUpper else DEFAULT_DELAY_BIN_UPPER

        val p0 = max(0.0, pmf15[0])
        val p1 = max(0.0, pmf15[1])
        val bin0Width = if (p0 > 1e-6 && p0 < 0.25 && p1 > 1e-6) {
            max(2.0, min(12.0, p0 / p1))
        } else {
            2.0
        }
        val xs = DoubleArray(16)
        xs[0] = upper[0] + 0.5 - bin0Width
        for (i in 0 until 14) {
            xs[i + 1] = upper[i] + 0.5
        }
        xs[15] = 190.0

        val rawCdf = DoubleArray(16)
        var acc = 0.0
        for (i in 0 until 15) {
            acc += max(0.0, pmf15[i])
            rawCdf[i + 1] = acc
        }
        val total = if (rawCdf[15] > 1e-9) rawCdf[15] else 1.0
        val fs = DoubleArray(16) { idx -> min(1.0, rawCdf[idx] / total) }
        fs[15] = 1.0

        val m = xs.size // 16
        val h = DoubleArray(m - 1)
        val delta = DoubleArray(m - 1)
        for (k in 0 until m - 1) {
            val hk = xs[k + 1] - xs[k]
            h[k] = hk
            delta[k] = max(0.0, (fs[k + 1] - fs[k]) / hk)
        }

        val d = DoubleArray(m)
        for (k in 1 until m - 1) {
            if (delta[k - 1] <= 1e-12 || delta[k] <= 1e-12) {
                d[k] = 0.0
            } else {
                val w1 = 2.0 * h[k] + h[k - 1]
                val w2 = h[k] + 2.0 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
            }
        }
        d[0] = delta[0]
        if (delta[m - 2] > 1e-12) {
            val dn = ((2.0 * h[m - 2] + h[m - 3]) * delta[m - 2] - h[m - 2] * delta[m - 3]) / (h[m - 2] + h[m - 3])
            d[m - 1] = max(0.0, min(3.0 * delta[m - 2], dn))
        }

        fun evalPdfAndCdf(x: Double): Pair<Double, Double> {
            if (x <= xs[0]) return 0.0 to 0.0
            if (x >= xs[m - 1]) return 0.0 to 1.0
            var k = 0
            while (k + 1 < m - 1 && x > xs[k + 1]) k++
            val hk = h[k]
            val t = max(0.0, min(1.0, (x - xs[k]) / hk))
            val t2 = t * t
            val t3 = t2 * t
            val pdf = max(
                0.0,
                6.0 * t * (1.0 - t) * delta[k] + (3.0 * t2 - 4.0 * t + 1.0) * d[k] + (3.0 * t2 - 2.0 * t) * d[k + 1]
            )
            val h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            val h10 = t3 - 2.0 * t2 + t
            val h01 = -2.0 * t3 + 3.0 * t2
            val h11 = t3 - t2
            val cdf = max(0.0, min(1.0, h00 * fs[k] + h10 * hk * d[k] + h01 * fs[k + 1] + h11 * hk * d[k + 1]))
            return pdf to cdf
        }

        var q50 = 0.0
        var q96 = 25.0
        for (k in 0 until m - 1) {
            if (fs[k + 1] >= 0.5 && q50 == 0.0) {
                val frac = if (fs[k + 1] > fs[k]) (0.5 - fs[k]) / (fs[k + 1] - fs[k]) else 0.0
                q50 = max(0.0, xs[k] + frac * h[k])
            }
            if (fs[k + 1] >= 0.96) {
                val frac = if (fs[k + 1] > fs[k]) (0.96 - fs[k]) / (fs[k + 1] - fs[k]) else 0.0
                q96 = max(0.0, xs[k] + frac * h[k])
                break
            }
        }
        val fb0Max = fallbacks.firstOrNull()?.maxTriggerDelayMin
        val allowWideAxis = q50 > 45.0 || (liveObs != null && liveObs > 60.0) || maxCatch > 75
        val capLim = if (allowWideAxis) 145.0 else 82.0
        var rawMax = max(20.0, max(maxCatch + 10.0, min(q96 + 8.0, capLim)))
        if (allowWideAxis && liveObs != null && liveObs > 0.0) {
            rawMax = max(rawMax, min(liveObs + 15.0, 145.0))
        }
        if (fb0Max != null && fb0Max > maxCatch && fb0Max < 75) {
            rawMax = max(rawMax, min(fb0Max + 8.0, capLim))
        }
        val niceCaps = if (allowWideAxis) {
            intArrayOf(20, 30, 40, 45, 60, 75, 90, 120, 150)
        } else {
            intArrayOf(20, 30, 40, 45, 60, 75, 90)
        }
        val maxX = niceCaps.firstOrNull { it >= rawMax } ?: niceCaps.last()

        val nSamples = 96
        val rawPts = (0..nSamples).map { i ->
            val x = (maxX.toDouble() * i) / nSamples
            CurvePoint(x, evalPdfAndCdf(x).first)
        }
        val maxY = max(1e-9, rawPts.maxOf { it.y })
        val points = rawPts.map { CurvePoint(it.x, it.y / maxY) }
        val tailProb = max(0.0, 1.0 - evalPdfAndCdf(maxX.toDouble()).second)

        val zones = ArrayList<DelayPdfZone>()
        val cut0 = min(maxX.toDouble(), if (maxCatch <= 0) 0.5 else maxCatch.toDouble())
        zones.add(DelayPdfZone(outcomeIdx = 0, startMin = 0.0, endMin = cut0, tone = SemanticTone.GOOD))

        val spatialFbs = fallbacks.mapIndexed { fi, fb -> fi to fb }
            .filter { (_, fb) -> fb.maxTriggerDelayMin == null || fb.maxTriggerDelayMin > cut0 }
        var cursor = cut0
        if (spatialFbs.isNotEmpty()) {
            spatialFbs.forEachIndexed { sIdx, (fi, fb) ->
                if (cursor >= maxX) return@forEachIndexed
                val isLast = sIdx == spatialFbs.lastIndex
                val fbUpper = fb.maxTriggerDelayMin?.let { min(maxX.toDouble(), it.toDouble()) } ?: maxX.toDouble()
                val zEnd = if (isLast) maxX.toDouble() else max(cursor, fbUpper)
                if (zEnd > cursor) {
                    zones.add(
                        DelayPdfZone(
                            outcomeIdx = fi + 1,
                            startMin = cursor,
                            endMin = zEnd,
                            tone = if (sIdx == 0) SemanticTone.MID else SemanticTone.BAD,
                        )
                    )
                    cursor = zEnd
                }
            }
        }
        if (cursor < maxX) {
            zones.add(
                DelayPdfZone(
                    outcomeIdx = max(1, fallbacks.size),
                    startMin = cursor,
                    endMin = maxX.toDouble(),
                    tone = if (spatialFbs.size <= 1) SemanticTone.MID else SemanticTone.BAD,
                )
            )
        }

        val tickStep = when {
            maxX <= 20 -> 5
            maxX <= 40 -> 10
            maxX <= 60 -> 15
            maxX <= 90 -> 20
            else -> 30
        }
        val ticks = ArrayList<Int>()
        var t = 0
        while (t <= maxX) {
            ticks.add(t)
            t += tickStep
        }
        if (ticks.last() != maxX && maxX - ticks.last() >= tickStep * 0.6) {
            ticks.add(maxX)
        }

        return DelayPdfCurve(
            maxX = maxX,
            points = points,
            zones = zones,
            ticks = ticks,
            tailProb = tailProb,
        )
    }
}
