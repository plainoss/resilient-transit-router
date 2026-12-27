package de.rtr.mobile.domain

import de.rtr.mobile.domain.ForecastDomain.fbLaterMin
import de.rtr.mobile.domain.TransitProductHelper.formatTrainLabel
import kotlinx.datetime.DatePeriod
import kotlinx.datetime.LocalDate
import kotlinx.datetime.LocalDateTime
import kotlinx.datetime.plus
import kotlinx.datetime.toInstant
import kotlinx.datetime.toLocalDateTime
import kotlin.math.roundToInt
import kotlin.time.Instant

enum class RecoverySource {
    SERVER_FALLBACK,
    LIVE_DEPARTURE,
    MATCHED_BOTH,
}

data class RecoveryCandidate(
    val tripId: String,
    val routeShort: String,
    val trainCat: String,
    val displayLabel: String,
    val terminusName: String?,
    val source: RecoverySource,
    val scheduledDepMin: Int,
    val effectiveDepMin: Int,
    val depDelayMin: Double?,
    val depSchedEpochSec: Long?,
    val depRtEpochSec: Long?,
    val track: String?,
    val trackChanged: Boolean,
    val liveCanceled: Boolean,
    val laterThanPlanMin: Int?,
    val jointProb: Double?,
    val triggerProb: Double?,
    val isRecoveryFallback: Boolean,
    val isCrowdedFallback: Boolean,
    val isDelayedEarlierCatch: Boolean,
    val expectedFinalArrMin: Double?,
    val scheduledFinalArrMin: Int?,
    val fallbackLegs: List<FallbackLeg>,
    val stopId: String?,
    val stopName: String?,
    val terminusIsLiveHeadsign: Boolean = false,
)

object TransferRecoveryMerge {
    fun serviceMinToEpochSec(serviceDate: String?, serviceMin: Int): Long? {
        val parsed = serviceDate?.takeIf { it.isNotBlank() }?.let {
            runCatching { LocalDate.parse(it) }.getOrNull()
        } ?: return null
        return noonMinus12hAnchorEpoch(parsed) + serviceMin.toLong() * 60L
    }

    private fun noonMinus12hAnchorEpoch(serviceLocalDate: LocalDate): Long {
        val noonInstant = LocalDateTime(
            serviceLocalDate.year,
            serviceLocalDate.month,
            serviceLocalDate.day,
            12,
            0,
        ).toInstant(BerlinClock.BERLIN_TZ)
        return noonInstant.epochSeconds - 12L * 3600L
    }

    private fun liftDayShift(minOfDay: Int, refMin: Int): Int {
        val baseDay = refMin / 1440
        for (k in listOf(baseDay - 1, baseDay, baseDay + 1, baseDay + 2)) {
            val cand = k * 1440 + minOfDay
            if (cand >= 0 && (cand - refMin) in -180 until 1260) {
                return k
            }
        }
        return baseDay
    }

    private fun resolveServiceDayAnchorEpoch(
        serviceDate: String?,
        fallbacks: List<FallbackOption>,
        depByTripId: Map<String, DepartureItem>,
        departures: List<DepartureItem>,
        scheduledTransferDepMin: Int?,
    ): Long? {
        val parsedServiceDate = serviceDate?.takeIf { it.isNotBlank() }?.let {
            runCatching { LocalDate.parse(it) }.getOrNull()
        }
        if (parsedServiceDate != null) {
            return noonMinus12hAnchorEpoch(parsedServiceDate)
        }

        // If any server fallback matches a live departure, both share the exact service day anchor.
        for (fb in fallbacks) {
            val tid = fb.nextTripId.ifBlank { fb.fallbackLegs.firstOrNull()?.tripId.orEmpty() }
            val dep = depByTripId[tid] ?: continue
            val approxAnchor = dep.depSched - fb.nextDepMin * 60L
            val serviceLocalDate = Instant.fromEpochSeconds(approxAnchor + 12L * 3600L)
                .toLocalDateTime(BerlinClock.BERLIN_TZ)
                .date
            return noonMinus12hAnchorEpoch(serviceLocalDate)
        }

        val minDepEpoch = departures.minOfOrNull { it.depSched } ?: return null
        val minDepLocal = Instant.fromEpochSeconds(minDepEpoch).toLocalDateTime(BerlinClock.BERLIN_TZ)
        val refMin = scheduledTransferDepMin ?: fallbacks.firstOrNull()?.nextDepMin
        val serviceLocalDate = if (refMin != null) {
            val minOfDay = minDepLocal.hour * 60 + minDepLocal.minute
            val dayShift = liftDayShift(minOfDay, refMin)
            minDepLocal.date.plus(DatePeriod(days = -dayShift))
        } else {
            minDepLocal.date
        }
        return noonMinus12hAnchorEpoch(serviceLocalDate)
    }

    private fun serviceMinFromEpoch(epochSec: Long, anchorEpochSec: Long): Int =
        ((epochSec - anchorEpochSec).toDouble() / 60.0).roundToInt()

    /**
     * Fuses server-computed `TransferNode.fallbacks` / `originCancelFallbacks` with live `DepartureItem`s
     * from `GET /api/departures`, deduplicating by `tripId` and sorting viable non-canceled options first.
     */
    fun mergeRecoveryCandidates(
        transferNode: TransferNode? = null,
        originCancelFallbacks: List<FallbackOption> = emptyList(),
        departures: List<DepartureItem> = emptyList(),
        scheduledTransferDepMin: Int? = null,
        planScheduledArrMin: Int? = null,
        serviceDate: String? = null,
        includeUnmatchedDepartures: Boolean = false,
    ): List<RecoveryCandidate> {
        val fallbacks = buildList {
            if (transferNode != null) addAll(transferNode.fallbacks)
            addAll(originCancelFallbacks)
        }

        val depByTripId = LinkedHashMap<String, DepartureItem>(departures.size)
        for (dep in departures) {
            if (dep.tripId.isNotBlank() && dep.tripId !in depByTripId) {
                depByTripId[dep.tripId] = dep
            }
        }

        val anchorEpochSec = resolveServiceDayAnchorEpoch(
            serviceDate = serviceDate,
            fallbacks = fallbacks,
            depByTripId = depByTripId,
            departures = departures,
            scheduledTransferDepMin = scheduledTransferDepMin,
        )

        val merged = LinkedHashMap<String, RecoveryCandidate>()

        for (fb in fallbacks) {
            val tid = fb.nextTripId.ifBlank { fb.fallbackLegs.firstOrNull()?.tripId.orEmpty() }
            if (tid.isBlank()) continue
            val matchedDep = depByTripId[tid]
            val schedDepMin = fb.nextDepMin
            val fbEffDepMin = (fb.nextEffDepMin ?: fb.nextDepMin.toDouble()).roundToInt()
            val depEffMin = if (matchedDep != null && anchorEpochSec != null) {
                val effEpoch = matchedDep.depRt ?: matchedDep.depSched
                serviceMinFromEpoch(effEpoch, anchorEpochSec)
            } else {
                fbEffDepMin
            }
            val delayMin = matchedDep?.depDelayMin ?: fb.nextLiveDepDelayMin
            val trainCat = matchedDep?.trainCat.orEmpty()
            val routeShort = matchedDep?.routeShort?.takeIf { it.isNotBlank() } ?: fb.nextRouteShort
            val laterMin = if (planScheduledArrMin != null) {
                fbLaterMin(fb, planScheduledArrMin)
            } else {
                fb.laterThanPlanMin
            }
            val liveHeadsign = matchedDep?.terminusName?.takeIf { it.isNotBlank() }
            val firstLegTo = fb.fallbackLegs.firstOrNull()?.toName?.takeIf { it.isNotBlank() }
            val terminus = liveHeadsign ?: firstLegTo

            val candidate = RecoveryCandidate(
                tripId = tid,
                routeShort = routeShort,
                trainCat = trainCat,
                displayLabel = formatTrainLabel(routeShort, trainCat),
                terminusName = terminus,
                source = if (matchedDep != null) RecoverySource.MATCHED_BOTH else RecoverySource.SERVER_FALLBACK,
                scheduledDepMin = schedDepMin,
                effectiveDepMin = depEffMin,
                depDelayMin = delayMin,
                depSchedEpochSec = matchedDep?.depSched,
                depRtEpochSec = matchedDep?.depRt,
                track = matchedDep?.track,
                trackChanged = matchedDep?.trackChanged ?: false,
                liveCanceled = matchedDep?.liveCanceled ?: false,
                laterThanPlanMin = laterMin,
                jointProb = fb.jointProb,
                triggerProb = fb.triggerProb,
                isRecoveryFallback = fb.isRecoveryFallback == true,
                isCrowdedFallback = fb.isCrowdedFallback == true,
                isDelayedEarlierCatch = fb.isDelayedEarlierCatch == true,
                expectedFinalArrMin = fb.expectedFinalArrMin,
                scheduledFinalArrMin = fb.scheduledFinalArrMin,
                fallbackLegs = fb.fallbackLegs,
                stopId = matchedDep?.stopId,
                stopName = matchedDep?.stopName,
                terminusIsLiveHeadsign = liveHeadsign != null,
            )

            // If duplicate tripId exists across fallback lists, keep the one with higher jointProb or MATCHED_BOTH
            val prev = merged[tid]
            if (prev == null || (candidate.jointProb ?: 0.0) > (prev.jointProb ?: 0.0)) {
                merged[tid] = candidate
            }
        }

        if (includeUnmatchedDepartures) {
            for (dep in departures) {
                if (dep.tripId.isBlank() || dep.tripId in merged) continue
                val anchor = anchorEpochSec ?: continue
                val schedMin = serviceMinFromEpoch(dep.depSched, anchor)
                val effEpoch = dep.depRt ?: dep.depSched
                val effMin = serviceMinFromEpoch(effEpoch, anchor)
                merged[dep.tripId] = RecoveryCandidate(
                    tripId = dep.tripId,
                    routeShort = dep.routeShort,
                    trainCat = dep.trainCat,
                    displayLabel = formatTrainLabel(dep.routeShort, dep.trainCat),
                    terminusName = dep.terminusName.takeIf { it.isNotBlank() },
                    source = RecoverySource.LIVE_DEPARTURE,
                    scheduledDepMin = schedMin,
                    effectiveDepMin = effMin,
                    depDelayMin = dep.depDelayMin,
                    depSchedEpochSec = dep.depSched,
                    depRtEpochSec = dep.depRt,
                    track = dep.track,
                    trackChanged = dep.trackChanged,
                    liveCanceled = dep.liveCanceled,
                    laterThanPlanMin = null,
                    jointProb = null,
                    triggerProb = null,
                    isRecoveryFallback = false,
                    isCrowdedFallback = false,
                    isDelayedEarlierCatch = false,
                    expectedFinalArrMin = null,
                    scheduledFinalArrMin = null,
                    fallbackLegs = emptyList(),
                    stopId = dep.stopId,
                    stopName = dep.stopName,
                    terminusIsLiveHeadsign = dep.terminusName.isNotBlank(),
                )
            }
        }

        return merged.values.sortedWith { a, b ->
            val cancelCmp = (if (a.liveCanceled) 1 else 0) - (if (b.liveCanceled) 1 else 0)
            if (cancelCmp != 0) return@sortedWith cancelCmp
            val effCmp = a.effectiveDepMin.compareTo(b.effectiveDepMin)
            if (effCmp != 0) return@sortedWith effCmp
            val schedCmp = a.scheduledDepMin.compareTo(b.scheduledDepMin)
            if (schedCmp != 0) return@sortedWith schedCmp
            val probCmp = (b.jointProb ?: -1.0).compareTo(a.jointProb ?: -1.0)
            if (probCmp != 0) return@sortedWith probCmp
            a.tripId.compareTo(b.tripId)
        }
    }
}
