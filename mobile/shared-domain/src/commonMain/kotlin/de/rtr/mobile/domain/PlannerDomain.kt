package de.rtr.mobile.domain

import de.rtr.mobile.domain.BerlinClock.FIRST_PAGE_END_MIN
import de.rtr.mobile.domain.BerlinClock.SERVICE_DAY_END_MIN
import de.rtr.mobile.domain.ForecastDomain.fbLaterMin
import de.rtr.mobile.domain.ForecastDomain.fmtLater
import de.rtr.mobile.domain.StationUtils.shortHubName
import de.rtr.mobile.domain.TransitProductHelper.formatTrainLabel
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

enum class RiskLevel {
    GOOD,
    MID,
    BAD,
    NONE,
}

data class TransferRiskAssessment(
    val level: RiskLevel,
    val reason: String,
)

enum class DelayTone {
    GOOD,
    MID,
    BAD,
}

enum class LiveBadgeKind {
    SIM,
    STALE,
    LIVE,
    FORECAST_ONLY,
    SCHEDULED,
    OFFLINE,
}

data class LiveBadgeState(
    val kind: LiveBadgeKind,
    val fullLabel: String,
    val shortLabel: String,
    val popoverSummary: String,
    val isStale: Boolean,
)

enum class DeadlineBannerKind {
    NONE,
    OK,
    NO_FORECAST,
    IMPOSSIBLE,
}

data class DeadlineBannerState(
    val kind: DeadlineBannerKind,
    val cutoffMin: Int?,
)

enum class DetailVerdictKind {
    BEST,
    GOOD,
    WARN,
}

data class DetailVerdict(
    val kind: DetailVerdictKind,
    val text: String,
)

data class TopFallback(
    val option: FallbackOption,
    val splitArr: Double,
    val incTripId: String?,
    val transferIdx: Int = -1,
)

data class PartitionedAlternatives(
    val matchedFallbackAlt: ResilientItinerary?,
    val extraAlternatives: List<ResilientItinerary>,
)

data class MiniCascadeLegItem(
    val label: String,
    val trainCat: String,
)

data class MiniCascadeBranch(
    val key: String,
    val splitIdx: Int,
    val stayOnBoard: Boolean,
    val waitText: String,
    val sharedPrefixLegs: List<MiniCascadeLegItem> = emptyList(),
    val legItems: List<MiniCascadeLegItem>,
    val arrMin: Int,
    val slipMin: Int?,
    val jointProb: Double?,
    val triggerProb: Double?,
    val cumProb: Double?,
    val ownOkProb: Double?,
    val ownTransfers: Int?,
    val isDirect: Boolean,
    val isCanceled: Boolean,
    val isTopFallback: Boolean,
    val isMatchedFallback: Boolean,
    val isDifferentFirstTrain: Boolean,
    val openDepId: String?,
    val fallbackOption: FallbackOption? = null,
    val altItinerary: ResilientItinerary? = null,
)

data class MiniCascadeModel(
    val branches: List<MiniCascadeBranch>,
    val collapsedBranchIndex: Int,
    val extraBranchCount: Int,
    val trunkSplitIdx: Int,
    val isHotRisk: Boolean,
    val okProb: Double?,
    val planSchedArr: Int,
    val matchedTopFallbackAlt: ResilientItinerary?,
)

data class LedgerColumnLabels(
    val leftCol: String,
    val keyHint: String,
)

data class TrackChangedFlags(
    val dep: Boolean,
    val arr: Boolean,
)

data class CanceledTimeFlags(
    val strikeDep: Boolean,
    val strikeArr: Boolean,
)

data class CanceledReasonCopy(
    val label: String,
    val title: String,
)

data class WindowRankingResult(
    val winScore: (ResilientItinerary) -> Double,
    val arrivalDominatedBy: Map<String, ResilientItinerary>,
    val bestInWinId: String?,
)

enum class PruneReason {
    OVERTAKEN,
    SLOWER,
}

data class PruneWitness(
    val witness: ResilientItinerary,
    val reason: PruneReason,
)

data class PruneResult(
    val kept: List<ResilientItinerary>,
    val hiddenBy: Map<String, PruneWitness>,
)

data class CondensedRowGroup(
    val primary: ResilientItinerary,
    val alternatives: List<ResilientItinerary>,
)

data class OrderedItinerariesResult(
    val ordered: List<ResilientItinerary>,
    val nextFrozenIds: List<String>,
    val rankingsPendingResort: Boolean,
)

data class CascadeSeg(
    val a: Double,
    val b: Double,
    val l: Int,
    val t: String,
    val dim: Boolean = false,
    val overrun: Int = 0,
)

data class CascadeWait(
    val a: Double,
    val b: Double,
    val txt: String,
    val err: Boolean = false,
    val dim: Boolean = false,
)

data class CascadeDelayExt(
    val a: Double,
    val b: Double,
    val minDelay: Int,
    val missedCuts: List<Double>,
)

data class CascadeScenario(
    val id: String,
    val title: String,
    val sub: String,
    val probVal: Double,
    val prob: String,
    val cumProbVal: Double? = null,
    val cumProb: String? = null,
    val arrMin: Int,
    val expArrMin: Int? = null,
    val totalDurMin: Int,
    val delta: String,
    val isRare: Boolean,
    val impact: String,
    val branchMin: Double? = null,
    val keepPrefix: Int? = null,
    val segs: List<CascadeSeg>,
    val waits: List<CascadeWait>,
    val delayExt: CascadeDelayExt? = null,
)

data class EffectiveStyleParams(
    val style: StylePreset,
    val theta: Double,
    val miss: Int,
)

data class RouteQueryParams(
    val from: String,
    val to: String,
    val date: String,
    val mode: TicketMode,
    val risk: String,
    val theta: Double,
    val missPenalty: Int,
    val walkPace: WalkPace,
    val minDep: String,
    val maxDep: String,
    val maxTransfers: Int? = null,
    val hubWalks: String? = null,
    val sim: String? = null,
    val deadline: String? = null,
)

object PlannerDomain {
    const val DEFAULT_WIN_SPAN = 180
    const val REVEAL_ROWS = 8
    const val API_ITINERARY_CAP = 40

    fun formatGroupedInt(n: Int): String {
        val sign = if (n < 0) "-" else ""
        val digits = kotlin.math.abs(n).toString()
        if (digits.length <= 3) return "$sign$digits"
        val sb = StringBuilder(digits.length + digits.length / 3 + 1)
        sb.append(sign)
        for (i in digits.indices) {
            if (i > 0 && (digits.length - i) % 3 == 0) {
                sb.append(',')
            }
            sb.append(digits[i])
        }
        return sb.toString()
    }

    fun pct(x: Double?): String {
        if (x == null || !x.isFinite()) return "—"
        return "${(x * 100.0).roundToInt()}%"
    }

    fun pct1(x: Double?): String {
        if (x == null || !x.isFinite()) return "—"
        val tenths = (x * 1000.0).roundToInt()
        return "${tenths / 10}.${abs(tenths % 10)}%"
    }

    fun targetProb(it: ResilientItinerary, data: RouteApiResponse?): Double {
        if (data?.deadlineMin != null && it.metrics.probArriveByDeadline != null) {
            return it.metrics.probArriveByDeadline
        }
        return it.metrics.probWithinFastest20m ?: 0.0
    }

    fun targetTone(p: Double): SemanticTone {
        val r = (p * 100.0).roundToInt()
        return when {
            r >= 75 -> SemanticTone.GOOD
            r >= 50 -> SemanticTone.MID
            else -> SemanticTone.BAD
        }
    }

    fun isTopTier(it: ResilientItinerary): Boolean =
        it.metrics.isParetoOptimal && !it.metrics.isFsdDominated

    fun isItineraryPast(
        it: ResilientItinerary,
        dataDate: String,
        todayISO: String,
        nowMin: Int,
    ): Boolean {
        if (it.forecastStatus == ForecastStatus.COMPLETED) return true
        if (dataDate < todayISO) return true
        if (dataDate == todayISO) {
            val arr = it.effectiveArrMin ?: it.scheduledArrMin.toDouble()
            if (arr.isFinite() && arr < nowMin) return true
        }
        return false
    }

    fun isItineraryInProgress(
        it: ResilientItinerary,
        dataDate: String,
        todayISO: String,
        nowMin: Int,
    ): Boolean {
        if (isItineraryPast(it, dataDate, todayISO, nowMin)) return false
        if (dataDate != todayISO) return false
        val dep = it.effectiveDepMin ?: it.depMin.toDouble()
        return dep.isFinite() && dep < nowMin - 1
    }

    fun legEffDep(lg: LegInfo): Double {
        val shift = lg.liveDepDelayMin ?: lg.liveDelayMin ?: 0.0
        return if (shift > 0.0) lg.depMin + shift else lg.depMin.toDouble()
    }

    fun legEffArr(lg: LegInfo): Double {
        val shift = lg.liveDelayMin
            ?: if (lg.isDelayedEarlierCatch == true) (lg.liveDepDelayMin ?: 0.0) else 0.0
        return if (shift > 0.0) lg.arrMin + shift else lg.arrMin.toDouble()
    }

    fun itinEffDep(it: ResilientItinerary): Double =
        it.effectiveDepMin ?: it.depMin.toDouble()

    fun itinEffArr(it: ResilientItinerary): Double =
        it.effectiveArrMin ?: it.scheduledArrMin.toDouble()

    fun itinEffDur(it: ResilientItinerary): Double =
        it.effectiveDurationMin ?: it.scheduledDurationMin

    fun itinPlanDur(it: ResilientItinerary): Double {
        if (it.hasDelayedEarlierCatch == true) {
            return it.effectiveDurationMin ?: it.scheduledDurationMin
        }
        if (it.scheduledDurationMin.isFinite() && it.scheduledDurationMin > 0.0) {
            return it.scheduledDurationMin
        }
        val schedDep = it.scheduledDepMin ?: it.depMin
        if (it.scheduledArrMin > schedDep) {
            return (it.scheduledArrMin - schedDep).toDouble()
        }
        return it.effectiveDurationMin ?: it.scheduledDurationMin
    }

    fun truncationBannerText(displayed: Int, loaded: Int, totalCandidates: Int): String {
        if (displayed < loaded) {
            val noun = if (displayed == 1) "connection" else "connections"
            return "Showing $displayed $noun ($loaded of $totalCandidates loaded) — narrow the time window or click "
        }
        return "Showing $loaded of $totalCandidates connections — narrow the time window or click "
    }

    fun fastestFilterLabel(fastestOnly: Boolean, hiddenInWin: Int, isTruncated: Boolean): String {
        if (fastestOnly) {
            return if (hiddenInWin > 0) "Fastest ($hiddenInWin hidden)" else "Fastest"
        }
        val extra = if (hiddenInWin > 0) " (+$hiddenInWin)" else ""
        return if (isTruncated) "All in window$extra" else "Showing all$extra"
    }

    fun customWalkInfeasibleSummary(it: ResilientItinerary, hubWalks: Map<String, HubWalkOverride>): String {
        val offenders = ArrayList<String>()
        for (tn in it.transferNodes) {
            val ovKey = tn.overrideKey ?: tn.stationId
            val ov = hubWalks[ovKey] ?: continue
            val effBuf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
            if (ov.walkMin > effBuf) {
                offenders.add("${shortHubName(tn.hubName ?: tn.stationName)} ${ov.walkMin}m > ${effBuf}m")
            }
        }
        if (offenders.isNotEmpty()) return offenders.joinToString(" · ")
        return hubWalks.values.joinToString(" · ") { "${it.label} ${it.walkMin}m" }
    }

    fun legTrackChanged(lg: LegInfo?): TrackChangedFlags {
        if (lg == null) return TrackChangedFlags(dep = false, arr = false)
        val tc = lg.trackChanged == true
        val dep = lg.depTrackChanged ?: (tc && lg.arrTrackChanged != true)
        val arr = lg.arrTrackChanged ?: (tc && lg.depTrackChanged != true)
        return TrackChangedFlags(dep = dep, arr = arr)
    }

    fun isItineraryCanceled(it: ResilientItinerary): Boolean {
        if (it.isCanceled == true) return true
        return it.legs.any { it.liveCanceled || it.isCanceled }
    }

    fun canceledTimeFlags(it: ResilientItinerary): CanceledTimeFlags {
        if (!isItineraryCanceled(it)) return CanceledTimeFlags(strikeDep = false, strikeArr = false)
        val firstLeg = it.legs.firstOrNull()
        val strikeDep = it.legs.isEmpty() || (firstLeg != null && (firstLeg.liveCanceled || firstLeg.isCanceled))
        return CanceledTimeFlags(strikeDep = strikeDep, strikeArr = true)
    }

    val compareItinerariesByTime: Comparator<ResilientItinerary> = Comparator { a, b ->
        val depCmp = a.depMin.compareTo(b.depMin)
        if (depCmp != 0) return@Comparator depCmp
        val cCmp = (if (isItineraryCanceled(a)) 1 else 0) - (if (isItineraryCanceled(b)) 1 else 0)
        if (cCmp != 0) return@Comparator cCmp
        val arrCmp = a.scheduledArrMin.compareTo(b.scheduledArrMin)
        if (arrCmp != 0) return@Comparator arrCmp
        a.id.compareTo(b.id)
    }

    fun isUnviableMultiTransfer(it: ResilientItinerary): Boolean {
        val p = it.metrics.probNoMissedTransfer
        return it.transfers > 0 && p != null && !p.isNaN() && p < 0.05
    }

    fun compareItinerariesByBest(
        a: ResilientItinerary,
        b: ResilientItinerary,
        isPast: (ResilientItinerary) -> Boolean,
        isLate: ((ResilientItinerary) -> Boolean)? = null,
        arrivalDominatedBy: Set<String>,
        winScore: (ResilientItinerary) -> Double,
        isInProgress: ((ResilientItinerary) -> Boolean)? = null,
    ): Int {
        val aCancel = if (isItineraryCanceled(a)) 1 else 0
        val bCancel = if (isItineraryCanceled(b)) 1 else 0
        if (aCancel != bCancel) return aCancel - bCancel
        if (isLate != null) {
            val aLate = if (isLate(a)) 1 else 0
            val bLate = if (isLate(b)) 1 else 0
            if (aLate != bLate) return aLate - bLate
        }
        val aPast = if (isPast(a)) 1 else 0
        val bPast = if (isPast(b)) 1 else 0
        if (aPast != bPast) return aPast - bPast
        if (isInProgress != null) {
            val aIp = if (isInProgress(a)) 1 else 0
            val bIp = if (isInProgress(b)) 1 else 0
            if (aIp != bIp) return aIp - bIp
        }
        val unviableDiff = (if (isUnviableMultiTransfer(a)) 1 else 0) - (if (isUnviableMultiTransfer(b)) 1 else 0)
        if (unviableDiff != 0) return unviableDiff
        val domDiff = (if (a.id in arrivalDominatedBy) 1 else 0) - (if (b.id in arrivalDominatedBy) 1 else 0)
        if (domDiff != 0) return domDiff
        val scoreDiff = winScore(a).compareTo(winScore(b))
        if (scoreDiff != 0) return scoreDiff
        val transfersDiff = a.transfers.compareTo(b.transfers)
        if (transfersDiff != 0) return transfersDiff
        val depDiff = a.depMin.compareTo(b.depMin)
        if (depDiff != 0) return depDiff
        val arrDiff = a.scheduledArrMin.compareTo(b.scheduledArrMin)
        if (arrDiff != 0) return arrDiff
        return a.id.compareTo(b.id)
    }

    fun deadlineBannerState(deadlineMin: Int?, itins: List<ResilientItinerary>): DeadlineBannerState {
        if (deadlineMin == null) return DeadlineBannerState(DeadlineBannerKind.NONE, null)
        if (itins.isEmpty()) return DeadlineBannerState(DeadlineBannerKind.OK, deadlineMin)
        val withProb = itins.filter { it.metrics.probArriveByDeadline != null }
        if (withProb.isEmpty()) {
            return DeadlineBannerState(DeadlineBannerKind.NO_FORECAST, deadlineMin)
        }
        if (withProb.all { (it.metrics.probArriveByDeadline ?: 0.0) < 0.05 }) {
            val hasUnforecastedOnTime = itins.any {
                it.metrics.probArriveByDeadline == null &&
                    !isItineraryCanceled(it) &&
                    (it.effectiveArrMin ?: it.scheduledArrMin.toDouble()) <= deadlineMin
            }
            if (hasUnforecastedOnTime) {
                return DeadlineBannerState(DeadlineBannerKind.NO_FORECAST, deadlineMin)
            }
            return DeadlineBannerState(DeadlineBannerKind.IMPOSSIBLE, null)
        }
        return DeadlineBannerState(DeadlineBannerKind.OK, deadlineMin)
    }

    fun isFeedStale(
        feedTimestamp: Long?,
        nowMs: Long = BerlinClock.nowMs(),
        maxAgeSec: Long = 120L,
    ): Boolean {
        if (feedTimestamp == null || feedTimestamp < 1_000_000_000L) return false
        val ageSec = max(0L, ((nowMs / 1000.0) - feedTimestamp).roundToInt().toLong())
        return ageSec > maxAgeSec
    }

    fun fmtFeedFreshness(
        feedTimestamp: Long?,
        nowMs: Long = BerlinClock.nowMs(),
    ): String? {
        if (feedTimestamp == null || feedTimestamp < 1_000_000_000L) return null
        val ageSec = max(0L, ((nowMs / 1000.0) - feedTimestamp).roundToInt().toLong())
        val prefix = if (ageSec > 120L) "Stale" else "Live"
        if (ageSec < 45L) return "$prefix · just now"
        val ageMin = max(1L, (ageSec / 60.0).roundToInt().toLong())
        if (ageMin < 60L) return "$prefix · ${ageMin}m ago"
        return "$prefix · ${ageMin / 60L}h ago"
    }

    fun liveBadgeState(
        live: LiveOverlay?,
        routeDate: String? = null,
        searchDate: String? = null,
        hasForecast: Boolean = false,
        sims: Int = 0,
        nowMs: Long = BerlinClock.nowMs(),
        todayISO: String = BerlinClock.berlinTodayISO(nowMs),
        ageTxt: String = "",
        sourceLabel: String = "",
    ): LiveBadgeState {
        val viewDate = searchDate ?: routeDate
        val targetDate = viewDate ?: live?.dateStr ?: todayISO
        val liveMatchesView = viewDate == null || live?.dateStr == null || live.dateStr == viewDate
        val matched = if (liveMatchesView) live?.matchedTrips ?: 0 else 0
        val delayed = if (liveMatchesView) live?.delayedTrips ?: 0 else 0
        val effAgeTxt = if (liveMatchesView) ageTxt else ""
        val effSourceLabel = if (liveMatchesView) sourceLabel else ""
        val stale = matched > 0 && sims == 0 && isFeedStale(live?.feedTimestamp, nowMs, 120L)
        val isNonTodayDate = targetDate.isNotEmpty() && targetDate != todayISO
        val isPastDate = targetDate.isNotEmpty() && targetDate < todayISO
        val isNoneSource = !liveMatchesView || live?.lastRefreshSource.isNullOrEmpty() || live.lastRefreshSource == "none"

        val ageSuffix = if (effAgeTxt.isNotEmpty()) " · $effAgeTxt" else ""
        val srcSuffix = if (effSourceLabel.isNotEmpty()) " · $effSourceLabel" else ""
        val matchedFmt = formatGroupedInt(matched)
        val delayedFmt = formatGroupedInt(delayed)

        if (sims > 0) {
            return LiveBadgeState(
                kind = LiveBadgeKind.SIM,
                fullLabel = "Sim ($sims)",
                shortLabel = "Sim $sims",
                popoverSummary = "$matchedFmt trips · $delayedFmt delayed$ageSuffix$srcSuffix",
                isStale = false,
            )
        }
        if (stale) {
            val staleAgeSuffix = if (ageTxt.isNotEmpty()) " · $ageTxt" else ""
            val staleSrcSuffix = if (sourceLabel.isNotEmpty()) " · $sourceLabel" else ""
            return LiveBadgeState(
                kind = LiveBadgeKind.STALE,
                fullLabel = "Stale · ${ageTxt.ifEmpty { "check feed" }}",
                shortLabel = "Stale",
                popoverSummary = "Stale feed · $matchedFmt trips · $delayedFmt delayed$staleAgeSuffix$staleSrcSuffix",
                isStale = true,
            )
        }
        if (matched > 0) {
            val liveAgeSuffix = if (ageTxt.isNotEmpty()) " · $ageTxt" else ""
            val liveSrcSuffix = if (sourceLabel.isNotEmpty()) " · $sourceLabel" else ""
            return LiveBadgeState(
                kind = LiveBadgeKind.LIVE,
                fullLabel = "$delayedFmt delayed",
                shortLabel = "Live",
                popoverSummary = "$matchedFmt trips · $delayedFmt delayed$liveAgeSuffix$liveSrcSuffix",
                isStale = false,
            )
        }
        if (isNonTodayDate && isNoneSource) {
            if (hasForecast) {
                return LiveBadgeState(
                    kind = LiveBadgeKind.FORECAST_ONLY,
                    fullLabel = "Forecast only",
                    shortLabel = "Forecast",
                    popoverSummary = "Forecasts available for $targetDate · live DB feeds only cover today.",
                    isStale = false,
                )
            }
            return LiveBadgeState(
                kind = LiveBadgeKind.SCHEDULED,
                fullLabel = "Scheduled",
                shortLabel = "Scheduled",
                popoverSummary = if (isPastDate) {
                    "Past schedule for $targetDate · live DB feeds only cover today."
                } else {
                    "Scheduled timetable for $targetDate · live DB feeds only cover today."
                },
                isStale = false,
            )
        }
        val offAgeSuffix = if (ageTxt.isNotEmpty()) " · $ageTxt" else ""
        val offSrcSuffix = if (sourceLabel.isNotEmpty()) " · $sourceLabel" else ""
        return LiveBadgeState(
            kind = LiveBadgeKind.OFFLINE,
            fullLabel = "Offline",
            shortLabel = "Offline",
            popoverSummary = "$matchedFmt trips · $delayedFmt delayed$offAgeSuffix$offSrcSuffix",
            isStale = false,
        )
    }

    fun delayTone(delayMin: Double): DelayTone {
        val m = max(0, delayMin.roundToInt())
        return when {
            m >= 10 -> DelayTone.BAD
            m >= 1 -> DelayTone.MID
            else -> DelayTone.GOOD
        }
    }

    fun legEstDepDelay(lg: LegInfo): Int {
        if (lg.liveCanceled) return 0
        return (lg.expectedDepDelayMin ?: lg.liveDepDelayMin ?: lg.liveDelayMin ?: 0.0).roundToInt()
    }

    fun legEstArrDelay(lg: LegInfo): Int {
        if (lg.liveCanceled) return 0
        return (lg.expectedArrDelayMin ?: 0.0).roundToInt()
    }

    fun simulatedLegDelayMin(
        lg: LegInfo,
        simOverrides: Map<String, SimOverride> = emptyMap(),
        simulatedTripIds: List<String> = emptyList(),
    ): Int? {
        if (lg.liveCanceled) return null
        val ov = simOverrides[lg.tripId]
        if (ov != null) {
            return if (ov.canceled) null else ov.delayMin
        }
        if (lg.tripId in simulatedTripIds) {
            val dbArr = lg.liveArrDelayMin ?: lg.liveDelayMin
            return if (dbArr != null && dbArr.isFinite()) dbArr.roundToInt() else null
        }
        return null
    }

    fun displayLegEstArrDelay(
        lg: LegInfo,
        simDelayMin: Int? = null,
        isSingleDirectNoDb: Boolean = false,
        heroExpectedArrMin: Double? = null,
    ): Int {
        if (lg.liveCanceled) return 0
        val base = if (isSingleDirectNoDb && heroExpectedArrMin != null) {
            max(0, (heroExpectedArrMin - lg.arrMin).roundToInt())
        } else {
            legEstArrDelay(lg)
        }
        if (simDelayMin != null && simDelayMin > 0) {
            return max(base, simDelayMin)
        }
        return base
    }

    fun legEstDepMin(lg: LegInfo): Int = lg.depMin + legEstDepDelay(lg)

    fun legEstArrMin(lg: LegInfo): Int = lg.arrMin + legEstArrDelay(lg)

    fun legDbArrDelay(lg: LegInfo): Int? {
        if (lg.liveCanceled || lg.isTelemetryMissing == true || lg.liveDelayMin == null) return null
        return lg.liveDelayMin.roundToInt()
    }

    fun legDbDepDelay(lg: LegInfo): Int? {
        if (lg.liveCanceled || lg.isTelemetryMissing == true || lg.liveDepDelayMin == null) return null
        return lg.liveDepDelayMin.roundToInt()
    }

    fun legDbDiffers(lg: LegInfo): Boolean {
        val db = legDbArrDelay(lg)
        return db != null && abs(legEstArrDelay(lg) - db) >= 2
    }

    fun legDbAgrees(lg: LegInfo): Boolean {
        val db = legDbArrDelay(lg)
        return db != null && abs(legEstArrDelay(lg) - db) < 2
    }

    fun fmtDbStatus(delayMin: Int): String = when {
        delayMin < 0 -> "${delayMin}m"
        delayMin == 0 -> "on time"
        else -> "+${delayMin}m"
    }

    fun fmtDbStatus(delayMin: Double): String = fmtDbStatus(delayMin.roundToInt())

    fun itinEstDepMin(it: ResilientItinerary): Double =
        it.legs.firstOrNull()?.let { legEstDepMin(it).toDouble() } ?: itinEffDep(it)

    fun itinEstArrMin(it: ResilientItinerary): Double =
        it.legs.lastOrNull()?.let { legEstArrMin(it).toDouble() } ?: itinEffArr(it)

    data class TopDbDivergence(val route: String, val dbArrD: Int, val estArrD: Int)

    fun itinTopDbDivergence(it: ResilientItinerary): TopDbDivergence? {
        var bestRoute = ""
        var bestDb = 0
        var bestEst = 0
        var bestGap = -1
        for (lg in it.legs) {
            val dbArrD = legDbArrDelay(lg) ?: continue
            val estArrD = legEstArrDelay(lg)
            val gap = abs(estArrD - dbArrD)
            if (gap < 2) continue
            if (gap > bestGap || (gap == bestGap && estArrD > bestEst)) {
                bestGap = gap
                bestRoute = formatTrainLabel(lg.routeShort, lg.trainCat)
                bestDb = dbArrD
                bestEst = estArrD
            }
        }
        return if (bestGap >= 0) TopDbDivergence(bestRoute, bestDb, bestEst) else null
    }

    fun topFallbackOf(it: ResilientItinerary): TopFallback? {
        var best: TopFallback? = null
        var bestMass = 0.03
        it.transferNodes.forEachIndexed { idx, tn ->
            val leg = it.legs.getOrNull(idx) ?: return@forEachIndexed
            for (fb in tn.fallbacks) {
                val mass = fb.jointProb ?: fb.triggerProb ?: 0.0
                if (mass > bestMass) {
                    bestMass = mass
                    best = TopFallback(
                        option = fb,
                        splitArr = legEffArr(leg),
                        incTripId = leg.tripId,
                        transferIdx = idx,
                    )
                }
            }
        }
        return best
    }

    fun resolveTopFallbackIndex(it: ResilientItinerary, topFallback: TopFallback): Int {
        val incId = topFallback.incTripId
        if (topFallback.transferIdx in it.legs.indices && topFallback.transferIdx in it.transferNodes.indices) {
            val idxLegId = it.legs[topFallback.transferIdx].tripId
            if (incId.isNullOrEmpty() || idxLegId == incId) {
                return topFallback.transferIdx
            }
        }
        if (!incId.isNullOrEmpty()) {
            val idx = it.legs.indexOfFirst { lg -> lg.tripId == incId }
            if (idx in it.transferNodes.indices) return idx
        }
        return it.legs.indexOfFirst { lg -> legEffArr(lg) == topFallback.splitArr }
            .takeIf { idx -> idx in it.transferNodes.indices } ?: -1
    }

    private fun matchesFallbackOption(
        primary: ResilientItinerary,
        splitIdx: Int,
        fb: FallbackOption,
        alt: ResilientItinerary,
    ): Boolean {
        if (isItineraryCanceled(alt)) return false
        val incLeg = primary.legs.getOrNull(splitIdx) ?: return false
        val stayOnBoard = isStayOnBoardFallback(incLeg, fb)
        val fbSchedArr = fb.scheduledFinalArrMin ?: fb.expectedFinalArrMin.roundToInt()
        val prefixEnd = if (stayOnBoard) splitIdx else splitIdx + 1
        if (alt.legs.size <= prefixEnd) return false
        for (j in 0 until prefixEnd) {
            val pTid = primary.legs[j].tripId
            if (pTid.isEmpty() || alt.legs[j].tripId != pTid) return false
        }
        val altTail = alt.legs.subList(prefixEnd, alt.legs.size)
        return if (fb.fallbackLegs.isNotEmpty()) {
            altTail.size == fb.fallbackLegs.size &&
                altTail.indices.all { i ->
                    val fTid = fb.fallbackLegs[i].tripId
                    fTid.isNotEmpty() && altTail[i].tripId == fTid
                }
        } else {
            fb.nextTripId.isNotEmpty() &&
                altTail.first().tripId == fb.nextTripId &&
                (altTail.size == 1 || abs(alt.scheduledArrMin - fbSchedArr) <= 2)
        }
    }

    fun partitionAlternativesForFallback(
        primary: ResilientItinerary,
        alternatives: List<ResilientItinerary>,
        topFallback: TopFallback?,
    ): PartitionedAlternatives {
        if (topFallback == null || alternatives.isEmpty() || isItineraryCanceled(primary)) {
            return PartitionedAlternatives(matchedFallbackAlt = null, extraAlternatives = alternatives)
        }
        val splitIdx = resolveTopFallbackIndex(primary, topFallback)
        if (splitIdx < 0) {
            return PartitionedAlternatives(matchedFallbackAlt = null, extraAlternatives = alternatives)
        }
        val fb = topFallback.option

        var matched: ResilientItinerary? = null
        var matchedTripIds: List<String>? = null
        val extras = ArrayList<ResilientItinerary>(alternatives.size)
        for (alt in alternatives) {
            if (matchesFallbackOption(primary, splitIdx, fb, alt)) {
                val altTripIds = alt.legs.map { it.tripId }
                if (matched == null) {
                    matched = alt
                    matchedTripIds = altTripIds
                } else if (altTripIds != matchedTripIds) {
                    // Do not silently drop a distinct itinerary matched only via empty-fallbackLegs heuristic.
                    extras.add(alt)
                }
            } else {
                extras.add(alt)
            }
        }
        return PartitionedAlternatives(matchedFallbackAlt = matched, extraAlternatives = extras)
    }

    private fun buildFallbackWaitText(
        primary: ResilientItinerary,
        splitIdx: Int,
        fb: FallbackOption,
        stayOnBoard: Boolean,
    ): String {
        if (stayOnBoard) return "stay"
        val missedLeg = primary.legs.getOrNull(splitIdx + 1)
        val fbEffDep = fb.nextEffDepMin ?: fb.nextDepMin.toDouble()
        val missedDep = fb.missedDepMin ?: missedLeg?.let { legEffDep(it).roundToInt() }
        val addedWaitMin = when {
            fb.waitAddedMin.isFinite() && fb.waitAddedMin.roundToInt() > 0 -> fb.waitAddedMin.roundToInt()
            missedDep != null -> max(0, (fbEffDep - missedDep).roundToInt())
            else -> 0
        }
        return formatFallbackWaitDelta(addedWaitMin)
    }

    private fun buildFallbackLegItems(
        primary: ResilientItinerary,
        splitIdx: Int,
        fb: FallbackOption,
        stayOnBoard: Boolean,
        matchedAlt: ResilientItinerary?,
    ): List<MiniCascadeLegItem> {
        val incLeg = primary.legs.getOrNull(splitIdx)
        val prefixEnd = if (stayOnBoard) splitIdx else splitIdx + 1
        val tailLegs = if (matchedAlt != null && prefixEnd < matchedAlt.legs.size) {
            matchedAlt.legs.subList(prefixEnd, matchedAlt.legs.size)
        } else {
            emptyList()
        }
        val fallbackFirstCat = tailLegs.firstOrNull()?.trainCat.orEmpty()
            .ifEmpty { if (stayOnBoard) incLeg?.trainCat.orEmpty() else "" }
        if (fb.fallbackLegs.isNotEmpty()) {
            val paired = fb.fallbackLegs.mapIndexedNotNull { idx, fl ->
                val cat = tailLegs.getOrNull(idx)?.trainCat.orEmpty()
                    .ifEmpty { if (idx == 0) fallbackFirstCat else "" }
                val lbl = formatTrainLabel(fl.routeShort, cat)
                if (lbl.isEmpty()) null else MiniCascadeLegItem(lbl, cat)
            }
            if (paired.isNotEmpty()) return paired
        }
        if (tailLegs.isNotEmpty()) {
            val fromAlt = tailLegs.mapNotNull { lg ->
                val lbl = formatTrainLabel(lg.routeShort, lg.trainCat)
                if (lbl.isEmpty()) null else MiniCascadeLegItem(lbl, lg.trainCat)
            }
            if (fromAlt.isNotEmpty()) return fromAlt
        }
        val lbl = formatTrainLabel(fb.nextRouteShort, fallbackFirstCat)
        return listOf(MiniCascadeLegItem(lbl.ifEmpty { "Alt" }, fallbackFirstCat))
    }

    fun buildMiniCascadeBranches(
        primary: ResilientItinerary,
        alternatives: List<ResilientItinerary>,
        topFallback: TopFallback?,
    ): MiniCascadeModel? {
        if (isItineraryCanceled(primary) || primary.legs.isEmpty()) return null
        val topFbSplitIdx = if (topFallback != null) resolveTopFallbackIndex(primary, topFallback) else -1
        val hasTopFb = topFallback != null && topFbSplitIdx >= 0
        if (!hasTopFb && alternatives.isEmpty()) return null

        val effArr = itinEffArr(primary)
        val planSchedArr = if (primary.hasDelayedEarlierCatch == true) effArr.roundToInt() else primary.scheduledArrMin
        val okProb = if (primary.transfers == 0) 1.0 else primary.metrics.probNoMissedTransfer

        val draftBranches = ArrayList<MiniCascadeBranch>(1 + alternatives.size)
        val consumedAltIds = HashSet<String>()
        val seenFallbackTripKeys = HashSet<String>()
        var matchedTopAlt: ResilientItinerary? = null
        var isHotRisk = false

        if (hasTopFb && topFallback != null) {
            val fb = topFallback.option
            val partitioned = partitionAlternativesForFallback(primary, alternatives, topFallback)
            matchedTopAlt = partitioned.matchedFallbackAlt
            val extraSet = partitioned.extraAlternatives.mapTo(HashSet()) { it.id }
            for (alt in alternatives) {
                if (alt.id !in extraSet) consumedAltIds.add(alt.id)
            }
            if (matchedTopAlt != null && matchedTopAlt.legs.all { it.tripId.isNotEmpty() }) {
                seenFallbackTripKeys.add(matchedTopAlt.legs.joinToString("|") { it.tripId })
            }
            val stayOnBoard = isStayOnBoardFallback(primary.legs[topFbSplitIdx], fb)
            val fbSchedArr = matchedTopAlt?.scheduledArrMin ?: fb.scheduledFinalArrMin ?: fb.expectedFinalArrMin.roundToInt()
            val slip = fbSchedArr - planSchedArr
            val jp = fb.jointProb ?: fb.triggerProb ?: 0.0
            val fbDominates = okProb != null && fb.jointProb != null && fb.jointProb.isFinite() && fb.jointProb > okProb
            isHotRisk = fbDominates || (jp >= 0.25 && slip >= 50) || hasUnabsorbedChronicTrain(primary)

            draftBranches.add(
                MiniCascadeBranch(
                    key = "top:${topFbSplitIdx}:${fb.nextTripId}:${fbSchedArr}",
                    splitIdx = topFbSplitIdx,
                    stayOnBoard = stayOnBoard,
                    waitText = buildFallbackWaitText(primary, topFbSplitIdx, fb, stayOnBoard),
                    legItems = buildFallbackLegItems(primary, topFbSplitIdx, fb, stayOnBoard, matchedTopAlt),
                    arrMin = fbSchedArr,
                    slipMin = slip,
                    jointProb = fb.jointProb?.takeIf { it.isFinite() },
                    triggerProb = fb.triggerProb?.takeIf { it.isFinite() },
                    cumProb = null,
                    ownOkProb = matchedTopAlt?.let { if (it.transfers == 0) 1.0 else it.metrics.probNoMissedTransfer },
                    ownTransfers = matchedTopAlt?.transfers,
                    isDirect = matchedTopAlt?.transfers == 0,
                    isCanceled = false,
                    isTopFallback = true,
                    isMatchedFallback = true,
                    isDifferentFirstTrain = false,
                    openDepId = matchedTopAlt?.id,
                    fallbackOption = fb,
                    altItinerary = matchedTopAlt,
                )
            )
        }

        for (alt in alternatives) {
            if (alt.id in consumedAltIds) continue
            val altTripKey = if (alt.legs.isNotEmpty() && alt.legs.all { it.tripId.isNotEmpty() }) {
                alt.legs.joinToString("|") { it.tripId }
            } else null

            // Try matching against any transferNode fallback on primary to recover real jointProb & wait.
            var bestMatchIdx = -1
            var bestMatchFb: FallbackOption? = null
            var bestMatchMass = -1.0
            if (!isItineraryCanceled(alt)) {
                primary.transferNodes.forEachIndexed { idx, tn ->
                    if (idx !in primary.legs.indices) return@forEachIndexed
                    for (fb in tn.fallbacks) {
                        if (hasTopFb && topFallback != null && idx == topFbSplitIdx && fb === topFallback.option) continue
                        if (matchesFallbackOption(primary, idx, fb, alt)) {
                            val mass = fb.jointProb ?: fb.triggerProb ?: 0.0
                            if (mass > bestMatchMass) {
                                bestMatchMass = mass
                                bestMatchIdx = idx
                                bestMatchFb = fb
                            }
                        }
                    }
                }
            }

            if (bestMatchFb != null && bestMatchIdx >= 0) {
                if (altTripKey != null && !seenFallbackTripKeys.add(altTripKey)) {
                    continue
                }
                val fb = bestMatchFb!!
                val stayOnBoard = isStayOnBoardFallback(primary.legs[bestMatchIdx], fb)
                val arrMin = alt.scheduledArrMin
                draftBranches.add(
                    MiniCascadeBranch(
                        key = "alt:${alt.id}",
                        splitIdx = bestMatchIdx,
                        stayOnBoard = stayOnBoard,
                        waitText = buildFallbackWaitText(primary, bestMatchIdx, fb, stayOnBoard),
                        legItems = buildFallbackLegItems(primary, bestMatchIdx, fb, stayOnBoard, alt),
                        arrMin = arrMin,
                        slipMin = arrMin - planSchedArr,
                        jointProb = fb.jointProb?.takeIf { it.isFinite() },
                        triggerProb = fb.triggerProb?.takeIf { it.isFinite() },
                        cumProb = null,
                        ownOkProb = if (alt.transfers == 0) 1.0 else alt.metrics.probNoMissedTransfer,
                        ownTransfers = alt.transfers,
                        isDirect = alt.transfers == 0,
                        isCanceled = false,
                        isTopFallback = false,
                        isMatchedFallback = true,
                        isDifferentFirstTrain = false,
                        openDepId = alt.id,
                        fallbackOption = fb,
                        altItinerary = alt,
                    )
                )
            } else {
                // Unmatched same-departure alternative (e.g. different earlier train or no fallback entry).
                var prefix = 0
                val maxPrefix = min(primary.legs.size, alt.legs.size)
                while (prefix < maxPrefix) {
                    val pTid = primary.legs[prefix].tripId
                    val aTid = alt.legs[prefix].tripId
                    if (pTid.isEmpty() || aTid.isEmpty() || pTid != aTid) break
                    prefix++
                }
                val altCanc = isItineraryCanceled(alt)
                val splitIdx: Int
                val tailLegs: List<LegInfo>
                val waitText: String
                if (prefix >= 1 && prefix < alt.legs.size) {
                    splitIdx = prefix - 1
                    tailLegs = alt.legs.subList(prefix, alt.legs.size)
                    val missedLeg = primary.legs.getOrNull(prefix)
                    val waitMin = if (missedLeg != null) {
                        max(0, (legEffDep(tailLegs[0]) - legEffDep(missedLeg)).roundToInt())
                    } else 0
                    waitText = formatFallbackWaitDelta(waitMin)
                } else {
                    splitIdx = -1
                    tailLegs = alt.legs
                    waitText = ""
                }
                val legItems = tailLegs.mapNotNull { lg ->
                    val lbl = formatTrainLabel(lg.routeShort, lg.trainCat)
                    if (lbl.isEmpty()) null else MiniCascadeLegItem(lbl, lg.trainCat)
                }.ifEmpty { listOf(MiniCascadeLegItem("Alt", "")) }
                val arrMin = if (altCanc) alt.scheduledArrMin else itinEffArr(alt).roundToInt()
                draftBranches.add(
                    MiniCascadeBranch(
                        key = "alt:${alt.id}",
                        splitIdx = splitIdx,
                        stayOnBoard = false,
                        waitText = waitText,
                        legItems = legItems,
                        arrMin = arrMin,
                        slipMin = arrMin - planSchedArr,
                        jointProb = null,
                        triggerProb = null,
                        cumProb = null,
                        ownOkProb = if (altCanc) null else if (alt.transfers == 0) 1.0 else alt.metrics.probNoMissedTransfer,
                        ownTransfers = alt.transfers,
                        isDirect = !altCanc && alt.transfers == 0,
                        isCanceled = altCanc,
                        isTopFallback = false,
                        isMatchedFallback = false,
                        isDifferentFirstTrain = splitIdx < 0,
                        openDepId = alt.id,
                        fallbackOption = null,
                        altItinerary = alt,
                    )
                )
            }
        }

        if (draftBranches.isEmpty()) return null

        val sortedBranches = draftBranches.withIndex().sortedWith(
            compareBy<IndexedValue<MiniCascadeBranch>>(
                { it.value.arrMin },
                { if (it.value.isMatchedFallback) 0 else 1 },
                { if (it.value.isTopFallback) 0 else 1 },
                { -(it.value.jointProb ?: -1.0) },
                { it.index },
            )
        ).map { it.value }

        val cumProbs = if (okProb != null && okProb.isFinite()) {
            val timed = ArrayList<TimedProbability>(1 + sortedBranches.size)
            timed.add(TimedProbability(arrMin = planSchedArr.toDouble(), prob = okProb, isPrimary = true))
            for (b in sortedBranches) {
                timed.add(
                    TimedProbability(
                        arrMin = b.arrMin.toDouble(),
                        prob = if (b.isMatchedFallback && b.jointProb != null && b.jointProb.isFinite()) b.jointProb else null,
                        isPrimary = false,
                    )
                )
            }
            cumulativeProbsByArrival(timed)
        } else {
            emptyList()
        }

        val finalBranches = sortedBranches.mapIndexed { idx, b ->
            val cp = cumProbs.getOrNull(idx + 1)
            b.copy(cumProb = cp)
        }

        val collapsedIdx = finalBranches.indexOfFirst { it.cumProb != null }
            .takeIf { it >= 0 }
            ?: finalBranches.indexOfFirst { it.isTopFallback }.takeIf { it >= 0 }
            ?: 0

        val trunkSplitIdx = finalBranches.filter { it.splitIdx >= 0 }.minOfOrNull { it.splitIdx } ?: -1

        val resolvedBranches = if (trunkSplitIdx >= 0) {
            finalBranches.map { b ->
                if (b.splitIdx > trunkSplitIdx) {
                    val prefixEnd = if (b.stayOnBoard) b.splitIdx else b.splitIdx + 1
                    val startIdx = trunkSplitIdx + 1
                    val shared = if (startIdx < prefixEnd && prefixEnd <= primary.legs.size) {
                        primary.legs.subList(startIdx, prefixEnd).mapNotNull { lg ->
                            val lbl = formatTrainLabel(lg.routeShort, lg.trainCat)
                            if (lbl.isEmpty()) null else MiniCascadeLegItem(lbl, lg.trainCat)
                        }
                    } else {
                        emptyList()
                    }
                    b.copy(sharedPrefixLegs = shared)
                } else {
                    b
                }
            }
        } else {
            finalBranches
        }

        return MiniCascadeModel(
            branches = resolvedBranches,
            collapsedBranchIndex = collapsedIdx,
            extraBranchCount = max(0, resolvedBranches.size - 1),
            trunkSplitIdx = trunkSplitIdx,
            isHotRisk = isHotRisk,
            okProb = okProb,
            planSchedArr = planSchedArr,
            matchedTopFallbackAlt = matchedTopAlt,
        )
    }

    const val MINI_CASCADE_GAP_MIN = 6
    const val MINI_CASCADE_GAP_MAX = 46

    /**
     * Capped transfer connector width (in logical dp/px) for Option C ("Ride-scaled + capped gaps").
     * Keeps short transfers visually compact (`6dp` min) and prevents long waits from dominating (`46dp` max).
     */
    fun miniCascadeGapDp(bufferMin: Int): Float =
        bufferMin.coerceIn(MINI_CASCADE_GAP_MIN, MINI_CASCADE_GAP_MAX).toFloat()

    /**
     * Shows a compact inline minute label above a MiniCascade transfer dash only at the extremes:
     * tight transfers (`buf <= 10m`) and long waits (`buf >= 30m`).
     */
    fun shouldShowMiniCascadeGapLabel(bufferMin: Int): Boolean =
        bufferMin <= 10 || bufferMin >= 30

    data class MiniCascadeRowLayout(
        val legWidths: List<Int>,
        val gapWidths: List<Int>,
    )

    /**
     * Option C ("Ride-scaled + capped gaps") row allocator for MiniCascade Plan A.
     *
     * - Train leg pills scale proportionally by effective ride duration (water-fill with legible min widths).
     * - Transfer connectors use a fixed capped scale (`6..46` dp/px) with zero stretching across slack.
     * - On narrow viewports where `sum(legMinWidths) + sum(desiredGaps) > chainWidth`, gaps compress
     *   first toward `minGapFloor` (preserving relative ordering), then legs squeeze via water-fill.
     */
    fun computeMiniCascadeRowLayout(
        chainWidth: Int,
        legDurations: List<Double>,
        legMinWidths: List<Int>,
        gapBuffers: List<Int>,
        scale: Float = 1f,
        minGapFloor: Int = MINI_CASCADE_GAP_MIN,
    ): MiniCascadeRowLayout {
        val nLegs = legDurations.size
        if (nLegs == 0) return MiniCascadeRowLayout(emptyList(), emptyList())
        val safeScale = if (scale.isFinite() && scale > 0f) scale else 1f
        val totalW = max(nLegs, chainWidth)
        val nGaps = nLegs - 1

        if (nLegs == 1) {
            return MiniCascadeRowLayout(listOf(totalW), emptyList())
        }

        val defaultMinW = (24f * safeScale).roundToInt().coerceIn(1, totalW)
        val minWs = IntArray(nLegs) { i ->
            (legMinWidths.getOrNull(i) ?: defaultMinW).coerceIn(1, totalW)
        }
        val durs = DoubleArray(nLegs) { i ->
            val d = legDurations[i]
            if (d.isFinite() && d > 0.0) d else 1.0
        }
        val desiredGaps = IntArray(nGaps) { i ->
            val buf = gapBuffers.getOrNull(i) ?: 10
            (miniCascadeGapDp(buf) * safeScale).roundToInt()
        }

        val minLegSum = minWs.sum()
        val desiredGapSum = desiredGaps.sum()

        // Compress gaps first if min pills + capped gaps would overflow the row.
        val baseFloor = max(1, (minGapFloor * safeScale).roundToInt())
        val maxAllowedGapSum = max(0, totalW - nLegs)
        val gapFloor = min(
            baseFloor,
            min(
                maxAllowedGapSum / max(1, nGaps),
                max(1, totalW / max(1, nLegs * 6)),
            ),
        )
        val gapWidths = desiredGaps.copyOf()

        if (minLegSum + desiredGapSum > totalW) {
            val maxGapBudget = min(maxAllowedGapSum, max(nGaps * gapFloor, totalW - minLegSum))
            if (desiredGapSum > maxGapBudget) {
                val effFloors = IntArray(nGaps) { min(desiredGaps[it], gapFloor) }
                val floorSum = effFloors.sum()
                val excessSum = (0 until nGaps).sumOf { desiredGaps[it] - effFloors[it] }
                val availExcess = max(0, maxGapBudget - floorSum)
                if (excessSum <= 0 || availExcess <= 0) {
                    for (i in 0 until nGaps) gapWidths[i] = effFloors[i]
                } else {
                    // Largest-remainder (Hamilton) distribution capped at desiredGaps[i] so tight gaps
                    // are never stretched above their cap and relative gap ordering is strictly preserved.
                    val ratio = min(1.0, availExcess.toDouble() / excessSum.toDouble())
                    val rems = ArrayList<Triple<Int, Double, Int>>(nGaps)
                    var usedGap = 0
                    for (i in 0 until nGaps) {
                        val excess = desiredGaps[i] - effFloors[i]
                        val exact = excess * ratio
                        val floored = kotlin.math.floor(exact).toInt()
                        val g = min(desiredGaps[i], effFloors[i] + floored)
                        gapWidths[i] = g
                        usedGap += g
                        if (g < desiredGaps[i]) {
                            rems.add(Triple(i, exact - floored, excess))
                        }
                    }
                    var rem = maxGapBudget - usedGap
                    if (rem > 0 && rems.isNotEmpty()) {
                        rems.sortWith(
                            compareByDescending<Triple<Int, Double, Int>> { it.second }
                                .thenByDescending { it.third }
                                .thenBy { it.first },
                        )
                        var k = 0
                        while (k < rems.size && rem > 0) {
                            gapWidths[rems[k].first] += 1
                            rem -= 1
                            k++
                        }
                    }
                }
            }
        }

        var totalGapW = gapWidths.sum()
        if (totalGapW > maxAllowedGapSum) {
            var over = totalGapW - maxAllowedGapSum
            var i = nGaps - 1
            while (i >= 0 && over > 0) {
                val take = min(gapWidths[i], over)
                gapWidths[i] -= take
                over -= take
                i--
            }
            totalGapW = gapWidths.sum()
        }

        val availForLegs = max(nLegs, totalW - totalGapW)
        val legWidths = IntArray(nLegs)

        if (minLegSum <= availForLegs) {
            // Water-fill proportional to ride duration with legible min floors.
            val floatWs = DoubleArray(nLegs)
            val locked = BooleanArray(nLegs)
            var remainingW = availForLegs.toDouble()
            var remainingDur = durs.sum()

            repeat(nLegs) {
                var lockedAny = false
                for (i in 0 until nLegs) {
                    if (locked[i]) continue
                    val share = if (remainingDur > 0.0) {
                        (durs[i] / remainingDur) * remainingW
                    } else {
                        remainingW / max(1, nLegs)
                    }
                    if (share < minWs[i].toDouble()) {
                        floatWs[i] = minWs[i].toDouble()
                        remainingW -= minWs[i]
                        remainingDur -= durs[i]
                        locked[i] = true
                        lockedAny = true
                    }
                }
                if (!lockedAny) return@repeat
            }

            val freeIdxs = (0 until nLegs).filter { !locked[it] }
            if (freeIdxs.isEmpty()) {
                for (i in 0 until nLegs) legWidths[i] = floatWs[i].roundToInt()
            } else {
                val freeDurSum = max(1e-6, freeIdxs.sumOf { durs[it] })
                var used = 0
                for (i in 0 until nLegs) {
                    if (locked[i]) {
                        legWidths[i] = floatWs[i].roundToInt()
                        used += legWidths[i]
                    }
                }
                var freeUsed = 0
                freeIdxs.forEachIndexed { k, idx ->
                    val w = if (k == freeIdxs.lastIndex) {
                        max(minWs[idx], availForLegs - used - freeUsed)
                    } else {
                        max(
                            minWs[idx],
                            ((durs[idx] / freeDurSum) * max(0, availForLegs - used)).roundToInt(),
                        )
                    }
                    legWidths[idx] = w
                    freeUsed += w
                }
            }
        } else {
            // Extreme narrow squeeze: short pills keep natural width, long pills share the squeeze.
            val active = BooleanArray(nLegs) { true }
            var remaining = availForLegs
            while (true) {
                val activeIdxs = (0 until nLegs).filter { active[it] }
                if (activeIdxs.isEmpty()) break
                val fairShare = max(1, remaining / activeIdxs.size)
                var lockedAny = false
                for (idx in activeIdxs) {
                    if (minWs[idx] <= fairShare) {
                        legWidths[idx] = minWs[idx]
                        remaining = max(0, remaining - minWs[idx])
                        active[idx] = false
                        lockedAny = true
                    }
                }
                if (!lockedAny) {
                    val activeSum = max(1, activeIdxs.sumOf { minWs[it] })
                    var used = 0
                    activeIdxs.forEachIndexed { k, idx ->
                        val share = if (k == activeIdxs.lastIndex) {
                            max(1, remaining - used)
                        } else {
                            max(1, (minWs[idx].toLong() * remaining / activeSum).toInt())
                        }
                        legWidths[idx] = share
                        used += share
                    }
                    break
                }
            }
        }

        // Final rounding guard: ensure sum(legWidths) + sum(gapWidths) == totalW without
        // cutting below minWs when slack remains on any leg.
        val diff = totalW - totalGapW - legWidths.sum()
        if (diff > 0) {
            var widestIdx = 0
            for (i in 1 until nLegs) {
                if (legWidths[i] > legWidths[widestIdx]) widestIdx = i
            }
            legWidths[widestIdx] += diff
        } else if (diff < 0) {
            var excess = -diff
            while (excess > 0) {
                var pickIdx = -1
                var maxSlack = 0
                for (i in 0 until nLegs) {
                    val slack = legWidths[i] - minWs[i]
                    if (slack > maxSlack) {
                        maxSlack = slack
                        pickIdx = i
                    }
                }
                if (pickIdx < 0) break
                val take = min(maxSlack, excess)
                legWidths[pickIdx] -= take
                excess -= take
            }
            while (excess > 0) {
                var widestIdx = 0
                for (i in 1 until nLegs) {
                    if (legWidths[i] > legWidths[widestIdx]) widestIdx = i
                }
                val avail = max(0, legWidths[widestIdx] - 1)
                if (avail == 0) break
                val take = min(avail, excess)
                legWidths[widestIdx] -= take
                excess -= take
            }
        }

        return MiniCascadeRowLayout(
            legWidths = legWidths.toList(),
            gapWidths = gapWidths.toList(),
        )
    }

    fun formatFallbackWaitDelta(minutes: Int): String = when {
        minutes <= 0 -> ""
        minutes >= 120 -> "+${ForecastDomain.fmtOpensIn(minutes)}"
        else -> "+${minutes}m"
    }

    fun cumulativeFallbackProb(okProb: Double?, fallbackProb: Double?): Double? {
        if (okProb == null || !okProb.isFinite() || fallbackProb == null || !fallbackProb.isFinite()) {
            return null
        }
        return (max(0.0, okProb) + max(0.0, fallbackProb)).coerceIn(0.0, 1.0)
    }

    fun fmtScenarioProb(prob: Double?, known: Boolean = true): String = when {
        !known || prob == null || !prob.isFinite() -> "—"
        prob > 0.0 && prob < 0.005 -> "<1%"
        else -> pct(prob)
    }

    data class TimedProbability(
        val arrMin: Double,
        val prob: Double?,
        val isPrimary: Boolean = false,
    )

    /**
     * Computes arrival-ordered cumulative probability (clamped to `[0, 1]`) for each item in
     * original index order. Items with null/non-finite probabilities yield `null`.
     */
    fun cumulativeProbsByArrival(items: List<TimedProbability>): List<Double?> {
        if (items.isEmpty()) return emptyList()
        val out = MutableList<Double?>(items.size) { null }
        val knownIndices = items.indices.filter { i ->
            val p = items[i].prob
            p != null && p.isFinite()
        }.sortedWith(
            compareBy<Int>(
                { items[it].arrMin },
                { if (items[it].isPrimary) 0 else 1 },
                { it },
            )
        )
        var running = 0.0
        for (idx in knownIndices) {
            running = (running + max(0.0, items[idx].prob ?: 0.0)).coerceIn(0.0, 1.0)
            out[idx] = running
        }
        return out
    }

    fun formatCascadeProbLabel(sc: CascadeScenario, compact: Boolean = false): String {
        val cum = sc.cumProb ?: return sc.prob
        if (sc.id == "A" && cum == sc.prob) return sc.prob
        return if (compact) cum else "$cum (+${sc.prob})"
    }

    fun formatCascadeChipSub(sc: CascadeScenario): String {
        val time = BerlinClock.fmtTime(sc.arrMin)
        val hasCumExtra = sc.cumProb != null && !(sc.id == "A" && sc.cumProb == sc.prob)
        if (!hasCumExtra) return "$time · ${sc.delta}"
        val shortDelta = sc.delta.removeSuffix(" later")
        return "$time · $shortDelta (+${sc.prob})"
    }

    fun ledgerColumnLabels(hasAnyLive: Boolean, hasSimulated: Boolean = false): LedgerColumnLabels = when {
        !hasAnyLive && hasSimulated -> LedgerColumnLabels("Sim", "What-if · Est if ≠")
        hasAnyLive && hasSimulated -> LedgerColumnLabels("DB/Sim", "DB/Sim left · Est if ≠")
        hasAnyLive -> LedgerColumnLabels("DB", "DB left · Est if ≠")
        else -> LedgerColumnLabels("Sched", "Sched left · Est if ≠")
    }

    fun detailVerdict(
        it: ResilientItinerary?,
        routeData: RouteApiResponse?,
        dlImpossible: Boolean,
        dlStr: String,
        isPast: Boolean = false,
        isInProgress: Boolean = false,
    ): DetailVerdict? {
        if (it == null || routeData == null || isItineraryCanceled(it)) return null
        if (dlImpossible) {
            return DetailVerdict(DetailVerdictKind.WARN, "Cannot arrive by $dlStr")
        }
        if (isPast || isInProgress) return null
        if (routeData.itineraries.size <= 1) return null
        if (it.id == routeData.bestTradeoffId) {
            val deltaTxt = BerlinClock.fmtDelta(it.metrics.deltaVsFastestMin)
            val suffix = if (deltaTxt == "Fastest") "fastest overall" else "$deltaTxt vs fastest"
            return DetailVerdict(DetailVerdictKind.BEST, "Best trade-off · $suffix")
        }
        val reliableEnough = it.transfers == 0 || (it.metrics.probNoMissedTransfer ?: 0.0) >= 0.75
        if (it.metrics.isParetoOptimal && !it.metrics.isFsdDominated && reliableEnough) {
            return DetailVerdict(DetailVerdictKind.GOOD, "Top trade-off")
        }
        return null
    }

    fun legExpectedOverrun(lg: LegInfo): Int {
        val exp = lg.expectedArrDelayMin ?: 0.0
        val raw = if (lg.liveDelayMin != null) max(lg.liveDelayMin, exp) else exp
        return max(0, raw.roundToInt())
    }

    fun legResidualOverrun(lg: LegInfo): Int {
        val full = legExpectedOverrun(lg)
        val liveShift = max(
            0.0,
            lg.liveDelayMin ?: if (lg.isDelayedEarlierCatch == true) (lg.liveDepDelayMin ?: 0.0) else 0.0
        )
        return max(0, full - liveShift.roundToInt())
    }

    fun legShadowOverrun(lg: LegInfo): Int {
        val full = legExpectedOverrun(lg)
        val shownShift = max(0.0, legEffArr(lg) - lg.arrMin)
        return max(0, full - shownShift.roundToInt())
    }

    fun hasUnabsorbedChronicTrain(it: ResilientItinerary): Boolean {
        val tns = it.transferNodes
        return it.legs.withIndex().any { (i, lg) ->
            if (i >= tns.size) return@any false
            val tn = tns[i]
            if (tn.isDelayedEarlierCatch == true) return@any false
            if (tn.catchProb != null && tn.catchProb >= 0.8) return@any false
            val expDelay = legResidualOverrun(lg)
            val buf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
            val puf = buf - tn.minTransferMin
            expDelay >= 12 && expDelay > puf - 1
        }
    }

    private fun fmtIntOrDecimal(v: Double): String {
        val rounded = v.roundToInt()
        return if (abs(v - rounded) < 1e-6) rounded.toString() else v.toString()
    }

    fun transferRiskAssessment(
        it: ResilientItinerary,
        tn: TransferNode,
        idx: Int,
        simulatedTripIds: List<String> = emptyList(),
    ): TransferRiskAssessment {
        val leg = it.legs.getOrNull(idx)
        val nextLeg = it.legs.getOrNull(idx + 1)
        if (nextLeg?.liveCanceled == true) {
            return TransferRiskAssessment(RiskLevel.BAD, "Canceled onward train")
        }
        if (leg?.liveCanceled == true) {
            return TransferRiskAssessment(RiskLevel.BAD, "Canceled incoming train")
        }
        val cp = tn.catchProb
        val fb0 = tn.fallbacks.firstOrNull()
        val planSchedArr = if (it.hasDelayedEarlierCatch == true) itinEffArr(it).roundToInt() else it.scheduledArrMin
        val fbLater = fb0?.let { fbLaterMin(it, planSchedArr) }
        val fbPenalty = fbLater?.let { max(0, it) }
        fun withFallback(base: String): String =
            if (fbPenalty != null && fbPenalty >= 20) "$base · fallback ${fmtLater(fbPenalty)}" else base

        if (tn.isDelayedEarlierCatch == true) {
            val recMiss = tn.recoveryMissProb ?: 0.0
            val nextTrain = formatTrainLabel(nextLeg?.routeShort, nextLeg?.trainCat).ifEmpty { "train" }
            if (recMiss >= 0.15) {
                return TransferRiskAssessment(
                    level = if (cp != null && cp < 0.7) RiskLevel.BAD else RiskLevel.MID,
                    reason = "${pct(recMiss)} miss risk if $nextTrain recovers early",
                )
            }
            if (cp != null && cp < 0.35) return TransferRiskAssessment(RiskLevel.BAD, withFallback("likely miss"))
            if (cp != null && cp < 0.5) return TransferRiskAssessment(RiskLevel.BAD, withFallback("high miss risk"))
            if (cp != null && cp < 0.72) return TransferRiskAssessment(RiskLevel.MID, "delayed earlier catch")
            return TransferRiskAssessment(RiskLevel.GOOD, "catches delayed $nextTrain")
        }

        val buf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
        val puf = buf - tn.minTransferMin
        val schedBuf = tn.scheduledBufferMin
        val schedPuf = schedBuf - tn.minTransferMin
        val liveArrDelay = leg?.liveDelayMin?.takeIf { it > 0.0 } ?: 0.0
        val nextLiveDep = nextLeg?.liveDepDelayMin?.takeIf { it > 0.0 } ?: 0.0
        val netLiveOverrun = liveArrDelay - nextLiveDep
        val expDelay = leg?.let { legResidualOverrun(it) } ?: 0
        val telemMissing = leg?.isTelemetryMissing == true
        val isLiveDriven = leg != null && !telemMissing && leg.liveDelayMin != null &&
            leg.liveDelayMin >= 12.0 && expDelay <= liveArrDelay + 1.0
        val hasTelemetry = leg != null && !telemMissing && (
            leg.isMlForecast == true ||
                leg.liveDelayMin != null ||
                leg.liveDepDelayMin != null ||
                leg.liveUpstreamDelayMin != null
            )
        val isIncomingSim = leg != null && leg.tripId in simulatedTripIds
        val srcTag = if (isIncomingSim) "sim" else "live"
        val delayTag = when {
            isIncomingSim -> "sim"
            telemMissing -> "no live feed · hist. avg"
            isLiveDriven -> "live"
            hasTelemetry -> "est."
            else -> "hist. avg"
        }
        val incTrain = formatTrainLabel(leg?.routeShort, leg?.trainCat).ifEmpty { "train" }
        val allowHeuristicBad = cp == null || cp < 0.72
        if (allowHeuristicBad && liveArrDelay > 0.0 && netLiveOverrun > schedPuf) {
            return TransferRiskAssessment(
                RiskLevel.BAD,
                "Likely miss · $incTrain $srcTag +${fmtIntOrDecimal(liveArrDelay)}m breaks ${schedBuf}m gap",
            )
        }
        if (allowHeuristicBad && expDelay >= 12 && expDelay > puf - 1) {
            return TransferRiskAssessment(
                RiskLevel.BAD,
                "$incTrain $delayTag +${expDelay}m breaks ${buf}m gap",
            )
        }
        if (cp == null) {
            return TransferRiskAssessment(RiskLevel.NONE, "")
        }
        if (cp < 0.35) return TransferRiskAssessment(RiskLevel.BAD, withFallback("likely miss"))
        if (cp < 0.5) return TransferRiskAssessment(RiskLevel.BAD, withFallback("high miss risk"))
        if (cp < 0.72 && (fbPenalty == null || fbPenalty >= 45)) {
            return TransferRiskAssessment(
                RiskLevel.BAD,
                if (fbPenalty != null) "tight · fallback ${fmtLater(fbPenalty)}" else "tight · no fallback",
            )
        }
        if (cp < 0.72) {
            return TransferRiskAssessment(
                RiskLevel.MID,
                if (fbPenalty != null && fbPenalty > 0) "fallback ${fmtLater(fbPenalty)}" else "tight transfer",
            )
        }
        if (cp < 0.85) {
            return TransferRiskAssessment(
                RiskLevel.MID,
                if (fbPenalty != null && fbPenalty >= 45) "fallback ${fmtLater(fbPenalty)}" else "moderate risk",
            )
        }
        if (expDelay >= 12 && expDelay <= puf) {
            val tag = when {
                isIncomingSim -> "sim"
                telemMissing -> "hist. avg"
                isLiveDriven -> "live"
                hasTelemetry -> "est."
                else -> "avg"
            }
            return TransferRiskAssessment(RiskLevel.GOOD, "${buf}m gap absorbs $incTrain $tag +${expDelay}m")
        }
        return TransferRiskAssessment(RiskLevel.GOOD, "")
    }

    fun connectionOkTone(it: ResilientItinerary): SemanticTone {
        val ok = if (it.transfers == 0) 1.0 else it.metrics.probNoMissedTransfer
        if (ok == null) {
            val worstRisk = it.transferNodes.withIndex().any { (i, tn) ->
                transferRiskAssessment(it, tn, i).level == RiskLevel.BAD
            }
            return if (worstRisk) SemanticTone.BAD else SemanticTone.MUTED
        }
        if (ok >= 0.8) return SemanticTone.GOOD
        val worstRisk = it.transferNodes.withIndex().any { (i, tn) ->
            transferRiskAssessment(it, tn, i).level == RiskLevel.BAD
        }
        return if (worstRisk || ok < 0.5) SemanticTone.BAD else SemanticTone.MID
    }

    fun computeWindowRanking(
        shown: List<ResilientItinerary>,
        wActive: Boolean,
        isPastFn: ((ResilientItinerary) -> Boolean)? = null,
        isInProgressFn: ((ResilientItinerary) -> Boolean)? = null,
    ): WindowRankingResult {
        val active = shown.filter { !isItineraryCanceled(it) && !(isPastFn != null && isPastFn(it)) }
        if (active.isEmpty()) {
            return WindowRankingResult(
                winScore = { 0.0 },
                arrivalDominatedBy = emptyMap(),
                bestInWinId = null,
            )
        }
        fun expDurOf(x: ResilientItinerary): Double = x.metrics.expectedDurationMin ?: itinEffDur(x)
        fun cvarDurOf(x: ResilientItinerary): Double = x.metrics.cvar90DurationMin ?: expDurOf(x)
        fun expArrOf(x: ResilientItinerary): Double = x.metrics.expectedArrMin ?: itinEffArr(x)
        fun cvarArrOf(x: ResilientItinerary): Double = x.metrics.cvar90ArrMin ?: expArrOf(x)

        val forecastedActive = active.filter { it.metrics.hasForecast == true }
        val winMinExp = (forecastedActive.ifEmpty { active }).minOf { expDurOf(it) }
        fun reliableOkOf(x: ResilientItinerary): Double? {
            if (x.transfers == 0) return 1.0
            val p = x.metrics.probNoMissedTransfer
            return if (p != null && p.isFinite()) p.coerceIn(0.0, 1.0) else null
        }
        val winScore: (ResilientItinerary) -> Double = { r ->
            val exp = expDurOf(r)
            val cvar = cvarDurOf(r)
            val speedExcess = max(0.0, exp - (winMinExp + 18.0))
            val ok = reliableOkOf(r)
            // Real-world friction of missing Plan A and scrambling onto a fallback (~4m at 0% on-plan).
            val missPenalty = if (r.transfers > 0 && ok != null) 4.0 * (1.0 - ok) else 0.0
            exp + 0.16 * (cvar - exp) + 0.8 * speedExcess + missPenalty
        }

        val arrivalDominatedBy = LinkedHashMap<String, ResilientItinerary>()
        if (wActive) {
            for (r in active) {
                val rIp = isInProgressFn != null && isInProgressFn(r)
                val rOk = reliableOkOf(r)
                var bestDom: ResilientItinerary? = null
                for (a in active) {
                    val aIp = isInProgressFn != null && isInProgressFn(a)
                    if (aIp && !rIp) continue
                    if (a.metrics.hasForecast != true && r.metrics.hasForecast == true) continue
                    if (isUnviableMultiTransfer(a) && !isUnviableMultiTransfer(r)) continue
                    val aOk = reliableOkOf(a)
                    if (aOk != null && rOk != null && aOk < 0.5 && rOk >= 0.5) continue
                    if (
                        a.depMin < r.depMin &&
                        expArrOf(a) <= expArrOf(r) &&
                        cvarArrOf(a) <= cvarArrOf(r) + 5.0 &&
                        expDurOf(a) <= expDurOf(r) + 30.0
                    ) {
                        if (bestDom == null || a.depMin < bestDom.depMin) {
                            bestDom = a
                        }
                    }
                }
                if (bestDom != null) {
                    arrivalDominatedBy[r.id] = bestDom
                }
            }
        }

        val forecastedNonDom = forecastedActive.filter { it.id !in arrivalDominatedBy }
        val pool = forecastedNonDom.ifEmpty { forecastedActive }
        val bestInWinId = pool.sortedWith { a, b ->
            val ipDiff = (if (isInProgressFn != null && isInProgressFn(a)) 1 else 0) -
                (if (isInProgressFn != null && isInProgressFn(b)) 1 else 0)
            if (ipDiff != 0) return@sortedWith ipDiff
            val uDiff = (if (isUnviableMultiTransfer(a)) 1 else 0) - (if (isUnviableMultiTransfer(b)) 1 else 0)
            if (uDiff != 0) return@sortedWith uDiff
            val sDiff = winScore(a).compareTo(winScore(b))
            if (sDiff != 0) return@sortedWith sDiff
            val tDiff = a.transfers.compareTo(b.transfers)
            if (tDiff != 0) return@sortedWith tDiff
            a.depMin.compareTo(b.depMin)
        }.firstOrNull()?.id

        return WindowRankingResult(
            winScore = winScore,
            arrivalDominatedBy = arrivalDominatedBy,
            bestInWinId = bestInWinId,
        )
    }

    fun effectiveStyleParams(s: PlannerSearch): EffectiveStyleParams {
        val style = s.style ?: StylePreset.BALANCED
        val theta = s.theta?.takeIf { it.isFinite() } ?: style.theta
        val miss = s.miss ?: style.missPenalty
        return EffectiveStyleParams(style = style, theta = theta, miss = miss)
    }

    fun shouldResetHubWalkOnStep(nextWalkMin: Int, defaultWalkMin: Int?): Boolean =
        defaultWalkMin != null && nextWalkMin == defaultWalkMin

    fun isTransferWalkPending(
        tn: TransferNode,
        overrideWalkMin: Int?,
        isLoading: Boolean,
    ): Boolean = if (overrideWalkMin != null) {
        overrideWalkMin != tn.minTransferMin || (tn.isUserOverride != true && isLoading)
    } else {
        tn.isUserOverride == true && isLoading
    }

    fun isStayOnBoardFallback(incLeg: LegInfo?, fb: FallbackOption?): Boolean {
        val incId = incLeg?.tripId
        if (incId.isNullOrEmpty() || fb == null) return false
        val firstFbTid = fb.fallbackLegs.firstOrNull()?.tripId?.takeIf { it.isNotEmpty() } ?: fb.nextTripId
        return firstFbTid == incId
    }

    fun formatFallbackTitle(
        fb: FallbackOption,
        includeSched: Boolean = false,
        stayOnBoard: Boolean = false,
    ): String {
        val train = formatTrainLabel(fb.nextRouteShort)
        val fbEffDep = fb.nextEffDepMin ?: fb.nextDepMin.toDouble()
        val shifted = fb.isDelayedEarlierCatch == true || fbEffDep.roundToInt() != fb.nextDepMin
        val body = when {
            !shifted -> "$train ${BerlinClock.fmtTime(fb.nextDepMin)}"
            includeSched -> "$train ~${BerlinClock.fmtTime(fbEffDep)} (sched. ${BerlinClock.fmtTime(fb.nextDepMin)})"
            else -> "$train ~${BerlinClock.fmtTime(fbEffDep)}"
        }
        return if (stayOnBoard) "Stay on board $body" else body
    }

    fun formatOverviewFallbackLabel(
        it: ResilientItinerary,
        effArr: Double,
        effDep: Double,
        fb: FallbackOption,
        jp: Double,
        prefixFallback: Boolean = false,
        stayOnBoard: Boolean = false,
    ): String {
        val planSchedArr = if (it.hasDelayedEarlierCatch == true) effArr.roundToInt() else it.scheduledArrMin
        val fbSchedArr = fb.scheduledFinalArrMin ?: fb.expectedFinalArrMin.roundToInt()
        val fbExpArr = fb.expectedFinalArrMin.roundToInt()
        val fbDur = max(1, (fbSchedArr - effDep).roundToInt())
        val slip = fbLaterMin(fb, planSchedArr)
        val slipNote = if (slip != null && slip != 0) ", ${fmtLater(slip)}" else ""
        val hasExpDiff = fb.scheduledFinalArrMin != null && abs(fbExpArr - fbSchedArr) >= 2
        val expNote = if (hasExpDiff) " · exp. ~${BerlinClock.fmtTime(fbExpArr)}" else ""
        val lead = if (prefixFallback) "Fallback: " else ""
        val rawTrain = formatTrainLabel(fb.nextRouteShort)
        val train = if (stayOnBoard) "stay on board $rawTrain" else rawTrain
        return "$lead${pct(jp)} → ${BerlinClock.fmtDur(fbDur)} (${BerlinClock.fmtTime(fbSchedArr)}, $train$slipNote)$expNote"
    }

    fun buildCascadeScenarios(it: ResilientItinerary): List<CascadeScenario> {
        val legs = it.legs
        val tns = it.transferNodes
        val planEffDep = itinEffDep(it)
        val planEffArr = itinEffArr(it)
        val planSchedArr = if (it.hasDelayedEarlierCatch == true) planEffArr.roundToInt() else it.scheduledArrMin
        val isSingleDirectNoDb = it.transfers == 0 && legs.size == 1 &&
            !legs[0].liveCanceled && legDbArrDelay(legs[0]) == null
        val planExpArr = if (isSingleDirectNoDb && it.metrics.expectedArrMin != null) {
            it.metrics.expectedArrMin.roundToInt()
        } else {
            itinEstArrMin(it).roundToInt()
        }
        val planEffDur = itinEffDur(it).roundToInt()
        val hasItinForecast = it.metrics.hasForecast == true || it.metrics.probNoMissedTransfer != null
        val hasCancelForecast = it.metrics.hasForecast == true ||
            (legs.firstOrNull()?.pCancel != null &&
                it.forecastStatus != ForecastStatus.BEYOND_HORIZON &&
                it.forecastStatus != ForecastStatus.COMPLETED)
        val probNoMiss: Double? = when {
            !hasItinForecast -> null
            it.transfers == 0 -> it.metrics.probNoMissedTransfer ?: 1.0
            else -> it.metrics.probNoMissedTransfer
        }

        val scens = ArrayList<CascadeScenario>()
        scens.add(
            CascadeScenario(
                id = "A",
                title = "Plan A",
                sub = if (it.hasDelayedEarlierCatch == true) "Live catch" else "On schedule",
                probVal = probNoMiss ?: 0.0,
                prob = if (probNoMiss != null) pct(probNoMiss) else "—",
                arrMin = planSchedArr,
                expArrMin = if (abs(planExpArr - planSchedArr) >= 2) planExpArr else null,
                totalDurMin = max(1, planEffDur),
                delta = if (it.hasDelayedEarlierCatch == true) "Live plan" else "On plan",
                isRare = false,
                impact = if (it.transfers > 0) {
                    val hubs = tns.map { shortHubName(it.stationName) }
                    val joined = when (hubs.size) {
                        0 -> ""
                        1 -> hubs[0]
                        2 -> "${hubs[0]} and ${hubs[1]}"
                        else -> "${hubs.dropLast(1).joinToString(", ")}, and ${hubs.last()}"
                    }
                    "Holds if you catch $joined"
                } else {
                    "Direct train to destination"
                },
                keepPrefix = legs.size,
                segs = legs.mapIndexed { i, lg ->
                    CascadeSeg(
                        a = legEffDep(lg),
                        b = legEffArr(lg),
                        l = i,
                        t = formatTrainLabel(lg.routeShort, lg.trainCat),
                        overrun = legShadowOverrun(lg),
                    )
                },
                waits = tns.mapIndexedNotNull { i, tn ->
                    val l0 = legs.getOrNull(i)
                    val l1 = legs.getOrNull(i + 1)
                    if (l0 == null || l1 == null) null else {
                        val risk = transferRiskAssessment(it, tn, i)
                        val buf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
                        CascadeWait(
                            a = legEffArr(l0),
                            b = legEffDep(l1),
                            txt = "${buf}m",
                            err = risk.level == RiskLevel.BAD,
                        )
                    }
                },
            )
        )

        val ocf = it.originCancelFallbacks.firstOrNull()
        if (ocf != null) {
            val jp = ocf.jointProb ?: ocf.triggerProb ?: 0.0
            val fSegs = ocf.fallbackLegs.mapIndexed { k, fl ->
                CascadeSeg(
                    a = fl.depMin.toDouble(),
                    b = fl.arrMin.toDouble(),
                    l = min(3, k),
                    t = formatTrainLabel(fl.routeShort),
                )
            }
            if (fSegs.isNotEmpty()) {
                val schedArrM = ocf.scheduledFinalArrMin ?: fSegs.last().b.roundToInt()
                val expArrM = ocf.expectedFinalArrMin.roundToInt()
                val slip = fbLaterMin(ocf, planSchedArr) ?: (schedArrM - planSchedArr)
                val slipTxt = fmtLater(slip)
                val fWaits = ArrayList<CascadeWait>()
                fWaits.add(
                    CascadeWait(
                        a = planEffDep,
                        b = fSegs[0].a,
                        txt = "${max(0, (fSegs[0].a - planEffDep).roundToInt())}m wait",
                        err = true,
                    )
                )
                for (j in 0 until fSegs.size - 1) {
                    fWaits.add(
                        CascadeWait(
                            a = fSegs[j].b,
                            b = fSegs[j + 1].a,
                            txt = "${max(0, (fSegs[j + 1].a - fSegs[j].b).roundToInt())}m",
                        )
                    )
                }
                scens.add(
                    CascadeScenario(
                        id = "C0",
                        title = "${formatTrainLabel(ocf.nextRouteShort)} ${BerlinClock.fmtTime(ocf.nextDepMin)}",
                        sub = "If cancelled",
                        probVal = jp,
                        prob = fmtScenarioProb(jp, hasCancelForecast && (ocf.jointProb != null || ocf.triggerProb != null)),
                        arrMin = schedArrM,
                        expArrMin = if (abs(expArrM - schedArrM) >= 2) expArrM else null,
                        totalDurMin = max(1, (schedArrM - planEffDep).roundToInt()),
                        delta = slipTxt,
                        isRare = hasCancelForecast && jp < 0.05,
                        impact = ocf.triggerLabel,
                        branchMin = planEffDep,
                        keepPrefix = 0,
                        segs = fSegs,
                        waits = fWaits,
                    )
                )
            }
        }

        tns.forEachIndexed { ti, tn ->
            val incLeg = legs.getOrNull(ti) ?: return@forEachIndexed
            val missedLeg = legs.getOrNull(ti + 1)
            val sortedFbs = tn.fallbacks
                .mapIndexed { origFi, fb -> origFi to fb }
                .sortedBy { (_, fb) -> fb.nextEffDepMin ?: fb.nextDepMin.toDouble() }
            val firstMissedDep = sortedFbs.firstOrNull()?.second?.missedDepMin
                ?: missedLeg?.let { legEffDep(it).roundToInt() }
                ?: 0

            sortedFbs.forEachIndexed { fi, (origFi, fb) ->
                if (fb.fallbackLegs.isEmpty()) return@forEachIndexed
                val condP = fb.triggerProb ?: 0.0
                val jp = fb.jointProb ?: condP
                val fbEffDep = fb.nextEffDepMin ?: fb.nextDepMin.toDouble()
                val prevArr = legEffArr(incLeg)
                val maxCatchTn = tn.maxCatchDelayMin ?: max(0, tn.scheduledBufferMin - tn.minTransferMin)
                val isCancelFb = fb.isRecoveryFallback != true &&
                    fb.isDelayedEarlierCatch == true &&
                    fb.maxTriggerDelayMin != null &&
                    fb.maxTriggerDelayMin <= maxCatchTn
                val minD = fb.minTriggerDelayMin
                    ?: max(1, (firstMissedDep - prevArr.roundToInt() - tn.minTransferMin) + 1)
                val prefixSegs = legs.subList(0, ti + 1).mapIndexed { k, lg ->
                    CascadeSeg(
                        a = legEffDep(lg),
                        b = legEffArr(lg),
                        l = k,
                        t = formatTrainLabel(lg.routeShort, lg.trainCat),
                        dim = true,
                    )
                }
                var prevTailB = prevArr
                val tailSegs = fb.fallbackLegs.mapIndexed { k, fl ->
                    val isLiveLaterStep = k > 0 && (fl.liveDepDelayMin ?: 0.0) > 0.0 && fl.depMin < prevTailB
                    val shiftLive = (k == 0 && fb.isDelayedEarlierCatch == true) || isLiveLaterStep
                    val shiftDep = if (shiftLive) max(0.0, fl.liveDepDelayMin ?: 0.0) else 0.0
                    val shiftArr = if (shiftLive) max(0.0, fl.liveArrDelayMin ?: fl.liveDepDelayMin ?: 0.0) else 0.0
                    val segA = if (k == 0 && fb.isDelayedEarlierCatch == true) fbEffDep else fl.depMin + shiftDep
                    val segB = fl.arrMin + shiftArr
                    prevTailB = segB
                    CascadeSeg(
                        a = segA,
                        b = segB,
                        l = min(3, ti + 1 + k),
                        t = formatTrainLabel(fl.routeShort),
                    )
                }

                val waits = ArrayList<CascadeWait>()
                for (k in 0 until ti) {
                    val bufK = tns[k].effectiveBufferMin ?: tns[k].scheduledBufferMin
                    waits.add(
                        CascadeWait(
                            a = legEffArr(legs[k]),
                            b = legEffDep(legs[k + 1]),
                            txt = "${bufK}m",
                            dim = true,
                        )
                    )
                }
                val trigArr = if (fb.isRecoveryFallback == true || isCancelFb) {
                    prevArr
                } else {
                    max(prevArr + minD, fb.expectedTriggerArrMin ?: (prevArr + minD))
                }
                val minTr = if (tn.minTransferMin > 0) tn.minTransferMin else 6
                val waitFromTrigger = max(0, (tailSegs[0].a - trigArr).roundToInt())
                waits.add(
                    CascadeWait(
                        a = trigArr,
                        b = tailSegs[0].a,
                        txt = if (waitFromTrigger >= 8) "${waitFromTrigger}m wait" else "",
                    )
                )
                val missedCuts = ArrayList<Double>()
                missedCuts.add(max(prevArr, (firstMissedDep - minTr + 1).toDouble()))
                for (pk in 0 until fi) {
                    val pkDep = sortedFbs[pk].second.nextEffDepMin ?: sortedFbs[pk].second.nextDepMin.toDouble()
                    missedCuts.add(max(prevArr, pkDep - minTr + 1.0))
                }
                for (j in 0 until tailSegs.size - 1) {
                    val w = max(0, (tailSegs[j + 1].a - tailSegs[j].b).roundToInt())
                    waits.add(
                        CascadeWait(
                            a = tailSegs[j].b,
                            b = tailSegs[j + 1].a,
                            txt = if (w >= 25) "${w}m wait" else "${w}m",
                        )
                    )
                }

                val schedArrM = fb.scheduledFinalArrMin ?: tailSegs.last().b.roundToInt()
                val expArrM = fb.expectedFinalArrMin.roundToInt()
                val slip = fbLaterMin(fb, planSchedArr) ?: (schedArrM - planSchedArr)
                val slipTxt = fmtLater(slip)
                val headway = max(0, (fbEffDep - firstMissedDep).roundToInt())
                val missedTrainName = formatTrainLabel(fb.missedRouteShort).ifEmpty { "the missed train" }
                val baseSub = when {
                    fb.isRecoveryFallback == true -> "If ${BerlinClock.fmtTime(fb.missedDepMin ?: firstMissedDep)} recovers"
                    isCancelFb -> "If plan canceled"
                    minD >= 10 -> "If ≥+${minD}m late"
                    else -> "departs ${headway}m after $missedTrainName"
                }
                val subTxt = if (fb.isCrowdedFallback == true) "$baseSub · Crowded fallback risk" else baseSub
                val stayOnBoard = isStayOnBoardFallback(incLeg, fb)
                val expNote = if (abs(expArrM - schedArrM) >= 2) ", ~${BerlinClock.fmtTime(expArrM)} exp." else ""
                val tailSummary = tailSegs.joinToString(" → ") { "${it.t} ${BerlinClock.fmtTime(it.a)}" }
                val actionTxt = if (stayOnBoard) "stay on board $tailSummary" else "→ $tailSummary"
                val missedShort = formatTrainLabel(fb.missedRouteShort).ifEmpty { "plan" }
                val incShort = formatTrainLabel(incLeg.routeShort, incLeg.trainCat)
                val leadImpact = if (hasItinForecast) {
                    val condPart = if (abs(jp - condP) >= 0.005) " · ${pct(condP)} if aboard $incShort" else ""
                    "${fmtScenarioProb(jp)} overall$condPart: "
                } else {
                    "If missed (forecast unavailable): "
                }
                val triggerDesc = when {
                    fb.isRecoveryFallback == true -> "if $missedShort ${BerlinClock.fmtTime(fb.missedDepMin ?: firstMissedDep)} recovers"
                    isCancelFb -> "if $missedShort ${BerlinClock.fmtTime(fb.missedDepMin ?: firstMissedDep)} canceled"
                    else -> "miss $missedShort ${BerlinClock.fmtTime(fb.missedDepMin ?: firstMissedDep)}"
                }
                scens.add(
                    CascadeScenario(
                        id = "T${ti}F$origFi",
                        title = formatFallbackTitle(fb, includeSched = false, stayOnBoard = stayOnBoard),
                        sub = subTxt,
                        probVal = jp,
                        prob = fmtScenarioProb(jp, hasItinForecast && (tn.catchProb != null || jp > 0.0)),
                        arrMin = schedArrM,
                        expArrMin = if (abs(expArrM - schedArrM) >= 2) expArrM else null,
                        totalDurMin = max(1, (schedArrM - planEffDep).roundToInt()),
                        delta = slipTxt,
                        isRare = hasItinForecast && jp < 0.05,
                        branchMin = prevArr,
                        keepPrefix = ti + 1,
                        impact = "$leadImpact$triggerDesc at ${shortHubName(tn.stationName)} $actionTxt (${BerlinClock.fmtTime(schedArrM)}$expNote)",
                        segs = prefixSegs + tailSegs,
                        waits = waits,
                        delayExt = if (fb.isRecoveryFallback == true || isCancelFb) null else CascadeDelayExt(
                            a = prevArr,
                            b = trigArr,
                            minDelay = minD,
                            missedCuts = missedCuts,
                        ),
                    )
                )
            }
        }
        val cumValues = cumulativeProbsByArrival(
            scens.map { sc ->
                TimedProbability(
                    arrMin = sc.arrMin.toDouble(),
                    prob = if (sc.prob == "—") null else sc.probVal,
                    isPrimary = sc.id == "A",
                )
            }
        )
        return scens.mapIndexed { idx, sc ->
            val cumVal = cumValues[idx]
            val cumStr = if (cumVal != null) fmtScenarioProb(cumVal, true) else null
            val updatedImpact = if (sc.id != "A" && sc.id != "C0" && hasItinForecast && cumStr != null && sc.prob != "—") {
                val colonIdx = sc.impact.indexOf(": ")
                if (colonIdx > 0) {
                    val prefix = sc.impact.substring(0, colonIdx)
                    val condIdx = prefix.indexOf(" · ")
                    val condFull = if (condIdx >= 0) prefix.substring(condIdx) else ""
                    "$cumStr by ${BerlinClock.fmtTime(sc.arrMin)} (+${sc.prob}$condFull)${sc.impact.substring(colonIdx)}"
                } else sc.impact
            } else sc.impact
            sc.copy(
                cumProbVal = cumVal,
                cumProb = cumStr,
                impact = updatedImpact,
            )
        }
    }

    fun deduplicateItineraries(itins: List<ResilientItinerary>): List<ResilientItinerary> {
        if (itins.size <= 1) return itins
        val activeIds = HashSet<String>()
        for (it in itins) {
            if (it.isCanceled != true) activeIds.add(it.id)
        }
        val seenActive = HashSet<String>()
        val seenCanceled = HashSet<String>()
        val out = ArrayList<ResilientItinerary>(itins.size)
        for (it in itins) {
            if (it.isCanceled != true) {
                if (seenActive.add(it.id)) out.add(it)
            } else if (it.id !in activeIds && seenCanceled.add(it.id)) {
                out.add(it)
            }
        }
        return out
    }

    fun resolvePruning(
        allItins: List<ResilientItinerary>,
        routeData: RouteApiResponse?,
    ): PruneResult {
        val srvPruned = routeData?.prunedBy
        if (srvPruned != null && allItins.size == routeData.itineraries.size) {
            val byId = allItins.associateBy { it.id }
            val hMap = LinkedHashMap<String, PruneWitness>(srvPruned.size)
            for ((id, entry) in srvPruned) {
                if (id !in byId) continue
                val w = byId[entry.witnessId]
                if (w != null) {
                    val reason = if (entry.reason == "slower") PruneReason.SLOWER else PruneReason.OVERTAKEN
                    hMap[id] = PruneWitness(w, reason)
                }
            }
            if (hMap.size == srvPruned.size) {
                return PruneResult(allItins.filter { it.id !in hMap }, hMap)
            }
        }
        return pruneSlowerConnections(allItins, routeData?.bestTradeoffId, routeData?.deadlineMin)
    }

    fun pruneSlowerConnections(
        allItins: List<ResilientItinerary>,
        bestTradeoffId: String? = null,
        deadlineMin: Int? = null,
    ): PruneResult {
        val hiddenBy = LinkedHashMap<String, PruneWitness>()
        if (allItins.isEmpty()) return PruneResult(emptyList(), hiddenBy)

        val activeItins = allItins.filter { it.isCanceled != true }
        val canceledItins = allItins.filter { it.isCanceled == true }

        // Collapse dead duplicate itineraries sharing the exact same canceled first leg
        // (dep_min, leg0.trip_id). Keep the single best representative per canceled departure;
        // rows whose first leg still runs (downstream cancellation) are never collapsed.
        val cancByOrigin = LinkedHashMap<String, MutableList<ResilientItinerary>>()
        for (it in canceledItins) {
            val l0 = it.legs.firstOrNull()
            if (l0?.liveCanceled == true && l0.tripId.isNotEmpty()) {
                val key = "${it.depMin}|${l0.tripId}"
                cancByOrigin.getOrPut(key) { ArrayList() }.add(it)
            }
        }
        for (grp in cancByOrigin.values) {
            if (grp.size < 2) continue
            grp.sortWith { a, b ->
                val bestCmp = (if (b.id == bestTradeoffId) 1 else 0) - (if (a.id == bestTradeoffId) 1 else 0)
                if (bestCmp != 0) return@sortWith bestCmp
                val tCmp = a.transfers.compareTo(b.transfers)
                if (tCmp != 0) return@sortWith tCmp
                val arrCmp = a.scheduledArrMin.compareTo(b.scheduledArrMin)
                if (arrCmp != 0) return@sortWith arrCmp
                a.id.compareTo(b.id)
            }
            val winner = grp.first()
            for (i in 1 until grp.size) {
                hiddenBy[grp[i].id] = PruneWitness(winner, PruneReason.OVERTAKEN)
            }
        }
        val keptCanceled = canceledItins.filter { it.id !in hiddenBy }
        if (activeItins.isEmpty()) {
            return PruneResult(keptCanceled, hiddenBy)
        }

        val dlActive = deadlineMin != null && activeItins.any { (it.metrics.probArriveByDeadline ?: 0.0) >= 0.05 }
        fun okProb(x: ResilientItinerary): Double = if (x.transfers == 0) 1.0 else (x.metrics.probNoMissedTransfer ?: 0.0)
        fun expArrOf(x: ResilientItinerary): Double = x.metrics.expectedArrMin ?: itinEffArr(x)
        fun cvarArrOf(x: ResilientItinerary): Double = x.metrics.cvar90ArrMin ?: expArrOf(x)
        fun expDurOf(x: ResilientItinerary): Double = x.metrics.expectedDurationMin ?: itinEffDur(x)

        val desc = activeItins.sortedWith { a, b ->
            val depCmp = b.depMin.compareTo(a.depMin)
            if (depCmp != 0) return@sortedWith depCmp
            val uCmp = (if (isUnviableMultiTransfer(a)) 1 else 0) - (if (isUnviableMultiTransfer(b)) 1 else 0)
            if (uCmp != 0) return@sortedWith uCmp
            val tCmp = a.transfers.compareTo(b.transfers)
            if (tCmp != 0) return@sortedWith tCmp
            val eaCmp = expArrOf(a).compareTo(expArrOf(b))
            if (eaCmp != 0) return@sortedWith eaCmp
            val caCmp = cvarArrOf(a).compareTo(cvarArrOf(b))
            if (caCmp != 0) return@sortedWith caCmp
            val okCmp = okProb(b).compareTo(okProb(a))
            if (okCmp != 0) return@sortedWith okCmp
            val saCmp = a.scheduledArrMin.compareTo(b.scheduledArrMin)
            if (saCmp != 0) return@sortedWith saCmp
            a.id.compareTo(b.id)
        }

        val keptDesc = ArrayList<ResilientItinerary>(desc.size)

        fun sameMinDominatedBy(a: ResilientItinerary, b: ResilientItinerary): Boolean {
            if (a.depMin != b.depMin) return false
            val pDlA = a.metrics.probArriveByDeadline ?: 0.0
            if (dlActive && pDlA >= 0.1 && pDlA - (b.metrics.probArriveByDeadline ?: 0.0) >= 0.05) {
                return false
            }
            val bIsLateCatchOverNormal = b.hasDelayedEarlierCatch == true && a.hasDelayedEarlierCatch != true
            if (bIsLateCatchOverNormal) return false

            val arrSchedDiff = itinEffArr(b) - itinEffArr(a)
            val arrExpDiff = expArrOf(b) - expArrOf(a)
            val arrCvarDiff = cvarArrOf(b) - cvarArrOf(a)
            val pOkA = okProb(a)
            val pOkB = okProb(b)
            val okGain = pOkA - pOkB

            val sameMinDup = (isUnviableMultiTransfer(a) || a.transfers >= b.transfers) &&
                arrSchedDiff <= 2.0 && arrExpDiff <= 2.0 && arrCvarDiff <= 5.0 && okGain < 0.1
            val expDomTol = if (isUnviableMultiTransfer(a)) 5.0 else 0.0
            val sameMinStrictDom = arrSchedDiff <= 0.0 && arrExpDiff <= expDomTol && okGain <= 0.0 &&
                a.transfers >= b.transfers && (pOkA < 0.05 || arrCvarDiff <= 15.0)
            val aHasFc = a.metrics.expectedArrMin != null ||
                (a.transfers > 0 && a.metrics.probNoMissedTransfer != null)
            val bHasFc = b.metrics.expectedArrMin != null &&
                (b.metrics.cvar90ArrMin != null || a.metrics.cvar90ArrMin == null) &&
                (b.transfers == 0 || b.metrics.probNoMissedTransfer != null)
            val unviableGhostTol = if (isUnviableMultiTransfer(a) && !isUnviableMultiTransfer(b)) 3.0 else 0.5
            val sameMinStochDom = !isUnviableMultiTransfer(b) &&
                (!aHasFc || bHasFc) &&
                a.transfers >= b.transfers &&
                arrExpDiff <= unviableGhostTol &&
                arrCvarDiff <= 0.5 &&
                okGain <= 0.0 &&
                (
                    arrExpDiff < -0.5 ||
                        arrCvarDiff < -0.5 ||
                        okGain < -0.05 ||
                        a.transfers > b.transfers ||
                        (isUnviableMultiTransfer(a) && !isUnviableMultiTransfer(b))
                    )
            val aLegs = a.legs
            val bLegs = b.legs
            val sameMinFbDom = !isUnviableMultiTransfer(b) &&
                arrSchedDiff <= 0.0 &&
                okGain <= 0.0 &&
                a.transfers >= b.transfers &&
                a.transferNodes.withIndex().any { (k, tn) ->
                    val cp = tn.catchProb
                    if (cp == null || cp > 0.0) return@any false
                    var topFb: FallbackOption? = null
                    for (fb in tn.fallbacks) {
                        val jp = fb.jointProb ?: 0.0
                        val tp = fb.triggerProb ?: 0.0
                        if (!(jp > 0.0 || tp > 0.0)) continue
                        val prevJp = topFb?.jointProb ?: 0.0
                        val prevTp = topFb?.triggerProb ?: 0.0
                        if (topFb == null || jp > prevJp || (jp == prevJp && tp > prevTp)) {
                            topFb = fb
                        }
                    }
                    val fbTid = topFb?.nextTripId
                    if (fbTid.isNullOrEmpty() || aLegs.size <= k + 1 || bLegs.size <= k + 1) return@any false
                    for (j in 0..k) {
                        val la = aLegs.getOrNull(j)
                        val lb = bLegs.getOrNull(j)
                        if (la == null || lb == null || la.tripId.isEmpty() || la.tripId != lb.tripId) {
                            return@any false
                        }
                    }
                    bLegs.getOrNull(k + 1)?.tripId == fbTid
                }

            return sameMinDup || sameMinStrictDom || sameMinStochDom || sameMinFbDom
        }

        fun backPruneSameMin(winner: ResilientItinerary) {
            val pOkW = okProb(winner)
            val evictedIds = HashSet<String>()
            val iter = keptDesc.iterator()
            while (iter.hasNext()) {
                val prev = iter.next()
                if (
                    prev.depMin == winner.depMin &&
                    prev.transfers >= winner.transfers &&
                    prev.id != bestTradeoffId &&
                    pOkW - okProb(prev) >= 0.10 &&
                    sameMinDominatedBy(prev, winner)
                ) {
                    evictedIds.add(prev.id)
                    iter.remove()
                }
            }
            if (evictedIds.isNotEmpty()) {
                for (evId in evictedIds) {
                    hiddenBy[evId] = PruneWitness(winner, PruneReason.OVERTAKEN)
                }
                for (entry in hiddenBy.entries) {
                    if (entry.value.witness.id in evictedIds) {
                        entry.setValue(PruneWitness(winner, entry.value.reason))
                    }
                }
            }
        }

        for (a in desc) {
            if (a.id == bestTradeoffId) {
                backPruneSameMin(a)
                keptDesc.add(a)
                continue
            }
            var pruned: PruneWitness? = null
            val pOkA = okProb(a)
            val pDlA = a.metrics.probArriveByDeadline ?: 0.0
            val aTns = a.transferNodes
            val aLegs = a.legs
            val aCatchable = pOkA >= 0.05 || (
                aTns.isNotEmpty() &&
                    !aLegs.any { it.liveCanceled || (it.pCancel ?: 0.0) >= 0.95 } &&
                    aTns.withIndex().all { (idx, tn) ->
                        val leg = aLegs.getOrNull(idx)
                        val effBuf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
                        val floorWalk = tn.floorWalkMin ?: tn.minTransferMin
                        val liveD = max(0.0, leg?.liveDelayMin ?: 0.0)
                        val extraShift = max(0.0, (leg?.expectedArrDelayMin ?: 0.0) - liveD)
                        effBuf >= floorWalk && effBuf - extraShift >= -3.0
                    }
                )

            for (b in keptDesc) {
                val depDiff = b.depMin - a.depMin
                if (depDiff < 0) continue

                val arrSchedDiff = itinEffArr(b) - itinEffArr(a)
                val arrExpDiff = expArrOf(b) - expArrOf(a)
                val arrCvarDiff = cvarArrOf(b) - cvarArrOf(a)
                val pOkB = okProb(b)
                val okGain = pOkA - pOkB
                val durSchedExtra = itinEffDur(a) - itinEffDur(b)

                if (dlActive && pDlA >= 0.1 && pDlA - (b.metrics.probArriveByDeadline ?: 0.0) >= 0.05) {
                    continue
                }

                val bIsLateCatchOverNormal = b.hasDelayedEarlierCatch == true && a.hasDelayedEarlierCatch != true
                val blockStochOvertake = (arrSchedDiff >= 15.0 && aCatchable) || bIsLateCatchOverNormal
                val stochOvertake = !blockStochOvertake && depDiff > 0 &&
                    arrExpDiff <= 2.0 && arrCvarDiff <= 5.0 && okGain <= 0.03
                if (sameMinDominatedBy(a, b) || stochOvertake) {
                    pruned = PruneWitness(b, PruneReason.OVERTAKEN)
                    break
                }

                val maxBackupLead = min(45.0, max(30.0, 0.25 * expDurOf(b)))
                val maxMassiveLead = min(120.0, max(60.0, 0.5 * expDurOf(b)))
                val isDirectAdvantage = a.transfers == 0 && b.transfers >= 1 && depDiff <= 20
                val massiveStochasticAdvantage = !isUnviableMultiTransfer(a) &&
                    depDiff <= maxMassiveLead &&
                    (arrCvarDiff >= 30.0 || arrExpDiff >= 20.0 ||
                        (okGain >= 0.15 && (arrExpDiff >= 5.0 || arrCvarDiff >= 15.0)))
                val isResilientBackup = massiveStochasticAdvantage || (
                    depDiff <= maxBackupLead && (
                        okGain >= 0.15 || arrCvarDiff >= 15.0 || arrExpDiff >= 10.0 ||
                            isDirectAdvantage || bIsLateCatchOverNormal ||
                            (okGain >= 0.05 && arrExpDiff >= 3.0) ||
                            (b.hasDelayedEarlierCatch == true && (okGain >= 0.05 || arrExpDiff >= 5.0))
                        )
                    )

                val nearArrTol = if (depDiff >= 15) 5.0 else 0.0
                if (depDiff > 0 && arrSchedDiff <= nearArrTol && !isResilientBackup) {
                    pruned = PruneWitness(b, PruneReason.OVERTAKEN)
                    break
                }

                val minSlowExtra = max(25.0, min(45.0, 0.2 * itinEffDur(b)))
                val maxSmallArrGain = min(30.0, 0.35 * depDiff)
                if (
                    depDiff > 0 && arrSchedDiff > nearArrTol &&
                    durSchedExtra >= minSlowExtra && arrSchedDiff <= maxSmallArrGain &&
                    arrExpDiff <= maxSmallArrGain && !isResilientBackup
                ) {
                    pruned = PruneWitness(b, PruneReason.SLOWER)
                    break
                }
            }

            if (pruned != null) {
                hiddenBy[a.id] = pruned
            } else {
                backPruneSameMin(a)
                keptDesc.add(a)
            }
        }

        val kept = (keptDesc.asReversed() + keptCanceled).sortedWith { a, b ->
            val depCmp = a.depMin.compareTo(b.depMin)
            if (depCmp != 0) return@sortedWith depCmp
            val cCmp = (if (a.isCanceled == true) 1 else 0) - (if (b.isCanceled == true) 1 else 0)
            if (cCmp != 0) return@sortedWith cCmp
            a.scheduledArrMin.compareTo(b.scheduledArrMin)
        }
        return PruneResult(kept, hiddenBy)
    }

    fun orderPlannerItineraries(
        shown: List<ResilientItinerary>,
        sortMode: SortMode,
        dlCutoffMin: Int?,
        winRank: WindowRankingResult?,
        isPast: (ResilientItinerary) -> Boolean,
        isInProgress: (ResilientItinerary) -> Boolean,
        isPastDeadline: (ResilientItinerary) -> Boolean,
        earlierPrependedCutoffMin: Int? = null,
        isArriveBy: Boolean = false,
        isScrolled: Boolean = false,
        frozenIds: List<String> = emptyList(),
    ): OrderedItinerariesResult {
        val baseOrdered = shown.sortedWith { a, b ->
            if (sortMode == SortMode.TIME) {
                if (dlCutoffMin != null) {
                    val aLate = if (isPastDeadline(a)) 1 else 0
                    val bLate = if (isPastDeadline(b)) 1 else 0
                    if (aLate != bLate) return@sortedWith aLate - bLate
                }
                compareItinerariesByTime.compare(a, b)
            } else {
                compareItinerariesByBest(
                    a = a,
                    b = b,
                    isPast = isPast,
                    isLate = if (dlCutoffMin != null) isPastDeadline else null,
                    arrivalDominatedBy = winRank?.arrivalDominatedBy?.keys ?: emptySet(),
                    winScore = winRank?.winScore ?: { 0.0 },
                    isInProgress = isInProgress,
                )
            }
        }

        // Keep explicitly loaded earlier connections pinned at the top in chronological order
        // (even under sort=best when past/in-progress/scrolled would otherwise send them to the bottom).
        val activeEarlierCutoff = earlierPrependedCutoffMin?.takeIf { !isArriveBy }
        val (prependedEarlier, mainPool) = if (activeEarlierCutoff != null) {
            val (earlier, rest) = baseOrdered.partition { it.depMin < activeEarlierCutoff }
            earlier.sortedWith(compareItinerariesByTime) to rest
        } else {
            emptyList<ResilientItinerary>() to baseOrdered
        }

        val mainIds = mainPool.map { it.id }
        val (orderedMain, pending, nextFrozen) = if (sortMode == SortMode.BEST && isScrolled && frozenIds.isNotEmpty()) {
            val frozenSet = frozenIds.toSet()
            val mainIdSet = mainIds.toSet()
            val commonFresh = mainIds.filter { it in frozenSet }
            val commonFrozen = frozenIds.filter { it in mainIdSet }
            val isPending = commonFresh != commonFrozen
            val rankMap = frozenIds.withIndex().associate { (i, id) -> id to i }
            val frozenMain = mainPool.sortedBy { rankMap[it.id] ?: Int.MAX_VALUE }
            Triple(frozenMain, isPending, frozenIds)
        } else {
            Triple(mainPool, false, mainIds)
        }

        val ordered = if (prependedEarlier.isNotEmpty()) prependedEarlier + orderedMain else orderedMain
        return OrderedItinerariesResult(
            ordered = ordered,
            nextFrozenIds = nextFrozen,
            rankingsPendingResort = pending,
        )
    }

    fun condenseSameDepartureRows(
        ordered: List<ResilientItinerary>,
        enabled: Boolean,
        isPast: (ResilientItinerary) -> Boolean,
        isInProgress: (ResilientItinerary) -> Boolean = { false },
        isAfterDeadline: (ResilientItinerary) -> Boolean,
    ): List<CondensedRowGroup> {
        if (!enabled || ordered.size <= 1) {
            return ordered.map { CondensedRowGroup(primary = it, alternatives = emptyList()) }
        }
        val primaries = ArrayList<ResilientItinerary>(ordered.size)
        val altsByIdx = ArrayList<MutableList<ResilientItinerary>>(ordered.size)
        val groupIdxByKey = HashMap<String, Int>()
        for (it in ordered) {
            if (isItineraryCanceled(it)) {
                primaries.add(it)
                altsByIdx.add(ArrayList(0))
                continue
            }
            val key = "${it.depMin}|${if (isAfterDeadline(it)) 1 else 0}|${if (isPast(it)) 1 else 0}|${if (isInProgress(it)) 1 else 0}"
            val existingIdx = groupIdxByKey[key]
            if (existingIdx != null) {
                altsByIdx[existingIdx].add(it)
            } else {
                groupIdxByKey[key] = primaries.size
                primaries.add(it)
                altsByIdx.add(ArrayList())
            }
        }
        return primaries.indices.map { i ->
            CondensedRowGroup(primary = primaries[i], alternatives = altsByIdx[i])
        }
    }

    fun formatCondensedAlternativesSummary(
        primary: ResilientItinerary,
        alternatives: List<ResilientItinerary>,
        bestTradeoffId: String? = null,
        bestInWinId: String? = null,
        otherPrefix: Boolean = false,
    ): String {
        val n = alternatives.size
        if (n == 0) return ""
        val primaryEffArr = itinEffArr(primary).roundToInt()
        fun effArr(it: ResilientItinerary): Int = itinEffArr(it).roundToInt()
        val allSlower = alternatives.all { effArr(it) > primaryEffArr }
        val allFaster = alternatives.all { effArr(it) < primaryEffArr }
        val qualifier = when {
            allSlower -> "slower "
            allFaster -> "faster "
            else -> ""
        }
        val lead = if (otherPrefix) "other " else ""
        val noun = when {
            otherPrefix && n == 1 -> "alt"
            otherPrefix -> "alts"
            n == 1 -> "alternative"
            else -> "alternatives"
        }
        val hasBest = alternatives.any { it.id == bestTradeoffId || it.id == bestInWinId }
        val bestSuffix = if (hasBest) " · Best" else ""

        fun okLabel(it: ResilientItinerary): String = when {
            it.transfers == 0 -> "Direct"
            it.metrics.probNoMissedTransfer != null -> pct(it.metrics.probNoMissedTransfer)
            else -> "${it.transfers} chg"
        }

        if (n == 1) {
            val alt = alternatives[0]
            return "1 $lead$qualifier$noun · ${BerlinClock.fmtTime(effArr(alt))} (${okLabel(alt)}$bestSuffix)"
        }

        var minArr = effArr(alternatives[0])
        var maxArr = minArr
        var bestOk: Double? = null
        var anyDirect = false
        for (a in alternatives) {
            val aArr = effArr(a)
            if (aArr < minArr) minArr = aArr
            if (aArr > maxArr) maxArr = aArr
            if (a.transfers == 0) {
                anyDirect = true
                bestOk = 1.0
            } else {
                val p = a.metrics.probNoMissedTransfer
                if (p != null) {
                    bestOk = if (bestOk == null) p else max(bestOk, p)
                }
            }
        }
        val arrRange = if (minArr == maxArr) BerlinClock.fmtTime(minArr) else "${BerlinClock.fmtTime(minArr)}–${BerlinClock.fmtTime(maxArr)}"
        val relPart = when {
            anyDirect -> "Direct"
            bestOk != null -> "up to ${pct(bestOk)}"
            else -> ""
        }
        val paren = when {
            relPart.isNotEmpty() -> " ($relPart$bestSuffix)"
            bestSuffix.isNotEmpty() -> " (${bestSuffix.removePrefix(" · ")})"
            else -> ""
        }
        return "$n $lead$qualifier$noun · $arrRange$paren"
    }

    fun resetSearchToNow(prev: PlannerSearch): PlannerSearch =
        prev.copy(
            date = null,
            time = null,
            timeMode = null,
            winStart = null,
            winSpan = null,
        )

    fun formatBoardingBucket(bucket: BoardingBucket): String = when (bucket) {
        BoardingBucket.FRONT -> "Board front"
        BoardingBucket.MIDDLE -> "Board middle"
        BoardingBucket.BACK -> "Board back"
    }

    fun formatBoardingLabel(suggestion: BoardingPositionSuggestion): String {
        val parts = ArrayList<String>(3)
        parts.add(formatBoardingBucket(suggestion.bucket))
        val sector = suggestion.sectorRange?.trim().orEmpty()
        val coach = suggestion.coachRange?.trim().orEmpty()
        if (sector.isNotEmpty()) parts.add("Sectors $sector")
        if (coach.isNotEmpty()) parts.add("Coaches $coach")
        return parts.joinToString(" · ")
    }

    fun formatBoardingSavings(suggestion: BoardingPositionSuggestion): String {
        val distM = max(0, suggestion.estimatedSavingsM)
        val sec = max(0, suggestion.estimatedSavingsSec)
        if (sec >= 60) {
            val mins = max(1, (sec / 60.0).roundToInt())
            return "saves ~$distM m (~$mins min)"
        }
        return "saves ~$distM m (~$sec s)"
    }

    private val BOARDING_EXIT_PATTERNS = listOf(
        "central underpass",
        "head concourse",
        "underpass",
        "overpass",
        "escalator",
        "elevator",
        "stairs",
        "ramp",
        "exit",
    ).map { it to Regex("""\b${Regex.escape(it)}\b""") }

    fun boardingExitLabel(rationale: String): String {
        val lower = rationale.lowercase()
        return BOARDING_EXIT_PATTERNS.firstOrNull { (_, pattern) -> pattern.containsMatchIn(lower) }?.first ?: "exit"
    }

    fun formatBoardingCloser(suggestion: BoardingPositionSuggestion): String {
        val distM = max(0, suggestion.estimatedSavingsM)
        val sec = max(0, suggestion.estimatedSavingsSec)
        val timeTxt = if (sec >= 60) {
            val mins = max(1, (sec / 60.0).roundToInt())
            "~$mins min"
        } else {
            "~${sec}s"
        }
        val exitLabel = boardingExitLabel(suggestion.rationale)
        return "${distM}m closer to $exitLabel ($timeTxt)"
    }

    fun isTightTransfer(
        it: ResilientItinerary,
        tn: TransferNode?,
        idx: Int,
        activeWalkMin: Int? = null,
        simulatedTripIds: List<String> = emptyList(),
    ): Boolean {
        if (tn == null) return false
        val effBuf = tn.effectiveBufferMin ?: tn.scheduledBufferMin
        val walk = activeWalkMin ?: tn.minTransferMin
        if (walk > effBuf) return true
        val cp = tn.catchProb
        if (cp != null && cp < 0.72) return true
        val risk = transferRiskAssessment(it, tn, idx, simulatedTripIds)
        if (risk.level == RiskLevel.BAD) return true
        if (tn.isDelayedEarlierCatch == true && (tn.recoveryMissProb ?: 0.0) >= 0.15) return true
        if (cp == null && effBuf - walk <= 2) return true
        return false
    }

    fun shouldShowBoardingBadgeOnLeg(
        it: ResilientItinerary,
        legIdx: Int,
        boardingSuggestion: BoardingPositionSuggestion?,
        activeWalkMin: Int? = null,
        simulatedTripIds: List<String> = emptyList(),
    ): Boolean {
        if (boardingSuggestion == null) return false
        val tn = it.transferNodes.getOrNull(legIdx) ?: return false
        return isTightTransfer(it, tn, legIdx, activeWalkMin, simulatedTripIds)
    }

    fun boardingTierLabel(tier: BoardingTier): String = when (tier) {
        BoardingTier.TIER_A -> "Live formation"
        BoardingTier.TIER_B -> "Stopping rule"
        BoardingTier.TIER_C -> "Layout prior"
    }

    fun legPortionWarningText(lg: LegInfo, boardingTipsShown: Boolean = true): String? {
        if (lg.liveCanceled) return null
        if (boardingTipsShown && lg.boardingSuggestion != null) return null
        val note = if (!boardingTipsShown) lg.boardingSuggestion?.portionNote?.trim().orEmpty() else ""
        if (note.isNotEmpty()) return note
        val text = lg.portionWarning?.trim().orEmpty()
        return text.ifEmpty { null }
    }

    fun shouldShowGuidedCatchHint(tn: TransferNode): Boolean {
        if (tn.isUserOverride == true) return false
        if (tn.boardingSuggestion == null) return false
        val g = tn.guidedCatchProb ?: return false
        val c = tn.catchProb ?: return false
        if (!g.isFinite() || !c.isFinite()) return false
        return g > c + 0.01
    }

    fun applyOptimisticSimCancel(
        it: ResilientItinerary,
        simOverrides: Map<String, SimOverride>?,
    ): ResilientItinerary {
        if (simOverrides.isNullOrEmpty()) return it
        val hasUncanceledSimLeg = it.legs.any { (simOverrides[it.tripId]?.canceled == true) && !it.liveCanceled }
        if (!hasUncanceledSimLeg && !(it.isCanceled == true && it.legs.any { l -> l.boardingSuggestion != null })) {
            return it
        }
        val anyLegCanceled = it.legs.any { it.liveCanceled || simOverrides[it.tripId]?.canceled == true }
        if (!anyLegCanceled) return it
        return it.copy(
            isCanceled = true,
            canceledReason = if (it.isCanceled == true) it.canceledReason else "Canceled in your what-if simulation.",
            legs = it.legs.map { lg ->
                val simCancel = simOverrides[lg.tripId]?.canceled == true
                when {
                    simCancel && !lg.liveCanceled -> lg.copy(
                        liveCanceled = true,
                        liveDelayMin = null,
                        liveDepDelayMin = null,
                        liveArrDelayMin = null,
                        boardingSuggestion = null,
                    )
                    lg.boardingSuggestion != null -> lg.copy(boardingSuggestion = null)
                    else -> lg
                }
            },
        )
    }

    fun effectiveLegBoardingSuggestion(
        legs: List<LegInfo>,
        legIdx: Int,
        showBoardingTips: Boolean,
        simOverrides: Map<String, SimOverride>? = null,
    ): BoardingPositionSuggestion? {
        if (!showBoardingTips) return null
        val lg = legs.getOrNull(legIdx) ?: return null
        val sug = lg.boardingSuggestion ?: return null
        if (legs.any { it.liveCanceled || simOverrides?.get(it.tripId)?.canceled == true }) return null
        return sug
    }

    fun canceledReasonCopy(
        it: ResilientItinerary,
        simOverrides: Map<String, SimOverride>? = null,
    ): CanceledReasonCopy {
        val anySimCanceled = simOverrides != null && it.legs.any { simOverrides[it.tripId]?.canceled == true }
        val anyLiveOnlyCanceled = it.legs.any { it.liveCanceled && simOverrides?.get(it.tripId)?.canceled != true }
        if (anySimCanceled && !anyLiveOnlyCanceled) {
            return CanceledReasonCopy(
                label = "Canceled in what-if simulation",
                title = "Canceled in what-if simulation",
            )
        }
        return CanceledReasonCopy(
            label = it.canceledReason ?: "Does not run as scheduled",
            title = it.canceledReason ?: "Canceled in live feeds",
        )
    }

    // ---- Codecs & Paging helpers (parity with RouteDataContext.tsx) ----

    fun parseSimParam(raw: String?): Map<String, SimOverride> {
        if (raw.isNullOrBlank()) return emptyMap()
        val out = LinkedHashMap<String, SimOverride>()
        for (part in raw.split(',')) {
            val token = part.trim()
            if (token.isEmpty()) continue
            val colonIdx = token.lastIndexOf(':')
            if (colonIdx <= 0) continue
            val tripId = token.substring(0, colonIdx).trim()
            val action = token.substring(colonIdx + 1).trim().lowercase()
            if (tripId.isEmpty()) continue
            if (action == "cancel") {
                out[tripId] = SimOverride(delayMin = 0, canceled = true)
            } else {
                val dm = action.toIntOrNull()
                if (dm != null && dm in -60..360) {
                    out[tripId] = SimOverride(delayMin = dm, canceled = false)
                }
            }
        }
        return out
    }

    fun serializeSimParam(map: Map<String, SimOverride>): String =
        map.entries
            .sortedBy { it.key }
            .joinToString(",") { (tripId, ov) ->
                val suffix = if (ov.canceled) "cancel" else ov.delayMin.coerceIn(-60, 360).toString()
                "$tripId:$suffix"
            }

    fun serializeHubWalksParam(map: Map<String, HubWalkOverride>): String =
        map.entries
            .sortedBy { it.key }
            .joinToString(",") { (k, v) -> "$k=${v.walkMin.coerceIn(2, 45)}" }

    fun resolveWalkPace(search: PlannerSearch): WalkPace {
        if (search.pace != null) return search.pace
        val w = search.walk
        if (w != null && w < 0) return WalkPace.FAST
        if (w != null && w >= 5) return WalkPace.RELAXED5
        if (w != null && w > 0) return WalkPace.RELAXED3
        return WalkPace.NORMAL
    }

    fun buildRouteQueryParams(
        search: PlannerSearch,
        date: String,
        minDepMin: Int,
        maxDepMin: Int,
        walks: Map<String, HubWalkOverride> = emptyMap(),
        sims: Map<String, SimOverride> = emptyMap(),
    ): RouteQueryParams {
        val from = (search.from ?: DEFAULT_FROM).trim()
        val to = (search.to ?: DEFAULT_TO).trim()
        val maxTransfers = search.transfers?.takeIf { it in 0..8 }
        val style = effectiveStyleParams(search)
        val hubWalksStr = serializeHubWalksParam(walks).takeIf { it.isNotEmpty() }
        val simStr = serializeSimParam(sims).takeIf { it.isNotEmpty() }
        val deadline = if ((search.timeMode ?: TimeMode.DEP) == TimeMode.ARR && !search.time.isNullOrBlank()) {
            search.time
        } else {
            null
        }
        // CRITICAL: Always send risk=balanced (never risk=fast or risk=safe, which returns HTTP 400).
        return RouteQueryParams(
            from = from,
            to = to,
            date = date,
            mode = search.mode ?: TicketMode.FLEX,
            risk = "balanced",
            theta = style.theta,
            missPenalty = style.miss,
            walkPace = resolveWalkPace(search),
            minDep = BerlinClock.fmtApiClock(minDepMin),
            maxDep = BerlinClock.fmtApiClock(maxDepMin),
            maxTransfers = maxTransfers,
            hubWalks = hubWalksStr,
            sim = simStr,
            deadline = deadline,
        )
    }

    fun computeFirstPageBounds(
        search: PlannerSearch,
        todayISO: String = BerlinClock.berlinTodayISO(),
        nowBerlinMin: Int = BerlinClock.berlinCurrentMin(),
        minDepOverride: Int? = null,
    ): Pair<Int, Int> {
        val date = search.date ?: todayISO
        val isToday = date == todayISO
        val timeMode = search.timeMode ?: TimeMode.DEP
        val parsedTime = BerlinClock.parseHHMM(search.time)
        val minDepMin = when {
            minDepOverride != null -> max(0, minDepOverride)
            timeMode == TimeMode.ARR -> if (parsedTime != null && parsedTime < 360) max(0, parsedTime - 180) else 300
            parsedTime != null -> if (search.winStart != null) max(0, min(parsedTime, search.winStart)) else parsedTime
            search.winStart != null -> max(0, search.winStart)
            isToday -> min(23 * 60, nowBerlinMin)
            else -> 300
        }
        val firstEndMin = min(SERVICE_DAY_END_MIN, max(FIRST_PAGE_END_MIN, minDepMin + 90))
        return minDepMin to firstEndMin
    }

    fun bestWinnerIds(d: RouteApiResponse): Set<String> =
        listOfNotNull(
            d.bestTradeoffId,
            d.bestReliableId,
            d.bestMeanId,
            d.bestCvar90Id,
            d.bestP90Id,
        ).toSet()

    fun pageCoveredThrough(
        data: RouteApiResponse,
        rawCount: Int,
        windowEndMin: Int,
        fromMin: Int,
    ): Int {
        if (data.truncated == false || rawCount < API_ITINERARY_CAP) return windowEndMin
        val winners = bestWinnerIds(data)
        var m = fromMin
        for (it in data.itineraries) {
            if (it.id !in winners && it.depMin > m) {
                m = it.depMin
            }
        }
        return min(windowEndMin, if (m > fromMin) m else fromMin + 1)
    }

    fun mergeItineraries(
        base: List<ResilientItinerary>,
        extra: List<ResilientItinerary>,
    ): Pair<List<ResilientItinerary>, Int> {
        val known = base.map { it.id }.toSet()
        val fresh = deduplicateItineraries(extra).filter { it.id !in known }
        if (fresh.isEmpty()) return base to 0
        val list = (base + fresh).sortedWith { a, b ->
            val depCmp = a.depMin.compareTo(b.depMin)
            if (depCmp != 0) return@sortedWith depCmp
            val arrCmp = a.scheduledArrMin.compareTo(b.scheduledArrMin)
            if (arrCmp != 0) return@sortedWith arrCmp
            a.id.compareTo(b.id)
        }
        return list to fresh.size
    }
}
