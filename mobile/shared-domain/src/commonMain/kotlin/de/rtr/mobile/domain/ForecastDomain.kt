package de.rtr.mobile.domain

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

const val FORECAST_WARMING_BANNER =
    "Warming up forecasts for later today & tomorrow — refresh in ~1 min."

data class ForecastLabel(
    val status: String,
    val hasMetrics: Boolean,
    val short: String,
    val long: String,
)

object ForecastDomain {
    /** `5d 2h` / `14h 52m` / `35m` for a minute count (never negative). */
    fun fmtOpensIn(min: Double): String {
        val m = max(0, min.roundToInt())
        if (m < 60) return "${m}m"
        if (m >= 2880) {
            val d = m / 1440
            val h = (m % 1440) / 60
            return if (h == 0) "${d}d" else "${d}d ${h}h"
        }
        val h = m / 60
        val r = m % 60
        return if (r == 0) "${h}h" else "${h}h ${r}m"
    }

    fun fmtOpensIn(min: Int): String = fmtOpensIn(min.toDouble())

    fun forecastLabel(it: ResilientItinerary): ForecastLabel =
        forecastLabel(
            forecastStatus = it.forecastStatus,
            forecastOpensInMin = it.forecastOpensInMin,
            hasForecastMetric = it.metrics.hasForecast,
        )

    fun forecastLabel(
        forecastStatus: ForecastStatus?,
        forecastOpensInMin: Double? = null,
        hasForecastMetric: Boolean? = null,
    ): ForecastLabel {
        if (hasForecastMetric == true) {
            return ForecastLabel(
                status = "full",
                hasMetrics = true,
                short = "Forecast",
                long = "Live forecast available.",
            )
        }
        return when (forecastStatus) {
            ForecastStatus.FULL -> ForecastLabel(
                status = "full",
                hasMetrics = true,
                short = "Forecast",
                long = "Live forecast available.",
            )
            ForecastStatus.COMPLETED -> ForecastLabel(
                status = "completed",
                hasMetrics = false,
                short = "Already ran",
                long = "This connection has already run. Forecasts are only kept for running and upcoming trains, so there are no odds to show.",
            )
            ForecastStatus.BEYOND_HORIZON -> {
                val opens = forecastOpensInMin?.let { fmtOpensIn(it) }
                ForecastLabel(
                    status = "beyond_horizon",
                    hasMetrics = false,
                    short = if (opens != null) "Forecast in $opens" else "Too early",
                    long = if (opens != null) {
                        "Too early for a forecast: it opens in about $opens (live forecasts only cover the next hours)."
                    } else {
                        "Too early for a forecast: live forecasts only cover the next hours."
                    },
                )
            }
            ForecastStatus.IN_PROGRESS -> ForecastLabel(
                status = "in_progress",
                hasMetrics = false,
                short = "Running · no forecast",
                long = "This trip is already under way but the latest forecast pass did not cover it.",
            )
            ForecastStatus.NOT_COVERED -> ForecastLabel(
                status = "not_covered",
                hasMetrics = false,
                short = "Forecast pending",
                long = "Not covered by the latest forecast pass yet; it normally appears within a few minutes.",
            )
            ForecastStatus.WARMING -> ForecastLabel(
                status = "warming",
                hasMetrics = false,
                short = "Warming up",
                long = "Server just started — forecasts for later trips are still computing.",
            )
            ForecastStatus.PARTIAL -> ForecastLabel(
                status = "partial",
                hasMetrics = false,
                short = "Partial forecast",
                long = "Only some trains of this connection have a forecast, so combined odds are not shown.",
            )
            ForecastStatus.MODEL_UNAVAILABLE -> ForecastLabel(
                status = "model_unavailable",
                hasMetrics = false,
                short = "Forecast offline",
                long = "The forecast model is unavailable or stale right now.",
            )
            null -> ForecastLabel(
                status = "unknown",
                hasMetrics = hasForecastMetric == true,
                short = "No forecast",
                long = "No forecast available.",
            )
        }
    }

    /** Replaces the old "No live · on time avg" text, which claimed an average for legs without a forecast. */
    fun legNoLiveText(lg: LegInfo, arrEstDelay: Int): String =
        legNoLiveText(lg.isMlForecast == true, lg.forecastReason, arrEstDelay)

    fun legNoLiveText(
        isMlForecast: Boolean,
        forecastReason: LegForecastReason?,
        arrEstDelay: Int,
    ): String {
        if (isMlForecast) {
            return "No live · ${if (arrEstDelay == 0) "on time avg" else "+${arrEstDelay}m avg"}"
        }
        return when (forecastReason) {
            LegForecastReason.COMPLETED -> "No live · already ran"
            LegForecastReason.BEYOND_HORIZON -> "No live · forecast opens later"
            LegForecastReason.NOT_COVERED -> "No live · no forecast yet"
            LegForecastReason.WARMING -> "No live · forecast warming up"
            LegForecastReason.MODEL_UNAVAILABLE -> "No live · forecast offline"
            null -> "No live data"
        }
    }

    /**
     * How much later than Plan A a fallback arrives: scheduled fallback arrival minus scheduled
     * Plan A arrival.
     */
    fun fbLaterMin(
        scheduledFinalArrMin: Int?,
        laterThanPlanMin: Int?,
        planSchedArr: Int,
    ): Int? {
        if (scheduledFinalArrMin != null) return scheduledFinalArrMin - planSchedArr
        return laterThanPlanMin
    }

    fun fbLaterMin(fb: FallbackOption, planSchedArr: Int): Int? =
        fbLaterMin(fb.scheduledFinalArrMin, fb.laterThanPlanMin, planSchedArr)

    fun fmtLater(slip: Int): String = when {
        slip < 0 -> "${abs(slip)}m earlier"
        slip == 0 -> "Same arrival"
        else -> "+${slip}m later"
    }

    fun horizonNoticeText(
        orderedCount: Int,
        beyondHorizonCount: Int,
        partialCount: Int,
        minOpensInMin: Double?,
        maxOpensInMin: Double?,
    ): String? {
        if (orderedCount <= 0 || (beyondHorizonCount <= 0 && partialCount <= 0)) return null
        if (beyondHorizonCount == orderedCount) {
            if (minOpensInMin != null) {
                val opensTxt = fmtOpensIn(minOpensInMin)
                val varies = maxOpensInMin != null && maxOpensInMin.roundToInt() > minOpensInMin.roundToInt()
                return if (varies) {
                    "Forecast opens in ~$opensTxt for the earliest covered departure — live odds only cover the next hours."
                } else {
                    "Forecast opens in ~$opensTxt — live odds only cover the next hours."
                }
            }
            return "Too early for live forecasts on these departures — showing scheduled times."
        }
        if (partialCount > 0 && beyondHorizonCount > 0) {
            return "Some trains are outside the forecast horizon — combined odds are hidden for partial or future rows."
        }
        if (beyondHorizonCount > 0) {
            val noun = if (beyondHorizonCount == 1) "departure is" else "departures are"
            return "$beyondHorizonCount $noun outside the live forecast window."
        }
        return "Partial forecast: some trains lack live odds, so combined probabilities are hidden for those rows."
    }

    fun uncoveredMass(probs: List<Double>): Double {
        var covered = 0.0
        for (p in probs) {
            if (p.isFinite() && p > 0.0) {
                covered += p
            }
        }
        return max(0.0, 1.0 - covered)
    }
}
