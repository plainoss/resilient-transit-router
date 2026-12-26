package de.rtr.mobile.domain

import kotlinx.datetime.DatePeriod
import kotlinx.datetime.DayOfWeek
import kotlinx.datetime.LocalDate
import kotlinx.datetime.Month
import kotlinx.datetime.TimeZone
import kotlinx.datetime.plus
import kotlinx.datetime.toLocalDateTime
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.time.Clock
import kotlin.time.Instant

object BerlinClock {
    val BERLIN_TZ: TimeZone = TimeZone.of("Europe/Berlin")
    const val FIRST_PAGE_END_MIN: Int = 23 * 60 + 30
    const val SERVICE_DAY_END_MIN: Int = 29 * 60 + 59

    fun nowMs(): Long = Clock.System.now().toEpochMilliseconds()

    /** Current calendar date (`YYYY-MM-DD`) in `Europe/Berlin`. */
    fun berlinTodayISO(nowMs: Long = this.nowMs()): String {
        val dt = Instant.fromEpochMilliseconds(nowMs).toLocalDateTime(BERLIN_TZ)
        return dt.date.toString()
    }

    /** Current minutes since midnight (`0..=1439`) in `Europe/Berlin`. */
    fun berlinCurrentMin(nowMs: Long = this.nowMs()): Int {
        val dt = Instant.fromEpochMilliseconds(nowMs).toLocalDateTime(BERLIN_TZ)
        return dt.hour * 60 + dt.minute
    }

    /** Shifts a `YYYY-MM-DD` calendar date by `days` (timezone-independent). */
    fun addDaysISO(iso: String, days: Int): String {
        val date = runCatching { LocalDate.parse(iso) }.getOrNull() ?: return iso
        return date.plus(DatePeriod(days = days)).toString()
    }

    /** Short weekday label for a `YYYY-MM-DD` date, e.g. "Thu 24 Dec". */
    fun fmtDayLabel(iso: String): String {
        val date = runCatching { LocalDate.parse(iso) }.getOrNull() ?: return iso
        val dow = when (date.dayOfWeek) {
            DayOfWeek.MONDAY -> "Mon"
            DayOfWeek.TUESDAY -> "Tue"
            DayOfWeek.WEDNESDAY -> "Wed"
            DayOfWeek.THURSDAY -> "Thu"
            DayOfWeek.FRIDAY -> "Fri"
            DayOfWeek.SATURDAY -> "Sat"
            DayOfWeek.SUNDAY -> "Sun"
        }
        val month = when (date.month) {
            Month.JANUARY -> "Jan"
            Month.FEBRUARY -> "Feb"
            Month.MARCH -> "Mar"
            Month.APRIL -> "Apr"
            Month.MAY -> "May"
            Month.JUNE -> "Jun"
            Month.JULY -> "Jul"
            Month.AUGUST -> "Aug"
            Month.SEPTEMBER -> "Sep"
            Month.OCTOBER -> "Oct"
            Month.NOVEMBER -> "Nov"
            Month.DECEMBER -> "Dec"
        }
        return "$dow ${date.day} $month"
    }

    private val HHMM_REGEX = Regex("""^(\d{1,2}):(\d{2})$""")

    fun parseHHMM(s: String?): Int? {
        if (s.isNullOrBlank()) return null
        val match = HHMM_REGEX.matchEntire(s.trim()) ?: return null
        val hh = match.groupValues[1].toIntOrNull() ?: return null
        val mm = match.groupValues[2].toIntOrNull() ?: return null
        if (hh !in 0..23 || mm !in 0..59) return null
        return hh * 60 + mm
    }

    fun fmtTime(mins: Double?): String {
        if (mins == null || !mins.isFinite()) return "—"
        val m = mins.roundToInt()
        val dayDelta = floor(m / 1440.0).toInt()
        val dayPrefix = if (dayDelta != 0) "${if (dayDelta > 0) "+" else ""}${dayDelta}d " else ""
        val mm = ((m % 1440) + 1440) % 1440
        val hhStr = (mm / 60).toString().padStart(2, '0')
        val mmStr = (mm % 60).toString().padStart(2, '0')
        return "$dayPrefix$hhStr:$mmStr"
    }

    fun fmtTime(mins: Int): String = fmtTime(mins.toDouble())

    fun fmtShortTime(mins: Double?): String {
        if (mins == null || !mins.isFinite()) return "—"
        val m = mins.roundToInt()
        val mm = ((m % 1440) + 1440) % 1440
        val hhStr = (mm / 60).toString().padStart(2, '0')
        val mmStr = (mm % 60).toString().padStart(2, '0')
        return "$hhStr:$mmStr"
    }

    fun fmtShortTime(mins: Int): String = fmtShortTime(mins.toDouble())

    /** `HH:MM` for the API, allowing service-day hours beyond 23 (`00..=29:59`). */
    fun fmtApiClock(min: Int): String {
        val m = max(0, min(SERVICE_DAY_END_MIN, min))
        val hhStr = (m / 60).toString().padStart(2, '0')
        val mmStr = (m % 60).toString().padStart(2, '0')
        return "$hhStr:$mmStr"
    }

    fun fmtDur(mins: Double?): String {
        if (mins == null || !mins.isFinite()) return "—"
        val m = max(0, mins.roundToInt())
        return "${m / 60}h ${(m % 60).toString().padStart(2, '0')}m"
    }

    fun fmtDur(mins: Int): String = fmtDur(mins.toDouble())

    fun fmtDelta(deltaMin: Double?): String {
        if (deltaMin == null || !deltaMin.isFinite()) return "—"
        val m = deltaMin.roundToInt()
        return if (m <= 0) "Fastest" else "+${m}m"
    }

    /** Compute clean, non-overlapping duration axis ticks (works smoothly from 2h up to 52h+ spans). */
    fun computeTimelineTicks(maxRelSpan: Int, compact: Boolean = false): List<Int> {
        val span = max(60, maxRelSpan)
        val targetMaxTicks = if (compact) 5 else 7
        val candidates = intArrayOf(30, 60, 120, 180, 240, 360, 480, 720, 960, 1440)
        var step = candidates.last()
        for (c in candidates) {
            if (span.toDouble() / c <= targetMaxTicks) {
                step = c
                break
            }
        }
        val ticks = ArrayList<Int>()
        var d = 0
        while (d <= span) {
            ticks.add(d)
            d += step
        }
        return ticks
    }

    /** Compute summary header departure range using true min/max across any sort order. */
    fun computeTimeRangeLabel(depMinutes: List<Int>, fallbackStartMin: Int): String {
        if (depMinutes.isEmpty()) return fmtShortTime(fallbackStartMin)
        val minD = depMinutes.min()
        val maxD = depMinutes.max()
        val a = fmtTime(minD)
        val b = fmtTime(maxD)
        return if (a == b) a else "$a–$b"
    }

    fun computeTimeRangeLabelFromItineraries(itins: List<ResilientItinerary>, fallbackStartMin: Int): String =
        computeTimeRangeLabel(itins.map { it.depMin }, fallbackStartMin)
}
