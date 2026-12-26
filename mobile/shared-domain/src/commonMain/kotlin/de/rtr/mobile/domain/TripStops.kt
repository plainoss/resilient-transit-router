package de.rtr.mobile.domain

data class SegmentedTripStops(
    val upstream: List<TripStopInfo>,
    val ridden: List<TripStopInfo>,
    val mid: List<TripStopInfo>,
    val onward: List<TripStopInfo>,
    val boardIdx: Int,
    val alightIdx: Int,
)

object TripStops {
    private val DIGITS_6_TO_9_RE = Regex("""^\d{6,9}$""")

    /** Stable cache key for `/api/trip` responses — ignores leg endpoints and `sim`. */
    fun tripCacheKey(tripId: String, date: String): String = "$tripId|$date"

    private fun stopIdMatches(stopId: String, filter: String): Boolean {
        if (stopId.isEmpty() || filter.isEmpty()) return false
        val s = stopId.trim()
        val f = filter.trim()
        if (s == f) return true
        if (':' in f && s.startsWith("$f:")) return true
        if (':' in s && f.startsWith("$s:")) return true
        val sBase = s.substringBefore(':')
        val fBase = f.substringBefore(':')
        if (sBase.isNotEmpty() && fBase.isNotEmpty() && DIGITS_6_TO_9_RE.matches(sBase) && sBase == fBase) {
            return true
        }
        return false
    }

    /**
     * Splits a full `/api/trip` stop sequence into upstream / ridden / mid / onward
     * strictly on the client using leg `from_id`/`to_id`.
     */
    fun sliceTripStopsBySegment(
        stops: List<TripStopInfo>,
        fromId: String? = null,
        toId: String? = null,
    ): SegmentedTripStops {
        if (stops.isEmpty()) {
            return SegmentedTripStops(
                upstream = emptyList(),
                ridden = emptyList(),
                mid = emptyList(),
                onward = emptyList(),
                boardIdx = 0,
                alightIdx = 0,
            )
        }

        val f = fromId?.trim().orEmpty()
        val t = toId?.trim().orEmpty()
        var boardIdx = if (f.isNotEmpty()) stops.indexOfFirst { stopIdMatches(it.stationId, f) } else -1
        var alightIdx = if (t.isNotEmpty()) stops.indexOfLast { stopIdMatches(it.stationId, t) } else -1

        if (boardIdx < 0 && alightIdx < 0) {
            val up = stops.filter { it.segment == TripStopSegment.UPSTREAM }
            val rid = stops.filter { it.segment == TripStopSegment.RIDDEN }
            val onw = stops.filter { it.segment == TripStopSegment.ONWARD }
            if (rid.isNotEmpty()) {
                return SegmentedTripStops(
                    upstream = up,
                    ridden = rid,
                    mid = if (rid.size > 2) rid.subList(1, rid.size - 1) else emptyList(),
                    onward = onw,
                    boardIdx = up.size,
                    alightIdx = up.size + rid.size - 1,
                )
            }
            return SegmentedTripStops(
                upstream = emptyList(),
                ridden = stops,
                mid = if (stops.size > 2) stops.subList(1, stops.size - 1) else emptyList(),
                onward = emptyList(),
                boardIdx = 0,
                alightIdx = stops.size - 1,
            )
        }

        if (boardIdx < 0) boardIdx = 0
        if (alightIdx < 0) alightIdx = stops.size - 1
        if (boardIdx > alightIdx) {
            boardIdx = 0
            alightIdx = stops.size - 1
        }

        val upstream = stops.subList(0, boardIdx)
        val ridden = stops.subList(boardIdx, alightIdx + 1)
        val mid = if (ridden.size > 2) ridden.subList(1, ridden.size - 1) else emptyList()
        val onward = stops.subList(alightIdx + 1, stops.size)
        return SegmentedTripStops(
            upstream = upstream,
            ridden = ridden,
            mid = mid,
            onward = onward,
            boardIdx = boardIdx,
            alightIdx = alightIdx,
        )
    }
}
