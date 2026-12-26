package de.rtr.mobile.location

import de.rtr.mobile.domain.TripStopInfo

object GermanRailTraceSimulator {
    /**
     * Generates deterministic synthetic fixes interpolating straight-line along consecutive stops.
     */
    fun generateCorridorTrace(
        stops: List<TripStopInfo>,
        startTimeMs: Long,
        stepMs: Long = 10_000L,
        stepsPerSegment: Int = 5,
        accuracyM: Double = 12.0,
        isMock: Boolean = true,
    ): List<LocationFix> {
        val fixes = ArrayList<LocationFix>()
        var t = startTimeMs
        for (i in 0 until stops.size - 1) {
            val a = stops[i]
            val b = stops[i + 1]
            val aLat = a.lat ?: continue
            val aLon = a.lon ?: continue
            val bLat = b.lat ?: continue
            val bLon = b.lon ?: continue
            val segLen = GeoMath.haversineM(aLat, aLon, bLat, bLon)
            val bearing = GeoMath.initialBearingDeg(aLat, aLon, bLat, bLon)
            val speed = (segLen / ((stepsPerSegment * stepMs) / 1000.0)).coerceIn(10.0, 80.0)

            for (s in 0 until stepsPerSegment) {
                val frac = s.toDouble() / stepsPerSegment.toDouble()
                val lat = aLat + (bLat - aLat) * frac
                val lon = aLon + (bLon - aLon) * frac
                fixes.add(
                    LocationFix(
                        lat = lat,
                        lon = lon,
                        accuracyM = accuracyM,
                        speedMps = if (s == 0) 0.5 else speed,
                        bearingDeg = bearing,
                        timestampMs = t,
                        isMock = isMock,
                    )
                )
                t += stepMs
            }
        }
        val last = stops.lastOrNull()
        if (last?.lat != null && last.lon != null) {
            fixes.add(
                LocationFix(
                    lat = last.lat!!,
                    lon = last.lon!!,
                    accuracyM = accuracyM,
                    speedMps = 0.0,
                    bearingDeg = fixes.lastOrNull()?.bearingDeg,
                    timestampMs = t,
                    isMock = isMock,
                )
            )
        }
        return fixes
    }

    /** Sample Mannheim -> Stuttgart -> Ulm stops with real WGS84 coordinates. */
    fun sampleMannheimStuttgartUlmStops(baseEpochSec: Long = 1_798_191_000L): List<TripStopInfo> = listOf(
        TripStopInfo(
            seq = 0,
            stationId = "s_ma",
            stationName = "Mannheim Hbf",
            arrMin = 600,
            depMin = 600,
            arrSched = baseEpochSec,
            depSched = baseEpochSec,
            lat = 49.4796,
            lon = 8.4694,
        ),
        TripStopInfo(
            seq = 1,
            stationId = "s_vai",
            stationName = "Vaihingen (Enz)",
            arrMin = 625,
            depMin = 626,
            arrSched = baseEpochSec + 1_500L,
            depSched = baseEpochSec + 1_560L,
            lat = 48.9436,
            lon = 8.9531,
        ),
        TripStopInfo(
            seq = 2,
            stationId = "s_st",
            stationName = "Stuttgart Hbf",
            arrMin = 642,
            depMin = 645,
            arrSched = baseEpochSec + 2_520L,
            depSched = baseEpochSec + 2_700L,
            lat = 48.7840,
            lon = 9.1816,
        ),
    )
}
