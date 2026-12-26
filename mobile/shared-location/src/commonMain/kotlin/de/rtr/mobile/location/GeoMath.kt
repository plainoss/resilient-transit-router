package de.rtr.mobile.location

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

data class SegmentProjection(
    val projectedFraction: Double,
    val rawFraction: Double,
    val alongTrackM: Double,
    val segmentLengthM: Double,
    val crossTrackM: Double,
    val segmentBearingDeg: Double,
    val passedEndBisector: Boolean,
)

object GeoMath {
    private const val EARTH_RADIUS_M = 6_371_000.0
    private const val DEG_TO_RAD = PI / 180.0
    private const val RAD_TO_DEG = 180.0 / PI

    fun haversineM(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val dLat = (lat2 - lat1) * DEG_TO_RAD
        val dLon = (lon2 - lon1) * DEG_TO_RAD
        val rLat1 = lat1 * DEG_TO_RAD
        val rLat2 = lat2 * DEG_TO_RAD
        val sinLat = sin(dLat / 2.0)
        val sinLon = sin(dLon / 2.0)
        val a = sinLat * sinLat + cos(rLat1) * cos(rLat2) * sinLon * sinLon
        val c = 2.0 * atan2(sqrt(a), sqrt((1.0 - a).coerceAtLeast(0.0)))
        return EARTH_RADIUS_M * c
    }

    /** Initial forward bearing from point 1 to point 2 in degrees `[0.0, 360.0)`. */
    fun initialBearingDeg(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val phi1 = lat1 * DEG_TO_RAD
        val phi2 = lat2 * DEG_TO_RAD
        val dLambda = (lon2 - lon1) * DEG_TO_RAD
        val y = sin(dLambda) * cos(phi2)
        val x = cos(phi1) * sin(phi2) - sin(phi1) * cos(phi2) * cos(dLambda)
        val deg = atan2(y, x) * RAD_TO_DEG
        return ((deg % 360.0) + 360.0) % 360.0
    }

    /** Smallest unsigned angular difference in degrees `[0.0, 180.0]`. */
    fun angularDiffDeg(a: Double, b: Double): Double {
        val diff = abs(((a - b) % 360.0 + 540.0) % 360.0 - 180.0)
        return diff
    }

    /**
     * Projects point `(lat, lon)` onto straight-line segment `[A(aLat, aLon) -> B(bLat, bLon)]`
     * using local tangent-plane coordinates centered on the segment midpoint.
     */
    fun projectOntoSegment(
        lat: Double,
        lon: Double,
        aLat: Double,
        aLon: Double,
        bLat: Double,
        bLon: Double,
    ): SegmentProjection {
        val segLen = haversineM(aLat, aLon, bLat, bLon)
        val bearing = initialBearingDeg(aLat, aLon, bLat, bLon)
        if (segLen < 1.0) {
            val dist = haversineM(lat, lon, aLat, aLon)
            return SegmentProjection(
                projectedFraction = 0.0,
                rawFraction = 0.0,
                alongTrackM = 0.0,
                segmentLengthM = segLen,
                crossTrackM = dist,
                segmentBearingDeg = bearing,
                passedEndBisector = false,
            )
        }
        val midLatRad = ((aLat + bLat) * 0.5) * DEG_TO_RAD
        val cosLat = cos(midLatRad).coerceAtLeast(1e-6)
        val mPerDegLat = EARTH_RADIUS_M * DEG_TO_RAD
        val mPerDegLon = mPerDegLat * cosLat

        val bx = (bLon - aLon) * mPerDegLon
        val by = (bLat - aLat) * mPerDegLat
        val px = (lon - aLon) * mPerDegLon
        val py = (lat - aLat) * mPerDegLat

        val lenSq = bx * bx + by * by
        val rawT = if (lenSq > 0.0) (px * bx + py * by) / lenSq else 0.0
        val projT = rawT.coerceIn(0.0, 1.0)
        val closestX = projT * bx
        val closestY = projT * by
        val dx = px - closestX
        val dy = py - closestY
        val crossTrack = sqrt(dx * dx + dy * dy)
        return SegmentProjection(
            projectedFraction = projT,
            rawFraction = rawT,
            alongTrackM = projT * segLen,
            segmentLengthM = segLen,
            crossTrackM = crossTrack,
            segmentBearingDeg = bearing,
            passedEndBisector = rawT >= 1.0,
        )
    }
}
