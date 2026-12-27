package de.rtr.mobile.location

enum class RejectionReason {
    NON_FINITE_COORDS,
    INVALID_TIMESTAMP,
    STALE_FIX,
    INVALID_ACCURACY,
    MOCK_DISALLOWED,
    MULTIPATH_SPIKE,
}

data class QualityPolicy(
    val maxFixAgeMs: Long = 30_000L,
    val downgradeAccuracyM: Double = 150.0,
    val multipathMaxImpliedSpeedMps: Double = 110.0,
    val multipathAccuracyThresholdM: Double = 35.0,
    val allowMockFixes: Boolean = false,
) {
    companion object {
        /** Slightly wider freshness and rail-car accuracy tolerances for active pinned tracking. */
        fun forRailTracking(allowMockFixes: Boolean = false): QualityPolicy = QualityPolicy(
            maxFixAgeMs = 60_000L,
            downgradeAccuracyM = 250.0,
            allowMockFixes = allowMockFixes,
        )

        /** Forgiving freshness and rail-car accuracy tolerances for Mode B train identification. */
        fun forModeBIdentify(allowMockFixes: Boolean = false): QualityPolicy = QualityPolicy(
            maxFixAgeMs = 60_000L,
            downgradeAccuracyM = 200.0,
            allowMockFixes = allowMockFixes,
        )
    }
}

data class GatedLocationFix(
    val fix: LocationFix,
    val isDowngraded: Boolean,
    val smoothedSpeedMps: Double,
    val effectiveBearingDeg: Double?,
)

sealed interface QualityGateOutcome {
    data class Accepted(val gated: GatedLocationFix) : QualityGateOutcome
    data class Rejected(val reason: RejectionReason) : QualityGateOutcome
}

class LocationQualityGate(
    private val policy: QualityPolicy = QualityPolicy(),
) {
    private var lastAccepted: LocationFix? = null
    private var emaSpeedMps: Double = 0.0
    private var hasSpeed: Boolean = false

    fun reset() {
        lastAccepted = null
        emaSpeedMps = 0.0
        hasSpeed = false
    }

    fun evaluate(fix: LocationFix, nowMs: Long): QualityGateOutcome {
        if (
            !fix.lat.isFinite() || !fix.lon.isFinite() ||
            fix.lat !in -90.0..90.0 || fix.lon !in -180.0..180.0
        ) {
            return QualityGateOutcome.Rejected(RejectionReason.NON_FINITE_COORDS)
        }
        if (fix.timestampMs <= 0L) {
            return QualityGateOutcome.Rejected(RejectionReason.INVALID_TIMESTAMP)
        }
        if (nowMs - fix.timestampMs > policy.maxFixAgeMs) {
            return QualityGateOutcome.Rejected(RejectionReason.STALE_FIX)
        }
        if (!fix.accuracyM.isFinite() || fix.accuracyM <= 0.0) {
            return QualityGateOutcome.Rejected(RejectionReason.INVALID_ACCURACY)
        }
        if (fix.isMock && !policy.allowMockFixes) {
            return QualityGateOutcome.Rejected(RejectionReason.MOCK_DISALLOWED)
        }

        val prev = lastAccepted
        var impliedSpeed: Double? = null
        var impliedBearing: Double? = null
        if (prev != null) {
            val dtMs = fix.timestampMs - prev.timestampMs
            if (dtMs <= 0L) {
                return QualityGateOutcome.Rejected(RejectionReason.STALE_FIX)
            }
            val distM = GeoMath.haversineM(prev.lat, prev.lon, fix.lat, fix.lon)
            val dtSec = dtMs / 1000.0
            val speed = distM / dtSec
            impliedSpeed = speed
            if (distM >= 10.0) {
                impliedBearing = GeoMath.initialBearingDeg(prev.lat, prev.lon, fix.lat, fix.lon)
            }
            if (speed > policy.multipathMaxImpliedSpeedMps && fix.accuracyM > policy.multipathAccuracyThresholdM) {
                return QualityGateOutcome.Rejected(RejectionReason.MULTIPATH_SPIKE)
            }
        }

        val isDowngraded = fix.accuracyM > policy.downgradeAccuracyM
        val rawSpeed: Double? = fix.speedMps?.takeIf { it.isFinite() && it >= 0.0 }
            ?: impliedSpeed
        if (rawSpeed != null) {
            val clampedSpeed = rawSpeed.coerceIn(0.0, policy.multipathMaxImpliedSpeedMps)
            val alpha = when {
                isDowngraded -> 0.15
                fix.accuracyM <= 35.0 -> 0.45
                else -> 0.30
            }
            emaSpeedMps = if (!hasSpeed) {
                hasSpeed = true
                clampedSpeed
            } else {
                alpha * clampedSpeed + (1.0 - alpha) * emaSpeedMps
            }
        }

        val bearing = fix.bearingDeg?.takeIf { it.isFinite() }?.let { ((it % 360.0) + 360.0) % 360.0 }
            ?: impliedBearing
        lastAccepted = fix
        return QualityGateOutcome.Accepted(
            GatedLocationFix(
                fix = fix,
                isDowngraded = isDowngraded,
                smoothedSpeedMps = emaSpeedMps,
                effectiveBearingDeg = bearing,
            )
        )
    }
}
