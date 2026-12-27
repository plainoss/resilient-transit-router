package de.rtr.mobile.location

import kotlinx.coroutines.flow.Flow

enum class LocationPriority {
    HIGH_ACCURACY,
    BALANCED_POWER,
}

data class LocationRequestConfig(
    val intervalMs: Long,
    val priority: LocationPriority,
    val waitForAccurate: Boolean = false,
    val maxUpdateAgeMs: Long = 15_000L,
)

data class LocationFix(
    val lat: Double,
    val lon: Double,
    val accuracyM: Double,
    val speedMps: Double? = null,
    val bearingDeg: Double? = null,
    val timestampMs: Long,
    val isMock: Boolean = false,
)

enum class GpsSourceBadge(val wireLabel: String) {
    GPS_LIVE("gps+live"),
    ONBOARD_WIFI("onboard_wifi"),
    LIVE_ONLY("live_only"),
    TUNNEL_ESTIMATED("tunnel_estimated"),
}

interface LocationProvider {
    fun observeFixes(config: LocationRequestConfig): Flow<LocationFix>
    suspend fun getLastKnownFix(allowMock: Boolean = false): LocationFix?
    fun isLocationEnabled(): Boolean = true
    suspend fun getCurrentFix(
        maxAgeMs: Long = 15_000L,
        timeoutMs: Long = 4_000L,
        allowMock: Boolean = false,
    ): LocationFix? = getLastKnownFix(allowMock)
}
