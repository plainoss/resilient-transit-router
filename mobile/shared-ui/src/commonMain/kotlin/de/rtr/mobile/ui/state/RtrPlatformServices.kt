package de.rtr.mobile.ui.state

import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.TransferRiskAlert

enum class LocationPermissionStatus {
    GRANTED_FINE,
    GRANTED_COARSE,
    DENIED,
}

interface PlatformServices {
    val isDebug: Boolean
    fun hasLocationPermission(): LocationPermissionStatus
    suspend fun requestLocationPermission(requireFine: Boolean): LocationPermissionStatus
    suspend fun requestNotificationPermissionIfNeeded(): Boolean
    fun startTripTrackingService(routeTitle: String, nextStopSummary: String): Boolean
    fun updateTripTrackingNotification(routeTitle: String, nextStopSummary: String)
    fun stopTripTrackingService()
    fun notifyTransferAlert(alert: TransferRiskAlert)
    fun triggerHapticClick()
    fun openExternalUrl(url: String)
    suspend fun fetchFreshLocationFixes(count: Int = 2, timeoutMs: Long = 5_000L): List<LocationFix> = emptyList()
    fun syncDynamicShortcuts(corridors: List<SavedCorridor>, hasActivePinnedTrip: Boolean = false) {}
}

object NoOpPlatformServices : PlatformServices {
    override val isDebug: Boolean = true
    override fun hasLocationPermission(): LocationPermissionStatus = LocationPermissionStatus.GRANTED_FINE
    override suspend fun requestLocationPermission(requireFine: Boolean): LocationPermissionStatus =
        LocationPermissionStatus.GRANTED_FINE
    override suspend fun requestNotificationPermissionIfNeeded(): Boolean = true
    override fun startTripTrackingService(routeTitle: String, nextStopSummary: String): Boolean = true
    override fun updateTripTrackingNotification(routeTitle: String, nextStopSummary: String) {}
    override fun stopTripTrackingService() {}
    override fun notifyTransferAlert(alert: TransferRiskAlert) {}
    override fun triggerHapticClick() {}
    override fun openExternalUrl(url: String) {}
}
