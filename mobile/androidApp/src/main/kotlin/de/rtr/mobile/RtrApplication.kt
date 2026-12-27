package de.rtr.mobile

import android.Manifest
import android.app.Application
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ShortcutInfo
import android.content.pm.ShortcutManager
import android.graphics.drawable.Icon
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.Build
import android.os.StrictMode
import androidx.core.content.ContextCompat
import de.rtr.mobile.data.OfflineSnapshotCache
import de.rtr.mobile.data.UserPreferencesRepository
import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.LocationPriority
import de.rtr.mobile.location.LocationRequestConfig
import de.rtr.mobile.location.TransferRiskAlert
import de.rtr.mobile.network.AndroidWifiIcePortalTransport
import de.rtr.mobile.network.DefaultIcePortalClient
import de.rtr.mobile.network.EndpointDefaults
import de.rtr.mobile.network.LiveSyncEngine
import de.rtr.mobile.network.MutableEndpointProvider
import de.rtr.mobile.network.RedactedDiagnosticLog
import de.rtr.mobile.network.RtrApiClient
import de.rtr.mobile.ui.state.LocationPermissionStatus
import de.rtr.mobile.ui.state.PlatformServices
import de.rtr.mobile.ui.state.RtrAppController
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.withTimeoutOrNull
import okio.Path.Companion.toPath

class AndroidAppContainer(
    private val appContext: Context,
    val isDebug: Boolean,
) {
    val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    val diagnosticLog = RedactedDiagnosticLog()
    val endpointProvider = MutableEndpointProvider(
        initialUrl = EndpointDefaults.defaultUrl(isDebug),
        isDebug = isDebug,
    )
    val apiClient = RtrApiClient(
        endpointProvider = endpointProvider,
        diagnosticLog = diagnosticLog,
    )
    val liveSync = LiveSyncEngine(
        apiClient = apiClient,
        endpointProvider = endpointProvider,
        scope = appScope,
        diagnosticLog = diagnosticLog,
    )
    val prefsRepo = UserPreferencesRepository(
        dataStore = UserPreferencesRepository.createDataStore(
            scope = CoroutineScope(SupervisorJob() + Dispatchers.IO),
            producePath = { "${appContext.filesDir.absolutePath}/rtr_prefs.preferences_pb".toPath() },
        ),
        isDebug = isDebug,
    )
    val offlineCache = OfflineSnapshotCache(
        baseDir = "${appContext.cacheDir.absolutePath}/rtr_offline".toPath(),
    )
    val locationProvider = AndroidFusedLocationProvider(appContext)
    val platformServices = AndroidPlatformServices(appContext, isDebug, locationProvider)
    val icePortalTransport = AndroidWifiIcePortalTransport(appContext)
    val icePortalClient = DefaultIcePortalClient(
        transport = icePortalTransport,
        diagnosticLog = diagnosticLog,
    )

    val controller = RtrAppController(
        scope = appScope,
        apiClient = apiClient,
        endpointProvider = endpointProvider,
        liveSync = liveSync,
        prefsRepo = prefsRepo,
        offlineCache = offlineCache,
        locationProvider = locationProvider,
        diagnosticLog = diagnosticLog,
        platformServices = platformServices,
        icePortalClient = icePortalClient,
    )

    init {
        registerConnectivityCallback()
        controller.start()
    }

    private fun registerConnectivityCallback() {
        val cm = appContext.getSystemService(ConnectivityManager::class.java) ?: return
        val caps = cm.activeNetwork?.let { cm.getNetworkCapabilities(it) }
        val initiallyOnline = caps?.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) == true
        liveSync.setOnline(initiallyOnline)

        cm.registerDefaultNetworkCallback(object : ConnectivityManager.NetworkCallback() {
            override fun onAvailable(network: Network) {
                liveSync.setOnline(true)
            }

            override fun onLost(network: Network) {
                liveSync.setOnline(false)
            }
        })
    }
}

class AndroidPlatformServices(
    private val appContext: Context,
    override val isDebug: Boolean,
    private val locationProvider: AndroidFusedLocationProvider,
) : PlatformServices {

    interface PermissionRequester {
        suspend fun requestLocation(requireFine: Boolean): LocationPermissionStatus
        suspend fun requestNotifications(): Boolean
        fun triggerHaptic()
    }

    var activityRequester: PermissionRequester? = null

    override fun hasLocationPermission(): LocationPermissionStatus {
        val fine = ContextCompat.checkSelfPermission(appContext, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        if (fine) return LocationPermissionStatus.GRANTED_FINE
        val coarse = ContextCompat.checkSelfPermission(appContext, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        return if (coarse) LocationPermissionStatus.GRANTED_COARSE else LocationPermissionStatus.DENIED
    }

    override suspend fun requestLocationPermission(requireFine: Boolean): LocationPermissionStatus {
        val current = hasLocationPermission()
        if (current == LocationPermissionStatus.GRANTED_FINE) return current
        if (!requireFine && current == LocationPermissionStatus.GRANTED_COARSE) return current
        return activityRequester?.requestLocation(requireFine) ?: current
    }

    override suspend fun requestNotificationPermissionIfNeeded(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return true
        val granted = ContextCompat.checkSelfPermission(appContext, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        if (granted) return true
        return activityRequester?.requestNotifications() ?: false
    }

    override fun startTripTrackingService(routeTitle: String, nextStopSummary: String): Boolean {
        if (hasLocationPermission() == LocationPermissionStatus.DENIED) return false
        return try {
            val intent = Intent(appContext, TripTrackingForegroundService::class.java).apply {
                action = TripTrackingForegroundService.ACTION_START
                putExtra(TripTrackingForegroundService.EXTRA_ROUTE_TITLE, routeTitle)
                putExtra(TripTrackingForegroundService.EXTRA_SUMMARY, nextStopSummary)
            }
            ContextCompat.startForegroundService(appContext, intent)
            true
        } catch (_: Throwable) {
            false
        }
    }

    override fun updateTripTrackingNotification(routeTitle: String, nextStopSummary: String) {
        if (hasLocationPermission() == LocationPermissionStatus.DENIED) return
        try {
            val intent = Intent(appContext, TripTrackingForegroundService::class.java).apply {
                action = TripTrackingForegroundService.ACTION_UPDATE
                putExtra(TripTrackingForegroundService.EXTRA_ROUTE_TITLE, routeTitle)
                putExtra(TripTrackingForegroundService.EXTRA_SUMMARY, nextStopSummary)
            }
            appContext.startService(intent)
        } catch (_: Throwable) {
        }
    }

    override fun stopTripTrackingService() {
        try {
            appContext.stopService(Intent(appContext, TripTrackingForegroundService::class.java))
        } catch (_: Throwable) {
        }
    }

    override fun notifyTransferAlert(alert: TransferRiskAlert) {
        TripTrackingForegroundService.showTransferRiskNotification(appContext, alert)
    }

    override fun triggerHapticClick() {
        activityRequester?.triggerHaptic()
    }

    override fun openExternalUrl(url: String) {
        try {
            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                flags = Intent.FLAG_ACTIVITY_NEW_TASK
            }
            appContext.startActivity(intent)
        } catch (_: Throwable) {
        }
    }

    override fun syncDynamicShortcuts(corridors: List<SavedCorridor>, hasActivePinnedTrip: Boolean) {
        try {
            val sm = appContext.getSystemService(ShortcutManager::class.java) ?: return
            val maxSlots = sm.maxShortcutCountPerActivity.coerceIn(1, 4)
            val shortcuts = ArrayList<ShortcutInfo>(maxSlots)
            if (hasActivePinnedTrip && shortcuts.size < maxSlots) {
                val resumeIntent = Intent(appContext, MainActivity::class.java).apply {
                    action = Intent.ACTION_VIEW
                    putExtra(MainActivity.EXTRA_CORRIDOR_ID, RtrAppController.SHORTCUT_RESUME_TRIP_ID)
                    flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP
                }
                shortcuts.add(
                    ShortcutInfo.Builder(appContext, RtrAppController.SHORTCUT_RESUME_TRIP_ID)
                        .setShortLabel("Resume trip")
                        .setLongLabel("Resume active pinned trip")
                        .setIcon(Icon.createWithResource(appContext, R.mipmap.ic_launcher))
                        .setIntent(resumeIntent)
                        .setRank(0)
                        .build()
                )
            }
            for (corr in corridors) {
                if (shortcuts.size >= maxSlots) break
                val corrIntent = Intent(appContext, MainActivity::class.java).apply {
                    action = Intent.ACTION_VIEW
                    putExtra(MainActivity.EXTRA_CORRIDOR_ID, corr.id)
                    flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP
                }
                shortcuts.add(
                    ShortcutInfo.Builder(appContext, corr.id)
                        .setShortLabel(corr.label.take(25).ifBlank { "Commute" })
                        .setLongLabel("${corr.fromName} → ${corr.toName}".take(60))
                        .setIcon(Icon.createWithResource(appContext, R.mipmap.ic_launcher))
                        .setIntent(corrIntent)
                        .setRank(shortcuts.size)
                        .build()
                )
            }
            sm.dynamicShortcuts = shortcuts
        } catch (_: Throwable) {
        }
    }

    override suspend fun fetchFreshLocationFixes(count: Int, timeoutMs: Long): List<LocationFix> {
        if (count <= 0 || !locationProvider.isLocationEnabled()) return emptyList()
        val collected = ArrayList<LocationFix>(count)
        val seenTimestamps = HashSet<Long>(count)
        withTimeoutOrNull(timeoutMs) {
            locationProvider.observeFixes(
                LocationRequestConfig(
                    intervalMs = 1_000L,
                    priority = LocationPriority.HIGH_ACCURACY,
                    waitForAccurate = false,
                    maxUpdateAgeMs = 15_000L,
                )
            ).firstOrNull { fix ->
                if (fix.timestampMs > 0L && seenTimestamps.add(fix.timestampMs)) {
                    collected.add(fix)
                }
                collected.size >= count
            }
        }
        return collected
    }
}

class RtrApplication : Application() {
    lateinit var container: AndroidAppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        if (BuildConfig.DEBUG) {
            StrictMode.setThreadPolicy(
                StrictMode.ThreadPolicy.Builder()
                    .detectNetwork()
                    .detectCustomSlowCalls()
                    .penaltyLog()
                    .build()
            )
            StrictMode.setVmPolicy(
                StrictMode.VmPolicy.Builder()
                    .detectLeakedClosableObjects()
                    .detectActivityLeaks()
                    .penaltyLog()
                    .build()
            )
        }
        container = AndroidAppContainer(this, BuildConfig.DEBUG)
    }
}
