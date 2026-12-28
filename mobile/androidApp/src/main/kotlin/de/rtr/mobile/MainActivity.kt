package de.rtr.mobile

import android.Manifest
import android.content.Intent
import android.content.res.Configuration
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.HapticFeedbackConstants
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.lifecycleScope
import de.rtr.mobile.data.ThemePreference
import de.rtr.mobile.ui.RtrRootApp
import de.rtr.mobile.ui.state.LocationPermissionStatus
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrRoute
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity(), AndroidPlatformServices.PermissionRequester {

    companion object {
        const val EXTRA_CORRIDOR_ID = "de.rtr.mobile.EXTRA_CORRIDOR_ID"
        private const val KEY_SAVED_TAB = "rtr_saved_tab"
        private const val KEY_SAVED_DEP_ID = "rtr_saved_dep_id"
        private const val KEY_SAVED_TRIP_ID = "rtr_saved_trip_id"

        internal fun shouldDispatchShortcutOnCreate(hasSavedInstanceState: Boolean): Boolean =
            !hasSavedInstanceState
    }

    private var pendingLocationDeferred: CompletableDeferred<LocationPermissionStatus>? = null
    private var pendingNotifDeferred: CompletableDeferred<Boolean>? = null
    private var wentToBackground: Boolean = false

    private val locationPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { _ ->
        val platform = (application as RtrApplication).container.platformServices
        pendingLocationDeferred?.complete(platform.hasLocationPermission())
        pendingLocationDeferred = null
    }

    private val notifPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        pendingNotifDeferred?.complete(granted)
        pendingNotifDeferred = null
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        installSplashScreen()
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)

        val container = (application as RtrApplication).container
        val controller = container.controller
        container.platformServices.activityRequester = this

        if (savedInstanceState != null) {
            val tabName = savedInstanceState.getString(KEY_SAVED_TAB)
            val depId = savedInstanceState.getString(KEY_SAVED_DEP_ID)
            val tripId = savedInstanceState.getString(KEY_SAVED_TRIP_ID)
            controller.restoreNavRoute(depId, tripId, tabName)
        }
        if (shouldDispatchShortcutOnCreate(hasSavedInstanceState = savedInstanceState != null)) {
            handleShortcutIntent(intent, controller)
        }

        val backCallback = object : OnBackPressedCallback(false) {
            override fun handleOnBackPressed() {
                if (!controller.navigateBack()) {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        }
        onBackPressedDispatcher.addCallback(this, backCallback)

        lifecycleScope.launch {
            controller.state.collectLatest { st ->
                backCallback.isEnabled = st.backStack.size > 1 || st.modeB.visible || st.recovery.visible || st.currentTab.name != "PLANNER"
                val sysDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
                val useDark = when (st.prefs.theme) {
                    ThemePreference.SYSTEM -> sysDark
                    ThemePreference.LIGHT -> false
                    ThemePreference.DARK -> true
                }
                val insetsController = WindowInsetsControllerCompat(window, window.decorView)
                insetsController.isAppearanceLightStatusBars = !useDark
                insetsController.isAppearanceLightNavigationBars = !useDark
            }
        }

        val animScale = runCatching {
            Settings.Global.getFloat(contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f)
        }.getOrDefault(1f)
        val reducedMotion = animScale == 0f

        setContent {
            RtrRootApp(
                controller = controller,
                reducedMotion = reducedMotion,
            )
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val controller = (application as RtrApplication).container.controller
        handleShortcutIntent(intent, controller)
    }

    private fun handleShortcutIntent(intent: Intent?, controller: RtrAppController) {
        val extraId = intent?.getStringExtra(EXTRA_CORRIDOR_ID)?.takeIf { it.isNotBlank() }
        val uriId = intent?.data?.takeIf { it.scheme == "rtr" && it.host == "corridor" }
            ?.getQueryParameter("id")?.takeIf { it.isNotBlank() }
        val targetId = extraId ?: uriId ?: return
        intent?.removeExtra(EXTRA_CORRIDOR_ID)
        if (intent?.data?.scheme == "rtr" && intent.data?.host == "corridor") {
            intent.data = null
        }
        controller.openCorridorById(targetId)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        val st = (application as RtrApplication).container.controller.state.value
        outState.putString(KEY_SAVED_TAB, st.currentTab.name)
        when (val active = st.activeRoute) {
            is RtrRoute.ConnectionDetail -> {
                outState.putString(KEY_SAVED_DEP_ID, active.depId)
            }
            is RtrRoute.TripTrajectory -> {
                if (active.depId != null) outState.putString(KEY_SAVED_DEP_ID, active.depId)
                outState.putString(KEY_SAVED_TRIP_ID, active.tripId)
            }
            is RtrRoute.Tab -> Unit
        }
    }

    override fun onStart() {
        super.onStart()
        if (wentToBackground) {
            wentToBackground = false
            (application as RtrApplication).container.controller.onAppForegrounded()
        }
    }

    override fun onStop() {
        wentToBackground = true
        super.onStop()
    }

    override fun onDestroy() {
        val container = (application as RtrApplication).container
        if (container.platformServices.activityRequester === this) {
            container.platformServices.activityRequester = null
        }
        super.onDestroy()
    }

    override suspend fun requestLocation(requireFine: Boolean): LocationPermissionStatus {
        pendingLocationDeferred?.cancel()
        val deferred = CompletableDeferred<LocationPermissionStatus>()
        pendingLocationDeferred = deferred
        val perms = if (requireFine) {
            arrayOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)
        } else {
            arrayOf(Manifest.permission.ACCESS_COARSE_LOCATION, Manifest.permission.ACCESS_FINE_LOCATION)
        }
        locationPermissionLauncher.launch(perms)
        return deferred.await()
    }

    override suspend fun requestNotifications(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return true
        pendingNotifDeferred?.cancel()
        val deferred = CompletableDeferred<Boolean>()
        pendingNotifDeferred = deferred
        notifPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        return deferred.await()
    }

    override fun triggerHaptic() {
        window?.decorView?.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
    }
}
