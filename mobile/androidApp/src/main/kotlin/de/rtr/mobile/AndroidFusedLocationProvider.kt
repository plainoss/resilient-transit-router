package de.rtr.mobile

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationManager
import android.os.Build
import android.os.Looper
import androidx.core.content.ContextCompat
import androidx.core.location.LocationManagerCompat
import com.google.android.gms.location.CurrentLocationRequest
import com.google.android.gms.location.FusedLocationProviderClient
import com.google.android.gms.location.Granularity
import com.google.android.gms.location.LocationCallback
import com.google.android.gms.location.LocationRequest
import com.google.android.gms.location.LocationResult
import com.google.android.gms.location.LocationServices
import com.google.android.gms.location.Priority
import com.google.android.gms.tasks.CancellationTokenSource
import de.rtr.mobile.location.LocationFix
import de.rtr.mobile.location.LocationPriority
import de.rtr.mobile.location.LocationProvider
import de.rtr.mobile.location.LocationRequestConfig
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

class AndroidFusedLocationProvider(
    private val context: Context,
) : LocationProvider {

    private val client: FusedLocationProviderClient by lazy {
        LocationServices.getFusedLocationProviderClient(context.applicationContext)
    }

    private fun hasAnyLocationPermission(): Boolean {
        val fine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        val coarse = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        return fine || coarse
    }

    private fun Location.toDomainFix(): LocationFix {
        val mockFlag = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            isMock
        } else {
            @Suppress("DEPRECATION")
            isFromMockProvider
        }
        return LocationFix(
            lat = latitude,
            lon = longitude,
            accuracyM = if (hasAccuracy()) accuracy.toDouble() else 50.0,
            speedMps = if (hasSpeed()) speed.toDouble() else null,
            bearingDeg = if (hasBearing()) bearing.toDouble() else null,
            timestampMs = time,
            isMock = mockFlag,
        )
    }

    override fun isLocationEnabled(): Boolean = runCatching {
        val lm = context.getSystemService(Context.LOCATION_SERVICE) as? LocationManager
            ?: return@runCatching true
        LocationManagerCompat.isLocationEnabled(lm)
    }.getOrDefault(true)

    @SuppressLint("MissingPermission")
    override fun observeFixes(config: LocationRequestConfig): Flow<LocationFix> = callbackFlow {
        if (!hasAnyLocationPermission() || !isLocationEnabled()) {
            close()
            return@callbackFlow
        }
        val priority = when (config.priority) {
            LocationPriority.HIGH_ACCURACY -> Priority.PRIORITY_HIGH_ACCURACY
            LocationPriority.BALANCED_POWER -> Priority.PRIORITY_BALANCED_POWER_ACCURACY
        }
        val req = LocationRequest.Builder(priority, config.intervalMs)
            .setMinUpdateIntervalMillis((config.intervalMs / 2L).coerceAtLeast(500L))
            .setMaxUpdateAgeMillis(config.maxUpdateAgeMs.coerceAtLeast(0L))
            .setGranularity(Granularity.GRANULARITY_PERMISSION_LEVEL)
            .setWaitForAccurateLocation(config.waitForAccurate)
            .build()

        val callback = object : LocationCallback() {
            override fun onLocationResult(result: LocationResult) {
                for (loc in result.locations) {
                    trySend(loc.toDomainFix())
                }
            }
        }
        try {
            client.requestLocationUpdates(req, callback, Looper.getMainLooper())
        } catch (_: SecurityException) {
            close()
            return@callbackFlow
        }
        awaitClose {
            client.removeLocationUpdates(callback)
        }
    }

    @SuppressLint("MissingPermission")
    override suspend fun getCurrentFix(
        maxAgeMs: Long,
        timeoutMs: Long,
        allowMock: Boolean,
    ): LocationFix? {
        if (!hasAnyLocationPermission() || !isLocationEnabled()) return null
        val cts = CancellationTokenSource()
        val req = CurrentLocationRequest.Builder()
            .setPriority(Priority.PRIORITY_HIGH_ACCURACY)
            .setGranularity(Granularity.GRANULARITY_PERMISSION_LEVEL)
            .setMaxUpdateAgeMillis(maxAgeMs.coerceAtLeast(0L))
            .setDurationMillis(timeoutMs.coerceAtLeast(1_000L))
            .build()
        return suspendCancellableCoroutine { cont ->
            cont.invokeOnCancellation { cts.cancel() }
            try {
                client.getCurrentLocation(req, cts.token)
                    .addOnSuccessListener { loc ->
                        if (!cont.isActive) return@addOnSuccessListener
                        val fix = loc?.toDomainFix()
                        if (fix != null && (allowMock || !fix.isMock)) {
                            cont.resume(fix)
                        } else {
                            cont.resume(null)
                        }
                    }
                    .addOnFailureListener {
                        if (cont.isActive) cont.resume(null)
                    }
                    .addOnCanceledListener {
                        if (cont.isActive) cont.resume(null)
                    }
            } catch (_: SecurityException) {
                if (cont.isActive) cont.resume(null)
            }
        }
    }

    @SuppressLint("MissingPermission")
    override suspend fun getLastKnownFix(allowMock: Boolean): LocationFix? {
        if (!hasAnyLocationPermission() || !isLocationEnabled()) return null
        return suspendCancellableCoroutine { cont ->
            try {
                client.lastLocation
                    .addOnSuccessListener { loc ->
                        if (!cont.isActive) return@addOnSuccessListener
                        val fix = loc?.toDomainFix()
                        if (fix != null && (allowMock || !fix.isMock)) {
                            cont.resume(fix)
                        } else {
                            cont.resume(null)
                        }
                    }
                    .addOnFailureListener {
                        if (cont.isActive) cont.resume(null)
                    }
                    .addOnCanceledListener {
                        if (cont.isActive) cont.resume(null)
                    }
            } catch (_: SecurityException) {
                if (cont.isActive) cont.resume(null)
            }
        }
    }
}
