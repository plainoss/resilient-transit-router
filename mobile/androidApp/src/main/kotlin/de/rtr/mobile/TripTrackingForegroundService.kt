package de.rtr.mobile

import android.Manifest
import android.app.ForegroundServiceStartNotAllowedException
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import de.rtr.mobile.location.TransferRiskAlert

class TripTrackingForegroundService : Service() {

    companion object {
        const val CHANNEL_TRACKING = "rtr_trip_tracking"
        const val CHANNEL_ALERTS = "rtr_transfer_alerts"
        const val NOTIFICATION_ID_TRACKING = 4101
        const val NOTIFICATION_ID_ALERT = 4102

        const val ACTION_START = "de.rtr.mobile.action.START_TRACKING"
        const val ACTION_UPDATE = "de.rtr.mobile.action.UPDATE_TRACKING"
        const val ACTION_STOP_TRACKING = "de.rtr.mobile.action.STOP_TRACKING"

        const val EXTRA_ROUTE_TITLE = "extra_route_title"
        const val EXTRA_SUMMARY = "extra_summary"

        internal fun canAcceptUpdateAction(hasPermission: Boolean, isForegroundActive: Boolean): Boolean =
            hasPermission && isForegroundActive

        fun hasLocationPermission(context: Context): Boolean {
            val fine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
            val coarse = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
            return fine || coarse
        }

        fun ensureChannels(context: Context) {
            val nm = context.getSystemService(NotificationManager::class.java) ?: return
            if (nm.getNotificationChannel(CHANNEL_TRACKING) == null) {
                nm.createNotificationChannel(
                    NotificationChannel(
                        CHANNEL_TRACKING,
                        "Active Trip Tracking",
                        NotificationManager.IMPORTANCE_LOW,
                    ).apply {
                        description = "Ongoing progress and next-stop ETA while tracking a train"
                        setShowBadge(false)
                    }
                )
            }
            if (nm.getNotificationChannel(CHANNEL_ALERTS) == null) {
                nm.createNotificationChannel(
                    NotificationChannel(
                        CHANNEL_ALERTS,
                        "Transfer & Plan B Alerts",
                        NotificationManager.IMPORTANCE_HIGH,
                    ).apply {
                        description = "Proactive warnings when a transfer is at risk"
                    }
                )
            }
        }

        fun showTransferRiskNotification(context: Context, alert: TransferRiskAlert) {
            ensureChannels(context)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                val granted = ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.POST_NOTIFICATIONS,
                ) == PackageManager.PERMISSION_GRANTED
                if (!granted) return
            }
            val openIntent = Intent(context, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            }
            val openPi = PendingIntent.getActivity(
                context,
                10,
                openIntent,
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            )
            val text = buildString {
                append("Transfer at ${alert.stationName} likely missed.")
                if (!alert.fallbackSummary.isNullOrBlank()) {
                    append(" Plan B: ${alert.fallbackSummary}")
                }
            }
            val notification = NotificationCompat.Builder(context, CHANNEL_ALERTS)
                .setSmallIcon(android.R.drawable.ic_dialog_alert)
                .setContentTitle("Transfer at risk · ${alert.stationName}")
                .setContentText(text)
                .setStyle(NotificationCompat.BigTextStyle().bigText(text))
                .setPriority(NotificationCompat.PRIORITY_HIGH)
                .setAutoCancel(true)
                .setContentIntent(openPi)
                .build()
            context.getSystemService(NotificationManager::class.java)
                ?.notify(NOTIFICATION_ID_ALERT, notification)
        }
    }

    private var isForegroundActive: Boolean = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        isForegroundActive = false
        getSystemService(NotificationManager::class.java)?.cancel(NOTIFICATION_ID_TRACKING)
        super.onDestroy()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        ensureChannels(this)
        when (intent?.action) {
            ACTION_STOP_TRACKING -> {
                isForegroundActive = false
                (application as? RtrApplication)?.container?.controller?.stopTracking()
                stopForeground(STOP_FOREGROUND_REMOVE)
                getSystemService(NotificationManager::class.java)?.cancel(NOTIFICATION_ID_TRACKING)
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_START -> {
                if (!hasLocationPermission(this)) {
                    isForegroundActive = false
                    stopSelf()
                    return START_NOT_STICKY
                }
                val title = intent.getStringExtra(EXTRA_ROUTE_TITLE).orEmpty().ifBlank { "Resilient Rail Trip" }
                val summary = intent.getStringExtra(EXTRA_SUMMARY).orEmpty().ifBlank { "Tracking active" }
                val notification = buildOngoingNotification(title, summary)
                val started = startForegroundSafely(notification)
                isForegroundActive = started
                if (!started) {
                    stopSelf()
                    return START_NOT_STICKY
                }
            }
            ACTION_UPDATE -> {
                if (!canAcceptUpdateAction(hasLocationPermission(this), isForegroundActive)) {
                    stopSelf()
                    return START_NOT_STICKY
                }
                val title = intent.getStringExtra(EXTRA_ROUTE_TITLE).orEmpty().ifBlank { "Resilient Rail Trip" }
                val summary = intent.getStringExtra(EXTRA_SUMMARY).orEmpty().ifBlank { "Tracking active" }
                val notification = buildOngoingNotification(title, summary)
                getSystemService(NotificationManager::class.java)
                    ?.notify(NOTIFICATION_ID_TRACKING, notification)
            }
            else -> {
                if (!isForegroundActive) {
                    stopSelf()
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun startForegroundSafely(notification: Notification): Boolean {
        return try {
            val fgsType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION
            } else {
                0
            }
            ServiceCompat.startForeground(
                this,
                NOTIFICATION_ID_TRACKING,
                notification,
                fgsType,
            )
            true
        } catch (_: SecurityException) {
            false
        } catch (t: Throwable) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && t is ForegroundServiceStartNotAllowedException) {
                false
            } else {
                false
            }
        }
    }

    private fun buildOngoingNotification(title: String, summary: String): Notification {
        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val openPi = PendingIntent.getActivity(
            this,
            1,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val stopIntent = Intent(this, TripTrackingForegroundService::class.java).apply {
            action = ACTION_STOP_TRACKING
        }
        val stopPi = PendingIntent.getService(
            this,
            2,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        return NotificationCompat.Builder(this, CHANNEL_TRACKING)
            .setSmallIcon(android.R.drawable.ic_menu_mylocation)
            .setContentTitle(title)
            .setContentText(summary)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openPi)
            .addAction(0, "Stop tracking", stopPi)
            .build()
    }
}
