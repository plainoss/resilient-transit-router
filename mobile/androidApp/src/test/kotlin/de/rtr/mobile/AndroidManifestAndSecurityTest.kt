package de.rtr.mobile

import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.domain.TicketMode
import de.rtr.mobile.network.EndpointDefaults
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class AndroidSecurityAndServiceTest {
    @Test
    fun releaseEndpointValidationEnforcesHttps() {
        assertNotNull(EndpointDefaults.validateEndpoint("http://100.83.241.12:8084", isDebug = false))
        assertNull(EndpointDefaults.validateEndpoint("https://transit.example.de", isDebug = false))
        assertNull(EndpointDefaults.validateEndpoint("http://10.0.2.2:8084", isDebug = true))
        assertEquals(EndpointDefaults.DEBUG_TAILSCALE_URL, EndpointDefaults.defaultUrl(isDebug = true))
        assertEquals(EndpointDefaults.RELEASE_DEFAULT_URL, EndpointDefaults.defaultUrl(isDebug = false))
    }

    @Test
    fun serviceNotificationConstantsAndChannelsAreStable() {
        assertEquals("rtr_trip_tracking", TripTrackingForegroundService.CHANNEL_TRACKING)
        assertEquals("rtr_transfer_alerts", TripTrackingForegroundService.CHANNEL_ALERTS)
        assertTrue(TripTrackingForegroundService.ACTION_STOP_TRACKING.endsWith("STOP_TRACKING"))

        // Regression guards: FGS ACTION_UPDATE & Activity recreation shortcut dispatch
        assertFalse(TripTrackingForegroundService.canAcceptUpdateAction(hasPermission = true, isForegroundActive = false))
        assertFalse(TripTrackingForegroundService.canAcceptUpdateAction(hasPermission = false, isForegroundActive = true))
        assertTrue(TripTrackingForegroundService.canAcceptUpdateAction(hasPermission = true, isForegroundActive = true))

        assertFalse(MainActivity.shouldDispatchShortcutOnCreate(hasSavedInstanceState = true))
        assertTrue(MainActivity.shouldDispatchShortcutOnCreate(hasSavedInstanceState = false))
    }

    @Test
    fun shortcutExtraAndCorridorReverseAreSafe() {
        assertEquals("de.rtr.mobile.EXTRA_CORRIDOR_ID", MainActivity.EXTRA_CORRIDOR_ID)
        val c = SavedCorridor(
            id = "c1",
            label = "Home ↔ Work",
            fromName = "Mannheim Hbf",
            toName = "Stuttgart Hbf",
            mode = TicketMode.SPARPREIS,
        )
        val rev = c.reversed()
        assertEquals("Stuttgart Hbf", rev.fromName)
        assertEquals("Mannheim Hbf", rev.toName)
        assertEquals(TicketMode.SPARPREIS, rev.mode)
    }
}
