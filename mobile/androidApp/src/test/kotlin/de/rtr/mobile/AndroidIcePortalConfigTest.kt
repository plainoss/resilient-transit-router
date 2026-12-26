package de.rtr.mobile

import de.rtr.mobile.network.ICE_PORTAL_STATUS_URL
import de.rtr.mobile.network.ICE_PORTAL_TRIP_URL
import java.io.File
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class AndroidIcePortalConfigTest {

    private fun findMobileFile(relativePath: String): File {
        val candidates = listOf(
            File(relativePath),
            File("androidApp/$relativePath"),
            File("mobile/androidApp/$relativePath"),
        )
        return candidates.firstOrNull { it.exists() }
            ?: error("Could not locate $relativePath from ${File(".").absolutePath}")
    }

    @Test
    fun manifestDoesNotAddBackgroundLocationOrWifiScanPermissions() {
        val manifest = findMobileFile("src/main/AndroidManifest.xml").readText()
        assertTrue(manifest.contains("android.permission.INTERNET"))
        assertTrue(manifest.contains("android.permission.ACCESS_NETWORK_STATE"))
        assertFalse(manifest.contains("ACCESS_BACKGROUND_LOCATION"))
        assertFalse(manifest.contains("ACCESS_WIFI_STATE"))
        assertFalse(manifest.contains("CHANGE_WIFI_STATE"))
        assertFalse(manifest.contains("NEARBY_WIFI_DEVICES"))
    }

    @Test
    fun icePortalEndpointsAndNetworkSecurityConfigRequireHttps() {
        assertTrue(ICE_PORTAL_STATUS_URL.startsWith("https://iceportal.de/"))
        assertTrue(ICE_PORTAL_TRIP_URL.startsWith("https://iceportal.de/"))

        val netSecConfig = findMobileFile("src/main/res/xml/network_security_config.xml").readText()
        assertTrue(netSecConfig.contains("""cleartextTrafficPermitted="false""""))
    }
}
