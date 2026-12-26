package de.rtr.mobile.network

import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class AndroidWifiSelectionTest {

    @Test
    fun selectsNonVpnWifiWithInternetEvenWithoutValidatedCapability() {
        assertTrue(isCandidateWifiCapabilities(hasWifi = true, hasInternet = true, hasVpn = false))
    }

    @Test
    fun rejectsVpnCellularAndNonInternetNetworks() {
        assertFalse(isCandidateWifiCapabilities(hasWifi = true, hasInternet = true, hasVpn = true))
        assertFalse(isCandidateWifiCapabilities(hasWifi = false, hasInternet = true, hasVpn = false))
        assertFalse(isCandidateWifiCapabilities(hasWifi = true, hasInternet = false, hasVpn = false))
    }
}
