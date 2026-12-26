package de.rtr.mobile.network

import de.rtr.mobile.domain.IcePortalProbeErrorKind

object NoOpIcePortalTransport : IcePortalTransport {
    override fun isWifiNetworkAvailable(): Boolean = false

    override suspend fun getJson(url: String): IcePortalHttpOutcome =
        IcePortalHttpOutcome.Failure(
            errorKind = IcePortalProbeErrorKind.NO_WIFI_NETWORK,
            latencyMs = 0L,
            wifiBound = false,
        )
}
