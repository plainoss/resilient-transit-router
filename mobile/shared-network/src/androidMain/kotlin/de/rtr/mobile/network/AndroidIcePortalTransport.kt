package de.rtr.mobile.network

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.IcePortalProbeErrorKind
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Callback
import okhttp3.Dns
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.IOException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import java.util.concurrent.TimeUnit
import javax.net.ssl.SSLException
import kotlin.coroutines.resume

internal fun isCandidateWifiCapabilities(
    hasWifi: Boolean,
    hasInternet: Boolean,
    hasVpn: Boolean,
): Boolean = hasWifi && hasInternet && !hasVpn

class AndroidWifiIcePortalTransport(
    private val appContext: Context,
    private val timeoutMs: Long = ICE_PORTAL_TIMEOUT_MS,
) : IcePortalTransport {

    private val baseClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(timeoutMs, TimeUnit.MILLISECONDS)
            .readTimeout(timeoutMs, TimeUnit.MILLISECONDS)
            .writeTimeout(timeoutMs, TimeUnit.MILLISECONDS)
            .callTimeout(timeoutMs + 500L, TimeUnit.MILLISECONDS)
            .followRedirects(false)
            .followSslRedirects(false)
            .build()
    }

    private val clientLock = Any()
    private var cachedNetworkHandle: Long? = null
    private var cachedBoundClient: OkHttpClient? = null

    private fun findWifiNetwork(): Network? {
        val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            ?: return null
        @Suppress("DEPRECATION")
        val networks = cm.allNetworks
        var unvalidatedFallback: Network? = null
        for (network in networks) {
            val caps = cm.getNetworkCapabilities(network) ?: continue
            val isCandidate = isCandidateWifiCapabilities(
                hasWifi = caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI),
                hasInternet = caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET),
                hasVpn = caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN),
            )
            if (!isCandidate) continue
            if (caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)) {
                return network
            }
            if (unvalidatedFallback == null) {
                unvalidatedFallback = network
            }
        }
        return unvalidatedFallback
    }

    private fun clientForNetwork(network: Network): OkHttpClient {
        val handle = network.networkHandle
        synchronized(clientLock) {
            val existing = cachedBoundClient
            if (existing != null && cachedNetworkHandle == handle) {
                return existing
            }
            val bound = baseClient.newBuilder()
                .socketFactory(network.socketFactory)
                .dns(Dns { hostname -> network.getAllByName(hostname).toList() })
                .build()
            cachedNetworkHandle = handle
            cachedBoundClient = bound
            return bound
        }
    }

    override fun isWifiNetworkAvailable(): Boolean = findWifiNetwork() != null

    override suspend fun getJson(url: String): IcePortalHttpOutcome = withContext(Dispatchers.IO) {
        val wifiNetwork = findWifiNetwork() ?: return@withContext IcePortalHttpOutcome.Failure(
            errorKind = IcePortalProbeErrorKind.NO_WIFI_NETWORK,
            latencyMs = 0L,
            wifiBound = false,
        )
        val client = clientForNetwork(wifiNetwork)
        val request = Request.Builder()
            .url(url)
            .get()
            .header("Cache-Control", "no-cache")
            .header("Accept", "application/json")
            .build()

        val startMs = BerlinClock.nowMs()
        try {
            suspendCancellableCoroutine { continuation ->
                val call = client.newCall(request)
                continuation.invokeOnCancellation { call.cancel() }
                call.enqueue(object : Callback {
                    override fun onFailure(call: Call, e: IOException) {
                        if (!continuation.isActive) return
                        val elapsedMs = (BerlinClock.nowMs() - startMs).coerceAtLeast(0L)
                        continuation.resume(
                            IcePortalHttpOutcome.Failure(
                                errorKind = mapIoException(e),
                                latencyMs = elapsedMs,
                                wifiBound = true,
                            ),
                        )
                    }

                    override fun onResponse(call: Call, response: Response) {
                        response.use { resp ->
                            if (!continuation.isActive) return
                            val elapsedMs = (BerlinClock.nowMs() - startMs).coerceAtLeast(0L)
                            if (!resp.isSuccessful) {
                                continuation.resume(
                                    IcePortalHttpOutcome.Failure(
                                        errorKind = IcePortalProbeErrorKind.HTTP_ERROR,
                                        httpStatus = resp.code,
                                        latencyMs = elapsedMs,
                                        wifiBound = true,
                                    ),
                                )
                            } else {
                                val body = try {
                                    resp.body.string()
                                } catch (ioe: IOException) {
                                    if (continuation.isActive) {
                                        continuation.resume(
                                            IcePortalHttpOutcome.Failure(
                                                errorKind = mapIoException(ioe),
                                                latencyMs = elapsedMs,
                                                wifiBound = true,
                                            ),
                                        )
                                    }
                                    return
                                }
                                if (continuation.isActive) {
                                    continuation.resume(
                                        IcePortalHttpOutcome.Success(
                                            body = body,
                                            latencyMs = elapsedMs,
                                            wifiBound = true,
                                        ),
                                    )
                                }
                            }
                        }
                    }
                })
            }
        } catch (e: CancellationException) {
            throw e
        }
    }

    private fun mapIoException(e: IOException): IcePortalProbeErrorKind {
        var cur: Throwable? = e
        var depth = 0
        while (cur != null && depth < 8) {
            when (cur) {
                is UnknownHostException -> return IcePortalProbeErrorKind.DNS_ERROR
                is SocketTimeoutException -> return IcePortalProbeErrorKind.TIMEOUT
                is SSLException -> return IcePortalProbeErrorKind.TLS_ERROR
            }
            cur = cur.cause
            depth++
        }
        return classifyIcePortalThrowable(e)
    }
}
