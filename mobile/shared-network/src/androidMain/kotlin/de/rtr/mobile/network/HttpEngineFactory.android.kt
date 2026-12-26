package de.rtr.mobile.network

import io.ktor.client.engine.HttpClientEngine
import io.ktor.client.engine.okhttp.OkHttp
import java.time.Duration
import java.util.concurrent.TimeUnit

actual fun createPlatformHttpEngine(): HttpClientEngine = OkHttp.create {
    config {
        callTimeout(Duration.ZERO)
        readTimeout(45_000L, TimeUnit.MILLISECONDS)
        connectTimeout(10_000L, TimeUnit.MILLISECONDS)
    }
}
