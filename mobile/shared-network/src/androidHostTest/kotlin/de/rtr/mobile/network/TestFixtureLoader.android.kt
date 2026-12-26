package de.rtr.mobile.network

actual fun readTestFixture(fileName: String): String {
    val stream = Thread.currentThread().contextClassLoader?.getResourceAsStream("fixtures/$fileName")
        ?: error("Missing fixture: fixtures/$fileName")
    return stream.bufferedReader().use { it.readText() }
}
