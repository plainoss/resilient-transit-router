package de.rtr.mobile.data

import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.BottlenecksResponse
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.domain.TripStops
import de.rtr.mobile.domain.TripTrajectoryResponse
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import okio.FileSystem
import okio.Path

@Serializable
data class CachedRouteSnapshot(
    val queryKey: String,
    val savedAtMs: Long,
    val bootId: String? = null,
    val etag: String? = null,
    val data: RouteApiResponse,
)

@Serializable
data class CachedTripSnapshot(
    val key: String,
    val tripId: String,
    val date: String,
    val fetchedAtMs: Long,
    val bootId: String? = null,
    val etag: String? = null,
    val tripDataHash: String? = null,
    val data: TripTrajectoryResponse,
)

@Serializable
data class CachedBottlenecksSnapshot(
    val savedAtMs: Long,
    val bootId: String? = null,
    val etag: String? = null,
    val data: BottlenecksResponse,
)

@Serializable
data class CachedStationSearchSnapshot(
    val normalizedQuery: String,
    val savedAtMs: Long,
    val bootId: String? = null,
    val items: List<StationSearchItem>,
)

@Serializable
private data class CacheMeta(
    val bootId: String? = null,
    val tripOrder: List<String> = emptyList(),
)

/**
 * Atomic file-backed JSON cache via Okio (`write` temp + `atomicMove`).
 * Never stores raw GPS coordinates.
 */
class OfflineSnapshotCache(
    private val baseDir: Path,
    private val fileSystem: FileSystem = FileSystem.SYSTEM,
    private val json: Json = UserPreferencesRepository.DataJson,
    private val maxTripEntries: Int = MAX_TRIP_CACHE_ENTRIES,
    private val maxStationQueries: Int = MAX_STATION_CACHE_ENTRIES,
) {
    companion object {
        const val MAX_TRIP_CACHE_ENTRIES = 50
        const val MAX_STATION_CACHE_ENTRIES = 25
        private const val META_FILE = "cache_meta.json"
        private const val ROUTE_FILE = "route_snapshot.json"
        private const val BOTTLENECKS_FILE = "bottlenecks_snapshot.json"
        private const val STATIONS_FILE = "stations_cache.json"
        private const val TRIPS_DIR = "trips"
    }

    private val mutex = Mutex()

    private fun metaPath(): Path = baseDir / META_FILE
    private fun routePath(): Path = baseDir / ROUTE_FILE
    private fun bottlenecksPath(): Path = baseDir / BOTTLENECKS_FILE
    private fun stationsPath(): Path = baseDir / STATIONS_FILE
    private fun tripsDir(): Path = baseDir / TRIPS_DIR

    private fun safeTripFileName(key: String): String {
        val sb = StringBuilder(key.length + 5)
        for (ch in key) {
            if (ch.isLetterOrDigit() || ch == '-' || ch == '_') sb.append(ch)
            else sb.append('_').append(ch.code.toString(16))
        }
        sb.append(".json")
        return sb.toString()
    }

    private fun tripPath(key: String): Path = tripsDir() / safeTripFileName(key)

    private fun atomicWriteText(target: Path, content: String) {
        val parent = target.parent ?: baseDir
        fileSystem.createDirectories(parent)
        val tmp = parent / "${target.name}.tmp"
        fileSystem.write(tmp) {
            writeUtf8(content)
        }
        fileSystem.atomicMove(tmp, target)
    }

    private fun readTextOrNull(path: Path): String? =
        if (fileSystem.exists(path)) {
            runCatching { fileSystem.read(path) { readUtf8() } }.getOrNull()
        } else null

    private inline fun <reified T> readJsonOrNull(path: Path): T? {
        val txt = readTextOrNull(path) ?: return null
        return runCatching { json.decodeFromString<T>(txt) }.getOrNull()
    }

    private fun readMeta(): CacheMeta =
        readJsonOrNull<CacheMeta>(metaPath()) ?: CacheMeta()

    private fun writeMeta(meta: CacheMeta) {
        atomicWriteText(metaPath(), json.encodeToString(meta))
    }

    /**
     * Updates the active server `boot_id`. When `boot_id` changes (server restart),
     * flushes cached ETags and boot-bound snapshots to avoid stale generation or ETag collisions.
     */
    suspend fun onBootIdChanged(bootId: String): Boolean = mutex.withLock {
        if (bootId.isBlank()) return@withLock false
        val meta = readMeta()
        if (meta.bootId != null && meta.bootId != bootId) {
            clearInternal()
            writeMeta(CacheMeta(bootId = bootId, tripOrder = emptyList()))
            return@withLock true
        }
        if (meta.bootId == null) {
            writeMeta(meta.copy(bootId = bootId))
        }
        false
    }

    suspend fun currentBootId(): String? = mutex.withLock {
        readMeta().bootId
    }

    suspend fun saveRouteSnapshot(
        queryKey: String,
        data: RouteApiResponse,
        etag: String? = null,
        bootId: String? = null,
        savedAtMs: Long = BerlinClock.nowMs(),
    ) = mutex.withLock {
        val effectiveBoot = bootId ?: readMeta().bootId
        val snap = CachedRouteSnapshot(
            queryKey = queryKey,
            savedAtMs = savedAtMs,
            bootId = effectiveBoot,
            etag = etag,
            data = data,
        )
        atomicWriteText(routePath(), json.encodeToString(snap))
    }

    suspend fun loadRouteSnapshot(): CachedRouteSnapshot? = mutex.withLock {
        readJsonOrNull<CachedRouteSnapshot>(routePath())
    }

    suspend fun saveTripSnapshot(
        tripId: String,
        date: String,
        data: TripTrajectoryResponse,
        etag: String? = null,
        bootId: String? = null,
        fetchedAtMs: Long = BerlinClock.nowMs(),
    ) = mutex.withLock {
        val key = TripStops.tripCacheKey(tripId, date)
        val meta = readMeta()
        val effectiveBoot = bootId ?: meta.bootId
        val snap = CachedTripSnapshot(
            key = key,
            tripId = tripId,
            date = date,
            fetchedAtMs = fetchedAtMs,
            bootId = effectiveBoot,
            etag = etag,
            tripDataHash = data.tripDataHash,
            data = data,
        )
        atomicWriteText(tripPath(key), json.encodeToString(snap))

        val order = meta.tripOrder.filterNot { it == key }.toMutableList()
        order.add(key)
        while (order.size > maxTripEntries) {
            val evicted = order.removeAt(0)
            try { fileSystem.delete(tripPath(evicted), mustExist = false) } catch (_: Throwable) {}
        }
        writeMeta(meta.copy(bootId = effectiveBoot, tripOrder = order))
    }

    suspend fun loadTripSnapshot(tripId: String, date: String): CachedTripSnapshot? = mutex.withLock {
        val key = TripStops.tripCacheKey(tripId, date)
        val snap = readJsonOrNull<CachedTripSnapshot>(tripPath(key)) ?: return@withLock null
        val meta = readMeta()
        if (key in meta.tripOrder && meta.tripOrder.lastOrNull() != key) {
            val updated = meta.tripOrder.filterNot { it == key } + key
            writeMeta(meta.copy(tripOrder = updated))
        }
        snap
    }

    suspend fun listCachedTripKeys(): List<String> = mutex.withLock {
        readMeta().tripOrder
    }

    suspend fun saveBottlenecksSnapshot(
        data: BottlenecksResponse,
        etag: String? = null,
        bootId: String? = null,
        savedAtMs: Long = BerlinClock.nowMs(),
    ) = mutex.withLock {
        val effectiveBoot = bootId ?: readMeta().bootId
        val snap = CachedBottlenecksSnapshot(
            savedAtMs = savedAtMs,
            bootId = effectiveBoot,
            etag = etag,
            data = data,
        )
        atomicWriteText(bottlenecksPath(), json.encodeToString(snap))
    }

    suspend fun loadBottlenecksSnapshot(): CachedBottlenecksSnapshot? = mutex.withLock {
        readJsonOrNull<CachedBottlenecksSnapshot>(bottlenecksPath())
    }

    suspend fun saveStationSearch(
        query: String,
        items: List<StationSearchItem>,
        bootId: String? = null,
        savedAtMs: Long = BerlinClock.nowMs(),
    ) = mutex.withLock {
        val norm = StationUtils.normalizeStationFold(query.trim())
        if (norm.isEmpty()) return@withLock
        val effectiveBoot = bootId ?: readMeta().bootId
        val existing = readJsonOrNull<List<CachedStationSearchSnapshot>>(stationsPath())
            ?.filterNot { it.normalizedQuery == norm }
            ?.toMutableList()
            ?: mutableListOf()
        existing.add(
            CachedStationSearchSnapshot(
                normalizedQuery = norm,
                savedAtMs = savedAtMs,
                bootId = effectiveBoot,
                items = items,
            )
        )
        while (existing.size > maxStationQueries) {
            existing.removeAt(0)
        }
        atomicWriteText(stationsPath(), json.encodeToString(existing))
    }

    suspend fun loadStationSearch(query: String): CachedStationSearchSnapshot? = mutex.withLock {
        val norm = StationUtils.normalizeStationFold(query.trim())
        if (norm.isEmpty()) return@withLock null
        val list = readJsonOrNull<List<CachedStationSearchSnapshot>>(stationsPath()) ?: return@withLock null
        list.lastOrNull { it.normalizedQuery == norm }
    }

    suspend fun clearAll() = mutex.withLock {
        clearInternal()
        writeMeta(CacheMeta(bootId = null, tripOrder = emptyList()))
    }

    private fun clearInternal() {
        try { fileSystem.delete(routePath(), mustExist = false) } catch (_: Throwable) {}
        try { fileSystem.delete(bottlenecksPath(), mustExist = false) } catch (_: Throwable) {}
        try { fileSystem.delete(stationsPath(), mustExist = false) } catch (_: Throwable) {}
        if (fileSystem.exists(tripsDir())) {
            try { fileSystem.deleteRecursively(tripsDir(), mustExist = false) } catch (_: Throwable) {}
        }
    }
}
