package de.rtr.mobile.data

import de.rtr.mobile.domain.BottleneckRow
import de.rtr.mobile.domain.BottlenecksResponse
import de.rtr.mobile.domain.RouteApiResponse
import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.domain.StationSearchItem
import de.rtr.mobile.domain.StylePreset
import de.rtr.mobile.domain.TicketMode
import de.rtr.mobile.domain.TripStopInfo
import de.rtr.mobile.domain.TripTrajectoryResponse
import de.rtr.mobile.domain.WalkPace
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import okio.Path.Companion.toPath
import okio.fakefilesystem.FakeFileSystem
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class SharedDataTest {
    @Test
    fun userPreferencesPersistsSettingsAndValidatesReleaseHttps() = runTest {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob())
        try {
            val ds = UserPreferencesRepository.createDataStore(
                fileSystem = fs,
                scope = scope,
                producePath = { "/rtr/prefs.preferences_pb".toPath() },
            )
            val debugRepo = UserPreferencesRepository(ds, isDebug = true)
            val initial = debugRepo.stateFlow.first()
            assertEquals(UserPreferencesRepository.DEBUG_DEFAULT_ENDPOINT, initial.endpointUrl)
            assertEquals(ThemePreference.SYSTEM, initial.theme)
            assertEquals(WalkPace.NORMAL, initial.defaultWalkPace)
            assertTrue(initial.showBoardingTips)

            assertNull(debugRepo.setEndpointUrl("http://10.0.2.2:8084/"))
            debugRepo.setTheme(ThemePreference.DARK)
            debugRepo.setDefaultWalkPace(WalkPace.RELAXED3)
            debugRepo.setShowBoardingTips(false)
            debugRepo.setHubWalk("e1:4030", 14, "Berlin Hbf")
            debugRepo.recordRecentSearch("Berlin Hbf", "Köln Hbf")
            debugRepo.setPinnedTrip(
                PinnedTripMetadata(
                    tripId = "dwye",
                    date = "2026-12-25",
                    depId = "it_1",
                    routeTitle = "ICE 1007",
                )
            )

            val updated = debugRepo.stateFlow.first()
            assertEquals("http://10.0.2.2:8084", updated.endpointUrl)
            assertEquals(ThemePreference.DARK, updated.theme)
            assertEquals(WalkPace.RELAXED3, updated.defaultWalkPace)
            assertFalse(updated.showBoardingTips)
            assertEquals(14, updated.hubWalks["e1:4030"]?.walkMin)
            assertEquals(1, updated.recentSearches.size)
            assertEquals("dwye", updated.pinnedTrip?.tripId)

            // Release repository rejects http:// endpoints inline and falls back to https://
            val releaseRepo = UserPreferencesRepository(ds, isDebug = false)
            assertNotNull(releaseRepo.setEndpointUrl("http://100.83.241.12:8084"))
            assertNull(releaseRepo.setEndpointUrl("https://rail.example.org"))
            assertEquals("https://rail.example.org", releaseRepo.stateFlow.first().endpointUrl)

            // Pinned trip metadata contains zero GPS coordinate fields
            val serializedPrefs = fs.read("/rtr/prefs.preferences_pb".toPath()) { readUtf8() }
            assertFalse("latitude" in serializedPrefs.lowercase())
        } finally {
            scope.cancel()
            fs.checkNoOpenFiles()
        }
    }

    @Test
    fun offlineSnapshotCacheAtomicWriteLru50AndBootIdInvalidation() = runTest {
        val fs = FakeFileSystem()
        try {
            val cache = OfflineSnapshotCache(
                baseDir = "/rtr/cache".toPath(),
                fileSystem = fs,
            )

            assertFalse(cache.onBootIdChanged("boot-1"))
            assertEquals("boot-1", cache.currentBootId())

            val routeResp = RouteApiResponse(
                originName = "Schifferstadt",
                destName = "Bondorf (b Herrenberg)",
                date = "2026-12-25",
            )
            cache.saveRouteSnapshot("k1", routeResp, etag = "W/\"r1\"", savedAtMs = 1000L)
            assertEquals("Schifferstadt", cache.loadRouteSnapshot()?.data?.originName)
            assertEquals("W/\"r1\"", cache.loadRouteSnapshot()?.etag)

            val bottlenecks = BottlenecksResponse(
                rows = listOf(BottleneckRow("e1:4030", "Berlin Hbf", 100, 4.2, 1.5, 0.3, 0.1, 0.01))
            )
            cache.saveBottlenecksSnapshot(bottlenecks, etag = "W/\"b1\"", savedAtMs = 1100L)
            assertEquals(1, cache.loadBottlenecksSnapshot()?.data?.rows?.size)

            cache.saveStationSearch(
                "Würzburg",
                listOf(StationSearchItem(id = "e1:wue", gtfsId = "wue", name = "Würzburg Hbf", dailyDepartures = 500)),
                savedAtMs = 1200L,
            )
            assertEquals("Würzburg Hbf", cache.loadStationSearch("wuerzburg")?.items?.firstOrNull()?.name)

            // Test LRU eviction at 50 entries: insert 55 trips, oldest 5 must be evicted
            for (i in 1..55) {
                val trip = TripTrajectoryResponse(
                    tripId = "trip-$i",
                    serviceDate = "2026-12-25",
                    routeShort = "ICE $i",
                    originName = "A",
                    terminusName = "B",
                    stops = listOf(TripStopInfo(0, "s1", "A", arrMin = 600, depMin = 600)),
                )
                cache.saveTripSnapshot("trip-$i", "2026-12-25", trip, etag = "W/\"t$i\"", fetchedAtMs = 2000L + i)
            }
            val keys = cache.listCachedTripKeys()
            assertEquals(50, keys.size)
            assertNull(cache.loadTripSnapshot("trip-1", "2026-12-25"))
            assertNull(cache.loadTripSnapshot("trip-5", "2026-12-25"))
            assertNotNull(cache.loadTripSnapshot("trip-6", "2026-12-25"))
            assertNotNull(cache.loadTripSnapshot("trip-55", "2026-12-25"))

            // Changing boot_id flushes stale ETags and boot-bound snapshots
            assertTrue(cache.onBootIdChanged("boot-2"))
            assertEquals("boot-2", cache.currentBootId())
            assertNull(cache.loadRouteSnapshot())
            assertNull(cache.loadBottlenecksSnapshot())
            assertNull(cache.loadTripSnapshot("trip-55", "2026-12-25"))
            assertEquals(0, cache.listCachedTripKeys().size)
        } finally {
            fs.checkNoOpenFiles()
        }
    }

    @Test
    fun savedCorridorsPersistedWithMax6CapAndDeleteReorder() = runTest {
        val fs = FakeFileSystem()
        val scope = CoroutineScope(SupervisorJob())
        try {
            val ds = UserPreferencesRepository.createDataStore(
                fileSystem = fs,
                scope = scope,
                producePath = { "/rtr/corridors.preferences_pb".toPath() },
            )
            val repo = UserPreferencesRepository(ds, isDebug = true)

            for (i in 1..8) {
                repo.upsertSavedCorridor(
                    SavedCorridor(
                        id = "c_$i",
                        label = "Commute $i",
                        fromName = "Station A$i",
                        toName = "Station B$i",
                        mode = if (i % 2 == 0) TicketMode.SPARPREIS else TicketMode.FLEX,
                        walkPace = WalkPace.RELAXED3,
                        preset = StylePreset.BALANCED,
                        maxTransfers = 1,
                    )
                )
            }
            val list = repo.stateFlow.first().savedCorridors
            assertEquals(6, list.size)
            assertEquals("c_8", list.first().id)
            assertEquals("c_3", list.last().id)

            repo.reorderSavedCorridors(listOf("c_3", "c_8"))
            assertEquals(listOf("c_3", "c_8"), repo.stateFlow.first().savedCorridors.take(2).map { it.id })

            repo.deleteSavedCorridor("c_8")
            assertEquals(5, repo.stateFlow.first().savedCorridors.size)
            assertFalse(repo.stateFlow.first().savedCorridors.any { it.id == "c_8" })
        } finally {
            scope.cancel()
            fs.checkNoOpenFiles()
        }
    }
}
