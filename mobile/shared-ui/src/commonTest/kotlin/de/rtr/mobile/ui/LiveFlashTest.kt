package de.rtr.mobile.ui

import de.rtr.mobile.ui.components.LiveFlashState
import de.rtr.mobile.ui.components.RT_FLASH_MS
import de.rtr.mobile.ui.components.advanceLiveFlashState
import de.rtr.mobile.ui.components.computeLiveFlashDiff
import de.rtr.mobile.ui.components.snapshotActiveFlashTokens
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class LiveFlashTest {
    @Test
    fun seedsSilentlyWithoutFlashingOnMountOrNewKeys() {
        val (changed, nextMap) = computeLiveFlashDiff(
            prevValues = emptyMap(),
            nextValues = mapOf("dep" to "10:00", "arr" to "11:00"),
        )
        assertTrue(changed.isEmpty())
        assertEquals(mapOf("dep" to "10:00", "arr" to "11:00"), nextMap)

        // Adding a new key (e.g., expanded section) must also seed silently without flashing.
        val (changed2, _) = computeLiveFlashDiff(
            prevValues = nextMap,
            nextValues = mapOf("dep" to "10:00", "arr" to "11:00", "stop:1" to "10:15"),
        )
        assertTrue(changed2.isEmpty())

        // Changing an existing key flashes only that key.
        val (changed3, _) = computeLiveFlashDiff(
            prevValues = mapOf("dep" to "10:00", "arr" to "11:00", "stop:1" to "10:15"),
            nextValues = mapOf("dep" to "10:00", "arr" to "11:05", "stop:1" to "10:15"),
        )
        assertEquals(listOf("arr"), changed3)
    }

    @Test
    fun advanceIncrementsMonotonicTokensExpiresAndResetsCleanly() {
        val state = LiveFlashState(
            resetKey = "dep-1",
            prevValues = mapOf("dbDep" to "0", "ok" to "88%"),
        )

        val r1 = advanceLiveFlashState(
            state = state,
            resetKey = "dep-1",
            nextValues = mapOf("dbDep" to "4", "ok" to "88%"),
            nowMs = 1_000L,
            durationMs = RT_FLASH_MS,
        )
        assertTrue(r1.activeChanged)
        assertEquals(RT_FLASH_MS, r1.nextExpireInMs)
        val t1 = snapshotActiveFlashTokens(state.active)["dbDep"]
        assertEquals(1, t1)
        assertNull(snapshotActiveFlashTokens(state.active)["ok"])

        // Repeated change within window increments token so animation replays cleanly.
        val r2 = advanceLiveFlashState(
            state = state,
            resetKey = "dep-1",
            nextValues = mapOf("dbDep" to "7", "ok" to "88%"),
            nowMs = 1_500L,
            durationMs = RT_FLASH_MS,
        )
        assertTrue(r2.activeChanged)
        val t2 = snapshotActiveFlashTokens(state.active)["dbDep"]
        assertEquals(2, t2)

        // No change keeps active flash untouched until expiry.
        val r3 = advanceLiveFlashState(
            state = state,
            resetKey = "dep-1",
            nextValues = mapOf("dbDep" to "7", "ok" to "88%"),
            nowMs = 1_800L,
            durationMs = RT_FLASH_MS,
        )
        assertFalse(r3.activeChanged)

        // Switching resetKey clears active flashes and seeds new values silently.
        val r4 = advanceLiveFlashState(
            state = state,
            resetKey = "dep-2",
            nextValues = mapOf("dbDep" to "0", "ok" to "95%"),
            nowMs = 2_000L,
            durationMs = RT_FLASH_MS,
        )
        assertTrue(r4.activeChanged)
        assertTrue(state.active.isEmpty())
        assertNull(r4.nextExpireInMs)
    }

    @Test
    fun prunesExpiredAndRemovedKeys() {
        val state = LiveFlashState(
            resetKey = "dep-1",
            prevValues = mapOf("a" to "1", "b" to "2"),
        )
        advanceLiveFlashState(state, "dep-1", mapOf("a" to "2", "b" to "3"), nowMs = 0L, durationMs = 1_000L)
        assertEquals(setOf("a", "b"), state.active.keys)

        // Removing key "b" before expiry prunes it immediately.
        val rRemoved = advanceLiveFlashState(state, "dep-1", mapOf("a" to "2"), nowMs = 500L, durationMs = 1_000L)
        assertTrue(rRemoved.activeChanged)
        assertEquals(setOf("a"), state.active.keys)
        assertEquals(500L, rRemoved.nextExpireInMs)

        // Past expiry prunes "a".
        val rExpired = advanceLiveFlashState(state, "dep-1", mapOf("a" to "2"), nowMs = 1_000L, durationMs = 1_000L)
        assertTrue(rExpired.activeChanged)
        assertTrue(state.active.isEmpty())
        assertNull(rExpired.nextExpireInMs)
    }
}
