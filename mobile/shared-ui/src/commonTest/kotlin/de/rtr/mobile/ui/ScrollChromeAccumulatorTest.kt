package de.rtr.mobile.ui

import de.rtr.mobile.ui.theme.ScrollChromeAccumulator
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ScrollChromeAccumulatorTest {
    @Test
    fun hidesAfterDownwardThresholdAndRevealsOnUpwardThreshold() {
        val acc = ScrollChromeAccumulator(hideThresholdPx = 100f, showThresholdPx = 50f)
        assertTrue(acc.visible)

        // Small jitter downward does not hide.
        assertTrue(acc.onPostScroll(consumedY = -40f))
        assertTrue(acc.onPostScroll(consumedY = -50f))
        // Crossing threshold hides.
        assertFalse(acc.onPostScroll(consumedY = -20f))

        // Small jitter upward does not reveal immediately.
        assertFalse(acc.onPostScroll(consumedY = 20f))
        // Crossing show threshold reveals.
        assertTrue(acc.onPostScroll(consumedY = 35f))
    }

    @Test
    fun directionFlipResetsAccumulatedDelta() {
        val acc = ScrollChromeAccumulator(hideThresholdPx = 100f, showThresholdPx = 50f)
        assertTrue(acc.onPostScroll(consumedY = -80f))
        assertTrue(acc.onPostScroll(consumedY = 10f))
        // Needs a fresh full threshold downward after flipping direction.
        assertTrue(acc.onPostScroll(consumedY = -80f))
        assertFalse(acc.onPostScroll(consumedY = -25f))
    }

    @Test
    fun ignoresOverscrollAndShortListsAndRevealsAtTop() {
        val acc = ScrollChromeAccumulator(hideThresholdPx = 100f, showThresholdPx = 50f)
        // Non-scrollable list (consumed = 0, negative available) stays visible.
        assertTrue(acc.onPostScroll(consumedY = 0f, availableY = -60f))

        // Hide chrome.
        assertFalse(acc.onPostScroll(consumedY = -120f))
        // Bottom overscroll (consumed = 0, available < 0) keeps chrome hidden.
        assertFalse(acc.onPostScroll(consumedY = 0f, availableY = -40f))
        // Pull down at top (consumed = 0, available > 0) reveals chrome immediately.
        assertTrue(acc.onPostScroll(consumedY = 0f, availableY = 10f))
    }

    @Test
    fun showResetsStateExplicitly() {
        val acc = ScrollChromeAccumulator(hideThresholdPx = 100f, showThresholdPx = 50f)
        assertFalse(acc.onPostScroll(consumedY = -120f))
        acc.show()
        assertTrue(acc.visible)
        assertTrue(acc.onPostScroll(consumedY = -50f))
    }
}
