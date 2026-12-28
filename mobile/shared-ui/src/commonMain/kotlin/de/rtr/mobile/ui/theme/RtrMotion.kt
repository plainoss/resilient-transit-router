package de.rtr.mobile.ui.theme

import androidx.compose.animation.core.FiniteAnimationSpec
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.runtime.Composable
import androidx.compose.runtime.staticCompositionLocalOf

val LocalReducedMotion = staticCompositionLocalOf { false }

@Composable
fun <T> rtrSpring(
    dampingRatio: Float = 0.82f,
    stiffness: Float = Spring.StiffnessMediumLow,
): FiniteAnimationSpec<T> {
    return if (LocalReducedMotion.current) {
        snap()
    } else {
        spring(dampingRatio = dampingRatio, stiffness = stiffness)
    }
}

@Composable
fun <T> rtrSnapSpring(): FiniteAnimationSpec<T> {
    return if (LocalReducedMotion.current) {
        snap()
    } else {
        spring(dampingRatio = 0.72f, stiffness = Spring.StiffnessMedium)
    }
}

@Composable
fun <T> rtrTween(durationMillis: Int = 180): FiniteAnimationSpec<T> {
    return if (LocalReducedMotion.current) {
        snap()
    } else {
        tween(durationMillis = durationMillis)
    }
}

/**
 * Tracks directional scroll deltas with hysteresis so top/bottom navigation chrome
 * hides on deliberate downward scroll, reveals quickly on upward scroll or at top,
 * and avoids flickering on micro-jitter, overscroll, or non-scrollable lists.
 */
class ScrollChromeAccumulator(
    private val hideThresholdPx: Float,
    private val showThresholdPx: Float,
) {
    var visible: Boolean = true
        private set
    private var accumulatedDelta: Float = 0f

    fun show() {
        visible = true
        accumulatedDelta = 0f
    }

    /**
     * Processes a Compose nested post-scroll event.
     * Sign convention: [consumedY] < 0 scrolls down (finger up), [consumedY] > 0 scrolls up (finger down).
     */
    fun onPostScroll(consumedY: Float, availableY: Float = 0f): Boolean {
        if (!visible && availableY > 0f && consumedY >= 0f) {
            show()
            return true
        }
        if (consumedY == 0f) return visible

        if (consumedY < 0f) {
            if (accumulatedDelta > 0f) accumulatedDelta = 0f
            accumulatedDelta += consumedY
            if (visible && accumulatedDelta <= -hideThresholdPx) {
                visible = false
                accumulatedDelta = 0f
            }
        } else {
            if (accumulatedDelta < 0f) accumulatedDelta = 0f
            accumulatedDelta += consumedY
            if (!visible && accumulatedDelta >= showThresholdPx) {
                visible = true
                accumulatedDelta = 0f
            }
        }
        return visible
    }
}
