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
