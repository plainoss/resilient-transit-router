package de.rtr.mobile.ui.components

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.ui.theme.LocalReducedMotion
import kotlinx.coroutines.delay

const val RT_FLASH_MS: Long = 1_450L

private val EmphasizedDecelEasing = CubicBezierEasing(0.05f, 0.7f, 0.1f, 1.0f)

data class FlashEntry(
    val token: Int,
    val expiresAt: Long,
)

class LiveFlashState(
    var resetKey: String = "",
    var prevValues: Map<String, String> = emptyMap(),
    val active: MutableMap<String, FlashEntry> = LinkedHashMap(),
    var seq: Int = 0,
)

data class LiveFlashAdvanceResult(
    val activeChanged: Boolean,
    val nextExpireInMs: Long?,
)

/**
 * Computes which keys changed compared to [prevValues].
 * Keys absent from [prevValues] are seeded silently into the returned map and NEVER reported as changed
 * (preventing flashes on initial mount, entity switch, or newly revealed sections).
 */
fun computeLiveFlashDiff(
    prevValues: Map<String, String>,
    nextValues: Map<String, String>,
): Pair<List<String>, Map<String, String>> {
    val changed = ArrayList<String>()
    val nextMap = LinkedHashMap<String, String>(nextValues.size)
    for ((key, value) in nextValues) {
        nextMap[key] = value
        val prev = prevValues[key]
        if (prev != null && prev != value) {
            changed.add(key)
        }
    }
    return changed to nextMap
}

/**
 * Advances flash tracking state for a new snapshot.
 * Returns [LiveFlashAdvanceResult.activeChanged] = true whenever active tokens were added, updated, or pruned.
 */
fun advanceLiveFlashState(
    state: LiveFlashState,
    resetKey: String,
    nextValues: Map<String, String>,
    nowMs: Long,
    durationMs: Long = RT_FLASH_MS,
): LiveFlashAdvanceResult {
    var activeChanged = false

    if (state.resetKey != resetKey) {
        state.resetKey = resetKey
        state.prevValues = LinkedHashMap(nextValues)
        if (state.active.isNotEmpty()) {
            state.active.clear()
            activeChanged = true
        }
        return LiveFlashAdvanceResult(activeChanged = activeChanged, nextExpireInMs = null)
    }

    val iterator = state.active.entries.iterator()
    while (iterator.hasNext()) {
        val (k, entry) = iterator.next()
        if (entry.expiresAt <= nowMs || k !in nextValues) {
            iterator.remove()
            activeChanged = true
        }
    }

    val (changed, nextMap) = computeLiveFlashDiff(state.prevValues, nextValues)
    state.prevValues = nextMap

    if (changed.isNotEmpty()) {
        for (k in changed) {
            val nextToken = (state.active[k]?.token ?: state.seq) + 1
            state.seq = maxOf(state.seq, nextToken)
            state.active[k] = FlashEntry(token = nextToken, expiresAt = nowMs + durationMs)
        }
        activeChanged = true
    }

    var earliest: Long? = null
    for (entry in state.active.values) {
        if (earliest == null || entry.expiresAt < earliest) {
            earliest = entry.expiresAt
        }
    }
    val nextExpireInMs = earliest?.let { maxOf(0L, it - nowMs) }
    return LiveFlashAdvanceResult(activeChanged = activeChanged, nextExpireInMs = nextExpireInMs)
}

fun snapshotActiveFlashTokens(active: Map<String, FlashEntry>): Map<String, Int> {
    if (active.isEmpty()) return emptyMap()
    val out = LinkedHashMap<String, Int>(active.size)
    for ((k, v) in active) out[k] = v.token
    return out
}

/**
 * Tracks per-cell live value changes without flashing on initial mount,
 * entity changes ([resetKey]), or newly expanded sections.
 * Clears automatically after [RT_FLASH_MS] and increments monotonic tokens
 * so repeated changes within the window replay smoothly.
 */
@Composable
fun rememberLiveFlashMap(
    resetKey: String,
    values: Map<String, String>,
): Map<String, Int> {
    val state = remember {
        LiveFlashState(
            resetKey = resetKey,
            prevValues = LinkedHashMap(values),
        )
    }
    var tokens by remember { mutableStateOf<Map<String, Int>>(emptyMap()) }
    var nextExpireInMs by remember { mutableStateOf<Long?>(null) }

    LaunchedEffect(resetKey, values) {
        val result = advanceLiveFlashState(
            state = state,
            resetKey = resetKey,
            nextValues = values,
            nowMs = BerlinClock.nowMs(),
            durationMs = RT_FLASH_MS,
        )
        if (result.activeChanged) {
            tokens = snapshotActiveFlashTokens(state.active)
            nextExpireInMs = result.nextExpireInMs
        }
    }

    val pendingDelay = nextExpireInMs
    LaunchedEffect(pendingDelay, tokens) {
        if (pendingDelay == null || tokens.isEmpty()) return@LaunchedEffect
        delay(pendingDelay)
        val now = BerlinClock.nowMs()
        var pruned = false
        var earliest: Long? = null
        val iterator = state.active.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next().value
            if (entry.expiresAt <= now) {
                iterator.remove()
                pruned = true
            } else if (earliest == null || entry.expiresAt < earliest) {
                earliest = entry.expiresAt
            }
        }
        if (pruned) {
            tokens = snapshotActiveFlashTokens(state.active)
        }
        nextExpireInMs = earliest?.let { maxOf(0L, it - now) }
    }

    // Immediately hide stale tokens from a previous entity before LaunchedEffect commits the reset.
    return if (state.resetKey != resetKey) emptyMap() else tokens
}

/**
 * Animates a subtle highlight alpha from 1f -> 0f whenever [token] changes to a positive value.
 * Returns a [State] so callers can read it strictly inside draw scopes without triggering recomposition per frame.
 * Mirrors web's `rtValueFlash` 1.4s emphasized deceleration curve and respects [LocalReducedMotion].
 */
@Composable
fun rememberLiveFlashAlphaState(
    token: Int,
    durationMillis: Int = 1_400,
): State<Float> {
    val reducedMotion = LocalReducedMotion.current
    val alpha = remember {
        Animatable(if (token > 0 && !reducedMotion) 1f else 0f)
    }
    LaunchedEffect(token, reducedMotion) {
        if (token <= 0 || reducedMotion) {
            alpha.snapTo(0f)
        } else {
            alpha.snapTo(1f)
            alpha.animateTo(
                targetValue = 0f,
                animationSpec = tween(
                    durationMillis = durationMillis,
                    easing = EmphasizedDecelEasing,
                ),
            )
        }
    }
    return alpha.asState()
}

/**
 * Convenience overload returning the current animated alpha value.
 * Prefer [rememberLiveFlashAlphaState] or [Modifier.liveFlashHighlight] to avoid per-frame recomposition.
 */
@Composable
fun rememberLiveFlashAlpha(
    token: Int,
    durationMillis: Int = 1_400,
): Float = rememberLiveFlashAlphaState(token = token, durationMillis = durationMillis).value

/**
 * Draws a translucent rounded highlight behind changed live values strictly in the draw phase
 * (zero per-frame recomposition and zero layout/measure passes).
 */
fun Modifier.liveFlashHighlight(
    token: Int,
    cornerRadius: Dp = 4.dp,
    maxAlpha: Float = 0.18f,
    tintOverride: Color? = null,
): Modifier = if (token <= 0) {
    this
} else {
    composed {
        val alphaState = rememberLiveFlashAlphaState(token)
        val tint = tintOverride ?: MaterialTheme.colorScheme.primary
        drawBehind {
            val alpha = alphaState.value
            if (alpha > 0.002f) {
                val r = cornerRadius.toPx()
                drawRoundRect(
                    color = tint.copy(alpha = maxAlpha * alpha),
                    cornerRadius = CornerRadius(r, r),
                )
            }
        }
    }
}
