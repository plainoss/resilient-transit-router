package de.rtr.mobile.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import de.rtr.mobile.data.PinnedTripMetadata
import de.rtr.mobile.domain.BerlinClock
import de.rtr.mobile.domain.BoardingPositionSuggestion
import de.rtr.mobile.domain.BoardingTier
import de.rtr.mobile.domain.DelayTone
import de.rtr.mobile.domain.LiveBadgeKind
import de.rtr.mobile.domain.LiveOverlay
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.SemanticTone
import de.rtr.mobile.domain.TransitProductHelper
import de.rtr.mobile.domain.WorldEventSnapshot
import de.rtr.mobile.location.GpsSourceBadge
import de.rtr.mobile.location.TrackingState
import de.rtr.mobile.network.LiveConnectionState
import de.rtr.mobile.network.StreamMode
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.ActiveTrackingUi
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalReducedMotion
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.rtrTween
import de.rtr.mobile.ui.theme.tnum
import kotlinx.coroutines.delay
import kotlin.math.max
import kotlin.math.roundToInt

fun GpsSourceBadge.displayLabel(): String = when (this) {
    GpsSourceBadge.GPS_LIVE -> "GPS + Live"
    GpsSourceBadge.ONBOARD_WIFI -> "WIFIonICE"
    GpsSourceBadge.TUNNEL_ESTIMATED -> "Tunnel est."
    GpsSourceBadge.LIVE_ONLY -> "Live only"
}

@Composable
fun RtrCompactPillButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    containerColor: Color = MaterialTheme.colorScheme.secondaryContainer,
    contentColor: Color = MaterialTheme.colorScheme.onSecondaryContainer,
    border: BorderStroke? = null,
    leadingIcon: ImageVector? = null,
    trailingIcon: ImageVector? = null,
    minHeight: Dp = RtrTokens.CompactPillMinHeight,
    contentPadding: PaddingValues = RtrTokens.CompactPillPadding,
) {
    Surface(
        onClick = onClick,
        enabled = enabled,
        modifier = modifier.defaultMinSize(minHeight = minHeight),
        shape = RoundedCornerShape(RtrTokens.PillRadius),
        color = if (enabled) containerColor else containerColor.copy(alpha = 0.55f),
        contentColor = if (enabled) contentColor else contentColor.copy(alpha = 0.55f),
        border = border,
    ) {
        Row(
            modifier = Modifier.padding(contentPadding),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp, Alignment.CenterHorizontally),
        ) {
            if (leadingIcon != null) {
                Icon(leadingIcon, contentDescription = null, modifier = Modifier.size(15.dp))
            }
            Text(
                text = text,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                softWrap = false,
                overflow = TextOverflow.Ellipsis,
            )
            if (trailingIcon != null) {
                Icon(trailingIcon, contentDescription = null, modifier = Modifier.size(15.dp))
            }
        }
    }
}

@Composable
fun RtrDeferredUpdatePill(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val cs = MaterialTheme.colorScheme
    val rtr = LocalRtrColors.current
    Box(
        modifier = modifier,
        contentAlignment = Alignment.Center,
    ) {
        Surface(
            shape = RoundedCornerShape(RtrTokens.PillRadius),
            shadowElevation = 4.dp,
            color = cs.primaryContainer,
            border = BorderStroke(1.dp, cs.primary.copy(alpha = if (rtr.isDark) 0.45f else 0.25f)),
            onClick = onClick,
            modifier = Modifier.defaultMinSize(minHeight = RtrTokens.CompactPillMinHeight),
        ) {
            Row(
                modifier = Modifier.padding(PaddingValues(horizontal = 14.dp, vertical = 7.dp)),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp, Alignment.CenterHorizontally),
            ) {
                Icon(
                    RtrIcons.Refresh,
                    contentDescription = null,
                    tint = cs.onPrimaryContainer,
                    modifier = Modifier.size(15.dp),
                )
                Text(
                    text = text,
                    style = MaterialTheme.typography.labelMedium,
                    color = cs.onPrimaryContainer,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

/**
 * Overlaid 2dp shimmering revalidation hairline that never shifts layout.
 * Mirrors web `.revalidate-hairline`: delays reveal by [revealDelayMs] (400ms by default)
 * so fast ETag 304 / live revalidations cause zero visual chrome flicker.
 */
@Composable
fun RtrRevalidateHairline(
    visible: Boolean,
    modifier: Modifier = Modifier,
    immediate: Boolean = false,
    revealDelayMs: Long = 400L,
) {
    val reducedMotion = LocalReducedMotion.current
    val cs = MaterialTheme.colorScheme
    var showHairline by remember { mutableStateOf(false) }

    LaunchedEffect(visible, immediate, revealDelayMs) {
        if (!visible) {
            showHairline = false
        } else if (immediate || revealDelayMs <= 0L) {
            showHairline = true
        } else {
            delay(revealDelayMs)
            showHairline = true
        }
    }

    val fadeInSpec = rtrTween<Float>(120)
    val fadeOutSpec = rtrTween<Float>(180)
    AnimatedVisibility(
        visible = showHairline,
        enter = fadeIn(animationSpec = fadeInSpec),
        exit = fadeOut(animationSpec = fadeOutSpec),
        modifier = modifier
            .fillMaxWidth()
            .height(2.dp),
    ) {
        if (reducedMotion) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(2.dp)
                    .background(cs.primary.copy(alpha = 0.55f)),
            )
        } else {
            val transition = rememberInfiniteTransition(label = "revalidate_hairline")
            val progress by transition.animateFloat(
                initialValue = -0.45f,
                targetValue = 1.45f,
                animationSpec = infiniteRepeatable(
                    animation = tween(durationMillis = 1_100, easing = LinearEasing),
                    repeatMode = RepeatMode.Restart,
                ),
                label = "hairline_sweep",
            )
            val trackColor = cs.primaryContainer.copy(alpha = 0.55f)
            val primaryColor = cs.primary
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(2.dp)
                    .background(trackColor)
                    .drawWithContent {
                        val w = size.width
                        val band = w * 0.45f
                        val center = progress * w
                        drawRect(
                            brush = Brush.linearGradient(
                                colors = listOf(Color.Transparent, primaryColor, Color.Transparent),
                                start = Offset(center - band, 0f),
                                end = Offset(center + band, 0f),
                            ),
                        )
                    },
            )
        }
    }
}

/**
 * Animated floating bottom overlay for deferred live update / rollover / re-sort pills.
 * Keeps pills visible while scrolled without pushing list items.
 */
@Composable
fun RtrFloatingPillOverlay(
    visible: Boolean,
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit,
) {
    val fadeInSpec = rtrTween<Float>(160)
    val fadeOutSpec = rtrTween<Float>(140)
    AnimatedVisibility(
        visible = visible,
        enter = fadeIn(fadeInSpec) + slideInVertically(initialOffsetY = { it / 2 }),
        exit = fadeOut(fadeOutSpec) + slideOutVertically(targetOffsetY = { it / 2 }),
        modifier = modifier
            .padding(horizontal = 16.dp, vertical = 14.dp),
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            content()
        }
    }
}

enum class BadgeTone {
    BRAND,
    GOOD,
    MID,
    BAD,
    NEUTRAL,
}

@Composable
fun TonalBadge(
    text: String,
    tone: BadgeTone,
    modifier: Modifier = Modifier,
    leadingSparkle: Boolean = false,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val (bg, fg) = when (tone) {
        BadgeTone.BRAND -> cs.primaryContainer to cs.onPrimaryContainer
        BadgeTone.GOOD -> rtr.goodContainer to rtr.onGoodContainer
        BadgeTone.MID -> rtr.warnContainer to rtr.onWarnContainer
        BadgeTone.BAD -> rtr.badContainer to rtr.onBadContainer
        BadgeTone.NEUTRAL -> rtr.cardHighestSurface to cs.onSurfaceVariant
    }
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(8.dp),
        color = bg,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            if (leadingSparkle) {
                Icon(RtrIcons.Sparkle, contentDescription = null, modifier = Modifier.size(12.dp), tint = fg)
            }
            Text(
                text = text,
                style = MaterialTheme.typography.labelSmall.tnum(),
                color = fg,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                softWrap = false,
            )
        }
    }
}

@Composable
fun ProductPill(
    routeShort: String,
    trainCat: String = "",
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val label = TransitProductHelper.formatTrainLabel(routeShort, trainCat)
    val prod = TransitProductHelper.classifyTransitProduct(label, trainCat)
    val colors = rtr.productColors(prod)
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(6.dp),
        color = colors.bg,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium,
            color = colors.fg,
            fontWeight = FontWeight.Bold,
            maxLines = 1,
            softWrap = false,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
        )
    }
}

@Composable
fun TrackBadge(
    track: String,
    changed: Boolean,
    modifier: Modifier = Modifier,
    flashToken: Int = 0,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val bg by animateColorAsState(
        targetValue = if (changed) rtr.warnContainer else rtr.cardHighestSurface,
        animationSpec = rtrTween(200),
    )
    val fg by animateColorAsState(
        targetValue = if (changed) rtr.onWarnContainer else cs.onSurfaceVariant,
        animationSpec = rtrTween(200),
    )
    Surface(
        modifier = modifier
            .liveFlashHighlight(flashToken, cornerRadius = 6.dp, maxAlpha = 0.28f)
            .semantics {
                contentDescription = if (changed) "Platform changed to track $track" else "Track $track"
            },
        shape = RoundedCornerShape(6.dp),
        color = bg,
    ) {
        Text(
            text = if (changed) "Gl. $track ⇄" else "Gl. $track",
            style = MaterialTheme.typography.labelSmall.tnum(),
            color = fg,
            fontWeight = if (changed) FontWeight.Bold else FontWeight.SemiBold,
            maxLines = 1,
            softWrap = false,
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
        )
    }
}

@Composable
fun delayToneColor(tone: DelayTone): Color {
    val rtr = LocalRtrColors.current
    return when (tone) {
        DelayTone.GOOD -> rtr.good
        DelayTone.MID -> rtr.warn
        DelayTone.BAD -> rtr.bad
    }
}

@Composable
fun semanticToneColors(tone: SemanticTone): Pair<Color, Color> {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    return when (tone) {
        SemanticTone.GOOD -> rtr.goodContainer to rtr.onGoodContainer
        SemanticTone.MID -> rtr.warnContainer to rtr.onWarnContainer
        SemanticTone.BAD -> rtr.badContainer to rtr.onBadContainer
        SemanticTone.BRAND -> cs.primaryContainer to cs.onPrimaryContainer
        SemanticTone.MUTED -> rtr.cardHighestSurface to cs.onSurfaceVariant
    }
}

data class LedgerColumnMetrics(
    val kindWidth: Dp,
    val kindGap: Dp,
    val leftWidth: Dp,
    val estWidth: Dp,
    val timeStartPadding: Dp,
)

@Composable
fun rememberLedgerColumnMetrics(
    hasKind: Boolean,
    hasOvernight: Boolean = false,
): LedgerColumnMetrics {
    val density = LocalDensity.current
    val fs = max(1f, density.fontScale)
    val useCompactOvernight = fs >= 1.25f && hasOvernight
    val textMeasurer = rememberTextMeasurer()

    val schedStyle = if (useCompactOvernight) {
        MaterialTheme.typography.bodySmall.copy(fontSize = 11.sp, fontWeight = FontWeight.Medium).tnum()
    } else {
        MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium).tnum()
    }
    val subStyle = if (useCompactOvernight) {
        MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp, fontWeight = FontWeight.Bold).tnum()
    } else {
        MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold).tnum()
    }

    val kindSample = textMeasurer.measure(
        "dep",
        style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp).tnum(),
    )
    val timeSampleText = if (hasOvernight) "+1d 23:59" else "23:59"
    val timeSample = textMeasurer.measure(timeSampleText, style = schedStyle)
    val dbSample = textMeasurer.measure(timeSampleText, style = subStyle)
    val estSample = textMeasurer.measure("~$timeSampleText", style = subStyle)

    val measuredKindDp = with(density) { kindSample.size.width.toDp() } + 2.dp
    val measuredTimeDp = with(density) { max(timeSample.size.width, dbSample.size.width).toDp() } + 2.dp
    val measuredEstDp = with(density) { estSample.size.width.toDp() } + 2.dp

    val kindWidth = maxOf(max(18f, 16f * fs).dp, measuredKindDp)
    val kindGap = 4.dp
    val timeWidth = maxOf(
        if (hasOvernight) max(56f, (if (useCompactOvernight) 44f else 50f) * fs).dp else max(38f, 32f * fs).dp,
        measuredTimeDp,
    )
    val leftWidth = when {
        hasKind -> kindWidth + kindGap + timeWidth
        hasOvernight -> maxOf(max(56f, (if (useCompactOvernight) 44f else 54f) * fs).dp, measuredTimeDp)
        else -> maxOf(max(46f, 38f * fs).dp, measuredTimeDp)
    }
    val estWidth = maxOf(
        if (hasOvernight) max(60f, (if (useCompactOvernight) 48f else 58f) * fs).dp else max(46f, 40f * fs).dp,
        measuredEstDp,
    )
    val timeStartPadding = if (hasKind) kindWidth + kindGap else 0.dp
    return LedgerColumnMetrics(
        kindWidth = kindWidth,
        kindGap = kindGap,
        leftWidth = leftWidth,
        estWidth = estWidth,
        timeStartPadding = timeStartPadding,
    )
}

@Composable
fun LedgerTimeCells(
    kind: String? = null,
    schedMin: Int,
    estDelayRaw: Double,
    dbDelayRaw: Double?,
    canceled: Boolean = false,
    hasOvernight: Boolean = false,
    flashDb: Int = 0,
    flashEst: Int = 0,
    flashCanceled: Int = 0,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val fs = max(1f, LocalDensity.current.fontScale)
    val rowOvernight = hasOvernight ||
        schedMin !in 0..1439 ||
        (dbDelayRaw != null && (schedMin + dbDelayRaw.roundToInt()) !in 0..1439) ||
        (schedMin + estDelayRaw.roundToInt()) !in 0..1439
    val useCompactOvernight = fs >= 1.25f && rowOvernight
    val schedStyle = if (useCompactOvernight) {
        MaterialTheme.typography.bodySmall.copy(fontSize = 11.sp).tnum()
    } else {
        MaterialTheme.typography.bodySmall.tnum()
    }
    val subTimeStyle = if (useCompactOvernight) {
        MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp).tnum()
    } else {
        MaterialTheme.typography.labelSmall.tnum()
    }
    val metrics = rememberLedgerColumnMetrics(hasKind = kind != null, hasOvernight = rowOvernight)
    Row(
        modifier = modifier,
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        // Left column: DB (or Sched), right-aligned numbers
        Row(
            modifier = Modifier.width(metrics.leftWidth),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = if (kind != null) Arrangement.spacedBy(metrics.kindGap) else Arrangement.End,
        ) {
            if (kind != null) {
                Text(
                    text = kind,
                    style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp).tnum(),
                    color = cs.onSurfaceVariant,
                    maxLines = 1,
                    softWrap = false,
                    modifier = Modifier.width(metrics.kindWidth),
                )
            }
            Column(
                modifier = (if (kind != null) Modifier.weight(1f) else Modifier.fillMaxWidth())
                    .liveFlashHighlight(if (canceled) flashCanceled else flashDb, cornerRadius = 4.dp),
                horizontalAlignment = Alignment.End,
            ) {
                Text(
                    text = BerlinClock.fmtTime(schedMin),
                    style = schedStyle,
                    color = cs.onSurface,
                    textDecoration = if (canceled) TextDecoration.LineThrough else null,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    softWrap = false,
                )
                if (!canceled && dbDelayRaw != null) {
                    val dbD = dbDelayRaw.roundToInt()
                    Text(
                        text = BerlinClock.fmtTime(schedMin + dbD),
                        style = subTimeStyle,
                        color = delayToneColor(PlannerDomain.delayTone(dbD.toDouble())),
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
            }
        }

        // Right column: Est, right-aligned numbers
        Box(
            modifier = Modifier
                .width(metrics.estWidth)
                .liveFlashHighlight(if (canceled) flashCanceled else flashEst, cornerRadius = 4.dp),
            contentAlignment = Alignment.CenterEnd,
        ) {
            if (canceled) {
                Text(
                    text = "skip",
                    style = subTimeStyle,
                    color = rtr.bad,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                    softWrap = false,
                )
            } else {
                val dbD = dbDelayRaw?.roundToInt()
                val estD = estDelayRaw.roundToInt()
                val agrees = dbD != null && kotlin.math.abs(estD - dbD) < 2
                when {
                    agrees -> {
                        Text(
                            text = "✓",
                            style = MaterialTheme.typography.labelSmall,
                            color = rtr.good,
                        )
                    }
                    dbD == null && estD == 0 -> {
                        Text(
                            text = "—",
                            style = MaterialTheme.typography.bodySmall,
                            color = cs.onSurfaceVariant,
                        )
                    }
                    else -> {
                        val estClr = delayToneColor(PlannerDomain.delayTone(estD.toDouble()))
                        Column(horizontalAlignment = Alignment.End) {
                            Text(
                                text = "~${BerlinClock.fmtTime(schedMin + estD)}",
                                style = subTimeStyle,
                                color = estClr,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                softWrap = false,
                            )
                            Text(
                                text = if (estD == 0) "0m" else if (estD < 0) "${estD}m" else "+${estD}m",
                                style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp).tnum(),
                                color = estClr,
                                maxLines = 1,
                                softWrap = false,
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun BoardingPositionPill(
    suggestion: BoardingPositionSuggestion,
    modifier: Modifier = Modifier,
) {
    val cs = MaterialTheme.colorScheme
    Surface(
        modifier = modifier.semantics {
            contentDescription = "${PlannerDomain.formatBoardingBucket(suggestion.bucket)}, ${PlannerDomain.formatBoardingCloser(suggestion)}"
        },
        shape = RoundedCornerShape(RtrTokens.PillRadius),
        color = cs.primaryContainer,
    ) {
        Text(
            text = PlannerDomain.formatBoardingBucket(suggestion.bucket),
            style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.5.sp),
            color = cs.onPrimaryContainer,
            fontWeight = FontWeight.SemiBold,
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun BoardingGuidanceBox(
    suggestion: BoardingPositionSuggestion,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val closerTxt = PlannerDomain.formatBoardingCloser(suggestion)
    val sector = suggestion.sectorRange?.trim().orEmpty()
    val coach = suggestion.coachRange?.trim().orEmpty()
    val portionNote = suggestion.portionNote?.trim().orEmpty()
    val isTierA = suggestion.tier == BoardingTier.TIER_A

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(8.dp),
        color = cs.primaryContainer.copy(alpha = if (rtr.isDark) 0.25f else 0.55f),
        border = BorderStroke(1.dp, cs.primary.copy(alpha = 0.22f)),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                Icon(
                    RtrIcons.Train,
                    contentDescription = null,
                    modifier = Modifier.size(13.dp),
                    tint = cs.onPrimaryContainer,
                )
                Text(
                    text = "${PlannerDomain.formatBoardingBucket(suggestion.bucket)} · $closerTxt",
                    style = MaterialTheme.typography.labelSmall.copy(fontSize = 11.5.sp).tnum(),
                    color = cs.onPrimaryContainer,
                    fontWeight = FontWeight.SemiBold,
                )
            }
            if (suggestion.rationale.isNotBlank()) {
                Text(
                    text = suggestion.rationale,
                    style = MaterialTheme.typography.bodySmall.copy(fontSize = 11.5.sp),
                    color = cs.onSurfaceVariant,
                )
            }
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                Surface(
                    shape = RoundedCornerShape(6.dp),
                    color = if (isTierA) cs.primaryContainer.copy(alpha = 0.65f) else rtr.cardHighestSurface,
                    border = if (isTierA) BorderStroke(1.dp, cs.primary.copy(alpha = 0.35f)) else null,
                ) {
                    Text(
                        text = PlannerDomain.boardingTierLabel(suggestion.tier),
                        style = MaterialTheme.typography.labelSmall,
                        color = if (isTierA) cs.onPrimaryContainer else cs.onSurfaceVariant,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                    )
                }
                if (sector.isNotEmpty()) {
                    Surface(
                        shape = RoundedCornerShape(6.dp),
                        color = rtr.cardHighestSurface,
                    ) {
                        Text(
                            text = "Sectors $sector",
                            style = MaterialTheme.typography.labelSmall.tnum(),
                            color = cs.onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                        )
                    }
                }
                if (coach.isNotEmpty()) {
                    Surface(
                        shape = RoundedCornerShape(6.dp),
                        color = rtr.cardHighestSurface,
                    ) {
                        Text(
                            text = "Coaches $coach",
                            style = MaterialTheme.typography.labelSmall.tnum(),
                            color = cs.onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                        )
                    }
                }
                if (portionNote.isNotEmpty()) {
                    PortionWarningNote(text = portionNote)
                }
            }
        }
    }
}

@Composable
fun PortionWarningNote(
    text: String,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(8.dp),
        color = rtr.warnContainer,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 5.dp),
            verticalAlignment = Alignment.Top,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            Icon(
                RtrIcons.Warning,
                contentDescription = null,
                modifier = Modifier.padding(top = 1.dp).size(13.dp),
                tint = rtr.onWarnContainer,
            )
            Text(
                text = text,
                style = MaterialTheme.typography.labelSmall.copy(lineHeight = 15.sp).tnum(),
                color = rtr.onWarnContainer,
                fontWeight = FontWeight.SemiBold,
            )
        }
    }
}

fun formatFeedAge(feedTs: Long?, nowMs: Long = BerlinClock.nowMs()): String {
    if (feedTs == null || feedTs <= 0L) return ""
    val ageSec = max(0L, (nowMs / 1000L) - feedTs)
    return when {
        ageSec < 45L -> "just now"
        ageSec < 90L -> "1m ago"
        ageSec < 3600L -> "${(ageSec / 60.0).roundToInt()}m ago"
        else -> "${(ageSec / 3600.0).roundToInt()}h ago"
    }
}

fun formatFeedSource(src: String?): String {
    if (src.isNullOrBlank()) return ""
    return when {
        src == "live:realtime.gtfs.de" -> "GTFS-RT feed"
        src == "live:openboards+siri+gtfs-rt" -> "OpenBoards + SIRI + GTFS-RT"
        src == "live:openboards+siri" -> "OpenBoards + SIRI"
        src == "live:openboards+gtfs-rt" -> "OpenBoards + GTFS-RT"
        src == "live:openboards" -> "DB OpenBoards"
        src == "live:siri+gtfs-rt" -> "SIRI + GTFS-RT"
        src == "live:siri-hasaname" -> "SIRI-ET (has-a.name)"
        src.startsWith("live:mobilithek:delfi:") -> "DELFI-RT"
        src.startsWith("live:") -> src.removePrefix("live:")
        else -> src
    }
}

@Composable
fun LiveStatusPill(
    live: LiveOverlay?,
    worldMeta: WorldEventSnapshot?,
    connectionState: LiveConnectionState,
    isRevalidating: Boolean,
    routeDate: String?,
    searchDate: String?,
    hasForecast: Boolean,
    simsCount: Int,
    nowMs: Long,
    berlinDate: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val ageTxt = formatFeedAge(live?.feedTimestamp, nowMs)
    val rawSource = live?.lastRefreshSource
    val srcLabel = if (!rawSource.isNullOrBlank() && rawSource != "none") {
        formatFeedSource(rawSource)
    } else ""

    val badge = PlannerDomain.liveBadgeState(
        live = live,
        routeDate = routeDate,
        searchDate = searchDate,
        hasForecast = hasForecast,
        sims = simsCount,
        nowMs = nowMs,
        todayISO = berlinDate,
        ageTxt = ageTxt,
        sourceLabel = srcLabel,
    )

    var label = badge.shortLabel
    var bg = rtr.cardHighestSurface
    var fg = cs.onSurface
    var dot = cs.outline

    when (badge.kind) {
        LiveBadgeKind.SIM -> {
            bg = rtr.warnContainer; fg = rtr.onWarnContainer; dot = rtr.warn
        }
        LiveBadgeKind.STALE -> {
            bg = rtr.warnContainer; fg = rtr.onWarnContainer; dot = rtr.warn
        }
        LiveBadgeKind.LIVE -> {
            bg = rtr.goodContainer; fg = rtr.onGoodContainer; dot = rtr.good
        }
        LiveBadgeKind.FORECAST_ONLY, LiveBadgeKind.SCHEDULED -> {
            bg = rtr.cardAltSurface; fg = cs.onSurfaceVariant; dot = cs.outline
        }
        LiveBadgeKind.OFFLINE -> {
            bg = rtr.cardHighestSurface; fg = cs.onSurfaceVariant; dot = cs.outline
        }
    }

    var showSyncingLabel by remember { mutableStateOf(false) }
    LaunchedEffect(isRevalidating) {
        if (!isRevalidating) {
            showSyncingLabel = false
        } else {
            delay(400L)
            showSyncingLabel = true
        }
    }

    if (simsCount == 0) {
        when {
            connectionState == LiveConnectionState.OFFLINE -> {
                bg = rtr.badContainer; fg = rtr.onBadContainer; dot = rtr.bad; label = "Offline"
            }
            connectionState == LiveConnectionState.RECONNECTING -> {
                bg = rtr.warnContainer; fg = rtr.onWarnContainer; dot = rtr.warn; label = "Retry…"
            }
            showSyncingLabel && badge.kind != LiveBadgeKind.SCHEDULED && badge.kind != LiveBadgeKind.FORECAST_ONLY -> {
                bg = cs.secondaryContainer; fg = cs.onSecondaryContainer; dot = cs.primary; label = "Sync…"
            }
            worldMeta?.degraded == true && badge.kind == LiveBadgeKind.LIVE -> {
                bg = rtr.warnContainer; fg = rtr.onWarnContainer; dot = rtr.warn; label = "Degraded"
            }
        }
    }

    val animBg by animateColorAsState(bg, animationSpec = rtrTween(200))
    val animDot by animateColorAsState(dot, animationSpec = rtrTween(200))
    val animFg by animateColorAsState(fg, animationSpec = rtrTween(200))
    Surface(
        onClick = onClick,
        modifier = modifier
            .defaultMinSize(minHeight = 36.dp)
            .semantics { contentDescription = "Live feed status: ${badge.fullLabel}" },
        shape = RoundedCornerShape(999.dp),
        color = animBg,
        border = BorderStroke(1.dp, cs.outlineVariant),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .clip(CircleShape)
                    .background(animDot),
            )
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium.tnum(),
                color = animFg,
                maxLines = 1,
                softWrap = false,
            )
        }
    }
}

@Composable
fun LiveDiagnosticsDialog(
    live: LiveOverlay?,
    worldMeta: WorldEventSnapshot?,
    connectionState: LiveConnectionState,
    streamMode: StreamMode,
    simsCount: Int,
    nowMs: Long,
    berlinDate: String,
    isRefreshing: Boolean,
    refreshFeedback: String?,
    refreshFeedbackIsError: Boolean,
    onRefreshFeed: () -> Unit,
    onClearSim: () -> Unit,
    onDismiss: () -> Unit,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current
    val ageTxt = formatFeedAge(live?.feedTimestamp, nowMs)
    val srcLabel = formatFeedSource(live?.lastRefreshSource)
    val badge = PlannerDomain.liveBadgeState(
        live = live,
        sims = simsCount,
        nowMs = nowMs,
        todayISO = berlinDate,
        ageTxt = ageTxt,
        sourceLabel = srcLabel,
    )

    val streamLabel = when {
        connectionState == LiveConnectionState.OFFLINE -> "Offline (cached)"
        streamMode == StreamMode.SSE -> if (connectionState == LiveConnectionState.LIVE) "SSE live stream" else "SSE reconnecting"
        streamMode == StreamMode.POLL -> "Polling fallback"
        else -> "Connecting…"
    }

    val openBoardsActive = worldMeta?.sources?.openboards != null ||
        (live?.lastRefreshSource?.contains("openboards", ignoreCase = true) == true)

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Real-time feed status") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    text = badge.popoverSummary,
                    style = MaterialTheme.typography.bodyMedium,
                    color = if (badge.isStale) rtr.warn else cs.onSurfaceVariant,
                )

                val sources = worldMeta?.sources
                if (sources != null && (sources.gtfsRt != null || sources.openboards != null || sources.siri != null)) {
                    Surface(
                        shape = RoundedCornerShape(10.dp),
                        color = rtr.cardAltSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            sources.gtfsRt?.let { s ->
                                SourceFreshnessRow("GTFS-RT", s.fresh, s.ts, s.matchedTrips?.let { "${PlannerDomain.formatGroupedInt(it)} trips" }, nowMs)
                            }
                            sources.openboards?.let { s ->
                                val extra = if (s.circuitOpen == true) "circuit open" else s.matchedTrips?.let { "${PlannerDomain.formatGroupedInt(it)} trips" }
                                SourceFreshnessRow("OpenBoards", s.fresh, s.ts, extra, nowMs)
                            }
                            sources.siri?.let { s ->
                                val extra = if (s.degraded == true) "degraded" else s.matchedTrips?.let { "${PlannerDomain.formatGroupedInt(it)} trips" }
                                SourceFreshnessRow("SIRI-ET", s.fresh, s.ts, extra, nowMs)
                            }
                        }
                    }
                }

                Text(
                    text = "$streamLabel${worldMeta?.berlinDate?.takeIf { it.isNotBlank() }?.let { " · Berlin $it" } ?: ""}",
                    style = MaterialTheme.typography.bodySmall.tnum(),
                    color = cs.onSurfaceVariant,
                )

                if (openBoardsActive) {
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        color = rtr.warnContainer.copy(alpha = 0.6f),
                    ) {
                        Text(
                            text = strings.openBoardsNotice,
                            style = MaterialTheme.typography.bodySmall,
                            color = rtr.onWarnContainer,
                            modifier = Modifier.padding(8.dp),
                        )
                    }
                }

                if (!refreshFeedback.isNullOrBlank()) {
                    Text(
                        text = refreshFeedback,
                        style = MaterialTheme.typography.bodySmall,
                        color = if (refreshFeedbackIsError) rtr.warn else rtr.good,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            }
        },
        confirmButton = {
            FilledTonalButton(
                onClick = onRefreshFeed,
                enabled = !isRefreshing,
                modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                contentPadding = RtrTokens.SecondaryButtonPadding,
            ) {
                Text(
                    if (isRefreshing) strings.checkingFeed else strings.refreshFeed,
                    maxLines = 1,
                    softWrap = false,
                )
            }
        },
        dismissButton = {
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                if (simsCount > 0) {
                    OutlinedButton(
                        onClick = {
                            onClearSim()
                            onDismiss()
                        },
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = rtr.bad),
                        modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        contentPadding = RtrTokens.SecondaryButtonPadding,
                    ) {
                        Text(strings.clearSim, maxLines = 1, softWrap = false)
                    }
                }
                TextButton(
                    onClick = onDismiss,
                    modifier = Modifier.defaultMinSize(minHeight = RtrTokens.CompactPillMinHeight),
                ) {
                    Text("Close", maxLines = 1, softWrap = false)
                }
            }
        },
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SourceFreshnessRow(
    label: String,
    fresh: Boolean,
    ts: Long,
    extra: String?,
    nowMs: Long,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val right = buildString {
        append(if (ts > 0L) formatFeedAge(ts, nowMs) else "—")
        if (!extra.isNullOrBlank()) append(" · $extra")
    }
    FlowRow(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            modifier = Modifier.padding(end = 8.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(7.dp)
                    .clip(CircleShape)
                    .background(if (fresh) rtr.good else rtr.warn),
            )
            Text(
                label,
                style = MaterialTheme.typography.bodySmall,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                softWrap = false,
            )
        }
        Text(
            right,
            style = MaterialTheme.typography.bodySmall.tnum(),
            color = cs.onSurfaceVariant,
            maxLines = 1,
            softWrap = false,
        )
    }
}

@Composable
fun StickyActiveTripMiniCard(
    tracking: ActiveTrackingUi,
    onOpenTrajectory: () -> Unit,
    onStop: () -> Unit,
    modifier: Modifier = Modifier,
    applyNavigationBarPadding: Boolean = false,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val prog = tracking.progress
    val stateLabel = when (prog?.state) {
        TrackingState.PRE_BOARDING -> "Pre-boarding"
        TrackingState.AT_STATION -> "At station"
        TrackingState.IN_TRANSIT -> "In transit"
        TrackingState.APPROACHING_STOP -> "Approaching stop"
        TrackingState.TRANSFER_WALK -> "Transfer walk"
        TrackingState.ARRIVED -> "Arrived"
        TrackingState.GPS_LOST_DEGRADED -> "Tunnel / weak GPS"
        TrackingState.OFF_ROUTE -> "Off route"
        null -> "Tracking"
    }
    val badgeTone = when (prog?.sourceBadge) {
        GpsSourceBadge.GPS_LIVE, GpsSourceBadge.ONBOARD_WIFI -> BadgeTone.GOOD
        GpsSourceBadge.TUNNEL_ESTIMATED -> BadgeTone.MID
        GpsSourceBadge.LIVE_ONLY, null -> BadgeTone.NEUTRAL
    }
    val alert = prog?.transferRiskAlert
    val fgColor = if (alert?.missedLikely == true) rtr.onBadContainer else cs.onPrimaryContainer
    val subColor = if (alert?.missedLikely == true) rtr.onBadContainer else cs.onPrimaryContainer.copy(alpha = 0.85f)
    val routeTitle = tracking.metadata.routeTitle.ifBlank { "Active trip" }
    val subBase = buildString {
        append(stateLabel)
        prog?.nextStopName?.let { append(" · Next: $it") }
        prog?.remainingDistanceM?.let { d ->
            val distTxt = if (d >= 1000.0) "${((d / 100.0).roundToInt() / 10.0)} km" else "${d.roundToInt()} m"
            append(" ($distTxt)")
        }
        prog?.gpsEtaSec?.let { sec ->
            append(" · ~${max(0, (sec / 60.0).roundToInt())}m")
        }
    }
    val subText = if (alert?.missedLikely == true) "Transfer at risk (${alert.stationName}) · $subBase" else subBase
    val fontScale = LocalDensity.current.fontScale

    val sourceLabel = (prog?.sourceBadge ?: GpsSourceBadge.LIVE_ONLY).displayLabel()
    val stopPillBg = if (alert?.missedLikely == true) {
        rtr.bad.copy(alpha = 0.14f)
    } else {
        cs.surface.copy(alpha = if (rtr.isDark) 0.24f else 0.38f)
    }
    val stopPillBorder = BorderStroke(1.dp, fgColor.copy(alpha = 0.35f))

    Surface(
        modifier = modifier
            .fillMaxWidth()
            .semantics {
                contentDescription = "Active trip tracking: ${tracking.metadata.routeTitle}, $stateLabel. Tap to open trajectory."
            },
        color = if (alert?.missedLikely == true) rtr.badContainer else cs.primaryContainer,
        tonalElevation = 4.dp,
        shadowElevation = 4.dp,
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            HorizontalDivider(thickness = 1.dp, color = cs.outlineVariant)
            BoxWithConstraints(
                modifier = Modifier
                    .fillMaxWidth()
                    .then(if (applyNavigationBarPadding) Modifier.navigationBarsPadding() else Modifier)
                    .clickable(onClick = onOpenTrajectory)
                    .padding(horizontal = 14.dp, vertical = 10.dp),
            ) {
                val useStacked = fontScale >= 1.25f && maxWidth < 400.dp
                if (useStacked) {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Row(
                                modifier = Modifier.weight(1f),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Icon(
                                    RtrIcons.MyLocation,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp),
                                    tint = fgColor,
                                )
                                Text(
                                    text = routeTitle,
                                    style = MaterialTheme.typography.titleSmall,
                                    color = fgColor,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                            TonalBadge(
                                text = sourceLabel,
                                tone = badgeTone,
                            )
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Text(
                                text = subText,
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = subColor,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            RtrCompactPillButton(
                                text = "Stop",
                                onClick = onStop,
                                containerColor = stopPillBg,
                                contentColor = fgColor,
                                border = stopPillBorder,
                                minHeight = RtrTokens.CompactPillMinHeight,
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                            )
                        }
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Icon(
                                    RtrIcons.MyLocation,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp),
                                    tint = fgColor,
                                )
                                Text(
                                    text = routeTitle,
                                    style = MaterialTheme.typography.titleSmall,
                                    color = fgColor,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                            Text(
                                text = subText,
                                style = MaterialTheme.typography.bodySmall.tnum(),
                                color = subColor,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        Spacer(Modifier.width(8.dp))
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            TonalBadge(
                                text = sourceLabel,
                                tone = badgeTone,
                            )
                            RtrCompactPillButton(
                                text = "Stop",
                                onClick = onStop,
                                containerColor = stopPillBg,
                                contentColor = fgColor,
                                border = stopPillBorder,
                                minHeight = RtrTokens.CompactPillMinHeight,
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                            )
                        }
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ResumeTrackingBanner(
    pending: PinnedTripMetadata,
    onResume: () -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp),
        color = cs.secondaryContainer,
    ) {
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
        ) {
            val useSingleRow = maxWidth >= 260.dp
            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Text(
                    strings.resumeTrackingTitle,
                    style = MaterialTheme.typography.labelMedium,
                    color = cs.onSecondaryContainer,
                )
                Text(
                    pending.routeTitle.ifBlank { pending.tripId },
                    style = MaterialTheme.typography.bodySmall,
                    color = cs.onSecondaryContainer.copy(alpha = 0.85f),
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
                if (useSingleRow) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        TextButton(
                            onClick = onDismiss,
                            modifier = Modifier.defaultMinSize(minHeight = 36.dp),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                        ) {
                            Text(strings.dismissLabel, maxLines = 1, softWrap = false)
                        }
                        Button(
                            onClick = onResume,
                            modifier = Modifier.defaultMinSize(minHeight = 38.dp),
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                        ) {
                            Text(strings.resumeTrackingCta, maxLines = 1, softWrap = false)
                        }
                    }
                } else {
                    FlowRow(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        TextButton(
                            onClick = onDismiss,
                            modifier = Modifier.defaultMinSize(minHeight = 36.dp),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                        ) {
                            Text(strings.dismissLabel, maxLines = 1, softWrap = false)
                        }
                        Button(
                            onClick = onResume,
                            modifier = Modifier.defaultMinSize(minHeight = 38.dp),
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                        ) {
                            Text(strings.resumeTrackingCta, maxLines = 1, softWrap = false)
                        }
                    }
                }
            }
        }
    }
}
