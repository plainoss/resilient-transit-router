package de.rtr.mobile.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import de.rtr.mobile.data.ThemePreference
import de.rtr.mobile.domain.SemanticTone
import de.rtr.mobile.domain.TransitProduct

fun TextStyle.tnum(): TextStyle = copy(fontFeatureSettings = "tnum")

@Composable
fun tnumStyle(style: TextStyle): TextStyle = style.tnum()

object RtrTokens {
    val ScreenPadding = 12.dp
    val ScreenItemSpacing = 10.dp
    val CardPadding = 14.dp
    val InnerCardPadding = 10.dp
    val CardRadius = 16.dp
    val InnerCardRadius = 12.dp
    val StripRadius = 10.dp
    val PillRadius = 999.dp
    val PrimaryButtonMinHeight = 44.dp
    val SecondaryButtonMinHeight = 42.dp
    val CompactPillMinHeight = 36.dp
    val CompactChipHeight = 34.dp
    val PrimaryButtonPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp)
    val SecondaryButtonPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp)
    val CompactPillPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
    val CompactChipPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
}

@Immutable
data class ProductColorPair(
    val bg: Color,
    val fg: Color,
    val stroke: Color,
)

@Immutable
data class RtrExtendedColors(
    val isDark: Boolean,
    val cardSurface: Color,
    val cardAltSurface: Color,
    val cardHighestSurface: Color,
    val cardBorder: Color,
    val subtleDivider: Color,
    val good: Color,
    val goodContainer: Color,
    val onGoodContainer: Color,
    val warn: Color,
    val warnContainer: Color,
    val onWarnContainer: Color,
    val bad: Color,
    val badContainer: Color,
    val onBadContainer: Color,
    val leg1: Color,
    val leg2: Color,
    val leg3: Color,
    val leg4: Color,
    val iceBg: Color,
    val iceFg: Color,
    val icBg: Color,
    val icFg: Color,
    val regBg: Color,
    val regFg: Color,
    val sBg: Color,
    val sFg: Color,
    val uBg: Color,
    val uFg: Color,
    val tramBg: Color,
    val tramFg: Color,
    val busBg: Color,
    val busFg: Color,
    val ferryBg: Color,
    val ferryFg: Color,
) {
    fun productColors(product: TransitProduct): ProductColorPair = when (product) {
        TransitProduct.ICE -> ProductColorPair(iceBg, iceFg, if (isDark) Color(0xFF9AA4B2) else iceBg)
        TransitProduct.IC -> ProductColorPair(icBg, icFg, if (isDark) Color(0xFFAEB7C4) else icBg)
        TransitProduct.S -> ProductColorPair(sBg, sFg, sBg)
        TransitProduct.U -> ProductColorPair(uBg, uFg, uBg)
        TransitProduct.TRAM -> ProductColorPair(tramBg, tramFg, tramBg)
        TransitProduct.BUS -> ProductColorPair(busBg, busFg, busBg)
        TransitProduct.FERRY -> ProductColorPair(ferryBg, ferryFg, ferryBg)
        TransitProduct.RE, TransitProduct.RB -> ProductColorPair(regBg, regFg, regBg)
    }

    fun legColor(idx: Int): Color = when (idx % 4) {
        0 -> leg1
        1 -> leg2
        2 -> leg3
        else -> leg4
    }

    fun toneColor(tone: SemanticTone, primary: Color, muted: Color): Color = when (tone) {
        SemanticTone.GOOD -> good
        SemanticTone.MID -> warn
        SemanticTone.BAD -> bad
        SemanticTone.BRAND -> primary
        SemanticTone.MUTED -> muted
    }
}

private val LightColorScheme: ColorScheme = lightColorScheme(
    primary = Color(0xFF005AC1),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFD8E2FF),
    onPrimaryContainer = Color(0xFF001A41),
    secondary = Color(0xFF575E71),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFDBE2F9),
    onSecondaryContainer = Color(0xFF141B2C),
    tertiary = Color(0xFF715573),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFFBD7FC),
    onTertiaryContainer = Color(0xFF29132D),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    background = Color(0xFFF9F9FF),
    onBackground = Color(0xFF1A1B20),
    surface = Color(0xFFF9F9FF),
    onSurface = Color(0xFF1A1B20),
    surfaceVariant = Color(0xFFE2E2E9),
    onSurfaceVariant = Color(0xFF44474F),
    surfaceDim = Color(0xFFD9D9E0),
    surfaceBright = Color(0xFFF9F9FF),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFF3F3FA),
    surfaceContainer = Color(0xFFEDEDF4),
    surfaceContainerHigh = Color(0xFFE7E8EE),
    surfaceContainerHighest = Color(0xFFE2E2E9),
    outline = Color(0xFF74777F),
    outlineVariant = Color(0xFFC4C6D0),
    scrim = Color(0x52000000),
)

private val DarkColorScheme: ColorScheme = darkColorScheme(
    primary = Color(0xFFADC6FF),
    onPrimary = Color(0xFF002E69),
    primaryContainer = Color(0xFF004494),
    onPrimaryContainer = Color(0xFFD8E2FF),
    secondary = Color(0xFFBFC6DC),
    onSecondary = Color(0xFF293041),
    secondaryContainer = Color(0xFF3F4759),
    onSecondaryContainer = Color(0xFFDBE2F9),
    tertiary = Color(0xFFDFBBDE),
    onTertiary = Color(0xFF402843),
    tertiaryContainer = Color(0xFF583E5B),
    onTertiaryContainer = Color(0xFFFBD7FC),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF111318),
    onBackground = Color(0xFFE2E2E9),
    surface = Color(0xFF111318),
    onSurface = Color(0xFFE2E2E9),
    surfaceVariant = Color(0xFF33353A),
    onSurfaceVariant = Color(0xFFC4C6D0),
    surfaceDim = Color(0xFF111318),
    surfaceBright = Color(0xFF37393E),
    surfaceContainerLowest = Color(0xFF0C0E13),
    surfaceContainerLow = Color(0xFF1A1B20),
    surfaceContainer = Color(0xFF1E1F25),
    surfaceContainerHigh = Color(0xFF282A2F),
    surfaceContainerHighest = Color(0xFF33353A),
    outline = Color(0xFF8E9099),
    outlineVariant = Color(0xFF44474F),
    scrim = Color(0x85000000),
)

val LightRtrExtendedColors = RtrExtendedColors(
    isDark = false,
    cardSurface = Color(0xFFFFFFFF),
    cardAltSurface = Color(0xFFF3F3FA),
    cardHighestSurface = Color(0xFFE7E8EE),
    cardBorder = Color(0xFFC4C6D0),
    subtleDivider = Color(0xFFC4C6D0).copy(alpha = 0.7f),
    good = Color(0xFF146C2E),
    goodContainer = Color(0xFFC4EED0),
    onGoodContainer = Color(0xFF072711),
    warn = Color(0xFF8C4F00),
    warnContainer = Color(0xFFFFDFB3),
    onWarnContainer = Color(0xFF2E1600),
    bad = Color(0xFFBA1A1A),
    badContainer = Color(0xFFFFDAD6),
    onBadContainer = Color(0xFF410002),
    leg1 = Color(0xFF005AC1),
    leg2 = Color(0xFF006A60),
    leg3 = Color(0xFF4B50B4),
    leg4 = Color(0xFF00658E),
    iceBg = Color(0xFF282D37),
    iceFg = Color(0xFFFFFFFF),
    icBg = Color(0xFF4B525E),
    icFg = Color(0xFFFFFFFF),
    regBg = Color(0xFF6B7280),
    regFg = Color(0xFFFFFFFF),
    sBg = Color(0xFF2F7D32),
    sFg = Color(0xFFFFFFFF),
    uBg = Color(0xFF1455C0),
    uFg = Color(0xFFFFFFFF),
    tramBg = Color(0xFFA9455D),
    tramFg = Color(0xFFFFFFFF),
    busBg = Color(0xFF814997),
    busFg = Color(0xFFFFFFFF),
    ferryBg = Color(0xFF00798C),
    ferryFg = Color(0xFFFFFFFF),
)

val DarkRtrExtendedColors = RtrExtendedColors(
    isDark = true,
    cardSurface = Color(0xFF1A1B20),
    cardAltSurface = Color(0xFF1E1F25),
    cardHighestSurface = Color(0xFF282A2F),
    cardBorder = Color(0xFF33353A),
    subtleDivider = Color(0xFF44474F).copy(alpha = 0.45f),
    good = Color(0xFF6DD58C),
    goodContainer = Color(0xFF0F5223),
    onGoodContainer = Color(0xFFC4EED0),
    warn = Color(0xFFFFB951),
    warnContainer = Color(0xFF633B00),
    onWarnContainer = Color(0xFFFFDFB3),
    bad = Color(0xFFFFB4AB),
    badContainer = Color(0xFF93000A),
    onBadContainer = Color(0xFFFFDAD6),
    leg1 = Color(0xFFADC6FF),
    leg2 = Color(0xFF53DBC9),
    leg3 = Color(0xFFBEC2FF),
    leg4 = Color(0xFF7AD0FF),
    iceBg = Color(0xFFF4F6FA),
    iceFg = Color(0xFF1A1B20),
    icBg = Color(0xFFD5DCE6),
    icFg = Color(0xFF1A1B20),
    regBg = Color(0xFF717886),
    regFg = Color(0xFFFFFFFF),
    sBg = Color(0xFF2E7D32),
    sFg = Color(0xFFFFFFFF),
    uBg = Color(0xFF1E6DE0),
    uFg = Color(0xFFFFFFFF),
    tramBg = Color(0xFFC94F6D),
    tramFg = Color(0xFFFFFFFF),
    busBg = Color(0xFF9C5CB5),
    busFg = Color(0xFFFFFFFF),
    ferryBg = Color(0xFF0097A7),
    ferryFg = Color(0xFFFFFFFF),
)

private val RtrShapes = Shapes(
    extraSmall = RoundedCornerShape(4.dp),
    small = RoundedCornerShape(8.dp),
    medium = RoundedCornerShape(12.dp),
    large = RoundedCornerShape(16.dp),
    extraLarge = RoundedCornerShape(28.dp),
)

private val RtrTypography = Typography(
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 22.sp,
        lineHeight = 28.sp,
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 18.sp,
        lineHeight = 24.sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 15.sp,
        lineHeight = 21.sp,
    ),
    titleSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 13.5.sp,
        lineHeight = 19.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 11.sp,
        lineHeight = 14.sp,
    ),
)

val LocalRtrColors = staticCompositionLocalOf { LightRtrExtendedColors }

@Composable
fun RtrTheme(
    themePreference: ThemePreference = ThemePreference.SYSTEM,
    reducedMotion: Boolean = false,
    content: @Composable () -> Unit,
) {
    val systemDark = isSystemInDarkTheme()
    val useDark = when (themePreference) {
        ThemePreference.SYSTEM -> systemDark
        ThemePreference.LIGHT -> false
        ThemePreference.DARK -> true
    }
    val colorScheme = if (useDark) DarkColorScheme else LightColorScheme
    val extended = if (useDark) DarkRtrExtendedColors else LightRtrExtendedColors

    CompositionLocalProvider(
        LocalRtrColors provides extended,
        LocalReducedMotion provides reducedMotion,
    ) {
        MaterialTheme(
            colorScheme = colorScheme,
            shapes = RtrShapes,
            typography = RtrTypography,
            content = content,
        )
    }
}
