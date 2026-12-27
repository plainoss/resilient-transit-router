package de.rtr.mobile.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import de.rtr.mobile.domain.OnboardGpsValidity
import de.rtr.mobile.domain.OnboardInternetQuality
import de.rtr.mobile.domain.OnboardTrainTelemetry
import de.rtr.mobile.domain.StationUtils
import de.rtr.mobile.location.AbstainReason
import de.rtr.mobile.location.ModeBMatchSource
import de.rtr.mobile.location.TrainCandidateMatch
import de.rtr.mobile.ui.components.BadgeTone
import de.rtr.mobile.ui.components.ProductPill
import de.rtr.mobile.ui.components.TonalBadge
import de.rtr.mobile.ui.components.TrackBadge
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.ModeBUiState
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.tnum
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun ModeBSheet(
    state: ModeBUiState,
    onRetryIdentify: () -> Unit,
    onSelectCandidate: (TrainCandidateMatch) -> Unit,
    onDismiss: () -> Unit,
) {
    if (!state.visible) return
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp)
                .navigationBarsPadding()
                .padding(top = 4.dp, bottom = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.weight(1f),
                ) {
                    Icon(RtrIcons.MyLocation, contentDescription = null, tint = cs.primary)
                    Text(
                        text = strings.whichTrainTitle,
                        style = MaterialTheme.typography.titleLarge,
                        modifier = Modifier.semantics { heading() },
                    )
                }
                IconButton(
                    onClick = onDismiss,
                    modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp),
                ) {
                    Icon(RtrIcons.Close, contentDescription = "Close")
                }
            }

            Text(
                text = "Uses onboard train Wi-Fi (WIFIonICE) when connected, or matches your live GPS motion and nearby departure boards on-device.",
                style = MaterialTheme.typography.bodySmall,
                color = cs.onSurfaceVariant,
            )

            when {
                state.awaitingPermission -> {
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        color = rtr.cardAltSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Row(
                            modifier = Modifier.padding(12.dp),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Icon(
                                RtrIcons.MyLocation,
                                contentDescription = null,
                                tint = cs.primary,
                                modifier = Modifier.size(20.dp),
                            )
                            Text(
                                text = "Waiting for location permission to sample nearby trains…",
                                style = MaterialTheme.typography.bodySmall,
                                color = cs.onSurfaceVariant,
                            )
                        }
                    }
                }
                state.loading -> {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 20.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        CircularProgressIndicator(modifier = Modifier.size(24.dp), strokeWidth = 2.5.dp)
                        Spacer(Modifier.width(12.dp))
                        Text(
                            text = if (state.checkingOnboardWifi) {
                                strings.checkingOnboardWifiLabel
                            } else {
                                state.statusHint ?: "Acquiring GPS fix & checking nearby departures…"
                            },
                            style = MaterialTheme.typography.bodyMedium,
                            modifier = Modifier.weight(1f, fill = false),
                        )
                    }
                }
                state.error != null -> {
                    val containerColor = if (state.locationDisabled) rtr.warnContainer else rtr.badContainer
                    val contentColor = if (state.locationDisabled) rtr.onWarnContainer else rtr.onBadContainer
                    Surface(shape = RoundedCornerShape(RtrTokens.InnerCardRadius), color = containerColor, modifier = Modifier.fillMaxWidth()) {
                        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            if (state.locationDisabled) {
                                Text(
                                    text = "Device location is turned off",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = contentColor,
                                    fontWeight = FontWeight.Bold,
                                )
                            }
                            Text(state.error, style = MaterialTheme.typography.bodySmall, color = contentColor)
                        }
                    }
                }
                state.result != null -> {
                    val res = state.result
                    if (res.matchSource == ModeBMatchSource.WIFI_ON_ICE) {
                        val telemetry = res.onboardTelemetry
                        if (telemetry != null) {
                            OnboardTelemetryCard(telemetry = telemetry)
                        }

                        if (res.primaryMatch != null) {
                            Text("Best match", style = MaterialTheme.typography.titleSmall, color = rtr.good)
                            CandidateCard(
                                candidate = res.primaryMatch!!,
                                isPrimary = true,
                                isWifiOnIce = true,
                                onSelect = { onSelectCandidate(res.primaryMatch!!) },
                            )
                        } else {
                            val detectedLabel = telemetry?.trainLabel?.takeIf { it.isNotBlank() } ?: "onboard train"
                            Surface(
                                shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                                color = rtr.cardAltSurface,
                                border = BorderStroke(1.dp, rtr.cardBorder),
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Column(
                                    modifier = Modifier.padding(12.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                ) {
                                    Text(
                                        text = "Detected $detectedLabel via ${strings.wifiOnIceBadge}",
                                        style = MaterialTheme.typography.labelLarge,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                    Text(
                                        text = "No matching trip returned by routing server yet. Live onboard speed and stop info remain visible above.",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = cs.onSurfaceVariant,
                                    )
                                }
                            }
                        }
                    } else {
                        if (res.abstainReason != null) {
                            val (reasonTitle, reasonText) = when (res.abstainReason!!) {
                                AbstainReason.STATIONARY_AT_HUB -> "Waiting for train motion" to "You appear to be stationary (< 11 km/h) at or near a station. Board a moving train or pick a connection from the Planner."
                                AbstainReason.INSUFFICIENT_FIXES -> "Not enough GPS signal yet" to if (state.coarsePermissionOnly) {
                                    "Approximate location is enabled. Allow Precise location in App settings for faster train matching, or move closer to a window and scan again."
                                } else {
                                    "Could not get a usable GPS speed & heading fix yet. Move closer to a window or wait a moment, then scan again."
                                }
                                AbstainReason.NO_NEARBY_STATIONS -> "No nearby rail stations" to "No rail stations found within ${(res.searchedRadiusM / 1000.0).roundToInt()} km."
                                AbstainReason.NO_DEPARTURES -> "No matching departures" to "No recent departures matched nearby stations."
                                AbstainReason.LOW_CONFIDENCE -> "Couldn't confirm a single train" to "Confidence is too low to lock a single train (could be highway/non-rail motion or an ambiguous corridor)."
                            }
                            Surface(
                                shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                                color = rtr.warnContainer,
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Text(reasonTitle, style = MaterialTheme.typography.labelMedium, color = rtr.onWarnContainer, fontWeight = FontWeight.Bold)
                                    Text(reasonText, style = MaterialTheme.typography.bodySmall.tnum(), color = rtr.onWarnContainer)
                                }
                            }
                        }

                        if (res.primaryMatch != null) {
                            Text("Best match", style = MaterialTheme.typography.titleSmall, color = rtr.good)
                            CandidateCard(
                                candidate = res.primaryMatch!!,
                                isPrimary = true,
                                isWifiOnIce = false,
                                onSelect = { onSelectCandidate(res.primaryMatch!!) },
                            )
                        }
                    }

                    val others = if (res.primaryMatch != null) {
                        res.candidates.filter { it.departure.tripId != res.primaryMatch!!.departure.tripId }
                    } else {
                        res.candidates
                    }
                    if (others.isNotEmpty()) {
                        Text(
                            if (res.primaryMatch != null) "Other candidates" else "Possible candidates",
                            style = MaterialTheme.typography.titleSmall,
                        )
                        others.take(5).forEach { cand ->
                            CandidateCard(
                                candidate = cand,
                                isPrimary = false,
                                isWifiOnIce = res.matchSource == ModeBMatchSource.WIFI_ON_ICE,
                                onSelect = { onSelectCandidate(cand) },
                            )
                        }
                    }
                }
            }

            FilledTonalButton(
                onClick = onRetryIdentify,
                enabled = !state.loading && !state.awaitingPermission,
                contentPadding = RtrTokens.PrimaryButtonPadding,
                modifier = Modifier
                    .fillMaxWidth()
                    .defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
            ) {
                Icon(RtrIcons.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text("Scan again", maxLines = 1, softWrap = false)
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun OnboardTelemetryCard(
    telemetry: OnboardTrainTelemetry,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current

    Surface(
        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
        color = rtr.goodContainer.copy(alpha = if (rtr.isDark) 0.22f else 0.45f),
        border = BorderStroke(1.dp, rtr.good.copy(alpha = 0.5f)),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            FlowRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalArrangement = Arrangement.spacedBy(6.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Icon(
                        RtrIcons.Train,
                        contentDescription = null,
                        tint = rtr.good,
                        modifier = Modifier.size(18.dp),
                    )
                    Text(
                        text = strings.connectedToWifiOnIceTitle,
                        style = MaterialTheme.typography.titleSmall,
                        color = rtr.good,
                        fontWeight = FontWeight.Bold,
                    )
                }
                TonalBadge(strings.wifiOnIceBadge, BadgeTone.GOOD)
            }

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                if (telemetry.trainLabel.isNotBlank()) {
                    ProductPill(
                        routeShort = telemetry.trainLabel,
                        trainCat = telemetry.trainType,
                    )
                }
                telemetry.finalStationName?.takeIf { it.isNotBlank() }?.let { dest ->
                    Text(
                        text = "→ ${StationUtils.shortHubName(dest)}",
                        style = MaterialTheme.typography.titleSmall,
                    )
                }
                val unitDetails = listOfNotNull(
                    telemetry.tzn?.takeIf { it.isNotBlank() },
                    telemetry.series?.takeIf { it.isNotBlank() }?.let { "BR $it" },
                ).joinToString(" · ")
                if (unitDetails.isNotEmpty()) {
                    TonalBadge(unitDetails, BadgeTone.NEUTRAL)
                }
            }

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                telemetry.speedKmh?.let { kmh ->
                    TonalBadge(
                        text = "${kmh.roundToInt()} km/h",
                        tone = BadgeTone.BRAND,
                    )
                }
                val gpsLabel = when (telemetry.gpsValidity) {
                    OnboardGpsValidity.VALID -> "GPS: Valid"
                    OnboardGpsValidity.INVALID -> "GPS: Tunnel/Invalid"
                    OnboardGpsValidity.UNKNOWN -> "GPS: Unknown"
                }
                val gpsTone = when (telemetry.gpsValidity) {
                    OnboardGpsValidity.VALID -> BadgeTone.GOOD
                    OnboardGpsValidity.INVALID -> BadgeTone.MID
                    OnboardGpsValidity.UNKNOWN -> BadgeTone.NEUTRAL
                }
                TonalBadge(gpsLabel, gpsTone)

                val netLabel = when (telemetry.internetQuality) {
                    OnboardInternetQuality.HIGH -> "Wi-Fi: High"
                    OnboardInternetQuality.MEDIUM -> "Wi-Fi: Medium"
                    OnboardInternetQuality.LOW -> "Wi-Fi: Low"
                    OnboardInternetQuality.UNAVAILABLE -> "Wi-Fi: Offline"
                    OnboardInternetQuality.UNKNOWN -> "Wi-Fi: Unknown"
                }
                val netTone = when (telemetry.internetQuality) {
                    OnboardInternetQuality.HIGH, OnboardInternetQuality.MEDIUM -> BadgeTone.GOOD
                    OnboardInternetQuality.LOW -> BadgeTone.MID
                    OnboardInternetQuality.UNAVAILABLE -> BadgeTone.BAD
                    OnboardInternetQuality.UNKNOWN -> BadgeTone.NEUTRAL
                }
                TonalBadge(netLabel, netTone)
            }

            telemetry.nextStop?.let { next ->
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    itemVerticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Next stop: ${StationUtils.shortHubName(next.name)}",
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurface,
                        fontWeight = FontWeight.Medium,
                    )
                    next.delayMin?.let { d ->
                        TonalBadge(
                            text = if (d <= 0) "on time" else "+${d}m",
                            tone = if (d >= 10) BadgeTone.BAD else if (d >= 1) BadgeTone.MID else BadgeTone.GOOD,
                        )
                    }
                    next.track?.takeIf { it.isNotBlank() }?.let { tr ->
                        TrackBadge(tr, next.trackChanged)
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CandidateCard(
    candidate: TrainCandidateMatch,
    isPrimary: Boolean,
    isWifiOnIce: Boolean,
    onSelect: () -> Unit,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current
    val dep = candidate.departure
    val confPct = (candidate.confidence * 100.0).roundToInt()

    Surface(
        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
        color = if (isPrimary) cs.primaryContainer.copy(alpha = if (rtr.isDark) 0.24f else 0.35f) else rtr.cardAltSurface,
        border = BorderStroke(if (isPrimary) 1.5.dp else 1.dp, if (isPrimary) cs.primary else rtr.cardBorder),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            FlowRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalArrangement = Arrangement.spacedBy(6.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.padding(end = 8.dp),
                ) {
                    ProductPill(dep.routeShort, dep.trainCat)
                    Text(
                        text = "→ ${StationUtils.shortHubName(dep.terminusName)}",
                        style = MaterialTheme.typography.titleSmall,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    itemVerticalAlignment = Alignment.CenterVertically,
                ) {
                    if (isWifiOnIce) {
                        TonalBadge(
                            text = strings.wifiOnIceBadge,
                            tone = BadgeTone.GOOD,
                        )
                    }
                    TonalBadge(
                        text = "$confPct% match",
                        tone = if (confPct >= 65) BadgeTone.GOOD else BadgeTone.MID,
                    )
                }
            }

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "From ${StationUtils.shortHubName(candidate.station.name)}",
                    style = MaterialTheme.typography.bodySmall,
                )
                dep.nextStopName?.let { nextName ->
                    Text(
                        text = "Next: ${StationUtils.shortHubName(nextName)}",
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                    )
                }
                if (dep.depDelayMin != null) {
                    val d = dep.depDelayMin!!.roundToInt()
                    TonalBadge(
                        text = if (d <= 0) "on time" else "+${d}m",
                        tone = if (d >= 10) BadgeTone.BAD else if (d >= 1) BadgeTone.MID else BadgeTone.GOOD,
                    )
                }
                if (!dep.track.isNullOrBlank()) {
                    TrackBadge(dep.track!!, dep.trackChanged)
                }
            }

            Button(
                onClick = onSelect,
                contentPadding = RtrTokens.PrimaryButtonPadding,
                modifier = Modifier
                    .fillMaxWidth()
                    .defaultMinSize(minHeight = RtrTokens.PrimaryButtonMinHeight),
            ) {
                Text(
                    text = "Pin & track this train",
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}
