package de.rtr.mobile.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import de.rtr.mobile.data.ThemePreference
import de.rtr.mobile.domain.IcePortalProbeErrorKind
import de.rtr.mobile.domain.PlannerDomain
import de.rtr.mobile.domain.WalkPace
import de.rtr.mobile.network.EndpointDefaults
import kotlin.math.roundToInt
import de.rtr.mobile.ui.components.BadgeTone
import de.rtr.mobile.ui.components.TonalBadge
import de.rtr.mobile.ui.components.formatFeedAge
import de.rtr.mobile.ui.icons.RtrIcons
import de.rtr.mobile.ui.state.RtrAppController
import de.rtr.mobile.ui.state.RtrAppUiState
import de.rtr.mobile.ui.strings.LocalRtrStrings
import de.rtr.mobile.ui.theme.LocalRtrColors
import de.rtr.mobile.ui.theme.RtrTokens
import de.rtr.mobile.ui.theme.tnum

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SettingsPrivacyScreen(
    uiState: RtrAppUiState,
    controller: RtrAppController,
    modifier: Modifier = Modifier,
) {
    val rtr = LocalRtrColors.current
    val cs = MaterialTheme.colorScheme
    val strings = LocalRtrStrings.current
    val prefs = uiState.prefs
    val diag = uiState.healthDiagnostics
    val iceDiag = uiState.icePortalDiagnostics

    var urlInput by remember(prefs.endpointUrl) { mutableStateOf(prefs.endpointUrl) }
    val inlineValidationError = EndpointDefaults.validateEndpoint(urlInput, uiState.isDebug)
    var showLogs by remember { mutableStateOf(false) }

    val openBoardsActive = uiState.worldMeta?.sources?.openboards != null ||
        diag.health?.rt?.commercialGatedActive == true ||
        (uiState.liveOverlay?.lastRefreshSource?.contains("openboards", ignoreCase = true) == true)

    LazyColumn(
        contentPadding = PaddingValues(RtrTokens.ScreenPadding),
        verticalArrangement = Arrangement.spacedBy(RtrTokens.ScreenItemSpacing),
        modifier = modifier.fillMaxSize(),
    ) {
        item(key = "settings-header") {
            Text(strings.settingsTitle, style = MaterialTheme.typography.titleLarge)
        }

        // Server Endpoint & Live Diagnostics
        item(key = "endpoint-card") {
            Surface(
                shape = RoundedCornerShape(RtrTokens.CardRadius),
                color = rtr.cardSurface,
                border = BorderStroke(1.dp, rtr.cardBorder),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(RtrTokens.CardPadding),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(strings.serverEndpointTitle, style = MaterialTheme.typography.titleMedium)

                    OutlinedTextField(
                        value = urlInput,
                        onValueChange = { urlInput = it },
                        label = { Text("Server base URL") },
                        singleLine = true,
                        isError = inlineValidationError != null || uiState.endpointSaveError != null,
                        supportingText = (inlineValidationError ?: uiState.endpointSaveError ?: uiState.endpointSavedBanner)?.let { msg ->
                            {
                                val isErr = inlineValidationError != null || uiState.endpointSaveError != null
                                Text(msg, color = if (isErr) rtr.bad else rtr.good)
                            }
                        },
                        modifier = Modifier.fillMaxWidth(),
                    )

                    if (uiState.isDebug) {
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            FilterChip(
                                selected = urlInput.trim().trimEnd('/') == EndpointDefaults.DEBUG_TAILSCALE_URL,
                                onClick = {
                                    urlInput = EndpointDefaults.DEBUG_TAILSCALE_URL
                                    controller.saveEndpointUrl(EndpointDefaults.DEBUG_TAILSCALE_URL)
                                },
                                label = { Text("Tailscale (:8084)", maxLines = 1, softWrap = false) },
                            )
                            FilterChip(
                                selected = urlInput.trim().trimEnd('/') == EndpointDefaults.DEBUG_AVD_HOST_URL,
                                onClick = {
                                    urlInput = EndpointDefaults.DEBUG_AVD_HOST_URL
                                    controller.saveEndpointUrl(EndpointDefaults.DEBUG_AVD_HOST_URL)
                                },
                                label = { Text("AVD Host (10.0.2.2)", maxLines = 1, softWrap = false) },
                            )
                            FilterChip(
                                selected = urlInput.trim().trimEnd('/') == EndpointDefaults.DEBUG_LOCALHOST_URL,
                                onClick = {
                                    urlInput = EndpointDefaults.DEBUG_LOCALHOST_URL
                                    controller.saveEndpointUrl(EndpointDefaults.DEBUG_LOCALHOST_URL)
                                },
                                label = { Text("adb reverse (127.0.0.1)", maxLines = 1, softWrap = false) },
                            )
                        }
                    }

                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Button(
                            onClick = { controller.saveEndpointUrl(urlInput) },
                            enabled = inlineValidationError == null,
                            contentPadding = RtrTokens.SecondaryButtonPadding,
                            modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        ) {
                            Text("Save endpoint", maxLines = 1, softWrap = false)
                        }
                        FilledTonalButton(
                            onClick = { controller.runHealthCheck() },
                            enabled = !diag.checking,
                            contentPadding = RtrTokens.SecondaryButtonPadding,
                            modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        ) {
                            if (diag.checking) {
                                CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                                Spacer(Modifier.width(6.dp))
                            }
                            Text(strings.testConnectionCta, maxLines = 1, softWrap = false)
                        }
                    }

                    // Live /readyz & /api/health diagnostics summary
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        color = rtr.cardAltSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            if (diag.error != null) {
                                Text("Diagnostic error: ${diag.error}", style = MaterialTheme.typography.bodySmall, color = rtr.bad)
                            }
                            DiagKvRow(
                                label = "Latency",
                                value = diag.latencyMs?.let { "$it ms" } ?: "—",
                                valueWeight = FontWeight.Bold,
                            )
                            val rdy = diag.readyz?.ready ?: diag.health?.ready
                            val deg = diag.readyz?.degradedReason ?: diag.health?.degradedReason ?: "none"
                            DiagKvRow(
                                label = "Ready / Degraded",
                                value = "${if (rdy == true) "ready" else "not ready"} · $deg",
                                valueWeight = FontWeight.SemiBold,
                                valueColor = if (rdy == true) rtr.good else rtr.warn,
                            )
                            DiagKvRow(
                                label = "Build SHA",
                                value = diag.health?.buildSha ?: "—",
                                isMono = true,
                            )
                            val warming = diag.readyz?.forecastWarming ?: diag.health?.forecastWarming
                            DiagKvRow(
                                label = "Forecast warming",
                                value = when (warming) {
                                    true -> "warming"
                                    false -> "warm"
                                    null -> "—"
                                },
                            )
                            val srcs = diag.health?.sources ?: uiState.worldMeta?.sources
                            if (srcs != null) {
                                HorizontalDivider(color = rtr.subtleDivider)
                                fun feedLine(label: String, s: de.rtr.mobile.domain.LiveSourceFreshness): String {
                                    val status = if (s.fresh) "fresh" else "stale"
                                    val age = formatFeedAge(s.ts, uiState.planner.nowMs)
                                    val agePart = if (age.isBlank()) "no data" else age
                                    return "$label: $status ($agePart) · ${PlannerDomain.formatGroupedInt(s.matchedTrips ?: 0)} trips"
                                }
                                srcs.gtfsRt?.let { s ->
                                    Text(feedLine("GTFS-RT", s), style = MaterialTheme.typography.bodySmall.tnum())
                                }
                                srcs.openboards?.let { s ->
                                    Text(feedLine("OpenBoards", s), style = MaterialTheme.typography.bodySmall.tnum())
                                }
                                srcs.siri?.let { s ->
                                    Text(feedLine("SIRI-ET", s), style = MaterialTheme.typography.bodySmall.tnum())
                                }
                            }
                        }
                    }
                }
            }
        }

        // Onboard Train Wi-Fi (ICE Portal) Diagnostics
        item(key = "ice-portal-card") {
            val iceRes = iceDiag.result
            Surface(
                shape = RoundedCornerShape(RtrTokens.CardRadius),
                color = rtr.cardSurface,
                border = BorderStroke(1.dp, rtr.cardBorder),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(RtrTokens.CardPadding),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(RtrIcons.Train, contentDescription = null, tint = cs.primary, modifier = Modifier.size(18.dp))
                        Text(strings.icePortalTitle, style = MaterialTheme.typography.titleMedium)
                    }
                    Text(
                        text = "Probes https://iceportal.de directly over active Wi-Fi (bypasses VPN/Private DNS). Zero coordinates or raw payloads logged.",
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                    )
                    FilledTonalButton(
                        onClick = { controller.probeIcePortal() },
                        enabled = !iceDiag.checking,
                        contentPadding = RtrTokens.SecondaryButtonPadding,
                        modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                    ) {
                        if (iceDiag.checking) {
                            CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                            Spacer(Modifier.width(6.dp))
                        }
                        Text(strings.probeIcePortalCta, maxLines = 1, softWrap = false)
                    }
                    Surface(
                        shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                        color = rtr.cardAltSurface,
                        border = BorderStroke(1.dp, rtr.cardBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            val statusText = when {
                                iceDiag.checking -> "Checking…"
                                iceRes == null -> "Not tested"
                                iceRes.connected -> "Connected"
                                iceRes.errorKind == IcePortalProbeErrorKind.NO_WIFI_NETWORK -> "Not on train Wi-Fi"
                                else -> "Unavailable"
                            }
                            val statusColor = when {
                                iceDiag.checking || iceRes == null -> cs.onSurfaceVariant
                                iceRes.connected -> rtr.good
                                iceRes.errorKind == IcePortalProbeErrorKind.NO_WIFI_NETWORK -> rtr.warn
                                else -> rtr.bad
                            }
                            DiagKvRow(
                                label = "Status",
                                value = statusText,
                                valueWeight = FontWeight.SemiBold,
                                valueColor = statusColor,
                            )
                            DiagKvRow(
                                label = "Wi-Fi binding",
                                value = when {
                                    iceRes == null -> "—"
                                    iceRes.wifiBound -> "Bound to TRANSPORT_WIFI"
                                    else -> "No Wi-Fi network"
                                },
                            )
                            DiagKvRow(
                                label = "Latency",
                                value = iceRes?.let { "${it.latencyMs} ms" } ?: "—",
                                valueWeight = FontWeight.Bold,
                            )
                            iceRes?.errorKind?.let { errKind ->
                                DiagKvRow(
                                    label = "Error class",
                                    value = "${errKind.name}${iceRes.httpStatus?.let { " (HTTP $it)" }.orEmpty()}",
                                    valueColor = if (errKind == IcePortalProbeErrorKind.NO_WIFI_NETWORK) rtr.warn else rtr.bad,
                                    isMono = true,
                                )
                            }
                            iceRes?.telemetry?.let { t ->
                                HorizontalDivider(color = rtr.subtleDivider)
                                val trainTzn = buildString {
                                    append(t.trainLabel.ifBlank { "—" })
                                    t.tzn?.takeIf { it.isNotBlank() }?.let { append(" · $it") }
                                    t.series?.takeIf { it.isNotBlank() }?.let { append(" (BR $it)") }
                                }
                                DiagKvRow(
                                    label = "Train / TZN",
                                    value = trainTzn,
                                    valueWeight = FontWeight.SemiBold,
                                )
                                DiagKvRow(
                                    label = "Speed",
                                    value = t.speedKmh?.let { "${it.roundToInt()} km/h" } ?: "—",
                                    valueWeight = FontWeight.Bold,
                                )
                                val nextStopStr = t.nextStop?.let { ns ->
                                    buildString {
                                        append(ns.name)
                                        ns.delayMin?.let { d ->
                                            append(if (d <= 0) " (on time)" else " (+${d}m)")
                                        }
                                        ns.track?.takeIf { it.isNotBlank() }?.let { tr ->
                                            append(" · Gl. $tr")
                                        }
                                    }
                                } ?: "—"
                                DiagKvRow(
                                    label = "Next stop",
                                    value = nextStopStr,
                                )
                                DiagKvRow(
                                    label = "Onboard GPS / Wi-Fi",
                                    value = "GPS ${t.gpsValidity.name} · Net ${t.internetQuality.name}",
                                )
                            }
                        }
                    }
                }
            }
        }

        // Appearance & Defaults
        item(key = "appearance-card") {
            Surface(
                shape = RoundedCornerShape(RtrTokens.CardRadius),
                color = rtr.cardSurface,
                border = BorderStroke(1.dp, rtr.cardBorder),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Text("Appearance & Defaults", style = MaterialTheme.typography.titleMedium)

                    Text("Theme", style = MaterialTheme.typography.titleSmall)
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        ThemePreference.entries.forEach { theme ->
                            val selected = prefs.theme == theme
                            FilterChip(
                                selected = selected,
                                onClick = { controller.setThemePreference(theme) },
                                leadingIcon = if (selected) {
                                    { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                                } else null,
                                label = {
                                    Text(
                                        theme.name.lowercase().replaceFirstChar { it.uppercase() },
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                },
                            )
                        }
                    }

                    Text("Default walk pace", style = MaterialTheme.typography.titleSmall)
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        WalkPace.entries.forEach { wp ->
                            val selected = prefs.defaultWalkPace == wp
                            FilterChip(
                                selected = selected,
                                onClick = { controller.setDefaultWalkPace(wp) },
                                leadingIcon = if (selected) {
                                    { Icon(RtrIcons.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                                } else null,
                                label = {
                                    Text(
                                        when (wp) {
                                            WalkPace.FAST -> "Fast"
                                            WalkPace.NORMAL -> "Normal"
                                            WalkPace.RELAXED3 -> "+3m"
                                            WalkPace.RELAXED5 -> "+5m"
                                        },
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                },
                            )
                        }
                    }

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { controller.setShowBoardingTips(!prefs.showBoardingTips) }
                            .padding(vertical = 2.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            "Show boarding position tips",
                            style = MaterialTheme.typography.bodyMedium,
                            modifier = Modifier.weight(1f).padding(end = 12.dp),
                        )
                        Switch(
                            checked = prefs.showBoardingTips,
                            onCheckedChange = { controller.setShowBoardingTips(it) },
                        )
                    }

                    if (prefs.savedCorridors.isNotEmpty()) {
                        HorizontalDivider(color = rtr.subtleDivider)
                        Text("Saved commute corridors", style = MaterialTheme.typography.titleSmall)
                        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            prefs.savedCorridors.forEach { corr ->
                                val fullRoute = "${corr.fromName} → ${corr.toName}"
                                Surface(
                                    onClick = { controller.launchCorridor(corr, reverse = false) },
                                    shape = RoundedCornerShape(RtrTokens.InnerCardRadius),
                                    color = cs.secondaryContainer.copy(alpha = if (rtr.isDark) 0.45f else 0.65f),
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(start = 12.dp, end = 4.dp, top = 4.dp, bottom = 4.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Column(modifier = Modifier.weight(1f)) {
                                            Text(
                                                text = corr.label,
                                                style = MaterialTheme.typography.bodyMedium,
                                                fontWeight = FontWeight.SemiBold,
                                                color = cs.onSecondaryContainer,
                                            )
                                            if (corr.label != fullRoute) {
                                                Text(
                                                    text = fullRoute,
                                                    style = MaterialTheme.typography.bodySmall,
                                                    color = cs.onSecondaryContainer.copy(alpha = 0.78f),
                                                )
                                            }
                                        }
                                        IconButton(
                                            onClick = { controller.deleteCorridor(corr.id) },
                                            modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp),
                                        ) {
                                            Icon(
                                                RtrIcons.Close,
                                                contentDescription = "Delete ${corr.label}",
                                                modifier = Modifier.size(18.dp),
                                                tint = cs.onSecondaryContainer,
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (prefs.hubWalks.isNotEmpty()) {
                        HorizontalDivider(color = rtr.subtleDivider)
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "Saved hub walk overrides",
                                style = MaterialTheme.typography.titleSmall,
                                modifier = Modifier.weight(1f).padding(end = 8.dp),
                            )
                            TextButton(onClick = { controller.clearAllHubWalks() }) {
                                Text("Clear all", maxLines = 1, softWrap = false)
                            }
                        }
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            prefs.hubWalks.forEach { (key, item) ->
                                FilterChip(
                                    selected = true,
                                    onClick = { controller.resetHubWalk(key) },
                                    trailingIcon = { Icon(RtrIcons.Close, contentDescription = "Remove ${item.label}", modifier = Modifier.size(14.dp)) },
                                    label = {
                                        Text(
                                            text = "${item.label}: ${item.walkMin}m",
                                            style = MaterialTheme.typography.labelMedium.tnum(),
                                            maxLines = 1,
                                            softWrap = false,
                                        )
                                    },
                                )
                            }
                        }
                    }
                }
            }
        }

        // Privacy, Location & Cache Controls
        item(key = "privacy-card") {
            Surface(
                shape = RoundedCornerShape(RtrTokens.CardRadius),
                color = rtr.cardSurface,
                border = BorderStroke(1.dp, rtr.cardBorder),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(RtrTokens.CardPadding),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(RtrIcons.Shield, contentDescription = null, tint = cs.primary, modifier = Modifier.size(18.dp))
                        Text("Privacy & On-Device GPS", style = MaterialTheme.typography.titleMedium)
                    }
                    Text(
                        text = strings.privacyStatement,
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                    )
                    if (uiState.cacheClearedBanner != null) {
                        TonalBadge(uiState.cacheClearedBanner, BadgeTone.GOOD)
                    }
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        OutlinedButton(
                            onClick = { controller.clearOfflineCache() },
                            contentPadding = RtrTokens.SecondaryButtonPadding,
                            modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        ) {
                            Text("Clear cached data", maxLines = 1, softWrap = false)
                        }
                        OutlinedButton(
                            onClick = { showLogs = !showLogs },
                            contentPadding = RtrTokens.SecondaryButtonPadding,
                            modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                        ) {
                            Text(
                                text = if (showLogs) "Hide diagnostic log" else "View diagnostic log (${uiState.diagnosticEntries.size})",
                                style = MaterialTheme.typography.labelLarge.tnum(),
                                maxLines = 1,
                                softWrap = false,
                            )
                        }
                        if (uiState.tracking != null) {
                            OutlinedButton(
                                onClick = { controller.stopTracking() },
                                colors = ButtonDefaults.outlinedButtonColors(contentColor = rtr.bad),
                                contentPadding = RtrTokens.SecondaryButtonPadding,
                                modifier = Modifier.defaultMinSize(minHeight = RtrTokens.SecondaryButtonMinHeight),
                            ) {
                                Text("Stop GPS tracking", maxLines = 1, softWrap = false)
                            }
                        }
                    }

                    if (showLogs) {
                        Surface(
                            shape = RoundedCornerShape(RtrTokens.StripRadius),
                            color = rtr.cardAltSurface,
                            border = BorderStroke(1.dp, rtr.cardBorder),
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Column(
                                modifier = Modifier.padding(10.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(
                                        text = "Redacted logs (zero coords/PII)",
                                        style = MaterialTheme.typography.labelSmall,
                                        modifier = Modifier.weight(1f).padding(end = 8.dp),
                                    )
                                    TextButton(onClick = { controller.clearDiagnosticLogs() }) {
                                        Text("Clear", maxLines = 1, softWrap = false)
                                    }
                                }
                                if (uiState.diagnosticEntries.isEmpty()) {
                                    Text("No diagnostic entries recorded.", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                                } else {
                                    uiState.diagnosticEntries.takeLast(25).reversed().forEach { entry ->
                                        Text(
                                            text = "[${entry.category.name}] ${entry.summary}",
                                            style = MaterialTheme.typography.bodySmall,
                                            fontFamily = FontFamily.Monospace,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Legal Disclaimer, Attributions & Conditional OpenBoards Notice
        item(key = "attributions-card") {
            Surface(
                shape = RoundedCornerShape(RtrTokens.CardRadius),
                color = rtr.cardSurface,
                border = BorderStroke(1.dp, rtr.cardBorder),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(RtrTokens.CardPadding),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(RtrIcons.Info, contentDescription = null, tint = cs.primary, modifier = Modifier.size(18.dp))
                        Text(strings.nonAffiliationTitle, style = MaterialTheme.typography.titleMedium)
                    }
                    Text(
                        text = strings.nonAffiliationBody,
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                    )

                    if (openBoardsActive) {
                        Surface(
                            shape = RoundedCornerShape(RtrTokens.StripRadius),
                            color = rtr.warnContainer,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                text = strings.openBoardsNotice,
                                style = MaterialTheme.typography.bodySmall,
                                color = rtr.onWarnContainer,
                                modifier = Modifier.padding(10.dp),
                            )
                        }
                    }

                    HorizontalDivider(color = rtr.subtleDivider)
                    Text("Third-Party Data Attributions", style = MaterialTheme.typography.titleSmall)
                    val attributions = listOf(
                        "• DELFI e.V. / gtfs.de (static GTFS fv_free.zip, rv_free.zip, pathways/levels): CC BY 4.0",
                        "• DELFI e.V. / realtime.gtfs.de (realtime-free.pb): CC BY-SA 4.0 (Share-Alike)",
                        "• piebro/deutsche-bahn-data (DB IRIS archive): CC BY 4.0 (piebro & Deutsche Bahn AG)",
                        "• trainline-eu/stations & © OpenStreetMap contributors: ODbL v1.0 (Share-Alike)",
                        "• DB InfraGO OpenStation NeTEx: CC0 1.0 Public Domain",
                        "• has-a.name SIRI-ET feed: CC BY 4.0",
                        "• DB OpenBoards API (open-boards/v1, when active): DB Web Bahnhofstafel Terms (WBT) — non-commercial restriction without written DB permission",
                    )
                    attributions.forEach { line ->
                        Text(line, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun DiagKvRow(
    label: String,
    value: String,
    valueWeight: FontWeight = FontWeight.Normal,
    valueColor: Color = MaterialTheme.colorScheme.onSurface,
    isMono: Boolean = false,
) {
    val cs = MaterialTheme.colorScheme
    FlowRow(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalArrangement = Arrangement.spacedBy(2.dp),
        itemVerticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = cs.onSurfaceVariant,
            modifier = Modifier.padding(end = 8.dp),
        )
        Text(
            text = value,
            style = MaterialTheme.typography.bodySmall.tnum().copy(
                fontFamily = if (isMono) FontFamily.Monospace else FontFamily.SansSerif,
            ),
            fontWeight = valueWeight,
            color = valueColor,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
