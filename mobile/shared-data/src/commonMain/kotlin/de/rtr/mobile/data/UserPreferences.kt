package de.rtr.mobile.data

import androidx.datastore.core.DataStore
import androidx.datastore.core.okio.OkioStorage
import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.PreferencesSerializer
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import de.rtr.mobile.domain.HubWalkOverride
import de.rtr.mobile.domain.PlannerSearch
import de.rtr.mobile.domain.SavedCorridor
import de.rtr.mobile.domain.WalkPace
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import okio.FileSystem
import okio.Path

enum class ThemePreference(val wireValue: String) {
    SYSTEM("system"),
    LIGHT("light"),
    DARK("dark");

    companion object {
        fun fromWire(v: String?): ThemePreference =
            entries.firstOrNull { it.wireValue == v } ?: SYSTEM
    }
}

@Serializable
data class RecentSearchEntry(
    val from: String,
    val to: String,
)

/**
 * Active pinned trip metadata for process-death resume banner.
 * Strictly NEVER stores raw GPS coordinates (`lat`, `lon`, `speed`, `bearing`, `accuracy`).
 */
@Serializable
data class PinnedTripMetadata(
    val tripId: String,
    val date: String,
    val depId: String? = null,
    val fromId: String? = null,
    val toId: String? = null,
    val routeTitle: String = "",
)

data class UserPreferencesState(
    val endpointUrl: String,
    val theme: ThemePreference = ThemePreference.SYSTEM,
    val defaultWalkPace: WalkPace = WalkPace.NORMAL,
    val showBoardingTips: Boolean = true,
    val hubWalks: Map<String, HubWalkOverride> = emptyMap(),
    val recentSearches: List<RecentSearchEntry> = emptyList(),
    val lastSearch: PlannerSearch? = null,
    val gpsConsentAcknowledged: Boolean = false,
    val pinnedTrip: PinnedTripMetadata? = null,
    val savedCorridors: List<SavedCorridor> = emptyList(),
)

class UserPreferencesRepository(
    private val dataStore: DataStore<Preferences>,
    private val isDebug: Boolean,
    private val json: Json = DataJson,
) {
    companion object {
        const val DEBUG_DEFAULT_ENDPOINT = "http://100.83.241.12:8084"
        const val RELEASE_DEFAULT_ENDPOINT = "https://"
        const val MAX_SAVED_CORRIDORS = 6
        private const val MAX_RECENT_SEARCHES = 10

        val DataJson: Json = Json {
            ignoreUnknownKeys = true
            isLenient = false
        }

        private val KEY_ENDPOINT_URL = stringPreferencesKey("endpoint_url")
        private val KEY_THEME = stringPreferencesKey("theme_mode")
        private val KEY_WALK_PACE = stringPreferencesKey("default_walk_pace")
        private val KEY_BOARDING_TIPS = booleanPreferencesKey("show_boarding_tips")
        private val KEY_HUB_WALKS = stringPreferencesKey("hub_walks_json")
        private val KEY_RECENT_SEARCHES = stringPreferencesKey("recent_searches_json")
        private val KEY_LAST_SEARCH = stringPreferencesKey("last_search_json")
        private val KEY_GPS_CONSENT = booleanPreferencesKey("gps_consent_acknowledged")
        private val KEY_PINNED_TRIP = stringPreferencesKey("active_pinned_trip_json")
        private val KEY_SAVED_CORRIDORS = stringPreferencesKey("saved_corridors_json")

        fun createDataStore(
            fileSystem: FileSystem = FileSystem.SYSTEM,
            scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.Default),
            producePath: () -> Path,
        ): DataStore<Preferences> = PreferenceDataStoreFactory.create(
            storage = OkioStorage(
                fileSystem = fileSystem,
                serializer = PreferencesSerializer,
                producePath = producePath,
            ),
            scope = scope,
        )

        fun defaultEndpoint(isDebug: Boolean): String =
            if (isDebug) DEBUG_DEFAULT_ENDPOINT else RELEASE_DEFAULT_ENDPOINT

        fun validateEndpoint(raw: String, isDebug: Boolean): String? {
            val trimmed = raw.trim().trimEnd('/')
            if (trimmed.isEmpty()) return "Server URL cannot be empty."
            val lower = trimmed.lowercase()
            return if (isDebug) {
                if (!lower.startsWith("https://") && !lower.startsWith("http://")) {
                    "URL must start with https:// or http://"
                } else null
            } else {
                if (!lower.startsWith("https://")) {
                    "Release builds require HTTPS (cleartext http:// is disabled)."
                } else null
            }
        }
    }

    val stateFlow: Flow<UserPreferencesState> = dataStore.data.map { prefs ->
        val rawUrl = prefs[KEY_ENDPOINT_URL]?.trim()?.trimEnd('/')
        val effectiveUrl = if (rawUrl != null && validateEndpoint(rawUrl, isDebug) == null) {
            rawUrl
        } else {
            defaultEndpoint(isDebug)
        }
        val hubWalks = prefs[KEY_HUB_WALKS]?.let { raw ->
            runCatching { json.decodeFromString<Map<String, HubWalkOverride>>(raw) }.getOrNull()
        } ?: emptyMap()
        val recents = prefs[KEY_RECENT_SEARCHES]?.let { raw ->
            runCatching { json.decodeFromString<List<RecentSearchEntry>>(raw) }.getOrNull()
        } ?: emptyList()
        val lastSearch = prefs[KEY_LAST_SEARCH]?.let { raw ->
            runCatching { json.decodeFromString<PlannerSearch>(raw) }.getOrNull()
        }
        val pinned = prefs[KEY_PINNED_TRIP]?.let { raw ->
            runCatching { json.decodeFromString<PinnedTripMetadata>(raw) }.getOrNull()
        }
        val corridors = prefs[KEY_SAVED_CORRIDORS]?.let { raw ->
            runCatching { json.decodeFromString<List<SavedCorridor>>(raw) }.getOrNull()
        } ?: emptyList()
        UserPreferencesState(
            endpointUrl = effectiveUrl,
            theme = ThemePreference.fromWire(prefs[KEY_THEME]),
            defaultWalkPace = WalkPace.fromWire(prefs[KEY_WALK_PACE]),
            showBoardingTips = prefs[KEY_BOARDING_TIPS] ?: true,
            hubWalks = hubWalks,
            recentSearches = recents,
            lastSearch = lastSearch,
            gpsConsentAcknowledged = prefs[KEY_GPS_CONSENT] ?: false,
            pinnedTrip = pinned,
            savedCorridors = corridors,
        )
    }

    /** Returns null on success or an inline validation error if invalid (e.g. `http://` in release). */
    suspend fun setEndpointUrl(rawUrl: String): String? {
        val err = validateEndpoint(rawUrl, isDebug)
        if (err != null) return err
        val normalized = rawUrl.trim().trimEnd('/')
        dataStore.edit { it[KEY_ENDPOINT_URL] = normalized }
        return null
    }

    suspend fun setTheme(theme: ThemePreference) {
        dataStore.edit { it[KEY_THEME] = theme.wireValue }
    }

    suspend fun setDefaultWalkPace(pace: WalkPace) {
        dataStore.edit { it[KEY_WALK_PACE] = pace.wireValue }
    }

    suspend fun setShowBoardingTips(enabled: Boolean) {
        dataStore.edit { it[KEY_BOARDING_TIPS] = enabled }
    }

    suspend fun setHubWalk(key: String, walkMin: Int, label: String) {
        val clamped = walkMin.coerceIn(2, 45)
        dataStore.edit { prefs ->
            val current = prefs[KEY_HUB_WALKS]?.let {
                runCatching { json.decodeFromString<Map<String, HubWalkOverride>>(it) }.getOrNull()
            }?.toMutableMap() ?: LinkedHashMap()
            current[key] = HubWalkOverride(walkMin = clamped, label = label.ifBlank { key })
            prefs[KEY_HUB_WALKS] = json.encodeToString(current)
        }
    }

    suspend fun removeHubWalk(key: String) {
        dataStore.edit { prefs ->
            val current = prefs[KEY_HUB_WALKS]?.let {
                runCatching { json.decodeFromString<Map<String, HubWalkOverride>>(it) }.getOrNull()
            }?.toMutableMap() ?: return@edit
            current.remove(key)
            if (current.isEmpty()) {
                prefs.remove(KEY_HUB_WALKS)
            } else {
                prefs[KEY_HUB_WALKS] = json.encodeToString(current)
            }
        }
    }

    suspend fun clearHubWalks() {
        dataStore.edit { it.remove(KEY_HUB_WALKS) }
    }

    suspend fun recordRecentSearch(from: String, to: String) {
        val cleanFrom = from.trim()
        val cleanTo = to.trim()
        if (cleanFrom.isEmpty() || cleanTo.isEmpty() || cleanFrom.equals(cleanTo, ignoreCase = true)) return
        dataStore.edit { prefs ->
            val existing = prefs[KEY_RECENT_SEARCHES]?.let {
                runCatching { json.decodeFromString<List<RecentSearchEntry>>(it) }.getOrNull()
            } ?: emptyList()
            val entry = RecentSearchEntry(cleanFrom, cleanTo)
            val updated = (listOf(entry) + existing.filterNot {
                it.from.equals(cleanFrom, ignoreCase = true) && it.to.equals(cleanTo, ignoreCase = true)
            }).take(MAX_RECENT_SEARCHES)
            prefs[KEY_RECENT_SEARCHES] = json.encodeToString(updated)
        }
    }

    suspend fun saveLastSearch(search: PlannerSearch?) {
        dataStore.edit { prefs ->
            if (search == null) {
                prefs.remove(KEY_LAST_SEARCH)
            } else {
                prefs[KEY_LAST_SEARCH] = json.encodeToString(search)
            }
        }
    }

    suspend fun setGpsConsentAcknowledged(acknowledged: Boolean) {
        dataStore.edit { it[KEY_GPS_CONSENT] = acknowledged }
    }

    suspend fun setPinnedTrip(pinned: PinnedTripMetadata?) {
        dataStore.edit { prefs ->
            if (pinned == null) {
                prefs.remove(KEY_PINNED_TRIP)
            } else {
                prefs[KEY_PINNED_TRIP] = json.encodeToString(pinned)
            }
        }
    }

    suspend fun upsertSavedCorridor(corridor: SavedCorridor) {
        val cleanFrom = corridor.fromName.trim()
        val cleanTo = corridor.toName.trim()
        if (cleanFrom.isEmpty() || cleanTo.isEmpty() || cleanFrom.equals(cleanTo, ignoreCase = true)) return
        val cleanCorridor = corridor.copy(
            id = corridor.id.ifBlank { SavedCorridor.buildId(cleanFrom, cleanTo) },
            label = corridor.label.trim().ifBlank { "$cleanFrom → $cleanTo" },
            fromName = cleanFrom,
            toName = cleanTo,
        )
        dataStore.edit { prefs ->
            val current = prefs[KEY_SAVED_CORRIDORS]?.let {
                runCatching { json.decodeFromString<List<SavedCorridor>>(it) }.getOrNull()
            } ?: emptyList()
            val updated = (listOf(cleanCorridor) + current.filterNot { it.id == cleanCorridor.id })
                .take(MAX_SAVED_CORRIDORS)
            prefs[KEY_SAVED_CORRIDORS] = json.encodeToString(updated)
        }
    }

    suspend fun deleteSavedCorridor(id: String) {
        dataStore.edit { prefs ->
            val current = prefs[KEY_SAVED_CORRIDORS]?.let {
                runCatching { json.decodeFromString<List<SavedCorridor>>(it) }.getOrNull()
            } ?: return@edit
            val updated = current.filterNot { it.id == id }
            if (updated.isEmpty()) {
                prefs.remove(KEY_SAVED_CORRIDORS)
            } else {
                prefs[KEY_SAVED_CORRIDORS] = json.encodeToString(updated)
            }
        }
    }

    suspend fun reorderSavedCorridors(orderedIds: List<String>) {
        dataStore.edit { prefs ->
            val current = prefs[KEY_SAVED_CORRIDORS]?.let {
                runCatching { json.decodeFromString<List<SavedCorridor>>(it) }.getOrNull()
            } ?: return@edit
            val byId = current.associateBy { it.id }
            val reordered = orderedIds.mapNotNull { byId[it] } +
                current.filterNot { it.id in orderedIds }
            prefs[KEY_SAVED_CORRIDORS] = json.encodeToString(reordered.take(MAX_SAVED_CORRIDORS))
        }
    }

    suspend fun clearSavedCorridors() {
        dataStore.edit { it.remove(KEY_SAVED_CORRIDORS) }
    }

    suspend fun clearAll() {
        dataStore.edit { it.clear() }
    }
}
