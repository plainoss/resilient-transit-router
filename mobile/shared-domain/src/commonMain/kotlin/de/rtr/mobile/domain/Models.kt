package de.rtr.mobile.domain

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
enum class TicketMode(val wireValue: String, val label: String) {
    @SerialName("flex")
    FLEX("flex", "Flexpreis / BahnCard"),

    @SerialName("sparpreis")
    SPARPREIS("sparpreis", "Sparpreis (Zugbindung)"),

    @SerialName("regional")
    REGIONAL("regional", "Deutschlandticket (RE/RB/S)");

    companion object {
        fun fromWire(value: String?): TicketMode =
            entries.firstOrNull { it.wireValue == value } ?: FLEX
    }
}

@Serializable
enum class TimeMode(val wireValue: String) {
    @SerialName("dep")
    DEP("dep"),

    @SerialName("arr")
    ARR("arr");

    companion object {
        fun fromWire(value: String?): TimeMode =
            entries.firstOrNull { it.wireValue == value } ?: DEP
    }
}

@Serializable
enum class SortMode(val wireValue: String) {
    @SerialName("time")
    TIME("time"),

    @SerialName("best")
    BEST("best");

    companion object {
        fun fromWire(value: String?): SortMode =
            entries.firstOrNull { it.wireValue == value } ?: TIME
    }
}

@Serializable
enum class StylePreset(
    val wireValue: String,
    val theta: Double,
    val missPenalty: Int,
    val label: String,
) {
    @SerialName("fast")
    FAST("fast", 0.005, 2, "Speed-first"),

    @SerialName("balanced")
    BALANCED("balanced", 0.025, 10, "Balanced"),

    @SerialName("safe")
    SAFE("safe", 0.06, 25, "Play safe");

    companion object {
        fun fromWire(value: String?): StylePreset =
            entries.firstOrNull { it.wireValue == value } ?: BALANCED
    }
}

@Serializable
enum class WalkPace(val wireValue: String, val label: String) {
    @SerialName("fast")
    FAST("fast", "Fast"),

    @SerialName("normal")
    NORMAL("normal", "Normal"),

    @SerialName("relaxed3")
    RELAXED3("relaxed3", "Relaxed (+3m)"),

    @SerialName("relaxed5")
    RELAXED5("relaxed5", "Extra time (+5m)");

    companion object {
        fun fromWire(value: String?): WalkPace =
            entries.firstOrNull { it.wireValue == value } ?: NORMAL
    }
}

@Serializable
enum class ForecastStatus(val wireValue: String) {
    @SerialName("full")
    FULL("full"),

    @SerialName("partial")
    PARTIAL("partial"),

    @SerialName("completed")
    COMPLETED("completed"),

    @SerialName("in_progress")
    IN_PROGRESS("in_progress"),

    @SerialName("beyond_horizon")
    BEYOND_HORIZON("beyond_horizon"),

    @SerialName("not_covered")
    NOT_COVERED("not_covered"),

    @SerialName("warming")
    WARMING("warming"),

    @SerialName("model_unavailable")
    MODEL_UNAVAILABLE("model_unavailable");
}

@Serializable
enum class LegForecastReason(val wireValue: String) {
    @SerialName("completed")
    COMPLETED("completed"),

    @SerialName("beyond_horizon")
    BEYOND_HORIZON("beyond_horizon"),

    @SerialName("not_covered")
    NOT_COVERED("not_covered"),

    @SerialName("warming")
    WARMING("warming"),

    @SerialName("model_unavailable")
    MODEL_UNAVAILABLE("model_unavailable");
}

@Serializable
enum class BoardingBucket(val wireValue: String) {
    @SerialName("front")
    FRONT("front"),

    @SerialName("middle")
    MIDDLE("middle"),

    @SerialName("back")
    BACK("back");
}

@Serializable
enum class BoardingTier(val wireValue: String) {
    @SerialName("tier_a")
    TIER_A("tier_a"),

    @SerialName("tier_b")
    TIER_B("tier_b"),

    @SerialName("tier_c")
    TIER_C("tier_c");
}

@Serializable
data class HubWalkOverride(
    val walkMin: Int,
    val label: String,
)

@Serializable
data class SimOverride(
    val delayMin: Int,
    val canceled: Boolean,
)

@Serializable
data class PlannerSearch(
    val from: String? = null,
    val to: String? = null,
    val date: String? = null,
    val time: String? = null,
    val timeMode: TimeMode? = null,
    val mode: TicketMode? = null,
    val transfers: Int? = null,
    val walk: Int? = null,
    val pace: WalkPace? = null,
    val style: StylePreset? = null,
    val theta: Double? = null,
    val miss: Int? = null,
    val sort: SortMode? = null,
    val pareto: Boolean? = null,
    val fastest: Boolean? = null,
    val chart: Boolean? = null,
    val shadows: Boolean? = null,
    val winStart: Int? = null,
    val winSpan: Int? = null,
    val sim: String? = null,
)

@Serializable
data class Generations(
    val timetable: Long = 0,
    val overlay: Long = 0,
    val forecast: Long = 0,
)

@Serializable
data class LiveSourceFreshness(
    val fresh: Boolean = false,
    val ts: Long = 0,
    @SerialName("matched_trips")
    val matchedTrips: Int? = null,
    val degraded: Boolean? = null,
    @SerialName("circuit_open")
    val circuitOpen: Boolean? = null,
)

@Serializable
data class LiveSourcesMap(
    @SerialName("gtfs_rt")
    val gtfsRt: LiveSourceFreshness? = null,
    val openboards: LiveSourceFreshness? = null,
    val siri: LiveSourceFreshness? = null,
)

@Serializable
data class WorldEventSnapshot(
    @SerialName("boot_id")
    val bootId: String,
    @SerialName("tt_gen")
    val ttGen: Long,
    @SerialName("overlay_gen")
    val overlayGen: Long,
    @SerialName("forecast_gen")
    val forecastGen: Long,
    @SerialName("calib_wal_offset")
    val calibWalOffset: Long = 0,
    @SerialName("health_rev")
    val healthRev: Long = 0,
    @SerialName("server_ts")
    val serverTs: Long = 0,
    @SerialName("berlin_date")
    val berlinDate: String = "",
    @SerialName("feed_ts")
    val feedTs: Long = 0,
    @SerialName("rt_changed_ts")
    val rtChangedTs: Long = 0,
    @SerialName("matched_trips")
    val matchedTrips: Int = 0,
    @SerialName("delayed_trips")
    val delayedTrips: Int = 0,
    @SerialName("canceled_trips")
    val canceledTrips: Int = 0,
    val source: String = "none",
    val ready: Boolean = false,
    val degraded: Boolean = false,
    @SerialName("degraded_reason")
    val degradedReason: String = "none",
    @SerialName("degraded_flags")
    val degradedFlags: List<String> = emptyList(),
    @SerialName("forecast_warming")
    val forecastWarming: Boolean = false,
    val sources: LiveSourcesMap = LiveSourcesMap(),
    @SerialName("refresh_in_flight")
    val refreshInFlight: Boolean = false,
    @SerialName("last_refresh_seq")
    val lastRefreshSeq: Long = 0,
    @SerialName("last_refresh_outcome")
    val lastRefreshOutcome: String = "idle",
)

@Serializable
data class LiveOverlay(
    @SerialName("date_str")
    val dateStr: String? = null,
    @SerialName("feed_timestamp")
    val feedTimestamp: Long = 0,
    @SerialName("total_entities")
    val totalEntities: Int = 0,
    @SerialName("matched_trips")
    val matchedTrips: Int = 0,
    @SerialName("delayed_trips")
    val delayedTrips: Int = 0,
    @SerialName("canceled_trips")
    val canceledTrips: Int = 0,
    @SerialName("last_refresh_source")
    val lastRefreshSource: String = "none",
    @SerialName("simulated_trip_ids")
    val simulatedTripIds: List<String> = emptyList(),
)

@Serializable
data class RtRefreshResponse(
    val status: String,
    val triggered: Boolean,
    @SerialName("already_pending")
    val alreadyPending: Boolean? = null,
    @SerialName("refresh_seq")
    val refreshSeq: Long? = null,
    val generations: Generations? = null,
    @SerialName("feed_timestamp")
    val feedTimestamp: Long = 0,
    @SerialName("total_entities")
    val totalEntities: Int = 0,
    @SerialName("matched_trips")
    val matchedTrips: Int = 0,
    @SerialName("delayed_trips")
    val delayedTrips: Int = 0,
    @SerialName("canceled_trips")
    val canceledTrips: Int = 0,
    @SerialName("last_refresh_source")
    val lastRefreshSource: String = "none",
    @SerialName("simulated_trip_ids")
    val simulatedTripIds: List<String> = emptyList(),
)

@Serializable
data class HealthFeedInfo(
    @SerialName("feed_id")
    val feedId: String,
    @SerialName("last_fetched_ts")
    val lastFetchedTs: Long = 0,
    @SerialName("last_entity_change_ts")
    val lastEntityChangeTs: Long = 0,
    @SerialName("entity_count")
    val entityCount: Int = 0,
)

@Serializable
data class HealthForecastInfo(
    val generation: Long? = null,
    val label: String? = null,
    @SerialName("generated_at")
    val generatedAt: Long? = null,
    @SerialName("age_sec")
    val ageSec: Long? = null,
    @SerialName("bundle_sha256")
    val bundleSha256: String? = null,
)

@Serializable
data class HealthRtInfo(
    val required: Boolean = true,
    val feeds: Int = 0,
    @SerialName("snapshot_ts")
    val snapshotTs: Long = 0,
    @SerialName("entity_count")
    val entityCount: Int = 0,
    @SerialName("matched_trips")
    val matchedTrips: Int = 0,
    @SerialName("primary_source")
    val primarySource: String? = null,
    @SerialName("active_sources")
    val activeSources: List<String> = emptyList(),
    @SerialName("fallback_active")
    val fallbackActive: Boolean = false,
    @SerialName("commercial_gated_active")
    val commercialGatedActive: Boolean = false,
)

@Serializable
data class HealthResponse(
    val status: String,
    @SerialName("boot_id")
    val bootId: String? = null,
    @SerialName("build_sha")
    val buildSha: String? = null,
    @SerialName("default_date")
    val defaultDate: String,
    @SerialName("berlin_date")
    val berlinDate: String? = null,
    @SerialName("loaded_service_dates")
    val loadedServiceDates: List<String> = emptyList(),
    @SerialName("service_date_min")
    val serviceDateMin: String? = null,
    @SerialName("service_date_max")
    val serviceDateMax: String? = null,
    val stations: Int = 0,
    val trips: Int = 0,
    val connections: Int = 0,
    @SerialName("model_events")
    val modelEvents: Int = 0,
    val ready: Boolean? = null,
    val degraded: Boolean? = null,
    @SerialName("degraded_reason")
    val degradedReason: String? = null,
    @SerialName("degraded_flags")
    val degradedFlags: List<String>? = null,
    @SerialName("forecast_warming")
    val forecastWarming: Boolean? = null,
    val generations: Generations? = null,
    @SerialName("calib_wal_offset")
    val calibWalOffset: Long? = null,
    @SerialName("health_rev")
    val healthRev: Long? = null,
    @SerialName("rt_changed_ts")
    val rtChangedTs: Long? = null,
    val sources: LiveSourcesMap? = null,
    @SerialName("refresh_in_flight")
    val refreshInFlight: Boolean? = null,
    @SerialName("last_refresh_seq")
    val lastRefreshSeq: Long? = null,
    @SerialName("last_refresh_outcome")
    val lastRefreshOutcome: String? = null,
    val feeds: List<HealthFeedInfo> = emptyList(),
    val forecast: HealthForecastInfo? = null,
    val rt: HealthRtInfo? = null,
    val live: LiveOverlay = LiveOverlay(),
)

@Serializable
data class ReadyzResponse(
    val ready: Boolean = false,
    val degraded: Boolean = false,
    @SerialName("degraded_reason")
    val degradedReason: String = "none",
    @SerialName("degraded_flags")
    val degradedFlags: List<String> = emptyList(),
    @SerialName("inference_failed")
    val inferenceFailed: Boolean = false,
    @SerialName("far_tier_ready")
    val farTierReady: Boolean = false,
    @SerialName("forecast_warming")
    val forecastWarming: Boolean = false,
    @SerialName("timetable_loaded")
    val timetableLoaded: Boolean = false,
    val forecast: HealthForecastInfo? = null,
    val rt: HealthRtInfo? = null,
    val generations: Generations? = null,
    val mode: String? = null,
)

@Serializable
data class ClusterIdDto(
    val epoch: Int,
    @SerialName("anchor_id")
    val anchorId: String,
)

@Serializable
data class StationSearchItem(
    val id: String? = null,
    @SerialName("gtfs_id")
    val gtfsId: String = "",
    @SerialName("anchor_stop_id")
    val anchorStopId: String? = null,
    @SerialName("cluster_id")
    val clusterId: ClusterIdDto? = null,
    val cluster: Int? = null,
    val name: String,
    @SerialName("daily_departures")
    val dailyDepartures: Int = 0,
    @SerialName("departure_count")
    val departureCount: Int? = null,
    @SerialName("sub_hub_count")
    val subHubCount: Int? = null,
    @SerialName("served_stop_count")
    val servedStopCount: Int? = null,
    @SerialName("total_stop_count")
    val totalStopCount: Int? = null,
    val lat: Double? = null,
    val lon: Double? = null,
)

@Serializable
data class NearbyStationItem(
    val id: String,
    @SerialName("anchor_stop_id")
    val anchorStopId: String,
    val name: String,
    val lat: Double,
    val lon: Double,
    @SerialName("distance_m")
    val distanceM: Double,
    @SerialName("departure_count")
    val departureCount: Int,
)

@Serializable
data class DepartureItem(
    @SerialName("trip_id")
    val tripId: String,
    @SerialName("route_short")
    val routeShort: String,
    @SerialName("train_cat")
    val trainCat: String,
    @SerialName("terminus_name")
    val terminusName: String,
    @SerialName("stop_id")
    val stopId: String,
    @SerialName("stop_name")
    val stopName: String,
    @SerialName("stop_seq")
    val stopSeq: Int,
    @SerialName("dep_sched")
    val depSched: Long,
    @SerialName("dep_rt")
    val depRt: Long? = null,
    @SerialName("dep_delay_min")
    val depDelayMin: Double? = null,
    val track: String? = null,
    @SerialName("track_changed")
    val trackChanged: Boolean = false,
    @SerialName("live_canceled")
    val liveCanceled: Boolean = false,
    @SerialName("next_stop_id")
    val nextStopId: String? = null,
    @SerialName("next_stop_name")
    val nextStopName: String? = null,
    @SerialName("next_stop_lat")
    val nextStopLat: Double? = null,
    @SerialName("next_stop_lon")
    val nextStopLon: Double? = null,
    @SerialName("next_arr_sched")
    val nextArrSched: Long? = null,
)

@Serializable
data class DeparturesResponse(
    @SerialName("station_id")
    val stationId: String,
    @SerialName("station_name")
    val stationName: String,
    val lat: Double? = null,
    val lon: Double? = null,
    @SerialName("from_ts")
    val fromTs: Long,
    @SerialName("window_min")
    val windowMin: Long,
    val generations: Generations? = null,
    val departures: List<DepartureItem> = emptyList(),
)

@Serializable
data class ArrivalDensity(
    @SerialName("start_min")
    val startMin: Double,
    @SerialName("step_min")
    val stepMin: Double,
    val bins: List<Double> = emptyList(),
    @SerialName("tail_prob")
    val tailProb: Double = 0.0,
)

@Serializable
data class ArrivalPeak(
    @SerialName("arr_min")
    val arrMin: Double,
    @SerialName("min_arr_min")
    val minArrMin: Double? = null,
    @SerialName("max_arr_min")
    val maxArrMin: Double? = null,
    @SerialName("dur_min")
    val durMin: Double,
    val prob: Double,
    @SerialName("is_plan_a")
    val isPlanA: Boolean = false,
    @SerialName("is_tail")
    val isTail: Boolean = false,
)

@Serializable
data class McMetrics(
    @SerialName("has_forecast")
    val hasForecast: Boolean? = null,
    @SerialName("expected_arr_min")
    val expectedArrMin: Double? = null,
    @SerialName("expected_duration_min")
    val expectedDurationMin: Double? = null,
    @SerialName("p10_duration_min")
    val p10DurationMin: Double? = null,
    @SerialName("p50_duration_min")
    val p50DurationMin: Double? = null,
    @SerialName("p80_duration_min")
    val p80DurationMin: Double? = null,
    @SerialName("p90_duration_min")
    val p90DurationMin: Double? = null,
    @SerialName("p95_duration_min")
    val p95DurationMin: Double? = null,
    @SerialName("p90_arr_min")
    val p90ArrMin: Double? = null,
    @SerialName("cvar90_duration_min")
    val cvar90DurationMin: Double? = null,
    @SerialName("cvar90_arr_min")
    val cvar90ArrMin: Double? = null,
    @SerialName("entropic_score_min")
    val entropicScoreMin: Double? = null,
    @SerialName("delta_vs_fastest_min")
    val deltaVsFastestMin: Double? = null,
    @SerialName("prob_within_fastest_20m")
    val probWithinFastest20m: Double? = null,
    @SerialName("prob_on_time_10m")
    val probOnTime10m: Double? = null,
    @SerialName("prob_on_time_15m")
    val probOnTime15m: Double? = null,
    @SerialName("prob_arrive_by_deadline")
    val probArriveByDeadline: Double? = null,
    @SerialName("prob_no_missed_transfer")
    val probNoMissedTransfer: Double? = null,
    @SerialName("prob_zugbindung_lifted_20m")
    val probZugbindungLifted20m: Double? = null,
    @SerialName("prob_fahrgastrechte_60m")
    val probFahrgastrechte60m: Double? = null,
    @SerialName("is_pareto_optimal")
    val isParetoOptimal: Boolean = false,
    @SerialName("is_fsd_dominated")
    val isFsdDominated: Boolean = false,
    @SerialName("fsd_dominated_by")
    val fsdDominatedBy: String? = null,
    @SerialName("arrival_peaks")
    val arrivalPeaks: List<ArrivalPeak> = emptyList(),
    @SerialName("arrival_density")
    val arrivalDensity: ArrivalDensity? = null,
)

@Serializable
data class BoardingPositionSuggestion(
    val bucket: BoardingBucket,
    @SerialName("sector_range")
    val sectorRange: String? = null,
    @SerialName("coach_range")
    val coachRange: String? = null,
    @SerialName("estimated_savings_m")
    val estimatedSavingsM: Int,
    @SerialName("estimated_savings_sec")
    val estimatedSavingsSec: Int,
    val tier: BoardingTier,
    val confidence: Double,
    val rationale: String,
    @SerialName("valid_until")
    val validUntil: String? = null,
    @SerialName("portion_note")
    val portionNote: String? = null,
)

@Serializable
data class LegInfo(
    @SerialName("trip_id")
    val tripId: String,
    @SerialName("raw_trip_id")
    val rawTripId: String = "",
    @SerialName("route_short")
    val routeShort: String,
    @SerialName("train_cat")
    val trainCat: String = "",
    @SerialName("is_long_distance")
    val isLongDistance: Boolean = false,
    @SerialName("from_id")
    val fromId: String = "",
    @SerialName("from_name")
    val fromName: String = "",
    @SerialName("to_id")
    val toId: String = "",
    @SerialName("to_name")
    val toName: String = "",
    @SerialName("terminus_name")
    val terminusName: String? = null,
    @SerialName("intermediate_stops_count")
    val intermediateStopsCount: Int? = null,
    @SerialName("total_stops")
    val totalStops: Int? = null,
    @SerialName("dep_track")
    val depTrack: String? = null,
    @SerialName("arr_track")
    val arrTrack: String? = null,
    @SerialName("track_changed")
    val trackChanged: Boolean? = null,
    @SerialName("dep_track_changed")
    val depTrackChanged: Boolean? = null,
    @SerialName("arr_track_changed")
    val arrTrackChanged: Boolean? = null,
    @SerialName("dep_min")
    val depMin: Int,
    @SerialName("arr_min")
    val arrMin: Int,
    @SerialName("live_delay_min")
    val liveDelayMin: Double? = null,
    @SerialName("live_dep_delay_min")
    val liveDepDelayMin: Double? = null,
    @SerialName("live_arr_delay_min")
    val liveArrDelayMin: Double? = null,
    @SerialName("live_dep_sigma_min")
    val liveDepSigmaMin: Double? = null,
    @SerialName("live_upstream_delay_min")
    val liveUpstreamDelayMin: Double? = null,
    @SerialName("live_upstream_station")
    val liveUpstreamStation: String? = null,
    @SerialName("is_ml_forecast")
    val isMlForecast: Boolean? = null,
    @SerialName("forecast_reason")
    val forecastReason: LegForecastReason? = null,
    @SerialName("is_telemetry_missing")
    val isTelemetryMissing: Boolean? = null,
    @SerialName("live_canceled")
    val liveCanceled: Boolean = false,
    @SerialName("is_canceled")
    val isCanceled: Boolean = false,
    @SerialName("is_delayed_earlier_catch")
    val isDelayedEarlierCatch: Boolean? = null,
    @SerialName("expected_dep_delay_min")
    val expectedDepDelayMin: Double? = null,
    @SerialName("expected_arr_delay_min")
    val expectedArrDelayMin: Double? = null,
    @SerialName("p_delay_gt5")
    val pDelayGt5: Double? = null,
    @SerialName("p_delay_gt15")
    val pDelayGt15: Double? = null,
    @SerialName("p_cancel")
    val pCancel: Double? = null,
    @SerialName("arr_delay_pmf")
    val arrDelayPmf: List<Double> = emptyList(),
    @SerialName("to_bottleneck_added_delay")
    val toBottleneckAddedDelay: Double = 0.0,
    @SerialName("to_station_rho")
    val toStationRho: Double = 0.0,
    @SerialName("is_bottleneck_hub")
    val isBottleneckHub: Boolean = false,
    @SerialName("boarding_suggestion")
    val boardingSuggestion: BoardingPositionSuggestion? = null,
    @SerialName("portion_warning")
    val portionWarning: String? = null,
)

@Serializable
data class FallbackLeg(
    @SerialName("trip_id")
    val tripId: String,
    @SerialName("from_id")
    val fromId: String = "",
    @SerialName("to_id")
    val toId: String = "",
    @SerialName("route_short")
    val routeShort: String = "",
    @SerialName("from_name")
    val fromName: String = "",
    @SerialName("to_name")
    val toName: String = "",
    @SerialName("dep_min")
    val depMin: Int,
    @SerialName("arr_min")
    val arrMin: Int,
    @SerialName("live_dep_delay_min")
    val liveDepDelayMin: Double? = null,
    @SerialName("live_arr_delay_min")
    val liveArrDelayMin: Double? = null,
)

@Serializable
data class FallbackOption(
    @SerialName("trigger_label")
    val triggerLabel: String = "",
    @SerialName("next_trip_id")
    val nextTripId: String = "",
    @SerialName("next_route_short")
    val nextRouteShort: String = "",
    @SerialName("next_dep_min")
    val nextDepMin: Int = 0,
    @SerialName("next_live_dep_delay_min")
    val nextLiveDepDelayMin: Double? = null,
    @SerialName("next_eff_dep_min")
    val nextEffDepMin: Double? = null,
    @SerialName("wait_added_min")
    val waitAddedMin: Double = 0.0,
    @SerialName("scheduled_final_arr_min")
    val scheduledFinalArrMin: Int? = null,
    @SerialName("expected_final_arr_min")
    val expectedFinalArrMin: Double = 0.0,
    @SerialName("expected_added_delay_min")
    val expectedAddedDelayMin: Double = 0.0,
    @SerialName("later_than_plan_min")
    val laterThanPlanMin: Int? = null,
    @SerialName("trigger_prob")
    val triggerProb: Double? = null,
    @SerialName("joint_prob")
    val jointProb: Double? = null,
    @SerialName("min_trigger_delay_min")
    val minTriggerDelayMin: Int? = null,
    @SerialName("max_trigger_delay_min")
    val maxTriggerDelayMin: Int? = null,
    @SerialName("catch_prob")
    val catchProb: Double = 1.0,
    @SerialName("expected_trigger_arr_min")
    val expectedTriggerArrMin: Double? = null,
    @SerialName("missed_route_short")
    val missedRouteShort: String = "",
    @SerialName("missed_dep_min")
    val missedDepMin: Int? = null,
    @SerialName("walk_min")
    val walkMin: Int? = null,
    @SerialName("is_delayed_earlier_catch")
    val isDelayedEarlierCatch: Boolean? = null,
    @SerialName("fallback_kind")
    val fallbackKind: String? = null,
    @SerialName("is_synthesized")
    val isSynthesized: Boolean? = null,
    @SerialName("is_recovery_fallback")
    val isRecoveryFallback: Boolean? = null,
    @SerialName("is_crowded_fallback")
    val isCrowdedFallback: Boolean? = null,
    @SerialName("fallback_legs")
    val fallbackLegs: List<FallbackLeg> = emptyList(),
)

@Serializable
data class TransferNode(
    @SerialName("station_id")
    val stationId: String = "",
    @SerialName("station_name")
    val stationName: String = "",
    @SerialName("from_station_id")
    val fromStationId: String? = null,
    @SerialName("from_station_name")
    val fromStationName: String? = null,
    @SerialName("to_station_id")
    val toStationId: String? = null,
    @SerialName("to_station_name")
    val toStationName: String? = null,
    @SerialName("from_zone")
    val fromZone: String? = null,
    @SerialName("to_zone")
    val toZone: String? = null,
    @SerialName("hub_name")
    val hubName: String? = null,
    @SerialName("override_key")
    val overrideKey: String? = null,
    @SerialName("scheduled_buffer_min")
    val scheduledBufferMin: Int = 0,
    @SerialName("effective_buffer_min")
    val effectiveBufferMin: Int? = null,
    @SerialName("credited_buffer_min")
    val creditedBufferMin: Int? = null,
    @SerialName("min_transfer_min")
    val minTransferMin: Int = 0,
    @SerialName("default_walk_min")
    val defaultWalkMin: Int? = null,
    @SerialName("floor_walk_min")
    val floorWalkMin: Int? = null,
    @SerialName("walk_min_bound")
    val walkMinBound: Int? = null,
    @SerialName("walk_max_bound")
    val walkMaxBound: Int? = null,
    @SerialName("is_user_override")
    val isUserOverride: Boolean? = null,
    @SerialName("is_cross_zone")
    val isCrossZone: Boolean? = null,
    @SerialName("is_delayed_earlier_catch")
    val isDelayedEarlierCatch: Boolean? = null,
    @SerialName("recovery_miss_prob")
    val recoveryMissProb: Double? = null,
    @SerialName("walk_note")
    val walkNote: String? = null,
    @SerialName("max_catch_delay_min")
    val maxCatchDelayMin: Int? = null,
    @SerialName("catch_prob")
    val catchProb: Double? = null,
    @SerialName("platform_match_kind")
    val platformMatchKind: String? = null,
    @SerialName("platform_walk_label")
    val platformWalkLabel: String? = null,
    @SerialName("hold_policy_label")
    val holdPolicyLabel: String? = null,
    @SerialName("likely_hold_max_min")
    val likelyHoldMaxMin: Int? = null,
    @SerialName("is_tier1_systemanschluss")
    val isTier1Systemanschluss: Boolean? = null,
    @SerialName("boarding_suggestion")
    val boardingSuggestion: BoardingPositionSuggestion? = null,
    @SerialName("guided_catch_prob")
    val guidedCatchProb: Double? = null,
    val fallbacks: List<FallbackOption> = emptyList(),
)

@Serializable
data class CascadeSegDto(
    val a: Double,
    val b: Double,
    val l: Int,
    val t: String,
    val dim: Boolean? = null,
)

@Serializable
data class CascadeWaitDto(
    val a: Double,
    val b: Double,
    val txt: String,
    val err: Boolean? = null,
    val dim: Boolean? = null,
)

@Serializable
data class CascadeDelayExtDto(
    val a: Double,
    val b: Double,
    @SerialName("min_delay")
    val minDelay: Int,
    @SerialName("missed_cuts")
    val missedCuts: List<Double> = emptyList(),
)

@Serializable
data class CascadeScenarioDto(
    val id: String,
    val title: String,
    val sub: String,
    @SerialName("prob_val")
    val probVal: Double,
    val prob: String,
    @SerialName("arr_min")
    val arrMin: Int,
    @SerialName("exp_arr_min")
    val expArrMin: Int? = null,
    @SerialName("total_dur_min")
    val totalDurMin: Int,
    val delta: String,
    @SerialName("is_rare")
    val isRare: Boolean = false,
    val impact: String? = null,
    @SerialName("branch_min")
    val branchMin: Double? = null,
    @SerialName("keep_prefix")
    val keepPrefix: Int = 0,
    val segs: List<CascadeSegDto> = emptyList(),
    val waits: List<CascadeWaitDto> = emptyList(),
    @SerialName("delay_ext")
    val delayExt: CascadeDelayExtDto? = null,
)

@Serializable
data class ResilientItinerary(
    val id: String,
    @SerialName("dep_min")
    val depMin: Int,
    @SerialName("scheduled_dep_min")
    val scheduledDepMin: Int? = null,
    @SerialName("scheduled_arr_min")
    val scheduledArrMin: Int,
    @SerialName("scheduled_duration_min")
    val scheduledDurationMin: Double = 0.0,
    @SerialName("scheduled_wait_min")
    val scheduledWaitMin: Double = 0.0,
    @SerialName("has_delayed_earlier_catch")
    val hasDelayedEarlierCatch: Boolean? = null,
    @SerialName("effective_dep_min")
    val effectiveDepMin: Double? = null,
    @SerialName("effective_arr_min")
    val effectiveArrMin: Double? = null,
    @SerialName("effective_duration_min")
    val effectiveDurationMin: Double? = null,
    @SerialName("effective_wait_min")
    val effectiveWaitMin: Double? = null,
    val transfers: Int = 0,
    val legs: List<LegInfo> = emptyList(),
    @SerialName("transfer_nodes")
    val transferNodes: List<TransferNode> = emptyList(),
    @SerialName("origin_cancel_fallbacks")
    val originCancelFallbacks: List<FallbackOption> = emptyList(),
    @SerialName("bottleneck_warnings")
    val bottleneckWarnings: List<String> = emptyList(),
    @SerialName("is_canceled")
    val isCanceled: Boolean? = null,
    @SerialName("canceled_reason")
    val canceledReason: String? = null,
    @SerialName("canceled_source")
    val canceledSource: String? = null,
    val metrics: McMetrics = McMetrics(),
    val score: Double? = null,
    @SerialName("forecast_status")
    val forecastStatus: ForecastStatus? = null,
    @SerialName("forecast_opens_in_min")
    val forecastOpensInMin: Double? = null,
    @SerialName("cascade_scenarios")
    val cascadeScenarios: List<CascadeScenarioDto>? = null,
)

@Serializable
data class PrunedByWitness(
    @SerialName("witness_id")
    val witnessId: String,
    val reason: String,
)

@Serializable
data class RouteApiResponse(
    val origin: String? = null,
    val destination: String? = null,
    @SerialName("origin_name")
    val originName: String,
    @SerialName("dest_name")
    val destName: String,
    val date: String,
    val mode: TicketMode = TicketMode.FLEX,
    @SerialName("risk_profile")
    val riskProfile: String = "balanced",
    val theta: Double = 0.025,
    @SerialName("miss_penalty_min")
    val missPenaltyMin: Double = 10.0,
    @SerialName("walk_offset_min")
    val walkOffsetMin: Double = 0.0,
    @SerialName("walk_pace")
    val walkPace: WalkPace? = null,
    @SerialName("active_hub_walks")
    val activeHubWalks: Map<String, Double>? = null,
    @SerialName("deadline_min")
    val deadlineMin: Int? = null,
    @SerialName("fastest_expected_duration_min")
    val fastestExpectedDurationMin: Double? = null,
    @SerialName("target_duration_bound_min")
    val targetDurationBoundMin: Double? = null,
    @SerialName("subgraph_trips")
    val subgraphTrips: Int = 0,
    @SerialName("subgraph_connections")
    val subgraphConnections: Int = 0,
    @SerialName("query_ms")
    val queryMs: Long = 0,
    @SerialName("delay_bin_upper")
    val delayBinUpper: List<Double> = emptyList(),
    @SerialName("delay_bin_labels")
    val delayBinLabels: List<String> = emptyList(),
    val itineraries: List<ResilientItinerary> = emptyList(),
    @SerialName("best_tradeoff_id")
    val bestTradeoffId: String? = null,
    @SerialName("best_reliable_id")
    val bestReliableId: String? = null,
    @SerialName("best_mean_id")
    val bestMeanId: String? = null,
    @SerialName("best_cvar90_id")
    val bestCvar90Id: String? = null,
    @SerialName("best_p90_id")
    val bestP90Id: String? = null,
    val truncated: Boolean? = null,
    @SerialName("total_candidates")
    val totalCandidates: Int? = null,
    @SerialName("forecast_warming")
    val forecastWarming: Boolean? = null,
    val generations: Generations? = null,
    @SerialName("pruned_by")
    val prunedBy: Map<String, PrunedByWitness>? = null,
    val live: LiveOverlay = LiveOverlay(),
)

@Serializable
enum class TripStopSegment(val wireValue: String) {
    @SerialName("upstream")
    UPSTREAM("upstream"),

    @SerialName("ridden")
    RIDDEN("ridden"),

    @SerialName("onward")
    ONWARD("onward");
}

@Serializable
data class TripStopInfo(
    val seq: Int,
    @SerialName("station_id")
    val stationId: String,
    @SerialName("station_name")
    val stationName: String,
    val track: String? = null,
    @SerialName("track_changed")
    val trackChanged: Boolean? = null,
    @SerialName("arr_min")
    val arrMin: Int,
    @SerialName("dep_min")
    val depMin: Int,
    @SerialName("arr_sched")
    val arrSched: Long? = null,
    @SerialName("dep_sched")
    val depSched: Long? = null,
    @SerialName("expected_delay_min")
    val expectedDelayMin: Double? = null,
    @SerialName("expected_arr_delay_min")
    val expectedArrDelayMin: Double? = null,
    @SerialName("expected_dep_delay_min")
    val expectedDepDelayMin: Double? = null,
    @SerialName("live_delay_min")
    val liveDelayMin: Double? = null,
    @SerialName("live_arr_delay_min")
    val liveArrDelayMin: Double? = null,
    @SerialName("live_dep_delay_min")
    val liveDepDelayMin: Double? = null,
    @SerialName("live_canceled")
    val liveCanceled: Boolean = false,
    @SerialName("has_forecast")
    val hasForecast: Boolean = false,
    @SerialName("is_bottleneck_hub")
    val isBottleneckHub: Boolean = false,
    @SerialName("avg_added_delay")
    val avgAddedDelay: Double = 0.0,
    val segment: TripStopSegment = TripStopSegment.RIDDEN,
    val lat: Double? = null,
    val lon: Double? = null,
)

@Serializable
data class TripTrajectoryResponse(
    @SerialName("trip_id")
    val tripId: String,
    @SerialName("journey_uid")
    val journeyUid: String? = null,
    @SerialName("service_date")
    val serviceDate: String? = null,
    @SerialName("route_short")
    val routeShort: String,
    @SerialName("train_cat")
    val trainCat: String = "",
    @SerialName("origin_name")
    val originName: String,
    @SerialName("terminus_name")
    val terminusName: String,
    @SerialName("total_stops")
    val totalStops: Int = 0,
    @SerialName("live_canceled")
    val liveCanceled: Boolean = false,
    val generations: Generations? = null,
    @SerialName("trip_data_hash")
    val tripDataHash: String? = null,
    @SerialName("live_updated_ts")
    val liveUpdatedTs: Long? = null,
    val stops: List<TripStopInfo> = emptyList(),
)

@Serializable
data class BottleneckRow(
    @SerialName("station_key")
    val stationKey: String,
    val name: String,
    @SerialName("n_events")
    val nEvents: Int,
    @SerialName("avg_delay")
    val avgDelay: Double,
    @SerialName("avg_added_delay")
    val avgAddedDelay: Double,
    @SerialName("p_gt5")
    val pGt5: Double,
    @SerialName("p_gt15")
    val pGt15: Double,
    @SerialName("cancel_rate")
    val cancelRate: Double,
    val rho: Double = 0.0,
)

@Serializable
data class BottlenecksResponse(
    val generations: Generations? = null,
    @SerialName("feed_ts")
    val feedTs: Long? = null,
    @SerialName("min_events_used")
    val minEventsUsed: Int? = null,
    val rows: List<BottleneckRow> = emptyList(),
)
