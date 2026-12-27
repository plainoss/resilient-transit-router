export type TicketMode = 'flex' | 'sparpreis' | 'regional';
export type TimeMode = 'dep' | 'arr';
export type SortMode = 'time' | 'best';
export type StylePreset = 'fast' | 'balanced' | 'safe';
export type WalkPace = 'fast' | 'normal' | 'relaxed3' | 'relaxed5';

/** Per-itinerary ML-forecast availability reported by `/api/route` (`forecast_status`). */
export type ForecastStatus =
  | 'full'
  | 'partial'
  | 'completed'
  | 'in_progress'
  | 'beyond_horizon'
  | 'not_covered'
  | 'warming'
  | 'model_unavailable';

/** Per-leg reason for a missing ML forecast (`forecast_reason`). */
export type LegForecastReason =
  | 'completed'
  | 'beyond_horizon'
  | 'not_covered'
  | 'warming'
  | 'model_unavailable';

export interface HubWalkOverride {
  walkMin: number;
  label: string;
}

export type HubWalkMap = Record<string, HubWalkOverride>;

export interface PlannerSearch {
  from?: string;
  to?: string;
  date?: string;
  time?: string; // HH:MM or undefined (= Now)
  timeMode?: TimeMode;
  mode?: TicketMode;
  transfers?: number;
  walk?: number; // legacy numeric offset
  pace?: WalkPace;
  style?: StylePreset;
  theta?: number;
  miss?: number;
  sort?: SortMode;
  pareto?: boolean;
  fastest?: boolean;
  chart?: boolean;
  shadows?: boolean;
  winStart?: number;
  winSpan?: number;
  sim?: string;
}

export interface Generations {
  timetable: number;
  overlay: number;
  forecast: number;
}

export interface LiveSourceFreshness {
  fresh: boolean;
  ts: number;
  matched_trips?: number;
  degraded?: boolean;
  circuit_open?: boolean;
}

export interface LiveSourcesMap {
  gtfs_rt?: LiveSourceFreshness;
  openboards?: LiveSourceFreshness;
  siri?: LiveSourceFreshness;
}

export interface WorldEventSnapshot {
  boot_id: string;
  tt_gen: number;
  overlay_gen: number;
  forecast_gen: number;
  calib_wal_offset: number;
  health_rev: number;
  server_ts: number;
  berlin_date: string;
  feed_ts: number;
  rt_changed_ts: number;
  matched_trips: number;
  delayed_trips: number;
  canceled_trips: number;
  source: string;
  ready: boolean;
  degraded: boolean;
  degraded_reason: string;
  degraded_flags: string[];
  forecast_warming: boolean;
  sources: LiveSourcesMap;
  refresh_in_flight: boolean;
  last_refresh_seq: number;
  last_refresh_outcome: string;
}

export interface LiveOverlay {
  date_str?: string;
  feed_timestamp: number;
  total_entities: number;
  matched_trips: number;
  delayed_trips: number;
  canceled_trips: number;
  last_refresh_source: string;
  simulated_trip_ids: string[];
}

export interface RtRefreshResponse {
  status: string;
  triggered: boolean;
  already_pending?: boolean;
  refresh_seq?: number;
  generations?: Generations;
  feed_timestamp: number;
  total_entities: number;
  matched_trips: number;
  delayed_trips: number;
  canceled_trips: number;
  last_refresh_source: string;
  simulated_trip_ids: string[];
}

export interface HealthResponse {
  status: string;
  boot_id?: string;
  build_sha?: string;
  default_date: string;
  berlin_date?: string;
  loaded_service_dates?: string[];
  service_date_min?: string | null;
  service_date_max?: string | null;
  stations: number;
  trips: number;
  connections: number;
  model_events: number;
  ready?: boolean;
  degraded?: boolean;
  degraded_reason?: string;
  degraded_flags?: string[];
  forecast_warming?: boolean;
  generations?: Generations;
  calib_wal_offset?: number;
  health_rev?: number;
  rt_changed_ts?: number;
  sources?: LiveSourcesMap;
  refresh_in_flight?: boolean;
  last_refresh_seq?: number;
  last_refresh_outcome?: string;
  live: LiveOverlay;
}

export interface StationSearchItem {
  id?: string;
  gtfs_id: string;
  name: string;
  daily_departures: number;
  sub_hub_count?: number;
}

export interface ArrivalDensity {
  start_min: number;
  step_min: number;
  bins: number[];
  tail_prob: number;
}

export interface ArrivalPeak {
  arr_min: number;
  min_arr_min?: number;
  max_arr_min?: number;
  dur_min: number;
  prob: number;
  is_plan_a: boolean;
  is_tail: boolean;
}

export interface McMetrics {
  has_forecast?: boolean;
  expected_arr_min: number | null;
  expected_duration_min: number | null;
  p10_duration_min: number | null;
  p50_duration_min: number | null;
  p80_duration_min: number | null;
  p90_duration_min: number | null;
  p95_duration_min: number | null;
  p90_arr_min: number | null;
  cvar90_duration_min: number | null;
  cvar90_arr_min: number | null;
  entropic_score_min: number | null;
  delta_vs_fastest_min: number | null;
  prob_within_fastest_20m: number | null;
  prob_on_time_10m: number | null;
  prob_on_time_15m: number | null;
  prob_arrive_by_deadline: number | null;
  prob_no_missed_transfer: number | null;
  prob_zugbindung_lifted_20m: number | null;
  prob_fahrgastrechte_60m: number | null;
  is_pareto_optimal: boolean;
  is_fsd_dominated: boolean;
  fsd_dominated_by: string | null;
  arrival_peaks: ArrivalPeak[];
  arrival_density?: ArrivalDensity;
}

export type BoardingBucket = 'front' | 'middle' | 'back';
export type BoardingTier = 'tier_a' | 'tier_b' | 'tier_c';

export interface BoardingPositionSuggestion {
  bucket: BoardingBucket;
  sector_range?: string | null;
  coach_range?: string | null;
  estimated_savings_m: number;
  estimated_savings_sec: number;
  tier: BoardingTier;
  confidence: number;
  rationale: string;
  valid_until?: string | null;
  portion_note?: string | null;
}

export interface LegInfo {
  trip_id: string;
  raw_trip_id: string;
  route_short: string;
  train_cat: string;
  is_long_distance: boolean;
  from_id: string;
  from_name: string;
  to_id: string;
  to_name: string;
  terminus_name?: string;
  intermediate_stops_count?: number;
  total_stops?: number;
  dep_track?: string | null;
  arr_track?: string | null;
  track_changed?: boolean;
  dep_track_changed?: boolean;
  arr_track_changed?: boolean;
  dep_min: number;
  arr_min: number;
  live_delay_min: number | null;
  live_dep_delay_min: number | null;
  live_arr_delay_min?: number | null;
  live_dep_sigma_min?: number | null;
  live_upstream_delay_min?: number | null;
  live_upstream_station?: string | null;
  is_ml_forecast?: boolean;
  /** Why this leg has no ML forecast (absent when it has one). */
  forecast_reason?: LegForecastReason;
  is_telemetry_missing?: boolean;
  live_canceled: boolean;
  is_delayed_earlier_catch?: boolean;
  expected_dep_delay_min?: number | null;
  expected_arr_delay_min: number | null;
  p_delay_gt5: number | null;
  p_delay_gt15: number | null;
  p_cancel: number | null;
  arr_delay_pmf: number[];
  to_bottleneck_added_delay: number;
  to_station_rho: number;
  is_bottleneck_hub: boolean;
  boarding_suggestion?: BoardingPositionSuggestion | null;
  portion_warning?: string | null;
}

export interface FallbackLeg {
  trip_id: string;
  from_id: string;
  to_id: string;
  route_short: string;
  from_name: string;
  to_name: string;
  dep_min: number;
  arr_min: number;
  live_dep_delay_min?: number | null;
  live_arr_delay_min?: number | null;
}

export interface FallbackOption {
  trigger_label: string;
  next_trip_id: string;
  next_route_short: string;
  next_dep_min: number;
  next_live_dep_delay_min?: number | null;
  next_eff_dep_min?: number;
  wait_added_min: number;
  scheduled_final_arr_min?: number;
  expected_final_arr_min: number;
  /** Expected fallback arrival minus the on-plan arrival (signed). */
  expected_added_delay_min: number;
  /** Scheduled fallback arrival minus scheduled Plan A arrival (the one "+Nm later" number). */
  later_than_plan_min?: number;
  /** P(this fallback is used | you reach this transfer); with `catch_prob` of the node these sum to 1. */
  trigger_prob: number;
  /** `trigger_prob` × P(reaching this transfer on plan): overall probability across the itinerary. */
  joint_prob: number;
  min_trigger_delay_min: number;
  max_trigger_delay_min: number;
  catch_prob: number;
  expected_trigger_arr_min: number;
  missed_route_short: string;
  missed_dep_min: number;
  walk_min?: number;
  is_delayed_earlier_catch?: boolean;
  fallback_kind?: 'transfer' | 'origin_cancel';
  is_synthesized?: boolean;
  is_recovery_fallback?: boolean;
  is_crowded_fallback?: boolean;
  fallback_legs: FallbackLeg[];
}

export interface TransferNode {
  station_id: string;
  station_name: string;
  from_station_id?: string;
  from_station_name?: string;
  to_station_id?: string;
  to_station_name?: string;
  from_zone?: string | null;
  to_zone?: string | null;
  hub_name?: string;
  override_key?: string;
  scheduled_buffer_min: number;
  effective_buffer_min?: number;
  /** Gap the catch % plans with when the next train has an announced live departure delay (only partly credited). */
  credited_buffer_min?: number;
  min_transfer_min: number;
  default_walk_min?: number;
  floor_walk_min?: number;
  walk_min_bound?: number;
  walk_max_bound?: number;
  is_user_override?: boolean;
  is_cross_zone?: boolean;
  is_delayed_earlier_catch?: boolean;
  recovery_miss_prob?: number;
  walk_note?: string | null;
  max_catch_delay_min: number;
  catch_prob: number | null;
  platform_match_kind?: string | null;
  platform_walk_label?: string | null;
  hold_policy_label?: string | null;
  likely_hold_max_min?: number | null;
  is_tier1_systemanschluss?: boolean;
  boarding_suggestion?: BoardingPositionSuggestion | null;
  guided_catch_prob?: number | null;
  fallbacks: FallbackOption[];
}

export interface ResilientItinerary {
  id: string;
  dep_min: number;
  scheduled_dep_min?: number;
  scheduled_arr_min: number;
  scheduled_duration_min: number;
  scheduled_wait_min: number;
  has_delayed_earlier_catch?: boolean;
  effective_dep_min?: number;
  effective_arr_min?: number;
  effective_duration_min?: number;
  effective_wait_min?: number;
  transfers: number;
  legs: LegInfo[];
  transfer_nodes: TransferNode[];
  origin_cancel_fallbacks: FallbackOption[];
  bottleneck_warnings: string[];
  is_canceled?: boolean;
  canceled_reason?: string | null;
  canceled_source?: 'live_feed' | null;
  metrics: McMetrics;
  score: number | null;
  /** Why (or whether) ML forecasts exist for this itinerary. Absent on older servers. */
  forecast_status?: ForecastStatus;
  /** Minutes until the first leg enters the live forecast horizon (`beyond_horizon` only). */
  forecast_opens_in_min?: number;
  /** Server-computed cascade scenarios (present on newer servers). */
  cascade_scenarios?: Array<{
    id: string;
    title: string;
    sub: string;
    prob_val: number;
    prob: string;
    arr_min: number;
    exp_arr_min?: number;
    total_dur_min: number;
    delta: string;
    is_rare: boolean;
    impact?: string;
    branch_min?: number;
    keep_prefix: number;
    segs: Array<{ a: number; b: number; l: number; t: string; dim?: boolean }>;
    waits: Array<{ a: number; b: number; txt: string; err?: boolean; dim?: boolean }>;
    delay_ext?: { a: number; b: number; min_delay: number; missed_cuts: number[] };
  }>;
}

export interface RouteApiResponse {
  origin?: string;
  destination?: string;
  origin_name: string;
  dest_name: string;
  date: string;
  mode: TicketMode;
  risk_profile: string;
  theta: number;
  miss_penalty_min: number;
  walk_offset_min: number;
  walk_pace?: WalkPace;
  active_hub_walks?: Record<string, number>;
  deadline_min: number | null;
  fastest_expected_duration_min: number | null;
  target_duration_bound_min: number | null;
  subgraph_trips: number;
  subgraph_connections: number;
  query_ms: number;
  delay_bin_upper: number[];
  delay_bin_labels: string[];
  itineraries: ResilientItinerary[];
  best_tradeoff_id: string | null;
  best_reliable_id: string | null;
  best_mean_id: string | null;
  best_cvar90_id: string | null;
  best_p90_id: string | null;
  truncated?: boolean;
  total_candidates?: number;
  forecast_warming?: boolean;
  generations?: Generations;
  /** Server-computed order-independent Fastest Connections witness map (`itin_id -> witness`). */
  pruned_by?: Record<string, { witness_id: string; reason: 'overtaken' | 'slower' }>;
  live: LiveOverlay;
}

export interface TripStopInfo {
  seq: number;
  station_id: string;
  station_name: string;
  track?: string | null;
  track_changed?: boolean;
  arr_min: number;
  dep_min: number;
  expected_delay_min: number | null;
  expected_arr_delay_min: number | null;
  expected_dep_delay_min: number | null;
  live_delay_min: number | null;
  live_arr_delay_min: number | null;
  live_dep_delay_min: number | null;
  live_canceled: boolean;
  is_bottleneck_hub: boolean;
  avg_added_delay: number;
  segment: 'upstream' | 'ridden' | 'onward';
}

export interface TripTrajectoryResponse {
  trip_id: string;
  journey_uid?: string | null;
  service_date?: string;
  route_short: string;
  train_cat: string;
  origin_name: string;
  terminus_name: string;
  total_stops: number;
  live_canceled: boolean;
  generations?: Generations;
  trip_data_hash?: string;
  live_updated_ts?: number;
  stops: TripStopInfo[];
}

export interface BottlenecksResponse {
  generations?: Generations;
  feed_ts?: number;
  min_events_used?: number | null;
  rows: BottleneckRow[];
}

export interface BottleneckRow {
  station_key: string;
  name: string;
  n_events: number;
  avg_delay: number;
  avg_added_delay: number;
  p_gt5: number;
  p_gt15: number;
  cancel_rate: number;
  rho: number;
}
