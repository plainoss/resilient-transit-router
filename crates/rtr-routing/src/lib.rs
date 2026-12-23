#![forbid(unsafe_code)]
//! RAPTOR/McRAPTOR, provably admissible backward corridor bounds,
//! stochastic-safe dominance retention, joint MEAT DP, and Student-`t` copula
//! Monte Carlo for Resilient Transit Router v2.

pub mod calendar;
pub mod copula;
pub mod corridor;
pub mod error;
pub mod forecast;
pub mod hub_transfers;
pub mod meat;
pub mod oracle;
pub mod pool;
pub mod raptor;
pub mod rng;
pub mod rtr_timetable_adapter;
pub mod timetable_view;

pub use calendar::{CalendarFeatures, HolidayCalendar};
pub use copula::{
    Chi2Params, StudentTCdfParams, credited_live_dep_delay_min, entropic_combine_slices,
    entropic_combine_two, entropic_combine_uniform, factor_copula_u, factor_copula_u_fast,
    gram_schmidt_coupled_z_leg, norm_cdf, norm_inv_cdf, precompute_pmf15_cdf, sample_chi2_nu,
    sample_delay_from_cdf15, sample_delay_from_pmf15, sample_triangular_with, student_t_cdf,
    walk_triangular_params_with_platform,
};
pub use corridor::{
    BackwardCorridorBound, CorridorConfig, StaticCorridorGraph, UNREACHABLE_SEC,
    brute_force_feasible_sequences, build_static_corridor_graph, compute_backward_corridor_bound,
    compute_backward_corridor_bound_with_static,
};
pub use error::{Result, RoutingError};
pub use forecast::{
    DELAY_BIN_BOUNDS_MIN, DELAY_BIN_UPPER_MIN, ForecastAvailability, ForecastSnapshotMeta,
    ForecastSource, InMemoryForecastSource, MAX_FORECAST_AGE_SEC, MOLN_MAX_RECOVERY_SEC,
    MolnParams, NUM_DELAY_BINS, NoForecastSource, StopEventForecast,
};
pub use hub_transfers::{
    CompiledHubTransfers, HubTransferRule, HubTransferRules, HubZonePairRule,
    USER_HUB_WALK_MAX_MINUTES, USER_HUB_WALK_MIN_MINUTES, UserHubWalks, detect_station_zone,
    detect_station_zone_with_platform, normalize_hub_name, override_key_for_cluster,
};
pub use meat::{
    ItineraryMetrics, LegSummary, ResilientItinerary, RouteResponse, RoutingConfig,
    evaluate_joint_meat_dp, route_query, route_query_in_pool, route_query_in_pool_with_corridor,
    score_candidates,
};
pub use oracle::{
    NigiriOracleFixture, NigiriRecordedItinerary, NigiriRecordedLeg, NormalizedTransitLeg,
    check_superset_recall, load_nigiri_fixture, normalize_nigiri_itinerary,
    normalize_nigiri_rt_status, normalize_router_itineraries, parse_nigiri_fixture,
};
pub use pool::RoutingPool;
pub use raptor::{
    CandidateItinerary, CandidateTransitLeg, DEFAULT_K_SWEEP_SCALES, DEFAULT_MAX_TRANSFER_WAIT_SEC,
    DEFAULT_RISK_SLACK_SEC, DEFAULT_STATIC_K_SWEEP_SCALES, RaptorConfig, deduplicate_candidates,
    discover_candidates, discover_candidates_with_corridor, scale_intermediate_transfer_sec,
};
pub use rng::{
    AntitheticTrialRng, DEFAULT_MC_TRIALS, DEFAULT_RNG_ALGO, DeterministicRng, RngSeedRecord,
};
pub use rtr_core;
pub use rtr_timetable;
pub use rtr_timetable_adapter::{
    OverlayExtraRoutes, TimetableCouplingIndex, TimetableRtView, compute_route_delay_bounds,
    compute_route_max_pos_delay,
};
pub use timetable_view::{
    ClusterAccess, SyntheticStop, SyntheticTimetable, TimetableView, TripStopTimes, ViewFootpath,
    ViewStopRt, ViewStopTime, ViewTripMeta, mode_allows_service,
};
