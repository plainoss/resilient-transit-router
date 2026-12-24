#![forbid(unsafe_code)]
//! RAPTOR/McRAPTOR, provably admissible backward corridor bounds,
//! stochastic-safe dominance retention, joint MEAT DP, and Student-`t` copula
//! Monte Carlo for Resilient Transit Router v2.

pub mod boarding;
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
pub mod suffix_recourse;
pub mod timetable_view;

pub use boarding::{
    BoardingBucket, BoardingPositionSuggestion, BoardingScoringContext, BoardingTier, CoachSpan,
    ExitPortal, FormationProvider, ImplicitWingCoupling, LayoutProvenance, LegBoardingAdvice,
    LicensedFormation, Ne5Board, NoopFormationProvider, PlatformLayoutIndex, PlatformLayoutsConfig,
    PortalKind, SectorSpan, StationLayout, TrackLayout, TrainFormation, UnitTopology,
    compute_itinerary_boarding_advice, compute_leg_boarding_advice, count_segment_reversals,
    detect_implicit_wing_couplings, platform_s_for_u, resolve_ne5_s_front,
};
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
    CompiledHubTransfers, HubTransferRule, HubTransferRules, HubZonePairRule, ServiceDate,
    USER_HUB_WALK_MAX_MINUTES, USER_HUB_WALK_MIN_MINUTES, UserHubWalks, ValidityWindow,
    detect_station_zone, detect_station_zone_with_platform, ifopt_station_prefix,
    normalize_eva_ref, normalize_hub_name, normalize_ifopt_ref, normalize_platform_base,
    override_key_for_cluster, parse_track_number,
};
pub use meat::{
    ItineraryMetrics, LegSummary, ResilientItinerary, RouteResponse, RoutingConfig,
    evaluate_joint_meat_dp, is_delayed_earlier_catch_pair, route_query, route_query_in_pool,
    route_query_in_pool_with_corridor, score_candidates, score_candidates_with_advices,
    score_candidates_with_context,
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
    discover_candidates, discover_candidates_with_corridor, format_display_train_label,
    scale_intermediate_transfer_sec,
};
pub use rng::{
    AntitheticTrialRng, DEFAULT_MC_TRIALS, DEFAULT_RNG_ALGO, DeterministicRng, RngSeedRecord,
};
pub use suffix_recourse::{
    HubRecourseWindow, SuffixRecourseConfig, compute_hub_suffix_recourse,
};
pub use rtr_core;
pub use rtr_timetable;
pub use rtr_timetable_adapter::{
    OverlayExtraRoutes, TimetableCouplingIndex, TimetableRtView, compute_route_delay_bounds,
    compute_route_max_pos_delay,
};
pub use timetable_view::{
    ClusterAccess, SyntheticStop, SyntheticTimetable, TimetableView, TripStopTimes, ViewCoupling,
    ViewCouplingKind, ViewFootpath, ViewStopRt, ViewStopTime, ViewTripMeta, mode_allows_service,
};
