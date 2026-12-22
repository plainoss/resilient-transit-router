//! Stochastic-safe RAPTOR / McRAPTOR over dense indices with:
//! - Unscaled origin/destination cluster expansion (`access_sec` never K-sweep scaled)
//! - `[min_dep, max_dep]` bounded strictly on first transit leg's `SchedEpoch`
//! - `block_id` stay-seated continuation & wing-train coupling support
//! - Transitively closed footpaths honoring `WalkPace` & `TransferPolicy`
//! - Provably admissible backward corridor bound pruning
//! - Risk-augmented Pareto dominance `(arr, transfers, risk_upper_bound)` + `ε`-slack
//! - Explicit retention of non-dominated direct & 1-transfer candidates up to `min_arr + slack`
//! - `Vec<TransitRunKey>` transit-only dedup across K-sweep profiles & static-vs-RT passes

use std::collections::{HashMap, HashSet};

use rtr_core::{
    LegKind, QueryRequest, RealtimeState, RtEpoch, SchedEpoch, StopId, TicketMode, TransitRunKey,
    WalkPace,
};
use serde::{Deserialize, Serialize};

use crate::corridor::{BackwardCorridorBound, CorridorConfig, compute_backward_corridor_bound};
use crate::error::{Result, RoutingError};
use crate::forecast::ForecastSource;
use crate::timetable_view::{ClusterAccess, TimetableView, mode_allows_service};

/// Default `ε`-slack (45 min) for stochastic-safe RAPTOR dominance.
pub const DEFAULT_RISK_SLACK_SEC: i64 = 45 * 60;

/// Default K-sweep intermediate transfer-time multipliers.
pub const DEFAULT_K_SWEEP_SCALES: [f64; 4] = [1.0, 0.85, 0.70, 1.25];

/// Configuration for RAPTOR/McRAPTOR candidate discovery.
#[derive(Debug, Clone)]
pub struct RaptorConfig {
    /// `ε`-slack (seconds) added to `min_arr` for retaining slower-but-safer
    /// alternatives (plan §5.2 item 4 recommends `+30..60 min`).
    pub risk_slack_sec: i64,
    /// K-sweep scaling factors applied strictly to intermediate transfers
    /// (NEVER to origin/destination `access_sec`).
    pub k_sweep_scales: Vec<f64>,
    /// Maximum Pareto labels kept per `(stop, round)` bag to bound work.
    pub max_labels_per_bag: usize,
    /// Enables provably admissible backward corridor bound pruning.
    pub enable_corridor_pruning: bool,
    /// Early-train / MoLN recovery margins for the backward corridor bound.
    pub corridor_config: CorridorConfig,
    /// Optional exact departure-group preservation: if true, avoids letting an
    /// earlier arrival prune a distinct later departure when `risk_slack_sec > 0`.
    pub retain_direct_and_one_transfer: bool,
}

impl Default for RaptorConfig {
    fn default() -> Self {
        Self {
            risk_slack_sec: DEFAULT_RISK_SLACK_SEC,
            k_sweep_scales: DEFAULT_K_SWEEP_SCALES.to_vec(),
            max_labels_per_bag: 64,
            enable_corridor_pruning: true,
            corridor_config: CorridorConfig::default(),
            retain_direct_and_one_transfer: true,
        }
    }
}

/// One transit leg inside a discovered [`CandidateItinerary`].
///
/// Scheduled and realtime epochs remain strictly separate types.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateTransitLeg {
    pub trip_idx: u32,
    pub line_name: String,
    pub service_class: String,
    pub is_long_distance: bool,
    pub board_stop_idx: u32,
    pub alight_stop_idx: u32,
    pub board_stop: StopId,
    pub alight_stop: StopId,
    pub board_stop_name: String,
    pub alight_stop_name: String,
    pub board_seq: u32,
    pub alight_seq: u32,
    pub sched_dep: SchedEpoch,
    pub sched_arr: SchedEpoch,
    pub rt_dep: Option<RtEpoch>,
    pub rt_arr: Option<RtEpoch>,
    pub dep_delay_sec: Option<i32>,
    pub arr_delay_sec: Option<i32>,
    pub rt_state: RealtimeState,
    pub track_changed: bool,
    pub is_stay_seated_from_prev: bool,
    /// Intermediate transfer walk seconds BEFORE this leg (`0` for leg 0 or stay-seated).
    pub transfer_walk_before_sec: u32,
    pub run_key: TransitRunKey,
}

impl CandidateTransitLeg {
    /// Effective departure epoch (RT if available and in RT pass, else scheduled).
    #[inline]
    pub fn eff_dep_sec(&self) -> i64 {
        self.rt_dep
            .map(|r| r.get())
            .unwrap_or_else(|| self.sched_dep.get())
    }

    /// Effective arrival epoch (RT if available and in RT pass, else scheduled).
    #[inline]
    pub fn eff_arr_sec(&self) -> i64 {
        self.rt_arr
            .map(|r| r.get())
            .unwrap_or_else(|| self.sched_arr.get())
    }
}

/// Deduplicated candidate itinerary returned by RAPTOR prior to MEAT DP / MC scoring.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateItinerary {
    /// First non-footpath (transit) leg scheduled departure.
    pub dep_sched: SchedEpoch,
    /// Last non-footpath (transit) leg scheduled arrival.
    pub arr_sched: SchedEpoch,
    /// First non-footpath (transit) leg realtime departure (when reported).
    pub dep_rt: Option<RtEpoch>,
    /// Last non-footpath (transit) leg realtime arrival (when reported).
    pub arr_rt: Option<RtEpoch>,
    /// Unscaled origin cluster access seconds (never mutates `dep_sched`!).
    pub origin_access_sec: u32,
    /// Unscaled destination cluster access seconds (never mutates `arr_sched`!).
    pub dest_access_sec: u32,
    /// Number of real transfers (stay-seated `block_id` continuations count as 0).
    pub transfers: u8,
    /// Transit-only sequence used strictly for deduplication.
    pub transit_keys: Vec<TransitRunKey>,
    pub legs: Vec<CandidateTransitLeg>,
    /// Whether this candidate came from the static fallback pass.
    pub from_static_pass: bool,
    /// Risk upper bound score accumulated across legs (lower is safer).
    pub risk_upper_bound: i64,
    /// K-sweep profile multiplier that produced this candidate.
    pub k_sweep_scale_bps: u32,
}

impl CandidateItinerary {
    /// Effective arrival seconds for sorting/comparison.
    #[inline]
    pub fn eff_arr_sec(&self) -> i64 {
        if self.from_static_pass {
            self.arr_sched.get()
        } else {
            self.arr_rt
                .map(|r| r.get())
                .unwrap_or_else(|| self.arr_sched.get())
        }
    }

    /// Effective departure seconds of first transit leg.
    #[inline]
    pub fn eff_dep_sec(&self) -> i64 {
        if self.from_static_pass {
            self.dep_sched.get()
        } else {
            self.dep_rt
                .map(|r| r.get())
                .unwrap_or_else(|| self.dep_sched.get())
        }
    }

    /// Scheduled departure in whole minutes (since Unix epoch).
    #[inline]
    pub const fn dep_min(&self) -> i64 {
        self.dep_sched.get().div_euclid(60)
    }

    /// Scheduled arrival in whole minutes (since Unix epoch).
    #[inline]
    pub const fn arr_min(&self) -> i64 {
        self.arr_sched.get().div_euclid(60)
    }
}

/// Scales an **intermediate** transfer walk duration by `WalkPace` and K-sweep multiplier.
///
/// NOTE: Origin and destination `access_sec` MUST NEVER be passed to this function.
#[inline]
pub fn scale_intermediate_transfer_sec(
    base_sec: u32,
    walk_pace: WalkPace,
    k_sweep_scale: f64,
) -> u32 {
    let paced = match walk_pace {
        WalkPace::Fast => (f64::from(base_sec) * 0.70).round().max(0.0),
        WalkPace::Normal => f64::from(base_sec),
        WalkPace::Relaxed3 => f64::from(base_sec) + 180.0,
        WalkPace::Relaxed5 => f64::from(base_sec) + 300.0,
    };
    let scaled = (paced * k_sweep_scale.max(0.5)).round().max(0.0);
    if scaled.is_finite() {
        scaled as u32
    } else {
        base_sec
    }
}

#[derive(Debug, Clone)]
struct Label {
    dep_sched_sec: i64,
    arr_sec: i64,
    earliest_possible_arr_sec: i64,
    transfers: u8,
    risk_upper_bound: i64,
    stop: u32,
    origin_access_sec: u32,
    legs: Vec<CandidateTransitLeg>,
    last_trip: u32,
    visited_trips: Vec<u32>,
}

/// Stochastic-safe profile Pareto dominance check: `a` strictly dominates `b`
/// only if `a` departs no earlier (`a.dep_sched >= b.dep_sched`), beats `b` by
/// more than `slack_sec` on arrival, has `<=` transfers, AND has `<=` risk
/// upper bound.
#[inline]
fn label_dominates(a: &Label, b: &Label, slack_sec: i64) -> bool {
    a.dep_sched_sec >= b.dep_sched_sec
        && a.transfers <= b.transfers
        && a.risk_upper_bound <= b.risk_upper_bound
        && a.arr_sec.saturating_add(slack_sec) < b.arr_sec
}

/// Inserts `cand` into a stop bag using risk-augmented Pareto dominance.
/// Keeps distinct transit sequences so slower-but-safer direct options survive.
fn insert_label(bag: &mut Vec<Label>, cand: Label, slack_sec: i64, max_len: usize) -> bool {
    // Reject if identical transit sequence already exists with equal or better arrival.
    if let Some(pos) = bag.iter().position(|existing| {
        existing.legs.len() == cand.legs.len()
            && existing
                .legs
                .iter()
                .zip(cand.legs.iter())
                .all(|(x, y)| x.run_key == y.run_key)
    }) {
        if cand.arr_sec < bag[pos].arr_sec {
            bag[pos] = cand;
            return true;
        }
        return false;
    }

    if bag
        .iter()
        .any(|existing| label_dominates(existing, &cand, slack_sec))
    {
        return false;
    }

    // Remove labels strictly dominated by `cand`.
    bag.retain(|existing| !label_dominates(&cand, existing, slack_sec));
    bag.push(cand);

    if bag.len() > max_len {
        // Prioritize fewer transfers, lower risk, then earlier arrival.
        bag.sort_by_key(|l| (l.transfers, l.arr_sec, l.risk_upper_bound));
        bag.truncate(max_len);
    }
    true
}

/// Executes a single RAPTOR pass (either RT or static fallback) for one
/// K-sweep intermediate transfer-time multiplier.
#[allow(clippy::too_many_arguments)]
fn run_single_pass<T: TimetableView, F: ForecastSource>(
    view: &T,
    forecast: &F,
    origin_access: &[ClusterAccess],
    dest_access_map: &HashMap<u32, u32>,
    min_dep: SchedEpoch,
    max_dep: SchedEpoch,
    mode: TicketMode,
    walk_pace: WalkPace,
    max_transfers: u8,
    k_sweep_scale: f64,
    use_rt: bool,
    config: &RaptorConfig,
    corridor: Option<&BackwardCorridorBound>,
) -> Vec<CandidateItinerary> {
    let n_stops = view.n_stops();
    let max_legs = usize::from(max_transfers) + 1;
    let recovery_margin = config.corridor_config.max_recovery_margin_sec();
    let slack_sec = config.risk_slack_sec.max(0);

    // Best arrival observed at destination cluster per departure epoch & transfers:
    // `(dep_sched_sec, arr_sec, transfers)` used strictly for profile- and
    // transfer-admissible corridor pruning (only prunes against a feasible trip
    // departing >= `dep_sched_sec` with `<= cand_transfers`).
    let mut dest_frontier: Vec<(i64, i64, u8)> = Vec::new();
    let mut dest_labels: Vec<Label> = Vec::new();

    let best_arr_at_or_after =
        |frontier: &[(i64, i64, u8)], dep_sec: i64, max_t: u8| -> Option<i64> {
            frontier
                .iter()
                .filter(|&&(d, _, tr)| d >= dep_sec && tr <= max_t)
                .map(|&(_, a, _)| a)
                .min()
        };

    // Per-round stop bags: `round_bags[r][stop]`.
    // Round 0 is the virtual origin seed (no transit legs yet); we scan leg 0
    // explicitly from origin_access stops enforcing `[min_dep, max_dep]` on the
    // first transit leg's `sched_dep`.
    let mut cur_bags: Vec<Vec<Label>> = vec![Vec::new(); n_stops];
    let mut marked_stops: HashSet<u32> = HashSet::new();

    // ---- Round 1: First transit leg from ALL origin cluster platforms ----
    // Origin `access_sec` is UNSCALED and NEVER shifts `sched_dep` or `[min_dep, max_dep]`.
    for oa in origin_access {
        for (route, board_pos) in view.routes_at_stop(oa.stop) {
            for trip in view.route_trips(route) {
                if use_rt && view.trip_state(trip) == RealtimeState::Cancelled {
                    continue;
                }
                let Some(meta) = view.trip_meta(trip) else {
                    continue;
                };
                if !mode_allows_service(mode, meta.is_long_distance) {
                    continue;
                }
                if !use_rt && meta.is_added_or_duplicated {
                    continue;
                }
                let sts = view.trip_stop_times(trip);
                let Some(board_st) = sts.get(board_pos as usize) else {
                    continue;
                };
                if !board_st.pickup {
                    continue;
                }
                // Window check strictly on FIRST TRANSIT leg's scheduled departure.
                if board_st.sched_dep < min_dep || board_st.sched_dep > max_dep {
                    continue;
                }
                let board_rt = view.trip_stop_rt(trip, board_pos as usize);
                if use_rt && board_rt.is_unavailable() {
                    continue;
                }
                let Some(board_sid) = view.stop_id(board_st.stop).cloned() else {
                    continue;
                };
                let rt_dep = if use_rt {
                    board_rt.rt_dep(board_st.sched_dep)
                } else {
                    None
                };

                for (apos, alight_st) in sts.iter().enumerate().skip(board_pos as usize + 1) {
                    if !alight_st.drop_off {
                        continue;
                    }
                    let alight_rt = view.trip_stop_rt(trip, apos);
                    if use_rt && alight_rt.is_unavailable() {
                        continue;
                    }
                    let rt_arr = if use_rt {
                        alight_rt.rt_arr(alight_st.sched_arr)
                    } else {
                        None
                    };
                    let eff_arr = rt_arr
                        .map(|r| r.get())
                        .unwrap_or_else(|| alight_st.sched_arr.get());
                    let earliest_arr = alight_st
                        .sched_arr
                        .get()
                        .min(eff_arr)
                        .saturating_sub(recovery_margin);

                    // Profile- and transfer-admissible backward corridor check.
                    if let Some(corr) = corridor {
                        if !corr.is_stop_reachable(alight_st.stop) {
                            continue;
                        }
                        if !config.retain_direct_and_one_transfer
                            && let Some(best_later_arr) =
                                best_arr_at_or_after(&dest_frontier, board_st.sched_dep.get(), 0)
                            && !corr.can_beat_limit(
                                alight_st.stop,
                                earliest_arr,
                                best_later_arr.saturating_add(slack_sec),
                            )
                        {
                            continue;
                        }
                    }

                    let Some(alight_sid) = view.stop_id(alight_st.stop).cloned() else {
                        continue;
                    };
                    let Ok(run_key) = TransitRunKey::try_new(
                        LegKind::Transit,
                        meta.operator_uid.clone(),
                        meta.journey_uid.clone(),
                        board_sid.clone(),
                        alight_sid.clone(),
                        board_st.sched_dep,
                    ) else {
                        continue;
                    };

                    let risk_score = forecast
                        .event_forecast(&meta.journey_uid, alight_st.seq)
                        .map(|fc| fc.risk_upper_bound_score())
                        .unwrap_or(0);

                    let leg = CandidateTransitLeg {
                        trip_idx: trip,
                        line_name: meta.line_name.clone(),
                        service_class: meta.service_class.clone(),
                        is_long_distance: meta.is_long_distance,
                        board_stop_idx: board_st.stop,
                        alight_stop_idx: alight_st.stop,
                        board_stop: board_sid.clone(),
                        alight_stop: alight_sid,
                        board_stop_name: view.stop_name(board_st.stop).to_string(),
                        alight_stop_name: view.stop_name(alight_st.stop).to_string(),
                        board_seq: board_st.seq,
                        alight_seq: alight_st.seq,
                        sched_dep: board_st.sched_dep,
                        sched_arr: alight_st.sched_arr,
                        rt_dep,
                        rt_arr,
                        dep_delay_sec: if use_rt { board_rt.dep_delay_sec } else { None },
                        arr_delay_sec: if use_rt {
                            alight_rt.arr_delay_sec
                        } else {
                            None
                        },
                        rt_state: if use_rt {
                            alight_rt.state
                        } else {
                            RealtimeState::Scheduled
                        },
                        track_changed: use_rt
                            && (board_rt.track_changed || alight_rt.track_changed),
                        is_stay_seated_from_prev: false,
                        transfer_walk_before_sec: 0,
                        run_key,
                    };

                    let label = Label {
                        dep_sched_sec: board_st.sched_dep.get(),
                        arr_sec: eff_arr,
                        earliest_possible_arr_sec: earliest_arr,
                        transfers: 0,
                        risk_upper_bound: risk_score,
                        stop: alight_st.stop,
                        origin_access_sec: oa.access_sec,
                        legs: vec![leg],
                        last_trip: trip,
                        visited_trips: vec![trip],
                    };

                    if dest_access_map.contains_key(&alight_st.stop) {
                        dest_frontier.push((label.dep_sched_sec, label.arr_sec, label.transfers));
                        insert_label(
                            &mut dest_labels,
                            label,
                            slack_sec,
                            config.max_labels_per_bag * 4,
                        );
                    } else if (alight_st.stop as usize) < n_stops
                        && insert_label(
                            &mut cur_bags[alight_st.stop as usize],
                            label,
                            slack_sec,
                            config.max_labels_per_bag,
                        )
                    {
                        marked_stops.insert(alight_st.stop);
                    }
                }
            }
        }
    }

    // ---- Subsequent Rounds: Intermediate transfers + stay-seated continuations ----
    for _round in 1..max_legs {
        if marked_stops.is_empty() {
            break;
        }
        let mut next_bags: Vec<Vec<Label>> = vec![Vec::new(); n_stops];
        let mut next_marked: HashSet<u32> = HashSet::new();

        // Collect marked stops in deterministic sorted order.
        let mut sorted_marked: Vec<u32> = marked_stops.drain().collect();
        sorted_marked.sort_unstable();

        for from_stop in sorted_marked {
            let labels = cur_bags
                .get(from_stop as usize)
                .cloned()
                .unwrap_or_default();
            if labels.is_empty() {
                continue;
            }

            // Reachable boarding stops: same stop (0 walk, policy transfer) + closed footpaths.
            let mut transfer_targets: Vec<(u32, u32, bool)> = vec![(
                from_stop,
                view.base_transfer_sec(from_stop, from_stop),
                false,
            )];
            for fp in view.footpaths_from(from_stop) {
                transfer_targets.push((fp.to_stop, fp.walk_sec, fp.is_inter_level));
            }

            for label in &labels {
                let prev_trip = label.last_trip;
                let stay_next = view.stay_seated_next(prev_trip);
                let coupling_peers = view.coupling_peers_at(prev_trip, from_stop);

                for &(board_stop, base_walk_sec, _is_inter_level) in &transfer_targets {
                    let scaled_walk =
                        scale_intermediate_transfer_sec(base_walk_sec, walk_pace, k_sweep_scale);
                    for (route, board_pos) in view.routes_at_stop(board_stop) {
                        for trip in view.route_trips(route) {
                            if label.visited_trips.contains(&trip) {
                                continue;
                            }
                            if use_rt && view.trip_state(trip) == RealtimeState::Cancelled {
                                continue;
                            }
                            let Some(meta) = view.trip_meta(trip) else {
                                continue;
                            };
                            if !mode_allows_service(mode, meta.is_long_distance) {
                                continue;
                            }
                            if !use_rt && meta.is_added_or_duplicated {
                                continue;
                            }
                            let sts = view.trip_stop_times(trip);
                            let Some(board_st) = sts.get(board_pos as usize) else {
                                continue;
                            };
                            if !board_st.pickup {
                                continue;
                            }
                            let board_rt = view.trip_stop_rt(trip, board_pos as usize);
                            if use_rt && board_rt.is_unavailable() {
                                continue;
                            }

                            let is_stay_seated = board_stop == from_stop
                                && (stay_next == Some(trip) || coupling_peers.contains(&trip));
                            let req_walk = if is_stay_seated { 0 } else { scaled_walk };
                            let next_transfers = if is_stay_seated {
                                label.transfers
                            } else {
                                label.transfers.saturating_add(1)
                            };
                            if next_transfers > max_transfers {
                                continue;
                            }

                            let rt_dep = if use_rt {
                                board_rt.rt_dep(board_st.sched_dep)
                            } else {
                                None
                            };
                            let eff_dep = rt_dep
                                .map(|r| r.get())
                                .unwrap_or_else(|| board_st.sched_dep.get());
                            if eff_dep < label.arr_sec.saturating_add(i64::from(req_walk)) {
                                continue;
                            }

                            let Some(board_sid) = view.stop_id(board_st.stop).cloned() else {
                                continue;
                            };

                            for (apos, alight_st) in
                                sts.iter().enumerate().skip(board_pos as usize + 1)
                            {
                                if !alight_st.drop_off {
                                    continue;
                                }
                                let alight_rt = view.trip_stop_rt(trip, apos);
                                if use_rt && alight_rt.is_unavailable() {
                                    continue;
                                }
                                let rt_arr = if use_rt {
                                    alight_rt.rt_arr(alight_st.sched_arr)
                                } else {
                                    None
                                };
                                let eff_arr = rt_arr
                                    .map(|r| r.get())
                                    .unwrap_or_else(|| alight_st.sched_arr.get());
                                let earliest_arr = alight_st
                                    .sched_arr
                                    .get()
                                    .min(eff_arr)
                                    .saturating_sub(recovery_margin)
                                    .min(label.earliest_possible_arr_sec);

                                // Profile- and transfer-admissible backward corridor check.
                                // When retaining direct & 1-transfer candidates, never prune
                                // `next_transfers <= 1` labels via the frontier bound.
                                if let Some(corr) = corridor {
                                    if !corr.is_stop_reachable(alight_st.stop) {
                                        continue;
                                    }
                                    let skip_frontier = config.retain_direct_and_one_transfer
                                        && next_transfers <= 1;
                                    if !skip_frontier
                                        && let Some(best_later_arr) = best_arr_at_or_after(
                                            &dest_frontier,
                                            label.dep_sched_sec,
                                            next_transfers,
                                        )
                                        && !corr.can_beat_limit(
                                            alight_st.stop,
                                            earliest_arr,
                                            best_later_arr.saturating_add(slack_sec),
                                        )
                                    {
                                        continue;
                                    }
                                }

                                let Some(alight_sid) = view.stop_id(alight_st.stop).cloned() else {
                                    continue;
                                };
                                let Ok(run_key) = TransitRunKey::try_new(
                                    LegKind::Transit,
                                    meta.operator_uid.clone(),
                                    meta.journey_uid.clone(),
                                    board_sid.clone(),
                                    alight_sid.clone(),
                                    board_st.sched_dep,
                                ) else {
                                    continue;
                                };

                                let leg_risk = forecast
                                    .event_forecast(&meta.journey_uid, alight_st.seq)
                                    .map(|fc| fc.risk_upper_bound_score())
                                    .unwrap_or(0);

                                let leg = CandidateTransitLeg {
                                    trip_idx: trip,
                                    line_name: meta.line_name.clone(),
                                    service_class: meta.service_class.clone(),
                                    is_long_distance: meta.is_long_distance,
                                    board_stop_idx: board_st.stop,
                                    alight_stop_idx: alight_st.stop,
                                    board_stop: board_sid.clone(),
                                    alight_stop: alight_sid,
                                    board_stop_name: view.stop_name(board_st.stop).to_string(),
                                    alight_stop_name: view.stop_name(alight_st.stop).to_string(),
                                    board_seq: board_st.seq,
                                    alight_seq: alight_st.seq,
                                    sched_dep: board_st.sched_dep,
                                    sched_arr: alight_st.sched_arr,
                                    rt_dep,
                                    rt_arr,
                                    dep_delay_sec: if use_rt {
                                        board_rt.dep_delay_sec
                                    } else {
                                        None
                                    },
                                    arr_delay_sec: if use_rt {
                                        alight_rt.arr_delay_sec
                                    } else {
                                        None
                                    },
                                    rt_state: if use_rt {
                                        alight_rt.state
                                    } else {
                                        RealtimeState::Scheduled
                                    },
                                    track_changed: use_rt
                                        && (board_rt.track_changed || alight_rt.track_changed),
                                    is_stay_seated_from_prev: is_stay_seated,
                                    transfer_walk_before_sec: req_walk,
                                    run_key,
                                };

                                let mut new_legs = label.legs.clone();
                                new_legs.push(leg);
                                let mut new_visited = label.visited_trips.clone();
                                new_visited.push(trip);

                                let new_label = Label {
                                    dep_sched_sec: label.dep_sched_sec,
                                    arr_sec: eff_arr,
                                    earliest_possible_arr_sec: earliest_arr,
                                    transfers: next_transfers,
                                    risk_upper_bound: label
                                        .risk_upper_bound
                                        .saturating_add(leg_risk),
                                    stop: alight_st.stop,
                                    origin_access_sec: label.origin_access_sec,
                                    legs: new_legs,
                                    last_trip: trip,
                                    visited_trips: new_visited,
                                };

                                if dest_access_map.contains_key(&alight_st.stop) {
                                    dest_frontier.push((
                                        new_label.dep_sched_sec,
                                        new_label.arr_sec,
                                        new_label.transfers,
                                    ));
                                    insert_label(
                                        &mut dest_labels,
                                        new_label,
                                        slack_sec,
                                        config.max_labels_per_bag * 4,
                                    );
                                } else if (alight_st.stop as usize) < n_stops
                                    && insert_label(
                                        &mut next_bags[alight_st.stop as usize],
                                        new_label,
                                        slack_sec,
                                        config.max_labels_per_bag,
                                    )
                                {
                                    next_marked.insert(alight_st.stop);
                                }
                            }
                        }
                    }
                }
            }
        }
        cur_bags = next_bags;
        marked_stops = next_marked;
    }

    // Materialize CandidateItinerary records with first/last non-footpath leg timestamps.
    let scale_bps = (k_sweep_scale * 10_000.0).round() as u32;
    let mut out = Vec::with_capacity(dest_labels.len());
    for l in dest_labels {
        let (Some(first), Some(last)) = (l.legs.first(), l.legs.last()) else {
            continue;
        };
        if config.retain_direct_and_one_transfer
            && l.transfers > 1
            && let Some(best_later_arr) =
                best_arr_at_or_after(&dest_frontier, l.dep_sched_sec, l.transfers)
            && l.arr_sec > best_later_arr.saturating_add(slack_sec)
        {
            continue;
        }
        let dest_access_sec = dest_access_map.get(&l.stop).copied().unwrap_or(0);
        let transit_keys: Vec<TransitRunKey> =
            l.legs.iter().map(|leg| leg.run_key.clone()).collect();
        out.push(CandidateItinerary {
            dep_sched: first.sched_dep,
            arr_sched: last.sched_arr,
            dep_rt: first.rt_dep,
            arr_rt: last.rt_arr,
            origin_access_sec: l.origin_access_sec,
            dest_access_sec,
            transfers: l.transfers,
            transit_keys,
            legs: l.legs,
            from_static_pass: !use_rt,
            risk_upper_bound: l.risk_upper_bound,
            k_sweep_scale_bps: scale_bps,
        });
    }
    out
}

/// Deduplicates candidate itineraries across K-sweep profiles and static-vs-RT
/// passes strictly on `Vec<TransitRunKey>`.
///
/// Rule (plan §5.2 item 2): keep a `static_pass` entry ONLY when NO RT
/// counterpart shares the exact same `Vec<TransitRunKey>`.
pub fn deduplicate_candidates(candidates: Vec<CandidateItinerary>) -> Vec<CandidateItinerary> {
    let mut by_key: HashMap<Vec<TransitRunKey>, CandidateItinerary> = HashMap::new();
    for cand in candidates {
        match by_key.get(&cand.transit_keys) {
            None => {
                by_key.insert(cand.transit_keys.clone(), cand);
            }
            Some(existing) => {
                let replace = match (existing.from_static_pass, cand.from_static_pass) {
                    // RT ALWAYS replaces static counterpart with same transit sequence.
                    (true, false) => true,
                    // Never let static overwrite an RT entry.
                    (false, true) => false,
                    // Both same kind: prefer earlier arrival, then fewer transfers,
                    // then lower risk bound, then lower K-sweep scale (deterministic tie-break).
                    _ => {
                        (
                            cand.eff_arr_sec(),
                            cand.transfers,
                            cand.risk_upper_bound,
                            cand.k_sweep_scale_bps,
                        ) < (
                            existing.eff_arr_sec(),
                            existing.transfers,
                            existing.risk_upper_bound,
                            existing.k_sweep_scale_bps,
                        )
                    }
                };
                if replace {
                    by_key.insert(cand.transit_keys.clone(), cand);
                }
            }
        }
    }
    let mut out: Vec<CandidateItinerary> = by_key.into_values().collect();
    out.sort_by_key(|c| {
        (
            c.dep_sched.get(),
            c.arr_sched.get(),
            c.transfers,
            c.risk_upper_bound,
        )
    });
    out
}

/// Runs full K-sweep + RT + static-fallback stochastic-safe RAPTOR discovery.
pub fn discover_candidates<T: TimetableView, F: ForecastSource>(
    view: &T,
    forecast: &F,
    req: &QueryRequest,
    config: &RaptorConfig,
) -> Result<Vec<CandidateItinerary>> {
    req.validate()?;
    let origin_access = view.cluster_access_stops(&req.origin);
    if origin_access.is_empty() {
        return Err(RoutingError::UnknownOriginCluster(req.origin.to_string()));
    }
    let dest_access = view.cluster_access_stops(&req.destination);
    if dest_access.is_empty() {
        return Err(RoutingError::UnknownDestinationCluster(
            req.destination.to_string(),
        ));
    }
    let dest_access_map: HashMap<u32, u32> =
        dest_access.iter().map(|a| (a.stop, a.access_sec)).collect();

    let corridor = if config.enable_corridor_pruning {
        Some(compute_backward_corridor_bound(
            view,
            &req.destination,
            req.mode,
            config.corridor_config,
        ))
    } else {
        None
    };

    let scales: &[f64] = if config.k_sweep_scales.is_empty() {
        &[1.0]
    } else {
        &config.k_sweep_scales
    };

    let mut all_candidates = Vec::new();
    // RT passes across all K-sweep profiles.
    for &scale in scales {
        let found = run_single_pass(
            view,
            forecast,
            &origin_access,
            &dest_access_map,
            req.min_dep,
            req.max_dep,
            req.mode,
            req.walk_pace,
            req.max_transfers,
            scale,
            true,
            config,
            corridor.as_ref(),
        );
        all_candidates.extend(found);
    }
    // Static fallback passes (retained ONLY when no RT counterpart shares the transit sequence).
    for &scale in scales {
        let found = run_single_pass(
            view,
            forecast,
            &origin_access,
            &dest_access_map,
            req.min_dep,
            req.max_dep,
            req.mode,
            req.walk_pace,
            req.max_transfers,
            scale,
            false,
            config,
            corridor.as_ref(),
        );
        all_candidates.extend(found);
    }

    Ok(deduplicate_candidates(all_candidates))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use rtr_core::{
        AgencyId, ClusterEpoch, ClusterId, FeedId, JourneyUidKey, JourneyUidV2, OperatorUid,
    };

    fn mk_cand(
        line: &str,
        from_static_pass: bool,
        dep: i64,
        arr: i64,
        rt_arr: Option<i64>,
        k_bps: u32,
    ) -> CandidateItinerary {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let o = ClusterId::new(ClusterEpoch(1), StopId::new("a").unwrap());
        let d = ClusterId::new(ClusterEpoch(1), StopId::new("b").unwrap());
        let uid = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ICE".to_string(),
            line_token: line.to_string(),
            origin_cluster: o,
            dest_cluster: d,
            service_date: "2026-12-22".to_string(),
            disambig: line.to_string(),
        })
        .unwrap();
        let key = TransitRunKey::try_new(
            LegKind::Transit,
            op,
            uid,
            StopId::new("a").unwrap(),
            StopId::new("b").unwrap(),
            SchedEpoch::from_utc(dep),
        )
        .unwrap();
        CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(dep),
            arr_sched: SchedEpoch::from_utc(arr),
            dep_rt: None,
            arr_rt: rt_arr.map(RtEpoch::from_utc),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![key],
            legs: Vec::new(),
            from_static_pass,
            risk_upper_bound: 0,
            k_sweep_scale_bps: k_bps,
        }
    }

    #[test]
    fn dedup_prefers_rt_and_keeps_static_only_without_rt_counterpart() {
        let list = vec![
            mk_cand("ICE 40", true, 1000, 5000, None, 10_000),
            mk_cand("ICE 40", false, 1000, 5000, Some(5120), 8_500),
            mk_cand("ICE 40", false, 1000, 5000, Some(5120), 12_500),
            mk_cand("ICE 99", true, 2000, 6000, None, 10_000),
        ];
        let deduped = deduplicate_candidates(list);
        assert_eq!(deduped.len(), 2);
        let ice40 = deduped.iter().find(|c| c.dep_sched.get() == 1000).unwrap();
        assert!(!ice40.from_static_pass);
        assert_eq!(ice40.arr_rt.unwrap().get(), 5120);
        let ice99 = deduped.iter().find(|c| c.dep_sched.get() == 2000).unwrap();
        assert!(ice99.from_static_pass);
    }

    #[test]
    fn intermediate_scale_respects_walk_pace_presets() {
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Fast, 1.0),
            210
        );
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Normal, 1.0),
            300
        );
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Relaxed3, 1.0),
            480
        );
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Relaxed5, 1.0),
            600
        );
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Normal, 1.25),
            375
        );
    }
}
