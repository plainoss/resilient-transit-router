//! Joint MEAT risk evaluation and Student-`t` copula Monte Carlo rescoring
//! (salvaged from `engine/src/{meat,montecarlo}.rs`).
//!
//! Strictly avoids fabricated placeholder offsets: whenever [`ForecastSource`]
//! lacks data or reports staleness/degradation, quantile fields remain `None`
//! and [`ForecastAvailability`] explicitly reports the reason.

use rayon::prelude::*;
use rtr_core::{
    EpochSec, FactorVec, QueryRequest, RealtimeState, RiskProfile, RtEpoch, SchedEpoch, TicketMode,
    TransitRunKey, WalkPace,
};
use serde::{Deserialize, Serialize};

use crate::boarding::{BoardingScoringContext, LegBoardingAdvice, compute_leg_boarding_advice};
use crate::copula::{
    Chi2Params, StudentTCdfParams, credited_live_dep_delay_min, entropic_combine_two,
    entropic_combine_uniform, factor_copula_u_fast, precompute_pmf15_cdf, sample_delay_from_cdf15,
    sample_triangular_with, walk_triangular_params_with_platform,
};
use crate::corridor::BackwardCorridorBound;
use crate::error::Result;
use crate::forecast::{ForecastAvailability, ForecastSource, StopEventForecast};
use crate::pool::RoutingPool;
use crate::raptor::{
    CandidateItinerary, CandidateTransitLeg, RaptorConfig, discover_candidates,
    discover_candidates_with_corridor, is_false, is_zero_u32, scale_intermediate_transfer_sec,
};
use crate::rng::{AntitheticTrialRng, DEFAULT_MC_TRIALS, DeterministicRng, RngSeedRecord};
use crate::timetable_view::TimetableView;

/// Configuration for end-to-end routing + MEAT/MC scoring.
#[derive(Debug, Clone)]
pub struct RoutingConfig {
    pub raptor: RaptorConfig,
    pub rng_seed: u64,
    pub mc_trials: usize,
    pub miss_penalty_min: Option<f64>,
    /// Origin-local service-day midnight UTC anchor used to resolve
    /// `QueryRequest::deadline_min` into UTC epoch minutes.
    pub day_anchor: Option<EpochSec>,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            raptor: RaptorConfig::default(),
            rng_seed: 0x5254_5232_2026_1222,
            mc_trials: DEFAULT_MC_TRIALS,
            miss_penalty_min: None,
            day_anchor: None,
        }
    }
}

/// Scored transit leg inside a [`ResilientItinerary`].
///
/// `sched_*` and `rt_*` remain strictly separate types.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegSummary {
    pub trip_idx: u32,
    pub line_name: String,
    pub service_class: String,
    pub is_long_distance: bool,
    pub from_stop: String,
    pub from_name: String,
    pub to_stop: String,
    pub to_name: String,
    pub sched_dep: SchedEpoch,
    pub sched_arr: SchedEpoch,
    pub rt_dep: Option<RtEpoch>,
    pub rt_arr: Option<RtEpoch>,
    pub dep_delay_sec: Option<i32>,
    pub arr_delay_sec: Option<i32>,
    pub rt_state: RealtimeState,
    pub track_changed: bool,
    pub is_stay_seated_from_prev: bool,
    pub transfer_walk_before_sec: u32,
    #[serde(default)]
    pub base_transfer_walk_before_sec: u32,
    /// Transfer before this leg uses a per-request user walk override (`hub_walks`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_user_override: bool,
    /// Default (non-overridden) base walk seconds when `is_user_override` (else `0`).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub default_transfer_walk_before_sec: u32,
    #[serde(default)]
    pub board_seq: u32,
    #[serde(default)]
    pub alight_seq: u32,
    /// Internal timetable indices (skipped in JSON to keep API payloads unchanged).
    #[serde(skip)]
    pub board_stop_idx: u32,
    #[serde(skip)]
    pub alight_stop_idx: u32,
    pub has_forecast: bool,
    pub p_cancel: Option<f64>,
    pub p_delay_gt5: Option<f64>,
    pub p_delay_gt15: Option<f64>,
    pub expected_delay_min: Option<f64>,
}

/// Scored Monte Carlo metrics. Every probabilistic quantile field is `Option`
/// so missing forecasts never silently emit fabricated numbers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ItineraryMetrics {
    pub has_forecast: bool,
    pub expected_arr_min: Option<f64>,
    pub expected_duration_min: Option<f64>,
    pub p10_duration_min: Option<f64>,
    pub p50_duration_min: Option<f64>,
    pub p80_duration_min: Option<f64>,
    pub p90_duration_min: Option<f64>,
    pub p95_duration_min: Option<f64>,
    pub cvar90_duration_min: Option<f64>,
    pub entropic_score_min: Option<f64>,
    pub prob_no_missed_transfer: Option<f64>,
    #[serde(default)]
    pub transfer_catch_probs: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guided_transfer_catch_probs: Vec<Option<f64>>,
    pub prob_origin_cancel: Option<f64>,
    pub prob_on_time_10m: Option<f64>,
    pub prob_on_time_15m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob_arrive_by_deadline: Option<f64>,
    pub prob_zugbindung_lifted_20m: Option<f64>,
    pub prob_fahrgastrechte_60m: Option<f64>,
}

/// Final scored itinerary exposing first/last NON-footpath leg timestamps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResilientItinerary {
    pub id: String,
    pub dep_sched: SchedEpoch,
    pub arr_sched: SchedEpoch,
    pub dep_rt: Option<RtEpoch>,
    pub arr_rt: Option<RtEpoch>,
    /// Scheduled departure in whole epoch minutes (first transit leg).
    pub dep_min: i64,
    /// Scheduled arrival in whole epoch minutes (last transit leg).
    pub arr_min: i64,
    /// Scheduled duration in minutes (`last.sched_arr - first.sched_dep`), or
    /// the effective RT duration when `arr_sched < dep_sched` or an onward leg
    /// is only catchable because it departs later than scheduled.
    pub scheduled_duration_min: f64,
    /// Unscaled origin/destination cluster access seconds (never mutates `dep_min`).
    pub origin_access_sec: u32,
    pub dest_access_sec: u32,
    pub transfers: u8,
    pub from_static_pass: bool,
    pub transit_keys: Vec<TransitRunKey>,
    pub legs: Vec<LegSummary>,
    pub metrics: ItineraryMetrics,
    pub risk_upper_bound: i64,
}

/// Minimum triangular-walk floor (minutes) relative to the *paced* walk so a
/// `Fast` walk (0.7× base) still retains mass below the displayed walk.
#[inline]
fn paced_walk_floor_min(paced_walk_min: f64) -> f64 {
    (paced_walk_min * 0.7).max(1.5)
}

/// Effective guided-boarding walk floor combining hub physical floor with the
/// paced baseline floor (capped at baseline so `Fast` pace never pushes the
/// guided distribution above baseline).
#[inline]
fn effective_guided_floor_min(hub_floor_sec: u32, paced_walk_min: f64, same_platform: bool) -> f64 {
    let base_floor_min = paced_walk_floor_min(paced_walk_min);
    let hub_floor_min =
        (f64::from(hub_floor_sec) / 60.0).max(if same_platform { 1.5 } else { 2.0 });
    hub_floor_min.min(base_floor_min)
}

/// Returns `true` when transferring `prev -> next` is only feasible because `next`
/// runs late (`next.sched_dep < prev.sched_arr` with `next` available and departing
/// later than scheduled).
#[inline]
pub fn is_delayed_earlier_catch_pair(
    prev_sched_arr: SchedEpoch,
    next_sched_dep: SchedEpoch,
    next_rt_dep: Option<RtEpoch>,
    next_rt_state: RealtimeState,
) -> bool {
    next_sched_dep.get() < prev_sched_arr.get()
        && !next_rt_state.is_unavailable()
        && next_rt_dep.is_some_and(|d| d.get() > next_sched_dep.get())
}

/// Returns `true` when any transfer is only feasible because the onward
/// train runs late (`next.sched_dep < prev.sched_arr` with `next` available
/// and actually departing later than scheduled).
#[inline]
fn legs_have_delayed_earlier_catch(legs: &[LegSummary]) -> bool {
    legs.windows(2).any(|w| {
        let (Some(prev), Some(next)) = (w.first(), w.get(1)) else {
            return false;
        };
        is_delayed_earlier_catch_pair(prev.sched_arr, next.sched_dep, next.rt_dep, next.rt_state)
    })
}

#[inline]
fn candidate_legs_have_delayed_earlier_catch(legs: &[CandidateTransitLeg]) -> bool {
    legs.windows(2).any(|w| {
        let (Some(prev), Some(next)) = (w.first(), w.get(1)) else {
            return false;
        };
        is_delayed_earlier_catch_pair(prev.sched_arr, next.sched_dep, next.rt_dep, next.rt_state)
    })
}

impl ResilientItinerary {
    /// Returns `true` when any transfer is only feasible because the onward
    /// train runs late (`next.sched_dep < prev.sched_arr` with `next` available
    /// and actually departing later than scheduled).
    pub fn has_delayed_earlier_catch(&self) -> bool {
        legs_have_delayed_earlier_catch(&self.legs)
    }
}

/// End-to-end routing response returned by `rtr-routing`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteResponse {
    pub origin: String,
    pub destination: String,
    pub mode: TicketMode,
    pub walk_pace: WalkPace,
    pub risk_profile: RiskProfile,
    pub theta: f32,
    pub forecast_availability: ForecastAvailability,
    pub rng_record: RngSeedRecord,
    pub itineraries: Vec<ResilientItinerary>,
    pub best_tradeoff_id: Option<String>,
    pub best_reliable_id: Option<String>,
    pub best_mean_id: Option<String>,
    pub best_cvar90_id: Option<String>,
    pub best_p90_id: Option<String>,
}

/// Deterministic itinerary ID derived from `Vec<TransitRunKey>` (independent
/// of wall-clock or restart time).
fn deterministic_itinerary_id(keys: &[TransitRunKey]) -> String {
    let mut parts = String::new();
    for k in keys {
        parts.push_str(k.journey_uid().as_str());
        parts.push(':');
        parts.push_str(k.board_stop().as_str());
        parts.push('>');
        parts.push_str(k.alight_stop().as_str());
        parts.push('@');
        parts.push_str(&k.sched_dep().get().to_string());
        parts.push('|');
    }
    let hex = rtr_core::sha256_hex(parts.as_bytes());
    format!("it_{}", hex.get(0..12).unwrap_or("000000000000"))
}

#[inline]
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let clamped = p.clamp(0.0, 1.0);
    let idx = ((sorted.len() - 1) as f64 * clamped).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Computes the exact joint MEAT backward entropic value across a chain of
/// `(survival_prob, delay_min, miss_penalty_min)` segments (plan §5.2 item 6).
pub fn evaluate_joint_meat_dp(
    base_duration_min: f64,
    leg_expected_delays_min: &[f64],
    transfer_catch_probs: &[f64],
    miss_penalty_min: f64,
    theta: f64,
) -> f64 {
    let mut acc = base_duration_min;
    let n = leg_expected_delays_min.len();
    for i in (0..n).rev() {
        let d = leg_expected_delays_min[i].max(0.0);
        let stage_val = acc + d;
        if i < transfer_catch_probs.len() {
            let p_catch = transfer_catch_probs[i].clamp(0.0, 1.0);
            let missed_val = stage_val + miss_penalty_min.max(0.0);
            acc = entropic_combine_two(p_catch, stage_val, 1.0 - p_catch, missed_val, theta);
        } else {
            acc = stage_val;
        }
    }
    acc
}

/// Derives a stable per-itinerary RNG seed from the global seed and itinerary
/// ID so parallel scoring with `rayon` is 100% deterministic regardless of
/// thread scheduling order.
fn derive_itinerary_seed(global_seed: u64, itin_id: &str) -> u64 {
    let digest = rtr_core::sha256_bytes(format!("{global_seed}:{itin_id}").as_bytes());
    let mut bytes = [0u8; 8];
    if let Some(src) = digest.get(0..8) {
        bytes.copy_from_slice(src);
    }
    u64::from_le_bytes(bytes)
}

struct PrecompFc {
    loadings: [f64; FactorVec::DIM],
    idio_sd: f64,
    surv: f64,
    moln: Option<crate::forecast::MolnParams>,
    pmf_probs: [f64; crate::forecast::NUM_DELAY_BINS],
    pmf_cdfs: [f64; crate::forecast::NUM_DELAY_BINS],
}

struct PrecompLeg {
    sched_dep_min: f64,
    sched_arr_min: f64,
    live_dep_delay_min: f64,
    obs_arr_delay_min: f64,
    min_arr_floor: f64,
    is_stay_seated: bool,
    is_unavailable: bool,
    walk_params: (f64, f64, f64),
    guided_walk_params: Option<(f64, f64, f64)>,
    fc: Option<PrecompFc>,
}

/// Runs antithetic Student-`t` copula Monte Carlo over one candidate itinerary.
/// Returns `ItineraryMetrics::default()` (`has_forecast = false`, all quantiles
/// `None`) when no leg has a forecast, **or** when any leg that has not yet alighted
/// (`alight time > wall_clock_now`) lacks one: a leg without a forecast would silently
/// fall back to its observed/zero delay and produce a degenerate, overconfident
/// distribution (P10 = P50 = P90). Legs that already ran keep their observed delay.
#[allow(clippy::too_many_arguments)]
fn rescore_candidate(
    cand: &CandidateItinerary,
    leg_forecasts: &[Option<&StopEventForecast>],
    t_params: Option<&StudentTCdfParams>,
    chi2_params: Option<&Chi2Params>,
    req: &QueryRequest,
    miss_penalty_min: f64,
    deadline_epoch_min: Option<f64>,
    itin_seed: u64,
    trials: usize,
    wall_clock_now: i64,
    ctx: Option<&BoardingScoringContext<'_>>,
    cand_advices: Option<&[LegBoardingAdvice]>,
) -> ItineraryMetrics {
    let any_forecast = leg_forecasts.iter().any(Option::is_some);
    if !any_forecast {
        return ItineraryMetrics::default();
    }
    let uncovered_future_leg = cand.legs.iter().enumerate().any(|(i, leg)| {
        leg_forecasts.get(i).copied().flatten().is_none()
            && leg.rt_arr.map_or(leg.sched_arr.get(), |r| r.get()) > wall_clock_now
    });
    if uncovered_future_leg {
        return ItineraryMetrics::default();
    }

    let precomp: Vec<PrecompLeg> = cand
        .legs
        .iter()
        .enumerate()
        .map(|(i, leg)| {
            let sched_dep_min = leg.sched_dep.get() as f64 / 60.0;
            let sched_arr_min = leg.sched_arr.get() as f64 / 60.0;
            let live_dep_delay_min = leg
                .dep_delay_sec
                .map(|s| credited_live_dep_delay_min((s as f64 / 60.0).round() as i32))
                .unwrap_or(0.0);
            let obs_arr_delay_min = leg
                .arr_delay_sec
                .map(|s| f64::from(s) / 60.0)
                .unwrap_or(0.0);
            let min_arr_floor = leg
                .rt_arr
                .map(|r| r.get() as f64 / 60.0)
                .map_or(sched_arr_min - 15.0, |rt| rt.max(sched_arr_min - 15.0));
            let walk_params = if i > 0 && !leg.is_stay_seated_from_prev {
                if leg.is_user_override {
                    // Deliberate user walk: pace applied once to the base walk, no hub
                    // platform-delta inflation (copula `is_user_override` branch).
                    let eff_walk_min = f64::from(scale_intermediate_transfer_sec(
                        leg.base_transfer_walk_before_sec,
                        req.walk_pace,
                        1.0,
                    )) / 60.0;
                    walk_triangular_params_with_platform(
                        eff_walk_min,
                        paced_walk_floor_min(eff_walk_min),
                        true,
                        req.walk_pace,
                        leg.transfer_is_same_platform,
                        leg.transfer_is_same_island,
                        leg.transfer_distance_m,
                    )
                } else {
                    // The walk the UI shows (and RAPTOR feasibility uses) is the base walk scaled
                    // by the requested pace (Fast x0.7, Relaxed +3/+5 min). The MC must centre its
                    // walk distribution on that same paced walk (k-sweep scale stays excluded),
                    // otherwise a "Fast" 5m walk is sampled as the unscaled ~7m one and the
                    // transfer reads 0% catch next to a visible positive buffer.
                    let paced_walk_min = if leg.base_transfer_walk_before_sec == 0 {
                        0.0
                    } else {
                        f64::from(scale_intermediate_transfer_sec(
                            leg.base_transfer_walk_before_sec,
                            req.walk_pace,
                            1.0,
                        )) / 60.0
                    };
                    walk_triangular_params_with_platform(
                        paced_walk_min.max(1.0),
                        // Floor relative to the *paced* walk (as for user overrides): with the
                        // unscaled base a Fast walk (0.7x base) would sit exactly on its floor
                        // and the distribution would have no mass below the displayed walk.
                        paced_walk_floor_min(paced_walk_min),
                        false,
                        req.walk_pace,
                        leg.transfer_is_same_platform,
                        leg.transfer_is_same_island,
                        leg.transfer_distance_m,
                    )
                }
            } else {
                (0.0, 0.0, 0.0)
            };
            let guided_walk_params = if i > 0
                && !leg.is_stay_seated_from_prev
                && !leg.is_user_override
                && let Some(bctx) = ctx
                && let Some(prev_leg) = cand.legs.get(i - 1)
            {
                let computed_advice;
                let sugg_opt = match cand_advices.and_then(|advs| advs.get(i - 1)) {
                    Some(a) => a.boarding_suggestion.as_ref(),
                    None if cand_advices.is_none() => {
                        computed_advice = compute_leg_boarding_advice(
                            bctx.view,
                            bctx.platform_layouts,
                            bctx.formation_provider,
                            prev_leg,
                            Some(leg),
                            req.walk_pace,
                        );
                        computed_advice.boarding_suggestion.as_ref()
                    }
                    None => None,
                };
                sugg_opt.map(|sugg| {
                    let paced_walk_min = if leg.base_transfer_walk_before_sec == 0 {
                        0.0
                    } else {
                        f64::from(scale_intermediate_transfer_sec(
                            leg.base_transfer_walk_before_sec,
                            req.walk_pace,
                            1.0,
                        )) / 60.0
                    };
                    let floor_sec = bctx.hub_floor_sec(
                        prev_leg.alight_stop_idx,
                        leg.board_stop_idx,
                        leg.base_transfer_walk_before_sec,
                    );
                    let eff_floor_min = effective_guided_floor_min(
                        floor_sec,
                        paced_walk_min,
                        leg.transfer_is_same_platform,
                    );
                    let guided_walk_min = (paced_walk_min.max(1.0)
                        - f64::from(sugg.estimated_savings_sec) / 60.0)
                        .max(eff_floor_min)
                        .min(paced_walk_min.max(1.0));
                    walk_triangular_params_with_platform(
                        guided_walk_min,
                        eff_floor_min,
                        false,
                        req.walk_pace,
                        leg.transfer_is_same_platform,
                        leg.transfer_is_same_island,
                        leg.transfer_distance_m,
                    )
                })
            } else {
                None
            };
            let fc = leg_forecasts.get(i).copied().flatten().map(|f| {
                let mut loadings = [0.0f64; FactorVec::DIM];
                for (dst, &src) in loadings.iter_mut().zip(f.factor_vec.as_slice().iter()) {
                    *dst = f64::from(src);
                }
                let (pmf_probs, pmf_cdfs) = precompute_pmf15_cdf(&f.pmf15);
                PrecompFc {
                    loadings,
                    idio_sd: f64::from(f.idio_sd).max(0.0),
                    surv: (1.0 - f.p_cancel.clamp(0.0, 1.0)).max(1e-9),
                    moln: f.moln,
                    pmf_probs,
                    pmf_cdfs,
                }
            });
            PrecompLeg {
                sched_dep_min,
                sched_arr_min,
                live_dep_delay_min,
                obs_arr_delay_min,
                min_arr_floor,
                is_stay_seated: leg.is_stay_seated_from_prev,
                is_unavailable: leg.rt_state.is_unavailable(),
                walk_params,
                guided_walk_params,
                fc,
            }
        })
        .collect();

    let n_trials = trials.max(2);
    let pairs = n_trials.div_ceil(2);
    let mut rng = DeterministicRng::from_seed(itin_seed);
    let mut normals = Vec::with_capacity(FactorVec::DIM + precomp.len() * 2);
    let mut uniforms = Vec::with_capacity(precomp.len() * 2);

    let theta = f64::from(req.theta.max(0.0));
    let dep0_min = cand.dep_sched.get() as f64 / 60.0;
    let cand_arr_min = cand.arr_sched.get() as f64 / 60.0;
    let has_delayed_catch = cand.arr_sched.get() < cand.dep_sched.get()
        || candidate_legs_have_delayed_earlier_catch(&cand.legs);
    let (plan_dep_min, plan_arr_min, sched_dur_min) = if has_delayed_catch {
        let dep_eff_min = cand.dep_rt.map_or(cand.dep_sched.get(), RtEpoch::get) as f64 / 60.0;
        let arr_eff_min = cand.arr_rt.map_or(cand.arr_sched.get(), RtEpoch::get) as f64 / 60.0;
        (
            dep_eff_min,
            arr_eff_min,
            (arr_eff_min - dep_eff_min).max(0.0),
        )
    } else {
        (dep0_min, cand_arr_min, (cand_arr_min - dep0_min).max(0.0))
    };
    let miss_pen_tr = miss_penalty_min.max(0.0);
    let miss_pen_cancel = miss_penalty_min.max(0.0);

    let mut dur_samples = Vec::with_capacity(pairs * 2);
    let mut origin_cancels = 0usize;
    let mut missed_transfer_trials = 0usize;
    let n_transfers = precomp.len().saturating_sub(1);
    let mut transfer_attempts = vec![0usize; n_transfers];
    let mut transfer_misses = vec![0usize; n_transfers];
    let mut guided_transfer_misses = vec![0usize; n_transfers];
    let mut on_time_10 = 0usize;
    let mut on_time_15 = 0usize;
    let mut arrive_by_deadline = 0usize;
    let mut zug_lift_20 = 0usize;
    let mut fgr_60 = 0usize;

    let mut last_chi2_w = 1.0f64;

    for pair_idx in 0..pairs {
        for sub in 0..2 {
            let is_anti = sub == 1;
            let mut trng = AntitheticTrialRng::new(&mut rng, is_anti, &mut normals, &mut uniforms);

            // Macro latent factors shared across all legs in this trial.
            let mut z_macro = [0.0f64; FactorVec::DIM];
            for zm in &mut z_macro {
                *zm = trng.gen_std_normal();
            }

            // Shared Student-t scale factor (exact chi^2 draw for continuous nu >= 3.0).
            let t_scale = match (t_params, chi2_params) {
                (Some(tp), Some(cp)) => {
                    if !is_anti {
                        last_chi2_w = cp.sample(trng.rng);
                    }
                    (tp.df / last_chi2_w.max(1e-12)).sqrt()
                }
                _ => 1.0,
            };

            let mut cur_arr_min = plan_dep_min;
            let mut trial_canceled = false;
            let mut trial_missed = false;
            let mut miss_extra_penalty = 0.0f64;

            for (i, leg) in precomp.iter().enumerate() {
                if i > 0 {
                    let ti = i - 1;
                    if let Some(att) = transfer_attempts.get_mut(ti) {
                        *att += 1;
                    }
                    if !leg.is_stay_seated {
                        let (w_min, w_mode, w_max) = leg.walk_params;
                        let u_walk = trng.gen_u();
                        let walk = sample_triangular_with(|| u_walk, w_min, w_mode, w_max);
                        let eff_dep_min = leg.sched_dep_min + leg.live_dep_delay_min;
                        if cur_arr_min + walk > eff_dep_min {
                            trial_missed = true;
                            if let Some(ms) = transfer_misses.get_mut(ti) {
                                *ms += 1;
                            }
                            miss_extra_penalty += miss_pen_tr;
                        }
                        if let Some((gw_min, gw_mode, gw_max)) = leg.guided_walk_params {
                            let walk_guided =
                                sample_triangular_with(|| u_walk, gw_min, gw_mode, gw_max);
                            if cur_arr_min + walk_guided > eff_dep_min
                                && let Some(gms) = guided_transfer_misses.get_mut(ti)
                            {
                                *gms += 1;
                            }
                        }
                    }
                }

                if leg.is_unavailable {
                    if i == 0 {
                        trial_canceled = true;
                    } else {
                        trial_missed = true;
                    }
                    miss_extra_penalty += miss_pen_cancel;
                    cur_arr_min = cur_arr_min.max(plan_arr_min);
                    break;
                }

                // Sample survival and arrival delay via 16-factor Student-t copula.
                let eps_e = trng.gen_std_normal();
                let delay_min = if let Some(fc) = &leg.fc {
                    let u = factor_copula_u_fast(
                        &fc.loadings,
                        fc.idio_sd,
                        &z_macro,
                        eps_e,
                        t_scale,
                        t_params,
                    );
                    if u >= fc.surv {
                        if i == 0 {
                            trial_canceled = true;
                        } else {
                            trial_missed = true;
                        }
                        miss_extra_penalty += miss_pen_cancel;
                        cur_arr_min = cur_arr_min.max(plan_arr_min);
                        break;
                    } else {
                        let u_cond = (u / fc.surv).clamp(0.0, 1.0 - 1e-12);
                        if let Some(moln) = fc.moln {
                            moln.sample_from_u_cond(u_cond, -15.0)
                        } else {
                            sample_delay_from_cdf15(&fc.pmf_probs, &fc.pmf_cdfs, u_cond)
                        }
                    }
                } else {
                    leg.obs_arr_delay_min
                };

                cur_arr_min = (leg.sched_arr_min + delay_min).max(leg.min_arr_floor);
            }

            let total_dur = (cur_arr_min - plan_dep_min + miss_extra_penalty).max(0.0);
            let trial_arr_min = plan_dep_min + total_dur;
            let sched_delay = total_dur - sched_dur_min;

            if trial_canceled {
                origin_cancels += 1;
            }
            // "On plan" (`prob_no_missed_transfer`) means every leg ran AND every
            // transfer was caught. A cancelled origin train is NOT on plan; counting it
            // as such let the itinerary-level figure exceed an individual transfer's
            // catch probability (which is conditional on the origin train running).
            if trial_missed || trial_canceled {
                missed_transfer_trials += 1;
            }
            if sched_delay <= 10.0 && !trial_canceled && !trial_missed {
                on_time_10 += 1;
            }
            if sched_delay <= 15.0 && !trial_canceled && !trial_missed {
                on_time_15 += 1;
            }
            if let Some(dl_min) = deadline_epoch_min
                && trial_arr_min <= dl_min + 1e-9
            {
                arrive_by_deadline += 1;
            }
            if sched_delay >= 20.0 || (req.mode == TicketMode::Sparpreis && trial_missed) {
                zug_lift_20 += 1;
            }
            if sched_delay >= 60.0 {
                fgr_60 += 1;
            }

            let _ = pair_idx;
            dur_samples.push(total_dur);
        }
    }

    let total_n = dur_samples.len().max(1) as f64;
    let mean_dur: f64 = dur_samples.iter().sum::<f64>() / total_n;
    let entropic = entropic_combine_uniform(&dur_samples, theta);
    dur_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let p10 = percentile_sorted(&dur_samples, 0.10);
    let p50 = percentile_sorted(&dur_samples, 0.50);
    let p80 = percentile_sorted(&dur_samples, 0.80);
    let p90 = percentile_sorted(&dur_samples, 0.90);
    let p95 = percentile_sorted(&dur_samples, 0.95);

    let tail_start =
        ((dur_samples.len() as f64 * 0.90).floor() as usize).min(dur_samples.len() - 1);
    let tail = &dur_samples[tail_start..];
    let cvar90 = if tail.is_empty() {
        p90
    } else {
        tail.iter().sum::<f64>() / (tail.len() as f64)
    };

    ItineraryMetrics {
        has_forecast: true,
        expected_arr_min: Some(plan_dep_min + mean_dur),
        expected_duration_min: Some(mean_dur),
        p10_duration_min: Some(p10),
        p50_duration_min: Some(p50),
        p80_duration_min: Some(p80),
        p90_duration_min: Some(p90),
        p95_duration_min: Some(p95),
        cvar90_duration_min: Some(cvar90),
        entropic_score_min: Some(entropic),
        prob_no_missed_transfer: Some(1.0 - (missed_transfer_trials as f64 / total_n)),
        transfer_catch_probs: transfer_attempts
            .iter()
            .zip(transfer_misses.iter())
            .map(|(&att, &miss)| {
                if att > 0 {
                    (1.0 - (miss as f64 / att as f64)).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect(),
        guided_transfer_catch_probs: if ctx.is_some() && n_transfers > 0 {
            (0..n_transfers)
                .map(|ti| {
                    let has_guided = precomp
                        .get(ti + 1)
                        .is_some_and(|l| l.guided_walk_params.is_some());
                    if !has_guided {
                        return None;
                    }
                    let att = transfer_attempts.get(ti).copied().unwrap_or(0);
                    let miss = guided_transfer_misses.get(ti).copied().unwrap_or(0);
                    Some(if att > 0 {
                        (1.0 - (miss as f64 / att as f64)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    })
                })
                .collect()
        } else {
            Vec::new()
        },
        prob_origin_cancel: Some(origin_cancels as f64 / total_n),
        prob_on_time_10m: Some(on_time_10 as f64 / total_n),
        prob_on_time_15m: Some(on_time_15 as f64 / total_n),
        prob_arrive_by_deadline: deadline_epoch_min.map(|_| arrive_by_deadline as f64 / total_n),
        prob_zugbindung_lifted_20m: Some(zug_lift_20 as f64 / total_n),
        prob_fahrgastrechte_60m: Some(fgr_60 as f64 / total_n),
    }
}

/// Scores already-discovered [`CandidateItinerary`] values with joint MEAT /
/// Student-`t` copula Monte Carlo without mutating any global or clock state.
pub fn score_candidates<F: ForecastSource>(
    candidates: Vec<CandidateItinerary>,
    forecast: &F,
    req: &QueryRequest,
    wall_clock_now: EpochSec,
    config: &RoutingConfig,
) -> RouteResponse {
    score_candidates_with_context(candidates, forecast, req, wall_clock_now, config, None)
}

/// Scores already-discovered [`CandidateItinerary`] values with optional
/// [`BoardingScoringContext`] to evaluate distinct baseline vs. guided
/// transfer catch probabilities (`guided_transfer_catch_probs`).
pub fn score_candidates_with_context<F: ForecastSource>(
    candidates: Vec<CandidateItinerary>,
    forecast: &F,
    req: &QueryRequest,
    wall_clock_now: EpochSec,
    config: &RoutingConfig,
    ctx: Option<&BoardingScoringContext<'_>>,
) -> RouteResponse {
    score_candidates_with_advices(candidates, forecast, req, wall_clock_now, config, ctx, None)
}

/// Scores already-discovered [`CandidateItinerary`] values with optional
/// [`BoardingScoringContext`] and optional precomputed per-candidate
/// [`LegBoardingAdvice`] slices (index-aligned with `candidates`) to avoid
/// recomputing boarding advice during Monte Carlo scoring.
pub fn score_candidates_with_advices<F: ForecastSource>(
    candidates: Vec<CandidateItinerary>,
    forecast: &F,
    req: &QueryRequest,
    wall_clock_now: EpochSec,
    config: &RoutingConfig,
    ctx: Option<&BoardingScoringContext<'_>>,
    precomputed_advices: Option<&[Vec<LegBoardingAdvice>]>,
) -> RouteResponse {
    let meta = forecast.meta();
    let availability = meta.effective_availability(wall_clock_now);
    let miss_pen = req
        .miss_penalty_min
        .or(config.miss_penalty_min)
        .unwrap_or_else(|| f64::from(req.risk.default_miss_penalty_min()));
    let deadline_epoch_min = req.deadline_min.map(|dl| {
        let anchor_sec = config.day_anchor.map_or_else(
            || req.min_dep.get() - req.min_dep.get().rem_euclid(86_400),
            EpochSec::get,
        );
        anchor_sec as f64 / 60.0 + f64::from(dl)
    });
    let rng_record = RngSeedRecord::new(config.rng_seed, config.mc_trials);

    let t_params = StudentTCdfParams::new(meta.copula_nu);
    let chi2_params = Chi2Params::new(meta.copula_nu);
    let avail = availability.is_available();
    let score_one = |cand_idx: usize, cand: CandidateItinerary| -> ResilientItinerary {
        let id = deterministic_itinerary_id(&cand.transit_keys);
        let leg_forecasts: Vec<Option<&StopEventForecast>> = if avail {
            cand.legs
                .iter()
                .map(|l| forecast.event_forecast(l.run_key.journey_uid(), l.alight_seq))
                .collect()
        } else {
            vec![None; cand.legs.len()]
        };

        let metrics = if avail {
            let itin_seed = derive_itinerary_seed(config.rng_seed, &id);
            let cand_advices = precomputed_advices
                .and_then(|all| all.get(cand_idx))
                .map(Vec::as_slice);
            rescore_candidate(
                &cand,
                &leg_forecasts,
                t_params.as_ref(),
                chi2_params.as_ref(),
                req,
                miss_pen,
                deadline_epoch_min,
                itin_seed,
                config.mc_trials,
                wall_clock_now.get(),
                ctx,
                cand_advices,
            )
        } else {
            ItineraryMetrics::default()
        };

        let legs: Vec<LegSummary> = cand
            .legs
            .iter()
            .zip(leg_forecasts.iter())
            .map(|(l, fc)| LegSummary {
                trip_idx: l.trip_idx,
                line_name: l.line_name.clone(),
                service_class: l.service_class.clone(),
                is_long_distance: l.is_long_distance,
                from_stop: l.board_stop.to_string(),
                from_name: l.board_stop_name.clone(),
                to_stop: l.alight_stop.to_string(),
                to_name: l.alight_stop_name.clone(),
                sched_dep: l.sched_dep,
                sched_arr: l.sched_arr,
                rt_dep: l.rt_dep,
                rt_arr: l.rt_arr,
                dep_delay_sec: l.dep_delay_sec,
                arr_delay_sec: l.arr_delay_sec,
                rt_state: l.rt_state,
                track_changed: l.track_changed,
                is_stay_seated_from_prev: l.is_stay_seated_from_prev,
                transfer_walk_before_sec: l.transfer_walk_before_sec,
                base_transfer_walk_before_sec: l.base_transfer_walk_before_sec,
                is_user_override: l.is_user_override,
                default_transfer_walk_before_sec: l.default_transfer_walk_before_sec,
                board_seq: l.board_seq,
                alight_seq: l.alight_seq,
                board_stop_idx: l.board_stop_idx,
                alight_stop_idx: l.alight_stop_idx,
                has_forecast: fc.is_some(),
                p_cancel: fc.map(|f| f.p_cancel),
                p_delay_gt5: fc.map(|f| f.p_gt5),
                p_delay_gt15: fc.map(|f| f.p_gt15),
                expected_delay_min: fc.map(|f| f.expected_delay_min),
            })
            .collect();

        let dep_min = cand.dep_min();
        let arr_min = cand.arr_min();
        let has_delayed_catch =
            cand.arr_sched.get() < cand.dep_sched.get() || legs_have_delayed_earlier_catch(&legs);
        // Never emit a bogus 0m/6m scheduled duration across an RT-enabled transfer
        // to a heavily delayed train where `arr_sched` precedes `dep_sched` or an
        // onward leg's scheduled departure precedes the previous leg's arrival.
        let scheduled_duration_min = if has_delayed_catch {
            let dep_eff = cand.dep_rt.map_or(cand.dep_sched.get(), RtEpoch::get);
            let arr_eff = cand.arr_rt.map_or(cand.arr_sched.get(), RtEpoch::get);
            ((arr_eff - dep_eff) as f64 / 60.0).max(0.0)
        } else {
            ((cand.arr_sched.get() - cand.dep_sched.get()) as f64 / 60.0).max(0.0)
        };

        ResilientItinerary {
            id,
            dep_sched: cand.dep_sched,
            arr_sched: cand.arr_sched,
            dep_rt: cand.dep_rt,
            arr_rt: cand.arr_rt,
            dep_min,
            arr_min,
            scheduled_duration_min,
            origin_access_sec: cand.origin_access_sec,
            dest_access_sec: cand.dest_access_sec,
            transfers: cand.transfers,
            from_static_pass: cand.from_static_pass,
            transit_keys: cand.transit_keys,
            legs,
            metrics,
            risk_upper_bound: cand.risk_upper_bound,
        }
    };
    let itineraries: Vec<ResilientItinerary> = if !avail || candidates.len() <= 8 {
        candidates
            .into_iter()
            .enumerate()
            .map(|(i, c)| score_one(i, c))
            .collect()
    } else {
        candidates
            .into_par_iter()
            .enumerate()
            .map(|(i, c)| score_one(i, c))
            .collect()
    };

    let best_tradeoff_id = if req.deadline_min.is_some() {
        pick_best_tradeoff_with_deadline(&itineraries)
    } else {
        pick_best(&itineraries, |it| it.metrics.entropic_score_min)
    };
    let best_mean_id = pick_best(&itineraries, |it| it.metrics.expected_duration_min);
    let best_cvar90_id = pick_best(&itineraries, |it| it.metrics.cvar90_duration_min);
    let best_p90_id = pick_best(&itineraries, |it| it.metrics.p90_duration_min);
    let best_reliable_id = pick_best_reliable(&itineraries, req.deadline_min.is_some());

    RouteResponse {
        origin: req.origin.to_string(),
        destination: req.destination.to_string(),
        mode: req.mode,
        walk_pace: req.walk_pace,
        risk_profile: req.risk,
        theta: req.theta,
        forecast_availability: availability,
        rng_record,
        itineraries,
        best_tradeoff_id,
        best_reliable_id,
        best_mean_id,
        best_cvar90_id,
        best_p90_id,
    }
}

fn pick_best<G: Fn(&ResilientItinerary) -> Option<f64>>(
    itins: &[ResilientItinerary],
    key: G,
) -> Option<String> {
    let is_avail = |it: &ResilientItinerary| !it.legs.iter().any(|l| l.rt_state.is_unavailable());
    itins
        .iter()
        .filter_map(|it| key(it).map(|v| (!is_avail(it), v, it.id.as_str())))
        .min_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.2.cmp(b.2))
        })
        .map(|(_, _, id)| id.to_string())
}

fn pick_best_tradeoff_with_deadline(itins: &[ResilientItinerary]) -> Option<String> {
    let is_avail = |it: &ResilientItinerary| !it.legs.iter().any(|l| l.rt_state.is_unavailable());
    itins
        .iter()
        .filter_map(|it| {
            let ent = it.metrics.entropic_score_min?;
            let p_dl = it
                .metrics
                .prob_arrive_by_deadline
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let dl_tier: u8 = if p_dl >= 0.5 {
                0
            } else if p_dl > 0.0 {
                1
            } else {
                2
            };
            Some((!is_avail(it), dl_tier, ent, it.id.as_str()))
        })
        .min_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.3.cmp(b.3))
        })
        .map(|(_, _, _, id)| id.to_string())
}

fn pick_best_reliable(itins: &[ResilientItinerary], has_deadline: bool) -> Option<String> {
    const RELIABLE_TIER_THRESHOLD: f64 = 0.99;
    let is_avail = |it: &ResilientItinerary| !it.legs.iter().any(|l| l.rt_state.is_unavailable());
    itins
        .iter()
        .filter_map(|it| {
            let p = it.metrics.prob_on_time_15m.filter(|v| v.is_finite())?;
            let dur = it
                .metrics
                .expected_duration_min
                .filter(|v| v.is_finite())
                .unwrap_or(it.scheduled_duration_min);
            let dl_tier: u8 = if !has_deadline {
                0
            } else {
                let p_dl = it
                    .metrics
                    .prob_arrive_by_deadline
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0);
                if p_dl >= 0.5 {
                    0
                } else if p_dl > 0.0 {
                    1
                } else {
                    2
                }
            };
            // Any trip at >= 99% on-time is treated as practically certain; prefer the
            // fastest one instead of picking a 7h-31h itinerary for +0.1-0.2% MC noise.
            let is_top_tier = p >= RELIABLE_TIER_THRESHOLD;
            Some((
                !is_avail(it),
                dl_tier,
                !is_top_tier,
                is_top_tier,
                p,
                dur,
                it.id.as_str(),
            ))
        })
        .min_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| {
                    if a.3 {
                        // Both >= 99%: pick fastest first, then higher p.
                        a.5.total_cmp(&b.5).then_with(|| b.4.total_cmp(&a.4))
                    } else {
                        // Both < 99%: pick highest p first, then faster duration.
                        b.4.total_cmp(&a.4).then_with(|| a.5.total_cmp(&b.5))
                    }
                })
                .then_with(|| a.6.cmp(b.6))
        })
        .map(|(_, _, _, _, _, _, id)| id.to_string())
}

/// Executes an end-to-end routing query strictly on `view` + `forecast` + `req`.
///
/// Pure function of its inputs: completely invariant to ambient wall-clock or
/// process restart time (plan §7 fixture 6).
pub fn route_query<T: TimetableView, F: ForecastSource>(
    view: &T,
    forecast: &F,
    req: &QueryRequest,
    wall_clock_now: EpochSec,
    config: &RoutingConfig,
) -> Result<RouteResponse> {
    let candidates = discover_candidates(view, forecast, req, &config.raptor)?;
    Ok(score_candidates(
        candidates,
        forecast,
        req,
        wall_clock_now,
        config,
    ))
}

/// Executes [`route_query`] inside an isolated [`RoutingPool`] using an
/// optional caller-supplied precomputed [`BackwardCorridorBound`].
pub fn route_query_in_pool_with_corridor<T: TimetableView, F: ForecastSource>(
    pool: &RoutingPool,
    view: &T,
    forecast: &F,
    req: &QueryRequest,
    wall_clock_now: EpochSec,
    config: &RoutingConfig,
    precomputed_corridor: Option<&BackwardCorridorBound>,
) -> Result<RouteResponse> {
    pool.install(|| {
        let candidates = discover_candidates_with_corridor(
            view,
            forecast,
            req,
            &config.raptor,
            precomputed_corridor,
        )?;
        Ok(score_candidates(
            candidates,
            forecast,
            req,
            wall_clock_now,
            config,
        ))
    })
}

/// Executes [`route_query`] inside an isolated [`RoutingPool`].
pub fn route_query_in_pool<T: TimetableView, F: ForecastSource>(
    pool: &RoutingPool,
    view: &T,
    forecast: &F,
    req: &QueryRequest,
    wall_clock_now: EpochSec,
    config: &RoutingConfig,
) -> Result<RouteResponse> {
    pool.install(|| route_query(view, forecast, req, wall_clock_now, config))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::forecast::{ForecastSnapshotMeta, InMemoryForecastSource, MolnParams};
    use crate::raptor::CandidateTransitLeg;
    use rtr_core::StudentNu;
    use rtr_core::{
        AgencyId, ClusterEpoch, ClusterId, FeedId, JourneyUidKey, JourneyUidV2, LegKind,
        OperatorUid, StopId,
    };

    #[allow(clippy::too_many_arguments)]
    fn test_leg(
        op: &OperatorUid,
        uid: &JourneyUidV2,
        from: &str,
        to: &str,
        dep: i64,
        arr: i64,
        rt_arr: Option<i64>,
        base_walk_sec: u32,
        scaled_walk_sec: u32,
    ) -> CandidateTransitLeg {
        let from_sid = StopId::new(from).unwrap();
        let to_sid = StopId::new(to).unwrap();
        let key = TransitRunKey::try_new(
            LegKind::Transit,
            op.clone(),
            uid.clone(),
            from_sid.clone(),
            to_sid.clone(),
            SchedEpoch::from_utc(dep),
        )
        .unwrap();
        CandidateTransitLeg {
            trip_idx: 0,
            line_name: "ICE 1".to_string(),
            service_class: "ICE".to_string(),
            is_long_distance: true,
            board_stop_idx: 0,
            alight_stop_idx: 1,
            board_stop: from_sid,
            alight_stop: to_sid,
            board_stop_name: from.to_string(),
            alight_stop_name: to.to_string(),
            board_seq: 1,
            alight_seq: 2,
            sched_dep: SchedEpoch::from_utc(dep),
            sched_arr: SchedEpoch::from_utc(arr),
            rt_dep: None,
            rt_arr: rt_arr.map(RtEpoch::from_utc),
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::Scheduled,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: scaled_walk_sec,
            base_transfer_walk_before_sec: base_walk_sec,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            transfer_is_same_platform: false,
            transfer_is_same_island: false,
            transfer_distance_m: None,
            board_pos: None,
            alight_pos: None,
            run_key: key,
        }
    }

    fn make_uid(op: &OperatorUid, line: &str) -> JourneyUidV2 {
        let o = ClusterId::new(ClusterEpoch(1), StopId::new("a").unwrap());
        let d = ClusterId::new(ClusterEpoch(1), StopId::new("c").unwrap());
        JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ICE".to_string(),
            line_token: line.to_string(),
            origin_cluster: o,
            dest_cluster: d,
            service_date: "2026-12-22".to_string(),
            disambig: line.to_string(),
        })
        .unwrap()
    }

    fn make_req() -> QueryRequest {
        QueryRequest {
            origin: ClusterId::new(ClusterEpoch(1), StopId::new("a").unwrap()),
            destination: ClusterId::new(ClusterEpoch(1), StopId::new("c").unwrap()),
            min_dep: SchedEpoch::from_utc(0),
            max_dep: SchedEpoch::from_utc(3600),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        }
    }

    #[test]
    fn cancellation_breaks_without_double_penalizing_p95() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "ICE 1");
        let u2 = make_uid(&op, "ICE 2");
        let leg1 = test_leg(&op, &u1, "a", "b", 0, 3600, None, 0, 0);
        let leg2 = test_leg(&op, &u2, "b", "c", 3900, 7200, None, 300, 300);
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(7200),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![leg1.run_key.clone(), leg2.run_key.clone()],
            legs: vec![leg1, leg2],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let cancel_fc = StopEventForecast::from_factor_vec_with_stats(
            1.0, // guaranteed cancel
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            120.0, // huge p95 must NOT be stacked on top of miss_penalty_min
            120.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(u1, 2, cancel_fc.clone());
        fc_src.insert(u2, 2, cancel_fc);

        let cfg = RoutingConfig {
            mc_trials: 16,
            miss_penalty_min: Some(45.0),
            ..RoutingConfig::default()
        };
        let resp = score_candidates(vec![cand], &fc_src, &make_req(), EpochSec::new(1000), &cfg);
        let m = &resp.itineraries[0].metrics;
        // Exact scheduled duration (120 min) + single cancellation penalty (45 min) = 165 min.
        // Double penalty or continuing to leg2 would yield >= 285 min.
        assert!((m.expected_duration_min.unwrap() - 165.0).abs() < 1e-6);
        assert_eq!(m.prob_origin_cancel, Some(1.0));
        // A cancelled origin train is never "on plan".
        assert_eq!(m.prob_no_missed_transfer, Some(0.0));
    }

    #[test]
    fn rt_floor_applies_and_early_moln_preserved_without_rt() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "ICE 10");
        let early_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            Some(MolnParams {
                p_zero: 0.999,
                mu: 0.0,
                sigma: 0.1,
                shift_min: -10.0,
            }),
            FactorVec::zero(),
        );
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        fc_src.insert(u1.clone(), 2, early_fc);

        let leg_no_rt = test_leg(&op, &u1, "a", "c", 0, 3600, None, 0, 0);
        let leg_late_rt = test_leg(&op, &u1, "a", "c", 0, 3600, Some(3600 + 25 * 60), 0, 0);
        let cand_no_rt = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(3600),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![leg_no_rt.run_key.clone()],
            legs: vec![leg_no_rt],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let cand_late_rt = CandidateItinerary {
            arr_rt: Some(RtEpoch::from_utc(3600 + 25 * 60)),
            legs: vec![leg_late_rt],
            ..cand_no_rt.clone()
        };

        let cfg = RoutingConfig {
            mc_trials: 16,
            ..RoutingConfig::default()
        };
        let r_no_rt = score_candidates(
            vec![cand_no_rt],
            &fc_src,
            &make_req(),
            EpochSec::new(1000),
            &cfg,
        );
        let r_late_rt = score_candidates(
            vec![cand_late_rt],
            &fc_src,
            &make_req(),
            EpochSec::new(1000),
            &cfg,
        );
        // Without RT, MoLN shift -10m yields ~50 min (<= 55).
        assert!(
            r_no_rt.itineraries[0]
                .metrics
                .expected_duration_min
                .unwrap()
                <= 55.0
        );
        // With RT arrival +25m, dead `.min(sched - 15)` would have ignored RT and yielded ~50m;
        // fixed floor enforces >= 85 min.
        assert!(
            r_late_rt.itineraries[0]
                .metrics
                .expected_duration_min
                .unwrap()
                >= 85.0
        );
    }

    #[test]
    fn mc_uses_unscaled_base_transfer_walk_not_k_sweep_scaled() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "ICE 20");
        let u2 = make_uid(&op, "ICE 21");
        let leg1 = test_leg(&op, &u1, "a", "b", 0, 3600, None, 0, 0);
        // Base walk is 600s (10 min); transfer gap is only 360s (6 min) so MUST miss!
        // Fake k_sweep scaled walk is 60s (1 min) — if MC erroneously used it, it would catch.
        let leg2_bad_scaled = test_leg(&op, &u2, "b", "c", 3960, 7200, None, 600, 60);
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(7200),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![leg1.run_key.clone(), leg2_bad_scaled.run_key.clone()],
            legs: vec![leg1, leg2_bad_scaled],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 7_000,
        };
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(u1, 2, zero_fc.clone());
        fc_src.insert(u2, 2, zero_fc);
        let cfg = RoutingConfig {
            mc_trials: 16,
            ..RoutingConfig::default()
        };
        let resp = score_candidates(vec![cand], &fc_src, &make_req(), EpochSec::new(1000), &cfg);
        assert_eq!(
            resp.itineraries[0].metrics.prob_no_missed_transfer,
            Some(0.0)
        );
        assert_eq!(resp.itineraries[0].metrics.transfer_catch_probs, vec![0.0]);
    }

    #[test]
    fn mc_records_per_transfer_catch_probs_for_multi_transfer() {
        let op = OperatorUid::from_parts(
            &FeedId::new("delfi").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "S3");
        let u2 = make_uid(&op, "ICE 591");
        let u3 = make_uid(&op, "MEX14");
        // Leg 1 arrives at 3600; Transfer 0 has 360s gap with 600s base walk -> MUST miss (0.0).
        // Leg 2 arrives at 7200; Transfer 1 has 1800s gap with 420s base walk -> MUST catch (1.0).
        let leg1 = test_leg(&op, &u1, "a", "b", 0, 3600, None, 0, 0);
        let leg2 = test_leg(&op, &u2, "b", "c", 3960, 7200, None, 600, 600);
        let leg3 = test_leg(&op, &u3, "c", "d", 9000, 10800, None, 420, 420);
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(10800),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 2,
            transit_keys: vec![
                leg1.run_key.clone(),
                leg2.run_key.clone(),
                leg3.run_key.clone(),
            ],
            legs: vec![leg1, leg2, leg3],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(u1, 2, zero_fc.clone());
        fc_src.insert(u2, 2, zero_fc.clone());
        fc_src.insert(u3, 2, zero_fc);
        let cfg = RoutingConfig {
            mc_trials: 16,
            ..RoutingConfig::default()
        };
        let resp = score_candidates(vec![cand], &fc_src, &make_req(), EpochSec::new(1000), &cfg);
        let m = &resp.itineraries[0].metrics;
        assert_eq!(m.transfer_catch_probs.len(), 2);
        assert_eq!(m.transfer_catch_probs[0], 0.0);
        assert_eq!(m.transfer_catch_probs[1], 1.0);
        assert_eq!(m.prob_no_missed_transfer, Some(0.0));
    }

    /// Catch probability of a single 1-transfer itinerary whose first leg arrives at 3600 s on
    /// time and whose second leg departs `gap_sec` later (with `dep_delay_sec` announced live),
    /// for a base (unpaced) transfer walk of `base_walk_sec` under `pace`.
    fn one_transfer_catch(
        pace: WalkPace,
        base_walk_sec: u32,
        gap_sec: i64,
        dep_delay_sec: Option<i32>,
    ) -> f64 {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "S1");
        let u2 = make_uid(&op, "ICE 11");
        let leg1 = test_leg(&op, &u1, "a", "b", 0, 3600, None, 0, 0);
        let mut leg2 = test_leg(
            &op,
            &u2,
            "b",
            "c",
            3600 + gap_sec,
            7200,
            None,
            base_walk_sec,
            base_walk_sec,
        );
        leg2.dep_delay_sec = dep_delay_sec;
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(7200),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![leg1.run_key.clone(), leg2.run_key.clone()],
            legs: vec![leg1, leg2],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(u1, 2, zero_fc.clone());
        fc_src.insert(u2, 2, zero_fc);
        let cfg = RoutingConfig {
            mc_trials: 4000,
            ..RoutingConfig::default()
        };
        let mut req = make_req();
        req.walk_pace = pace;
        let resp = score_candidates(vec![cand], &fc_src, &req, EpochSec::new(1000), &cfg);
        resp.itineraries[0].metrics.transfer_catch_probs[0]
    }

    #[test]
    fn mc_walk_follows_requested_pace_like_the_displayed_walk() {
        // Base walk 10 min, gap 8 min: at Normal pace the transfer cannot be made...
        let normal = one_transfer_catch(WalkPace::Normal, 600, 480, None);
        assert!(normal < 0.05, "normal catch {normal}");
        // ...but at Fast pace the displayed walk is 7 min (0.7 x 10), which fits in 8 min.
        // The MC used to keep sampling the unpaced 10 min walk and report 0% here.
        let fast = one_transfer_catch(WalkPace::Fast, 600, 480, None);
        assert!(fast > 0.6, "fast catch {fast}");

        // Base walk 5 min, gap 7 min: Normal catches; Relaxed(+3m) shows an 8 min walk > 7 min gap.
        let normal = one_transfer_catch(WalkPace::Normal, 300, 420, None);
        assert!(normal > 0.95, "normal catch {normal}");
        let relaxed = one_transfer_catch(WalkPace::Relaxed3, 300, 420, None);
        assert!(relaxed < 0.3, "relaxed catch {relaxed}");

        // B-FEAS1 (Hamburg Hbf reproducer): base walk 5m + Relaxed5 (+5m) => 10m min transfer
        // on an 8m gap must NEVER produce high-confidence catch >= 0.5.
        let relaxed5 = one_transfer_catch(WalkPace::Relaxed5, 300, 480, None);
        assert!(relaxed5 < 0.05, "relaxed5 catch {relaxed5}");
    }

    #[test]
    fn mc_fast_pace_walk_has_mass_below_the_displayed_walk() {
        // Fast pace, base walk 10 min -> displayed walk 7 min. With exactly a 7 min gap a quick
        // walker still makes it some of the time (not 0%, not a certainty).
        let p = one_transfer_catch(WalkPace::Fast, 600, 420, None);
        assert!(p > 0.15 && p < 0.7, "catch {p}");
        // One extra minute of slack must raise the catch probability.
        let p_more = one_transfer_catch(WalkPace::Fast, 600, 480, None);
        assert!(p_more > p, "catch {p_more} <= {p}");
    }

    #[test]
    fn mc_credits_only_part_of_announced_live_departure_delay() {
        // Fast pace, base walk 10 min -> 7 min paced walk. The departure is scheduled exactly when
        // the first train arrives and announced +9 min: the full 9 min would leave a 9 min gap
        // (> the whole walk distribution), but only (9-1)*0.85 = 6.8 min is credited.
        let credited = one_transfer_catch(WalkPace::Fast, 600, 0, Some(9 * 60));
        let full_gap = one_transfer_catch(WalkPace::Fast, 600, 9 * 60, None);
        assert!(full_gap > 0.95, "full-gap catch {full_gap}");
        assert!(
            credited < 0.4 && credited < full_gap - 0.5,
            "credited catch {credited}"
        );
        // A bigger announced delay leaves enough credited slack: (14-1)*0.85 = 11.05 min.
        let p = one_transfer_catch(WalkPace::Fast, 600, 0, Some(14 * 60));
        assert!(p > 0.95, "catch {p}");
    }

    #[test]
    fn b_spa1_miss_penalty_and_deadline_affect_mc_metrics() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "ICE 1");
        let u2 = make_uid(&op, "ICE 2");
        // 1-transfer itinerary with impossible 2m gap vs 5m walk => guaranteed missed transfer.
        let leg1 = test_leg(&op, &u1, "a", "b", 0, 3600, None, 0, 0);
        let leg2 = test_leg(&op, &u2, "b", "c", 3720, 7200, None, 300, 300);
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(7200),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![leg1.run_key.clone(), leg2.run_key.clone()],
            legs: vec![leg1, leg2],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(u1, 2, zero_fc.clone());
        fc_src.insert(u2, 2, zero_fc);
        let cfg = RoutingConfig {
            mc_trials: 16,
            day_anchor: Some(EpochSec::new(0)),
            ..RoutingConfig::default()
        };
        let mut req_low = make_req();
        req_low.miss_penalty_min = Some(15.0);
        req_low.deadline_min = Some(150); // 120m sched + 15m penalty = 135m <= 150m
        let resp_low = score_candidates(
            vec![cand.clone()],
            &fc_src,
            &req_low,
            EpochSec::new(1000),
            &cfg,
        );
        let m_low = &resp_low.itineraries[0].metrics;
        assert!((m_low.expected_duration_min.unwrap() - 135.0).abs() < 1e-6);
        assert_eq!(m_low.prob_arrive_by_deadline, Some(1.0));

        let mut req_high = make_req();
        req_high.miss_penalty_min = Some(60.0);
        req_high.deadline_min = Some(150); // 120m sched + 60m penalty = 180m > 150m
        let resp_high = score_candidates(vec![cand], &fc_src, &req_high, EpochSec::new(1000), &cfg);
        let m_high = &resp_high.itineraries[0].metrics;
        assert!((m_high.expected_duration_min.unwrap() - 180.0).abs() < 1e-6);
        assert_eq!(m_high.prob_arrive_by_deadline, Some(0.0));
    }

    #[test]
    fn unavailable_leg_forces_cancel_and_loses_best_winner() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "ICE 1");
        let u2 = make_uid(&op, "RE 2");
        let mut leg_c = test_leg(&op, &u1, "a", "c", 0, 3600, None, 0, 0);
        leg_c.rt_state = RealtimeState::Cancelled;
        let leg_ok = test_leg(&op, &u2, "a", "c", 0, 5400, None, 0, 0);
        let cand_c = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(3600),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![leg_c.run_key.clone()],
            legs: vec![leg_c],
            from_static_pass: true,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let cand_ok = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(5400),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![leg_ok.run_key.clone()],
            legs: vec![leg_ok],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let ok_id = super::deterministic_itinerary_id(&cand_ok.transit_keys);
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(u1, 2, zero_fc.clone());
        fc_src.insert(u2, 2, zero_fc);
        let cfg = RoutingConfig {
            mc_trials: 16,
            ..RoutingConfig::default()
        };
        let resp = score_candidates(
            vec![cand_c, cand_ok],
            &fc_src,
            &make_req(),
            EpochSec::new(1000),
            &cfg,
        );
        assert_eq!(resp.itineraries[0].metrics.prob_origin_cancel, Some(1.0));
        assert_eq!(resp.best_tradeoff_id.as_deref(), Some(ok_id.as_str()));
        assert_eq!(resp.best_mean_id.as_deref(), Some(ok_id.as_str()));
    }

    #[test]
    fn delayed_earlier_catch_uses_effective_duration_instead_of_clamping() {
        use crate::forecast::NoForecastSource;

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "nj_feeder");
        let u2 = make_uid(&op, "ice22_late");
        let u3 = make_uid(&op, "ice20_feeder");
        let u4 = make_uid(&op, "normal_next");

        // Repro 1 (rtr_11.json it_6881f1f32552): dep_sched > arr_sched (21:52 -> 21:46)
        // because ICE 22 is +74/+72 delayed (RT 22:41 -> 22:58 => effective duration 66m).
        let nj = test_leg(&op, &u1, "han", "goe", 0, 39 * 60, None, 0, 0);
        let mut ice22 = test_leg(
            &op,
            &u2,
            "goe",
            "ks",
            -25 * 60,
            -6 * 60,
            Some(66 * 60),
            84,
            84,
        );
        ice22.rt_dep = Some(RtEpoch::from_utc(49 * 60));
        ice22.dep_delay_sec = Some(4440);
        ice22.arr_delay_sec = Some(4320);
        ice22.rt_state = RealtimeState::Delayed(4320);
        let cand_zero_clamp = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(-6 * 60),
            dep_rt: None,
            arr_rt: Some(RtEpoch::from_utc(66 * 60)),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![nj.run_key.clone(), ice22.run_key.clone()],
            legs: vec![nj, ice22.clone()],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };

        // Repro 2 (rtr_11.json it_1e802aa70a2f): dep_sched < arr_sched (6m span),
        // yet onward leg scheduled departure (-13m) precedes feeder arrival (+19m).
        let ice20 = test_leg(&op, &u3, "han", "goe", -12 * 60, 20 * 60, None, 0, 0);
        let cand_six_clamp = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(-12 * 60),
            arr_sched: SchedEpoch::from_utc(-6 * 60),
            dep_rt: None,
            arr_rt: Some(RtEpoch::from_utc(66 * 60)),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![ice20.run_key.clone(), ice22.run_key.clone()],
            legs: vec![ice20, ice22],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };

        // Normal transfer stays strictly on scheduled duration with flag false.
        let n1 = test_leg(&op, &u1, "han", "goe", 0, 30 * 60, None, 0, 0);
        let n2 = test_leg(&op, &u4, "goe", "ks", 40 * 60, 70 * 60, None, 180, 180);
        let cand_normal = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(70 * 60),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![n1.run_key.clone(), n2.run_key.clone()],
            legs: vec![n1, n2],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };

        // Early-arrival false-positive guard: `prev` arrives early so `next.sched_dep < prev.sched_arr`,
        // while `next` departs strictly on schedule -> NOT a delayed earlier catch.
        let mut e1 = test_leg(&op, &u1, "han", "goe", 0, 35 * 60, Some(25 * 60), 0, 0);
        e1.arr_delay_sec = Some(-600);
        e1.rt_state = RealtimeState::Early(-600);
        let mut e2 = test_leg(&op, &u4, "goe", "ks", 30 * 60, 60 * 60, None, 180, 180);
        e2.rt_dep = Some(RtEpoch::from_utc(30 * 60));
        e2.dep_delay_sec = Some(0);
        e2.rt_state = RealtimeState::Scheduled;
        let cand_early_prev = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(60 * 60),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![e1.run_key.clone(), e2.run_key.clone()],
            legs: vec![e1, e2],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };

        let resp = score_candidates(
            vec![
                cand_zero_clamp,
                cand_six_clamp,
                cand_normal,
                cand_early_prev,
            ],
            &NoForecastSource,
            &make_req(),
            EpochSec::new(1000),
            &RoutingConfig::default(),
        );
        assert_eq!(resp.itineraries.len(), 4);
        let it_zero = &resp.itineraries[0];
        assert!(it_zero.has_delayed_earlier_catch());
        assert!((it_zero.scheduled_duration_min - 66.0).abs() < 1e-6);

        let it_six = &resp.itineraries[1];
        assert!(it_six.has_delayed_earlier_catch());
        assert!((it_six.scheduled_duration_min - 78.0).abs() < 1e-6);

        let it_norm = &resp.itineraries[2];
        assert!(!it_norm.has_delayed_earlier_catch());
        assert!((it_norm.scheduled_duration_min - 70.0).abs() < 1e-6);

        let it_early = &resp.itineraries[3];
        assert!(!it_early.has_delayed_earlier_catch());
        assert!((it_early.scheduled_duration_min - 60.0).abs() < 1e-6);
    }

    #[test]
    fn rescore_delayed_earlier_catch_aligns_baseline_and_cancel_floor() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "nj_feeder");
        let u2 = make_uid(&op, "ice22_late");
        let u3 = make_uid(&op, "ice20_feeder");

        // Feeder arrives at +25m (well before credited live departure -25 + (74-1)*0.85 = +37.05m)
        // so MC trials catch cleanly and measure delay against effective 66m/78m, not 0m/6m.
        let nj = test_leg(&op, &u1, "han", "goe", 0, 25 * 60, None, 0, 0);
        let mut ice22 = test_leg(
            &op,
            &u2,
            "goe",
            "ks",
            -25 * 60,
            -6 * 60,
            Some(66 * 60),
            84,
            84,
        );
        ice22.rt_dep = Some(RtEpoch::from_utc(49 * 60));
        ice22.dep_delay_sec = Some(4440);
        ice22.arr_delay_sec = Some(4320);
        ice22.rt_state = RealtimeState::Delayed(4320);
        let cand_zero_clamp = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(-6 * 60),
            dep_rt: None,
            arr_rt: Some(RtEpoch::from_utc(66 * 60)),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![nj.run_key.clone(), ice22.run_key.clone()],
            legs: vec![nj.clone(), ice22.clone()],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };

        let ice20 = test_leg(&op, &u3, "han", "goe", -12 * 60, 20 * 60, None, 0, 0);
        let cand_six_clamp = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(-12 * 60),
            arr_sched: SchedEpoch::from_utc(-6 * 60),
            dep_rt: None,
            arr_rt: Some(RtEpoch::from_utc(66 * 60)),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![ice20.run_key.clone(), ice22.run_key.clone()],
            legs: vec![ice20, ice22.clone()],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };

        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(u1.clone(), 2, zero_fc.clone());
        fc_src.insert(u2.clone(), 2, zero_fc.clone());
        fc_src.insert(u3, 2, zero_fc);

        let cfg = RoutingConfig {
            mc_trials: 200,
            ..RoutingConfig::default()
        };
        let resp = score_candidates(
            vec![cand_zero_clamp.clone(), cand_six_clamp],
            &fc_src,
            &make_req(),
            EpochSec::new(1000),
            &cfg,
        );
        for (idx, it) in resp.itineraries.iter().enumerate() {
            let m = &it.metrics;
            assert!(
                (m.prob_on_time_10m.unwrap() - 1.0).abs() < 1e-6,
                "case {idx}: expected on_time_10 == 1.0, got {:?}",
                m.prob_on_time_10m
            );
            assert!(
                (m.prob_on_time_15m.unwrap() - 1.0).abs() < 1e-6,
                "case {idx}: expected on_time_15 == 1.0, got {:?}",
                m.prob_on_time_15m
            );
            assert!(
                m.prob_zugbindung_lifted_20m.unwrap().abs() < 1e-6,
                "case {idx}: expected zug_lift_20 == 0.0, got {:?}",
                m.prob_zugbindung_lifted_20m
            );
            assert!(
                m.prob_fahrgastrechte_60m.unwrap().abs() < 1e-6,
                "case {idx}: expected fgr_60 == 0.0, got {:?}",
                m.prob_fahrgastrechte_60m
            );
        }

        // Canceled origin leg (meat.rs unavailable branch): floor uses plan_arr_min (66m),
        // not cand.arr_sched (-6m).
        let mut nj_cancel = nj.clone();
        nj_cancel.rt_state = RealtimeState::Cancelled;
        let mut cand_orig_cancel = cand_zero_clamp.clone();
        cand_orig_cancel.legs = vec![nj_cancel, ice22];
        let orig_cancel_resp = score_candidates(
            vec![cand_orig_cancel],
            &fc_src,
            &make_req(),
            EpochSec::new(1000),
            &cfg,
        );
        let orig_exp = orig_cancel_resp.itineraries[0]
            .metrics
            .expected_duration_min
            .unwrap();
        assert!(
            (orig_exp - 76.0).abs() < 1e-6,
            "expected origin-canceled delayed-catch floor 66+10=76m, got {orig_exp}"
        );

        // Forecast-sampled canceled onward leg (meat.rs copula cancel branch): floor also 66m.
        let mut fc_onward_cancel = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc2 = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        let cancel_fc = StopEventForecast::from_factor_vec_with_stats(
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_onward_cancel.insert(u1, 2, zero_fc2);
        fc_onward_cancel.insert(u2, 2, cancel_fc);
        let onward_cancel_resp = score_candidates(
            vec![cand_zero_clamp],
            &fc_onward_cancel,
            &make_req(),
            EpochSec::new(1000),
            &cfg,
        );
        let onward_exp = onward_cancel_resp.itineraries[0]
            .metrics
            .expected_duration_min
            .unwrap();
        assert!(
            (onward_exp - 76.0).abs() < 1e-6,
            "expected onward-canceled delayed-catch floor 66+10=76m, got {onward_exp}"
        );
    }

    #[test]
    fn miss_penalty_zero_and_default_ten_have_no_hidden_floor() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "ICE 1");
        let u2 = make_uid(&op, "ICE 2");
        let leg1 = test_leg(&op, &u1, "a", "b", 0, 3600, None, 0, 0);
        let leg2 = test_leg(&op, &u2, "b", "c", 3720, 7200, None, 300, 300); // guaranteed miss
        let cand_miss = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(7200),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![leg1.run_key.clone(), leg2.run_key.clone()],
            legs: vec![leg1, leg2],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(1000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(u1, 2, zero_fc.clone());
        fc_src.insert(u2, 2, zero_fc);
        let cfg = RoutingConfig {
            mc_trials: 16,
            ..RoutingConfig::default()
        };
        let mut req_zero = make_req();
        req_zero.miss_penalty_min = Some(0.0);
        let m0 = &score_candidates(
            vec![cand_miss.clone()],
            &fc_src,
            &req_zero,
            EpochSec::new(1000),
            &cfg,
        )
        .itineraries[0]
            .metrics;
        assert!((m0.expected_duration_min.unwrap() - 120.0).abs() < 1e-6);

        let mut req_ten = make_req();
        req_ten.miss_penalty_min = Some(10.0);
        let m10 = &score_candidates(
            vec![cand_miss],
            &fc_src,
            &req_ten,
            EpochSec::new(1000),
            &cfg,
        )
        .itineraries[0]
            .metrics;
        assert!((m10.expected_duration_min.unwrap() - 130.0).abs() < 1e-6);
    }

    #[test]
    fn best_tradeoff_prefers_deadline_feasible_and_best_reliable_prefers_fast_99pct() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let mk_itin = |tag: &str, dur_min: f64, ent: f64, p_ot15: f64, p_dl: f64| {
            let u = make_uid(&op, tag);
            let leg = test_leg(&op, &u, "a", "c", 0, (dur_min * 60.0) as i64, None, 0, 0);
            ResilientItinerary {
                id: tag.to_string(),
                dep_sched: SchedEpoch::from_utc(0),
                arr_sched: SchedEpoch::from_utc((dur_min * 60.0) as i64),
                dep_rt: None,
                arr_rt: None,
                dep_min: 0,
                arr_min: dur_min as i64,
                scheduled_duration_min: dur_min,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: 0,
                from_static_pass: false,
                transit_keys: vec![leg.run_key.clone()],
                legs: vec![],
                metrics: ItineraryMetrics {
                    has_forecast: true,
                    expected_duration_min: Some(dur_min),
                    entropic_score_min: Some(ent),
                    prob_on_time_15m: Some(p_ot15),
                    prob_arrive_by_deadline: Some(p_dl),
                    ..ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            }
        };

        let itins = vec![
            mk_itin("miss_dl_fast", 251.0, 252.0, 0.999, 0.0),
            mk_itin("meet_dl_slower", 275.0, 276.0, 1.0, 1.0),
        ];
        assert_eq!(
            pick_best_tradeoff_with_deadline(&itins).as_deref(),
            Some("meet_dl_slower")
        );

        let rel_itins = vec![
            mk_itin("slow_31h_997", 1862.0, 1865.0, 0.997, 1.0),
            mk_itin("fast_6h_994", 396.0, 399.0, 0.994, 1.0),
            mk_itin("doomed_4h_000", 240.0, 300.0, 0.0, 0.0),
        ];
        assert_eq!(
            pick_best_reliable(&rel_itins, false).as_deref(),
            Some("fast_6h_994")
        );

        let dl_rel_itins = vec![
            mk_itin("arr_0603", 300.0, 305.0, 0.998, 0.0),
            mk_itin("arr_0517", 340.0, 345.0, 0.970, 0.997),
        ];
        assert_eq!(
            pick_best_reliable(&dl_rel_itins, true).as_deref(),
            Some("arr_0517")
        );
        assert_eq!(
            pick_best_reliable(&dl_rel_itins, false).as_deref(),
            Some("arr_0603")
        );

        let dl_partial_itins = vec![
            mk_itin("arr_late", 300.0, 305.0, 0.998, 0.0),
            mk_itin("arr_maybe", 360.0, 365.0, 0.920, 0.20),
        ];
        assert_eq!(
            pick_best_reliable(&dl_partial_itins, true).as_deref(),
            Some("arr_maybe")
        );
    }

    #[test]
    fn guided_transfer_catch_prob_improves_tight_stuttgart_transfer_and_respects_user_override() {
        use crate::boarding::{
            BoardingScoringContext, NoopFormationProvider, PlatformLayoutIndex,
            PlatformLayoutsConfig,
        };
        use crate::hub_transfers::{HubTransferRule, HubTransferRules, HubZonePairRule};
        use crate::rtr_timetable_adapter::TimetableRtView;
        use chrono::NaiveDate;
        use rtr_core::{LevelTag, OpenLicense, RouteId, TripId, TzId};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopTime, TimetableBuilder,
            TransferPolicy,
        };

        let raw_layouts = include_str!("../../../data/platform_layouts.json");
        let cfg_layouts = PlatformLayoutsConfig::from_json_str(raw_layouts).unwrap();
        let layouts = PlatformLayoutIndex::compile(cfg_layouts);

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_man = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08222:2417:0:4").unwrap(),
                name: "Mannheim Hbf".to_string(),
                lat: 49.4793,
                lon: 8.4689,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("4".to_string()),
                global_ref: Some("de:08222:2417:0:4".to_string()),
            })
            .unwrap();
        let s_str_15 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6115:0:15").unwrap(),
                name: "Hauptbahnhof".to_string(),
                lat: 48.7834,
                lon: 9.1802,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("15".to_string()),
                global_ref: Some("de:08111:6115:0:15".to_string()),
            })
            .unwrap();
        let s_str_2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6115:0:2").unwrap(),
                name: "Hauptbahnhof".to_string(),
                lat: 48.7836,
                lon: 9.1804,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("2".to_string()),
                global_ref: Some("de:08111:6115:0:2".to_string()),
            })
            .unwrap();
        let s_bon = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08115:4510:0:2").unwrap(),
                name: "Bondorf (b Herrenberg)".to_string(),
                lat: 48.523,
                lon: 8.831,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".to_string()),
                global_ref: Some("de:08115:4510:0:2".to_string()),
            })
            .unwrap();
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE11").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 11".to_string(),
                long_name: "ICE 11".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let l_re = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("RE14").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: None,
                agency_name: None,
                short_name: "RE 14".to_string(),
                long_name: "RE 14".to_string(),
                route_type: 106,
                service_class: "RE".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(t),
            dep: SchedEpoch::from_utc(t),
            seq,
            pickup: true,
            drop_off: true,
        };
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice,
            id: TripId::new("ice_man_str").unwrap(),
            service_date: date,
            short_name: "591".to_string(),
            headsign: "Stuttgart".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_man, st(0, 1)), (s_str_15, st(2400, 2))],
        });
        // Tight 6-min (360s) onward departure at Stuttgart against 7-min (420s) baseline MUZ
        b.add_trip(RawTrip {
            feed,
            line_key: l_re,
            id: TripId::new("re_str_bon").unwrap(),
            service_date: date,
            short_name: "RE 14".to_string(),
            headsign: "Bondorf".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_str_2, st(2760, 1)), (s_bon, st(4500, 2))],
        });
        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let mut rules = HubTransferRules::new();
        rules.insert(
            "stuttgart hbf",
            HubTransferRule {
                same_zone_sec: 420,
                same_zone_floor_sec: 240,
                zone_same_sec: Default::default(),
                zone_pairs: vec![HubZonePairRule::default()],
                ifopt_prefixes: vec!["de:08111:6115".to_string()],
                ..HubTransferRule::default()
            },
        );
        let compiled = rules.compile_for(&tt);
        let view = TimetableRtView::new(&tt, &rt)
            .with_hub_transfers(Some(&compiled))
            .with_platform_layouts(Some(&layouts));

        let t1 = tt
            .trip_idx(&TripId::new("ice_man_str").unwrap(), date)
            .unwrap()
            .0;
        let t2 = tt
            .trip_idx(&TripId::new("re_str_bon").unwrap(), date)
            .unwrap()
            .0;
        let m1 = view.trip_meta(t1).unwrap();
        let m2 = view.trip_meta(t2).unwrap();

        let leg1 = CandidateTransitLeg {
            trip_idx: t1,
            line_name: m1.line_name,
            service_class: m1.service_class,
            is_long_distance: true,
            board_stop_idx: s_man,
            alight_stop_idx: s_str_15,
            board_stop: view.stop_id(s_man).unwrap().clone(),
            alight_stop: view.stop_id(s_str_15).unwrap().clone(),
            board_stop_name: "Mannheim Hbf".to_string(),
            alight_stop_name: "Hauptbahnhof".to_string(),
            board_seq: 1,
            alight_seq: 2,
            sched_dep: SchedEpoch::from_utc(0),
            sched_arr: SchedEpoch::from_utc(2400),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::Scheduled,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            transfer_is_same_platform: false,
            transfer_is_same_island: false,
            transfer_distance_m: None,
            board_pos: None,
            alight_pos: None,
            run_key: TransitRunKey::try_new(
                LegKind::Transit,
                m1.operator_uid,
                m1.journey_uid.clone(),
                view.stop_id(s_man).unwrap().clone(),
                view.stop_id(s_str_15).unwrap().clone(),
                SchedEpoch::from_utc(0),
            )
            .unwrap(),
        };
        let leg2 = CandidateTransitLeg {
            trip_idx: t2,
            line_name: m2.line_name,
            service_class: m2.service_class,
            is_long_distance: false,
            board_stop_idx: s_str_2,
            alight_stop_idx: s_bon,
            board_stop: view.stop_id(s_str_2).unwrap().clone(),
            alight_stop: view.stop_id(s_bon).unwrap().clone(),
            board_stop_name: "Hauptbahnhof".to_string(),
            alight_stop_name: "Bondorf".to_string(),
            board_seq: 1,
            alight_seq: 2,
            sched_dep: SchedEpoch::from_utc(2760),
            sched_arr: SchedEpoch::from_utc(4500),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::Scheduled,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 420,
            base_transfer_walk_before_sec: 420,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            transfer_is_same_platform: false,
            transfer_is_same_island: false,
            transfer_distance_m: Some(120.0),
            board_pos: None,
            alight_pos: None,
            run_key: TransitRunKey::try_new(
                LegKind::Transit,
                m2.operator_uid,
                m2.journey_uid.clone(),
                view.stop_id(s_str_2).unwrap().clone(),
                view.stop_id(s_bon).unwrap().clone(),
                SchedEpoch::from_utc(2760),
            )
            .unwrap(),
        };
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(4500),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![leg1.run_key.clone(), leg2.run_key.clone()],
            legs: vec![leg1.clone(), leg2.clone()],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(0)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let zero_fc = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            None,
            FactorVec::zero(),
        );
        fc_src.insert(m1.journey_uid, 2, zero_fc.clone());
        fc_src.insert(m2.journey_uid, 2, zero_fc);
        let cfg = RoutingConfig {
            mc_trials: 1000,
            ..RoutingConfig::default()
        };
        let fp = NoopFormationProvider;
        let ctx =
            BoardingScoringContext::new(&view, &layouts, &fp).with_hub_transfers(Some(&compiled));

        // Baseline vs Guided: guided_transfer_catch_probs[0] > transfer_catch_probs[0],
        // and baseline transfer_catch_probs stays unchanged vs 5-arg `score_candidates`.
        let base_resp = score_candidates(
            vec![cand.clone()],
            &fc_src,
            &make_req(),
            EpochSec::new(0),
            &cfg,
        );
        let guided_resp = score_candidates_with_context(
            vec![cand.clone()],
            &fc_src,
            &make_req(),
            EpochSec::new(0),
            &cfg,
            Some(&ctx),
        );
        let m_base = &base_resp.itineraries[0].metrics;
        let m_guid = &guided_resp.itineraries[0].metrics;
        assert!(m_base.guided_transfer_catch_probs.is_empty());
        assert_eq!(m_base.transfer_catch_probs, m_guid.transfer_catch_probs);
        assert_eq!(
            m_base.prob_no_missed_transfer,
            m_guid.prob_no_missed_transfer
        );
        let p_base = m_guid.transfer_catch_probs[0];
        let p_guid = m_guid.guided_transfer_catch_probs[0].expect("expected guided prob");
        assert!(
            p_guid > p_base + 0.15,
            "expected guided {p_guid} > baseline {p_base}"
        );

        // With `WalkPace::Fast` and base walk 300s (paced 3.5m < hub_floor_min 4.0m),
        // guided must NOT be pushed above baseline.
        let mut leg2_fast = leg2.clone();
        leg2_fast.base_transfer_walk_before_sec = 300;
        leg2_fast.transfer_walk_before_sec = 210;
        let mut cand_fast = cand.clone();
        cand_fast.legs = vec![leg1.clone(), leg2_fast];
        let mut req_fast = make_req();
        req_fast.walk_pace = WalkPace::Fast;
        let fast_resp = score_candidates_with_context(
            vec![cand_fast],
            &fc_src,
            &req_fast,
            EpochSec::new(0),
            &cfg,
            Some(&ctx),
        );
        let fast_m = &fast_resp.itineraries[0].metrics;
        let fast_base = fast_m.transfer_catch_probs[0];
        let fast_guid = fast_m.guided_transfer_catch_probs[0].expect("expected guided fast prob");
        assert!(
            fast_guid >= fast_base,
            "Fast guided {fast_guid} must not drop below baseline {fast_base}"
        );

        // With `WalkPace::Relaxed3` and `Relaxed5`, guided must stay >= baseline and
        // respect `req.walk_pace` (wider tail -> strictly < 1.0 on the 6m buffer rather
        // than saturating to 1.0 under hardcoded `WalkPace::Fast`).
        for pace in [WalkPace::Relaxed3, WalkPace::Relaxed5] {
            let mut req_p = make_req();
            req_p.walk_pace = pace;
            let resp_p = score_candidates_with_context(
                vec![cand.clone()],
                &fc_src,
                &req_p,
                EpochSec::new(0),
                &cfg,
                Some(&ctx),
            );
            let mp = &resp_p.itineraries[0].metrics;
            let pb = mp.transfer_catch_probs[0];
            let pg = mp.guided_transfer_catch_probs[0].expect("expected guided relaxed prob");
            assert!(
                pg >= pb,
                "{pace:?} guided {pg} must not drop below baseline {pb}"
            );
            assert!(
                pg < 0.999,
                "{pace:?} guided {pg} should reflect wider {pace:?} walk tail, not hardcoded Fast"
            );
        }

        // With `is_user_override == true`: `guided_transfer_catch_probs[0]` MUST be `None`!
        let mut leg2_ov = leg2;
        leg2_ov.is_user_override = true;
        leg2_ov.base_transfer_walk_before_sec = 240;
        let mut cand_ov = cand;
        cand_ov.legs = vec![leg1, leg2_ov];
        let ov_resp = score_candidates_with_context(
            vec![cand_ov],
            &fc_src,
            &make_req(),
            EpochSec::new(0),
            &cfg,
            Some(&ctx),
        );
        assert_eq!(
            ov_resp.itineraries[0].metrics.guided_transfer_catch_probs,
            vec![None]
        );
    }

    #[test]
    fn rescore_candidate_delayed_catch_has_zero_phantom_delay() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let u1 = make_uid(&op, "RE 1");
        let u2 = make_uid(&op, "ICE 42");
        // Leg 0 departs 10m late (sched 00:00 -> rt 00:10, arr sched 00:30 -> rt 00:40).
        let mut leg1 = test_leg(&op, &u1, "a", "b", 0, 1800, Some(2400), 0, 0);
        leg1.rt_dep = Some(RtEpoch::from_utc(600));
        leg1.dep_delay_sec = Some(600);
        leg1.arr_delay_sec = Some(600);
        // Leg 1 is an earlier scheduled train running +45m late (sched 00:15..00:55 -> rt 01:00..01:40).
        // Credited dep delay = (45 - 1) * 0.85 = 37.4m -> eff_dep = 52.4m vs leg0 arr 40m + 5m walk.
        let mut leg2 = test_leg(&op, &u2, "b", "c", 900, 3300, Some(6000), 120, 120);
        leg2.rt_dep = Some(RtEpoch::from_utc(3600));
        leg2.dep_delay_sec = Some(2700);
        leg2.arr_delay_sec = Some(2700);
        assert!(is_delayed_earlier_catch_pair(
            leg1.sched_arr,
            leg2.sched_dep,
            leg2.rt_dep,
            leg2.rt_state,
        ));
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(3300),
            dep_rt: Some(RtEpoch::from_utc(600)),
            arr_rt: Some(RtEpoch::from_utc(6000)),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![leg1.run_key.clone(), leg2.run_key.clone()],
            legs: vec![leg1, leg2],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(0)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        // Point-mass forecasts matching each leg's live arrival exactly (10m and 45m).
        let mut pmf_dummy = [0.0f32; crate::forecast::NUM_DELAY_BINS];
        pmf_dummy[5] = 1.0;
        let fc_leg1 = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            10.0,
            10.0,
            10.0,
            10.0,
            10.0,
            10.0,
            pmf_dummy,
            Some(MolnParams {
                p_zero: 0.0,
                mu: (10.0_f64).ln(),
                sigma: 1e-4,
                shift_min: 0.0,
            }),
            FactorVec::zero(),
        );
        let fc_leg2 = StopEventForecast::from_factor_vec_with_stats(
            0.0,
            0.0,
            0.0,
            45.0,
            45.0,
            45.0,
            45.0,
            45.0,
            45.0,
            pmf_dummy,
            Some(MolnParams {
                p_zero: 0.0,
                mu: (45.0_f64).ln(),
                sigma: 1e-4,
                shift_min: 0.0,
            }),
            FactorVec::zero(),
        );
        fc_src.insert(u1, 2, fc_leg1);
        fc_src.insert(u2, 2, fc_leg2);

        let cfg = RoutingConfig {
            mc_trials: 16,
            ..RoutingConfig::default()
        };
        let resp = score_candidates_with_advices(
            vec![cand],
            &fc_src,
            &make_req(),
            EpochSec::new(0),
            &cfg,
            None,
            None,
        );
        let it = &resp.itineraries[0];
        let m = &it.metrics;
        // Live-anchored duration: 01:40 (100m) - 00:10 (10m) = 90m, arriving at 100m.
        assert!((it.scheduled_duration_min - 90.0).abs() < 1e-6);
        assert!(
            (m.expected_duration_min.unwrap() - 90.0).abs() < 1e-2,
            "expected 90.0m, got {:?}",
            m.expected_duration_min
        );
        assert!(
            (m.expected_arr_min.unwrap() - 100.0).abs() < 1e-2,
            "expected 100.0m, got {:?}",
            m.expected_arr_min
        );
        // Zero phantom delay relative to the live-anchored delayed-catch schedule.
        assert_eq!(m.prob_no_missed_transfer, Some(1.0));
        assert_eq!(m.prob_on_time_10m, Some(1.0));
        assert_eq!(m.prob_fahrgastrechte_60m, Some(0.0));
    }
}
