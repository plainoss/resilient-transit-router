use crate::delay_model::{norm_cdf, DelayDist, DelayModel, NUM_BINS};
use crate::gtfs::{haversine_m, DayTimetable};
use crate::meat::{
    lookup_origin_cancel_fallback, AlightEntry, AlightLiveEntry, LiveDepEntry,
    ProfileEntry, QueryParams, ResilientItinerary, TicketMode, WalkPace,
};
use crate::realtime::{
    is_rtrp_snapshot_fresh, rtrp_event_contradicts_for_event_at, rtrp_live_shift_min, SimOverride,
    DOOR_HAIRCUT_MIN,
};
use crate::rtrp::{
    sample_chi2_nu, RegimePairAlpha, RtrpEventRecord, RtrpMolnRecord, RtrpSnapshot, RTRP_RANK_R,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

const MC_TRIALS: usize = 1000;

/// Deterministic antithetic trial RNG source: on even trials draws fresh `N(0,1)` / `U(0,1)`
/// values from `StdRng` and records them; on the paired odd trial replays `(-z, 1 - u)` while
/// falling back to `StdRng` if control-flow branches diverge.
struct AntitheticTrialRng<'a> {
    rng: &'a mut StdRng,
    is_anti: bool,
    normals: &'a mut Vec<f64>,
    uniforms: &'a mut Vec<f64>,
    n_idx: usize,
    u_idx: usize,
}

impl<'a> AntitheticTrialRng<'a> {
    #[inline]
    fn gen_u(&mut self) -> f64 {
        if self.is_anti {
            if self.u_idx < self.uniforms.len() {
                let u = 1.0 - self.uniforms[self.u_idx];
                self.u_idx += 1;
                return u;
            }
            self.rng.gen::<f64>()
        } else {
            let u = self.rng.gen::<f64>();
            self.uniforms.push(u);
            u
        }
    }

    #[inline]
    fn gen_std_normal(&mut self) -> f64 {
        if self.is_anti {
            if self.n_idx < self.normals.len() {
                let z = -self.normals[self.n_idx];
                self.n_idx += 1;
                return z;
            }
            sample_std_normal(self.rng)
        } else {
            let z = sample_std_normal(self.rng);
            self.normals.push(z);
            z
        }
    }
}

#[inline]
fn sample_triangular_with<F: FnMut() -> f64>(mut gen_u: F, a: f64, c: f64, b: f64) -> f64 {
    let span = b - a;
    if span <= 1e-9 {
        return c;
    }
    let u = gen_u().clamp(0.0, 1.0);
    let fc = ((c - a) / span).clamp(0.0, 1.0);
    if u < fc {
        a + (u * span * (c - a)).max(0.0).sqrt()
    } else {
        b - ((1.0 - u) * span * (b - c)).max(0.0).sqrt()
    }
}

#[inline]
fn sample_fallback_arr_with<F: FnMut() -> f64>(
    mut gen_normal: F,
    expected_arr: f64,
    sched_arr: i32,
    min_floor: f64,
    residual_sd: f64,
) -> f64 {
    let floor_arr = (sched_arr as f64).max(min_floor);
    let d_exp = (expected_arr - floor_arr).max(0.0);
    if d_exp < 0.25 {
        return floor_arr;
    }
    let shift = 2.0;
    let mean_y = d_exp + shift;
    let cv = (residual_sd / mean_y).clamp(0.12, 0.85);
    let s2 = (1.0 + cv * cv).ln();
    let mu = mean_y.ln() - 0.5 * s2;
    let z = gen_normal().clamp(-3.5, 3.5);
    let y = (mu + s2.sqrt() * z).exp();
    floor_arr + (y - shift).max(0.0)
}

pub type RtrpContext = (Option<Arc<Option<RtrpSnapshot>>>, Vec<SimOverride>);

thread_local! {
    static RTRP_REQUEST_CTX: RefCell<Option<RtrpContext>> = const { RefCell::new(None) };
}

pub fn current_rtrp_context() -> Option<RtrpContext> {
    RTRP_REQUEST_CTX.with(|cell| cell.borrow().clone())
}

/// RAII guard binding an `RtrpSnapshot` and request-scoped `?sim=` overrides for
/// synchronous `query_resilient_routes` -> `rescore_itinerary` execution.
pub struct RtrpContextGuard {
    prev: Option<RtrpContext>,
}

impl Drop for RtrpContextGuard {
    fn drop(&mut self) {
        RTRP_REQUEST_CTX.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

pub fn enter_rtrp_context(
    rtrp: Option<Arc<Option<RtrpSnapshot>>>,
    sim_overrides: Vec<SimOverride>,
) -> RtrpContextGuard {
    let prev = RTRP_REQUEST_CTX.with(|cell| cell.borrow_mut().replace((rtrp, sim_overrides)));
    RtrpContextGuard { prev }
}

/// Realistic credit for an announced live departure delay on the outgoing train:
/// applies a 1-minute door-closing haircut and a 15% recovery discount.
#[inline]
pub fn credited_live_dep_delay(raw_live_dep: i32) -> f64 {
    let d = raw_live_dep.clamp(0, 180) as f64;
    if d <= 1.0 {
        0.0
    } else {
        ((d - 1.0) * 0.85).max(0.0)
    }
}

/// Exact Gram-Schmidt orthogonalized Gaussian copula latent normal for a downstream leg
/// conditioned on the sampled outgoing departure shock `z_dep` and destination hub shock `z_hub`.
/// Guarantees `Var(z_leg) == 1` and `Corr(z_leg, z_dep) == a` identically across both
/// intermediate legs (`c_hub = 0.1225`) and the final leg (`c_hub = 0.605`).
#[inline]
pub fn gram_schmidt_coupled_z_leg(
    z_hub: f64,
    z_dep: f64,
    rho_dest: f64,
    rho_dep: f64,
    a: f64,
    is_final_leg: bool,
    eps: f64,
) -> f64 {
    let c_hub = if is_final_leg { 0.605 } else { 0.1225 };
    let gamma = c_hub * rho_dep.sqrt();
    let z_dest_perp = (z_hub - gamma * z_dep) / (1.0 - gamma * gamma).max(1e-6).sqrt();
    a * z_dep
        + (1.0 - a * a).max(0.0).sqrt()
            * (rho_dest.sqrt() * z_dest_perp + (1.0 - rho_dest).max(0.0).sqrt() * eps)
}

/// Compute `(w_min, w_mode, w_max)` for the right-skewed asymmetric triangular walk distribution
/// with Stage 3 platform-coordinate / same-platform / island-parity refinement and physical sprint lower bound `w_floor`.
#[allow(clippy::too_many_arguments)]
pub fn walk_triangular_params_with_platform(
    eff_walk_min: i32,
    floor_walk_min: i32,
    is_user_override: bool,
    walk_pace: WalkPace,
    same_zone: bool,
    alight_coord: (f64, f64),
    board_coord: (f64, f64),
    is_same_platform: bool,
    is_same_island: bool,
) -> (f64, f64, f64) {
    let delta_plat = if same_zone && !is_user_override && !is_same_platform && !is_same_island {
        let valid_a = alight_coord.0.abs() > 1e-6 && alight_coord.1.abs() > 1e-6;
        let valid_b = board_coord.0.abs() > 1e-6 && board_coord.1.abs() > 1e-6;
        if valid_a && valid_b {
            let d = haversine_m(alight_coord.0, alight_coord.1, board_coord.0, board_coord.1);
            // Ignore identical fallback parent coords (d <= 1m) or implausible cross-city outliers
            if d > 1.0 && d < 600.0 {
                (1.3 * (d - 100.0) / 60.0).clamp(-1.5, 2.5)
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else {
        0.0
    };

    let w_floor = if !is_user_override && is_same_platform {
        1.5
    } else if !is_user_override && is_same_island {
        2.0
    } else {
        floor_walk_min.max(2) as f64
    };
    let mut w_mode = if is_user_override {
        (eff_walk_min as f64).max(2.0)
    } else {
        (eff_walk_min as f64 + delta_plat).max(w_floor)
    };

    let (down, up) = if is_user_override {
        // User-calibrated hub walk: tight coach/shortcut uncertainty
        ((0.12 * w_mode).clamp(0.5, 1.5), (0.20 * w_mode).clamp(0.8, 2.2))
    } else if !is_user_override && (is_same_platform || is_same_island) {
        (0.5, if is_same_platform { 1.0 } else { 1.5 })
    } else if walk_pace == WalkPace::Fast {
        // Experienced / Fast traveler: narrowed coach-position & orientation spread
        ((0.15 * w_mode).clamp(0.5, 2.0), (0.25 * w_mode).clamp(1.0, 2.8))
    } else {
        // Right-skewed normal/relaxed walk: wrong end of 400m ICE + escalator/crowd queues
        ((0.22 * w_mode).clamp(0.8, 2.5), (0.42 * w_mode).clamp(1.5, 4.5))
    };

    let floor_bound = if is_user_override || is_same_platform {
        1.5
    } else {
        w_floor
    };
    let w_min = (w_mode - down).max(floor_bound);
    w_mode = w_mode.max(w_min);
    let w_max = (w_mode + up).max(w_min + 0.5);
    (w_min, w_mode, w_max)
}

pub fn walk_triangular_params(
    eff_walk_min: i32,
    floor_walk_min: i32,
    is_user_override: bool,
    walk_pace: WalkPace,
    same_zone: bool,
    alight_coord: (f64, f64),
    board_coord: (f64, f64),
) -> (f64, f64, f64) {
    walk_triangular_params_with_platform(
        eff_walk_min,
        floor_walk_min,
        is_user_override,
        walk_pace,
        same_zone,
        alight_coord,
        board_coord,
        false,
        false,
    )
}

/// Exact closed-form inverse-CDF sampler for `Triangular(a, c, b)`.
#[inline]
pub fn sample_triangular(rng: &mut StdRng, a: f64, c: f64, b: f64) -> f64 {
    let span = b - a;
    if span <= 1e-9 {
        return c;
    }
    let u: f64 = rng.gen::<f64>().clamp(0.0, 1.0);
    let fc = ((c - a) / span).clamp(0.0, 1.0);
    if u < fc {
        a + (u * span * (c - a)).max(0.0).sqrt()
    } else {
        b - ((1.0 - u) * span * (b - c)).max(0.0).sqrt()
    }
}

#[derive(Debug, Clone, Default)]
pub struct McFallbackStats {
    pub trip_idx: u32,
    pub board_leg: u16,
    pub alight_leg: u16,
    pub rem_rounds: usize,
    pub walk_min: i32,
    pub joint_prob: f64,
    pub mean_trigger_arr_min: i32,
    pub min_inc_delay_min: i32,
    pub max_inc_delay_min: i32,
    pub recovery_count: usize,
    pub count: usize,
}

#[derive(Debug, Clone, Default)]
pub struct McBranchStats {
    pub origin_cancel_prob: f64,
    pub hub_fallbacks: Vec<HashMap<String, McFallbackStats>>,
    pub hub_catch_probs: Vec<f64>,
    pub hub_recovery_miss_probs: Vec<f64>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ArrivalDensity {
    pub start_min: i32,
    pub step_min: i32,
    pub bins: Vec<u16>,
    pub tail_prob: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArrivalPeak {
    pub arr_min: i32,
    pub min_arr_min: i32,
    pub max_arr_min: i32,
    pub dur_min: i32,
    pub prob: f64,
    pub is_plan_a: bool,
    pub is_tail: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct McMetrics {
    pub expected_arr_min: f64,
    pub expected_duration_min: f64,
    pub p10_duration_min: f64,
    pub p50_duration_min: f64,
    pub p80_duration_min: f64,
    pub p90_duration_min: f64,
    pub p95_duration_min: f64,
    pub p90_arr_min: f64,
    pub cvar90_duration_min: f64,
    pub cvar90_arr_min: f64,
    pub entropic_score_min: f64,
    pub delta_vs_fastest_min: f64,
    pub prob_within_fastest_20m: f64,
    pub prob_on_time_10m: f64,
    pub prob_on_time_15m: f64,
    pub prob_arrive_by_deadline: Option<f64>,
    pub prob_no_missed_transfer: f64,
    pub prob_zugbindung_lifted_20m: f64,
    pub prob_fahrgastrechte_60m: f64,
    pub is_pareto_optimal: bool,
    pub is_fsd_dominated: bool,
    pub fsd_dominated_by: Option<String>,
    pub arrival_peaks: Vec<ArrivalPeak>,
    pub arrival_density: ArrivalDensity,
}

#[inline]
fn sample_std_normal(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Continuously invert the discrete delay PMF across contiguous bin bounds `[lo, hi]`
/// so there are zero inter-bin dead zones and sampling is strictly monotone in `u`.
#[inline]
fn sample_delay_from_pmf(dist: &DelayDist, bounds: &[(f64, f64); NUM_BINS], u: f64) -> f64 {
    let mut prev_cdf = 0.0f64;
    for b in 0..NUM_BINS {
        let p_b = dist.pmf[b] as f64;
        let cdf = prev_cdf + p_b;
        if u <= cdf || b == NUM_BINS - 1 {
            if b == 0 {
                return 0.0;
            }
            let (lo, hi) = bounds[b];
            let frac = if p_b > 1e-12 {
                ((u - prev_cdf) / p_b).clamp(0.0, 1.0)
            } else {
                0.5
            };
            return (lo + frac * (hi - lo)).max(0.0);
        }
        prev_cdf = cdf;
    }
    0.0
}

/// Look up a missed-transfer fallback from `alight_profiles` (when footpaths exist) or `stop_profiles`,
/// ensuring we never return the Plan A train that was just missed or canceled while still allowing
/// catchable same-zone departures that may depart slightly earlier than a missed cross-zone train.
fn lookup_missed_fallback<'a>(
    alight_prof: &'a [AlightEntry],
    stop_prof: &'a [ProfileEntry],
    actual_arr: f64,
    walk_sample: f64,
    planned_walk: i32,
    missed_trip_internal_id: &str,
    tt: &DayTimetable,
) -> Option<(&'a ProfileEntry, i32)> {
    if !alight_prof.is_empty() {
        // Scale fallback walk proportionally when the passenger's sampled pace was slower than modal.
        let pace_ratio = (walk_sample / (planned_walk.max(1) as f64)).max(1.0);
        let base_arr = actual_arr.floor() as i32;
        let start_idx = alight_prof.partition_point(|e| e.latest_arr < base_arr);
        for ae in &alight_prof[start_idx..] {
            let tid = &tt.trips[ae.entry.trip_idx as usize].internal_id;
            if tid == missed_trip_internal_id {
                continue;
            }
            let req_walk = (ae.walk_min as f64) * pace_ratio;
            if actual_arr + req_walk <= (ae.entry.dep_min as f64) + 1e-6 {
                return Some((&ae.entry, ae.walk_min));
            }
        }
        return None;
    }
    let ready_min = (actual_arr + walk_sample).ceil() as i32;
    let start_idx = stop_prof.partition_point(|e| e.dep_min < ready_min);
    for e in &stop_prof[start_idx..] {
        let tid = &tt.trips[e.trip_idx as usize].internal_id;
        if tid != missed_trip_internal_id {
            return Some((e, planned_walk));
        }
    }
    None
}

fn lookup_missed_live_fallback<'a>(
    alight_live: &'a [AlightLiveEntry],
    live_prof: &'a [LiveDepEntry],
    actual_arr: f64,
    walk_sample: f64,
    planned_walk: i32,
    missed_trip_internal_id: &str,
    incoming_trip_internal_id: &str,
    tt: &DayTimetable,
) -> Option<(&'a LiveDepEntry, i32, f64)> {
    if !alight_live.is_empty() {
        let pace_ratio = (walk_sample / (planned_walk.max(1) as f64)).max(1.0);
        let base_arr = actual_arr.floor() as i32;
        let start_idx = alight_live.partition_point(|al| al.upper_catch_arr < base_arr);
        let mut best: Option<(&'a LiveDepEntry, i32, f64)> = None;
        for al in &alight_live[start_idx..] {
            let tid = &tt.trips[al.ld.entry.trip_idx as usize].internal_id;
            if tid == missed_trip_internal_id || tid == incoming_trip_internal_id {
                continue;
            }
            let req_walk = (al.walk_min as f64) * pace_ratio;
            let req_ready = actual_arr + req_walk;
            if (al.ld.sched_dep_min as f64) < req_ready
                && req_ready <= (al.ld.upper_catch_min as f64)
            {
                let replace = match best {
                    None => true,
                    Some((cur, _, _)) => al.ld.entry.expected_arr < cur.entry.expected_arr,
                };
                if replace {
                    best = Some((&al.ld, al.walk_min, req_ready));
                }
            }
        }
        return best;
    }
    if !live_prof.is_empty() {
        let req_ready = actual_arr + walk_sample;
        let ready_floor = req_ready.floor() as i32;
        let start_idx = live_prof.partition_point(|ld| ld.upper_catch_min < ready_floor);
        let mut best: Option<(&'a LiveDepEntry, i32, f64)> = None;
        for ld in &live_prof[start_idx..] {
            let tid = &tt.trips[ld.entry.trip_idx as usize].internal_id;
            if tid == missed_trip_internal_id || tid == incoming_trip_internal_id {
                continue;
            }
            if (ld.sched_dep_min as f64) < req_ready && req_ready <= (ld.upper_catch_min as f64) {
                let replace = match best {
                    None => true,
                    Some((cur, _, _)) => ld.entry.expected_arr < cur.entry.expected_arr,
                };
                if replace {
                    best = Some((ld, planned_walk, req_ready));
                }
            }
        }
        return best;
    }
    None
}

// trip_idx -> (board_leg, alight_leg, rem_rounds, walk_min, count, sum_arr, min_inc_delay, max_inc_delay, recovery_count)
type FbAcc = (u16, u16, usize, i32, usize, f64, i32, i32, usize);

struct LegEvalSpec<'a> {
    rtrp_arr: Option<&'a RtrpEventRecord>,
    rtrp_arr_moln: Option<&'a RtrpMolnRecord>,
    rtrp_dep: Option<&'a RtrpEventRecord>,
    rtrp_dep_moln: Option<&'a RtrpMolnRecord>,
    rtrp_arr_shift_min: f64,
    rtrp_dep_shift_min: f64,
    sim_canceled: bool,
    sim_delay_min: Option<i32>,
    sim_dist: Option<DelayDist>,
}

#[allow(clippy::too_many_arguments)]
pub fn rescore_itinerary(
    tt: &DayTimetable,
    model: &DelayModel,
    itin: &ResilientItinerary,
    stop_profiles: &[Vec<Vec<ProfileEntry>>],
    alight_profiles: &[Vec<Vec<AlightEntry>>],
    live_dep_entries: &[Vec<Vec<LiveDepEntry>>],
    alight_live_entries: &[Vec<Vec<AlightLiveEntry>>],
    params: &QueryParams,
) -> (McMetrics, Vec<f64>, McBranchStats) {
    let ctx = RTRP_REQUEST_CTX.with(|cell| cell.borrow().clone());
    match ctx {
        Some((rtrp_arc, sim_overrides)) => {
            let rtrp_ref = rtrp_arc.as_deref().and_then(|o| o.as_ref());
            rescore_itinerary_with_rtrp(
                tt,
                model,
                itin,
                stop_profiles,
                alight_profiles,
                live_dep_entries,
                alight_live_entries,
                params,
                rtrp_ref,
                &sim_overrides,
            )
        }
        None => rescore_itinerary_with_rtrp(
            tt,
            model,
            itin,
            stop_profiles,
            alight_profiles,
            live_dep_entries,
            alight_live_entries,
            params,
            None,
            &[],
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rescore_itinerary_with_rtrp(
    tt: &DayTimetable,
    model: &DelayModel,
    itin: &ResilientItinerary,
    stop_profiles: &[Vec<Vec<ProfileEntry>>],
    alight_profiles: &[Vec<Vec<AlightEntry>>],
    live_dep_entries: &[Vec<Vec<LiveDepEntry>>],
    alight_live_entries: &[Vec<Vec<AlightLiveEntry>>],
    params: &QueryParams,
    rtrp: Option<&RtrpSnapshot>,
    sim_overrides: &[SimOverride],
) -> (McMetrics, Vec<f64>, McBranchStats) {
    rescore_itinerary_with_rtrp_and_feed_ts(
        tt,
        model,
        itin,
        stop_profiles,
        alight_profiles,
        live_dep_entries,
        alight_live_entries,
        params,
        rtrp,
        None,
        sim_overrides,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rescore_itinerary_with_rtrp_and_feed_ts(
    tt: &DayTimetable,
    model: &DelayModel,
    itin: &ResilientItinerary,
    stop_profiles: &[Vec<Vec<ProfileEntry>>],
    alight_profiles: &[Vec<Vec<AlightEntry>>],
    live_dep_entries: &[Vec<Vec<LiveDepEntry>>],
    alight_live_entries: &[Vec<Vec<AlightLiveEntry>>],
    params: &QueryParams,
    rtrp: Option<&RtrpSnapshot>,
    feed_timestamp: Option<u64>,
    sim_overrides: &[SimOverride],
) -> (McMetrics, Vec<f64>, McBranchStats) {
    rescore_itinerary_with_rtrp_and_copula(
        tt,
        model,
        itin,
        stop_profiles,
        alight_profiles,
        live_dep_entries,
        alight_live_entries,
        params,
        rtrp,
        feed_timestamp,
        sim_overrides,
        if let Some(snap) = rtrp {
            RegimePairAlpha::from_env_or_default_for_nu(snap.copula_nu)
        } else {
            RegimePairAlpha::default()
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rescore_itinerary_with_rtrp_and_copula(
    tt: &DayTimetable,
    model: &DelayModel,
    itin: &ResilientItinerary,
    stop_profiles: &[Vec<Vec<ProfileEntry>>],
    alight_profiles: &[Vec<Vec<AlightEntry>>],
    live_dep_entries: &[Vec<Vec<LiveDepEntry>>],
    alight_live_entries: &[Vec<Vec<AlightLiveEntry>>],
    params: &QueryParams,
    rtrp: Option<&RtrpSnapshot>,
    feed_timestamp: Option<u64>,
    sim_overrides: &[SimOverride],
    regime_alpha: RegimePairAlpha,
) -> (McMetrics, Vec<f64>, McBranchStats) {
    let rtrp = rtrp.filter(|snap| is_rtrp_snapshot_fresh(snap, feed_timestamp));
    let copula_nu = rtrp.map(|s| s.copula_nu).unwrap_or(0);
    let moln_shift_min = rtrp.map(|s| s.moln_shift_min).unwrap_or(0.0);
    let mut hasher = DefaultHasher::new();
    itin.id.hash(&mut hasher);
    params.origin_idx.hash(&mut hasher);
    params.dest_idx.hash(&mut hasher);
    let base_seed = hasher.finish();

    let n_legs = itin.legs.len();
    let dep0 = itin.effective_dep_min as f64;
    let sched_arr = itin.scheduled_arr_min as f64;
    let ref_arr = if itin.has_delayed_earlier_catch {
        itin.effective_arr_min as f64
    } else {
        sched_arr
    };
    let ref_dur = if itin.has_delayed_earlier_catch {
        itin.effective_duration_min as f64
    } else {
        itin.scheduled_duration_min as f64
    };
    let mut bin_bounds = [(0.0f64, 0.0f64); NUM_BINS];
    for b in 0..NUM_BINS {
        bin_bounds[b] = model.bin_bounds(b);
    }

    // Resolve per-leg RTRP records and `?sim=` overrides (precedence: ?sim= > GTFS-RT cancel > RTRP > DelayModel).
    let leg_specs: Vec<LegEvalSpec<'_>> = (0..n_legs)
        .map(|leg_i| {
            let leg = &itin.legs[leg_i];
            let sim_ov = sim_overrides
                .iter()
                .find(|ov| ov.trip_id == leg.trip_id || ov.trip_id == leg.raw_trip_id);
            if let Some(ov) = sim_ov {
                let sim_dist = if ov.canceled || leg.live_delay_min == Some(ov.delay_min) {
                    None
                } else {
                    Some(model.residual_around_observed(ov.delay_min, 3.0, 0.01))
                };
                return LegEvalSpec {
                    rtrp_arr: None,
                    rtrp_arr_moln: None,
                    rtrp_dep: None,
                    rtrp_dep_moln: None,
                    rtrp_arr_shift_min: 0.0,
                    rtrp_dep_shift_min: 0.0,
                    sim_canceled: ov.canceled,
                    sim_delay_min: if ov.canceled { None } else { Some(ov.delay_min) },
                    sim_dist,
                };
            }
            if leg.live_canceled {
                return LegEvalSpec {
                    rtrp_arr: None,
                    rtrp_arr_moln: None,
                    rtrp_dep: None,
                    rtrp_dep_moln: None,
                    rtrp_arr_shift_min: 0.0,
                    rtrp_dep_shift_min: 0.0,
                    sim_canceled: false,
                    sim_delay_min: None,
                    sim_dist: None,
                };
            }
            let Some(snap) = rtrp else {
                return LegEvalSpec {
                    rtrp_arr: None,
                    rtrp_arr_moln: None,
                    rtrp_dep: None,
                    rtrp_dep_moln: None,
                    rtrp_arr_shift_min: 0.0,
                    rtrp_dep_shift_min: 0.0,
                    sim_canceled: false,
                    sim_delay_min: None,
                    sim_dist: None,
                };
            };
            let meta_opt = itin.internal_leg_meta.get(leg_i);
            let (board_seq, alight_seq) = if let Some(meta) = meta_opt {
                (meta.board_leg, meta.alight_leg)
            } else if let Some(trip) = tt
                .trips
                .iter()
                .find(|t| t.internal_id == leg.trip_id)
                .or_else(|| tt.trips.iter().find(|t| t.raw_trip_id == leg.raw_trip_id))
            {
                let b_pos = tt
                    .gtfs_id_to_station
                    .get(&leg.from_id)
                    .and_then(|&sid| trip.stop_indices.iter().position(|&s| s == sid))
                    .unwrap_or(0);
                let a_pos = tt
                    .gtfs_id_to_station
                    .get(&leg.to_id)
                    .and_then(|&sid| {
                        trip.stop_indices
                            .iter()
                            .enumerate()
                            .skip(b_pos)
                            .find(|&(_, &s)| s == sid)
                            .map(|(p, _)| p)
                    })
                    .unwrap_or_else(|| trip.stop_indices.len().saturating_sub(1));
                (b_pos as u16, a_pos as u16)
            } else {
                (0u16, 1u16)
            };
            let live_arr_obs = if meta_opt.is_some_and(|m| m.live_arr_is_non_specific_prop) {
                None
            } else {
                leg.live_delay_min
            };
            let live_dep_obs = if meta_opt.is_some_and(|m| m.live_dep_is_non_specific_prop) {
                None
            } else {
                leg.live_dep_delay_min
            };
            let rtrp_arr_pair = snap
                .lookup_trip_stop_with_moln(&leg.trip_id, &leg.raw_trip_id, alight_seq, Some(false))
                .filter(|(ev, _)| {
                    !rtrp_event_contradicts_for_event_at(
                        tt,
                        ev,
                        live_arr_obs,
                        leg.arr_min,
                        None,
                        None,
                        feed_timestamp,
                    )
                });
            let rtrp_dep_pair = snap
                .lookup_trip_stop_with_moln(&leg.trip_id, &leg.raw_trip_id, board_seq, Some(true))
                .filter(|(ev, _)| {
                    !rtrp_event_contradicts_for_event_at(
                        tt,
                        ev,
                        live_dep_obs,
                        leg.dep_min,
                        None,
                        None,
                        feed_timestamp,
                    )
                });
            let rtrp_arr = rtrp_arr_pair.map(|(ev, _)| ev);
            let rtrp_arr_moln = rtrp_arr_pair.and_then(|(_, m)| m);
            let rtrp_dep = rtrp_dep_pair.map(|(ev, _)| ev);
            let rtrp_dep_moln = rtrp_dep_pair.and_then(|(_, m)| m);
            let rtrp_arr_shift_min = rtrp_arr
                .map(|ev| rtrp_live_shift_min(ev, live_arr_obs))
                .unwrap_or(0.0);
            let rtrp_dep_shift_min = rtrp_dep
                .map(|ev| rtrp_live_shift_min(ev, live_dep_obs))
                .unwrap_or(0.0);
            LegEvalSpec {
                rtrp_arr,
                rtrp_arr_moln,
                rtrp_dep,
                rtrp_dep_moln,
                rtrp_arr_shift_min,
                rtrp_dep_shift_min,
                sim_canceled: false,
                sim_delay_min: None,
                sim_dist: None,
            }
        })
        .collect();
    let any_rtrp = leg_specs
        .iter()
        .any(|s| s.rtrp_arr.is_some() || s.rtrp_dep.is_some());

    // Precompute per-transfer triangular walk distribution parameters
    let walk_params: Vec<(f64, f64, f64)> = itin
        .transfer_nodes
        .iter()
        .map(|tn| {
            walk_triangular_params_with_platform(
                tn.min_transfer_min,
                tn.floor_walk_min,
                tn.is_user_override,
                params.walk_pace,
                tn.alight_stop_idx == tn.board_stop_idx,
                tn.alight_coord,
                tn.board_coord,
                tn.is_same_platform,
                tn.is_same_island,
            )
        })
        .collect();

    // Penalize idle waiting beyond transfer walk time using effective buffer
    let idle_wait: f64 = itin
        .transfer_nodes
        .iter()
        .map(|tn| (tn.effective_buffer_min - tn.min_transfer_min).max(0) as f64)
        .sum();

    let orig_stop_idx = tt
        .gtfs_id_to_station
        .get(&itin.legs[0].from_id)
        .copied()
        .unwrap_or(params.origin_idx);
    let orig_round = stop_profiles.len().saturating_sub(1);
    let first_trip_idx = itin
        .internal_leg_meta
        .first()
        .map(|m| m.trip_idx)
        .or_else(|| {
            tt.trips
                .iter()
                .find(|t| t.internal_id == itin.legs[0].trip_id)
                .map(|t| t.idx)
        });
    let origin_cancel_fb = lookup_origin_cancel_fallback(
        tt,
        &stop_profiles[orig_round],
        orig_stop_idx,
        itin.dep_min,
        first_trip_idx,
        params,
    );

    let mut rng = StdRng::seed_from_u64(base_seed);
    let mut arr_samples = Vec::with_capacity(MC_TRIALS);
    let mut trial_outcomes: Vec<(f64, bool)> = Vec::with_capacity(MC_TRIALS);
    let mut dur_samples = Vec::with_capacity(MC_TRIALS);
    let mut gen_dur_samples = Vec::with_capacity(MC_TRIALS);
    let mut no_missed_count = 0usize;
    let mut origin_cancel_count = 0usize;
    let mut hub_reached = vec![0usize; itin.transfer_nodes.len()];
    let mut hub_caught = vec![0usize; itin.transfer_nodes.len()];
    let mut hub_recovery_misses = vec![0usize; itin.transfer_nodes.len()];
    let mut hub_fb_acc: Vec<HashMap<u32, FbAcc>> = vec![HashMap::new(); itin.transfer_nodes.len()];
    let mut on_time_10_count = 0usize;
    let mut on_time_15_count = 0usize;
    let mut deadline_count = 0usize;
    let mut zugbindung_count = 0usize;
    let mut fahrgast_60_count = 0usize;

    let mut normal_buf: Vec<f64> = Vec::with_capacity(32);
    let mut uniform_buf: Vec<f64> = Vec::with_capacity(16);
    let mut last_chi2_w = 1.0f64;

    for t_local in 0..MC_TRIALS {
        let is_anti = (t_local & 1) == 1;
        if !is_anti {
            normal_buf.clear();
            uniform_buf.clear();
        }
        let mut trng = AntitheticTrialRng {
            rng: &mut rng,
            is_anti,
            normals: &mut normal_buf,
            uniforms: &mut uniform_buf,
            n_idx: 0,
            u_idx: 0,
        };

        let z_net = trng.gen_std_normal();
        let mut z_macro = [0.0f64; RTRP_RANK_R];
        if any_rtrp {
            for z in &mut z_macro {
                *z = trng.gen_std_normal();
            }
        }
        let t_scale = if any_rtrp && copula_nu > 0 {
            if !is_anti {
                last_chi2_w = sample_chi2_nu(trng.rng, copula_nu);
            }
            ((copula_nu as f64) / last_chi2_w.max(1e-12)).sqrt()
        } else {
            1.0
        };
        let mut missed_any = false;
        let mut final_arr = ref_arr;

        // Check cancellation on Leg 0
        let spec0 = &leg_specs[0];
        let mut leg0_rtrp_d_arr_raw: Option<f64> = None;
        let leg0_canceled = if spec0.sim_canceled || itin.legs[0].live_canceled {
            true
        } else if spec0.rtrp_dep.is_some_and(|d| d.is_canceled())
            || spec0.rtrp_arr.is_some_and(|a| a.is_canceled())
        {
            true
        } else if let Some(arr_ev) = spec0.rtrp_arr {
            let p_can_0 = arr_ev
                .effective_p_cancel()
                .max(spec0.rtrp_dep.map(|d| d.effective_p_cancel()).unwrap_or(0.0));
            let eps_0 = trng.gen_std_normal();
            match arr_ev.sample_copula_with_params_shifted(
                &z_macro,
                eps_0,
                p_can_0,
                1.0,
                t_scale,
                copula_nu,
                spec0.rtrp_arr_moln,
                moln_shift_min,
            ) {
                None => true,
                Some(d) => {
                    leg0_rtrp_d_arr_raw = Some((d + spec0.rtrp_arr_shift_min).max(0.0));
                    false
                }
            }
        } else if let Some(dep_ev) = spec0.rtrp_dep {
            let eps_0 = trng.gen_std_normal();
            dep_ev
                .sample_copula_with_params_shifted(
                    &z_macro,
                    eps_0,
                    dep_ev.effective_p_cancel(),
                    1.0,
                    t_scale,
                    copula_nu,
                    spec0.rtrp_dep_moln,
                    moln_shift_min,
                )
                .is_none()
        } else {
            let p_can_0 = spec0
                .sim_dist
                .as_ref()
                .map(|d| d.p_cancel)
                .unwrap_or(itin.legs[0].p_cancel as f32);
            trng.gen_u() < p_can_0 as f64
        };

        if leg0_canceled {
            missed_any = true;
            origin_cancel_count += 1;
            if let Some(fb) = origin_cancel_fb {
                let mut arr = sample_fallback_arr_with(
                    || trng.gen_std_normal(),
                    fb.expected_arr,
                    fb.sched_arr,
                    fb.dep_min as f64 + 10.0,
                    4.5,
                );
                let fb_is_fv = tt
                    .trips
                    .get(fb.trip_idx as usize)
                    .is_some_and(|t| t.is_long_distance);
                let dep_gap = fb.dep_min - itin.legs[0].dep_min;
                if itin.legs[0].is_long_distance && fb_is_fv && (5..=75).contains(&dep_gap) {
                    if trng.gen_u() < 0.25 {
                        arr += 5.0 + 5.0 * trng.gen_u();
                    }
                }
                final_arr = arr;
            } else {
                final_arr = ref_arr + 120.0;
            }
        } else {
            // Simulate Plan A leg-by-leg with 16-factor RTRP copula (when matched)
            // or correlated hub shocks + Gram-Schmidt copula + DB Wartezeitregelung fallback.
            let mut z_prev_hub = z_net;
            let mut prev_dep_sample: Option<(f64, f64, f64, f64)> = None;
            let mut pending_rtrp_d_arr_raw = leg0_rtrp_d_arr_raw;

            for leg_i in 0..n_legs {
                let leg = &itin.legs[leg_i];
                let spec = &leg_specs[leg_i];
                let dist = spec
                    .sim_dist
                    .as_ref()
                    .unwrap_or(&itin.internal_leg_dists[leg_i]);
                let meta = itin.internal_leg_meta.get(leg_i);
                let rho = leg.to_station_rho.clamp(0.05, 0.65);

                let z_hub = if leg_i == 0 || leg_i < n_legs - 1 {
                    0.35 * z_net
                        + (1.0 - 0.35_f64 * 0.35).sqrt() * trng.gen_std_normal()
                } else {
                    const FINAL_ORTH: f64 = 0.7449832212875669; // (1.0 - 0.445).sqrt()
                    0.30 * z_net
                        + 0.50 * z_prev_hub
                        + FINAL_ORTH * trng.gen_std_normal()
                };
                let eps = trng.gen_std_normal();

                let alpha_leg = if leg_i == 0 {
                    1.0
                } else {
                    regime_alpha.for_pair(
                        itin.legs[leg_i - 1].is_long_distance,
                        leg.is_long_distance,
                    )
                };
                let t_run = (leg.arr_min - leg.dep_min).max(1) as f64;
                let d_arr_raw = if let Some(d_pre) = pending_rtrp_d_arr_raw.take() {
                    d_pre
                } else if let Some(arr_ev) = spec.rtrp_arr {
                    (arr_ev.sample_delay_copula_survived_with_params(
                        &z_macro,
                        eps,
                        alpha_leg,
                        t_scale,
                        copula_nu,
                        spec.rtrp_arr_moln,
                    ) + spec.rtrp_arr_shift_min)
                        .max(0.0)
                } else {
                    let z_leg = if let Some((_, z_dep, sigma_dep, rho_dep)) = prev_dep_sample {
                        if sigma_dep > 0.0 {
                            let beta = (-t_run / 300.0).exp().clamp(0.75, 0.98);
                            let sigma_arr = meta
                                .and_then(|m| m.arr_sigma_min)
                                .unwrap_or_else(|| model.std_delay(dist))
                                .max(1.5);
                            let a = (beta * sigma_dep / sigma_arr).clamp(0.35, 0.92);
                            gram_schmidt_coupled_z_leg(
                                z_hub,
                                z_dep,
                                rho,
                                rho_dep,
                                a,
                                leg_i == n_legs - 1,
                                eps,
                            )
                        } else {
                            rho.sqrt() * z_hub + (1.0 - rho).sqrt() * eps
                        }
                    } else {
                        rho.sqrt() * z_hub + (1.0 - rho).sqrt() * eps
                    };
                    let u = norm_cdf(z_leg);
                    sample_delay_from_pmf(dist, &bin_bounds, u)
                };

                let d_arr = if let Some((d_dep, _, _, _)) = prev_dep_sample {
                    let rec_dwell = meta.map(|m| m.recoverable_dwell_min).unwrap_or(0.0);
                    let r_max = (0.12 * t_run).max(2.0) + rec_dwell;
                    d_arr_raw.max(d_dep - r_max)
                } else {
                    d_arr_raw
                };
                let actual_arr = (leg.arr_min as f64) + d_arr;

                if leg_i == n_legs - 1 {
                    final_arr = actual_arr;
                    break;
                }

                // Transfer check to leg_i + 1
                hub_reached[leg_i] += 1;
                let next_i = leg_i + 1;
                let next_leg = &itin.legs[next_i];
                let next_spec = &leg_specs[next_i];
                let next_meta = itin.internal_leg_meta.get(next_i);
                let tn = &itin.transfer_nodes[leg_i];

                // Data-driven Anschlussaufnahme hold policy (Systemanschluss / Tagesrandlage vs Non-System)
                let hold_policy = tt.systemanschluss_cfg.evaluate_hold(
                    tn.hub_station_key.as_deref(),
                    next_leg.is_long_distance,
                    next_leg.dep_min,
                    tn.next_corridor_dep_gap_min,
                );
                let base_max_hold = if tt.systemanschluss_cfg.policies.is_empty() {
                    4.0
                } else {
                    hold_policy.map(|p| p.max_hold_min).unwrap_or(0.0)
                };

                let alpha_next = regime_alpha.for_pair(
                    leg.is_long_distance,
                    next_leg.is_long_distance,
                );
                let mut next_rtrp_canceled = false;
                let (eff_next_dep, d_next_dep_sample, hold_budget, eff_forecast_dep, sim_next_dep_delay) =
                    if next_spec.sim_canceled
                        || next_leg.live_canceled
                        || next_spec.rtrp_arr.is_some_and(|a| a.is_canceled())
                        || next_spec.rtrp_dep.is_some_and(|d| d.is_canceled())
                    {
                        next_rtrp_canceled = true;
                        (next_leg.dep_min as f64, None, 0.0, next_leg.dep_min as f64, 0.0)
                    } else if let Some(dep_ev) = next_spec.rtrp_dep {
                        let eps_dep = trng.gen_std_normal();
                        match dep_ev.sample_copula_with_params_shifted(
                            &z_macro,
                            eps_dep,
                            dep_ev.effective_p_cancel(),
                            alpha_next,
                            t_scale,
                            copula_nu,
                            next_spec.rtrp_dep_moln,
                            moln_shift_min,
                        ) {
                            None => {
                                next_rtrp_canceled = true;
                                (next_leg.dep_min as f64, None, 0.0, next_leg.dep_min as f64, 0.0)
                            }
                            Some(d_next_dep_raw) => {
                                let d_next_dep = (d_next_dep_raw + next_spec.rtrp_dep_shift_min).max(0.0);
                                const UNANNOUNCED_DEP_SLIP_CAP_MIN: f64 = 2.5;
                                let next_confirmed_live_dep = next_spec
                                    .sim_delay_min
                                    .or(next_leg.live_dep_delay_min)
                                    .unwrap_or(0);
                                let credited_dep = if next_confirmed_live_dep < 2 {
                                    d_next_dep.min(UNANNOUNCED_DEP_SLIP_CAP_MIN)
                                } else {
                                    d_next_dep
                                };
                                let eff_dep = (next_leg.dep_min as f64)
                                    + (credited_dep - DOOR_HAIRCUT_MIN).max(0.0);
                                let fc_mean = next_meta
                                    .and_then(|m| m.dep_forecast)
                                    .map(|f| f.mean_delay_min)
                                    .unwrap_or_else(|| {
                                        credited_live_dep_delay(
                                            next_leg
                                                .live_dep_delay_min
                                                .or_else(|| dep_ev.d_obs())
                                                .unwrap_or(0),
                                        )
                                    });
                                let credited_fc = if next_confirmed_live_dep < 2 {
                                    fc_mean.min(UNANNOUNCED_DEP_SLIP_CAP_MIN)
                                } else {
                                    fc_mean
                                };
                                let eff_fc_dep = (next_leg.dep_min as f64)
                                    + (credited_fc - DOOR_HAIRCUT_MIN).max(0.0);
                                let hb = if tn.is_delayed_earlier_catch {
                                    0.0
                                } else {
                                    (base_max_hold - credited_dep).max(0.0)
                                };
                                (
                                    eff_dep,
                                    Some((credited_dep, 0.0, 0.0, 0.0)),
                                    hb,
                                    eff_fc_dep,
                                    d_next_dep,
                                )
                            }
                        }
                    } else if next_spec.sim_dist.is_none()
                        && next_spec.sim_delay_min.is_none()
                        && next_meta
                            .and_then(|m| m.dep_forecast)
                            .is_some_and(|f| f.raw_delay_min >= 2)
                    {
                        let fc = next_meta.unwrap().dep_forecast.unwrap();
                        let rho_dep = (0.5 * rho).clamp(0.05, 0.25);
                        let z_dep = rho_dep.sqrt() * z_hub
                            + (1.0 - rho_dep).sqrt() * trng.gen_std_normal();
                        let d_next_dep =
                            (fc.mean_delay_min + fc.sigma_dep_min * z_dep).max(0.0);
                        let eff_dep = (next_leg.dep_min as f64)
                            + (d_next_dep - DOOR_HAIRCUT_MIN).max(0.0);
                        let eff_fc_dep = (next_leg.dep_min as f64)
                            + (fc.mean_delay_min - DOOR_HAIRCUT_MIN).max(0.0);
                        let hb = if tn.is_delayed_earlier_catch {
                            0.0
                        } else {
                            (base_max_hold - d_next_dep).max(0.0)
                        };
                        (
                            eff_dep,
                            Some((d_next_dep, z_dep, fc.sigma_dep_min, rho_dep)),
                            hb,
                            eff_fc_dep,
                            d_next_dep,
                        )
                    } else {
                        let next_live_dep = credited_live_dep_delay(
                            next_spec
                                .sim_delay_min
                                .or(next_leg.live_dep_delay_min)
                                .unwrap_or(0),
                        );
                        let out_dep_delay = if next_live_dep <= 0.0
                            && next_leg.expected_arr_delay_min >= 0.5
                            && z_hub > 0.8
                        {
                            ((z_hub - 0.8) * 1.1).min(2.5)
                        } else {
                            0.0
                        };
                        let eff_dep =
                            (next_leg.dep_min as f64) + next_live_dep + out_dep_delay;
                        let hb = if tn.is_delayed_earlier_catch {
                            0.0
                        } else {
                            (base_max_hold - next_live_dep - out_dep_delay).max(0.0)
                        };
                        (
                            eff_dep,
                            None,
                            hb,
                            (next_leg.dep_min as f64) + next_live_dep,
                            next_live_dep + out_dep_delay,
                        )
                    };

                // 1) Dispatcher Wartezeitregelung decision uses official MUZ (`w_official`),
                //    independent of personal walk pace or coach position.
                let w_official = tn.default_walk_min as f64;
                let train_deficit = actual_arr + w_official - eff_next_dep;
                let hold_ext = if train_deficit <= 0.0 || hold_budget <= 0.0 {
                    0.0
                } else if train_deficit <= hold_budget {
                    let hold_p = if let Some(pol) = hold_policy {
                        crate::gtfs::SystemanschlussHoldsConfig::hold_prob_for_deficit(pol, train_deficit)
                    } else if train_deficit <= 2.0 {
                        if next_leg.is_long_distance { 0.12 } else { 0.35 }
                    } else if next_leg.is_long_distance {
                        0.04
                    } else {
                        0.14
                    };
                    if trng.gen_u() < hold_p {
                        train_deficit.min(hold_budget)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                // 2) Physical door gate uses stochastic asymmetric triangular walk sample
                //    + unexpected platform-swap tail (+3m when !is_user_override)
                let (w_min, w_mode, w_max) = walk_params[leg_i];
                let mut walk_sample =
                    sample_triangular_with(|| trng.gen_u(), w_min, w_mode, w_max);
                if !tn.is_user_override && tn.p_platform_swap > 0.0 && trng.gen_u() < tn.p_platform_swap {
                    walk_sample += 3.0;
                }
                let required_ready = actual_arr + walk_sample;
                let physical_caught = required_ready <= eff_next_dep + hold_ext;

                // 3) Check cancellation of next leg (via RTRP 16-factor copula when matched, else random)
                let next_canceled = if next_rtrp_canceled {
                    true
                } else if let Some(dep_ev) = next_spec.rtrp_dep {
                    if let Some(arr_ev) = next_spec.rtrp_arr {
                        let p_dep = dep_ev.effective_p_cancel();
                        let p_arr = arr_ev.effective_p_cancel();
                        if p_arr > p_dep + 1e-6 {
                            let p_extra = ((p_arr - p_dep) / (1.0 - p_dep).max(1e-9)).clamp(0.0, 1.0);
                            let eps_next = trng.gen_std_normal();
                            match arr_ev.sample_copula_with_params_shifted(
                                &z_macro,
                                eps_next,
                                p_extra,
                                alpha_next,
                                t_scale,
                                copula_nu,
                                next_spec.rtrp_arr_moln,
                                moln_shift_min,
                            ) {
                                None => true,
                                Some(d_arr_next) => {
                                    pending_rtrp_d_arr_raw =
                                        Some((d_arr_next + next_spec.rtrp_arr_shift_min).max(0.0));
                                    false
                                }
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else if let Some(arr_ev) = next_spec.rtrp_arr {
                    let eps_next = trng.gen_std_normal();
                    match arr_ev.sample_copula_with_params_shifted(
                        &z_macro,
                        eps_next,
                        arr_ev.effective_p_cancel(),
                        alpha_next,
                        t_scale,
                        copula_nu,
                        next_spec.rtrp_arr_moln,
                        moln_shift_min,
                    ) {
                        None => true,
                        Some(d_arr_next) => {
                            pending_rtrp_d_arr_raw =
                                Some((d_arr_next + next_spec.rtrp_arr_shift_min).max(0.0));
                            false
                        }
                    }
                } else {
                    let p_can_next = next_spec
                        .sim_dist
                        .as_ref()
                        .map(|d| d.p_cancel as f64)
                        .unwrap_or(next_leg.p_cancel as f64);
                    trng.gen_u() < p_can_next
                };

                if physical_caught && !next_canceled {
                    hub_caught[leg_i] += 1;
                    z_prev_hub = z_hub;
                    prev_dep_sample = d_next_dep_sample;
                    continue;
                }

                // Missed transfer or next leg canceled -> fallback!
                let _ = pending_rtrp_d_arr_raw;
                let is_recovery_miss = !next_canceled
                    && tn.is_delayed_earlier_catch
                    && (d_arr <= 1.0 || required_ready <= eff_forecast_dep);
                if is_recovery_miss {
                    hub_recovery_misses[leg_i] += 1;
                }

                missed_any = true;
                let rem_r = (stop_profiles.len().saturating_sub(1))
                    .min(params.max_transfers.saturating_sub(leg_i + 1));
                let alight_idx = tn.alight_stop_idx as usize;
                let sched_fb_opt = lookup_missed_fallback(
                    &alight_profiles[rem_r][alight_idx],
                    &stop_profiles[rem_r][alight_idx],
                    actual_arr,
                    walk_sample,
                    tn.min_transfer_min,
                    &next_leg.trip_id,
                    tt,
                );
                let live_fb_opt = if rem_r < live_dep_entries.len() {
                    let ap_l = alight_live_entries
                        .get(rem_r)
                        .and_then(|v| v.get(alight_idx))
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);
                    let sp_l = live_dep_entries
                        .get(rem_r)
                        .and_then(|v| v.get(alight_idx))
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);
                    lookup_missed_live_fallback(
                        ap_l,
                        sp_l,
                        actual_arr,
                        walk_sample,
                        tn.min_transfer_min,
                        &next_leg.trip_id,
                        &leg.trip_id,
                        tt,
                    )
                } else {
                    None
                };

                let residual_sd = 4.0 + 2.5 * (rem_r as f64);
                let inc_delay_i = d_arr.round().max(0.0) as i32;
                let mut record_fb = |entry: &ProfileEntry, fb_walk: i32| {
                    if leg_i < hub_fb_acc.len() {
                        let rec_inc = if is_recovery_miss { 1 } else { 0 };
                        hub_fb_acc[leg_i]
                            .entry(entry.trip_idx)
                            .and_modify(|e| {
                                e.4 += 1;
                                e.5 += actual_arr;
                                e.6 = e.6.min(inc_delay_i);
                                e.7 = e.7.max(inc_delay_i);
                                e.8 += rec_inc;
                            })
                            .or_insert((
                                entry.board_leg,
                                entry.alight_leg,
                                rem_r,
                                fb_walk,
                                1,
                                actual_arr,
                                inc_delay_i,
                                inc_delay_i,
                                rec_inc,
                            ));
                    }
                };

                let prev_fv_disrupted = (next_leg.is_long_distance
                    && (next_canceled || sim_next_dep_delay >= 30.0))
                    || (leg.is_long_distance && d_arr >= 30.0);
                let sched_exp_arr =
                    sched_fb_opt.map(|(e, _)| e.expected_arr).unwrap_or(f64::INFINITY);
                let mut took_live_fb = false;
                if let Some((ld, fb_walk, req_ready_fb)) = live_fb_opt {
                    if ld.entry.expected_arr < sched_exp_arr {
                        let fb_trip = &tt.trips[ld.entry.trip_idx as usize];
                        let rtrp_fb_dep = rtrp.and_then(|snap| {
                            snap.lookup_trip_stop_with_moln(
                                &fb_trip.internal_id,
                                &fb_trip.raw_trip_id,
                                ld.entry.board_leg,
                                Some(true),
                            )
                        });
                        let rtrp_fb_arr = rtrp.and_then(|snap| {
                            snap.lookup_trip_stop_with_moln(
                                &fb_trip.internal_id,
                                &fb_trip.raw_trip_id,
                                ld.entry.alight_leg,
                                Some(false),
                            )
                        });
                        let alpha_fb = regime_alpha.for_pair(
                            leg.is_long_distance,
                            fb_trip.is_long_distance,
                        );
                        let fb_rtrp_canceled = rtrp_fb_dep.is_some_and(|(e, _)| e.is_canceled())
                            || rtrp_fb_arr.is_some_and(|(e, _)| e.is_canceled());
                        let d_fb_dep_opt = if fb_rtrp_canceled {
                            None
                        } else if let Some((dep_ev, dep_moln)) = rtrp_fb_dep {
                            dep_ev
                                .sample_copula_with_params_shifted(
                                    &z_macro,
                                    trng.gen_std_normal(),
                                    dep_ev.effective_p_cancel(),
                                    alpha_fb,
                                    t_scale,
                                    copula_nu,
                                    dep_moln,
                                    moln_shift_min,
                                )
                                .map(|d| d.max(0.0))
                        } else {
                            Some(
                                (ld.mean_dep_delay_min
                                    + ld.dep_sigma_min * trng.gen_std_normal())
                                .max(0.0),
                            )
                        };
                        if let Some(d_fb_dep) = d_fb_dep_opt {
                            let fb_boardable = (ld.sched_dep_min as f64)
                                + (d_fb_dep - DOOR_HAIRCUT_MIN).max(0.0);
                            if req_ready_fb <= fb_boardable {
                                took_live_fb = true;
                                record_fb(&ld.entry, fb_walk);
                                let t_run_fb = (fb_trip.arr_mins[ld.entry.alight_leg as usize]
                                    - fb_trip.dep_mins[ld.entry.board_leg as usize])
                                    .max(1) as f64;
                                let r_max_fb = (0.12 * t_run_fb).max(2.0);
                                let min_floor = ((ld.sched_dep_min as f64)
                                    + d_fb_dep
                                    + t_run_fb
                                    - r_max_fb)
                                    .max(req_ready_fb + 5.0);
                                let mut arr = if let Some((arr_ev, arr_moln)) = rtrp_fb_arr {
                                    let d_rtrp_arr = arr_ev
                                        .sample_delay_copula_survived_with_params(
                                            &z_macro,
                                            trng.gen_std_normal(),
                                            alpha_fb,
                                            t_scale,
                                            copula_nu,
                                            arr_moln,
                                        )
                                        .max(0.0);
                                    let fb_leg_sched_arr =
                                        fb_trip.arr_mins[ld.entry.alight_leg as usize];
                                    let rem_noise = if ld.entry.sched_arr > fb_leg_sched_arr {
                                        residual_sd * trng.gen_std_normal()
                                    } else {
                                        0.0
                                    };
                                    ((ld.entry.sched_arr as f64) + d_rtrp_arr + rem_noise)
                                        .max(min_floor)
                                } else {
                                    let expected_cond = ld.entry.expected_arr
                                        + (d_fb_dep - ld.mean_dep_delay_min).max(0.0) * 0.85;
                                    sample_fallback_arr_with(
                                        || trng.gen_std_normal(),
                                        expected_cond,
                                        ld.entry.sched_arr,
                                        min_floor,
                                        residual_sd,
                                    )
                                };
                                let dep_gap = ld.entry.dep_min - next_leg.dep_min;
                                if fb_trip.is_long_distance
                                    && prev_fv_disrupted
                                    && (5..=75).contains(&dep_gap)
                                    && trng.gen_u() < 0.25
                                {
                                    arr += 5.0 + 5.0 * trng.gen_u();
                                }
                                final_arr = arr;
                            }
                        }
                    }
                }
                if !took_live_fb {
                    if let Some((fb, fb_walk)) = sched_fb_opt {
                        record_fb(fb, fb_walk);
                        let ready_floor = (actual_arr + walk_sample).ceil() + 5.0;
                        let mut arr = sample_fallback_arr_with(
                            || trng.gen_std_normal(),
                            fb.expected_arr,
                            fb.sched_arr,
                            ready_floor,
                            residual_sd,
                        );
                        let fb_is_fv = tt
                            .trips
                            .get(fb.trip_idx as usize)
                            .is_some_and(|t| t.is_long_distance);
                        let dep_gap = fb.dep_min - next_leg.dep_min;
                        if fb_is_fv
                            && prev_fv_disrupted
                            && (5..=75).contains(&dep_gap)
                            && trng.gen_u() < 0.25
                        {
                            arr += 5.0 + 5.0 * trng.gen_u();
                        }
                        final_arr = arr;
                    } else {
                        final_arr = actual_arr + 360.0;
                    }
                }
                break;
            }
        }

        if !missed_any {
            no_missed_count += 1;
        }
        let eff_delay = final_arr - ref_arr;
        if eff_delay <= 10.0 {
            on_time_10_count += 1;
        }
        if eff_delay <= 15.0 {
            on_time_15_count += 1;
        }
        if let Some(dl) = params.deadline_min {
            if final_arr <= dl as f64 {
                deadline_count += 1;
            }
        }
        let sched_delay = final_arr - sched_arr;
        if sched_delay >= 20.0 || (params.mode == TicketMode::Sparpreis && missed_any) {
            zugbindung_count += 1;
        }
        if sched_delay >= 60.0 {
            fahrgast_60_count += 1;
        }
        let dur_i = (final_arr - dep0).max(1.0);
        let gen_dur_i = dur_i + 0.35 * idle_wait + 0.30 * (dur_i - ref_dur).max(0.0);
        arr_samples.push(final_arr);
        trial_outcomes.push((final_arr, !missed_any));
        dur_samples.push(dur_i);
        gen_dur_samples.push(gen_dur_i);
    }

    arr_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dur_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    gen_dur_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n_f = MC_TRIALS as f64;
    let mean_arr = arr_samples.iter().sum::<f64>() / n_f;
    let q = |p: f64| -> f64 {
        let idx = ((p * (MC_TRIALS - 1) as f64).round() as usize).min(MC_TRIALS - 1);
        arr_samples[idx]
    };
    let round1 = |x: f64| (x * 10.0).round() / 10.0;
    let round3 = |x: f64| (x * 1000.0).round() / 1000.0;

    let cvar_start = ((0.90 * n_f).floor() as usize).min(MC_TRIALS - 1);
    let cvar_count = (MC_TRIALS - cvar_start) as f64;
    let cvar90_arr = arr_samples[cvar_start..].iter().sum::<f64>() / cvar_count;
    let cvar90_dur = dur_samples[cvar_start..].iter().sum::<f64>() / cvar_count;

    // R1: Coherent Generalized Mean-CVaR (with zero-padding-arbitrage idle wait valuation)
    let lambda = if params.theta <= 1e-6 {
        0.0
    } else {
        (params.theta / (params.theta + 0.055)).clamp(0.0, 0.70)
    };
    let mean_gen = gen_dur_samples.iter().sum::<f64>() / n_f;
    let cvar90_gen = gen_dur_samples[cvar_start..].iter().sum::<f64>() / cvar_count;
    let miss_prob = 1.0 - (no_missed_count as f64 / n_f);
    let hassle = if params.mode == TicketMode::Sparpreis {
        params.miss_penalty_min * miss_prob
    } else {
        params.miss_penalty_min * 4.0 * miss_prob * (1.0 - miss_prob)
    };
    let entropic_score = (1.0 - lambda) * mean_gen + lambda * cvar90_gen + hassle;

    let hub_fallbacks = hub_fb_acc
        .into_iter()
        .map(|m| {
            m.into_iter()
                .map(|(tid, (bl, al, rr, wm, cnt, sum_arr, min_d, max_d, rec_cnt))| {
                    let id = tt.trips[tid as usize].internal_id.clone();
                    let prob = round3(cnt as f64 / n_f);
                    let mean_a = (sum_arr / (cnt as f64)).round() as i32;
                    (
                        id,
                        McFallbackStats {
                            trip_idx: tid,
                            board_leg: bl,
                            alight_leg: al,
                            rem_rounds: rr,
                            walk_min: wm,
                            joint_prob: prob,
                            mean_trigger_arr_min: mean_a,
                            min_inc_delay_min: min_d,
                            max_inc_delay_min: max_d,
                            recovery_count: rec_cnt,
                            count: cnt,
                        },
                    )
                })
                .collect()
        })
        .collect();
    let hub_catch_probs: Vec<f64> = (0..itin.transfer_nodes.len())
        .map(|hi| {
            if hub_reached[hi] > 0 {
                round3(hub_caught[hi] as f64 / hub_reached[hi] as f64)
            } else {
                itin.transfer_nodes[hi].catch_prob
            }
        })
        .collect();
    let hub_recovery_miss_probs: Vec<f64> = (0..itin.transfer_nodes.len())
        .map(|hi| {
            if hub_reached[hi] > 0 {
                round3(hub_recovery_misses[hi] as f64 / hub_reached[hi] as f64)
            } else {
                0.0
            }
        })
        .collect();
    let branch_stats = McBranchStats {
        origin_cancel_prob: round3(origin_cancel_count as f64 / n_f),
        hub_fallbacks,
        hub_catch_probs,
        hub_recovery_miss_probs,
    };

    let p90_arr = q(0.90);

    // Cluster Monte Carlo arrival samples into Plan A (!missed_any) + fallback (missed_any) arrival modes
    let mut plan_a_samples: Vec<f64> = Vec::with_capacity(no_missed_count);
    let mut post_plan: Vec<f64> = Vec::with_capacity(MC_TRIALS - no_missed_count);
    for (arr, is_plan_a) in trial_outcomes {
        if is_plan_a {
            plan_a_samples.push(arr);
        } else {
            post_plan.push(arr);
        }
    }
    plan_a_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    post_plan.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mut arrival_peaks = Vec::new();
    let has_plan_a_peak = !plan_a_samples.is_empty();
    if has_plan_a_peak {
        let med = plan_a_samples[plan_a_samples.len() / 2];
        let ref_i = ref_arr.round() as i32;
        let pk_arr = if (med - ref_arr).abs() <= 3.0 {
            ref_i
        } else {
            med.round() as i32
        };
        arrival_peaks.push(ArrivalPeak {
            arr_min: pk_arr,
            min_arr_min: (plan_a_samples[0].floor() as i32).min(pk_arr),
            max_arr_min: (plan_a_samples[plan_a_samples.len() - 1].ceil() as i32).max(pk_arr),
            dur_min: (pk_arr as f64 - dep0).round().max(1.0) as i32,
            prob: round3(plan_a_samples.len() as f64 / n_f),
            is_plan_a: true,
            is_tail: false,
        });
    }
    let mut clusters: Vec<(f64, usize, usize)> = Vec::new();
    if !post_plan.is_empty() {
        let mut start = 0usize;
        for i in 1..=post_plan.len() {
            let split = i == post_plan.len()
                || (post_plan[i] - post_plan[i - 1] > 12.0)
                || (post_plan[i] - post_plan[start] > 35.0);
            if split {
                let mid = start + (i - start) / 2;
                clusters.push((post_plan[mid], start, i));
                start = i;
            }
        }
    }
    if clusters.len() <= 3 {
        for (med, st_i, en_i) in clusters {
            let cnt = en_i - st_i;
            arrival_peaks.push(ArrivalPeak {
                arr_min: med.round() as i32,
                min_arr_min: post_plan[st_i].floor() as i32,
                max_arr_min: post_plan[en_i - 1].ceil() as i32,
                dur_min: (med - dep0).round().max(1.0) as i32,
                prob: round3(cnt as f64 / n_f),
                is_plan_a: false,
                is_tail: false,
            });
        }
    } else {
        let mut big: Vec<usize> = clusters
            .iter()
            .enumerate()
            .filter(|&(_, &(_, s, e))| e - s >= 25)
            .map(|(idx, _)| idx)
            .collect();
        big.sort_by_key(|&idx| std::cmp::Reverse(clusters[idx].2 - clusters[idx].1));
        big.truncate(2);
        big.sort_unstable();

        let mut tail_vals: Vec<f64> = Vec::new();
        for (idx, (med, st_i, en_i)) in clusters.iter().enumerate() {
            if big.contains(&idx) {
                let cnt = en_i - st_i;
                arrival_peaks.push(ArrivalPeak {
                    arr_min: med.round() as i32,
                    min_arr_min: post_plan[*st_i].floor() as i32,
                    max_arr_min: post_plan[*en_i - 1].ceil() as i32,
                    dur_min: (med - dep0).round().max(1.0) as i32,
                    prob: round3(cnt as f64 / n_f),
                    is_plan_a: false,
                    is_tail: false,
                });
            } else {
                tail_vals.extend_from_slice(&post_plan[*st_i..*en_i]);
            }
        }
        if !tail_vals.is_empty() {
            tail_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = tail_vals[tail_vals.len() / 2];
            arrival_peaks.push(ArrivalPeak {
                arr_min: med.round() as i32,
                min_arr_min: tail_vals[0].floor() as i32,
                max_arr_min: tail_vals[tail_vals.len() - 1].ceil() as i32,
                dur_min: (med - dep0).round().max(1.0) as i32,
                prob: round3(tail_vals.len() as f64 / n_f),
                is_plan_a: false,
                is_tail: true,
            });
            let fb_start = if has_plan_a_peak { 1 } else { 0 };
            arrival_peaks[fb_start..].sort_by_key(|p| (p.is_tail, p.arr_min));
        }
    }

    // Build compact 2-minute per-mille arrival density histogram for continuous KDE rendering
    const STEP_MIN: i32 = 2;
    const MAX_SPAN_MIN: i32 = 180;
    let min_arr = arr_samples[0].min(ref_arr);
    let start_min = (min_arr.floor() as i32) - ((min_arr.floor() as i32).rem_euclid(STEP_MIN));
    let p98_arr = q(0.98);
    let max_sample = arr_samples[MC_TRIALS - 1];
    let target_end = if max_sample <= (start_min + MAX_SPAN_MIN) as f64 {
        (max_sample.ceil() as i32 + STEP_MIN).max(start_min + 24)
    } else {
        ((p98_arr + 12.0).ceil() as i32)
            .max(ref_arr.round() as i32 + 30)
            .min(start_min + MAX_SPAN_MIN)
    };
    let n_bins = (((target_end - start_min + STEP_MIN - 1) / STEP_MIN).clamp(12, 90)) as usize;
    let end_min = start_min + (n_bins as i32) * STEP_MIN;
    let mut bins = vec![0u16; n_bins];
    let mut tail_count = 0usize;
    for &a in &arr_samples {
        if a >= end_min as f64 {
            tail_count += 1;
        } else {
            let idx = (((a - start_min as f64) / STEP_MIN as f64).floor() as isize)
                .clamp(0, (n_bins - 1) as isize) as usize;
            bins[idx] = bins[idx].saturating_add(1);
        }
    }
    if tail_count == 0 {
        if let Some(last_nz) = bins.iter().rposition(|&c| c > 0) {
            let keep = (last_nz + 3).max(12).min(n_bins);
            bins.truncate(keep);
        }
    }
    let arrival_density = ArrivalDensity {
        start_min,
        step_min: STEP_MIN,
        bins,
        tail_prob: round3(tail_count as f64 / n_f),
    };

    let metrics = McMetrics {
        expected_arr_min: round1(mean_arr),
        expected_duration_min: round1((mean_arr - dep0).max(1.0)),
        p10_duration_min: round1((q(0.10) - dep0).max(1.0)),
        p50_duration_min: round1((q(0.50) - dep0).max(1.0)),
        p80_duration_min: round1((q(0.80) - dep0).max(1.0)),
        p90_duration_min: round1((p90_arr - dep0).max(1.0)),
        p95_duration_min: round1((q(0.95) - dep0).max(1.0)),
        p90_arr_min: round1(p90_arr),
        cvar90_duration_min: round1(cvar90_dur.max(1.0)),
        cvar90_arr_min: round1(cvar90_arr),
        entropic_score_min: round1(entropic_score.max(1.0)),
        delta_vs_fastest_min: 0.0,
        prob_within_fastest_20m: 0.0,
        prob_on_time_10m: round3(on_time_10_count as f64 / n_f),
        prob_on_time_15m: round3(on_time_15_count as f64 / n_f),
        prob_arrive_by_deadline: params.deadline_min.map(|_| round3(deadline_count as f64 / n_f)),
        prob_no_missed_transfer: round3(no_missed_count as f64 / n_f),
        prob_zugbindung_lifted_20m: round3(zugbindung_count as f64 / n_f),
        prob_fahrgastrechte_60m: round3(fahrgast_60_count as f64 / n_f),
        is_pareto_optimal: false,
        is_fsd_dominated: false,
        fsd_dominated_by: None,
        arrival_peaks,
        arrival_density,
    };
    (metrics, dur_samples, branch_stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delay_model::norm_station;
    use crate::gtfs::{Connection, Station, Trip};
    use crate::meat::{LegInfo, RiskProfile, TransferNode};
    use crate::rtrp::{
        quantize_loadings_q8, quantize_pmf_q16, FLAG_ARRIVAL, FLAG_DEPARTURE, RTRP_D_OBS_MISSING,
        RTRP_NUM_BINS, RTRP_RANK_R,
    };
    use std::path::Path;

    fn make_station(idx: u32, id: &str, name: &str) -> Station {
        Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.05,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        }
    }

    #[test]
    fn test_montecarlo_rtrp_copula_fallback_and_sim_precedence() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let mut pmf_zero_15 = [0.0f32; NUM_BINS];
        pmf_zero_15[0] = 1.0;
        let dist_zero = DelayDist { pmf: pmf_zero_15, p_cancel: 0.0 };

        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("A".to_string(), 0);
        gtfs_id_to_station.insert("B".to_string(), 1);
        gtfs_id_to_station.insert("C".to_string(), 2);

        let t1 = Trip {
            idx: 0,
            internal_id: "fv:T1".to_string(),
            raw_trip_id: "T1".to_string(),
            feed: "fv",
            route_short: "ICE 1".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE1".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: vec!["A".to_string(), "B".to_string()],
            arr_mins: vec![480, 540],
            dep_mins: vec![480, 540],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };
        let t2 = Trip {
            idx: 1,
            internal_id: "fv:T2".to_string(),
            raw_trip_id: "T2".to_string(),
            feed: "fv",
            route_short: "ICE 2".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE2".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![1, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: vec!["B".to_string(), "C".to_string()],
            arr_mins: vec![548, 610],
            dep_mins: vec![548, 610],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };
        let t3 = Trip {
            idx: 2,
            internal_id: "rv:T3".to_string(),
            raw_trip_id: "T3".to_string(),
            feed: "rv",
            route_short: "RE 3".to_string(),
            train_cat: "RE".to_string(),
            line_clean: "RE3".to_string(),
            is_long_distance: false,
            service_day_offset: 0,
            stop_indices: vec![1, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: vec!["B".to_string(), "C".to_string()],
            arr_mins: vec![580, 650],
            dep_mins: vec![580, 650],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };

        let mut tt = DayTimetable {
            date_str: "2026-12-14".to_string(),
            is_weekend: false,
            stations: vec![
                make_station(0, "A", "Stop A"),
                make_station(1, "B", "Stop B"),
                make_station(2, "C", "Stop C"),
            ],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 3],
            gtfs_id_to_station,
            trips: vec![t1, t2, t3],
            raw_trip_to_indices: HashMap::new(),
            connections: vec![
                Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 480, arr_min: 540, is_long_distance: true },
                Connection { trip_idx: 1, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 548, arr_min: 610, is_long_distance: true },
                Connection { trip_idx: 2, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 580, arr_min: 650, is_long_distance: false },
            ],
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let params = QueryParams {
            origin_idx: 0,
            dest_idx: 2,
            origin_nodes: vec![0],
            dest_nodes: vec![2],
            origin_label: None,
            dest_label: None,
            max_transfers: 2,
            mode: TicketMode::Flex,
            deadline_min: None,
            risk_profile: RiskProfile::Balanced,
            theta: 0.025,
            miss_penalty_min: 10.0,
            walk_offset_min: 0,
            walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(),
            min_dep_min: 0,
            max_dep_min: 1439,
        };

        let leg1 = LegInfo {
            trip_id: "fv:T1".into(),
            raw_trip_id: "T1".into(),
            route_short: "ICE 1".into(),
            train_cat: "ICE".into(),
            is_long_distance: true,
            from_id: "A".into(),
            from_name: "Stop A".into(),
            to_id: "B".into(),
            to_name: "Stop B".into(),
            terminus_name: "Stop B".into(),
            intermediate_stops_count: 0,
            total_stops: 2,
            dep_track: None,
            arr_track: None,
            dep_min: 480,
            arr_min: 540,
            live_delay_min: None,
            live_dep_delay_min: None,
            live_dep_sigma_min: None,
            live_upstream_delay_min: None,
            live_upstream_station: None,
            is_ml_forecast: false,
            is_telemetry_missing: false,
            live_canceled: false,
            is_delayed_earlier_catch: false,
            expected_dep_delay_min: 0.0,
            expected_arr_delay_min: 0.0,
            p_delay_gt5: 0.0,
            p_delay_gt15: 0.0,
            p_cancel: 0.0,
            arr_delay_pmf: pmf_zero_15.to_vec(),
            to_bottleneck_added_delay: 0.0,
            to_station_rho: 0.05,
            is_bottleneck_hub: false,
        };
        let leg2 = LegInfo {
            trip_id: "fv:T2".into(),
            raw_trip_id: "T2".into(),
            route_short: "ICE 2".into(),
            train_cat: "ICE".into(),
            is_long_distance: true,
            from_id: "B".into(),
            from_name: "Stop B".into(),
            to_id: "C".into(),
            to_name: "Stop C".into(),
            terminus_name: "Stop C".into(),
            intermediate_stops_count: 0,
            total_stops: 2,
            dep_track: None,
            arr_track: None,
            dep_min: 548,
            arr_min: 610,
            live_delay_min: None,
            live_dep_delay_min: None,
            live_dep_sigma_min: None,
            live_upstream_delay_min: None,
            live_upstream_station: None,
            is_ml_forecast: false,
            is_telemetry_missing: false,
            live_canceled: false,
            is_delayed_earlier_catch: false,
            expected_dep_delay_min: 0.0,
            expected_arr_delay_min: 0.0,
            p_delay_gt5: 0.0,
            p_delay_gt15: 0.0,
            p_cancel: 0.0,
            arr_delay_pmf: pmf_zero_15.to_vec(),
            to_bottleneck_added_delay: 0.0,
            to_station_rho: 0.05,
            is_bottleneck_hub: false,
        };
        let itin = ResilientItinerary {
            id: "test-itin-rtrp".into(),
            dep_min: 480,
            scheduled_arr_min: 610,
            scheduled_duration_min: 130,
            scheduled_wait_min: 8,
            has_delayed_earlier_catch: false,
            effective_dep_min: 480,
            effective_arr_min: 610,
            effective_duration_min: 130,
            effective_wait_min: 8,
            transfers: 1,
            legs: vec![leg1, leg2],
            transfer_nodes: vec![TransferNode {
                station_id: "B".into(),
                station_name: "Stop B".into(),
                from_station_id: "B".into(),
                from_station_name: "Stop B".into(),
                to_station_id: "B".into(),
                to_station_name: "Stop B".into(),
                from_zone: None,
                to_zone: None,
                hub_name: "Stop B".into(),
                override_key: "b".into(),
                scheduled_buffer_min: 8,
                effective_buffer_min: 8,
                min_transfer_min: 5,
                default_walk_min: 5,
                floor_walk_min: 3,
                walk_min_bound: 4.0,
                walk_max_bound: 7.0,
                is_user_override: false,
                is_cross_zone: false,
                is_delayed_earlier_catch: false,
                recovery_miss_prob: 0.0,
                walk_note: None,
                max_catch_delay_min: 3,
                catch_prob: 1.0,
                platform_match_kind: None,
                platform_walk_label: None,
                hold_policy_label: None,
                likely_hold_max_min: None,
                is_tier1_systemanschluss: false,
                fallbacks: Vec::new(),
                alight_stop_idx: 1,
                board_stop_idx: 1,
                alight_coord: (50.0, 8.0),
                board_coord: (50.0, 8.0),
                alight_child_id: "B".to_string(),
                board_child_id: "B".to_string(),
                next_corridor_dep_gap_min: 0,
                next_is_long_distance: true,
                next_dep_min: 548,
                p_platform_swap: 0.0,
                is_same_platform: false,
                is_same_island: false,
                hub_station_key: None,
            }],
            origin_cancel_fallbacks: Vec::new(),
            bottleneck_warnings: Vec::new(),
            is_canceled: false,
            canceled_reason: None,
            metrics: McMetrics::default(),
            score: 0.0,
            internal_leg_dists: vec![dist_zero.clone(), dist_zero.clone()],
            internal_leg_meta: vec![
                crate::meat::InternalLegMeta {
                    trip_idx: 0,
                    board_leg: 0,
                    alight_leg: 1,
                    dep_forecast: None,
                    arr_sigma_min: None,
                    recoverable_dwell_min: 0.0,
                    live_arr_is_non_specific_prop: false,
                    live_dep_is_non_specific_prop: false,
                },
                crate::meat::InternalLegMeta {
                    trip_idx: 1,
                    board_leg: 0,
                    alight_leg: 1,
                    dep_forecast: None,
                    arr_sigma_min: None,
                    recoverable_dwell_min: 0.0,
                    live_arr_is_non_specific_prop: false,
                    live_dep_is_non_specific_prop: false,
                },
            ],
            internal_dur_samples: Vec::new(),
        };

        let mut stop_profiles = vec![vec![Vec::new(); 3]; 2];
        stop_profiles[0][1].push(ProfileEntry {
            dep_min: 580,
            sched_arr: 650,
            expected_arr: 650.0,
            entropic_arr: 650.0,
            sota_prob: 1.0,
            trip_idx: 2,
            board_leg: 0,
            alight_leg: 1,
            rem_rounds: 0,
        });
        let alight_profiles = vec![vec![Vec::new(); 3]; 2];
        let live_dep_entries = vec![vec![Vec::new(); 3]; 2];
        let alight_live_entries = vec![vec![Vec::new(); 3]; 2];

        // 1. Baseline without RTRP -> deterministic on-time (~610 arrival)
        let (m_base, _, bs_base) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, None, &[],
        );
        assert!((m_base.expected_arr_min - 610.0).abs() < 0.5);
        assert_eq!(bs_base.hub_catch_probs[0], 1.0);

        // 2. RTRP with 50% on-time / 50% +18m delay on T1 arrival & T2 departure
        let mut pmf_bimodal = [0.0f64; RTRP_NUM_BINS];
        pmf_bimodal[0] = 0.50;
        pmf_bimodal[9] = 0.50; // [15.5, 20.5] -> center 18m
        let pmf_q16 = quantize_pmf_q16(&pmf_bimodal);

        let mut l_pos = [0.0f64; RTRP_RANK_R];
        l_pos[0] = 0.90;
        let mut l_neg = [0.0f64; RTRP_RANK_R];
        l_neg[0] = -0.90;

        let make_ev = |stop_seq: u16, flags: u16, l: &[f64; RTRP_RANK_R]| RtrpEventRecord {
            stop_seq,
            flags,
            p_cancel: 0.0,
            pmf_q16,
            factor_loadings_q8: quantize_loadings_q8(l),
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };

        let bytes_pos = RtrpSnapshot::encode(
            1000,
            2000,
            &[
                ("fv:T1", &[make_ev(1, FLAG_ARRIVAL, &l_pos)]),
                ("fv:T2", &[make_ev(0, FLAG_DEPARTURE, &l_pos)]),
            ],
        )
        .unwrap();
        let snap_pos = RtrpSnapshot::from_bytes(&bytes_pos).unwrap();

        let bytes_neg = RtrpSnapshot::encode(
            1000,
            2000,
            &[
                ("fv:T1", &[make_ev(1, FLAG_ARRIVAL, &l_pos)]),
                ("fv:T2", &[make_ev(0, FLAG_DEPARTURE, &l_neg)]),
            ],
        )
        .unwrap();
        let snap_neg = RtrpSnapshot::from_bytes(&bytes_neg).unwrap();

        let mut itin_announced_dep = itin.clone();
        itin_announced_dep.legs[1].live_dep_delay_min = Some(9);

        let (m_pos, _, bs_pos) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_announced_dep, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_pos), &[],
        );
        let (m_pos2, _, _) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_announced_dep, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_pos), &[],
        );
        // Deterministic reproducibility across repeated runs
        assert_eq!(m_pos.expected_arr_min, m_pos2.expected_arr_min);

        let (_, _, bs_neg) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_announced_dep, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_neg), &[],
        );
        // Positively coupled T1 & T2 delays preserve catch probability vs negatively coupled!
        assert!(
            bs_pos.hub_catch_probs[0] > bs_neg.hub_catch_probs[0] + 0.15,
            "expected positive copula catch ({}) >> negative copula catch ({})",
            bs_pos.hub_catch_probs[0],
            bs_neg.hub_catch_probs[0]
        );

        // 3. `?sim=` override precedence over RTRP:
        //    (a) `?sim=fv:T1:cancel` forces 100% origin cancel despite RTRP p_cancel=0.0
        let (_, _, bs_sim_can) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_pos), &[SimOverride { trip_id: "fv:T1".into(), delay_min: 0, canceled: true }],
        );
        assert_eq!(bs_sim_can.origin_cancel_prob, 1.0);

        //    (b) `?sim=fv:T1:45` overrides RTRP's 50% on-time PMF and forces missed transfer onto T3 (~650)
        let (m_sim_del, _, bs_sim_del) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_pos), &[SimOverride { trip_id: "fv:T1".into(), delay_min: 45, canceled: false }],
        );
        assert!(bs_sim_del.hub_catch_probs[0] < 0.05);
        assert!(m_sim_del.expected_arr_min > 645.0, "got {}", m_sim_del.expected_arr_min);

        // 4. Arrival-side RTRP cancellation / higher p_cancel on leg 1 must still trigger when rtrp_dep is also present!
        let mut pmf_ontime = [0.0f64; RTRP_NUM_BINS];
        pmf_ontime[0] = 1.0;
        let ev_t1_ok = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf_ontime),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let ev_t2_dep_ok = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_DEPARTURE,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf_ontime),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let ev_t2_arr_canceled = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL | crate::rtrp::FLAG_CANCELED,
            p_cancel: 1.0,
            pmf_q16: quantize_pmf_q16(&pmf_ontime),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes_arr_can = RtrpSnapshot::encode(
            1000,
            2000,
            &[
                ("fv:T1", &[ev_t1_ok]),
                ("fv:T2", &[ev_t2_dep_ok, ev_t2_arr_canceled]),
            ],
        )
        .unwrap();
        let snap_arr_can = RtrpSnapshot::from_bytes(&bytes_arr_can).unwrap();
        let (m_arr_can, _, bs_arr_can) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_arr_can), &[],
        );
        assert_eq!(bs_arr_can.hub_catch_probs[0], 0.0, "arr FLAG_CANCELED on leg 1 must force fallback");
        assert!(m_arr_can.expected_arr_min > 645.0, "got {}", m_arr_can.expected_arr_min);

        // 5. Fix 1: Unannounced outgoing rtrp_dep slip is capped at <= 2.5m when live_dep_delay_min == Some(0)
        //    S3 +7m (arr 540+7=547) -> ICE 42 (dep 548, 8m gap, 7m walk -> needs ICE 42 >= 554 to catch!).
        //    RTRP predicts +18m on ICE 42 departure, but DB says live_dep_delay_min = Some(0) -> capped at 2.5m -> < 25% catch!
        let mut pmf_inc_7 = [0.0f64; RTRP_NUM_BINS];
        pmf_inc_7[6] = 1.0; // [6.5, 8.5] -> ~7.5m
        let mut pmf_dep_18 = [0.0f64; RTRP_NUM_BINS];
        pmf_dep_18[9] = 1.0; // [15.5, 20.5] -> ~18m
        let ev_s3_7 = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL | crate::rtrp::FLAG_HAS_D_OBS,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf_inc_7),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 7,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let ev_ice42_18 = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_DEPARTURE,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf_dep_18),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes_slip = RtrpSnapshot::encode(
            1000,
            2000,
            &[
                ("fv:T1", &[ev_s3_7.clone()]),
                ("fv:T2", &[ev_ice42_18.clone()]),
            ],
        )
        .unwrap();
        let snap_slip = RtrpSnapshot::from_bytes(&bytes_slip).unwrap();

        let mut itin_unann = itin.clone();
        itin_unann.legs[0].live_delay_min = Some(7);
        itin_unann.legs[1].live_dep_delay_min = Some(0);
        itin_unann.transfer_nodes[0].min_transfer_min = 7;
        itin_unann.transfer_nodes[0].default_walk_min = 7;
        itin_unann.transfer_nodes[0].floor_walk_min = 6;
        itin_unann.internal_leg_dists[0] = model.residual_around_observed(7, 1.5, 0.0);

        let (_, _, bs_unann) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_unann, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_slip), &[],
        );
        assert!(
            bs_unann.hub_catch_probs[0] < 0.25,
            "unannounced rtrp_dep slip must be capped at 2.5m (got catch_prob={})",
            bs_unann.hub_catch_probs[0]
        );

        // When DB announces live_dep_delay_min == Some(15), full uncapped rtrp_dep (+18m) is preserved -> catch!
        let mut itin_ann15 = itin_unann.clone();
        itin_ann15.legs[1].live_dep_delay_min = Some(15);
        let (_, _, bs_ann15) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_ann15, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_slip), &[],
        );
        assert!(
            bs_ann15.hub_catch_probs[0] > 0.75,
            "announced live_dep_delay_min=15 must preserve uncapped rtrp_dep catch (got {})",
            bs_ann15.hub_catch_probs[0]
        );

        // 6. Fix 2: Stale RTRP snapshot (age > 900s) and contradictory RTRP event are rejected inside rescore_itinerary_with_rtrp
        let stale_ts = chrono::Utc::now().timestamp() - (crate::realtime::RTRP_MAX_AGE_SECS + 120);
        let bytes_stale = RtrpSnapshot::encode(
            stale_ts,
            stale_ts + 7200,
            &[("fv:T1", &[ev_s3_7]), ("fv:T2", &[ev_ice42_18])],
        )
        .unwrap();
        let snap_stale = RtrpSnapshot::from_bytes(&bytes_stale).unwrap();
        let (m_stale, _, bs_stale) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_stale), &[],
        );
        assert!(
            (m_stale.expected_arr_min - m_base.expected_arr_min).abs() < 0.5 && bs_stale.hub_catch_probs[0] == 1.0,
            "stale RTRP snapshot must be rejected and fall back to base DelayModel (got arr={} catch={})",
            m_stale.expected_arr_min,
            bs_stale.hub_catch_probs[0]
        );

        // Contradictory RTRP event: RTRP has d_obs=12m (+18m PMF) on T1 while live_delay_min=Some(0) -> rejected!
        let mut pmf_18 = [0.0f64; RTRP_NUM_BINS];
        pmf_18[9] = 1.0;
        let ev_t1_contra = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL | crate::rtrp::FLAG_HAS_D_OBS,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf_18),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 12,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes_contra = RtrpSnapshot::encode(1000, 2000, &[("fv:T1", &[ev_t1_contra])]).unwrap();
        let snap_contra = RtrpSnapshot::from_bytes(&bytes_contra).unwrap();
        let mut itin_live0 = itin.clone();
        itin_live0.legs[0].live_delay_min = Some(0);
        let (_, _, bs_contra) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_live0, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, Some(&snap_contra), &[],
        );
        assert_eq!(
            bs_contra.hub_catch_probs[0], 1.0,
            "contradictory RTRP event (d_obs=12 vs live=0) must be rejected"
        );
    }

    #[test]
    fn test_rank2_systemanschluss_hold_and_crowding_mixture() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dist_zero = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let mut pmf_8m = [0.0f32; NUM_BINS];
        pmf_8m[5] = 1.0; // center ~8.5m
        let dist_8m = DelayDist { pmf: pmf_8m, p_cancel: 0.0 };

        let mut policies = HashMap::new();
        policies.insert(
            "RV|tier1|non_system_daytime".to_string(),
            crate::gtfs::HoldPolicyEntry {
                max_hold_min: 0.0,
                p_le2: 0.0,
                p_2_5: 0.0,
                p_5_8: 0.0,
                p_8_10: 0.0,
                label: None,
            },
        );
        policies.insert(
            "RV|tier1|90_179m".to_string(),
            crate::gtfs::HoldPolicyEntry {
                max_hold_min: 10.0,
                p_le2: 0.90,
                p_2_5: 0.85,
                p_5_8: 0.70,
                p_8_10: 0.50,
                label: Some("Tier-1 Systemanschluss".to_string()),
            },
        );
        let mut tier1_keys = std::collections::HashSet::new();
        tier1_keys.insert("stop b".to_string());
        let hold_cfg = crate::gtfs::SystemanschlussHoldsConfig {
            late_night_start_min: 1320,
            late_night_end_min: 300,
            non_system_max_gap_min: 45,
            tier1_station_keys: tier1_keys,
            policies,
        };

        let mut st_b = make_station(1, "B", "Stop B");
        st_b.station_key = Some("stop b".to_string());

        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("A".to_string(), 0);
        gtfs_id_to_station.insert("B".to_string(), 1);
        gtfs_id_to_station.insert("C".to_string(), 2);

        let t1 = Trip {
            idx: 0, internal_id: "fv:T1".into(), raw_trip_id: "T1".into(), feed: "fv",
            route_short: "ICE 1".into(), train_cat: "ICE".into(), line_clean: "ICE1".into(),
            is_long_distance: true, service_day_offset: 0,
            stop_indices: vec![0, 1], stop_coords: vec![(50.0, 8.0); 2],
            stop_child_ids: vec!["A".into(), "B".into()],
            arr_mins: vec![480, 540], dep_mins: vec![480, 540],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_8m.clone()],
        };
        let t_rv = Trip {
            idx: 1, internal_id: "rv:R2".into(), raw_trip_id: "R2".into(), feed: "rv",
            route_short: "RE 2".into(), train_cat: "RE".into(), line_clean: "RE2".into(),
            is_long_distance: false, service_day_offset: 0,
            stop_indices: vec![1, 2], stop_coords: vec![(50.0, 8.0); 2],
            stop_child_ids: vec!["B".into(), "C".into()],
            arr_mins: vec![546, 610], dep_mins: vec![546, 610],
            next_corridor_dep_gap_mins: vec![120, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };
        let t_fb_fv = Trip {
            idx: 2, internal_id: "fv:FB".into(), raw_trip_id: "FB".into(), feed: "fv",
            route_short: "ICE 9".into(), train_cat: "ICE".into(), line_clean: "ICE9".into(),
            is_long_distance: true, service_day_offset: 0,
            stop_indices: vec![1, 2], stop_coords: vec![(50.0, 8.0); 2],
            stop_child_ids: vec!["B".into(), "C".into()],
            arr_mins: vec![575, 635], dep_mins: vec![575, 635],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };

        let mut tt = DayTimetable {
            date_str: "2026-12-14".into(),
            is_weekend: false,
            stations: vec![make_station(0, "A", "Stop A"), st_b, make_station(2, "C", "Stop C")],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 3],
            gtfs_id_to_station,
            trips: vec![t1, t_rv, t_fb_fv],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: hold_cfg,
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let params = QueryParams {
            origin_idx: 0, dest_idx: 2, origin_nodes: vec![0], dest_nodes: vec![2],
            origin_label: None, dest_label: None, max_transfers: 2, mode: TicketMode::Flex,
            deadline_min: None, risk_profile: RiskProfile::Balanced, theta: 0.025,
            miss_penalty_min: 10.0, walk_offset_min: 0, walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(), min_dep_min: 0, max_dep_min: 1439,
        };
        let mk_leg = |tid: &str, ld: bool, d: i32, a: i32| LegInfo {
            trip_id: tid.into(), raw_trip_id: tid.into(), route_short: tid.into(),
            train_cat: if ld { "ICE".into() } else { "RE".into() }, is_long_distance: ld,
            from_id: "A".into(), from_name: "A".into(), to_id: "B".into(), to_name: "B".into(),
            terminus_name: "B".into(), intermediate_stops_count: 0, total_stops: 2, dep_track: None, arr_track: None,
            dep_min: d, arr_min: a, live_delay_min: None, live_dep_delay_min: None,
            live_dep_sigma_min: None, live_upstream_delay_min: None, live_upstream_station: None,
            is_ml_forecast: false, is_telemetry_missing: false, live_canceled: false, is_delayed_earlier_catch: false,
            expected_dep_delay_min: 0.0, expected_arr_delay_min: 0.0, p_delay_gt5: 0.0, p_delay_gt15: 0.0, p_cancel: 0.0,
            arr_delay_pmf: vec![1.0], to_bottleneck_added_delay: 0.0, to_station_rho: 0.15,
            is_bottleneck_hub: false,
        };
        let mut itin_sys = ResilientItinerary {
            id: "sys".into(), dep_min: 480, scheduled_arr_min: 610,
            scheduled_duration_min: 130, scheduled_wait_min: 6, has_delayed_earlier_catch: false,
            effective_dep_min: 480, effective_arr_min: 610, effective_duration_min: 130,
            effective_wait_min: 6, transfers: 1,
            legs: vec![mk_leg("fv:T1", true, 480, 540), mk_leg("rv:R2", false, 546, 610)],
            transfer_nodes: vec![TransferNode {
                station_id: "B".into(), station_name: "Stop B".into(),
                from_station_id: "B".into(), from_station_name: "Stop B".into(),
                to_station_id: "B".into(), to_station_name: "Stop B".into(),
                from_zone: None, to_zone: None, hub_name: "Stop B".into(), override_key: "b".into(),
                scheduled_buffer_min: 6, effective_buffer_min: 6, min_transfer_min: 5,
                default_walk_min: 5, floor_walk_min: 3, walk_min_bound: 4.0, walk_max_bound: 7.0,
                is_user_override: false, is_cross_zone: false, is_delayed_earlier_catch: false,
                recovery_miss_prob: 0.0, walk_note: None, max_catch_delay_min: 1, catch_prob: 0.0,
                platform_match_kind: None, platform_walk_label: None,
                hold_policy_label: Some("Tier-1 Systemanschluss".into()), likely_hold_max_min: Some(10),
                is_tier1_systemanschluss: true, fallbacks: Vec::new(),
                alight_stop_idx: 1, board_stop_idx: 1, alight_coord: (50.0, 8.0), board_coord: (50.0, 8.0),
                alight_child_id: "B".into(), board_child_id: "B".into(),
                next_corridor_dep_gap_min: 120, next_is_long_distance: false, next_dep_min: 546,
                p_platform_swap: 0.0, is_same_platform: false, is_same_island: false,
                hub_station_key: Some("stop b".into()),
            }],
            origin_cancel_fallbacks: Vec::new(), bottleneck_warnings: Vec::new(),
            is_canceled: false, canceled_reason: None,
            metrics: McMetrics::default(), score: 0.0,
            internal_leg_dists: vec![dist_8m.clone(), dist_zero.clone()],
            internal_leg_meta: vec![
                crate::meat::InternalLegMeta {
                    trip_idx: 0, board_leg: 0, alight_leg: 1, dep_forecast: None, arr_sigma_min: None, recoverable_dwell_min: 0.0, live_arr_is_non_specific_prop: false, live_dep_is_non_specific_prop: false,
                },
                crate::meat::InternalLegMeta {
                    trip_idx: 1, board_leg: 0, alight_leg: 1, dep_forecast: None, arr_sigma_min: None, recoverable_dwell_min: 0.0, live_arr_is_non_specific_prop: false, live_dep_is_non_specific_prop: false,
                },
            ],
            internal_dur_samples: Vec::new(),
        };
        let mut stop_profiles = vec![vec![Vec::new(); 3]; 2];
        stop_profiles[0][1].push(ProfileEntry {
            dep_min: 575, sched_arr: 635, expected_arr: 635.0, entropic_arr: 635.0,
            sota_prob: 1.0, trip_idx: 2, board_leg: 0, alight_leg: 1, rem_rounds: 0,
        });
        let alight_profiles: Vec<Vec<Vec<AlightEntry>>> = vec![vec![Vec::new(); 3]; 2];
        let live_dep_entries: Vec<Vec<Vec<LiveDepEntry>>> = Vec::new();
        let alight_live_entries: Vec<Vec<Vec<AlightLiveEntry>>> = Vec::new();

        let (_, _, bs_sys) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_sys, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, None, &[],
        );
        assert!(
            bs_sys.hub_catch_probs[0] > 0.15,
            "Tier-1 90-179m hold should rescue significant +8m arrivals vs 0% non-system, got {}",
            bs_sys.hub_catch_probs[0]
        );

        itin_sys.transfer_nodes[0].next_corridor_dep_gap_min = 15;
        let (_, _, bs_nonsys) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_sys, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, None, &[],
        );
        assert!(bs_nonsys.hub_catch_probs[0] < 0.01, "Non-system daytime must have 0% hold, got {}", bs_nonsys.hub_catch_probs[0]);

        // Test Rank 2 crowding spillover: missed canceled FV next leg -> FV fallback 29m later (+5..10m p=0.25 tail)
        let mut itin_crowd = itin_sys.clone();
        itin_crowd.legs[1] = mk_leg("fv:T2", true, 546, 610);
        itin_crowd.legs[1].live_canceled = true;
        itin_crowd.internal_leg_dists[0] = dist_zero.clone();
        let (m_crowd, _, _) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin_crowd, &stop_profiles, &alight_profiles, &live_dep_entries, &alight_live_entries,
            &params, None, &[],
        );
        assert!(
            m_crowd.expected_arr_min > 635.5,
            "crowding spillover mixture should push expected arrival > 635.5 (got {})",
            m_crowd.expected_arr_min
        );
    }

    #[test]
    fn test_rank4_same_platform_and_swap() {
        let (w_min, w_mode, w_max) = walk_triangular_params_with_platform(
            2, 2, false, WalkPace::Normal, true, (50.0, 8.0), (50.0, 8.0), true, true,
        );
        assert!(w_min <= 1.51 && w_mode <= 2.1 && w_max <= 3.5);

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dist_zero = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };
        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("A".into(), 0);
        gtfs_id_to_station.insert("B".into(), 1);
        gtfs_id_to_station.insert("C".into(), 2);
        let t1 = Trip {
            idx: 0, internal_id: "fv:T1".into(), raw_trip_id: "T1".into(), feed: "fv",
            route_short: "ICE 1".into(), train_cat: "ICE".into(), line_clean: "ICE1".into(),
            is_long_distance: true, service_day_offset: 0,
            stop_indices: vec![0, 1], stop_coords: vec![(50.0, 8.0); 2],
            stop_child_ids: vec!["A".into(), "B_pl1".into()],
            arr_mins: vec![480, 540], dep_mins: vec![480, 540],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };
        let t2 = Trip {
            idx: 1, internal_id: "fv:T2".into(), raw_trip_id: "T2".into(), feed: "fv",
            route_short: "ICE 2".into(), train_cat: "ICE".into(), line_clean: "ICE2".into(),
            is_long_distance: true, service_day_offset: 0,
            stop_indices: vec![1, 2], stop_coords: vec![(50.0, 8.0); 2],
            stop_child_ids: vec!["B_pl1".into(), "C".into()],
            arr_mins: vec![544, 610], dep_mins: vec![544, 610],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };
        let mut tt = DayTimetable {
            date_str: "2026-12-14".into(), is_weekend: false,
            stations: vec![make_station(0, "A", "A"), make_station(1, "B", "B"), make_station(2, "C", "C")],
            hubs: Vec::new(), footpaths: vec![Vec::new(); 3], gtfs_id_to_station,
            trips: vec![t1, t2], raw_trip_to_indices: HashMap::new(), connections: Vec::new(),
            static_fwd_all: Vec::new(), static_bwd_all: Vec::new(), static_fwd_reg: Vec::new(), static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();
        let params = QueryParams {
            origin_idx: 0, dest_idx: 2, origin_nodes: vec![0], dest_nodes: vec![2],
            origin_label: None, dest_label: None, max_transfers: 2, mode: TicketMode::Flex,
            deadline_min: None, risk_profile: RiskProfile::Balanced, theta: 0.025,
            miss_penalty_min: 10.0, walk_offset_min: 0, walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(), min_dep_min: 0, max_dep_min: 1439,
        };
        let mk_leg = |tid: &str, d: i32, a: i32| LegInfo {
            trip_id: tid.into(), raw_trip_id: tid.into(), route_short: tid.into(),
            train_cat: "ICE".into(), is_long_distance: true,
            from_id: "A".into(), from_name: "A".into(), to_id: "B".into(), to_name: "B".into(),
            terminus_name: "B".into(), intermediate_stops_count: 0, total_stops: 2, dep_track: None, arr_track: None,
            dep_min: d, arr_min: a, live_delay_min: None, live_dep_delay_min: None,
            live_dep_sigma_min: None, live_upstream_delay_min: None, live_upstream_station: None,
            is_ml_forecast: false, is_telemetry_missing: false, live_canceled: false, is_delayed_earlier_catch: false,
            expected_dep_delay_min: 0.0, expected_arr_delay_min: 0.0, p_delay_gt5: 0.0, p_delay_gt15: 0.0, p_cancel: 0.0,
            arr_delay_pmf: vec![1.0], to_bottleneck_added_delay: 0.0, to_station_rho: 0.15,
            is_bottleneck_hub: false,
        };
        let mut itin = ResilientItinerary {
            id: "sp".into(), dep_min: 480, scheduled_arr_min: 610,
            scheduled_duration_min: 130, scheduled_wait_min: 4, has_delayed_earlier_catch: false,
            effective_dep_min: 480, effective_arr_min: 610, effective_duration_min: 130,
            effective_wait_min: 4, transfers: 1,
            legs: vec![mk_leg("fv:T1", 480, 540), mk_leg("fv:T2", 544, 610)],
            transfer_nodes: vec![TransferNode {
                station_id: "B".into(), station_name: "B".into(),
                from_station_id: "B".into(), from_station_name: "B".into(),
                to_station_id: "B".into(), to_station_name: "B".into(),
                from_zone: None, to_zone: None, hub_name: "B".into(), override_key: "b".into(),
                scheduled_buffer_min: 4, effective_buffer_min: 4, min_transfer_min: 2,
                default_walk_min: 2, floor_walk_min: 2, walk_min_bound: 1.5, walk_max_bound: 3.0,
                is_user_override: false, is_cross_zone: false, is_delayed_earlier_catch: false,
                recovery_miss_prob: 0.0, walk_note: None, max_catch_delay_min: 2, catch_prob: 1.0,
                platform_match_kind: Some("same_platform".into()), platform_walk_label: Some("Same platform".into()),
                hold_policy_label: None, likely_hold_max_min: None, is_tier1_systemanschluss: false,
                fallbacks: Vec::new(), alight_stop_idx: 1, board_stop_idx: 1,
                alight_coord: (50.0, 8.0), board_coord: (50.0, 8.0),
                alight_child_id: "B_pl1".into(), board_child_id: "B_pl1".into(),
                next_corridor_dep_gap_min: 0, next_is_long_distance: true, next_dep_min: 544,
                p_platform_swap: 0.0, is_same_platform: true, is_same_island: true,
                hub_station_key: None,
            }],
            origin_cancel_fallbacks: Vec::new(), bottleneck_warnings: Vec::new(),
            is_canceled: false, canceled_reason: None,
            metrics: McMetrics::default(), score: 0.0,
            internal_leg_dists: vec![dist_zero.clone(), dist_zero.clone()],
            internal_leg_meta: vec![
                crate::meat::InternalLegMeta { trip_idx: 0, board_leg: 0, alight_leg: 1, dep_forecast: None, arr_sigma_min: None, recoverable_dwell_min: 0.0, live_arr_is_non_specific_prop: false, live_dep_is_non_specific_prop: false },
                crate::meat::InternalLegMeta { trip_idx: 1, board_leg: 0, alight_leg: 1, dep_forecast: None, arr_sigma_min: None, recoverable_dwell_min: 0.0, live_arr_is_non_specific_prop: false, live_dep_is_non_specific_prop: false },
            ],
            internal_dur_samples: Vec::new(),
        };
        let sp = vec![vec![Vec::new(); 3]; 2];
        let ap: Vec<Vec<Vec<AlightEntry>>> = vec![vec![Vec::new(); 3]; 2];
        let (_, _, bs0) = rescore_itinerary_with_rtrp(&tt, &model, &itin, &sp, &ap, &[], &[], &params, None, &[]);
        assert!(bs0.hub_catch_probs[0] > 0.95, "same platform 4m buf should catch");

        itin.transfer_nodes[0].p_platform_swap = 1.0;
        let (_, _, bs_swap) = rescore_itinerary_with_rtrp(&tt, &model, &itin, &sp, &ap, &[], &[], &params, None, &[]);
        assert!(bs_swap.hub_catch_probs[0] < 0.05, "forced +3m platform swap must break 4m buf, got {}", bs_swap.hub_catch_probs[0]);

        itin.transfer_nodes[0].is_user_override = true;
        let (_, _, bs_ov) = rescore_itinerary_with_rtrp(&tt, &model, &itin, &sp, &ap, &[], &[], &params, None, &[]);
        assert!(bs_ov.hub_catch_probs[0] > 0.90, "user walk override must bypass p_platform_swap tail");

        // Intra-hub hop must yield next_corridor_dep_gap_mins = 0 (not u16::MAX)
        let mut st_b2 = make_station(1, "B", "Stop B");
        st_b2.hub_id = 0;
        let mut tt_hub = DayTimetable {
            date_str: "2026-12-14".into(),
            is_weekend: false,
            stations: vec![make_station(0, "A", "Stop A"), st_b2, make_station(2, "C", "Stop C")],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 3],
            gtfs_id_to_station: HashMap::new(),
            trips: vec![Trip {
                idx: 0, internal_id: "rv:INTRA".into(), raw_trip_id: "INTRA".into(), feed: "rv",
                route_short: "S 1".into(), train_cat: "S".into(), line_clean: "S1".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 1, 2], stop_coords: vec![(50.0, 8.0); 3],
                stop_child_ids: vec!["A".into(), "B".into(), "C".into()],
                arr_mins: vec![480, 485, 500], dep_mins: vec![480, 485, 500],
                next_corridor_dep_gap_mins: Vec::new(),
                dists: vec![dist_zero.clone(); 3],
            }],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt_hub.build_corridor_dep_gaps();
        assert_eq!(tt_hub.trips[0].next_corridor_dep_gap_mins[0], 0);
    }

    #[test]
    fn test_montecarlo_student_t_regime_alpha_and_rtrp_v2_moln() {
        use crate::rtrp::{
            encode_copula_nu_flag, quantize_loadings_q8, quantize_pmf_q16, RegimePairAlpha,
            RtrpEventRecord, RtrpMolnRecord, RtrpSnapshot, RtrpV2EventInput, FLAG_ARRIVAL,
            FLAG_DEPARTURE, RTRP_D_OBS_MISSING, RTRP_NUM_BINS,
        };

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dist_zero = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let tt = DayTimetable {
            date_str: "2026-12-14".into(),
            is_weekend: false,
            stations: vec![
                make_station(0, "A", "Stop A"),
                make_station(1, "B", "Stop B"),
                make_station(2, "C", "Stop C"),
            ],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 3],
            gtfs_id_to_station: HashMap::from([("A".into(), 0), ("B".into(), 1), ("C".into(), 2)]),
            trips: vec![
                Trip {
                    idx: 0, internal_id: "fv:F1".into(), raw_trip_id: "F1".into(), feed: "fv",
                    route_short: "ICE 10".into(), train_cat: "ICE".into(), line_clean: "ICE10".into(),
                    is_long_distance: true, service_day_offset: 0,
                    stop_indices: vec![0, 1], stop_coords: vec![(50.0, 8.0); 2],
                    stop_child_ids: vec!["A".into(), "B".into()],
                    arr_mins: vec![500, 600], dep_mins: vec![500, 600],
                    next_corridor_dep_gap_mins: vec![60; 2],
                    dists: vec![dist_zero.clone(); 2],
                },
                Trip {
                    idx: 1, internal_id: "rv:R2".into(), raw_trip_id: "R2".into(), feed: "rv",
                    route_short: "RE 2".into(), train_cat: "RE".into(), line_clean: "RE2".into(),
                    is_long_distance: false, service_day_offset: 0,
                    stop_indices: vec![1, 2], stop_coords: vec![(50.1, 8.0); 2],
                    stop_child_ids: vec!["B".into(), "C".into()],
                    arr_mins: vec![608, 650], dep_mins: vec![608, 650],
                    next_corridor_dep_gap_mins: vec![60; 2],
                    dists: vec![dist_zero.clone(); 2],
                },
            ],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };

        let itin = ResilientItinerary {
            id: "test-t-copula".into(),
            dep_min: 500, scheduled_arr_min: 650, scheduled_duration_min: 150, scheduled_wait_min: 5,
            has_delayed_earlier_catch: false,
            effective_dep_min: 500, effective_arr_min: 650, effective_duration_min: 150, effective_wait_min: 5,
            transfers: 1,
            legs: vec![
                LegInfo {
                    trip_id: "fv:F1".into(), raw_trip_id: "F1".into(), route_short: "ICE 10".into(),
                    train_cat: "ICE".into(), is_long_distance: true,
                    from_id: "A".into(), from_name: "Stop A".into(),
                    to_id: "B".into(), to_name: "Stop B".into(),
                    terminus_name: "Stop B".into(), intermediate_stops_count: 0, total_stops: 2, dep_track: None, arr_track: None,
                    dep_min: 500, arr_min: 600, live_delay_min: None, live_dep_delay_min: None,
                    live_dep_sigma_min: None, live_upstream_delay_min: None, live_upstream_station: None,
                    is_ml_forecast: true, is_telemetry_missing: false, live_canceled: false, is_delayed_earlier_catch: false,
                    expected_dep_delay_min: 0.0, expected_arr_delay_min: 0.0, p_delay_gt5: 0.0, p_delay_gt15: 0.0, p_cancel: 0.0,
                    arr_delay_pmf: vec![1.0], to_bottleneck_added_delay: 0.0, to_station_rho: 0.1,
                    is_bottleneck_hub: false,
                },
                LegInfo {
                    trip_id: "rv:R2".into(), raw_trip_id: "R2".into(), route_short: "RE 2".into(),
                    train_cat: "RE".into(), is_long_distance: false,
                    from_id: "B".into(), from_name: "Stop B".into(),
                    to_id: "C".into(), to_name: "Stop C".into(),
                    terminus_name: "Stop C".into(), intermediate_stops_count: 0, total_stops: 2, dep_track: None, arr_track: None,
                    dep_min: 608, arr_min: 650, live_delay_min: None, live_dep_delay_min: Some(9),
                    live_dep_sigma_min: None, live_upstream_delay_min: None, live_upstream_station: None,
                    is_ml_forecast: true, is_telemetry_missing: false, live_canceled: false, is_delayed_earlier_catch: false,
                    expected_dep_delay_min: 0.0, expected_arr_delay_min: 0.0, p_delay_gt5: 0.0, p_delay_gt15: 0.0, p_cancel: 0.0,
                    arr_delay_pmf: vec![1.0], to_bottleneck_added_delay: 0.0, to_station_rho: 0.1,
                    is_bottleneck_hub: false,
                },
            ],
            transfer_nodes: vec![TransferNode {
                station_id: "B".into(), station_name: "Stop B".into(),
                from_station_id: "B".into(), from_station_name: "Stop B".into(),
                to_station_id: "B".into(), to_station_name: "Stop B".into(),
                from_zone: None, to_zone: None, hub_name: "Stop B".into(), override_key: "b".into(),
                scheduled_buffer_min: 8, effective_buffer_min: 17, min_transfer_min: 5,
                default_walk_min: 5, floor_walk_min: 3, walk_min_bound: 3.0, walk_max_bound: 6.0,
                is_user_override: true, is_cross_zone: false, is_delayed_earlier_catch: false,
                recovery_miss_prob: 0.0, walk_note: None, max_catch_delay_min: 5, catch_prob: 1.0,
                platform_match_kind: None, platform_walk_label: None,
                hold_policy_label: None, likely_hold_max_min: None, is_tier1_systemanschluss: false,
                fallbacks: Vec::new(), alight_stop_idx: 1, board_stop_idx: 1,
                alight_coord: (50.1, 8.0), board_coord: (50.1, 8.0),
                alight_child_id: "B".into(), board_child_id: "B".into(),
                next_corridor_dep_gap_min: 60, next_is_long_distance: false, next_dep_min: 608,
                p_platform_swap: 0.0, is_same_platform: false, is_same_island: false,
                hub_station_key: None,
            }],
            origin_cancel_fallbacks: Vec::new(), bottleneck_warnings: Vec::new(),
            is_canceled: false, canceled_reason: None,
            metrics: McMetrics::default(), score: 0.0,
            internal_leg_dists: vec![dist_zero.clone(), dist_zero.clone()],
            internal_leg_meta: vec![
                crate::meat::InternalLegMeta { trip_idx: 0, board_leg: 0, alight_leg: 1, recoverable_dwell_min: 0.0, arr_sigma_min: None, dep_forecast: None, live_arr_is_non_specific_prop: false, live_dep_is_non_specific_prop: false },
                crate::meat::InternalLegMeta { trip_idx: 1, board_leg: 0, alight_leg: 1, recoverable_dwell_min: 0.0, arr_sigma_min: None, dep_forecast: None, live_arr_is_non_specific_prop: false, live_dep_is_non_specific_prop: false },
            ],
            internal_dur_samples: Vec::new(),
        };
        let params = QueryParams {
            origin_idx: 0, dest_idx: 2, origin_nodes: vec![0], dest_nodes: vec![2],
            origin_label: None, dest_label: None, max_transfers: 2, mode: TicketMode::Flex,
            deadline_min: None, risk_profile: RiskProfile::Balanced, theta: 0.025,
            miss_penalty_min: 10.0, walk_offset_min: 0, walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(), min_dep_min: 0, max_dep_min: 1439,
        };
        let sp = vec![vec![Vec::new(); 3]; 2];
        let ap: Vec<Vec<Vec<AlightEntry>>> = vec![vec![Vec::new(); 3]; 2];

        let mut pmf_bimod = [0.0f64; RTRP_NUM_BINS];
        pmf_bimod[0] = 0.50;
        pmf_bimod[9] = 0.50; // ~18m
        let pmf_q16 = quantize_pmf_q16(&pmf_bimod);
        let mut l_pos = [0.0f64; RTRP_RANK_R];
        l_pos[0] = 0.90;
        let l_q8 = quantize_loadings_q8(&l_pos);
        let make_ev = |stop_seq: u16, flags: u16| RtrpEventRecord {
            stop_seq, flags, p_cancel: 0.0, pmf_q16, factor_loadings_q8: l_q8,
            d_obs_min: RTRP_D_OBS_MISSING, overtake_wait_lb_min: 0, umlauf_wait_lb_min: 0,
        };

        // 1. Gaussian parity (nu=0) vs RegimePairAlpha (FV->RV = 0.1 reduces positive correlation -> lower catch!)
        let b_g = RtrpSnapshot::encode_with_flags(
            1000, 2000, 0,
            &[("fv:F1", &[make_ev(1, FLAG_ARRIVAL)]), ("rv:R2", &[make_ev(0, FLAG_DEPARTURE), make_ev(1, FLAG_ARRIVAL)])],
        ).unwrap();
        let snap_g = RtrpSnapshot::from_bytes(&b_g).unwrap();
        let (_, _, bs_alpha1) = rescore_itinerary_with_rtrp_and_copula(
            &tt, &model, &itin, &sp, &ap, &[], &[], &params, Some(&snap_g), None, &[], RegimePairAlpha::default(),
        );
        let alpha_low_fv_rv = RegimePairAlpha { fv_rv: 0.10, ..RegimePairAlpha::default() };
        let (_, _, bs_alpha_low) = rescore_itinerary_with_rtrp_and_copula(
            &tt, &model, &itin, &sp, &ap, &[], &[], &params, Some(&snap_g), None, &[], alpha_low_fv_rv,
        );
        assert!(
            bs_alpha1.hub_catch_probs[0] > bs_alpha_low.hub_catch_probs[0] + 0.10,
            "FV->RV alpha=0.10 should reduce coupled catch ({} vs {})",
            bs_alpha1.hub_catch_probs[0], bs_alpha_low.hub_catch_probs[0]
        );

        // 2. Student-t_4 copula snapshot works end-to-end in Monte Carlo & amplifies extreme joint tail
        let mut pmf_tail = [0.0f64; RTRP_NUM_BINS];
        pmf_tail[0] = 0.80;
        pmf_tail[14] = 0.20; // 68m tail
        let pmf_tail_q16 = quantize_pmf_q16(&pmf_tail);
        let mut l_mod = [0.0f64; RTRP_RANK_R];
        l_mod[0] = 0.45;
        let ev_t = |stop_seq: u16, flags: u16| RtrpEventRecord {
            stop_seq, flags, p_cancel: 0.0, pmf_q16: pmf_tail_q16, factor_loadings_q8: quantize_loadings_q8(&l_mod),
            d_obs_min: RTRP_D_OBS_MISSING, overtake_wait_lb_min: 0, umlauf_wait_lb_min: 0,
        };
        let b_t4 = RtrpSnapshot::encode_with_flags(
            1000, 2000, encode_copula_nu_flag(4),
            &[("fv:F1", &[ev_t(1, FLAG_ARRIVAL)]), ("rv:R2", &[ev_t(0, FLAG_DEPARTURE), ev_t(1, FLAG_ARRIVAL)])],
        ).unwrap();
        let snap_t4 = RtrpSnapshot::from_bytes(&b_t4).unwrap();
        let (m_t4, _, _) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin, &sp, &ap, &[], &[], &params, Some(&snap_t4), &[],
        );
        assert!(m_t4.expected_arr_min.is_finite() && m_t4.p90_arr_min >= 650.0);

        // 3. RTRP v2 continuous Hurdle-MoLN snapshot runs cleanly through Monte Carlo
        let moln = RtrpMolnRecord {
            p_ontime: 0.40,
            weights: [0.7, 0.3, 0.0, 0.0],
            mu: [1.5, 3.0, 0.0, 0.0],
            sigma: [0.4, 0.5, 0.5, 0.5],
        };
        let make_v2 = |stop_seq: u16, flags: u16| RtrpV2EventInput {
            stop_seq, flags, p_cancel: 0.0, moln: moln.clone(), factor_loadings_q8: l_q8,
            d_obs_min: RTRP_D_OBS_MISSING, overtake_wait_lb_min: 0, umlauf_wait_lb_min: 0,
        };
        let b_v2 = RtrpSnapshot::encode_v2_with_flags(
            1000, 2000, encode_copula_nu_flag(5),
            &[("fv:F1", &[make_v2(1, FLAG_ARRIVAL)]), ("rv:R2", &[make_v2(0, FLAG_DEPARTURE), make_v2(1, FLAG_ARRIVAL)])],
        ).unwrap();
        let snap_v2 = RtrpSnapshot::from_bytes(&b_v2).unwrap();
        let (m_v2, durs_v2, _) = rescore_itinerary_with_rtrp(
            &tt, &model, &itin, &sp, &ap, &[], &[], &params, Some(&snap_v2), &[],
        );
        assert!(m_v2.expected_arr_min > 650.0 && durs_v2.len() == MC_TRIALS);
    }
}
