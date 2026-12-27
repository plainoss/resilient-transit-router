//! Swappable forecast snapshot (the third inner `Arc` of the serving world).
//!
//! A [`ForecastSnapshot`] wraps any [`ForecastSource`] (champion `.rtrm` v2
//! adapters from `rtr-ml`, in-memory sources for replay/tests, or the explicit
//! [`NoForecastSource`]) with a monotonically increasing generation id. It
//! implements [`ForecastSource`] itself so it can be passed straight into
//! `rtr_routing::route_query` without any adapter.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use rtr_core::{EpochSec, JourneyUidV2};
use rtr_routing::{
    CandidateItinerary, DELAY_BIN_BOUNDS_MIN, ForecastSnapshotMeta, ForecastSource, NUM_DELAY_BINS,
    NoForecastSource, StopEventForecast,
};
use rtr_timetable::{RtOverlay, StopTime, Timetable, TripIdx};

const LIVE_ANCHOR_MIN_DELAY_MIN: f64 = 10.0;
const LIVE_ANCHOR_RECOVERY_FRAC: f64 = 0.20;
const LIVE_ANCHOR_MAX_RECOVERY_MIN: f64 = 15.0;

fn normalize_pmf15(pmf: &mut [f32; NUM_DELAY_BINS]) {
    let mut sum = 0.0f64;
    for bin in pmf.iter_mut() {
        let v = f64::from(*bin);
        if v.is_finite() && v > 0.0 {
            sum += v;
        } else {
            *bin = 0.0;
        }
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for bin in pmf.iter_mut() {
            *bin = (f64::from(*bin) * inv) as f32;
        }
    } else if let Some(first) = pmf.first_mut() {
        *first = 1.0;
    }
}

fn tail_probs_from_pmf15(pmf: &[f32; NUM_DELAY_BINS]) -> (f64, f64) {
    let mut p_gt5 = 0.0f64;
    let mut p_gt15 = 0.0f64;
    for (&p, &(lo, _)) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()) {
        let pf = if p.is_finite() {
            f64::from(p).max(0.0)
        } else {
            0.0
        };
        if lo >= 5.0 {
            p_gt5 += pf;
        }
        if lo >= 15.0 {
            p_gt15 += pf;
        }
    }
    let gt5 = p_gt5.clamp(0.0, 1.0);
    let gt15 = p_gt15.clamp(0.0, gt5);
    (gt5, gt15)
}

fn pmf15_mean(pmf: &[f32; NUM_DELAY_BINS]) -> f64 {
    let mut total = 0.0f64;
    let mut acc = 0.0f64;
    for (idx, (&p, &(lo, hi))) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate() {
        let pf = if p.is_finite() {
            f64::from(p).max(0.0)
        } else {
            0.0
        };
        let mid = if idx == 0 { 0.0 } else { 0.5 * (lo + hi) };
        acc += pf * mid;
        total += pf;
    }
    if total > 0.0 { acc / total } else { 0.0 }
}

fn pmf15_quantile(pmf: &[f32; NUM_DELAY_BINS], q: f64) -> f64 {
    let qc = q.clamp(0.0, 1.0);
    let mut total = 0.0f64;
    for &p in pmf.iter() {
        if p.is_finite() && p > 0.0 {
            total += f64::from(p);
        }
    }
    if total <= 0.0 {
        return 0.0;
    }
    let target = qc * total;
    let mut prev_cdf = 0.0f64;
    for (idx, (&p, &(lo, hi))) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate() {
        let pf = if p.is_finite() {
            f64::from(p).max(0.0)
        } else {
            0.0
        };
        let cdf = prev_cdf + pf;
        if target <= cdf || idx == NUM_DELAY_BINS - 1 {
            if idx == 0 {
                return 0.0;
            }
            let frac = if pf > 1e-12 {
                ((target - prev_cdf) / pf).clamp(0.0, 1.0)
            } else {
                0.5
            };
            return (lo + frac * (hi - lo)).max(0.0);
        }
        prev_cdf = cdf;
    }
    0.0
}

fn pmf15_cvar90(pmf: &[f32; NUM_DELAY_BINS]) -> f64 {
    [0.91, 0.93, 0.95, 0.97, 0.99]
        .iter()
        .map(|&q| pmf15_quantile(pmf, q))
        .sum::<f64>()
        / 5.0
}

/// Read-time consistency guard between a served `RtOverlay` (including
/// OpenBoards delays that stay isolated from `ml_overlay` under
/// `RTR_OPENBOARDS_ALLOW_ML_FEATURES=false`, plus between-tick `gtfs.de` jumps)
/// and an attached ML forecast.
///
/// Strictly read-only: never modifies `ml_overlay`, `rt_history`, WAL, Bronze,
/// or calibration. Returns `None` unless `live_delay_min >= 10m` AND
/// `fc.expected_delay_min` drops below the physical recovery floor
/// `floor_min = max(0, d_obs - min(15m, 0.20 * run_min))`, leaving healthy
/// forecasts and mild legitimate recovery untouched.
pub(crate) fn anchor_forecast_to_live_delay(
    fc: &StopEventForecast,
    live_delay_min: Option<f64>,
    anchor_run_min: f64,
    is_canceled: bool,
) -> Option<StopEventForecast> {
    if is_canceled {
        return None;
    }
    let d_obs = live_delay_min.filter(|v| v.is_finite())?;
    if d_obs < LIVE_ANCHOR_MIN_DELAY_MIN {
        return None;
    }
    let run_min = if anchor_run_min.is_finite() {
        anchor_run_min.max(0.0)
    } else {
        0.0
    };
    let max_recovery = (LIVE_ANCHOR_RECOVERY_FRAC * run_min).min(LIVE_ANCHOR_MAX_RECOVERY_MIN);
    let floor_min = (d_obs - max_recovery).max(0.0);
    let bin0_hi = DELAY_BIN_BOUNDS_MIN.first().map_or(0.5, |&(_, hi)| hi);
    if floor_min <= bin0_hi {
        return None;
    }
    // Preserve healthy forecasts and legitimate mild recovery (never churn or overshoot).
    if fc.expected_delay_min.is_finite() && fc.expected_delay_min >= floor_min {
        return None;
    }
    let floor_bin = DELAY_BIN_BOUNDS_MIN
        .iter()
        .position(|&(_, hi)| hi > floor_min)
        .unwrap_or(NUM_DELAY_BINS - 1);
    let raw_pmf_mean = pmf15_mean(&fc.pmf15);
    let mut anchored = fc.pmf15;
    let mut moved = 0.0f64;
    for slot in anchored.iter_mut().take(floor_bin) {
        let v = f64::from(*slot);
        if v.is_finite() && v > 0.0 {
            moved += v;
        }
        *slot = 0.0;
    }
    if moved > 0.0 {
        if let Some(dst) = anchored.get_mut(floor_bin) {
            let cur = if dst.is_finite() {
                f64::from(*dst).max(0.0)
            } else {
                0.0
            };
            *dst = (cur + moved) as f32;
        }
        normalize_pmf15(&mut anchored);
    }
    let (p_gt5, p_gt15) = tail_probs_from_pmf15(&anchored);
    let anchored_mean = pmf15_mean(&anchored);
    let expected = if raw_pmf_mean < d_obs {
        anchored_mean.clamp(floor_min, d_obs)
    } else {
        anchored_mean.max(floor_min)
    };
    let p50 = pmf15_quantile(&anchored, 0.50).max(floor_min);
    let p80 = pmf15_quantile(&anchored, 0.80).max(p50);
    let p90 = pmf15_quantile(&anchored, 0.90).max(p80);
    let p95 = pmf15_quantile(&anchored, 0.95).max(p90);
    let cvar90 = pmf15_cvar90(&anchored).max(p95);
    Some(StopEventForecast::from_factor_vec_with_stats(
        fc.p_cancel,
        p_gt5,
        p_gt15,
        expected,
        p50,
        p80,
        p90,
        p95,
        cvar90,
        anchored,
        fc.moln,
        fc.factor_vec,
    ))
}

/// Resolves `(live_delay_min, anchor_run_min)` for a single non-canceled stop
/// given an optional direct observation at that stop and the most recent
/// upstream observation. A direct observation always yields `run_min = 0.0` so
/// live delays measured right at the stop never decay downward.
#[inline]
pub fn resolve_live_anchor_step(
    stop_times: &[StopTime],
    target_arr_sec: i64,
    direct_d: Option<f64>,
    last_live_delay: Option<f64>,
    last_live_pos: Option<usize>,
) -> Option<(f64, f64)> {
    if let Some(d_obs) = direct_d {
        return Some((d_obs, 0.0));
    }
    let d_obs = last_live_delay?;
    let first_dep_sec = stop_times.first().map_or(target_arr_sec, |s| s.dep.get());
    let run_min = match last_live_pos.and_then(|p| stop_times.get(p)) {
        Some(p_st) => ((target_arr_sec - p_st.dep.get()).max(0) as f64) / 60.0,
        None => ((target_arr_sec - first_dep_sec).max(0) as f64) / 60.0,
    };
    Some((d_obs, run_min))
}

/// Picks the canonical live delay for a trip stop at index `pos`.
/// At the trip origin (`pos == 0`), prefer departure delay so spurious upstream
/// arrival delays on the first stop do not poison `live_delay_min` or anchoring.
pub(crate) fn stop_live_delay_min(
    pos: usize,
    live_arr_delay_min: Option<f64>,
    live_dep_delay_min: Option<f64>,
) -> Option<f64> {
    if pos == 0 {
        live_dep_delay_min.or(live_arr_delay_min)
    } else {
        live_arr_delay_min.or(live_dep_delay_min)
    }
}

/// Computes `(live_delay_min, anchor_run_min)` causally at `target_pos` on the
/// served overlay, resetting upstream state across skipped/canceled stops.
pub(crate) fn compute_live_anchor_run_min(
    tt: &Timetable,
    overlay: &RtOverlay,
    tidx: TripIdx,
    target_pos: usize,
) -> Option<(f64, f64)> {
    let stop_times = tt.stop_times_of_trip(tidx);
    let target_st = stop_times.get(target_pos)?;
    if overlay.is_unavailable(tidx, target_pos) {
        return None;
    }
    let mut last_live_delay: Option<f64> = None;
    let mut last_live_pos: Option<usize> = None;
    for pos in 0..target_pos {
        if overlay.is_unavailable(tidx, pos) {
            last_live_delay = None;
            last_live_pos = None;
            continue;
        }
        let d = stop_live_delay_min(
            pos,
            overlay
                .arr_delay_sec(tidx, pos)
                .map(|s| f64::from(s) / 60.0),
            overlay
                .dep_delay_sec(tidx, pos)
                .map(|s| f64::from(s) / 60.0),
        );
        if let Some(dm) = d {
            last_live_delay = Some(dm);
            last_live_pos = Some(pos);
        }
    }
    let direct_d = stop_live_delay_min(
        target_pos,
        overlay
            .arr_delay_sec(tidx, target_pos)
            .map(|s| f64::from(s) / 60.0),
        overlay
            .dep_delay_sec(tidx, target_pos)
            .map(|s| f64::from(s) / 60.0),
    );
    resolve_live_anchor_step(
        stop_times,
        target_st.arr.get(),
        direct_d,
        last_live_delay,
        last_live_pos,
    )
}

/// Per-query read-only [`ForecastSource`] wrapper holding live-anchored
/// overrides strictly for candidate stops whose stale forecast contradicted
/// the served `RtOverlay`.
pub(crate) struct AnchoredForecastSource<'a> {
    base: &'a dyn ForecastSource,
    overrides: HashMap<(JourneyUidV2, u32), StopEventForecast>,
}

impl<'a> AnchoredForecastSource<'a> {
    pub(crate) fn from_overrides(
        base: &'a dyn ForecastSource,
        overrides: HashMap<(JourneyUidV2, u32), StopEventForecast>,
    ) -> Self {
        Self { base, overrides }
    }

    pub(crate) fn into_overrides(self) -> HashMap<(JourneyUidV2, u32), StopEventForecast> {
        self.overrides
    }
}

impl ForecastSource for AnchoredForecastSource<'_> {
    fn meta(&self) -> ForecastSnapshotMeta {
        self.base.meta()
    }

    fn event_forecast(
        &self,
        journey_uid: &JourneyUidV2,
        stop_seq: u32,
    ) -> Option<&StopEventForecast> {
        if let Some(fc) = self.overrides.get(&(journey_uid.clone(), stop_seq)) {
            return Some(fc);
        }
        self.base.event_forecast(journey_uid, stop_seq)
    }

    fn trip_events(
        &self,
        _journey_uid: &JourneyUidV2,
    ) -> Option<Option<&[(u32, StopEventForecast)]>> {
        // Force per-event lookup so anchored overrides are always consulted.
        None
    }
}

/// Builds a lightweight per-query [`AnchoredForecastSource`] over `cands` if
/// any candidate leg carries a stale ML forecast contradicting the served
/// overlay. Returns `None` (zero allocation on the hot path) otherwise.
pub(crate) fn build_anchored_forecast<'a>(
    tt: &Timetable,
    overlay: &RtOverlay,
    cands: &[CandidateItinerary],
    base: &'a dyn ForecastSource,
) -> Option<AnchoredForecastSource<'a>> {
    let mut seen: HashSet<(JourneyUidV2, u32)> = HashSet::new();
    let mut overrides: HashMap<(JourneyUidV2, u32), StopEventForecast> = HashMap::new();
    for cand in cands {
        for leg in &cand.legs {
            if leg.rt_state.is_unavailable() {
                continue;
            }
            let uid = leg.run_key.journey_uid();
            let tidx = TripIdx(leg.trip_idx);
            let stop_times = tt.stop_times_of_trip(tidx);
            for seq in [leg.board_seq, leg.alight_seq] {
                let key = (uid.clone(), seq);
                if !seen.insert(key.clone()) {
                    continue;
                }
                let Some(fc) = base.event_forecast(uid, seq) else {
                    continue;
                };
                let Some(target_pos) = stop_times.iter().position(|st| st.seq == seq) else {
                    continue;
                };
                let Some((d_obs, run_min)) =
                    compute_live_anchor_run_min(tt, overlay, tidx, target_pos)
                else {
                    continue;
                };
                if let Some(anchored) =
                    anchor_forecast_to_live_delay(fc, Some(d_obs), run_min, false)
                {
                    overrides.insert(key, anchored);
                }
            }
        }
    }
    if overrides.is_empty() {
        None
    } else {
        Some(AnchoredForecastSource::from_overrides(base, overrides))
    }
}

/// Bounded per-timetable cache of on-demand schedule-only ML forecasts for
/// future trips outside the live inference window. Invalidates automatically
/// whenever the champion `bundle_sha256` or `tt_epoch` changes.
pub const MAX_FUTURE_CACHE_EVENTS: usize = 120_000;

#[derive(Debug, Default)]
pub struct FutureForecastCache {
    bundle_sha256: Option<String>,
    tt_epoch: u64,
    entries: HashMap<(JourneyUidV2, u32), StopEventForecast>,
}

impl FutureForecastCache {
    pub fn lookup(
        &self,
        bundle_sha256: Option<&str>,
        tt_epoch: u64,
        key: &(JourneyUidV2, u32),
    ) -> Option<StopEventForecast> {
        if self.tt_epoch != tt_epoch || self.bundle_sha256.as_deref() != bundle_sha256 {
            return None;
        }
        self.entries.get(key).cloned()
    }

    pub fn insert_batch(
        &mut self,
        bundle_sha256: Option<&str>,
        tt_epoch: u64,
        batch: HashMap<(JourneyUidV2, u32), StopEventForecast>,
    ) {
        if self.tt_epoch != tt_epoch || self.bundle_sha256.as_deref() != bundle_sha256 {
            self.entries.clear();
            self.tt_epoch = tt_epoch;
            self.bundle_sha256 = bundle_sha256.map(str::to_string);
        }
        if batch.len() > MAX_FUTURE_CACHE_EVENTS {
            return;
        }
        if self.entries.len().saturating_add(batch.len()) > MAX_FUTURE_CACHE_EVENTS {
            self.entries.clear();
        }
        self.entries.extend(batch);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// One immutable forecast generation.
pub struct ForecastSnapshot {
    /// Generation id stamped into `ReplayManifest` + audit events.
    pub generation: u64,
    /// Wall-clock second at which this snapshot was installed.
    pub loaded_at: EpochSec,
    /// Human label (`"none"`, `"champion"`, `"challenger"`, ...). Never a path.
    pub label: String,
    source: Arc<dyn ForecastSource>,
}

impl ForecastSnapshot {
    pub fn new(
        generation: u64,
        loaded_at: EpochSec,
        label: impl Into<String>,
        source: Arc<dyn ForecastSource>,
    ) -> Self {
        Self {
            generation,
            loaded_at,
            label: label.into(),
            source,
        }
    }

    /// Explicit "no forecast" snapshot (`ForecastAvailability::Missing`).
    pub fn none(generation: u64, loaded_at: EpochSec) -> Self {
        Self::new(generation, loaded_at, "none", Arc::new(NoForecastSource))
    }

    pub fn source(&self) -> &dyn ForecastSource {
        &*self.source
    }
}

impl fmt::Debug for ForecastSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForecastSnapshot")
            .field("generation", &self.generation)
            .field("loaded_at", &self.loaded_at)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl ForecastSource for ForecastSnapshot {
    fn meta(&self) -> ForecastSnapshotMeta {
        self.source.meta()
    }

    fn event_forecast(
        &self,
        journey_uid: &JourneyUidV2,
        stop_seq: u32,
    ) -> Option<&StopEventForecast> {
        self.source.event_forecast(journey_uid, stop_seq)
    }

    #[inline]
    fn trip_events(
        &self,
        journey_uid: &JourneyUidV2,
    ) -> Option<Option<&[(u32, StopEventForecast)]>> {
        self.source.trip_events(journey_uid)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use rtr_core::{
        ClusterEpoch, FeedId, LevelTag, OpenLicense, RealtimeState, RouteId, SchedEpoch, StopId,
        TripId, TzId,
    };
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopEventRt, StopTime, TimetableBuilder,
        TransferPolicy, TripRt,
    };

    #[test]
    fn direct_live_delay_at_target_pos_uses_zero_run_min() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("f").unwrap(),
                OpenLicense::CcBy4,
                None,
                "11".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let s0 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("s0").unwrap(),
                name: "A".into(),
                lat: 49.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("s1").unwrap(),
                name: "B".into(),
                lat: 49.1,
                lon: 8.1,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("s2").unwrap(),
                name: "C".into(),
                lat: 49.2,
                lon: 8.2,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("l").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE1".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let base = 1_798_100_000_i64;
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t0").unwrap(),
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(base),
                        dep: SchedEpoch::from_utc(base),
                        seq: 0,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(base + 900),
                        dep: SchedEpoch::from_utc(base + 960),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(base + 1860),
                        dep: SchedEpoch::from_utc(base + 1860),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let tidx = tt.trip_idx(&TripId::new("t0").unwrap(), d).unwrap();
        let mut ov = RtOverlay::empty();
        ov.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Delayed(600),
                stop_events: vec![
                    StopEventRt::from_delays(Some(300), Some(300)),
                    StopEventRt::from_delays(Some(600), Some(600)),
                    StopEventRt::NO_DATA,
                ],
                ..TripRt::NO_DATA
            },
        );
        // Direct observation at stop 1 must report run_min = 0.0 (no decay from stop 0).
        assert_eq!(
            compute_live_anchor_run_min(&tt, &ov, tidx, 1),
            Some((10.0, 0.0))
        );
        // Downstream stop 2 without direct observation decays by elapsed 15m from stop 1.
        assert_eq!(
            compute_live_anchor_run_min(&tt, &ov, tidx, 2),
            Some((10.0, 15.0))
        );
        // Spurious arrival delay at trip origin (pos == 0) must not override dep_delay.
        ov.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Delayed(0),
                stop_events: vec![
                    StopEventRt::from_delays(Some(1260), Some(0)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                ..TripRt::NO_DATA
            },
        );
        assert_eq!(
            compute_live_anchor_run_min(&tt, &ov, tidx, 0),
            Some((0.0, 0.0))
        );
        assert_eq!(
            compute_live_anchor_run_min(&tt, &ov, tidx, 1),
            Some((0.0, 15.0))
        );
    }
}
