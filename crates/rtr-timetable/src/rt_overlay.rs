//! Realtime overlay kept strictly separate from the immutable [`Timetable`].
//!
//! # Invariants
//!
//! - Realtime updates **never** overwrite scheduled [`SchedEpoch`] values in
//!   the timetable (`ECE 20 @ 10:20 +2m` regression). Effective realtime
//!   timestamps are always computed on demand as [`RtEpoch`] via
//!   `sched.apply_delay_sec(delay_sec)`.
//! - Footpaths **never** inherit realtime delays or states.
//! - Unknown trips or stop events default explicitly to [`RealtimeState::NoData`].
//! - Each trip keeps a dense [`TripIdx`] entry in a flat table indexed by
//!   `TripIdx` (`u32`) for O(1) RAPTOR lookups with zero hash lookups on the
//!   hot path.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use chrono::NaiveDate;
use rtr_core::{
    COMMERCIAL_GATED_TAG, EpochSec, FeedId, RealtimeState, Result as CoreResult, RtEpoch, RtrError,
    SchedEpoch, StopId, TripId,
};
use serde::{Deserialize, Serialize};

use crate::idx::{FeedIdx, StopIdx, TripIdx};
use crate::model::{Line, StopTime};
use crate::timetable::Timetable;

/// Minimum neighbor delay (seconds) required on adjacent reference(s)
/// to treat a near-zero interior stop delay as bogus upstream telemetry (`+15 min`).
pub const INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC: i32 = 900;

/// Maximum delay (seconds) of an interior stop considered a bogus near-zero dip (`+5 min`).
pub const INTERIOR_DIP_MAX_CURR_DELAY_SEC: i32 = 300;

/// Minimum sudden drop (seconds) on a single half-event (`arr_delay_sec` or
/// `dep_delay_sec`) relative to **both** immediate adjacent references to be
/// treated as a bogus half-event dip (`15 min`).
pub const INTERIOR_DIP_HALF_MIN_DROP_SEC: i32 = 900;

/// Maximum scheduled dwell (seconds) at an interior stop eligible for full-stop
/// near-zero dip interpolation (`5 min`). Longer dwells (reversals, coupling,
/// recovery buffers) are left untouched for full-stop dips; single-half dips
/// still trigger when physically implausible relative to `dwell_sec`.
pub const INTERIOR_DIP_MAX_SCHED_DWELL_SEC: i64 = 300;

/// Minimum delay (seconds) on both the opposite half-event and nearest active
/// neighbor required to repair an exact-zero (`== 0`) interior single-half dip
/// on a short dwell (`<= 5 min`, `8 min`).
pub const INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC: i32 = 480;

/// Conservatively repairs bogus interior near-zero dips (and single-half dips)
/// emitted by upstream feeds or formed by cross-feed merging between strongly
/// delayed immediate neighbors.
///
/// Leaves 1-stop trips, origin stops, and unavailable/`NoData` target stops
/// untouched. At the final terminus stop (`n - 1`) with `sched_dep <= sched_arr`
/// (no onward departure), clears a bogus `dep_delay_sec` that diverges from
/// `arr_delay_sec` by `>= 15 min` (e.g. return-trip delay leaking onto Basel SBB).
/// Full-stop interior dips use the nearest prior/next observed delays (scanning
/// across `NoData` stops, stopping immediately at any `Skipped`/`Cancelled` stop
/// so partial-cancellation restart stops are preserved) on scheduled dwell
/// `<= 5 min`, catching both near-zero dips (`<= 5 min`) and sharp single-stop
/// downward spikes where every present delay half drops by `>= 15 min` below
/// both neighbors (e.g. S-Bahn 20 min headway bleed `+35m -> +15/+14m -> +34m`).
/// Single-half arrival/departure dips use the same `nearest_prev`/`nearest_next`
/// references. On longer dwells (`> 5 min`), single-half dips trigger only
/// when the intra-stop gap greatly exceeds `dwell_sec` (arrival dip:
/// `dep - arr >= dwell_sec + 15 min`; departure dip: `arr - dep > dwell_sec`,
/// i.e. impossible `rt_dep < rt_arr`).
pub fn suppress_bogus_interior_dips(
    stop_events: &mut [StopEventRt],
    sched_stops: &[StopTime],
) -> u64 {
    let n = stop_events.len();
    if n < 2 || sched_stops.len() < n {
        return 0;
    }
    // Zero-allocation fast path: skip allocating snapshots/neighbor tables
    // for on-time / small-delay trips with a clean terminus.
    let last_needs = stop_events
        .get(n - 1)
        .zip(sched_stops.get(n - 1))
        .is_some_and(|(ev, sc)| {
            !ev.is_unavailable()
                && ev.state != RealtimeState::NoData
                && sc.dep.get() <= sc.arr.get()
                && matches!(
                    (ev.arr_delay_sec, ev.dep_delay_sec),
                    (Some(a), Some(d))
                        if (i64::from(d) - i64::from(a)).abs()
                            >= i64::from(INTERIOR_DIP_HALF_MIN_DROP_SEC)
                )
        });
    let interior_may_need = n >= 3
        && stop_events.iter().any(|ev| {
            !ev.is_unavailable()
                && ev.state != RealtimeState::NoData
                && (ev
                    .arr_delay_sec
                    .is_some_and(|d| d >= INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC)
                    || ev
                        .dep_delay_sec
                        .is_some_and(|d| d >= INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC))
        });
    if !last_needs && !interior_may_need {
        return 0;
    }
    // Read neighbors from an immutable snapshot so repairing stop `i` cannot
    // cascade into stop `i + 1`.
    let snap = stop_events.to_vec();
    // Precompute nearest prior/next observed delays skipping `NoData` stops
    // (and resetting at unavailable `Skipped`/`Cancelled` boundaries).
    let mut nearest_prev: Vec<Option<i32>> = Vec::with_capacity(n);
    let mut prev_obs: Option<i32> = None;
    for &ev in &snap {
        nearest_prev.push(prev_obs);
        if ev.is_unavailable() {
            prev_obs = None;
        } else if ev.state != RealtimeState::NoData
            && let Some(d) = ev.dep_delay_sec.or(ev.arr_delay_sec)
        {
            prev_obs = Some(d);
        }
    }
    let mut nearest_next: Vec<Option<i32>> = vec![None; n];
    let mut next_obs: Option<i32> = None;
    for (idx, &ev) in snap.iter().enumerate().rev() {
        if let Some(slot) = nearest_next.get_mut(idx) {
            *slot = next_obs;
        }
        if ev.is_unavailable() {
            next_obs = None;
        } else if ev.state != RealtimeState::NoData
            && let Some(d) = ev.arr_delay_sec.or(ev.dep_delay_sec)
        {
            next_obs = Some(d);
        }
    }
    let mut suppressed = 0u64;

    for pos in 1..(n - 1) {
        let (Some(&curr), Some(sched)) = (snap.get(pos), sched_stops.get(pos)) else {
            continue;
        };
        if curr.is_unavailable() || curr.state == RealtimeState::NoData {
            continue;
        }
        let dwell_sec = sched.dep.get().saturating_sub(sched.arr.get()).max(0);
        let is_short_dwell = dwell_sec <= INTERIOR_DIP_MAX_SCHED_DWELL_SEC;
        let prev_obs_d = nearest_prev.get(pos).copied().flatten();
        let next_obs_d = nearest_next.get(pos).copied().flatten();

        let Some(slot) = stop_events.get_mut(pos) else {
            continue;
        };

        // Case A: full-stop near-zero dip or sharp single-stop downward spike
        // (e.g. +44m -> 0/0m -> +44m, S11 +20m -> None -> 0/+1m -> +19m, or
        // S1 +36m -> +16/+15m -> +35m headway bleed) at short dwells.
        let curr_rep = curr.dep_delay_sec.or(curr.arr_delay_sec);
        let all_curr_low = curr_rep.is_some()
            && curr
                .arr_delay_sec
                .is_none_or(|d| d <= INTERIOR_DIP_MAX_CURR_DELAY_SEC)
            && curr
                .dep_delay_sec
                .is_none_or(|d| d <= INTERIOR_DIP_MAX_CURR_DELAY_SEC);
        if is_short_dwell
            && curr_rep.is_some()
            && let (Some(pd), Some(nd)) = (prev_obs_d, next_obs_d)
            && pd >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
            && nd >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
        {
            let all_curr_sharp_drop = curr.arr_delay_sec.is_none_or(|d| {
                pd.saturating_sub(d) >= INTERIOR_DIP_HALF_MIN_DROP_SEC
                    && nd.saturating_sub(d) >= INTERIOR_DIP_HALF_MIN_DROP_SEC
            }) && curr.dep_delay_sec.is_none_or(|d| {
                pd.saturating_sub(d) >= INTERIOR_DIP_HALF_MIN_DROP_SEC
                    && nd.saturating_sub(d) >= INTERIOR_DIP_HALF_MIN_DROP_SEC
            });
            if all_curr_low || all_curr_sharp_drop {
                let interp = ((i64::from(pd) + i64::from(nd)) / 2) as i32;
                let arr_d = curr.arr_delay_sec.map(|_| interp);
                let dep_d = curr.dep_delay_sec.map(|_| interp);
                let mut repaired = StopEventRt::from_delays(arr_d, dep_d);
                repaired.track_changed = curr.track_changed;
                repaired.uncertainty_sec = None;
                *slot = repaired;
                suppressed = suppressed.saturating_add(1);
                continue;
            }
        }

        // Case B: single-half bogus dip where either arrival or departure drops
        // by >= 15 min relative to BOTH adjacent references (e.g. prev_dep=+89m,
        // curr_arr=+12m, curr_dep=+89m). On longer dwells (> 5 min), require
        // the intra-stop gap to clearly exceed scheduled dwell so planned
        // dwell recovery is never clobbered.
        let mut arr_d = curr.arr_delay_sec;
        let mut dep_d = curr.dep_delay_sec;
        let mut changed = false;

        if let (Some(a), Some(d)) = (curr.arr_delay_sec, curr.dep_delay_sec) {
            let min_arr_gap = if is_short_dwell {
                i64::from(INTERIOR_DIP_HALF_MIN_DROP_SEC)
            } else {
                dwell_sec.saturating_add(i64::from(INTERIOR_DIP_HALF_MIN_DROP_SEC))
            };
            let arr_gap_sec = i64::from(d).saturating_sub(i64::from(a));
            let dep_gap_sec = i64::from(a).saturating_sub(i64::from(d));
            let dep_exceeds_dwell = is_short_dwell || dep_gap_sec > dwell_sec;

            let zero_arr_dip = is_short_dwell
                && a == 0
                && d >= INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC
                && prev_obs_d.is_some_and(|pd| pd >= INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC);
            let zero_dep_dip = is_short_dwell
                && d == 0
                && a >= INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC
                && next_obs_d.is_some_and(|nd| nd >= INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC);

            if let Some(pd) = prev_obs_d
                && ((pd >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
                    && d >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
                    && pd.saturating_sub(a) >= INTERIOR_DIP_HALF_MIN_DROP_SEC
                    && arr_gap_sec >= min_arr_gap)
                    || zero_arr_dip)
            {
                arr_d = Some(((i64::from(pd) + i64::from(d)) / 2) as i32);
                changed = true;
            } else if let Some(nd) = next_obs_d
                && ((a >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
                    && nd >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
                    && dep_gap_sec >= i64::from(INTERIOR_DIP_HALF_MIN_DROP_SEC)
                    && nd.saturating_sub(d) >= INTERIOR_DIP_HALF_MIN_DROP_SEC
                    && dep_exceeds_dwell)
                    || zero_dep_dip)
            {
                dep_d = Some(((i64::from(a) + i64::from(nd)) / 2) as i32);
                changed = true;
            }
        }

        if changed {
            let mut repaired = StopEventRt::from_delays(arr_d, dep_d);
            repaired.track_changed = curr.track_changed;
            repaired.uncertainty_sec = None;
            *slot = repaired;
            suppressed = suppressed.saturating_add(1);
        }
    }

    // Final terminus stop (`n - 1`): when scheduled dwell is <= 0 (no onward
    // departure on this trip) and both arrival and departure delays are present
    // with |dep - arr| >= 15 min (e.g. return-trip dep delay leaking onto
    // Basel SBB: ICE 12 `15a6v` arr=+1m/dep=+20m, NJ `9mwd` arr=0m/dep=+17m),
    // clear the bogus `dep_delay_sec` so arrival truth drives state and UI.
    if let (Some(last_slot), Some(last_sched)) =
        (stop_events.get_mut(n - 1), sched_stops.get(n - 1))
        && !last_slot.is_unavailable()
        && last_slot.state != RealtimeState::NoData
        && last_sched.dep.get() <= last_sched.arr.get()
        && let (Some(a), Some(d)) = (last_slot.arr_delay_sec, last_slot.dep_delay_sec)
        && (i64::from(d) - i64::from(a)).abs() >= i64::from(INTERIOR_DIP_HALF_MIN_DROP_SEC)
    {
        let mut repaired = StopEventRt::from_delays(Some(a), None);
        repaired.track_changed = last_slot.track_changed;
        repaired.uncertainty_sec = None;
        *last_slot = repaired;
        suppressed = suppressed.saturating_add(1);
    }

    suppressed
}

/// Realtime delay/status for a single trip stop event (arrival + departure).
///
/// Scheduled epochs stay in [`Timetable`]; callers derive [`RtEpoch`] with
/// [`Self::rt_arr`] / [`Self::rt_dep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopEventRt {
    /// Arrival delay in seconds (`None` means no arrival report).
    pub arr_delay_sec: Option<i32>,
    /// Departure delay in seconds (`None` means no departure report).
    pub dep_delay_sec: Option<i32>,
    /// Explicit realtime state for this stop event.
    pub state: RealtimeState,
    /// Optional live platform/track override (e.g. from GTFS-RT / OpenBoards).
    pub track_changed: bool,
    /// Optional uncertainty reported by GTFS-RT (seconds).
    pub uncertainty_sec: Option<u32>,
}

impl Default for StopEventRt {
    fn default() -> Self {
        Self::NO_DATA
    }
}

impl StopEventRt {
    pub const NO_DATA: Self = Self {
        arr_delay_sec: None,
        dep_delay_sec: None,
        state: RealtimeState::NoData,
        track_changed: false,
        uncertainty_sec: None,
    };

    /// Constructs a `StopEventRt` deriving [`RealtimeState`] from delay signs
    /// unless an explicit override (e.g. `Cancelled`/`Skipped`/`TrackChanged`)
    /// is supplied.
    pub fn from_delays(arr_delay_sec: Option<i32>, dep_delay_sec: Option<i32>) -> Self {
        let rep = dep_delay_sec.or(arr_delay_sec);
        let state = match rep {
            Some(d) if d > 0 => RealtimeState::Delayed(d),
            Some(d) if d < 0 => RealtimeState::Early(d),
            Some(_) => RealtimeState::Scheduled,
            None => RealtimeState::NoData,
        };
        Self {
            arr_delay_sec,
            dep_delay_sec,
            state,
            track_changed: false,
            uncertainty_sec: None,
        }
    }

    /// Computes the realtime arrival epoch from the immutable scheduled epoch.
    /// Returns `None` if this stop event is skipped or cancelled.
    #[inline]
    pub fn rt_arr(self, sched: SchedEpoch) -> Option<RtEpoch> {
        if self.is_unavailable() {
            return None;
        }
        let delay = self.arr_delay_sec.or(self.dep_delay_sec)?;
        sched.apply_delay_sec(delay)
    }

    /// Computes the realtime departure epoch from the immutable scheduled epoch.
    /// Returns `None` if this stop event is skipped or cancelled.
    #[inline]
    pub fn rt_dep(self, sched: SchedEpoch) -> Option<RtEpoch> {
        if self.is_unavailable() {
            return None;
        }
        let delay = self.dep_delay_sec.or(self.arr_delay_sec)?;
        sched.apply_delay_sec(delay)
    }

    /// True if this stop event is unavailable for boarding or alighting.
    #[inline]
    pub const fn is_unavailable(self) -> bool {
        self.state.is_unavailable()
    }
}

/// Kind of realtime coupling / replacement relationship reported by live boards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RtCouplingKind {
    TravelsWith,
    ContinuationFor,
    ReplacementFor,
    ReplacedBy,
}

/// Realtime coupling or replacement hint attached to a trip stop position.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RtCouplingHint {
    pub kind: RtCouplingKind,
    pub at_pos: u32,
    pub partner_category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_number: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_line: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_dest_eva: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separation_eva: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_partner_trip: Option<TripIdx>,
}

/// Per-field source and license provenance for live overrides on [`TripRt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct OverrideProvenance {
    /// Source feed identifier (e.g. `"openboards"`, `"gtfs_rt"`, `"siri_et"`).
    pub source_id: String,
    /// License classification tag (e.g. `"commercial_gated"` or `"open"`).
    pub license_tag: String,
    /// Optional upstream event / fetch timestamp (UTC).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded_at: Option<EpochSec>,
}

/// Realtime status for one trip in the timetable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TripRt {
    /// Trip-level fallback delay in seconds (used when a stop has no explicit event).
    pub trip_delay_sec: Option<i32>,
    /// Trip-level realtime state (`Scheduled`, `Delayed`, `Early`, `NoData`,
    /// `Cancelled`, `Added`, `Duplicated`, `Skipped`, `TrackChanged`).
    pub state: RealtimeState,
    /// Per-stop events aligned with `Timetable::stop_times_of_trip(trip)`.
    /// Empty when only trip-level status exists.
    pub stop_events: Vec<StopEventRt>,
    /// Optional feed timestamp (UTC) when this trip update was generated.
    pub update_ts: Option<EpochSec>,
    /// Live track overrides keyed by stop position (`pos`).
    pub track_overrides: Vec<(u32, String)>,
    /// Directional departure track overrides keyed by stop position (`pos`),
    /// preventing Arrival events at shunting hubs from clobbering post-shunt Departure tracks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dep_track_overrides: Vec<(u32, String)>,
    /// Directional arrival track overrides keyed by stop position (`pos`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arr_track_overrides: Vec<(u32, String)>,
    /// Live quay IFOPT IDs keyed by stop position (`pos`), kept strictly
    /// separate from `track_overrides` so UI `Gl.` labels never leak raw IFOPTs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub platform_ifopt_overrides: Vec<(u32, String)>,
    /// Live coupling/replacement hints (`travelsWith`, `continuationFor`, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coupling_hints: Vec<RtCouplingHint>,
    /// Whether live vehicle sequence / coach consist is available upstream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vehicle_sequence_available: Option<bool>,
    /// Live long-distance numeric train number override (e.g. `"593"` from DB
    /// OpenBoards `journeyNumber` so `gtfs.de` `fv_free` line labels like
    /// `"ICE 11"` render as `"ICE 593"`). Never populated for regional lines
    /// (`RE`/`RB`/`S`/`MEX`) and never exported into ML or open archives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_number_override: Option<String>,
    /// Additional coupled/wing train numbers traveling together (e.g. `["ICE 1993"]`
    /// from DB OpenBoards `travelsWith`). Never exported into ML or open archives.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coupled_train_numbers: Vec<String>,
    /// Per-field source/license provenance for `train_number_override`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_number_provenance: Option<OverrideProvenance>,
    /// Per-stop source/license provenance for `track_overrides`, keyed by stop `pos`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub track_override_provenance: Vec<(u32, OverrideProvenance)>,
}

impl Default for TripRt {
    fn default() -> Self {
        Self::NO_DATA
    }
}

impl TripRt {
    pub const NO_DATA: Self = Self {
        trip_delay_sec: None,
        state: RealtimeState::NoData,
        stop_events: Vec::new(),
        update_ts: None,
        track_overrides: Vec::new(),
        dep_track_overrides: Vec::new(),
        arr_track_overrides: Vec::new(),
        platform_ifopt_overrides: Vec::new(),
        coupling_hints: Vec::new(),
        vehicle_sequence_available: None,
        train_number_override: None,
        coupled_train_numbers: Vec::new(),
        train_number_provenance: None,
        track_override_provenance: Vec::new(),
    };

    /// Returns the primary `train_number_override` (if any) followed by any
    /// deduplicated coupled/wing train numbers (`travelsWith`).
    pub fn effective_train_numbers(&self) -> Vec<&str> {
        let mut out = Vec::new();
        if let Some(p) = self.train_number_override.as_deref()
            && !p.is_empty()
        {
            out.push(p);
        }
        for c in &self.coupled_train_numbers {
            if !c.is_empty() && !out.contains(&c.as_str()) {
                out.push(c.as_str());
            }
        }
        out
    }

    /// Looks up the stop event at `pos`, synthesizing from trip-level state
    /// when per-stop events are absent.
    pub fn event_at(&self, pos: usize) -> StopEventRt {
        if self.state.is_unavailable() {
            return StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: None,
                state: self.state,
                track_changed: false,
                uncertainty_sec: None,
            };
        }
        if let Some(&ev) = self.stop_events.get(pos) {
            return ev;
        }
        match self.trip_delay_sec {
            Some(d) => StopEventRt {
                arr_delay_sec: Some(d),
                dep_delay_sec: Some(d),
                state: self.state,
                track_changed: false,
                uncertainty_sec: None,
            },
            None => StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: None,
                state: self.state,
                track_changed: false,
                uncertainty_sec: None,
            },
        }
    }

    /// True if any unpassed stop (or trip-level delay) has a positive delay
    /// strictly greater than zero at observation time `now`.
    pub fn has_active_delay(&self, sched_stops: &[StopTime], now: EpochSec) -> bool {
        if self.state.is_unavailable() {
            return false;
        }
        if !self.stop_events.is_empty() {
            for (pos, sched) in sched_stops.iter().enumerate() {
                let ev = self.event_at(pos);
                if ev.is_unavailable() || ev.state == RealtimeState::NoData {
                    continue;
                }
                let delay = ev
                    .dep_delay_sec
                    .or(ev.arr_delay_sec)
                    .or(self.trip_delay_sec);
                let Some(d) = delay else {
                    continue;
                };
                if d <= 0 {
                    continue;
                }
                let eff_dep = sched
                    .dep
                    .apply_delay_sec(d)
                    .map(RtEpoch::as_epoch)
                    .unwrap_or_else(|| sched.dep.as_epoch());
                if eff_dep >= now {
                    return true;
                }
            }
            return false;
        }
        let Some(d) = self.trip_delay_sec else {
            return false;
        };
        if d <= 0 {
            return false;
        }
        let Some(last) = sched_stops.last() else {
            return false;
        };
        let eff_arr = last
            .arr
            .apply_delay_sec(d)
            .map(RtEpoch::as_epoch)
            .unwrap_or_else(|| last.arr.as_epoch());
        eff_arr >= now
    }
}

/// Key describing a trip's dynamic signature for matching GTFS-RT `ADDED` or
/// `DUPLICATED` trips that lack a matching static `trip_id`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AddedTripSignature {
    pub service_date: NaiveDate,
    pub service_class: String,
    pub line_token: String,
    pub origin_stop: StopId,
    pub dest_stop: StopId,
    pub first_dep: SchedEpoch,
}

/// An `ADDED` or `DUPLICATED` trip injected purely in the [`RtOverlay`]
/// without mutating the immutable [`Timetable`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddedTrip {
    pub rt_trip_id: TripId,
    pub feed: FeedId,
    pub signature: AddedTripSignature,
    pub line: Option<Line>,
    pub stops: Vec<StopIdx>,
    pub sched_times: Vec<StopTime>,
    pub rt_events: Vec<StopEventRt>,
    pub state: RealtimeState,
    /// Matched static trip if signature matching succeeded.
    pub matched_static: Option<TripIdx>,
}

#[inline]
fn is_commercial_gated_tag(tag: Option<&str>) -> bool {
    tag.is_some_and(|t| t.trim().eq_ignore_ascii_case(COMMERCIAL_GATED_TAG))
}

/// Optional per-stop realtime provenance metadata kept outside [`StopEventRt`]
/// so hot-path lookups remain compact and `Copy`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopProvenance {
    /// Observation timestamp (UTC) for this individual stop event, if reported.
    #[serde(default)]
    pub obs_ts: Option<EpochSec>,
    /// Source feed identifier that produced this stop event.
    #[serde(default)]
    pub source_id: Option<FeedId>,
    /// License tag of the source feed (e.g. `"cc_by_sa_4"`, `"cc_by_4"`, `"commercial_gated"`).
    #[serde(default)]
    pub license_tag: Option<String>,
}

impl StopProvenance {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.obs_ts.is_none() && self.source_id.is_none() && self.license_tag.is_none()
    }

    #[inline]
    pub fn is_commercial_gated(&self) -> bool {
        is_commercial_gated_tag(self.license_tag.as_deref())
    }
}

/// Per-feed realtime freshness and content-hash metadata.
///
/// `last_entity_change_ts` advances **only** when the payload content hash
/// changes — never on HTTP 200 refetches that return identical bytes — so
/// frozen upstream feeds are detected cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedRtMeta {
    pub feed_id: FeedId,
    pub feed_idx: Option<FeedIdx>,
    pub feed_timestamp: Option<EpochSec>,
    pub last_fetched_ts: EpochSec,
    pub last_entity_change_ts: EpochSec,
    pub payload_sha256: String,
    pub entity_count: u64,
    pub matched_trips: u64,
    pub unmatched_entities: u64,
    pub added_trips: u64,
    pub cancelled_trips: u64,
    /// Optional license tag for this feed (e.g. `"cc_by_sa_4"`, `"cc_by_4"`, `"commercial_gated"`).
    #[serde(default)]
    pub license_tag: Option<String>,
}

impl FeedRtMeta {
    /// Returns `true` if this feed carries the reserved `commercial_gated` license tag.
    #[inline]
    pub fn is_commercial_gated(&self) -> bool {
        is_commercial_gated_tag(self.license_tag.as_deref())
    }
}

/// Realtime overlay paired with an immutable [`Timetable`].
///
/// Swap via `ArcSwap<RtOverlay>` per tick without cloning or touching the
/// underlying `Arc<Timetable>`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RtOverlay {
    /// Timestamp (UTC) of this overlay snapshot.
    pub snapshot_ts: Option<EpochSec>,
    /// Generation counter bumped on each swap.
    pub generation: u64,
    /// Sparse map of `TripIdx -> TripRt` for trips that have RT data.
    /// Trips absent from this map explicitly have [`RealtimeState::NoData`].
    pub trips: HashMap<TripIdx, TripRt>,
    /// Trips with `ADDED` or `DUPLICATED` schedule relationship (never mutate `Timetable`).
    pub added_trips: Vec<AddedTrip>,
    /// Signature index for matching `ADDED`/`DUPLICATED` trips cleanly.
    pub added_by_signature: HashMap<AddedTripSignature, usize>,
    /// Per-feed metadata including content-hash change timestamps.
    pub feed_meta: Vec<FeedRtMeta>,
    /// Optional sparse per-stop provenance (`TripIdx -> Vec<StopProvenance>` aligned with `stop_events`).
    /// Kept separate from [`StopEventRt`] to preserve `Copy` and keep edge memory lean.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub stop_provenance: HashMap<TripIdx, Vec<StopProvenance>>,
    /// Sparse per-trip stop positions whose *departure* was cancelled while the
    /// arrival remains running (`differingDestination` / early termination).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub dep_skipped_stops: HashMap<TripIdx, Vec<u32>>,
    /// Sparse per-trip stop positions whose *arrival* was cancelled while the
    /// departure remains running (`differingOrigin` / late start).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub arr_skipped_stops: HashMap<TripIdx, Vec<u32>>,
    /// Dense bitset (`1 bit per TripIdx`) skipping SipHash on the ~96% of trips
    /// with no realtime record. Populated by [`Self::rebuild_fast_index`].
    #[serde(skip)]
    has_rt_bits: Vec<u64>,
}

impl RtOverlay {
    /// Empty overlay where every trip and stop event reports `NoData`.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Returns `true` if any feed or stop provenance entry carries the
    /// reserved `commercial_gated` license tag.
    pub fn contains_commercial_gated(&self) -> bool {
        self.feed_meta.iter().any(FeedRtMeta::is_commercial_gated)
            || self
                .stop_provenance
                .values()
                .flatten()
                .any(StopProvenance::is_commercial_gated)
    }

    /// Returns optional per-stop provenance metadata at `(trip, pos)`.
    pub fn stop_provenance_at(&self, trip: TripIdx, pos: usize) -> Option<&StopProvenance> {
        self.stop_provenance.get(&trip)?.get(pos)
    }

    /// Sets optional per-stop provenance metadata at `(trip, pos)`.
    pub fn set_stop_provenance(&mut self, trip: TripIdx, pos: usize, prov: StopProvenance) {
        let entry = self.stop_provenance.entry(trip).or_default();
        if entry.len() <= pos {
            entry.resize_with(pos + 1, StopProvenance::default);
        }
        if let Some(slot) = entry.get_mut(pos) {
            *slot = prov;
        }
    }

    /// Sets or clears a directional departure-only cancellation at `(trip, pos)`.
    pub fn set_dep_skipped(&mut self, trip: TripIdx, pos: u32, skipped: bool) {
        if skipped {
            let entry = self.dep_skipped_stops.entry(trip).or_default();
            if !entry.contains(&pos) {
                entry.push(pos);
            }
        } else if let Some(entry) = self.dep_skipped_stops.get_mut(&trip) {
            entry.retain(|&p| p != pos);
            if entry.is_empty() {
                self.dep_skipped_stops.remove(&trip);
            }
        }
    }

    /// Sets or clears a directional arrival-only cancellation at `(trip, pos)`.
    pub fn set_arr_skipped(&mut self, trip: TripIdx, pos: u32, skipped: bool) {
        if skipped {
            let entry = self.arr_skipped_stops.entry(trip).or_default();
            if !entry.contains(&pos) {
                entry.push(pos);
            }
        } else if let Some(entry) = self.arr_skipped_stops.get_mut(&trip) {
            entry.retain(|&p| p != pos);
            if entry.is_empty() {
                self.arr_skipped_stops.remove(&trip);
            }
        }
    }

    /// Returns `true` when departing from `(trip, pos)` is cancelled (whole
    /// trip cancelled, whole stop skipped, or directional departure skip).
    pub fn is_dep_skipped(&self, trip: TripIdx, pos: usize) -> bool {
        if self.trip_state(trip).is_unavailable() || self.is_unavailable(trip, pos) {
            return true;
        }
        u32::try_from(pos).ok().is_some_and(|p| {
            self.dep_skipped_stops
                .get(&trip)
                .is_some_and(|v| v.contains(&p))
        })
    }

    /// Returns `true` when arriving at `(trip, pos)` is cancelled (whole
    /// trip cancelled, whole stop skipped, or directional arrival skip).
    pub fn is_arr_skipped(&self, trip: TripIdx, pos: usize) -> bool {
        if self.trip_state(trip).is_unavailable() || self.is_unavailable(trip, pos) {
            return true;
        }
        u32::try_from(pos).ok().is_some_and(|p| {
            self.arr_skipped_stops
                .get(&trip)
                .is_some_and(|v| v.contains(&p))
        })
    }

    /// Builds the dense `has_rt_bits` index for `n_trips` static trips so
    /// absent-trip checks execute in a single bit test instead of SipHash.
    pub fn rebuild_fast_index(&mut self, n_trips: usize) {
        let words = n_trips.div_ceil(64);
        let mut bits = vec![0u64; words];
        for &tidx in self.trips.keys() {
            let i = tidx.idx();
            let w = i / 64;
            if let Some(word) = bits.get_mut(w) {
                *word |= 1u64 << (i & 63);
            }
        }
        self.has_rt_bits = bits;
    }

    #[inline]
    fn may_have_trip(&self, trip: TripIdx) -> bool {
        if self.has_rt_bits.is_empty() {
            return true;
        }
        let i = trip.idx();
        self.has_rt_bits
            .get(i / 64)
            .is_some_and(|&w| (w & (1u64 << (i & 63))) != 0)
    }

    /// Returns `true` if `trip` has an entry in this overlay.
    #[inline]
    pub fn contains_trip(&self, trip: TripIdx) -> bool {
        if !self.may_have_trip(trip) {
            return false;
        }
        self.trips.contains_key(&trip)
    }

    /// Returns the realtime state for a trip (`NoData` if absent).
    #[inline]
    pub fn trip_state(&self, trip: TripIdx) -> RealtimeState {
        if !self.may_have_trip(trip) {
            return RealtimeState::NoData;
        }
        self.trips
            .get(&trip)
            .map_or(RealtimeState::NoData, |t| t.state)
    }

    /// Returns the `TripRt` record if present.
    #[inline]
    pub fn trip_rt(&self, trip: TripIdx) -> Option<&TripRt> {
        if !self.may_have_trip(trip) {
            return None;
        }
        self.trips.get(&trip)
    }

    /// Returns the `StopEventRt` at `(trip, pos)` (`NO_DATA` if absent).
    #[inline]
    pub fn stop_event(&self, trip: TripIdx, pos: usize) -> StopEventRt {
        if !self.may_have_trip(trip) {
            return StopEventRt::NO_DATA;
        }
        self.trips
            .get(&trip)
            .map_or(StopEventRt::NO_DATA, |t| t.event_at(pos))
    }

    /// Returns the signed arrival delay in seconds at `(trip, pos)`.
    /// Returns `None` if the trip or stop event is skipped, cancelled, or
    /// explicitly marked `NoData`.
    #[inline]
    pub fn arr_delay_sec(&self, trip: TripIdx, pos: usize) -> Option<i32> {
        if !self.may_have_trip(trip) {
            return None;
        }
        let tr = self.trips.get(&trip)?;
        if tr.state.is_unavailable() {
            return None;
        }
        let ev = tr.event_at(pos);
        if ev.is_unavailable() || ev.state == RealtimeState::NoData {
            return None;
        }
        ev.arr_delay_sec.or(tr.trip_delay_sec)
    }

    /// Returns the signed departure delay in seconds at `(trip, pos)`.
    /// Returns `None` if the trip or stop event is skipped, cancelled, or
    /// explicitly marked `NoData`.
    #[inline]
    pub fn dep_delay_sec(&self, trip: TripIdx, pos: usize) -> Option<i32> {
        if !self.may_have_trip(trip) {
            return None;
        }
        let tr = self.trips.get(&trip)?;
        if tr.state.is_unavailable() {
            return None;
        }
        let ev = tr.event_at(pos);
        if ev.is_unavailable() || ev.state == RealtimeState::NoData {
            return None;
        }
        ev.dep_delay_sec.or(tr.trip_delay_sec)
    }

    /// Computes the realtime arrival epoch from the immutable timetable's
    /// scheduled epoch, leaving the timetable untouched.
    #[inline]
    pub fn rt_arr(&self, tt: &Timetable, trip: TripIdx, pos: usize) -> Option<RtEpoch> {
        let sched = tt.stop_time(trip, pos)?.arr;
        let delay = self.arr_delay_sec(trip, pos)?;
        sched.apply_delay_sec(delay)
    }

    /// Computes the realtime departure epoch from the immutable timetable's
    /// scheduled epoch, leaving the timetable untouched.
    #[inline]
    pub fn rt_dep(&self, tt: &Timetable, trip: TripIdx, pos: usize) -> Option<RtEpoch> {
        let sched = tt.stop_time(trip, pos)?.dep;
        let delay = self.dep_delay_sec(trip, pos)?;
        sched.apply_delay_sec(delay)
    }

    /// True if the trip or stop event is cancelled or skipped.
    #[inline]
    pub fn is_unavailable(&self, trip: TripIdx, pos: usize) -> bool {
        if !self.may_have_trip(trip) {
            return false;
        }
        let Some(tr) = self.trips.get(&trip) else {
            return false;
        };
        if tr.state.is_unavailable() {
            return true;
        }
        tr.event_at(pos).is_unavailable()
    }

    /// Keeps `has_rt_bits` consistent after inserting `trip`.
    /// Clears the bitset if `trip` falls outside the pre-sized capacity so
    /// subsequent lookups safely fall back to `self.trips`.
    #[inline]
    pub(crate) fn mark_trip_present(&mut self, trip: TripIdx) {
        if self.has_rt_bits.is_empty() {
            return;
        }
        let i = trip.idx();
        let w = i / 64;
        if let Some(word) = self.has_rt_bits.get_mut(w) {
            *word |= 1u64 << (i & 63);
        } else {
            self.has_rt_bits.clear();
        }
    }

    /// Inserts or replaces realtime info for a trip.
    pub fn set_trip(&mut self, trip: TripIdx, rt: TripRt) {
        self.trips.insert(trip, rt);
        self.mark_trip_present(trip);
    }

    /// Counts active delayed trips (only trips with an unpassed stop delayed
    /// `> 0s` at `now`). Invariant to process restart time.
    pub fn count_active_delayed(&self, tt: &Timetable, now: EpochSec) -> u64 {
        let mut count = 0u64;
        for (&trip_idx, tr) in &self.trips {
            let sched = tt.stop_times_of_trip(trip_idx);
            if tr.has_active_delay(sched, now) {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Counts cancelled trips present in the overlay.
    pub fn count_cancelled(&self) -> u64 {
        self.trips
            .values()
            .filter(|t| t.state == RealtimeState::Cancelled)
            .count() as u64
    }

    /// Counts stop-level [`RealtimeState::Skipped`] events across non-cancelled
    /// trips in the overlay.
    ///
    /// Trips that are already trip-level [`RealtimeState::Cancelled`] are
    /// excluded so they are not double-counted alongside [`Self::count_cancelled`].
    pub fn count_skipped_stop_events(&self) -> u64 {
        self.trips
            .values()
            .filter(|t| t.state != RealtimeState::Cancelled)
            .map(|t| {
                t.stop_events
                    .iter()
                    .filter(|ev| ev.state == RealtimeState::Skipped)
                    .count() as u64
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Counts trips with at least one stop-level [`RealtimeState::Skipped`]
    /// event, excluding trips already counted as trip-level
    /// [`RealtimeState::Cancelled`].
    pub fn count_trips_with_skipped_stops(&self) -> u64 {
        self.trips
            .values()
            .filter(|t| {
                t.state != RealtimeState::Cancelled
                    && t.stop_events
                        .iter()
                        .any(|ev| ev.state == RealtimeState::Skipped)
            })
            .count() as u64
    }

    /// Finds an `ADDED` / `DUPLICATED` trip matching a dynamic signature.
    pub fn find_added_by_signature(&self, sig: &AddedTripSignature) -> Option<&AddedTrip> {
        let &idx = self.added_by_signature.get(sig)?;
        self.added_trips.get(idx)
    }

    /// Looks up a trip's live track override at stop position `pos`.
    pub fn live_track_at(&self, trip: TripIdx, pos: u32) -> Option<&str> {
        self.trips
            .get(&trip)?
            .track_overrides
            .iter()
            .find(|(p, _)| *p == pos)
            .map(|(_, s)| s.as_str())
    }

    /// Looks up a trip's directional departure live track override at `pos`,
    /// falling back to the directionless `track_overrides` slot.
    pub fn live_dep_track_at(&self, trip: TripIdx, pos: u32) -> Option<&str> {
        let tr = self.trips.get(&trip)?;
        tr.dep_track_overrides
            .iter()
            .find(|(p, _)| *p == pos)
            .map(|(_, s)| s.as_str())
            .or_else(|| {
                tr.track_overrides
                    .iter()
                    .find(|(p, _)| *p == pos)
                    .map(|(_, s)| s.as_str())
            })
    }

    /// Looks up a trip's directional arrival live track override at `pos`,
    /// falling back to the directionless `track_overrides` slot.
    pub fn live_arr_track_at(&self, trip: TripIdx, pos: u32) -> Option<&str> {
        let tr = self.trips.get(&trip)?;
        tr.arr_track_overrides
            .iter()
            .find(|(p, _)| *p == pos)
            .map(|(_, s)| s.as_str())
            .or_else(|| {
                tr.track_overrides
                    .iter()
                    .find(|(p, _)| *p == pos)
                    .map(|(_, s)| s.as_str())
            })
    }

    /// Looks up a trip's live quay IFOPT override at stop position `pos`.
    pub fn live_platform_ifopt_at(&self, trip: TripIdx, pos: u32) -> Option<&str> {
        self.trips
            .get(&trip)?
            .platform_ifopt_overrides
            .iter()
            .find(|(p, _)| *p == pos)
            .map(|(_, s)| s.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopWinner {
    Base,
    Primary,
}

/// Controls how long a `Cancelled`/`Skipped` observation stays sticky against
/// a newer non-unavailable (`Scheduled`/`Delayed`) observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelStickiness {
    /// Same-lane history merge: any strictly newer (`>`) observation reinstates.
    SameSource,
    /// Cross-feed overlay merge: primary cancellations stay sticky for `sec`
    /// seconds against higher-frequency base feeds (`gtfs.de`).
    CrossSourceSticky(i64),
}

fn default_feed_provenance(ov: &RtOverlay) -> Option<(Option<FeedId>, Option<String>)> {
    if ov.feed_meta.len() == 1 {
        let fm = ov.feed_meta.first()?;
        Some((Some(fm.feed_id.clone()), fm.license_tag.clone()))
    } else {
        None
    }
}

fn is_primary_stale(base_ts: Option<EpochSec>, primary_ts: Option<EpochSec>) -> bool {
    matches!((base_ts, primary_ts), (Some(bt), Some(pt)) if pt < bt)
        || (base_ts.is_some() && primary_ts.is_none())
}

fn expand_trip_stops(tr: &TripRt, n_stops: usize) -> Vec<StopEventRt> {
    if tr.state.is_unavailable() {
        return vec![
            StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: None,
                state: tr.state,
                track_changed: false,
                uncertainty_sec: None,
            };
            n_stops
        ];
    }
    let fallback_ev = match tr.trip_delay_sec {
        Some(d) => {
            let state = if tr.state == RealtimeState::NoData {
                StopEventRt::from_delays(Some(d), Some(d)).state
            } else {
                tr.state
            };
            StopEventRt {
                arr_delay_sec: Some(d),
                dep_delay_sec: Some(d),
                state,
                track_changed: false,
                uncertainty_sec: None,
            }
        }
        None => StopEventRt {
            arr_delay_sec: None,
            dep_delay_sec: None,
            state: tr.state,
            track_changed: tr.state == RealtimeState::TrackChanged,
            uncertainty_sec: None,
        },
    };
    if !tr.stop_events.is_empty() {
        let mut expanded = tr.stop_events.clone();
        if let Some(d) = tr.trip_delay_sec {
            // Preserve trip-level delay fallback on non-NoData/non-unavailable stops
            // before merge_trip_rt clears trip_delay_sec.
            for ev in &mut expanded {
                if !ev.is_unavailable() && ev.state != RealtimeState::NoData {
                    ev.arr_delay_sec = ev.arr_delay_sec.or(Some(d));
                    ev.dep_delay_sec = ev.dep_delay_sec.or(Some(d));
                }
            }
        }
        if expanded.len() < n_stops {
            expanded.resize(n_stops, fallback_ev);
        }
        return expanded;
    }
    vec![fallback_ev; n_stops]
}

/// Hysteresis window (seconds) keeping an authoritative primary (`OpenBoards` /
/// `SIRI-ET`) `Cancelled`/`Skipped` stop sticky when a higher-frequency `base`
/// feed (`gtfs.de` polled every `30s`) reports `Scheduled`/`Delayed` in between
/// primary poll cycles (`105s` Tier-1 / `240s` Tier-2). If `base` stays strictly
/// newer past this window, `base` reinstates the stop.
pub const PRIMARY_CANCEL_STICKY_SEC: i64 = 300;

/// Freshness grace window (seconds) keeping an authoritative primary
/// (`openboards` / `siri_hasaname`) stop delay sticky between Tier-1 polls
/// (`105s`) so higher-frequency `gtfs.de` (`30s`) ticks cannot clobber DB
/// OpenBoards delays with stale or noisy values. Once `base` is newer by more
/// than this window, `base` takes over normally.
pub const PRIMARY_DELAY_STICKY_SEC: i64 = 180;

/// Extended guard window (seconds) protecting an authoritative non-early
/// primary observation (`>= -120s`, e.g. Tier-2 OpenBoards polled every
/// `~23 min`) from being overwritten by a suspicious early `base` delay
/// (`< -180s`, e.g. `gtfs.de` Arverio `-8..-14m` corruption).
pub const PRIMARY_EARLY_GUARD_SEC: i64 = 1800;

const BASE_SUSPICIOUS_EARLY_SEC: i32 = -180;
const PRIMARY_NON_EARLY_FLOOR_SEC: i32 = -120;

fn is_authoritative_primary_source(
    prov: Option<&StopProvenance>,
    default: Option<&(Option<FeedId>, Option<String>)>,
) -> bool {
    let source_match = |s: &str| s.starts_with("openboards") || s == "siri_hasaname";
    // When per-stop provenance explicitly identifies source or license, honor
    // it directly without falling through to a single-feed overlay default.
    if let Some(p) = prov
        && (p.source_id.is_some() || p.license_tag.is_some())
    {
        return p
            .source_id
            .as_ref()
            .is_some_and(|f| source_match(f.as_str()))
            || is_commercial_gated_tag(p.license_tag.as_deref());
    }
    if let Some((src, tag)) = default {
        return src.as_ref().is_some_and(|f| source_match(f.as_str()))
            || is_commercial_gated_tag(tag.as_deref());
    }
    false
}

fn is_primary_non_early(ev: StopEventRt) -> bool {
    !ev.is_unavailable()
        && ev.state != RealtimeState::NoData
        && ev
            .arr_delay_sec
            .is_none_or(|d| d >= PRIMARY_NON_EARLY_FLOOR_SEC)
        && ev
            .dep_delay_sec
            .is_none_or(|d| d >= PRIMARY_NON_EARLY_FLOOR_SEC)
}

fn has_suspicious_early(ev: StopEventRt) -> bool {
    ev.arr_delay_sec
        .is_some_and(|d| d < BASE_SUSPICIOUS_EARLY_SEC)
        || ev
            .dep_delay_sec
            .is_some_and(|d| d < BASE_SUSPICIOUS_EARLY_SEC)
}

/// Single source of truth for per-stop RT winner selection shared by
/// cross-feed [`merge_rt_overlays`] and per-lane history retention.
pub fn choose_stop_winner_with_policy(
    base_state: RealtimeState,
    base_ts: Option<EpochSec>,
    primary_state: RealtimeState,
    primary_ts: Option<EpochSec>,
    stickiness: CancelStickiness,
) -> StopWinner {
    let base_has = base_state != RealtimeState::NoData;
    let primary_has = primary_state != RealtimeState::NoData;

    match (base_has, primary_has) {
        (false, false) | (true, false) => StopWinner::Base,
        (false, true) => StopWinner::Primary,
        (true, true) => {
            let base_unavail = base_state.is_unavailable();
            let primary_unavail = primary_state.is_unavailable();

            // A concrete non-unavailable primary observation reinstates a
            // previously Cancelled/Skipped base stop only when strictly newer
            // (or when primary is timestamped and base is untimestamped).
            if base_unavail && !primary_unavail {
                return match (base_ts, primary_ts) {
                    (Some(bt), Some(pt)) if pt > bt => StopWinner::Primary,
                    (None, Some(_)) => StopWinner::Primary,
                    _ => StopWinner::Base,
                };
            }

            // Symmetric guard: do not let a slightly newer higher-frequency
            // `base` poll (`gtfs.de` 30s) silently erase an authoritative
            // primary `Cancelled`/`Skipped` (e.g. OpenBoards partial-origin
            // cancel `RB16 54ox` polled every 105s). Once `base` is newer by
            // more than `sticky_sec`, let `base` reinstate it.
            if primary_unavail && !base_unavail {
                let sticky_sec = match stickiness {
                    CancelStickiness::SameSource => 0,
                    CancelStickiness::CrossSourceSticky(s) => s.max(0),
                };
                return match (base_ts, primary_ts) {
                    (Some(bt), Some(pt)) if bt.get() > pt.get().saturating_add(sticky_sec) => {
                        StopWinner::Base
                    }
                    _ => StopWinner::Primary,
                };
            }

            match (base_ts, primary_ts) {
                (Some(bt), Some(pt)) => {
                    if pt >= bt {
                        StopWinner::Primary
                    } else {
                        StopWinner::Base
                    }
                }
                (None, Some(_)) => StopWinner::Primary,
                (Some(_), None) => StopWinner::Base,
                (None, None) => {
                    // When neither side carries a timestamp, preserve cancellations/skips.
                    if primary_unavail || !base_unavail {
                        StopWinner::Primary
                    } else {
                        StopWinner::Base
                    }
                }
            }
        }
    }
}

fn choose_stop_winner(
    base_state: RealtimeState,
    base_ts: Option<EpochSec>,
    primary_state: RealtimeState,
    primary_ts: Option<EpochSec>,
) -> StopWinner {
    choose_stop_winner_with_policy(
        base_state,
        base_ts,
        primary_state,
        primary_ts,
        CancelStickiness::CrossSourceSticky(PRIMARY_CANCEL_STICKY_SEC),
    )
}

fn derive_trip_state(
    stop_events: &[StopEventRt],
    track_overrides: &[(u32, String)],
) -> RealtimeState {
    if !stop_events.is_empty() && stop_events.iter().all(|e| e.is_unavailable()) {
        return if stop_events
            .iter()
            .any(|e| e.state == RealtimeState::Cancelled)
        {
            RealtimeState::Cancelled
        } else {
            RealtimeState::Skipped
        };
    }

    let mut max_pos_delay: Option<i32> = None;
    let mut min_neg_delay: Option<i32> = None;
    let mut any_track_changed = false;
    let mut any_added = false;
    let mut any_duplicated = false;
    let mut any_scheduled = false;

    for ev in stop_events {
        if ev.is_unavailable() || ev.state == RealtimeState::NoData {
            continue;
        }
        any_track_changed |= ev.track_changed || ev.state == RealtimeState::TrackChanged;
        any_added |= ev.state == RealtimeState::Added;
        any_duplicated |= ev.state == RealtimeState::Duplicated;
        any_scheduled |= ev.state == RealtimeState::Scheduled;
        for d in [ev.arr_delay_sec, ev.dep_delay_sec].into_iter().flatten() {
            if d > 0 {
                max_pos_delay = Some(max_pos_delay.map_or(d, |cur| cur.max(d)));
            } else if d < 0 {
                min_neg_delay = Some(min_neg_delay.map_or(d, |cur| cur.min(d)));
            }
        }
    }

    if let Some(d) = max_pos_delay {
        RealtimeState::Delayed(d)
    } else if let Some(d) = min_neg_delay {
        RealtimeState::Early(d)
    } else if !track_overrides.is_empty() || any_track_changed {
        RealtimeState::TrackChanged
    } else if any_added {
        RealtimeState::Added
    } else if any_duplicated {
        RealtimeState::Duplicated
    } else if any_scheduled {
        RealtimeState::Scheduled
    } else {
        RealtimeState::NoData
    }
}

type MergedTrackOverrides = (Vec<(u32, String)>, Vec<(u32, OverrideProvenance)>);

#[allow(clippy::too_many_arguments)]
fn is_authoritative_override_source(
    prov: Option<&OverrideProvenance>,
    default: Option<&(Option<FeedId>, Option<String>)>,
) -> bool {
    let source_match = |s: &str| s.starts_with("openboards") || s == "siri_hasaname";
    if let Some(p) = prov
        && (!p.source_id.is_empty() || !p.license_tag.is_empty())
    {
        return source_match(&p.source_id) || is_commercial_gated_tag(Some(p.license_tag.as_str()));
    }
    if let Some((src, tag)) = default {
        return src.as_ref().is_some_and(|f| source_match(f.as_str()))
            || is_commercial_gated_tag(tag.as_deref());
    }
    false
}

struct TrackOverrideLane<'a> {
    overrides: &'a [(u32, String)],
    override_provs: &'a [(u32, OverrideProvenance)],
    update_ts: Option<EpochSec>,
    stop_provs: Option<&'a [StopProvenance]>,
}

fn override_wins_primary(
    base_ts: Option<EpochSec>,
    primary_ts: Option<EpochSec>,
    primary_is_auth: bool,
) -> bool {
    if !is_primary_stale(base_ts, primary_ts) {
        return true;
    }
    if primary_is_auth && let (Some(bt), Some(pt)) = (base_ts, primary_ts) {
        return bt.get().saturating_sub(pt.get()) <= PRIMARY_DELAY_STICKY_SEC;
    }
    false
}

fn merge_track_overrides_with_provenance(
    base: TrackOverrideLane<'_>,
    primary: TrackOverrideLane<'_>,
    primary_default: Option<&(Option<FeedId>, Option<String>)>,
) -> MergedTrackOverrides {
    let mut base_map: BTreeMap<u32, String> = BTreeMap::new();
    for (pos, track) in base.overrides {
        let trimmed = track.trim();
        if !trimmed.is_empty() {
            base_map.insert(*pos, trimmed.to_string());
        }
    }
    let mut base_prov_map: BTreeMap<u32, OverrideProvenance> = base
        .override_provs
        .iter()
        .map(|(p, pr)| (*p, pr.clone()))
        .collect();
    let mut primary_map: BTreeMap<u32, String> = BTreeMap::new();
    for (pos, track) in primary.overrides {
        let trimmed = track.trim();
        if !trimmed.is_empty() {
            primary_map.insert(*pos, trimmed.to_string());
        }
    }
    let primary_prov_map: BTreeMap<u32, OverrideProvenance> = primary
        .override_provs
        .iter()
        .map(|(p, pr)| (*p, pr.clone()))
        .collect();
    for (pos, p_track) in primary_map {
        let Some(existing) = base_map.get_mut(&pos) else {
            base_map.insert(pos, p_track);
            if let Some(pp) = primary_prov_map.get(&pos) {
                base_prov_map.insert(pos, pp.clone());
            }
            continue;
        };
        let p_idx = pos as usize;
        let base_ts = base_prov_map
            .get(&pos)
            .and_then(|p| p.recorded_at)
            .or_else(|| {
                base.stop_provs
                    .and_then(|v| v.get(p_idx))
                    .and_then(|p| p.obs_ts)
            })
            .or(base.update_ts);
        let p_ov_prov = primary_prov_map.get(&pos);
        let primary_ts = p_ov_prov
            .and_then(|p| p.recorded_at)
            .or_else(|| {
                primary
                    .stop_provs
                    .and_then(|v| v.get(p_idx))
                    .and_then(|p| p.obs_ts)
            })
            .or(primary.update_ts);
        let primary_is_auth = is_authoritative_override_source(p_ov_prov, primary_default);
        if override_wins_primary(base_ts, primary_ts, primary_is_auth) {
            *existing = p_track;
            if let Some(pp) = p_ov_prov {
                base_prov_map.insert(pos, pp.clone());
            } else {
                base_prov_map.remove(&pos);
            }
        }
    }
    for (pos, pp) in primary_prov_map {
        if base_map.contains_key(&pos) && !base_prov_map.contains_key(&pos) {
            base_prov_map.insert(pos, pp);
        }
    }
    (
        base_map.into_iter().collect(),
        base_prov_map.into_iter().collect(),
    )
}

#[allow(clippy::too_many_arguments)]
fn merge_directional_track_overrides(
    base_dir: &[(u32, String)],
    base_fallback: &[(u32, String)],
    base_provs: Option<&[StopProvenance]>,
    base_rt: &TripRt,
    primary_dir: &[(u32, String)],
    primary_fallback: &[(u32, String)],
    primary_provs: Option<&[StopProvenance]>,
    primary_rt: &TripRt,
    primary_default: Option<&(Option<FeedId>, Option<String>)>,
) -> Vec<(u32, String)> {
    if base_dir.is_empty() && primary_dir.is_empty() {
        return Vec::new();
    }
    let mut positions: BTreeSet<u32> = BTreeSet::new();
    for (p, _) in base_dir.iter().chain(primary_dir.iter()) {
        positions.insert(*p);
    }
    let effective = |dir: &[(u32, String)], fallback: &[(u32, String)]| -> Vec<(u32, String)> {
        let mut out = Vec::with_capacity(positions.len());
        for &pos in &positions {
            if let Some((_, trk)) = dir.iter().find(|(p, _)| *p == pos) {
                out.push((pos, trk.clone()));
            } else if let Some((_, trk)) = fallback.iter().find(|(p, _)| *p == pos) {
                out.push((pos, trk.clone()));
            }
        }
        out
    };
    let eff_base = effective(base_dir, base_fallback);
    let eff_primary = effective(primary_dir, primary_fallback);
    let (merged, _) = merge_track_overrides_with_provenance(
        TrackOverrideLane {
            overrides: &eff_base,
            override_provs: &base_rt.track_override_provenance,
            update_ts: base_rt.update_ts,
            stop_provs: base_provs,
        },
        TrackOverrideLane {
            overrides: &eff_primary,
            override_provs: &primary_rt.track_override_provenance,
            update_ts: primary_rt.update_ts,
            stop_provs: primary_provs,
        },
        primary_default,
    );
    merged
}

fn merge_feed_meta(base: &[FeedRtMeta], primary: &[FeedRtMeta]) -> Vec<FeedRtMeta> {
    let mut out: Vec<FeedRtMeta> = Vec::with_capacity(base.len() + primary.len());
    let mut index: HashMap<(&str, &str), usize> = HashMap::new();
    for fm in base.iter().chain(primary.iter()) {
        let key = (fm.feed_id.as_str(), fm.payload_sha256.as_str());
        if let Some(&idx) = index.get(&key) {
            if let Some(existing) = out.get_mut(idx) {
                if fm.is_commercial_gated() {
                    existing.license_tag = Some(COMMERCIAL_GATED_TAG.to_string());
                } else if existing.license_tag.is_none() {
                    existing.license_tag = fm.license_tag.clone();
                }
                if fm.last_fetched_ts > existing.last_fetched_ts {
                    existing.last_fetched_ts = fm.last_fetched_ts;
                }
                if fm.last_entity_change_ts > existing.last_entity_change_ts {
                    existing.last_entity_change_ts = fm.last_entity_change_ts;
                }
                if existing.feed_timestamp.is_none() {
                    existing.feed_timestamp = fm.feed_timestamp;
                }
            }
        } else {
            index.insert(key, out.len());
            out.push(fm.clone());
        }
    }
    out
}

fn merge_added_trips(
    base: &[AddedTrip],
    primary: &[AddedTrip],
) -> (Vec<AddedTrip>, HashMap<AddedTripSignature, usize>) {
    let mut out: Vec<AddedTrip> = Vec::with_capacity(base.len() + primary.len());
    let mut by_sig: HashMap<AddedTripSignature, usize> = HashMap::new();
    for trip in base.iter().chain(primary.iter()) {
        if let Some(&idx) = by_sig.get(&trip.signature) {
            if let Some(slot) = out.get_mut(idx) {
                *slot = trip.clone();
            }
        } else {
            by_sig.insert(trip.signature.clone(), out.len());
            out.push(trip.clone());
        }
    }
    (out, by_sig)
}

fn hint_key(h: &RtCouplingHint) -> (RtCouplingKind, u32, &str, Option<&str>, Option<&str>) {
    (
        h.kind,
        h.at_pos,
        h.partner_category.as_str(),
        h.partner_number.as_deref(),
        h.partner_line.as_deref(),
    )
}

fn merge_coupling_hints(
    base: &[RtCouplingHint],
    base_update_ts: Option<EpochSec>,
    primary: &[RtCouplingHint],
    primary_update_ts: Option<EpochSec>,
) -> Vec<RtCouplingHint> {
    if base.is_empty() && primary.is_empty() {
        return Vec::new();
    }
    let primary_stale = is_primary_stale(base_update_ts, primary_update_ts);
    let mut out: Vec<RtCouplingHint> = Vec::with_capacity(base.len() + primary.len());
    let merge_fields = |dst: &mut RtCouplingHint, fallback: &RtCouplingHint| {
        if dst.partner_dest_eva.is_none() {
            dst.partner_dest_eva = fallback.partner_dest_eva.clone();
        }
        if dst.separation_eva.is_none() {
            dst.separation_eva = fallback.separation_eva.clone();
        }
        if dst.matched_partner_trip.is_none() {
            dst.matched_partner_trip = fallback.matched_partner_trip;
        }
    };
    let (first, second) = if primary_stale {
        (base, primary)
    } else {
        (primary, base)
    };
    for hint in first.iter().chain(second.iter()) {
        if let Some(existing) = out.iter_mut().find(|e| hint_key(e) == hint_key(hint)) {
            merge_fields(existing, hint);
        } else {
            out.push(hint.clone());
        }
    }
    out.sort_by(|a, b| {
        (
            a.at_pos,
            a.kind,
            a.partner_category.as_str(),
            a.partner_number.as_deref(),
            a.partner_line.as_deref(),
        )
            .cmp(&(
                b.at_pos,
                b.kind,
                b.partner_category.as_str(),
                b.partner_number.as_deref(),
                b.partner_line.as_deref(),
            ))
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn merge_trip_rt(
    sched_stops: &[StopTime],
    base_rt: &TripRt,
    base_provs: Option<&[StopProvenance]>,
    base_default: Option<&(Option<FeedId>, Option<String>)>,
    primary_rt: &TripRt,
    primary_provs: Option<&[StopProvenance]>,
    primary_default: Option<&(Option<FeedId>, Option<String>)>,
) -> (TripRt, Option<Vec<StopProvenance>>) {
    let n_stops = sched_stops.len();
    let (track_overrides, track_override_provenance) = merge_track_overrides_with_provenance(
        TrackOverrideLane {
            overrides: &base_rt.track_overrides,
            override_provs: &base_rt.track_override_provenance,
            update_ts: base_rt.update_ts,
            stop_provs: base_provs,
        },
        TrackOverrideLane {
            overrides: &primary_rt.track_overrides,
            override_provs: &primary_rt.track_override_provenance,
            update_ts: primary_rt.update_ts,
            stop_provs: primary_provs,
        },
        primary_default,
    );
    let dep_track_overrides = merge_directional_track_overrides(
        &base_rt.dep_track_overrides,
        &base_rt.track_overrides,
        base_provs,
        base_rt,
        &primary_rt.dep_track_overrides,
        &primary_rt.track_overrides,
        primary_provs,
        primary_rt,
        primary_default,
    );
    let arr_track_overrides = merge_directional_track_overrides(
        &base_rt.arr_track_overrides,
        &base_rt.track_overrides,
        base_provs,
        base_rt,
        &primary_rt.arr_track_overrides,
        &primary_rt.track_overrides,
        primary_provs,
        primary_rt,
        primary_default,
    );
    let (platform_ifopt_overrides, _) = merge_track_overrides_with_provenance(
        TrackOverrideLane {
            overrides: &base_rt.platform_ifopt_overrides,
            override_provs: &[],
            update_ts: base_rt.update_ts,
            stop_provs: base_provs,
        },
        TrackOverrideLane {
            overrides: &primary_rt.platform_ifopt_overrides,
            override_provs: &[],
            update_ts: primary_rt.update_ts,
            stop_provs: primary_provs,
        },
        primary_default,
    );
    let coupling_hints = merge_coupling_hints(
        &base_rt.coupling_hints,
        base_rt.update_ts,
        &primary_rt.coupling_hints,
        primary_rt.update_ts,
    );
    let vehicle_sequence_available = if is_primary_stale(base_rt.update_ts, primary_rt.update_ts) {
        base_rt
            .vehicle_sequence_available
            .or(primary_rt.vehicle_sequence_available)
    } else {
        primary_rt
            .vehicle_sequence_available
            .or(base_rt.vehicle_sequence_available)
    };
    let primary_stale = is_primary_stale(base_rt.update_ts, primary_rt.update_ts);
    let tn_base_ts = base_rt
        .train_number_provenance
        .as_ref()
        .and_then(|p| p.recorded_at)
        .or(base_rt.update_ts);
    let tn_primary_ts = primary_rt
        .train_number_provenance
        .as_ref()
        .and_then(|p| p.recorded_at)
        .or(primary_rt.update_ts);
    let tn_primary_auth = is_authoritative_override_source(
        primary_rt.train_number_provenance.as_ref(),
        primary_default,
    );
    let tn_prefer_primary = override_wins_primary(tn_base_ts, tn_primary_ts, tn_primary_auth);
    let (train_number_override, train_number_provenance) = if !tn_prefer_primary {
        if base_rt.train_number_override.is_some() {
            (
                base_rt.train_number_override.clone(),
                base_rt.train_number_provenance.clone(),
            )
        } else {
            (
                primary_rt.train_number_override.clone(),
                primary_rt.train_number_provenance.clone(),
            )
        }
    } else if primary_rt.train_number_override.is_some() {
        (
            primary_rt.train_number_override.clone(),
            primary_rt.train_number_provenance.clone(),
        )
    } else {
        (
            base_rt.train_number_override.clone(),
            base_rt.train_number_provenance.clone(),
        )
    };
    let mut coupled_train_numbers = if primary_stale {
        base_rt.coupled_train_numbers.clone()
    } else {
        primary_rt.coupled_train_numbers.clone()
    };
    let other_coupled = if primary_stale {
        &primary_rt.coupled_train_numbers
    } else {
        &base_rt.coupled_train_numbers
    };
    for c in other_coupled {
        if !coupled_train_numbers.contains(c) {
            coupled_train_numbers.push(c.clone());
        }
    }
    let update_ts = match (base_rt.update_ts, primary_rt.update_ts) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };

    let target_len = n_stops
        .max(base_rt.stop_events.len())
        .max(primary_rt.stop_events.len());

    if target_len == 0 {
        let winner = choose_stop_winner(
            base_rt.state,
            base_rt.update_ts,
            primary_rt.state,
            primary_rt.update_ts,
        );
        let (state, trip_delay_sec) = match winner {
            StopWinner::Primary => (primary_rt.state, primary_rt.trip_delay_sec),
            StopWinner::Base => (base_rt.state, base_rt.trip_delay_sec),
        };
        return (
            TripRt {
                trip_delay_sec: if state.is_unavailable() {
                    None
                } else {
                    trip_delay_sec
                },
                state,
                stop_events: Vec::new(),
                update_ts,
                track_overrides,
                dep_track_overrides,
                arr_track_overrides,
                platform_ifopt_overrides,
                coupling_hints,
                vehicle_sequence_available,
                train_number_override,
                coupled_train_numbers,
                train_number_provenance,
                track_override_provenance,
            },
            None,
        );
    }

    let base_events = expand_trip_stops(base_rt, target_len);
    let primary_events = expand_trip_stops(primary_rt, target_len);
    let mut merged_events = Vec::with_capacity(target_len);
    let mut merged_provs = Vec::with_capacity(target_len);
    let mut any_prov = false;

    for pos in 0..target_len {
        let base_ev = base_events
            .get(pos)
            .copied()
            .unwrap_or(StopEventRt::NO_DATA);
        let primary_ev = primary_events
            .get(pos)
            .copied()
            .unwrap_or(StopEventRt::NO_DATA);
        let base_prov = base_provs.and_then(|v| v.get(pos));
        let primary_prov = primary_provs.and_then(|v| v.get(pos));
        let base_ts = base_prov.and_then(|p| p.obs_ts).or(base_rt.update_ts);
        let primary_ts = primary_prov.and_then(|p| p.obs_ts).or(primary_rt.update_ts);

        let mut winner = choose_stop_winner(base_ev.state, base_ts, primary_ev.state, primary_ts);
        let primary_is_auth = is_authoritative_primary_source(primary_prov, primary_default);
        if winner == StopWinner::Base
            && primary_is_auth
            && !primary_ev.is_unavailable()
            && primary_ev.state != RealtimeState::NoData
            && !base_ev.is_unavailable()
            && base_ev.state != RealtimeState::NoData
            && let (Some(bt), Some(pt)) = (base_ts, primary_ts)
        {
            let age_sec = bt.get().saturating_sub(pt.get());
            let sticky_hit = age_sec <= PRIMARY_DELAY_STICKY_SEC;
            let early_guard_hit = age_sec <= PRIMARY_EARLY_GUARD_SEC
                && is_primary_non_early(primary_ev)
                && has_suspicious_early(base_ev);
            if sticky_hit || early_guard_hit {
                winner = StopWinner::Primary;
            }
        }
        let primary_is_stale = is_primary_stale(base_ts, primary_ts);
        let mut ev = match winner {
            StopWinner::Primary => {
                let mut chosen = primary_ev;
                // Preserve missing half-event delays, uncertainty, and track_changed
                // from an active base stop so /departures- or /arrivals-only updates
                // never erase the complementary half-event. Do not backfill suspicious
                // early (< -180s) base half-events onto an authoritative non-early primary.
                if !chosen.is_unavailable()
                    && !base_ev.is_unavailable()
                    && base_ev.state != RealtimeState::NoData
                {
                    let is_track_only = chosen.state == RealtimeState::TrackChanged
                        && primary_ev.arr_delay_sec.is_none()
                        && primary_ev.dep_delay_sec.is_none();
                    let block_early_backfill = primary_is_auth && is_primary_non_early(primary_ev);
                    let safe_base_arr = base_ev
                        .arr_delay_sec
                        .filter(|&d| !block_early_backfill || d >= BASE_SUSPICIOUS_EARLY_SEC);
                    let safe_base_dep = base_ev
                        .dep_delay_sec
                        .filter(|&d| !block_early_backfill || d >= BASE_SUSPICIOUS_EARLY_SEC);
                    chosen.arr_delay_sec = chosen.arr_delay_sec.or(safe_base_arr);
                    chosen.dep_delay_sec = chosen.dep_delay_sec.or(safe_base_dep);
                    chosen.uncertainty_sec = chosen.uncertainty_sec.or(base_ev.uncertainty_sec);
                    chosen.track_changed |= base_ev.track_changed;
                    if is_track_only {
                        chosen.state = match (chosen.arr_delay_sec, chosen.dep_delay_sec) {
                            (None, None) => RealtimeState::TrackChanged,
                            (a, d) => StopEventRt::from_delays(a, d).state,
                        };
                        chosen.track_changed = true;
                    }
                }
                chosen
            }
            StopWinner::Base => {
                let mut chosen = base_ev;
                if !chosen.is_unavailable()
                    && !primary_ev.is_unavailable()
                    && primary_ev.state != RealtimeState::NoData
                {
                    if !primary_is_stale {
                        chosen.arr_delay_sec = chosen.arr_delay_sec.or(primary_ev.arr_delay_sec);
                        chosen.dep_delay_sec = chosen.dep_delay_sec.or(primary_ev.dep_delay_sec);
                        chosen.uncertainty_sec =
                            chosen.uncertainty_sec.or(primary_ev.uncertainty_sec);
                        chosen.track_changed |= primary_ev.track_changed;
                    } else if !chosen.track_changed && primary_ev.track_changed {
                        // A fresher base without platform telemetry (e.g. gtfs.de,
                        // which has no track_override at `pos`) or reporting the
                        // exact same platform label (e.g. SIRI without
                        // platformSchedule) must not wipe out primary's
                        // track_changed flag.
                        let pos_u32 = pos as u32;
                        let base_track = base_rt
                            .track_overrides
                            .iter()
                            .find(|(p, _)| *p == pos_u32)
                            .map(|(_, s)| s.trim())
                            .filter(|s| !s.is_empty());
                        let primary_track = primary_rt
                            .track_overrides
                            .iter()
                            .find(|(p, _)| *p == pos_u32)
                            .map(|(_, s)| s.trim())
                            .filter(|s| !s.is_empty());
                        if base_track.is_none() || base_track == primary_track {
                            chosen.track_changed = true;
                        }
                    }
                }
                chosen
            }
        };
        if ev.is_unavailable() {
            ev.arr_delay_sec = None;
            ev.dep_delay_sec = None;
        }
        merged_events.push(ev);

        let chosen_prov = match winner {
            StopWinner::Primary => match primary_prov {
                Some(p) if !p.is_empty() => p.clone(),
                _ => {
                    let (source_id, license_tag) = primary_default.cloned().unwrap_or((None, None));
                    StopProvenance {
                        obs_ts: primary_ts,
                        source_id,
                        license_tag,
                    }
                }
            },
            StopWinner::Base => match base_prov {
                Some(p) if !p.is_empty() => p.clone(),
                _ => {
                    let (source_id, license_tag) = base_default.cloned().unwrap_or((None, None));
                    StopProvenance {
                        obs_ts: base_ts,
                        source_id,
                        license_tag,
                    }
                }
            },
        };
        if !chosen_prov.is_empty() {
            any_prov = true;
        }
        merged_provs.push(chosen_prov);
    }

    suppress_bogus_interior_dips(&mut merged_events, sched_stops);
    suppress_non_causal_early_arrivals(&mut merged_events, sched_stops);
    let state = derive_trip_state(&merged_events, &track_overrides);
    let trip = TripRt {
        // Explicit stop_events are now populated; keep trip_delay_sec = None so
        // per-stop None values never leak a stale trip-level delay.
        trip_delay_sec: None,
        state,
        stop_events: merged_events,
        update_ts,
        track_overrides,
        dep_track_overrides,
        arr_track_overrides,
        platform_ifopt_overrides,
        coupling_hints,
        vehicle_sequence_available,
        train_number_override,
        coupled_train_numbers,
        train_number_provenance,
        track_override_provenance,
    };
    (trip, any_prov.then_some(merged_provs))
}

/// Runs [`suppress_bogus_interior_dips`] and [`suppress_non_causal_early_arrivals`]
/// on a single trip's `stop_events` and recomputes `state` (clearing stale
/// `trip_delay_sec` so it cannot resurrect a repaired stop's delay) when any
/// stop is repaired (zero-allocation fast path when no repair is needed).
pub fn sanitize_trip_rt(tt: &Timetable, tidx: TripIdx, tr: &mut TripRt) -> u64 {
    if tr.stop_events.is_empty() || tr.state.is_unavailable() {
        return 0;
    }
    let sched_stops = tt.stop_times_of_trip(tidx);
    let repaired = suppress_bogus_interior_dips(&mut tr.stop_events, sched_stops).saturating_add(
        suppress_non_causal_early_arrivals(&mut tr.stop_events, sched_stops),
    );
    if repaired > 0 {
        tr.trip_delay_sec = None;
        tr.state = derive_trip_state(&tr.stop_events, &tr.track_overrides);
    }
    repaired
}

/// Drops negative (`< 0s`) stop arrival delays that violate physical causality
/// against the preceding observed stop's effective departure (e.g. `RE1 11sak`
/// arriving Köln Hbf at `-9.28m`, 6 minutes before departing Köln Messe/Deutz),
/// as well as bogus default `0s` final-terminus arr-only arrivals that lag
/// behind the preceding observed departure by at least
/// [`INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC`] (`8 min`, e.g. `RE90 4gj8`).
/// Zero-allocation single pass; resets at `Cancelled`/`Skipped` boundaries.
pub fn suppress_non_causal_early_arrivals(
    stop_events: &mut [StopEventRt],
    sched_stops: &[StopTime],
) -> u64 {
    let n = stop_events.len();
    if n < 2 || sched_stops.len() < n {
        return 0;
    }
    let mut prev_dep_pair: Option<(i64, i64)> = None; // (sched_dep, eff_dep)
    let mut repaired = 0u64;
    for (i, (ev, st)) in stop_events.iter_mut().zip(sched_stops.iter()).enumerate() {
        if ev.is_unavailable() {
            prev_dep_pair = None;
            continue;
        }
        let non_causal_neg = matches!(ev.arr_delay_sec, Some(ad) if ad < 0)
            && prev_dep_pair.is_some_and(|(prev_sched_dep, prev_eff_dep)| {
                let ad = ev.arr_delay_sec.unwrap_or(0);
                prev_sched_dep <= st.arr.get()
                    && st.arr.get().saturating_add(i64::from(ad)) < prev_eff_dep
            });
        let non_causal_terminus_zero = i + 1 == n
            && ev.arr_delay_sec == Some(0)
            && ev.dep_delay_sec.is_none()
            && prev_dep_pair.is_some_and(|(prev_sched_dep, prev_eff_dep)| {
                prev_sched_dep <= st.arr.get()
                    && prev_eff_dep.saturating_sub(st.arr.get())
                        >= i64::from(INTERIOR_DIP_ZERO_HALF_MIN_REF_DELAY_SEC)
            });
        if non_causal_neg || non_causal_terminus_zero {
            let prev_state = ev.state;
            let tc = ev.track_changed;
            let unc = ev.uncertainty_sec;
            let mut next_ev = StopEventRt::from_delays(None, ev.dep_delay_sec);
            next_ev.track_changed = tc;
            if next_ev.state == RealtimeState::NoData {
                if matches!(
                    prev_state,
                    RealtimeState::Added | RealtimeState::Duplicated | RealtimeState::TrackChanged
                ) {
                    next_ev.state = prev_state;
                    next_ev.uncertainty_sec = unc;
                } else if tc {
                    next_ev.state = RealtimeState::TrackChanged;
                    next_ev.uncertainty_sec = unc;
                }
            } else {
                next_ev.uncertainty_sec = unc;
            }
            *ev = next_ev;
            repaired = repaired.saturating_add(1);
        }
        if ev.state != RealtimeState::NoData
            && let Some(dep_d) = ev
                .dep_delay_sec
                .or_else(|| ev.arr_delay_sec.filter(|_| st.dep.get() <= st.arr.get()))
        {
            prev_dep_pair = Some((st.dep.get(), st.dep.get().saturating_add(i64::from(dep_d))));
        }
    }
    repaired
}

/// Sanitizes every non-unavailable trip in `overlay` using
/// [`sanitize_trip_rt`] (reused by `Failover` / `PrimaryOnly` / circuit-open
/// serving paths that bypass [`merge_rt_overlays`]).
pub fn sanitize_overlay(tt: &Timetable, overlay: &mut RtOverlay) -> u64 {
    let mut total = 0u64;
    for (&tidx, tr) in &mut overlay.trips {
        total = total.saturating_add(sanitize_trip_rt(tt, tidx, tr));
    }
    total
}

/// Merges `base` (fallback) and `primary` (higher-precedence) realtime overlays
/// against an immutable [`Timetable`], returning a new overlay with `generation`
/// and a rebuilt dense fast-lookup index.
///
/// # Critical invariant
///
/// [`TripRt::event_at`] stops falling back to `trip_delay_sec` once
/// `stop_events` is non-empty. Whenever a trip has `stop_events.is_empty()` and
/// `trip_delay_sec: Some(d)`, this function expands `stop_events` across all
/// `tt.stop_times_of_trip(tidx).len()` stops **before** patching the other
/// overlay's stops so unreported stops never lose their trip-level delay.
///
/// # Precedence & tie-breaking rules
///
/// 1. **Per-stop observations (`stop_events`):**
///    - Real observations (`Scheduled`, `Delayed`, `Early`, `Added`,
///      `Duplicated`, `TrackChanged`) and unavailable states (`Cancelled`,
///      `Skipped`) always beat `NoData`. An empty/`NoData` `primary` stop never
///      clobbers a real delay or cancellation in `base`.
///    - When both sides have non-`NoData` observations at a stop, effective
///      timestamps (`stop_provenance.obs_ts.or(trip.update_ts)`) decide:
///      - **Reinstatement:** if `base` is `Cancelled`/`Skipped` and `primary` is
///        a concrete non-unavailable observation, `primary` reinstates the stop
///        only when strictly newer (`primary_ts > base_ts`) or when `primary` is
///        timestamped and `base` is not. Exact ties and untimestamped updates
///        preserve the cancellation.
///      - **Active updates:** newer timestamp wins; `primary` wins exact ties.
///        If only one side is timestamped, the timestamped side wins. If neither
///        side is timestamped, `primary` wins except that a `Cancelled`/`Skipped`
///        `base` is preserved against a non-unavailable `primary`.
///    - Platform-change-only (`TrackChanged` with no delays) events preserve
///      existing active stop delays while setting `track_changed = true`.
///      A fresher `base` that lacks a track override at a stop (e.g. `gtfs.de`)
///      or reports the same platform label does not erase `primary`'s
///      `track_changed = true`; a fresher conflicting track override wins.
/// 2. **Track overrides:** merged by stop position (`u32`); `primary` wins per
///    position for non-empty labels; output is sorted by stop position.
/// 3. **`added_trips`:** preserves both overlays, deduplicating by
///    [`AddedTripSignature`] (`primary` wins duplicates), and rebuilds
///    `added_by_signature`.
/// 4. **`feed_meta`:** preserves all unique `(feed_id, payload_sha256)` entries
///    so every upstream feed hash and `license_tag` is retained.
/// 5. **Handles both open-only merges (`gtfs.de` + `siri`) and gated overlays
///    (`open_base` + `openboards`).** For open-only pipelines, prefer
///    [`merge_open_rt_overlays`]. Trips present in only one overlay preserve
///    that overlay's existing `stop_provenance` without allocating defaults
///    (license gating stays enforced via `feed_meta`); producers needing
///    per-stop provenance on untouched trips should populate it directly.
pub fn merge_rt_overlays(
    tt: &Timetable,
    base: &RtOverlay,
    primary: &RtOverlay,
    generation: u64,
) -> RtOverlay {
    let base_default = default_feed_provenance(base);
    let primary_default = default_feed_provenance(primary);

    let mut trips = HashMap::with_capacity(base.trips.len() + primary.trips.len());
    let mut stop_provenance: HashMap<TripIdx, Vec<StopProvenance>> = HashMap::new();

    for (&tidx, base_rt) in &base.trips {
        if let Some(primary_rt) = primary.trips.get(&tidx) {
            let sched_stops = tt.stop_times_of_trip(tidx);
            let (merged_rt, merged_provs) = merge_trip_rt(
                sched_stops,
                base_rt,
                base.stop_provenance.get(&tidx).map(Vec::as_slice),
                base_default.as_ref(),
                primary_rt,
                primary.stop_provenance.get(&tidx).map(Vec::as_slice),
                primary_default.as_ref(),
            );
            trips.insert(tidx, merged_rt);
            if let Some(provs) = merged_provs {
                stop_provenance.insert(tidx, provs);
            }
        } else {
            let mut cloned = base_rt.clone();
            sanitize_trip_rt(tt, tidx, &mut cloned);
            trips.insert(tidx, cloned);
            if let Some(provs) = base.stop_provenance.get(&tidx) {
                stop_provenance.insert(tidx, provs.clone());
            }
        }
    }

    for (&tidx, primary_rt) in &primary.trips {
        if !base.trips.contains_key(&tidx) {
            let mut cloned = primary_rt.clone();
            sanitize_trip_rt(tt, tidx, &mut cloned);
            trips.insert(tidx, cloned);
            if let Some(provs) = primary.stop_provenance.get(&tidx) {
                stop_provenance.insert(tidx, provs.clone());
            }
        }
    }

    let (added_trips, added_by_signature) =
        merge_added_trips(&base.added_trips, &primary.added_trips);
    let feed_meta = merge_feed_meta(&base.feed_meta, &primary.feed_meta);
    let snapshot_ts = match (base.snapshot_ts, primary.snapshot_ts) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };

    let merge_skip_maps = |a: &HashMap<TripIdx, Vec<u32>>,
                           b: &HashMap<TripIdx, Vec<u32>>,
                           is_dep: bool|
     -> HashMap<TripIdx, Vec<u32>> {
        let mut out: HashMap<TripIdx, Vec<u32>> = HashMap::new();
        for src in [a, b] {
            for (&tidx, stops) in src {
                let Some(merged_rt) = trips.get(&tidx) else {
                    continue;
                };
                if merged_rt.state.is_unavailable() {
                    continue;
                }
                for &p in stops {
                    let ev_running = merged_rt.stop_events.get(p as usize).is_some_and(|ev| {
                        !ev.is_unavailable()
                            && if is_dep {
                                ev.dep_delay_sec.is_some()
                            } else {
                                ev.arr_delay_sec.is_some()
                            }
                    });
                    if ev_running {
                        continue;
                    }
                    let entry = out.entry(tidx).or_default();
                    if !entry.contains(&p) {
                        entry.push(p);
                    }
                }
            }
        }
        out
    };
    let dep_skipped_stops =
        merge_skip_maps(&base.dep_skipped_stops, &primary.dep_skipped_stops, true);
    let arr_skipped_stops =
        merge_skip_maps(&base.arr_skipped_stops, &primary.arr_skipped_stops, false);

    let mut merged = RtOverlay {
        snapshot_ts,
        generation,
        trips,
        added_trips,
        added_by_signature,
        feed_meta,
        stop_provenance,
        dep_skipped_stops,
        arr_skipped_stops,
        has_rt_bits: Vec::new(),
    };
    merged.rebuild_fast_index(tt.n_trips());
    merged
}

/// Open-only wrapper around [`merge_rt_overlays`] (e.g. `gtfs.de` + `siri`).
///
/// Rejects either input if it carries `commercial_gated` metadata so gated data
/// can never contaminate an open-base overlay.
pub fn merge_open_rt_overlays(
    tt: &Timetable,
    base: &RtOverlay,
    primary: &RtOverlay,
    generation: u64,
) -> CoreResult<RtOverlay> {
    if base.contains_commercial_gated() || primary.contains_commercial_gated() {
        return Err(RtrError::InvalidLicense {
            tag: COMMERCIAL_GATED_TAG.to_string(),
            reason: "commercial_gated overlay cannot be merged into an open-only base".to_string(),
        });
    }
    Ok(merge_rt_overlays(tt, base, primary, generation))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn empty_overlay_defaults_to_no_data() {
        let ov = RtOverlay::empty();
        assert_eq!(ov.trip_state(TripIdx(0)), RealtimeState::NoData);
        assert_eq!(ov.stop_event(TripIdx(0), 0), StopEventRt::NO_DATA);
        assert_eq!(ov.arr_delay_sec(TripIdx(0), 0), None);
        assert_eq!(ov.dep_delay_sec(TripIdx(0), 0), None);
        assert!(!ov.is_unavailable(TripIdx(0), 0));
    }

    #[test]
    fn stop_event_derives_state_and_rt_epoch_separately() {
        let sched = SchedEpoch::from_utc(1_766_398_800);
        let delayed = StopEventRt::from_delays(Some(120), Some(120));
        assert_eq!(delayed.state, RealtimeState::Delayed(120));
        assert_eq!(
            delayed.rt_dep(sched),
            Some(RtEpoch::from_utc(1_766_398_920))
        );
        assert_eq!(sched.get(), 1_766_398_800);

        let early = StopEventRt::from_delays(Some(-60), Some(-60));
        assert_eq!(early.state, RealtimeState::Early(-60));
        assert_eq!(early.rt_arr(sched), Some(RtEpoch::from_utc(1_766_398_740)));
    }

    #[test]
    fn unavailable_stop_event_does_not_fall_back_to_trip_delay() {
        let mut ov = RtOverlay::empty();
        let trip = TripIdx(7);
        ov.set_trip(
            trip,
            TripRt {
                state: RealtimeState::Delayed(300),
                trip_delay_sec: Some(300),
                stop_events: vec![
                    StopEventRt::from_delays(Some(120), Some(180)),
                    StopEventRt {
                        state: RealtimeState::Skipped,
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        uncertainty_sec: None,
                        track_changed: false,
                    },
                    StopEventRt {
                        state: RealtimeState::Cancelled,
                        arr_delay_sec: Some(60),
                        dep_delay_sec: Some(60),
                        uncertainty_sec: None,
                        track_changed: false,
                    },
                    StopEventRt::NO_DATA,
                ],
                track_overrides: Vec::new(),
                update_ts: None,
                ..TripRt::NO_DATA
            },
        );
        // Normal event with explicit delays uses its own values.
        assert_eq!(ov.arr_delay_sec(trip, 0), Some(120));
        assert_eq!(ov.dep_delay_sec(trip, 0), Some(180));
        // Skipped and Cancelled events MUST return None, never trip_delay_sec or stale delays.
        assert_eq!(ov.arr_delay_sec(trip, 1), None);
        assert_eq!(ov.dep_delay_sec(trip, 1), None);
        assert_eq!(ov.arr_delay_sec(trip, 2), None);
        assert_eq!(ov.dep_delay_sec(trip, 2), None);
        // Explicit NO_DATA event MUST return None rather than masking with trip_delay_sec.
        assert_eq!(ov.arr_delay_sec(trip, 3), None);
        assert_eq!(ov.dep_delay_sec(trip, 3), None);

        // Unavailable StopEventRt::rt_arr/rt_dep MUST return None even if delays are populated.
        let sched = SchedEpoch::from_utc(1_766_398_800);
        let skipped = StopEventRt {
            state: RealtimeState::Skipped,
            arr_delay_sec: Some(60),
            dep_delay_sec: Some(60),
            uncertainty_sec: None,
            track_changed: false,
        };
        assert_eq!(skipped.rt_arr(sched), None);
        assert_eq!(skipped.rt_dep(sched), None);

        // Cancelled trip with non-empty stop_events and trip_delay_sec returns None everywhere.
        let cancelled = TripIdx(8);
        ov.set_trip(
            cancelled,
            TripRt {
                state: RealtimeState::Cancelled,
                trip_delay_sec: Some(600),
                stop_events: vec![StopEventRt::from_delays(Some(120), Some(180))],
                track_overrides: Vec::new(),
                update_ts: None,
                ..TripRt::NO_DATA
            },
        );
        assert_eq!(ov.arr_delay_sec(cancelled, 0), None);
        assert_eq!(ov.dep_delay_sec(cancelled, 0), None);

        // Trip with empty stop_events (unreported stops) falls back to trip_delay_sec.
        let trip_only = TripIdx(9);
        ov.set_trip(
            trip_only,
            TripRt {
                state: RealtimeState::Delayed(240),
                trip_delay_sec: Some(240),
                stop_events: Vec::new(),
                track_overrides: Vec::new(),
                update_ts: None,
                ..TripRt::NO_DATA
            },
        );
        assert_eq!(ov.arr_delay_sec(trip_only, 0), Some(240));
        assert_eq!(ov.dep_delay_sec(trip_only, 0), Some(240));
    }

    #[test]
    fn counts_skipped_stop_events_and_excludes_cancelled_trips() {
        let mut ov = RtOverlay::empty();
        assert_eq!(ov.count_cancelled(), 0);
        assert_eq!(ov.count_skipped_stop_events(), 0);
        assert_eq!(ov.count_trips_with_skipped_stops(), 0);

        let skipped = StopEventRt {
            state: RealtimeState::Skipped,
            arr_delay_sec: None,
            dep_delay_sec: None,
            track_changed: false,
            uncertainty_sec: None,
        };
        let stop_cancelled = StopEventRt {
            state: RealtimeState::Cancelled,
            arr_delay_sec: None,
            dep_delay_sec: None,
            track_changed: false,
            uncertainty_sec: None,
        };

        // Active delayed trip with 2 skipped stops and 1 normal stop.
        ov.set_trip(
            TripIdx(1),
            TripRt {
                state: RealtimeState::Delayed(120),
                trip_delay_sec: Some(120),
                stop_events: vec![
                    skipped,
                    StopEventRt::from_delays(Some(120), Some(120)),
                    skipped,
                ],
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        // Second non-cancelled trip with 1 skipped stop.
        ov.set_trip(
            TripIdx(2),
            TripRt {
                state: RealtimeState::NoData,
                trip_delay_sec: None,
                stop_events: vec![skipped, StopEventRt::NO_DATA],
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        // Non-cancelled trip without skipped stops (only stop-level Cancelled / NoData).
        ov.set_trip(
            TripIdx(3),
            TripRt {
                state: RealtimeState::Scheduled,
                trip_delay_sec: None,
                stop_events: vec![stop_cancelled, StopEventRt::NO_DATA],
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        // Trip-level Cancelled trip carrying Skipped stop events must NOT be double-counted.
        ov.set_trip(
            TripIdx(4),
            TripRt {
                state: RealtimeState::Cancelled,
                trip_delay_sec: None,
                stop_events: vec![skipped, skipped],
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );

        assert_eq!(ov.count_cancelled(), 1);
        assert_eq!(ov.count_skipped_stop_events(), 3);
        assert_eq!(ov.count_trips_with_skipped_stops(), 2);
    }

    #[test]
    fn fast_index_stays_consistent_on_set_trip() {
        let mut ov = RtOverlay::empty();
        ov.rebuild_fast_index(128);
        assert!(!ov.contains_trip(TripIdx(5)));
        assert_eq!(ov.arr_delay_sec(TripIdx(5), 0), None);
        assert_eq!(ov.dep_delay_sec(TripIdx(5), 0), None);
        assert!(!ov.is_unavailable(TripIdx(5), 0));

        let rt = TripRt {
            state: RealtimeState::Delayed(180),
            trip_delay_sec: Some(180),
            stop_events: Vec::new(),
            update_ts: None,
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        };
        // In-bounds mutation updates bitset.
        ov.set_trip(TripIdx(5), rt.clone());
        assert!(ov.contains_trip(TripIdx(5)));
        assert_eq!(ov.arr_delay_sec(TripIdx(5), 0), Some(180));
        assert_eq!(ov.dep_delay_sec(TripIdx(5), 0), Some(180));

        // Out-of-bounds mutation clears bitset and safely falls back to HashMap.
        ov.set_trip(TripIdx(500), rt);
        assert!(ov.contains_trip(TripIdx(5)));
        assert!(ov.contains_trip(TripIdx(500)));
        assert_eq!(ov.arr_delay_sec(TripIdx(500), 0), Some(180));
    }

    fn make_feed_meta(feed_id: &str, sha: &str, license_tag: Option<&str>, ts: i64) -> FeedRtMeta {
        FeedRtMeta {
            feed_id: FeedId::new(feed_id).unwrap(),
            feed_idx: None,
            feed_timestamp: Some(EpochSec::new(ts)),
            last_fetched_ts: EpochSec::new(ts),
            last_entity_change_ts: EpochSec::new(ts),
            payload_sha256: sha.to_string(),
            entity_count: 1,
            matched_trips: 1,
            unmatched_entities: 0,
            added_trips: 0,
            cancelled_trips: 0,
            license_tag: license_tag.map(str::to_string),
        }
    }

    fn build_4stop_timetable() -> Timetable {
        use crate::builder::{RawLine, RawStop, RawTrip, TimetableBuilder};
        use crate::model::{LocationKind, TransferPolicy};
        use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("de_delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "sha_tt".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mut stops = Vec::new();
        for i in 0..4u32 {
            let sid = StopId::new(format!("S{i}")).unwrap();
            let idx = b
                .add_stop(RawStop {
                    feed,
                    id: sid,
                    name: format!("Stop {i}"),
                    lat: 50.0 + f64::from(i) * 0.01,
                    lon: 8.6,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: Some("1".to_string()),
                    global_ref: None,
                })
                .unwrap();
            stops.push(idx);
        }
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("L1").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 100".to_string(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let base_ts = 1_766_398_800i64;
        let stop_times = stops
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let t = base_ts + (i as i64) * 600;
                (
                    s,
                    StopTime {
                        arr: SchedEpoch::from_utc(t),
                        dep: SchedEpoch::from_utc(t + 60),
                        seq: i as u32,
                        pickup: true,
                        drop_off: true,
                    },
                )
            })
            .collect();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("T0").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2025, 12, 22).unwrap(),
            short_name: "ICE 100".to_string(),
            headsign: "Berlin".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times,
        });
        b.build().unwrap()
    }

    fn make_added_trip(feed: &str, trip_id: &str, first_dep: i64, delay: i32) -> AddedTrip {
        AddedTrip {
            rt_trip_id: TripId::new(trip_id).unwrap(),
            feed: FeedId::new(feed).unwrap(),
            signature: AddedTripSignature {
                service_date: NaiveDate::from_ymd_opt(2025, 12, 22).unwrap(),
                service_class: "ICE".to_string(),
                line_token: "ICE100".to_string(),
                origin_stop: StopId::new("S0").unwrap(),
                dest_stop: StopId::new("S3").unwrap(),
                first_dep: SchedEpoch::from_utc(first_dep),
            },
            line: None,
            stops: vec![StopIdx(0), StopIdx(3)],
            sched_times: Vec::new(),
            rt_events: vec![StopEventRt::from_delays(Some(delay), Some(delay)); 2],
            state: RealtimeState::Delayed(delay),
            matched_static: None,
        }
    }

    #[test]
    fn merge_expands_trip_level_delay_before_patching_single_hub_stop() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);
        assert_eq!(tt.stop_times_of_trip(tidx).len(), 4);

        let mut base = RtOverlay::empty();
        base.snapshot_ts = Some(EpochSec::new(1000));
        base.feed_meta.push(make_feed_meta(
            "gtfs_de",
            "sha_base_111",
            Some("cc_by_sa_4"),
            1000,
        ));
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(300),
                state: RealtimeState::Delayed(300),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: vec![(1, "4".to_string()), (2, "9".to_string())],
                ..TripRt::NO_DATA
            },
        );

        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(1060));
        primary.feed_meta.push(make_feed_meta(
            "openboards",
            "sha_primary_222",
            Some("commercial_gated"),
            1060,
        ));
        primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(420),
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(Some(420), Some(480)),
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1060)),
                track_overrides: vec![(2, "7".to_string()), (3, "12".to_string())],
                ..TripRt::NO_DATA
            },
        );

        let merged = merge_rt_overlays(&tt, &base, &primary, 9);
        assert_eq!(merged.generation, 9);
        assert_eq!(merged.snapshot_ts, Some(EpochSec::new(1060)));
        assert!(merged.contains_commercial_gated());
        assert!(!base.contains_commercial_gated());
        assert!(primary.contains_commercial_gated());

        // Non-hub stops MUST retain +300 s after expansion; hub stop 2 uses primary.
        assert_eq!(merged.arr_delay_sec(tidx, 0), Some(300));
        assert_eq!(merged.dep_delay_sec(tidx, 0), Some(300));
        assert_eq!(merged.arr_delay_sec(tidx, 1), Some(300));
        assert_eq!(merged.dep_delay_sec(tidx, 1), Some(300));
        assert_eq!(merged.arr_delay_sec(tidx, 2), Some(420));
        assert_eq!(merged.dep_delay_sec(tidx, 2), Some(480));
        assert_eq!(merged.arr_delay_sec(tidx, 3), Some(300));
        assert_eq!(merged.dep_delay_sec(tidx, 3), Some(300));

        // Track overrides merge cleanly with primary winning stop 2.
        assert_eq!(merged.live_track_at(tidx, 1), Some("4"));
        assert_eq!(merged.live_track_at(tidx, 2), Some("7"));
        assert_eq!(merged.live_track_at(tidx, 3), Some("12"));

        // Both feed_meta hashes preserved.
        assert_eq!(merged.feed_meta.len(), 2);
        assert!(
            merged
                .feed_meta
                .iter()
                .any(|m| m.payload_sha256 == "sha_base_111")
        );
        assert!(
            merged
                .feed_meta
                .iter()
                .any(|m| m.payload_sha256 == "sha_primary_222")
        );

        // Per-stop provenance distinguishes base vs primary.
        assert_eq!(
            merged
                .stop_provenance_at(tidx, 0)
                .and_then(|p| p.license_tag.as_deref()),
            Some("cc_by_sa_4")
        );
        assert_eq!(
            merged
                .stop_provenance_at(tidx, 2)
                .and_then(|p| p.license_tag.as_deref()),
            Some("commercial_gated")
        );

        // Fast index rebuilt cleanly.
        assert!(merged.contains_trip(tidx));
        assert!(!merged.contains_trip(TripIdx(1)));
        assert_eq!(merged.has_rt_bits.len(), tt.n_trips().div_ceil(64));

        // merge_open_rt_overlays must reject gated primary.
        assert!(merge_open_rt_overlays(&tt, &base, &primary, 10).is_err());
    }

    #[test]
    fn merge_reinstates_stale_cancel_and_rejects_older_or_no_data_primary() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        // 1. Fresher primary REAL observation reinstates stale base cancel.
        let mut base = RtOverlay::empty();
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Cancelled,
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut fresher_primary = RtOverlay::empty();
        fresher_primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(180),
                stop_events: vec![
                    StopEventRt::from_delays(Some(180), Some(180)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1200)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let reinstated = merge_rt_overlays(&tt, &base, &fresher_primary, 2);
        assert_eq!(reinstated.trip_state(tidx), RealtimeState::Delayed(180));
        assert_eq!(reinstated.dep_delay_sec(tidx, 0), Some(180));
        assert!(reinstated.is_unavailable(tidx, 1));

        // 2. Older primary does NOT reinstate cancel or clobber fresher base delay.
        let mut stale_primary = RtOverlay::empty();
        stale_primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(900)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let still_cancelled = merge_rt_overlays(&tt, &base, &stale_primary, 3);
        assert_eq!(still_cancelled.trip_state(tidx), RealtimeState::Cancelled);
        assert!(still_cancelled.is_unavailable(tidx, 0));

        // 3. Per-stop obs_ts overrides older trip.update_ts for freshness.
        let mut obs_primary = RtOverlay::empty();
        obs_primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(0), Some(0)),
                ],
                update_ts: Some(EpochSec::new(950)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        for pos in 0..4 {
            obs_primary.set_stop_provenance(
                tidx,
                pos,
                StopProvenance {
                    obs_ts: Some(EpochSec::new(1500)),
                    source_id: Some(FeedId::new("siri").unwrap()),
                    license_tag: Some("cc_by_4".to_string()),
                },
            );
        }
        let obs_reinstated = merge_rt_overlays(&tt, &base, &obs_primary, 4);
        assert_eq!(obs_reinstated.trip_state(tidx), RealtimeState::Scheduled);
        assert_eq!(obs_reinstated.dep_delay_sec(tidx, 2), Some(0));

        // 4. Newer NoData primary does NOT clobber base delay.
        let mut base_delayed = RtOverlay::empty();
        base_delayed.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(240),
                state: RealtimeState::Delayed(240),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut nodata_primary = RtOverlay::empty();
        nodata_primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::NoData,
                stop_events: vec![StopEventRt::NO_DATA; 4],
                update_ts: Some(EpochSec::new(2000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let kept = merge_rt_overlays(&tt, &base_delayed, &nodata_primary, 5);
        assert_eq!(kept.dep_delay_sec(tidx, 0), Some(240));
        assert_eq!(kept.dep_delay_sec(tidx, 3), Some(240));
    }

    #[test]
    fn merge_open_overlays_preserves_added_trips_and_dedups_by_signature() {
        let tt = build_4stop_timetable();
        let mut base = RtOverlay::empty();
        base.feed_meta
            .push(make_feed_meta("gtfs_de", "sha_d", Some("cc_by_sa_4"), 100));
        let a_shared_old = make_added_trip("gtfs_de", "A1", 10_000, 60);
        let a_base_only = make_added_trip("gtfs_de", "A2", 20_000, 120);
        base.added_by_signature
            .insert(a_shared_old.signature.clone(), 0);
        base.added_trips.push(a_shared_old);
        base.added_by_signature
            .insert(a_base_only.signature.clone(), 1);
        base.added_trips.push(a_base_only);

        let mut primary = RtOverlay::empty();
        primary.feed_meta.push(make_feed_meta(
            "siri_has_a_name",
            "sha_s",
            Some("cc_by_4"),
            110,
        ));
        let a_shared_new = make_added_trip("siri_has_a_name", "A1_NEW", 10_000, 180);
        let a_prim_only = make_added_trip("siri_has_a_name", "A3", 30_000, 90);
        primary
            .added_by_signature
            .insert(a_shared_new.signature.clone(), 0);
        primary.added_trips.push(a_shared_new.clone());
        primary
            .added_by_signature
            .insert(a_prim_only.signature.clone(), 1);
        primary.added_trips.push(a_prim_only);

        let merged = merge_open_rt_overlays(&tt, &base, &primary, 7).unwrap();
        assert!(!merged.contains_commercial_gated());
        assert_eq!(merged.feed_meta.len(), 2);
        assert_eq!(merged.added_trips.len(), 3);
        let resolved = merged
            .find_added_by_signature(&a_shared_new.signature)
            .unwrap();
        assert_eq!(resolved.rt_trip_id.as_str(), "A1_NEW");
    }

    #[test]
    fn feed_meta_serde_defaults_license_tag_and_detects_gated() {
        use serde::de::value::MapDeserializer;

        // Prove StopProvenance #[serde(default)] deserializes from empty map.
        let empty_map: MapDeserializer<
            '_,
            std::vec::IntoIter<(&str, &str)>,
            serde::de::value::Error,
        > = MapDeserializer::new(Vec::<(&str, &str)>::new().into_iter());
        let sp = StopProvenance::deserialize(empty_map).unwrap();
        assert!(sp.is_empty());
        assert!(!sp.is_commercial_gated());

        let fm = make_feed_meta("gtfs_de", "abc", None, 1000);
        assert_eq!(fm.license_tag, None);
        assert!(!fm.is_commercial_gated());

        let mut ov = RtOverlay::empty();
        ov.feed_meta.push(fm);
        assert!(!ov.contains_commercial_gated());
        ov.feed_meta.push(make_feed_meta(
            "openboards",
            "def",
            Some("commercial_gated"),
            1001,
        ));
        assert!(ov.contains_commercial_gated());

        // Also gated via stop_provenance alone (even if feed_meta lacks gated tag).
        let mut ov_prov = RtOverlay::empty();
        ov_prov.set_stop_provenance(
            TripIdx(0),
            1,
            StopProvenance {
                obs_ts: Some(EpochSec::new(1002)),
                source_id: Some(FeedId::new("openboards").unwrap()),
                license_tag: Some("commercial_gated".to_string()),
            },
        );
        assert!(ov_prov.contains_commercial_gated());
    }

    #[test]
    fn merge_preserves_half_event_delays_and_uncertainty_and_track_changed() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        let mut base = RtOverlay::empty();
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(120),
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: Some(120),
                        dep_delay_sec: Some(120),
                        state: RealtimeState::Delayed(120),
                        track_changed: true,
                        uncertainty_sec: Some(30),
                    },
                    StopEventRt::from_delays(Some(100), Some(110)),
                    StopEventRt::from_delays(Some(90), None),
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );

        let mut primary = RtOverlay::empty();
        primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(180),
                stop_events: vec![
                    // /departures-only update: must retain base arrival, uncertainty, track_changed.
                    StopEventRt::from_delays(None, Some(180)),
                    // /arrivals-only update: must retain base departure.
                    StopEventRt::from_delays(Some(150), None),
                    // Non-stale complementary half-event when base wins (older primary below tests stale).
                    StopEventRt::from_delays(None, Some(200)),
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1100)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );

        let merged = merge_rt_overlays(&tt, &base, &primary, 2);
        assert_eq!(merged.arr_delay_sec(tidx, 0), Some(120));
        assert_eq!(merged.dep_delay_sec(tidx, 0), Some(180));
        let ev0 = merged.stop_event(tidx, 0);
        assert!(ev0.track_changed);
        assert_eq!(ev0.uncertainty_sec, Some(30));

        assert_eq!(merged.arr_delay_sec(tidx, 1), Some(150));
        assert_eq!(merged.dep_delay_sec(tidx, 1), Some(110));

        assert_eq!(merged.arr_delay_sec(tidx, 2), Some(90));
        assert_eq!(merged.dep_delay_sec(tidx, 2), Some(200));

        // Base wins when primary is stale; stale half-event must NOT backfill.
        let mut stale_primary = RtOverlay::empty();
        stale_primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(999),
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(None, Some(999)),
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(900)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let kept = merge_rt_overlays(&tt, &base, &stale_primary, 3);
        assert_eq!(kept.arr_delay_sec(tidx, 2), Some(90));
        assert_eq!(kept.dep_delay_sec(tidx, 2), None);
    }

    #[test]
    fn merge_track_overrides_respects_per_stop_freshness() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        let mut base = RtOverlay::empty();
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(2000)),
                track_overrides: vec![(1, "4".to_string()), (2, "9".to_string())],
                ..TripRt::NO_DATA
            },
        );
        // Primary is older overall (1500 < 2000), except stop 2 has fresher obs_ts (2500).
        let mut primary = RtOverlay::empty();
        primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1500)),
                track_overrides: vec![
                    (1, "STALE_11".to_string()),
                    (2, "7".to_string()),
                    (3, "12".to_string()),
                ],
                ..TripRt::NO_DATA
            },
        );
        primary.set_stop_provenance(
            tidx,
            2,
            StopProvenance {
                obs_ts: Some(EpochSec::new(2500)),
                source_id: None,
                license_tag: None,
            },
        );

        let merged = merge_rt_overlays(&tt, &base, &primary, 4);
        assert_eq!(merged.live_track_at(tidx, 1), Some("4"));
        assert_eq!(merged.live_track_at(tidx, 2), Some("7"));
        assert_eq!(merged.live_track_at(tidx, 3), Some("12"));

        // Untimestamped primary must NOT overwrite timestamped base track override.
        let mut unts_primary = RtOverlay::empty();
        unts_primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: vec![(1, "UNTS".to_string())],
                ..TripRt::NO_DATA
            },
        );
        let kept = merge_rt_overlays(&tt, &base, &unts_primary, 5);
        assert_eq!(kept.live_track_at(tidx, 1), Some("4"));
    }

    #[test]
    fn merge_expands_short_stop_events_and_scheduled_state_without_delay() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        // 1. Short stop_events (len=2 < 4) with trip_delay_sec=300 preserves +300 on stops 2..4
        //    and backfills missing dep half on stop 0.
        let mut base_short = RtOverlay::empty();
        base_short.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(300),
                state: RealtimeState::Delayed(300),
                stop_events: vec![
                    StopEventRt::from_delays(Some(240), None),
                    StopEventRt::from_delays(Some(270), Some(280)),
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut primary = RtOverlay::empty();
        primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(420),
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(Some(420), Some(420)),
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1100)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let merged = merge_rt_overlays(&tt, &base_short, &primary, 2);
        assert_eq!(merged.arr_delay_sec(tidx, 0), Some(240));
        assert_eq!(merged.dep_delay_sec(tidx, 0), Some(300));
        assert_eq!(merged.arr_delay_sec(tidx, 1), Some(270));
        assert_eq!(merged.dep_delay_sec(tidx, 1), Some(280));
        assert_eq!(merged.arr_delay_sec(tidx, 2), Some(420));
        assert_eq!(merged.arr_delay_sec(tidx, 3), Some(300));
        assert_eq!(merged.dep_delay_sec(tidx, 3), Some(300));

        // 2. Empty stop_events + trip_delay_sec: None + state: Scheduled preserves Scheduled.
        let mut base_sched = RtOverlay::empty();
        base_sched.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Scheduled,
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut primary_one = RtOverlay::empty();
        primary_one.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(60),
                stop_events: vec![
                    StopEventRt::from_delays(Some(60), Some(60)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1100)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let merged_sched = merge_rt_overlays(&tt, &base_sched, &primary_one, 3);
        assert_eq!(
            merged_sched.stop_event(tidx, 0).state,
            RealtimeState::Delayed(60)
        );
        assert_eq!(
            merged_sched.stop_event(tidx, 1).state,
            RealtimeState::Scheduled
        );
        assert_eq!(
            merged_sched.stop_event(tidx, 3).state,
            RealtimeState::Scheduled
        );
    }

    #[test]
    fn merge_preserves_primary_track_changed_when_base_is_newer_without_conflicting_track() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        // Fresher gtfs.de-like base (no platform overrides, track_changed=false).
        let mut base = RtOverlay::empty();
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(240),
                stop_events: vec![
                    StopEventRt::from_delays(Some(240), Some(240)),
                    StopEventRt::from_delays(Some(180), Some(180)),
                    StopEventRt::from_delays(Some(120), Some(120)),
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(2000)),
                track_overrides: vec![(1, "5".to_string()), (2, "17".to_string())],
                ..TripRt::NO_DATA
            },
        );

        // Slightly older OpenBoards primary (poll every 75-240s vs gtfs.de 15s):
        // - stop 0: base has NO track_override -> track_changed=true MUST survive.
        // - stop 1: base has SAME track "5" (e.g. SIRI without platformSchedule) -> MUST survive.
        // - stop 2: base has CONFLICTING newer track "17" vs stale "5" -> MUST NOT leak.
        let mut primary = RtOverlay::empty();
        primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(180),
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::TrackChanged,
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: Some(120),
                        dep_delay_sec: Some(120),
                        state: RealtimeState::Delayed(120),
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: Some(90),
                        dep_delay_sec: Some(90),
                        state: RealtimeState::Delayed(90),
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1900)),
                track_overrides: vec![
                    (0, "5".to_string()),
                    (1, "5".to_string()),
                    (2, "5".to_string()),
                ],
                ..TripRt::NO_DATA
            },
        );

        let merged = merge_rt_overlays(&tt, &base, &primary, 10);
        // Stop 0: base's fresher delay kept, live track "5" kept, track_changed preserved!
        assert_eq!(merged.dep_delay_sec(tidx, 0), Some(240));
        assert_eq!(merged.live_track_at(tidx, 0), Some("5"));
        assert!(merged.stop_event(tidx, 0).track_changed);

        // Stop 1: same live track "5" -> track_changed preserved!
        assert_eq!(merged.dep_delay_sec(tidx, 1), Some(180));
        assert_eq!(merged.live_track_at(tidx, 1), Some("5"));
        assert!(merged.stop_event(tidx, 1).track_changed);

        // Stop 2: newer conflicting base track "17" -> stale track_changed NOT leaked.
        assert_eq!(merged.dep_delay_sec(tidx, 2), Some(120));
        assert_eq!(merged.live_track_at(tidx, 2), Some("17"));
        assert!(!merged.stop_event(tidx, 2).track_changed);
    }

    #[test]
    fn merge_repairs_cross_feed_berlin_hbf_half_dip_and_preserves_partial_cancel_restart() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        // 1. Cross-feed split half-event: base has arr=+12m (dep=None) while
        //    primary fills dep=+89m and next=+89m -> merged repairs arr to +89m.
        let mut base_split = RtOverlay::empty();
        base_split.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(5340),
                stop_events: vec![
                    StopEventRt::from_delays(Some(5340), Some(5340)),
                    StopEventRt::from_delays(Some(720), None),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut primary_split = RtOverlay::empty();
        primary_split.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(5340),
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(None, Some(5340)),
                    StopEventRt::from_delays(Some(5340), Some(5340)),
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1100)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let merged_split = merge_rt_overlays(&tt, &base_split, &primary_split, 1);
        assert_eq!(merged_split.arr_delay_sec(tidx, 1), Some(5340));
        assert_eq!(merged_split.dep_delay_sec(tidx, 1), Some(5340));

        // 2. Newer primary /arrivals-only bogus arr=+12m overwrites base's +89m
        //    while dep stays +89m -> merged repairs arr back to +89m.
        let mut base_clean = RtOverlay::empty();
        base_clean.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(5340),
                stop_events: vec![
                    StopEventRt::from_delays(Some(5340), Some(5340)),
                    StopEventRt::from_delays(Some(5340), Some(5340)),
                    StopEventRt::from_delays(Some(5340), Some(5340)),
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut primary_bogus_arr = RtOverlay::empty();
        primary_bogus_arr.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(720),
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(Some(720), None),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1100)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let merged_repaired = merge_rt_overlays(&tt, &base_clean, &primary_bogus_arr, 2);
        assert_eq!(merged_repaired.arr_delay_sec(tidx, 1), Some(5340));
        assert_eq!(merged_repaired.dep_delay_sec(tidx, 1), Some(5340));

        // 3. Even when next stop (seq 2) is NoData, prev=+89m -> curr=12/89 still
        //    repairs curr_arr to +89m.
        let mut base_no_next = RtOverlay::empty();
        base_no_next.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(5340),
                stop_events: vec![
                    StopEventRt::from_delays(Some(5340), Some(5340)),
                    StopEventRt::from_delays(Some(720), Some(5340)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut primary_touch = RtOverlay::empty();
        primary_touch.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::NoData,
                stop_events: vec![StopEventRt::NO_DATA; 4],
                update_ts: Some(EpochSec::new(1100)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let merged_no_next = merge_rt_overlays(&tt, &base_no_next, &primary_touch, 3);
        assert_eq!(merged_no_next.arr_delay_sec(tidx, 1), Some(5340));
        assert_eq!(merged_no_next.dep_delay_sec(tidx, 1), Some(5340));

        // 4. Legitimate partial-cancel restart (ICE 10 jhlb Magdeburg Hbf style):
        //    prev stop is Skipped, restart stop has arr=0m / dep=+24m -> untouched!
        let mut base_restart = RtOverlay::empty();
        base_restart.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(1440),
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::Skipped,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt::from_delays(Some(0), Some(1440)),
                    StopEventRt::from_delays(Some(1440), Some(1440)),
                    StopEventRt::from_delays(Some(1440), Some(1440)),
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let merged_restart = merge_rt_overlays(&tt, &base_restart, &primary_touch, 4);
        assert_eq!(merged_restart.arr_delay_sec(tidx, 1), Some(0));
        assert_eq!(merged_restart.dep_delay_sec(tidx, 1), Some(1440));
    }

    #[test]
    fn clears_divergent_terminus_dep_delay_on_zero_dwell_final_stop() {
        use crate::builder::{RawLine, RawStop, RawTrip, TimetableBuilder};
        use crate::model::{LocationKind, TransferPolicy};
        use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("gtfs_de").unwrap(),
                OpenLicense::CcBy4,
                None,
                "sha_tt".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mut stops = Vec::new();
        for i in 0..4u32 {
            stops.push(
                b.add_stop(RawStop {
                    feed,
                    id: StopId::new(format!("BS{i}")).unwrap(),
                    name: format!("Stop {i}"),
                    lat: 47.55 + f64::from(i) * 0.01,
                    lon: 7.59,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap(),
            );
        }
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE12").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 12".to_string(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let base_ts = 1_766_398_800i64;
        let stop_times = stops
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let t = base_ts + (i as i64) * 600;
                // Final terminus stop (i == 3, Basel SBB) has sched_arr == sched_dep.
                let dwell = if i == 3 { 0 } else { 60 };
                (
                    s,
                    StopTime {
                        arr: SchedEpoch::from_utc(t),
                        dep: SchedEpoch::from_utc(t + dwell),
                        seq: i as u32,
                        pickup: i != 3,
                        drop_off: i != 0,
                    },
                )
            })
            .collect();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("T_BASEL").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 23).unwrap(),
            short_name: "ICE 12".to_string(),
            headsign: "Basel SBB".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times,
        });
        let tt = b.build().unwrap();
        let tidx = TripIdx(0);
        let sched_stops = tt.stop_times_of_trip(tidx);

        // 1. ICE 12 (15a6v) Basel SBB: arr=+1m (60s), dep=+20m (1200s), dwell=0m.
        let mut ev_ice12 = vec![
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(-120), Some(0)),
            StopEventRt {
                arr_delay_sec: Some(60),
                dep_delay_sec: Some(1200),
                state: RealtimeState::Delayed(1200),
                track_changed: true,
                uncertainty_sec: Some(30),
            },
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_ice12, sched_stops), 1);
        assert_eq!(ev_ice12[3].arr_delay_sec, Some(60));
        assert_eq!(ev_ice12[3].dep_delay_sec, None);
        assert_eq!(ev_ice12[3].state, RealtimeState::Delayed(60));
        assert!(ev_ice12[3].track_changed);
        assert_eq!(ev_ice12[3].uncertainty_sec, None);

        // 2. NJ (9mwd) Basel SBB via cross-feed merge: base arr=0m, primary dep=+17m.
        let mut base_nj = RtOverlay::empty();
        base_nj.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(-240), Some(0)),
                    StopEventRt::from_delays(Some(0), None),
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut primary_nj = RtOverlay::empty();
        primary_nj.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(1020),
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(None, Some(1020)),
                ],
                update_ts: Some(EpochSec::new(1100)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let merged_nj = merge_rt_overlays(&tt, &base_nj, &primary_nj, 1);
        assert_eq!(merged_nj.arr_delay_sec(tidx, 3), Some(0));
        assert_eq!(merged_nj.dep_delay_sec(tidx, 3), None);
        assert_eq!(
            merged_nj.stop_event(tidx, 3).state,
            RealtimeState::Scheduled
        );

        // 3. Modest terminus difference (< 15m) stays untouched.
        let mut ev_ok = vec![
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(60), Some(300)),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_ok, sched_stops), 0);
        assert_eq!(ev_ok[3].dep_delay_sec, Some(300));
    }

    #[test]
    fn repairs_half_dip_across_no_data_neighbor_and_preserves_legitimate_hold() {
        let sched = |dwell: i64| -> Vec<StopTime> {
            (0..4)
                .map(|i| {
                    let arr = 1_766_398_800 + (i as i64) * 600;
                    StopTime {
                        arr: SchedEpoch::from_utc(arr),
                        dep: SchedEpoch::from_utc(arr + dwell),
                        seq: i as u32,
                        pickup: true,
                        drop_off: true,
                    }
                })
                .collect()
        };

        // 1. ICE 10 (17p8r / dz9q) live Pass 7 shape:
        //    Potsdam 85/85 -> Berlin Zoo None/None -> Berlin Hbf 12/85 (4m dwell) -> Ostbahnhof 85.
        let mut ev_hbf = vec![
            StopEventRt::from_delays(Some(5100), Some(5100)),
            StopEventRt::NO_DATA,
            StopEventRt::from_delays(Some(720), Some(5100)),
            StopEventRt::from_delays(Some(5100), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_hbf, &sched(240)), 1);
        assert_eq!(ev_hbf[2].arr_delay_sec, Some(5100));
        assert_eq!(ev_hbf[2].dep_delay_sec, Some(5100));

        // 2. Mirror departure dip across a NoData next neighbor.
        let mut ev_dep = vec![
            StopEventRt::from_delays(Some(3600), Some(3600)),
            StopEventRt::from_delays(Some(3600), Some(300)),
            StopEventRt::NO_DATA,
            StopEventRt::from_delays(Some(3600), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_dep, &sched(240)), 1);
        assert_eq!(ev_dep[1].arr_delay_sec, Some(3600));
        assert_eq!(ev_dep[1].dep_delay_sec, Some(3600));

        // 3. Legitimate hold (ICE 10 xkyz):
        //    Braunschweig 65/67 -> Hannover Hbf 67/89 (3m dwell) -> Bielefeld 89/90 -> untouched!
        let mut ev_hold = vec![
            StopEventRt::from_delays(Some(3900), Some(4020)),
            StopEventRt::from_delays(Some(4020), Some(5340)),
            StopEventRt::from_delays(Some(5340), Some(5400)),
            StopEventRt::from_delays(Some(5400), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_hold, &sched(180)), 0);
        assert_eq!(ev_hold[1].arr_delay_sec, Some(4020));
        assert_eq!(ev_hold[1].dep_delay_sec, Some(5340));

        // 4. Must NOT scan past a Skipped/Cancelled boundary:
        //    seq 0 delayed -> seq 1 Skipped -> seq 2 12/85 -> seq 3 85 -> untouched!
        let mut ev_skip = vec![
            StopEventRt::from_delays(Some(5100), Some(5100)),
            StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: None,
                state: RealtimeState::Skipped,
                track_changed: false,
                uncertainty_sec: None,
            },
            StopEventRt::from_delays(Some(720), Some(5100)),
            StopEventRt::from_delays(Some(5100), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_skip, &sched(240)), 0);
        assert_eq!(ev_skip[2].arr_delay_sec, Some(720));
    }

    #[test]
    fn repairs_exact_zero_half_dip_at_8m_ref_and_guards_nonzero_or_lower_delays() {
        let sched = |dwell: i64| -> Vec<StopTime> {
            (0..3)
                .map(|i| {
                    let arr = 1_766_398_800 + (i as i64) * 600;
                    StopTime {
                        arr: SchedEpoch::from_utc(arr),
                        dep: SchedEpoch::from_utc(arr + dwell),
                        seq: i as u32,
                        pickup: true,
                        drop_off: true,
                    }
                })
                .collect()
        };

        // 1. ICE 43 (8ejl) Bochum Hbf: prev=9m, curr=9m/0m (dwell=60s), next=10m -> dep repaired to midpoint 570s (9.5m).
        let mut ev_dep = vec![
            StopEventRt::from_delays(Some(540), Some(540)),
            StopEventRt::from_delays(Some(540), Some(0)),
            StopEventRt::from_delays(Some(600), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_dep, &sched(60)), 1);
        assert_eq!(ev_dep[1].arr_delay_sec, Some(540));
        assert_eq!(ev_dep[1].dep_delay_sec, Some(570));

        // 2. Mirror exact-zero arrival dip: prev=9m, curr=0m/9m (dwell=60s), next=10m -> arr repaired to 540s (9m).
        let mut ev_arr = vec![
            StopEventRt::from_delays(Some(540), Some(540)),
            StopEventRt::from_delays(Some(0), Some(540)),
            StopEventRt::from_delays(Some(600), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_arr, &sched(60)), 1);
        assert_eq!(ev_arr[1].arr_delay_sec, Some(540));
        assert_eq!(ev_arr[1].dep_delay_sec, Some(540));

        // 3. Non-zero dip (la=9m, ld=3m) -> NOT touched (threshold not lowered for non-zero dips).
        let mut ev_nonzero = vec![
            StopEventRt::from_delays(Some(540), Some(540)),
            StopEventRt::from_delays(Some(540), Some(180)),
            StopEventRt::from_delays(Some(600), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_nonzero, &sched(60)), 0);
        assert_eq!(ev_nonzero[1].dep_delay_sec, Some(180));

        // 4. Below 8m reference (la=4m, ld=0m) -> NOT touched.
        let mut ev_low = vec![
            StopEventRt::from_delays(Some(240), Some(240)),
            StopEventRt::from_delays(Some(240), Some(0)),
            StopEventRt::from_delays(Some(600), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_low, &sched(60)), 0);
        assert_eq!(ev_low[1].dep_delay_sec, Some(0));

        // 5. Long dwell (> 300s) -> NOT touched by exact-zero 8m rule.
        let mut ev_long = vec![
            StopEventRt::from_delays(Some(540), Some(540)),
            StopEventRt::from_delays(Some(540), Some(0)),
            StopEventRt::from_delays(Some(600), None),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_long, &sched(600)), 0);
        assert_eq!(ev_long[1].dep_delay_sec, Some(0));
    }

    #[test]
    fn repairs_sbahn_headway_dip_spikes_and_preserves_gradual_recovery() {
        let sched = |n: usize, dwell: i64| -> Vec<StopTime> {
            (0..n)
                .map(|i| {
                    let arr = 1_766_398_800 + (i as i64) * 180;
                    StopTime {
                        arr: SchedEpoch::from_utc(arr),
                        dep: SchedEpoch::from_utc(arr + dwell),
                        seq: i as u32,
                        pickup: true,
                        drop_off: true,
                    }
                })
                .collect()
        };

        // 1. S11 (9c7i) Köln Hbf +20m -> Hansaring None -> Köln-Nippes 0/+1m -> +19/+20m.
        let mut ev_s11 = vec![
            StopEventRt::from_delays(None, Some(1200)),
            StopEventRt::NO_DATA,
            StopEventRt::from_delays(Some(0), Some(60)),
            StopEventRt::from_delays(Some(1140), Some(1200)),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_s11, &sched(4, 0)), 1);
        assert_eq!(ev_s11[2].arr_delay_sec, Some(1170));
        assert_eq!(ev_s11[2].dep_delay_sec, Some(1170));

        // 2. S1 (ua9j) +36m -> Dortmund-Kley +16/+15m -> +35m (20m headway spike > 5m floor).
        let mut ev_s1 = vec![
            StopEventRt::from_delays(Some(2160), Some(2160)),
            StopEventRt::from_delays(Some(960), Some(900)),
            StopEventRt::from_delays(Some(2100), Some(2100)),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_s1, &sched(3, 0)), 1);
        assert_eq!(ev_s1[1].arr_delay_sec, Some(2130));
        assert_eq!(ev_s1[1].dep_delay_sec, Some(2130));

        // 3. Negative guard: legitimate gradual recovery (+35m -> +25m -> +15m) untouched.
        let mut ev_rec = vec![
            StopEventRt::from_delays(Some(2100), Some(2100)),
            StopEventRt::from_delays(Some(1500), Some(1500)),
            StopEventRt::from_delays(Some(900), Some(900)),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_rec, &sched(3, 0)), 0);
        assert_eq!(ev_rec[1].arr_delay_sec, Some(1500));
        assert_eq!(ev_rec[1].dep_delay_sec, Some(1500));

        // 4. Negative guard: Skipped boundary resets nearest_prev (S11 0/+1m after Skipped untouched).
        let mut ev_skip = vec![
            StopEventRt::from_delays(None, Some(1200)),
            StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: None,
                state: RealtimeState::Skipped,
                track_changed: false,
                uncertainty_sec: None,
            },
            StopEventRt::from_delays(Some(0), Some(60)),
            StopEventRt::from_delays(Some(1140), Some(1200)),
        ];
        assert_eq!(suppress_bogus_interior_dips(&mut ev_skip, &sched(4, 0)), 0);
        assert_eq!(ev_skip[2].arr_delay_sec, Some(0));
    }

    #[test]
    fn merge_rt_overlays_repairs_base_only_mex12_terminus_early_mismatch() {
        use crate::builder::{RawLine, RawStop, RawTrip, TimetableBuilder};
        use crate::model::{LocationKind, TransferPolicy};
        use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("gtfs_de").unwrap(),
                OpenLicense::CcBy4,
                None,
                "sha_mex".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mut stops = Vec::new();
        for i in 0..4u32 {
            stops.push(
                b.add_stop(RawStop {
                    feed,
                    id: StopId::new(format!("MX{i}")).unwrap(),
                    name: format!("Stop {i}"),
                    lat: 49.0 + f64::from(i) * 0.05,
                    lon: 9.2,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap(),
            );
        }
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("MEX12").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "MEX12".to_string(),
                long_name: String::new(),
                route_type: 109,
                service_class: "MEX".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let base_ts = 1_798_082_520i64;
        let stop_times = stops
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let t = base_ts + (i as i64) * 600;
                let dwell = if i == 3 { 0 } else { 60 };
                (
                    s,
                    StopTime {
                        arr: SchedEpoch::from_utc(t),
                        dep: SchedEpoch::from_utc(t + dwell),
                        seq: i as u32,
                        pickup: i != 3,
                        drop_off: i != 0,
                    },
                )
            })
            .collect();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("13lmk").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "MEX12".to_string(),
            headsign: "Heilbronn Hbf".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times,
        });
        let tt = b.build().unwrap();
        let tidx = TripIdx(0);

        // Base-only trip (simulating world.rs retain_and_backfill_rt re-combining
        // arr=0.0 and dep=-15.0 across polls) with empty primary overlay.
        let mut base = RtOverlay::empty();
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Early(-900),
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(-780), Some(-720)),
                    StopEventRt::from_delays(Some(-780), Some(-780)),
                    StopEventRt::from_delays(Some(0), Some(-900)),
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let empty_primary = RtOverlay::empty();
        let merged = merge_rt_overlays(&tt, &base, &empty_primary, 2);
        assert_eq!(merged.arr_delay_sec(tidx, 3), Some(0));
        assert_eq!(merged.dep_delay_sec(tidx, 3), None);
        assert_eq!(merged.stop_event(tidx, 3).state, RealtimeState::Scheduled);
        // Real early interior stops (-12m / -13m) preserved untouched.
        assert_eq!(merged.arr_delay_sec(tidx, 2), Some(-780));

        // Moderate terminus early difference (-10m vs 0m, < 15m) stays untouched.
        let mut base_mod = RtOverlay::empty();
        base_mod.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Early(-600),
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(-60), Some(-60)),
                    StopEventRt::from_delays(Some(-120), Some(-120)),
                    StopEventRt::from_delays(Some(0), Some(-600)),
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let merged_mod = merge_rt_overlays(&tt, &base_mod, &empty_primary, 3);
        assert_eq!(merged_mod.dep_delay_sec(tidx, 3), Some(-600));
    }

    #[test]
    fn merge_overlays_propagates_ifopt_coupling_hints_vehicle_seq_and_blocks_gated_from_open() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        let mut base = RtOverlay::empty();
        base.snapshot_ts = Some(EpochSec::new(1000));
        base.feed_meta.push(make_feed_meta(
            "gtfs_de",
            "sha_base",
            Some("cc_by_sa_4"),
            1000,
        ));
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: vec![(1, "8".to_string())],
                dep_track_overrides: Vec::new(),
                arr_track_overrides: Vec::new(),
                platform_ifopt_overrides: vec![
                    (0, "de:06412:10:15:1".to_string()),
                    (1, "de:06412:10:15:2".to_string()),
                ],
                coupling_hints: vec![RtCouplingHint {
                    kind: RtCouplingKind::TravelsWith,
                    at_pos: 1,
                    partner_category: "RE".to_string(),
                    partner_number: Some("4682".to_string()),
                    partner_line: Some("RE60".to_string()),
                    partner_dest_eva: Some("8000244".to_string()),
                    separation_eva: None,
                    matched_partner_trip: None,
                }],
                vehicle_sequence_available: Some(false),
                train_number_override: None,
                ..TripRt::NO_DATA
            },
        );

        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(1100));
        primary.feed_meta.push(make_feed_meta(
            "openboards",
            "sha_ob",
            Some("commercial_gated"),
            1100,
        ));
        primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(120),
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(Some(120), Some(120)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1100)),
                track_overrides: vec![(1, "9".to_string())],
                dep_track_overrides: Vec::new(),
                arr_track_overrides: Vec::new(),
                platform_ifopt_overrides: vec![
                    (1, "de:06412:10:15:9".to_string()),
                    (2, "de:08222:2417:1:2".to_string()),
                ],
                coupling_hints: vec![
                    RtCouplingHint {
                        kind: RtCouplingKind::TravelsWith,
                        at_pos: 1,
                        partner_category: "RE".to_string(),
                        partner_number: Some("4682".to_string()),
                        partner_line: Some("RE60".to_string()),
                        partner_dest_eva: None,
                        separation_eva: Some("8000124".to_string()),
                        matched_partner_trip: None,
                    },
                    RtCouplingHint {
                        kind: RtCouplingKind::ReplacedBy,
                        at_pos: 2,
                        partner_category: "ICE".to_string(),
                        partner_number: Some("2804".to_string()),
                        partner_line: None,
                        partner_dest_eva: None,
                        separation_eva: None,
                        matched_partner_trip: None,
                    },
                ],
                vehicle_sequence_available: Some(true),
                train_number_override: None,
                ..TripRt::NO_DATA
            },
        );
        primary.set_stop_provenance(
            tidx,
            1,
            StopProvenance {
                obs_ts: Some(EpochSec::new(1100)),
                source_id: Some(FeedId::new("openboards").unwrap()),
                license_tag: Some(COMMERCIAL_GATED_TAG.to_string()),
            },
        );

        let merged = merge_rt_overlays(&tt, &base, &primary, 3);
        // Primary wins pos 1, base kept at pos 0, primary added at pos 2.
        assert_eq!(
            merged.live_platform_ifopt_at(tidx, 0),
            Some("de:06412:10:15:1")
        );
        assert_eq!(
            merged.live_platform_ifopt_at(tidx, 1),
            Some("de:06412:10:15:9")
        );
        assert_eq!(
            merged.live_platform_ifopt_at(tidx, 2),
            Some("de:08222:2417:1:2")
        );
        let merged_trip = merged.trip_rt(tidx).unwrap();
        assert_eq!(merged_trip.vehicle_sequence_available, Some(true));
        assert_eq!(merged_trip.coupling_hints.len(), 2);
        // Deduped TravelsWith merged partner_dest_eva from base + separation_eva from primary.
        let tw = &merged_trip.coupling_hints[0];
        assert_eq!(tw.kind, RtCouplingKind::TravelsWith);
        assert_eq!(tw.partner_dest_eva.as_deref(), Some("8000244"));
        assert_eq!(tw.separation_eva.as_deref(), Some("8000124"));
        assert_eq!(
            merged_trip.coupling_hints[1].kind,
            RtCouplingKind::ReplacedBy
        );
        assert_eq!(
            merged
                .stop_provenance_at(tidx, 1)
                .and_then(|p| p.license_tag.as_deref()),
            Some(COMMERCIAL_GATED_TAG)
        );
        // merge_open_rt_overlays strictly rejects commercial_gated overlay.
        assert!(merge_open_rt_overlays(&tt, &base, &primary, 4).is_err());

        // Open-only merge succeeds cleanly with open hints.
        let mut siri = RtOverlay::empty();
        siri.snapshot_ts = Some(EpochSec::new(1150));
        siri.feed_meta.push(make_feed_meta(
            "siri_has_a_name",
            "sha_siri",
            Some("cc_by_4"),
            1150,
        ));
        siri.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(90),
                stop_events: vec![
                    StopEventRt::from_delays(Some(90), Some(90)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1150)),
                platform_ifopt_overrides: vec![(0, "de:06412:10:15:4".to_string())],
                ..TripRt::NO_DATA
            },
        );
        let open_merged = merge_open_rt_overlays(&tt, &base, &siri, 5).unwrap();
        assert!(!open_merged.contains_commercial_gated());
        assert_eq!(
            open_merged.live_platform_ifopt_at(tidx, 0),
            Some("de:06412:10:15:4")
        );
    }

    #[test]
    fn merge_rt_overlays_preserves_train_number_override_when_secondary_is_none() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(1000));
        primary.feed_meta.push(make_feed_meta(
            "openboards",
            "sha_ob",
            Some(COMMERCIAL_GATED_TAG),
            1000,
        ));
        primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(60),
                stop_events: vec![
                    StopEventRt::from_delays(Some(60), Some(60)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                train_number_override: Some("593".to_string()),
                ..TripRt::NO_DATA
            },
        );

        // Newer base overlay (e.g. gtfs.de tick) lacks train_number_override.
        let mut base = RtOverlay::empty();
        base.snapshot_ts = Some(EpochSec::new(1030));
        base.feed_meta.push(make_feed_meta(
            "gtfs_rt",
            "sha_gtfs",
            Some("cc_by_sa_4"),
            1030,
        ));
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(120),
                stop_events: vec![
                    StopEventRt::from_delays(Some(120), Some(120)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1030)),
                train_number_override: None,
                ..TripRt::NO_DATA
            },
        );

        let merged = merge_rt_overlays(&tt, &base, &primary, 1);
        assert_eq!(
            merged
                .trip_rt(tidx)
                .and_then(|t| t.train_number_override.as_deref()),
            Some("593")
        );
    }

    #[test]
    fn merge_keeps_recent_primary_skip_over_newer_base_scheduled_and_expires_after_sticky_window() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        // OpenBoards reports partial-origin stop cancellation (e.g. RB16 54ox at Nürnberg).
        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(1000));
        primary.feed_meta.push(make_feed_meta(
            "openboards",
            "sha_ob",
            Some(COMMERCIAL_GATED_TAG),
            1000,
        ));
        primary.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::Skipped,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: vec![(0, "13 D-F".to_string())],
                ..TripRt::NO_DATA
            },
        );

        // Higher-frequency gtfs.de tick 45s later reports Scheduled (0.0) without cancel flag.
        let mut base_recent = RtOverlay::empty();
        base_recent.snapshot_ts = Some(EpochSec::new(1045));
        base_recent.feed_meta.push(make_feed_meta(
            "gtfs_rt",
            "sha_gtfs_1",
            Some("cc_by_sa_4"),
            1045,
        ));
        base_recent.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1045)),
                ..TripRt::NO_DATA
            },
        );

        let merged_sticky = merge_rt_overlays(&tt, &base_recent, &primary, 1);
        assert!(merged_sticky.is_unavailable(tidx, 0));
        assert_eq!(merged_sticky.live_track_at(tidx, 0), Some("13 D-F"));

        // After PRIMARY_CANCEL_STICKY_SEC (300s), a strictly fresher base reinstates it.
        let mut base_much_newer = base_recent.clone();
        base_much_newer.snapshot_ts = Some(EpochSec::new(1350));
        if let Some(tr) = base_much_newer.trips.get_mut(&tidx) {
            tr.update_ts = Some(EpochSec::new(1350));
        }
        let merged_reinstated = merge_rt_overlays(&tt, &base_much_newer, &primary, 2);
        assert!(!merged_reinstated.is_unavailable(tidx, 0));
        assert_eq!(merged_reinstated.dep_delay_sec(tidx, 0), Some(0));
    }

    #[test]
    fn merge_rt_overlays_preserves_override_provenance_and_coupled_train_numbers() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);
        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(1000));
        primary.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: vec![(0, "7".to_string())],
                track_override_provenance: vec![(
                    0,
                    OverrideProvenance {
                        source_id: "openboards".to_string(),
                        license_tag: COMMERCIAL_GATED_TAG.to_string(),
                        recorded_at: Some(EpochSec::new(1000)),
                    },
                )],
                train_number_override: Some("593".to_string()),
                train_number_provenance: Some(OverrideProvenance {
                    source_id: "openboards".to_string(),
                    license_tag: COMMERCIAL_GATED_TAG.to_string(),
                    recorded_at: Some(EpochSec::new(1000)),
                }),
                coupled_train_numbers: vec!["1993".to_string()],
                ..TripRt::NO_DATA
            },
        );
        let mut base = RtOverlay::empty();
        base.snapshot_ts = Some(EpochSec::new(1060));
        base.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(180),
                state: RealtimeState::Delayed(180),
                update_ts: Some(EpochSec::new(1060)),
                ..TripRt::NO_DATA
            },
        );
        let merged = merge_rt_overlays(&tt, &base, &primary, 1);
        let tr = merged.trip_rt(tidx).expect("merged trip");
        assert_eq!(tr.effective_train_numbers(), vec!["593", "1993"]);
        assert_eq!(
            tr.train_number_provenance
                .as_ref()
                .map(|p| p.source_id.as_str()),
            Some("openboards")
        );
        assert_eq!(
            tr.train_number_provenance
                .as_ref()
                .map(|p| p.license_tag.as_str()),
            Some(COMMERCIAL_GATED_TAG)
        );
        assert_eq!(tr.track_override_provenance.len(), 1);
        assert_eq!(tr.track_override_provenance[0].0, 0);
        assert_eq!(tr.track_override_provenance[0].1.source_id, "openboards");
    }

    #[test]
    fn merge_overrides_use_recorded_at_and_primary_stickiness_preventing_flap() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);
        // Primary (`openboards`) recorded train number & track at t=1000.
        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(1000));
        primary.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Scheduled,
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: vec![(0, "7".to_string())],
                track_override_provenance: vec![(
                    0,
                    OverrideProvenance {
                        source_id: "openboards".to_string(),
                        license_tag: COMMERCIAL_GATED_TAG.to_string(),
                        recorded_at: Some(EpochSec::new(1000)),
                    },
                )],
                train_number_override: Some("680".to_string()),
                train_number_provenance: Some(OverrideProvenance {
                    source_id: "openboards".to_string(),
                    license_tag: COMMERCIAL_GATED_TAG.to_string(),
                    recorded_at: Some(EpochSec::new(1000)),
                }),
                ..TripRt::NO_DATA
            },
        );
        // Base has a bumped trip `update_ts` (1150, e.g. from gtfs_rt with no
        // track/train overrides), while its stale SIRI overrides were recorded at t=950.
        let mut base = RtOverlay::empty();
        base.snapshot_ts = Some(EpochSec::new(1150));
        base.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Delayed(60),
                trip_delay_sec: Some(60),
                update_ts: Some(EpochSec::new(1150)),
                track_overrides: vec![(0, "9".to_string())],
                track_override_provenance: vec![(
                    0,
                    OverrideProvenance {
                        source_id: "siri_hasaname".to_string(),
                        license_tag: "cc-by-4.0".to_string(),
                        recorded_at: Some(EpochSec::new(950)),
                    },
                )],
                train_number_override: Some("25".to_string()),
                train_number_provenance: Some(OverrideProvenance {
                    source_id: "siri_hasaname".to_string(),
                    license_tag: "cc-by-4.0".to_string(),
                    recorded_at: Some(EpochSec::new(950)),
                }),
                ..TripRt::NO_DATA
            },
        );
        let merged = merge_rt_overlays(&tt, &base, &primary, 1);
        let tr = merged.trip_rt(tidx).expect("merged trip");
        assert_eq!(tr.train_number_override.as_deref(), Some("680"));
        assert_eq!(merged.live_track_at(tidx, 0), Some("7"));

        // Even if base recorded_at is slightly newer (1120, within 180s sticky window),
        // authoritative primary (`openboards`) stays sticky.
        let mut base_sticky = base.clone();
        if let Some(bt) = base_sticky.trips.get_mut(&tidx) {
            bt.track_override_provenance[0].1.recorded_at = Some(EpochSec::new(1120));
            bt.train_number_provenance.as_mut().unwrap().recorded_at = Some(EpochSec::new(1120));
        }
        let merged_sticky = merge_rt_overlays(&tt, &base_sticky, &primary, 2);
        let tr_s = merged_sticky.trip_rt(tidx).expect("merged sticky trip");
        assert_eq!(tr_s.train_number_override.as_deref(), Some("680"));
        assert_eq!(merged_sticky.live_track_at(tidx, 0), Some("7"));

        // Once base recorded_at advances strictly past PRIMARY_DELAY_STICKY_SEC (1200 > 1000+180),
        // base takes over cleanly.
        let mut base_newer = base;
        if let Some(bt) = base_newer.trips.get_mut(&tidx) {
            bt.track_override_provenance[0].1.recorded_at = Some(EpochSec::new(1200));
            bt.train_number_provenance.as_mut().unwrap().recorded_at = Some(EpochSec::new(1200));
        }
        let merged_newer = merge_rt_overlays(&tt, &base_newer, &primary, 3);
        let tr_n = merged_newer.trip_rt(tidx).expect("merged newer trip");
        assert_eq!(tr_n.train_number_override.as_deref(), Some("25"));
        assert_eq!(merged_newer.live_track_at(tidx, 0), Some("9"));
    }

    #[test]
    fn merge_track_override_provenance_follows_per_stop_winner() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);
        // Primary trip timestamp is NEWER overall (primary_stale == false),
        // but stop 0's per-stop provenance obs_ts is NEWER on base.
        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(2000));
        primary.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Scheduled,
                update_ts: Some(EpochSec::new(2000)),
                track_overrides: vec![(0, "4".to_string())],
                track_override_provenance: vec![(
                    0,
                    OverrideProvenance {
                        source_id: "openboards".to_string(),
                        license_tag: COMMERCIAL_GATED_TAG.to_string(),
                        recorded_at: Some(EpochSec::new(1000)),
                    },
                )],
                ..TripRt::NO_DATA
            },
        );
        primary.set_stop_provenance(
            tidx,
            0,
            StopProvenance {
                obs_ts: Some(EpochSec::new(1000)),
                source_id: None,
                license_tag: None,
            },
        );
        let mut base = RtOverlay::empty();
        base.snapshot_ts = Some(EpochSec::new(1500));
        base.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Scheduled,
                update_ts: Some(EpochSec::new(1500)),
                track_overrides: vec![(0, "9".to_string())],
                track_override_provenance: vec![(
                    0,
                    OverrideProvenance {
                        source_id: "siri_et".to_string(),
                        license_tag: "cc-by-4.0".to_string(),
                        recorded_at: Some(EpochSec::new(1800)),
                    },
                )],
                ..TripRt::NO_DATA
            },
        );
        base.set_stop_provenance(
            tidx,
            0,
            StopProvenance {
                obs_ts: Some(EpochSec::new(1800)),
                source_id: None,
                license_tag: None,
            },
        );
        let merged = merge_rt_overlays(&tt, &base, &primary, 1);
        let tr = merged.trip_rt(tidx).expect("merged trip");
        assert_eq!(tr.track_overrides, vec![(0, "9".to_string())]);
        assert_eq!(tr.track_override_provenance[0].1.source_id, "siri_et");
        assert_eq!(tr.track_override_provenance[0].1.license_tag, "cc-by-4.0");
    }

    #[test]
    fn authoritative_primary_delay_is_sticky_and_blocks_bogus_early_base() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(1000));
        primary.feed_meta.push(make_feed_meta(
            "openboards",
            "sha_ob_1",
            Some(COMMERCIAL_GATED_TAG),
            1000,
        ));
        primary.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Delayed(480),
                stop_events: vec![
                    StopEventRt::from_delays(None, Some(480)), // OB /departures: +8m
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                ..TripRt::NO_DATA
            },
        );

        // 45s later, gtfs.de reports bogus -4m arr / -8m dep (within PRIMARY_DELAY_STICKY_SEC).
        let mut base_recent = RtOverlay::empty();
        base_recent.snapshot_ts = Some(EpochSec::new(1045));
        base_recent.feed_meta.push(make_feed_meta(
            "gtfs_rt",
            "sha_gtfs_1",
            Some("cc_by_sa_4"),
            1045,
        ));
        base_recent.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Early(-480),
                stop_events: vec![
                    StopEventRt::from_delays(Some(-240), Some(-480)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1045)),
                ..TripRt::NO_DATA
            },
        );

        let merged_sticky = merge_rt_overlays(&tt, &base_recent, &primary, 1);
        assert_eq!(merged_sticky.dep_delay_sec(tidx, 0), Some(480));
        // Bogus -4m arrival must not backfill onto DB OpenBoards' +8m departure.
        assert_eq!(merged_sticky.arr_delay_sec(tidx, 0), None);

        // 900s later (Tier-2 OB age), gtfs.de bogus -4m/-8m still blocked by early guard.
        let mut base_tier2 = base_recent.clone();
        base_tier2.snapshot_ts = Some(EpochSec::new(1900));
        if let Some(tr) = base_tier2.trips.get_mut(&tidx) {
            tr.update_ts = Some(EpochSec::new(1900));
        }
        let merged_guarded = merge_rt_overlays(&tt, &base_tier2, &primary, 2);
        assert_eq!(merged_guarded.dep_delay_sec(tidx, 0), Some(480));
        assert_eq!(merged_guarded.arr_delay_sec(tidx, 0), None);

        // 900s later, a normal (non-early) gtfs.de update takes over past PRIMARY_DELAY_STICKY_SEC.
        let mut base_normal = base_tier2;
        if let Some(tr) = base_normal.trips.get_mut(&tidx) {
            tr.state = RealtimeState::Delayed(600);
            tr.stop_events[0] = StopEventRt::from_delays(Some(600), Some(600));
        }
        let merged_takeover = merge_rt_overlays(&tt, &base_normal, &primary, 3);
        assert_eq!(merged_takeover.dep_delay_sec(tidx, 0), Some(600));
        assert_eq!(merged_takeover.arr_delay_sec(tidx, 0), Some(600));
    }

    #[test]
    fn explicit_non_auth_stop_prov_and_track_only_early_guard_stay_consistent() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);

        // Single-feed authoritative default, but stop 0 explicitly names gtfs_rt.
        let mut primary = RtOverlay::empty();
        primary.snapshot_ts = Some(EpochSec::new(1000));
        primary.feed_meta.push(make_feed_meta(
            "openboards",
            "sha_ob_1",
            Some(COMMERCIAL_GATED_TAG),
            1000,
        ));
        primary.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::TrackChanged,
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::TrackChanged,
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                    StopEventRt::from_delays(None, Some(120)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                ..TripRt::NO_DATA
            },
        );
        primary.set_stop_provenance(
            tidx,
            1,
            StopProvenance {
                obs_ts: Some(EpochSec::new(1000)),
                source_id: Some(FeedId::new("gtfs_rt").unwrap()),
                license_tag: Some("cc_by_sa_4".to_string()),
            },
        );

        let mut base = RtOverlay::empty();
        base.snapshot_ts = Some(EpochSec::new(1045));
        base.feed_meta.push(make_feed_meta(
            "gtfs_rt",
            "sha_gtfs_1",
            Some("cc_by_sa_4"),
            1045,
        ));
        base.set_trip(
            tidx,
            TripRt {
                state: RealtimeState::Delayed(240),
                stop_events: vec![
                    StopEventRt::from_delays(Some(-240), None),
                    StopEventRt::from_delays(None, Some(240)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1045)),
                ..TripRt::NO_DATA
            },
        );

        let merged = merge_rt_overlays(&tt, &base, &primary, 1);
        // Stop 0: track-only authoritative primary blocks -240s backfill and stays TrackChanged.
        let ev0 = merged.stop_event(tidx, 0);
        assert_eq!(ev0.arr_delay_sec, None);
        assert_eq!(ev0.dep_delay_sec, None);
        assert_eq!(ev0.state, RealtimeState::TrackChanged);
        assert!(ev0.track_changed);
        // Stop 1: explicit gtfs_rt provenance does NOT inherit openboards stickiness.
        assert_eq!(merged.dep_delay_sec(tidx, 1), Some(240));
    }

    #[test]
    fn suppress_non_causal_early_arrivals_re1_11sak_repro() {
        let base = 1_798_066_800i64;
        let mk_st = |arr_m: i64, dep_m: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(base + arr_m * 60),
            dep: SchedEpoch::from_utc(base + dep_m * 60),
            seq,
            pickup: true,
            drop_off: true,
        };
        // RE1 11sak: Köln Messe/Deutz 967/968 (ld=0), Köln Hbf 971/976 (la=-557s, ld=0).
        let sched = vec![mk_st(967, 968, 16), mk_st(971, 976, 17)];
        let mut evs = vec![
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(-557), Some(0)),
        ];
        evs[1].track_changed = true;
        let repaired = suppress_non_causal_early_arrivals(&mut evs, &sched);
        assert_eq!(repaired, 1);
        assert_eq!(evs[1].arr_delay_sec, None);
        assert_eq!(evs[1].dep_delay_sec, Some(0));
        assert!(evs[1].track_changed);

        // Legitimate early arrival (dep 968-60s=967, arr 970-120s=968 >= 967) is preserved.
        let sched_ok = vec![mk_st(967, 968, 1), mk_st(970, 972, 2)];
        let mut evs_ok = vec![
            StopEventRt::from_delays(Some(-60), Some(-60)),
            StopEventRt::from_delays(Some(-120), Some(-60)),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_ok, &sched_ok),
            0
        );
        assert_eq!(evs_ok[1].arr_delay_sec, Some(-120));

        // Skipped boundary resets prev_eff_dep so later early arrival is preserved.
        let sched_skip = vec![mk_st(967, 968, 1), mk_st(970, 971, 2), mk_st(972, 975, 3)];
        let mut evs_skip = vec![
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: None,
                state: RealtimeState::Skipped,
                track_changed: false,
                uncertainty_sec: None,
            },
            StopEventRt::from_delays(Some(-300), Some(0)),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_skip, &sched_skip),
            0
        );
        assert_eq!(evs_skip[2].arr_delay_sec, Some(-300));

        // Cancelled boundary also resets prev_dep_pair.
        let mut evs_canc = vec![
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: None,
                state: RealtimeState::Cancelled,
                track_changed: false,
                uncertainty_sec: None,
            },
            StopEventRt::from_delays(Some(-300), Some(0)),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_canc, &sched_skip),
            0
        );
        assert_eq!(evs_canc[2].arr_delay_sec, Some(-300));

        // dep_delay_sec == None clears uncertainty_sec on resulting NoData, preserves TrackChanged.
        let mut evs_nodata = vec![
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt {
                arr_delay_sec: Some(-557),
                dep_delay_sec: None,
                state: RealtimeState::Early(-557),
                track_changed: false,
                uncertainty_sec: Some(30),
            },
            StopEventRt {
                arr_delay_sec: Some(-600),
                dep_delay_sec: None,
                state: RealtimeState::Early(-600),
                track_changed: true,
                uncertainty_sec: Some(30),
            },
        ];
        let sched_3 = vec![mk_st(967, 968, 1), mk_st(971, 976, 2), mk_st(977, 980, 3)];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_nodata, &sched_3),
            2
        );
        assert_eq!(evs_nodata[1].state, RealtimeState::NoData);
        assert_eq!(evs_nodata[1].uncertainty_sec, None);
        assert_eq!(evs_nodata[2].state, RealtimeState::TrackChanged);
        assert_eq!(evs_nodata[2].uncertainty_sec, Some(30));

        // Inverted static schedule (st.arr < prev_sched_dep) does not trigger suppression.
        let sched_inv = vec![mk_st(967, 970, 1), mk_st(969, 971, 2)];
        let mut evs_inv = vec![
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(-1), Some(0)),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_inv, &sched_inv),
            0
        );

        // RE90 4gj8 repro: bogus default 0.0m terminal arr-only arrival >= 8m behind
        // prev_eff_dep violates causality and must be cleared.
        let sched_re90 = vec![mk_st(960, 961, 1), mk_st(970, 970, 2)];
        let mut evs_re90 = vec![
            StopEventRt::from_delays(Some(4500), Some(4500)),
            StopEventRt::from_delays(Some(0), None),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_re90, &sched_re90),
            1
        );
        assert_eq!(evs_re90[1].arr_delay_sec, None);
        assert_eq!(evs_re90[1].state, RealtimeState::NoData);

        // Zero-runtime hop (st.arr == prev_sched_dep) with small +30s upstream jitter preserves 0s arrival.
        let sched_same_min = vec![mk_st(960, 961, 1), mk_st(961, 961, 2)];
        let mut evs_jitter = vec![
            StopEventRt::from_delays(Some(30), Some(30)),
            StopEventRt::from_delays(Some(0), None),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_jitter, &sched_same_min),
            0
        );
        assert_eq!(evs_jitter[1].arr_delay_sec, Some(0));

        // Interior arr-only 0s stops do not cascade-wipe after an upstream spike; only terminus qualifies.
        let sched_cascade = vec![mk_st(960, 961, 1), mk_st(970, 971, 2), mk_st(975, 975, 3)];
        let mut evs_cascade = vec![
            StopEventRt::from_delays(Some(4500), Some(4500)),
            StopEventRt::from_delays(Some(0), None),
            StopEventRt::from_delays(Some(0), None),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_cascade, &sched_cascade),
            1
        );
        assert_eq!(evs_cascade[1].arr_delay_sec, Some(0));
        assert_eq!(evs_cascade[2].arr_delay_sec, None);

        // Mid-route arr=0/dep=0 is preserved (clearing only arr would leave rt_arr falling back to dep=0).
        let mut evs_mid_zero = vec![
            StopEventRt::from_delays(Some(4500), Some(4500)),
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(0), None),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_mid_zero, &sched_cascade),
            0
        );
        assert_eq!(evs_mid_zero[1].arr_delay_sec, Some(0));
        assert_eq!(evs_mid_zero[2].arr_delay_sec, Some(0));

        // Positive arrival delay below prev_eff_dep (could reflect an upstream spike) is preserved.
        let mut evs_pos = vec![
            StopEventRt::from_delays(Some(4500), Some(4500)),
            StopEventRt::from_delays(Some(60), None),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_pos, &sched_re90),
            0
        );
        assert_eq!(evs_pos[1].arr_delay_sec, Some(60));

        // Legitimate 0m arrival when previous stop also departed on time is preserved.
        let mut evs_zero_ok = vec![
            StopEventRt::from_delays(Some(0), Some(0)),
            StopEventRt::from_delays(Some(0), None),
        ];
        assert_eq!(
            suppress_non_causal_early_arrivals(&mut evs_zero_ok, &sched_re90),
            0
        );
        assert_eq!(evs_zero_ok[1].arr_delay_sec, Some(0));

        // sanitize_trip_rt clears stale trip_delay_sec when repairing a stop.
        use crate::{LocationKind, RawLine, RawStop, RawTrip, TimetableBuilder, TransferPolicy};
        use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("gtfs").unwrap(),
                OpenLicense::CcBy4,
                None,
                "aa".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s0 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S0").unwrap(),
                name: "Deutz".into(),
                lat: 50.94,
                lon: 6.97,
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
                id: StopId::new("S1").unwrap(),
                name: "Koeln".into(),
                lat: 50.943,
                lon: 6.958,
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
                id: RouteId::new("RE1").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE1".into(),
                long_name: "RE1".into(),
                route_type: 100,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t11sak").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "RE1".into(),
            headsign: "Koeln".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s0, mk_st(967, 968, 16)), (s1, mk_st(971, 976, 17))],
        });
        let tt = b.build().unwrap();
        let tidx = TripIdx(0);
        let mut tr = TripRt {
            trip_delay_sec: Some(-557),
            state: RealtimeState::Early(-557),
            stop_events: vec![
                StopEventRt::from_delays(Some(0), Some(0)),
                StopEventRt::from_delays(Some(-557), None),
            ],
            ..TripRt::NO_DATA
        };
        assert_eq!(sanitize_trip_rt(&tt, tidx, &mut tr), 1);
        assert_eq!(tr.trip_delay_sec, None);
        assert_eq!(tr.stop_events[1].arr_delay_sec, None);
        assert_eq!(tr.state, RealtimeState::Scheduled);
    }

    #[test]
    fn merge_directional_track_overrides_never_shadow_fresher_directionless_feed() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);
        // Primary (OpenBoards, stale t=1000) carries directional dep="4" / arr="5".
        let mut primary = RtOverlay::empty();
        primary.trips.insert(
            tidx,
            TripRt {
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: vec![(1, "5".to_string())],
                dep_track_overrides: vec![(1, "4".to_string())],
                arr_track_overrides: vec![(1, "5".to_string())],
                track_override_provenance: vec![(
                    1,
                    OverrideProvenance {
                        source_id: "openboards".to_string(),
                        license_tag: COMMERCIAL_GATED_TAG.to_string(),
                        recorded_at: Some(EpochSec::new(1000)),
                    },
                )],
                ..TripRt::NO_DATA
            },
        );
        // Base (SIRI-ET, much fresher t=1500, beyond sticky window) only populates directionless track_overrides="9".
        let mut base = RtOverlay::empty();
        base.trips.insert(
            tidx,
            TripRt {
                update_ts: Some(EpochSec::new(1500)),
                track_overrides: vec![(1, "9".to_string())],
                track_override_provenance: vec![(
                    1,
                    OverrideProvenance {
                        source_id: "siri_et".to_string(),
                        license_tag: "cc-by-4.0".to_string(),
                        recorded_at: Some(EpochSec::new(1500)),
                    },
                )],
                ..TripRt::NO_DATA
            },
        );
        let merged_base_wins = merge_rt_overlays(&tt, &base, &primary, 1);
        assert_eq!(merged_base_wins.live_dep_track_at(tidx, 1), Some("9"));
        assert_eq!(merged_base_wins.live_arr_track_at(tidx, 1), Some("9"));

        // Conversely, when primary directional feed is fresher (t=1600 > 1500), both dep="4" & arr="5" win.
        if let Some(pt) = primary.trips.get_mut(&tidx) {
            pt.update_ts = Some(EpochSec::new(1600));
            pt.track_override_provenance[0].1.recorded_at = Some(EpochSec::new(1600));
        }
        let merged_primary_wins = merge_rt_overlays(&tt, &base, &primary, 2);
        assert_eq!(merged_primary_wins.live_dep_track_at(tidx, 1), Some("4"));
        assert_eq!(merged_primary_wins.live_arr_track_at(tidx, 1), Some("5"));
    }

    #[test]
    fn merge_rt_overlays_clears_stale_directional_skip_on_running_reinstatement() {
        let tt = build_4stop_timetable();
        let tidx = TripIdx(0);
        let mut primary = RtOverlay::empty();
        primary.trips.insert(
            tidx,
            TripRt {
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(Some(0), None),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                ..TripRt::NO_DATA
            },
        );
        primary.set_dep_skipped(tidx, 1, true);

        // When base has no running departure delay at stop 1, primary's dep skip survives.
        let mut base_quiet = RtOverlay::empty();
        base_quiet.trips.insert(
            tidx,
            TripRt {
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(Some(0), None),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000)),
                ..TripRt::NO_DATA
            },
        );
        let merged_keep = merge_rt_overlays(&tt, &base_quiet, &primary, 1);
        assert!(merged_keep.is_dep_skipped(tidx, 1));
        assert!(!merged_keep.is_arr_skipped(tidx, 1));

        // When fresher base reinstates stop 1's departure with +120s delay, stale dep skip drops.
        let mut base_reinstated = RtOverlay::empty();
        base_reinstated.trips.insert(
            tidx,
            TripRt {
                state: RealtimeState::Delayed(120),
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(Some(0), Some(120)),
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(1000 + PRIMARY_DELAY_STICKY_SEC + 60)),
                ..TripRt::NO_DATA
            },
        );
        let merged_clear = merge_rt_overlays(&tt, &base_reinstated, &primary, 2);
        assert!(!merged_clear.is_dep_skipped(tidx, 1));
        assert_eq!(merged_clear.dep_delay_sec(tidx, 1), Some(120));
    }
}
