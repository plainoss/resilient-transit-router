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

use std::collections::HashMap;

use chrono::NaiveDate;
use rtr_core::{EpochSec, FeedId, RealtimeState, RtEpoch, SchedEpoch, StopId, TripId};
use serde::{Deserialize, Serialize};

use crate::idx::{FeedIdx, StopIdx, TripIdx};
use crate::model::{Line, StopTime};
use crate::timetable::Timetable;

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
    };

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
}
