//! Anti-stale / anti-freeze health counters separating active vs cumulative
//! delayed trips and tracking per-feed content-hash change timestamps.
//!
//! # Invariants (plan §5.2 item 6 & §7 fixture 6)
//!
//! - `active_delayed_trips` counts **only** trips with at least one unpassed
//!   stop delayed `> 0s` at observation time `now` — strictly invariant to
//!   process restart time!
//! - `cumulative_delayed_today` accumulates distinct delayed trip instances
//!   observed during the current process lifetime / service day (including
//!   completed trips that have already passed all stops).
//! - Per-feed `last_entity_change_ts` advances **only** when the payload
//!   SHA-256 content hash changes — never on an HTTP 200 refetch that serves
//!   frozen identical bytes.

use std::collections::{HashMap, HashSet};

use rtr_core::{DegradedReason, EpochSec, FeedHealth, FeedId, HealthSnapshot};
use rtr_timetable::{RtOverlay, Timetable, TripIdx};
use sha2::{Digest, Sha256};

/// Default threshold beyond which an unchanged feed payload is flagged
/// [`DegradedReason::RtFrozen`] (seconds).
pub const DEFAULT_RT_FREEZE_THRESHOLD_SEC: i64 = 900;

/// Per-feed payload tracking state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedChangeState {
    pub feed_id: FeedId,
    pub last_fetched_ts: EpochSec,
    pub last_entity_change_ts: EpochSec,
    pub last_payload_sha256: String,
    pub entity_count: u64,
}

/// Optional class-scoped realtime coverage state (e.g. `"ICE"`, `"LD"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassCoverageState {
    pub service_class: String,
    pub active_trips: u64,
    pub peak_active_trips: u64,
    pub last_updated_ts: EpochSec,
}

/// Health counters maintained across GTFS-RT refreshes.
#[derive(Debug, Clone, Default)]
pub struct HealthCounters {
    feeds: HashMap<FeedId, FeedChangeState>,
    class_coverage: HashMap<String, ClassCoverageState>,
    cumulative_delayed_ids: HashSet<TripIdx>,
    active_delayed_trips: u64,
    rt_freeze_threshold_sec: i64,
    forecast_stale: bool,
    service_day_key: Option<String>,
}

impl HealthCounters {
    pub fn new(rt_freeze_threshold_sec: i64) -> Self {
        Self {
            feeds: HashMap::new(),
            class_coverage: HashMap::new(),
            cumulative_delayed_ids: HashSet::new(),
            active_delayed_trips: 0,
            rt_freeze_threshold_sec: rt_freeze_threshold_sec.max(1),
            forecast_stale: false,
            service_day_key: None,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(DEFAULT_RT_FREEZE_THRESHOLD_SEC)
    }

    /// Computes lower-case hex SHA-256 of raw feed bytes.
    pub fn payload_hash(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hex::encode(hasher.finalize())
    }

    /// Records a fetched feed payload at `fetched_ts`.
    ///
    /// Returns `true` if the payload content hash changed (advancing
    /// `last_entity_change_ts`), or `false` if the bytes were identical to the
    /// prior fetch (leaving `last_entity_change_ts` pinned so frozen feeds are
    /// caught cleanly).
    pub fn record_feed_payload(
        &mut self,
        feed_id: FeedId,
        raw_bytes: &[u8],
        fetched_ts: EpochSec,
        entity_count: u64,
    ) -> bool {
        let digest = Self::payload_hash(raw_bytes);
        self.record_feed_payload_with_hash(feed_id, digest, fetched_ts, entity_count)
    }

    /// Same as [`Self::record_feed_payload`], accepting a precomputed SHA-256
    /// hex digest so callers avoid hashing raw protobuf bytes twice.
    pub fn record_feed_payload_with_hash(
        &mut self,
        feed_id: FeedId,
        digest: String,
        fetched_ts: EpochSec,
        entity_count: u64,
    ) -> bool {
        match self.feeds.get_mut(&feed_id) {
            Some(state) => {
                state.last_fetched_ts = fetched_ts;
                state.entity_count = entity_count;
                if state.last_payload_sha256 != digest {
                    state.last_payload_sha256 = digest;
                    state.last_entity_change_ts = fetched_ts;
                    true
                } else {
                    false
                }
            }
            None => {
                self.feeds.insert(
                    feed_id.clone(),
                    FeedChangeState {
                        feed_id,
                        last_fetched_ts: fetched_ts,
                        last_entity_change_ts: fetched_ts,
                        last_payload_sha256: digest,
                        entity_count,
                    },
                );
                true
            }
        }
    }

    /// Recomputes `active_delayed_trips` strictly from unpassed stops at `now`
    /// and updates `cumulative_delayed_today` with newly observed delayed trips.
    pub fn update_from_overlay(&mut self, tt: &Timetable, overlay: &RtOverlay, now: EpochSec) {
        self.active_delayed_trips = overlay.count_active_delayed(tt, now);
        for (&tidx, tr) in &overlay.trips {
            if tr.state.is_unavailable() {
                continue;
            }
            let has_pos_delay = tr.trip_delay_sec.is_some_and(|d| d > 0)
                || tr.stop_events.iter().any(|ev| {
                    !ev.is_unavailable()
                        && (ev.dep_delay_sec.is_some_and(|d| d > 0)
                            || ev.arr_delay_sec.is_some_and(|d| d > 0))
                });
            if has_pos_delay {
                self.cumulative_delayed_ids.insert(tidx);
            }
        }
    }

    pub fn set_forecast_stale(&mut self, stale: bool) {
        self.forecast_stale = stale;
    }

    /// Returns the currently tracked service-day key, if set.
    pub fn service_day_key(&self) -> Option<&str> {
        self.service_day_key.as_deref()
    }

    /// Clears `cumulative_delayed_ids` when `day_key` differs from the
    /// previously recorded service day, leaving `active_delayed_trips` and
    /// `feeds` intact.
    ///
    /// On the first call (when no service day was previously recorded), stores
    /// `day_key` without clearing existing counts and returns `false`.
    /// Returns `true` when the service day rolled over and counters were reset.
    pub fn reset_daily_counters_if_new_day(&mut self, day_key: &str) -> bool {
        if self.service_day_key.as_deref() == Some(day_key) {
            return false;
        }
        let had_previous = self.service_day_key.is_some();
        self.service_day_key = Some(day_key.to_string());
        if had_previous {
            self.cumulative_delayed_ids.clear();
            return true;
        }
        false
    }

    pub fn active_delayed_trips(&self) -> u64 {
        self.active_delayed_trips
    }

    pub fn cumulative_delayed_today(&self) -> u64 {
        self.cumulative_delayed_ids.len() as u64
    }

    pub fn feed_state(&self, feed_id: &FeedId) -> Option<&FeedChangeState> {
        self.feeds.get(feed_id)
    }

    /// Returns the configured freeze threshold in seconds.
    pub fn rt_freeze_threshold_sec(&self) -> i64 {
        self.rt_freeze_threshold_sec
    }

    /// Returns all tracked feed IDs sorted deterministically.
    pub fn feed_ids(&self) -> Vec<FeedId> {
        let mut ids: Vec<FeedId> = self.feeds.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Returns `true` if `feed_id` is tracked and its `last_entity_change_ts`
    /// is older than `rt_freeze_threshold_sec` relative to `now`.
    pub fn is_feed_frozen(&self, feed_id: &FeedId, now: EpochSec) -> bool {
        self.feeds.get(feed_id).is_some_and(|f| {
            now.checked_sub(f.last_entity_change_ts)
                .is_some_and(|age| age > self.rt_freeze_threshold_sec)
        })
    }

    /// Returns the number of tracked feeds whose payload changed within
    /// `rt_freeze_threshold_sec` of `now`.
    pub fn fresh_feed_count(&self, now: EpochSec) -> usize {
        self.feeds
            .values()
            .filter(|f| {
                now.checked_sub(f.last_entity_change_ts)
                    .is_none_or(|age| age <= self.rt_freeze_threshold_sec)
            })
            .count()
    }

    /// Returns sorted feed IDs currently frozen relative to `now`.
    pub fn frozen_feed_ids(&self, now: EpochSec) -> Vec<FeedId> {
        let mut ids: Vec<FeedId> = self
            .feeds
            .values()
            .filter(|f| {
                now.checked_sub(f.last_entity_change_ts)
                    .is_some_and(|age| age > self.rt_freeze_threshold_sec)
            })
            .map(|f| f.feed_id.clone())
            .collect();
        ids.sort();
        ids
    }

    /// Returns `true` when at least one feed is tracked and **all** tracked
    /// feeds are frozen relative to `now`.
    pub fn all_feeds_frozen(&self, now: EpochSec) -> bool {
        !self.feeds.is_empty() && self.fresh_feed_count(now) == 0
    }

    /// Records active RT trip coverage for a service class or bucket (e.g.
    /// `"ICE"`, `"LD"`), tracking the observed peak for drop detection.
    pub fn record_class_coverage(
        &mut self,
        service_class: impl Into<String>,
        active_trips: u64,
        updated_ts: EpochSec,
    ) {
        let key = service_class.into().trim().to_ascii_uppercase();
        if key.is_empty() {
            return;
        }
        match self.class_coverage.get_mut(&key) {
            Some(st) => {
                st.active_trips = active_trips;
                if active_trips > st.peak_active_trips {
                    st.peak_active_trips = active_trips;
                }
                st.last_updated_ts = updated_ts;
            }
            None => {
                self.class_coverage.insert(
                    key.clone(),
                    ClassCoverageState {
                        service_class: key,
                        active_trips,
                        peak_active_trips: active_trips,
                        last_updated_ts: updated_ts,
                    },
                );
            }
        }
    }

    /// Returns the recorded coverage state for `service_class` (case-insensitive).
    pub fn class_coverage(&self, service_class: &str) -> Option<&ClassCoverageState> {
        let key = service_class.trim().to_ascii_uppercase();
        self.class_coverage.get(&key)
    }

    /// Returns `true` when `service_class` had a peak baseline of at least
    /// `min_baseline` active trips and current coverage has fallen below
    /// `min_ratio_pct` percent of that peak.
    pub fn is_class_coverage_dropped(
        &self,
        service_class: &str,
        min_ratio_pct: u8,
        min_baseline: u64,
    ) -> bool {
        let Some(st) = self.class_coverage(service_class) else {
            return false;
        };
        if st.peak_active_trips < min_baseline || st.peak_active_trips == 0 {
            return false;
        }
        let lhs = u128::from(st.active_trips).saturating_mul(100);
        let rhs = u128::from(st.peak_active_trips).saturating_mul(u128::from(min_ratio_pct));
        lhs < rhs
    }

    /// Resets peak coverage baselines (e.g. across service-day transitions).
    pub fn reset_class_coverage_peaks(&mut self) {
        for st in self.class_coverage.values_mut() {
            st.peak_active_trips = st.active_trips;
        }
    }

    /// Counts active (unpassed) RT-covered `"LD"` and `"ICE"` trips from `overlay`
    /// and updates class-scoped coverage state.
    pub fn record_ld_coverage_from_overlay(
        &mut self,
        tt: &Timetable,
        overlay: &RtOverlay,
        now: EpochSec,
    ) {
        let mut ld_active: u64 = 0;
        let mut ice_active: u64 = 0;
        for (&tidx, tr) in &overlay.trips {
            if tr.state.is_unavailable() {
                continue;
            }
            let Some(trip) = tt.trip(tidx) else {
                continue;
            };
            let Some(line) = tt.line(trip.line) else {
                continue;
            };
            if !line.is_long_distance {
                continue;
            }
            let stops = tt.stop_times_of_trip(tidx);
            let is_active = stops.last().is_some_and(|last| last.arr.as_epoch() >= now);
            if !is_active {
                continue;
            }
            ld_active = ld_active.saturating_add(1);
            if line.service_class.eq_ignore_ascii_case("ICE") {
                ice_active = ice_active.saturating_add(1);
            }
        }
        self.record_class_coverage("LD", ld_active, now);
        self.record_class_coverage("ICE", ice_active, now);
    }

    /// Produces a typed [`HealthSnapshot`] flagging `RtFrozen` or
    /// `ForecastStale` explicitly.
    pub fn snapshot(&self, now: EpochSec) -> HealthSnapshot {
        let mut feeds: Vec<FeedHealth> = self
            .feeds
            .values()
            .map(|f| FeedHealth {
                feed_id: f.feed_id.clone(),
                last_fetched_ts: f.last_fetched_ts,
                last_entity_change_ts: f.last_entity_change_ts,
                entity_count: f.entity_count,
            })
            .collect();
        feeds.sort_by(|a, b| a.feed_id.cmp(&b.feed_id));

        let any_frozen = feeds.iter().any(|f| {
            now.checked_sub(f.last_entity_change_ts)
                .is_some_and(|age| age > self.rt_freeze_threshold_sec)
        });
        let degraded_reason = if any_frozen {
            DegradedReason::RtFrozen
        } else if self.forecast_stale {
            DegradedReason::ForecastStale
        } else {
            DegradedReason::None
        };

        HealthSnapshot {
            active_delayed_trips: self.active_delayed_trips,
            cumulative_delayed_today: self.cumulative_delayed_ids.len() as u64,
            degraded_reason,
            feeds,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn frozen_payload_keeps_last_entity_change_ts_pinned() {
        let mut hc = HealthCounters::new(900);
        let fid = FeedId::new("delfi_rt").unwrap();
        let changed1 = hc.record_feed_payload(fid.clone(), b"payload-v1", EpochSec::new(1000), 10);
        assert!(changed1);
        // Same bytes re-fetched later -> NOT a change!
        let changed2 = hc.record_feed_payload(fid.clone(), b"payload-v1", EpochSec::new(2000), 10);
        assert!(!changed2);
        let st = hc.feed_state(&fid).unwrap();
        assert_eq!(st.last_fetched_ts, EpochSec::new(2000));
        assert_eq!(st.last_entity_change_ts, EpochSec::new(1000));
        let snap = hc.snapshot(EpochSec::new(2000));
        assert_eq!(snap.degraded_reason, DegradedReason::RtFrozen);
        assert!(!snap.is_ready());

        // New bytes advance last_entity_change_ts and clear RtFrozen.
        let changed3 = hc.record_feed_payload(fid.clone(), b"payload-v2", EpochSec::new(2010), 11);
        assert!(changed3);
        let snap2 = hc.snapshot(EpochSec::new(2010));
        assert_eq!(snap2.degraded_reason, DegradedReason::None);
        assert!(snap2.is_ready());
    }

    #[test]
    fn unavailable_trips_and_stops_excluded_from_cumulative_delayed() {
        use chrono::NaiveDate;
        use rtr_core::{
            ClusterEpoch, LevelTag, OpenLicense, RealtimeState, RouteId, SchedEpoch, StopId,
            TripId, TzId,
        };
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopEventRt, StopTime, TimetableBuilder,
            TransferPolicy, TripRt,
        };

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S1").unwrap(),
                name: "S1".into(),
                lat: 50.0,
                lon: 8.0,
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
                feed: fv,
                id: StopId::new("S2").unwrap(),
                name: "S2".into(),
                lat: 50.1,
                lon: 8.1,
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
                feed: fv,
                id: RouteId::new("R1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 1".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        for tid in ["T1", "T2"] {
            b.add_trip(RawTrip {
                feed: fv,
                line_key: line,
                id: TripId::new(tid).unwrap(),
                service_date: d,
                short_name: "ICE 1".into(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        s1,
                        StopTime {
                            arr: SchedEpoch::from_utc(1_000),
                            dep: SchedEpoch::from_utc(1_000),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        s2,
                        StopTime {
                            arr: SchedEpoch::from_utc(2_000),
                            dep: SchedEpoch::from_utc(2_000),
                            seq: 2,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        let tt = b.build().unwrap();
        let t1 = tt.trip_idx(&TripId::new("T1").unwrap(), d).unwrap();
        let t2 = tt.trip_idx(&TripId::new("T2").unwrap(), d).unwrap();
        let mut ov = RtOverlay::empty();
        // Cancelled trip with stale positive delay must NOT count.
        ov.set_trip(
            t1,
            TripRt {
                trip_delay_sec: Some(600),
                state: RealtimeState::Cancelled,
                stop_events: vec![StopEventRt::from_delays(Some(600), Some(600))],
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        // Active trip whose only positive delay is on a Skipped stop must NOT count.
        ov.set_trip(
            t2,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Scheduled,
                stop_events: vec![StopEventRt {
                    arr_delay_sec: Some(300),
                    dep_delay_sec: Some(300),
                    state: RealtimeState::Skipped,
                    track_changed: false,
                    uncertainty_sec: None,
                }],
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut hc = HealthCounters::with_defaults();
        hc.update_from_overlay(&tt, &ov, EpochSec::new(900));
        assert_eq!(hc.active_delayed_trips(), 0);
        assert_eq!(hc.cumulative_delayed_today(), 0);
    }

    #[test]
    fn reset_daily_counters_clears_cumulative_only_on_day_rollover() {
        let mut hc = HealthCounters::new(900);
        let fid = FeedId::new("delfi_rt").unwrap();
        hc.record_feed_payload(fid.clone(), b"payload-v1", EpochSec::new(1000), 42);
        hc.cumulative_delayed_ids.insert(TripIdx(7));
        hc.active_delayed_trips = 3;

        // First call records the initial service day without wiping existing state.
        assert!(!hc.reset_daily_counters_if_new_day("2026-12-22"));
        assert_eq!(hc.service_day_key(), Some("2026-12-22"));
        assert_eq!(hc.cumulative_delayed_today(), 1);
        assert_eq!(hc.active_delayed_trips(), 3);
        assert!(hc.feed_state(&fid).is_some());

        // Same day is a no-op.
        assert!(!hc.reset_daily_counters_if_new_day("2026-12-22"));
        assert_eq!(hc.cumulative_delayed_today(), 1);

        // New day clears cumulative_delayed_ids while preserving active & feed state.
        assert!(hc.reset_daily_counters_if_new_day("2026-12-23"));
        assert_eq!(hc.service_day_key(), Some("2026-12-23"));
        assert_eq!(hc.cumulative_delayed_today(), 0);
        assert_eq!(hc.active_delayed_trips(), 3);
        assert_eq!(hc.feed_state(&fid).unwrap().entity_count, 42);
    }

    #[test]
    fn per_feed_freeze_helpers_distinguish_single_stall_from_total_freeze() {
        let mut hc = HealthCounters::new(900);
        let delfi = FeedId::new("delfi_rt").unwrap();
        let siri = FeedId::new("has_a_name_siri").unwrap();

        hc.record_feed_payload(delfi.clone(), b"delfi-v1", EpochSec::new(1_000), 100);
        hc.record_feed_payload(siri.clone(), b"siri-v1", EpochSec::new(1_000), 50);

        // Advance clock past freeze threshold: refresh siri with new bytes while
        // delfi returns identical frozen bytes.
        hc.record_feed_payload(delfi.clone(), b"delfi-v1", EpochSec::new(2_000), 100);
        hc.record_feed_payload(siri.clone(), b"siri-v2", EpochSec::new(2_000), 55);

        let now = EpochSec::new(2_000);
        assert_eq!(hc.feed_ids(), vec![delfi.clone(), siri.clone()]);
        assert!(hc.is_feed_frozen(&delfi, now));
        assert!(!hc.is_feed_frozen(&siri, now));
        assert!(!hc.is_feed_frozen(&FeedId::new("unknown_feed").unwrap(), now));
        assert_eq!(hc.fresh_feed_count(now), 1);
        assert_eq!(hc.frozen_feed_ids(now), vec![delfi.clone()]);
        assert!(!hc.all_feeds_frozen(now));

        // Existing snapshot() remains backward-compatible (still flags RtFrozen).
        assert_eq!(hc.snapshot(now).degraded_reason, DegradedReason::RtFrozen);

        // Once both feeds stall past 900s, all_feeds_frozen() becomes true.
        let later = EpochSec::new(3_000);
        assert_eq!(hc.fresh_feed_count(later), 0);
        assert!(hc.all_feeds_frozen(later));
        assert_eq!(hc.frozen_feed_ids(later), vec![delfi, siri]);
    }

    #[test]
    fn class_coverage_tracks_ice_and_ld_drops() {
        let mut hc = HealthCounters::with_defaults();
        hc.record_class_coverage("ice", 100, EpochSec::new(1_000));
        assert!(!hc.is_class_coverage_dropped("ICE", 50, 20));
        assert_eq!(hc.class_coverage("ICE").unwrap().peak_active_trips, 100);

        // Drop below 50% of peak triggers coverage drop alert.
        hc.record_class_coverage("ICE", 40, EpochSec::new(1_300));
        assert!(hc.is_class_coverage_dropped("ice", 50, 20));
        assert_eq!(hc.class_coverage("ICE").unwrap().peak_active_trips, 100);

        // Unknown class or peak below min_baseline does not trigger false drop.
        assert!(!hc.is_class_coverage_dropped("NJ", 50, 10));
        hc.record_class_coverage("NJ", 5, EpochSec::new(1_300));
        hc.record_class_coverage("NJ", 1, EpochSec::new(1_400));
        assert!(!hc.is_class_coverage_dropped("NJ", 50, 10));

        // Resetting peaks re-anchors baseline at current active count.
        hc.reset_class_coverage_peaks();
        assert_eq!(hc.class_coverage("ICE").unwrap().peak_active_trips, 40);
        assert!(!hc.is_class_coverage_dropped("ICE", 50, 20));
    }
}
