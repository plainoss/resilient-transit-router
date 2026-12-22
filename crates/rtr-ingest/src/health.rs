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

/// Health counters maintained across GTFS-RT refreshes.
#[derive(Debug, Clone, Default)]
pub struct HealthCounters {
    feeds: HashMap<FeedId, FeedChangeState>,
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
}
