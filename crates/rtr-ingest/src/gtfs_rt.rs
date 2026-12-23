//! Fuzz-hardened GTFS-RT v2 protobuf decoder (hand-written `prost` structs)
//! producing an [`RtOverlay`] without ever mutating the immutable [`Timetable`].
//!
//! # Invariants
//! - Scheduled [`SchedEpoch`] values live only in [`Timetable`] and are never
//!   overwritten (`ECE 20 @ 10:20 +2m` regression).
//! - Footpaths never inherit RT delays or states.
//! - `ADDED` / `DUPLICATED` trips are stored separately in
//!   [`RtOverlay::added_trips`] and matched by [`AddedTripSignature`].
//! - [`HealthCounters`] tracks `last_entity_change_ts` using the SHA-256 of
//!   the raw protobuf bytes, never fetch time.

use std::collections::HashMap;

use prost::Message;
use rtr_core::{EpochSec, FeedId, RealtimeState, SchedEpoch, StopId, TripId};
use rtr_timetable::{
    AddedTrip, AddedTripSignature, FeedRtMeta, RtOverlay, StopEventRt, Timetable, TripIdx, TripRt,
};

use crate::error::IngestError;
use crate::gtfs::classify_service_class_from_short_name;
use crate::health::HealthCounters;
use crate::time::parse_yyyymmdd;

// Hand-written GTFS-Realtime v2 protobuf structs (no external protoc required).

#[derive(Clone, PartialEq, Message)]
pub struct FeedMessage {
    #[prost(message, required, tag = "1")]
    pub header: FeedHeader,
    #[prost(message, repeated, tag = "2")]
    pub entity: Vec<FeedEntity>,
}

#[derive(Clone, PartialEq, Message)]
pub struct FeedHeader {
    #[prost(string, required, tag = "1")]
    pub gtfs_realtime_version: String,
    #[prost(int32, optional, tag = "2")]
    pub incrementality: Option<i32>,
    #[prost(uint64, optional, tag = "3")]
    pub timestamp: Option<u64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct FeedEntity {
    #[prost(string, required, tag = "1")]
    pub id: String,
    #[prost(bool, optional, tag = "2")]
    pub is_deleted: Option<bool>,
    #[prost(message, optional, tag = "3")]
    pub trip_update: Option<TripUpdate>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TripUpdate {
    #[prost(message, required, tag = "1")]
    pub trip: TripDescriptor,
    #[prost(message, repeated, tag = "2")]
    pub stop_time_update: Vec<StopTimeUpdate>,
    #[prost(uint64, optional, tag = "4")]
    pub timestamp: Option<u64>,
    #[prost(int32, optional, tag = "5")]
    pub delay: Option<i32>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TripDescriptor {
    #[prost(string, optional, tag = "1")]
    pub trip_id: Option<String>,
    #[prost(string, optional, tag = "2")]
    pub start_time: Option<String>,
    #[prost(string, optional, tag = "3")]
    pub start_date: Option<String>,
    #[prost(int32, optional, tag = "4")]
    pub schedule_relationship: Option<i32>,
    #[prost(string, optional, tag = "5")]
    pub route_id: Option<String>,
}

#[derive(Clone, PartialEq, Message)]
pub struct StopTimeUpdate {
    #[prost(uint32, optional, tag = "1")]
    pub stop_sequence: Option<u32>,
    #[prost(message, optional, tag = "2")]
    pub arrival: Option<StopTimeEvent>,
    #[prost(message, optional, tag = "3")]
    pub departure: Option<StopTimeEvent>,
    #[prost(string, optional, tag = "4")]
    pub stop_id: Option<String>,
    #[prost(int32, optional, tag = "5")]
    pub schedule_relationship: Option<i32>,
}

#[derive(Clone, PartialEq, Message)]
pub struct StopTimeEvent {
    #[prost(int32, optional, tag = "1")]
    pub delay: Option<i32>,
    #[prost(int64, optional, tag = "2")]
    pub time: Option<i64>,
    #[prost(int32, optional, tag = "3")]
    pub uncertainty: Option<i32>,
}

/// GTFS-RT `FeedHeader.Incrementality` values.
const INCREMENTALITY_FULL_DATASET: i32 = 0;

/// GTFS-RT `TripDescriptor.ScheduleRelationship` values.
const TRIP_REL_SCHEDULED: i32 = 0;
const TRIP_REL_ADDED: i32 = 1;
const TRIP_REL_UNSCHEDULED: i32 = 2;
const TRIP_REL_CANCELED: i32 = 3;
const TRIP_REL_DUPLICATED: i32 = 5;

/// GTFS-RT `StopTimeUpdate.ScheduleRelationship` values.
const STU_REL_SKIPPED: i32 = 1;
const STU_REL_NO_DATA: i32 = 2;

type SignatureIndex = HashMap<AddedTripSignature, Option<TripIdx>>;

/// Decodes GTFS-RT protobuf bytes into a fresh [`RtOverlay`] and updates
/// [`HealthCounters`] (content-hash freshness + active vs cumulative counts).
pub fn decode_gtfs_rt_into_overlay(
    bytes: &[u8],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    health: &mut HealthCounters,
    generation: u64,
) -> Result<RtOverlay, IngestError> {
    decode_gtfs_rt_inner(
        bytes,
        feed_id,
        fetched_ts,
        tt,
        health,
        generation,
        build_signature_index,
    )
}

fn decode_gtfs_rt_inner(
    bytes: &[u8],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    health: &mut HealthCounters,
    generation: u64,
    mut sig_builder: impl FnMut(&Timetable) -> SignatureIndex,
) -> Result<RtOverlay, IngestError> {
    let msg = FeedMessage::decode(bytes).map_err(|e| IngestError::Protobuf(e.to_string()))?;
    if let Some(inc) = msg.header.incrementality
        && inc != INCREMENTALITY_FULL_DATASET
    {
        return Err(IngestError::UnsupportedIncrementality { value: inc });
    }
    let payload_sha256 = HealthCounters::payload_hash(bytes);
    let entity_count = msg.entity.len() as u64;
    let _changed = health.record_feed_payload_with_hash(
        feed_id.clone(),
        payload_sha256.clone(),
        fetched_ts,
        entity_count,
    );
    let last_entity_change_ts = health
        .feed_state(&feed_id)
        .map_or(fetched_ts, |s| s.last_entity_change_ts);

    let feed_ts = msg
        .header
        .timestamp
        .and_then(|t| i64::try_from(t).ok())
        .map(EpochSec::new);

    let mut overlay = RtOverlay::empty();
    overlay.snapshot_ts = feed_ts.or(Some(fetched_ts));
    overlay.generation = generation;

    let mut matched_trips = 0u64;
    let mut unmatched_entities = 0u64;
    let mut added_count = 0u64;
    let mut cancelled_count = 0u64;

    // Built lazily only when an ADDED/DUPLICATED entity is encountered.
    let mut sig_index: Option<SignatureIndex> = None;

    for ent in msg.entity {
        if ent.is_deleted.unwrap_or(false) {
            continue;
        }
        let Some(tu) = ent.trip_update else {
            continue;
        };
        let rel = tu.trip.schedule_relationship.unwrap_or(TRIP_REL_SCHEDULED);
        let start_date = tu.trip.start_date.as_deref().and_then(parse_yyyymmdd);
        let tu_ts = tu
            .timestamp
            .and_then(|t| i64::try_from(t).ok())
            .map(EpochSec::new)
            .or(feed_ts);

        // ADDED / DUPLICATED trips are handled via dynamic signature matching.
        if rel == TRIP_REL_ADDED || rel == TRIP_REL_DUPLICATED {
            let state = if rel == TRIP_REL_ADDED {
                RealtimeState::Added
            } else {
                RealtimeState::Duplicated
            };
            let rt_tid = tu
                .trip
                .trip_id
                .as_deref()
                .and_then(|s| TripId::new(s).ok())
                .or_else(|| TripId::new(&ent.id).ok());
            let Some(rt_trip_id) = rt_tid else {
                unmatched_entities = unmatched_entities.saturating_add(1);
                continue;
            };
            let first_stu = tu.stop_time_update.first();
            let last_stu = tu.stop_time_update.last();
            let (Some(origin_stop), Some(dest_stop), Some(sdate)) = (
                first_stu
                    .and_then(|s| s.stop_id.as_deref())
                    .and_then(|s| StopId::new(s).ok()),
                last_stu
                    .and_then(|s| s.stop_id.as_deref())
                    .and_then(|s| StopId::new(s).ok()),
                start_date.or_else(|| tt.service_dates().first().copied()),
            ) else {
                unmatched_entities = unmatched_entities.saturating_add(1);
                continue;
            };
            let Some(first_dep_epoch) = first_stu
                .and_then(|s| s.departure.as_ref().or(s.arrival.as_ref()))
                .and_then(|e| {
                    let t = e.time?;
                    let delay = i64::from(e.delay.unwrap_or(0));
                    t.checked_sub(delay)
                })
                .map(SchedEpoch::from_utc)
            else {
                unmatched_entities = unmatched_entities.saturating_add(1);
                continue;
            };
            let line_token = tu.trip.route_id.clone().unwrap_or_default();
            let sig = AddedTripSignature {
                service_date: sdate,
                service_class: infer_class_from_token(&line_token),
                line_token,
                origin_stop,
                dest_stop,
                first_dep: first_dep_epoch,
            };
            let index = sig_index.get_or_insert_with(|| sig_builder(tt));
            let matched_static = index.get(&sig).copied().flatten();
            let idx = overlay.added_trips.len();
            overlay.added_by_signature.entry(sig.clone()).or_insert(idx);
            overlay.added_trips.push(AddedTrip {
                rt_trip_id,
                feed: feed_id.clone(),
                signature: sig,
                line: None,
                stops: Vec::new(),
                sched_times: Vec::new(),
                rt_events: tu
                    .stop_time_update
                    .iter()
                    .map(|stu| {
                        let arr_d = stu.arrival.as_ref().and_then(|a| a.delay);
                        let dep_d = stu.departure.as_ref().and_then(|d| d.delay);
                        StopEventRt::from_delays(arr_d, dep_d)
                    })
                    .collect(),
                state,
                matched_static,
            });
            added_count = added_count.saturating_add(1);
            continue;
        }

        let Some(raw_tid) = tu.trip.trip_id.as_deref() else {
            unmatched_entities = unmatched_entities.saturating_add(1);
            continue;
        };
        let Ok(trip_id) = TripId::new(raw_tid) else {
            unmatched_entities = unmatched_entities.saturating_add(1);
            continue;
        };
        let target_trip = match start_date {
            Some(d) => tt.trip_idx(&trip_id, d),
            None => tt.trip_instances(&trip_id).first().copied(),
        };
        let Some(trip_idx) = target_trip else {
            unmatched_entities = unmatched_entities.saturating_add(1);
            continue;
        };

        matched_trips = matched_trips.saturating_add(1);
        let sched_stops = tt.stop_times_of_trip(trip_idx);
        let trip_stops = tt.stops_of_trip(trip_idx);

        if rel == TRIP_REL_CANCELED {
            cancelled_count = cancelled_count.saturating_add(1);
            overlay.set_trip(
                trip_idx,
                TripRt {
                    trip_delay_sec: None,
                    state: RealtimeState::Cancelled,
                    stop_events: Vec::new(),
                    update_ts: tu_ts,
                    track_overrides: Vec::new(),
                },
            );
            continue;
        }
        if rel == TRIP_REL_UNSCHEDULED {
            overlay.set_trip(
                trip_idx,
                TripRt {
                    trip_delay_sec: None,
                    state: RealtimeState::NoData,
                    stop_events: Vec::new(),
                    update_ts: tu_ts,
                    track_overrides: Vec::new(),
                },
            );
            continue;
        }

        // Filter implausible negative GTFS-RT deltas (< -15 min) at BOTH
        // trip-level (`tu.delay`) and stop-event level so mismatched trip/date
        // timestamps can never create time-travel connections in RAPTOR.
        const MAX_PLAUSIBLE_EARLY_SEC: i32 = -900;
        let sanitize_delay = |d: i32| (d >= MAX_PLAUSIBLE_EARLY_SEC).then_some(d);
        let trip_delay = tu.delay.and_then(sanitize_delay);

        // Initialize unreported stops from trip-level delay (if any) so that an
        // explicit STU_REL_NO_DATA stop event can remain distinct (NoData) and
        // never get masked by trip_delay_sec. Leave stop_events empty when there
        // are no stop_time_updates.
        let mut stop_events = if tu.stop_time_update.is_empty() {
            Vec::new()
        } else {
            let default_ev = match trip_delay {
                Some(d) => StopEventRt::from_delays(Some(d), Some(d)),
                None => StopEventRt::NO_DATA,
            };
            vec![default_ev; sched_stops.len()]
        };
        let mut track_overrides: Vec<(u32, String)> = Vec::new();
        let mut any_track_changed = false;
        let mut max_pos_delay: Option<i32> = trip_delay.filter(|&d| d > 0);
        let mut min_neg_delay: Option<i32> = trip_delay.filter(|&d| d < 0);

        for stu in &tu.stop_time_update {
            // Match stop position by stop_sequence first, then by stop_id.
            let pos = stu
                .stop_sequence
                .and_then(|seq| sched_stops.iter().position(|st| st.seq == seq))
                .or_else(|| {
                    let sid = stu.stop_id.as_deref()?;
                    let target_stop = tt.stop_idx_str(sid)?;
                    trip_stops
                        .iter()
                        .position(|&s| s == target_stop)
                        .or_else(|| {
                            // Also allow same-cluster platform match (track change).
                            let target_cluster = tt.cluster_of(target_stop)?;
                            trip_stops
                                .iter()
                                .position(|&s| tt.cluster_of(s) == Some(target_cluster))
                        })
                });
            let Some(pos) = pos else {
                continue;
            };
            let Some(slot) = stop_events.get_mut(pos) else {
                continue;
            };
            let Some(sched) = sched_stops.get(pos) else {
                continue;
            };

            let stu_rel = stu.schedule_relationship.unwrap_or(0);
            if stu_rel == STU_REL_SKIPPED {
                *slot = StopEventRt {
                    arr_delay_sec: None,
                    dep_delay_sec: None,
                    state: RealtimeState::Skipped,
                    track_changed: false,
                    uncertainty_sec: None,
                };
                continue;
            }
            if stu_rel == STU_REL_NO_DATA {
                *slot = StopEventRt::NO_DATA;
                continue;
            }

            let arr_delay = stu
                .arrival
                .as_ref()
                .and_then(|ev| {
                    ev.delay.or_else(|| {
                        ev.time
                            .and_then(|t| t.checked_sub(sched.arr.get()))
                            .and_then(|d| i32::try_from(d).ok())
                    })
                })
                .and_then(sanitize_delay);
            let dep_delay = stu
                .departure
                .as_ref()
                .and_then(|ev| {
                    ev.delay.or_else(|| {
                        ev.time
                            .and_then(|t| t.checked_sub(sched.dep.get()))
                            .and_then(|d| i32::try_from(d).ok())
                    })
                })
                .and_then(sanitize_delay);
            let uncertainty_sec = stu
                .departure
                .as_ref()
                .or(stu.arrival.as_ref())
                .and_then(|ev| ev.uncertainty)
                .and_then(|u| u32::try_from(u).ok());

            let mut track_changed = false;
            if let Some(sid_raw) = stu.stop_id.as_deref()
                && let Some(rt_stop) = tt.stop_idx_str(sid_raw)
                && let Some(&sched_stop) = trip_stops.get(pos)
                && rt_stop != sched_stop
                && tt.cluster_of(rt_stop) == tt.cluster_of(sched_stop)
            {
                track_changed = true;
                any_track_changed = true;
                if let Some(platform) = tt
                    .stop(rt_stop)
                    .and_then(|s| clean_platform_label(s.platform_code.as_deref()))
                {
                    track_overrides.push((pos as u32, platform));
                }
            }

            for d in [arr_delay, dep_delay].into_iter().flatten() {
                if d > 0 {
                    max_pos_delay = Some(max_pos_delay.map_or(d, |cur| cur.max(d)));
                } else if d < 0 {
                    min_neg_delay = Some(min_neg_delay.map_or(d, |cur| cur.min(d)));
                }
            }

            let mut ev = StopEventRt::from_delays(arr_delay, dep_delay);
            ev.track_changed = track_changed;
            ev.uncertainty_sec = uncertainty_sec;
            if track_changed && ev.state == RealtimeState::NoData {
                ev.state = RealtimeState::TrackChanged;
            }
            *slot = ev;
        }

        let trip_state = if let Some(d) = max_pos_delay {
            RealtimeState::Delayed(d)
        } else if let Some(d) = min_neg_delay {
            RealtimeState::Early(d)
        } else if !track_overrides.is_empty() || any_track_changed {
            RealtimeState::TrackChanged
        } else if trip_delay == Some(0)
            || stop_events
                .iter()
                .any(|e| e.state == RealtimeState::Scheduled)
        {
            RealtimeState::Scheduled
        } else {
            RealtimeState::NoData
        };

        overlay.set_trip(
            trip_idx,
            TripRt {
                trip_delay_sec: trip_delay,
                state: trip_state,
                stop_events,
                update_ts: tu_ts,
                track_overrides,
            },
        );
    }

    overlay.feed_meta.push(FeedRtMeta {
        feed_id,
        feed_idx: None,
        feed_timestamp: feed_ts,
        last_fetched_ts: fetched_ts,
        last_entity_change_ts,
        payload_sha256,
        entity_count,
        matched_trips,
        unmatched_entities,
        added_trips: added_count,
        cancelled_trips: cancelled_count,
    });

    health.update_from_overlay(tt, &overlay, fetched_ts);
    Ok(overlay)
}

fn clean_platform_label(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    // DELFI emits raw IFOPT identifiers (e.g. "de:07334:35001:4:2") as stop_id
    // and occasionally in platform_code; suppress them so track_overrides never
    // stores raw IFOPT IDs.
    if s.len() >= 3
        && s.get(0..3).is_some_and(|p| p.eq_ignore_ascii_case("de:"))
        && s.matches(':').count() >= 2
    {
        return None;
    }
    Some(s.to_string())
}

fn infer_class_from_token(token: &str) -> String {
    if let Some((cls, _)) = classify_service_class_from_short_name(token) {
        cls
    } else {
        token.trim().to_ascii_uppercase()
    }
}

fn insert_unique_sig(map: &mut SignatureIndex, sig: AddedTripSignature, tidx: TripIdx) {
    map.entry(sig)
        .and_modify(|existing| {
            if *existing != Some(tidx) {
                *existing = None;
            }
        })
        .or_insert(Some(tidx));
}

fn build_signature_index(tt: &Timetable) -> SignatureIndex {
    let mut map: SignatureIndex = HashMap::with_capacity(tt.n_trips());
    for (i, tr) in tt.trips().iter().enumerate() {
        let tidx = TripIdx(i as u32);
        let stops = tt.stops_of_trip(tidx);
        let times = tt.stop_times_of_trip(tidx);
        let (Some(&first_s), Some(&last_s), Some(first_t)) =
            (stops.first(), stops.last(), times.first())
        else {
            continue;
        };
        let (Some(origin), Some(dest), Some(line)) = (
            tt.stop(first_s).map(|s| s.id.clone()),
            tt.stop(last_s).map(|s| s.id.clone()),
            tt.line(tr.line),
        ) else {
            continue;
        };
        let base_sig = AddedTripSignature {
            service_date: tr.service_date,
            service_class: line.service_class.clone(),
            line_token: line.short_name.clone(),
            origin_stop: origin.clone(),
            dest_stop: dest.clone(),
            first_dep: first_t.dep,
        };
        insert_unique_sig(&mut map, base_sig, tidx);
        if line.gtfs_id.as_str() != line.short_name && !line.gtfs_id.as_str().is_empty() {
            let rid_sig = AddedTripSignature {
                service_date: tr.service_date,
                service_class: infer_class_from_token(line.gtfs_id.as_str()),
                line_token: line.gtfs_id.as_str().to_string(),
                origin_stop: origin,
                dest_stop: dest,
                first_dep: first_t.dep,
            };
            insert_unique_sig(&mut map, rid_sig, tidx);
        }
    }
    map
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

    fn mini_tt(duplicate_trip: bool) -> (Timetable, NaiveDate, TripId, TripId) {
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
                id: StopId::new("A").unwrap(),
                name: "A".into(),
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
                id: StopId::new("B").unwrap(),
                name: "B".into(),
                lat: 51.0,
                lon: 9.0,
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
                id: RouteId::new("S1_ROUTE").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "S1".into(),
                long_name: String::new(),
                route_type: 109,
                service_class: "S".into(),
                is_long_distance: false,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let t1_id = TripId::new("T1").unwrap();
        let t2_id = TripId::new("T2").unwrap();
        for tid in if duplicate_trip {
            vec![t1_id.clone(), t2_id.clone()]
        } else {
            vec![t1_id.clone()]
        } {
            b.add_trip(RawTrip {
                feed: fv,
                line_key: line,
                id: tid,
                service_date: d,
                short_name: "S1".into(),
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
        (b.build().unwrap(), d, t1_id, t2_id)
    }

    #[test]
    fn infer_class_matches_gtfs_rules() {
        assert_eq!(infer_class_from_token("S1"), "S");
        assert_eq!(infer_class_from_token("s12"), "S");
        assert_eq!(infer_class_from_token("STUTT"), "STUTT");
        assert_eq!(infer_class_from_token("REX 1"), "REX 1");
        assert_eq!(infer_class_from_token("RE 70"), "RE");
        assert_eq!(infer_class_from_token("ICE 22"), "ICE");
        assert_eq!(infer_class_from_token("IRE 1"), "IRE");
    }

    #[test]
    fn normal_feed_skips_signature_index_lazily() {
        let (tt, _d, t1_id, _t2_id) = mini_tt(false);
        let msg = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(1_000),
            },
            entity: vec![FeedEntity {
                id: "e1".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some(t1_id.as_str().into()),
                        start_time: None,
                        start_date: Some("20261222".into()),
                        schedule_relationship: Some(TRIP_REL_SCHEDULED),
                        route_id: Some("S1_ROUTE".into()),
                    },
                    stop_time_update: vec![StopTimeUpdate {
                        stop_sequence: Some(2),
                        arrival: None,
                        departure: None,
                        stop_id: Some("B".into()),
                        schedule_relationship: Some(STU_REL_NO_DATA),
                    }],
                    timestamp: None,
                    delay: Some(300),
                }),
            }],
        };
        let pb = msg.encode_to_vec();
        let mut hc = HealthCounters::new(900);
        let mut calls = 0usize;
        let ov = decode_gtfs_rt_inner(
            &pb,
            FeedId::new("rt").unwrap(),
            EpochSec::new(1_000),
            &tt,
            &mut hc,
            1,
            |t| {
                calls += 1;
                build_signature_index(t)
            },
        )
        .unwrap();
        assert_eq!(
            calls, 0,
            "signature index must not be built without ADDED/DUPLICATED"
        );
        let t1 = *tt.trip_instances(&t1_id).first().unwrap();
        // Stop 0 unreported -> inherits tu.delay (300); Stop 1 explicit NO_DATA -> None!
        assert_eq!(ov.dep_delay_sec(t1, 0), Some(300));
        assert_eq!(ov.dep_delay_sec(t1, 1), None);
    }

    #[test]
    fn added_trip_uses_sched_dep_matches_route_id_and_skips_collisions() {
        let (tt, _d, t1_id, _t2_id) = mini_tt(false);
        let t1 = *tt.trip_instances(&t1_id).first().unwrap();
        let added_msg = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(9_999),
            },
            entity: vec![
                // Valid ADDED with rt time=1120, delay=120 => sched dep = 1000, matching route_id S1_ROUTE.
                FeedEntity {
                    id: "a1".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some("ADD1".into()),
                            start_time: None,
                            start_date: Some("20261222".into()),
                            schedule_relationship: Some(TRIP_REL_ADDED),
                            route_id: Some("S1_ROUTE".into()),
                        },
                        stop_time_update: vec![
                            StopTimeUpdate {
                                stop_sequence: Some(1),
                                arrival: None,
                                departure: Some(StopTimeEvent {
                                    delay: Some(120),
                                    time: Some(1_120),
                                    uncertainty: None,
                                }),
                                stop_id: Some("A".into()),
                                schedule_relationship: Some(0),
                            },
                            StopTimeUpdate {
                                stop_sequence: Some(2),
                                arrival: Some(StopTimeEvent {
                                    delay: None,
                                    time: Some(2_120),
                                    uncertainty: None,
                                }),
                                departure: None,
                                stop_id: Some("B".into()),
                                schedule_relationship: Some(0),
                            },
                        ],
                        timestamp: None,
                        delay: None,
                    }),
                },
                // Missing origin time -> left unmatched instead of using fetched_ts.
                FeedEntity {
                    id: "a2".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some("ADD2".into()),
                            start_time: None,
                            start_date: Some("20261222".into()),
                            schedule_relationship: Some(TRIP_REL_ADDED),
                            route_id: Some("S1_ROUTE".into()),
                        },
                        stop_time_update: vec![StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: None,
                            departure: None,
                            stop_id: Some("A".into()),
                            schedule_relationship: Some(0),
                        }],
                        timestamp: None,
                        delay: None,
                    }),
                },
            ],
        };
        let pb = added_msg.encode_to_vec();
        let mut hc = HealthCounters::new(900);
        let ov = decode_gtfs_rt_into_overlay(
            &pb,
            FeedId::new("rt").unwrap(),
            EpochSec::new(1_000),
            &tt,
            &mut hc,
            1,
        )
        .unwrap();
        assert_eq!(ov.added_trips.len(), 1);
        let added0 = ov.added_trips.first().unwrap();
        assert_eq!(added0.signature.first_dep, SchedEpoch::from_utc(1_000));
        assert_eq!(added0.matched_static, Some(t1));
        assert_eq!(ov.feed_meta.first().unwrap().unmatched_entities, 1);

        // Collision: two distinct static trips share the exact same signature -> None (ambiguous).
        let (tt_dup, _, _, _) = mini_tt(true);
        let ov_dup = decode_gtfs_rt_into_overlay(
            &pb,
            FeedId::new("rt").unwrap(),
            EpochSec::new(1_000),
            &tt_dup,
            &mut hc,
            2,
        )
        .unwrap();
        assert_eq!(ov_dup.added_trips.len(), 1);
        assert_eq!(ov_dup.added_trips.first().unwrap().matched_static, None);
    }

    #[test]
    fn rejects_differential_incrementality_and_accepts_full_dataset() {
        let (tt, _d, _t1_id, _t2_id) = mini_tt(false);
        let fid = FeedId::new("rt").unwrap();
        let mut hc = HealthCounters::new(900);

        // DIFFERENTIAL (1) must be rejected before poisoning HealthCounters.
        let diff_msg = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(1),
                timestamp: Some(2_000),
            },
            entity: vec![],
        };
        let err = decode_gtfs_rt_into_overlay(
            &diff_msg.encode_to_vec(),
            fid.clone(),
            EpochSec::new(2_000),
            &tt,
            &mut hc,
            1,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            IngestError::UnsupportedIncrementality { value: 1 }
        ));
        assert!(hc.feed_state(&fid).is_none());

        // Omitted incrementality defaults to FULL_DATASET (0) and succeeds.
        let omitted_msg = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: None,
                timestamp: Some(2_010),
            },
            entity: vec![],
        };
        assert!(
            decode_gtfs_rt_into_overlay(
                &omitted_msg.encode_to_vec(),
                fid.clone(),
                EpochSec::new(2_010),
                &tt,
                &mut hc,
                2,
            )
            .is_ok()
        );

        // Explicit FULL_DATASET (0) succeeds.
        let full_msg = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(2_020),
            },
            entity: vec![],
        };
        assert!(
            decode_gtfs_rt_into_overlay(
                &full_msg.encode_to_vec(),
                fid,
                EpochSec::new(2_020),
                &tt,
                &mut hc,
                3,
            )
            .is_ok()
        );
    }

    #[test]
    fn implausible_negative_rt_delays_below_minus_15m_are_filtered() {
        let (tt, date, t1, _t2) = mini_tt(false);
        let fid = FeedId::new("fv_free").unwrap();
        let mut hc = HealthCounters::new(180);
        let msg = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(2_020),
            },
            entity: vec![FeedEntity {
                id: "e1".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some(t1.to_string()),
                        route_id: None,
                        start_time: None,
                        start_date: Some(date.format("%Y%m%d").to_string()),
                        schedule_relationship: None,
                    },
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            stop_id: None,
                            arrival: Some(StopTimeEvent {
                                delay: Some(-3420),
                                time: None,
                                uncertainty: None,
                            }),
                            departure: Some(StopTimeEvent {
                                delay: Some(-3420),
                                time: None,
                                uncertainty: None,
                            }),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(2),
                            stop_id: None,
                            arrival: Some(StopTimeEvent {
                                delay: Some(-300),
                                time: None,
                                uncertainty: None,
                            }),
                            departure: None,
                            schedule_relationship: None,
                        },
                    ],
                    timestamp: Some(2_020),
                    delay: None,
                }),
            }],
        };
        let ov = decode_gtfs_rt_into_overlay(
            &msg.encode_to_vec(),
            fid.clone(),
            EpochSec::new(2_020),
            &tt,
            &mut hc,
            1,
        )
        .unwrap();
        let tidx = tt.trip_idx(&t1, date).unwrap();
        // -3420s (-57m) dropped as implausible; -300s (-5m) preserved.
        assert_eq!(ov.arr_delay_sec(tidx, 0), None);
        assert_eq!(ov.dep_delay_sec(tidx, 0), None);
        assert_eq!(ov.arr_delay_sec(tidx, 1), Some(-300));

        // Trip-level tu.delay = Some(-3420) must also be filtered so it never
        // leaks into unreported stops or trip_delay_sec fallback.
        let msg_trip = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(2_025),
            },
            entity: vec![FeedEntity {
                id: "e2".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some(t1.to_string()),
                        route_id: None,
                        start_time: None,
                        start_date: Some(date.format("%Y%m%d").to_string()),
                        schedule_relationship: None,
                    },
                    stop_time_update: vec![StopTimeUpdate {
                        stop_sequence: Some(2),
                        stop_id: None,
                        arrival: None,
                        departure: Some(StopTimeEvent {
                            delay: Some(120),
                            time: None,
                            uncertainty: None,
                        }),
                        schedule_relationship: None,
                    }],
                    timestamp: Some(2_025),
                    delay: Some(-3420),
                }),
            }],
        };
        let ov_trip = decode_gtfs_rt_into_overlay(
            &msg_trip.encode_to_vec(),
            fid,
            EpochSec::new(2_025),
            &tt,
            &mut hc,
            2,
        )
        .unwrap();
        assert_eq!(ov_trip.trip_rt(tidx).unwrap().trip_delay_sec, None);
        assert_eq!(ov_trip.arr_delay_sec(tidx, 0), None);
        assert_eq!(ov_trip.arr_delay_sec(tidx, 1), None);
        assert_eq!(ov_trip.dep_delay_sec(tidx, 1), Some(120));
    }

    #[test]
    fn same_cluster_ifopt_track_swap_resolves_target_platform_code() {
        use rtr_core::{AgencyId, ClusterEpoch, LevelTag, OpenLicense, OperatorUid};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopIdx, StopTime, TransferPolicy,
        };

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let parent_id = StopId::new("de:08111:6115").unwrap();
        let _s_parent = b
            .add_stop(RawStop {
                feed: fv,
                id: parent_id.clone(),
                name: "Stuttgart Hbf".into(),
                lat: 48.7840,
                lon: 9.1816,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_p4 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("de:08111:6115:1:4").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.7840,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: Some(parent_id.clone()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("4".into()),
                global_ref: None,
            })
            .unwrap();
        let s_p7 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("de:08111:6115:1:7").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.7840,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: Some(parent_id.clone()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some(" 7 A ".into()),
                global_ref: None,
            })
            .unwrap();
        let s_p_ifopt_only = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("de:08111:6115:1:9").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.7840,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: Some(parent_id),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("de:08111:6115:1:9".into()),
                global_ref: None,
            })
            .unwrap();
        let s_dest = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("de:08111:6000:1:2").unwrap(),
                name: "Esslingen".into(),
                lat: 48.7420,
                lon: 9.3000,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".into()),
                global_ref: None,
            })
            .unwrap();
        let _unused = s_p_ifopt_only;
        let op = OperatorUid::from_parts(
            &FeedId::new("delfi").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("R_RE1").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(op),
                agency_name: None,
                short_name: "RE 1".into(),
                long_name: "RE 1".into(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let t1_id = TripId::new("T_SWAP").unwrap();
        let t2_id = TripId::new("T_SWAP_MISSING_PC").unwrap();
        for tid in [&t1_id, &t2_id] {
            b.add_trip(RawTrip {
                feed: fv,
                line_key: line,
                id: tid.clone(),
                service_date: date,
                short_name: "RE 1".into(),
                headsign: "Esslingen".into(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        s_p4,
                        StopTime {
                            arr: SchedEpoch::from_utc(1_000),
                            dep: SchedEpoch::from_utc(1_000),
                            seq: 1,
                            pickup: true,
                            drop_off: false,
                        },
                    ),
                    (
                        s_dest,
                        StopTime {
                            arr: SchedEpoch::from_utc(2_000),
                            dep: SchedEpoch::from_utc(2_000),
                            seq: 2,
                            pickup: false,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        let tt = b.build().unwrap();
        assert_eq!(tt.cluster_of(StopIdx(s_p4)), tt.cluster_of(StopIdx(s_p7)));
        assert_eq!(
            tt.cluster_of(StopIdx(s_p4)),
            tt.cluster_of(StopIdx(s_p_ifopt_only))
        );

        let fid = FeedId::new("rt").unwrap();
        let mut hc = HealthCounters::new(900);
        let msg = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(2_000),
            },
            entity: vec![
                // Target stop has clean platform_code ("7 A") -> resolved in track_overrides.
                FeedEntity {
                    id: "e_swap_clean".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some(t1_id.to_string()),
                            route_id: None,
                            start_time: None,
                            start_date: Some(date.format("%Y%m%d").to_string()),
                            schedule_relationship: None,
                        },
                        stop_time_update: vec![StopTimeUpdate {
                            stop_sequence: Some(1),
                            stop_id: Some("de:08111:6115:1:7".into()),
                            arrival: None,
                            departure: None,
                            schedule_relationship: None,
                        }],
                        timestamp: Some(2_000),
                        delay: None,
                    }),
                },
                // Target stop has raw IFOPT in platform_code -> track_changed=true, no IFOPT leaked.
                FeedEntity {
                    id: "e_swap_ifopt_pc".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some(t2_id.to_string()),
                            route_id: None,
                            start_time: None,
                            start_date: Some(date.format("%Y%m%d").to_string()),
                            schedule_relationship: None,
                        },
                        stop_time_update: vec![StopTimeUpdate {
                            stop_sequence: Some(1),
                            stop_id: Some("de:08111:6115:1:9".into()),
                            arrival: None,
                            departure: None,
                            schedule_relationship: None,
                        }],
                        timestamp: Some(2_000),
                        delay: None,
                    }),
                },
            ],
        };

        let ov = decode_gtfs_rt_into_overlay(
            &msg.encode_to_vec(),
            fid,
            EpochSec::new(2_000),
            &tt,
            &mut hc,
            1,
        )
        .unwrap();

        let t1 = tt.trip_idx(&t1_id, date).unwrap();
        assert_eq!(ov.trip_state(t1), RealtimeState::TrackChanged);
        assert!(ov.stop_event(t1, 0).track_changed);
        assert_eq!(ov.live_track_at(t1, 0), Some("7 A"));

        let t2 = tt.trip_idx(&t2_id, date).unwrap();
        assert_eq!(ov.trip_state(t2), RealtimeState::TrackChanged);
        assert!(ov.stop_event(t2, 0).track_changed);
        assert_eq!(ov.live_track_at(t2, 0), None);
        assert!(ov.trip_rt(t2).unwrap().track_overrides.is_empty());
    }
}
