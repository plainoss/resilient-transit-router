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

/// GTFS-RT `TripDescriptor.ScheduleRelationship` values.
const TRIP_REL_SCHEDULED: i32 = 0;
const TRIP_REL_ADDED: i32 = 1;
const TRIP_REL_UNSCHEDULED: i32 = 2;
const TRIP_REL_CANCELED: i32 = 3;
const TRIP_REL_DUPLICATED: i32 = 5;

/// GTFS-RT `StopTimeUpdate.ScheduleRelationship` values.
const STU_REL_SKIPPED: i32 = 1;
const STU_REL_NO_DATA: i32 = 2;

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
    let msg = FeedMessage::decode(bytes).map_err(|e| IngestError::Protobuf(e.to_string()))?;
    let payload_sha256 = HealthCounters::payload_hash(bytes);
    let entity_count = msg.entity.len() as u64;
    let _changed = health.record_feed_payload(feed_id.clone(), bytes, fetched_ts, entity_count);
    let last_entity_change_ts = health
        .feed_state(&feed_id)
        .map_or(fetched_ts, |s| s.last_entity_change_ts);

    let feed_ts = msg
        .header
        .timestamp
        .and_then(|t| i64::try_from(t).ok())
        .map(EpochSec::new);

    let mut overlay = RtOverlay {
        snapshot_ts: feed_ts.or(Some(fetched_ts)),
        generation,
        trips: HashMap::new(),
        added_trips: Vec::new(),
        added_by_signature: HashMap::new(),
        feed_meta: Vec::new(),
    };

    let mut matched_trips = 0u64;
    let mut unmatched_entities = 0u64;
    let mut added_count = 0u64;
    let mut cancelled_count = 0u64;

    // Precompute dynamic trip signature -> TripIdx for ADDED/DUPLICATED matching.
    let sig_index = build_signature_index(tt);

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
            let first_dep_epoch = first_stu
                .and_then(|s| s.departure.as_ref().or(s.arrival.as_ref()))
                .and_then(|e| e.time)
                .map(SchedEpoch::from_utc)
                .unwrap_or_else(|| SchedEpoch::from_utc(fetched_ts.get()));
            let line_token = tu.trip.route_id.clone().unwrap_or_default();
            let sig = AddedTripSignature {
                service_date: sdate,
                service_class: infer_class_from_token(&line_token),
                line_token,
                origin_stop,
                dest_stop,
                first_dep: first_dep_epoch,
            };
            let matched_static = sig_index.get(&sig).copied();
            let idx = overlay.added_trips.len();
            overlay.added_by_signature.insert(sig.clone(), idx);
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

        let mut stop_events = vec![StopEventRt::NO_DATA; sched_stops.len()];
        let mut track_overrides: Vec<(u32, String)> = Vec::new();
        let mut max_pos_delay: Option<i32> = tu.delay.filter(|&d| d > 0);
        let mut min_neg_delay: Option<i32> = tu.delay.filter(|&d| d < 0);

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

            let arr_delay = stu.arrival.as_ref().and_then(|ev| {
                ev.delay.or_else(|| {
                    ev.time
                        .and_then(|t| t.checked_sub(sched.arr.get()))
                        .and_then(|d| i32::try_from(d).ok())
                })
            });
            let dep_delay = stu.departure.as_ref().and_then(|ev| {
                ev.delay.or_else(|| {
                    ev.time
                        .and_then(|t| t.checked_sub(sched.dep.get()))
                        .and_then(|d| i32::try_from(d).ok())
                })
            });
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
                track_overrides.push((pos as u32, sid_raw.to_string()));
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
        } else if !track_overrides.is_empty() {
            RealtimeState::TrackChanged
        } else if tu.delay == Some(0)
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
                trip_delay_sec: tu.delay,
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

fn infer_class_from_token(token: &str) -> String {
    let up = token.trim().to_ascii_uppercase();
    for p in ["ICE", "ECE", "IC", "EC", "RE", "RB", "S"] {
        if up.starts_with(p) {
            return p.to_string();
        }
    }
    up
}

fn build_signature_index(tt: &Timetable) -> HashMap<AddedTripSignature, TripIdx> {
    let mut map = HashMap::with_capacity(tt.n_trips());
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
        map.insert(
            AddedTripSignature {
                service_date: tr.service_date,
                service_class: line.service_class.clone(),
                line_token: line.short_name.clone(),
                origin_stop: origin,
                dest_stop: dest,
                first_dep: first_t.dep,
            },
            tidx,
        );
    }
    map
}
