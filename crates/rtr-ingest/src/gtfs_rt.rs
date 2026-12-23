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
use rtr_core::{EpochSec, FeedId, OpenLicense, RealtimeState, SchedEpoch, StopId, TripId};
use rtr_timetable::{
    AddedTrip, AddedTripSignature, FeedRtMeta, RtOverlay, StopEventRt, StopTime, Timetable,
    TripIdx, TripRt,
};

pub use crate::crosswalk::{clean_platform_label, normalize_platform_base};
use crate::error::IngestError;
use crate::gtfs::classify_service_class_from_short_name;
use crate::health::HealthCounters;
use crate::time::parse_yyyymmdd;

/// Minimum plausible signed GTFS-RT / OpenBoards delay in seconds (`-15 min`).
/// Delays more negative than this are dropped to prevent time-travel edges.
/// There is intentionally **no** `+3 h` upper cap: real rail disruptions exceed `+200 min`.
pub const MAX_PLAUSIBLE_EARLY_SEC: i32 = -900;

/// Minimum neighbor delay (seconds) required on **both** immediate neighbors
/// to treat a near-zero interior stop delay as bogus upstream telemetry (`+15 min`).
///
/// Confirmed live against `https://realtime.gtfs.de/realtime-free.pb`: upstream
/// occasionally emits `0..+5 min` interior stop delays between strongly delayed
/// stops (e.g. `+44m -> 0/0m -> +44m`).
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

/// Filters implausible negative delays (`< -900 s`) while preserving arbitrarily
/// large positive delays.
#[inline]
pub const fn sanitize_delay(delay_sec: i32) -> Option<i32> {
    if delay_sec >= MAX_PLAUSIBLE_EARLY_SEC {
        Some(delay_sec)
    } else {
        None
    }
}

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

/// GTFS-RT v2 `FeedMessage` variant that also decodes field 5 `alert` entities.
#[derive(Clone, PartialEq, Message)]
pub struct RawFeedMessage {
    #[prost(message, required, tag = "1")]
    pub header: FeedHeader,
    #[prost(message, repeated, tag = "2")]
    pub entity: Vec<RawFeedEntity>,
}

/// GTFS-RT v2 `FeedEntity` variant preserving backwards compatibility for
/// existing 3-field [`FeedEntity`] struct literals while decoding field 5 alerts.
#[derive(Clone, PartialEq, Message)]
pub struct RawFeedEntity {
    #[prost(string, required, tag = "1")]
    pub id: String,
    #[prost(bool, optional, tag = "2")]
    pub is_deleted: Option<bool>,
    #[prost(message, optional, tag = "3")]
    pub trip_update: Option<TripUpdate>,
    #[prost(message, optional, tag = "5")]
    pub alert: Option<Alert>,
}

#[derive(Clone, PartialEq, Message)]
pub struct Alert {
    #[prost(message, repeated, tag = "1")]
    pub active_period: Vec<TimeRange>,
    #[prost(message, repeated, tag = "5")]
    pub informed_entity: Vec<EntitySelector>,
    #[prost(int32, optional, tag = "6")]
    pub cause: Option<i32>,
    #[prost(int32, optional, tag = "7")]
    pub effect: Option<i32>,
    #[prost(message, optional, tag = "8")]
    pub url: Option<TranslatedString>,
    #[prost(message, optional, tag = "10")]
    pub header_text: Option<TranslatedString>,
    #[prost(message, optional, tag = "11")]
    pub description_text: Option<TranslatedString>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TimeRange {
    #[prost(uint64, optional, tag = "1")]
    pub start: Option<u64>,
    #[prost(uint64, optional, tag = "2")]
    pub end: Option<u64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct EntitySelector {
    #[prost(string, optional, tag = "1")]
    pub agency_id: Option<String>,
    #[prost(string, optional, tag = "2")]
    pub route_id: Option<String>,
    #[prost(int32, optional, tag = "3")]
    pub route_type: Option<i32>,
    #[prost(message, optional, tag = "4")]
    pub trip: Option<TripDescriptor>,
    #[prost(string, optional, tag = "5")]
    pub stop_id: Option<String>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TranslatedString {
    #[prost(message, repeated, tag = "1")]
    pub translation: Vec<Translation>,
}

#[derive(Clone, PartialEq, Message)]
pub struct Translation {
    #[prost(string, required, tag = "1")]
    pub text: String,
    #[prost(string, optional, tag = "2")]
    pub language: Option<String>,
}

/// Summary counters returned by [`decode_gtfs_rt_into_overlay_with_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GtfsRtDecodeStats {
    pub matched_trips: u64,
    pub unmatched_entities: u64,
    pub added_trips: u64,
    pub cancelled_trips: u64,
    pub alerts_count: u64,
    /// Number of bogus interior near-zero or single-half delay dips repaired
    /// by conservative interpolation between strongly delayed neighbors.
    pub bogus_dips_suppressed: u64,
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
///
/// Defaults `FeedRtMeta.license_tag` to `"cc_by_sa_4"`; callers decoding a
/// CC-BY-4.0 feed (e.g. `gtfs.de`) should prefer
/// [`decode_gtfs_rt_into_overlay_with_license`].
pub fn decode_gtfs_rt_into_overlay(
    bytes: &[u8],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    health: &mut HealthCounters,
    generation: u64,
) -> Result<RtOverlay, IngestError> {
    decode_gtfs_rt_into_overlay_with_license(
        bytes,
        feed_id,
        fetched_ts,
        tt,
        health,
        generation,
        OpenLicense::CcBySa4,
    )
}

/// Same as [`decode_gtfs_rt_into_overlay`], explicitly stamping `license` on
/// [`FeedRtMeta::license_tag`].
pub fn decode_gtfs_rt_into_overlay_with_license(
    bytes: &[u8],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    health: &mut HealthCounters,
    generation: u64,
    license: OpenLicense,
) -> Result<RtOverlay, IngestError> {
    let (ov, _stats) = decode_gtfs_rt_into_overlay_with_stats(
        bytes, feed_id, fetched_ts, tt, health, generation, license,
    )?;
    Ok(ov)
}

/// Decodes GTFS-RT protobuf bytes (including field 5 `alert` entities) and
/// returns both the [`RtOverlay`] and [`GtfsRtDecodeStats`].
pub fn decode_gtfs_rt_into_overlay_with_stats(
    bytes: &[u8],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    health: &mut HealthCounters,
    generation: u64,
    license: OpenLicense,
) -> Result<(RtOverlay, GtfsRtDecodeStats), IngestError> {
    decode_gtfs_rt_inner(
        bytes,
        feed_id,
        fetched_ts,
        tt,
        health,
        generation,
        license,
        build_signature_index,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_gtfs_rt_inner(
    bytes: &[u8],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    health: &mut HealthCounters,
    generation: u64,
    license: OpenLicense,
    mut sig_builder: impl FnMut(&Timetable) -> SignatureIndex,
) -> Result<(RtOverlay, GtfsRtDecodeStats), IngestError> {
    let msg = RawFeedMessage::decode(bytes).map_err(|e| IngestError::Protobuf(e.to_string()))?;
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
    let mut alerts_count = 0u64;
    let mut bogus_dips_suppressed = 0u64;

    // Built lazily only when an ADDED/DUPLICATED entity is encountered.
    let mut sig_index: Option<SignatureIndex> = None;

    for ent in msg.entity {
        if ent.is_deleted.unwrap_or(false) {
            continue;
        }
        if ent.alert.is_some() {
            alerts_count = alerts_count.saturating_add(1);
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
                    let delay = e.delay.and_then(sanitize_delay).map_or(0i64, i64::from);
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
            let line = matched_static
                .and_then(|tidx| tt.trip(tidx))
                .and_then(|tr| tt.line(tr.line))
                .cloned();
            let matched_sched_stops = matched_static.map(|tidx| tt.stop_times_of_trip(tidx));
            let matched_trip_stops = matched_static.map(|tidx| tt.stops_of_trip(tidx));

            let mut stops = Vec::with_capacity(tu.stop_time_update.len());
            let mut sched_times = Vec::with_capacity(tu.stop_time_update.len());
            let mut rt_events = Vec::with_capacity(tu.stop_time_update.len());
            let mut prev_sched = first_dep_epoch;
            for (pos, stu) in tu.stop_time_update.iter().enumerate() {
                let matched_pos = matched_sched_stops.and_then(|ss| {
                    stu.stop_sequence
                        .and_then(|seq| ss.iter().position(|st| st.seq == seq))
                        .or_else(|| {
                            let sid = stu.stop_id.as_deref()?;
                            let target_stop = tt.stop_idx_str(sid)?;
                            let ts = matched_trip_stops?;
                            ts.iter().position(|&s| s == target_stop)
                        })
                });
                let Some(sidx) = stu
                    .stop_id
                    .as_deref()
                    .and_then(|s| tt.stop_idx_str(s))
                    .or_else(|| {
                        let ts = matched_trip_stops?;
                        ts.get(matched_pos.unwrap_or(pos)).copied()
                    })
                else {
                    continue;
                };
                let stu_rel = stu.schedule_relationship.unwrap_or(0);
                let arr_delay = stu
                    .arrival
                    .as_ref()
                    .and_then(|a| a.delay)
                    .and_then(sanitize_delay);
                let dep_delay = stu
                    .departure
                    .as_ref()
                    .and_then(|d| d.delay)
                    .and_then(sanitize_delay);
                let fallback_st =
                    matched_sched_stops.and_then(|ss| ss.get(matched_pos.unwrap_or(pos)));
                let arr_sched = stu
                    .arrival
                    .as_ref()
                    .and_then(|e| {
                        let t = e.time?;
                        let d = arr_delay.map_or(0i64, i64::from);
                        t.checked_sub(d)
                    })
                    .map(SchedEpoch::from_utc)
                    .or_else(|| fallback_st.map(|st| st.arr))
                    .unwrap_or(prev_sched);
                let dep_sched = stu
                    .departure
                    .as_ref()
                    .and_then(|e| {
                        let t = e.time?;
                        let d = dep_delay.map_or(0i64, i64::from);
                        t.checked_sub(d)
                    })
                    .map(SchedEpoch::from_utc)
                    .or_else(|| fallback_st.map(|st| st.dep))
                    .unwrap_or(arr_sched);
                prev_sched = dep_sched;
                let seq = stu
                    .stop_sequence
                    .or_else(|| fallback_st.map(|st| st.seq))
                    .unwrap_or(pos as u32);
                let ev = if stu_rel == STU_REL_SKIPPED {
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::Skipped,
                        track_changed: false,
                        uncertainty_sec: None,
                    }
                } else if stu_rel == STU_REL_NO_DATA {
                    StopEventRt::NO_DATA
                } else {
                    StopEventRt::from_delays(arr_delay, dep_delay)
                };
                stops.push(sidx);
                sched_times.push(StopTime {
                    arr: arr_sched,
                    dep: dep_sched,
                    seq,
                    pickup: true,
                    drop_off: true,
                });
                rt_events.push(ev);
            }

            // If this ADDED/DUPLICATED trip cleanly matched a unique static trip,
            // apply its stop-time updates into overlay.trips so routing sees live
            // delays/skips immediately (while keeping the AddedTrip record too).
            if let Some(tidx) = matched_static
                && !overlay.contains_trip(tidx)
            {
                let (mut trip_rt, dips) = build_trip_rt_from_updates(tt, tidx, &tu, tu_ts);
                bogus_dips_suppressed = bogus_dips_suppressed.saturating_add(dips);
                if trip_rt.state == RealtimeState::NoData {
                    trip_rt.state = state;
                }
                overlay.set_trip(tidx, trip_rt);
            }

            let idx = overlay.added_trips.len();
            overlay.added_by_signature.entry(sig.clone()).or_insert(idx);
            overlay.added_trips.push(AddedTrip {
                rt_trip_id,
                feed: feed_id.clone(),
                signature: sig,
                line,
                stops,
                sched_times,
                rt_events,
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

        let (trip_rt, dips) = build_trip_rt_from_updates(tt, trip_idx, &tu, tu_ts);
        bogus_dips_suppressed = bogus_dips_suppressed.saturating_add(dips);
        overlay.set_trip(trip_idx, trip_rt);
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
        license_tag: Some(license.as_tag().to_string()),
    });

    health.update_from_overlay(tt, &overlay, fetched_ts);
    let stats = GtfsRtDecodeStats {
        matched_trips,
        unmatched_entities,
        added_trips: added_count,
        cancelled_trips: cancelled_count,
        alerts_count,
        bogus_dips_suppressed,
    };
    Ok((overlay, stats))
}

/// Conservatively repairs bogus interior near-zero dips (and single-half dips)
/// emitted by upstream `gtfs.de` between strongly delayed immediate neighbors.
///
/// Leaves 1-stop/2-stop trips, origin/terminus stops, and unavailable/`NoData`
/// stops untouched. Full-stop dips require scheduled dwell `<= 5 min`;
/// single-half dips at longer dwells only trigger when the gap greatly exceeds
/// `dwell_sec` (arrival dip: `dep - arr >= dwell_sec + 15 min`; departure dip:
/// `arr - dep > dwell_sec`, i.e. physically impossible `rt_dep < rt_arr`).
fn suppress_bogus_interior_dips(stop_events: &mut [StopEventRt], sched_stops: &[StopTime]) -> u64 {
    let n = stop_events.len();
    if n < 3 || sched_stops.len() < n {
        return 0;
    }
    // Read neighbors from an immutable snapshot so repairing stop `i` cannot
    // cascade into stop `i + 1`.
    let snap = stop_events.to_vec();
    let mut suppressed = 0u64;

    for pos in 1..(n - 1) {
        let (Some(&prev), Some(&curr), Some(&next), Some(sched)) = (
            snap.get(pos - 1),
            snap.get(pos),
            snap.get(pos + 1),
            sched_stops.get(pos),
        ) else {
            continue;
        };
        if prev.is_unavailable()
            || prev.state == RealtimeState::NoData
            || curr.is_unavailable()
            || curr.state == RealtimeState::NoData
            || next.is_unavailable()
            || next.state == RealtimeState::NoData
        {
            continue;
        }
        let dwell_sec = sched.dep.get().saturating_sub(sched.arr.get()).max(0);
        let is_short_dwell = dwell_sec <= INTERIOR_DIP_MAX_SCHED_DWELL_SEC;
        let Some(prev_d) = prev.dep_delay_sec.or(prev.arr_delay_sec) else {
            continue;
        };
        let Some(next_d) = next.arr_delay_sec.or(next.dep_delay_sec) else {
            continue;
        };

        let Some(slot) = stop_events.get_mut(pos) else {
            continue;
        };

        // Case A: full-stop near-zero dip between two strongly delayed neighbors
        // (e.g. +44m -> 0/0m -> +44m, +50m -> 0/+1m -> +49m) at short dwells.
        let curr_rep = curr.dep_delay_sec.or(curr.arr_delay_sec);
        let all_curr_low = curr_rep.is_some()
            && curr
                .arr_delay_sec
                .is_none_or(|d| d <= INTERIOR_DIP_MAX_CURR_DELAY_SEC)
            && curr
                .dep_delay_sec
                .is_none_or(|d| d <= INTERIOR_DIP_MAX_CURR_DELAY_SEC);
        if is_short_dwell
            && prev_d >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
            && next_d >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
            && all_curr_low
        {
            let interp = ((i64::from(prev_d) + i64::from(next_d)) / 2) as i32;
            let arr_d = curr.arr_delay_sec.map(|_| interp);
            let dep_d = curr.dep_delay_sec.map(|_| interp);
            let mut repaired = StopEventRt::from_delays(arr_d, dep_d);
            repaired.track_changed = curr.track_changed;
            repaired.uncertainty_sec = None;
            *slot = repaired;
            suppressed = suppressed.saturating_add(1);
            continue;
        }

        // Case B: single-half bogus dip where either arrival or departure drops
        // by >= 15 min relative to BOTH adjacent references (e.g. prev_dep=+89m,
        // curr_arr=+12m, curr_dep=+89m, next_arr=+89m). On longer dwells (> 5 min),
        // require the intra-stop gap to clearly exceed scheduled dwell so planned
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

            if prev_d >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
                && d >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
                && prev_d.saturating_sub(a) >= INTERIOR_DIP_HALF_MIN_DROP_SEC
                && arr_gap_sec >= min_arr_gap
            {
                arr_d = Some(((i64::from(prev_d) + i64::from(d)) / 2) as i32);
                changed = true;
            } else if a >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
                && next_d >= INTERIOR_DIP_MIN_NEIGHBOR_DELAY_SEC
                && dep_gap_sec >= i64::from(INTERIOR_DIP_HALF_MIN_DROP_SEC)
                && next_d.saturating_sub(d) >= INTERIOR_DIP_HALF_MIN_DROP_SEC
                && dep_exceeds_dwell
            {
                dep_d = Some(((i64::from(a) + i64::from(next_d)) / 2) as i32);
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

    suppressed
}

fn build_trip_rt_from_updates(
    tt: &Timetable,
    trip_idx: TripIdx,
    tu: &TripUpdate,
    tu_ts: Option<EpochSec>,
) -> (TripRt, u64) {
    let sched_stops = tt.stop_times_of_trip(trip_idx);
    let trip_stops = tt.stops_of_trip(trip_idx);
    let trip_delay = tu.delay.and_then(sanitize_delay);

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

    let dips_suppressed = suppress_bogus_interior_dips(&mut stop_events, sched_stops);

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

    (
        TripRt {
            trip_delay_sec: trip_delay,
            state: trip_state,
            stop_events,
            update_ts: tu_ts,
            track_overrides,
        },
        dips_suppressed,
    )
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
        let (ov, _stats) = decode_gtfs_rt_inner(
            &pb,
            FeedId::new("rt").unwrap(),
            EpochSec::new(1_000),
            &tt,
            &mut hc,
            1,
            OpenLicense::CcBy4,
            |t| {
                calls += 1;
                build_signature_index(t)
            },
        )
        .unwrap();
        assert_eq!(
            ov.feed_meta.first().unwrap().license_tag.as_deref(),
            Some("cc_by_4")
        );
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
        assert_eq!(added0.stops.len(), 2);
        assert_eq!(added0.sched_times.len(), 2);
        assert_eq!(
            added0.sched_times.first().unwrap().dep,
            SchedEpoch::from_utc(1_000)
        );
        assert_eq!(
            added0.sched_times.get(1).unwrap().arr,
            SchedEpoch::from_utc(2_120)
        );
        assert!(ov.contains_trip(t1));
        assert_eq!(ov.dep_delay_sec(t1, 0), Some(120));
        assert_eq!(ov.feed_meta.first().unwrap().unmatched_entities, 1);
        assert_eq!(
            ov.feed_meta.first().unwrap().license_tag.as_deref(),
            Some("cc_by_sa_4")
        );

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

    #[test]
    fn parses_alert_entities_and_sanitizes_added_trip_without_upper_cap() {
        let (tt, _d, t1_id, _t2_id) = mini_tt(false);
        let t1 = *tt.trip_instances(&t1_id).first().unwrap();
        let msg = RawFeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(2_000),
            },
            entity: vec![
                RawFeedEntity {
                    id: "alert-1".into(),
                    is_deleted: None,
                    trip_update: None,
                    alert: Some(Alert {
                        active_period: vec![TimeRange {
                            start: Some(1_000),
                            end: Some(5_000),
                        }],
                        informed_entity: vec![EntitySelector {
                            agency_id: None,
                            route_id: Some("S1_ROUTE".into()),
                            route_type: None,
                            trip: None,
                            stop_id: Some("A".into()),
                        }],
                        cause: Some(2),
                        effect: Some(3),
                        url: None,
                        header_text: Some(TranslatedString {
                            translation: vec![Translation {
                                text: "Signal fault".into(),
                                language: Some("en".into()),
                            }],
                        }),
                        description_text: None,
                    }),
                },
                RawFeedEntity {
                    id: "added-big-delay".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some("ADD_BIG".into()),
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
                                    delay: Some(14_400), // +4h must NOT be capped!
                                    time: Some(15_400),
                                    uncertainty: None,
                                }),
                                stop_id: Some("A".into()),
                                schedule_relationship: Some(0),
                            },
                            StopTimeUpdate {
                                stop_sequence: Some(2),
                                arrival: Some(StopTimeEvent {
                                    delay: Some(-1_200), // < -900s must be clamped!
                                    time: Some(800),
                                    uncertainty: None,
                                }),
                                departure: None,
                                stop_id: Some("B".into()),
                                schedule_relationship: Some(0),
                            },
                        ],
                        timestamp: Some(2_000),
                        delay: None,
                    }),
                    alert: None,
                },
            ],
        };
        let mut hc = HealthCounters::new(900);
        let (ov, stats) = decode_gtfs_rt_into_overlay_with_stats(
            &msg.encode_to_vec(),
            FeedId::new("rt").unwrap(),
            EpochSec::new(2_000),
            &tt,
            &mut hc,
            1,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats.alerts_count, 1);
        assert_eq!(stats.unmatched_entities, 0);
        assert_eq!(stats.added_trips, 1);
        let added = ov.added_trips.first().unwrap();
        assert_eq!(added.matched_static, Some(t1));
        assert_eq!(added.stops.len(), 2);
        assert_eq!(added.rt_events.first().unwrap().dep_delay_sec, Some(14_400));
        assert_eq!(added.rt_events.get(1).unwrap().arr_delay_sec, None);
    }

    #[test]
    fn added_trip_partial_stop_time_update_aligns_by_stop_sequence() {
        let (tt, _d, t1_id, _t2_id) = mini_tt(false);
        let t1 = *tt.trip_instances(&t1_id).first().unwrap();
        let msg = RawFeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(2_000),
            },
            entity: vec![RawFeedEntity {
                id: "added-partial".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("ADD_PARTIAL".into()),
                        start_time: None,
                        start_date: Some("20261222".into()),
                        schedule_relationship: Some(TRIP_REL_ADDED),
                        route_id: Some("S1_ROUTE".into()),
                    },
                    // First STU carries stop A's time so signature matches t1;
                    // second entry tests seq alignment by omitting stop_id on seq 2.
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: None,
                            departure: Some(StopTimeEvent {
                                delay: Some(0),
                                time: Some(1_000),
                                uncertainty: None,
                            }),
                            stop_id: Some("A".into()),
                            schedule_relationship: Some(0),
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(2),
                            arrival: Some(StopTimeEvent {
                                delay: Some(60),
                                time: None,
                                uncertainty: None,
                            }),
                            departure: None,
                            stop_id: Some("B".into()),
                            schedule_relationship: Some(0),
                        },
                    ],
                    timestamp: Some(2_000),
                    delay: None,
                }),
                alert: None,
            }],
        };
        let mut hc = HealthCounters::new(900);
        let (ov, _) = decode_gtfs_rt_into_overlay_with_stats(
            &msg.encode_to_vec(),
            FeedId::new("rt").unwrap(),
            EpochSec::new(2_000),
            &tt,
            &mut hc,
            1,
            OpenLicense::CcBy4,
        )
        .unwrap();
        let added = ov.added_trips.first().unwrap();
        assert_eq!(added.matched_static, Some(t1));
        assert_eq!(
            added.sched_times.get(1).unwrap().arr,
            SchedEpoch::from_utc(2_000)
        );
        assert_eq!(added.sched_times.get(1).unwrap().seq, 2);
    }

    fn make_multi_stop_tt(mid_dwell_sec: i64, n_stops: usize) -> (Timetable, NaiveDate, TripId) {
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
        let mut stop_times = Vec::with_capacity(n_stops);
        let mut t_cursor = 10_000i64;
        for i in 0..n_stops {
            let s = b
                .add_stop(RawStop {
                    feed: fv,
                    id: StopId::new(format!("S{i}")).unwrap(),
                    name: format!("Stop {i}"),
                    lat: 52.0 + (i as f64) * 0.05,
                    lon: 13.0,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap();
            let arr = t_cursor;
            let dwell = if i > 0 && i + 1 < n_stops {
                mid_dwell_sec
            } else {
                0
            };
            let dep = arr + dwell;
            t_cursor = dep + 600;
            stop_times.push((
                s,
                StopTime {
                    arr: SchedEpoch::from_utc(arr),
                    dep: SchedEpoch::from_utc(dep),
                    seq: (i as u32) + 1,
                    pickup: true,
                    drop_off: true,
                },
            ));
        }
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("ICE10_ROUTE").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 10".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let tid = TripId::new("T_MULTI").unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: tid.clone(),
            service_date: d,
            short_name: "ICE 10".into(),
            headsign: "Berlin".into(),
            direction_id: None,
            block_id: None,
            stop_times,
        });
        (b.build().unwrap(), d, tid)
    }

    fn encode_delays_msg(tid: &TripId, d: NaiveDate, delays: &[(u32, i32, i32)]) -> Vec<u8> {
        let msg = RawFeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(12_000),
            },
            entity: vec![RawFeedEntity {
                id: "e1".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some(tid.to_string()),
                        start_time: None,
                        start_date: Some(d.format("%Y%m%d").to_string()),
                        schedule_relationship: Some(TRIP_REL_SCHEDULED),
                        route_id: None,
                    },
                    stop_time_update: delays
                        .iter()
                        .map(|&(seq, arr, dep)| StopTimeUpdate {
                            stop_sequence: Some(seq),
                            arrival: Some(StopTimeEvent {
                                delay: Some(arr),
                                time: None,
                                uncertainty: None,
                            }),
                            departure: Some(StopTimeEvent {
                                delay: Some(dep),
                                time: None,
                                uncertainty: None,
                            }),
                            stop_id: None,
                            schedule_relationship: Some(0),
                        })
                        .collect(),
                    timestamp: Some(12_000),
                    delay: None,
                }),
                alert: None,
            }],
        };
        msg.encode_to_vec()
    }

    #[test]
    fn suppresses_bogus_interior_near_zero_and_single_half_dips() {
        let (tt, d, tid) = make_multi_stop_tt(120, 3);
        let tidx = tt.trip_idx(&tid, d).unwrap();
        let fid = FeedId::new("gtfs_de").unwrap();

        // Full-stop interior dip: RE1 (+50m -> 0/+1m -> +49m) -> midpoint +2970s.
        let pb_full = encode_delays_msg(&tid, d, &[(1, 3000, 3000), (2, 0, 60), (3, 2940, 2940)]);
        let mut hc = HealthCounters::new(900);
        let (ov, stats) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_full,
            fid.clone(),
            EpochSec::new(12_000),
            &tt,
            &mut hc,
            1,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats.bogus_dips_suppressed, 1);
        assert_eq!(ov.arr_delay_sec(tidx, 1), Some(2970));
        assert_eq!(ov.dep_delay_sec(tidx, 1), Some(2970));

        // Single-half arrival dip (ICE 10 / 957 Berlin Hbf): +89m -> arr +12m / dep +89m -> +89m.
        let pb_half_arr =
            encode_delays_msg(&tid, d, &[(1, 5340, 5340), (2, 720, 5340), (3, 5340, 5340)]);
        let (ov_ha, stats_ha) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_half_arr,
            fid.clone(),
            EpochSec::new(12_000),
            &tt,
            &mut hc,
            2,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_ha.bogus_dips_suppressed, 1);
        assert_eq!(ov_ha.arr_delay_sec(tidx, 1), Some(5340));
        assert_eq!(ov_ha.dep_delay_sec(tidx, 1), Some(5340));

        // Mirror single-half departure dip: +60m -> arr +60m / dep +5m -> +60m.
        let pb_half_dep =
            encode_delays_msg(&tid, d, &[(1, 3600, 3600), (2, 3600, 300), (3, 3600, 3600)]);
        let (ov_hd, stats_hd) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_half_dep,
            fid,
            EpochSec::new(12_000),
            &tt,
            &mut hc,
            3,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_hd.bogus_dips_suppressed, 1);
        assert_eq!(ov_hd.arr_delay_sec(tidx, 1), Some(3600));
        assert_eq!(ov_hd.dep_delay_sec(tidx, 1), Some(3600));
    }

    #[test]
    fn preserves_legitimate_ontime_terminal_recovery_long_dwell_and_two_stop_trips() {
        let fid = FeedId::new("gtfs_de").unwrap();
        let mut hc = HealthCounters::new(900);

        // 1. All on-time -> untouched.
        let (tt, d, tid) = make_multi_stop_tt(120, 3);
        let tidx = tt.trip_idx(&tid, d).unwrap();
        let pb_ontime = encode_delays_msg(&tid, d, &[(1, 0, 0), (2, 0, 0), (3, 0, 0)]);
        let (ov, stats) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_ontime,
            fid.clone(),
            EpochSec::new(12_000),
            &tt,
            &mut hc,
            1,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats.bogus_dips_suppressed, 0);
        assert_eq!(ov.dep_delay_sec(tidx, 1), Some(0));

        // 2. Genuine terminal recovery (+20m -> +10m -> 0m) -> untouched.
        let pb_rec = encode_delays_msg(&tid, d, &[(1, 1200, 1200), (2, 600, 600), (3, 0, 0)]);
        let (ov_rec, stats_rec) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_rec,
            fid.clone(),
            EpochSec::new(12_000),
            &tt,
            &mut hc,
            2,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_rec.bogus_dips_suppressed, 0);
        assert_eq!(ov_rec.dep_delay_sec(tidx, 1), Some(600));
        assert_eq!(ov_rec.arr_delay_sec(tidx, 2), Some(0));

        // 3. Neighbors below +15m threshold (+10m -> 0m -> +10m) -> untouched.
        let pb_mod = encode_delays_msg(&tid, d, &[(1, 600, 600), (2, 0, 0), (3, 600, 600)]);
        let (ov_mod, stats_mod) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_mod,
            fid.clone(),
            EpochSec::new(12_000),
            &tt,
            &mut hc,
            3,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_mod.bogus_dips_suppressed, 0);
        assert_eq!(ov_mod.dep_delay_sec(tidx, 1), Some(0));

        // 4. Long scheduled dwell (900s > 300s) -> untouched.
        let (tt_dwell, d_dwell, tid_dwell) = make_multi_stop_tt(900, 3);
        let tidx_dwell = tt_dwell.trip_idx(&tid_dwell, d_dwell).unwrap();
        let pb_dwell = encode_delays_msg(
            &tid_dwell,
            d_dwell,
            &[(1, 1800, 1800), (2, 0, 0), (3, 1800, 1800)],
        );
        let (ov_dwell, stats_dwell) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_dwell,
            fid.clone(),
            EpochSec::new(12_000),
            &tt_dwell,
            &mut hc,
            4,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_dwell.bogus_dips_suppressed, 0);
        assert_eq!(ov_dwell.dep_delay_sec(tidx_dwell, 1), Some(0));

        // 5. 2-stop trip -> untouched.
        let (tt2, d2, tid2) = make_multi_stop_tt(0, 2);
        let tidx2 = tt2.trip_idx(&tid2, d2).unwrap();
        let pb2 = encode_delays_msg(&tid2, d2, &[(1, 1800, 1800), (2, 0, 0)]);
        let (ov2, stats2) = decode_gtfs_rt_into_overlay_with_stats(
            &pb2,
            fid,
            EpochSec::new(12_000),
            &tt2,
            &mut hc,
            5,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats2.bogus_dips_suppressed, 0);
        assert_eq!(ov2.arr_delay_sec(tidx2, 1), Some(0));
    }

    #[test]
    fn repairs_long_dwell_physically_impossible_single_half_dips_without_clobbering_recovery() {
        let fid = FeedId::new("gtfs_de").unwrap();
        let mut hc = HealthCounters::new(900);

        // 1. ICE 10 Berlin Hbf style: 7 min (420s > 300s) scheduled dwell,
        //    +89m -> arr +12m / dep +89m -> +89m. Repaired to +89m.
        let (tt_hbf, d_hbf, tid_hbf) = make_multi_stop_tt(420, 3);
        let tidx_hbf = tt_hbf.trip_idx(&tid_hbf, d_hbf).unwrap();
        let pb_hbf = encode_delays_msg(
            &tid_hbf,
            d_hbf,
            &[(1, 5340, 5340), (2, 720, 5340), (3, 5340, 5340)],
        );
        let (ov_hbf, stats_hbf) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_hbf,
            fid.clone(),
            EpochSec::new(12_000),
            &tt_hbf,
            &mut hc,
            10,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_hbf.bogus_dips_suppressed, 1);
        assert_eq!(ov_hbf.arr_delay_sec(tidx_hbf, 1), Some(5340));
        assert_eq!(ov_hbf.dep_delay_sec(tidx_hbf, 1), Some(5340));

        // 2. Mirror departure dip at 10 min (600s) dwell: arr +60m, dep +5m
        //    implies rt_dep 45 min BEFORE rt_arr -> repaired to +60m.
        let (tt_dep, d_dep, tid_dep) = make_multi_stop_tt(600, 3);
        let tidx_dep = tt_dep.trip_idx(&tid_dep, d_dep).unwrap();
        let pb_dep = encode_delays_msg(
            &tid_dep,
            d_dep,
            &[(1, 3600, 3600), (2, 3600, 300), (3, 3600, 3600)],
        );
        let (ov_dep, stats_dep) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_dep,
            fid.clone(),
            EpochSec::new(12_000),
            &tt_dep,
            &mut hc,
            11,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_dep.bogus_dips_suppressed, 1);
        assert_eq!(ov_dep.arr_delay_sec(tidx_dep, 1), Some(3600));
        assert_eq!(ov_dep.dep_delay_sec(tidx_dep, 1), Some(3600));

        // 3. Legitimate long-dwell recovery (15 min = 900s dwell, +30m -> arr +30m / dep +15m -> +15m)
        //    must stay untouched.
        let (tt_rec, d_rec, tid_rec) = make_multi_stop_tt(900, 3);
        let tidx_rec = tt_rec.trip_idx(&tid_rec, d_rec).unwrap();
        let pb_rec = encode_delays_msg(
            &tid_rec,
            d_rec,
            &[(1, 1800, 1800), (2, 1800, 900), (3, 900, 900)],
        );
        let (ov_rec, stats_rec) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_rec,
            fid.clone(),
            EpochSec::new(12_000),
            &tt_rec,
            &mut hc,
            12,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_rec.bogus_dips_suppressed, 0);
        assert_eq!(ov_rec.arr_delay_sec(tidx_rec, 1), Some(1800));
        assert_eq!(ov_rec.dep_delay_sec(tidx_rec, 1), Some(900));

        // 4. Exact zero-dwell departure at 30 min (1800s) dwell (arr +30m / dep 0m -> rt_dep == rt_arr)
        //    must stay untouched.
        let (tt_zd, d_zd, tid_zd) = make_multi_stop_tt(1800, 3);
        let tidx_zd = tt_zd.trip_idx(&tid_zd, d_zd).unwrap();
        let pb_zd = encode_delays_msg(
            &tid_zd,
            d_zd,
            &[(1, 1800, 1800), (2, 1800, 0), (3, 1800, 1800)],
        );
        let (ov_zd, stats_zd) = decode_gtfs_rt_into_overlay_with_stats(
            &pb_zd,
            fid,
            EpochSec::new(12_000),
            &tt_zd,
            &mut hc,
            13,
            OpenLicense::CcBy4,
        )
        .unwrap();
        assert_eq!(stats_zd.bogus_dips_suppressed, 0);
        assert_eq!(ov_zd.dep_delay_sec(tidx_zd, 1), Some(0));
    }
}
