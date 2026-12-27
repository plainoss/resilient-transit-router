#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]
//! Streaming EU XML feed parsers (`SIRI-ET`), kept behind `feature = "eu-xml"`
//! so default and edge builds never link XML parsers.
//!
//! # License invariant
//! Decoded `has-a.name` SIRI-ET overlays are wrapped strictly in
//! [`OpenPayload`] stamped [`OpenLicense::CcBy4`] (`"cc_by_4"`), matching
//! `FeedRtMeta.license_tag` and every emitted [`StopProvenance`].
//!
//! # Live `has-a.name` SIRI-ET schema guards (Phase 0 & #10 review)
//! - No `<RecordedAtTime>` -> falls back to `<ResponseTimestamp>`, then `fetched_ts`.
//! - No `<DepartureStatus>` / `<ArrivalStatus>` -> parses
//!   `<DepartureBoardingActivity>` (`noBoarding`) and
//!   `<ArrivalBoardingActivity>` (`noAlighting`). Single-sided `noBoarding`
//!   (drop-off-only) or `noAlighting` (pickup-only) is **never** mapped to
//!   [`RealtimeState::Skipped`]; a call becomes `Skipped` only on
//!   `<Cancellation>true</Cancellation>` or when **both** `noBoarding` and
//!   `noAlighting` are set.
//! - Trip-level [`RealtimeState::Cancelled`] escalates **only** when
//!   `IsCompleteStopSequence=true` and all calls are explicitly cancelled.
//! - No `<AimedQuayName>` / `<ExpectedQuayName>` -> parses
//!   `<DeparturePlatformName>` / `<ArrivalPlatformName>`. On `gtfs.de` where
//!   static `platform_code` is `None`, `track_changed` is **never** flagged
//!   `true`; `track_overrides` is still populated for display.
//! - `<IsCompleteStopSequence>false</IsCompleteStopSequence>` never treats
//!   omitted calls as cancelled.
//! - `<ExtraCall>true</ExtraCall>` may arrive out of chronological order with
//!   synthetic `VisitNumber` (e.g. `100`): calls are sorted chronologically by
//!   aimed UTC timestamp before matching, and `VisitNumber` is never assumed to
//!   equal GTFS `stop_sequence`.
//! - Foreign stop references (`at:`, `ch:`, `pl:`, `it:`, `nl:`, `fr:`, `be:`,
//!   etc., and unmapped non-`80` 12-digit EVAs) are skipped cleanly without
//!   dropping German calls of the same journey.

use std::io::{Error as IoError, ErrorKind};

use chrono::{DateTime, NaiveDate};
use quick_xml::events::Event;
use quick_xml::reader::Reader;
use rtr_core::{EpochSec, FeedId, OpenLicense, OpenPayload, RealtimeState};
use rtr_timetable::{
    FeedRtMeta, RtOverlay, StopEventRt, StopProvenance, Timetable, TripIdx, TripRt,
};
use sha2::{Digest, Sha256};

use crate::crosswalk::{
    DEFAULT_TRIP_MATCH_TOLERANCE_SEC, StationCrosswalk, StopResolveOutcome, TieredStopResolver,
    TripEventKind, TripMatchKey, TripMatcher, clean_platform_label, normalize_ifopt_ref,
    normalize_platform_base, normalize_train_category, normalize_train_number,
};
use crate::error::IngestError;
use crate::health::HealthCounters;
use crate::{LicensedRtOverlay, LiveRtAdapter};

const MAX_XML_DEPTH: usize = 64;
const MAX_LEAF_TEXT_BYTES: usize = 4096;
const MAX_JOURNEYS: usize = 200_000;
const MAX_CALLS_PER_JOURNEY: usize = 2_000;

#[cfg(feature = "gtfs")]
#[inline]
const fn sanitize_delay_sec(delay_sec: i32) -> Option<i32> {
    crate::gtfs_rt::sanitize_delay(delay_sec)
}

#[cfg(not(feature = "gtfs"))]
#[inline]
const fn sanitize_delay_sec(delay_sec: i32) -> Option<i32> {
    if delay_sec >= -900 {
        Some(delay_sec)
    } else {
        None
    }
}

/// Placeholder descriptor for a future EU XML feed parser (kept for compatibility).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EuXmlFeedSpec {
    pub name: String,
    pub license: OpenLicense,
}

/// Legacy stub — wraps an empty buffer in [`OpenPayload`].
pub fn parse_eu_xml_stub(spec: &EuXmlFeedSpec) -> OpenPayload<Vec<u8>> {
    OpenPayload::new(spec.license, Vec::new())
}

/// Diagnostic counters emitted by [`decode_siri_et_into_overlay`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SiriEtDecodeStats {
    pub journey_count: u64,
    pub call_count: u64,
    pub matched_trips: u64,
    pub matched_calls: u64,
    pub unmatched_journeys: u64,
    pub unmatched_calls: u64,
    pub foreign_calls_skipped: u64,
    pub cancelled_calls: u64,
    pub cancelled_trips: u64,
    pub extra_calls: u64,
    pub no_boarding_calls: u64,
    pub no_alighting_calls: u64,
    pub both_no_boarding_alighting_skipped: u64,
    pub platform_swaps: u64,
    pub early_clamped_delays: u64,
}

/// Result of decoding a SIRI-ET XML snapshot into a [`RtOverlay`].
#[derive(Debug, Clone)]
pub struct SiriEtOverlayResult {
    pub overlay: RtOverlay,
    pub stats: SiriEtDecodeStats,
    /// Canonical content SHA-256 hex digest excluding volatile `<ResponseTimestamp>`.
    pub content_sha256: String,
    /// Parsed `<ResponseTimestamp>` from `<ServiceDelivery>`, if present.
    pub response_timestamp: Option<EpochSec>,
}

#[derive(Debug, Clone, Default)]
struct SiriEstimatedCall {
    stop_point_ref: Option<String>,
    visit_number: Option<u32>,
    aimed_arrival_sec: Option<i64>,
    expected_arrival_sec: Option<i64>,
    aimed_departure_sec: Option<i64>,
    expected_departure_sec: Option<i64>,
    arrival_platform: Option<String>,
    departure_platform: Option<String>,
    no_boarding: bool,
    no_alighting: bool,
    cancelled: bool,
    extra_call: bool,
    recorded_at_sec: Option<i64>,
    original_index: usize,
}

impl SiriEstimatedCall {
    fn sort_epoch(&self) -> i64 {
        self.aimed_arrival_sec
            .or(self.aimed_departure_sec)
            .unwrap_or(i64::MAX)
    }
}

#[derive(Debug, Clone, Default)]
struct SiriVehicleJourney {
    dated_ref: Option<String>,
    data_frame_date: Option<NaiveDate>,
    product_category: Option<String>,
    line_ref: Option<String>,
    published_line_name: Option<String>,
    recorded_at_sec: Option<i64>,
    is_complete_stop_sequence: bool,
    calls: Vec<SiriEstimatedCall>,
}

struct ParsedSiriEt {
    response_timestamp: Option<EpochSec>,
    journeys: Vec<SiriVehicleJourney>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeafTarget {
    ResponseTimestamp,
    DataFrameRef,
    DatedVehicleJourneyRef,
    ProductCategoryRef,
    LineRef,
    PublishedLineName,
    JourneyRecordedAtTime,
    IsCompleteStopSequence,
    StopPointRef,
    VisitNumber,
    AimedArrivalTime,
    ExpectedArrivalTime,
    AimedDepartureTime,
    ExpectedDepartureTime,
    ArrivalPlatformName,
    DeparturePlatformName,
    ArrivalBoardingActivity,
    DepartureBoardingActivity,
    Cancellation,
    ExtraCall,
    CallRecordedAtTime,
}

/// [`LiveRtAdapter`] implementation for `has-a.name` SIRI-ET XML feeds (`CcBy4`).
#[derive(Debug, Clone)]
pub struct SiriEtAdapter {
    pub feed_id: FeedId,
}

impl SiriEtAdapter {
    pub fn new(feed_id: FeedId) -> Self {
        Self { feed_id }
    }

    pub fn has_a_name(feed_id: FeedId) -> Self {
        Self { feed_id }
    }
}

impl LiveRtAdapter for SiriEtAdapter {
    fn feed_id(&self) -> &str {
        self.feed_id.as_str()
    }

    fn is_commercial_gated(&self) -> bool {
        false
    }

    fn license_tag(&self) -> &'static str {
        OpenLicense::CcBy4.as_tag()
    }

    fn decode_bytes_into_overlay(
        &self,
        bytes: &[u8],
        fetched_ts: EpochSec,
        tt: &Timetable,
        crosswalk: &mut StationCrosswalk,
        resolver: &TieredStopResolver,
        matcher: &TripMatcher,
        health: &mut HealthCounters,
        generation: u64,
    ) -> Result<LicensedRtOverlay, IngestError> {
        let payload = decode_siri_et_into_overlay(
            bytes,
            self.feed_id.clone(),
            fetched_ts,
            tt,
            crosswalk,
            resolver,
            matcher,
            health,
            generation,
        )?;
        Ok(LicensedRtOverlay::Open(payload.map(|r| r.overlay)))
    }
}

/// Computes a canonical SHA-256 hex digest over parsed SIRI-ET journey content,
/// excluding volatile `<ResponseTimestamp>` wrapper metadata, whitespace, and
/// XML element ordering.
pub fn siri_et_canonical_sha256(xml_bytes: &[u8]) -> Result<String, IngestError> {
    let parsed = parse_siri_et_xml(xml_bytes)?;
    Ok(compute_canonical_sha256(&parsed.journeys))
}

/// Decodes a SIRI-ET XML payload into an [`RtOverlay`] wrapped strictly in
/// [`OpenPayload`] with [`OpenLicense::CcBy4`].
#[allow(clippy::too_many_arguments)]
pub fn decode_siri_et_into_overlay(
    xml_bytes: &[u8],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    crosswalk: &StationCrosswalk,
    resolver: &TieredStopResolver,
    matcher: &TripMatcher,
    health: &mut HealthCounters,
    generation: u64,
) -> Result<OpenPayload<SiriEtOverlayResult>, IngestError> {
    let parsed = parse_siri_et_xml(xml_bytes)?;
    let response_ts = parsed.response_timestamp;
    let content_sha256 = compute_canonical_sha256(&parsed.journeys);

    let mut stats = SiriEtDecodeStats {
        journey_count: parsed.journeys.len() as u64,
        ..SiriEtDecodeStats::default()
    };

    let mut overlay = RtOverlay::empty();
    overlay.snapshot_ts = Some(response_ts.unwrap_or(fetched_ts));
    overlay.generation = generation;

    let license_tag = OpenLicense::CcBy4.as_tag();

    for mut journey in parsed.journeys {
        stats.call_count = stats.call_count.saturating_add(journey.calls.len() as u64);

        // Sort calls chronologically so out-of-order ExtraCall entries (e.g.
        // RJX 262 VisitNumber=100) are processed in true time order.
        journey.calls.sort_by_key(|c| {
            (
                c.sort_epoch(),
                c.visit_number.unwrap_or(u32::MAX),
                c.original_index,
            )
        });

        let journey_all_cancelled = journey.is_complete_stop_sequence
            && !journey.calls.is_empty()
            && journey.calls.iter().all(|c| c.cancelled);

        let raw_cat = journey.product_category.as_deref().unwrap_or("");
        let norm_cat = normalize_train_category(raw_cat);
        let train_num = journey.line_ref.as_deref().and_then(normalize_train_number);
        let synthesized_line = match (&norm_cat, &train_num) {
            (c, Some(n)) if !c.is_empty() => Some(format!("{c} {n}")),
            _ => journey
                .published_line_name
                .clone()
                .or_else(|| journey.line_ref.clone()),
        };

        // Pass 1: pre-resolve every call's stop reference so foreign calls are
        // skipped cleanly without affecting DE calls of the same journey.
        let mut resolved_calls: Vec<(rtr_timetable::ClusterIdx, &SiriEstimatedCall)> =
            Vec::with_capacity(journey.calls.len());
        let mut journey_had_de_call = false;

        for call in &journey.calls {
            if call.extra_call {
                stats.extra_calls = stats.extra_calls.saturating_add(1);
            }
            if call.no_boarding {
                stats.no_boarding_calls = stats.no_boarding_calls.saturating_add(1);
            }
            if call.no_alighting {
                stats.no_alighting_calls = stats.no_alighting_calls.saturating_add(1);
            }

            let Some(stop_ref) = call.stop_point_ref.as_deref() else {
                stats.unmatched_calls = stats.unmatched_calls.saturating_add(1);
                continue;
            };
            let clean_stop_ref = strip_repeated_ifopt_g_suffix(stop_ref);
            let (eva, ifopt) = if normalize_ifopt_ref(clean_stop_ref).is_some() {
                (None, Some(clean_stop_ref))
            } else {
                (Some(clean_stop_ref), None)
            };

            let cluster = match resolver.resolve(eva, ifopt, None, None, crosswalk) {
                StopResolveOutcome::Resolved { cluster, .. } => cluster,
                StopResolveOutcome::ForeignSkipped => {
                    stats.foreign_calls_skipped = stats.foreign_calls_skipped.saturating_add(1);
                    continue;
                }
                StopResolveOutcome::Unmatched => {
                    stats.unmatched_calls = stats.unmatched_calls.saturating_add(1);
                    continue;
                }
            };
            journey_had_de_call = true;
            resolved_calls.push((cluster, call));
        }

        // Pass 2: match the journey's static trip from the first non-ExtraCall
        // that resolves unambiguously.
        let mut matched_trip: Option<TripIdx> = None;
        for &(cluster, call) in &resolved_calls {
            if call.extra_call {
                continue;
            }
            if let Some(m) = match_trip_for_call(
                tt,
                matcher,
                &norm_cat,
                train_num.as_deref(),
                synthesized_line.as_deref(),
                journey.data_frame_date,
                cluster,
                call,
            ) {
                matched_trip = Some(m.trip_idx);
                break;
            }
        }

        // Fallback for opaque GTFS feeds (e.g. `gtfs.de` `fv_free.zip`, which
        // lacks `trip_short_name` and stores line numbers rather than train
        // numbers): unambiguous multi-stop `(cluster, aimed_time, cat_family)`.
        if matched_trip.is_none() {
            let sig_calls: Vec<(rtr_timetable::ClusterIdx, TripEventKind, EpochSec)> =
                resolved_calls
                    .iter()
                    .filter(|(_, call)| !call.extra_call)
                    .filter_map(|&(cluster, call)| {
                        if let Some(dep_sec) = call.aimed_departure_sec {
                            Some((cluster, TripEventKind::Departure, EpochSec::new(dep_sec)))
                        } else {
                            call.aimed_arrival_sec.map(|arr_sec| {
                                (cluster, TripEventKind::Arrival, EpochSec::new(arr_sec))
                            })
                        }
                    })
                    .collect();
            if sig_calls.len() >= 2 {
                // Stop-sequence fingerprint primary matcher: prefers exact/family category
                // as a tie-breaker and matches opaque `"FV"` routes with >= 3 monotonic calls
                // without a hardcoded `"FV"` retry.
                matched_trip = matcher.match_by_stop_fingerprint(tt, &sig_calls, &norm_cat, 60);
            }
        }

        let Some(tidx) = matched_trip else {
            if journey_had_de_call {
                stats.unmatched_journeys = stats.unmatched_journeys.saturating_add(1);
                stats.unmatched_calls = stats
                    .unmatched_calls
                    .saturating_add(resolved_calls.len() as u64);
            }
            continue;
        };

        // Pass 3: map EVERY resolved call (including earlier calls before the
        // anchor match point, e.g. if call 0 had an ambiguous tie) onto `tidx`.
        let mut matched_calls: Vec<(usize, &SiriEstimatedCall, rtr_timetable::ClusterIdx)> =
            Vec::with_capacity(resolved_calls.len());
        for (cluster, call) in resolved_calls {
            match find_stop_pos_on_trip(tt, tidx, cluster, call) {
                Some(pos) => matched_calls.push((pos, call, cluster)),
                None => {
                    if !call.extra_call {
                        stats.unmatched_calls = stats.unmatched_calls.saturating_add(1);
                    }
                }
            }
        }

        stats.matched_trips = stats.matched_trips.saturating_add(1);
        let n_stops = tt.stop_times_of_trip(tidx).len();
        let trip_obs_ts = journey
            .recorded_at_sec
            .map(EpochSec::new)
            .or(response_ts)
            .unwrap_or(fetched_ts);

        let trip_rt = overlay.trips.entry(tidx).or_insert_with(|| TripRt {
            trip_delay_sec: None,
            state: RealtimeState::NoData,
            stop_events: vec![StopEventRt::NO_DATA; n_stops],
            update_ts: Some(trip_obs_ts),
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        });
        if trip_rt.stop_events.len() < n_stops {
            trip_rt.stop_events.resize(n_stops, StopEventRt::NO_DATA);
        }
        trip_rt.update_ts = Some(trip_obs_ts);
        // Propagate live numeric train number for long-distance SIRI-ET runs
        // (e.g. `ICE 593` or opaque `"FV"` -> `"WB 965"` on `gtfs.de` `fv_free.zip`).
        if let Some(raw_num) = train_num.as_deref()
            && let Some(tr_cls) = tt
                .trip(tidx)
                .and_then(|tr| tt.line(tr.line))
                .filter(|l| l.is_long_distance)
                .map(|l| l.service_class.as_str())
            && let Some(value) =
                crate::crosswalk::format_fv_train_number_override(&norm_cat, raw_num, tr_cls)
        {
            trip_rt.train_number_override = Some(value);
            trip_rt.train_number_provenance = Some(rtr_timetable::OverrideProvenance {
                source_id: feed_id.to_string(),
                license_tag: license_tag.to_string(),
                recorded_at: Some(trip_obs_ts),
            });
        }

        let mut prov_updates: Vec<(usize, StopProvenance)> =
            Vec::with_capacity(matched_calls.len());

        for (pos, call, _cluster) in matched_calls {
            stats.matched_calls = stats.matched_calls.saturating_add(1);
            let call_obs_ts = call
                .recorded_at_sec
                .or(journey.recorded_at_sec)
                .map(EpochSec::new)
                .or(response_ts)
                .unwrap_or(fetched_ts);

            let arr_delay = compute_delay_sec(
                call.aimed_arrival_sec,
                call.expected_arrival_sec,
                &mut stats,
            );
            let dep_delay = compute_delay_sec(
                call.aimed_departure_sec,
                call.expected_departure_sec,
                &mut stats,
            );

            // CRITICAL #10 finding #4:
            // Single-sided noBoarding (drop-off-only) or noAlighting (pickup-only)
            // MUST NOT be mapped to RealtimeState::Skipped!
            let is_skipped = call.cancelled || (call.no_boarding && call.no_alighting);
            if call.cancelled {
                stats.cancelled_calls = stats.cancelled_calls.saturating_add(1);
            } else if call.no_boarding && call.no_alighting {
                stats.both_no_boarding_alighting_skipped =
                    stats.both_no_boarding_alighting_skipped.saturating_add(1);
            }

            // CRITICAL #10 finding #5:
            // Static platform_code is always None on gtfs.de!
            // NEVER flag track_changed = true when static platform_code is None.
            let static_platform = tt
                .stops_of_trip(tidx)
                .get(pos)
                .and_then(|&s| tt.stop(s))
                .and_then(|s| clean_platform_label(s.platform_code.as_deref()));
            let live_platform = clean_platform_label(call.departure_platform.as_deref())
                .or_else(|| clean_platform_label(call.arrival_platform.as_deref()));
            let track_changed = if is_skipped {
                false
            } else {
                match (static_platform.as_deref(), live_platform.as_deref()) {
                    (Some(sched), Some(live)) => {
                        normalize_platform_base(sched) != normalize_platform_base(live)
                    }
                    _ => false,
                }
            };
            if track_changed {
                stats.platform_swaps = stats.platform_swaps.saturating_add(1);
            }

            if let Some(slot) = trip_rt.stop_events.get_mut(pos) {
                if is_skipped {
                    *slot = StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::Skipped,
                        track_changed: false,
                        uncertainty_sec: None,
                    };
                } else {
                    let merged_arr = arr_delay.or(slot.arr_delay_sec);
                    let merged_dep = dep_delay.or(slot.dep_delay_sec);
                    let mut next_ev = StopEventRt::from_delays(merged_arr, merged_dep);
                    next_ev.track_changed = slot.track_changed || track_changed;
                    if next_ev.track_changed && next_ev.state == RealtimeState::NoData {
                        next_ev.state = RealtimeState::TrackChanged;
                    }
                    *slot = next_ev;
                }
            }

            // Still populate track_overrides for display whenever live platform is known
            // and either swapped or static platform_code is absent.
            if let Some(live) = live_platform
                && !is_skipped
                && (track_changed || static_platform.is_none())
                && let Ok(pos_u32) = u32::try_from(pos)
            {
                if let Some((_, existing)) = trip_rt
                    .track_overrides
                    .iter_mut()
                    .find(|(p, _)| *p == pos_u32)
                {
                    *existing = live;
                } else {
                    trip_rt.track_overrides.push((pos_u32, live));
                }
                let prov = rtr_timetable::OverrideProvenance {
                    source_id: feed_id.to_string(),
                    license_tag: license_tag.to_string(),
                    recorded_at: Some(call_obs_ts),
                };
                if let Some((_, existing_p)) = trip_rt
                    .track_override_provenance
                    .iter_mut()
                    .find(|(p, _)| *p == pos_u32)
                {
                    *existing_p = prov;
                } else {
                    trip_rt.track_override_provenance.push((pos_u32, prov));
                }
            }

            prov_updates.push((
                pos,
                StopProvenance {
                    obs_ts: Some(call_obs_ts),
                    source_id: Some(feed_id.clone()),
                    license_tag: Some(license_tag.to_string()),
                },
            ));
        }

        if journey_all_cancelled {
            trip_rt.state = RealtimeState::Cancelled;
            trip_rt.trip_delay_sec = None;
            stats.cancelled_trips = stats.cancelled_trips.saturating_add(1);
        } else if trip_rt.state != RealtimeState::Cancelled {
            trip_rt.state = recompute_trip_state(&trip_rt.stop_events, &trip_rt.track_overrides);
        }

        for (pos, prov) in prov_updates {
            overlay.set_stop_provenance(tidx, pos, prov);
        }
    }

    stats.matched_trips = overlay.trips.len() as u64;

    let _ = health.record_feed_payload_with_hash(
        feed_id.clone(),
        content_sha256.clone(),
        fetched_ts,
        stats.journey_count,
    );
    let last_entity_change_ts = health
        .feed_state(&feed_id)
        .map(|s| s.last_entity_change_ts)
        .unwrap_or(fetched_ts);

    overlay.feed_meta.push(FeedRtMeta {
        feed_id,
        feed_idx: None,
        feed_timestamp: response_ts,
        last_fetched_ts: fetched_ts,
        last_entity_change_ts,
        payload_sha256: content_sha256.clone(),
        entity_count: stats.journey_count,
        matched_trips: stats.matched_trips,
        unmatched_entities: stats.unmatched_journeys,
        added_trips: 0,
        cancelled_trips: stats.cancelled_trips,
        license_tag: Some(license_tag.to_string()),
    });

    overlay.rebuild_fast_index(tt.n_trips());
    health.update_from_overlay(tt, &overlay, fetched_ts);

    Ok(OpenPayload::new(
        OpenLicense::CcBy4,
        SiriEtOverlayResult {
            overlay,
            stats,
            content_sha256,
            response_timestamp: response_ts,
        },
    ))
}

fn compute_delay_sec(
    aimed: Option<i64>,
    expected: Option<i64>,
    stats: &mut SiriEtDecodeStats,
) -> Option<i32> {
    let (a, e) = (aimed?, expected?);
    let diff = i32::try_from(e.saturating_sub(a)).ok()?;
    let sanitized = sanitize_delay_sec(diff);
    if sanitized.is_none() {
        stats.early_clamped_delays = stats.early_clamped_delays.saturating_add(1);
    }
    sanitized
}

#[allow(clippy::too_many_arguments)]
fn match_trip_for_call(
    tt: &Timetable,
    matcher: &TripMatcher,
    norm_cat: &str,
    train_num: Option<&str>,
    line_name: Option<&str>,
    service_date: Option<NaiveDate>,
    cluster: rtr_timetable::ClusterIdx,
    call: &SiriEstimatedCall,
) -> Option<crate::crosswalk::TripMatch> {
    // Try departure first when available, then arrival.
    if let Some(dep_sec) = call.aimed_departure_sec {
        let key = TripMatchKey {
            service_date,
            category: norm_cat,
            train_number: train_num,
            line_name,
            cluster,
            sched_epoch_sec: dep_sec,
            event_kind: TripEventKind::Departure,
            tolerance_sec: DEFAULT_TRIP_MATCH_TOLERANCE_SEC,
        };
        if let Some(m) = matcher.match_trip(tt, &key) {
            return Some(m);
        }
    }
    if let Some(arr_sec) = call.aimed_arrival_sec {
        let key = TripMatchKey {
            service_date,
            category: norm_cat,
            train_number: train_num,
            line_name,
            cluster,
            sched_epoch_sec: arr_sec,
            event_kind: TripEventKind::Arrival,
            tolerance_sec: DEFAULT_TRIP_MATCH_TOLERANCE_SEC,
        };
        return matcher.match_trip(tt, &key);
    }
    None
}

fn find_stop_pos_on_trip(
    tt: &Timetable,
    tidx: TripIdx,
    cluster: rtr_timetable::ClusterIdx,
    call: &SiriEstimatedCall,
) -> Option<usize> {
    let stops = tt.stops_of_trip(tidx);
    let times = tt.stop_times_of_trip(tidx);
    let mut best: Option<(u64, usize)> = None;
    for (pos, (&sidx, st)) in stops.iter().zip(times.iter()).enumerate() {
        if tt.cluster_of(sidx) != Some(cluster) {
            continue;
        }
        let diff = match (call.aimed_departure_sec, call.aimed_arrival_sec) {
            (Some(d), Some(a)) => st.dep.get().abs_diff(d).min(st.arr.get().abs_diff(a)),
            (Some(d), None) => st.dep.get().abs_diff(d),
            (None, Some(a)) => st.arr.get().abs_diff(a),
            (None, None) => continue,
        };
        if diff > DEFAULT_TRIP_MATCH_TOLERANCE_SEC.unsigned_abs() {
            continue;
        }
        if best.is_none_or(|(bd, _)| diff < bd) {
            best = Some((diff, pos));
        }
    }
    best.map(|(_, pos)| pos)
}

fn recompute_trip_state(
    events: &[StopEventRt],
    track_overrides: &[(u32, String)],
) -> RealtimeState {
    let mut saw_any = false;
    let mut saw_non_skipped = false;
    let mut all_skipped = !events.is_empty();
    let mut max_delay: Option<i32> = None;
    let mut min_early: Option<i32> = None;
    let mut saw_track_change = !track_overrides.is_empty();

    for ev in events {
        match ev.state {
            RealtimeState::NoData => {
                // Unknown stops in a partial sequence must NOT let a single
                // skipped stop escalate `trip_rt.state` to Skipped/Cancelled.
                all_skipped = false;
            }
            RealtimeState::Skipped | RealtimeState::Cancelled => {
                saw_any = true;
            }
            RealtimeState::Delayed(d) => {
                saw_any = true;
                saw_non_skipped = true;
                all_skipped = false;
                max_delay = Some(max_delay.map_or(d, |cur| cur.max(d)));
                if ev.track_changed {
                    saw_track_change = true;
                }
            }
            RealtimeState::Early(d) => {
                saw_any = true;
                saw_non_skipped = true;
                all_skipped = false;
                min_early = Some(min_early.map_or(d, |cur| cur.min(d)));
                if ev.track_changed {
                    saw_track_change = true;
                }
            }
            RealtimeState::TrackChanged => {
                saw_any = true;
                saw_non_skipped = true;
                all_skipped = false;
                saw_track_change = true;
            }
            RealtimeState::Scheduled | RealtimeState::Added | RealtimeState::Duplicated => {
                saw_any = true;
                saw_non_skipped = true;
                all_skipped = false;
                if ev.track_changed {
                    saw_track_change = true;
                }
            }
        }
    }

    if !saw_any {
        RealtimeState::NoData
    } else if all_skipped {
        // Keep partial/incomplete stop sequences from escalating to trip-level
        // Cancelled unless explicitly confirmed by IsCompleteStopSequence=true.
        RealtimeState::Skipped
    } else if let Some(d) = max_delay {
        RealtimeState::Delayed(d)
    } else if let Some(e) = min_early {
        RealtimeState::Early(e)
    } else if saw_track_change {
        RealtimeState::TrackChanged
    } else if saw_non_skipped {
        RealtimeState::Scheduled
    } else {
        // Partial sequence with skipped stop(s) and NoData elsewhere: keep
        // trip-level state non-unavailable so untouched stops remain routable.
        RealtimeState::NoData
    }
}

fn compute_canonical_sha256(journeys: &[SiriVehicleJourney]) -> String {
    let mut indices: Vec<usize> = (0..journeys.len()).collect();
    indices.sort_by(|&a, &b| {
        let (Some(ja), Some(jb)) = (journeys.get(a), journeys.get(b)) else {
            return std::cmp::Ordering::Equal;
        };
        (
            ja.dated_ref.as_deref().unwrap_or(""),
            ja.product_category.as_deref().unwrap_or(""),
            ja.line_ref.as_deref().unwrap_or(""),
            ja.is_complete_stop_sequence,
        )
            .cmp(&(
                jb.dated_ref.as_deref().unwrap_or(""),
                jb.product_category.as_deref().unwrap_or(""),
                jb.line_ref.as_deref().unwrap_or(""),
                jb.is_complete_stop_sequence,
            ))
    });

    let mut hasher = Sha256::new();
    for idx in indices {
        let Some(j) = journeys.get(idx) else {
            continue;
        };
        hash_opt_str(&mut hasher, b"J", j.dated_ref.as_deref());
        hash_opt_str(&mut hasher, b"C", j.product_category.as_deref());
        hash_opt_str(&mut hasher, b"L", j.line_ref.as_deref());
        hash_opt_str(&mut hasher, b"P", j.published_line_name.as_deref());
        hasher.update(if j.is_complete_stop_sequence {
            b"1"
        } else {
            b"0"
        });

        let mut call_indices: Vec<usize> = (0..j.calls.len()).collect();
        call_indices.sort_by(|&a, &b| {
            let (Some(ca), Some(cb)) = (j.calls.get(a), j.calls.get(b)) else {
                return std::cmp::Ordering::Equal;
            };
            (
                ca.sort_epoch(),
                ca.stop_point_ref.as_deref().unwrap_or(""),
                ca.visit_number.unwrap_or(u32::MAX),
            )
                .cmp(&(
                    cb.sort_epoch(),
                    cb.stop_point_ref.as_deref().unwrap_or(""),
                    cb.visit_number.unwrap_or(u32::MAX),
                ))
        });

        for ci in call_indices {
            let Some(c) = j.calls.get(ci) else {
                continue;
            };
            hash_opt_str(&mut hasher, b"S", c.stop_point_ref.as_deref());
            hash_opt_i64(&mut hasher, b"aa", c.aimed_arrival_sec);
            hash_opt_i64(&mut hasher, b"ea", c.expected_arrival_sec);
            hash_opt_i64(&mut hasher, b"ad", c.aimed_departure_sec);
            hash_opt_i64(&mut hasher, b"ed", c.expected_departure_sec);
            hash_opt_str(&mut hasher, b"ap", c.arrival_platform.as_deref());
            hash_opt_str(&mut hasher, b"dp", c.departure_platform.as_deref());
            let flags: u8 = u8::from(c.cancelled)
                | (u8::from(c.extra_call) << 1)
                | (u8::from(c.no_boarding) << 2)
                | (u8::from(c.no_alighting) << 3);
            hasher.update([b'f', flags, b'\n']);
        }
    }
    hex::encode(hasher.finalize())
}

fn hash_opt_str(hasher: &mut Sha256, tag: &[u8], val: Option<&str>) {
    hasher.update(tag);
    match val {
        Some(s) => {
            hasher.update([1u8]);
            hasher.update((s.len() as u64).to_le_bytes());
            hasher.update(s.as_bytes());
        }
        None => hasher.update([0u8]),
    }
}

fn hash_opt_i64(hasher: &mut Sha256, tag: &[u8], val: Option<i64>) {
    hasher.update(tag);
    match val {
        Some(v) => {
            hasher.update([1u8]);
            hasher.update(v.to_le_bytes());
        }
        None => hasher.update([0u8]),
    }
}

fn xml_err(msg: impl Into<String>) -> IngestError {
    IngestError::Io(IoError::new(ErrorKind::InvalidData, msg.into()))
}

fn parse_siri_et_xml(xml_bytes: &[u8]) -> Result<ParsedSiriEt, IngestError> {
    let mut reader = Reader::from_reader(xml_bytes);
    reader.config_mut().trim_text(false);

    let mut depth: usize = 0;
    let mut in_service_delivery = false;
    let mut in_journey = false;
    let mut in_call = false;
    let mut current_leaf: Option<(LeafTarget, usize)> = None;
    let mut text_buf = String::new();

    let mut response_timestamp: Option<EpochSec> = None;
    let mut journeys: Vec<SiriVehicleJourney> = Vec::new();
    let mut cur_journey: Option<SiriVehicleJourney> = None;
    let mut cur_call: Option<SiriEstimatedCall> = None;

    loop {
        let ev = reader
            .read_event()
            .map_err(|e| xml_err(format!("invalid SIRI-ET XML: {e}")))?;

        match ev {
            Event::Eof => break,
            Event::Start(start) => {
                depth = depth.saturating_add(1);
                if depth > MAX_XML_DEPTH {
                    return Err(xml_err("SIRI-ET XML exceeded maximum nesting depth"));
                }
                let local = start.local_name();
                let name = local.as_ref();
                match name {
                    "ServiceDelivery" => in_service_delivery = true,
                    "EstimatedVehicleJourney" => {
                        if journeys.len() >= MAX_JOURNEYS {
                            return Err(xml_err("SIRI-ET XML exceeded maximum journey count"));
                        }
                        in_journey = true;
                        cur_journey = Some(SiriVehicleJourney::default());
                    }
                    "EstimatedCall" if in_journey => {
                        let call_len = cur_journey.as_ref().map_or(0, |j| j.calls.len());
                        if call_len >= MAX_CALLS_PER_JOURNEY {
                            return Err(xml_err("SIRI-ET XML exceeded maximum calls per journey"));
                        }
                        in_call = true;
                        cur_call = Some(SiriEstimatedCall {
                            original_index: call_len,
                            ..SiriEstimatedCall::default()
                        });
                    }
                    "ResponseTimestamp" if in_service_delivery && !in_journey => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::ResponseTimestamp, depth));
                    }
                    "DataFrameRef" if in_journey && !in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::DataFrameRef, depth));
                    }
                    "DatedVehicleJourneyRef" if in_journey && !in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::DatedVehicleJourneyRef, depth));
                    }
                    "ProductCategoryRef" if in_journey && !in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::ProductCategoryRef, depth));
                    }
                    "LineRef" if in_journey && !in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::LineRef, depth));
                    }
                    "PublishedLineName" if in_journey && !in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::PublishedLineName, depth));
                    }
                    "RecordedAtTime" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::CallRecordedAtTime, depth));
                    }
                    "RecordedAtTime" if in_journey && !in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::JourneyRecordedAtTime, depth));
                    }
                    "IsCompleteStopSequence" if in_journey && !in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::IsCompleteStopSequence, depth));
                    }
                    "StopPointRef" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::StopPointRef, depth));
                    }
                    "VisitNumber" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::VisitNumber, depth));
                    }
                    "AimedArrivalTime" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::AimedArrivalTime, depth));
                    }
                    "ExpectedArrivalTime" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::ExpectedArrivalTime, depth));
                    }
                    "AimedDepartureTime" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::AimedDepartureTime, depth));
                    }
                    "ExpectedDepartureTime" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::ExpectedDepartureTime, depth));
                    }
                    "ArrivalPlatformName" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::ArrivalPlatformName, depth));
                    }
                    "DeparturePlatformName" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::DeparturePlatformName, depth));
                    }
                    "ArrivalBoardingActivity" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::ArrivalBoardingActivity, depth));
                    }
                    "DepartureBoardingActivity" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::DepartureBoardingActivity, depth));
                    }
                    "Cancellation" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::Cancellation, depth));
                    }
                    "ExtraCall" if in_call => {
                        text_buf.clear();
                        current_leaf = Some((LeafTarget::ExtraCall, depth));
                    }
                    _ => {}
                }
            }
            Event::End(end) => {
                if let Some((target, leaf_depth)) = current_leaf
                    && depth == leaf_depth
                {
                    apply_leaf(
                        target,
                        text_buf.trim(),
                        &mut response_timestamp,
                        cur_journey.as_mut(),
                        cur_call.as_mut(),
                    );
                    text_buf.clear();
                    current_leaf = None;
                }
                let local = end.local_name();
                match local.as_ref() {
                    "EstimatedCall" if in_call => {
                        if let (Some(j), Some(c)) = (cur_journey.as_mut(), cur_call.take()) {
                            j.calls.push(c);
                        }
                        in_call = false;
                    }
                    "EstimatedVehicleJourney" if in_journey => {
                        if let Some(j) = cur_journey.take() {
                            journeys.push(j);
                        }
                        in_journey = false;
                        in_call = false;
                    }
                    "ServiceDelivery" => in_service_delivery = false,
                    _ => {}
                }
                depth = depth.saturating_sub(1);
            }
            Event::Text(t) => {
                if current_leaf.is_some() {
                    append_bounded(&mut text_buf, &t)?;
                }
            }
            Event::CData(c) => {
                if current_leaf.is_some() {
                    append_bounded(&mut text_buf, &c)?;
                }
            }
            Event::GeneralRef(r) => {
                if current_leaf.is_some() {
                    let resolved = match r.resolve_char_ref() {
                        Ok(Some(ch)) => {
                            let mut tmp = [0u8; 4];
                            append_bounded(&mut text_buf, ch.encode_utf8(&mut tmp))?;
                            true
                        }
                        Ok(None) => false,
                        Err(_) => false,
                    };
                    if !resolved {
                        let entity = match r.as_ref() {
                            "amp" => "&",
                            "lt" => "<",
                            "gt" => ">",
                            "quot" => "\"",
                            "apos" => "'",
                            _ => "",
                        };
                        if !entity.is_empty() {
                            append_bounded(&mut text_buf, entity)?;
                        }
                    }
                }
            }
            Event::Empty(_)
            | Event::Comment(_)
            | Event::Decl(_)
            | Event::PI(_)
            | Event::DocType(_) => {}
        }
    }

    Ok(ParsedSiriEt {
        response_timestamp,
        journeys,
    })
}

fn append_bounded(buf: &mut String, piece: &str) -> Result<(), IngestError> {
    if buf.len().saturating_add(piece.len()) > MAX_LEAF_TEXT_BYTES {
        return Err(xml_err(
            "SIRI-ET XML leaf element exceeded maximum text length",
        ));
    }
    buf.push_str(piece);
    Ok(())
}

fn apply_leaf(
    target: LeafTarget,
    val: &str,
    response_timestamp: &mut Option<EpochSec>,
    journey: Option<&mut SiriVehicleJourney>,
    call: Option<&mut SiriEstimatedCall>,
) {
    if val.is_empty() {
        return;
    }
    match target {
        LeafTarget::ResponseTimestamp => {
            if let Some(sec) = parse_iso_epoch_sec(val) {
                *response_timestamp = Some(EpochSec::new(sec));
            }
        }
        LeafTarget::DataFrameRef => {
            if let Some(j) = journey {
                j.data_frame_date = parse_data_frame_date(val);
            }
        }
        LeafTarget::DatedVehicleJourneyRef => {
            if let Some(j) = journey {
                j.dated_ref = Some(val.to_string());
            }
        }
        LeafTarget::ProductCategoryRef => {
            if let Some(j) = journey {
                j.product_category = Some(val.to_string());
            }
        }
        LeafTarget::LineRef => {
            if let Some(j) = journey {
                j.line_ref = Some(val.to_string());
            }
        }
        LeafTarget::PublishedLineName => {
            if let Some(j) = journey {
                j.published_line_name = Some(val.to_string());
            }
        }
        LeafTarget::JourneyRecordedAtTime => {
            if let Some(j) = journey {
                j.recorded_at_sec = parse_iso_epoch_sec(val);
            }
        }
        LeafTarget::IsCompleteStopSequence => {
            if let Some(j) = journey {
                j.is_complete_stop_sequence = parse_xml_bool(val);
            }
        }
        LeafTarget::StopPointRef => {
            if let Some(c) = call {
                c.stop_point_ref = Some(val.to_string());
            }
        }
        LeafTarget::VisitNumber => {
            if let Some(c) = call {
                c.visit_number = val.parse::<u32>().ok();
            }
        }
        LeafTarget::AimedArrivalTime => {
            if let Some(c) = call {
                c.aimed_arrival_sec = parse_iso_epoch_sec(val);
            }
        }
        LeafTarget::ExpectedArrivalTime => {
            if let Some(c) = call {
                c.expected_arrival_sec = parse_iso_epoch_sec(val);
            }
        }
        LeafTarget::AimedDepartureTime => {
            if let Some(c) = call {
                c.aimed_departure_sec = parse_iso_epoch_sec(val);
            }
        }
        LeafTarget::ExpectedDepartureTime => {
            if let Some(c) = call {
                c.expected_departure_sec = parse_iso_epoch_sec(val);
            }
        }
        LeafTarget::ArrivalPlatformName => {
            if let Some(c) = call {
                c.arrival_platform = Some(val.to_string());
            }
        }
        LeafTarget::DeparturePlatformName => {
            if let Some(c) = call {
                c.departure_platform = Some(val.to_string());
            }
        }
        LeafTarget::ArrivalBoardingActivity => {
            if let Some(c) = call {
                c.no_alighting = val.eq_ignore_ascii_case("noAlighting");
            }
        }
        LeafTarget::DepartureBoardingActivity => {
            if let Some(c) = call {
                c.no_boarding = val.eq_ignore_ascii_case("noBoarding");
            }
        }
        LeafTarget::Cancellation => {
            if let Some(c) = call {
                c.cancelled = parse_xml_bool(val);
            }
        }
        LeafTarget::ExtraCall => {
            if let Some(c) = call {
                c.extra_call = parse_xml_bool(val);
            }
        }
        LeafTarget::CallRecordedAtTime => {
            if let Some(c) = call {
                c.recorded_at_sec = parse_iso_epoch_sec(val);
            }
        }
    }
}

fn strip_repeated_ifopt_g_suffix(raw: &str) -> &str {
    let mut s = raw.trim();
    let is_ifopt_like = s.get(..3).is_some_and(|p| {
        let mut chars = p.chars();
        matches!(
            (chars.next(), chars.next(), chars.next()),
            (Some(c0), Some(c1), Some(':')) if c0.is_ascii_alphabetic() && c1.is_ascii_alphabetic()
        )
    });
    if !is_ifopt_like {
        return s;
    }
    while let Some(stripped) = s.strip_suffix("_G").or_else(|| s.strip_suffix("_g")) {
        s = stripped;
    }
    s
}

fn parse_xml_bool(val: &str) -> bool {
    val.eq_ignore_ascii_case("true") || val == "1"
}

fn parse_iso_epoch_sec(val: &str) -> Option<i64> {
    DateTime::parse_from_rfc3339(val)
        .ok()
        .map(|dt| dt.timestamp())
}

fn parse_data_frame_date(val: &str) -> Option<NaiveDate> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(val) {
        return Some(dt.date_naive());
    }
    NaiveDate::parse_from_str(val, "%Y-%m-%d").ok()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use rtr_core::{ClusterEpoch, LevelTag, RouteId, SchedEpoch, StopId, TripId, TzId};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

    const SAMPLE_XML: &str = include_str!("../tests/fixtures/siri/has_a_name_sample.xml");

    fn iso(s: &str) -> SchedEpoch {
        let dt = DateTime::parse_from_rfc3339(s).unwrap();
        SchedEpoch::from_utc(dt.timestamp())
    }

    fn build_fixture_timetable(
        with_static_platforms: bool,
    ) -> (Timetable, StationCrosswalk, TieredStopResolver, TripMatcher) {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "00".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mut add =
            |id: &str, name: &str, lat: f64, lon: f64, plat: Option<&str>, gref: Option<&str>| {
                b.add_stop(RawStop {
                    feed,
                    id: StopId::new(id).unwrap(),
                    name: name.into(),
                    lat,
                    lon,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: if with_static_platforms {
                        plat.map(str::to_string)
                    } else {
                        None
                    },
                    global_ref: gref.map(str::to_string),
                })
                .unwrap()
            };

        // Stops covering every DE journey + the 12-digit EVA stops in has_a_name_sample.xml.
        let leipzig = add(
            "de:14713:8010205",
            "Leipzig Hbf",
            51.3455,
            12.3821,
            Some("14"),
            Some("8010205"),
        );
        let halle = add(
            "de:15002:8010159",
            "Halle (Saale) Hbf",
            51.4775,
            11.9870,
            Some("8"),
            None,
        );
        let rosenheim = add("de:09163:9", "Rosenheim", 47.8505, 12.1190, Some("2"), None);
        let ulm = add("de:08421:1008", "Ulm Hbf", 48.3994, 9.9822, Some("1"), None);
        let stuttgart = add(
            "de:08111:6115",
            "Stuttgart Hbf",
            48.7840,
            9.1816,
            Some("9"),
            None,
        );
        let mannheim = add(
            "de:08222:2417",
            "Mannheim Hbf",
            49.4793,
            8.4689,
            Some("2"),
            None,
        );
        let frankfurt = add(
            "de:06412:10",
            "Frankfurt (Main) Hbf",
            50.1071,
            8.6638,
            Some("9"),
            None,
        );
        let bln_ost = add(
            "de:11000:900058101",
            "Berlin Ostbahnhof",
            52.5109,
            13.4345,
            Some("7"),
            None,
        );
        let bln_hbf = add(
            "de:11000:900003201",
            "Berlin Hbf",
            52.5256,
            13.3695,
            Some("6"),
            None,
        );
        let bln_spandau = add(
            "de:11000:900029101",
            "Berlin-Spandau",
            52.5348,
            13.1975,
            Some("4"),
            None,
        );
        // Intentional mismatch platform "5" vs live "6D-F" when with_static_platforms = true!
        let hh_hbf = add(
            "de:02000:10950",
            "Hamburg Hbf",
            53.5527,
            10.0067,
            Some("5"),
            None,
        );
        let hh_dammtor = add(
            "de:02000:8002548",
            "Hamburg Dammtor",
            53.5608,
            9.9896,
            Some("3"),
            None,
        );
        let hh_altona = add(
            "de:02000:8002553",
            "Hamburg-Altona",
            53.5520,
            9.9350,
            Some("7"),
            None,
        );
        let munich_hbf = add(
            "de:09162:100",
            "München Hbf",
            48.1402,
            11.5583,
            Some("11"),
            None,
        );
        let cz_decin = add(
            "cz:5400019",
            "Decin hl.n.",
            50.7740,
            14.2010,
            None,
            Some("5400019"),
        );
        let cz_usti = add(
            "cz:5400003",
            "Usti nad Labem",
            50.6590,
            14.0410,
            None,
            Some("5400003"),
        );
        let bad_schandau = add(
            "de:14628:3620",
            "Bad Schandau",
            50.9188,
            14.1394,
            Some("2"),
            None,
        );
        let dresden = add(
            "de:14612:28",
            "Dresden Hbf",
            51.0405,
            13.7320,
            Some("12"),
            None,
        );

        let mut add_line = |id: &str, name: &str, cls: &str| {
            b.add_line(RawLine {
                feed,
                id: RouteId::new(id).unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: name.into(),
                long_name: String::new(),
                route_type: 101,
                service_class: cls.into(),
                is_long_distance: true,
            })
            .unwrap()
        };

        let l_ic2248 = add_line("R_IC2248", "IC 2248", "IC");
        let l_ice990 = add_line("R_ICE990", "ICE 990", "ICE");
        let l_ic2169 = add_line("R_IC2169", "IC 2169", "IC");
        let l_ice872 = add_line("R_ICE872", "ICE 872", "ICE");
        let l_rjx262 = add_line("R_RJX262", "RJX 262", "RJX");
        let l_rj172 = add_line("R_RJ172", "RJ 172", "RJ");

        let d22 = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let d23 = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();

        let st = |arr: &str, dep: &str, seq: u32| StopTime {
            arr: iso(arr),
            dep: iso(dep),
            seq,
            pickup: true,
            drop_off: true,
        };

        // 1. IC 2248 (normal on-time; 2 stops so TimetableBuilder retains the trip)
        b.add_trip(RawTrip {
            feed,
            line_key: l_ic2248,
            id: TripId::new("T_IC2248").unwrap(),
            service_date: d22,
            short_name: "IC 2248".into(),
            headsign: "Leipzig".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    halle,
                    st("2026-12-22T20:24:00+00:00", "2026-12-22T20:24:00+00:00", 1),
                ),
                (
                    leipzig,
                    st("2026-12-22T21:32:00+00:00", "2026-12-22T21:32:00+00:00", 4),
                ),
            ],
        });

        // 2. ICE 990 (delayed + early at Frankfurt)
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice990,
            id: TripId::new("T_ICE990").unwrap(),
            service_date: d22,
            short_name: "ICE 990".into(),
            headsign: "Frankfurt".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ulm,
                    st("2026-12-22T20:58:00+00:00", "2026-12-22T21:01:00+00:00", 1),
                ),
                (
                    stuttgart,
                    st("2026-12-22T21:43:00+00:00", "2026-12-22T21:49:00+00:00", 2),
                ),
                (
                    mannheim,
                    st("2026-12-22T22:26:00+00:00", "2026-12-22T22:29:00+00:00", 3),
                ),
                (
                    frankfurt,
                    st("2026-12-22T23:09:00+00:00", "2026-12-22T23:09:00+00:00", 4),
                ),
            ],
        });

        // 3. IC 2169 (IsCompleteStopSequence=false, single cancelled call)
        b.add_trip(RawTrip {
            feed,
            line_key: l_ic2169,
            id: TripId::new("T_IC2169").unwrap(),
            service_date: d22,
            short_name: "IC 2169".into(),
            headsign: "Stuttgart".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ulm,
                    st("2026-12-22T20:10:00+00:00", "2026-12-22T20:12:00+00:00", 1),
                ),
                (
                    stuttgart,
                    st("2026-12-22T21:02:00+00:00", "2026-12-22T21:02:00+00:00", 2),
                ),
            ],
        });

        // 4. ICE 872 (single-sided noAlighting / noBoarding + platform "5" vs "6D-F")
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice872,
            id: TripId::new("T_ICE872").unwrap(),
            service_date: d23,
            short_name: "ICE 872".into(),
            headsign: "Hamburg".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    bln_ost,
                    st("2026-12-23T05:26:00+00:00", "2026-12-23T05:26:00+00:00", 1),
                ),
                (
                    bln_hbf,
                    st("2026-12-23T05:31:00+00:00", "2026-12-23T05:37:00+00:00", 2),
                ),
                (
                    bln_spandau,
                    st("2026-12-23T05:45:00+00:00", "2026-12-23T05:46:00+00:00", 3),
                ),
                (
                    hh_hbf,
                    st("2026-12-23T07:24:00+00:00", "2026-12-23T07:28:00+00:00", 4),
                ),
                (
                    hh_dammtor,
                    st("2026-12-23T07:31:00+00:00", "2026-12-23T07:33:00+00:00", 5),
                ),
                (
                    hh_altona,
                    st("2026-12-23T07:40:00+00:00", "2026-12-23T07:40:00+00:00", 6),
                ),
            ],
        });

        // 5. RJX 262 (foreign AT stops + DE München Hbf + out-of-order ExtraCall VisitNumber=100)
        b.add_trip(RawTrip {
            feed,
            line_key: l_rjx262,
            id: TripId::new("T_RJX262").unwrap(),
            service_date: d23,
            short_name: "RJX 262".into(),
            headsign: "München".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    rosenheim,
                    st("2026-12-23T10:50:00+00:00", "2026-12-23T10:52:00+00:00", 1),
                ),
                (
                    munich_hbf,
                    st("2026-12-23T11:32:00+00:00", "2026-12-23T11:32:00+00:00", 2),
                ),
            ],
        });

        // 6. RJ 172 (12-digit zero-padded EVAs + DE IFOPTs)
        b.add_trip(RawTrip {
            feed,
            line_key: l_rj172,
            id: TripId::new("T_RJ172").unwrap(),
            service_date: d22,
            short_name: "RJ 172".into(),
            headsign: "Dresden".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    cz_decin,
                    st("2026-12-22T21:14:00+00:00", "2026-12-22T21:16:00+00:00", 1),
                ),
                (
                    cz_usti,
                    st("2026-12-22T21:32:00+00:00", "2026-12-22T21:37:00+00:00", 2),
                ),
                (
                    bad_schandau,
                    st("2026-12-22T21:53:00+00:00", "2026-12-22T21:55:00+00:00", 3),
                ),
                (
                    dresden,
                    st("2026-12-22T22:20:00+00:00", "2026-12-22T22:20:00+00:00", 4),
                ),
            ],
        });

        let tt = b.build().unwrap();
        let cw = StationCrosswalk::empty();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        (tt, cw, resolver, matcher)
    }

    #[test]
    fn parses_live_has_a_name_fixture_with_all_schema_guards() {
        let (tt, cw, resolver, matcher) = build_fixture_timetable(true);
        let mut hc = HealthCounters::with_defaults();
        let fetched_ts = EpochSec::new(1_766_518_400);
        let fid = FeedId::new("has_a_name_siri").unwrap();

        let payload = decode_siri_et_into_overlay(
            SAMPLE_XML.as_bytes(),
            fid.clone(),
            fetched_ts,
            &tt,
            &cw,
            &resolver,
            &matcher,
            &mut hc,
            7,
        )
        .unwrap();

        // Strictly stamped OpenLicense::CcBy4.
        assert_eq!(payload.license(), OpenLicense::CcBy4);
        let res = payload.inner();
        let expected_resp_ts = iso("2026-12-23T19:33:12.371637+00:00").get();
        assert_eq!(
            res.response_timestamp,
            Some(EpochSec::new(expected_resp_ts))
        );
        assert_eq!(res.overlay.generation, 7);
        assert_eq!(res.overlay.feed_meta.len(), 1);
        assert_eq!(
            res.overlay.feed_meta[0].license_tag.as_deref(),
            Some("cc_by_4")
        );

        assert_eq!(res.stats.journey_count, 6);
        assert_eq!(res.stats.matched_trips, 6);
        assert_eq!(res.stats.foreign_calls_skipped, 5); // 5 at:* calls in RJX 262
        assert_eq!(res.stats.extra_calls, 1);
        assert_eq!(res.stats.cancelled_calls, 1);
        assert_eq!(res.stats.cancelled_trips, 0); // IC 2169 has IsCompleteStopSequence=false
        assert_eq!(res.stats.no_alighting_calls, 2);
        assert_eq!(res.stats.no_boarding_calls, 2);
        assert_eq!(res.stats.both_no_boarding_alighting_skipped, 0);
        assert_eq!(res.stats.platform_swaps, 1); // ICE 872 Hamburg Hbf "5" vs "6D-F"

        let d22 = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let d23 = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();

        // 1. IC 2248 on-time, obs_ts falls back to ResponseTimestamp.
        let t_ic2248 = tt.trip_idx(&TripId::new("T_IC2248").unwrap(), d22).unwrap();
        let tr = res.overlay.trips.get(&t_ic2248).unwrap();
        assert_eq!(tr.stop_events[1].arr_delay_sec, Some(0));
        assert_eq!(tr.stop_events[1].state, RealtimeState::Scheduled);
        assert_eq!(
            res.overlay.stop_provenance_at(t_ic2248, 1).unwrap().obs_ts,
            Some(EpochSec::new(expected_resp_ts))
        );
        assert_eq!(
            res.overlay
                .stop_provenance_at(t_ic2248, 1)
                .unwrap()
                .license_tag
                .as_deref(),
            Some("cc_by_4")
        );

        // 2. ICE 990 delayed (+4m arr / +3m dep at Ulm, -1m arr at Frankfurt).
        let t_ice990 = tt.trip_idx(&TripId::new("T_ICE990").unwrap(), d22).unwrap();
        let tr = res.overlay.trips.get(&t_ice990).unwrap();
        assert_eq!(tr.stop_events[0].arr_delay_sec, Some(240));
        assert_eq!(tr.stop_events[0].dep_delay_sec, Some(180));
        assert_eq!(tr.stop_events[3].arr_delay_sec, Some(-60));
        assert_eq!(tr.stop_events[3].state, RealtimeState::Early(-60));

        // 3. IC 2169: IsCompleteStopSequence=false -> call 1 Skipped, call 0 untouched (NoData),
        //    and trip MUST NOT be escalated to Cancelled or Skipped (so call 0 stays routable)!
        let t_ic2169 = tt.trip_idx(&TripId::new("T_IC2169").unwrap(), d22).unwrap();
        let tr = res.overlay.trips.get(&t_ic2169).unwrap();
        assert_eq!(tr.stop_events[0].state, RealtimeState::NoData);
        assert_eq!(tr.stop_events[1].state, RealtimeState::Skipped);
        assert_eq!(tr.state, RealtimeState::NoData);
        assert!(!tr.state.is_unavailable());
        assert!(!tr.event_at(0).is_unavailable());
        assert!(tr.event_at(1).is_unavailable());

        // 4. ICE 872: single-sided noAlighting/noBoarding NOT Skipped!
        //    Hamburg Hbf static "5" vs live "6D-F" -> track_changed = true!
        let t_ice872 = tt.trip_idx(&TripId::new("T_ICE872").unwrap(), d23).unwrap();
        let tr = res.overlay.trips.get(&t_ice872).unwrap();
        for pos in 1..=4 {
            assert_ne!(
                tr.stop_events[pos].state,
                RealtimeState::Skipped,
                "single-sided boarding activity at pos {pos} must NOT be Skipped"
            );
        }
        assert_eq!(tr.stop_events[1].arr_delay_sec, Some(60));
        assert_eq!(tr.stop_events[3].arr_delay_sec, Some(17 * 60));
        assert_eq!(tr.stop_events[3].dep_delay_sec, Some(21 * 60));
        assert!(tr.stop_events[3].track_changed);
        assert!(tr.track_overrides.contains(&(3, "6D-F".to_string())));

        // 5. RJX 262: foreign AT calls skipped, DE München Hbf matched (+25m).
        let t_rjx262 = tt.trip_idx(&TripId::new("T_RJX262").unwrap(), d23).unwrap();
        let tr = res.overlay.trips.get(&t_rjx262).unwrap();
        assert_eq!(tr.stop_events[1].arr_delay_sec, Some(25 * 60));

        // 6. RJ 172: 12-digit zero-padded EVAs resolved + DE IFOPTs matched.
        let t_rj172 = tt.trip_idx(&TripId::new("T_RJ172").unwrap(), d22).unwrap();
        let tr = res.overlay.trips.get(&t_rj172).unwrap();
        assert_eq!(tr.stop_events[0].dep_delay_sec, Some(60));
        assert_eq!(tr.stop_events[1].dep_delay_sec, Some(600));
        assert_eq!(tr.stop_events[2].arr_delay_sec, Some(21 * 60));
        assert_eq!(tr.stop_events[3].arr_delay_sec, Some(20 * 60));
    }

    #[test]
    fn missing_static_platform_code_never_flags_track_changed() {
        // gtfs.de static platform_code is always None!
        let (tt, cw, resolver, matcher) = build_fixture_timetable(false);
        let mut hc = HealthCounters::with_defaults();
        let payload = decode_siri_et_into_overlay(
            SAMPLE_XML.as_bytes(),
            FeedId::new("has_a_name_siri").unwrap(),
            EpochSec::new(1_766_518_400),
            &tt,
            &cw,
            &resolver,
            &matcher,
            &mut hc,
            1,
        )
        .unwrap();

        let res = payload.inner();
        assert_eq!(res.stats.platform_swaps, 0);
        let d23 = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let t_ice872 = tt.trip_idx(&TripId::new("T_ICE872").unwrap(), d23).unwrap();
        let tr = res.overlay.trips.get(&t_ice872).unwrap();
        for ev in &tr.stop_events {
            assert!(!ev.track_changed);
        }
        // Display track_overrides are still populated from live Departure/ArrivalPlatformName.
        assert!(tr.track_overrides.contains(&(3, "6D-F".to_string())));
    }

    #[test]
    fn both_no_boarding_and_no_alighting_marks_skipped_and_complete_cancelled_escalates() {
        let (tt, cw, resolver, matcher) = build_fixture_timetable(true);
        let mut hc = HealthCounters::with_defaults();
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<Siri><ServiceDelivery>
  <ResponseTimestamp>2026-12-23T19:33:12+00:00</ResponseTimestamp>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-22T20:06:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-both</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>IC</ProductCategoryRef>
    <LineRef>2169</LineRef>
    <EstimatedCalls>
      <EstimatedCall>
        <StopPointRef>de:08111:6115_G</StopPointRef>
        <VisitNumber>5</VisitNumber>
        <AimedArrivalTime>2026-12-22T21:02:00+00:00</AimedArrivalTime>
        <ArrivalBoardingActivity>noAlighting</ArrivalBoardingActivity>
        <DepartureBoardingActivity>noBoarding</DepartureBoardingActivity>
      </EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>true</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-22T20:24:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-cancel</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>IC</ProductCategoryRef>
    <LineRef>2248</LineRef>
    <EstimatedCalls>
      <EstimatedCall>
        <StopPointRef>de:14713:8010205</StopPointRef>
        <VisitNumber>4</VisitNumber>
        <AimedArrivalTime>2026-12-22T21:32:00+00:00</AimedArrivalTime>
        <Cancellation>true</Cancellation>
      </EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>true</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-22T19:45:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-early</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>ICE</ProductCategoryRef>
    <LineRef>990</LineRef>
    <EstimatedCalls>
      <EstimatedCall>
        <StopPointRef>de:08421:1008_G</StopPointRef>
        <VisitNumber>1</VisitNumber>
        <AimedDepartureTime>2026-12-22T21:01:00+00:00</AimedDepartureTime>
        <ExpectedDepartureTime>2026-12-22T20:30:00+00:00</ExpectedDepartureTime>
      </EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>false</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
</ServiceDelivery></Siri>"#;

        let res = decode_siri_et_into_overlay(
            xml.as_bytes(),
            FeedId::new("has_a_name_siri").unwrap(),
            EpochSec::new(1_766_518_400),
            &tt,
            &cw,
            &resolver,
            &matcher,
            &mut hc,
            2,
        )
        .unwrap()
        .into_inner();

        let d22 = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let t_ic2169 = tt.trip_idx(&TripId::new("T_IC2169").unwrap(), d22).unwrap();
        assert_eq!(
            res.overlay.trips.get(&t_ic2169).unwrap().stop_events[1].state,
            RealtimeState::Skipped
        );
        assert_ne!(
            res.overlay.trips.get(&t_ic2169).unwrap().state,
            RealtimeState::Cancelled
        );
        assert_eq!(res.stats.both_no_boarding_alighting_skipped, 1);

        let t_ic2248 = tt.trip_idx(&TripId::new("T_IC2248").unwrap(), d22).unwrap();
        assert_eq!(
            res.overlay.trips.get(&t_ic2248).unwrap().state,
            RealtimeState::Cancelled
        );
        assert_eq!(res.stats.cancelled_trips, 1);

        // -31m early delay (< -900s) is clamped/dropped to None.
        let t_ice990 = tt.trip_idx(&TripId::new("T_ICE990").unwrap(), d22).unwrap();
        assert_eq!(
            res.overlay.trips.get(&t_ice990).unwrap().stop_events[0].dep_delay_sec,
            None
        );
        assert_eq!(res.stats.early_clamped_delays, 1);
    }

    #[test]
    fn canonical_sha256_ignores_response_timestamp_but_detects_delay_change() {
        let bumped_ts = SAMPLE_XML.replace(
            "2026-12-23T19:33:12.371637+00:00",
            "2026-12-23T19:49:59.000000+00:00",
        );
        let h1 = siri_et_canonical_sha256(SAMPLE_XML.as_bytes()).unwrap();
        let h2 = siri_et_canonical_sha256(bumped_ts.as_bytes()).unwrap();
        assert_eq!(h1, h2);

        let changed_delay = SAMPLE_XML.replace(
            "<ExpectedArrivalTime>2026-12-22T21:02:00+00:00</ExpectedArrivalTime>",
            "<ExpectedArrivalTime>2026-12-22T21:09:00+00:00</ExpectedArrivalTime>",
        );
        let h3 = siri_et_canonical_sha256(changed_delay.as_bytes()).unwrap();
        assert_ne!(h1, h3);
    }

    #[test]
    fn resolves_siri_ifopt_on_opaque_gtfs_de_ids_via_crosswalk() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        // Opaque gtfs.de-style stop IDs with NO global_ref and NO platform_code.
        let ffm = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("3mnt").unwrap(),
                name: "Frankfurt (Main) Hbf".into(),
                lat: 50.107149,
                lon: 8.663785,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let mannheim = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("2ok").unwrap(),
                name: "Mannheim Hbf".into(),
                lat: 49.479354,
                lon: 8.468921,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let l_ice990 = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_ICE990").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 990".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d22 = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice990,
            id: TripId::new("T_ICE990_OPAQUE").unwrap(),
            service_date: d22,
            short_name: "ICE 990".into(),
            headsign: "Frankfurt".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    mannheim,
                    StopTime {
                        arr: iso("2026-12-22T22:26:00+00:00"),
                        dep: iso("2026-12-22T22:29:00+00:00"),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    ffm,
                    StopTime {
                        arr: iso("2026-12-22T23:09:00+00:00"),
                        dep: iso("2026-12-22T23:09:00+00:00"),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let cw = StationCrosswalk::from_hubs_json_str(
            r#"{"hubs":[{"eva":"8000105","name":"Frankfurt (Main) Hbf","lat":50.107149,"lon":8.663785,"tier":1,"hub_key":"frankfurt_hbf","ifopt_prefix":"de:06412:10"}]}"#,
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut hc = HealthCounters::with_defaults();

        let payload = decode_siri_et_into_overlay(
            SAMPLE_XML.as_bytes(),
            FeedId::new("has_a_name_siri").unwrap(),
            EpochSec::new(1_766_518_400),
            &tt,
            &cw,
            &resolver,
            &matcher,
            &mut hc,
            1,
        )
        .unwrap();
        assert_eq!(payload.license(), OpenLicense::CcBy4);
        let res = payload.inner();
        let tidx = tt
            .trip_idx(&TripId::new("T_ICE990_OPAQUE").unwrap(), d22)
            .unwrap();
        let tr = res.overlay.trips.get(&tidx).unwrap();
        assert_eq!(tr.stop_events[1].arr_delay_sec, Some(-60));
        assert!(!tr.stop_events[1].track_changed);
        assert!(tr.track_overrides.contains(&(1, "9".to_string())));
    }

    #[test]
    fn malformed_xml_returns_error_without_panicking() {
        assert!(siri_et_canonical_sha256(b"<Siri><ServiceDelivery><unclosed").is_err());
    }

    #[test]
    fn earlier_ambiguous_call_is_revisited_after_later_call_matches_trip() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "00".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let ulm = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08421:1008").unwrap(),
                name: "Ulm Hbf".into(),
                lat: 48.3994,
                lon: 9.9822,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".into()),
                global_ref: None,
            })
            .unwrap();
        let stuttgart = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6115").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.7840,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("9".into()),
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_ICE500").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 500".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d22 = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        // Both trips share the exact same Ulm departure (ambiguous tie at call 0),
        // while Stuttgart arrival differs so call 1 matches T_ICE500_A unambiguously.
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("T_ICE500_A").unwrap(),
            service_date: d22,
            short_name: "ICE 500".into(),
            headsign: "Stuttgart".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ulm,
                    StopTime {
                        arr: iso("2026-12-22T20:00:00+00:00"),
                        dep: iso("2026-12-22T20:00:00+00:00"),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    stuttgart,
                    StopTime {
                        arr: iso("2026-12-22T20:45:00+00:00"),
                        dep: iso("2026-12-22T20:45:00+00:00"),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("T_ICE500_B").unwrap(),
            service_date: d22,
            short_name: "ICE 500".into(),
            headsign: "Stuttgart".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ulm,
                    StopTime {
                        arr: iso("2026-12-22T20:00:00+00:00"),
                        dep: iso("2026-12-22T20:00:00+00:00"),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    stuttgart,
                    StopTime {
                        arr: iso("2026-12-22T21:15:00+00:00"),
                        dep: iso("2026-12-22T21:15:00+00:00"),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let cw = StationCrosswalk::empty();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut hc = HealthCounters::with_defaults();

        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<Siri><ServiceDelivery>
  <ResponseTimestamp>2026-12-22T19:50:00+00:00</ResponseTimestamp>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-22T20:00:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-tie</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>ICE</ProductCategoryRef>
    <LineRef>500</LineRef>
    <EstimatedCalls>
      <EstimatedCall>
        <StopPointRef>de:08421:1008_G</StopPointRef>
        <VisitNumber>1</VisitNumber>
        <AimedDepartureTime>2026-12-22T20:00:00+00:00</AimedDepartureTime>
        <ExpectedDepartureTime>2026-12-22T20:05:00+00:00</ExpectedDepartureTime>
      </EstimatedCall>
      <EstimatedCall>
        <StopPointRef>de:08111:6115_G</StopPointRef>
        <VisitNumber>2</VisitNumber>
        <AimedArrivalTime>2026-12-22T20:45:00+00:00</AimedArrivalTime>
        <ExpectedArrivalTime>2026-12-22T20:52:00+00:00</ExpectedArrivalTime>
      </EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>false</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
</ServiceDelivery></Siri>"#;

        let res = decode_siri_et_into_overlay(
            xml.as_bytes(),
            FeedId::new("has_a_name_siri").unwrap(),
            EpochSec::new(1_766_433_000),
            &tt,
            &cw,
            &resolver,
            &matcher,
            &mut hc,
            1,
        )
        .unwrap()
        .into_inner();

        let t_a = tt
            .trip_idx(&TripId::new("T_ICE500_A").unwrap(), d22)
            .unwrap();
        let tr = res.overlay.trips.get(&t_a).unwrap();
        assert_eq!(tr.stop_events[0].dep_delay_sec, Some(300));
        assert_eq!(tr.stop_events[1].arr_delay_sec, Some(420));
        assert_eq!(res.stats.matched_calls, 2);
        assert_eq!(res.stats.unmatched_calls, 0);
    }

    #[test]
    fn fv_free_line_only_ice_matches_by_stops_and_rejects_ties() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mut add_stop = |id: &str, name: &str, lat: f64, lon: f64| {
            b.add_stop(RawStop {
                feed,
                id: StopId::new(id).unwrap(),
                name: name.to_string(),
                lat,
                lon,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap()
        };
        let s_fra = add_stop("de:06412:10", "Frankfurt (Main) Hbf", 50.107, 8.663);
        let s_man = add_stop("de:08222:2417", "Mannheim Hbf", 49.479, 8.469);
        let s_stg = add_stop("de:08111:6115", "Stuttgart Hbf", 48.784, 9.181);
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_ICE11").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: Some("DB Fernverkehr AG".to_string()),
                short_name: "ICE 11".to_string(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();

        let d22 = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st = |ts: &str, seq: u32| StopTime {
            arr: iso(ts),
            dep: iso(ts),
            seq,
            pickup: true,
            drop_off: true,
        };
        // Unique trip: FRA 20:00 -> MAN 20:40 -> STG 21:20 (NO trip_short_name!).
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("fv_ice_990").unwrap(),
            service_date: d22,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (s_fra, st("2026-12-22T20:00:00+00:00", 0)),
                (
                    s_man,
                    StopTime {
                        arr: iso("2026-12-22T20:40:00+00:00"),
                        dep: iso("2026-12-22T20:41:00+00:00"),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (s_stg, st("2026-12-22T21:20:00+00:00", 2)),
            ],
        });
        // Add two identical tied trips at 22:00 -> 22:40 to prove tie rejection.
        for tid in ["fv_tie_a", "fv_tie_b"] {
            b.add_trip(RawTrip {
                feed,
                line_key: line,
                id: TripId::new(tid).unwrap(),
                service_date: d22,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (s_fra, st("2026-12-22T22:00:00+00:00", 0)),
                    (s_man, st("2026-12-22T22:40:00+00:00", 1)),
                ],
            });
        }
        let tt = b.build().unwrap();
        let cw = StationCrosswalk::empty();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut hc = HealthCounters::with_defaults();

        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<Siri><ServiceDelivery>
  <ResponseTimestamp>2026-12-22T19:50:00+00:00</ResponseTimestamp>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-22T20:00:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-990</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>ICE</ProductCategoryRef>
    <LineRef>990</LineRef>
    <EstimatedCalls>
      <EstimatedCall>
        <StopPointRef>de:06412:10_G</StopPointRef>
        <VisitNumber>1</VisitNumber>
        <AimedDepartureTime>2026-12-22T20:00:00+00:00</AimedDepartureTime>
        <ExpectedDepartureTime>2026-12-22T20:04:00+00:00</ExpectedDepartureTime>
      </EstimatedCall>
      <EstimatedCall>
        <StopPointRef>de:08222:2417_G</StopPointRef>
        <VisitNumber>2</VisitNumber>
        <AimedDepartureTime>2026-12-22T20:41:00+00:00</AimedDepartureTime>
        <ExpectedDepartureTime>2026-12-22T20:46:00+00:00</ExpectedDepartureTime>
      </EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>false</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-22T22:00:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-tied</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>ICE</ProductCategoryRef>
    <LineRef>991</LineRef>
    <EstimatedCalls>
      <EstimatedCall>
        <StopPointRef>de:06412:10_G</StopPointRef>
        <VisitNumber>1</VisitNumber>
        <AimedDepartureTime>2026-12-22T22:00:00+00:00</AimedDepartureTime>
        <ExpectedDepartureTime>2026-12-22T22:05:00+00:00</ExpectedDepartureTime>
      </EstimatedCall>
      <EstimatedCall>
        <StopPointRef>de:08222:2417_G</StopPointRef>
        <VisitNumber>2</VisitNumber>
        <AimedArrivalTime>2026-12-22T22:40:00+00:00</AimedArrivalTime>
        <ExpectedArrivalTime>2026-12-22T22:46:00+00:00</ExpectedArrivalTime>
      </EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>false</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
</ServiceDelivery></Siri>"#;

        let res = decode_siri_et_into_overlay(
            xml.as_bytes(),
            FeedId::new("siri_hasaname").unwrap(),
            EpochSec::new(1_766_433_000),
            &tt,
            &cw,
            &resolver,
            &matcher,
            &mut hc,
            1,
        )
        .unwrap()
        .into_inner();

        assert_eq!(res.stats.matched_trips, 1);
        assert_eq!(res.stats.unmatched_journeys, 1);
        let t990 = tt
            .trip_idx(&TripId::new("fv_ice_990").unwrap(), d22)
            .unwrap();
        let tr = res.overlay.trips.get(&t990).unwrap();
        assert_eq!(tr.stop_events[0].dep_delay_sec, Some(240));
        assert_eq!(tr.stop_events[1].dep_delay_sec, Some(300));
    }

    #[test]
    fn strips_repeated_ifopt_g_suffixes_and_resolves_live_quirks() {
        assert_eq!(
            strip_repeated_ifopt_g_suffix("de:11000:900023201_G_G_G_G"),
            "de:11000:900023201"
        );
        assert_eq!(
            strip_repeated_ifopt_g_suffix("de:09162:100_G_G"),
            "de:09162:100"
        );
        assert_eq!(
            strip_repeated_ifopt_g_suffix("de:08421:1008_G"),
            "de:08421:1008"
        );
        assert_eq!(
            strip_repeated_ifopt_g_suffix("000005400019"),
            "000005400019"
        );
        assert_eq!(strip_repeated_ifopt_g_suffix("foo_G_G"), "foo_G_G");

        let (tt, cw, resolver, matcher) = build_fixture_timetable(true);
        let mut hc = HealthCounters::with_defaults();
        let xml = SAMPLE_XML.replace("de:09162:100_G", "de:09162:100_G_G");
        let res = decode_siri_et_into_overlay(
            xml.as_bytes(),
            FeedId::new("siri_hasaname").unwrap(),
            EpochSec::new(1_766_518_400),
            &tt,
            &cw,
            &resolver,
            &matcher,
            &mut hc,
            1,
        )
        .unwrap()
        .into_inner();
        let d23 = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let t_rjx262 = tt.trip_idx(&TripId::new("T_RJX262").unwrap(), d23).unwrap();
        assert_eq!(
            res.overlay.trips.get(&t_rjx262).unwrap().stop_events[1].arr_delay_sec,
            Some(25 * 60)
        );
    }

    #[test]
    fn matches_fv_service_class_routes_for_tgv_wb_leo_ec_and_rjx_with_tie_rejection() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let munich = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("m1").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let stuttgart = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("s1").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.7840,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let augsburg = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("a1").unwrap(),
                name: "Augsburg Hbf".into(),
                lat: 48.3654,
                lon: 10.8856,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();

        let l_fv83 = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("r_83").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "83".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "FV".into(),
                is_long_distance: true,
            })
            .unwrap();
        let l_ws = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("r_ws").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "WS".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "FV".into(),
                is_long_distance: true,
            })
            .unwrap();
        let l_re = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("r_re").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RE 9".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();

        let d23 = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let st = |arr: &str, dep: &str, seq: u32| StopTime {
            arr: iso(arr),
            dep: iso(dep),
            seq,
            pickup: true,
            drop_off: true,
        };

        // TGV 9578 on opaque `fv_free` route "83" (service_class="FV").
        b.add_trip(RawTrip {
            feed,
            line_key: l_fv83,
            id: TripId::new("fv_tgv_9578").unwrap(),
            service_date: d23,
            short_name: String::new(),
            headsign: "Paris".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    munich,
                    st("2026-12-23T06:40:00+00:00", "2026-12-23T06:40:00+00:00", 1),
                ),
                (
                    stuttgart,
                    st("2026-12-23T08:50:00+00:00", "2026-12-23T08:55:00+00:00", 2),
                ),
            ],
        });
        // WESTbahn 963 on opaque `fv_free` route "WS" (service_class="FV").
        b.add_trip(RawTrip {
            feed,
            line_key: l_ws,
            id: TripId::new("fv_wb_963").unwrap(),
            service_date: d23,
            short_name: String::new(),
            headsign: "Wien".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    stuttgart,
                    st("2026-12-23T09:10:00+00:00", "2026-12-23T09:10:00+00:00", 1),
                ),
                (
                    augsburg,
                    st("2026-12-23T10:25:00+00:00", "2026-12-23T10:27:00+00:00", 2),
                ),
            ],
        });
        // Tied duplicate FV pair (must remain unmatched).
        for tid in ["fv_dup_a", "fv_dup_b"] {
            b.add_trip(RawTrip {
                feed,
                line_key: l_fv83,
                id: TripId::new(tid).unwrap(),
                service_date: d23,
                short_name: String::new(),
                headsign: "Paris".into(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        munich,
                        st("2026-12-23T12:00:00+00:00", "2026-12-23T12:00:00+00:00", 1),
                    ),
                    (
                        stuttgart,
                        st("2026-12-23T14:00:00+00:00", "2026-12-23T14:00:00+00:00", 2),
                    ),
                ],
            });
        }
        // Opaque FV trip that must NEVER be matched by a regional RE journey.
        b.add_trip(RawTrip {
            feed,
            line_key: l_fv83,
            id: TripId::new("fv_only_not_re").unwrap(),
            service_date: d23,
            short_name: String::new(),
            headsign: "Augsburg".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    munich,
                    st("2026-12-23T15:00:00+00:00", "2026-12-23T15:00:00+00:00", 1),
                ),
                (
                    augsburg,
                    st("2026-12-23T15:45:00+00:00", "2026-12-23T15:45:00+00:00", 2),
                ),
            ],
        });
        let _ = l_re;

        let tt = b.build().unwrap();
        let cw = StationCrosswalk::from_hubs_json_str(
            r#"{"hubs":[
                {"eva":"8000261","name":"München Hbf","lat":48.1402,"lon":11.5583,"tier":1,"hub_key":"muenchen_hbf","ifopt_prefix":"de:09162:100"},
                {"eva":"8000096","name":"Stuttgart Hbf","lat":48.7840,"lon":9.1816,"tier":1,"hub_key":"stuttgart_hbf","ifopt_prefix":"de:08111:6115"},
                {"eva":"8000013","name":"Augsburg Hbf","lat":48.3654,"lon":10.8856,"tier":2,"ifopt_prefix":"de:09761:10"}
            ]}"#,
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut hc = HealthCounters::with_defaults();

        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<Siri><ServiceDelivery>
  <ResponseTimestamp>2026-12-23T10:00:00+00:00</ResponseTimestamp>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-23T06:40:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-tgv</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>TGV</ProductCategoryRef>
    <LineRef>9578</LineRef>
    <EstimatedCalls>
      <EstimatedCall><StopPointRef>de:09162:100_G</StopPointRef><VisitNumber>1</VisitNumber><AimedDepartureTime>2026-12-23T06:40:00+00:00</AimedDepartureTime><ExpectedDepartureTime>2026-12-23T06:44:00+00:00</ExpectedDepartureTime></EstimatedCall>
      <EstimatedCall><StopPointRef>de:08111:6115_G</StopPointRef><VisitNumber>2</VisitNumber><AimedArrivalTime>2026-12-23T08:50:00+00:00</AimedArrivalTime><ExpectedArrivalTime>2026-12-23T08:56:00+00:00</ExpectedArrivalTime></EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>false</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-23T09:10:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-wb</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>WB</ProductCategoryRef>
    <LineRef>963</LineRef>
    <EstimatedCalls>
      <EstimatedCall><StopPointRef>de:08111:6115_G</StopPointRef><VisitNumber>1</VisitNumber><AimedDepartureTime>2026-12-23T09:10:00+00:00</AimedDepartureTime><ExpectedDepartureTime>2026-12-23T09:13:00+00:00</ExpectedDepartureTime></EstimatedCall>
      <EstimatedCall><StopPointRef>de:09761:10_G</StopPointRef><VisitNumber>2</VisitNumber><AimedArrivalTime>2026-12-23T10:25:00+00:00</AimedArrivalTime><ExpectedArrivalTime>2026-12-23T10:30:00+00:00</ExpectedArrivalTime></EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>false</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-23T12:00:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-dup</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>TGV</ProductCategoryRef>
    <LineRef>9599</LineRef>
    <EstimatedCalls>
      <EstimatedCall><StopPointRef>de:09162:100_G</StopPointRef><VisitNumber>1</VisitNumber><AimedDepartureTime>2026-12-23T12:00:00+00:00</AimedDepartureTime><ExpectedDepartureTime>2026-12-23T12:05:00+00:00</ExpectedDepartureTime></EstimatedCall>
      <EstimatedCall><StopPointRef>de:08111:6115_G</StopPointRef><VisitNumber>2</VisitNumber><AimedArrivalTime>2026-12-23T14:00:00+00:00</AimedArrivalTime><ExpectedArrivalTime>2026-12-23T14:05:00+00:00</ExpectedArrivalTime></EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>false</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
  <EstimatedVehicleJourney>
    <FramedVehicleJourneyRef><DataFrameRef>2026-12-23T15:00:00+00:00</DataFrameRef><DatedVehicleJourneyRef>j-re</DatedVehicleJourneyRef></FramedVehicleJourneyRef>
    <ProductCategoryRef>RE</ProductCategoryRef>
    <LineRef>9</LineRef>
    <EstimatedCalls>
      <EstimatedCall><StopPointRef>de:09162:100_G</StopPointRef><VisitNumber>1</VisitNumber><AimedDepartureTime>2026-12-23T15:00:00+00:00</AimedDepartureTime><ExpectedDepartureTime>2026-12-23T15:02:00+00:00</ExpectedDepartureTime></EstimatedCall>
      <EstimatedCall><StopPointRef>de:09761:10_G</StopPointRef><VisitNumber>2</VisitNumber><AimedArrivalTime>2026-12-23T15:45:00+00:00</AimedArrivalTime><ExpectedArrivalTime>2026-12-23T15:47:00+00:00</ExpectedArrivalTime></EstimatedCall>
    </EstimatedCalls>
    <IsCompleteStopSequence>false</IsCompleteStopSequence>
  </EstimatedVehicleJourney>
</ServiceDelivery></Siri>"#;

        let res = decode_siri_et_into_overlay(
            xml.as_bytes(),
            FeedId::new("siri_hasaname").unwrap(),
            EpochSec::new(1_766_484_000),
            &tt,
            &cw,
            &resolver,
            &matcher,
            &mut hc,
            1,
        )
        .unwrap()
        .into_inner();

        assert_eq!(res.stats.matched_trips, 2);
        assert_eq!(res.stats.unmatched_journeys, 2);
        let t_tgv = tt
            .trip_idx(&TripId::new("fv_tgv_9578").unwrap(), d23)
            .unwrap();
        assert_eq!(
            res.overlay.trips.get(&t_tgv).unwrap().stop_events[0].dep_delay_sec,
            Some(240)
        );
        let t_wb = tt
            .trip_idx(&TripId::new("fv_wb_963").unwrap(), d23)
            .unwrap();
        assert_eq!(
            res.overlay.trips.get(&t_wb).unwrap().stop_events[1].arr_delay_sec,
            Some(300)
        );
        // Opaque "FV" routes format live overrides as "<CAT> <NUM>" (not bare digits).
        assert_eq!(
            res.overlay
                .trips
                .get(&t_tgv)
                .and_then(|t| t.train_number_override.as_deref()),
            Some("TGV 9578")
        );
        assert_eq!(
            res.overlay
                .trips
                .get(&t_wb)
                .and_then(|t| t.train_number_override.as_deref()),
            Some("WB 963")
        );
    }

    #[test]
    fn siri_et_adapter_decodes_has_a_name_fixture_as_open_cc_by_4() {
        let (tt, mut cw, resolver, matcher) = build_fixture_timetable(true);
        let mut hc = HealthCounters::with_defaults();

        let adapter = SiriEtAdapter::has_a_name(FeedId::new("siri_hasaname").unwrap());
        assert_eq!(adapter.feed_id(), "siri_hasaname");
        assert!(!adapter.is_commercial_gated());
        assert_eq!(adapter.license_tag(), "cc_by_4");

        let licensed = adapter
            .decode_bytes_into_overlay(
                SAMPLE_XML.as_bytes(),
                EpochSec::new(1_766_518_500),
                &tt,
                &mut cw,
                &resolver,
                &matcher,
                &mut hc,
                1,
            )
            .unwrap();
        assert!(!licensed.is_commercial_gated());
        assert_eq!(licensed.license_tag(), "cc_by_4");
        assert!(!licensed.overlay().contains_commercial_gated());
        assert!(!licensed.overlay().trips.is_empty());
        let open = licensed.into_open().unwrap();
        assert_eq!(open.license(), OpenLicense::CcBy4);
    }
}
