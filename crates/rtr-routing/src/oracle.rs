//! Differential oracle recall harness for recorded `nigiri` itineraries
//! (plan §7 item 7).
//!
//! Normalizes:
//! - parent → child stop IDs via cluster lookup map
//! - strips leading, trailing, and intermediate intra-station walks
//! - normalizes `nigiri` `NO_DATA` and `TRACK_CHANGED` quirks
//!
//! Asserts **superset recall**: every valid normalized `nigiri` itinerary
//! must appear in `rtr-routing`'s output, while retaining extra slower-but-safer
//! direct options (like `ICE 11`) is intentionally rewarded.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rtr_core::{ClusterId, RealtimeState, SchedEpoch, norm_line_token};
use serde::{Deserialize, Serialize};

use crate::error::{Result, RoutingError};
use crate::meat::ResilientItinerary;

/// Root JSON document format for recorded `nigiri` oracle fixtures.
/// See `oracles/README.md` for full schema documentation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NigiriOracleFixture {
    pub schema_version: u32,
    pub oracle_commit: String,
    pub origin_cluster: String,
    pub dest_cluster: String,
    pub min_dep_utc: i64,
    pub max_dep_utc: i64,
    #[serde(default)]
    pub mode: String,
    pub itineraries: Vec<NigiriRecordedItinerary>,
}

/// One recorded `nigiri` itinerary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NigiriRecordedItinerary {
    pub label: String,
    pub legs: Vec<NigiriRecordedLeg>,
}

/// One recorded `nigiri` leg (`TRANSIT`, `WALK`, or `FOOTPATH`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NigiriRecordedLeg {
    pub mode: String,
    #[serde(default)]
    pub line: String,
    pub from_stop: String,
    pub to_stop: String,
    pub sched_dep_utc: i64,
    pub sched_arr_utc: i64,
    #[serde(default)]
    pub rt_status: Option<String>,
    #[serde(default)]
    pub track_changed: bool,
}

/// Normalized transit-only leg signature used for superset-recall checks.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NormalizedTransitLeg {
    pub line_token: String,
    pub from_cluster: String,
    pub to_cluster: String,
    pub sched_dep: SchedEpoch,
}

/// Loads a recorded `nigiri` JSON fixture from disk.
pub fn load_nigiri_fixture(path: &Path) -> Result<NigiriOracleFixture> {
    let raw = std::fs::read_to_string(path).map_err(|e| RoutingError::Oracle(e.to_string()))?;
    parse_nigiri_fixture(&raw)
}

/// Parses a recorded `nigiri` JSON fixture from a string.
pub fn parse_nigiri_fixture(json: &str) -> Result<NigiriOracleFixture> {
    let fixture: NigiriOracleFixture =
        serde_json::from_str(json).map_err(|e| RoutingError::Oracle(e.to_string()))?;
    if fixture.schema_version != 1 {
        return Err(RoutingError::Oracle(format!(
            "unsupported schema_version {}, expected 1",
            fixture.schema_version
        )));
    }
    Ok(fixture)
}

/// Normalizes a `nigiri` `rt_status` quirk string to [`RealtimeState`].
pub fn normalize_nigiri_rt_status(raw: Option<&str>, track_changed: bool) -> RealtimeState {
    if track_changed {
        return RealtimeState::TrackChanged;
    }
    match raw.map(|s| s.trim().to_ascii_uppercase()).as_deref() {
        None | Some("") | Some("NO_DATA") | Some("UNKNOWN") => RealtimeState::NoData,
        Some("SCHEDULED") | Some("ON_TIME") => RealtimeState::Scheduled,
        Some("CANCELLED") | Some("CANCELED") => RealtimeState::Cancelled,
        Some("ADDED") => RealtimeState::Added,
        Some("DUPLICATED") => RealtimeState::Duplicated,
        Some("SKIPPED") => RealtimeState::Skipped,
        Some("TRACK_CHANGED") => RealtimeState::TrackChanged,
        _ => RealtimeState::NoData,
    }
}

/// Converts a recorded `nigiri` itinerary into its normalized transit-only
/// signature, skipping walks/footpaths and mapping parent/child stop IDs into
/// canonical cluster keys.
///
/// Returns `None` if the itinerary has no non-walk transit legs or is cancelled.
pub fn normalize_nigiri_itinerary(
    itin: &NigiriRecordedItinerary,
    stop_to_cluster: &HashMap<String, ClusterId>,
) -> Option<Vec<NormalizedTransitLeg>> {
    let mut seq = Vec::new();
    for leg in &itin.legs {
        let mode_up = leg.mode.trim().to_ascii_uppercase();
        if mode_up == "WALK" || mode_up == "FOOTPATH" || mode_up == "TRANSFER" {
            continue;
        }
        let state = normalize_nigiri_rt_status(leg.rt_status.as_deref(), leg.track_changed);
        if state.is_unavailable() {
            return None;
        }
        let from_cluster = stop_to_cluster
            .get(&leg.from_stop)
            .map(ClusterId::canonical_key)
            .unwrap_or_else(|| leg.from_stop.clone());
        let to_cluster = stop_to_cluster
            .get(&leg.to_stop)
            .map(ClusterId::canonical_key)
            .unwrap_or_else(|| leg.to_stop.clone());
        // Strip accidental intra-station transit-tagged hop.
        if from_cluster == to_cluster {
            continue;
        }
        seq.push(NormalizedTransitLeg {
            line_token: norm_line_token(&leg.line),
            from_cluster,
            to_cluster,
            sched_dep: SchedEpoch::from_utc(leg.sched_dep_utc),
        });
    }
    if seq.is_empty() { None } else { Some(seq) }
}

/// Converts `rtr-routing` output itineraries into normalized transit-only
/// signatures using the same cluster map.
pub fn normalize_router_itineraries(
    itins: &[ResilientItinerary],
    stop_to_cluster: &HashMap<String, ClusterId>,
) -> HashSet<Vec<NormalizedTransitLeg>> {
    itins
        .iter()
        .map(|it| {
            it.legs
                .iter()
                .map(|leg| NormalizedTransitLeg {
                    line_token: norm_line_token(&leg.line_name),
                    from_cluster: stop_to_cluster
                        .get(&leg.from_stop)
                        .map(ClusterId::canonical_key)
                        .unwrap_or_else(|| leg.from_stop.clone()),
                    to_cluster: stop_to_cluster
                        .get(&leg.to_stop)
                        .map(ClusterId::canonical_key)
                        .unwrap_or_else(|| leg.to_stop.clone()),
                    sched_dep: leg.sched_dep,
                })
                .collect()
        })
        .collect()
}

/// Asserts **superset recall**: every valid normalized `nigiri` itinerary is
/// present in `router_itins`. Returns the list of missing labels on failure.
pub fn check_superset_recall(
    fixture: &NigiriOracleFixture,
    router_itins: &[ResilientItinerary],
    stop_to_cluster: &HashMap<String, ClusterId>,
) -> std::result::Result<(), Vec<String>> {
    let router_set = normalize_router_itineraries(router_itins, stop_to_cluster);
    let mut missing = Vec::new();
    for itin in &fixture.itineraries {
        let Some(norm_seq) = normalize_nigiri_itinerary(itin, stop_to_cluster) else {
            continue;
        };
        if !router_set.contains(&norm_seq) {
            missing.push(itin.label.clone());
        }
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}
