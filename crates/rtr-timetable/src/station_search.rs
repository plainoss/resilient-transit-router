//! Deduplicated hub-level autocomplete and station query resolution over an
//! immutable [`Timetable`].
//!
//! Salvaged from `engine/src/station_search.rs` and adapted to
//! epoch-versioned [`Cluster`]s so split multi-level stations (e.g.
//! `Frankfurt(Main)Hbf` + `Frankfurt Hbf (tief)`) appear as a single clean hub
//! entry while explicit level/zone queries still target the right child stop.

use rtr_core::{ClusterId, LevelTag, StopId};
use serde::{Deserialize, Serialize};

use crate::idx::{ClusterIdx, StopIdx};
use crate::timetable::Timetable;

/// Hub autocomplete suggestion returned by [`search_hubs`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StationSuggestion {
    pub cluster_id: ClusterId,
    pub cluster: ClusterIdx,
    pub anchor_stop_id: StopId,
    pub name: String,
    pub served_stop_count: usize,
    pub total_stop_count: usize,
    pub departure_count: u32,
}

/// Resolved origin/destination query: the matched cluster (when a hub or
/// parent query matched), concrete served [`StopIdx`] list, and display name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedQuery {
    pub cluster: ClusterIdx,
    pub stops: Vec<StopIdx>,
    pub name: String,
    /// True when the user explicitly narrowed to a level (`(tief)` / `(oben)`).
    pub level_filtered: bool,
}

/// Normalizes a station name for fuzzy matching (lowercase, folds German
/// umlauts/ß and replaces punctuation with spaces).
pub fn norm_station(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        for lower in ch.to_lowercase() {
            let mapped = match lower {
                'ä' => "ae",
                'ö' => "oe",
                'ü' => "ue",
                'ß' => "ss",
                c if c.is_alphanumeric() => {
                    out.push(c);
                    prev_space = false;
                    continue;
                }
                _ => " ",
            };
            if mapped == " " {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            } else {
                out.push_str(mapped);
                prev_space = false;
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn cluster_departure_count(tt: &Timetable, c: ClusterIdx) -> (u32, usize) {
    let Some(cl) = tt.cluster(c) else {
        return (0, 0);
    };
    let mut deps = 0u32;
    let mut served = 0usize;
    for &s in &cl.members {
        let mut stop_deps = 0u32;
        for rs in tt.routes_at_stop(s) {
            if let Some(r) = tt.route(rs.route) {
                stop_deps = stop_deps.saturating_add(r.n_trips);
            }
        }
        if stop_deps > 0 {
            served += 1;
            deps = deps.saturating_add(stop_deps);
        }
    }
    (deps, served)
}

fn to_suggestion(
    tt: &Timetable,
    cidx: ClusterIdx,
    departure_count: u32,
    served_stop_count: usize,
) -> Option<StationSuggestion> {
    let cl = tt.cluster(cidx)?;
    let anchor = tt.stop(cl.anchor)?;
    Some(StationSuggestion {
        cluster_id: cl.id.clone(),
        cluster: cidx,
        anchor_stop_id: anchor.id.clone(),
        name: cl.name.clone(),
        served_stop_count,
        total_stop_count: cl.members.len(),
        departure_count,
    })
}

/// Deduplicated hub-level autocomplete over `tt.clusters()`.
///
/// Only clusters with at least one served departure are returned, ranked by
/// match quality (exact > prefix > substring > all tokens), an Hbf bonus, and
/// total scheduled departures.
pub fn search_hubs(tt: &Timetable, query: &str, limit: usize) -> Vec<StationSuggestion> {
    if limit == 0 {
        return Vec::new();
    }
    let q_norm = norm_station(query);
    if q_norm.is_empty() {
        let mut top: Vec<(u32, usize, ClusterIdx)> = tt
            .clusters()
            .iter()
            .enumerate()
            .filter_map(|(i, _)| {
                let cidx = ClusterIdx::from_usize(i)?;
                let (deps, served) = cluster_departure_count(tt, cidx);
                (deps > 0).then_some((deps, served, cidx))
            })
            .collect();
        top.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
        return top
            .into_iter()
            .take(limit)
            .filter_map(|(deps, served, cidx)| to_suggestion(tt, cidx, deps, served))
            .collect();
    }

    let q_tokens: Vec<&str> = q_norm.split_whitespace().collect();
    let mut scored: Vec<(i32, u32, usize, ClusterIdx)> = Vec::new();

    for (i, cl) in tt.clusters().iter().enumerate() {
        let Some(cidx) = ClusterIdx::from_usize(i) else {
            continue;
        };
        let (deps, served) = cluster_departure_count(tt, cidx);
        if deps == 0 {
            continue;
        }
        let hay = norm_station(&cl.name);
        let exact = hay == q_norm;
        let starts = hay.starts_with(&q_norm);
        let contains = hay.contains(&q_norm);
        let all_tokens = !q_tokens.is_empty() && q_tokens.iter().all(|t| hay.contains(t));
        if !contains && !all_tokens {
            continue;
        }
        let match_score = if exact {
            400
        } else if starts {
            300
        } else if contains {
            200
        } else {
            100
        };
        let hbf_bonus = if hay.contains("hbf") || hay.contains("hauptbahnhof") {
            40
        } else {
            0
        };
        scored.push((match_score + hbf_bonus, deps, served, cidx));
    }

    scored.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.3.cmp(&b.3))
    });
    scored
        .into_iter()
        .take(limit)
        .filter_map(|(_, deps, served, cidx)| to_suggestion(tt, cidx, deps, served))
        .collect()
}

/// Resolves a user query (cluster id, stop id, or hub name with optional
/// `(tief)` / `(oben)` qualifier) into concrete served [`StopIdx`]es.
///
/// General hub queries always expand to ALL served child stops in the cluster
/// (never dropping platforms). Explicit level qualifiers narrow to matching
/// stops within the matched cluster when at least one exists.
pub fn resolve_query_stops(tt: &Timetable, query: &str) -> Option<ResolvedQuery> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Exact stop id match: if anchor/station, expand whole cluster; else that stop.
    if let Some(sidx) = tt.stop_idx_str(trimmed) {
        let st = tt.stop(sidx)?;
        let cl = tt.cluster(st.cluster)?;
        if cl.anchor == sidx || !st.kind.is_boardable() {
            let stops: Vec<StopIdx> = tt.cluster_served_stops(st.cluster).collect();
            return Some(ResolvedQuery {
                cluster: st.cluster,
                stops,
                name: cl.name.clone(),
                level_filtered: false,
            });
        }
        return Some(ResolvedQuery {
            cluster: st.cluster,
            stops: vec![sidx],
            name: st.name.clone(),
            level_filtered: false,
        });
    }

    // 2. Detect explicit vertical level qualifier.
    let low = trimmed.to_lowercase();
    let (explicit_level, base_query) = if low.contains("(tief)") {
        (Some(LevelTag::Tief), low.replace("(tief)", " "))
    } else if low.ends_with(" tief") {
        (
            Some(LevelTag::Tief),
            low.trim_end_matches(" tief").to_string(),
        )
    } else if low.contains("(oben)") {
        (Some(LevelTag::Oben), low.replace("(oben)", " "))
    } else if low.ends_with(" oben") {
        (
            Some(LevelTag::Oben),
            low.trim_end_matches(" oben").to_string(),
        )
    } else {
        (None, low)
    };

    let q_for_search = if explicit_level.is_some() {
        base_query.trim()
    } else {
        trimmed
    };
    let hit = search_hubs(tt, q_for_search, 1).into_iter().next()?;
    let all_served: Vec<StopIdx> = tt.cluster_served_stops(hit.cluster).collect();

    if let Some(level) = explicit_level {
        let narrowed: Vec<StopIdx> = all_served
            .iter()
            .copied()
            .filter(|&s| tt.stop(s).is_some_and(|st| st.level == level))
            .collect();
        if !narrowed.is_empty() {
            return Some(ResolvedQuery {
                cluster: hit.cluster,
                stops: narrowed,
                name: format!("{} ({})", hit.name, level.as_str()),
                level_filtered: true,
            });
        }
    }

    Some(ResolvedQuery {
        cluster: hit.cluster,
        stops: all_served,
        name: hit.name,
        level_filtered: false,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::builder::{RawLine, RawStop, RawTrip, TimetableBuilder};
    use crate::model::{LocationKind, StopTime, TransferPolicy};
    use chrono::NaiveDate;
    use rtr_core::{ClusterEpoch, FeedId, OpenLicense, RouteId, SchedEpoch, TripId, TzId};

    #[test]
    fn norm_station_folds_umlauts_and_punctuation() {
        assert_eq!(norm_station("München Hbf"), "muenchen hbf");
        assert_eq!(norm_station("Frankfurt(Main)Hbf"), "frankfurt main hbf");
        assert_eq!(norm_station("Große Straße"), "grosse strasse");
    }

    #[test]
    fn search_and_resolve_cluster_and_level() {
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
        let p = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("2or8").unwrap(),
                name: "Frankfurt(Main)Hbf".into(),
                lat: 50.10716,
                lon: 8.66376,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let gl7 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("2or8_p7").unwrap(),
                name: "Frankfurt(Main)Hbf Gl. 7".into(),
                lat: 50.1072,
                lon: 8.6638,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("2or8").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("7".into()),
                global_ref: None,
            })
            .unwrap();
        let tief = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("1ok1_tief").unwrap(),
                name: "Frankfurt Hbf (tief)".into(),
                lat: 50.1071,
                lon: 8.6637,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("2or8").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Tief,
                platform_code: Some("101".into()),
                global_ref: None,
            })
            .unwrap();
        let muc = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("11vv").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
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
                id: RouteId::new("ICE22").unwrap(),
                agency: None,
                operator_uid: None,
                short_name: "ICE 22".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: d,
            short_name: "ICE 22".into(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    gl7,
                    StopTime {
                        arr: SchedEpoch::from_utc(1000),
                        dep: SchedEpoch::from_utc(1000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    muc,
                    StopTime {
                        arr: SchedEpoch::from_utc(5000),
                        dep: SchedEpoch::from_utc(5000),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T2").unwrap(),
            service_date: d,
            short_name: "S1".into(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    tief,
                    StopTime {
                        arr: SchedEpoch::from_utc(2000),
                        dep: SchedEpoch::from_utc(2000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    muc,
                    StopTime {
                        arr: SchedEpoch::from_utc(6000),
                        dep: SchedEpoch::from_utc(6000),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let _ = p;
        let tt = b.build().unwrap();

        let hits = search_hubs(&tt, "frankfurt", 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].served_stop_count, 2);

        let all = resolve_query_stops(&tt, "Frankfurt Hbf").unwrap();
        assert_eq!(all.stops.len(), 2);
        assert!(!all.level_filtered);

        let only_tief = resolve_query_stops(&tt, "Frankfurt Hbf (tief)").unwrap();
        assert_eq!(only_tief.stops.len(), 1);
        assert!(only_tief.level_filtered);
        assert_eq!(
            tt.stop(only_tief.stops[0]).unwrap().id.as_str(),
            "1ok1_tief"
        );
    }
}
