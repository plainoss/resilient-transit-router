use crate::delay_model::norm_station;
use crate::gtfs::{DayTimetable, Hub, Station};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct StationSuggestion {
    pub id: String,
    pub gtfs_id: String,
    pub name: String,
    pub raw_name: String,
    pub daily_departures: u32,
    pub avg_added_delay: f64,
    pub avg_delay: f64,
    pub sub_hub_count: usize,
}

/// Deduplicated hub-level autocomplete over `tt.hubs` so split multi-level stations
/// (e.g. `Stuttgart Hbf` + `Stuttgart Hbf (tief)`) appear as a single clean hub entry.
pub fn search_hubs(hubs: &[Hub], query: &str, limit: usize) -> Vec<StationSuggestion> {
    let q_norm = norm_station(query);
    if q_norm.is_empty() {
        let mut top: Vec<&Hub> = hubs.iter().filter(|h| h.daily_departures > 0).collect();
        top.sort_unstable_by(|a, b| b.daily_departures.cmp(&a.daily_departures));
        return top.into_iter().take(limit).map(hub_to_suggestion).collect();
    }

    let q_tokens: Vec<&str> = q_norm.split_whitespace().collect();
    let mut scored: Vec<(i32, u32, &Hub)> = Vec::new();

    for hub in hubs {
        if hub.daily_departures == 0 {
            continue;
        }
        let hay = &hub.norm_name;
        let exact = hay == &q_norm;
        let starts = hay.starts_with(&q_norm);
        let contains = hay.contains(&q_norm);
        let all_tokens = q_tokens.iter().all(|t| hay.contains(t));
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
        let hbf_bonus = if hay.contains("hbf") { 40 } else { 0 };
        scored.push((match_score + hbf_bonus, hub.daily_departures, hub));
    }

    scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, _, h)| hub_to_suggestion(h))
        .collect()
}

/// Resolve a user origin/destination query into all member sub-hub station indices (`origin_nodes` / `dest_nodes`)
/// plus canonical display name. Explicit zone queries (e.g. `"Stuttgart Hbf (tief)"`) or explicit sub-hub IDs
/// target that single sub-hub; general hub queries (e.g. `"Stuttgart Hbf"`) match all member sub-hubs.
pub fn resolve_query_nodes(tt: &DayTimetable, query: &str) -> Option<(Vec<u32>, String)> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Exact gtfs_id (or merged parent / child alias) match
    if let Some(st) = tt
        .stations
        .iter()
        .find(|s| s.gtfs_id == trimmed)
        .or_else(|| {
            tt.gtfs_id_to_station
                .get(trimmed)
                .and_then(|&idx| tt.stations.get(idx as usize))
        })
    {
        if let Some(hub) = tt.hubs.get(st.hub_id as usize) {
            if hub.primary_gtfs_id == trimmed || hub.primary_gtfs_id == st.gtfs_id {
                return Some((hub.member_stations.clone(), hub.name.clone()));
            }
        }
        return Some((vec![st.idx], st.name.clone()));
    }

    // 2. Explicit zone qualifier in text (e.g. "(tief)", "(oben)", "gl.5-10", "gl.27-36", "gl.11-12", "vorplatz", "albtalbahnhof")
    let low = trimmed.to_lowercase();
    let (explicit_zone, stripped_base): (Option<&str>, String) = if low.contains("(tief)") {
        (Some("tief"), low.replace("(tief)", " "))
    } else if low.ends_with(" tief") {
        (Some("tief"), low.trim_end_matches(" tief").to_string())
    } else if low.contains("(oben)") {
        (Some("oben"), low.replace("(oben)", " "))
    } else if low.ends_with(" oben") {
        (Some("oben"), low.trim_end_matches(" oben").to_string())
    } else if low.contains("gl.5-10") || low.contains("gl. 5-10") {
        (
            Some("gl.5-10"),
            low.replace("(gl.5-10)", " ")
                .replace("(gl. 5-10)", " ")
                .replace("gl.5-10", " ")
                .replace("gl. 5-10", " "),
        )
    } else if low.contains("gl.27-36") || low.contains("gl. 27-36") {
        (
            Some("gl.27-36"),
            low.replace("(gl.27-36)", " ")
                .replace("(gl. 27-36)", " ")
                .replace("gl.27-36", " ")
                .replace("gl. 27-36", " "),
        )
    } else if low.contains("gl.11-12") || low.contains("gl. 11-12") {
        (
            Some("gl.11-12"),
            low.replace("(gl.11-12)", " ")
                .replace("(gl. 11-12)", " ")
                .replace("gl.11-12", " ")
                .replace("gl. 11-12", " "),
        )
    } else if low.contains("vorplatz") {
        (
            Some("vorplatz"),
            low.replace("(vorplatz)", " ").replace("vorplatz", " "),
        )
    } else if low.contains("albtalbahnhof") {
        (
            Some("albtalbahnhof"),
            low.replace("(albtalbahnhof)", " ").replace("albtalbahnhof", " "),
        )
    } else if low.contains("(s-bahn)") || low.ends_with(" s-bahn") {
        (
            Some("s-bahn"),
            low.replace("(s-bahn)", " ").replace("s-bahn", " "),
        )
    } else {
        (None, low.clone())
    };

    let q_norm = norm_station(trimmed);
    let base_q_norm = norm_station(&stripped_base);
    if let Some(ez) = explicit_zone {
        if let Some(st) = tt
            .stations
            .iter()
            .filter(|s| {
                s.zone_label
                    .as_deref()
                    .is_some_and(|z| z.to_lowercase() == ez)
                    && {
                        let h_norm = norm_station(&s.hub_name);
                        s.norm_name == q_norm
                            || (!base_q_norm.is_empty() && (s.norm_name == base_q_norm || h_norm == base_q_norm))
                            || s.name.to_lowercase().contains(&low)
                            || (!base_q_norm.is_empty() && h_norm.contains(&base_q_norm))
                            || (!q_norm.is_empty() && h_norm.contains(&q_norm))
                    }
            })
            .max_by_key(|s| s.daily_departures)
        {
            return Some((vec![st.idx], st.name.clone()));
        }
    }

    // 3. Hub-level lookup (matches all sub-hub members for e.g. "Stuttgart Hbf", "Berlin Hbf", "München Hbf")
    if !tt.hubs.is_empty() && !q_norm.is_empty() {
        if let Some(hub) = tt
            .hubs
            .iter()
            .filter(|h| h.norm_name == q_norm && h.daily_departures > 0)
            .max_by_key(|h| h.daily_departures)
        {
            return Some((hub.member_stations.clone(), hub.name.clone()));
        }
        let hits = search_hubs(&tt.hubs, trimmed, 1);
        if let Some(hit) = hits.first() {
            if let Some(hub) = tt.hubs.iter().find(|h| h.primary_gtfs_id == hit.id) {
                return Some((hub.member_stations.clone(), hub.name.clone()));
            }
        }
    }

    // 4. Fallback to station-level match (e.g. synthetic test timetables with empty hubs)
    find_station_by_query(&tt.stations, trimmed).map(|st| (vec![st.idx], st.name.clone()))
}

pub fn search_stations(stations: &[Station], query: &str, limit: usize) -> Vec<StationSuggestion> {
    let q_norm = norm_station(query);
    if q_norm.is_empty() {
        let mut top: Vec<&Station> = stations.iter().filter(|s| s.daily_departures > 0).collect();
        top.sort_unstable_by(|a, b| b.daily_departures.cmp(&a.daily_departures));
        return top.into_iter().take(limit).map(to_suggestion).collect();
    }

    let q_tokens: Vec<&str> = q_norm.split_whitespace().collect();
    let mut scored: Vec<(i32, u32, &Station)> = Vec::new();

    for st in stations {
        if st.daily_departures == 0 {
            continue;
        }
        let hay = &st.norm_name;
        let exact = hay == &q_norm;
        let starts = hay.starts_with(&q_norm);
        let contains = hay.contains(&q_norm);
        let all_tokens = q_tokens.iter().all(|t| hay.contains(t));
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
        let hbf_bonus = if hay.contains("hbf") { 40 } else { 0 };
        scored.push((match_score + hbf_bonus, st.daily_departures, st));
    }

    scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, _, s)| to_suggestion(s))
        .collect()
}

pub fn find_station_by_query<'a>(stations: &'a [Station], query: &str) -> Option<&'a Station> {
    // Allow exact gtfs_id match first
    if let Some(st) = stations.iter().find(|s| s.gtfs_id == query) {
        return Some(st);
    }
    let q_norm = norm_station(query);
    if q_norm.is_empty() {
        return None;
    }
    // Exact normalized match with max daily departures
    if let Some(st) = stations
        .iter()
        .filter(|s| s.norm_name == q_norm && s.daily_departures > 0)
        .max_by_key(|s| s.daily_departures)
    {
        return Some(st);
    }
    // Otherwise top search result
    let hits = search_stations(stations, query, 1);
    hits.first()
        .and_then(|hit| stations.iter().find(|s| s.gtfs_id == hit.id))
}

fn hub_to_suggestion(hub: &Hub) -> StationSuggestion {
    StationSuggestion {
        id: hub.primary_gtfs_id.clone(),
        gtfs_id: hub.primary_gtfs_id.clone(),
        name: hub.name.clone(),
        raw_name: hub.name.clone(),
        daily_departures: hub.daily_departures,
        avg_added_delay: hub.avg_added_delay,
        avg_delay: hub.avg_delay,
        sub_hub_count: hub.member_stations.len(),
    }
}

fn to_suggestion(st: &Station) -> StationSuggestion {
    StationSuggestion {
        id: st.gtfs_id.clone(),
        gtfs_id: st.gtfs_id.clone(),
        name: st.name.clone(),
        raw_name: st.raw_name.clone(),
        daily_departures: st.daily_departures,
        avg_added_delay: st.avg_added_delay,
        avg_delay: st.avg_delay,
        sub_hub_count: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_resolve_query_nodes_supports_merged_parent_aliases() {
        let mk_st = |idx: u32, id: &str, name: &str, hub_id: u32| Station {
            idx,
            gtfs_id: id.into(),
            name: name.into(),
            raw_name: name.into(),
            norm_name: norm_station(name),
            station_key: Some(norm_station(name)),
            hub_id,
            hub_name: "Hub A".into(),
            zone_label: if idx == 1 { Some("tief".into()) } else { None },
            lat: 48.7,
            lon: 9.4,
            daily_departures: 50,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("561516".into(), 0);
        gtfs_id_to_station.insert("8000302".into(), 0); // merged primary alias
        gtfs_id_to_station.insert("561516_tief".into(), 1);
        gtfs_id_to_station.insert("8098302".into(), 1); // merged sub-hub alias

        let tt = DayTimetable {
            date_str: "2025-11-15".into(),
            is_weekend: true,
            stations: vec![
                mk_st(0, "561516", "Bahnhof Plochingen", 0),
                mk_st(1, "561516_tief", "Bahnhof Plochingen (tief)", 0),
            ],
            hubs: vec![Hub {
                id: 0,
                primary_gtfs_id: "561516".into(),
                name: "Bahnhof Plochingen".into(),
                norm_name: "bahnhof plochingen".into(),
                station_key: Some("plochingen".into()),
                member_stations: vec![0, 1],
                daily_departures: 100,
                avg_added_delay: 0.0,
                avg_delay: 0.0,
            }],
            footpaths: vec![vec![]; 2],
            gtfs_id_to_station,
            trips: vec![],
            raw_trip_to_indices: HashMap::new(),
            connections: vec![],
            static_fwd_all: vec![],
            static_bwd_all: vec![],
            static_fwd_reg: vec![],
            static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };

        // Merged primary EVA alias expands to all hub members cleanly
        let (nodes_pri, _) = resolve_query_nodes(&tt, "8000302").expect("merged primary alias");
        assert_eq!(nodes_pri, vec![0, 1]);

        // Merged sub-hub EVA alias targets only that sub-hub
        let (nodes_sub, _) = resolve_query_nodes(&tt, "8098302").expect("merged sub-hub alias");
        assert_eq!(nodes_sub, vec![1]);
    }
}
