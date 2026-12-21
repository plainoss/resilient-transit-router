pub mod delay_model;
pub mod gtfs;
pub mod meat;
pub mod montecarlo;
pub mod nigiri_gateway;
pub mod realtime;
pub mod rtrp;
pub mod station_search;

#[cfg(test)]
mod tests {
    use crate::delay_model::{norm_station, DelayDist, DelayModel, NUM_BINS};
    use crate::gtfs::{build_day_timetable, parse_gtfs_time_min, Connection, DayTimetable, Footpath, Hub, StaticFeeds, Station, Trip};
    use crate::meat::{query_resilient_routes, QueryParams, RiskProfile, TicketMode, WalkPace};
    use crate::realtime::LiveOverlay;
    use crate::station_search::{resolve_query_nodes, search_hubs};
    use chrono::NaiveDate;
    use std::collections::HashMap;
    use std::path::Path;

    fn default_query_params(origin_idx: u32, dest_idx: u32) -> QueryParams {
        QueryParams {
            origin_idx,
            dest_idx,
            origin_nodes: vec![origin_idx],
            dest_nodes: vec![dest_idx],
            origin_label: None,
            dest_label: None,
            max_transfers: 2,
            mode: TicketMode::Flex,
            deadline_min: None,
            risk_profile: RiskProfile::Balanced,
            theta: 0.025,
            miss_penalty_min: 10.0,
            walk_offset_min: 0,
            walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(),
            min_dep_min: 0,
            max_dep_min: 1439,
        }
    }

    fn load_real_assets() -> (DelayModel, DayTimetable, LiveOverlay) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let feeds = StaticFeeds::load_from_dir(&root.join("data/raw")).expect("load feeds");
        let date = NaiveDate::from_ymd_opt(2026, 12, 14).unwrap();
        let tt = build_day_timetable(&feeds, &model, date).expect("build timetable");
        let rt = LiveOverlay::load_from_file(&root.join("data/raw/realtime-free.pb"), &tt)
            .unwrap_or_default();
        (model, tt, rt)
    }

    #[test]
    fn test_norm_and_time_parsing() {
        assert_eq!(norm_station("Aachen, Hbf"), "aachen hbf");
        assert_eq!(norm_station("S+U Berlin Hauptbahnhof"), "berlin hbf");
        assert_eq!(norm_station("Hamburg, Hamburg Hbf"), "hamburg hbf");
        assert_eq!(norm_station("München Hbf"), "muenchen hbf");
        assert_eq!(parse_gtfs_time_min("25:10:00"), Some(1510));
        assert_eq!(parse_gtfs_time_min("08:05:30"), Some(486));
    }

    #[test]
    fn test_synthetic_meat_exact_fallback_and_cancel() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        // Construct a synthetic 3-stop network: A -> B -> C
        // Leg 1: T1 departs A at 480 (08:00), arrives B at 540 (09:00)
        //   50% on time (0m delay), 50% +16m delay (bin 7, center ~16m)
        // Leg 2a: T2 departs B at 550 (09:10), arrives C at 610 (10:10) [tight 10m buf, min_transfer=5 -> caught if 0m delay, missed if +16m!]
        // Leg 2b: T3 departs B at 580 (09:40), arrives C at 640 (10:40) [fallback +30m later]
        // Exact analytical expected arrival at C (with deterministic 0 delay on Leg 2a/2b):
        //   0.5 * 610 + 0.5 * 640 = 625.0 (duration = 145.0 min)
        let make_station = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.05,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![
            make_station(0, "A", "Stop A"),
            make_station(1, "B", "Stop B"),
            make_station(2, "C", "Stop C"),
        ];
        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("A".to_string(), 0);
        gtfs_id_to_station.insert("B".to_string(), 1);
        gtfs_id_to_station.insert("C".to_string(), 2);

        let mut pmf_half = [0.0f32; NUM_BINS];
        pmf_half[0] = 0.5;
        pmf_half[7] = 0.5; // bin 7 center ~16.0 min
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;

        let t1 = Trip {
            idx: 0,
            internal_id: "fv:T1".to_string(),
            raw_trip_id: "T1".to_string(),
            feed: "fv",
            route_short: "ICE 1".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE1".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![480, 540],
            dep_mins: vec![480, 540],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.0 }, DelayDist { pmf: pmf_half, p_cancel: 0.0 }],
        };
        let t2 = Trip {
            idx: 1,
            internal_id: "fv:T2".to_string(),
            raw_trip_id: "T2".to_string(),
            feed: "fv",
            route_short: "ICE 2".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE2".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![1, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![550, 610],
            dep_mins: vec![550, 610],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.0 }, DelayDist { pmf: pmf_zero, p_cancel: 0.0 }],
        };
        let t3 = Trip {
            idx: 2,
            internal_id: "rv:T3".to_string(),
            raw_trip_id: "T3".to_string(),
            feed: "rv",
            route_short: "RE 3".to_string(),
            train_cat: "RE".to_string(),
            line_clean: "RE3".to_string(),
            is_long_distance: false,
            service_day_offset: 0,
            stop_indices: vec![1, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![580, 640],
            dep_mins: vec![580, 640],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.0 }, DelayDist { pmf: pmf_zero, p_cancel: 0.0 }],
        };
        let t4 = Trip {
            idx: 3,
            internal_id: "rv:T4".to_string(),
            raw_trip_id: "T4".to_string(),
            feed: "rv",
            route_short: "RE 4".to_string(),
            train_cat: "RE".to_string(),
            line_clean: "RE4".to_string(),
            is_long_distance: false,
            service_day_offset: 0,
            stop_indices: vec![0, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![500, 680],
            dep_mins: vec![500, 680],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.0 }, DelayDist { pmf: pmf_zero, p_cancel: 0.0 }],
        };

        let mut connections = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 480, arr_min: 540, is_long_distance: true },
            Connection { trip_idx: 3, leg_seq: 0, from_stop: 0, to_stop: 2, dep_min: 500, arr_min: 680, is_long_distance: false },
            Connection { trip_idx: 1, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 550, arr_min: 610, is_long_distance: true },
            Connection { trip_idx: 2, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 580, arr_min: 640, is_long_distance: false },
        ];
        connections.sort_by_key(|c| c.dep_min);

        let mut tt = DayTimetable {
            date_str: "2026-12-14".to_string(),
            is_weekend: false,
            stations,
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 3],
            gtfs_id_to_station,
            trips: vec![t1, t2, t3, t4],
            raw_trip_to_indices: HashMap::new(),
            connections,
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let params = default_query_params(0, 2);

        let res = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &params);
        let first = res.itineraries.iter().find(|it| it.dep_min == 480).expect("480 dep");
        println!(
            "Synthetic MEAT E[arr]={:.2} (analytical=625.0), catch_p={:.3}, fallbacks={:?}",
            first.metrics.expected_arr_min,
            first.transfer_nodes[0].catch_prob,
            first.transfer_nodes[0].fallbacks
        );
        assert!((first.metrics.expected_arr_min - 625.0).abs() < 3.0);
        assert!((first.transfer_nodes[0].catch_prob - 0.5).abs() < 0.02);
        assert_eq!(first.transfer_nodes[0].fallbacks[0].next_trip_id, "rv:T3");

        // Test Regional mode excludes T1/T2 and uses T4
        let reg_params = QueryParams { mode: TicketMode::Regional, ..params.clone() };
        let res_reg = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &reg_params);
        assert_eq!(res_reg.itineraries.len(), 1);
        assert_eq!(res_reg.itineraries[0].legs[0].trip_id, "rv:T4");

        // Test live cancellation of T1 forces immediate replan onto T4
        let mut live = LiveOverlay::default();
        live.inject_disruption(&tt, "fv:T1", 0, true);
        let res_can = query_resilient_routes(&tt, &model, &live, &params);
        assert!(res_can.itineraries.iter().all(|it| it.legs[0].trip_id != "fv:T1"));
        assert!(res_can.itineraries.iter().any(|it| it.legs[0].trip_id == "rv:T4"));
    }

    #[test]
    fn test_load_gtfs_and_delay_model() {
        let (model, tt, rt) = load_real_assets();
        println!(
            "Loaded {} stations, {} trips, {} connections | GTFS-RT entities={}, matched={}, delayed={}, canceled={}",
            tt.stations.len(),
            tt.trips.len(),
            tt.connections.len(),
            rt.total_entities,
            rt.matched_trips,
            rt.delayed_trips,
            rt.canceled_trips
        );
        assert!(tt.stations.len() > 5000);
        assert!(tt.trips.len() > 20000);
        assert!(tt.connections.len() > 200000);

        let mut fv_total = 0usize;
        let mut fv_matched = 0usize;
        for t in tt.trips.iter().filter(|t| t.feed == "fv" && t.service_day_offset == 0) {
            for &sidx in &t.stop_indices {
                fv_total += 1;
                if tt.stations[sidx as usize].station_key.is_some() {
                    fv_matched += 1;
                }
            }
        }
        let match_pct = 100.0 * (fv_matched as f64) / (fv_total.max(1) as f64);
        assert!(match_pct > 74.0, "FV match rate too low: {:.1}%", match_pct);
        drop(model);
    }

    #[test]
    fn test_real_germany_5_routes_and_benchmark() {
        let (model, tt, rt) = load_real_assets();
        let pairs = [
            ("München Hbf", "Hamburg Hbf"),
            ("Berlin Hbf", "Köln Hbf"),
            ("Freiburg (Breisgau) Hbf", "Berlin Hbf"),
            ("Frankfurt (Main) Hbf", "Stuttgart Hbf"),
            ("Hamburg Hbf", "München Hbf"),
        ];

        for (from_q, to_q) in pairs {
            let (orig_nodes, orig_lbl) = resolve_query_nodes(&tt, from_q).expect(from_q);
            let (dest_nodes, dest_lbl) = resolve_query_nodes(&tt, to_q).expect(to_q);
            let params = QueryParams {
                origin_idx: orig_nodes[0],
                dest_idx: dest_nodes[0],
                origin_nodes: orig_nodes,
                dest_nodes,
                origin_label: Some(orig_lbl.clone()),
                dest_label: Some(dest_lbl.clone()),
                max_transfers: 3,
                mode: TicketMode::Flex,
                deadline_min: None,
                risk_profile: RiskProfile::Balanced,
                theta: 0.025,
                miss_penalty_min: 10.0,
                walk_offset_min: 0,
                walk_pace: WalkPace::Normal,
                hub_walks: HashMap::new(),
                min_dep_min: 300,  // 05:00
                max_dep_min: 1380, // 23:00
            };
            let res = query_resilient_routes(&tt, &model, &rt, &params);
            println!(
                "{} -> {} | {:.1} ms | {} sub_trips | {} itins | best_tradeoff={:?} best_mean={:?} best_cvar90={:?}",
                orig_lbl,
                dest_lbl,
                res.query_ms,
                res.subgraph_trips,
                res.itineraries.len(),
                res.best_tradeoff_id,
                res.best_mean_id,
                res.best_cvar90_id
            );
            for it in &res.itineraries {
                assert!(it.metrics.cvar90_duration_min + 0.1 >= it.metrics.p90_duration_min);
                assert!(it.metrics.delta_vs_fastest_min >= 0.0);
                assert!((0.0..=1.0).contains(&it.metrics.prob_within_fastest_20m));
            }
            assert!(res.itineraries.iter().any(|it| it.metrics.is_pareto_optimal));
            assert!(res.itineraries.iter().any(|it| it.metrics.delta_vs_fastest_min == 0.0));
            if let Some(best) = res.itineraries.iter().find(|it| Some(&it.id) == res.best_tradeoff_id.as_ref()) {
                let leg_str: Vec<String> = best.legs.iter().map(|l| format!("{}({}:{}->{}:{})", l.route_short, l.from_name, l.dep_min, l.to_name, l.arr_min)).collect();
                println!(
                    "   best_tradeoff: dep={} sched={}m exp={}m (+{:.1}m) cvar90={}m within20m={:.1}% tr_ok={:.1}% pareto={} legs=[{}]",
                    best.dep_min,
                    best.scheduled_duration_min,
                    best.metrics.expected_duration_min,
                    best.metrics.delta_vs_fastest_min,
                    best.metrics.cvar90_duration_min,
                    best.metrics.prob_within_fastest_20m * 100.0,
                    best.metrics.prob_no_missed_transfer * 100.0,
                    best.metrics.is_pareto_optimal,
                    leg_str.join(" -> ")
                );
                assert!(!best.metrics.is_fsd_dominated, "best_tradeoff should not be FSD-dominated!");
            }
            assert!(!res.itineraries.is_empty(), "No routes found for {} -> {}", from_q, to_q);
            assert!(res.query_ms < 500.0, "Too slow ({:.1} ms) for {} -> {}", res.query_ms, from_q, to_q);
        }

        // Also test Deutschlandticket regional mode on Frankfurt -> Stuttgart
        let (ffm_nodes, ffm_lbl) = resolve_query_nodes(&tt, "Frankfurt (Main) Hbf").unwrap();
        let (stg_nodes, stg_lbl) = resolve_query_nodes(&tt, "Stuttgart Hbf").unwrap();
        let reg = query_resilient_routes(
            &tt,
            &model,
            &rt,
            &QueryParams {
                origin_idx: ffm_nodes[0],
                dest_idx: stg_nodes[0],
                origin_nodes: ffm_nodes,
                dest_nodes: stg_nodes,
                origin_label: Some(ffm_lbl),
                dest_label: Some(stg_lbl),
                max_transfers: 3,
                mode: TicketMode::Regional,
                deadline_min: None,
                risk_profile: RiskProfile::Balanced,
                theta: 0.025,
                miss_penalty_min: 10.0,
                walk_offset_min: 0,
                walk_pace: WalkPace::Normal,
                hub_walks: HashMap::new(),
                min_dep_min: 360,
                max_dep_min: 1320,
            },
        );
        assert!(!reg.itineraries.is_empty(), "No regional routes for Frankfurt -> Stuttgart");
        assert!(reg.itineraries.iter().all(|it| it.legs.iter().all(|l| !l.is_long_distance)));
    }

    #[test]
    fn test_entropic_risk_miss_penalty_sota_and_pareto_fsd() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        // Network A -> B -> C:
        // T1 departs A at 480 (08:00), stops at B at 540 (09:00, 50% on-time 0m, 50% +16m), continues direct to C at 628 (10:28, 0m delay).
        // T2 departs B at 550 (09:10), arrives C at 580 (09:40, 0m delay) — tight 10m buffer, caught iff T1 is on time!
        // T3 departs B at 600 (10:00), arrives C at 660 (11:00, 0m delay) — slow +50m fallback if T2 missed!
        //   Risky transfer at B: 50% arrive 580 (dur 100m), 50% arrive 660 (dur 180m) => E[arr]=620 (dur 140m), CVaR90=180m!
        //   Direct on T1 to C: 100% arrive 628 (dur 148m) => E[arr]=628 (8m slower mean), CVaR90=148m (32m better tail), 0% miss!
        // T4 slow padded direct departs A at 500 (08:20), arrives C at 710 (11:50, dur 210m, 0m delay) — strictly FSD-dominated!
        let make_station = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.05,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![
            make_station(0, "A", "Stop A"),
            make_station(1, "B", "Stop B"),
            make_station(2, "C", "Stop C"),
        ];
        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("A".to_string(), 0);
        gtfs_id_to_station.insert("B".to_string(), 1);
        gtfs_id_to_station.insert("C".to_string(), 2);

        let mut pmf_half = [0.0f32; NUM_BINS];
        pmf_half[0] = 0.5;
        pmf_half[7] = 0.5;
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;

        let t1 = Trip {
            idx: 0,
            internal_id: "fv:T1".to_string(),
            raw_trip_id: "T1".to_string(),
            feed: "fv",
            route_short: "ICE 1".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE1".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![480, 540, 628],
            dep_mins: vec![480, 542, 628],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![
                DelayDist { pmf: pmf_zero, p_cancel: 0.0 },
                DelayDist { pmf: pmf_half, p_cancel: 0.0 },
                DelayDist { pmf: pmf_zero, p_cancel: 0.0 },
            ],
        };
        let t2 = Trip {
            idx: 1,
            internal_id: "fv:T2".to_string(),
            raw_trip_id: "T2".to_string(),
            feed: "fv",
            route_short: "ICE 2".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE2".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![1, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![550, 580],
            dep_mins: vec![550, 580],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.0 }; 2],
        };
        let t3 = Trip {
            idx: 2,
            internal_id: "rv:T3".to_string(),
            raw_trip_id: "T3".to_string(),
            feed: "rv",
            route_short: "RE 3".to_string(),
            train_cat: "RE".to_string(),
            line_clean: "RE3".to_string(),
            is_long_distance: false,
            service_day_offset: 0,
            stop_indices: vec![1, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![600, 660],
            dep_mins: vec![600, 660],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.0 }; 2],
        };
        let t4 = Trip {
            idx: 3,
            internal_id: "rv:T4".to_string(),
            raw_trip_id: "T4".to_string(),
            feed: "rv",
            route_short: "RE 4".to_string(),
            train_cat: "RE".to_string(),
            line_clean: "RE4".to_string(),
            is_long_distance: false,
            service_day_offset: 0,
            stop_indices: vec![0, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![500, 710],
            dep_mins: vec![500, 710],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.0 }; 2],
        };

        let mut connections = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 480, arr_min: 540, is_long_distance: true },
            Connection { trip_idx: 0, leg_seq: 1, from_stop: 1, to_stop: 2, dep_min: 542, arr_min: 628, is_long_distance: true },
            Connection { trip_idx: 3, leg_seq: 0, from_stop: 0, to_stop: 2, dep_min: 500, arr_min: 710, is_long_distance: false },
            Connection { trip_idx: 1, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 550, arr_min: 580, is_long_distance: true },
            Connection { trip_idx: 2, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 600, arr_min: 660, is_long_distance: false },
        ];
        connections.sort_by_key(|c| c.dep_min);

        let mut tt = DayTimetable {
            date_str: "2026-12-14".to_string(),
            is_weekend: false,
            stations,
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 3],
            gtfs_id_to_station,
            trips: vec![t1, t2, t3, t4],
            raw_trip_to_indices: HashMap::new(),
            connections,
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let base_params = QueryParams {
            risk_profile: RiskProfile::Mean,
            theta: 0.0,
            miss_penalty_min: 0.0,
            ..default_query_params(0, 2)
        };

        // 1) Risk-neutral (theta=0, miss_pen=0): Stage 2 picks the faster-mean 1-transfer T1->T2 (E=620 < 628)
        let r_fast = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &base_params);
        let d480_fast = r_fast.itineraries.iter().find(|it| it.dep_min == 480).expect("480");
        assert_eq!(d480_fast.transfers, 1, "Risk-neutral should take tight fast transfer T1->T2");
        assert!(d480_fast.metrics.cvar90_duration_min > 170.0, "CVaR90 should capture 180m tail");

        // Slow padded T4 (210m, 0% miss) is strictly FSD-dominated in duration by d480_fast (max ~180m),
        // while still on the 3D comfort frontier when only 50%-miss d480_fast exists.
        let d500 = r_fast.itineraries.iter().find(|it| it.dep_min == 500).expect("500");
        assert!(d500.metrics.is_fsd_dominated, "Slow padded route must be flagged FSD-dominated");
        assert!(d500.metrics.is_pareto_optimal, "Direct 0%-miss route remains on 3D frontier against 50%-miss route");
        assert!(d480_fast.metrics.is_pareto_optimal);
        assert!(d500.metrics.prob_within_fastest_20m < 0.05);

        // 2) Tail-averse Entropic Risk (theta=0.08, miss_pen=0): Stage 2 switches to direct T1 (0 transfers, arr 628)!
        let r_safe = query_resilient_routes(
            &tt,
            &model,
            &LiveOverlay::default(),
            &QueryParams { theta: 0.08, ..base_params.clone() },
        );
        let d480_safe = r_safe.itineraries.iter().find(|it| it.dep_min == 480).expect("480 safe");
        let d500_safe = r_safe.itineraries.iter().find(|it| it.dep_min == 500).expect("500 safe");
        assert_eq!(d480_safe.transfers, 0, "High theta must switch Stage 2 policy to direct T1");
        assert!(d480_safe.metrics.cvar90_duration_min < 155.0);
        assert!(d500_safe.metrics.is_fsd_dominated, "Slow direct T4 is FSD-dominated by faster direct T1");
        assert!(!d500_safe.metrics.is_pareto_optimal, "Slow direct T4 must not be Pareto-optimal against faster direct T1");

        // 3) High missed-transfer hassle penalty (theta=0, miss_pen=30): Stage 2 also switches to direct T1!
        let r_hassle = query_resilient_routes(
            &tt,
            &model,
            &LiveOverlay::default(),
            &QueryParams { miss_penalty_min: 30.0, ..base_params.clone() },
        );
        let d480_hassle = r_hassle.itineraries.iter().find(|it| it.dep_min == 480).expect("480 hassle");
        assert_eq!(d480_hassle.transfers, 0, "High miss_penalty must switch Stage 2 policy to direct T1");

        // 4) Exact Transit SOTA Deadline B=635 (10:35): direct T1 hits 100%, risky transfer hits 50% -> SOTA chooses direct T1!
        let r_sota_safe = query_resilient_routes(
            &tt,
            &model,
            &LiveOverlay::default(),
            &QueryParams { deadline_min: Some(635), ..base_params.clone() },
        );
        let d480_sota_safe = r_sota_safe.itineraries.iter().find(|it| it.dep_min == 480).expect("480 sota safe");
        assert_eq!(d480_sota_safe.transfers, 0, "SOTA for deadline 10:35 must choose 100%-hit direct T1");
        assert!(d480_sota_safe.metrics.prob_arrive_by_deadline.unwrap() > 0.99);

        // 5) Exact Transit SOTA Deadline B=600 (10:00): direct T1 hits 0%, risky transfer hits 50% -> SOTA chooses risky transfer!
        let r_sota_tight = query_resilient_routes(
            &tt,
            &model,
            &LiveOverlay::default(),
            &QueryParams { deadline_min: Some(600), ..base_params.clone() },
        );
        let d480_sota_tight = r_sota_tight.itineraries.iter().find(|it| it.dep_min == 480).expect("480 sota tight");
        assert_eq!(d480_sota_tight.transfers, 1, "SOTA for tight deadline 10:00 must gamble on 50%-hit transfer");
        let p_hit = d480_sota_tight.metrics.prob_arrive_by_deadline.unwrap();
        assert!((p_hit - 0.5).abs() < 0.08, "Expected ~50% deadline hit, got {}", p_hit);

        // 6) In SOTA Deadline Mode with feasible routes, 0%-hit routes must NOT be Pareto-optimal and must score worse than >0% routes
        let d500_sota_tight = r_sota_tight.itineraries.iter().find(|it| it.dep_min == 500).expect("500 sota tight");
        assert_eq!(d500_sota_tight.metrics.prob_arrive_by_deadline.unwrap(), 0.0);
        assert!(!d500_sota_tight.metrics.is_pareto_optimal, "0%-hit route must not be Pareto-optimal when feasible routes exist");
        assert!(d480_sota_tight.score < d500_sota_tight.score, "Feasible route must outrank 0%-hit route");

        // 7) Extreme (theta=0.12, miss_penalty=60) with non-zero p_cancel must NOT collapse stop_profiles to only the last train
        tt.trips[0].dists[0].p_cancel = 0.03;
        tt.trips[3].dists[0].p_cancel = 0.03;
        // Add a late-night direct T5 at 1380 -> 1528 so collapse would jump 08:00 -> 23:00 (+900m wait)
        let t5 = Trip {
            idx: 4,
            internal_id: "fv:T5".to_string(),
            raw_trip_id: "T5".to_string(),
            feed: "fv",
            route_short: "ICE 5".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE5".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![1380, 1528],
            dep_mins: vec![1380, 1528],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.03 }; 2],
        };
        tt.trips.push(t5);
        tt.connections.push(Connection {
            trip_idx: 4,
            leg_seq: 0,
            from_stop: 0,
            to_stop: 2,
            dep_min: 1380,
            arr_min: 1528,
            is_long_distance: true,
        });
        tt.connections.sort_by_key(|c| c.dep_min);
        let r_extreme = query_resilient_routes(
            &tt,
            &model,
            &LiveOverlay::default(),
            &QueryParams { theta: 0.12, miss_penalty_min: 60.0, ..base_params.clone() },
        );
        let d480_ext = r_extreme.itineraries.iter().find(|it| it.dep_min == 480).expect("480 extreme");
        let orig_fb = d480_ext.origin_cancel_fallbacks.first().expect("origin cancel fallback");
        assert_eq!(
            orig_fb.next_dep_min, 500,
            "Origin cancel fallback at high theta+miss_pen must pick 08:20 (+20m), NOT collapse to 23:00 (+900m)!"
        );
        assert!(d480_ext.metrics.entropic_score_min < 250.0, "entropic_score should not explode: {}", d480_ext.metrics.entropic_score_min);

        // 8) Sprint walk_offset=-3 reduces min_transfer_min and raises catch_prob on tight transfer
        let mut live0 = LiveOverlay::default();
        let _ = &mut live0;
        let r_norm = query_resilient_routes(&tt, &model, &live0, &base_params);
        let r_sprint = query_resilient_routes(
            &tt,
            &model,
            &live0,
            &QueryParams { walk_offset_min: -3, ..base_params.clone() },
        );
        let n480 = r_norm.itineraries.iter().find(|it| it.dep_min == 480).expect("480 norm");
        let s480 = r_sprint.itineraries.iter().find(|it| it.dep_min == 480).expect("480 sprint");
        assert_eq!(n480.transfer_nodes[0].min_transfer_min, 5);
        assert_eq!(s480.transfer_nodes[0].min_transfer_min, 2);
        assert!(
            s480.transfer_nodes[0].catch_prob > n480.transfer_nodes[0].catch_prob + 0.05
                || s480.metrics.expected_duration_min <= n480.metrics.expected_duration_min,
            "Sprint walk should improve tight transfer odds or mean duration"
        );

        // 9) Joint fallback probabilities + no_missed_transfer must sum to <= 1.02 (never >100%)
        let jp_sum: f64 = n480.origin_cancel_fallbacks.iter().map(|f| f.joint_prob).sum::<f64>()
            + n480.transfer_nodes.iter().flat_map(|t| t.fallbacks.iter().map(|f| f.joint_prob)).sum::<f64>();
        assert!(
            n480.metrics.prob_no_missed_transfer + jp_sum <= 1.02,
            "Joint prob budget exceeded 100%: ok={} + fb={}",
            n480.metrics.prob_no_missed_transfer,
            jp_sum
        );

        // 10) Delay PMFs, arrival peaks, and per-fallback catch likelihoods must be populated and normalized
        assert_eq!(n480.legs[0].arr_delay_pmf.len(), 15);
        let pmf_sum: f32 = n480.legs[0].arr_delay_pmf.iter().sum();
        assert!((pmf_sum - 1.0).abs() < 0.02, "leg0 pmf sum {}", pmf_sum);
        assert!(!n480.metrics.arrival_peaks.is_empty());
        let peak_sum: f64 = n480.metrics.arrival_peaks.iter().map(|p| p.prob).sum();
        assert!((peak_sum - 1.0).abs() < 0.03, "arrival_peaks sum {}", peak_sum);
        for tn in &n480.transfer_nodes {
            assert!(tn.max_catch_delay_min >= 0);
            for fb in &tn.fallbacks {
                assert!(fb.max_trigger_delay_min >= fb.min_trigger_delay_min);
                assert!(fb.catch_prob >= 0.0 && fb.catch_prob <= 1.0);
            }
        }
    }

    #[test]
    fn test_gtfs_rt_child_stop_mapping_separate_arr_dep_and_horizon() {
        use crate::montecarlo::credited_live_dep_delay;
        use crate::realtime::{FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor, TripUpdate};
        use prost::Message;

        let (model, tt, rt) = load_real_assets();

        // 1. Real GTFS timetable must map child/platform stop_ids to parent stations (strictly more keys than stations)
        assert!(
            tt.gtfs_id_to_station.len() > tt.stations.len(),
            "Expected child stop_id mappings in gtfs_id_to_station ({} vs {} stations)",
            tt.gtfs_id_to_station.len(),
            tt.stations.len()
        );
        // And real GTFS-RT decoded entries should actually populate stop-specific arrival/departure delays
        let trips_with_stop_delays = rt
            .by_trip_idx
            .values()
            .filter(|v| !v.stop_arr_delays.is_empty() || !v.stop_dep_delays.is_empty())
            .count();
        assert!(
            trips_with_stop_delays > 1000,
            "Expected >1000 trips with stop-specific GTFS-RT delays via child stop_id mapping, got {}",
            trips_with_stop_delays
        );

        // 2. Exact Gaussian CDF integration in residual_around_observed
        let d16 = model.residual_around_observed(16, 3.0, 0.01);
        let sum16: f32 = d16.pmf.iter().sum();
        assert!((sum16 - 1.0).abs() < 1e-4, "Gaussian CDF PMF sum={}", sum16);
        let mean16 = model.mean_delay(&d16);
        assert!((mean16 - 16.0).abs() < 0.8, "Expected mean ~16.0, got {:.2}", mean16);
        let d0 = model.residual_around_observed(0, 2.0, 0.01);
        assert!(d0.pmf[0] > 0.55, "Left tail <=0.5m should pile into bin 0, got {}", d0.pmf[0]);

        // 3. Realistic outgoing live departure credit (door-closing haircut)
        assert_eq!(credited_live_dep_delay(0), 0.0);
        assert_eq!(credited_live_dep_delay(1), 0.0);
        assert!(credited_live_dep_delay(10) > 6.0 && credited_live_dep_delay(10) < 9.0);

        // 4. Synthetic GTFS-RT decode: separate arr/dep, no max_stop_delay smearing, live on-time preserved
        let make_station = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.2,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut gtfs_map = HashMap::new();
        gtfs_map.insert("P0".to_string(), 0);
        gtfs_map.insert("P0_plat1".to_string(), 0);
        gtfs_map.insert("P1".to_string(), 1);
        gtfs_map.insert("P1_plat2".to_string(), 1);
        gtfs_map.insert("P2".to_string(), 2);
        gtfs_map.insert("P2_plat3".to_string(), 2);

        let mut raw_trip_to_indices = HashMap::new();
        raw_trip_to_indices.insert("ICE42".to_string(), vec![0]);

        let base_delayed = model.residual_around_observed(10, 6.0, 0.02);
        let trip = Trip {
            idx: 0,
            internal_id: "fv:ICE42".to_string(),
            raw_trip_id: "ICE42".to_string(),
            feed: "fv",
            route_short: "ICE 42".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE42".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1, 2],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![600, 660, 720],
            dep_mins: vec![600, 666, 720],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![base_delayed.clone(); 3],
        };
        let today = crate::realtime::berlin_today();
        let now_ts = chrono::Utc::now().timestamp() as u64;
        let synth_tt = DayTimetable {
            date_str: today.format("%Y-%m-%d").to_string(),
            is_weekend: false,
            stations: vec![
                make_station(0, "P0", "Origin"),
                make_station(1, "P1", "MidHub"),
                make_station(2, "P2", "Dest"),
            ],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 3],
            gtfs_id_to_station: gtfs_map,
            trips: vec![trip],
            raw_trip_to_indices,
            connections: vec![],
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };

        // Stop 0: dep +16m (child stop_id), Stop 1: arr +8m / dep +3m, Stop 2: arr 0m (explicit on-time!)
        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".to_string(),
                incrementality: None,
                timestamp: Some(now_ts),
            },
            entity: vec![FeedEntity {
                id: "e1".to_string(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("ICE42".to_string()),
                        start_time: None,
                        start_date: None,
                        schedule_relationship: None,
                        route_id: None,
                    },
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: None,
                            departure: Some(StopTimeEvent { delay: Some(16 * 60), time: None, uncertainty: None }),
                            stop_id: Some("P0_plat1".to_string()),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(2),
                            arrival: Some(StopTimeEvent { delay: Some(8 * 60), time: None, uncertainty: None }),
                            departure: Some(StopTimeEvent { delay: Some(3 * 60), time: None, uncertainty: None }),
                            stop_id: Some("P1_plat2".to_string()),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(3),
                            arrival: Some(StopTimeEvent { delay: Some(0), time: None, uncertainty: None }),
                            departure: None,
                            stop_id: Some("P2_plat3".to_string()),
                            schedule_relationship: None,
                        },
                    ],
                    timestamp: None,
                    delay: None,
                }),
            }],
        };
        let bytes = feed.encode_to_vec();
        let ov = LiveOverlay::decode_gtfs_rt_bytes(&bytes, &synth_tt, "test").expect("decode");
        assert_eq!(ov.date_str, synth_tt.date_str);
        assert_eq!(ov.stop_dep_delay_at(&synth_tt, 0, 0), Some(16));
        assert_eq!(ov.stop_arr_delay_at(&synth_tt, 0, 1), Some(8));
        assert_eq!(ov.stop_dep_delay_at(&synth_tt, 0, 1), Some(3));
        // Must NOT smear +16m onto Stop 2 where explicit 0m arrival was reported!
        assert_eq!(ov.stop_arr_delay_at(&synth_tt, 0, 2), Some(0));
        let (_, live_d2, _) = ov.effective_dist(&model, &synth_tt, 0, 2, &base_delayed);
        assert_eq!(live_d2, Some(0));

        // 4b. Future-day start_date entity for the same trip_id must NOT overwrite today's status
        let tomorrow_yyyymmdd = (today + chrono::Duration::days(1)).format("%Y%m%d").to_string();
        let mut feed_with_future = feed.clone();
        feed_with_future.entity.push(FeedEntity {
            id: "e_future".to_string(),
            is_deleted: None,
            trip_update: Some(TripUpdate {
                trip: TripDescriptor {
                    trip_id: Some("ICE42".to_string()),
                    start_time: None,
                    start_date: Some(tomorrow_yyyymmdd),
                    schedule_relationship: None,
                    route_id: None,
                },
                stop_time_update: vec![StopTimeUpdate {
                    stop_sequence: Some(2),
                    arrival: Some(StopTimeEvent { delay: Some(99 * 60), time: None, uncertainty: None }),
                    departure: None,
                    stop_id: Some("P1_plat2".to_string()),
                    schedule_relationship: None,
                }],
                timestamp: None,
                delay: None,
            }),
        });
        let ov_f = LiveOverlay::decode_gtfs_rt_bytes(&feed_with_future.encode_to_vec(), &synth_tt, "test").expect("decode");
        assert_eq!(
            ov_f.stop_arr_delay_at(&synth_tt, 0, 1),
            Some(8),
            "Tomorrow's GTFS-RT entity must not overwrite today's +8m stop arrival delay"
        );

        // 5. Horizon-aware uncertainty: near-stop (+16m in 5m) must have smaller spread than far-stop (+16m in 150m)
        let mut synth_tt_h = synth_tt;
        use chrono::Timelike;
        let now_local = crate::realtime::berlin_now();
        let now_m = (now_local.hour() * 60 + now_local.minute()) as i32;
        synth_tt_h.trips[0].arr_mins = vec![now_m + 5, now_m + 5, now_m + 150];
        let mut ov_h = ov;
        ov_h.by_trip_idx.get_mut(&0).unwrap().stop_arr_delays.insert(1, 16);
        ov_h.by_trip_idx.get_mut(&0).unwrap().stop_arr_delays.insert(2, 16);
        let (d_near, _, _) = ov_h.effective_dist(&model, &synth_tt_h, 0, 1, &base_delayed);
        let (d_far, _, _) = ov_h.effective_dist(&model, &synth_tt_h, 0, 2, &base_delayed);
        assert!(
            d_near.pmf[7] > d_far.pmf[7],
            "Near-stop +16m should concentrate more mass in bin 7 (14-18m) than 150m-ahead +16m ({:.3} vs {:.3})",
            d_near.pmf[7],
            d_far.pmf[7]
        );
    }

    #[test]
    fn test_mc_catch_coherence_and_arrival_density() {
        let (model, tt, rt) = load_real_assets();
        let (orig_nodes, orig_lbl) = resolve_query_nodes(&tt, "Schifferstadt").expect("Schifferstadt");
        let (dest_nodes, dest_lbl) = resolve_query_nodes(&tt, "Bondorf (b Herrenberg)").expect("Bondorf");
        let res = query_resilient_routes(
            &tt,
            &model,
            &rt,
            &QueryParams {
                origin_idx: orig_nodes[0],
                dest_idx: dest_nodes[0],
                origin_nodes: orig_nodes,
                dest_nodes: dest_nodes,
                origin_label: Some(orig_lbl),
                dest_label: Some(dest_lbl),
                max_transfers: 4,
                mode: TicketMode::Flex,
                deadline_min: None,
                risk_profile: RiskProfile::Balanced,
                theta: 0.025,
                miss_penalty_min: 10.0,
                walk_offset_min: 0,
                walk_pace: WalkPace::Normal,
                hub_walks: HashMap::new(),
                min_dep_min: 360,
                max_dep_min: 1320,
            },
        );
        assert!(!res.itineraries.is_empty(), "No routes Schifferstadt -> Bondorf");
        for it in &res.itineraries {
            // Invariant: Plan A probability <= every transfer hub's conditional catch_prob
            for tn in &it.transfer_nodes {
                assert!(
                    it.metrics.prob_no_missed_transfer <= tn.catch_prob + 0.002,
                    "Incoherent catch_prob on {}: Plan A={} > {} catch={}",
                    it.id,
                    it.metrics.prob_no_missed_transfer,
                    tn.station_name,
                    tn.catch_prob
                );
            }
            // ArrivalDensity must be populated, step_min == 2, and sum + tail_prob ~= 1.0
            let ad = &it.metrics.arrival_density;
            assert_eq!(ad.step_min, 2);
            assert!(!ad.bins.is_empty());
            let earliest_fb_arr = it
                .transfer_nodes
                .iter()
                .flat_map(|tn| tn.fallbacks.iter())
                .chain(it.origin_cancel_fallbacks.iter())
                .filter_map(|fb| fb.fallback_legs.last().map(|fl| fl.arr_min))
                .min()
                .unwrap_or(it.scheduled_arr_min);
            let min_allowed_start = it.scheduled_arr_min.min(earliest_fb_arr) - 2;
            assert!(
                ad.start_min >= it.dep_min,
                "ArrivalDensity start_min {} precedes dep_min {} on {}",
                ad.start_min,
                it.dep_min,
                it.id
            );
            if ad.start_min < min_allowed_start {
                // Only valid when at least one hub truncated fallbacks (`tn.fallbacks.truncate(3)`)
                // and a rare dropped fallback arrived earlier than Plan A / top-3 fallbacks.
                let early_mass_pm: u32 = ad
                    .bins
                    .iter()
                    .enumerate()
                    .take_while(|(k, _)| ad.start_min + ((*k as i32) + 1) * ad.step_min <= min_allowed_start)
                    .map(|(_, &c)| c as u32)
                    .sum();
                let trunc_cap_pm: u32 = it
                    .transfer_nodes
                    .iter()
                    .filter(|tn| tn.fallbacks.len() >= 3)
                    .map(|tn| {
                        let min_kept = tn
                            .fallbacks
                            .iter()
                            .map(|f| f.joint_prob)
                            .fold(f64::INFINITY, f64::min);
                        ((min_kept.max(0.0) * 1000.0).ceil() as u32).max(2)
                    })
                    .sum();
                let kept_fb_prob: f64 = it
                    .transfer_nodes
                    .iter()
                    .flat_map(|tn| tn.fallbacks.iter())
                    .chain(it.origin_cancel_fallbacks.iter())
                    .map(|fb| fb.joint_prob)
                    .sum();
                let unkept_miss_pm = ((1.0 - it.metrics.prob_no_missed_transfer - kept_fb_prob).max(0.0)
                    * 1000.0)
                    .ceil() as u32;
                let max_early_pm = if trunc_cap_pm > 0 {
                    trunc_cap_pm.min(unkept_miss_pm + 5)
                } else {
                    0
                };
                assert!(
                    trunc_cap_pm > 0 && early_mass_pm <= max_early_pm,
                    "ArrivalDensity start_min {} precedes {} with {}‰ early mass > max {}‰ (trunc_cap={}‰, unkept_miss={}‰, sched={}, earliest_fb={}) on {}",
                    ad.start_min,
                    min_allowed_start,
                    early_mass_pm,
                    max_early_pm,
                    trunc_cap_pm,
                    unkept_miss_pm,
                    it.scheduled_arr_min,
                    earliest_fb_arr,
                    it.id
                );
            }
            let total_mass = (ad.bins.iter().map(|&x| x as f64).sum::<f64>() / 1000.0) + ad.tail_prob;
            assert!(
                (total_mass - 1.0).abs() < 0.01,
                "ArrivalDensity mass {} != 1.0 on {}",
                total_mass,
                it.id
            );
            // ArrivalPeak bounds must bracket arr_min
            for pk in &it.metrics.arrival_peaks {
                assert!(
                    pk.min_arr_min <= pk.arr_min && pk.arr_min <= pk.max_arr_min,
                    "ArrivalPeak bounds invalid on {}: {} <= {} <= {}",
                    it.id,
                    pk.min_arr_min,
                    pk.arr_min,
                    pk.max_arr_min
                );
            }
        }
    }

    #[test]
    fn test_stuttgart_oben_tief_bellman_counterexample() {
        // Proves why Option 3 (distinct sub-hub nodes + alight_profiles) preserves exact Bellman optimality
        // where a unified single hub node fails:
        //   - Node 0: Origin A
        //   - Node 1: Stuttgart Hbf (main/oben), same-zone=7m
        //   - Node 2: Stuttgart Hbf (tief), same-zone=3m, footpath 1 <-> 2 = 12m (floor=7m)
        //   - Node 3: Destination D
        //
        //   Train T_surf: A (08:00) -> Stuttgart oben (09:00), 0m delay
        //   Train T_tief_in: A (08:05) -> Stuttgart tief (09:00), 0m delay
        //   Onward from Stuttgart:
        //     - S1 from tief at 09:08 -> D at 09:30 (only catchable from tief: 09:00+3<=09:08; NOT from oben: 09:00+12=09:12>09:08!)
        //     - RE1 from oben at 09:10 -> D at 09:50 (catchable from oben: 09:00+7<=09:10)
        //     - S2 from tief at 09:15 -> D at 09:37 (catchable from oben: 09:00+12=09:12<=09:15, beats RE1!)
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let mk = |idx: u32, id: &str, name: &str, hub_id: u32, hub_name: &str, zone: Option<&str>, sk: Option<&str>, min_tr: i32, fl: i32| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: sk.map(|s| s.to_string()),
            hub_id,
            hub_name: hub_name.to_string(),
            zone_label: zone.map(|z| z.to_string()),
            lat: 48.784,
            lon: 9.182,
            daily_departures: 100,
            min_transfer_min: min_tr,
            floor_transfer_min: fl,
            rho: 0.05,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![
            mk(0, "A", "Origin A", 0, "Origin A", None, None, 4, 2),
            mk(1, "STG_MAIN", "Stuttgart Hbf", 1, "Stuttgart Hbf", None, Some("stuttgart hbf"), 7, 4),
            mk(2, "STG_TIEF", "Stuttgart Hbf (tief)", 1, "Stuttgart Hbf", Some("tief"), Some("stuttgart hbf"), 3, 2),
            mk(3, "D", "Dest D", 2, "Dest D", None, None, 4, 2),
            mk(4, "B", "Origin B", 3, "Origin B", None, None, 4, 2),
        ];
        let hubs = vec![
            Hub { id: 0, primary_gtfs_id: "A".into(), name: "Origin A".into(), norm_name: "origin a".into(), station_key: None, member_stations: vec![0], daily_departures: 100, avg_added_delay: 0.0, avg_delay: 0.0 },
            Hub { id: 1, primary_gtfs_id: "STG_MAIN".into(), name: "Stuttgart Hbf".into(), norm_name: "stuttgart hbf".into(), station_key: Some("stuttgart hbf".into()), member_stations: vec![1, 2], daily_departures: 200, avg_added_delay: 0.0, avg_delay: 0.0 },
            Hub { id: 2, primary_gtfs_id: "D".into(), name: "Dest D".into(), norm_name: "dest d".into(), station_key: None, member_stations: vec![3], daily_departures: 100, avg_added_delay: 0.0, avg_delay: 0.0 },
            Hub { id: 3, primary_gtfs_id: "B".into(), name: "Origin B".into(), norm_name: "origin b".into(), station_key: None, member_stations: vec![4], daily_departures: 100, avg_added_delay: 0.0, avg_delay: 0.0 },
        ];
        let mut gtfs_id_to_station = HashMap::new();
        for s in &stations {
            gtfs_id_to_station.insert(s.gtfs_id.clone(), s.idx);
        }
        let footpaths = vec![
            vec![],
            vec![Footpath { to_stop: 2, walk_min: 12, floor_min: 7, is_curated: true, note: Some("S21".into()), from_label: None, to_label: None, hub_label: None }],
            vec![Footpath { to_stop: 1, walk_min: 12, floor_min: 7, is_curated: true, note: Some("S21".into()), from_label: None, to_label: None, hub_label: None }],
            vec![],
            vec![],
        ];
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let zdist = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let mk_trip = |idx: u32, id: &str, rs: &str, u: u32, v: u32, dep: i32, arr: i32| Trip {
            idx,
            internal_id: id.to_string(),
            raw_trip_id: id.to_string(),
            feed: "rv",
            route_short: rs.to_string(),
            train_cat: "S".to_string(),
            line_clean: rs.to_string(),
            is_long_distance: false,
            service_day_offset: 0,
            stop_indices: vec![u, v],
            stop_coords: vec![(48.784, 9.182), (48.784, 9.182)],
            stop_child_ids: Vec::new(),
            arr_mins: vec![dep, arr],
            dep_mins: vec![dep, arr],
            next_corridor_dep_gap_mins: Vec::new(),
            dists: vec![zdist.clone(), zdist.clone()],
        };
        let trips = vec![
            mk_trip(0, "rv:T_surf", "RE 10", 0, 1, 480, 540),    // Origin A 08:00 -> 09:00 oben
            mk_trip(1, "rv:T_tief_in", "S 10", 4, 2, 485, 540),  // Origin B 08:05 -> 09:00 tief
            mk_trip(2, "rv:S1", "S 1", 2, 3, 548, 570),          // 09:08 tief -> 09:30 D
            mk_trip(3, "rv:RE1", "RE 1", 1, 3, 550, 590),        // 09:10 oben -> 09:50 D
            mk_trip(4, "rv:S2", "S 2", 2, 3, 555, 577),          // 09:15 tief -> 09:37 D
        ];
        let mut connections: Vec<Connection> = trips
            .iter()
            .map(|t| Connection {
                trip_idx: t.idx,
                leg_seq: 0,
                from_stop: t.stop_indices[0],
                to_stop: t.stop_indices[1],
                dep_min: t.dep_mins[0],
                arr_min: t.arr_mins[1],
                is_long_distance: false,
            })
            .collect();
        connections.sort_by_key(|c| c.dep_min);

        let mut tt = DayTimetable {
            date_str: "2026-12-14".to_string(),
            is_weekend: false,
            stations,
            hubs,
            footpaths,
            gtfs_id_to_station,
            trips,
            raw_trip_to_indices: HashMap::new(),
            connections,
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        // 1) From Origin B arriving Stuttgart (tief) at 09:00: catches S1 at 09:08 (same-level 3m walk) -> arrives 09:30!
        let res_b = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &default_query_params(4, 3));
        let from_tief = res_b.itineraries.iter().find(|it| it.dep_min == 485).expect("08:05 dep via tief");
        assert_eq!(from_tief.legs[1].trip_id, "rv:S1");
        assert_eq!(from_tief.transfer_nodes[0].min_transfer_min, 3);
        assert!(!from_tief.transfer_nodes[0].is_cross_zone);

        // 2) From Origin A arriving Stuttgart (oben) at 09:00: CANNOT catch 09:08 S1 (12m walk!),
        //    must instead catch cross-level S2 (09:15, 12m walk) -> arrives 09:37 (beating RE1 at 09:50)!
        let params_a = default_query_params(0, 3);
        let surf_only = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &params_a);
        let from_surf = surf_only.itineraries.iter().find(|it| it.dep_min == 480).expect("08:00 dep via oben");
        assert_eq!(from_surf.legs[1].trip_id, "rv:S2", "Surface arrival at 09:00 cannot catch 09:08 S1 with 12m walk; must pick 09:15 S2");
        assert_eq!(from_surf.transfer_nodes[0].min_transfer_min, 12);
        assert!(from_surf.transfer_nodes[0].is_cross_zone);
        assert_eq!(from_surf.transfer_nodes[0].override_key, "stuttgart_hbf:main~tief");

        // 3) Apply user per-hub override `stuttgart_hbf:main~tief=7`: 09:00 + 7 <= 09:08 -> surface arrival CAN now catch S1!
        let mut custom_walks = HashMap::new();
        custom_walks.insert("stuttgart_hbf:main~tief".to_string(), 7);
        let surf_override = query_resilient_routes(
            &tt,
            &model,
            &LiveOverlay::default(),
            &QueryParams { hub_walks: custom_walks, ..params_a },
        );
        let from_surf_fast = surf_override.itineraries.iter().find(|it| it.dep_min == 480).expect("08:00 override");
        assert_eq!(from_surf_fast.legs[1].trip_id, "rv:S1", "With 7m user override, surface arrival catches 09:08 S1");
        assert_eq!(from_surf_fast.transfer_nodes[0].min_transfer_min, 7);
        assert!(from_surf_fast.transfer_nodes[0].is_user_override);
        assert_eq!(from_surf_fast.transfer_nodes[0].default_walk_min, 12);

        // 4) Earlier-departing same-zone fallback when a cross-zone train is missed:
        //    Add RE2 on oben at 09:14 -> 09:42 (same-zone walk=7m => latest_arr=09:07),
        //    while Plan A is S2 on tief at 09:15 -> 09:37 (cross-zone walk=12m => latest_arr=09:03).
        //    Make T_surf arrive 09:00 with 50% on-time (0m -> catches S2 at 09:15) and 50% +5m (bin 4 -> misses S2 at 09:03, MUST catch RE2 at 09:14 even though 09:14 < 09:15!).
        let mut pmf_split = [0.0f32; NUM_BINS];
        pmf_split[0] = 0.5;
        pmf_split[4] = 0.5; // bin 4 center ~5m => actual_arr ~09:05
        tt.trips[0].dists[1] = DelayDist { pmf: pmf_split, p_cancel: 0.0 };
        tt.trips.push(mk_trip(5, "rv:RE2", "RE 2", 1, 3, 554, 582)); // 09:14 oben -> 09:42 D
        tt.connections.push(Connection {
            trip_idx: 5,
            leg_seq: 0,
            from_stop: 1,
            to_stop: 3,
            dep_min: 554,
            arr_min: 582,
            is_long_distance: false,
        });
        tt.connections.sort_by_key(|c| c.dep_min);
        tt.build_static_adjacencies();
        let res_fb = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &default_query_params(0, 3));
        let it_fb = res_fb.itineraries.iter().find(|it| it.dep_min == 480).expect("08:00 split delay");
        assert_eq!(it_fb.legs[1].trip_id, "rv:S2");
        assert!(
            it_fb.transfer_nodes[0].fallbacks.iter().any(|fb| fb.next_trip_id == "rv:RE2" && fb.joint_prob > 0.35),
            "Missing cross-zone S2 (09:15, 12m walk) must fall back to earlier-departing same-zone RE2 (09:14, 7m walk), got {:?}",
            it_fb.transfer_nodes[0].fallbacks
        );

        // 5) Origin cancellation on split hub considers footpath sibling sub-hub (even for single-zone origin!):
        //    Departing Stuttgart Hbf (oben) on RE2 (09:14 -> 09:42) with p_cancel=0.5,
        //    while S3_TIEF departs Stuttgart Hbf (tief) at 09:30 -> 09:52 (walk 12m: 09:14+12=09:26 <= 09:30)
        //    and no later oben train exists!
        tt.trips[5].dists[0].p_cancel = 0.5;
        tt.trips.push(mk_trip(6, "rv:S3_TIEF", "S 3", 2, 3, 570, 592)); // 09:30 tief -> 09:52 D
        tt.connections.push(Connection {
            trip_idx: 6,
            leg_seq: 0,
            from_stop: 2,
            to_stop: 3,
            dep_min: 570,
            arr_min: 592,
            is_long_distance: false,
        });
        tt.connections.sort_by_key(|c| c.dep_min);
        tt.build_static_adjacencies();
        let res_oc = query_resilient_routes(
            &tt,
            &model,
            &LiveOverlay::default(),
            &QueryParams {
                origin_idx: 1,
                dest_idx: 3,
                origin_nodes: vec![1],
                dest_nodes: vec![3],
                ..default_query_params(1, 3)
            },
        );
        let re2_it = res_oc.itineraries.iter().find(|it| it.legs[0].trip_id == "rv:RE2").expect("RE2 from oben");
        assert_eq!(
            re2_it.origin_cancel_fallbacks.first().map(|f| f.next_trip_id.as_str()),
            Some("rv:S3_TIEF"),
            "Origin cancellation at Stuttgart (oben) must discover footpath sibling fallback S3_TIEF from (tief)"
        );
    }

    #[test]
    fn test_real_hub_splits_curated_walks_zero_self_loops_and_sbahn_discovery() {
        let (model, tt, rt) = load_real_assets();

        // 1. Zero self-loop legs across entire 600k+ connection graph
        let self_loops = tt.connections.iter().filter(|c| c.from_stop == c.to_stop).count();
        assert_eq!(self_loops, 0, "Timetable must contain zero self-loop connections");

        // 2. Deduplicated hub autocomplete: searching "Stuttgart Hbf" returns single hub with 2 sub-hubs
        let stg_hits = search_hubs(&tt.hubs, "Stuttgart Hbf", 5);
        assert_eq!(stg_hits[0].name, "Stuttgart Hbf");
        assert!(stg_hits[0].sub_hub_count >= 2, "Stuttgart Hbf must aggregate surface + tief sub-hubs");
        let dup_stg = stg_hits.iter().filter(|h| h.name == "Stuttgart Hbf").count();
        assert_eq!(dup_stg, 1, "Autocomplete must deduplicate split hubs");

        // 3. Curated hub splits & footpath durations
        let find_fp = |hub_q: &str, zone_a: Option<&str>, zone_b: Option<&str>| -> i32 {
            let (nodes, _) = resolve_query_nodes(&tt, hub_q).expect(hub_q);
            let a = nodes.iter().copied().find(|&i| tt.stations[i as usize].zone_label.as_deref() == zone_a).expect("zone_a");
            let b = nodes.iter().copied().find(|&i| tt.stations[i as usize].zone_label.as_deref() == zone_b).expect("zone_b");
            tt.find_footpath(a, b).expect("footpath").walk_min
        };
        assert_eq!(find_fp("Stuttgart Hbf", None, Some("tief")), 12);
        assert_eq!(find_fp("Frankfurt (Main) Hbf", None, Some("tief")), 10);
        assert_eq!(find_fp("Berlin Hbf", Some("oben"), Some("tief")), 9);
        assert_eq!(find_fp("Leipzig Hbf", None, Some("tief")), 9);
        assert_eq!(find_fp("Hamburg Hbf", None, Some("S-Bahn")), 12);
        assert_eq!(find_fp("München Hbf", Some("Gl.27-36"), Some("Gl.5-10")), 14);
        assert_eq!(find_fp("München Hbf", None, Some("tief")), 10);
        assert_eq!(find_fp("Köln Messe/Deutz", None, Some("Gl.11-12")), 8);
        assert_eq!(find_fp("Karlsruhe Hbf", None, Some("Albtalbahnhof")), 9);

        // Pattern C: Frankfurt Flughafen Fernbf <-> Regionalbf cross-key twin footpath = 10m with clean labels
        let (fra_fern, _) = resolve_query_nodes(&tt, "Frankfurt (Main) Flughafen Fernbahnhof").expect("FRA Fernbf");
        let (fra_reg, _) = resolve_query_nodes(&tt, "Frankfurt (Main) Flughafen Regionalbahnhof").expect("FRA Regionalbf");
        let fra_fp = tt.find_footpath(fra_fern[0], fra_reg[0]).expect("FRA Fernbf <-> Regionalbf footpath");
        assert_eq!(fra_fp.walk_min, 10);
        assert_eq!(fra_fp.hub_label.as_deref(), Some("Frankfurt Flughafen"));
        assert_eq!(fra_fp.from_label.as_deref(), Some("Fernbf"));
        assert_eq!(fra_fp.to_label.as_deref(), Some("Regionalbf"));

        // Regression: Karlsruhe Hbf autocomplete must NOT duplicate nearby street tram stops as "Karlsruhe Hbf"
        let ka_hits = search_hubs(&tt.hubs, "Karlsruhe Hbf", 10);
        let ka_dup = ka_hits.iter().filter(|h| h.name == "Karlsruhe Hbf").count();
        assert_eq!(ka_dup, 1, "Karlsruhe Hbf must appear once in autocomplete, got {:?}", ka_hits);
        assert!(
            tt.stations.iter().any(|s| s.gtfs_id == "ax61" && s.name.contains("Augartenstraße")),
            "Karlsruhe Augartenstraße must retain its own name rather than being renamed Karlsruhe Hbf"
        );
        assert!(
            tt.stations.iter().any(|s| s.gtfs_id == "49de" && s.name.contains("Zoo")),
            "D-Zoo S must retain its own name rather than being renamed Düsseldorf Wehrhahn"
        );

        // Regression: Unparenthesized explicit zone queries must resolve cleanly
        let (muc_wing, muc_wing_lbl) = resolve_query_nodes(&tt, "München Hbf Gl.27-36").expect("München Hbf Gl.27-36");
        assert_eq!(muc_wing.len(), 1);
        assert!(muc_wing_lbl.contains("Gl.27-36"));
        let (kmd_wing, kmd_wing_lbl) = resolve_query_nodes(&tt, "Köln Messe/Deutz Gl.11-12").expect("Köln Messe/Deutz Gl.11-12");
        assert_eq!(kmd_wing.len(), 1);
        assert!(kmd_wing_lbl.contains("Gl.11-12"));

        // Regression: Cross-key twin destination query must NEVER produce a bounce loop away from dest and back
        let (koeln_nodes, koeln_lbl) = resolve_query_nodes(&tt, "Köln Hbf").unwrap();
        let fra_reg_res = query_resilient_routes(
            &tt,
            &model,
            &rt,
            &QueryParams {
                origin_idx: koeln_nodes[0],
                dest_idx: fra_reg[0],
                origin_nodes: koeln_nodes.clone(),
                dest_nodes: fra_reg.clone(),
                origin_label: Some(koeln_lbl.clone()),
                dest_label: Some("Frankfurt (Main) Flughafen Regionalbahnhof".into()),
                max_transfers: 3,
                mode: TicketMode::Flex,
                deadline_min: None,
                risk_profile: RiskProfile::Balanced,
                theta: 0.025,
                miss_penalty_min: 10.0,
                walk_offset_min: 0,
                walk_pace: WalkPace::Normal,
                hub_walks: HashMap::new(),
                min_dep_min: 480,
                max_dep_min: 720,
            },
        );
        for it in &fra_reg_res.itineraries {
            for lg in &it.legs {
                assert_ne!(
                    lg.from_name, "Frankfurt (Main) Flughafen Regionalbahnhof",
                    "Itinerary {} must not depart from destination Regionalbf and loop back!",
                    it.id
                );
            }
        }

        // Regression: Köln Hbf -> Mainz Hbf via FRA twin emits clean hub_name + Fernbf -> Regionalbf zone labels
        let (mainz_nodes, mainz_lbl) = resolve_query_nodes(&tt, "Mainz Hbf").unwrap();
        let km_res = query_resilient_routes(
            &tt,
            &model,
            &rt,
            &QueryParams {
                origin_idx: koeln_nodes[0],
                dest_idx: mainz_nodes[0],
                origin_nodes: koeln_nodes,
                dest_nodes: mainz_nodes,
                origin_label: Some(koeln_lbl),
                dest_label: Some(mainz_lbl),
                max_transfers: 2,
                mode: TicketMode::Flex,
                deadline_min: None,
                risk_profile: RiskProfile::Balanced,
                theta: 0.025,
                miss_penalty_min: 10.0,
                walk_offset_min: 0,
                walk_pace: WalkPace::Normal,
                hub_walks: HashMap::new(),
                min_dep_min: 480,
                max_dep_min: 720,
            },
        );
        let fra_tn = km_res
            .itineraries
            .iter()
            .flat_map(|it| it.transfer_nodes.iter())
            .find(|tn| tn.override_key.contains("flughafen"))
            .expect("Köln -> Mainz should include a Frankfurt Flughafen Fernbf->Regionalbf transfer");
        assert_eq!(fra_tn.hub_name, "Frankfurt Flughafen");
        assert_eq!(fra_tn.from_zone.as_deref(), Some("Fernbf"));
        assert_eq!(fra_tn.to_zone.as_deref(), Some("Regionalbf"));
        assert_eq!(fra_tn.min_transfer_min, 10);

        // Functional-token guard: Bremen Hauptbahnhof (e0u5) and Bremen Hbf (arwx) MUST still merge!
        assert_eq!(
            tt.gtfs_id_to_station.get("e0u5"),
            tt.gtfs_id_to_station.get("arwx"),
            "Bremen Hauptbahnhof & Bremen Hbf centroid-jitter duplicates must still merge"
        );
        // Leipzig Hbf (1inw) and Leipzig FlixTrain (8090) MUST merge, while Leipzig (tief) (auws) stays distinct!
        assert_eq!(tt.gtfs_id_to_station.get("1inw"), tt.gtfs_id_to_station.get("8090"));
        assert_ne!(tt.gtfs_id_to_station.get("1inw"), tt.gtfs_id_to_station.get("auws"));

        // 4. Multi-node S-Bahn discovery: "Stuttgart Hbf" -> "Stuttgart-Vaihingen" finds direct 0-transfer S-Bahn from (tief)!
        let (stg_nodes, stg_lbl) = resolve_query_nodes(&tt, "Stuttgart Hbf").expect("Stuttgart Hbf");
        let (vaih_nodes, vaih_lbl) = resolve_query_nodes(&tt, "Stuttgart-Vaihingen").expect("Stuttgart-Vaihingen");
        let s_res = query_resilient_routes(
            &tt,
            &model,
            &rt,
            &QueryParams {
                origin_idx: stg_nodes[0],
                dest_idx: vaih_nodes[0],
                origin_nodes: stg_nodes,
                dest_nodes: vaih_nodes,
                origin_label: Some(stg_lbl),
                dest_label: Some(vaih_lbl),
                max_transfers: 1,
                mode: TicketMode::Regional,
                deadline_min: None,
                risk_profile: RiskProfile::Balanced,
                theta: 0.025,
                miss_penalty_min: 10.0,
                walk_offset_min: 0,
                walk_pace: WalkPace::Normal,
                hub_walks: HashMap::new(),
                min_dep_min: 480,
                max_dep_min: 600,
            },
        );
        assert!(
            s_res.itineraries.iter().any(|it| it.transfers == 0 && it.legs[0].train_cat == "S"),
            "Multi-node Stuttgart Hbf query must discover direct 0-transfer S-Bahn departures from Stuttgart Hbf (tief)"
        );

        // 5. <300ms 24h query latency benchmark with precomputed Stage 1 adjacency + alight_profiles
        for (fq, tq) in [("München Hbf", "Hamburg Hbf"), ("Frankfurt (Main) Hbf", "Stuttgart Hbf"), ("Berlin Hbf", "Köln Hbf")] {
            let (on, ol) = resolve_query_nodes(&tt, fq).unwrap();
            let (dn, dl) = resolve_query_nodes(&tt, tq).unwrap();
            let r = query_resilient_routes(
                &tt,
                &model,
                &rt,
                &QueryParams {
                    origin_idx: on[0],
                    dest_idx: dn[0],
                    origin_nodes: on,
                    dest_nodes: dn,
                    origin_label: Some(ol),
                    dest_label: Some(dl),
                    max_transfers: 3,
                    mode: TicketMode::Flex,
                    deadline_min: None,
                    risk_profile: RiskProfile::Balanced,
                    theta: 0.025,
                    miss_penalty_min: 10.0,
                    walk_offset_min: 0,
                    walk_pace: WalkPace::Normal,
                    hub_walks: HashMap::new(),
                    min_dep_min: 300,
                    max_dep_min: 1380,
                },
            );
            println!("Latency check {} -> {}: {:.1} ms ({} itins)", fq, tq, r.query_ms, r.itineraries.len());
            assert!(r.query_ms < 300.0, "24h query {} -> {} exceeded 300ms: {:.1} ms", fq, tq, r.query_ms);
        }
    }

    #[test]
    fn test_gtfs_rt_hub_id_fallback_on_split_hubs() {
        use crate::realtime::{FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor, TripUpdate};
        use prost::Message;

        let (_, tt, _) = load_real_assets();
        // Find a real trip stopping at Berlin Hbf (tief) (`38uy::tief`)
        let tief_idx = *tt.gtfs_id_to_station.get("38uy::tief").expect("Berlin Hbf (tief)");
        let (trip, stop_pos) = tt
            .trips
            .iter()
            .filter(|t| t.service_day_offset == 0)
            .find_map(|t| t.stop_indices.iter().position(|&s| s == tief_idx).map(|p| (t, p)))
            .expect("trip stopping at Berlin Hbf (tief)");

        // Construct GTFS-RT update reporting +14m delay against PARENT stop_id "38uy" (not child stop_id!)
        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".to_string(),
                incrementality: None,
                timestamp: Some(chrono::Utc::now().timestamp() as u64),
            },
            entity: vec![FeedEntity {
                id: "hub-fb-test".to_string(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some(trip.raw_trip_id.clone()),
                        start_time: None,
                        start_date: None,
                        schedule_relationship: None,
                        route_id: None,
                    },
                    stop_time_update: vec![StopTimeUpdate {
                        stop_sequence: Some((stop_pos + 1) as u32),
                        arrival: Some(StopTimeEvent { delay: Some(14 * 60), time: None, uncertainty: None }),
                        departure: Some(StopTimeEvent { delay: Some(12 * 60), time: None, uncertainty: None }),
                        stop_id: Some("38uy".to_string()),
                        schedule_relationship: None,
                    }],
                    timestamp: None,
                    delay: None,
                }),
            }],
        };

        let ov = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt, "hub-test").expect("decode");
        assert_eq!(
            ov.stop_arr_delay_at(&tt, trip.idx, stop_pos),
            Some(14),
            "Parent stop_id GTFS-RT update on split hub must resolve for Berlin Hbf (tief) via hub_id fallback"
        );
        assert_eq!(ov.stop_dep_delay_at(&tt, trip.idx, stop_pos), Some(12));
    }

    #[test]
    fn test_triangular_walk_platform_refinement_and_wartezeitregelung_separation() {
        use crate::montecarlo::walk_triangular_params;

        // 1. Right-skewed asymmetric triangular bounds, physical floor clamp, and pace/override spread narrowing
        let (n_min, n_mode, n_max) = walk_triangular_params(12, 7, false, WalkPace::Normal, false, (0.0, 0.0), (0.0, 0.0));
        assert!(n_min >= 7.0 && n_min < n_mode && n_mode < n_max);
        assert!((n_max - n_mode) > (n_mode - n_min), "Normal walk must be right-skewed");

        let (f_min, _f_mode, f_max) = walk_triangular_params(8, 7, false, WalkPace::Fast, false, (0.0, 0.0), (0.0, 0.0));
        assert!(f_min >= 7.0, "Fast pace must clamp at physical sprint floor");
        assert!((f_max - f_min) < (n_max - n_min), "Fast/Experienced pace must narrow walk spread");

        let (u_min, u_mode, u_max) = walk_triangular_params(7, 7, true, WalkPace::Normal, false, (0.0, 0.0), (0.0, 0.0));
        assert!((u_mode - 7.0).abs() < 1e-6);
        assert!((u_max - u_min) < (n_max - n_min), "User-calibrated override must tighten walk spread");

        // 2. Stage 3 platform-coordinate refinement delta_plat in [-1.5, +2.5] for same-hall transfers
        // Adjacent platforms (~25m apart) vs opposite ends (~230m apart)
        let (_, near_mode, _) = walk_triangular_params(9, 5, false, WalkPace::Normal, true, (50.1065, 8.6617), (50.1067, 8.6619));
        let (_, far_mode, _) = walk_triangular_params(9, 5, false, WalkPace::Normal, true, (50.1048, 8.6610), (50.1070, 8.6615));
        assert!(near_mode < 9.0 && near_mode >= 7.5, "Adjacent platforms should apply negative delta_plat: {near_mode}");
        assert!(far_mode > 9.0 && far_mode <= 11.5, "Opposite-end platforms should apply positive delta_plat: {far_mode}");

        // 3. Explicit Wartezeitregelung separation test:
        //    Incoming train arrives 09:00 (+6m delay = 09:06). Outgoing departs 09:15 (9m gap).
        //    Official MUZ = 12m (Stuttgart main->tief): train_deficit = 09:06 + 12 - 09:15 = +3m (mostly NOT held).
        //    - Under Normal (12m walk): actual_arr(09:06) + walk(~12m) = 09:18 > 09:15 -> ~0% catch!
        //    - Under custom user override (7m walk): dispatcher STILL uses w_official=12m (does NOT magically hold more),
        //      yet physical door gate 09:06 + walk(~7m) = 09:13 <= 09:15 -> >90% catch!
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let synth_model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mk_s = |idx: u32, id: &str, name: &str, hid: u32, hname: &str, zone: Option<&str>, sk: Option<&str>, w: i32, f: i32| Station {
            idx, gtfs_id: id.into(), name: name.into(), raw_name: name.into(), norm_name: norm_station(name),
            station_key: sk.map(String::from), hub_id: hid, hub_name: hname.into(), zone_label: zone.map(String::from),
            lat: 48.784, lon: 9.182, daily_departures: 100, min_transfer_min: w, floor_transfer_min: f,
            rho: 0.05, avg_added_delay: 0.0, avg_delay: 0.0, p_gt5: 0.0, cancel_rate: 0.0,
        };
        let mut pmf_d6 = [0.0f32; NUM_BINS];
        pmf_d6[4] = 1.0; // bin 4 = 4..6m (center ~5.4m)
        let mut pmf_z = [0.0f32; NUM_BINS];
        pmf_z[0] = 1.0;
        let dz = DelayDist { pmf: pmf_z, p_cancel: 0.0 };
        let d6 = DelayDist { pmf: pmf_d6, p_cancel: 0.0 };
        let stns = vec![
            mk_s(0, "O", "Orig", 0, "Orig", None, None, 4, 2),
            mk_s(1, "SM", "Stuttgart Hbf", 1, "Stuttgart Hbf", None, Some("stuttgart hbf"), 7, 4),
            mk_s(2, "ST", "Stuttgart Hbf (tief)", 1, "Stuttgart Hbf", Some("tief"), Some("stuttgart hbf"), 3, 2),
            mk_s(3, "Z", "Dest", 2, "Dest", None, None, 4, 2),
        ];
        let mut gmap = HashMap::new();
        for s in &stns { gmap.insert(s.gtfs_id.clone(), s.idx); }
        let mk_t = |idx: u32, id: &str, u: u32, v: u32, dep: i32, arr: i32, dist_v: DelayDist| Trip {
            idx, internal_id: id.into(), raw_trip_id: id.into(), feed: "rv", route_short: id.into(),
            train_cat: "RE".into(), line_clean: id.into(), is_long_distance: false, service_day_offset: 0,
            stop_indices: vec![u, v], stop_coords: vec![(48.784, 9.182); 2], stop_child_ids: vec![], arr_mins: vec![dep, arr], dep_mins: vec![dep, arr], next_corridor_dep_gap_mins: vec![],
            dists: vec![dz.clone(), dist_v],
        };
        let trps = vec![
            mk_t(0, "rv:IN", 0, 1, 480, 540, d6),      // 08:00 -> 09:00 (+4..6m delay => ~09:05)
            mk_t(1, "rv:OUT1", 2, 3, 555, 580, dz.clone()), // 09:15 (15m sched buf; 09:05 + 12m > 09:15, 09:05 + 7m <= 09:15!)
            mk_t(2, "rv:OUT2", 2, 3, 585, 610, dz.clone()), // 09:45 fallback
        ];
        let conns: Vec<Connection> = trps.iter().map(|t| Connection {
            trip_idx: t.idx, leg_seq: 0, from_stop: t.stop_indices[0], to_stop: t.stop_indices[1],
            dep_min: t.dep_mins[0], arr_min: t.arr_mins[1], is_long_distance: false,
        }).collect();
        let mut stt = DayTimetable {
            date_str: "2026-12-14".into(), is_weekend: false, stations: stns,
            hubs: vec![
                Hub { id: 0, primary_gtfs_id: "O".into(), name: "Orig".into(), norm_name: "orig".into(), station_key: None, member_stations: vec![0], daily_departures: 10, avg_added_delay: 0.0, avg_delay: 0.0 },
                Hub { id: 1, primary_gtfs_id: "SM".into(), name: "Stuttgart Hbf".into(), norm_name: "stuttgart hbf".into(), station_key: Some("stuttgart hbf".into()), member_stations: vec![1, 2], daily_departures: 20, avg_added_delay: 0.0, avg_delay: 0.0 },
                Hub { id: 2, primary_gtfs_id: "Z".into(), name: "Dest".into(), norm_name: "dest".into(), station_key: None, member_stations: vec![3], daily_departures: 10, avg_added_delay: 0.0, avg_delay: 0.0 },
            ],
            footpaths: vec![
                vec![],
                vec![Footpath { to_stop: 2, walk_min: 12, floor_min: 7, is_curated: true, note: None, from_label: None, to_label: None, hub_label: None }],
                vec![Footpath { to_stop: 1, walk_min: 12, floor_min: 7, is_curated: true, note: None, from_label: None, to_label: None, hub_label: None }],
                vec![],
            ],
            gtfs_id_to_station: gmap, trips: trps, raw_trip_to_indices: HashMap::new(), connections: conns,
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        stt.build_static_adjacencies();
        let res_w_norm = query_resilient_routes(&stt, &synth_model, &LiveOverlay::default(), &default_query_params(0, 3));
        let mut ov_7 = HashMap::new();
        ov_7.insert("stuttgart_hbf:main~tief".to_string(), 7);
        let res_w_ov7 = query_resilient_routes(
            &stt,
            &synth_model,
            &LiveOverlay::default(),
            &QueryParams { hub_walks: ov_7, ..default_query_params(0, 3) },
        );
        let c_norm = res_w_norm.itineraries[0].transfer_nodes[0].catch_prob;
        let c_ov7 = res_w_ov7.itineraries[0].transfer_nodes[0].catch_prob;
        assert!(
            c_norm < 0.25 && c_ov7 > 0.90,
            "Separated door gate: Normal 12m should rarely catch ({c_norm}) while 7m override reliably catches ({c_ov7})"
        );

        // 4. Real route WalkPace::Fast vs Normal vs Relaxed5 + hub_walks override
        let (model, tt, rt) = load_real_assets();
        let (on, ol) = resolve_query_nodes(&tt, "Frankfurt (Main) Hbf").unwrap();
        let (dn, dl) = resolve_query_nodes(&tt, "Stuttgart-Vaihingen").unwrap();
        let run_q = |pace: WalkPace, overrides: HashMap<String, i32>| {
            query_resilient_routes(
                &tt,
                &model,
                &rt,
                &QueryParams {
                    origin_idx: on[0],
                    dest_idx: dn[0],
                    origin_nodes: on.clone(),
                    dest_nodes: dn.clone(),
                    origin_label: Some(ol.clone()),
                    dest_label: Some(dl.clone()),
                    max_transfers: 2,
                    mode: TicketMode::Flex,
                    deadline_min: None,
                    risk_profile: RiskProfile::Balanced,
                    theta: 0.025,
                    miss_penalty_min: 10.0,
                    walk_offset_min: 0,
                    walk_pace: pace,
                    hub_walks: overrides,
                    min_dep_min: 540,
                    max_dep_min: 720,
                },
            )
        };
        let r_norm = run_q(WalkPace::Normal, HashMap::new());
        let r_fast = run_q(WalkPace::Fast, HashMap::new());
        let r_rel5 = run_q(WalkPace::Relaxed5, HashMap::new());
        assert!(!r_norm.itineraries.is_empty());
        assert!(!r_fast.itineraries.is_empty());
        assert!(!r_rel5.itineraries.is_empty());

        // Check a Stuttgart main->tief transfer if present in itineraries
        let find_stg_cross = |res: &crate::meat::QueryResult| -> Option<i32> {
            res.itineraries
                .iter()
                .flat_map(|it| it.transfer_nodes.iter())
                .find(|tn| tn.override_key == "stuttgart_hbf:main~tief")
                .map(|tn| tn.min_transfer_min)
        };
        if let (Some(w_n), Some(w_f), Some(w_r)) = (find_stg_cross(&r_norm), find_stg_cross(&r_fast), find_stg_cross(&r_rel5)) {
            assert_eq!(w_n, 12);
            assert_eq!(w_f, 8); // round(12 * 0.70) = 8 >= floor 7
            assert_eq!(w_r, 17); // 12 + 5
        }
    }

    #[test]
    fn test_berlin_timezone_helpers() {
        use crate::realtime::{berlin_now, berlin_today, utc_ts_to_berlin};
        use chrono::{TimeZone, Timelike, Utc};

        let now = berlin_now();
        let today = berlin_today();
        assert_eq!(now.date_naive(), today);
        assert_eq!(now.timezone(), chrono_tz::Europe::Berlin);

        // Verify deterministic Europe/Berlin conversion regardless of host OS TZ:
        // 2026-12-15 23:30:00 UTC is already 2026-12-16 00:30:00 CET (+01:00) in Berlin!
        let winter_utc = Utc.with_ymd_and_hms(2026, 12, 15, 23, 30, 0).unwrap();
        let winter_berlin = utc_ts_to_berlin(winter_utc.timestamp()).unwrap();
        assert_eq!(winter_berlin.date_naive(), NaiveDate::from_ymd_opt(2026, 12, 16).unwrap());
        assert_eq!(winter_berlin.hour(), 0);
        assert_eq!(winter_berlin.minute(), 30);

        // 2026-07-15 22:30:00 UTC is already 2026-07-16 00:30:00 CEST (+02:00) in Berlin!
        let summer_utc = Utc.with_ymd_and_hms(2026, 7, 15, 22, 30, 0).unwrap();
        let summer_berlin = utc_ts_to_berlin(summer_utc.timestamp()).unwrap();
        assert_eq!(summer_berlin.date_naive(), NaiveDate::from_ymd_opt(2026, 7, 16).unwrap());
        assert_eq!(summer_berlin.hour(), 0);
        assert_eq!(summer_berlin.minute(), 30);
    }

    #[test]
    fn test_parse_sim_overrides_and_validation() {
        use crate::realtime::{parse_sim_overrides, SimOverride};

        assert_eq!(parse_sim_overrides(None).unwrap(), vec![]);
        assert_eq!(parse_sim_overrides(Some("  ")).unwrap(), vec![]);

        let parsed = parse_sim_overrides(Some("rv:hkrb:15, fv:yxqh+1:cancel , rv:110z6:0")).unwrap();
        assert_eq!(
            parsed,
            vec![
                SimOverride { trip_id: "rv:hkrb".into(), delay_min: 15, canceled: false },
                SimOverride { trip_id: "fv:yxqh+1".into(), delay_min: 0, canceled: true },
                SimOverride { trip_id: "rv:110z6".into(), delay_min: 0, canceled: false },
            ]
        );

        assert!(parse_sim_overrides(Some("bad_entry_without_colon")).is_err());
        assert!(parse_sim_overrides(Some(":15")).is_err());
        assert!(parse_sim_overrides(Some("rv:hkrb:-5")).is_err());
        assert!(parse_sim_overrides(Some("rv:hkrb:abc")).is_err());
        assert!(parse_sim_overrides(Some("rv:hkrb:9999")).is_err());
    }

    #[test]
    fn test_gtfs_calendar_bounds_validation() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let feeds = StaticFeeds::load_from_dir(&root.join("data/raw")).expect("load feeds");
        let min_d = feeds.min_date.expect("min_date");
        let max_d = feeds.max_date.expect("max_date");
        assert!(min_d <= max_d);
        assert!(feeds.validate_date(min_d).is_ok());
        assert!(feeds.validate_date(max_d).is_ok());
        assert!(feeds.validate_date(min_d - chrono::Duration::days(1)).is_err());
        assert!(feeds.validate_date(max_d + chrono::Duration::days(1)).is_err());
    }

    #[test]
    fn test_delayed_earlier_ice_plan_a_fallback_and_sim_override() {
        use crate::realtime::parse_sim_overrides;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_st = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 49.0 + 0.1 * (idx as f64),
            lon: 8.5,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 3,
            rho: 0.10,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![
            make_st(0, "O", "Origin"),
            make_st(1, "M", "Hub M"),
            make_st(2, "S", "Hub S"),
            make_st(3, "D", "Dest"),
        ];
        let mut gmap = HashMap::new();
        gmap.insert("O".to_string(), 0);
        gmap.insert("M".to_string(), 1);
        gmap.insert("S".to_string(), 2);
        gmap.insert("D".to_string(), 3);

        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let mut pmf_half_16 = [0.0f32; NUM_BINS];
        pmf_half_16[0] = 0.5;
        pmf_half_16[7] = 0.5; // +16m on 50% of runs

        let mk_trip = |idx: u32, id: &str, cat: &str, ld: bool, stops: Vec<u32>, arrs: Vec<i32>, deps: Vec<i32>, d_last: DelayDist| Trip {
            idx,
            internal_id: id.to_string(),
            raw_trip_id: id.to_string(),
            feed: if ld { "fv" } else { "rv" },
            route_short: cat.to_string(),
            train_cat: if ld { "ICE" } else { "RE" }.to_string(),
            line_clean: cat.to_string(),
            is_long_distance: ld,
            service_day_offset: 0,
            stop_coords: vec![(49.0, 8.5); stops.len()],
            stop_child_ids: Vec::new(),
            dists: vec![DelayDist { pmf: pmf_zero, p_cancel: 0.0 }, d_last],
            stop_indices: stops,
            arr_mins: arrs,
            dep_mins: deps,
            next_corridor_dep_gap_mins: Vec::new(),
        };

        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };
        let trips = vec![
            // 0: Feeder O -> M (arr 600)
            mk_trip(0, "rv:R1", "RE 1", false, vec![0, 1], vec![560, 600], vec![560, 600], dz.clone()),
            // 1: Earlier ICE M(601) -> S(640) -- scheduled 4m BEFORE R1 ready(605), uncatchable unless delayed
            mk_trip(1, "fv:ICE_EARLY", "ICE 10", true, vec![1, 2], vec![601, 640], vec![601, 640], dz.clone()),
            // 2: Later scheduled ICE M(660) -> S(700)
            mk_trip(2, "fv:ICE_LATE", "ICE 20", true, vec![1, 2], vec![660, 700], vec![660, 700], dz.clone()),
            // 3: 3rd leg RE from S(672) -> D(697) (caught from delayed ICE_EARLY arriving ~665)
            mk_trip(3, "rv:RE_S_EARLY", "RE 11", false, vec![2, 3], vec![672, 697], vec![672, 697], dz.clone()),
            // 4: 3rd leg RE from S(710) -> D(735) (caught from ICE_LATE or fallback)
            mk_trip(4, "rv:RE_S_LATE", "RE 12", false, vec![2, 3], vec![710, 735], vec![710, 735], dz),
        ];

        let mut raw_map: HashMap<String, Vec<u32>> = HashMap::new();
        let mut conns = Vec::new();
        for t in &trips {
            raw_map.insert(t.raw_trip_id.clone(), vec![t.idx]);
            conns.push(Connection {
                trip_idx: t.idx,
                leg_seq: 0,
                from_stop: t.stop_indices[0],
                to_stop: t.stop_indices[1],
                dep_min: t.dep_mins[0],
                arr_min: t.arr_mins[1],
                is_long_distance: t.is_long_distance,
            });
        }
        conns.sort_by_key(|c| c.dep_min);

        let mut tt = DayTimetable {
            date_str: "2026-12-14".into(),
            is_weekend: false,
            stations,
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 4],
            gtfs_id_to_station: gmap,
            trips,
            raw_trip_to_indices: raw_map,
            connections: conns,
            static_fwd_all: vec![],
            static_bwd_all: vec![],
            static_fwd_reg: vec![],
            static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let params = QueryParams { max_transfers: 2, ..default_query_params(0, 3) };

        // Baseline: ICE_EARLY (601) is missed at 605, so Plan A uses ICE_LATE (660 -> S 700 -> D 735)
        let res_base = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &params);
        assert_eq!(res_base.itineraries.len(), 1);
        assert_eq!(res_base.itineraries[0].legs[1].trip_id, "fv:ICE_LATE");
        assert!(!res_base.itineraries[0].has_delayed_earlier_catch);

        // Apply stateless SimOverride delaying fv:ICE_EARLY by +25m (eff dep ~625, arr S ~665 -> catches RE_S_EARLY 672 -> D 697)
        let overrides = parse_sim_overrides(Some("fv:ICE_EARLY:25")).expect("parse sim");
        let mut live_sim = LiveOverlay::default();
        assert_eq!(live_sim.apply_sim_overrides(&tt, &overrides), 1);
        let res_sim = query_resilient_routes(&tt, &model, &live_sim, &params);
        let it_catch = res_sim.itineraries.first().expect("sim itin");
        assert!(it_catch.has_delayed_earlier_catch, "Plan A must flag delayed earlier catch");
        assert_eq!(it_catch.legs.len(), 3, "3-leg chain O->M->S->D expected");
        assert_eq!(it_catch.legs[1].trip_id, "fv:ICE_EARLY");
        assert!(it_catch.legs[1].is_delayed_earlier_catch);
        assert_eq!(it_catch.legs[1].live_dep_delay_min, Some(25));
        assert!(it_catch.effective_arr_min < 735, "Must beat ICE_LATE arrival 735, got {}", it_catch.effective_arr_min);
        assert!(
            it_catch.transfer_nodes[0].fallbacks.iter().any(|fb| fb.next_trip_id == "fv:ICE_LATE"),
            "ICE_LATE should serve as fallback for delayed-earlier ICE_EARLY"
        );

        // Verify stateless isolation: re-running with empty LiveOverlay still returns baseline ICE_LATE
        let res_clean = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &params);
        assert_eq!(res_clean.itineraries[0].legs[1].trip_id, "fv:ICE_LATE");
        assert!(!res_clean.itineraries[0].has_delayed_earlier_catch);

        // Part B: Delayed earlier ICE as a missed-transfer FALLBACK when Plan A (ICE_PLANA at 607) is missed
        tt.trips[0].dists[1] = DelayDist { pmf: pmf_half_16, p_cancel: 0.0 }; // 50% +16m on R1
        let ice_plana = mk_trip(5, "fv:ICE_PLANA", "ICE 15", true, vec![1, 2], vec![607, 646], vec![607, 646], DelayDist { pmf: pmf_zero, p_cancel: 0.0 });
        let re_s_fast = mk_trip(6, "rv:RE_S_FAST", "RE 9", false, vec![2, 3], vec![652, 677], vec![652, 677], DelayDist { pmf: pmf_zero, p_cancel: 0.0 });
        tt.raw_trip_to_indices.insert(ice_plana.raw_trip_id.clone(), vec![5]);
        tt.raw_trip_to_indices.insert(re_s_fast.raw_trip_id.clone(), vec![6]);
        tt.trips.push(ice_plana);
        tt.trips.push(re_s_fast);
        tt.connections.push(Connection { trip_idx: 5, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 607, arr_min: 646, is_long_distance: true });
        tt.connections.push(Connection { trip_idx: 6, leg_seq: 0, from_stop: 2, to_stop: 3, dep_min: 652, arr_min: 677, is_long_distance: false });
        tt.connections.sort_by_key(|c| c.dep_min);
        tt.build_static_adjacencies();

        let mut live_fb = LiveOverlay::default();
        let ov_fb = parse_sim_overrides(Some("fv:ICE_EARLY:25")).unwrap();
        live_fb.apply_sim_overrides(&tt, &ov_fb);
        let res_fb = query_resilient_routes(&tt, &model, &live_fb, &params);
        let it_fb = res_fb.itineraries.first().expect("fallback itin");
        assert_eq!(it_fb.legs[1].trip_id, "fv:ICE_PLANA", "Plan A should take on-time ICE_PLANA at 607");
        assert!(
            it_fb.transfer_nodes[0]
                .fallbacks
                .iter()
                .any(|fb| fb.next_trip_id == "fv:ICE_EARLY" && fb.is_delayed_earlier_catch),
            "Delayed earlier ICE_EARLY (sched 601, sim +25m -> 626) must appear as missed-transfer fallback: {:?}",
            it_fb.transfer_nodes[0].fallbacks
        );
    }

    #[test]
    fn test_early_recovery_miss_falls_back_to_later_train() {
        use crate::realtime::parse_sim_overrides;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_st = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 49.0 + 0.1 * (idx as f64),
            lon: 8.5,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 3,
            rho: 0.10,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![make_st(0, "O", "Origin"), make_st(1, "M", "Hub M"), make_st(2, "D", "Dest")];
        let mut gmap = HashMap::new();
        gmap.insert("O".to_string(), 0);
        gmap.insert("M".to_string(), 1);
        gmap.insert("D".to_string(), 2);

        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        // Feeder R1 arrives M at 605 (ready at 610).
        // ICE_EARLY scheduled at 600, simulated +11m (mean ~10.0m, eff_dep ~609-610 with sigma_dep > 0).
        // Slight positive/negative margin causes early recovery to miss ICE_EARLY even when R1 is on time!
        for (arr_r1, label) in [(603, "slight positive margin (+2m)"), (606, "slight negative margin (-1m)")] {
            let trips = vec![
                Trip {
                    idx: 0,
                    internal_id: "rv:R1".into(),
                    raw_trip_id: "R1".into(),
                    feed: "rv",
                    route_short: "RE 1".into(),
                    train_cat: "RE".into(),
                    line_clean: "RE1".into(),
                    is_long_distance: false,
                    service_day_offset: 0,
                    stop_indices: vec![0, 1],
                    stop_coords: vec![(49.0, 8.5), (49.1, 8.5)],
                    stop_child_ids: Vec::new(),
                    arr_mins: vec![560, arr_r1],
                    dep_mins: vec![560, arr_r1],
                    next_corridor_dep_gap_mins: Vec::new(),
                    dists: vec![dz.clone(), dz.clone()],
                },
                Trip {
                    idx: 1,
                    internal_id: "fv:ICE_EARLY".into(),
                    raw_trip_id: "ICE_EARLY".into(),
                    feed: "fv",
                    route_short: "ICE 10".into(),
                    train_cat: "ICE".into(),
                    line_clean: "ICE10".into(),
                    is_long_distance: true,
                    service_day_offset: 0,
                    stop_indices: vec![1, 2],
                    stop_coords: vec![(49.1, 8.5), (49.2, 8.5)],
                    stop_child_ids: Vec::new(),
                    arr_mins: vec![600, 640],
                    dep_mins: vec![600, 640],
                    next_corridor_dep_gap_mins: Vec::new(),
                    dists: vec![dz.clone(), dz.clone()],
                },
                Trip {
                    idx: 2,
                    internal_id: "fv:ICE_LATE".into(),
                    raw_trip_id: "ICE_LATE".into(),
                    feed: "fv",
                    route_short: "ICE 20".into(),
                    train_cat: "ICE".into(),
                    line_clean: "ICE20".into(),
                    is_long_distance: true,
                    service_day_offset: 0,
                    stop_indices: vec![1, 2],
                    stop_coords: vec![(49.1, 8.5), (49.2, 8.5)],
                    stop_child_ids: Vec::new(),
                    arr_mins: vec![690, 730],
                    dep_mins: vec![690, 730],
                    next_corridor_dep_gap_mins: Vec::new(),
                    dists: vec![dz.clone(), dz.clone()],
                },
            ];
            let mut raw_map = HashMap::new();
            raw_map.insert("R1".into(), vec![0]);
            raw_map.insert("ICE_EARLY".into(), vec![1]);
            raw_map.insert("ICE_LATE".into(), vec![2]);
            let mut conns = vec![
                Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 560, arr_min: arr_r1, is_long_distance: false },
                Connection { trip_idx: 1, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 600, arr_min: 640, is_long_distance: true },
                Connection { trip_idx: 2, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 690, arr_min: 730, is_long_distance: true },
            ];
            conns.sort_by_key(|c| c.dep_min);
            let mut tt = DayTimetable {
                date_str: "2026-12-14".into(),
                is_weekend: false,
                stations: stations.clone(),
                hubs: Vec::new(),
                footpaths: vec![Vec::new(); 3],
                gtfs_id_to_station: gmap.clone(),
                trips,
                raw_trip_to_indices: raw_map,
                connections: conns,
                static_fwd_all: vec![],
                static_bwd_all: vec![],
                static_fwd_reg: vec![],
                static_bwd_reg: vec![],
                systemanschluss_cfg: Default::default(),
                hub_platforms_cfg: Default::default(),
                kopfbahnhof_keys: Default::default(),
            };
            tt.build_static_adjacencies();

            let mut live = LiveOverlay::default();
            let ov = parse_sim_overrides(Some("fv:ICE_EARLY:11")).unwrap();
            live.apply_sim_overrides(&tt, &ov);

            let params = QueryParams { miss_penalty_min: 5.0, ..default_query_params(0, 2) };
            let res = query_resilient_routes(&tt, &model, &live, &params);
            let it = res.itineraries.first().expect("itinerary");
            assert_eq!(it.legs[1].trip_id, "fv:ICE_EARLY", "Must attempt ICE_EARLY on {label}");
            let tn = &it.transfer_nodes[0];
            assert!(
                tn.recovery_miss_prob > 0.10,
                "Expected recovery_miss_prob > 0.10 on {label}, got {}",
                tn.recovery_miss_prob
            );
            let fb = tn
                .fallbacks
                .iter()
                .find(|f| f.next_trip_id == "fv:ICE_LATE")
                .expect("ICE_LATE fallback");
            assert!(fb.is_recovery_fallback, "ICE_LATE must be flagged is_recovery_fallback on {label}");
            assert_eq!(fb.min_trigger_delay_min, 0, "On-time feeder recovery miss should have min_trigger_delay_min == 0 on {label}");
            assert!(fb.joint_prob > 0.10, "Recovery fallback joint_prob > 0.10 expected on {label}, got {}", fb.joint_prob);
        }
    }

    #[test]
    fn test_gram_schmidt_copula_variance_correlation_and_dwell_recovery() {
        use crate::montecarlo::gram_schmidt_coupled_z_leg;
        use crate::realtime::parse_sim_overrides;
        use rand::{rngs::StdRng, Rng, SeedableRng};

        let sample_norm = |rng: &mut StdRng| -> f64 {
            let u1 = rng.gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.gen::<f64>();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };

        let n = 60_000usize;
        for (is_final_leg, rho_dest, rho_dep, a) in [
            (false, 0.25_f64, 0.125_f64, 0.75_f64),
            (false, 0.40_f64, 0.20_f64, 0.85_f64),
            (true, 0.25_f64, 0.125_f64, 0.75_f64),
            (true, 0.45_f64, 0.225_f64, 0.88_f64),
        ] {
            let mut rng = StdRng::seed_from_u64(42 + (is_final_leg as u64) * 100);
            let mut sum_l = 0.0;
            let mut sum_l2 = 0.0;
            let mut sum_d = 0.0;
            let mut sum_d2 = 0.0;
            let mut sum_ld = 0.0;

            for _ in 0..n {
                let z_net = sample_norm(&mut rng);
                let z_dep_hub = 0.35 * z_net + (1.0 - 0.1225_f64).sqrt() * sample_norm(&mut rng);
                let z_dep = rho_dep.sqrt() * z_dep_hub + (1.0 - rho_dep).sqrt() * sample_norm(&mut rng);
                let z_hub_coupled = if is_final_leg {
                    0.30 * z_net + 0.50 * z_dep_hub + (1.0 - 0.445_f64).sqrt() * sample_norm(&mut rng)
                } else {
                    0.35 * z_net + (1.0 - 0.1225_f64).sqrt() * sample_norm(&mut rng)
                };
                let eps = sample_norm(&mut rng);
                let z_leg = gram_schmidt_coupled_z_leg(z_hub_coupled, z_dep, rho_dest, rho_dep, a, is_final_leg, eps);

                sum_l += z_leg;
                sum_l2 += z_leg * z_leg;
                sum_d += z_dep;
                sum_d2 += z_dep * z_dep;
                sum_ld += z_leg * z_dep;
            }
            let nf = n as f64;
            let mean_l = sum_l / nf;
            let var_l = (sum_l2 / nf) - mean_l * mean_l;
            let mean_d = sum_d / nf;
            let var_d = (sum_d2 / nf) - mean_d * mean_d;
            let cov = (sum_ld / nf) - mean_l * mean_d;
            let corr = cov / (var_l.sqrt() * var_d.sqrt());
            assert!(mean_l.abs() < 0.02, "Mean {mean_l} != 0 (final={is_final_leg})");
            assert!((var_l - 1.0).abs() < 0.02, "Var {var_l} != 1 (final={is_final_leg}, a={a})");
            assert!(
                (corr - a).abs() < 0.02,
                "Corr(z_leg, z_dep) = {corr} != {a} (final={is_final_leg})"
            );
        }

        // End-to-end zero-teleportation & recoverable intermediate dwell check
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let make_st = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.into(),
            name: name.into(),
            raw_name: name.into(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.into(),
            zone_label: None,
            lat: 49.0 + 0.1 * (idx as f64),
            lon: 8.5,
            daily_departures: 100,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho: 0.15,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };
        let run_dwell_test = |dwell_min: i32| -> f64 {
            let stations = vec![make_st(0, "O", "Orig"), make_st(1, "M", "Mid"), make_st(2, "S", "Pass"), make_st(3, "D", "Dest")];
            let mut gmap = HashMap::new();
            gmap.insert("O".into(), 0);
            gmap.insert("M".into(), 1);
            gmap.insert("S".into(), 2);
            gmap.insert("D".into(), 3);
            let trips = vec![
                Trip {
                    idx: 0, internal_id: "rv:R1".into(), raw_trip_id: "R1".into(), feed: "rv",
                    route_short: "RE 1".into(), train_cat: "RE".into(), line_clean: "RE1".into(),
                    is_long_distance: false, service_day_offset: 0,
                    stop_indices: vec![0, 1], stop_coords: vec![(49.0, 8.5); 2], stop_child_ids: vec![],
                    arr_mins: vec![560, 600], dep_mins: vec![560, 600], next_corridor_dep_gap_mins: vec![],
                    dists: vec![dz.clone(), dz.clone()],
                },
                Trip {
                    idx: 1, internal_id: "fv:ICE_DWELL".into(), raw_trip_id: "ICE_DWELL".into(), feed: "fv",
                    route_short: "ICE 9".into(), train_cat: "ICE".into(), line_clean: "ICE9".into(),
                    is_long_distance: true, service_day_offset: 0,
                    stop_indices: vec![1, 2, 3], stop_coords: vec![(49.1, 8.5); 3], stop_child_ids: vec![],
                    arr_mins: vec![595, 625, 655 + dwell_min],
                    dep_mins: vec![595, 625 + dwell_min, 655 + dwell_min],
                    next_corridor_dep_gap_mins: vec![],
                    dists: vec![dz.clone(), dz.clone(), dz.clone()],
                },
            ];
            let mut raw_map = HashMap::new();
            raw_map.insert("R1".into(), vec![0]);
            raw_map.insert("ICE_DWELL".into(), vec![1]);
            let conns = vec![
                Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 560, arr_min: 600, is_long_distance: false },
                Connection { trip_idx: 1, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 595, arr_min: 625, is_long_distance: true },
                Connection { trip_idx: 1, leg_seq: 1, from_stop: 2, to_stop: 3, dep_min: 625 + dwell_min, arr_min: 655 + dwell_min, is_long_distance: true },
            ];
            let mut tt = DayTimetable {
                date_str: "2026-12-14".into(), is_weekend: false, stations, hubs: vec![],
                footpaths: vec![vec![]; 4], gtfs_id_to_station: gmap, trips, raw_trip_to_indices: raw_map,
                connections: conns, static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
                systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
            };
            tt.build_static_adjacencies();
            let mut live_sim = LiveOverlay::default();
            let ov = parse_sim_overrides(Some("fv:ICE_DWELL:25")).unwrap();
            live_sim.apply_sim_overrides(&tt, &ov);
            let res_sim = query_resilient_routes(&tt, &model, &live_sim, &default_query_params(0, 3));
            let it_sim = res_sim.itineraries.first().expect("sim dwell itin");
            assert!(it_sim.metrics.expected_arr_min >= 668.0, "Zero teleportation violated: {}", it_sim.metrics.expected_arr_min);

            // Stop-specific GTFS-RT: +30m departure at M and +5m arrival forecast at D -> physical floor d_dep - r_max binds
            use crate::realtime::{FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor, TripUpdate};
            use prost::Message;
            let feed = FeedMessage {
                header: FeedHeader {
                    gtfs_realtime_version: "2.0".into(),
                    incrementality: None,
                    timestamp: Some(chrono::Utc::now().timestamp() as u64),
                },
                entity: vec![FeedEntity {
                    id: "dwell-rt".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some("ICE_DWELL".into()),
                            start_time: None,
                            start_date: None,
                            schedule_relationship: None,
                            route_id: None,
                        },
                        stop_time_update: vec![
                            StopTimeUpdate {
                                stop_sequence: Some(1),
                                arrival: None,
                                departure: Some(StopTimeEvent { delay: Some(30 * 60), time: None, uncertainty: None }),
                                stop_id: Some("M".into()),
                                schedule_relationship: None,
                            },
                            StopTimeUpdate {
                                stop_sequence: Some(3),
                                arrival: Some(StopTimeEvent { delay: Some(5 * 60), time: None, uncertainty: None }),
                                departure: None,
                                stop_id: Some("D".into()),
                                schedule_relationship: None,
                            },
                        ],
                        timestamp: None,
                        delay: None,
                    }),
                }],
            };
            let live_rt = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt, "dwell-test").unwrap();
            let res = query_resilient_routes(&tt, &model, &live_rt, &default_query_params(0, 3));
            let it = res.itineraries.first().expect("rt dwell itin");
            assert!(it.metrics.expected_arr_min >= 668.0, "RT zero teleportation violated: {}", it.metrics.expected_arr_min);
            it.metrics.expected_arr_min - (655.0 + dwell_min as f64)
        };
        let extra_delay_no_dwell = run_dwell_test(1);
        let extra_delay_with_dwell = run_dwell_test(10);
        assert!(
            extra_delay_with_dwell + 3.0 < extra_delay_no_dwell,
            "Intermediate 10m dwell must absorb propagated delay (no_dwell={extra_delay_no_dwell:.2}, dwell={extra_delay_with_dwell:.2})"
        );
    }

    #[test]
    fn test_ticket_mode_flex_regional_sparpreis_delayed_earlier() {
        use crate::realtime::parse_sim_overrides;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_st = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.into(),
            name: name.into(),
            raw_name: name.into(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.into(),
            zone_label: None,
            lat: 49.0 + 0.1 * (idx as f64),
            lon: 8.5,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 3,
            rho: 0.10,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![make_st(0, "O", "Origin"), make_st(1, "M", "Hub M"), make_st(2, "D", "Dest")];
        let mut gmap = HashMap::new();
        gmap.insert("O".into(), 0);
        gmap.insert("M".into(), 1);
        gmap.insert("D".into(), 2);

        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let mk_leg = |idx: u32, id: &str, cat: &str, ld: bool, s0: u32, s1: u32, d0: i32, a1: i32, d_arr: DelayDist| Trip {
            idx,
            internal_id: id.into(),
            raw_trip_id: id.into(),
            feed: if ld { "fv" } else { "rv" },
            route_short: cat.into(),
            train_cat: if ld { "ICE" } else { "RE" }.into(),
            line_clean: cat.into(),
            is_long_distance: ld,
            service_day_offset: 0,
            stop_indices: vec![s0, s1],
            stop_coords: vec![(49.0, 8.5); 2],
            stop_child_ids: vec![],
            arr_mins: vec![d0, a1],
            dep_mins: vec![d0, a1],
            next_corridor_dep_gap_mins: vec![],
            dists: vec![dz.clone(), d_arr],
        };

        let trips = vec![
            mk_leg(0, "rv:R1", "RE 1", false, 0, 1, 560, 600, dz.clone()),
            mk_leg(1, "fv:ICE_EARLY", "ICE 10", true, 1, 2, 601, 641, dz.clone()),
            mk_leg(2, "rv:RE_EARLY", "RE 10", false, 1, 2, 602, 650, dz.clone()),
            mk_leg(3, "fv:ICE_PLANA", "ICE 20", true, 1, 2, 660, 700, dz.clone()),
            mk_leg(4, "rv:RE_LATE", "RE 20", false, 1, 2, 690, 740, dz.clone()),
        ];
        let mut raw_map = HashMap::new();
        let mut conns = Vec::new();
        for t in &trips {
            raw_map.insert(t.raw_trip_id.clone(), vec![t.idx]);
            conns.push(Connection {
                trip_idx: t.idx,
                leg_seq: 0,
                from_stop: t.stop_indices[0],
                to_stop: t.stop_indices[1],
                dep_min: t.dep_mins[0],
                arr_min: t.arr_mins[1],
                is_long_distance: t.is_long_distance,
            });
        }
        conns.sort_by_key(|c| c.dep_min);

        let mut tt = DayTimetable {
            date_str: "2026-12-14".into(),
            is_weekend: false,
            stations: stations.clone(),
            hubs: vec![],
            footpaths: vec![vec![]; 3],
            gtfs_id_to_station: gmap.clone(),
            trips,
            raw_trip_to_indices: raw_map,
            connections: conns,
            static_fwd_all: vec![],
            static_bwd_all: vec![],
            static_fwd_reg: vec![],
            static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let mut live = LiveOverlay::default();
        let ov = parse_sim_overrides(Some("fv:ICE_EARLY:25,rv:RE_EARLY:25")).unwrap();
        live.apply_sim_overrides(&tt, &ov);

        // 1. Flex allows delayed earlier ICE as Plan A
        let r_flex = query_resilient_routes(&tt, &model, &live, &QueryParams { mode: TicketMode::Flex, ..default_query_params(0, 2) });
        assert_eq!(r_flex.itineraries[0].legs[1].trip_id, "fv:ICE_EARLY");
        assert!(r_flex.itineraries[0].has_delayed_earlier_catch);

        // 2. Regional excludes ICE and allows delayed earlier RE
        let r_reg = query_resilient_routes(&tt, &model, &live, &QueryParams { mode: TicketMode::Regional, ..default_query_params(0, 2) });
        assert_eq!(r_reg.itineraries[0].legs[1].trip_id, "rv:RE_EARLY");
        assert!(r_reg.itineraries[0].has_delayed_earlier_catch);

        // 3. Sparpreis forbids delayed earlier ICE/RE in Plan A -> must take ICE_PLANA (660)
        let r_spar = query_resilient_routes(&tt, &model, &live, &QueryParams { mode: TicketMode::Sparpreis, ..default_query_params(0, 2) });
        assert_eq!(r_spar.itineraries[0].legs[1].trip_id, "fv:ICE_PLANA");
        assert!(!r_spar.itineraries[0].has_delayed_earlier_catch);

        // 4. Sparpreis post-miss Zugbindung lift: R1 50% +62m (misses ICE_PLANA at 660), ICE_EARLY delayed +70m (eff ~669 > 662)
        let mut pmf_half_late = [0.0f32; NUM_BINS];
        pmf_half_late[0] = 0.5;
        pmf_half_late[12] = 0.5; // +65m bin
        tt.trips[0].dists[1] = DelayDist { pmf: pmf_half_late, p_cancel: 0.0 };
        let mut live_zug = LiveOverlay::default();
        let ov_zug = parse_sim_overrides(Some("fv:ICE_EARLY:70")).unwrap();
        live_zug.apply_sim_overrides(&tt, &ov_zug);
        let r_spar_lift = query_resilient_routes(&tt, &model, &live_zug, &QueryParams { mode: TicketMode::Sparpreis, ..default_query_params(0, 2) });
        let it_spar = r_spar_lift.itineraries.first().expect("sparpreis lift itin");
        assert_eq!(it_spar.legs[1].trip_id, "fv:ICE_PLANA", "Sparpreis Plan A still binds to ICE_PLANA");
        assert!(!it_spar.has_delayed_earlier_catch);
        assert!(
            it_spar.transfer_nodes[0]
                .fallbacks
                .iter()
                .any(|fb| fb.next_trip_id == "fv:ICE_EARLY" && fb.is_delayed_earlier_catch),
            "Post-miss Zugbindung lift must allow delayed earlier ICE_EARLY as fallback: {:?}",
            it_spar.transfer_nodes[0].fallbacks
        );
    }

    #[test]
    fn test_large_delay_window_and_interval_fallback_catch_prob() {
        use crate::realtime::parse_sim_overrides;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_st = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 49.0 + 0.1 * (idx as f64),
            lon: 8.5,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 3,
            rho: 0.10,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![make_st(0, "O", "Origin"), make_st(1, "M", "Hub M"), make_st(2, "D", "Dest")];
        let mut gmap = HashMap::new();
        gmap.insert("O".into(), 0);
        gmap.insert("M".into(), 1);
        gmap.insert("D".into(), 2);

        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        // Feeder R1 arrives at 600 with 50% on-time + 50% +65m (bin 12, [50..70])
        let mut pmf_late = [0.0f32; NUM_BINS];
        pmf_late[0] = 0.5;
        pmf_late[12] = 0.5;
        let d_late = DelayDist { pmf: pmf_late, p_cancel: 0.0 };

        let mk_leg = |idx: u32, id: &str, cat: &str, ld: bool, s0: u32, s1: u32, d0: i32, a1: i32, d_arr: DelayDist| Trip {
            idx,
            internal_id: id.into(),
            raw_trip_id: id.into(),
            feed: if ld { "fv" } else { "rv" },
            route_short: cat.into(),
            train_cat: if ld { "ICE" } else { "RE" }.into(),
            line_clean: cat.into(),
            is_long_distance: ld,
            service_day_offset: 0,
            stop_indices: vec![s0, s1],
            stop_coords: vec![(49.0, 8.5); 2],
            stop_child_ids: vec![],
            arr_mins: vec![d0, a1],
            dep_mins: vec![d0, a1],
            next_corridor_dep_gap_mins: vec![],
            dists: vec![dz.clone(), d_arr],
        };

        // Plan A at 610, delayed earlier ICE_MID at 658 (+25m -> ~682 > 600+48, within +95m), late fallback at 720
        let trips = vec![
            mk_leg(0, "rv:R1", "RE 1", false, 0, 1, 560, 600, d_late),
            mk_leg(1, "fv:ICE_A", "ICE 10", true, 1, 2, 610, 650, dz.clone()),
            mk_leg(2, "fv:ICE_MID", "ICE 15", true, 1, 2, 658, 690, dz.clone()),
            mk_leg(3, "fv:ICE_LATE", "ICE 20", true, 1, 2, 720, 760, dz.clone()),
        ];
        let mut raw_map = HashMap::new();
        let mut conns = Vec::new();
        for t in &trips {
            raw_map.insert(t.raw_trip_id.clone(), vec![t.idx]);
            conns.push(Connection {
                trip_idx: t.idx,
                leg_seq: 0,
                from_stop: t.stop_indices[0],
                to_stop: t.stop_indices[1],
                dep_min: t.dep_mins[0],
                arr_min: t.arr_mins[1],
                is_long_distance: t.is_long_distance,
            });
        }
        conns.sort_by_key(|c| c.dep_min);

        let mut tt = DayTimetable {
            date_str: "2026-12-14".into(),
            is_weekend: false,
            stations,
            hubs: vec![],
            footpaths: vec![vec![]; 3],
            gtfs_id_to_station: gmap,
            trips,
            raw_trip_to_indices: raw_map,
            connections: conns,
            static_fwd_all: vec![],
            static_bwd_all: vec![],
            static_fwd_reg: vec![],
            static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let mut live = LiveOverlay::default();
        let ov = parse_sim_overrides(Some("fv:ICE_MID:25")).unwrap();
        live.apply_sim_overrides(&tt, &ov);

        let res = query_resilient_routes(&tt, &model, &live, &QueryParams { mode: TicketMode::Flex, ..default_query_params(0, 2) });
        let it = res.itineraries.first().expect("itinerary");
        // Both ICE_MID (dep 658 + 25 = 683, beyond +48m window) and positive interval catch_prob must work
        assert!(
            it.transfer_nodes[0].fallbacks.iter().any(|fb| fb.next_trip_id == "fv:ICE_MID" && fb.joint_prob > 0.1),
            "Stage 2/MC must discover delayed earlier fallback at +65m incoming delay (>48m window): {:?}",
            it.transfer_nodes[0].fallbacks
        );
        for fb in &it.transfer_nodes[0].fallbacks {
            if fb.joint_prob > 0.0 {
                assert!(fb.catch_prob > 0.0, "Non-zero joint_prob fallback {} must have catch_prob > 0", fb.next_trip_id);
            }
        }
    }

    #[test]
    fn test_leg_info_upstream_live_delay_and_is_ml_forecast() {
        use crate::montecarlo::enter_rtrp_context;
        use crate::realtime::{
            parse_sim_overrides, FeedEntity, FeedHeader, FeedMessage, StopTimeEvent,
            StopTimeUpdate, TripDescriptor, TripUpdate,
        };
        use crate::rtrp::{
            quantize_pmf_q16, RtrpEventRecord, RtrpSnapshot, FLAG_ARRIVAL, RTRP_NUM_BINS,
            RTRP_RANK_R,
        };
        use chrono::TimeZone;
        use chrono_tz::Europe::Berlin;
        use prost::Message;
        use std::sync::Arc;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_st = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.into(),
            name: name.into(),
            raw_name: name.into(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.into(),
            zone_label: None,
            lat: 50.0 - 0.5 * (idx as f64),
            lon: 7.0 + 0.5 * (idx as f64),
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 3,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![
            make_st(0, "KK", "Köln Hbf"),
            make_st(1, "FF", "Frankfurt (Main) Hbf"),
            make_st(2, "TS", "Stuttgart Hbf"),
        ];
        let mut gmap = HashMap::new();
        gmap.insert("KK".into(), 0);
        gmap.insert("FF".into(), 1);
        gmap.insert("TS".into(), 2);

        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        // ICE 42: Köln (600/605) -> Frankfurt (660/665) -> Stuttgart (750/750)
        let trip = Trip {
            idx: 0,
            internal_id: "fv:ICE42".into(),
            raw_trip_id: "ICE42".into(),
            feed: "fv",
            route_short: "ICE 42".into(),
            train_cat: "ICE".into(),
            line_clean: "ICE42".into(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1, 2],
            stop_coords: vec![(50.9, 6.9), (50.1, 8.6), (48.7, 9.1)],
            stop_child_ids: vec![],
            arr_mins: vec![600, 660, 750],
            dep_mins: vec![605, 665, 750],
            next_corridor_dep_gap_mins: vec![],
            dists: vec![dz.clone(), dz.clone(), dz.clone()],
        };
        let mut raw_map = HashMap::new();
        raw_map.insert("ICE42".to_string(), vec![0]);
        let connections = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 605, arr_min: 660, is_long_distance: true },
            Connection { trip_idx: 0, leg_seq: 1, from_stop: 1, to_stop: 2, dep_min: 665, arr_min: 750, is_long_distance: true },
        ];
        let mut tt = DayTimetable {
            date_str: "2026-12-14".into(),
            is_weekend: false,
            stations,
            hubs: vec![],
            footpaths: vec![vec![]; 3],
            gtfs_id_to_station: gmap,
            trips: vec![trip],
            raw_trip_to_indices: raw_map,
            connections,
            static_fwd_all: vec![],
            static_bwd_all: vec![],
            static_fwd_reg: vec![],
            static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        // Feed timestamp = 10:30 Berlin (630 min): Köln (600) is passed, Frankfurt (660) & Stuttgart (750) are future
        let ts_1030 = Berlin.with_ymd_and_hms(2026, 12, 14, 10, 30, 0).unwrap().timestamp() as u64;
        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: None,
                timestamp: Some(ts_1030),
            },
            entity: vec![FeedEntity {
                id: "ice42-rt".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("ICE42".into()),
                        start_time: None,
                        start_date: None,
                        schedule_relationship: None,
                        route_id: None,
                    },
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: Some(StopTimeEvent { delay: Some(6 * 60), time: None, uncertainty: None }),
                            departure: Some(StopTimeEvent { delay: Some(4 * 60), time: None, uncertainty: None }),
                            stop_id: Some("KK".into()),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(3),
                            arrival: Some(StopTimeEvent { delay: Some(0), time: None, uncertainty: None }),
                            departure: None,
                            stop_id: Some("TS".into()),
                            schedule_relationship: None,
                        },
                    ],
                    timestamp: None,
                    delay: None,
                }),
            }],
        };

        let mut live = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt, "ice42-test").unwrap();
        let params = default_query_params(1, 2); // Frankfurt -> Stuttgart

        // 1. Without RTRP: live_delay_min = Some(0), upstream = Köln Hbf +6m, is_ml_forecast = false
        let res_no_rtrp = query_resilient_routes(&tt, &model, &live, &params);
        let leg0 = &res_no_rtrp.itineraries.first().expect("itin").legs[0];
        assert_eq!(leg0.live_delay_min, Some(0));
        assert_eq!(leg0.live_upstream_delay_min, Some(6));
        assert_eq!(leg0.live_upstream_station.as_deref(), Some("Köln Hbf"));
        assert!(!leg0.is_ml_forecast);

        // 2. With RTRP active for arrival stop_seq=2 (Stuttgart): is_ml_forecast = true
        let mut pmf20 = [0.0f64; RTRP_NUM_BINS];
        pmf20[5] = 1.0;
        let ev = RtrpEventRecord {
            stop_seq: 2,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.01,
            pmf_q16: quantize_pmf_q16(&pmf20),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 0,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let rtrp_bytes = RtrpSnapshot::encode(ts_1030 as i64, ts_1030 as i64 + 7200, &[("fv:ICE42", &[ev])]).unwrap();
        let snap = Arc::new(Some(RtrpSnapshot::from_bytes(&rtrp_bytes).unwrap()));
        live.rtrp = Some(Arc::clone(&snap));
        {
            let _guard = enter_rtrp_context(Some(Arc::clone(&snap)), Vec::new());
            let res_rtrp = query_resilient_routes(&tt, &model, &live, &params);
            let leg_ml = &res_rtrp.itineraries.first().expect("itin rtrp").legs[0];
            assert_eq!(leg_ml.live_delay_min, Some(0));
            assert_eq!(leg_ml.live_upstream_delay_min, Some(6));
            assert_eq!(leg_ml.live_upstream_station.as_deref(), Some("Köln Hbf"));
            assert!(leg_ml.is_ml_forecast);
        }

        // 3. When `?sim=` overrides the trip, is_ml_forecast must fall back to false
        let sim_ovs = parse_sim_overrides(Some("fv:ICE42:15")).unwrap();
        let mut live_sim = live.clone();
        live_sim.apply_sim_overrides(&tt, &sim_ovs);
        {
            let _guard = enter_rtrp_context(Some(Arc::clone(&snap)), sim_ovs);
            let res_sim = query_resilient_routes(&tt, &model, &live_sim, &params);
            let leg_sim = &res_sim.itineraries.first().expect("itin sim").legs[0];
            assert!(!leg_sim.is_ml_forecast);
            assert_eq!(leg_sim.live_upstream_delay_min, None);
        }

        // 4. Before Köln (now_min = 580 < 600), no upstream stop has passed yet -> None
        let mut live_early = live.clone();
        live_early.rtrp = None;
        live_early.feed_local_min = Some(580);
        let res_early = query_resilient_routes(&tt, &model, &live_early, &params);
        let leg_early = &res_early.itineraries.first().expect("itin early").legs[0];
        assert_eq!(leg_early.live_upstream_delay_min, None);
        assert_eq!(leg_early.live_upstream_station, None);
    }

    #[test]
    fn test_rank3_rank4_skipped_kopfbahnhof_and_island_platform() {
        use crate::realtime::{FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor, TripUpdate};
        use prost::Message;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let mk_s = |idx: u32, id: &str, name: &str, key: Option<&str>, min_tr: i32, floor_tr: i32| Station {
            idx, gtfs_id: id.into(), name: name.into(), raw_name: name.into(),
            norm_name: norm_station(name), station_key: key.map(|s| s.into()),
            hub_id: idx, hub_name: name.into(), zone_label: None,
            lat: 50.0, lon: 8.0, daily_departures: 100,
            min_transfer_min: min_tr, floor_transfer_min: floor_tr,
            rho: 0.2, avg_added_delay: 0.0, avg_delay: 0.0, p_gt5: 0.0, cancel_rate: 0.0,
        };
        let stations = vec![
            mk_s(0, "O", "Orig", None, 5, 2),
            mk_s(1, "FFM", "Frankfurt(Main)Hbf", Some("frankfurt main hbf"), 9, 5),
            mk_s(2, "D", "Dest", None, 5, 2),
        ];
        let mut gmap = HashMap::new();
        gmap.insert("O".into(), 0);
        gmap.insert("FFM".into(), 1);
        gmap.insert("D".into(), 2);

        let mut child_platforms = HashMap::new();
        child_platforms.insert("FFM_10".into(), crate::gtfs::ChildPlatformInfo { hub: "frankfurt main hbf".into(), track: "10".into(), island: "island_5".into() });
        child_platforms.insert("FFM_11".into(), crate::gtfs::ChildPlatformInfo { hub: "frankfurt main hbf".into(), track: "11".into(), island: "island_5".into() });
        let hub_cfg = crate::gtfs::HubPlatformsConfig {
            same_platform_walk_min: 2,
            same_platform_floor_min: 1,
            same_island_walk_min: 2,
            same_island_floor_min: 2,
            platform_swap_penalty_min: 3.0,
            child_platforms,
            p_swap_by_hub_cat: HashMap::new(),
        };
        let mut kopf_keys = std::collections::HashSet::new();
        kopf_keys.insert("frankfurt main hbf".into());

        // T_SKIP stops at O -> FFM -> D (slow at D=620 so 2-leg O->FFM->T_CONN->D at 570 is non-dominated!)
        let trips = vec![
            Trip {
                idx: 0, internal_id: "fv:T_SKIP".into(), raw_trip_id: "T_SKIP".into(), feed: "fv",
                route_short: "ICE 1".into(), train_cat: "ICE".into(), line_clean: "ICE1".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![0, 1, 2], stop_coords: vec![(50.0, 8.0); 3],
                stop_child_ids: vec!["O".into(), "FFM_10".into(), "D".into()],
                arr_mins: vec![480, 520, 620], dep_mins: vec![480, 524, 620],
                next_corridor_dep_gap_mins: vec![0, 0, 0],
                dists: vec![dz.clone(), dz.clone(), dz.clone()],
            },
            Trip {
                idx: 1, internal_id: "fv:T_CONN".into(), raw_trip_id: "T_CONN".into(), feed: "fv",
                route_short: "ICE 2".into(), train_cat: "ICE".into(), line_clean: "ICE2".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![1, 2], stop_coords: vec![(50.0, 8.0); 2],
                stop_child_ids: vec!["FFM_11".into(), "D".into()],
                arr_mins: vec![529, 570], dep_mins: vec![529, 570],
                next_corridor_dep_gap_mins: vec![0, 0],
                dists: vec![dz.clone(), dz.clone()],
            },
        ];
        let mut raw_map = HashMap::new();
        raw_map.insert("T_SKIP".into(), vec![0]);
        raw_map.insert("T_CONN".into(), vec![1]);
        let connections = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 480, arr_min: 520, is_long_distance: true },
            Connection { trip_idx: 0, leg_seq: 1, from_stop: 1, to_stop: 2, dep_min: 524, arr_min: 620, is_long_distance: true },
            Connection { trip_idx: 1, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 529, arr_min: 570, is_long_distance: true },
        ];
        let mut tt = DayTimetable {
            date_str: crate::realtime::berlin_today().format("%Y-%m-%d").to_string(),
            is_weekend: false, stations, hubs: vec![],
            footpaths: vec![vec![]; 3], gtfs_id_to_station: gmap, trips, raw_trip_to_indices: raw_map,
            connections, static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: hub_cfg, kopfbahnhof_keys: kopf_keys,
        };
        tt.build_static_adjacencies();
        assert!(tt.is_kopfbahnhof_stop(1));

        // 1) Test same-island credit on FFM_10 -> FFM_11 (520 -> 529 with 9m official MUZ would have 0 buffer,
        //    but relaxed island walk 2m yields +7m buffer & platform_match_kind == Some("same_island"))
        let res_island = query_resilient_routes(&tt, &model, &LiveOverlay::default(), &default_query_params(0, 2));
        let transfer_itin = res_island.itineraries.iter().find(|it| it.legs.len() == 2).expect("2-leg island transfer");
        assert_eq!(transfer_itin.transfer_nodes[0].platform_match_kind.as_deref(), Some("same_island"));
        assert_eq!(transfer_itin.transfer_nodes[0].min_transfer_min, 2);

        // 2) Test GTFS-RT SKIPPED=1 at FFM on T_SKIP -> marks stop skipped & live_canceled
        let now_ts = chrono::Utc::now().timestamp() as u64;
        let feed = FeedMessage {
            header: FeedHeader { gtfs_realtime_version: "2.0".into(), incrementality: None, timestamp: Some(now_ts) },
            entity: vec![FeedEntity {
                id: "e1".into(), is_deleted: None, trip_update: Some(TripUpdate {
                    trip: TripDescriptor { trip_id: Some("T_SKIP".into()), route_id: None, start_time: None, start_date: None, schedule_relationship: None },
                    stop_time_update: vec![StopTimeUpdate {
                        stop_sequence: None,
                        stop_id: Some("FFM".into()),
                        arrival: Some(StopTimeEvent { delay: Some(0), time: None, uncertainty: None }),
                        departure: None,
                        schedule_relationship: Some(1), // SKIPPED
                    }],
                    timestamp: None, delay: None,
                }),
            }],
        };
        let bytes = feed.encode_to_vec();
        let live_skip = LiveOverlay::decode_gtfs_rt_bytes(&bytes, &tt, "test").expect("decode skip");
        assert!(live_skip.is_stop_skipped(&tt, 0, 1));
    }

    #[test]
    fn test_normal_walk_discovers_db_tight_transfer_and_fast_discovers_floor() {
        use crate::realtime::{FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor, TripUpdate};
        use prost::Message;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let mut pmf_z = [0.0f32; NUM_BINS];
        pmf_z[0] = 1.0;
        let dz = DelayDist { pmf: pmf_z, p_cancel: 0.0 };

        let mk_station = |idx: u32, id: &str, name: &str, hid: u32, w: i32, f: i32| Station {
            idx, gtfs_id: id.into(), name: name.into(), raw_name: name.into(), norm_name: norm_station(name),
            station_key: Some(norm_station(name)), hub_id: hid, hub_name: name.into(), zone_label: None,
            lat: 49.48, lon: 8.47, daily_departures: 100, min_transfer_min: w, floor_transfer_min: f,
            rho: 0.05, avg_added_delay: 0.0, avg_delay: 0.0, p_gt5: 0.0, cancel_rate: 0.0,
        };
        // Hub B modeled on Mannheim Hbf: base walk = 7m, floor = 4m (DB-tight discovery = round(7 * 0.70) = 5m),
        // with sibling node B2 (id 3) linked by footpath so `alight_profiles` / MC fallback scaling are exercised.
        let stations = vec![
            mk_station(0, "A", "Schifferstadt", 0, 4, 2),
            mk_station(1, "B", "Mannheim Hbf", 1, 7, 4),
            mk_station(2, "C", "Bondorf", 2, 4, 2),
            mk_station(3, "B2", "Mannheim Hbf", 1, 7, 4),
        ];
        let mut gmap = HashMap::new();
        for s in &stations { gmap.insert(s.gtfs_id.clone(), s.idx); }

        let mk_trip = |idx: u32, id: &str, u: u32, v: u32, dep: i32, arr: i32| Trip {
            idx, internal_id: id.into(), raw_trip_id: id.into(), feed: "rv".into(), route_short: id.into(),
            train_cat: "RE".into(), line_clean: id.into(), is_long_distance: false, service_day_offset: 0,
            stop_indices: vec![u, v], stop_coords: vec![(49.48, 8.47); 2], stop_child_ids: vec![],
            arr_mins: vec![dep, arr], dep_mins: vec![dep, arr], next_corridor_dep_gap_mins: vec![],
            dists: vec![dz.clone(), dz.clone()],
        };

        // 1) Normal discovers DB-tight 5m live transfer (S3 +2m -> 18:28 into 18:33 ICE -> 20:10),
        //    scores with Normal walk (7m), preserves it past `later_and_better` against 18:35 -> 21:10 direct,
        //    and does NOT mislabel outgoing +2m RT on 5m tight transfer as "Late catch".
        let trips_tight = vec![
            mk_trip(0, "T_IN", 0, 1, 1091, 1106),           // 18:11 -> 18:26 (+2m RT -> 18:28)
            mk_trip(1, "T_OUT_TIGHT", 1, 2, 1113, 1210),    // 18:33 (5m live buf) -> 20:10
            mk_trip(2, "T_OUT_LATER", 3, 2, 1143, 1245),    // 19:03 fallback from B2 -> 20:45
            mk_trip(3, "T_LATER_DIRECT", 0, 2, 1115, 1270), // 18:35 -> 21:10 later direct candidate
        ];
        let conns_tight: Vec<Connection> = trips_tight.iter().map(|t| Connection {
            trip_idx: t.idx, leg_seq: 0, from_stop: t.stop_indices[0], to_stop: t.stop_indices[1],
            dep_min: t.dep_mins[0], arr_min: t.arr_mins[1], is_long_distance: false,
        }).collect();
        let mut raw_map = HashMap::new();
        raw_map.insert("T_IN".into(), vec![0]);
        raw_map.insert("T_OUT_TIGHT".into(), vec![1]);
        raw_map.insert("T_OUT_LATER".into(), vec![2]);
        raw_map.insert("T_LATER_DIRECT".into(), vec![3]);
        let footpaths = vec![
            vec![],
            vec![Footpath { to_stop: 3, walk_min: 7, floor_min: 4, is_curated: false, note: None, from_label: None, to_label: None, hub_label: None }],
            vec![],
            vec![Footpath { to_stop: 1, walk_min: 7, floor_min: 4, is_curated: false, note: None, from_label: None, to_label: None, hub_label: None }],
        ];
        let mut tt_tight = DayTimetable {
            date_str: crate::realtime::berlin_today().format("%Y-%m-%d").to_string(), is_weekend: false, stations: stations.clone(),
            hubs: vec![
                Hub { id: 0, primary_gtfs_id: "A".into(), name: "Schifferstadt".into(), norm_name: "schifferstadt".into(), station_key: None, member_stations: vec![0], daily_departures: 10, avg_added_delay: 0.0, avg_delay: 0.0 },
                Hub { id: 1, primary_gtfs_id: "B".into(), name: "Mannheim Hbf".into(), norm_name: "mannheim hbf".into(), station_key: Some("mannheim hbf".into()), member_stations: vec![1, 3], daily_departures: 100, avg_added_delay: 0.0, avg_delay: 0.0 },
                Hub { id: 2, primary_gtfs_id: "C".into(), name: "Bondorf".into(), norm_name: "bondorf".into(), station_key: None, member_stations: vec![2], daily_departures: 10, avg_added_delay: 0.0, avg_delay: 0.0 },
            ],
            footpaths, gtfs_id_to_station: gmap.clone(), trips: trips_tight,
            raw_trip_to_indices: raw_map, connections: conns_tight,
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        tt_tight.build_static_adjacencies();

        let now_ts = chrono::Utc::now().timestamp() as u64;
        let feed = FeedMessage {
            header: FeedHeader { gtfs_realtime_version: "2.0".into(), incrementality: None, timestamp: Some(now_ts) },
            entity: vec![
                FeedEntity {
                    id: "e_in".into(), is_deleted: None, trip_update: Some(TripUpdate {
                        trip: TripDescriptor { trip_id: Some("T_IN".into()), route_id: None, start_time: None, start_date: None, schedule_relationship: None },
                        stop_time_update: vec![
                            StopTimeUpdate { stop_sequence: None, stop_id: Some("A".into()), arrival: None, departure: Some(StopTimeEvent { delay: Some(120), time: None, uncertainty: None }), schedule_relationship: None },
                            StopTimeUpdate { stop_sequence: None, stop_id: Some("B".into()), arrival: Some(StopTimeEvent { delay: Some(120), time: None, uncertainty: None }), departure: None, schedule_relationship: None },
                        ],
                        timestamp: None, delay: None,
                    }),
                },
                // Outgoing T_OUT_TIGHT also +2m RT: still already catchable on 5m scheduled buffer, so NOT "Late catch"
                FeedEntity {
                    id: "e_out".into(), is_deleted: None, trip_update: Some(TripUpdate {
                        trip: TripDescriptor { trip_id: Some("T_OUT_TIGHT".into()), route_id: None, start_time: None, start_date: None, schedule_relationship: None },
                        stop_time_update: vec![
                            StopTimeUpdate { stop_sequence: None, stop_id: Some("B".into()), arrival: None, departure: Some(StopTimeEvent { delay: Some(120), time: None, uncertainty: None }), schedule_relationship: None },
                        ],
                        timestamp: None, delay: None,
                    }),
                },
            ],
        };
        let live = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt_tight, "test").expect("decode");

        let mk_params = |pace: WalkPace, walk_offset_min: i32| QueryParams {
            walk_pace: pace,
            walk_offset_min,
            min_dep_min: 1080,
            max_dep_min: 1125,
            ..default_query_params(0, 2)
        };

        let res_norm = query_resilient_routes(&tt_tight, &model, &live, &mk_params(WalkPace::Normal, 0));
        let tight_norm = res_norm.itineraries.iter().find(|it| it.legs.get(1).is_some_and(|l| l.trip_id == "T_OUT_TIGHT"))
            .expect("Normal walk must discover 5m DB-tight connection and keep it past later_and_better");
        assert_eq!(tight_norm.transfer_nodes[0].min_transfer_min, 7, "Normal walk must still score with 7m min_transfer_min");
        assert!(!tight_norm.legs[1].is_delayed_earlier_catch, "Catchable tight transfer with +2m outgoing RT must not be marked Late catch");
        assert!(!tight_norm.transfer_nodes[0].is_delayed_earlier_catch);
        assert!(
            tight_norm.transfer_nodes[0].fallbacks.iter().all(|fb| fb.walk_min == 7),
            "MC fallback via AlightEntry must record effective 7m walk_min under Normal pace"
        );

        let res_neg = query_resilient_routes(&tt_tight, &model, &live, &mk_params(WalkPace::Normal, -1));
        assert!(
            res_neg.itineraries.iter().any(|it| it.legs.get(1).is_some_and(|l| l.trip_id == "T_OUT_TIGHT")),
            "Normal walk with -1 offset must remain at least as inclusive as offset 0"
        );

        let res_fast = query_resilient_routes(&tt_tight, &model, &live, &mk_params(WalkPace::Fast, 0));
        let tight_fast = res_fast.itineraries.iter().find(|it| it.legs.get(1).is_some_and(|l| l.trip_id == "T_OUT_TIGHT"))
            .expect("Fast walk must discover tight connection");
        assert_eq!(tight_fast.transfer_nodes[0].min_transfer_min, 5);
        assert!(
            tight_fast.transfer_nodes[0].catch_prob > tight_norm.transfer_nodes[0].catch_prob,
            "Fast walk ({}) must score higher catch prob than Normal ({}) on 5m transfer",
            tight_fast.transfer_nodes[0].catch_prob,
            tight_norm.transfer_nodes[0].catch_prob
        );

        let res_rel = query_resilient_routes(&tt_tight, &model, &live, &mk_params(WalkPace::Relaxed3, 0));
        assert!(
            !res_rel.itineraries.iter().any(|it| it.legs.get(1).is_some_and(|l| l.trip_id == "T_OUT_TIGHT")),
            "Relaxed+3 walk must still skip 5m transfer"
        );

        // 2) Floor-level 4m sprint connection (18:28 -> 18:32): Fast discovers it, Normal skips it
        tt_tight.trips[1].dep_mins = vec![1112, 1205];
        tt_tight.trips[1].arr_mins = vec![1112, 1205];
        tt_tight.connections[1].dep_min = 1112;
        tt_tight.connections[1].arr_min = 1205;
        tt_tight.build_static_adjacencies();

        let res_norm_f = query_resilient_routes(&tt_tight, &model, &live, &mk_params(WalkPace::Normal, 0));
        assert!(
            !res_norm_f.itineraries.iter().any(|it| it.legs.get(1).is_some_and(|l| l.trip_id == "T_OUT_TIGHT")),
            "Normal walk should not suggest sub-MUZ 4m floor sprint"
        );
        let res_fast_f = query_resilient_routes(&tt_tight, &model, &live, &mk_params(WalkPace::Fast, 0));
        assert!(
            res_fast_f.itineraries.iter().any(|it| it.legs.get(1).is_some_and(|l| l.trip_id == "T_OUT_TIGHT")),
            "Fast walk must discover 4m floor-level connection"
        );
    }
}
