//! Cross-layer Rust <-> TypeScript Golden Contract Parity Runner.
//!
//! Reads `fixtures/contracts/*.json` (the exact same files verified by
//! `web-app/tests/contractParity.test.mjs`) and asserts identical semantics on
//! pruning, cascade scenarios, credited buffer math, train labels, and platform cleaning.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use rtr_ingest::clean_platform_label;
use rtr_routing::{credited_live_dep_delay_min, format_display_train_label};
use rtr_serve::planner_views::{
    CascadeFallbackInput, CascadeFallbackLegInput, CascadeItineraryInput, CascadeLegInput,
    CascadeTransferInput, PruneCandidateInput, PruneLegInput, PruneReason, PruneTransferInput,
    PrunedWitnessView, build_cascade_scenarios, prune_slower_connections,
};
use serde_json::Value;

fn contracts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/contracts")
}

fn read_contract(name: &str) -> Value {
    let raw = std::fs::read_to_string(contracts_dir().join(name)).unwrap();
    serde_json::from_str(&raw).unwrap()
}

fn parse_prune_candidate(v: &Value) -> PruneCandidateInput {
    PruneCandidateInput {
        id: v["id"].as_str().unwrap().to_string(),
        dep_min: v["dep_min"].as_i64().unwrap(),
        scheduled_arr_min: v["scheduled_arr_min"].as_i64().unwrap(),
        eff_arr_min: v["eff_arr_min"].as_f64().unwrap(),
        eff_dur_min: v["eff_dur_min"].as_f64().unwrap(),
        transfers: v["transfers"].as_u64().unwrap() as u8,
        is_canceled: v["is_canceled"].as_bool().unwrap(),
        has_delayed_earlier_catch: v["has_delayed_earlier_catch"].as_bool().unwrap(),
        prob_no_missed_transfer: v["prob_no_missed_transfer"].as_f64(),
        prob_arrive_by_deadline: v["prob_arrive_by_deadline"].as_f64(),
        expected_arr_min: v["expected_arr_min"].as_f64(),
        cvar90_arr_min: v["cvar90_arr_min"].as_f64(),
        expected_duration_min: v["expected_duration_min"].as_f64(),
        legs: v["legs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| PruneLegInput {
                trip_id: l["trip_id"].as_str().unwrap().to_string(),
                live_canceled: l["live_canceled"].as_bool().unwrap(),
                p_cancel: l["p_cancel"].as_f64(),
                live_delay_min: l["live_delay_min"].as_f64(),
                expected_arr_delay_min: l["expected_arr_delay_min"].as_f64(),
            })
            .collect(),
        transfer_nodes: v["transfer_nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tn| PruneTransferInput {
                effective_buffer_min: tn["effective_buffer_min"].as_i64(),
                scheduled_buffer_min: tn["scheduled_buffer_min"].as_i64().unwrap(),
                floor_walk_min: tn["floor_walk_min"].as_i64(),
                min_transfer_min: tn["min_transfer_min"].as_i64().unwrap(),
                catch_prob: tn["catch_prob"].as_f64(),
                top_fallback_trip_id: tn["top_fallback_trip_id"].as_str().map(str::to_string),
            })
            .collect(),
    }
}

#[test]
fn contract_pruning_and_winners_parity() {
    let doc = read_contract("pruning_and_winners.json");
    assert_eq!(doc["version"].as_u64(), Some(1));

    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let best_tradeoff = case["best_tradeoff_id"].as_str();
        let deadline_min = case["deadline_min"].as_f64();
        let items: Vec<PruneCandidateInput> = case["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_prune_candidate)
            .collect();

        let mut expected: BTreeMap<String, PrunedWitnessView> = BTreeMap::new();
        for (k, v) in case["expected_pruned_by"].as_object().unwrap() {
            let reason = match v["reason"].as_str().unwrap() {
                "overtaken" => PruneReason::Overtaken,
                "slower" => PruneReason::Slower,
                other => panic!("unexpected prune reason {other}"),
            };
            expected.insert(
                k.clone(),
                PrunedWitnessView {
                    witness_id: v["witness_id"].as_str().unwrap().to_string(),
                    reason,
                },
            );
        }

        let actual = prune_slower_connections(&items, best_tradeoff, deadline_min);
        assert_eq!(
            actual, expected,
            "contract case {id} forward order mismatch"
        );

        // Also assert strict reverse-order permutation invariance!
        let mut reversed = items.clone();
        reversed.reverse();
        let actual_rev = prune_slower_connections(&reversed, best_tradeoff, deadline_min);
        assert_eq!(
            actual_rev, expected,
            "contract case {id} reverse order mismatch"
        );
    }
}

#[test]
fn contract_cascade_and_buffers_parity() {
    let doc = read_contract("cascade_and_buffers.json");
    assert_eq!(doc["version"].as_u64(), Some(1));

    for bc in doc["buffer_cases"].as_array().unwrap() {
        let id = bc["id"].as_str().unwrap();
        let prev_sched = bc["prev_sched_arr"].as_i64().unwrap();
        let prev_rt = bc["prev_rt_arr"].as_i64();
        let non_neg = bc["prev_has_non_neg_forecast"].as_bool().unwrap();
        let next_sched = bc["next_sched_dep"].as_i64().unwrap();
        let next_rt = bc["next_rt_dep"].as_i64();
        let dep_delay_sec = bc["next_dep_delay_sec"].as_i64().map(|v| v as i32);
        let eff_buf = bc["effective_buffer_min"].as_i64().unwrap();
        let min_tx = bc["min_transfer_min"].as_i64().unwrap();

        let early_clamped = non_neg && prev_rt.is_some_and(|r| r < prev_sched);
        let credited = if dep_delay_sec.is_none() && !early_clamped {
            None
        } else {
            let arr_eff_model = if non_neg {
                prev_rt.map_or(prev_sched, |r| r.max(prev_sched))
            } else {
                prev_rt.unwrap_or(prev_sched)
            };
            let dep_eff_model = match dep_delay_sec {
                Some(ds) => {
                    let cd = credited_live_dep_delay_min((f64::from(ds) / 60.0).round() as i32);
                    next_sched as f64 + cd * 60.0
                }
                None => next_rt.unwrap_or(next_sched) as f64,
            };
            let c = (((dep_eff_model - arr_eff_model as f64) / 60.0).round() as i64).min(eff_buf);
            (c != eff_buf).then_some(c)
        };
        assert_eq!(
            credited,
            bc["expected_credited_buffer_min"].as_i64(),
            "credited_buffer_min mismatch on {id}"
        );
        let slack = credited.unwrap_or(eff_buf) - min_tx;
        assert_eq!(
            slack,
            bc["expected_model_plan_slack_min"].as_i64().unwrap(),
            "model_plan_slack mismatch on {id}"
        );
    }

    for cc in doc["cascade_cases"].as_array().unwrap() {
        let id = cc["id"].as_str().unwrap();
        let inp = &cc["input"];
        let parse_fb = |fb: &Value| CascadeFallbackInput {
            next_trip_id: fb["next_trip_id"].as_str().unwrap().to_string(),
            next_route_short: fb["next_route_short"].as_str().unwrap().to_string(),
            next_dep_min: fb["next_dep_min"].as_i64().unwrap(),
            next_eff_dep_min: fb["next_eff_dep_min"].as_f64().unwrap(),
            missed_route_short: fb["missed_route_short"].as_str().unwrap().to_string(),
            missed_dep_min: fb["missed_dep_min"].as_i64().unwrap(),
            scheduled_final_arr_min: fb["scheduled_final_arr_min"].as_i64().unwrap(),
            expected_final_arr_min: fb["expected_final_arr_min"].as_f64().unwrap(),
            later_than_plan_min: fb["later_than_plan_min"].as_i64().unwrap(),
            trigger_prob: fb["trigger_prob"].as_f64().unwrap(),
            joint_prob: fb["joint_prob"].as_f64().unwrap(),
            min_trigger_delay_min: fb["min_trigger_delay_min"].as_i64().unwrap(),
            max_trigger_delay_min: fb["max_trigger_delay_min"].as_i64().unwrap(),
            expected_trigger_arr_min: fb["expected_trigger_arr_min"].as_f64().unwrap(),
            trigger_label: fb["trigger_label"].as_str().unwrap().to_string(),
            is_delayed_earlier_catch: fb["is_delayed_earlier_catch"].as_bool().unwrap(),
            fallback_legs: fb["fallback_legs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|fl| CascadeFallbackLegInput {
                    trip_id: fl["trip_id"].as_str().unwrap().to_string(),
                    dep_min: fl["dep_min"].as_i64().unwrap(),
                    arr_min: fl["arr_min"].as_i64().unwrap(),
                    route_short: fl["route_short"].as_str().unwrap().to_string(),
                    live_dep_delay_min: fl["live_dep_delay_min"].as_f64(),
                    live_arr_delay_min: fl["live_arr_delay_min"].as_f64(),
                })
                .collect(),
        };
        let c_in = CascadeItineraryInput {
            transfers: inp["transfers"].as_u64().unwrap() as u8,
            scheduled_arr_min: inp["scheduled_arr_min"].as_i64().unwrap(),
            eff_dep_min: inp["eff_dep_min"].as_f64().unwrap(),
            eff_arr_min: inp["eff_arr_min"].as_f64().unwrap(),
            eff_dur_min: inp["eff_dur_min"].as_f64().unwrap(),
            expected_arr_min: inp["expected_arr_min"].as_f64(),
            has_delayed_earlier_catch: inp["has_delayed_earlier_catch"].as_bool().unwrap(),
            has_forecast: inp["has_forecast"].as_bool().unwrap(),
            forecast_status: inp["forecast_status"].as_str().unwrap().to_string(),
            prob_no_missed_transfer: inp["prob_no_missed_transfer"].as_f64(),
            legs: inp["legs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| CascadeLegInput {
                    trip_id: l["trip_id"].as_str().unwrap().to_string(),
                    route_short: l["route_short"].as_str().unwrap().to_string(),
                    eff_dep_min: l["eff_dep_min"].as_f64().unwrap(),
                    eff_arr_min: l["eff_arr_min"].as_f64().unwrap(),
                    live_canceled: l["live_canceled"].as_bool().unwrap(),
                    has_db_arr_delay: l["has_db_arr_delay"].as_bool().unwrap(),
                    p_cancel: l["p_cancel"].as_f64(),
                })
                .collect(),
            transfer_nodes: inp["transfer_nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|tn| CascadeTransferInput {
                    station_name: tn["station_name"].as_str().unwrap().to_string(),
                    scheduled_buffer_min: tn["scheduled_buffer_min"].as_i64().unwrap(),
                    effective_buffer_min: tn["effective_buffer_min"].as_i64(),
                    min_transfer_min: tn["min_transfer_min"].as_i64().unwrap(),
                    catch_prob: tn["catch_prob"].as_f64(),
                    fallbacks: tn["fallbacks"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(parse_fb)
                        .collect(),
                })
                .collect(),
            origin_cancel_fallbacks: inp["origin_cancel_fallbacks"]
                .as_array()
                .unwrap()
                .iter()
                .map(parse_fb)
                .collect(),
        };

        let scenarios = build_cascade_scenarios(&c_in);
        let exp = &cc["expected"];
        assert_eq!(
            scenarios.len(),
            exp["scenario_count"].as_u64().unwrap() as usize,
            "scenario_count mismatch on {id}"
        );
        assert_eq!(scenarios[0].id, exp["first_id"].as_str().unwrap());
        let second = &scenarios[1];
        assert!(
            second
                .title
                .contains(exp["second_title_contains"].as_str().unwrap()),
            "case {id}: title {:?} did not contain {:?}",
            second.title,
            exp["second_title_contains"]
        );
        assert_eq!(
            second.delta,
            exp["second_delta"].as_str().unwrap(),
            "case {id}: delta mismatch"
        );
        assert_eq!(
            second.prob,
            exp["second_prob"].as_str().unwrap(),
            "case {id}: prob mismatch"
        );
    }
}

#[test]
fn contract_labels_and_platforms_parity() {
    let doc = read_contract("labels_and_platforms.json");
    assert_eq!(doc["version"].as_u64(), Some(1));

    for row in doc["train_labels"].as_array().unwrap() {
        let raw = row["route_short"].as_str().unwrap();
        let cat = row["train_cat"].as_str().unwrap();
        let expected = row["expected"].as_str().unwrap();
        // Rust `format_display_train_label` + doubled-prefix dedup matches TS `formatTrainLabel`.
        let mut out = format_display_train_label(raw, cat);
        if let Some((first, rest)) = out.split_once(' ') {
            let rest_t = rest.trim_start();
            let first_up = first.to_ascii_uppercase();
            let second = rest_t
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_uppercase();
            if !first_up.is_empty()
                && (second == first_up
                    || (second.starts_with(&first_up)
                        && second
                            .as_bytes()
                            .get(first_up.len())
                            .is_some_and(u8::is_ascii_alphanumeric)))
            {
                out = rest_t.to_string();
            }
        }
        assert_eq!(out, expected, "train label mismatch for ({raw:?}, {cat:?})");
    }

    for row in doc["platform_labels"].as_array().unwrap() {
        let raw = row["raw"].as_str().unwrap();
        let expected = row["expected"].as_str();
        let cleaned = clean_platform_label(Some(raw));
        assert_eq!(
            cleaned.as_deref(),
            expected,
            "platform cleaning mismatch for {raw:?}"
        );
    }
}

#[test]
fn contract_whatif_and_pagination_schema_valid() {
    let doc = read_contract("whatif_and_pagination.json");
    assert_eq!(doc["version"].as_u64(), Some(1));
    assert!(!doc["sim_transfer_gap_cases"].as_array().unwrap().is_empty());
    assert!(!doc["cover_target_cases"].as_array().unwrap().is_empty());
    assert!(!doc["dropped_state_cases"].as_array().unwrap().is_empty());
}
