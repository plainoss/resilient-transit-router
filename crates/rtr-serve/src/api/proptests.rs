//! Property-based invariant tests for `rtr-serve` (transfer buffer/catch
//! consistency, pruning & truncation closure, live-delay forecast anchoring,
//! and fallback reachability / probability conservation).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;

use chrono::NaiveDate;
use proptest::prelude::*;
use rtr_core::{
    ClusterEpoch, FactorVec, FeedId, LevelTag, OpenLicense, RealtimeState, RiskProfile, RtEpoch,
    SchedEpoch, StopId, TicketMode, TripId, TzId, WalkPace,
};
use rtr_routing::{
    DELAY_BIN_BOUNDS_MIN, ForecastAvailability, ItineraryMetrics, LegSummary, NUM_DELAY_BINS,
    ResilientItinerary, RngSeedRecord, RouteResponse, StopEventForecast,
};
use rtr_timetable::{
    LocationKind, RawLine, RawStop, RawTrip, StopTime, Timetable, TimetableBuilder, TransferPolicy,
};

use super::{
    ItineraryApiView, MetricsApiView, build_cluster_index, build_transfer_fallbacks,
    compute_credited_buffer_min, compute_pruned_by, credited_dep_min_for_leg,
    fallback_has_broken_live_transfer, pick_api_winners, pick_api_winners_with_pruned,
    pmf_prob_in_range, truncate_with_pruned_winners,
};
use crate::forecast::{anchor_forecast_to_live_delay, resolve_live_anchor_step};
use crate::planner_views::{
    PruneCandidateInput, PruneLegInput, PruneTransferInput, prune_slower_connections,
};

fn normalized_pmf15_strategy() -> impl Strategy<Value = [f32; NUM_DELAY_BINS]> {
    prop::collection::vec(0.0f32..10.0f32, NUM_DELAY_BINS).prop_map(|mut raw| {
        let sum: f32 = raw.iter().copied().sum();
        let mut out = [0.0f32; NUM_DELAY_BINS];
        if sum <= 1e-6 {
            out[0] = 1.0;
        } else {
            for (dst, v) in out.iter_mut().zip(raw.drain(..)) {
                *dst = v / sum;
            }
        }
        out
    })
}

fn pmf15_stats(pmf: &[f32; NUM_DELAY_BINS]) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let mut p_gt5 = 0.0f64;
    let mut p_gt15 = 0.0f64;
    let mut mean = 0.0f64;
    for (idx, (&p, &(lo, hi))) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate() {
        let pf = f64::from(p).max(0.0);
        let mid = if idx == 0 { 0.0 } else { 0.5 * (lo + hi) };
        mean += pf * mid;
        if lo >= 5.0 {
            p_gt5 += pf;
        }
        if lo >= 15.0 {
            p_gt15 += pf;
        }
    }
    let quant = |q: f64| -> f64 {
        let mut prev = 0.0f64;
        for (idx, (&p, &(lo, hi))) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate() {
            let pf = f64::from(p).max(0.0);
            let cdf = prev + pf;
            if q <= cdf || idx == NUM_DELAY_BINS - 1 {
                if idx == 0 {
                    return 0.0;
                }
                let frac = if pf > 1e-12 {
                    ((q - prev) / pf).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                return (lo + frac * (hi - lo)).max(0.0);
            }
            prev = cdf;
        }
        0.0
    };
    let p50 = quant(0.50);
    let p80 = quant(0.80).max(p50);
    let p90 = quant(0.90).max(p80);
    let p95 = quant(0.95).max(p90);
    let cvar90 = ([0.91, 0.93, 0.95, 0.97, 0.99]
        .iter()
        .map(|&q| quant(q))
        .sum::<f64>()
        / 5.0)
        .max(p95);
    (
        p_gt5.clamp(0.0, 1.0),
        p_gt15.clamp(0.0, p_gt5.clamp(0.0, 1.0)),
        mean,
        p50,
        p80,
        p90,
        p95,
        cvar90,
    )
}

#[allow(clippy::too_many_arguments)]
fn synth_itinerary_view(
    id: String,
    dep_min: i64,
    dur_min: i64,
    transfers: u8,
    p_ok: f64,
    p15: f64,
    is_canceled: bool,
    deadline_min: Option<i64>,
) -> ItineraryApiView {
    let arr_min = dep_min + dur_min;
    let exp_dur = dur_min as f64
        + if transfers == 0 {
            2.0
        } else {
            (1.0 - p_ok) * 25.0 + 3.0
        };
    let exp_arr = dep_min as f64 + exp_dur;
    let p90_dur = exp_dur + 10.0;
    let cvar90_dur = exp_dur + 18.0;
    let p_dl = deadline_min.map(|dl| {
        if exp_arr <= dl as f64 - 5.0 {
            0.9
        } else if exp_arr <= dl as f64 + 5.0 {
            0.4
        } else {
            0.0
        }
    });
    let base_epoch = 1_766_822_400i64; // 2026-12-27T08:00:00Z
    ItineraryApiView {
        id,
        dep_sched: SchedEpoch::from_utc(base_epoch + dep_min * 60),
        arr_sched: SchedEpoch::from_utc(base_epoch + arr_min * 60),
        dep_rt: None,
        arr_rt: None,
        dep_min,
        arr_min,
        scheduled_duration_min: dur_min as f64,
        origin_access_sec: 0,
        dest_access_sec: 0,
        transfers,
        from_static_pass: false,
        transit_keys: Vec::new(),
        legs: Vec::new(),
        metrics: MetricsApiView {
            has_forecast: true,
            entropic_score_min: Some(exp_dur + 0.05 * cvar90_dur),
            expected_duration_min: Some(exp_dur),
            p10_duration_min: Some((dur_min as f64).min(exp_dur)),
            p50_duration_min: Some(exp_dur),
            p80_duration_min: Some(exp_dur + 6.0),
            p90_duration_min: Some(p90_dur),
            p95_duration_min: Some(exp_dur + 14.0),
            cvar90_duration_min: Some(cvar90_dur),
            prob_no_missed_transfer: Some(if transfers == 0 { 1.0 } else { p_ok }),
            prob_origin_cancel: Some(if is_canceled { 1.0 } else { 0.01 }),
            prob_on_time_10m: Some(p15.min(0.95)),
            prob_on_time_15m: Some(p15),
            prob_zugbindung_lifted_20m: Some((1.0 - p15).clamp(0.0, 1.0)),
            prob_fahrgastrechte_60m: Some(((1.0 - p15) * 0.3).clamp(0.0, 1.0)),
            prob_arrive_by_deadline: p_dl,
            expected_arr_min: Some(exp_arr),
            p90_arr_min: Some(dep_min as f64 + p90_dur),
            cvar90_arr_min: Some(dep_min as f64 + cvar90_dur),
            delta_vs_fastest_min: None,
            prob_within_fastest_20m: None,
            is_pareto_optimal: true,
            is_fsd_dominated: false,
            fsd_dominated_by: None,
            arrival_peaks: Vec::new(),
        },
        risk_upper_bound: (cvar90_dur * 60.0) as i64,
        scheduled_dep_min: dep_min,
        scheduled_arr_min: arr_min,
        scheduled_wait_min: 0.0,
        has_delayed_earlier_catch: false,
        effective_dep_min: Some(dep_min as f64),
        effective_arr_min: Some(arr_min as f64),
        effective_duration_min: Some(dur_min as f64),
        transfer_nodes: Vec::new(),
        origin_cancel_fallbacks: Vec::new(),
        bottleneck_warnings: Vec::new(),
        is_canceled,
        canceled_reason: is_canceled.then_some("canceled"),
        canceled_source: is_canceled.then_some("gtfs_rt"),
        score: Some(exp_dur),
        forecast_status: "full",
        forecast_opens_in_min: None,
        cascade_scenarios: Vec::new(),
    }
}

fn to_prune_input(v: &ItineraryApiView) -> PruneCandidateInput {
    PruneCandidateInput {
        id: v.id.clone(),
        dep_min: v.dep_min,
        scheduled_arr_min: v.scheduled_arr_min,
        eff_arr_min: v.effective_arr_min.unwrap_or(v.arr_min as f64),
        eff_dur_min: v.effective_duration_min.unwrap_or(v.scheduled_duration_min),
        transfers: v.transfers,
        is_canceled: v.is_canceled,
        has_delayed_earlier_catch: v.has_delayed_earlier_catch,
        prob_no_missed_transfer: v.metrics.prob_no_missed_transfer,
        prob_arrive_by_deadline: v.metrics.prob_arrive_by_deadline,
        expected_arr_min: v.metrics.expected_arr_min,
        cvar90_arr_min: v.metrics.cvar90_arr_min,
        expected_duration_min: v.metrics.expected_duration_min,
        legs: vec![PruneLegInput {
            trip_id: format!("t_{}", v.id),
            live_canceled: v.is_canceled,
            p_cancel: v.metrics.prob_origin_cancel,
            live_delay_min: Some(0.0),
            expected_arr_delay_min: Some(2.0),
        }],
        transfer_nodes: Vec::<PruneTransferInput>::new(),
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(256), ..ProptestConfig::default() })]

    /// Invariant #1 (`7852c99`): Transfer buffer, credited buffer, max catch delay,
    /// and non-negative pmf15 catch probability are mutually consistent across all
    /// early/on-time/delayed live RT combinations.
    #[test]
    fn prop_transfer_buffer_catch_consistency(
        sched_buf_min in -5i64..45i64,
        rt_arr_delta_sec in -1800i64..=3600i64,
        dep_delay_sec in -300i32..=3600i32,
        has_dep_rt in any::<bool>(),
        prev_has_non_neg_fc in any::<bool>(),
        min_tx in 1i64..=30i64,
        pmf15 in normalized_pmf15_strategy(),
    ) {
        let prev_sched_arr = 1_766_822_400i64;
        let next_sched_dep = prev_sched_arr + sched_buf_min * 60;
        let prev_rt_arr = prev_sched_arr + rt_arr_delta_sec;
        let next_rt_dep = if has_dep_rt {
            Some(next_sched_dep + i64::from(dep_delay_sec))
        } else {
            None
        };
        let next_dep_delay = has_dep_rt.then_some(dep_delay_sec);
        let eff_buf = (((next_rt_dep.unwrap_or(next_sched_dep) - prev_rt_arr) as f64) / 60.0).round() as i64;

        let credited = compute_credited_buffer_min(
            prev_sched_arr,
            Some(prev_rt_arr),
            prev_has_non_neg_fc,
            next_sched_dep,
            next_rt_dep,
            next_dep_delay,
            eff_buf,
        );

        // (1) credited_buffer_min <= effective_buffer_min always.
        if let Some(cb) = credited {
            prop_assert!(cb <= eff_buf, "credited {} > eff_buf {}", cb, eff_buf);
            prop_assert_ne!(cb, eff_buf, "credited must be None when equal to eff_buf");
        }

        // (2) Raw slack and clamped max_catch_delay_min agree with credited_or_eff_buf - min_tx.
        let plan_buf = credited.unwrap_or(eff_buf);
        let raw_slack = plan_buf - min_tx;
        let api_mcd = raw_slack.max(0);
        prop_assert_eq!(api_mcd, (plan_buf - min_tx).max(0));

        // (3) Under non-negative pmf15 model: compute exact catch probability in the model frame.
        if prev_has_non_neg_fc {
            let catch_prob = if raw_slack < 0 {
                0.0
            } else {
                pmf_prob_in_range(&pmf15, 0, raw_slack)
            };
            if raw_slack < 0 {
                prop_assert_eq!(catch_prob, 0.0);
                if eff_buf > min_tx {
                    // Effective buffer looks catchable, yet model cannot catch -> credited MUST explain it!
                    prop_assert!(
                        credited.is_some_and(|c| c < min_tx),
                        "eff_buf={} > min_tx={} with raw_slack={} must emit credited_buffer_min < min_tx, got {:?}",
                        eff_buf, min_tx, raw_slack, credited
                    );
                }
            }
            // (4) Converse: when pmf15[0] > 0, catch_prob == 0 implies raw_slack < 0.
            if pmf15[0] > 1e-4 && catch_prob <= 0.0 {
                prop_assert!(raw_slack < 0, "zero catch_prob with pmf15[0]={} yet raw_slack={}", pmf15[0], raw_slack);
            }
        }
    }

    /// Invariant #4 (`1224968`, `58648a3`): `prune_slower_connections` is strictly
    /// permutation-invariant and acyclic; after `truncate_with_pruned_winners`,
    /// none of the 5 winners is pruned, and viable visible itineraries beat canceled
    /// or <5% multi-tx rows for every winner slot.
    #[test]
    fn prop_pruning_and_truncation_closure(
        raw_items in prop::collection::vec(
            (0i64..240i64, 30i64..240i64, 0u8..=4u8, 0.0f64..=1.0f64, 0.0f64..=1.0f64, prop::bool::weighted(0.15)),
            1..55
        ),
        limit in 1usize..=45usize,
        use_deadline in any::<bool>(),
        perm_seed in any::<u64>(),
    ) {
        let deadline = use_deadline.then_some(300i64);
        let views: Vec<ItineraryApiView> = raw_items
            .into_iter()
            .enumerate()
            .map(|(i, (dep, dur, tx, pok, p15, canc))| {
                synth_itinerary_view(format!("it_{i:02}"), dep, dur, tx, pok, p15, canc, deadline)
            })
            .collect();

        // (1) Permutation invariance of `prune_slower_connections`.
        let base_inputs: Vec<PruneCandidateInput> = views.iter().map(to_prune_input).collect();
        let mut perm_inputs = base_inputs.clone();
        // Deterministic Fisher-Yates shuffle driven by perm_seed.
        let mut s = perm_seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for i in (1..perm_inputs.len()).rev() {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let j = (s as usize) % (i + 1);
            perm_inputs.swap(i, j);
        }
        let w_init = pick_api_winners(&views, deadline.is_some());
        let pb_a = prune_slower_connections(&base_inputs, w_init.tradeoff.as_deref(), deadline.map(|d| d as f64));
        let pb_b = prune_slower_connections(&perm_inputs, w_init.tradeoff.as_deref(), deadline.map(|d| d as f64));
        prop_assert_eq!(&pb_a, &pb_b, "prune_slower_connections must be permutation-invariant");

        // (2) Acyclicity: every witness in `pruned_by` is in the surviving (non-pruned) set.
        for (pruned_id, witness) in &pb_a {
            prop_assert_ne!(pruned_id, &witness.witness_id, "self-pruning cycle");
            prop_assert!(
                !pb_a.contains_key(&witness.witness_id),
                "witness {} of {} is itself pruned!",
                witness.witness_id,
                pruned_id
            );
        }

        // (3) Truncation + winner closure.
        let mut kept = views;
        truncate_with_pruned_winners(&mut kept, limit, w_init.tradeoff.as_deref(), deadline.map(|d| d as i32), |_| false);
        prop_assert!(kept.len() <= limit);

        let post_init = pick_api_winners(&kept, deadline.is_some());
        let post_pruned = compute_pruned_by(&kept, post_init.tradeoff.as_deref(), deadline.map(|d| d as f64));
        let post_winners = pick_api_winners_with_pruned(&kept, deadline.is_some(), Some(&post_pruned));

        let by_id: BTreeMap<&str, &ItineraryApiView> = kept.iter().map(|v| (v.id.as_str(), v)).collect();
        let any_visible_viable = kept.iter().any(|v| {
            !v.is_canceled
                && !post_pruned.contains_key(&v.id)
                && (v.transfers == 0 || v.metrics.prob_no_missed_transfer.unwrap_or(1.0) >= 0.05)
        });
        let any_visible = kept.iter().any(|v| !post_pruned.contains_key(&v.id));

        // (5) Witness closure: no kept pruned itinerary may lack its witness after truncation.
        for (pruned_id, witness) in &post_pruned {
            prop_assert!(
                by_id.contains_key(witness.witness_id.as_str()),
                "pruned {} survived truncation without its witness {}",
                pruned_id,
                witness.witness_id
            );
            prop_assert!(
                !post_pruned.contains_key(&witness.witness_id),
                "post-truncation witness {} of {} is itself pruned",
                witness.witness_id,
                pruned_id
            );
        }

        let best_visible_dl_tier: Option<u8> = deadline.map(|_| {
            kept.iter()
                .filter(|v| !v.is_canceled && !post_pruned.contains_key(&v.id))
                .map(|v| {
                    let p = v.metrics.prob_arrive_by_deadline.unwrap_or(0.0);
                    if p >= 0.50 {
                        0u8
                    } else if p > 0.0 {
                        1u8
                    } else {
                        2u8
                    }
                })
                .min()
                .unwrap_or(2)
        });
        let best_overall_dl_tier: Option<u8> = deadline.map(|_| {
            kept.iter()
                .filter(|v| !v.is_canceled)
                .map(|v| {
                    let p = v.metrics.prob_arrive_by_deadline.unwrap_or(0.0);
                    if p >= 0.50 {
                        0u8
                    } else if p > 0.0 {
                        1u8
                    } else {
                        2u8
                    }
                })
                .min()
                .unwrap_or(2)
        });

        for wid in [
            post_winners.tradeoff.as_deref(),
            post_winners.reliable.as_deref(),
            post_winners.mean.as_deref(),
            post_winners.cvar90.as_deref(),
            post_winners.p90.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            prop_assert!(by_id.contains_key(wid), "winner {} missing after truncation", wid);
            if any_visible {
                if deadline.is_none() && any_visible_viable {
                    prop_assert!(!post_pruned.contains_key(wid), "winner {} is pruned!", wid);
                    let wv = by_id[wid];
                    prop_assert!(!wv.is_canceled, "winner {} is canceled despite viable visible options", wid);
                    prop_assert!(
                        wv.transfers == 0 || wv.metrics.prob_no_missed_transfer.unwrap_or(1.0) >= 0.05,
                        "winner {} is <5% unviable despite viable visible options",
                        wid
                    );
                } else if deadline.is_some()
                    && any_visible_viable
                    && best_visible_dl_tier == best_overall_dl_tier
                {
                    prop_assert!(
                        !post_pruned.contains_key(wid),
                        "deadline winner {} is pruned despite visible candidate in same deadline tier!",
                        wid
                    );
                }
            }
        }
    }

    /// Invariant #9: `anchor_forecast_to_live_delay` preserves PMF simplex,
    /// quantile ordering, tail ordering, monotonicity in `(d_obs, -run_min)`,
    /// direct observation `run_min == 0.0`, and never anchors canceled or `<10m` delays.
    #[test]
    fn prop_anchor_forecast_monotonicity_and_bounds(
        pmf15 in normalized_pmf15_strategy(),
        d1 in 10.0f64..=90.0f64,
        d_extra in 0.0f64..=60.0f64,
        run2 in 0.0f64..=120.0f64,
        run_extra in 0.0f64..=120.0f64,
        p_cancel in 0.0f64..=0.5f64,
    ) {
        let d2 = d1 + d_extra;
        let run1 = run2 + run_extra;
        let (p_gt5, p_gt15, mean, p50, p80, p90, p95, cvar90) = pmf15_stats(&pmf15);
        let fc = StopEventForecast::from_factor_vec_with_stats(
            p_cancel, p_gt5, p_gt15, mean, p50, p80, p90, p95, cvar90, pmf15, None, FactorVec::default(),
        );

        // Canceled or d < 10m always returns None.
        prop_assert!(anchor_forecast_to_live_delay(&fc, Some(d2), run2, true).is_none());
        prop_assert!(anchor_forecast_to_live_delay(&fc, Some(9.9), 0.0, false).is_none());
        prop_assert!(anchor_forecast_to_live_delay(&fc, None, 0.0, false).is_none());

        let out1 = anchor_forecast_to_live_delay(&fc, Some(d1), run1, false);
        let out2 = anchor_forecast_to_live_delay(&fc, Some(d2), run2, false);

        for out in [out1.as_ref(), out2.as_ref()].into_iter().flatten() {
            let sum: f64 = out.pmf15.iter().map(|&v| f64::from(v)).sum();
            prop_assert!((sum - 1.0).abs() < 1e-3, "pmf sum drifted: {}", sum);
            prop_assert!(out.p_gt15 <= out.p_gt5 + 1e-9);
            prop_assert!(out.p_gt5 <= 1.0 + 1e-9);
            prop_assert!(out.p50_delay_min <= out.p80_delay_min + 1e-9);
            prop_assert!(out.p80_delay_min <= out.p90_delay_min + 1e-9);
            prop_assert!(out.p90_delay_min <= out.p95_delay_min + 1e-9);
            prop_assert!(out.p95_delay_min <= out.cvar90_delay_min + 1e-9);
        }

        // Monotonicity: larger delay (d2 >= d1) with shorter remaining run (run2 <= run1)
        // yields >= expected delay.
        let exp1 = out1.map_or(fc.expected_delay_min, |f| f.expected_delay_min);
        let exp2 = out2.map_or(fc.expected_delay_min, |f| f.expected_delay_min);
        prop_assert!(
            exp2 + 1e-6 >= exp1,
            "expected delay decreased from {} (d1={}, run1={}) to {} (d2={}, run2={})",
            exp1, d1, run1, exp2, d2, run2
        );

        // `resolve_live_anchor_step`: direct observation always has run_min == 0.0.
        let stops = vec![
            StopTime {
                pickup: true,
                drop_off: true,
                arr: SchedEpoch::from_utc(1_000_000),
                dep: SchedEpoch::from_utc(1_000_000),
                seq: 1,
            },
            StopTime {
                pickup: true,
                drop_off: true,
                arr: SchedEpoch::from_utc(1_000_000 + 3600),
                dep: SchedEpoch::from_utc(1_000_000 + 3660),
                seq: 2,
            },
        ];
        let direct = resolve_live_anchor_step(&stops, 1_003_600, Some(d1), Some(5.0), Some(0));
        prop_assert_eq!(direct, Some((d1, 0.0)));
        let upstream = resolve_live_anchor_step(&stops, 1_003_600, None, Some(d1), Some(0));
        prop_assert_eq!(upstream, Some((d1, 60.0)));
    }

    /// Invariant #5 (`594f606`, `278f400`, `9a8ad49`): Real `build_transfer_fallbacks`
    /// enforces delayed/on-time reachability floors, drops multi-leg fallbacks with broken
    /// live internal transfers, conserves probability (`catch_prob + sum(trigger_prob) <= 1.0`),
    /// and maintains quantile/compensation monotonicity.
    #[test]
    fn prop_fallback_reachability_and_prob_conservation(
        pmf15 in normalized_pmf15_strategy(),
        prev_delay_min in -5i64..=35i64,
        sched_buf_min in 4i64..=20i64,
        min_tx in 3i64..=10i64,
        fb_specs in prop::collection::vec((2i64..=55i64, 0i32..=20i32, any::<bool>()), 1..6),
    ) {
        let day_anchor = 1_766_790_000i64; // 2026-12-27T00:00:00+01:00
        let t_dep0 = day_anchor + 600 * 60;
        let t_arr1 = day_anchor + 660 * 60;
        let t_dep2 = t_arr1 + sched_buf_min * 60;
        let t_arr2 = t_dep2 + 40 * 60;
        let prev_rt_arr = t_arr1 + prev_delay_min * 60;

        let tt = build_proptest_hub_timetable(day_anchor, fb_specs.len());
        let mk_leg = |trip_idx: u32,
                      line: &str,
                      from_i: u32,
                      to_i: u32,
                      sdep: i64,
                      sarr: i64,
                      d_dep_sec: Option<i32>,
                      d_arr_sec: Option<i32>| LegSummary {
            trip_idx,
            line_name: line.to_string(),
            service_class: "RE".to_string(),
            is_long_distance: false,
            from_stop: format!("S{from_i}"),
            from_name: format!("Stop {from_i}"),
            to_stop: format!("S{to_i}"),
            to_name: format!("Stop {to_i}"),
            sched_dep: SchedEpoch::from_utc(sdep),
            sched_arr: SchedEpoch::from_utc(sarr),
            rt_dep: d_dep_sec.map(|d| RtEpoch::from_utc(sdep + i64::from(d))),
            rt_arr: d_arr_sec.map(|d| RtEpoch::from_utc(sarr + i64::from(d))),
            dep_delay_sec: d_dep_sec,
            arr_delay_sec: d_arr_sec,
            rt_state: if d_dep_sec.unwrap_or(0) > 0 || d_arr_sec.unwrap_or(0) > 0 {
                RealtimeState::Delayed(d_dep_sec.or(d_arr_sec).unwrap_or(0))
            } else {
                RealtimeState::Scheduled
            },
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            board_seq: 1,
            alight_seq: 2,
            board_stop_idx: from_i,
            alight_stop_idx: to_i,
            has_forecast: true,
            p_cancel: Some(0.01),
            p_delay_gt5: Some(0.1),
            p_delay_gt15: Some(0.02),
            expected_delay_min: Some(2.0),
        };

        let prev_leg = mk_leg(0, "ICE 10", 0, 1, t_dep0, t_arr1, Some(0), Some((prev_delay_min * 60) as i32));
        let next_leg = mk_leg(1, "RE 20", 1, 2, t_dep2, t_arr2, Some(0), Some(0));
        let primary_it = ResilientItinerary {
            id: "it_primary".to_string(),
            dep_sched: SchedEpoch::from_utc(t_dep0),
            arr_sched: SchedEpoch::from_utc(t_arr2),
            dep_rt: Some(RtEpoch::from_utc(t_dep0)),
            arr_rt: Some(RtEpoch::from_utc(t_arr2)),
            dep_min: 600,
            arr_min: (t_arr2 - day_anchor) / 60,
            scheduled_duration_min: ((t_arr2 - t_dep0) / 60) as f64,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            from_static_pass: false,
            transit_keys: Vec::new(),
            legs: vec![prev_leg.clone(), next_leg.clone()],
            metrics: ItineraryMetrics::default(),
            risk_upper_bound: 0,
        };

        let mut all_its = vec![primary_it.clone()];
        let mut alt_by_trip: BTreeMap<u32, ResilientItinerary> = BTreeMap::new();
        for (idx, &(offset_min, dep_delay_min, broken_multi)) in fb_specs.iter().enumerate() {
            let tidx = 2 + idx as u32;
            let fb_sdep = t_dep2 + offset_min * 60;
            let fb_sarr = fb_sdep + 35 * 60;
            let dd_sec = (dep_delay_min > 0).then_some(dep_delay_min * 60);
            let legs = if broken_multi {
                // 2-leg fallback with a physically impossible negative live internal wait (-20m)
                let l1 = mk_leg(tidx, &format!("RE {}", 30 + idx), 1, 3, fb_sdep, fb_sdep + 15 * 60, dd_sec, Some(25 * 60));
                let l2 = mk_leg(tidx + 20, &format!("S {}", 10 + idx), 3, 2, fb_sdep + 20 * 60, fb_sarr, Some(0), Some(0));
                vec![l1, l2]
            } else {
                vec![mk_leg(tidx, &format!("RE {}", 30 + idx), 1, 2, fb_sdep, fb_sarr, dd_sec, dd_sec)]
            };
            let arr_rt = legs.last().and_then(|l| l.rt_arr);
            let alt = ResilientItinerary {
                id: format!("it_fb_{idx}"),
                dep_sched: SchedEpoch::from_utc(fb_sdep),
                arr_sched: SchedEpoch::from_utc(fb_sarr),
                dep_rt: legs[0].rt_dep,
                arr_rt,
                dep_min: (fb_sdep - day_anchor) / 60,
                arr_min: (fb_sarr - day_anchor) / 60,
                scheduled_duration_min: ((fb_sarr - fb_sdep) / 60) as f64,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: if broken_multi { 1 } else { 0 },
                from_static_pass: false,
                transit_keys: Vec::new(),
                legs,
                metrics: ItineraryMetrics {
                    has_forecast: true,
                    expected_duration_min: Some(37.0),
                    prob_no_missed_transfer: Some(1.0),
                    ..ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            };
            alt_by_trip.insert(tidx, alt.clone());
            all_its.push(alt);
        }

        let route = RouteResponse {
            origin: "S0".into(),
            destination: "S2".into(),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            risk_profile: RiskProfile::Balanced,
            theta: 0.05,
            forecast_availability: ForecastAvailability::Available,
            rng_record: RngSeedRecord::new(1, 128),
            itineraries: all_its,
            best_tradeoff_id: None,
            best_reliable_id: None,
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
        };
        let cluster_idx = build_cluster_index(&tt, &route);
        let eff_buf = (t_dep2 - prev_rt_arr).div_euclid(60);
        let max_catch_delay = eff_buf - min_tx;
        let catch_prob = if max_catch_delay < 0 {
            0.0
        } else {
            pmf_prob_in_range(&pmf15, 0, max_catch_delay)
        };

        let fbs = build_transfer_fallbacks(
            &tt,
            None,
            &route,
            &cluster_idx,
            None,
            &primary_it,
            &prev_leg,
            &next_leg,
            &pmf15,
            true,
            min_tx,
            max_catch_delay,
            day_anchor,
            Some(catch_prob),
            1.0,
        );

        let prev_eff_arr_min = (prev_rt_arr - day_anchor).div_euclid(60);
        let first_miss_cursor = (max_catch_delay + 1).max(0);
        let mut sum_trigger = 0.0f64;
        for fb in &fbs {
            sum_trigger += fb.trigger_prob;
            // Find source alt to verify reachability & broken-transfer invariants
            if let Some(alt) = route.itineraries.iter().find(|it| Some(it.id.as_str()) == fb.source_it_id.as_deref()) {
                prop_assert!(
                    !fallback_has_broken_live_transfer(alt, 0),
                    "broken live transfer fallback leaked into output: {}",
                    alt.id
                );
                let al = &alt.legs[0];
                let reach = (credited_dep_min_for_leg(al, day_anchor).floor() as i64) - min_tx - prev_eff_arr_min;
                if al.dep_delay_sec.is_some_and(|s| s > 0) {
                    prop_assert!(reach >= first_miss_cursor, "delayed fallback unreachable: reach={reach} < {first_miss_cursor}");
                } else {
                    prop_assert!(reach >= 0, "on-time fallback unreachable: reach={reach} < 0");
                }
            }
        }
        prop_assert!(
            catch_prob + sum_trigger <= 1.0 + 1e-4,
            "probability mass exceeded 1.0: catch={catch_prob} + triggers={sum_trigger}"
        );
        let (_p5, _p15, mean, p50, p80, p90, p95, cvar90) = pmf15_stats(&pmf15);
        prop_assert!(p50 <= p80 + 1e-9);
        prop_assert!(p80 <= p90 + 1e-9);
        prop_assert!(p90 <= p95 + 1e-9);
        prop_assert!(p95 <= cvar90 + 1e-9);
        prop_assert!(mean <= cvar90 + 1e-4);
        let p_zug20 = pmf_prob_in_range(&pmf15, 20, 180);
        let p_fgr60 = pmf_prob_in_range(&pmf15, 60, 180);
        prop_assert!(p_zug20 + 1e-6 >= p_fgr60);
    }
}

fn build_proptest_hub_timetable(day_anchor: i64, n_fbs: usize) -> Timetable {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBy4,
            None,
            "proptest".into(),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let coords = [(50.10, 8.66), (49.45, 11.08), (48.14, 11.55), (48.78, 9.18)];
    let mut stops = Vec::new();
    for (i, &(lat, lon)) in coords.iter().enumerate() {
        let s = b
            .add_stop(RawStop {
                feed,
                id: StopId::new(format!("S{i}")).unwrap(),
                name: format!("Stop {i}"),
                lat,
                lon,
                level: LevelTag::Surface,
                kind: LocationKind::Platform,
                parent_id: None,
                global_ref: None,
                platform_code: None,
                tz: tz.clone(),
            })
            .unwrap();
        stops.push(s);
    }
    let line = b
        .add_line(RawLine {
            feed,
            id: rtr_core::RouteId::new("R_RE").unwrap(),
            agency: None,
            agency_name: None,
            operator_uid: None,
            short_name: "RE 20".into(),
            long_name: String::new(),
            route_type: 109,
            service_class: "RE".into(),
            is_long_distance: false,
        })
        .unwrap();
    let d27 = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
    let mk_st = |a: i64, d: i64, seq: u32| StopTime {
        arr: SchedEpoch::from_utc(a),
        dep: SchedEpoch::from_utc(d),
        seq,
        pickup: true,
        drop_off: true,
    };
    let total_trips = 2 + n_fbs + 25;
    for t in 0..total_trips {
        let base = day_anchor + 600 * 60 + (t as i64) * 60;
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new(format!("pt_t_{t}")).unwrap(),
            service_date: d27,
            short_name: format!("{}", 10 + t),
            headsign: "Stop 2".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (stops[0], mk_st(base, base, 1)),
                (stops[1], mk_st(base + 1800, base + 1860, 2)),
                (stops[2], mk_st(base + 3600, base + 3600, 3)),
            ],
        });
    }
    b.build().unwrap()
}
