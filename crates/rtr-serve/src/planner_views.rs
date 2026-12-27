//! Server-side Planner pruning (`pruned_by`) and Connection Detail cascade
//! scenario builder (`cascade_scenarios`), keeping Planner pagination strictly
//! order-independent and backed by golden snapshot tests.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Reason an itinerary is hidden under DB-style "Fastest connections" pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PruneReason {
    Overtaken,
    Slower,
}

/// Witness entry naming the faster/dominating itinerary that hides a row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrunedWitnessView {
    pub witness_id: String,
    pub reason: PruneReason,
}

/// Compact transfer-buffer view used by [`prune_slower_connections`].
#[derive(Debug, Clone)]
pub struct PruneTransferInput {
    pub effective_buffer_min: Option<i64>,
    pub scheduled_buffer_min: i64,
    pub floor_walk_min: Option<i64>,
    pub min_transfer_min: i64,
    pub catch_prob: Option<f64>,
    pub top_fallback_trip_id: Option<String>,
}

/// Compact leg view used by [`prune_slower_connections`].
#[derive(Debug, Clone)]
pub struct PruneLegInput {
    pub trip_id: String,
    pub live_canceled: bool,
    pub p_cancel: Option<f64>,
    pub live_delay_min: Option<f64>,
    pub expected_arr_delay_min: Option<f64>,
}

/// Order-independent input record for [`prune_slower_connections`].
#[derive(Debug, Clone)]
pub struct PruneCandidateInput {
    pub id: String,
    pub dep_min: i64,
    pub scheduled_arr_min: i64,
    pub eff_arr_min: f64,
    pub eff_dur_min: f64,
    pub transfers: u8,
    pub is_canceled: bool,
    pub has_delayed_earlier_catch: bool,
    pub prob_no_missed_transfer: Option<f64>,
    pub prob_arrive_by_deadline: Option<f64>,
    pub expected_arr_min: Option<f64>,
    pub cvar90_arr_min: Option<f64>,
    pub expected_duration_min: Option<f64>,
    pub legs: Vec<PruneLegInput>,
    pub transfer_nodes: Vec<PruneTransferInput>,
}

/// Server-side port of `pruneSlowerConnections`.
///
/// Always sorts active rows in strict reverse chronological order before
/// evaluating witnesses, guaranteeing 100% order-independent pagination.
pub fn prune_slower_connections(
    items: &[PruneCandidateInput],
    best_tradeoff_id: Option<&str>,
    deadline_min: Option<f64>,
) -> BTreeMap<String, PrunedWitnessView> {
    let mut hidden_by: BTreeMap<String, PrunedWitnessView> = BTreeMap::new();

    // Collapse dead duplicate itineraries that share the exact same canceled first leg
    // (dep_min, leg0.trip_id). Keep the single best representative per canceled departure;
    // rows whose first leg still runs (downstream cancellation) are never collapsed.
    let mut canc_by_origin: BTreeMap<(i64, &str), Vec<&PruneCandidateInput>> = BTreeMap::new();
    for it in items {
        if !it.is_canceled {
            continue;
        }
        if let Some(l0) = it.legs.first()
            && l0.live_canceled
            && !l0.trip_id.is_empty()
        {
            canc_by_origin
                .entry((it.dep_min, l0.trip_id.as_str()))
                .or_default()
                .push(it);
        }
    }
    for mut grp in canc_by_origin.into_values() {
        if grp.len() < 2 {
            continue;
        }
        grp.sort_by(|a, b| {
            let a_best = best_tradeoff_id == Some(a.id.as_str());
            let b_best = best_tradeoff_id == Some(b.id.as_str());
            b_best
                .cmp(&a_best)
                .then_with(|| a.transfers.cmp(&b.transfers))
                .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
                .then_with(|| a.id.cmp(&b.id))
        });
        if let Some((winner, dups)) = grp.split_first() {
            for dup in dups {
                hidden_by.insert(
                    dup.id.clone(),
                    PrunedWitnessView {
                        witness_id: winner.id.clone(),
                        reason: PruneReason::Overtaken,
                    },
                );
            }
        }
    }

    let active: Vec<&PruneCandidateInput> = items.iter().filter(|x| !x.is_canceled).collect();
    if active.is_empty() {
        return hidden_by;
    }

    let dl_active = deadline_min.is_some()
        && active
            .iter()
            .any(|x| x.prob_arrive_by_deadline.unwrap_or(0.0) >= 0.05);

    let ok_prob = |x: &PruneCandidateInput| -> f64 {
        if x.transfers == 0 {
            1.0
        } else {
            x.prob_no_missed_transfer.unwrap_or(0.0)
        }
    };
    let exp_arr_of =
        |x: &PruneCandidateInput| -> f64 { x.expected_arr_min.unwrap_or(x.eff_arr_min) };
    let cvar_arr_of =
        |x: &PruneCandidateInput| -> f64 { x.cvar90_arr_min.unwrap_or(exp_arr_of(x)) };
    let exp_dur_of =
        |x: &PruneCandidateInput| -> f64 { x.expected_duration_min.unwrap_or(x.eff_dur_min) };

    let is_unviable = |x: &PruneCandidateInput| -> bool {
        x.transfers > 0 && x.prob_no_missed_transfer.is_some_and(|p| p < 0.05)
    };
    let mut desc = active;
    desc.sort_by(|a, b| {
        b.dep_min
            .cmp(&a.dep_min)
            .then_with(|| is_unviable(a).cmp(&is_unviable(b)))
            .then_with(|| a.transfers.cmp(&b.transfers))
            .then_with(|| exp_arr_of(a).total_cmp(&exp_arr_of(b)))
            .then_with(|| cvar_arr_of(a).total_cmp(&cvar_arr_of(b)))
            .then_with(|| ok_prob(b).total_cmp(&ok_prob(a)))
            .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut kept_desc: Vec<&PruneCandidateInput> = Vec::with_capacity(desc.len());

    // Evaluates whether same-minute sibling `b` dominates `a` via Check 1
    // (same_min_dup / same_min_strict_dom / same_min_stoch_dom / same_min_fb_dom).
    let same_min_dominated_by = |a: &PruneCandidateInput, b: &PruneCandidateInput| -> bool {
        if a.dep_min != b.dep_min {
            return false;
        }
        let p_dl_a = a.prob_arrive_by_deadline.unwrap_or(0.0);
        if dl_active && p_dl_a >= 0.1 && p_dl_a - b.prob_arrive_by_deadline.unwrap_or(0.0) >= 0.05 {
            return false;
        }
        let b_is_late_catch_over_normal =
            b.has_delayed_earlier_catch && !a.has_delayed_earlier_catch;
        if b_is_late_catch_over_normal {
            return false;
        }
        let arr_sched_diff = b.eff_arr_min - a.eff_arr_min;
        let arr_exp_diff = exp_arr_of(b) - exp_arr_of(a);
        let arr_cvar_diff = cvar_arr_of(b) - cvar_arr_of(a);
        let p_ok_a = ok_prob(a);
        let p_ok_b = ok_prob(b);
        let ok_gain = p_ok_a - p_ok_b;

        let same_min_dup = (is_unviable(a) || a.transfers >= b.transfers)
            && arr_sched_diff <= 2.0
            && arr_exp_diff <= 2.0
            && arr_cvar_diff <= 5.0
            && ok_gain < 0.1;
        // Same-minute strict Pareto dominance: prune slower, less-reliable,
        // >= transfer siblings even when a fallback/quantile artifact makes
        // their CVaR90 look >5m lower (e.g. a 0% 3-transfer detour whose
        // fallback lands on the faster sibling's own train). Keep genuine
        // viable tail hedges (`p_ok_a >= 0.05 && arr_cvar_diff > 15m`).
        let exp_dom_tol = if is_unviable(a) { 5.0 } else { 0.0 };
        let same_min_strict_dom = arr_sched_diff <= 0.0
            && arr_exp_diff <= exp_dom_tol
            && ok_gain <= 0.0
            && a.transfers >= b.transfers
            && (p_ok_a < 0.05 || arr_cvar_diff <= 15.0);
        // Same-minute stochastic dominance including fallbacks: a sibling `b`
        // departing at the same minute with a later *scheduled* arrival still
        // dominates `a` if its full recourse distribution (expected arrival,
        // CVaR90 tail, reliability, and transfer count) is at least as good.
        let a_has_fc = a.expected_arr_min.is_some()
            || (a.transfers > 0 && a.prob_no_missed_transfer.is_some());
        let b_has_fc = b.expected_arr_min.is_some()
            && (b.cvar90_arr_min.is_some() || a.cvar90_arr_min.is_none())
            && (b.transfers == 0 || b.prob_no_missed_transfer.is_some());
        let unviable_ghost_tol = if is_unviable(a) && !is_unviable(b) {
            3.0
        } else {
            0.5
        };
        let same_min_stoch_dom = !is_unviable(b)
            && (!a_has_fc || b_has_fc)
            && a.transfers >= b.transfers
            && arr_exp_diff <= unviable_ghost_tol
            && arr_cvar_diff <= 0.5
            && ok_gain <= 0.0
            && (arr_exp_diff < -0.5
                || arr_cvar_diff < -0.5
                || ok_gain < -0.05
                || a.transfers > b.transfers
                || (is_unviable(a) && !is_unviable(b)));
        // Exact structural fallback dominance: if `a` shares `dep_min` and
        // identical leg prefix `0..=k` with viable sibling `b` (`b.transfers <= a.transfers`,
        // `b.eff_arr_min <= a.eff_arr_min`), and `a` has 0% catch at transfer `k`
        // whose highest-probability fallback IS `b.legs[k + 1]`, then `a` is
        // strictly dominated by `b` regardless of deterministic fallback vs MC
        // estimator discrepancy (e.g. SCH->BON dep=731 IC 2087 0% -> MEX14).
        let same_min_fb_dom = !is_unviable(b)
            && arr_sched_diff <= 0.0
            && ok_gain <= 0.0
            && a.transfers >= b.transfers
            && a.transfer_nodes.iter().enumerate().any(|(k, tn)| {
                tn.catch_prob.is_some_and(|cp| cp <= 0.0)
                    && tn.top_fallback_trip_id.as_deref().is_some_and(|fb_tid| {
                        !fb_tid.is_empty()
                            && a.legs.len() > k + 1
                            && b.legs.len() > k + 1
                            && (0..=k).all(|j| {
                                a.legs.get(j).zip(b.legs.get(j)).is_some_and(|(la, lb)| {
                                    !la.trip_id.is_empty() && la.trip_id == lb.trip_id
                                })
                            })
                            && b.legs.get(k + 1).is_some_and(|lb| lb.trip_id == fb_tid)
                    })
            });

        same_min_dup || same_min_strict_dom || same_min_stoch_dom || same_min_fb_dom
    };

    // When a strictly more reliable same-minute sibling (`ok_prob(winner) - ok_prob(prev) >= 0.10`)
    // is evaluated later because of minor MC expected-arrival jitter (<=2m), retroactively prune
    // any earlier-kept noisy sibling it dominates and redirect dangling witness links to `winner`.
    let back_prune_same_min =
        |winner: &PruneCandidateInput,
         kept: &mut Vec<&PruneCandidateInput>,
         hidden: &mut BTreeMap<String, PrunedWitnessView>| {
            let p_ok_w = ok_prob(winner);
            let mut evicted_ids: Vec<String> = Vec::new();
            kept.retain(|prev| {
                if prev.dep_min != winner.dep_min
                    || prev.transfers < winner.transfers
                    || best_tradeoff_id == Some(prev.id.as_str())
                    || p_ok_w - ok_prob(prev) < 0.10
                {
                    return true;
                }
                if same_min_dominated_by(prev, winner) {
                    evicted_ids.push(prev.id.clone());
                    false
                } else {
                    true
                }
            });
            for ev_id in &evicted_ids {
                hidden.insert(
                    ev_id.clone(),
                    PrunedWitnessView {
                        witness_id: winner.id.clone(),
                        reason: PruneReason::Overtaken,
                    },
                );
            }
            if !evicted_ids.is_empty() {
                for w in hidden.values_mut() {
                    if evicted_ids.iter().any(|id| id == &w.witness_id) {
                        w.witness_id = winner.id.clone();
                    }
                }
            }
        };

    for a in desc {
        // Never prune the global best trade-off (including Check 1 same_min_dup /
        // stoch_overtake), so `best_tradeoff_id` always points to a visible itinerary.
        if best_tradeoff_id == Some(a.id.as_str()) {
            back_prune_same_min(a, &mut kept_desc, &mut hidden_by);
            kept_desc.push(a);
            continue;
        }
        let p_ok_a = ok_prob(a);
        let p_dl_a = a.prob_arrive_by_deadline.unwrap_or(0.0);
        let a_catchable = p_ok_a >= 0.05
            || (!a.transfer_nodes.is_empty()
                && !a
                    .legs
                    .iter()
                    .any(|l| l.live_canceled || l.p_cancel.unwrap_or(0.0) >= 0.95)
                && a.transfer_nodes.iter().enumerate().all(|(idx, tn)| {
                    let leg = a.legs.get(idx);
                    let eff_buf = tn.effective_buffer_min.unwrap_or(tn.scheduled_buffer_min) as f64;
                    let floor_walk = tn.floor_walk_min.unwrap_or(tn.min_transfer_min) as f64;
                    let live_d = leg.and_then(|l| l.live_delay_min).unwrap_or(0.0).max(0.0);
                    let extra_shift = (leg.and_then(|l| l.expected_arr_delay_min).unwrap_or(0.0)
                        - live_d)
                        .max(0.0);
                    eff_buf >= floor_walk && eff_buf - extra_shift >= -3.0
                }));

        let mut pruned: Option<PrunedWitnessView> = None;
        for b in &kept_desc {
            let dep_diff = (b.dep_min - a.dep_min) as f64;
            if dep_diff < 0.0 {
                continue;
            }
            let arr_sched_diff = b.eff_arr_min - a.eff_arr_min;
            let arr_exp_diff = exp_arr_of(b) - exp_arr_of(a);
            let arr_cvar_diff = cvar_arr_of(b) - cvar_arr_of(a);
            let p_ok_b = ok_prob(b);
            let ok_gain = p_ok_a - p_ok_b;
            let dur_sched_extra = a.eff_dur_min - b.eff_dur_min;

            // Guard 0: Arrive-by deadline protection
            if dl_active
                && p_dl_a >= 0.1
                && p_dl_a - b.prob_arrive_by_deadline.unwrap_or(0.0) >= 0.05
            {
                continue;
            }

            // Check 1: Strict / Stochastic overtake (no backup exemption)
            let b_is_late_catch_over_normal =
                b.has_delayed_earlier_catch && !a.has_delayed_earlier_catch;
            let block_stoch_overtake =
                (arr_sched_diff >= 15.0 && a_catchable) || b_is_late_catch_over_normal;
            let stoch_overtake = !block_stoch_overtake
                && dep_diff > 0.0
                && arr_exp_diff <= 2.0
                && arr_cvar_diff <= 5.0
                && ok_gain <= 0.03;
            if same_min_dominated_by(a, b) || stoch_overtake {
                pruned = Some(PrunedWitnessView {
                    witness_id: b.id.clone(),
                    reason: PruneReason::Overtaken,
                });
                break;
            }

            let max_backup_lead = (0.25 * exp_dur_of(b)).clamp(30.0, 45.0);
            let max_massive_lead = (0.5 * exp_dur_of(b)).clamp(60.0, 120.0);
            let is_direct_advantage = a.transfers == 0 && b.transfers >= 1 && dep_diff <= 20.0;
            let massive_stochastic_advantage = !is_unviable(a)
                && dep_diff <= max_massive_lead
                && (arr_cvar_diff >= 30.0
                    || arr_exp_diff >= 20.0
                    || (ok_gain >= 0.15 && (arr_exp_diff >= 5.0 || arr_cvar_diff >= 15.0)));
            let is_resilient_backup = massive_stochastic_advantage
                || (dep_diff <= max_backup_lead
                    && (ok_gain >= 0.15
                        || arr_cvar_diff >= 15.0
                        || arr_exp_diff >= 10.0
                        || is_direct_advantage
                        || b_is_late_catch_over_normal
                        || (ok_gain >= 0.05 && arr_exp_diff >= 3.0)
                        || (b.has_delayed_earlier_catch
                            && (ok_gain >= 0.05 || arr_exp_diff >= 5.0))));

            // Check 2: Scheduled arrival-wave overtake
            let near_arr_tol = if dep_diff >= 15.0 { 5.0 } else { 0.0 };
            if dep_diff > 0.0 && arr_sched_diff <= near_arr_tol && !is_resilient_backup {
                pruned = Some(PrunedWitnessView {
                    witness_id: b.id.clone(),
                    reason: PruneReason::Overtaken,
                });
                break;
            }

            // Check 3: Excessively slow non-overtaken detour
            let min_slow_extra = (0.2 * b.eff_dur_min).clamp(25.0, 45.0);
            let max_small_arr_gain = (0.35 * dep_diff).min(30.0);
            if dep_diff > 0.0
                && arr_sched_diff > near_arr_tol
                && dur_sched_extra >= min_slow_extra
                && arr_sched_diff <= max_small_arr_gain
                && arr_exp_diff <= max_small_arr_gain
                && !is_resilient_backup
            {
                pruned = Some(PrunedWitnessView {
                    witness_id: b.id.clone(),
                    reason: PruneReason::Slower,
                });
                break;
            }
        }

        if let Some(w) = pruned {
            hidden_by.insert(a.id.clone(), w);
        } else {
            back_prune_same_min(a, &mut kept_desc, &mut hidden_by);
            kept_desc.push(a);
        }
    }

    hidden_by
}

/// One segment in a server-computed cascade scenario timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadeSegView {
    pub a: f64,
    pub b: f64,
    pub l: usize,
    pub t: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dim: bool,
}

/// One wait/transfer connector in a server-computed cascade scenario timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadeWaitView {
    pub a: f64,
    pub b: f64,
    pub txt: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub err: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dim: bool,
}

/// Delay extension bar metadata for transfer-miss scenarios.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadeDelayExtView {
    pub a: f64,
    pub b: f64,
    pub min_delay: i64,
    pub missed_cuts: Vec<f64>,
}

/// Server-computed cascade scenario mirroring the Connection Detail view model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadeScenarioView {
    pub id: String,
    pub title: String,
    pub sub: String,
    pub prob_val: f64,
    pub prob: String,
    pub arr_min: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_arr_min: Option<i64>,
    pub total_dur_min: i64,
    pub delta: String,
    pub is_rare: bool,
    pub impact: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_min: Option<f64>,
    pub keep_prefix: usize,
    pub segs: Vec<CascadeSegView>,
    pub waits: Vec<CascadeWaitView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay_ext: Option<CascadeDelayExtView>,
}

#[derive(Debug, Clone)]
pub struct CascadeFallbackLegInput {
    pub trip_id: String,
    pub dep_min: i64,
    pub arr_min: i64,
    pub route_short: String,
    pub live_dep_delay_min: Option<f64>,
    pub live_arr_delay_min: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct CascadeFallbackInput {
    pub next_trip_id: String,
    pub next_route_short: String,
    pub next_dep_min: i64,
    pub next_eff_dep_min: f64,
    pub missed_route_short: String,
    pub missed_dep_min: i64,
    pub scheduled_final_arr_min: i64,
    pub expected_final_arr_min: f64,
    pub later_than_plan_min: i64,
    pub trigger_prob: f64,
    pub joint_prob: f64,
    pub min_trigger_delay_min: i64,
    pub max_trigger_delay_min: i64,
    pub expected_trigger_arr_min: f64,
    pub trigger_label: String,
    pub is_delayed_earlier_catch: bool,
    pub fallback_legs: Vec<CascadeFallbackLegInput>,
}

#[derive(Debug, Clone)]
pub struct CascadeTransferInput {
    pub station_name: String,
    pub scheduled_buffer_min: i64,
    pub effective_buffer_min: Option<i64>,
    pub min_transfer_min: i64,
    pub catch_prob: Option<f64>,
    pub fallbacks: Vec<CascadeFallbackInput>,
}

#[derive(Debug, Clone)]
pub struct CascadeLegInput {
    pub trip_id: String,
    pub route_short: String,
    pub eff_dep_min: f64,
    pub eff_arr_min: f64,
    pub live_canceled: bool,
    pub has_db_arr_delay: bool,
    pub p_cancel: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct CascadeItineraryInput {
    pub transfers: u8,
    pub scheduled_arr_min: i64,
    pub eff_dep_min: f64,
    pub eff_arr_min: f64,
    pub eff_dur_min: f64,
    pub expected_arr_min: Option<f64>,
    pub has_delayed_earlier_catch: bool,
    pub has_forecast: bool,
    pub forecast_status: String,
    pub prob_no_missed_transfer: Option<f64>,
    pub legs: Vec<CascadeLegInput>,
    pub transfer_nodes: Vec<CascadeTransferInput>,
    pub origin_cancel_fallbacks: Vec<CascadeFallbackInput>,
}

fn fmt_pct(x: f64) -> String {
    format!("{}%", (x.clamp(0.0, 1.0) * 100.0).round() as i64)
}

fn fmt_scenario_prob(jp: f64, known: bool) -> String {
    if !known {
        "—".to_string()
    } else if jp > 0.0 && jp < 0.005 {
        "<1%".to_string()
    } else {
        fmt_pct(jp)
    }
}

fn fmt_hhmm(mins: i64) -> String {
    let day_mod = mins.rem_euclid(1440);
    format!("{:02}:{:02}", day_mod / 60, day_mod % 60)
}

fn fmt_later(slip: i64) -> String {
    if slip == 0 {
        "Same time".to_string()
    } else if slip > 0 {
        format!("+{slip}m later")
    } else {
        format!("{}m earlier", slip.unsigned_abs())
    }
}

/// Server-side port of `buildCascadeScenarios`.
pub fn build_cascade_scenarios(it: &CascadeItineraryInput) -> Vec<CascadeScenarioView> {
    let plan_sched_arr = if it.has_delayed_earlier_catch {
        it.eff_arr_min.round() as i64
    } else {
        it.scheduled_arr_min
    };
    let is_single_direct_no_db = it.transfers == 0
        && it.legs.len() == 1
        && it
            .legs
            .first()
            .is_some_and(|l| !l.live_canceled && !l.has_db_arr_delay);
    let plan_exp_arr = if is_single_direct_no_db && let Some(ea) = it.expected_arr_min {
        ea.round() as i64
    } else {
        it.expected_arr_min.unwrap_or(it.eff_arr_min).round() as i64
    };
    let has_itin_fc = it.has_forecast || it.prob_no_missed_transfer.is_some();
    let has_cancel_fc = it.has_forecast
        || (it.legs.first().and_then(|l| l.p_cancel).is_some()
            && it.forecast_status != "beyond_horizon"
            && it.forecast_status != "completed");
    let prob_no_miss = if !has_itin_fc {
        None
    } else if it.transfers == 0 {
        Some(it.prob_no_missed_transfer.unwrap_or(1.0))
    } else {
        it.prob_no_missed_transfer
    };

    let mut scens = Vec::new();
    scens.push(CascadeScenarioView {
        id: "A".to_string(),
        title: "Plan A".to_string(),
        sub: if it.has_delayed_earlier_catch {
            "Live catch".to_string()
        } else {
            "On schedule".to_string()
        },
        prob_val: prob_no_miss.unwrap_or(0.0),
        prob: prob_no_miss.map_or_else(|| "—".to_string(), fmt_pct),
        arr_min: plan_sched_arr,
        exp_arr_min: ((plan_exp_arr - plan_sched_arr).abs() >= 2).then_some(plan_exp_arr),
        total_dur_min: it.eff_dur_min.round().max(1.0) as i64,
        delta: if it.has_delayed_earlier_catch {
            "Live plan".to_string()
        } else {
            "On plan".to_string()
        },
        is_rare: false,
        impact: if it.transfers > 0 {
            let names: Vec<&str> = it
                .transfer_nodes
                .iter()
                .map(|t| t.station_name.as_str())
                .collect();
            format!("Holds if you catch {}", names.join(" and "))
        } else {
            "Direct train to destination".to_string()
        },
        branch_min: None,
        keep_prefix: it.legs.len(),
        segs: it
            .legs
            .iter()
            .enumerate()
            .map(|(i, lg)| CascadeSegView {
                a: lg.eff_dep_min,
                b: lg.eff_arr_min,
                l: i,
                t: lg.route_short.clone(),
                dim: false,
            })
            .collect(),
        waits: it
            .transfer_nodes
            .iter()
            .enumerate()
            .filter_map(|(i, tn)| {
                let prev = it.legs.get(i)?;
                let next = it.legs.get(i + 1)?;
                let buf = tn.effective_buffer_min.unwrap_or(tn.scheduled_buffer_min);
                Some(CascadeWaitView {
                    a: prev.eff_arr_min,
                    b: next.eff_dep_min,
                    txt: format!("{buf}m"),
                    err: tn.catch_prob.is_some_and(|p| p < 0.5),
                    dim: false,
                })
            })
            .collect(),
        delay_ext: None,
    });

    if let Some(ocf) = it.origin_cancel_fallbacks.first()
        && !ocf.fallback_legs.is_empty()
    {
        let jp = ocf.joint_prob;
        let f_segs: Vec<CascadeSegView> = ocf
            .fallback_legs
            .iter()
            .enumerate()
            .map(|(k, fl)| CascadeSegView {
                a: fl.dep_min as f64,
                b: fl.arr_min as f64,
                l: k.min(3),
                t: fl.route_short.clone(),
                dim: false,
            })
            .collect();
        let sched_arr_m = ocf.scheduled_final_arr_min;
        let exp_arr_m = ocf.expected_final_arr_min.round() as i64;
        let Some(first_seg) = f_segs.first() else {
            return scens;
        };
        let mut f_waits = vec![CascadeWaitView {
            a: it.eff_dep_min,
            b: first_seg.a,
            txt: format!(
                "{}m wait",
                (first_seg.a - it.eff_dep_min).round().max(0.0) as i64
            ),
            err: true,
            dim: false,
        }];
        for w in f_segs.windows(2) {
            if let (Some(w0), Some(w1)) = (w.first(), w.get(1)) {
                f_waits.push(CascadeWaitView {
                    a: w0.b,
                    b: w1.a,
                    txt: format!("{}m", (w1.a - w0.b).round().max(0.0) as i64),
                    err: false,
                    dim: false,
                });
            }
        }
        scens.push(CascadeScenarioView {
            id: "C0".to_string(),
            title: format!("{} {}", ocf.next_route_short, fmt_hhmm(ocf.next_dep_min)),
            sub: "If cancelled".to_string(),
            prob_val: jp,
            prob: fmt_scenario_prob(jp, has_cancel_fc),
            arr_min: sched_arr_m,
            exp_arr_min: ((exp_arr_m - sched_arr_m).abs() >= 2).then_some(exp_arr_m),
            total_dur_min: (sched_arr_m as f64 - it.eff_dep_min).round().max(1.0) as i64,
            delta: fmt_later(ocf.later_than_plan_min),
            is_rare: has_cancel_fc && jp < 0.05,
            impact: ocf.trigger_label.clone(),
            branch_min: Some(it.eff_dep_min),
            keep_prefix: 0,
            segs: f_segs,
            waits: f_waits,
            delay_ext: None,
        });
    }

    for (ti, tn) in it.transfer_nodes.iter().enumerate() {
        let Some(inc_leg) = it.legs.get(ti) else {
            continue;
        };
        let missed_leg = it.legs.get(ti + 1);
        let mut sorted_fbs: Vec<(usize, &CascadeFallbackInput)> =
            tn.fallbacks.iter().enumerate().collect();
        sorted_fbs.sort_by(|a, b| a.1.next_eff_dep_min.total_cmp(&b.1.next_eff_dep_min));
        let miss_train_dep = sorted_fbs
            .first()
            .map(|(_, fb)| fb.missed_dep_min as f64)
            .or_else(|| missed_leg.map(|l| l.eff_dep_min))
            .unwrap_or(0.0);

        for (fi, &(orig_fi, fb)) in sorted_fbs.iter().enumerate() {
            if fb.fallback_legs.is_empty() {
                continue;
            }
            let jp = fb.joint_prob;
            let fb_eff_dep = fb.next_eff_dep_min;
            let prev_arr = inc_leg.eff_arr_min;
            let max_catch_tn = (tn.scheduled_buffer_min - tn.min_transfer_min).max(0);
            let is_cancel_fb =
                fb.is_delayed_earlier_catch && fb.max_trigger_delay_min <= max_catch_tn;
            let min_d = fb.min_trigger_delay_min;
            let mut segs: Vec<CascadeSegView> = it
                .legs
                .iter()
                .take(ti + 1)
                .enumerate()
                .map(|(k, lg)| CascadeSegView {
                    a: lg.eff_dep_min,
                    b: lg.eff_arr_min,
                    l: k,
                    t: lg.route_short.clone(),
                    dim: true,
                })
                .collect();
            let mut prev_tail_b = prev_arr;
            let mut tail_segs = Vec::with_capacity(fb.fallback_legs.len());
            for (k, fl) in fb.fallback_legs.iter().enumerate() {
                let is_live_later = k > 0
                    && fl.live_dep_delay_min.unwrap_or(0.0) > 0.0
                    && (fl.dep_min as f64) < prev_tail_b;
                let shift_live = (k == 0 && fb.is_delayed_earlier_catch) || is_live_later;
                let shift_dep = if shift_live {
                    fl.live_dep_delay_min.unwrap_or(0.0).max(0.0)
                } else {
                    0.0
                };
                let shift_arr = if shift_live {
                    fl.live_arr_delay_min
                        .or(fl.live_dep_delay_min)
                        .unwrap_or(0.0)
                        .max(0.0)
                } else {
                    0.0
                };
                let seg_a = if k == 0 && fb.is_delayed_earlier_catch {
                    fb_eff_dep
                } else {
                    fl.dep_min as f64 + shift_dep
                };
                let seg_b = fl.arr_min as f64 + shift_arr;
                prev_tail_b = seg_b;
                tail_segs.push(CascadeSegView {
                    a: seg_a,
                    b: seg_b,
                    l: (ti + 1 + k).min(3),
                    t: fl.route_short.clone(),
                    dim: false,
                });
            }

            let mut waits = Vec::new();
            for k in 0..ti {
                let (Some(tn_k), Some(prev_k), Some(next_k)) =
                    (it.transfer_nodes.get(k), it.legs.get(k), it.legs.get(k + 1))
                else {
                    continue;
                };
                let buf_k = tn_k
                    .effective_buffer_min
                    .unwrap_or(tn_k.scheduled_buffer_min);
                waits.push(CascadeWaitView {
                    a: prev_k.eff_arr_min,
                    b: next_k.eff_dep_min,
                    txt: format!("{buf_k}m"),
                    err: false,
                    dim: true,
                });
            }
            let trig_arr = if is_cancel_fb {
                prev_arr
            } else {
                (prev_arr + min_d as f64).max(fb.expected_trigger_arr_min)
            };
            let min_tr = if tn.min_transfer_min > 0 {
                tn.min_transfer_min as f64
            } else {
                6.0
            };
            let Some(first_tail) = tail_segs.first() else {
                continue;
            };
            let wait_from_trig = (first_tail.a - trig_arr).round().max(0.0) as i64;
            waits.push(CascadeWaitView {
                a: trig_arr,
                b: first_tail.a,
                txt: if wait_from_trig >= 8 {
                    format!("{wait_from_trig}m wait")
                } else {
                    String::new()
                },
                err: false,
                dim: false,
            });
            let mut missed_cuts = vec![prev_arr.max(miss_train_dep - min_tr + 1.0)];
            for &(_, pk) in sorted_fbs.iter().take(fi) {
                missed_cuts.push(prev_arr.max(pk.next_eff_dep_min - min_tr + 1.0));
            }
            for w in tail_segs.windows(2) {
                if let (Some(w0), Some(w1)) = (w.first(), w.get(1)) {
                    let wm = (w1.a - w0.b).round().max(0.0) as i64;
                    waits.push(CascadeWaitView {
                        a: w0.b,
                        b: w1.a,
                        txt: if wm >= 25 {
                            format!("{wm}m wait")
                        } else {
                            format!("{wm}m")
                        },
                        err: false,
                        dim: false,
                    });
                }
            }
            let sched_arr_m = fb.scheduled_final_arr_min;
            let exp_arr_m = fb.expected_final_arr_min.round() as i64;
            let headway = (fb_eff_dep - miss_train_dep).round().max(0.0) as i64;
            let sub = if is_cancel_fb {
                "If plan canceled".to_string()
            } else if min_d >= 10 {
                format!("If ≥+{min_d}m late")
            } else {
                let missed_lbl = if fb.missed_route_short.trim().is_empty() {
                    "the missed train"
                } else {
                    fb.missed_route_short.as_str()
                };
                format!("departs {headway}m after {missed_lbl}")
            };
            segs.extend(tail_segs);
            let first_fb_tid = fb
                .fallback_legs
                .first()
                .map(|fl| fl.trip_id.as_str())
                .filter(|id| !id.is_empty())
                .unwrap_or(fb.next_trip_id.as_str());
            let stay_on_board = !inc_leg.trip_id.is_empty() && first_fb_tid == inc_leg.trip_id;
            let base_title = format!(
                "{} {}",
                fb.next_route_short,
                fmt_hhmm(if fb.is_delayed_earlier_catch {
                    fb.next_eff_dep_min.round() as i64
                } else {
                    fb.next_dep_min
                })
            );
            let title = if stay_on_board {
                format!("Stay on board {base_title}")
            } else {
                base_title
            };
            scens.push(CascadeScenarioView {
                id: format!("T{ti}F{orig_fi}"),
                title,
                sub,
                prob_val: jp,
                prob: fmt_scenario_prob(jp, has_itin_fc && (tn.catch_prob.is_some() || jp > 0.0)),
                arr_min: sched_arr_m,
                exp_arr_min: ((exp_arr_m - sched_arr_m).abs() >= 2).then_some(exp_arr_m),
                total_dur_min: (sched_arr_m as f64 - it.eff_dep_min).round().max(1.0) as i64,
                delta: fmt_later(fb.later_than_plan_min),
                is_rare: has_itin_fc && jp < 0.05,
                impact: fb.trigger_label.clone(),
                branch_min: Some(prev_arr),
                keep_prefix: ti + 1,
                segs,
                waits,
                delay_ext: (!is_cancel_fb).then_some(CascadeDelayExtView {
                    a: prev_arr,
                    b: trig_arr,
                    min_delay: min_d,
                    missed_cuts,
                }),
            });
        }
    }

    scens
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

    fn mk_prune_item(
        id: &str,
        dep: i64,
        arr: i64,
        late_catch: bool,
        ok: f64,
    ) -> PruneCandidateInput {
        PruneCandidateInput {
            id: id.into(),
            dep_min: dep,
            scheduled_arr_min: arr,
            eff_arr_min: arr as f64,
            eff_dur_min: (arr - dep) as f64,
            transfers: 1,
            is_canceled: false,
            has_delayed_earlier_catch: late_catch,
            prob_no_missed_transfer: Some(ok),
            prob_arrive_by_deadline: None,
            expected_arr_min: Some(arr as f64),
            cvar90_arr_min: Some(arr as f64 + 10.0),
            expected_duration_min: Some((arr - dep) as f64),
            legs: vec![],
            transfer_nodes: vec![],
        }
    }

    #[test]
    fn prune_slower_connections_is_order_independent_and_preserves_normal_over_late_catch() {
        let normal = mk_prune_item("normal", 600, 720, false, 0.90);
        let late_catch = mk_prune_item("late_catch", 600, 720, true, 0.90);
        let slower_early = mk_prune_item("slower_early", 570, 722, false, 0.85);
        let dup_normal = mk_prune_item("dup_normal", 600, 721, false, 0.90);

        let a = prune_slower_connections(
            &[normal.clone(), late_catch.clone(), slower_early.clone()],
            None,
            None,
        );
        let b = prune_slower_connections(&[slower_early, late_catch, normal.clone()], None, None);
        assert_eq!(a, b, "pruning must be strictly order-independent");
        assert!(
            !a.contains_key("normal"),
            "normal sibling must not be hidden by late_catch"
        );
        assert!(
            !a.contains_key("late_catch"),
            "late_catch sibling must stay visible"
        );
        assert_eq!(
            a.get("slower_early").map(|w| w.reason),
            Some(PruneReason::Overtaken)
        );

        let dup_res = prune_slower_connections(&[normal, dup_normal], None, None);
        assert_eq!(
            dup_res.get("dup_normal").map(|w| w.witness_id.as_str()),
            Some("normal")
        );

        // Same-minute 0% 3-transfer detour (e.g. S3->ICE 599->IC 2081 0%->Horb->RE14a)
        // must be pruned behind the faster 75% 2-transfer sibling even when a
        // fallback/quantile artifact gives it a much lower CVaR90.
        let mut fast_1611 = mk_prune_item("fast_1611", 971, 1090, false, 0.75);
        fast_1611.transfers = 2;
        fast_1611.expected_arr_min = Some(1114.0);
        fast_1611.cvar90_arr_min = Some(1163.0);
        let mut dom_0pct = mk_prune_item("dom_0pct", 971, 1126, false, 0.0);
        dom_0pct.transfers = 3;
        dom_0pct.expected_arr_min = Some(1142.0);
        dom_0pct.cvar90_arr_min = Some(1135.0);
        let res_dom = prune_slower_connections(&[dom_0pct, fast_1611.clone()], None, None);
        assert_eq!(
            res_dom.get("dom_0pct").map(|w| w.witness_id.as_str()),
            Some("fast_1611")
        );

        // Viable same-minute tail hedge (p_ok >= 5%, CVaR90 > 15m better) stays visible.
        let mut tail_hedge = mk_prune_item("tail_hedge", 971, 1095, false, 0.75);
        tail_hedge.transfers = 2;
        tail_hedge.expected_arr_min = Some(1116.0);
        tail_hedge.cvar90_arr_min = Some(1130.0);
        let res_hedge = prune_slower_connections(&[tail_hedge, fast_1611], None, None);
        assert!(res_hedge.is_empty());

        // Regression: SCH-BON dep=705 — 0% 3-transfer detour (S1->ICE 595->IC 87 0%->Horb->MEX14,
        // arr=886) steals a slightly lower unconditional fallback mean (853.11 vs 853.89) from
        // its own 2-transfer 96.1% sibling (S1->ICE 595->MEX14, arr=850). Must prune in BOTH orders.
        let mut fast_705 = mk_prune_item("it_52694219febe", 705, 850, false, 0.961);
        fast_705.transfers = 2;
        fast_705.expected_arr_min = Some(853.89);
        fast_705.cvar90_arr_min = Some(872.57);
        let mut doomed_705 = mk_prune_item("it_7515139c88a3", 705, 886, false, 0.0);
        doomed_705.transfers = 3;
        doomed_705.expected_arr_min = Some(853.11);
        doomed_705.cvar90_arr_min = Some(873.95);
        let r1 = prune_slower_connections(&[doomed_705.clone(), fast_705.clone()], None, None);
        let r2 = prune_slower_connections(&[fast_705.clone(), doomed_705.clone()], None, None);
        assert_eq!(r1, r2, "order independence must hold");
        assert_eq!(
            r1.get("it_7515139c88a3").map(|w| w.witness_id.as_str()),
            Some("it_52694219febe")
        );

        // Regression: SCH-BON 08:11 — 0% IC 2083->Horb->MEX14 (arr=646, tx=3) behind
        // 0% MEX14 direct (arr=610, tx=2) must also be pruned despite <=5m fallback jitter.
        let mut fast_491 = mk_prune_item("it_646008acd490", 491, 610, false, 0.0);
        fast_491.transfers = 2;
        fast_491.expected_arr_min = Some(656.0);
        fast_491.cvar90_arr_min = Some(670.0);
        let mut ic2083_491 = mk_prune_item("it_1d3f9486135f", 491, 646, false, 0.0);
        ic2083_491.transfers = 3;
        ic2083_491.expected_arr_min = Some(655.0);
        ic2083_491.cvar90_arr_min = Some(672.0);
        let r_491_a = prune_slower_connections(&[ic2083_491.clone(), fast_491.clone()], None, None);
        let r_491_b = prune_slower_connections(&[fast_491, ic2083_491], None, None);
        assert_eq!(r_491_a, r_491_b, "order independence must hold");
        assert_eq!(
            r_491_a
                .get("it_1d3f9486135f")
                .map(|w| w.witness_id.as_str()),
            Some("it_646008acd490")
        );

        // Guard: if a 0% sibling genuinely arrives >5m earlier in expectation via a faster fallback,
        // keep it visible rather than hiding a real upside option.
        doomed_705.expected_arr_min = Some(845.0);
        let r_keep = prune_slower_connections(&[doomed_705, fast_705.clone()], None, None);
        assert!(!r_keep.contains_key("it_7515139c88a3"));

        // Guard: unforecasted (None) multi-transfer sibling must NOT receive the 5m jitter tolerance.
        let mut unfc_705 = mk_prune_item("it_unfc_705", 705, 850, false, 0.0);
        unfc_705.transfers = 3;
        unfc_705.prob_no_missed_transfer = None;
        unfc_705.expected_arr_min = None;
        unfc_705.cvar90_arr_min = None;
        let r_unfc = prune_slower_connections(&[unfc_705, fast_705], None, None);
        assert!(!r_unfc.contains_key("it_unfc_705"));

        // Regression: SCH-BON dep=731 — 0% 3-transfer detour (S3->ICE 595->IC 2087 0%->Horb->MEX14,
        // arr=886) has deterministic-fallback expected_arr 871.87 (-5.24m below sibling's MC 877.11)
        // because its top fallback at Stuttgart IS the sibling's own MEX14 leg. Structural dominance
        // prunes it in BOTH input orders without bumping the 5m jitter threshold.
        let mk_leg_p = |tid: &str| PruneLegInput {
            trip_id: tid.into(),
            live_canceled: false,
            p_cancel: Some(0.0),
            live_delay_min: None,
            expected_arr_delay_min: Some(0.0),
        };
        let mut direct_mex_731 = mk_prune_item("it_d980ffa31db9", 731, 850, false, 0.639);
        direct_mex_731.transfers = 2;
        direct_mex_731.expected_arr_min = Some(877.11);
        direct_mex_731.cvar90_arr_min = Some(918.13);
        direct_mex_731.legs = vec![mk_leg_p("bi1q"), mk_leg_p("vx0x"), mk_leg_p("mex809")];
        let mut decoy_ic_731 = mk_prune_item("it_8a96d66a2eb7", 731, 886, false, 0.0);
        decoy_ic_731.transfers = 3;
        decoy_ic_731.expected_arr_min = Some(871.87);
        decoy_ic_731.cvar90_arr_min = Some(917.83);
        decoy_ic_731.legs = vec![
            mk_leg_p("bi1q"),
            mk_leg_p("vx0x"),
            mk_leg_p("fotq"),
            mk_leg_p("howf"),
        ];
        decoy_ic_731.transfer_nodes = vec![
            PruneTransferInput {
                effective_buffer_min: Some(9),
                scheduled_buffer_min: 7,
                floor_walk_min: Some(4),
                min_transfer_min: 7,
                catch_prob: Some(0.706),
                top_fallback_trip_id: Some("ice225".into()),
            },
            PruneTransferInput {
                effective_buffer_min: Some(5),
                scheduled_buffer_min: 5,
                floor_walk_min: Some(4),
                min_transfer_min: 7,
                catch_prob: Some(0.0),
                top_fallback_trip_id: Some("mex809".into()),
            },
            PruneTransferInput {
                effective_buffer_min: None,
                scheduled_buffer_min: 28,
                floor_walk_min: None,
                min_transfer_min: 5,
                catch_prob: Some(0.908),
                top_fallback_trip_id: None,
            },
        ];
        let r_731_a =
            prune_slower_connections(&[decoy_ic_731.clone(), direct_mex_731.clone()], None, None);
        let r_731_b = prune_slower_connections(&[direct_mex_731, decoy_ic_731], None, None);
        assert_eq!(r_731_a, r_731_b, "order independence must hold");
        assert_eq!(
            r_731_a
                .get("it_8a96d66a2eb7")
                .map(|w| w.witness_id.as_str()),
            Some("it_d980ffa31db9")
        );

        // HAN-ZUR Pass 83 repro: `best_tradeoff_id` must never be pruned even when Check 1
        // same_min_dup fires (it_f6813e029875 vs it_84ad8ac4d24d with rare overnight tail).
        let mut best_f68 = mk_prune_item("it_f6813e029875", 713, 1200, false, 0.0);
        best_f68.transfers = 1;
        best_f68.prob_no_missed_transfer = Some(0.995);
        best_f68.expected_arr_min = Some(1206.95);
        best_f68.cvar90_arr_min = Some(1240.34);
        best_f68.expected_duration_min = Some(493.95);
        let mut faster_84 = mk_prune_item("it_84ad8ac4d24d", 713, 1140, false, 0.0);
        faster_84.transfers = 1;
        faster_84.prob_no_missed_transfer = Some(0.978);
        faster_84.expected_arr_min = Some(1153.02);
        faster_84.cvar90_arr_min = Some(1205.80);
        faster_84.expected_duration_min = Some(440.02);
        let r_best = prune_slower_connections(
            &[best_f68.clone(), faster_84.clone()],
            Some("it_f6813e029875"),
            None,
        );
        assert!(!r_best.contains_key("it_f6813e029875"));

        // Check 2 guard: a later-departing fragile train with +151m worse expected arrival /
        // +812m CVaR90 / -17.8pp reliability must not prune the earlier reliable train even
        // when dep_diff (60m) exceeds max_backup_lead (45m).
        let mut fragile_a9 = mk_prune_item("it_a9a948578d1c", 773, 1200, false, 0.0);
        fragile_a9.transfers = 2;
        fragile_a9.prob_no_missed_transfer = Some(0.817);
        fragile_a9.expected_arr_min = Some(1358.52);
        fragile_a9.cvar90_arr_min = Some(2052.26);
        fragile_a9.expected_duration_min = Some(585.52);
        let r_chk2 = prune_slower_connections(&[best_f68.clone(), fragile_a9.clone()], None, None);
        assert!(!r_chk2.contains_key("it_f6813e029875"));

        // Combined 3-item set is order-independent and preserves best_tradeoff_id.
        for triple in [
            [best_f68.clone(), faster_84.clone(), fragile_a9.clone()],
            [fragile_a9.clone(), best_f68.clone(), faster_84.clone()],
        ] {
            let r3 = prune_slower_connections(&triple, Some("it_f6813e029875"), None);
            assert!(!r3.contains_key("it_f6813e029875"));
        }

        // Check 3 monotonicity: earlier arrival (arr_sched_diff=6m) with massive advantage stays kept.
        let mut earlier_chk3 = mk_prune_item("it_earlier_chk3", 713, 1194, false, 0.0);
        earlier_chk3.transfers = 1;
        earlier_chk3.prob_no_missed_transfer = Some(0.98);
        earlier_chk3.expected_arr_min = Some(1210.0);
        earlier_chk3.cvar90_arr_min = Some(1250.0);
        earlier_chk3.expected_duration_min = Some(497.0);
        let mut witness_chk3 = mk_prune_item("it_witness_chk3", 773, 1200, false, 0.0);
        witness_chk3.transfers = 2;
        witness_chk3.prob_no_missed_transfer = Some(0.80);
        witness_chk3.expected_arr_min = Some(1225.0);
        witness_chk3.cvar90_arr_min = Some(1300.0);
        witness_chk3.expected_duration_min = Some(452.0);
        assert!(
            !prune_slower_connections(&[earlier_chk3, witness_chk3.clone()], None, None)
                .contains_key("it_earlier_chk3")
        );

        // Negative guards: dep_diff > max_massive_lead (120m) and low-impact ok_gain >= 0.15 still prune.
        let mut too_early = best_f68.clone();
        too_early.id = "it_too_early".into();
        too_early.dep_min = 593; // dep_diff = 180m > 120m
        assert!(
            prune_slower_connections(&[too_early, fragile_a9], None, None)
                .contains_key("it_too_early")
        );

        let mut low_impact = mk_prune_item("it_low_impact", 713, 1200, false, 0.0);
        low_impact.transfers = 1;
        low_impact.prob_no_missed_transfer = Some(0.96); // ok_gain = 0.16
        low_impact.expected_arr_min = Some(1223.0); // arr_exp_diff = 2m
        low_impact.cvar90_arr_min = Some(1290.0); // arr_cvar_diff = 10m
        low_impact.expected_duration_min = Some(510.0);
        assert!(
            prune_slower_connections(&[low_impact, witness_chk3], None, None)
                .contains_key("it_low_impact")
        );

        // Bondorf -> Schifferstadt 14:47 regression: later-scheduled safe 2-tx S2 sibling
        // stochastically dominates earlier-scheduled fragile 3-tx S6->RE4 and 0% S3 ghost
        // when fallback-blended expected arrival & CVaR90 are at least as good.
        let mut s2_safe = mk_prune_item("it_s2_safe", 887, 1035, false, 0.0);
        s2_safe.transfers = 2;
        s2_safe.prob_no_missed_transfer = Some(0.993);
        s2_safe.expected_arr_min = Some(1035.6); // ~17:16
        s2_safe.cvar90_arr_min = Some(1039.1); // ~17:19
        s2_safe.expected_duration_min = Some(148.6);

        let mut s6_re4_tx3 = mk_prune_item("it_s6_re4_tx3", 887, 1024, false, 0.0);
        s6_re4_tx3.transfers = 3;
        s6_re4_tx3.prob_no_missed_transfer = Some(0.421);
        s6_re4_tx3.expected_arr_min = Some(1037.0); // ~17:17
        s6_re4_tx3.cvar90_arr_min = Some(1055.9); // ~17:36
        s6_re4_tx3.expected_duration_min = Some(150.0);

        let mut s3_ghost = mk_prune_item("it_s3_ghost", 887, 1006, false, 0.0);
        s3_ghost.transfers = 2;
        s3_ghost.prob_no_missed_transfer = Some(0.0);
        s3_ghost.expected_arr_min = Some(1033.6); // ~17:14 (2m faster avg, +17m worse tail)
        s3_ghost.cvar90_arr_min = Some(1055.6); // ~17:36
        s3_ghost.expected_duration_min = Some(146.6);

        let bon_pruned =
            prune_slower_connections(&[s3_ghost, s6_re4_tx3, s2_safe], Some("it_s2_safe"), None);
        assert!(bon_pruned.contains_key("it_s6_re4_tx3"));
        assert!(bon_pruned.contains_key("it_s3_ghost"));
        assert!(!bon_pruned.contains_key("it_s2_safe"));

        // Genuine trade-off (18:17): faster 83.3% option (exp 20:51) MUST survive beside safer 95.9% (exp 21:17).
        let mut fast_1817 = mk_prune_item("it_fast_1817", 1097, 1241, false, 0.0);
        fast_1817.transfers = 2;
        fast_1817.prob_no_missed_transfer = Some(0.833);
        fast_1817.expected_arr_min = Some(1250.6);
        fast_1817.cvar90_arr_min = Some(1283.5);
        fast_1817.expected_duration_min = Some(153.6);

        let mut safe_1817 = mk_prune_item("it_safe_1817", 1097, 1274, false, 0.0);
        safe_1817.transfers = 2;
        safe_1817.prob_no_missed_transfer = Some(0.959);
        safe_1817.expected_arr_min = Some(1277.5);
        safe_1817.cvar90_arr_min = Some(1294.0);
        safe_1817.expected_duration_min = Some(180.5);

        let trade_pruned = prune_slower_connections(&[fast_1817, safe_1817], None, None);
        assert!(!trade_pruned.contains_key("it_fast_1817"));
        assert!(!trade_pruned.contains_key("it_safe_1817"));

        // Unforecasted direct train (no delay/tail model) MUST NOT falsely prune a forecasted 1-tx sibling
        // via `same_min_stoch_dom` (even though its fallback cvar90 equals eff_arr_min and ok_prob = 1.0).
        let mut fc_1tx = mk_prune_item("it_fc_1tx", 600, 660, false, 0.0);
        fc_1tx.transfers = 1;
        fc_1tx.prob_no_missed_transfer = Some(0.95);
        fc_1tx.expected_arr_min = Some(663.0);
        fc_1tx.cvar90_arr_min = Some(670.0);
        fc_1tx.expected_duration_min = Some(63.0);

        let mut unfc_direct = mk_prune_item("it_unfc_direct", 600, 663, false, 0.0);
        unfc_direct.transfers = 0;
        unfc_direct.prob_no_missed_transfer = None;
        unfc_direct.expected_arr_min = None;
        unfc_direct.cvar90_arr_min = None;
        unfc_direct.expected_duration_min = None;

        let unfc_pruned = prune_slower_connections(&[fc_1tx, unfc_direct], None, None);
        assert!(!unfc_pruned.contains_key("it_fc_1tx"));
        assert!(!unfc_pruned.contains_key("it_unfc_direct"));

        // Duplicate canceled origin-leg itineraries (e.g. Bondorf 16:11 RE14a) collapse to 1
        // representative (lowest transfers, earliest scheduled arrival); downstream cancels stay.
        let mk_canc = |id: &str, dep: i64, arr: i64, tx: u8, l0_id: &str, l0_canc: bool| {
            let mut it = mk_prune_item(id, dep, arr, false, 0.0);
            it.is_canceled = true;
            it.transfers = tx;
            it.legs = vec![PruneLegInput {
                trip_id: l0_id.into(),
                live_canceled: l0_canc,
                p_cancel: None,
                live_delay_min: None,
                expected_arr_delay_min: None,
            }];
            it
        };
        let c1 = mk_canc("it_c1", 971, 1154, 3, "kmq9", true);
        let c2 = mk_canc("it_c2", 971, 1126, 3, "kmq9", true); // earliest arr -> winner
        let c3 = mk_canc("it_c3", 971, 1163, 3, "kmq9", true);
        let c_down1 = mk_canc("it_d1", 971, 1140, 2, "live_l0", false);
        let c_down2 = mk_canc("it_d2", 971, 1160, 2, "live_l0", false);
        let canc_pruned = prune_slower_connections(&[c1, c2, c3, c_down1, c_down2], None, None);
        assert!(!canc_pruned.contains_key("it_c2"));
        assert_eq!(
            canc_pruned.get("it_c1").map(|w| w.witness_id.as_str()),
            Some("it_c2")
        );
        assert_eq!(
            canc_pruned.get("it_c3").map(|w| w.witness_id.as_str()),
            Some("it_c2")
        );
        assert!(!canc_pruned.contains_key("it_d1"));
        assert!(!canc_pruned.contains_key("it_d2"));

        // Bondorf -> Schifferstadt 13:47 regression (normal & fast pace):
        // A low-reliability same-minute sibling (11.2% ICE 794 -> S2, exp=982.4) that sorts ahead
        // of the reliable sibling (86.5% ICE 596 -> S2, exp=983.3) by <=2m MC noise must be
        // retroactively pruned by the reliable sibling, and any earlier witness links to the noisy
        // sibling (e.g. it_9e2104de73e2) must redirect to the kept reliable witness.
        let mut noisy_1347 = mk_prune_item("it_a2eecf978efe", 827, 976, false, 0.112);
        noisy_1347.transfers = 2;
        noisy_1347.expected_arr_min = Some(982.4);
        noisy_1347.cvar90_arr_min = Some(1009.7);
        noisy_1347.expected_duration_min = Some(155.4);

        let mut reliable_1347 = mk_prune_item("it_c1ebb711f91c", 827, 976, false, 0.865);
        reliable_1347.transfers = 2;
        reliable_1347.expected_arr_min = Some(983.3);
        reliable_1347.cvar90_arr_min = Some(1008.4);
        reliable_1347.expected_duration_min = Some(156.3);

        let mut slower_1347 = mk_prune_item("it_9e2104de73e2", 827, 983, false, 0.128);
        slower_1347.transfers = 2;
        slower_1347.expected_arr_min = Some(983.2);
        slower_1347.cvar90_arr_min = Some(1010.8);
        slower_1347.expected_duration_min = Some(156.2);

        let r_1347_a = prune_slower_connections(
            &[
                noisy_1347.clone(),
                slower_1347.clone(),
                reliable_1347.clone(),
            ],
            None,
            None,
        );
        let r_1347_b = prune_slower_connections(
            &[
                reliable_1347.clone(),
                slower_1347.clone(),
                noisy_1347.clone(),
            ],
            None,
            None,
        );
        assert_eq!(r_1347_a, r_1347_b, "order independence must hold");
        assert_eq!(
            r_1347_a
                .get("it_a2eecf978efe")
                .map(|w| w.witness_id.as_str()),
            Some("it_c1ebb711f91c")
        );
        assert_eq!(
            r_1347_a
                .get("it_9e2104de73e2")
                .map(|w| w.witness_id.as_str()),
            Some("it_c1ebb711f91c"),
            "witness links must redirect to the kept reliable sibling"
        );
        assert!(!r_1347_a.contains_key("it_c1ebb711f91c"));

        // Guard: best_tradeoff_id is never retroactively pruned by a more reliable same-minute sibling.
        let r_1347_best = prune_slower_connections(
            &[noisy_1347.clone(), reliable_1347.clone()],
            Some("it_a2eecf978efe"),
            None,
        );
        assert!(!r_1347_best.contains_key("it_a2eecf978efe"));
        assert!(!r_1347_best.contains_key("it_c1ebb711f91c"));

        // Symmetry with forward pruning: a more reliable normal sibling back-prunes a noisy
        // late-catch sibling, while a late-catch sibling NEVER back-prunes a normal sibling.
        let mut noisy_late_catch = noisy_1347.clone();
        noisy_late_catch.id = "it_late_noisy".into();
        noisy_late_catch.has_delayed_earlier_catch = true;
        let r_norm_over_lc =
            prune_slower_connections(&[noisy_late_catch, reliable_1347.clone()], None, None);
        assert_eq!(
            r_norm_over_lc
                .get("it_late_noisy")
                .map(|w| w.witness_id.as_str()),
            Some("it_c1ebb711f91c"),
            "normal 86.5% sibling must symmetrically back-prune weaker late-catch sibling"
        );

        let mut strong_late_catch = reliable_1347;
        strong_late_catch.id = "it_late_strong".into();
        strong_late_catch.has_delayed_earlier_catch = true;
        let r_lc_over_norm = prune_slower_connections(&[noisy_1347, strong_late_catch], None, None);
        assert!(
            !r_lc_over_norm.contains_key("it_a2eecf978efe"),
            "late-catch sibling must never back-prune a normal sibling"
        );

        // Guard: higher-transfer sibling must NEVER back-prune a viable fewer-transfer sibling
        // (even when reliability is >=10pp higher and arrival/CVaR diffs fall within same_min_dup).
        let mut fast_1tr = mk_prune_item("it_1tr_fast", 827, 976, false, 0.80);
        fast_1tr.transfers = 1;
        fast_1tr.expected_arr_min = Some(980.0);
        fast_1tr.cvar90_arr_min = Some(1005.0);
        fast_1tr.expected_duration_min = Some(153.0);

        let mut slower_3tr = mk_prune_item("it_3tr_slower", 827, 978, false, 0.91);
        slower_3tr.transfers = 3;
        slower_3tr.expected_arr_min = Some(982.0);
        slower_3tr.cvar90_arr_min = Some(1010.0);
        slower_3tr.expected_duration_min = Some(155.0);

        for pair in [
            [fast_1tr.clone(), slower_3tr.clone()],
            [slower_3tr.clone(), fast_1tr.clone()],
        ] {
            let res = prune_slower_connections(&pair, None, None);
            assert!(
                res.is_empty(),
                "3-transfer sibling must never back-prune viable 1-transfer sibling: {res:?}"
            );
            let res_best = prune_slower_connections(&pair, Some("it_3tr_slower"), None);
            assert!(
                res_best.is_empty(),
                "3-transfer best_tradeoff_id must still never back-prune viable 1-transfer sibling: {res_best:?}"
            );
        }

        // Unviable (<5%) fewer-transfer sibling IS still pruned by a viable higher-transfer sibling.
        let mut unviable_1tr = fast_1tr;
        unviable_1tr.id = "it_1tr_unviable".into();
        unviable_1tr.prob_no_missed_transfer = Some(0.02);
        let res_unviable = prune_slower_connections(&[unviable_1tr, slower_3tr], None, None);
        assert_eq!(
            res_unviable
                .get("it_1tr_unviable")
                .map(|w| w.witness_id.as_str()),
            Some("it_3tr_slower")
        );
    }

    #[test]
    fn fmt_later_never_emits_double_negative_earlier() {
        assert_eq!(fmt_later(-36), "36m earlier");
        assert_eq!(fmt_later(-1), "1m earlier");
        assert_eq!(fmt_later(0), "Same time");
        assert_eq!(fmt_later(24), "+24m later");
        assert_eq!(
            fmt_later(i64::MIN),
            format!("{}m earlier", (i64::MIN).unsigned_abs())
        );
    }

    #[test]
    fn build_cascade_scenarios_golden_snapshot_covers_direct_beyond_horizon_and_transfers() {
        let direct_beyond = CascadeItineraryInput {
            transfers: 0,
            scheduled_arr_min: 720,
            eff_dep_min: 600.0,
            eff_arr_min: 720.0,
            eff_dur_min: 120.0,
            expected_arr_min: None,
            has_delayed_earlier_catch: false,
            has_forecast: false,
            forecast_status: "beyond_horizon".into(),
            prob_no_missed_transfer: None,
            legs: vec![CascadeLegInput {
                trip_id: "t1".into(),
                route_short: "ICE 593".into(),
                eff_dep_min: 600.0,
                eff_arr_min: 720.0,
                live_canceled: false,
                has_db_arr_delay: false,
                p_cancel: None,
            }],
            transfer_nodes: vec![],
            origin_cancel_fallbacks: vec![CascadeFallbackInput {
                next_trip_id: "t2".into(),
                next_route_short: "ICE 595".into(),
                next_dep_min: 660,
                next_eff_dep_min: 660.0,
                missed_route_short: "ICE 593".into(),
                missed_dep_min: 600,
                scheduled_final_arr_min: 780,
                expected_final_arr_min: 780.0,
                later_than_plan_min: 60,
                trigger_prob: 0.0,
                joint_prob: 0.0,
                min_trigger_delay_min: 0,
                max_trigger_delay_min: 999,
                expected_trigger_arr_min: 600.0,
                trigger_label: "If canceled".into(),
                is_delayed_earlier_catch: false,
                fallback_legs: vec![CascadeFallbackLegInput {
                    trip_id: "t2".into(),
                    dep_min: 660,
                    arr_min: 780,
                    route_short: "ICE 595".into(),
                    live_dep_delay_min: None,
                    live_arr_delay_min: None,
                }],
            }],
        };
        let scens = build_cascade_scenarios(&direct_beyond);
        assert_eq!(scens.len(), 2);
        assert_eq!(scens[0].id, "A");
        assert_eq!(scens[0].prob, "—");
        assert_eq!(scens[1].id, "C0");
        assert_eq!(scens[1].prob, "—");
        assert!(
            !scens[1].is_rare,
            "beyond_horizon must never flag C0 as rare"
        );
        assert_eq!(scens[1].delta, "+60m later");

        let transfer_it = CascadeItineraryInput {
            transfers: 1,
            scheduled_arr_min: 720,
            eff_dep_min: 600.0,
            eff_arr_min: 720.0,
            eff_dur_min: 120.0,
            expected_arr_min: Some(725.0),
            has_delayed_earlier_catch: false,
            has_forecast: true,
            forecast_status: "full".into(),
            prob_no_missed_transfer: Some(0.82),
            legs: vec![
                CascadeLegInput {
                    trip_id: "re2".into(),
                    route_short: "RE 2".into(),
                    eff_dep_min: 600.0,
                    eff_arr_min: 650.0,
                    live_canceled: false,
                    has_db_arr_delay: false,
                    p_cancel: Some(0.01),
                },
                CascadeLegInput {
                    trip_id: "ic87".into(),
                    route_short: "IC 87".into(),
                    eff_dep_min: 660.0,
                    eff_arr_min: 720.0,
                    live_canceled: false,
                    has_db_arr_delay: false,
                    p_cancel: Some(0.01),
                },
            ],
            transfer_nodes: vec![CascadeTransferInput {
                station_name: "Stuttgart Hbf".into(),
                scheduled_buffer_min: 10,
                effective_buffer_min: Some(10),
                min_transfer_min: 5,
                catch_prob: Some(0.82),
                fallbacks: vec![CascadeFallbackInput {
                    next_trip_id: "ice593".into(),
                    next_route_short: "ICE 593".into(),
                    next_dep_min: 690,
                    next_eff_dep_min: 690.0,
                    missed_route_short: "IC 87".into(),
                    missed_dep_min: 660,
                    scheduled_final_arr_min: 750,
                    expected_final_arr_min: 754.0,
                    later_than_plan_min: 30,
                    trigger_prob: 0.18,
                    joint_prob: 0.18,
                    min_trigger_delay_min: 6,
                    max_trigger_delay_min: 999,
                    expected_trigger_arr_min: 659.0,
                    trigger_label: "If ≥+6m late".into(),
                    is_delayed_earlier_catch: false,
                    fallback_legs: vec![CascadeFallbackLegInput {
                        trip_id: "ice593".into(),
                        dep_min: 690,
                        arr_min: 750,
                        route_short: "ICE 593".into(),
                        live_dep_delay_min: None,
                        live_arr_delay_min: None,
                    }],
                }],
            }],
            origin_cancel_fallbacks: vec![],
        };
        let t_scens = build_cascade_scenarios(&transfer_it);
        assert_eq!(t_scens.len(), 2);
        assert_eq!(t_scens[0].prob, "82%");
        assert_eq!(t_scens[0].exp_arr_min, Some(725));
        assert_eq!(t_scens[1].id, "T0F0");
        assert_eq!(t_scens[1].title, "ICE 593 11:30");
        assert_eq!(t_scens[1].prob, "18%");
        assert_eq!(t_scens[1].exp_arr_min, Some(754));
        assert_eq!(t_scens[1].delta, "+30m later");
        assert_eq!(t_scens[1].impact, "If ≥+6m late");
        assert!(t_scens[1].delay_ext.is_some());

        // Empty missed_route_short must fall back to "the missed train" without trailing space.
        let mut empty_missed = transfer_it.clone();
        empty_missed.transfer_nodes[0].fallbacks[0].missed_route_short = String::new();
        empty_missed.transfer_nodes[0].fallbacks[0].min_trigger_delay_min = 5;
        let em_scens = build_cascade_scenarios(&empty_missed);
        assert!(
            em_scens[1].sub.ends_with("after the missed train"),
            "unexpected sub: {}",
            em_scens[1].sub
        );

        // Same-trip_id fallback labels clearly as "Stay on board".
        let mut stay = transfer_it;
        stay.transfer_nodes[0].fallbacks[0].next_trip_id = "re2".into();
        stay.transfer_nodes[0].fallbacks[0].next_route_short = "RE 2".into();
        stay.transfer_nodes[0].fallbacks[0].fallback_legs[0].trip_id = "re2".into();
        stay.transfer_nodes[0].fallbacks[0].fallback_legs[0].route_short = "RE 2".into();
        let stay_scens = build_cascade_scenarios(&stay);
        assert_eq!(stay_scens[1].title, "Stay on board RE 2 11:30");
    }
}
