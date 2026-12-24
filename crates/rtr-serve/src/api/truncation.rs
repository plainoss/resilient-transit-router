//! Bounded itinerary truncation preserving primary canceled departures.

use std::collections::{HashMap, HashSet};

use super::ItineraryApiView;

/// Truncates `kept` to `effective_limit` while retaining up to 25% primary
/// canceled slots (deduplicated per `(scheduled_dep_min, scheduled_arr_min)`)
/// so canceled storms cannot crowd out viable connections.
pub(super) fn truncate_keeping_primary_canceled(
    kept: &mut Vec<ItineraryApiView>,
    effective_limit: usize,
    is_winner: impl Fn(&str) -> bool,
    touches_sim: impl Fn(&ItineraryApiView) -> bool,
) {
    let max_primary_canceled = if effective_limit >= 10 {
        effective_limit / 4
    } else {
        0
    };
    let mut primary_canceled_indices: HashSet<usize> = HashSet::new();
    if max_primary_canceled > 0 {
        let mut best_canceled_by_slot: HashMap<(i64, i64), usize> = HashMap::new();
        for (idx, it) in kept.iter().enumerate() {
            if !it.is_canceled {
                continue;
            }
            let key = (it.scheduled_dep_min, it.scheduled_arr_min);
            best_canceled_by_slot
                .entry(key)
                .and_modify(|best_idx| {
                    let Some(cur) = kept.get(*best_idx) else {
                        *best_idx = idx;
                        return;
                    };
                    let ord = it
                        .transfers
                        .cmp(&cur.transfers)
                        .then_with(|| {
                            it.scheduled_duration_min
                                .total_cmp(&cur.scheduled_duration_min)
                        })
                        .then_with(|| it.id.cmp(&cur.id));
                    if ord.is_lt() {
                        *best_idx = idx;
                    }
                })
                .or_insert(idx);
        }
        let mut primaries: Vec<usize> = best_canceled_by_slot.into_values().collect();
        primaries.sort_by(|&ia, &ib| {
            let (Some(a), Some(b)) = (kept.get(ia), kept.get(ib)) else {
                return ia.cmp(&ib);
            };
            a.scheduled_arr_min
                .cmp(&b.scheduled_arr_min)
                .then_with(|| a.transfers.cmp(&b.transfers))
                .then_with(|| {
                    a.scheduled_duration_min
                        .total_cmp(&b.scheduled_duration_min)
                })
                .then_with(|| a.id.cmp(&b.id))
        });
        primaries.truncate(max_primary_canceled);
        primary_canceled_indices.extend(primaries);
    }
    let mut tagged: Vec<(bool, ItineraryApiView)> = kept
        .drain(..)
        .enumerate()
        .map(|(idx, it)| {
            let is_dup_canceled = it.is_canceled && !primary_canceled_indices.contains(&idx);
            (is_dup_canceled, it)
        })
        .collect();
    tagged.sort_by(|(a_dup, a), (b_dup, b)| {
        let a_sim = touches_sim(a);
        let b_sim = touches_sim(b);
        let a_deprio = *a_dup && !a_sim;
        let b_deprio = *b_dup && !b_sim;
        let aw = is_winner(&a.id);
        let bw = is_winner(&b.id);
        a_deprio
            .cmp(&b_deprio)
            .then_with(|| b_sim.cmp(&a_sim))
            .then_with(|| bw.cmp(&aw))
            .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
            .then_with(|| a.transfers.cmp(&b.transfers))
            .then_with(|| {
                a.scheduled_duration_min
                    .total_cmp(&b.scheduled_duration_min)
            })
            .then_with(|| a.id.cmp(&b.id))
    });
    tagged.truncate(effective_limit);
    kept.extend(tagged.into_iter().map(|(_, it)| it));
}
