#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "meat_nigiri.hpp"
#include "types.hpp"

namespace rtr::gateway::meat {

struct MeatRerankStats {
  bool applied{false};
  bool fallback_no_overlay{false};
  std::size_t trips_indexed{0};
  std::size_t candidates_rescored{0};
  std::size_t overrides_applied{0};
  std::size_t subminute_events_used{0};
  std::size_t states_pruned_corridor{0};
};

// Returns a run-unique DP key so multiple runs of the same line/journey_uid
// (e.g. hourly ICE 512 departures) NEVER collide inside the MEAT state graph.
inline std::string candidate_leg_trip_uid(CandidateLeg const& leg) {
  std::string const base = !leg.journey_uid.empty()
                               ? leg.journey_uid
                               : (leg.from_id + "|" + leg.to_id + "|" +
                                  leg.route_short);
  if (leg.run_key.transport_idx != RunEnterExitKey::kInvalidIdx) {
    return base + "#t" + std::to_string(leg.run_key.transport_idx) + ":d" +
           std::to_string(leg.run_key.day_idx);
  }
  if (leg.run_key.rt_transport_idx != RunEnterExitKey::kInvalidIdx) {
    return base + "#rt" + std::to_string(leg.run_key.rt_transport_idx);
  }
  return base + "@" + std::to_string(leg.sched_dep_epoch_sec);
}

// Applies backward MEAT DP over candidate journeys produced by the nigiri K=4
// sweep WITHOUT modifying any motis-project/nigiri internals (0 LOC in nigiri).
// Falls back cleanly (preserving Phase A ordering) when no transfer overrides,
// sub-minute delay entries, trip cancellations, or corridor bounds are loaded.
inline MeatRerankStats apply_meat_dp_to_candidates(
    std::vector<CandidateJourney>& candidates,
    std::string const& destination_station_id,
    std::int64_t deadline_epoch_sec,
    std::uint8_t max_transfers,
    TransferOverrideTable const& overrides,
    SubMinuteDelayOverlay const& delay_overlay,
    CorridorEnvelope const& corridor,
    std::int32_t default_min_transfer_sec = 240,
    bool use_openboards_real = true,
    CatchProbFn const& p_catch_fn = default_catch_probability) {
  MeatRerankStats out;
  if (candidates.empty()) {
    return out;
  }
  if (overrides.size() == 0 && delay_overlay.empty() && corridor.size() == 0) {
    out.fallback_no_overlay = true;
    return out;
  }

  // Deduplicate legs into TimeExpandedTrip records keyed by run-unique
  // `trip_uid`, merging stops by stop_idx sorted ascending while preserving
  // arrival vs departure dwell times separately.
  std::unordered_map<std::string, std::size_t> trip_map;
  std::unordered_map<std::string, std::string> run_to_bare_juid;
  std::unordered_map<std::string, std::size_t> juid_run_count;
  std::unordered_set<std::string> valid_dest_ids;
  if (!destination_station_id.empty()) {
    valid_dest_ids.insert(destination_station_id);
  }
  std::vector<TimeExpandedTrip> trips;

  auto get_or_create_trip = [&](CandidateLeg const& leg) -> TimeExpandedTrip& {
    auto uid = candidate_leg_trip_uid(leg);
    auto it = trip_map.find(uid);
    if (it != trip_map.end()) {
      auto& t = trips[it->second];
      t.is_canceled = t.is_canceled || leg.is_canceled;
      t.is_partial_cancel = t.is_partial_cancel || leg.is_partial_cancel;
      return t;
    }
    std::size_t const idx = trips.size();
    trip_map.emplace(uid, idx);
    if (!leg.journey_uid.empty()) {
      run_to_bare_juid.emplace(uid, leg.journey_uid);
      ++juid_run_count[leg.journey_uid];
    }
    TimeExpandedTrip t;
    t.trip_uid = std::move(uid);
    t.route_short = leg.route_short;
    t.is_canceled = leg.is_canceled;
    t.is_partial_cancel = leg.is_partial_cancel;
    trips.push_back(std::move(t));
    return trips.back();
  };

  auto upsert_stop = [](TimeExpandedTrip& t, TimeExpandedStopEvent ev,
                        bool is_arr_side) {
    for (auto& existing : t.stops) {
      if (existing.stop_idx == ev.stop_idx) {
        if (is_arr_side) {
          existing.sched_arr_epoch_sec = ev.sched_arr_epoch_sec;
          if (!ev.arr_track.empty()) {
            existing.arr_track = ev.arr_track;
          }
          // Preserve existing departure dwell time unless dep wasn't set later.
          if (existing.sched_dep_epoch_sec < existing.sched_arr_epoch_sec) {
            existing.sched_dep_epoch_sec = existing.sched_arr_epoch_sec;
          }
        } else {
          existing.sched_dep_epoch_sec = ev.sched_dep_epoch_sec;
          if (!ev.dep_track.empty()) {
            existing.dep_track = ev.dep_track;
          }
          // Preserve existing arrival time when it precedes departure (dwell).
          if (existing.sched_arr_epoch_sec > existing.sched_dep_epoch_sec) {
            existing.sched_arr_epoch_sec = existing.sched_dep_epoch_sec;
          }
        }
        existing.is_canceled = existing.is_canceled || ev.is_canceled;
        return;
      }
    }
    t.stops.push_back(std::move(ev));
  };

  for (auto const& cand : candidates) {
    // Also recognize final non-footpath leg's destination stop ID so parent/
    // child station ID aliasing never strands a valid candidate.
    for (auto it = cand.legs.rbegin(); it != cand.legs.rend(); ++it) {
      if (!it->is_footpath && !it->to_id.empty()) {
        valid_dest_ids.insert(it->to_id);
        break;
      }
    }

    for (auto const& leg : cand.legs) {
      if (leg.is_footpath) {
        continue;
      }
      auto& trip = get_or_create_trip(leg);
      // Inclusive stop_enter..=stop_exit; only bump if degenerate.
      std::uint16_t const enter_idx = leg.stop_enter;
      std::uint16_t const exit_idx =
          leg.stop_exit > leg.stop_enter
              ? leg.stop_exit
              : static_cast<std::uint16_t>(leg.stop_enter + 1);

      upsert_stop(
          trip,
          TimeExpandedStopEvent{
              .stop_idx = enter_idx,
              .station_id = leg.from_id,
              .arr_track = "",
              .dep_track = leg.dep_track.value_or(""),
              .sched_arr_epoch_sec = leg.sched_dep_epoch_sec,
              .sched_dep_epoch_sec = leg.sched_dep_epoch_sec,
              .is_canceled = leg.is_canceled,
          },
          false);
      upsert_stop(
          trip,
          TimeExpandedStopEvent{
              .stop_idx = exit_idx,
              .station_id = leg.to_id,
              .arr_track = leg.arr_track.value_or(""),
              .dep_track = "",
              .sched_arr_epoch_sec = leg.sched_arr_epoch_sec,
              .sched_dep_epoch_sec = leg.sched_arr_epoch_sec,
              .is_canceled = leg.is_canceled,
          },
          true);
    }
  }

  for (auto& trip : trips) {
    std::sort(trip.stops.begin(), trip.stops.end(),
              [](TimeExpandedStopEvent const& a,
                 TimeExpandedStopEvent const& b) {
                return a.stop_idx < b.stop_idx;
              });
  }

  if (trips.empty()) {
    out.fallback_no_overlay = true;
    return out;
  }

  // Copy overlay and resolve bare `journey_uid` entries onto `run_uid` ONLY
  // when a single run matches that `journey_uid` (zero cross-run leakage for
  // hourly runs sharing a line `journey_uid`).
  SubMinuteDelayOverlay effective_overlay = delay_overlay;
  for (auto const& trip : trips) {
    auto bare_it = run_to_bare_juid.find(trip.trip_uid);
    if (bare_it == run_to_bare_juid.end()) {
      continue;
    }
    auto const& bare = bare_it->second;
    if (bare == trip.trip_uid) {
      continue;
    }
    auto cnt_it = juid_run_count.find(bare);
    if (cnt_it == juid_run_count.end() || cnt_it->second != 1) {
      continue;
    }
    if (effective_overlay.is_trip_partial_cancel(bare)) {
      effective_overlay.set_trip_canceled(trip.trip_uid, true);
    } else if (effective_overlay.is_trip_fully_canceled(bare)) {
      effective_overlay.set_trip_canceled(trip.trip_uid, false);
    }
    for (auto const& st : trip.stops) {
      for (DelayEventType ev_t :
           {DelayEventType::kArr, DelayEventType::kDep}) {
        if (!effective_overlay.get_entry(trip.trip_uid, st.stop_idx, ev_t)
                 .has_value()) {
          if (auto const bare_e =
                  delay_overlay.get_entry(bare, st.stop_idx, ev_t);
              bare_e.has_value()) {
            effective_overlay.set_entry(
                DelayOverlayKey{trip.trip_uid, st.stop_idx, ev_t}, *bare_e);
          }
        }
      }
    }
  }

  // Also ensure any trip marked fully canceled via bare/run UID is skipped
  // cleanly in DP even if stop-level entries are empty.
  for (auto& trip : trips) {
    if (effective_overlay.is_trip_fully_canceled(trip.trip_uid)) {
      trip.is_canceled = true;
    }
  }

  std::string primary_dest = destination_station_id;
  if (primary_dest.empty() && !valid_dest_ids.empty()) {
    primary_dest = *valid_dest_ids.begin();
  }
  // If any valid candidate terminates at an alternate child/parent stop ID,
  // normalize those stop IDs for DP matching only when the original stop isn't
  // already primary_dest.
  if (valid_dest_ids.size() > 1) {
    for (auto& trip : trips) {
      for (auto& st : trip.stops) {
        if (st.station_id != primary_dest &&
            valid_dest_ids.count(st.station_id) > 0) {
          st.station_id = primary_dest;
        }
      }
    }
  }

  MeatConfig cfg;
  cfg.destination_station_id = primary_dest;
  cfg.deadline_epoch_sec = deadline_epoch_sec;
  cfg.max_transfers = max_transfers;
  cfg.default_min_transfer_sec = default_min_transfer_sec;
  cfg.use_openboards_real = use_openboards_real;

  auto const dp = run_backward_meat_dp(trips, overrides, effective_overlay,
                                       corridor, cfg, p_catch_fn);

  out.applied = true;
  out.trips_indexed = trips.size();
  out.overrides_applied = dp.stats.overrides_applied;
  out.subminute_events_used = dp.stats.subminute_events_used;
  out.states_pruned_corridor = dp.stats.states_pruned_corridor;

  for (auto& cand : candidates) {
    bool found_entry = false;
    bool cand_canceled = cand.has_canceled_leg;
    std::uint8_t t_used = 0;
    double min_p_catch = 1.0;
    bool any_override = false;
    bool any_submin = false;
    std::optional<double> first_slack;

    for (auto& leg : cand.legs) {
      if (leg.is_footpath) {
        continue;
      }
      auto const uid = candidate_leg_trip_uid(leg);
      std::uint16_t const enter_idx = leg.stop_enter;
      std::uint16_t const exit_idx =
          leg.stop_exit > leg.stop_enter
              ? leg.stop_exit
              : static_cast<std::uint16_t>(leg.stop_enter + 1);

      if (effective_overlay.is_stop_canceled(uid, enter_idx,
                                             DelayEventType::kDep) ||
          effective_overlay.is_stop_canceled(uid, exit_idx,
                                             DelayEventType::kArr)) {
        leg.is_canceled = true;
        cand_canceled = true;
      }

      if (auto const e =
              effective_overlay.get_entry(uid, enter_idx, DelayEventType::kDep);
          e.has_value()) {
        leg.sub_min_dep_delay_sec = effective_overlay.resolve_delay_sec(
            uid, enter_idx, DelayEventType::kDep, use_openboards_real);
        any_submin = true;
      }
      if (auto const e =
              effective_overlay.get_entry(uid, exit_idx, DelayEventType::kArr);
          e.has_value()) {
        leg.sub_min_arr_delay_sec = effective_overlay.resolve_delay_sec(
            uid, exit_idx, DelayEventType::kArr, use_openboards_real);
        any_submin = true;
      }

      if (!found_entry) {
        if (auto const v = dp.lookup(uid, enter_idx, 0); v.has_value()) {
          cand.meat_expected_arr_epoch_sec = v->expected_arr_epoch_sec;
          found_entry = true;
          min_p_catch = std::min(min_p_catch, v->p_catch_primary);
          any_override = any_override || v->override_applied;
          any_submin = any_submin || v->subminute_applied;
          if (v->action == MeatActionKind::kTransfer ||
              v->action == MeatActionKind::kCanceledFallback) {
            first_slack = v->slack_sec;
          }
        }
      }

      if (auto const v_exit = dp.lookup(uid, exit_idx, t_used);
          v_exit.has_value()) {
        min_p_catch = std::min(min_p_catch, v_exit->p_catch_primary);
        any_override = any_override || v_exit->override_applied;
        any_submin = any_submin || v_exit->subminute_applied;
        if (!first_slack.has_value() &&
            (v_exit->action == MeatActionKind::kTransfer ||
             v_exit->action == MeatActionKind::kCanceledFallback)) {
          first_slack = v_exit->slack_sec;
        }
      }
      if (t_used < max_transfers) {
        ++t_used;
      }
    }

    cand.has_canceled_leg = cand_canceled;
    if (found_entry) {
      if (cand_canceled) {
        double const pen = static_cast<double>(cfg.canceled_penalty_sec);
        cand.meat_expected_arr_epoch_sec =
            std::max(cand.meat_expected_arr_epoch_sec.value_or(0.0),
                     static_cast<double>(cand.arr_epoch_sec) + pen);
      }
      cand.meat_p_catch_min = min_p_catch;
      cand.meat_slack_sec = first_slack;
      cand.meat_override_applied = any_override;
      cand.meat_subminute_applied = any_submin;
      ++out.candidates_rescored;
    }
  }

  std::stable_sort(candidates.begin(), candidates.end(),
                   [](CandidateJourney const& a, CandidateJourney const& b) {
                     if (a.has_canceled_leg != b.has_canceled_leg) {
                       return !a.has_canceled_leg;
                     }
                     double const ea = a.meat_expected_arr_epoch_sec.value_or(
                         static_cast<double>(a.arr_epoch_sec));
                     double const eb = b.meat_expected_arr_epoch_sec.value_or(
                         static_cast<double>(b.arr_epoch_sec));
                     if (ea != eb) {
                       return ea < eb;
                     }
                     if (a.arr_epoch_sec != b.arr_epoch_sec) {
                       return a.arr_epoch_sec < b.arr_epoch_sec;
                     }
                     return a.transfers < b.transfers;
                   });

  return out;
}

}  // namespace rtr::gateway::meat
