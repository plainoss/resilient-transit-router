#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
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

inline std::string candidate_leg_trip_uid(CandidateLeg const& leg) {
  if (!leg.journey_uid.empty()) {
    return leg.journey_uid;
  }
  return leg.from_id + "|" + leg.to_id + "|" +
         std::to_string(leg.sched_dep_epoch_sec) + "|" + leg.route_short;
}

// Applies backward MEAT DP over candidate journeys produced by the nigiri K=4
// sweep WITHOUT modifying any motis-project/nigiri internals (0 LOC in nigiri).
// Falls back cleanly (preserving Phase A ordering) when no transfer overrides,
// sub-minute delay entries, or corridor bounds are loaded.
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
  if (overrides.size() == 0 && delay_overlay.size() == 0 &&
      corridor.size() == 0) {
    out.fallback_no_overlay = true;
    return out;
  }

  // Deduplicate legs into TimeExpandedTrip records keyed by trip_uid, merging
  // stops by stop_idx sorted ascending.
  std::unordered_map<std::string, std::size_t> trip_map;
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
    TimeExpandedTrip t;
    t.trip_uid = std::move(uid);
    t.route_short = leg.route_short;
    t.is_canceled = leg.is_canceled;
    t.is_partial_cancel = leg.is_partial_cancel;
    trips.push_back(std::move(t));
    return trips.back();
  };

  auto upsert_stop = [](TimeExpandedTrip& t, TimeExpandedStopEvent ev) {
    for (auto& existing : t.stops) {
      if (existing.stop_idx == ev.stop_idx) {
        if (existing.arr_track.empty() && !ev.arr_track.empty()) {
          existing.arr_track = ev.arr_track;
        }
        if (existing.dep_track.empty() && !ev.dep_track.empty()) {
          existing.dep_track = ev.dep_track;
        }
        existing.is_canceled = existing.is_canceled || ev.is_canceled;
        return;
      }
    }
    t.stops.push_back(std::move(ev));
  };

  for (auto const& cand : candidates) {
    for (auto const& leg : cand.legs) {
      if (leg.is_footpath) {
        continue;
      }
      auto& trip = get_or_create_trip(leg);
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
          });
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
          });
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

  MeatConfig cfg;
  cfg.destination_station_id = destination_station_id;
  cfg.deadline_epoch_sec = deadline_epoch_sec;
  cfg.max_transfers = max_transfers;
  cfg.default_min_transfer_sec = default_min_transfer_sec;
  cfg.use_openboards_real = use_openboards_real;

  auto const dp = run_backward_meat_dp(trips, overrides, delay_overlay,
                                       corridor, cfg, p_catch_fn);

  out.applied = true;
  out.trips_indexed = trips.size();
  out.overrides_applied = dp.stats.overrides_applied;
  out.subminute_events_used = dp.stats.subminute_events_used;
  out.states_pruned_corridor = dp.stats.states_pruned_corridor;

  for (auto& cand : candidates) {
    bool found_entry = false;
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

      if (auto const e =
              delay_overlay.get_entry(uid, enter_idx, DelayEventType::kDep);
          e.has_value()) {
        leg.sub_min_dep_delay_sec = delay_overlay.resolve_delay_sec(
            uid, enter_idx, DelayEventType::kDep, use_openboards_real);
        any_submin = true;
      }
      if (auto const e =
              delay_overlay.get_entry(uid, exit_idx, DelayEventType::kArr);
          e.has_value()) {
        leg.sub_min_arr_delay_sec = delay_overlay.resolve_delay_sec(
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

    if (found_entry) {
      cand.meat_p_catch_min = min_p_catch;
      cand.meat_slack_sec = first_slack;
      cand.meat_override_applied = any_override;
      cand.meat_subminute_applied = any_submin;
      ++out.candidates_rescored;
    }
  }

  std::stable_sort(candidates.begin(), candidates.end(),
                   [](CandidateJourney const& a, CandidateJourney const& b) {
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
