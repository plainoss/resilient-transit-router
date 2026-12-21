#include "meat_nigiri.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace rtr::gateway::meat {

namespace {

constexpr char const* kWildcard = "*";

struct ResolvedStopTime {
  std::int64_t arr_epoch_sec{0};
  std::int64_t dep_epoch_sec{0};
  double arr_delay_sec_real{0.0};
  double dep_delay_sec_real{0.0};
  bool is_canceled{false};
  bool used_subminute{false};
  bool arr_clamped{false};
  bool dep_clamped{false};
};

}  // namespace

// ---------------------------------------------------------------------------
// TransferOverrideTable
// ---------------------------------------------------------------------------

void TransferOverrideTable::upsert(TransferOverrideKey key,
                                   TransferOverride value) {
  table_[std::move(key)] = std::move(value);
}

void TransferOverrideTable::set_systemanschluss(std::string station_id,
                                                std::string from_route,
                                                std::string to_route,
                                                std::int32_t min_transfer_sec,
                                                bool guaranteed,
                                                std::string label) {
  table_[TransferOverrideKey{
      .station_id = std::move(station_id),
      .from_route = std::move(from_route),
      .to_route = std::move(to_route),
      .from_track = kWildcard,
      .to_track = kWildcard,
  }] = TransferOverride{
      .kind = TransferOverrideKind::kSystemanschluss,
      .min_transfer_sec = min_transfer_sec,
      .extra_buffer_sec = 0,
      .guaranteed = guaranteed,
      .label = std::move(label),
  };
}

void TransferOverrideTable::set_kopfbahnhof(std::string station_id,
                                            std::string from_track,
                                            std::string to_track,
                                            std::int32_t min_transfer_sec,
                                            std::int32_t extra_buffer_sec,
                                            std::string label) {
  table_[TransferOverrideKey{
      .station_id = std::move(station_id),
      .from_route = kWildcard,
      .to_route = kWildcard,
      .from_track = std::move(from_track),
      .to_track = std::move(to_track),
  }] = TransferOverride{
      .kind = TransferOverrideKind::kKopfbahnhof,
      .min_transfer_sec = min_transfer_sec,
      .extra_buffer_sec = extra_buffer_sec,
      .guaranteed = false,
      .label = std::move(label),
  };
}

void TransferOverrideTable::set_hub_platform_min(std::string station_id,
                                                 std::int32_t min_transfer_sec,
                                                 std::int32_t extra_buffer_sec,
                                                 std::string label) {
  table_[TransferOverrideKey{
      .station_id = std::move(station_id),
      .from_route = kWildcard,
      .to_route = kWildcard,
      .from_track = kWildcard,
      .to_track = kWildcard,
  }] = TransferOverride{
      .kind = TransferOverrideKind::kHubPlatform,
      .min_transfer_sec = min_transfer_sec,
      .extra_buffer_sec = extra_buffer_sec,
      .guaranteed = false,
      .label = std::move(label),
  };
}

std::optional<TransferOverride> TransferOverrideTable::lookup(
    std::string const& station_id,
    std::string const& from_route,
    std::string const& to_route,
    std::string const& from_track,
    std::string const& to_track) const {
  auto try_find = [&](std::string const& fr, std::string const& tr,
                      std::string const& ft,
                      std::string const& tt) -> std::optional<TransferOverride> {
    auto it = table_.find(TransferOverrideKey{station_id, fr, tr, ft, tt});
    if (it != table_.end()) {
      return it->second;
    }
    return std::nullopt;
  };

  // 1. Exact route + track match
  if (auto r = try_find(from_route, to_route, from_track, to_track)) {
    return r;
  }
  // 2. Systemanschluss (route pair)
  if (auto r = try_find(from_route, to_route, kWildcard, kWildcard)) {
    return r;
  }
  // 3. Kopfbahnhof / platform pair
  if (auto r = try_find(kWildcard, kWildcard, from_track, to_track)) {
    return r;
  }
  // 4. Station-level hub_platforms_cfg override
  return try_find(kWildcard, kWildcard, kWildcard, kWildcard);
}

std::int32_t TransferOverrideTable::effective_min_transfer_sec(
    std::string const& station_id,
    std::string const& from_route,
    std::string const& to_route,
    std::string const& from_track,
    std::string const& to_track,
    std::int32_t default_min_sec,
    TransferOverride* matched_out) const {
  auto ov = lookup(station_id, from_route, to_route, from_track, to_track);
  if (!ov.has_value()) {
    return default_min_sec;
  }
  if (matched_out != nullptr) {
    *matched_out = *ov;
  }
  auto const ov_total = ov->min_transfer_sec + ov->extra_buffer_sec;
  if (ov->kind == TransferOverrideKind::kSystemanschluss && ov->guaranteed) {
    return ov_total;
  }
  return std::max(default_min_sec, ov_total);
}

// ---------------------------------------------------------------------------
// Monotonic sub-minute delay propagation & overlay
// ---------------------------------------------------------------------------

PropagatedDelay propagate_monotonic_delay_sec(
    std::int64_t static_epoch_sec,
    std::int32_t raw_delay_sec,
    std::optional<std::int64_t> min_epoch_sec) {
  auto const new_epoch = static_epoch_sec + static_cast<std::int64_t>(raw_delay_sec);
  auto const lower_bounded =
      min_epoch_sec.has_value() ? std::max(*min_epoch_sec, new_epoch) : new_epoch;
  auto const clamped_delay =
      static_cast<std::int32_t>(lower_bounded - static_epoch_sec);
  return PropagatedDelay{
      .effective_epoch_sec = lower_bounded,
      .clamped_delay_sec = clamped_delay,
      .was_clamped = (lower_bounded != new_epoch),
  };
}

void SubMinuteDelayOverlay::set_entry(DelayOverlayKey key,
                                      DelayOverlayEntry entry) {
  entries_[std::move(key)] = std::move(entry);
}

void SubMinuteDelayOverlay::set_trip_canceled(std::string const& trip_uid,
                                              bool partial) {
  canceled_trips_[trip_uid] = partial;
}

std::optional<DelayOverlayEntry> SubMinuteDelayOverlay::get_entry(
    std::string const& trip_uid,
    std::uint16_t stop_idx,
    DelayEventType event_type) const {
  auto it = entries_.find(DelayOverlayKey{trip_uid, stop_idx, event_type});
  if (it == entries_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::int32_t SubMinuteDelayOverlay::resolve_delay_sec(
    std::string const& trip_uid,
    std::uint16_t stop_idx,
    DelayEventType event_type,
    bool use_openboards_real,
    DelaySource* source_out) const {
  auto const real =
      resolve_delay_sec_real(trip_uid, stop_idx, event_type, use_openboards_real,
                             source_out);
  return static_cast<std::int32_t>(std::llround(real));
}

double SubMinuteDelayOverlay::resolve_delay_sec_real(
    std::string const& trip_uid,
    std::uint16_t stop_idx,
    DelayEventType event_type,
    bool use_openboards_real,
    DelaySource* source_out) const {
  auto it = entries_.find(DelayOverlayKey{trip_uid, stop_idx, event_type});
  if (it == entries_.end()) {
    if (source_out != nullptr) {
      *source_out = DelaySource::kStatic;
    }
    return 0.0;
  }
  auto const& e = it->second;
  if (use_openboards_real && e.openboards_real_delay_sec.has_value()) {
    if (source_out != nullptr) {
      *source_out = DelaySource::kOpenBoardsReal;
    }
    return *e.openboards_real_delay_sec;
  }
  if (source_out != nullptr) {
    *source_out = e.source;
  }
  return static_cast<double>(e.delay_sec);
}

bool SubMinuteDelayOverlay::is_stop_canceled(std::string const& trip_uid,
                                             std::uint16_t stop_idx,
                                             DelayEventType event_type) const {
  if (auto it = canceled_trips_.find(trip_uid); it != canceled_trips_.end()) {
    if (!it->second) {
      return true;  // full trip cancellation
    }
  }
  auto it = entries_.find(DelayOverlayKey{trip_uid, stop_idx, event_type});
  if (it != entries_.end() && it->second.is_canceled) {
    return true;
  }
  return false;
}

bool SubMinuteDelayOverlay::is_trip_partial_cancel(
    std::string const& trip_uid) const {
  auto it = canceled_trips_.find(trip_uid);
  if (it != canceled_trips_.end() && it->second) {
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// CorridorEnvelope
// ---------------------------------------------------------------------------

void CorridorEnvelope::set_bound(std::string station_id,
                                 std::int32_t min_remaining_sec,
                                 std::uint8_t min_remaining_transfers) {
  bounds_[std::move(station_id)] = StationBound{
      .min_remaining_sec = min_remaining_sec,
      .min_remaining_transfers = min_remaining_transfers,
  };
}

std::optional<StationBound> CorridorEnvelope::get_bound(
    std::string const& station_id) const {
  auto it = bounds_.find(station_id);
  if (it == bounds_.end()) {
    return std::nullopt;
  }
  return it->second;
}

bool CorridorEnvelope::is_pruned(std::string const& station_id,
                                 std::int64_t current_epoch_sec,
                                 std::int64_t deadline_epoch_sec,
                                 std::uint8_t transfers_used,
                                 std::uint8_t max_transfers) const {
  if (bounds_.empty()) {
    return false;
  }
  auto it = bounds_.find(station_id);
  if (it == bounds_.end()) {
    return true;
  }
  auto const& b = it->second;
  if (b.min_remaining_sec == std::numeric_limits<std::int32_t>::max()) {
    return true;
  }
  if (static_cast<std::int32_t>(transfers_used) +
          static_cast<std::int32_t>(b.min_remaining_transfers) >
      static_cast<std::int32_t>(max_transfers)) {
    return true;
  }
  return current_epoch_sec + static_cast<std::int64_t>(b.min_remaining_sec) >
         deadline_epoch_sec;
}

// ---------------------------------------------------------------------------
// Catch probability & Backward MEAT DP
// ---------------------------------------------------------------------------

double default_catch_probability(
    double slack_sec,
    std::optional<TransferOverride> const& override_opt,
    MeatConfig const& cfg) {
  if (slack_sec < -1e-6) {
    return 0.0;
  }
  double const scale = std::max(1.0, cfg.catch_logistic_scale_sec);
  double p = 1.0 / (1.0 + std::exp(-(slack_sec / scale)));
  if (override_opt.has_value() &&
      override_opt->kind == TransferOverrideKind::kSystemanschluss &&
      override_opt->guaranteed) {
    p = std::max(p, cfg.guaranteed_catch_floor);
  }
  return std::clamp(p, 0.0, 1.0);
}

MeatResult run_backward_meat_dp(std::vector<TimeExpandedTrip> const& trips,
                                TransferOverrideTable const& overrides,
                                SubMinuteDelayOverlay const& delay_overlay,
                                CorridorEnvelope const& corridor,
                                MeatConfig const& cfg,
                                CatchProbFn const& p_catch_fn) {
  MeatResult result;

  // 1. Materialize resolved stop times using monotonic sub-minute delay propagation.
  struct TripResolved {
    std::size_t trip_idx{0};
    std::vector<ResolvedStopTime> stops;
  };
  std::vector<TripResolved> resolved(trips.size());

  // Index boardable departures by station for fast transfer candidate lookup.
  struct DepRef {
    std::size_t trip_idx{0};
    std::size_t stop_pos{0};
    std::int64_t dep_epoch_sec{0};
  };
  std::unordered_map<std::string, std::vector<DepRef>> departures_by_station;

  // Collect all (trip_idx, stop_pos) states to process backwards by arrival time.
  struct StateNode {
    std::size_t trip_idx{0};
    std::size_t stop_pos{0};
    std::int64_t arr_epoch_sec{0};
  };
  std::vector<StateNode> nodes;

  for (std::size_t ti = 0; ti < trips.size(); ++ti) {
    auto const& trip = trips[ti];
    resolved[ti].trip_idx = ti;
    resolved[ti].stops.resize(trip.stops.size());

    std::optional<std::int64_t> prev_time;
    for (std::size_t si = 0; si < trip.stops.size(); ++si) {
      auto const& st = trip.stops[si];
      DelaySource arr_src = DelaySource::kStatic;
      DelaySource dep_src = DelaySource::kStatic;

      auto const arr_delay_real = delay_overlay.resolve_delay_sec_real(
          trip.trip_uid, st.stop_idx, DelayEventType::kArr,
          cfg.use_openboards_real, &arr_src);
      auto const dep_delay_real = delay_overlay.resolve_delay_sec_real(
          trip.trip_uid, st.stop_idx, DelayEventType::kDep,
          cfg.use_openboards_real, &dep_src);

      auto const arr_prop = propagate_monotonic_delay_sec(
          st.sched_arr_epoch_sec,
          static_cast<std::int32_t>(std::llround(arr_delay_real)),
          prev_time);
      prev_time = arr_prop.effective_epoch_sec;

      auto const dep_prop = propagate_monotonic_delay_sec(
          st.sched_dep_epoch_sec,
          static_cast<std::int32_t>(std::llround(dep_delay_real)),
          prev_time);
      prev_time = dep_prop.effective_epoch_sec;

      if (arr_prop.was_clamped) {
        ++result.stats.clamped_propagations;
      }
      if (dep_prop.was_clamped) {
        ++result.stats.clamped_propagations;
      }

      bool const submin =
          (arr_src != DelaySource::kStatic &&
           std::fmod(std::fabs(arr_delay_real), 60.0) > 1e-6) ||
          (dep_src != DelaySource::kStatic &&
           std::fmod(std::fabs(dep_delay_real), 60.0) > 1e-6) ||
          (arr_src == DelaySource::kOpenBoardsReal) ||
          (dep_src == DelaySource::kOpenBoardsReal);
      if (submin) {
        ++result.stats.subminute_events_used;
      }

      bool const canceled =
          trip.is_canceled || st.is_canceled ||
          delay_overlay.is_stop_canceled(trip.trip_uid, st.stop_idx,
                                         DelayEventType::kArr) ||
          delay_overlay.is_stop_canceled(trip.trip_uid, st.stop_idx,
                                         DelayEventType::kDep);

      resolved[ti].stops[si] = ResolvedStopTime{
          .arr_epoch_sec = arr_prop.effective_epoch_sec,
          .dep_epoch_sec = dep_prop.effective_epoch_sec,
          .arr_delay_sec_real = arr_delay_real,
          .dep_delay_sec_real = dep_delay_real,
          .is_canceled = canceled,
          .used_subminute = submin,
          .arr_clamped = arr_prop.was_clamped,
          .dep_clamped = dep_prop.was_clamped,
      };

      nodes.push_back(StateNode{ti, si, arr_prop.effective_epoch_sec});
      if (si + 1 < trip.stops.size()) {
        departures_by_station[st.station_id].push_back(
            DepRef{ti, si, dep_prop.effective_epoch_sec});
      }
    }
  }

  for (auto& [station, deps] : departures_by_station) {
    std::sort(deps.begin(), deps.end(), [](DepRef const& a, DepRef const& b) {
      return a.dep_epoch_sec < b.dep_epoch_sec;
    });
  }

  // Sort states backwards by arrival time (latest first).
  std::sort(nodes.begin(), nodes.end(),
            [](StateNode const& a, StateNode const& b) {
              if (a.arr_epoch_sec != b.arr_epoch_sec) {
                return a.arr_epoch_sec > b.arr_epoch_sec;
              }
              if (a.trip_idx != b.trip_idx) {
                return a.trip_idx > b.trip_idx;
              }
              return a.stop_pos > b.stop_pos;
            });

  // 2. Backward MEAT DP over transfers_used from max_transfers down to 0.
  auto const unreachable_val =
      static_cast<double>(cfg.deadline_epoch_sec + cfg.unreachable_penalty_sec);

  for (int t_rem = static_cast<int>(cfg.max_transfers); t_rem >= 0; --t_rem) {
    auto const transfers_used = static_cast<std::uint8_t>(t_rem);

    for (auto const& node : nodes) {
      ++result.stats.states_total;
      auto const& trip = trips[node.trip_idx];
      auto const& st = trip.stops[node.stop_pos];
      auto const& rstop = resolved[node.trip_idx].stops[node.stop_pos];

      MeatStateKey key{trip.trip_uid, st.stop_idx, transfers_used};

      // Base case: arrived at destination.
      if (st.station_id == cfg.destination_station_id && !rstop.is_canceled) {
        MeatStateValue v;
        v.expected_arr_epoch_sec = static_cast<double>(rstop.arr_epoch_sec);
        v.safe_arr_epoch_sec = static_cast<double>(rstop.arr_epoch_sec);
        v.p_catch_primary = 1.0;
        v.p_reach_deadline =
            rstop.arr_epoch_sec <= cfg.deadline_epoch_sec ? 1.0 : 0.0;
        v.action = MeatActionKind::kArrived;
        v.subminute_applied = rstop.used_subminute;
        result.policy.emplace(std::move(key), std::move(v));
        ++result.stats.states_evaluated;
        continue;
      }

      // Corridor pruning check (one_to_all<kBackward> / bmrap lower bound).
      if (corridor.is_pruned(st.station_id, rstop.arr_epoch_sec,
                             cfg.deadline_epoch_sec, transfers_used,
                             cfg.max_transfers)) {
        ++result.stats.states_pruned_corridor;
        continue;
      }

      ++result.stats.states_evaluated;

      MeatStateValue best;
      best.expected_arr_epoch_sec = unreachable_val;
      best.safe_arr_epoch_sec = unreachable_val;
      best.p_catch_primary = 0.0;
      best.p_reach_deadline = 0.0;
      best.action = MeatActionKind::kUnreachable;
      best.subminute_applied = rstop.used_subminute;

      // Option A: stay on current trip to next stop (if not canceled).
      if (node.stop_pos + 1 < trip.stops.size() && !rstop.is_canceled) {
        auto const& next_st = trip.stops[node.stop_pos + 1];
        auto const& next_rstop = resolved[node.trip_idx].stops[node.stop_pos + 1];
        if (!next_rstop.is_canceled) {
          ++result.stats.transitions_evaluated;
          auto it = result.policy.find(
              MeatStateKey{trip.trip_uid, next_st.stop_idx, transfers_used});
          if (it != result.policy.end()) {
            best = it->second;
            best.action = MeatActionKind::kStayOnTrip;
            best.next_trip_uid = trip.trip_uid;
            best.next_stop_idx = next_st.stop_idx;
            best.p_catch_primary = 1.0;
            best.subminute_applied = rstop.used_subminute || it->second.subminute_applied;
          }
        } else {
          ++result.stats.canceled_targets_skipped;
        }
      }

      // Option B: transfer at current station (requires transfers_used < max_transfers).
      if (transfers_used < cfg.max_transfers) {
        auto dep_it = departures_by_station.find(st.station_id);
        if (dep_it != departures_by_station.end()) {
          struct TransferCand {
            double arr_exp{0.0};
            double arr_safe{0.0};
            double p_catch{0.0};
            double p_reach{0.0};
            double slack_sec{0.0};
            std::int32_t eff_min_sec{0};
            bool ov_applied{false};
            bool submin{false};
            std::string trip_uid;
            std::uint16_t stop_idx{0};
          };
          std::vector<TransferCand> cands;

          for (auto const& dep_ref : dep_it->second) {
            if (dep_ref.trip_idx == node.trip_idx) {
              continue;
            }
            auto const& target_trip = trips[dep_ref.trip_idx];
            auto const& target_st = target_trip.stops[dep_ref.stop_pos];
            auto const& target_rstop =
                resolved[dep_ref.trip_idx].stops[dep_ref.stop_pos];

            if (target_rstop.is_canceled) {
              ++result.stats.canceled_targets_skipped;
              continue;
            }
            if (target_rstop.dep_epoch_sec < rstop.arr_epoch_sec) {
              continue;
            }

            // Look up sibling transfer override (Systemanschluss / Kopfbahnhof / hub).
            TransferOverride matched_ov;
            bool has_ov = false;
            auto const ov_opt = overrides.lookup(st.station_id, trip.route_short,
                                                 target_trip.route_short,
                                                 st.arr_track, target_st.dep_track);
            std::int32_t eff_min_sec = cfg.default_min_transfer_sec;
            if (ov_opt.has_value()) {
              has_ov = true;
              matched_ov = *ov_opt;
              eff_min_sec = overrides.effective_min_transfer_sec(
                  st.station_id, trip.route_short, target_trip.route_short,
                  st.arr_track, target_st.dep_track, cfg.default_min_transfer_sec);
            }

            // Exact sub-minute slack in seconds (preserves REAL OpenBoards delay)
            // while respecting monotonic clamping floor when clamped.
            double const effective_dep_real =
                target_rstop.dep_clamped
                    ? static_cast<double>(target_rstop.dep_epoch_sec)
                    : static_cast<double>(target_st.sched_dep_epoch_sec) +
                          target_rstop.dep_delay_sec_real;
            double const effective_arr_real =
                rstop.arr_clamped
                    ? static_cast<double>(rstop.arr_epoch_sec)
                    : static_cast<double>(st.sched_arr_epoch_sec) +
                          rstop.arr_delay_sec_real;
            double const slack_sec =
                effective_dep_real - effective_arr_real -
                static_cast<double>(eff_min_sec);

            if (slack_sec < 0.0) {
              continue;
            }

            // Follow target trip to its next stop to get downstream value.
            if (dep_ref.stop_pos + 1 >= target_trip.stops.size()) {
              continue;
            }
            auto const& tgt_next_st = target_trip.stops[dep_ref.stop_pos + 1];
            auto const& tgt_next_rstop =
                resolved[dep_ref.trip_idx].stops[dep_ref.stop_pos + 1];
            if (tgt_next_rstop.is_canceled) {
              ++result.stats.canceled_targets_skipped;
              continue;
            }

            auto down_it = result.policy.find(MeatStateKey{
                target_trip.trip_uid, tgt_next_st.stop_idx,
                static_cast<std::uint8_t>(transfers_used + 1)});
            if (down_it == result.policy.end()) {
              continue;
            }
            ++result.stats.transitions_evaluated;
            if (has_ov) {
              ++result.stats.overrides_applied;
            }

            double const p_catch = p_catch_fn(slack_sec, ov_opt, cfg);
            cands.push_back(TransferCand{
                .arr_exp = down_it->second.expected_arr_epoch_sec,
                .arr_safe = down_it->second.safe_arr_epoch_sec,
                .p_catch = p_catch,
                .p_reach = down_it->second.p_reach_deadline,
                .slack_sec = slack_sec,
                .eff_min_sec = eff_min_sec,
                .ov_applied = has_ov,
                .submin = rstop.used_subminute || target_rstop.used_subminute ||
                          down_it->second.subminute_applied,
                .trip_uid = target_trip.trip_uid,
                .stop_idx = target_st.stop_idx,
            });
          }

          // Snapshot baseline stay-on-trip / unreachable fallback before the
          // candidate loop so c2's miss branch never reads c1's mutated `best`.
          double const baseline_miss_arr = best.expected_arr_epoch_sec;
          std::string const baseline_fallback_trip = best.next_trip_uid;

          // Evaluate each transfer candidate using the best safe fallback
          // *other than itself* on miss:
          // E[T] = p_catch * E[T_target] + (1 - p_catch) * E[T_fallback_other]
          for (auto const& c : cands) {
            double miss_arr = baseline_miss_arr;
            std::string fallback_for_c = baseline_fallback_trip;

            // Prefer high-confidence (p_catch >= 0.85) alternative trip.
            double safe_other_arr = unreachable_val;
            std::string safe_other_trip;
            for (auto const& d : cands) {
              if (d.trip_uid == c.trip_uid) {
                continue;
              }
              if (d.p_catch >= 0.85 && d.arr_safe < safe_other_arr) {
                safe_other_arr = d.arr_safe;
                safe_other_trip = d.trip_uid;
              }
            }
            if (!safe_other_trip.empty() && safe_other_arr < miss_arr) {
              miss_arr = safe_other_arr;
              fallback_for_c = safe_other_trip;
            } else if (miss_arr >= unreachable_val) {
              // Fall back to earliest achievable alternative trip if any.
              for (auto const& d : cands) {
                if (d.trip_uid == c.trip_uid) {
                  continue;
                }
                if (d.arr_safe < miss_arr) {
                  miss_arr = d.arr_safe;
                  fallback_for_c = d.trip_uid;
                }
              }
            }

            miss_arr = std::min(miss_arr, unreachable_val);
            double const expected_arr =
                c.p_catch * c.arr_exp + (1.0 - c.p_catch) * miss_arr;
            double const p_reach =
                c.p_catch * c.p_reach +
                (1.0 - c.p_catch) *
                    (miss_arr <= static_cast<double>(cfg.deadline_epoch_sec)
                         ? 1.0
                         : 0.0);

            // If we are forced off a canceled trip, prefer any valid fallback.
            double const penalty =
                rstop.is_canceled ? static_cast<double>(cfg.canceled_penalty_sec)
                                  : 0.0;
            double const scored_exp = expected_arr + penalty;

            if (scored_exp + 1e-6 < best.expected_arr_epoch_sec) {
              best.expected_arr_epoch_sec = scored_exp;
              best.safe_arr_epoch_sec = std::min(c.arr_safe, miss_arr) + penalty;
              best.p_catch_primary = c.p_catch;
              best.p_reach_deadline = p_reach;
              best.action = rstop.is_canceled ? MeatActionKind::kCanceledFallback
                                              : MeatActionKind::kTransfer;
              best.next_trip_uid = c.trip_uid;
              best.next_stop_idx = c.stop_idx;
              best.fallback_trip_uid = fallback_for_c;
              best.slack_sec = c.slack_sec;
              best.effective_min_transfer_sec = c.eff_min_sec;
              best.override_applied = c.ov_applied;
              best.subminute_applied = c.submin;
            }
          }
        }
      }

      result.policy.emplace(std::move(key), std::move(best));
    }
  }

  return result;
}

}  // namespace rtr::gateway::meat
