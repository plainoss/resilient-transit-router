#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace rtr::gateway {

// Mirrors nigiri::routing::transfer_time_settings without pulling nigiri headers
// into core unit tests.
struct SweepProfile {
  std::string name;
  bool is_default{true};
  std::int32_t min_transfer_min{0};
  std::int32_t additional_min{0};
  float factor{1.0F};
};

// Mirrors nigiri::routing::journey::run_enter_exit for transport-level dedup.
// Using (transport_idx, day_idx, stop_enter, stop_exit) instead of formatted
// route names ensures identical runs across the K=4 sweep collapse reliably.
struct RunEnterExitKey {
  static constexpr std::uint32_t kInvalidIdx = 0xFFFF'FFFFU;

  std::uint32_t transport_idx{kInvalidIdx};
  std::int32_t day_idx{0};
  std::uint32_t rt_transport_idx{kInvalidIdx};
  std::uint16_t stop_enter{0};
  std::uint16_t stop_exit{0};
  bool is_footpath{false};
  std::string from_id;
  std::string to_id;
  std::int64_t dep_epoch_sec{0};
  std::int64_t arr_epoch_sec{0};

  // For scheduled trips (valid transport_idx), exclude rt_transport_idx so
  // RT-aware sweep journeys and static-pass journeys (rt_transport_idx ==
  // invalid) collapse cleanly. Keep rt_transport_idx only for ADDED/unscheduled
  // trips where transport_idx == kInvalidIdx.
  std::uint32_t dedup_rt_idx() const {
    return transport_idx == kInvalidIdx ? rt_transport_idx : kInvalidIdx;
  }

  auto tie() const {
    return std::tie(is_footpath, transport_idx, day_idx, stop_enter, stop_exit,
                    from_id, to_id, dep_epoch_sec, arr_epoch_sec);
  }
  bool operator==(RunEnterExitKey const& o) const {
    return tie() == o.tie() && dedup_rt_idx() == o.dedup_rt_idx();
  }
  bool operator<(RunEnterExitKey const& o) const {
    auto const lt = tie();
    auto const rt = o.tie();
    if (lt != rt) {
      return lt < rt;
    }
    return dedup_rt_idx() < o.dedup_rt_idx();
  }
};

struct CandidateLeg {
  // Namespaced identity (journey_uid v2). Raw GTFS trip_id is NEVER used as
  // the join key across feed rollovers.
  std::string operator_uid;
  std::string journey_uid;
  std::string rtrp_match_status{"unmatched"};  // matched|ambiguous|unmatched
  std::string route_short;
  std::string train_cat;
  bool is_long_distance{false};
  bool is_footpath{false};
  bool is_canceled{false};
  bool is_partial_cancel{false};
  bool from_static_pass{false};

  std::string from_id;
  std::string from_name;
  std::string to_id;
  std::string to_name;
  std::uint16_t stop_enter{0};
  std::uint16_t stop_exit{0};
  std::optional<std::string> dep_track;
  std::optional<std::string> arr_track;

  // Unix epoch seconds for exact ±120s numeric matching against RtrpSnapshot.
  std::int64_t sched_dep_epoch_sec{0};
  std::int64_t sched_arr_epoch_sec{0};
  std::int64_t rt_dep_epoch_sec{0};
  std::int64_t rt_arr_epoch_sec{0};

  // Minutes since service midnight (matches Rust montecarlo.rs LegInfo DTO).
  std::int32_t dep_min{0};
  std::int32_t arr_min{0};
  std::optional<std::int32_t> live_dep_delay_min;
  std::optional<std::int32_t> live_arr_delay_min;
  std::optional<std::int32_t> sub_min_dep_delay_sec;
  std::optional<std::int32_t> sub_min_arr_delay_sec;

  RunEnterExitKey run_key;
};

struct CandidateJourney {
  std::string id;
  std::string source_profile;  // default | min8 | min12_a5_f1.2 | min15_a10_f1.5 | static_pass | leg_alt
  bool from_static_pass{false};
  bool is_direct_alt{false};
  bool has_canceled_leg{false};
  std::uint8_t transfers{0};
  std::int64_t dep_epoch_sec{0};
  std::int64_t arr_epoch_sec{0};
  std::int32_t dep_min{0};
  std::int32_t arr_min{0};
  std::int32_t duration_min{0};
  std::vector<CandidateLeg> legs;
  std::vector<std::string> matched_profiles;
  std::optional<double> meat_expected_arr_epoch_sec;
  std::optional<double> meat_p_catch_min;
  std::optional<double> meat_slack_sec;
  bool meat_override_applied{false};
  bool meat_subminute_applied{false};
};

struct RouteRequest {
  std::string from;
  std::string to;
  std::string date;  // YYYY-MM-DD (optional)
  std::int64_t dep_epoch_sec{0};
  std::int32_t window_min{120};
  std::uint8_t max_transfers{4};
  bool include_static_pass{true};
  bool include_leg_alternatives{true};
  std::optional<bool> use_meat_dp;
  std::optional<std::int32_t> sub_min_delay_sec;
  std::optional<std::int32_t> tz_offset_min;
  std::optional<std::string> mode;
  std::optional<std::string> walk_pace;
};

struct RouteResponse {
  bool ok{true};
  std::string error;
  std::string backend{"stub"};
  std::string from;
  std::string to;
  double query_ms{0.0};
  std::size_t raw_candidates{0};
  std::size_t deduped_candidates{0};
  std::size_t static_pass_added{0};
  std::size_t leg_alt_added{0};
  bool meat_dp_enabled{false};
  bool meat_dp_applied{false};
  std::size_t meat_override_count{0};
  std::size_t meat_overrides_applied{0};
  std::size_t meat_subminute_events_used{0};
  std::vector<std::string> profiles_run;
  std::vector<CandidateJourney> candidates;
  std::vector<CandidateLeg> leg_alternatives;  // direct single-leg only
};

struct ReloadResult {
  bool ok{true};
  std::string message;
  std::uint64_t timetable_generation{0};
  std::int64_t rt_feed_timestamp{0};
};

}  // namespace rtr::gateway
