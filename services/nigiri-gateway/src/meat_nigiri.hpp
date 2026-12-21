#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rtr::gateway::meat {

// ---------------------------------------------------------------------------
// 1. Sibling transfer override table
//    Bypasses motis-project/nigiri's fixed transfer matrix without forking
//    nigiri (0 LOC modified in nigiri). Supports Systemanschluss (guaranteed
//    corridor connections), Kopfbahnhof (terminus reversal buffers), and
//    hub_platforms_cfg minimum-transfer overrides.
// ---------------------------------------------------------------------------

enum class TransferOverrideKind : std::uint8_t {
  kSystemanschluss = 0,
  kKopfbahnhof = 1,
  kHubPlatform = 2,
  kManual = 3,
};

struct TransferOverrideKey {
  std::string station_id;
  std::string from_route;  // "*" wildcard
  std::string to_route;    // "*" wildcard
  std::string from_track;  // "*" wildcard
  std::string to_track;    // "*" wildcard

  bool operator==(TransferOverrideKey const& o) const = default;
};

struct TransferOverrideKeyHash {
  std::size_t operator()(TransferOverrideKey const& k) const noexcept {
    auto mix = [](std::size_t seed, std::string const& s) noexcept {
      std::size_t h = std::hash<std::string>{}(s);
      seed ^= h + 0x9e3779b97f4a7c15ULL + (seed << 6U) + (seed >> 2U);
      return seed;
    };
    std::size_t h = mix(0, k.station_id);
    h = mix(h, k.from_route);
    h = mix(h, k.to_route);
    h = mix(h, k.from_track);
    h = mix(h, k.to_track);
    return h;
  }
};

struct TransferOverride {
  TransferOverrideKind kind{TransferOverrideKind::kHubPlatform};
  std::int32_t min_transfer_sec{0};
  std::int32_t extra_buffer_sec{0};
  bool guaranteed{false};  // e.g. Systemanschluss wait-time protection
  std::string label;
};

class TransferOverrideTable {
 public:
  void upsert(TransferOverrideKey key, TransferOverride value);

  void set_systemanschluss(std::string station_id,
                           std::string from_route,
                           std::string to_route,
                           std::int32_t min_transfer_sec,
                           bool guaranteed = true,
                           std::string label = "Systemanschluss");

  void set_kopfbahnhof(std::string station_id,
                       std::string from_track,
                       std::string to_track,
                       std::int32_t min_transfer_sec,
                       std::int32_t extra_buffer_sec = 0,
                       std::string label = "Kopfbahnhof");

  void set_hub_platform_min(std::string station_id,
                            std::int32_t min_transfer_sec,
                            std::int32_t extra_buffer_sec = 0,
                            std::string label = "hub_platforms_cfg");

  // Precedence order:
  //   1. Exact (station, from_route, to_route, from_track, to_track)
  //   2. Systemanschluss (station, from_route, to_route, "*", "*")
  //   3. Kopfbahnhof / platform pair (station, "*", "*", from_track, to_track)
  //   4. Station-level hub_platforms_cfg (station, "*", "*", "*", "*")
  std::optional<TransferOverride> lookup(std::string const& station_id,
                                         std::string const& from_route,
                                         std::string const& to_route,
                                         std::string const& from_track,
                                         std::string const& to_track) const;

  // Resolves effective minimum transfer time in seconds (sub-minute exact).
  std::int32_t effective_min_transfer_sec(std::string const& station_id,
                                          std::string const& from_route,
                                          std::string const& to_route,
                                          std::string const& from_track,
                                          std::string const& to_track,
                                          std::int32_t default_min_sec,
                                          TransferOverride* matched_out = nullptr) const;

  std::size_t size() const noexcept { return table_.size(); }
  void clear() noexcept { table_.clear(); }

 private:
  std::unordered_map<TransferOverrideKey, TransferOverride, TransferOverrideKeyHash> table_;
};

// ---------------------------------------------------------------------------
// 2. Sibling int32_t delay_sec / OpenBoards REAL overlay
//    Preserves sub-minute precision and bypasses nigiri's i32_minutes storage
//    truncation AND gtfsrt_update.cc:135 unclamped delay return bug.
// ---------------------------------------------------------------------------

enum class DelayEventType : std::uint8_t {
  kArr = 0,
  kDep = 1,
};

enum class DelaySource : std::uint8_t {
  kStatic = 0,
  kGtfsRt = 1,
  kOpenBoardsReal = 2,
  kPredicted = 3,
};

struct DelayOverlayKey {
  std::string trip_uid;
  std::uint16_t stop_idx{0};
  DelayEventType event_type{DelayEventType::kDep};

  bool operator==(DelayOverlayKey const& o) const = default;
};

struct DelayOverlayKeyHash {
  std::size_t operator()(DelayOverlayKey const& k) const noexcept {
    std::size_t h = std::hash<std::string>{}(k.trip_uid);
    h ^= (static_cast<std::size_t>(k.stop_idx) << 1U) +
         static_cast<std::size_t>(k.event_type) +
         0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    return h;
  }
};

struct DelayOverlayEntry {
  std::int32_t delay_sec{0};                      // Exact sub-minute delay in seconds
  std::optional<double> openboards_real_delay_sec;  // OpenBoards REAL prediction (seconds)
  std::int64_t updated_epoch_sec{0};
  bool is_canceled{false};
  bool is_partial_cancel{false};
  DelaySource source{DelaySource::kStatic};
};

// Clamped monotonic delay propagation mirroring the safe semantics missing at
// nigiri src/rt/gtfsrt_update.cc:135 (which returned unclamped `delay`).
struct PropagatedDelay {
  std::int64_t effective_epoch_sec{0};
  std::int32_t clamped_delay_sec{0};
  bool was_clamped{false};
};

PropagatedDelay propagate_monotonic_delay_sec(
    std::int64_t static_epoch_sec,
    std::int32_t raw_delay_sec,
    std::optional<std::int64_t> min_epoch_sec);

class SubMinuteDelayOverlay {
 public:
  void set_entry(DelayOverlayKey key, DelayOverlayEntry entry);
  void set_trip_canceled(std::string const& trip_uid, bool partial = false);

  std::optional<DelayOverlayEntry> get_entry(std::string const& trip_uid,
                                             std::uint16_t stop_idx,
                                             DelayEventType event_type) const;

  // Returns exact delay in seconds. When use_openboards_real is true and an
  // OpenBoards REAL prediction is present, prefers it over coarse integer-min
  // GTFS-RT values.
  std::int32_t resolve_delay_sec(std::string const& trip_uid,
                                 std::uint16_t stop_idx,
                                 DelayEventType event_type,
                                 bool use_openboards_real = true,
                                 DelaySource* source_out = nullptr) const;

  double resolve_delay_sec_real(std::string const& trip_uid,
                                std::uint16_t stop_idx,
                                DelayEventType event_type,
                                bool use_openboards_real = true,
                                DelaySource* source_out = nullptr) const;

  bool is_stop_canceled(std::string const& trip_uid,
                        std::uint16_t stop_idx,
                        DelayEventType event_type) const;

  bool is_trip_fully_canceled(std::string const& trip_uid) const {
    auto it = canceled_trips_.find(trip_uid);
    return it != canceled_trips_.end() && !it->second;
  }

  bool is_trip_partial_cancel(std::string const& trip_uid) const;

  std::size_t size() const noexcept {
    return entries_.size() + canceled_trips_.size();
  }
  bool empty() const noexcept {
    return entries_.empty() && canceled_trips_.empty();
  }
  void clear() noexcept {
    entries_.clear();
    canceled_trips_.clear();
  }

 private:
  std::unordered_map<DelayOverlayKey, DelayOverlayEntry, DelayOverlayKeyHash> entries_;
  std::unordered_map<std::string, bool> canceled_trips_;  // value: is_partial_cancel
};

// ---------------------------------------------------------------------------
// 3. Corridor pruning & envelope types (matches one_to_all<kBackward> + bmrap)
// ---------------------------------------------------------------------------

struct StationBound {
  std::int32_t min_remaining_sec{std::numeric_limits<std::int32_t>::max()};
  std::uint8_t min_remaining_transfers{std::numeric_limits<std::uint8_t>::max()};
};

class CorridorEnvelope {
 public:
  void set_bound(std::string station_id,
                 std::int32_t min_remaining_sec,
                 std::uint8_t min_remaining_transfers = 0);

  std::optional<StationBound> get_bound(std::string const& station_id) const;

  // Returns true if the state is strictly unreachable within the query budget
  // (deadline_epoch_sec and max_transfers) according to the backward lower bound.
  bool is_pruned(std::string const& station_id,
                 std::int64_t current_epoch_sec,
                 std::int64_t deadline_epoch_sec,
                 std::uint8_t transfers_used,
                 std::uint8_t max_transfers) const;

  std::size_t size() const noexcept { return bounds_.size(); }
  void clear() noexcept { bounds_.clear(); }

 private:
  std::unordered_map<std::string, StationBound> bounds_;
};

// ---------------------------------------------------------------------------
// 4. Time-expanded states & Backward MEAT DP
// ---------------------------------------------------------------------------

struct TimeExpandedStopEvent {
  std::uint16_t stop_idx{0};
  std::string station_id;
  std::string arr_track;
  std::string dep_track;
  std::int64_t sched_arr_epoch_sec{0};
  std::int64_t sched_dep_epoch_sec{0};
  bool is_canceled{false};
};

struct TimeExpandedTrip {
  std::string trip_uid;
  std::string route_short;
  bool is_canceled{false};
  bool is_partial_cancel{false};
  std::vector<TimeExpandedStopEvent> stops;
};

struct MeatConfig {
  std::string destination_station_id;
  std::int64_t deadline_epoch_sec{std::numeric_limits<std::int64_t>::max() / 4};
  std::uint8_t max_transfers{4};
  std::int32_t default_min_transfer_sec{240};     // 4 min fallback
  std::int32_t canceled_penalty_sec{7200};        // 2h penalty if stranded on canceled trip
  std::int32_t unreachable_penalty_sec{14400};    // 4h penalty if no path to destination
  bool use_openboards_real{true};
  double catch_logistic_scale_sec{90.0};          // smooth sigmoid slope (1.5 min)
  double guaranteed_catch_floor{0.92};            // Systemanschluss floor when slack >= 0
};

// Returns catch probability p_catch in [0, 1] for a transfer with exact
// sub-minute slack_sec = target_dep_sec - arr_sec - effective_min_transfer_sec.
using CatchProbFn = std::function<double(double slack_sec,
                                         std::optional<TransferOverride> const& override_opt,
                                         MeatConfig const& cfg)>;

double default_catch_probability(double slack_sec,
                                 std::optional<TransferOverride> const& override_opt,
                                 MeatConfig const& cfg);

enum class MeatActionKind : std::uint8_t {
  kUnreachable = 0,
  kArrived = 1,
  kStayOnTrip = 2,
  kTransfer = 3,
  kCanceledFallback = 4,
};

struct MeatStateKey {
  std::string trip_uid;
  std::uint16_t stop_idx{0};
  std::uint8_t transfers_used{0};

  bool operator==(MeatStateKey const& o) const = default;
};

struct MeatStateKeyHash {
  std::size_t operator()(MeatStateKey const& k) const noexcept {
    std::size_t h = std::hash<std::string>{}(k.trip_uid);
    h ^= (static_cast<std::size_t>(k.stop_idx) << 8U) +
         static_cast<std::size_t>(k.transfers_used) +
         0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    return h;
  }
};

struct MeatStateValue {
  double expected_arr_epoch_sec{0.0};
  double safe_arr_epoch_sec{0.0};
  double p_catch_primary{1.0};
  double p_reach_deadline{0.0};
  MeatActionKind action{MeatActionKind::kUnreachable};
  std::string next_trip_uid;
  std::uint16_t next_stop_idx{0};
  std::string fallback_trip_uid;
  double slack_sec{0.0};
  std::int32_t effective_min_transfer_sec{0};
  bool override_applied{false};
  bool subminute_applied{false};
};

struct MeatStats {
  std::size_t states_total{0};
  std::size_t states_evaluated{0};
  std::size_t states_pruned_corridor{0};
  std::size_t transitions_evaluated{0};
  std::size_t overrides_applied{0};
  std::size_t subminute_events_used{0};
  std::size_t canceled_targets_skipped{0};
  std::size_t clamped_propagations{0};
};

struct MeatResult {
  std::unordered_map<MeatStateKey, MeatStateValue, MeatStateKeyHash> policy;
  MeatStats stats;

  std::optional<MeatStateValue> lookup(std::string const& trip_uid,
                                       std::uint16_t stop_idx,
                                       std::uint8_t transfers_used = 0) const {
    auto it = policy.find(MeatStateKey{trip_uid, stop_idx, transfers_used});
    if (it == policy.end()) {
      return std::nullopt;
    }
    return it->second;
  }
};

// Runs backward MEAT (Minimum Expected Arrival Time) dynamic programming over
// corridor-pruned time-expanded states with sibling transfer overrides and
// sub-minute delay_sec / OpenBoards REAL overlay.
MeatResult run_backward_meat_dp(std::vector<TimeExpandedTrip> const& trips,
                                TransferOverrideTable const& overrides,
                                SubMinuteDelayOverlay const& delay_overlay,
                                CorridorEnvelope const& corridor,
                                MeatConfig const& cfg,
                                CatchProbFn const& p_catch_fn = default_catch_probability);

}  // namespace rtr::gateway::meat
