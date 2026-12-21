#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace rtr::gateway {

inline constexpr std::int64_t kJourneyUidTimeToleranceSec = 120;  // ±120s numeric range

inline std::string normalize_token(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s) {
    if (!std::isspace(ch)) {
      out.push_back(static_cast<char>(std::toupper(ch)));
    }
  }
  return out;
}

inline std::string normalize_station_cluster(std::string_view s) {
  std::string lowered;
  lowered.reserve(s.size());
  bool prev_space = true;
  for (unsigned char ch : s) {
    if (std::isspace(ch)) {
      if (!prev_space) {
        lowered.push_back(' ');
        prev_space = true;
      }
    } else {
      lowered.push_back(static_cast<char>(std::tolower(ch)));
      prev_space = false;
    }
  }
  while (!lowered.empty() && lowered.back() == ' ') {
    lowered.pop_back();
  }
  auto erase_all = [&](std::string_view needle) {
    std::size_t pos = 0;
    while ((pos = lowered.find(needle, pos)) != std::string::npos) {
      lowered.erase(pos, needle.size());
    }
  };
  erase_all(" (main)");
  erase_all("(main)");
  erase_all(" am main");
  return lowered;
}

// Deterministic 64-bit FNV-1a hex digest (16 lowercase hex chars).
// Used for stable cross-process identity keys with ZERO external crypto deps.
inline std::string fnv1a_hex16(std::string_view payload) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (unsigned char ch : payload) {
    hash ^= static_cast<std::uint64_t>(ch);
    hash *= 1099511628211ULL;
  }
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << hash;
  return oss.str();
}

// Namespaced operator_uid: "<agency_or_feed>:<provider_token>"
// Never uses raw GTFS trip_id.
inline std::string make_operator_uid(std::string_view feed_ns,
                                     std::string_view agency_id,
                                     std::string_view train_cat) {
  auto ns = normalize_token(feed_ns);
  if (ns.empty()) {
    ns = "UNK";
  }
  auto ag = normalize_token(agency_id);
  if (ag.empty()) {
    ag = normalize_token(train_cat);
  }
  if (ag.empty()) {
    ag = "GEN";
  }
  return ns + ":" + ag;
}

// journey_uid v2:
//   Hash contains ONLY rollover-stable structural identity:
//     operator_uid | line_token | from_cluster | to_cluster | service_date
//   It deliberately EXCLUDES:
//     - raw GTFS trip_id
//     - round_to_2min() bucketed departure time (avoids bucket-edge flips)
//
// Matching against RtrpSnapshot uses the numeric sched_dep_epoch_sec with a
// strict ±120s range check (`std::abs(a - b) <= 120`).
struct JourneyUidV2 {
  std::string operator_uid;
  std::string line_token;
  std::string from_cluster;
  std::string to_cluster;
  std::string service_date;          // YYYY-MM-DD
  std::int64_t sched_dep_epoch_sec;  // exact numeric timestamp (NOT rounded)
  std::string hash_id;               // "v2:<operator_uid>:<16hex>"
};

inline JourneyUidV2 build_journey_uid_v2(std::string_view feed_ns,
                                         std::string_view agency_id,
                                         std::string_view route_short,
                                         std::string_view train_cat,
                                         std::string_view from_station,
                                         std::string_view to_station,
                                         std::string_view service_date,
                                         std::int64_t sched_dep_epoch_sec) {
  JourneyUidV2 uid;
  uid.operator_uid = make_operator_uid(feed_ns, agency_id, train_cat);
  uid.line_token = normalize_token(route_short.empty() ? train_cat : route_short);
  uid.from_cluster = normalize_station_cluster(from_station);
  uid.to_cluster = normalize_station_cluster(to_station);
  uid.service_date = std::string(service_date);
  uid.sched_dep_epoch_sec = sched_dep_epoch_sec;

  // Deliberately NO departure timestamp / round_to_2min inside the hash!
  std::string canonical;
  canonical.reserve(uid.operator_uid.size() + uid.line_token.size() +
                    uid.from_cluster.size() + uid.to_cluster.size() +
                    uid.service_date.size() + 8);
  canonical.append(uid.operator_uid);
  canonical.push_back('|');
  canonical.append(uid.line_token);
  canonical.push_back('|');
  canonical.append(uid.from_cluster);
  canonical.push_back('|');
  canonical.append(uid.to_cluster);
  canonical.push_back('|');
  canonical.append(uid.service_date);

  uid.hash_id = "v2:" + uid.operator_uid + ":" + fnv1a_hex16(canonical);
  return uid;
}

struct RtrpEventRef {
  std::string journey_uid_hash;      // "v2:<operator_uid>:<16hex>"
  std::string operator_uid;
  std::int64_t sched_dep_epoch_sec{0};
  std::uint32_t event_idx{0};
};

struct RtrpMatchResult {
  enum class Status { kUnmatched, kMatched, kAmbiguous };
  Status status{Status::kUnmatched};
  std::optional<std::uint32_t> event_idx;
  std::int64_t abs_dep_diff_sec{0};
  std::size_t candidates_in_range{0};
};

// Numeric ±120s range match on identical journey_uid v2 hash_id.
// Picks the unique closest event within ±tolerance_sec; marks ambiguous if two
// distinct events tie for closest distance within the tolerance window.
inline RtrpMatchResult match_journey_uid_v2(
    JourneyUidV2 const& query,
    std::vector<RtrpEventRef> const& index,
    std::int64_t tolerance_sec = kJourneyUidTimeToleranceSec) {
  RtrpMatchResult res;
  std::int64_t best_diff = tolerance_sec + 1;
  std::size_t best_count = 0;
  std::optional<std::uint32_t> best_idx;

  for (auto const& ref : index) {
    if (ref.journey_uid_hash != query.hash_id) {
      continue;
    }
    if (ref.operator_uid != query.operator_uid) {
      continue;
    }
    // Avoid signed overflow on extreme epoch differences.
    auto const hi = std::max(ref.sched_dep_epoch_sec, query.sched_dep_epoch_sec);
    auto const lo = std::min(ref.sched_dep_epoch_sec, query.sched_dep_epoch_sec);
    auto const udiff =
        static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
    if (tolerance_sec < 0 || udiff > static_cast<std::uint64_t>(tolerance_sec)) {
      continue;
    }
    auto const diff = static_cast<std::int64_t>(udiff);
    ++res.candidates_in_range;
    if (diff < best_diff) {
      best_diff = diff;
      best_idx = ref.event_idx;
      best_count = 1;
    } else if (diff == best_diff) {
      ++best_count;
    }
  }

  if (res.candidates_in_range == 0) {
    res.status = RtrpMatchResult::Status::kUnmatched;
    return res;
  }
  res.abs_dep_diff_sec = best_diff;
  if (best_count == 1 && best_idx.has_value()) {
    res.status = RtrpMatchResult::Status::kMatched;
    res.event_idx = best_idx;
  } else {
    res.status = RtrpMatchResult::Status::kAmbiguous;
  }
  return res;
}

}  // namespace rtr::gateway
