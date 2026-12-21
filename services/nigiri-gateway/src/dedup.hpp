#pragma once

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "types.hpp"

namespace rtr::gateway {

// Canonical dedup key across all K=4 sweep passes and static pass:
// ordered sequence of run_enter_exit keys for every leg in the journey.
using JourneyDedupKey = std::vector<RunEnterExitKey>;

inline JourneyDedupKey make_journey_dedup_key(CandidateJourney const& j) {
  JourneyDedupKey key;
  key.reserve(j.legs.size());
  for (auto const& leg : j.legs) {
    key.push_back(leg.run_key);
  }
  return key;
}

// Deduplicate candidate journeys by exact run_enter_exit sequence.
// When the same journey is discovered by multiple transfer_time_settings
// profiles, merge `matched_profiles` and keep the primary (non-static) copy.
inline std::vector<CandidateJourney> dedup_by_run_enter_exit(
    std::vector<CandidateJourney> const& raw) {
  std::map<JourneyDedupKey, std::size_t> seen;
  std::vector<CandidateJourney> out;
  out.reserve(raw.size());

  for (auto const& j : raw) {
    auto key = make_journey_dedup_key(j);
    auto it = seen.find(key);
    if (it == seen.end()) {
      auto idx = out.size();
      seen.emplace(std::move(key), idx);
      auto copy = j;
      if (!copy.source_profile.empty()) {
        if (std::find(copy.matched_profiles.begin(), copy.matched_profiles.end(),
                      copy.source_profile) == copy.matched_profiles.end()) {
          copy.matched_profiles.push_back(copy.source_profile);
        }
      }
      copy.id = "j_" + std::to_string(idx);
      out.push_back(std::move(copy));
    } else {
      auto& existing = out[it->second];
      if (!j.source_profile.empty() &&
          std::find(existing.matched_profiles.begin(),
                    existing.matched_profiles.end(),
                    j.source_profile) == existing.matched_profiles.end()) {
        existing.matched_profiles.push_back(j.source_profile);
      }
      if (j.has_canceled_leg) {
        existing.has_canceled_leg = true;
      }
      if (j.is_direct_alt) {
        existing.is_direct_alt = true;
      }
      // Prefer RT-backed journey over static-only duplicate if both appear.
      if (existing.from_static_pass && !j.from_static_pass) {
        auto profiles = existing.matched_profiles;
        auto id = existing.id;
        existing = j;
        existing.id = std::move(id);
        existing.matched_profiles = std::move(profiles);
      }
    }
  }

  std::sort(out.begin(), out.end(), [](CandidateJourney const& a,
                                       CandidateJourney const& b) {
    if (a.dep_epoch_sec != b.dep_epoch_sec) {
      return a.dep_epoch_sec < b.dep_epoch_sec;
    }
    if (a.arr_epoch_sec != b.arr_epoch_sec) {
      return a.arr_epoch_sec < b.arr_epoch_sec;
    }
    return a.transfers < b.transfers;
  });

  // Re-assign sequential IDs after sorting.
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i].id = "j_" + std::to_string(i);
  }
  return out;
}

// Extract direct single-leg alternatives (leg_alternatives: direct single-leg only).
// Deduplicates by leg.run_key.
inline std::vector<CandidateLeg> extract_direct_leg_alternatives(
    std::vector<CandidateJourney> const& journeys) {
  std::set<RunEnterExitKey> seen;
  std::vector<CandidateLeg> alts;
  for (auto const& j : journeys) {
    std::size_t transit_legs = 0;
    CandidateLeg const* single = nullptr;
    for (auto const& leg : j.legs) {
      if (!leg.is_footpath) {
        ++transit_legs;
        single = &leg;
      }
    }
    if (transit_legs == 1 && single != nullptr) {
      if (seen.insert(single->run_key).second) {
        alts.push_back(*single);
      }
    }
  }
  std::sort(alts.begin(), alts.end(), [](CandidateLeg const& a,
                                         CandidateLeg const& b) {
    if (a.sched_dep_epoch_sec != b.sched_dep_epoch_sec) {
      return a.sched_dep_epoch_sec < b.sched_dep_epoch_sec;
    }
    return a.sched_arr_epoch_sec < b.sched_arr_epoch_sec;
  });
  return alts;
}

// Merge journeys from the static pass (used to surface canceled or partially
// canceled trips that RT-aware RAPTOR would skip). Returns the number of newly
// added static-pass journeys.
inline std::size_t merge_static_pass_journeys(
    std::vector<CandidateJourney>& rt_and_sweep,
    std::vector<CandidateJourney> const& static_pass) {
  std::set<JourneyDedupKey> existing;
  for (auto const& j : rt_and_sweep) {
    existing.insert(make_journey_dedup_key(j));
  }
  std::size_t added = 0;
  for (auto sj : static_pass) {
    sj.from_static_pass = true;
    sj.source_profile = "static_pass";
    for (auto& leg : sj.legs) {
      leg.from_static_pass = true;
    }
    auto key = make_journey_dedup_key(sj);
    if (existing.insert(std::move(key)).second) {
      rt_and_sweep.push_back(std::move(sj));
      ++added;
    }
  }
  return added;
}

}  // namespace rtr::gateway
