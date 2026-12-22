// nigiri-gated adapter for sibling meat_nigiri DP.
// Verified against motis-project/nigiri @ 6606beada78f4ab8d69c6987002aaa59da9566aa
// with ZERO LOC modified in nigiri.

#include "meat_nigiri.hpp"

#if NIGIRI_GATEWAY_WITH_NIGIRI

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <string>

#include "cista/strong.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/one_to_all.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/raptor_state.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"

namespace rtr::gateway::meat {

namespace {

// Compile-time verification of the exact nigiri @ 6606beada78f header
// signatures used by the sibling corridor envelope & bmrap integration.
struct NigiriSignatureCheck {
  using OneToAllBackwardFn = nigiri::routing::raptor_state (*)(
      nigiri::timetable const&,
      nigiri::rt_timetable const*,
      nigiri::routing::query);

  using BmrapSearchFn = nigiri::routing::routing_result (*)(
      nigiri::timetable const&,
      nigiri::rt_timetable const*,
      nigiri::routing::search_state&,
      nigiri::routing::raptor_state&,
      nigiri::routing::query,
      nigiri::direction);

  static constexpr OneToAllBackwardFn kVerifyOneToAll =
      &nigiri::routing::one_to_all<nigiri::direction::kBackward>;
  static constexpr BmrapSearchFn kVerifyBmrap =
      &nigiri::routing::bmrap_search<nigiri::routing::mc_criteria<>,
                                      nigiri::routing::raptor_state>;
};

static_assert(NigiriSignatureCheck::kVerifyOneToAll != nullptr);
static_assert(NigiriSignatureCheck::kVerifyBmrap != nullptr);

}  // namespace

// Populates a sibling CorridorEnvelope from nigiri::routing::one_to_all<kBackward>
// without mutating any nigiri data structures.
CorridorEnvelope build_corridor_envelope_from_nigiri(
    nigiri::timetable const& tt,
    nigiri::rt_timetable const* rtt,
    nigiri::location_idx_t dest_loc,
    nigiri::unixtime_t deadline_tp,
    std::uint8_t max_transfers) {
  CorridorEnvelope env;

  nigiri::routing::query q;
  q.start_time_ = deadline_tp;
  q.max_travel_time_ = std::chrono::hours{12};
  q.start_.emplace_back(dest_loc, nigiri::duration_t{0}, 0U);
  q.max_transfers_ = max_transfers;

  auto const state =
      nigiri::routing::one_to_all<nigiri::direction::kBackward>(tt, rtt, std::move(q));

  for (auto loc_idx = nigiri::location_idx_t{0};
       cista::to_idx(loc_idx) < tt.n_locations(); ++loc_idx) {
    auto const fastest = nigiri::routing::get_fastest_one_to_all_offsets(
        tt, state, nigiri::direction::kBackward, loc_idx, deadline_tp, max_transfers);
    if (fastest.k_ != std::numeric_limits<std::uint8_t>::max()) {
      auto const id = std::string(tt.locations_.ids_[loc_idx].view());
      // Backward one_to_all duration_ is <= 0 (end_time - start_time).
      auto const remaining_sec = static_cast<std::int32_t>(
          std::max<std::int64_t>(0, -static_cast<std::int64_t>(fastest.duration_) * 60LL));
      auto const min_transfers =
          fastest.k_ > 0 ? static_cast<std::uint8_t>(fastest.k_ - 1) : std::uint8_t{0};
      env.set_bound(id, remaining_sec, min_transfers);
    }
  }

  return env;
}

}  // namespace rtr::gateway::meat

#endif  // NIGIRI_GATEWAY_WITH_NIGIRI
