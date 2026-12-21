#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "types.hpp"

namespace rtr::gateway {

// Phase A K=4 transfer_time_settings sweep:
//   1. default
//   2. min=8m
//   3. min=12m + 5m × 1.2
//   4. min=15m + 10m × 1.5
inline std::array<SweepProfile, 4> k_default_sweep_profiles() {
  return {
      SweepProfile{.name = "default",
                   .is_default = true,
                   .min_transfer_min = 0,
                   .additional_min = 0,
                   .factor = 1.0F},
      SweepProfile{.name = "min8",
                   .is_default = false,
                   .min_transfer_min = 8,
                   .additional_min = 0,
                   .factor = 1.0F},
      SweepProfile{.name = "min12_a5_f1.2",
                   .is_default = false,
                   .min_transfer_min = 12,
                   .additional_min = 5,
                   .factor = 1.2F},
      SweepProfile{.name = "min15_a10_f1.5",
                   .is_default = false,
                   .min_transfer_min = 15,
                   .additional_min = 10,
                   .factor = 1.5F},
  };
}

// Mirrors nigiri::routing::adjusted_transfer_time().
inline constexpr std::int32_t adjusted_transfer_time_min(
    SweepProfile const& p, std::int32_t const base_duration_min) {
  if (p.is_default) {
    return base_duration_min;
  }
  auto const scaled =
      static_cast<std::int32_t>(static_cast<float>(base_duration_min) * p.factor);
  return p.additional_min + std::max(p.min_transfer_min, scaled);
}

}  // namespace rtr::gateway
