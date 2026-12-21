#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "meat_nigiri.hpp"
#include "types.hpp"

namespace rtr::gateway {

struct GatewayConfig {
  std::string bind_addr{"127.0.0.1"};
  std::uint16_t port{8090};
  std::string uds_path;
  std::string timetable_path;
  std::string gtfsrt_path;
  std::string feed_ns{"DE"};
  bool use_meat_dp{false};
  std::int32_t default_min_transfer_sec{240};
};

class RoutingBackend {
 public:
  virtual ~RoutingBackend() = default;
  virtual std::string backend_name() const = 0;
  virtual bool ready() const = 0;
  virtual std::uint64_t generation() const = 0;
  virtual std::int64_t rt_feed_timestamp() const = 0;
  virtual bool meat_dp_enabled() const { return false; }
  virtual std::size_t override_count() const { return 0; }
  virtual std::size_t overlay_entry_count() const { return 0; }
  virtual void upsert_transfer_override(meat::TransferOverrideKey const&,
                                        meat::TransferOverride const&) {}
  virtual void set_delay_overlay_entry(meat::DelayOverlayKey const&,
                                       meat::DelayOverlayEntry const&) {}
  virtual void set_trip_canceled_overlay(std::string const&,
                                         bool /*partial*/) {}
  virtual void clear_overlays() {}
  virtual RouteResponse route(RouteRequest const& req) = 0;
  virtual ReloadResult reload(std::string const& timetable_path,
                              std::string const& gtfsrt_path) = 0;
};

#if NIGIRI_GATEWAY_WITH_NIGIRI
std::unique_ptr<RoutingBackend> make_nigiri_backend(GatewayConfig const& cfg);
#endif

}  // namespace rtr::gateway
