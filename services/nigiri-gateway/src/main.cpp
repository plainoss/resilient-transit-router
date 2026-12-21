#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>

#include "dedup.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "meat_nigiri.hpp"
#include "nigiri_backend.hpp"
#include "sweep.hpp"

namespace {

using namespace rtr::gateway;

HttpServer* g_server = nullptr;

void handle_shutdown_signal(int) {
  if (g_server != nullptr) {
    g_server->stop();
  }
}

std::string env_or(char const* key, std::string const& fallback) {
  if (char const* v = std::getenv(key); v != nullptr && v[0] != '\0') {
    return v;
  }
  return fallback;
}

bool env_bool(char const* key, bool fallback = false) {
  if (char const* v = std::getenv(key); v != nullptr && v[0] != '\0') {
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s == "1" || s == "true" || s == "yes";
  }
  return fallback;
}

std::optional<bool> parse_bool_param(std::string const& s) {
  std::string lower = s;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower == "1" || lower == "true" || lower == "yes") {
    return true;
  }
  if (lower == "0" || lower == "false" || lower == "no") {
    return false;
  }
  return std::nullopt;
}

class StubBackend final : public RoutingBackend {
 public:
  explicit StubBackend(bool use_meat_dp = false) : use_meat_dp_(use_meat_dp) {}

  std::string backend_name() const override { return "stub-no-nigiri"; }
  bool ready() const override { return true; }
  std::uint64_t generation() const override {
    std::lock_guard lock(mu_);
    return generation_;
  }
  std::int64_t rt_feed_timestamp() const override { return 0; }
  bool meat_dp_enabled() const override { return use_meat_dp_; }

  std::size_t override_count() const override {
    std::lock_guard lock(mu_);
    return overrides_.size();
  }

  std::size_t overlay_entry_count() const override {
    std::lock_guard lock(mu_);
    return delay_overlay_.size();
  }

  void upsert_transfer_override(meat::TransferOverrideKey const& key,
                                meat::TransferOverride const& val) override {
    std::lock_guard lock(mu_);
    overrides_.upsert(key, val);
  }

  void set_delay_overlay_entry(meat::DelayOverlayKey const& key,
                               meat::DelayOverlayEntry const& entry) override {
    std::lock_guard lock(mu_);
    delay_overlay_.set_entry(key, entry);
  }

  void set_trip_canceled_overlay(std::string const& trip_uid,
                                 bool partial) override {
    std::lock_guard lock(mu_);
    delay_overlay_.set_trip_canceled(trip_uid, partial);
  }

  void clear_overlays() override {
    std::lock_guard lock(mu_);
    overrides_.clear();
    delay_overlay_.clear();
  }

  RouteResponse route(RouteRequest const& req) override {
    auto const t0 = std::chrono::steady_clock::now();
    RouteResponse resp;
    resp.backend = backend_name();
    resp.from = req.from;
    resp.to = req.to;
    resp.meat_dp_enabled = req.use_meat_dp.value_or(use_meat_dp_);
    {
      std::lock_guard lock(mu_);
      resp.meat_override_count = overrides_.size();
    }
    for (auto const& p : k_default_sweep_profiles()) {
      resp.profiles_run.push_back(p.name);
    }
    if (req.include_leg_alternatives) {
      resp.profiles_run.push_back("leg_alt_direct");
    }
    if (req.include_static_pass) {
      resp.profiles_run.push_back("static_pass");
    }
    auto const t1 = std::chrono::steady_clock::now();
    resp.query_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return resp;
  }

  ReloadResult reload(std::string const&, std::string const&) override {
    std::lock_guard lock(mu_);
    ++generation_;
    return ReloadResult{
        .ok = true,
        .message = "stub mode: no nigiri timetable loaded",
        .timetable_generation = generation_,
        .rt_feed_timestamp = 0,
    };
  }

 private:
  bool use_meat_dp_{false};
  mutable std::mutex mu_;
  meat::TransferOverrideTable overrides_;
  meat::SubMinuteDelayOverlay delay_overlay_;
  std::uint64_t generation_{0};
};

}  // namespace

int main() {
  GatewayConfig cfg;
  cfg.bind_addr = env_or("NIGIRI_GATEWAY_BIND", "127.0.0.1");
  auto const raw_port = std::stol(env_or("NIGIRI_GATEWAY_PORT", "8090"));
  if (raw_port < 1 || raw_port > 65535) {
    std::cerr << "Invalid NIGIRI_GATEWAY_PORT=" << raw_port
              << " (must be 1..65535)\n";
    return 1;
  }
  cfg.port = static_cast<std::uint16_t>(raw_port);
  cfg.uds_path = env_or("NIGIRI_GATEWAY_SOCKET", "");
  cfg.timetable_path = env_or("NIGIRI_TIMETABLE_PATH", "");
  cfg.gtfsrt_path = env_or("NIGIRI_GTFSRT_PATH", "");
  cfg.feed_ns = env_or("NIGIRI_FEED_NS", "DE");
  cfg.use_meat_dp = env_bool("NIGIRI_GATEWAY_USE_MEAT_DP", false);

  std::unique_ptr<RoutingBackend> backend;
#if NIGIRI_GATEWAY_WITH_NIGIRI
  backend = make_nigiri_backend(cfg);
#else
  backend = std::make_unique<StubBackend>(cfg.use_meat_dp);
#endif

  HttpServer server(
      cfg.bind_addr, cfg.port, cfg.uds_path,
      [&backend, &cfg](HttpRequest const& req) -> HttpResponse {
        if (req.path == "/health") {
          bool const ok = backend->ready();
          std::ostringstream oss;
          oss << "{"
              << "\"ok\":" << (ok ? "true" : "false") << ","
              << "\"backend\":" << json::quote(backend->backend_name()) << ","
              << "\"timetable_generation\":" << backend->generation() << ","
              << "\"rt_feed_timestamp\":" << backend->rt_feed_timestamp() << ","
              << "\"sweep_k\":4,"
              << "\"meat_dp_enabled\":"
              << (backend->meat_dp_enabled() ? "true" : "false") << ","
              << "\"override_count\":" << backend->override_count() << ","
              << "\"overlay_entry_count\":" << backend->overlay_entry_count()
              << "}";
          return HttpResponse{.status = ok ? 200 : 503, .body = oss.str()};
        }

        if (req.path == "/overlay") {
          if (req.method == "GET") {
            std::ostringstream oss;
            oss << "{"
                << "\"ok\":true,"
                << "\"meat_dp_enabled\":"
                << (backend->meat_dp_enabled() ? "true" : "false") << ","
                << "\"override_count\":" << backend->override_count() << ","
                << "\"overlay_entry_count\":" << backend->overlay_entry_count()
                << "}";
            return HttpResponse{.status = 200, .body = oss.str()};
          }
          if (req.method != "POST") {
            return HttpResponse{
                .status = 405,
                .body = R"({"ok":false,"error":"use GET or POST /overlay"})"};
          }
          auto const action = json::extract_string(req.body, "action");
          if (action.has_value() && *action == "clear") {
            backend->clear_overlays();
          } else if (auto const trip_uid =
                         json::extract_string(req.body, "trip_uid");
                     trip_uid.has_value() && !trip_uid->empty()) {
            auto const stop_opt = json::extract_i64(req.body, "stop_idx");
            bool const is_canceled =
                json::extract_bool(req.body, "is_canceled").value_or(false);
            if (!stop_opt.has_value() && is_canceled) {
              bool const partial =
                  json::extract_bool(req.body, "is_partial_cancel")
                      .value_or(false);
              backend->set_trip_canceled_overlay(*trip_uid, partial);
            } else {
              if (stop_opt.has_value() &&
                  (*stop_opt < 0 || *stop_opt > 65535)) {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"stop_idx out of bounds (0..65535)"})json"};
              }
              auto const ev_str =
                  json::extract_string(req.body, "event_type").value_or("dep");
              meat::DelayEventType ev_type;
              if (ev_str == "arr") {
                ev_type = meat::DelayEventType::kArr;
              } else if (ev_str == "dep") {
                ev_type = meat::DelayEventType::kDep;
              } else {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"invalid event_type (expected arr|dep)"})json"};
              }
              auto const src_str =
                  json::extract_string(req.body, "source").value_or("gtfsrt");
              meat::DelaySource src;
              if (src_str == "gtfsrt") {
                src = meat::DelaySource::kGtfsRt;
              } else if (src_str == "openboards_real") {
                src = meat::DelaySource::kOpenBoardsReal;
              } else if (src_str == "predicted") {
                src = meat::DelaySource::kPredicted;
              } else if (src_str == "static") {
                src = meat::DelaySource::kStatic;
              } else {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"invalid source (expected static|gtfsrt|openboards_real|predicted)"})json"};
              }
              auto const delay_sec =
                  json::extract_i64(req.body, "delay_sec").value_or(0);
              if (delay_sec < -7200 || delay_sec > 86400) {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"delay_sec out of bounds (-7200..86400)"})json"};
              }
              auto const ob_real =
                  json::extract_f64(req.body, "openboards_real_delay_sec");
              if (ob_real.has_value() &&
                  (!std::isfinite(*ob_real) || *ob_real < -7200.0 ||
                   *ob_real > 86400.0)) {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"openboards_real_delay_sec out of bounds (-7200..86400)"})json"};
              }
              meat::DelayOverlayEntry entry{
                  .delay_sec = static_cast<std::int32_t>(delay_sec),
                  .openboards_real_delay_sec = ob_real,
                  .updated_epoch_sec =
                      json::extract_i64(req.body, "updated_epoch_sec")
                          .value_or(0),
                  .is_canceled = is_canceled,
                  .is_partial_cancel =
                      json::extract_bool(req.body, "is_partial_cancel")
                          .value_or(false),
                  .source = src,
              };
              auto const stop_idx =
                  static_cast<std::uint16_t>(stop_opt.value_or(0));
              backend->set_delay_overlay_entry(
                  meat::DelayOverlayKey{*trip_uid, stop_idx, ev_type}, entry);
            }
          } else if (auto const station_id =
                         json::extract_string(req.body, "station_id");
                     station_id.has_value() && !station_id->empty()) {
            auto const kind_str =
                json::extract_string(req.body, "kind").value_or("hub_platform");
            meat::TransferOverrideKind kind;
            if (kind_str == "hub_platform") {
              kind = meat::TransferOverrideKind::kHubPlatform;
            } else if (kind_str == "systemanschluss") {
              kind = meat::TransferOverrideKind::kSystemanschluss;
            } else if (kind_str == "kopfbahnhof") {
              kind = meat::TransferOverrideKind::kKopfbahnhof;
            } else if (kind_str == "manual") {
              kind = meat::TransferOverrideKind::kManual;
            } else {
              return HttpResponse{
                  .status = 400,
                  .body = R"json({"ok":false,"error":"invalid kind (expected systemanschluss|kopfbahnhof|hub_platform|manual)"})json"};
            }
            auto const min_tr =
                json::extract_i64(req.body, "min_transfer_sec").value_or(240);
            if (min_tr < 0 || min_tr > 7200) {
              return HttpResponse{
                  .status = 400,
                  .body = R"json({"ok":false,"error":"min_transfer_sec out of bounds (0..7200)"})json"};
            }
            auto const extra_buf =
                json::extract_i64(req.body, "extra_buffer_sec").value_or(0);
            if (extra_buf < 0 || extra_buf > 7200) {
              return HttpResponse{
                  .status = 400,
                  .body = R"json({"ok":false,"error":"extra_buffer_sec out of bounds (0..7200)"})json"};
            }
            meat::TransferOverrideKey key{
                .station_id = *station_id,
                .from_route =
                    json::extract_string(req.body, "from_route").value_or("*"),
                .to_route =
                    json::extract_string(req.body, "to_route").value_or("*"),
                .from_track =
                    json::extract_string(req.body, "from_track").value_or("*"),
                .to_track =
                    json::extract_string(req.body, "to_track").value_or("*"),
            };
            meat::TransferOverride val{
                .kind = kind,
                .min_transfer_sec = static_cast<std::int32_t>(min_tr),
                .extra_buffer_sec = static_cast<std::int32_t>(extra_buf),
                .guaranteed =
                    json::extract_bool(req.body, "guaranteed").value_or(false),
                .label = json::extract_string(req.body, "label").value_or(""),
            };
            backend->upsert_transfer_override(key, val);
          } else {
            return HttpResponse{
                .status = 400,
                .body = R"({"ok":false,"error":"expected action=clear, station_id, or trip_uid"})"};
          }
          std::ostringstream oss;
          oss << "{"
              << "\"ok\":true,"
              << "\"meat_dp_enabled\":"
              << (backend->meat_dp_enabled() ? "true" : "false") << ","
              << "\"override_count\":" << backend->override_count() << ","
              << "\"overlay_entry_count\":" << backend->overlay_entry_count()
              << "}";
          return HttpResponse{.status = 200, .body = oss.str()};
        }

        if (req.path == "/route") {
          RouteRequest r;
          if (req.method == "POST") {
            r.from = json::extract_string(req.body, "from").value_or("");
            r.to = json::extract_string(req.body, "to").value_or("");
            r.date = json::extract_string(req.body, "date").value_or("");
            r.dep_epoch_sec =
                json::extract_i64(req.body, "dep_epoch_sec").value_or(0);
            auto const win =
                json::extract_i64(req.body, "window_min").value_or(120);
            if (win < 1 || win > 1440) {
              return HttpResponse{
                  .status = 400,
                  .body = R"json({"ok":false,"error":"window_min out of bounds (1..1440)"})json"};
            }
            r.window_min = static_cast<std::int32_t>(win);
            auto const raw_transfers =
                json::extract_i64(req.body, "max_transfers").value_or(4);
            if (raw_transfers < 0 || raw_transfers > 10) {
              return HttpResponse{
                  .status = 400,
                  .body = R"json({"ok":false,"error":"max_transfers out of bounds (0..10)"})json"};
            }
            r.max_transfers = static_cast<std::uint8_t>(raw_transfers);
            r.include_static_pass =
                json::extract_bool(req.body, "include_static_pass")
                    .value_or(true);
            r.include_leg_alternatives =
                json::extract_bool(req.body, "include_leg_alternatives")
                    .value_or(true);
            r.use_meat_dp = json::extract_bool(req.body, "use_meat_dp");
            if (auto const sm =
                    json::extract_i64(req.body, "sub_min_delay_sec");
                sm.has_value()) {
              if (*sm < -7200 || *sm > 86400) {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"sub_min_delay_sec out of bounds (-7200..86400)"})json"};
              }
              r.sub_min_delay_sec = static_cast<std::int32_t>(*sm);
            }
            if (auto const tz = json::extract_i64(req.body, "tz_offset_min");
                tz.has_value()) {
              if (*tz < -840 || *tz > 840) {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"tz_offset_min out of bounds (-840..840)"})json"};
              }
              r.tz_offset_min = static_cast<std::int32_t>(*tz);
            }
            r.mode = json::extract_string(req.body, "mode");
            r.walk_pace = json::extract_string(req.body, "walk_pace");
          } else if (req.method == "GET") {
            auto const qp = parse_query_params(req.query);
            auto get_str = [&](char const* k) -> std::string {
              auto it = qp.find(k);
              return it == qp.end() ? "" : it->second;
            };
            bool bad_num = false;
            auto get_i64 = [&](char const* k) -> std::optional<std::int64_t> {
              auto it = qp.find(k);
              if (it == qp.end() || it->second.empty()) {
                return std::nullopt;
              }
              try {
                std::size_t idx = 0;
                auto const v = std::stoll(it->second, &idx);
                if (idx != it->second.size()) {
                  bad_num = true;
                  return std::nullopt;
                }
                return v;
              } catch (...) {
                bad_num = true;
                return std::nullopt;
              }
            };
            r.from = get_str("from");
            r.to = get_str("to");
            r.date = get_str("date");
            r.dep_epoch_sec = get_i64("dep_epoch_sec").value_or(0);
            auto const win = get_i64("window_min").value_or(120);
            auto const raw_transfers = get_i64("max_transfers").value_or(4);
            auto const sm = get_i64("sub_min_delay_sec");
            auto const tz = get_i64("tz_offset_min");
            if (bad_num) {
              return HttpResponse{
                  .status = 400,
                  .body = R"({"ok":false,"error":"invalid numeric query parameter"})"};
            }
            if (win < 1 || win > 1440) {
              return HttpResponse{
                  .status = 400,
                  .body = R"json({"ok":false,"error":"window_min out of bounds (1..1440)"})json"};
            }
            if (raw_transfers < 0 || raw_transfers > 10) {
              return HttpResponse{
                  .status = 400,
                  .body = R"json({"ok":false,"error":"max_transfers out of bounds (0..10)"})json"};
            }
            r.window_min = static_cast<std::int32_t>(win);
            r.max_transfers = static_cast<std::uint8_t>(raw_transfers);
            if (auto it = qp.find("include_static_pass"); it != qp.end()) {
              r.include_static_pass =
                  parse_bool_param(it->second).value_or(true);
            }
            if (auto it = qp.find("include_leg_alternatives"); it != qp.end()) {
              r.include_leg_alternatives =
                  parse_bool_param(it->second).value_or(true);
            }
            if (auto it = qp.find("use_meat_dp"); it != qp.end()) {
              r.use_meat_dp = parse_bool_param(it->second);
            }
            if (sm.has_value()) {
              if (*sm < -7200 || *sm > 86400) {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"sub_min_delay_sec out of bounds (-7200..86400)"})json"};
              }
              r.sub_min_delay_sec = static_cast<std::int32_t>(*sm);
            }
            if (tz.has_value()) {
              if (*tz < -840 || *tz > 840) {
                return HttpResponse{
                    .status = 400,
                    .body = R"json({"ok":false,"error":"tz_offset_min out of bounds (-840..840)"})json"};
              }
              r.tz_offset_min = static_cast<std::int32_t>(*tz);
            }
            if (auto it = qp.find("mode"); it != qp.end() && !it->second.empty()) {
              r.mode = it->second;
            }
            if (auto it = qp.find("walk_pace"); it != qp.end() && !it->second.empty()) {
              r.walk_pace = it->second;
            }
          } else {
            return HttpResponse{
                .status = 405,
                .body = R"({"ok":false,"error":"use GET or POST /route"})"};
          }

          if (r.from.empty() || r.to.empty()) {
            return HttpResponse{
                .status = 400,
                .body = R"({"ok":false,"error":"missing required from/to"})"};
          }
          auto const resp = backend->route(r);
          return HttpResponse{.status = resp.ok ? 200 : 503,
                              .body = json::serialize_route_response(resp)};
        }

        if (req.path == "/reload") {
          if (req.method != "POST") {
            return HttpResponse{
                .status = 405,
                .body = R"({"ok":false,"error":"use POST /reload"})"};
          }
          auto const tt_path = json::extract_string(req.body, "timetable_path")
                                   .value_or(cfg.timetable_path);
          auto const rt_path = json::extract_string(req.body, "gtfsrt_path")
                                   .value_or(cfg.gtfsrt_path);
          auto const res = backend->reload(tt_path, rt_path);
          return HttpResponse{.status = res.ok ? 200 : 500,
                              .body = json::serialize_reload_result(res)};
        }

        return HttpResponse{.status = 404,
                            .body = R"({"ok":false,"error":"not found"})"};
      });

  g_server = &server;
  std::signal(SIGINT, handle_shutdown_signal);
  std::signal(SIGTERM, handle_shutdown_signal);
  auto const rc = server.serve();
  g_server = nullptr;
  return rc;
}
