#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

#include "dedup.hpp"
#include "http_server.hpp"
#include "json.hpp"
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

class StubBackend final : public RoutingBackend {
 public:
  std::string backend_name() const override { return "stub-no-nigiri"; }
  bool ready() const override { return true; }
  std::uint64_t generation() const override { return generation_; }
  std::int64_t rt_feed_timestamp() const override { return 0; }

  RouteResponse route(RouteRequest const& req) override {
    auto const t0 = std::chrono::steady_clock::now();
    RouteResponse resp;
    resp.backend = backend_name();
    resp.from = req.from;
    resp.to = req.to;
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
    ++generation_;
    return ReloadResult{
        .ok = true,
        .message = "stub mode: no nigiri timetable loaded",
        .timetable_generation = generation_,
        .rt_feed_timestamp = 0,
    };
  }

 private:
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

  std::unique_ptr<RoutingBackend> backend;
#if NIGIRI_GATEWAY_WITH_NIGIRI
  backend = make_nigiri_backend(cfg);
#else
  backend = std::make_unique<StubBackend>();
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
              << "\"sweep_k\":4"
              << "}";
          return HttpResponse{.status = ok ? 200 : 503, .body = oss.str()};
        }

        if (req.path == "/route") {
          if (req.method != "POST") {
            return HttpResponse{
                .status = 405,
                .body = R"({"ok":false,"error":"use POST /route"})"};
          }
          RouteRequest r;
          r.from = json::extract_string(req.body, "from").value_or("");
          r.to = json::extract_string(req.body, "to").value_or("");
          r.date = json::extract_string(req.body, "date").value_or("");
          r.dep_epoch_sec =
              json::extract_i64(req.body, "dep_epoch_sec").value_or(0);
          r.window_min = static_cast<std::int32_t>(
              json::extract_i64(req.body, "window_min").value_or(120));
          auto const raw_transfers =
              json::extract_i64(req.body, "max_transfers").value_or(4);
          r.max_transfers = static_cast<std::uint8_t>(
              std::clamp<std::int64_t>(raw_transfers, 0, 10));
          r.include_static_pass =
              json::extract_bool(req.body, "include_static_pass").value_or(true);
          r.include_leg_alternatives =
              json::extract_bool(req.body, "include_leg_alternatives")
                  .value_or(true);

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
