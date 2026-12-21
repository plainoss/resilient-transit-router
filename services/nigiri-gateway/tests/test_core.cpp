#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "dedup.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "journey_uid.hpp"
#include "sweep.hpp"
#include "tz_berlin.hpp"

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__      \
                << ": " << #cond << "\n";                                      \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

using namespace rtr::gateway;

static void test_sweep_profiles() {
  auto const p = k_default_sweep_profiles();
  REQUIRE(p.size() == 4);

  // 1. default
  REQUIRE(p[0].name == "default");
  REQUIRE(p[0].is_default);
  REQUIRE(adjusted_transfer_time_min(p[0], 4) == 4);
  REQUIRE(adjusted_transfer_time_min(p[0], 20) == 20);

  // 2. min=8m
  REQUIRE(p[1].name == "min8");
  REQUIRE(!p[1].is_default);
  REQUIRE(adjusted_transfer_time_min(p[1], 3) == 8);
  REQUIRE(adjusted_transfer_time_min(p[1], 10) == 10);

  // 3. min=12m + 5m × 1.2
  REQUIRE(p[2].name == "min12_a5_f1.2");
  REQUIRE(adjusted_transfer_time_min(p[2], 5) == 17);   // 5 + max(12, 6)
  REQUIRE(adjusted_transfer_time_min(p[2], 15) == 23);  // 5 + max(12, 18)

  // 4. min=15m + 10m × 1.5
  REQUIRE(p[3].name == "min15_a10_f1.5");
  REQUIRE(adjusted_transfer_time_min(p[3], 6) == 25);   // 10 + max(15, 9)
  REQUIRE(adjusted_transfer_time_min(p[3], 20) == 40);  // 10 + max(15, 30)
}

static void test_journey_uid_v2() {
  // No round_to_2min inside hash: 10:00:59 and 10:01:01 straddle a 120s bucket
  // boundary (06:00 vs 06:02), yet MUST produce identical hash_id!
  auto const base_sec = 1766311259LL;  // ends in :59
  auto const next_sec = base_sec + 2;  // crosses 120s boundary
  auto const u1 = build_journey_uid_v2("de", "DB", "ICE 512", "ICE",
                                       "Frankfurt (Main) Hbf",
                                       "München Hbf", "2026-12-21", base_sec);
  auto const u2 = build_journey_uid_v2("DE", "db", "ice512", "ICE",
                                       "Frankfurt Hbf",
                                       "München Hbf", "2026-12-21", next_sec);

  REQUIRE(u1.operator_uid == "DE:DB");
  REQUIRE(u2.operator_uid == "DE:DB");
  REQUIRE(u1.hash_id == u2.hash_id);
  REQUIRE(u1.hash_id.rfind("v2:DE:DB:", 0) == 0);
  REQUIRE(u1.sched_dep_epoch_sec == base_sec);
  REQUIRE(u2.sched_dep_epoch_sec == next_sec);

  // Namespaced operator_uid must isolate agencies on same line token.
  auto const other_op = build_journey_uid_v2("DE", "FLX", "ICE 512", "ICE",
                                             "Frankfurt Hbf", "München Hbf",
                                             "2026-12-21", base_sec);
  REQUIRE(other_op.operator_uid == "DE:FLX");
  REQUIRE(other_op.hash_id != u1.hash_id);

  // Numeric ±120s range match checks
  std::vector<RtrpEventRef> idx = {
      {.journey_uid_hash = u1.hash_id,
       .operator_uid = u1.operator_uid,
       .sched_dep_epoch_sec = base_sec + 119,
       .event_idx = 42},
      {.journey_uid_hash = u1.hash_id,
       .operator_uid = u1.operator_uid,
       .sched_dep_epoch_sec = base_sec + 1800,
       .event_idx = 99},
  };
  auto const m_hit = match_journey_uid_v2(u1, idx);
  REQUIRE(m_hit.status == RtrpMatchResult::Status::kMatched);
  REQUIRE(m_hit.event_idx == 42U);
  REQUIRE(m_hit.abs_dep_diff_sec == 119);

  // Outside ±120s => unmatched
  auto const u_far = build_journey_uid_v2("DE", "DB", "ICE 512", "ICE",
                                          "Frankfurt Hbf", "München Hbf",
                                          "2026-12-21", base_sec - 10);
  auto const m_miss = match_journey_uid_v2(u_far, idx);
  REQUIRE(m_miss.status == RtrpMatchResult::Status::kUnmatched);

  // Tie at equal distance within ±120s => ambiguous
  std::vector<RtrpEventRef> tie_idx = {
      {.journey_uid_hash = u1.hash_id,
       .operator_uid = u1.operator_uid,
       .sched_dep_epoch_sec = base_sec - 60,
       .event_idx = 1},
      {.journey_uid_hash = u1.hash_id,
       .operator_uid = u1.operator_uid,
       .sched_dep_epoch_sec = base_sec + 60,
       .event_idx = 2},
  };
  auto const m_amb = match_journey_uid_v2(u1, tie_idx);
  REQUIRE(m_amb.status == RtrpMatchResult::Status::kAmbiguous);
  REQUIRE(m_amb.candidates_in_range == 2);

  // Extreme epoch difference must not signed-overflow
  std::vector<RtrpEventRef> extreme_idx = {
      {.journey_uid_hash = u1.hash_id,
       .operator_uid = u1.operator_uid,
       .sched_dep_epoch_sec = INT64_MIN + 1,
       .event_idx = 7},
  };
  auto const m_ext = match_journey_uid_v2(u1, extreme_idx);
  REQUIRE(m_ext.status == RtrpMatchResult::Status::kUnmatched);
}

static CandidateJourney make_sample_journey(std::string profile,
                                            std::uint32_t t_idx,
                                            std::uint16_t enter,
                                            std::uint16_t exit,
                                            std::int64_t dep_sec,
                                            std::int64_t arr_sec,
                                            bool from_static = false,
                                            bool canceled = false) {
  CandidateLeg leg;
  leg.operator_uid = "DE:DB";
  leg.journey_uid = "v2:DE:DB:deadbeefcafebabe";
  leg.route_short = "ICE 512";
  leg.train_cat = "ICE";
  leg.from_id = "8000105";
  leg.from_name = "Frankfurt Hbf";
  leg.to_id = "8000261";
  leg.to_name = "München Hbf";
  leg.stop_enter = enter;
  leg.stop_exit = exit;
  leg.sched_dep_epoch_sec = dep_sec;
  leg.sched_arr_epoch_sec = arr_sec;
  leg.rt_dep_epoch_sec = dep_sec;
  leg.rt_arr_epoch_sec = arr_sec;
  leg.from_static_pass = from_static;
  leg.is_canceled = canceled;
  leg.run_key = RunEnterExitKey{
      .transport_idx = t_idx,
      .day_idx = 10,
      .rt_transport_idx = 0xFFFF'FFFFU,
      .stop_enter = enter,
      .stop_exit = exit,
      .is_footpath = false,
      .from_id = leg.from_id,
      .to_id = leg.to_id,
      .dep_epoch_sec = dep_sec,
      .arr_epoch_sec = arr_sec,
  };

  CandidateJourney j;
  j.source_profile = std::move(profile);
  j.from_static_pass = from_static;
  j.has_canceled_leg = canceled;
  j.dep_epoch_sec = dep_sec;
  j.arr_epoch_sec = arr_sec;
  j.duration_min = static_cast<std::int32_t>((arr_sec - dep_sec) / 60);
  j.legs.push_back(std::move(leg));
  return j;
}

static void test_dedup_static_and_direct_alts() {
  std::vector<CandidateJourney> raw;
  // Duplicate across default and min8 profiles (must collapse to 1)
  raw.push_back(make_sample_journey("default", 101, 0, 5, 1000, 4600));
  raw.push_back(make_sample_journey("min8", 101, 0, 5, 1000, 4600));
  // Distinct run
  raw.push_back(make_sample_journey("min12_a5_f1.2", 102, 0, 5, 2000, 5600));

  // Static pass merges a canceled trip not in RT sweep, skips duplicate 101
  std::vector<CandidateJourney> static_pass = {
      make_sample_journey("static_pass", 101, 0, 5, 1000, 4600, true, false),
      make_sample_journey("static_pass", 103, 0, 4, 1500, 5000, true, true),
  };
  auto const added = merge_static_pass_journeys(raw, static_pass);
  REQUIRE(added == 1);

  auto const deduped = dedup_by_run_enter_exit(raw);
  REQUIRE(deduped.size() == 3);
  REQUIRE(deduped[0].matched_profiles.size() == 2);
  REQUIRE(deduped[0].matched_profiles[0] == "default");
  REQUIRE(deduped[0].matched_profiles[1] == "min8");
  REQUIRE(deduped[1].has_canceled_leg);
  REQUIRE(deduped[1].from_static_pass);

  auto const alts = extract_direct_leg_alternatives(deduped);
  REQUIRE(alts.size() == 3);

  // Scheduled trip with RT overlay (rt_transport_idx=7) MUST collapse with
  // static-pass copy (rt_transport_idx=kInvalidIdx), preferring the RT copy.
  auto rt_copy = make_sample_journey("default", 200, 0, 4, 3000, 6000, false, false);
  rt_copy.legs[0].run_key.rt_transport_idx = 7U;
  auto static_copy = make_sample_journey("static_pass", 200, 0, 4, 3000, 6000, true, false);
  static_copy.legs[0].run_key.rt_transport_idx = RunEnterExitKey::kInvalidIdx;
  REQUIRE(rt_copy.legs[0].run_key == static_copy.legs[0].run_key);

  std::vector<CandidateJourney> rt_vs_static = {static_copy, rt_copy};
  auto const merged = dedup_by_run_enter_exit(rt_vs_static);
  REQUIRE(merged.size() == 1);
  REQUIRE(!merged[0].from_static_pass);
  REQUIRE(merged[0].matched_profiles.size() == 2);

  // Two distinct ADDED/unscheduled trips (transport_idx=kInvalidIdx) MUST stay distinct.
  auto added1 = make_sample_journey("default", RunEnterExitKey::kInvalidIdx, 0, 3, 4000, 7000);
  added1.legs[0].run_key.rt_transport_idx = 11U;
  auto added2 = make_sample_journey("default", RunEnterExitKey::kInvalidIdx, 0, 3, 4000, 7000);
  added2.legs[0].run_key.rt_transport_idx = 12U;
  REQUIRE(!(added1.legs[0].run_key == added2.legs[0].run_key));
  auto const added_dedup = dedup_by_run_enter_exit({added1, added2});
  REQUIRE(added_dedup.size() == 2);
}

static void test_json_roundtrip_and_escaping() {
  std::string const body =
      R"({"from":"8000105","to":"8000261","dep_epoch_sec":1766311200,"window_min":180,"max_transfers":3,"include_static_pass":true,"include_leg_alternatives":false})";
  REQUIRE(json::extract_string(body, "from") == "8000105");
  REQUIRE(json::extract_string(body, "to") == "8000261");
  REQUIRE(json::extract_i64(body, "dep_epoch_sec") == 1766311200LL);
  REQUIRE(json::extract_i64(body, "window_min") == 180LL);
  REQUIRE(json::extract_bool(body, "include_static_pass") == true);
  REQUIRE(json::extract_bool(body, "include_leg_alternatives") == false);

  RouteResponse r;
  r.backend = "test";
  r.from = "8000105";
  r.to = "8000261";
  r.profiles_run = {"default", "min8"};
  r.candidates.push_back(make_sample_journey("default", 1, 0, 2, 1000, 2000));
  auto const s = json::serialize_route_response(r);
  REQUIRE(s.find("\"ok\":true") != std::string::npos);
  REQUIRE(s.find("\"journey_uid\":\"v2:DE:DB:deadbeefcafebabe\"") !=
         std::string::npos);
  REQUIRE(s.find("\"leg_alternatives\":[]") != std::string::npos);
  REQUIRE(s.find("\"meat_dp_enabled\":false") != std::string::npos);
  REQUIRE(s.find("\"meat_dp_applied\":false") != std::string::npos);
  REQUIRE(json::escape("a\"b\\c\nd") == "a\\\"b\\\\c\\nd");

  auto const f = json::extract_f64(R"({"openboards_real_delay_sec":42.5})",
                                   "openboards_real_delay_sec");
  REQUIRE(f.has_value() && std::fabs(*f - 42.5) < 1e-6);
  REQUIRE(json::opt_f64(std::numeric_limits<double>::quiet_NaN()) == "null");
  REQUIRE(json::opt_f64(std::numeric_limits<double>::infinity()) == "null");
}

static void test_berlin_tz_and_dst() {
  // Winter (CET = UTC+1): 2026-12-21 00:00 local == 2026-12-20 23:00 UTC.
  auto const cet_mid = berlin_date_midnight_utc_sec(2026, 12, 21);
  auto const cet_utc_mid = days_from_civil(2026, 12, 21) * 86400LL;
  REQUIRE(cet_mid == cet_utc_mid - 3600LL);
  REQUIRE(format_service_date_berlin(cet_mid) == "2026-12-21");
  REQUIRE(format_service_date_berlin(cet_mid - 1) == "2026-12-20");

  // Summer (CEST = UTC+2): 2026-06-21 00:00 local == 2026-06-20 22:00 UTC.
  auto const cest_mid = berlin_date_midnight_utc_sec(2026, 6, 21);
  auto const cest_utc_mid = days_from_civil(2026, 6, 21) * 86400LL;
  REQUIRE(cest_mid == cest_utc_mid - 7200LL);
  REQUIRE(format_service_date_berlin(cest_mid) == "2026-06-21");
  REQUIRE(berlin_day_midnight_epoch_sec(cest_mid + 3600) == cest_mid);
  // Explicit tz_offset_min override matches Rust engine when provided.
  REQUIRE(berlin_date_midnight_utc_sec(2026, 6, 21, 120) == cest_mid);
}

static void test_http_query_params() {
  std::string const raw =
      "GET /route?from=Frankfurt+%28Main%29+Hbf&to=8000261&use_meat_dp=1&window_min=90 HTTP/1.1\r\nHost: localhost\r\n\r\n";
  auto const req = parse_http_request(raw);
  REQUIRE(req.method == "GET");
  REQUIRE(req.path == "/route");
  auto const qp = parse_query_params(req.query);
  REQUIRE(qp.at("from") == "Frankfurt (Main) Hbf");
  REQUIRE(qp.at("to") == "8000261");
  REQUIRE(qp.at("use_meat_dp") == "1");
  REQUIRE(qp.at("window_min") == "90");
}

int main() {
  test_sweep_profiles();
  test_journey_uid_v2();
  test_dedup_static_and_direct_alts();
  test_json_roundtrip_and_escaping();
  test_berlin_tz_and_dst();
  test_http_query_params();
  std::cout << "All nigiri-gateway core tests PASSED\n";
  return 0;
}
