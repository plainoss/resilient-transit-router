#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "meat_nigiri.hpp"

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__      \
                << ": " << #cond << "\n";                                      \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

using namespace rtr::gateway::meat;

static void test_transfer_override_precedence() {
  TransferOverrideTable tbl;
  tbl.set_hub_platform_min("8000105", 360, 0, "hub_platforms_cfg:Frankfurt");
  tbl.set_kopfbahnhof("8000105", "1", "24", 480, 120, "Kopfbahnhof:1->24");
  tbl.set_systemanschluss("8000105", "ICE 512", "RE 30", 180, true,
                          "Systemanschluss:ICE512->RE30");
  tbl.upsert(
      TransferOverrideKey{
          .station_id = "8000105",
          .from_route = "ICE 512",
          .to_route = "RE 30",
          .from_track = "7",
          .to_track = "8",
      },
      TransferOverride{
          .kind = TransferOverrideKind::kSystemanschluss,
          .min_transfer_sec = 120,
          .extra_buffer_sec = 0,
          .guaranteed = true,
          .label = "exact:cross-platform",
      });

  TransferOverride matched;
  // 1. Exact route+track match wins (even below default 240s because guaranteed)
  REQUIRE(tbl.effective_min_transfer_sec("8000105", "ICE 512", "RE 30", "7", "8",
                                         240, &matched) == 120);
  REQUIRE(matched.label == "exact:cross-platform");

  // 2. Systemanschluss route-pair match
  REQUIRE(tbl.effective_min_transfer_sec("8000105", "ICE 512", "RE 30", "7", "9",
                                         240, &matched) == 180);
  REQUIRE(matched.kind == TransferOverrideKind::kSystemanschluss);

  // 3. Kopfbahnhof platform-pair match (adds extra buffer)
  REQUIRE(tbl.effective_min_transfer_sec("8000105", "IC 2020", "ICE 614", "1", "24",
                                         240, &matched) == 600);
  REQUIRE(matched.kind == TransferOverrideKind::kKopfbahnhof);

  // 4. Hub-level hub_platforms_cfg fallback
  REQUIRE(tbl.effective_min_transfer_sec("8000105", "IC 2020", "ICE 614", "5", "6",
                                         240, &matched) == 360);
  REQUIRE(matched.kind == TransferOverrideKind::kHubPlatform);

  // 5. Unknown station falls back to default
  REQUIRE(tbl.effective_min_transfer_sec("8000261", "ICE 1", "ICE 2", "1", "2",
                                         240) == 240);
}

static void test_clamped_monotonic_delay_propagation() {
  // Mirrors nigiri src/rt/gtfsrt_update.cc:135 bug where raw `delay` was
  // returned unclamped even though the event time was lower-bounded by `min`.
  std::int64_t const static_dep = 10000;
  std::int64_t const min_prev_arr = 10180;  // +3 min floor
  auto const res = propagate_monotonic_delay_sec(static_dep, -120, min_prev_arr);
  REQUIRE(res.was_clamped);
  REQUIRE(res.effective_epoch_sec == 10180);
  REQUIRE(res.clamped_delay_sec == 180);  // NOT -120!

  auto const un_clamped = propagate_monotonic_delay_sec(static_dep, 95, min_prev_arr);
  // 10000 + 95 = 10095 < 10180 -> still clamped
  REQUIRE(un_clamped.was_clamped);
  REQUIRE(un_clamped.clamped_delay_sec == 180);

  auto const ok = propagate_monotonic_delay_sec(static_dep, 245, min_prev_arr);
  REQUIRE(!ok.was_clamped);
  REQUIRE(ok.effective_epoch_sec == 10245);
  REQUIRE(ok.clamped_delay_sec == 245);
}

static void test_subminute_delay_and_openboards_real_affect_p_catch() {
  // Trip A arrives at HUB at sched=1000. Trip B departs HUB at sched=1300 (300s gap).
  // Default min transfer = 240s -> static slack = 60s.
  // Integer-minute truncation would turn +45s delay into 0s (or +60s).
  // Exact sub-minute overlay preserves +45s -> slack = 15s -> measurably lower p_catch.
  TimeExpandedTrip tA{
      .trip_uid = "T_A",
      .route_short = "ICE 100",
      .stops = {
          {0, "ORIGIN", "", "1", 0, 0, false},
          {1, "HUB", "4", "4", 1000, 1000, false},
      },
  };
  TimeExpandedTrip tB{
      .trip_uid = "T_B",
      .route_short = "RE 200",
      .stops = {
          {0, "HUB", "5", "5", 1300, 1300, false},
          {1, "DEST", "1", "1", 2000, 2000, false},
      },
  };

  TransferOverrideTable ov;
  CorridorEnvelope env;
  MeatConfig cfg;
  cfg.destination_station_id = "DEST";
  cfg.deadline_epoch_sec = 3000;
  cfg.default_min_transfer_sec = 240;

  // Baseline (0s delay)
  SubMinuteDelayOverlay overlay_zero;
  auto const r0 = run_backward_meat_dp({tA, tB}, ov, overlay_zero, env, cfg);
  auto const p0 = r0.lookup("T_A", 1, 0);
  REQUIRE(p0.has_value());
  REQUIRE(p0->action == MeatActionKind::kTransfer);
  REQUIRE(std::fabs(p0->slack_sec - 60.0) < 1e-6);

  // Sub-minute OpenBoards REAL delay of +42.5s on T_A arrival
  SubMinuteDelayOverlay overlay_sub;
  overlay_sub.set_entry(
      DelayOverlayKey{"T_A", 1, DelayEventType::kArr},
      DelayOverlayEntry{
          .delay_sec = 0,  // coarse integer-minute GTFS-RT missed it
          .openboards_real_delay_sec = 42.5,
          .source = DelaySource::kGtfsRt,
      });
  auto const r_sub = run_backward_meat_dp({tA, tB}, ov, overlay_sub, env, cfg);
  auto const p_sub = r_sub.lookup("T_A", 1, 0);
  REQUIRE(p_sub.has_value());
  REQUIRE(p_sub->subminute_applied);
  REQUIRE(std::fabs(p_sub->slack_sec - 17.5) < 1e-6);
  REQUIRE(p_sub->p_catch_primary < p0->p_catch_primary);
  REQUIRE(r_sub.stats.subminute_events_used >= 1);
}

static void test_backward_meat_dp_systemanschluss_and_canceled_trip() {
  // At HUB:
  //   T_CANCELED departs at 1200 -> DEST 1500 (MUST be skipped!)
  //   T_FAST     departs at 1180 -> DEST 1700 (only feasible via Systemanschluss min=150s)
  //   T_BACKUP   departs at 1500 -> DEST 2200 (safe fallback)
  TimeExpandedTrip tIn{
      .trip_uid = "T_IN",
      .route_short = "ICE 512",
      .stops = {
          {0, "ORIGIN", "", "1", 0, 0, false},
          {1, "HUB", "2", "2", 1000, 1000, false},
      },
  };
  TimeExpandedTrip tCanceled{
      .trip_uid = "T_CANCELED",
      .route_short = "IC 999",
      .is_canceled = true,
      .stops = {
          {0, "HUB", "3", "3", 1200, 1200, true},
          {1, "DEST", "1", "1", 1500, 1500, true},
      },
  };
  TimeExpandedTrip tFast{
      .trip_uid = "T_FAST",
      .route_short = "RE 30",
      .stops = {
          {0, "HUB", "3", "3", 1180, 1180, false},
          {1, "DEST", "2", "2", 1700, 1700, false},
      },
  };
  TimeExpandedTrip tBackup{
      .trip_uid = "T_BACKUP",
      .route_short = "RE 40",
      .stops = {
          {0, "HUB", "6", "6", 1500, 1500, false},
          {1, "DEST", "2", "2", 2200, 2200, false},
      },
  };

  TransferOverrideTable ov;
  ov.set_systemanschluss("HUB", "ICE 512", "RE 30", 150, true, "Systemanschluss");

  SubMinuteDelayOverlay delays;
  CorridorEnvelope env;
  MeatConfig cfg;
  cfg.destination_station_id = "DEST";
  cfg.deadline_epoch_sec = 2500;
  cfg.default_min_transfer_sec = 240;

  auto const res =
      run_backward_meat_dp({tIn, tCanceled, tFast, tBackup}, ov, delays, env, cfg);
  auto const p = res.lookup("T_IN", 1, 0);
  REQUIRE(p.has_value());
  REQUIRE(p->action == MeatActionKind::kTransfer);
  REQUIRE(p->next_trip_uid == "T_FAST");
  REQUIRE(p->next_trip_uid != "T_CANCELED");
  REQUIRE(p->override_applied);
  REQUIRE(p->effective_min_transfer_sec == 150);
  REQUIRE(p->p_catch_primary >= cfg.guaranteed_catch_floor);
  REQUIRE(res.stats.canceled_targets_skipped >= 1);
  REQUIRE(res.stats.overrides_applied >= 1);
}

static void test_corridor_pruning_preserves_optimal_value() {
  TimeExpandedTrip tMain{
      .trip_uid = "T_MAIN",
      .route_short = "ICE 1",
      .stops = {
          {0, "A", "", "1", 0, 0, false},
          {1, "B", "1", "1", 600, 600, false},
          {2, "DEST", "1", "1", 1200, 1200, false},
      },
  };
  TimeExpandedTrip tFar{
      .trip_uid = "T_FAR",
      .route_short = "RB 99",
      .stops = {
          {0, "FAR1", "", "1", 100, 100, false},
          {1, "FAR2", "1", "1", 900, 900, false},
      },
  };

  TransferOverrideTable ov;
  SubMinuteDelayOverlay delays;
  MeatConfig cfg;
  cfg.destination_station_id = "DEST";
  cfg.deadline_epoch_sec = 1500;

  CorridorEnvelope env_empty;
  auto const full = run_backward_meat_dp({tMain, tFar}, ov, delays, env_empty, cfg);

  CorridorEnvelope env_pruned;
  env_pruned.set_bound("DEST", 0, 0);
  env_pruned.set_bound("B", 600, 0);
  env_pruned.set_bound("A", 1200, 0);
  env_pruned.set_bound("FAR1", 5000, 1);  // exceeds deadline
  env_pruned.set_bound("FAR2", 5000, 1);

  auto const pruned = run_backward_meat_dp({tMain, tFar}, ov, delays, env_pruned, cfg);
  auto const full_a = full.lookup("T_MAIN", 0, 0);
  auto const pruned_a = pruned.lookup("T_MAIN", 0, 0);
  REQUIRE(full_a.has_value() && pruned_a.has_value());
  REQUIRE(std::fabs(full_a->expected_arr_epoch_sec -
                    pruned_a->expected_arr_epoch_sec) < 1e-6);
  REQUIRE(pruned.stats.states_pruned_corridor > 0);
  REQUIRE(pruned.stats.states_evaluated < full.stats.states_evaluated);
}

static void test_clamped_stop_slack_respects_monotonic_floor() {
  // T_CLAMP arrives at ORIGIN at 1000 -> dep 1000, then arrives at HUB sched=900
  // with raw_delay_sec=-60 -> monotonic floor clamps arr_epoch_sec to 1000!
  // T_NEXT departs HUB at sched=1300 -> eff_min=240 -> slack MUST be 60s
  // (using clamped 1000), NOT 220s (using raw 900 - 60 = 840).
  TimeExpandedTrip tClamp{
      .trip_uid = "T_CLAMP",
      .route_short = "ICE 50",
      .stops = {
          {0, "ORIGIN", "", "1", 1000, 1000, false},
          {1, "HUB", "2", "2", 900, 900, false},
      },
  };
  TimeExpandedTrip tNext{
      .trip_uid = "T_NEXT",
      .route_short = "RE 60",
      .stops = {
          {0, "HUB", "3", "3", 1300, 1300, false},
          {1, "DEST", "1", "1", 2000, 2000, false},
      },
  };
  SubMinuteDelayOverlay delays;
  delays.set_entry(
      DelayOverlayKey{"T_CLAMP", 1, DelayEventType::kArr},
      DelayOverlayEntry{.delay_sec = -60, .source = DelaySource::kGtfsRt});
  TransferOverrideTable ov;
  CorridorEnvelope env;
  MeatConfig cfg;
  cfg.destination_station_id = "DEST";
  cfg.deadline_epoch_sec = 3000;
  cfg.default_min_transfer_sec = 240;

  auto const res = run_backward_meat_dp({tClamp, tNext}, ov, delays, env, cfg);
  auto const p = res.lookup("T_CLAMP", 1, 0);
  REQUIRE(p.has_value());
  REQUIRE(p->action == MeatActionKind::kTransfer);
  REQUIRE(std::fabs(p->slack_sec - 60.0) < 1e-6);
  REQUIRE(res.stats.clamped_propagations >= 1);
}

static void test_multi_candidate_fallback_independence() {
  // At HUB (arr=1000, default min=240):
  //   C1 departs 1250 -> slack 10s, arrives 1300 (risky, p_catch ~0.528)
  //   C2 departs 1300 -> slack 60s, arrives 1350 (moderate, p_catch ~0.661)
  //   C3 departs 1600 -> slack 360s, arrives 2000 (safe, p_catch ~0.982)
  // C2's miss branch MUST use safe fallback C3 (2000), NOT C1's mutated `best`
  // expected arrival (~1630). Verify C1's fallback is C3 and expected arrival
  // matches analytical p_catch * arr_c1 + (1 - p_catch) * 2000.
  TimeExpandedTrip tIn{
      .trip_uid = "T_IN",
      .route_short = "ICE 10",
      .stops = {
          {0, "ORIGIN", "", "1", 0, 0, false},
          {1, "HUB", "1", "1", 1000, 1000, false},
      },
  };
  TimeExpandedTrip c1{
      .trip_uid = "C1",
      .route_short = "RE 1",
      .stops = {
          {0, "HUB", "2", "2", 1250, 1250, false},
          {1, "DEST", "1", "1", 1300, 1300, false},
      },
  };
  TimeExpandedTrip c2{
      .trip_uid = "C2",
      .route_short = "RE 2",
      .stops = {
          {0, "HUB", "3", "3", 1300, 1300, false},
          {1, "DEST", "1", "1", 1350, 1350, false},
      },
  };
  TimeExpandedTrip c3{
      .trip_uid = "C3",
      .route_short = "RE 3",
      .stops = {
          {0, "HUB", "4", "4", 1600, 1600, false},
          {1, "DEST", "1", "1", 2000, 2000, false},
      },
  };
  TransferOverrideTable ov;
  SubMinuteDelayOverlay delays;
  CorridorEnvelope env;
  MeatConfig cfg;
  cfg.destination_station_id = "DEST";
  cfg.deadline_epoch_sec = 2500;
  cfg.default_min_transfer_sec = 240;

  auto const res = run_backward_meat_dp({tIn, c1, c2, c3}, ov, delays, env, cfg);
  auto const p = res.lookup("T_IN", 1, 0);
  REQUIRE(p.has_value());
  REQUIRE(p->action == MeatActionKind::kTransfer);
  REQUIRE(p->fallback_trip_uid == "C3");
  // Analytical check for winning candidate using fallback C3 = 2000
  double const target_arr = (p->next_trip_uid == "C1") ? 1300.0 : (p->next_trip_uid == "C2") ? 1350.0 : 2000.0;
  double const expected = p->p_catch_primary * target_arr + (1.0 - p->p_catch_primary) * 2000.0;
  REQUIRE(std::fabs(p->expected_arr_epoch_sec - expected) < 1e-3);
}

int main() {
  test_transfer_override_precedence();
  test_clamped_monotonic_delay_propagation();
  test_subminute_delay_and_openboards_real_affect_p_catch();
  test_backward_meat_dp_systemanschluss_and_canceled_trip();
  test_corridor_pruning_preserves_optimal_value();
  test_clamped_stop_slack_respects_monotonic_floor();
  test_multi_candidate_fallback_independence();
  std::cout << "All meat_nigiri DP tests PASSED\n";
  return 0;
}
