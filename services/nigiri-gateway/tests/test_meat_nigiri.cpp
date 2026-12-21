#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "meat_nigiri.hpp"
#include "meat_rerank.hpp"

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

static void test_meat_rerank_wiring_and_fallback() {
  using rtr::gateway::CandidateJourney;
  using rtr::gateway::CandidateLeg;

  auto make_leg = [](std::string uid, std::string route, std::string from,
                     std::string to, std::uint16_t enter, std::uint16_t exit,
                     std::int64_t dep, std::int64_t arr,
                     std::string dep_trk = "1", std::string arr_trk = "1",
                     bool canceled = false) {
    CandidateLeg l;
    l.journey_uid = std::move(uid);
    l.route_short = std::move(route);
    l.from_id = std::move(from);
    l.to_id = std::move(to);
    l.stop_enter = enter;
    l.stop_exit = exit;
    l.sched_dep_epoch_sec = dep;
    l.sched_arr_epoch_sec = arr;
    l.rt_dep_epoch_sec = dep;
    l.rt_arr_epoch_sec = arr;
    l.dep_track = std::move(dep_trk);
    l.arr_track = std::move(arr_trk);
    l.is_canceled = canceled;
    return l;
  };

  CandidateJourney j_risky_fast;
  j_risky_fast.id = "j_fast";
  j_risky_fast.dep_epoch_sec = 0;
  j_risky_fast.arr_epoch_sec = 1700;
  j_risky_fast.transfers = 1;
  j_risky_fast.legs = {
      make_leg("v2:DE:DB:in", "ICE 512", "ORIGIN", "HUB", 0, 1, 0, 1000, "1", "2"),
      make_leg("v2:DE:DB:fast", "RE 30", "HUB", "DEST", 0, 1, 1180, 1700, "3", "1"),
  };

  CandidateJourney j_safe_slow;
  j_safe_slow.id = "j_slow";
  j_safe_slow.dep_epoch_sec = 0;
  j_safe_slow.arr_epoch_sec = 2200;
  j_safe_slow.transfers = 1;
  j_safe_slow.legs = {
      make_leg("v2:DE:DB:in", "ICE 512", "ORIGIN", "HUB", 0, 1, 0, 1000, "1", "2"),
      make_leg("v2:DE:DB:slow", "RE 40", "HUB", "DEST", 0, 1, 1500, 2200, "6", "1"),
  };

  std::vector<CandidateJourney> cands = {j_safe_slow, j_risky_fast};
  TransferOverrideTable empty_ov;
  SubMinuteDelayOverlay empty_delay;
  CorridorEnvelope empty_env;

  // 1. Clean fallback when no overlays/overrides/corridor loaded.
  auto const fb = apply_meat_dp_to_candidates(
      cands, "DEST", 3000, 4, empty_ov, empty_delay, empty_env, 240, true);
  REQUIRE(!fb.applied);
  REQUIRE(fb.fallback_no_overlay);
  REQUIRE(cands[0].id == "j_slow");  // order untouched

  // 2. With Systemanschluss override + sub-minute delay overlay, DP runs and
  // populates meat_* fields on candidates and sub_min_* delay fields on legs.
  TransferOverrideTable ov;
  ov.set_systemanschluss("HUB", "ICE 512", "RE 30", 150, true, "Systemanschluss");
  SubMinuteDelayOverlay delays;
  delays.set_entry(
      DelayOverlayKey{"v2:DE:DB:in", 1, DelayEventType::kArr},
      DelayOverlayEntry{
          .delay_sec = 0,
          .openboards_real_delay_sec = 20.5,
          .source = DelaySource::kGtfsRt,
      });

  auto const res = apply_meat_dp_to_candidates(
      cands, "DEST", 3000, 4, ov, delays, empty_env, 240, true);
  REQUIRE(res.applied);
  REQUIRE(!res.fallback_no_overlay);
  REQUIRE(res.overrides_applied >= 1);
  REQUIRE(res.subminute_events_used >= 1);
  REQUIRE(res.candidates_rescored == 2);
  REQUIRE(cands[0].meat_expected_arr_epoch_sec.has_value());
  REQUIRE(cands[0].meat_override_applied);
  REQUIRE(cands[0].meat_subminute_applied);
  REQUIRE(cands[0].legs[0].sub_min_arr_delay_sec.has_value());
  REQUIRE(*cands[0].legs[0].sub_min_arr_delay_sec == 21);
}

static void test_meat_rerank_multi_run_collision_and_post_sort_order() {
  using rtr::gateway::CandidateJourney;
  using rtr::gateway::CandidateLeg;
  using rtr::gateway::RunEnterExitKey;

  auto make_run_leg = [](std::string uid, std::uint32_t t_idx,
                         std::string route, std::string from, std::string to,
                         std::uint16_t enter, std::uint16_t exit,
                         std::int64_t dep, std::int64_t arr) {
    CandidateLeg l;
    l.journey_uid = std::move(uid);
    l.route_short = std::move(route);
    l.from_id = std::move(from);
    l.to_id = std::move(to);
    l.stop_enter = enter;
    l.stop_exit = exit;
    l.sched_dep_epoch_sec = dep;
    l.sched_arr_epoch_sec = arr;
    l.rt_dep_epoch_sec = dep;
    l.rt_arr_epoch_sec = arr;
    l.dep_track = "1";
    l.arr_track = "1";
    l.run_key = RunEnterExitKey{
        .transport_idx = t_idx,
        .day_idx = 10,
        .rt_transport_idx = RunEnterExitKey::kInvalidIdx,
        .stop_enter = enter,
        .stop_exit = exit,
        .is_footpath = false,
        .from_id = l.from_id,
        .to_id = l.to_id,
        .dep_epoch_sec = dep,
        .arr_epoch_sec = arr,
    };
    return l;
  };

  // Two hourly runs of the exact same journey_uid ("v2:DE:DB:ice512").
  CandidateJourney run1;
  run1.id = "ice512_0800";
  run1.dep_epoch_sec = 0;
  run1.arr_epoch_sec = 1800;
  run1.legs = {make_run_leg("v2:DE:DB:ice512", 101, "ICE 512", "ORIGIN", "DEST",
                            0, 3, 0, 1800)};

  CandidateJourney run2;
  run2.id = "ice512_0900";
  run2.dep_epoch_sec = 3600;
  run2.arr_epoch_sec = 5400;
  run2.legs = {make_run_leg("v2:DE:DB:ice512", 202, "ICE 512", "ORIGIN", "DEST",
                            0, 3, 3600, 5400)};

  REQUIRE(candidate_leg_trip_uid(run1.legs[0]) !=
          candidate_leg_trip_uid(run2.legs[0]));

  std::vector<CandidateJourney> cands = {run2, run1};  // intentionally reversed
  TransferOverrideTable ov;
  SubMinuteDelayOverlay delays;
  // Delay ONLY run1 via its run-unique DP key; run2 MUST remain untouched.
  delays.set_entry(
      DelayOverlayKey{candidate_leg_trip_uid(run1.legs[0]), 3,
                      DelayEventType::kArr},
      DelayOverlayEntry{.delay_sec = 4000, .source = DelaySource::kPredicted});
  CorridorEnvelope env;

  // Use max_transfers=0 so DP scores each run on its own (no origin transfer
  // from delayed run1 onto run2), directly verifying run-key isolation and
  // post-sort ordering.
  auto const res = apply_meat_dp_to_candidates(cands, "DEST", 10000, 0, ov,
                                               delays, env, 240, true);
  REQUIRE(res.applied);
  REQUIRE(res.trips_indexed == 2);
  REQUIRE(res.candidates_rescored == 2);
  // Post-sort order: run2 (arr=5400) MUST now precede delayed run1 (arr=1800+4000=5800).
  REQUIRE(cands[0].id == "ice512_0900");
  REQUIRE(cands[1].id == "ice512_0800");
  REQUIRE(std::fabs(*cands[0].meat_expected_arr_epoch_sec - 5400.0) < 1e-6);
  REQUIRE(std::fabs(*cands[1].meat_expected_arr_epoch_sec - 5800.0) < 1e-6);
  REQUIRE(!cands[0].legs[0].sub_min_arr_delay_sec.has_value());
  REQUIRE(*cands[1].legs[0].sub_min_arr_delay_sec == 4000);
}

static void test_meat_rerank_trip_cancel_only_overlay_and_dwell() {
  using rtr::gateway::CandidateJourney;
  using rtr::gateway::CandidateLeg;

  CandidateJourney j_cancel;
  j_cancel.id = "j_cancel";
  j_cancel.dep_epoch_sec = 0;
  j_cancel.arr_epoch_sec = 1200;
  CandidateLeg lc;
  lc.journey_uid = "v2:DE:DB:dead";
  lc.route_short = "IC 1";
  lc.from_id = "ORIGIN";
  lc.to_id = "DEST";
  lc.stop_enter = 0;
  lc.stop_exit = 2;
  lc.sched_dep_epoch_sec = 0;
  lc.sched_arr_epoch_sec = 1200;
  j_cancel.legs = {lc};

  CandidateJourney j_live;
  j_live.id = "j_live";
  j_live.dep_epoch_sec = 0;
  j_live.arr_epoch_sec = 2000;
  CandidateLeg l1;
  l1.journey_uid = "v2:DE:DB:live";
  l1.route_short = "ICE 2";
  l1.from_id = "ORIGIN";
  l1.to_id = "HUB";
  l1.stop_enter = 0;
  l1.stop_exit = 1;
  l1.sched_dep_epoch_sec = 0;
  l1.sched_arr_epoch_sec = 900;
  l1.run_key.transport_idx = 500;
  l1.run_key.day_idx = 10;
  CandidateLeg l2 = l1;
  l2.from_id = "HUB";
  l2.to_id = "DEST";
  l2.stop_enter = 1;
  l2.stop_exit = 2;
  l2.sched_dep_epoch_sec = 1020;  // 120s dwell at HUB
  l2.sched_arr_epoch_sec = 2000;
  l2.run_key.transport_idx = 500;
  l2.run_key.day_idx = 10;
  j_live.legs = {l1, l2};

  // Trip-cancel-only overlay (no stop-level entries!).
  SubMinuteDelayOverlay delays;
  delays.set_trip_canceled("v2:DE:DB:dead", false);
  REQUIRE(!delays.empty());
  REQUIRE(delays.size() == 1);

  std::vector<CandidateJourney> cands = {j_cancel, j_live};
  TransferOverrideTable ov;
  CorridorEnvelope env;
  auto const res = apply_meat_dp_to_candidates(cands, "DEST", 5000, 4, ov,
                                               delays, env, 240, true);
  REQUIRE(res.applied);
  REQUIRE(!res.fallback_no_overlay);
  REQUIRE(cands[0].id == "j_live");
  REQUIRE(cands[1].id == "j_cancel");
  REQUIRE(cands[1].has_canceled_leg);
  REQUIRE(std::fabs(*cands[0].meat_expected_arr_epoch_sec - 2000.0) < 1e-6);
}

int main() {
  test_transfer_override_precedence();
  test_clamped_monotonic_delay_propagation();
  test_subminute_delay_and_openboards_real_affect_p_catch();
  test_backward_meat_dp_systemanschluss_and_canceled_trip();
  test_corridor_pruning_preserves_optimal_value();
  test_clamped_stop_slack_respects_monotonic_floor();
  test_multi_candidate_fallback_independence();
  test_meat_rerank_wiring_and_fallback();
  test_meat_rerank_multi_run_collision_and_post_sort_order();
  test_meat_rerank_trip_cancel_only_overlay_and_dwell();
  std::cout << "All meat_nigiri DP tests PASSED\n";
  return 0;
}
