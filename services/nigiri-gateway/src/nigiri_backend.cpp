#include "nigiri_backend.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dedup.hpp"
#include "journey_uid.hpp"
#include "meat_nigiri.hpp"
#include "meat_rerank.hpp"
#include "sweep.hpp"
#include "tz_berlin.hpp"

// Real motis-project/nigiri headers (pinned commit 6606beada78f4ab8d69c6987002aaa59da9566aa).
// ZERO LOC modified in nigiri.
#include "date/date.h"
#include "nigiri/loader/load.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/raptor_state.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/search.h"
#include "nigiri/routing/transfer_time_settings.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"
#include "utl/progress_tracker.h"

namespace rtr::gateway {

namespace {

using namespace std::chrono;

nigiri::routing::transfer_time_settings to_nigiri_settings(
    SweepProfile const& p) {
  nigiri::routing::transfer_time_settings s;
  s.default_ = p.is_default;
  s.min_transfer_time_ = nigiri::duration_t{p.min_transfer_min};
  s.additional_time_ = nigiri::duration_t{p.additional_min};
  s.factor_ = p.factor;
  return s;
}

std::string format_service_date(
    std::int64_t epoch_sec,
    std::optional<std::int32_t> tz_offset_min = std::nullopt) {
  return format_service_date_berlin(epoch_sec, tz_offset_min);
}

std::int32_t to_service_minute(std::int64_t epoch_sec,
                               std::int64_t day_midnight_sec) {
  return static_cast<std::int32_t>((epoch_sec - day_midnight_sec) / 60);
}

std::string read_binary_file(std::string const& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("failed to open file: " + path);
  }
  std::ostringstream oss;
  oss << in.rdbuf();
  return oss.str();
}

bool is_long_distance_clasz(nigiri::clasz c) {
  return c == nigiri::clasz::kHighSpeed || c == nigiri::clasz::kLongDistance ||
         c == nigiri::clasz::kCoach || c == nigiri::clasz::kNight;
}

std::string clasz_token(nigiri::clasz c) {
  switch (c) {
    case nigiri::clasz::kHighSpeed:
      return "ICE";
    case nigiri::clasz::kLongDistance:
      return "IC";
    case nigiri::clasz::kRegional:
      return "RE";
    case nigiri::clasz::kSuburban:
      return "S";
    case nigiri::clasz::kSubway:
      return "U";
    case nigiri::clasz::kTram:
      return "TRAM";
    case nigiri::clasz::kBus:
      return "BUS";
    case nigiri::clasz::kNight:
      return "NJ";
    default:
      return "TRAIN";
  }
}

CandidateJourney convert_journey(nigiri::timetable const& tt,
                                 nigiri::rt_timetable const* rtt,
                                 nigiri::routing::journey const& nj,
                                 std::string const& profile_name,
                                 std::string const& feed_ns,
                                 bool from_static_pass,
                                 std::int64_t day_midnight_sec,
                                 std::optional<std::int32_t> tz_offset_min) {
  CandidateJourney out;
  out.source_profile = profile_name;
  out.from_static_pass = from_static_pass;
  out.transfers = nj.transfers_;
  out.dep_epoch_sec = duration_cast<seconds>(nj.departure_time().time_since_epoch()).count();
  out.arr_epoch_sec = duration_cast<seconds>(nj.arrival_time().time_since_epoch()).count();
  out.dep_min = to_service_minute(out.dep_epoch_sec, day_midnight_sec);
  out.arr_min = to_service_minute(out.arr_epoch_sec, day_midnight_sec);
  out.duration_min = static_cast<std::int32_t>((out.arr_epoch_sec - out.dep_epoch_sec) / 60);

  out.legs.reserve(nj.legs_.size());
  for (auto const& nl : nj.legs_) {
    CandidateLeg cl;
    cl.from_static_pass = from_static_pass;
    cl.from_id = std::string(tt.locations_.ids_[nl.from_].view());
    cl.to_id = std::string(tt.locations_.ids_[nl.to_].view());
    cl.from_name = std::string(
        tt.get_default_translation(tt.locations_.names_[nl.from_]));
    cl.to_name = std::string(
        tt.get_default_translation(tt.locations_.names_[nl.to_]));
    cl.rt_dep_epoch_sec =
        duration_cast<seconds>(nl.dep_time_.time_since_epoch()).count();
    cl.rt_arr_epoch_sec =
        duration_cast<seconds>(nl.arr_time_.time_since_epoch()).count();
    cl.sched_dep_epoch_sec = cl.rt_dep_epoch_sec;
    cl.sched_arr_epoch_sec = cl.rt_arr_epoch_sec;
    cl.dep_min = to_service_minute(cl.rt_dep_epoch_sec, day_midnight_sec);
    cl.arr_min = to_service_minute(cl.rt_arr_epoch_sec, day_midnight_sec);

    if (auto const run_opt = nl.get_run(); run_opt.has_value()) {
      auto const& ree = *run_opt;
      cl.is_footpath = false;
      // Normalize stop_exit to INCLUSIVE last stop index (nigiri stop_range_.to_ is exclusive).
      cl.stop_enter = static_cast<std::uint16_t>(ree.stop_range_.from_);
      cl.stop_exit = static_cast<std::uint16_t>(
          ree.stop_range_.to_ > ree.stop_range_.from_
              ? ree.stop_range_.to_ - 1
              : ree.stop_range_.from_);
      cl.run_key = RunEnterExitKey{
          .transport_idx = static_cast<std::uint32_t>(ree.r_.t_.t_idx_.v_),
          .day_idx = static_cast<std::int32_t>(ree.r_.t_.day_.v_),
          .rt_transport_idx = static_cast<std::uint32_t>(ree.r_.rt_.v_),
          .stop_enter = cl.stop_enter,
          .stop_exit = cl.stop_exit,
          .is_footpath = false,
          .from_id = cl.from_id,
          .to_id = cl.to_id,
          .dep_epoch_sec = cl.sched_dep_epoch_sec,
          .arr_epoch_sec = cl.sched_arr_epoch_sec,
      };

      nigiri::rt::frun fr{tt, from_static_pass ? nullptr : rtt, ree.r_};
      if (fr.size() > 0) {
        auto const enter_idx = static_cast<nigiri::stop_idx_t>(
            std::min<std::size_t>(cl.stop_enter, fr.size() - 1));
        auto const exit_idx = static_cast<nigiri::stop_idx_t>(
            std::min<std::size_t>(cl.stop_exit, fr.size() - 1));
        auto const enter_stop = fr[enter_idx];
        auto const exit_stop = fr[exit_idx];

        cl.sched_dep_epoch_sec =
            duration_cast<seconds>(
                enter_stop.scheduled_time(nigiri::event_type::kDep).time_since_epoch())
                .count();
        cl.sched_arr_epoch_sec =
            duration_cast<seconds>(
                exit_stop.scheduled_time(nigiri::event_type::kArr).time_since_epoch())
                .count();
        cl.rt_dep_epoch_sec =
            duration_cast<seconds>(
                enter_stop.time(nigiri::event_type::kDep).time_since_epoch())
                .count();
        cl.rt_arr_epoch_sec =
            duration_cast<seconds>(
                exit_stop.time(nigiri::event_type::kArr).time_since_epoch())
                .count();
        cl.dep_min = to_service_minute(cl.sched_dep_epoch_sec, day_midnight_sec);
        cl.arr_min = to_service_minute(cl.sched_arr_epoch_sec, day_midnight_sec);
        cl.live_dep_delay_min = static_cast<std::int32_t>(
            enter_stop.delay(nigiri::event_type::kDep).count());
        cl.live_arr_delay_min = static_cast<std::int32_t>(
            exit_stop.delay(nigiri::event_type::kArr).count());

        cl.is_canceled = enter_stop.is_cancelled() || exit_stop.is_cancelled();
        cl.is_partial_cancel = fr.is_cancelled() && !cl.is_canceled;
        if (cl.is_canceled || cl.is_partial_cancel) {
          out.has_canceled_leg = true;
        }

        auto const clasz = enter_stop.get_clasz(nigiri::event_type::kDep);
        cl.is_long_distance = is_long_distance_clasz(clasz);
        cl.train_cat = clasz_token(clasz);
        cl.route_short = std::string(
            enter_stop.route_short_name(nigiri::event_type::kDep, nigiri::lang_t{}));
        if (cl.route_short.empty()) {
          cl.route_short = std::string(
              enter_stop.display_name(nigiri::event_type::kDep, nigiri::lang_t{}));
        }
        auto const dep_trk = enter_stop.track(nigiri::lang_t{});
        if (!dep_trk.empty()) {
          cl.dep_track = std::string(dep_trk);
        }
        auto const arr_trk = exit_stop.track(nigiri::lang_t{});
        if (!arr_trk.empty()) {
          cl.arr_track = std::string(arr_trk);
        }

        auto const& provider = enter_stop.get_provider(nigiri::event_type::kDep);
        auto const agency_id = std::string(tt.strings_.get(provider.id_));
        // Build journey_uid v2 from the full run's origin/terminus stop names
        // (NOT passenger boarding/alighting stops).
        auto const first_stop = enter_stop.get_first_trip_stop(nigiri::event_type::kDep);
        auto const last_stop = enter_stop.get_last_trip_stop(nigiri::event_type::kDep);
        auto const run_origin_name = std::string(tt.get_default_translation(
            tt.locations_.names_[first_stop.get_location_idx()]));
        auto const run_terminus_name = std::string(tt.get_default_translation(
            tt.locations_.names_[last_stop.get_location_idx()]));
        auto const run_dep_epoch_sec =
            duration_cast<seconds>(
                first_stop.scheduled_time(nigiri::event_type::kDep).time_since_epoch())
                .count();
        auto const svc_date = format_service_date(run_dep_epoch_sec, tz_offset_min);
        auto const uid = build_journey_uid_v2(
            feed_ns, agency_id, cl.route_short, cl.train_cat, run_origin_name,
            run_terminus_name, svc_date, cl.sched_dep_epoch_sec);
        cl.operator_uid = uid.operator_uid;
        cl.journey_uid = uid.hash_id;

        cl.run_key.dep_epoch_sec = cl.sched_dep_epoch_sec;
        cl.run_key.arr_epoch_sec = cl.sched_arr_epoch_sec;
      }
    } else {
      cl.is_footpath = true;
      cl.route_short = "WALK";
      cl.train_cat = "WALK";
      cl.run_key = RunEnterExitKey{
          .is_footpath = true,
          .from_id = cl.from_id,
          .to_id = cl.to_id,
          .dep_epoch_sec = cl.sched_dep_epoch_sec,
          .arr_epoch_sec = cl.sched_arr_epoch_sec,
      };
    }

    out.legs.push_back(std::move(cl));
  }

  return out;
}

class NigiriBackend final : public RoutingBackend {
 public:
  explicit NigiriBackend(GatewayConfig cfg) : cfg_(std::move(cfg)) {
    if (!cfg_.timetable_path.empty()) {
      reload(cfg_.timetable_path, cfg_.gtfsrt_path);
    }
  }

  std::string backend_name() const override { return "nigiri-6606beada78f"; }

  bool ready() const override {
    std::lock_guard lock(mu_);
    return static_cast<bool>(tt_);
  }

  std::uint64_t generation() const override {
    std::lock_guard lock(mu_);
    return generation_;
  }

  std::int64_t rt_feed_timestamp() const override {
    std::lock_guard lock(mu_);
    return rt_feed_ts_;
  }

  bool meat_dp_enabled() const override { return cfg_.use_meat_dp; }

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

  ReloadResult reload(std::string const& timetable_path,
                      std::string const& gtfsrt_path) override {
    // Serialize reloads (keeps mu_ free so /route and /health stay non-blocking).
    std::lock_guard reload_lock(reload_mu_);
    ReloadResult res;
    if (timetable_path.empty()) {
      res.ok = false;
      res.message = "timetable_path is empty";
      return res;
    }
    try {
      auto holder = std::make_shared<TimetableHolder>();
      std::filesystem::path const p(timetable_path);
      std::string ext = p.extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      auto const today = date::floor<date::days>(system_clock::now());
      if (std::filesystem::is_directory(p) || ext == ".zip") {
        // Wide service window covering active & upcoming GTFS feeds.
        nigiri::interval<date::sys_days> const range{
            today - date::days{14}, today + date::days{45}};
        nigiri::loader::timetable_source src{
            .tag_ = cfg_.feed_ns,
            .path_ = timetable_path,
            .loader_config_ = {},
        };
        nigiri::loader::finalize_options opts{};
        auto const pt_guard = utl::activate_progress_tracker("nigiri-gateway");
        holder->loaded.emplace(nigiri::loader::load({src}, opts, range));
      } else {
        holder->mapped.emplace(nigiri::timetable::read(p));
      }
      auto const& loaded_tt = holder->get();
      auto const tt_iv = loaded_tt.internal_interval_days();
      if (tt_iv.from_ >= tt_iv.to_) {
        throw std::runtime_error("loaded timetable has empty active date interval");
      }
      auto rt_day = today;
      if (rt_day < tt_iv.from_ || rt_day >= tt_iv.to_) {
        rt_day = tt_iv.from_;
      }
      auto new_rtt = std::make_shared<nigiri::rt_timetable>(
          nigiri::rt::create_rt_timetable(loaded_tt, rt_day));
      std::int64_t feed_ts = 0;

      if (!gtfsrt_path.empty() && std::filesystem::exists(gtfsrt_path)) {
        auto const pb = read_binary_file(gtfsrt_path);
        auto const stats = nigiri::rt::gtfsrt_update_buf(
            loaded_tt, *new_rtt, nigiri::source_idx_t{0}, cfg_.feed_ns, pb, false);
        feed_ts = duration_cast<seconds>(stats.feed_timestamp_.time_since_epoch()).count();
      }

      std::lock_guard lock(mu_);
      tt_ = std::move(holder);
      rtt_ = std::move(new_rtt);
      rt_feed_ts_ = feed_ts;
      ++generation_;
      cfg_.timetable_path = timetable_path;
      cfg_.gtfsrt_path = gtfsrt_path;

      res.ok = true;
      res.message = "reloaded timetable and rt overlay";
      res.timetable_generation = generation_;
      res.rt_feed_timestamp = rt_feed_ts_;
    } catch (std::exception const& e) {
      res.ok = false;
      res.message = e.what();
    }
    return res;
  }

  RouteResponse route(RouteRequest const& req) override {
    auto const t0 = steady_clock::now();
    RouteResponse resp;
    resp.backend = backend_name();
    resp.from = req.from;
    resp.to = req.to;

    std::shared_ptr<TimetableHolder> tt_snap;
    std::shared_ptr<nigiri::rt_timetable> rtt_snap;
    meat::TransferOverrideTable overrides_snap;
    meat::SubMinuteDelayOverlay overlay_snap;
    {
      std::lock_guard lock(mu_);
      tt_snap = tt_;
      rtt_snap = rtt_;
      overrides_snap = overrides_;
      overlay_snap = delay_overlay_;
    }
    if (!tt_snap) {
      resp.ok = false;
      resp.error = "timetable not loaded (call /reload or set NIGIRI_TIMETABLE_PATH)";
      return resp;
    }

    auto const& tt = tt_snap->get();
    auto const from_loc =
        tt.find(nigiri::location_id{req.from, nigiri::source_idx_t{0}});
    auto const to_loc =
        tt.find(nigiri::location_id{req.to, nigiri::source_idx_t{0}});
    if (!from_loc.has_value() || !to_loc.has_value()) {
      resp.ok = false;
      resp.error = "unknown origin or destination location_id";
      return resp;
    }

    std::int64_t effective_dep_sec = req.dep_epoch_sec;
    if (effective_dep_sec == 0 && !req.date.empty()) {
      std::istringstream dss(req.date);
      date::sys_days parsed_day;
      dss >> date::parse("%F", parsed_day);
      if (dss.fail()) {
        resp.ok = false;
        resp.error = "invalid date format (expected YYYY-MM-DD)";
        return resp;
      }
      date::year_month_day const ymd{parsed_day};
      effective_dep_sec = berlin_date_midnight_utc_sec(
          static_cast<int>(ymd.year()), static_cast<unsigned>(ymd.month()),
          static_cast<unsigned>(ymd.day()), req.tz_offset_min);
    }
    if (effective_dep_sec <= 0) {
      effective_dep_sec =
          duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
    }

    auto const dep_tp = nigiri::unixtime_t{
        duration_cast<minutes>(seconds{effective_dep_sec})};
    auto const end_tp = dep_tp + minutes{std::max<std::int32_t>(15, req.window_min)};
    auto const day_midnight_sec =
        berlin_day_midnight_epoch_sec(effective_dep_sec, req.tz_offset_min);

    thread_local nigiri::routing::search_state s_state;
    thread_local nigiri::routing::raptor_state r_state;

    std::vector<CandidateJourney> raw_journeys;
    auto const profiles = k_default_sweep_profiles();

    auto run_pass = [&](SweepProfile const& profile,
                        nigiri::rt_timetable const* active_rtt,
                        std::uint8_t max_transfers,
                        bool is_static_pass) {
      nigiri::routing::query q;
      q.start_time_ = nigiri::interval<nigiri::unixtime_t>{dep_tp, end_tp};
      q.start_.emplace_back(*from_loc, nigiri::duration_t{0}, 0U);
      q.destination_.emplace_back(*to_loc, nigiri::duration_t{0}, 0U);
      q.max_transfers_ = max_transfers;
      q.transfer_time_settings_ = to_nigiri_settings(profile);

      auto const result =
          nigiri::routing::raptor_search<void, nigiri::routing::raptor_state>(
              tt, active_rtt, s_state, r_state, std::move(q),
              nigiri::direction::kForward);
      if (result.journeys_ == nullptr) {
        return std::vector<CandidateJourney>{};
      }
      std::vector<CandidateJourney> out;
      out.reserve(result.journeys_->size());
      for (auto const& j : *result.journeys_) {
        out.push_back(convert_journey(tt, active_rtt, j, profile.name,
                                      cfg_.feed_ns, is_static_pass,
                                      day_midnight_sec, req.tz_offset_min));
      }
      return out;
    };

    // K=4 transfer_time_settings sweep via raptor_search<void, raptor_state>
    for (auto const& profile : profiles) {
      resp.profiles_run.push_back(profile.name);
      auto found = run_pass(profile, rtt_snap.get(), req.max_transfers, false);
      raw_journeys.insert(raw_journeys.end(),
                          std::make_move_iterator(found.begin()),
                          std::make_move_iterator(found.end()));
    }

    // Optional direct single-leg alternatives (leg_alternatives: direct only)
    if (req.include_leg_alternatives) {
      resp.profiles_run.push_back("leg_alt_direct");
      auto direct = run_pass(profiles[0], rtt_snap.get(), 0, false);
      for (auto& j : direct) {
        j.is_direct_alt = true;
        j.source_profile = "leg_alt";
      }
      raw_journeys.insert(raw_journeys.end(),
                          std::make_move_iterator(direct.begin()),
                          std::make_move_iterator(direct.end()));
    }

    // Static pass to surface canceled/partial trips skipped by RT-aware RAPTOR
    if (req.include_static_pass) {
      resp.profiles_run.push_back("static_pass");
      auto static_found = run_pass(profiles[0], nullptr, req.max_transfers, true);
      resp.static_pass_added = merge_static_pass_journeys(raw_journeys, static_found);
    }

    resp.raw_candidates = raw_journeys.size();
    resp.candidates = dedup_by_run_enter_exit(raw_journeys);
    resp.deduped_candidates = resp.candidates.size();

    if (req.include_leg_alternatives) {
      resp.leg_alternatives = extract_direct_leg_alternatives(resp.candidates);
      resp.leg_alt_added = resp.leg_alternatives.size();
    }

    // Opt-in Phase B: sibling backward MEAT DP with TransferOverrideTable +
    // SubMinuteDelayOverlay (0 LOC modified in motis-project/nigiri).
    bool const do_meat_dp = req.use_meat_dp.value_or(cfg_.use_meat_dp);
    resp.meat_dp_enabled = do_meat_dp;
    resp.meat_override_count = overrides_snap.size();
    if (do_meat_dp) {
      if (req.sub_min_delay_sec.has_value()) {
        std::int32_t const dsec = *req.sub_min_delay_sec;
        for (auto const& cand : resp.candidates) {
          for (auto const& leg : cand.legs) {
            if (leg.is_footpath) {
              continue;
            }
            auto const uid = meat::candidate_leg_trip_uid(leg);
            std::uint16_t const exit_idx =
                leg.stop_exit > leg.stop_enter
                    ? leg.stop_exit
                    : static_cast<std::uint16_t>(leg.stop_enter + 1);
            // Do NOT overwrite richer OpenBoards REAL or cancellation entries.
            auto const existing = overlay_snap.get_entry(
                uid, exit_idx, meat::DelayEventType::kArr);
            if (existing.has_value() &&
                (existing->openboards_real_delay_sec.has_value() ||
                 existing->is_canceled)) {
              continue;
            }
            overlay_snap.set_entry(
                meat::DelayOverlayKey{uid, exit_idx, meat::DelayEventType::kArr},
                meat::DelayOverlayEntry{
                    .delay_sec = dsec,
                    .source = meat::DelaySource::kPredicted,
                });
          }
        }
      }
      meat::CorridorEnvelope empty_corridor;
      auto const deadline_sec =
          duration_cast<seconds>(end_tp.time_since_epoch()).count() +
          static_cast<std::int64_t>(12 * 3600);
      auto const meat_stats = meat::apply_meat_dp_to_candidates(
          resp.candidates, req.to, deadline_sec, req.max_transfers,
          overrides_snap, overlay_snap, empty_corridor,
          cfg_.default_min_transfer_sec, true);
      resp.meat_dp_applied = meat_stats.applied;
      resp.meat_overrides_applied = meat_stats.overrides_applied;
      resp.meat_subminute_events_used = meat_stats.subminute_events_used;
    }

    auto const t1 = steady_clock::now();
    resp.query_ms = duration<double, std::milli>(t1 - t0).count();
    return resp;
  }

 private:
  struct TimetableHolder {
    std::optional<cista::wrapped<nigiri::timetable>> mapped;
    std::optional<nigiri::timetable> loaded;
    nigiri::timetable const& get() const {
      if (loaded.has_value()) {
        return *loaded;
      }
      if (mapped.has_value()) {
        return **mapped;
      }
      throw std::logic_error("TimetableHolder is empty");
    }
  };

  GatewayConfig cfg_;
  std::mutex reload_mu_;
  mutable std::mutex mu_;
  std::shared_ptr<TimetableHolder> tt_;
  std::shared_ptr<nigiri::rt_timetable> rtt_;
  meat::TransferOverrideTable overrides_;
  meat::SubMinuteDelayOverlay delay_overlay_;
  std::uint64_t generation_{0};
  std::int64_t rt_feed_ts_{0};
};

}  // namespace

std::unique_ptr<RoutingBackend> make_nigiri_backend(GatewayConfig const& cfg) {
  return std::make_unique<NigiriBackend>(cfg);
}

}  // namespace rtr::gateway
