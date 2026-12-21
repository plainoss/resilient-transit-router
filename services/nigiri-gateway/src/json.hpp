#pragma once

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "types.hpp"

namespace rtr::gateway::json {

inline std::string escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20U) {
          std::ostringstream oss;
          oss << "\\u" << std::hex << std::setfill('0') << std::setw(4)
              << static_cast<unsigned>(c);
          out += oss.str();
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

inline std::string quote(std::string_view s) {
  return "\"" + escape(s) + "\"";
}

inline std::string opt_str(std::optional<std::string> const& v) {
  return v.has_value() ? quote(*v) : "null";
}

inline std::string opt_i32(std::optional<std::int32_t> const& v) {
  return v.has_value() ? std::to_string(*v) : "null";
}

inline std::string opt_f64(std::optional<double> const& v) {
  if (!v.has_value() || !std::isfinite(*v)) {
    return "null";
  }
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(3) << *v;
  return oss.str();
}

inline std::string serialize_str_array(std::vector<std::string> const& items) {
  std::string out = "[";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    out += quote(items[i]);
  }
  out.push_back(']');
  return out;
}

inline std::string serialize_leg(CandidateLeg const& l) {
  std::ostringstream o;
  o << "{"
    << "\"operator_uid\":" << quote(l.operator_uid) << ","
    << "\"journey_uid\":" << quote(l.journey_uid) << ","
    << "\"rtrp_match_status\":" << quote(l.rtrp_match_status) << ","
    << "\"route_short\":" << quote(l.route_short) << ","
    << "\"train_cat\":" << quote(l.train_cat) << ","
    << "\"is_long_distance\":" << (l.is_long_distance ? "true" : "false") << ","
    << "\"is_footpath\":" << (l.is_footpath ? "true" : "false") << ","
    << "\"is_canceled\":" << (l.is_canceled ? "true" : "false") << ","
    << "\"is_partial_cancel\":" << (l.is_partial_cancel ? "true" : "false") << ","
    << "\"from_static_pass\":" << (l.from_static_pass ? "true" : "false") << ","
    << "\"from_id\":" << quote(l.from_id) << ","
    << "\"from_name\":" << quote(l.from_name) << ","
    << "\"to_id\":" << quote(l.to_id) << ","
    << "\"to_name\":" << quote(l.to_name) << ","
    << "\"stop_enter\":" << l.stop_enter << ","
    << "\"stop_exit\":" << l.stop_exit << ","
    << "\"dep_track\":" << opt_str(l.dep_track) << ","
    << "\"arr_track\":" << opt_str(l.arr_track) << ","
    << "\"sched_dep_epoch_sec\":" << l.sched_dep_epoch_sec << ","
    << "\"sched_arr_epoch_sec\":" << l.sched_arr_epoch_sec << ","
    << "\"rt_dep_epoch_sec\":" << l.rt_dep_epoch_sec << ","
    << "\"rt_arr_epoch_sec\":" << l.rt_arr_epoch_sec << ","
    << "\"dep_min\":" << l.dep_min << ","
    << "\"arr_min\":" << l.arr_min << ","
    << "\"live_dep_delay_min\":" << opt_i32(l.live_dep_delay_min) << ","
    << "\"live_arr_delay_min\":" << opt_i32(l.live_arr_delay_min) << ","
    << "\"sub_min_dep_delay_sec\":" << opt_i32(l.sub_min_dep_delay_sec) << ","
    << "\"sub_min_arr_delay_sec\":" << opt_i32(l.sub_min_arr_delay_sec)
    << "}";
  return o.str();
}

inline std::string serialize_journey(CandidateJourney const& j) {
  std::ostringstream o;
  o << "{"
    << "\"id\":" << quote(j.id) << ","
    << "\"source_profile\":" << quote(j.source_profile) << ","
    << "\"from_static_pass\":" << (j.from_static_pass ? "true" : "false") << ","
    << "\"is_direct_alt\":" << (j.is_direct_alt ? "true" : "false") << ","
    << "\"has_canceled_leg\":" << (j.has_canceled_leg ? "true" : "false") << ","
    << "\"transfers\":" << static_cast<unsigned>(j.transfers) << ","
    << "\"dep_epoch_sec\":" << j.dep_epoch_sec << ","
    << "\"arr_epoch_sec\":" << j.arr_epoch_sec << ","
    << "\"dep_min\":" << j.dep_min << ","
    << "\"arr_min\":" << j.arr_min << ","
    << "\"duration_min\":" << j.duration_min << ","
    << "\"matched_profiles\":" << serialize_str_array(j.matched_profiles) << ","
    << "\"meat_expected_arr_epoch_sec\":"
    << opt_f64(j.meat_expected_arr_epoch_sec) << ","
    << "\"meat_p_catch_min\":" << opt_f64(j.meat_p_catch_min) << ","
    << "\"meat_slack_sec\":" << opt_f64(j.meat_slack_sec) << ","
    << "\"meat_override_applied\":"
    << (j.meat_override_applied ? "true" : "false") << ","
    << "\"meat_subminute_applied\":"
    << (j.meat_subminute_applied ? "true" : "false") << ","
    << "\"legs\":[";
  for (std::size_t i = 0; i < j.legs.size(); ++i) {
    if (i > 0) {
      o << ",";
    }
    o << serialize_leg(j.legs[i]);
  }
  o << "]}";
  return o.str();
}

inline std::string serialize_route_response(RouteResponse const& r) {
  std::ostringstream o;
  o << std::fixed << std::setprecision(3);
  o << "{"
    << "\"ok\":" << (r.ok ? "true" : "false") << ","
    << "\"error\":" << quote(r.error) << ","
    << "\"backend\":" << quote(r.backend) << ","
    << "\"from\":" << quote(r.from) << ","
    << "\"to\":" << quote(r.to) << ","
    << "\"query_ms\":" << r.query_ms << ","
    << "\"raw_candidates\":" << r.raw_candidates << ","
    << "\"deduped_candidates\":" << r.deduped_candidates << ","
    << "\"static_pass_added\":" << r.static_pass_added << ","
    << "\"leg_alt_added\":" << r.leg_alt_added << ","
    << "\"meat_dp_enabled\":" << (r.meat_dp_enabled ? "true" : "false") << ","
    << "\"meat_dp_applied\":" << (r.meat_dp_applied ? "true" : "false") << ","
    << "\"meat_override_count\":" << r.meat_override_count << ","
    << "\"meat_overrides_applied\":" << r.meat_overrides_applied << ","
    << "\"meat_subminute_events_used\":" << r.meat_subminute_events_used << ","
    << "\"profiles_run\":" << serialize_str_array(r.profiles_run) << ","
    << "\"candidates\":[";
  for (std::size_t i = 0; i < r.candidates.size(); ++i) {
    if (i > 0) {
      o << ",";
    }
    o << serialize_journey(r.candidates[i]);
  }
  o << "],\"leg_alternatives\":[";
  for (std::size_t i = 0; i < r.leg_alternatives.size(); ++i) {
    if (i > 0) {
      o << ",";
    }
    o << serialize_leg(r.leg_alternatives[i]);
  }
  o << "]}";
  return o.str();
}

inline std::string serialize_reload_result(ReloadResult const& r) {
  std::ostringstream o;
  o << "{"
    << "\"ok\":" << (r.ok ? "true" : "false") << ","
    << "\"message\":" << quote(r.message) << ","
    << "\"timetable_generation\":" << r.timetable_generation << ","
    << "\"rt_feed_timestamp\":" << r.rt_feed_timestamp
    << "}";
  return o.str();
}

// Lightweight top-level JSON field extractors for flat /route and /reload bodies.
inline std::optional<std::string> extract_string(std::string_view body,
                                                 std::string_view key) {
  auto const needle = "\"" + std::string(key) + "\"";
  auto pos = body.find(needle);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  pos = body.find(':', pos + needle.size());
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  ++pos;
  while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' ||
                               body[pos] == '\r' || body[pos] == '\n')) {
    ++pos;
  }
  if (pos >= body.size() || body[pos] != '"') {
    return std::nullopt;
  }
  ++pos;
  std::string out;
  while (pos < body.size() && body[pos] != '"') {
    if (body[pos] == '\\' && pos + 1 < body.size()) {
      ++pos;
      switch (body[pos]) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        default:
          out.push_back(body[pos]);
          break;
      }
    } else {
      out.push_back(body[pos]);
    }
    ++pos;
  }
  return out;
}

inline std::optional<std::int64_t> extract_i64(std::string_view body,
                                               std::string_view key) {
  auto const needle = "\"" + std::string(key) + "\"";
  auto pos = body.find(needle);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  pos = body.find(':', pos + needle.size());
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  ++pos;
  while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' ||
                               body[pos] == '\r' || body[pos] == '\n')) {
    ++pos;
  }
  if (pos >= body.size()) {
    return std::nullopt;
  }
  std::size_t end = pos;
  if (body[end] == '-') {
    ++end;
  }
  while (end < body.size() && body[end] >= '0' && body[end] <= '9') {
    ++end;
  }
  if (end == pos || (end == pos + 1 && body[pos] == '-')) {
    return std::nullopt;
  }
  try {
    return std::stoll(std::string(body.substr(pos, end - pos)));
  } catch (...) {
    return std::nullopt;
  }
}

inline std::optional<bool> extract_bool(std::string_view body,
                                        std::string_view key) {
  auto const needle = "\"" + std::string(key) + "\"";
  auto pos = body.find(needle);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  pos = body.find(':', pos + needle.size());
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  ++pos;
  while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' ||
                               body[pos] == '\r' || body[pos] == '\n')) {
    ++pos;
  }
  if (body.substr(pos, 4) == "true") {
    return true;
  }
  if (body.substr(pos, 5) == "false") {
    return false;
  }
  return std::nullopt;
}

inline std::optional<double> extract_f64(std::string_view body,
                                         std::string_view key) {
  auto const needle = "\"" + std::string(key) + "\"";
  auto pos = body.find(needle);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  pos = body.find(':', pos + needle.size());
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  ++pos;
  while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' ||
                               body[pos] == '\r' || body[pos] == '\n')) {
    ++pos;
  }
  if (pos >= body.size()) {
    return std::nullopt;
  }
  std::size_t end = pos;
  while (end < body.size() &&
         ((body[end] >= '0' && body[end] <= '9') || body[end] == '-' ||
          body[end] == '+' || body[end] == '.' || body[end] == 'e' ||
          body[end] == 'E')) {
    ++end;
  }
  if (end == pos) {
    return std::nullopt;
  }
  try {
    return std::stod(std::string(body.substr(pos, end - pos)));
  } catch (...) {
    return std::nullopt;
  }
}

}  // namespace rtr::gateway::json
