#pragma once

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>

namespace rtr::gateway {

// Computes the weekday index (0=Sunday .. 6=Saturday) for a civil date
// using Howard Hinnant's branchless algorithm.
constexpr int civil_weekday_sun0(std::int64_t z_days_since_epoch) {
  auto const w = (z_days_since_epoch + 4) % 7;
  return static_cast<int>(w < 0 ? w + 7 : w);
}

constexpr std::int64_t days_from_civil(int y, unsigned m, unsigned d) {
  y -= m <= 2;
  std::int64_t const era = (y >= 0 ? y : y - 399) / 400;
  unsigned const yoe = static_cast<unsigned>(y - era * 400);
  unsigned const doy =
      (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  unsigned const doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + static_cast<std::int64_t>(doe) - 719468;
}

struct CivilDate {
  int year{1970};
  unsigned month{1};
  unsigned day{1};
};

constexpr CivilDate civil_from_days(std::int64_t z) {
  z += 719468;
  std::int64_t const era = (z >= 0 ? z : z - 146096) / 146097;
  unsigned const doe = static_cast<unsigned>(z - era * 146097);
  unsigned const yoe =
      (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  int y = static_cast<int>(yoe) + static_cast<int>(era) * 400;
  unsigned const doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  unsigned const mp = (5 * doy + 2) / 153;
  unsigned const d = doy - (153 * mp + 2) / 5 + 1;
  unsigned const m = mp + (mp < 10 ? 3 : -9);
  y += (m <= 2);
  return CivilDate{y, m, d};
}

constexpr std::int64_t last_sunday_of_month_days(int year, unsigned month) {
  // Last day of month: March and October both have 31 days.
  auto const last_day = days_from_civil(year, month, 31);
  auto const wd = civil_weekday_sun0(last_day);
  return last_day - wd;
}

// EU DST rule for Europe/Berlin:
//   CET  = UTC+1 (+3600s)
//   CEST = UTC+2 (+7200s) from last Sunday of March 01:00 UTC
//                         to last Sunday of October 01:00 UTC.
constexpr std::int32_t berlin_utc_offset_sec(std::int64_t utc_epoch_sec) {
  std::int64_t const days =
      utc_epoch_sec >= 0 ? (utc_epoch_sec / 86400)
                         : ((utc_epoch_sec - 86399) / 86400);
  auto const cd = civil_from_days(days);
  std::int64_t const dst_start =
      last_sunday_of_month_days(cd.year, 3) * 86400LL + 3600LL;
  std::int64_t const dst_end =
      last_sunday_of_month_days(cd.year, 10) * 86400LL + 3600LL;
  return (utc_epoch_sec >= dst_start && utc_epoch_sec < dst_end) ? 7200 : 3600;
}

// Converts local Europe/Berlin date midnight (YYYY-MM-DD 00:00 local) to UTC
// epoch seconds, honoring explicit tz_offset_min when supplied.
inline std::int64_t berlin_date_midnight_utc_sec(
    int year, unsigned month, unsigned day,
    std::optional<std::int32_t> tz_offset_min = std::nullopt) {
  std::int64_t const utc_midnight = days_from_civil(year, month, day) * 86400LL;
  if (tz_offset_min.has_value()) {
    return utc_midnight - static_cast<std::int64_t>(*tz_offset_min) * 60LL;
  }
  // Probe offset at local midnight (~utc_midnight - 3600).
  std::int32_t off = berlin_utc_offset_sec(utc_midnight - 3600LL);
  return utc_midnight - static_cast<std::int64_t>(off);
}

// Returns UTC epoch seconds of Europe/Berlin local 00:00 for the day containing
// `utc_epoch_sec`.
inline std::int64_t berlin_day_midnight_epoch_sec(
    std::int64_t utc_epoch_sec,
    std::optional<std::int32_t> tz_offset_min = std::nullopt) {
  std::int64_t const off =
      tz_offset_min.has_value()
          ? static_cast<std::int64_t>(*tz_offset_min) * 60LL
          : static_cast<std::int64_t>(berlin_utc_offset_sec(utc_epoch_sec));
  std::int64_t const local_sec = utc_epoch_sec + off;
  std::int64_t const local_days =
      local_sec >= 0 ? (local_sec / 86400LL) : ((local_sec - 86399LL) / 86400LL);
  auto const cd = civil_from_days(local_days);
  return berlin_date_midnight_utc_sec(cd.year, cd.month, cd.day, tz_offset_min);
}

inline std::string format_service_date_berlin(
    std::int64_t utc_epoch_sec,
    std::optional<std::int32_t> tz_offset_min = std::nullopt) {
  std::int64_t const off =
      tz_offset_min.has_value()
          ? static_cast<std::int64_t>(*tz_offset_min) * 60LL
          : static_cast<std::int64_t>(berlin_utc_offset_sec(utc_epoch_sec));
  std::int64_t const local_sec = utc_epoch_sec + off;
  std::int64_t const local_days =
      local_sec >= 0 ? (local_sec / 86400LL) : ((local_sec - 86399LL) / 86400LL);
  auto const cd = civil_from_days(local_days);
  std::ostringstream oss;
  oss << std::setfill('0') << std::setw(4) << cd.year << '-' << std::setw(2)
      << cd.month << '-' << std::setw(2) << cd.day;
  return oss.str();
}

}  // namespace rtr::gateway
