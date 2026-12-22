//! Timezone-aware GTFS timestamp resolution using `chrono-tz`.
//!
//! # DST invariant
//!
//! GTFS `stop_times.txt` times `>= 24:00:00` are anchored to **service-day
//! local noon minus 12 hours** (per GTFS spec). On a 23-hour spring-forward
//! day or a 25-hour fall-back day this produces the exact UTC [`SchedEpoch`]
//! without ever hardcoding `Europe/Berlin` or assuming 24-hour days.

use chrono::{LocalResult, NaiveDate, NaiveTime, TimeZone};
use chrono_tz::Tz;
use rtr_core::{SchedEpoch, TzId};

use crate::error::IngestError;

/// Parses a validated [`TzId`] into a `chrono_tz::Tz`.
pub fn parse_tz(tz_id: &TzId) -> Result<Tz, IngestError> {
    tz_id
        .as_str()
        .parse::<Tz>()
        .map_err(|_| IngestError::InvalidTimezone {
            tz: tz_id.as_str().to_string(),
            reason: "unknown IANA timezone".to_string(),
        })
}

/// Parses a GTFS `YYYYMMDD` date string without panicking.
pub fn parse_yyyymmdd(raw: &str) -> Option<NaiveDate> {
    let s = raw.trim();
    if s.len() != 8 || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let y = s.get(0..4)?.parse::<i32>().ok()?;
    let m = s.get(4..6)?.parse::<u32>().ok()?;
    let d = s.get(6..8)?.parse::<u32>().ok()?;
    NaiveDate::from_ymd_opt(y, m, d)
}

/// Parses a GTFS time `H:MM:SS` or `HH:MM:SS` (hours may be `>= 24`) into
/// seconds since the local noon-minus-12h anchor.
///
/// Rejects empty strings, negative hours, minutes/seconds `>= 60`, and
/// absurd hours `> 120` (guards against malformed input overflow).
pub fn parse_gtfs_time_sec(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut parts = s.split(':');
    let hh_str = parts.next()?;
    let mm_str = parts.next()?;
    let ss_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if !hh_str.bytes().all(|b| b.is_ascii_digit())
        || hh_str.is_empty()
        || !mm_str.bytes().all(|b| b.is_ascii_digit())
        || mm_str.len() != 2
        || !ss_str.bytes().all(|b| b.is_ascii_digit())
        || ss_str.len() != 2
    {
        return None;
    }
    let hh = hh_str.parse::<i64>().ok()?;
    let mm = mm_str.parse::<i64>().ok()?;
    let ss = ss_str.parse::<i64>().ok()?;
    if hh > 120 || mm >= 60 || ss >= 60 {
        return None;
    }
    Some(hh * 3600 + mm * 60 + ss)
}

/// Computes the GTFS service-day anchor in UTC: **local noon minus 12 hours**.
///
/// If local noon itself were ever ambiguous or nonexistent (does not happen in
/// standard IANA zones), picks the earliest valid instant for deterministic
/// behavior.
pub fn service_day_anchor_utc(date: NaiveDate, tz: Tz) -> Option<i64> {
    let noon = NaiveTime::from_hms_opt(12, 0, 0)?;
    let naive = date.and_time(noon);
    let local_noon = match tz.from_local_datetime(&naive) {
        LocalResult::Single(dt) => dt,
        LocalResult::Ambiguous(early, _) => early,
        LocalResult::None => return None,
    };
    local_noon.timestamp().checked_sub(12 * 3600)
}

/// Resolves a pre-parsed GTFS time offset (seconds since local noon minus 12h)
/// on `service_date` in timezone `tz` into an absolute UTC [`SchedEpoch`].
pub fn resolve_gtfs_offset(date: NaiveDate, tz: Tz, offset_sec: i64) -> Option<SchedEpoch> {
    let anchor = service_day_anchor_utc(date, tz)?;
    anchor.checked_add(offset_sec).map(SchedEpoch::from_utc)
}

/// Resolves a GTFS time string (`HH:MM:SS`, including `>= 24:00:00`) on
/// `service_date` in timezone `tz` into an absolute UTC [`SchedEpoch`].
pub fn resolve_gtfs_timestamp(date: NaiveDate, tz: Tz, gtfs_time: &str) -> Option<SchedEpoch> {
    let offset_sec = parse_gtfs_time_sec(gtfs_time)?;
    resolve_gtfs_offset(date, tz, offset_sec)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn gtfs_time_parser_rejects_malformed() {
        assert_eq!(parse_gtfs_time_sec("03:30:00"), Some(3 * 3600 + 30 * 60));
        assert_eq!(parse_gtfs_time_sec("24:30:00"), Some(24 * 3600 + 30 * 60));
        assert_eq!(parse_gtfs_time_sec("9:05:00"), Some(9 * 3600 + 5 * 60));
        assert!(parse_gtfs_time_sec("").is_none());
        assert!(parse_gtfs_time_sec("12:60:00").is_none());
        assert!(parse_gtfs_time_sec("12:00:60").is_none());
        assert!(parse_gtfs_time_sec("-1:00:00").is_none());
        assert!(parse_gtfs_time_sec("12:00").is_none());
        assert!(parse_gtfs_time_sec("12:00:00:00").is_none());
        assert!(parse_gtfs_time_sec("ab:cd:ef").is_none());
        assert!(parse_gtfs_time_sec("999:00:00").is_none());
    }

    #[test]
    fn dst_transitions_match_synthetic_fixture() {
        let fixture = include_str!("../../../fixtures/synthetic/dst_transitions.csv");
        let mut checked = 0usize;
        for (idx, line) in fixture.lines().enumerate() {
            if idx == 0 || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            let case_id = *cols.first().unwrap();
            let tz_str = *cols.get(1).unwrap();
            let date_str = *cols.get(2).unwrap();
            let gtfs_time = *cols.get(4).unwrap();
            let expected_iso = *cols.get(5).unwrap();

            let tz_id = TzId::new(tz_str).unwrap();
            let tz = parse_tz(&tz_id).unwrap();
            let date = NaiveDate::parse_from_str(date_str, "%Y-%m-%d").unwrap();
            let resolved = resolve_gtfs_timestamp(date, tz, gtfs_time).unwrap();
            let expected_dt = chrono::DateTime::parse_from_rfc3339(expected_iso).unwrap();
            assert_eq!(
                resolved.get(),
                expected_dt.timestamp(),
                "DST mismatch for case {case_id}"
            );
            checked += 1;
        }
        assert_eq!(checked, 4);
    }
}
