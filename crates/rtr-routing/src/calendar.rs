//! German holiday and school-break calendar loader preserving the exact
//! semantics of `calendar_ferien_de.json` and `rt_inference_daemon.py`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Result, RoutingError};

#[derive(Debug, Clone, Deserialize)]
struct RawHolidayCalendar {
    #[serde(default)]
    version: String,
    #[serde(default)]
    state_pop_share: HashMap<String, f64>,
    #[serde(default)]
    national_holidays: Vec<String>,
    #[serde(default)]
    state_holidays: HashMap<String, Vec<String>>,
    #[serde(default)]
    bridge_days: Vec<String>,
    #[serde(default)]
    ferien_ranges: HashMap<String, Vec<[String; 2]>>,
}

/// Causal calendar feature tuple for a local timestamp and German Bundesland.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalendarFeatures {
    pub dow_sin: f64,
    pub dow_cos: f64,
    pub is_friday_pm: bool,
    pub is_sunday_pm: bool,
    pub is_public_holiday: bool,
    pub is_bridge_day: bool,
    pub is_ferien_local: bool,
    pub ferien_pop_share: f64,
}

/// Loaded `calendar_ferien_de.json` tables.
#[derive(Debug, Clone, Default)]
pub struct HolidayCalendar {
    pub version: String,
    pub state_pop_share: HashMap<String, f64>,
    pub national_holidays: HashSet<String>,
    pub state_holidays: HashMap<String, HashSet<String>>,
    pub bridge_days: HashSet<String>,
    pub ferien_ranges: HashMap<String, Vec<(String, String)>>,
}

impl HolidayCalendar {
    pub fn from_json_str(json: &str) -> Result<Self> {
        let raw: RawHolidayCalendar =
            serde_json::from_str(json).map_err(|e| RoutingError::Calendar(e.to_string()))?;
        let state_holidays = raw
            .state_holidays
            .into_iter()
            .map(|(date, states)| (date, states.into_iter().collect()))
            .collect();
        let ferien_ranges = raw
            .ferien_ranges
            .into_iter()
            .map(|(state, rngs)| (state, rngs.into_iter().map(|[a, b]| (a, b)).collect()))
            .collect();
        Ok(Self {
            version: raw.version,
            state_pop_share: raw.state_pop_share,
            national_holidays: raw.national_holidays.into_iter().collect(),
            state_holidays,
            bridge_days: raw.bridge_days.into_iter().collect(),
            ferien_ranges,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).map_err(|e| RoutingError::Calendar(e.to_string()))?;
        Self::from_json_str(&text)
    }

    /// Computes calendar features matching `pipeline/rt_inference_daemon.py::calendar_features_for_local_dt`.
    ///
    /// `iso_date` must be `"YYYY-MM-DD"`, `iso_weekday` in `1..=7` (Mon=1..Sun=7),
    /// and `local_hour` in `0..=23`.
    pub fn features_for(
        &self,
        iso_date: &str,
        iso_weekday: u8,
        local_hour: u8,
        state_code: Option<&str>,
    ) -> CalendarFeatures {
        let dow = iso_weekday.clamp(1, 7) as f64;
        let ang = 2.0 * std::f64::consts::PI * ((dow - 1.0) / 7.0);
        let is_friday_pm = iso_weekday == 5 && (13..=20).contains(&local_hour);
        let is_sunday_pm = iso_weekday == 7 && (15..=22).contains(&local_hour);
        let is_nat = self.national_holidays.contains(iso_date);
        let is_state_hol = state_code.is_some_and(|sc| {
            self.state_holidays
                .get(iso_date)
                .is_some_and(|set| set.contains(sc))
        });
        let is_public_holiday = is_nat || is_state_hol;
        let is_bridge_day = self.bridge_days.contains(iso_date);

        let mut is_ferien_local = false;
        let mut pop_sum = 0.0f64;
        for (sc, rngs) in &self.ferien_ranges {
            let in_range = rngs
                .iter()
                .any(|(a, b)| a.as_str() <= iso_date && iso_date <= b.as_str());
            if in_range {
                pop_sum += self.state_pop_share.get(sc).copied().unwrap_or(0.0);
                if state_code == Some(sc.as_str()) {
                    is_ferien_local = true;
                }
            }
        }
        CalendarFeatures {
            dow_sin: ang.sin(),
            dow_cos: ang.cos(),
            is_friday_pm,
            is_sunday_pm,
            is_public_holiday,
            is_bridge_day,
            is_ferien_local,
            ferien_pop_share: pop_sum.clamp(0.0, 1.0),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn holiday_calendar_matches_de_semantics() {
        let json = r#"{
            "version": "1.0",
            "state_pop_share": {"DE-BY": 0.159, "DE-BW": 0.133},
            "national_holidays": ["2026-12-25"],
            "state_holidays": {"2026-11-01": ["DE-BY", "DE-BW"]},
            "bridge_days": ["2026-12-24"],
            "ferien_ranges": {
                "DE-BY": [["2026-08-03", "2026-09-14"]],
                "DE-BW": [["2026-07-30", "2026-09-12"]]
            }
        }"#;
        let cal = HolidayCalendar::from_json_str(json).unwrap();
        let f_aug = cal.features_for("2026-08-07", 5, 16, Some("DE-BY"));
        assert!(f_aug.is_friday_pm);
        assert!(!f_aug.is_sunday_pm);
        assert!(f_aug.is_ferien_local);
        assert!((f_aug.ferien_pop_share - 0.292).abs() < 1e-9);

        let f_hol = cal.features_for("2026-11-01", 7, 18, Some("DE-BE"));
        assert!(f_hol.is_sunday_pm);
        assert!(!f_hol.is_public_holiday);
        let f_by = cal.features_for("2026-11-01", 7, 18, Some("DE-BY"));
        assert!(f_by.is_public_holiday);

        let f_br = cal.features_for("2026-12-24", 4, 10, Some("DE-BY"));
        assert!(f_br.is_bridge_day);
    }
}
