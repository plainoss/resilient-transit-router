use serde::{Deserialize, Serialize};

use crate::error::{Result, RtrError};
use crate::ids::{ClusterId, FeedId};
use crate::time::{EpochSec, SchedEpoch};

/// Ticket class constraint shared end-to-end across `rtr-serve` and `rtr-routing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TicketMode {
    Flex,
    Regional,
    Sparpreis,
}

/// Risk preference profile matching existing `engine/src/meat.rs` semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RiskProfile {
    Balanced,
    Mean,
    P90,
}

impl RiskProfile {
    pub const fn default_theta(self) -> f32 {
        match self {
            Self::Mean => 0.0,
            Self::Balanced => 0.025,
            Self::P90 => 0.075,
        }
    }

    pub const fn default_miss_penalty_min(self) -> f32 {
        match self {
            Self::Mean => 0.0,
            Self::Balanced => 10.0,
            Self::P90 => 20.0,
        }
    }
}

/// Transfer walking pace matching existing `engine/src/meat.rs` semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WalkPace {
    Fast,
    #[default]
    Normal,
    Relaxed3,
    Relaxed5,
}

impl WalkPace {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" | "experienced" | "sprint" => Some(Self::Fast),
            "normal" | "standard" => Some(Self::Normal),
            "relaxed3" | "relaxed_3" | "relaxed+3" | "relaxed" => Some(Self::Relaxed3),
            "relaxed5" | "relaxed_5" | "relaxed+5" => Some(Self::Relaxed5),
            _ => None,
        }
    }
}

/// Minimum allowed simulated delay in minutes (`-60`).
pub const SIM_DELAY_MIN_BOUND: i32 = -60;
/// Maximum allowed simulated delay in minutes (`360`).
pub const SIM_DELAY_MAX_BOUND: i32 = 360;
/// Maximum number of `sim` entries accepted on one request.
pub const MAX_SIM_ADJUSTMENTS: usize = 64;
/// Maximum allowed `miss_penalty_min` override (`240.0`).
pub const MAX_MISS_PENALTY_MIN: f64 = 240.0;
/// Maximum allowed `deadline_min` in service-day minutes (`48h`).
pub const MAX_DEADLINE_MIN: i32 = 48 * 60;
/// Maximum allowed `limit` for `/api/route`.
pub const MAX_ROUTE_LIMIT: usize = 200;

/// Per-request stateless what-if disruption applied to a trip.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct SimAdjustment {
    pub trip_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay_min: Option<i32>,
    #[serde(default)]
    pub cancel: bool,
}

impl SimAdjustment {
    /// Parses `<trip_id>:<delay_min|cancel>` (using the last `:` so trip IDs
    /// containing colons are supported).
    pub fn parse_str(raw: &str) -> Result<Self> {
        let token = raw.trim();
        let Some((trip_part, action_part)) = token.rsplit_once(':') else {
            return Err(RtrError::InvalidQuery {
                reason: format!(
                    "invalid sim entry {token:?}: expected <trip_id>:<delay_min|cancel>"
                ),
            });
        };
        let trip_id = trip_part.trim();
        let action = action_part.trim();
        if trip_id.is_empty() || action.is_empty() {
            return Err(RtrError::InvalidQuery {
                reason: format!(
                    "invalid sim entry {token:?}: trip_id and action must be non-empty"
                ),
            });
        }
        let adj = if action.eq_ignore_ascii_case("cancel") {
            Self {
                trip_id: trip_id.to_string(),
                delay_min: None,
                cancel: true,
            }
        } else {
            let delay_min = action.parse::<i32>().map_err(|_| RtrError::InvalidQuery {
                reason: format!(
                    "invalid sim action {action:?} for trip {trip_id:?}: expected integer delay_min ({SIM_DELAY_MIN_BOUND}..={SIM_DELAY_MAX_BOUND}) or 'cancel'"
                ),
            })?;
            Self {
                trip_id: trip_id.to_string(),
                delay_min: Some(delay_min),
                cancel: false,
            }
        };
        adj.validate()?;
        Ok(adj)
    }

    pub fn validate(&self) -> Result<()> {
        if self.trip_id.trim().is_empty() {
            return Err(RtrError::InvalidQuery {
                reason: "sim trip_id must not be empty".to_string(),
            });
        }
        if !self.cancel {
            match self.delay_min {
                Some(d) if (SIM_DELAY_MIN_BOUND..=SIM_DELAY_MAX_BOUND).contains(&d) => {}
                Some(d) => {
                    return Err(RtrError::InvalidQuery {
                        reason: format!(
                            "sim delay_min for {} must be in {SIM_DELAY_MIN_BOUND}..={SIM_DELAY_MAX_BOUND}, got {d}",
                            self.trip_id
                        ),
                    });
                }
                None => {
                    return Err(RtrError::InvalidQuery {
                        reason: format!(
                            "sim entry for {} must specify delay_min or cancel=true",
                            self.trip_id
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for SimAdjustment {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum RawSim {
            Str(String),
            Obj {
                trip_id: String,
                #[serde(default)]
                delay_min: Option<i32>,
                #[serde(default)]
                cancel: bool,
            },
        }
        match RawSim::deserialize(deserializer)? {
            RawSim::Str(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            RawSim::Obj {
                trip_id,
                delay_min,
                cancel,
            } => {
                let adj = Self {
                    trip_id,
                    delay_min,
                    cancel,
                };
                adj.validate().map_err(serde::de::Error::custom)?;
                Ok(adj)
            }
        }
    }
}

/// Single shared typed routing request DTO across `rtr-serve` -> `rtr-routing`.
///
/// Departure bounds `[min_dep, max_dep]` are strictly [`SchedEpoch`] values
/// evaluated against the first transit leg's scheduled departure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryRequest {
    pub origin: ClusterId,
    pub destination: ClusterId,
    pub min_dep: SchedEpoch,
    pub max_dep: SchedEpoch,
    pub mode: TicketMode,
    pub walk_pace: WalkPace,
    pub max_transfers: u8,
    pub risk: RiskProfile,
    pub theta: f32,
    pub include_alternatives: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub miss_penalty_min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_min: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sim: Vec<SimAdjustment>,
}

impl QueryRequest {
    pub fn validate(&self) -> Result<()> {
        if self.origin == self.destination {
            return Err(RtrError::InvalidQuery {
                reason: "origin and destination clusters must differ".to_string(),
            });
        }
        if self.min_dep > self.max_dep {
            return Err(RtrError::InvalidQuery {
                reason: format!(
                    "min_dep ({}) must be <= max_dep ({})",
                    self.min_dep.get(),
                    self.max_dep.get()
                ),
            });
        }
        if !self.theta.is_finite() || self.theta < 0.0 {
            return Err(RtrError::InvalidQuery {
                reason: format!("theta must be finite and >= 0.0, got {}", self.theta),
            });
        }
        if let Some(mp) = self.miss_penalty_min
            && (!mp.is_finite() || !(0.0..=MAX_MISS_PENALTY_MIN).contains(&mp))
        {
            return Err(RtrError::InvalidQuery {
                reason: format!(
                    "miss_penalty_min must be finite and in 0.0..={MAX_MISS_PENALTY_MIN}, got {mp}"
                ),
            });
        }
        if let Some(dl) = self.deadline_min
            && !(0..=MAX_DEADLINE_MIN).contains(&dl)
        {
            return Err(RtrError::InvalidQuery {
                reason: format!("deadline_min must be in 0..={MAX_DEADLINE_MIN}, got {dl}"),
            });
        }
        if let Some(lim) = self.limit
            && !(1..=MAX_ROUTE_LIMIT).contains(&lim)
        {
            return Err(RtrError::InvalidQuery {
                reason: format!("limit must be in 1..={MAX_ROUTE_LIMIT}, got {lim}"),
            });
        }
        if self.sim.len() > MAX_SIM_ADJUSTMENTS {
            return Err(RtrError::InvalidQuery {
                reason: format!(
                    "sim accepts at most {MAX_SIM_ADJUSTMENTS} entries, got {}",
                    self.sim.len()
                ),
            });
        }
        for s in &self.sim {
            s.validate()?;
        }
        Ok(())
    }
}

/// Explicit degradation status returned by `/api/health` and `/readyz`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DegradedReason {
    #[default]
    None,
    ForecastStale,
    RtFrozen,
    ModelChecksumFailed,
    MissingFeed,
}

impl DegradedReason {
    pub const fn is_healthy(self) -> bool {
        matches!(self, Self::None)
    }
}

/// Per-feed freshness record separating HTTP fetch time from actual payload change time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedHealth {
    pub feed_id: FeedId,
    pub last_fetched_ts: EpochSec,
    pub last_entity_change_ts: EpochSec,
    pub entity_count: u64,
}

/// Anti-stale / anti-freeze health snapshot separating active delayed trips
/// (invariant to process restart time) from cumulative trips seen today.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthSnapshot {
    pub active_delayed_trips: u64,
    pub cumulative_delayed_today: u64,
    pub degraded_reason: DegradedReason,
    pub feeds: Vec<FeedHealth>,
}

impl HealthSnapshot {
    pub const fn is_ready(&self) -> bool {
        self.degraded_reason.is_healthy()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::ids::{ClusterEpoch, StopId};

    #[test]
    fn query_request_validates_bounds_and_theta() {
        let fra = ClusterId::new(ClusterEpoch(1), StopId::new("2or8").unwrap());
        let muc = ClusterId::new(ClusterEpoch(1), StopId::new("11vv").unwrap());
        let req = QueryRequest {
            origin: fra.clone(),
            destination: muc.clone(),
            min_dep: SchedEpoch::from_utc(1_000),
            max_dep: SchedEpoch::from_utc(10_800),
            mode: TicketMode::Regional,
            walk_pace: WalkPace::Relaxed3,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: RiskProfile::Balanced.default_theta(),
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        assert!(req.validate().is_ok());
        assert_eq!(WalkPace::parse_str("relaxed+3"), Some(WalkPace::Relaxed3));

        let json = serde_json::to_string(&req).unwrap();
        let roundtrip: QueryRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, req);

        // Backward compatibility: legacy JSON without the new optional fields still deserializes.
        let legacy_json = r#"{"origin":{"epoch":1,"anchor_id":"2or8"},"destination":{"epoch":1,"anchor_id":"11vv"},"min_dep":1000,"max_dep":10800,"mode":"regional","walk_pace":"relaxed3","max_transfers":2,"risk":"balanced","theta":0.025,"include_alternatives":true}"#;
        let from_legacy: QueryRequest = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(from_legacy, req);

        let mut bad_od = req.clone();
        bad_od.destination = fra;
        assert!(bad_od.validate().is_err());

        let mut bad_window = req.clone();
        bad_window.min_dep = SchedEpoch::from_utc(20_000);
        assert!(bad_window.validate().is_err());

        let mut bad_theta = req.clone();
        bad_theta.theta = f32::NAN;
        assert!(bad_theta.validate().is_err());

        let mut bad_mp = req.clone();
        bad_mp.miss_penalty_min = Some(300.0);
        assert!(bad_mp.validate().is_err());

        let mut bad_dl = req.clone();
        bad_dl.deadline_min = Some(-5);
        assert!(bad_dl.validate().is_err());

        let mut bad_limit = req;
        bad_limit.limit = Some(0);
        assert!(bad_limit.validate().is_err());

        assert_eq!(
            SimAdjustment::parse_str("trip:1:15").unwrap(),
            SimAdjustment {
                trip_id: "trip:1".to_string(),
                delay_min: Some(15),
                cancel: false,
            }
        );
        assert_eq!(
            SimAdjustment::parse_str("t_ice:cancel").unwrap(),
            SimAdjustment {
                trip_id: "t_ice".to_string(),
                delay_min: None,
                cancel: true,
            }
        );
        assert!(SimAdjustment::parse_str("no_colon").is_err());
        assert!(SimAdjustment::parse_str("t:999").is_err());
    }

    #[test]
    fn health_snapshot_separates_active_vs_cumulative_and_readiness() {
        let snap = HealthSnapshot {
            active_delayed_trips: 42,
            cumulative_delayed_today: 512,
            degraded_reason: DegradedReason::RtFrozen,
            feeds: vec![FeedHealth {
                feed_id: FeedId::new("delfi_rt").unwrap(),
                last_fetched_ts: EpochSec::new(2_000),
                last_entity_change_ts: EpochSec::new(1_000),
                entity_count: 15_000,
            }],
        };
        assert!(!snap.is_ready());
        assert_ne!(snap.active_delayed_trips, snap.cumulative_delayed_today);

        let ok = HealthSnapshot {
            degraded_reason: DegradedReason::None,
            ..snap
        };
        assert!(ok.is_ready());
    }
}
