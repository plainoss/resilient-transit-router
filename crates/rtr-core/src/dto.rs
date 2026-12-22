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
        };
        assert!(req.validate().is_ok());
        assert_eq!(WalkPace::parse_str("relaxed+3"), Some(WalkPace::Relaxed3));

        let json = serde_json::to_string(&req).unwrap();
        let roundtrip: QueryRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, req);

        let mut bad_od = req.clone();
        bad_od.destination = fra;
        assert!(bad_od.validate().is_err());

        let mut bad_window = req.clone();
        bad_window.min_dep = SchedEpoch::from_utc(20_000);
        assert!(bad_window.validate().is_err());

        let mut bad_theta = req;
        bad_theta.theta = f32::NAN;
        assert!(bad_theta.validate().is_err());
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
