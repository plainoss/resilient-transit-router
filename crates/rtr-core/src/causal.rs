use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{Result, RtrError};
use crate::time::EpochSec;

/// Minimum settle lag (seconds) before an event may enter causal calibration.
pub const SETTLE_LAG_SEC: i64 = 120;
/// Final lock window (seconds) after which an event's label is considered immutable.
pub const FINAL_LOCK_SEC: i64 = 1800;
/// Minimum forecast lead time (seconds): 20 minutes.
pub const MIN_LEAD_SEC: i64 = 20 * 60;
/// Exclusive upper bound on upstream observation weight.
pub const MAX_OBS_UPSTREAM_WEIGHT: f32 = 30.0;
/// Exclusive upper bound on RIS cancellation probability for delay-residual calibration.
pub const MAX_CANCEL_RIS_PROB: f32 = 0.5;

/// Abstract clock passed explicitly into causal witness constructors so
/// historical replay never leaks future labels via ambient `Utc::now()`.
pub trait Clock: Send + Sync {
    fn now_epoch_sec(&self) -> EpochSec;
}

/// Production clock backed by `SystemTime::now()`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_epoch_sec(&self) -> EpochSec {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
            .unwrap_or(0);
        EpochSec::new(secs)
    }
}

/// Deterministic clock for replay and unit tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedClock(EpochSec);

impl FixedClock {
    pub const fn new(now: EpochSec) -> Self {
        Self(now)
    }
}

impl Clock for FixedClock {
    fn now_epoch_sec(&self) -> EpochSec {
        self.0
    }
}

/// Witness proving an hourly calibration bucket is strictly closed
/// (`hour_epoch <= current_hour_epoch - 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BucketedAt {
    hour_epoch: i64,
}

impl BucketedAt {
    pub fn new(hour_epoch: i64, clock: &dyn Clock) -> Result<Self> {
        let cur_hour_epoch = clock.now_epoch_sec().floor_hour_epoch();
        if hour_epoch > cur_hour_epoch - 1 {
            return Err(RtrError::CausalViolation {
                gate: "BucketedAt",
                reason: format!(
                    "hour_epoch {hour_epoch} must be <= {} (cur_hour_epoch - 1)",
                    cur_hour_epoch - 1
                ),
            });
        }
        Ok(Self { hour_epoch })
    }

    pub const fn hour_epoch(self) -> i64 {
        self.hour_epoch
    }
}

/// Witness proving a calibration observation satisfies all causal anti-leakage
/// invariants relative to an explicit `&dyn Clock`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SettledAt {
    bucket: BucketedAt,
    event_ts: EpochSec,
    forecast_ts: EpochSec,
    final_locked: bool,
    obs_upstream_weight: f32,
    is_canceled_ris: f32,
}

impl SettledAt {
    /// Validates all causal invariants with minimum settle lag (`120s`).
    /// Sets `final_locked = true` when `now - event_ts >= FINAL_LOCK_SEC (1800s)`.
    pub fn new(
        hour_epoch: i64,
        event_ts: EpochSec,
        forecast_ts: EpochSec,
        obs_upstream_weight: f32,
        is_canceled_ris: f32,
        clock: &dyn Clock,
    ) -> Result<Self> {
        let bucket = BucketedAt::new(hour_epoch, clock)?;
        let now = clock.now_epoch_sec();

        let elapsed = now.checked_sub(event_ts).ok_or_else(|| RtrError::CausalViolation {
            gate: "SettledAt",
            reason: "timestamp subtraction overflow".to_string(),
        })?;
        if elapsed < SETTLE_LAG_SEC {
            return Err(RtrError::CausalViolation {
                gate: "SettledAt",
                reason: format!(
                    "settle lag {elapsed}s < minimum {SETTLE_LAG_SEC}s"
                ),
            });
        }

        let lead_sec =
            event_ts
                .checked_sub(forecast_ts)
                .ok_or_else(|| RtrError::CausalViolation {
                    gate: "SettledAt",
                    reason: "lead time subtraction overflow".to_string(),
                })?;
        if lead_sec < MIN_LEAD_SEC {
            return Err(RtrError::CausalViolation {
                gate: "SettledAt",
                reason: format!(
                    "h_lead {lead_sec}s < minimum {MIN_LEAD_SEC}s (20m)"
                ),
            });
        }

        if !obs_upstream_weight.is_finite()
            || obs_upstream_weight < 0.0
            || obs_upstream_weight >= MAX_OBS_UPSTREAM_WEIGHT
        {
            return Err(RtrError::CausalViolation {
                gate: "SettledAt",
                reason: format!(
                    "obs_upstream weight {obs_upstream_weight} must be finite in [0.0, {MAX_OBS_UPSTREAM_WEIGHT})"
                ),
            });
        }

        if !is_canceled_ris.is_finite()
            || is_canceled_ris < 0.0
            || is_canceled_ris >= MAX_CANCEL_RIS_PROB
        {
            return Err(RtrError::CausalViolation {
                gate: "SettledAt",
                reason: format!(
                    "is_canceled_ris {is_canceled_ris} must be finite in [0.0, {MAX_CANCEL_RIS_PROB})"
                ),
            });
        }

        Ok(Self {
            bucket,
            event_ts,
            forecast_ts,
            final_locked: elapsed >= FINAL_LOCK_SEC,
            obs_upstream_weight,
            is_canceled_ris,
        })
    }

    /// Strict constructor additionally requiring the full `1800s` final-lock window.
    pub fn new_final_locked(
        hour_epoch: i64,
        event_ts: EpochSec,
        forecast_ts: EpochSec,
        obs_upstream_weight: f32,
        is_canceled_ris: f32,
        clock: &dyn Clock,
    ) -> Result<Self> {
        let settled = Self::new(
            hour_epoch,
            event_ts,
            forecast_ts,
            obs_upstream_weight,
            is_canceled_ris,
            clock,
        )?;
        if !settled.final_locked {
            let elapsed = clock.now_epoch_sec().checked_sub(event_ts).unwrap_or(0);
            return Err(RtrError::CausalViolation {
                gate: "SettledAt::final_lock",
                reason: format!(
                    "elapsed {elapsed}s < final lock window {FINAL_LOCK_SEC}s"
                ),
            });
        }
        Ok(settled)
    }

    pub const fn bucket(self) -> BucketedAt {
        self.bucket
    }

    pub const fn event_ts(self) -> EpochSec {
        self.event_ts
    }

    pub const fn forecast_ts(self) -> EpochSec {
        self.forecast_ts
    }

    pub const fn is_final_locked(self) -> bool {
        self.final_locked
    }

    pub const fn obs_upstream_weight(self) -> f32 {
        self.obs_upstream_weight
    }

    pub const fn is_canceled_ris(self) -> f32 {
        self.is_canceled_ris
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn bucketed_at_rejects_current_and_future_hours() {
        // 10 * 3600 + 300 => cur_hour_epoch = 10; only <= 9 allowed
        let clock = FixedClock::new(EpochSec::new(10 * 3600 + 300));
        assert!(BucketedAt::new(9, &clock).is_ok());
        assert!(BucketedAt::new(8, &clock).is_ok());
        assert!(BucketedAt::new(10, &clock).is_err());
        assert!(BucketedAt::new(11, &clock).is_err());
    }

    #[test]
    fn settled_at_enforces_all_causal_gates() {
        let now = EpochSec::new(10 * 3600 + 2000);
        let clock = FixedClock::new(now);
        let event_locked = EpochSec::new(now.get() - 1800);
        let event_unsettled = EpochSec::new(now.get() - 119);
        let event_settled_not_final = EpochSec::new(now.get() - 500);
        let forecast_ok = EpochSec::new(event_locked.get() - 1200);
        let forecast_short = EpochSec::new(event_locked.get() - 1199);

        // Valid final-locked observation
        let s = SettledAt::new_final_locked(9, event_locked, forecast_ok, 10.0, 0.1, &clock)
            .unwrap();
        assert!(s.is_final_locked());

        // Settled (>= 120s) but not yet final-locked (< 1800s)
        let fc_mid = EpochSec::new(event_settled_not_final.get() - 1200);
        let s_mid = SettledAt::new(9, event_settled_not_final, fc_mid, 0.0, 0.0, &clock).unwrap();
        assert!(!s_mid.is_final_locked());
        assert!(SettledAt::new_final_locked(9, event_settled_not_final, fc_mid, 0.0, 0.0, &clock).is_err());

        // Reject future hour leak
        assert!(SettledAt::new(10, event_locked, forecast_ok, 1.0, 0.0, &clock).is_err());
        // Reject insufficient settle lag (< 120s)
        let fc_uns = EpochSec::new(event_unsettled.get() - 1200);
        assert!(SettledAt::new(9, event_unsettled, fc_uns, 1.0, 0.0, &clock).is_err());
        // Reject short lead time (< 20m)
        assert!(SettledAt::new(9, event_locked, forecast_short, 1.0, 0.0, &clock).is_err());
        // Reject obs_upstream weight >= 30.0 or NaN
        assert!(SettledAt::new(9, event_locked, forecast_ok, 30.0, 0.0, &clock).is_err());
        assert!(SettledAt::new(9, event_locked, forecast_ok, f32::NAN, 0.0, &clock).is_err());
        // Reject is_canceled_ris >= 0.5 or negative
        assert!(SettledAt::new(9, event_locked, forecast_ok, 1.0, 0.5, &clock).is_err());
        assert!(SettledAt::new(9, event_locked, forecast_ok, 1.0, -0.01, &clock).is_err());
    }
}
