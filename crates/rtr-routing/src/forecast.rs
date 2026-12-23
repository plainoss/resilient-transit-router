//! Typed forecast source boundary.
//!
//! All delay quantiles, cancellation probabilities, Hurdle-MoLN parameters,
//! and Student-`t` copula factor loadings enter `rtr-routing` strictly through
//! [`ForecastSource`]. Fabricated fallback quantile offsets are intentionally
//! absent: missing or stale forecasts surface explicitly as
//! [`ForecastAvailability::Missing`] or [`ForecastAvailability::Degraded`].

use std::collections::HashMap;

use rtr_core::{DegradedReason, EpochSec, FactorVec, JourneyUidV2, StudentNu};
use serde::{Deserialize, Serialize};

/// Canonical 15-bin discrete delay PMF boundaries (minutes), aligned with
/// `engine/src/delay_model.rs`.
pub const NUM_DELAY_BINS: usize = 15;
pub const DELAY_BIN_UPPER_MIN: [f64; NUM_DELAY_BINS] = [
    0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0,
];
pub const DELAY_BIN_BOUNDS_MIN: [(f64, f64); NUM_DELAY_BINS] = [
    (0.0, 0.5),
    (0.5, 1.5),
    (1.5, 2.5),
    (2.5, 3.5),
    (3.5, 5.0),
    (5.0, 7.0),
    (7.0, 10.0),
    (10.0, 15.0),
    (15.0, 20.0),
    (20.0, 30.0),
    (30.0, 45.0),
    (45.0, 60.0),
    (60.0, 90.0),
    (90.0, 120.0),
    (120.0, 180.0),
];

/// Maximum forecast snapshot age (seconds) before routing marks it stale.
pub const MAX_FORECAST_AGE_SEC: i64 = 900;

/// Maximum Hurdle-MoLN early-recovery margin (seconds) accounted for in the
/// provably admissible backward corridor bound (`-15 min`).
pub const MOLN_MAX_RECOVERY_SEC: i64 = 15 * 60;

/// Availability status of a [`ForecastSource`] snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", content = "reason", rename_all = "snake_case")]
pub enum ForecastAvailability {
    Available,
    Missing,
    Degraded(DegradedReason),
}

impl ForecastAvailability {
    pub const fn is_available(self) -> bool {
        matches!(self, Self::Available)
    }
}

/// Snapshot metadata attached to a [`ForecastSource`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForecastSnapshotMeta {
    pub availability: ForecastAvailability,
    pub generated_at: Option<EpochSec>,
    pub bundle_sha256: Option<String>,
    pub copula_nu: StudentNu,
}

impl ForecastSnapshotMeta {
    pub fn missing() -> Self {
        Self {
            availability: ForecastAvailability::Missing,
            generated_at: None,
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        }
    }

    pub fn degraded(reason: DegradedReason) -> Self {
        Self {
            availability: ForecastAvailability::Degraded(reason),
            generated_at: None,
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        }
    }

    /// Checks snapshot freshness relative to `wall_clock_now` (explicitly
    /// passed so routing never reads ambient clock state inside queries).
    pub fn effective_availability(&self, wall_clock_now: EpochSec) -> ForecastAvailability {
        match self.availability {
            ForecastAvailability::Available => match self.generated_at {
                Some(ts) => match wall_clock_now.checked_sub(ts) {
                    Some(age) if (0..=MAX_FORECAST_AGE_SEC).contains(&age) => {
                        ForecastAvailability::Available
                    }
                    _ => ForecastAvailability::Degraded(DegradedReason::ForecastStale),
                },
                None => ForecastAvailability::Available,
            },
            other => other,
        }
    }
}

/// Continuous shifted Hurdle-MoLN parameters (minutes) matching `.rtrm` v2.
///
/// The shift is clamped to `[-15.0, 0.0]` minutes (early-train recovery bound).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MolnParams {
    /// Probability mass on the zero/early hurdle (arrival delay <= 0).
    pub p_zero: f64,
    /// Log-normal location parameter in minutes.
    pub mu: f64,
    /// Log-normal scale parameter (> 0) in minutes.
    pub sigma: f64,
    /// Optional shift in minutes (e.g. `-15.0` for early recovery headroom).
    pub shift_min: f64,
}

impl MolnParams {
    /// Quantile inversion `F^{-1}(u_cond)` in minutes (clamped >= `shift_min`).
    pub fn sample_from_u_cond(&self, u_cond: f64, physical_wait_lb_min: f64) -> f64 {
        let u = u_cond.clamp(0.0, 1.0 - 1e-12);
        let p0 = self.p_zero.clamp(0.0, 1.0 - 1e-9);
        let shift = self.shift_min.clamp(-15.0, 0.0);
        let raw = if u <= p0 {
            shift.max(physical_wait_lb_min.min(0.0))
        } else {
            let tail_u = ((u - p0) / (1.0 - p0)).clamp(1e-9, 1.0 - 1e-9);
            let z = crate::copula::norm_inv_cdf(tail_u).clamp(-4.0, 4.0);
            let sig = self.sigma.max(1e-4);
            (self.mu + sig * z).exp() + shift
        };
        raw.max(physical_wait_lb_min).max(-15.0)
    }
}

/// Forecast record for a single `(journey_uid, stop_seq)` arrival or departure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StopEventForecast {
    /// Cancellation probability in `[0, 1]`.
    pub p_cancel: f64,
    /// Probability of delay > 5 minutes in `[0, 1]`.
    pub p_gt5: f64,
    /// Probability of delay > 15 minutes in `[0, 1]`.
    pub p_gt15: f64,
    /// Expected arrival delay (minutes) given survival.
    pub expected_delay_min: f64,
    /// Predicted delay quantiles (minutes) provided directly by the ML model.
    pub p50_delay_min: f64,
    pub p80_delay_min: f64,
    pub p90_delay_min: f64,
    pub p95_delay_min: f64,
    pub cvar90_delay_min: f64,
    /// Discretized 15-bin delay PMF (sums to ~1.0 when present).
    pub pmf15: [f32; NUM_DELAY_BINS],
    /// Optional continuous Hurdle-MoLN head parameters.
    pub moln: Option<MolnParams>,
    /// Student-`t` copula factor loadings (strictly distinct from `LevelTag`).
    pub factor_vec: FactorVec,
    /// Idiosyncratic residual std dev (`sqrt(max(0, 1 - ||factor_vec||^2))`).
    pub idio_sd: f32,
}

impl StopEventForecast {
    /// Conservative risk upper bound (seconds) used inside stochastic-safe
    /// RAPTOR Pareto dominance so slower-but-safer direct services are retained.
    pub fn risk_upper_bound_score(&self) -> i64 {
        // Combine expected delay, tail delay (p95), and cancellation risk penalty
        // into an integer score where lower is strictly safer.
        let tail_ms = (self.p95_delay_min.max(0.0) * 60.0)
            + (self.p_gt15.clamp(0.0, 1.0) * 600.0)
            + (self.p_cancel.clamp(0.0, 1.0) * 3600.0);
        if tail_ms.is_finite() {
            tail_ms.round() as i64
        } else {
            i64::MAX / 4
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_factor_vec_with_stats(
        p_cancel: f64,
        p_gt5: f64,
        p_gt15: f64,
        expected_delay_min: f64,
        p50_delay_min: f64,
        p80_delay_min: f64,
        p90_delay_min: f64,
        p95_delay_min: f64,
        cvar90_delay_min: f64,
        pmf15: [f32; NUM_DELAY_BINS],
        moln: Option<MolnParams>,
        factor_vec: FactorVec,
    ) -> Self {
        let mut norm_sq = 0.0f64;
        for &v in factor_vec.as_slice() {
            let vf = f64::from(v);
            norm_sq += vf * vf;
        }
        let idio_sd = (1.0 - norm_sq.min(0.99 * 0.99)).max(0.0).sqrt() as f32;
        Self {
            p_cancel: p_cancel.clamp(0.0, 1.0),
            p_gt5: p_gt5.clamp(0.0, 1.0),
            p_gt15: p_gt15.clamp(0.0, 1.0),
            expected_delay_min,
            p50_delay_min,
            p80_delay_min,
            p90_delay_min,
            p95_delay_min,
            cvar90_delay_min,
            pmf15,
            moln,
            factor_vec,
            idio_sd,
        }
    }
}

/// Source of ML delay forecasts queried by `rtr-routing`.
pub trait ForecastSource: Send + Sync {
    /// Snapshot metadata (availability, generation timestamp, copula `nu`).
    fn meta(&self) -> ForecastSnapshotMeta;

    /// Forecast for a transit trip stop event (`arr` or `dep`), keyed by
    /// canonical `JourneyUidV2` and GTFS `stop_sequence`. Returns `None` when
    /// no genuine forecast exists — never fabricates placeholder values.
    fn event_forecast(
        &self,
        journey_uid: &JourneyUidV2,
        stop_seq: u32,
    ) -> Option<&StopEventForecast>;

    /// Optional fast path returning all sorted `(stop_seq, StopEventForecast)`
    /// entries for `journey_uid` so RAPTOR caches the slice once per trip and
    /// skips per-stop hashing.
    #[inline]
    fn trip_events(
        &self,
        _journey_uid: &JourneyUidV2,
    ) -> Option<Option<&[(u32, StopEventForecast)]>> {
        None
    }
}

/// Explicit empty forecast source returning `ForecastAvailability::Missing`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoForecastSource;

impl ForecastSource for NoForecastSource {
    fn meta(&self) -> ForecastSnapshotMeta {
        ForecastSnapshotMeta::missing()
    }

    fn event_forecast(
        &self,
        _journey_uid: &JourneyUidV2,
        _stop_seq: u32,
    ) -> Option<&StopEventForecast> {
        None
    }
}

/// In-memory forecast map for tests, replay fixtures, and snapshot adapters.
///
/// Keyed by `JourneyUidV2 -> sorted Vec<(stop_seq, StopEventForecast)>` so
/// lookups borrow `&JourneyUidV2` with zero heap `String` clones.
#[derive(Debug, Clone)]
pub struct InMemoryForecastSource {
    meta: ForecastSnapshotMeta,
    events: HashMap<JourneyUidV2, Vec<(u32, StopEventForecast)>>,
    count: usize,
}

impl InMemoryForecastSource {
    pub fn new(meta: ForecastSnapshotMeta) -> Self {
        Self {
            meta,
            events: HashMap::new(),
            count: 0,
        }
    }

    pub fn insert(&mut self, journey_uid: JourneyUidV2, stop_seq: u32, fc: StopEventForecast) {
        let stops = self.events.entry(journey_uid).or_default();
        match stops.binary_search_by_key(&stop_seq, |&(s, _)| s) {
            Ok(idx) => {
                if let Some(slot) = stops.get_mut(idx) {
                    slot.1 = fc;
                }
            }
            Err(idx) => {
                stops.insert(idx, (stop_seq, fc));
                self.count = self.count.saturating_add(1);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterates over all `(journey_uid, stop_seq, forecast)` entries.
    pub fn iter_entries(&self) -> impl Iterator<Item = (&JourneyUidV2, u32, &StopEventForecast)> {
        self.events
            .iter()
            .flat_map(|(uid, stops)| stops.iter().map(move |&(seq, ref fc)| (uid, seq, fc)))
    }
}

impl ForecastSource for InMemoryForecastSource {
    fn meta(&self) -> ForecastSnapshotMeta {
        self.meta.clone()
    }

    #[inline]
    fn event_forecast(
        &self,
        journey_uid: &JourneyUidV2,
        stop_seq: u32,
    ) -> Option<&StopEventForecast> {
        let stops = self.events.get(journey_uid)?;
        let idx = stops.binary_search_by_key(&stop_seq, |&(s, _)| s).ok()?;
        stops.get(idx).map(|(_, fc)| fc)
    }

    #[inline]
    fn trip_events(
        &self,
        journey_uid: &JourneyUidV2,
    ) -> Option<Option<&[(u32, StopEventForecast)]>> {
        Some(self.events.get(journey_uid).map(Vec::as_slice))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn effective_availability_rejects_future_and_stale_generated_at() {
        let now = EpochSec::new(10_000);
        let meta = |gen_ts: i64| ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(gen_ts)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        };
        assert_eq!(
            meta(10_000).effective_availability(now),
            ForecastAvailability::Available
        );
        assert_eq!(
            meta(10_000 - MAX_FORECAST_AGE_SEC).effective_availability(now),
            ForecastAvailability::Available
        );
        assert_eq!(
            meta(10_000 - MAX_FORECAST_AGE_SEC - 1).effective_availability(now),
            ForecastAvailability::Degraded(DegradedReason::ForecastStale)
        );
        // Future-dated generated_at (negative age) must be marked degraded.
        assert_eq!(
            meta(10_001).effective_availability(now),
            ForecastAvailability::Degraded(DegradedReason::ForecastStale)
        );
        assert_eq!(
            meta(i64::MIN).effective_availability(now),
            ForecastAvailability::Degraded(DegradedReason::ForecastStale)
        );
    }
}
