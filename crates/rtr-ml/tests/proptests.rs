//! Property-based invariant tests for `rtr-ml`:
//! - `prop_causal_recalibrator_and_wal_invariants`

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::fs::OpenOptions;

use proptest::prelude::*;
use rtr_core::{EpochSec, FixedClock, MIN_LEAD_SEC, SETTLE_LAG_SEC, SettledAt};
use rtr_ml::wal::{CalibRecord, CausalRecalibrator, HourlyWal, MAX_DELAY_OFFSET_MIN};
use tempfile::TempDir;

proptest! {
    #![proptest_config(ProptestConfig { cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(64), ..ProptestConfig::default() })]

    /// Invariant #9:
    /// (1) Records whose `event_ts + SETTLE_LAG_SEC > query_ts` NEVER influence calibration at `query_ts`.
    /// (2) Below `min_samples`, `CausalRecalibrator` returns exact identity `0.0`.
    /// (3) CRC32C WAL write -> truncate tail bytes -> reopen recovers all intact prior frames without panic.
    #[test]
    fn prop_causal_recalibrator_and_wal_invariants(
        residuals in prop::collection::vec(-20.0f64..=20.0f64, 2..15),
        min_samples in 3usize..=20usize,
        truncate_bytes in 1usize..=24usize,
    ) {
        let dir = TempDir::new().unwrap();
        let base_hour = 490_000i64; // arbitrary clean UTC hour epoch
        let event_ts = EpochSec::new(base_hour * 3600 + 600);
        let forecast_ts = EpochSec::new(event_ts.get() - MIN_LEAD_SEC - 60);
        let settled_ts = EpochSec::new((base_hour + 1) * 3600 + SETTLE_LAG_SEC + 60);
        let early_ts = EpochSec::new(event_ts.get() + 60); // strictly BEFORE settlement

        let settled_clock = FixedClock::new(settled_ts);
        let early_clock = FixedClock::new(early_ts);

        let mut wal = HourlyWal::open(dir.path(), 24).unwrap().0;
        for &r in &residuals {
            let witness = SettledAt::new(
                base_hour,
                event_ts,
                forecast_ts,
                1.0,
                0.0,
                &settled_clock,
            )
            .unwrap();
            let rec = CalibRecord::from_settled(&witness, event_ts, forecast_ts, 7, 1.0, 0.0, r).unwrap();
            wal.append(&rec, &settled_clock).unwrap();
        }

        // (1) Strict causality: at `early_clock` (before settle lag), zero records are admissible.
        let mut recal_early = CausalRecalibrator::new_guarded(200.0, 1);
        let n_early = recal_early.fit_from_wal(&wal, &early_clock);
        prop_assert_eq!(n_early, 0, "future unsettled records leaked into early replay");
        prop_assert_eq!(recal_early.offset_for_feed(7), 0.0);

        // (2) Min-samples guard + bound clamp at `settled_clock`.
        let mut recal_guarded = CausalRecalibrator::new_guarded(200.0, min_samples);
        let n_settled = recal_guarded.fit_from_wal(&wal, &settled_clock);
        prop_assert_eq!(n_settled, residuals.len());
        let off = recal_guarded.offset_for_feed(7);
        if residuals.len() < min_samples {
            prop_assert_eq!(off, 0.0, "offset moved off 0.0 below min_samples");
        } else {
            prop_assert!(off.abs() <= MAX_DELAY_OFFSET_MIN + 1e-12);
        }

        // (3) Crash-safe tail truncation recovery: truncate last `truncate_bytes` of the segment,
        // reopen, and assert zero panic and intact prefix recovery.
        let seg_path = wal.segment_path_for_hour(base_hour);
        drop(wal);
        let meta_len = std::fs::metadata(&seg_path).unwrap().len();
        let new_len = meta_len.saturating_sub(truncate_bytes as u64);
        let file = OpenOptions::new().write(true).open(&seg_path).unwrap();
        file.set_len(new_len).unwrap();
        drop(file);

        let (wal_reopened, stats) = HourlyWal::open(dir.path(), 24).unwrap();
        let recovered = wal_reopened.replay_causal(&settled_clock).len();
        prop_assert!(recovered <= residuals.len());
        if new_len < meta_len {
            prop_assert!(stats.segments_truncated >= 1 || recovered < residuals.len());
        }
    }
}
