//! Hourly-rotated CRC32C append-only WAL, bounded in-memory ring buffer (`1..=168h`),
//! O(1) GC by segment unlink, crash-safe tail truncation, and causal recalibration.
//!
//! Record frame format (little-endian):
//! `[magic: 4 = "RTRW"][len: u32][crc32c: u32][utf8_json_payload: len bytes]`

#![deny(clippy::indexing_slicing)]

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rtr_core::{BucketedAt, Clock, EpochSec, MIN_LEAD_SEC, SETTLE_LAG_SEC, SettledAt, crc32c};
use serde::{Deserialize, Serialize};

use crate::error::{MlError, Result};

const WAL_MAGIC: [u8; 4] = *b"RTRW";
const CANCEL_WAL_MAGIC: [u8; 4] = *b"RTRC";
const FRAME_HEADER_LEN: usize = 12;
const MAX_FRAME_LEN: usize = 1024 * 1024;
/// Default shrinkage pseudocount (`tau_eff = 2000.0`) matching `train_rtrm_bakeoff`.
pub const RECALIB_TAU_EFF: f64 = 2000.0;
/// Minimum settled sample count before online recalibration moves off zero.
pub const DEFAULT_MIN_RECALIB_SAMPLES: usize = 200;
/// Maximum absolute delay bias offset (minutes) applied by online recalibration.
pub const MAX_DELAY_OFFSET_MIN: f64 = 5.0;
/// Maximum absolute cancellation log-odds bias (`delta_logit`) applied online.
pub const MAX_CANCEL_DELTA_LOGIT: f64 = 3.0;
/// Numerical clamp bound for probabilities inside `logit()` / `apply_cancel_prob()`.
const PROB_EPS: f64 = 1e-6;
/// Minimum allowed retention window (hours).
pub const MIN_RETENTION_HOURS: usize = 1;
/// Maximum allowed retention window (hours = 7 days).
pub const MAX_RETENTION_HOURS: usize = 168;

/// Single persisted calibration observation record inside an hourly WAL segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibRecord {
    pub hour_epoch: i64,
    pub event_ts: i64,
    pub forecast_ts: i64,
    pub feed_id: u32,
    pub obs_upstream_weight: f32,
    pub is_canceled_ris: f32,
    /// Observed logit residual (`y - pred_logit`) or delay residual used for bias calibration.
    pub residual: f64,
}

impl CalibRecord {
    /// Builds a record guaranteed to carry a valid `SettledAt` causal witness.
    pub fn from_settled(
        witness: &SettledAt,
        event_ts: EpochSec,
        forecast_ts: EpochSec,
        feed_id: u32,
        obs_upstream_weight: f32,
        is_canceled_ris: f32,
        residual: f64,
    ) -> Result<Self> {
        if !residual.is_finite() {
            return Err(MlError::Wal("residual must be finite".into()));
        }
        Ok(Self {
            hour_epoch: witness.bucket().hour_epoch(),
            event_ts: event_ts.get(),
            forecast_ts: forecast_ts.get(),
            feed_id,
            obs_upstream_weight,
            is_canceled_ris,
            residual,
        })
    }

    /// Re-validates causal anti-leakage invariants against an explicit `&dyn Clock`.
    ///
    /// Historical replay passing a `FixedClock` can never admit future labels.
    pub fn verify_causal(&self, clock: &dyn Clock) -> Result<SettledAt> {
        if !self.residual.is_finite() {
            return Err(MlError::Wal("non-finite residual in WAL record".into()));
        }
        let w = SettledAt::new(
            self.hour_epoch,
            EpochSec::new(self.event_ts),
            EpochSec::new(self.forecast_ts),
            self.obs_upstream_weight,
            self.is_canceled_ris,
            clock,
        )?;
        Ok(w)
    }
}

/// Single persisted cancellation-calibration observation record inside an hourly
/// cancel WAL segment (`wal_cancel_hour_{hr}.seg`).
///
/// Separate from [`CalibRecord`] so delay-residual segments continue to satisfy the
/// strict `SettledAt` invariant (`is_canceled_ris < 0.5`) while cancellation calibration
/// receives both `0.0` (operated) and `1.0` (canceled/skipped) outcomes causally.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CancelCalibRecord {
    pub hour_epoch: i64,
    pub event_ts: i64,
    pub forecast_ts: i64,
    pub feed_id: u32,
    /// Uncalibrated predicted cancellation probability in `[0.0, 1.0]`.
    pub pred_p_cancel: f64,
    /// Observed outcome: `1.0` when canceled or stop-skipped, `0.0` when operated.
    pub is_canceled_ris: f32,
}

impl CancelCalibRecord {
    /// Builds a causally validated cancellation calibration record.
    pub fn new_checked(
        hour_epoch: i64,
        event_ts: EpochSec,
        forecast_ts: EpochSec,
        feed_id: u32,
        pred_p_cancel: f64,
        is_canceled_ris: f32,
        clock: &dyn Clock,
    ) -> Result<(BucketedAt, Self)> {
        let rec = Self {
            hour_epoch,
            event_ts: event_ts.get(),
            forecast_ts: forecast_ts.get(),
            feed_id,
            pred_p_cancel,
            is_canceled_ris,
        };
        let bucket = rec.verify_causal(clock)?;
        Ok((bucket, rec))
    }

    /// Re-validates causal anti-leakage invariants against an explicit `&dyn Clock`.
    pub fn verify_causal(&self, clock: &dyn Clock) -> Result<BucketedAt> {
        if !self.pred_p_cancel.is_finite() || !(0.0..=1.0).contains(&self.pred_p_cancel) {
            return Err(MlError::Wal(
                "pred_p_cancel must be finite in [0.0, 1.0]".into(),
            ));
        }
        if !self.is_canceled_ris.is_finite() || !(0.0..=1.0).contains(&self.is_canceled_ris) {
            return Err(MlError::Wal(
                "is_canceled_ris must be finite in [0.0, 1.0]".into(),
            ));
        }
        let bucket = BucketedAt::new(self.hour_epoch, clock)?;
        let ev = EpochSec::new(self.event_ts);
        let fc = EpochSec::new(self.forecast_ts);
        if ev.floor_hour_epoch() != self.hour_epoch {
            return Err(MlError::Wal(format!(
                "cancel event_ts hour {} does not match bucket hour_epoch {}",
                ev.floor_hour_epoch(),
                self.hour_epoch
            )));
        }
        let now = clock.now_epoch_sec();
        let elapsed = now
            .checked_sub(ev)
            .ok_or_else(|| MlError::Wal("cancel settle lag overflow".into()))?;
        if elapsed < SETTLE_LAG_SEC {
            return Err(MlError::Wal(format!(
                "cancel settle lag {elapsed}s < minimum {SETTLE_LAG_SEC}s"
            )));
        }
        let lead = ev
            .checked_sub(fc)
            .ok_or_else(|| MlError::Wal("cancel lead time overflow".into()))?;
        if lead < MIN_LEAD_SEC {
            return Err(MlError::Wal(format!(
                "cancel lead {lead}s < minimum {MIN_LEAD_SEC}s"
            )));
        }
        Ok(bucket)
    }
}

/// Statistics returned by crash-safe WAL recovery on open.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryStats {
    pub segments_loaded: usize,
    pub records_loaded: usize,
    pub cancel_segments_loaded: usize,
    pub cancel_records_loaded: usize,
    pub segments_truncated: usize,
    pub bytes_truncated: u64,
    pub segments_unlinked: usize,
    pub last_offset: u64,
}

#[derive(Debug)]
struct HourBucket {
    hour_epoch: i64,
    records: Vec<CalibRecord>,
}

#[derive(Debug)]
struct CancelHourBucket {
    hour_epoch: i64,
    records: Vec<CancelCalibRecord>,
}

/// Hourly-rotated, CRC32C-framed append-only WAL with bounded ring buffer (`1..=168h`).
pub struct HourlyWal {
    dir: PathBuf,
    retention_hours: usize,
    buckets: VecDeque<HourBucket>,
    cancel_buckets: VecDeque<CancelHourBucket>,
    active_hour: Option<i64>,
    active_file: Option<File>,
    active_cancel_hour: Option<i64>,
    active_cancel_file: Option<File>,
    last_offset: u64,
}

impl HourlyWal {
    /// Opens (or creates) a WAL directory, truncating any torn/corrupt segment tails
    /// and loading up to `retention_hours` (`1..=168`) most recent hourly segments
    /// for both delay residuals and cancellation outcomes.
    pub fn open(dir: impl Into<PathBuf>, retention_hours: usize) -> Result<(Self, RecoveryStats)> {
        if !(MIN_RETENTION_HOURS..=MAX_RETENTION_HOURS).contains(&retention_hours) {
            return Err(MlError::Wal(format!(
                "retention_hours must be in {MIN_RETENTION_HOURS}..={MAX_RETENTION_HOURS}, got {retention_hours}"
            )));
        }
        let dir = dir.into();
        fs::create_dir_all(&dir)?;

        let mut seg_hours = list_segment_hours_with(&dir, "wal_hour_", ".seg")?;
        seg_hours.sort_unstable();

        let mut stats = RecoveryStats::default();
        // O(1) GC per expired segment by unlink.
        while seg_hours.len() > retention_hours {
            if let Some(old_hr) = seg_hours.first().copied() {
                let p = segment_path(&dir, old_hr);
                let _ = fs::remove_file(p);
                seg_hours.remove(0);
                stats.segments_unlinked += 1;
            } else {
                break;
            }
        }

        let mut buckets = VecDeque::with_capacity(retention_hours);
        for hr in seg_hours {
            let path = segment_path(&dir, hr);
            let (recs, truncated_bytes, valid_end) = recover_segment_typed(&path, WAL_MAGIC)?;
            if truncated_bytes > 0 {
                stats.segments_truncated += 1;
                stats.bytes_truncated = stats.bytes_truncated.saturating_add(truncated_bytes);
            }
            stats.segments_loaded += 1;
            stats.records_loaded += recs.len();
            stats.last_offset = valid_end;
            buckets.push_back(HourBucket {
                hour_epoch: hr,
                records: recs,
            });
        }

        let mut cancel_hours = list_segment_hours_with(&dir, "wal_cancel_hour_", ".seg")?;
        cancel_hours.sort_unstable();
        while cancel_hours.len() > retention_hours {
            if let Some(old_hr) = cancel_hours.first().copied() {
                let p = cancel_segment_path(&dir, old_hr);
                let _ = fs::remove_file(p);
                cancel_hours.remove(0);
                stats.segments_unlinked += 1;
            } else {
                break;
            }
        }

        let mut cancel_buckets = VecDeque::with_capacity(retention_hours);
        for hr in cancel_hours {
            let path = cancel_segment_path(&dir, hr);
            let (recs, truncated_bytes, _valid_end) =
                recover_segment_typed::<CancelCalibRecord>(&path, CANCEL_WAL_MAGIC)?;
            if truncated_bytes > 0 {
                stats.segments_truncated += 1;
                stats.bytes_truncated = stats.bytes_truncated.saturating_add(truncated_bytes);
            }
            stats.cancel_segments_loaded += 1;
            stats.cancel_records_loaded += recs.len();
            cancel_buckets.push_back(CancelHourBucket {
                hour_epoch: hr,
                records: recs,
            });
        }

        Ok((
            Self {
                dir,
                retention_hours,
                buckets,
                cancel_buckets,
                active_hour: None,
                active_file: None,
                active_cancel_hour: None,
                active_cancel_file: None,
                last_offset: stats.last_offset,
            },
            stats,
        ))
    }

    /// Appends a single `SettledAt`-witnessed observation, rotating segments hourly
    /// and unlinking the oldest segment when the ring buffer exceeds `retention_hours`.
    pub fn append(&mut self, record: &CalibRecord, clock: &dyn Clock) -> Result<u64> {
        let _witness = record.verify_causal(clock)?;
        let hr = record.hour_epoch;

        let is_new_hour = !self.buckets.iter().any(|b| b.hour_epoch == hr);
        if is_new_hour
            && self.buckets.len() >= self.retention_hours
            && let Some(oldest) = self.buckets.front()
            && hr < oldest.hour_epoch
        {
            return Err(MlError::Wal(format!(
                "out-of-order WAL hour {hr} is older than retained minimum {}",
                oldest.hour_epoch
            )));
        }

        let need_open = self.active_hour != Some(hr) || self.active_file.is_none();
        if need_open {
            let path = segment_path(&self.dir, hr);
            let mut file = OpenOptions::new()
                .create(true)
                .read(true)
                .append(true)
                .open(&path)?;
            let pos = file.seek(SeekFrom::End(0))?;
            self.last_offset = pos;
            self.active_file = Some(file);
            self.active_hour = Some(hr);
        }

        let frame = encode_frame(record)?;
        let file = self
            .active_file
            .as_mut()
            .ok_or_else(|| MlError::Wal("active WAL file missing".into()))?;
        file.write_all(&frame)?;
        file.flush()?;
        self.last_offset = self.last_offset.saturating_add(frame.len() as u64);

        // Insert into bounded in-memory ring buffer.
        if let Some(bucket) = self.buckets.iter_mut().find(|b| b.hour_epoch == hr) {
            bucket.records.push(record.clone());
        } else {
            let pos = self
                .buckets
                .iter()
                .position(|b| b.hour_epoch > hr)
                .unwrap_or(self.buckets.len());
            self.buckets.insert(
                pos,
                HourBucket {
                    hour_epoch: hr,
                    records: vec![record.clone()],
                },
            );
            self.gc_oldest()?;
        }

        Ok(self.last_offset)
    }

    /// Appends a single causally verified cancellation outcome (`is_canceled_ris` in `0.0..=1.0`).
    pub fn append_cancel(&mut self, record: &CancelCalibRecord, clock: &dyn Clock) -> Result<u64> {
        let _bucket = record.verify_causal(clock)?;
        let hr = record.hour_epoch;

        let is_new_hour = !self.cancel_buckets.iter().any(|b| b.hour_epoch == hr);
        if is_new_hour
            && self.cancel_buckets.len() >= self.retention_hours
            && let Some(oldest) = self.cancel_buckets.front()
            && hr < oldest.hour_epoch
        {
            return Err(MlError::Wal(format!(
                "out-of-order cancel WAL hour {hr} is older than retained minimum {}",
                oldest.hour_epoch
            )));
        }

        let need_open = self.active_cancel_hour != Some(hr) || self.active_cancel_file.is_none();
        if need_open {
            let path = cancel_segment_path(&self.dir, hr);
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .append(true)
                .open(&path)?;
            self.active_cancel_file = Some(file);
            self.active_cancel_hour = Some(hr);
        }

        let frame = encode_frame_typed(record, CANCEL_WAL_MAGIC)?;
        let file = self
            .active_cancel_file
            .as_mut()
            .ok_or_else(|| MlError::Wal("active cancel WAL file missing".into()))?;
        file.write_all(&frame)?;
        file.flush()?;
        let pos = file.seek(SeekFrom::End(0))?;

        if let Some(bucket) = self.cancel_buckets.iter_mut().find(|b| b.hour_epoch == hr) {
            bucket.records.push(record.clone());
        } else {
            let insert_at = self
                .cancel_buckets
                .iter()
                .position(|b| b.hour_epoch > hr)
                .unwrap_or(self.cancel_buckets.len());
            self.cancel_buckets.insert(
                insert_at,
                CancelHourBucket {
                    hour_epoch: hr,
                    records: vec![record.clone()],
                },
            );
            while self.cancel_buckets.len() > self.retention_hours {
                if let Some(old) = self.cancel_buckets.pop_front() {
                    if self.active_cancel_hour == Some(old.hour_epoch) {
                        self.active_cancel_file = None;
                        self.active_cancel_hour = None;
                    }
                    let p = cancel_segment_path(&self.dir, old.hour_epoch);
                    match fs::remove_file(p) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(MlError::Io(e)),
                    }
                }
            }
        }

        Ok(pos)
    }

    /// Unlinks oldest segments beyond `retention_hours` (O(1) per unlinked segment).
    pub fn gc_oldest(&mut self) -> Result<usize> {
        let mut removed = 0usize;
        while self.buckets.len() > self.retention_hours {
            if let Some(old) = self.buckets.pop_front() {
                if self.active_hour == Some(old.hour_epoch) {
                    self.active_file = None;
                    self.active_hour = None;
                }
                let p = segment_path(&self.dir, old.hour_epoch);
                match fs::remove_file(p) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(MlError::Io(e)),
                }
                removed += 1;
            }
        }
        while self.cancel_buckets.len() > self.retention_hours {
            if let Some(old) = self.cancel_buckets.pop_front() {
                if self.active_cancel_hour == Some(old.hour_epoch) {
                    self.active_cancel_file = None;
                    self.active_cancel_hour = None;
                }
                let p = cancel_segment_path(&self.dir, old.hour_epoch);
                match fs::remove_file(p) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(MlError::Io(e)),
                }
                removed += 1;
            }
        }
        Ok(removed)
    }

    pub fn retention_hours(&self) -> usize {
        self.retention_hours
    }

    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    pub fn cancel_bucket_count(&self) -> usize {
        self.cancel_buckets.len()
    }

    pub fn last_offset(&self) -> u64 {
        self.last_offset
    }

    /// Returns all buffered records causally admissible as of `clock` (never leaks future labels).
    pub fn replay_causal(&self, clock: &dyn Clock) -> Vec<(SettledAt, &CalibRecord)> {
        let cur_closed_max = clock.now_epoch_sec().floor_hour_epoch() - 1;
        let mut out = Vec::new();
        for bucket in &self.buckets {
            if bucket.hour_epoch > cur_closed_max {
                continue;
            }
            if BucketedAt::new(bucket.hour_epoch, clock).is_err() {
                continue;
            }
            for rec in &bucket.records {
                if let Ok(witness) = rec.verify_causal(clock) {
                    out.push((witness, rec));
                }
            }
        }
        out
    }

    /// Returns all buffered cancellation records causally admissible as of `clock`.
    pub fn replay_cancel_causal(&self, clock: &dyn Clock) -> Vec<(BucketedAt, &CancelCalibRecord)> {
        let cur_closed_max = clock.now_epoch_sec().floor_hour_epoch() - 1;
        let mut out = Vec::new();
        for bucket in &self.cancel_buckets {
            if bucket.hour_epoch > cur_closed_max {
                continue;
            }
            if BucketedAt::new(bucket.hour_epoch, clock).is_err() {
                continue;
            }
            for rec in &bucket.records {
                if let Ok(witness) = rec.verify_causal(clock) {
                    out.push((witness, rec));
                }
            }
        }
        out
    }

    pub fn segment_path_for_hour(&self, hour_epoch: i64) -> PathBuf {
        segment_path(&self.dir, hour_epoch)
    }

    pub fn cancel_segment_path_for_hour(&self, hour_epoch: i64) -> PathBuf {
        cancel_segment_path(&self.dir, hour_epoch)
    }
}

/// Opens a WAL directory safely (truncating corrupt tails) and reports how many
/// causal delay + cancel records are immediately admissible as of `clock`.
pub fn replay_wal_dir(
    dir: &Path,
    retention_hours: usize,
    clock: &dyn Clock,
) -> Result<(HourlyWal, RecoveryStats, usize)> {
    let (wal, stats) = HourlyWal::open(dir, retention_hours)?;
    let causal_ready = wal
        .replay_causal(clock)
        .len()
        .saturating_add(wal.replay_cancel_causal(clock).len());
    Ok((wal, stats, causal_ready))
}

/// Online causal per-feed bias recalibrator shrunk toward 0 via `tau_eff`,
/// guarded by minimum sample count, freeze flag, and hard clamp bounds.
#[derive(Debug, Clone)]
pub struct CausalRecalibrator {
    tau_eff: f64,
    min_samples: usize,
    max_offset_abs: f64,
    frozen: bool,
    total_samples: usize,
    offsets: BTreeMap<u32, f64>,
    counts: BTreeMap<u32, usize>,
}

impl Default for CausalRecalibrator {
    fn default() -> Self {
        Self::new_guarded(RECALIB_TAU_EFF, DEFAULT_MIN_RECALIB_SAMPLES)
    }
}

impl CausalRecalibrator {
    /// Creates an unguarded recalibrator (`min_samples = 1`) for backward compatibility
    /// with low-count replay tests. Production code should prefer [`Self::new_guarded`]
    /// or [`Self::default`].
    pub fn new(tau_eff: f64) -> Self {
        Self::new_guarded(tau_eff, 1)
    }

    /// Creates a production-guarded recalibrator that holds offsets at `0.0` until a
    /// feed has at least `min_samples` settled records and clamps offsets strictly to
    /// `[-MAX_DELAY_OFFSET_MIN, +MAX_DELAY_OFFSET_MIN]`.
    pub fn new_guarded(tau_eff: f64, min_samples: usize) -> Self {
        let safe_tau = if tau_eff.is_finite() && tau_eff > 0.0 {
            tau_eff
        } else {
            RECALIB_TAU_EFF
        };
        Self {
            tau_eff: safe_tau,
            min_samples,
            max_offset_abs: MAX_DELAY_OFFSET_MIN,
            frozen: false,
            total_samples: 0,
            offsets: BTreeMap::new(),
            counts: BTreeMap::new(),
        }
    }

    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    pub fn total_samples(&self) -> usize {
        self.total_samples
    }

    /// Fits shrunk per-feed offsets exclusively from `SettledAt`-witnessed records.
    ///
    /// When `frozen` is true, existing offsets are preserved unchanged and `0` is returned.
    pub fn fit_from_wal(&mut self, wal: &HourlyWal, clock: &dyn Clock) -> usize {
        if self.frozen {
            return 0;
        }
        self.offsets.clear();
        self.counts.clear();
        let mut sums: BTreeMap<u32, (f64, usize)> = BTreeMap::new();
        let eligible = wal.replay_causal(clock);
        let mut n_used = 0usize;
        for (_witness, rec) in eligible {
            if !rec.residual.is_finite() {
                continue;
            }
            let entry = sums.entry(rec.feed_id).or_insert((0.0, 0));
            entry.0 += rec.residual;
            entry.1 = entry.1.saturating_add(1);
            n_used = n_used.saturating_add(1);
        }
        self.total_samples = n_used;
        for (feed_id, (sum, count)) in sums {
            self.counts.insert(feed_id, count);
            if count < self.min_samples {
                self.offsets.insert(feed_id, 0.0);
                continue;
            }
            let n = count as f64;
            let raw = sum / n.max(1.0);
            let shrunk = (n / (n + self.tau_eff)) * raw;
            let clamped = if shrunk.is_finite() {
                shrunk.clamp(-self.max_offset_abs, self.max_offset_abs)
            } else {
                0.0
            };
            self.offsets.insert(feed_id, clamped);
        }
        n_used
    }

    pub fn offset_for_feed(&self, feed_id: u32) -> f64 {
        let count = self.counts.get(&feed_id).copied().unwrap_or(0);
        if count < self.min_samples {
            return 0.0;
        }
        let val = self.offsets.get(&feed_id).copied().unwrap_or(0.0);
        if val.is_finite() {
            val.clamp(-self.max_offset_abs, self.max_offset_abs)
        } else {
            0.0
        }
    }

    pub fn count_for_feed(&self, feed_id: u32) -> usize {
        self.counts.get(&feed_id).copied().unwrap_or(0)
    }

    /// Global weighted average delay offset across feeds that met `min_samples`.
    pub fn summary_offset(&self) -> f64 {
        let mut weighted_sum = 0.0f64;
        let mut total = 0usize;
        for (&feed_id, &count) in &self.counts {
            if count >= self.min_samples {
                weighted_sum += self.offset_for_feed(feed_id) * (count as f64);
                total = total.saturating_add(count);
            }
        }
        if total == 0 {
            0.0
        } else {
            (weighted_sum / (total as f64)).clamp(-self.max_offset_abs, self.max_offset_abs)
        }
    }
}

/// Computes `logit(p)` safely clamped to `[PROB_EPS, 1 - PROB_EPS]`.
#[inline]
pub fn safe_logit(p: f64) -> f64 {
    if !p.is_finite() {
        return 0.0;
    }
    let pc = p.clamp(PROB_EPS, 1.0 - PROB_EPS);
    (pc / (1.0 - pc)).ln()
}

/// Numerically stable sigmoid returning a finite value in `(0, 1)`.
#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() {
            1.0 - PROB_EPS
        } else {
            PROB_EPS
        };
    }
    let y = if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    };
    y.clamp(PROB_EPS, 1.0 - PROB_EPS)
}

/// Applies a clamped log-odds bias `delta_logit` to a raw cancellation probability.
#[inline]
pub fn apply_cancel_prob(raw_p: f64, delta_logit: f64) -> f64 {
    if !raw_p.is_finite() {
        return PROB_EPS;
    }
    let d = if delta_logit.is_finite() {
        delta_logit.clamp(-MAX_CANCEL_DELTA_LOGIT, MAX_CANCEL_DELTA_LOGIT)
    } else {
        0.0
    };
    sigmoid(safe_logit(raw_p) + d)
}

/// Regularized/shrunk empirical log-odds intercept calibrator for `p_cancel`.
///
/// Computes `delta_logit = (logit(obs_cancel_rate) - logit(pred_cancel_rate)) * (n / (n + tau_eff))`,
/// strictly clamped to `[-3.0, +3.0]`, returning `0.0` when `n < min_samples` (default `200`)
/// or when inputs are non-finite.
#[derive(Debug, Clone)]
pub struct CancelCalibrator {
    tau_eff: f64,
    min_samples: usize,
    frozen: bool,
    global_delta_logit: f64,
    global_count: usize,
    deltas: BTreeMap<u32, f64>,
    counts: BTreeMap<u32, usize>,
}

impl Default for CancelCalibrator {
    fn default() -> Self {
        Self::new(RECALIB_TAU_EFF, DEFAULT_MIN_RECALIB_SAMPLES)
    }
}

impl CancelCalibrator {
    pub fn new(tau_eff: f64, min_samples: usize) -> Self {
        let safe_tau = if tau_eff.is_finite() && tau_eff > 0.0 {
            tau_eff
        } else {
            RECALIB_TAU_EFF
        };
        Self {
            tau_eff: safe_tau,
            min_samples,
            frozen: false,
            global_delta_logit: 0.0,
            global_count: 0,
            deltas: BTreeMap::new(),
            counts: BTreeMap::new(),
        }
    }

    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    pub fn total_samples(&self) -> usize {
        self.global_count
    }

    pub fn global_delta_logit(&self) -> f64 {
        if self.global_count < self.min_samples || !self.global_delta_logit.is_finite() {
            0.0
        } else {
            self.global_delta_logit
                .clamp(-MAX_CANCEL_DELTA_LOGIT, MAX_CANCEL_DELTA_LOGIT)
        }
    }

    fn compute_shrunk_delta(&self, obs_sum: f64, pred_sum: f64, count: usize) -> f64 {
        if count < self.min_samples || count == 0 {
            return 0.0;
        }
        let n = count as f64;
        let obs_rate = obs_sum / n;
        let pred_rate = pred_sum / n;
        if !obs_rate.is_finite() || !pred_rate.is_finite() {
            return 0.0;
        }
        let raw_delta = safe_logit(obs_rate) - safe_logit(pred_rate);
        if !raw_delta.is_finite() {
            return 0.0;
        }
        let shrunk = (n / (n + self.tau_eff)) * raw_delta;
        if shrunk.is_finite() {
            shrunk.clamp(-MAX_CANCEL_DELTA_LOGIT, MAX_CANCEL_DELTA_LOGIT)
        } else {
            0.0
        }
    }

    /// Fits per-feed and global cancellation log-odds offsets from causally valid WAL records.
    pub fn fit_from_wal(&mut self, wal: &HourlyWal, clock: &dyn Clock) -> usize {
        if self.frozen {
            return 0;
        }
        let records = wal.replay_cancel_causal(clock);
        self.fit_iter(records.into_iter().map(|(_, r)| r))
    }

    /// Fits per-feed and global offsets from an explicit slice of records (for tests/replay).
    pub fn fit_from_records(&mut self, records: &[CancelCalibRecord]) -> usize {
        if self.frozen {
            return 0;
        }
        self.fit_iter(records.iter())
    }

    fn fit_iter<'a>(&mut self, iter: impl Iterator<Item = &'a CancelCalibRecord>) -> usize {
        self.deltas.clear();
        self.counts.clear();
        self.global_delta_logit = 0.0;
        self.global_count = 0;

        let mut per_feed: BTreeMap<u32, (f64, f64, usize)> = BTreeMap::new();
        let mut g_obs = 0.0f64;
        let mut g_pred = 0.0f64;
        let mut g_cnt = 0usize;

        for rec in iter {
            let obs = f64::from(rec.is_canceled_ris);
            let pred = rec.pred_p_cancel;
            if !obs.is_finite()
                || !pred.is_finite()
                || !(0.0..=1.0).contains(&obs)
                || !(0.0..=1.0).contains(&pred)
            {
                continue;
            }
            let e = per_feed.entry(rec.feed_id).or_insert((0.0, 0.0, 0));
            e.0 += obs;
            e.1 += pred;
            e.2 = e.2.saturating_add(1);
            g_obs += obs;
            g_pred += pred;
            g_cnt = g_cnt.saturating_add(1);
        }

        self.global_count = g_cnt;
        self.global_delta_logit = self.compute_shrunk_delta(g_obs, g_pred, g_cnt);
        for (feed_id, (obs_s, pred_s, count)) in per_feed {
            self.counts.insert(feed_id, count);
            self.deltas
                .insert(feed_id, self.compute_shrunk_delta(obs_s, pred_s, count));
        }
        g_cnt
    }

    pub fn delta_logit_for_feed(&self, feed_id: u32) -> f64 {
        let count = self.counts.get(&feed_id).copied().unwrap_or(0);
        if count >= self.min_samples {
            let v = self.deltas.get(&feed_id).copied().unwrap_or(0.0);
            if v.is_finite() {
                return v.clamp(-MAX_CANCEL_DELTA_LOGIT, MAX_CANCEL_DELTA_LOGIT);
            }
            return 0.0;
        }
        self.global_delta_logit()
    }

    pub fn count_for_feed(&self, feed_id: u32) -> usize {
        self.counts.get(&feed_id).copied().unwrap_or(0)
    }
}

fn segment_path(dir: &Path, hour_epoch: i64) -> PathBuf {
    dir.join(format!("wal_hour_{hour_epoch}.seg"))
}

fn cancel_segment_path(dir: &Path, hour_epoch: i64) -> PathBuf {
    dir.join(format!("wal_cancel_hour_{hour_epoch}.seg"))
}

fn list_segment_hours_with(dir: &Path, prefix: &str, suffix: &str) -> Result<Vec<i64>> {
    let mut hours = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else {
            continue;
        };
        if let Some(rest) = name
            .strip_prefix(prefix)
            .and_then(|s| s.strip_suffix(suffix))
            && let Ok(hr) = rest.parse::<i64>()
        {
            hours.push(hr);
        }
    }
    Ok(hours)
}

fn encode_frame(record: &CalibRecord) -> Result<Vec<u8>> {
    encode_frame_typed(record, WAL_MAGIC)
}

fn encode_frame_typed<T: Serialize>(record: &T, magic: [u8; 4]) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(record)?;
    if payload.len() > MAX_FRAME_LEN {
        return Err(MlError::Wal("WAL frame exceeds max size".into()));
    }
    let len_u32 = u32::try_from(payload.len()).map_err(|_| MlError::Overflow("wal frame len"))?;
    let crc = crc32c(&payload);
    let mut buf = Vec::with_capacity(FRAME_HEADER_LEN + payload.len());
    buf.extend_from_slice(&magic);
    buf.extend_from_slice(&len_u32.to_le_bytes());
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&payload);
    Ok(buf)
}

/// Reads all valid framed records from the start of a segment and truncates
/// any torn write or CRC-corrupted tail in-place.
fn recover_segment_typed<T: for<'de> Deserialize<'de>>(
    path: &Path,
    expected_magic: [u8; 4],
) -> Result<(Vec<T>, u64, u64)> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw)?;
    let total_len = raw.len() as u64;

    let mut records = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let hdr_end = match pos.checked_add(FRAME_HEADER_LEN) {
            Some(e) if e <= raw.len() => e,
            _ => break,
        };
        let hdr = match raw.get(pos..hdr_end) {
            Some(s) => s,
            None => break,
        };
        if hdr.get(0..4) != Some(&expected_magic[..]) {
            break;
        }
        let len_arr: [u8; 4] = match hdr.get(4..8).and_then(|s| s.try_into().ok()) {
            Some(a) => a,
            None => break,
        };
        let crc_arr: [u8; 4] = match hdr.get(8..12).and_then(|s| s.try_into().ok()) {
            Some(a) => a,
            None => break,
        };
        let frame_len = u32::from_le_bytes(len_arr) as usize;
        if frame_len > MAX_FRAME_LEN {
            break;
        }
        let expected_crc = u32::from_le_bytes(crc_arr);
        let payload_end = match hdr_end.checked_add(frame_len) {
            Some(e) if e <= raw.len() => e,
            _ => break,
        };
        let payload = match raw.get(hdr_end..payload_end) {
            Some(s) => s,
            None => break,
        };
        if crc32c(payload) != expected_crc {
            break;
        }
        let rec: T = match serde_json::from_slice(payload) {
            Ok(r) => r,
            Err(_) => break,
        };
        records.push(rec);
        pos = payload_end;
    }

    let valid_end = pos as u64;
    let truncated = total_len.saturating_sub(valid_end);
    if truncated > 0 {
        file.set_len(valid_end)?;
        file.sync_data()?;
    }
    Ok((records, truncated, valid_end))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;
    use rtr_core::FixedClock;

    fn make_record(hr: i64, feed_id: u32, residual: f64, clock: &dyn Clock) -> CalibRecord {
        let event_ts = EpochSec::new(hr * 3600 + 1800);
        let forecast_ts = EpochSec::new(event_ts.get() - 1200);
        let w = SettledAt::new(hr, event_ts, forecast_ts, 5.0, 0.0, clock).unwrap();
        CalibRecord::from_settled(&w, event_ts, forecast_ts, feed_id, 5.0, 0.0, residual).unwrap()
    }

    #[test]
    fn wal_torn_write_and_bad_crc_truncate_safely() {
        let dir = tempfile::tempdir().unwrap();
        let clock = FixedClock::new(EpochSec::new(100 * 3600 + 2000));
        let (mut wal, _) = HourlyWal::open(dir.path(), 24).unwrap();
        let r1 = make_record(99, 0, 1.5, &clock);
        let r2 = make_record(99, 1, -0.5, &clock);
        wal.append(&r1, &clock).unwrap();
        wal.append(&r2, &clock).unwrap();
        let seg = wal.segment_path_for_hour(99);
        let good_len = fs::metadata(&seg).unwrap().len();
        drop(wal);

        // Append torn write bytes.
        {
            let mut f = OpenOptions::new().append(true).open(&seg).unwrap();
            f.write_all(b"RTRW\x20\x00\x00").unwrap();
        }
        let (wal2, stats) = HourlyWal::open(dir.path(), 24).unwrap();
        assert_eq!(stats.records_loaded, 2);
        assert_eq!(stats.segments_truncated, 1);
        assert_eq!(stats.bytes_truncated, 7);
        assert_eq!(fs::metadata(&seg).unwrap().len(), good_len);
        drop(wal2);

        // Append a full frame with corrupted CRC.
        {
            let mut f = OpenOptions::new().append(true).open(&seg).unwrap();
            let mut bad_frame = encode_frame(&r1).unwrap();
            let last = bad_frame.len() - 1;
            bad_frame[last] ^= 0xFF;
            f.write_all(&bad_frame).unwrap();
        }
        let (_wal3, stats3) = HourlyWal::open(dir.path(), 24).unwrap();
        assert_eq!(stats3.records_loaded, 2);
        assert_eq!(stats3.segments_truncated, 1);
        assert_eq!(fs::metadata(&seg).unwrap().len(), good_len);
    }

    #[test]
    fn wal_gc_unlinks_expired_segments_o1() {
        let dir = tempfile::tempdir().unwrap();
        let clock = FixedClock::new(EpochSec::new(200 * 3600 + 2000));
        let (mut wal, _) = HourlyWal::open(dir.path(), 3).unwrap();
        for hr in 190..195 {
            let r = make_record(hr, 0, 1.0, &clock);
            wal.append(&r, &clock).unwrap();
        }
        assert_eq!(wal.bucket_count(), 3);
        assert!(!wal.segment_path_for_hour(190).exists());
        assert!(!wal.segment_path_for_hour(191).exists());
        assert!(wal.segment_path_for_hour(192).exists());
        assert!(wal.segment_path_for_hour(193).exists());
        assert!(wal.segment_path_for_hour(194).exists());
    }

    #[test]
    fn wal_rejects_out_of_order_old_hour_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        let clock = FixedClock::new(EpochSec::new(200 * 3600 + 2000));
        let (mut wal, _) = HourlyWal::open(dir.path(), 3).unwrap();
        for hr in [192, 193, 194] {
            wal.append(&make_record(hr, 0, 1.0, &clock), &clock)
                .unwrap();
        }
        let old = make_record(190, 0, 9.0, &clock);
        assert!(wal.append(&old, &clock).is_err());
        assert!(!wal.segment_path_for_hour(190).exists());
        assert_eq!(wal.bucket_count(), 3);
        assert!(wal.segment_path_for_hour(192).exists());
        assert!(wal.segment_path_for_hour(193).exists());
        assert!(wal.segment_path_for_hour(194).exists());
    }

    #[test]
    fn fixed_clock_replay_never_sees_future_labels() {
        let dir = tempfile::tempdir().unwrap();
        let future_clock = FixedClock::new(EpochSec::new(110 * 3600 + 2000));
        let (mut wal, _) = HourlyWal::open(dir.path(), 24).unwrap();
        // Write hour 100 (past relative to 105), hour 105 (open at 105), and hour 108 (future at 105).
        wal.append(&make_record(100, 0, 2.0, &future_clock), &future_clock)
            .unwrap();
        wal.append(&make_record(105, 0, 100.0, &future_clock), &future_clock)
            .unwrap();
        wal.append(&make_record(108, 0, 200.0, &future_clock), &future_clock)
            .unwrap();

        let past_clock = FixedClock::new(EpochSec::new(105 * 3600 + 500));
        let visible = wal.replay_causal(&past_clock);
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].1.hour_epoch, 100);

        let mut recal = CausalRecalibrator::new(1.0);
        let used = recal.fit_from_wal(&wal, &past_clock);
        assert_eq!(used, 1);
        // (1 / (1 + 1)) * 2.0 = 1.0 (must NOT include 100.0 or 200.0 from future hours)
        assert!((recal.offset_for_feed(0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn delay_recalibrator_enforces_min_samples_clamp_and_freeze() {
        let dir = tempfile::tempdir().unwrap();
        let clock = FixedClock::new(EpochSec::new(150 * 3600 + 2000));
        let (mut wal, _) = HourlyWal::open(dir.path(), 24).unwrap();
        // 199 samples < 200 min_samples -> offset must stay 0.0.
        for _ in 0..199 {
            wal.append(&make_record(149, 0, 50.0, &clock), &clock)
                .unwrap();
        }
        let mut recal = CausalRecalibrator::new_guarded(1.0, 200);
        assert_eq!(recal.fit_from_wal(&wal, &clock), 199);
        assert_eq!(recal.offset_for_feed(0), 0.0);

        // 200th sample activates offset, strictly clamped to +5.0 min.
        wal.append(&make_record(149, 0, 50.0, &clock), &clock)
            .unwrap();
        assert_eq!(recal.fit_from_wal(&wal, &clock), 200);
        assert!((recal.offset_for_feed(0) - MAX_DELAY_OFFSET_MIN).abs() < 1e-12);

        // Frozen preserves last fitted offset and returns 0.
        recal.set_frozen(true);
        assert_eq!(recal.fit_from_wal(&wal, &clock), 0);
        assert!((recal.offset_for_feed(0) - MAX_DELAY_OFFSET_MIN).abs() < 1e-12);
    }

    #[test]
    fn cancel_wal_replay_and_calibrator_shrink_clamp_and_guard() {
        let dir = tempfile::tempdir().unwrap();
        let clock = FixedClock::new(EpochSec::new(300 * 3600 + 2000));
        let (mut wal, _) = HourlyWal::open(dir.path(), 24).unwrap();
        let hr = 299i64;
        let event_ts = EpochSec::new(hr * 3600 + 1800);
        let forecast_ts = EpochSec::new(event_ts.get() - 1500);

        // Write 250 records with 20% observed cancel rate vs 2% predicted cancel rate.
        for i in 0..250 {
            let is_can = if i % 5 == 0 { 1.0 } else { 0.0 };
            let (_, rec) =
                CancelCalibRecord::new_checked(hr, event_ts, forecast_ts, 0, 0.02, is_can, &clock)
                    .unwrap();
            wal.append_cancel(&rec, &clock).unwrap();
        }
        // Corrupt tail of cancel segment to verify safe recovery.
        let cpath = wal.cancel_segment_path_for_hour(hr);
        let good_len = fs::metadata(&cpath).unwrap().len();
        drop(wal);
        {
            let mut f = OpenOptions::new().append(true).open(&cpath).unwrap();
            f.write_all(b"RTRC\x10\x00").unwrap();
        }

        let (wal2, stats, causal_ready) = replay_wal_dir(dir.path(), 24, &clock).unwrap();
        assert_eq!(stats.cancel_records_loaded, 250);
        assert_eq!(stats.segments_truncated, 1);
        assert_eq!(causal_ready, 250);
        assert_eq!(fs::metadata(&cpath).unwrap().len(), good_len);

        let mut cal = CancelCalibrator::new(200.0, 200);
        assert_eq!(cal.fit_from_wal(&wal2, &clock), 250);
        let delta = cal.delta_logit_for_feed(0);
        let expected = (250.0 / 450.0) * (safe_logit(0.20) - safe_logit(0.02));
        assert!((delta - expected).abs() < 1e-9);
        assert!(delta > 0.0 && delta <= MAX_CANCEL_DELTA_LOGIT);
        let p_adj = apply_cancel_prob(0.02, delta);
        assert!(p_adj > 0.02 && p_adj < 1.0 && p_adj.is_finite());

        // Min sample guard holds delta at 0.0.
        let mut cal_small = CancelCalibrator::new(200.0, 300);
        cal_small.fit_from_wal(&wal2, &clock);
        assert_eq!(cal_small.delta_logit_for_feed(0), 0.0);

        // Extreme inputs clamp strictly to [-3.0, +3.0] and ignore NaN/Inf.
        let mut extreme = vec![CancelCalibRecord {
            hour_epoch: hr,
            event_ts: event_ts.get(),
            forecast_ts: forecast_ts.get(),
            feed_id: 1,
            pred_p_cancel: f64::NAN,
            is_canceled_ris: 1.0,
        }];
        for _ in 0..500 {
            extreme.push(CancelCalibRecord {
                hour_epoch: hr,
                event_ts: event_ts.get(),
                forecast_ts: forecast_ts.get(),
                feed_id: 1,
                pred_p_cancel: 0.0001,
                is_canceled_ris: 1.0,
            });
        }
        let mut cal_ext = CancelCalibrator::new(1.0, 200);
        assert_eq!(cal_ext.fit_from_records(&extreme), 500);
        assert!((cal_ext.delta_logit_for_feed(1) - MAX_CANCEL_DELTA_LOGIT).abs() < 1e-12);
        assert!(apply_cancel_prob(f64::NAN, 1.0).is_finite());
        assert!((0.0..=1.0).contains(&apply_cancel_prob(0.5, f64::INFINITY)));
    }
}
