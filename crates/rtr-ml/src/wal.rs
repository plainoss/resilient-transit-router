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

use rtr_core::{BucketedAt, Clock, EpochSec, SettledAt, crc32c};
use serde::{Deserialize, Serialize};

use crate::error::{MlError, Result};

const WAL_MAGIC: [u8; 4] = *b"RTRW";
const FRAME_HEADER_LEN: usize = 12;
const MAX_FRAME_LEN: usize = 1024 * 1024;
/// Default shrinkage pseudocount (`tau_eff = 2000.0`) matching `train_rtrm_bakeoff`.
pub const RECALIB_TAU_EFF: f64 = 2000.0;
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

/// Statistics returned by crash-safe WAL recovery on open.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryStats {
    pub segments_loaded: usize,
    pub records_loaded: usize,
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

/// Hourly-rotated, CRC32C-framed append-only WAL with bounded ring buffer (`1..=168h`).
pub struct HourlyWal {
    dir: PathBuf,
    retention_hours: usize,
    buckets: VecDeque<HourBucket>,
    active_hour: Option<i64>,
    active_file: Option<File>,
    last_offset: u64,
}

impl HourlyWal {
    /// Opens (or creates) a WAL directory, truncating any torn/corrupt segment tails
    /// and loading up to `retention_hours` (`1..=168`) most recent hourly segments.
    pub fn open(dir: impl Into<PathBuf>, retention_hours: usize) -> Result<(Self, RecoveryStats)> {
        if !(MIN_RETENTION_HOURS..=MAX_RETENTION_HOURS).contains(&retention_hours) {
            return Err(MlError::Wal(format!(
                "retention_hours must be in {MIN_RETENTION_HOURS}..={MAX_RETENTION_HOURS}, got {retention_hours}"
            )));
        }
        let dir = dir.into();
        fs::create_dir_all(&dir)?;

        let mut seg_hours = list_segment_hours(&dir)?;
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
            let (recs, truncated_bytes, valid_end) = recover_segment(&path)?;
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

        Ok((
            Self {
                dir,
                retention_hours,
                buckets,
                active_hour: None,
                active_file: None,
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
        Ok(removed)
    }

    pub fn retention_hours(&self) -> usize {
        self.retention_hours
    }

    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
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

    pub fn segment_path_for_hour(&self, hour_epoch: i64) -> PathBuf {
        segment_path(&self.dir, hour_epoch)
    }
}

/// Online causal per-feed bias recalibrator shrunk toward 0 via `tau_eff`.
#[derive(Debug, Clone)]
pub struct CausalRecalibrator {
    tau_eff: f64,
    offsets: BTreeMap<u32, f64>,
    counts: BTreeMap<u32, usize>,
}

impl Default for CausalRecalibrator {
    fn default() -> Self {
        Self::new(RECALIB_TAU_EFF)
    }
}

impl CausalRecalibrator {
    pub fn new(tau_eff: f64) -> Self {
        let safe_tau = if tau_eff.is_finite() && tau_eff > 0.0 {
            tau_eff
        } else {
            RECALIB_TAU_EFF
        };
        Self {
            tau_eff: safe_tau,
            offsets: BTreeMap::new(),
            counts: BTreeMap::new(),
        }
    }

    /// Fits shrunk per-feed offsets exclusively from `SettledAt`-witnessed records.
    pub fn fit_from_wal(&mut self, wal: &HourlyWal, clock: &dyn Clock) -> usize {
        self.offsets.clear();
        self.counts.clear();
        let mut sums: BTreeMap<u32, (f64, usize)> = BTreeMap::new();
        let eligible = wal.replay_causal(clock);
        let n_used = eligible.len();
        for (_witness, rec) in eligible {
            let entry = sums.entry(rec.feed_id).or_insert((0.0, 0));
            entry.0 += rec.residual;
            entry.1 += 1;
        }
        for (feed_id, (sum, count)) in sums {
            let n = count as f64;
            let raw = sum / n.max(1.0);
            let shrunk = (n / (n + self.tau_eff)) * raw;
            self.offsets.insert(feed_id, shrunk);
            self.counts.insert(feed_id, count);
        }
        n_used
    }

    pub fn offset_for_feed(&self, feed_id: u32) -> f64 {
        self.offsets.get(&feed_id).copied().unwrap_or(0.0)
    }

    pub fn count_for_feed(&self, feed_id: u32) -> usize {
        self.counts.get(&feed_id).copied().unwrap_or(0)
    }
}

fn segment_path(dir: &Path, hour_epoch: i64) -> PathBuf {
    dir.join(format!("wal_hour_{hour_epoch}.seg"))
}

fn list_segment_hours(dir: &Path) -> Result<Vec<i64>> {
    let mut hours = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else {
            continue;
        };
        if let Some(rest) = name
            .strip_prefix("wal_hour_")
            .and_then(|s| s.strip_suffix(".seg"))
            && let Ok(hr) = rest.parse::<i64>()
        {
            hours.push(hr);
        }
    }
    Ok(hours)
}

fn encode_frame(record: &CalibRecord) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(record)?;
    if payload.len() > MAX_FRAME_LEN {
        return Err(MlError::Wal("WAL frame exceeds max size".into()));
    }
    let len_u32 = u32::try_from(payload.len()).map_err(|_| MlError::Overflow("wal frame len"))?;
    let crc = crc32c(&payload);
    let mut buf = Vec::with_capacity(FRAME_HEADER_LEN + payload.len());
    buf.extend_from_slice(&WAL_MAGIC);
    buf.extend_from_slice(&len_u32.to_le_bytes());
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&payload);
    Ok(buf)
}

/// Reads all valid framed records from the start of a segment and truncates
/// any torn write or CRC-corrupted tail in-place.
fn recover_segment(path: &Path) -> Result<(Vec<CalibRecord>, u64, u64)> {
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
        if hdr.get(0..4) != Some(&WAL_MAGIC[..]) {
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
        let rec: CalibRecord = match serde_json::from_slice(payload) {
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
}
