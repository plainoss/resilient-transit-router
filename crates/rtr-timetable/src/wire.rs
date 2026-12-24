//! Compact snapshot delta codec for edge workers + legacy RTRP v1/v2 reader
//! (`feature = "wire"`).
//!
//! Salvaged from `engine/src/rtrp.rs` with zero `unsafe`, zero panics, and
//! `#![deny(clippy::indexing_slicing)]`.
//!
//! Two formats are supported:
//! 1. **RTRD v1/v2 (compact delta frame):**
//!    - v1 (legacy read-only): `b"RTRD" | version(u16=1) | base_gen(u64) | new_gen(u64)
//!      | snapshot_ts(i64) | n_entries(u32) | entries... | crc32_le(u32)`.
//!    - v2 (current): adds `flags(u16)` immediately after `n_entries` carrying
//!      license/provenance bits (e.g. [`RTRD_FLAG_COMMERCIAL_GATED`]) so
//!      control->edge replication cannot silently launder gated overlays as open.
//!
//!    Encodes changed `TripRt` / `StopEventRt` records relative to a base
//!    generation using compact varint/fixed fields — designed for `rtr-edge`
//!    streaming over small payloads without ML dependencies.
//! 2. **Legacy RTRP v1 / v2 reader:** read-only decoder for existing
//!    `b"RTRP"` forecast snapshots (`RTRP_VERSION = 1`, `RTRP_VERSION_V2 = 2`)
//!    for shadow-mode parity checks during the cutover.

#![deny(clippy::indexing_slicing)]

use std::collections::HashMap;

use rtr_core::{COMMERCIAL_GATED_TAG, EpochSec, FeedId, RealtimeState};
use thiserror::Error;

use crate::idx::TripIdx;
use crate::rt_overlay::{FeedRtMeta, RtOverlay, StopEventRt, TripRt};

// ---- Shared wire constants (matching engine/src/rtrp.rs) -----------------

pub const RTRP_MAGIC: [u8; 4] = *b"RTRP";
pub const RTRP_VERSION_V1: u16 = 1;
pub const RTRP_VERSION_V2: u16 = 2;
pub const RTRP_NUM_BINS: usize = 20;
pub const RTRP_RANK_R: usize = 16;
pub const RTRP_HEADER_BYTES: usize = 200;
pub const RTRP_TRIP_ENTRY_BYTES: usize = 12;
pub const RTRP_EVENT_BYTES_V1: usize = 68;
pub const RTRP_EVENT_BYTES_V2: usize = 80;
pub const RTRP_V2_NUM_COMP: usize = 4;
pub const RTRP_D_OBS_MISSING: i16 = i16::MIN;

pub const HEADER_FLAG_COPULA_NU_MASK: u16 = 0x00FF;
pub const HEADER_FLAG_MOLN_SHIFT_M1: u16 = 0x0100;

pub const RTRD_MAGIC: [u8; 4] = *b"RTRD";
pub const RTRD_VERSION_V1: u16 = 1;
pub const RTRD_VERSION_V2: u16 = 2;
pub const RTRD_HEADER_BYTES: usize = 34;
pub const RTRD_HEADER_V2_BYTES: usize = 36;
/// Header flag bit set when the frame contains or derives from `commercial_gated` data.
pub const RTRD_FLAG_COMMERCIAL_GATED: u16 = 0x0001;
/// Mask of all recognized RTRD v2 header flag bits.
pub const RTRD_KNOWN_FLAGS_MASK: u16 = RTRD_FLAG_COMMERCIAL_GATED;

/// Maximum entries accepted from untrusted wire frames (DoS guard).
pub const MAX_WIRE_ENTRIES: u32 = 2_000_000;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WireError {
    #[error("wire buffer too short: {0} bytes")]
    TooShort(usize),

    #[error("bad magic bytes: {0:?}")]
    BadMagic([u8; 4]),

    #[error("unsupported wire version: {0}")]
    UnsupportedVersion(u16),

    #[error("CRC32 mismatch: expected {expected:#010x}, actual {actual:#010x}")]
    CrcMismatch { expected: u32, actual: u32 },

    #[error("size mismatch: expected {expected} bytes, got {actual}")]
    SizeMismatch { expected: usize, actual: usize },

    #[error("invalid grid dimensions: num_bins={num_bins}, rank_r={rank_r}")]
    InvalidGridDims { num_bins: u16, rank_r: u16 },

    #[error("invalid or corrupt record: {0}")]
    InvalidRecord(String),

    #[error("invalid UTF-8 string in string pool")]
    InvalidUtf8,

    #[error("entry count {0} exceeds limit {MAX_WIRE_ENTRIES}")]
    TooManyEntries(u32),

    #[error("commercial_gated RTRD frame rejected by open-only consumer")]
    CommercialGatedRejected,
}

/// Pure-Rust IEEE 802.3 CRC32 (matches `crc32fast` used in legacy `rtrp.rs`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

// ---- Checked little-endian helpers (zero panics / zero indexing) ---------

#[inline]
fn slice_at(bytes: &[u8], off: usize, len: usize) -> Option<&[u8]> {
    let end = off.checked_add(len)?;
    bytes.get(off..end)
}

#[inline]
fn read_u8(bytes: &[u8], off: usize) -> Option<u8> {
    bytes.get(off).copied()
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let arr: [u8; 2] = slice_at(bytes, off, 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

#[inline]
fn read_i16_le(bytes: &[u8], off: usize) -> Option<i16> {
    let arr: [u8; 2] = slice_at(bytes, off, 2)?.try_into().ok()?;
    Some(i16::from_le_bytes(arr))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let arr: [u8; 4] = slice_at(bytes, off, 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

#[inline]
fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    let arr: [u8; 4] = slice_at(bytes, off, 4)?.try_into().ok()?;
    Some(i32::from_le_bytes(arr))
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let arr: [u8; 8] = slice_at(bytes, off, 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

#[inline]
fn read_i64_le(bytes: &[u8], off: usize) -> Option<i64> {
    let arr: [u8; 8] = slice_at(bytes, off, 8)?.try_into().ok()?;
    Some(i64::from_le_bytes(arr))
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> Option<f32> {
    let arr: [u8; 4] = slice_at(bytes, off, 4)?.try_into().ok()?;
    Some(f32::from_le_bytes(arr))
}

// ---- RTRD v1: Compact RtOverlay delta codec ------------------------------

const STATE_SCHEDULED: u8 = 0;
const STATE_DELAYED: u8 = 1;
const STATE_EARLY: u8 = 2;
const STATE_NO_DATA: u8 = 3;
const STATE_CANCELLED: u8 = 4;
const STATE_ADDED: u8 = 5;
const STATE_DUPLICATED: u8 = 6;
const STATE_SKIPPED: u8 = 7;
const STATE_TRACK_CHANGED: u8 = 8;

fn encode_state(s: RealtimeState) -> (u8, i32) {
    match s {
        RealtimeState::Scheduled => (STATE_SCHEDULED, 0),
        RealtimeState::Delayed(d) => (STATE_DELAYED, d),
        RealtimeState::Early(d) => (STATE_EARLY, d),
        RealtimeState::NoData => (STATE_NO_DATA, 0),
        RealtimeState::Cancelled => (STATE_CANCELLED, 0),
        RealtimeState::Added => (STATE_ADDED, 0),
        RealtimeState::Duplicated => (STATE_DUPLICATED, 0),
        RealtimeState::Skipped => (STATE_SKIPPED, 0),
        RealtimeState::TrackChanged => (STATE_TRACK_CHANGED, 0),
    }
}

fn decode_state(tag: u8, delta: i32) -> Result<RealtimeState, WireError> {
    match tag {
        STATE_SCHEDULED => Ok(RealtimeState::Scheduled),
        STATE_DELAYED => {
            if delta < 0 {
                return Err(WireError::InvalidRecord(format!(
                    "Delayed state has negative delta {delta}"
                )));
            }
            Ok(RealtimeState::Delayed(delta))
        }
        STATE_EARLY => {
            if delta > 0 {
                return Err(WireError::InvalidRecord(format!(
                    "Early state has positive delta {delta}"
                )));
            }
            Ok(RealtimeState::Early(delta))
        }
        STATE_NO_DATA => Ok(RealtimeState::NoData),
        STATE_CANCELLED => Ok(RealtimeState::Cancelled),
        STATE_ADDED => Ok(RealtimeState::Added),
        STATE_DUPLICATED => Ok(RealtimeState::Duplicated),
        STATE_SKIPPED => Ok(RealtimeState::Skipped),
        STATE_TRACK_CHANGED => Ok(RealtimeState::TrackChanged),
        other => Err(WireError::InvalidRecord(format!(
            "unknown RealtimeState tag {other}"
        ))),
    }
}

/// One changed trip entry inside a [`RtDeltaFrame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtDeltaEntry {
    pub trip: TripIdx,
    /// `None` means remove trip back to `NoData`.
    pub rt: Option<TripRt>,
}

/// Compact signed-frame delta updating an [`RtOverlay`] from `base_gen` to `new_gen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtDeltaFrame {
    pub base_gen: u64,
    pub new_gen: u64,
    pub snapshot_ts: Option<EpochSec>,
    /// License/provenance header flags (e.g. [`RTRD_FLAG_COMMERCIAL_GATED`]).
    pub flags: u16,
    pub entries: Vec<RtDeltaEntry>,
}

impl RtDeltaFrame {
    /// Returns `true` if [`RTRD_FLAG_COMMERCIAL_GATED`] is set on this frame.
    #[inline]
    pub const fn is_commercial_gated(&self) -> bool {
        (self.flags & RTRD_FLAG_COMMERCIAL_GATED) != 0
    }

    /// Computes the minimal delta from `prev` to `next` (omits unchanged trips),
    /// setting [`RTRD_FLAG_COMMERCIAL_GATED`] if either overlay contains gated data.
    pub fn diff(prev: &RtOverlay, next: &RtOverlay) -> Self {
        let mut entries: Vec<RtDeltaEntry> = Vec::new();
        for (&tidx, nrt) in &next.trips {
            if prev.trips.get(&tidx) != Some(nrt) {
                entries.push(RtDeltaEntry {
                    trip: tidx,
                    rt: Some(nrt.clone()),
                });
            }
        }
        for &tidx in prev.trips.keys() {
            if !next.trips.contains_key(&tidx) {
                entries.push(RtDeltaEntry {
                    trip: tidx,
                    rt: None,
                });
            }
        }
        entries.sort_by_key(|e| e.trip);
        let flags = if prev.contains_commercial_gated() || next.contains_commercial_gated() {
            RTRD_FLAG_COMMERCIAL_GATED
        } else {
            0
        };
        Self {
            base_gen: prev.generation,
            new_gen: next.generation,
            snapshot_ts: next.snapshot_ts,
            flags,
            entries,
        }
    }

    /// Computes an open-only delta, failing with [`WireError::CommercialGatedRejected`]
    /// if either overlay contains `commercial_gated` data.
    pub fn diff_open_only(prev: &RtOverlay, next: &RtOverlay) -> Result<Self, WireError> {
        if prev.contains_commercial_gated() || next.contains_commercial_gated() {
            return Err(WireError::CommercialGatedRejected);
        }
        Ok(Self::diff(prev, next))
    }

    /// Applies this delta onto `overlay` in place, updating `generation` and `snapshot_ts`.
    ///
    /// If this frame carries [`RTRD_FLAG_COMMERCIAL_GATED`] and `overlay` is not yet
    /// tagged gated, a marker [`FeedRtMeta`] is appended so license taint cannot be lost.
    pub fn apply(&self, overlay: &mut RtOverlay) -> Result<(), WireError> {
        if overlay.generation != self.base_gen {
            return Err(WireError::InvalidRecord(format!(
                "base generation mismatch: overlay={}, delta={}",
                overlay.generation, self.base_gen
            )));
        }
        for entry in &self.entries {
            match &entry.rt {
                Some(rt) => {
                    overlay.trips.insert(entry.trip, rt.clone());
                    overlay.mark_trip_present(entry.trip);
                }
                None => {
                    overlay.trips.remove(&entry.trip);
                }
            }
        }
        if self.is_commercial_gated()
            && !overlay.contains_commercial_gated()
            && let Ok(feed_id) = FeedId::new("rtrd_commercial_gated")
        {
            let ts = self.snapshot_ts.unwrap_or_else(|| EpochSec::new(0));
            overlay.feed_meta.push(FeedRtMeta {
                feed_id,
                feed_idx: None,
                feed_timestamp: self.snapshot_ts,
                last_fetched_ts: ts,
                last_entity_change_ts: ts,
                payload_sha256: String::new(),
                entity_count: self.entries.len() as u64,
                matched_trips: self.entries.len() as u64,
                unmatched_entities: 0,
                added_trips: 0,
                cancelled_trips: 0,
                license_tag: Some(COMMERCIAL_GATED_TAG.to_string()),
            });
        }
        overlay.generation = self.new_gen;
        overlay.snapshot_ts = self.snapshot_ts;
        Ok(())
    }

    /// Applies this delta only when both frame and target overlay are open-licensed.
    pub fn apply_open_only(&self, overlay: &mut RtOverlay) -> Result<(), WireError> {
        if self.is_commercial_gated() || overlay.contains_commercial_gated() {
            return Err(WireError::CommercialGatedRejected);
        }
        self.apply(overlay)
    }

    /// Encodes this delta frame as RTRD v2 (with header `flags`) and trailing IEEE CRC32.
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        self.encode_with_flags(self.flags)
    }

    /// Encodes this delta frame ensuring [`RTRD_FLAG_COMMERCIAL_GATED`] is set whenever
    /// `overlay.contains_commercial_gated()` is true (defense in depth).
    pub fn encode_for_overlay(&self, overlay: &RtOverlay) -> Result<Vec<u8>, WireError> {
        let mut flags = self.flags;
        if overlay.contains_commercial_gated() {
            flags |= RTRD_FLAG_COMMERCIAL_GATED;
        }
        self.encode_with_flags(flags)
    }

    /// Encodes this delta frame strictly for open-only consumers, rejecting gated frames.
    pub fn encode_open_only(&self) -> Result<Vec<u8>, WireError> {
        if self.is_commercial_gated() {
            return Err(WireError::CommercialGatedRejected);
        }
        self.encode_with_flags(self.flags)
    }

    fn encode_with_flags(&self, flags: u16) -> Result<Vec<u8>, WireError> {
        if flags & !RTRD_KNOWN_FLAGS_MASK != 0 {
            return Err(WireError::InvalidRecord(format!(
                "unknown RTRD header flags {flags:#06x}"
            )));
        }
        let n_entries =
            u32::try_from(self.entries.len()).map_err(|_| WireError::TooManyEntries(u32::MAX))?;
        let mut buf = Vec::with_capacity(RTRD_HEADER_V2_BYTES + self.entries.len() * 24 + 4);
        buf.extend_from_slice(&RTRD_MAGIC);
        buf.extend_from_slice(&RTRD_VERSION_V2.to_le_bytes());
        buf.extend_from_slice(&self.base_gen.to_le_bytes());
        buf.extend_from_slice(&self.new_gen.to_le_bytes());
        buf.extend_from_slice(
            &self
                .snapshot_ts
                .map_or(i64::MIN, EpochSec::get)
                .to_le_bytes(),
        );
        buf.extend_from_slice(&n_entries.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());

        for e in &self.entries {
            buf.extend_from_slice(&e.trip.0.to_le_bytes());
            match &e.rt {
                None => {
                    buf.push(0); // tombstone
                }
                Some(rt) => {
                    buf.push(1); // upsert
                    let (tag, delta) = encode_state(rt.state);
                    buf.push(tag);
                    buf.extend_from_slice(&delta.to_le_bytes());
                    match rt.trip_delay_sec {
                        Some(d) => {
                            buf.push(1);
                            buf.extend_from_slice(&d.to_le_bytes());
                        }
                        None => buf.push(0),
                    }
                    let n_stops = u16::try_from(rt.stop_events.len()).map_err(|_| {
                        WireError::InvalidRecord("stop_events exceeds u16::MAX".to_string())
                    })?;
                    buf.extend_from_slice(&n_stops.to_le_bytes());
                    for se in &rt.stop_events {
                        let (st_tag, st_delta) = encode_state(se.state);
                        buf.push(st_tag);
                        buf.extend_from_slice(&st_delta.to_le_bytes());
                        let mut flags = 0u8;
                        if se.arr_delay_sec.is_some() {
                            flags |= 1;
                        }
                        if se.dep_delay_sec.is_some() {
                            flags |= 2;
                        }
                        if se.track_changed {
                            flags |= 4;
                        }
                        if se.uncertainty_sec.is_some() {
                            flags |= 8;
                        }
                        buf.push(flags);
                        if let Some(a) = se.arr_delay_sec {
                            buf.extend_from_slice(&a.to_le_bytes());
                        }
                        if let Some(d) = se.dep_delay_sec {
                            buf.extend_from_slice(&d.to_le_bytes());
                        }
                        if let Some(u) = se.uncertainty_sec {
                            buf.extend_from_slice(&u.to_le_bytes());
                        }
                    }
                }
            }
        }

        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    /// Decodes an RTRD v1 (legacy, `flags = 0`) or v2 (with header `flags`) frame,
    /// verifying magic, version, CRC32, flag bits, and all bounds.
    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < RTRD_HEADER_BYTES + 4 {
            return Err(WireError::TooShort(bytes.len()));
        }
        let body_len = bytes.len() - 4;
        let body = slice_at(bytes, 0, body_len).ok_or(WireError::TooShort(bytes.len()))?;
        let expected_crc = read_u32_le(bytes, body_len).ok_or(WireError::TooShort(bytes.len()))?;
        let actual_crc = crc32_ieee(body);
        if expected_crc != actual_crc {
            return Err(WireError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let magic: [u8; 4] = slice_at(body, 0, 4)
            .and_then(|s| s.try_into().ok())
            .ok_or(WireError::TooShort(bytes.len()))?;
        if magic != RTRD_MAGIC {
            return Err(WireError::BadMagic(magic));
        }
        let version = read_u16_le(body, 4).ok_or(WireError::TooShort(bytes.len()))?;
        let (flags, mut off) = match version {
            RTRD_VERSION_V1 => (0u16, RTRD_HEADER_BYTES),
            RTRD_VERSION_V2 => {
                if body.len() < RTRD_HEADER_V2_BYTES {
                    return Err(WireError::TooShort(bytes.len()));
                }
                let f =
                    read_u16_le(body, RTRD_HEADER_BYTES).ok_or(WireError::TooShort(bytes.len()))?;
                if f & !RTRD_KNOWN_FLAGS_MASK != 0 {
                    return Err(WireError::InvalidRecord(format!(
                        "unknown RTRD header flags {f:#06x}"
                    )));
                }
                (f, RTRD_HEADER_V2_BYTES)
            }
            other => return Err(WireError::UnsupportedVersion(other)),
        };
        let base_gen = read_u64_le(body, 6).ok_or(WireError::TooShort(bytes.len()))?;
        let new_gen = read_u64_le(body, 14).ok_or(WireError::TooShort(bytes.len()))?;
        let raw_ts = read_i64_le(body, 22).ok_or(WireError::TooShort(bytes.len()))?;
        let snapshot_ts = (raw_ts != i64::MIN).then_some(EpochSec::new(raw_ts));
        let n_entries = read_u32_le(body, 30).ok_or(WireError::TooShort(bytes.len()))?;
        if n_entries > MAX_WIRE_ENTRIES {
            return Err(WireError::TooManyEntries(n_entries));
        }

        let mut entries = Vec::with_capacity((n_entries as usize).min(4096));
        for _ in 0..n_entries {
            let trip_raw = read_u32_le(body, off).ok_or(WireError::TooShort(bytes.len()))?;
            off = off.checked_add(4).ok_or(WireError::TooShort(bytes.len()))?;
            let kind = read_u8(body, off).ok_or(WireError::TooShort(bytes.len()))?;
            off = off.checked_add(1).ok_or(WireError::TooShort(bytes.len()))?;
            match kind {
                0 => entries.push(RtDeltaEntry {
                    trip: TripIdx(trip_raw),
                    rt: None,
                }),
                1 => {
                    let tag = read_u8(body, off).ok_or(WireError::TooShort(bytes.len()))?;
                    let delta =
                        read_i32_le(body, off + 1).ok_or(WireError::TooShort(bytes.len()))?;
                    let state = decode_state(tag, delta)?;
                    off = off.checked_add(5).ok_or(WireError::TooShort(bytes.len()))?;
                    let has_td = read_u8(body, off).ok_or(WireError::TooShort(bytes.len()))?;
                    off = off.checked_add(1).ok_or(WireError::TooShort(bytes.len()))?;
                    let trip_delay_sec = match has_td {
                        0 => None,
                        1 => {
                            let d =
                                read_i32_le(body, off).ok_or(WireError::TooShort(bytes.len()))?;
                            off = off.checked_add(4).ok_or(WireError::TooShort(bytes.len()))?;
                            Some(d)
                        }
                        other => {
                            return Err(WireError::InvalidRecord(format!(
                                "invalid trip_delay flag {other}"
                            )));
                        }
                    };
                    let n_stops = read_u16_le(body, off).ok_or(WireError::TooShort(bytes.len()))?;
                    off = off.checked_add(2).ok_or(WireError::TooShort(bytes.len()))?;
                    let mut stop_events = Vec::with_capacity((n_stops as usize).min(256));
                    for _ in 0..n_stops {
                        let st_tag = read_u8(body, off).ok_or(WireError::TooShort(bytes.len()))?;
                        let st_delta =
                            read_i32_le(body, off + 1).ok_or(WireError::TooShort(bytes.len()))?;
                        let st_state = decode_state(st_tag, st_delta)?;
                        let flags =
                            read_u8(body, off + 5).ok_or(WireError::TooShort(bytes.len()))?;
                        off = off.checked_add(6).ok_or(WireError::TooShort(bytes.len()))?;
                        let arr_delay_sec = if flags & 1 != 0 {
                            let v =
                                read_i32_le(body, off).ok_or(WireError::TooShort(bytes.len()))?;
                            off = off.checked_add(4).ok_or(WireError::TooShort(bytes.len()))?;
                            Some(v)
                        } else {
                            None
                        };
                        let dep_delay_sec = if flags & 2 != 0 {
                            let v =
                                read_i32_le(body, off).ok_or(WireError::TooShort(bytes.len()))?;
                            off = off.checked_add(4).ok_or(WireError::TooShort(bytes.len()))?;
                            Some(v)
                        } else {
                            None
                        };
                        let uncertainty_sec = if flags & 8 != 0 {
                            let v =
                                read_u32_le(body, off).ok_or(WireError::TooShort(bytes.len()))?;
                            off = off.checked_add(4).ok_or(WireError::TooShort(bytes.len()))?;
                            Some(v)
                        } else {
                            None
                        };
                        stop_events.push(StopEventRt {
                            arr_delay_sec,
                            dep_delay_sec,
                            state: st_state,
                            track_changed: flags & 4 != 0,
                            uncertainty_sec,
                        });
                    }
                    entries.push(RtDeltaEntry {
                        trip: TripIdx(trip_raw),
                        rt: Some(TripRt {
                            trip_delay_sec,
                            state,
                            stop_events,
                            update_ts: snapshot_ts,
                            track_overrides: Vec::new(),
                            ..TripRt::NO_DATA
                        }),
                    });
                }
                other => {
                    return Err(WireError::InvalidRecord(format!(
                        "invalid delta entry kind {other}"
                    )));
                }
            }
        }
        if off != body_len {
            return Err(WireError::SizeMismatch {
                expected: off + 4,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            base_gen,
            new_gen,
            snapshot_ts,
            flags,
            entries,
        })
    }

    /// Decodes an RTRD frame strictly for open-only consumers, rejecting any frame
    /// carrying [`RTRD_FLAG_COMMERCIAL_GATED`].
    pub fn decode_open_only(bytes: &[u8]) -> Result<Self, WireError> {
        let frame = Self::decode(bytes)?;
        if frame.is_commercial_gated() {
            return Err(WireError::CommercialGatedRejected);
        }
        Ok(frame)
    }
}

// ---- Legacy RTRP v1 / v2 read-only decoder -------------------------------

/// One decoded legacy RTRP v1/v2 event record.
#[derive(Debug, Clone, PartialEq)]
pub struct LegacyRtrpEvent {
    pub stop_seq: u16,
    pub flags: u16,
    pub p_cancel: f32,
    /// Present for v1 snapshots; empty for v2 (where `moln` holds parameters).
    pub pmf_q16: Option<[u16; RTRP_NUM_BINS]>,
    /// Present for v2 snapshots (`p_ontime`, `weights`, `mu`, `sigma`).
    pub moln: Option<LegacyRtrpMoln>,
    pub factor_loadings_q8: [i8; RTRP_RANK_R],
    pub d_obs_min: Option<i16>,
    pub overtake_wait_lb_min: u8,
    pub umlauf_wait_lb_min: u8,
}

/// Legacy RTRP v2 4-component MoLN event payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LegacyRtrpMoln {
    pub p_ontime: f32,
    pub weights: [f32; RTRP_V2_NUM_COMP],
    pub mu: [f32; RTRP_V2_NUM_COMP],
    pub sigma: [f32; RTRP_V2_NUM_COMP],
}

/// Decoded read-only view of a legacy `RTRP` v1 or v2 forecast snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct LegacyRtrpSnapshot {
    pub version: u16,
    pub copula_nu: u8,
    pub moln_shift_min: f64,
    pub snapshot_ts: i64,
    pub horizon_end_ts: i64,
    pub bin_edges_hi: [f32; RTRP_NUM_BINS],
    pub bin_centers: [f32; RTRP_NUM_BINS],
    pub events: Vec<LegacyRtrpEvent>,
    /// Map from `trip_id` / `journey_uid` string -> `(ev_start, ev_count)` in `events`.
    pub trip_index: HashMap<String, (usize, usize)>,
}

impl LegacyRtrpSnapshot {
    /// Decodes a legacy RTRP v1 or v2 snapshot safely (CRC32 + strict bounds).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < RTRP_HEADER_BYTES + 4 {
            return Err(WireError::TooShort(bytes.len()));
        }
        let payload_len = bytes.len() - 4;
        let payload = slice_at(bytes, 0, payload_len).ok_or(WireError::TooShort(bytes.len()))?;
        let expected_crc =
            read_u32_le(bytes, payload_len).ok_or(WireError::TooShort(bytes.len()))?;
        let actual_crc = crc32_ieee(payload);
        if expected_crc != actual_crc {
            return Err(WireError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let magic: [u8; 4] = slice_at(payload, 0, 4)
            .and_then(|s| s.try_into().ok())
            .ok_or(WireError::TooShort(bytes.len()))?;
        if magic != RTRP_MAGIC {
            return Err(WireError::BadMagic(magic));
        }
        let version = read_u16_le(payload, 0x04).ok_or(WireError::TooShort(bytes.len()))?;
        if version != RTRP_VERSION_V1 && version != RTRP_VERSION_V2 {
            return Err(WireError::UnsupportedVersion(version));
        }
        let num_bins = read_u16_le(payload, 0x06).ok_or(WireError::TooShort(bytes.len()))?;
        let rank_r = read_u16_le(payload, 0x08).ok_or(WireError::TooShort(bytes.len()))?;
        if num_bins as usize != RTRP_NUM_BINS || rank_r as usize != RTRP_RANK_R {
            return Err(WireError::InvalidGridDims { num_bins, rank_r });
        }
        let header_flags = read_u16_le(payload, 0x0A).ok_or(WireError::TooShort(bytes.len()))?;
        let copula_nu = (header_flags & HEADER_FLAG_COPULA_NU_MASK) as u8;
        let moln_shift_min = if header_flags & HEADER_FLAG_MOLN_SHIFT_M1 != 0 {
            -1.0
        } else {
            0.0
        };
        let n_trips = read_u32_le(payload, 0x0C).ok_or(WireError::TooShort(bytes.len()))?;
        let n_events = read_u32_le(payload, 0x10).ok_or(WireError::TooShort(bytes.len()))?;
        let str_len = read_u32_le(payload, 0x14).ok_or(WireError::TooShort(bytes.len()))? as usize;
        let snapshot_ts = read_i64_le(payload, 0x18).ok_or(WireError::TooShort(bytes.len()))?;
        let horizon_end_ts = read_i64_le(payload, 0x20).ok_or(WireError::TooShort(bytes.len()))?;

        let mut bin_edges_hi = [0.0f32; RTRP_NUM_BINS];
        for (i, slot) in bin_edges_hi.iter_mut().enumerate() {
            *slot = read_f32_le(payload, 0x28 + i * 4).ok_or(WireError::TooShort(bytes.len()))?;
        }
        let mut bin_centers = [0.0f32; RTRP_NUM_BINS];
        for (i, slot) in bin_centers.iter_mut().enumerate() {
            *slot = read_f32_le(payload, 0x78 + i * 4).ok_or(WireError::TooShort(bytes.len()))?;
        }

        let event_stride = if version == RTRP_VERSION_V2 {
            RTRP_EVENT_BYTES_V2
        } else {
            RTRP_EVENT_BYTES_V1
        };
        let trip_bytes = (n_trips as usize)
            .checked_mul(RTRP_TRIP_ENTRY_BYTES)
            .ok_or_else(|| WireError::InvalidRecord("n_trips overflow".to_string()))?;
        let event_bytes = (n_events as usize)
            .checked_mul(event_stride)
            .ok_or_else(|| WireError::InvalidRecord("n_events overflow".to_string()))?;
        let expected_size = RTRP_HEADER_BYTES
            .checked_add(str_len)
            .and_then(|x| x.checked_add(trip_bytes))
            .and_then(|x| x.checked_add(event_bytes))
            .and_then(|x| x.checked_add(4))
            .ok_or_else(|| WireError::InvalidRecord("file size overflow".to_string()))?;
        if bytes.len() != expected_size {
            return Err(WireError::SizeMismatch {
                expected: expected_size,
                actual: bytes.len(),
            });
        }

        let str_start = RTRP_HEADER_BYTES;
        let trip_start = str_start + str_len;
        let event_start = trip_start + trip_bytes;
        let str_pool = slice_at(payload, str_start, str_len)
            .ok_or_else(|| WireError::InvalidRecord("string pool out of bounds".to_string()))?;

        let mut events = Vec::with_capacity((n_events as usize).min(4096));
        for idx in 0..(n_events as usize) {
            let off = event_start + idx * event_stride;
            let p_cancel = read_f32_le(payload, off).ok_or(WireError::TooShort(bytes.len()))?;
            if !p_cancel.is_finite() || !(0.0..=1.0).contains(&p_cancel) {
                return Err(WireError::InvalidRecord(format!(
                    "event {idx} p_cancel={p_cancel} out of [0,1]"
                )));
            }
            if version == RTRP_VERSION_V2 {
                let p_ontime =
                    read_f32_le(payload, off + 0x04).ok_or(WireError::TooShort(bytes.len()))?;
                if !p_ontime.is_finite() || !(0.0..=1.0).contains(&p_ontime) {
                    return Err(WireError::InvalidRecord(format!(
                        "v2 event {idx} p_ontime={p_ontime} out of [0,1]"
                    )));
                }
                let mut weights = [0.0f32; RTRP_V2_NUM_COMP];
                let mut mu = [0.0f32; RTRP_V2_NUM_COMP];
                let mut sigma = [0.0f32; RTRP_V2_NUM_COMP];
                for k in 0..RTRP_V2_NUM_COMP {
                    let wk = read_f32_le(payload, off + 0x08 + k * 4)
                        .ok_or(WireError::TooShort(bytes.len()))?;
                    let mk = read_f32_le(payload, off + 0x18 + k * 4)
                        .ok_or(WireError::TooShort(bytes.len()))?;
                    let sk = read_f32_le(payload, off + 0x28 + k * 4)
                        .ok_or(WireError::TooShort(bytes.len()))?;
                    if !wk.is_finite() || wk < 0.0 || !mk.is_finite() || !sk.is_finite() || sk < 0.0
                    {
                        return Err(WireError::InvalidRecord(format!(
                            "v2 event {idx} comp {k} invalid"
                        )));
                    }
                    if let Some(s) = weights.get_mut(k) {
                        *s = wk;
                    }
                    if let Some(s) = mu.get_mut(k) {
                        *s = mk;
                    }
                    if let Some(s) = sigma.get_mut(k) {
                        *s = sk;
                    }
                }
                let mut factor_loadings_q8 = [0i8; RTRP_RANK_R];
                for (k, slot) in factor_loadings_q8.iter_mut().enumerate() {
                    *slot = read_u8(payload, off + 0x38 + k)
                        .ok_or(WireError::TooShort(bytes.len()))? as i8;
                }
                let stop_seq =
                    read_u16_le(payload, off + 0x48).ok_or(WireError::TooShort(bytes.len()))?;
                let raw_d =
                    read_i16_le(payload, off + 0x4A).ok_or(WireError::TooShort(bytes.len()))?;
                let overtake_wait_lb_min =
                    read_u8(payload, off + 0x4C).ok_or(WireError::TooShort(bytes.len()))?;
                let umlauf_wait_lb_min =
                    read_u8(payload, off + 0x4D).ok_or(WireError::TooShort(bytes.len()))?;
                let flags =
                    read_u16_le(payload, off + 0x4E).ok_or(WireError::TooShort(bytes.len()))?;
                events.push(LegacyRtrpEvent {
                    stop_seq,
                    flags,
                    p_cancel,
                    pmf_q16: None,
                    moln: Some(LegacyRtrpMoln {
                        p_ontime,
                        weights,
                        mu,
                        sigma,
                    }),
                    factor_loadings_q8,
                    d_obs_min: (raw_d != RTRP_D_OBS_MISSING).then_some(raw_d),
                    overtake_wait_lb_min,
                    umlauf_wait_lb_min,
                });
            } else {
                let mut pmf_q16 = [0u16; RTRP_NUM_BINS];
                for (b, slot) in pmf_q16.iter_mut().enumerate() {
                    *slot = read_u16_le(payload, off + 0x04 + b * 2)
                        .ok_or(WireError::TooShort(bytes.len()))?;
                }
                let mut factor_loadings_q8 = [0i8; RTRP_RANK_R];
                for (k, slot) in factor_loadings_q8.iter_mut().enumerate() {
                    *slot = read_u8(payload, off + 0x2C + k)
                        .ok_or(WireError::TooShort(bytes.len()))? as i8;
                }
                let stop_seq =
                    read_u16_le(payload, off + 0x3C).ok_or(WireError::TooShort(bytes.len()))?;
                let raw_d =
                    read_i16_le(payload, off + 0x3E).ok_or(WireError::TooShort(bytes.len()))?;
                let overtake_wait_lb_min =
                    read_u8(payload, off + 0x40).ok_or(WireError::TooShort(bytes.len()))?;
                let umlauf_wait_lb_min =
                    read_u8(payload, off + 0x41).ok_or(WireError::TooShort(bytes.len()))?;
                let flags =
                    read_u16_le(payload, off + 0x42).ok_or(WireError::TooShort(bytes.len()))?;
                events.push(LegacyRtrpEvent {
                    stop_seq,
                    flags,
                    p_cancel,
                    pmf_q16: Some(pmf_q16),
                    moln: None,
                    factor_loadings_q8,
                    d_obs_min: (raw_d != RTRP_D_OBS_MISSING).then_some(raw_d),
                    overtake_wait_lb_min,
                    umlauf_wait_lb_min,
                });
            }
        }

        let mut trip_index = HashMap::with_capacity((n_trips as usize).min(4096));
        for t in 0..(n_trips as usize) {
            let off = trip_start + t * RTRP_TRIP_ENTRY_BYTES;
            let s_off = read_u32_le(payload, off).ok_or(WireError::TooShort(bytes.len()))? as usize;
            let s_len =
                read_u16_le(payload, off + 0x04).ok_or(WireError::TooShort(bytes.len()))? as usize;
            let ev_count =
                read_u16_le(payload, off + 0x06).ok_or(WireError::TooShort(bytes.len()))? as usize;
            let ev_start =
                read_u32_le(payload, off + 0x08).ok_or(WireError::TooShort(bytes.len()))? as usize;
            let key_bytes = slice_at(str_pool, s_off, s_len)
                .ok_or_else(|| WireError::InvalidRecord(format!("trip {t} string OOB")))?;
            let key = std::str::from_utf8(key_bytes)
                .map_err(|_| WireError::InvalidUtf8)?
                .to_string();
            let ev_end = ev_start
                .checked_add(ev_count)
                .ok_or_else(|| WireError::InvalidRecord(format!("trip {t} event overflow")))?;
            if ev_end > events.len() {
                return Err(WireError::InvalidRecord(format!(
                    "trip {t} events [{ev_start}..{ev_end}) out of bounds"
                )));
            }
            trip_index.insert(key, (ev_start, ev_count));
        }

        Ok(Self {
            version,
            copula_nu,
            moln_shift_min,
            snapshot_ts,
            horizon_end_ts,
            bin_edges_hi,
            bin_centers,
            events,
            trip_index,
        })
    }

    /// Looks up all events for a trip id / journey_uid.
    pub fn events_for_trip(&self, key: &str) -> &[LegacyRtrpEvent] {
        let Some(&(start, count)) = self.trip_index.get(key) else {
            return &[];
        };
        let Some(end) = start.checked_add(count) else {
            return &[];
        };
        self.events.get(start..end).unwrap_or(&[])
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_standard_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn delta_codec_roundtrip_and_apply() {
        let mut prev = RtOverlay::empty();
        prev.generation = 1;
        prev.snapshot_ts = Some(EpochSec::new(1000));
        prev.set_trip(
            TripIdx(5),
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: vec![],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: vec![],
                ..TripRt::NO_DATA
            },
        );
        prev.set_trip(
            TripIdx(9),
            TripRt {
                trip_delay_sec: Some(10),
                state: RealtimeState::Delayed(10),
                stop_events: vec![],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: vec![],
                ..TripRt::NO_DATA
            },
        );

        let mut next = prev.clone();
        next.generation = 2;
        next.snapshot_ts = Some(EpochSec::new(1060));
        next.trips.remove(&TripIdx(9));
        next.set_trip(
            TripIdx(12),
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                stop_events: vec![StopEventRt {
                    arr_delay_sec: Some(120),
                    dep_delay_sec: Some(150),
                    state: RealtimeState::Delayed(150),
                    track_changed: true,
                    uncertainty_sec: Some(30),
                }],
                update_ts: Some(EpochSec::new(1060)),
                track_overrides: vec![],
                ..TripRt::NO_DATA
            },
        );

        let delta = RtDeltaFrame::diff(&prev, &next);
        assert_eq!(delta.entries.len(), 2); // Trip 5 unchanged!

        let encoded = delta.encode().unwrap();
        let decoded = RtDeltaFrame::decode(&encoded).unwrap();
        assert_eq!(decoded, delta);

        let mut applied = prev.clone();
        decoded.apply(&mut applied).unwrap();
        assert_eq!(applied.generation, 2);
        assert_eq!(applied.snapshot_ts, Some(EpochSec::new(1060)));
        assert_eq!(applied.trip_state(TripIdx(5)), RealtimeState::Delayed(60));
        assert_eq!(applied.trip_state(TripIdx(9)), RealtimeState::NoData);
        assert_eq!(applied.dep_delay_sec(TripIdx(12), 0), Some(150));
        assert!(applied.stop_event(TripIdx(12), 0).track_changed);

        // Corrupt CRC is rejected cleanly.
        let mut bad = encoded.clone();
        if let Some(last) = bad.last_mut() {
            *last ^= 0xFF;
        }
        assert!(matches!(
            RtDeltaFrame::decode(&bad),
            Err(WireError::CrcMismatch { .. })
        ));

        // Base generation mismatch is rejected.
        assert!(decoded.apply(&mut applied).is_err());
    }

    #[test]
    fn legacy_rtrp_v1_roundtrip() {
        let mut buf = Vec::new();
        let trip_key = b"T_ICE22";
        buf.extend_from_slice(&RTRP_MAGIC);
        buf.extend_from_slice(&RTRP_VERSION_V1.to_le_bytes());
        buf.extend_from_slice(&(RTRP_NUM_BINS as u16).to_le_bytes());
        buf.extend_from_slice(&(RTRP_RANK_R as u16).to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes()); // nu = 8
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_trips
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_events
        buf.extend_from_slice(&(trip_key.len() as u32).to_le_bytes());
        buf.extend_from_slice(&1_766_398_800i64.to_le_bytes()); // snapshot_ts
        buf.extend_from_slice(&1_766_409_600i64.to_le_bytes()); // horizon_end_ts
        for i in 0..RTRP_NUM_BINS {
            buf.extend_from_slice(&(i as f32).to_le_bytes()); // bin_edges_hi
        }
        for i in 0..RTRP_NUM_BINS {
            buf.extend_from_slice(&(i as f32 + 0.5).to_le_bytes()); // bin_centers
        }
        assert_eq!(buf.len(), RTRP_HEADER_BYTES);
        buf.extend_from_slice(trip_key);
        // trip entry (12 bytes)
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(trip_key.len() as u16).to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        // v1 event (68 bytes)
        buf.extend_from_slice(&0.02f32.to_le_bytes()); // p_cancel
        for b in 0..RTRP_NUM_BINS {
            buf.extend_from_slice(&((b as u16) * 100).to_le_bytes());
        }
        for k in 0..RTRP_RANK_R {
            buf.push((k as i8) as u8);
        }
        buf.extend_from_slice(&3u16.to_le_bytes()); // stop_seq
        buf.extend_from_slice(&12i16.to_le_bytes()); // d_obs_min = 12
        buf.push(2); // overtake_wait_lb_min
        buf.push(1); // umlauf_wait_lb_min
        buf.extend_from_slice(&0x000Au16.to_le_bytes()); // flags
        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());

        let snap = LegacyRtrpSnapshot::from_bytes(&buf).unwrap();
        assert_eq!(snap.version, 1);
        assert_eq!(snap.copula_nu, 8);
        let evs = snap.events_for_trip("T_ICE22");
        assert_eq!(evs.len(), 1);
        let ev = evs.first().unwrap();
        assert_eq!(ev.stop_seq, 3);
        assert_eq!(ev.d_obs_min, Some(12));
        assert_eq!(ev.overtake_wait_lb_min, 2);
        assert!(ev.pmf_q16.is_some());
    }

    #[test]
    fn decoders_never_panic_on_malformed_inputs() {
        for sample in [&[][..], b"RTRD", b"RTRP", &[0u8; 256], &[0xFFu8; 300]] {
            let _ = RtDeltaFrame::decode(sample);
            let _ = LegacyRtrpSnapshot::from_bytes(sample);
        }
    }

    #[test]
    fn rtrd_v2_commercial_gated_flag_roundtrip_and_open_only_rejection() {
        let mut prev = RtOverlay::empty();
        prev.generation = 1;
        prev.snapshot_ts = Some(EpochSec::new(1000));

        let mut next = RtOverlay::empty();
        next.generation = 2;
        next.snapshot_ts = Some(EpochSec::new(1060));
        next.feed_meta.push(FeedRtMeta {
            feed_id: FeedId::new("openboards").unwrap(),
            feed_idx: None,
            feed_timestamp: Some(EpochSec::new(1060)),
            last_fetched_ts: EpochSec::new(1060),
            last_entity_change_ts: EpochSec::new(1060),
            payload_sha256: "sha_gated".to_string(),
            entity_count: 1,
            matched_trips: 1,
            unmatched_entities: 0,
            added_trips: 0,
            cancelled_trips: 0,
            license_tag: Some(COMMERCIAL_GATED_TAG.to_string()),
        });
        next.set_trip(
            TripIdx(3),
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1060)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );

        // diff sets FLAG_COMMERCIAL_GATED; diff_open_only rejects.
        assert_eq!(
            RtDeltaFrame::diff_open_only(&prev, &next),
            Err(WireError::CommercialGatedRejected)
        );
        let gated_frame = RtDeltaFrame::diff(&prev, &next);
        assert!(gated_frame.is_commercial_gated());
        assert_eq!(gated_frame.flags, RTRD_FLAG_COMMERCIAL_GATED);

        // encode_open_only rejects gated frame.
        assert_eq!(
            gated_frame.encode_open_only(),
            Err(WireError::CommercialGatedRejected)
        );

        // Defense in depth: encode_for_overlay forces the flag even if cleared.
        let mut forged = gated_frame.clone();
        forged.flags = 0;
        let encoded = forged.encode_for_overlay(&next).unwrap();
        let decoded = RtDeltaFrame::decode(&encoded).unwrap();
        assert!(decoded.is_commercial_gated());
        assert_eq!(decoded.flags, RTRD_FLAG_COMMERCIAL_GATED);

        // Open-only decode strictly rejects commercial_gated frame.
        assert_eq!(
            RtDeltaFrame::decode_open_only(&encoded),
            Err(WireError::CommercialGatedRejected)
        );

        // apply_open_only rejects; apply taints target overlay so license is not lost.
        let mut open_target = RtOverlay::empty();
        open_target.generation = 1;
        assert_eq!(
            decoded.apply_open_only(&mut open_target),
            Err(WireError::CommercialGatedRejected)
        );
        decoded.apply(&mut open_target).unwrap();
        assert!(open_target.contains_commercial_gated());
    }

    #[test]
    fn rtrd_legacy_v1_header_decodes_as_open() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&RTRD_MAGIC);
        buf.extend_from_slice(&RTRD_VERSION_V1.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes()); // base_gen
        buf.extend_from_slice(&11u64.to_le_bytes()); // new_gen
        buf.extend_from_slice(&1_766_398_800i64.to_le_bytes()); // snapshot_ts
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_entries
        assert_eq!(buf.len(), RTRD_HEADER_BYTES);
        buf.extend_from_slice(&7u32.to_le_bytes()); // trip 7
        buf.push(0); // tombstone
        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());

        let decoded = RtDeltaFrame::decode_open_only(&buf).unwrap();
        assert!(!decoded.is_commercial_gated());
        assert_eq!(decoded.flags, 0);
        assert_eq!(decoded.base_gen, 10);
        assert_eq!(decoded.new_gen, 11);
        assert_eq!(decoded.entries.len(), 1);
    }

    #[test]
    fn rtrd_v2_rejects_unknown_flag_bits() {
        let bad_frame = RtDeltaFrame {
            base_gen: 1,
            new_gen: 2,
            snapshot_ts: None,
            flags: 0x0080,
            entries: Vec::new(),
        };
        assert!(matches!(
            bad_frame.encode(),
            Err(WireError::InvalidRecord(_))
        ));

        let mut buf = Vec::new();
        buf.extend_from_slice(&RTRD_MAGIC);
        buf.extend_from_slice(&RTRD_VERSION_V2.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&i64::MIN.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0x0080u16.to_le_bytes());
        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            RtDeltaFrame::decode(&buf),
            Err(WireError::InvalidRecord(_))
        ));
    }
}
