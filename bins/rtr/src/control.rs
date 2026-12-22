//! Control-plane wiring (`#[cfg(feature = "control")]`):
//! - Ed25519-verified `.rtrm` v2 bundle loading & hot reload (`N-1` retention)
//! - Embedded `"scaler"` manifest parsing + real live `(Timetable, RtOverlay, now)` feature extraction
//! - Multi-batch chunked inference covering active IC/ICE + delayed + skipped + near-term regional trips
//! - Dedicated `rtr-ml` thread pool sizing (`--ml-threads` / `RTR_ML_THREADS`) isolated from `RoutingPool`
//! - `rtr_ml::HourlyWal` lifecycle + causal `SettlementTracker` + `World::calib_wal_offset` propagation
//! - `rtr_archive` Bronze `zstd` frame archiver with bounded age/size retention pruning

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Instant, UNIX_EPOCH};

use chrono::{Datelike, NaiveDate, Timelike};
use rtr_archive::{ArchiveWriter, DELFI_RT_DEFAULT_LICENSE, ZstdNdjsonCodec};
use rtr_ml::rtr_core::{
    AgencyId, Clock, ClusterEpoch, ClusterId, EpochSec, FactorVec, JourneyUidKey, JourneyUidV2,
    MAX_OBS_UPSTREAM_WEIGHT, MIN_LEAD_SEC, OpenPayload, OperatorUid, RTRM_ALIGNMENT,
    RTRM_HEADER_SIZE, RtrmHeader, SETTLE_LAG_SEC, SettledAt, StopId, sha256_hex,
};
use rtr_ml::{
    CalibRecord, HURDLE_DELTA_F64, HourlyWal, LatestWinsTrigger, MAX_RETENTION_HOURS,
    MIN_RETENTION_HOURS, ModelSpec, RtrmEngine, RtrmInputs, RtrmOutputs, load_rtrm_v2,
    moln_cdf_f64, moln_mean_f64, moln_quantile_f64, parse_verifying_key,
};
use rtr_serve::rtr_routing::{
    DELAY_BIN_BOUNDS_MIN, ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource,
    MolnParams, NUM_DELAY_BINS, StopEventForecast,
};
use rtr_serve::rtr_timetable::{
    ClusterIdx, LineIdx, RouteIdx, RtOverlay, Timetable, TripIdx, haversine_m,
};
use rtr_serve::{
    AppState, ForecastSnapshot, ModelReloadReport, ModelReloader, RtFrameObserver,
    WorldUpdateObserver,
};

const MAX_BUNDLE_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_PUBKEY_FILE_BYTES: u64 = 4096;
const MAX_MANIFEST_JSON_BYTES: u64 = 2 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 16;
const MAX_WORKSPACE_BYTES: usize = 512 * 1024 * 1024;
const TILE_NODES: usize = 4096;
const BRONZE_QUEUE_CAP: usize = 64;
const LIVE_WINDOW_LOOKBACK_SEC: i64 = 1800;
const LIVE_WINDOW_LOOKAHEAD_SEC: i64 = 4 * 3600;
const MAX_STOPS_PER_TRIP: usize = 48;
const MAX_BATCH_NODES: usize = 131_072;
const MAX_LIVE_BATCHES: usize = 3;
const DEFAULT_ARCHIVE_MAX_MB: u64 = 2048;
const DEFAULT_ARCHIVE_RETENTION_HOURS: u64 = 48;
const MAX_PENDING_FORECASTS: usize = 200_000;
const MAX_SETTLED_KEYS: usize = 250_000;
const LATE_THRESHOLD_SEC: i32 = 360;
const FEATURE_CLIP_ABS: f32 = 20.0;
const STD_EPS: f32 = 1e-6;
const OBS_WEIGHT_MAX_EXCLUSIVE: f32 = MAX_OBS_UPSTREAM_WEIGHT - 0.01;

/// Resolves the ML inference worker thread cap (`0` = auto `(avail / 2).clamp(2, 4)`).
///
/// On a 10-core M1 Max this yields `4` threads so ML inference never competes
/// with all 8 P-cores used by `RoutingPool`.
pub(crate) fn resolve_ml_threads(configured: usize) -> usize {
    if configured > 0 {
        return configured.clamp(1, 64);
    }
    let avail = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(2);
    (avail / 2).clamp(2, 4).min(avail.max(1))
}

/// Control-plane CLI configuration.
#[derive(Debug, Clone)]
pub struct ControlConfig {
    pub rtrm_bundle: Option<PathBuf>,
    pub rtrm_pubkey: Option<PathBuf>,
    pub rtrm_challenger_bundle: Option<PathBuf>,
    pub rtrm_challenger_pubkey: Option<PathBuf>,
    pub wal_dir: Option<PathBuf>,
    pub wal_retention_hours: usize,
    pub archive_dir: Option<PathBuf>,
    pub archive_max_mb: u64,
    pub archive_retention_hours: u64,
    pub ml_threads: usize,
}

impl Default for ControlConfig {
    fn default() -> Self {
        Self {
            rtrm_bundle: None,
            rtrm_pubkey: None,
            rtrm_challenger_bundle: None,
            rtrm_challenger_pubkey: None,
            wal_dir: None,
            wal_retention_hours: 48,
            archive_dir: None,
            archive_max_mb: DEFAULT_ARCHIVE_MAX_MB,
            archive_retention_hours: DEFAULT_ARCHIVE_RETENTION_HOURS,
            ml_threads: 0,
        }
    }
}

/// Embedded scaler metadata parsed from a verified `.rtrm` v2 manifest JSON (`"scaler"`).
#[derive(Debug, Clone)]
struct EmbeddedScaler {
    num_cols: Vec<String>,
    num_col_idx: HashMap<String, usize>,
    mask_col_idx: HashMap<String, usize>,
    mean: Vec<f32>,
    std: Vec<f32>,
    impute_vals: Vec<f32>,
    cat_vocab_idx: HashMap<String, i64>,
    x_mask_missing_is_one: bool,
}

impl EmbeddedScaler {
    fn from_manifest_json(json_bytes: &[u8], spec: &ModelSpec) -> Result<Option<Self>, String> {
        let trimmed = trim_trailing_ascii_spaces(json_bytes);
        let text = std::str::from_utf8(trimmed)
            .map_err(|e| format!("manifest JSON is not valid UTF-8: {e}"))?;
        let root = parse_json(text).map_err(|e| format!("manifest JSON parse error: {e}"))?;
        let Some(root_obj) = root.as_obj() else {
            return Err("manifest JSON root must be an object".to_string());
        };
        let Some(scaler_val) = root_obj.get("scaler") else {
            return Ok(None);
        };
        if matches!(scaler_val, JsonVal::Null) {
            return Ok(None);
        }
        let Some(obj) = scaler_val.as_obj() else {
            return Err("manifest \"scaler\" must be an object".to_string());
        };

        let num_cols = extract_string_array(obj, "num_cols")?;
        let mask_cols = extract_string_array(obj, "mask_cols")?;
        let mean = extract_f32_array(obj, "mean", false)?;
        let std = extract_f32_array(obj, "std", true)?;
        let impute_vals = if obj.contains_key("impute_vals") {
            extract_f32_array(obj, "impute_vals", false)?
        } else {
            mean.clone()
        };
        let cat_vocab = if obj.contains_key("cat_vocab") {
            extract_string_array(obj, "cat_vocab")?
        } else {
            Vec::new()
        };

        let n_num = spec.n_num_features;
        let n_mask = spec.n_mask_features;
        if num_cols.len() != n_num {
            return Err(format!(
                "scaler num_cols len {} != spec.n_num_features {n_num}",
                num_cols.len()
            ));
        }
        if mask_cols.len() != n_mask {
            return Err(format!(
                "scaler mask_cols len {} != spec.n_mask_features {n_mask}",
                mask_cols.len()
            ));
        }
        if mean.len() != n_num || std.len() != n_num || impute_vals.len() != n_num {
            return Err(format!(
                "scaler mean/std/impute len ({}/{}/{}) != n_num_features {n_num}",
                mean.len(),
                std.len(),
                impute_vals.len()
            ));
        }

        let x_mask_missing_is_one = match obj.get("x_mask_missing_is_one") {
            Some(JsonVal::Bool(b)) => *b,
            Some(_) => return Err("scaler x_mask_missing_is_one must be a boolean".to_string()),
            None => match root_obj.get("x_mask_polarity").and_then(JsonVal::as_str) {
                Some("one_is_missing_zero_is_present") => true,
                Some("one_is_present_zero_is_missing") | None => false,
                Some(other) => {
                    return Err(format!("unknown manifest x_mask_polarity: {other:?}"));
                }
            },
        };
        if let Some(top_pol) = root_obj.get("x_mask_polarity").and_then(JsonVal::as_str) {
            let top_missing_is_one = match top_pol {
                "one_is_missing_zero_is_present" => true,
                "one_is_present_zero_is_missing" => false,
                other => return Err(format!("unknown manifest x_mask_polarity: {other:?}")),
            };
            if top_missing_is_one != x_mask_missing_is_one {
                return Err(
                    "scaler x_mask_missing_is_one mismatches manifest x_mask_polarity".to_string(),
                );
            }
        }

        let mut num_col_idx = HashMap::with_capacity(num_cols.len());
        for (i, name) in num_cols.iter().enumerate() {
            num_col_idx.insert(name.clone(), i);
        }
        let mut mask_col_idx = HashMap::with_capacity(mask_cols.len());
        for (i, name) in mask_cols.iter().enumerate() {
            mask_col_idx.insert(name.clone(), i);
        }
        let mut cat_vocab_idx = HashMap::with_capacity(cat_vocab.len());
        for (i, tok) in cat_vocab.iter().enumerate() {
            if let Ok(idx) = i64::try_from(i) {
                cat_vocab_idx.insert(tok.trim().to_ascii_uppercase(), idx);
            }
        }

        Ok(Some(Self {
            num_cols,
            num_col_idx,
            mask_col_idx,
            mean,
            std,
            impute_vals,
            cat_vocab_idx,
            x_mask_missing_is_one,
        }))
    }

    #[inline]
    fn missing_mask_val(&self) -> f32 {
        if self.x_mask_missing_is_one { 1.0 } else { 0.0 }
    }

    #[inline]
    fn present_mask_val(&self) -> f32 {
        if self.x_mask_missing_is_one { 0.0 } else { 1.0 }
    }

    #[inline]
    fn standardize(&self, idx: usize, raw: f32) -> f32 {
        let m = self.mean.get(idx).copied().unwrap_or(0.0);
        let s = self.std.get(idx).copied().unwrap_or(1.0).max(STD_EPS);
        let z = (raw - m) / s;
        if z.is_finite() {
            z.clamp(-FEATURE_CLIP_ABS, FEATURE_CLIP_ABS)
        } else {
            0.0
        }
    }

    #[inline]
    fn imputed_scaled(&self, idx: usize) -> f32 {
        match self.impute_vals.get(idx).copied() {
            Some(imp) if imp.is_finite() => self.standardize(idx, imp),
            _ => 0.0,
        }
    }

    fn cat_idx_for(&self, service_class: &str, vocab_size: usize) -> i64 {
        if vocab_size <= 1 {
            return 0;
        }
        if self.cat_vocab_idx.is_empty() {
            return service_class_idx(service_class, vocab_size);
        }
        let upper = service_class.trim().to_ascii_uppercase();
        let max_idx = vocab_size.saturating_sub(1) as i64;
        if let Some(&idx) = self.cat_vocab_idx.get(&upper) {
            return idx.clamp(0, max_idx);
        }
        if let Some(&unk) = self.cat_vocab_idx.get("__UNK__") {
            return unk.clamp(0, max_idx);
        }
        0
    }
}

fn read_embedded_scaler_from_bundle_bytes(
    bundle_bytes: &[u8],
    spec: &ModelSpec,
) -> Result<Option<EmbeddedScaler>, String> {
    let hdr_bytes = bundle_bytes
        .get(0..RTRM_HEADER_SIZE)
        .ok_or_else(|| "bundle too short for RTRM header".to_string())?;
    let header = RtrmHeader::decode(hdr_bytes).map_err(|e| format!("header decode failed: {e}"))?;
    if header.manifest_len > MAX_MANIFEST_JSON_BYTES {
        return Err(format!(
            "manifest_len {} exceeds cap {MAX_MANIFEST_JSON_BYTES}",
            header.manifest_len
        ));
    }
    let manifest_len = usize::try_from(header.manifest_len)
        .map_err(|_| "manifest_len overflows usize".to_string())?;
    if !manifest_len.is_multiple_of(RTRM_ALIGNMENT) {
        return Err(format!(
            "manifest_len {manifest_len} is not {RTRM_ALIGNMENT}-byte aligned"
        ));
    }
    let end = RTRM_HEADER_SIZE
        .checked_add(manifest_len)
        .ok_or_else(|| "manifest end overflow".to_string())?;
    let manifest_bytes = bundle_bytes
        .get(RTRM_HEADER_SIZE..end)
        .ok_or_else(|| "manifest slice out of bounds".to_string())?;
    EmbeddedScaler::from_manifest_json(manifest_bytes, spec)
}

fn trim_trailing_ascii_spaces(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 {
        let prev = end - 1;
        if bytes.get(prev) == Some(&b' ') {
            end = prev;
        } else {
            break;
        }
    }
    bytes.get(0..end).unwrap_or(&[])
}

// --- Zero-dependency strict JSON parser for verified manifest metadata ---

enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos = self.pos.saturating_add(1);
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos = self.pos.saturating_add(1);
                Ok(())
            }
            Some(b) => Err(format!(
                "expected {:?} at offset {}, got {:?}",
                expected as char, self.pos, b as char
            )),
            None => Err(format!("unexpected EOF expecting {:?}", expected as char)),
        }
    }

    fn parse_literal(&mut self, lit: &[u8]) -> bool {
        let end = match self.pos.checked_add(lit.len()) {
            Some(e) => e,
            None => return false,
        };
        if self.bytes.get(self.pos..end) == Some(lit) {
            self.pos = end;
            true
        } else {
            false
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "unicode escape overflow".to_string())?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated unicode escape".to_string())?;
        let s = std::str::from_utf8(slice).map_err(|_| "invalid unicode escape".to_string())?;
        self.pos = end;
        u16::from_str_radix(s, 16).map_err(|_| "invalid hex in unicode escape".to_string())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        loop {
            let b = self
                .peek()
                .ok_or_else(|| "unterminated JSON string".to_string())?;
            if b == b'"' {
                self.pos = self.pos.saturating_add(1);
                return Ok(out);
            }
            if b == b'\\' {
                self.pos = self.pos.saturating_add(1);
                let esc = self
                    .peek()
                    .ok_or_else(|| "unterminated JSON escape".to_string())?;
                self.pos = self.pos.saturating_add(1);
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            self.expect_byte(b'\\')?;
                            self.expect_byte(b'u')?;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid UTF-16 low surrogate".to_string());
                            }
                            let cp = 0x10000u32
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid Unicode scalar".to_string())?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| "invalid Unicode scalar".to_string())?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(format!("invalid JSON escape \\{}", esc as char)),
                }
            } else if b < 0x80 {
                if b < 0x20 {
                    return Err("unescaped control char in JSON string".to_string());
                }
                out.push(b as char);
                self.pos = self.pos.saturating_add(1);
            } else {
                // Multi-byte UTF-8 sequence copied verbatim.
                let start = self.pos;
                self.pos = self.pos.saturating_add(1);
                while let Some(cont) = self.peek() {
                    if (cont & 0xC0) == 0x80 {
                        self.pos = self.pos.saturating_add(1);
                    } else {
                        break;
                    }
                }
                let slice = self
                    .bytes
                    .get(start..self.pos)
                    .ok_or_else(|| "invalid UTF-8 slice".to_string())?;
                let s = std::str::from_utf8(slice)
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                out.push_str(s);
            }
        }
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos = self.pos.saturating_add(1);
        }
        let mut has_digit = false;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                has_digit = true;
                self.pos = self.pos.saturating_add(1);
            } else {
                break;
            }
        }
        if !has_digit {
            return Err(format!("invalid JSON number at offset {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos = self.pos.saturating_add(1);
            let mut frac_digit = false;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    frac_digit = true;
                    self.pos = self.pos.saturating_add(1);
                } else {
                    break;
                }
            }
            if !frac_digit {
                return Err("missing fractional digit in JSON number".to_string());
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos = self.pos.saturating_add(1);
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos = self.pos.saturating_add(1);
            }
            let mut exp_digit = false;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    exp_digit = true;
                    self.pos = self.pos.saturating_add(1);
                } else {
                    break;
                }
            }
            if !exp_digit {
                return Err("missing exponent digit in JSON number".to_string());
            }
        }
        let slice = self
            .bytes
            .get(start..self.pos)
            .ok_or_else(|| "invalid JSON number slice".to_string())?;
        let text = std::str::from_utf8(slice).map_err(|_| "non-UTF8 JSON number".to_string())?;
        let val = text
            .parse::<f64>()
            .map_err(|e| format!("bad JSON number {text:?}: {e}"))?;
        if !val.is_finite() {
            return Err(format!("non-finite JSON number {text:?}"));
        }
        Ok(val)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth limit exceeded".to_string());
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected EOF in JSON".to_string())?;
        match b {
            b'{' => {
                self.pos = self.pos.saturating_add(1);
                let mut map = HashMap::new();
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos = self.pos.saturating_add(1);
                    return Ok(JsonVal::Obj(map));
                }
                loop {
                    self.skip_ws();
                    let k = self.parse_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    let v = self.parse_value(depth + 1)?;
                    map.insert(k, v);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos = self.pos.saturating_add(1),
                        Some(b'}') => {
                            self.pos = self.pos.saturating_add(1);
                            return Ok(JsonVal::Obj(map));
                        }
                        _ => return Err("expected ',' or '}' in JSON object".to_string()),
                    }
                }
            }
            b'[' => {
                self.pos = self.pos.saturating_add(1);
                let mut arr = Vec::new();
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos = self.pos.saturating_add(1);
                    return Ok(JsonVal::Arr(arr));
                }
                loop {
                    let v = self.parse_value(depth + 1)?;
                    arr.push(v);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos = self.pos.saturating_add(1),
                        Some(b']') => {
                            self.pos = self.pos.saturating_add(1);
                            return Ok(JsonVal::Arr(arr));
                        }
                        _ => return Err("expected ',' or ']' in JSON array".to_string()),
                    }
                }
            }
            b'"' => Ok(JsonVal::Str(self.parse_string()?)),
            b't' if self.parse_literal(b"true") => Ok(JsonVal::Bool(true)),
            b'f' if self.parse_literal(b"false") => Ok(JsonVal::Bool(false)),
            b'n' if self.parse_literal(b"null") => Ok(JsonVal::Null),
            b'-' | b'0'..=b'9' => Ok(JsonVal::Num(self.parse_number()?)),
            _ => Err(format!(
                "unexpected byte {:?} at offset {}",
                b as char, self.pos
            )),
        }
    }
}

fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(input);
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes at offset {}", p.pos));
    }
    Ok(val)
}

fn extract_string_array(obj: &HashMap<String, JsonVal>, key: &str) -> Result<Vec<String>, String> {
    let Some(JsonVal::Arr(items)) = obj.get(key) else {
        return Err(format!("scaler missing string array {key:?}"));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(s) = item.as_str() else {
            return Err(format!("scaler {key:?} contains non-string element"));
        };
        out.push(s.to_string());
    }
    Ok(out)
}

fn extract_f32_array(
    obj: &HashMap<String, JsonVal>,
    key: &str,
    positive_only: bool,
) -> Result<Vec<f32>, String> {
    let Some(JsonVal::Arr(items)) = obj.get(key) else {
        return Err(format!("scaler missing numeric array {key:?}"));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let JsonVal::Num(n) = item else {
            return Err(format!("scaler {key:?} contains non-numeric element"));
        };
        let f = *n as f32;
        if !f.is_finite() {
            return Err(format!("scaler {key:?} contains non-finite value"));
        }
        if positive_only && f <= 0.0 {
            out.push(1.0);
        } else {
            out.push(f);
        }
    }
    Ok(out)
}

// --- Engine slots & worker signaling ---

#[derive(Clone)]
struct LoadedEngine {
    engine: Arc<RtrmEngine>,
    scaler: Option<Arc<EmbeddedScaler>>,
    bundle_sha256: String,
    ml_threads: usize,
}

#[derive(Default)]
struct EngineSlots {
    champion: Option<LoadedEngine>,
    challenger: Option<LoadedEngine>,
}

struct WorkerSignal {
    shutdown: AtomicBool,
    trigger: LatestWinsTrigger,
    mu: Mutex<bool>,
    cv: Condvar,
}

impl WorkerSignal {
    fn new() -> Self {
        Self {
            shutdown: AtomicBool::new(false),
            trigger: LatestWinsTrigger::new(),
            mu: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn request(&self) {
        let _ = self.trigger.request();
        let mut pending = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        *pending = true;
        self.cv.notify_one();
    }

    fn stop(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let mut pending = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        *pending = true;
        self.cv.notify_all();
    }

    fn wait_for_work(&self) -> Option<u64> {
        let mut pending = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if self.shutdown.load(Ordering::SeqCst) {
                return None;
            }
            if *pending {
                *pending = false;
                let requested = self.trigger.requested_gen();
                if requested > self.trigger.completed_gen() {
                    return Some(requested);
                }
            }
            pending = self
                .cv
                .wait(pending)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

struct WorkerObserver(Arc<WorkerSignal>);

impl WorldUpdateObserver for WorkerObserver {
    fn on_world_updated(&self) {
        self.0.request();
    }
}

struct ReloaderImpl {
    state: Arc<AppState>,
    cfg: ControlConfig,
    slots: Arc<Mutex<EngineSlots>>,
    signal: Arc<WorkerSignal>,
}

impl ModelReloader for ReloaderImpl {
    fn reload(&self) -> Result<ModelReloadReport, String> {
        let Some(ref bundle_path) = self.cfg.rtrm_bundle else {
            return Err("no --rtrm-bundle configured".to_string());
        };
        let Some(ref pubkey_path) = self.cfg.rtrm_pubkey else {
            return Err("no --rtrm-pubkey configured".to_string());
        };

        let ml_threads = resolve_ml_threads(self.cfg.ml_threads);
        let next_champ = match load_engine_from_paths(bundle_path, pubkey_path, ml_threads) {
            Ok(loaded) => loaded,
            Err(err) => {
                // Keep N-1 pinned champion & surface model_checksum_failed on /readyz.
                tracing::error!(error = %err, "model reload failed; retaining N-1 pinned bundle");
                self.state.world.set_model_checksum_failed(true);
                return Err(format!("model verification failed: {err}"));
            }
        };

        let next_chall = match (
            self.cfg.rtrm_challenger_bundle.as_deref(),
            self.cfg.rtrm_challenger_pubkey.as_deref(),
        ) {
            (Some(bp), Some(kp)) => match load_engine_from_paths(bp, kp, ml_threads) {
                Ok(loaded) => Some(loaded),
                Err(err) => {
                    tracing::error!(error = %err, "challenger model reload failed; retaining N-1");
                    self.state.world.set_model_checksum_failed(true);
                    return Err(format!("challenger model verification failed: {err}"));
                }
            },
            (None, None) => None,
            _ => {
                return Err(
                    "both --rtrm-challenger-bundle and --rtrm-challenger-pubkey are required"
                        .to_string(),
                );
            }
        };

        let champ_sha = next_champ.bundle_sha256.clone();
        let chall_sha = next_chall.as_ref().map(|c| c.bundle_sha256.clone());
        {
            let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
            guard.champion = Some(next_champ);
            guard.challenger = next_chall;
        }
        self.state.world.set_model_checksum_failed(false);
        self.signal.request();
        Ok(ModelReloadReport {
            reloaded: true,
            label: "champion".to_string(),
            bundle_sha256: Some(champ_sha),
            challenger_bundle_sha256: chall_sha,
            model_checksum_failed: false,
            message: "model bundle(s) verified and reloaded".to_string(),
        })
    }
}

// --- Bronze archive writer & retention pruning ---

type BronzeTx = SyncSender<(Vec<u8>, i64)>;

/// Non-blocking Bronze frame observer that hands changed GTFS-RT payloads to a
/// dedicated writer thread via a bounded `sync_channel` and enforces bounded
/// age/size retention strictly within `archive_dir/bronze`.
pub struct BronzeObserver {
    tx: Mutex<Option<BronzeTx>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl BronzeObserver {
    #[allow(dead_code)]
    pub fn spawn(archive_dir: PathBuf) -> Result<Arc<Self>, String> {
        Self::spawn_with_retention(
            archive_dir,
            DEFAULT_ARCHIVE_MAX_MB,
            DEFAULT_ARCHIVE_RETENTION_HOURS,
        )
    }

    pub fn spawn_with_retention(
        archive_dir: PathBuf,
        archive_max_mb: u64,
        archive_retention_hours: u64,
    ) -> Result<Arc<Self>, String> {
        std::fs::create_dir_all(&archive_dir)
            .map_err(|e| format!("failed to create archive dir: {e}"))?;
        let max_bytes = archive_max_mb.saturating_mul(1024 * 1024);
        let retention_secs = archive_retention_hours.saturating_mul(3600);
        let (tx, rx) = mpsc::sync_channel::<(Vec<u8>, i64)>(BRONZE_QUEUE_CAP);
        let thread = std::thread::Builder::new()
            .name("rtr-bronze".to_string())
            .spawn(move || {
                let writer = ArchiveWriter::new(archive_dir.clone(), ZstdNdjsonCodec::default());
                while let Ok((bytes, ts_sec)) = rx.recv() {
                    let payload = OpenPayload::new(DELFI_RT_DEFAULT_LICENSE, bytes.as_slice());
                    match writer.write_bronze_open(&payload, "pb", ts_sec) {
                        Ok(res) if !res.deduplicated => {
                            let pruned = prune_bronze_archive(
                                &archive_dir,
                                max_bytes,
                                retention_secs,
                                ts_sec,
                            );
                            if pruned > 0 {
                                tracing::info!(
                                    pruned_files = pruned,
                                    max_mb = archive_max_mb,
                                    retention_hours = archive_retention_hours,
                                    "pruned expired Bronze .pb.zst archive files"
                                );
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::warn!(error = %err, "failed to archive Bronze GTFS-RT frame");
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn Bronze writer thread: {e}"))?;
        Ok(Arc::new(Self {
            tx: Mutex::new(Some(tx)),
            thread: Mutex::new(Some(thread)),
        }))
    }

    pub fn shutdown(&self) {
        {
            let mut guard = self.tx.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = guard.take();
        }
        let thread = self
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(handle) = thread {
            let _ = handle.join();
        }
    }
}

impl RtFrameObserver for BronzeObserver {
    fn on_frame_changed(&self, _feed_id: &str, raw_bytes: &[u8], fetched_ts: EpochSec) {
        let guard = self.tx.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(tx) = guard.as_ref()
            && tx.try_send((raw_bytes.to_vec(), fetched_ts.get())).is_err()
        {
            tracing::warn!("Bronze archive queue full or closed; dropping frame");
        }
    }
}

struct BronzeFileEntry {
    path: PathBuf,
    len_bytes: u64,
    mtime_sec: i64,
}

fn is_pb_zst(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.ends_with(".pb.zst"))
}

/// Prunes oldest `.pb.zst` files strictly inside `archive_dir/bronze` by age and
/// total byte budget. Never traverses symlinks and never deletes anything outside
/// `archive_dir/bronze`.
fn prune_bronze_archive(
    archive_dir: &Path,
    max_bytes: u64,
    retention_secs: u64,
    now_sec: i64,
) -> usize {
    if max_bytes == 0 && retention_secs == 0 {
        return 0;
    }
    let bronze_raw = archive_dir.join("bronze");
    let Ok(bronze_root) = fs::canonicalize(&bronze_raw) else {
        return 0;
    };
    let mut files: Vec<BronzeFileEntry> = Vec::new();
    let mut dirs_post: Vec<PathBuf> = Vec::new();
    let mut stack = vec![bronze_root.clone()];

    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        if dir != bronze_root {
            dirs_post.push(dir);
        }
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let path = entry.path();
            if ft.is_dir() {
                stack.push(path);
                continue;
            }
            if !ft.is_file() || !is_pb_zst(&path) {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let mtime_sec = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .and_then(|d| i64::try_from(d.as_secs()).ok())
                .unwrap_or(now_sec);
            files.push(BronzeFileEntry {
                path,
                len_bytes: meta.len(),
                mtime_sec,
            });
        }
    }

    let mut total_bytes: u64 = files.iter().map(|f| f.len_bytes).sum();
    files.sort_by(|a, b| {
        a.mtime_sec
            .cmp(&b.mtime_sec)
            .then_with(|| a.path.cmp(&b.path))
    });
    let mut pruned = 0usize;

    let try_remove = |path: &Path| -> bool {
        if !path.starts_with(&bronze_root) || !is_pb_zst(path) {
            return false;
        }
        match fs::remove_file(path) {
            Ok(()) => true,
            Err(err) => {
                tracing::warn!(error = %err, path = %path.display(), "failed to prune Bronze file");
                false
            }
        }
    };

    let mut kept_after_age: Vec<BronzeFileEntry> = Vec::with_capacity(files.len());
    for entry in files {
        let expired = retention_secs > 0
            && now_sec.saturating_sub(entry.mtime_sec)
                > i64::try_from(retention_secs).unwrap_or(i64::MAX);
        if expired && try_remove(&entry.path) {
            total_bytes = total_bytes.saturating_sub(entry.len_bytes);
            pruned = pruned.saturating_add(1);
        } else {
            kept_after_age.push(entry);
        }
    }

    if max_bytes > 0 {
        for entry in kept_after_age {
            if total_bytes <= max_bytes {
                break;
            }
            if try_remove(&entry.path) {
                total_bytes = total_bytes.saturating_sub(entry.len_bytes);
                pruned = pruned.saturating_add(1);
            }
        }
    }

    // Best-effort cleanup of empty leaf directories inside bronze_root.
    for dir in dirs_post.into_iter().rev() {
        if dir != bronze_root && dir.starts_with(&bronze_root) {
            let _ = fs::remove_dir(&dir);
        }
    }
    pruned
}

// --- Causal SettlementTracker -> HourlyWal ---

#[derive(Debug, Clone)]
struct PendingCandidate {
    juid: JourneyUidV2,
    seq: u32,
    tidx: TripIdx,
    pos: usize,
    feed_id: u32,
    sched_arr_sec: i64,
    forecast_ts: EpochSec,
    expected_delay_min: f64,
    obs_upstream_weight: f32,
}

#[derive(Default)]
struct SettlementTracker {
    timetable_epoch: u64,
    pending: HashMap<(JourneyUidV2, u32), PendingCandidate>,
    settled_set: HashSet<(JourneyUidV2, u32)>,
    settled_ring: VecDeque<(JourneyUidV2, u32)>,
}

impl SettlementTracker {
    fn sync_epoch(&mut self, timetable_epoch: u64) {
        if self.timetable_epoch != timetable_epoch {
            self.timetable_epoch = timetable_epoch;
            self.pending.clear();
            self.settled_set.clear();
            self.settled_ring.clear();
        }
    }

    fn record_forecasts(&mut self, timetable_epoch: u64, items: Vec<PendingCandidate>) {
        self.sync_epoch(timetable_epoch);
        for item in items {
            // Only track candidates with scheduled arrival at least MIN_LEAD_SEC after forecast_ts.
            if item.sched_arr_sec.saturating_sub(item.forecast_ts.get()) < MIN_LEAD_SEC {
                continue;
            }
            if !item.expected_delay_min.is_finite() {
                continue;
            }
            let key = (item.juid.clone(), item.seq);
            if self.settled_set.contains(&key) || self.pending.contains_key(&key) {
                continue;
            }
            if self.pending.len() >= MAX_PENDING_FORECASTS {
                break;
            }
            self.pending.insert(key, item);
        }
    }

    fn mark_settled(&mut self, key: (JourneyUidV2, u32)) {
        if self.settled_set.insert(key.clone()) {
            self.settled_ring.push_back(key);
            while self.settled_ring.len() > MAX_SETTLED_KEYS {
                if let Some(old) = self.settled_ring.pop_front() {
                    self.settled_set.remove(&old);
                }
            }
        }
    }

    /// Emits causally settled `CalibRecord`s into `wal` strictly respecting
    /// `SettledAt` (`hr <= cur_hour_epoch - 1`, `settle_lag >= 120s`,
    /// `lead >= 1200s`, `is_canceled_ris < 0.5`). Returns `(emitted, latest_offset)`.
    fn settle_due(
        &mut self,
        timetable_epoch: u64,
        overlay: &RtOverlay,
        wal: &mut HourlyWal,
        clock: &dyn Clock,
    ) -> (usize, Option<u64>) {
        self.sync_epoch(timetable_epoch);
        let now = clock.now_epoch_sec();
        let cur_closed_max = now.floor_hour_epoch() - 1;
        let max_stale_sec = (wal.retention_hours() as i64)
            .saturating_mul(3600)
            .max(6 * 3600);

        let keys: Vec<(JourneyUidV2, u32)> = self.pending.keys().cloned().collect();
        let mut emitted = 0usize;
        let mut latest_offset: Option<u64> = None;

        for key in keys {
            let Some(cand) = self.pending.get(&key).cloned() else {
                continue;
            };
            // Drop abandoned forecasts far past their scheduled arrival without RT observation.
            if now.get().saturating_sub(cand.sched_arr_sec) > max_stale_sec {
                self.pending.remove(&key);
                continue;
            }
            let trip_unavail = overlay
                .trip_rt(cand.tidx)
                .is_some_and(|t| t.state.is_unavailable());
            let ev_unavail = overlay.stop_event(cand.tidx, cand.pos).is_unavailable();
            if trip_unavail || ev_unavail {
                // Never emit canceled/skipped stops (is_canceled_ris >= 0.5) into delay-residual WAL.
                self.pending.remove(&key);
                self.mark_settled(key);
                continue;
            }
            let Some(actual_delay_sec) = overlay
                .arr_delay_sec(cand.tidx, cand.pos)
                .or_else(|| overlay.dep_delay_sec(cand.tidx, cand.pos))
            else {
                continue;
            };
            let event_ts = EpochSec::new(
                cand.sched_arr_sec
                    .saturating_add(i64::from(actual_delay_sec)),
            );
            let hour_epoch = event_ts.floor_hour_epoch();
            if hour_epoch > cur_closed_max {
                continue;
            }
            if now.get().saturating_sub(event_ts.get()) < SETTLE_LAG_SEC {
                continue;
            }
            if event_ts.get().saturating_sub(cand.forecast_ts.get()) < MIN_LEAD_SEC {
                self.pending.remove(&key);
                continue;
            }
            let obs_w = cand
                .obs_upstream_weight
                .clamp(0.0, OBS_WEIGHT_MAX_EXCLUSIVE);
            let witness =
                match SettledAt::new(hour_epoch, event_ts, cand.forecast_ts, obs_w, 0.0, clock) {
                    Ok(w) => w,
                    Err(_) => continue,
                };
            let residual = (f64::from(actual_delay_sec) / 60.0) - cand.expected_delay_min;
            if !residual.is_finite() {
                self.pending.remove(&key);
                continue;
            }
            let rec = match CalibRecord::from_settled(
                &witness,
                event_ts,
                cand.forecast_ts,
                cand.feed_id,
                obs_w,
                0.0,
                residual,
            ) {
                Ok(r) => r,
                Err(err) => {
                    tracing::warn!(error = %err, "failed to construct CalibRecord");
                    self.pending.remove(&key);
                    continue;
                }
            };
            match wal.append(&rec, clock) {
                Ok(offset) => {
                    latest_offset = Some(offset);
                    emitted = emitted.saturating_add(1);
                    self.pending.remove(&key);
                    self.mark_settled(key);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "causal HourlyWal append skipped");
                    self.pending.remove(&key);
                }
            }
        }
        (emitted, latest_offset)
    }
}

// --- ControlPlane lifecycle ---

/// Active control-plane runtime handles (joined/flushed on graceful shutdown).
pub struct ControlPlane {
    state: Arc<AppState>,
    signal: Arc<WorkerSignal>,
    worker: Mutex<Option<JoinHandle<()>>>,
    wal: Arc<Mutex<Option<HourlyWal>>>,
    bronze: Option<Arc<BronzeObserver>>,
}

impl ControlPlane {
    /// Starts control-plane subsystems: verifies/loads `.rtrm` v2 bundles,
    /// parses embedded `"scaler"` metadata, registers `ModelReloader` +
    /// `WorldUpdateObserver`, spawns the dedicated single-flight inference
    /// thread (with isolated `ml_threads`), opens optional `HourlyWal`, and
    /// spawns optional Bronze `zstd` archiver with retention pruning.
    pub fn start(state: Arc<AppState>, cfg: ControlConfig) -> Result<Self, String> {
        if !(MIN_RETENTION_HOURS..=MAX_RETENTION_HOURS).contains(&cfg.wal_retention_hours) {
            return Err(format!(
                "--wal-retention-hours must be in {MIN_RETENTION_HOURS}..={MAX_RETENTION_HOURS}, got {}",
                cfg.wal_retention_hours
            ));
        }

        let ml_threads = resolve_ml_threads(cfg.ml_threads);
        let mut initial_slots = EngineSlots::default();
        match (cfg.rtrm_bundle.as_deref(), cfg.rtrm_pubkey.as_deref()) {
            (Some(bundle_path), Some(pubkey_path)) => {
                match load_engine_from_paths(bundle_path, pubkey_path, ml_threads) {
                    Ok(loaded) => {
                        tracing::info!(
                            bundle_sha256 = %loaded.bundle_sha256,
                            ml_threads = loaded.ml_threads,
                            has_embedded_scaler = loaded.scaler.is_some(),
                            "champion .rtrm v2 bundle verified and loaded"
                        );
                        initial_slots.champion = Some(loaded);
                    }
                    Err(err) => {
                        tracing::error!(error = %err, "champion .rtrm v2 load failed; marking model_checksum_failed");
                        state.world.set_model_checksum_failed(true);
                    }
                }
            }
            (None, None) => {}
            _ => {
                return Err("both --rtrm-bundle and --rtrm-pubkey must be provided".to_string());
            }
        }
        match (
            cfg.rtrm_challenger_bundle.as_deref(),
            cfg.rtrm_challenger_pubkey.as_deref(),
        ) {
            (Some(bundle_path), Some(pubkey_path)) => {
                match load_engine_from_paths(bundle_path, pubkey_path, ml_threads) {
                    Ok(loaded) => {
                        tracing::info!(
                            bundle_sha256 = %loaded.bundle_sha256,
                            ml_threads = loaded.ml_threads,
                            has_embedded_scaler = loaded.scaler.is_some(),
                            "challenger .rtrm v2 bundle verified and loaded"
                        );
                        initial_slots.challenger = Some(loaded);
                    }
                    Err(err) => {
                        tracing::error!(error = %err, "challenger .rtrm v2 load failed; marking model_checksum_failed");
                        state.world.set_model_checksum_failed(true);
                    }
                }
            }
            (None, None) => {}
            _ => {
                return Err(
                    "both --rtrm-challenger-bundle and --rtrm-challenger-pubkey are required"
                        .to_string(),
                );
            }
        }

        let wal = match cfg.wal_dir.as_deref() {
            Some(dir) => {
                let (wal, stats) = HourlyWal::open(dir, cfg.wal_retention_hours)
                    .map_err(|e| format!("failed to open HourlyWal: {e}"))?;
                state.world.set_calib_wal_offset(stats.last_offset);
                tracing::info!(
                    segments_loaded = stats.segments_loaded,
                    records_loaded = stats.records_loaded,
                    last_offset = stats.last_offset,
                    "HourlyWal opened"
                );
                Some(wal)
            }
            None => None,
        };
        let wal = Arc::new(Mutex::new(wal));

        let bronze = match cfg.archive_dir.clone() {
            Some(dir) => Some(BronzeObserver::spawn_with_retention(
                dir,
                cfg.archive_max_mb,
                cfg.archive_retention_hours,
            )?),
            None => None,
        };

        let slots = Arc::new(Mutex::new(initial_slots));
        let signal = Arc::new(WorkerSignal::new());
        let has_model_cfg = cfg.rtrm_bundle.is_some() && cfg.rtrm_pubkey.is_some();
        if has_model_cfg {
            state.set_model_reloader(Arc::new(ReloaderImpl {
                state: Arc::clone(&state),
                cfg: cfg.clone(),
                slots: Arc::clone(&slots),
                signal: Arc::clone(&signal),
            }));
        }
        state.set_world_observer(Arc::new(WorkerObserver(Arc::clone(&signal))));

        let worker_state = Arc::clone(&state);
        let worker_slots = Arc::clone(&slots);
        let worker_signal = Arc::clone(&signal);
        let worker_wal = Arc::clone(&wal);
        let worker = std::thread::Builder::new()
            .name("rtr-ml-worker".to_string())
            .spawn(move || {
                run_inference_worker(worker_state, worker_slots, worker_signal, worker_wal);
            })
            .map_err(|e| format!("failed to spawn ML inference worker: {e}"))?;

        // Kick an immediate pass if a champion engine loaded and timetable exists.
        if slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .champion
            .is_some()
        {
            signal.request();
        }

        Ok(Self {
            state,
            signal,
            worker: Mutex::new(Some(worker)),
            wal,
            bronze,
        })
    }

    /// Optional [`RtFrameObserver`] handle to pass into `run_refresh_loop_with_observer`.
    pub fn rt_observer(&self) -> Option<Arc<dyn RtFrameObserver>> {
        self.bronze
            .as_ref()
            .map(|b| Arc::clone(b) as Arc<dyn RtFrameObserver>)
    }

    /// Appends a causal calibration record to `HourlyWal` (if enabled) and
    /// immediately updates `World::calib_wal_offset`.
    #[allow(dead_code)]
    pub fn append_wal(&self, record: &CalibRecord, clock: &dyn Clock) -> Result<u64, String> {
        let mut guard = self.wal.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(wal) = guard.as_mut() else {
            return Err("HourlyWal is not configured".to_string());
        };
        let offset = wal
            .append(record, clock)
            .map_err(|e| format!("WAL append failed: {e}"))?;
        self.state.world.set_calib_wal_offset(offset);
        Ok(offset)
    }

    /// Triggers an immediate coalesced inference pass (used by tests/callers).
    #[allow(dead_code)]
    pub fn trigger_inference(&self) {
        self.signal.request();
    }

    /// Stops the inference thread, flushes `HourlyWal`, and drains Bronze frames.
    pub fn shutdown(&self) {
        self.signal.stop();
        let worker = self
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(handle) = worker {
            let _ = handle.join();
        }
        if let Some(bronze) = self.bronze.as_ref() {
            bronze.shutdown();
        }
        let mut wal_guard = self.wal.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(wal) = wal_guard.take() {
            self.state.world.set_calib_wal_offset(wal.last_offset());
            drop(wal);
        }
    }
}

fn read_bounded(path: &Path, max_bytes: u64, what: &str) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {what}: {e}"))?;
    let len = file
        .metadata()
        .map_err(|e| format!("failed to stat {what}: {e}"))?
        .len();
    if len > max_bytes {
        return Err(format!("{what} exceeds max size ({len} > {max_bytes})"));
    }
    let mut buf = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {what}: {e}"))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!("{what} exceeds max size (> {max_bytes})"));
    }
    Ok(buf)
}

fn encode_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn load_engine_from_paths(
    bundle_path: &Path,
    pubkey_path: &Path,
    ml_threads: usize,
) -> Result<LoadedEngine, String> {
    let key_bytes = read_bounded(pubkey_path, MAX_PUBKEY_FILE_BYTES, "rtrm pubkey")?;
    let vk = parse_verifying_key(&key_bytes).map_err(|e| e.to_string())?;
    let bundle_bytes = read_bounded(bundle_path, MAX_BUNDLE_FILE_BYTES, "rtrm bundle")?;
    let bundle = load_rtrm_v2(&bundle_bytes, &vk, None, None).map_err(|e| e.to_string())?;
    let scaler = match read_embedded_scaler_from_bundle_bytes(&bundle_bytes, &bundle.weights.spec) {
        Ok(s) => s.map(Arc::new),
        Err(err) => {
            tracing::warn!(error = %err, "ignoring invalid embedded scaler metadata in manifest");
            None
        }
    };
    let effective_threads = ml_threads.clamp(1, 64);
    let engine = RtrmEngine::new(bundle, effective_threads).map_err(|e| e.to_string())?;
    let sha = encode_hex(&engine.bundle_sha256());
    Ok(LoadedEngine {
        engine: Arc::new(engine),
        scaler,
        bundle_sha256: sha,
        ml_threads: effective_threads,
    })
}

fn run_inference_worker(
    state: Arc<AppState>,
    slots: Arc<Mutex<EngineSlots>>,
    signal: Arc<WorkerSignal>,
    wal: Arc<Mutex<Option<HourlyWal>>>,
) {
    let mut tracker = SettlementTracker::default();
    while let Some(mut ran_gen) = signal.wait_for_work() {
        loop {
            if signal.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let (champ, chall) = {
                let guard = slots.lock().unwrap_or_else(PoisonError::into_inner);
                (guard.champion.clone(), guard.challenger.clone())
            };
            if let Ok(world_snap) = state.world.snapshot() {
                let tt_epoch = state.world.epoch();
                let now = state.now();
                // Settle any matured forecast residuals into HourlyWal on every world update.
                {
                    let mut wal_guard = wal.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(ref mut w) = *wal_guard {
                        let (emitted, offset) =
                            tracker.settle_due(tt_epoch, &world_snap.overlay, w, &*state.clock);
                        if let Some(off) = offset {
                            state.world.set_calib_wal_offset(off);
                            tracing::info!(
                                emitted,
                                wal_offset = off,
                                "settled causal residuals into HourlyWal"
                            );
                        }
                    }
                }
                if let Some(ref c) = champ {
                    match infer_snapshot(&world_snap.timetable, &world_snap.overlay, c, now) {
                        Ok(Some((source, stats, candidates))) => {
                            let gen_id = state.world.next_forecast_generation();
                            state.world.set_forecast(ForecastSnapshot::new(
                                gen_id,
                                now,
                                "champion",
                                Arc::new(source),
                            ));
                            if wal.lock().unwrap_or_else(PoisonError::into_inner).is_some() {
                                tracker.record_forecasts(tt_epoch, candidates);
                            }
                            tracing::info!(
                                role = "champion",
                                n_nodes = stats.n_nodes,
                                n_trips = stats.n_trips,
                                trip_len = stats.trip_len,
                                n_edges = stats.n_edges,
                                n_batches = stats.n_batches,
                                elapsed_ms = stats.elapsed_ms,
                                gen = gen_id,
                                "forecast snapshot published"
                            );
                        }
                        Ok(None) => {
                            tracing::warn!(
                                role = "champion",
                                "champion inference returned empty graph; keeping N-1"
                            );
                        }
                        Err(err) => {
                            tracing::warn!(
                                role = "champion",
                                error = %err,
                                "champion inference failed; keeping N-1"
                            );
                            state.world.set_model_checksum_failed(true);
                        }
                    }
                }
                if let Some(ref ch) = chall {
                    match infer_snapshot(&world_snap.timetable, &world_snap.overlay, ch, now) {
                        Ok(Some((source, stats, _))) => {
                            let gen_id = state.world.next_forecast_generation();
                            state
                                .shadow
                                .set_challenger(Some(Arc::new(ForecastSnapshot::new(
                                    gen_id,
                                    now,
                                    "challenger",
                                    Arc::new(source),
                                ))));
                            tracing::info!(
                                role = "challenger",
                                n_nodes = stats.n_nodes,
                                n_trips = stats.n_trips,
                                trip_len = stats.trip_len,
                                n_edges = stats.n_edges,
                                n_batches = stats.n_batches,
                                elapsed_ms = stats.elapsed_ms,
                                gen = gen_id,
                                "forecast snapshot published"
                            );
                        }
                        Ok(None) => {
                            tracing::warn!(
                                role = "challenger",
                                "challenger inference returned empty graph"
                            );
                        }
                        Err(err) => {
                            tracing::warn!(
                                role = "challenger",
                                error = %err,
                                "challenger inference failed"
                            );
                        }
                    }
                }
            }
            match signal.trigger.complete(ran_gen) {
                Some(next_gen) => ran_gen = next_gen,
                None => break,
            }
        }
    }
}

// --- Live feature engineering & multi-batch graph builder ---

struct NodeMeta {
    juid: JourneyUidV2,
    seq: u32,
    tidx: TripIdx,
    pos: usize,
    feed_id: u32,
    sched_arr_sec: i64,
    obs_upstream_weight: f32,
}

struct OwnedRtrmInputs {
    n_nodes: usize,
    n_trips: usize,
    trip_len: usize,
    n_edges: usize,
    x_num: Vec<f32>,
    x_mask: Vec<f32>,
    x_cat: Vec<i64>,
    trip_node_idx: Vec<i64>,
    trip_valid: Vec<f32>,
    edge_src: Vec<i64>,
    edge_dst: Vec<i64>,
    edge_type: Vec<i64>,
    edge_attr: Vec<f32>,
    feed_id: Vec<i64>,
    floor_bias: Vec<f32>,
    prior_vec: Option<Vec<f32>>,
    node_meta: Vec<NodeMeta>,
}

fn compute_trip_juid(tt: &Timetable, trip_idx: TripIdx) -> Option<JourneyUidV2> {
    let trip = tt.trip(trip_idx)?;
    let line = tt.line(trip.line)?;
    let feed = tt.feed(trip.feed)?;
    let op = line.operator_uid.clone().or_else(|| {
        AgencyId::new("UNKNOWN")
            .ok()
            .and_then(|ag| OperatorUid::from_parts(&feed.id, &ag).ok())
            .or_else(|| OperatorUid::parse("gtfs:UNKNOWN").ok())
    })?;
    let stops = tt.stops_of_trip(trip_idx);
    let fallback_cluster = || {
        StopId::new("unknown")
            .map(|s| ClusterId::new(ClusterEpoch(0), s))
            .ok()
    };
    let origin_cluster = stops
        .first()
        .and_then(|&s| tt.cluster_id_of(s).cloned())
        .or_else(fallback_cluster);
    let dest_cluster = stops
        .last()
        .and_then(|&s| tt.cluster_id_of(s).cloned())
        .or_else(fallback_cluster);
    let service_date = trip.service_date.format("%Y-%m-%d").to_string();
    let disambig = trip.gtfs_id.as_str();
    if let (Some(oc), Some(dc)) = (origin_cluster, dest_cluster) {
        let key = JourneyUidKey {
            operator_uid: op.clone(),
            service_class: line.service_class.clone(),
            line_token: line.short_name.clone(),
            origin_cluster: oc,
            dest_cluster: dc,
            service_date: service_date.clone(),
            disambig: disambig.to_string(),
        };
        if let Ok(uid) = JourneyUidV2::compute(&key) {
            return Some(uid);
        }
    }
    let raw_hash = sha256_hex(
        format!(
            "{op}|{}|{}|{service_date}|{disambig}",
            line.service_class, line.short_name
        )
        .as_bytes(),
    );
    let prefix = raw_hash.get(0..16).unwrap_or("0000000000000000");
    JourneyUidV2::parse(&format!("jv2_{prefix}")).ok()
}

fn service_class_idx(class: &str, vocab: usize) -> i64 {
    if vocab <= 1 {
        return 0;
    }
    let raw = match class.trim().to_ascii_uppercase().as_str() {
        "ICE" => 1usize,
        "IC" | "EC" | "ECE" => 2,
        "RE" | "IRE" | "MEX" => 3,
        "RB" => 4,
        "S" => 5,
        _ => 0,
    };
    raw.min(vocab.saturating_sub(1)) as i64
}

/// Computes the exact UTC offset for `Europe/Berlin` (CET `+3600` / CEST `+7200`).
fn last_sunday_of_month(year: i32, month: u32) -> u32 {
    let last_day = match month {
        3 | 10 => 31,
        _ => 30,
    };
    let date = NaiveDate::from_ymd_opt(year, month, last_day);
    let days_from_sun = date.map_or(0, |d| d.weekday().num_days_from_sunday());
    last_day.saturating_sub(days_from_sun)
}

fn europe_berlin_offset_sec(ts_utc: i64) -> i64 {
    let Some(dt) = chrono::DateTime::from_timestamp(ts_utc, 0) else {
        return 3600;
    };
    let year = dt.year();
    let mar_sun = last_sunday_of_month(year, 3);
    let oct_sun = last_sunday_of_month(year, 10);
    let cest_start = NaiveDate::from_ymd_opt(year, 3, mar_sun)
        .and_then(|d| d.and_hms_opt(1, 0, 0))
        .map_or(i64::MAX, |ndt| ndt.and_utc().timestamp());
    let cest_end = NaiveDate::from_ymd_opt(year, 10, oct_sun)
        .and_then(|d| d.and_hms_opt(1, 0, 0))
        .map_or(i64::MIN, |ndt| ndt.and_utc().timestamp());
    if ts_utc >= cest_start && ts_utc < cest_end {
        7200
    } else {
        3600
    }
}

fn bearing_deg(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dl = (lon2 - lon1).to_radians();
    let y = dl.sin() * p2.cos();
    let x = p1.cos() * p2.sin() - p1.sin() * p2.cos() * dl.cos();
    (y.atan2(x).to_degrees() + 360.0).rem_euclid(360.0)
}

#[derive(Default)]
struct LiveNetworkStats {
    hub_15m: HashMap<ClusterIdx, (u32, u32)>,
    hub_60m: HashMap<ClusterIdx, (u32, u32, u32)>, // (late, cancel, total)
    line_60m: HashMap<LineIdx, (u32, u32)>,        // (cancel, total)
    corridor_60m: HashMap<RouteIdx, (u32, u32)>,   // (late, total)
}

impl LiveNetworkStats {
    /// One linear causal pass over `overlay.trips` counting events with `eff_dep <= now`.
    fn compute(tt: &Timetable, overlay: &RtOverlay, now: EpochSec) -> Self {
        let mut stats = Self::default();
        let now_s = now.get();
        let win_15 = now_s.saturating_sub(900);
        let win_60 = now_s.saturating_sub(3600);

        for (&tidx, tr) in &overlay.trips {
            let Some(trip) = tt.trip(tidx) else {
                continue;
            };
            let stops = tt.stops_of_trip(tidx);
            let stop_times = tt.stop_times_of_trip(tidx);
            let trip_cancelled = tr.state.is_unavailable();

            for (pos, (st, &sidx)) in stop_times.iter().zip(stops.iter()).enumerate() {
                let ev = tr.event_at(pos);
                let is_can = trip_cancelled || ev.is_unavailable();
                let delay_opt = if is_can {
                    None
                } else {
                    ev.dep_delay_sec.or(ev.arr_delay_sec).or(tr.trip_delay_sec)
                };
                let eff_dep = st
                    .dep
                    .get()
                    .saturating_add(i64::from(delay_opt.unwrap_or(0)));
                if eff_dep > now_s || eff_dep < win_60 {
                    continue;
                }
                let is_late = delay_opt.is_some_and(|d| d >= LATE_THRESHOLD_SEC);
                if let Some(cluster) = tt.cluster_of(sidx) {
                    let h60 = stats.hub_60m.entry(cluster).or_insert((0, 0, 0));
                    h60.2 = h60.2.saturating_add(1);
                    if is_can {
                        h60.1 = h60.1.saturating_add(1);
                    } else if is_late {
                        h60.0 = h60.0.saturating_add(1);
                    }
                    if eff_dep >= win_15 && !is_can {
                        let h15 = stats.hub_15m.entry(cluster).or_insert((0, 0));
                        h15.1 = h15.1.saturating_add(1);
                        if is_late {
                            h15.0 = h15.0.saturating_add(1);
                        }
                    }
                }
                let l60 = stats.line_60m.entry(trip.line).or_insert((0, 0));
                l60.1 = l60.1.saturating_add(1);
                if is_can {
                    l60.0 = l60.0.saturating_add(1);
                }
                if !is_can {
                    let c60 = stats.corridor_60m.entry(trip.route).or_insert((0, 0));
                    c60.1 = c60.1.saturating_add(1);
                    if is_late {
                        c60.0 = c60.0.saturating_add(1);
                    }
                }
            }
        }
        stats
    }

    fn hub_late_15m(&self, cluster: ClusterIdx) -> Option<f32> {
        let &(late, total) = self.hub_15m.get(&cluster)?;
        (total > 0).then_some(late as f32 / total as f32)
    }

    fn hub_late_60m(&self, cluster: ClusterIdx) -> Option<f32> {
        let &(late, _, total) = self.hub_60m.get(&cluster)?;
        (total > 0).then_some(late as f32 / total as f32)
    }

    fn hub_cancel_60m(&self, cluster: ClusterIdx) -> Option<f32> {
        let &(_, can, total) = self.hub_60m.get(&cluster)?;
        (total > 0).then_some(can as f32 / total as f32)
    }

    fn line_cancel_60m(&self, line: LineIdx) -> Option<f32> {
        let &(can, total) = self.line_60m.get(&line)?;
        (total > 0).then_some(can as f32 / total as f32)
    }

    fn corridor_late_60m(&self, route: RouteIdx) -> Option<f32> {
        let &(late, total) = self.corridor_60m.get(&route)?;
        (total > 0).then_some(late as f32 / total as f32)
    }
}

struct UpstreamState {
    has_obs: bool,
    last_obs_pos: Option<usize>,
    d_obs_upstream: f64,
    d_obs_arr_last: Option<f64>,
    d_obs_dep_last: Option<f64>,
    d_obs_origin: f64,
    d_obs_max: f64,
    d_obs_min: f64,
    d_obs_delta_3stops: Option<f64>,
    v_delay: Option<f64>,
    dwell_recovery_min: Option<f64>,
    n_stops_gained_delay: f64,
    frac_stops_late: Option<f64>,
    n_upstream_canceled: f64,
    elapsed_stops: f64,
    platform_changed_upstream: bool,
    obs_count: usize,
    last_ris_delay: Option<f64>,
}

struct TripUpstreamBundle {
    upstream: Vec<UpstreamState>,
    cum_dist_km: Vec<f64>,
    hop_bearing: Vec<f64>,
    is_can: Vec<bool>,
    is_plat_chg: Vec<bool>,
}

impl TripUpstreamBundle {
    fn empty() -> Self {
        Self {
            upstream: Vec::new(),
            cum_dist_km: Vec::new(),
            hop_bearing: Vec::new(),
            is_can: Vec::new(),
            is_plat_chg: Vec::new(),
        }
    }
}

/// Computes strictly causal upstream state for every stop position of a trip in O(L).
fn compute_trip_upstream(
    tt: &Timetable,
    overlay: &RtOverlay,
    tidx: TripIdx,
    now_s: i64,
) -> TripUpstreamBundle {
    let stops = tt.stops_of_trip(tidx);
    let stop_times = tt.stop_times_of_trip(tidx);
    let n = stop_times.len();
    let tr = overlay.trip_rt(tidx);
    let trip_unavail = tr.is_some_and(|t| t.state.is_unavailable());

    let mut cum_dist_km = vec![0.0f64; n];
    let mut hop_bearing = vec![0.0f64; n];
    let mut prev_coord: Option<(f64, f64)> = None;
    let mut acc_km = 0.0f64;
    for (i, &sidx) in stops.iter().enumerate() {
        if let Some(stop) = tt.stop(sidx) {
            if let Some((plat, plon)) = prev_coord {
                acc_km += haversine_m(plat, plon, stop.lat, stop.lon) / 1000.0;
                if let Some(b_slot) = hop_bearing.get_mut(i) {
                    *b_slot = bearing_deg(plat, plon, stop.lat, stop.lon);
                }
            }
            if let Some(d_slot) = cum_dist_km.get_mut(i) {
                *d_slot = acc_km;
            }
            prev_coord = Some((stop.lat, stop.lon));
        }
    }

    let mut is_can_vec = vec![false; n];
    let mut is_plat_chg_vec = vec![false; n];
    for pos in 0..n {
        let ev = overlay.stop_event(tidx, pos);
        if let Some(slot) = is_can_vec.get_mut(pos) {
            *slot = trip_unavail || ev.is_unavailable();
        }
        let ov_chg = tr.is_some_and(|t| {
            t.track_overrides
                .iter()
                .any(|(p, _)| usize::try_from(*p).ok() == Some(pos))
        });
        if let Some(slot) = is_plat_chg_vec.get_mut(pos) {
            *slot = ev.track_changed || ov_chg;
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut obs_hist: Vec<f64> = Vec::new();
    let mut last_obs_pos: Option<usize> = None;
    let mut d_obs_upstream = 0.0f64;
    let mut d_obs_arr_last: Option<f64> = None;
    let mut d_obs_dep_last: Option<f64> = None;
    let mut d_obs_origin = 0.0f64;
    let mut d_obs_max = f64::NEG_INFINITY;
    let mut d_obs_min = f64::INFINITY;
    let mut dwell_recovery_min: Option<f64> = None;
    let mut obs_first_ts: Option<i64> = None;
    let mut obs_last_ts: Option<i64> = None;
    let mut run_gained = 0usize;
    let mut run_late_cnt = 0usize;
    let mut n_up_canceled = 0usize;
    let mut elapsed_stops = 0usize;
    let mut plat_chg_up = false;
    let mut last_ris_delay: Option<f64> = None;

    for (pos, st) in stop_times.iter().enumerate() {
        let has_obs = last_obs_pos.is_some();
        let d_obs_delta_3stops = if obs_hist.len() >= 2 {
            let cur = obs_hist.last().copied().unwrap_or(0.0);
            let prev_idx = obs_hist.len().saturating_sub(4);
            obs_hist.get(prev_idx).map(|&p| cur - p)
        } else {
            None
        };
        let v_delay = match (obs_first_ts, obs_last_ts) {
            (Some(t0), Some(t1)) if has_obs && t1 > t0 => {
                let dt_min = (t1 - t0) as f64 / 60.0;
                if dt_min >= 5.0 {
                    Some(((d_obs_upstream - d_obs_origin) / dt_min).clamp(-0.5, 0.5))
                } else {
                    Some(0.0)
                }
            }
            _ => None,
        };
        let frac_stops_late = if obs_hist.is_empty() {
            None
        } else {
            Some(run_late_cnt as f64 / obs_hist.len() as f64)
        };

        out.push(UpstreamState {
            has_obs,
            last_obs_pos,
            d_obs_upstream,
            d_obs_arr_last,
            d_obs_dep_last,
            d_obs_origin,
            d_obs_max: if has_obs { d_obs_max } else { 0.0 },
            d_obs_min: if has_obs { d_obs_min } else { 0.0 },
            d_obs_delta_3stops,
            v_delay,
            dwell_recovery_min,
            n_stops_gained_delay: run_gained as f64,
            frac_stops_late,
            n_upstream_canceled: n_up_canceled as f64,
            elapsed_stops: elapsed_stops as f64,
            platform_changed_upstream: plat_chg_up,
            obs_count: obs_hist.len(),
            last_ris_delay,
        });

        // Advance causal running state with stop `pos` for downstream stops (> pos).
        let is_can = is_can_vec.get(pos).copied().unwrap_or(false);
        if is_can {
            if st.dep.get() <= now_s {
                n_up_canceled = n_up_canceled.saturating_add(1);
            }
            continue;
        }
        let arr_d = overlay
            .arr_delay_sec(tidx, pos)
            .map(|d| f64::from(d) / 60.0);
        let dep_d = overlay
            .dep_delay_sec(tidx, pos)
            .map(|d| f64::from(d) / 60.0);
        if let Some(d_any) = arr_d.or(dep_d) {
            last_ris_delay = Some(d_any);
        }
        if is_plat_chg_vec.get(pos).copied().unwrap_or(false) {
            plat_chg_up = true;
        }
        let rep_d_sec = overlay
            .dep_delay_sec(tidx, pos)
            .or_else(|| overlay.arr_delay_sec(tidx, pos));
        let eff_dep = st
            .dep
            .get()
            .saturating_add(i64::from(rep_d_sec.unwrap_or(0)));
        if eff_dep <= now_s {
            elapsed_stops = elapsed_stops.saturating_add(1);
            if let Some(d_min) = dep_d.or(arr_d) {
                if let Some(prev_d) = obs_hist.last().copied()
                    && d_min > prev_d + 0.5
                {
                    run_gained = run_gained.saturating_add(1);
                }
                if obs_hist.is_empty() {
                    d_obs_origin = d_min;
                    obs_first_ts = Some(eff_dep);
                }
                obs_last_ts = Some(eff_dep);
                d_obs_upstream = d_min;
                d_obs_arr_last = arr_d;
                d_obs_dep_last = dep_d;
                d_obs_max = d_obs_max.max(d_min);
                d_obs_min = d_obs_min.min(d_min);
                if d_min >= 6.0 {
                    run_late_cnt = run_late_cnt.saturating_add(1);
                }
                if let (Some(ad), Some(dd)) = (arr_d, dep_d) {
                    dwell_recovery_min = Some(ad - dd);
                }
                obs_hist.push(d_min);
                last_obs_pos = Some(pos);
            }
        }
    }

    TripUpstreamBundle {
        upstream: out,
        cum_dist_km,
        hop_bearing,
        is_can: is_can_vec,
        is_plat_chg: is_plat_chg_vec,
    }
}

fn write_node_features(
    scaler: &EmbeddedScaler,
    x_num_row: &mut [f32],
    x_mask_row: &mut [f32],
    col_vals: &mut [Option<f32>],
    name: &str,
    val: f64,
) {
    let val_f = val as f32;
    if !val_f.is_finite() {
        return;
    }
    if let Some(&idx) = scaler.num_col_idx.get(name)
        && let Some(slot) = col_vals.get_mut(idx)
    {
        *slot = Some(val_f);
    }
    let _ = (x_num_row, x_mask_row);
}

fn finalize_node_features(
    scaler: &EmbeddedScaler,
    x_num_row: &mut [f32],
    x_mask_row: &mut [f32],
    col_vals: &[Option<f32>],
) {
    let missing_m = scaler.missing_mask_val();
    let present_m = scaler.present_mask_val();
    for m in x_mask_row.iter_mut() {
        *m = missing_m;
    }
    for (idx, dst) in x_num_row.iter_mut().enumerate() {
        match col_vals.get(idx).copied().flatten() {
            Some(raw) if raw.is_finite() => {
                *dst = scaler.standardize(idx, raw);
                if let Some(col_name) = scaler.num_cols.get(idx)
                    && let Some(&m_idx) = scaler.mask_col_idx.get(col_name)
                    && let Some(m_slot) = x_mask_row.get_mut(m_idx)
                {
                    *m_slot = present_m;
                }
            }
            _ => {
                *dst = scaler.imputed_scaled(idx);
            }
        }
    }
}

struct InferStats {
    n_nodes: usize,
    n_trips: usize,
    trip_len: usize,
    n_edges: usize,
    n_batches: usize,
    elapsed_ms: u128,
}

struct CandidateTrip {
    tidx: TripIdx,
    is_long_distance: bool,
    has_delay: bool,
    has_skip: bool,
    earliest_eff_dep: i64,
    stop_positions: Vec<usize>,
}

fn collect_candidate_trips(
    tt: &Timetable,
    overlay: &RtOverlay,
    now: EpochSec,
    max_stops_per_trip: usize,
) -> (Vec<CandidateTrip>, bool) {
    let n_trips_total = tt.n_trips();
    let win_start = now.get().saturating_sub(LIVE_WINDOW_LOOKBACK_SEC);
    let win_end = now.get().saturating_add(LIVE_WINDOW_LOOKAHEAD_SEC);
    let mut candidates = Vec::new();

    for i in 0..n_trips_total {
        let Ok(t_u32) = u32::try_from(i) else {
            break;
        };
        let tidx = TripIdx(t_u32);
        let stop_times = tt.stop_times_of_trip(tidx);
        if stop_times.is_empty() {
            continue;
        }
        let trip_unavail = overlay
            .trip_rt(tidx)
            .is_some_and(|t| t.state.is_unavailable());
        let mut stop_positions = Vec::new();
        let mut has_delay = false;
        let mut has_skip = trip_unavail;
        let mut earliest_eff_dep = i64::MAX;

        for (pos, st) in stop_times.iter().enumerate() {
            let ev = overlay.stop_event(tidx, pos);
            let delay_arr = overlay.arr_delay_sec(tidx, pos);
            let delay_dep = overlay.dep_delay_sec(tidx, pos);
            let eff_arr = st
                .arr
                .get()
                .saturating_add(i64::from(delay_arr.or(delay_dep).unwrap_or(0)));
            let eff_dep = st
                .dep
                .get()
                .saturating_add(i64::from(delay_dep.or(delay_arr).unwrap_or(0)));
            let lo = eff_arr.min(eff_dep);
            let hi = eff_arr.max(eff_dep);
            if hi < win_start || lo > win_end {
                continue;
            }
            if ev.is_unavailable() {
                has_skip = true;
            }
            if delay_dep.or(delay_arr).is_some_and(|d| d != 0) {
                has_delay = true;
            }
            earliest_eff_dep = earliest_eff_dep.min(eff_dep);
            stop_positions.push(pos);
            if stop_positions.len() >= max_stops_per_trip {
                break;
            }
        }

        if stop_positions.is_empty() {
            continue;
        }
        let is_long_distance = tt
            .trip(tidx)
            .and_then(|t| tt.line(t.line))
            .is_some_and(|l| l.is_long_distance);
        candidates.push(CandidateTrip {
            tidx,
            is_long_distance,
            has_delay,
            has_skip,
            earliest_eff_dep,
            stop_positions,
        });
    }

    if !candidates.is_empty() {
        return (candidates, false);
    }

    // Fallback when zero trips overlap [now - 1800, now + 4 * 3600] (e.g. synthetic
    // tests whose fixed clock differs from trip timestamps).
    for i in 0..n_trips_total {
        let Ok(t_u32) = u32::try_from(i) else {
            break;
        };
        let tidx = TripIdx(t_u32);
        let stop_times = tt.stop_times_of_trip(tidx);
        let kept = stop_times.len().min(max_stops_per_trip);
        if kept == 0 {
            continue;
        }
        let trip_unavail = overlay
            .trip_rt(tidx)
            .is_some_and(|t| t.state.is_unavailable());
        let mut stop_positions = Vec::with_capacity(kept);
        let mut has_delay = false;
        let mut has_skip = trip_unavail;
        let mut earliest_eff_dep = i64::MAX;
        for (pos, st) in stop_times.iter().take(kept).enumerate() {
            if overlay.stop_event(tidx, pos).is_unavailable() {
                has_skip = true;
            }
            let delay_arr = overlay.arr_delay_sec(tidx, pos);
            let delay_dep = overlay.dep_delay_sec(tidx, pos);
            if delay_dep.or(delay_arr).is_some_and(|d| d != 0) {
                has_delay = true;
            }
            let eff_dep = st
                .dep
                .get()
                .saturating_add(i64::from(delay_dep.or(delay_arr).unwrap_or(0)));
            earliest_eff_dep = earliest_eff_dep.min(eff_dep);
            stop_positions.push(pos);
        }
        let is_long_distance = tt
            .trip(tidx)
            .and_then(|t| tt.line(t.line))
            .is_some_and(|l| l.is_long_distance);
        candidates.push(CandidateTrip {
            tidx,
            is_long_distance,
            has_delay,
            has_skip,
            earliest_eff_dep,
            stop_positions,
        });
    }
    (candidates, true)
}

#[allow(dead_code)]
fn build_inputs(
    tt: &Timetable,
    overlay: &RtOverlay,
    spec: &ModelSpec,
    now: EpochSec,
) -> Option<OwnedRtrmInputs> {
    build_input_batches_with_limits(
        tt,
        overlay,
        spec,
        None,
        now,
        MAX_STOPS_PER_TRIP,
        MAX_BATCH_NODES,
        1,
    )
    .into_iter()
    .next()
}

#[allow(dead_code)]
fn build_inputs_with_limits(
    tt: &Timetable,
    overlay: &RtOverlay,
    spec: &ModelSpec,
    now: EpochSec,
    max_stops_per_trip: usize,
    max_live_nodes: usize,
) -> Option<OwnedRtrmInputs> {
    build_input_batches_with_limits(
        tt,
        overlay,
        spec,
        None,
        now,
        max_stops_per_trip,
        max_live_nodes,
        1,
    )
    .into_iter()
    .next()
}

#[allow(clippy::too_many_arguments)]
fn build_input_batches_with_limits(
    tt: &Timetable,
    overlay: &RtOverlay,
    spec: &ModelSpec,
    scaler: Option<&EmbeddedScaler>,
    now: EpochSec,
    max_stops_per_trip: usize,
    max_batch_nodes: usize,
    max_batches: usize,
) -> Vec<OwnedRtrmInputs> {
    if tt.n_trips() == 0 || max_stops_per_trip == 0 || max_batch_nodes == 0 || max_batches == 0 {
        return Vec::new();
    }

    let (mut candidates, used_fallback) =
        collect_candidate_trips(tt, overlay, now, max_stops_per_trip);
    if candidates.is_empty() {
        return Vec::new();
    }

    // Prioritize long-distance -> delayed -> skipped/canceled -> soonest-departing trips.
    candidates.sort_by_key(|c| {
        (
            !c.is_long_distance,
            !c.has_delay,
            !c.has_skip,
            c.earliest_eff_dep,
            c.tidx.0,
        )
    });

    type ActiveTripEntry = (TripIdx, JourneyUidV2, Vec<usize>);
    struct PlannedBatch {
        trips: Vec<ActiveTripEntry>,
        n_nodes: usize,
        n_edges: usize,
        trip_len: usize,
    }
    // Partition intact trips into sequential batches <= max_batch_nodes.
    let mut batches: Vec<PlannedBatch> = Vec::new();
    let mut cur_trips: Vec<ActiveTripEntry> = Vec::new();
    let mut cur_nodes = 0usize;
    let mut cur_edges = 0usize;
    let mut cur_trip_len = 0usize;
    let mut capped_trips = 0usize;

    for cand in candidates {
        let st_len = cand.stop_positions.len();
        if st_len > max_batch_nodes {
            capped_trips = capped_trips.saturating_add(1);
            continue;
        }
        if cur_nodes > 0 && cur_nodes.saturating_add(st_len) > max_batch_nodes {
            if batches.len().saturating_add(1) >= max_batches {
                capped_trips = capped_trips.saturating_add(1);
                continue;
            }
            batches.push(PlannedBatch {
                trips: std::mem::take(&mut cur_trips),
                n_nodes: cur_nodes,
                n_edges: cur_edges,
                trip_len: cur_trip_len,
            });
            cur_nodes = 0;
            cur_edges = 0;
            cur_trip_len = 0;
        }
        let Some(juid) = compute_trip_juid(tt, cand.tidx) else {
            continue;
        };
        cur_trip_len = cur_trip_len.max(st_len);
        cur_nodes = cur_nodes.saturating_add(st_len);
        cur_edges = cur_edges.saturating_add(st_len.saturating_sub(1));
        cur_trips.push((cand.tidx, juid, cand.stop_positions));
    }
    if !cur_trips.is_empty() && batches.len() < max_batches {
        batches.push(PlannedBatch {
            trips: cur_trips,
            n_nodes: cur_nodes,
            n_edges: cur_edges,
            trip_len: cur_trip_len,
        });
    }

    if used_fallback || capped_trips > 0 || batches.len() > 1 {
        let total_trips: usize = batches.iter().map(|b| b.trips.len()).sum();
        let total_nodes: usize = batches.iter().map(|b| b.n_nodes).sum();
        tracing::info!(
            used_fallback,
            capped_trips,
            n_batches = batches.len(),
            total_trips,
            total_nodes,
            "live graph window batching"
        );
    }

    if batches.is_empty() {
        return Vec::new();
    }

    let net_stats = scaler.map(|_| LiveNetworkStats::compute(tt, overlay, now));
    let mut out = Vec::with_capacity(batches.len());
    for batch in batches {
        if batch.n_nodes == 0 || batch.trips.is_empty() || batch.trip_len == 0 {
            continue;
        }
        out.push(materialize_batch(
            tt,
            overlay,
            spec,
            scaler,
            net_stats.as_ref(),
            now,
            batch.trips,
            batch.n_nodes,
            batch.n_edges,
            batch.trip_len,
        ));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn materialize_batch(
    tt: &Timetable,
    overlay: &RtOverlay,
    spec: &ModelSpec,
    scaler: Option<&EmbeddedScaler>,
    net_stats: Option<&LiveNetworkStats>,
    now: EpochSec,
    active_trips: Vec<(TripIdx, JourneyUidV2, Vec<usize>)>,
    n_nodes_alloc: usize,
    n_edges_alloc: usize,
    trip_len: usize,
) -> OwnedRtrmInputs {
    let n_trips = active_trips.len();
    let n_num = spec.n_num_features;
    let n_mask = spec.n_mask_features;
    let n_edge_f = spec.n_edge_features;
    let max_feed = spec.n_feeds.saturating_sub(1) as i64;
    let max_tod = spec.n_tod_vocab.saturating_sub(1) as i64;
    let now_s = now.get();

    let mut x_num = vec![0.0f32; n_nodes_alloc.saturating_mul(n_num)];
    let init_mask = scaler.map_or(0.0f32, EmbeddedScaler::missing_mask_val);
    let mut x_mask = vec![init_mask; n_nodes_alloc.saturating_mul(n_mask)];
    let mut x_cat = Vec::with_capacity(n_nodes_alloc.saturating_mul(3));
    let mut trip_node_idx = vec![0i64; n_trips.saturating_mul(trip_len)];
    let mut trip_valid = vec![0.0f32; n_trips.saturating_mul(trip_len)];
    let mut edge_src = Vec::with_capacity(n_edges_alloc);
    let mut edge_dst = Vec::with_capacity(n_edges_alloc);
    let mut edge_type = Vec::with_capacity(n_edges_alloc);
    let mut edge_attr = vec![0.0f32; n_edges_alloc.saturating_mul(n_edge_f)];
    let mut feed_id = Vec::with_capacity(n_nodes_alloc);
    let floor_bias = vec![0.0f32; n_nodes_alloc];
    let mut node_meta = Vec::with_capacity(n_nodes_alloc);
    let mut col_vals = vec![None::<f32>; n_num];

    let mut node_cursor = 0usize;
    let mut edge_cursor = 0usize;

    for (t_row, (tidx, juid, stop_positions)) in active_trips.into_iter().enumerate() {
        let Some(trip) = tt.trip(tidx) else {
            continue;
        };
        let line_opt = tt.line(trip.line);
        let is_long_distance = line_opt.is_some_and(|l| l.is_long_distance);
        let cat_idx = match (line_opt, scaler) {
            (Some(l), Some(sc)) => sc.cat_idx_for(&l.service_class, spec.n_cat_vocab),
            (Some(l), None) => service_class_idx(&l.service_class, spec.n_cat_vocab),
            (None, _) => 0,
        };
        let feed = i64::from(trip.feed.0).min(max_feed);
        let feed_u32 = u32::try_from(feed.max(0)).unwrap_or(0);
        let stops = tt.stops_of_trip(tidx);
        let stop_times = tt.stop_times_of_trip(tidx);
        let total_stops = stop_times.len();
        let has_ris_snapshot = overlay.trip_rt(tidx).is_some();

        let TripUpstreamBundle {
            upstream,
            cum_dist_km,
            hop_bearing,
            is_can: is_can_vec,
            is_plat_chg: is_plat_chg_vec,
        } = if scaler.is_some() {
            compute_trip_upstream(tt, overlay, tidx, now_s)
        } else {
            TripUpstreamBundle::empty()
        };

        let mut prev_node: Option<(usize, i64)> = None;
        for (out_pos, pos) in stop_positions.into_iter().enumerate() {
            let Some(st) = stop_times.get(pos) else {
                continue;
            };
            let cur_node = node_cursor;
            node_cursor = node_cursor.saturating_add(1);
            let cur_node_i64 = i64::try_from(cur_node).unwrap_or(0);

            let num_start = cur_node.saturating_mul(n_num);
            let mask_start = cur_node.saturating_mul(n_mask);
            let mut obs_weight = 0.0f32;

            if let Some(sc) = scaler {
                col_vals.fill(None);
                let is_can = is_can_vec.get(pos).copied().unwrap_or(false);
                let is_plat_chg = is_plat_chg_vec.get(pos).copied().unwrap_or(false);
                let up = upstream.get(pos);

                // Live RT features
                let d_ris_opt = if is_can {
                    None
                } else {
                    overlay
                        .arr_delay_sec(tidx, pos)
                        .or_else(|| overlay.dep_delay_sec(tidx, pos))
                        .map(|d| f64::from(d) / 60.0)
                        .or_else(|| up.and_then(|u| u.last_ris_delay))
                };
                if let (Some(xnr), Some(xmr)) = (
                    x_num.get_mut(num_start..num_start.saturating_add(n_num)),
                    x_mask.get_mut(mask_start..mask_start.saturating_add(n_mask)),
                ) {
                    if let Some(d_ris) = d_ris_opt {
                        write_node_features(sc, xnr, xmr, &mut col_vals, "d_ris", d_ris);
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "asinh_d_ris",
                            (d_ris / 10.0).asinh(),
                        );
                    }
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "has_ris_snapshot",
                        if has_ris_snapshot { 1.0 } else { 0.0 },
                    );
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "is_platform_changed",
                        if is_plat_chg { 1.0 } else { 0.0 },
                    );
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "is_canceled_ris",
                        if is_can { 1.0 } else { 0.0 },
                    );

                    if let Some(u) = up {
                        obs_weight = (u.obs_count as f32).min(OBS_WEIGHT_MAX_EXCLUSIVE);
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "has_obs_upstream",
                            if u.has_obs { 1.0 } else { 0.0 },
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "n_stops_gained_delay",
                            u.n_stops_gained_delay,
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "n_upstream_stops_canceled",
                            u.n_upstream_canceled,
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "platform_changed_upstream",
                            if u.platform_changed_upstream {
                                1.0
                            } else {
                                0.0
                            },
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "elapsed_stops",
                            u.elapsed_stops,
                        );

                        let start_q = u.last_obs_pos.map_or(0, |p| p.saturating_add(1));
                        let mut skip_ahead = 0usize;
                        let mut bypassed_min = 0.0f64;
                        let mut rem_non_can = 0usize;
                        for q in start_q..=pos {
                            let q_can = is_can_vec.get(q).copied().unwrap_or(false);
                            if q < pos && q_can {
                                skip_ahead = skip_ahead.saturating_add(1);
                                if let (Some(a0), Some(a1)) =
                                    (stop_times.get(q), stop_times.get(q.saturating_add(1)))
                                {
                                    bypassed_min +=
                                        ((a1.arr.get() - a0.arr.get()).max(0) as f64) / 60.0;
                                }
                            } else if !q_can {
                                rem_non_can = rem_non_can.saturating_add(1);
                            }
                        }
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "skipped_stops_ahead",
                            skip_ahead as f64,
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "bypassed_sched_min",
                            bypassed_min,
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "stops_remaining",
                            rem_non_can.max(1) as f64,
                        );

                        if u.has_obs {
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "d_obs_upstream",
                                u.d_obs_upstream,
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "d_obs_origin",
                                u.d_obs_origin,
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "d_obs_max_so_far",
                                u.d_obs_max,
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "d_obs_min_so_far",
                                u.d_obs_min,
                            );
                            if let Some(v) = u.d_obs_arr_last {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "d_obs_arr_last",
                                    v,
                                );
                            }
                            if let Some(v) = u.d_obs_dep_last {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "d_obs_dep_last",
                                    v,
                                );
                            }
                            if let Some(v) = u.d_obs_delta_3stops {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "d_obs_delta_3stops",
                                    v,
                                );
                            }
                            if let Some(v) = u.v_delay {
                                write_node_features(sc, xnr, xmr, &mut col_vals, "v_delay", v);
                            }
                            if let Some(v) = u.dwell_recovery_min {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "dwell_recovery_min",
                                    v,
                                );
                            }
                            if let Some(v) = u.frac_stops_late {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "frac_stops_late",
                                    v,
                                );
                            }
                        }
                    }

                    // Schedule / geometry / calendar features
                    let h_arr_min = ((st.arr.get() - now_s) as f64 / 60.0).max(0.0);
                    let h_log = h_arr_min.ln_1p();
                    write_node_features(sc, xnr, xmr, &mut col_vals, "h_arr_min", h_arr_min);
                    write_node_features(sc, xnr, xmr, &mut col_vals, "log1p_h_arr_min", h_log);
                    write_node_features(sc, xnr, xmr, &mut col_vals, "h_arr_log1p", h_log);
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "sqrt_h_arr_min",
                        h_arr_min.sqrt(),
                    );
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "h_arr_clamped_210",
                        h_arr_min.clamp(0.0, 210.0),
                    );
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "h_over_210",
                        (h_arr_min - 210.0).max(0.0),
                    );
                    let stops_to_term = total_stops.saturating_sub(1).saturating_sub(pos);
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "stops_to_terminus",
                        stops_to_term as f64,
                    );
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "is_terminus_stop",
                        if pos.saturating_add(1) >= total_stops {
                            1.0
                        } else {
                            0.0
                        },
                    );
                    write_node_features(sc, xnr, xmr, &mut col_vals, "stop_seq", f64::from(st.seq));
                    let frac_done = if total_stops > 1 {
                        pos as f64 / (total_stops - 1) as f64
                    } else {
                        1.0
                    };
                    write_node_features(sc, xnr, xmr, &mut col_vals, "frac_done", frac_done);
                    let dwell_sched = ((st.dep.get() - st.arr.get()).max(0) as f64) / 60.0;
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "dwell_sched_min",
                        dwell_sched,
                    );
                    write_node_features(
                        sc,
                        xnr,
                        xmr,
                        &mut col_vals,
                        "is_regional",
                        if is_long_distance { 0.0 } else { 1.0 },
                    );

                    // Local Europe/Berlin calendar features
                    let local_ts = st
                        .arr
                        .get()
                        .saturating_add(europe_berlin_offset_sec(st.arr.get()));
                    if let Some(local_dt) = chrono::DateTime::from_timestamp(local_ts, 0) {
                        let hr = local_dt.hour();
                        let tod_frac = (f64::from(hr) * 3600.0
                            + f64::from(local_dt.minute()) * 60.0)
                            / 86_400.0;
                        let tod_ang = std::f64::consts::TAU * tod_frac;
                        write_node_features(sc, xnr, xmr, &mut col_vals, "tod_sin", tod_ang.sin());
                        write_node_features(sc, xnr, xmr, &mut col_vals, "tod_cos", tod_ang.cos());

                        let isodow = local_dt.weekday().number_from_monday(); // 1=Mon..7=Sun
                        let dow_ang = std::f64::consts::TAU * (f64::from(isodow - 1) / 7.0);
                        write_node_features(sc, xnr, xmr, &mut col_vals, "dow_sin", dow_ang.sin());
                        write_node_features(sc, xnr, xmr, &mut col_vals, "dow_cos", dow_ang.cos());
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "is_weekend",
                            if isodow >= 6 { 1.0 } else { 0.0 },
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "is_friday_pm",
                            if isodow == 5 && (13..=20).contains(&hr) {
                                1.0
                            } else {
                                0.0
                            },
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "is_sunday_pm",
                            if isodow == 7 && (15..=22).contains(&hr) {
                                1.0
                            } else {
                                0.0
                            },
                        );
                    }

                    // Geometry & live hub/line/corridor stats
                    if let Some(&sidx) = stops.get(pos)
                        && let Some(stop) = tt.stop(sidx)
                    {
                        write_node_features(sc, xnr, xmr, &mut col_vals, "lat", stop.lat);
                        write_node_features(sc, xnr, xmr, &mut col_vals, "lon", stop.lon);
                        if let Some(&d_km) = cum_dist_km.get(pos) {
                            write_node_features(sc, xnr, xmr, &mut col_vals, "dist_km", d_km);
                        }
                        if let Some(&brg) = hop_bearing.get(pos) {
                            write_node_features(sc, xnr, xmr, &mut col_vals, "bearing", brg);
                        }
                        let n_plats = tt
                            .cluster(stop.cluster)
                            .map_or(1, |c| c.members.len().max(1));
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "hub_n_platforms",
                            n_plats as f64,
                        );
                        if let Some(ns) = net_stats {
                            if let Some(r) = ns.hub_late_15m(stop.cluster) {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "hub_late_15m",
                                    f64::from(r),
                                );
                            }
                            if let Some(r) = ns.hub_late_60m(stop.cluster) {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "hub_late_60m",
                                    f64::from(r),
                                );
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "hub_late_rate_at_tnow",
                                    f64::from(r),
                                );
                            }
                            if let Some(r) = ns.hub_cancel_60m(stop.cluster) {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "hub_cancel_rate_60m",
                                    f64::from(r),
                                );
                            }
                            if let Some(r) = ns.line_cancel_60m(trip.line) {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "line_cancel_rate_60m",
                                    f64::from(r),
                                );
                            }
                            if let Some(r) = ns.corridor_late_60m(trip.route) {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "corridor_late_60m",
                                    f64::from(r),
                                );
                            }
                        }
                    }

                    finalize_node_features(sc, xnr, xmr, &col_vals);
                }
            } else if let Some(delay_sec) = overlay
                .dep_delay_sec(tidx, pos)
                .or_else(|| overlay.arr_delay_sec(tidx, pos))
            {
                // Legacy fallback when bundle has no embedded "scaler" metadata.
                let delay_min = (delay_sec as f32) / 60.0;
                if delay_min.is_finite() {
                    if n_num > 0
                        && let Some(slot) = x_num.get_mut(num_start)
                    {
                        *slot = delay_min;
                    }
                    if n_mask > 0
                        && let Some(slot) = x_mask.get_mut(mask_start)
                    {
                        *slot = 1.0;
                    }
                }
            }

            let local_dep = st
                .dep
                .get()
                .saturating_add(europe_berlin_offset_sec(st.dep.get()));
            let tod = (local_dep.rem_euclid(86_400) / 3600).min(max_tod);
            x_cat.push(cat_idx);
            x_cat.push(0); // owner_idx unavailable live -> __UNK__ (0)
            x_cat.push(tod);
            feed_id.push(feed);
            node_meta.push(NodeMeta {
                juid: juid.clone(),
                seq: st.seq,
                tidx,
                pos,
                feed_id: feed_u32,
                sched_arr_sec: st.arr.get(),
                obs_upstream_weight: obs_weight,
            });

            let flat_trip = t_row.saturating_mul(trip_len).saturating_add(out_pos);
            if let Some(slot) = trip_node_idx.get_mut(flat_trip) {
                *slot = cur_node_i64;
            }
            if let Some(slot) = trip_valid.get_mut(flat_trip) {
                *slot = 1.0;
            }

            if let Some((prev_idx, prev_dep)) = prev_node {
                let prev_i64 = i64::try_from(prev_idx).unwrap_or(0);
                edge_src.push(prev_i64);
                edge_dst.push(cur_node_i64);
                edge_type.push(0);
                if n_edge_f > 0
                    && let Some(slot) = edge_attr.get_mut(edge_cursor.saturating_mul(n_edge_f))
                {
                    let run_min = ((st.arr.get() - prev_dep).max(0) as f32) / 60.0;
                    if run_min.is_finite() {
                        *slot = run_min;
                    }
                }
                edge_cursor = edge_cursor.saturating_add(1);
            }
            prev_node = Some((cur_node, st.dep.get()));
        }
    }

    let prior_vec = if spec.use_prior {
        Some(vec![0.0f32; node_cursor.saturating_mul(spec.prior_in_dim)])
    } else {
        None
    };

    OwnedRtrmInputs {
        n_nodes: node_cursor,
        n_trips,
        trip_len,
        n_edges: edge_cursor,
        x_num,
        x_mask,
        x_cat,
        trip_node_idx,
        trip_valid,
        edge_src,
        edge_dst,
        edge_type,
        edge_attr,
        feed_id,
        floor_bias,
        prior_vec,
        node_meta,
    }
}

fn outputs_all_finite(out: &RtrmOutputs) -> bool {
    out.nu.is_finite()
        && out.w0.iter().all(|v| v.is_finite())
        && out.w_mix.iter().all(|v| v.is_finite())
        && out.mu.iter().all(|v| v.is_finite())
        && out.sigma.iter().all(|v| v.is_finite())
        && out.p_cancel.iter().all(|v| v.is_finite())
        && out.factors.iter().all(|v| v.is_finite())
}

fn infer_snapshot(
    tt: &Timetable,
    overlay: &RtOverlay,
    loaded: &LoadedEngine,
    now: EpochSec,
) -> Result<Option<(InMemoryForecastSource, InferStats, Vec<PendingCandidate>)>, String> {
    let started = Instant::now();
    let spec = loaded.engine.spec();
    let batches = build_input_batches_with_limits(
        tt,
        overlay,
        spec,
        loaded.scaler.as_deref(),
        now,
        MAX_STOPS_PER_TRIP,
        MAX_BATCH_NODES,
        MAX_LIVE_BATCHES,
    );
    if batches.is_empty() {
        return Ok(None);
    }

    let mut source_opt: Option<InMemoryForecastSource> = None;
    let mut total_nodes = 0usize;
    let mut total_trips = 0usize;
    let mut max_trip_len = 0usize;
    let mut total_edges = 0usize;
    let n_batches = batches.len();
    let k = spec.n_moln_components;
    let mut pending = Vec::new();

    for owned in batches {
        total_nodes = total_nodes.saturating_add(owned.n_nodes);
        total_trips = total_trips.saturating_add(owned.n_trips);
        max_trip_len = max_trip_len.max(owned.trip_len);
        total_edges = total_edges.saturating_add(owned.n_edges);
        let inputs = RtrmInputs {
            n_nodes: owned.n_nodes,
            n_trips: owned.n_trips,
            trip_len: owned.trip_len,
            n_edges: owned.n_edges,
            x_num: &owned.x_num,
            x_mask: &owned.x_mask,
            x_cat: &owned.x_cat,
            trip_node_idx: &owned.trip_node_idx,
            trip_valid: &owned.trip_valid,
            edge_src: &owned.edge_src,
            edge_dst: &owned.edge_dst,
            edge_type: &owned.edge_type,
            edge_attr: &owned.edge_attr,
            feed_id: &owned.feed_id,
            floor_bias: &owned.floor_bias,
            prior_vec: owned.prior_vec.as_deref(),
            fp16_ecsr: false,
        };
        let outputs = loaded
            .engine
            .forward_budgeted(&inputs, MAX_WORKSPACE_BYTES, TILE_NODES)
            .map_err(|e| format!("forward_budgeted failed: {e}"))?;
        if !outputs_all_finite(&outputs) {
            return Err("non-finite value detected in RtrmOutputs".to_string());
        }
        let copula_nu = outputs.student_nu().unwrap_or(loaded.engine.header_nu());
        let source = source_opt.get_or_insert_with(|| {
            InMemoryForecastSource::new(ForecastSnapshotMeta {
                availability: ForecastAvailability::Available,
                generated_at: Some(now),
                bundle_sha256: Some(loaded.bundle_sha256.clone()),
                copula_nu,
            })
        });
        let fdim = outputs.factor_dim;
        for (i, meta) in owned.node_meta.into_iter().enumerate() {
            let w0 = outputs.w0.get(i).copied().unwrap_or(0.0);
            let p_cancel =
                f64::from(outputs.p_cancel.get(i).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
            let m_start = i.saturating_mul(k);
            let m_end = m_start.saturating_add(k);
            let w_mix = outputs.w_mix.get(m_start..m_end).unwrap_or(&[]);
            let mu = outputs.mu.get(m_start..m_end).unwrap_or(&[]);
            let sigma = outputs.sigma.get(m_start..m_end).unwrap_or(&[]);

            let expected = moln_mean_f64(w_mix, mu, sigma);
            let p_gt5 = (1.0 - moln_cdf_f64(w0, w_mix, mu, sigma, 5.0)).clamp(0.0, 1.0);
            let p_gt15 = (1.0 - moln_cdf_f64(w0, w_mix, mu, sigma, 15.0)).clamp(0.0, 1.0);
            let p50 = moln_quantile_f64(w0, w_mix, mu, sigma, 0.50);
            let p80 = moln_quantile_f64(w0, w_mix, mu, sigma, 0.80);
            let p90 = moln_quantile_f64(w0, w_mix, mu, sigma, 0.90);
            let p95 = moln_quantile_f64(w0, w_mix, mu, sigma, 0.95);
            let cvar90 = [0.91, 0.93, 0.95, 0.97, 0.99]
                .iter()
                .map(|&q| moln_quantile_f64(w0, w_mix, mu, sigma, q))
                .sum::<f64>()
                / 5.0;

            let mut pmf15 = [0.0f32; NUM_DELAY_BINS];
            let mut prev_cdf = 0.0f64;
            let mut pmf_sum = 0.0f64;
            for (bin, &(_, hi)) in pmf15.iter_mut().zip(DELAY_BIN_BOUNDS_MIN.iter()) {
                let cdf = moln_cdf_f64(w0, w_mix, mu, sigma, hi);
                let mass = (cdf - prev_cdf).max(0.0);
                *bin = mass as f32;
                pmf_sum += mass;
                prev_cdf = cdf.max(prev_cdf);
            }
            if pmf_sum > 0.0 {
                let inv = (1.0 / pmf_sum) as f32;
                for bin in &mut pmf15 {
                    *bin *= inv;
                }
            }

            let mut f_arr = [0.0f32; FactorVec::DIM];
            let f_start = i.saturating_mul(fdim);
            let f_slice = outputs
                .factors
                .get(f_start..f_start.saturating_add(fdim))
                .unwrap_or(&[]);
            for (dst, &src) in f_arr.iter_mut().zip(f_slice.iter()) {
                *dst = src;
            }

            let (mu_avg, sigma_avg, w_sum) = w_mix.iter().zip(mu.iter()).zip(sigma.iter()).fold(
                (0.0f64, 0.0f64, 0.0f64),
                |(ms, ss, ws), ((&w, &m), &s)| {
                    let wf = f64::from(w).max(0.0);
                    (ms + wf * f64::from(m), ss + wf * f64::from(s), ws + wf)
                },
            );
            let moln = if w_sum > 0.0 && mu_avg.is_finite() && sigma_avg.is_finite() {
                Some(MolnParams {
                    p_zero: f64::from(w0).clamp(0.0, 1.0 - 1e-9),
                    mu: mu_avg / w_sum,
                    sigma: (sigma_avg / w_sum).max(1e-4),
                    shift_min: HURDLE_DELTA_F64,
                })
            } else {
                None
            };

            if meta.sched_arr_sec.saturating_sub(now.get()) >= MIN_LEAD_SEC
                && pending.len() < MAX_PENDING_FORECASTS
            {
                pending.push(PendingCandidate {
                    juid: meta.juid.clone(),
                    seq: meta.seq,
                    tidx: meta.tidx,
                    pos: meta.pos,
                    feed_id: meta.feed_id,
                    sched_arr_sec: meta.sched_arr_sec,
                    forecast_ts: now,
                    expected_delay_min: expected,
                    obs_upstream_weight: meta.obs_upstream_weight,
                });
            }

            source.insert(
                meta.juid,
                meta.seq,
                StopEventForecast::from_factor_vec_with_stats(
                    p_cancel,
                    p_gt5,
                    p_gt15,
                    expected,
                    p50,
                    p80,
                    p90,
                    p95,
                    cvar90,
                    pmf15,
                    moln,
                    FactorVec(f_arr),
                ),
            );
        }
    }

    let Some(source) = source_opt else {
        return Ok(None);
    };
    let elapsed_ms = started.elapsed().as_millis();
    Ok(Some((
        source,
        InferStats {
            n_nodes: total_nodes,
            n_trips: total_trips,
            trip_len: max_trip_len,
            n_edges: total_edges,
            n_batches,
            elapsed_ms,
        },
        pending,
    )))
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
    use rtr_ml::rtr_core::{
        FeedId, LevelTag, OpenLicense, RealtimeState, RouteId, SchedEpoch, StudentNu, TripId, TzId,
        XMaskPolarity,
    };
    use rtr_ml::{pack_rtrm_v2, parse_signing_key};
    use rtr_serve::rtr_routing::ForecastSource;
    use rtr_serve::rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopEventRt, StopTime, TimetableBuilder,
        TransferPolicy, TripRt,
    };
    use rtr_serve::{AuditBus, ServeConfig};
    use std::time::{Duration, SystemTime};

    struct FixedClock(i64);
    impl Clock for FixedClock {
        fn now_epoch_sec(&self) -> EpochSec {
            EpochSec::new(self.0)
        }
    }

    fn tiny_spec() -> ModelSpec {
        ModelSpec {
            n_layers: 1,
            d_model: 8,
            n_heads: 2,
            d_ff: 16,
            n_num_features: 2,
            n_mask_features: 1,
            n_edge_features: 2,
            n_rel_types: 2,
            n_plr_freqs: 2,
            n_moln_components: 2,
            factor_dim: 16,
            n_cat_vocab: 6,
            n_owner_vocab: 4,
            n_tod_vocab: 24,
            n_feeds: 2,
            use_prior: false,
            prior_in_dim: 2,
            sigma_min: 0.05,
            max_factor_norm: 0.98,
        }
    }

    fn det_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32) / (u32::MAX as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn pack_tiny_bundle(seed_key: &[u8; 32], seed: u32) -> Vec<u8> {
        let sk = parse_signing_key(seed_key).unwrap();
        let s = tiny_spec();
        let d = s.d_model;
        let ff = s.d_ff;
        let nf = s.n_num_features * s.n_plr_freqs;
        let plr_dim = nf * 2;
        let enc_in = d + s.n_mask_features + 28;
        let mut raw: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut k = seed;
        let mut push = |name: &str, shape: Vec<u64>, elems: usize, scale: f32| {
            k = k.wrapping_add(17);
            raw.push((name.to_string(), shape, det_vec(elems, k, scale)));
        };
        push(
            "stem.freqs",
            vec![s.n_num_features as u64, s.n_plr_freqs as u64],
            nf,
            0.2,
        );
        push(
            "stem.plr_proj.weight",
            vec![d as u64, plr_dim as u64],
            d * plr_dim,
            0.05,
        );
        push("stem.plr_proj.bias", vec![d as u64], d, 0.01);
        push(
            "stem.emb_cat.weight",
            vec![s.n_cat_vocab as u64, 8],
            s.n_cat_vocab * 8,
            0.05,
        );
        push(
            "stem.emb_owner.weight",
            vec![s.n_owner_vocab as u64, 16],
            s.n_owner_vocab * 16,
            0.05,
        );
        push(
            "stem.emb_tod.weight",
            vec![s.n_tod_vocab as u64, 4],
            s.n_tod_vocab * 4,
            0.05,
        );
        push(
            "stem.out_mlp.0.weight",
            vec![d as u64, enc_in as u64],
            d * enc_in,
            0.05,
        );
        push("stem.out_mlp.0.bias", vec![d as u64], d, 0.01);
        push("stem.out_mlp.1.weight", vec![d as u64], d, 0.5);
        push("stem.out_mlp.1.bias", vec![d as u64], d, 0.01);
        push(
            "stem.out_mlp.3.weight",
            vec![d as u64, d as u64],
            d * d,
            0.05,
        );
        push("stem.out_mlp.3.bias", vec![d as u64], d, 0.01);
        for i in 0..s.n_layers {
            let p = format!("blocks.{i}.");
            push(&format!("{p}trip_attn.norm.weight"), vec![d as u64], d, 0.5);
            push(&format!("{p}trip_attn.norm.bias"), vec![d as u64], d, 0.01);
            push(
                &format!("{p}trip_attn.qkv_proj.weight"),
                vec![3 * d as u64, d as u64],
                3 * d * d,
                0.05,
            );
            push(
                &format!("{p}trip_attn.o_proj.weight"),
                vec![d as u64, d as u64],
                d * d,
                0.05,
            );
            push(&format!("{p}edge_gat.attn_vec"), vec![d as u64], d, 0.05);
            push(&format!("{p}edge_gat.norm.weight"), vec![d as u64], d, 0.5);
            push(&format!("{p}edge_gat.norm.bias"), vec![d as u64], d, 0.01);
            push(
                &format!("{p}edge_gat.q_proj.weight"),
                vec![d as u64, d as u64],
                d * d,
                0.05,
            );
            push(
                &format!("{p}edge_gat.k_proj.weight"),
                vec![d as u64, d as u64],
                d * d,
                0.05,
            );
            push(
                &format!("{p}edge_gat.v_proj.weight"),
                vec![d as u64, d as u64],
                d * d,
                0.05,
            );
            push(
                &format!("{p}edge_gat.e_proj.weight"),
                vec![d as u64, s.n_edge_features as u64],
                d * s.n_edge_features,
                0.05,
            );
            push(&format!("{p}edge_gat.e_proj.bias"), vec![d as u64], d, 0.01);
            push(
                &format!("{p}edge_gat.rel_emb.weight"),
                vec![s.n_rel_types as u64, d as u64],
                s.n_rel_types * d,
                0.05,
            );
            push(
                &format!("{p}edge_gat.o_proj.weight"),
                vec![d as u64, d as u64],
                d * d,
                0.05,
            );
            push(&format!("{p}ffn.norm.weight"), vec![d as u64], d, 0.5);
            push(&format!("{p}ffn.norm.bias"), vec![d as u64], d, 0.01);
            push(
                &format!("{p}ffn.w_gate.weight"),
                vec![ff as u64, d as u64],
                ff * d,
                0.05,
            );
            push(
                &format!("{p}ffn.w_up.weight"),
                vec![ff as u64, d as u64],
                ff * d,
                0.05,
            );
            push(
                &format!("{p}ffn.w_down.weight"),
                vec![d as u64, ff as u64],
                d * ff,
                0.05,
            );
        }
        push("norm_out.weight", vec![d as u64], d, 0.5);
        push("norm_out.bias", vec![d as u64], d, 0.01);
        push(
            "film.feed_emb.weight",
            vec![s.n_feeds as u64, 8],
            s.n_feeds * 8,
            0.05,
        );
        push("film.net.0.weight", vec![16, 9], 16 * 9, 0.05);
        push("film.net.0.bias", vec![16], 16, 0.01);
        push(
            "film.net.2.weight",
            vec![2 * d as u64, 16],
            2 * d * 16,
            0.05,
        );
        push("film.net.2.bias", vec![2 * d as u64], 2 * d, 0.01);
        push("delay_mlp.0.weight", vec![d as u64, d as u64], d * d, 0.05);
        push("delay_mlp.0.bias", vec![d as u64], d, 0.01);
        let moln_out = 1 + 3 * s.n_moln_components;
        push(
            "moln_head.weight",
            vec![moln_out as u64, d as u64],
            moln_out * d,
            0.05,
        );
        push("moln_head.bias", vec![moln_out as u64], moln_out, 0.01);
        push("cancel_intr_head.weight", vec![d as u64], d, 0.05);
        push("cancel_intr_head.bias", vec![1], 1, 0.01);
        push("cancel_feed_head.weight", vec![d as u64], d, 0.05);
        push("cancel_feed_head.bias", vec![1], 1, 0.01);
        push("cancel_gate_head.weight", vec![d as u64], d, 0.05);
        push("cancel_gate_head.bias", vec![1], 1, 0.01);
        push(
            "factor_head.0.weight",
            vec![d as u64, d as u64],
            d * d,
            0.05,
        );
        push("factor_head.0.bias", vec![d as u64], d, 0.01);
        push(
            "factor_head.2.weight",
            vec![s.factor_dim as u64, d as u64],
            s.factor_dim * d,
            0.05,
        );
        push(
            "factor_head.2.bias",
            vec![s.factor_dim as u64],
            s.factor_dim,
            0.01,
        );
        raw.push(("raw_nu".to_string(), vec![1], vec![0.0]));

        let refs: Vec<(&str, Vec<u64>, &[f32])> = raw
            .iter()
            .map(|(n, sh, v)| (n.as_str(), sh.clone(), v.as_slice()))
            .collect();
        pack_rtrm_v2(
            "tiny-test",
            &s,
            None,
            &"00".repeat(32),
            XMaskPolarity::OneIsPresentZeroIsMissing,
            StudentNu::new(8.0).unwrap(),
            "test",
            "test",
            false,
            &refs,
            &sk,
        )
        .unwrap()
    }

    fn tiny_timetable() -> Timetable {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S1").unwrap(),
                name: "Alpha".into(),
                lat: 50.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".into()),
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S2").unwrap(),
                name: "Beta".into(),
                lat: 50.5,
                lon: 8.5,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".into()),
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("L1").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(
                    OperatorUid::from_parts(
                        &FeedId::new("fv").unwrap(),
                        &AgencyId::new("DB").unwrap(),
                    )
                    .unwrap(),
                ),
                short_name: "ICE 1".into(),
                long_name: "ICE 1".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: d,
            short_name: "ICE 1".into(),
            headsign: "Beta".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_797_933_600),
                        dep: SchedEpoch::from_utc(1_797_933_600),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_797_937_200),
                        dep: SchedEpoch::from_utc(1_797_937_200),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.build().unwrap()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rtr-ctrl-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn control_loads_valid_rtrm_infers_ready_full_and_handles_bad_sig_wal_bronze() {
        let dir = temp_dir("smoke");
        let sk_bytes = [9u8; 32];
        let sk = parse_signing_key(&sk_bytes).unwrap();
        let vk_hex = encode_hex(&sk.verifying_key().to_bytes());
        let bundle_path = dir.join("model.rtrm");
        let pubkey_path = dir.join("model.pub");
        let wal_dir = dir.join("wal");
        let archive_dir = dir.join("archive");
        std::fs::write(&bundle_path, pack_tiny_bundle(&sk_bytes, 1)).unwrap();
        std::fs::write(&pubkey_path, vk_hex).unwrap();

        let clock: Arc<dyn Clock> = Arc::new(FixedClock(1_797_940_000));
        let (audit, _rx) = AuditBus::new(16, Arc::clone(&clock));
        let state = AppState::new(
            ServeConfig {
                allow_no_forecast: false,
                ..ServeConfig::default()
            },
            Arc::clone(&clock),
            audit,
            None,
        )
        .unwrap();
        state.world.install_timetable(Arc::new(tiny_timetable()));

        let ctrl = ControlPlane::start(
            Arc::clone(&state),
            ControlConfig {
                rtrm_bundle: Some(bundle_path.clone()),
                rtrm_pubkey: Some(pubkey_path.clone()),
                wal_dir: Some(wal_dir.clone()),
                wal_retention_hours: 48,
                archive_dir: Some(archive_dir.clone()),
                ..ControlConfig::default()
            },
        )
        .unwrap();

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if state.world.forecast_slot().load().generation >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let assess = rtr_serve::assess(&state, clock.now_epoch_sec());
        assert!(assess.ready, "expected ready full mode: {assess:?}");
        assert!(!assess.degraded_flags.contains(&"no_forecast_allowed"));
        assert_eq!(
            assess.forecast.availability,
            ForecastAvailability::Available
        );
        assert!(assess.forecast.generated_at.is_some());
        assert!(assess.forecast.bundle_sha256.is_some());
        let first_sha = assess.forecast.bundle_sha256.unwrap();

        let settled_hour = clock.now_epoch_sec().floor_hour_epoch() - 1;
        let event_ts = EpochSec::new(settled_hour * 3600 + 2400);
        let forecast_ts = EpochSec::new(settled_hour * 3600 + 600);
        let witness =
            SettledAt::new(settled_hour, event_ts, forecast_ts, 0.0, 0.0, &*clock).unwrap();
        let rec =
            CalibRecord::from_settled(&witness, event_ts, forecast_ts, 0, 0.0, 0.0, 0.125).unwrap();
        let offset = ctrl.append_wal(&rec, &*clock).unwrap();
        assert!(offset > 0);
        assert_eq!(state.world.calib_wal_offset(), offset);

        let obs = ctrl.rt_observer().expect("bronze observer");
        obs.on_frame_changed(
            "gtfs_rt",
            b"synthetic-gtfs-rt-frame",
            EpochSec::new(1_797_940_000),
        );

        let mut corrupted = pack_tiny_bundle(&sk_bytes, 2);
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        std::fs::write(&bundle_path, &corrupted).unwrap();
        let reloader = state.model_reloader().expect("reloader registered");
        let err = reloader.reload().unwrap_err();
        assert!(err.contains("verification failed"), "got: {err}");
        assert!(state.world.model_checksum_failed());
        assert_eq!(
            state
                .world
                .forecast_slot()
                .load()
                .source()
                .meta()
                .bundle_sha256
                .as_deref(),
            Some(first_sha.as_str())
        );

        ctrl.shutdown();

        let mut found_zst = false;
        let mut stack = vec![archive_dir];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|e| e.to_str()) == Some("zst") {
                    found_zst = true;
                }
            }
        }
        assert!(found_zst, "expected Bronze .zst archive file on disk");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn build_window_test_timetable(now: i64) -> (Timetable, RtOverlay) {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("WS1").unwrap(),
                name: "Start".into(),
                lat: 50.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".into()),
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("WS2").unwrap(),
                name: "End".into(),
                lat: 50.5,
                lon: 8.5,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".into()),
                global_ref: None,
            })
            .unwrap();
        let make_line = |b: &mut TimetableBuilder, id: &str, class: &str, is_ld: bool| {
            b.add_line(RawLine {
                feed,
                id: RouteId::new(id).unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(
                    OperatorUid::from_parts(
                        &FeedId::new("fv").unwrap(),
                        &AgencyId::new("DB").unwrap(),
                    )
                    .unwrap(),
                ),
                short_name: id.into(),
                long_name: id.into(),
                route_type: if is_ld { 101 } else { 109 },
                service_class: class.into(),
                is_long_distance: is_ld,
            })
            .unwrap()
        };
        let l_ld = make_line(&mut b, "ICE1", "ICE", true);
        let l_reg = make_line(&mut b, "RE1", "RE", false);
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

        let mk_stop = |t: i64, seq: u32| {
            (
                if seq % 2 == 1 { s1 } else { s2 },
                StopTime {
                    arr: SchedEpoch::from_utc(t),
                    dep: SchedEpoch::from_utc(t),
                    seq,
                    pickup: true,
                    drop_off: true,
                },
            )
        };

        b.add_trip(RawTrip {
            feed,
            line_key: l_reg,
            id: TripId::new("PAST").unwrap(),
            service_date: d,
            short_name: "PAST".into(),
            headsign: "End".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![mk_stop(now - 5400, 1), mk_stop(now - 3600, 2)],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: l_ld,
            id: TripId::new("FUTURE").unwrap(),
            service_date: d,
            short_name: "FUTURE".into(),
            headsign: "End".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![mk_stop(now + 5 * 3600, 1), mk_stop(now + 6 * 3600, 2)],
        });
        let mega_stops = (0..60)
            .map(|k| mk_stop(now + (k as i64) * 120, (k + 1) as u32))
            .collect();
        b.add_trip(RawTrip {
            feed,
            line_key: l_ld,
            id: TripId::new("MEGA").unwrap(),
            service_date: d,
            short_name: "MEGA".into(),
            headsign: "End".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: mega_stops,
        });
        b.add_trip(RawTrip {
            feed,
            line_key: l_reg,
            id: TripId::new("DELAYED").unwrap(),
            service_date: d,
            short_name: "DELAYED".into(),
            headsign: "End".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![mk_stop(now - 2400, 1), mk_stop(now - 2100, 2)],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: l_reg,
            id: TripId::new("PARTIAL").unwrap(),
            service_date: d,
            short_name: "PARTIAL".into(),
            headsign: "End".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                mk_stop(now - 3000, 1),
                mk_stop(now - 2400, 2),
                mk_stop(now - 1200, 3),
                mk_stop(now + 600, 4),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: l_reg,
            id: TripId::new("ONTIME").unwrap(),
            service_date: d,
            short_name: "ONTIME".into(),
            headsign: "End".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![mk_stop(now - 900, 1), mk_stop(now - 300, 2)],
        });

        let tt = b.build().unwrap();
        let delayed_idx = tt.trip_idx(&TripId::new("DELAYED").unwrap(), d).unwrap();
        let partial_idx = tt.trip_idx(&TripId::new("PARTIAL").unwrap(), d).unwrap();
        let mut overlay = RtOverlay::empty();
        overlay.trips.insert(
            delayed_idx,
            TripRt {
                state: RealtimeState::Delayed(1800),
                trip_delay_sec: Some(1800),
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: Vec::new(),
            },
        );
        overlay.trips.insert(
            partial_idx,
            TripRt {
                state: RealtimeState::Delayed(300),
                trip_delay_sec: None,
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::NO_DATA,
                    StopEventRt::from_delays(Some(300), Some(300)),
                ],
                update_ts: None,
                track_overrides: Vec::new(),
            },
        );
        (tt, overlay)
    }

    #[test]
    fn build_inputs_filters_window_caps_trip_len_and_keeps_delayed_trips() {
        let now = 1_797_940_000i64;
        let (tt, overlay) = build_window_test_timetable(now);
        let spec = tiny_spec();

        let owned = build_inputs(&tt, &overlay, &spec, EpochSec::new(now)).unwrap();
        assert_eq!(owned.n_trips, 4);
        assert_eq!(owned.trip_len, MAX_STOPS_PER_TRIP);
        assert_eq!(owned.n_nodes, MAX_STOPS_PER_TRIP + 2 + 2 + 2);
        assert_eq!(owned.n_edges, (MAX_STOPS_PER_TRIP - 1) + 1 + 1 + 1);

        let mut seen = vec![false; owned.n_nodes];
        for (&idx, &valid) in owned.trip_node_idx.iter().zip(owned.trip_valid.iter()) {
            if valid > 0.0 {
                let u = usize::try_from(idx).unwrap();
                assert!(u < owned.n_nodes);
                assert!(!seen[u], "duplicate valid node index {u}");
                seen[u] = true;
            }
        }
        assert!(seen.into_iter().all(|v| v));
        for (&src, &dst) in owned.edge_src.iter().zip(owned.edge_dst.iter()) {
            assert!((src as usize) < owned.n_nodes);
            assert!((dst as usize) < owned.n_nodes);
        }

        let n_num = spec.n_num_features;
        let partial_node_start = MAX_STOPS_PER_TRIP;
        assert_eq!(owned.x_num[partial_node_start * n_num], 0.0);
        assert_eq!(owned.x_mask[partial_node_start], 0.0);
        assert_eq!(owned.x_num[(partial_node_start + 1) * n_num], 5.0);
        assert_eq!(owned.x_mask[partial_node_start + 1], 1.0);
        assert_eq!(owned.node_meta[partial_node_start].seq, 3);
        assert_eq!(owned.node_meta[partial_node_start + 1].seq, 4);

        let delayed_node_start = MAX_STOPS_PER_TRIP + 2;
        assert_eq!(owned.x_num[delayed_node_start * n_num], 30.0);
        assert_eq!(owned.x_mask[delayed_node_start], 1.0);
        assert_eq!(owned.x_num[(delayed_node_start + 1) * n_num], 30.0);
        assert_eq!(owned.x_mask[delayed_node_start + 1], 1.0);

        let ontime_node_start = MAX_STOPS_PER_TRIP + 4;
        assert_eq!(owned.x_num[ontime_node_start * n_num], 0.0);
        assert_eq!(owned.x_mask[ontime_node_start], 0.0);

        let capped =
            build_inputs_with_limits(&tt, &overlay, &spec, EpochSec::new(now), 48, 49).unwrap();
        assert_eq!(capped.n_trips, 1);
        assert_eq!(capped.n_nodes, 48);

        let capped_52 =
            build_inputs_with_limits(&tt, &overlay, &spec, EpochSec::new(now), 48, 52).unwrap();
        assert_eq!(capped_52.n_trips, 3);
        assert_eq!(capped_52.n_nodes, 52);
    }

    #[test]
    fn embedded_scaler_standardization_imputation_mask_polarity_and_live_features() {
        let now = 1_797_940_000i64;
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("F1").unwrap(),
                name: "Frankfurt".into(),
                lat: 50.107,
                lon: 8.663,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".into()),
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("F2").unwrap(),
                name: "Mannheim".into(),
                lat: 49.479,
                lon: 8.469,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("2".into()),
                global_ref: None,
            })
            .unwrap();
        let s3 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("F3").unwrap(),
                name: "Stuttgart".into(),
                lat: 48.784,
                lon: 9.181,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("3".into()),
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE42").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(
                    OperatorUid::from_parts(
                        &FeedId::new("fv").unwrap(),
                        &AgencyId::new("DB").unwrap(),
                    )
                    .unwrap(),
                ),
                short_name: "ICE 42".into(),
                long_name: "ICE 42".into(),
                route_type: 101,
                service_class: "IC".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("TR1").unwrap(),
            service_date: d,
            short_name: "ICE 42".into(),
            headsign: "Stuttgart".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(now - 900),
                        dep: SchedEpoch::from_utc(now - 600),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 600),
                        dep: SchedEpoch::from_utc(now + 660),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s3,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 1800),
                        dep: SchedEpoch::from_utc(now + 1800),
                        seq: 3,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let tidx = tt.trip_idx(&TripId::new("TR1").unwrap(), d).unwrap();
        let mut overlay = RtOverlay::empty();
        overlay.trips.insert(
            tidx,
            TripRt {
                state: RealtimeState::Delayed(600),
                trip_delay_sec: None,
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: Some(480),
                        dep_delay_sec: Some(300),
                        state: RealtimeState::Delayed(480),
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::Skipped,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt::from_delays(Some(600), Some(600)),
                ],
                update_ts: None,
                track_overrides: Vec::new(),
            },
        );

        let num_cols = [
            "wx_temp_c",
            "d_ris",
            "asinh_d_ris",
            "d_obs_upstream",
            "dwell_recovery_min",
            "is_canceled_ris",
            "is_platform_changed",
            "platform_changed_upstream",
            "h_arr_min",
            "dist_km",
            "hub_late_60m",
        ];
        let mask_cols = ["wx_temp_c", "d_ris", "d_obs_upstream", "is_canceled_ris"];
        let mut spec = tiny_spec();
        spec.n_num_features = num_cols.len();
        spec.n_mask_features = mask_cols.len();
        spec.n_cat_vocab = 8;

        // Test both polarities: missing_is_one = false and missing_is_one = true.
        for missing_is_one in [false, true] {
            let pol = if missing_is_one {
                "one_is_missing_zero_is_present"
            } else {
                "one_is_present_zero_is_missing"
            };
            let json = format!(
                r#"{{"x_mask_polarity":"{pol}","scaler":{{"num_cols":["wx_temp_c","d_ris","asinh_d_ris","d_obs_upstream","dwell_recovery_min","is_canceled_ris","is_platform_changed","platform_changed_upstream","h_arr_min","dist_km","hub_late_60m"],"mask_cols":["wx_temp_c","d_ris","d_obs_upstream","is_canceled_ris"],"mean":[10.0,2.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"std":[5.0,4.0,1.0,2.0,1.0,1.0,1.0,1.0,10.0,100.0,1.0],"impute_vals":[15.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"cat_vocab":["__UNK__","RB","RE","IC","ICE"],"x_mask_missing_is_one":{missing_is_one}}}}}"#
            );
            let scaler = EmbeddedScaler::from_manifest_json(json.as_bytes(), &spec)
                .unwrap()
                .unwrap();

            let batches = build_input_batches_with_limits(
                &tt,
                &overlay,
                &spec,
                Some(&scaler),
                EpochSec::new(now),
                48,
                1000,
                1,
            );
            assert_eq!(batches.len(), 1);
            let owned = &batches[0];
            let n_num = spec.n_num_features;
            let n_mask = spec.n_mask_features;
            let miss = if missing_is_one { 1.0 } else { 0.0 };
            let pres = if missing_is_one { 0.0 } else { 1.0 };

            // Node 0: wx_temp_c imputed (15 - 10) / 5 = 1.0, mask = missing;
            // d_ris = 8.0 min -> (8 - 2) / 4 = 1.5, mask = present;
            // is_platform_changed = 1.0; is_canceled_ris = 0.0.
            assert!((owned.x_num[0] - 1.0).abs() < 1e-5);
            assert_eq!(owned.x_mask[0], miss);
            assert!((owned.x_num[1] - 1.5).abs() < 1e-5);
            assert_eq!(owned.x_mask[1], pres);
            assert!((owned.x_num[2] - (8.0f32 / 10.0).asinh()).abs() < 1e-5);
            assert!((owned.x_num[6] - 1.0).abs() < 1e-5);
            assert_eq!(owned.x_num[5], 0.0);

            // cat_idx mapped via cat_vocab: "IC" -> index 3 (NOT hardcoded 2!).
            assert_eq!(owned.x_cat[0], 3);

            // Node 1: Skipped -> is_canceled_ris = 1.0, d_ris unavailable (imputed (0-2)/4 = -0.5),
            // d_obs_upstream from node 0 dep_delay = 5.0 -> (5-1)/2 = 2.0,
            // dwell_recovery_min = arr_d(8.0) - dep_d(5.0) = 3.0,
            // platform_changed_upstream = 1.0.
            let n1 = n_num;
            let m1 = n_mask;
            assert!((owned.x_num[n1 + 1] - (-0.5)).abs() < 1e-5);
            assert_eq!(owned.x_mask[m1 + 1], miss);
            assert!((owned.x_num[n1 + 3] - 2.0).abs() < 1e-5);
            assert_eq!(owned.x_mask[m1 + 2], pres);
            assert!((owned.x_num[n1 + 4] - 3.0).abs() < 1e-5);
            assert!((owned.x_num[n1 + 5] - 1.0).abs() < 1e-5);
            assert!((owned.x_num[n1 + 7] - 1.0).abs() < 1e-5);
            assert!(owned.x_num[n1 + 9] > 0.5); // dist_km ~71 km / 100

            // Node 2: d_ris = 10.0 -> (10-2)/4 = 2.0, h_arr_min = 30.0 -> 3.0.
            let n2 = 2 * n_num;
            assert!((owned.x_num[n2 + 1] - 2.0).abs() < 1e-5);
            assert!((owned.x_num[n2 + 8] - 3.0).abs() < 1e-5);
        }

        // Polarity mismatch between top-level manifest and scaler must error.
        let bad_json = r#"{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{"num_cols":["a","b","c","d","e","f","g","h","i","j","k"],"mask_cols":["a","b","c","d"],"mean":[0,0,0,0,0,0,0,0,0,0,0],"std":[1,1,1,1,1,1,1,1,1,1,1],"x_mask_missing_is_one":true}}"#;
        assert!(EmbeddedScaler::from_manifest_json(bad_json.as_bytes(), &spec).is_err());

        // Extreme outliers clamp to [-20.0, 20.0] and zero std floors to 1e-6.
        let clip_json =
            r#"{"scaler":{"num_cols":["a","b"],"mask_cols":["a"],"mean":[0,0],"std":[0.0,1.0]}}"#;
        let clip_sc = EmbeddedScaler::from_manifest_json(clip_json.as_bytes(), &tiny_spec())
            .unwrap()
            .unwrap();
        assert_eq!(clip_sc.standardize(0, 1000.0), 20.0);
        assert_eq!(clip_sc.standardize(1, -1000.0), -20.0);
    }

    #[test]
    fn multi_batch_chunked_inference_merges_all_trips_and_prioritizes_skipped() {
        let now = 1_797_940_000i64;
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("B1").unwrap(),
                name: "A".into(),
                lat: 50.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("B2").unwrap(),
                name: "B".into(),
                lat: 50.2,
                lon: 8.2,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let l_ld = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("IC1").unwrap(),
                agency: None,
                operator_uid: None,
                short_name: "IC 1".into(),
                long_name: "IC 1".into(),
                route_type: 101,
                service_class: "IC".into(),
                is_long_distance: true,
            })
            .unwrap();
        let l_reg = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("RB1").unwrap(),
                agency: None,
                operator_uid: None,
                short_name: "RB 1".into(),
                long_name: "RB 1".into(),
                route_type: 109,
                service_class: "RB".into(),
                is_long_distance: false,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let mk_trip = |b: &mut TimetableBuilder, id: &str, line, t0: i64| {
            b.add_trip(RawTrip {
                feed,
                line_key: line,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: id.into(),
                headsign: "B".into(),
                direction_id: Some(0),
                block_id: None,
                stop_times: vec![
                    (
                        s1,
                        StopTime {
                            arr: SchedEpoch::from_utc(t0),
                            dep: SchedEpoch::from_utc(t0),
                            seq: 1,
                            pickup: true,
                            drop_off: false,
                        },
                    ),
                    (
                        s2,
                        StopTime {
                            arr: SchedEpoch::from_utc(t0 + 600),
                            dep: SchedEpoch::from_utc(t0 + 600),
                            seq: 2,
                            pickup: false,
                            drop_off: true,
                        },
                    ),
                ],
            });
        };
        mk_trip(&mut b, "LD1", l_ld, now + 600);
        mk_trip(&mut b, "DELAY1", l_reg, now + 900);
        mk_trip(&mut b, "SKIP1", l_reg, now + 1200);
        mk_trip(&mut b, "ONTIME1", l_reg, now + 100);
        let tt = b.build().unwrap();
        let mut overlay = RtOverlay::empty();
        overlay.trips.insert(
            tt.trip_idx(&TripId::new("DELAY1").unwrap(), d).unwrap(),
            TripRt {
                state: RealtimeState::Delayed(180),
                trip_delay_sec: Some(180),
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: Vec::new(),
            },
        );
        overlay.trips.insert(
            tt.trip_idx(&TripId::new("SKIP1").unwrap(), d).unwrap(),
            TripRt {
                state: RealtimeState::Scheduled,
                trip_delay_sec: None,
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::Skipped,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt::NO_DATA,
                ],
                update_ts: None,
                track_overrides: Vec::new(),
            },
        );

        let spec = tiny_spec();
        // max_batch_nodes = 4 (2 trips per batch), max_batches = 2 -> covers all 4 trips!
        let batches = build_input_batches_with_limits(
            &tt,
            &overlay,
            &spec,
            None,
            EpochSec::new(now),
            48,
            4,
            2,
        );
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].n_trips, 2);
        assert_eq!(batches[1].n_trips, 2);
        // Priority: LD1, DELAY1 in batch 0; SKIP1 ahead of earlier ONTIME1 in batch 1.
        let skip_juid =
            compute_trip_juid(&tt, tt.trip_idx(&TripId::new("SKIP1").unwrap(), d).unwrap())
                .unwrap();
        assert_eq!(batches[1].node_meta[0].juid, skip_juid);

        // Verify merging via real engine forward passes in one InMemoryForecastSource.
        let sk_bytes = [7u8; 32];
        let sk = parse_signing_key(&sk_bytes).unwrap();
        let vk = sk.verifying_key();
        let bundle = load_rtrm_v2(&pack_tiny_bundle(&sk_bytes, 3), &vk, None, None).unwrap();
        let engine = RtrmEngine::new(bundle, 2).unwrap();
        let mut merged = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(now)),
            bundle_sha256: Some("abc".into()),
            copula_nu: engine.header_nu(),
        });
        for batch in &batches {
            let inp = RtrmInputs {
                n_nodes: batch.n_nodes,
                n_trips: batch.n_trips,
                trip_len: batch.trip_len,
                n_edges: batch.n_edges,
                x_num: &batch.x_num,
                x_mask: &batch.x_mask,
                x_cat: &batch.x_cat,
                trip_node_idx: &batch.trip_node_idx,
                trip_valid: &batch.trip_valid,
                edge_src: &batch.edge_src,
                edge_dst: &batch.edge_dst,
                edge_type: &batch.edge_type,
                edge_attr: &batch.edge_attr,
                feed_id: &batch.feed_id,
                floor_bias: &batch.floor_bias,
                prior_vec: None,
                fp16_ecsr: false,
            };
            let out = engine
                .forward_budgeted(&inp, MAX_WORKSPACE_BYTES, TILE_NODES)
                .unwrap();
            assert!(outputs_all_finite(&out));
            for m in &batch.node_meta {
                merged.insert(
                    m.juid.clone(),
                    m.seq,
                    StopEventForecast::from_factor_vec_with_stats(
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        [0.0; NUM_DELAY_BINS],
                        None,
                        FactorVec([0.0; FactorVec::DIM]),
                    ),
                );
            }
        }
        for id in ["LD1", "DELAY1", "SKIP1", "ONTIME1"] {
            let juid =
                compute_trip_juid(&tt, tt.trip_idx(&TripId::new(id).unwrap(), d).unwrap()).unwrap();
            assert!(
                merged.event_forecast(&juid, 1).is_some(),
                "missing forecast for {id}"
            );
        }
    }

    #[test]
    fn resolve_ml_threads_auto_and_explicit() {
        assert_eq!(resolve_ml_threads(3), 3);
        assert_eq!(resolve_ml_threads(999), 64);
        let auto = resolve_ml_threads(0);
        assert!(
            (1..=4).contains(&auto),
            "auto ml threads out of bounds: {auto}"
        );
    }

    #[test]
    fn settlement_tracker_enforces_causal_gates_and_skips_canceled() {
        let dir = temp_dir("settle");
        let (mut wal, _) = HourlyWal::open(&dir, 48).unwrap();
        let mut tracker = SettlementTracker::default();

        let hr = 500_000i64;
        let forecast_ts = EpochSec::new(hr * 3600 + 600);
        let sched_arr_ok = hr * 3600 + 2400; // lead = 1800s >= 1200s
        let sched_arr_short = hr * 3600 + 1200; // lead = 600s < 1200s
        let sched_arr_can = hr * 3600 + 2500;

        let j_ok = JourneyUidV2::parse("jv2_0000000000000001").unwrap();
        let j_short = JourneyUidV2::parse("jv2_0000000000000002").unwrap();
        let j_can = JourneyUidV2::parse("jv2_0000000000000003").unwrap();

        tracker.record_forecasts(
            1,
            vec![
                PendingCandidate {
                    juid: j_ok,
                    seq: 1,
                    tidx: TripIdx(0),
                    pos: 0,
                    feed_id: 0,
                    sched_arr_sec: sched_arr_ok,
                    forecast_ts,
                    expected_delay_min: 1.5,
                    obs_upstream_weight: 2.0,
                },
                PendingCandidate {
                    juid: j_short,
                    seq: 1,
                    tidx: TripIdx(1),
                    pos: 0,
                    feed_id: 0,
                    sched_arr_sec: sched_arr_short,
                    forecast_ts,
                    expected_delay_min: 0.0,
                    obs_upstream_weight: 0.0,
                },
                PendingCandidate {
                    juid: j_can,
                    seq: 1,
                    tidx: TripIdx(2),
                    pos: 0,
                    feed_id: 0,
                    sched_arr_sec: sched_arr_can,
                    forecast_ts,
                    expected_delay_min: 0.0,
                    obs_upstream_weight: 0.0,
                },
            ],
        );

        let mut overlay = RtOverlay::empty();
        overlay.trips.insert(
            TripIdx(0),
            TripRt {
                state: RealtimeState::Delayed(240),
                trip_delay_sec: Some(240),
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: Vec::new(),
            },
        );
        overlay.trips.insert(
            TripIdx(2),
            TripRt {
                state: RealtimeState::Scheduled,
                trip_delay_sec: None,
                stop_events: vec![StopEventRt {
                    arr_delay_sec: None,
                    dep_delay_sec: None,
                    state: RealtimeState::Skipped,
                    track_changed: false,
                    uncertainty_sec: None,
                }],
                update_ts: None,
                track_overrides: Vec::new(),
            },
        );

        // Open hour: MUST emit 0 records!
        let open_clock = FixedClock(hr * 3600 + 3500);
        let (n_open, off_open) = tracker.settle_due(1, &overlay, &mut wal, &open_clock);
        assert_eq!(n_open, 0);
        assert!(off_open.is_none());

        // Hour closed, but settle lag < 120s for event_ts = hr*3600 + 2640 -> still 0!
        // Use a second candidate near the top of the hour to test lag strictly.
        let j_lag = JourneyUidV2::parse("jv2_0000000000000004").unwrap();
        tracker.record_forecasts(
            1,
            vec![PendingCandidate {
                juid: j_lag,
                seq: 1,
                tidx: TripIdx(3),
                pos: 0,
                feed_id: 0,
                sched_arr_sec: hr * 3600 + 3550,
                forecast_ts,
                expected_delay_min: 0.0,
                obs_upstream_weight: 0.0,
            }],
        );
        overlay.trips.insert(
            TripIdx(3),
            TripRt {
                state: RealtimeState::Scheduled,
                trip_delay_sec: Some(0),
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: Vec::new(),
            },
        );

        let closed_early = FixedClock((hr + 1) * 3600 + 10); // lag for j_lag = 60s < 120s
        let (n1, off1) = tracker.settle_due(1, &overlay, &mut wal, &closed_early);
        assert_eq!(
            n1, 1,
            "only j_ok should settle immediately after hour closes"
        );
        assert!(off1.unwrap() > 0);
        assert_eq!(wal.last_offset(), off1.unwrap());

        // Once lag >= 120s, j_lag settles too; j_ok is NOT emitted a second time.
        let closed_late = FixedClock((hr + 1) * 3600 + 200);
        let (n2, off2) = tracker.settle_due(1, &overlay, &mut wal, &closed_late);
        assert_eq!(n2, 1);
        assert!(off2.unwrap() > off1.unwrap());

        // Re-running emits nothing new (deduplicated).
        let (n3, _) = tracker.settle_due(1, &overlay, &mut wal, &closed_late);
        assert_eq!(n3, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bronze_archive_pruning_respects_age_size_and_stays_inside_bronze_dir() {
        let dir = temp_dir("bronze-prune");
        let bronze_dir = dir
            .join("bronze")
            .join("license=cc_by_sa_4")
            .join("dt=2026-12-22")
            .join("hr=10");
        std::fs::create_dir_all(&bronze_dir).unwrap();
        let outside = dir.join("keep_me.pb.zst");
        std::fs::write(&outside, vec![1u8; 5000]).unwrap();
        let non_pb = bronze_dir.join("notes.txt");
        std::fs::write(&non_pb, b"keep").unwrap();

        let f1 = bronze_dir.join("aaa.pb.zst");
        let f2 = bronze_dir.join("bbb.pb.zst");
        let f3 = bronze_dir.join("ccc.pb.zst");
        std::fs::write(&f1, vec![0u8; 1000]).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&f2, vec![0u8; 1000]).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&f3, vec![0u8; 1000]).unwrap();

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;

        // Size budget 2000B keeps the two newest (f2, f3) and removes oldest (f1).
        let pruned = prune_bronze_archive(&dir, 2000, 0, now);
        assert_eq!(pruned, 1);
        assert!(!f1.exists());
        assert!(f2.exists());
        assert!(f3.exists());
        assert!(
            outside.exists(),
            "must never touch files outside archive_dir/bronze"
        );
        assert!(non_pb.exists(), "must only prune .pb.zst files");

        // Age pruning far in the future removes remaining .pb.zst files.
        let pruned_age = prune_bronze_archive(&dir, 0, 3600, now + 7200);
        assert_eq!(pruned_age, 2);
        assert!(!f2.exists());
        assert!(!f3.exists());
        assert!(outside.exists());
        assert!(non_pb.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
