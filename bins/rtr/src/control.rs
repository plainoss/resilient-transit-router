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
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Instant, UNIX_EPOCH};

use chrono::{Datelike, NaiveDate, Timelike};
use rtr_archive::{
    ArchiveWriter, BronzeFrameRequest, ZstdNdjsonCodec, try_load_upload_ack_watermarks,
};
use rtr_ml::rtr_core::{
    AgencyId, Clock, ClusterEpoch, ClusterId, EpochSec, FactorVec, JourneyUidKey, JourneyUidV2,
    MAX_OBS_UPSTREAM_WEIGHT, MIN_LEAD_SEC, OpenLicense, OpenPayload, OperatorUid, RTRM_ALIGNMENT,
    RTRM_HEADER_SIZE, RealtimeState, RtrmHeader, SETTLE_LAG_SEC, SettledAt, StopId, TripId,
    sha256_hex,
};
use rtr_ml::{
    CalibRecord, CancelCalibRecord, CancelCalibrator, CausalRecalibrator,
    DEFAULT_MIN_RECALIB_SAMPLES, HourlyWal, LatestWinsTrigger, MAX_RETENTION_HOURS,
    MIN_RETENTION_HOURS, ModelSpec, RECALIB_TAU_EFF, RtrmEngine, RtrmInputs, RtrmOutputs,
    apply_cancel_prob, load_rtrm_v2, moln_cdf_f64, moln_mean_f64, moln_quantile_f64,
    parse_verifying_key,
};
use rtr_serve::rtr_routing::{
    DELAY_BIN_BOUNDS_MIN, ForecastAvailability, ForecastSnapshotMeta, HolidayCalendar,
    InMemoryForecastSource, NUM_DELAY_BINS, StopEventForecast,
};
use rtr_serve::rtr_timetable::{
    ClusterIdx, LineIdx, RouteIdx, RtOverlay, Timetable, TripIdx, TripRt, haversine_m,
};
use rtr_serve::{
    AppState, ForecastSnapshot, FutureForecastScorer, FutureTripTarget, ModelReloadReport,
    ModelReloader, RtFrameObserver, WorldUpdateObserver,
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
const DEFAULT_LIVE_WINDOW_LOOKAHEAD_SEC: i64 = 6 * 3600;
const MAX_STOPS_PER_TRIP: usize = 48;
const DEFAULT_LIVE_MAX_STOPS_PER_TRIP: usize = 64;
const MAX_BATCH_NODES: usize = 131_072;
const DEFAULT_LIVE_MAX_BATCHES: usize = 4;
/// Far tier: trips departing between the near window end and this horizon are inferred on a
/// slower cadence so next-day itineraries also get forecasts (the near tier alone only
/// reaches `DEFAULT_LIVE_WINDOW_LOOKAHEAD_SEC`).
const DEFAULT_LIVE_FAR_LOOKAHEAD_SEC: i64 = 36 * 3600;
const DEFAULT_LIVE_FAR_INTERVAL_SEC: u64 = 900;
const DEFAULT_LIVE_FAR_MAX_BATCHES: usize = 16;
const DEFAULT_ARCHIVE_MAX_MB: u64 = 2048;
const DEFAULT_ARCHIVE_RETENTION_HOURS: u64 = 48;
const DEFAULT_ARCHIVE_INTERVAL_SECS: u64 = 300;
const UPLOAD_ACK_FILENAME: &str = ".upload_ack.json";
const MAX_PENDING_FORECASTS: usize = 200_000;
const PENDING_TTL_SEC: i64 = 48 * 3600;
const MAX_SETTLED_KEYS: usize = 250_000;
const MAX_LIVE_SCORE_ENTRIES: usize = 50_000;
const LIVE_SCORE_WINDOW_SEC: i64 = 24 * 3600;
const MAX_RT_HISTORY_ENTRIES: usize = 500_000;
const CALENDAR_HORIZON_WARN_DAYS: i64 = 180;
const LATE_THRESHOLD_SEC: i32 = 360;
const FEATURE_CLIP_ABS: f32 = 20.0;
const DEGENERATE_STD_EPS: f32 = 1e-3;
const TRAINED_MAX_HORIZON_MIN: f64 = 210.0;
const PRIOR_RAMP_START_MIN: f64 = 30.0;
const PRIOR_RAMP_END_MIN: f64 = 120.0;
const LIVE_ANCHOR_MIN_DELAY_MIN: f64 = 10.0;
const LIVE_ANCHOR_RECOVERY_FRAC: f64 = 0.20;
const LIVE_ANCHOR_MAX_RECOVERY_MIN: f64 = 15.0;
/// Minimum ML-visible trip count at which the overlay is considered populated
/// enough that subsequent small fluctuations do not bypass `ml_interval_secs`.
const COLD_START_RT_SETTLED_TRIPS: usize = 500;
/// Minimum absolute trip count before a cold-start RT jump triggers immediate re-inference.
const COLD_START_RT_JUMP_MIN_TRIPS: usize = 100;
const OBS_WEIGHT_MAX_EXCLUSIVE: f32 = MAX_OBS_UPSTREAM_WEIGHT - 0.01;
const MIN_PROB_CLAMP: f64 = 1e-6;

/// Conservative empirical 15-bin delay prior for unanchored long-distance (FV: ICE/IC/EC)
/// legs, aligned with `DELAY_BIN_BOUNDS_MIN` and `eval_audit.sqlite` realized rates at
/// `h >= 120m` (mean ~6.98m, P(>5m)=31.0%, P(>15m)=16.0%, monotonic density/min).
const FV_UNANCHORED_PMF15: [f32; NUM_DELAY_BINS] = [
    0.450, 0.100, 0.060, 0.043, 0.037, // <=5m: 0.690
    0.045, 0.050, 0.055, // 5..15m: 0.150
    0.045, 0.058, 0.033, 0.014, 0.007, 0.002, 0.001, // >15m: 0.160
];

/// Conservative empirical 15-bin delay prior for unanchored regional (RV: RE/RB/S/MEX)
/// legs, aligned with `DELAY_BIN_BOUNDS_MIN` and `eval_audit.sqlite` realized rates at
/// `h >= 120m` (mean ~1.86m, P(>5m)=9.4%, P(>15m)=1.8%, monotonic density/min).
const RV_UNANCHORED_PMF15: [f32; NUM_DELAY_BINS] = [
    0.580, 0.146, 0.085, 0.055, 0.040, // <=5m: 0.906
    0.030, 0.026, 0.020, // 5..15m: 0.076
    0.007, 0.0055, 0.003, 0.0013, 0.0007, 0.0003, 0.0002, // >15m: 0.018
];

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
    /// Minimum seconds between archived Bronze frames per `(license, feed_id)` (`0` = archive every changed frame).
    pub archive_interval_secs: u64,
    pub ml_threads: usize,
    pub ml_interval_secs: u64,
    pub live_lookahead_secs: i64,
    pub live_max_stops_per_trip: usize,
    pub live_max_batches: usize,
    /// Far-tier inference horizon in seconds (`<= live_lookahead_secs` disables the far tier).
    pub live_far_lookahead_secs: i64,
    /// Minimum seconds between far-tier inference passes.
    pub live_far_interval_secs: u64,
    /// Max sequential batches for one far-tier pass.
    pub live_far_max_batches: usize,
    pub calendar_json: Option<PathBuf>,
    pub enable_recalibrator: bool,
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
            archive_interval_secs: DEFAULT_ARCHIVE_INTERVAL_SECS,
            ml_threads: 0,
            ml_interval_secs: 120,
            live_lookahead_secs: DEFAULT_LIVE_WINDOW_LOOKAHEAD_SEC,
            live_max_stops_per_trip: DEFAULT_LIVE_MAX_STOPS_PER_TRIP,
            live_max_batches: DEFAULT_LIVE_MAX_BATCHES,
            live_far_lookahead_secs: DEFAULT_LIVE_FAR_LOOKAHEAD_SEC,
            live_far_interval_secs: DEFAULT_LIVE_FAR_INTERVAL_SEC,
            live_far_max_batches: DEFAULT_LIVE_FAR_MAX_BATCHES,
            calendar_json: None,
            enable_recalibrator: true,
        }
    }
}

/// Snapshot of online recalibration state (ready for Prometheus/World glue).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(dead_code)]
pub struct CalibrationMetrics {
    pub delay_offset_min: f64,
    pub cancel_delta_logit: f64,
    pub settled_n: usize,
    pub cancel_settled_n: usize,
    pub frozen: bool,
}

/// Summary of rolling 24h live scoring metrics (ready for Prometheus/World glue).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(dead_code)]
pub struct LiveScoreSummary {
    pub n: usize,
    pub n_delay: usize,
    pub n_cancel: usize,
    pub mae_min: Option<f64>,
    pub brier_gt15: Option<f64>,
    pub cancel_brier: Option<f64>,
    pub q90_coverage: Option<f64>,
}

/// Snapshot of live feature completeness metrics (ready for Prometheus/World glue).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(dead_code)]
pub struct LiveFeatureMetrics {
    pub imputation_ratio: f64,
    pub owner_unk_ratio: f64,
    pub n_nodes: usize,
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
    owner_vocab_idx: HashMap<String, i64>,
    x_mask_missing_is_one: bool,
}

fn normalize_token(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_uppercase()
}

/// Checks manifest JSON + `ModelSpec` and fails closed if the bundle requires a
/// LightGBM prior (`use_prior == true` or `prior_mode != "none"`).
fn validate_no_prior_required(manifest_bytes: &[u8], spec: &ModelSpec) -> Result<(), String> {
    let trimmed = trim_trailing_ascii_spaces(manifest_bytes);
    let mut prior_mode: Option<String> = None;
    if let Ok(text) = std::str::from_utf8(trimmed)
        && let Ok(root) = parse_json(text)
        && let Some(root_obj) = root.as_obj()
    {
        if let Some(m) = root_obj.get("prior_mode").and_then(JsonVal::as_str) {
            prior_mode = Some(m.trim().to_string());
        } else if let Some(ms_obj) = root_obj.get("model_spec").and_then(JsonVal::as_obj)
            && let Some(m) = ms_obj.get("prior_mode").and_then(JsonVal::as_str)
        {
            prior_mode = Some(m.trim().to_string());
        }
    }
    let bad_mode = prior_mode
        .as_deref()
        .is_some_and(|m| !m.eq_ignore_ascii_case("none"));
    if spec.use_prior || bad_mode {
        let mode_label =
            prior_mode
                .as_deref()
                .unwrap_or(if spec.use_prior { "enabled" } else { "none" });
        return Err(format!(
            "Model requires LightGBM prior (prior_mode={mode_label:?}, use_prior={}, prior_in_dim={}), which is not supported in pure-Rust rtr v2; deploy a prior_mode=\"none\" bundle such as s2_l4_can_only.rtrm",
            spec.use_prior, spec.prior_in_dim
        ));
    }
    Ok(())
}

fn has_alpha_word(lower: &str, needle: &str) -> bool {
    lower
        .split(|c: char| !c.is_alphabetic())
        .any(|w| w == needle)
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
        let owner_vocab = if obj.contains_key("owner_vocab") {
            extract_string_array(obj, "owner_vocab")?
        } else if root_obj.contains_key("owner_vocab") {
            extract_string_array(root_obj, "owner_vocab")?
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
        let mut owner_vocab_idx = HashMap::with_capacity(owner_vocab.len());
        for (i, tok) in owner_vocab.iter().enumerate() {
            if let Ok(idx) = i64::try_from(i) {
                owner_vocab_idx.insert(normalize_token(tok), idx);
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
            owner_vocab_idx,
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
        let s = self.std.get(idx).copied().unwrap_or(1.0);
        // Constant or near-constant training columns (e.g. `h_over_210` with std=0)
        // must standardize to 0.0 rather than dividing by 1e-6 and slamming to ±20σ.
        if !s.is_finite() || s < DEGENERATE_STD_EPS {
            return 0.0;
        }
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
        // Match `pipeline/models/build_features_v2.py::map_train_cat_sql` aliases plus
        // DELFI's generic long-distance `FV` class (`route_type=102`, predominantly IC/EC)
        // when the exact token is absent from `cat_vocab`.
        let alias = match upper.as_str() {
            "ECE" | "TGV" | "EST" | "RJ" | "RJX" => Some("ICE"),
            "EC" | "EN" | "NJ" | "FLX" | "D" | "ICN" | "FV" => Some("IC"),
            "IRE" | "MEX" | "FEX" | "RRX" => Some("RE"),
            "BSB" | "STB" => Some("S"),
            _ => None,
        };
        if let Some(a) = alias
            && let Some(&idx) = self.cat_vocab_idx.get(a)
        {
            return idx.clamp(0, max_idx);
        }
        if let Some(&unk) = self.cat_vocab_idx.get("__UNK__") {
            return unk.clamp(0, max_idx);
        }
        0
    }

    /// Maps GTFS `agency_name` (leading operator token + explicit carrier
    /// aliases, never sequential `agency_id`) and `service_class` to `(owner_idx, is_unk)`.
    fn resolve_owner_idx(
        &self,
        agency_name: Option<&str>,
        service_class: &str,
        vocab_size: usize,
    ) -> (i64, bool) {
        if vocab_size <= 1 || self.owner_vocab_idx.is_empty() {
            return (0, true);
        }
        let max_idx = vocab_size.saturating_sub(1) as i64;
        let unk = self
            .owner_vocab_idx
            .get("__UNK__")
            .copied()
            .unwrap_or(0)
            .clamp(0, max_idx);
        let lookup = |token: &str| -> Option<i64> {
            let norm = normalize_token(token);
            let &idx = self.owner_vocab_idx.get(&norm)?;
            let clamped = idx.clamp(0, max_idx);
            (clamped != unk).then_some(clamped)
        };
        let name = agency_name.map(str::trim).unwrap_or("");
        // 1. Leading whitespace-delimited token from `agency_name` (e.g.
        //    "800318 DB Regio AG NRW" -> "800318", "NBRB61 NEB ..." -> "NBRB61").
        //    Skip ambiguous multi-word "Hans <name>" prefixes so e.g.
        //    "Hans Müller Omnibus" falls through to the stricter HANS alias rule.
        if let Some(tok) = name.split_whitespace().next()
            && !(tok.eq_ignore_ascii_case("hans") && tok.len() != name.len())
            && let Some(idx) = lookup(tok)
        {
            return (idx, false);
        }
        // 2. Explicit carrier aliases matching pipeline/rt_inference_daemon.py
        //    and pipeline/phase2/live_only_schema_v1.json (canonical 70-token
        //    DELFI agency_name -> owner_vocab mapping).
        //    Legacy 317-token IRIS codes are tried first where applicable so
        //    legacy models remain fully backward-compatible; canonical tokens
        //    only resolve if present in the loaded model's `owner_vocab`.
        //    Specific/longer rules (S-Bahn *, DB RegioNetz *, NordWestBahn,
        //    Mitteldeutsche Regiobahn) run before broader fallbacks (DB Regio,
        //    WESTbahn, REGIOBAHN), and short abbreviations use alpha-word
        //    boundaries so e.g. "Nebenbahn" never matches "NEB" and "ostbahn"
        //    never matches "STB", while trailing digits like "CFL1" still match.
        let alow = name.to_lowercase();
        let sc = service_class.trim().to_ascii_uppercase();
        let (aliases, allow_sc_fallback): (&[&str], bool) = if alow.contains("s-bahn berlin")
            || alow.contains("s bahn berlin")
        {
            (&["08", "S_BAHN_BERLIN"], false)
        } else if alow.contains("s-bahn hamburg") || alow.contains("s bahn hamburg") {
            (&["0S", "S_BAHN_HAMBURG"], false)
        } else if alow.contains("s-bahn hannover")
            || alow.contains("s bahn hannover")
            || alow.contains("transdev hannover")
        {
            (&["S_BAHN_HANNOVER"], false)
        } else if alow.contains("s-bahn münchen")
            || alow.contains("s-bahn muenchen")
            || alow.contains("s bahn münchen")
            || alow.contains("s bahn muenchen")
        {
            (&["S_BAHN_MUENCHEN"], false)
        } else if alow.contains("s-bahn stuttgart")
            || alow.contains("s bahn stuttgart")
            || alow.contains("verkehrsverbund stuttgart")
        {
            (&["DB_REGIO_SBAHN_STUTTGART"], false)
        } else if alow.contains("flix") || sc.starts_with("FLX") {
            (&["FLX10", "FLIXTRAIN"], false)
        } else if alow.contains("sbb") || alow.contains("schweizerische") || alow.contains("thurbo")
        {
            (&["85", "SBB"], false)
        } else if alow.contains("öbb")
            || alow.contains("oebb")
            || alow.contains("österreichische")
            || alow.contains("montafoner")
        {
            (&["81", "OEBB"], false)
        } else if alow.contains("sncf") || alow.contains("französische") {
            (&["87", "SNCF"], false)
        } else if alow.contains("sncb") || alow.contains("belgische") || alow.contains("nmbs") {
            (&["SNCB"], false)
        } else if alow.contains("niederländische")
            || alow.contains("nederlandse")
            || has_alpha_word(&alow, "ns")
        {
            (&["84", "NS"], false)
        } else if alow.contains("dänische") || has_alpha_word(&alow, "dsb") {
            (&["86", "DSB"], false)
        } else if alow.contains("luxemburg") || has_alpha_word(&alow, "cfl") {
            (&["CFL"], false)
        } else if alow.contains("tschechische")
            || alow.contains("ceske drahy")
            || alow.contains("české dráhy")
            || has_alpha_word(&alow, "cd")
            || has_alpha_word(&alow, "čd")
        {
            (&["54", "CD"], false)
        } else if alow.contains("polnische") || has_alpha_word(&alow, "pkp") {
            (&["51", "PKP"], false)
        } else if alow.contains("zssk") {
            (&["56", "ZSSK"], false)
        } else if has_alpha_word(&alow, "mav") || has_alpha_word(&alow, "máv") {
            (&["55", "MAV"], false)
        } else if alow.contains("trenitalia") {
            (&["83", "TRENITALIA"], false)
        } else if alow.contains("hzzp") || alow.contains("hzpp") || alow.contains("hžpp") {
            (&["78", "HZPP"], false)
        } else if alow.contains("eurostar") {
            (&["EUROSTAR"], false)
        } else if alow.contains("leo express") {
            (&["LEO_EXPRESS"], false)
        } else if alow.contains("european sleeper") {
            (&["EUROPEAN_SLEEPER"], false)
        } else if alow.contains("db fernverkehr") {
            (&["80", "DB_FERN"], true)
        } else if alow.contains("südostbayernbahn")
            || alow.contains("westfrankenbahn")
            || alow.contains("db regio ag bayern")
            || alow.contains("db regio bayern")
        {
            (&["DB_REGIO_BY"], true)
        } else if alow.contains("db regio ag nrw") || alow.contains("db regio nrw") {
            (&["DB_REGIO_NRW"], true)
        } else if alow.contains("db regio ag mitte")
            || alow.contains("db regio mitte")
            || alow.contains("kurhessenbahn")
            || alow.contains("süwex")
            || alow.contains("suwex")
        {
            (&["DB_REGIO_MITTE"], true)
        } else if alow.contains("db regio ag nordost") || alow.contains("db regio nordost") {
            (&["DB_REGIO_NORDOST"], true)
        } else if alow.contains("db regio ag südost")
            || alow.contains("db regio südost")
            || alow.contains("erzgebirgsbahn")
            || alow.contains("oberweisbacher")
        {
            (&["DB_REGIO_SUEDOST"], true)
        } else if alow.contains("db regio ag baden-württemberg")
            || alow.contains("db regio baden-württemberg")
            || alow.contains("db regio bw")
        {
            (&["DB_REGIO_BW"], true)
        } else if alow.contains("db regio ag nord") || alow.contains("db regio nord") {
            (&["DB_REGIO_NORD"], true)
        } else if alow.contains("db regionetz") || alow.contains("db regio") {
            (&["DB_REGIO_OTHER"], true)
        } else if alow.contains("albtal-verkehrs-gesellschaft") || has_alpha_word(&alow, "avg") {
            (&["AVG"], false)
        } else if alow.contains("hessische landesbahn") || has_alpha_word(&alow, "hlb") {
            (&["HLB"], false)
        } else if alow.contains("national express") {
            (&["NX"], false)
        } else if alow.contains("südwestdeutsche") || has_alpha_word(&alow, "sweg") {
            (&["SWEG"], false)
        } else if alow.contains("bayerische regionalbahn")
            || alow.contains("bayerische regiobahn")
            || has_alpha_word(&alow, "brb")
        {
            (&["BRB"], false)
        } else if alow.contains("vias") {
            (&["VIAS"], false)
        } else if alow.contains("nordwestbahn") || has_alpha_word(&alow, "nwb") {
            (&["NWB"], false)
        } else if alow.contains("westbahn") {
            (&["WESTBAHN"], false)
        } else if alow.contains("ostdeutsche eisenbahn") || has_alpha_word(&alow, "odeg") {
            (&["ODEG"], false)
        } else if alow.contains("rheinruhrbahn") || has_alpha_word(&alow, "rrb") {
            (&["RRB"], false)
        } else if alow.contains("agilis") {
            (&["AGILIS"], false)
        } else if alow.contains("eurobahn") {
            (&["EUROBAHN"], false)
        } else if alow.contains("vlexx") {
            (&["VLEXX"], false)
        } else if alow.contains("nordbahn") {
            (&["NORDBAHN"], false)
        } else if has_alpha_word(&alow, "akn") {
            (&["AKN"], false)
        } else if alow.contains("mitteldeutsche regiobahn")
            || alow.contains("mittelsachsen")
            || has_alpha_word(&alow, "mrb")
        {
            (&["MRB"], false)
        } else if alow.contains("regiobahn") {
            (&["REGIOBAHN"], false)
        } else if alow.contains("rurtalbahn") {
            (&["RURTALBAHN"], false)
        } else if alow.contains("rhenus veniro")
            || alow.contains("trans regio")
            || alow.contains("mittelrheinbahn")
        {
            (&["RHENUS_VENIRO"], false)
        } else if alow.contains("metronom")
            || alow.contains("erixx")
            || has_alpha_word(&alow, "enno")
        {
            (&["METRONOM"], false)
        } else if alow.contains("niederbarnimer") || has_alpha_word(&alow, "neb") {
            (&["NEB"], false)
        } else if has_alpha_word(&alow, "alex")
            || alow.contains("länderbahn")
            || alow.contains("vogtlandbahn")
            || alow.contains("oberpfalzbahn")
            || alow.contains("waldbahn")
            || alow.contains("trilex")
        {
            (&["ALEX_DLB"], false)
        } else if alow.contains("abellio") {
            (&["ABELLIO"], false)
        } else if alow.contains("cantus") {
            (&["CANTUS"], false)
        } else if alow.contains("arverio") || alow.contains("go-ahead") || alow.contains("go ahead")
        {
            (&["GO_AHEAD_ARVERIO"], false)
        } else if alow.contains("regionalverkehre start")
            || alow.contains("start deutschland")
            || alow.contains("start niedersachsen")
            || alow.contains("start mitteldeutschland")
        {
            (&["START"], false)
        } else if alow.contains("westfalenbahn") || has_alpha_word(&alow, "wfb") {
            (&["WFB"], false)
        } else if alow.contains("bayerische oberlandbahn")
            || alow.contains("meridian")
            || alow.contains("bodensee-oberschwaben-bahn")
        {
            (&["BOB_BRB"], false)
        } else if alow.contains("hohenzollerische")
            || has_alpha_word(&alow, "hzll")
            || has_alpha_word(&alow, "hzl")
        {
            (&["HEG_HZL"], false)
        } else if has_alpha_word(&alow, "evb") || alow.contains("elbe-weser") {
            (&["EVB"], false)
        } else if alow.contains("hanseatische")
            || (alow.contains("hans ") && alow.contains("eisenbahn"))
            || alow.contains("hans-")
            || alow == "hans"
        {
            (&["HANS"], false)
        } else if alow.contains("erfurter bahn")
            || alow.contains("süd-thüringen-bahn")
            || has_alpha_word(&alow, "stb")
        {
            (&["STB_EB"], false)
        } else if alow.contains("berchtesgadener land bahn") || has_alpha_word(&alow, "blb") {
            (&["BLB"], false)
        } else if alow.contains("tri train rental") {
            (&["TRI"], false)
        } else if has_alpha_word(&alow, "zvon") {
            (&["ZVON"], false)
        } else if alow.contains("oberbayernbus") || has_alpha_word(&alow, "rbo") {
            (&["RBO_SB"], false)
        } else if alow.contains("verkehrsbetriebe karlsruhe")
            || has_alpha_word(&alow, "vbk")
            || has_alpha_word(&alow, "kvv")
        {
            (&["VBK_SBAHN"], false)
        } else if has_alpha_word(&alow, "kvg") {
            (&["KVG_OTHER_REG"], false)
        } else {
            (&[], true)
        };
        for tok in aliases {
            if let Some(idx) = lookup(tok) {
                return (idx, false);
            }
        }
        // Preserve legacy 317-token service-class fallback for DB/unmapped
        // carriers when canonical tokens are absent, without misattributing
        // explicit foreign/private carriers to DB Fernverkehr ("80").
        if allow_sc_fallback && matches!(sc.as_str(), "ICE" | "IC") {
            for tok in ["80", "DB_FERN"] {
                if let Some(idx) = lookup(tok) {
                    return (idx, false);
                }
            }
        }
        (unk, true)
    }
}

fn read_manifest_slice(bundle_bytes: &[u8]) -> Result<&[u8], String> {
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
    bundle_bytes
        .get(RTRM_HEADER_SIZE..end)
        .ok_or_else(|| "manifest slice out of bounds".to_string())
}

fn read_embedded_scaler_from_bundle_bytes(
    bundle_bytes: &[u8],
    spec: &ModelSpec,
) -> Result<Option<EmbeddedScaler>, String> {
    let manifest_bytes = read_manifest_slice(bundle_bytes)?;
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

const MAX_FUTURE_HUB_TOPO_CACHES: usize = 8;
const MAX_FUTURE_BATCH_NODES: usize = 32_768;

struct FutureForecastScorerImpl {
    slots: Arc<Mutex<EngineSlots>>,
    max_stops_per_trip: usize,
    calendar: Option<Arc<HolidayCalendar>>,
    hub_topo_cache: Mutex<Vec<(Weak<Timetable>, Arc<HubTopologyCache>)>>,
    /// Serializes `forward_budgeted` calls across different future dates so
    /// concurrent cold misses cannot multiply peak workspace memory against
    /// `MemoryMax=6G` (each call already saturates `ml_threads` via its own pool).
    infer_lock: Mutex<()>,
}

impl FutureForecastScorerImpl {
    fn hub_topo_for(&self, tt: &Arc<Timetable>) -> Arc<HubTopologyCache> {
        let mut guard = self
            .hub_topo_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.retain(|(weak, _)| weak.strong_count() > 0);
        if let Some((_, cached)) = guard
            .iter()
            .find(|(weak, _)| weak.ptr_eq(&Arc::downgrade(tt)))
        {
            return Arc::clone(cached);
        }
        let built = Arc::new(HubTopologyCache::build(0, tt));
        if guard.len() >= MAX_FUTURE_HUB_TOPO_CACHES {
            guard.remove(0);
        }
        guard.push((Arc::downgrade(tt), Arc::clone(&built)));
        built
    }
}

fn future_trip_stop_slices(
    total_stops: usize,
    first_pos: usize,
    last_pos: usize,
    max_stops_per_trip: usize,
) -> Vec<Vec<usize>> {
    if total_stops == 0 || max_stops_per_trip == 0 {
        return Vec::new();
    }
    if total_stops <= max_stops_per_trip {
        return vec![(0..total_stops).collect()];
    }
    let lo = first_pos.min(total_stops - 1);
    let hi = last_pos.min(total_stops - 1);
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let end = (hi + 1).min(total_stops);
    let start = end.saturating_sub(max_stops_per_trip);
    let mut slices = vec![(start..end).collect()];
    if lo < start {
        let lo_end = (lo + max_stops_per_trip).min(start).max(lo + 1);
        slices.push((lo..lo_end).collect());
    }
    slices
}

impl FutureForecastScorer for FutureForecastScorerImpl {
    fn bundle_sha256(&self) -> Option<String> {
        let guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        guard.champion.as_ref().map(|c| c.bundle_sha256.clone())
    }

    fn score_future_trips(
        &self,
        tt: &Arc<Timetable>,
        trip_juids: &[Option<JourneyUidV2>],
        targets: &[FutureTripTarget],
        now: EpochSec,
    ) -> Result<
        Option<(
            ForecastSnapshotMeta,
            HashMap<(JourneyUidV2, u32), StopEventForecast>,
        )>,
        String,
    > {
        let loaded = {
            let guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
            guard.champion.clone()
        };
        let Some(loaded) = loaded else {
            return Ok(None);
        };
        if targets.is_empty() {
            return Ok(None);
        }

        let _infer_guard = self
            .infer_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let spec = loaded.engine.spec();
        let hub_topo = self.hub_topo_for(tt);
        let empty_overlay = RtOverlay::empty();
        let empty_net_stats = loaded.scaler.as_ref().map(|_| LiveNetworkStats::default());
        let max_batch_nodes = MAX_FUTURE_BATCH_NODES.min(MAX_BATCH_NODES);

        type ActiveTripEntry = (TripIdx, JourneyUidV2, Vec<usize>);
        struct PlannedBatch {
            trips: Vec<ActiveTripEntry>,
            n_nodes: usize,
            n_edges: usize,
            trip_len: usize,
        }

        let mut batches: Vec<PlannedBatch> = Vec::new();
        let mut cur_trips: Vec<ActiveTripEntry> = Vec::new();
        let mut cur_nodes = 0usize;
        let mut cur_edges = 0usize;
        let mut cur_trip_len = 0usize;

        for target in targets {
            let total_stops = tt.stop_times_of_trip(target.trip_idx).len();
            if total_stops == 0 {
                continue;
            }
            let juid = trip_juids
                .get(target.trip_idx.idx())
                .and_then(Clone::clone)
                .or_else(|| compute_trip_juid(tt, target.trip_idx));
            let Some(juid) = juid else {
                continue;
            };
            for stop_positions in future_trip_stop_slices(
                total_stops,
                target.first_pos,
                target.last_pos,
                self.max_stops_per_trip,
            ) {
                let st_len = stop_positions.len();
                if st_len == 0 || st_len > max_batch_nodes {
                    continue;
                }
                if cur_nodes > 0 && cur_nodes.saturating_add(st_len) > max_batch_nodes {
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
                cur_trip_len = cur_trip_len.max(st_len);
                cur_nodes = cur_nodes.saturating_add(st_len);
                cur_edges = cur_edges.saturating_add(st_len.saturating_sub(1));
                cur_trips.push((target.trip_idx, juid.clone(), stop_positions));
            }
        }
        if !cur_trips.is_empty() {
            batches.push(PlannedBatch {
                trips: cur_trips,
                n_nodes: cur_nodes,
                n_edges: cur_edges,
                trip_len: cur_trip_len,
            });
        }
        if batches.is_empty() {
            return Ok(None);
        }

        let k = spec.n_moln_components;
        let mut meta_out: Option<ForecastSnapshotMeta> = None;
        let mut scored: HashMap<(JourneyUidV2, u32), StopEventForecast> = HashMap::new();
        let started = Instant::now();
        let mut total_nodes = 0usize;
        let mut total_trips = 0usize;

        for batch in batches {
            total_nodes = total_nodes.saturating_add(batch.n_nodes);
            total_trips = total_trips.saturating_add(batch.trips.len());
            let owned = materialize_batch(
                tt,
                &empty_overlay,
                spec,
                loaded.scaler.as_deref(),
                empty_net_stats.as_ref(),
                self.calendar.as_deref(),
                Some(&hub_topo),
                None,
                now,
                batch.trips,
                batch.n_nodes,
                batch.n_edges,
                batch.trip_len,
            );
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
                .map_err(|e| format!("future forward_budgeted failed: {e}"))?;
            if !outputs_all_finite(&outputs) {
                return Err("non-finite value detected in future RtrmOutputs".to_string());
            }
            let copula_nu = outputs.student_nu().unwrap_or(loaded.engine.header_nu());
            if meta_out.is_none() {
                meta_out = Some(ForecastSnapshotMeta {
                    availability: ForecastAvailability::Available,
                    generated_at: Some(now),
                    bundle_sha256: Some(loaded.bundle_sha256.clone()),
                    copula_nu,
                });
            }
            for (i, meta) in owned.node_meta.into_iter().enumerate() {
                let (fc, _) = decode_stop_event_forecast(&outputs, i, k, &meta, None);
                scored.insert((meta.juid, meta.seq), fc);
            }
        }

        let Some(fc_meta) = meta_out else {
            return Ok(None);
        };
        tracing::debug!(
            total_trips,
            total_nodes,
            scored_events = scored.len(),
            elapsed_ms = started.elapsed().as_millis(),
            "on-demand future ML scoring completed"
        );
        Ok(Some((fc_meta, scored)))
    }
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

/// Optional transport/header metadata attached to an open-licensed Bronze frame.
#[derive(Debug, Clone, Default)]
pub struct OpenFrameMeta {
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub header_ts_sec: Option<i64>,
}

struct BronzeFrameJob {
    feed_id: &'static str,
    license: OpenLicense,
    fmt: &'static str,
    cadence: String,
    raw_bytes: Vec<u8>,
    ts_sec: i64,
    meta: OpenFrameMeta,
}

type BronzeTx = SyncSender<BronzeFrameJob>;

#[derive(Default)]
struct FeedArchiveState {
    last_archived_ts: Option<i64>,
    last_sha256: Option<String>,
}

/// Per-feed licensed Bronze frame sink (reused by `http_rt` and `siri_rt`).
pub trait OpenFrameSink: Send + Sync {
    fn on_open_frame(
        &self,
        feed_id: &str,
        license: OpenLicense,
        fmt: &'static str,
        raw_bytes: &[u8],
        fetched_ts: EpochSec,
    );

    fn on_open_frame_with_meta(
        &self,
        feed_id: &str,
        license: OpenLicense,
        fmt: &'static str,
        raw_bytes: &[u8],
        fetched_ts: EpochSec,
        _meta: OpenFrameMeta,
    ) {
        self.on_open_frame(feed_id, license, fmt, raw_bytes, fetched_ts);
    }
}

fn is_disallowed_bronze_feed(feed_id: &str) -> bool {
    let norm = feed_id.trim().to_ascii_lowercase();
    norm.contains("openboards") || norm.contains("commercial_gated")
}

/// Explicit open-feed allowlist for Bronze archiving.
/// Returns `(expected_license, expected_fmt, canonical_feed_id)`.
/// Rejects `"openboards"`, `"commercial_gated"`, and any unrecognized feed ID.
fn classify_open_bronze_feed(feed_id: &str) -> Option<(OpenLicense, &'static str, &'static str)> {
    if is_disallowed_bronze_feed(feed_id) {
        return None;
    }
    let norm = feed_id.trim().to_ascii_lowercase();
    match norm.as_str() {
        "gtfs_rt" | "gtfs-rt" | "gtfs_de_rt" | "realtime.gtfs.de" => {
            Some((OpenLicense::CcBySa4, "pb", "gtfs_de_rt"))
        }
        "delfi_rt" | "delfi-rt" | "mobilithek_delfi" => {
            Some((OpenLicense::CcBySa4, "pb", "delfi_rt"))
        }
        "siri" | "siri_hasaname" | "siri-hasaname" | "siri_has_a_name" => {
            Some((OpenLicense::CcBy4, "xml", "siri_hasaname"))
        }
        _ => None,
    }
}

fn select_bronze_cadence(ts_sec: i64, interval_secs: u64) -> String {
    if interval_secs > 0 {
        let interval_i64 = i64::try_from(interval_secs).unwrap_or(i64::MAX);
        if ts_sec.rem_euclid(3600) < interval_i64 {
            return "full_hourly".to_string();
        }
        if interval_secs == 300 {
            return "raw_5min".to_string();
        }
        format!("raw_{interval_secs}s")
    } else {
        "raw".to_string()
    }
}

/// Non-blocking Bronze frame observer that hands changed open-feed payloads to a
/// dedicated writer thread via a bounded `sync_channel` and enforces bounded
/// per-`(license, feed_id)` age/size retention strictly within `archive_dir/bronze`.
pub struct BronzeObserver {
    tx: Mutex<Option<BronzeTx>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    interval_secs: u64,
    feed_state: Mutex<HashMap<(OpenLicense, &'static str), FeedArchiveState>>,
}

impl BronzeObserver {
    #[allow(dead_code)]
    pub fn spawn(archive_dir: PathBuf) -> Result<Arc<Self>, String> {
        Self::spawn_with_options(
            archive_dir,
            DEFAULT_ARCHIVE_MAX_MB,
            DEFAULT_ARCHIVE_RETENTION_HOURS,
            DEFAULT_ARCHIVE_INTERVAL_SECS,
        )
    }

    #[cfg(test)]
    pub fn spawn_with_retention(
        archive_dir: PathBuf,
        archive_max_mb: u64,
        archive_retention_hours: u64,
    ) -> Result<Arc<Self>, String> {
        Self::spawn_with_options(archive_dir, archive_max_mb, archive_retention_hours, 0)
    }

    pub fn spawn_with_options(
        archive_dir: PathBuf,
        archive_max_mb: u64,
        archive_retention_hours: u64,
        archive_interval_secs: u64,
    ) -> Result<Arc<Self>, String> {
        std::fs::create_dir_all(&archive_dir)
            .map_err(|e| format!("failed to create archive dir: {e}"))?;
        let max_bytes = archive_max_mb.saturating_mul(1024 * 1024);
        let retention_secs = archive_retention_hours.saturating_mul(3600);
        let (tx, rx) = mpsc::sync_channel::<BronzeFrameJob>(BRONZE_QUEUE_CAP);
        let thread = std::thread::Builder::new()
            .name("rtr-bronze".to_string())
            .spawn(move || {
                let writer = ArchiveWriter::new(archive_dir.clone(), ZstdNdjsonCodec::default());
                while let Ok(job) = rx.recv() {
                    let payload = OpenPayload::new(job.license, job.raw_bytes.as_slice());
                    let req = BronzeFrameRequest {
                        feed_id: job.feed_id,
                        fmt: job.fmt,
                        cadence: &job.cadence,
                        captured_ts_sec: job.ts_sec,
                        etag: job.meta.etag.as_deref(),
                        last_modified: job.meta.last_modified.as_deref(),
                        header_ts_sec: job.meta.header_ts_sec,
                    };
                    match writer.write_bronze_open_with_meta(&payload, &req) {
                        Ok(res) if !res.deduplicated => {
                            let pruned = prune_bronze_archive(
                                &archive_dir,
                                max_bytes,
                                retention_secs,
                                job.ts_sec,
                            );
                            if pruned > 0 {
                                tracing::info!(
                                    pruned_files = pruned,
                                    per_feed_max_mb = archive_max_mb,
                                    retention_hours = archive_retention_hours,
                                    "pruned expired Bronze archive files"
                                );
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                feed_id = job.feed_id,
                                fmt = job.fmt,
                                "failed to archive Bronze open frame"
                            );
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn Bronze writer thread: {e}"))?;
        Ok(Arc::new(Self {
            tx: Mutex::new(Some(tx)),
            thread: Mutex::new(Some(thread)),
            interval_secs: archive_interval_secs,
            feed_state: Mutex::new(HashMap::new()),
        }))
    }

    /// Enqueues an open-licensed frame into the Bronze writer after enforcing
    /// the explicit open-feed allowlist (both feed ID and exact `(license, fmt)` match),
    /// per-feed archive cadence, and SHA-256 deduplication.
    #[cfg(test)]
    pub fn record_open_frame(
        &self,
        feed_id: &str,
        license: OpenLicense,
        fmt: &'static str,
        raw_bytes: &[u8],
        fetched_ts: EpochSec,
    ) -> bool {
        self.record_open_frame_with_meta(
            feed_id,
            license,
            fmt,
            raw_bytes,
            fetched_ts,
            OpenFrameMeta::default(),
        )
    }

    pub fn record_open_frame_with_meta(
        &self,
        feed_id: &str,
        license: OpenLicense,
        fmt: &'static str,
        raw_bytes: &[u8],
        fetched_ts: EpochSec,
        meta: OpenFrameMeta,
    ) -> bool {
        let Some((expected_license, expected_fmt, canonical_feed_id)) =
            classify_open_bronze_feed(feed_id)
        else {
            tracing::warn!(
                feed_id = %feed_id,
                "dropping disallowed or commercial-gated feed from Bronze archive"
            );
            return false;
        };
        if license != expected_license || fmt != expected_fmt {
            tracing::warn!(
                feed_id = %feed_id,
                canonical_feed_id,
                supplied_license = %license,
                expected_license = %expected_license,
                supplied_fmt = fmt,
                expected_fmt,
                "dropping Bronze frame with mismatched allowlist license/format"
            );
            return false;
        }
        let ts_sec = fetched_ts.get();
        let key = (expected_license, canonical_feed_id);
        // Check cadence throttle before hashing multi-MB raw frames.
        if self.interval_secs > 0 {
            let min_interval = i64::try_from(self.interval_secs).unwrap_or(i64::MAX);
            let st_guard = self
                .feed_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(last_ts) = st_guard.get(&key).and_then(|e| e.last_archived_ts) {
                let elapsed = ts_sec.saturating_sub(last_ts);
                if elapsed >= 0 && elapsed < min_interval {
                    return false;
                }
            }
        }
        let sha = sha256_hex(raw_bytes);
        let prev_state = {
            let mut st_guard = self
                .feed_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let entry = st_guard.entry(key).or_default();
            if entry.last_sha256.as_deref() == Some(sha.as_str()) {
                return false;
            }
            if self.interval_secs > 0
                && let Some(last_ts) = entry.last_archived_ts
            {
                let elapsed = ts_sec.saturating_sub(last_ts);
                let min_interval = i64::try_from(self.interval_secs).unwrap_or(i64::MAX);
                if elapsed >= 0 && elapsed < min_interval {
                    return false;
                }
            }
            let prev = (entry.last_archived_ts, entry.last_sha256.clone());
            entry.last_archived_ts = Some(entry.last_archived_ts.map_or(ts_sec, |l| l.max(ts_sec)));
            entry.last_sha256 = Some(sha);
            prev
        };
        let cadence = select_bronze_cadence(ts_sec, self.interval_secs);
        let job = BronzeFrameJob {
            feed_id: canonical_feed_id,
            license: expected_license,
            fmt: expected_fmt,
            cadence,
            raw_bytes: raw_bytes.to_vec(),
            ts_sec,
            meta,
        };
        let guard = self.tx.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(tx) = guard.as_ref() {
            if tx.try_send(job).is_err() {
                tracing::warn!(
                    feed_id = %canonical_feed_id,
                    "Bronze archive queue full or closed; dropping frame"
                );
                let mut st_guard = self
                    .feed_state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let entry = st_guard.entry(key).or_default();
                entry.last_archived_ts = prev_state.0;
                entry.last_sha256 = prev_state.1;
                return false;
            }
            return true;
        }
        false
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

impl OpenFrameSink for BronzeObserver {
    fn on_open_frame(
        &self,
        feed_id: &str,
        license: OpenLicense,
        fmt: &'static str,
        raw_bytes: &[u8],
        fetched_ts: EpochSec,
    ) {
        let _ = self.record_open_frame_with_meta(
            feed_id,
            license,
            fmt,
            raw_bytes,
            fetched_ts,
            OpenFrameMeta::default(),
        );
    }

    fn on_open_frame_with_meta(
        &self,
        feed_id: &str,
        license: OpenLicense,
        fmt: &'static str,
        raw_bytes: &[u8],
        fetched_ts: EpochSec,
        meta: OpenFrameMeta,
    ) {
        let _ =
            self.record_open_frame_with_meta(feed_id, license, fmt, raw_bytes, fetched_ts, meta);
    }
}

impl RtFrameObserver for BronzeObserver {
    fn on_frame_changed(&self, feed_id: &str, raw_bytes: &[u8], fetched_ts: EpochSec) {
        let Some((license, fmt, _canonical_feed_id)) = classify_open_bronze_feed(feed_id) else {
            tracing::warn!(
                feed_id = %feed_id,
                "rejecting disallowed or unknown feed from Bronze archive"
            );
            return;
        };
        let _ = self.record_open_frame_with_meta(
            feed_id,
            license,
            fmt,
            raw_bytes,
            fetched_ts,
            OpenFrameMeta::default(),
        );
    }
}

struct BronzeFileEntry {
    path: PathBuf,
    sidecar_path: Option<PathBuf>,
    len_bytes: u64,
    effective_ts_sec: i64,
}

fn is_bronze_data_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            name.ends_with(".pb.zst")
                || name.ends_with(".xml.zst")
                || name.ends_with(".ndjson.zst")
                || name.ends_with(".json.zst")
        })
}

fn is_bronze_artifact(path: &Path) -> bool {
    is_bronze_data_file(path)
        || path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name.ends_with(".meta.json"))
}

/// Extracts `(license_tag, feed_id)` from a canonical Bronze path relative to `bronze_root`.
/// Legacy paths without `feed=<id>` fall into `(license_tag, "_legacy")`.
fn bronze_bucket_key(bronze_root: &Path, path: &Path) -> (String, String) {
    let mut license = "_other".to_string();
    let mut feed = "_legacy".to_string();
    if let Ok(rel) = path.strip_prefix(bronze_root) {
        for comp in rel.components() {
            if let Some(s) = comp.as_os_str().to_str() {
                if let Some(tag) = s.strip_prefix("license=") {
                    license = tag.to_string();
                } else if let Some(fid) = s.strip_prefix("feed=") {
                    feed = fid.to_string();
                }
            }
        }
    }
    (license, feed)
}

/// Parses `<cadence>_<epoch_ts>_<sha12>.<fmt>.zst` timestamps when present.
fn parse_bronze_filename_ts(path: &Path) -> Option<i64> {
    let name = path.file_name()?.to_str()?;
    let trimmed = name.strip_suffix(".meta.json").unwrap_or(name);
    let stem = trimmed
        .strip_suffix(".pb.zst")
        .or_else(|| trimmed.strip_suffix(".xml.zst"))
        .or_else(|| trimmed.strip_suffix(".ndjson.zst"))
        .or_else(|| trimmed.strip_suffix(".json.zst"))?;
    let mut parts = stem.rsplit('_');
    let _sha12 = parts.next()?;
    let ts_str = parts.next()?;
    if ts_str.len() >= 9 && ts_str.bytes().all(|b| b.is_ascii_digit()) {
        ts_str.parse::<i64>().ok()
    } else {
        None
    }
}

/// Loads optional per-bucket upload ACK watermarks (`"<license>/<feed>": max_uploaded_ts_sec`).
/// Returns `None` when `.upload_ack.json` does not exist (no uploader configured).
/// Returns `Some(map)` when present; if corrupt/unreadable, logs a warning and returns
/// `Some(empty)` to fail closed and protect un-ACKed frames from age pruning.
fn load_bronze_ack_watermarks(bronze_root: &Path) -> Option<HashMap<(String, String), i64>> {
    match try_load_upload_ack_watermarks(&bronze_root.join(UPLOAD_ACK_FILENAME)) {
        Ok(opt) => opt,
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failing closed on upload ACK watermarks; protecting Bronze frames from age pruning"
            );
            Some(HashMap::new())
        }
    }
}

/// Prunes oldest Bronze artifacts strictly inside `archive_dir/bronze` using
/// **per-`(license, feed_id)`** byte quotas and optional upload-ACK watermark gating.
/// Never cross-evicts across licenses/feeds, never traverses symlinks, and never
/// deletes anything outside `archive_dir/bronze`.
fn prune_bronze_archive(
    archive_dir: &Path,
    max_bytes_per_bucket: u64,
    retention_secs: u64,
    now_sec: i64,
) -> usize {
    if max_bytes_per_bucket == 0 && retention_secs == 0 {
        return 0;
    }
    let bronze_raw = archive_dir.join("bronze");
    let Ok(bronze_root) = fs::canonicalize(&bronze_raw) else {
        return 0;
    };
    let ack_watermarks = load_bronze_ack_watermarks(&bronze_root);
    let mut buckets: HashMap<(String, String), Vec<BronzeFileEntry>> = HashMap::new();
    let mut sidecars_by_data: HashMap<PathBuf, (PathBuf, u64)> = HashMap::new();
    let mut raw_data_files: Vec<(PathBuf, u64, i64)> = Vec::new();
    let mut raw_sidecars: Vec<(PathBuf, u64, i64)> = Vec::new();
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
            if !ft.is_file() || !is_bronze_artifact(&path) {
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
            let effective_ts_sec = parse_bronze_filename_ts(&path).unwrap_or(mtime_sec);
            if is_bronze_data_file(&path) {
                raw_data_files.push((path, meta.len(), effective_ts_sec));
            } else if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && let Some(data_name) = name.strip_suffix(".meta.json")
            {
                let data_path = path.with_file_name(data_name);
                sidecars_by_data.insert(data_path, (path.clone(), meta.len()));
                raw_sidecars.push((path, meta.len(), effective_ts_sec));
            }
        }
    }

    let mut paired_sidecars: HashSet<PathBuf> = HashSet::new();
    for (path, len_bytes, effective_ts_sec) in raw_data_files {
        let bucket = bronze_bucket_key(&bronze_root, &path);
        let (sidecar_path, sidecar_len) = match sidecars_by_data.get(&path) {
            Some((sp, slen)) => {
                paired_sidecars.insert(sp.clone());
                (Some(sp.clone()), *slen)
            }
            None => (None, 0),
        };
        buckets.entry(bucket).or_default().push(BronzeFileEntry {
            path,
            sidecar_path,
            len_bytes: len_bytes.saturating_add(sidecar_len),
            effective_ts_sec,
        });
    }
    // Track orphan `.meta.json` sidecars inside their bucket so they also get cleaned up.
    for (sp, slen, effective_ts_sec) in raw_sidecars {
        if paired_sidecars.contains(&sp) {
            continue;
        }
        let bucket = bronze_bucket_key(&bronze_root, &sp);
        buckets.entry(bucket).or_default().push(BronzeFileEntry {
            path: sp,
            sidecar_path: None,
            len_bytes: slen,
            effective_ts_sec,
        });
    }

    let try_remove = |path: &Path| -> bool {
        if !path.starts_with(&bronze_root) || !is_bronze_artifact(path) {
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

    let remove_entry = |entry: &BronzeFileEntry| -> bool {
        let ok = try_remove(&entry.path);
        if ok && let Some(sp) = entry.sidecar_path.as_deref() {
            let _ = try_remove(sp);
        }
        ok
    };

    let mut pruned = 0usize;
    let retention_i64 = i64::try_from(retention_secs).unwrap_or(i64::MAX);

    for (bucket_key, mut files) in buckets {
        let ack_ts = ack_watermarks.as_ref().map(|m| m.get(&bucket_key).copied());
        let mut total_bytes: u64 = files.iter().map(|f| f.len_bytes).sum();
        files.sort_by(|a, b| {
            a.effective_ts_sec
                .cmp(&b.effective_ts_sec)
                .then_with(|| a.path.cmp(&b.path))
        });

        let is_acked = |entry: &BronzeFileEntry| -> bool {
            match ack_ts {
                // No `.upload_ack.json` file exists (standalone mode without uploader).
                None => true,
                // `.upload_ack.json` exists, so a bucket absent from the map is un-ACKed.
                Some(None) => false,
                Some(Some(wm)) => entry.effective_ts_sec <= wm,
            }
        };

        // Pass 1: age pruning (only ACKed files when an upload ACK watermark exists).
        let mut kept_after_age: Vec<BronzeFileEntry> = Vec::with_capacity(files.len());
        for entry in files {
            let expired = retention_secs > 0
                && now_sec.saturating_sub(entry.effective_ts_sec) > retention_i64;
            if expired && is_acked(&entry) && remove_entry(&entry) {
                total_bytes = total_bytes.saturating_sub(entry.len_bytes);
                pruned = pruned.saturating_add(1);
            } else {
                kept_after_age.push(entry);
            }
        }

        // Pass 2: per-bucket byte quota (evict ACKed oldest first, then un-ACKed with loud warning).
        if max_bytes_per_bucket > 0 && total_bytes > max_bytes_per_bucket {
            let mut unacked_remaining: Vec<BronzeFileEntry> = Vec::new();
            for entry in kept_after_age {
                if total_bytes <= max_bytes_per_bucket {
                    break;
                }
                if is_acked(&entry) {
                    if remove_entry(&entry) {
                        total_bytes = total_bytes.saturating_sub(entry.len_bytes);
                        pruned = pruned.saturating_add(1);
                    }
                } else {
                    unacked_remaining.push(entry);
                }
            }
            for entry in unacked_remaining {
                if total_bytes <= max_bytes_per_bucket {
                    break;
                }
                tracing::warn!(
                    license = %bucket_key.0,
                    feed_id = %bucket_key.1,
                    path = %entry.path.display(),
                    ack_ts = ?ack_ts,
                    "Bronze bucket over hard byte cap; evicting un-ACKed frame"
                );
                if remove_entry(&entry) {
                    total_bytes = total_bytes.saturating_sub(entry.len_bytes);
                    pruned = pruned.saturating_add(1);
                }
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

// --- Causal SettlementTracker + LiveScoreWindow -> HourlyWal ---

#[derive(Debug, Clone)]
struct PendingCandidate {
    juid: JourneyUidV2,
    seq: u32,
    tt_epoch: u64,
    tidx: TripIdx,
    pos: usize,
    gtfs_trip_id: String,
    gtfs_feed_id: String,
    service_date: NaiveDate,
    feed_id: u32,
    sched_arr_sec: i64,
    forecast_ts: EpochSec,
    /// Raw (uncalibrated) model outputs so settlement never oscillates with online recalibration.
    expected_delay_min: f64,
    p_cancel: f64,
    #[allow(dead_code)]
    p_gt5: f64,
    p_gt15: f64,
    p90: f64,
    obs_upstream_weight: f32,
}

#[derive(Debug, Clone, Copy)]
struct ScoredEntry {
    event_ts: i64,
    actual_canceled: bool,
    actual_delay_min: f64,
    pred_expected_min: f64,
    pred_p_gt15: f64,
    pred_p_cancel: f64,
    pred_p90: f64,
}

/// Bounded rolling 24h scoring ring buffer computing MAE, Brier>15m, cancel Brier,
/// and q90 coverage on causally matured forecasts.
#[derive(Default)]
struct LiveScoreWindow {
    entries: VecDeque<ScoredEntry>,
}

impl LiveScoreWindow {
    fn push(&mut self, entry: ScoredEntry, now_s: i64) {
        self.prune(now_s);
        while self.entries.len() >= MAX_LIVE_SCORE_ENTRIES {
            let _ = self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    fn prune(&mut self, now_s: i64) {
        let cutoff = now_s.saturating_sub(LIVE_SCORE_WINDOW_SEC);
        while let Some(front) = self.entries.front() {
            if front.event_ts < cutoff {
                let _ = self.entries.pop_front();
            } else {
                break;
            }
        }
    }

    fn summary(&mut self, now_s: i64) -> LiveScoreSummary {
        self.prune(now_s);
        let n = self.entries.len();
        if n == 0 {
            return LiveScoreSummary::default();
        }
        let mut n_delay = 0usize;
        let mut n_cancel = 0usize;
        let mut ae_sum = 0.0f64;
        let mut brier15_sum = 0.0f64;
        let mut cancel_brier_sum = 0.0f64;
        let mut q90_hit_sum = 0usize;

        for e in &self.entries {
            let y_can = if e.actual_canceled { 1.0 } else { 0.0 };
            let pc = e.pred_p_cancel.clamp(0.0, 1.0);
            cancel_brier_sum += (pc - y_can) * (pc - y_can);
            if e.actual_canceled {
                n_cancel = n_cancel.saturating_add(1);
            } else {
                n_delay = n_delay.saturating_add(1);
                ae_sum += (e.actual_delay_min - e.pred_expected_min).abs();
                let y15 = if e.actual_delay_min > 15.0 { 1.0 } else { 0.0 };
                let p15 = e.pred_p_gt15.clamp(0.0, 1.0);
                brier15_sum += (p15 - y15) * (p15 - y15);
                if e.actual_delay_min <= e.pred_p90 {
                    q90_hit_sum = q90_hit_sum.saturating_add(1);
                }
            }
        }

        LiveScoreSummary {
            n,
            n_delay,
            n_cancel,
            mae_min: (n_delay > 0).then(|| ae_sum / (n_delay as f64)),
            brier_gt15: (n_delay > 0).then(|| brier15_sum / (n_delay as f64)),
            cancel_brier: Some(cancel_brier_sum / (n as f64)),
            q90_coverage: (n_delay > 0).then(|| (q90_hit_sum as f64) / (n_delay as f64)),
        }
    }
}

#[derive(Default)]
struct SettlementTracker {
    pending: HashMap<(JourneyUidV2, u32), PendingCandidate>,
    pending_fifo: VecDeque<(JourneyUidV2, u32)>,
    settled_set: HashSet<(JourneyUidV2, u32)>,
    settled_ring: VecDeque<(JourneyUidV2, u32)>,
    scores: LiveScoreWindow,
}

impl SettlementTracker {
    /// Compacts stale keys removed by settlement or TTL sweeps so `pending_fifo`
    /// stays strictly bounded in memory.
    fn compact_pending_fifo(&mut self) {
        if self.pending_fifo.len() > self.pending.len().saturating_mul(2).max(1024) {
            self.pending_fifo.retain(|k| self.pending.contains_key(k));
        }
    }

    /// Evicts expired pending entries (TTL 48h), and if still at capacity evicts the oldest entries.
    fn evict_for_capacity(&mut self, now_s: i64, ttl_sec: i64) {
        if self.pending.len() < MAX_PENDING_FORECASTS {
            self.compact_pending_fifo();
            return;
        }
        // First pass: drop TTL-expired entries.
        let expired: Vec<(JourneyUidV2, u32)> = self
            .pending
            .iter()
            .filter(|(_, c)| {
                now_s.saturating_sub(c.sched_arr_sec) > ttl_sec
                    || now_s.saturating_sub(c.forecast_ts.get()) > ttl_sec
            })
            .map(|(k, _)| k.clone())
            .collect();
        for k in expired {
            self.pending.remove(&k);
        }
        self.compact_pending_fifo();
        // Second pass: bound strictly by oldest FIFO insertions.
        while self.pending.len() >= MAX_PENDING_FORECASTS {
            let Some(oldest) = self.pending_fifo.pop_front() else {
                break;
            };
            self.pending.remove(&oldest);
        }
    }

    fn record_forecasts(&mut self, timetable_epoch: u64, items: Vec<PendingCandidate>) {
        for mut item in items {
            let now_s = item.forecast_ts.get();
            // Only track candidates with scheduled arrival at least MIN_LEAD_SEC after forecast_ts.
            if item.sched_arr_sec.saturating_sub(now_s) < MIN_LEAD_SEC {
                continue;
            }
            if !item.expected_delay_min.is_finite()
                || !item.p_cancel.is_finite()
                || !item.p_gt15.is_finite()
                || !item.p90.is_finite()
            {
                continue;
            }
            item.tt_epoch = timetable_epoch;
            let key = (item.juid.clone(), item.seq);
            if self.settled_set.contains(&key) || self.pending.contains_key(&key) {
                continue;
            }
            self.evict_for_capacity(now_s, PENDING_TTL_SEC);
            self.pending_fifo.push_back(key.clone());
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

    fn resolve_candidate_indices(
        cand: &mut PendingCandidate,
        timetable_epoch: u64,
        tt: Option<&Timetable>,
    ) -> bool {
        if cand.tt_epoch == timetable_epoch {
            return true;
        }
        let Some(tt) = tt else {
            return false;
        };
        if cand.gtfs_trip_id.is_empty() {
            return false;
        }
        let Ok(trip_id) = TripId::new(cand.gtfs_trip_id.as_str()) else {
            return false;
        };
        let Some(new_tidx) = tt.trip_instances(&trip_id).iter().copied().find(|&t| {
            tt.trip(t).is_some_and(|tr| {
                tr.service_date == cand.service_date
                    && if !cand.gtfs_feed_id.is_empty() {
                        tt.feed(tr.feed)
                            .is_some_and(|f| f.id.as_str() == cand.gtfs_feed_id)
                    } else {
                        tr.feed.0 == cand.feed_id
                    }
            })
        }) else {
            return false;
        };
        let stop_times = tt.stop_times_of_trip(new_tidx);
        let Some(new_pos) = stop_times.iter().position(|st| st.seq == cand.seq) else {
            return false;
        };
        cand.tidx = new_tidx;
        cand.pos = new_pos;
        cand.tt_epoch = timetable_epoch;
        true
    }

    /// Emits causally settled delay (`CalibRecord` via `SettledAt`) and cancellation
    /// (`CancelCalibRecord` with `is_canceled_ris = 1.0` or `0.0`) records into `wal`,
    /// updates the rolling 24h `LiveScoreWindow`, and **preserves** pending entries across
    /// compatible GTFS timetable reloads. Returns `(emitted_delay, emitted_cancel, latest_offset)`.
    fn settle_due_with_tt(
        &mut self,
        timetable_epoch: u64,
        tt: Option<&Timetable>,
        overlay: &RtOverlay,
        mut wal: Option<&mut HourlyWal>,
        clock: &dyn Clock,
    ) -> (usize, usize, Option<u64>) {
        let now = clock.now_epoch_sec();
        let now_s = now.get();
        let cur_closed_max = now.floor_hour_epoch() - 1;
        let max_stale_sec = wal
            .as_deref()
            .map_or(PENDING_TTL_SEC, |w| {
                (w.retention_hours() as i64).saturating_mul(3600)
            })
            .clamp(6 * 3600, PENDING_TTL_SEC);

        let keys: Vec<(JourneyUidV2, u32)> = self.pending.keys().cloned().collect();
        let mut emitted_delay = 0usize;
        let mut emitted_cancel = 0usize;
        let mut latest_offset: Option<u64> = None;

        for key in keys {
            let Some(mut cand) = self.pending.get(&key).cloned() else {
                continue;
            };
            // Drop abandoned forecasts past TTL without RT observation.
            if now_s.saturating_sub(cand.sched_arr_sec) > max_stale_sec {
                self.pending.remove(&key);
                continue;
            }
            if !Self::resolve_candidate_indices(&mut cand, timetable_epoch, tt) {
                // Keep entry across reload if it might reappear or until TTL expires.
                continue;
            }
            // Persist lazily remapped (tt_epoch, tidx, pos).
            if let Some(slot) = self.pending.get_mut(&key) {
                slot.tt_epoch = cand.tt_epoch;
                slot.tidx = cand.tidx;
                slot.pos = cand.pos;
            }

            let trip_unavail = overlay
                .trip_rt(cand.tidx)
                .is_some_and(|t| t.state.is_unavailable());
            let ev_unavail = overlay.stop_event(cand.tidx, cand.pos).is_unavailable();

            if trip_unavail || ev_unavail {
                let event_ts = EpochSec::new(cand.sched_arr_sec);
                let hour_epoch = event_ts.floor_hour_epoch();
                if hour_epoch > cur_closed_max {
                    continue;
                }
                if now_s.saturating_sub(event_ts.get()) < SETTLE_LAG_SEC {
                    continue;
                }
                if event_ts.get().saturating_sub(cand.forecast_ts.get()) < MIN_LEAD_SEC {
                    self.pending.remove(&key);
                    continue;
                }
                if let Some(w) = wal.as_deref_mut()
                    && let Ok((_, crec)) = CancelCalibRecord::new_checked(
                        hour_epoch,
                        event_ts,
                        cand.forecast_ts,
                        cand.feed_id,
                        cand.p_cancel.clamp(0.0, 1.0),
                        1.0,
                        clock,
                    )
                {
                    match w.append_cancel(&crec, clock) {
                        Ok(_) => emitted_cancel = emitted_cancel.saturating_add(1),
                        Err(err) => {
                            tracing::warn!(error = %err, "causal cancel HourlyWal append skipped")
                        }
                    }
                }
                self.scores.push(
                    ScoredEntry {
                        event_ts: event_ts.get(),
                        actual_canceled: true,
                        actual_delay_min: 0.0,
                        pred_expected_min: cand.expected_delay_min,
                        pred_p_gt15: cand.p_gt15,
                        pred_p_cancel: cand.p_cancel,
                        pred_p90: cand.p90,
                    },
                    now_s,
                );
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
            if now_s.saturating_sub(event_ts.get()) < SETTLE_LAG_SEC {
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
            let actual_delay_min = f64::from(actual_delay_sec) / 60.0;
            let residual = actual_delay_min - cand.expected_delay_min;
            if !residual.is_finite() {
                self.pending.remove(&key);
                continue;
            }
            if let Some(w) = wal.as_deref_mut() {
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
                match w.append(&rec, clock) {
                    Ok(offset) => {
                        latest_offset = Some(offset);
                        emitted_delay = emitted_delay.saturating_add(1);
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "causal HourlyWal append skipped");
                        self.pending.remove(&key);
                        continue;
                    }
                }
                if let Ok((_, crec)) = CancelCalibRecord::new_checked(
                    hour_epoch,
                    event_ts,
                    cand.forecast_ts,
                    cand.feed_id,
                    cand.p_cancel.clamp(0.0, 1.0),
                    0.0,
                    clock,
                ) {
                    match w.append_cancel(&crec, clock) {
                        Ok(_) => emitted_cancel = emitted_cancel.saturating_add(1),
                        Err(err) => {
                            tracing::warn!(error = %err, "causal cancel HourlyWal append skipped")
                        }
                    }
                }
            }
            self.scores.push(
                ScoredEntry {
                    event_ts: event_ts.get(),
                    actual_canceled: false,
                    actual_delay_min,
                    pred_expected_min: cand.expected_delay_min,
                    pred_p_gt15: cand.p_gt15,
                    pred_p_cancel: cand.p_cancel,
                    pred_p90: cand.p90,
                },
                now_s,
            );
            self.pending.remove(&key);
            self.mark_settled(key);
        }
        self.compact_pending_fifo();
        (emitted_delay, emitted_cancel, latest_offset)
    }

    #[cfg(test)]
    fn settle_due(
        &mut self,
        timetable_epoch: u64,
        overlay: &RtOverlay,
        wal: &mut HourlyWal,
        clock: &dyn Clock,
    ) -> (usize, Option<u64>) {
        let (emitted_delay, _emitted_cancel, off) =
            self.settle_due_with_tt(timetable_epoch, None, overlay, Some(wal), clock);
        (emitted_delay, off)
    }

    fn score_summary(&mut self, now_s: i64) -> LiveScoreSummary {
        self.scores.summary(now_s)
    }
}

/// Loads `calendar_ferien_de.json` and logs a loud `WARN` if the maximum date in
/// the calendar is less than 180 days in the future.
fn load_holiday_calendar(path: &Path, now: EpochSec) -> Option<Arc<HolidayCalendar>> {
    let cal = match HolidayCalendar::from_file(path) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed to load calendar_ferien_de.json; calendar holiday features will stay masked");
            return None;
        }
    };
    let mut max_date: Option<NaiveDate> = None;
    let parse_upd = |s: &str, cur: &mut Option<NaiveDate>| {
        if let Ok(d) = NaiveDate::parse_from_str(s.trim(), "%Y-%m-%d")
            && cur.is_none_or(|m| d > m)
        {
            *cur = Some(d);
        }
    };
    for s in &cal.national_holidays {
        parse_upd(s, &mut max_date);
    }
    for s in cal.state_holidays.keys() {
        parse_upd(s, &mut max_date);
    }
    for s in &cal.bridge_days {
        parse_upd(s, &mut max_date);
    }
    for rngs in cal.ferien_ranges.values() {
        for (_, end) in rngs {
            parse_upd(end, &mut max_date);
        }
    }
    if let (Some(max_d), Some(now_dt)) = (
        max_date,
        chrono::DateTime::from_timestamp(now.get(), 0).map(|dt| dt.date_naive()),
    ) {
        let days_left = (max_d - now_dt).num_days();
        if days_left < CALENDAR_HORIZON_WARN_DAYS {
            tracing::warn!(
                path = %path.display(),
                max_date = %max_d,
                days_remaining = days_left,
                "calendar_ferien_de.json expires in < 180 days; refresh holiday & Schulferien table"
            );
        } else {
            tracing::info!(
                path = %path.display(),
                version = %cal.version,
                max_date = %max_d,
                days_remaining = days_left,
                "loaded German holiday/Schulferien calendar"
            );
        }
    }
    Some(Arc::new(cal))
}

// --- ControlPlane lifecycle ---

/// Shared runtime metrics published by the control-plane worker (ready for Prometheus/World glue).
#[derive(Default)]
struct SharedControlMetrics {
    calib: CalibrationMetrics,
    scores: LiveScoreSummary,
    features: LiveFeatureMetrics,
}

/// Active control-plane runtime handles (joined/flushed on graceful shutdown).
pub struct ControlPlane {
    state: Arc<AppState>,
    signal: Arc<WorkerSignal>,
    worker: Mutex<Option<JoinHandle<()>>>,
    wal: Arc<Mutex<Option<HourlyWal>>>,
    bronze: Option<Arc<BronzeObserver>>,
    metrics: Arc<Mutex<SharedControlMetrics>>,
}

impl ControlPlane {
    /// Starts control-plane subsystems: verifies/loads `.rtrm` v2 bundles,
    /// rejects unsupported LightGBM-prior bundles, parses embedded `"scaler"`
    /// metadata + `calendar_ferien_de.json`, registers `ModelReloader` +
    /// `WorldUpdateObserver`, spawns the dedicated single-flight inference
    /// thread (with isolated `ml_threads`), opens optional `HourlyWal` (with
    /// online recalibrator replay), and spawns optional Bronze `zstd` archiver
    /// with retention pruning.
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
                        if err.contains("LightGBM prior") {
                            return Err(err);
                        }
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
                        if err.contains("LightGBM prior") {
                            return Err(err);
                        }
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
                    cancel_segments_loaded = stats.cancel_segments_loaded,
                    cancel_records_loaded = stats.cancel_records_loaded,
                    last_offset = stats.last_offset,
                    "HourlyWal opened"
                );
                Some(wal)
            }
            None => None,
        };
        let wal = Arc::new(Mutex::new(wal));

        let calendar = cfg
            .calendar_json
            .as_deref()
            .and_then(|p| load_holiday_calendar(p, state.now()));

        let bronze = match cfg.archive_dir.clone() {
            Some(dir) => Some(BronzeObserver::spawn_with_options(
                dir,
                cfg.archive_max_mb,
                cfg.archive_retention_hours,
                cfg.archive_interval_secs,
            )?),
            None => None,
        };

        let slots = Arc::new(Mutex::new(initial_slots));
        let signal = Arc::new(WorkerSignal::new());
        let metrics = Arc::new(Mutex::new(SharedControlMetrics::default()));
        let has_model_cfg = cfg.rtrm_bundle.is_some() && cfg.rtrm_pubkey.is_some();
        if has_model_cfg {
            state.set_model_reloader(Arc::new(ReloaderImpl {
                state: Arc::clone(&state),
                cfg: cfg.clone(),
                slots: Arc::clone(&slots),
                signal: Arc::clone(&signal),
            }));
            state.set_future_forecast_scorer(Arc::new(FutureForecastScorerImpl {
                slots: Arc::clone(&slots),
                max_stops_per_trip: cfg.live_max_stops_per_trip.max(1),
                calendar: calendar.clone(),
                hub_topo_cache: Mutex::new(Vec::new()),
                infer_lock: Mutex::new(()),
            }));
        }
        state.set_world_observer(Arc::new(WorkerObserver(Arc::clone(&signal))));

        let worker_state = Arc::clone(&state);
        let worker_slots = Arc::clone(&slots);
        let worker_signal = Arc::clone(&signal);
        let worker_wal = Arc::clone(&wal);
        let worker_metrics = Arc::clone(&metrics);
        let worker_params = LiveInferParams {
            lookahead_sec: cfg.live_lookahead_secs.max(60),
            max_stops_per_trip: cfg.live_max_stops_per_trip.max(1),
            max_batches: cfg.live_max_batches.max(1),
            far_lookahead_sec: cfg.live_far_lookahead_secs,
            far_interval_secs: cfg.live_far_interval_secs,
            far_max_batches: cfg.live_far_max_batches.max(1),
            calendar,
            enable_recalibrator: cfg.enable_recalibrator,
            ml_interval_secs: cfg.ml_interval_secs,
        };
        let worker = std::thread::Builder::new()
            .name("rtr-ml-worker".to_string())
            .spawn(move || {
                run_inference_worker(
                    worker_state,
                    worker_slots,
                    worker_signal,
                    worker_wal,
                    worker_metrics,
                    worker_params,
                );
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
            metrics,
        })
    }

    /// Returns the latest online recalibration metrics snapshot.
    #[allow(dead_code)]
    pub fn calib_metrics(&self) -> CalibrationMetrics {
        self.metrics
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .calib
    }

    /// Returns the latest rolling 24h live scoring metrics snapshot.
    #[allow(dead_code)]
    pub fn live_score_summary(&self) -> LiveScoreSummary {
        self.metrics
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .scores
    }

    /// Returns the latest live feature completeness metrics snapshot.
    #[allow(dead_code)]
    pub fn live_feature_metrics(&self) -> LiveFeatureMetrics {
        self.metrics
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .features
    }

    /// Optional [`RtFrameObserver`] handle to pass into `run_refresh_loop_with_observer`.
    pub fn rt_observer(&self) -> Option<Arc<dyn RtFrameObserver>> {
        self.bronze
            .as_ref()
            .map(|b| Arc::clone(b) as Arc<dyn RtFrameObserver>)
    }

    /// Optional [`BronzeObserver`] handle implementing [`OpenFrameSink`] for
    /// per-feed licensed archiving (`http_rt` and future `siri_rt`).
    pub fn bronze_observer(&self) -> Option<Arc<BronzeObserver>> {
        self.bronze.as_ref().map(Arc::clone)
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

#[derive(Clone)]
struct LiveInferParams {
    lookahead_sec: i64,
    max_stops_per_trip: usize,
    max_batches: usize,
    far_lookahead_sec: i64,
    far_interval_secs: u64,
    far_max_batches: usize,
    calendar: Option<Arc<HolidayCalendar>>,
    enable_recalibrator: bool,
    ml_interval_secs: u64,
}

impl LiveInferParams {
    fn far_enabled(&self) -> bool {
        self.far_lookahead_sec > self.lookahead_sec && self.far_max_batches > 0
    }
}

impl Default for LiveInferParams {
    fn default() -> Self {
        Self {
            lookahead_sec: DEFAULT_LIVE_WINDOW_LOOKAHEAD_SEC,
            max_stops_per_trip: DEFAULT_LIVE_MAX_STOPS_PER_TRIP,
            max_batches: DEFAULT_LIVE_MAX_BATCHES,
            far_lookahead_sec: DEFAULT_LIVE_FAR_LOOKAHEAD_SEC,
            far_interval_secs: DEFAULT_LIVE_FAR_INTERVAL_SEC,
            far_max_batches: DEFAULT_LIVE_FAR_MAX_BATCHES,
            calendar: None,
            enable_recalibrator: true,
            ml_interval_secs: 120,
        }
    }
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
    let manifest_bytes = read_manifest_slice(&bundle_bytes)?;
    validate_no_prior_required(manifest_bytes, &bundle.weights.spec)?;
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

fn refit_recalibrators(
    delay_recal: &mut CausalRecalibrator,
    cancel_recal: &mut CancelCalibrator,
    wal: &HourlyWal,
    clock: &dyn Clock,
    rt_frozen: bool,
) -> CalibrationMetrics {
    delay_recal.set_frozen(rt_frozen);
    cancel_recal.set_frozen(rt_frozen);
    let delay_n = if rt_frozen {
        delay_recal.total_samples()
    } else {
        delay_recal.fit_from_wal(wal, clock)
    };
    let cancel_n = if rt_frozen {
        cancel_recal.total_samples()
    } else {
        cancel_recal.fit_from_wal(wal, clock)
    };
    let cm = CalibrationMetrics {
        delay_offset_min: delay_recal.summary_offset(),
        cancel_delta_logit: cancel_recal.global_delta_logit(),
        settled_n: delay_n,
        cancel_settled_n: cancel_n,
        frozen: rt_frozen,
    };
    tracing::info!(
        offset_min = cm.delay_offset_min,
        cancel_delta_logit = cm.cancel_delta_logit,
        settled_n = cm.settled_n,
        cancel_settled_n = cm.cancel_settled_n,
        frozen = cm.frozen,
        "online recalibrator state updated"
    );
    cm
}

/// Retains recently inferred `(journey_uid, stop_seq)` forecasts for 4 hours
/// so in-progress and recently-departed trips keep ML predictions visible.
const FORECAST_HISTORY_TTL_SEC: i64 = 4 * 3600;
/// Holds departed trips (4 h) plus the far tier (up to ~36 h ahead, ~2M stop events).
const FORECAST_HISTORY_MAX_EVENTS: usize = 3_000_000;

#[derive(Default)]
struct ForecastRetention {
    /// `(juid, seq) -> (last_inferred_ts, forecast)`.
    entries: HashMap<(JourneyUidV2, u32), (EpochSec, StopEventForecast)>,
}

impl ForecastRetention {
    /// Stores a far-tier pass so its forecasts are republished with every near-tier snapshot
    /// until the next far pass refreshes them (or the TTL expires).
    fn absorb(&mut self, source: &InMemoryForecastSource, now: EpochSec) -> usize {
        let mut n = 0usize;
        for (u, s, fc) in source.iter_entries() {
            self.entries.insert((u.clone(), s), (now, fc.clone()));
            n = n.saturating_add(1);
        }
        n
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn merge_into(&mut self, source: &mut InMemoryForecastSource, now: EpochSec) {
        self.merge_into_inner(source, now, None);
    }

    /// Like [`Self::merge_into`], but also re-anchors retained far-tier forecasts
    /// against the latest `overlay` so trips acquiring a live delay (`>= 10m`)
    /// between 15-minute far-tier passes never serve a stale unanchored prior
    /// (`6.98m`, `pmf0=0.45`). Never mutates the retained cache itself, so a
    /// cleared delay reverts cleanly until the next far-tier inference pass.
    fn merge_into_with_rt(
        &mut self,
        source: &mut InMemoryForecastSource,
        now: EpochSec,
        tt: &Timetable,
        overlay: &RtOverlay,
    ) -> usize {
        self.merge_into_inner(source, now, Some((tt, overlay)))
    }

    fn merge_into_inner(
        &mut self,
        source: &mut InMemoryForecastSource,
        now: EpochSec,
        rt_ctx: Option<(&Timetable, &RtOverlay)>,
    ) -> usize {
        let cutoff = now.get().saturating_sub(FORECAST_HISTORY_TTL_SEC);
        self.entries.retain(|_, (ts, _)| ts.get() >= cutoff);
        let fresh_keys: HashSet<(JourneyUidV2, u32)> = source
            .iter_entries()
            .map(|(u, s, _)| (u.clone(), s))
            .collect();
        for (u, s, fc) in source.iter_entries() {
            self.entries.insert((u.clone(), s), (now, fc.clone()));
        }
        if self.entries.len() > FORECAST_HISTORY_MAX_EVENTS {
            tracing::warn!(
                retained = self.entries.len(),
                cap = FORECAST_HISTORY_MAX_EVENTS,
                "forecast retention over cap; evicting oldest entries"
            );
            let mut by_age: Vec<(EpochSec, JourneyUidV2, u32)> = self
                .entries
                .iter()
                .map(|((u, s), (ts, _))| (*ts, u.clone(), *s))
                .collect();
            by_age.sort_unstable_by_key(|(ts, _, _)| ts.get());
            let drop_n = self
                .entries
                .len()
                .saturating_sub(FORECAST_HISTORY_MAX_EVENTS);
            for (_, u, s) in by_age.into_iter().take(drop_n) {
                self.entries.remove(&(u, s));
            }
        }
        let live_anchors = rt_ctx
            .map(|(tt, overlay)| {
                collect_retained_live_anchors(tt, overlay, &self.entries, &fresh_keys)
            })
            .unwrap_or_default();
        let mut reanchored = 0usize;
        for ((u, s), (_, fc)) in &self.entries {
            let key = (u.clone(), *s);
            if fresh_keys.contains(&key) {
                continue;
            }
            if let Some(&(d_obs, run_min)) = live_anchors.get(&key) {
                let raw = RecalibratedForecast {
                    expected: fc.expected_delay_min,
                    p50: fc.p50_delay_min,
                    p80: fc.p80_delay_min,
                    p90: fc.p90_delay_min,
                    p95: fc.p95_delay_min,
                    cvar90: fc.cvar90_delay_min,
                    p_cancel: fc.p_cancel,
                    pmf15: fc.pmf15,
                    p_gt5: fc.p_gt5,
                    p_gt15: fc.p_gt15,
                };
                let anchored = apply_live_delay_anchor_guard(raw, Some(d_obs), run_min, false);
                if anchored != raw {
                    reanchored = reanchored.saturating_add(1);
                    source.insert(
                        u.clone(),
                        *s,
                        StopEventForecast::from_factor_vec_with_stats(
                            anchored.p_cancel,
                            anchored.p_gt5,
                            anchored.p_gt15,
                            anchored.expected,
                            anchored.p50,
                            anchored.p80,
                            anchored.p90,
                            anchored.p95,
                            anchored.cvar90,
                            anchored.pmf15,
                            fc.moln,
                            fc.factor_vec,
                        ),
                    );
                    continue;
                }
            }
            source.insert(u.clone(), *s, fc.clone());
        }
        reanchored
    }
}

/// Collects `(live_delay_min, anchor_run_min)` for retained far-tier stops whose
/// trips currently carry a live delay `>= LIVE_ANCHOR_MIN_DELAY_MIN` in `overlay`.
fn collect_retained_live_anchors(
    tt: &Timetable,
    overlay: &RtOverlay,
    retained: &HashMap<(JourneyUidV2, u32), (EpochSec, StopEventForecast)>,
    fresh_keys: &HashSet<(JourneyUidV2, u32)>,
) -> HashMap<(JourneyUidV2, u32), (f64, f64)> {
    let mut out = HashMap::new();
    let min_delay_sec = (LIVE_ANCHOR_MIN_DELAY_MIN * 60.0) as i32;
    for (&tidx, tr) in &overlay.trips {
        if tr.state.is_unavailable() {
            continue;
        }
        let has_large_delay = tr.trip_delay_sec.is_some_and(|d| d >= min_delay_sec)
            || tr.stop_events.iter().any(|ev| {
                !ev.is_unavailable()
                    && ev.state != RealtimeState::NoData
                    && ev
                        .arr_delay_sec
                        .or(ev.dep_delay_sec)
                        .is_some_and(|d| d >= min_delay_sec)
            });
        if !has_large_delay {
            continue;
        }
        let stop_times = tt.stop_times_of_trip(tidx);
        if stop_times.is_empty() {
            continue;
        }
        let Some(juid) = compute_trip_juid(tt, tidx) else {
            continue;
        };
        let mut last_ris_delay: Option<f64> = None;
        let mut last_ris_pos: Option<usize> = None;
        for (pos, st) in stop_times.iter().enumerate() {
            if overlay.stop_event(tidx, pos).is_unavailable() {
                last_ris_delay = None;
                last_ris_pos = None;
                continue;
            }
            let direct_d = overlay
                .arr_delay_sec(tidx, pos)
                .or_else(|| overlay.dep_delay_sec(tidx, pos))
                .map(|d| f64::from(d) / 60.0);
            if let Some((d, run_min)) = rtr_serve::resolve_live_anchor_step(
                stop_times,
                st.arr.get(),
                direct_d,
                last_ris_delay,
                last_ris_pos,
            ) && d >= LIVE_ANCHOR_MIN_DELAY_MIN
            {
                let key = (juid.clone(), st.seq);
                if retained.contains_key(&key) && !fresh_keys.contains(&key) {
                    out.insert(key, (d, run_min));
                }
            }
            if let Some(d) = direct_d {
                last_ris_delay = Some(d);
                last_ris_pos = Some(pos);
            }
        }
    }
    out
}

/// Selects the RT overlay visible to ML inference, `rt_history`, WAL settlement,
/// and live scoring. Defaults strictly to `World::open_overlay()` so
/// commercial-gated OpenBoards data never leaks into ML/WAL/scoring unless
/// `allow_ml_features` is explicitly enabled.
fn select_ml_overlay(
    state: &AppState,
    served_overlay: &Arc<RtOverlay>,
    allow_ml_features: bool,
) -> Arc<RtOverlay> {
    if allow_ml_features {
        Arc::clone(served_overlay)
    } else {
        state.world.open_overlay()
    }
}

/// Returns `true` when the previous champion inference ran against an empty or
/// partial RT overlay (e.g. cold-start `gen=1` before the first `gtfs.de` poll
/// populated `World::open_overlay()`) and the ML-visible trip count has since
/// jumped sharply, so unanchored startup forecasts are replaced immediately
/// rather than waiting `ml_interval_secs`.
fn should_refresh_for_cold_start_rt(prev_ml_trips: usize, cur_ml_trips: usize) -> bool {
    prev_ml_trips < COLD_START_RT_SETTLED_TRIPS
        && cur_ml_trips
            >= prev_ml_trips
                .saturating_mul(2)
                .max(COLD_START_RT_JUMP_MIN_TRIPS)
}

fn run_inference_worker(
    state: Arc<AppState>,
    slots: Arc<Mutex<EngineSlots>>,
    signal: Arc<WorkerSignal>,
    wal: Arc<Mutex<Option<HourlyWal>>>,
    metrics: Arc<Mutex<SharedControlMetrics>>,
    params: LiveInferParams,
) {
    let mut tracker = SettlementTracker::default();
    let mut delay_recal =
        CausalRecalibrator::new_guarded(RECALIB_TAU_EFF, DEFAULT_MIN_RECALIB_SAMPLES);
    let mut cancel_recal = CancelCalibrator::new(RECALIB_TAU_EFF, DEFAULT_MIN_RECALIB_SAMPLES);
    let mut last_refit_hour: Option<i64> = None;
    let mut hub_topo_cache: Option<HubTopologyCache> = None;
    let mut rt_history = RtHistoryState::default();
    let mut forecast_retention = ForecastRetention::default();
    let mut last_infer_champ: Option<(EpochSec, u64, Option<String>)> = None;
    let mut last_infer_champ_ml_trips: usize = 0;
    let mut last_infer_chall: Option<(EpochSec, u64, Option<String>)> = None;
    let mut last_far_infer: Option<(EpochSec, u64, Option<String>)> = None;
    let mut last_far_infer_ml_trips: usize = 0;
    // Retained only while `!state.world.far_tier_ready()` so the first far-tier
    // completion can publish a merged snapshot BEFORE flipping `far_tier_ready(true)`.
    let mut pending_near_source: Option<(u64, Option<String>, InMemoryForecastSource)> = None;

    // Replay retained WAL segments on startup so online calibration survives restarts.
    if params.enable_recalibrator {
        let now = state.now();
        let rt_frozen = state.world.health().all_feeds_frozen(now);
        let guard = wal.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(ref w) = *guard {
            let cm = refit_recalibrators(
                &mut delay_recal,
                &mut cancel_recal,
                w,
                &*state.clock,
                rt_frozen,
            );
            last_refit_hour = Some(now.floor_hour_epoch());
            state.world.set_calibration_metrics(
                Some(cm.delay_offset_min),
                u64::try_from(cm.settled_n).unwrap_or(u64::MAX),
                Some(cm.cancel_delta_logit),
            );
            metrics.lock().unwrap_or_else(PoisonError::into_inner).calib = cm;
        }
    }

    if params.far_enabled() {
        state.world.set_far_tier_ready(false);
    }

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
                let cur_hour = now.floor_hour_epoch();
                let rt_frozen = state.world.health().all_feeds_frozen(now);

                let ml_overlay = select_ml_overlay(
                    &state,
                    &world_snap.overlay,
                    state.config.rt_openboards_allow_ml_features,
                );

                // Refresh timetable-epoch-scoped caches lazily.
                if hub_topo_cache
                    .as_ref()
                    .is_none_or(|c| c.tt_epoch != tt_epoch)
                {
                    hub_topo_cache = Some(HubTopologyCache::build(tt_epoch, &world_snap.timetable));
                }
                rt_history.update(tt_epoch, &world_snap.timetable, &ml_overlay, now);

                // Settle matured delay + cancel outcomes into HourlyWal and rolling 24h LiveScoreWindow.
                {
                    let mut wal_guard = wal.lock().unwrap_or_else(PoisonError::into_inner);
                    let (emitted_delay, emitted_cancel, offset) = tracker.settle_due_with_tt(
                        tt_epoch,
                        Some(&world_snap.timetable),
                        &ml_overlay,
                        wal_guard.as_mut(),
                        &*state.clock,
                    );
                    if let Some(off) = offset {
                        state.world.set_calib_wal_offset(off);
                    }
                    if emitted_delay > 0 || emitted_cancel > 0 {
                        tracing::info!(
                            emitted_delay,
                            emitted_cancel,
                            wal_offset = offset,
                            "settled causal delay/cancel outcomes"
                        );
                    }
                    // Hourly refit when a new WAL hour bucket closes (freeze if RT is degraded).
                    if params.enable_recalibrator
                        && let Some(ref w) = *wal_guard
                    {
                        delay_recal.set_frozen(rt_frozen);
                        cancel_recal.set_frozen(rt_frozen);
                        let should_refit = last_refit_hour.is_none_or(|h| cur_hour > h);
                        if should_refit && !rt_frozen {
                            let cm = refit_recalibrators(
                                &mut delay_recal,
                                &mut cancel_recal,
                                w,
                                &*state.clock,
                                false,
                            );
                            last_refit_hour = Some(cur_hour);
                            state.world.set_calibration_metrics(
                                Some(cm.delay_offset_min),
                                u64::try_from(cm.settled_n).unwrap_or(u64::MAX),
                                Some(cm.cancel_delta_logit),
                            );
                            metrics.lock().unwrap_or_else(PoisonError::into_inner).calib = cm;
                        } else if rt_frozen {
                            metrics
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .calib
                                .frozen = true;
                        }
                    }
                }
                let score_summary = tracker.score_summary(now.get());
                state.world.set_live_accuracy_metrics(
                    score_summary.mae_min,
                    score_summary.brier_gt15,
                    score_summary.cancel_brier,
                    score_summary.q90_coverage,
                    u64::try_from(score_summary.n).unwrap_or(u64::MAX),
                );
                metrics
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .scores = score_summary;

                // Keep last fitted offsets active while frozen instead of dropping to 0.0.
                let active_recal = params
                    .enable_recalibrator
                    .then_some((&delay_recal, &cancel_recal));

                let interval_sec = i64::try_from(params.ml_interval_secs).unwrap_or(i64::MAX);
                let champ_sha = champ.as_ref().map(|c| c.bundle_sha256.clone());
                let chall_sha = chall.as_ref().map(|c| c.bundle_sha256.clone());
                let is_due = |last: &Option<(EpochSec, u64, Option<String>)>,
                              sha: &Option<String>| {
                    match last {
                        None => true,
                        Some((prev_ts, prev_epoch, prev_sha)) => {
                            params.ml_interval_secs == 0
                                || *prev_epoch != tt_epoch
                                || prev_sha != sha
                                || now.get().saturating_sub(prev_ts.get()) >= interval_sec
                        }
                    }
                };
                let ml_trip_count = ml_overlay.trips.len();
                let champ_rt_jump = last_infer_champ.is_some()
                    && should_refresh_for_cold_start_rt(last_infer_champ_ml_trips, ml_trip_count);
                let champ_due =
                    champ.is_some() && (is_due(&last_infer_champ, &champ_sha) || champ_rt_jump);
                let chall_due = chall.is_some() && is_due(&last_infer_chall, &chall_sha);

                if champ_due && let Some(ref c) = champ {
                    match infer_snapshot_with_context(
                        &world_snap.timetable,
                        &ml_overlay,
                        c,
                        now,
                        &params,
                        hub_topo_cache.as_ref(),
                        Some(&rt_history),
                        active_recal,
                    ) {
                        Ok(Some((mut source, stats, candidates))) => {
                            if params.far_enabled() && !state.world.far_tier_ready() {
                                pending_near_source =
                                    Some((tt_epoch, champ_sha.clone(), source.clone()));
                            }
                            let far_reanchored = forecast_retention.merge_into_with_rt(
                                &mut source,
                                now,
                                &world_snap.timetable,
                                &ml_overlay,
                            );
                            let gen_id = state.world.next_forecast_generation();
                            state.world.publish_forecast(ForecastSnapshot::new(
                                gen_id,
                                now,
                                "champion",
                                Arc::new(source),
                            ));
                            tracker.record_forecasts(tt_epoch, candidates);
                            state.world.set_feature_drift_metrics(
                                Some(stats.imputation_ratio),
                                Some(stats.owner_unk_ratio),
                            );
                            metrics
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .features = LiveFeatureMetrics {
                                imputation_ratio: stats.imputation_ratio,
                                owner_unk_ratio: stats.owner_unk_ratio,
                                n_nodes: stats.n_nodes,
                            };
                            last_infer_champ = Some((now, tt_epoch, champ_sha.clone()));
                            last_infer_champ_ml_trips = ml_trip_count;
                            tracing::info!(
                                role = "champion",
                                n_nodes = stats.n_nodes,
                                n_trips = stats.n_trips,
                                trip_len = stats.trip_len,
                                n_edges = stats.n_edges,
                                n_batches = stats.n_batches,
                                elapsed_ms = stats.elapsed_ms,
                                imputation_ratio = stats.imputation_ratio,
                                owner_unk_ratio = stats.owner_unk_ratio,
                                ml_trips = ml_trip_count,
                                cold_start_rt_jump = champ_rt_jump,
                                far_reanchored,
                                scored_n = score_summary.n,
                                mae_min = score_summary.mae_min,
                                brier_gt15 = score_summary.brier_gt15,
                                cancel_brier = score_summary.cancel_brier,
                                q90_coverage = score_summary.q90_coverage,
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
                            state.world.set_inference_failed(true);
                        }
                    }
                }
                // Far tier: next-day trips on a slower cadence. Runs *after* the near tier so a
                // fresh near snapshot is never delayed by it; the far forecasts are republished by
                // every following near pass via `ForecastRetention`.
                if params.far_enabled()
                    && let Some(ref c) = champ
                {
                    let far_rt_jump = last_far_infer.is_some()
                        && should_refresh_for_cold_start_rt(last_far_infer_ml_trips, ml_trip_count);
                    let far_due = match &last_far_infer {
                        None => true,
                        Some((prev_ts, prev_epoch, prev_sha)) => {
                            *prev_epoch != tt_epoch
                                || *prev_sha != champ_sha
                                || far_rt_jump
                                || now.get().saturating_sub(prev_ts.get())
                                    >= i64::try_from(params.far_interval_secs).unwrap_or(i64::MAX)
                        }
                    };
                    // Wait for the first near publish so startup serves near forecasts first.
                    if far_due && last_infer_champ.is_some() {
                        match infer_snapshot_tiered(
                            &world_snap.timetable,
                            &ml_overlay,
                            c,
                            now,
                            &params,
                            hub_topo_cache.as_ref(),
                            Some(&rt_history),
                            active_recal,
                            true,
                        ) {
                            Ok(Some((far_source, stats, _))) => {
                                let absorbed = forecast_retention.absorb(&far_source, now);
                                if !state.world.far_tier_ready()
                                    && absorbed > 0
                                    && let Some((p_epoch, p_sha, mut merged)) =
                                        pending_near_source.take()
                                    && p_epoch == tt_epoch
                                    && p_sha == champ_sha
                                {
                                    forecast_retention.merge_into_with_rt(
                                        &mut merged,
                                        now,
                                        &world_snap.timetable,
                                        &ml_overlay,
                                    );
                                    let gen_id = state.world.next_forecast_generation();
                                    state.world.publish_forecast(ForecastSnapshot::new(
                                        gen_id,
                                        now,
                                        "champion",
                                        Arc::new(merged),
                                    ));
                                } else {
                                    pending_near_source = None;
                                }
                                last_far_infer = Some((now, tt_epoch, champ_sha.clone()));
                                last_far_infer_ml_trips = ml_trip_count;
                                state.world.set_far_tier_ready(true);
                                tracing::info!(
                                    role = "champion",
                                    tier = "far",
                                    n_nodes = stats.n_nodes,
                                    n_trips = stats.n_trips,
                                    n_batches = stats.n_batches,
                                    elapsed_ms = stats.elapsed_ms,
                                    ml_trips = ml_trip_count,
                                    cold_start_rt_jump = far_rt_jump,
                                    absorbed,
                                    retained = forecast_retention.len(),
                                    "far-tier forecasts retained"
                                );
                            }
                            Ok(None) => {
                                pending_near_source = None;
                                last_far_infer = Some((now, tt_epoch, champ_sha.clone()));
                                last_far_infer_ml_trips = ml_trip_count;
                                state.world.set_far_tier_ready(true);
                            }
                            Err(err) => {
                                pending_near_source = None;
                                tracing::warn!(
                                    role = "champion",
                                    tier = "far",
                                    error = %err,
                                    "far-tier inference failed; keeping previous far forecasts"
                                );
                                // Back off one interval instead of retrying every cycle.
                                last_far_infer = Some((now, tt_epoch, champ_sha.clone()));
                                last_far_infer_ml_trips = ml_trip_count;
                                state.world.set_far_tier_ready(true);
                            }
                        }
                    }
                }
                if chall_due && let Some(ref ch) = chall {
                    match infer_snapshot_with_context(
                        &world_snap.timetable,
                        &ml_overlay,
                        ch,
                        now,
                        &params,
                        hub_topo_cache.as_ref(),
                        Some(&rt_history),
                        active_recal,
                    ) {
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
                            last_infer_chall = Some((now, tt_epoch, chall_sha.clone()));
                            tracing::info!(
                                role = "challenger",
                                n_nodes = stats.n_nodes,
                                n_trips = stats.n_trips,
                                trip_len = stats.trip_len,
                                n_edges = stats.n_edges,
                                n_batches = stats.n_batches,
                                elapsed_ms = stats.elapsed_ms,
                                imputation_ratio = stats.imputation_ratio,
                                owner_unk_ratio = stats.owner_unk_ratio,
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
    gtfs_trip_id: String,
    gtfs_feed_id: String,
    service_date: NaiveDate,
    feed_id: u32,
    sched_arr_sec: i64,
    obs_upstream_weight: f32,
    h_arr_min_raw: f64,
    live_delay_min: Option<f64>,
    anchor_run_min: f64,
    has_ris_snapshot: bool,
    has_obs_upstream: bool,
    is_long_distance: bool,
    is_canceled_ris: bool,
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
    present_num_cells: usize,
    total_num_cells: usize,
    owner_unk_count: usize,
    owner_total_count: usize,
}

/// Parses the leading ASCII integer track number from a platform string (e.g. `"12 A-C"` -> `12`).
fn parse_track_number(raw: &str) -> Option<i32> {
    let trimmed = raw.trim();
    let digit_end = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_end == 0 {
        return None;
    }
    trimmed.get(0..digit_end)?.parse::<i32>().ok()
}

/// Extracts a feed-qualified operator key for `owner_cancel_rate_3h` grouping
/// (never uses bare sequential `agency_id`, avoiding cross-feed collisions).
fn line_owner_key(line: &rtr_serve::rtr_timetable::Line) -> Option<&str> {
    if let Some(ref op) = line.operator_uid {
        let s = op.as_str().trim();
        if !s.is_empty() {
            return Some(s);
        }
    }
    if let Some(ref name) = line.agency_name {
        let s = name.trim();
        if !s.is_empty() {
            return Some(s);
        }
    }
    None
}

/// Per-`Timetable`-epoch cached static hub topology (`hub_in_deg`, `hub_out_deg`, `hub_has_sbahn_and_fv`).
#[derive(Debug, Clone)]
struct HubTopology {
    in_deg: u32,
    out_deg: u32,
    has_sbahn_and_fv: bool,
}

struct HubTopologyCache {
    tt_epoch: u64,
    by_cluster: HashMap<ClusterIdx, HubTopology>,
}

impl HubTopologyCache {
    fn build(tt_epoch: u64, tt: &Timetable) -> Self {
        let mut in_nbrs: HashMap<ClusterIdx, HashSet<ClusterIdx>> = HashMap::new();
        let mut out_nbrs: HashMap<ClusterIdx, HashSet<ClusterIdx>> = HashMap::new();
        let mut flags: HashMap<ClusterIdx, (bool, bool)> = HashMap::new(); // (has_sbahn, has_fv)

        for route in tt.routes() {
            let line_opt = tt.line(route.line);
            let is_sbahn = line_opt.is_some_and(|l| l.service_class.eq_ignore_ascii_case("S"));
            let is_fv = line_opt.is_some_and(|l| l.is_long_distance);
            let mut prev_cluster: Option<ClusterIdx> = None;
            for &sidx in &route.stops {
                let Some(cidx) = tt.cluster_of(sidx) else {
                    continue;
                };
                let f = flags.entry(cidx).or_insert((false, false));
                f.0 |= is_sbahn;
                f.1 |= is_fv;
                if let Some(prev) = prev_cluster
                    && prev != cidx
                {
                    out_nbrs.entry(prev).or_default().insert(cidx);
                    in_nbrs.entry(cidx).or_default().insert(prev);
                }
                prev_cluster = Some(cidx);
            }
        }

        let mut by_cluster = HashMap::with_capacity(flags.len());
        for (cidx, (has_sbahn, has_fv)) in flags {
            let in_deg = in_nbrs
                .get(&cidx)
                .map_or(0, |s| u32::try_from(s.len()).unwrap_or(u32::MAX));
            let out_deg = out_nbrs
                .get(&cidx)
                .map_or(0, |s| u32::try_from(s.len()).unwrap_or(u32::MAX));
            by_cluster.insert(
                cidx,
                HubTopology {
                    in_deg,
                    out_deg,
                    has_sbahn_and_fv: has_sbahn && has_fv,
                },
            );
        }
        Self {
            tt_epoch,
            by_cluster,
        }
    }

    fn get(&self, cluster: ClusterIdx) -> Option<&HubTopology> {
        self.by_cluster.get(&cluster)
    }
}

/// Lightweight in-process RT delta tracker across consecutive polls (bounded & epoch-scoped).
#[derive(Debug, Clone, Copy)]
struct RtStopObs {
    last_d_ris_min: f64,
    last_change_ts: i64,
    update_count: u32,
    vel_per_h: Option<f64>,
    last_seen_gen: u64,
}

#[derive(Default)]
struct RtHistoryState {
    tt_epoch: u64,
    poll_gen: u64,
    stops: HashMap<(TripIdx, u32), RtStopObs>,
}

impl RtHistoryState {
    fn update(&mut self, tt_epoch: u64, tt: &Timetable, overlay: &RtOverlay, now: EpochSec) {
        if self.tt_epoch != tt_epoch {
            self.tt_epoch = tt_epoch;
            self.poll_gen = 0;
            self.stops.clear();
        }
        self.poll_gen = self.poll_gen.wrapping_add(1);
        let cur_gen = self.poll_gen;
        let now_s = now.get();

        for (&tidx, tr) in &overlay.trips {
            if tr.state.is_unavailable() {
                continue;
            }
            let stop_times = tt.stop_times_of_trip(tidx);
            for (pos, st) in stop_times.iter().enumerate() {
                let ev = tr.event_at(pos);
                if ev.is_unavailable() {
                    continue;
                }
                let Some(d_sec) = ev.arr_delay_sec.or(ev.dep_delay_sec).or(tr.trip_delay_sec)
                else {
                    continue;
                };
                let d_min = f64::from(d_sec) / 60.0;
                if !d_min.is_finite() {
                    continue;
                }
                let obs_ts = tr.update_ts.map_or(now_s, EpochSec::get).min(now_s);
                let key = (tidx, st.seq);
                if let Some(prev) = self.stops.get_mut(&key) {
                    prev.last_seen_gen = cur_gen;
                    if (d_min - prev.last_d_ris_min).abs() > 1e-3 {
                        let dt_sec = obs_ts.saturating_sub(prev.last_change_ts);
                        if dt_sec >= 10 {
                            let dt_h = (dt_sec as f64) / 3600.0;
                            prev.vel_per_h =
                                Some(((d_min - prev.last_d_ris_min) / dt_h).clamp(-120.0, 120.0));
                        }
                        prev.last_d_ris_min = d_min;
                        prev.last_change_ts = obs_ts;
                        prev.update_count = prev.update_count.saturating_add(1);
                    }
                } else if self.stops.len() < MAX_RT_HISTORY_ENTRIES {
                    self.stops.insert(
                        key,
                        RtStopObs {
                            last_d_ris_min: d_min,
                            last_change_ts: obs_ts,
                            update_count: 1,
                            vel_per_h: None,
                            last_seen_gen: cur_gen,
                        },
                    );
                }
            }
        }
        // Prune stops whose trips left the active RT overlay.
        self.stops.retain(|_, obs| obs.last_seen_gen == cur_gen);
    }

    fn obs_for(&self, tidx: TripIdx, seq: u32) -> Option<RtStopObs> {
        self.stops.get(&(tidx, seq)).copied()
    }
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
    hub_180m: HashMap<ClusterIdx, (u32, u32)>,     // (late, total)
    hub_p90_60m: HashMap<ClusterIdx, f32>,
    line_60m: HashMap<LineIdx, (u32, u32)>, // (cancel, total)
    corridor_60m: HashMap<RouteIdx, (u32, u32)>, // (late, total)
    owner_cancel_3h: HashMap<String, (u32, u32)>, // (cancel, total)
    fv_disrupted_clusters: HashSet<ClusterIdx>,
}

impl LiveNetworkStats {
    /// One linear causal pass over `overlay.trips` counting events with `eff_dep <= now`.
    fn compute(tt: &Timetable, overlay: &RtOverlay, now: EpochSec) -> Self {
        let mut stats = Self::default();
        let mut hub_delays_60m: HashMap<ClusterIdx, Vec<f32>> = HashMap::new();
        let now_s = now.get();
        let win_15 = now_s.saturating_sub(900);
        let win_60 = now_s.saturating_sub(3600);
        let win_75 = now_s.saturating_sub(4500);
        let win_180 = now_s.saturating_sub(10_800);

        for (&tidx, tr) in &overlay.trips {
            let Some(trip) = tt.trip(tidx) else {
                continue;
            };
            let line_opt = tt.line(trip.line);
            let is_fv = line_opt.is_some_and(|l| l.is_long_distance);
            let owner_norm = line_opt.and_then(line_owner_key).map(normalize_token);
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
                if eff_dep > now_s || eff_dep < win_180 {
                    continue;
                }
                let is_late = delay_opt.is_some_and(|d| d >= LATE_THRESHOLD_SEC);
                if let Some(ref ok) = owner_norm {
                    let oc = stats.owner_cancel_3h.entry(ok.clone()).or_insert((0, 0));
                    oc.1 = oc.1.saturating_add(1);
                    if is_can {
                        oc.0 = oc.0.saturating_add(1);
                    }
                }
                if let Some(cluster) = tt.cluster_of(sidx) {
                    if !is_can {
                        let h180 = stats.hub_180m.entry(cluster).or_insert((0, 0));
                        h180.1 = h180.1.saturating_add(1);
                        if is_late {
                            h180.0 = h180.0.saturating_add(1);
                        }
                    }
                    if is_fv
                        && eff_dep >= win_75
                        && (is_can || delay_opt.is_some_and(|d| d >= 1800))
                    {
                        stats.fv_disrupted_clusters.insert(cluster);
                    }
                    if eff_dep >= win_60 {
                        let h60 = stats.hub_60m.entry(cluster).or_insert((0, 0, 0));
                        h60.2 = h60.2.saturating_add(1);
                        if is_can {
                            h60.1 = h60.1.saturating_add(1);
                        } else {
                            if is_late {
                                h60.0 = h60.0.saturating_add(1);
                            }
                            if let Some(d) = delay_opt {
                                let d_min =
                                    (f32::from(i16::try_from(d.clamp(-900, 14_400)).unwrap_or(0)))
                                        / 60.0;
                                let vec = hub_delays_60m.entry(cluster).or_default();
                                if vec.len() < 256 {
                                    vec.push(d_min);
                                }
                            }
                        }
                        if eff_dep >= win_15 && !is_can {
                            let h15 = stats.hub_15m.entry(cluster).or_insert((0, 0));
                            h15.1 = h15.1.saturating_add(1);
                            if is_late {
                                h15.0 = h15.0.saturating_add(1);
                            }
                        }
                    }
                }
                if eff_dep >= win_60 {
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
        }
        // Compute p90 delay per active cluster once in O(samples log samples).
        for (cluster, mut vals) in hub_delays_60m {
            if vals.is_empty() {
                continue;
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            let idx = ((vals.len().saturating_sub(1)) as f64 * 0.90).round() as usize;
            if let Some(&p90) = vals.get(idx.min(vals.len() - 1)) {
                stats.hub_p90_60m.insert(cluster, p90);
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

    fn hub_late_180m(&self, cluster: ClusterIdx) -> Option<f32> {
        let &(late, total) = self.hub_180m.get(&cluster)?;
        (total > 0).then_some(late as f32 / total as f32)
    }

    fn hub_p90_delay_60m(&self, cluster: ClusterIdx) -> Option<f32> {
        self.hub_p90_60m.get(&cluster).copied()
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

    fn owner_cancel_3h(&self, owner_norm: &str) -> Option<f32> {
        let &(can, total) = self.owner_cancel_3h.get(owner_norm)?;
        (total > 0).then_some(can as f32 / total as f32)
    }

    fn is_fv_disrupted(&self, cluster: ClusterIdx, prev_cluster: Option<ClusterIdx>) -> bool {
        self.fv_disrupted_clusters.contains(&cluster)
            || prev_cluster.is_some_and(|p| self.fv_disrupted_clusters.contains(&p))
    }
}

struct UpstreamState {
    has_obs: bool,
    last_obs_pos: Option<usize>,
    obs_last_ts: Option<i64>,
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
    last_ris_pos: Option<usize>,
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
    let mut last_ris_pos: Option<usize> = None;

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
            obs_last_ts,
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
            last_ris_pos,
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
            last_ris_pos = Some(pos);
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
        // Match build_features_v5.py `COALESCE(u_dep_ts, u_arr_ts) AS obs_ts`.
        let obs_ts = if let Some(d_dep) = overlay.dep_delay_sec(tidx, pos) {
            st.dep.get().saturating_add(i64::from(d_dep))
        } else if let Some(d_arr) = overlay.arr_delay_sec(tidx, pos) {
            st.arr.get().saturating_add(i64::from(d_arr))
        } else {
            eff_dep
        };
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
                    obs_first_ts = Some(obs_ts);
                }
                obs_last_ts = Some(obs_ts);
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
) -> usize {
    let missing_m = scaler.missing_mask_val();
    let present_m = scaler.present_mask_val();
    let mut present_cells = 0usize;
    for m in x_mask_row.iter_mut() {
        *m = missing_m;
    }
    for (idx, dst) in x_num_row.iter_mut().enumerate() {
        match col_vals.get(idx).copied().flatten() {
            Some(raw) if raw.is_finite() => {
                present_cells = present_cells.saturating_add(1);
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
    present_cells
}

struct InferStats {
    n_nodes: usize,
    n_trips: usize,
    trip_len: usize,
    n_edges: usize,
    n_batches: usize,
    elapsed_ms: u128,
    imputation_ratio: f64,
    owner_unk_ratio: f64,
}

struct CandidateTrip {
    tidx: TripIdx,
    is_long_distance: bool,
    has_delay: bool,
    has_skip: bool,
    earliest_eff_dep: i64,
    stop_positions: Vec<usize>,
}

/// Absolute-time stop window of one inference pass.
#[derive(Debug, Clone, Copy)]
struct InferWindow {
    start: i64,
    end: i64,
    /// Trips with any stop inside this `(start, end)` span belong to an earlier tier and are
    /// skipped here (the far tier never re-infers what the near tier already covers).
    skip_touching: Option<(i64, i64)>,
}

impl InferWindow {
    fn near(now: EpochSec, lookahead_sec: i64) -> Self {
        Self {
            start: now.get().saturating_sub(LIVE_WINDOW_LOOKBACK_SEC),
            end: now.get().saturating_add(lookahead_sec.max(60)),
            skip_touching: None,
        }
    }

    fn far(now: EpochSec, near_lookahead_sec: i64, far_lookahead_sec: i64) -> Self {
        let near = Self::near(now, near_lookahead_sec);
        Self {
            start: near.end.saturating_add(1),
            end: now.get().saturating_add(far_lookahead_sec),
            skip_touching: Some((near.start, near.end)),
        }
    }
}

fn collect_candidate_trips(
    tt: &Timetable,
    overlay: &RtOverlay,
    window: InferWindow,
    max_stops_per_trip: usize,
) -> (Vec<CandidateTrip>, bool) {
    let n_trips_total = tt.n_trips();
    let (win_start, win_end) = (window.start, window.end);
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
        let mut first_in_window: Option<usize> = None;
        let mut touches_earlier_tier = false;

        // A trip that has any stop in the window is inferred from its first in-window stop
        // through its last stop (capped at `max_stops_per_trip`): downstream stops past the
        // window end are included so a leg alighting beyond it still gets a forecast
        // instead of a partial one.
        for (pos, st) in stop_times.iter().enumerate() {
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
            if let Some((skip_lo, skip_hi)) = window.skip_touching
                && hi >= skip_lo
                && lo <= skip_hi
            {
                touches_earlier_tier = true;
                break;
            }
            let in_window = !(hi < win_start || lo > win_end);
            if first_in_window.is_none() {
                if !in_window {
                    continue;
                }
                first_in_window = Some(pos);
            }
            if stop_positions.len() >= max_stops_per_trip {
                break;
            }
            if overlay.stop_event(tidx, pos).is_unavailable() {
                has_skip = true;
            }
            if delay_dep.or(delay_arr).is_some_and(|d| d != 0) {
                has_delay = true;
            }
            earliest_eff_dep = earliest_eff_dep.min(eff_dep);
            stop_positions.push(pos);
        }

        if touches_earlier_tier || stop_positions.is_empty() {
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

    if !candidates.is_empty() || window.skip_touching.is_some() {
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
    build_input_batches_with_context(
        tt,
        overlay,
        spec,
        scaler,
        now,
        LIVE_WINDOW_LOOKAHEAD_SEC,
        max_stops_per_trip,
        max_batch_nodes,
        max_batches,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_input_batches_with_context(
    tt: &Timetable,
    overlay: &RtOverlay,
    spec: &ModelSpec,
    scaler: Option<&EmbeddedScaler>,
    now: EpochSec,
    lookahead_sec: i64,
    max_stops_per_trip: usize,
    max_batch_nodes: usize,
    max_batches: usize,
    calendar: Option<&HolidayCalendar>,
    hub_topo: Option<&HubTopologyCache>,
    rt_history: Option<&RtHistoryState>,
) -> Vec<OwnedRtrmInputs> {
    build_input_batches_tiered(
        tt,
        overlay,
        spec,
        scaler,
        now,
        InferWindow::near(now, lookahead_sec),
        max_stops_per_trip,
        max_batch_nodes,
        max_batches,
        calendar,
        hub_topo,
        rt_history,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_input_batches_tiered(
    tt: &Timetable,
    overlay: &RtOverlay,
    spec: &ModelSpec,
    scaler: Option<&EmbeddedScaler>,
    now: EpochSec,
    window: InferWindow,
    max_stops_per_trip: usize,
    max_batch_nodes: usize,
    max_batches: usize,
    calendar: Option<&HolidayCalendar>,
    hub_topo: Option<&HubTopologyCache>,
    rt_history: Option<&RtHistoryState>,
) -> Vec<OwnedRtrmInputs> {
    if tt.n_trips() == 0 || max_stops_per_trip == 0 || max_batch_nodes == 0 || max_batches == 0 {
        return Vec::new();
    }

    let (mut candidates, used_fallback) =
        collect_candidate_trips(tt, overlay, window, max_stops_per_trip);
    if candidates.is_empty() {
        return Vec::new();
    }

    // Under a batch cap, drop the *latest-departing* trips first so the next hours are always
    // covered; within the same hour prioritize long-distance -> delayed -> skipped/canceled ->
    // soonest-departing. (Departed/in-progress trips share bucket 0.)
    candidates.sort_by_key(|c| {
        (
            c.earliest_eff_dep
                .saturating_sub(now.get())
                .div_euclid(3600)
                .max(0),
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
            calendar,
            hub_topo,
            rt_history,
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
    calendar: Option<&HolidayCalendar>,
    hub_topo: Option<&HubTopologyCache>,
    rt_history: Option<&RtHistoryState>,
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
    let mut present_num_cells = 0usize;
    let mut owner_unk_count = 0usize;
    let mut owner_total_count = 0usize;

    for (t_row, (tidx, juid, stop_positions)) in active_trips.into_iter().enumerate() {
        let Some(trip) = tt.trip(tidx) else {
            continue;
        };
        let line_opt = tt.line(trip.line);
        let is_long_distance = line_opt.is_some_and(|l| l.is_long_distance);
        let owner_raw = line_opt.and_then(line_owner_key);
        let owner_norm = owner_raw.map(normalize_token);
        let agency_name = line_opt.and_then(|l| l.agency_name.as_deref());
        let service_class = line_opt.map(|l| l.service_class.as_str()).unwrap_or("");
        let (owner_idx, owner_is_unk) = match scaler {
            Some(sc) => sc.resolve_owner_idx(agency_name, service_class, spec.n_owner_vocab),
            None => (0, true),
        };
        let cat_idx = match (line_opt, scaler) {
            (Some(l), Some(sc)) => sc.cat_idx_for(&l.service_class, spec.n_cat_vocab),
            (Some(l), None) => service_class_idx(&l.service_class, spec.n_cat_vocab),
            (None, _) => 0,
        };
        let feed = i64::from(trip.feed.0).min(max_feed);
        let feed_u32 = u32::try_from(feed.max(0)).unwrap_or(0);
        let gtfs_feed_id = tt
            .feed(trip.feed)
            .map(|f| f.id.as_str().to_string())
            .unwrap_or_default();
        let stops = tt.stops_of_trip(tidx);
        let stop_times = tt.stop_times_of_trip(tidx);
        let first_dep_sec = stop_times.first().map(|s| s.dep.get());
        let total_stops = stop_times.len();
        let has_ris_snapshot = overlay.trip_rt(tidx).is_some_and(trip_rt_has_delay_obs);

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
            let h_arr_min_raw = ((st.arr.get() - now_s) as f64 / 60.0).max(0.0);
            let mut has_obs_upstream_node = false;
            let mut is_canceled_node = false;
            let mut has_delay_obs_node = false;
            let mut live_delay_min: Option<f64> = None;
            let mut anchor_run_min = 0.0f64;

            if let Some(sc) = scaler {
                col_vals.fill(None);
                let is_can = is_can_vec.get(pos).copied().unwrap_or(false);
                is_canceled_node = is_can;
                let is_plat_chg = is_plat_chg_vec.get(pos).copied().unwrap_or(false);
                let up = upstream.get(pos);
                has_obs_upstream_node = up.is_some_and(|u| u.has_obs);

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
                has_delay_obs_node = d_ris_opt.is_some();
                live_delay_min = d_ris_opt;
                let ref_pos = up.and_then(|u| u.last_obs_pos.or(u.last_ris_pos));
                anchor_run_min = match ref_pos.and_then(|p| stop_times.get(p)) {
                    Some(p_st) => ((st.arr.get() - p_st.dep.get()).max(0) as f64) / 60.0,
                    None => {
                        first_dep_sec.map_or(0.0, |fd| ((st.arr.get() - fd).max(0) as f64) / 60.0)
                    }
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
                    // In-process RT history deltas: ris_age_min, d_ris_vel_per_h, d_ris_update_count
                    let rt_obs = rt_history.and_then(|rh| rh.obs_for(tidx, st.seq));
                    let ris_age_min_opt = rt_obs
                        .map(|o| ((now_s.saturating_sub(o.last_change_ts)).max(0) as f64) / 60.0);
                    if let Some(age) = ris_age_min_opt {
                        write_node_features(sc, xnr, xmr, &mut col_vals, "ris_age_min", age);
                    }
                    if let Some(obs) = rt_obs {
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "d_ris_update_count",
                            f64::from(obs.update_count),
                        );
                        if let Some(vel) = obs.vel_per_h {
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "d_ris_vel_per_h",
                                vel,
                            );
                        }
                    }
                    // Platform delta tracks when both scheduled & RT track parse to integers.
                    if let Some(&sidx_cur) = stops.get(pos)
                        && let Some(stop_cur) = tt.stop(sidx_cur)
                        && let (Some(sched_plat), Some(live_plat)) = (
                            stop_cur.platform_code.as_deref(),
                            u32::try_from(pos)
                                .ok()
                                .and_then(|p| overlay.live_track_at(tidx, p)),
                        )
                        && let (Some(sp), Some(lp)) = (
                            parse_track_number(sched_plat),
                            parse_track_number(live_plat),
                        )
                    {
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "platform_delta_tracks",
                            f64::from((lp - sp).abs()),
                        );
                    } else if has_ris_snapshot && !is_plat_chg {
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "platform_delta_tracks",
                            0.0,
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
                        let mut rem_dwell_slack = 0.0f64;
                        for q in start_q..=pos {
                            let q_can = is_can_vec.get(q).copied().unwrap_or(false);
                            if q < pos {
                                if q_can {
                                    skip_ahead = skip_ahead.saturating_add(1);
                                    if let (Some(a0), Some(a1)) =
                                        (stop_times.get(q), stop_times.get(q.saturating_add(1)))
                                    {
                                        bypassed_min +=
                                            ((a1.arr.get() - a0.arr.get()).max(0) as f64) / 60.0;
                                    }
                                } else if let Some(sq) = stop_times.get(q) {
                                    let dwell_q =
                                        ((sq.dep.get() - sq.arr.get()).max(0) as f64) / 60.0;
                                    rem_dwell_slack += (dwell_q - 1.0).max(0.0);
                                }
                            }
                            if !q_can {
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
                            "rem_dwell_slack_ahead_min",
                            rem_dwell_slack,
                        );
                        write_node_features(
                            sc,
                            xnr,
                            xmr,
                            &mut col_vals,
                            "stops_remaining",
                            rem_non_can.max(1) as f64,
                        );
                        // Overdue ghost-start or unpassed overdue stop.
                        let eff_dep_sec = st.dep.get().saturating_add(
                            overlay
                                .dep_delay_sec(tidx, pos)
                                .or_else(|| overlay.arr_delay_sec(tidx, pos))
                                .map_or(0, i64::from),
                        );
                        let stop_unpassed = overlay.arr_delay_sec(tidx, pos).is_none()
                            && overlay.dep_delay_sec(tidx, pos).is_none();
                        let origin_ghost = !u.has_obs
                            && first_dep_sec.is_some_and(|fd| fd <= now_s.saturating_sub(90));
                        let stop_ghost = !is_can && stop_unpassed && now_s > eff_dep_sec;
                        if origin_ghost || stop_ghost {
                            let ref_ts = if origin_ghost {
                                first_dep_sec.unwrap_or(eff_dep_sec)
                            } else {
                                eff_dep_sec
                            };
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "is_overdue_ghost",
                                1.0,
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "overdue_ghost_min",
                                ((now_s.saturating_sub(ref_ts)) as f64 / 60.0).max(0.0),
                            );
                        } else {
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "is_overdue_ghost",
                                0.0,
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "overdue_ghost_min",
                                0.0,
                            );
                        }
                        if u.has_obs
                            && let Some(d_ris) = d_ris_opt
                        {
                            let diff = d_ris - u.d_obs_upstream;
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "ris_vs_obs_diff",
                                diff,
                            );
                            if let Some(age) = ris_age_min_opt {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "ris_fresh_x_obs",
                                    (-age.max(0.0) / 20.0).exp() * diff,
                                );
                            }
                        }

                        let obs_age_min_opt = u
                            .obs_last_ts
                            .filter(|_| u.has_obs)
                            .map(|t_last| ((now_s.saturating_sub(t_last)) as f64 / 60.0).max(0.0));
                        if let Some(obs_age) = obs_age_min_opt {
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "obs_age_min",
                                obs_age,
                            );
                            if let Some(ris_age) = ris_age_min_opt {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "obs_ris_age_diff",
                                    obs_age - ris_age,
                                );
                            }
                        }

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
                                "asinh_d_obs_upstream",
                                (u.d_obs_upstream / 10.0).asinh(),
                            );
                            let obs_decay = (-obs_age_min_opt.unwrap_or(0.0).max(0.0) / 60.0).exp();
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "d_obs_decayed",
                                u.d_obs_upstream * obs_decay,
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

                    // Schedule / geometry / calendar features.
                    // Both `s2_l4_can_only_v2` and `s3_l4_live_only_v1` were trained strictly
                    // on horizons in `[0, 210]` min (`h_over_210` std == 0.0). Clamp all
                    // horizon features to `[0, TRAINED_MAX_HORIZON_MIN]` so tomorrow's trains
                    // never extrapolate out-of-distribution to `+20σ`, while keeping
                    // `h_arr_min_raw` in `NodeMeta` for the post-inference prior guard.
                    let h_arr_min = h_arr_min_raw.clamp(0.0, TRAINED_MAX_HORIZON_MIN);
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
                        h_arr_min,
                    );
                    write_node_features(sc, xnr, xmr, &mut col_vals, "h_over_210", 0.0);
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
                        if let Some(cal) = calendar {
                            let iso_date = local_dt.date_naive().format("%Y-%m-%d").to_string();
                            let cf = cal.features_for(
                                &iso_date,
                                u8::try_from(isodow).unwrap_or(1),
                                u8::try_from(hr).unwrap_or(0),
                                None,
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "is_public_holiday",
                                if cf.is_public_holiday { 1.0 } else { 0.0 },
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "is_bridge_day",
                                if cf.is_bridge_day { 1.0 } else { 0.0 },
                            );
                            // Majority share fallback when stop Bundesland is unavailable.
                            let is_ferien_fallback =
                                cf.is_ferien_local || cf.ferien_pop_share >= 0.5;
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "is_ferien_local",
                                if is_ferien_fallback { 1.0 } else { 0.0 },
                            );
                            // RV gating matches build_features_v5.py (0.0 for regional trains).
                            let ferien_share = if is_long_distance {
                                cf.ferien_pop_share
                            } else {
                                0.0
                            };
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "ferien_pop_share",
                                ferien_share,
                            );
                        }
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
                        if let Some(ht) = hub_topo.and_then(|c| c.get(stop.cluster)) {
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "hub_in_deg",
                                f64::from(ht.in_deg),
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "hub_out_deg",
                                f64::from(ht.out_deg),
                            );
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "hub_has_sbahn_and_fv",
                                if ht.has_sbahn_and_fv { 1.0 } else { 0.0 },
                            );
                        }
                        if let Some(ns) = net_stats {
                            let h15 = ns.hub_late_15m(stop.cluster);
                            let h60 = ns.hub_late_60m(stop.cluster);
                            if let Some(r) = h15 {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "hub_late_15m",
                                    f64::from(r),
                                );
                            }
                            if let Some(r) = h60 {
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
                            if let (Some(r15), Some(r60)) = (h15, h60) {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "hub_shock_trend",
                                    f64::from(r15 - r60),
                                );
                            }
                            if let Some(r) = ns.hub_late_180m(stop.cluster) {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "hub_late_180m",
                                    f64::from(r),
                                );
                            }
                            if let Some(p90) = ns.hub_p90_delay_60m(stop.cluster) {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "hub_p90_delay_60m",
                                    f64::from(p90),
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
                            if let Some(ref ok) = owner_norm
                                && let Some(r) = ns.owner_cancel_3h(ok)
                            {
                                write_node_features(
                                    sc,
                                    xnr,
                                    xmr,
                                    &mut col_vals,
                                    "owner_cancel_rate_3h",
                                    f64::from(r),
                                );
                            }
                            let prev_cluster = pos
                                .checked_sub(1)
                                .and_then(|p| stops.get(p))
                                .and_then(|&ps| tt.cluster_of(ps));
                            write_node_features(
                                sc,
                                xnr,
                                xmr,
                                &mut col_vals,
                                "same_corridor_fv_disrupted",
                                if ns.is_fv_disrupted(stop.cluster, prev_cluster) {
                                    1.0
                                } else {
                                    0.0
                                },
                            );
                        }
                    }

                    present_num_cells = present_num_cells
                        .saturating_add(finalize_node_features(sc, xnr, xmr, &col_vals));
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
                        present_num_cells = present_num_cells.saturating_add(1);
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
            x_cat.push(owner_idx);
            if scaler.is_none() {
                let trip_unavail = overlay
                    .trip_rt(tidx)
                    .is_some_and(|t| t.state.is_unavailable());
                let ev_unavail = overlay.stop_event(tidx, pos).is_unavailable();
                is_canceled_node = trip_unavail || ev_unavail;
                if !is_canceled_node {
                    let direct_d = overlay
                        .arr_delay_sec(tidx, pos)
                        .or_else(|| overlay.dep_delay_sec(tidx, pos))
                        .map(|d| f64::from(d) / 60.0);
                    has_delay_obs_node = direct_d.is_some();
                    live_delay_min = direct_d;
                    anchor_run_min = if direct_d.is_some() {
                        0.0
                    } else {
                        first_dep_sec.map_or(0.0, |fd| ((st.arr.get() - fd).max(0) as f64) / 60.0)
                    };
                }
            }
            owner_total_count = owner_total_count.saturating_add(1);
            if owner_is_unk {
                owner_unk_count = owner_unk_count.saturating_add(1);
            }
            x_cat.push(tod);
            feed_id.push(feed);
            node_meta.push(NodeMeta {
                juid: juid.clone(),
                seq: st.seq,
                tidx,
                pos,
                gtfs_trip_id: trip.gtfs_id.as_str().to_string(),
                gtfs_feed_id: gtfs_feed_id.clone(),
                service_date: trip.service_date,
                feed_id: feed_u32,
                sched_arr_sec: st.arr.get(),
                obs_upstream_weight: obs_weight,
                h_arr_min_raw,
                live_delay_min,
                anchor_run_min,
                has_ris_snapshot: has_ris_snapshot && has_delay_obs_node,
                has_obs_upstream: has_obs_upstream_node,
                is_long_distance,
                is_canceled_ris: is_canceled_node,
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

    // use_prior == true bundles are rejected at load time; never fabricate all-zero prior_vec.
    let prior_vec = None;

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
        present_num_cells,
        total_num_cells: node_cursor.saturating_mul(n_num),
        owner_unk_count,
        owner_total_count,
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

#[derive(Debug, Clone, Copy, PartialEq)]
struct RecalibratedForecast {
    expected: f64,
    p50: f64,
    p80: f64,
    p90: f64,
    p95: f64,
    cvar90: f64,
    p_cancel: f64,
    pmf15: [f32; NUM_DELAY_BINS],
    p_gt5: f64,
    p_gt15: f64,
}

fn normalize_pmf15(pmf: &mut [f32; NUM_DELAY_BINS]) {
    let mut sum = 0.0f64;
    for bin in pmf.iter_mut() {
        let v = f64::from(*bin);
        if v.is_finite() && v > 0.0 {
            sum += v;
        } else {
            *bin = 0.0;
        }
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for bin in pmf.iter_mut() {
            *bin = (f64::from(*bin) * inv) as f32;
        }
    } else if let Some(first) = pmf.first_mut() {
        *first = 1.0;
    }
}

/// Computes `(p_gt5, p_gt15)` strictly from `pmf15` using `DELAY_BIN_BOUNDS_MIN`
/// (bins with `lo >= 5.0` are `5..15`; bins with `lo >= 15.0` are `8..15`),
/// ensuring `0.0 <= p_gt15 <= p_gt5 <= 1.0` and exact agreement with MC sampling.
fn tail_probs_from_pmf15(pmf: &[f32; NUM_DELAY_BINS]) -> (f64, f64) {
    let mut p_gt5 = 0.0f64;
    let mut p_gt15 = 0.0f64;
    for (&p, &(lo, _)) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()) {
        let pf = if p.is_finite() {
            f64::from(p).max(0.0)
        } else {
            0.0
        };
        if lo >= 5.0 {
            p_gt5 += pf;
        }
        if lo >= 15.0 {
            p_gt15 += pf;
        }
    }
    let gt5 = p_gt5.clamp(0.0, 1.0);
    let gt15 = p_gt15.clamp(0.0, gt5);
    (gt5, gt15)
}

/// Mean delay (min) matching `rtr_routing::copula::sample_delay_from_cdf15`
/// (bin 0 is a point mass at `0.0`; bins `1..15` are uniform over `[lo, hi]`).
fn pmf15_mean(pmf: &[f32; NUM_DELAY_BINS]) -> f64 {
    let mut total = 0.0f64;
    let mut acc = 0.0f64;
    for (idx, (&p, &(lo, hi))) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate() {
        let pf = if p.is_finite() {
            f64::from(p).max(0.0)
        } else {
            0.0
        };
        let mid = if idx == 0 { 0.0 } else { 0.5 * (lo + hi) };
        acc += pf * mid;
        total += pf;
    }
    if total > 0.0 { acc / total } else { 0.0 }
}

/// Quantile (min) matching `rtr_routing::copula::sample_delay_from_cdf15`.
fn pmf15_quantile(pmf: &[f32; NUM_DELAY_BINS], q: f64) -> f64 {
    let qc = q.clamp(0.0, 1.0);
    let mut total = 0.0f64;
    for &p in pmf.iter() {
        if p.is_finite() && p > 0.0 {
            total += f64::from(p);
        }
    }
    if total <= 0.0 {
        return 0.0;
    }
    let target = qc * total;
    let mut prev_cdf = 0.0f64;
    for (idx, (&p, &(lo, hi))) in pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate() {
        let pf = if p.is_finite() {
            f64::from(p).max(0.0)
        } else {
            0.0
        };
        let cdf = prev_cdf + pf;
        if target <= cdf || idx == NUM_DELAY_BINS - 1 {
            if idx == 0 {
                return 0.0;
            }
            let frac = if pf > 1e-12 {
                ((target - prev_cdf) / pf).clamp(0.0, 1.0)
            } else {
                0.5
            };
            return (lo + frac * (hi - lo)).max(0.0);
        }
        prev_cdf = cdf;
    }
    0.0
}

fn pmf15_cvar90(pmf: &[f32; NUM_DELAY_BINS]) -> f64 {
    [0.91, 0.93, 0.95, 0.97, 0.99]
        .iter()
        .map(|&q| pmf15_quantile(pmf, q))
        .sum::<f64>()
        / 5.0
}

/// Shifts a 15-bin delay PMF by `delay_offset_min`, re-binning mass into
/// `DELAY_BIN_BOUNDS_MIN` (bin 0 acts as a point mass at `0.0` shifted to `max(0, off)`,
/// matching `copula.rs`; bins `1..15` shift uniformly as `[lo + off, hi + off]`,
/// clamping probability below `0.5` into bin 0 and above `180.0` into bin 14).
fn shift_pmf15(raw_pmf: &[f32; NUM_DELAY_BINS], delay_offset_min: f64) -> [f32; NUM_DELAY_BINS] {
    let off = if delay_offset_min.is_finite() {
        delay_offset_min
    } else {
        0.0
    };
    let mut out = [0.0f32; NUM_DELAY_BINS];
    if off == 0.0 {
        out = *raw_pmf;
        normalize_pmf15(&mut out);
        return out;
    }
    let mut acc = [0.0f64; NUM_DELAY_BINS];
    let last_idx = NUM_DELAY_BINS.saturating_sub(1);
    for (src_idx, (&p_raw, &(src_lo, src_hi))) in
        raw_pmf.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate()
    {
        let mass = if p_raw.is_finite() {
            f64::from(p_raw).max(0.0)
        } else {
            0.0
        };
        if mass <= 0.0 {
            continue;
        }
        if src_idx == 0 {
            let pos = off.max(0.0);
            let mut placed = false;
            for (dst_slot, &(_, dst_hi)) in acc.iter_mut().zip(DELAY_BIN_BOUNDS_MIN.iter()) {
                if pos <= dst_hi {
                    *dst_slot += mass;
                    placed = true;
                    break;
                }
            }
            if !placed && let Some(last) = acc.last_mut() {
                *last += mass;
            }
            continue;
        }
        let sh_lo = src_lo + off;
        let sh_hi = src_hi + off;
        let width = (sh_hi - sh_lo).max(1e-12);
        for (dst_idx, (dst_slot, &(dst_lo, dst_hi))) in
            acc.iter_mut().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate()
        {
            let eff_lo = if dst_idx == 0 {
                f64::NEG_INFINITY
            } else {
                dst_lo
            };
            let eff_hi = if dst_idx == last_idx {
                f64::INFINITY
            } else {
                dst_hi
            };
            let ov = sh_hi.min(eff_hi) - sh_lo.max(eff_lo);
            if ov > 0.0 {
                *dst_slot += mass * (ov / width);
            }
        }
    }
    for (dst, &val) in out.iter_mut().zip(acc.iter()) {
        *dst = val as f32;
    }
    normalize_pmf15(&mut out);
    out
}

/// Applies online delay offset consistently to quantiles, expected value, and `pmf15`
/// (recomputing `p_gt5` and `p_gt15` from the recalibrated `pmf15` so MC sampling stays
/// aligned with the online recalibrator), plus cancellation log-odds bias.
#[allow(clippy::too_many_arguments)]
fn apply_recalibration(
    expected: f64,
    p50: f64,
    p80: f64,
    p90: f64,
    p95: f64,
    cvar90: f64,
    p_cancel: f64,
    raw_pmf15: &[f32; NUM_DELAY_BINS],
    delay_offset_min: f64,
    cancel_delta_logit: f64,
) -> RecalibratedForecast {
    let off = if delay_offset_min.is_finite() {
        delay_offset_min
    } else {
        0.0
    };
    let finite_nonneg = |v: f64| if v.is_finite() { v.max(0.0) } else { 0.0 };
    let exp_adj = finite_nonneg(expected + off);
    let p50_adj = finite_nonneg(p50 + off);
    let p80_adj = finite_nonneg(p80 + off).max(p50_adj);
    let p90_adj = finite_nonneg(p90 + off).max(p80_adj);
    let p95_adj = finite_nonneg(p95 + off).max(p90_adj);
    let cvar90_adj = finite_nonneg(cvar90 + off).max(p95_adj);
    let p_cancel_adj =
        apply_cancel_prob(p_cancel, cancel_delta_logit).clamp(MIN_PROB_CLAMP, 1.0 - MIN_PROB_CLAMP);
    let pmf15 = shift_pmf15(raw_pmf15, off);
    let (p_gt5, p_gt15) = tail_probs_from_pmf15(&pmf15);
    RecalibratedForecast {
        expected: exp_adj,
        p50: p50_adj,
        p80: p80_adj,
        p90: p90_adj,
        p95: p95_adj,
        cvar90: cvar90_adj,
        p_cancel: p_cancel_adj,
        pmf15,
        p_gt5,
        p_gt15,
    }
}

/// Returns `true` when `tr` carries at least one actual delay observation
/// (trip-level fallback delay or a non-unavailable, non-`NoData` stop event
/// with an arrival or departure delay). Track-only / platform-only updates
/// with `state = NoData` (or `TrackChanged`) and no delay values return `false`.
fn trip_rt_has_delay_obs(tr: &TripRt) -> bool {
    if tr.state.is_unavailable() {
        return false;
    }
    if tr.trip_delay_sec.is_some() {
        return true;
    }
    tr.stop_events.iter().any(|ev| {
        !ev.is_unavailable()
            && ev.state != RealtimeState::NoData
            && (ev.arr_delay_sec.is_some() || ev.dep_delay_sec.is_some())
    })
}

/// Conservative lower-bound guard against impossible live-delay recovery
/// (e.g., Hurdle-MoLN `w0` putting large mass in bin 0 `<= 0.5m` for a train
/// already `+57m` late on a 17 min segment).
///
/// Leaves unanchored legs (`None`), canceled stops, and normal delays
/// (`< 10m`) completely untouched. When active, shifts mass in bins strictly
/// below `floor_min = max(0, d_obs - min(15m, 0.20 * run_min))` into the bin
/// covering `floor_min`, conserving probability mass `= 1.0`, and recomputes
/// `expected`, `p50..p95`, `cvar90`, `p_gt5`, and `p_gt15` consistently.
fn apply_live_delay_anchor_guard(
    fc: RecalibratedForecast,
    live_delay_min: Option<f64>,
    anchor_run_min: f64,
    is_canceled_ris: bool,
) -> RecalibratedForecast {
    if is_canceled_ris {
        return fc;
    }
    let Some(d_obs) = live_delay_min.filter(|v| v.is_finite()) else {
        return fc;
    };
    if d_obs < LIVE_ANCHOR_MIN_DELAY_MIN {
        return fc;
    }
    let run_min = if anchor_run_min.is_finite() {
        anchor_run_min.max(0.0)
    } else {
        0.0
    };
    let max_recovery = (LIVE_ANCHOR_RECOVERY_FRAC * run_min).min(LIVE_ANCHOR_MAX_RECOVERY_MIN);
    let floor_min = (d_obs - max_recovery).max(0.0);
    let bin0_hi = DELAY_BIN_BOUNDS_MIN.first().map_or(0.5, |&(_, hi)| hi);
    if floor_min <= bin0_hi {
        return fc;
    }
    let floor_bin = DELAY_BIN_BOUNDS_MIN
        .iter()
        .position(|&(_, hi)| hi > floor_min)
        .unwrap_or(NUM_DELAY_BINS - 1);
    if floor_bin == 0 {
        return fc;
    }
    let mut anchored = fc.pmf15;
    let mut moved = 0.0f64;
    for slot in anchored.iter_mut().take(floor_bin) {
        let v = f64::from(*slot);
        if v.is_finite() && v > 0.0 {
            moved += v;
        }
        *slot = 0.0;
    }
    if moved <= 0.0 {
        return fc;
    }
    if let Some(dst) = anchored.get_mut(floor_bin) {
        let cur = if dst.is_finite() {
            f64::from(*dst).max(0.0)
        } else {
            0.0
        };
        *dst = (cur + moved) as f32;
    }
    normalize_pmf15(&mut anchored);
    let (p_gt5, p_gt15) = tail_probs_from_pmf15(&anchored);
    let expected = pmf15_mean(&anchored).max(floor_min);
    let p50 = pmf15_quantile(&anchored, 0.50).max(floor_min);
    let p80 = pmf15_quantile(&anchored, 0.80).max(p50);
    let p90 = pmf15_quantile(&anchored, 0.90).max(p80);
    let p95 = pmf15_quantile(&anchored, 0.95).max(p90);
    let cvar90 = pmf15_cvar90(&anchored).max(p95);
    RecalibratedForecast {
        expected,
        p50,
        p80,
        p90,
        p95,
        cvar90,
        p_cancel: fc.p_cancel,
        pmf15: anchored,
        p_gt5,
        p_gt15,
    }
}

/// Prior blend weight for unanchored (`!has_ris_snapshot && !has_obs_upstream`) legs.
/// Live observed legs, upstream-observed legs, and canceled stops always return `0.0`.
fn unanchored_prior_weight(
    has_ris_snapshot: bool,
    has_obs_upstream: bool,
    is_canceled_ris: bool,
    h_arr_min_raw: f64,
) -> f64 {
    if has_ris_snapshot || has_obs_upstream || is_canceled_ris {
        return 0.0;
    }
    if !h_arr_min_raw.is_finite() {
        return 1.0;
    }
    ((h_arr_min_raw - PRIOR_RAMP_START_MIN) / (PRIOR_RAMP_END_MIN - PRIOR_RAMP_START_MIN))
        .clamp(0.0, 1.0)
}

/// Conservative floor against optimistic collapse of unanchored `live=False` forecasts
/// (in `live_only_schema_v1`, `d_ris` has no mask column and imputes to `0.0`, which causes
/// unanchored tomorrow ICE predictions to collapse to `exp ~1.0m, P(>15m) ~0.3%`).
///
/// Only lifts forecasts whose mean or `P(>15m)` falls below the class-stratified German
/// rail unconditional prior; never drags down higher-delay predictions and never touches
/// live observed (`has_ris_snapshot=1`), upstream-observed, or canceled legs.
fn apply_unanchored_prior_guard(
    fc: RecalibratedForecast,
    has_ris_snapshot: bool,
    has_obs_upstream: bool,
    is_canceled_ris: bool,
    is_long_distance: bool,
    h_arr_min_raw: f64,
) -> RecalibratedForecast {
    let w = unanchored_prior_weight(
        has_ris_snapshot,
        has_obs_upstream,
        is_canceled_ris,
        h_arr_min_raw,
    );
    if w <= 0.0 {
        return fc;
    }
    let prior_pmf = if is_long_distance {
        &FV_UNANCHORED_PMF15
    } else {
        &RV_UNANCHORED_PMF15
    };
    let prior_mean = pmf15_mean(prior_pmf);
    let (_, prior_gt15) = tail_probs_from_pmf15(prior_pmf);
    let fc_pmf_mean = pmf15_mean(&fc.pmf15);
    // Only blend when both mean and >15m tail fall below the prior so the convex
    // combination can never decrease `pmf15_mean` or `p_gt15`.
    if fc.expected >= prior_mean || fc_pmf_mean >= prior_mean || fc.p_gt15 >= prior_gt15 {
        return fc;
    }
    let mut blended = [0.0f32; NUM_DELAY_BINS];
    for (dst, (&m, &p)) in blended
        .iter_mut()
        .zip(fc.pmf15.iter().zip(prior_pmf.iter()))
    {
        let mv = if m.is_finite() {
            f64::from(m).max(0.0)
        } else {
            0.0
        };
        let pv = f64::from(p).max(0.0);
        *dst = ((1.0 - w) * mv + w * pv) as f32;
    }
    normalize_pmf15(&mut blended);
    let (p_gt5, p_gt15) = tail_probs_from_pmf15(&blended);
    let expected = fc.expected.max(pmf15_mean(&blended));
    let p50 = fc.p50.max(pmf15_quantile(&blended, 0.50));
    let p80 = fc.p80.max(pmf15_quantile(&blended, 0.80)).max(p50);
    let p90 = fc.p90.max(pmf15_quantile(&blended, 0.90)).max(p80);
    let p95 = fc.p95.max(pmf15_quantile(&blended, 0.95)).max(p90);
    let cvar90 = fc.cvar90.max(pmf15_cvar90(&blended)).max(p95);
    RecalibratedForecast {
        expected,
        p50,
        p80,
        p90,
        p95,
        cvar90,
        p_cancel: fc.p_cancel,
        pmf15: blended,
        p_gt5,
        p_gt15,
    }
}

fn decode_stop_event_forecast(
    outputs: &RtrmOutputs,
    i: usize,
    k: usize,
    meta: &NodeMeta,
    recalibrators: Option<(&CausalRecalibrator, &CancelCalibrator)>,
) -> (StopEventForecast, (f64, f64, f64, f64, f64)) {
    let fdim = outputs.factor_dim;
    let w0 = outputs.w0.get(i).copied().unwrap_or(0.0);
    let p_cancel_raw = f64::from(outputs.p_cancel.get(i).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
    let m_start = i.saturating_mul(k);
    let m_end = m_start.saturating_add(k);
    let w_mix = outputs.w_mix.get(m_start..m_end).unwrap_or(&[]);
    let mu = outputs.mu.get(m_start..m_end).unwrap_or(&[]);
    let sigma = outputs.sigma.get(m_start..m_end).unwrap_or(&[]);

    let expected_raw = moln_mean_f64(w_mix, mu, sigma);
    let p_gt5_raw = (1.0 - moln_cdf_f64(w0, w_mix, mu, sigma, 5.0)).clamp(0.0, 1.0);
    let p_gt15_raw = (1.0 - moln_cdf_f64(w0, w_mix, mu, sigma, 15.0)).clamp(0.0, 1.0);
    let p50_raw = moln_quantile_f64(w0, w_mix, mu, sigma, 0.50);
    let p80_raw = moln_quantile_f64(w0, w_mix, mu, sigma, 0.80);
    let p90_raw = moln_quantile_f64(w0, w_mix, mu, sigma, 0.90);
    let p95_raw = moln_quantile_f64(w0, w_mix, mu, sigma, 0.95);
    let cvar90_raw = [0.91, 0.93, 0.95, 0.97, 0.99]
        .iter()
        .map(|&q| moln_quantile_f64(w0, w_mix, mu, sigma, q))
        .sum::<f64>()
        / 5.0;

    let mut pmf15_raw = [0.0f32; NUM_DELAY_BINS];
    let mut prev_cdf = 0.0f64;
    for (bin, &(_, hi)) in pmf15_raw.iter_mut().zip(DELAY_BIN_BOUNDS_MIN.iter()) {
        let cdf = moln_cdf_f64(w0, w_mix, mu, sigma, hi);
        let mass = (cdf - prev_cdf).max(0.0);
        *bin = mass as f32;
        prev_cdf = cdf.max(prev_cdf);
    }
    normalize_pmf15(&mut pmf15_raw);

    let recal = if let Some((delay_recal, cancel_recal)) = recalibrators {
        apply_recalibration(
            expected_raw,
            p50_raw,
            p80_raw,
            p90_raw,
            p95_raw,
            cvar90_raw,
            p_cancel_raw,
            &pmf15_raw,
            delay_recal.offset_for_feed(meta.feed_id),
            cancel_recal.delta_logit_for_feed(meta.feed_id),
        )
    } else {
        let (p_gt5_norm, p_gt15_norm) = tail_probs_from_pmf15(&pmf15_raw);
        RecalibratedForecast {
            expected: expected_raw,
            p50: p50_raw,
            p80: p80_raw,
            p90: p90_raw,
            p95: p95_raw,
            cvar90: cvar90_raw,
            p_cancel: p_cancel_raw,
            pmf15: pmf15_raw,
            p_gt5: p_gt5_norm,
            p_gt15: p_gt15_norm,
        }
    };

    let guarded = apply_unanchored_prior_guard(
        recal,
        meta.has_ris_snapshot,
        meta.has_obs_upstream,
        meta.is_canceled_ris,
        meta.is_long_distance,
        meta.h_arr_min_raw,
    );
    let RecalibratedForecast {
        expected,
        p50,
        p80,
        p90,
        p95,
        cvar90,
        p_cancel,
        pmf15,
        p_gt5,
        p_gt15,
    } = apply_live_delay_anchor_guard(
        guarded,
        meta.live_delay_min,
        meta.anchor_run_min,
        meta.is_canceled_ris,
    );

    let mut f_arr = [0.0f32; FactorVec::DIM];
    let f_start = i.saturating_mul(fdim);
    let f_slice = outputs
        .factors
        .get(f_start..f_start.saturating_add(fdim))
        .unwrap_or(&[]);
    for (dst, &src) in f_arr.iter_mut().zip(f_slice.iter()) {
        *dst = src;
    }

    // Leave `moln: None` so `rtr-routing` MC samples directly from `pmf15`,
    // which already integrates the exact multi-component `moln_cdf_f64`
    // (with the `<= 0m` hurdle mapped to `0.0` rather than `HURDLE_DELTA_F64 = -15.0`).
    let fc = StopEventForecast::from_factor_vec_with_stats(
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
        None,
        FactorVec(f_arr),
    );
    (
        fc,
        (expected_raw, p_cancel_raw, p_gt5_raw, p_gt15_raw, p90_raw),
    )
}

#[allow(clippy::too_many_arguments)]
fn infer_snapshot_with_context(
    tt: &Timetable,
    overlay: &RtOverlay,
    loaded: &LoadedEngine,
    now: EpochSec,
    params: &LiveInferParams,
    hub_topo: Option<&HubTopologyCache>,
    rt_history: Option<&RtHistoryState>,
    recalibrators: Option<(&CausalRecalibrator, &CancelCalibrator)>,
) -> Result<Option<(InMemoryForecastSource, InferStats, Vec<PendingCandidate>)>, String> {
    infer_snapshot_tiered(
        tt,
        overlay,
        loaded,
        now,
        params,
        hub_topo,
        rt_history,
        recalibrators,
        false,
    )
}

/// One inference pass over the near window (`far = false`) or the far window (`far = true`,
/// trips departing after the near window up to `far_lookahead_sec`). Far-tier passes never
/// emit settlement candidates: their lead time is too long to feed online calibration.
#[allow(clippy::too_many_arguments)]
fn infer_snapshot_tiered(
    tt: &Timetable,
    overlay: &RtOverlay,
    loaded: &LoadedEngine,
    now: EpochSec,
    params: &LiveInferParams,
    hub_topo: Option<&HubTopologyCache>,
    rt_history: Option<&RtHistoryState>,
    recalibrators: Option<(&CausalRecalibrator, &CancelCalibrator)>,
    far: bool,
) -> Result<Option<(InMemoryForecastSource, InferStats, Vec<PendingCandidate>)>, String> {
    let started = Instant::now();
    let spec = loaded.engine.spec();
    let (window, max_batches) = if far {
        (
            InferWindow::far(now, params.lookahead_sec, params.far_lookahead_sec),
            params.far_max_batches,
        )
    } else {
        (
            InferWindow::near(now, params.lookahead_sec),
            params.max_batches,
        )
    };
    let batches = build_input_batches_tiered(
        tt,
        overlay,
        spec,
        loaded.scaler.as_deref(),
        now,
        window,
        params.max_stops_per_trip,
        MAX_BATCH_NODES,
        max_batches,
        params.calendar.as_deref(),
        hub_topo,
        rt_history,
    );
    if batches.is_empty() {
        return Ok(None);
    }

    let mut source_opt: Option<InMemoryForecastSource> = None;
    let mut total_nodes = 0usize;
    let mut total_trips = 0usize;
    let mut max_trip_len = 0usize;
    let mut total_edges = 0usize;
    let mut total_present_cells = 0usize;
    let mut total_num_cells = 0usize;
    let mut total_owner_unk = 0usize;
    let mut total_owner = 0usize;
    let n_batches = batches.len();
    let k = spec.n_moln_components;
    let mut pending = Vec::new();

    for owned in batches {
        total_nodes = total_nodes.saturating_add(owned.n_nodes);
        total_trips = total_trips.saturating_add(owned.n_trips);
        max_trip_len = max_trip_len.max(owned.trip_len);
        total_edges = total_edges.saturating_add(owned.n_edges);
        total_present_cells = total_present_cells.saturating_add(owned.present_num_cells);
        total_num_cells = total_num_cells.saturating_add(owned.total_num_cells);
        total_owner_unk = total_owner_unk.saturating_add(owned.owner_unk_count);
        total_owner = total_owner.saturating_add(owned.owner_total_count);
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
        for (i, meta) in owned.node_meta.into_iter().enumerate() {
            let (fc, (expected_raw, p_cancel_raw, p_gt5, p_gt15, p90_raw)) =
                decode_stop_event_forecast(&outputs, i, k, &meta, recalibrators);

            // Record RAW (uncalibrated) model outputs BEFORE recalibration to prevent feedback loops.
            if !far
                && meta.sched_arr_sec.saturating_sub(now.get()) >= MIN_LEAD_SEC
                && pending.len() < MAX_PENDING_FORECASTS
            {
                pending.push(PendingCandidate {
                    juid: meta.juid.clone(),
                    seq: meta.seq,
                    tt_epoch: 0,
                    tidx: meta.tidx,
                    pos: meta.pos,
                    gtfs_trip_id: meta.gtfs_trip_id,
                    gtfs_feed_id: meta.gtfs_feed_id,
                    service_date: meta.service_date,
                    feed_id: meta.feed_id,
                    sched_arr_sec: meta.sched_arr_sec,
                    forecast_ts: now,
                    expected_delay_min: expected_raw,
                    p_cancel: p_cancel_raw,
                    p_gt5,
                    p_gt15,
                    p90: p90_raw,
                    obs_upstream_weight: meta.obs_upstream_weight,
                });
            }

            source.insert(meta.juid, meta.seq, fc);
        }
    }

    let Some(source) = source_opt else {
        return Ok(None);
    };
    let imputation_ratio = if total_num_cells > 0 {
        1.0 - (total_present_cells as f64 / total_num_cells as f64)
    } else {
        1.0
    };
    let owner_unk_ratio = if total_owner > 0 {
        total_owner_unk as f64 / total_owner as f64
    } else {
        1.0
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
            imputation_ratio,
            owner_unk_ratio,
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
                agency_name: Some("DB Fernverkehr AG".into()),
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
                agency_name: Some("DB Fernverkehr AG".into()),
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
                ..TripRt::NO_DATA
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
                ..TripRt::NO_DATA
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
    fn near_window_includes_downstream_stops_and_far_tier_only_takes_untouched_trips() {
        let now = 1_797_940_000i64;
        let now_e = EpochSec::new(now);
        let (tt, overlay) = build_window_test_timetable(now);
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let idx = |id: &str| tt.trip_idx(&TripId::new(id).unwrap(), d).unwrap();

        // Near window with a 60 s lookahead: PARTIAL has stops at -3000,-2400,-1200 (< -1800
        // cut) and +600 (beyond the window end). The first in-window stop is seq 3; the stop
        // past the window end must still be included (no partial forecast for a leg that
        // alights after the window).
        let (near, _) = collect_candidate_trips(&tt, &overlay, InferWindow::near(now_e, 60), 48);
        let partial = near
            .iter()
            .find(|c| c.tidx == idx("PARTIAL"))
            .expect("PARTIAL in near window");
        assert_eq!(partial.stop_positions, vec![2, 3]);
        // Trips entirely outside the window stay out.
        assert!(near.iter().all(|c| c.tidx != idx("PAST")));
        assert!(near.iter().all(|c| c.tidx != idx("FUTURE")));

        // Far tier (near = 4 h, far = 36 h): FUTURE departs at +5 h and never touches the near
        // window; MEGA/PARTIAL/DELAYED/ONTIME touch it and belong to the near tier.
        let (far, used_fallback) = collect_candidate_trips(
            &tt,
            &overlay,
            InferWindow::far(now_e, LIVE_WINDOW_LOOKAHEAD_SEC, 36 * 3600),
            48,
        );
        assert!(!used_fallback);
        assert_eq!(far.len(), 1);
        assert_eq!(far[0].tidx, idx("FUTURE"));
        assert_eq!(far[0].stop_positions, vec![0, 1]);

        // An empty far window must not trigger the "scan everything" fallback.
        let (none, used_fallback) = collect_candidate_trips(
            &tt,
            &overlay,
            InferWindow::far(
                now_e,
                LIVE_WINDOW_LOOKAHEAD_SEC,
                LIVE_WINDOW_LOOKAHEAD_SEC + 60,
            ),
            48,
        );
        assert!(none.is_empty());
        assert!(!used_fallback);
    }

    #[test]
    fn forecast_retention_absorb_republishes_far_entries_until_fresh_overrides() {
        let mk_fc = |expected: f64| {
            StopEventForecast::from_factor_vec_with_stats(
                0.0,
                0.0,
                0.0,
                expected,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                [0.0; NUM_DELAY_BINS],
                None,
                FactorVec([0.0; FactorVec::DIM]),
            )
        };
        let meta = |t: i64| ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(t)),
            bundle_sha256: None,
            copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
        };
        let far_uid = JourneyUidV2::parse("jv2_00000000000000aa").unwrap();
        let near_uid = JourneyUidV2::parse("jv2_00000000000000bb").unwrap();
        let t0 = EpochSec::new(1_800_000_000);

        let mut far_pass = InMemoryForecastSource::new(meta(t0.get()));
        far_pass.insert(far_uid.clone(), 3, mk_fc(1.0));
        far_pass.insert(near_uid.clone(), 1, mk_fc(2.0));
        let mut retention = ForecastRetention::default();
        assert_eq!(retention.absorb(&far_pass, t0), 2);

        // A later near pass supersedes `near_uid`; `far_uid` is republished from retention.
        let t1 = EpochSec::new(t0.get() + 95);
        let mut near_pass = InMemoryForecastSource::new(meta(t1.get()));
        near_pass.insert(near_uid.clone(), 1, mk_fc(9.0));
        retention.merge_into(&mut near_pass, t1);
        assert!(near_pass.event_forecast(&far_uid, 3).is_some());
        let fresh = near_pass.event_forecast(&near_uid, 1).unwrap();
        assert!((fresh.expected_delay_min - 9.0).abs() < 1e-6);

        // Past the TTL the retained entries vanish.
        let t2 = EpochSec::new(t0.get() + FORECAST_HISTORY_TTL_SEC + 10_000);
        let mut late = InMemoryForecastSource::new(meta(t2.get()));
        retention.merge_into(&mut late, t2);
        assert!(late.event_forecast(&far_uid, 3).is_none());
    }

    #[test]
    fn capped_batches_drop_latest_departing_trips_first_not_regional_ones() {
        let now = 1_797_940_000i64;
        let now_e = EpochSec::new(now);
        let (tt, overlay) = build_window_test_timetable(now);
        let spec = tiny_spec();
        // Window wide enough to include FUTURE (+5 h); cap = one batch that only fits trips up
        // to 4 nodes. FUTURE (2 nodes, bucket 5, long-distance) must come after every trip in
        // bucket 0 even though long-distance used to win unconditionally.
        let batches = build_input_batches_tiered(
            &tt,
            &overlay,
            &spec,
            None,
            now_e,
            InferWindow::near(now_e, 7 * 3600),
            48,
            6,
            1,
            None,
            None,
            None,
        );
        assert_eq!(batches.len(), 1);
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let future = compute_trip_juid(
            &tt,
            tt.trip_idx(&TripId::new("FUTURE").unwrap(), d).unwrap(),
        )
        .unwrap();
        assert!(
            batches[0].node_meta.iter().all(|m| m.juid != future),
            "the latest-departing trip is dropped first under a batch cap"
        );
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
                agency_name: Some("DB Fernverkehr AG".into()),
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
                ..TripRt::NO_DATA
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

        // Extreme outliers clamp to [-20.0, 20.0], and degenerate std (< 1e-3, including 0.0)
        // standardizes cleanly to 0.0 instead of slamming to ±20.0σ.
        let clip_json = r#"{"scaler":{"num_cols":["a","b"],"mask_cols":["a"],"mean":[0,0],"std":[0.0005,1.0]}}"#;
        let clip_sc = EmbeddedScaler::from_manifest_json(clip_json.as_bytes(), &tiny_spec())
            .unwrap()
            .unwrap();
        assert_eq!(clip_sc.standardize(0, 1000.0), 0.0);
        assert_eq!(clip_sc.standardize(1, 1000.0), 20.0);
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
                agency_name: None,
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
                agency_name: None,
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
                ..TripRt::NO_DATA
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
                ..TripRt::NO_DATA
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

        let mk_cand = |juid: JourneyUidV2,
                       tidx: TripIdx,
                       sched_arr_sec: i64,
                       expected_delay_min: f64,
                       obs_upstream_weight: f32| PendingCandidate {
            juid,
            seq: 1,
            tt_epoch: 1,
            tidx,
            pos: 0,
            gtfs_trip_id: format!("T{}", tidx.0),
            gtfs_feed_id: String::new(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 22).unwrap(),
            feed_id: 0,
            sched_arr_sec,
            forecast_ts,
            expected_delay_min,
            p_cancel: 0.1,
            p_gt5: 0.2,
            p_gt15: 0.05,
            p90: 6.0,
            obs_upstream_weight,
        };

        tracker.record_forecasts(
            1,
            vec![
                mk_cand(j_ok, TripIdx(0), sched_arr_ok, 1.5, 2.0),
                mk_cand(j_short, TripIdx(1), sched_arr_short, 0.0, 0.0),
                mk_cand(j_can, TripIdx(2), sched_arr_can, 0.0, 0.0),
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
                ..TripRt::NO_DATA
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
                ..TripRt::NO_DATA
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
            vec![mk_cand(j_lag, TripIdx(3), hr * 3600 + 3550, 0.0, 0.0)],
        );
        overlay.trips.insert(
            TripIdx(3),
            TripRt {
                state: RealtimeState::Scheduled,
                trip_delay_sec: Some(0),
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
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

        // Verify skipped stop emitted a positive cancel record (is_canceled_ris == 1.0) into cancel WAL!
        let cancel_recs = wal.replay_cancel_causal(&closed_late);
        assert!(
            cancel_recs
                .iter()
                .any(|(_, r)| (r.is_canceled_ris - 1.0).abs() < 1e-6),
            "expected is_canceled_ris == 1.0 record for SKIPPED stop"
        );
        // Verify rolling 24h LiveScoreWindow includes both delay and cancel outcomes.
        let summary = tracker.score_summary(closed_late.now_epoch_sec().get());
        assert_eq!(summary.n, 3);
        assert_eq!(summary.n_delay, 2);
        assert_eq!(summary.n_cancel, 1);
        assert!(summary.mae_min.is_some());
        assert!(summary.brier_gt15.is_some());
        assert!(summary.cancel_brier.is_some());
        assert!(summary.q90_coverage.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_lightgbm_prior_bundles_on_startup_and_reload() {
        let mut spec = tiny_spec();
        spec.use_prior = false;
        assert!(validate_no_prior_required(br#"{"prior_mode":"none"}"#, &spec).is_ok());
        assert!(validate_no_prior_required(br#"{}"#, &spec).is_ok());

        let err_mode =
            validate_no_prior_required(br#"{"prior_mode":"lgbm_v5"}"#, &spec).unwrap_err();
        assert!(err_mode.contains("LightGBM prior"), "got: {err_mode}");
        assert!(err_mode.contains("prior_mode=\"none\""), "got: {err_mode}");

        spec.use_prior = true;
        spec.prior_in_dim = 30;
        let err_flag = validate_no_prior_required(br#"{"prior_mode":"none"}"#, &spec).unwrap_err();
        assert!(err_flag.contains("prior_in_dim=30"), "got: {err_flag}");
        assert!(err_flag.contains("s2_l4_can_only.rtrm"), "got: {err_flag}");
    }

    #[test]
    fn apply_recalibration_preserves_monotonicity_and_bounds() {
        let mut raw_pmf = [0.0f32; NUM_DELAY_BINS];
        raw_pmf[0] = 0.70;
        raw_pmf[2] = 0.15;
        raw_pmf[5] = 0.10;
        raw_pmf[8] = 0.05;

        let neg = apply_recalibration(3.0, 2.0, 5.0, 8.0, 11.0, 14.0, 0.05, &raw_pmf, -10.0, 2.0);
        assert_eq!(neg.expected, 0.0);
        assert!(
            0.0 <= neg.p50
                && neg.p50 <= neg.p80
                && neg.p80 <= neg.p90
                && neg.p90 <= neg.p95
                && neg.p95 <= neg.cvar90
        );
        assert!(neg.p_cancel > 0.05 && neg.p_cancel < 1.0 && neg.p_cancel.is_finite());
        assert!((neg.pmf15.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() < 1e-5);
        // Bin 8 ([15, 20], mass 0.05) shifted by -10m lands in [5, 10], so p_gt5==0.05, p_gt15==0.0.
        assert!((neg.p_gt5 - 0.05).abs() < 1e-5);
        assert!(neg.p_gt15 < 1e-6 && neg.p_gt15 <= neg.p_gt5);

        let pos = apply_recalibration(
            1.0,
            2.0,
            1.0,
            5.0,
            4.0,
            6.0,
            f64::NAN,
            &raw_pmf,
            1.5,
            f64::INFINITY,
        );
        assert!((pos.expected - 2.5).abs() < 1e-12);
        assert!(
            0.0 <= pos.p50
                && pos.p50 <= pos.p80
                && pos.p80 <= pos.p90
                && pos.p90 <= pos.p95
                && pos.p95 <= pos.cvar90
        );
        assert!(pos.p_cancel.is_finite() && (0.0..1.0).contains(&pos.p_cancel));
        assert!((pos.pmf15.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() < 1e-5);
        let (raw_gt5, raw_gt15) = tail_probs_from_pmf15(&raw_pmf);
        assert!(pos.p_gt5 > raw_gt5 && pos.p_gt15 >= raw_gt15 && pos.p_gt15 <= pos.p_gt5);
    }

    #[test]
    fn shift_pmf15_shifts_mass_preserves_normalization_and_handles_extremes() {
        let mut raw = [0.0f32; NUM_DELAY_BINS];
        raw[0] = 0.80; // point mass at 0.0m
        raw[1] = 0.10; // [0.5, 1.5]
        raw[5] = 0.06; // [5.0, 7.0]
        raw[8] = 0.04; // [15.0, 20.0]

        // Zero offset is identity.
        let id = shift_pmf15(&raw, 0.0);
        for (a, b) in id.iter().zip(raw.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // +2.0m moves hurdle spike (0.80) into bin 2 ([1.5, 2.5]) and raises mean by ~2m.
        let plus2 = shift_pmf15(&raw, 2.0);
        assert!((plus2.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() < 1e-5);
        assert!((plus2[2] - 0.80).abs() < 1e-5);
        let dm = pmf15_mean(&plus2) - pmf15_mean(&raw);
        assert!((dm - 2.0).abs() < 0.25, "expected ~+2.0m shift, got {dm}");
        // Bins 0 (0.80 -> 2.0) and 1 (0.10 -> [2.5, 3.5]) remain <= 5m;
        // bin 5 (0.06 -> [7, 9]) and bin 8 (0.04 -> [17, 22]) give p_gt5 == 0.10, p_gt15 == 0.04.
        let (gt5, gt15) = tail_probs_from_pmf15(&plus2);
        assert!((gt5 - 0.10).abs() < 1e-5 && (gt15 - 0.04).abs() < 1e-5 && gt15 <= gt5);

        // +6.0m shifts hurdle spike above 5m so P(>5m) == 1.0 while bin 5 stays <= 15m (P(>15m) == 0.04).
        let plus6 = shift_pmf15(&raw, 6.0);
        let (gt5_6, gt15_6) = tail_probs_from_pmf15(&plus6);
        assert!((gt5_6 - 1.0).abs() < 1e-5 && (gt15_6 - 0.04).abs() < 1e-5 && gt15_6 <= gt5_6);

        // +10.0m shifts bin 5 ([5, 7], 0.06) to [15, 17], raising P(>15m) to 0.10.
        let plus10 = shift_pmf15(&raw, 10.0);
        let (gt5_10, gt15_10) = tail_probs_from_pmf15(&plus10);
        assert!((gt5_10 - 1.0).abs() < 1e-5 && (gt15_10 - 0.10).abs() < 1e-5);

        // Extreme positive / negative shifts clamp to top / bottom bins.
        let hi = shift_pmf15(&raw, 250.0);
        assert!((hi[NUM_DELAY_BINS - 1] - 1.0).abs() < 1e-6);
        let lo = shift_pmf15(&raw, -250.0);
        assert!((lo[0] - 1.0).abs() < 1e-6);

        // NaN offset and corrupted negative/NaN bins sanitize safely.
        let mut dirty = raw;
        dirty[3] = f32::NAN;
        dirty[4] = -0.5;
        let clean = shift_pmf15(&dirty, f64::NAN);
        assert!(clean.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((clean.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn horizon_features_clamp_to_trained_domain_and_preserve_raw_horizon() {
        let now = 1_797_940_000i64;
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "cd".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("HS1").unwrap(),
                name: "Origin".into(),
                lat: 52.525,
                lon: 13.369,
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
                id: StopId::new("HS2").unwrap(),
                name: "Dest".into(),
                lat: 50.107,
                lon: 8.663,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("r1").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB Fernverkehr".into()),
                operator_uid: None,
                short_name: "ICE 100".into(),
                long_name: "ICE 100".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("tomorrow-ice").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "ICE 100".into(),
            headsign: "Dest".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 900 * 60),
                        dep: SchedEpoch::from_utc(now + 902 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 1200 * 60),
                        dep: SchedEpoch::from_utc(now + 1205 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let overlay = RtOverlay::empty();

        let mut spec = tiny_spec();
        spec.n_num_features = 6;
        spec.n_mask_features = 1;
        let json = r#"{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{"num_cols":["h_arr_min","log1p_h_arr_min","h_arr_log1p","sqrt_h_arr_min","h_arr_clamped_210","h_over_210"],"mask_cols":["h_arr_min"],"mean":[60.0,3.5,3.5,7.0,60.0,0.0],"std":[50.0,1.0,1.0,3.0,50.0,0.0],"impute_vals":[0.0,0.0,0.0,0.0,0.0,0.0],"x_mask_missing_is_one":false}}"#;
        let scaler = EmbeddedScaler::from_manifest_json(json.as_bytes(), &spec)
            .unwrap()
            .unwrap();

        let batches = build_input_batches_tiered(
            &tt,
            &overlay,
            &spec,
            Some(&scaler),
            EpochSec::new(now),
            InferWindow::far(EpochSec::new(now), 6 * 3600, 36 * 3600),
            48,
            1000,
            1,
            None,
            None,
            None,
        );
        assert_eq!(batches.len(), 1);
        let owned = &batches[0];
        let expected_h = (210.0f32 - 60.0) / 50.0;
        let expected_log = (210.0f32.ln_1p() - 3.5) / 1.0;
        let expected_sqrt = (210.0f32.sqrt() - 7.0) / 3.0;
        // Both far stops (900m and 1200m) must clamp cleanly to 210m with h_over_210 == 0.0.
        for node in 0..2 {
            let base = node * 6;
            assert!((owned.x_num[base] - expected_h).abs() < 1e-5);
            assert!((owned.x_num[base + 1] - expected_log).abs() < 1e-5);
            assert!((owned.x_num[base + 2] - expected_log).abs() < 1e-5);
            assert!((owned.x_num[base + 3] - expected_sqrt).abs() < 1e-5);
            assert!((owned.x_num[base + 4] - expected_h).abs() < 1e-5);
            assert_eq!(owned.x_num[base + 5], 0.0);
        }
        assert!((owned.node_meta[0].h_arr_min_raw - 900.0).abs() < 1e-6);
        assert!((owned.node_meta[1].h_arr_min_raw - 1200.0).abs() < 1e-6);
        assert!(!owned.node_meta[0].has_ris_snapshot);
        assert!(!owned.node_meta[0].has_obs_upstream);
        assert!(owned.node_meta[0].is_long_distance);
    }

    #[test]
    fn unanchored_prior_guard_lifts_collapse_without_touching_live_legs() {
        // Verify empirical FV and RV prior PMFs match eval_audit.sqlite anchors.
        let (fv_gt5, fv_gt15) = tail_probs_from_pmf15(&FV_UNANCHORED_PMF15);
        assert!(
            (FV_UNANCHORED_PMF15
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                - 1.0)
                .abs()
                < 1e-5
        );
        assert!((fv_gt5 - 0.31).abs() < 1e-4);
        assert!((fv_gt15 - 0.16).abs() < 1e-4);
        let fv_mean = pmf15_mean(&FV_UNANCHORED_PMF15);
        assert!((fv_mean - 6.98).abs() < 0.15, "FV mean={fv_mean}");

        let (rv_gt5, rv_gt15) = tail_probs_from_pmf15(&RV_UNANCHORED_PMF15);
        assert!(
            (RV_UNANCHORED_PMF15
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                - 1.0)
                .abs()
                < 1e-5
        );
        assert!((rv_gt5 - 0.094).abs() < 1e-4);
        assert!((rv_gt15 - 0.018).abs() < 1e-4);
        let rv_mean = pmf15_mean(&RV_UNANCHORED_PMF15);
        assert!((rv_mean - 1.86).abs() < 0.15, "RV mean={rv_mean}");

        // Optimistic collapsed ICE prediction (exp=1.0m, P(>15)=0.3%)
        let mut collapsed_pmf = [0.0f32; NUM_DELAY_BINS];
        collapsed_pmf[0] = 0.72;
        collapsed_pmf[1] = 0.18;
        collapsed_pmf[2] = 0.06;
        collapsed_pmf[5] = 0.037;
        collapsed_pmf[8] = 0.003;
        let collapsed = RecalibratedForecast {
            expected: 1.0,
            p50: 0.0,
            p80: 1.5,
            p90: 2.5,
            p95: 4.5,
            cvar90: 5.5,
            p_cancel: 0.02,
            pmf15: collapsed_pmf,
            p_gt5: 0.04,
            p_gt15: 0.003,
        };

        // 1. Unanchored FV at h=600m lifts to FV empirical prior.
        let fv_guarded = apply_unanchored_prior_guard(collapsed, false, false, false, true, 600.0);
        assert!((fv_guarded.expected - fv_mean).abs() < 0.05);
        assert!((fv_guarded.p_gt5 - fv_gt5).abs() < 1e-4);
        assert!((fv_guarded.p_gt15 - fv_gt15).abs() < 1e-4);
        assert!(fv_guarded.p50 <= fv_guarded.p80 && fv_guarded.p80 <= fv_guarded.p90);
        assert!(fv_guarded.p90 <= fv_guarded.p95 && fv_guarded.p95 <= fv_guarded.cvar90);

        // 2. Unanchored RV at h=600m lifts to RV empirical prior (much lower than FV).
        let rv_guarded = apply_unanchored_prior_guard(collapsed, false, false, false, false, 600.0);
        assert!((rv_guarded.expected - rv_mean).abs() < 0.05);
        assert!((rv_guarded.p_gt15 - rv_gt15).abs() < 1e-4);

        // 3. Horizon ramp: h=15m untouched, h=75m is 50% blend.
        let near_unanch = apply_unanchored_prior_guard(collapsed, false, false, false, true, 15.0);
        assert_eq!(near_unanch, collapsed);
        let mid_unanch = apply_unanchored_prior_guard(collapsed, false, false, false, true, 75.0);
        assert!(mid_unanch.expected > 3.0 && mid_unanch.expected < fv_mean);
        assert!(mid_unanch.p_gt15 > 0.05 && mid_unanch.p_gt15 < fv_gt15);

        // 4. High-delay unanchored prediction is NOT dragged down.
        let mut high_pmf = [0.0f32; NUM_DELAY_BINS];
        high_pmf[9] = 0.6;
        high_pmf[10] = 0.4;
        let high = RecalibratedForecast {
            expected: 30.0,
            p50: 28.0,
            p80: 36.0,
            p90: 41.0,
            p95: 43.0,
            cvar90: 44.0,
            p_cancel: 0.05,
            pmf15: high_pmf,
            p_gt5: 1.0,
            p_gt15: 1.0,
        };
        assert_eq!(
            apply_unanchored_prior_guard(high, false, false, false, true, 600.0),
            high
        );

        // 5. High-mean / tight-spread and low-mean / heavy-tail unanchored predictions
        //    must NOT be replaced or dragged down by the prior.
        let mut tight_high_pmf = [0.0f32; NUM_DELAY_BINS];
        tight_high_pmf[6] = 0.95; // [7, 10]
        tight_high_pmf[8] = 0.05; // [15, 20]
        let tight_high = RecalibratedForecast {
            expected: 10.0,
            p50: 8.5,
            p80: 9.5,
            p90: 9.8,
            p95: 15.0,
            cvar90: 17.5,
            p_cancel: 0.02,
            pmf15: tight_high_pmf,
            p_gt5: 1.0,
            p_gt15: 0.05,
        };
        assert_eq!(
            apply_unanchored_prior_guard(tight_high, false, false, false, true, 600.0),
            tight_high
        );

        let mut heavy_tail_pmf = [0.0f32; NUM_DELAY_BINS];
        heavy_tail_pmf[0] = 0.82;
        heavy_tail_pmf[8] = 0.18; // P(>15m)=0.18 > FV prior 0.16, mean ~3.15 < 6.98
        let heavy_tail = RecalibratedForecast {
            expected: 3.15,
            p50: 0.0,
            p80: 0.0,
            p90: 17.2,
            p95: 18.6,
            cvar90: 18.9,
            p_cancel: 0.02,
            pmf15: heavy_tail_pmf,
            p_gt5: 0.18,
            p_gt15: 0.18,
        };
        assert_eq!(
            apply_unanchored_prior_guard(heavy_tail, false, false, false, true, 600.0),
            heavy_tail
        );

        // 6. Live RT snapshot, upstream-observed, and canceled legs are 100% untouched.
        assert_eq!(
            apply_unanchored_prior_guard(collapsed, true, false, false, true, 600.0),
            collapsed
        );
        assert_eq!(
            apply_unanchored_prior_guard(collapsed, false, true, false, true, 600.0),
            collapsed
        );
        assert_eq!(
            apply_unanchored_prior_guard(collapsed, false, false, true, true, 600.0),
            collapsed
        );
    }

    #[test]
    fn settlement_tracker_preserves_pending_across_timetable_reload() {
        let dir = temp_dir("settle-reload");
        let (mut wal, _) = HourlyWal::open(&dir, 48).unwrap();
        let mut tracker = SettlementTracker::default();
        let (tt, _ov) = build_window_test_timetable(1_797_940_000);
        let hr = 500_000i64;
        let forecast_ts = EpochSec::new(hr * 3600 + 600);
        let j = JourneyUidV2::parse("jv2_00000000000000aa").unwrap();
        let sample_trip = tt.trip(TripIdx(0)).unwrap();
        let sample_seq = tt.stop_times_of_trip(TripIdx(0))[0].seq;

        tracker.record_forecasts(
            1,
            vec![PendingCandidate {
                juid: j,
                seq: sample_seq,
                tt_epoch: 1,
                tidx: TripIdx(99), // stale index from old epoch
                pos: 99,
                gtfs_trip_id: sample_trip.gtfs_id.as_str().to_string(),
                gtfs_feed_id: tt.feed(sample_trip.feed).unwrap().id.as_str().to_string(),
                service_date: sample_trip.service_date,
                feed_id: 0,
                sched_arr_sec: hr * 3600 + 2400,
                forecast_ts,
                expected_delay_min: 1.0,
                p_cancel: 0.02,
                p_gt5: 0.1,
                p_gt15: 0.02,
                p90: 5.0,
                obs_upstream_weight: 1.0,
            }],
        );
        // Epoch bumped from 1 -> 2: pending MUST NOT be cleared and MUST remap to TripIdx(0)!
        let mut overlay = RtOverlay::empty();
        overlay.trips.insert(
            TripIdx(0),
            TripRt {
                state: RealtimeState::Delayed(180),
                trip_delay_sec: Some(180),
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let clock = FixedClock((hr + 1) * 3600 + 300);
        let (emitted_d, emitted_c, off) =
            tracker.settle_due_with_tt(2, Some(&tt), &overlay, Some(&mut wal), &clock);
        assert_eq!(emitted_d, 1);
        assert_eq!(emitted_c, 1);
        assert!(off.unwrap() > 0);
        assert_eq!(tracker.pending.len(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn settlement_tracker_reload_remap_matches_gtfs_feed_id() {
        let dir = temp_dir("settle-reload-feed");
        let (mut wal, _) = HourlyWal::open(&dir, 48).unwrap();
        let mut tracker = SettlementTracker::default();
        let (tt, _ov) = build_window_test_timetable(1_797_940_000);
        let hr = 500_000i64;
        let forecast_ts = EpochSec::new(hr * 3600 + 600);
        let sample_trip = tt.trip(TripIdx(0)).unwrap();
        let sample_seq = tt.stop_times_of_trip(TripIdx(0))[0].seq;
        let j = JourneyUidV2::parse("jv2_00000000000000bb").unwrap();

        tracker.record_forecasts(
            1,
            vec![PendingCandidate {
                juid: j,
                seq: sample_seq,
                tt_epoch: 1,
                tidx: TripIdx(99),
                pos: 99,
                gtfs_trip_id: sample_trip.gtfs_id.as_str().to_string(),
                gtfs_feed_id: "other_feed".to_string(),
                service_date: sample_trip.service_date,
                feed_id: 0,
                sched_arr_sec: hr * 3600 + 2400,
                forecast_ts,
                expected_delay_min: 1.0,
                p_cancel: 0.02,
                p_gt5: 0.1,
                p_gt15: 0.02,
                p90: 5.0,
                obs_upstream_weight: 1.0,
            }],
        );
        let mut overlay = RtOverlay::empty();
        overlay.trips.insert(
            TripIdx(0),
            TripRt {
                state: RealtimeState::Delayed(180),
                trip_delay_sec: Some(180),
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let clock = FixedClock((hr + 1) * 3600 + 300);
        let (emitted_d, emitted_c, _off) =
            tracker.settle_due_with_tt(2, Some(&tt), &overlay, Some(&mut wal), &clock);
        assert_eq!(emitted_d, 0);
        assert_eq!(emitted_c, 0);
        assert_eq!(tracker.pending.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_features_calendar_owner_rt_history_topology_and_network_stats() {
        let now = 1_797_940_000i64; // 2026-12-22 CET
        let (tt, mut overlay) = build_window_test_timetable(now);
        // Add delayed & updated RT observation on trip 0.
        let mut t0_rt = TripRt {
            state: RealtimeState::Delayed(600),
            trip_delay_sec: Some(600),
            stop_events: Vec::new(),
            update_ts: Some(EpochSec::new(now - 120)),
            track_overrides: vec![(0, "5 A".to_string())],
            ..TripRt::NO_DATA
        };
        overlay.trips.insert(TripIdx(0), t0_rt.clone());

        // Consecutive RT poll updates d_ris_vel_per_h and d_ris_update_count.
        let mut rt_hist = RtHistoryState::default();
        rt_hist.update(1, &tt, &overlay, EpochSec::new(now - 600));
        t0_rt.trip_delay_sec = Some(900);
        t0_rt.update_ts = Some(EpochSec::new(now - 60));
        overlay.trips.insert(TripIdx(0), t0_rt);
        rt_hist.update(1, &tt, &overlay, EpochSec::new(now));
        let seq0 = tt.stop_times_of_trip(TripIdx(0))[0].seq;
        let obs = rt_hist.obs_for(TripIdx(0), seq0).expect("rt history obs");
        assert_eq!(obs.update_count, 2);
        assert!(obs.vel_per_h.is_some());
        assert!((obs.vel_per_h.unwrap() - 30.0).abs() < 5.0);

        // Hub topology cache computed once per epoch.
        let topo = HubTopologyCache::build(1, &tt);
        let c0 = tt.cluster_of(tt.stops_of_trip(TripIdx(0))[0]).unwrap();
        assert!(topo.get(c0).is_some());

        // Holiday calendar loader (using synthetic bridge day & ferien majority share).
        let cal = HolidayCalendar::from_json_str(
            r#"{
                "version": "test",
                "state_pop_share": {"DE-NW": 0.6, "DE-BY": 0.4},
                "national_holidays": [],
                "state_holidays": {},
                "bridge_days": ["2026-12-22"],
                "ferien_ranges": {"DE-NW": [["2026-12-20", "2026-12-30"]]}
            }"#,
        )
        .unwrap();

        let num_cols = vec![
            "d_ris",
            "ris_age_min",
            "d_ris_vel_per_h",
            "d_ris_update_count",
            "platform_delta_tracks",
            "rem_dwell_slack_ahead_min",
            "is_overdue_ghost",
            "overdue_ghost_min",
            "is_public_holiday",
            "is_bridge_day",
            "is_ferien_local",
            "ferien_pop_share",
            "hub_in_deg",
            "hub_out_deg",
            "hub_has_sbahn_and_fv",
            "hub_late_180m",
            "hub_p90_delay_60m",
            "owner_cancel_rate_3h",
            "same_corridor_fv_disrupted",
            "wx_temp_c",
        ];
        let mut spec = tiny_spec();
        spec.n_num_features = num_cols.len();
        spec.n_mask_features = 2;
        spec.n_owner_vocab = 4;
        let mean_json = vec!["0.0"; num_cols.len()].join(",");
        let std_json = vec!["1.0"; num_cols.len()].join(",");
        let cols_json = num_cols
            .iter()
            .map(|c| format!("\"{c}\""))
            .collect::<Vec<_>>()
            .join(",");
        let manifest = format!(
            r#"{{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{{"num_cols":[{cols_json}],"mask_cols":["wx_temp_c","d_ris"],"mean":[{mean_json}],"std":[{std_json}],"owner_vocab":["__UNK__","80","85"],"x_mask_missing_is_one":false}}}}"#
        );
        let scaler = EmbeddedScaler::from_manifest_json(manifest.as_bytes(), &spec)
            .unwrap()
            .unwrap();

        let batches = build_input_batches_with_context(
            &tt,
            &overlay,
            &spec,
            Some(&scaler),
            EpochSec::new(now),
            DEFAULT_LIVE_WINDOW_LOOKAHEAD_SEC,
            DEFAULT_LIVE_MAX_STOPS_PER_TRIP,
            MAX_BATCH_NODES,
            1,
            Some(&cal),
            Some(&topo),
            Some(&rt_hist),
        );
        assert_eq!(batches.len(), 1);
        let b = &batches[0];
        // owner_vocab maps "DB Fernverkehr AG" via alias "80" -> 1 (not __UNK__ = 0)!
        assert_eq!(b.x_cat[1], 1);
        assert_eq!(b.owner_unk_count, 0);
        // Offline wx_temp_c remains masked while live features populate.
        assert!(b.present_num_cells > 0 && b.present_num_cells < b.total_num_cells);
        let idx_of = |name: &str| *scaler.num_col_idx.get(name).unwrap();
        let bridge_idx = idx_of("is_bridge_day");
        let ferien_idx = idx_of("is_ferien_local");
        let plat_idx = idx_of("platform_delta_tracks");
        let age_idx = idx_of("ris_age_min");
        let upd_idx = idx_of("d_ris_update_count");
        let wx_idx = idx_of("wx_temp_c");
        // Verify node 0 populated calendar & RT history features.
        assert!(b.x_num[bridge_idx] == 1.0 || b.x_num[ferien_idx] == 1.0);
        assert_eq!(b.x_num[wx_idx], 0.0); // masked offline feature
        assert!(b.x_num[age_idx] >= 0.0);
        assert!(b.x_num[upd_idx] >= 0.0);
        assert!(b.x_num[plat_idx].is_finite());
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

    #[test]
    fn resolve_owner_idx_uses_agency_name_prefix_and_aliases_never_agency_id() {
        let mut spec = tiny_spec();
        spec.n_num_features = 1;
        spec.n_mask_features = 0;
        let vocab = [
            "__UNK__", "800318", "NBRB61", "08", "0S", "80", "81", "84", "85", "86", "87", "51",
            "54", "FLX10", "TRI", "10", "5",
        ];
        spec.n_owner_vocab = vocab.len();
        let vocab_json = vocab
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(",");
        let manifest = format!(
            r#"{{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{{"num_cols":["d_ris"],"mask_cols":[],"mean":[0.0],"std":[1.0],"owner_vocab":[{vocab_json}],"x_mask_missing_is_one":false}}}}"#
        );
        let sc = EmbeddedScaler::from_manifest_json(manifest.as_bytes(), &spec)
            .unwrap()
            .unwrap();
        let idx_of = |tok: &str| vocab.iter().position(|&v| v == tok).unwrap() as i64;

        // Leading operator token from agency_name (RV operators).
        assert_eq!(
            sc.resolve_owner_idx(Some("800318 DB Regio AG NRW"), "RE", vocab.len()),
            (idx_of("800318"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(
                Some("NBRB61 NEB Niederbarnimer Eisenbahn"),
                "RB",
                vocab.len()
            ),
            (idx_of("NBRB61"), false)
        );
        // Verified rv_free S-Bahn Berlin / Hamburg aliases (8.65% / 2.80% of rv_free).
        assert_eq!(
            sc.resolve_owner_idx(Some("S Bahn Berlin GmbH"), "S", vocab.len()),
            (idx_of("08"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("S-Bahn Berlin"), "S", vocab.len()),
            (idx_of("08"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("S-Bahn Hamburg"), "S", vocab.len()),
            (idx_of("0S"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("S Bahn Hamburg GmbH"), "S", vocab.len()),
            (idx_of("0S"), false)
        );
        // Major carriers without leading code prefix (FV operators).
        assert_eq!(
            sc.resolve_owner_idx(Some("DB Fernverkehr AG"), "ICE", vocab.len()),
            (idx_of("80"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("Flixtrain"), "FLX", vocab.len()),
            (idx_of("FLX10"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("ÖBB"), "RJ", vocab.len()),
            (idx_of("81"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("SNCF"), "TGV", vocab.len()),
            (idx_of("87"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("SBB"), "EC", vocab.len()),
            (idx_of("85"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("PKP Intercity"), "EC", vocab.len()),
            (idx_of("51"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("Nederlandse Spoorwegen"), "IC", vocab.len()),
            (idx_of("84"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("Ceske Drahy"), "EC", vocab.len()),
            (idx_of("54"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("Dänische Staatsbahnen"), "EC", vocab.len()),
            (idx_of("86"), false)
        );
        assert_eq!(
            sc.resolve_owner_idx(Some("TRI Train Rental GmbH"), "RE", vocab.len()),
            (idx_of("TRI"), false)
        );
        // Unknown agency falls back to __UNK__ (does NOT collide with "10"/"5").
        assert_eq!(
            sc.resolve_owner_idx(Some("Some Local Rail GmbH"), "RB", vocab.len()),
            (0, true)
        );
        assert_eq!(sc.resolve_owner_idx(None, "RB", vocab.len()), (0, true));
        // Service class fallback for unprefixed ICE/IC.
        assert_eq!(
            sc.resolve_owner_idx(None, "ICE", vocab.len()),
            (idx_of("80"), false)
        );

        // Compatibility with future canonical carrier owner_vocab.
        let canon_vocab = [
            "__UNK__",
            "DB_FERN",
            "S_BAHN_BERLIN",
            "S_BAHN_HAMBURG",
            "FLIXTRAIN",
            "OEBB",
            "SBB",
            "SNCF",
            "NS",
            "DSB",
            "CD",
            "PKP",
            "ZSSK",
            "MAV",
            "TRENITALIA",
            "HZPP",
            "TRI",
        ];
        spec.n_owner_vocab = canon_vocab.len();
        let canon_json = canon_vocab
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(",");
        let canon_manifest = format!(
            r#"{{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{{"num_cols":["d_ris"],"mask_cols":[],"mean":[0.0],"std":[1.0],"owner_vocab":[{canon_json}],"x_mask_missing_is_one":false}}}}"#
        );
        let csc = EmbeddedScaler::from_manifest_json(canon_manifest.as_bytes(), &spec)
            .unwrap()
            .unwrap();
        let cidx = |tok: &str| canon_vocab.iter().position(|&v| v == tok).unwrap() as i64;
        assert_eq!(
            csc.resolve_owner_idx(Some("S Bahn Berlin GmbH"), "S", canon_vocab.len()),
            (cidx("S_BAHN_BERLIN"), false)
        );
        assert_eq!(
            csc.resolve_owner_idx(Some("S-Bahn Hamburg"), "S", canon_vocab.len()),
            (cidx("S_BAHN_HAMBURG"), false)
        );
        assert_eq!(
            csc.resolve_owner_idx(Some("DB Fernverkehr AG"), "ICE", canon_vocab.len()),
            (cidx("DB_FERN"), false)
        );
        assert_eq!(
            csc.resolve_owner_idx(Some("Ceske Drahy"), "EC", canon_vocab.len()),
            (cidx("CD"), false)
        );
        assert_eq!(
            csc.resolve_owner_idx(Some("Flixtrain"), "FLX", canon_vocab.len()),
            (cidx("FLIXTRAIN"), false)
        );
    }

    #[test]
    fn resolve_owner_idx_maps_full_canonical_70_delfi_agency_names() {
        let mut spec = tiny_spec();
        spec.n_num_features = 1;
        spec.n_mask_features = 0;
        let vocab70 = [
            "__UNK__",
            "DB_FERN",
            "DB_REGIO_SBAHN_STUTTGART",
            "DB_REGIO_BY",
            "DB_REGIO_NRW",
            "DB_REGIO_MITTE",
            "DB_REGIO_NORDOST",
            "DB_REGIO_SUEDOST",
            "DB_REGIO_BW",
            "DB_REGIO_NORD",
            "DB_REGIO_OTHER",
            "S_BAHN_BERLIN",
            "S_BAHN_HAMBURG",
            "S_BAHN_HANNOVER",
            "S_BAHN_MUENCHEN",
            "FLIXTRAIN",
            "OEBB",
            "SBB",
            "SNCF",
            "SNCB",
            "NS",
            "DSB",
            "CFL",
            "CD",
            "PKP",
            "ZSSK",
            "MAV",
            "TRENITALIA",
            "HZPP",
            "EUROSTAR",
            "WESTBAHN",
            "LEO_EXPRESS",
            "EUROPEAN_SLEEPER",
            "AVG",
            "HLB",
            "NX",
            "SWEG",
            "BRB",
            "VIAS",
            "NWB",
            "ODEG",
            "RRB",
            "AGILIS",
            "EUROBAHN",
            "VLEXX",
            "NORDBAHN",
            "AKN",
            "REGIOBAHN",
            "RURTALBAHN",
            "RHENUS_VENIRO",
            "METRONOM",
            "NEB",
            "ALEX_DLB",
            "ABELLIO",
            "CANTUS",
            "GO_AHEAD_ARVERIO",
            "START",
            "WFB",
            "MRB",
            "BOB_BRB",
            "HEG_HZL",
            "EVB",
            "HANS",
            "STB_EB",
            "BLB",
            "TRI",
            "ZVON",
            "RBO_SB",
            "VBK_SBAHN",
            "KVG_OTHER_REG",
        ];
        assert_eq!(vocab70.len(), 70);
        spec.n_owner_vocab = vocab70.len();
        let vocab_json = vocab70
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(",");
        let manifest = format!(
            r#"{{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{{"num_cols":["d_ris"],"mask_cols":[],"mean":[0.0],"std":[1.0],"owner_vocab":[{vocab_json}],"x_mask_missing_is_one":false}}}}"#
        );
        let sc = EmbeddedScaler::from_manifest_json(manifest.as_bytes(), &spec)
            .unwrap()
            .unwrap();
        let idx_of = |tok: &str| vocab70.iter().position(|&v| v == tok).unwrap() as i64;

        let cases: &[(&str, &str, &str)] = &[
            ("DB Fernverkehr AG", "ICE", "DB_FERN"),
            ("DB Fernverkehr (Codesharing)", "EC", "DB_FERN"),
            (
                "DB Regio AG S-Bahn Stuttgart",
                "S",
                "DB_REGIO_SBAHN_STUTTGART",
            ),
            ("DB Regio AG S-Bahn München", "S", "S_BAHN_MUENCHEN"),
            ("DB Regio AG S-Bahn Rhein-Main", "S", "DB_REGIO_OTHER"),
            ("DB Regio AG Bayern", "RE", "DB_REGIO_BY"),
            (
                "DB RegioNetz Verkehrs GmbH Südostbayernbahn",
                "RB",
                "DB_REGIO_BY",
            ),
            (
                "DB RegioNetz Verkehrs GmbH Westfrankenbahn",
                "RE",
                "DB_REGIO_BY",
            ),
            ("DB Regio AG NRW", "RE", "DB_REGIO_NRW"),
            ("DB Regio AG Mitte", "RE", "DB_REGIO_MITTE"),
            ("DB Regio AG Mitte Region Hessen", "RE", "DB_REGIO_MITTE"),
            (
                "DB RegioNetz Verkehrs GmbH Kurhessenbahn",
                "RB",
                "DB_REGIO_MITTE",
            ),
            ("SÜWEX", "RE", "DB_REGIO_MITTE"),
            ("DB Regio AG Nordost", "RE", "DB_REGIO_NORDOST"),
            ("DB Regio AG Nord", "RE", "DB_REGIO_NORD"),
            ("DB Regio AG Südost", "RE", "DB_REGIO_SUEDOST"),
            (
                "DB RegioNetz Verkehrs GmbH Erzgebirgsbahn",
                "RB",
                "DB_REGIO_SUEDOST",
            ),
            (
                "DB RegioNetz Verkehrs GmbH Oberweisbacher Berg+Schwarzatalb",
                "RB",
                "DB_REGIO_SUEDOST",
            ),
            ("DB Regio AG Baden-Württemberg", "RE", "DB_REGIO_BW"),
            ("DB Regio AG1", "RB", "DB_REGIO_OTHER"),
            ("DB RegioNetz Verkehrs GmbH", "RB", "DB_REGIO_OTHER"),
            ("S-Bahn Berlin GmbH", "S", "S_BAHN_BERLIN"),
            ("S-Bahn Hamburg", "S", "S_BAHN_HAMBURG"),
            ("S-Bahn Hannover", "S", "S_BAHN_HANNOVER"),
            ("FlixTrain-de", "FLX", "FLIXTRAIN"),
            ("Österreichische Bundesbahnen", "RJ", "OEBB"),
            ("Österreichische Bundesbahnen", "IC", "OEBB"),
            ("SBB", "EC", "SBB"),
            ("SBB GmbH", "S", "SBB"),
            ("THURBO", "S", "SBB"),
            ("SNCF", "TGV", "SNCF"),
            ("SNCB", "IC", "SNCB"),
            ("Nederlandse Spoorwegen", "IC", "NS"),
            ("Dänische Staatsbahnen", "EC", "DSB"),
            ("CFL1", "RE", "CFL"),
            ("CD", "EC", "CD"),
            ("Ceske Drahy", "EC", "CD"),
            ("PKP Intercity", "EC", "PKP"),
            ("ZSSK", "EC", "ZSSK"),
            ("MAV", "EC", "MAV"),
            ("Trenitalia", "EC", "TRENITALIA"),
            ("HZPP", "EC", "HZPP"),
            ("EUROSTAR", "EST", "EUROSTAR"),
            ("WESTbahn", "WB", "WESTBAHN"),
            ("LEO Express", "IC", "LEO_EXPRESS"),
            ("European Sleeper", "EN", "EUROPEAN_SLEEPER"),
            ("Albtal-Verkehrs-Gesellschaft", "S", "AVG"),
            ("Hessische Landesbahn GmbH", "RE", "HLB"),
            ("National Express", "RE", "NX"),
            ("Südwestdeutsche Verkehrs-AG", "RB", "SWEG"),
            ("Bayerische Regiobahn", "RE", "BRB"),
            ("VIAS GmbH", "RB", "VIAS"),
            ("VIAS Rail GmbH", "RB", "VIAS"),
            ("NordWestBahn", "RB", "NWB"),
            ("ODEG Ostdeutsche Eisenbahn GmbH", "RE", "ODEG"),
            ("Ostdeutsche Eisenbahn GmbH", "RE", "ODEG"),
            ("RheinRuhrBahn", "RE", "RRB"),
            ("agilis", "RB", "AGILIS"),
            ("agilis-Schnellzug", "RE", "AGILIS"),
            ("Eurobahn", "RE", "EUROBAHN"),
            ("vlexx1", "RE", "VLEXX"),
            ("Nordbahn Eisenbahngesellschaft", "RB", "NORDBAHN"),
            ("AKN Eisenbahn GmbH", "RB", "AKN"),
            ("REGIOBAHN", "S", "REGIOBAHN"),
            ("Mitteldeutsche Regiobahn", "RE", "MRB"),
            ("Rurtalbahn", "RB", "RURTALBAHN"),
            ("Rhenus Veniro", "RB", "RHENUS_VENIRO"),
            ("MittelrheinBahn (Trans Regio)", "RB", "RHENUS_VENIRO"),
            ("metronom", "RE", "METRONOM"),
            ("NEB Niederbarnimer Eisenbahn", "RB", "NEB"),
            ("alex - Die Länderbahn GmbH DLB", "RE", "ALEX_DLB"),
            ("Die Länderbahn GmbH", "RB", "ALEX_DLB"),
            ("oberpfalzbahn - Die Länderbahn GmbH DLB", "RB", "ALEX_DLB"),
            ("vogtlandbahn - Die Länderbahn GmbH DLB", "RB", "ALEX_DLB"),
            ("waldbahn - Die Länderbahn GmbH DLB", "RB", "ALEX_DLB"),
            ("trilex - Die Länderbahn GmbH DLB1", "RE", "ALEX_DLB"),
            ("Abellio Rail Mitteldeutschland GmbH", "RE", "ABELLIO"),
            ("cantus Verkehrsgesellschaft", "RB", "CANTUS"),
            ("Arverio Baden-Württemberg GmbH", "RE", "GO_AHEAD_ARVERIO"),
            ("Arverio Bayern GmbH", "RE", "GO_AHEAD_ARVERIO"),
            ("WestfalenBahn", "RE", "WFB"),
            ("Bodensee-Oberschwaben-Bahn", "RB", "BOB_BRB"),
            ("EVB ELBE-WESER GmbH", "RB", "EVB"),
            ("Hanseatische Eisenbahn GmbH", "RB", "HANS"),
            ("HANS", "RB", "HANS"),
            ("HANS Eisenbahn", "RB", "HANS"),
            ("Erfurter Bahn", "RB", "STB_EB"),
            ("Süd-Thüringen-Bahn", "RB", "STB_EB"),
            ("TRI Train Rental GmbH", "RE", "TRI"),
            ("Tram VBK", "S", "VBK_SBAHN"),
            ("KVG Tram", "S", "KVG_OTHER_REG"),
        ];

        for &(agency, sc_name, expected_tok) in cases {
            assert_eq!(
                sc.resolve_owner_idx(Some(agency), sc_name, vocab70.len()),
                (idx_of(expected_tok), false),
                "agency={agency:?} service_class={sc_name:?} expected={expected_tok}"
            );
        }

        // Guard against false-positive substring collisions.
        for &(agency, sc_name) in &[
            ("Nebenbahn Gaildorf-Untergröningen", "RB"),
            ("Ostbahn GmbH", "RB"),
            ("Mavericks Rail", "RB"),
            ("Transfer Bus", "RB"),
            ("Hans Müller Omnibus", "RB"),
            ("Autobus Hans Müller", "RB"),
        ] {
            assert_eq!(
                sc.resolve_owner_idx(Some(agency), sc_name, vocab70.len()),
                (0, true),
                "unexpected match for agency={agency:?}"
            );
        }
        // Legacy 317-token vocab non-regression: canonical-only tokens do not match,
        // UIC fallbacks (85, 81, 54, FLX10, 80) keep working, and explicit foreign
        // carriers missing from vocab do not fall back to DB Fernverkehr ("80").
        let legacy_vocab = [
            "__UNK__", "800318", "80", "08", "0S", "FLX10", "54", "81", "85",
        ];
        spec.n_owner_vocab = legacy_vocab.len();
        let legacy_json = legacy_vocab
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(",");
        let legacy_manifest = format!(
            r#"{{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{{"num_cols":["d_ris"],"mask_cols":[],"mean":[0.0],"std":[1.0],"owner_vocab":[{legacy_json}],"x_mask_missing_is_one":false}}}}"#
        );
        let lsc = EmbeddedScaler::from_manifest_json(legacy_manifest.as_bytes(), &spec)
            .unwrap()
            .unwrap();
        let lidx = |tok: &str| legacy_vocab.iter().position(|&v| v == tok).unwrap() as i64;
        assert_eq!(
            lsc.resolve_owner_idx(Some("DB Regio AG Bayern"), "RE", legacy_vocab.len()),
            (0, true)
        );
        assert_eq!(
            lsc.resolve_owner_idx(Some("DB Regio AG Bayern"), "IC", legacy_vocab.len()),
            (lidx("80"), false)
        );
        assert_eq!(
            lsc.resolve_owner_idx(Some("800318 DB Regio AG NRW"), "RE", legacy_vocab.len()),
            (lidx("800318"), false)
        );
        assert_eq!(
            lsc.resolve_owner_idx(
                Some("DB Regio AG S-Bahn Stuttgart"),
                "S",
                legacy_vocab.len()
            ),
            (0, true)
        );
        assert_eq!(
            lsc.resolve_owner_idx(Some("S-Bahn Berlin GmbH"), "S", legacy_vocab.len()),
            (lidx("08"), false)
        );
        assert_eq!(
            lsc.resolve_owner_idx(Some("SBB GmbH"), "IC", legacy_vocab.len()),
            (lidx("85"), false)
        );
        assert_eq!(
            lsc.resolve_owner_idx(
                Some("Österreichische Bundesbahnen"),
                "RJ",
                legacy_vocab.len()
            ),
            (lidx("81"), false)
        );
        assert_eq!(
            lsc.resolve_owner_idx(Some("Ceske Drahy"), "EC", legacy_vocab.len()),
            (lidx("54"), false)
        );
        assert_eq!(
            lsc.resolve_owner_idx(Some("FlixTrain-de"), "FLX", legacy_vocab.len()),
            (lidx("FLX10"), false)
        );
        assert_eq!(
            lsc.resolve_owner_idx(Some("DB Fernverkehr AG"), "ICE", legacy_vocab.len()),
            (lidx("80"), false)
        );
        assert_eq!(
            lsc.resolve_owner_idx(Some("SNCB"), "IC", legacy_vocab.len()),
            (0, true)
        );
    }

    #[test]
    fn live_derived_upstream_features_match_build_features_v5() {
        let now = 1_797_940_000i64;
        let (tt, mut overlay) = build_window_test_timetable(now);
        let st0 = tt.stop_times_of_trip(TripIdx(0))[0];
        // Set stop 0's departure delay so its effective departure is strictly in the past (obs_age = 15 min)
        // and its RIS update timestamp is 3 min ago (ris_age = 3 min).
        let delay_sec = 600i32; // +10 min
        let obs_age_target_sec = 900i64; // 15 min ago
        let shifted_now = st0.dep.get() + i64::from(delay_sec) + obs_age_target_sec;
        let ris_age_target_sec = 180i64; // 3 min ago

        let t0_rt = TripRt {
            state: RealtimeState::Delayed(delay_sec),
            trip_delay_sec: Some(delay_sec),
            stop_events: vec![
                StopEventRt {
                    state: RealtimeState::Delayed(delay_sec),
                    arr_delay_sec: Some(delay_sec),
                    dep_delay_sec: Some(delay_sec),
                    ..Default::default()
                },
                StopEventRt {
                    state: RealtimeState::Delayed(delay_sec),
                    arr_delay_sec: Some(delay_sec),
                    dep_delay_sec: Some(delay_sec),
                    ..Default::default()
                },
            ],
            update_ts: Some(EpochSec::new(shifted_now - ris_age_target_sec)),
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        };
        overlay.trips.insert(TripIdx(0), t0_rt);

        let mut rt_hist = RtHistoryState::default();
        rt_hist.update(1, &tt, &overlay, EpochSec::new(shifted_now));

        let num_cols = [
            "d_obs_upstream",
            "asinh_d_obs_upstream",
            "obs_age_min",
            "d_obs_decayed",
            "ris_age_min",
            "obs_ris_age_diff",
            "rem_recovery_capacity",
            "rem_reserve_est",
        ];
        let mask_cols = [
            "d_obs_upstream",
            "asinh_d_obs_upstream",
            "obs_age_min",
            "d_obs_decayed",
            "ris_age_min",
            "obs_ris_age_diff",
        ];
        let mut spec = tiny_spec();
        spec.n_num_features = num_cols.len();
        spec.n_mask_features = mask_cols.len();
        let cols_json = num_cols
            .iter()
            .map(|c| format!("\"{c}\""))
            .collect::<Vec<_>>()
            .join(",");
        let mask_json = mask_cols
            .iter()
            .map(|c| format!("\"{c}\""))
            .collect::<Vec<_>>()
            .join(",");
        let mean_json = vec!["0.0"; num_cols.len()].join(",");
        let std_json = vec!["1.0"; num_cols.len()].join(",");
        let imp_json = num_cols
            .iter()
            .map(|c| {
                if *c == "obs_age_min" || *c == "ris_age_min" {
                    "-1.0"
                } else {
                    "0.0"
                }
            })
            .collect::<Vec<_>>()
            .join(",");
        let manifest = format!(
            r#"{{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{{"num_cols":[{cols_json}],"mask_cols":[{mask_json}],"mean":[{mean_json}],"std":[{std_json}],"impute_vals":[{imp_json}],"x_mask_missing_is_one":false}}}}"#
        );
        let scaler = EmbeddedScaler::from_manifest_json(manifest.as_bytes(), &spec)
            .unwrap()
            .unwrap();

        let batches = build_input_batches_with_context(
            &tt,
            &overlay,
            &spec,
            Some(&scaler),
            EpochSec::new(shifted_now),
            DEFAULT_LIVE_WINDOW_LOOKAHEAD_SEC,
            DEFAULT_LIVE_MAX_STOPS_PER_TRIP,
            MAX_BATCH_NODES,
            1,
            None,
            None,
            Some(&rt_hist),
        );
        assert_eq!(batches.len(), 1);
        let b = &batches[0];
        let n_num = num_cols.len();
        let n_mask = mask_cols.len();
        let cidx = |name: &str| *scaler.num_col_idx.get(name).unwrap();
        let midx = |name: &str| *scaler.mask_col_idx.get(name).unwrap();
        let n_stops_t0 = tt.stop_times_of_trip(TripIdx(0)).len();
        assert!(n_stops_t0 >= 2);

        let node0 = b
            .node_meta
            .iter()
            .position(|m| m.tidx == TripIdx(0) && m.pos == 0)
            .expect("trip 0 stop 0 node");
        let node1 = b
            .node_meta
            .iter()
            .position(|m| m.tidx == TripIdx(0) && m.pos == 1)
            .expect("trip 0 stop 1 node");

        // Node 0 (origin): no upstream obs -> all 4 derived upstream features masked (0.0 in x_mask).
        let n0_n = node0 * n_num;
        let n0_m = node0 * n_mask;
        assert_eq!(b.x_mask[n0_m + midx("d_obs_upstream")], 0.0);
        assert_eq!(b.x_mask[n0_m + midx("asinh_d_obs_upstream")], 0.0);
        assert_eq!(b.x_mask[n0_m + midx("obs_age_min")], 0.0);
        assert_eq!(b.x_mask[n0_m + midx("d_obs_decayed")], 0.0);
        assert_eq!(b.x_mask[n0_m + midx("obs_ris_age_diff")], 0.0);
        assert_eq!(b.x_num[n0_n + cidx("obs_age_min")], -1.0); // matches scaler_stats.pt impute=-1

        // Node 1 (downstream stop with observed stop 0 at obs_age=15m, ris_age=3m, d_obs=10m).
        let base_n = node1 * n_num;
        let base_m = node1 * n_mask;
        let expected_d_obs = 10.0f64;
        let expected_asinh = (expected_d_obs / 10.0).asinh();
        let expected_obs_age = 15.0f64;
        let expected_ris_age = 3.0f64;
        let expected_decayed = expected_d_obs * (-expected_obs_age / 60.0).exp();
        let expected_age_diff = expected_obs_age - expected_ris_age;

        assert!((b.x_num[base_n + cidx("d_obs_upstream")] as f64 - expected_d_obs).abs() < 1e-4);
        assert!(
            (b.x_num[base_n + cidx("asinh_d_obs_upstream")] as f64 - expected_asinh).abs() < 1e-4
        );
        assert!((b.x_num[base_n + cidx("obs_age_min")] as f64 - expected_obs_age).abs() < 1e-4);
        assert!((b.x_num[base_n + cidx("d_obs_decayed")] as f64 - expected_decayed).abs() < 1e-4);
        assert!((b.x_num[base_n + cidx("ris_age_min")] as f64 - expected_ris_age).abs() < 1e-4);
        assert!(
            (b.x_num[base_n + cidx("obs_ris_age_diff")] as f64 - expected_age_diff).abs() < 1e-4
        );
        assert_eq!(b.x_mask[base_m + midx("asinh_d_obs_upstream")], 1.0);
        assert_eq!(b.x_mask[base_m + midx("obs_age_min")], 1.0);
        assert_eq!(b.x_mask[base_m + midx("d_obs_decayed")], 1.0);
        assert_eq!(b.x_mask[base_m + midx("obs_ris_age_diff")], 1.0);

        // Offline-dependent cols stay honestly masked (imputed to 0.0).
        assert_eq!(b.x_num[base_n + cidx("rem_recovery_capacity")], 0.0);
        assert_eq!(b.x_num[base_n + cidx("rem_reserve_est")], 0.0);
    }

    #[test]
    fn bronze_observer_rejects_openboards_and_commercial_gated_feeds() {
        let dir = temp_dir("bronze_allowlist");
        let obs = BronzeObserver::spawn_with_retention(dir.clone(), 64, 48).unwrap();

        for rejected in [
            "openboards",
            "OpenBoards_v1",
            "db-openboards",
            "commercial_gated",
            "unknown_feed",
        ] {
            assert!(
                !obs.record_open_frame(
                    rejected,
                    OpenLicense::CcBySa4,
                    "pb",
                    b"blocked-payload",
                    EpochSec::new(1_797_940_000),
                ),
                "expected BronzeObserver to reject {rejected}"
            );
            obs.on_frame_changed(rejected, b"blocked-payload", EpochSec::new(1_797_940_001));
        }
        obs.shutdown();

        // No files may have been written for any rejected feed.
        let bronze_dir = dir.join("bronze");
        assert!(
            !bronze_dir.exists() || std::fs::read_dir(&bronze_dir).unwrap().next().is_none(),
            "expected empty bronze dir when only disallowed feeds were sent"
        );

        // Allowed open feeds succeed (GTFS-RT pb + SIRI xml).
        let obs2 = BronzeObserver::spawn_with_retention(dir.clone(), 64, 48).unwrap();
        assert!(obs2.record_open_frame(
            "gtfs_rt",
            OpenLicense::CcBySa4,
            "pb",
            b"open-gtfs-rt-bytes",
            EpochSec::new(1_797_940_002),
        ));
        assert!(obs2.record_open_frame(
            "siri_hasaname",
            OpenLicense::CcBy4,
            "xml",
            b"<Siri/>",
            EpochSec::new(1_797_940_003),
        ));
        obs2.shutdown();

        let mut exts = Vec::new();
        let mut stack = vec![bronze_dir];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    exts.push(name.to_string());
                }
            }
        }
        assert!(
            exts.iter().any(|n| n.ends_with(".pb.zst")),
            "expected .pb.zst for gtfs_rt: {exts:?}"
        );
        assert!(
            exts.iter().any(|n| n.ends_with(".xml.zst")),
            "expected .xml.zst for siri_hasaname: {exts:?}"
        );
        assert!(
            exts.iter().any(|n| n.ends_with(".meta.json")),
            "expected .meta.json sidecars alongside bronze frames: {exts:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bronze_observer_enforces_exact_license_and_fmt_allowlist() {
        let dir = temp_dir("bronze_mismatch");
        let obs = BronzeObserver::spawn_with_options(dir.clone(), 64, 48, 0).unwrap();

        // Spoofed license on gtfs_rt (claims CcBy4 instead of CcBySa4) must be rejected.
        assert!(!obs.record_open_frame(
            "gtfs_rt",
            OpenLicense::CcBy4,
            "pb",
            b"spoofed-gtfs",
            EpochSec::new(1_797_940_000),
        ));
        // Spoofed fmt on siri_hasaname (claims pb instead of xml) must be rejected.
        assert!(!obs.record_open_frame(
            "siri_hasaname",
            OpenLicense::CcBy4,
            "pb",
            b"spoofed-siri-fmt",
            EpochSec::new(1_797_940_001),
        ));
        // Spoofed license on siri_hasaname (claims CcBySa4 instead of CcBy4) must be rejected.
        assert!(!obs.record_open_frame(
            "siri_hasaname",
            OpenLicense::CcBySa4,
            "xml",
            b"spoofed-siri-lic",
            EpochSec::new(1_797_940_002),
        ));
        obs.shutdown();

        let bronze_dir = dir.join("bronze");
        assert!(
            !bronze_dir.exists() || std::fs::read_dir(&bronze_dir).unwrap().next().is_none(),
            "mismatched license/fmt frames must never be written"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bronze_observer_decouples_cadence_per_feed_and_dedups() {
        let dir = temp_dir("bronze_cadence");
        let obs = BronzeObserver::spawn_with_options(dir.clone(), 64, 48, 300).unwrap();
        let t0 = 1_797_940_000i64; // arbitrary base

        assert!(obs.record_open_frame_with_meta(
            "gtfs_rt",
            OpenLicense::CcBySa4,
            "pb",
            b"gtfs-frame-1",
            EpochSec::new(t0),
            OpenFrameMeta {
                etag: Some("\"e1\"".to_string()),
                last_modified: Some("Thu, 24 Dec 2026 10:00:00 GMT".to_string()),
                header_ts_sec: Some(t0 - 2),
            },
        ));
        // Same feed within 300s is throttled.
        assert!(!obs.record_open_frame(
            "gtfs_rt",
            OpenLicense::CcBySa4,
            "pb",
            b"gtfs-frame-2",
            EpochSec::new(t0 + 60),
        ));
        // Different feed (siri_hasaname) at the SAME timestamp is NOT throttled.
        assert!(obs.record_open_frame(
            "siri_hasaname",
            OpenLicense::CcBy4,
            "xml",
            b"<Siri v='1'/>",
            EpochSec::new(t0 + 10),
        ));
        // Identical payload after interval elapsed is deduped.
        assert!(!obs.record_open_frame(
            "gtfs_rt",
            OpenLicense::CcBySa4,
            "pb",
            b"gtfs-frame-1",
            EpochSec::new(t0 + 301),
        ));
        // New payload after interval elapsed succeeds.
        assert!(obs.record_open_frame(
            "gtfs_rt",
            OpenLicense::CcBySa4,
            "pb",
            b"gtfs-frame-3",
            EpochSec::new(t0 + 301),
        ));
        obs.shutdown();

        let gtfs_dir = dir.join("bronze/license=cc_by_sa_4/feed=gtfs_de_rt");
        let siri_dir = dir.join("bronze/license=cc_by_4/feed=siri_hasaname");
        assert!(gtfs_dir.exists(), "expected canonical feed=gtfs_de_rt dir");
        assert!(
            siri_dir.exists(),
            "expected canonical feed=siri_hasaname dir"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_bronze_archive_isolates_quotas_and_respects_upload_ack() {
        let dir = temp_dir("bronze_prune_iso");
        let siri_dir = dir.join("bronze/license=cc_by_4/feed=siri_hasaname/dt=2026-12-24/hr=01");
        let gtfs_dir = dir.join("bronze/license=cc_by_sa_4/feed=gtfs_de_rt/dt=2026-12-24/hr=01");
        std::fs::create_dir_all(&siri_dir).unwrap();
        std::fs::create_dir_all(&gtfs_dir).unwrap();

        let now = 1_798_000_000i64;
        // Write 1 tiny old SIRI frame (within retention of 1000s, wait: older than retention=100s)
        // AND un-ACKed -> must NOT be evicted by gtfs_de_rt OR by age when ACK watermark is older.
        let siri_file = siri_dir.join(format!("raw_5min_{}_aaa111222333.xml.zst", now - 500));
        let siri_meta = siri_dir.join(format!(
            "raw_5min_{}_aaa111222333.xml.zst.meta.json",
            now - 500
        ));
        std::fs::write(&siri_file, vec![b'S'; 100]).unwrap();
        std::fs::write(&siri_meta, b"{}").unwrap();

        // Write 3 large gtfs_de_rt frames totaling 900 bytes (> max_bytes=400).
        let gtfs_old_acked = gtfs_dir.join(format!("raw_5min_{}_bbb111222333.pb.zst", now - 400));
        let gtfs_old_acked_meta = gtfs_dir.join(format!(
            "raw_5min_{}_bbb111222333.pb.zst.meta.json",
            now - 400
        ));
        let gtfs_mid = gtfs_dir.join(format!("raw_5min_{}_ccc111222333.pb.zst", now - 200));
        let gtfs_new = gtfs_dir.join(format!("raw_5min_{}_ddd111222333.pb.zst", now - 10));
        std::fs::write(&gtfs_old_acked, vec![b'G'; 300]).unwrap();
        std::fs::write(&gtfs_old_acked_meta, b"{}").unwrap();
        std::fs::write(&gtfs_mid, vec![b'G'; 300]).unwrap();
        std::fs::write(&gtfs_new, vec![b'G'; 300]).unwrap();

        // Also test .ndjson.zst and .json.zst extensions recognized by pruner.
        let json_old = gtfs_dir.join(format!("raw_5min_{}_eee111222333.json.zst", now - 600));
        let ndjson_old = gtfs_dir.join(format!("raw_5min_{}_fff111222333.ndjson.zst", now - 600));
        std::fs::write(&json_old, vec![b'J'; 50]).unwrap();
        std::fs::write(&ndjson_old, vec![b'N'; 50]).unwrap();

        // Upload ACK watermark: siri_hasaname ACKed only up to now - 1000 (protects siri_file at now-500).
        // gtfs_de_rt ACKed up to now - 350 (allows old/json/ndjson pruning).
        let ack_json = format!(
            "{{\"cc_by_4/siri_hasaname\":{},\"cc_by_sa_4/gtfs_de_rt\":{}}}",
            now - 1000,
            now - 350,
        );
        std::fs::write(dir.join("bronze").join(UPLOAD_ACK_FILENAME), ack_json).unwrap();

        let pruned = prune_bronze_archive(&dir, 400, 100, now);
        assert!(
            pruned >= 4,
            "expected gtfs old+oversize files pruned, got {pruned}"
        );
        assert!(
            siri_file.exists(),
            "cc_by_4 SIRI frame must NOT be evicted by cc_by_sa_4 or before ACK"
        );
        assert!(siri_meta.exists(), "cc_by_4 SIRI sidecar must remain");
        assert!(
            !gtfs_old_acked.exists(),
            "ACKed expired gtfs frame should be pruned"
        );
        assert!(
            !gtfs_old_acked_meta.exists(),
            "sidecar should be pruned with its frame"
        );
        assert!(!json_old.exists(), ".json.zst should be pruned");
        assert!(!ndjson_old.exists(), ".ndjson.zst should be pruned");
        assert!(gtfs_new.exists(), "newest gtfs frame should remain");

        // When `.upload_ack.json` exists, a brand-new unlisted bucket must NOT be age-pruned.
        let delfi_dir = dir.join("bronze/license=cc_by_sa_4/feed=delfi_rt/dt=2026-12-24/hr=01");
        std::fs::create_dir_all(&delfi_dir).unwrap();
        let delfi_old = delfi_dir.join(format!("raw_5min_{}_111222333444.pb.zst", now - 900));
        std::fs::write(&delfi_old, vec![b'D'; 50]).unwrap();
        let pruned_delfi = prune_bronze_archive(&dir, 400, 100, now);
        assert_eq!(
            pruned_delfi, 0,
            "unlisted bucket must be protected when ACK file exists"
        );
        assert!(
            delfi_old.exists(),
            "un-ACKed new feed bucket must survive age pruning"
        );

        // Corrupt `.upload_ack.json` must fail closed (protect all buckets from age pruning).
        let gtfs_old2 = gtfs_dir.join(format!("raw_5min_{}_999888777666.pb.zst", now - 900));
        std::fs::write(&gtfs_old2, vec![b'G'; 50]).unwrap();
        std::fs::write(dir.join("bronze").join(UPLOAD_ACK_FILENAME), b"{broken").unwrap();
        let _ = prune_bronze_archive(&dir, 400, 100, now);
        assert!(
            gtfs_old2.exists(),
            "corrupt ACK file must fail closed on age pruning"
        );
        assert!(delfi_old.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ml_overlay_selector_isolates_commercial_gated_unless_opted_in() {
        use rtr_core::{COMMERCIAL_GATED_TAG, FeedId, GatedPayload, RealtimeState};
        use rtr_serve::rtr_timetable::{FeedRtMeta, TripRt};
        use rtr_serve::{AuditBus, ServeConfig};

        let now = 1_797_940_000;
        let (tt, _open_ov) = build_window_test_timetable(now);
        let clock: Arc<dyn Clock> = Arc::new(FixedClock(now));
        let (audit, audit_task) = AuditBus::spawn(16, Arc::clone(&clock), None);
        let state = AppState::new(
            ServeConfig {
                allow_no_forecast: true,
                rt_openboards_enabled: true,
                ..ServeConfig::default()
            },
            clock,
            audit,
            None,
        )
        .unwrap();
        state.world.set_rt_openboards_enabled(true);
        state.world.install_timetable(Arc::new(tt));

        // Publish open GTFS-RT overlay on trip 0.
        let mut open_ov = RtOverlay::empty();
        open_ov.snapshot_ts = Some(EpochSec::new(now));
        open_ov.set_trip(
            TripIdx(0),
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(now)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        open_ov.feed_meta.push(FeedRtMeta {
            feed_id: FeedId::new("gtfs_rt").unwrap(),
            feed_idx: None,
            feed_timestamp: Some(EpochSec::new(now)),
            last_fetched_ts: EpochSec::new(now),
            last_entity_change_ts: EpochSec::new(now),
            payload_sha256: "open-sha".into(),
            entity_count: 1,
            matched_trips: 1,
            unmatched_entities: 0,
            added_trips: 0,
            cancelled_trips: 0,
            license_tag: Some("cc_by_sa_4".into()),
        });
        assert!(state.world.publish_overlay(
            state.world.epoch(),
            open_ov,
            rtr_serve::rtr_ingest::HealthCounters::with_defaults()
        ));

        // Publish commercial-gated OpenBoards overlay with a distinct delay on trip 0.
        let mut gated_ov = RtOverlay::empty();
        gated_ov.snapshot_ts = Some(EpochSec::new(now + 10));
        gated_ov.set_trip(
            TripIdx(0),
            TripRt {
                trip_delay_sec: Some(900),
                state: RealtimeState::Delayed(900),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(now + 10)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        gated_ov.feed_meta.push(FeedRtMeta {
            feed_id: FeedId::new("openboards").unwrap(),
            feed_idx: None,
            feed_timestamp: Some(EpochSec::new(now + 10)),
            last_fetched_ts: EpochSec::new(now + 10),
            last_entity_change_ts: EpochSec::new(now + 10),
            payload_sha256: "gated-sha".into(),
            entity_count: 1,
            matched_trips: 1,
            unmatched_entities: 0,
            added_trips: 0,
            cancelled_trips: 0,
            license_tag: Some(COMMERCIAL_GATED_TAG.into()),
        });
        assert!(state.world.publish_gated_overlay(
            state.world.epoch(),
            GatedPayload::new_commercial_gated(gated_ov),
            rtr_serve::rtr_ingest::HealthCounters::with_defaults()
        ));

        let snap = state.world.snapshot().unwrap();
        assert!(snap.overlay.contains_commercial_gated());

        // Default (allow_ml_features = false): ML/history/WAL/scoring see ONLY open_overlay.
        let gated_off = select_ml_overlay(&state, &snap.overlay, false);
        assert!(!gated_off.contains_commercial_gated());
        assert_eq!(
            gated_off
                .trips
                .get(&TripIdx(0))
                .and_then(|t| t.event_at(0).dep_delay_sec),
            Some(60)
        );

        // Explicitly opted-in (allow_ml_features = true): ML sees served overlay (expanded stop events).
        let gated_on = select_ml_overlay(&state, &snap.overlay, true);
        assert!(gated_on.contains_commercial_gated());
        assert_eq!(
            gated_on
                .trips
                .get(&TripIdx(0))
                .and_then(|t| t.event_at(0).dep_delay_sec),
            Some(900)
        );

        // Guardrail check: every single world_snap.overlay access in run_inference_worker
        // was replaced with ml_overlay (all 5 sites).
        let src = include_str!("control.rs");
        let needle = concat!("&world_snap", ".overlay");
        assert_eq!(
            src.matches(needle).count(),
            1,
            "expected only the single select_ml_overlay(&state, {needle}, ...) call"
        );
        drop(state);
        audit_task.abort();
        let _ = audit_task.await;
    }

    #[test]
    fn live_delay_anchor_guard_clamps_impossible_recovery_and_preserves_invariants() {
        // 1. Collapsed ICE 10 (#186: live +57m on 17m segment, pmf[0]=0.546 -> exp=+1.4m).
        let mut collapsed_pmf = [0.0f32; NUM_DELAY_BINS];
        collapsed_pmf[0] = 0.546;
        collapsed_pmf[1] = 0.150;
        collapsed_pmf[2] = 0.100;
        collapsed_pmf[3] = 0.080;
        collapsed_pmf[4] = 0.050;
        collapsed_pmf[5] = 0.040;
        collapsed_pmf[6] = 0.020;
        collapsed_pmf[7] = 0.010;
        collapsed_pmf[8] = 0.004;
        let collapsed = RecalibratedForecast {
            expected: 4.3,
            p50: 0.0,
            p80: 2.5,
            p90: 4.2,
            p95: 6.1,
            cvar90: 9.0,
            p_cancel: 0.01,
            pmf15: collapsed_pmf,
            p_gt5: 0.074,
            p_gt15: 0.004,
        };
        let out = apply_live_delay_anchor_guard(collapsed, Some(57.0), 17.0, false);
        let floor = 57.0 - 0.20 * 17.0; // 53.6m (bin 11: [45, 60])
        assert_eq!(out.pmf15[0], 0.0);
        for (i, &(_, hi)) in DELAY_BIN_BOUNDS_MIN.iter().enumerate() {
            if hi <= floor {
                assert_eq!(out.pmf15[i], 0.0, "bin {i} (hi={hi}) must be zeroed");
            }
        }
        let sum: f64 = out.pmf15.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() < 1e-5, "pmf sum={sum}");
        assert!(out.expected >= floor, "expected={} < {floor}", out.expected);
        assert!(out.p50 >= floor && out.p50 <= out.p80 && out.p80 <= out.p90);
        assert!(out.p90 <= out.p95 && out.p95 <= out.cvar90);
        assert!((out.p_gt5 - 1.0).abs() < 1e-5);
        assert!((out.p_gt15 - 1.0).abs() < 1e-5);
        assert_eq!(out.p_cancel, collapsed.p_cancel);

        // 2. Real bimodal live ICE 10 (pmf[0]=0.168, continuous lobe around 57m).
        let bimodal_pmf: [f32; NUM_DELAY_BINS] = [
            0.16837397,
            0.0003476675,
            0.000564694,
            0.0006372767,
            0.0011577095,
            0.0020646628,
            0.004788075,
            0.014778996,
            0.025889339,
            0.08957908,
            0.19804566,
            0.18961522,
            0.21078378,
            0.07137364,
            0.022000208,
        ];
        let bimodal = RecalibratedForecast {
            expected: 46.5,
            p50: 47.0,
            p80: 70.0,
            p90: 85.0,
            p95: 98.0,
            cvar90: 105.0,
            p_cancel: 0.02,
            pmf15: bimodal_pmf,
            p_gt5: 0.829,
            p_gt15: 0.807,
        };
        let bi_out = apply_live_delay_anchor_guard(bimodal, Some(57.0), 17.0, false);
        assert_eq!(bi_out.pmf15[0], 0.0);
        let bi_sum: f64 = bi_out.pmf15.iter().map(|&v| f64::from(v)).sum();
        assert!((bi_sum - 1.0).abs() < 1e-5);
        assert!(bi_out.expected >= floor && bi_out.expected < 75.0);
        assert!(bi_out.p50 <= bi_out.p80 && bi_out.p80 <= bi_out.p90);
        assert!(bi_out.p90 <= bi_out.p95 && bi_out.p95 <= bi_out.cvar90);

        // 3. Long hop caps max recovery at 15.0m (57 - 15 = 42.0m -> bin 10: [30, 45]).
        let long_out = apply_live_delay_anchor_guard(bimodal, Some(57.0), 180.0, false);
        assert_eq!(long_out.pmf15[0], 0.0);
        assert_eq!(long_out.pmf15[9], 0.0);
        assert!(long_out.pmf15[10] > 0.0);
        assert!(long_out.expected >= 42.0);

        // 4. Untouched cases: None, normal delay < 10m, canceled stop, and floor == 0.
        assert_eq!(
            apply_live_delay_anchor_guard(collapsed, None, 17.0, false),
            collapsed
        );
        assert_eq!(
            apply_live_delay_anchor_guard(collapsed, Some(9.9), 17.0, false),
            collapsed
        );
        assert_eq!(
            apply_live_delay_anchor_guard(collapsed, Some(57.0), 17.0, true),
            collapsed
        );
        assert_eq!(
            apply_live_delay_anchor_guard(collapsed, Some(10.0), 60.0, false),
            collapsed
        );

        // 5. Extreme delay > 180m places all mass in the top bin with exact conservation.
        let ext = apply_live_delay_anchor_guard(collapsed, Some(200.0), 30.0, false);
        assert_eq!(ext.pmf15[NUM_DELAY_BINS - 1], 1.0);
        assert!(ext.expected >= 194.0);
        assert!(ext.p50 <= ext.p80 && ext.p80 <= ext.p90);
        assert!(ext.p90 <= ext.p95 && ext.p95 <= ext.cvar90);
    }

    #[test]
    fn materialize_batch_live_anchor_uses_upstream_run_min() {
        let now = 1_798_000_000i64;
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s0 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:1").unwrap(),
                name: "Oberhausen Hbf".into(),
                lat: 51.475,
                lon: 6.852,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:2").unwrap(),
                name: "Düsseldorf Hbf".into(),
                lat: 51.220,
                lon: 6.794,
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
                id: StopId::new("de:08111:3").unwrap(),
                name: "Köln Hbf".into(),
                lat: 50.943,
                lon: 6.958,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE10").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB Fernverkehr".into()),
                operator_uid: None,
                short_name: "ICE 10".into(),
                long_name: "ICE 10".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("ice10_trip").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 23).unwrap(),
            short_name: "ICE 10".into(),
            headsign: "Köln Hbf".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(now - 65 * 60),
                        dep: SchedEpoch::from_utc(now - 62 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(now - 45 * 60), // 17m after s0 dep
                        dep: SchedEpoch::from_utc(now - 42 * 60),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 10 * 60), // 72m after s0 dep
                        dep: SchedEpoch::from_utc(now + 12 * 60),
                        seq: 3,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let tidx = TripIdx(0);
        let mut overlay = RtOverlay::empty();
        overlay.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(59 * 60),
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: Some(59 * 60),
                        dep_delay_sec: Some(59 * 60),
                        state: RealtimeState::Delayed(59 * 60),
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: Some(57 * 60),
                        dep_delay_sec: Some(57 * 60),
                        state: RealtimeState::Delayed(57 * 60),
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: Some(55 * 60),
                        dep_delay_sec: Some(55 * 60),
                        state: RealtimeState::Delayed(55 * 60),
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                ],
                update_ts: Some(EpochSec::new(now)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut spec = tiny_spec();
        spec.n_num_features = 2;
        spec.n_mask_features = 1;
        let json = r#"{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{"num_cols":["d_ris","has_ris_snapshot"],"mask_cols":["d_ris"],"mean":[0.0,0.0],"std":[1.0,1.0],"impute_vals":[0.0,0.0],"x_mask_missing_is_one":false}}"#;
        let scaler = EmbeddedScaler::from_manifest_json(json.as_bytes(), &spec)
            .unwrap()
            .unwrap();
        let batches = build_input_batches_tiered(
            &tt,
            &overlay,
            &spec,
            Some(&scaler),
            EpochSec::new(now),
            InferWindow::near(EpochSec::new(now), 6 * 3600),
            48,
            1000,
            1,
            None,
            None,
            None,
        );
        assert_eq!(batches.len(), 1);
        let meta = &batches[0].node_meta;
        assert_eq!(meta.len(), 3);
        assert_eq!(meta[1].live_delay_min, Some(57.0));
        assert!((meta[1].anchor_run_min - 17.0).abs() < 1e-6);
        assert!(meta[1].has_ris_snapshot);
        assert_eq!(meta[2].live_delay_min, Some(55.0));
        // Elapsed stop s1 has eff_dep = now - 42m + 57m = now + 15m > now, so last_obs_pos is s0!
        assert!((meta[2].anchor_run_min - 72.0).abs() < 1e-6);
    }

    #[test]
    fn track_only_no_data_trip_triggers_unanchored_prior_guard() {
        let now = 1_798_000_000i64;
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "cd".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s0 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08222:1").unwrap(),
                name: "Mannheim Hbf".into(),
                lat: 49.479,
                lon: 8.469,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:1").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.784,
                lon: 9.182,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE22").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB Fernverkehr".into()),
                operator_uid: None,
                short_name: "ICE 22".into(),
                long_name: "ICE 22".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("13bw8_nodata").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "ICE 22".into(),
            headsign: "Stuttgart Hbf".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 600 * 60),
                        dep: SchedEpoch::from_utc(now + 602 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 640 * 60),
                        dep: SchedEpoch::from_utc(now + 642 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("trkchg_only").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "ICE 22".into(),
            headsign: "Stuttgart Hbf".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 660 * 60),
                        dep: SchedEpoch::from_utc(now + 662 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 700 * 60),
                        dep: SchedEpoch::from_utc(now + 702 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("real_obs_later").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "ICE 22".into(),
            headsign: "Stuttgart Hbf".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 720 * 60),
                        dep: SchedEpoch::from_utc(now + 722 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 760 * 60),
                        dep: SchedEpoch::from_utc(now + 762 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let t_nodata = (0..tt.n_trips())
            .map(|i| TripIdx(i as u32))
            .find(|&t| tt.trip(t).unwrap().gtfs_id.as_str() == "13bw8_nodata")
            .unwrap();
        let t_trkchg = (0..tt.n_trips())
            .map(|i| TripIdx(i as u32))
            .find(|&t| tt.trip(t).unwrap().gtfs_id.as_str() == "trkchg_only")
            .unwrap();
        let t_obs = (0..tt.n_trips())
            .map(|i| TripIdx(i as u32))
            .find(|&t| tt.trip(t).unwrap().gtfs_id.as_str() == "real_obs_later")
            .unwrap();
        let mut overlay = RtOverlay::empty();
        // Track-only NoData update (mirrors ICE 22 13bw8 with dep_trk="5", rt_state="no_data").
        overlay.set_trip(
            t_nodata,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::NoData,
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::NoData,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(now)),
                track_overrides: vec![(0, "5".to_string())],
                ..TripRt::NO_DATA
            },
        );
        // TrackChanged-only update with zero delay observations.
        overlay.set_trip(
            t_trkchg,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::TrackChanged,
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::TrackChanged,
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                    StopEventRt::NO_DATA,
                ],
                update_ts: Some(EpochSec::new(now)),
                track_overrides: vec![(0, "7".to_string())],
                ..TripRt::NO_DATA
            },
        );
        // Delay observation only at stop 1 (stop 0 is NoData).
        overlay.set_trip(
            t_obs,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt::NO_DATA,
                    StopEventRt {
                        arr_delay_sec: Some(0),
                        dep_delay_sec: Some(0),
                        state: RealtimeState::Scheduled,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                ],
                update_ts: Some(EpochSec::new(now)),
                track_overrides: vec![(0, "4".to_string())],
                ..TripRt::NO_DATA
            },
        );

        let mut spec = tiny_spec();
        spec.n_num_features = 2;
        spec.n_mask_features = 1;
        let json = r#"{"x_mask_polarity":"one_is_present_zero_is_missing","scaler":{"num_cols":["d_ris","has_ris_snapshot"],"mask_cols":["d_ris"],"mean":[0.0,0.0],"std":[1.0,1.0],"impute_vals":[0.0,0.0],"x_mask_missing_is_one":false}}"#;
        let scaler = EmbeddedScaler::from_manifest_json(json.as_bytes(), &spec)
            .unwrap()
            .unwrap();
        let batches = build_input_batches_tiered(
            &tt,
            &overlay,
            &spec,
            Some(&scaler),
            EpochSec::new(now),
            InferWindow::far(EpochSec::new(now), 6 * 3600, 36 * 3600),
            48,
            1000,
            1,
            None,
            None,
            None,
        );
        assert_eq!(batches.len(), 1);
        let owned = &batches[0];
        let meta_for = |tid: &str, pos: usize| {
            owned
                .node_meta
                .iter()
                .find(|m| m.gtfs_trip_id == tid && m.pos == pos)
                .unwrap()
        };

        let nd0 = meta_for("13bw8_nodata", 0);
        let nd1 = meta_for("13bw8_nodata", 1);
        assert!(!nd0.has_ris_snapshot);
        assert!(!nd1.has_ris_snapshot);
        assert!(!nd1.has_obs_upstream);
        assert!(nd1.is_long_distance);
        // Feature column 1 ("has_ris_snapshot") must be 0.0 for track-only NoData trip.
        let nd0_idx = owned
            .node_meta
            .iter()
            .position(|m| m.gtfs_trip_id == "13bw8_nodata" && m.pos == 0)
            .unwrap();
        assert_eq!(owned.x_num[nd0_idx * 2 + 1], 0.0);

        let tc1 = meta_for("trkchg_only", 1);
        assert!(!tc1.has_ris_snapshot);

        // Collapsed forecast (exp=1.09m, p>15=0.41%) must now be lifted to FV prior.
        let mut collapsed_pmf = [0.0f32; NUM_DELAY_BINS];
        collapsed_pmf[0] = 0.70;
        collapsed_pmf[1] = 0.19;
        collapsed_pmf[2] = 0.0659;
        collapsed_pmf[5] = 0.04;
        collapsed_pmf[8] = 0.0041;
        let collapsed = RecalibratedForecast {
            expected: 1.09,
            p50: 0.0,
            p80: 1.5,
            p90: 2.5,
            p95: 4.5,
            cvar90: 6.0,
            p_cancel: 0.02,
            pmf15: collapsed_pmf,
            p_gt5: 0.0441,
            p_gt15: 0.0041,
        };
        let guarded = apply_unanchored_prior_guard(
            collapsed,
            nd1.has_ris_snapshot,
            nd1.has_obs_upstream,
            nd1.is_canceled_ris,
            nd1.is_long_distance,
            nd1.h_arr_min_raw,
        );
        let (_, fv_gt15) = tail_probs_from_pmf15(&FV_UNANCHORED_PMF15);
        assert!((guarded.expected - pmf15_mean(&FV_UNANCHORED_PMF15)).abs() < 0.05);
        assert!((guarded.p_gt15 - fv_gt15).abs() < 1e-4);

        // Trip with actual delay obs only at stop 1: stop 0 stays unanchored, stop 1 is anchored.
        let obs0 = meta_for("real_obs_later", 0);
        let obs1 = meta_for("real_obs_later", 1);
        assert!(!obs0.has_ris_snapshot);
        assert!(obs1.has_ris_snapshot);
        let obs1_guarded = apply_unanchored_prior_guard(
            collapsed,
            obs1.has_ris_snapshot,
            obs1.has_obs_upstream,
            obs1.is_canceled_ris,
            obs1.is_long_distance,
            obs1.h_arr_min_raw,
        );
        assert_eq!(obs1_guarded, collapsed);
    }

    #[test]
    fn cold_start_rt_jump_triggers_immediate_re_inference_only_until_settled() {
        // Empty gen=1 -> first gtfs.de poll triggers immediate refresh.
        assert!(!should_refresh_for_cold_start_rt(0, 0));
        assert!(!should_refresh_for_cold_start_rt(0, 50));
        assert!(should_refresh_for_cold_start_rt(0, 100));
        assert!(should_refresh_for_cold_start_rt(0, 8_400));

        // Partial SIRI-only gen=1 -> full gtfs.de overlay triggers immediate refresh.
        assert!(!should_refresh_for_cold_start_rt(150, 299));
        assert!(should_refresh_for_cold_start_rt(150, 300));
        assert!(should_refresh_for_cold_start_rt(150, 8_400));
        assert!(should_refresh_for_cold_start_rt(400, 800));

        // Once overlay is populated (>= 500 trips), steady-state swings respect ml_interval_secs.
        assert!(!should_refresh_for_cold_start_rt(500, 8_400));
        assert!(!should_refresh_for_cold_start_rt(8_000, 8_500));

        // Tiny test overlays (< 100 trips) never trigger spurious re-runs.
        assert!(!should_refresh_for_cold_start_rt(1, 2));
    }

    #[test]
    fn retained_far_tier_forecast_reanchors_on_new_live_delay_without_mutating_cache() {
        let now = 1_798_062_466i64;
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ef".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        };
        let s0 = b
            .add_stop(mk_stop("de:05112:1", "Duisburg Hbf", 51.429, 6.775))
            .unwrap();
        let s1 = b
            .add_stop(mk_stop("de:05113:1", "Essen Hbf", 51.451, 7.014))
            .unwrap();
        let s2 = b
            .add_stop(mk_stop("de:05515:1", "Münster(Westf)Hbf", 51.956, 7.636))
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE33").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB Fernverkehr".into()),
                operator_uid: None,
                short_name: "ICE 33".into(),
                long_name: "ICE 33".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        // Mirrors ICE 33 (7p6m) on 2026-12-24: Duisburg -> Essen (0m) -> Münster (+23m, 49m run).
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("7p6m_2026_12_24").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "ICE 33".into(),
            headsign: "Hamburg".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 10 * 3600),
                        dep: SchedEpoch::from_utc(now + 10 * 3600 + 60),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 10 * 3600 + 13 * 60),
                        dep: SchedEpoch::from_utc(now + 10 * 3600 + 15 * 60),
                        seq: 3,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(now + 10 * 3600 + 64 * 60), // 49m after Essen dep
                        dep: SchedEpoch::from_utc(now + 10 * 3600 + 67 * 60),
                        seq: 6,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let tidx = TripIdx(0);
        let juid = compute_trip_juid(&tt, tidx).unwrap();

        let (gt5, gt15) = tail_probs_from_pmf15(&FV_UNANCHORED_PMF15);
        let unanchored_fc = StopEventForecast::from_factor_vec_with_stats(
            0.02,
            gt5,
            gt15,
            pmf15_mean(&FV_UNANCHORED_PMF15),
            pmf15_quantile(&FV_UNANCHORED_PMF15, 0.50),
            pmf15_quantile(&FV_UNANCHORED_PMF15, 0.80),
            pmf15_quantile(&FV_UNANCHORED_PMF15, 0.90),
            pmf15_quantile(&FV_UNANCHORED_PMF15, 0.95),
            pmf15_cvar90(&FV_UNANCHORED_PMF15),
            FV_UNANCHORED_PMF15,
            None,
            FactorVec([0.0; FactorVec::DIM]),
        );
        let mut far_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(now)),
            bundle_sha256: None,
            copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
        });
        far_src.insert(juid.clone(), 2, unanchored_fc.clone());
        far_src.insert(juid.clone(), 3, unanchored_fc.clone());
        far_src.insert(juid.clone(), 6, unanchored_fc.clone());

        let mut retention = ForecastRetention::default();
        assert_eq!(retention.absorb(&far_src, EpochSec::new(now)), 3);

        // Live overlay later receives +23m delay at Münster (seq 6) while Duisburg/Essen are on time.
        let mut overlay = RtOverlay::empty();
        overlay.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(23 * 60),
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: Some(0),
                        dep_delay_sec: Some(0),
                        state: RealtimeState::Scheduled,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: Some(-60),
                        dep_delay_sec: Some(0),
                        state: RealtimeState::Scheduled,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: Some(23 * 60),
                        dep_delay_sec: Some(23 * 60),
                        state: RealtimeState::Delayed(23 * 60),
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                ],
                update_ts: Some(EpochSec::new(now + 60)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut near_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(now + 60)),
            bundle_sha256: None,
            copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
        });
        let n_reanchored =
            retention.merge_into_with_rt(&mut near_src, EpochSec::new(now + 60), &tt, &overlay);
        assert_eq!(n_reanchored, 1);

        let by_seq: HashMap<u32, StopEventForecast> = near_src
            .iter_entries()
            .filter(|(u, _, _)| *u == &juid)
            .map(|(_, s, fc)| (s, fc.clone()))
            .collect();
        // Duisburg (seq 2, 0m) untouched at FV prior 6.98m.
        assert!((by_seq[&2].expected_delay_min - unanchored_fc.expected_delay_min).abs() < 1e-6);
        assert_eq!(by_seq[&2].pmf15[0], 0.45);
        // Münster (seq 6, direct +23m live reading) anchors with run_min=0.0 -> floor = 23.0m
        // so a direct observation never decays downward to 13.2m.
        let m_fc = &by_seq[&6];
        assert_eq!(m_fc.pmf15[0], 0.0);
        let sum: f64 = m_fc.pmf15.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(
            m_fc.expected_delay_min >= 23.0 - 1e-6,
            "direct +23m observation must not decay below 23.0m, got {}",
            m_fc.expected_delay_min
        );
        assert!(m_fc.p50_delay_min <= m_fc.p80_delay_min);
        assert!(m_fc.p80_delay_min <= m_fc.p90_delay_min);
        assert!(m_fc.p90_delay_min <= m_fc.p95_delay_min);
        assert!(m_fc.p95_delay_min <= m_fc.cvar90_delay_min);

        // If the delay later clears, the retained cache was NOT mutated so the original prior returns.
        let mut cleared_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(now + 120)),
            bundle_sha256: None,
            copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
        });
        let n_cleared = retention.merge_into_with_rt(
            &mut cleared_src,
            EpochSec::new(now + 120),
            &tt,
            &RtOverlay::empty(),
        );
        assert_eq!(n_cleared, 0);
        let reverted = cleared_src
            .iter_entries()
            .find(|(u, s, _)| *u == &juid && *s == 6)
            .unwrap()
            .2;
        assert!((reverted.expected_delay_min - unanchored_fc.expected_delay_min).abs() < 1e-6);
    }

    #[test]
    fn future_trip_stop_slices_covers_short_and_long_trips() {
        assert_eq!(
            future_trip_stop_slices(10, 2, 7, 64),
            vec![(0..10).collect::<Vec<_>>()]
        );
        // Long trip where [first_pos..=last_pos] fits inside one window.
        let s1 = future_trip_stop_slices(80, 40, 75, 64);
        assert_eq!(s1.len(), 1);
        assert_eq!(s1[0].len(), 64);
        assert!(s1[0].contains(&40) && s1[0].contains(&75));
        // Long trip where boarding and alighting are farther apart than max_stops_per_trip.
        let s2 = future_trip_stop_slices(100, 5, 95, 64);
        assert_eq!(s2.len(), 2);
        assert!(s2[0].contains(&95));
        assert!(s2[1].contains(&5));
    }

    #[test]
    fn future_forecast_scorer_runs_champion_and_caches_hub_topology() {
        let seed_key = [7u8; 32];
        let sk = parse_signing_key(&seed_key).unwrap();
        let bytes = pack_tiny_bundle(&seed_key, 42);
        let bundle = load_rtrm_v2(&bytes, &sk.verifying_key(), None, None).unwrap();
        let engine = RtrmEngine::new(bundle, 1).unwrap();
        let sha = encode_hex(&engine.bundle_sha256());

        let slots = Arc::new(Mutex::new(EngineSlots::default()));
        let scorer = FutureForecastScorerImpl {
            slots: Arc::clone(&slots),
            max_stops_per_trip: 64,
            calendar: None,
            hub_topo_cache: Mutex::new(Vec::new()),
            infer_lock: Mutex::new(()),
        };

        let d_future = NaiveDate::from_ymd_opt(2027, 1, 3).unwrap();
        let dep_utc = d_future.and_hms_opt(9, 0, 0).unwrap().and_utc().timestamp();
        let arr_utc = d_future
            .and_hms_opt(11, 15, 0)
            .unwrap()
            .and_utc()
            .timestamp();
        let mut b =
            TimetableBuilder::new(rtr_ml::rtr_core::ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBy4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s0 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("bonn").unwrap(),
                name: "Bonn Hbf".into(),
                lat: 50.7320,
                lon: 7.0971,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("schiff").unwrap(),
                name: "Schifferstadt".into(),
                lat: 49.3928,
                lon: 8.3649,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("r_ice").unwrap(),
                agency: None,
                agency_name: Some("DB Fernverkehr AG".into()),
                operator_uid: None,
                short_name: "ICE 11".into(),
                long_name: "Bonn - Schifferstadt".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("3529415089").unwrap(),
            service_date: d_future,
            short_name: "ICE 11".into(),
            headsign: "Schifferstadt".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(dep_utc),
                        dep: SchedEpoch::from_utc(dep_utc),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(arr_utc),
                        dep: SchedEpoch::from_utc(arr_utc),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = Arc::new(b.build().unwrap());
        let juids = rtr_serve::rtr_routing::TimetableRtView::precompute_trip_juids(&tt);
        let targets = vec![FutureTripTarget {
            trip_idx: TripIdx(0),
            first_pos: 0,
            last_pos: 1,
        }];
        let now = EpochSec::new(
            NaiveDate::from_ymd_opt(2026, 12, 27)
                .unwrap()
                .and_hms_opt(13, 0, 0)
                .unwrap()
                .and_utc()
                .timestamp(),
        );

        // No champion loaded => returns Ok(None).
        assert!(scorer.bundle_sha256().is_none());
        assert!(
            scorer
                .score_future_trips(&tt, &juids, &targets, now)
                .unwrap()
                .is_none()
        );

        slots.lock().unwrap().champion = Some(LoadedEngine {
            engine: Arc::new(engine),
            scaler: None,
            bundle_sha256: sha.clone(),
            ml_threads: 1,
        });
        assert_eq!(scorer.bundle_sha256().as_deref(), Some(sha.as_str()));

        let res = scorer
            .score_future_trips(&tt, &juids, &targets, now)
            .unwrap()
            .expect("expected scored output");
        assert_eq!(res.0.availability, ForecastAvailability::Available);
        assert_eq!(res.0.bundle_sha256.as_deref(), Some(sha.as_str()));
        assert!(!res.1.is_empty());
        for fc in res.1.values() {
            assert!(fc.expected_delay_min.is_finite());
            assert!(fc.p_cancel.is_finite());
            assert!((0.0..=1.0).contains(&fc.p_cancel));
        }
        // Hub topology cache holds one Weak entry and reuses it on repeat call.
        assert_eq!(scorer.hub_topo_cache.lock().unwrap().len(), 1);
        let res2 = scorer
            .score_future_trips(&tt, &juids, &targets, now)
            .unwrap()
            .expect("repeat scored output");
        assert_eq!(res2.1.len(), res.1.len());
        assert_eq!(scorer.hub_topo_cache.lock().unwrap().len(), 1);
    }

    #[test]
    fn embedded_scaler_cat_idx_maps_delfi_fv_and_family_aliases() {
        let mut spec = tiny_spec();
        spec.n_num_features = 1;
        spec.n_mask_features = 0;
        spec.n_cat_vocab = 6;
        let json = br#"{"scaler":{"num_cols":["d_ris"],"mask_cols":[],"mean":[0.0],"std":[1.0],"impute_vals":[0.0],"cat_vocab":["__UNK__","ICE","IC","RE","RB","S"]}}"#;
        let sc = EmbeddedScaler::from_manifest_json(json, &spec)
            .unwrap()
            .unwrap();
        assert_eq!(sc.cat_idx_for("ICE", 6), 1);
        assert_eq!(sc.cat_idx_for("ECE", 6), 1);
        assert_eq!(sc.cat_idx_for("TGV", 6), 1);
        assert_eq!(sc.cat_idx_for("RJX", 6), 1);
        assert_eq!(sc.cat_idx_for("IC", 6), 2);
        assert_eq!(sc.cat_idx_for("FV", 6), 2);
        assert_eq!(sc.cat_idx_for("EC", 6), 2);
        assert_eq!(sc.cat_idx_for("IRE", 6), 3);
        assert_eq!(sc.cat_idx_for("MEX", 6), 3);
        assert_eq!(sc.cat_idx_for("BSB", 6), 5);
        assert_eq!(sc.cat_idx_for("BUS", 6), 0);
    }
}
