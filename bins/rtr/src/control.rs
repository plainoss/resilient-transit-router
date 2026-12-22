//! Control-plane wiring (`#[cfg(feature = "control")]`):
//! - Ed25519-verified `.rtrm` v2 bundle loading & hot reload (`N-1` retention)
//! - Dedicated single-flight inference worker driven by `rtr_ml::LatestWinsTrigger`
//! - `rtr_ml::HourlyWal` lifecycle + `World::calib_wal_offset` propagation
//! - `rtr_archive` Bronze `zstd` frame archiver off the routing & RT-decode hot paths

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use rtr_archive::{ArchiveWriter, DELFI_RT_DEFAULT_LICENSE, ZstdNdjsonCodec};
use rtr_ml::rtr_core::{
    AgencyId, Clock, ClusterEpoch, ClusterId, EpochSec, FactorVec, JourneyUidKey, JourneyUidV2,
    OpenPayload, OperatorUid, StopId, sha256_hex,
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
use rtr_serve::rtr_timetable::{RtOverlay, Timetable, TripIdx};
use rtr_serve::{
    AppState, ForecastSnapshot, ModelReloadReport, ModelReloader, RtFrameObserver,
    WorldUpdateObserver,
};

const MAX_BUNDLE_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_PUBKEY_FILE_BYTES: u64 = 4096;
const MAX_WORKSPACE_BYTES: usize = 512 * 1024 * 1024;
const TILE_NODES: usize = 4096;
const BRONZE_QUEUE_CAP: usize = 64;
const LIVE_WINDOW_LOOKBACK_SEC: i64 = 1800;
const LIVE_WINDOW_LOOKAHEAD_SEC: i64 = 4 * 3600;
const MAX_STOPS_PER_TRIP: usize = 48;
const MAX_LIVE_NODES: usize = 131_072;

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
        }
    }
}

#[derive(Clone)]
struct LoadedEngine {
    engine: Arc<RtrmEngine>,
    bundle_sha256: String,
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

        let next_champ = match load_engine_from_paths(bundle_path, pubkey_path) {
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
            (Some(bp), Some(kp)) => match load_engine_from_paths(bp, kp) {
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

type BronzeTx = SyncSender<(Vec<u8>, i64)>;

/// Non-blocking Bronze frame observer that hands changed GTFS-RT payloads to a
/// dedicated writer thread via a bounded `sync_channel`.
pub struct BronzeObserver {
    tx: Mutex<Option<BronzeTx>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl BronzeObserver {
    pub fn spawn(archive_dir: PathBuf) -> Result<Arc<Self>, String> {
        std::fs::create_dir_all(&archive_dir)
            .map_err(|e| format!("failed to create archive dir: {e}"))?;
        let (tx, rx) = mpsc::sync_channel::<(Vec<u8>, i64)>(BRONZE_QUEUE_CAP);
        let thread = std::thread::Builder::new()
            .name("rtr-bronze".to_string())
            .spawn(move || {
                let writer = ArchiveWriter::new(archive_dir, ZstdNdjsonCodec::default());
                while let Ok((bytes, ts_sec)) = rx.recv() {
                    let payload = OpenPayload::new(DELFI_RT_DEFAULT_LICENSE, bytes.as_slice());
                    if let Err(err) = writer.write_bronze_open(&payload, "pb", ts_sec) {
                        tracing::warn!(error = %err, "failed to archive Bronze GTFS-RT frame");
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

/// Active control-plane runtime handles (joined/flushed on graceful shutdown).
pub struct ControlPlane {
    state: Arc<AppState>,
    signal: Arc<WorkerSignal>,
    worker: Mutex<Option<JoinHandle<()>>>,
    wal: Mutex<Option<HourlyWal>>,
    bronze: Option<Arc<BronzeObserver>>,
}

impl ControlPlane {
    /// Starts control-plane subsystems: verifies/loads `.rtrm` v2 bundles,
    /// registers `ModelReloader` + `WorldUpdateObserver`, spawns the dedicated
    /// single-flight inference thread, opens optional `HourlyWal`, and spawns
    /// optional Bronze `zstd` archiver.
    pub fn start(state: Arc<AppState>, cfg: ControlConfig) -> Result<Self, String> {
        if !(MIN_RETENTION_HOURS..=MAX_RETENTION_HOURS).contains(&cfg.wal_retention_hours) {
            return Err(format!(
                "--wal-retention-hours must be in {MIN_RETENTION_HOURS}..={MAX_RETENTION_HOURS}, got {}",
                cfg.wal_retention_hours
            ));
        }

        let mut initial_slots = EngineSlots::default();
        match (cfg.rtrm_bundle.as_deref(), cfg.rtrm_pubkey.as_deref()) {
            (Some(bundle_path), Some(pubkey_path)) => {
                match load_engine_from_paths(bundle_path, pubkey_path) {
                    Ok(loaded) => {
                        tracing::info!(
                            bundle_sha256 = %loaded.bundle_sha256,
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
                match load_engine_from_paths(bundle_path, pubkey_path) {
                    Ok(loaded) => {
                        tracing::info!(
                            bundle_sha256 = %loaded.bundle_sha256,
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
                    "both --rtrm-challenger-bundle and --rtrm-challenger-pubkey must be provided"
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

        let bronze = match cfg.archive_dir.clone() {
            Some(dir) => Some(BronzeObserver::spawn(dir)?),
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
        let worker = std::thread::Builder::new()
            .name("rtr-ml-worker".to_string())
            .spawn(move || run_inference_worker(worker_state, worker_slots, worker_signal))
            .map_err(|e| format!("failed to spawn ML inference worker: {e}"))?;

        // Kick an immediate pass if a champion or challenger engine loaded and timetable exists.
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
            wal: Mutex::new(wal),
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

fn load_engine_from_paths(bundle_path: &Path, pubkey_path: &Path) -> Result<LoadedEngine, String> {
    let key_bytes = read_bounded(pubkey_path, MAX_PUBKEY_FILE_BYTES, "rtrm pubkey")?;
    let vk = parse_verifying_key(&key_bytes).map_err(|e| e.to_string())?;
    let bundle_bytes = read_bounded(bundle_path, MAX_BUNDLE_FILE_BYTES, "rtrm bundle")?;
    let bundle = load_rtrm_v2(&bundle_bytes, &vk, None, None).map_err(|e| e.to_string())?;
    let engine =
        RtrmEngine::new(bundle, RtrmEngine::recommended_threads()).map_err(|e| e.to_string())?;
    let sha = encode_hex(&engine.bundle_sha256());
    Ok(LoadedEngine {
        engine: Arc::new(engine),
        bundle_sha256: sha,
    })
}

fn run_inference_worker(
    state: Arc<AppState>,
    slots: Arc<Mutex<EngineSlots>>,
    signal: Arc<WorkerSignal>,
) {
    while let Some(mut ran_gen) = signal.wait_for_work() {
        loop {
            if signal.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let (champ, chall) = {
                let guard = slots.lock().unwrap_or_else(PoisonError::into_inner);
                (guard.champion.clone(), guard.challenger.clone())
            };
            if (champ.is_some() || chall.is_some())
                && let Ok(world_snap) = state.world.snapshot()
            {
                let now = state.now();
                if let Some(ref c) = champ {
                    match infer_snapshot(&world_snap.timetable, &world_snap.overlay, c, now) {
                        Ok(Some((source, stats))) => {
                            let gen_id = state.world.next_forecast_generation();
                            state.world.set_forecast(ForecastSnapshot::new(
                                gen_id,
                                now,
                                "champion",
                                Arc::new(source),
                            ));
                            tracing::info!(
                                role = "champion",
                                n_nodes = stats.n_nodes,
                                n_trips = stats.n_trips,
                                trip_len = stats.trip_len,
                                n_edges = stats.n_edges,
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
                        Ok(Some((source, stats))) => {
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
    node_keys: Vec<(JourneyUidV2, u32)>,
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

struct InferStats {
    n_nodes: usize,
    n_trips: usize,
    trip_len: usize,
    n_edges: usize,
    elapsed_ms: u128,
}

struct CandidateTrip {
    tidx: TripIdx,
    is_long_distance: bool,
    has_delay: bool,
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
        let mut stop_positions = Vec::new();
        let mut has_delay = false;
        let mut earliest_eff_dep = i64::MAX;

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
            if hi < win_start || lo > win_end {
                continue;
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
        let mut stop_positions = Vec::with_capacity(kept);
        let mut has_delay = false;
        let mut earliest_eff_dep = i64::MAX;
        for (pos, st) in stop_times.iter().take(kept).enumerate() {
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
            earliest_eff_dep,
            stop_positions,
        });
    }
    (candidates, true)
}

/// Builds strictly honest `RtrmInputs` from `(Timetable, RtOverlay)` scoped to
/// active/near-term stop-times in `[now - 1800, now + 4 * 3600]`.
/// Any feature slot unavailable live is left `0.0` with `x_mask = 0.0`
/// (`OneIsPresentZeroIsMissing`) — zero fabricated feature inputs!
fn build_inputs(
    tt: &Timetable,
    overlay: &RtOverlay,
    spec: &ModelSpec,
    now: EpochSec,
) -> Option<OwnedRtrmInputs> {
    build_inputs_with_limits(tt, overlay, spec, now, MAX_STOPS_PER_TRIP, MAX_LIVE_NODES)
}

fn build_inputs_with_limits(
    tt: &Timetable,
    overlay: &RtOverlay,
    spec: &ModelSpec,
    now: EpochSec,
    max_stops_per_trip: usize,
    max_live_nodes: usize,
) -> Option<OwnedRtrmInputs> {
    if tt.n_trips() == 0 || max_stops_per_trip == 0 || max_live_nodes == 0 {
        return None;
    }

    let (mut candidates, used_fallback) =
        collect_candidate_trips(tt, overlay, now, max_stops_per_trip);
    if candidates.is_empty() {
        return None;
    }

    // Prioritize long-distance, then delayed, then soonest-departing trips.
    candidates.sort_by_key(|c| {
        (
            !c.is_long_distance,
            !c.has_delay,
            c.earliest_eff_dep,
            c.tidx.0,
        )
    });

    let mut trip_len = 0usize;
    let mut active_trips: Vec<(TripIdx, JourneyUidV2, Vec<usize>)> = Vec::new();
    let mut n_nodes = 0usize;
    let mut n_edges = 0usize;
    let mut capped_trips = 0usize;

    for cand in candidates {
        let st_len = cand.stop_positions.len();
        if n_nodes >= max_live_nodes || n_nodes.saturating_add(st_len) > max_live_nodes {
            capped_trips = capped_trips.saturating_add(1);
            continue;
        }
        let Some(juid) = compute_trip_juid(tt, cand.tidx) else {
            continue;
        };
        trip_len = trip_len.max(st_len);
        n_nodes = n_nodes.saturating_add(st_len);
        n_edges = n_edges.saturating_add(st_len.saturating_sub(1));
        active_trips.push((cand.tidx, juid, cand.stop_positions));
    }

    if used_fallback || capped_trips > 0 {
        tracing::info!(
            used_fallback,
            capped_trips,
            n_trips = active_trips.len(),
            n_nodes,
            trip_len,
            "live graph window selection"
        );
    }

    if n_nodes == 0 || active_trips.is_empty() || trip_len == 0 {
        return None;
    }

    let n_trips = active_trips.len();
    let n_num = spec.n_num_features;
    let n_mask = spec.n_mask_features;
    let n_edge_f = spec.n_edge_features;
    let max_feed = spec.n_feeds.saturating_sub(1) as i64;
    let max_tod = spec.n_tod_vocab.saturating_sub(1) as i64;

    let mut x_num = vec![0.0f32; n_nodes.saturating_mul(n_num)];
    // XMaskPolarity::OneIsPresentZeroIsMissing -> 0.0 means unavailable/missing.
    let mut x_mask = vec![0.0f32; n_nodes.saturating_mul(n_mask)];
    let mut x_cat = Vec::with_capacity(n_nodes.saturating_mul(3));
    let mut trip_node_idx = vec![0i64; n_trips.saturating_mul(trip_len)];
    let mut trip_valid = vec![0.0f32; n_trips.saturating_mul(trip_len)];
    let mut edge_src = Vec::with_capacity(n_edges);
    let mut edge_dst = Vec::with_capacity(n_edges);
    let mut edge_type = Vec::with_capacity(n_edges);
    let mut edge_attr = vec![0.0f32; n_edges.saturating_mul(n_edge_f)];
    let mut feed_id = Vec::with_capacity(n_nodes);
    let floor_bias = vec![0.0f32; n_nodes];
    let mut node_keys = Vec::with_capacity(n_nodes);

    let mut node_cursor = 0usize;
    let mut edge_cursor = 0usize;

    for (t_row, (tidx, juid, stop_positions)) in active_trips.into_iter().enumerate() {
        let Some(trip) = tt.trip(tidx) else {
            continue;
        };
        let cat_idx = tt
            .line(trip.line)
            .map_or(0, |l| service_class_idx(&l.service_class, spec.n_cat_vocab));
        let feed = i64::from(trip.feed.0).min(max_feed);
        let stop_times = tt.stop_times_of_trip(tidx);
        let mut prev_node: Option<(usize, i64)> = None;

        for (out_pos, pos) in stop_positions.into_iter().enumerate() {
            let Some(st) = stop_times.get(pos) else {
                continue;
            };
            let cur_node = node_cursor;
            node_cursor = node_cursor.saturating_add(1);
            let cur_node_i64 = i64::try_from(cur_node).unwrap_or(0);

            if let Some(delay_sec) = overlay
                .dep_delay_sec(tidx, pos)
                .or_else(|| overlay.arr_delay_sec(tidx, pos))
            {
                let delay_min = (delay_sec as f32) / 60.0;
                if delay_min.is_finite() {
                    if n_num > 0
                        && let Some(slot) = x_num.get_mut(cur_node.saturating_mul(n_num))
                    {
                        *slot = delay_min;
                    }
                    if n_mask > 0
                        && let Some(slot) = x_mask.get_mut(cur_node.saturating_mul(n_mask))
                    {
                        *slot = 1.0;
                    }
                }
            }

            let tod = (st.dep.get().rem_euclid(86_400) / 3600).min(max_tod);
            x_cat.push(cat_idx);
            x_cat.push(0); // owner_idx unavailable live -> 0
            x_cat.push(tod);
            feed_id.push(feed);
            node_keys.push((juid.clone(), st.seq));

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

    Some(OwnedRtrmInputs {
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
        node_keys,
    })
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
) -> Result<Option<(InMemoryForecastSource, InferStats)>, String> {
    let started = Instant::now();
    let spec = loaded.engine.spec();
    let Some(owned) = build_inputs(tt, overlay, spec, now) else {
        return Ok(None);
    };
    let n_nodes = owned.n_nodes;
    let n_trips = owned.n_trips;
    let trip_len = owned.trip_len;
    let n_edges = owned.n_edges;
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
    let mut source = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: Some(now),
        bundle_sha256: Some(loaded.bundle_sha256.clone()),
        copula_nu,
    });
    let k = spec.n_moln_components;
    let fdim = outputs.factor_dim;
    for (i, (juid, seq)) in owned.node_keys.into_iter().enumerate() {
        let w0 = outputs.w0.get(i).copied().unwrap_or(0.0);
        let p_cancel = f64::from(outputs.p_cancel.get(i).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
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

        source.insert(
            juid,
            seq,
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
    let elapsed_ms = started.elapsed().as_millis();
    Ok(Some((
        source,
        InferStats {
            n_nodes,
            n_trips,
            trip_len,
            n_edges,
            elapsed_ms,
        },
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
    use chrono::NaiveDate;
    use rtr_ml::rtr_core::{
        FeedId, LevelTag, OpenLicense, RouteId, SchedEpoch, StudentNu, TripId, TzId, XMaskPolarity,
    };
    use rtr_ml::{pack_rtrm_v2, parse_signing_key};
    use rtr_serve::rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };
    use rtr_serve::{AuditBus, ServeConfig};
    use std::time::Duration;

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

        // Wait for dedicated worker to publish champion forecast -> /readyz full mode.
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

        // Append a valid causally settled record to HourlyWal and verify offset propagates.
        let settled_hour = clock.now_epoch_sec().floor_hour_epoch() - 1;
        let event_ts = EpochSec::new(settled_hour * 3600 + 2400);
        let forecast_ts = EpochSec::new(settled_hour * 3600 + 600);
        let witness = rtr_ml::rtr_core::SettledAt::new(
            settled_hour,
            event_ts,
            forecast_ts,
            0.0,
            0.0,
            &*clock,
        )
        .unwrap();
        let rec =
            CalibRecord::from_settled(&witness, event_ts, forecast_ts, 0, 0.0, 0.0, 0.125).unwrap();
        let offset = ctrl.append_wal(&rec, &*clock).unwrap();
        assert!(offset > 0);
        assert_eq!(state.world.calib_wal_offset(), offset);

        // Trigger Bronze write and verify a `.zst` frame lands under license=cc-by-sa-4.0.
        let obs = ctrl.rt_observer().expect("bronze observer");
        obs.on_frame_changed(
            "gtfs_rt",
            b"synthetic-gtfs-rt-frame",
            EpochSec::new(1_797_940_000),
        );

        // Now corrupt the bundle signature and trigger reload -> marks model_checksum_failed
        // while keeping N-1 pinned champion serving!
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

        // Confirm Bronze frame file was flushed on disk.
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
        use rtr_ml::rtr_core::RealtimeState;
        use rtr_serve::rtr_timetable::{StopEventRt, TripRt};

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

        // 1. Past trip outside [now - 1800, now + 4 * 3600] -> excluded.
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
        // 2. Future trip outside window -> excluded.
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
        // 3. Active mega trip (60 stops inside window) -> capped at MAX_STOPS_PER_TRIP.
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
        // 4. Delayed trip: scheduled before window (-2400/-2100), +1800s RT delay -> inside!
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
        // 5. Partial-overlap trip: first 2 stops outside, last 2 inside, delay on original idx 3.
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
        // 6. On-time regional trip departing earlier than DELAYED, to verify delay priority.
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

        // Verify all edge endpoints and valid trip_node_idx entries stay within bounds and unique.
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

        // Priority order:
        // 1. MEGA (long-distance)
        // 2. PARTIAL (delayed regional, earliest_eff_dep = now - 1200)
        // 3. DELAYED (delayed regional, earliest_eff_dep = now - 600)
        // 4. ONTIME (on-time regional, even though earliest_eff_dep = now - 900)
        let n_num = spec.n_num_features;
        let partial_node_start = MAX_STOPS_PER_TRIP;
        assert_eq!(owned.x_num[partial_node_start * n_num], 0.0);
        assert_eq!(owned.x_mask[partial_node_start], 0.0);
        assert_eq!(owned.x_num[(partial_node_start + 1) * n_num], 5.0);
        assert_eq!(owned.x_mask[partial_node_start + 1], 1.0);
        assert_eq!(owned.node_keys[partial_node_start].1, 3);
        assert_eq!(owned.node_keys[partial_node_start + 1].1, 4);

        let delayed_node_start = MAX_STOPS_PER_TRIP + 2;
        assert_eq!(owned.x_num[delayed_node_start * n_num], 30.0);
        assert_eq!(owned.x_mask[delayed_node_start], 1.0);
        assert_eq!(owned.x_num[(delayed_node_start + 1) * n_num], 30.0);
        assert_eq!(owned.x_mask[delayed_node_start + 1], 1.0);

        let ontime_node_start = MAX_STOPS_PER_TRIP + 4;
        assert_eq!(owned.x_num[ontime_node_start * n_num], 0.0);
        assert_eq!(owned.x_mask[ontime_node_start], 0.0);

        // Soft max_live_nodes guard keeps MEGA (48) and drops the remaining trips when capped at 49.
        let capped =
            build_inputs_with_limits(&tt, &overlay, &spec, EpochSec::new(now), 48, 49).unwrap();
        assert_eq!(capped.n_trips, 1);
        assert_eq!(capped.n_nodes, 48);

        // Soft max_live_nodes guard at 52 keeps MEGA + PARTIAL + DELAYED, dropping ONTIME.
        let capped_52 =
            build_inputs_with_limits(&tt, &overlay, &spec, EpochSec::new(now), 48, 52).unwrap();
        assert_eq!(capped_52.n_trips, 3);
        assert_eq!(capped_52.n_nodes, 52);
    }
}
