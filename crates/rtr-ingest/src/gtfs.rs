//! Fuzz-hardened GTFS static parser (zip archive or directory) building an
//! immutable [`Timetable`].
//!
//! # Key invariants
//! - Always load `fv_free` + `rv_free` together; FV-only input is rejected
//!   with [`IngestError::FvOnlyRejected`] unless
//!   [`IngestOptions::allow_single_feed_override`] is explicitly `true`.
//! - Per-stop [`TzId`] comes from `stop_timezone` -> `agency_timezone` ->
//!   `UTC`; `Europe/Berlin` is **never** hardcoded.
//! - Malformed rows (NaN/out-of-range coordinates, invalid times, short CSV
//!   rows) are counted in [`ParseReport`] and skipped safely — never panicking.
//! - `#![deny(clippy::indexing_slicing)]` is active across the entire crate.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{Datelike, NaiveDate, Weekday};
use csv::{ReaderBuilder, StringRecord};
use rtr_core::{
    AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, StopId, TripId,
    TzId,
};
use sha2::{Digest, Sha256};
use zip::ZipArchive;

use rtr_timetable::{
    BuildReport, LocationKind, RawCoupling, RawInterLevelEdge, RawLine, RawStop, RawTransfer,
    RawTrip, StopTime, Timetable, TimetableBuilder, TransferPolicy,
};

use crate::error::IngestError;
use crate::time::{parse_gtfs_time_sec, parse_tz, parse_yyyymmdd, resolve_gtfs_offset};

/// Upper bound on any single uncompressed GTFS entry or directory file (1 GiB).
const MAX_ENTRY_BYTES: u64 = 1024 * 1024 * 1024;
/// Upper bound on a compressed `.zip` archive file read from disk (1 GiB).
const MAX_ZIP_FILE_BYTES: u64 = 1024 * 1024 * 1024;

static EPOCH_TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Raw source of a single GTFS static feed.
#[derive(Debug, Clone)]
pub enum FeedSource {
    /// Directory containing `stops.txt`, `routes.txt`, `trips.txt`, `stop_times.txt`, etc.
    Directory(PathBuf),
    /// Path to a `.zip` archive.
    ZipPath(PathBuf),
    /// In-memory `.zip` bytes.
    ZipBytes(Vec<u8>),
}

/// Logical classification of a feed for FV-only safety checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedKind {
    /// Long-distance (`fv_free`).
    Fv,
    /// Regional (`rv_free`).
    Rv,
    /// Combined or other feed.
    Other,
}

impl FeedKind {
    pub fn infer_from_id(id: &FeedId) -> Self {
        let low = id.as_str().to_ascii_lowercase();
        if low == "fv" || low.starts_with("fv_") || low.contains("fernverkehr") {
            Self::Fv
        } else if low == "rv" || low.starts_with("rv_") || low.contains("regio") {
            Self::Rv
        } else {
            Self::Other
        }
    }
}

/// Specification for one feed to ingest.
#[derive(Debug, Clone)]
pub struct FeedInput {
    pub id: FeedId,
    pub license: OpenLicense,
    pub kind: FeedKind,
    pub source: FeedSource,
}

impl FeedInput {
    pub fn from_dir(id: FeedId, license: OpenLicense, path: impl Into<PathBuf>) -> Self {
        let kind = FeedKind::infer_from_id(&id);
        Self {
            id,
            license,
            kind,
            source: FeedSource::Directory(path.into()),
        }
    }

    pub fn from_zip(id: FeedId, license: OpenLicense, path: impl Into<PathBuf>) -> Self {
        let kind = FeedKind::infer_from_id(&id);
        Self {
            id,
            license,
            kind,
            source: FeedSource::ZipPath(path.into()),
        }
    }

    pub fn from_zip_bytes(id: FeedId, license: OpenLicense, bytes: Vec<u8>) -> Self {
        let kind = FeedKind::infer_from_id(&id);
        Self {
            id,
            license,
            kind,
            source: FeedSource::ZipBytes(bytes),
        }
    }
}

/// Options controlling multi-feed GTFS static ingestion.
#[derive(Debug, Clone)]
pub struct IngestOptions {
    /// Inclusive list of service dates to materialize.
    pub service_dates: Vec<NaiveDate>,
    /// Epoch assigned to all [`rtr_core::ClusterId`]s.
    pub cluster_epoch: ClusterEpoch,
    /// Transfer/clique radius policy (defaults to `150.0 m` cliques).
    pub policy: TransferPolicy,
    /// Explicit override permitting FV-only ingestion (defaults to `false`).
    pub allow_single_feed_override: bool,
    /// Optional explicit inter-level edges (e.g. from `levels.csv`).
    pub extra_inter_level: Vec<InterLevelCsvRow>,
    /// Optional explicit split/join couplings (*Flügelung* / *Vereinigung*).
    pub extra_couplings: Vec<RawCoupling>,
    /// Optional per-cluster minimum change time overrides keyed by anchor `StopId`.
    pub cluster_overrides: Vec<(StopId, u32)>,
    /// Optional explicit GTFS `agency_id` allowlist. When `Some`, only routes
    /// whose `agency_id` is present in this set are ingested.
    pub agency_allowlist: Option<HashSet<String>>,
    /// When `true`, retain only agencies matching the conservative
    /// [`is_db_rail_agency`] heuristic (defaults to `false`).
    pub db_rail_only: bool,
}

impl IngestOptions {
    pub fn for_date(date: NaiveDate) -> Self {
        Self {
            service_dates: vec![date],
            cluster_epoch: ClusterEpoch(1),
            policy: TransferPolicy::default(),
            allow_single_feed_override: false,
            extra_inter_level: Vec::new(),
            extra_couplings: Vec::new(),
            cluster_overrides: Vec::new(),
            agency_allowlist: None,
            db_rail_only: false,
        }
    }

    pub fn with_cluster_epoch(mut self, epoch: ClusterEpoch) -> Self {
        self.cluster_epoch = epoch;
        self
    }

    pub fn with_db_rail_only(mut self, enabled: bool) -> Self {
        self.db_rail_only = enabled;
        self
    }

    pub fn with_agency_allowlist(mut self, allowlist: HashSet<String>) -> Self {
        self.agency_allowlist = Some(allowlist);
        self
    }
}

/// Conservative heuristic matching Deutsche Bahn (DB) and known DB regional
/// rail subsidiaries by `agency_id` / `agency_name`.
///
/// NOTE: Prefer supplying an explicit [`IngestOptions::agency_allowlist`] for
/// strict contractual or regulatory filtering; feed agency naming varies across
/// DELFI/GTFS snapshots.
pub fn is_db_rail_agency(agency_id: &str, agency_name: &str) -> bool {
    let id = agency_id.trim().to_ascii_lowercase();
    if id == "db"
        || id.starts_with("db_")
        || id.starts_with("db-")
        || id == "80"
        || id == "0080"
        || id.contains("db_regio")
        || id.contains("db_fernverkehr")
        || id.contains("deutsche_bahn")
    {
        return true;
    }

    let name = agency_name.trim().to_lowercase();
    if name.is_empty() {
        return false;
    }
    if name == "db" || name.starts_with("db ") || name.starts_with("db-") {
        return true;
    }
    const DB_NAME_MARKERS: &[&str] = &[
        "deutsche bahn",
        "db fernverkehr",
        "db regio",
        "db zugbus",
        "db bahn",
        "süwex",
        "suwex",
        "suewex",
        "westfrankenbahn",
        "kurhessenbahn",
        "erzgebirgsbahn",
        "südostbayernbahn",
        "suedostbayernbahn",
        "oberweißbacher bergbahn",
        "oberweissbacher bergbahn",
        "regionalverkehr alb-bodensee",
        "s-bahn berlin",
        "s-bahn hamburg",
        "s-bahn münchen",
        "s-bahn muenchen",
        "s-bahn stuttgart",
        "s-bahn rhein-main",
        "s-bahn rhein-neckar",
        "s-bahn mitteldeutschland",
    ];
    DB_NAME_MARKERS.iter().any(|m| name.contains(m))
}

/// Loads a persisted [`ClusterEpoch`] from `path` (plain decimal `u32`).
///
/// Falls back to `ClusterEpoch(1)` if the file does not exist, cannot be read,
/// cannot be parsed, or contains `0`.
pub fn load_cluster_epoch(path: &Path) -> ClusterEpoch {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return ClusterEpoch(1);
    };
    match raw.trim().parse::<u32>() {
        Ok(v) if v >= 1 => ClusterEpoch(v),
        _ => ClusterEpoch(1),
    }
}

/// Atomically persists a [`ClusterEpoch`] to `path` (`tmp -> sync_all -> rename`).
pub fn save_cluster_epoch(path: &Path, epoch: ClusterEpoch) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("cluster_epoch");
    let pid = std::process::id();
    let nonce = EPOCH_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let ts_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!(".{file_name}.{pid}.{ts_nanos}.{nonce}.tmp"));

    let payload = format!("{}\n", epoch.get());
    let write_res = (|| -> std::io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(payload.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

/// Parsed row from an explicit inter-level edges CSV (`levels.csv`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterLevelCsvRow {
    pub from_stop_id: StopId,
    pub from_level: LevelTag,
    pub to_stop_id: StopId,
    pub to_level: LevelTag,
    pub walk_sec: u32,
    pub step_free: bool,
}

/// Counters of malformed/skipped rows encountered during parsing (never silent).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParseReport {
    pub bad_stop_rows: u64,
    pub bad_route_rows: u64,
    pub bad_calendar_rows: u64,
    pub bad_trip_rows: u64,
    pub bad_stop_time_rows: u64,
    pub bad_transfer_rows: u64,
    pub bad_level_rows: u64,
    pub build: BuildReport,
}

/// Parses an explicit inter-level CSV (`from_stop_id,from_level,to_stop_id,to_level,inter_level_walk_sec,step_free_accessible`).
pub fn parse_levels_csv(csv_text: &str) -> (Vec<InterLevelCsvRow>, u64) {
    let mut rows = Vec::new();
    let mut bad = 0u64;
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(csv_text.as_bytes());
    let Ok(headers) = rdr.headers().cloned() else {
        return (rows, 0);
    };
    let hmap = header_index(&headers);
    for rec in rdr.records() {
        let Ok(rec) = rec else {
            bad = bad.saturating_add(1);
            continue;
        };
        let from_raw = col(&rec, &hmap, "from_stop_id");
        let to_raw = col(&rec, &hmap, "to_stop_id");
        let walk_raw = col(&rec, &hmap, "inter_level_walk_sec");
        let (Ok(from_stop_id), Ok(to_stop_id), Ok(walk_sec)) = (
            StopId::new(from_raw),
            StopId::new(to_raw),
            walk_raw.trim().parse::<u32>(),
        ) else {
            bad = bad.saturating_add(1);
            continue;
        };
        let from_level = LevelTag::parse(None, Some(col(&rec, &hmap, "from_level")));
        let to_level = LevelTag::parse(None, Some(col(&rec, &hmap, "to_level")));
        let step_raw = col(&rec, &hmap, "step_free_accessible")
            .trim()
            .to_ascii_lowercase();
        let step_free = matches!(step_raw.as_str(), "true" | "1" | "yes");
        rows.push(InterLevelCsvRow {
            from_stop_id,
            from_level,
            to_stop_id,
            to_level,
            walk_sec,
            step_free,
        });
    }
    (rows, bad)
}

/// Loads `fv_free` + `rv_free` from a directory containing `fv_free.zip` +
/// `rv_free.zip` (or `fv_free/` + `rv_free/` subdirectories).
pub fn ingest_gtfs_pair_from_dir(
    dir: &Path,
    opts: &IngestOptions,
) -> Result<(Timetable, ParseReport), IngestError> {
    let fv_zip = dir.join("fv_free.zip");
    let rv_zip = dir.join("rv_free.zip");
    let fv_dir = dir.join("fv_free");
    let rv_dir = dir.join("rv_free");

    let fv_id = FeedId::new("fv_free").map_err(|e| IngestError::InvalidDate {
        value: e.to_string(),
    })?;
    let rv_id = FeedId::new("rv_free").map_err(|e| IngestError::InvalidDate {
        value: e.to_string(),
    })?;

    let fv_src = if fv_zip.is_file() {
        FeedSource::ZipPath(fv_zip)
    } else if fv_dir.is_dir() {
        FeedSource::Directory(fv_dir)
    } else {
        return Err(IngestError::MissingFile {
            feed: "fv_free".to_string(),
            file: "fv_free.zip or fv_free/".to_string(),
        });
    };

    let rv_src = if rv_zip.is_file() {
        FeedSource::ZipPath(rv_zip)
    } else if rv_dir.is_dir() {
        FeedSource::Directory(rv_dir)
    } else {
        return Err(IngestError::MissingFile {
            feed: "rv_free".to_string(),
            file: "rv_free.zip or rv_free/".to_string(),
        });
    };

    let inputs = vec![
        FeedInput {
            id: fv_id,
            license: OpenLicense::CcBy4,
            kind: FeedKind::Fv,
            source: fv_src,
        },
        FeedInput {
            id: rv_id,
            license: OpenLicense::CcBy4,
            kind: FeedKind::Rv,
            source: rv_src,
        },
    ];
    ingest_gtfs_feeds(&inputs, opts)
}

/// Ingests one or more GTFS feeds into an immutable [`Timetable`].
///
/// Refuses FV-only inputs unless `opts.allow_single_feed_override` is `true`.
pub fn ingest_gtfs_feeds(
    feeds: &[FeedInput],
    opts: &IngestOptions,
) -> Result<(Timetable, ParseReport), IngestError> {
    if feeds.is_empty() {
        return Err(IngestError::NoFeeds);
    }
    let has_fv = feeds.iter().any(|f| f.kind == FeedKind::Fv);
    let has_rv = feeds.iter().any(|f| f.kind == FeedKind::Rv);
    if has_fv && !has_rv && !opts.allow_single_feed_override {
        return Err(IngestError::FvOnlyRejected);
    }

    let mut report = ParseReport::default();
    let mut builder = TimetableBuilder::new(opts.cluster_epoch, opts.policy.clone());

    // Keep track of per-feed parsed inter-level / transfer stop id pairs until all stops exist.
    let mut pending_transfers: Vec<(StopId, StopId, u32)> = Vec::new();
    let mut pending_levels: Vec<InterLevelCsvRow> = opts.extra_inter_level.clone();

    for feed_in in feeds {
        let mut reader = FeedReader::open(&feed_in.id, &feed_in.source)?;
        let content_sha256 = reader.content_sha256.clone();

        // 1. Optional feed_info.txt for version string.
        let feed_version = reader.read_optional("feed_info.txt")?.and_then(|bytes| {
            let mut rdr = ReaderBuilder::new()
                .has_headers(true)
                .flexible(true)
                .from_reader(bytes.as_slice());
            let headers = rdr.headers().ok()?.clone();
            let hmap = header_index(&headers);
            let rec = rdr.records().next()?.ok()?;
            let v = col(&rec, &hmap, "feed_version").trim();
            (!v.is_empty()).then(|| v.to_string())
        });

        let feed_idx = builder.add_feed(
            feed_in.id.clone(),
            feed_in.license,
            feed_version,
            content_sha256,
        )?;

        // 2. agency.txt -> agency_id -> TzId + agency_name (NO hardcoded Europe/Berlin).
        let (agency_tz_map, agency_name_map, default_feed_tz) =
            parse_agencies(&mut reader, &feed_in.id)?;

        // 3. calendar.txt + calendar_dates.txt -> service_id -> Vec<NaiveDate>.
        let (active_services, bad_cal) =
            parse_calendars(&mut reader, &feed_in.id, &opts.service_dates)?;
        report.bad_calendar_rows = report.bad_calendar_rows.saturating_add(bad_cal);

        // 4. routes.txt -> route_id -> (line_key, tz_id, short_name, service_class).
        let (route_meta, filtered_route_ids, bad_routes) = parse_routes(
            &mut reader,
            &feed_in.id,
            feed_idx,
            feed_in.kind,
            &agency_tz_map,
            &agency_name_map,
            &default_feed_tz,
            opts.agency_allowlist.as_ref(),
            opts.db_rail_only,
            &mut builder,
        )?;
        report.bad_route_rows = report.bad_route_rows.saturating_add(bad_routes);

        // 5. stops.txt -> stop_id -> (builder_key, tz_id).
        let (stop_keys, stop_tzs, bad_stops) = parse_stops(
            &mut reader,
            &feed_in.id,
            feed_idx,
            &default_feed_tz,
            &mut builder,
        )?;
        report.bad_stop_rows = report.bad_stop_rows.saturating_add(bad_stops);

        // 6. Optional transfers.txt (type 2 with min_transfer_time).
        let (mut feed_transfers, bad_tr) = parse_transfers(&mut reader)?;
        report.bad_transfer_rows = report.bad_transfer_rows.saturating_add(bad_tr);
        pending_transfers.append(&mut feed_transfers);

        // 7. Optional levels.csv inside the feed archive (non-standard extension).
        if let Some(level_bytes) = reader.read_optional("levels.csv")? {
            match std::str::from_utf8(&level_bytes) {
                Ok(text) => {
                    let (mut extra, bad_lv) = parse_levels_csv(text);
                    report.bad_level_rows = report.bad_level_rows.saturating_add(bad_lv);
                    pending_levels.append(&mut extra);
                }
                Err(_) => {
                    report.bad_level_rows = report.bad_level_rows.saturating_add(1);
                }
            }
        }

        // 8. trips.txt -> active trips only.
        let (active_trips, bad_trips) = parse_trips(
            &mut reader,
            &feed_in.id,
            &route_meta,
            &filtered_route_ids,
            &active_services,
        )?;
        report.bad_trip_rows = report.bad_trip_rows.saturating_add(bad_trips);

        // 9. stop_times.txt -> stream rows into active trips, resolving DST per stop TzId.
        let mut trip_stop_times: RawStopTimeMap = HashMap::new();
        let bad_st = parse_stop_times(
            &mut reader,
            &feed_in.id,
            &active_trips,
            &stop_keys,
            &mut trip_stop_times,
        )?;
        report.bad_stop_time_rows = report.bad_stop_time_rows.saturating_add(bad_st);

        // Cache parsed chrono_tz::Tz values so resolution is fast on 1M+ rows.
        let mut tz_cache: HashMap<TzId, chrono_tz::Tz> = HashMap::new();
        let default_chrono_tz = parse_tz(&default_feed_tz)?;
        tz_cache.insert(default_feed_tz.clone(), default_chrono_tz);

        for (at_idx, at) in active_trips.iter().enumerate() {
            let Some(raw_rows) = trip_stop_times.remove(&at_idx) else {
                continue;
            };
            let Some(dates) = active_services.get(&at.service_id) else {
                continue;
            };
            let Some(rm) = route_meta.get(&at.route_id) else {
                continue;
            };
            for &service_date in dates {
                let mut resolved: Vec<(u32, StopTime)> = Vec::with_capacity(raw_rows.len());
                let mut ok = true;
                for (skey, arr_off, dep_off, seq, pickup, drop_off) in &raw_rows {
                    let (Some(arr_sec), Some(dep_sec)) = (*arr_off, *dep_off) else {
                        ok = false;
                        break;
                    };
                    let st_tz_id = stop_tzs.get(skey).unwrap_or(&rm.tz);
                    let tz = match tz_cache.get(st_tz_id) {
                        Some(&cached) => cached,
                        None => match parse_tz(st_tz_id) {
                            Ok(parsed) => {
                                tz_cache.insert(st_tz_id.clone(), parsed);
                                parsed
                            }
                            Err(_) => default_chrono_tz,
                        },
                    };
                    let Some(arr) = resolve_gtfs_offset(service_date, tz, arr_sec) else {
                        ok = false;
                        break;
                    };
                    let Some(dep) = resolve_gtfs_offset(service_date, tz, dep_sec) else {
                        ok = false;
                        break;
                    };
                    resolved.push((
                        *skey,
                        StopTime {
                            arr,
                            dep,
                            seq: *seq,
                            pickup: *pickup,
                            drop_off: *drop_off,
                        },
                    ));
                }
                if !ok {
                    report.bad_stop_time_rows = report.bad_stop_time_rows.saturating_add(1);
                    continue;
                }
                builder.add_trip(RawTrip {
                    feed: feed_idx,
                    line_key: rm.line_key,
                    id: at.trip_id.clone(),
                    service_date,
                    short_name: at.short_name.clone(),
                    headsign: at.headsign.clone(),
                    direction_id: at.direction_id,
                    block_id: at.block_id.clone(),
                    stop_times: resolved,
                });
            }
        }
    }

    // Wire transfers, explicit vertical inter-level edges, overrides, and couplings.
    for (from_id, to_id, sec) in pending_transfers {
        if let (Some(from), Some(to)) = (
            builder.find_stop_key(&from_id),
            builder.find_stop_key(&to_id),
        ) {
            builder.add_transfer(RawTransfer {
                from,
                to,
                min_transfer_sec: sec,
            });
        }
    }
    for row in pending_levels {
        if let (Some(from), Some(to)) = (
            builder.find_stop_key(&row.from_stop_id),
            builder.find_stop_key(&row.to_stop_id),
        ) {
            builder.add_inter_level_edge(RawInterLevelEdge {
                from,
                to,
                walk_sec: row.walk_sec,
                step_free: row.step_free,
            });
        }
    }
    for (anchor, sec) in &opts.cluster_overrides {
        builder.set_cluster_override_sec(anchor.clone(), *sec);
    }
    for c in &opts.extra_couplings {
        builder.add_coupling(c.clone());
    }

    let tt = builder.build()?;
    report.build = tt.build_report().clone();
    Ok((tt, report))
}

// ---- Feed reader abstraction (zip or directory) --------------------------

fn read_bounded<R: Read>(
    reader: R,
    max_bytes: u64,
    feed: &str,
    file: &str,
) -> Result<Vec<u8>, IngestError> {
    let mut buf = Vec::new();
    reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| IngestError::InvalidZip {
            feed: feed.to_string(),
            reason: format!("{file}: {e}"),
        })?;
    if (buf.len() as u64) > max_bytes {
        return Err(IngestError::InvalidZip {
            feed: feed.to_string(),
            reason: format!("{file}: size exceeds {max_bytes} bytes limit"),
        });
    }
    Ok(buf)
}

enum FeedBackend {
    Dir(PathBuf),
    Zip(ZipArchive<Cursor<Vec<u8>>>),
}

struct FeedReader {
    feed_id: String,
    backend: FeedBackend,
    content_sha256: String,
}

impl FeedReader {
    fn open(id: &FeedId, source: &FeedSource) -> Result<Self, IngestError> {
        match source {
            FeedSource::Directory(path) => {
                let mut hasher = Sha256::new();
                if let Ok(entries) = std::fs::read_dir(path) {
                    let mut names: Vec<PathBuf> = entries
                        .filter_map(Result::ok)
                        .map(|e| e.path())
                        .filter(|p| p.is_file())
                        .collect();
                    names.sort();
                    for p in names {
                        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                            hasher.update(name.as_bytes());
                            hasher.update(b"\0");
                        }
                        if let Ok(mut f) = File::open(&p) {
                            let _ = std::io::copy(&mut f, &mut hasher);
                        }
                    }
                }
                Ok(Self {
                    feed_id: id.as_str().to_string(),
                    backend: FeedBackend::Dir(path.clone()),
                    content_sha256: hex::encode(hasher.finalize()),
                })
            }
            FeedSource::ZipPath(path) => {
                let f = File::open(path)?;
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("archive.zip");
                let bytes = read_bounded(f, MAX_ZIP_FILE_BYTES, id.as_str(), name)?;
                Self::from_zip_bytes(id, bytes)
            }
            FeedSource::ZipBytes(bytes) => Self::from_zip_bytes(id, bytes.clone()),
        }
    }

    fn from_zip_bytes(id: &FeedId, bytes: Vec<u8>) -> Result<Self, IngestError> {
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let content_sha256 = hex::encode(hasher.finalize());
        // Parse the zip central directory once and keep the archive handle open.
        let cursor = Cursor::new(bytes);
        let archive = ZipArchive::new(cursor).map_err(|e| IngestError::InvalidZip {
            feed: id.as_str().to_string(),
            reason: e.to_string(),
        })?;
        Ok(Self {
            feed_id: id.as_str().to_string(),
            backend: FeedBackend::Zip(archive),
            content_sha256,
        })
    }

    fn read_optional(&mut self, file: &str) -> Result<Option<Vec<u8>>, IngestError> {
        self.read_optional_with_limit(file, MAX_ENTRY_BYTES)
    }

    fn read_optional_with_limit(
        &mut self,
        file: &str,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, IngestError> {
        match &mut self.backend {
            FeedBackend::Dir(dir) => {
                let path = dir.join(file);
                if !path.is_file() {
                    return Ok(None);
                }
                let f = File::open(&path)?;
                let buf = read_bounded(f, max_bytes, &self.feed_id, file)?;
                Ok(Some(buf))
            }
            FeedBackend::Zip(archive) => {
                let entry = match archive.by_name(file) {
                    Ok(e) => e,
                    Err(zip::result::ZipError::FileNotFound) => return Ok(None),
                    Err(e) => {
                        return Err(IngestError::InvalidZip {
                            feed: self.feed_id.clone(),
                            reason: format!("{file}: {e}"),
                        });
                    }
                };
                let buf = read_bounded(entry, max_bytes, &self.feed_id, file)?;
                Ok(Some(buf))
            }
        }
    }

    fn read_required(&mut self, file: &str) -> Result<Vec<u8>, IngestError> {
        self.read_optional(file)?
            .ok_or_else(|| IngestError::MissingFile {
                feed: self.feed_id.clone(),
                file: file.to_string(),
            })
    }
}

// ---- CSV helpers (zero indexing/slicing) ---------------------------------

fn header_index(headers: &StringRecord) -> HashMap<String, usize> {
    headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.trim().trim_start_matches('\u{feff}').to_string(), i))
        .collect()
}

fn col<'a>(rec: &'a StringRecord, hmap: &HashMap<String, usize>, name: &str) -> &'a str {
    hmap.get(name)
        .and_then(|&i| rec.get(i))
        .unwrap_or("")
        .trim()
}

#[allow(clippy::type_complexity)]
fn parse_agencies(
    reader: &mut FeedReader,
    feed_id: &FeedId,
) -> Result<(HashMap<String, TzId>, HashMap<String, String>, TzId), IngestError> {
    let mut map: HashMap<String, TzId> = HashMap::new();
    let mut names: HashMap<String, String> = HashMap::new();
    let mut default_tz: Option<TzId> = None;
    if let Some(bytes) = reader.read_optional("agency.txt")? {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .from_reader(bytes.as_slice());
        let headers = rdr
            .headers()
            .map_err(|e| IngestError::Csv {
                feed: feed_id.as_str().to_string(),
                file: "agency.txt".to_string(),
                reason: e.to_string(),
            })?
            .clone();
        let hmap = header_index(&headers);
        for rec in rdr.records() {
            let rec = rec.map_err(|e| IngestError::Csv {
                feed: feed_id.as_str().to_string(),
                file: "agency.txt".to_string(),
                reason: e.to_string(),
            })?;
            let aid = col(&rec, &hmap, "agency_id");
            let aname = col(&rec, &hmap, "agency_name");
            if !aid.is_empty() && !aname.is_empty() {
                names.insert(aid.to_string(), aname.to_string());
            }
            let tz_raw = col(&rec, &hmap, "agency_timezone");
            let Ok(tz_id) = TzId::new(tz_raw) else {
                continue;
            };
            if parse_tz(&tz_id).is_err() {
                continue;
            }
            if default_tz.is_none() {
                default_tz = Some(tz_id.clone());
            }
            if !aid.is_empty() {
                map.insert(aid.to_string(), tz_id);
            }
        }
    }
    let fallback = match default_tz {
        Some(tz) => tz,
        None => TzId::new("UTC").map_err(|_| IngestError::InvalidTimezone {
            tz: "UTC".to_string(),
            reason: "failed to construct fallback UTC TzId".to_string(),
        })?,
    };
    Ok((map, names, fallback))
}

fn parse_calendars(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    target_dates: &[NaiveDate],
) -> Result<(HashMap<String, Vec<NaiveDate>>, u64), IngestError> {
    let mut active: HashMap<String, HashSet<NaiveDate>> = HashMap::new();
    let mut bad = 0u64;

    if let Some(bytes) = reader.read_optional("calendar.txt")? {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .from_reader(bytes.as_slice());
        if let Ok(headers) = rdr.headers().cloned() {
            let hmap = header_index(&headers);
            for rec in rdr.records() {
                let Ok(rec) = rec else {
                    bad = bad.saturating_add(1);
                    continue;
                };
                let sid = col(&rec, &hmap, "service_id");
                let (Some(start), Some(end)) = (
                    parse_yyyymmdd(col(&rec, &hmap, "start_date")),
                    parse_yyyymmdd(col(&rec, &hmap, "end_date")),
                ) else {
                    bad = bad.saturating_add(1);
                    continue;
                };
                if sid.is_empty() {
                    bad = bad.saturating_add(1);
                    continue;
                }
                let mon = col(&rec, &hmap, "monday") == "1";
                let tue = col(&rec, &hmap, "tuesday") == "1";
                let wed = col(&rec, &hmap, "wednesday") == "1";
                let thu = col(&rec, &hmap, "thursday") == "1";
                let fri = col(&rec, &hmap, "friday") == "1";
                let sat = col(&rec, &hmap, "saturday") == "1";
                let sun = col(&rec, &hmap, "sunday") == "1";
                for &d in target_dates {
                    if d < start || d > end {
                        continue;
                    }
                    let on = match d.weekday() {
                        Weekday::Mon => mon,
                        Weekday::Tue => tue,
                        Weekday::Wed => wed,
                        Weekday::Thu => thu,
                        Weekday::Fri => fri,
                        Weekday::Sat => sat,
                        Weekday::Sun => sun,
                    };
                    if on {
                        active.entry(sid.to_string()).or_default().insert(d);
                    }
                }
            }
        }
    }

    if let Some(bytes) = reader.read_optional("calendar_dates.txt")? {
        let target_set: HashSet<NaiveDate> = target_dates.iter().copied().collect();
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .from_reader(bytes.as_slice());
        if let Ok(headers) = rdr.headers().cloned() {
            let hmap = header_index(&headers);
            for rec in rdr.records() {
                let Ok(rec) = rec else {
                    bad = bad.saturating_add(1);
                    continue;
                };
                let sid = col(&rec, &hmap, "service_id");
                let Some(d) = parse_yyyymmdd(col(&rec, &hmap, "date")) else {
                    bad = bad.saturating_add(1);
                    continue;
                };
                if sid.is_empty() || !target_set.contains(&d) {
                    continue;
                }
                match col(&rec, &hmap, "exception_type") {
                    "1" => {
                        active.entry(sid.to_string()).or_default().insert(d);
                    }
                    "2" => {
                        if let Some(set) = active.get_mut(sid) {
                            set.remove(&d);
                        }
                    }
                    _ => {
                        bad = bad.saturating_add(1);
                    }
                }
            }
        }
    }

    let _ = feed_id;
    let out = active
        .into_iter()
        .filter_map(|(sid, dates)| {
            if dates.is_empty() {
                None
            } else {
                let mut v: Vec<NaiveDate> = dates.into_iter().collect();
                v.sort();
                Some((sid, v))
            }
        })
        .collect();
    Ok((out, bad))
}

struct RouteMeta {
    line_key: u32,
    tz: TzId,
    short_name: String,
}

/// Shared short-name classifier used by both static GTFS ingestion and
/// GTFS-RT `ADDED`/`DUPLICATED` signature inference.
pub(crate) fn classify_service_class_from_short_name(route_short: &str) -> Option<(String, bool)> {
    let up = route_short.trim().to_ascii_uppercase();
    for prefix in [
        "ICE", "ECE", "IC", "EC", "NJ", "EN", "TGV", "THY", "EST", "FLX", "RJX", "RJ", "WB", "IRX",
    ] {
        if up.starts_with(prefix) {
            return Some((prefix.to_string(), true));
        }
    }
    for prefix in ["IRE", "RE", "RB", "MEX", "FEX", "SX", "TER", "R"] {
        if up.starts_with(prefix)
            && up
                .as_bytes()
                .get(prefix.len())
                .is_none_or(|b| !b.is_ascii_alphabetic())
        {
            return Some((prefix.to_string(), false));
        }
    }
    if up.starts_with('S') && up.as_bytes().get(1).is_some_and(|b| b.is_ascii_digit()) {
        return Some(("S".to_string(), false));
    }
    None
}

fn classify_service_class(
    feed_kind: FeedKind,
    route_short: &str,
    route_type: u16,
) -> (String, bool) {
    if let Some(res) = classify_service_class_from_short_name(route_short) {
        return res;
    }
    match route_type {
        101 | 102 => ("ICE".to_string(), true),
        106 => ("RE".to_string(), false),
        109 => ("S".to_string(), false),
        3 | 700..=716 => ("BUS".to_string(), false),
        _ if feed_kind == FeedKind::Fv => ("FV".to_string(), true),
        _ => ("REG".to_string(), false),
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn parse_routes(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    feed_idx: rtr_timetable::FeedIdx,
    feed_kind: FeedKind,
    agency_tz: &HashMap<String, TzId>,
    agency_names: &HashMap<String, String>,
    default_tz: &TzId,
    agency_allowlist: Option<&HashSet<String>>,
    db_rail_only: bool,
    builder: &mut TimetableBuilder,
) -> Result<(HashMap<String, RouteMeta>, HashSet<String>, u64), IngestError> {
    let bytes = reader.read_required("routes.txt")?;
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(bytes.as_slice());
    let headers = rdr
        .headers()
        .map_err(|e| IngestError::Csv {
            feed: feed_id.as_str().to_string(),
            file: "routes.txt".to_string(),
            reason: e.to_string(),
        })?
        .clone();
    let hmap = header_index(&headers);
    let mut out = HashMap::new();
    let mut filtered_routes = HashSet::new();
    let mut bad = 0u64;

    for rec in rdr.records() {
        let Ok(rec) = rec else {
            bad = bad.saturating_add(1);
            continue;
        };
        let Ok(rid) = RouteId::new(col(&rec, &hmap, "route_id")) else {
            bad = bad.saturating_add(1);
            continue;
        };
        let agency_raw = col(&rec, &hmap, "agency_id");
        let agency_name = agency_names
            .get(agency_raw)
            .map(String::as_str)
            .unwrap_or("");
        if let Some(allow) = agency_allowlist
            && !allow.contains(agency_raw)
        {
            filtered_routes.insert(rid.as_str().to_string());
            continue;
        }
        if db_rail_only && !is_db_rail_agency(agency_raw, agency_name) {
            filtered_routes.insert(rid.as_str().to_string());
            continue;
        }
        let agency = AgencyId::new(agency_raw).ok();
        let operator_uid = agency
            .as_ref()
            .and_then(|a| OperatorUid::from_parts(feed_id, a).ok());
        let tz = agency_tz
            .get(agency_raw)
            .cloned()
            .unwrap_or_else(|| default_tz.clone());
        let short_name = col(&rec, &hmap, "route_short_name").to_string();
        let long_name = col(&rec, &hmap, "route_long_name").to_string();
        let route_type = col(&rec, &hmap, "route_type").parse::<u16>().unwrap_or(2);
        let (service_class, is_long_distance) =
            classify_service_class(feed_kind, &short_name, route_type);
        let line_key = builder.add_line(RawLine {
            feed: feed_idx,
            id: rid.clone(),
            agency,
            agency_name: (!agency_name.trim().is_empty()).then(|| agency_name.trim().to_string()),
            operator_uid,
            short_name: short_name.clone(),
            long_name,
            route_type,
            service_class,
            is_long_distance,
        })?;
        out.insert(
            rid.as_str().to_string(),
            RouteMeta {
                line_key,
                tz,
                short_name,
            },
        );
    }
    Ok((out, filtered_routes, bad))
}

#[allow(clippy::type_complexity)]
fn parse_stops(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    feed_idx: rtr_timetable::FeedIdx,
    default_tz: &TzId,
    builder: &mut TimetableBuilder,
) -> Result<(HashMap<String, u32>, HashMap<u32, TzId>, u64), IngestError> {
    let bytes = reader.read_required("stops.txt")?;
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(bytes.as_slice());
    let headers = rdr
        .headers()
        .map_err(|e| IngestError::Csv {
            feed: feed_id.as_str().to_string(),
            file: "stops.txt".to_string(),
            reason: e.to_string(),
        })?
        .clone();
    let hmap = header_index(&headers);
    let mut keys: HashMap<String, u32> = HashMap::new();
    let mut tzs: HashMap<u32, TzId> = HashMap::new();
    let mut bad = 0u64;

    for rec in rdr.records() {
        let Ok(rec) = rec else {
            bad = bad.saturating_add(1);
            continue;
        };
        let Ok(sid) = StopId::new(col(&rec, &hmap, "stop_id")) else {
            bad = bad.saturating_add(1);
            continue;
        };
        let lat = match col(&rec, &hmap, "stop_lat").parse::<f64>() {
            Ok(v) if v.is_finite() && (-90.0..=90.0).contains(&v) => v,
            _ => {
                bad = bad.saturating_add(1);
                continue;
            }
        };
        let lon = match col(&rec, &hmap, "stop_lon").parse::<f64>() {
            Ok(v) if v.is_finite() && (-180.0..=180.0).contains(&v) => v,
            _ => {
                bad = bad.saturating_add(1);
                continue;
            }
        };
        let name = col(&rec, &hmap, "stop_name").to_string();
        let kind = LocationKind::from_gtfs(col(&rec, &hmap, "location_type"))
            .unwrap_or(LocationKind::Platform);
        let parent_id = StopId::new(col(&rec, &hmap, "parent_station")).ok();
        let explicit_tz = TzId::new(col(&rec, &hmap, "stop_timezone"))
            .ok()
            .filter(|t| parse_tz(t).is_ok());
        let tz_for_stop = explicit_tz.clone().unwrap_or_else(|| default_tz.clone());
        let level_col = col(&rec, &hmap, "level_id");
        let level = LevelTag::parse(Some(&name), (!level_col.is_empty()).then_some(level_col));
        let platform_code = {
            let p = col(&rec, &hmap, "platform_code");
            (!p.is_empty()).then(|| p.to_string())
        };
        let global_ref = {
            let c = col(&rec, &hmap, "stop_code");
            (!c.is_empty() && (c.contains(':') || c.bytes().all(|b| b.is_ascii_digit())))
                .then(|| c.to_string())
        };

        let key = builder.add_stop(RawStop {
            feed: feed_idx,
            id: sid.clone(),
            name,
            lat,
            lon,
            kind,
            parent_id,
            tz: tz_for_stop,
            level,
            platform_code,
            global_ref,
        })?;
        keys.insert(sid.as_str().to_string(), key);
        // Only record explicit stop_timezone so blank values fall back to the
        // serving route's agency_timezone (`rm.tz`) rather than the first agency.
        if let Some(t) = explicit_tz {
            tzs.insert(key, t);
        }
    }
    Ok((keys, tzs, bad))
}

type RawStopTimeRow = (u32, Option<i64>, Option<i64>, u32, bool, bool);
type RawStopTimeMap = HashMap<usize, Vec<RawStopTimeRow>>;
type RawTransferRow = (StopId, StopId, u32);

fn parse_transfers(reader: &mut FeedReader) -> Result<(Vec<RawTransferRow>, u64), IngestError> {
    let Some(bytes) = reader.read_optional("transfers.txt")? else {
        return Ok((Vec::new(), 0));
    };
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(bytes.as_slice());
    let Ok(headers) = rdr.headers().cloned() else {
        return Ok((Vec::new(), 0));
    };
    let hmap = header_index(&headers);
    let mut out = Vec::new();
    let mut bad = 0u64;
    for rec in rdr.records() {
        let Ok(rec) = rec else {
            bad = bad.saturating_add(1);
            continue;
        };
        // Per GTFS spec, blank/empty transfer_type defaults to 0 (recommended), not 2.
        let tt_raw = col(&rec, &hmap, "transfer_type");
        let tt = if tt_raw.is_empty() { "0" } else { tt_raw };
        if tt != "2" {
            continue;
        }
        let (Ok(from), Ok(to), Ok(sec)) = (
            StopId::new(col(&rec, &hmap, "from_stop_id")),
            StopId::new(col(&rec, &hmap, "to_stop_id")),
            col(&rec, &hmap, "min_transfer_time").parse::<u32>(),
        ) else {
            bad = bad.saturating_add(1);
            continue;
        };
        out.push((from, to, sec));
    }
    Ok((out, bad))
}

struct ActiveTrip {
    trip_id: TripId,
    route_id: String,
    service_id: String,
    short_name: String,
    headsign: String,
    direction_id: Option<u8>,
    block_id: Option<String>,
}

fn parse_trips(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    route_meta: &HashMap<String, RouteMeta>,
    filtered_routes: &HashSet<String>,
    active_services: &HashMap<String, Vec<NaiveDate>>,
) -> Result<(Vec<ActiveTrip>, u64), IngestError> {
    let bytes = reader.read_required("trips.txt")?;
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(bytes.as_slice());
    let headers = rdr
        .headers()
        .map_err(|e| IngestError::Csv {
            feed: feed_id.as_str().to_string(),
            file: "trips.txt".to_string(),
            reason: e.to_string(),
        })?
        .clone();
    let hmap = header_index(&headers);
    let mut out = Vec::new();
    let mut bad = 0u64;

    for rec in rdr.records() {
        let Ok(rec) = rec else {
            bad = bad.saturating_add(1);
            continue;
        };
        let route_id = col(&rec, &hmap, "route_id");
        let service_id = col(&rec, &hmap, "service_id");
        let Ok(trip_id) = TripId::new(col(&rec, &hmap, "trip_id")) else {
            bad = bad.saturating_add(1);
            continue;
        };
        let Some(rm) = route_meta.get(route_id) else {
            if !filtered_routes.contains(route_id) {
                bad = bad.saturating_add(1);
            }
            continue;
        };
        if !active_services.contains_key(service_id) {
            continue;
        }
        let tsn = col(&rec, &hmap, "trip_short_name");
        let short_name = if !tsn.is_empty() {
            tsn.to_string()
        } else {
            rm.short_name.clone()
        };
        let headsign = col(&rec, &hmap, "trip_headsign").to_string();
        let direction_id = col(&rec, &hmap, "direction_id").parse::<u8>().ok();
        let block_id = {
            let b = col(&rec, &hmap, "block_id");
            (!b.is_empty()).then(|| b.to_string())
        };
        out.push(ActiveTrip {
            trip_id,
            route_id: route_id.to_string(),
            service_id: service_id.to_string(),
            short_name,
            headsign,
            direction_id,
            block_id,
        });
    }
    Ok((out, bad))
}

fn parse_stop_times(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    active_trips: &[ActiveTrip],
    stop_keys: &HashMap<String, u32>,
    out: &mut RawStopTimeMap,
) -> Result<u64, IngestError> {
    let mut trip_idx_map: HashMap<&str, usize> = HashMap::with_capacity(active_trips.len());
    for (i, at) in active_trips.iter().enumerate() {
        trip_idx_map.insert(at.trip_id.as_str(), i);
    }

    let bytes = reader.read_required("stop_times.txt")?;
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(bytes.as_slice());
    let headers = rdr
        .headers()
        .map_err(|e| IngestError::Csv {
            feed: feed_id.as_str().to_string(),
            file: "stop_times.txt".to_string(),
            reason: e.to_string(),
        })?
        .clone();
    let hmap = header_index(&headers);
    let mut bad = 0u64;

    for rec in rdr.records() {
        let Ok(rec) = rec else {
            bad = bad.saturating_add(1);
            continue;
        };
        let tid = col(&rec, &hmap, "trip_id");
        let Some(&at_idx) = trip_idx_map.get(tid) else {
            continue;
        };
        let Some(&skey) = stop_keys.get(col(&rec, &hmap, "stop_id")) else {
            bad = bad.saturating_add(1);
            continue;
        };
        let Ok(seq) = col(&rec, &hmap, "stop_sequence").parse::<u32>() else {
            bad = bad.saturating_add(1);
            continue;
        };
        let arr_raw = col(&rec, &hmap, "arrival_time");
        let dep_raw = col(&rec, &hmap, "departure_time");
        if arr_raw.is_empty() && dep_raw.is_empty() {
            bad = bad.saturating_add(1);
            continue;
        }
        let arr_off = if arr_raw.is_empty() {
            parse_gtfs_time_sec(dep_raw)
        } else {
            parse_gtfs_time_sec(arr_raw)
        };
        let dep_off = if dep_raw.is_empty() {
            parse_gtfs_time_sec(arr_raw)
        } else {
            parse_gtfs_time_sec(dep_raw)
        };
        let pickup = col(&rec, &hmap, "pickup_type") != "1";
        let drop_off = col(&rec, &hmap, "drop_off_type") != "1";
        out.entry(at_idx)
            .or_default()
            .push((skey, arr_off, dep_off, seq, pickup, drop_off));
    }
    Ok(bad)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn read_bounded_rejects_oversized_zip_entry() {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            zw.start_file("stops.txt", opts).unwrap();
            zw.write_all(&vec![b'A'; 4096]).unwrap();
            zw.finish().unwrap();
        }
        let zip_bytes = cursor.into_inner();
        let fid = FeedId::new("bomb").unwrap();
        let mut reader = FeedReader::from_zip_bytes(&fid, zip_bytes).unwrap();
        // Succeeds under generous cap.
        let ok = reader
            .read_optional_with_limit("stops.txt", 4096)
            .unwrap()
            .unwrap();
        assert_eq!(ok.len(), 4096);
        // Fails cleanly with InvalidZip when uncompressed payload exceeds cap.
        let err = reader
            .read_optional_with_limit("stops.txt", 1024)
            .unwrap_err();
        assert!(matches!(err, IngestError::InvalidZip { .. }));
    }

    #[test]
    fn blank_stop_tz_uses_route_agency_tz_and_empty_transfer_type_is_zero() {
        let tmp = std::env::temp_dir().join(format!("rtr_gtfs_tz_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("agency.txt"),
            "agency_id,agency_timezone\nA_DE,Europe/Berlin\nA_UK,Europe/London\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("calendar.txt"),
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nD,1,1,1,1,1,1,1,20260101,20261231\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("stops.txt"),
            "stop_id,stop_name,stop_lat,stop_lon,location_type,stop_timezone\nS1,Start,51.5,-0.1,0,\nS2,End,51.6,-0.1,0,\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("routes.txt"),
            "route_id,agency_id,route_short_name,route_type\nR_UK,A_UK,RE1,106\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("trips.txt"),
            "route_id,service_id,trip_id\nR_UK,D,T_UK\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("stop_times.txt"),
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT_UK,10:00:00,10:00:00,S1,1\nT_UK,11:00:00,11:00:00,S2,2\n",
        )
        .unwrap();
        // Empty transfer_type defaults to 0 (NOT type 2 min_transfer_time).
        std::fs::write(
            tmp.join("transfers.txt"),
            "from_stop_id,to_stop_id,transfer_type,min_transfer_time\nS1,S2,,999\n",
        )
        .unwrap();
        // Invalid UTF-8 in levels.csv must be counted in bad_level_rows.
        std::fs::write(tmp.join("levels.csv"), [0xFFu8, 0xFE, 0xFD]).unwrap();

        let date = NaiveDate::from_ymd_opt(2026, 6, 15).unwrap(); // BST = UTC+1, CEST = UTC+2
        let mut opts = IngestOptions::for_date(date);
        opts.allow_single_feed_override = true;
        let feed = FeedInput::from_dir(FeedId::new("rv_test").unwrap(), OpenLicense::CcBy4, &tmp);
        let (tt, report) = ingest_gtfs_feeds(&[feed], &opts).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);

        let tidx = tt.trip_idx(&TripId::new("T_UK").unwrap(), date).unwrap();
        let dep = tt.stop_time(tidx, 0).unwrap().dep;
        // 10:00:00 Europe/London on 2026-06-15 (BST, UTC+1) == 09:00:00Z (NOT 08:00:00Z Berlin).
        let expected = chrono::DateTime::parse_from_rfc3339("2026-06-15T09:00:00Z")
            .unwrap()
            .timestamp();
        assert_eq!(dep.get(), expected);
        assert_eq!(report.bad_level_rows, 1);
        // Blank transfer_type treated as 0, so no 999s GTFS transfer was added.
        let s1 = tt.stop_idx_str("S1").unwrap();
        assert!(tt.footpaths_from(s1).iter().all(|fp| fp.walk_sec != 999));
    }

    #[test]
    fn parse_agencies_propagates_csv_error() {
        let tmp = std::env::temp_dir().join(format!("rtr_gtfs_agency_err_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        // Invalid UTF-8 record in agency.txt triggers csv error instead of silent flatten.
        let mut bytes = b"agency_id,agency_timezone\n".to_vec();
        bytes.extend_from_slice(&[0xFF, 0xFE, b',', b'U', b'T', b'C', b'\n']);
        std::fs::write(tmp.join("agency.txt"), bytes).unwrap();
        let fid = FeedId::new("bad_agency").unwrap();
        let mut reader = FeedReader::open(&fid, &FeedSource::Directory(tmp.clone())).unwrap();
        let err = parse_agencies(&mut reader, &fid).unwrap_err();
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(matches!(err, IngestError::Csv { .. }));
    }

    #[test]
    fn db_rail_agency_heuristic_matches_db_and_excludes_others() {
        assert!(is_db_rail_agency("DB", "Deutsche Bahn"));
        assert!(is_db_rail_agency("123", "DB Regio AG Bayern"));
        assert!(is_db_rail_agency("456", "DB Fernverkehr AG"));
        assert!(is_db_rail_agency("789", "SÜWEX"));
        assert!(is_db_rail_agency("100", "Westfrankenbahn"));
        assert!(is_db_rail_agency("101", "Kurhessenbahn"));
        assert!(is_db_rail_agency("102", "Erzgebirgsbahn"));
        assert!(is_db_rail_agency("103", "Südostbayernbahn"));
        assert!(is_db_rail_agency("104", "Oberweißbacher Bergbahn"));
        assert!(is_db_rail_agency(
            "105",
            "DB ZugBus Regionalverkehr Alb-Bodensee"
        ));
        assert!(is_db_rail_agency("0080", "Unknown"));

        assert!(!is_db_rail_agency("FLX", "FlixTrain GmbH"));
        assert!(!is_db_rail_agency("ODEG", "Ostdeutsche Eisenbahn GmbH"));
        assert!(!is_db_rail_agency("TD", "Transdev Hannover GmbH"));
        assert!(!is_db_rail_agency("BVG", "Berliner Verkehrsbetriebe"));
    }

    #[test]
    fn agency_filtering_drops_non_matching_routes_without_bad_trip_counts() {
        let tmp = std::env::temp_dir().join(format!("rtr_gtfs_filter_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("agency.txt"),
            "agency_id,agency_name,agency_timezone\nA_DB,DB Regio AG,Europe/Berlin\nA_FLX,FlixTrain GmbH,Europe/Berlin\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("calendar.txt"),
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nD,1,1,1,1,1,1,1,20260101,20261231\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("stops.txt"),
            "stop_id,stop_name,stop_lat,stop_lon,location_type\nS1,Start,50.0,8.0,0\nS2,End,50.1,8.1,0\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("routes.txt"),
            "route_id,agency_id,route_short_name,route_type\nR_DB,A_DB,RE1,106\nR_FLX,A_FLX,FLX10,101\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("trips.txt"),
            "route_id,service_id,trip_id\nR_DB,D,T_DB\nR_FLX,D,T_FLX\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("stop_times.txt"),
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT_DB,10:00:00,10:00:00,S1,1\nT_DB,11:00:00,11:00:00,S2,2\nT_FLX,10:15:00,10:15:00,S1,1\nT_FLX,11:15:00,11:15:00,S2,2\n",
        )
        .unwrap();

        let date = NaiveDate::from_ymd_opt(2026, 6, 15).unwrap();
        let feed = FeedInput::from_dir(FeedId::new("rv_test").unwrap(), OpenLicense::CcBy4, &tmp);

        // Default keeps both trips.
        let mut opts_all = IngestOptions::for_date(date);
        opts_all.allow_single_feed_override = true;
        let (tt_all, rep_all) = ingest_gtfs_feeds(std::slice::from_ref(&feed), &opts_all).unwrap();
        assert_eq!(tt_all.n_trips(), 2);
        assert_eq!(rep_all.bad_trip_rows, 0);

        // db_rail_only keeps only DB Regio without counting FLX trip as bad.
        let mut opts_db = IngestOptions::for_date(date).with_db_rail_only(true);
        opts_db.allow_single_feed_override = true;
        let (tt_db, rep_db) = ingest_gtfs_feeds(std::slice::from_ref(&feed), &opts_db).unwrap();
        assert_eq!(tt_db.n_trips(), 1);
        assert!(
            tt_db
                .trip_idx(&TripId::new("T_DB").unwrap(), date)
                .is_some()
        );
        assert!(
            tt_db
                .trip_idx(&TripId::new("T_FLX").unwrap(), date)
                .is_none()
        );
        assert_eq!(rep_db.bad_trip_rows, 0);

        // Explicit allowlist overrides to FlixTrain only.
        let mut opts_allow = IngestOptions::for_date(date)
            .with_agency_allowlist(HashSet::from(["A_FLX".to_string()]));
        opts_allow.allow_single_feed_override = true;
        let (tt_allow, rep_allow) = ingest_gtfs_feeds(&[feed], &opts_allow).unwrap();
        assert_eq!(tt_allow.n_trips(), 1);
        assert!(
            tt_allow
                .trip_idx(&TripId::new("T_FLX").unwrap(), date)
                .is_some()
        );
        assert_eq!(rep_allow.bad_trip_rows, 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cluster_epoch_persists_atomically_and_defaults_on_missing_or_invalid() {
        let dir = std::env::temp_dir().join(format!("rtr_epoch_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("cluster_epoch");

        assert_eq!(load_cluster_epoch(&path), ClusterEpoch(1));

        save_cluster_epoch(&path, ClusterEpoch(42)).unwrap();
        assert_eq!(load_cluster_epoch(&path), ClusterEpoch(42));

        std::fs::write(&path, "not-a-number\n").unwrap();
        assert_eq!(load_cluster_epoch(&path), ClusterEpoch(1));

        std::fs::write(&path, "0\n").unwrap();
        assert_eq!(load_cluster_epoch(&path), ClusterEpoch(1));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
