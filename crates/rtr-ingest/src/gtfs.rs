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

use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{Datelike, NaiveDate, Weekday};
use csv::{ByteRecord, ReaderBuilder, StringRecord};
use rtr_core::{
    AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, StopId, TripId,
    TzId,
};
use sha2::{Digest, Sha256};
use zip::ZipArchive;

use rtr_timetable::{
    BuildReport, LocationKind, RawCoupling, RawInterLevelEdge, RawLine, RawStop, RawTransfer,
    RawTrip, StopTime, Timetable, TimetableBuilder, TransferPolicy, builder::RawPathwayPrior,
};

use crate::error::IngestError;
use crate::time::{parse_gtfs_time_sec, parse_tz, parse_yyyymmdd, resolve_gtfs_offset};

/// Upper bound on any single buffered uncompressed GTFS entry or directory file (1 GiB).
const MAX_ENTRY_BYTES: u64 = 1024 * 1024 * 1024;
/// Upper bound on any single streamed uncompressed GTFS entry or directory file (8 GiB).
const MAX_STREAM_ENTRY_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Upper bound on a compressed `.zip` archive file read from disk (4 GiB).
const MAX_ZIP_FILE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Streaming buffer capacity for disk/zip sequential reads (256 KiB).
const STREAM_BUF_BYTES: usize = 256 * 1024;
/// Internal CSV parser buffer capacity for large streamed tables (64 KiB).
pub(crate) const CSV_BUF_BYTES: usize = 64 * 1024;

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
    /// Optional previous service date (`min(service_dates) - 1 day`) from which
    /// **only** overnight carry-over trips (`arr >= 24:00:00` or `dep >= 24:00:00`)
    /// are materialized, preserving trains crossing midnight without loading
    /// yesterday's daytime schedule. Defaults to `None`.
    pub overnight_carryover_date: Option<NaiveDate>,
    /// When `true`, retain only rail routes matching [`is_rail_route_type`]
    /// (`2` and `100..=117`), dropping non-rail routes, trips, stop_times, and
    /// unreferenced stops cleanly (defaults to `false`).
    pub rail_only: bool,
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
            overnight_carryover_date: None,
            rail_only: false,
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

    pub fn with_rail_only(mut self, enabled: bool) -> Self {
        self.rail_only = enabled;
        self
    }

    pub fn with_overnight_carryover_date(mut self, date: Option<NaiveDate>) -> Self {
        self.overnight_carryover_date = date;
        self
    }

    pub fn with_agency_allowlist(mut self, allowlist: HashSet<String>) -> Self {
        self.agency_allowlist = Some(allowlist);
        self
    }
}

/// Returns `true` for standard GTFS rail (`2`) and GTFS extended rail
/// (`100..=117`) route types, and `false` for bus, tram, metro/subway, ferry,
/// cable car, gondola, funicular, etc.
pub fn is_rail_route_type(route_type: u16) -> bool {
    matches!(route_type, 2 | 100..=117)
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
    pub bad_pathway_rows: u64,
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
///
/// When `opts.allow_single_feed_override` is `true` and neither `fv_free` nor
/// `rv_free` is present, falls back to discovering a single unified feed zip
/// (`delfi_static.zip`, `gtfs_delfi.zip`, or the sole non-hidden `*.zip` in
/// `dir`).
pub fn ingest_gtfs_pair_from_dir(
    dir: &Path,
    opts: &IngestOptions,
) -> Result<(Timetable, ParseReport), IngestError> {
    let fv_zip = dir.join("fv_free.zip");
    let rv_zip = dir.join("rv_free.zip");
    let fv_dir = dir.join("fv_free");
    let rv_dir = dir.join("rv_free");

    let has_fv = fv_zip.is_file() || fv_dir.is_dir();
    let has_rv = rv_zip.is_file() || rv_dir.is_dir();

    if !has_fv && !has_rv && opts.allow_single_feed_override {
        let single_path = discover_single_unified_zip(dir)?;
        let stem = single_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unified");
        let sanitized: String = stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let feed_id = FeedId::new(sanitized.as_str())
            .or_else(|_| FeedId::new("unified"))
            .map_err(|e| IngestError::InvalidDate {
                value: e.to_string(),
            })?;
        let inputs = vec![FeedInput {
            id: feed_id,
            license: OpenLicense::CcBy4,
            kind: FeedKind::Other,
            source: FeedSource::ZipPath(single_path),
        }];
        return ingest_gtfs_feeds(&inputs, opts);
    }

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

pub(crate) fn discover_single_unified_zip(dir: &Path) -> Result<PathBuf, IngestError> {
    for candidate in ["delfi_static.zip", "gtfs_delfi.zip"] {
        let p = dir.join(candidate);
        if p.is_file() {
            return Ok(p);
        }
    }
    let mut zips: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.'))
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
        })
        .collect();
    zips.sort();
    if zips.len() == 1
        && let Some(only) = zips.pop()
    {
        return Ok(only);
    }
    Err(IngestError::MissingFile {
        feed: "delfi_static".to_string(),
        file: "fv_free.zip+rv_free.zip or single unified *.zip (delfi_static.zip / gtfs_delfi.zip)"
            .to_string(),
    })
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
    let mut pending_pathway_priors: Vec<(StopId, StopId, u32, bool, Option<f32>)> = Vec::new();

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
        let carryover_only = opts
            .overnight_carryover_date
            .filter(|d| !opts.service_dates.contains(d));
        let calendar_dates: Vec<NaiveDate> = if let Some(d) = carryover_only {
            let mut dates = Vec::with_capacity(opts.service_dates.len().saturating_add(1));
            dates.push(d);
            dates.extend_from_slice(&opts.service_dates);
            dates
        } else {
            opts.service_dates.clone()
        };
        let (active_services, bad_cal) =
            parse_calendars(&mut reader, &feed_in.id, &calendar_dates)?;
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
            opts.rail_only,
            &mut builder,
        )?;
        report.bad_route_rows = report.bad_route_rows.saturating_add(bad_routes);

        // 5. Optional transfers.txt (type 2 with min_transfer_time).
        let (mut feed_transfers, bad_tr) = parse_transfers(&mut reader)?;
        report.bad_transfer_rows = report.bad_transfer_rows.saturating_add(bad_tr);
        pending_transfers.append(&mut feed_transfers);

        // 6. Optional levels.csv inside the feed archive (non-standard extension).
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

        // 6b. Optional standard GTFS levels.txt (`level_id`, `level_index: i16`).
        let (levels_map, bad_levels_txt) = parse_levels_txt(&mut reader, &feed_in.id)?;
        report.bad_level_rows = report.bad_level_rows.saturating_add(bad_levels_txt);

        // 7. trips.txt -> active trips only.
        let (active_trips, bad_trips) = parse_trips(
            &mut reader,
            &feed_in.id,
            &route_meta,
            &filtered_route_ids,
            &active_services,
        )?;
        report.bad_trip_rows = report.bad_trip_rows.saturating_add(bad_trips);

        // 8. stops.txt + stop_times.txt + optional pathways.txt contraction.
        // Stage stops first so pathways.txt can contract across `Entrance` /
        // `GenericNode` nodes BEFORE `rail_only` drops unreferenced stops.
        let (staged_stops, staged_keys, bad_stops) = read_stops(
            &mut reader,
            &feed_in.id,
            feed_idx,
            &default_feed_tz,
            &levels_map,
        )?;
        report.bad_stop_rows = report.bad_stop_rows.saturating_add(bad_stops);

        let mut trip_stop_times: RawStopTimeMap = HashMap::new();
        let bad_st = parse_stop_times(
            &mut reader,
            &feed_in.id,
            &active_trips,
            &staged_keys,
            &mut trip_stop_times,
        )?;
        report.bad_stop_time_rows = report.bad_stop_time_rows.saturating_add(bad_st);

        let used_staged: Option<HashSet<u32>> = if opts.rail_only {
            let mut used: HashSet<u32> = HashSet::new();
            for (&at_idx, rows) in &trip_stop_times {
                if let Some(carry_d) = carryover_only {
                    let Some(at) = active_trips.get(at_idx) else {
                        continue;
                    };
                    let Some(dates) = active_services.get(&at.service_id) else {
                        continue;
                    };
                    let has_primary = dates.iter().any(|&d| d != carry_d);
                    if !has_primary && !trip_has_overnight_stop(rows) {
                        continue;
                    }
                }
                for &(staged_idx, ..) in rows {
                    used.insert(staged_idx);
                }
            }
            // Transitively retain parent_station entries for all referenced stops.
            let mut stack: Vec<u32> = used.iter().copied().collect();
            while let Some(idx) = stack.pop() {
                let Some((raw, _)) = staged_stops.get(idx as usize) else {
                    continue;
                };
                if let Some(ref pid) = raw.parent_id
                    && let Some(&pidx) = staged_keys.get(pid.as_str())
                    && used.insert(pidx)
                {
                    stack.push(pidx);
                }
            }
            Some(used)
        } else {
            None
        };

        // Contract pathways.txt before dropping unreferenced Entrance/GenericNode stops.
        let walk_speed_mps =
            if opts.policy.walk_speed_mps.is_finite() && opts.policy.walk_speed_mps > 0.0 {
                opts.policy.walk_speed_mps
            } else {
                1.0
            };
        let (contracted_pathways, bad_pw) = parse_and_contract_pathways(
            &mut reader,
            &feed_in.id,
            &staged_stops,
            &staged_keys,
            used_staged.as_ref(),
            walk_speed_mps,
        )?;
        report.bad_pathway_rows = report.bad_pathway_rows.saturating_add(bad_pw);
        for cp in contracted_pathways {
            if cp.is_inter_level {
                pending_levels.push(InterLevelCsvRow {
                    from_stop_id: cp.from_id.clone(),
                    from_level: cp.from_level,
                    to_stop_id: cp.to_id.clone(),
                    to_level: cp.to_level,
                    walk_sec: cp.walk_sec,
                    step_free: cp.step_free,
                });
            } else {
                pending_transfers.push((cp.from_id.clone(), cp.to_id.clone(), cp.walk_sec));
            }
            pending_pathway_priors.push((
                cp.from_id,
                cp.to_id,
                cp.walk_sec,
                cp.step_free,
                cp.length_m,
            ));
        }

        let mut staged_to_builder: HashMap<u32, u32> = HashMap::with_capacity(
            used_staged
                .as_ref()
                .map_or(staged_stops.len(), HashSet::len),
        );
        let mut stop_tzs: HashMap<u32, TzId> = HashMap::new();
        for (idx, (raw_stop, explicit_tz)) in staged_stops.into_iter().enumerate() {
            let Ok(staged_idx) = u32::try_from(idx) else {
                continue;
            };
            if let Some(ref used) = used_staged
                && !used.contains(&staged_idx)
            {
                continue;
            }
            let key = builder.add_stop(raw_stop)?;
            staged_to_builder.insert(staged_idx, key);
            if let Some(t) = explicit_tz {
                stop_tzs.insert(key, t);
            }
        }
        for rows in trip_stop_times.values_mut() {
            for row in rows.iter_mut() {
                if let Some(&mapped) = staged_to_builder.get(&row.0) {
                    row.0 = mapped;
                }
            }
        }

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
            let is_overnight = carryover_only.is_some() && trip_has_overnight_stop(&raw_rows);
            for &service_date in dates {
                if carryover_only == Some(service_date) && !is_overnight {
                    continue;
                }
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
    for (from_id, to_id, walk_sec, step_free, pathway_length_m) in pending_pathway_priors {
        if let (Some(from), Some(to)) = (
            builder.find_stop_key(&from_id),
            builder.find_stop_key(&to_id),
        ) {
            builder.add_pathway_prior(RawPathwayPrior {
                from,
                to,
                walk_sec,
                step_free,
                pathway_length_m,
            });
        }
    }
    for (anchor, sec) in &opts.cluster_overrides {
        builder.set_cluster_override_sec(anchor.clone(), *sec);
    }
    for c in &opts.extra_couplings {
        builder.add_coupling(c.clone());
    }

    builder.set_primary_service_dates(opts.service_dates.clone());
    let tt = builder.build()?;
    report.build = tt.build_report().clone();
    Ok((tt, report))
}

// ---- Feed reader abstraction (zip or directory) --------------------------

/// Wraps a [`Read`] source and fails with [`std::io::ErrorKind::InvalidData`]
/// as soon as more than `max_bytes` uncompressed bytes are read.
struct LimitedReader<'a, R> {
    inner: R,
    max_bytes: u64,
    bytes_read: u64,
    exceeded: &'a Cell<bool>,
}

impl<'a, R: Read> LimitedReader<'a, R> {
    fn new(inner: R, max_bytes: u64, exceeded: &'a Cell<bool>) -> Self {
        Self {
            inner,
            max_bytes,
            bytes_read: 0,
            exceeded,
        }
    }
}

impl<R: Read> Read for LimitedReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.exceeded.get() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("size exceeds {} bytes limit", self.max_bytes),
            ));
        }
        let remaining = self.max_bytes.saturating_sub(self.bytes_read);
        let allowed = remaining
            .saturating_add(1)
            .min(u64::try_from(buf.len()).unwrap_or(u64::MAX));
        let allowed_usize = usize::try_from(allowed).unwrap_or(buf.len());
        let Some(slice) = buf.get_mut(..allowed_usize) else {
            return Ok(0);
        };
        let n = self.inner.read(slice)?;
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        if self.bytes_read > self.max_bytes {
            self.exceeded.set(true);
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("size exceeds {} bytes limit", self.max_bytes),
            ));
        }
        Ok(n)
    }
}

fn hash_file_stream(
    reader: &mut BufReader<File>,
    max_bytes: u64,
    feed: &str,
    file: &str,
) -> Result<String, IngestError> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let mut total = 0u64;
    loop {
        let n = match reader.read(&mut buf) {
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        };
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(IngestError::InvalidZip {
                feed: feed.to_string(),
                reason: format!("{file}: size exceeds {max_bytes} bytes limit"),
            });
        }
        if let Some(chunk) = buf.get(..n) {
            hasher.update(chunk);
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

enum ZipReadSource {
    File(ZipArchive<BufReader<File>>),
    Memory(ZipArchive<Cursor<Vec<u8>>>),
}

enum FeedBackend {
    Dir(PathBuf),
    Zip(ZipReadSource),
}

pub(crate) struct FeedReader {
    pub(crate) feed_id: String,
    backend: FeedBackend,
    pub(crate) content_sha256: String,
}

impl FeedReader {
    pub(crate) fn open(id: &FeedId, source: &FeedSource) -> Result<Self, IngestError> {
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
                let file_len = f.metadata()?.len();
                if file_len > MAX_ZIP_FILE_BYTES {
                    return Err(IngestError::InvalidZip {
                        feed: id.as_str().to_string(),
                        reason: format!("{name}: size exceeds {MAX_ZIP_FILE_BYTES} bytes limit"),
                    });
                }
                let mut buf_reader = BufReader::with_capacity(STREAM_BUF_BYTES, f);
                let content_sha256 =
                    hash_file_stream(&mut buf_reader, MAX_ZIP_FILE_BYTES, id.as_str(), name)?;
                buf_reader.seek(SeekFrom::Start(0))?;
                let archive = ZipArchive::new(buf_reader).map_err(|e| IngestError::InvalidZip {
                    feed: id.as_str().to_string(),
                    reason: e.to_string(),
                })?;
                Ok(Self {
                    feed_id: id.as_str().to_string(),
                    backend: FeedBackend::Zip(ZipReadSource::File(archive)),
                    content_sha256,
                })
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
            backend: FeedBackend::Zip(ZipReadSource::Memory(archive)),
            content_sha256,
        })
    }

    pub(crate) fn with_entry_reader<T, F>(
        &mut self,
        file: &str,
        f: F,
    ) -> Result<Option<T>, IngestError>
    where
        F: FnOnce(&mut dyn Read) -> Result<T, IngestError>,
    {
        self.with_entry_reader_with_limit(file, MAX_STREAM_ENTRY_BYTES, f)
    }

    pub(crate) fn with_required_entry_reader<T, F>(
        &mut self,
        file: &str,
        f: F,
    ) -> Result<T, IngestError>
    where
        F: FnOnce(&mut dyn Read) -> Result<T, IngestError>,
    {
        self.with_entry_reader(file, f)?
            .ok_or_else(|| IngestError::MissingFile {
                feed: self.feed_id.clone(),
                file: file.to_string(),
            })
    }

    fn with_entry_reader_with_limit<T, F>(
        &mut self,
        file: &str,
        max_bytes: u64,
        f: F,
    ) -> Result<Option<T>, IngestError>
    where
        F: FnOnce(&mut dyn Read) -> Result<T, IngestError>,
    {
        let exceeded = Cell::new(false);
        let feed_id = self.feed_id.clone();
        let res = match &mut self.backend {
            FeedBackend::Dir(dir) => {
                let path = dir.join(file);
                if !path.is_file() {
                    return Ok(None);
                }
                let file_handle = File::open(&path)?;
                let mut limited = BufReader::with_capacity(
                    STREAM_BUF_BYTES,
                    LimitedReader::new(file_handle, max_bytes, &exceeded),
                );
                Some(f(&mut limited))
            }
            FeedBackend::Zip(zip_src) => match zip_src {
                ZipReadSource::File(archive) => match archive.by_name(file) {
                    Ok(entry) => {
                        let mut limited = BufReader::with_capacity(
                            STREAM_BUF_BYTES,
                            LimitedReader::new(entry, max_bytes, &exceeded),
                        );
                        Some(f(&mut limited))
                    }
                    Err(zip::result::ZipError::FileNotFound) => None,
                    Err(e) => {
                        return Err(IngestError::InvalidZip {
                            feed: feed_id,
                            reason: format!("{file}: {e}"),
                        });
                    }
                },
                ZipReadSource::Memory(archive) => match archive.by_name(file) {
                    Ok(entry) => {
                        let mut limited = BufReader::with_capacity(
                            STREAM_BUF_BYTES,
                            LimitedReader::new(entry, max_bytes, &exceeded),
                        );
                        Some(f(&mut limited))
                    }
                    Err(zip::result::ZipError::FileNotFound) => None,
                    Err(e) => {
                        return Err(IngestError::InvalidZip {
                            feed: feed_id,
                            reason: format!("{file}: {e}"),
                        });
                    }
                },
            },
        };
        let Some(inner_res) = res else {
            return Ok(None);
        };
        if exceeded.get() {
            return Err(IngestError::InvalidZip {
                feed: feed_id,
                reason: format!("{file}: size exceeds {max_bytes} bytes limit"),
            });
        }
        inner_res.map(Some)
    }

    pub(crate) fn read_optional(&mut self, file: &str) -> Result<Option<Vec<u8>>, IngestError> {
        self.read_optional_with_limit(file, MAX_ENTRY_BYTES)
    }

    fn read_optional_with_limit(
        &mut self,
        file: &str,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, IngestError> {
        let feed_id = self.feed_id.clone();
        self.with_entry_reader_with_limit(file, max_bytes, |r| {
            let mut buf = Vec::new();
            r.read_to_end(&mut buf)
                .map_err(|e| IngestError::InvalidZip {
                    feed: feed_id,
                    reason: format!("{file}: {e}"),
                })?;
            Ok(buf)
        })
    }

    pub(crate) fn read_required(&mut self, file: &str) -> Result<Vec<u8>, IngestError> {
        self.read_optional(file)?
            .ok_or_else(|| IngestError::MissingFile {
                feed: self.feed_id.clone(),
                file: file.to_string(),
            })
    }
}

// ---- CSV helpers (zero indexing/slicing) ---------------------------------

pub(crate) fn header_index(headers: &StringRecord) -> HashMap<String, usize> {
    headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.trim().trim_start_matches('\u{feff}').to_string(), i))
        .collect()
}

pub(crate) fn header_index_bytes(headers: &ByteRecord) -> HashMap<String, usize> {
    headers
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let s = std::str::from_utf8(h).ok()?;
            Some((s.trim().trim_start_matches('\u{feff}').to_string(), i))
        })
        .collect()
}

pub(crate) fn col<'a>(rec: &'a StringRecord, hmap: &HashMap<String, usize>, name: &str) -> &'a str {
    hmap.get(name)
        .and_then(|&i| rec.get(i))
        .unwrap_or("")
        .trim()
}

pub(crate) fn col_bytes(rec: &ByteRecord, idx: Option<usize>) -> &[u8] {
    idx.and_then(|i| rec.get(i)).unwrap_or(b"")
}

pub(crate) fn trim_gtfs_bytes(raw: &[u8]) -> &[u8] {
    if raw.is_ascii() {
        raw.trim_ascii()
    } else {
        std::str::from_utf8(raw)
            .map(|s| s.trim().as_bytes())
            .unwrap_or(raw)
    }
}

pub(crate) fn col_bytes_str(rec: &ByteRecord, idx: Option<usize>) -> Option<&str> {
    let raw = col_bytes(rec, idx);
    std::str::from_utf8(raw).ok().map(str::trim)
}

#[allow(clippy::type_complexity)]
pub(crate) fn parse_agencies(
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

pub(crate) struct RouteMeta {
    pub(crate) line_key: u32,
    pub(crate) tz: TzId,
    pub(crate) short_name: String,
}

/// Shared short-name classifier used by both static GTFS ingestion and
/// GTFS-RT `ADDED`/`DUPLICATED` signature inference.
pub(crate) fn classify_service_class_from_short_name(route_short: &str) -> Option<(String, bool)> {
    let up = route_short.trim().to_ascii_uppercase();
    for prefix in [
        "ICE", "ECE", "ECM", "IC", "EC", "NJ", "EN", "TGV", "THA", "EST", "ES", "FLX", "RJX", "RJ",
        "WB", "IRX",
    ] {
        if up.starts_with(prefix)
            && up
                .as_bytes()
                .get(prefix.len())
                .is_none_or(|b| !b.is_ascii_alphabetic())
        {
            return Some((prefix.to_string(), true));
        }
    }
    for prefix in [
        "IRE", "RE", "RB", "MEX", "FEX", "STB", "ERX", "SX", "TER", "R",
    ] {
        if up.starts_with(prefix)
            && up
                .as_bytes()
                .get(prefix.len())
                .is_none_or(|b| !b.is_ascii_alphabetic())
        {
            return Some((prefix.to_string(), false));
        }
    }
    if up.starts_with('S')
        && (up.as_bytes().get(1).is_some_and(|b| b.is_ascii_digit())
            || (up.as_bytes().get(1) == Some(&b' ')
                && up.as_bytes().get(2).is_some_and(|b| b.is_ascii_digit())))
    {
        return Some(("S".to_string(), false));
    }
    None
}

pub(crate) fn classify_service_class(
    feed_kind: FeedKind,
    route_short: &str,
    route_type: u16,
) -> (String, bool) {
    if let Some(res) = classify_service_class_from_short_name(route_short) {
        return res;
    }
    match route_type {
        101 => ("ICE".to_string(), true),
        102 => ("FV".to_string(), true),
        103 => ("IC".to_string(), true),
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
    rail_only: bool,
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
        let route_type = col(&rec, &hmap, "route_type").parse::<u16>().unwrap_or(2);
        if rail_only && !is_rail_route_type(route_type) {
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

pub(crate) fn parse_levels_txt(
    reader: &mut FeedReader,
    feed_id: &FeedId,
) -> Result<(HashMap<String, i16>, u64), IngestError> {
    let mut map: HashMap<String, i16> = HashMap::new();
    let mut bad = 0u64;
    let Some(bytes) = reader.read_optional("levels.txt")? else {
        return Ok((map, 0));
    };
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(bytes.as_slice());
    let headers = match rdr.headers() {
        Ok(h) => h.clone(),
        Err(e) if matches!(e.kind(), csv::ErrorKind::Io(_)) => {
            return Err(IngestError::Csv {
                feed: feed_id.as_str().to_string(),
                file: "levels.txt".to_string(),
                reason: e.to_string(),
            });
        }
        Err(_) => return Ok((map, 1)),
    };
    let hmap = header_index(&headers);
    for rec in rdr.records() {
        let Ok(rec) = rec else {
            bad = bad.saturating_add(1);
            continue;
        };
        let level_id = col(&rec, &hmap, "level_id");
        let idx_raw = col(&rec, &hmap, "level_index");
        if level_id.is_empty() {
            bad = bad.saturating_add(1);
            continue;
        }
        let Ok(idx) = idx_raw.parse::<i16>() else {
            bad = bad.saturating_add(1);
            continue;
        };
        map.insert(level_id.to_string(), idx);
    }
    Ok((map, bad))
}

#[allow(clippy::type_complexity)]
pub(crate) fn read_stops(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    feed_idx: rtr_timetable::FeedIdx,
    default_tz: &TzId,
    levels_map: &HashMap<String, i16>,
) -> Result<(Vec<(RawStop, Option<TzId>)>, HashMap<String, u32>, u64), IngestError> {
    reader.with_required_entry_reader("stops.txt", |r| {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .buffer_capacity(CSV_BUF_BYTES)
            .from_reader(r);
        let headers = rdr
            .headers()
            .map_err(|e| IngestError::Csv {
                feed: feed_id.as_str().to_string(),
                file: "stops.txt".to_string(),
                reason: e.to_string(),
            })?
            .clone();
        let hmap = header_index(&headers);
        let mut staged: Vec<(RawStop, Option<TzId>)> = Vec::new();
        let mut keys: HashMap<String, u32> = HashMap::new();
        let mut bad = 0u64;
        let mut rec = StringRecord::new();

        loop {
            match rdr.read_record(&mut rec) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) if matches!(e.kind(), csv::ErrorKind::Io(_)) => {
                    return Err(IngestError::Csv {
                        feed: feed_id.as_str().to_string(),
                        file: "stops.txt".to_string(),
                        reason: e.to_string(),
                    });
                }
                Err(_) => {
                    bad = bad.saturating_add(1);
                    continue;
                }
            }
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
            let level = if !level_col.is_empty()
                && let Some(&idx) = levels_map.get(level_col)
            {
                if idx < 0 {
                    LevelTag::Tief
                } else if idx > 1 {
                    LevelTag::Oben
                } else if idx == 0 {
                    LevelTag::Surface
                } else {
                    LevelTag::parse(Some(&name), None)
                }
            } else {
                LevelTag::parse(Some(&name), (!level_col.is_empty()).then_some(level_col))
            };
            let platform_code = {
                let p = col(&rec, &hmap, "platform_code");
                (!p.is_empty()).then(|| p.to_string())
            };
            let global_ref = {
                let c = col(&rec, &hmap, "stop_code");
                (!c.is_empty() && (c.contains(':') || c.bytes().all(|b| b.is_ascii_digit())))
                    .then(|| c.to_string())
            };

            let Ok(idx) = u32::try_from(staged.len()) else {
                bad = bad.saturating_add(1);
                continue;
            };
            keys.insert(sid.as_str().to_string(), idx);
            staged.push((
                RawStop {
                    feed: feed_idx,
                    id: sid,
                    name,
                    lat,
                    lon,
                    kind,
                    parent_id,
                    tz: tz_for_stop,
                    level,
                    platform_code,
                    global_ref,
                },
                explicit_tz,
            ));
        }
        Ok((staged, keys, bad))
    })
}

const MAX_PATHWAY_HOPS: u8 = 8;
const MAX_PATHWAY_SEC: u32 = 1800;

#[derive(Clone, Copy)]
struct PathwayEdge {
    to: u32,
    walk_sec: u32,
    step_free: bool,
    length_m: Option<f32>,
    pathway_mode: u8,
}

pub(crate) struct ContractedPathway {
    pub(crate) from_id: StopId,
    pub(crate) from_level: LevelTag,
    pub(crate) to_id: StopId,
    pub(crate) to_level: LevelTag,
    pub(crate) walk_sec: u32,
    pub(crate) step_free: bool,
    pub(crate) length_m: Option<f32>,
    pub(crate) is_inter_level: bool,
}

fn combine_pathway_length(acc: Option<f32>, edge_len: Option<f32>, mode: u8) -> Option<f32> {
    match (acc, edge_len) {
        (Some(a), Some(b)) => {
            let sum = a + b;
            sum.is_finite().then_some(sum)
        }
        // Elevators (mode 5) bridge vertical levels without horizontal length.
        (Some(a), None) if mode == 5 => Some(a),
        _ => None,
    }
}

pub(crate) fn parse_and_contract_pathways(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    staged_stops: &[(RawStop, Option<TzId>)],
    staged_keys: &HashMap<String, u32>,
    used_staged: Option<&HashSet<u32>>,
    walk_speed_mps: f64,
) -> Result<(Vec<ContractedPathway>, u64), IngestError> {
    let n = staged_stops.len();
    let Some(parsed) = reader.with_entry_reader("pathways.txt", |r| {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .buffer_capacity(CSV_BUF_BYTES)
            .from_reader(r);
        let headers = match rdr.byte_headers() {
            Ok(h) => h.clone(),
            Err(e) if matches!(e.kind(), csv::ErrorKind::Io(_)) => {
                return Err(IngestError::Csv {
                    feed: feed_id.as_str().to_string(),
                    file: "pathways.txt".to_string(),
                    reason: e.to_string(),
                });
            }
            Err(_) => return Ok((Vec::new(), 1)),
        };
        let hmap = header_index_bytes(&headers);
        let col_from = hmap.get("from_stop_id").copied();
        let col_to = hmap.get("to_stop_id").copied();
        let col_mode = hmap.get("pathway_mode").copied();
        let col_bidir = hmap.get("is_bidirectional").copied();
        let col_time = hmap.get("traversal_time").copied();
        let col_len = hmap.get("length").copied();
        let col_stairs = hmap.get("stair_count").copied();

        let mut adj: Vec<Vec<PathwayEdge>> = vec![Vec::new(); n];
        let mut bad = 0u64;
        let mut rec = ByteRecord::new();

        loop {
            match rdr.read_byte_record(&mut rec) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) if matches!(e.kind(), csv::ErrorKind::Io(_)) => {
                    return Err(IngestError::Csv {
                        feed: feed_id.as_str().to_string(),
                        file: "pathways.txt".to_string(),
                        reason: e.to_string(),
                    });
                }
                Err(_) => {
                    bad = bad.saturating_add(1);
                    continue;
                }
            }

            let Some(from_str) = col_bytes_str(&rec, col_from) else {
                bad = bad.saturating_add(1);
                continue;
            };
            let Some(to_str) = col_bytes_str(&rec, col_to) else {
                bad = bad.saturating_add(1);
                continue;
            };
            if from_str.is_empty() || to_str.is_empty() {
                bad = bad.saturating_add(1);
                continue;
            }
            let (Some(&u), Some(&v)) = (staged_keys.get(from_str), staged_keys.get(to_str)) else {
                continue;
            };
            if u == v {
                continue;
            }

            let mode_str = col_bytes_str(&rec, col_mode).unwrap_or("");
            let pathway_mode = if mode_str.is_empty() {
                1u8
            } else if let Ok(m) = mode_str.parse::<u8>() {
                m
            } else {
                bad = bad.saturating_add(1);
                continue;
            };

            let bidir_str = col_bytes_str(&rec, col_bidir).unwrap_or("");
            let is_bidirectional = match bidir_str {
                "1" => true,
                "" | "0" => false,
                _ => {
                    bad = bad.saturating_add(1);
                    continue;
                }
            };

            let time_str = col_bytes_str(&rec, col_time).unwrap_or("");
            let traversal_time_sec = if time_str.is_empty() {
                None
            } else if let Ok(t) = time_str.parse::<f64>()
                && t.is_finite()
                && t >= 0.0
            {
                if t > 0.0 {
                    Some(t.ceil().max(1.0).min(f64::from(u32::MAX)) as u32)
                } else {
                    None
                }
            } else {
                bad = bad.saturating_add(1);
                continue;
            };

            let len_str = col_bytes_str(&rec, col_len).unwrap_or("");
            let length_m = if len_str.is_empty() {
                None
            } else if let Ok(l) = len_str.parse::<f64>()
                && l.is_finite()
                && l >= 0.0
            {
                (l > 0.0).then_some(l)
            } else {
                bad = bad.saturating_add(1);
                continue;
            };

            let walk_sec = match traversal_time_sec {
                Some(t) if t > 0 => t,
                _ => match length_m {
                    Some(l) if l > 0.0 => (l / walk_speed_mps)
                        .ceil()
                        .max(1.0)
                        .min(f64::from(u32::MAX)) as u32,
                    _ => continue,
                },
            };

            let stair_str = col_bytes_str(&rec, col_stairs).unwrap_or("");
            let stair_count = if stair_str.is_empty() {
                0u32
            } else if let Ok(c) = stair_str.parse::<f64>()
                && c.is_finite()
                && c >= 0.0
            {
                c.ceil().min(f64::from(u32::MAX)) as u32
            } else {
                bad = bad.saturating_add(1);
                continue;
            };

            let step_free = pathway_mode != 2 && stair_count == 0;
            let edge_len_m = length_m.and_then(|l| (l > 0.0).then_some(l as f32));

            if let Some(list) = adj.get_mut(u as usize) {
                list.push(PathwayEdge {
                    to: v,
                    walk_sec,
                    step_free,
                    length_m: edge_len_m,
                    pathway_mode,
                });
            }
            if is_bidirectional && let Some(list) = adj.get_mut(v as usize) {
                list.push(PathwayEdge {
                    to: u,
                    walk_sec,
                    step_free,
                    length_m: edge_len_m,
                    pathway_mode,
                });
            }
        }
        Ok((adj, bad))
    })?
    else {
        return Ok((Vec::new(), 0));
    };

    let (adj, bad) = parsed;
    if adj.iter().all(Vec::is_empty) {
        return Ok((Vec::new(), bad));
    }

    let is_retained_boardable = |idx: u32| -> bool {
        let Some((raw, _)) = staged_stops.get(idx as usize) else {
            return false;
        };
        if !raw.kind.is_boardable() {
            return false;
        }
        used_staged.is_none_or(|used| used.contains(&idx))
    };
    let is_pathway_intermediate = |idx: u32| -> bool {
        staged_stops.get(idx as usize).is_some_and(|(raw, _)| {
            matches!(raw.kind, LocationKind::Entrance | LocationKind::GenericNode)
        })
    };

    // Bounded shortest-path contraction from each retained boardable stop over
    // Entrance / GenericNode nodes only (max 8 hops, max 1800 s).
    type PathwayHeapItem = (u32, bool, u8, u32, Option<u32>);
    type PathwayTargetVal = (u32, bool, Option<f32>);

    let mut contracted: Vec<ContractedPathway> = Vec::new();
    let mut gen_stamp = vec![0u32; n];
    let mut best_cost = vec![u32::MAX; n];
    let mut best_sf = vec![false; n];
    let mut best_hops = vec![u8::MAX; n];
    let mut cur_gen = 0u32;
    let mut heap: BinaryHeap<Reverse<PathwayHeapItem>> = BinaryHeap::new();
    let mut len_bits_store: Vec<Option<f32>> = Vec::new();
    let mut targets: HashMap<u32, PathwayTargetVal> = HashMap::new();

    for (src_usize, src_edges) in adj.iter().enumerate() {
        let Ok(src) = u32::try_from(src_usize) else {
            continue;
        };
        if src_edges.is_empty() || !is_retained_boardable(src) {
            continue;
        }

        cur_gen = cur_gen.wrapping_add(1);
        if cur_gen == 0 {
            gen_stamp.fill(0);
            cur_gen = 1;
        }
        heap.clear();
        len_bits_store.clear();
        targets.clear();

        let relax_target = |targets: &mut HashMap<u32, PathwayTargetVal>,
                            dst: u32,
                            walk_sec: u32,
                            step_free: bool,
                            length_m: Option<f32>| {
            if dst == src || walk_sec > MAX_PATHWAY_SEC {
                return;
            }
            match targets.get_mut(&dst) {
                None => {
                    targets.insert(dst, (walk_sec, step_free, length_m));
                }
                Some(existing) => {
                    let (ew, esf, elen) = *existing;
                    let better = walk_sec < ew
                        || (walk_sec == ew && step_free && !esf)
                        || (walk_sec == ew
                            && step_free == esf
                            && elen.is_none()
                            && length_m.is_some());
                    if better {
                        *existing = (walk_sec, step_free, length_m);
                    }
                }
            }
        };

        for &edge in src_edges {
            if edge.walk_sec > MAX_PATHWAY_SEC {
                continue;
            }
            let edge_len = combine_pathway_length(Some(0.0), edge.length_m, edge.pathway_mode);
            if is_retained_boardable(edge.to) {
                relax_target(
                    &mut targets,
                    edge.to,
                    edge.walk_sec,
                    edge.step_free,
                    edge_len.filter(|&l| l > 0.0),
                );
            } else if is_pathway_intermediate(edge.to) && MAX_PATHWAY_HOPS > 1 {
                let tidx = edge.to as usize;
                let not_visited = gen_stamp.get(tidx).copied() != Some(cur_gen);
                let prev_cost = best_cost.get(tidx).copied().unwrap_or(u32::MAX);
                let prev_sf = best_sf.get(tidx).copied().unwrap_or(false);
                let improve = not_visited
                    || edge.walk_sec < prev_cost
                    || (edge.walk_sec == prev_cost && edge.step_free && !prev_sf);
                if improve {
                    if let Some(s) = gen_stamp.get_mut(tidx) {
                        *s = cur_gen;
                    }
                    if let Some(c) = best_cost.get_mut(tidx) {
                        *c = edge.walk_sec;
                    }
                    if let Some(sf_slot) = best_sf.get_mut(tidx) {
                        *sf_slot = edge.step_free;
                    }
                    if let Some(h_slot) = best_hops.get_mut(tidx) {
                        *h_slot = 1;
                    }
                    let len_idx = u32::try_from(len_bits_store.len()).ok();
                    if len_idx.is_some() {
                        len_bits_store.push(edge_len);
                    }
                    heap.push(Reverse((
                        edge.walk_sec,
                        !edge.step_free,
                        1,
                        edge.to,
                        len_idx,
                    )));
                }
            }
        }

        while let Some(Reverse((cost, not_sf, hops, u, u_len_idx))) = heap.pop() {
            let sf = !not_sf;
            let u_usize = u as usize;
            if gen_stamp.get(u_usize).copied() == Some(cur_gen) {
                let bc = best_cost.get(u_usize).copied().unwrap_or(u32::MAX);
                let bsf = best_sf.get(u_usize).copied().unwrap_or(false);
                let bh = best_hops.get(u_usize).copied().unwrap_or(u8::MAX);
                if cost > bc || (cost == bc && !sf && bsf) || (cost == bc && sf == bsf && hops > bh)
                {
                    continue;
                }
            }
            let u_len = u_len_idx.and_then(|i| len_bits_store.get(i as usize).copied().flatten());
            let Some(nexts) = adj.get(u_usize) else {
                continue;
            };
            for &edge in nexts {
                let ncost = cost.saturating_add(edge.walk_sec);
                let nhops = hops.saturating_add(1);
                if ncost > MAX_PATHWAY_SEC || nhops > MAX_PATHWAY_HOPS {
                    continue;
                }
                let nsf = sf && edge.step_free;
                let nlen = combine_pathway_length(u_len, edge.length_m, edge.pathway_mode);
                if is_retained_boardable(edge.to) {
                    relax_target(&mut targets, edge.to, ncost, nsf, nlen.filter(|&l| l > 0.0));
                } else if nhops < MAX_PATHWAY_HOPS && is_pathway_intermediate(edge.to) {
                    let tidx = edge.to as usize;
                    let not_visited = gen_stamp.get(tidx).copied() != Some(cur_gen);
                    let prev_cost = best_cost.get(tidx).copied().unwrap_or(u32::MAX);
                    let prev_sf = best_sf.get(tidx).copied().unwrap_or(false);
                    let prev_hops = best_hops.get(tidx).copied().unwrap_or(u8::MAX);
                    let improve = not_visited
                        || ncost < prev_cost
                        || (ncost == prev_cost && nsf && !prev_sf)
                        || (ncost == prev_cost && nsf == prev_sf && nhops < prev_hops);
                    if improve {
                        if let Some(s) = gen_stamp.get_mut(tidx) {
                            *s = cur_gen;
                        }
                        if let Some(c) = best_cost.get_mut(tidx) {
                            *c = ncost;
                        }
                        if let Some(sf_slot) = best_sf.get_mut(tidx) {
                            *sf_slot = nsf;
                        }
                        if let Some(h_slot) = best_hops.get_mut(tidx) {
                            *h_slot = nhops;
                        }
                        let len_idx = u32::try_from(len_bits_store.len()).ok();
                        if len_idx.is_some() {
                            len_bits_store.push(nlen);
                        }
                        heap.push(Reverse((ncost, !nsf, nhops, edge.to, len_idx)));
                    }
                }
            }
        }

        let Some((from_raw, _)) = staged_stops.get(src_usize) else {
            continue;
        };
        let mut dst_list: Vec<(u32, PathwayTargetVal)> = targets.drain().collect();
        dst_list.sort_by_key(|&(dst, _)| dst);
        for (dst, (walk_sec, step_free, length_m)) in dst_list {
            let Some((to_raw, _)) = staged_stops.get(dst as usize) else {
                continue;
            };
            contracted.push(ContractedPathway {
                from_id: from_raw.id.clone(),
                from_level: from_raw.level,
                to_id: to_raw.id.clone(),
                to_level: to_raw.level,
                walk_sec,
                step_free,
                length_m,
                is_inter_level: from_raw.level != to_raw.level,
            });
        }
    }

    Ok((contracted, bad))
}

pub(crate) type RawStopTimeRow = (u32, Option<i64>, Option<i64>, u32, bool, bool);
pub(crate) type RawStopTimeMap = HashMap<usize, Vec<RawStopTimeRow>>;

pub(crate) fn trip_has_overnight_stop(rows: &[RawStopTimeRow]) -> bool {
    rows.iter().any(|(_, arr_off, dep_off, ..)| {
        arr_off.is_some_and(|s| s >= 86_400) || dep_off.is_some_and(|s| s >= 86_400)
    })
}
pub(crate) type RawTransferRow = (StopId, StopId, u32);

pub(crate) fn parse_transfers(
    reader: &mut FeedReader,
) -> Result<(Vec<RawTransferRow>, u64), IngestError> {
    let feed_id = reader.feed_id.clone();
    let res = reader.with_entry_reader("transfers.txt", |r| {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .buffer_capacity(CSV_BUF_BYTES)
            .from_reader(r);
        let headers = match rdr.headers() {
            Ok(h) => h.clone(),
            Err(e) if matches!(e.kind(), csv::ErrorKind::Io(_)) => {
                return Err(IngestError::Csv {
                    feed: feed_id.clone(),
                    file: "transfers.txt".to_string(),
                    reason: e.to_string(),
                });
            }
            Err(_) => return Ok((Vec::new(), 0)),
        };
        let hmap = header_index(&headers);
        let mut out = Vec::new();
        let mut bad = 0u64;
        let mut rec = StringRecord::new();
        loop {
            match rdr.read_record(&mut rec) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) if matches!(e.kind(), csv::ErrorKind::Io(_)) => {
                    return Err(IngestError::Csv {
                        feed: feed_id.clone(),
                        file: "transfers.txt".to_string(),
                        reason: e.to_string(),
                    });
                }
                Err(_) => {
                    bad = bad.saturating_add(1);
                    continue;
                }
            }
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
    })?;
    Ok(res.unwrap_or_else(|| (Vec::new(), 0)))
}

pub(crate) struct ActiveTrip {
    pub(crate) trip_id: TripId,
    pub(crate) route_id: String,
    pub(crate) service_id: String,
    pub(crate) short_name: String,
    pub(crate) headsign: String,
    pub(crate) direction_id: Option<u8>,
    pub(crate) block_id: Option<String>,
}

fn parse_trips(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    route_meta: &HashMap<String, RouteMeta>,
    filtered_routes: &HashSet<String>,
    active_services: &HashMap<String, Vec<NaiveDate>>,
) -> Result<(Vec<ActiveTrip>, u64), IngestError> {
    reader.with_required_entry_reader("trips.txt", |r| {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .buffer_capacity(CSV_BUF_BYTES)
            .from_reader(r);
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
        let mut rec = StringRecord::new();

        loop {
            match rdr.read_record(&mut rec) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) if matches!(e.kind(), csv::ErrorKind::Io(_)) => {
                    return Err(IngestError::Csv {
                        feed: feed_id.as_str().to_string(),
                        file: "trips.txt".to_string(),
                        reason: e.to_string(),
                    });
                }
                Err(_) => {
                    bad = bad.saturating_add(1);
                    continue;
                }
            }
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
    })
}

pub(crate) fn parse_stop_times(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    active_trips: &[ActiveTrip],
    stop_keys: &HashMap<String, u32>,
    out: &mut RawStopTimeMap,
) -> Result<u64, IngestError> {
    let mut trip_idx_map: HashMap<&[u8], usize> = HashMap::with_capacity(active_trips.len());
    for (i, at) in active_trips.iter().enumerate() {
        trip_idx_map.insert(at.trip_id.as_str().as_bytes(), i);
    }

    reader.with_required_entry_reader("stop_times.txt", |r| {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .buffer_capacity(CSV_BUF_BYTES)
            .from_reader(r);
        let headers = rdr
            .byte_headers()
            .map_err(|e| IngestError::Csv {
                feed: feed_id.as_str().to_string(),
                file: "stop_times.txt".to_string(),
                reason: e.to_string(),
            })?
            .clone();
        if trip_idx_map.is_empty() {
            return Ok(0);
        }
        let hmap = header_index_bytes(&headers);
        let col_trip_id = hmap.get("trip_id").copied();
        let col_stop_id = hmap.get("stop_id").copied();
        let col_seq = hmap.get("stop_sequence").copied();
        let col_arr = hmap.get("arrival_time").copied();
        let col_dep = hmap.get("departure_time").copied();
        let col_pickup = hmap.get("pickup_type").copied();
        let col_drop_off = hmap.get("drop_off_type").copied();

        let mut bad = 0u64;
        let mut rec = ByteRecord::new();

        loop {
            match rdr.read_byte_record(&mut rec) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) if matches!(e.kind(), csv::ErrorKind::Io(_)) => {
                    return Err(IngestError::Csv {
                        feed: feed_id.as_str().to_string(),
                        file: "stop_times.txt".to_string(),
                        reason: e.to_string(),
                    });
                }
                Err(_) => {
                    bad = bad.saturating_add(1);
                    continue;
                }
            }
            // Fast reject before touching or UTF-8 validating any other column.
            let tid = trim_gtfs_bytes(col_bytes(&rec, col_trip_id));
            let Some(&at_idx) = trip_idx_map.get(tid) else {
                continue;
            };
            let Some(stop_id_str) = col_bytes_str(&rec, col_stop_id) else {
                bad = bad.saturating_add(1);
                continue;
            };
            let Some(&skey) = stop_keys.get(stop_id_str) else {
                bad = bad.saturating_add(1);
                continue;
            };
            let Some(Ok(seq)) = col_bytes_str(&rec, col_seq).map(str::parse::<u32>) else {
                bad = bad.saturating_add(1);
                continue;
            };
            let Some(arr_raw) = col_bytes_str(&rec, col_arr) else {
                bad = bad.saturating_add(1);
                continue;
            };
            let Some(dep_raw) = col_bytes_str(&rec, col_dep) else {
                bad = bad.saturating_add(1);
                continue;
            };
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
            let pickup = trim_gtfs_bytes(col_bytes(&rec, col_pickup)) != b"1";
            let drop_off = trim_gtfs_bytes(col_bytes(&rec, col_drop_off)) != b"1";
            out.entry(at_idx)
                .or_default()
                .push((skey, arr_off, dep_off, seq, pickup, drop_off));
        }
        Ok(bad)
    })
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
    fn with_entry_reader_rejects_oversized_zip_and_dir_stream() {
        let csv_payload = {
            let mut s = String::from("trip_id,stop_id,stop_sequence,arrival_time,departure_time\n");
            for i in 0..200 {
                s.push_str(&format!("T{i},S1,{i},08:00:00,08:00:00\n"));
            }
            s
        };
        let payload_len = csv_payload.len() as u64;
        assert!(payload_len > 1024);

        let dir = std::env::temp_dir().join(format!("rtr_gtfs_stream_lim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("feed.zip");
        write_zip(&zip_path, &[("stop_times.txt", &csv_payload)]);
        std::fs::write(dir.join("stop_times.txt"), &csv_payload).unwrap();

        let fid = FeedId::new("stream_lim").unwrap();
        for source in [
            FeedSource::ZipPath(zip_path),
            FeedSource::Directory(dir.clone()),
        ] {
            let mut reader = FeedReader::open(&fid, &source).unwrap();
            // Exact limit succeeds cleanly.
            let rows = reader
                .with_entry_reader_with_limit("stop_times.txt", payload_len, |r| {
                    let mut rdr = ReaderBuilder::new().has_headers(true).from_reader(r);
                    let mut rec = ByteRecord::new();
                    let mut count = 0usize;
                    while rdr.read_byte_record(&mut rec).unwrap() {
                        count += 1;
                    }
                    Ok(count)
                })
                .unwrap()
                .unwrap();
            assert_eq!(rows, 200);

            // Even if the inner CSV closure ignores read errors and returns Ok,
            // `with_entry_reader_with_limit` must still return InvalidZip.
            let err = reader
                .with_entry_reader_with_limit("stop_times.txt", 1024, |r| {
                    let mut rdr = ReaderBuilder::new().has_headers(true).from_reader(r);
                    let mut rec = ByteRecord::new();
                    while let Ok(true) = rdr.read_byte_record(&mut rec) {}
                    Ok(())
                })
                .unwrap_err();
            assert!(
                matches!(err, IngestError::InvalidZip { .. }),
                "expected InvalidZip for oversize stream, got {err:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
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

    #[test]
    fn rail_route_type_filter_matches_gtfs_spec() {
        // Standard rail and GTFS extended rail 100..=117.
        assert!(is_rail_route_type(2));
        for rt in 100..=117 {
            assert!(is_rail_route_type(rt), "expected rail for route_type {rt}");
        }
        // Non-rail modes: tram, metro/subway, bus, ferry, cable/gondola/funicular/etc.
        for rt in [
            0, 1, 3, 4, 5, 6, 7, 11, 12, 99, 118, 400, 401, 405, 700, 701, 716, 900, 906, 1000,
            1021, 1300,
        ] {
            assert!(
                !is_rail_route_type(rt),
                "expected non-rail for route_type {rt}"
            );
        }
    }

    #[test]
    fn classify_service_class_distinguishes_fv_and_rv_in_unified_feed() {
        for (short_name, rt, want_cls, want_ld) in [
            ("ICE 22", 101, "ICE", true),
            ("IC 2010", 102, "IC", true),
            ("EC 8", 2, "EC", true),
            ("ECE 52", 2, "ECE", true),
            ("FLX 10", 102, "FLX", true),
            ("NJ 470", 105, "NJ", true),
            ("EN 420", 105, "EN", true),
            ("TGV 9570", 101, "TGV", true),
            ("THA", 101, "THA", true),
            ("THA 9400", 2, "THA", true),
            ("ECM", 102, "ECM", true),
            ("ECM 1", 2, "ECM", true),
            ("RJ 62", 101, "RJ", true),
            ("RJX 63", 101, "RJX", true),
            ("EST 9400", 101, "EST", true),
            ("ES 12", 102, "ES", true),
            ("RE 1", 106, "RE", false),
            ("RB 42", 106, "RB", false),
            ("S1", 109, "S", false),
            ("S 41", 109, "S", false),
            ("IRE 1", 106, "IRE", false),
            ("MEX 12", 106, "MEX", false),
            ("FEX", 106, "FEX", false),
            ("STB 1", 106, "STB", false),
            ("ERX 4", 106, "ERX", false),
            ("X99", 101, "ICE", true),
            ("X98", 102, "FV", true),
            ("", 102, "FV", true),
            ("X97", 103, "IC", true),
            ("X96", 106, "RE", false),
            ("X95", 109, "S", false),
            ("ESP 5", 106, "RE", false),
            ("ESP 5", 2, "REG", false),
        ] {
            let got = classify_service_class(FeedKind::Other, short_name, rt);
            assert_eq!(
                got,
                (want_cls.to_string(), want_ld),
                "unexpected classification for {short_name} (route_type={rt})"
            );
        }
    }

    fn write_zip(path: &Path, files: &[(&str, &str)]) {
        let f = File::create(path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for (name, body) in files {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(body.as_bytes()).unwrap();
        }
        zw.finish().unwrap();
    }

    #[test]
    fn unified_single_zip_all_mode_rail_only_keeps_only_ice_fv_and_re_rv() {
        let dir =
            std::env::temp_dir().join(format!("rtr_gtfs_unified_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("delfi_static.zip");

        let files = [
            (
                "agency.txt",
                "agency_id,agency_name,agency_timezone\nA_FV,DB Fernverkehr,Europe/Berlin\nA_RV,DB Regio,Europe/Berlin\nA_CITY,City Transit,Europe/Berlin\n",
            ),
            (
                "calendar.txt",
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nD,1,1,1,1,1,1,1,20260101,20261231\n",
            ),
            (
                "stops.txt",
                concat!(
                    "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
                    "ST_PARENT,Hauptbahnhof,50.107,8.663,1,\n",
                    "S_RAIL1,Hbf Gleis 1,50.1071,8.6631,0,ST_PARENT\n",
                    "S_RAIL2,Zielbahnhof,50.200,8.700,0,\n",
                    "S_BUS,Bus Stop,50.300,8.800,0,\n",
                    "S_TRAM,Tram Stop,50.310,8.810,0,\n",
                    "S_METRO,U-Bahn Stop,50.320,8.820,0,\n",
                    "S_FERRY,Ferry Pier,50.330,8.830,0,\n",
                ),
            ),
            (
                "routes.txt",
                concat!(
                    "route_id,agency_id,route_short_name,route_type\n",
                    "R_ICE,A_FV,ICE 22,101\n",
                    "R_RE,A_RV,RE 1,106\n",
                    "R_BUS,A_CITY,Bus 42,700\n",
                    "R_TRAM,A_CITY,Tram 11,900\n",
                    "R_METRO,A_CITY,U1,400\n",
                    "R_FERRY,A_CITY,F1,1000\n",
                ),
            ),
            (
                "trips.txt",
                concat!(
                    "route_id,service_id,trip_id\n",
                    "R_ICE,D,T_ICE\n",
                    "R_RE,D,T_RE\n",
                    "R_BUS,D,T_BUS\n",
                    "R_TRAM,D,T_TRAM\n",
                    "R_METRO,D,T_METRO\n",
                    "R_FERRY,D,T_FERRY\n",
                ),
            ),
            (
                "stop_times.txt",
                concat!(
                    "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
                    "T_ICE,10:00:00,10:00:00,S_RAIL1,1\n",
                    "T_ICE,10:45:00,10:45:00,S_RAIL2,2\n",
                    "T_RE,10:15:00,10:15:00,S_RAIL1,1\n",
                    "T_RE,11:15:00,11:15:00,S_RAIL2,2\n",
                    "T_BUS,09:00:00,09:00:00,S_BUS,1\n",
                    "T_BUS,09:20:00,09:20:00,S_RAIL1,2\n",
                    "T_TRAM,09:05:00,09:05:00,S_TRAM,1\n",
                    "T_TRAM,09:25:00,09:25:00,S_RAIL1,2\n",
                    "T_METRO,09:10:00,09:10:00,S_METRO,1\n",
                    "T_METRO,09:30:00,09:30:00,S_RAIL1,2\n",
                    "T_FERRY,09:15:00,09:15:00,S_FERRY,1\n",
                    "T_FERRY,09:35:00,09:35:00,S_RAIL2,2\n",
                ),
            ),
        ];
        write_zip(&zip_path, &files);

        let date = NaiveDate::from_ymd_opt(2026, 6, 15).unwrap();

        // Default (single-feed override off) rejects missing fv_free.zip / rv_free.zip.
        let default_opts = IngestOptions::for_date(date).with_rail_only(true);
        assert!(matches!(
            ingest_gtfs_pair_from_dir(&dir, &default_opts),
            Err(IngestError::MissingFile { .. })
        ));

        // With allow_single_feed_override + rail_only, discovers delfi_static.zip,
        // keeps only ICE (FV) and RE (RV), drops unreferenced non-rail stops, and
        // reports zero bad rows.
        let mut opts = IngestOptions::for_date(date).with_rail_only(true);
        opts.allow_single_feed_override = true;
        let (tt, report) = ingest_gtfs_pair_from_dir(&dir, &opts).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(report.bad_trip_rows, 0);
        assert_eq!(report.bad_stop_rows, 0);
        assert_eq!(report.bad_stop_time_rows, 0);
        assert_eq!(report.bad_route_rows, 0);
        assert_eq!(tt.n_trips(), 2);

        let ice_idx = tt.trip_idx(&TripId::new("T_ICE").unwrap(), date).unwrap();
        let re_idx = tt.trip_idx(&TripId::new("T_RE").unwrap(), date).unwrap();
        let ice_line = tt.line(tt.trip(ice_idx).unwrap().line).unwrap();
        let re_line = tt.line(tt.trip(re_idx).unwrap().line).unwrap();
        assert_eq!(ice_line.service_class, "ICE");
        assert!(ice_line.is_long_distance);
        assert_eq!(re_line.service_class, "RE");
        assert!(!re_line.is_long_distance);

        assert!(tt.trip_idx(&TripId::new("T_BUS").unwrap(), date).is_none());
        assert!(tt.trip_idx(&TripId::new("T_TRAM").unwrap(), date).is_none());
        assert!(
            tt.trip_idx(&TripId::new("T_METRO").unwrap(), date)
                .is_none()
        );
        assert!(
            tt.trip_idx(&TripId::new("T_FERRY").unwrap(), date)
                .is_none()
        );

        // Rail stops + parent station retained; unreferenced non-rail stops skipped.
        assert!(tt.stop_idx_str("S_RAIL1").is_some());
        assert!(tt.stop_idx_str("S_RAIL2").is_some());
        assert!(tt.stop_idx_str("ST_PARENT").is_some());
        assert!(tt.stop_idx_str("S_BUS").is_none());
        assert!(tt.stop_idx_str("S_TRAM").is_none());
        assert!(tt.stop_idx_str("S_METRO").is_none());
        assert!(tt.stop_idx_str("S_FERRY").is_none());
    }

    #[test]
    fn single_unified_zip_discovers_arbitrary_sole_zip() {
        let dir =
            std::env::temp_dir().join(format!("rtr_gtfs_sole_zip_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_zip(
            &dir.join("20261222_fahrplaene.zip"),
            &[
                ("agency.txt", "agency_id,agency_timezone\nA,Europe/Berlin\n"),
                (
                    "calendar.txt",
                    "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nD,1,1,1,1,1,1,1,20260101,20261231\n",
                ),
                (
                    "stops.txt",
                    "stop_id,stop_name,stop_lat,stop_lon\nS1,A,50.0,8.0\nS2,B,50.1,8.1\n",
                ),
                (
                    "routes.txt",
                    "route_id,agency_id,route_short_name,route_type\nR1,A,RE 5,106\n",
                ),
                ("trips.txt", "route_id,service_id,trip_id\nR1,D,T1\n"),
                (
                    "stop_times.txt",
                    "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,08:00:00,08:00:00,S1,1\nT1,08:30:00,08:30:00,S2,2\n",
                ),
            ],
        );

        let date = NaiveDate::from_ymd_opt(2026, 6, 15).unwrap();
        let mut opts = IngestOptions::for_date(date).with_rail_only(true);
        opts.allow_single_feed_override = true;
        let (tt, report) = ingest_gtfs_pair_from_dir(&dir, &opts).unwrap();
        assert_eq!(tt.n_trips(), 1);
        assert_eq!(report.bad_trip_rows, 0);

        // Two unrelated zips in the dir should fail cleanly instead of guessing.
        write_zip(&dir.join("other.zip"), &[]);
        assert!(matches!(
            ingest_gtfs_pair_from_dir(&dir, &opts),
            Err(IngestError::MissingFile { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn levels_txt_and_pathways_contraction_work_under_rail_only() {
        let dir = std::env::temp_dir().join(format!(
            "rtr_gtfs_levels_pathways_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("delfi_test.zip");

        let files = [
            (
                "agency.txt",
                "agency_id,agency_name,agency_timezone\nA,DB,Europe/Berlin\n",
            ),
            (
                "calendar.txt",
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nD,1,1,1,1,1,1,1,20260101,20261231\n",
            ),
            (
                "levels.txt",
                "\"level_id\",\"level_index\"\n\"5\",1\n\"6\",2\n\"2\",0\n\"3\",-3\n",
            ),
            (
                "stops.txt",
                concat!(
                    "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,level_id,platform_code\n",
                    "de:08111:6115,Hauptbahnhof,48.78473,9.183172,1,,,\n",
                    "de:08111:6115:1:1,Hauptbahnhof,48.78473,9.183172,0,de:08111:6115,5,1\n",
                    "de:08111:6115:1:2,Hauptbahnhof,48.78474,9.183180,0,de:08111:6115,5,2\n",
                    "de:08111:6115:1:99,Hauptbahnhof,48.78475,9.183190,0,de:08111:6115,5,99\n",
                    "de:08111:6115:66,Hauptbahnhof,48.78450,9.182800,3,de:08111:6115,2,\n",
                    "de:08111:6115:65,Hauptbahnhof,48.78410,9.182000,2,de:08111:6115,2,\n",
                    "de:08111:6118,Hauptbahnhof (tief),48.783386,9.180225,1,,,\n",
                    "de:08111:6118:1:101,Hauptbahnhof (tief),48.783386,9.180225,0,de:08111:6118,3,101\n",
                    "de:11000:900003201:3:54,S+U Berlin Hauptbahnhof,52.5251,13.3694,0,,6,15\n",
                    "DEST,Dest,48.9000,9.2000,0,,2,1\n",
                ),
            ),
            (
                "routes.txt",
                "route_id,agency_id,route_short_name,route_type\nR_ICE,A,ICE 1,101\nR_S,A,S 1,109\n",
            ),
            (
                "trips.txt",
                "route_id,service_id,trip_id\nR_ICE,D,T_ICE\nR_S,D,T_S\n",
            ),
            (
                "stop_times.txt",
                concat!(
                    "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
                    "T_ICE,10:00:00,10:00:00,de:08111:6115:1:1,1\n",
                    "T_ICE,10:15:00,10:15:00,de:11000:900003201:3:54,2\n",
                    "T_ICE,10:30:00,10:30:00,DEST,3\n",
                    "T_S,10:20:00,10:20:00,de:08111:6118:1:101,1\n",
                    "T_S,10:30:00,10:30:00,de:08111:6115:1:2,2\n",
                    "T_S,10:45:00,10:45:00,DEST,3\n",
                ),
            ),
            (
                "pathways.txt",
                concat!(
                    "pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time,length,stair_count\n",
                    // 1 -> 66 (GenericNode) -> 65 (Entrance) -> 101 (Tief), with stairs on 65->101
                    "P1,de:08111:6115:1:1,de:08111:6115:66,1,1,80,100.0,0\n",
                    "P2,de:08111:6115:66,de:08111:6115:65,1,1,100,150.0,0\n",
                    // Parallel mode=2 (stairs, 60s) vs mode=4 (escalator, 60s) -> escalator wins tie
                    "P3a,de:08111:6115:65,de:08111:6118:1:101,2,1,60,40.0,20\n",
                    "P3b,de:08111:6115:65,de:08111:6118:1:101,4,1,60,40.0,0\n",
                    // Length-only fallback (traversal_time=0, length=55.0 -> ceil(55 / 1.1) = 50s)
                    "P4,de:08111:6115:1:1,de:08111:6115:1:2,2,0,0,55.0,15\n",
                ),
            ),
        ];
        write_zip(&zip_path, &files);

        let date = NaiveDate::from_ymd_opt(2026, 6, 15).unwrap();
        let mut opts = IngestOptions::for_date(date).with_rail_only(true);
        opts.allow_single_feed_override = true;
        let (tt, report) = ingest_gtfs_pair_from_dir(&dir, &opts).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(report.bad_level_rows, 0);
        assert_eq!(report.bad_pathway_rows, 0);

        let s1 = tt.stop_idx_str("de:08111:6115:1:1").unwrap();
        let s2 = tt.stop_idx_str("de:08111:6115:1:2").unwrap();
        let s101 = tt.stop_idx_str("de:08111:6118:1:101").unwrap();
        let s_ber_oben = tt.stop_idx_str("de:11000:900003201:3:54").unwrap();
        // level_index=1 with name "Hauptbahnhof" -> Surface; level_index=2 -> Oben; level_index=-3 -> Tief.
        assert_eq!(tt.stop(s1).unwrap().level, LevelTag::Surface);
        assert_eq!(tt.stop(s_ber_oben).unwrap().level, LevelTag::Oben);
        assert_eq!(tt.stop(s101).unwrap().level, LevelTag::Tief);
        // Entrance & GenericNode stops were pruned by rail_only after contraction.
        assert!(tt.stop_idx_str("de:08111:6115:66").is_none());
        assert!(tt.stop_idx_str("de:08111:6115:65").is_none());
        // Unreferenced platform 1:99 was pruned by rail_only.
        assert!(tt.stop_idx_str("de:08111:6115:1:99").is_none());

        // Same-level pathway fallback from length=55.0m (55/1.1 = 50s), mode=2 (step_free=false).
        let same_lvl = tt
            .pathway_prior(s1, s2)
            .expect("missing same-level pathway prior");
        assert_eq!(same_lvl.walk_sec, 50);
        assert!(!same_lvl.step_free);
        assert_eq!(same_lvl.pathway_length_m, Some(55.0));
        let fp_12 = tt
            .footpaths_from(s1)
            .iter()
            .find(|f| f.to == s2)
            .expect("missing s1->s2 footpath");
        assert_eq!(fp_12.walk_sec, 50);

        // Contracted inter-level edge s1 <-> s101 preserves 240s, step_free=true, and 290m length.
        let edge = tt
            .inter_level_from(s1)
            .iter()
            .find(|e| e.to == s101)
            .expect("missing contracted surface->tief inter-level edge");
        assert_eq!(edge.walk_sec, 240);
        assert!(edge.step_free);
        assert_eq!(tt.pathway_length_m(s1, s101), Some(290.0));
        assert_eq!(tt.pathway_length_m(s101, s1), Some(290.0));

        let fp = tt
            .footpaths_from(s1)
            .iter()
            .find(|f| f.to == s101)
            .expect("missing contracted footpath");
        assert_eq!(fp.walk_sec, 240);
        assert!(fp.step_free);
    }

    #[test]
    fn overnight_carryover_keeps_only_post_midnight_trips_from_previous_day() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/synthetic");
        let today = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let yesterday = today.pred_opt().unwrap();
        let opts = IngestOptions::for_date(today)
            .with_rail_only(true)
            .with_overnight_carryover_date(Some(yesterday));
        let (tt, _report) = ingest_gtfs_pair_from_dir(&dir, &opts).unwrap();

        let mut prev_day_trips: Vec<&str> = Vec::new();
        let mut today_trips: Vec<&str> = Vec::new();
        for idx in 0..tt.n_trips() {
            let tidx = rtr_timetable::TripIdx(idx as u32);
            let tr = tt.trip(tidx).unwrap();
            if tr.service_date == yesterday {
                prev_day_trips.push(tr.id.as_str());
            } else if tr.service_date == today {
                today_trips.push(tr.id.as_str());
            }
        }
        assert_eq!(
            prev_day_trips,
            vec!["T_S1_OB"],
            "expected only the 23:50->24:15 overnight trip from yesterday"
        );
        assert!(
            today_trips.contains(&"T_RE70_1020") && today_trips.contains(&"T_S1_OB"),
            "expected full primary schedule on today: {today_trips:?}"
        );
        assert_eq!(tt.service_dates(), &[yesterday, today]);
        assert_eq!(tt.primary_service_dates(), &[today]);
    }
}
