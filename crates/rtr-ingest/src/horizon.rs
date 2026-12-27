//! Compact in-memory rail template horizon index supporting full multi-month
//! GTFS calendar spans (e.g., official DELFI's 117-day `2026-12-05..2027-03-31`
//! window) without eagerly materializing millions of dated trips.
//!
//! # Memory & Performance
//! - Stores each GTFS trip **once** as a template with a compact service-date
//!   bitset (`u64` words) and flat contiguous `Vec<CompactStopTime>` (20 bytes
//!   per stop event; ~54 MB for all ~2.7M DELFI rail stop times).
//! - Streams directly from `.zip` archives without unpacking to disk.
//! - Materializes any requested date (plus optional previous-day overnight
//!   carry-over trips) into a standard immutable [`Timetable`] with exact
//!   per-stop timezone DST resolution (`service_day_anchor_utc`).
//! - `#![forbid(unsafe_code)]`, `#![deny(clippy::indexing_slicing)]`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use chrono::{Datelike, Days, NaiveDate, Weekday};
use csv::{ByteRecord, ReaderBuilder, StringRecord};
use rtr_core::{
    AgencyId, ClusterEpoch, FeedId, OpenLicense, OperatorUid, RouteId, StopId, TripId, TzId,
};
use rtr_timetable::{
    FeedIdx, FeedInfo, RawCoupling, RawInterLevelEdge, RawLine, RawStop, RawTransfer, RawTrip,
    StopTime, Timetable, TimetableBuilder, TransferPolicy, TzIdx, builder::RawPathwayPrior,
};

use crate::error::IngestError;
use crate::gtfs::{
    CSV_BUF_BYTES, FeedInput, FeedKind, FeedReader, FeedSource, InterLevelCsvRow, ParseReport,
    classify_service_class, classify_service_class_from_short_name, col, col_bytes, col_bytes_str,
    discover_single_unified_zip, header_index, header_index_bytes, is_db_rail_agency,
    is_rail_route_type, parse_agencies, parse_and_contract_pathways, parse_levels_csv,
    parse_levels_txt, parse_transfers, read_stops, trim_gtfs_bytes,
};
use crate::time::{parse_gtfs_time_sec, parse_tz, parse_yyyymmdd};

/// Default safety cap on a single feed's calendar span (400 days covers full
/// annual Fahrplanwechsel + overlap without unbounded bitset allocation).
pub const DEFAULT_MAX_HORIZON_SPAN_DAYS: u32 = 400;

/// Options controlling [`TemplateHorizon`] construction.
#[derive(Debug, Clone)]
pub struct HorizonOptions {
    pub cluster_epoch: ClusterEpoch,
    pub policy: TransferPolicy,
    /// Explicit override permitting FV-only or single unified feed ingestion.
    pub allow_single_feed_override: bool,
    pub extra_inter_level: Vec<InterLevelCsvRow>,
    pub extra_couplings: Vec<RawCoupling>,
    pub cluster_overrides: Vec<(StopId, u32)>,
    pub agency_allowlist: Option<HashSet<String>>,
    pub db_rail_only: bool,
    /// Retain only rail routes (`2` and `100..=117`). Defaults to `true` for
    /// compact multi-month horizons.
    pub rail_only: bool,
    /// Maximum allowed calendar span (days) for a single feed.
    pub max_span_days: u32,
}

impl Default for HorizonOptions {
    fn default() -> Self {
        Self {
            cluster_epoch: ClusterEpoch(1),
            policy: TransferPolicy::default(),
            allow_single_feed_override: true,
            extra_inter_level: Vec::new(),
            extra_couplings: Vec::new(),
            cluster_overrides: Vec::new(),
            agency_allowlist: None,
            db_rail_only: false,
            rail_only: true,
            max_span_days: DEFAULT_MAX_HORIZON_SPAN_DAYS,
        }
    }
}

/// Compact per-feed table of service-date bitsets covering
/// `[origin_date, origin_date + num_days - 1]`.
#[derive(Debug, Clone)]
struct ServiceMaskTable {
    origin_date: NaiveDate,
    num_days: u32,
    words_per_mask: usize,
    /// Flat bitset storage: service `idx` occupies
    /// `masks[idx * words_per_mask .. (idx + 1) * words_per_mask]`.
    masks: Vec<u64>,
}

impl ServiceMaskTable {
    #[inline]
    fn day_offset(&self, date: NaiveDate) -> Option<usize> {
        let diff = date.signed_duration_since(self.origin_date).num_days();
        if diff < 0 {
            return None;
        }
        let off = u32::try_from(diff).ok()?;
        if off >= self.num_days {
            return None;
        }
        usize::try_from(off).ok()
    }

    #[inline]
    fn is_active(&self, service_idx: u32, date: NaiveDate) -> bool {
        let Some(day_off) = self.day_offset(date) else {
            return false;
        };
        let word_off = day_off / 64;
        let bit = day_off % 64;
        let Some(base) = (service_idx as usize).checked_mul(self.words_per_mask) else {
            return false;
        };
        let Some(&word) = self.masks.get(base.saturating_add(word_off)) else {
            return false;
        };
        (word & (1u64 << bit)) != 0
    }

    fn set_bit(&mut self, service_idx: usize, day_off: usize, val: bool) {
        let word_off = day_off / 64;
        let bit = day_off % 64;
        if let Some(base) = service_idx.checked_mul(self.words_per_mask)
            && let Some(word) = self.masks.get_mut(base.saturating_add(word_off))
        {
            if val {
                *word |= 1u64 << bit;
            } else {
                *word &= !(1u64 << bit);
            }
        }
    }

    fn active_dates_into(&self, service_idx: u32, out: &mut BTreeSet<NaiveDate>) {
        let Some(base) = (service_idx as usize).checked_mul(self.words_per_mask) else {
            return;
        };
        let Some(slice) = self
            .masks
            .get(base..base.saturating_add(self.words_per_mask))
        else {
            return;
        };
        for (wi, &word) in slice.iter().enumerate() {
            let mut rem = word;
            while rem != 0 {
                let tz = rem.trailing_zeros();
                let day_off = (wi as u64).saturating_mul(64).saturating_add(u64::from(tz));
                if day_off < u64::from(self.num_days)
                    && let Some(d) = self.origin_date.checked_add_days(Days::new(day_off))
                {
                    out.insert(d);
                }
                rem &= rem.wrapping_sub(1);
            }
        }
    }

    fn mask_is_non_empty(&self, service_idx: usize) -> bool {
        let Some(base) = service_idx.checked_mul(self.words_per_mask) else {
            return false;
        };
        self.masks
            .get(base..base.saturating_add(self.words_per_mask))
            .is_some_and(|slice| slice.iter().any(|&w| w != 0))
    }
}

/// Compact 20-byte stop event storing GTFS seconds-since-local-midnight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CompactStopTime {
    stop_key: u32,
    arr_sec: i32,
    dep_sec: i32,
    seq: u32,
    flags: u8,
}

impl CompactStopTime {
    const FLAG_PICKUP: u8 = 1 << 0;
    const FLAG_DROP_OFF: u8 = 1 << 1;

    #[inline]
    fn from_parts(
        stop_key: u32,
        arr_sec: i32,
        dep_sec: i32,
        seq: u32,
        pickup: bool,
        drop_off: bool,
    ) -> Self {
        let mut flags = 0u8;
        if pickup {
            flags |= Self::FLAG_PICKUP;
        }
        if drop_off {
            flags |= Self::FLAG_DROP_OFF;
        }
        Self {
            stop_key,
            arr_sec,
            dep_sec,
            seq,
            flags,
        }
    }

    #[inline]
    const fn pickup(self) -> bool {
        (self.flags & Self::FLAG_PICKUP) != 0
    }

    #[inline]
    const fn drop_off(self) -> bool {
        (self.flags & Self::FLAG_DROP_OFF) != 0
    }
}

/// Compact template trip (stored once across the entire calendar span).
#[derive(Debug, Clone)]
struct CompactTrip {
    feed: FeedIdx,
    line_key: u32,
    trip_id: TripId,
    service_idx: u32,
    short_name: String,
    headsign: String,
    direction_id: Option<u8>,
    block_id: Option<String>,
    st_start: u32,
    st_len: u32,
    has_overnight: bool,
}

#[derive(Debug, Clone)]
struct HorizonStop {
    raw: RawStop,
    tz_idx: TzIdx,
}

/// Compact in-memory template timetable covering a full multi-month feed span.
#[derive(Debug, Clone)]
pub struct TemplateHorizon {
    cluster_epoch: ClusterEpoch,
    policy: TransferPolicy,
    feeds: Vec<FeedInfo>,
    tz_ids: Vec<TzId>,
    tz_parsed: Vec<chrono_tz::Tz>,
    stops: Vec<HorizonStop>,
    stop_key_by_id: HashMap<StopId, u32>,
    lines: Vec<RawLine>,
    line_tz_idx: Vec<TzIdx>,
    transfers: Vec<RawTransfer>,
    inter_level: Vec<RawInterLevelEdge>,
    pathway_priors: Vec<RawPathwayPrior>,
    extra_couplings: Vec<RawCoupling>,
    cluster_overrides: Vec<(StopId, u32)>,
    service_tables: Vec<ServiceMaskTable>,
    trips: Vec<CompactTrip>,
    stop_times: Vec<CompactStopTime>,
    active_dates: Vec<NaiveDate>,
    active_date_set: HashSet<NaiveDate>,
}

impl TemplateHorizon {
    /// Returns `(min_active_date, max_active_date)` across all dates that have
    /// at least one valid template trip, or `None` if empty.
    pub fn date_bounds(&self) -> Option<(NaiveDate, NaiveDate)> {
        let min_d = self.active_dates.first().copied()?;
        let max_d = self.active_dates.last().copied()?;
        Some((min_d, max_d))
    }

    /// Returns all active service dates in sorted order.
    pub fn active_dates(&self) -> &[NaiveDate] {
        &self.active_dates
    }

    /// Returns all active service dates `>= from` in sorted order.
    pub fn active_dates_from(&self, from: NaiveDate) -> Vec<NaiveDate> {
        let start = self.active_dates.partition_point(|&d| d < from);
        self.active_dates.get(start..).unwrap_or(&[]).to_vec()
    }

    /// Returns `true` if at least one valid template trip runs on `date`.
    #[inline]
    pub fn covers_date(&self, date: NaiveDate) -> bool {
        self.active_date_set.contains(&date)
    }

    /// Number of unique template trips retained across the entire span.
    #[inline]
    pub fn template_trip_count(&self) -> usize {
        self.trips.len()
    }

    /// Total compact stop-time rows retained across all template trips.
    #[inline]
    pub fn template_stop_time_count(&self) -> usize {
        self.stop_times.len()
    }

    /// Number of stops retained in the template index.
    #[inline]
    pub fn stop_count(&self) -> usize {
        self.stops.len()
    }

    /// Source feed metadata (`FeedId`, `OpenLicense`, version, SHA-256).
    pub fn feeds(&self) -> &[FeedInfo] {
        &self.feeds
    }

    /// Loads a [`TemplateHorizon`] from either a single unified `.zip` file
    /// (e.g. `data/raw_delfi/delfi_static.zip`) or a directory containing
    /// `fv_free.zip + rv_free.zip` (or a single unified `.zip`).
    pub fn from_path(
        path: &Path,
        opts: &HorizonOptions,
    ) -> Result<(Self, ParseReport), IngestError> {
        if path.is_file() {
            let stem = path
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
                source: FeedSource::ZipPath(path.to_path_buf()),
            }];
            return Self::from_gtfs_feeds(&inputs, opts);
        }
        Self::from_dir(path, opts)
    }

    /// Loads a [`TemplateHorizon`] from a directory containing `fv_free`+`rv_free`
    /// or (when `opts.allow_single_feed_override`) a single unified `.zip`.
    pub fn from_dir(dir: &Path, opts: &HorizonOptions) -> Result<(Self, ParseReport), IngestError> {
        let fv_zip = dir.join("fv_free.zip");
        let rv_zip = dir.join("rv_free.zip");
        let fv_dir = dir.join("fv_free");
        let rv_dir = dir.join("rv_free");
        let has_fv = fv_zip.is_file() || fv_dir.is_dir();
        let has_rv = rv_zip.is_file() || rv_dir.is_dir();

        if !has_fv && !has_rv && opts.allow_single_feed_override {
            let single_path = discover_single_unified_zip(dir)?;
            return Self::from_path(&single_path, opts);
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
        Self::from_gtfs_feeds(&inputs, opts)
    }

    /// Streams one or more GTFS feeds into a compact [`TemplateHorizon`].
    pub fn from_gtfs_feeds(
        feeds: &[FeedInput],
        opts: &HorizonOptions,
    ) -> Result<(Self, ParseReport), IngestError> {
        if feeds.is_empty() {
            return Err(IngestError::NoFeeds);
        }
        let has_fv = feeds.iter().any(|f| f.kind == FeedKind::Fv);
        let has_rv = feeds.iter().any(|f| f.kind == FeedKind::Rv);
        if has_fv && !has_rv && !opts.allow_single_feed_override {
            return Err(IngestError::FvOnlyRejected);
        }

        let mut report = ParseReport::default();
        let mut feed_infos: Vec<FeedInfo> = Vec::with_capacity(feeds.len());
        let mut tz_ids: Vec<TzId> = Vec::new();
        let mut tz_parsed: Vec<chrono_tz::Tz> = Vec::new();
        let mut tz_map: HashMap<TzId, TzIdx> = HashMap::new();

        let intern_tz = |tz_id: &TzId,
                         tz_ids: &mut Vec<TzId>,
                         tz_parsed: &mut Vec<chrono_tz::Tz>,
                         tz_map: &mut HashMap<TzId, TzIdx>|
         -> Result<TzIdx, IngestError> {
            if let Some(&idx) = tz_map.get(tz_id) {
                return Ok(idx);
            }
            let parsed = parse_tz(tz_id)?;
            let idx = TzIdx::from_usize(tz_ids.len()).ok_or(IngestError::InvalidDate {
                value: "tz index overflow".to_string(),
            })?;
            tz_ids.push(tz_id.clone());
            tz_parsed.push(parsed);
            tz_map.insert(tz_id.clone(), idx);
            Ok(idx)
        };

        let mut stops: Vec<HorizonStop> = Vec::new();
        let mut stop_key_by_id: HashMap<StopId, u32> = HashMap::new();
        let mut lines: Vec<RawLine> = Vec::new();
        let mut line_tz_idx: Vec<TzIdx> = Vec::new();
        let mut service_tables: Vec<ServiceMaskTable> = Vec::with_capacity(feeds.len());
        let mut trips: Vec<CompactTrip> = Vec::new();
        let mut stop_times: Vec<CompactStopTime> = Vec::new();
        let mut pending_transfers: Vec<(StopId, StopId, u32)> = Vec::new();
        let mut pending_levels: Vec<InterLevelCsvRow> = opts.extra_inter_level.clone();
        let mut pending_pathway_priors: Vec<(StopId, StopId, u32, bool, Option<f32>)> = Vec::new();
        let mut active_date_set: BTreeSet<NaiveDate> = BTreeSet::new();

        for feed_in in feeds {
            let mut reader = FeedReader::open(&feed_in.id, &feed_in.source)?;
            let content_sha256 = reader.content_sha256.clone();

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

            let feed_idx =
                FeedIdx::from_usize(feed_infos.len()).ok_or(IngestError::InvalidDate {
                    value: "feed index overflow".to_string(),
                })?;
            feed_infos.push(FeedInfo {
                id: feed_in.id.clone(),
                license: feed_in.license,
                version: feed_version,
                content_sha256,
            });

            let (agency_tz_map, agency_name_map, default_feed_tz) =
                parse_agencies(&mut reader, &feed_in.id)?;
            let default_tz_idx =
                intern_tz(&default_feed_tz, &mut tz_ids, &mut tz_parsed, &mut tz_map)?;

            let (cal_table, sid_to_idx, bad_cal) =
                parse_calendar_bitsets(&mut reader, opts.max_span_days)?;
            report.bad_calendar_rows = report.bad_calendar_rows.saturating_add(bad_cal);

            // Parse routes.txt into global lines list.
            let (route_line_map, filtered_route_ids, bad_routes) = parse_routes_for_horizon(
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
                &mut lines,
                &mut line_tz_idx,
                &mut tz_ids,
                &mut tz_parsed,
                &mut tz_map,
            )?;
            report.bad_route_rows = report.bad_route_rows.saturating_add(bad_routes);

            let (mut feed_transfers, bad_tr) = parse_transfers(&mut reader)?;
            report.bad_transfer_rows = report.bad_transfer_rows.saturating_add(bad_tr);
            pending_transfers.append(&mut feed_transfers);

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
            let (levels_map, bad_levels_txt) = parse_levels_txt(&mut reader, &feed_in.id)?;
            report.bad_level_rows = report.bad_level_rows.saturating_add(bad_levels_txt);

            let (active_trips, bad_trips) = parse_trips_for_horizon(
                &mut reader,
                &feed_in.id,
                &route_line_map,
                &filtered_route_ids,
                &sid_to_idx,
            )?;
            report.bad_trip_rows = report.bad_trip_rows.saturating_add(bad_trips);

            let (staged_stops, staged_keys, bad_stops) = read_stops(
                &mut reader,
                &feed_in.id,
                feed_idx,
                &default_feed_tz,
                &levels_map,
            )?;
            report.bad_stop_rows = report.bad_stop_rows.saturating_add(bad_stops);

            let mut trip_rows: HashMap<usize, Vec<CompactStopTime>> =
                HashMap::with_capacity(active_trips.len());
            let bad_st = parse_stop_times_compact(
                &mut reader,
                &feed_in.id,
                &active_trips,
                &staged_keys,
                &mut trip_rows,
            )?;
            report.bad_stop_time_rows = report.bad_stop_time_rows.saturating_add(bad_st);

            let used_staged: Option<HashSet<u32>> = if opts.rail_only {
                let mut used: HashSet<u32> = HashSet::new();
                for rows in trip_rows.values() {
                    if rows.len() < 2 {
                        continue;
                    }
                    for st in rows {
                        used.insert(st.stop_key);
                    }
                }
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

            let mut staged_to_global: HashMap<u32, u32> = HashMap::with_capacity(
                used_staged
                    .as_ref()
                    .map_or(staged_stops.len(), HashSet::len),
            );
            for (idx, (raw_stop, explicit_tz)) in staged_stops.into_iter().enumerate() {
                let Ok(staged_idx) = u32::try_from(idx) else {
                    continue;
                };
                if let Some(ref used) = used_staged
                    && !used.contains(&staged_idx)
                {
                    continue;
                }
                let global_key = if let Some(&existing) = stop_key_by_id.get(&raw_stop.id) {
                    existing
                } else {
                    let tz_idx = match explicit_tz {
                        Some(ref tz_id) => {
                            intern_tz(tz_id, &mut tz_ids, &mut tz_parsed, &mut tz_map)
                                .unwrap_or(default_tz_idx)
                        }
                        None => default_tz_idx,
                    };
                    let key = u32::try_from(stops.len()).map_err(|_| IngestError::InvalidDate {
                        value: "stop index overflow".to_string(),
                    })?;
                    stop_key_by_id.insert(raw_stop.id.clone(), key);
                    stops.push(HorizonStop {
                        raw: raw_stop,
                        tz_idx,
                    });
                    key
                };
                staged_to_global.insert(staged_idx, global_key);
            }

            // Pack valid template trips into contiguous Vec<CompactStopTime>.
            let mut used_service_idxs: HashSet<u32> = HashSet::new();
            for (at_idx, at) in active_trips.into_iter().enumerate() {
                let Some(mut rows) = trip_rows.remove(&at_idx) else {
                    continue;
                };
                if rows.len() < 2 {
                    continue;
                }
                rows.sort_by_key(|st| st.seq);
                let mut prev_dep = i32::MIN;
                let mut valid = true;
                let mut has_overnight = false;
                for st in &mut rows {
                    if st.arr_sec < prev_dep || st.dep_sec < st.arr_sec {
                        valid = false;
                        break;
                    }
                    let Some(&mapped) = staged_to_global.get(&st.stop_key) else {
                        valid = false;
                        break;
                    };
                    st.stop_key = mapped;
                    prev_dep = st.dep_sec;
                    if st.arr_sec >= 86_400 || st.dep_sec >= 86_400 {
                        has_overnight = true;
                    }
                }
                if !valid {
                    report.bad_stop_time_rows = report.bad_stop_time_rows.saturating_add(1);
                    continue;
                }
                let Ok(st_start) = u32::try_from(stop_times.len()) else {
                    return Err(IngestError::InvalidDate {
                        value: "stop_times index overflow".to_string(),
                    });
                };
                let Ok(st_len) = u32::try_from(rows.len()) else {
                    continue;
                };
                stop_times.extend_from_slice(&rows);
                used_service_idxs.insert(at.service_idx);
                trips.push(CompactTrip {
                    feed: feed_idx,
                    line_key: at.line_key,
                    trip_id: at.trip_id,
                    service_idx: at.service_idx,
                    short_name: at.short_name,
                    headsign: at.headsign,
                    direction_id: at.direction_id,
                    block_id: at.block_id,
                    st_start,
                    st_len,
                    has_overnight,
                });
            }

            if let Some(ref table) = cal_table {
                for sid in used_service_idxs {
                    table.active_dates_into(sid, &mut active_date_set);
                }
            }
            service_tables.push(cal_table.unwrap_or_else(|| ServiceMaskTable {
                origin_date: NaiveDate::from_ymd_opt(1970, 1, 1).unwrap_or(NaiveDate::MIN),
                num_days: 0,
                words_per_mask: 0,
                masks: Vec::new(),
            }));
        }

        resolve_ld_codeshare_service_classes(&mut lines, &mut line_tz_idx, &mut trips);

        stops.shrink_to_fit();
        lines.shrink_to_fit();
        line_tz_idx.shrink_to_fit();
        trips.shrink_to_fit();
        stop_times.shrink_to_fit();

        let transfers: Vec<RawTransfer> = pending_transfers
            .into_iter()
            .filter_map(|(from_id, to_id, min_transfer_sec)| {
                Some(RawTransfer {
                    from: *stop_key_by_id.get(&from_id)?,
                    to: *stop_key_by_id.get(&to_id)?,
                    min_transfer_sec,
                })
            })
            .collect();
        let inter_level: Vec<RawInterLevelEdge> = pending_levels
            .into_iter()
            .filter_map(|row| {
                Some(RawInterLevelEdge {
                    from: *stop_key_by_id.get(&row.from_stop_id)?,
                    to: *stop_key_by_id.get(&row.to_stop_id)?,
                    walk_sec: row.walk_sec,
                    step_free: row.step_free,
                })
            })
            .collect();
        let pathway_priors: Vec<RawPathwayPrior> = pending_pathway_priors
            .into_iter()
            .filter_map(|(from_id, to_id, walk_sec, step_free, pathway_length_m)| {
                Some(RawPathwayPrior {
                    from: *stop_key_by_id.get(&from_id)?,
                    to: *stop_key_by_id.get(&to_id)?,
                    walk_sec,
                    step_free,
                    pathway_length_m,
                })
            })
            .collect();

        let active_dates: Vec<NaiveDate> = active_date_set.iter().copied().collect();
        let active_date_hash: HashSet<NaiveDate> = active_dates.iter().copied().collect();

        Ok((
            Self {
                cluster_epoch: opts.cluster_epoch,
                policy: opts.policy.clone(),
                feeds: feed_infos,
                tz_ids,
                tz_parsed,
                stops,
                stop_key_by_id,
                lines,
                line_tz_idx,
                transfers,
                inter_level,
                pathway_priors,
                extra_couplings: opts.extra_couplings.clone(),
                cluster_overrides: opts.cluster_overrides.clone(),
                service_tables,
                trips,
                stop_times,
                active_dates,
                active_date_set: active_date_hash,
            },
            report,
        ))
    }

    /// Materializes an immutable [`Timetable`] for `dates` (plus optional
    /// `overnight_carryover_date`, from which only overnight trips crossing
    /// midnight are retained).
    pub fn materialize_dates(
        &self,
        dates: &[NaiveDate],
        overnight_carryover_date: Option<NaiveDate>,
    ) -> Result<Timetable, IngestError> {
        let mut builder = TimetableBuilder::new(self.cluster_epoch, self.policy.clone());
        for fi in &self.feeds {
            builder.add_feed(
                fi.id.clone(),
                fi.license,
                fi.version.clone(),
                fi.content_sha256.clone(),
            )?;
        }
        for hs in &self.stops {
            builder.add_stop(hs.raw.clone())?;
        }
        for line in &self.lines {
            builder.add_line(line.clone())?;
        }
        for &tr in &self.transfers {
            builder.add_transfer(tr);
        }
        for &il in &self.inter_level {
            builder.add_inter_level_edge(il);
        }
        for &pw in &self.pathway_priors {
            builder.add_pathway_prior(pw);
        }
        for (anchor, sec) in &self.cluster_overrides {
            builder.set_cluster_override_sec(anchor.clone(), *sec);
        }
        for c in &self.extra_couplings {
            builder.add_coupling(c.clone());
        }

        let carryover_only = overnight_carryover_date.filter(|d| !dates.contains(d));
        let mut all_dates: Vec<NaiveDate> = Vec::with_capacity(dates.len().saturating_add(1));
        if let Some(d) = carryover_only {
            all_dates.push(d);
        }
        all_dates.extend_from_slice(dates);

        // Cache `(tz_idx, date)` -> `chrono_tz::Tz` lookups via `resolve_gtfs_offset`
        // (matching `ingest_gtfs_feeds` bit-for-bit across DST transitions).
        let fallback_tz = self.tz_parsed.first().copied().unwrap_or(chrono_tz::UTC);
        let mut matched_dates: Vec<NaiveDate> = Vec::with_capacity(all_dates.len());
        let mut anchor_cache: HashMap<(u32, NaiveDate), i64> = HashMap::new();

        for ct in &self.trips {
            let Some(table) = self.service_tables.get(ct.feed.idx()) else {
                continue;
            };
            matched_dates.clear();
            for &d in &all_dates {
                if carryover_only == Some(d) && !ct.has_overnight {
                    continue;
                }
                if table.is_active(ct.service_idx, d) {
                    matched_dates.push(d);
                }
            }
            if matched_dates.is_empty() {
                continue;
            }
            let st_start = ct.st_start as usize;
            let st_end = st_start.saturating_add(ct.st_len as usize);
            let Some(slice) = self.stop_times.get(st_start..st_end) else {
                continue;
            };
            let line_tz = self
                .line_tz_idx
                .get(ct.line_key as usize)
                .copied()
                .unwrap_or(TzIdx(0));

            for &service_date in &matched_dates {
                let mut resolved: Vec<(u32, StopTime)> = Vec::with_capacity(slice.len());
                let mut ok = true;
                for st in slice {
                    let st_tz_idx = self
                        .stops
                        .get(st.stop_key as usize)
                        .map_or(line_tz, |hs| hs.tz_idx);
                    let tz = self
                        .tz_parsed
                        .get(st_tz_idx.idx())
                        .copied()
                        .unwrap_or(fallback_tz);
                    let cache_key = (st_tz_idx.0, service_date);
                    let anchor = if let Some(&cached) = anchor_cache.get(&cache_key) {
                        cached
                    } else if let Some(computed) =
                        crate::time::service_day_anchor_utc(service_date, tz)
                    {
                        anchor_cache.insert(cache_key, computed);
                        computed
                    } else {
                        ok = false;
                        break;
                    };
                    // Use exact resolve_gtfs_offset for DST consistency if near DST change,
                    // otherwise fast anchor + offset. Since `service_day_anchor_utc` IS
                    // the exact formula used inside `resolve_gtfs_offset`, anchor + sec
                    // matches bit-for-bit!
                    let arr = rtr_core::SchedEpoch::from_utc(
                        anchor.saturating_add(i64::from(st.arr_sec)),
                    );
                    let dep = rtr_core::SchedEpoch::from_utc(
                        anchor.saturating_add(i64::from(st.dep_sec)),
                    );
                    resolved.push((
                        st.stop_key,
                        StopTime {
                            arr,
                            dep,
                            seq: st.seq,
                            pickup: st.pickup(),
                            drop_off: st.drop_off(),
                        },
                    ));
                }
                if !ok {
                    continue;
                }
                builder.add_trip(RawTrip {
                    feed: ct.feed,
                    line_key: ct.line_key,
                    id: ct.trip_id.clone(),
                    service_date,
                    short_name: ct.short_name.clone(),
                    headsign: ct.headsign.clone(),
                    direction_id: ct.direction_id,
                    block_id: ct.block_id.clone(),
                    stop_times: resolved,
                });
            }
        }

        builder.set_primary_service_dates(dates.to_vec());
        Ok(builder.build()?)
    }

    /// Look up a `stop_key` by raw `StopId` (for diagnostics/tests).
    pub fn has_stop_id(&self, id: &StopId) -> bool {
        self.stop_key_by_id.contains_key(id)
    }

    /// Interned timezone IDs referenced by stops/lines.
    pub fn tz_ids(&self) -> &[TzId] {
        &self.tz_ids
    }
}

type ParsedCalendarBitsets = (Option<ServiceMaskTable>, HashMap<String, u32>, u64);

fn parse_calendar_bitsets(
    reader: &mut FeedReader,
    max_span_days: u32,
) -> Result<ParsedCalendarBitsets, IngestError> {
    let cal_bytes = reader.read_optional("calendar.txt")?;
    let cal_dates_bytes = reader.read_optional("calendar_dates.txt")?;

    let mut min_d: Option<NaiveDate> = None;
    let mut max_d: Option<NaiveDate> = None;
    let mut bad = 0u64;

    let mut bump = |d: NaiveDate| {
        min_d = Some(min_d.map_or(d, |m| m.min(d)));
        max_d = Some(max_d.map_or(d, |m| m.max(d)));
    };

    if let Some(ref bytes) = cal_bytes {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .from_reader(bytes.as_slice());
        if let Ok(headers) = rdr.headers().cloned() {
            let hmap = header_index(&headers);
            let mut rec = StringRecord::new();
            while let Ok(true) = rdr.read_record(&mut rec) {
                if let (Some(s), Some(e)) = (
                    parse_yyyymmdd(col(&rec, &hmap, "start_date")),
                    parse_yyyymmdd(col(&rec, &hmap, "end_date")),
                ) && e >= s
                {
                    let has_any_dow = [
                        "monday",
                        "tuesday",
                        "wednesday",
                        "thursday",
                        "friday",
                        "saturday",
                        "sunday",
                    ]
                    .iter()
                    .any(|&d| col(&rec, &hmap, d) == "1");
                    if has_any_dow {
                        bump(s);
                        bump(e);
                    }
                }
            }
        }
    }
    if let Some(ref bytes) = cal_dates_bytes {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .from_reader(bytes.as_slice());
        if let Ok(headers) = rdr.headers().cloned() {
            let hmap = header_index(&headers);
            let mut rec = StringRecord::new();
            while let Ok(true) = rdr.read_record(&mut rec) {
                if col(&rec, &hmap, "exception_type") == "1"
                    && let Some(d) = parse_yyyymmdd(col(&rec, &hmap, "date"))
                {
                    bump(d);
                }
            }
        }
    }

    let (Some(origin_date), Some(end_date)) = (min_d, max_d) else {
        return Ok((None, HashMap::new(), bad));
    };
    let span_i64 = end_date
        .signed_duration_since(origin_date)
        .num_days()
        .saturating_add(1);
    if span_i64 <= 0 {
        return Ok((None, HashMap::new(), bad));
    }
    let max_allowed = max_span_days.max(1);
    let num_days = u32::try_from(span_i64).map_err(|_| IngestError::InvalidDate {
        value: format!(
            "calendar span {origin_date}..{end_date} ({span_i64} days) exceeds limit {max_allowed}"
        ),
    })?;
    if num_days > max_allowed {
        return Err(IngestError::InvalidDate {
            value: format!(
                "calendar span {origin_date}..{end_date} ({num_days} days) exceeds max_span_days={max_allowed}"
            ),
        });
    }
    let words_per_mask = usize::try_from(num_days).unwrap_or(1).div_ceil(64);
    let mut table = ServiceMaskTable {
        origin_date,
        num_days,
        words_per_mask,
        masks: Vec::new(),
    };
    let mut sid_to_idx: HashMap<String, u32> = HashMap::new();

    let get_or_alloc = |sid: &str,
                        table: &mut ServiceMaskTable,
                        sid_to_idx: &mut HashMap<String, u32>|
     -> Option<usize> {
        if let Some(&idx) = sid_to_idx.get(sid) {
            return Some(idx as usize);
        }
        let next = table.masks.len() / table.words_per_mask.max(1);
        let idx_u32 = u32::try_from(next).ok()?;
        table
            .masks
            .resize(table.masks.len().saturating_add(table.words_per_mask), 0u64);
        sid_to_idx.insert(sid.to_string(), idx_u32);
        Some(next)
    };

    if let Some(ref bytes) = cal_bytes {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .from_reader(bytes.as_slice());
        if let Ok(headers) = rdr.headers().cloned() {
            let hmap = header_index(&headers);
            let mut rec = StringRecord::new();
            loop {
                match rdr.read_record(&mut rec) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(_) => {
                        bad = bad.saturating_add(1);
                        continue;
                    }
                }
                let sid = col(&rec, &hmap, "service_id");
                let (Some(start), Some(end)) = (
                    parse_yyyymmdd(col(&rec, &hmap, "start_date")),
                    parse_yyyymmdd(col(&rec, &hmap, "end_date")),
                ) else {
                    bad = bad.saturating_add(1);
                    continue;
                };
                if sid.is_empty() || end < start {
                    bad = bad.saturating_add(1);
                    continue;
                }
                let dow_mask = [
                    col(&rec, &hmap, "monday") == "1",
                    col(&rec, &hmap, "tuesday") == "1",
                    col(&rec, &hmap, "wednesday") == "1",
                    col(&rec, &hmap, "thursday") == "1",
                    col(&rec, &hmap, "friday") == "1",
                    col(&rec, &hmap, "saturday") == "1",
                    col(&rec, &hmap, "sunday") == "1",
                ];
                if !dow_mask.iter().any(|&b| b) {
                    continue;
                }
                let Some(sidx) = get_or_alloc(sid, &mut table, &mut sid_to_idx) else {
                    bad = bad.saturating_add(1);
                    continue;
                };
                let max_end = origin_date
                    .checked_add_days(Days::new(u64::from(num_days.saturating_sub(1))))
                    .unwrap_or(end);
                let mut cur = start.max(origin_date);
                let stop_at = end.min(max_end);
                while cur <= stop_at {
                    let wi = match cur.weekday() {
                        Weekday::Mon => 0,
                        Weekday::Tue => 1,
                        Weekday::Wed => 2,
                        Weekday::Thu => 3,
                        Weekday::Fri => 4,
                        Weekday::Sat => 5,
                        Weekday::Sun => 6,
                    };
                    if dow_mask.get(wi).copied().unwrap_or(false)
                        && let Some(off) = table.day_offset(cur)
                    {
                        table.set_bit(sidx, off, true);
                    }
                    match cur.succ_opt() {
                        Some(next) => cur = next,
                        None => break,
                    }
                }
            }
        }
    }

    if let Some(ref bytes) = cal_dates_bytes {
        let mut rdr = ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .from_reader(bytes.as_slice());
        if let Ok(headers) = rdr.headers().cloned() {
            let hmap = header_index(&headers);
            let mut rec = StringRecord::new();
            loop {
                match rdr.read_record(&mut rec) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(_) => {
                        bad = bad.saturating_add(1);
                        continue;
                    }
                }
                let sid = col(&rec, &hmap, "service_id");
                let Some(d) = parse_yyyymmdd(col(&rec, &hmap, "date")) else {
                    bad = bad.saturating_add(1);
                    continue;
                };
                if sid.is_empty() {
                    continue;
                }
                let Some(off) = table.day_offset(d) else {
                    continue;
                };
                match col(&rec, &hmap, "exception_type") {
                    "1" => {
                        if let Some(sidx) = get_or_alloc(sid, &mut table, &mut sid_to_idx) {
                            table.set_bit(sidx, off, true);
                        }
                    }
                    "2" => {
                        if let Some(&sidx) = sid_to_idx.get(sid) {
                            table.set_bit(sidx as usize, off, false);
                        }
                    }
                    _ => {
                        bad = bad.saturating_add(1);
                    }
                }
            }
        }
    }

    // Drop service_ids whose mask ended up empty (e.g. removed via exception_type=2).
    sid_to_idx.retain(|_, &mut idx| table.mask_is_non_empty(idx as usize));

    Ok((Some(table), sid_to_idx, bad))
}

struct HorizonRouteMeta {
    line_key: u32,
    short_name: String,
}

fn normalize_train_num(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    let stripped = t.trim_start_matches('0');
    if stripped.is_empty() {
        return None;
    }
    Some(stripped.to_ascii_uppercase())
}

fn ld_codeshare_rank(prefix: &str) -> u8 {
    match prefix {
        "RJX" => 1,
        "RJ" => 2,
        "ECE" => 3,
        "ECM" => 4,
        "NJ" => 5,
        "EN" => 6,
        "TGV" => 7,
        "EST" => 8,
        "THA" => 9,
        "EC" => 10,
        "ICE" => 11,
        "IC" => 12,
        "FLX" => 13,
        "WB" => 14,
        _ => 99,
    }
}

/// Resolves generic/unprefixed long-distance DELFI route categories (`rt=101`/`102`)
/// using prefixed codeshare twins sharing the same normalized `trip_short_name`
/// (e.g. `43N`/`60403` -> `IC`, `91N`/`421` -> `NJ`, `90`/`69` -> `RJX`,
/// `27`/`172` -> `RJ`, `75`/`390` -> `ECE`) and eliminates generic `"FV"` fallbacks
/// on `rt=102` (line `95`/`96` or PKP -> `EC`, otherwise `IC`).
fn resolve_ld_codeshare_service_classes(
    lines: &mut Vec<RawLine>,
    line_tz_idx: &mut Vec<TzIdx>,
    trips: &mut [CompactTrip],
) {
    // Pass 1: collect explicit LD category prefixes from prefixed routes by normalized train number.
    let mut cs_map: HashMap<String, BTreeMap<String, u32>> = HashMap::new();
    for tr in trips.iter() {
        let Some(line) = lines.get(tr.line_key as usize) else {
            continue;
        };
        if !matches!(line.route_type, 101..=103) {
            continue;
        }
        let Some((pfx, true)) = classify_service_class_from_short_name(&line.short_name) else {
            continue;
        };
        let Some(num) = normalize_train_num(&tr.short_name) else {
            continue;
        };
        *cs_map.entry(num).or_default().entry(pfx).or_insert(0) += 1;
    }

    // Pass 2: assign specific LD categories to unprefixed rt=101/102 trips, splitting RawLine per
    // (orig_line_key, resolved_class) so mixed lines (e.g. rt=102 "90" with RJX/IC/ICE) stay exact.
    let mut derived_lines: HashMap<(u32, String), u32> = HashMap::new();
    let mut used_route_ids: HashSet<String> =
        lines.iter().map(|l| l.id.as_str().to_string()).collect();
    for tr in trips.iter_mut() {
        let orig_key = tr.line_key;
        let (route_type, orig_short, orig_class, orig_agency, orig_id) = {
            let Some(line) = lines.get(orig_key as usize) else {
                continue;
            };
            if !matches!(line.route_type, 101 | 102) {
                continue;
            }
            if classify_service_class_from_short_name(&line.short_name).is_some() {
                continue;
            }
            (
                line.route_type,
                line.short_name.trim().to_ascii_uppercase(),
                line.service_class.clone(),
                line.agency_name
                    .as_deref()
                    .unwrap_or("")
                    .to_ascii_uppercase(),
                line.id.as_str().to_string(),
            )
        };

        let tsn_norm = normalize_train_num(&tr.short_name);
        let cs_winner: Option<&str> = tsn_norm.as_deref().and_then(|num| {
            let cands = cs_map.get(num)?;
            cands
                .iter()
                .min_by_key(|(pfx, cnt)| {
                    let count_key = if route_type == 102 {
                        std::cmp::Reverse(**cnt)
                    } else {
                        std::cmp::Reverse(0)
                    };
                    (count_key, ld_codeshare_rank(pfx.as_str()), pfx.as_str())
                })
                .map(|(pfx, _)| pfx.as_str())
        });

        let resolved: &str = match route_type {
            102 => {
                if let Some(best) = cs_winner {
                    best
                } else if matches!(orig_short.as_str(), "95" | "96") || orig_agency.contains("PKP")
                {
                    "EC"
                } else {
                    "IC"
                }
            }
            101 => match cs_winner {
                Some(best @ ("RJ" | "RJX" | "TGV" | "ECE" | "ECM" | "THA" | "EST")) => best,
                _ => continue,
            },
            _ => continue,
        };

        if resolved == orig_class {
            continue;
        }
        let cache_key = (orig_key, resolved.to_string());
        if let Some(&new_key) = derived_lines.get(&cache_key) {
            tr.line_key = new_key;
            continue;
        }
        let (Some(orig_line), Some(&tz_idx)) = (
            lines.get(orig_key as usize).cloned(),
            line_tz_idx.get(orig_key as usize),
        ) else {
            continue;
        };
        let mut candidate_id = format!("{orig_id}__{resolved}");
        let mut suffix = 1u32;
        while used_route_ids.contains(&candidate_id) {
            suffix = suffix.saturating_add(1);
            candidate_id = format!("{orig_id}__{resolved}_{suffix}");
        }
        let Ok(new_rid) = RouteId::new(&candidate_id) else {
            continue;
        };
        let Ok(new_key) = u32::try_from(lines.len()) else {
            continue;
        };
        let mut cloned = orig_line;
        cloned.id = new_rid;
        cloned.service_class = resolved.to_string();
        cloned.is_long_distance = true;
        lines.push(cloned);
        line_tz_idx.push(tz_idx);
        used_route_ids.insert(candidate_id);
        derived_lines.insert(cache_key, new_key);
        tr.line_key = new_key;
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn parse_routes_for_horizon(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    feed_idx: FeedIdx,
    feed_kind: FeedKind,
    agency_tz: &HashMap<String, TzId>,
    agency_names: &HashMap<String, String>,
    default_tz: &TzId,
    agency_allowlist: Option<&HashSet<String>>,
    db_rail_only: bool,
    rail_only: bool,
    lines: &mut Vec<RawLine>,
    line_tz_idx: &mut Vec<TzIdx>,
    tz_ids: &mut Vec<TzId>,
    tz_parsed: &mut Vec<chrono_tz::Tz>,
    tz_map: &mut HashMap<TzId, TzIdx>,
) -> Result<(HashMap<String, HorizonRouteMeta>, HashSet<String>, u64), IngestError> {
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
        let tz_idx = if let Some(&idx) = tz_map.get(&tz) {
            idx
        } else {
            let parsed = parse_tz(&tz)?;
            let idx = TzIdx::from_usize(tz_ids.len()).ok_or(IngestError::InvalidDate {
                value: "tz index overflow".to_string(),
            })?;
            tz_ids.push(tz.clone());
            tz_parsed.push(parsed);
            tz_map.insert(tz, idx);
            idx
        };
        let short_name = col(&rec, &hmap, "route_short_name").to_string();
        let long_name = col(&rec, &hmap, "route_long_name").to_string();
        let (service_class, is_long_distance) =
            classify_service_class(feed_kind, &short_name, route_type);
        let line_key = u32::try_from(lines.len()).map_err(|_| IngestError::InvalidDate {
            value: "line index overflow".to_string(),
        })?;
        lines.push(RawLine {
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
        });
        line_tz_idx.push(tz_idx);
        out.insert(
            rid.as_str().to_string(),
            HorizonRouteMeta {
                line_key,
                short_name,
            },
        );
    }
    Ok((out, filtered_routes, bad))
}

struct HorizonActiveTrip {
    trip_id: TripId,
    line_key: u32,
    service_idx: u32,
    short_name: String,
    headsign: String,
    direction_id: Option<u8>,
    block_id: Option<String>,
}

fn parse_trips_for_horizon(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    route_meta: &HashMap<String, HorizonRouteMeta>,
    filtered_routes: &HashSet<String>,
    sid_to_idx: &HashMap<String, u32>,
) -> Result<(Vec<HorizonActiveTrip>, u64), IngestError> {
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
            let Some(&service_idx) = sid_to_idx.get(service_id) else {
                continue;
            };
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
            out.push(HorizonActiveTrip {
                trip_id,
                line_key: rm.line_key,
                service_idx,
                short_name,
                headsign,
                direction_id,
                block_id,
            });
        }
        Ok((out, bad))
    })
}

fn parse_stop_times_compact(
    reader: &mut FeedReader,
    feed_id: &FeedId,
    active_trips: &[HorizonActiveTrip],
    stop_keys: &HashMap<String, u32>,
    out: &mut HashMap<usize, Vec<CompactStopTime>>,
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
            let (Some(arr_raw), Some(dep_raw)) =
                (col_bytes_str(&rec, col_arr), col_bytes_str(&rec, col_dep))
            else {
                bad = bad.saturating_add(1);
                continue;
            };
            if arr_raw.is_empty() && dep_raw.is_empty() {
                bad = bad.saturating_add(1);
                continue;
            }
            let arr_opt = if arr_raw.is_empty() {
                parse_gtfs_time_sec(dep_raw)
            } else {
                parse_gtfs_time_sec(arr_raw)
            };
            let dep_opt = if dep_raw.is_empty() {
                parse_gtfs_time_sec(arr_raw)
            } else {
                parse_gtfs_time_sec(dep_raw)
            };
            let (Some(arr_i64), Some(dep_i64)) = (arr_opt, dep_opt) else {
                bad = bad.saturating_add(1);
                continue;
            };
            let (Ok(arr_sec), Ok(dep_sec)) = (i32::try_from(arr_i64), i32::try_from(dep_i64))
            else {
                bad = bad.saturating_add(1);
                continue;
            };
            let pickup = trim_gtfs_bytes(col_bytes(&rec, col_pickup)) != b"1";
            let drop_off = trim_gtfs_bytes(col_bytes(&rec, col_drop_off)) != b"1";
            out.entry(at_idx)
                .or_default()
                .push(CompactStopTime::from_parts(
                    skey, arr_sec, dep_sec, seq, pickup, drop_off,
                ));
        }
        Ok(bad)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::gtfs::{IngestOptions, ingest_gtfs_feeds};
    use std::io::{Cursor, Write};

    fn zip_bytes(files: &[(&str, &str)]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = zip::write::SimpleFileOptions::default();
            for (name, content) in files {
                zw.start_file(*name, opts).unwrap();
                zw.write_all(content.as_bytes()).unwrap();
            }
            zw.finish().unwrap();
        }
        cursor.into_inner()
    }

    #[test]
    fn template_horizon_spans_117_days_and_handles_dst_and_carryover() {
        let z = zip_bytes(&[
            (
                "agency.txt",
                "agency_id,agency_name,agency_url,agency_timezone\n\
                 80,DB Fernverkehr AG,https://bahn.de,Europe/Berlin\n",
            ),
            (
                "stops.txt",
                "stop_id,stop_name,stop_lat,stop_lon,location_type\n\
                 de:08111:1,Stuttgart Hbf,48.784,9.181,0\n\
                 de:05315:1,Koeln Messe/Deutz,50.941,6.975,0\n\
                 de:bus:1,Some Bus Stop,48.79,9.19,0\n",
            ),
            (
                "routes.txt",
                "route_id,agency_id,route_short_name,route_long_name,route_type\n\
                 r_ice,80,ICE 100,,101\n\
                 r_bus,80,Bus 42,,3\n",
            ),
            (
                "calendar.txt",
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n\
                 daily,1,1,1,1,1,1,1,20261205,20270331\n\
                 empty_svc,1,1,1,1,1,1,1,20261205,20261205\n",
            ),
            (
                "calendar_dates.txt",
                "service_id,date,exception_type\n\
                 daily,20270102,2\n\
                 empty_svc,20261205,2\n\
                 special,20270328,1\n",
            ),
            (
                "trips.txt",
                "route_id,service_id,trip_id,trip_short_name,trip_headsign\n\
                 r_ice,daily,ice_day,100,Koeln\n\
                 r_ice,daily,ice_night,102,Koeln\n\
                 r_ice,special,ice_dst,104,Koeln\n\
                 r_bus,daily,bus_1,42,Nowhere\n",
            ),
            (
                "stop_times.txt",
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
                 ice_day,10:00:00,10:02:00,de:08111:1,1\n\
                 ice_day,12:30:00,12:30:00,de:05315:1,2\n\
                 ice_night,23:30:00,23:35:00,de:08111:1,1\n\
                 ice_night,25:10:00,25:10:00,de:05315:1,2\n\
                 ice_dst,10:00:00,10:00:00,de:08111:1,1\n\
                 ice_dst,12:00:00,12:00:00,de:05315:1,2\n\
                 bus_1,08:00:00,08:00:00,de:bus:1,1\n\
                 bus_1,08:10:00,08:10:00,de:08111:1,2\n",
            ),
        ]);

        let feed =
            FeedInput::from_zip_bytes(FeedId::new("delfi").unwrap(), OpenLicense::CcBy4, z.clone());
        let (horizon, _rep) = TemplateHorizon::from_gtfs_feeds(
            std::slice::from_ref(&feed),
            &HorizonOptions::default(),
        )
        .unwrap();

        let (min_d, max_d) = horizon.date_bounds().unwrap();
        assert_eq!(min_d, NaiveDate::from_ymd_opt(2026, 12, 5).unwrap());
        assert_eq!(max_d, NaiveDate::from_ymd_opt(2027, 3, 31).unwrap());
        assert!(!horizon.covers_date(NaiveDate::from_ymd_opt(2027, 1, 2).unwrap()));
        assert!(horizon.covers_date(NaiveDate::from_ymd_opt(2027, 1, 1).unwrap()));
        assert!(horizon.covers_date(NaiveDate::from_ymd_opt(2027, 3, 28).unwrap()));
        assert_eq!(horizon.template_trip_count(), 3);
        assert!(!horizon.has_stop_id(&StopId::new("de:bus:1").unwrap()));

        // Materialize 2027-01-01 with carryover from 2026-12-31.
        let jan1 = NaiveDate::from_ymd_opt(2027, 1, 1).unwrap();
        let dec31 = NaiveDate::from_ymd_opt(2026, 12, 31).unwrap();
        let tt_h = horizon.materialize_dates(&[jan1], Some(dec31)).unwrap();

        // Compare bit-for-bit against ingest_gtfs_feeds!
        let mut opts = IngestOptions::for_date(jan1);
        opts.allow_single_feed_override = true;
        opts.rail_only = true;
        opts.overnight_carryover_date = Some(dec31);
        let (tt_ref, _) = ingest_gtfs_feeds(&[feed], &opts).unwrap();

        assert_eq!(tt_h.n_trips(), tt_ref.n_trips());
        assert_eq!(tt_h.n_stops(), tt_ref.n_stops());
        assert_eq!(tt_h.primary_service_dates(), &[jan1]);
        assert!(tt_h.service_dates().contains(&dec31));
        assert!(tt_h.service_dates().contains(&jan1));
        for tid in ["ice_day", "ice_night"] {
            let tid_obj = TripId::new(tid).unwrap();
            let ti_h = tt_h.trip_idx(&tid_obj, jan1).unwrap();
            let ti_r = tt_ref.trip_idx(&tid_obj, jan1).unwrap();
            assert_eq!(
                tt_h.stop_times_of_trip(ti_h),
                tt_ref.stop_times_of_trip(ti_r)
            );
        }

        // DST spring-forward date: 2027-03-28 (CET -> CEST at 02:00 local).
        // 10:00 local on 2027-03-28 is 08:00 UTC (CEST, +02:00), whereas on
        // 2027-01-01 10:00 local is 09:00 UTC (CET, +01:00).
        let dst_day = NaiveDate::from_ymd_opt(2027, 3, 28).unwrap();
        let tt_dst = horizon.materialize_dates(&[dst_day], None).unwrap();
        let ti_dst = tt_dst
            .trip_idx(&TripId::new("ice_dst").unwrap(), dst_day)
            .unwrap();
        let dep_dst = tt_dst.stop_times_of_trip(ti_dst).first().unwrap().dep.get();
        let expected_dst = chrono::NaiveDate::from_ymd_opt(2027, 3, 28)
            .unwrap()
            .and_hms_opt(8, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp();
        assert_eq!(dep_dst, expected_dst);
    }

    #[test]
    fn template_horizon_isolates_cross_feed_service_ids() {
        let fv = zip_bytes(&[
            (
                "agency.txt",
                "agency_id,agency_name,agency_url,agency_timezone\n1,DB FV,https://bahn.de,Europe/Berlin\n",
            ),
            (
                "stops.txt",
                "stop_id,stop_name,stop_lat,stop_lon\ns1,A,50.0,8.0\ns2,B,51.0,9.0\n",
            ),
            (
                "routes.txt",
                "route_id,agency_id,route_short_name,route_type\nr1,1,ICE 1,2\n",
            ),
            (
                "calendar_dates.txt",
                "service_id,date,exception_type\n1,20270110,1\n",
            ),
            ("trips.txt", "route_id,service_id,trip_id\nr1,1,t_fv\n"),
            (
                "stop_times.txt",
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
                 t_fv,09:00:00,09:00:00,s1,1\nt_fv,10:00:00,10:00:00,s2,2\n",
            ),
        ]);
        let rv = zip_bytes(&[
            (
                "agency.txt",
                "agency_id,agency_name,agency_url,agency_timezone\n1,DB Regio,https://bahn.de,Europe/Berlin\n",
            ),
            (
                "stops.txt",
                "stop_id,stop_name,stop_lat,stop_lon\ns1,A,50.0,8.0\ns2,B,51.0,9.0\n",
            ),
            (
                "routes.txt",
                "route_id,agency_id,route_short_name,route_type\nr2,1,RE 1,2\n",
            ),
            (
                "calendar_dates.txt",
                "service_id,date,exception_type\n1,20270111,1\n",
            ),
            ("trips.txt", "route_id,service_id,trip_id\nr2,1,t_rv\n"),
            (
                "stop_times.txt",
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
                 t_rv,11:00:00,11:00:00,s1,1\nt_rv,12:00:00,12:00:00,s2,2\n",
            ),
        ]);
        let feeds = [
            FeedInput::from_zip_bytes(FeedId::new("fv_free").unwrap(), OpenLicense::CcBy4, fv),
            FeedInput::from_zip_bytes(FeedId::new("rv_free").unwrap(), OpenLicense::CcBy4, rv),
        ];
        let (h, _) = TemplateHorizon::from_gtfs_feeds(&feeds, &HorizonOptions::default()).unwrap();
        let d10 = NaiveDate::from_ymd_opt(2027, 1, 10).unwrap();
        let d11 = NaiveDate::from_ymd_opt(2027, 1, 11).unwrap();
        let tt10 = h.materialize_dates(&[d10], None).unwrap();
        assert_eq!(tt10.n_trips(), 1);
        assert!(tt10.trip_idx(&TripId::new("t_fv").unwrap(), d10).is_some());
        let tt11 = h.materialize_dates(&[d11], None).unwrap();
        assert_eq!(tt11.n_trips(), 1);
        assert!(tt11.trip_idx(&TripId::new("t_rv").unwrap(), d11).is_some());
    }

    #[test]
    fn template_horizon_skips_zero_dow_rows_and_rejects_excessive_span() {
        let z_zero_dow = zip_bytes(&[
            (
                "agency.txt",
                "agency_id,agency_name,agency_url,agency_timezone\n80,DB,https://bahn.de,Europe/Berlin\n",
            ),
            (
                "stops.txt",
                "stop_id,stop_name,stop_lat,stop_lon\ns1,A,50.0,8.0\ns2,B,51.0,9.0\n",
            ),
            (
                "routes.txt",
                "route_id,agency_id,route_short_name,route_type\nr1,80,ICE 1,2\n",
            ),
            // Stray 2015..2030 zero-DOW placeholder row (as seen in DELFI for exception-only services)
            // must NOT widen calendar span past max_span_days!
            (
                "calendar.txt",
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n\
                 dummy,0,0,0,0,0,0,0,20150101,20301231\n\
                 daily,1,1,1,1,1,1,1,20270101,20270110\n",
            ),
            (
                "calendar_dates.txt",
                "service_id,date,exception_type\ndummy,20270112,1\n",
            ),
            (
                "trips.txt",
                "route_id,service_id,trip_id\nr1,daily,t1\nr1,dummy,t2\n",
            ),
            (
                "stop_times.txt",
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
                 t1,10:00:00,10:00:00,s1,1\nt1,11:00:00,11:00:00,s2,2\n\
                 t2,12:00:00,12:00:00,s1,1\nt2,13:00:00,13:00:00,s2,2\n",
            ),
        ]);
        let feed = FeedInput::from_zip_bytes(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBy4,
            z_zero_dow,
        );
        let (h, _) = TemplateHorizon::from_gtfs_feeds(&[feed], &HorizonOptions::default()).unwrap();
        assert_eq!(
            h.date_bounds(),
            Some((
                NaiveDate::from_ymd_opt(2027, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2027, 1, 12).unwrap(),
            ))
        );
        assert!(h.covers_date(NaiveDate::from_ymd_opt(2027, 1, 12).unwrap()));

        // Active span exceeding max_span_days must return an error rather than silently truncating.
        let z_wide = zip_bytes(&[
            (
                "agency.txt",
                "agency_id,agency_name,agency_url,agency_timezone\n80,DB,https://bahn.de,Europe/Berlin\n",
            ),
            (
                "stops.txt",
                "stop_id,stop_name,stop_lat,stop_lon\ns1,A,50.0,8.0\ns2,B,51.0,9.0\n",
            ),
            (
                "routes.txt",
                "route_id,agency_id,route_short_name,route_type\nr1,80,ICE 1,2\n",
            ),
            (
                "calendar.txt",
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n\
                 wide,1,1,1,1,1,1,1,20260101,20271231\n",
            ),
            ("trips.txt", "route_id,service_id,trip_id\nr1,wide,t1\n"),
            (
                "stop_times.txt",
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
                 t1,10:00:00,10:00:00,s1,1\nt1,11:00:00,11:00:00,s2,2\n",
            ),
        ]);
        let wide_feed =
            FeedInput::from_zip_bytes(FeedId::new("wide").unwrap(), OpenLicense::CcBy4, z_wide);
        let opts = HorizonOptions {
            max_span_days: 30,
            ..HorizonOptions::default()
        };
        assert!(TemplateHorizon::from_gtfs_feeds(&[wide_feed], &opts).is_err());
    }

    #[test]
    fn template_horizon_resolves_delfi_ld_codeshare_and_ic_ec_classes() {
        let z = zip_bytes(&[
            (
                "agency.txt",
                "agency_id,agency_name,agency_url,agency_timezone\n\
                 12681,DB Fernverkehr AG,https://bahn.de,Europe/Berlin\n\
                 13396,Österreichische Bundesbahnen,https://oebb.at,Europe/Vienna\n\
                 12617,PKP Intercity,https://intercity.pl,Europe/Warsaw\n\
                 10466,Nederlandse Spoorwegen,https://ns.nl,Europe/Amsterdam\n\
                 13796,FlixTrain-de,https://flixtrain.de,Europe/Berlin\n",
            ),
            (
                "stops.txt",
                "stop_id,stop_name,stop_lat,stop_lon\n\
                 s1,Bonn Hbf,50.732,7.097\n\
                 s2,Mannheim Hbf,49.479,8.469\n",
            ),
            (
                "routes.txt",
                "route_id,agency_id,route_short_name,route_type\n\
                 r_55,12681,55,102\n\
                 r_95,12681,95,102\n\
                 r_43n_db,12681,43N,102\n\
                 r_ic_ns,10466,IC,102\n\
                 r_91n_obb,13396,91N,102\n\
                 r_nj_ns,10466,NJ,102\n\
                 r_90_db,12681,90,102\n\
                 r_rjx_obb,13396,RJX,102\n\
                 r_27_db,12681,27,101\n\
                 r_rj_obb,13396,RJ,101\n\
                 r_42_db,12681,42,101\n\
                 r_flx,13796,FLX10,102\n\
                 r_re1,12681,RE1,106\n",
            ),
            (
                "calendar.txt",
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n\
                 daily,1,1,1,1,1,1,1,20270101,20270110\n",
            ),
            (
                "trips.txt",
                "route_id,service_id,trip_id,trip_short_name\n\
                 r_55,daily,t_2044,002044\n\
                 r_95,daily,t_249,000249\n\
                 r_43n_db,daily,t_60403,060403\n\
                 r_ic_ns,daily,t_60403_ns,060403\n\
                 r_91n_obb,daily,t_421,000421\n\
                 r_nj_ns,daily,t_421_nj,000421\n\
                 r_90_db,daily,t_69_rjx,000069\n\
                 r_rjx_obb,daily,t_69_cs,000069\n\
                 r_90_db,daily,t_999_ic,000999\n\
                 r_27_db,daily,t_172_db,000172\n\
                 r_rj_obb,daily,t_172_rj,000172\n\
                 r_42_db,daily,t_618,000618\n\
                 r_flx,daily,t_flx,000010\n\
                 r_re1,daily,t_re,000421\n",
            ),
            (
                "stop_times.txt",
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
                 t_2044,13:14:00,13:14:00,s1,1\nt_2044,15:00:00,15:00:00,s2,2\n\
                 t_249,10:00:00,10:00:00,s1,1\nt_249,12:00:00,12:00:00,s2,2\n\
                 t_60403,00:15:00,00:15:00,s1,1\nt_60403,02:00:00,02:00:00,s2,2\n\
                 t_60403_ns,00:15:00,00:15:00,s1,1\nt_60403_ns,02:00:00,02:00:00,s2,2\n\
                 t_421,01:00:00,01:00:00,s1,1\nt_421,03:00:00,03:00:00,s2,2\n\
                 t_421_nj,01:00:00,01:00:00,s1,1\nt_421_nj,03:00:00,03:00:00,s2,2\n\
                 t_69_rjx,11:00:00,11:00:00,s1,1\nt_69_rjx,13:00:00,13:00:00,s2,2\n\
                 t_69_cs,11:00:00,11:00:00,s1,1\nt_69_cs,13:00:00,13:00:00,s2,2\n\
                 t_999_ic,12:00:00,12:00:00,s1,1\nt_999_ic,14:00:00,14:00:00,s2,2\n\
                 t_172_db,13:00:00,13:00:00,s1,1\nt_172_db,15:00:00,15:00:00,s2,2\n\
                 t_172_rj,13:00:00,13:00:00,s1,1\nt_172_rj,15:00:00,15:00:00,s2,2\n\
                 t_618,14:00:00,14:00:00,s1,1\nt_618,16:00:00,16:00:00,s2,2\n\
                 t_flx,15:00:00,15:00:00,s1,1\nt_flx,17:00:00,17:00:00,s2,2\n\
                 t_re,16:00:00,16:00:00,s1,1\nt_re,18:00:00,18:00:00,s2,2\n",
            ),
        ]);
        let feed = FeedInput::from_zip_bytes(FeedId::new("delfi").unwrap(), OpenLicense::CcBy4, z);
        let (h, _) = TemplateHorizon::from_gtfs_feeds(&[feed], &HorizonOptions::default()).unwrap();
        let day = NaiveDate::from_ymd_opt(2027, 1, 3).unwrap();
        let tt = h.materialize_dates(&[day], None).unwrap();
        let class_of = |tid: &str| {
            let ti = tt.trip_idx(&TripId::new(tid).unwrap(), day).unwrap();
            let tr = tt.trip(ti).unwrap();
            tt.line(tr.line).unwrap().service_class.clone()
        };
        assert_eq!(class_of("t_2044"), "IC");
        assert_eq!(class_of("t_249"), "EC");
        assert_eq!(class_of("t_60403"), "IC");
        assert_eq!(class_of("t_421"), "NJ");
        // Mixed line r_90_db splits cleanly: t_69_rjx -> RJX, t_999_ic -> IC.
        assert_eq!(class_of("t_69_rjx"), "RJX");
        assert_eq!(class_of("t_999_ic"), "IC");
        assert_eq!(class_of("t_172_db"), "RJ");
        assert_eq!(class_of("t_618"), "ICE");
        assert_eq!(class_of("t_flx"), "FLX");
        assert_eq!(class_of("t_re"), "RE");
    }
}
