use arc_swap::ArcSwap;
use axum::{
    extract::{ConnectInfo, Query, State},
    http::{header, HeaderMap, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use chrono::{NaiveDate, TimeZone};
use flate2::{write::GzEncoder, Compression};
use resilient_transit_router::delay_model::DelayModel;
use resilient_transit_router::gtfs::{build_day_timetable, DayTimetable, StaticFeeds};
use resilient_transit_router::meat::{
    query_resilient_routes, QueryParams, QueryResult, RiskProfile, TicketMode, WalkPace,
};
use resilient_transit_router::montecarlo::enter_rtrp_context;
use resilient_transit_router::nigiri_gateway::{
    fetch_gateway_routes, gateway_url_from_env, map_gateway_response_to_query_result,
    GatewayRouteRequest, DEFAULT_TIMEOUT as NIGIRI_GATEWAY_TIMEOUT,
};
use resilient_transit_router::realtime::{
    berlin_today, parse_sim_overrides, rtrp_applies_to_date, LiveOverlay, OpenBoardsMergeStats,
    OpenBoardsOverlayRecord, OpenBoardsOverlayRequest, OPENBOARDS_MAX_AGE_SECS, RTRP_MAX_AGE_SECS,
};
use resilient_transit_router::rtrp::{RtrpError, RtrpSnapshot};
use resilient_transit_router::station_search::{resolve_query_nodes, search_hubs};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, RwLock};
use tower_http::cors::{AllowOrigin, CorsLayer};
use tower_http::services::{ServeDir, ServeFile};
use tracing::{debug, info, warn};

const GTFS_RT_URL: &str = "https://realtime.gtfs.de/realtime-free.pb";
const MOBILITHEK_DELFI_OFFER_ID: &str = "858688352316981248";
const DEFAULT_GTFS_RT_POLL_SECS: u64 = 25;
const MIN_GTFS_RT_POLL_SECS: u64 = 10;
const MAX_CACHED_TIMETABLES: usize = 3;
const RT_REFRESH_COOLDOWN_SECS: u64 = 15;
const DEFAULT_MAX_CONCURRENT_ROUTES: usize = 4;
static RT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const MAX_OPENBOARDS_CACHE_RECORDS: usize = 10_000;

type ObCacheKey = (String, String, String, String, i32, String);

struct RtHttpFetchOk {
    bytes: axum::body::Bytes,
    source_url: String,
    etag: Option<String>,
    last_modified: Option<String>,
}

#[derive(Default)]
struct RtHttpValidators {
    source_url: String,
    etag: Option<String>,
    last_modified: Option<String>,
}

#[derive(Default)]
struct RtSyncState {
    fallback_url: Option<String>,
    primary_source_label: Option<String>,
    api_key: Option<String>,
    header_name: Option<String>,
    mtls_client: Option<reqwest::Client>,
    validators: Mutex<RtHttpValidators>,
    openboards_cache: RwLock<HashMap<ObCacheKey, (OpenBoardsOverlayRecord, String)>>,
}

impl RtSyncState {
    fn ob_cache_key(rec: &OpenBoardsOverlayRecord) -> ObCacheKey {
        (
            rec.eva.trim().trim_start_matches('0').to_string(),
            rec.station_key
                .as_deref()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase(),
            rec.cat.trim().to_ascii_uppercase(),
            rec.train_num.trim().trim_start_matches('0').to_string(),
            rec.sched_min.rem_euclid(1440),
            rec.board.as_deref().unwrap_or("").trim().to_ascii_lowercase(),
        )
    }

    async fn upsert_openboards_records(&self, req: &OpenBoardsOverlayRequest, now_ts: i64) {
        let cutoff = now_ts - OPENBOARDS_MAX_AGE_SECS;
        let src = req
            .source
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("openboards:fast")
            .to_string();
        let mut cache = self.openboards_cache.write().await;
        cache.retain(|_, (r, _)| r.updated_ts >= cutoff && r.updated_ts <= now_ts + 30);
        for rec in &req.records {
            if rec.updated_ts < cutoff || rec.updated_ts > now_ts + 30 {
                continue;
            }
            let k = Self::ob_cache_key(rec);
            let should_insert = cache
                .get(&k)
                .is_none_or(|(prev, _)| rec.updated_ts >= prev.updated_ts);
            if should_insert {
                cache.insert(k, (rec.clone(), src.clone()));
            }
        }
        if cache.len() > MAX_OPENBOARDS_CACHE_RECORDS {
            let mut by_ts: Vec<(i64, ObCacheKey)> = cache
                .iter()
                .map(|(k, (r, _))| (r.updated_ts, k.clone()))
                .collect();
            by_ts.sort_by_key(|(ts, _)| *ts);
            let drop_n = cache.len() - MAX_OPENBOARDS_CACHE_RECORDS;
            for (_, k) in by_ts.into_iter().take(drop_n) {
                cache.remove(&k);
            }
        }
    }

    async fn fresh_openboards_requests(&self, now_ts: i64) -> Vec<OpenBoardsOverlayRequest> {
        let cutoff = now_ts - OPENBOARDS_MAX_AGE_SECS;
        let mut grouped: BTreeMap<String, Vec<OpenBoardsOverlayRecord>> = BTreeMap::new();
        {
            let mut cache = self.openboards_cache.write().await;
            cache.retain(|_, (r, _)| r.updated_ts >= cutoff && r.updated_ts <= now_ts + 30);
            for (rec, src) in cache.values() {
                grouped.entry(src.clone()).or_default().push(rec.clone());
            }
        }
        grouped
            .into_iter()
            .map(|(src, records)| OpenBoardsOverlayRequest {
                captured_ts: now_ts,
                max_age_secs: OPENBOARDS_MAX_AGE_SECS,
                source: Some(src),
                records,
            })
            .collect()
    }
    fn from_env(primary_url: &mut String) -> Self {
        let fallback_url_env = std::env::var("GTFS_RT_FALLBACK_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| GTFS_RT_URL.to_string());
        let delfi_url = std::env::var("MOBILITHEK_DELFI_RT_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let api_key = std::env::var("MOBILITHEK_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let header_name = std::env::var("MOBILITHEK_HEADER_NAME")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let cert_path = std::env::var("MOBILITHEK_CERT_PATH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let key_path = std::env::var("MOBILITHEK_KEY_PATH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let mut mtls_client: Option<reqwest::Client> = None;
        if let Some(cp) = cert_path {
            let mut pem_bytes = std::fs::read(&cp).ok();
            if let (Some(ref mut buf), Some(ref kp)) = (&mut pem_bytes, &key_path) {
                if let Ok(key_bytes) = std::fs::read(kp) {
                    buf.push(b'\n');
                    buf.extend_from_slice(&key_bytes);
                } else {
                    warn!("Mobilithek mTLS key unreadable at {kp}; proceeding without mTLS");
                    pem_bytes = None;
                }
            }
            if let Some(buf) = pem_bytes {
                match reqwest::Identity::from_pem(&buf) {
                    Ok(id) => {
                        let mut b = reqwest::Client::builder()
                            .timeout(Duration::from_secs(15))
                            .identity(id);
                        if let Ok(ca_path) = std::env::var("SSL_CERT_FILE") {
                            if let Ok(pem) = std::fs::read(&ca_path) {
                                if let Ok(cert) = reqwest::Certificate::from_pem(&pem) {
                                    b = b.add_root_certificate(cert);
                                }
                            }
                        }
                        match b.build() {
                            Ok(c) => mtls_client = Some(c),
                            Err(e) => warn!("Failed to build Mobilithek mTLS HTTP client: {e}"),
                        }
                    }
                    Err(e) => warn!("Invalid Mobilithek mTLS PEM at {cp}: {e}"),
                }
            } else {
                warn!("Mobilithek mTLS cert unreadable at {cp}; proceeding without mTLS");
            }
        }

        if let Some(du) = delfi_url {
            info!(
                "DELFI-Realtime primary configured (offer {MOBILITHEK_DELFI_OFFER_ID}); fallback={fallback_url_env}, mtls={}, api_key={}",
                mtls_client.is_some(),
                api_key.is_some()
            );
            *primary_url = du;
            Self {
                fallback_url: Some(fallback_url_env),
                primary_source_label: Some(format!("live:mobilithek:delfi:{MOBILITHEK_DELFI_OFFER_ID}")),
                api_key,
                header_name,
                mtls_client,
                ..Default::default()
            }
        } else {
            *primary_url = fallback_url_env;
            Self {
                fallback_url: None,
                primary_source_label: Some("live:realtime.gtfs.de".to_string()),
                ..Default::default()
            }
        }
    }
}

struct TimetableCache {
    entries: HashMap<NaiveDate, Arc<DayTimetable>>,
    lru: VecDeque<NaiveDate>, // front = least recently used, back = most recently used
    cap: usize,
    generation: u64,
}

impl TimetableCache {
    fn new(cap: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
            cap: cap.max(1),
            generation: 0,
        }
    }

    fn with_initial(cap: usize, date: NaiveDate, tt: Arc<DayTimetable>) -> Self {
        let mut cache = Self::new(cap);
        cache.insert_with_pinned(date, tt, date);
        cache
    }

    fn reset_with_new_generation(
        &mut self,
        date: NaiveDate,
        tt: Arc<DayTimetable>,
        pinned_today: NaiveDate,
    ) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.entries.clear();
        self.lru.clear();
        self.insert_with_pinned(date, tt, pinned_today);
        self.generation
    }

    /// Lock-friendly hot-path lookup when `date` is already the most recently used entry.
    fn get_if_mru(&self, date: &NaiveDate) -> Option<Arc<DayTimetable>> {
        if self.lru.back() == Some(date) {
            self.entries.get(date).map(Arc::clone)
        } else {
            None
        }
    }

    fn get_and_touch(&mut self, date: &NaiveDate) -> Option<Arc<DayTimetable>> {
        let tt = self.entries.get(date).map(Arc::clone)?;
        self.touch(date);
        Some(tt)
    }

    fn touch(&mut self, date: &NaiveDate) {
        if self.lru.back() == Some(date) {
            return;
        }
        if let Some(pos) = self.lru.iter().position(|d| d == date) {
            self.lru.remove(pos);
        }
        self.lru.push_back(*date);
    }

    fn insert_with_pinned(&mut self, date: NaiveDate, tt: Arc<DayTimetable>, pinned_today: NaiveDate) {
        self.entries.insert(date, tt);
        self.touch(&date);
        while self.entries.len() > self.cap {
            let Some(evict_pos) = self.lru.iter().position(|d| *d != pinned_today) else {
                break;
            };
            if let Some(evict_date) = self.lru.remove(evict_pos) {
                self.entries.remove(&evict_date);
                debug!("Evicted LRU timetable for {} (cap={}, pinned={})", evict_date, self.cap, pinned_today);
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn contains(&self, date: &NaiveDate) -> bool {
        self.entries.contains_key(date)
    }
}

#[derive(Debug)]
enum TimetableError {
    BadDate(String),
    Internal(String),
}

impl IntoResponse for TimetableError {
    fn into_response(self) -> axum::response::Response {
        match self {
            TimetableError::BadDate(msg) => (StatusCode::BAD_REQUEST, msg).into_response(),
            TimetableError::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response(),
        }
    }
}

struct AppState {
    model: Arc<DelayModel>,
    feeds: Arc<ArcSwap<StaticFeeds>>,
    raw_dir: PathBuf,
    rt_cache_dir: PathBuf,
    gtfs_rt_url: String,
    rt_cooldown: Duration,
    timetables: RwLock<TimetableCache>,
    timetable_build_locks: Mutex<HashMap<NaiveDate, Arc<Mutex<()>>>>,
    route_semaphore: Arc<tokio::sync::Semaphore>,
    live: RwLock<LiveOverlay>,
    rtrp: Arc<ArcSwap<Option<RtrpSnapshot>>>,
    rtrp_path: PathBuf,
    rt_refresh_gate: Mutex<Option<Instant>>,
    feed_reload_gate: Mutex<()>,
    admin_token: Option<String>,
    http_client: reqwest::Client,
    offline_replay_mode: bool,
    replay_clock: RwLock<Option<(NaiveDate, i64)>>,
    rt_sync: RtSyncState,
}

fn parse_env_bool(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    })
}

fn berlin_noon_ts(date: NaiveDate) -> i64 {
    let naive = date.and_hms_opt(12, 0, 0).expect("valid noon");
    chrono_tz::Europe::Berlin
        .from_local_datetime(&naive)
        .earliest()
        .or_else(|| chrono_tz::Europe::Berlin.from_local_datetime(&naive).latest())
        .map(|dt| dt.timestamp())
        .unwrap_or_else(|| naive.and_utc().timestamp())
}

/// Converts a `Europe/Berlin` local `(date, min_of_day)` to `(utc_epoch_sec, tz_offset_min)`.
fn berlin_local_to_utc_ts(date: NaiveDate, min_of_day: i32) -> (i64, i32) {
    let extra_days = min_of_day.div_euclid(1440) as i64;
    let rem_min = min_of_day.rem_euclid(1440) as u32;
    let target_date = date + chrono::Duration::days(extra_days);
    let naive = target_date
        .and_hms_opt(rem_min / 60, rem_min % 60, 0)
        .expect("valid local minute");
    let utc_naive = naive.and_utc().timestamp();
    let utc_ts = chrono_tz::Europe::Berlin
        .from_local_datetime(&naive)
        .earliest()
        .or_else(|| chrono_tz::Europe::Berlin.from_local_datetime(&naive).latest())
        .map(|dt| dt.timestamp())
        .unwrap_or(utc_naive);
    let tz_offset_min = ((utc_naive - utc_ts) / 60) as i32;
    (utc_ts, tz_offset_min)
}

impl AppState {
    async fn effective_today(&self) -> NaiveDate {
        if let Some((d, _)) = *self.replay_clock.read().await {
            d
        } else {
            berlin_today()
        }
    }

    async fn effective_now_ts(&self) -> i64 {
        if let Some((_, ts)) = *self.replay_clock.read().await {
            ts
        } else {
            chrono::Utc::now().timestamp()
        }
    }

    async fn get_or_build_timetable(&self, date: NaiveDate) -> Result<Arc<DayTimetable>, TimetableError> {
        self.get_or_build_timetable_with_gen(date).await.map(|(tt, _)| tt)
    }

    async fn get_or_build_timetable_with_gen(
        &self,
        date: NaiveDate,
    ) -> Result<(Arc<DayTimetable>, u64), TimetableError> {
        // Fast path: already cached as MRU.
        {
            let guard = self.timetables.read().await;
            let cur_gen = guard.generation;
            if let Some(tt) = guard.get_if_mru(&date) {
                return Ok((tt, cur_gen));
            }
        }
        {
            let mut guard = self.timetables.write().await;
            let cur_gen = guard.generation;
            if let Some(tt) = guard.get_and_touch(&date) {
                return Ok((tt, cur_gen));
            }
        }

        // Singleflight per date so concurrent cold misses coalesce into one build_day_timetable call.
        let date_lock = {
            let mut locks = self.timetable_build_locks.lock().await;
            if locks.len() > 64 {
                locks.retain(|_, arc| Arc::strong_count(arc) > 1);
            }
            Arc::clone(locks.entry(date).or_insert_with(|| Arc::new(Mutex::new(()))))
        };
        let _date_guard = date_lock.lock().await;

        // Re-check cache after acquiring the per-date lock.
        let (feeds, expected_gen) = {
            let mut guard = self.timetables.write().await;
            let cur_gen = guard.generation;
            if let Some(tt) = guard.get_and_touch(&date) {
                return Ok((tt, cur_gen));
            }
            (self.feeds.load_full(), cur_gen)
        };

        feeds
            .validate_date(date)
            .map_err(TimetableError::BadDate)?;

        let model = Arc::clone(&self.model);
        let built = tokio::task::spawn_blocking(move || {
            build_day_timetable(&feeds, &model, date).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| TimetableError::Internal(format!("Join error: {e}")))?
        .map_err(|e| TimetableError::Internal(format!("Failed building timetable for {date}: {e}")))?;

        if built.trips.is_empty() || !built.trips.iter().any(|t| t.service_day_offset == 0) {
            return Err(TimetableError::BadDate(format!(
                "No scheduled service found for {date}"
            )));
        }

        let arc = Arc::new(built);
        let pinned_today = self.effective_today().await;
        let mut guard = self.timetables.write().await;
        if guard.generation == expected_gen {
            guard.insert_with_pinned(date, Arc::clone(&arc), pinned_today);
            Ok((arc, expected_gen))
        } else {
            // A concurrent feed reload bumped generation while we built; never poison the new cache.
            debug!(
                "Discarding cache insert for {} built against stale feeds_generation={} (current={})",
                date, expected_gen, guard.generation
            );
            Ok((arc, expected_gen))
        }
    }

    async fn reload_feeds(&self) -> Result<ReloadFeedsResponse, (StatusCode, String)> {
        let _guard = self.feed_reload_gate.lock().await;
        let raw_dir = self.raw_dir.clone();
        let rt_cache_dir = self.rt_cache_dir.clone();
        let offline_replay_mode = self.offline_replay_mode;
        let model = Arc::clone(&self.model);
        let today = self.effective_today().await;

        let loaded = tokio::task::spawn_blocking(move || -> Result<(Arc<StaticFeeds>, NaiveDate, Arc<DayTimetable>, LiveOverlay), (StatusCode, String)> {
            let new_feeds = StaticFeeds::load_from_dir(&raw_dir)
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("Failed loading GTFS feeds from {}: {e}", raw_dir.display())))?;
            let target_date = if offline_replay_mode && new_feeds.validate_date(today).is_err() {
                new_feeds.min_date.unwrap_or(today)
            } else {
                today
            };
            new_feeds
                .validate_date(target_date)
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("Reloaded GTFS feeds rejected: {e}")))?;
            let built_tt = build_day_timetable(&new_feeds, &model, target_date)
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("Failed building timetable for {target_date}: {e}")))?;
            if built_tt.trips.is_empty() || !built_tt.trips.iter().any(|t| t.service_day_offset == 0) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("Reloaded GTFS feeds contain no scheduled service for {target_date}"),
                ));
            }
            let rt_pb_path = {
                let preferred = rt_cache_dir.join("realtime-free.pb");
                if preferred.exists() || offline_replay_mode {
                    preferred
                } else {
                    raw_dir.join("realtime-free.pb")
                }
            };
            // Never call retain_passed_stops_from across feed reloads (trip_idx/station_idx may shift).
            let new_live = if rt_pb_path.exists() {
                LiveOverlay::load_from_file(&rt_pb_path, &built_tt).unwrap_or_else(|e| {
                    warn!("Failed re-decoding cached GTFS-RT after feed reload: {}", e);
                    LiveOverlay {
                        date_str: built_tt.date_str.clone(),
                        ..Default::default()
                    }
                })
            } else {
                LiveOverlay {
                    date_str: built_tt.date_str.clone(),
                    ..Default::default()
                }
            };
            Ok((Arc::new(new_feeds), target_date, Arc::new(built_tt), new_live))
        })
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Feed reload join error: {e}")))??;

        let (new_feeds, target_date, new_tt, mut new_live) = loaded;
        let fallback_replay_ts = if self.offline_replay_mode {
            let now_ts = self.effective_now_ts().await;
            let ts = if target_date != today {
                new_live
                    .feed_timestamp
                    .map(|t| t as i64)
                    .unwrap_or_else(|| berlin_noon_ts(target_date))
            } else {
                now_ts
            };
            new_live.reference_now_ts = Some(ts);
            Some(ts)
        } else {
            None
        };

        // Fixed lock ordering: timetables -> live (matches refresh_gtfs_rt)
        let new_gen = {
            let mut tt_guard = self.timetables.write().await;
            let mut live_guard = self.live.write().await;
            let gen = tt_guard.reset_with_new_generation(target_date, Arc::clone(&new_tt), target_date);
            self.feeds.store(Arc::clone(&new_feeds));
            new_live.feeds_generation = gen;
            *live_guard = new_live;
            gen
        };
        if let Some(ts) = fallback_replay_ts {
            if target_date != today {
                *self.replay_clock.write().await = Some((target_date, ts));
            }
        }

        let resp = ReloadFeedsResponse {
            status: "ok",
            feeds_generation: new_gen,
            default_date: target_date.format("%Y-%m-%d").to_string(),
            gtfs_min_date: new_feeds.min_date.map(|d| d.format("%Y-%m-%d").to_string()),
            gtfs_max_date: new_feeds.max_date.map(|d| d.format("%Y-%m-%d").to_string()),
            gtfs_fv_crc32: format!("{:08x}", new_feeds.fv_crc32),
            gtfs_rv_crc32: format!("{:08x}", new_feeds.rv_crc32),
            gtfs_loaded_at_ts: new_feeds.loaded_at_ts,
            stations: new_tt.stations.len(),
            trips: new_tt.trips.len(),
            connections: new_tt.connections.len(),
        };
        info!(
            "Hot-reloaded static GTFS feeds: gen={}, date={}, fv_crc32={}, rv_crc32={}, trips={}, conns={}",
            resp.feeds_generation, resp.default_date, resp.gtfs_fv_crc32, resp.gtfs_rv_crc32, resp.trips, resp.connections
        );
        Ok(resp)
    }

    async fn fetch_gtfs_rt_conditional(
        &self,
        url: &str,
        is_primary: bool,
        send_validators: bool,
    ) -> Result<Option<RtHttpFetchOk>, String> {
        let client = if is_primary {
            self.rt_sync.mtls_client.as_ref().unwrap_or(&self.http_client)
        } else {
            &self.http_client
        };
        let mut req = client.get(url);
        if is_primary {
            if let Some(ref key) = self.rt_sync.api_key {
                if let Some(ref hname) = self.rt_sync.header_name {
                    req = req.header(hname.as_str(), key.as_str());
                } else {
                    req = req.bearer_auth(key);
                }
            }
        }
        if send_validators {
            let vals = self.rt_sync.validators.lock().await;
            if vals.source_url == url {
                if let Some(ref etag) = vals.etag {
                    req = req.header(header::IF_NONE_MATCH, etag.as_str());
                }
                if let Some(ref lm) = vals.last_modified {
                    req = req.header(header::IF_MODIFIED_SINCE, lm.as_str());
                }
            }
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("HTTP fetch failed for {url}: {e}"))?;
        if resp.status() == reqwest::StatusCode::NOT_MODIFIED {
            debug!("GTFS-RT 304 Not Modified from {url}");
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("GTFS-RT HTTP {} from {url}", resp.status()));
        }
        let new_etag = resp
            .headers()
            .get(header::ETAG)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
        let new_lm = resp
            .headers()
            .get(header::LAST_MODIFIED)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
        let bytes = resp.bytes().await.map_err(|e| format!("Read bytes failed: {e}"))?;
        // Return validators without committing yet — caller commits only after protobuf decode succeeds.
        Ok(Some(RtHttpFetchOk {
            bytes,
            source_url: url.to_string(),
            etag: new_etag,
            last_modified: new_lm,
        }))
    }

    async fn refresh_gtfs_rt(&self) -> Result<LiveOverlay, String> {
        if self.offline_replay_mode {
            return Err("GTFS-RT refresh disabled in OFFLINE_REPLAY_MODE".to_string());
        }
        let mut last_refresh = self.rt_refresh_gate.lock().await;
        if let Some(ts) = *last_refresh {
            if ts.elapsed() < self.rt_cooldown {
                debug!(
                    "GTFS-RT refresh skipped (within {}s cooldown)",
                    self.rt_cooldown.as_secs()
                );
                return Ok(self.live.read().await.clone());
            }
        }

        let today = self.effective_today().await;
        let (tt, expected_gen) = self.get_or_build_timetable_with_gen(today).await.map_err(|e| match e {
            TimetableError::BadDate(m) | TimetableError::Internal(m) => m,
        })?;
        let live_gen_matches = self.live.read().await.feeds_generation == expected_gen;
        let primary_label = self
            .rt_sync
            .primary_source_label
            .as_deref()
            .unwrap_or("live:realtime.gtfs.de");
        let (maybe_fetch, used_label) = match self
            .fetch_gtfs_rt_conditional(&self.gtfs_rt_url, true, live_gen_matches)
            .await
        {
            Ok(opt) => (opt, primary_label.to_string()),
            Err(primary_err) => {
                if let Some(ref fb_url) = self.rt_sync.fallback_url {
                    warn!("Primary GTFS-RT failed ({primary_err}); falling back to {fb_url}");
                    let opt = self
                        .fetch_gtfs_rt_conditional(fb_url, false, live_gen_matches)
                        .await?;
                    (opt, "live:realtime.gtfs.de".to_string())
                } else {
                    return Err(primary_err);
                }
            }
        };
        let Some(fetched) = maybe_fetch else {
            *last_refresh = Some(Instant::now());
            return Ok(self.live.read().await.clone());
        };

        // Decode & validate BEFORE committing HTTP validators or overwriting realtime-free.pb on disk.
        let mut new_overlay = LiveOverlay::decode_gtfs_rt_bytes(&fetched.bytes, &tt, &used_label)
            .map_err(|e| format!("Protobuf decode failed: {e}"))?;
        new_overlay.feeds_generation = expected_gen;

        {
            let mut vals = self.rt_sync.validators.lock().await;
            vals.source_url = fetched.source_url;
            vals.etag = fetched.etag;
            vals.last_modified = fetched.last_modified;
        }

        let cache_path = self.rt_cache_dir.join("realtime-free.pb");
        let seq = RT_TMP_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let tmp_path = self
            .rt_cache_dir
            .join(format!("realtime-free.pb.tmp.{}.{}", std::process::id(), seq));
        if let Err(e) = std::fs::create_dir_all(&self.rt_cache_dir)
            .and_then(|_| std::fs::write(&tmp_path, &fetched.bytes))
            .and_then(|_| std::fs::rename(&tmp_path, &cache_path))
        {
            let _ = std::fs::remove_file(&tmp_path);
            warn!(
                "Failed to write GTFS-RT cache {}: {} (continuing with in-memory overlay)",
                cache_path.display(),
                e
            );
        }

        let now_ts = self.effective_now_ts().await;
        let cached_ob_reqs = self.rt_sync.fresh_openboards_requests(now_ts).await;

        // Fixed lock ordering: timetables -> live (matches reload_feeds)
        let (saved, applied) = {
            let tt_guard = self.timetables.read().await;
            let mut live_guard = self.live.write().await;
            if tt_guard.generation != expected_gen {
                warn!(
                    "Discarding GTFS-RT refresh built against stale feeds_generation={} (current={})",
                    expected_gen, tt_guard.generation
                );
                (live_guard.clone(), false)
            } else {
                if live_guard.feeds_generation == expected_gen {
                    new_overlay.retain_passed_stops_from(&live_guard, &tt);
                }
                for ob_req in &cached_ob_reqs {
                    new_overlay.merge_openboards_overlay(&tt, ob_req, now_ts);
                }
                *live_guard = new_overlay.clone();
                (new_overlay, true)
            }
        };
        if applied {
            *last_refresh = Some(Instant::now());
        }
        Ok(saved)
    }
}

fn resolve_project_paths() -> (PathBuf, PathBuf, PathBuf) {
    let candidates = [
        PathBuf::from("."),
        PathBuf::from(".."),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf(),
    ];
    for base in candidates {
        let model = base.join("data/processed/delay_model.json");
        let raw = base.join("data/raw");
        let web_dist = base.join("web-app/dist");
        let web = if web_dist.join("index.html").exists() {
            web_dist
        } else {
            base.join("web")
        };
        if model.exists() && raw.exists() {
            return (model, raw, web);
        }
    }
    panic!("Could not locate data/processed/delay_model.json and data/raw");
}

fn resolve_rt_cache_dir(raw_dir: &PathBuf) -> PathBuf {
    std::env::var("RT_CACHE_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| raw_dir.clone())
}

fn resolve_rtrp_snapshot_path(raw_dir: &Path) -> PathBuf {
    std::env::var("RTRP_SNAPSHOT_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| raw_dir.parent().unwrap_or(raw_dir).join("live/live_snapshot.rtrp"))
}

fn load_initial_rtrp(path: &Path) -> Arc<ArcSwap<Option<RtrpSnapshot>>> {
    if !path.exists() {
        info!(
            "No RTRP snapshot found at {} (continuing with DelayModel fallback)",
            path.display()
        );
        return Arc::new(ArcSwap::from_pointee(None));
    }
    match RtrpSnapshot::load_from_file(path) {
        Ok(snap) => {
            info!(
                "Loaded RTRP snapshot from {}: n_trips={}, n_events={}, snapshot_ts={}",
                path.display(),
                snap.n_trips,
                snap.n_events,
                snap.snapshot_ts
            );
            Arc::new(ArcSwap::from_pointee(Some(snap)))
        }
        Err(e) => {
            warn!(
                "Failed loading RTRP snapshot from {}: {} (continuing with DelayModel fallback)",
                path.display(),
                e
            );
            Arc::new(ArcSwap::from_pointee(None))
        }
    }
}

fn build_cors_layer(allowed_origins: Option<&str>) -> CorsLayer {
    let Some(raw) = allowed_origins else {
        return CorsLayer::permissive();
    };
    let entries: Vec<&str> = raw
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if entries.is_empty() || entries.contains(&"*") {
        return CorsLayer::permissive();
    }
    let mut origins = Vec::with_capacity(entries.len());
    for entry in entries {
        match HeaderValue::from_str(entry) {
            Ok(hv) => origins.push(hv),
            Err(e) => warn!("Ignoring invalid ALLOWED_ORIGINS entry '{}': {}", entry, e),
        }
    }
    if origins.is_empty() {
        warn!("No valid origins found in ALLOWED_ORIGINS; falling back to permissive CORS");
        CorsLayer::permissive()
    } else {
        CorsLayer::new()
            .allow_origin(AllowOrigin::list(origins))
            .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
            .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION])
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn has_proxy_headers(headers: &HeaderMap) -> bool {
    [
        "cf-connecting-ip",
        "cf-ray",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "forwarded",
        "x-real-ip",
        "true-client-ip",
    ]
    .iter()
    .any(|name| headers.contains_key(*name))
}

fn check_admin_authorized(
    admin_token: Option<&str>,
    headers: &HeaderMap,
    peer_ip: Option<std::net::IpAddr>,
) -> bool {
    if let Some(expected) = admin_token {
        let Some(raw) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
            return false;
        };
        let Some((scheme, provided)) = raw.split_once(' ') else {
            return false;
        };
        if !scheme.eq_ignore_ascii_case("bearer") {
            return false;
        }
        return constant_time_eq(provided.trim().as_bytes(), expected.as_bytes());
    }
    // Fail closed when ADMIN_TOKEN is unset: require direct loopback without proxy headers.
    !has_proxy_headers(headers) && peer_ip.is_some_and(|ip| ip.is_loopback())
}

async fn require_admin_middleware(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: Next,
) -> axum::response::Response {
    let peer_ip = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip());
    if !check_admin_authorized(state.admin_token.as_deref(), req.headers(), peer_ip) {
        let status = if state.admin_token.is_some() {
            StatusCode::UNAUTHORIZED
        } else {
            StatusCode::FORBIDDEN
        };
        return (
            status,
            Json(serde_json::json!({ "error": "admin endpoint unauthorized" })),
        )
            .into_response();
    }
    next.run(req).await
}

#[derive(Serialize)]
struct ReloadFeedsResponse {
    status: &'static str,
    feeds_generation: u64,
    default_date: String,
    gtfs_min_date: Option<String>,
    gtfs_max_date: Option<String>,
    gtfs_fv_crc32: String,
    gtfs_rv_crc32: String,
    gtfs_loaded_at_ts: i64,
    stations: usize,
    trips: usize,
    connections: usize,
}

async fn api_admin_reload_feeds(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match state.reload_feeds().await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err((status, error)) => (status, Json(serde_json::json!({ "error": error }))).into_response(),
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    git_sha: &'static str,
    offline_replay_mode: bool,
    replay_date: Option<String>,
    default_date: String,
    feeds_generation: u64,
    gtfs_min_date: Option<String>,
    gtfs_max_date: Option<String>,
    gtfs_fv_crc32: String,
    gtfs_rv_crc32: String,
    gtfs_loaded_at_ts: i64,
    stations: usize,
    hubs: usize,
    footpaths: usize,
    trips: usize,
    connections: usize,
    model_events: u64,
    model_eval: serde_json::Value,
    live: LiveOverlay,
    rtrp_loaded: bool,
    rtrp_fresh: bool,
    rtrp_max_age_secs: i64,
    rtrp_snapshot_ts: Option<i64>,
    rtrp_age_secs: Option<i64>,
    rtrp_n_trips: Option<u32>,
    rtrp_n_events: Option<u32>,
}

async fn api_health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let today = state.effective_today().await;
    let (tt, tt_gen, feeds_snap) = {
        let (tt, mut tt_gen) = match state.get_or_build_timetable_with_gen(today).await {
            Ok(t) => t,
            Err(e) => return e.into_response(),
        };
        let guard = state.timetables.read().await;
        if guard.generation == tt_gen {
            (tt, tt_gen, state.feeds.load_full())
        } else {
            // Re-fetch once if a concurrent reload_feeds bumped generation in between.
            let fresh_gen = guard.generation;
            let fresh_feeds = state.feeds.load_full();
            let fresh_tt = guard.get_if_mru(&today).unwrap_or(tt);
            tt_gen = fresh_gen;
            (fresh_tt, tt_gen, fresh_feeds)
        }
    };
    let live_snapshot = state.live.read().await.clone();
    let live = if live_snapshot.date_str == tt.date_str && live_snapshot.feeds_generation == tt_gen {
        live_snapshot
    } else {
        LiveOverlay::default()
    };
    let now_ts = state.effective_now_ts().await;
    let replay_date = state
        .replay_clock
        .read()
        .await
        .map(|(d, _)| d.format("%Y-%m-%d").to_string());
    let rtrp_guard = state.rtrp.load();
    let (rtrp_loaded, rtrp_fresh, rtrp_snapshot_ts, rtrp_age_secs, rtrp_n_trips, rtrp_n_events) =
        match rtrp_guard.as_ref() {
            Some(snap) => {
                let age = if snap.snapshot_ts > 0 {
                    Some((now_ts - snap.snapshot_ts).max(0))
                } else {
                    None
                };
                let fresh =
                    rtrp_applies_to_date(snap, &tt.date_str) && live.is_rtrp_fresh_at(snap, now_ts);
                (
                    true,
                    fresh,
                    Some(snap.snapshot_ts),
                    age,
                    Some(snap.n_trips),
                    Some(snap.n_events),
                )
            }
            None => (false, false, None, None, None, None),
        };
    let footpath_count: usize = tt.footpaths.iter().map(|v| v.len()).sum();
    Json(HealthResponse {
        status: "ok",
        git_sha: env!("RTR_GIT_SHA"),
        offline_replay_mode: state.offline_replay_mode,
        replay_date,
        default_date: today.format("%Y-%m-%d").to_string(),
        feeds_generation: tt_gen,
        gtfs_min_date: feeds_snap.min_date.map(|d| d.format("%Y-%m-%d").to_string()),
        gtfs_max_date: feeds_snap.max_date.map(|d| d.format("%Y-%m-%d").to_string()),
        gtfs_fv_crc32: format!("{:08x}", feeds_snap.fv_crc32),
        gtfs_rv_crc32: format!("{:08x}", feeds_snap.rv_crc32),
        gtfs_loaded_at_ts: feeds_snap.loaded_at_ts,
        stations: tt.stations.len(),
        hubs: tt.hubs.len(),
        footpaths: footpath_count,
        trips: tt.trips.len(),
        connections: tt.connections.len(),
        model_events: state.model.meta.n_events,
        model_eval: state.model.meta.evaluation_nov24_30.clone(),
        live,
        rtrp_loaded,
        rtrp_fresh,
        rtrp_max_age_secs: RTRP_MAX_AGE_SECS,
        rtrp_snapshot_ts,
        rtrp_age_secs,
        rtrp_n_trips,
        rtrp_n_events,
    })
    .into_response()
}

#[derive(Deserialize)]
struct StationQuery {
    #[serde(default)]
    q: String,
    #[serde(default = "default_limit")]
    limit: usize,
}
fn default_limit() -> usize {
    12
}

async fn api_stations(
    State(state): State<Arc<AppState>>,
    Query(params): Query<StationQuery>,
) -> impl IntoResponse {
    let today = state.effective_today().await;
    let tt = match state.get_or_build_timetable(today).await {
        Ok(t) => t,
        Err(e) => return e.into_response(),
    };
    let results = search_hubs(&tt.hubs, &params.q, params.limit.clamp(1, 50));
    (
        [(
            header::CACHE_CONTROL,
            "public, max-age=3600, stale-while-revalidate=86400",
        )],
        Json(results),
    )
        .into_response()
}

#[derive(Deserialize)]
struct RouteQuery {
    from: String,
    to: String,
    date: Option<String>,
    mode: Option<String>,
    max_transfers: Option<usize>,
    deadline: Option<String>,
    risk: Option<String>,
    theta: Option<f64>,
    miss_penalty: Option<f64>,
    walk_offset: Option<i32>,
    walk_pace: Option<String>,
    hub_walks: Option<String>,
    min_dep: Option<String>,
    max_dep: Option<String>,
    sim: Option<String>,
}

fn parse_hub_walks(raw: Option<&str>) -> HashMap<String, i32> {
    let mut map = HashMap::new();
    let Some(s) = raw else {
        return map;
    };
    for pair in s.split(',') {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            let key = k.trim();
            if !key.is_empty() {
                if let Ok(mins) = v.trim().parse::<i32>() {
                    map.insert(key.to_string(), mins.clamp(2, 45));
                }
            }
        }
    }
    map
}

fn parse_hhmm_min(s: &str) -> Result<Option<i32>, String> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(None);
    }
    let mut parts = s.split(':');
    let h: i32 = parts
        .next()
        .and_then(|x| x.parse().ok())
        .ok_or_else(|| format!("Invalid time '{s}' (expected HH:MM)"))?;
    let m: i32 = parts
        .next()
        .and_then(|x| x.parse().ok())
        .ok_or_else(|| format!("Invalid time '{s}' (expected HH:MM)"))?;
    if parts.next().is_some() || !(0..=29).contains(&h) || !(0..=59).contains(&m) {
        return Err(format!("Invalid time '{s}' (expected HH:MM with 00<=HH<=29, 00<=MM<=59)"));
    }
    Ok(Some(h * 60 + m))
}

#[derive(Serialize)]
struct RouteApiResponse {
    #[serde(flatten)]
    result: QueryResult,
    live: LiveOverlay,
    feed_timestamp: Option<u64>,
    rtrp_snapshot_ts: Option<i64>,
}

async fn api_route(
    State(state): State<Arc<AppState>>,
    Query(q): Query<RouteQuery>,
) -> impl IntoResponse {
    let sim_overrides = match parse_sim_overrides(q.sim.as_deref()) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
    };

    let date = match q.date.as_deref() {
        Some(ds) if !ds.trim().is_empty() => match NaiveDate::parse_from_str(ds.trim(), "%Y-%m-%d") {
            Ok(d) => d,
            Err(_) => return (StatusCode::BAD_REQUEST, "Invalid date format (expected YYYY-MM-DD)").into_response(),
        },
        _ => state.effective_today().await,
    };

    let (tt, tt_gen) = match state.get_or_build_timetable_with_gen(date).await {
        Ok(t) => t,
        Err(e) => return e.into_response(),
    };

    let Some((origin_nodes, origin_label)) = resolve_query_nodes(&tt, &q.from) else {
        return (StatusCode::NOT_FOUND, format!("Origin station not found: {}", q.from)).into_response();
    };
    let Some((dest_nodes, dest_label)) = resolve_query_nodes(&tt, &q.to) else {
        return (StatusCode::NOT_FOUND, format!("Destination station not found: {}", q.to)).into_response();
    };

    let mode = match q.mode.as_deref().unwrap_or("flex").to_lowercase().as_str() {
        "regional" => TicketMode::Regional,
        "sparpreis" => TicketMode::Sparpreis,
        _ => TicketMode::Flex,
    };
    let risk_profile = match q.risk.as_deref().unwrap_or("balanced").to_lowercase().as_str() {
        "mean" => RiskProfile::Mean,
        "p90" => RiskProfile::P90,
        _ => RiskProfile::Balanced,
    };

    let theta = q
        .theta
        .filter(|x| x.is_finite())
        .map(|x| x.clamp(0.0, 0.12))
        .unwrap_or_else(|| risk_profile.default_theta());
    let miss_penalty_min = q
        .miss_penalty
        .filter(|x| x.is_finite())
        .map(|x| x.clamp(0.0, 60.0))
        .unwrap_or_else(|| risk_profile.default_miss_penalty());

    let deadline_min = match q.deadline.as_deref() {
        Some(s) => match parse_hhmm_min(s) {
            Ok(v) => v,
            Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
        },
        None => None,
    };
    let min_dep_min = match q.min_dep.as_deref() {
        Some(s) => match parse_hhmm_min(s) {
            Ok(v) => v.unwrap_or(0),
            Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
        },
        None => 0,
    };
    let max_dep_min = match q.max_dep.as_deref() {
        Some(s) => match parse_hhmm_min(s) {
            Ok(v) => v.unwrap_or(1439),
            Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
        },
        None => 1439,
    };

    let walk_pace = q
        .walk_pace
        .as_deref()
        .and_then(WalkPace::parse_str)
        .unwrap_or(WalkPace::Normal);
    let hub_walks = parse_hub_walks(q.hub_walks.as_deref());

    let params = QueryParams {
        origin_idx: origin_nodes[0],
        dest_idx: dest_nodes[0],
        origin_nodes,
        dest_nodes,
        origin_label: Some(origin_label),
        dest_label: Some(dest_label),
        max_transfers: q.max_transfers.unwrap_or(5).min(6),
        mode,
        deadline_min,
        risk_profile,
        theta,
        miss_penalty_min,
        walk_offset_min: q.walk_offset.unwrap_or(0).clamp(-4, 6),
        walk_pace,
        hub_walks,
        min_dep_min,
        max_dep_min,
    };

    let live_snapshot = state.live.read().await.clone();
    let model = Arc::clone(&state.model);
    let tt_clone = Arc::clone(&tt);
    let same_live_date =
        live_snapshot.date_str == tt.date_str && live_snapshot.feeds_generation == tt_gen;
    let mut live_for_task = if same_live_date {
        live_snapshot.clone()
    } else {
        LiveOverlay {
            date_str: tt.date_str.clone(),
            feeds_generation: tt_gen,
            ..Default::default()
        }
    };
    if !sim_overrides.is_empty() {
        live_for_task.apply_sim_overrides(&tt, &sim_overrides);
    }

    let now_ts = state.effective_now_ts().await;
    let replay_active = state.offline_replay_mode || state.replay_clock.read().await.is_some();
    if replay_active {
        live_for_task.reference_now_ts = Some(now_ts);
    }

    let rtrp_loaded = state.rtrp.load_full();
    let rtrp_for_date = if rtrp_loaded
        .as_ref()
        .as_ref()
        .is_some_and(|s| rtrp_applies_to_date(s, &tt.date_str) && live_for_task.is_rtrp_fresh_at(s, now_ts))
    {
        Some(Arc::clone(&rtrp_loaded))
    } else {
        None
    };
    let rtrp_snapshot_ts = rtrp_for_date
        .as_deref()
        .and_then(|o| o.as_ref())
        .map(|s| s.snapshot_ts);
    let feed_timestamp = live_for_task.feed_timestamp;
    live_for_task.rtrp = rtrp_for_date.clone();

    let resp_live = if same_live_date {
        live_for_task.clone()
    } else {
        let mut ov = live_snapshot;
        ov.simulated_trip_ids = live_for_task.simulated_trip_ids.clone();
        ov
    };

    let is_cacheable = sim_overrides.is_empty() && !replay_active;
    let mut gateway_fallback_header: Option<&'static str> = None;

    // Opt-in shadow path: when RTR_NIGIRI_GATEWAY_URL is unset (default), skip
    // completely so legacy meat.rs behavior stays 100% unchanged.
    if let Some(gw_url) = gateway_url_from_env() {
        let (dep_epoch_sec, tz_offset_min) = berlin_local_to_utc_ts(date, params.min_dep_min);
        let from_id = tt
            .stations
            .get(params.origin_idx as usize)
            .map(|s| s.gtfs_id.as_str())
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| q.from.trim())
            .to_string();
        let to_id = tt
            .stations
            .get(params.dest_idx as usize)
            .map(|s| s.gtfs_id.as_str())
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| q.to.trim())
            .to_string();
        let mode_str = q.mode.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let walk_pace_str = q.walk_pace.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let gw_req = GatewayRouteRequest {
            from: from_id,
            to: to_id,
            date: Some(tt.date_str.clone()),
            dep_epoch_sec,
            window_min: (params.max_dep_min - params.min_dep_min).max(15),
            max_transfers: params.max_transfers as u8,
            include_static_pass: true,
            include_leg_alternatives: true,
            use_meat_dp: None,
            tz_offset_min: Some(tz_offset_min),
            mode: mode_str.clone(),
            walk_pace: walk_pace_str.clone(),
        };
        match fetch_gateway_routes(&state.http_client, &gw_url, &gw_req, NIGIRI_GATEWAY_TIMEOUT).await {
            Ok(gw_resp) if !gw_resp.candidates.is_empty() => {
                let rtrp_ref = rtrp_for_date.as_deref().and_then(|o| o.as_ref());
                let origin_lbl = params.origin_label.as_deref().unwrap_or(&q.from);
                let dest_lbl = params.dest_label.as_deref().unwrap_or(&q.to);
                let (result, matched_legs, match_mode) = map_gateway_response_to_query_result(
                    &gw_resp,
                    rtrp_ref,
                    model.meta.bin_upper.clone(),
                    model.meta.bin_labels.clone(),
                    origin_lbl,
                    dest_lbl,
                    &tt.date_str,
                    &params,
                );
                let cache_control = if is_cacheable {
                    "public, max-age=5, stale-while-revalidate=10"
                } else {
                    "no-store"
                };
                let mut headers = HeaderMap::new();
                headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_control));
                headers.insert("x-rtr-backend", HeaderValue::from_static("nigiri-gateway"));
                headers.insert("x-rtr-rtrp-match-mode", HeaderValue::from_static(match_mode));
                if let Ok(v) = HeaderValue::from_str(&matched_legs.to_string()) {
                    headers.insert("x-rtr-rtrp-matched", v);
                }
                let mut unforwarded = Vec::new();
                if mode_str.as_deref().is_some_and(|m| m != "flex") {
                    unforwarded.push("mode");
                }
                if walk_pace_str.as_deref().is_some_and(|w| w != "normal") {
                    unforwarded.push("walk_pace");
                }
                if !unforwarded.is_empty() {
                    if let Ok(v) = HeaderValue::from_str(&unforwarded.join(",")) {
                        headers.insert("x-rtr-unforwarded-params", v);
                    }
                }
                return (
                    headers,
                    Json(RouteApiResponse {
                        result,
                        live: resp_live,
                        feed_timestamp,
                        rtrp_snapshot_ts,
                    }),
                )
                    .into_response();
            }
            Ok(_) => {
                warn!("nigiri-gateway returned 0 candidates; falling back to meat.rs");
                gateway_fallback_header = Some("meat-fallback");
            }
            Err(e) => {
                warn!(error = %e, "nigiri-gateway request failed; falling back to meat.rs");
                gateway_fallback_header = Some("meat-fallback");
            }
        }
    }

    let permit = match Arc::clone(&state.route_semaphore).try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                [(header::RETRY_AFTER, "1")],
                Json(serde_json::json!({
                    "error": "Routing engine busy; please retry shortly"
                })),
            )
                .into_response();
        }
    };

    let sim_ov_for_task = sim_overrides;
    let result = match tokio::task::spawn_blocking(move || {
        // Hold semaphore permit for the true lifetime of blocking work even if client disconnects.
        let _permit = permit;
        let _rtrp_guard = enter_rtrp_context(rtrp_for_date, sim_ov_for_task);
        query_resilient_routes(&tt_clone, &model, &live_for_task, &params)
    })
    .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "error": format!("Routing task failed: {e}")
                })),
            )
                .into_response();
        }
    };

    let cache_control = if is_cacheable {
        "public, max-age=5, stale-while-revalidate=10"
    } else {
        "no-store"
    };
    let mut headers = HeaderMap::new();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_control));
    if let Some(fb) = gateway_fallback_header {
        headers.insert("x-rtr-backend", HeaderValue::from_static(fb));
    }
    (
        headers,
        Json(RouteApiResponse {
            result,
            live: resp_live,
            feed_timestamp,
            rtrp_snapshot_ts,
        }),
    )
        .into_response()
}

#[derive(Deserialize)]
struct TripQuery {
    trip_id: String,
    date: Option<String>,
    from_id: Option<String>,
    to_id: Option<String>,
    sim: Option<String>,
}

#[derive(Serialize)]
struct TripStopInfo {
    seq: usize,
    station_id: String,
    station_name: String,
    track: Option<String>,
    arr_min: i32,
    dep_min: i32,
    expected_delay_min: f64,
    expected_arr_delay_min: f64,
    expected_dep_delay_min: f64,
    live_delay_min: Option<i32>,
    live_arr_delay_min: Option<i32>,
    live_dep_delay_min: Option<i32>,
    live_canceled: bool,
    is_bottleneck_hub: bool,
    avg_added_delay: f64,
    segment: &'static str,
}

#[derive(Serialize)]
struct TripTrajectoryResponse {
    trip_id: String,
    route_short: String,
    train_cat: String,
    origin_name: String,
    terminus_name: String,
    total_stops: usize,
    live_canceled: bool,
    feed_timestamp: Option<u64>,
    rtrp_snapshot_ts: Option<i64>,
    stops: Vec<TripStopInfo>,
}

async fn api_trip(
    State(state): State<Arc<AppState>>,
    Query(q): Query<TripQuery>,
) -> impl IntoResponse {
    let sim_overrides = match parse_sim_overrides(q.sim.as_deref()) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
    };

    let date = match q.date.as_deref() {
        Some(s) if !s.trim().is_empty() => match NaiveDate::parse_from_str(s.trim(), "%Y-%m-%d") {
            Ok(d) => d,
            Err(_) => return (StatusCode::BAD_REQUEST, "Invalid date (YYYY-MM-DD)").into_response(),
        },
        _ => state.effective_today().await,
    };
    let (tt, tt_gen) = match state.get_or_build_timetable_with_gen(date).await {
        Ok(t) => t,
        Err(e) => return e.into_response(),
    };
    let live_snapshot = state.live.read().await.clone();
    let mut live = if live_snapshot.date_str == tt.date_str && live_snapshot.feeds_generation == tt_gen {
        live_snapshot
    } else {
        LiveOverlay {
            date_str: tt.date_str.clone(),
            feeds_generation: tt_gen,
            ..Default::default()
        }
    };
    if !sim_overrides.is_empty() {
        live.apply_sim_overrides(&tt, &sim_overrides);
    }
    let now_ts = state.effective_now_ts().await;
    let replay_active = state.offline_replay_mode || state.replay_clock.read().await.is_some();
    if replay_active {
        live.reference_now_ts = Some(now_ts);
    }
    let rtrp_loaded = state.rtrp.load_full();
    live.rtrp = if rtrp_loaded
        .as_ref()
        .as_ref()
        .is_some_and(|s| rtrp_applies_to_date(s, &tt.date_str) && live.is_rtrp_fresh_at(s, now_ts))
    {
        Some(rtrp_loaded)
    } else {
        None
    };
    let rtrp_snapshot_ts = live
        .rtrp
        .as_deref()
        .and_then(|o| o.as_ref())
        .map(|s| s.snapshot_ts);
    let feed_timestamp = live.feed_timestamp;

    let Some(trip) = tt
        .trips
        .iter()
        .find(|t| t.internal_id == q.trip_id)
        .or_else(|| tt.trips.iter().find(|t| t.raw_trip_id == q.trip_id))
    else {
        return (StatusCode::NOT_FOUND, format!("Trip '{}' not found", q.trip_id)).into_response();
    };

    let n = trip.stop_indices.len();
    let match_stop_pos = |id: &str, start: usize| -> Option<usize> {
        if let Some((p, _)) = trip
            .stop_indices
            .iter()
            .enumerate()
            .skip(start)
            .find(|&(_, &si)| tt.stations[si as usize].gtfs_id == id)
        {
            return Some(p);
        }
        let id_base = id.split("::").next().unwrap_or(id);
        trip.stop_indices
            .iter()
            .enumerate()
            .skip(start)
            .find(|&(_, &si)| {
                let st_id = &tt.stations[si as usize].gtfs_id;
                st_id.split("::").next().unwrap_or(st_id) == id_base
            })
            .map(|(p, _)| p)
    };
    let board_pos = q
        .from_id
        .as_deref()
        .and_then(|fid| match_stop_pos(fid, 0))
        .unwrap_or(0);
    let alight_pos = q
        .to_id
        .as_deref()
        .and_then(|tid| match_stop_pos(tid, board_pos))
        .unwrap_or_else(|| n.saturating_sub(1));

    let trip_level_canceled = live.by_trip_idx.get(&trip.idx).is_some_and(|l| l.canceled);
    let mut stops = Vec::with_capacity(n);
    for pos in 0..n {
        let st = &tt.stations[trip.stop_indices[pos] as usize];
        let (eff_dist, live_d, live_can) =
            live.effective_dist(&state.model, &tt, trip.idx, pos, &trip.dists[pos]);
        let exp_arr = (state.model.mean_delay(&eff_dist).max(0.0) * 10.0).round() / 10.0;
        let exp_dep = (live
            .expected_dep_delay_at(&state.model, &tt, trip.idx, pos, exp_arr)
            .max(0.0)
            * 10.0)
            .round()
            / 10.0;
        let live_arr_d = live.stop_arr_delay_at(&tt, trip.idx, pos);
        let live_dep_d = live.stop_dep_delay_at(&tt, trip.idx, pos);
        let segment = if pos < board_pos {
            "upstream"
        } else if pos <= alight_pos {
            "ridden"
        } else {
            "onward"
        };
        let track = live
            .live_track_at(&tt, trip.idx, pos)
            .map(|s| s.to_string())
            .or_else(|| {
                trip.stop_child_ids
                    .get(pos)
                    .and_then(|cid| tt.hub_platforms_cfg.child_platforms.get(cid))
                    .map(|p| p.track.clone())
            });
        stops.push(TripStopInfo {
            seq: pos + 1,
            station_id: st.gtfs_id.clone(),
            station_name: st.name.clone(),
            track,
            arr_min: trip.arr_mins[pos],
            dep_min: trip.dep_mins[pos],
            expected_delay_min: exp_arr,
            expected_arr_delay_min: exp_arr,
            expected_dep_delay_min: exp_dep,
            live_delay_min: live_d,
            live_arr_delay_min: live_arr_d,
            live_dep_delay_min: live_dep_d,
            live_canceled: live_can,
            is_bottleneck_hub: st.avg_added_delay >= 0.25 || st.avg_delay >= 7.5,
            avg_added_delay: (st.avg_added_delay * 100.0).round() / 100.0,
            segment,
        });
    }
    let all_stops_canceled = !stops.is_empty() && stops.iter().all(|s| s.live_canceled);
    let has_endpoints = q.from_id.is_some() || q.to_id.is_some();
    let board_or_alight_canceled = stops.get(board_pos).is_some_and(|s| s.live_canceled)
        || stops.get(alight_pos).is_some_and(|s| s.live_canceled);
    let trip_canceled =
        trip_level_canceled || all_stops_canceled || (has_endpoints && board_or_alight_canceled);

    let origin_name = stops.first().map(|s| s.station_name.clone()).unwrap_or_default();
    let terminus_name = stops.last().map(|s| s.station_name.clone()).unwrap_or_default();
    let route_short = if trip.route_short.is_empty() {
        trip.train_cat.clone()
    } else {
        trip.route_short.clone()
    };

    let cache_control = if sim_overrides.is_empty() && !replay_active {
        "public, max-age=5, stale-while-revalidate=10"
    } else {
        "no-store"
    };
    (
        [(header::CACHE_CONTROL, cache_control)],
        Json(TripTrajectoryResponse {
            trip_id: trip.internal_id.clone(),
            route_short,
            train_cat: trip.train_cat.clone(),
            origin_name,
            terminus_name,
            total_stops: n,
            live_canceled: trip_canceled,
            feed_timestamp,
            rtrp_snapshot_ts,
            stops,
        }),
    )
        .into_response()
}

#[derive(Deserialize)]
struct BottleneckQuery {
    #[serde(default = "default_bn_limit")]
    limit: usize,
    #[serde(default = "default_min_events")]
    min_events: u64,
}
fn default_bn_limit() -> usize {
    40
}
fn default_min_events() -> u64 {
    2000
}

#[derive(Serialize)]
struct BottleneckItem {
    station_key: String,
    name: String,
    n_events: u64,
    avg_delay: f64,
    avg_added_delay: f64,
    p_gt5: f64,
    p_gt15: f64,
    cancel_rate: f64,
    rho: f64,
}

async fn api_bottlenecks(
    State(state): State<Arc<AppState>>,
    Query(q): Query<BottleneckQuery>,
) -> impl IntoResponse {
    let mut items: Vec<BottleneckItem> = state
        .model
        .bottlenecks
        .iter()
        .filter(|(_, stats)| stats.n_events >= q.min_events)
        .map(|(sk, stats)| {
            let cname = state
                .model
                .station_meta
                .get(sk)
                .map(|m| m.canonical_name.clone())
                .unwrap_or_else(|| sk.clone());
            let rho = state.model.station_rho(Some(sk));
            BottleneckItem {
                station_key: sk.clone(),
                name: cname,
                n_events: stats.n_events,
                avg_delay: stats.avg_delay,
                avg_added_delay: stats.avg_added_delay,
                p_gt5: stats.p_gt5,
                p_gt15: stats.p_gt15,
                cancel_rate: stats.cancel_rate,
                rho,
            }
        })
        .collect();
    items.sort_by(|a, b| {
        b.avg_added_delay
            .partial_cmp(&a.avg_added_delay)
            .unwrap()
            .then_with(|| a.station_key.cmp(&b.station_key))
    });
    items.truncate(q.limit.clamp(1, 200));
    (
        [(
            header::CACHE_CONTROL,
            "public, max-age=3600, stale-while-revalidate=86400",
        )],
        Json(items),
    )
        .into_response()
}

async fn api_rt_refresh(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if state.offline_replay_mode {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": "GTFS-RT refresh disabled in OFFLINE_REPLAY_MODE"
            })),
        )
            .into_response();
    }
    match state.refresh_gtfs_rt().await {
        Ok(live) => Json(live).into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, e).into_response(),
    }
}

#[derive(Serialize)]
struct OverlayTripSnapshot {
    delay_min: Option<i32>,
    canceled: bool,
    is_simulated: bool,
    source: String,
    stop_arr_delays: BTreeMap<String, i32>,
    stop_dep_delays: BTreeMap<String, i32>,
    skipped_stops: BTreeSet<String>,
}

#[derive(Serialize)]
struct OverlaySnapshotResponse {
    date_str: String,
    feed_timestamp: Option<u64>,
    total_entities: usize,
    matched_trips: usize,
    delayed_trips: usize,
    canceled_trips: usize,
    last_refresh_source: String,
    trips: BTreeMap<String, OverlayTripSnapshot>,
}

async fn api_rt_overlay_snapshot(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let live = state.live.read().await.clone();
    let date = if !live.date_str.trim().is_empty() {
        match NaiveDate::parse_from_str(live.date_str.trim(), "%Y-%m-%d") {
            Ok(d) => d,
            Err(_) => state.effective_today().await,
        }
    } else {
        state.effective_today().await
    };
    let (tt, tt_gen) = match state.get_or_build_timetable_with_gen(date).await {
        Ok(t) => t,
        Err(e) => return e.into_response(),
    };

    let gz_result = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        let mut trips: BTreeMap<String, OverlayTripSnapshot> = BTreeMap::new();
        if live.date_str == tt.date_str && live.feeds_generation == tt_gen {
            for (&trip_idx, status) in &live.by_trip_idx {
                let Some(trip) = tt.trips.get(trip_idx as usize) else {
                    continue;
                };
                let mut stop_arr_delays: BTreeMap<String, i32> = BTreeMap::new();
                for (&sidx, &d) in &status.stop_arr_delays {
                    if let Some(st) = tt.stations.get(sidx as usize) {
                        stop_arr_delays.insert(st.gtfs_id.clone(), d);
                    }
                }
                let mut stop_dep_delays: BTreeMap<String, i32> = BTreeMap::new();
                for (&sidx, &d) in &status.stop_dep_delays {
                    if let Some(st) = tt.stations.get(sidx as usize) {
                        stop_dep_delays.insert(st.gtfs_id.clone(), d);
                    }
                }
                let mut skipped_stops: BTreeSet<String> = BTreeSet::new();
                for &sidx in &status.skipped_stops {
                    if let Some(st) = tt.stations.get(sidx as usize) {
                        skipped_stops.insert(st.gtfs_id.clone());
                    }
                }
                trips.insert(
                    trip.internal_id.clone(),
                    OverlayTripSnapshot {
                        delay_min: status.delay_min,
                        canceled: status.canceled,
                        is_simulated: status.is_simulated,
                        source: status.source.clone(),
                        stop_arr_delays,
                        stop_dep_delays,
                        skipped_stops,
                    },
                );
            }
        }

        let payload = OverlaySnapshotResponse {
            date_str: live.date_str,
            feed_timestamp: live.feed_timestamp,
            total_entities: live.total_entities,
            matched_trips: live.matched_trips,
            delayed_trips: live.delayed_trips,
            canceled_trips: live.canceled_trips,
            last_refresh_source: live.last_refresh_source,
            trips,
        };

        let json_bytes = serde_json::to_vec(&payload).map_err(|e| format!("JSON serialize failed: {e}"))?;
        let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
        encoder
            .write_all(&json_bytes)
            .map_err(|e| format!("Gzip encode failed: {e}"))?;
        encoder.finish().map_err(|e| format!("Gzip finish failed: {e}"))
    })
    .await;

    let gz_bytes = match gz_result {
        Ok(Ok(b)) => b,
        Ok(Err(msg)) => return (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response(),
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Overlay snapshot task failed: {e}"),
            )
                .into_response()
        }
    };

    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "application/json"),
            (axum::http::header::CONTENT_ENCODING, "gzip"),
        ],
        gz_bytes,
    )
        .into_response()
}

#[derive(Deserialize)]
struct LoadFrameRequest {
    date: String,
    pb_path: Option<String>,
    rtrp_path: Option<String>,
    now_ts: Option<i64>,
    #[serde(default)]
    clear_rtrp: bool,
    #[serde(default)]
    retain_passed_stops: bool,
}

#[derive(Serialize)]
struct LoadFrameResponse {
    status: &'static str,
    date: String,
    now_ts: i64,
    live: LiveOverlay,
    rtrp_loaded: bool,
    rtrp_fresh: bool,
    rtrp_snapshot_ts: Option<i64>,
    rtrp_n_trips: Option<u32>,
    rtrp_n_events: Option<u32>,
}

async fn api_rt_load_frame(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadFrameRequest>,
) -> impl IntoResponse {
    if !state.offline_replay_mode {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({"error": "load_frame is only available in OFFLINE_REPLAY_MODE"})),
        )
            .into_response();
    }

    let date = match NaiveDate::parse_from_str(req.date.trim(), "%Y-%m-%d") {
        Ok(d) => d,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": "Invalid date format (expected YYYY-MM-DD)"})),
            )
                .into_response()
        }
    };

    let (tt, built_gen) = match state.get_or_build_timetable_with_gen(date).await {
        Ok(t) => t,
        Err(e) => return e.into_response(),
    };

    let pb_path_clean = req
        .pb_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut new_overlay = if let Some(ref p) = pb_path_clean {
        let p_clone = p.clone();
        let tt_clone = Arc::clone(&tt);
        let decoded = tokio::task::spawn_blocking(move || -> Result<LiveOverlay, (StatusCode, String)> {
            let bytes = std::fs::read(&p_clone).map_err(|e| {
                let code = if e.kind() == std::io::ErrorKind::NotFound {
                    StatusCode::NOT_FOUND
                } else {
                    StatusCode::BAD_REQUEST
                };
                (code, format!("Failed reading pb_path {}: {}", p_clone.display(), e))
            })?;
            LiveOverlay::decode_gtfs_rt_bytes(&bytes, &tt_clone, "offline:load_frame")
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("Protobuf decode failed: {e}")))
        })
        .await;
        match decoded {
            Ok(Ok(ov)) => ov,
            Ok(Err((code, msg))) => {
                return (code, Json(serde_json::json!({"error": msg}))).into_response()
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": format!("PB load task failed: {e}")})),
                )
                    .into_response()
            }
        }
    } else {
        LiveOverlay {
            date_str: tt.date_str.clone(),
            last_refresh_source: "offline:empty".to_string(),
            ..Default::default()
        }
    };

    let rtrp_path_clean = req
        .rtrp_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let loaded_rtrp: Option<Option<RtrpSnapshot>> = if let Some(ref rp) = rtrp_path_clean {
        let rp_clone = rp.clone();
        let res = tokio::task::spawn_blocking(move || RtrpSnapshot::load_from_file(&rp_clone)).await;
        match res {
            Ok(Ok(snap)) => Some(Some(snap)),
            Ok(Err(RtrpError::Io(e))) if e.kind() == std::io::ErrorKind::NotFound => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({
                        "error": format!("RTRP snapshot not found: {}", rp.display())
                    })),
                )
                    .into_response()
            }
            Ok(Err(e)) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": e.to_string()})),
                )
                    .into_response()
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": format!("RTRP load task failed: {e}")})),
                )
                    .into_response()
            }
        }
    } else if req.clear_rtrp {
        Some(None)
    } else {
        None
    };

    if let Some(new_rtrp) = loaded_rtrp {
        state.rtrp.store(Arc::new(new_rtrp));
    }

    let rtrp_guard = state.rtrp.load();
    let resolved_now_ts = req.now_ts.unwrap_or_else(|| {
        if let Some(fts) = new_overlay.feed_timestamp {
            fts as i64
        } else if let Some(snap) = rtrp_guard.as_ref() {
            if snap.snapshot_ts > 0 {
                snap.snapshot_ts
            } else {
                berlin_noon_ts(date)
            }
        } else {
            berlin_noon_ts(date)
        }
    });

    new_overlay.reference_now_ts = Some(resolved_now_ts);

    // Fixed lock ordering: timetables -> live; reject stale builds before mutating replay_clock/live.
    {
        let mut tt_guard = state.timetables.write().await;
        let mut live_guard = state.live.write().await;
        if tt_guard.generation != built_gen {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": "Static GTFS feeds reloaded concurrently; retry load_frame"
                })),
            )
                .into_response();
        }
        tt_guard.touch(&date);
        if req.retain_passed_stops
            && pb_path_clean.is_some()
            && live_guard.feeds_generation == built_gen
        {
            new_overlay.retain_passed_stops_from(&live_guard, &tt);
        }
        new_overlay.feeds_generation = built_gen;
        *live_guard = new_overlay.clone();
    }
    {
        let mut clk = state.replay_clock.write().await;
        *clk = Some((date, resolved_now_ts));
    }

    let (rtrp_loaded_flag, rtrp_fresh, rtrp_snapshot_ts, rtrp_n_trips, rtrp_n_events) =
        match rtrp_guard.as_ref() {
            Some(snap) => (
                true,
                rtrp_applies_to_date(snap, &tt.date_str)
                    && new_overlay.is_rtrp_fresh_at(snap, resolved_now_ts),
                Some(snap.snapshot_ts),
                Some(snap.n_trips),
                Some(snap.n_events),
            ),
            None => (false, false, None, None, None),
        };

    (
        StatusCode::OK,
        Json(LoadFrameResponse {
            status: "ok",
            date: tt.date_str.clone(),
            now_ts: resolved_now_ts,
            live: new_overlay,
            rtrp_loaded: rtrp_loaded_flag,
            rtrp_fresh,
            rtrp_snapshot_ts,
            rtrp_n_trips,
            rtrp_n_events,
        }),
    )
        .into_response()
}

#[derive(Serialize)]
struct ReloadSnapshotResponse {
    status: &'static str,
    path: String,
    n_trips: u32,
    n_events: u32,
    snapshot_ts: i64,
    horizon_end_ts: i64,
    crc32: u32,
}

#[derive(Serialize)]
struct ReloadSnapshotError {
    error: String,
}

async fn api_rt_reload_snapshot(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let path = state.rtrp_path.clone();
    let res = tokio::task::spawn_blocking(move || RtrpSnapshot::load_from_file(&path)).await;
    match res {
        Ok(Ok(snap)) => {
            let n_trips = snap.n_trips;
            let n_events = snap.n_events;
            let snapshot_ts = snap.snapshot_ts;
            let horizon_end_ts = snap.horizon_end_ts;
            let crc32 = snap.crc32;
            state.rtrp.store(Arc::new(Some(snap)));
            info!(
                "Hot-reloaded RTRP snapshot {}: n_trips={}, n_events={}, snapshot_ts={}",
                state.rtrp_path.display(),
                n_trips,
                n_events,
                snapshot_ts
            );
            (
                StatusCode::OK,
                Json(ReloadSnapshotResponse {
                    status: "ok",
                    path: state.rtrp_path.display().to_string(),
                    n_trips,
                    n_events,
                    snapshot_ts,
                    horizon_end_ts,
                    crc32,
                }),
            )
                .into_response()
        }
        Ok(Err(RtrpError::Io(e))) if e.kind() == std::io::ErrorKind::NotFound => (
            StatusCode::NOT_FOUND,
            Json(ReloadSnapshotError {
                error: format!("RTRP snapshot not found: {}", state.rtrp_path.display()),
            }),
        )
            .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(ReloadSnapshotError {
                error: e.to_string(),
            }),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ReloadSnapshotError {
                error: format!("RTRP reload task failed: {e}"),
            }),
        )
            .into_response(),
    }
}

#[derive(Serialize)]
struct OpenBoardsOverlayResponse {
    status: &'static str,
    stats: OpenBoardsMergeStats,
    matched_trips: usize,
    delayed_trips: usize,
    canceled_trips: usize,
    openboards_overlay_ts: Option<i64>,
    openboards_source: Option<String>,
}

async fn api_rt_openboards_overlay(
    State(state): State<Arc<AppState>>,
    Json(req): Json<OpenBoardsOverlayRequest>,
) -> impl IntoResponse {
    let today = state.effective_today().await;
    let (tt, expected_gen) = match state.get_or_build_timetable_with_gen(today).await {
        Ok(t) => t,
        Err(e) => return e.into_response(),
    };
    let now_ts = state.effective_now_ts().await;
    let (stats, matched_trips, delayed_trips, canceled_trips, ob_ts, ob_src) = {
        let tt_guard = state.timetables.read().await;
        let mut live_guard = state.live.write().await;
        if tt_guard.generation != expected_gen {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": "Static GTFS feeds reloaded concurrently; retry openboards_overlay"
                })),
            )
                .into_response();
        }
        if live_guard.date_str.is_empty() {
            live_guard.date_str = tt.date_str.clone();
            live_guard.feeds_generation = expected_gen;
        } else if live_guard.date_str != tt.date_str || live_guard.feeds_generation != expected_gen {
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": "LiveOverlay is on a stale service date or GTFS generation; retry after GTFS-RT refresh"
                })),
            )
                .into_response();
        }
        let st = live_guard.merge_openboards_overlay(&tt, &req, now_ts);
        (
            st,
            live_guard.matched_trips,
            live_guard.delayed_trips,
            live_guard.canceled_trips,
            live_guard.openboards_overlay_ts,
            live_guard.openboards_source.clone(),
        )
    };
    if stats.matched_stops > 0 {
        state.rt_sync.upsert_openboards_records(&req, now_ts).await;
    }
    info!(
        "Merged OpenBoards overlay: fresh={}, stale={}, matched_stops={}, delays={}, plats={}, cancels={}, missing_filled={}",
        stats.accepted_fresh,
        stats.rejected_stale,
        stats.matched_stops,
        stats.updated_delays,
        stats.updated_platforms,
        stats.added_cancels,
        stats.filled_missing_trips
    );
    (
        StatusCode::OK,
        Json(OpenBoardsOverlayResponse {
            status: "ok",
            stats,
            matched_trips,
            delayed_trips,
            canceled_trips,
            openboards_overlay_ts: ob_ts,
            openboards_source: ob_src,
        }),
    )
        .into_response()
}

fn build_admin_router(state: Arc<AppState>) -> Router {
    let mut admin = Router::new()
        .route("/api/rt/reload_snapshot", post(api_rt_reload_snapshot))
        .route("/api/rt/openboards_overlay", post(api_rt_openboards_overlay))
        .route("/api/admin/reload_feeds", post(api_admin_reload_feeds));
    if state.offline_replay_mode {
        admin = admin.route("/api/rt/load_frame", post(api_rt_load_frame));
    }
    admin
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_admin_middleware,
        ))
        .with_state(state)
}

#[cfg(test)]
fn build_app(state: Arc<AppState>, web_dir: PathBuf, cors: CorsLayer) -> Router {
    build_app_with_admin(state, web_dir, cors, true)
}

fn build_app_with_admin(
    state: Arc<AppState>,
    web_dir: PathBuf,
    cors: CorsLayer,
    mount_admin: bool,
) -> Router {
    let serve_web = ServeDir::new(&web_dir)
        .append_index_html_on_directories(true)
        .fallback(ServeFile::new(web_dir.join("index.html")));
    let mut router = Router::new()
        .route("/api/health", get(api_health))
        .route("/api/stations", get(api_stations))
        .route("/api/route", get(api_route))
        .route("/api/trip", get(api_trip))
        .route("/api/bottlenecks", get(api_bottlenecks))
        .route("/api/rt/refresh", post(api_rt_refresh))
        .route("/api/rt/overlay_snapshot", get(api_rt_overlay_snapshot))
        .with_state(Arc::clone(&state));
    if mount_admin {
        router = router.merge(build_admin_router(state));
    }
    router.fallback_service(serve_web).layer(cors)
}

fn resolve_startup_date(feeds: &StaticFeeds, offline_replay_mode: bool) -> NaiveDate {
    if let Some(ds) = std::env::var("OFFLINE_REPLAY_DATE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        return NaiveDate::parse_from_str(&ds, "%Y-%m-%d")
            .unwrap_or_else(|e| panic!("Invalid OFFLINE_REPLAY_DATE '{ds}' (expected YYYY-MM-DD): {e}"));
    }
    let today = berlin_today();
    if offline_replay_mode && feeds.validate_date(today).is_err() {
        feeds.min_date.unwrap_or(today)
    } else {
        today
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt().init();

    let offline_replay_mode = parse_env_bool("OFFLINE_REPLAY_MODE");
    let (model_path, raw_dir, web_dir) = resolve_project_paths();
    let rt_cache_dir = resolve_rt_cache_dir(&raw_dir);
    let rtrp_path = resolve_rtrp_snapshot_path(&raw_dir);
    let host: std::net::IpAddr = std::env::var("HOST")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED));
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);

    info!("Loading delay model from {}...", model_path.display());
    let model = Arc::new(DelayModel::load(&model_path).expect("load delay_model.json"));
    info!("Loading static GTFS feeds from {}...", raw_dir.display());
    let feeds_raw = StaticFeeds::load_from_dir(&raw_dir).expect("load static GTFS");

    let default_date = resolve_startup_date(&feeds_raw, offline_replay_mode);
    info!(
        "Building initial DayTimetable for {} (offline_replay_mode={})...",
        default_date, offline_replay_mode
    );
    let init_tt = Arc::new(
        build_day_timetable(&feeds_raw, &model, default_date).expect("build initial DayTimetable"),
    );
    let feeds = Arc::new(ArcSwap::from_pointee(feeds_raw));
    info!(
        "Ready: {} stations, {} trips, {} connections",
        init_tt.stations.len(),
        init_tt.trips.len(),
        init_tt.connections.len()
    );

    let rt_pb_path = {
        let preferred = rt_cache_dir.join("realtime-free.pb");
        if preferred.exists() || offline_replay_mode {
            preferred
        } else {
            raw_dir.join("realtime-free.pb")
        }
    };
    let mut init_live = if rt_pb_path.exists() {
        LiveOverlay::load_from_file(&rt_pb_path, &init_tt).unwrap_or_default()
    } else {
        LiveOverlay::default()
    };
    info!(
        "Loaded cached GTFS-RT from {}: {} entities, {} matched trips ({} delayed)",
        rt_pb_path.display(),
        init_live.total_entities,
        init_live.matched_trips,
        init_live.delayed_trips
    );

    let tt_cache = TimetableCache::with_initial(MAX_CACHED_TIMETABLES, default_date, init_tt);

    let mut client_builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(15));
    if let Ok(ca_path) = std::env::var("SSL_CERT_FILE") {
        if let Ok(pem) = std::fs::read(&ca_path) {
            if let Ok(cert) = reqwest::Certificate::from_pem(&pem) {
                client_builder = client_builder.add_root_certificate(cert);
            }
        }
    }
    let http_client = client_builder.build().expect("http client");

    let rtrp_env_set = std::env::var("RTRP_SNAPSHOT_PATH")
        .ok()
        .is_some_and(|s| !s.trim().is_empty());
    let rtrp = if offline_replay_mode && !rtrp_env_set {
        Arc::new(ArcSwap::from_pointee(None))
    } else {
        load_initial_rtrp(&rtrp_path)
    };

    let replay_clock = if offline_replay_mode {
        let init_now_ts = init_live
            .feed_timestamp
            .map(|t| t as i64)
            .unwrap_or_else(|| berlin_noon_ts(default_date));
        init_live.reference_now_ts = Some(init_now_ts);
        RwLock::new(Some((default_date, init_now_ts)))
    } else {
        RwLock::new(None)
    };

    let admin_token = std::env::var("ADMIN_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let admin_bind: Option<SocketAddr> = std::env::var("ADMIN_BIND")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap_or_else(|e| panic!("Invalid ADMIN_BIND '{s}': {e}")));

    let max_concurrent_routes: usize = std::env::var("MAX_CONCURRENT_ROUTES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAX_CONCURRENT_ROUTES)
        .max(1);

    let mut gtfs_rt_url = GTFS_RT_URL.to_string();
    let rt_sync = RtSyncState::from_env(&mut gtfs_rt_url);
    let gtfs_rt_poll_secs: u64 = std::env::var("GTFS_RT_POLL_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_GTFS_RT_POLL_SECS)
        .max(MIN_GTFS_RT_POLL_SECS);

    let state = Arc::new(AppState {
        model,
        feeds,
        raw_dir,
        rt_cache_dir,
        gtfs_rt_url,
        rt_cooldown: Duration::from_secs(RT_REFRESH_COOLDOWN_SECS),
        timetables: RwLock::new(tt_cache),
        timetable_build_locks: Mutex::new(HashMap::new()),
        route_semaphore: Arc::new(tokio::sync::Semaphore::new(max_concurrent_routes)),
        live: RwLock::new(init_live),
        rtrp,
        rtrp_path,
        rt_refresh_gate: Mutex::new(None),
        feed_reload_gate: Mutex::new(()),
        admin_token,
        http_client,
        offline_replay_mode,
        replay_clock,
        rt_sync,
    });

    if !offline_replay_mode {
        // Background GTFS-RT refresh loop (default 25s, configurable via GTFS_RT_POLL_SECS)
        let bg_state = Arc::clone(&state);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(gtfs_rt_poll_secs));
            loop {
                interval.tick().await;
                match bg_state.refresh_gtfs_rt().await {
                    Ok(ov) => info!(
                        "GTFS-RT refreshed: {} entities, {} matched, {} delayed (src={})",
                        ov.total_entities, ov.matched_trips, ov.delayed_trips, ov.last_refresh_source
                    ),
                    Err(e) => warn!("GTFS-RT background refresh skipped: {}", e),
                }
            }
        });
    } else {
        info!("OFFLINE_REPLAY_MODE=1 active: GTFS-RT refresh loop disabled");
    }

    let allowed_origins = std::env::var("ALLOWED_ORIGINS").ok();
    let cors = build_cors_layer(allowed_origins.as_deref());
    let mount_admin_on_public = admin_bind.is_none();
    let app = build_app_with_admin(Arc::clone(&state), web_dir, cors, mount_admin_on_public);

    if let Some(a_addr) = admin_bind {
        if !a_addr.ip().is_loopback() {
            warn!(
                "ADMIN_BIND={} is NOT loopback; admin routes will be reachable over the network!",
                a_addr
            );
        }
        let admin_app = build_admin_router(Arc::clone(&state));
        let admin_listener = tokio::net::TcpListener::bind(a_addr).await.expect("bind admin");
        info!("Admin listener bound on http://{} (isolated from public PORT)", a_addr);
        tokio::spawn(async move {
            axum::serve(
                admin_listener,
                admin_app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            .expect("admin serve");
        });
    }

    let addr = SocketAddr::new(host, port);
    info!(
        "Listening on http://{} (admin_on_public={}, admin_token_set={}, max_concurrent_routes={})",
        addr,
        mount_admin_on_public,
        state.admin_token.is_some(),
        max_concurrent_routes
    );
    let listener = tokio::net::TcpListener::bind(addr).await.expect("bind");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await
    .expect("serve");
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;
    use resilient_transit_router::realtime::{
        FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor,
        TripUpdate,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn resp_json(resp: reqwest::Response) -> serde_json::Value {
        let bytes = resp.bytes().await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn empty_timetable(date: NaiveDate) -> Arc<DayTimetable> {
        Arc::new(DayTimetable {
            date_str: date.format("%Y-%m-%d").to_string(),
            is_weekend: false,
            stations: Vec::new(),
            hubs: Vec::new(),
            footpaths: Vec::new(),
            gtfs_id_to_station: HashMap::new(),
            trips: Vec::new(),
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        })
    }

    fn build_test_state(rt_cache_dir: PathBuf, gtfs_rt_url: String) -> Arc<AppState> {
        let (model_path, raw_dir, _) = resolve_project_paths();
        let model = Arc::new(DelayModel::load(&model_path).expect("load model"));
        let feeds = Arc::new(StaticFeeds::load_from_dir(&raw_dir).expect("load feeds"));
        let today = berlin_today();
        let init_tt = Arc::new(build_day_timetable(&feeds, &model, today).expect("init_tt"));
        let init_live = LiveOverlay::load_from_file(&raw_dir.join("realtime-free.pb"), &init_tt)
            .unwrap_or_default();
        let tt_cache = TimetableCache::with_initial(MAX_CACHED_TIMETABLES, today, init_tt);
        let http_client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let rtrp_path = raw_dir.parent().unwrap_or(&raw_dir).join("live/live_snapshot.rtrp");
        Arc::new(AppState {
            model,
            feeds: Arc::new(ArcSwap::from(feeds)),
            raw_dir,
            rt_cache_dir,
            gtfs_rt_url,
            rt_cooldown: Duration::from_secs(RT_REFRESH_COOLDOWN_SECS),
            timetables: RwLock::new(tt_cache),
            timetable_build_locks: Mutex::new(HashMap::new()),
            route_semaphore: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_CONCURRENT_ROUTES)),
            live: RwLock::new(init_live),
            rtrp: Arc::new(ArcSwap::from_pointee(None)),
            rtrp_path,
            rt_refresh_gate: Mutex::new(None),
            feed_reload_gate: Mutex::new(()),
            admin_token: None,
            http_client,
            offline_replay_mode: false,
            replay_clock: RwLock::new(None),
            rt_sync: RtSyncState::default(),
        })
    }

    #[test]
    fn test_berlin_local_to_utc_ts_cet_and_cest() {
        let winter = NaiveDate::from_ymd_opt(2026, 12, 21).unwrap();
        let (winter_ts, winter_off) = berlin_local_to_utc_ts(winter, 8 * 60);
        assert_eq!(winter_off, 60);
        assert_eq!(
            winter_ts,
            winter.and_hms_opt(7, 0, 0).unwrap().and_utc().timestamp()
        );

        let summer = NaiveDate::from_ymd_opt(2026, 6, 21).unwrap();
        let (summer_ts, summer_off) = berlin_local_to_utc_ts(summer, 8 * 60);
        assert_eq!(summer_off, 120);
        assert_eq!(
            summer_ts,
            summer.and_hms_opt(6, 0, 0).unwrap().and_utc().timestamp()
        );
    }

    #[test]
    fn test_timetable_cache_lru_eviction_and_pins_today() {
        let today = berlin_today();
        let d1 = today + chrono::Duration::days(1);
        let d2 = today + chrono::Duration::days(2);
        let d3 = today + chrono::Duration::days(3);
        let d4 = today + chrono::Duration::days(4);

        let mut cache = TimetableCache::with_initial(3, today, empty_timetable(today));
        cache.insert_with_pinned(d1, empty_timetable(d1), today);
        cache.insert_with_pinned(d2, empty_timetable(d2), today);
        assert_eq!(cache.len(), 3);

        // Touch d1 so d2 becomes the oldest non-today entry (today is older, but pinned!)
        assert!(cache.get_and_touch(&d1).is_some());

        // Inserting d3 must evict d2, retaining today, d1, d3
        cache.insert_with_pinned(d3, empty_timetable(d3), today);
        assert_eq!(cache.len(), 3);
        assert!(cache.contains(&today), "today must remain pinned");
        assert!(cache.contains(&d1), "recently used d1 must remain");
        assert!(cache.contains(&d3), "newly inserted d3 must remain");
        assert!(!cache.contains(&d2), "least recently used d2 must be evicted");

        // Next day rollover: if pinned_today moves to d4, old `today` becomes evictable
        cache.insert_with_pinned(d4, empty_timetable(d4), d4);
        assert_eq!(cache.len(), 3);
        assert!(!cache.contains(&today), "previous day can be evicted once midnight rolls over");
        assert!(cache.contains(&d4), "new today must be retained");
    }

    #[tokio::test]
    async fn test_app_state_timetable_cap_and_out_of_bounds_http_400() {
        let (_, raw_dir, web_dir) = resolve_project_paths();
        let state = build_test_state(raw_dir, GTFS_RT_URL.to_string());
        let today = berlin_today();

        // Out-of-bounds date returns HTTP 400 and is NOT cached
        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let bad_early = client
            .get(format!(
                "http://{}/api/route?from=Schifferstadt&to=Bondorf%20(b%20Herrenberg)&date=2020-01-01",
                addr
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_early.status(), reqwest::StatusCode::BAD_REQUEST);

        let bad_late = client
            .get(format!(
                "http://{}/api/trip?trip_id=rv:hkrb&date=2035-01-01",
                addr
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_late.status(), reqwest::StatusCode::BAD_REQUEST);
        assert_eq!(
            state.timetables.read().await.len(),
            1,
            "Out-of-bounds 400 requests must not add entries to timetables cache"
        );

        // Load 3 additional valid dates inside GTFS bounds -> cache remains capped at 3 and keeps berlin_today()
        let feeds_snap = state.feeds.load_full();
        let min_d = feeds_snap.min_date.unwrap();
        let mut loaded_dates = Vec::new();
        for offset in 0..10 {
            let candidate = min_d + chrono::Duration::days(offset);
            if candidate != today && feeds_snap.validate_date(candidate).is_ok() {
                state.get_or_build_timetable(candidate).await.expect("valid date");
                loaded_dates.push(candidate);
                if loaded_dates.len() == 3 {
                    break;
                }
            }
        }
        assert_eq!(loaded_dates.len(), 3);
        let guard = state.timetables.read().await;
        assert_eq!(guard.len(), MAX_CACHED_TIMETABLES);
        assert!(guard.contains(&today), "berlin_today() must never be evicted");
        assert!(!guard.contains(&loaded_dates[0]), "oldest non-today date must be evicted");
        assert!(guard.contains(&loaded_dates[2]));

        server.abort();
    }

    #[tokio::test]
    async fn test_stateless_sim_isolation_route_and_trip_and_no_inject() {
        let (_, raw_dir, web_dir) = resolve_project_paths();
        let state = build_test_state(raw_dir, GTFS_RT_URL.to_string());
        let today = berlin_today();
        let today_str = today.format("%Y-%m-%d").to_string();

        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // /api/rt/inject must no longer exist as a mutating API route (fallback serves index.html or 405, never mutates state.live)
        let inject_res = client
            .post(format!("http://{}/api/rt/inject", addr))
            .header("content-type", "application/json")
            .body(r#"{"trip_id":"rv:hkrb","delay_min":25,"canceled":false}"#)
            .send()
            .await
            .unwrap();
        assert!(
            inject_res.status() == reqwest::StatusCode::NOT_FOUND
                || inject_res.status() == reqwest::StatusCode::METHOD_NOT_ALLOWED,
            "unexpected POST /api/rt/inject status: {}",
            inject_res.status()
        );
        let del_inject_res = client
            .delete(format!("http://{}/api/rt/inject", addr))
            .send()
            .await
            .unwrap();
        assert!(
            del_inject_res.status() == reqwest::StatusCode::NOT_FOUND
                || del_inject_res.status() == reqwest::StatusCode::METHOD_NOT_ALLOWED,
            "unexpected DELETE /api/rt/inject status: {}",
            del_inject_res.status()
        );

        // First fetch clean baseline route to discover an actual trip_id and leg count
        let base_url = format!(
            "http://{}/api/route?from=Schifferstadt&to=Bondorf%20(b%20Herrenberg)&date={}&min_dep=08:00&max_dep=12:00",
            addr, today_str
        );
        let base_json = resp_json(client.get(&base_url).send().await.unwrap()).await;
        assert_eq!(base_json["live"]["simulated_trip_ids"].as_array().unwrap().len(), 0);
        let first_itin = base_json["itineraries"].as_array().unwrap().first().unwrap().clone();
        let target_itin_id = first_itin["id"].as_str().unwrap().to_string();
        let target_trip_id = first_itin["legs"][0]["trip_id"].as_str().unwrap().to_string();
        let base_exp_arr = first_itin["metrics"]["expected_arr_min"].as_f64().unwrap();

        // Run simulated request (+15m delay) concurrently with clean request B
        let sim_url = format!("{}&sim={}:15", base_url, target_trip_id);
        let (res_a, res_b) = tokio::join!(
            client.get(&sim_url).send(),
            client.get(&base_url).send(),
        );
        let json_a = resp_json(res_a.unwrap()).await;
        let json_b = resp_json(res_b.unwrap()).await;

        assert_eq!(
            json_a["live"]["simulated_trip_ids"],
            serde_json::json!([target_trip_id]),
            "Request A must report active sim"
        );
        assert_eq!(
            json_b["live"]["simulated_trip_ids"].as_array().unwrap().len(),
            0,
            "Concurrent clean Request B must have zero simulated trips"
        );

        let itin_b = json_b["itineraries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["id"].as_str() == Some(&target_itin_id))
            .unwrap();
        assert!(
            (itin_b["metrics"]["expected_arr_min"].as_f64().unwrap() - base_exp_arr).abs() < 1e-6,
            "Clean Request B must match baseline metrics"
        );
        if let Some(itin_a) = json_a["itineraries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["id"].as_str() == Some(&target_itin_id))
        {
            assert_eq!(itin_a["legs"][0]["live_delay_min"].as_i64(), Some(15));
            assert!(
                itin_a["metrics"]["expected_arr_min"].as_f64().unwrap() > base_exp_arr + 2.0,
                "Simulated +15m must shift expected arrival"
            );
        } else {
            // Replanned/pruned out because +15m made it dominated by a later departure
            assert_ne!(json_a["itineraries"], json_b["itineraries"]);
        }

        // Also test /api/trip with +15m delay vs clean (never pruned)
        let trip_delay_res = resp_json(
            client
                .get(format!("http://{}/api/trip?trip_id={}&date={}&sim={}:15", addr, target_trip_id, today_str, target_trip_id))
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(trip_delay_res["stops"][0]["live_delay_min"].as_i64(), Some(15));
        assert_eq!(trip_delay_res["live_canceled"].as_bool(), Some(false));

        // Test cancellation isolation on /api/route & /api/trip
        let cancel_url = format!("{}&sim={}:cancel", base_url, target_trip_id);
        let json_cancel = resp_json(client.get(&cancel_url).send().await.unwrap()).await;
        assert!(
            json_cancel["itineraries"]
                .as_array()
                .unwrap()
                .iter()
                .all(|x| x["legs"][0]["trip_id"].as_str() != Some(&target_trip_id)),
            "Canceled trip must be replanned out of Request A"
        );

        let trip_sim_res = resp_json(
            client
                .get(format!("http://{}/api/trip?trip_id={}&date={}&sim={}:cancel", addr, target_trip_id, today_str, target_trip_id))
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(trip_sim_res["live_canceled"].as_bool(), Some(true));

        let trip_clean_res = resp_json(
            client
                .get(format!("http://{}/api/trip?trip_id={}&date={}", addr, target_trip_id, today_str))
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(trip_clean_res["live_canceled"].as_bool(), Some(false));

        // Test comma-separated multi-override sim (first leg +15m, second trip canceled if multi-leg)
        if first_itin["legs"].as_array().unwrap().len() >= 2 {
            let leg1_trip = first_itin["legs"][1]["trip_id"].as_str().unwrap().to_string();
            let multi_url = format!("{}&sim={}:15,{}:cancel", base_url, target_trip_id, leg1_trip);
            let multi_res = resp_json(client.get(&multi_url).send().await.unwrap()).await;
            let sims = multi_res["live"]["simulated_trip_ids"].as_array().unwrap();
            assert_eq!(sims.len(), 2);
            assert!(sims.iter().any(|v| v.as_str() == Some(&target_trip_id)));
            assert!(sims.iter().any(|v| v.as_str() == Some(&leg1_trip)));
        }

        // Shared state.live must remain completely untouched
        let shared_live = state.live.read().await;
        assert!(shared_live.simulated_trip_ids.is_empty());
        assert!(shared_live.by_trip_idx.values().all(|v| !v.is_simulated));

        // Malformed sim parameter must return HTTP 400
        let bad_sim = client
            .get(format!("{}&sim=invalid_no_colon", base_url))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_sim.status(), reqwest::StatusCode::BAD_REQUEST);

        server.abort();
    }

    #[tokio::test]
    async fn test_refresh_gtfs_rt_15s_cooldown_and_failsafe_disk_cache() {
        let (_, raw_dir, web_dir) = resolve_project_paths();
        let today = berlin_today();

        // Build valid GTFS-RT protobuf bytes matching a real trip from today's timetable
        let model = DelayModel::load(&resolve_project_paths().0).unwrap();
        let feeds = StaticFeeds::load_from_dir(&raw_dir).unwrap();
        let tt = build_day_timetable(&feeds, &model, today).unwrap();
        let sample_trip = tt.trips.iter().find(|t| t.service_day_offset == 0).unwrap();
        let sample_stop_id = tt.stations[sample_trip.stop_indices[0] as usize].gtfs_id.clone();

        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".to_string(),
                incrementality: None,
                timestamp: Some(chrono::Utc::now().timestamp() as u64),
            },
            entity: vec![FeedEntity {
                id: "mock-1".to_string(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some(sample_trip.raw_trip_id.clone()),
                        start_time: None,
                        start_date: None,
                        schedule_relationship: None,
                        route_id: None,
                    },
                    stop_time_update: vec![StopTimeUpdate {
                        stop_sequence: Some(1),
                        arrival: Some(StopTimeEvent { delay: Some(600), time: None, uncertainty: None }),
                        departure: Some(StopTimeEvent { delay: Some(600), time: None, uncertainty: None }),
                        stop_id: Some(sample_stop_id),
                        schedule_relationship: None,
                    }],
                    timestamp: None,
                    delay: None,
                }),
            }],
        };
        let pb_bytes = feed.encode_to_vec();

        // Start a mock HTTP server counting upstream requests
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = mock_listener.accept().await else {
                    break;
                };
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let body = pb_bytes.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(&body).await;
                });
            }
        });

        // Point rt_cache_dir under an existing regular file so disk caching fails deterministically (simulating read-only FS)
        let blocker_file = std::env::temp_dir().join(format!("rtr_readonly_blocker_{}", std::process::id()));
        std::fs::write(&blocker_file, b"not a directory").unwrap();
        let unwritable_cache_dir = blocker_file.join("subdir");

        let state = build_test_state(unwritable_cache_dir, format!("http://{}/realtime-free.pb", mock_addr));
        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let api_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let api_addr = api_listener.local_addr().unwrap();
        let api_srv = tokio::spawn(async move {
            axum::serve(api_listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for i in 0..3 {
            let res = client
                .post(format!("http://{}/api/rt/refresh", api_addr))
                .send()
                .await
                .unwrap();
            assert_eq!(
                res.status(),
                reqwest::StatusCode::OK,
                "call {i} should succeed even when disk cache write fails"
            );
            let ov = resp_json(res).await;
            assert_eq!(ov["total_entities"].as_u64(), Some(1));
        }

        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "15s cooldown must allow only 1 upstream GTFS-RT fetch across 3 rapid calls"
        );

        api_srv.abort();
        mock_srv.abort();
        let _ = std::fs::remove_file(&blocker_file);
    }

    #[tokio::test]
    async fn test_cors_allowed_origins_configuration() {
        let (_, raw_dir, web_dir) = resolve_project_paths();
        let state = build_test_state(raw_dir.clone(), GTFS_RT_URL.to_string());
        let cors = build_cors_layer(Some("https://allowed.example, https://second.example"));
        let app = build_app(state, web_dir.clone(), cors);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let ok_res = client
            .get(format!("http://{}/api/bottlenecks?limit=1", addr))
            .header("origin", "https://allowed.example")
            .send()
            .await
            .unwrap();
        assert_eq!(
            ok_res.headers().get("access-control-allow-origin").and_then(|v| v.to_str().ok()),
            Some("https://allowed.example")
        );

        let blocked_res = client
            .get(format!("http://{}/api/bottlenecks?limit=1", addr))
            .header("origin", "https://evil.example")
            .send()
            .await
            .unwrap();
        assert!(
            blocked_res.headers().get("access-control-allow-origin").is_none(),
            "Disallowed origin must not receive Access-Control-Allow-Origin"
        );

        srv.abort();

        // Default / wildcard ("*") must allow any origin permissively
        for cfg in [None, Some("*")] {
            let state_p = build_test_state(raw_dir.clone(), GTFS_RT_URL.to_string());
            let app_p = build_app(state_p, web_dir.clone(), build_cors_layer(cfg));
            let l_p = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let a_p = l_p.local_addr().unwrap();
            let s_p = tokio::spawn(async move {
                axum::serve(l_p, app_p.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
            });
            let res_p = client
                .get(format!("http://{}/api/bottlenecks?limit=1", a_p))
                .header("origin", "https://any-dev-origin.example")
                .send()
                .await
                .unwrap();
            assert_eq!(
                res_p.headers().get("access-control-allow-origin").and_then(|v| v.to_str().ok()),
                Some("*")
            );
            s_p.abort();
        }
    }

    #[tokio::test]
    async fn test_empty_service_date_returns_http_400_and_not_cached() {
        use std::io::Write;

        let make_zip = |cal_txt: &str| -> Vec<u8> {
            let mut buf = std::io::Cursor::new(Vec::new());
            {
                let mut zw = zip::ZipWriter::new(&mut buf);
                let opts = zip::write::SimpleFileOptions::default();
                let files = [
                    ("stops.txt", "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\nS1,Alpha,50.0,8.0,1,\nS2,Beta,50.1,8.1,1,\n"),
                    ("routes.txt", "route_id,route_short_name,route_type\nR1,RE 1,100\n"),
                    ("calendar.txt", cal_txt),
                    ("calendar_dates.txt", "service_id,exception_type,date\n"),
                    ("trips.txt", "route_id,service_id,trip_id\nR1,SVC1,T1\n"),
                    ("stop_times.txt", "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,08:00:00,08:00:00,S1,1\nT1,08:30:00,08:30:00,S2,2\n"),
                ];
                for (name, content) in files {
                    zw.start_file(name, opts).unwrap();
                    zw.write_all(content.as_bytes()).unwrap();
                }
                zw.finish().unwrap();
            }
            buf.into_inner()
        };

        // Service runs ONLY Sundays inside 2026-12-14..2026-12-20; Wednesday 2026-12-16 has 0 trips!
        let fv_bytes = make_zip("service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nSVC1,0,0,0,0,0,0,1,20261214,20261220\n");
        let rv_bytes = make_zip("service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n");
        let feeds = Arc::new(StaticFeeds::from_bytes(fv_bytes, rv_bytes).expect("synthetic feeds"));
        let (model_path, raw_dir, web_dir) = resolve_project_paths();
        let model = Arc::new(DelayModel::load(&model_path).expect("load model"));

        let sun = NaiveDate::from_ymd_opt(2026, 12, 20).unwrap();
        let init_tt = Arc::new(build_day_timetable(&feeds, &model, sun).expect("sunday tt"));
        assert!(!init_tt.trips.is_empty());

        let state = Arc::new(AppState {
            model,
            feeds: Arc::new(ArcSwap::from(feeds)),
            raw_dir: raw_dir.clone(),
            rt_cache_dir: raw_dir.clone(),
            gtfs_rt_url: GTFS_RT_URL.to_string(),
            rt_cooldown: Duration::from_secs(RT_REFRESH_COOLDOWN_SECS),
            timetables: RwLock::new(TimetableCache::with_initial(MAX_CACHED_TIMETABLES, sun, init_tt)),
            timetable_build_locks: Mutex::new(HashMap::new()),
            route_semaphore: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_CONCURRENT_ROUTES)),
            live: RwLock::new(LiveOverlay::default()),
            rtrp: Arc::new(ArcSwap::from_pointee(None)),
            rtrp_path: raw_dir.join("missing.rtrp"),
            rt_refresh_gate: Mutex::new(None),
            feed_reload_gate: Mutex::new(()),
            admin_token: None,
            http_client: reqwest::Client::builder().no_proxy().build().unwrap(),
            offline_replay_mode: false,
            replay_clock: RwLock::new(None),
            rt_sync: RtSyncState::default(),
        });

        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap(); });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let wed_res = client
            .get(format!("http://{}/api/route?from=Alpha&to=Beta&date=2026-12-16", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(wed_res.status(), reqwest::StatusCode::BAD_REQUEST);
        assert!(wed_res.text().await.unwrap().contains("No scheduled service"));
        assert_eq!(
            state.timetables.read().await.len(),
            1,
            "Empty-service date must not be cached"
        );

        srv.abort();
    }

    #[tokio::test]
    async fn test_refresh_gtfs_rt_cooldown_expiry_and_writable_cache() {
        let (model_path, raw_dir, _) = resolve_project_paths();
        let today = berlin_today();
        let model = Arc::new(DelayModel::load(&model_path).unwrap());
        let feeds = Arc::new(StaticFeeds::load_from_dir(&raw_dir).unwrap());
        let tt = Arc::new(build_day_timetable(&feeds, &model, today).unwrap());

        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".to_string(),
                incrementality: None,
                timestamp: Some(chrono::Utc::now().timestamp() as u64),
            },
            entity: vec![],
        };
        let pb_bytes = feed.encode_to_vec();

        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = mock_listener.accept().await else { break; };
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let body = pb_bytes.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(&body).await;
                });
            }
        });

        let custom_cache_dir = std::env::temp_dir().join(format!("rtr_cache_ok_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&custom_cache_dir);

        let state = Arc::new(AppState {
            model,
            feeds: Arc::new(ArcSwap::from(feeds)),
            raw_dir: raw_dir.clone(),
            rt_cache_dir: custom_cache_dir.clone(),
            gtfs_rt_url: format!("http://{}/realtime-free.pb", mock_addr),
            rt_cooldown: Duration::from_millis(80),
            timetables: RwLock::new(TimetableCache::with_initial(MAX_CACHED_TIMETABLES, today, tt)),
            timetable_build_locks: Mutex::new(HashMap::new()),
            route_semaphore: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_CONCURRENT_ROUTES)),
            live: RwLock::new(LiveOverlay::default()),
            rtrp: Arc::new(ArcSwap::from_pointee(None)),
            rtrp_path: raw_dir.join("missing.rtrp"),
            rt_refresh_gate: Mutex::new(None),
            feed_reload_gate: Mutex::new(()),
            admin_token: None,
            http_client: reqwest::Client::builder().no_proxy().build().unwrap(),
            offline_replay_mode: false,
            replay_clock: RwLock::new(None),
            rt_sync: RtSyncState::default(),
        });

        // 1st call fetches & writes realtime-free.pb to custom_cache_dir
        state.refresh_gtfs_rt().await.unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert!(custom_cache_dir.join("realtime-free.pb").exists());

        // 2nd immediate call hits cooldown -> still 1 upstream fetch
        state.refresh_gtfs_rt().await.unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // After cooldown expires, 3rd call fetches fresh from upstream -> 2 upstream fetches
        tokio::time::sleep(Duration::from_millis(100)).await;
        state.refresh_gtfs_rt().await.unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        mock_srv.abort();
        let _ = std::fs::remove_dir_all(&custom_cache_dir);
    }

    #[tokio::test]
    async fn test_rtrp_reload_snapshot_atomic_and_crc_validation() {
        use resilient_transit_router::rtrp::{
            quantize_pmf_q16, RtrpEventRecord, FLAG_ARRIVAL, RTRP_D_OBS_MISSING, RTRP_NUM_BINS,
            RTRP_RANK_R,
        };

        let (_, raw_dir, web_dir) = resolve_project_paths();
        let mut state_mut = Arc::try_unwrap(build_test_state(raw_dir, GTFS_RT_URL.to_string()))
            .ok()
            .expect("unique state");
        let tmp_rtrp = std::env::temp_dir().join(format!("rtrp_reload_test_{}.rtrp", std::process::id()));
        let _ = std::fs::remove_file(&tmp_rtrp);
        state_mut.rtrp_path = tmp_rtrp.clone();
        // Verify load_initial_rtrp succeeds cleanly when file is missing
        state_mut.rtrp = load_initial_rtrp(&tmp_rtrp);
        assert!(state_mut.rtrp.load().is_none());

        let state = Arc::new(state_mut);
        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // 1. Missing file returns 404 JSON error
        let r_missing = client
            .post(format!("http://{}/api/rt/reload_snapshot", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(r_missing.status(), reqwest::StatusCode::NOT_FOUND);
        let j_missing = resp_json(r_missing).await;
        assert!(j_missing["error"].as_str().unwrap().contains("not found"));

        // 2. Write valid RTRP snapshot and reload -> 200 OK + metadata
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[0] = 1.0;
        let ev = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.02,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let valid_bytes = RtrpSnapshot::encode(1_797_341_234, 1_797_355_634, &[("fv:TEST1", &[ev])]).unwrap();
        std::fs::write(&tmp_rtrp, &valid_bytes).unwrap();

        let r_ok = client
            .post(format!("http://{}/api/rt/reload_snapshot", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(r_ok.status(), reqwest::StatusCode::OK);
        let j_ok = resp_json(r_ok).await;
        assert_eq!(j_ok["n_trips"].as_u64(), Some(1));
        assert_eq!(j_ok["n_events"].as_u64(), Some(1));
        assert_eq!(j_ok["snapshot_ts"].as_i64(), Some(1_797_341_234));
        assert!(state.rtrp.load().as_ref().as_ref().is_some());

        // 3. Corrupt file -> 400 JSON error and previously loaded snapshot stays intact!
        let mut bad_bytes = valid_bytes.clone();
        bad_bytes[205] ^= 0xFF;
        std::fs::write(&tmp_rtrp, &bad_bytes).unwrap();

        let r_bad = client
            .post(format!("http://{}/api/rt/reload_snapshot", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(r_bad.status(), reqwest::StatusCode::BAD_REQUEST);
        let j_bad = resp_json(r_bad).await;
        assert!(j_bad["error"].as_str().unwrap().contains("CRC32"));
        assert_eq!(
            state.rtrp.load().as_ref().as_ref().map(|s| s.snapshot_ts),
            Some(1_797_341_234)
        );

        srv.abort();
        let _ = std::fs::remove_file(&tmp_rtrp);
    }

    #[tokio::test]
    async fn test_api_route_canceled_and_partial_skipped_and_api_trip_partial_skip() {
        let (_, raw_dir, web_dir) = resolve_project_paths();
        let today = berlin_today();
        let today_str = today.format("%Y-%m-%d").to_string();
        let state = build_test_state(raw_dir, GTFS_RT_URL.to_string());

        // Find real direct or multi-leg connections for a corridor so we can test both
        // trip-level CANCELED and stop-level partial SKIPPED on /api/route and /api/trip.
        let tt = state.get_or_build_timetable(today).await.unwrap();
        let (orig_nodes, _) = resolve_query_nodes(&tt, "Schifferstadt").unwrap();
        let (dest_nodes, _) = resolve_query_nodes(&tt, "Bondorf (b Herrenberg)").unwrap();
        let base_res = query_resilient_routes(
            &tt,
            &state.model,
            &LiveOverlay::default(),
            &QueryParams {
                origin_idx: orig_nodes[0],
                dest_idx: dest_nodes[0],
                origin_nodes: orig_nodes,
                dest_nodes,
                origin_label: Some("Schifferstadt".into()),
                dest_label: Some("Bondorf (b Herrenberg)".into()),
                max_transfers: 4,
                mode: TicketMode::Flex,
                deadline_min: None,
                risk_profile: RiskProfile::Balanced,
                theta: 0.025,
                miss_penalty_min: 10.0,
                walk_offset_min: 0,
                walk_pace: WalkPace::Normal,
                hub_walks: HashMap::new(),
                min_dep_min: 480,
                max_dep_min: 720,
            },
        );
        assert!(base_res.itineraries.len() >= 2, "need >= 2 baseline itineraries");
        let it_cancel_target = &base_res.itineraries[0];
        let it_skip_target = base_res
            .itineraries
            .iter()
            .find(|x| x.legs[0].raw_trip_id != it_cancel_target.legs[0].raw_trip_id)
            .expect("second distinct trip");

        let cancel_raw = it_cancel_target.legs[0].raw_trip_id.clone();
        let skip_raw = it_skip_target.legs[0].raw_trip_id.clone();
        let skip_from_id = it_skip_target.legs[0].from_id.clone();
        let skip_to_id = it_skip_target.legs[0].to_id.clone();

        // Also find a trip with >= 3 stops for /api/trip partial-skip (middle stop skipped, endpoints active)
        let multi_stop_trip = tt
            .trips
            .iter()
            .find(|t| t.service_day_offset == 0 && t.stop_indices.len() >= 4)
            .expect("multi-stop trip");
        let mid_stop_gtfs_id = tt.stations[multi_stop_trip.stop_indices[1] as usize].gtfs_id.clone();
        let ms_board_id = tt.stations[multi_stop_trip.stop_indices[0] as usize].gtfs_id.clone();
        let ms_alight_id = tt.stations[*multi_stop_trip.stop_indices.last().unwrap() as usize].gtfs_id.clone();

        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: None,
                timestamp: Some(chrono::Utc::now().timestamp() as u64),
            },
            entity: vec![
                FeedEntity {
                    id: "c1".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some(cancel_raw.clone()),
                            start_time: None,
                            start_date: None,
                            schedule_relationship: Some(3), // CANCELED
                            route_id: None,
                        },
                        stop_time_update: vec![],
                        timestamp: None,
                        delay: None,
                    }),
                },
                FeedEntity {
                    id: "s1".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some(skip_raw.clone()),
                            start_time: None,
                            start_date: None,
                            schedule_relationship: None,
                            route_id: None,
                        },
                        stop_time_update: vec![StopTimeUpdate {
                            stop_sequence: None,
                            arrival: None,
                            departure: None,
                            stop_id: Some(skip_to_id.clone()),
                            schedule_relationship: Some(1), // SKIPPED
                        }],
                        timestamp: None,
                        delay: None,
                    }),
                },
                FeedEntity {
                    id: "m1".into(),
                    is_deleted: None,
                    trip_update: Some(TripUpdate {
                        trip: TripDescriptor {
                            trip_id: Some(multi_stop_trip.raw_trip_id.clone()),
                            start_time: None,
                            start_date: None,
                            schedule_relationship: None,
                            route_id: None,
                        },
                        stop_time_update: vec![StopTimeUpdate {
                            stop_sequence: None,
                            arrival: None,
                            departure: None,
                            stop_id: Some(mid_stop_gtfs_id),
                            schedule_relationship: Some(1), // intermediate stop SKIPPED
                        }],
                        timestamp: None,
                        delay: None,
                    }),
                },
            ],
        };
        let ov = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt, "test").unwrap();
        {
            let mut guard = state.live.write().await;
            *guard = ov;
        }

        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        let route_json = resp_json(
            client
                .get(format!(
                    "http://{}/api/route?from=Schifferstadt&to=Bondorf%20(b%20Herrenberg)&date={}&min_dep=08:00&max_dep=12:00",
                    addr, today_str
                ))
                .send()
                .await
                .unwrap(),
        )
        .await;
        let itins = route_json["itineraries"].as_array().unwrap();
        let can_row = itins
            .iter()
            .find(|it| it["is_canceled"].as_bool() == Some(true) && it["legs"][0]["raw_trip_id"].as_str() == Some(&cancel_raw))
            .expect("trip-level CANCELED row must appear in /api/route");
        assert!(can_row["canceled_reason"].as_str().unwrap().contains("canceled"));

        let skip_row = itins
            .iter()
            .find(|it| it["is_canceled"].as_bool() == Some(true) && it["legs"][0]["raw_trip_id"].as_str() == Some(&skip_raw))
            .expect("stop-level partial SKIPPED row must appear in /api/route");
        assert!(skip_row["canceled_reason"].as_str().unwrap().contains("skips"));

        let canceled_ids: Vec<&str> = itins
            .iter()
            .filter(|it| it["is_canceled"].as_bool() == Some(true))
            .filter_map(|it| it["id"].as_str())
            .collect();
        for key in [
            "best_tradeoff_id",
            "best_reliable_id",
            "best_mean_id",
            "best_cvar90_id",
            "best_p90_id",
        ] {
            if let Some(bid) = route_json[key].as_str() {
                assert!(!canceled_ids.contains(&bid), "{key} must not select a canceled itinerary");
            }
        }
        // Verify canceled trips never appear in non-canceled fallbacks
        for it in itins.iter().filter(|it| it["is_canceled"].as_bool() != Some(true)) {
            for tn in it["transfer_nodes"].as_array().unwrap() {
                for fb in tn["fallbacks"].as_array().unwrap() {
                    let nid = fb["next_trip_id"].as_str().unwrap();
                    assert_ne!(nid, it_cancel_target.legs[0].trip_id);
                }
            }
            for ocf in it["origin_cancel_fallbacks"].as_array().unwrap() {
                let nid = ocf["next_trip_id"].as_str().unwrap();
                assert_ne!(nid, it_cancel_target.legs[0].trip_id);
            }
        }
        // Verify fallback scheduled_final_arr_min is populated
        if let Some(fb) = itins
            .iter()
            .filter(|it| it["is_canceled"].as_bool() != Some(true))
            .flat_map(|it| it["transfer_nodes"].as_array().unwrap())
            .flat_map(|tn| tn["fallbacks"].as_array().unwrap())
            .next()
        {
            assert!(fb["scheduled_final_arr_min"].as_i64().is_some());
        }

        // Verify /api/trip on intermediate SKIPPED stop: whole trip NOT canceled, stop 1 IS live_canceled
        let trip_json = resp_json(
            client
                .get(format!(
                    "http://{}/api/trip?trip_id={}&date={}&from_id={}&to_id={}",
                    addr, multi_stop_trip.internal_id, today_str, ms_board_id, ms_alight_id
                ))
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(trip_json["live_canceled"].as_bool(), Some(false));
        assert_eq!(trip_json["stops"][1]["live_canceled"].as_bool(), Some(true));
        assert_eq!(trip_json["stops"][0]["live_canceled"].as_bool(), Some(false));

        // Verify /api/trip when alighting stop itself is SKIPPED: segment is canceled
        let _ = skip_from_id;
        let trip_skip_end = resp_json(
            client
                .get(format!(
                    "http://{}/api/trip?trip_id={}&date={}&from_id={}&to_id={}",
                    addr, it_skip_target.legs[0].trip_id, today_str, it_skip_target.legs[0].from_id, skip_to_id
                ))
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(trip_skip_end["live_canceled"].as_bool(), Some(true));

        srv.abort();
    }

    #[tokio::test]
    async fn test_api_trip_split_zone_station_id_matching() {
        use std::io::Write;

        let make_zip = |stops_txt: &str, stop_times_txt: &str| -> Vec<u8> {
            let mut buf = std::io::Cursor::new(Vec::new());
            {
                let mut zw = zip::ZipWriter::new(&mut buf);
                let opts = zip::write::SimpleFileOptions::default();
                let files = [
                    ("stops.txt", stops_txt),
                    ("routes.txt", "route_id,route_short_name,route_type\nR1,RE3,109\n"),
                    ("calendar.txt", "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nSVC1,1,1,1,1,1,1,1,20260101,20271231\n"),
                    ("calendar_dates.txt", "service_id,exception_type,date\n"),
                    ("trips.txt", "route_id,service_id,trip_id\nR1,SVC1,T_SPLIT\n"),
                    ("stop_times.txt", stop_times_txt),
                ];
                for (name, content) in files {
                    zw.start_file(name, opts).unwrap();
                    zw.write_all(content.as_bytes()).unwrap();
                }
                zw.finish().unwrap();
            }
            buf.into_inner()
        };

        let stops_txt = concat!(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "S0,Pasewalk,53.505,13.993,1,\n",
            "S1::tief,Berlin Hauptbahnhof (tief),52.525,13.369,1,\n",
            "S2::tief,Berlin Suedkreuz,52.475,13.365,1,\n",
            "S3,Lutherstadt Wittenberg Hbf,51.866,12.660,1,\n",
        );
        let stop_times_txt = concat!(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
            "T_SPLIT,06:00:00,06:00:00,S0,1\n",
            "T_SPLIT,07:32:00,07:32:00,S1::tief,2\n",
            "T_SPLIT,07:40:00,07:40:00,S2::tief,3\n",
            "T_SPLIT,08:30:00,08:30:00,S3,4\n",
        );
        let fv_bytes = make_zip(stops_txt, stop_times_txt);
        let rv_bytes = make_zip(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
        );
        let feeds = Arc::new(StaticFeeds::from_bytes(fv_bytes, rv_bytes).expect("synthetic feeds"));
        let (model_path, raw_dir, web_dir) = resolve_project_paths();
        let model = Arc::new(DelayModel::load(&model_path).expect("load model"));

        let today = berlin_today();
        let today_str = today.format("%Y-%m-%d").to_string();
        let tt = Arc::new(build_day_timetable(&feeds, &model, today).expect("tt"));

        use chrono::TimeZone;
        let feed_ts = chrono_tz::Europe::Berlin
            .from_local_datetime(&today.and_hms_opt(5, 30, 0).unwrap())
            .single()
            .unwrap()
            .timestamp() as u64;
        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: None,
                timestamp: Some(feed_ts),
            },
            entity: vec![FeedEntity {
                id: "e1".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("T_SPLIT".into()),
                        start_time: None,
                        start_date: None,
                        schedule_relationship: None,
                        route_id: None,
                    },
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: None,
                            departure: None,
                            stop_id: Some("S0".into()),
                            schedule_relationship: Some(1), // SKIPPED
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(4),
                            arrival: None,
                            departure: None,
                            stop_id: Some("S3".into()),
                            schedule_relationship: Some(1), // SKIPPED
                        },
                    ],
                    timestamp: None,
                    delay: None,
                }),
            }],
        };
        let ov = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt, "test").unwrap();

        let state = Arc::new(AppState {
            model,
            feeds: Arc::new(ArcSwap::from(feeds)),
            raw_dir: raw_dir.clone(),
            rt_cache_dir: raw_dir.clone(),
            gtfs_rt_url: GTFS_RT_URL.to_string(),
            rt_cooldown: Duration::from_secs(RT_REFRESH_COOLDOWN_SECS),
            timetables: RwLock::new(TimetableCache::with_initial(MAX_CACHED_TIMETABLES, today, tt)),
            timetable_build_locks: Mutex::new(HashMap::new()),
            route_semaphore: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_CONCURRENT_ROUTES)),
            live: RwLock::new(ov),
            rtrp: Arc::new(ArcSwap::from_pointee(None)),
            rtrp_path: raw_dir.join("missing.rtrp"),
            rt_refresh_gate: Mutex::new(None),
            feed_reload_gate: Mutex::new(()),
            admin_token: None,
            http_client: reqwest::Client::builder().no_proxy().build().unwrap(),
            offline_replay_mode: false,
            replay_clock: RwLock::new(None),
            rt_sync: RtSyncState::default(),
        });

        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        for (from_q, to_q) in [("S1::tief", "S2::tief"), ("S1", "S2")] {
            let trip_json = resp_json(
                client
                    .get(format!(
                        "http://{}/api/trip?trip_id=fv:T_SPLIT&date={}&from_id={}&to_id={}",
                        addr, today_str, from_q, to_q
                    ))
                    .send()
                    .await
                    .unwrap(),
            )
            .await;
            assert_eq!(trip_json["live_canceled"].as_bool(), Some(false), "from={from_q} to={to_q}");
            let stops = trip_json["stops"].as_array().unwrap();
            assert_eq!(stops[0]["segment"].as_str(), Some("upstream"));
            assert_eq!(stops[1]["segment"].as_str(), Some("ridden"));
            assert_eq!(stops[2]["segment"].as_str(), Some("ridden"));
            assert_eq!(stops[3]["segment"].as_str(), Some("onward"));
        }

        let trip_skipped = resp_json(
            client
                .get(format!(
                    "http://{}/api/trip?trip_id=fv:T_SPLIT&date={}&from_id=S0&to_id=S2",
                    addr, today_str
                ))
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(trip_skipped["live_canceled"].as_bool(), Some(true));

        srv.abort();
    }

    #[tokio::test]
    async fn test_api_trip_arr_dep_live_and_expected_with_dwell_recovery() {
        use std::io::Write;

        let make_zip = |stops_txt: &str, stop_times_txt: &str| -> Vec<u8> {
            let mut buf = std::io::Cursor::new(Vec::new());
            {
                let mut zw = zip::ZipWriter::new(&mut buf);
                let opts = zip::write::SimpleFileOptions::default();
                let files = [
                    ("stops.txt", stops_txt),
                    ("routes.txt", "route_id,route_short_name,route_type\nR1,ICE 10,101\n"),
                    ("calendar.txt", "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nSVC1,1,1,1,1,1,1,1,20260101,20271231\n"),
                    ("calendar_dates.txt", "service_id,exception_type,date\n"),
                    ("trips.txt", "route_id,service_id,trip_id\nR1,SVC1,T_DWELL\n"),
                    ("stop_times.txt", stop_times_txt),
                ];
                for (name, content) in files {
                    zw.start_file(name, opts).unwrap();
                    zw.write_all(content.as_bytes()).unwrap();
                }
                zw.finish().unwrap();
            }
            buf.into_inner()
        };

        let stops_txt = concat!(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "S0,Mannheim Hbf,49.479,8.469,1,\n",
            "S1,Karlsruhe Hbf,48.993,8.401,1,\n",
            "S2,Frankfurt (Main) Hbf,50.107,8.663,1,\n",
            "S3,Fulda,50.554,9.684,1,\n",
            "S4,Berlin Hbf,52.525,13.369,1,\n",
        );
        // S1: regular intermediate 10m dwell (09:30 -> 09:40, floor=2 -> recover 8m)
        // S2: Kopfbahnhof intermediate 10m dwell (10:30 -> 10:40, floor=5 -> recover 5m)
        // S3: regular intermediate 10m dwell with explicit DB dep hold (11:30 -> 11:40)
        let stop_times_txt = concat!(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
            "T_DWELL,08:00:00,08:00:00,S0,1\n",
            "T_DWELL,09:30:00,09:40:00,S1,2\n",
            "T_DWELL,10:30:00,10:40:00,S2,3\n",
            "T_DWELL,11:30:00,11:40:00,S3,4\n",
            "T_DWELL,13:00:00,13:00:00,S4,5\n",
        );
        let fv_bytes = make_zip(stops_txt, stop_times_txt);
        let rv_bytes = make_zip(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
        );
        let feeds = Arc::new(StaticFeeds::from_bytes(fv_bytes, rv_bytes).expect("synthetic feeds"));
        let (model_path, raw_dir, web_dir) = resolve_project_paths();
        let model = Arc::new(DelayModel::load(&model_path).expect("load model"));

        let today = berlin_today();
        let today_str = today.format("%Y-%m-%d").to_string();
        let tt = Arc::new(build_day_timetable(&feeds, &model, today).expect("tt"));
        assert!(tt.is_kopfbahnhof_stop(tt.gtfs_id_to_station["S2"]));
        assert!(!tt.is_kopfbahnhof_stop(tt.gtfs_id_to_station["S1"]));

        // GTFS-RT feed with timestamp anchored to 08:00 Berlin time on `today`
        use chrono::TimeZone;
        let feed_ts = chrono_tz::Europe::Berlin
            .from_local_datetime(&today.and_hms_opt(8, 0, 0).unwrap())
            .single()
            .unwrap()
            .timestamp() as u64;
        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: None,
                timestamp: Some(feed_ts),
            },
            entity: vec![FeedEntity {
                id: "e1".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("T_DWELL".into()),
                        start_time: None,
                        start_date: None,
                        schedule_relationship: None,
                        route_id: None,
                    },
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: None,
                            departure: Some(StopTimeEvent { delay: Some(10 * 60), time: None, uncertainty: None }),
                            stop_id: Some("S0".into()),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(2),
                            arrival: Some(StopTimeEvent { delay: Some(14 * 60), time: None, uncertainty: None }),
                            departure: None,
                            stop_id: Some("S1".into()),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(3),
                            arrival: Some(StopTimeEvent { delay: Some(14 * 60), time: None, uncertainty: None }),
                            departure: None,
                            stop_id: Some("S2".into()),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(4),
                            arrival: Some(StopTimeEvent { delay: Some(12 * 60), time: None, uncertainty: None }),
                            departure: Some(StopTimeEvent { delay: Some(18 * 60), time: None, uncertainty: None }),
                            stop_id: Some("S3".into()),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(5),
                            arrival: Some(StopTimeEvent { delay: Some(11 * 60), time: None, uncertainty: None }),
                            departure: None,
                            stop_id: Some("S4".into()),
                            schedule_relationship: None,
                        },
                    ],
                    timestamp: None,
                    delay: Some(10 * 60),
                }),
            }],
        };
        let ov = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt, "test").unwrap();

        let state = Arc::new(AppState {
            model,
            feeds: Arc::new(ArcSwap::from(feeds)),
            raw_dir: raw_dir.clone(),
            rt_cache_dir: raw_dir.clone(),
            gtfs_rt_url: GTFS_RT_URL.to_string(),
            rt_cooldown: Duration::from_secs(RT_REFRESH_COOLDOWN_SECS),
            timetables: RwLock::new(TimetableCache::with_initial(MAX_CACHED_TIMETABLES, today, tt)),
            timetable_build_locks: Mutex::new(HashMap::new()),
            route_semaphore: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_CONCURRENT_ROUTES)),
            live: RwLock::new(ov),
            rtrp: Arc::new(ArcSwap::from_pointee(None)),
            rtrp_path: raw_dir.join("missing.rtrp"),
            rt_refresh_gate: Mutex::new(None),
            feed_reload_gate: Mutex::new(()),
            admin_token: None,
            http_client: reqwest::Client::builder().no_proxy().build().unwrap(),
            offline_replay_mode: false,
            replay_clock: RwLock::new(None),
            rt_sync: RtSyncState::default(),
        });

        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        let trip_json = resp_json(
            client
                .get(format!("http://{}/api/trip?trip_id=fv:T_DWELL&date={}", addr, today_str))
                .send()
                .await
                .unwrap(),
        )
        .await;
        let stops = trip_json["stops"].as_array().unwrap();
        assert_eq!(stops.len(), 5);

        // Origin (pos 0): live_dep_delay_min=10, expected_dep_delay_min ~9.8-10.0
        assert_eq!(stops[0]["live_dep_delay_min"].as_i64(), Some(10));
        assert_eq!(stops[0]["live_arr_delay_min"].as_i64(), Some(10));
        assert!(stops[0]["expected_dep_delay_min"].as_f64().unwrap() >= 9.0);
        assert_eq!(stops[0]["expected_delay_min"], stops[0]["expected_arr_delay_min"]);

        // Regular intermediate stop (pos 1): 10m dwell -> floor=2 -> 8m recovery
        assert_eq!(stops[1]["live_arr_delay_min"].as_i64(), Some(14));
        assert_eq!(stops[1]["live_dep_delay_min"].as_i64(), Some(6));
        let exp_arr_1 = stops[1]["expected_arr_delay_min"].as_f64().unwrap();
        let exp_dep_1 = stops[1]["expected_dep_delay_min"].as_f64().unwrap();
        assert!(exp_arr_1 > 10.0, "expected_arr_delay_min={exp_arr_1}");
        assert!(
            ((exp_arr_1 - 8.0).max(0.0) - exp_dep_1).abs() <= 0.15,
            "regular stop dwell recovery mismatch: arr={exp_arr_1}, dep={exp_dep_1}"
        );

        // Kopfbahnhof intermediate stop (pos 2): 10m dwell -> floor=5 -> 5m recovery
        assert_eq!(stops[2]["live_arr_delay_min"].as_i64(), Some(14));
        assert_eq!(stops[2]["live_dep_delay_min"].as_i64(), Some(9));
        let exp_arr_2 = stops[2]["expected_arr_delay_min"].as_f64().unwrap();
        let exp_dep_2 = stops[2]["expected_dep_delay_min"].as_f64().unwrap();
        assert!(
            ((exp_arr_2 - 5.0).max(0.0) - exp_dep_2).abs() <= 0.15,
            "kopfbahnhof dwell recovery mismatch: arr={exp_arr_2}, dep={exp_dep_2}"
        );
        assert!(exp_dep_2 > exp_dep_1, "Kopfbahnhof must recover less dwell than regular stop");

        // Explicit DB departure hold (pos 3): live_arr=12, live_dep=18 -> expected_dep >= 18
        assert_eq!(stops[3]["live_arr_delay_min"].as_i64(), Some(12));
        assert_eq!(stops[3]["live_dep_delay_min"].as_i64(), Some(18));
        assert_eq!(stops[3]["expected_dep_delay_min"].as_f64(), Some(18.0));

        // Terminus (pos 4): expected_dep_delay_min == expected_arr_delay_min
        assert_eq!(stops[4]["live_arr_delay_min"].as_i64(), Some(11));
        assert_eq!(stops[4]["expected_dep_delay_min"], stops[4]["expected_arr_delay_min"]);

        srv.abort();
    }

    #[tokio::test]
    async fn test_overlay_snapshot_gzip_keyed_by_internal_id_and_gtfs_id() {
        use flate2::read::GzDecoder;
        use std::io::{Read, Write};

        let make_zip = |stops_txt: &str, stop_times_txt: &str| -> Vec<u8> {
            let mut buf = std::io::Cursor::new(Vec::new());
            {
                let mut zw = zip::ZipWriter::new(&mut buf);
                let opts = zip::write::SimpleFileOptions::default();
                let files = [
                    ("stops.txt", stops_txt),
                    ("routes.txt", "route_id,route_short_name,route_type\nR1,ICE 10,101\n"),
                    ("calendar.txt", "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nSVC1,1,1,1,1,1,1,1,20260101,20271231\n"),
                    ("calendar_dates.txt", "service_id,exception_type,date\n"),
                    ("trips.txt", "route_id,service_id,trip_id\nR1,SVC1,T_SNAP\n"),
                    ("stop_times.txt", stop_times_txt),
                ];
                for (name, content) in files {
                    zw.start_file(name, opts).unwrap();
                    zw.write_all(content.as_bytes()).unwrap();
                }
                zw.finish().unwrap();
            }
            buf.into_inner()
        };

        let stops_txt = concat!(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "S_A,Alpha Hbf,50.0,8.0,1,\n",
            "S_B,Beta Hbf,50.5,8.5,1,\n",
            "S_C,Gamma Hbf,51.0,9.0,1,\n",
        );
        let stop_times_txt = concat!(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
            "T_SNAP,08:00:00,08:00:00,S_A,1\n",
            "T_SNAP,08:30:00,08:35:00,S_B,2\n",
            "T_SNAP,09:00:00,09:00:00,S_C,3\n",
        );
        let fv_bytes = make_zip(stops_txt, stop_times_txt);
        let rv_bytes = make_zip(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
        );
        let feeds = Arc::new(StaticFeeds::from_bytes(fv_bytes, rv_bytes).unwrap());
        let (model_path, raw_dir, web_dir) = resolve_project_paths();
        let model = Arc::new(DelayModel::load(&model_path).unwrap());

        let today = NaiveDate::from_ymd_opt(2026, 12, 16).unwrap();
        let tt = Arc::new(build_day_timetable(&feeds, &model, today).unwrap());
        let feed_ts = 1_797_408_000u64;
        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: None,
                timestamp: Some(feed_ts),
            },
            entity: vec![FeedEntity {
                id: "e1".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("T_SNAP".into()),
                        start_time: None,
                        start_date: None,
                        schedule_relationship: None,
                        route_id: None,
                    },
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: None,
                            departure: Some(StopTimeEvent { delay: Some(300), time: None, uncertainty: None }),
                            stop_id: Some("S_A".into()),
                            schedule_relationship: None,
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(2),
                            arrival: None,
                            departure: None,
                            stop_id: Some("S_B".into()),
                            schedule_relationship: Some(1), // SKIPPED
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(3),
                            arrival: Some(StopTimeEvent { delay: Some(420), time: None, uncertainty: None }),
                            departure: None,
                            stop_id: Some("S_C".into()),
                            schedule_relationship: None,
                        },
                    ],
                    timestamp: None,
                    delay: Some(300),
                }),
            }],
        };
        let ov = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt, "test").unwrap();

        let state = Arc::new(AppState {
            model,
            feeds: Arc::new(ArcSwap::from(feeds)),
            raw_dir: raw_dir.clone(),
            rt_cache_dir: raw_dir.clone(),
            gtfs_rt_url: GTFS_RT_URL.to_string(),
            rt_cooldown: Duration::from_secs(RT_REFRESH_COOLDOWN_SECS),
            timetables: RwLock::new(TimetableCache::with_initial(MAX_CACHED_TIMETABLES, today, tt)),
            timetable_build_locks: Mutex::new(HashMap::new()),
            route_semaphore: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_CONCURRENT_ROUTES)),
            live: RwLock::new(ov),
            rtrp: Arc::new(ArcSwap::from_pointee(None)),
            rtrp_path: raw_dir.join("missing.rtrp"),
            rt_refresh_gate: Mutex::new(None),
            feed_reload_gate: Mutex::new(()),
            admin_token: None,
            http_client: reqwest::Client::builder().no_proxy().build().unwrap(),
            offline_replay_mode: true,
            replay_clock: RwLock::new(Some((today, feed_ts as i64))),
            rt_sync: RtSyncState::default(),
        });

        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().no_gzip().build().unwrap();

        let resp = client
            .get(format!("http://{}/api/rt/overlay_snapshot", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp.headers().get("content-encoding").and_then(|v| v.to_str().ok()),
            Some("gzip")
        );
        assert_eq!(
            resp.headers().get("content-type").and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
        let gz_bytes = resp.bytes().await.unwrap();
        let mut decoder = GzDecoder::new(&gz_bytes[..]);
        let mut json_str = String::new();
        decoder.read_to_string(&mut json_str).unwrap();
        let snap: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        assert_eq!(snap["date_str"].as_str(), Some("2026-12-16"));
        assert_eq!(snap["feed_timestamp"].as_u64(), Some(feed_ts));
        let trip_entry = &snap["trips"]["fv:T_SNAP"];
        assert_eq!(trip_entry["delay_min"].as_i64(), Some(5));
        assert_eq!(trip_entry["canceled"].as_bool(), Some(false));
        assert_eq!(trip_entry["stop_dep_delays"]["S_A"].as_i64(), Some(5));
        assert_eq!(trip_entry["stop_arr_delays"]["S_C"].as_i64(), Some(7));
        assert_eq!(trip_entry["skipped_stops"], serde_json::json!(["S_B"]));

        srv.abort();
    }

    #[tokio::test]
    async fn test_offline_replay_mode_refresh_403_load_frame_no_utc_now_leaks_and_determinism() {
        use resilient_transit_router::rtrp::{
            quantize_pmf_q16, RtrpEventRecord, FLAG_ARRIVAL, RTRP_D_OBS_MISSING, RTRP_NUM_BINS,
            RTRP_RANK_R,
        };
        use std::io::Write;

        let make_zip = |cal_txt: &str, stops_txt: &str, trips_txt: &str, stop_times_txt: &str| -> Vec<u8> {
            let mut buf = std::io::Cursor::new(Vec::new());
            {
                let mut zw = zip::ZipWriter::new(&mut buf);
                let opts = zip::write::SimpleFileOptions::default();
                let files = [
                    ("stops.txt", stops_txt),
                    ("routes.txt", "route_id,route_short_name,route_type\nR1,ICE 10,101\nR2,RE 2,100\n"),
                    ("calendar.txt", cal_txt),
                    ("calendar_dates.txt", "service_id,exception_type,date\n"),
                    ("trips.txt", trips_txt),
                    ("stop_times.txt", stop_times_txt),
                ];
                for (name, content) in files {
                    zw.start_file(name, opts).unwrap();
                    zw.write_all(content.as_bytes()).unwrap();
                }
                zw.finish().unwrap();
            }
            buf.into_inner()
        };

        // Historical date in 2025 ONLY: if any Utc::now() or berlin_today() leaks, timetable lookup
        // or RTRP freshness will immediately fail!
        let hist_date = NaiveDate::from_ymd_opt(2025, 5, 15).unwrap();
        let cal_txt = "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nSVC1,1,1,1,1,1,1,1,20250515,20250515\n";
        let stops_txt = concat!(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "H_A,Hist Alpha Hbf,50.0,8.0,1,\n",
            "H_B,Hist Beta Hbf,50.5,8.5,1,\n",
            "H_C,Hist Gamma Hbf,51.0,9.0,1,\n",
        );
        let trips_txt = "route_id,service_id,trip_id\nR1,SVC1,T_H1\nR2,SVC1,T_H2\nR2,SVC1,T_H3\nR2,SVC1,T_H4\n";
        let stop_times_txt = concat!(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
            "T_H1,08:00:00,08:00:00,H_A,1\n",
            "T_H1,08:30:00,08:30:00,H_B,2\n",
            "T_H2,08:40:00,08:40:00,H_B,1\n",
            "T_H2,09:10:00,09:10:00,H_C,2\n",
            "T_H3,09:00:00,09:00:00,H_B,1\n",
            "T_H3,09:30:00,09:30:00,H_C,2\n",
            "T_H4,18:00:00,18:00:00,H_C,1\n",
            "T_H4,19:00:00,19:00:00,H_A,2\n",
        );
        let fv_bytes = make_zip(cal_txt, stops_txt, trips_txt, stop_times_txt);
        let rv_bytes = make_zip(
            cal_txt,
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "route_id,service_id,trip_id\n",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
        );
        let feeds = Arc::new(StaticFeeds::from_bytes(fv_bytes, rv_bytes).unwrap());
        let (model_path, raw_dir, web_dir) = resolve_project_paths();
        let model = Arc::new(DelayModel::load(&model_path).unwrap());
        let tt = Arc::new(build_day_timetable(&feeds, &model, hist_date).unwrap());

        let hist_now_ts = chrono_tz::Europe::Berlin
            .from_local_datetime(&hist_date.and_hms_opt(7, 50, 0).unwrap())
            .single()
            .unwrap()
            .timestamp();

        let state = Arc::new(AppState {
            model,
            feeds: Arc::new(ArcSwap::from(feeds)),
            raw_dir: raw_dir.clone(),
            rt_cache_dir: raw_dir.clone(),
            gtfs_rt_url: GTFS_RT_URL.to_string(),
            rt_cooldown: Duration::from_secs(RT_REFRESH_COOLDOWN_SECS),
            timetables: RwLock::new(TimetableCache::with_initial(MAX_CACHED_TIMETABLES, hist_date, tt)),
            timetable_build_locks: Mutex::new(HashMap::new()),
            route_semaphore: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_CONCURRENT_ROUTES)),
            live: RwLock::new(LiveOverlay::default()),
            rtrp: Arc::new(ArcSwap::from_pointee(None)),
            rtrp_path: raw_dir.join("missing.rtrp"),
            rt_refresh_gate: Mutex::new(None),
            feed_reload_gate: Mutex::new(()),
            admin_token: None,
            http_client: reqwest::Client::builder().no_proxy().build().unwrap(),
            offline_replay_mode: true,
            replay_clock: RwLock::new(Some((hist_date, hist_now_ts))),
            rt_sync: RtSyncState::default(),
        });

        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // 1. POST /api/rt/refresh must return 403 Forbidden in OFFLINE_REPLAY_MODE
        let refresh_res = client
            .post(format!("http://{}/api/rt/refresh", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(refresh_res.status(), reqwest::StatusCode::FORBIDDEN);

        // 2. Write historical PB (with NO header.timestamp to also exercise reference_now_ts!) and RTRP
        let tmp_dir = std::env::temp_dir().join(format!("rtr_offline_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let pb_path = tmp_dir.join("frame.pb");
        let rtrp_path = tmp_dir.join("frame.rtrp");

        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: None,
                timestamp: None,
            },
            entity: vec![FeedEntity {
                id: "h1".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("T_H1".into()),
                        start_time: None,
                        start_date: None,
                        schedule_relationship: None,
                        route_id: None,
                    },
                    stop_time_update: vec![StopTimeUpdate {
                        stop_sequence: Some(2),
                        arrival: Some(StopTimeEvent { delay: Some(12 * 60), time: None, uncertainty: None }),
                        departure: None,
                        stop_id: Some("H_B".into()),
                        schedule_relationship: None,
                    }],
                    timestamp: None,
                    delay: Some(12 * 60),
                }),
            }],
        };
        std::fs::write(&pb_path, feed.encode_to_vec()).unwrap();

        let rtrp_snap_ts = hist_now_ts - 120; // fresh relative to hist_now_ts, stale relative to Utc::now()!
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[9] = 1.0; // +18m bin
        let ev = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.01,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let rtrp_bytes = RtrpSnapshot::encode(rtrp_snap_ts, rtrp_snap_ts + 7200, &[("fv:T_H1", &[ev])]).unwrap();
        std::fs::write(&rtrp_path, rtrp_bytes).unwrap();

        // 3. Load frame via POST /api/rt/load_frame
        let lf_res = client
            .post(format!("http://{}/api/rt/load_frame", addr))
            .header("content-type", "application/json")
            .body(
                serde_json::json!({
                    "date": "2025-05-15",
                    "pb_path": pb_path.to_str().unwrap(),
                    "rtrp_path": rtrp_path.to_str().unwrap(),
                    "now_ts": hist_now_ts,
                    "clear_rtrp": false,
                    "retain_passed_stops": false,
                })
                .to_string(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(lf_res.status(), reqwest::StatusCode::OK);
        let lf_json = resp_json(lf_res).await;
        assert_eq!(lf_json["status"].as_str(), Some("ok"));
        assert_eq!(lf_json["date"].as_str(), Some("2025-05-15"));
        assert_eq!(lf_json["now_ts"].as_i64(), Some(hist_now_ts));
        assert_eq!(lf_json["rtrp_loaded"].as_bool(), Some(true));
        assert_eq!(lf_json["rtrp_fresh"].as_bool(), Some(true));
        assert_eq!(lf_json["rtrp_snapshot_ts"].as_i64(), Some(rtrp_snap_ts));

        // 4. Verify /api/health reports git_sha, offline_replay_mode, replay_date, and rtrp_fresh=true
        let health = resp_json(client.get(format!("http://{}/api/health", addr)).send().await.unwrap()).await;
        assert!(!health["git_sha"].as_str().unwrap().is_empty());
        assert_eq!(health["offline_replay_mode"].as_bool(), Some(true));
        assert_eq!(health["replay_date"].as_str(), Some("2025-05-15"));
        assert_eq!(health["default_date"].as_str(), Some("2025-05-15"));
        assert_eq!(health["rtrp_fresh"].as_bool(), Some(true));
        assert_eq!(health["rtrp_age_secs"].as_i64(), Some(120));

        // 5. Verify /api/route (WITHOUT &date=) uses replay_clock, reports rtrp_snapshot_ts, and is deterministic
        let route_url = format!(
            "http://{}/api/route?from=Hist%20Alpha%20Hbf&to=Hist%20Gamma%20Hbf&min_dep=07:00&max_dep=10:00",
            addr
        );
        let mut r1 = resp_json(client.get(&route_url).send().await.unwrap()).await;
        let mut r2 = resp_json(client.get(&route_url).send().await.unwrap()).await;
        assert_eq!(r1["date"].as_str(), Some("2025-05-15"));
        assert_eq!(r1["rtrp_snapshot_ts"].as_i64(), Some(rtrp_snap_ts));
        assert!(r1["feed_timestamp"].is_null());
        assert!(!r1["itineraries"].as_array().unwrap().is_empty());
        r1.as_object_mut().unwrap().remove("query_ms");
        r2.as_object_mut().unwrap().remove("query_ms");
        assert_eq!(r1, r2, "Repeated /api/route in replay mode must be identical");

        // 6. Verify /api/trip (WITHOUT &date=) uses replay_clock, reports rtrp_snapshot_ts, and is deterministic
        let trip_url = format!("http://{}/api/trip?trip_id=fv:T_H1", addr);
        let t1 = resp_json(client.get(&trip_url).send().await.unwrap()).await;
        let t2 = resp_json(client.get(&trip_url).send().await.unwrap()).await;
        assert_eq!(t1["rtrp_snapshot_ts"].as_i64(), Some(rtrp_snap_ts));
        assert_eq!(t1, t2, "Repeated /api/trip in replay mode must be identical");

        // 7. Moving now_ts >900s past rtrp_snap_ts marks rtrp_fresh=false (zero Utc::now() leak!)
        let stale_now_ts = rtrp_snap_ts + 1000;
        let lf_stale = resp_json(
            client
                .post(format!("http://{}/api/rt/load_frame", addr))
                .header("content-type", "application/json")
                .body(
                    serde_json::json!({
                        "date": "2025-05-15",
                        "now_ts": stale_now_ts,
                    })
                    .to_string(),
                )
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(lf_stale["rtrp_fresh"].as_bool(), Some(false));
        let r_stale = resp_json(client.get(&route_url).send().await.unwrap()).await;
        assert!(r_stale["rtrp_snapshot_ts"].is_null());

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn test_admin_auth_gating_and_proxy_headers() {
        let mut headers = HeaderMap::new();
        let loopback = Some(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
        let remote = Some(std::net::IpAddr::V4(std::net::Ipv4Addr::new(203, 0, 113, 10)));

        // Without ADMIN_TOKEN: direct loopback allowed; missing ConnectInfo, remote IP, or proxy headers denied.
        assert!(check_admin_authorized(None, &headers, loopback));
        assert!(!check_admin_authorized(None, &headers, None));
        assert!(!check_admin_authorized(None, &headers, remote));
        for hdr in ["cf-connecting-ip", "cf-ray", "x-forwarded-for", "forwarded", "x-real-ip"] {
            let mut h = HeaderMap::new();
            h.insert(hdr, HeaderValue::from_static("1.2.3.4"));
            assert!(
                !check_admin_authorized(None, &h, loopback),
                "proxy header {hdr} must block unauthenticated loopback access"
            );
        }

        // With ADMIN_TOKEN: requires exact Bearer match even over proxy headers.
        assert!(!check_admin_authorized(Some("secret-123"), &headers, loopback));
        headers.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
        assert!(!check_admin_authorized(Some("secret-123"), &headers, loopback));
        headers.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer secret-123"));
        headers.insert("cf-connecting-ip", HeaderValue::from_static("1.2.3.4"));
        assert!(check_admin_authorized(Some("secret-123"), &headers, remote));

        // Verify constant_time_eq behavior
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
    }

    #[tokio::test]
    async fn test_reload_feeds_atomic_and_rejects_corrupt_zip() {
        let (_, raw_dir, web_dir) = resolve_project_paths();
        let tmp_raw = std::env::temp_dir().join(format!("rtr_reload_feeds_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_raw);
        std::fs::create_dir_all(&tmp_raw).unwrap();
        std::fs::copy(raw_dir.join("fv_free.zip"), tmp_raw.join("fv_free.zip")).unwrap();
        std::fs::copy(raw_dir.join("rv_free.zip"), tmp_raw.join("rv_free.zip")).unwrap();

        let (model_path, _, _) = resolve_project_paths();
        let model = Arc::new(DelayModel::load(&model_path).expect("load model"));
        let feeds = Arc::new(StaticFeeds::load_from_dir(&tmp_raw).expect("load tmp feeds"));
        let today = berlin_today();
        let init_tt = Arc::new(build_day_timetable(&feeds, &model, today).expect("init_tt"));
        let state = Arc::new(AppState {
            model,
            feeds: Arc::new(ArcSwap::from(feeds)),
            raw_dir: tmp_raw.clone(),
            rt_cache_dir: tmp_raw.clone(),
            gtfs_rt_url: GTFS_RT_URL.to_string(),
            rt_cooldown: Duration::from_secs(RT_REFRESH_COOLDOWN_SECS),
            timetables: RwLock::new(TimetableCache::with_initial(MAX_CACHED_TIMETABLES, today, init_tt)),
            timetable_build_locks: Mutex::new(HashMap::new()),
            route_semaphore: Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_CONCURRENT_ROUTES)),
            live: RwLock::new(LiveOverlay {
                date_str: today.format("%Y-%m-%d").to_string(),
                matched_trips: 42,
                feeds_generation: 0,
                ..Default::default()
            }),
            rtrp: Arc::new(ArcSwap::from_pointee(None)),
            rtrp_path: tmp_raw.join("missing.rtrp"),
            rt_refresh_gate: Mutex::new(None),
            feed_reload_gate: Mutex::new(()),
            admin_token: Some("tok-test".to_string()),
            http_client: reqwest::Client::builder().no_proxy().build().unwrap(),
            offline_replay_mode: false,
            replay_clock: RwLock::new(None),
            rt_sync: RtSyncState::default(),
        });

        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
                .await
                .unwrap();
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // Missing auth -> 401
        let unauth = client
            .post(format!("http://{}/api/admin/reload_feeds", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Authorized valid reload -> bumps feeds_generation and replaces live overlay
        let ok = client
            .post(format!("http://{}/api/admin/reload_feeds", addr))
            .header("authorization", "Bearer tok-test")
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), reqwest::StatusCode::OK);
        let ok_json = resp_json(ok).await;
        assert_eq!(ok_json["feeds_generation"].as_u64(), Some(1));
        assert_eq!(state.live.read().await.feeds_generation, 1);

        // Corrupt zip -> 400 and preserves previous generation=1
        std::fs::write(tmp_raw.join("fv_free.zip"), b"not-a-zip").unwrap();
        let bad = client
            .post(format!("http://{}/api/admin/reload_feeds", addr))
            .header("authorization", "Bearer tok-test")
            .send()
            .await
            .unwrap();
        assert_eq!(bad.status(), reqwest::StatusCode::BAD_REQUEST);
        assert_eq!(state.timetables.read().await.generation, 1);

        // /api/health reports GTFS metadata + rtrp_max_age_secs
        let health = resp_json(client.get(format!("http://{}/api/health", addr)).send().await.unwrap()).await;
        assert_eq!(health["feeds_generation"].as_u64(), Some(1));
        assert_eq!(health["rtrp_max_age_secs"].as_i64(), Some(RTRP_MAX_AGE_SECS));
        assert!(health["gtfs_min_date"].as_str().is_some());
        assert!(health["gtfs_max_date"].as_str().is_some());
        assert_eq!(health["gtfs_fv_crc32"].as_str().map(str::len), Some(8));

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp_raw);
    }

    #[tokio::test]
    async fn test_guardrails_semaphore_cache_control_and_singleflight() {
        let (_, raw_dir, web_dir) = resolve_project_paths();
        let state = build_test_state(raw_dir.clone(), GTFS_RT_URL.to_string());
        let app = build_app(Arc::clone(&state), web_dir, CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
                .await
                .unwrap();
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // /api/stations and /api/bottlenecks emit long-lived Cache-Control
        let st_res = client
            .get(format!("http://{}/api/stations?q=Frankfurt", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(st_res.status(), reqwest::StatusCode::OK);
        assert_eq!(
            st_res.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("public, max-age=3600, stale-while-revalidate=86400")
        );

        let bn_res = client
            .get(format!("http://{}/api/bottlenecks?limit=2", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(bn_res.status(), reqwest::StatusCode::OK);
        assert_eq!(
            bn_res.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("public, max-age=3600, stale-while-revalidate=86400")
        );

        // /api/route error response (unknown station) must NOT set Cache-Control
        let err_res = client
            .get(format!("http://{}/api/route?from=NoSuchStationZZZ&to=AlsoNoSuchZZZ", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(err_res.status(), reqwest::StatusCode::NOT_FOUND);
        assert!(err_res.headers().get(header::CACHE_CONTROL).is_none());

        // /api/route cacheable without sim= and no-store with sim=
        let rt_ok = client
            .get(format!(
                "http://{}/api/route?from=Frankfurt%20(Main)%20Hbf&to=Mannheim%20Hbf&max_transfers=1",
                addr
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(rt_ok.status(), reqwest::StatusCode::OK);
        assert_eq!(
            rt_ok.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("public, max-age=5, stale-while-revalidate=10")
        );
        let rt_json = resp_json(rt_ok).await;
        let sample_trip = rt_json["itineraries"][0]["legs"][0]["trip_id"]
            .as_str()
            .expect("expected sample trip_id in itineraries[0].legs[0].trip_id")
            .to_string();

        let rt_sim = client
            .get(format!(
                "http://{}/api/route?from=Frankfurt%20(Main)%20Hbf&to=Mannheim%20Hbf&max_transfers=1&sim=fake_trip:10",
                addr
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(rt_sim.status(), reqwest::StatusCode::OK);
        assert_eq!(
            rt_sim.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store")
        );

        let enc = sample_trip.replace(':', "%3A");
        let tr_ok = client
            .get(format!("http://{}/api/trip?trip_id={}", addr, enc))
            .send()
            .await
            .unwrap();
        assert_eq!(tr_ok.status(), reqwest::StatusCode::OK);
        assert_eq!(
            tr_ok.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("public, max-age=5, stale-while-revalidate=10")
        );
        let tr_sim = client
            .get(format!("http://{}/api/trip?trip_id={}&sim={}:5", addr, enc, enc))
            .send()
            .await
            .unwrap();
        assert_eq!(tr_sim.status(), reqwest::StatusCode::OK);
        assert_eq!(
            tr_sim.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store")
        );

        // Exhaust route_semaphore -> /api/route returns 503 with Retry-After: 1 and no Cache-Control
        let held = state
            .route_semaphore
            .clone()
            .acquire_many_owned(DEFAULT_MAX_CONCURRENT_ROUTES as u32)
            .await
            .unwrap();
        let busy_res = client
            .get(format!(
                "http://{}/api/route?from=Frankfurt%20(Main)%20Hbf&to=Mannheim%20Hbf&max_transfers=1",
                addr
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(busy_res.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            busy_res.headers().get(header::RETRY_AFTER).and_then(|v| v.to_str().ok()),
            Some("1")
        );
        assert!(busy_res.headers().get(header::CACHE_CONTROL).is_none());
        drop(held);

        // Singleflight: concurrent cold misses for the same valid date return identical Arc<DayTimetable>
        let today = berlin_today();
        let feeds_snap = state.feeds.load_full();
        let cold_date = (1..10)
            .map(|d| today + chrono::Duration::days(d))
            .find(|d| feeds_snap.validate_date(*d).is_ok())
            .expect("valid future date");
        let (r1, r2) = tokio::join!(
            state.get_or_build_timetable_with_gen(cold_date),
            state.get_or_build_timetable_with_gen(cold_date)
        );
        let (tt1, g1) = r1.unwrap();
        let (tt2, g2) = r2.unwrap();
        assert_eq!(g1, g2);
        assert!(Arc::ptr_eq(&tt1, &tt2), "singleflight must return shared Arc<DayTimetable>");

        srv.abort();
    }

    #[tokio::test]
    async fn test_gtfs_rt_conditional_304_and_delfi_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "rtr_rt_cond_{}_{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let pb = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(1_766_220_000),
            },
            entity: Vec::new(),
        }
        .encode_to_vec();

        // Mock server: 1st request returns 200 + ETag/Last-Modified; 2nd asserts If-None-Match & returns 304.
        let calls = Arc::new(AtomicUsize::new(0));
        let saw_inm = Arc::new(tokio::sync::Mutex::new(false));
        let saw_ims = Arc::new(tokio::sync::Mutex::new(false));
        let calls_c = Arc::clone(&calls);
        let saw_inm_c = Arc::clone(&saw_inm);
        let saw_ims_c = Arc::clone(&saw_ims);
        let pb_c = pb.clone();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = listener.local_addr().unwrap();
        let mock_srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req_txt = String::from_utf8_lossy(&buf[..n]);
                let req_low = req_txt.to_ascii_lowercase();
                if req_low.contains("if-none-match: \"v1-etag\"") {
                    *saw_inm_c.lock().await = true;
                }
                if req_low.contains("if-modified-since: sun, 20 dec 2026 09:00:00 gmt") {
                    *saw_ims_c.lock().await = true;
                }
                let idx = calls_c.fetch_add(1, Ordering::SeqCst);
                if idx == 0 {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/x-protobuf\r\nETag: \"v1-etag\"\r\nLast-Modified: Sun, 20 Dec 2026 09:00:00 GMT\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        pb_c.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(&pb_c).await;
                } else {
                    let _ = sock
                        .write_all(b"HTTP/1.1 304 Not Modified\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                }
            }
        });

        let mut base_state = build_test_state(
            dir.clone(),
            format!("http://{mock_addr}/delfi.pb"),
        );
        if let Some(s) = Arc::get_mut(&mut base_state) {
            s.rt_cooldown = Duration::ZERO;
            s.rt_sync.fallback_url = Some(format!("http://{mock_addr}/fallback.pb"));
            s.rt_sync.primary_source_label = Some("live:mobilithek:delfi:858688352316981248".into());
        }

        let ov1 = base_state.refresh_gtfs_rt().await.expect("first refresh 200");
        assert_eq!(ov1.feed_timestamp, Some(1_766_220_000));
        assert_eq!(ov1.last_refresh_source, "live:mobilithek:delfi:858688352316981248");

        let ov2 = base_state.refresh_gtfs_rt().await.expect("second refresh 304");
        assert_eq!(ov2.feed_timestamp, Some(1_766_220_000));
        assert!(*saw_inm.lock().await, "Expected If-None-Match header on second poll");
        assert!(*saw_ims.lock().await, "Expected If-Modified-Since header on second poll");

        // Now test primary failure -> automatic fallback
        let fb_calls = Arc::new(AtomicUsize::new(0));
        let fb_calls_c = Arc::clone(&fb_calls);
        let fb_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fb_addr = fb_listener.local_addr().unwrap();
        let pb_fb = pb.clone();
        let fb_srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = fb_listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 2048];
                let _ = sock.read(&mut buf).await;
                fb_calls_c.fetch_add(1, Ordering::SeqCst);
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    pb_fb.len()
                );
                let _ = sock.write_all(hdr.as_bytes()).await;
                let _ = sock.write_all(&pb_fb).await;
            }
        });
        let dead_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_addr = dead_listener.local_addr().unwrap();
        drop(dead_listener);

        let mut fb_state = build_test_state(
            dir.clone(),
            format!("http://{dead_addr}/delfi.pb"),
        );
        if let Some(s) = Arc::get_mut(&mut fb_state) {
            s.rt_cooldown = Duration::ZERO;
            s.rt_sync.fallback_url = Some(format!("http://{fb_addr}/realtime-free.pb"));
            s.rt_sync.primary_source_label = Some("live:mobilithek:delfi:858688352316981248".into());
        }
        let ov_fb = fb_state.refresh_gtfs_rt().await.expect("fallback refresh succeeds");
        assert_eq!(ov_fb.last_refresh_source, "live:realtime.gtfs.de");
        assert_eq!(fb_calls.load(Ordering::SeqCst), 1);

        mock_srv.abort();
        fb_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_openboards_overlay_admin_gated_and_rejects_stale() {
        let dir = std::env::temp_dir().join(format!(
            "rtr_ob_ep_{}_{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut state = build_test_state(
            dir.clone(),
            "http://127.0.0.1:9/none.pb".into(),
        );
        if let Some(s) = Arc::get_mut(&mut state) {
            s.admin_token = Some("secret-ob-token".into());
        }
        let app = build_app(Arc::clone(&state), dir.clone(), CorsLayer::permissive());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            .unwrap();
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let now_ts = chrono::Utc::now().timestamp();
        let payload = serde_json::json!({
            "captured_ts": now_ts,
            "max_age_secs": 21600,
            "source": "openboards:fast",
            "records": [{
                "eva": "8000105",
                "station_key": "frankfurt main hbf",
                "cat": "ICE",
                "train_num": "500",
                "sched_min": 600,
                "delay_min": 5.4,
                "time_type": "REAL",
                "updated_ts": now_ts - 250
            }]
        });

        // Unauthorized without token
        let unauth = client
            .post(format!("http://{addr}/api/rt/openboards_overlay"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(payload.to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Authorized: clamps max_age_secs to 120 and rejects 250s-old record
        let ok = client
            .post(format!("http://{addr}/api/rt/openboards_overlay"))
            .bearer_auth("secret-ob-token")
            .header(header::CONTENT_TYPE, "application/json")
            .body(payload.to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), reqwest::StatusCode::OK);
        let body = resp_json(ok).await;
        assert_eq!(body["stats"]["effective_max_age_secs"].as_i64(), Some(OPENBOARDS_MAX_AGE_SECS));
        assert_eq!(body["stats"]["accepted_fresh"].as_u64(), Some(0));
        assert_eq!(body["stats"]["rejected_stale"].as_u64(), Some(1));

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_corrupt_pb_preserves_cache_and_validators_and_multihub_ob_cache() {
        let dir = std::env::temp_dir().join(format!(
            "rtr_corrupt_pb_{}_{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let good_pb = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(1_766_220_000),
            },
            entity: Vec::new(),
        }
        .encode_to_vec();

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let good_pb_c = good_pb.clone();
        let saw_bad_etag = Arc::new(tokio::sync::Mutex::new(false));
        let saw_bad_etag_c = Arc::clone(&saw_bad_etag);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req_low = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
                if req_low.contains("bad-etag") {
                    *saw_bad_etag_c.lock().await = true;
                }
                let idx = calls_c.fetch_add(1, Ordering::SeqCst);
                let (etag, body): (&str, Vec<u8>) = match idx {
                    0 => ("\"good-etag\"", good_pb_c.clone()),
                    1 => ("\"bad-etag\"", b"\xff\xff\xff\xffnot-protobuf".to_vec()),
                    _ => ("\"good-etag\"", good_pb_c.clone()),
                };
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/x-protobuf\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(hdr.as_bytes()).await;
                let _ = sock.write_all(&body).await;
            }
        });

        let mut state = build_test_state(dir.clone(), format!("http://{addr}/rt.pb"));
        if let Some(s) = Arc::get_mut(&mut state) {
            s.rt_cooldown = Duration::ZERO;
        }
        assert!(state.refresh_gtfs_rt().await.is_ok());
        let cached_path = dir.join("realtime-free.pb");
        assert_eq!(std::fs::read(&cached_path).unwrap(), good_pb);

        // Second fetch returns corrupt protobuf with "bad-etag" -> must error, keep good file & good ETag!
        assert!(state.refresh_gtfs_rt().await.is_err());
        assert_eq!(std::fs::read(&cached_path).unwrap(), good_pb);
        assert_eq!(
            state.rt_sync.validators.lock().await.etag.as_deref(),
            Some("\"good-etag\"")
        );

        // Third fetch must NOT send "bad-etag".
        assert!(state.refresh_gtfs_rt().await.is_ok());
        assert!(!*saw_bad_etag.lock().await);

        // Multi-hub OpenBoards cache preserves both Frankfurt and Munich and drops stale records.
        let now_ts = 1_766_220_000i64;
        let ob1 = OpenBoardsOverlayRequest {
            captured_ts: now_ts,
            max_age_secs: 120,
            source: Some("openboards:fast".into()),
            records: vec![
                OpenBoardsOverlayRecord {
                    eva: "8000105".into(),
                    station_key: Some("frankfurt main hbf".into()),
                    cat: "ICE".into(),
                    train_num: "500".into(),
                    sched_min: 600,
                    delay_min: Some(3.5),
                    is_canceled: false,
                    platform_planned: "7".into(),
                    platform_actual: "9".into(),
                    time_type: "REAL".into(),
                    board: Some("arrivals".into()),
                    updated_ts: now_ts - 20,
                },
                OpenBoardsOverlayRecord {
                    eva: "8000105".into(),
                    station_key: Some("frankfurt main hbf".into()),
                    cat: "ICE".into(),
                    train_num: "502".into(),
                    sched_min: 610,
                    delay_min: Some(12.0),
                    is_canceled: false,
                    platform_planned: "7".into(),
                    platform_actual: "7".into(),
                    time_type: "REAL".into(),
                    board: Some("arrivals".into()),
                    updated_ts: now_ts - 200, // stale -> pruned
                },
            ],
        };
        let ob2 = OpenBoardsOverlayRequest {
            captured_ts: now_ts,
            max_age_secs: 120,
            source: Some("openboards:on_demand".into()),
            records: vec![OpenBoardsOverlayRecord {
                eva: "8000261".into(),
                station_key: Some("muenchen hbf".into()),
                cat: "ICE".into(),
                train_num: "620".into(),
                sched_min: 650,
                delay_min: Some(1.2),
                is_canceled: false,
                platform_planned: "18".into(),
                platform_actual: "18".into(),
                time_type: "REAL".into(),
                board: Some("departures".into()),
                updated_ts: now_ts - 10,
            }],
        };
        state.rt_sync.upsert_openboards_records(&ob1, now_ts).await;
        state.rt_sync.upsert_openboards_records(&ob2, now_ts).await;
        let fresh_reqs = state.rt_sync.fresh_openboards_requests(now_ts).await;
        let total_recs: usize = fresh_reqs.iter().map(|r| r.records.len()).sum();
        assert_eq!(total_recs, 2);
        let evas: std::collections::HashSet<&str> = fresh_reqs
            .iter()
            .flat_map(|r| r.records.iter().map(|x| x.eva.as_str()))
            .collect();
        assert!(evas.contains("8000105"));
        assert!(evas.contains("8000261"));

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
