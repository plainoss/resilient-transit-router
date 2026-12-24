//! Open-licensed SIRI-ET XML polling loop (`#[cfg(feature = "control")]`).
//!
//! Feeds `World`'s open SIRI lane (`OpenLicense::CcBy4`, `feed_id = "siri_hasaname"`)
//! via `rtr_ingest::HttpConditionalFetcher` + `rtr_ingest::eu_xml::decode_siri_et_into_overlay`:
//! - Uses `DEFAULT_SIRI_REQUEST_TIMEOUT` (`60s`), `DEFAULT_SIRI_MAX_BYTES` (`96 MiB`),
//!   and `DEFAULT_SIRI_MAX_DECOMPRESSED_BYTES` (`32 MiB`).
//! - Enforces host-scoped `allow_insecure_http_hosts` (empty by default; never a
//!   global TLS bypass) in both initial requests and redirects.
//! - Uses `If-None-Match` (`ETag`) conditional GET so HTTP `304` skips XML parse.
//! - Archives changed frames via `OpenFrameSink` as `(OpenLicense::CcBy4, "xml", ...)`.
//! - On IPv6/connectivity errors, marks `siri_degraded = true` and clears the SIRI
//!   overlay once stale (or never succeeded).

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use rtr_core::{EpochSec, FeedId, OpenLicense, OpenPayload};
use rtr_ingest::eu_xml::decode_siri_et_into_overlay;
use rtr_ingest::http::{
    DEFAULT_SIRI_MAX_BYTES, DEFAULT_SIRI_MAX_DECOMPRESSED_BYTES, DEFAULT_SIRI_REQUEST_TIMEOUT,
    HttpConditionalFetcher, HttpFeedConfig, HttpFetchError, HttpFetchOutcome,
};
use rtr_ingest::{HealthCounters, StationCrosswalk, TieredStopResolver, TripMatcher};
use rtr_serve::{AppState, AuditEvent, RefreshOutcome};
use rtr_timetable::Timetable;

use crate::control::{OpenFrameMeta, OpenFrameSink};
use crate::http_rt::redact_url_for_log;

pub const DEFAULT_SIRI_FEED_ID: &str = "siri_hasaname";
const DEFAULT_USER_AGENT: &str = concat!("resilient-transit-router/", env!("CARGO_PKG_VERSION"));

/// Runtime configuration for [`SiriRtSource`].
#[derive(Debug, Clone)]
pub struct SiriRtConfig {
    pub feed_id: String,
    pub url: String,
    pub allow_insecure_http_hosts: Vec<String>,
    pub stations_file: Option<PathBuf>,
    pub stations_csv_file: Option<PathBuf>,
    pub etag_file: Option<PathBuf>,
    pub poll: Duration,
    pub request_timeout: Duration,
    pub max_bytes: usize,
    pub max_decompressed_bytes: usize,
}

impl SiriRtConfig {
    pub fn new(url: impl Into<String>, poll: Duration) -> Self {
        Self {
            feed_id: DEFAULT_SIRI_FEED_ID.to_string(),
            url: url.into(),
            allow_insecure_http_hosts: Vec::new(),
            stations_file: None,
            stations_csv_file: None,
            etag_file: None,
            poll: poll.max(Duration::from_secs(1)),
            request_timeout: DEFAULT_SIRI_REQUEST_TIMEOUT,
            max_bytes: DEFAULT_SIRI_MAX_BYTES,
            max_decompressed_bytes: DEFAULT_SIRI_MAX_DECOMPRESSED_BYTES,
        }
    }
}

/// Raw SIRI-ET XML frame returned on HTTP `200 OK`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiriRtFrame {
    pub bytes: Vec<u8>,
    pub fetched_ts: EpochSec,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
}

struct SiriRtInner {
    fetcher: HttpConditionalFetcher,
    rt: Option<tokio::runtime::Runtime>,
    crosswalk: StationCrosswalk,
    cached_epoch: Option<u64>,
    resolver: Option<TieredStopResolver>,
    matcher: Option<TripMatcher>,
    lane_health: Option<HealthCounters>,
}

impl Drop for SiriRtInner {
    fn drop(&mut self) {
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

/// Conditional-GET SIRI-ET source feeding `World::publish_siri_overlay`.
pub struct SiriRtSource {
    feed_id: String,
    redacted_url: String,
    poll: Duration,
    inner: Mutex<SiriRtInner>,
}

impl std::fmt::Debug for SiriRtSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SiriRtSource")
            .field("feed_id", &self.feed_id)
            .field("url", &self.redacted_url)
            .finish_non_exhaustive()
    }
}

impl SiriRtSource {
    pub fn new(cfg: SiriRtConfig) -> Result<Self, String> {
        let mut crosswalk = match cfg.stations_file.as_deref() {
            Some(path) if path.is_file() => StationCrosswalk::load_hubs_json_file(path)
                .map_err(|e| format!("failed to load SIRI stations catalog: {e}"))?,
            Some(path) => {
                tracing::warn!(
                    path = %path.display(),
                    "SIRI stations catalog not found; geo fallback limited to timetable metadata"
                );
                StationCrosswalk::empty()
            }
            None => StationCrosswalk::empty(),
        };
        if let Some(csv_path) = cfg.stations_csv_file.as_deref() {
            if csv_path.is_file() {
                match crosswalk.load_stations_csv_db_id(csv_path) {
                    Ok(loaded) => {
                        tracing::info!(
                            path = %csv_path.display(),
                            loaded_stations = loaded,
                            "loaded stations.csv (db_id join) into SIRI crosswalk"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            path = %csv_path.display(),
                            error = %e,
                            "failed to load stations.csv into SIRI crosswalk; continuing with hubs catalog"
                        );
                    }
                }
            } else {
                tracing::debug!(
                    path = %csv_path.display(),
                    "optional stations.csv not present for SIRI crosswalk"
                );
            }
        }

        let redacted_url = redact_url_for_log(&cfg.url);
        let mut http_cfg = HttpFeedConfig::new(cfg.url.trim(), DEFAULT_USER_AGENT)
            .with_request_timeout(cfg.request_timeout)
            .with_max_bytes(cfg.max_bytes)
            .with_max_decompressed_bytes(cfg.max_decompressed_bytes);
        if !cfg.allow_insecure_http_hosts.is_empty() {
            http_cfg = http_cfg.with_allow_insecure_http_hosts(cfg.allow_insecure_http_hosts);
        }

        let mut fetcher = HttpConditionalFetcher::new(http_cfg).map_err(|e| e.to_string())?;
        if let Some(etag_path) = cfg.etag_file {
            fetcher = fetcher
                .with_state_path(etag_path)
                .map_err(|e| e.to_string())?;
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .map_err(|e| format!("failed to build SIRI RT runtime: {e}"))?;

        Ok(Self {
            feed_id: cfg.feed_id,
            redacted_url,
            poll: cfg.poll.max(Duration::from_secs(1)),
            inner: Mutex::new(SiriRtInner {
                fetcher,
                rt: Some(rt),
                crosswalk,
                cached_epoch: None,
                resolver: None,
                matcher: None,
                lane_health: None,
            }),
        })
    }

    pub fn feed_id(&self) -> &str {
        &self.feed_id
    }

    pub fn redacted_url(&self) -> &str {
        &self.redacted_url
    }

    pub fn poll_interval(&self) -> Duration {
        self.poll
    }

    /// Executes one blocking conditional-GET SIRI-ET fetch, returning `Ok(None)` on `304`.
    pub fn fetch_frame(&self) -> Result<Option<SiriRtFrame>, HttpFetchError> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let SiriRtInner { fetcher, rt, .. } = &mut *guard;
        let runtime = rt.as_ref().ok_or_else(|| HttpFetchError::InvalidConfig {
            reason: "SIRI RT runtime already shut down".to_string(),
        })?;
        match runtime.block_on(fetcher.fetch())? {
            HttpFetchOutcome::NotModified { status, .. } => {
                tracing::debug!(
                    feed_id = %self.feed_id,
                    status,
                    "SIRI-ET feed not modified; keeping existing overlay"
                );
                Ok(None)
            }
            HttpFetchOutcome::Body {
                bytes,
                fetched_ts,
                etag,
                last_modified,
                ..
            } => Ok(Some(SiriRtFrame {
                bytes,
                fetched_ts,
                etag,
                last_modified,
            })),
        }
    }

    fn apply_frame_blocking(
        &self,
        state: &AppState,
        frame: &SiriRtFrame,
        epoch: u64,
        tt: &Timetable,
        observer: Option<&dyn OpenFrameSink>,
    ) -> Result<RefreshOutcome, String> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let inner = &mut *guard;
        rebuild_indexes_if_needed(inner, epoch, tt);
        let Some(resolver) = inner.resolver.as_ref() else {
            return Err("SIRI stop resolver unavailable".to_string());
        };
        let Some(matcher) = inner.matcher.as_ref() else {
            return Err("SIRI trip matcher unavailable".to_string());
        };

        let feed_id = FeedId::new(&self.feed_id).map_err(|e| e.to_string())?;
        // Maintain strictly lane-local HealthCounters so sibling feeds are never
        // copied into `lanes.siri` and cannot resurrect cleared lanes.
        let health = inner
            .lane_health
            .get_or_insert_with(|| HealthCounters::new(state.config.rt_freeze_threshold_sec));
        let prev_hash = health
            .feed_state(&feed_id)
            .map(|s| s.last_payload_sha256.clone());
        if let Some(today) = rtr_serve::berlin_date(frame.fetched_ts) {
            health.reset_daily_counters_if_new_day(&today.format("%Y-%m-%d").to_string());
        }
        let tentative_gen = state.world.current_overlay_generation().saturating_add(1);

        let decoded = decode_siri_et_into_overlay(
            &frame.bytes,
            feed_id,
            frame.fetched_ts,
            tt,
            &inner.crosswalk,
            resolver,
            matcher,
            health,
            tentative_gen,
        )
        .map_err(|e| e.to_string())?
        .into_inner();
        let health_snapshot = health.clone();

        let changed = prev_hash.as_deref() != Some(decoded.content_sha256.as_str());
        let entity_count = decoded.stats.journey_count;
        let matched_trips = decoded.stats.matched_trips;
        tracing::info!(
            feed_id = %self.feed_id,
            changed,
            journeys = decoded.stats.journey_count,
            calls = decoded.stats.call_count,
            matched_trips = decoded.stats.matched_trips,
            matched_calls = decoded.stats.matched_calls,
            unmatched_journeys = decoded.stats.unmatched_journeys,
            unmatched_calls = decoded.stats.unmatched_calls,
            foreign_calls_skipped = decoded.stats.foreign_calls_skipped,
            cancelled_trips = decoded.stats.cancelled_trips,
            platform_swaps = decoded.stats.platform_swaps,
            extra_calls = decoded.stats.extra_calls,
            "decoded SIRI-ET XML frame"
        );

        let header_ts_sec = decoded
            .overlay
            .feed_meta
            .first()
            .and_then(|m| m.feed_timestamp)
            .map(EpochSec::get);
        let Some(generation) = state.world.publish_siri_overlay_with_meta(
            epoch,
            OpenPayload::new(OpenLicense::CcBy4, decoded.overlay),
            health_snapshot,
            changed,
            Some(matched_trips),
            Some(frame.fetched_ts.get()),
        ) else {
            return Err("discarded: timetable reloaded during SIRI decode".to_string());
        };

        if changed {
            if let Some(obs) = observer {
                obs.on_open_frame_with_meta(
                    &self.feed_id,
                    OpenLicense::CcBy4,
                    "xml",
                    &frame.bytes,
                    frame.fetched_ts,
                    OpenFrameMeta {
                        etag: frame.etag.clone(),
                        last_modified: frame.last_modified.clone(),
                        header_ts_sec,
                    },
                );
            }
            state.notify_world_updated();
        }
        Ok(RefreshOutcome {
            changed,
            entity_count,
            matched_trips,
            overlay_generation: generation,
        })
    }

    pub fn poll_once_blocking(
        &self,
        state: &AppState,
        observer: Option<&dyn OpenFrameSink>,
    ) -> Result<Option<RefreshOutcome>, String> {
        let epoch = state.world.epoch();
        if epoch & 1 == 1 {
            return Err("timetable swap in flight".to_string());
        }
        let tt = state
            .world
            .timetable()
            .ok_or_else(|| "timetable not loaded".to_string())?;
        state.world.record_siri_request();
        let frame = match self.fetch_frame() {
            Ok(Some(f)) => f,
            Ok(None) => return Ok(None),
            Err(err) => {
                state.world.record_siri_error();
                if err.is_connectivity_or_ipv6_error() {
                    handle_siri_connectivity_degrade(state);
                }
                return Err(err.to_string());
            }
        };
        match self.apply_frame_blocking(state, &frame, epoch, &tt, observer) {
            Ok(outcome) => Ok(Some(outcome)),
            Err(msg) => {
                state.world.record_siri_error();
                Err(msg)
            }
        }
    }
}

fn handle_siri_connectivity_degrade(state: &AppState) {
    state.world.set_siri_degraded(true);
    let last_ok = state.world.rt_sources_snapshot().siri_last_success_ts;
    let now = state.now().get();
    let stale =
        last_ok <= 0 || now.saturating_sub(last_ok) > state.config.rt_freeze_threshold_sec.max(1);
    if stale {
        tracing::warn!(
            last_success_ts = last_ok,
            "SIRI-ET connectivity/IPv6 error and feed stale; clearing SIRI overlay"
        );
        state.world.clear_siri_overlay();
    }
}

fn rebuild_indexes_if_needed(inner: &mut SiriRtInner, epoch: u64, tt: &Timetable) {
    if inner.cached_epoch == Some(epoch) && inner.resolver.is_some() && inner.matcher.is_some() {
        return;
    }
    inner.resolver = Some(TieredStopResolver::build(tt, &inner.crosswalk));
    inner.matcher = Some(TripMatcher::build(tt));
    inner.cached_epoch = Some(epoch);
}

/// Runs one SIRI-ET poll on `spawn_blocking` and emits audit events.
pub async fn refresh_siri_once(
    state: &Arc<AppState>,
    source: &Arc<SiriRtSource>,
    observer: Option<&Arc<dyn OpenFrameSink>>,
) -> Result<Option<RefreshOutcome>, String> {
    let st = Arc::clone(state);
    let src = Arc::clone(source);
    let obs = observer.cloned();
    let result = tokio::task::spawn_blocking(move || src.poll_once_blocking(&st, obs.as_deref()))
        .await
        .map_err(|e| format!("siri task failed: {e}"))
        .and_then(|r| r);
    match &result {
        Ok(Some(o)) => {
            state.audit.emit(AuditEvent::RefreshApplied {
                changed: o.changed,
                entity_count: o.entity_count,
                matched_trips: o.matched_trips,
                overlay_generation: o.overlay_generation,
            });
        }
        Ok(None) => {}
        Err(reason) => {
            state.audit.emit(AuditEvent::RefreshFailed {
                reason: reason.clone(),
            });
        }
    }
    result
}

/// Background conditional-GET polling loop for SIRI-ET feeds.
pub async fn run_siri_refresh_loop(
    state: Arc<AppState>,
    source: Arc<SiriRtSource>,
    observer: Option<Arc<dyn OpenFrameSink>>,
) {
    let mut interval = tokio::time::interval(source.poll_interval().max(Duration::from_secs(1)));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        interval.tick().await;
        if let Err(reason) = refresh_siri_once(&state, &source, observer.as_ref()).await {
            tracing::warn!(
                feed_id = %source.feed_id(),
                url = %source.redacted_url(),
                %reason,
                "SIRI-ET RT refresh failed"
            );
        }
    }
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
    use rtr_core::{Clock, ClusterEpoch, LevelTag, RouteId, SchedEpoch, StopId, TripId, TzId};
    use rtr_serve::{AuditBus, ServeConfig};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    struct FixedClock(AtomicI64);

    impl Clock for FixedClock {
        fn now_epoch_sec(&self) -> EpochSec {
            EpochSec::new(self.0.load(Ordering::SeqCst))
        }
    }

    struct RecordingSink {
        count: AtomicUsize,
        seen: Mutex<Vec<(String, OpenLicense, &'static str)>>,
    }

    impl OpenFrameSink for RecordingSink {
        fn on_open_frame(
            &self,
            feed_id: &str,
            license: OpenLicense,
            fmt: &'static str,
            _raw_bytes: &[u8],
            _fetched_ts: EpochSec,
        ) {
            self.count.fetch_add(1, Ordering::SeqCst);
            self.seen
                .lock()
                .unwrap()
                .push((feed_id.to_string(), license, fmt));
        }
    }

    fn siri_sample_timetable() -> (Timetable, i64) {
        let base_ts = NaiveDate::from_ymd_opt(2026, 12, 23)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        // Opaque gtfs.de-style stop IDs (no IFOPT/EVA, no platform_code)
        let s1 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("3mnt").unwrap(),
                name: "Frankfurt (Main) Hbf".into(),
                lat: 50.1071,
                lon: 8.6638,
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
                feed: fv,
                id: StopId::new("2ok").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5586,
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
                feed: fv,
                id: RouteId::new("R1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 41".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: d,
            short_name: "ICE 41".into(),
            headsign: "München".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(base_ts),
                        dep: SchedEpoch::from_utc(base_ts),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(base_ts + 3600),
                        dep: SchedEpoch::from_utc(base_ts + 3600),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        (b.build().unwrap(), base_ts)
    }

    #[test]
    fn rejects_non_loopback_http_unless_host_allowlisted() {
        let err = SiriRtSource::new(SiriRtConfig::new(
            "http://siri.example.org/et.xml",
            Duration::from_secs(60),
        ))
        .unwrap_err();
        assert!(
            err.contains("insecure") || err.contains("HTTP"),
            "got: {err}"
        );

        let mut cfg = SiriRtConfig::new("http://siri.example.org/et.xml", Duration::from_secs(60));
        cfg.allow_insecure_http_hosts = vec!["siri.example.org".to_string()];
        assert!(SiriRtSource::new(cfg).is_ok());
    }

    #[tokio::test]
    async fn siri_poll_200_304_publishes_cc_by_4_and_archives_xml() {
        let xml = r#"<Siri version="2.0"><ServiceDelivery><ResponseTimestamp>2026-12-23T12:01:00Z</ResponseTimestamp><EstimatedTimetableDelivery><EstimatedJourneyVersionFrame><EstimatedVehicleJourney><ProductCategoryRef>ICE</ProductCategoryRef><PublishedLineName>ICE 41</PublishedLineName><IsCompleteStopSequence>false</IsCompleteStopSequence><EstimatedCalls><EstimatedCall><StopPointRef>de:06412:10_G</StopPointRef><AimedDepartureTime>2026-12-23T12:00:00Z</AimedDepartureTime><ExpectedDepartureTime>2026-12-23T12:04:00Z</ExpectedDepartureTime><DeparturePlatformName>9</DeparturePlatformName></EstimatedCall></EstimatedCalls></EstimatedVehicleJourney></EstimatedJourneyVersionFrame></EstimatedTimetableDelivery></ServiceDelivery></Siri>"#;
        let xml_bytes = xml.as_bytes().to_vec();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for step in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut saw_inm = false;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap();
                    if line.to_ascii_lowercase().starts_with("if-none-match:") {
                        saw_inm = line.contains("\"siri-v1\"");
                    }
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                if step == 0 {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nETag: \"siri-v1\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        xml_bytes.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&xml_bytes);
                } else {
                    assert!(saw_inm, "expected If-None-Match on second poll");
                    let head = "HTTP/1.1 304 Not Modified\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(head.as_bytes());
                }
                let _ = stream.flush();
            }
        });

        let (tt, base_ts) = siri_sample_timetable();
        let hubs_path = std::env::temp_dir().join(format!(
            "rtr_siri_rt_hubs_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(
            &hubs_path,
            r#"{"hubs":[{"eva":"8000105","name":"Frankfurt(Main)Hbf","lat":50.1071,"lon":8.6638,"tier":1,"hub_key":"frankfurt_hbf","ifopt_prefix":"de:06412:10"}]}"#,
        )
        .unwrap();

        let clock: Arc<dyn Clock> = Arc::new(FixedClock(AtomicI64::new(base_ts)));
        let (audit, audit_task) = AuditBus::spawn(16, Arc::clone(&clock), None);
        let state = AppState::new(
            ServeConfig {
                allow_no_forecast: true,
                rt_siri_url: Some(format!("http://{addr}/siri.xml")),
                ..ServeConfig::default()
            },
            clock,
            audit,
            None,
        )
        .unwrap();
        state.world.install_timetable(Arc::new(tt));

        let mut cfg = SiriRtConfig::new(format!("http://{addr}/siri.xml"), Duration::from_secs(60));
        cfg.stations_file = Some(hubs_path.clone());
        let source = Arc::new(SiriRtSource::new(cfg).unwrap());
        let sink = Arc::new(RecordingSink {
            count: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
        });
        let sink_dyn: Arc<dyn OpenFrameSink> = sink.clone();

        let out1 = refresh_siri_once(&state, &source, Some(&sink_dyn))
            .await
            .unwrap()
            .expect("200 OK outcome");
        assert!(out1.changed);
        assert_eq!(out1.matched_trips, 1);
        assert_eq!(sink.count.load(Ordering::SeqCst), 1);
        {
            let seen = sink.seen.lock().unwrap();
            assert_eq!(seen[0], ("siri_hasaname".into(), OpenLicense::CcBy4, "xml"));
        }
        assert!(state.world.rt_siri_configured());
        assert!(!state.world.rt_sources_snapshot().siri_degraded);
        assert!(!state.world.open_overlay().contains_commercial_gated());

        let out2 = refresh_siri_once(&state, &source, Some(&sink_dyn))
            .await
            .unwrap();
        assert!(out2.is_none());
        assert_eq!(sink.count.load(Ordering::SeqCst), 1);

        // Connectivity degrade marks siri_degraded and clears stale overlay.
        state.world.set_siri_stats(1, base_ts - 10_000);
        handle_siri_connectivity_degrade(&state);
        assert!(state.world.rt_sources_snapshot().siri_degraded);
        assert_eq!(state.world.rt_sources_snapshot().siri_matched_trips, 0);
        assert!(state.world.open_overlay().trips.is_empty());

        tokio::task::spawn_blocking(move || drop(source))
            .await
            .unwrap();
        server.join().unwrap();
        let _ = std::fs::remove_file(&hubs_path);
        drop(state);
        audit_task.abort();
        let _ = audit_task.await;
    }
}
