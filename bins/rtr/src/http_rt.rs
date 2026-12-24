//! Conditional-GET HTTP/HTTPS GTFS-RT polling (`#[cfg(feature = "control")]`).
//!
//! Wraps `rtr_ingest::HttpConditionalFetcher` (rustls only) with a lightweight
//! current-thread Tokio runtime so blocking polls execute cleanly inside
//! `tokio::task::spawn_blocking` without stalling the main executor or
//! `RoutingPool`, and never panic if dropped inside an async context.
//!
//! Anti-stale / anti-freeze contract:
//! - On `304 Not Modified`, returns `Ok(None)`: existing `Arc<RtOverlay>`,
//!   `overlay_generation`, and `last_entity_change_ts` stay untouched (zero
//!   protobuf re-decode, zero `RefreshFailed` audit events or failure counts).
//! - On `200 OK`, returns `Ok(Some(HttpRtFrame { .. }))` with the precomputed
//!   SHA-256 hex digest so `last_entity_change_ts` stays pinned to payload
//!   content hashes (catching frozen HTTP `200` feeds).

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use rtr_core::{EpochSec, FeedId, OpenLicense};
use rtr_ingest::{
    HealthCounters, HttpConditionalFetcher, HttpFeedConfig, HttpFetchOutcome,
    decode_gtfs_rt_into_overlay_with_license,
};
use rtr_serve::{AppState, AuditEvent, RefreshOutcome};

use crate::control::{OpenFrameMeta, OpenFrameSink};

const DEFAULT_USER_AGENT: &str = concat!("resilient-transit-router/", env!("CARGO_PKG_VERSION"));

/// Raw GTFS-RT protobuf frame returned on HTTP `200 OK`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRtFrame {
    pub feed_id: String,
    pub bytes: Vec<u8>,
    pub sha256_hex: String,
    pub fetched_ts: EpochSec,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
}

#[derive(Debug)]
struct HttpRtInner {
    fetcher: HttpConditionalFetcher,
    rt: Option<tokio::runtime::Runtime>,
}

impl Drop for HttpRtInner {
    fn drop(&mut self) {
        // Avoid panicking if HttpRtSource is dropped on a Tokio worker thread
        // (e.g. after aborting/awaiting the refresh task on shutdown).
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

/// Conditional-GET GTFS-RT frame source backed by `rtr_ingest::HttpConditionalFetcher`.
pub struct HttpRtSource {
    feed_id: String,
    redacted_url: String,
    inner: Mutex<HttpRtInner>,
}

impl std::fmt::Debug for HttpRtSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpRtSource")
            .field("feed_id", &self.feed_id)
            .field("url", &self.redacted_url)
            .finish_non_exhaustive()
    }
}

impl HttpRtSource {
    /// Builds a source with production defaults (HTTPS enforced for all
    /// non-loopback URLs including redirects; plaintext HTTP allowed only for
    /// loopback hosts; 64 MiB cap; retry/backoff on `429`/`5xx`).
    #[cfg(test)]
    pub fn new(
        feed_id: impl Into<String>,
        url: impl Into<String>,
        etag_file: Option<PathBuf>,
    ) -> Result<Self, String> {
        Self::new_with_fallbacks(feed_id, url, Vec::new(), etag_file)
    }

    /// Builds a source with primary URL and ordered failover fallback URLs.
    #[cfg(test)]
    pub fn new_with_fallbacks(
        feed_id: impl Into<String>,
        url: impl Into<String>,
        fallback_urls: Vec<String>,
        etag_file: Option<PathBuf>,
    ) -> Result<Self, String> {
        Self::new_with_options(feed_id, url, fallback_urls, etag_file, None, None)
    }

    /// Builds a source with primary URL, ordered failover fallback URLs,
    /// optional persistent `ETag`/`Last-Modified` state file, and optional
    /// mTLS client certificate + private key paths (applied to primary only).
    pub fn new_with_options(
        feed_id: impl Into<String>,
        url: impl Into<String>,
        fallback_urls: Vec<String>,
        etag_file: Option<PathBuf>,
        client_cert: Option<PathBuf>,
        client_key: Option<PathBuf>,
    ) -> Result<Self, String> {
        let mut config = HttpFeedConfig::new(url, DEFAULT_USER_AGENT);
        if !fallback_urls.is_empty() {
            config = config.with_fallback_urls(fallback_urls);
        }
        match (client_cert, client_key) {
            (Some(cert), Some(key)) => {
                config = config.with_client_identity(cert, key);
            }
            (Some(_), None) => return Err("rt_client_cert requires rt_client_key".to_string()),
            (None, Some(_)) => return Err("rt_client_key requires rt_client_cert".to_string()),
            (None, None) => {}
        }
        Self::with_config(feed_id, config, etag_file)
    }

    /// Builds a source with an explicit [`HttpFeedConfig`] and optional
    /// persistent `ETag`/`Last-Modified` state file.
    pub fn with_config(
        feed_id: impl Into<String>,
        config: HttpFeedConfig,
        etag_file: Option<PathBuf>,
    ) -> Result<Self, String> {
        let redacted_url = redact_url_for_log(&config.url);
        let mut fetcher = HttpConditionalFetcher::new(config).map_err(|e| e.to_string())?;
        if let Some(path) = etag_file {
            fetcher = fetcher.with_state_path(path).map_err(|e| e.to_string())?;
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .map_err(|e| format!("failed to build HTTP RT runtime: {e}"))?;
        Ok(Self {
            feed_id: feed_id.into(),
            redacted_url,
            inner: Mutex::new(HttpRtInner {
                fetcher,
                rt: Some(rt),
            }),
        })
    }

    pub fn feed_id(&self) -> &str {
        &self.feed_id
    }

    pub fn redacted_url(&self) -> &str {
        &self.redacted_url
    }

    /// Executes one blocking conditional-GET fetch.
    ///
    /// Returns `Ok(None)` on `304 Not Modified`, `Ok(Some(frame))` on `200 OK`,
    /// or `Err(reason)` when the request fails after retries.
    pub fn fetch_frame(&self) -> Result<Option<HttpRtFrame>, String> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let HttpRtInner { fetcher, rt } = &mut *guard;
        let runtime = rt
            .as_ref()
            .ok_or_else(|| "HTTP RT runtime already shut down".to_string())?;
        let outcome = runtime
            .block_on(fetcher.fetch())
            .map_err(|e| e.to_string())?;
        match outcome {
            HttpFetchOutcome::NotModified {
                status,
                etag,
                last_modified,
                ..
            } => {
                tracing::debug!(
                    feed_id = %self.feed_id,
                    status,
                    etag = ?etag,
                    last_modified = ?last_modified,
                    "GTFS-RT feed not modified; keeping existing overlay"
                );
                Ok(None)
            }
            HttpFetchOutcome::Body {
                bytes,
                sha256_hex,
                fetched_ts,
                etag,
                last_modified,
                ..
            } => Ok(Some(HttpRtFrame {
                feed_id: self.feed_id.clone(),
                bytes,
                sha256_hex,
                fetched_ts,
                etag,
                last_modified,
            })),
        }
    }
}

/// Strips userinfo, query string, and fragment before logging feed URLs so API
/// keys in query parameters never hit logs.
pub fn redact_url_for_log(raw: &str) -> String {
    let no_frag = raw.split('#').next().unwrap_or(raw);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag);
    if let Some((scheme, rest)) = no_query.split_once("://") {
        let path_start = rest.find('/').unwrap_or(rest.len());
        let (authority, path) = rest.split_at(path_start);
        let host = authority
            .rsplit_once('@')
            .map_or(authority, |(_, after)| after);
        format!("{scheme}://{host}{path}")
    } else {
        no_query.to_string()
    }
}

fn apply_http_frame_blocking(
    state: &AppState,
    feed_id_str: &str,
    frame: &HttpRtFrame,
    epoch: u64,
    tt: &rtr_timetable::Timetable,
    observer: Option<&dyn OpenFrameSink>,
) -> Result<RefreshOutcome, String> {
    let fetched_ts = frame.fetched_ts;
    let feed_id = FeedId::new(feed_id_str).map_err(|e| e.to_string())?;
    let mut health: HealthCounters = (*state.world.health()).clone();
    let prev_hash = health
        .feed_state(&feed_id)
        .map(|s| s.last_payload_sha256.clone());
    let tentative_gen = state.world.current_overlay_generation().saturating_add(1);
    let overlay = decode_gtfs_rt_into_overlay_with_license(
        &frame.bytes,
        feed_id,
        fetched_ts,
        tt,
        &mut health,
        tentative_gen,
        OpenLicense::CcBySa4,
    )
    .map_err(|e| e.to_string())?;
    if let Some(today) = rtr_serve::berlin_date(fetched_ts) {
        health.reset_daily_counters_if_new_day(&today.format("%Y-%m-%d").to_string());
    }
    health.update_from_overlay(tt, &overlay, fetched_ts);
    let changed = prev_hash.as_deref() != Some(frame.sha256_hex.as_str());
    let entity_count: u64 = overlay.feed_meta.iter().map(|m| m.entity_count).sum();
    let matched_trips: u64 = overlay.feed_meta.iter().map(|m| m.matched_trips).sum();
    let unmatched_ratio = if entity_count > 0 {
        Some(entity_count.saturating_sub(matched_trips) as f64 / entity_count as f64)
    } else {
        None
    };
    let header_ts_sec = overlay
        .feed_meta
        .iter()
        .find(|m| m.feed_id.as_str() == feed_id_str)
        .and_then(|m| m.feed_timestamp)
        .map(EpochSec::get);
    let Some(generation) = state.world.publish_overlay_with_meta(
        epoch,
        overlay,
        health,
        changed,
        Some(unmatched_ratio),
    ) else {
        return Err("discarded: timetable reloaded during decode".to_string());
    };
    if changed {
        if let Some(obs) = observer {
            obs.on_open_frame_with_meta(
                feed_id_str,
                OpenLicense::CcBySa4,
                "pb",
                &frame.bytes,
                fetched_ts,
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

fn refresh_http_blocking(
    state: &AppState,
    source: &HttpRtSource,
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
    let Some(frame) = source.fetch_frame()? else {
        return Ok(None);
    };
    apply_http_frame_blocking(state, source.feed_id(), &frame, epoch, &tt, observer).map(Some)
}

/// Runs one conditional-GET refresh on the blocking pool and records stats and
/// audit events. Returns `Ok(None)` on `304 Not Modified`.
pub async fn refresh_http_once(
    state: &Arc<AppState>,
    source: &Arc<HttpRtSource>,
    observer: Option<&Arc<dyn OpenFrameSink>>,
) -> Result<Option<RefreshOutcome>, String> {
    state.refresh.begin_run();
    state.emit_world_event();
    let st = Arc::clone(state);
    let src = Arc::clone(source);
    let obs = observer.cloned();
    let result =
        tokio::task::spawn_blocking(move || refresh_http_blocking(&st, &src, obs.as_deref()))
            .await
            .map_err(|e| format!("refresh task failed: {e}"))
            .and_then(|r| r);
    match &result {
        Ok(Some(o)) => {
            state
                .refresh
                .finish_run(if o.changed { "updated" } else { "no_change" });
            state.audit.emit(AuditEvent::RefreshApplied {
                changed: o.changed,
                entity_count: o.entity_count,
                matched_trips: o.matched_trips,
                overlay_generation: o.overlay_generation,
            });
        }
        Ok(None) => {
            state.refresh.finish_run("no_change");
        }
        Err(reason) => {
            state.refresh.record_failure();
            state.refresh.finish_run("failed");
            state.audit.emit(AuditEvent::RefreshFailed {
                reason: reason.clone(),
            });
        }
    }
    state.emit_world_event();
    result
}

/// Poll + coalesced-trigger loop for conditional-GET HTTP GTFS-RT feeds.
pub async fn run_http_refresh_loop(
    state: Arc<AppState>,
    source: Arc<HttpRtSource>,
    poll: Duration,
    observer: Option<Arc<dyn OpenFrameSink>>,
) {
    let mut interval = tokio::time::interval(poll.max(Duration::from_secs(1)));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = interval.tick() => {}
            () = state.refresh.notified() => {}
        }
        if let Err(reason) = refresh_http_once(&state, &source, observer.as_ref()).await {
            tracing::warn!(
                feed_id = %source.feed_id(),
                url = %source.redacted_url(),
                %reason,
                "HTTP GTFS-RT refresh failed"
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
    use rtr_core::{
        Clock, ClusterEpoch, LevelTag, OpenLicense, RouteId, SchedEpoch, StopId, TripId, TzId,
    };
    use rtr_serve::{AuditBus, ServeConfig};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, Timetable, TimetableBuilder,
        TransferPolicy,
    };
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    struct TestClock(AtomicI64);

    impl TestClock {
        fn new(ts: i64) -> Self {
            Self(AtomicI64::new(ts))
        }

        fn set(&self, ts: i64) {
            self.0.store(ts, Ordering::SeqCst);
        }
    }

    impl Clock for TestClock {
        fn now_epoch_sec(&self) -> EpochSec {
            EpochSec::new(self.0.load(Ordering::SeqCst))
        }
    }

    struct CountingObserver {
        count: AtomicUsize,
        seen: Mutex<Vec<(String, OpenLicense, &'static str, EpochSec)>>,
    }

    impl CountingObserver {
        fn new() -> Self {
            Self {
                count: AtomicUsize::new(0),
                seen: Mutex::new(Vec::new()),
            }
        }
    }

    impl OpenFrameSink for CountingObserver {
        fn on_open_frame(
            &self,
            feed_id: &str,
            license: OpenLicense,
            fmt: &'static str,
            _raw_bytes: &[u8],
            fetched_ts: EpochSec,
        ) {
            self.count.fetch_add(1, Ordering::SeqCst);
            self.seen
                .lock()
                .unwrap()
                .push((feed_id.to_string(), license, fmt, fetched_ts));
        }
    }

    fn pb_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn pb_tag(field: u64, wire: u64, out: &mut Vec<u8>) {
        pb_varint((field << 3) | wire, out);
    }

    fn pb_bytes(field: u64, data: &[u8], out: &mut Vec<u8>) {
        pb_tag(field, 2, out);
        pb_varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }

    fn pb_str(field: u64, s: &str, out: &mut Vec<u8>) {
        pb_bytes(field, s.as_bytes(), out);
    }

    fn pb_uint64(field: u64, v: u64, out: &mut Vec<u8>) {
        pb_tag(field, 0, out);
        pb_varint(v, out);
    }

    fn pb_int32(field: u64, v: i32, out: &mut Vec<u8>) {
        pb_tag(field, 0, out);
        pb_varint((v as i64) as u64, out);
    }

    /// Hand-encodes a valid GTFS-RT v2 `FeedMessage` with one `TripUpdate`.
    fn encode_trip_delay_pb(trip_id: &str, start_date: &str, ts: u64, delay_sec: i32) -> Vec<u8> {
        let mut header = Vec::new();
        pb_str(1, "2.0", &mut header);
        pb_uint64(3, ts, &mut header);

        let mut trip = Vec::new();
        pb_str(1, trip_id, &mut trip);
        pb_str(3, start_date, &mut trip);

        let mut trip_update = Vec::new();
        pb_bytes(1, &trip, &mut trip_update);
        pb_uint64(4, ts, &mut trip_update);
        pb_int32(5, delay_sec, &mut trip_update);

        let mut entity = Vec::new();
        pb_str(1, "e1", &mut entity);
        pb_bytes(3, &trip_update, &mut entity);

        let mut msg = Vec::new();
        pb_bytes(1, &header, &mut msg);
        pb_bytes(2, &entity, &mut msg);
        msg
    }

    fn synthetic_timetable() -> Timetable {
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
        let s1 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S1").unwrap(),
                name: "S1".into(),
                lat: 50.107,
                lon: 8.663,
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
                id: StopId::new("S2").unwrap(),
                name: "S2".into(),
                lat: 48.140,
                lon: 11.558,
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
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: d,
            short_name: "ICE 41".into(),
            headsign: "MUC".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_797_930_000),
                        dep: SchedEpoch::from_utc(1_797_930_000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_797_940_000),
                        dep: SchedEpoch::from_utc(1_797_940_000),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.build().unwrap()
    }

    struct ScriptedResponse {
        status: &'static str,
        headers: Vec<(&'static str, String)>,
        body: Vec<u8>,
    }

    #[derive(Debug, Clone)]
    struct RecordedReq {
        if_none_match: Option<String>,
        if_modified_since: Option<String>,
    }

    fn spawn_scripted_server(
        responses: Vec<ScriptedResponse>,
    ) -> (
        String,
        Arc<Mutex<Vec<RecordedReq>>>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let rec_clone = Arc::clone(&recorded);
        let handle = std::thread::spawn(move || {
            for resp in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut if_none_match = None;
                let mut if_modified_since = None;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap();
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("if-none-match:") {
                        let _ = v;
                        if_none_match = line.split_once(':').map(|(_, val)| val.trim().to_string());
                    } else if lower.starts_with("if-modified-since:") {
                        if_modified_since =
                            line.split_once(':').map(|(_, val)| val.trim().to_string());
                    }
                }
                rec_clone.lock().unwrap().push(RecordedReq {
                    if_none_match,
                    if_modified_since,
                });
                let mut head = format!(
                    "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    resp.status,
                    resp.body.len()
                );
                for (k, v) in resp.headers {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
                head.push_str("\r\n");
                let _ = stream.write_all(head.as_bytes());
                if !resp.body.is_empty() {
                    let _ = stream.write_all(&resp.body);
                }
                let _ = stream.flush();
            }
        });
        (format!("http://{addr}/rt.pb"), recorded, handle)
    }

    fn temp_etag_path(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "rtr_http_rt_test_{tag}_{}_{nanos}.json",
            std::process::id()
        ))
    }

    #[test]
    fn rejects_non_loopback_plaintext_http_and_redacts_secrets() {
        let err = HttpRtSource::new("gtfs_rt", "http://example.com/feed.pb", None).unwrap_err();
        assert!(
            err.contains("insecure") || err.contains("HTTP"),
            "got: {err}"
        );

        let ok = HttpRtSource::new("gtfs_rt", "https://example.com/feed.pb?key=secret", None);
        assert!(ok.is_ok());
        assert_eq!(ok.unwrap().redacted_url(), "https://example.com/feed.pb");
        assert_eq!(
            redact_url_for_log("https://user:pass@host.example/a/b?token=xyz#frag"),
            "https://host.example/a/b"
        );
    }

    #[tokio::test]
    async fn http_rt_sequence_200_304_500_backoff_200_and_persisted_etag() {
        let pb_v1 = encode_trip_delay_pb("T1", "20261222", 1_797_930_100, 180);
        let pb_v2 = encode_trip_delay_pb("T1", "20261222", 1_797_930_200, 300);
        let lm1 = "Tue, 22 Dec 2026 10:00:00 GMT".to_string();
        let lm2 = "Tue, 22 Dec 2026 10:05:00 GMT".to_string();

        let (url, recorded, server) = spawn_scripted_server(vec![
            // 1. Initial 200 OK
            ScriptedResponse {
                status: "200 OK",
                headers: vec![("ETag", "\"v1\"".into()), ("Last-Modified", lm1.clone())],
                body: pb_v1.clone(),
            },
            // 2. 304 Not Modified (must send If-None-Match + If-Modified-Since)
            ScriptedResponse {
                status: "304 Not Modified",
                headers: vec![],
                body: Vec::new(),
            },
            // 3. 500 -> backoff retry
            ScriptedResponse {
                status: "500 Internal Server Error",
                headers: vec![],
                body: b"boom".to_vec(),
            },
            // 4. Recovered 200 OK with v2
            ScriptedResponse {
                status: "200 OK",
                headers: vec![("ETag", "\"v2\"".into()), ("Last-Modified", lm2.clone())],
                body: pb_v2.clone(),
            },
            // 5-6. Exhausted 500 (max_retries = 1)
            ScriptedResponse {
                status: "500 Internal Server Error",
                headers: vec![],
                body: b"down-1".to_vec(),
            },
            ScriptedResponse {
                status: "500 Internal Server Error",
                headers: vec![],
                body: b"down-2".to_vec(),
            },
            // 7. Reloaded source with persisted etag file receives 304
            ScriptedResponse {
                status: "304 Not Modified",
                headers: vec![],
                body: Vec::new(),
            },
        ]);

        let etag_path = temp_etag_path("seq");
        let clock = Arc::new(TestClock::new(1_797_930_100));
        let clock_dyn: Arc<dyn Clock> = clock.clone();
        let (audit, audit_task) = AuditBus::spawn(64, Arc::clone(&clock_dyn), None);
        let config = ServeConfig {
            require_rt: true,
            allow_no_forecast: true,
            ..ServeConfig::default()
        };
        let state = AppState::new(config, clock_dyn, audit, None).unwrap();
        state
            .world
            .install_timetable(Arc::new(synthetic_timetable()));
        let observer = Arc::new(CountingObserver::new());
        let obs_dyn: Arc<dyn OpenFrameSink> = observer.clone();

        let mut feed_cfg = HttpFeedConfig::new(&url, DEFAULT_USER_AGENT);
        feed_cfg.max_retries = 1;
        feed_cfg.base_backoff = Duration::from_millis(15);
        // Distinct feed_id vs state.config.rt_feed_id proves source.feed_id() is used.
        let source = Arc::new(
            HttpRtSource::with_config("delfi_rt", feed_cfg, Some(etag_path.clone())).unwrap(),
        );

        // Step 1: 200 OK
        let (seq1, _) = state.refresh.trigger_with_seq();
        let out1 = refresh_http_once(&state, &source, Some(&obs_dyn))
            .await
            .unwrap()
            .expect("200 should yield outcome");
        assert_eq!(state.refresh.lifecycle().last_refresh_seq, seq1);
        assert_eq!(state.refresh.lifecycle().last_refresh_outcome, "updated");
        assert!(!state.refresh.lifecycle().in_flight);
        assert!(out1.changed);
        assert_eq!(out1.entity_count, 1);
        assert_eq!(out1.matched_trips, 1);
        assert_eq!(observer.count.load(Ordering::SeqCst), 1);
        let ov1 = state.world.overlay();
        let fid = FeedId::new("delfi_rt").unwrap();
        let fs1 = state.world.health().feed_state(&fid).cloned().unwrap();
        // frame.fetched_ts (real wall clock from HttpConditionalFetcher) is used, NOT TestClock.
        assert_ne!(fs1.last_entity_change_ts, EpochSec::new(1_797_930_100));
        assert_eq!(fs1.last_entity_change_ts, ov1.feed_meta[0].last_fetched_ts);
        {
            let seen = observer.seen.lock().unwrap();
            assert_eq!(seen[0].0, "delfi_rt");
            assert_eq!(seen[0].1, OpenLicense::CcBySa4);
            assert_eq!(seen[0].2, "pb");
            assert_eq!(seen[0].3, ov1.feed_meta[0].last_fetched_ts);
        }
        assert!(etag_path.exists());

        // Step 2: 304 Not Modified keeps overlay Arc & last_entity_change_ts untouched
        clock.set(1_797_930_160);
        let (seq2, _) = state.refresh.trigger_with_seq();
        let out2 = refresh_http_once(&state, &source, Some(&obs_dyn))
            .await
            .unwrap();
        assert!(out2.is_none());
        assert_eq!(state.refresh.lifecycle().last_refresh_seq, seq2);
        assert_eq!(state.refresh.lifecycle().last_refresh_outcome, "no_change");
        assert!(!state.refresh.lifecycle().in_flight);
        let ov2 = state.world.overlay();
        assert!(Arc::ptr_eq(&ov1, &ov2));
        assert_eq!(ov2.generation, ov1.generation);
        let fs2 = state.world.health().feed_state(&fid).cloned().unwrap();
        assert_eq!(fs2.last_entity_change_ts, fs1.last_entity_change_ts);
        assert_eq!(observer.count.load(Ordering::SeqCst), 1);
        assert_eq!(state.refresh.stats().failures, 0);

        // Step 3 -> 4: 500 backoff -> 200 OK v2
        clock.set(1_797_930_200);
        let out3 = refresh_http_once(&state, &source, Some(&obs_dyn))
            .await
            .unwrap()
            .expect("recovered 200 should yield outcome");
        assert!(out3.changed);
        assert!(out3.overlay_generation > ov1.generation);
        let ov3 = state.world.overlay();
        assert!(!Arc::ptr_eq(&ov2, &ov3));
        let fs3 = state.world.health().feed_state(&fid).cloned().unwrap();
        assert_eq!(fs3.last_entity_change_ts, ov3.feed_meta[0].last_fetched_ts);
        assert!(fs3.last_entity_change_ts >= fs1.last_entity_change_ts);
        assert_eq!(observer.count.load(Ordering::SeqCst), 2);
        assert_eq!(state.refresh.stats().failures, 0);

        // Step 5 -> 6: exhausted 500 increments failures and leaves overlay intact
        let (seq4, _) = state.refresh.trigger_with_seq();
        let err = refresh_http_once(&state, &source, Some(&obs_dyn))
            .await
            .unwrap_err();
        assert!(err.contains("500"), "got: {err}");
        assert_eq!(state.refresh.lifecycle().last_refresh_seq, seq4);
        assert_eq!(state.refresh.lifecycle().last_refresh_outcome, "failed");
        assert!(!state.refresh.lifecycle().in_flight);
        assert!(Arc::ptr_eq(&ov3, &state.world.overlay()));
        assert_eq!(state.refresh.stats().runs, 4);
        assert_eq!(state.refresh.stats().failures, 1);

        // Step 7: fresh source reloads persisted ETag v2 and gets 304 (run on
        // spawn_blocking, matching production refresh loop contract).
        let mut reload_cfg = HttpFeedConfig::new(&url, DEFAULT_USER_AGENT);
        reload_cfg.max_retries = 0;
        let reloaded =
            HttpRtSource::with_config("gtfs_rt", reload_cfg, Some(etag_path.clone())).unwrap();
        let (reloaded, step7) = tokio::task::spawn_blocking(move || {
            let res = reloaded.fetch_frame();
            (reloaded, res)
        })
        .await
        .unwrap();
        assert!(step7.unwrap().is_none());

        // Dropping both sources inside #[tokio::test] must not panic.
        drop(reloaded);
        drop(source);

        server.join().unwrap();
        let reqs = recorded.lock().unwrap().clone();
        assert_eq!(reqs.len(), 7);
        assert_eq!(reqs[0].if_none_match, None);
        assert_eq!(reqs[1].if_none_match.as_deref(), Some("\"v1\""));
        assert_eq!(reqs[1].if_modified_since.as_deref(), Some(lm1.as_str()));
        assert_eq!(reqs[2].if_none_match.as_deref(), Some("\"v1\""));
        assert_eq!(reqs[3].if_none_match.as_deref(), Some("\"v1\""));
        assert_eq!(reqs[6].if_none_match.as_deref(), Some("\"v2\""));
        assert_eq!(reqs[6].if_modified_since.as_deref(), Some(lm2.as_str()));

        // Audit bus should have emitted exactly 2 RefreshApplied + 1 RefreshFailed
        // (304 Not Modified emits neither).
        assert_eq!(state.audit.stats().emitted, 3);
        drop(state);
        audit_task.abort();
        let _ = audit_task.await;
        let _ = std::fs::remove_file(&etag_path);
    }

    fn encode_empty_feed_pb(ts: u64) -> Vec<u8> {
        let mut header = Vec::new();
        pb_str(1, "2.0", &mut header);
        pb_uint64(3, ts, &mut header);

        let mut msg = Vec::new();
        pb_bytes(1, &header, &mut msg);
        msg
    }

    #[tokio::test]
    async fn http_rt_resets_daily_counters_at_berlin_midnight_and_updates_unmatched_ratio() {
        let day1_ts = chrono::NaiveDate::from_ymd_opt(2026, 12, 22)
            .unwrap()
            .and_hms_opt(22, 55, 0) // 23:55 CET (Europe/Berlin)
            .unwrap()
            .and_utc()
            .timestamp();
        let same_berlin_day_ts = day1_ts + 4 * 60; // 23:59 CET
        let next_berlin_day_ts = day1_ts + 6 * 60; // 00:01 CET on 2026-12-23 (still 23:01 UTC Dec 22)
        let next_berlin_day_matched_ts = next_berlin_day_ts + 60;
        let next_berlin_day_empty_ts = next_berlin_day_ts + 120;

        let pb_matched_delayed = encode_trip_delay_pb("T1", "20261222", day1_ts as u64, 180);
        let pb_unmatched_same_day =
            encode_trip_delay_pb("UNKNOWN_1", "20261222", same_berlin_day_ts as u64, 120);
        let pb_unmatched_next_day =
            encode_trip_delay_pb("UNKNOWN_2", "20261223", next_berlin_day_ts as u64, 120);
        let pb_matched_ontime =
            encode_trip_delay_pb("T1", "20261222", next_berlin_day_matched_ts as u64, 0);
        let pb_empty = encode_empty_feed_pb(next_berlin_day_empty_ts as u64);

        let clock = Arc::new(TestClock::new(day1_ts));
        let clock_dyn: Arc<dyn Clock> = clock.clone();
        let (audit, audit_task) = AuditBus::spawn(32, Arc::clone(&clock_dyn), None);
        let config = ServeConfig {
            require_rt: true,
            allow_no_forecast: true,
            ..ServeConfig::default()
        };
        let state = AppState::new(config, clock_dyn, audit, None).unwrap();
        let tt = Arc::new(synthetic_timetable());
        state.world.install_timetable(Arc::clone(&tt));
        let epoch = state.world.epoch();

        assert_eq!(state.world.rt_unmatched_ratio(), None);

        let mk_frame = |bytes: Vec<u8>, ts: i64, sha: &str| HttpRtFrame {
            feed_id: "gtfs_rt".to_string(),
            bytes,
            sha256_hex: sha.to_string(),
            fetched_ts: EpochSec::new(ts),
            etag: None,
            last_modified: None,
        };

        // 1. 2026-12-22 23:55 CET: matched delayed trip initializes day key and ratio 0.0
        apply_http_frame_blocking(
            &state,
            "gtfs_rt",
            &mk_frame(pb_matched_delayed, day1_ts, "s1"),
            epoch,
            &tt,
            None,
        )
        .unwrap();
        {
            let health = state.world.health();
            assert_eq!(health.service_day_key(), Some("2026-12-22"));
            assert_eq!(health.cumulative_delayed_today(), 1);
        }
        assert_eq!(state.world.rt_unmatched_ratio(), Some(0.0));

        // 2. 2026-12-22 23:59 CET: unmatched trip retains daily count, updates ratio to 1.0
        apply_http_frame_blocking(
            &state,
            "gtfs_rt",
            &mk_frame(pb_unmatched_same_day, same_berlin_day_ts, "s2"),
            epoch,
            &tt,
            None,
        )
        .unwrap();
        {
            let health = state.world.health();
            assert_eq!(health.service_day_key(), Some("2026-12-22"));
            assert_eq!(health.cumulative_delayed_today(), 1);
        }
        assert_eq!(state.world.rt_unmatched_ratio(), Some(1.0));

        // 3. 2026-12-23 00:01 CET (still 2026-12-22 UTC): daily counter resets
        apply_http_frame_blocking(
            &state,
            "gtfs_rt",
            &mk_frame(pb_unmatched_next_day, next_berlin_day_ts, "s3"),
            epoch,
            &tt,
            None,
        )
        .unwrap();
        {
            let health = state.world.health();
            assert_eq!(health.service_day_key(), Some("2026-12-23"));
            assert_eq!(health.cumulative_delayed_today(), 0);
        }
        assert_eq!(state.world.rt_unmatched_ratio(), Some(1.0));

        // 4. 2026-12-23 00:02 CET: matched on-time trip keeps count 0 and sets ratio 0.0
        apply_http_frame_blocking(
            &state,
            "gtfs_rt",
            &mk_frame(pb_matched_ontime, next_berlin_day_matched_ts, "s4"),
            epoch,
            &tt,
            None,
        )
        .unwrap();
        {
            let health = state.world.health();
            assert_eq!(health.service_day_key(), Some("2026-12-23"));
            assert_eq!(health.cumulative_delayed_today(), 0);
        }
        assert_eq!(state.world.rt_unmatched_ratio(), Some(0.0));

        // 5. 2026-12-23 00:03 CET: empty feed sets ratio to None
        apply_http_frame_blocking(
            &state,
            "gtfs_rt",
            &mk_frame(pb_empty, next_berlin_day_empty_ts, "s5"),
            epoch,
            &tt,
            None,
        )
        .unwrap();
        assert_eq!(state.world.rt_unmatched_ratio(), None);

        drop(state);
        audit_task.abort();
        let _ = audit_task.await;
    }
}
