//! Shared integration-test fixtures: synthetic timetable, manual clock,
//! ephemeral `127.0.0.1:0` servers and a dependency-free HTTP/1.1 client.
//!
//! NEVER binds `:8080` / `:8082` / `:8090`; every listener is port `0`.

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use chrono::NaiveDate;
use prost::Message;
use rtr_core::{
    AgencyId, Clock, ClusterEpoch, ClusterId, EpochSec, FactorVec, FeedId, JourneyUidV2, LevelTag,
    OpenLicense, OperatorUid, RouteId, SchedEpoch, StopId, StudentNu, TripId, TzId,
};
use rtr_ingest::{
    FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor, TripUpdate,
};
use rtr_routing::{
    ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource, NUM_DELAY_BINS,
    StopEventForecast, TimetableRtView, TimetableView,
};
use rtr_serve::{
    AppState, AuditBus, AuditReceiver, ForecastSnapshot, ReloadSource, ServeConfig, ServerHandle,
    spawn_servers,
};
use rtr_timetable::{
    LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopTime, Timetable, TimetableBuilder,
    TransferPolicy,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// `2026-12-22 00:00:00 UTC`.
pub const BASE_DAY_UTC: i64 = 1_797_897_600;

pub fn at(h: i64, m: i64) -> i64 {
    BASE_DAY_UTC + h * 3600 + m * 60
}

fn st(arr: i64, dep: i64, seq: u32, pickup: bool, drop_off: bool) -> StopTime {
    StopTime {
        arr: SchedEpoch::from_utc(arr),
        dep: SchedEpoch::from_utc(dep),
        seq,
        pickup,
        drop_off,
    }
}

pub struct ManualClock(AtomicI64);

impl ManualClock {
    pub fn new(now: i64) -> Self {
        Self(AtomicI64::new(now))
    }
    pub fn set(&self, now: i64) {
        self.0.store(now, Ordering::SeqCst);
    }
    pub fn advance(&self, secs: i64) {
        self.0.fetch_add(secs, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now_epoch_sec(&self) -> EpochSec {
        EpochSec::new(self.0.load(Ordering::SeqCst))
    }
}

/// FRA(2or8) -> MUC(11vv): ICE 22 11:20-14:40, ICE 11 11:50-15:16, RE 70 11:30-16:00.
pub fn build_timetable() -> Timetable {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "ab".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
        feed,
        id: StopId::new(id).unwrap(),
        name: name.to_string(),
        lat,
        lon,
        kind: LocationKind::Platform,
        parent_id: None,
        tz: tz.clone(),
        level: LevelTag::Surface,
        platform_code: None,
        global_ref: None,
    };
    let fra = b
        .add_stop(stop("2or8", "Frankfurt(Main)Hbf", 50.1071, 8.6638))
        .unwrap();
    let muc = b
        .add_stop(stop("11vv", "München Hbf", 48.1402, 11.5583))
        .unwrap();
    let op = OperatorUid::from_parts(
        &FeedId::new("fv_free").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let mut add_line = |id: &str, short: &str, class: &str, rtype: u16, ld: bool| {
        b.add_line(RawLine {
            feed,
            id: RouteId::new(id).unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: short.to_string(),
            long_name: short.to_string(),
            route_type: rtype,
            service_class: class.to_string(),
            is_long_distance: ld,
        })
        .unwrap()
    };
    let ice22 = add_line("ice22", "ICE 22", "ICE", 101, true);
    let ice11 = add_line("ice11", "ICE 11", "ICE", 101, true);
    let re70 = add_line("re70", "RE 70", "RE", 106, false);
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    for (line, tid, name, dep, arr) in [
        (ice22, "t_ice22", "ICE 22", at(11, 20), at(14, 40)),
        (ice11, "t_ice11", "ICE 11", at(11, 50), at(15, 16)),
        (re70, "t_re70", "RE 70", at(11, 30), at(16, 0)),
    ] {
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new(tid).unwrap(),
            service_date: date,
            short_name: name.to_string(),
            headsign: "München Hbf".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (fra, st(dep, dep, 1, true, false)),
                (muc, st(arr, arr, 2, false, true)),
            ],
        });
    }
    b.build().unwrap()
}

/// `A(aaaa) --t_in 10:00-10:30--> HUB(hubb) --{t_out1 10:38, t_out2 11:08, t_out3 11:38}--> C(cccc)`;
/// every outbound train arrives at C 60 min after its departure from the hub. One planned transfer
/// (8 min gap) with two catchable fallbacks 30 / 60 min later.
pub fn build_transfer_timetable() -> Timetable {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "ab".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
        feed,
        id: StopId::new(id).unwrap(),
        name: name.to_string(),
        lat,
        lon,
        kind: LocationKind::Platform,
        parent_id: None,
        tz: tz.clone(),
        level: LevelTag::Surface,
        platform_code: None,
        global_ref: None,
    };
    let a = b.add_stop(stop("aaaa", "Alpha", 49.0, 8.0)).unwrap();
    let hub = b.add_stop(stop("hubb", "Hub", 49.5, 8.4)).unwrap();
    let c = b.add_stop(stop("cccc", "Gamma", 50.0, 9.0)).unwrap();
    let op = OperatorUid::from_parts(
        &FeedId::new("fv_free").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let mut add_line = |id: &str, short: &str| {
        b.add_line(RawLine {
            feed,
            id: RouteId::new(id).unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: short.to_string(),
            long_name: short.to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap()
    };
    let l_in = add_line("in", "ICE 1");
    let l_out = add_line("out", "ICE 2");
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    for (line, tid, name, from, to, dep, arr) in [
        (l_in, "t_in", "ICE 1", a, hub, at(10, 0), at(10, 30)),
        (l_out, "t_out1", "ICE 2", hub, c, at(10, 38), at(11, 38)),
        (l_out, "t_out2", "ICE 2", hub, c, at(11, 8), at(12, 8)),
        (l_out, "t_out3", "ICE 2", hub, c, at(11, 38), at(12, 38)),
    ] {
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new(tid).unwrap(),
            service_date: date,
            short_name: name.to_string(),
            headsign: "Gamma".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (from, st(dep, dep, 1, true, false)),
                (to, st(arr, arr, 2, false, true)),
            ],
        });
    }
    b.build().unwrap()
}

pub fn juid_of(tt: &Timetable, gtfs_trip: &str) -> JourneyUidV2 {
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let idx = tt.trip_idx(&TripId::new(gtfs_trip).unwrap(), date).unwrap();
    let rt = RtOverlay::empty();
    let view = TimetableRtView::new(tt, &rt);
    view.trip_meta(idx.0).unwrap().journey_uid
}

pub fn stop_forecast(p_cancel: f64, p_gt15: f64, exp_min: f64, p95_min: f64) -> StopEventForecast {
    let mut pmf = [0.0f32; NUM_DELAY_BINS];
    pmf[0] = (1.0 - p_gt15) as f32;
    pmf[8] = p_gt15 as f32;
    StopEventForecast::from_factor_vec_with_stats(
        p_cancel,
        p_gt15,
        p_gt15,
        exp_min,
        exp_min,
        exp_min + 2.0,
        exp_min + 5.0,
        p95_min,
        p95_min + 3.0,
        pmf,
        None,
        FactorVec::zero(),
    )
}

/// Forecast for every ICE 22 / ICE 11 / RE 70 alight event.
pub fn forecast_source(
    tt: &Timetable,
    generated_at: Option<i64>,
    p_gt15: f64,
    exp_min: f64,
    bundle: &str,
) -> InMemoryForecastSource {
    let mut src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: generated_at.map(EpochSec::new),
        bundle_sha256: Some(bundle.to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    });
    for trip in ["t_ice22", "t_ice11", "t_re70"] {
        src.insert(
            juid_of(tt, trip),
            2,
            stop_forecast(0.01, p_gt15, exp_min, exp_min + 8.0),
        );
    }
    src
}

pub fn snapshot_of(
    state: &AppState,
    label: &str,
    src: InMemoryForecastSource,
) -> Arc<ForecastSnapshot> {
    Arc::new(ForecastSnapshot::new(
        state.world.next_forecast_generation(),
        state.now(),
        label,
        Arc::new(src),
    ))
}

pub fn install_forecast(state: &AppState, src: InMemoryForecastSource) {
    let snap = snapshot_of(state, "champion", src);
    state.world.forecast_slot().store(snap);
}

/// Encodes a GTFS-RT frame delaying `trip_id` by `delay_sec` at both stops.
pub fn rt_frame(trip_id: &str, delay_sec: i32, header_ts: i64) -> Vec<u8> {
    let ev = |d: i32| {
        Some(StopTimeEvent {
            delay: Some(d),
            time: None,
            uncertainty: None,
        })
    };
    let stu = |seq: u32| StopTimeUpdate {
        stop_sequence: Some(seq),
        arrival: ev(delay_sec),
        departure: ev(delay_sec),
        stop_id: None,
        schedule_relationship: None,
    };
    FeedMessage {
        header: FeedHeader {
            gtfs_realtime_version: "2.0".to_string(),
            incrementality: None,
            timestamp: Some(u64::try_from(header_ts).unwrap()),
        },
        entity: vec![FeedEntity {
            id: format!("e-{trip_id}"),
            is_deleted: None,
            trip_update: Some(TripUpdate {
                trip: TripDescriptor {
                    trip_id: Some(trip_id.to_string()),
                    start_time: None,
                    start_date: Some("20261222".to_string()),
                    schedule_relationship: None,
                    route_id: None,
                },
                stop_time_update: vec![stu(1), stu(2)],
                timestamp: Some(u64::try_from(header_ts).unwrap()),
                delay: None,
            }),
        }],
    }
    .encode_to_vec()
}

pub struct TempDir(pub PathBuf);

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "rtr-serve-{tag}-{}-{nanos}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub struct HarnessOpts {
    pub load_timetable: bool,
    pub config: ServeConfig,
    pub reload_source: Option<ReloadSource>,
    pub audit_capacity: usize,
    /// Keep the audit receiver but never drain it (bounded-bus tests).
    pub audit_undrained: bool,
    pub audit_jsonl: Option<PathBuf>,
}

impl Default for HarnessOpts {
    fn default() -> Self {
        Self {
            load_timetable: true,
            config: ServeConfig::default(),
            reload_source: None,
            audit_capacity: 256,
            audit_undrained: false,
            audit_jsonl: None,
        }
    }
}

pub struct Harness {
    pub state: Arc<AppState>,
    pub clock: Arc<ManualClock>,
    pub public: SocketAddr,
    pub admin: SocketAddr,
    pub fra: Option<ClusterId>,
    pub muc: Option<ClusterId>,
    pub dir: TempDir,
    pub held_audit_rx: Option<AuditReceiver>,
    server: Option<ServerHandle>,
}

impl Harness {
    pub async fn start(opts: HarnessOpts) -> Self {
        let clock = Arc::new(ManualClock::new(at(9, 0)));
        let dyn_clock: Arc<dyn Clock> = clock.clone();
        let mut held = None;
        let audit = if opts.audit_undrained {
            let (bus, rx) = AuditBus::new(opts.audit_capacity, Arc::clone(&dyn_clock));
            held = Some(rx);
            bus
        } else {
            AuditBus::spawn(
                opts.audit_capacity,
                Arc::clone(&dyn_clock),
                opts.audit_jsonl.clone(),
            )
            .0
        };
        let state = AppState::new(opts.config, dyn_clock, audit, opts.reload_source).unwrap();
        let (mut fra, mut muc) = (None, None);
        if opts.load_timetable {
            let tt = build_timetable();
            fra = tt.cluster_id_of(tt.stop_idx_str("2or8").unwrap()).cloned();
            muc = tt.cluster_id_of(tt.stop_idx_str("11vv").unwrap()).cloned();
            state.world.install_timetable(Arc::new(tt));
        }
        let loopback: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let server = spawn_servers(Arc::clone(&state), loopback, Some(loopback))
            .await
            .unwrap();
        assert!(server.public_addr.ip().is_loopback());
        assert_ne!(server.public_addr.port(), 8080);
        Self {
            state,
            clock,
            public: server.public_addr,
            admin: server.admin_addr.unwrap(),
            fra,
            muc,
            dir: TempDir::new("harness"),
            held_audit_rx: held,
            server: Some(server),
        }
    }

    pub async fn default() -> Self {
        Self::start(HarnessOpts::default()).await
    }

    pub async fn stop(mut self) {
        if let Some(s) = self.server.take() {
            s.shutdown().await;
        }
    }

    pub fn tt(&self) -> Arc<Timetable> {
        self.state.world.timetable().unwrap()
    }

    pub fn route_path(&self, extra: &str) -> String {
        format!(
            "/api/route?from=2or8&to=11vv&min_dep={}&max_dep={}{extra}",
            at(10, 0),
            at(13, 0)
        )
    }

    pub async fn get(&self, path: &str) -> Resp {
        http(self.public, "GET", path, None, &[]).await
    }

    pub async fn admin_get(&self, path: &str) -> Resp {
        http(self.admin, "GET", path, None, &[]).await
    }
}

pub struct Resp {
    pub status: u16,
    pub headers: HashMap<String, String>,
    pub body: String,
}

impl Resp {
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("body is not JSON ({e}): {}", self.body))
    }
}

fn dechunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = body.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&body[..pos]).unwrap().trim();
        let size = usize::from_str_radix(size_str.split(';').next().unwrap(), 16).unwrap();
        body = &body[pos + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&body[..size]);
        body = &body[size + 2..];
    }
    out
}

pub async fn http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    extra: &[(&str, &str)],
) -> Resp {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or("");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if body.is_some() || method == "POST" {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    for (k, v) in extra {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(payload);
    // The server may answer (e.g. 413) and close before the body is consumed.
    let _ = stream.write_all(req.as_bytes()).await;
    let mut buf = Vec::new();
    let _ = stream.read_to_end(&mut buf).await;
    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("malformed HTTP response: {}", String::from_utf8_lossy(&buf)));
    let head = std::str::from_utf8(&buf[..split]).unwrap();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let headers: HashMap<String, String> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let raw_body = &buf[split + 4..];
    let body_bytes = if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.contains("chunked"))
    {
        dechunk(raw_body)
    } else {
        raw_body.to_vec()
    };
    Resp {
        status,
        headers,
        body: String::from_utf8_lossy(&body_bytes).into_owned(),
    }
}
