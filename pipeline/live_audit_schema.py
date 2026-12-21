"""SQLite WAL schema and persistence helpers for the live-audit and offline-replay system.

Provides:
- `open_audit_db`: WAL-mode SQLite connection (`synchronous=NORMAL`, `foreign_keys=ON`,
  `busy_timeout=15000`).
- `init_schema`: Idempotent DDL for collector runs, content-deduped frames,
  tracked queries/itineraries, itinerary/leg/transfer snapshots, 4-tier settled
  outcomes, fingerprinted anomalies (1 open incident per fingerprint, 6h cooldown,
  24h exemplar cap), and anomaly exemplars.
- `compute_engine_build_id` & `compute_anomaly_fingerprint`.
- Clean upsert and query helpers for `live_audit_collector.py`,
  `live_audit_report.py`, and `offline_frame_replay.py`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/live/eval_audit.sqlite")

SETTLED_TIERS: tuple[str, ...] = (
    "T1_SETTLED_POST_ARR",
    "T2_LAST_SEEN_NEAR_ARR",
    "T3_CANCELED_OR_SKIPPED",
    "T4_RIGHT_CENSORED_MISSING",
)

OB_MATCH_STATUSES: tuple[str, ...] = (
    "unique",
    "disambiguated",
    "ambiguous",
    "no_eva",
    "not_polled",
    "unmatched",
)

DEFAULT_ANOMALY_COOLDOWN_SEC = 6 * 3600
DEFAULT_EXEMPLAR_WINDOW_SEC = 24 * 3600
DEFAULT_MAX_EXEMPLARS_24H = 3


@dataclass(frozen=True)
class AnomalyUpsertResult:
    """Outcome of upserting a fingerprinted anomaly."""

    anomaly_id: int
    fingerprint: str
    is_new: bool
    cooldown_active: bool
    should_pin_exemplar: bool
    occurrence_count: int
    exemplar_count_24h: int


def open_audit_db(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    init: bool = True,
    timeout_sec: float = 15.0,
) -> sqlite3.Connection:
    """Open a SQLite connection configured for concurrent WAL audit access."""
    path_str = str(db_path)
    if path_str != ":memory:" and not path_str.startswith("file:"):
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str, timeout=timeout_sec)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute(f"PRAGMA busy_timeout={int(max(1, timeout_sec * 1000))};")
    if init:
        init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create all live-audit tables and indexes idempotently."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS collector_runs (
            run_id TEXT PRIMARY KEY,
            started_ts INTEGER NOT NULL,
            ended_ts INTEGER,
            base_url TEXT NOT NULL,
            engine_git_sha TEXT NOT NULL DEFAULT '',
            engine_build_id TEXT NOT NULL,
            rtrp_model_tag TEXT NOT NULL DEFAULT '',
            openboards_active INTEGER NOT NULL DEFAULT 0,
            ticks_completed INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'running',
            notes_json TEXT
        );

        CREATE TABLE IF NOT EXISTS frames (
            frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT REFERENCES collector_runs(run_id) ON DELETE SET NULL,
            captured_ts INTEGER NOT NULL,
            service_date TEXT NOT NULL,
            feed_timestamp INTEGER NOT NULL DEFAULT -1,
            pb_sha256 TEXT NOT NULL DEFAULT '',
            rtrp_snapshot_ts INTEGER NOT NULL DEFAULT -1,
            rtrp_sha256 TEXT NOT NULL DEFAULT '',
            frame_split INTEGER NOT NULL DEFAULT 0,
            pb_total_entities INTEGER,
            pb_trip_updates INTEGER,
            pb_canceled_trips INTEGER,
            pb_skipped_stops INTEGER,
            eng_total_entities INTEGER,
            eng_matched_trips INTEGER,
            eng_delayed_trips INTEGER,
            eng_canceled_trips INTEGER,
            rtrp_n_trips INTEGER,
            rtrp_n_events INTEGER,
            rtrp_leg_coverage_pct REAL,
            overlay_source TEXT,
            pb_vault_path TEXT,
            rtrp_vault_path TEXT,
            overlay_vault_path TEXT,
            ob_vault_path TEXT,
            vault_bytes INTEGER NOT NULL DEFAULT 0,
            is_pinned INTEGER NOT NULL DEFAULT 0,
            pin_reason TEXT,
            UNIQUE(feed_timestamp, pb_sha256, rtrp_snapshot_ts, rtrp_sha256)
        );
        CREATE INDEX IF NOT EXISTS idx_frames_date_ts ON frames(service_date, captured_ts);
        CREATE INDEX IF NOT EXISTS idx_frames_pinned ON frames(is_pinned, captured_ts);

        CREATE TABLE IF NOT EXISTS tracked_queries (
            query_id TEXT PRIMARY KEY,
            origin_name TEXT NOT NULL,
            dest_name TEXT NOT NULL,
            sampling_stratum TEXT NOT NULL,
            ht_weight REAL NOT NULL DEFAULT 1.0,
            service_date TEXT NOT NULL,
            min_dep TEXT NOT NULL,
            max_dep TEXT NOT NULL,
            mode TEXT NOT NULL DEFAULT 'flex',
            risk_profile TEXT NOT NULL DEFAULT 'balanced',
            walk_pace TEXT NOT NULL DEFAULT 'normal',
            walk_offset_min INTEGER NOT NULL DEFAULT 0,
            params_json TEXT,
            created_ts INTEGER NOT NULL,
            active INTEGER NOT NULL DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS idx_queries_stratum_date
            ON tracked_queries(sampling_stratum, service_date, active);

        CREATE TABLE IF NOT EXISTS tracked_itineraries (
            itinerary_key TEXT PRIMARY KEY,
            query_id TEXT NOT NULL REFERENCES tracked_queries(query_id) ON DELETE CASCADE,
            service_date TEXT NOT NULL,
            itinerary_id TEXT NOT NULL,
            dep_min INTEGER NOT NULL,
            scheduled_arr_min INTEGER NOT NULL,
            transfers INTEGER NOT NULL,
            legs_signature TEXT NOT NULL,
            first_seen_ts INTEGER NOT NULL,
            last_seen_ts INTEGER NOT NULL,
            UNIQUE(query_id, legs_signature)
        );
        CREATE INDEX IF NOT EXISTS idx_tracked_itin_date
            ON tracked_itineraries(service_date, scheduled_arr_min);

        CREATE TABLE IF NOT EXISTS itinerary_snapshots (
            itin_snap_id INTEGER PRIMARY KEY AUTOINCREMENT,
            frame_id INTEGER NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
            query_id TEXT NOT NULL REFERENCES tracked_queries(query_id) ON DELETE CASCADE,
            itinerary_key TEXT REFERENCES tracked_itineraries(itinerary_key) ON DELETE SET NULL,
            observed_ts INTEGER NOT NULL,
            http_status INTEGER NOT NULL,
            latency_ms REAL,
            frame_split INTEGER NOT NULL DEFAULT 0,
            is_best_tradeoff INTEGER NOT NULL DEFAULT 0,
            is_best_reliable INTEGER NOT NULL DEFAULT 0,
            is_best_mean INTEGER NOT NULL DEFAULT 0,
            is_best_cvar90 INTEGER NOT NULL DEFAULT 0,
            is_best_p90 INTEGER NOT NULL DEFAULT 0,
            is_canceled INTEGER NOT NULL DEFAULT 0,
            dep_min INTEGER,
            scheduled_arr_min INTEGER,
            effective_dep_min INTEGER,
            effective_arr_min INTEGER,
            transfers INTEGER,
            expected_delay_min REAL,
            p50_delay_min REAL,
            p90_delay_min REAL,
            cvar90_delay_min REAL,
            miss_prob REAL,
            cancel_prob REAL,
            score REAL,
            metrics_json TEXT,
            raw_itinerary_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_itin_snap_frame ON itinerary_snapshots(frame_id, query_id);
        CREATE INDEX IF NOT EXISTS idx_itin_snap_key ON itinerary_snapshots(itinerary_key, observed_ts);

        CREATE TABLE IF NOT EXISTS leg_snapshots (
            leg_snap_id INTEGER PRIMARY KEY AUTOINCREMENT,
            itin_snap_id INTEGER NOT NULL REFERENCES itinerary_snapshots(itin_snap_id) ON DELETE CASCADE,
            frame_id INTEGER NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
            query_id TEXT NOT NULL REFERENCES tracked_queries(query_id) ON DELETE CASCADE,
            service_date TEXT NOT NULL,
            leg_idx INTEGER NOT NULL,
            trip_id TEXT NOT NULL,
            raw_trip_id TEXT NOT NULL,
            route_short TEXT,
            train_cat TEXT,
            is_long_distance INTEGER NOT NULL DEFAULT 0,
            from_id TEXT NOT NULL,
            to_id TEXT NOT NULL,
            from_name TEXT,
            to_name TEXT,
            board_pos INTEGER,
            alight_pos INTEGER,
            board_gtfs_seq INTEGER,
            alight_gtfs_seq INTEGER,
            board_child_id TEXT,
            alight_child_id TEXT,
            board_eva TEXT,
            alight_eva TEXT,
            dep_min INTEGER NOT NULL,
            arr_min INTEGER NOT NULL,
            crosses_midnight INTEGER NOT NULL DEFAULT 0,
            horizon_min REAL,
            horizon_bucket TEXT,
            has_rtrp INTEGER NOT NULL DEFAULT 0,
            is_ml_forecast INTEGER NOT NULL DEFAULT 0,
            is_telemetry_missing INTEGER NOT NULL DEFAULT 0,
            est_dep_delay_min REAL,
            est_arr_delay_min REAL,
            est_p_delay_gt5 REAL,
            est_p_delay_gt15 REAL,
            est_p_cancel REAL,
            est_arr_pmf_json TEXT,
            eng_live_dep_delay_min REAL,
            eng_live_arr_delay_min REAL,
            eng_live_canceled INTEGER NOT NULL DEFAULT 0,
            trip_api_dep_delay_min REAL,
            trip_api_arr_delay_min REAL,
            trip_api_exp_dep_delay_min REAL,
            trip_api_exp_arr_delay_min REAL,
            trip_api_canceled INTEGER,
            raw_pb_signed_dep_delay_min REAL,
            raw_pb_signed_arr_delay_min REAL,
            raw_pb_clamped_dep_delay_min REAL,
            raw_pb_clamped_arr_delay_min REAL,
            raw_pb_trip_canceled INTEGER,
            raw_pb_all_stops_skipped INTEGER,
            raw_pb_board_stop_skipped INTEGER,
            raw_pb_alight_stop_skipped INTEGER,
            ob_dep_delay_min REAL,
            ob_arr_delay_min REAL,
            ob_dep_canceled INTEGER,
            ob_arr_canceled INTEGER,
            ob_dep_platform_planned TEXT,
            ob_dep_platform_actual TEXT,
            ob_arr_platform_planned TEXT,
            ob_arr_platform_actual TEXT,
            ob_dep_match_status TEXT NOT NULL DEFAULT 'not_polled',
            ob_arr_match_status TEXT NOT NULL DEFAULT 'not_polled',
            ob_updated_ts INTEGER,
            observed_ts INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_leg_snap_frame ON leg_snapshots(frame_id, trip_id);
        CREATE INDEX IF NOT EXISTS idx_leg_snap_trip ON leg_snapshots(service_date, raw_trip_id, observed_ts);
        CREATE INDEX IF NOT EXISTS idx_leg_snap_trip_alight ON leg_snapshots(service_date, raw_trip_id, alight_gtfs_seq, observed_ts);
        CREATE INDEX IF NOT EXISTS idx_leg_snap_trip_to_null ON leg_snapshots(service_date, raw_trip_id, to_id, observed_ts) WHERE alight_gtfs_seq IS NULL;
        CREATE INDEX IF NOT EXISTS idx_leg_snap_itin ON leg_snapshots(itin_snap_id);

        CREATE TABLE IF NOT EXISTS transfer_snapshots (
            transfer_snap_id INTEGER PRIMARY KEY AUTOINCREMENT,
            itin_snap_id INTEGER NOT NULL REFERENCES itinerary_snapshots(itin_snap_id) ON DELETE CASCADE,
            frame_id INTEGER NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
            transfer_idx INTEGER NOT NULL,
            station_id TEXT,
            station_name TEXT,
            from_trip_id TEXT,
            to_trip_id TEXT,
            sched_buffer_min INTEGER,
            walk_min INTEGER,
            floor_min INTEGER,
            est_miss_prob REAL,
            est_eff_buffer_min REAL,
            is_same_platform INTEGER NOT NULL DEFAULT 0,
            is_same_island INTEGER NOT NULL DEFAULT 0,
            p_platform_swap REAL,
            fallback_count INTEGER NOT NULL DEFAULT 0,
            raw_transfer_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_xfer_snap_itin ON transfer_snapshots(itin_snap_id);

        CREATE TABLE IF NOT EXISTS settled_leg_outcomes (
            settled_leg_id INTEGER PRIMARY KEY AUTOINCREMENT,
            leg_snap_id INTEGER NOT NULL UNIQUE REFERENCES leg_snapshots(leg_snap_id) ON DELETE CASCADE,
            frame_id INTEGER REFERENCES frames(frame_id) ON DELETE SET NULL,
            query_id TEXT NOT NULL REFERENCES tracked_queries(query_id) ON DELETE CASCADE,
            sampling_stratum TEXT NOT NULL,
            ht_weight REAL NOT NULL DEFAULT 1.0,
            service_date TEXT NOT NULL,
            trip_id TEXT NOT NULL,
            raw_trip_id TEXT NOT NULL,
            board_gtfs_seq INTEGER,
            alight_gtfs_seq INTEGER,
            horizon_bucket TEXT NOT NULL DEFAULT '',
            train_cat TEXT,
            has_rtrp INTEGER NOT NULL DEFAULT 0,
            est_arr_delay_min REAL,
            est_p_delay_gt5 REAL,
            est_p_delay_gt15 REAL,
            est_p_cancel REAL,
            est_arr_pmf_json TEXT,
            tier TEXT NOT NULL CHECK(tier IN (
                'T1_SETTLED_POST_ARR',
                'T2_LAST_SEEN_NEAR_ARR',
                'T3_CANCELED_OR_SKIPPED',
                'T4_RIGHT_CENSORED_MISSING'
            )),
            realized_dep_delay_min REAL,
            realized_arr_delay_min REAL,
            realized_canceled INTEGER NOT NULL DEFAULT 0,
            t2_staleness_min REAL,
            truth_source TEXT NOT NULL,
            settled_ts INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_settled_leg_dedup
            ON settled_leg_outcomes(service_date, trip_id, alight_gtfs_seq, horizon_bucket);
        CREATE INDEX IF NOT EXISTS idx_settled_leg_tier
            ON settled_leg_outcomes(tier, sampling_stratum);

        CREATE TABLE IF NOT EXISTS settled_itinerary_outcomes (
            settled_itin_id INTEGER PRIMARY KEY AUTOINCREMENT,
            itinerary_key TEXT NOT NULL UNIQUE REFERENCES tracked_itineraries(itinerary_key) ON DELETE CASCADE,
            query_id TEXT NOT NULL REFERENCES tracked_queries(query_id) ON DELETE CASCADE,
            service_date TEXT NOT NULL,
            sampling_stratum TEXT NOT NULL,
            ht_weight REAL NOT NULL DEFAULT 1.0,
            tier TEXT NOT NULL CHECK(tier IN (
                'T1_SETTLED_POST_ARR',
                'T2_LAST_SEEN_NEAR_ARR',
                'T3_CANCELED_OR_SKIPPED',
                'T4_RIGHT_CENSORED_MISSING'
            )),
            scheduled_arr_min INTEGER NOT NULL,
            realized_arr_min REAL,
            realized_delay_min REAL,
            realized_canceled INTEGER NOT NULL DEFAULT 0,
            missed_transfer_idx INTEGER,
            plan_b_feasible INTEGER,
            plan_b_arr_min REAL,
            plan_b_delay_min REAL,
            plan_b_trip_id TEXT,
            truth_source TEXT NOT NULL,
            t2_staleness_min REAL,
            settled_ts INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_settled_itin_tier
            ON settled_itinerary_outcomes(tier, sampling_stratum);

        CREATE TABLE IF NOT EXISTS anomalies (
            anomaly_id INTEGER PRIMARY KEY AUTOINCREMENT,
            fingerprint TEXT NOT NULL,
            detector TEXT NOT NULL,
            severity TEXT NOT NULL DEFAULT 'warn',
            status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open', 'closed', 'muted')),
            root_cause_bucket TEXT NOT NULL DEFAULT '',
            train_cat TEXT NOT NULL DEFAULT '',
            has_rtrp INTEGER NOT NULL DEFAULT 0,
            first_seen_ts INTEGER NOT NULL,
            last_seen_ts INTEGER NOT NULL,
            cooldown_until_ts INTEGER NOT NULL DEFAULT 0,
            occurrence_count INTEGER NOT NULL DEFAULT 1,
            exemplar_count_24h INTEGER NOT NULL DEFAULT 0,
            exemplar_window_start_ts INTEGER NOT NULL DEFAULT 0,
            latest_frame_id INTEGER REFERENCES frames(frame_id) ON DELETE SET NULL,
            latest_query_id TEXT,
            latest_trip_id TEXT,
            summary TEXT NOT NULL DEFAULT '',
            details_json TEXT,
            resolved_ts INTEGER
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_anomalies_open_fp
            ON anomalies(fingerprint) WHERE status = 'open';
        CREATE INDEX IF NOT EXISTS idx_anomalies_status_ts
            ON anomalies(status, last_seen_ts DESC);

        CREATE TABLE IF NOT EXISTS anomaly_exemplars (
            exemplar_id INTEGER PRIMARY KEY AUTOINCREMENT,
            anomaly_id INTEGER NOT NULL REFERENCES anomalies(anomaly_id) ON DELETE CASCADE,
            frame_id INTEGER NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
            created_ts INTEGER NOT NULL,
            UNIQUE(anomaly_id, frame_id)
        );
        """
    )
    # Idempotent migration for existing audit DBs predating ob_vault_path
    frame_cols = {r[1] for r in conn.execute("PRAGMA table_info(frames)").fetchall()}
    if "ob_vault_path" not in frame_cols:
        conn.execute("ALTER TABLE frames ADD COLUMN ob_vault_path TEXT")
    conn.commit()


def compute_engine_build_id(
    health: dict[str, Any] | None = None,
    binary_path: str | Path | None = None,
) -> str:
    """Compute a stable build identifier from `/api/health` metadata and optional binary mtime."""
    parts: list[str] = []
    if isinstance(health, dict):
        git_sha = str(health.get("git_sha") or "").strip()
        if git_sha and git_sha != "unknown":
            parts.append(f"git={git_sha}")
        schema_keys = ",".join(sorted(str(k) for k in health.keys()))
        parts.append(f"keys={hashlib.sha256(schema_keys.encode('utf-8')).hexdigest()[:8]}")
        for k in ("model_events", "stations", "trips"):
            if k in health and health[k] is not None:
                parts.append(f"{k}={health[k]}")
    if binary_path is not None:
        p = Path(binary_path)
        if p.exists():
            st = p.stat()
            parts.append(f"bin={int(st.st_mtime)}:{st.st_size}")
    if not parts:
        return "unknown"
    raw = "|".join(parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    if isinstance(health, dict) and health.get("git_sha") and health.get("git_sha") != "unknown":
        return f"{health['git_sha']}-{digest}"
    return f"build-{digest}"


def compute_anomaly_fingerprint(
    detector: str,
    root_cause_bucket: str = "",
    train_cat: str = "",
    has_rtrp: bool | int | None = None,
    *,
    extra: str = "",
) -> str:
    """Build a canonical fingerprint keyed by `(detector, root_cause_bucket, train_cat, has_rtrp)`."""
    det = (detector or "").strip().lower()
    bucket = (root_cause_bucket or "").strip().lower() or "default"
    cat = (train_cat or "").strip().upper() or "ALL"
    if has_rtrp is None:
        rtrp_norm = "na"
    else:
        rtrp_norm = "1" if bool(has_rtrp) else "0"
    base = f"{det}|{bucket}|{cat}|rtrp={rtrp_norm}"
    if extra:
        extra_clean = extra.strip()
        if extra_clean:
            base = f"{base}|{extra_clean}"
    return base


def _norm_ts(val: int | None) -> int:
    return int(val) if val is not None and int(val) >= 0 else -1


def _norm_str(val: str | None) -> str:
    return (val or "").strip()


def _json_text(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    return json.dumps(val, sort_keys=True, ensure_ascii=False)


def start_collector_run(
    conn: sqlite3.Connection,
    *,
    base_url: str,
    engine_git_sha: str = "",
    engine_build_id: str = "unknown",
    rtrp_model_tag: str = "",
    openboards_active: bool = False,
    started_ts: int | None = None,
    run_id: str | None = None,
    notes: Any = None,
) -> str:
    """Insert a new `collector_runs` row and return `run_id`."""
    rid = run_id or uuid.uuid4().hex[:16]
    ts = int(started_ts if started_ts is not None else time.time())
    conn.execute(
        """
        INSERT INTO collector_runs (
            run_id, started_ts, base_url, engine_git_sha, engine_build_id,
            rtrp_model_tag, openboards_active, status, notes_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)
        """,
        (
            rid,
            ts,
            base_url,
            engine_git_sha or "",
            engine_build_id or "unknown",
            rtrp_model_tag or "",
            1 if openboards_active else 0,
            _json_text(notes),
        ),
    )
    conn.commit()
    return rid


def finish_collector_run(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    ticks_completed: int | None = None,
    status: str = "completed",
    ended_ts: int | None = None,
) -> None:
    """Update a collector run's completion status and tick count."""
    ts = int(ended_ts if ended_ts is not None else time.time())
    if ticks_completed is not None:
        conn.execute(
            """
            UPDATE collector_runs
            SET ended_ts = ?, ticks_completed = ?, status = ?
            WHERE run_id = ?
            """,
            (ts, int(ticks_completed), status, run_id),
        )
    else:
        conn.execute(
            """
            UPDATE collector_runs
            SET ended_ts = ?, status = ?
            WHERE run_id = ?
            """,
            (ts, status, run_id),
        )
    conn.commit()


def upsert_frame(
    conn: sqlite3.Connection,
    *,
    run_id: str | None,
    captured_ts: int,
    service_date: str,
    feed_timestamp: int | None = None,
    pb_sha256: str | None = None,
    rtrp_snapshot_ts: int | None = None,
    rtrp_sha256: str | None = None,
    frame_split: bool | int = False,
    pb_total_entities: int | None = None,
    pb_trip_updates: int | None = None,
    pb_canceled_trips: int | None = None,
    pb_skipped_stops: int | None = None,
    eng_total_entities: int | None = None,
    eng_matched_trips: int | None = None,
    eng_delayed_trips: int | None = None,
    eng_canceled_trips: int | None = None,
    rtrp_n_trips: int | None = None,
    rtrp_n_events: int | None = None,
    rtrp_leg_coverage_pct: float | None = None,
    overlay_source: str | None = None,
    pb_vault_path: str | None = None,
    rtrp_vault_path: str | None = None,
    overlay_vault_path: str | None = None,
    ob_vault_path: str | None = None,
    vault_bytes: int = 0,
    is_pinned: bool | int = False,
    pin_reason: str | None = None,
) -> tuple[int, bool]:
    """Insert a frame or deduplicate by `(feed_timestamp, pb_sha256, rtrp_snapshot_ts, rtrp_sha256)`.

    Returns `(frame_id, inserted_new)`.
    """
    fts_n = _norm_ts(feed_timestamp)
    pb_h = _norm_str(pb_sha256)
    rtrp_ts_n = _norm_ts(rtrp_snapshot_ts)
    rtrp_h = _norm_str(rtrp_sha256)

    existing = conn.execute(
        """
        SELECT frame_id, is_pinned, pin_reason, pb_vault_path, rtrp_vault_path,
               overlay_vault_path, vault_bytes
        FROM frames
        WHERE feed_timestamp = ? AND pb_sha256 = ? AND rtrp_snapshot_ts = ? AND rtrp_sha256 = ?
        """,
        (fts_n, pb_h, rtrp_ts_n, rtrp_h),
    ).fetchone()
    if existing is not None:
        fid = int(existing["frame_id"])
        new_pin = 1 if (existing["is_pinned"] or is_pinned) else 0
        new_reason = existing["pin_reason"] or pin_reason
        if new_pin != existing["is_pinned"] or (pin_reason and not existing["pin_reason"]):
            conn.execute(
                "UPDATE frames SET is_pinned = ?, pin_reason = ? WHERE frame_id = ?",
                (new_pin, new_reason, fid),
            )
            conn.commit()
        return fid, False

    cur = conn.execute(
        """
        INSERT INTO frames (
            run_id, captured_ts, service_date, feed_timestamp, pb_sha256,
            rtrp_snapshot_ts, rtrp_sha256, frame_split,
            pb_total_entities, pb_trip_updates, pb_canceled_trips, pb_skipped_stops,
            eng_total_entities, eng_matched_trips, eng_delayed_trips, eng_canceled_trips,
            rtrp_n_trips, rtrp_n_events, rtrp_leg_coverage_pct, overlay_source,
            pb_vault_path, rtrp_vault_path, overlay_vault_path, ob_vault_path, vault_bytes,
            is_pinned, pin_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            int(captured_ts),
            service_date,
            fts_n,
            pb_h,
            rtrp_ts_n,
            rtrp_h,
            1 if frame_split else 0,
            pb_total_entities,
            pb_trip_updates,
            pb_canceled_trips,
            pb_skipped_stops,
            eng_total_entities,
            eng_matched_trips,
            eng_delayed_trips,
            eng_canceled_trips,
            rtrp_n_trips,
            rtrp_n_events,
            rtrp_leg_coverage_pct,
            overlay_source,
            pb_vault_path,
            rtrp_vault_path,
            overlay_vault_path,
            ob_vault_path,
            int(vault_bytes or 0),
            1 if is_pinned else 0,
            pin_reason,
        ),
    )
    conn.commit()
    assert cur.lastrowid is not None
    return int(cur.lastrowid), True


def pin_frame(conn: sqlite3.Connection, frame_id: int, reason: str) -> None:
    """Mark a frame as pinned in the audit vault."""
    conn.execute(
        """
        UPDATE frames
        SET is_pinned = 1,
            pin_reason = CASE
                WHEN pin_reason IS NULL OR pin_reason = '' THEN ?
                WHEN instr(pin_reason, ?) > 0 THEN pin_reason
                ELSE pin_reason || ';' || ?
            END
        WHERE frame_id = ?
        """,
        (reason, reason, reason, int(frame_id)),
    )
    conn.commit()


def upsert_tracked_query(
    conn: sqlite3.Connection,
    *,
    query_id: str,
    origin_name: str,
    dest_name: str,
    sampling_stratum: str,
    ht_weight: float,
    service_date: str,
    min_dep: str,
    max_dep: str,
    mode: str = "flex",
    risk_profile: str = "balanced",
    walk_pace: str = "normal",
    walk_offset_min: int = 0,
    params: Any = None,
    created_ts: int | None = None,
    active: bool = True,
) -> str:
    """Insert or update a tracked query definition."""
    ts = int(created_ts if created_ts is not None else time.time())
    conn.execute(
        """
        INSERT INTO tracked_queries (
            query_id, origin_name, dest_name, sampling_stratum, ht_weight,
            service_date, min_dep, max_dep, mode, risk_profile,
            walk_pace, walk_offset_min, params_json, created_ts, active
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(query_id) DO UPDATE SET
            sampling_stratum = excluded.sampling_stratum,
            ht_weight = excluded.ht_weight,
            params_json = COALESCE(excluded.params_json, tracked_queries.params_json),
            active = excluded.active
        """,
        (
            query_id,
            origin_name,
            dest_name,
            sampling_stratum,
            float(ht_weight),
            service_date,
            min_dep,
            max_dep,
            mode,
            risk_profile,
            walk_pace,
            int(walk_offset_min),
            _json_text(params),
            ts,
            1 if active else 0,
        ),
    )
    conn.commit()
    return query_id


def upsert_tracked_itinerary(
    conn: sqlite3.Connection,
    *,
    itinerary_key: str,
    query_id: str,
    service_date: str,
    itinerary_id: str,
    dep_min: int,
    scheduled_arr_min: int,
    transfers: int,
    legs_signature: str,
    seen_ts: int,
) -> str:
    """Insert or update a tracked itinerary keyed by `(query_id, legs_signature)`."""
    conn.execute(
        """
        INSERT INTO tracked_itineraries (
            itinerary_key, query_id, service_date, itinerary_id,
            dep_min, scheduled_arr_min, transfers, legs_signature,
            first_seen_ts, last_seen_ts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(query_id, legs_signature) DO UPDATE SET
            itinerary_id = excluded.itinerary_id,
            last_seen_ts = MAX(tracked_itineraries.last_seen_ts, excluded.last_seen_ts)
        """,
        (
            itinerary_key,
            query_id,
            service_date,
            itinerary_id,
            int(dep_min),
            int(scheduled_arr_min),
            int(transfers),
            legs_signature,
            int(seen_ts),
            int(seen_ts),
        ),
    )
    row = conn.execute(
        "SELECT itinerary_key FROM tracked_itineraries WHERE query_id = ? AND legs_signature = ?",
        (query_id, legs_signature),
    ).fetchone()
    conn.commit()
    assert row is not None
    return str(row["itinerary_key"])


def insert_itinerary_snapshot(
    conn: sqlite3.Connection,
    *,
    frame_id: int,
    query_id: str,
    itinerary_key: str | None,
    observed_ts: int,
    http_status: int,
    latency_ms: float | None = None,
    frame_split: bool | int = False,
    is_best_tradeoff: bool = False,
    is_best_reliable: bool = False,
    is_best_mean: bool = False,
    is_best_cvar90: bool = False,
    is_best_p90: bool = False,
    is_canceled: bool = False,
    dep_min: int | None = None,
    scheduled_arr_min: int | None = None,
    effective_dep_min: int | None = None,
    effective_arr_min: int | None = None,
    transfers: int | None = None,
    expected_delay_min: float | None = None,
    p50_delay_min: float | None = None,
    p90_delay_min: float | None = None,
    cvar90_delay_min: float | None = None,
    miss_prob: float | None = None,
    cancel_prob: float | None = None,
    score: float | None = None,
    metrics: Any = None,
    raw_itinerary: Any = None,
    commit: bool = True,
) -> int:
    """Insert an itinerary snapshot row and return `itin_snap_id`."""
    cur = conn.execute(
        """
        INSERT INTO itinerary_snapshots (
            frame_id, query_id, itinerary_key, observed_ts, http_status, latency_ms,
            frame_split, is_best_tradeoff, is_best_reliable, is_best_mean,
            is_best_cvar90, is_best_p90, is_canceled, dep_min, scheduled_arr_min,
            effective_dep_min, effective_arr_min, transfers, expected_delay_min,
            p50_delay_min, p90_delay_min, cvar90_delay_min, miss_prob, cancel_prob,
            score, metrics_json, raw_itinerary_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(frame_id),
            query_id,
            itinerary_key,
            int(observed_ts),
            int(http_status),
            latency_ms,
            1 if frame_split else 0,
            1 if is_best_tradeoff else 0,
            1 if is_best_reliable else 0,
            1 if is_best_mean else 0,
            1 if is_best_cvar90 else 0,
            1 if is_best_p90 else 0,
            1 if is_canceled else 0,
            dep_min,
            scheduled_arr_min,
            effective_dep_min,
            effective_arr_min,
            transfers,
            expected_delay_min,
            p50_delay_min,
            p90_delay_min,
            cvar90_delay_min,
            miss_prob,
            cancel_prob,
            score,
            _json_text(metrics),
            _json_text(raw_itinerary),
        ),
    )
    if commit:
        conn.commit()
    assert cur.lastrowid is not None
    return int(cur.lastrowid)


def insert_leg_snapshot(conn: sqlite3.Connection, row: dict[str, Any], *, commit: bool = True) -> int:
    """Insert a `leg_snapshots` row from a column dict and return `leg_snap_id`."""
    cols = (
        "itin_snap_id",
        "frame_id",
        "query_id",
        "service_date",
        "leg_idx",
        "trip_id",
        "raw_trip_id",
        "route_short",
        "train_cat",
        "is_long_distance",
        "from_id",
        "to_id",
        "from_name",
        "to_name",
        "board_pos",
        "alight_pos",
        "board_gtfs_seq",
        "alight_gtfs_seq",
        "board_child_id",
        "alight_child_id",
        "board_eva",
        "alight_eva",
        "dep_min",
        "arr_min",
        "crosses_midnight",
        "horizon_min",
        "horizon_bucket",
        "has_rtrp",
        "is_ml_forecast",
        "is_telemetry_missing",
        "est_dep_delay_min",
        "est_arr_delay_min",
        "est_p_delay_gt5",
        "est_p_delay_gt15",
        "est_p_cancel",
        "est_arr_pmf_json",
        "eng_live_dep_delay_min",
        "eng_live_arr_delay_min",
        "eng_live_canceled",
        "trip_api_dep_delay_min",
        "trip_api_arr_delay_min",
        "trip_api_exp_dep_delay_min",
        "trip_api_exp_arr_delay_min",
        "trip_api_canceled",
        "raw_pb_signed_dep_delay_min",
        "raw_pb_signed_arr_delay_min",
        "raw_pb_clamped_dep_delay_min",
        "raw_pb_clamped_arr_delay_min",
        "raw_pb_trip_canceled",
        "raw_pb_all_stops_skipped",
        "raw_pb_board_stop_skipped",
        "raw_pb_alight_stop_skipped",
        "ob_dep_delay_min",
        "ob_arr_delay_min",
        "ob_dep_canceled",
        "ob_arr_canceled",
        "ob_dep_platform_planned",
        "ob_dep_platform_actual",
        "ob_arr_platform_planned",
        "ob_arr_platform_actual",
        "ob_dep_match_status",
        "ob_arr_match_status",
        "ob_updated_ts",
        "observed_ts",
    )
    defaults: dict[str, Any] = {
        "is_long_distance": 0,
        "crosses_midnight": 0,
        "has_rtrp": 0,
        "is_ml_forecast": 0,
        "is_telemetry_missing": 0,
        "eng_live_canceled": 0,
        "ob_dep_match_status": "not_polled",
        "ob_arr_match_status": "not_polled",
    }
    vals = []
    for c in cols:
        if c == "est_arr_pmf_json":
            vals.append(_json_text(row.get(c)))
        elif c in defaults:
            v = row.get(c, defaults[c])
            vals.append(defaults[c] if v is None else v)
        else:
            vals.append(row.get(c))
    placeholders = ",".join("?" for _ in cols)
    cur = conn.execute(
        f"INSERT INTO leg_snapshots ({','.join(cols)}) VALUES ({placeholders})",
        vals,
    )
    if commit:
        conn.commit()
    assert cur.lastrowid is not None
    return int(cur.lastrowid)


def insert_transfer_snapshot(conn: sqlite3.Connection, row: dict[str, Any], *, commit: bool = True) -> int:
    """Insert a `transfer_snapshots` row and return `transfer_snap_id`."""
    cur = conn.execute(
        """
        INSERT INTO transfer_snapshots (
            itin_snap_id, frame_id, transfer_idx, station_id, station_name,
            from_trip_id, to_trip_id, sched_buffer_min, walk_min, floor_min,
            est_miss_prob, est_eff_buffer_min, is_same_platform, is_same_island,
            p_platform_swap, fallback_count, raw_transfer_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(row["itin_snap_id"]),
            int(row["frame_id"]),
            int(row["transfer_idx"]),
            row.get("station_id"),
            row.get("station_name"),
            row.get("from_trip_id"),
            row.get("to_trip_id"),
            row.get("sched_buffer_min"),
            row.get("walk_min"),
            row.get("floor_min"),
            row.get("est_miss_prob"),
            row.get("est_eff_buffer_min"),
            1 if row.get("is_same_platform") else 0,
            1 if row.get("is_same_island") else 0,
            row.get("p_platform_swap"),
            int(row.get("fallback_count") or 0),
            _json_text(row.get("raw_transfer_json")),
        ),
    )
    if commit:
        conn.commit()
    assert cur.lastrowid is not None
    return int(cur.lastrowid)


def upsert_settled_leg_outcome(
    conn: sqlite3.Connection,
    row: dict[str, Any],
    *,
    commit: bool = True,
) -> int:
    """Upsert a 4-tier settled leg outcome, enforcing NULL realized delay on `T4`."""
    tier = str(row["tier"])
    if tier not in SETTLED_TIERS:
        raise ValueError(f"Invalid settled tier: {tier!r}")
    realized_arr = row.get("realized_arr_delay_min")
    realized_dep = row.get("realized_dep_delay_min")
    if tier == "T4_RIGHT_CENSORED_MISSING":
        realized_arr = None
        realized_dep = None
    cur = conn.execute(
        """
        INSERT INTO settled_leg_outcomes (
            leg_snap_id, frame_id, query_id, sampling_stratum, ht_weight,
            service_date, trip_id, raw_trip_id, board_gtfs_seq, alight_gtfs_seq,
            horizon_bucket, train_cat, has_rtrp, est_arr_delay_min,
            est_p_delay_gt5, est_p_delay_gt15, est_p_cancel, est_arr_pmf_json,
            tier, realized_dep_delay_min, realized_arr_delay_min,
            realized_canceled, t2_staleness_min, truth_source, settled_ts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(leg_snap_id) DO UPDATE SET
            tier = excluded.tier,
            realized_dep_delay_min = excluded.realized_dep_delay_min,
            realized_arr_delay_min = excluded.realized_arr_delay_min,
            realized_canceled = excluded.realized_canceled,
            t2_staleness_min = excluded.t2_staleness_min,
            truth_source = excluded.truth_source,
            settled_ts = excluded.settled_ts
        """,
        (
            int(row["leg_snap_id"]),
            row.get("frame_id"),
            row["query_id"],
            row["sampling_stratum"],
            float(row.get("ht_weight", 1.0)),
            row["service_date"],
            row["trip_id"],
            row["raw_trip_id"],
            row.get("board_gtfs_seq"),
            row.get("alight_gtfs_seq"),
            row.get("horizon_bucket") or "",
            row.get("train_cat"),
            1 if row.get("has_rtrp") else 0,
            row.get("est_arr_delay_min"),
            row.get("est_p_delay_gt5"),
            row.get("est_p_delay_gt15"),
            row.get("est_p_cancel"),
            _json_text(row.get("est_arr_pmf_json")),
            tier,
            realized_dep,
            realized_arr,
            1 if row.get("realized_canceled") else 0,
            row.get("t2_staleness_min"),
            row["truth_source"],
            int(row["settled_ts"]),
        ),
    )
    if commit:
        conn.commit()
    r = conn.execute(
        "SELECT settled_leg_id FROM settled_leg_outcomes WHERE leg_snap_id = ?",
        (int(row["leg_snap_id"]),),
    ).fetchone()
    return int(r["settled_leg_id"]) if r is not None else int(cur.lastrowid or 0)


def upsert_settled_itinerary_outcome(
    conn: sqlite3.Connection,
    row: dict[str, Any],
    *,
    commit: bool = True,
) -> int:
    """Upsert a 4-tier settled itinerary outcome including Plan B feasibility."""
    tier = str(row["tier"])
    if tier not in SETTLED_TIERS:
        raise ValueError(f"Invalid settled tier: {tier!r}")
    realized_arr = row.get("realized_arr_min")
    realized_delay = row.get("realized_delay_min")
    if tier == "T4_RIGHT_CENSORED_MISSING":
        realized_arr = None
        realized_delay = None
    conn.execute(
        """
        INSERT INTO settled_itinerary_outcomes (
            itinerary_key, query_id, service_date, sampling_stratum, ht_weight,
            tier, scheduled_arr_min, realized_arr_min, realized_delay_min,
            realized_canceled, missed_transfer_idx, plan_b_feasible,
            plan_b_arr_min, plan_b_delay_min, plan_b_trip_id,
            truth_source, t2_staleness_min, settled_ts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(itinerary_key) DO UPDATE SET
            tier = excluded.tier,
            realized_arr_min = excluded.realized_arr_min,
            realized_delay_min = excluded.realized_delay_min,
            realized_canceled = excluded.realized_canceled,
            missed_transfer_idx = excluded.missed_transfer_idx,
            plan_b_feasible = excluded.plan_b_feasible,
            plan_b_arr_min = excluded.plan_b_arr_min,
            plan_b_delay_min = excluded.plan_b_delay_min,
            plan_b_trip_id = excluded.plan_b_trip_id,
            truth_source = excluded.truth_source,
            t2_staleness_min = excluded.t2_staleness_min,
            settled_ts = excluded.settled_ts
        """,
        (
            row["itinerary_key"],
            row["query_id"],
            row["service_date"],
            row["sampling_stratum"],
            float(row.get("ht_weight", 1.0)),
            tier,
            int(row["scheduled_arr_min"]),
            realized_arr,
            realized_delay,
            1 if row.get("realized_canceled") else 0,
            row.get("missed_transfer_idx"),
            None if row.get("plan_b_feasible") is None else (1 if row["plan_b_feasible"] else 0),
            row.get("plan_b_arr_min"),
            row.get("plan_b_delay_min"),
            row.get("plan_b_trip_id"),
            row["truth_source"],
            row.get("t2_staleness_min"),
            int(row["settled_ts"]),
        ),
    )
    if commit:
        conn.commit()
    r = conn.execute(
        "SELECT settled_itin_id FROM settled_itinerary_outcomes WHERE itinerary_key = ?",
        (row["itinerary_key"],),
    ).fetchone()
    assert r is not None
    return int(r["settled_itin_id"])


def upsert_anomaly(
    conn: sqlite3.Connection,
    *,
    detector: str,
    severity: str = "warn",
    root_cause_bucket: str = "",
    train_cat: str = "",
    has_rtrp: bool | int | None = None,
    frame_id: int | None = None,
    query_id: str | None = None,
    trip_id: str | None = None,
    summary: str = "",
    details: Any = None,
    observed_ts: int | None = None,
    fingerprint: str | None = None,
    cooldown_sec: int = DEFAULT_ANOMALY_COOLDOWN_SEC,
    max_exemplars_24h: int = DEFAULT_MAX_EXEMPLARS_24H,
) -> AnomalyUpsertResult:
    """Deduplicate anomalies by fingerprint (1 open per fingerprint, 6h cooldown, 3/24h exemplars)."""
    ts = int(observed_ts if observed_ts is not None else time.time())
    fp = fingerprint or compute_anomaly_fingerprint(
        detector,
        root_cause_bucket=root_cause_bucket,
        train_cat=train_cat,
        has_rtrp=has_rtrp,
    )
    rtrp_int = 1 if has_rtrp else 0
    existing = conn.execute(
        "SELECT * FROM anomalies WHERE fingerprint = ? AND status = 'open'",
        (fp,),
    ).fetchone()

    if existing is None:
        should_pin = frame_id is not None and max_exemplars_24h > 0
        ex_count = 1 if should_pin else 0
        cur = conn.execute(
            """
            INSERT INTO anomalies (
                fingerprint, detector, severity, status, root_cause_bucket,
                train_cat, has_rtrp, first_seen_ts, last_seen_ts, cooldown_until_ts,
                occurrence_count, exemplar_count_24h, exemplar_window_start_ts,
                latest_frame_id, latest_query_id, latest_trip_id, summary, details_json
            ) VALUES (?, ?, ?, 'open', ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fp,
                detector,
                severity,
                root_cause_bucket,
                train_cat,
                rtrp_int,
                ts,
                ts,
                ts + int(cooldown_sec),
                ex_count,
                ts,
                frame_id,
                query_id,
                trip_id,
                summary,
                _json_text(details),
            ),
        )
        aid = int(cur.lastrowid or 0)
        if should_pin and frame_id is not None:
            conn.execute(
                "INSERT OR IGNORE INTO anomaly_exemplars (anomaly_id, frame_id, created_ts) VALUES (?, ?, ?)",
                (aid, int(frame_id), ts),
            )
        conn.commit()
        return AnomalyUpsertResult(
            anomaly_id=aid,
            fingerprint=fp,
            is_new=True,
            cooldown_active=False,
            should_pin_exemplar=should_pin,
            occurrence_count=1,
            exemplar_count_24h=ex_count,
        )

    aid = int(existing["anomaly_id"])
    cooldown_active = ts < int(existing["cooldown_until_ts"])
    new_occ = int(existing["occurrence_count"]) + 1
    new_cooldown_until = int(existing["cooldown_until_ts"]) if cooldown_active else ts + int(cooldown_sec)

    win_start = int(existing["exemplar_window_start_ts"])
    ex_count = int(existing["exemplar_count_24h"])
    if ts - win_start >= DEFAULT_EXEMPLAR_WINDOW_SEC:
        win_start = ts
        ex_count = 0

    should_pin = False
    if frame_id is not None and ex_count < max_exemplars_24h:
        already_pinned = conn.execute(
            "SELECT 1 FROM anomaly_exemplars WHERE anomaly_id = ? AND frame_id = ?",
            (aid, int(frame_id)),
        ).fetchone()
        if already_pinned is None:
            should_pin = True
            ex_count += 1
            conn.execute(
                "INSERT OR IGNORE INTO anomaly_exemplars (anomaly_id, frame_id, created_ts) VALUES (?, ?, ?)",
                (aid, int(frame_id), ts),
            )

    conn.execute(
        """
        UPDATE anomalies
        SET last_seen_ts = MAX(last_seen_ts, ?),
            cooldown_until_ts = ?,
            occurrence_count = ?,
            exemplar_count_24h = ?,
            exemplar_window_start_ts = ?,
            latest_frame_id = COALESCE(?, latest_frame_id),
            latest_query_id = COALESCE(?, latest_query_id),
            latest_trip_id = COALESCE(?, latest_trip_id),
            summary = CASE WHEN ? != '' THEN ? ELSE summary END,
            details_json = COALESCE(?, details_json)
        WHERE anomaly_id = ?
        """,
        (
            ts,
            new_cooldown_until,
            new_occ,
            ex_count,
            win_start,
            frame_id,
            query_id,
            trip_id,
            summary,
            summary,
            _json_text(details),
            aid,
        ),
    )
    conn.commit()
    return AnomalyUpsertResult(
        anomaly_id=aid,
        fingerprint=fp,
        is_new=False,
        cooldown_active=cooldown_active,
        should_pin_exemplar=should_pin,
        occurrence_count=new_occ,
        exemplar_count_24h=ex_count,
    )


def close_anomaly(
    conn: sqlite3.Connection,
    anomaly_id: int,
    *,
    resolved_ts: int | None = None,
    status: str = "closed",
) -> None:
    """Close or mute an anomaly incident."""
    if status not in ("closed", "muted"):
        raise ValueError(f"Invalid closed status: {status!r}")
    ts = int(resolved_ts if resolved_ts is not None else time.time())
    conn.execute(
        "UPDATE anomalies SET status = ?, resolved_ts = ? WHERE anomaly_id = ?",
        (status, ts, int(anomaly_id)),
    )
    conn.commit()


def auto_resolve_stale_anomalies(
    conn: sqlite3.Connection,
    *,
    now_ts: int,
    latest_frame_id: int | None = None,
    stale_sec: int = 3600,
    min_quiet_frames: int = 10,
) -> int:
    """Auto-close open anomalies that have not recurred for `stale_sec` and `min_quiet_frames`.

    Prevents historical incidents fixed by an engine/sidecar upgrade from lingering forever
    in `status='open'`; if a closed fingerprint recurs later, `upsert_anomaly` opens a fresh incident.
    """
    cutoff_ts = int(now_ts) - max(60, int(stale_sec))
    if latest_frame_id is not None and min_quiet_frames > 0:
        cutoff_fid = int(latest_frame_id) - int(min_quiet_frames)
        cur = conn.execute(
            """
            UPDATE anomalies
            SET status = 'closed', resolved_ts = ?
            WHERE status = 'open'
              AND last_seen_ts <= ?
              AND (latest_frame_id IS NULL OR latest_frame_id <= ?)
            """,
            (int(now_ts), cutoff_ts, cutoff_fid),
        )
    else:
        cur = conn.execute(
            """
            UPDATE anomalies
            SET status = 'closed', resolved_ts = ?
            WHERE status = 'open'
              AND last_seen_ts <= ?
            """,
            (int(now_ts), cutoff_ts),
        )
    n = int(cur.rowcount or 0)
    if n > 0:
        conn.commit()
    return n


def get_frame(conn: sqlite3.Connection, frame_id: int) -> dict[str, Any] | None:
    """Fetch a single frame row as a dict."""
    row = conn.execute("SELECT * FROM frames WHERE frame_id = ?", (int(frame_id),)).fetchone()
    return dict(row) if row is not None else None


def list_pinned_frames(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all pinned frames ordered oldest-first."""
    rows = conn.execute(
        "SELECT * FROM frames WHERE is_pinned = 1 ORDER BY captured_ts ASC, frame_id ASC"
    ).fetchall()
    return [dict(r) for r in rows]


def list_anomalies(
    conn: sqlite3.Connection,
    *,
    status: str = "open",
    limit: int = 100,
) -> list[dict[str, Any]]:
    """List anomalies filtered by status (`open`, `closed`, `muted`, or `all`)."""
    if status == "all":
        rows = conn.execute(
            "SELECT * FROM anomalies ORDER BY last_seen_ts DESC, anomaly_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM anomalies WHERE status = ? ORDER BY last_seen_ts DESC, anomaly_id DESC LIMIT ?",
            (status, int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def get_anomaly_dossier(conn: sqlite3.Connection, anomaly_id: int) -> dict[str, Any] | None:
    """Fetch an anomaly along with its linked exemplar frames."""
    row = conn.execute("SELECT * FROM anomalies WHERE anomaly_id = ?", (int(anomaly_id),)).fetchone()
    if row is None:
        return None
    out = dict(row)
    exemplars = conn.execute(
        """
        SELECT f.*, ae.created_ts AS exemplar_created_ts
        FROM anomaly_exemplars ae
        JOIN frames f ON f.frame_id = ae.frame_id
        WHERE ae.anomaly_id = ?
        ORDER BY ae.created_ts ASC, f.frame_id ASC
        """,
        (int(anomaly_id),),
    ).fetchall()
    out["exemplars"] = [dict(e) for e in exemplars]
    return out


def get_vault_usage(conn: sqlite3.Connection) -> dict[str, int]:
    """Return total stored vault bytes split by rolling vs pinned frames."""
    row = conn.execute(
        """
        SELECT
            COALESCE(SUM(CASE WHEN is_pinned = 0 THEN vault_bytes ELSE 0 END), 0) AS rolling_bytes,
            COALESCE(SUM(CASE WHEN is_pinned = 1 THEN vault_bytes ELSE 0 END), 0) AS pinned_bytes,
            COALESCE(SUM(vault_bytes), 0) AS total_bytes
        FROM frames
        """
    ).fetchone()
    assert row is not None
    return {
        "rolling_bytes": int(row["rolling_bytes"]),
        "pinned_bytes": int(row["pinned_bytes"]),
        "total_bytes": int(row["total_bytes"]),
    }
