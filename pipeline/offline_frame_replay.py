"""Offline frame replay & determinism verifier for Resilient Transit Router.

Spawns an isolated `OFFLINE_REPLAY_MODE=1` binary on `127.0.0.1:18089` with explicit
`RTRP_COPULA_CONFIG_PATH` and isolated `RT_CACHE_DIR=<tempdir>`, decompresses vault
`.pb.zlib` / `.rtrp.zlib` frames, invokes `POST /api/rt/load_frame`, replays pinned live
failure frames (`--dossier`, `--frame-id`, `--all-pinned`, `--self-check-frame`), and
prints structured before/after diffs (ignoring `query_ms`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

from live_audit_schema import (
    DEFAULT_DB_PATH,
    get_anomaly_dossier,
    get_frame,
    list_pinned_frames,
    open_audit_db,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = REPO_ROOT / "engine" / "target-replay" / "release" / "resilient-transit-router"
DEFAULT_COPULA_CONFIG = (
    REPO_ROOT / "data" / "processed" / "models_v4" / "iter9_ens" / "student_t_copula_params.json"
)
DEFAULT_IGNORED_DIFF_KEYS: frozenset[str] = frozenset({"query_ms"})

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ---------------------------------------------------------------------------
# Zlib Vault Helpers & Proxy-Disabled HTTP
# ---------------------------------------------------------------------------


def compress_zlib_bytes(raw: bytes, level: int = 6) -> bytes:
    """Compress raw bytes with stdlib zlib."""
    return zlib.compress(raw, level=level)


def decompress_zlib_bytes(data: bytes) -> bytes:
    """Decompress stdlib zlib bytes."""
    return zlib.decompress(data)


def resolve_vault_path(path_str: str | None) -> Path | None:
    """Resolve a stored vault path relative to `REPO_ROOT` if not absolute."""
    if not path_str or not str(path_str).strip():
        return None
    p = Path(str(path_str).strip())
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (REPO_ROOT / p).resolve()


def materialize_vault_file(vault_path: Path, dst_path: Path) -> Path:
    """Decompress `.zlib` vault artifact (or copy raw file) to `dst_path`."""
    raw_bytes = vault_path.read_bytes()
    if vault_path.suffix == ".zlib":
        raw_bytes = decompress_zlib_bytes(raw_bytes)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(raw_bytes)
    return dst_path


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body) if body else {"error": body}
        except json.JSONDecodeError:
            parsed = {"error": body}
        return exc.code, parsed


def _wait_for_health(base_url: str, proc: subprocess.Popen[bytes], timeout_sec: float = 60.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Replay engine exited prematurely with code {proc.returncode}")
        try:
            code, data = _http_json(f"{base_url}/api/health", timeout=2.0)
            if code == 200 and data.get("status") == "ok":
                return data
            last_err = f"HTTP {code}: {data}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.2)
    raise TimeoutError(f"Timed out waiting for engine /api/health at {base_url}: {last_err}")


# ---------------------------------------------------------------------------
# Structured Diffing (ignoring `query_ms`)
# ---------------------------------------------------------------------------


def strip_ignored_keys(
    obj: Any,
    ignore_keys: frozenset[str] = DEFAULT_IGNORED_DIFF_KEYS,
) -> Any:
    """Recursively drop volatile keys (such as `query_ms`) from JSON-like structures."""
    if isinstance(obj, dict):
        return {
            k: strip_ignored_keys(v, ignore_keys)
            for k, v in obj.items()
            if k not in ignore_keys
        }
    if isinstance(obj, list):
        return [strip_ignored_keys(x, ignore_keys) for x in obj]
    return obj


def compute_structured_diff(
    before: Any,
    after: Any,
    *,
    tol: float = 1e-6,
    ignore_keys: frozenset[str] = DEFAULT_IGNORED_DIFF_KEYS,
    _path: str = "$",
) -> list[dict[str, Any]]:
    """Compare two JSON-like objects and return structured diffs (ignoring `query_ms`)."""
    diffs: list[dict[str, Any]] = []

    if isinstance(before, dict) and isinstance(after, dict):
        all_keys = sorted((set(before.keys()) | set(after.keys())) - set(ignore_keys))
        for k in all_keys:
            child_path = f"{_path}.{k}"
            if k not in before:
                diffs.append({"path": child_path, "kind": "extra_key", "before": None, "after": after[k]})
            elif k not in after:
                diffs.append({"path": child_path, "kind": "missing_key", "before": before[k], "after": None})
            else:
                diffs.extend(
                    compute_structured_diff(
                        before[k],
                        after[k],
                        tol=tol,
                        ignore_keys=ignore_keys,
                        _path=child_path,
                    )
                )
        return diffs

    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            diffs.append(
                {
                    "path": _path,
                    "kind": "length_mismatch",
                    "before": len(before),
                    "after": len(after),
                }
            )
        for idx in range(min(len(before), len(after))):
            diffs.extend(
                compute_structured_diff(
                    before[idx],
                    after[idx],
                    tol=tol,
                    ignore_keys=ignore_keys,
                    _path=f"{_path}[{idx}]",
                )
            )
        return diffs

    # Booleans must be checked before ints because isinstance(True, int) is True in Python
    if isinstance(before, bool) or isinstance(after, bool):
        if type(before) is not type(after) or before != after:
            diffs.append({"path": _path, "kind": "value_mismatch", "before": before, "after": after})
        return diffs

    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        bf = float(before)
        af = float(after)
        if math.isnan(bf) and math.isnan(af):
            return diffs
        abs_diff = abs(bf - af)
        if not math.isfinite(abs_diff) or abs_diff >= tol:
            diffs.append(
                {
                    "path": _path,
                    "kind": "float_diff",
                    "before": before,
                    "after": after,
                    "abs_diff": abs_diff,
                }
            )
        return diffs

    if type(before) is not type(after) or before != after:
        diffs.append({"path": _path, "kind": "value_mismatch", "before": before, "after": after})
    return diffs


def max_abs_diff_from_diffs(diffs: list[dict[str, Any]]) -> float:
    """Return max numeric abs_diff from `compute_structured_diff`, or `inf` if structural diffs exist."""
    max_d = 0.0
    for d in diffs:
        if d["kind"] == "float_diff":
            max_d = max(max_d, float(d["abs_diff"]))
        else:
            return float("inf")
    return max_d


# ---------------------------------------------------------------------------
# Replay Query Loading & Execution
# ---------------------------------------------------------------------------


def _load_queries_for_frame(
    conn: Any,
    frame: dict[str, Any],
    *,
    max_queries: int | None = None,
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT
            tq.query_id, tq.origin_name, tq.dest_name, tq.sampling_stratum,
            tq.service_date, tq.min_dep, tq.max_dep, tq.mode, tq.risk_profile,
            tq.walk_pace, tq.walk_offset_min, tq.params_json,
            snaps.itinerary_key, snaps.raw_itinerary_json, snaps.metrics_json,
            snaps.is_best_tradeoff, snaps.is_best_reliable, snaps.is_best_mean,
            snaps.is_best_cvar90, snaps.is_best_p90, snaps.is_canceled,
            snaps.dep_min, snaps.scheduled_arr_min, snaps.expected_delay_min,
            snaps.p90_delay_min, snaps.cvar90_delay_min, snaps.score
        FROM itinerary_snapshots snaps
        JOIN tracked_queries tq ON tq.query_id = snaps.query_id
        WHERE snaps.frame_id = ?
        ORDER BY tq.query_id ASC, snaps.itin_snap_id ASC
        """,
        (int(frame["frame_id"]),),
    ).fetchall()

    by_query: dict[str, dict[str, Any]] = {}
    for r in rows:
        qid = str(r["query_id"])
        qentry = by_query.get(qid)
        if qentry is None:
            params_extra = {}
            if r["params_json"]:
                try:
                    params_extra = json.loads(r["params_json"])
                except json.JSONDecodeError:
                    params_extra = {}
            qentry = {
                "query_id": qid,
                "origin_name": r["origin_name"],
                "dest_name": r["dest_name"],
                "sampling_stratum": r["sampling_stratum"],
                "service_date": r["service_date"] or frame["service_date"],
                "min_dep": r["min_dep"],
                "max_dep": r["max_dep"],
                "mode": r["mode"] or "flex",
                "risk_profile": r["risk_profile"] or "balanced",
                "walk_pace": r["walk_pace"] or "normal",
                "walk_offset_min": int(r["walk_offset_min"] or 0),
                "params_extra": params_extra,
                "recorded_snapshots": [],
            }
            by_query[qid] = qentry
        raw_itin = None
        if r["raw_itinerary_json"]:
            try:
                raw_itin = json.loads(r["raw_itinerary_json"])
            except json.JSONDecodeError:
                raw_itin = None
        qentry["recorded_snapshots"].append(
            {
                "itinerary_key": r["itinerary_key"],
                "is_best_tradeoff": bool(r["is_best_tradeoff"]),
                "is_best_reliable": bool(r["is_best_reliable"]),
                "is_best_mean": bool(r["is_best_mean"]),
                "is_best_cvar90": bool(r["is_best_cvar90"]),
                "is_best_p90": bool(r["is_best_p90"]),
                "is_canceled": bool(r["is_canceled"]),
                "dep_min": r["dep_min"],
                "scheduled_arr_min": r["scheduled_arr_min"],
                "expected_delay_min": r["expected_delay_min"],
                "p90_delay_min": r["p90_delay_min"],
                "cvar90_delay_min": r["cvar90_delay_min"],
                "score": r["score"],
                "raw_itinerary": raw_itin,
            }
        )

    queries = list(by_query.values())
    if not queries:
        # Fallback to active tracked_queries on the same service_date or a canonical hub probe
        tq_rows = conn.execute(
            "SELECT * FROM tracked_queries WHERE active = 1 ORDER BY query_id ASC LIMIT 3"
        ).fetchall()
        for r in tq_rows:
            queries.append(
                {
                    "query_id": str(r["query_id"]),
                    "origin_name": r["origin_name"],
                    "dest_name": r["dest_name"],
                    "sampling_stratum": r["sampling_stratum"],
                    "service_date": frame["service_date"],
                    "min_dep": r["min_dep"],
                    "max_dep": r["max_dep"],
                    "mode": r["mode"] or "flex",
                    "risk_profile": r["risk_profile"] or "balanced",
                    "walk_pace": r["walk_pace"] or "normal",
                    "walk_offset_min": int(r["walk_offset_min"] or 0),
                    "params_extra": {},
                    "recorded_snapshots": [],
                }
            )
    if not queries:
        queries.append(
            {
                "query_id": "probe:ffm_bln",
                "origin_name": "Frankfurt (Main) Hbf",
                "dest_name": "Berlin Hbf",
                "sampling_stratum": "probe",
                "service_date": frame["service_date"],
                "min_dep": "08:00",
                "max_dep": "12:00",
                "mode": "flex",
                "risk_profile": "balanced",
                "walk_pace": "normal",
                "walk_offset_min": 0,
                "params_extra": {},
                "recorded_snapshots": [],
            }
        )

    if max_queries is not None and max_queries > 0:
        return queries[:max_queries]
    return queries


def _build_route_url(base_url: str, q: dict[str, Any]) -> str:
    params: dict[str, Any] = {
        "from": q["origin_name"],
        "to": q["dest_name"],
        "date": q["service_date"],
        "min_dep": q["min_dep"],
        "max_dep": q["max_dep"],
        "mode": q["mode"],
        "risk": q["risk_profile"],
        "walk_pace": q["walk_pace"],
        "walk_offset": q["walk_offset_min"],
    }
    extra = q.get("params_extra") or {}
    for k in ("max_transfers", "theta", "miss_penalty", "deadline", "hub_walks"):
        if k in extra and extra[k] is not None:
            params[k] = extra[k]
    return f"{base_url}/api/route?{urllib.parse.urlencode(params)}"


def _load_frame_into_engine(
    base_url: str,
    frame: dict[str, Any],
    scratch_dir: Path,
) -> dict[str, Any]:
    fid = int(frame["frame_id"])
    pb_src = resolve_vault_path(frame.get("pb_vault_path"))
    rtrp_src = resolve_vault_path(frame.get("rtrp_vault_path"))

    pb_tmp: Path | None = None
    if pb_src is not None and pb_src.exists():
        pb_tmp = materialize_vault_file(pb_src, scratch_dir / f"frame_{fid}.pb")

    rtrp_tmp: Path | None = None
    if rtrp_src is not None and rtrp_src.exists():
        rtrp_tmp = materialize_vault_file(rtrp_src, scratch_dir / f"frame_{fid}.rtrp")

    now_ts = int(frame["captured_ts"]) if frame.get("captured_ts") else None
    if now_ts is None and frame.get("feed_timestamp") and int(frame["feed_timestamp"]) > 0:
        now_ts = int(frame["feed_timestamp"])

    payload: dict[str, Any] = {
        "date": frame["service_date"],
        "clear_rtrp": rtrp_tmp is None,
        "retain_passed_stops": False,
    }
    if pb_tmp is not None:
        payload["pb_path"] = str(pb_tmp)
    if rtrp_tmp is not None:
        payload["rtrp_path"] = str(rtrp_tmp)
    if now_ts is not None:
        payload["now_ts"] = now_ts

    status, resp = _http_json(f"{base_url}/api/rt/load_frame", method="POST", payload=payload, timeout=60.0)
    if status != 200:
        raise RuntimeError(f"POST /api/rt/load_frame failed for frame {fid} (HTTP {status}): {resp}")
    return resp


def _compare_live_vs_replay(
    q: dict[str, Any],
    replay_resp: dict[str, Any],
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Compare recorded live `itinerary_snapshots` against replayed `/api/route` output."""
    recorded = q.get("recorded_snapshots") or []
    if not recorded:
        return {
            "query_id": q["query_id"],
            "n_recorded": 0,
            "n_replayed": len(replay_resp.get("itineraries") or []),
            "diffs": [],
        }

    replayed_itins = replay_resp.get("itineraries") or []
    by_id = {str(it.get("id")): it for it in replayed_itins if it.get("id")}
    diffs: list[dict[str, Any]] = []

    for rec in recorded:
        raw_before = rec.get("raw_itinerary")
        if isinstance(raw_before, dict) and raw_before.get("id"):
            itin_id = str(raw_before["id"])
            after_itin = by_id.get(itin_id)
            if after_itin is None:
                diffs.append(
                    {
                        "path": f"query[{q['query_id']}].itinerary[{itin_id}]",
                        "kind": "missing_in_replay",
                        "before": itin_id,
                        "after": None,
                    }
                )
            else:
                diffs.extend(
                    compute_structured_diff(
                        raw_before,
                        after_itin,
                        tol=tol,
                        _path=f"query[{q['query_id']}].itinerary[{itin_id}]",
                    )
                )

    return {
        "query_id": q["query_id"],
        "n_recorded": len(recorded),
        "n_replayed": len(replayed_itins),
        "best_tradeoff_id": replay_resp.get("best_tradeoff_id"),
        "best_reliable_id": replay_resp.get("best_reliable_id"),
        "diffs": diffs,
    }


def _replay_single_frame(
    base_url: str,
    conn: Any,
    frame: dict[str, Any],
    scratch_dir: Path,
    *,
    tol: float = 1e-6,
    max_queries: int | None = None,
    self_check: bool = False,
) -> dict[str, Any]:
    fid = int(frame["frame_id"])
    queries = _load_queries_for_frame(conn, frame, max_queries=max_queries)

    load_resp_1 = _load_frame_into_engine(base_url, frame, scratch_dir)
    pass1_resps: dict[str, dict[str, Any]] = {}
    query_comparisons: list[dict[str, Any]] = []

    for q in queries:
        url = _build_route_url(base_url, q)
        code, body = _http_json(url, timeout=60.0)
        if code != 200:
            raise RuntimeError(f"/api/route failed for query {q['query_id']} (HTTP {code}): {body}")
        pass1_resps[q["query_id"]] = body
        query_comparisons.append(_compare_live_vs_replay(q, body, tol=tol))

    result: dict[str, Any] = {
        "frame_id": fid,
        "service_date": frame["service_date"],
        "feed_timestamp": frame.get("feed_timestamp"),
        "rtrp_snapshot_ts": frame.get("rtrp_snapshot_ts"),
        "load_frame_status": load_resp_1.get("status"),
        "n_queries": len(queries),
        "query_comparisons": query_comparisons,
        "live_vs_replay_diffs": sum(len(c["diffs"]) for c in query_comparisons),
    }

    if self_check:
        load_resp_2 = _load_frame_into_engine(base_url, frame, scratch_dir)
        self_check_diffs: list[dict[str, Any]] = []
        self_check_diffs.extend(
            compute_structured_diff(
                load_resp_1,
                load_resp_2,
                tol=tol,
                _path=f"frame[{fid}].load_frame",
            )
        )
        max_abs_diff = max_abs_diff_from_diffs(self_check_diffs)
        for q in queries:
            url = _build_route_url(base_url, q)
            code, body2 = _http_json(url, timeout=60.0)
            if code != 200:
                raise RuntimeError(f"/api/route pass2 failed for query {q['query_id']} (HTTP {code}): {body2}")
            q_diffs = compute_structured_diff(
                pass1_resps[q["query_id"]],
                body2,
                tol=tol,
                _path=f"frame[{fid}].query[{q['query_id']}]",
            )
            self_check_diffs.extend(q_diffs)
            max_abs_diff = max(max_abs_diff, max_abs_diff_from_diffs(q_diffs))

        result["self_check"] = {
            "passed": len(self_check_diffs) == 0 and max_abs_diff < tol,
            "tolerance": tol,
            "max_abs_diff": None if math.isinf(max_abs_diff) else max_abs_diff,
            "n_diffs": len(self_check_diffs),
            "diffs": self_check_diffs[:50],
        }

    return result


def run_frame_replay(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    binary: Path = DEFAULT_BINARY,
    port: int = 18089,
    copula_config: Path = DEFAULT_COPULA_CONFIG,
    dossier_anomaly_id: int | None = None,
    frame_id: int | None = None,
    all_pinned: bool = False,
    self_check_frame_id: int | None = None,
    tol: float = 1e-6,
    max_queries: int | None = None,
) -> dict[str, Any]:
    """Replay selected vault frames against an isolated `OFFLINE_REPLAY_MODE=1` engine."""
    conn = open_audit_db(db_path)
    try:
        frames_to_run: list[dict[str, Any]] = []
        seen_fids: set[int] = set()

        def _add_frame(f: dict[str, Any] | None) -> None:
            if f is None:
                return
            fid = int(f["frame_id"])
            if fid not in seen_fids:
                seen_fids.add(fid)
                frames_to_run.append(f)

        if self_check_frame_id is not None:
            f = get_frame(conn, self_check_frame_id)
            if f is None:
                raise ValueError(f"Frame {self_check_frame_id} not found in {db_path}")
            _add_frame(f)
        if frame_id is not None:
            f = get_frame(conn, frame_id)
            if f is None:
                raise ValueError(f"Frame {frame_id} not found in {db_path}")
            _add_frame(f)
        if dossier_anomaly_id is not None:
            dossier = get_anomaly_dossier(conn, dossier_anomaly_id)
            if dossier is None:
                raise ValueError(f"Anomaly {dossier_anomaly_id} not found in {db_path}")
            for ex in dossier.get("exemplars") or []:
                _add_frame(ex)
            if not frames_to_run and dossier.get("latest_frame_id"):
                _add_frame(get_frame(conn, int(dossier["latest_frame_id"])))
        if all_pinned:
            for pf in list_pinned_frames(conn):
                _add_frame(pf)

        if not frames_to_run:
            return {
                "status": "no_frames_selected",
                "db_path": str(db_path),
                "replayed_frames": [],
            }

        bin_path = Path(binary)
        if not bin_path.exists():
            raise FileNotFoundError(f"Replay binary not found: {bin_path}")

        with tempfile.TemporaryDirectory(prefix="rtr_frame_replay_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            rt_cache_dir = tmp_path / "rt_cache"
            scratch_dir = tmp_path / "frames"
            rt_cache_dir.mkdir(parents=True, exist_ok=True)
            scratch_dir.mkdir(parents=True, exist_ok=True)

            env = os.environ.copy()
            env["HOST"] = "127.0.0.1"
            env["PORT"] = str(int(port))
            env["OFFLINE_REPLAY_MODE"] = "1"
            env["OFFLINE_REPLAY_DATE"] = str(frames_to_run[0]["service_date"])
            env["RT_CACHE_DIR"] = str(rt_cache_dir)
            env["RTRP_COPULA_CONFIG_PATH"] = str(copula_config)

            base_url = f"http://127.0.0.1:{int(port)}"
            proc = subprocess.Popen(
                [str(bin_path)],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            try:
                health = _wait_for_health(base_url, proc)
                replayed: list[dict[str, Any]] = []
                all_self_check_ok = True
                for fr in frames_to_run:
                    is_sc = self_check_frame_id is not None and int(fr["frame_id"]) == int(self_check_frame_id)
                    rep = _replay_single_frame(
                        base_url,
                        conn,
                        fr,
                        scratch_dir,
                        tol=tol,
                        max_queries=max_queries,
                        self_check=is_sc,
                    )
                    if is_sc and not rep["self_check"]["passed"]:
                        all_self_check_ok = False
                    replayed.append(rep)

                return {
                    "status": "ok" if all_self_check_ok else "self_check_failed",
                    "engine_git_sha": health.get("git_sha"),
                    "offline_replay_mode": health.get("offline_replay_mode"),
                    "port": int(port),
                    "n_frames": len(replayed),
                    "replayed_frames": replayed,
                }
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline vault frame replay & determinism verifier")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--copula-config", type=Path, default=DEFAULT_COPULA_CONFIG)
    parser.add_argument("--dossier", type=int, default=None, help="Replay exemplar frames for anomaly_id")
    parser.add_argument("--frame-id", type=int, default=None, help="Replay a specific frame_id")
    parser.add_argument("--all-pinned", action="store_true", help="Replay all pinned frames")
    parser.add_argument(
        "--self-check-frame",
        type=int,
        default=None,
        help="Replay frame twice and verify double-replay parity < tolerance",
    )
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--max-queries", type=int, default=None)
    args = parser.parse_args(argv)

    if (
        args.dossier is None
        and args.frame_id is None
        and not args.all_pinned
        and args.self_check_frame is None
    ):
        parser.error("Specify one of --dossier, --frame-id, --all-pinned, or --self-check-frame")

    report = run_frame_replay(
        db_path=args.db,
        binary=args.binary,
        port=args.port,
        copula_config=args.copula_config,
        dossier_anomaly_id=args.dossier,
        frame_id=args.frame_id,
        all_pinned=args.all_pinned,
        self_check_frame_id=args.self_check_frame,
        tol=args.tolerance,
        max_queries=args.max_queries,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if report.get("status") == "self_check_failed":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
