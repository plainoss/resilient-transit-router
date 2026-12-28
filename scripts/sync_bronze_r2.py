#!/usr/bin/env python3
"""Option A direct Bronze (+ optional static) archive uploader from bins/rtr to R2.

Stdlib-only so it runs cleanly under both systemd oneshot (`rtr-archive-sync.service`)
and macOS launchd (`com.w69b.rtr-archiver.plist`).

Guarantees:
- Snapshots the exact file list before calling `rclone copy --files-from`, so
  `.upload_ack.json` watermarks advance ONLY after every file in the snapshot
  is confirmed uploaded (exit code 0).
- Strictly excludes `*.tmp`, `*.rtrp*`, `.upload_ack.json*`, symlinks, and
  `license=commercial_gated` (unless `--allow-commercial-gated` is passed).
- Never regresses an existing ACK watermark.
- Honors `RCLONE_CONFIG` and `SSL_CERT_FILE` from the environment.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

ALLOWED_DATA_SUFFIXES = (".pb.zst", ".xml.zst", ".ndjson.zst", ".json.zst")
ALLOWED_SIDECAR_SUFFIX = ".meta.json"
FORBIDDEN_FRAGMENTS = (".rtrp.zlib", ".rtrp.zst", ".tmp")
UPLOAD_ACK_FILENAME = ".upload_ack.json"
SYNC_LOCK_FILENAME = ".sync_bronze_r2.lock"
STATIC_STATE_FILENAME = ".static_archive_state.json"
STATIC_FAILURE_STATUSES = frozenset({"error", "skipped_missing_tool"})
FILENAME_TS_RE = re.compile(r"_(\d{9,})_[0-9a-fA-F]{12}\.(?:pb|xml|ndjson|json)\.zst(?:\.meta\.json)?$")
MISSING_SIDECAR_GRACE_SEC = 60

# Canonical static GTFS / station catalog mapping: filename -> (license_tag, feed_id, ext)
STATIC_ARCHIVE_SPECS: dict[str, tuple[str, str, str]] = {
    "fv_free.zip": ("cc_by_4", "gtfs_de_fv", "zip"),
    "rv_free.zip": ("cc_by_4", "gtfs_de_rv", "zip"),
    "delfi_static.zip": ("cc_by_4", "delfi_static", "zip"),
    "stations.csv": ("odbl_1", "trainline_stations", "csv"),
}


def _load_dotenv_if_present(path: Path) -> None:
    if not path.is_file():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def _is_bronze_artifact(name: str) -> bool:
    if any(frag in name for frag in FORBIDDEN_FRAGMENTS):
        return False
    if name.startswith(".upload_ack"):
        return False
    return name.endswith(ALLOWED_DATA_SUFFIXES) or name.endswith(ALLOWED_SIDECAR_SUFFIX)


def _bucket_key(rel_path: Path) -> tuple[str, str]:
    license_tag = "_other"
    feed_id = "_legacy"
    for part in rel_path.parts:
        if part.startswith("license="):
            license_tag = part[len("license=") :]
        elif part.startswith("feed="):
            feed_id = part[len("feed=") :]
    return license_tag, feed_id


def _effective_ts_sec(path: Path) -> int:
    m = FILENAME_TS_RE.search(path.name)
    if m:
        return int(m.group(1))
    return int(path.stat().st_mtime)


def scan_bronze_snapshot(
    bronze_dir: Path,
    *,
    allow_commercial_gated: bool = False,
) -> tuple[list[str], dict[str, int], int]:
    """Return `(relative_paths, bucket_max_ts, total_bytes)` for uploadable Bronze files."""
    if not bronze_dir.is_dir():
        return [], {}, 0

    rel_paths: list[str] = []
    bucket_max_ts: dict[str, int] = {}
    min_incomplete_ts: dict[str, int] = {}
    total_bytes = 0

    for root, dirs, files in os.walk(bronze_dir, followlinks=False):
        root_p = Path(root)
        # Skip symlinked directories and commercial_gated unless explicitly allowed.
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            full_d = root_p / d
            if full_d.is_symlink():
                continue
            if not allow_commercial_gated and d == "license=commercial_gated":
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(files):
            if not _is_bronze_artifact(fname):
                continue
            full_p = root_p / fname
            if full_p.is_symlink():
                continue
            try:
                st = full_p.stat()
            except OSError:
                continue
            rel_p = full_p.relative_to(bronze_dir)
            lic, feed = _bucket_key(rel_p)
            if not allow_commercial_gated and lic == "commercial_gated":
                continue
            rel_paths.append(rel_p.as_posix())
            total_bytes += st.st_size
            # Advance ACK watermarks using data files (not orphan sidecars).
            # For new-format frames (`<cadence>_<ts>_<sha12>.<fmt>.zst`), wait up to
            # MISSING_SIDECAR_GRACE_SEC for `.meta.json` before advancing the watermark,
            # and never advance a bucket's watermark past an older incomplete frame.
            if fname.endswith(ALLOWED_DATA_SUFFIXES):
                ts = _effective_ts_sec(full_p)
                bkey = f"{lic}/{feed}"
                if FILENAME_TS_RE.search(fname):
                    sidecar = full_p.with_name(f"{fname}{ALLOWED_SIDECAR_SUFFIX}")
                    if not sidecar.is_file() and (time.time() - st.st_mtime) < MISSING_SIDECAR_GRACE_SEC:
                        prev_inc = min_incomplete_ts.get(bkey)
                        if prev_inc is None or ts < prev_inc:
                            min_incomplete_ts[bkey] = ts
                        continue
                prev = bucket_max_ts.get(bkey)
                if prev is None or ts > prev:
                    bucket_max_ts[bkey] = ts

    for bkey, inc_ts in min_incomplete_ts.items():
        if bkey not in bucket_max_ts:
            continue
        if bucket_max_ts[bkey] >= inc_ts:
            # Clamp strictly below the oldest incomplete frame; drop if none exist.
            if inc_ts > 0:
                bucket_max_ts[bkey] = inc_ts - 1
            else:
                bucket_max_ts.pop(bkey, None)

    return rel_paths, bucket_max_ts, total_bytes


def _load_json_dict(path: Path, *, strict: bool = False) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            if strict:
                raise RuntimeError(f"Expected JSON object in {path}")
            return {}
        return data
    except (OSError, json.JSONDecodeError) as exc:
        if strict:
            raise RuntimeError(f"Failed to read/parse {path}: {exc}") from exc
        return {}


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def update_upload_ack(bronze_dir: Path, new_watermarks: Mapping[str, int]) -> dict[str, int]:
    """Monotonically advance `.upload_ack.json` per `<license>/<feed>` bucket."""
    ack_path = bronze_dir / UPLOAD_ACK_FILENAME
    raw_prev = _load_json_dict(ack_path, strict=True)
    merged: dict[str, int] = {}
    for k, v in raw_prev.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            merged[str(k)] = int(v)
    for k, ts in new_watermarks.items():
        prev = merged.get(k)
        if prev is None or ts > prev:
            merged[k] = int(ts)
    _atomic_write_json(ack_path, merged)
    return merged


def build_rclone_files_from_cmd(
    bronze_dir: Path,
    remote: str,
    bucket: str,
    files_from: Path,
    *,
    transfers: int = 8,
    checkers: int = 8,
) -> list[str]:
    cmd = [shutil.which("rclone") or "rclone", "copy"]
    ssl_cert = os.environ.get("SSL_CERT_FILE", "").strip()
    if ssl_cert:
        cmd.extend(["--ca-cert", ssl_cert])
    dest = f"{remote}:{bucket}/bronze"
    cmd.extend(
        [
            str(bronze_dir),
            dest,
            "--files-from-raw",
            str(files_from),
            "--transfers",
            str(max(1, transfers)),
            "--checkers",
            str(max(1, checkers)),
            "--no-traverse",
        ]
    )
    return cmd


@contextmanager
def _sync_lock(bronze_dir: Path, *, non_blocking: bool = False):
    """Advisory file lock serializing concurrent upload/ACK updates within `bronze_dir`.

    Yields `True` when the lock is acquired (or locking is unavailable/not applicable),
    and `False` when `non_blocking=True` and another process currently holds the lock.
    """
    if fcntl is None or not bronze_dir.is_dir():
        yield True
        return
    lock_path = bronze_dir / SYNC_LOCK_FILENAME
    fh = lock_path.open("a+", encoding="utf-8")
    acquired = False
    try:
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
        try:
            fcntl.flock(fh.fileno(), flags)
            acquired = True
        except OSError as exc:
            if non_blocking and (
                isinstance(exc, BlockingIOError)
                or exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK)
            ):
                yield False
                return
            raise
        yield True
    finally:
        try:
            if acquired:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_static_file_to_r2(
    src_path: Path,
    *,
    license_tag: str,
    feed_id: str,
    ext: str,
    remote: str,
    bucket: str,
    state_dir: Path,
    day_utc: str | None = None,
    timeout_sec: float = 180.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compress (`zstd -9`) and upload a dated static snapshot to `r2://bucket/static/...`."""
    if not src_path.is_file():
        return {"file": src_path.name, "status": "missing"}
    zstd_bin = shutil.which("zstd")
    rclone_bin = shutil.which("rclone")
    if not zstd_bin or not rclone_bin:
        return {"file": src_path.name, "status": "skipped_missing_tool"}

    sha = _sha256_file(src_path)
    day = day_utc or datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    state_path = state_dir / STATIC_STATE_FILENAME
    state = _load_json_dict(state_path)
    state_key = f"{license_tag}/{feed_id}/{day}"
    if state.get(state_key) == sha:
        return {"file": src_path.name, "status": "already_archived", "sha256": sha}

    rel_dest = (
        f"static/license={license_tag}/feed={feed_id}/dt={day}/"
        f"snapshot_{sha[:12]}.{ext}.zst"
    )
    dest_uri = f"{remote}:{bucket}/{rel_dest}"
    if dry_run:
        return {"file": src_path.name, "status": "dry_run", "dest": dest_uri, "sha256": sha}

    with tempfile.TemporaryDirectory(prefix="rtr_static_zst_") as td:
        out_zst = Path(td) / f"snapshot_{sha[:12]}.{ext}.zst"
        subprocess.run(
            [zstd_bin, "-q", "-9", "-f", str(src_path), "-o", str(out_zst)],
            check=True,
            timeout=timeout_sec,
        )
        cmd = [rclone_bin, "copyto", str(out_zst), dest_uri]
        ssl_cert = os.environ.get("SSL_CERT_FILE", "").strip()
        if ssl_cert:
            cmd.extend(["--ca-cert", ssl_cert])
        subprocess.run(cmd, check=True, timeout=timeout_sec)

    state[state_key] = sha
    _atomic_write_json(state_path, state)
    return {"file": src_path.name, "status": "uploaded", "dest": dest_uri, "sha256": sha}


def sync_static_dir_to_r2(
    static_dir: Path,
    *,
    remote: str,
    bucket: str,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not static_dir.is_dir():
        return results
    for fname, (lic, feed_id, ext) in sorted(STATIC_ARCHIVE_SPECS.items()):
        p = static_dir / fname
        if not p.is_file():
            continue
        try:
            res = archive_static_file_to_r2(
                p,
                license_tag=lic,
                feed_id=feed_id,
                ext=ext,
                remote=remote,
                bucket=bucket,
                state_dir=static_dir,
                dry_run=dry_run,
            )
            results.append(res)
        except Exception as exc:
            results.append({"file": fname, "status": "error", "error": f"{type(exc).__name__}:{exc}"})
    return results


def sync_once(
    *,
    archive_dir: Path,
    remote: str,
    bucket: str,
    static_dir: Path | None = None,
    allow_commercial_gated: bool = False,
    dry_run: bool = False,
    timeout_sec: float = 300.0,
    non_blocking: bool = True,
) -> dict[str, Any]:
    bronze_dir = archive_dir / "bronze"
    ts = int(time.time())
    uploaded = False
    ack_after: dict[str, int] = {}

    with _sync_lock(bronze_dir, non_blocking=non_blocking) as acquired:
        if not acquired:
            return {
                "ts": ts,
                "mode": "dry_run" if dry_run else "sync_once",
                "status": "skipped_locked",
                "archive_dir": str(archive_dir),
                "remote": remote,
                "bucket": bucket,
                "files_in_snapshot": 0,
                "bytes_in_snapshot": 0,
                "uploaded": False,
                "ack_watermarks": {},
                "static": [],
            }

        rel_paths, watermarks, total_bytes = scan_bronze_snapshot(
            bronze_dir,
            allow_commercial_gated=allow_commercial_gated,
        )

        if rel_paths and not dry_run:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix="rtr_bronze_files_",
                suffix=".txt",
                delete=False,
            ) as tf:
                for rel in rel_paths:
                    tf.write(rel + "\n")
                list_path = Path(tf.name)
            try:
                cmd = build_rclone_files_from_cmd(bronze_dir, remote, bucket, list_path)
                subprocess.run(cmd, check=True, timeout=timeout_sec)
                uploaded = True
            finally:
                list_path.unlink(missing_ok=True)
            if uploaded and watermarks:
                ack_after = update_upload_ack(bronze_dir, watermarks)

        static_results = (
            sync_static_dir_to_r2(static_dir, remote=remote, bucket=bucket, dry_run=dry_run)
            if static_dir is not None
            else []
        )

    static_errors = [
        entry for entry in static_results if entry.get("status") in STATIC_FAILURE_STATUSES
    ]
    summary: dict[str, Any] = {
        "ts": ts,
        "mode": "dry_run" if dry_run else "sync_once",
        "archive_dir": str(archive_dir),
        "remote": remote,
        "bucket": bucket,
        "files_in_snapshot": len(rel_paths),
        "bytes_in_snapshot": total_bytes,
        "uploaded": uploaded,
        "ack_watermarks": ack_after if uploaded else watermarks,
        "static": static_results,
    }
    if static_errors:
        summary["static_error"] = True
        summary["static_error_count"] = len(static_errors)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-dir", type=Path, required=True, help="Root rtr archive dir containing bronze/")
    p.add_argument("--remote", type=str, default=None, help="rclone remote name (default: RTR_R2_REMOTE)")
    p.add_argument("--bucket", type=str, default=None, help="R2 bucket name (default: RTR_R2_BUCKET or R2_BUCKET)")
    p.add_argument("--sync-static-dir", type=Path, default=None, help="Optional data/raw dir for daily static/ snapshots")
    p.add_argument("--allow-commercial-gated", action="store_true", help="Include license=commercial_gated (default OFF)")
    p.add_argument(
        "--strict-static",
        action="store_true",
        help="Fail non-zero in --once mode (and log loudly in --loop) if static archive entries report error or skipped_missing_tool",
    )
    p.add_argument("--skip-if-unconfigured", action="store_true", help="Exit 0 cleanly when remote/bucket unset")
    p.add_argument("--once", action="store_true", help="Run a single sync pass")
    p.add_argument("--loop", action="store_true", help="Run continuously on --interval-sec")
    p.add_argument("--interval-sec", type=int, default=300)
    p.add_argument("--timeout-sec", type=float, default=300.0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    _load_dotenv_if_present(Path(__file__).resolve().parent.parent / ".env")
    args = _parse_args(argv)
    remote = (args.remote or os.environ.get("RTR_R2_REMOTE") or "").strip()
    bucket = (args.bucket or os.environ.get("RTR_R2_BUCKET") or os.environ.get("R2_BUCKET") or "").strip()
    if not remote or not bucket:
        msg = "[sync_bronze_r2] RTR_R2_REMOTE or RTR_R2_BUCKET/R2_BUCKET not set; skipping upload."
        if args.skip_if_unconfigured:
            print(msg, flush=True)
            return 0
        print(msg, file=sys.stderr, flush=True)
        return 2

    if not args.once and not args.loop:
        args.once = True

    while True:
        try:
            summary = sync_once(
                archive_dir=args.archive_dir,
                remote=remote,
                bucket=bucket,
                static_dir=args.sync_static_dir,
                allow_commercial_gated=args.allow_commercial_gated,
                dry_run=args.dry_run,
                timeout_sec=args.timeout_sec,
                non_blocking=True,
            )
            print(json.dumps(summary), flush=True)
            if args.strict_static and summary.get("static_error"):
                print(
                    f"[sync_bronze_r2] ERROR: static archive failed for "
                    f"{summary.get('static_error_count', 0)} file(s).",
                    file=sys.stderr,
                    flush=True,
                )
                if args.once:
                    return 1
            if args.once:
                return 0
        except Exception as exc:
            err = {
                "ts": int(time.time()),
                "mode": "sync_error",
                "error": f"{type(exc).__name__}:{exc}",
                "uploaded": False,
            }
            print(json.dumps(err), flush=True)
            if args.once:
                return 1
        time.sleep(max(10, int(args.interval_sec)))


if __name__ == "__main__":
    raise SystemExit(main())
