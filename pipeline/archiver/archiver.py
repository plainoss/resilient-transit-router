"""Phase 1A: Lean Bronze + Silver R2 Archiver.

Bronze:
  - Conditional GET (`If-None-Match` / `If-Modified-Since`) + `sha256` dedup
  - Compressed `.pb.zst` / `.json.zst` (explicitly rejects `.rtrp.zlib`)
  - Cadence tags: `raw_5min` (5-min raw) and `full_hourly` (top-of-hour full)
  - Strict Hive license prefix partitioning:
      bronze/license=<tag>/dt=YYYY-MM-DD/hr=HH/<cadence>_<ts>_<sha12>.<pb|json>.zst

Silver:
  - Hourly delta-encoded `rt_deltas` Parquet (`zstd-3`), strict `SILVER_SCHEMA`
  - Emits delta-only rows vs prior frame
  - Guarantees `<= 2` Parquet files/hr per license prefix
  - Layout:
      silver/license=<tag>/dt=YYYY-MM-DD/hr=HH/rt_deltas_part-000.parquet

No Iceberg, Kafka, Redpanda, ClickHouse, or continuous `.rtrp.zlib` uploads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

try:
    import zstandard as _zstd
except ImportError:  # pragma: no cover - fallback uses pyarrow zstd codec
    _zstd = None

from .schema import (
    COMMERCIAL_GATED_TAG,
    SILVER_SCHEMA,
    SplitRole,
    compute_delay_mod60_sec,
    license_prefix,
    validate_license_tag,
)

DEFAULT_RAW_INTERVAL_SEC = 300
DEFAULT_ZSTD_LEVEL = 3
MAX_PARQUET_FILES_PER_HOUR = 2
FORBIDDEN_SUFFIXES = (".rtrp.zlib", ".rtrp", ".rtrp.zst")


def compress_zst(data: bytes, level: int = DEFAULT_ZSTD_LEVEL) -> bytes:
    """Compress bytes to standard zstd frame format at the requested level."""
    if _zstd is not None:
        return _zstd.ZstdCompressor(level=level).compress(data)
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.run(
            [zstd_bin, "-q", f"-{int(level)}", "-c"],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return proc.stdout
    sink = pa.BufferOutputStream()
    with pa.CompressedOutputStream(sink, "zstd") as out:
        out.write(data)
    return sink.getvalue().to_pybytes()


def decompress_zst(data: bytes) -> bytes:
    """Decompress standard zstd frame bytes."""
    if _zstd is not None:
        return _zstd.ZstdDecompressor().decompress(data)
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.run(
            [zstd_bin, "-q", "-d", "-c"],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return proc.stdout
    with pa.CompressedInputStream(pa.BufferReader(data), "zstd") as inp:
        return inp.readall()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_dt_hr(ts_sec: int) -> tuple[str, str]:
    dt = datetime.fromtimestamp(int(ts_sec), tz=timezone.utc)
    return dt.strftime("%Y-%m-%d"), dt.strftime("%H")


def _select_cadence(ts_sec: int, *, force_full: bool = False) -> str:
    if force_full or (int(ts_sec) % 3600) < DEFAULT_RAW_INTERVAL_SEC:
        return "full_hourly"
    return "raw_5min"


@dataclass(frozen=True)
class ArchiverConfig:
    out_dir: Path
    r2_remote: str = ""
    r2_bucket: str = ""
    gtfs_rt_url: str = "https://realtime.gtfs.de/realtime-free.pb"
    gtfs_rt_license: str = "cc_by_4"
    openboards_license: str = COMMERCIAL_GATED_TAG
    zstd_level: int = DEFAULT_ZSTD_LEVEL
    upload_r2: bool = False
    dry_run: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        out_dir: Path | None = None,
        upload_r2: bool = False,
        dry_run: bool = False,
    ) -> "ArchiverConfig":
        env_out = os.environ.get("RTR_ARCHIVER_OUT_DIR", "").strip()
        resolved_out = out_dir or (Path(env_out) if env_out else Path("data/archive_staging"))
        return cls(
            out_dir=resolved_out,
            r2_remote=os.environ.get("RTR_R2_REMOTE", "").strip(),
            r2_bucket=os.environ.get("RTR_R2_BUCKET", "").strip(),
            gtfs_rt_url=os.environ.get(
                "GTFS_RT_FALLBACK_URL", "https://realtime.gtfs.de/realtime-free.pb"
            ).strip(),
            gtfs_rt_license=validate_license_tag(
                os.environ.get("RTR_GTFS_RT_LICENSE", "cc_by_4")
            ),
            openboards_license=COMMERCIAL_GATED_TAG,
            upload_r2=upload_r2,
            dry_run=dry_run,
        )


@dataclass
class HttpValidatorState:
    etag: str | None = None
    last_modified: str | None = None
    last_sha256: str | None = None


@dataclass(frozen=True)
class BronzeWriteResult:
    written: bool
    reason: str  # "ok" | "not_modified_304" | "duplicate_sha256" | "dry_run"
    path: Path | None
    sha256: str
    raw_bytes: int
    compressed_bytes: int
    license_tag: str
    cadence: str


class BronzeWriter:
    """Writes raw `.pb.zst` / `.json.zst` frames under strict `license=<tag>/` prefixes."""

    def __init__(
        self,
        root_dir: Path,
        *,
        zstd_level: int = DEFAULT_ZSTD_LEVEL,
        dry_run: bool = False,
        persist_state: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.zstd_level = int(zstd_level)
        self.dry_run = bool(dry_run)
        self.persist_state = bool(persist_state)
        self._state_path = self.root_dir / ".archiver_state.json"
        self._seen_sha: dict[str, set[str]] = {}
        self._validators: dict[str, HttpValidatorState] = {}
        if self.persist_state:
            self._load_state()

    def _load_state(self) -> None:
        if not self._state_path.exists():
            return
        try:
            doc = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        raw_seen = doc.get("seen_sha", {})
        if isinstance(raw_seen, dict):
            for tag, digests in raw_seen.items():
                if isinstance(digests, list):
                    self._seen_sha[str(tag)] = set(str(d) for d in digests)
        raw_val = doc.get("validators", {})
        if isinstance(raw_val, dict):
            for url, st in raw_val.items():
                if isinstance(st, dict):
                    self._validators[str(url)] = HttpValidatorState(
                        etag=st.get("etag"),
                        last_modified=st.get("last_modified"),
                        last_sha256=st.get("last_sha256"),
                    )

    def _save_state(self) -> None:
        if not self.persist_state or self.dry_run:
            return
        self.root_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "seen_sha": {tag: sorted(s)[-2000:] for tag, s in self._seen_sha.items()},
            "validators": {
                url: {
                    "etag": st.etag,
                    "last_modified": st.last_modified,
                    "last_sha256": st.last_sha256,
                }
                for url, st in self._validators.items()
            },
        }
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._state_path)

    def _validate_ext(self, fmt: str) -> str:
        ext = fmt.strip().lower().lstrip(".")
        if ext not in {"pb", "json"}:
            raise ValueError(f"Unsupported Bronze format {fmt!r}; only 'pb' and 'json' are allowed (no .rtrp.zlib)")
        return ext

    def write_frame(
        self,
        *,
        payload: bytes,
        license_tag: str,
        fmt: str,
        captured_ts: int,
        force_full: bool = False,
        source_key: str | None = None,
    ) -> BronzeWriteResult:
        """Compress and write a single Bronze frame with sha256 deduplication."""
        tag = validate_license_tag(license_tag)
        if source_key and any(source_key.lower().endswith(sfx) for sfx in FORBIDDEN_SUFFIXES):
            raise ValueError(f"Refusing to archive forbidden artifact type: {source_key}")
        ext = self._validate_ext(fmt)
        digest = sha256_hex(payload)
        seen = self._seen_sha.setdefault(tag, set())
        cadence = _select_cadence(captured_ts, force_full=force_full)

        if digest in seen:
            return BronzeWriteResult(
                written=False,
                reason="duplicate_sha256",
                path=None,
                sha256=digest,
                raw_bytes=len(payload),
                compressed_bytes=0,
                license_tag=tag,
                cadence=cadence,
            )

        dt_str, hr_str = _utc_dt_hr(captured_ts)
        rel = (
            Path("bronze")
            / license_prefix(tag)
            / f"dt={dt_str}"
            / f"hr={hr_str}"
            / f"{cadence}_{int(captured_ts)}_{digest[:12]}.{ext}.zst"
        )
        out_path = self.root_dir / rel
        comp = compress_zst(payload, level=self.zstd_level)

        if self.dry_run:
            seen.add(digest)
            return BronzeWriteResult(
                written=False,
                reason="dry_run",
                path=out_path,
                sha256=digest,
                raw_bytes=len(payload),
                compressed_bytes=len(comp),
                license_tag=tag,
                cadence=cadence,
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_bytes(comp)
        tmp_path.replace(out_path)
        seen.add(digest)
        self._save_state()
        return BronzeWriteResult(
            written=True,
            reason="ok",
            path=out_path,
            sha256=digest,
            raw_bytes=len(payload),
            compressed_bytes=len(comp),
            license_tag=tag,
            cadence=cadence,
        )

    def fetch_and_write_conditional(
        self,
        *,
        url: str,
        license_tag: str,
        fmt: str,
        captured_ts: int | None = None,
        timeout_sec: float = 15.0,
        headers: Mapping[str, str] | None = None,
        force_full: bool = False,
    ) -> BronzeWriteResult:
        """Perform HTTP conditional GET (`If-None-Match` / `If-Modified-Since`) and write Bronze frame."""
        tag = validate_license_tag(license_tag)
        ext = self._validate_ext(fmt)
        ts = int(captured_ts if captured_ts is not None else time.time())
        cadence = _select_cadence(ts, force_full=force_full)
        st = self._validators.setdefault(url, HttpValidatorState())

        req_headers = {"User-Agent": "resilient-transit-router/phase1a-archiver", "Accept-Encoding": "gzip"}
        if headers:
            req_headers.update(headers)
        if st.etag:
            req_headers["If-None-Match"] = st.etag
        if st.last_modified:
            req_headers["If-Modified-Since"] = st.last_modified

        req = urllib.request.Request(url, headers=req_headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = int(resp.getcode() or 200)
                if status == 304:
                    return BronzeWriteResult(
                        written=False,
                        reason="not_modified_304",
                        path=None,
                        sha256=st.last_sha256 or "",
                        raw_bytes=0,
                        compressed_bytes=0,
                        license_tag=tag,
                        cadence=cadence,
                    )
                raw = resp.read()
                enc = (resp.headers.get("Content-Encoding") or "").lower()
                if "gzip" in enc or (not enc and raw[:2] == b"\x1f\x8b"):
                    import gzip

                    try:
                        raw = gzip.decompress(raw)
                    except (gzip.BadGzipFile, OSError):
                        if "gzip" in enc:
                            raise
                st.etag = resp.headers.get("ETag") or st.etag
                st.last_modified = resp.headers.get("Last-Modified") or st.last_modified
        except urllib.error.HTTPError as exc:
            if exc.code == 304:
                return BronzeWriteResult(
                    written=False,
                    reason="not_modified_304",
                    path=None,
                    sha256=st.last_sha256 or "",
                    raw_bytes=0,
                    compressed_bytes=0,
                    license_tag=tag,
                    cadence=cadence,
                )
            raise

        res = self.write_frame(
            payload=raw,
            license_tag=tag,
            fmt=ext,
            captured_ts=ts,
            force_full=force_full,
        )
        if res.sha256:
            st.last_sha256 = res.sha256
        self._save_state()
        return res


@dataclass
class SilverDeltaEncoder:
    """Hourly delta-only encoder writing `<= 2` `zstd-3` Parquet files/hr per license prefix."""

    root_dir: Path
    zstd_level: int = DEFAULT_ZSTD_LEVEL
    dry_run: bool = False
    state_ttl_sec: int = 6 * 3600
    _prior_state: dict[tuple[str, str, str, int, str], tuple[int | None, int | None, bool, str]] = field(
        default_factory=dict
    )
    _state_last_seen_ts: dict[tuple[str, str, str, int, str], int] = field(default_factory=dict)
    _buffers: dict[tuple[str, str, str], list[dict[str, Any]]] = field(default_factory=dict)
    _written_files: dict[tuple[str, str, str], list[Path]] = field(default_factory=dict)
    total_seen_rows: int = 0
    total_emitted_rows: int = 0

    def _evict_expired_state(self, now_ts_sec: int) -> None:
        if self.state_ttl_sec <= 0:
            return
        cutoff = int(now_ts_sec) - int(self.state_ttl_sec)
        expired = [k for k, ts in self._state_last_seen_ts.items() if ts < cutoff]
        for k in expired:
            self._state_last_seen_ts.pop(k, None)
            self._prior_state.pop(k, None)

    def ingest_rows(self, rows: Sequence[Mapping[str, Any]], *, bucket_ts_sec: int) -> int:
        """Filter incoming observations to deltas vs prior frame and buffer per `(license, dt, hr)`."""
        self._evict_expired_state(bucket_ts_sec)
        dt_str, hr_str = _utc_dt_hr(bucket_ts_sec)
        emitted = 0
        for row in rows:
            self.total_seen_rows += 1
            tag = validate_license_tag(str(row["license_tag"]))
            j_uid = str(row["journey_uid"])
            sc_id = str(row["stop_cluster_id"])
            stop_seq = int(row.get("stop_sequence", 0))
            event_kind = str(row.get("event_kind", "dep"))
            is_no_data = bool(row.get("is_no_data", False))
            actual_sec = None if row.get("actual_sec") is None else int(row["actual_sec"])
            if is_no_data:
                pred_sec = None
                delay_mod60 = None
            else:
                pred_sec = None if row.get("pred_sec") is None else int(row["pred_sec"])
                delay_mod60 = row.get("delay_mod60_sec")
                if delay_mod60 is None and pred_sec is not None:
                    delay_mod60 = compute_delay_mod60_sec(pred_sec)
            split_role_val = row.get("split_role", SplitRole.NONE.value)
            if isinstance(split_role_val, SplitRole):
                split_role_val = split_role_val.value
            split_role = str(split_role_val)

            state_key = (tag, j_uid, sc_id, stop_seq, event_kind)
            state_val = (pred_sec, actual_sec, is_no_data, split_role)
            self._state_last_seen_ts[state_key] = int(bucket_ts_sec)
            if self._prior_state.get(state_key) == state_val:
                continue
            self._prior_state[state_key] = state_val

            norm = {
                "pred_sec": pred_sec,
                "actual_sec": actual_sec,
                "delay_mod60_sec": None if delay_mod60 is None else int(delay_mod60),
                "obs_age_sec": int(row.get("obs_age_sec", 0)),
                "is_no_data": is_no_data,
                "journey_uid": j_uid,
                "operator_uid": str(row["operator_uid"]),
                "split_role": split_role,
                "lineage_parent_uid": row.get("lineage_parent_uid"),
                "split_group_id": row.get("split_group_id"),
                "level_tag": str(row.get("level_tag", "surface")),
                "stop_cluster_id": sc_id,
                "ifopt_id": row.get("ifopt_id"),
                "license_tag": tag,
                "source_frame_ts_ms": int(row["source_frame_ts_ms"]),
                "stop_sequence": stop_seq,
                "event_kind": event_kind,
            }
            self._buffers.setdefault((tag, dt_str, hr_str), []).append(norm)
            emitted += 1
            self.total_emitted_rows += 1
        return emitted

    def _discover_existing_parts(self, key: tuple[str, str, str], part_dir: Path) -> list[Path]:
        existing = self._written_files.setdefault(key, [])
        if part_dir.exists():
            on_disk = sorted(part_dir.glob("rt_deltas_part-*.parquet"))
            for p in on_disk:
                if p not in existing:
                    existing.append(p)
        existing.sort()
        return existing

    def flush_all(self) -> list[Path]:
        """Flush buffered deltas to `zstd-3` Parquet, enforcing `<= 2` files/hr per license prefix."""
        written: list[Path] = []
        for key in sorted(list(self._buffers.keys())):
            rows = self._buffers.pop(key)
            if not rows:
                continue
            tag, dt_str, hr_str = key
            part_dir = self.root_dir / "silver" / license_prefix(tag) / f"dt={dt_str}" / f"hr={hr_str}"
            existing = self._discover_existing_parts(key, part_dir)

            new_table = pa.Table.from_pylist(rows, schema=SILVER_SCHEMA)
            if self.dry_run:
                part_path = part_dir / f"rt_deltas_part-{min(len(existing), MAX_PARQUET_FILES_PER_HOUR - 1):03d}.parquet"
                if part_path not in existing:
                    existing.append(part_path)
                written.append(part_path)
                continue

            part_dir.mkdir(parents=True, exist_ok=True)
            if len(existing) < MAX_PARQUET_FILES_PER_HOUR:
                part_idx = len(existing)
                part_path = part_dir / f"rt_deltas_part-{part_idx:03d}.parquet"
                tmp = part_path.with_suffix(".parquet.tmp")
                pq.write_table(
                    new_table,
                    tmp,
                    compression="zstd",
                    compression_level=self.zstd_level,
                    use_dictionary=True,
                )
                tmp.replace(part_path)
                existing.append(part_path)
                written.append(part_path)
            else:
                # Cap strictly at 2 files/hr by compacting into part-001.
                target = part_dir / f"rt_deltas_part-{MAX_PARQUET_FILES_PER_HOUR - 1:03d}.parquet"
                prev_table = pq.read_table(target)
                merged = pa.concat_tables([prev_table, new_table])
                tmp = target.with_suffix(".parquet.tmp")
                pq.write_table(
                    merged,
                    tmp,
                    compression="zstd",
                    compression_level=self.zstd_level,
                    use_dictionary=True,
                )
                tmp.replace(target)
                written.append(target)
        return written

    def max_files_per_hour(self) -> int:
        return max((len(v) for v in self._written_files.values()), default=0)


def build_rclone_upload_cmd(local_dir: Path, cfg: ArchiverConfig) -> list[str]:
    """Build `rclone copy` command without executing it (honoring `SSL_CERT_FILE`)."""
    if not cfg.r2_remote or not cfg.r2_bucket:
        raise ValueError("RTR_R2_REMOTE and RTR_R2_BUCKET must be set to upload to R2")
    cmd = ["rclone", "copy"]
    ssl_cert = os.environ.get("SSL_CERT_FILE", "").strip()
    if ssl_cert:
        cmd.extend(["--ca-cert", ssl_cert])
    dest = f"{cfg.r2_remote}:{cfg.r2_bucket}"
    cmd.extend(
        [
            str(local_dir),
            dest,
            "--exclude",
            "*.rtrp.zlib",
            "--exclude",
            "*.rtrp",
            "--exclude",
            "*.rtrp.zst",
            "--exclude",
            "*.tmp",
            "--exclude",
            ".archiver_state.json*",
        ]
    )
    return cmd


def maybe_upload_r2(local_dir: Path, cfg: ArchiverConfig, *, timeout_sec: float = 120.0) -> bool:
    """Upload staging dir to R2 only when `cfg.upload_r2` is True and not `cfg.dry_run`."""
    if not cfg.upload_r2 or cfg.dry_run:
        return False
    cmd = build_rclone_upload_cmd(local_dir, cfg)
    subprocess.run(cmd, check=True, timeout=timeout_sec)
    return True


def run_shadow_once(cfg: ArchiverConfig, *, bronze: BronzeWriter | None = None) -> dict[str, Any]:
    """Run one conditional fetch + Bronze write + optional R2 upload."""
    writer = bronze or BronzeWriter(cfg.out_dir, zstd_level=cfg.zstd_level, dry_run=cfg.dry_run)
    ts = int(time.time())
    res = writer.fetch_and_write_conditional(
        url=cfg.gtfs_rt_url,
        license_tag=cfg.gtfs_rt_license,
        fmt="pb",
        captured_ts=ts,
    )
    uploaded = maybe_upload_r2(cfg.out_dir, cfg)
    return {
        "mode": "shadow_once",
        "ts": ts,
        "written": res.written,
        "reason": res.reason,
        "license_tag": res.license_tag,
        "cadence": res.cadence,
        "raw_bytes": res.raw_bytes,
        "compressed_bytes": res.compressed_bytes,
        "uploaded_r2": uploaded,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1A Thin Pre-nigiri R2 Archiver")
    p.add_argument("--out-dir", type=Path, default=None, help="Local staging directory")
    p.add_argument("--dry-run", action="store_true", help="Do not write files or upload to R2")
    p.add_argument("--shadow-once", action="store_true", help="Fetch and archive a single GTFS-RT frame")
    p.add_argument("--shadow-loop", action="store_true", help="Continuously archive GTFS-RT frames")
    p.add_argument("--interval-sec", type=int, default=DEFAULT_RAW_INTERVAL_SEC)
    p.add_argument("--max-iterations", type=int, default=0, help="0 = unbounded")
    p.add_argument("--backfill-audit", action="store_true", help="Run backfill & parity verifier against eval_audit.sqlite")
    p.add_argument("--max-frames", type=int, default=6, help="Max frames for --backfill-audit")
    p.add_argument("--upload-r2", action="store_true", help="Upload to R2 via rclone (disabled by default)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = ArchiverConfig.from_env(
        out_dir=args.out_dir,
        upload_r2=args.upload_r2,
        dry_run=args.dry_run,
    )
    if args.backfill_audit:
        from .backfill_verify import run_backfill_verify

        report = run_backfill_verify(
            out_dir=args.out_dir,
            max_frames=args.max_frames,
            dry_run=args.dry_run,
        )
        print(json.dumps(report, indent=2))
        return 0 if report.get("all_checks_passed") else 1
    if args.shadow_once:
        print(json.dumps(run_shadow_once(cfg), indent=2))
        return 0
    if args.shadow_loop:
        bronze = BronzeWriter(cfg.out_dir, zstd_level=cfg.zstd_level, dry_run=cfg.dry_run)
        iters = 0
        while True:
            print(json.dumps(run_shadow_once(cfg, bronze=bronze)), flush=True)
            iters += 1
            if args.max_iterations and iters >= args.max_iterations:
                return 0
            time.sleep(max(1, args.interval_sec))
    if args.dry_run:
        print(json.dumps({"mode": "dry_run", "out_dir": str(cfg.out_dir), "upload_r2": False}))
        return 0
    print("Specify one of --shadow-once, --shadow-loop, --backfill-audit, or --dry-run", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
