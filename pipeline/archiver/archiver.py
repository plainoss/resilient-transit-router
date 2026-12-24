"""Phase 1A: Lean Bronze + Silver R2 Archiver.

Bronze:
  - Conditional GET (`If-None-Match` / `If-Modified-Since`) + `sha256` dedup
  - Compressed `.pb.zst` / `.json.zst` (default `zstd-9`, explicitly rejects `.rtrp.zlib`)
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
import logging
import math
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
from typing import Any, Callable, Mapping, Sequence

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
MIN_ZSTD_LEVEL = 1
MAX_ZSTD_LEVEL = 19
DEFAULT_ZSTD_LEVEL = 9
DEFAULT_SILVER_ZSTD_LEVEL = 3
DEFAULT_HTTP_TIMEOUT_SEC = 15.0
DEFAULT_SUBPROCESS_TIMEOUT_SEC = 60.0
MAX_PARQUET_FILES_PER_HOUR = 2
FORBIDDEN_SUFFIXES = (".rtrp.zlib", ".rtrp", ".rtrp.zst")


def validate_zstd_level(level: int | str) -> int:
    """Validate zstd compression level is an integer in `[1, 19]`."""
    if isinstance(level, (bool, float)):
        raise ValueError(
            f"Invalid zstd_level {level!r}; expected integer in [{MIN_ZSTD_LEVEL}, {MAX_ZSTD_LEVEL}]"
        )
    if isinstance(level, str):
        s = level.strip()
        if not s:
            raise ValueError(
                f"Invalid zstd_level {level!r}; expected integer in [{MIN_ZSTD_LEVEL}, {MAX_ZSTD_LEVEL}]"
            )
        try:
            lvl = int(s)
        except ValueError as exc:
            raise ValueError(
                f"Invalid zstd_level {level!r}; expected integer in [{MIN_ZSTD_LEVEL}, {MAX_ZSTD_LEVEL}]"
            ) from exc
    elif isinstance(level, int):
        lvl = level
    else:
        raise ValueError(
            f"Invalid zstd_level {level!r}; expected integer in [{MIN_ZSTD_LEVEL}, {MAX_ZSTD_LEVEL}]"
        )
    if not (MIN_ZSTD_LEVEL <= lvl <= MAX_ZSTD_LEVEL):
        raise ValueError(
            f"zstd_level {lvl} out of range; expected {MIN_ZSTD_LEVEL} <= zstd_level <= {MAX_ZSTD_LEVEL}"
        )
    return lvl


def _validate_timeout(timeout_sec: float, *, name: str = "timeout_sec") -> float:
    if isinstance(timeout_sec, bool):
        raise ValueError(f"{name} must be a finite number > 0, got {timeout_sec!r}")
    val = float(timeout_sec)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {timeout_sec!r}")
    return val


def compress_zst(
    data: bytes,
    level: int = DEFAULT_ZSTD_LEVEL,
    *,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> bytes:
    """Compress bytes to standard zstd frame format at the requested level."""
    lvl = validate_zstd_level(level)
    timeout = _validate_timeout(timeout_sec)
    if _zstd is not None:
        return _zstd.ZstdCompressor(level=lvl).compress(data)
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.run(
            [zstd_bin, "-q", f"-{lvl}", "-c"],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=timeout,
        )
        return proc.stdout
    return pa.Codec("zstd", compression_level=lvl).compress(data, asbytes=True)


def decompress_zst(
    data: bytes,
    *,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> bytes:
    """Decompress standard zstd frame bytes."""
    timeout = _validate_timeout(timeout_sec)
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
            timeout=timeout,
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
    gtfs_rt_license: str = "cc_by_sa_4"
    openboards_url: str = ""
    openboards_license: str = COMMERCIAL_GATED_TAG
    zstd_level: int = DEFAULT_ZSTD_LEVEL
    silver_zstd_level: int = DEFAULT_SILVER_ZSTD_LEVEL
    http_timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC
    upload_r2: bool = False
    dry_run: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "zstd_level", validate_zstd_level(self.zstd_level))
        object.__setattr__(self, "silver_zstd_level", validate_zstd_level(self.silver_zstd_level))
        object.__setattr__(self, "gtfs_rt_license", validate_license_tag(self.gtfs_rt_license))
        ob_tag = validate_license_tag(self.openboards_license)
        if ob_tag != COMMERCIAL_GATED_TAG:
            raise ValueError(
                f"openboards_license must be {COMMERCIAL_GATED_TAG!r} for isolation, got {self.openboards_license!r}"
            )
        object.__setattr__(self, "openboards_license", ob_tag)
        object.__setattr__(
            self,
            "http_timeout_sec",
            _validate_timeout(self.http_timeout_sec, name="http_timeout_sec"),
        )

    @classmethod
    def from_env(
        cls,
        *,
        out_dir: Path | None = None,
        zstd_level: int | None = None,
        silver_zstd_level: int | None = None,
        openboards_url: str | None = None,
        http_timeout_sec: float | None = None,
        upload_r2: bool = False,
        dry_run: bool = False,
    ) -> "ArchiverConfig":
        env_out = os.environ.get("RTR_ARCHIVER_OUT_DIR", "").strip()
        resolved_out = out_dir or (Path(env_out) if env_out else Path("data/archive_staging"))
        if zstd_level is None:
            env_zstd = os.environ.get("RTR_ARCHIVER_ZSTD_LEVEL", "").strip()
            resolved_zstd = validate_zstd_level(env_zstd) if env_zstd else DEFAULT_ZSTD_LEVEL
        else:
            resolved_zstd = validate_zstd_level(zstd_level)
        resolved_silver_zstd = (
            DEFAULT_SILVER_ZSTD_LEVEL
            if silver_zstd_level is None
            else validate_zstd_level(silver_zstd_level)
        )
        resolved_ob_url = (
            os.environ.get("RTR_OPENBOARDS_URL", "").strip()
            if openboards_url is None
            else openboards_url.strip()
        )
        resolved_timeout = (
            DEFAULT_HTTP_TIMEOUT_SEC
            if http_timeout_sec is None
            else _validate_timeout(http_timeout_sec, name="http_timeout_sec")
        )
        return cls(
            out_dir=resolved_out,
            r2_remote=os.environ.get("RTR_R2_REMOTE", "").strip(),
            r2_bucket=os.environ.get("RTR_R2_BUCKET", "").strip(),
            gtfs_rt_url=os.environ.get(
                "GTFS_RT_FALLBACK_URL", "https://realtime.gtfs.de/realtime-free.pb"
            ).strip(),
            gtfs_rt_license=validate_license_tag(
                os.environ.get("RTR_GTFS_RT_LICENSE", "cc_by_sa_4")
            ),
            openboards_url=resolved_ob_url,
            openboards_license=COMMERCIAL_GATED_TAG,
            zstd_level=resolved_zstd,
            silver_zstd_level=resolved_silver_zstd,
            http_timeout_sec=resolved_timeout,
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
        self.zstd_level = validate_zstd_level(zstd_level)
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
        if ext not in {"pb", "xml", "json"}:
            raise ValueError(
                f"Unsupported Bronze format {fmt!r}; only 'pb', 'xml', and 'json' are allowed (no .rtrp.zlib)"
            )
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
        feed_id: str | None = None,
    ) -> BronzeWriteResult:
        """Compress and write a single Bronze frame with sha256 deduplication."""
        tag = validate_license_tag(license_tag)
        if source_key and any(source_key.lower().endswith(sfx) for sfx in FORBIDDEN_SUFFIXES):
            raise ValueError(f"Refusing to archive forbidden artifact type: {source_key}")
        ext = self._validate_ext(fmt)
        digest = sha256_hex(payload)
        seen_key = f"{tag}/{feed_id}" if feed_id else tag
        seen = self._seen_sha.setdefault(seen_key, set())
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
        base = Path("bronze") / license_prefix(tag)
        if feed_id:
            clean_feed = str(feed_id).strip()
            if not clean_feed or "/" in clean_feed or "\\" in clean_feed or ".." in clean_feed:
                raise ValueError(f"Invalid Bronze feed_id {feed_id!r}")
            base = base / f"feed={clean_feed}"
        rel = (
            base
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

    def fetch_and_write_conditional_with_payload(
        self,
        *,
        url: str,
        license_tag: str,
        fmt: str,
        captured_ts: int | None = None,
        timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
        headers: Mapping[str, str] | None = None,
        force_full: bool = False,
    ) -> tuple[BronzeWriteResult, bytes | None]:
        """Perform HTTP conditional GET (`If-None-Match` / `If-Modified-Since`), write Bronze frame, and return raw payload."""
        tag = validate_license_tag(license_tag)
        ext = self._validate_ext(fmt)
        timeout = _validate_timeout(timeout_sec)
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
        resp_etag: str | None = None
        resp_last_modified: str | None = None
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(resp.getcode() or 200)
                if status == 304:
                    return (
                        BronzeWriteResult(
                            written=False,
                            reason="not_modified_304",
                            path=None,
                            sha256=st.last_sha256 or "",
                            raw_bytes=0,
                            compressed_bytes=0,
                            license_tag=tag,
                            cadence=cadence,
                        ),
                        None,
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
                resp_etag = resp.headers.get("ETag")
                resp_last_modified = resp.headers.get("Last-Modified")
        except urllib.error.HTTPError as exc:
            if exc.code == 304:
                return (
                    BronzeWriteResult(
                        written=False,
                        reason="not_modified_304",
                        path=None,
                        sha256=st.last_sha256 or "",
                        raw_bytes=0,
                        compressed_bytes=0,
                        license_tag=tag,
                        cadence=cadence,
                    ),
                    None,
                )
            raise

        res = self.write_frame(
            payload=raw,
            license_tag=tag,
            fmt=ext,
            captured_ts=ts,
            force_full=force_full,
        )
        # Update HTTP validators only after write_frame() succeeds.
        if resp_etag:
            st.etag = resp_etag
        if resp_last_modified:
            st.last_modified = resp_last_modified
        if res.sha256:
            st.last_sha256 = res.sha256
        self._save_state()
        return res, raw

    def fetch_and_write_conditional(
        self,
        *,
        url: str,
        license_tag: str,
        fmt: str,
        captured_ts: int | None = None,
        timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
        headers: Mapping[str, str] | None = None,
        force_full: bool = False,
    ) -> BronzeWriteResult:
        """Perform HTTP conditional GET (`If-None-Match` / `If-Modified-Since`) and write Bronze frame."""
        res, _ = self.fetch_and_write_conditional_with_payload(
            url=url,
            license_tag=license_tag,
            fmt=fmt,
            captured_ts=captured_ts,
            timeout_sec=timeout_sec,
            headers=headers,
            force_full=force_full,
        )
        return res


@dataclass
class SilverDeltaEncoder:
    """Hourly delta-only encoder writing `<= 2` `zstd-3` Parquet files/hr per license prefix."""

    root_dir: Path
    zstd_level: int = DEFAULT_SILVER_ZSTD_LEVEL
    dry_run: bool = False
    state_ttl_sec: int = 6 * 3600
    persist_state: bool = False
    max_persisted_keys: int = 250_000
    _prior_state: dict[tuple[str, str, str, int, str, str], tuple[int | None, int | None, bool, str]] = field(
        default_factory=dict
    )
    _state_last_seen_ts: dict[tuple[str, str, str, int, str, str], int] = field(default_factory=dict)
    _buffers: dict[tuple[str, str, str], list[dict[str, Any]]] = field(default_factory=dict)
    _written_files: dict[tuple[str, str, str], list[Path]] = field(default_factory=dict)
    total_seen_rows: int = 0
    total_emitted_rows: int = 0

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)
        self.zstd_level = validate_zstd_level(self.zstd_level)
        if self.persist_state:
            self._load_prior_state()

    @property
    def _prior_state_path(self) -> Path:
        return self.root_dir / ".silver_prior_state.json"

    def _load_prior_state(self) -> None:
        if not self._prior_state_path.exists():
            return
        try:
            doc = json.loads(self._prior_state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logging.getLogger(__name__).warning(
                "ignoring unreadable Silver prior state %s: %s",
                self._prior_state_path,
                exc,
            )
            return
        entries = doc.get("entries", [])
        if not isinstance(entries, list):
            return
        for item in entries:
            if not isinstance(item, list) or len(item) != 11:
                continue
            tag, j_uid, sc_id, stop_seq, event_kind, src_id, pred, act, no_data, split_role, seen_ts = item
            key = (str(tag), str(j_uid), str(sc_id), int(stop_seq), str(event_kind), str(src_id))
            self._prior_state[key] = (
                None if pred is None else int(pred),
                None if act is None else int(act),
                bool(no_data),
                str(split_role),
            )
            self._state_last_seen_ts[key] = int(seen_ts)

    def save_prior_state(self) -> None:
        if not self.persist_state or self.dry_run:
            return
        self.root_dir.mkdir(parents=True, exist_ok=True)
        # Keep the newest keys bounded by max_persisted_keys.
        ordered = sorted(
            self._state_last_seen_ts.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if self.max_persisted_keys > 0:
            ordered = ordered[: self.max_persisted_keys]
        entries: list[list[Any]] = []
        for key, seen_ts in ordered:
            val = self._prior_state.get(key)
            if val is None:
                continue
            tag, j_uid, sc_id, stop_seq, event_kind, src_id = key
            pred, act, no_data, split_role = val
            entries.append(
                [tag, j_uid, sc_id, stop_seq, event_kind, src_id, pred, act, no_data, split_role, seen_ts]
            )
        tmp = self._prior_state_path.with_name(f"{self._prior_state_path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps({"version": 1, "entries": entries}), encoding="utf-8")
        tmp.replace(self._prior_state_path)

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

            source_id_raw = row.get("source_id")
            source_id = None if source_id_raw is None else (str(source_id_raw).strip() or None)
            state_key = (tag, j_uid, sc_id, stop_seq, event_kind, source_id or "")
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
                "source_id": source_id,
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
                if "source_id" not in prev_table.column_names and prev_table.column_names == SILVER_SCHEMA.names[:-1]:
                    prev_table = prev_table.append_column(
                        "source_id", pa.nulls(prev_table.num_rows, type=pa.string())
                    )
                if prev_table.schema != SILVER_SCHEMA:
                    prev_table = prev_table.select(SILVER_SCHEMA.names).cast(SILVER_SCHEMA)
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
        if self.persist_state:
            self.save_prior_state()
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
            "--exclude",
            ".silver_prior_state.json*",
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


def run_shadow_once(
    cfg: ArchiverConfig,
    *,
    bronze: BronzeWriter | None = None,
    silver: SilverDeltaEncoder | None = None,
    openboards_fetcher: Callable[[], bytes | None] | None = None,
    ts_sec: int | None = None,
) -> dict[str, Any]:
    """Run one conditional fetch + Bronze write + Silver delta Parquet flush + optional OpenBoards hook + optional R2 upload."""
    from .backfill_verify import _extract_silver_rows_from_ob, _extract_silver_rows_from_pb

    writer = bronze or BronzeWriter(cfg.out_dir, zstd_level=cfg.zstd_level, dry_run=cfg.dry_run)
    encoder = silver or SilverDeltaEncoder(
        cfg.out_dir, zstd_level=cfg.silver_zstd_level, dry_run=cfg.dry_run, persist_state=True
    )
    ts = int(ts_sec if ts_sec is not None else time.time())
    errors: list[str] = []
    res: BronzeWriteResult | None = None
    raw_pb: bytes | None = None
    try:
        res, raw_pb = writer.fetch_and_write_conditional_with_payload(
            url=cfg.gtfs_rt_url,
            license_tag=cfg.gtfs_rt_license,
            fmt="pb",
            captured_ts=ts,
            timeout_sec=cfg.http_timeout_sec,
        )
    except Exception as exc:
        errors.append(f"gtfs_rt_fetch_error:{type(exc).__name__}:{exc}")

    silver_rows_seen = 0
    silver_rows_emitted = 0
    if raw_pb and res is not None and res.reason in {"ok", "dry_run"}:
        try:
            srows, _ = _extract_silver_rows_from_pb(
                raw_pb,
                license_tag=cfg.gtfs_rt_license,
                frame_ts_sec=ts,
            )
            silver_rows_seen += len(srows)
            silver_rows_emitted += encoder.ingest_rows(srows, bucket_ts_sec=ts)
        except Exception as exc:
            errors.append(f"gtfs_rt_decode_error:{type(exc).__name__}:{exc}")

    # Optional OpenBoards hook — strictly isolated under `license=commercial_gated/`
    ob_summary: dict[str, Any] = {
        "enabled": False,
        "written": False,
        "reason": "disabled",
        "license_tag": COMMERCIAL_GATED_TAG,
        "raw_bytes": 0,
        "compressed_bytes": 0,
        "bronze_path": None,
        "silver_rows_emitted": 0,
        "error": None,
    }
    ob_res: BronzeWriteResult | None = None
    raw_ob: bytes | None = None
    if openboards_fetcher is not None:
        ob_summary["enabled"] = True
        try:
            raw_ob = openboards_fetcher()
            if raw_ob:
                ob_res = writer.write_frame(
                    payload=raw_ob,
                    license_tag=COMMERCIAL_GATED_TAG,
                    fmt="json",
                    captured_ts=ts,
                    source_key="openboards.json",
                )
            else:
                ob_summary["reason"] = "no_payload"
        except Exception as exc:
            err = f"openboards_fetch_error:{type(exc).__name__}:{exc}"
            ob_summary["reason"] = "error"
            ob_summary["error"] = err
            errors.append(err)
    elif cfg.openboards_url:
        ob_summary["enabled"] = True
        try:
            ob_res, raw_ob = writer.fetch_and_write_conditional_with_payload(
                url=cfg.openboards_url,
                license_tag=COMMERCIAL_GATED_TAG,
                fmt="json",
                captured_ts=ts,
                timeout_sec=cfg.http_timeout_sec,
            )
        except Exception as exc:
            err = f"openboards_fetch_error:{type(exc).__name__}:{exc}"
            ob_summary["reason"] = "error"
            ob_summary["error"] = err
            errors.append(err)

    if ob_res is not None:
        ob_summary.update(
            {
                "written": ob_res.written,
                "reason": ob_res.reason,
                "license_tag": ob_res.license_tag,
                "raw_bytes": ob_res.raw_bytes,
                "compressed_bytes": ob_res.compressed_bytes,
                "bronze_path": str(ob_res.path) if ob_res.path is not None else None,
            }
        )
        if raw_ob and ob_res.reason in {"ok", "dry_run"}:
            ob_rows: list[dict[str, Any]] | None = None
            try:
                ob_rows = _extract_silver_rows_from_ob(raw_ob, frame_ts_sec=ts)
            except Exception as exc:
                err = f"openboards_decode_error:{type(exc).__name__}:{exc}"
                ob_summary["error"] = err
                errors.append(err)
            if ob_rows is not None:
                # Never swallow license isolation violations.
                for row in ob_rows:
                    if row.get("license_tag") != COMMERCIAL_GATED_TAG:
                        raise ValueError(
                            f"OpenBoards row violated {COMMERCIAL_GATED_TAG!r} isolation: {row.get('license_tag')!r}"
                        )
                silver_rows_seen += len(ob_rows)
                ob_emitted = encoder.ingest_rows(ob_rows, bucket_ts_sec=ts)
                silver_rows_emitted += ob_emitted
                ob_summary["silver_rows_emitted"] = ob_emitted

    silver_files = encoder.flush_all()
    uploaded = maybe_upload_r2(cfg.out_dir, cfg)
    return {
        "mode": "shadow_once",
        "ts": ts,
        "zstd_level": writer.zstd_level,
        "silver_zstd_level": encoder.zstd_level,
        "written": res.written if res is not None else False,
        "reason": res.reason if res is not None else "error",
        "license_tag": res.license_tag if res is not None else cfg.gtfs_rt_license,
        "cadence": res.cadence if res is not None else _select_cadence(ts),
        "raw_bytes": res.raw_bytes if res is not None else 0,
        "compressed_bytes": res.compressed_bytes if res is not None else 0,
        "bronze_path": str(res.path) if res is not None and res.path is not None else None,
        "silver_rows_seen": silver_rows_seen,
        "silver_rows_emitted": silver_rows_emitted,
        "silver_files_written": [str(p) for p in silver_files],
        "silver_max_files_per_hour": encoder.max_files_per_hour(),
        "openboards": ob_summary,
        "errors": errors,
        "uploaded_r2": uploaded,
    }


def run_shadow_loop(
    cfg: ArchiverConfig,
    *,
    interval_sec: int = DEFAULT_RAW_INTERVAL_SEC,
    max_iterations: int = 0,
    openboards_fetcher: Callable[[], bytes | None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Continuously run Bronze + Silver delta shadow ticks (plus optional OpenBoards hook)."""
    bronze = BronzeWriter(cfg.out_dir, zstd_level=cfg.zstd_level, dry_run=cfg.dry_run)
    silver = SilverDeltaEncoder(
        cfg.out_dir, zstd_level=cfg.silver_zstd_level, dry_run=cfg.dry_run, persist_state=True
    )
    results: list[dict[str, Any]] = []
    iters = 0
    while True:
        try:
            summary = run_shadow_once(
                cfg,
                bronze=bronze,
                silver=silver,
                openboards_fetcher=openboards_fetcher,
            )
        except Exception as exc:
            summary = {
                "mode": "shadow_loop_error",
                "ts": int(time.time()),
                "error": f"{type(exc).__name__}:{exc}",
                "uploaded_r2": False,
            }
        print(json.dumps(summary), flush=True)
        results.append(summary)
        iters += 1
        if max_iterations and iters >= max_iterations:
            return results
        sleep_fn(max(1, int(interval_sec)))


def _parse_zstd_level_arg(raw: str) -> int:
    try:
        return validate_zstd_level(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1A Thin Pre-nigiri R2 Archiver")
    p.add_argument("--out-dir", type=Path, default=None, help="Local staging directory")
    p.add_argument(
        "--zstd-level",
        type=_parse_zstd_level_arg,
        default=None,
        help=(
            f"Zstd compression level for Bronze raw frames ({MIN_ZSTD_LEVEL}..{MAX_ZSTD_LEVEL}, "
            f"default {DEFAULT_ZSTD_LEVEL} or RTR_ARCHIVER_ZSTD_LEVEL); Silver stays zstd-{DEFAULT_SILVER_ZSTD_LEVEL}"
        ),
    )
    p.add_argument("--openboards-url", type=str, default=None, help="Optional OpenBoards JSON URL (isolated under license=commercial_gated/)")
    p.add_argument("--dry-run", action="store_true", help="Do not write files or upload to R2")
    p.add_argument("--shadow-once", action="store_true", help="Fetch and archive a single GTFS-RT frame")
    p.add_argument("--shadow-loop", action="store_true", help="Continuously archive GTFS-RT frames")
    p.add_argument("--interval-sec", type=int, default=DEFAULT_RAW_INTERVAL_SEC)
    p.add_argument("--max-iterations", type=int, default=0, help="0 = unbounded")
    p.add_argument("--backfill-audit", action="store_true", help="Run backfill & parity verifier against eval_audit.sqlite")
    p.add_argument("--db", type=Path, default=None, help="Optional eval_audit.sqlite path for --backfill-audit")
    p.add_argument("--max-frames", type=int, default=6, help="Max frames for --backfill-audit")
    p.add_argument("--upload-r2", action="store_true", help="Upload to R2 via rclone (disabled by default)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = ArchiverConfig.from_env(
        out_dir=args.out_dir,
        zstd_level=args.zstd_level,
        openboards_url=args.openboards_url,
        upload_r2=args.upload_r2,
        dry_run=args.dry_run,
    )
    if args.backfill_audit:
        from .backfill_verify import DEFAULT_EVAL_DB, run_backfill_verify

        report = run_backfill_verify(
            db_path=args.db or DEFAULT_EVAL_DB,
            out_dir=args.out_dir,
            max_frames=args.max_frames,
            zstd_level=cfg.zstd_level,
            silver_zstd_level=cfg.silver_zstd_level,
            dry_run=args.dry_run,
        )
        print(json.dumps(report, indent=2))
        return 0 if report.get("all_checks_passed") else 1
    if args.shadow_once:
        print(json.dumps(run_shadow_once(cfg), indent=2))
        return 0
    if args.shadow_loop:
        run_shadow_loop(
            cfg,
            interval_sec=args.interval_sec,
            max_iterations=args.max_iterations,
        )
        return 0
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "out_dir": str(cfg.out_dir),
                    "zstd_level": cfg.zstd_level,
                    "silver_zstd_level": cfg.silver_zstd_level,
                    "upload_r2": False,
                }
            )
        )
        return 0
    print("Specify one of --shadow-once, --shadow-loop, --backfill-audit, or --dry-run", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
