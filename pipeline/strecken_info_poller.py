"""Fail-safe, opt-in cached poller for DB InfraGO `strecken-info.de` Baustellen & Störungen.

Disabled by default; set `STRECKEN_INFO_ENABLED=1` to opt in. Joins live
disruption / construction events by `ril100` (DS100) and station/corridor
topology (`data/processed/db_stations_2026_11.parquet` + `data/processed/corridor_topology.parquet`),
with bounded timeouts, TTL caching, and graceful no-op fallback on network errors,
timeouts, or upstream schema drift.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pyarrow.parquet as pq

log = logging.getLogger("strecken_info_poller")

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
DEFAULT_CORRIDOR_PARQUET = PROC_DIR / "corridor_topology.parquet"
DEFAULT_STATIONS_PARQUET = PROC_DIR / "db_stations_2026_11.parquet"
DEFAULT_STRECKEN_INFO_URL = "https://strecken-info.de/api/map"

_RIL100_TOKEN_RE = re.compile(r"^[A-Z0-9]{2,6}$")


def _norm_station_local(name: str | None) -> str:
    if not name:
        return ""
    s = str(name).strip().lower()
    if not s:
        return ""
    for prefix in ("s+u ", "s ", "u "):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
            break
    s = re.sub(r"\(tief\)", "", s)
    s = re.sub(r"\(gl\.[^)]*\)", "", s)
    s = re.sub(r"\bhauptbahnhof\b", "hbf", s)
    s = re.sub(r"\b(bahnhof|bhf|bf|tief|busbf)\b", "", s)
    s = s.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    for frm, to in (
        ("nordbahnhof", "nord"),
        ("suedbahnhof", "sued"),
        ("ostbahnhof", "ost"),
        ("westbahnhof", "west"),
    ):
        s = s.replace(frm, to)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    parts = s.split()
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = parts[1:]
    return " ".join(parts)


def _parse_iso_ts(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        v = float(raw)
        if v > 1e12:
            v /= 1000.0
        return int(v) if v > 1e8 else None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except Exception:
            return None
    return None


@dataclass(frozen=True)
class StreckenInfoSummary:
    has_baustelle: int = 0
    has_stoerung: int = 0
    is_closure: int = 0
    n_events: int = 0


class StreckenInfoPoller:
    """Fail-safe cached adapter for DB InfraGO `strecken-info.de` disruptions/construction."""

    def __init__(
        self,
        url: str | None = None,
        corridor_path: Path = DEFAULT_CORRIDOR_PARQUET,
        stations_path: Path = DEFAULT_STATIONS_PARQUET,
        cache_ttl_sec: float = 300.0,
        timeout_sec: float = 2.5,
    ) -> None:
        self.url = (url or os.environ.get("STRECKEN_INFO_URL") or DEFAULT_STRECKEN_INFO_URL).strip()
        self.corridor_path = Path(corridor_path)
        self.stations_path = Path(stations_path)
        self.cache_ttl_sec = max(10.0, float(cache_ttl_sec))
        self.timeout_sec = max(0.2, float(timeout_sec))

        self._lock = threading.Lock()
        self._ref_loaded = False
        self.ril100_to_station_key: dict[str, str] = {}
        self.corridor_pairs: set[str] = set()
        self.station_adj: dict[str, set[str]] = {}

        self._last_fetch_mono: float = 0.0
        self._last_ok: bool = False
        self.station_events: dict[str, StreckenInfoSummary] = {}
        self.corridor_events: dict[str, StreckenInfoSummary] = {}
        self.last_raw_count: int = 0

    def ensure_refs_loaded(self) -> None:
        if self._ref_loaded:
            return
        with self._lock:
            if self._ref_loaded:
                return
            self._ref_loaded = True
            if self.stations_path.exists():
                try:
                    tbl = pq.read_table(self.stations_path, columns=["name", "ril100"])
                    names = tbl.column("name").to_pylist()
                    rils = tbl.column("ril100").to_pylist()
                    for nm, ril in zip(names, rils):
                        if not ril or not nm:
                            continue
                        sk = _norm_station_local(str(nm))
                        if not sk:
                            continue
                        for tok in re.split(r"[,;/\s]+", str(ril).strip().upper()):
                            tok = tok.strip()
                            if tok and _RIL100_TOKEN_RE.match(tok):
                                self.ril100_to_station_key.setdefault(tok, sk)
                except Exception as exc:
                    log.debug("strecken_info_poller failed loading stations parquet %s: %s", self.stations_path, exc)

            if self.corridor_path.exists():
                try:
                    tbl = pq.read_table(
                        self.corridor_path,
                        columns=["from_station_key", "to_station_key", "undirected_station_pair"],
                    )
                    f_col = tbl.column("from_station_key").to_pylist()
                    t_col = tbl.column("to_station_key").to_pylist()
                    u_col = tbl.column("undirected_station_pair").to_pylist()
                    for fsk, tsk, upair in zip(f_col, t_col, u_col):
                        fs = str(fsk or "").strip()
                        ts = str(tsk or "").strip()
                        up = str(upair or "").strip()
                        if not up and fs and ts:
                            up = f"{min(fs, ts)}|{max(fs, ts)}"
                        if up:
                            self.corridor_pairs.add(up)
                        if fs and ts:
                            self.station_adj.setdefault(fs, set()).add(ts)
                            self.station_adj.setdefault(ts, set()).add(fs)
                except Exception as exc:
                    log.debug("strecken_info_poller failed loading corridor parquet %s: %s", self.corridor_path, exc)

    @staticmethod
    def _extract_event_list(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [x for x in payload if isinstance(x, dict)]
        if not isinstance(payload, dict):
            return []
        events: list[dict[str, Any]] = []
        for key in ("stoerungen", "baustellen", "events", "items", "data", "features", "disruptions", "result"):
            val = payload.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        props = item.get("properties")
                        if isinstance(props, dict) and key == "features":
                            merged = dict(props)
                            if "geometry" in item:
                                merged["geometry"] = item["geometry"]
                            events.append(merged)
                        else:
                            events.append(item)
            elif isinstance(val, dict) and key in ("data", "result"):
                events.extend(StreckenInfoPoller._extract_event_list(val))
        return events

    @staticmethod
    def _extract_ril100_codes(ev: dict[str, Any]) -> list[str]:
        codes: list[str] = []
        seen: set[str] = set()

        def _add(val: Any) -> None:
            if isinstance(val, str):
                for tok in re.split(r"[,;/\s]+", val.strip().upper()):
                    if tok and _RIL100_TOKEN_RE.match(tok) and tok not in seen:
                        seen.add(tok)
                        codes.append(tok)
            elif isinstance(val, dict):
                for sub_k in ("ril100", "ds100", "code", "abkuerzung", "abbreviation", "shortName"):
                    if sub_k in val:
                        _add(val[sub_k])
            elif isinstance(val, (list, tuple)):
                for item in val:
                    _add(item)

        for k in (
            "ril100",
            "ds100",
            "ril100Codes",
            "fromRil100",
            "toRil100",
            "vonRil100",
            "bisRil100",
            "betriebsstellen",
            "stations",
            "affectedStations",
            "strecke",
            "abschnitte",
        ):
            if k in ev:
                _add(ev[k])
        return codes

    def ingest_payload(self, payload: Any, now_ts: int | None = None) -> int:
        """Parse strecken-info JSON payload & update station/corridor summaries. Returns event count."""
        self.ensure_refs_loaded()
        ts_now = int(now_ts if now_ts is not None else time.time())
        raw_events = self._extract_event_list(payload)
        if not isinstance(payload, (dict, list)):
            return 0

        st_acc: dict[str, list[int]] = {}
        corr_acc: dict[str, list[int]] = {}
        parsed_cnt = 0

        for ev in raw_events:
            # Optional active time-window gate
            t_start = _parse_iso_ts(
                ev.get("start") or ev.get("startDate") or ev.get("beginn") or ev.get("begin") or ev.get("von")
            )
            t_end = _parse_iso_ts(ev.get("ende") or ev.get("endDate") or ev.get("end") or ev.get("bis"))
            if t_start is not None and t_start > ts_now + 3600:
                continue
            if t_end is not None and t_end < ts_now - 300:
                continue

            kind_blob = " ".join(
                str(ev.get(k) or "")
                for k in ("type", "kind", "kategorie", "category", "art", "ursache", "cause", "titel", "title", "effect")
            ).lower()
            is_bau = int(
                any(tok in kind_blob for tok in ("bau", "construction", "gleisarbeit", "oberbau"))
            )
            is_stoer = int(
                any(tok in kind_blob for tok in ("stoer", "stör", "disrupt", "signal", "weiche", "oberleitung", "unfall", "polizei", "unwetter"))
            )
            if not is_bau and not is_stoer:
                is_stoer = 1
            is_clos = int(
                any(tok in kind_blob for tok in ("sperrung", "gesperrt", "totalsperrung", "closure", "unterbrochen", "ausfall"))
                or bool(ev.get("isClosure") or ev.get("totalsperrung"))
            )

            ril_codes = self._extract_ril100_codes(ev)
            station_keys: list[str] = []
            for rc in ril_codes:
                sk = self.ril100_to_station_key.get(rc)
                if sk and sk not in station_keys:
                    station_keys.append(sk)
            for nk in ("stationName", "station", "fromStation", "toStation"):
                val = ev.get(nk)
                if isinstance(val, str) and val.strip():
                    sk = _norm_station_local(val)
                    if sk and sk not in station_keys:
                        station_keys.append(sk)

            if not station_keys:
                continue
            parsed_cnt += 1

            for sk in station_keys:
                acc = st_acc.setdefault(sk, [0, 0, 0, 0])
                acc[0] = max(acc[0], is_bau)
                acc[1] = max(acc[1], is_stoer)
                acc[2] = max(acc[2], is_clos)
                acc[3] += 1

            # Corridor join onto corridor_topology.parquet undirected_station_pair
            joined_pairs: set[str] = set()
            for idx in range(len(station_keys) - 1):
                a, b = station_keys[idx], station_keys[idx + 1]
                if a == b:
                    continue
                pair = f"{min(a, b)}|{max(a, b)}"
                if not self.corridor_pairs or pair in self.corridor_pairs:
                    joined_pairs.add(pair)
            if len(station_keys) >= 2:
                for i in range(len(station_keys)):
                    for j in range(i + 1, len(station_keys)):
                        a, b = station_keys[i], station_keys[j]
                        if a == b:
                            continue
                        pair = f"{min(a, b)}|{max(a, b)}"
                        if pair in self.corridor_pairs:
                            joined_pairs.add(pair)

            for pair in joined_pairs:
                acc = corr_acc.setdefault(pair, [0, 0, 0, 0])
                acc[0] = max(acc[0], is_bau)
                acc[1] = max(acc[1], is_stoer)
                acc[2] = max(acc[2], is_clos)
                acc[3] += 1

        new_st = {k: StreckenInfoSummary(*v) for k, v in st_acc.items()}
        new_corr = {k: StreckenInfoSummary(*v) for k, v in corr_acc.items()}
        with self._lock:
            self.station_events = new_st
            self.corridor_events = new_corr
            self.last_raw_count = parsed_cnt
        return parsed_cnt

    def poll_if_due(self, now_ts: int | None = None, enabled: bool = True) -> bool:
        """Refresh strecken-info cache if TTL expired; fails safe (no-op) on any error."""
        if not enabled:
            return False
        env_flag = os.environ.get("STRECKEN_INFO_ENABLED", "0").strip().lower()
        if env_flag not in ("1", "true", "yes", "on"):
            return False
        self.ensure_refs_loaded()

        now_m = time.monotonic()
        with self._lock:
            if self._last_fetch_mono > 0.0 and (now_m - self._last_fetch_mono) < self.cache_ttl_sec:
                return self._last_ok

        def _fetch() -> Any:
            req = urllib.request.Request(
                self.url,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "resilient-transit-router/3.0",
                },
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                if not (200 <= resp.status < 300):
                    raise RuntimeError(f"HTTP {resp.status}")
                raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            fut = ex.submit(_fetch)
            payload = fut.result(timeout=self.timeout_sec + 0.5)
            self.ingest_payload(payload, now_ts=now_ts)
            with self._lock:
                self._last_fetch_mono = time.monotonic()
                self._last_ok = True
            return True
        except Exception as exc:
            log.debug("strecken-info poll skipped (fail-safe no-op): %s", exc)
            with self._lock:
                self._last_fetch_mono = time.monotonic()
                self._last_ok = False
            return False
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    def summarize_station(self, station_key: str) -> StreckenInfoSummary:
        if not station_key:
            return StreckenInfoSummary()
        with self._lock:
            return self.station_events.get(station_key, StreckenInfoSummary())

    def summarize_corridor(self, prev_station_key: str, station_key: str) -> StreckenInfoSummary:
        if not prev_station_key or not station_key:
            return StreckenInfoSummary()
        pair = f"{min(prev_station_key, station_key)}|{max(prev_station_key, station_key)}"
        with self._lock:
            hit = self.corridor_events.get(pair)
            if hit is not None:
                return hit
            # Fall back to endpoint station disruptions if corridor entry wasn't explicitly paired
            s1 = self.station_events.get(prev_station_key)
            s2 = self.station_events.get(station_key)
        if s1 is None and s2 is None:
            return StreckenInfoSummary()
        a = s1 or StreckenInfoSummary()
        b = s2 or StreckenInfoSummary()
        return StreckenInfoSummary(
            has_baustelle=max(a.has_baustelle, b.has_baustelle),
            has_stoerung=max(a.has_stoerung, b.has_stoerung),
            is_closure=max(a.is_closure, b.is_closure),
            n_events=a.n_events + b.n_events,
        )

    def summarize_for_candidate_batch(
        self,
        prev_station_keys: Sequence[str],
        station_keys: Sequence[str],
    ) -> tuple[int, int]:
        """Return count of events hitting active Baustellen / Störungen for telemetry logging."""
        n_bau = 0
        n_stoer = 0
        with self._lock:
            if not self.station_events and not self.corridor_events:
                return 0, 0
        for psk, sk in zip(prev_station_keys, station_keys):
            s = self.summarize_corridor(psk, sk) if psk else self.summarize_station(sk)
            if s.has_baustelle:
                n_bau += 1
            if s.has_stoerung:
                n_stoer += 1
        return n_bau, n_stoer
