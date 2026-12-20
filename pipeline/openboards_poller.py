"""Credential-gated adapter for DB OpenBoards (`open-boards/v1`) live board updates.

Cleanly env-gated via `DB_OPENBOARDS_API_KEY` (with optional `DB_OPENBOARDS_CLIENT_ID`)
or `DB_CLIENT_ID` + `DB_API_KEY`; returns immediate no-op with zero HTTP calls when unset.
Normalizes arrivals/departures/causes/delays and indexes updates by `(eva, cat, sched_min)`
with optional train-number disambiguation.
"""

from __future__ import annotations

import concurrent.futures
import email.utils
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

log = logging.getLogger("openboards_poller")

BERLIN_TZ = ZoneInfo("Europe/Berlin")
DEFAULT_OPENBOARDS_BASE_URL = "https://apis.deutschebahn.com/db-api-marketplace/apis/open-boards/v1"
MAX_EVAS_PER_POST = 15
OPENBOARDS_LIVE_MAX_AGE_SECS = 120
OPENBOARDS_MAX_BURST = 10
OPENBOARDS_MAX_REQ_PER_MIN = 55


def _norm_eva(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    stripped = s.lstrip("0")
    return stripped if stripped else ("0" if "0" in s else "")


def _norm_train_num(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    if s.isdigit():
        stripped = s.lstrip("0")
        return stripped if stripped else "0"
    return s


def _parse_retry_after_secs(header_val: str | None, *, default_sec: float = 5.0) -> float:
    if not header_val:
        return default_sec
    raw = str(header_val).strip()
    if not raw:
        return default_sec
    try:
        secs = float(raw)
        if math.isfinite(secs):
            return max(1.0, min(300.0, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = (dt - datetime.now(tz=timezone.utc)).total_seconds()
            return max(1.0, min(300.0, delta))
    except (TypeError, ValueError):
        pass
    return default_sec

# Causal RIS numeric code groups (aligned with DbTimetablesFchgPoller / build_features_v2.py)
_IRIS_INFRA_CODES = frozenset(
    {1, 10, 14, 15, 18, 22, 26, 28, 30, 32, 33, 34, 35, 38, 40, 41, 42, 43, 45, 47, 50, 54, 55, 57, 58, 64, 78, 80, 88, 90, 92}
)
_IRIS_CONST_CODES = frozenset({31})
_IRIS_POLICE_CODES = frozenset({2, 3, 7, 8, 9, 25, 67, 99})
_IRIS_VEHICLE_CODES = frozenset(
    {5, 17, 36, 37, 44, 49, 51, 61, 62, 63, 73, 74, 77, 82, 83, 84, 85, 91, 93, 95, 96, 97}
)
_IRIS_TURN_CODES = frozenset({48})
_IRIS_WAIT_CODES = frozenset({21, 24})
_IRIS_WEATHER_CODES = frozenset({11, 12, 13, 68, 69})
_IRIS_CANCEL_CODES = frozenset({35, 37, 49, 50, 78})
_CANONICAL_CAUSES = frozenset(
    {
        "TECHNISCHES_PROBLEM_STRECKE",
        "BAUARBEITEN",
        "POLIZEIEINSATZ",
        "TECHNISCHES_PROBLEM_FAHRZEUG",
        "VORHERIGE_FAHRT",
        "ANSCHLUSS",
        "WETTER",
        "STOERUNG",
        "STREIK",
        "INFO",
    }
)


_REGIONAL_RE_CATS = frozenset(
    {"RE", "IRE", "MEX", "FEX", "RRX", "NX", "OE", "ODE", "VIA", "ARV", "WFB", "VLX", "ENO", "ALX", "HEX"}
)
_REGIONAL_S_CATS = frozenset({"S", "BSB", "STB", "SBH", "MDS", "AVG", "RS"})
_REGIONAL_RB_CATS = frozenset(
    {
        "RB",
        "NWB",
        "HLB",
        "ERB",
        "TR",
        "ABR",
        "SWE",
        "RT",
        "ME",
        "CAN",
        "BRB",
        "AG",
        "ERX",
        "RRB",
        "EB",
        "MRB",
        "NEB",
        "NBE",
        "STN",
        "AKN",
        "EVB",
        "BOB",
        "OPB",
        "VBG",
        "TLX",
        "WBA",
        "PRE",
        "KTB",
        "SAB",
        "HZF",
        "HZL",
    }
)
_STANDARD_LINE_CATS = frozenset({"ICE", "ECE", "TGV", "EST", "ES", "RJ", "RJX", "IC", "EC", "EN", "NJ", "FLX", "BTE", "RE", "IRE", "MEX", "FEX", "RRX", "RB", "S"})
_DROP_CAUSES = frozenset({"UNKNOWN_CAUSE", "UNKNOWN", "N/A", "NONE", "NULL"})


def _norm_cat(raw: str) -> str:
    c = (raw or "").strip().upper()
    if c in ("ICE", "ECE", "TGV", "EST", "ES", "RJ", "RJX"):
        return "ICE"
    if c in ("IC", "EC", "EN", "NJ", "FLX", "D", "ICN", "BTE", "EUR", "THA"):
        return "IC"
    if c in _REGIONAL_RE_CATS:
        return "RE"
    if c in _REGIONAL_S_CATS:
        return "S"
    if c in _REGIONAL_RB_CATS:
        return "RB"
    if c.startswith("S") and len(c) > 1 and c[1].isdigit():
        return "S"
    if c.startswith("RE") and (len(c) == 2 or c[2].isdigit()):
        return "RE"
    if c.startswith("RB") and (len(c) == 2 or c[2].isdigit()):
        return "RB"
    return c


def _norm_cause(raw: str) -> str:
    s = (raw or "").strip().lower()
    if not s or s.upper() in _DROP_CAUSES:
        return ""
    if "bauarbeit" in s or "construction" in s or "baustelle" in s:
        return "BAUARBEITEN"
    if "streik" in s or "strike" in s:
        return "STREIK"
    if (
        "polizei" in s
        or "notarzt" in s
        or "medizin" in s
        or "feuerwehr" in s
        or "person" in s
        or "unfall" in s
        or "accident" in s
    ):
        return "POLIZEIEINSATZ"
    if "witterung" in s or "unwetter" in s or "wetter" in s or "sturm" in s or "schnee" in s or "weather" in s:
        return "WETTER"
    if (
        "weiche" in s
        or "switch" in s
        or "signal" in s
        or "oberleitung" in s
        or "strecke" in s
        or ("track" in s and "track change" not in s and "platform" not in s)
        or "stellwerk" in s
        or "technical_problem_infrastructure" in s
        or "infrastructure" in s
        or "repair on the" in s
        or (
            "sperr" in s
            and "tür" not in s
            and "tuer" not in s
        )
    ):
        return "TECHNISCHES_PROBLEM_STRECKE"
    if (
        "fahrzeug" in s
        or "triebfahrzeug" in s
        or "tuer" in s
        or "tür" in s
        or "wagen fehlt" in s
        or "bereitstellung" in s
        or "vehicle" in s
        or "technical_problem_vehicle" in s
    ):
        return "TECHNISCHES_PROBLEM_FAHRZEUG"
    if "anschluss" in s or "warten" in s or "waiting for" in s or "waiting connection" in s:
        return "ANSCHLUSS"
    if (
        "vorherige" in s
        or "wende" in s
        or "verspaetung aus" in s
        or "verspätung aus" in s
        or "vorausfahrend" in s
        or "previous" in s
    ):
        return "VORHERIGE_FAHRT"
    if (
        "störung" in s
        or "stoerung" in s
        or "technical_problem" in s
        or "technical reason" in s
        or "vorfahrt" in s
        or "umleitung" in s
        or "detour" in s
        or "teilausfall" in s
        or "teilausfäll" in s
        or "partial cancellation" in s
        or "partial outage" in s
        or "zugausfall" in s
        or "zug- und teilausf" in s
        or "zug - und teilausf" in s
        or "ersatzverkehr" in s
        or "alternative bus" in s
        or "alternative traffic" in s
        or " sev " in f" {s} "
        or "(sev)" in s
    ):
        return "STOERUNG"
    if "information" in s or s == "info":
        return "INFO"
    return raw.strip().upper()


def _cause_from_ris_code(code_raw: Any) -> str:
    try:
        code = int(str(code_raw).strip())
    except (TypeError, ValueError):
        return ""
    if code in _IRIS_INFRA_CODES:
        return "TECHNISCHES_PROBLEM_STRECKE"
    if code in _IRIS_CONST_CODES:
        return "BAUARBEITEN"
    if code in _IRIS_POLICE_CODES:
        return "POLIZEIEINSATZ"
    if code in _IRIS_VEHICLE_CODES:
        return "TECHNISCHES_PROBLEM_FAHRZEUG"
    if code in _IRIS_TURN_CODES:
        return "VORHERIGE_FAHRT"
    if code in _IRIS_WAIT_CODES:
        return "ANSCHLUSS"
    if code in _IRIS_WEATHER_CODES:
        return "WETTER"
    if code > 0:
        return "STOERUNG"
    return ""


def _extract_plat_name(val: Any) -> str:
    if isinstance(val, dict):
        return str(val.get("name") or val.get("ifopt") or "").strip()
    if val is None:
        return ""
    return str(val).strip()


def _parse_dt_berlin(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        v = float(raw)
        if v > 1e12:
            v /= 1000.0
        if v > 1e8:
            return datetime.fromtimestamp(v, tz=BERLIN_TZ)
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=BERLIN_TZ)
            else:
                dt = dt.astimezone(BERLIN_TZ)
            return dt
        except Exception:
            return None
    return None


@dataclass(frozen=True)
class OpenBoardsUpdate:
    eva_clean: str
    cat: str
    train_num: str
    sched_min: int
    delay_min: float | None
    is_canceled: bool
    platform_planned: str
    platform_actual: str
    causes: tuple[str, ...]
    updated_ts: int
    ris_codes: tuple[int, ...] = ()
    time_type: str = ""
    board: str = ""


class OpenBoardsPoller:
    """Credential-gated cached poller for DB OpenBoards (`open-boards/v1`)."""

    def __init__(
        self,
        base_url: str | None = None,
        max_hubs: int = 80,
        max_req_per_min: int = 55,
        max_burst: int = OPENBOARDS_MAX_BURST,
        timeout_sec: float = 3.0,
        replay_only: bool = False,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("DB_OPENBOARDS_BASE_URL") or DEFAULT_OPENBOARDS_BASE_URL
        ).rstrip("/")
        self.max_hubs = max(1, int(max_hubs))
        self.max_req_per_min = max(1, min(OPENBOARDS_MAX_REQ_PER_MIN, int(max_req_per_min)))
        self.max_burst = max(1, min(OPENBOARDS_MAX_BURST, int(max_burst)))
        self.min_interval_sec = 60.0 / float(self.max_req_per_min)
        self.timeout_sec = max(0.2, float(timeout_sec))
        self.replay_only = bool(replay_only)

        # (eva_clean, cat, sched_min) -> dict[train_num, OpenBoardsUpdate]
        self.updates_by_slot: dict[tuple[str, str, int], dict[str, OpenBoardsUpdate]] = {}
        # (eva_clean, cat, train_num, sched_min) -> OpenBoardsUpdate
        self.updates_by_ride: dict[tuple[str, str, str, int], OpenBoardsUpdate] = {}
        # eva_clean -> dict[(cat, train_num, sched_min), OpenBoardsUpdate]
        self.updates_by_eva: dict[str, dict[tuple[str, str, int], OpenBoardsUpdate]] = {}
        # (cat, train_num) -> dict[(eva_clean, sched_min), OpenBoardsUpdate]
        self.updates_by_cat_num: dict[tuple[str, str], dict[tuple[str, int], OpenBoardsUpdate]] = {}
        self._last_poll_mono: dict[str, float] = {}
        self._next_req_mono: float = 0.0
        self._tokens: float = float(self.max_burst)
        self._last_refill_mono: float = time.monotonic()
        self._backoff_until_mono: float = 0.0
        self.total_requests: int = 0
        self.total_429s: int = 0
        self.last_429_ts: int | None = None
        self._cursor: int = 0
        self._lock = threading.Lock()

    def _acquire_rate_slot(self) -> float:
        """Reserve a token respecting `max_burst` (<=10), `max_req_per_min` (<=55), and 429 backoff.

        Allows `_tokens` to go negative while reserving future slots so concurrent threads
        are strictly serialized instead of waking simultaneously.
        Returns sleep duration in seconds required before sending the request.
        """
        refill_rate = float(self.max_req_per_min) / 60.0
        with self._lock:
            now_m = time.monotonic()
            if now_m > self._last_refill_mono:
                self._tokens = min(
                    float(self.max_burst),
                    self._tokens + (now_m - self._last_refill_mono) * refill_rate,
                )
                self._last_refill_mono = now_m
            self._tokens -= 1.0
            wait_token = max(0.0, -self._tokens) / max(1e-6, refill_rate)
            wait_backoff = max(0.0, self._backoff_until_mono - now_m)
            wait_s = max(wait_backoff, wait_token)
            self._next_req_mono = max(self._next_req_mono, now_m + wait_s)
            self.total_requests += 1
            return wait_s

    def _record_429(self, retry_after_header: str | None) -> float:
        delay_s = _parse_retry_after_secs(retry_after_header, default_sec=5.0)
        with self._lock:
            self._backoff_until_mono = max(self._backoff_until_mono, time.monotonic() + delay_s)
            self._tokens = 0.0
            self.total_429s += 1
            self.last_429_ts = int(time.time())
        log.warning("OpenBoards HTTP 429 rate-limited; backing off %.1fs (Retry-After=%r)", delay_s, retry_after_header)
        return delay_s

    @staticmethod
    def get_credentials() -> tuple[str, str] | None:
        ob_key = (os.environ.get("DB_OPENBOARDS_API_KEY") or "").strip()
        ob_cid = (os.environ.get("DB_OPENBOARDS_CLIENT_ID") or "").strip()
        cid = (ob_cid or os.environ.get("DB_CLIENT_ID") or "").strip()
        api_key = (ob_key or os.environ.get("DB_API_KEY") or "").strip()
        if ob_key:
            return (cid, ob_key)
        if cid and api_key:
            return (cid, api_key)
        return None

    @staticmethod
    def _extract_entries(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [x for x in payload if isinstance(x, dict)]
        if not isinstance(payload, dict):
            return []
        for k in ("arrivals", "departures", "entries", "board", "items", "data", "results"):
            val = payload.get(k)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        return []

    @staticmethod
    def _split_cat_num(item: dict[str, Any]) -> tuple[str, str]:
        tr_obj = item.get("transport") if isinstance(item.get("transport"), dict) else {}
        train_obj = item.get("train") if isinstance(item.get("train"), dict) else {}
        ji_obj = item.get("journeyInfo") if isinstance(item.get("journeyInfo"), dict) else {}
        tr_start = ji_obj.get("transportAtStart") if isinstance(ji_obj.get("transportAtStart"), dict) else {}

        raw_cat = str(
            tr_obj.get("category")
            or item.get("category")
            or item.get("trainCategory")
            or train_obj.get("category")
            or tr_obj.get("categoryInternal")
            or tr_start.get("category")
            or item.get("type")
            or ""
        ).strip()
        raw_num = str(
            tr_obj.get("journeyNumber")
            or tr_obj.get("operationalJourneyNumber")
            or item.get("trainNumber")
            or item.get("number")
            or train_obj.get("number")
            or ji_obj.get("headerJourneyNumber")
            or ""
        ).strip()
        line_val = tr_obj.get("line")
        line_name = line_val.get("name") if isinstance(line_val, dict) else line_val
        name_str = str(
            tr_obj.get("journeyDescription")
            or item.get("name")
            or item.get("trainName")
            or train_obj.get("name")
            or line_name
            or item.get("line")
            or ""
        ).strip()
        if raw_cat and raw_cat.strip().upper() not in _STANDARD_LINE_CATS and line_name:
            m_ln = re.match(r"^([A-Za-z]+)\s*([0-9]+)?", str(line_name).strip())
            if m_ln and m_ln.group(1).upper() in _STANDARD_LINE_CATS:
                raw_cat = m_ln.group(1)
        if not raw_cat and name_str:
            m = re.match(r"^([A-Za-z]+)\s*([0-9]+)?", name_str)
            if m:
                raw_cat = m.group(1) or ""
                if not raw_num and m.group(2):
                    raw_num = m.group(2)
        if raw_cat and not raw_num and name_str:
            m_num = re.search(r"(\d+)", name_str)
            if m_num:
                raw_num = m_num.group(1)
        return _norm_cat(raw_cat), raw_num

    @staticmethod
    def _build_message_index(payload: Any) -> dict[int, list[str]]:
        """Map OpenBoards `messages` top-level dictionary IDs to normalized causes."""
        out: dict[int, list[str]] = {}
        if not isinstance(payload, dict):
            return out
        msgs = payload.get("messages")
        if not isinstance(msgs, dict):
            return out

        def _add(mid_raw: Any, cause_s: str) -> None:
            if not cause_s:
                return
            try:
                mid = int(mid_raw)
            except (TypeError, ValueError):
                return
            lst = out.setdefault(mid, [])
            if cause_s not in lst:
                lst.append(cause_s)

        for bucket_key in ("risCauseCodes", "disruptions", "risQualityDeviations"):
            rows = msgs.get(bucket_key)
            if not isinstance(rows, list):
                continue
            for entry in rows:
                if not isinstance(entry, dict):
                    continue
                mid_raw = entry.get("messageID")
                if mid_raw is None or isinstance(mid_raw, bool):
                    continue
                try:
                    mid = int(mid_raw)
                except (TypeError, ValueError):
                    continue
                if entry.get("cause"):
                    _add(mid, _norm_cause(str(entry["cause"])))
                descs = entry.get("descriptions")
                if isinstance(descs, list):
                    for d in descs:
                        if isinstance(d, dict):
                            txt = str(d.get("textShort") or d.get("text") or "").strip()
                            if txt:
                                _add(mid, _norm_cause(txt))
                if entry.get("code") is not None:
                    existing = out.get(mid, [])
                    if not any(c in _CANONICAL_CAUSES for c in existing):
                        code_cause = _cause_from_ris_code(entry.get("code"))
                        if code_cause:
                            out[mid] = [code_cause]
        return out

    @staticmethod
    def _build_message_code_index(payload: Any) -> dict[int, list[int]]:
        """Map OpenBoards `messages.risCauseCodes[]`, `disruptions[]`, and `risQualityDeviations[]` IDs to non-zero integer codes."""
        out: dict[int, list[int]] = {}
        if not isinstance(payload, dict):
            return out
        msgs = payload.get("messages")
        if not isinstance(msgs, dict):
            return out
        for bucket_key in ("risCauseCodes", "disruptions", "risQualityDeviations"):
            rows = msgs.get(bucket_key)
            if not isinstance(rows, list):
                continue
            for entry in rows:
                if not isinstance(entry, dict):
                    continue
                mid_raw = entry.get("messageID")
                if mid_raw is None or isinstance(mid_raw, bool):
                    continue
                try:
                    mid = int(mid_raw)
                except (TypeError, ValueError):
                    continue
                code_raw = entry.get("code")
                if code_raw is None or isinstance(code_raw, bool):
                    continue
                try:
                    code_val = int(str(code_raw).strip())
                except (TypeError, ValueError):
                    continue
                if code_val > 0:
                    lst = out.setdefault(mid, [])
                    if code_val not in lst:
                        lst.append(code_val)
        return out

    def ingest_payload(
        self,
        eva_raw: str,
        payload: Any,
        now_ts: int | None = None,
        *,
        board: str = "",
    ) -> int:
        """Normalize an OpenBoards JSON payload and index by `(eva, cat, sched_min)`."""
        ts_now = int(now_ts if now_ts is not None else time.time())
        fallback_eva = _norm_eva(eva_raw)
        entries = self._extract_entries(payload)
        if not entries:
            return 0
        msg_index = self._build_message_index(payload)
        msg_code_index = self._build_message_code_index(payload)

        parsed: list[OpenBoardsUpdate] = []
        board_norm = str(board or "").strip().lower()
        for item in entries:
            sp_obj = item.get("stopPlace") if isinstance(item.get("stopPlace"), dict) else {}
            item_eva = _norm_eva(
                item.get("evaNumber") or item.get("eva") or sp_obj.get("evaNumber") or fallback_eva
            )
            if not item_eva:
                continue
            cat, tnum_raw = self._split_cat_num(item)
            tnum = _norm_train_num(tnum_raw)
            if not cat:
                continue
            dt_sched = _parse_dt_berlin(
                item.get("timeSchedule")
                or item.get("scheduledTime")
                or item.get("dateTime")
                or item.get("plannedTime")
                or item.get("scheduled")
            )
            if dt_sched is None:
                continue
            sched_min = (dt_sched.hour * 60 + dt_sched.minute) % 1440

            time_type = str(item.get("timeType") or "").strip().upper()
            raw_act = (
                item.get("time")
                if (
                    item.get("time") is not None
                    and (time_type != "SCHEDULE" or item.get("time") != item.get("timeSchedule"))
                )
                else (
                    item.get("actualTime")
                    or item.get("estimatedTime")
                    or item.get("changedTime")
                    or item.get("expectedTime")
                )
            )
            dt_act = _parse_dt_berlin(raw_act)
            delay_val: float | None = None
            raw_delay = item.get("delayMinutes") if "delayMinutes" in item else item.get("delay")
            if raw_delay is not None:
                try:
                    dv = float(raw_delay)
                    if math.isfinite(dv):
                        delay_val = max(-15.0, min(240.0, dv))
                except (TypeError, ValueError):
                    delay_val = None
            if delay_val is None and dt_act is not None:
                delay_val = max(-15.0, min(240.0, (dt_act - dt_sched).total_seconds() / 60.0))

            ji_obj = item.get("journeyInfo") if isinstance(item.get("journeyInfo"), dict) else {}
            status_str = str(item.get("status") or item.get("state") or "").strip().lower()
            is_can = bool(
                item.get("canceled")
                or item.get("cancelled")
                or item.get("isCanceled")
                or ji_obj.get("journeyCancelled")
                or status_str in ("canceled", "cancelled", "c", "ausfall")
            )

            plat_plan = _extract_plat_name(
                item.get("platformSchedule") or item.get("plannedPlatform") or item.get("platform")
            )
            plat_act = _extract_plat_name(
                item.get("actualPlatform") or item.get("changedPlatform") or item.get("platform") or plat_plan
            ) or plat_plan

            raw_causes: list[str] = []
            raw_ris_codes: list[int] = []
            for ck in ("causes", "messages", "disruptions", "reasons", "cause", "reason"):
                cv = item.get(ck)
                if isinstance(cv, str) and cv.strip():
                    nc = _norm_cause(cv)
                    if nc and nc not in raw_causes:
                        raw_causes.append(nc)
                elif isinstance(cv, list):
                    for c_item in cv:
                        if isinstance(c_item, int) and not isinstance(c_item, bool):
                            if c_item in msg_index:
                                for nc in msg_index[c_item]:
                                    if nc and nc not in raw_causes:
                                        raw_causes.append(nc)
                            if ck in ("messages", "disruptions") and c_item in msg_code_index:
                                for rc in msg_code_index[c_item]:
                                    if rc > 0 and rc not in raw_ris_codes:
                                        raw_ris_codes.append(rc)
                        elif isinstance(c_item, str) and c_item.strip():
                            nc = _norm_cause(c_item)
                            if nc and nc not in raw_causes:
                                raw_causes.append(nc)
                        elif isinstance(c_item, dict):
                            txt = str(
                                c_item.get("category")
                                or c_item.get("text")
                                or c_item.get("label")
                                or c_item.get("message")
                                or ""
                            ).strip()
                            nc = _norm_cause(txt)
                            if nc and nc not in raw_causes:
                                raw_causes.append(nc)

            parsed.append(
                OpenBoardsUpdate(
                    eva_clean=item_eva,
                    cat=cat,
                    train_num=tnum,
                    sched_min=sched_min,
                    delay_min=delay_val,
                    is_canceled=is_can,
                    platform_planned=plat_plan,
                    platform_actual=plat_act,
                    causes=tuple(raw_causes),
                    updated_ts=ts_now,
                    ris_codes=tuple(raw_ris_codes),
                    time_type=time_type,
                    board=board_norm,
                )
            )

        if not parsed:
            return 0

        cutoff = ts_now - 21600
        with self._lock:
            for upd in parsed:
                slot_k = (upd.eva_clean, upd.cat, upd.sched_min)
                self.updates_by_slot.setdefault(slot_k, {})[upd.train_num] = upd
                if upd.train_num:
                    self.updates_by_ride[(upd.eva_clean, upd.cat, upd.train_num, upd.sched_min)] = upd
                    self.updates_by_cat_num.setdefault((upd.cat, upd.train_num), {})[(upd.eva_clean, upd.sched_min)] = upd
                eva_k = (upd.cat, upd.train_num, upd.sched_min)
                emap = self.updates_by_eva.setdefault(upd.eva_clean, {})
                prev_eva = emap.get(eva_k)
                # Don't let an estimated/schedule entry overwrite a fresher REAL or canceled entry at the exact same slot.
                if (
                    prev_eva is not None
                    and abs(upd.updated_ts - prev_eva.updated_ts) <= 60
                    and (prev_eva.is_canceled or prev_eva.time_type == "REAL")
                    and not (upd.is_canceled or upd.time_type == "REAL")
                ):
                    continue
                emap[eva_k] = upd
            for rk in [k for k, v in self.updates_by_ride.items() if v.updated_ts < cutoff]:
                del self.updates_by_ride[rk]
            for sk in list(self.updates_by_slot.keys()):
                smap = self.updates_by_slot[sk]
                for tk in [k for k, v in smap.items() if v.updated_ts < cutoff]:
                    del smap[tk]
                if not smap:
                    del self.updates_by_slot[sk]
            for ev_k in list(self.updates_by_eva.keys()):
                emap = self.updates_by_eva[ev_k]
                for ek_inner in [k for k, v in emap.items() if v.updated_ts < cutoff]:
                    del emap[ek_inner]
                if not emap:
                    del self.updates_by_eva[ev_k]
            for cn_k in list(self.updates_by_cat_num.keys()):
                cmap = self.updates_by_cat_num[cn_k]
                for ck_inner in [k for k, v in cmap.items() if v.updated_ts < cutoff]:
                    del cmap[ck_inner]
                if not cmap:
                    del self.updates_by_cat_num[cn_k]
        return len(parsed)

    def poll_due_hubs(self, hub_evas: Sequence[str], now_ts: int, max_requests: int = 80) -> bool:
        """Poll a bounded batch of hubs via OpenBoards 1.0.3 `POST` (15 EVAs/call); no-op without keys."""
        if self.replay_only:
            return False
        creds = self.get_credentials()
        if creds is None or not hub_evas:
            return False
        cid, api_key = creds
        evas = list(hub_evas)[: self.max_hubs]
        if not evas:
            return False

        max_hubs_batch = max(1, int(max_requests))
        to_fetch: list[str] = []
        now_m = time.monotonic()
        with self._lock:
            for offset in range(len(evas)):
                ev = evas[(self._cursor + offset) % len(evas)]
                last_m = self._last_poll_mono.get(ev)
                if last_m is None or (now_m - last_m) >= 60.0:
                    to_fetch.append(ev)
                if len(to_fetch) >= max_hubs_batch:
                    break
            self._cursor = (self._cursor + max(1, len(to_fetch))) % len(evas)
        if not to_fetch:
            return True

        dt_start = datetime.fromtimestamp(max(0, int(now_ts) - 600), tz=timezone.utc)
        dt_end = dt_start + timedelta(minutes=250)
        time_window = {
            "timeStart": dt_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "timeEnd": dt_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        def _fetch_batch(batch_raw: list[str]) -> None:
            eva8_list = [_norm_eva(ev).zfill(8) for ev in batch_raw if _norm_eva(ev)]
            if not eva8_list:
                return
            headers = {
                "DB-Api-Key": api_key,
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "resilient-transit-router/4.0",
            }
            if cid:
                headers["DB-Client-Id"] = cid
            body = json.dumps(
                {
                    "stopPlaceOrStation": {
                        "evaNumbers": eva8_list,
                        "boardConfigurations": ["NONE"],
                    },
                    "timeWindow": time_window,
                    "maxEntriesPerTransportType": 50,
                    "sortBy": "TIME",
                }
            ).encode("utf-8")
            any_ok = False
            try:
                for board in ("arrivals", "departures"):
                    wait_s = self._acquire_rate_slot()
                    if wait_s > 0.0:
                        time.sleep(wait_s)
                    url = f"{self.base_url}/{board}"
                    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                    try:
                        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                            if 200 <= resp.status < 300:
                                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                                self.ingest_payload(eva8_list[0], payload, now_ts=now_ts, board=board)
                                any_ok = True
                    except urllib.error.HTTPError as exc:
                        if exc.code == 429:
                            self._record_429(exc.headers.get("Retry-After") if exc.headers else None)
                            break
                        log.debug("OpenBoards POST %s HTTP %s for %d EVAs", board, exc.code, len(eva8_list))
                    except Exception as exc:
                        log.debug("OpenBoards POST %s skipped for %d EVAs: %s", board, len(eva8_list), exc)
            finally:
                if any_ok:
                    with self._lock:
                        stamp = time.monotonic()
                        for ev in batch_raw:
                            self._last_poll_mono[ev] = stamp

        batches = [to_fetch[i : i + MAX_EVAS_PER_POST] for i in range(0, len(to_fetch), MAX_EVAS_PER_POST)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(batches))) as ex:
            list(ex.map(_fetch_batch, batches))
        return True

    def fetch_hubs_on_demand(
        self,
        hub_evas: Sequence[str],
        *,
        now_ts: int | None = None,
        window_before_min: int = 10,
        window_after_min: int = 180,
        boards: Sequence[str] = ("arrivals", "departures"),
        max_entries_per_type: int = 50,
    ) -> int:
        """On-demand OpenBoards POST for 2–6 active route/trip hubs (~0.23s per call).

        Respects token-bucket rate limits (`burst <= 10`, `<= 55 req/min`) and `429 Retry-After`.
        Returns count of ingested board entries.
        """
        if self.replay_only:
            return 0
        creds = self.get_credentials()
        if creds is None or not hub_evas:
            return 0
        cid, api_key = creds
        ts_now = int(now_ts if now_ts is not None else time.time())
        clean_evas = list(dict.fromkeys(_norm_eva(ev).zfill(8) for ev in hub_evas if _norm_eva(ev)))
        if not clean_evas:
            return 0
        dt_start = datetime.fromtimestamp(max(0, ts_now - int(window_before_min) * 60), tz=timezone.utc)
        dt_end = datetime.fromtimestamp(ts_now + int(window_after_min) * 60, tz=timezone.utc)
        time_window = {
            "timeStart": dt_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "timeEnd": dt_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        headers = {
            "DB-Api-Key": api_key,
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "resilient-transit-router/4.0-ondemand",
        }
        if cid:
            headers["DB-Client-Id"] = cid

        total_ingested = 0
        for i in range(0, len(clean_evas), MAX_EVAS_PER_POST):
            batch = clean_evas[i : i + MAX_EVAS_PER_POST]
            body = json.dumps(
                {
                    "stopPlaceOrStation": {
                        "evaNumbers": batch,
                        "boardConfigurations": ["NONE"],
                    },
                    "timeWindow": time_window,
                    "maxEntriesPerTransportType": max(1, min(100, int(max_entries_per_type))),
                    "sortBy": "TIME",
                }
            ).encode("utf-8")
            for board in boards:
                wait_s = self._acquire_rate_slot()
                if wait_s > 0.0:
                    time.sleep(wait_s)
                req = urllib.request.Request(f"{self.base_url}/{board}", data=body, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                        if 200 <= resp.status < 300:
                            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                            total_ingested += self.ingest_payload(batch[0], payload, now_ts=ts_now, board=board)
                except urllib.error.HTTPError as exc:
                    if exc.code == 429:
                        self._record_429(exc.headers.get("Retry-After") if exc.headers else None)
                        return total_ingested
                    log.debug("OpenBoards on-demand POST %s HTTP %s", board, exc.code)
                except Exception as exc:
                    log.debug("OpenBoards on-demand POST %s failed: %s", board, exc)
        return total_ingested

    def _is_fresh(self, upd: OpenBoardsUpdate, now_ts: int | None, max_age_sec: int | None) -> bool:
        if now_ts is None or max_age_sec is None:
            return True
        if upd.updated_ts <= 0:
            return False
        age = int(now_ts) - int(upd.updated_ts)
        return -30 <= age <= int(max_age_sec)

    @staticmethod
    def _pick_slot_candidate(
        slot: dict[str, OpenBoardsUpdate],
        tnum_n: str,
    ) -> OpenBoardsUpdate | None:
        if not slot:
            return None
        if tnum_n and tnum_n in slot:
            return slot[tnum_n]
        if len(slot) == 1:
            only = next(iter(slot.values()))
            # Never silently cross-match two different non-empty train numbers at the same slot.
            if tnum_n and only.train_num and _norm_train_num(only.train_num) != tnum_n:
                return None
            return only
        return None

    def lookup_for_stop(
        self,
        eva_clean: str,
        cat: str,
        sched_arr_min: int,
        sched_dep_min: int,
        tnum_hint: str = "",
        *,
        now_ts: int | None = None,
        max_age_sec: int | None = None,
    ) -> OpenBoardsUpdate | None:
        """Join normalized OpenBoards updates by `(eva, cat, train_num, sched_min)` with optional freshness cap."""
        eva_n = _norm_eva(eva_clean)
        if not eva_n:
            return None
        cat_u = _norm_cat(cat)
        tnum_n = _norm_train_num(tnum_hint)
        cands = (
            (int(sched_arr_min) % 1440,)
            if (int(sched_arr_min) % 1440 == int(sched_dep_min) % 1440)
            else (int(sched_arr_min) % 1440, int(sched_dep_min) % 1440)
        )
        cats_to_try: tuple[str, ...] = (
            (cat_u, "RB" if cat_u == "RE" else "RE")
            if cat_u in ("RE", "RB")
            else (cat_u,)
        )
        with self._lock:
            for c_try in cats_to_try:
                for sm in cands:
                    if tnum_n:
                        hit = self.updates_by_ride.get((eva_n, c_try, tnum_n, sm))
                        if hit is not None:
                            return hit if self._is_fresh(hit, now_ts, max_age_sec) else None
                    slot = self.updates_by_slot.get((eva_n, c_try, sm))
                    if slot:
                        pick = self._pick_slot_candidate(slot, tnum_n)
                        if pick is not None and self._is_fresh(pick, now_ts, max_age_sec):
                            return pick
        return None

    def export_live_overlay(
        self,
        *,
        now_ts: int | None = None,
        max_age_sec: int = OPENBOARDS_LIVE_MAX_AGE_SECS,
        eva_to_station_key: dict[str, str] | None = None,
        source: str = "openboards:fast",
        include_estimated: bool = True,
    ) -> dict[str, Any]:
        """Build compact live overlay JSON payload strictly capped to `<= 120s` freshness.

        Never leaks the 6h backfill map into the live engine overlay.
        """
        ts_now = int(now_ts if now_ts is not None else time.time())
        eff_max_age = max(1, min(OPENBOARDS_LIVE_MAX_AGE_SECS, int(max_age_sec)))
        cutoff = ts_now - eff_max_age
        deduped: dict[tuple[str, str, str, int, str], OpenBoardsUpdate] = {}
        with self._lock:
            for emap in self.updates_by_eva.values():
                for u in emap.values():
                    if u.updated_ts <= 0 or u.updated_ts > ts_now + 30 or u.updated_ts < cutoff:
                        continue
                    if not include_estimated and not u.is_canceled and u.time_type != "REAL":
                        has_plat_chg = bool(u.platform_actual and u.platform_planned and u.platform_actual != u.platform_planned)
                        if not has_plat_chg:
                            continue
                    dk = (u.eva_clean, u.cat, u.train_num, int(u.sched_min), u.board)
                    prev = deduped.get(dk)
                    if prev is None or u.updated_ts >= prev.updated_ts:
                        deduped[dk] = u

        records: list[dict[str, Any]] = []
        for dk in sorted(deduped):
            u = deduped[dk]
            rec: dict[str, Any] = {
                "eva": u.eva_clean,
                "cat": u.cat,
                "train_num": u.train_num,
                "sched_min": int(u.sched_min),
                "is_canceled": bool(u.is_canceled),
                "platform_planned": u.platform_planned,
                "platform_actual": u.platform_actual,
                "time_type": u.time_type,
                "updated_ts": int(u.updated_ts),
            }
            if u.delay_min is not None and math.isfinite(float(u.delay_min)):
                rec["delay_min"] = round(float(u.delay_min), 2)
            if u.board:
                rec["board"] = u.board
            if eva_to_station_key:
                sk = eva_to_station_key.get(u.eva_clean)
                if sk:
                    rec["station_key"] = sk
            records.append(rec)

        return {
            "captured_ts": ts_now,
            "max_age_secs": eff_max_age,
            "source": source,
            "records": records,
        }

    @staticmethod
    def _effective_causes(upd: OpenBoardsUpdate) -> tuple[str, ...]:
        if upd.causes:
            return tuple(_norm_cause(c) if c else "" for c in upd.causes if c)
        if upd.ris_codes:
            derived = [c for c in (_cause_from_ris_code(rc) for rc in upd.ris_codes) if c]
            return tuple(dict.fromkeys(derived))
        return ()

    def summarize_hub(
        self, eva_clean: str, now_ts: int
    ) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
        """Return `(cnt_60m, cnt_120m, h_inf, h_con, h_pol, h_tec, h_tur, h_wai, h_wx, h_sto, h_info)` matching DbTimetablesFchgPoller."""
        eva_c = str(eva_clean or "").strip().lstrip("0")
        if not eva_c:
            return (0.0,) * 11
        with self._lock:
            upds = list(self.updates_by_eva.get(eva_c, {}).values())
        if not upds:
            return (0.0,) * 11
        c60 = c120 = h_inf = h_con = h_pol = h_tec = h_tur = h_wai = h_wx = h_sto = h_info = 0.0
        for upd in upds:
            if upd.updated_ts > now_ts:
                continue
            age = now_ts - upd.updated_ts
            in24 = 0 <= age <= 86400
            in120 = 0 <= age <= 7200
            in60 = 0 <= age <= 3600
            eff_causes = self._effective_causes(upd)
            if not eff_causes:
                continue
            for c_raw in eff_causes:
                c = c_raw.strip().upper()
                if not c:
                    continue
                if in60:
                    c60 += 1.0
                if in120:
                    c120 += 1.0
                    if c == "TECHNISCHES_PROBLEM_STRECKE":
                        h_inf += 1.0
                    elif c in ("POLIZEIEINSATZ", "MEDIZINISCHER_NOTFALL", "DEMONSTRATION", "UNFALL"):
                        h_pol += 1.0
                    elif (
                        c in ("TECHNISCHES_PROBLEM_FAHRZEUG", "TECHNISCHES_PROBLEM_ANDERE")
                        or "BEREITSTELLUNG" in c
                    ):
                        h_tec += 1.0
                    elif c == "VORHERIGE_FAHRT" or "VORAUSFAHREND" in c:
                        h_tur += 1.0
                    elif c == "ANSCHLUSS":
                        h_wai += 1.0
                    elif c == "WETTER":
                        h_wx += 1.0
                    elif c == "STOERUNG":
                        h_sto += 1.0
                    elif c == "INFO" or c.startswith("INFORMATION"):
                        h_info += 1.0
                if in24 and c == "BAUARBEITEN":
                    h_con += 1.0
        return (c60, c120, h_inf, h_con, h_pol, h_tec, h_tur, h_wai, h_wx, h_sto, h_info)

    def summarize_ride(
        self,
        cat: str,
        tnum: str,
        now_ts: int,
        *,
        stop_eva: str | None = None,
        stop_sched_min: int | None = None,
    ) -> tuple[float, float, float, float, float] | None:
        """Return `(n_causes, has_cancel_code, has_tech_vehicle, has_infra, latest_age_min)` across causal OpenBoards updates.

        When `stop_eva` is provided, cancel flags are stop-scoped so a single partial-cancel stop
        does not set `has_cancel_code=1.0` across non-canceled stops of the same train unless all
        observed stops of the ride are canceled.
        """
        cat_u = _norm_cat(cat)
        tnum_s = str(tnum or "").strip()
        if not cat_u or not tnum_s:
            return None
        with self._lock:
            upds = list(self.updates_by_cat_num.get((cat_u, tnum_s), {}).values())
            if not upds and cat_u in ("RE", "RB"):
                alt_cat = "RB" if cat_u == "RE" else "RE"
                upds = list(self.updates_by_cat_num.get((alt_cat, tnum_s), {}).values())
        if not upds:
            return None
        n_causes = 0.0
        n_valid_stops = 0
        n_canceled_stops = 0
        stop_matched_cancel = False
        stop_matched_any = False
        has_cancel_code = 0.0
        has_tech_vehicle = 0.0
        has_infra = 0.0
        latest_ts = 0
        eva_filter = str(stop_eva).strip().lstrip("0") if stop_eva is not None else ""
        sm_filter = (int(stop_sched_min) % 1440) if stop_sched_min is not None else None
        for upd in upds:
            if upd.updated_ts > now_ts:
                continue
            eff_causes = self._effective_causes(upd)
            upd_has_can = bool(upd.is_canceled or any(rc in _IRIS_CANCEL_CODES for rc in upd.ris_codes))
            if eva_filter and upd.eva_clean == eva_filter:
                if sm_filter is None or int(upd.sched_min) % 1440 == sm_filter:
                    stop_matched_any = True
                    if upd_has_can:
                        stop_matched_cancel = True
            if not eff_causes and not upd.ris_codes and not upd.is_canceled:
                continue
            n_valid_stops += 1
            n_causes += float(len(eff_causes) if eff_causes else 1)
            latest_ts = max(latest_ts, upd.updated_ts)
            if upd_has_can:
                n_canceled_stops += 1
            if (
                any(c in ("TECHNISCHES_PROBLEM_FAHRZEUG", "TECHNISCHES_PROBLEM_ANDERE") or "BEREITSTELLUNG" in c for c in eff_causes)
                or any(rc in _IRIS_VEHICLE_CODES for rc in upd.ris_codes)
            ):
                has_tech_vehicle = 1.0
            if (
                any(c == "TECHNISCHES_PROBLEM_STRECKE" for c in eff_causes)
                or any(rc in _IRIS_INFRA_CODES for rc in upd.ris_codes)
            ):
                has_infra = 1.0
        if n_causes <= 0.0:
            return None
        if eva_filter:
            if stop_matched_cancel or (not stop_matched_any and n_valid_stops > 0 and n_canceled_stops == n_valid_stops):
                has_cancel_code = 1.0
        else:
            has_cancel_code = 1.0 if n_canceled_stops > 0 else 0.0
        latest_age_min = max(0.0, (now_ts - latest_ts) / 60.0) if latest_ts > 0 else 0.0
        return (n_causes, has_cancel_code, has_tech_vehicle, has_infra, latest_age_min)

    def lookup_realized_delay(
        self,
        eva_clean: str,
        cat: str,
        sched_min: int,
        tnum_hint: str = "",
        now_ts: int | None = None,
        max_age_sec: int = 18 * 3600,
    ) -> tuple[float, int] | None:
        """Return `(delay_min, is_canceled)` ONLY for realized (`time_type == 'REAL'`) or canceled updates.

        When `now_ts` is supplied, rejects stale cached entries older than `max_age_sec`
        so yesterday's rides in the same `(eva, cat, sched_min)` slot cannot mis-settle today's events.
        """
        eva_c = _norm_eva(eva_clean)
        if not eva_c:
            return None
        cat_u = _norm_cat(cat)
        sm = int(sched_min) % 1440
        tnum_s = _norm_train_num(tnum_hint)
        hit: OpenBoardsUpdate | None = None
        with self._lock:
            if tnum_s:
                hit = self.updates_by_ride.get((eva_c, cat_u, tnum_s, sm))
            if hit is None:
                slot = self.updates_by_slot.get((eva_c, cat_u, sm))
                if slot:
                    hit = self._pick_slot_candidate(slot, tnum_s)
        if hit is None:
            return None
        if now_ts is not None and hit.updated_ts > 0 and abs(int(now_ts) - int(hit.updated_ts)) > int(max_age_sec):
            return None
        if hit.is_canceled:
            return (float(hit.delay_min if hit.delay_min is not None else 0.0), 1)
        if hit.time_type == "REAL" and hit.delay_min is not None:
            return (float(hit.delay_min), 0)
        return None

    def export_replay_snapshot(
        self,
        *,
        now_ts: int,
        max_age_sec: int = 21600,
    ) -> bytes | None:
        """Serialize active cached OpenBoards updates (with `ris_codes` & `train_num`) to compact JSON."""
        ts_now = int(now_ts)
        cutoff = ts_now - max(60, int(max_age_sec))
        deduped: dict[tuple[str, str, str, int], OpenBoardsUpdate] = {}
        with self._lock:
            for emap in self.updates_by_eva.values():
                for u in emap.values():
                    if u.updated_ts > ts_now or u.updated_ts < cutoff:
                        continue
                    dk = (u.eva_clean, u.cat, u.train_num, int(u.sched_min))
                    prev = deduped.get(dk)
                    if prev is None or u.updated_ts >= prev.updated_ts:
                        deduped[dk] = u
        if not deduped:
            return None

        evas_seen: set[str] = set()
        records: list[dict[str, Any]] = []
        for dk in sorted(deduped):
            u = deduped[dk]
            evas_seen.add(u.eva_clean)
            rec: dict[str, Any] = {
                "eva": u.eva_clean,
                "cat": u.cat,
                "sm": int(u.sched_min),
                "ts": int(u.updated_ts),
            }
            if u.train_num:
                rec["tn"] = u.train_num
            if u.delay_min is not None:
                rec["dm"] = round(float(u.delay_min), 2)
            if u.is_canceled:
                rec["can"] = 1
            if u.platform_planned:
                rec["pp"] = u.platform_planned
            if u.platform_actual and u.platform_actual != u.platform_planned:
                rec["pa"] = u.platform_actual
            if u.time_type:
                rec["tt"] = u.time_type
            if u.causes:
                rec["cs"] = list(u.causes)
            if u.ris_codes:
                rec["rc"] = [int(rc) for rc in u.ris_codes if int(rc) > 0]
            records.append(rec)

        payload = {
            "v": 2,
            "source": "openboards_40hub",
            "captured_ts": ts_now,
            "polled_evas": sorted(evas_seen),
            "n_records": len(records),
            "records": records,
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def save_replay_snapshot(
        self,
        archive_dir: Path,
        *,
        now_ts: int,
        max_age_sec: int = 21600,
        max_bytes: int = 256 * 1024 * 1024,
    ) -> Path | None:
        """Atomically persist zlib-compressed 40-hub OpenBoards snapshot with rolling FIFO disk cap."""
        raw_bytes = self.export_replay_snapshot(now_ts=now_ts, max_age_sec=max_age_sec)
        if not raw_bytes:
            return None
        archive_dir.mkdir(parents=True, exist_ok=True)
        out_p = archive_dir / f"ob40_{int(now_ts)}.json.zlib"
        if not out_p.exists():
            comp = zlib.compress(raw_bytes, level=6)
            tmp_p = archive_dir / f".ob40_{int(now_ts)}.json.zlib.{os.getpid()}.tmp"
            tmp_p.write_bytes(comp)
            tmp_p.replace(out_p)

        if max_bytes > 0:
            files = sorted(archive_dir.glob("ob40_*.json.zlib"))
            sizes: list[tuple[Path, int]] = []
            total = 0
            for fp in files:
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                sizes.append((fp, sz))
                total += sz
            for fp, sz in sizes:
                if total <= max_bytes:
                    break
                if fp == out_p:
                    continue
                try:
                    fp.unlink()
                    total -= sz
                except OSError:
                    pass
        return out_p

    def load_replay_snapshot(
        self,
        payload_bytes: bytes,
        *,
        max_ts: int | None = None,
        clear_existing: bool = True,
    ) -> int:
        """Hydrate cached OpenBoards state from `openboards_40hub` or `audit_vault` `.json(.zlib)`."""
        raw = payload_bytes
        try:
            raw = zlib.decompress(payload_bytes)
        except zlib.error:
            pass
        data = json.loads(raw.decode("utf-8"))
        records = data.get("records") if isinstance(data, dict) else None
        if not isinstance(records, list):
            return 0

        loaded = 0
        with self._lock:
            if clear_existing:
                self.updates_by_slot.clear()
                self.updates_by_ride.clear()
                self.updates_by_eva.clear()
                self.updates_by_cat_num.clear()

            for rec in records:
                if not isinstance(rec, dict):
                    continue
                eva_clean = _norm_eva(rec.get("eva"))
                cat_u = _norm_cat(str(rec.get("cat") or ""))
                if not eva_clean or not cat_u:
                    continue
                try:
                    sched_min = int(rec.get("sm")) % 1440
                    upd_ts = int(rec.get("ts") or 0)
                except (TypeError, ValueError):
                    continue
                if max_ts is not None and upd_ts > int(max_ts):
                    continue

                tnum = _norm_train_num(rec.get("tn"))
                if not tnum:
                    ln = str(rec.get("ln") or "").strip()
                    if ln:
                        m_tn = re.search(r"\b(\d{1,6})\b", ln)
                        if m_tn:
                            tnum = _norm_train_num(m_tn.group(1))

                dm_raw = rec.get("dm")
                delay_val: float | None = None
                if dm_raw is not None:
                    try:
                        dv = float(dm_raw)
                        if math.isfinite(dv):
                            delay_val = dv
                    except (TypeError, ValueError):
                        pass

                is_can = bool(rec.get("can"))
                pp = str(rec.get("pp") or "").strip()
                pa = str(rec.get("pa") or pp).strip()
                tt = str(rec.get("tt") or "").strip().upper()
                causes = tuple(
                    nc
                    for nc in (_norm_cause(str(c)) for c in (rec.get("cs") or []) if c)
                    if nc
                )
                ris_codes = tuple(
                    int(rc)
                    for rc in (rec.get("rc") or [])
                    if isinstance(rc, int) and not isinstance(rc, bool) and int(rc) > 0
                )
                upd = OpenBoardsUpdate(
                    eva_clean=eva_clean,
                    cat=cat_u,
                    train_num=tnum,
                    sched_min=sched_min,
                    delay_min=delay_val,
                    is_canceled=is_can,
                    platform_planned=pp,
                    platform_actual=pa,
                    causes=causes,
                    updated_ts=upd_ts,
                    ris_codes=ris_codes,
                    time_type=tt,
                    board=str(rec.get("board") or "").strip().lower(),
                )

                eva_k = (upd.cat, upd.train_num, upd.sched_min)
                prev_eva = self.updates_by_eva.get(upd.eva_clean, {}).get(eva_k)
                if prev_eva is not None and prev_eva.updated_ts > upd.updated_ts:
                    continue

                slot_k = (upd.eva_clean, upd.cat, upd.sched_min)
                self.updates_by_slot.setdefault(slot_k, {})[upd.train_num] = upd
                if upd.train_num:
                    self.updates_by_ride[(upd.eva_clean, upd.cat, upd.train_num, upd.sched_min)] = upd
                    self.updates_by_cat_num.setdefault((upd.cat, upd.train_num), {})[
                        (upd.eva_clean, upd.sched_min)
                    ] = upd
                self.updates_by_eva.setdefault(upd.eva_clean, {})[eva_k] = upd
                loaded += 1
        return loaded
