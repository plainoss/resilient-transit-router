"""Unit tests for Phase 1 OpenBoards fixes, daemon cleanups, and eval harness upgrades."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.eval_live_vault_ab import _paired_cluster_bootstrap  # noqa: E402
from pipeline.openboards_poller import (  # noqa: E402
    OpenBoardsPoller,
    OpenBoardsUpdate,
    _norm_cat,
    _norm_cause,
)
from pipeline.rt_inference_daemon import DbTimetablesFchgPoller, ReferenceStores  # noqa: E402


def test_norm_cat_maps_regional_brands_and_prefixes() -> None:
    assert _norm_cat("NX") == "RE"
    assert _norm_cat("OE") == "RE"
    assert _norm_cat("VIA") == "RE"
    assert _norm_cat("ARV") == "RE"
    assert _norm_cat("WFB") == "RE"
    assert _norm_cat("VLX") == "RE"
    assert _norm_cat("ENO") == "RE"

    assert _norm_cat("SBH") == "S"
    assert _norm_cat("MDS") == "S"
    assert _norm_cat("AVG") == "S"
    assert _norm_cat("S12") == "S"

    assert _norm_cat("NWB") == "RB"
    assert _norm_cat("HLB") == "RB"
    assert _norm_cat("ERB") == "RB"
    assert _norm_cat("TR") == "RB"
    assert _norm_cat("CAN") == "RB"
    assert _norm_cat("BRB") == "RB"
    assert _norm_cat("AG") == "RB"
    assert _norm_cat("ERX") == "RB"
    assert _norm_cat("NEB") == "RB"
    assert _norm_cat("NBE") == "RB"
    assert _norm_cat("EUR") == "IC"
    assert _norm_cat("ES") == "ICE"


def test_split_cat_num_prefers_standard_line_name_for_private_operator() -> None:
    item_rb = {
        "transport": {
            "category": "NX",
            "journeyNumber": "12345",
            "line": {"name": "RB 48"},
        }
    }
    assert OpenBoardsPoller._split_cat_num(item_rb) == ("RB", "12345")

    item_re = {
        "transport": {
            "category": "HLB",
            "journeyNumber": "2401",
            "line": {"name": "RE9"},
        }
    }
    assert OpenBoardsPoller._split_cat_num(item_re) == ("RE", "2401")


def test_lookup_for_stop_regional_family_fallback() -> None:
    now_ts = int(time.time())
    poller = OpenBoardsPoller(replay_only=True)
    upd = OpenBoardsUpdate(
        eva_clean="8000207",
        cat="RE",  # NX maps to RE, but RB 48 is categorized RB in GTFS
        train_num="4801",
        sched_min=615,
        delay_min=7.0,
        is_canceled=False,
        platform_planned="4",
        platform_actual="4",
        causes=("BAUARBEITEN",),
        updated_ts=now_ts - 30,
        time_type="REAL",
    )
    with poller._lock:
        poller.updates_by_slot[("8000207", "RE", 615)] = {"4801": upd}
        poller.updates_by_ride[("8000207", "RE", "4801", 615)] = upd

    # Exact match works
    assert poller.lookup_for_stop("8000207", "RE", 615, 616, tnum_hint="4801") == upd
    # RE <-> RB fallback recovers RB 48
    assert poller.lookup_for_stop("8000207", "RB", 615, 616, tnum_hint="") == upd
    # Must NOT cross FV <-> RV boundaries
    assert poller.lookup_for_stop("8000207", "ICE", 615, 616, tnum_hint="") is None
    assert poller.lookup_for_stop("8000207", "IC", 615, 616, tnum_hint="") is None


def test_norm_cause_drops_unknown_and_normalizes_de_en_texts() -> None:
    assert _norm_cause("UNKNOWN_CAUSE") == ""
    assert _norm_cause("unknown") == ""
    assert _norm_cause("Teilausfälle zwischen Hennef und Au") == "STOERUNG"
    assert _norm_cause("PARTIAL CANCELLATIONS on various route sections. Alternative traffic (SEV) has been set up.") == "STOERUNG"
    assert _norm_cause("DETOURS with stops between Hagen and Wuppertal") == "STOERUNG"
    assert _norm_cause("Umleitung wegen Bauarbeiten") == "BAUARBEITEN"
    assert _norm_cause("A repair at a switch in the Braunschweig Hbf area") == "TECHNISCHES_PROBLEM_STRECKE"
    assert _norm_cause("EIN UNFALL AN EINEM BAHNÜBERGANG") == "POLIZEIEINSATZ"
    assert _norm_cause("An accident at a level crossing") == "POLIZEIEINSATZ"
    assert _norm_cause("Due to limited vehicle availability") == "TECHNISCHES_PROBLEM_FAHRZEUG"
    assert _norm_cause("FOR TECHNICAL REASONS, DELAYS ON LINES RE 3") == "STOERUNG"


def test_message_code_index_reads_disruptions_bucket() -> None:
    payload = {
        "messages": {
            "disruptions": [
                {"messageID": 901, "code": 31, "descriptions": [{"textShort": "Construction work"}]},
            ],
            "risCauseCodes": [
                {"messageID": 902, "code": 43},
            ],
        }
    }
    idx = OpenBoardsPoller._build_message_code_index(payload)
    assert idx == {901: [31], 902: [43]}


def test_summarize_ride_scopes_cancel_code_to_stop() -> None:
    now_ts = int(time.time())
    poller = OpenBoardsPoller(replay_only=True)
    # Stop A is canceled (partial cancel), Stop B is NOT canceled and only has a partial-cancel text banner
    u_a = OpenBoardsUpdate(
        eva_clean="8000105",
        cat="RE",
        train_num="1001",
        sched_min=600,
        delay_min=0.0,
        is_canceled=True,
        platform_planned="1",
        platform_actual="1",
        causes=("STOERUNG",),
        updated_ts=now_ts - 60,
        ris_codes=(35,),
    )
    u_b = OpenBoardsUpdate(
        eva_clean="8000244",
        cat="RE",
        train_num="1001",
        sched_min=630,
        delay_min=4.0,
        is_canceled=False,
        platform_planned="5",
        platform_actual="5",
        causes=("PARTIAL CANCELLATIONS BETWEEN A AND X",),
        updated_ts=now_ts - 60,
        ris_codes=(),
    )
    with poller._lock:
        poller.updates_by_cat_num[("RE", "1001")] = {
            ("8000105", 600): u_a,
            ("8000244", 630): u_b,
        }

    # Stop A (explicitly canceled) -> has_cancel_code == 1.0
    res_a = poller.summarize_ride("RE", "1001", now_ts, stop_eva="8000105", stop_sched_min=600)
    assert res_a is not None and res_a[1] == 1.0

    # Stop B (NOT canceled) -> has_cancel_code MUST be 0.0 (no false alarm spread from Stop A!)
    res_b = poller.summarize_ride("RE", "1001", now_ts, stop_eva="8000244", stop_sched_min=630)
    assert res_b is not None and res_b[1] == 0.0

    # Unobserved stop C when only 1 of 2 stops is canceled -> has_cancel_code == 0.0
    res_c = poller.summarize_ride("RE", "1001", now_ts, stop_eva="8000999", stop_sched_min=660)
    assert res_c is not None and res_c[1] == 0.0

    # Text-only "PARTIAL CANCELLATIONS" without is_canceled or cancel RIS code -> 0.0 even unscoped
    poller2 = OpenBoardsPoller(replay_only=True)
    with poller2._lock:
        poller2.updates_by_cat_num[("RE", "1002")] = {("8000244", 630): u_b}
    res_txt = poller2.summarize_ride("RE", "1002", now_ts)
    assert res_txt is not None and res_txt[1] == 0.0


def test_paired_cluster_bootstrap_reindexes_sparse_cluster_ids() -> None:
    # Only 3 distinct clusters out of global IDs [0..1000]
    diff = np.array([-1.0, -1.0, -2.0, -2.0, -3.0, -3.0], dtype=np.float64)
    sparse_clusters = np.array([10, 10, 500, 500, 999, 999], dtype=np.int32)
    res = _paired_cluster_bootstrap(diff, sparse_clusters, n_boot=200, seed=42)
    assert res["n_clusters"] == 3
    assert res["n_rows"] == 6
    assert res["delta"] == pytest.approx(-2.0, abs=1e-5)
    assert res["p_value"] is not None and res["p_value"] <= 0.05


def test_fchg_keep_m_types_and_top_hubs_expanded() -> None:
    assert {"h", "f", "d", "q"}.issubset(DbTimetablesFchgPoller.KEEP_M_TYPES)
    ref = ReferenceStores()
    ref.load(prefer_v2=True, prefer_v5=True, prefer_v6=False)
    assert len(ref.top_hub_evas) >= 50


def test_summarize_ride_healthy_stop_not_flagged_canceled() -> None:
    poller = OpenBoardsPoller(replay_only=True)
    upd_canceled = OpenBoardsUpdate(
        eva_clean="8000105",
        cat="RE",
        train_num="100",
        sched_min=600,
        delay_min=None,
        is_canceled=True,
        platform_planned="1",
        platform_actual="1",
        causes=(),
        ris_codes=frozenset(),
        updated_ts=1_700_000_000,
    )
    upd_healthy = OpenBoardsUpdate(
        eva_clean="8000261",
        cat="RE",
        train_num="100",
        sched_min=660,
        delay_min=0.0,
        is_canceled=False,
        platform_planned="2",
        platform_actual="2",
        causes=(),
        ris_codes=frozenset(),
        updated_ts=1_700_000_000,
    )
    poller.updates_by_cat_num[("RE", "100")] = {
        ("8000105", 600): upd_canceled,
        ("8000261", 660): upd_healthy,
    }
    res_a = poller.summarize_ride("RE", "100", 1_700_000_010, stop_eva="8000105", stop_sched_min=600)
    res_b = poller.summarize_ride("RE", "100", 1_700_000_010, stop_eva="8000261", stop_sched_min=660)
    assert res_a is not None and res_a[1] == 1.0
    assert res_b is not None and res_b[1] == 0.0


def test_norm_cause_avoids_false_positive_substrings() -> None:
    assert _norm_cause("track change at platform 5") != "TECHNISCHES_PROBLEM_STRECKE"
    assert _norm_cause("Türsperrung am Wagen 2") != "TECHNISCHES_PROBLEM_STRECKE"
    assert _norm_cause("waiting passengers delaying boarding") != "ANSCHLUSS"
