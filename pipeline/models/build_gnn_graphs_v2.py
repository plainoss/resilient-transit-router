"""Overnight Phase D Step 1: Temporal Graph Cache v2 Builder.

Builds strictly causal, split-isolated chunked Heterogeneous Spatio-Temporal Graph tensors
under ``data/processed/gnn_cache_v2/`` from Causal Feature Store v2 (``data/processed/features_v2/``)
and ``data/processed/snapshots_v2/``, with precomputed unbiased ``50/50`` Iter 5 + Iter 6 priors:
  - train (full Jul 1 – Nov 18, 2026: 11,029,182 rows across 4,560 snapshots, streamed by chunk)
  - val (1,446,136 rows across 120 snapshots)
  - test (2,048,458 rows across 168 snapshots)
  - knockon_slice_test (1,267,903 rows across 167 snapshots)
  - transfers_test (305,341 pairs across 9,843 cutoffs)
  - sample_routes_test (600 leg rows / 432 itineraries across 333 cutoffs)

Compatibility with ``pipeline/models/het_st_gat.py``:
  - 4 typed causal edge sets (``trip_next`` [trip_chain], ``umlauf`` [umlauf_turnaround],
    ``overtaking_conflict`` [conflict_overtake], ``hub_window`` [hub_co_station])
  - Train-only ``scaler_stats.pt`` over the 139 active features_v2 columns (dropping ``wx_temp_c``
    per Iter 5/6 Val ablation: 136 numeric + 3 categorical + 27 nullable masks) plus Train-only
    stats for 9 engineered prior summary features.
  - Precomputed split-isolated ``50/50`` Linear PMF blend priors under ``priors/``:
      ``p_prior = 0.5 * softmax(l5) + 0.5 * softmax(l6)``
      ``prior_delay_logits = log(clamp(p_prior, 1e-7))``
      ``prior_cancel_logit = l5_cancel``
      ``prior_extra`` (9 summary/disagreement features including ``prior_i6_minus_i5_exp``)

Zero-Leakage & Memory Safety:
  - Planned topology & causal <= 2026-11-18 owner lookups across Jul–Nov in 4 hash buckets.
  - Row-range filtered chunk joins + periodic gc.collect() keep peak RSS <= 14–16 GiB.
  - ``--smoke-test`` runs a ~15–25s end-to-end test including d_model=192, 4-layer MPS check.
  - ``--verify-only`` asserts 0 cross-t_now leaks, 0 OOB indices, 0 NaN/Inf in node/edge/prior
    tensors, 1:1 EvalDatasets parity, and Test 50/50 prior CRPS ~ 2.5449m.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import resource
import shutil
import sys
import time
import unicodedata
from datetime import timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pipeline.models.common import (
    BIN_CENTERS,
    NUM_BINS,
    PROC_DIR,
    ROOT,
    configure_snap_paths,
    load_aligned_eval_datasets,
)

RAW_DIR = ROOT / "data" / "raw"
HF_DIR = RAW_DIR / "hf"
SNAP_V2_DIR = PROC_DIR / "snapshots_v2"
FEAT_V2_DIR = PROC_DIR / "features_v2"
MANIFEST_V2_PATH = FEAT_V2_DIR / "feature_manifest_v2.json"
CACHE_V2_DIR = PROC_DIR / "gnn_cache_v2"

ITER5_PREDS_DIR = PROC_DIR / "models" / "iter5" / "preds"
ITER6_PREDS_DIR = PROC_DIR / "models" / "iter6" / "preds"

PROC_FILES = {
    7: HF_DIR / "monthly_processed_data" / "data-2026-07.parquet",
    8: HF_DIR / "monthly_processed_data" / "data-2026-08.parquet",
    9: HF_DIR / "monthly_processed_data" / "data-2026-09.parquet",
    10: HF_DIR / "monthly_processed_data" / "data-2026-10.parquet",
    11: RAW_DIR / "data-2026-11.parquet",
}
PLAN_FILES = {
    7: HF_DIR / "monthly_processed_data_plan" / "data-2026-07.parquet",
    8: HF_DIR / "monthly_processed_data_plan" / "data-2026-08.parquet",
    9: HF_DIR / "monthly_processed_data_plan" / "data-2026-09.parquet",
    10: HF_DIR / "monthly_processed_data_plan" / "data-2026-10.parquet",
    11: HF_DIR / "monthly_processed_data_plan" / "data-2026-11.parquet",
}

SNAPSHOT_V2_FILES = {
    "train": SNAP_V2_DIR / "snapshots_train_v2.parquet",
    "val": SNAP_V2_DIR / "snapshots_val.parquet",
    "test": SNAP_V2_DIR / "snapshots_test.parquet",
    "knockon_slice_test": SNAP_V2_DIR / "knockon_slice_test.parquet",
    "transfers_test": SNAP_V2_DIR / "transfers_test.parquet",
    "sample_routes_test": SNAP_V2_DIR / "sample_routes_test.parquet",
}

FEATURE_V2_FILES = {
    "train": FEAT_V2_DIR / "features_train_v2.parquet",
    "val": FEAT_V2_DIR / "features_val.parquet",
    "test": FEAT_V2_DIR / "features_test.parquet",
    "knockon_slice_test": FEAT_V2_DIR / "features_knockon_slice_test.parquet",
    "transfers_test": FEAT_V2_DIR / "features_transfers_test.parquet",
    "sample_routes_test": FEAT_V2_DIR / "features_sample_routes_test.parquet",
}

EXPECTED_EVAL_COUNTS = {
    "test": 2_048_458,
    "knockon_slice_test": 1_267_903,
    "transfers_test": 305_341,
    "sample_routes_test": 600,
}

# Semantic mapping:
#   trip_next           <-> trip_chain
#   umlauf              <-> umlauf_turnaround
#   overtaking_conflict <-> conflict_overtake
#   hub_window          <-> hub_co_station
EDGE_TYPES = ("trip_next", "umlauf", "overtaking_conflict", "hub_window")
EDGE_ATTR_DIMS = {
    "trip_next": 4,
    "umlauf": 5,
    "overtaking_conflict": 6,
    "hub_window": 4,
}
PAIR_TYPES = ("transfer_hub", "trip_next", "umlauf", "overtaking_conflict")

CATEGORICAL_COLS = ("cat_idx", "owner_idx", "tod_bucket")
DROPPED_FEATURES = frozenset({"wx_temp_c"})

PRIOR_EXTRA_COLS = (
    "prior_i5_exp",
    "prior_i6_exp",
    "prior_i6_minus_i5_exp",
    "prior_blend_exp",
    "prior_blend_std",
    "prior_blend_entropy",
    "prior_p_gt6",
    "prior_p_gt15",
    "prior_i5_i6_tvd",
)

PRIOR_SPECS: list[tuple[str, str]] = [
    ("train_oof", "train"),
    ("val", "val"),
    ("test", "test"),
    ("knockon_slice_test", "knockon_slice_test"),
    ("transfers_test_A", "transfers_test"),
    ("transfers_test_B", "transfers_test"),
    ("sample_routes_test", "sample_routes_test"),
    ("sample_routes_test_dep", "sample_routes_test"),
]

MIN_FREE_BYTES = 10 * 1024**3   # >= 10 GiB free required
MAX_CACHE_BYTES = int(12.0 * 1024**3)  # <= 12.0 GiB ceiling (supports 28M-row 2-year v6 corpus)


# ---------------------------------------------------------------------------
# System, Memory & Manifest Helpers
# ---------------------------------------------------------------------------


def _schema_major(ver: Any) -> int:
    try:
        return int(str(ver).strip().split(".")[0])
    except (ValueError, IndexError):
        return 2


def configure_v2_paths(
    feat_dir: Path | None = None,
    manifest_path: Path | None = None,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    snap_dir: Path | None = None,
) -> None:
    global SNAP_V2_DIR, FEAT_V2_DIR, MANIFEST_V2_PATH, CACHE_V2_DIR, ITER5_PREDS_DIR, ITER6_PREDS_DIR
    if snap_dir is not None:
        SNAP_V2_DIR = Path(snap_dir)
        snap_train_p = None
        for cand_s in ("snapshots_train_v5.parquet", "snapshots_train_v2.parquet", "snapshots_train.parquet"):
            cand_sp = SNAP_V2_DIR / cand_s
            if cand_sp.exists():
                snap_train_p = cand_sp
                break
        if snap_train_p is None:
            snap_train_p = SNAP_V2_DIR / "snapshots_train.parquet"
        SNAPSHOT_V2_FILES.update(
            {
                "train": snap_train_p,
                "val": SNAP_V2_DIR / "snapshots_val.parquet",
                "test": SNAP_V2_DIR / "snapshots_test.parquet",
                "knockon_slice_test": SNAP_V2_DIR / "knockon_slice_test.parquet",
                "transfers_test": SNAP_V2_DIR / "transfers_test.parquet",
                "sample_routes_test": SNAP_V2_DIR / "sample_routes_test.parquet",
            }
        )
        configure_snap_paths(SNAP_V2_DIR)
    if feat_dir is not None:
        FEAT_V2_DIR = Path(feat_dir)
        train_p = None
        for cand_name in (
            "features_train_v5.parquet",
            "features_train_v4.parquet",
            "features_train_v3.parquet",
            "features_train_v2.parquet",
        ):
            cand_p = FEAT_V2_DIR / cand_name
            if cand_p.exists():
                train_p = cand_p
                break
        if train_p is None:
            train_p = FEAT_V2_DIR / "features_train_v2.parquet"
        FEATURE_V2_FILES.update(
            {
                "train": train_p,
                "val": FEAT_V2_DIR / "features_val.parquet",
                "test": FEAT_V2_DIR / "features_test.parquet",
                "knockon_slice_test": FEAT_V2_DIR / "features_knockon_slice_test.parquet",
                "transfers_test": FEAT_V2_DIR / "features_transfers_test.parquet",
                "sample_routes_test": FEAT_V2_DIR / "features_sample_routes_test.parquet",
            }
        )
        if manifest_path is None:
            for cand_m in (
                "feature_manifest_v5.json",
                "feature_manifest_v4.json",
                "feature_manifest_v3.json",
                "feature_manifest_v2.json",
            ):
                cand_mp = FEAT_V2_DIR / cand_m
                if cand_mp.exists():
                    MANIFEST_V2_PATH = cand_mp
                    break
            else:
                MANIFEST_V2_PATH = FEAT_V2_DIR / "feature_manifest_v2.json"
    if manifest_path is not None:
        MANIFEST_V2_PATH = Path(manifest_path)
    if cache_dir is not None:
        CACHE_V2_DIR = Path(cache_dir)
    if models_dir is not None:
        mdir = Path(models_dir)
        ITER5_PREDS_DIR = mdir / "iter5" / "preds"
        ITER6_PREDS_DIR = mdir / "iter6" / "preds"


def _peak_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024**3)
    return float(rss) / (1024**2)


def check_disk_budget() -> float:
    free = shutil.disk_usage(ROOT).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free disk {free / 1024**3:.2f} GiB < 10 GiB limit")
    return free / 1024**3


def load_manifest_v2() -> dict[str, Any]:
    with MANIFEST_V2_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_active_feature_schema(manifest: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Return (active_all, active_num, active_nullable), dropping wx_temp_c on v2/v3 only (v4+ gates it on RV)."""
    schema_ver = str(manifest.get("schema_version", "2.0"))
    dropped = frozenset() if _schema_major(schema_ver) >= 4 else DROPPED_FEATURES
    active_all = [c for c in manifest["all_cols"] if c not in dropped]
    active_num = [c for c in active_all if c not in CATEGORICAL_COLS]
    active_nullable = [c for c in manifest["nullable_cols"] if c not in dropped]
    assert len(active_all) >= 139, f"Expected >= 139 active cols, got {len(active_all)}"
    assert len(active_num) == len(active_all) - len(CATEGORICAL_COLS)
    assert len(active_nullable) >= 27, f"Expected >= 27 active nullable cols, got {len(active_nullable)}"
    return active_all, active_num, active_nullable


def _norm_station_py(name: str | None) -> str:
    if not name:
        return ""
    s = name.strip().lower()
    s = re.sub(r"^(s\+u|s|u)\s+", "", s)
    s = re.sub(r"\bhauptbahnhof\b", "hbf", s)
    s = re.sub(r"\bbahnhof\b|\bbhf\.?\b|\bbf\.?\b", "", s)
    s = re.sub(r"\s*\(tief\)|\s+tief\b", "", s)
    s = re.sub(r"\s*\(gl\.\s*[^)]+\)", "", s)
    s = s.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    s = re.sub(r"(nord|sued|ost|west)bahnhof\b", r"\1", s)
    s = re.sub(r"\bbusbf\b", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    parts = s.split()
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = parts[1:]
    return " ".join(parts)


def _map_train_cat_sql(col: str = "train_type") -> str:
    return f"""
    CASE
        WHEN {col} IN ('ICE', 'ECE', 'TGV', 'EST', 'RJ', 'RJX') THEN 'ICE'
        WHEN {col} IN ('IC', 'EC', 'EN', 'NJ', 'FLX', 'D', 'ICN') THEN 'IC'
        WHEN {col} IN ('RE', 'IRE', 'MEX', 'FEX', 'RRX') THEN 'RE'
        WHEN {col} IN ('S', 'BSB', 'STB') THEN 'S'
        ELSE 'RB'
    END
    """


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Stage 1: Planned Jul-Nov Topology & Causal Umlauf Turnaround Chains
# ---------------------------------------------------------------------------


def build_planned_topology_refs_v2(
    con: duckdb.DuckDBPyConnection,
    tmp_dir: Path,
    smoke_rids: set[str] | None = None,
) -> tuple[Path, Path]:
    """Build strictly planned (zero-leakage) ride adjacency & 1-to-1 Umlauf chains across Jul–Nov."""
    t0 = time.time()
    print(
        f"[init] Building Jul–Nov planned ride_adj & causal Umlauf chains "
        f"(smoke={smoke_rids is not None})...",
        flush=True,
    )

    # 1. EVA -> station_key lookup & planned stop topology source
    is_default_v2_snaps = SNAP_V2_DIR.resolve() == (PROC_DIR / "snapshots_v2").resolve()
    aux_stops_p = SNAP_V2_DIR / "_aux_stops_final.parquet"
    use_v5_aux_stops = (not is_default_v2_snaps) and aux_stops_p.exists()
    if is_default_v2_snaps:
        all_proc_files = [p for p in PROC_FILES.values() if p.exists()]
        all_plan_items = [(m, p) for m, p in PLAN_FILES.items() if p.exists()]
    elif use_v5_aux_stops:
        all_proc_files = []
        all_plan_items = []
    else:
        proc_by_ym: dict[str, Path] = {}
        for p in sorted((HF_DIR / "monthly_processed_data").glob("data-*.parquet")):
            proc_by_ym[p.stem] = p
        for p in sorted(RAW_DIR.glob("data-*.parquet")):
            proc_by_ym.setdefault(p.stem, p)
        all_proc_files = list(proc_by_ym.values())
        all_plan_items = [
            (p.stem, p) for p in sorted((HF_DIR / "monthly_processed_data_plan").glob("data-*.parquet"))
        ]

    con.execute("CREATE OR REPLACE TEMP TABLE ref_eva_sk (eva_clean VARCHAR, station_key VARCHAR)")
    if use_v5_aux_stops:
        con.execute(
            f"""
            INSERT INTO ref_eva_sk
            SELECT DISTINCT eva_clean, station_key
            FROM '{aux_stops_p}'
            WHERE eva_clean IS NOT NULL AND station_key IS NOT NULL
            """
        )
    elif all_proc_files:
        proc_eva_union = " UNION ALL ".join(
            f"SELECT eva, station_name, xml_station_name FROM '{p}' WHERE eva IS NOT NULL"
            for p in all_proc_files
        )
        pq_evas = con.execute(
            f"""
            SELECT ltrim(eva, '0') AS eva_clean,
                   FIRST(COALESCE(station_name, xml_station_name)) AS sname
            FROM ({proc_eva_union})
            GROUP BY 1
            """
        ).fetchall()
        eva_rows = [(eva_clean, _norm_station_py(sname)) for eva_clean, sname in pq_evas]
        con.executemany("INSERT INTO ref_eva_sk VALUES (?, ?)", eva_rows)

    # 2. Causal train-cutoff owner fallbacks (zero Val/Test leakage!)
    owner_line_path = tmp_dir / "_owner_line_v2.parquet"
    owner_num_path = tmp_dir / "_owner_num_v2.parquet"
    if is_default_v2_snaps:
        plan_line_union = f"""
            SELECT train_type, arrival_line_number, departure_line_number, train_owner
            FROM '{PLAN_FILES[7]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp < TIMESTAMP '2026-08-01 00:00:00'
            UNION ALL
            SELECT train_type, arrival_line_number, departure_line_number, train_owner
            FROM '{PLAN_FILES[8]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-08-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-09-01 00:00:00'
            UNION ALL
            SELECT train_type, arrival_line_number, departure_line_number, train_owner
            FROM '{PLAN_FILES[9]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-09-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-10-01 00:00:00'
            UNION ALL
            SELECT train_type, arrival_line_number, departure_line_number, train_owner
            FROM '{PLAN_FILES[10]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-10-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'
            UNION ALL
            SELECT train_type, arrival_line_number, departure_line_number, train_owner
            FROM '{PLAN_FILES[11]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00' AND snapshot_timestamp <= TIMESTAMP '2026-11-18 22:59:59'
        """
        plan_num_union = f"""
            SELECT train_type, train_number, train_owner
            FROM '{PLAN_FILES[7]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp < TIMESTAMP '2026-08-01 00:00:00'
            UNION ALL
            SELECT train_type, train_number, train_owner
            FROM '{PLAN_FILES[8]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-08-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-09-01 00:00:00'
            UNION ALL
            SELECT train_type, train_number, train_owner
            FROM '{PLAN_FILES[9]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-09-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-10-01 00:00:00'
            UNION ALL
            SELECT train_type, train_number, train_owner
            FROM '{PLAN_FILES[10]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-10-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'
            UNION ALL
            SELECT train_type, train_number, train_owner
            FROM '{PLAN_FILES[11]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00' AND snapshot_timestamp <= TIMESTAMP '2026-11-18 22:59:59'
        """
    else:
        max_tr_ts = con.execute(f"SELECT MAX(t_now_utc) FROM '{SNAPSHOT_V2_FILES['train']}'").fetchone()[0]
        ts_cut = str(max_tr_ts)
        if all_plan_items:
            plan_line_union = " UNION ALL ".join(
                f"SELECT train_type, arrival_line_number, departure_line_number, train_owner "
                f"FROM '{p}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' "
                f"AND snapshot_timestamp <= TIMESTAMP '{ts_cut}'"
                for _, p in all_plan_items
            )
            plan_num_union = " UNION ALL ".join(
                f"SELECT train_type, train_number, train_owner "
                f"FROM '{p}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' "
                f"AND snapshot_timestamp <= TIMESTAMP '{ts_cut}'"
                for _, p in all_plan_items
            )
        elif SNAPSHOT_V2_FILES["train"].exists():
            plan_line_union = (
                f"SELECT train_type, line_number AS arrival_line_number, "
                f"line_number AS departure_line_number, train_owner "
                f"FROM '{SNAPSHOT_V2_FILES['train']}' "
                f"WHERE train_owner IS NOT NULL AND COALESCE(train_type, '') != 'Bus'"
            )
            plan_num_union = (
                f"SELECT train_type, train_number, train_owner "
                f"FROM '{SNAPSHOT_V2_FILES['train']}' "
                f"WHERE train_owner IS NOT NULL AND COALESCE(train_type, '') != 'Bus'"
            )
        else:
            plan_line_union = (
                "SELECT CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS arrival_line_number, "
                "CAST(NULL AS VARCHAR) AS departure_line_number, CAST(NULL AS VARCHAR) AS train_owner WHERE FALSE"
            )
            plan_num_union = (
                "SELECT CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS train_number, "
                "CAST(NULL AS VARCHAR) AS train_owner WHERE FALSE"
            )

    con.execute(
        f"""
        COPY (
            SELECT train_type,
                   UPPER(REGEXP_REPLACE(COALESCE(arrival_line_number, departure_line_number, ''), '\\s+', '', 'g')) AS line_clean,
                   MODE(train_owner) AS train_owner
            FROM ({plan_line_union})
            WHERE COALESCE(arrival_line_number, departure_line_number, '') != ''
            GROUP BY 1, 2
        ) TO '{owner_line_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT train_type, train_number, MODE(train_owner) AS train_owner
            FROM ({plan_num_union})
            WHERE train_number IS NOT NULL
            GROUP BY 1, 2
        ) TO '{owner_num_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # 3. Collect used ride_instance_ids across all 6 snapshot Parquets so _ride_adj stays compact
    if smoke_rids is not None:
        con.execute("CREATE OR REPLACE TEMP TABLE _used_rids (rid VARCHAR)")
        con.executemany("INSERT INTO _used_rids VALUES (?)", [(r,) for r in sorted(smoke_rids)])
        proc_list = (
            [PROC_FILES[7], PROC_FILES[10], PROC_FILES[11]]
            if is_default_v2_snaps
            else all_proc_files
        )
    else:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _used_rids AS
            SELECT DISTINCT ride_instance_id AS rid FROM '{SNAPSHOT_V2_FILES['train']}'
            UNION
            SELECT DISTINCT ride_instance_id AS rid FROM '{SNAPSHOT_V2_FILES['val']}'
            UNION
            SELECT DISTINCT ride_instance_id AS rid FROM '{SNAPSHOT_V2_FILES['test']}'
            UNION
            SELECT DISTINCT ride_instance_id AS rid FROM '{SNAPSHOT_V2_FILES['knockon_slice_test']}'
            UNION
            SELECT DISTINCT ride_instance_id_A AS rid FROM '{SNAPSHOT_V2_FILES['transfers_test']}'
            UNION
            SELECT DISTINCT ride_instance_id_B AS rid FROM '{SNAPSHOT_V2_FILES['transfers_test']}'
            UNION
            SELECT DISTINCT ride_instance_id AS rid FROM '{SNAPSHOT_V2_FILES['sample_routes_test']}'
            """
        )
        proc_list = all_proc_files

    # 4. Stream planned stops across train-to-test window in 4 hash(rid) buckets
    planned_raw_path = tmp_dir / "_planned_raw_v2.parquet"
    if use_v5_aux_stops:
        con.execute(
            f"""
            COPY (
                SELECT
                    a.rid,
                    CAST(a.seq AS INTEGER) AS seq,
                    CAST(abs(hash(a.rid)) % 4 AS TINYINT) AS rid_bkt,
                    a.station_key,
                    COALESCE(a.train_cat, {_map_train_cat_sql('a.train_type')}) AS train_cat,
                    a.train_type,
                    UPPER(REGEXP_REPLACE(COALESCE(a.line_clean, ''), '\\s+', '', 'g')) AS line_clean,
                    COALESCE(a.train_number, '') AS train_number,
                    CAST(a.arr_plan_utc AS TIMESTAMP) AS arr_plan_utc,
                    CAST(a.dep_plan_utc AS TIMESTAMP) AS dep_plan_utc
                FROM '{aux_stops_p}' a
                JOIN _used_rids ur ON a.rid = ur.rid
                WHERE COALESCE(a.train_type, '') != 'Bus'
                  AND a.rid IS NOT NULL AND a.seq IS NOT NULL
            ) TO '{planned_raw_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    elif proc_list:
        proc_union = " UNION ALL ".join(
            f"""
            SELECT id, eva, train_type, line_number, train_number, train_line_station_num,
                   arrival_planned_time, departure_planned_time
            FROM '{p}'
            WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
              AND id IS NOT NULL AND train_line_station_num IS NOT NULL
            """
            for p in proc_list
        )
        smoke_filter = (
            "JOIN _used_rids ur ON regexp_extract(p.id, '^(-?[0-9]+-[0-9]{10})-[0-9]+$', 1) = ur.rid"
            if smoke_rids is not None
            else ""
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                    CAST(p.train_line_station_num AS INTEGER) AS seq,
                    CAST(abs(hash(regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1))) % 4 AS TINYINT) AS rid_bkt,
                    e.station_key,
                    {_map_train_cat_sql('p.train_type')} AS train_cat,
                    p.train_type,
                    UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
                    COALESCE(p.train_number, '') AS train_number,
                    timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                    timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc
                FROM ({proc_union}) p
                JOIN ref_eva_sk e ON ltrim(p.eva, '0') = e.eva_clean
                {smoke_filter}
            ) TO '{planned_raw_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    else:
        snap_leg_parts = [
            f"SELECT ride_instance_id AS rid, CAST(stop_seq AS INTEGER) AS seq, station_key, "
            f"train_cat, train_type, line_number, train_number, "
            f"t_sched_arr_utc AS arr_plan_utc, t_sched_dep_utc AS dep_plan_utc "
            f"FROM '{SNAPSHOT_V2_FILES[k]}' WHERE ride_instance_id IS NOT NULL AND stop_seq IS NOT NULL"
            for k in ("train", "val", "test", "knockon_slice_test")
            if SNAPSHOT_V2_FILES[k].exists()
        ]
        snap_union = " UNION ALL ".join(snap_leg_parts) if snap_leg_parts else (
            "SELECT CAST(NULL AS VARCHAR) AS rid, CAST(NULL AS INTEGER) AS seq, CAST(NULL AS VARCHAR) AS station_key, "
            "CAST(NULL AS VARCHAR) AS train_cat, CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS line_number, "
            "CAST(NULL AS VARCHAR) AS train_number, CAST(NULL AS TIMESTAMP) AS arr_plan_utc, "
            "CAST(NULL AS TIMESTAMP) AS dep_plan_utc WHERE FALSE"
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    s.rid,
                    s.seq,
                    CAST(abs(hash(s.rid)) % 4 AS TINYINT) AS rid_bkt,
                    ANY_VALUE(s.station_key) AS station_key,
                    ANY_VALUE(COALESCE(s.train_cat, {_map_train_cat_sql('s.train_type')})) AS train_cat,
                    ANY_VALUE(s.train_type) AS train_type,
                    UPPER(REGEXP_REPLACE(COALESCE(ANY_VALUE(s.line_number), ''), '\\s+', '', 'g')) AS line_clean,
                    COALESCE(ANY_VALUE(s.train_number), '') AS train_number,
                    ANY_VALUE(s.arr_plan_utc) AS arr_plan_utc,
                    ANY_VALUE(s.dep_plan_utc) AS dep_plan_utc
                FROM ({snap_union}) s
                JOIN _used_rids ur ON s.rid = ur.rid
                GROUP BY s.rid, s.seq
            ) TO '{planned_raw_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

    for bkt in range(4):
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _bkt_stops AS
            SELECT
                rid,
                seq,
                ANY_VALUE(station_key) AS station_key,
                ANY_VALUE(train_cat) AS train_cat,
                ANY_VALUE(train_type) AS train_type,
                ANY_VALUE(line_clean) AS line_clean,
                ANY_VALUE(train_number) AS train_number,
                ANY_VALUE(arr_plan_utc) AS arr_plan_utc,
                ANY_VALUE(dep_plan_utc) AS dep_plan_utc
            FROM '{planned_raw_path}'
            WHERE rid_bkt = {bkt}
            GROUP BY 1, 2
            """
        )

        adj_b_path = tmp_dir / f"_ride_adj_b{bkt}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    a.rid,
                    a.seq,
                    COALESCE(a.station_key, '') AS station_key,
                    LAG(a.station_key) OVER (PARTITION BY a.rid ORDER BY a.seq) AS prev_station_key
                FROM _bkt_stops a
                SEMI JOIN _used_rids u ON a.rid = u.rid
            ) TO '{adj_b_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        ends_b_path = tmp_dir / f"_ride_ends_b{bkt}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    ps.rid,
                    ARG_MIN(ps.station_key, ps.seq) AS first_sk,
                    ARG_MIN(ps.dep_plan_utc, ps.seq) AS first_dep_utc,
                    ARG_MAX(ps.seq, ps.seq) AS last_seq,
                    ARG_MAX(ps.station_key, ps.seq) AS last_sk,
                    ARG_MAX(ps.arr_plan_utc, ps.seq) AS last_arr_utc,
                    ANY_VALUE(ps.train_cat) AS train_cat,
                    ANY_VALUE(ps.line_clean) AS line_clean,
                    TRY_CAST(ANY_VALUE(ps.train_number) AS BIGINT) AS tn,
                    COALESCE(ANY_VALUE(ol.train_owner), ANY_VALUE(onum.train_owner), '') AS train_owner
                FROM _bkt_stops ps
                LEFT JOIN '{owner_line_path}' ol
                  ON ps.train_type = ol.train_type AND ps.line_clean = ol.line_clean
                LEFT JOIN '{owner_num_path}' onum
                  ON ps.train_type = onum.train_type AND ps.train_number = onum.train_number
                GROUP BY 1
            ) TO '{ends_b_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.execute("DROP TABLE _bkt_stops")

    planned_raw_path.unlink(missing_ok=True)
    con.execute("DROP TABLE ref_eva_sk")

    ride_adj_path = tmp_dir / "_ride_adj_v2.parquet"
    adj_glob = str(tmp_dir / "_ride_adj_b*.parquet")
    con.execute(
        f"COPY (SELECT * FROM read_parquet('{adj_glob}')) TO '{ride_adj_path}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    for p in tmp_dir.glob("_ride_adj_b*.parquet"):
        p.unlink(missing_ok=True)

    ends_glob = str(tmp_dir / "_ride_ends_b*.parquet")
    cand_df = con.execute(
        f"""
        WITH a_bucketed AS (
            SELECT *,
                   CAST(FLOOR(EPOCH(last_arr_utc) / 3600.0) AS BIGINT) + off AS hr_bucket
            FROM read_parquet('{ends_glob}')
            CROSS JOIN (VALUES (0), (1), (2)) AS o(off)
            WHERE last_arr_utc IS NOT NULL
        ),
        b_bucketed AS (
            SELECT *,
                   CAST(FLOOR(EPOCH(first_dep_utc) / 3600.0) AS BIGINT) AS hr_bucket
            FROM read_parquet('{ends_glob}')
            WHERE first_dep_utc IS NOT NULL
        )
        SELECT
            a.rid AS a_rid,
            b.rid AS b_rid,
            a.last_seq AS a_last_seq,
            a.last_arr_utc AS a_arr_plan_utc,
            b.first_dep_utc AS b_dep_plan_utc,
            CAST(EXTRACT(EPOCH FROM (b.first_dep_utc - a.last_arr_utc)) / 60.0 AS FLOAT) AS dwell_min,
            CAST(
                1.0
                + CASE WHEN a.tn IS NOT NULL AND b.tn IS NOT NULL AND abs(a.tn - b.tn) = 1 THEN 4.0 ELSE 0.0 END
                + CASE WHEN a.line_clean != '' AND a.line_clean = b.line_clean THEN 2.0 ELSE 0.0 END
                + CASE WHEN a.tn IS NOT NULL AND b.tn IS NOT NULL AND (a.tn % 2) != (b.tn % 2) THEN 1.0 ELSE 0.0 END
                + CASE WHEN a.train_owner != '' AND a.train_owner = b.train_owner THEN 1.0 ELSE 0.0 END
                - abs(EXTRACT(EPOCH FROM (b.first_dep_utc - a.last_arr_utc)) / 60.0 - 20.0) / 100.0
            AS FLOAT) AS score
        FROM b_bucketed b
        JOIN a_bucketed a
          ON a.last_sk = b.first_sk
         AND a.train_cat = b.train_cat
         AND a.hr_bucket = b.hr_bucket
         AND a.rid != b.rid
         AND (a.train_owner = '' OR b.train_owner = '' OR a.train_owner = b.train_owner)
         AND b.first_dep_utc BETWEEN a.last_arr_utc + INTERVAL '3 minutes' AND a.last_arr_utc + INTERVAL '65 minutes'
         AND (
             (a.tn IS NOT NULL AND b.tn IS NOT NULL AND abs(a.tn - b.tn) = 1)
             OR (a.line_clean != '' AND a.line_clean = b.line_clean)
             OR (a.train_owner != '' AND a.train_owner = b.train_owner
                 AND b.first_dep_utc BETWEEN a.last_arr_utc + INTERVAL '5 minutes' AND a.last_arr_utc + INTERVAL '45 minutes')
         )
        ORDER BY score DESC, abs(dwell_min - 20.0) ASC, a_rid, b_rid
        """
    ).df()
    for p in tmp_dir.glob("_ride_ends_b*.parquet"):
        p.unlink(missing_ok=True)
    con.execute("DROP TABLE _used_rids")

    used_a: set[str] = set()
    used_b: set[str] = set()
    keep_idx: list[int] = []
    a_rids = cand_df["a_rid"].to_numpy()
    b_rids = cand_df["b_rid"].to_numpy()
    for i in range(len(cand_df)):
        ar, br = a_rids[i], b_rids[i]
        if ar not in used_a and br not in used_b:
            used_a.add(ar)
            used_b.add(br)
            keep_idx.append(i)

    umlauf_df = cand_df.iloc[keep_idx].reset_index(drop=True)
    umlauf_path = tmp_dir / "_umlauf_chains_v2.parquet"
    pq.write_table(pa.Table.from_pandas(umlauf_df, preserve_index=False), umlauf_path, compression="zstd")
    del cand_df, umlauf_df
    gc.collect()
    print(
        f"[init] Built planned ride_adj & {len(keep_idx):,} 1-to-1 Umlauf chains in {time.time() - t0:.2f}s "
        f"(peak_rss={_peak_rss_gib():.2f} GiB).",
        flush=True,
    )
    return ride_adj_path, umlauf_path


# ---------------------------------------------------------------------------
# Stage 2: Split-Isolated 50/50 Iter 5 + Iter 6 Priors & Summary Features
# ---------------------------------------------------------------------------


def _compute_prior_block(
    l5_blk: np.ndarray,
    l6_blk: np.ndarray,
    centers: np.ndarray,
    centers_sq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 50/50 Linear PMF blend log-probs & 9 engineered prior summary features."""
    p5 = _softmax_f64(l5_blk)
    p6 = _softmax_f64(l6_blk)
    p_blend = 0.5 * p5 + 0.5 * p6
    p_clamp = np.clip(p_blend, 1e-7, 1.0)
    prior_delay_logits = np.log(p_clamp).astype(np.float16)

    exp5 = p5 @ centers
    exp6 = p6 @ centers
    exp_b = p_blend @ centers
    var_b = np.maximum(0.0, (p_blend @ centers_sq) - exp_b * exp_b)
    std_b = np.sqrt(var_b)
    entropy_b = -np.sum(p_blend * np.log(p_clamp), axis=1)
    p_gt6 = np.sum(p_blend[:, 6:], axis=1)
    p_gt15 = np.sum(p_blend[:, 9:], axis=1)
    tvd = 0.5 * np.sum(np.abs(p6 - p5), axis=1)

    extra = np.stack(
        [
            exp5,
            exp6,
            exp6 - exp5,
            exp_b,
            std_b,
            entropy_b,
            p_gt6,
            p_gt15,
            tvd,
        ],
        axis=1,
    ).astype(np.float32)
    return prior_delay_logits, extra


def build_unbiased_priors_v2(
    priors_dir: Path,
    train_row_cap: int | None = None,
    block_size: int = 250_000,
) -> dict[str, Any]:
    """Compute strictly split-isolated 50/50 Iter5+Iter6 priors and Train-only summary scaler."""
    t0 = time.time()
    priors_dir.mkdir(parents=True, exist_ok=True)
    centers = BIN_CENTERS.astype(np.float64)
    centers_sq = centers * centers
    n_extra = len(PRIOR_EXTRA_COLS)

    # Pass 1: Fit prior_extra mean/std STRICTLY on train_oof (ZERO Val/Test stats!)
    l5_tr = np.load(ITER5_PREDS_DIR / "train_oof_delay_logits.npy", mmap_mode="r")
    l6_tr = np.load(ITER6_PREDS_DIR / "train_oof_delay_logits.npy", mmap_mode="r")
    n_tr_full = len(l5_tr)
    n_tr = min(n_tr_full, train_row_cap) if train_row_cap is not None else n_tr_full

    extra_sum = np.zeros(n_extra, dtype=np.float64)
    extra_sum_sq = np.zeros(n_extra, dtype=np.float64)
    for s in range(0, n_tr, block_size):
        e = min(n_tr, s + block_size)
        _, ext_blk = _compute_prior_block(l5_tr[s:e], l6_tr[s:e], centers, centers_sq)
        ext_f64 = ext_blk.astype(np.float64)
        extra_sum += ext_f64.sum(axis=0)
        extra_sum_sq += (ext_f64 * ext_f64).sum(axis=0)
    del l5_tr, l6_tr

    extra_mean = (extra_sum / max(1, n_tr)).astype(np.float32)
    extra_var = np.maximum(0.0, (extra_sum_sq / max(1, n_tr)) - extra_mean.astype(np.float64) ** 2)
    extra_std = np.maximum(1e-4, np.sqrt(extra_var)).astype(np.float32)

    # Pass 2: Stream & save split-isolated float16 prior tensors for every prefix
    manifest_priors: dict[str, Any] = {}
    for prefix, split_key in PRIOR_SPECS:
        l5_p = ITER5_PREDS_DIR / f"{prefix}_delay_logits.npy"
        c5_p = ITER5_PREDS_DIR / f"{prefix}_cancel_logits.npy"
        l6_p = ITER6_PREDS_DIR / f"{prefix}_delay_logits.npy"

        l5_mm = np.load(l5_p, mmap_mode="r")
        c5_mm = np.load(c5_p, mmap_mode="r")
        l6_mm = np.load(l6_p, mmap_mode="r")
        expected_rows = pq.ParquetFile(FEATURE_V2_FILES[split_key]).metadata.num_rows
        assert l5_mm.shape == (expected_rows, NUM_BINS), f"{l5_p}: {l5_mm.shape} != {(expected_rows, NUM_BINS)}"
        assert l6_mm.shape == (expected_rows, NUM_BINS), f"{l6_p}: {l6_mm.shape} != {(expected_rows, NUM_BINS)}"
        assert c5_mm.shape == (expected_rows,), f"{c5_p}: {c5_mm.shape} != {(expected_rows,)}"

        n_rows = min(expected_rows, train_row_cap) if (prefix == "train_oof" and train_row_cap is not None) else expected_rows

        out_delay_p = priors_dir / f"{prefix}_prior_delay_logits.npy"
        out_can_p = priors_dir / f"{prefix}_prior_cancel_logit.npy"
        out_ext_p = priors_dir / f"{prefix}_prior_extra.npy"

        delay_out = np.lib.format.open_memmap(out_delay_p, mode="w+", dtype=np.float16, shape=(n_rows, NUM_BINS))
        can_out = np.lib.format.open_memmap(out_can_p, mode="w+", dtype=np.float16, shape=(n_rows,))
        ext_out = np.lib.format.open_memmap(out_ext_p, mode="w+", dtype=np.float16, shape=(n_rows, n_extra))

        for s in range(0, n_rows, block_size):
            e = min(n_rows, s + block_size)
            l5_b = np.asarray(l5_mm[s:e])
            l6_b = np.asarray(l6_mm[s:e])
            c5_b = np.asarray(c5_mm[s:e], dtype=np.float16)
            assert np.all(np.isfinite(l5_b)) and np.all(np.isfinite(l6_b)) and np.all(np.isfinite(c5_b)), (
                f"Non-finite raw Iter5/6 prior in {prefix}[{s}:{e}]"
            )
            d_b, ext_b = _compute_prior_block(l5_b, l6_b, centers, centers_sq)
            ext_std_b = np.clip((ext_b - extra_mean[None, :]) / extra_std[None, :], -20.0, 20.0).astype(np.float16)
            assert np.all(np.isfinite(d_b)) and np.all(np.isfinite(ext_std_b)), (
                f"Non-finite blended prior in {prefix}[{s}:{e}]"
            )
            delay_out[s:e] = d_b
            can_out[s:e] = c5_b
            ext_out[s:e] = ext_std_b

        delay_out.flush()
        can_out.flush()
        ext_out.flush()
        del delay_out, can_out, ext_out, l5_mm, c5_mm, l6_mm

        manifest_priors[prefix] = {
            "split": split_key,
            "n_rows": int(n_rows),
            "delay_file": f"priors/{out_delay_p.name}",
            "cancel_file": f"priors/{out_can_p.name}",
            "extra_file": f"priors/{out_ext_p.name}",
            "dtype": "float16",
        }
        print(f"[priors] Exported 50/50 prior for {prefix:<24} rows={n_rows:,}", flush=True)

    gc.collect()
    print(
        f"[priors] Built all 8 split-isolated 50/50 priors in {time.time() - t0:.2f}s "
        f"(peak_rss={_peak_rss_gib():.2f} GiB).",
        flush=True,
    )
    return {
        "prior_extra_cols": list(PRIOR_EXTRA_COLS),
        "prior_extra_mean": extra_mean,
        "prior_extra_std": extra_std,
        "files": manifest_priors,
    }


# ---------------------------------------------------------------------------
# Stage 3: Train-Only Scaler Stats over 139 Active v2 Features
# ---------------------------------------------------------------------------


def build_train_scaler_stats_v2(
    manifest: dict[str, Any],
    out_path: Path,
    prior_stats: dict[str, Any],
    max_train_rows: int | None = None,
) -> dict[str, Any]:
    """Fit imputation & standardization strictly on features_train_v2.parquet (column-by-column)."""
    t0 = time.time()
    active_all, num_cols, nullable_cols = get_active_feature_schema(manifest)
    nullable_set = set(nullable_cols)
    feat_path = FEATURE_V2_FILES["train"]
    pf = pq.ParquetFile(feat_path)
    n_full = pf.metadata.num_rows
    n = min(n_full, max_train_rows) if max_train_rows is not None else n_full

    means = np.zeros(len(num_cols), dtype=np.float32)
    stds = np.ones(len(num_cols), dtype=np.float32)
    impute_vals = np.zeros(len(num_cols), dtype=np.float32)

    for j, c in enumerate(num_cols):
        tbl_c = pq.read_table(feat_path, columns=[c])
        if max_train_rows is not None:
            tbl_c = tbl_c.slice(0, n)
        arr = tbl_c[c].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        del tbl_c

        if np.any(np.isinf(arr)):
            raise AssertionError(f"Train feature {c} contains +/-Inf")
        finite = np.isfinite(arr)
        if not np.all(finite):
            if c not in nullable_set:
                raise AssertionError(f"Train non-nullable feature {c} has {int((~finite).sum())} NaNs")
            if c.endswith("_age_min"):
                fill = np.float32(-1.0)
            elif c.startswith("wx_"):
                fill = np.float32(np.median(arr[finite])) if np.any(finite) else np.float32(0.0)
            else:
                fill = np.float32(0.0)
            impute_vals[j] = fill
            arr = arr.copy()
            arr[~finite] = fill
        else:
            impute_vals[j] = np.float32(0.0)

        m = float(np.mean(arr, dtype=np.float64))
        v = float(np.var(arr, dtype=np.float64))
        s = max(1e-4, float(np.sqrt(v)))
        means[j] = np.float32(m)
        stds[j] = np.float32(s)

    assert np.all(np.isfinite(impute_vals)) and np.all(np.isfinite(means)) and np.all(np.isfinite(stds))
    assert np.all(stds >= 1e-4)

    payload = {
        "all_cols": active_all,
        "dropped_cols": sorted(DROPPED_FEATURES),
        "cat_cols": list(CATEGORICAL_COLS),
        "num_cols": num_cols,
        "nullable_cols": nullable_cols,
        "impute_vals": torch.from_numpy(impute_vals),
        "mean": torch.from_numpy(means),
        "std": torch.from_numpy(stds),
        "prior_extra_cols": list(prior_stats["prior_extra_cols"]),
        "prior_extra_mean": torch.from_numpy(prior_stats["prior_extra_mean"]),
        "prior_extra_std": torch.from_numpy(prior_stats["prior_extra_std"]),
        "cat_vocab": manifest["categorical_vocabs"]["cat_vocab"],
        "owner_vocab": manifest["categorical_vocabs"]["owner_vocab"],
        "n_train_rows": int(n),
        "stats_source": f"train_only_{FEATURE_V2_FILES['train'].stem}",
    }
    torch.save(payload, out_path)
    gc.collect()
    print(
        f"[scaler] Fit Train-only scaler ({len(active_all)} active cols = {len(num_cols)} num + "
        f"{len(CATEGORICAL_COLS)} cat, {len(nullable_cols)} masks, {len(PRIOR_EXTRA_COLS)} prior_extra, "
        f"N={n:,}) in {time.time() - t0:.2f}s (peak_rss={_peak_rss_gib():.2f} GiB).",
        flush=True,
    )
    return {
        "n_active_cols": len(active_all),
        "n_num_cols": len(num_cols),
        "n_nullable_cols": len(nullable_cols),
        "n_cat_cols": len(CATEGORICAL_COLS),
        "n_prior_extra_cols": len(PRIOR_EXTRA_COLS),
        "dropped_cols": sorted(DROPPED_FEATURES),
        "n_train_rows": int(n),
        "stats_source": f"train_only_{FEATURE_V2_FILES['train'].stem}",
    }


# ---------------------------------------------------------------------------
# Stage 4: Causal Typed Edge & Copula Pair Packing (100% het_st_gat.py Compat)
# ---------------------------------------------------------------------------


DEFAULT_MIN_TRANSFER_MIN: float = 6.0
PAIR_MARGIN_NAN_FILL: float = 0.0
PAIR_ACTUAL_MARGIN_NAN_FILL: float = -1.0


def _pack_chunk_edges_and_pairs(
    con: duckdb.DuckDBPyConnection,
    nodes_table: str,
    umlauf_path: Path,
    include_pairs: bool,
    n_snaps: int,
    min_transfer_min: float = DEFAULT_MIN_TRANSFER_MIN,
) -> dict[str, Any]:
    """Extract per-snapshot local nodes, 4 typed causal edge sets, and optional copula pairs."""
    # 1. trip_next (trip_chain): consecutive stops on same ride_instance_id within snapshot
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _e_trip AS
        WITH seq_pairs AS (
            SELECT
                snap_idx,
                local_idx AS u_idx,
                LEAD(local_idx) OVER (PARTITION BY snap_idx, ride_instance_id ORDER BY stop_seq, local_idx) AS v_idx,
                t_sched_arr_utc AS u_arr,
                LEAD(t_sched_arr_utc) OVER (PARTITION BY snap_idx, ride_instance_id ORDER BY stop_seq, local_idx) AS v_arr,
                LEAD(seg_sched_reserve_min) OVER (PARTITION BY snap_idx, ride_instance_id ORDER BY stop_seq, local_idx) AS v_res,
                LEAD(seg_tracks) OVER (PARTITION BY snap_idx, ride_instance_id ORDER BY stop_seq, local_idx) AS v_trk
            FROM {nodes_table}
        ),
        valid AS (
            SELECT
                snap_idx, u_idx, v_idx,
                CAST(GREATEST(-60.0, LEAST(240.0, EXTRACT(EPOCH FROM (v_arr - u_arr)) / 60.0)) AS FLOAT) AS dt_uv,
                CAST(COALESCE(v_res, 0.0) AS FLOAT) AS res_min,
                CAST(COALESCE(v_trk, 2.0) AS FLOAT) AS tracks
            FROM seq_pairs
            WHERE v_idx IS NOT NULL
        ),
        bidir AS (
            SELECT snap_idx, u_idx AS src, v_idx AS dst, dt_uv AS dt_min, res_min, tracks, 1.0::FLOAT AS dir_flag FROM valid
            UNION ALL
            SELECT snap_idx, v_idx AS src, u_idx AS dst, (-dt_uv)::FLOAT AS dt_min, res_min, tracks, (-1.0)::FLOAT AS dir_flag FROM valid
        )
        SELECT * FROM bidir ORDER BY snap_idx, src, dst
        """
    )

    # 2. umlauf (umlauf_turnaround): planned turnaround chains within snapshot
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _e_umlauf AS
        WITH ride_ext AS (
            SELECT
                snap_idx,
                ride_instance_id AS rid,
                ARG_MIN(local_idx, stop_seq) AS first_idx,
                ARG_MIN(COALESCE(t_sched_dep_utc, t_sched_arr_utc), stop_seq) AS first_sched_utc,
                ARG_MIN(d_obs_upstream, stop_seq) AS first_d_obs,
                ARG_MIN(has_obs_upstream, stop_seq) AS first_has_obs,
                ARG_MAX(local_idx, stop_seq) AS last_idx,
                ARG_MAX(t_sched_arr_utc, stop_seq) AS last_sched_utc,
                ARG_MAX(d_obs_upstream, stop_seq) AS last_d_obs,
                ARG_MAX(has_obs_upstream, stop_seq) AS last_has_obs
            FROM {nodes_table}
            GROUP BY 1, 2
        ),
        pairs AS (
            SELECT
                a.snap_idx,
                a.last_idx AS a_idx,
                b.first_idx AS b_idx,
                u.dwell_min,
                u.score,
                CAST(COALESCE(a.last_d_obs, 0.0) AS FLOAT) AS a_d_obs,
                CAST(COALESCE(a.last_has_obs, 0) AS FLOAT) AS a_has_obs,
                CAST(COALESCE(b.first_d_obs, 0.0) AS FLOAT) AS b_d_obs,
                CAST(COALESCE(b.first_has_obs, 0) AS FLOAT) AS b_has_obs
            FROM ride_ext a
            JOIN '{umlauf_path}' u ON a.rid = u.a_rid
            JOIN ride_ext b ON a.snap_idx = b.snap_idx AND b.rid = u.b_rid
            WHERE a.last_idx != b.first_idx
              AND a.last_sched_utc <= b.first_sched_utc
        ),
        bidir AS (
            SELECT snap_idx, a_idx AS src, b_idx AS dst, dwell_min, score, a_d_obs AS d_obs_src, a_has_obs AS has_obs_src, 1.0::FLOAT AS dir_flag FROM pairs
            UNION ALL
            SELECT snap_idx, b_idx AS src, a_idx AS dst, dwell_min, score, b_d_obs AS d_obs_src, b_has_obs AS has_obs_src, (-1.0)::FLOAT AS dir_flag FROM pairs
        )
        SELECT * FROM bidir ORDER BY snap_idx, src, dst
        """
    )

    # 3. overtaking_conflict (conflict_overtake): ICE/IC <-> RE/RB/S at same station within |dt| <= 20m
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _e_overtake AS
        WITH pairs AS (
            SELECT
                f.snap_idx,
                f.local_idx AS f_idx,
                r.local_idx AS r_idx,
                CAST(EXTRACT(EPOCH FROM (r.t_sched_arr_utc - f.t_sched_arr_utc)) / 60.0 AS FLOAT) AS dt_fr,
                CAST(GREATEST(COALESCE(r.seg_has_nonstop_overtaking, 0), COALESCE(f.seg_has_nonstop_overtaking, 0)) AS FLOAT) AS has_nonstop_ov,
                CAST(GREATEST(COALESCE(r.seg_single_track, 0), COALESCE(f.seg_single_track, 0)) AS FLOAT) AS single_track,
                CAST(CASE WHEN f.prev_station_key IS NOT NULL AND f.prev_station_key = r.prev_station_key THEN 1.0 ELSE 0.0 END AS FLOAT) AS same_prev_st,
                CAST(COALESCE(f.d_obs_upstream, 0.0) AS FLOAT) AS f_d_obs,
                CAST(COALESCE(r.d_obs_upstream, 0.0) AS FLOAT) AS r_d_obs
            FROM {nodes_table} f
            JOIN {nodes_table} r
              ON f.snap_idx = r.snap_idx
             AND f.station_key = r.station_key
             AND f.station_key != ''
             AND f.ride_instance_id != r.ride_instance_id
             AND f.train_cat IN ('ICE', 'IC')
             AND r.train_cat IN ('RE', 'RB', 'S')
             AND abs(EXTRACT(EPOCH FROM (r.t_sched_arr_utc - f.t_sched_arr_utc))) <= 1200.0
        ),
        bidir AS (
            SELECT snap_idx, f_idx AS src, r_idx AS dst, dt_fr AS t_gap_min, 1.0::FLOAT AS is_fv_to_reg,
                   has_nonstop_ov, single_track, same_prev_st, f_d_obs AS d_obs_src FROM pairs
            UNION ALL
            SELECT snap_idx, r_idx AS src, f_idx AS dst, (-dt_fr)::FLOAT AS t_gap_min, 0.0::FLOAT AS is_fv_to_reg,
                   has_nonstop_ov, single_track, same_prev_st, r_d_obs AS d_obs_src FROM pairs
        )
        SELECT * FROM bidir ORDER BY snap_idx, src, dst
        """
    )

    # 4. hub_window (hub_co_station): same station within |dt| <= 15m, capped at top-16 closest neighbors
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _e_hub AS
        WITH raw_dir AS (
            SELECT
                a.snap_idx,
                a.local_idx AS src,
                b.local_idx AS dst,
                CAST(EXTRACT(EPOCH FROM (b.t_sched_arr_utc - a.t_sched_arr_utc)) / 60.0 AS FLOAT) AS dt_sched_min,
                CAST(CASE WHEN a.train_cat = b.train_cat THEN 1.0 ELSE 0.0 END AS FLOAT) AS same_cat,
                CAST(COALESCE(b.hub_in_deg, 2) AS FLOAT) AS hub_in_deg,
                CAST(COALESCE(a.hub_late_rate_at_tnow, 0.0) AS FLOAT) AS hub_late_rate,
                ROW_NUMBER() OVER (
                    PARTITION BY a.snap_idx, a.local_idx
                    ORDER BY abs(EXTRACT(EPOCH FROM (b.t_sched_arr_utc - a.t_sched_arr_utc))), b.local_idx
                ) AS rn
            FROM {nodes_table} a
            JOIN {nodes_table} b
              ON a.snap_idx = b.snap_idx
             AND a.station_key = b.station_key
             AND a.station_key != ''
             AND a.ride_instance_id != b.ride_instance_id
             AND abs(EXTRACT(EPOCH FROM (b.t_sched_arr_utc - a.t_sched_arr_utc))) <= 900.0
        )
        SELECT snap_idx, src, dst, dt_sched_min, same_cat, hub_in_deg, hub_late_rate
        FROM raw_dir
        WHERE rn <= 16
        ORDER BY snap_idx, src, dst
        """
    )

    def _fetch_edges(tbl_name: str, attr_cols: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attr_sql = ", ".join(attr_cols)
        df = con.execute(f"SELECT snap_idx, src, dst, {attr_sql} FROM {tbl_name} ORDER BY snap_idx, src, dst").df()
        if len(df) == 0:
            return (
                torch.zeros((2, 0), dtype=torch.int32),
                torch.zeros((0, len(attr_cols)), dtype=torch.float16),
                torch.zeros(n_snaps + 1, dtype=torch.int64),
            )
        snaps = df["snap_idx"].to_numpy(dtype=np.int64)
        counts = np.bincount(snaps, minlength=n_snaps)
        ptr = np.zeros(n_snaps + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        ei = np.array(
            np.stack(
                [df["src"].to_numpy(dtype=np.int32), df["dst"].to_numpy(dtype=np.int32)],
                axis=0,
            ),
            dtype=np.int32,
            copy=True,
        )
        ea = np.array(
            np.nan_to_num(df[attr_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=240.0, neginf=-240.0),
            dtype=np.float16,
            copy=True,
        )
        return torch.from_numpy(ei), torch.from_numpy(ea), torch.from_numpy(ptr)

    edge_index: dict[str, torch.Tensor] = {}
    edge_attr: dict[str, torch.Tensor] = {}
    edge_ptr: dict[str, torch.Tensor] = {}

    edge_index["trip_next"], edge_attr["trip_next"], edge_ptr["trip_next"] = _fetch_edges(
        "_e_trip", ["dt_min", "res_min", "tracks", "dir_flag"]
    )
    edge_index["umlauf"], edge_attr["umlauf"], edge_ptr["umlauf"] = _fetch_edges(
        "_e_umlauf", ["dwell_min", "score", "d_obs_src", "has_obs_src", "dir_flag"]
    )
    edge_index["overtaking_conflict"], edge_attr["overtaking_conflict"], edge_ptr["overtaking_conflict"] = _fetch_edges(
        "_e_overtake", ["t_gap_min", "is_fv_to_reg", "has_nonstop_ov", "single_track", "same_prev_st", "d_obs_src"]
    )
    edge_index["hub_window"], edge_attr["hub_window"], edge_ptr["hub_window"] = _fetch_edges(
        "_e_hub", ["dt_sched_min", "same_cat", "hub_in_deg", "hub_late_rate"]
    )

    out: dict[str, Any] = {
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_ptr": edge_ptr,
    }

    if include_pairs:
        min_tr_f = float(min_transfer_min)
        pairs_df = con.execute(
            f"""
            WITH p_tr_raw AS (
                SELECT
                    a.snap_idx,
                    a.local_idx AS src,
                    b.local_idx AS dst,
                    CAST(0 AS TINYINT) AS pair_type,
                    -- Strictly scheduled margin (sched_buffer_min - min_transfer_min); NEVER includes realized delays or cancellations.
                    CAST(
                        (EXTRACT(EPOCH FROM (COALESCE(b.t_sched_dep_utc, b.t_sched_arr_utc) - a.t_sched_arr_utc)) / 60.0)
                        - {min_tr_f}
                    AS FLOAT) AS pair_margin,
                    -- Realized margin stored separately for label/audit only (never fed to model inputs).
                    CAST(
                        CASE WHEN a.y_canceled = 0 AND b.y_canceled = 0
                             THEN (EXTRACT(EPOCH FROM (COALESCE(b.t_sched_dep_utc, b.t_sched_arr_utc) - a.t_sched_arr_utc)) / 60.0)
                                  - {min_tr_f}
                                  + COALESCE(b.y_delay_min, 0.0) - COALESCE(a.y_delay_min, 0.0)
                             ELSE -1.0 END
                    AS FLOAT) AS pair_actual_margin,
                    ROW_NUMBER() OVER (
                        PARTITION BY a.snap_idx
                        ORDER BY abs(hash(a.id || '#' || b.id))
                    ) AS rn
                FROM {nodes_table} a
                JOIN {nodes_table} b
                  ON a.snap_idx = b.snap_idx
                 AND a.station_key = b.station_key
                 AND a.station_key != ''
                 AND a.ride_instance_id != b.ride_instance_id
                 AND EXTRACT(EPOCH FROM (COALESCE(b.t_sched_dep_utc, b.t_sched_arr_utc) - a.t_sched_arr_utc)) / 60.0
                     BETWEEN 1.0 AND 41.0
            ),
            p_trip_raw AS (
                SELECT
                    snap_idx, src, dst,
                    CAST(1 AS TINYINT) AS pair_type,
                    dt_min AS pair_margin,
                    dt_min AS pair_actual_margin,
                    ROW_NUMBER() OVER (PARTITION BY snap_idx ORDER BY hash(CAST(src AS BIGINT) * 100003 + CAST(dst AS BIGINT))) AS rn
                FROM _e_trip
                WHERE dir_flag > 0.0
            ),
            p_um_raw AS (
                SELECT
                    snap_idx, src, dst,
                    CAST(2 AS TINYINT) AS pair_type,
                    dwell_min AS pair_margin,
                    dwell_min AS pair_actual_margin,
                    ROW_NUMBER() OVER (PARTITION BY snap_idx ORDER BY hash(CAST(src AS BIGINT) * 100003 + CAST(dst AS BIGINT))) AS rn
                FROM _e_umlauf
                WHERE dir_flag > 0.0
            ),
            p_ov_raw AS (
                SELECT
                    snap_idx, src, dst,
                    CAST(3 AS TINYINT) AS pair_type,
                    t_gap_min AS pair_margin,
                    t_gap_min AS pair_actual_margin,
                    ROW_NUMBER() OVER (PARTITION BY snap_idx ORDER BY hash(CAST(src AS BIGINT) * 100003 + CAST(dst AS BIGINT))) AS rn
                FROM _e_overtake
                WHERE is_fv_to_reg > 0.5
            ),
            all_p AS (
                SELECT snap_idx, src, dst, pair_type, pair_margin, pair_actual_margin FROM p_tr_raw WHERE rn <= 512
                UNION ALL
                SELECT snap_idx, src, dst, pair_type, pair_margin, pair_actual_margin FROM p_trip_raw WHERE rn <= 512
                UNION ALL
                SELECT snap_idx, src, dst, pair_type, pair_margin, pair_actual_margin FROM p_um_raw WHERE rn <= 256
                UNION ALL
                SELECT snap_idx, src, dst, pair_type, pair_margin, pair_actual_margin FROM p_ov_raw WHERE rn <= 256
            )
            SELECT * FROM all_p ORDER BY snap_idx, pair_type, src, dst
            """
        ).df()

        if len(pairs_df) == 0:
            out["pair_index"] = torch.zeros((2, 0), dtype=torch.int32)
            out["pair_type"] = torch.zeros((0,), dtype=torch.int8)
            out["pair_margin"] = torch.zeros((0,), dtype=torch.float16)
            out["pair_actual_margin"] = torch.zeros((0,), dtype=torch.float16)
            out["pair_ptr"] = torch.zeros(n_snaps + 1, dtype=torch.int64)
        else:
            p_snaps = pairs_df["snap_idx"].to_numpy(dtype=np.int64)
            p_counts = np.bincount(p_snaps, minlength=n_snaps)
            p_ptr = np.zeros(n_snaps + 1, dtype=np.int64)
            np.cumsum(p_counts, out=p_ptr[1:])
            pi = np.array(
                np.stack(
                    [pairs_df["src"].to_numpy(dtype=np.int32), pairs_df["dst"].to_numpy(dtype=np.int32)],
                    axis=0,
                ),
                dtype=np.int32,
                copy=True,
            )
            pm = np.array(
                np.nan_to_num(pairs_df["pair_margin"].to_numpy(dtype=np.float32), nan=PAIR_MARGIN_NAN_FILL),
                dtype=np.float16,
                copy=True,
            )
            pam = np.array(
                np.nan_to_num(pairs_df["pair_actual_margin"].to_numpy(dtype=np.float32), nan=PAIR_ACTUAL_MARGIN_NAN_FILL),
                dtype=np.float16,
                copy=True,
            )
            pt = np.array(pairs_df["pair_type"].to_numpy(dtype=np.int8), dtype=np.int8, copy=True)
            out["pair_index"] = torch.from_numpy(pi)
            out["pair_type"] = torch.from_numpy(pt)
            out["pair_margin"] = torch.from_numpy(pm)
            out["pair_actual_margin"] = torch.from_numpy(pam)
            out["pair_ptr"] = torch.from_numpy(p_ptr)

    for tbl_name in ("_e_trip", "_e_umlauf", "_e_overtake", "_e_hub"):
        con.execute(f"DROP TABLE {tbl_name}")
    return out


def build_single_leg_split_cache_v2(
    con: duckdb.DuckDBPyConnection,
    split_name: str,
    ride_adj_path: Path,
    umlauf_path: Path,
    out_dir: Path,
    target_nodes_per_chunk: int = 260_000,
    max_chunks: int | None = None,
) -> dict[str, Any]:
    """Build chunked snapshot graph cache for train, val, test, or knockon_slice_test."""
    t0 = time.time()
    snap_path = SNAPSHOT_V2_FILES[split_name]
    feat_path = FEATURE_V2_FILES[split_name]
    include_pairs = split_name in ("train", "val")

    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    tnow_rows = con.execute(
        f"""
        SELECT t_now_utc, COUNT(*) AS cnt
        FROM '{snap_path}'
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    chunks_tnow: list[list[Any]] = []
    cur_list: list[Any] = []
    cur_cnt = 0
    for tn, cnt in tnow_rows:
        if cur_list and cur_cnt + int(cnt) > target_nodes_per_chunk:
            chunks_tnow.append(cur_list)
            cur_list = []
            cur_cnt = 0
        cur_list.append(tn)
        cur_cnt += int(cnt)
    if cur_list:
        chunks_tnow.append(cur_list)

    if max_chunks is not None:
        chunks_tnow = chunks_tnow[:max_chunks]

    print(
        f"[{split_name}] Building {len(chunks_tnow)} chunk(s) across {sum(len(c) for c in chunks_tnow):,} snapshots...",
        flush=True,
    )

    chunk_metas: list[dict[str, Any]] = []
    tot_nodes = 0
    tot_edges = {et: 0 for et in EDGE_TYPES}
    tot_pairs = 0
    n_snaps_tot = 0

    for c_idx, tn_list in enumerate(chunks_tnow):
        tc = time.time()
        tn_min, tn_max = tn_list[0], tn_list[-1]
        n_snaps = len(tn_list)
        n_snaps_tot += n_snaps

        con.execute("CREATE OR REPLACE TEMP TABLE _chunk_snaps (snap_idx INTEGER, t_now_utc TIMESTAMP)")
        con.executemany("INSERT INTO _chunk_snaps VALUES (?, ?)", [(i, tn) for i, tn in enumerate(tn_list)])

        # Step A: Read matching rows from snapshot Parquet (Parquet row-group pruning on t_now_utc)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _chunk_s AS
            SELECT
                cs.snap_idx,
                CAST(s.file_row_number AS BIGINT) AS row_idx,
                s.t_now_utc,
                s.id,
                s.ride_instance_id,
                s.stop_seq,
                COALESCE(s.station_key, '') AS station_key,
                s.train_cat,
                s.t_sched_arr_utc,
                s.t_sched_dep_utc,
                s.y_delay_min,
                s.y_canceled
            FROM read_parquet('{snap_path}', file_row_number=true) s
            JOIN _chunk_snaps cs ON s.t_now_utc = cs.t_now_utc
            WHERE s.t_now_utc BETWEEN TIMESTAMP '{tn_min}' AND TIMESTAMP '{tn_max}'
            """
        )
        min_rn, max_rn = con.execute("SELECT MIN(row_idx), MAX(row_idx) FROM _chunk_s").fetchone()

        # Step B: Join only matching row_idx range from features_v2 Parquet + compact ride_adj
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _chunk_nodes AS
            SELECT
                s.snap_idx,
                CAST(ROW_NUMBER() OVER (PARTITION BY s.snap_idx ORDER BY s.row_idx) - 1 AS INTEGER) AS local_idx,
                CAST(s.row_idx AS INTEGER) AS row_idx,
                s.t_now_utc,
                s.id,
                s.ride_instance_id,
                s.stop_seq,
                s.station_key,
                radj.prev_station_key,
                s.train_cat,
                s.t_sched_arr_utc,
                s.t_sched_dep_utc,
                f.d_obs_upstream,
                f.has_obs_upstream,
                f.hub_late_rate_at_tnow,
                f.seg_tracks,
                f.seg_sched_reserve_min,
                f.seg_has_nonstop_overtaking,
                f.seg_single_track,
                f.hub_in_deg,
                s.y_delay_min,
                s.y_canceled
            FROM _chunk_s s
            JOIN (
                SELECT
                    file_row_number,
                    d_obs_upstream,
                    has_obs_upstream,
                    hub_late_rate_at_tnow,
                    seg_tracks,
                    seg_sched_reserve_min,
                    seg_has_nonstop_overtaking,
                    seg_single_track,
                    hub_in_deg
                FROM read_parquet('{feat_path}', file_row_number=true)
                WHERE file_row_number BETWEEN {int(min_rn)} AND {int(max_rn)}
            ) f ON s.row_idx = f.file_row_number
            LEFT JOIN '{ride_adj_path}' radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
            ORDER BY s.snap_idx, local_idx
            """
        )
        con.execute("DROP TABLE _chunk_s")

        nodes_df = con.execute(
            "SELECT snap_idx, row_idx FROM _chunk_nodes ORDER BY snap_idx, local_idx"
        ).df()
        n_nodes = len(nodes_df)
        node_counts = np.bincount(nodes_df["snap_idx"].to_numpy(dtype=np.int64), minlength=n_snaps)
        node_ptr = np.zeros(n_snaps + 1, dtype=np.int64)
        np.cumsum(node_counts, out=node_ptr[1:])

        snap_tnow_us = np.array(
            [
                int(round((tn.replace(tzinfo=timezone.utc) if tn.tzinfo is None else tn).timestamp() * 1_000_000))
                for tn in tn_list
            ],
            dtype=np.int64,
        )

        packed = _pack_chunk_edges_and_pairs(
            con,
            "_chunk_nodes",
            umlauf_path=umlauf_path,
            include_pairs=include_pairs,
            n_snaps=n_snaps,
        )

        chunk_payload: dict[str, Any] = {
            "split": split_name,
            "chunk_idx": c_idx,
            "n_snaps": n_snaps,
            "n_nodes": n_nodes,
            "node_ptr": torch.from_numpy(node_ptr),
            "row_idx": torch.from_numpy(np.array(nodes_df["row_idx"].to_numpy(dtype=np.int32), dtype=np.int32, copy=True)),
            "snap_t_now_us": torch.from_numpy(snap_tnow_us),
            "edge_index": packed["edge_index"],
            "edge_attr": packed["edge_attr"],
            "edge_ptr": packed["edge_ptr"],
        }
        if include_pairs:
            chunk_payload["pair_index"] = packed["pair_index"]
            chunk_payload["pair_type"] = packed["pair_type"]
            chunk_payload["pair_margin"] = packed["pair_margin"]
            chunk_payload["pair_actual_margin"] = packed["pair_actual_margin"]
            chunk_payload["pair_ptr"] = packed["pair_ptr"]

        chunk_file = split_dir / f"chunk_{c_idx:03d}.pt"
        torch.save(chunk_payload, chunk_file)

        edge_cnts = {et: int(packed["edge_index"][et].shape[1]) for et in EDGE_TYPES}
        n_p = int(packed["pair_index"].shape[1]) if include_pairs else 0
        sz_mb = chunk_file.stat().st_size / (1024 * 1024)
        tot_nodes += n_nodes
        for et in EDGE_TYPES:
            tot_edges[et] += edge_cnts[et]
        tot_pairs += n_p

        chunk_metas.append(
            {
                "file": str(chunk_file.relative_to(out_dir)),
                "n_snaps": n_snaps,
                "n_nodes": n_nodes,
                "edge_counts": edge_cnts,
                "n_pairs": n_p,
                "size_mb": round(sz_mb, 2),
                "min_t_now": str(tn_min),
                "max_t_now": str(tn_max),
            }
        )

        con.execute("DROP TABLE _chunk_snaps")
        con.execute("DROP TABLE _chunk_nodes")
        del nodes_df, packed, chunk_payload
        if (c_idx + 1) % 10 == 0 or c_idx + 1 == len(chunks_tnow):
            gc.collect()
            print(
                f"[{split_name}] Chunk {c_idx + 1}/{len(chunks_tnow)}: {n_snaps} snaps, {n_nodes:,} nodes, "
                f"edges={sum(edge_cnts.values()):,}, pairs={n_p:,}, {sz_mb:.1f} MiB ({time.time() - tc:.2f}s, "
                f"rss={_peak_rss_gib():.2f} GiB)",
                flush=True,
            )

    gc.collect()
    print(
        f"[{split_name}] Done in {time.time() - t0:.2f}s | nodes={tot_nodes:,}, snaps={n_snaps_tot:,}, "
        f"edges={tot_edges}, pairs={tot_pairs:,}",
        flush=True,
    )
    return {
        "n_nodes": tot_nodes,
        "n_snapshots": n_snaps_tot,
        "n_chunks": len(chunk_metas),
        "edge_counts": tot_edges,
        "n_pairs": tot_pairs,
        "total_size_mb": round(sum(m["size_mb"] for m in chunk_metas), 2),
        "chunks": chunk_metas,
    }


def build_transfers_cache_v2(
    con: duckdb.DuckDBPyConnection,
    ride_adj_path: Path,
    umlauf_path: Path,
    out_dir: Path,
    target_nodes_per_chunk: int = 240_000,
    max_chunks: int | None = None,
) -> dict[str, Any]:
    """Build chunked graph cache for transfers_test with exact mapping to (row_idx, side) and 305,341 pairs."""
    t0 = time.time()
    split_name = "transfers_test"
    tr_snap = SNAPSHOT_V2_FILES[split_name]
    tr_feat = FEATURE_V2_FILES[split_name]
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tr_nodes_all AS
        WITH raw_legs AS (
            SELECT
                CAST(s.file_row_number AS INTEGER) AS tr_row_idx,
                CAST(0 AS TINYINT) AS feat_side,
                s.t_now_utc,
                s.id_A AS id,
                s.ride_instance_id_A AS ride_instance_id,
                s.seq_A AS stop_seq,
                COALESCE(s.hub_station_key, '') AS station_key,
                s.train_cat_A AS train_cat,
                s.t_sched_arr_A_utc AS t_sched_arr_utc,
                CAST(NULL AS TIMESTAMP) AS t_sched_dep_utc,
                f.d_obs_upstream_A AS d_obs_upstream,
                f.has_obs_upstream_A AS has_obs_upstream,
                f.hub_late_rate_at_tnow_A AS hub_late_rate_at_tnow,
                f.seg_tracks_A AS seg_tracks,
                f.seg_sched_reserve_min_A AS seg_sched_reserve_min,
                f.seg_has_nonstop_overtaking_A AS seg_has_nonstop_overtaking,
                f.seg_single_track_A AS seg_single_track,
                f.hub_in_deg_A AS hub_in_deg,
                s.y_arr_delay_A AS y_delay_min,
                s.y_canceled_A AS y_canceled
            FROM read_parquet('{tr_snap}', file_row_number=true) s
            JOIN read_parquet('{tr_feat}', file_row_number=true) f ON s.file_row_number = f.file_row_number
            UNION ALL
            SELECT
                CAST(s.file_row_number AS INTEGER) AS tr_row_idx,
                CAST(1 AS TINYINT) AS feat_side,
                s.t_now_utc,
                s.id_B AS id,
                s.ride_instance_id_B AS ride_instance_id,
                s.seq_B AS stop_seq,
                COALESCE(s.hub_station_key, '') AS station_key,
                s.train_cat_B AS train_cat,
                s.t_sched_dep_B_utc AS t_sched_arr_utc,
                s.t_sched_dep_B_utc AS t_sched_dep_utc,
                f.d_obs_upstream_B AS d_obs_upstream,
                f.has_obs_upstream_B AS has_obs_upstream,
                f.hub_late_rate_at_tnow_B AS hub_late_rate_at_tnow,
                f.seg_tracks_B AS seg_tracks,
                f.seg_sched_reserve_min_B AS seg_sched_reserve_min,
                f.seg_has_nonstop_overtaking_B AS seg_has_nonstop_overtaking,
                f.seg_single_track_B AS seg_single_track,
                f.hub_in_deg_B AS hub_in_deg,
                s.y_dep_delay_B AS y_delay_min,
                s.y_canceled_B AS y_canceled
            FROM read_parquet('{tr_snap}', file_row_number=true) s
            JOIN read_parquet('{tr_feat}', file_row_number=true) f ON s.file_row_number = f.file_row_number
        ),
        dedup AS (
            SELECT
                id, t_now_utc, feat_side,
                ARG_MIN(tr_row_idx, tr_row_idx) AS row_idx,
                ANY_VALUE(ride_instance_id) AS ride_instance_id,
                ANY_VALUE(stop_seq) AS stop_seq,
                ANY_VALUE(station_key) AS station_key,
                ANY_VALUE(train_cat) AS train_cat,
                ANY_VALUE(t_sched_arr_utc) AS t_sched_arr_utc,
                ANY_VALUE(t_sched_dep_utc) AS t_sched_dep_utc,
                ANY_VALUE(d_obs_upstream) AS d_obs_upstream,
                ANY_VALUE(has_obs_upstream) AS has_obs_upstream,
                ANY_VALUE(hub_late_rate_at_tnow) AS hub_late_rate_at_tnow,
                ANY_VALUE(seg_tracks) AS seg_tracks,
                ANY_VALUE(seg_sched_reserve_min) AS seg_sched_reserve_min,
                ANY_VALUE(seg_has_nonstop_overtaking) AS seg_has_nonstop_overtaking,
                ANY_VALUE(seg_single_track) AS seg_single_track,
                ANY_VALUE(hub_in_deg) AS hub_in_deg,
                ANY_VALUE(y_delay_min) AS y_delay_min,
                ANY_VALUE(y_canceled) AS y_canceled
            FROM raw_legs
            GROUP BY 1, 2, 3
        )
        SELECT d.*, radj.prev_station_key
        FROM dedup d
        LEFT JOIN '{ride_adj_path}' radj ON d.ride_instance_id = radj.rid AND d.stop_seq = radj.seq
        """
    )

    tnow_rows = con.execute("SELECT t_now_utc, COUNT(*) AS cnt FROM _tr_nodes_all GROUP BY 1 ORDER BY 1").fetchall()
    chunks_tnow: list[list[Any]] = []
    cur_list: list[Any] = []
    cur_cnt = 0
    for tn, cnt in tnow_rows:
        if cur_list and cur_cnt + int(cnt) > target_nodes_per_chunk:
            chunks_tnow.append(cur_list)
            cur_list = []
            cur_cnt = 0
        cur_list.append(tn)
        cur_cnt += int(cnt)
    if cur_list:
        chunks_tnow.append(cur_list)

    if max_chunks is not None:
        chunks_tnow = chunks_tnow[:max_chunks]

    print(f"[transfers_test] Building {len(chunks_tnow)} chunk(s) across {sum(len(c) for c in chunks_tnow):,} cutoffs...", flush=True)

    chunk_metas: list[dict[str, Any]] = []
    tot_nodes = 0
    tot_edges = {et: 0 for et in EDGE_TYPES}
    tot_pairs = 0
    n_snaps_tot = 0

    for c_idx, tn_list in enumerate(chunks_tnow):
        tc = time.time()
        n_snaps = len(tn_list)
        n_snaps_tot += n_snaps
        con.execute("CREATE OR REPLACE TEMP TABLE _chunk_snaps (snap_idx INTEGER, t_now_utc TIMESTAMP)")
        con.executemany("INSERT INTO _chunk_snaps VALUES (?, ?)", [(i, tn) for i, tn in enumerate(tn_list)])

        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _chunk_nodes AS
            SELECT
                cs.snap_idx,
                CAST(ROW_NUMBER() OVER (PARTITION BY cs.snap_idx ORDER BY n.row_idx, n.feat_side, n.id) - 1 AS INTEGER) AS local_idx,
                n.*
            FROM _tr_nodes_all n
            JOIN _chunk_snaps cs ON n.t_now_utc = cs.t_now_utc
            ORDER BY cs.snap_idx, local_idx
            """
        )

        nodes_df = con.execute(
            "SELECT snap_idx, row_idx, feat_side FROM _chunk_nodes ORDER BY snap_idx, local_idx"
        ).df()
        n_nodes = len(nodes_df)
        node_counts = np.bincount(nodes_df["snap_idx"].to_numpy(dtype=np.int64), minlength=n_snaps)
        node_ptr = np.zeros(n_snaps + 1, dtype=np.int64)
        np.cumsum(node_counts, out=node_ptr[1:])
        snap_tnow_us = np.array(
            [
                int(round((tn.replace(tzinfo=timezone.utc) if tn.tzinfo is None else tn).timestamp() * 1_000_000))
                for tn in tn_list
            ],
            dtype=np.int64,
        )

        packed = _pack_chunk_edges_and_pairs(
            con,
            "_chunk_nodes",
            umlauf_path=umlauf_path,
            include_pairs=False,
            n_snaps=n_snaps,
        )

        tr_pairs_df = con.execute(
            f"""
            SELECT
                cs.snap_idx,
                na.local_idx AS src,
                nb.local_idx AS dst,
                CAST(s.file_row_number AS INTEGER) AS tr_row_idx,
                CAST(COALESCE(s.sched_buffer_min, {float(PAIR_MARGIN_NAN_FILL)}) - COALESCE(s.min_transfer_min, {float(DEFAULT_MIN_TRANSFER_MIN)}) AS FLOAT) AS sched_margin,
                CAST(COALESCE(s.actual_transfer_margin_min, {float(PAIR_ACTUAL_MARGIN_NAN_FILL)}) AS FLOAT) AS actual_margin,
                CAST(s.caught AS TINYINT) AS caught
            FROM read_parquet('{tr_snap}', file_row_number=true) s
            JOIN _chunk_snaps cs ON s.t_now_utc = cs.t_now_utc
            JOIN _chunk_nodes na ON na.snap_idx = cs.snap_idx AND na.id = s.id_A AND na.feat_side = 0
            JOIN _chunk_nodes nb ON nb.snap_idx = cs.snap_idx AND nb.id = s.id_B AND nb.feat_side = 1
            ORDER BY cs.snap_idx, tr_row_idx
            """
        ).df()

        p_snaps = tr_pairs_df["snap_idx"].to_numpy(dtype=np.int64)
        p_counts = np.bincount(p_snaps, minlength=n_snaps)
        p_ptr = np.zeros(n_snaps + 1, dtype=np.int64)
        np.cumsum(p_counts, out=p_ptr[1:])
        pair_index = torch.from_numpy(
            np.array(
                np.stack([tr_pairs_df["src"].to_numpy(dtype=np.int32), tr_pairs_df["dst"].to_numpy(dtype=np.int32)], axis=0),
                dtype=np.int32,
                copy=True,
            )
        )
        pair_row_idx = torch.from_numpy(np.array(tr_pairs_df["tr_row_idx"].to_numpy(dtype=np.int32), dtype=np.int32, copy=True))
        # pair_margin is strictly scheduled (sched_buffer_min - min_transfer_min); realized margin lives in pair_actual_margin (label/audit only).
        pair_margin = torch.from_numpy(
            np.array(
                np.nan_to_num(tr_pairs_df["sched_margin"].to_numpy(dtype=np.float32), nan=PAIR_MARGIN_NAN_FILL),
                dtype=np.float16,
                copy=True,
            )
        )
        pair_actual_margin = torch.from_numpy(
            np.array(
                np.nan_to_num(tr_pairs_df["actual_margin"].to_numpy(dtype=np.float32), nan=PAIR_ACTUAL_MARGIN_NAN_FILL),
                dtype=np.float16,
                copy=True,
            )
        )
        pair_caught = torch.from_numpy(np.array(tr_pairs_df["caught"].to_numpy(dtype=np.int8), dtype=np.int8, copy=True))

        chunk_file = split_dir / f"chunk_{c_idx:03d}.pt"
        chunk_payload = {
            "split": split_name,
            "chunk_idx": c_idx,
            "n_snaps": n_snaps,
            "n_nodes": n_nodes,
            "node_ptr": torch.from_numpy(node_ptr),
            "row_idx": torch.from_numpy(np.array(nodes_df["row_idx"].to_numpy(dtype=np.int32), dtype=np.int32, copy=True)),
            "feat_side": torch.from_numpy(np.array(nodes_df["feat_side"].to_numpy(dtype=np.int8), dtype=np.int8, copy=True)),
            "snap_t_now_us": torch.from_numpy(snap_tnow_us),
            "edge_index": packed["edge_index"],
            "edge_attr": packed["edge_attr"],
            "edge_ptr": packed["edge_ptr"],
            "pair_index": pair_index,
            "pair_row_idx": pair_row_idx,
            "pair_margin": pair_margin,
            "pair_actual_margin": pair_actual_margin,
            "pair_caught": pair_caught,
            "pair_ptr": torch.from_numpy(p_ptr),
        }
        torch.save(chunk_payload, chunk_file)

        edge_cnts = {et: int(packed["edge_index"][et].shape[1]) for et in EDGE_TYPES}
        n_p = int(pair_index.shape[1])
        sz_mb = chunk_file.stat().st_size / (1024 * 1024)
        tot_nodes += n_nodes
        for et in EDGE_TYPES:
            tot_edges[et] += edge_cnts[et]
        tot_pairs += n_p
        chunk_metas.append(
            {
                "file": str(chunk_file.relative_to(out_dir)),
                "n_snaps": n_snaps,
                "n_nodes": n_nodes,
                "edge_counts": edge_cnts,
                "n_pairs": n_p,
                "size_mb": round(sz_mb, 2),
                "min_t_now": str(tn_list[0]),
                "max_t_now": str(tn_list[-1]),
            }
        )

        con.execute("DROP TABLE _chunk_snaps")
        con.execute("DROP TABLE _chunk_nodes")
        del nodes_df, tr_pairs_df, packed, chunk_payload
        print(
            f"[transfers_test] Chunk {c_idx + 1}/{len(chunks_tnow)}: {n_snaps} snaps, {n_nodes:,} nodes, "
            f"edges={sum(edge_cnts.values()):,}, tr_pairs={n_p:,}, {sz_mb:.1f} MiB ({time.time() - tc:.2f}s)",
            flush=True,
        )

    con.execute("DROP TABLE _tr_nodes_all")
    gc.collect()
    print(
        f"[transfers_test] Done in {time.time() - t0:.2f}s | nodes={tot_nodes:,}, pairs={tot_pairs:,}",
        flush=True,
    )
    return {
        "n_nodes": tot_nodes,
        "n_snapshots": n_snaps_tot,
        "n_chunks": len(chunk_metas),
        "edge_counts": tot_edges,
        "n_pairs": tot_pairs,
        "total_size_mb": round(sum(m["size_mb"] for m in chunk_metas), 2),
        "chunks": chunk_metas,
    }


def build_sample_routes_cache_v2(
    con: duckdb.DuckDBPyConnection,
    ride_adj_path: Path,
    umlauf_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Build graph cache for sample_routes_test (600 leg rows = 1,116 unique nodes across 333 cutoffs)."""
    t0 = time.time()
    split_name = "sample_routes_test"
    sr_snap = SNAPSHOT_V2_FILES[split_name]
    sr_feat = FEATURE_V2_FILES[split_name]
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _sr_nodes_all AS
        WITH raw_legs AS (
            SELECT
                CAST(s.file_row_number AS INTEGER) AS sr_row_idx,
                CAST(0 AS TINYINT) AS feat_side,
                s.query_t_now_utc AS t_now_utc,
                s.arr_id AS id,
                s.ride_instance_id,
                s.arr_seq AS stop_seq,
                COALESCE(s.to_station_key, '') AS station_key,
                s.train_cat,
                s.t_sched_arr_utc,
                s.t_sched_arr_utc AS t_sched_dep_utc,
                f.d_obs_upstream_arr AS d_obs_upstream,
                f.has_obs_upstream_arr AS has_obs_upstream,
                f.hub_late_rate_at_tnow_arr AS hub_late_rate_at_tnow,
                f.seg_tracks_arr AS seg_tracks,
                f.seg_sched_reserve_min_arr AS seg_sched_reserve_min,
                f.seg_has_nonstop_overtaking_arr AS seg_has_nonstop_overtaking,
                f.seg_single_track_arr AS seg_single_track,
                f.hub_in_deg_arr AS hub_in_deg,
                s.y_arr_delay_min AS y_delay_min,
                s.y_arr_canceled AS y_canceled
            FROM read_parquet('{sr_snap}', file_row_number=true) s
            JOIN read_parquet('{sr_feat}', file_row_number=true) f ON s.file_row_number = f.file_row_number
            UNION ALL
            SELECT
                CAST(s.file_row_number AS INTEGER) AS sr_row_idx,
                CAST(1 AS TINYINT) AS feat_side,
                s.query_t_now_utc AS t_now_utc,
                s.dep_id AS id,
                s.ride_instance_id,
                s.dep_seq AS stop_seq,
                COALESCE(s.from_station_key, '') AS station_key,
                s.train_cat,
                s.t_sched_dep_utc AS t_sched_arr_utc,
                s.t_sched_dep_utc,
                f.d_obs_upstream_dep AS d_obs_upstream,
                f.has_obs_upstream_dep AS has_obs_upstream,
                f.hub_late_rate_at_tnow_dep AS hub_late_rate_at_tnow,
                f.seg_tracks_dep AS seg_tracks,
                f.seg_sched_reserve_min_dep AS seg_sched_reserve_min,
                f.seg_has_nonstop_overtaking_dep AS seg_has_nonstop_overtaking,
                f.seg_single_track_dep AS seg_single_track,
                f.hub_in_deg_dep AS hub_in_deg,
                CAST(0.0 AS FLOAT) AS y_delay_min,
                s.y_dep_canceled AS y_canceled
            FROM read_parquet('{sr_snap}', file_row_number=true) s
            JOIN read_parquet('{sr_feat}', file_row_number=true) f ON s.file_row_number = f.file_row_number
        ),
        dedup AS (
            SELECT
                id, t_now_utc, feat_side,
                ARG_MIN(sr_row_idx, sr_row_idx) AS row_idx,
                ANY_VALUE(ride_instance_id) AS ride_instance_id,
                ANY_VALUE(stop_seq) AS stop_seq,
                ANY_VALUE(station_key) AS station_key,
                ANY_VALUE(train_cat) AS train_cat,
                ANY_VALUE(t_sched_arr_utc) AS t_sched_arr_utc,
                ANY_VALUE(t_sched_dep_utc) AS t_sched_dep_utc,
                ANY_VALUE(d_obs_upstream) AS d_obs_upstream,
                ANY_VALUE(has_obs_upstream) AS has_obs_upstream,
                ANY_VALUE(hub_late_rate_at_tnow) AS hub_late_rate_at_tnow,
                ANY_VALUE(seg_tracks) AS seg_tracks,
                ANY_VALUE(seg_sched_reserve_min) AS seg_sched_reserve_min,
                ANY_VALUE(seg_has_nonstop_overtaking) AS seg_has_nonstop_overtaking,
                ANY_VALUE(seg_single_track) AS seg_single_track,
                ANY_VALUE(hub_in_deg) AS hub_in_deg,
                ANY_VALUE(y_delay_min) AS y_delay_min,
                ANY_VALUE(y_canceled) AS y_canceled
            FROM raw_legs
            GROUP BY 1, 2, 3
        )
        SELECT d.*, radj.prev_station_key
        FROM dedup d
        LEFT JOIN '{ride_adj_path}' radj ON d.ride_instance_id = radj.rid AND d.stop_seq = radj.seq
        """
    )

    tnow_rows = con.execute("SELECT t_now_utc, COUNT(*) AS cnt FROM _sr_nodes_all GROUP BY 1 ORDER BY 1").fetchall()
    tn_list = [r[0] for r in tnow_rows]
    n_snaps = len(tn_list)

    con.execute("CREATE OR REPLACE TEMP TABLE _chunk_snaps (snap_idx INTEGER, t_now_utc TIMESTAMP)")
    con.executemany("INSERT INTO _chunk_snaps VALUES (?, ?)", [(i, tn) for i, tn in enumerate(tn_list)])

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _chunk_nodes AS
        SELECT
            cs.snap_idx,
            CAST(ROW_NUMBER() OVER (PARTITION BY cs.snap_idx ORDER BY n.row_idx, n.feat_side, n.id) - 1 AS INTEGER) AS local_idx,
            n.*
        FROM _sr_nodes_all n
        JOIN _chunk_snaps cs ON n.t_now_utc = cs.t_now_utc
        ORDER BY cs.snap_idx, local_idx
        """
    )

    nodes_df = con.execute(
        "SELECT snap_idx, row_idx, feat_side FROM _chunk_nodes ORDER BY snap_idx, local_idx"
    ).df()
    n_nodes = len(nodes_df)
    node_counts = np.bincount(nodes_df["snap_idx"].to_numpy(dtype=np.int64), minlength=n_snaps)
    node_ptr = np.zeros(n_snaps + 1, dtype=np.int64)
    np.cumsum(node_counts, out=node_ptr[1:])
    snap_tnow_us = np.array(
        [
            int(round((tn.replace(tzinfo=timezone.utc) if tn.tzinfo is None else tn).timestamp() * 1_000_000))
            for tn in tn_list
        ],
        dtype=np.int64,
    )

    packed = _pack_chunk_edges_and_pairs(
        con,
        "_chunk_nodes",
        umlauf_path=umlauf_path,
        include_pairs=False,
        n_snaps=n_snaps,
    )

    sr_map_df = con.execute(
        f"""
        SELECT
            CAST(s.file_row_number AS INTEGER) AS sr_row_idx,
            cs.snap_idx,
            na.local_idx AS arr_local,
            nb.local_idx AS dep_local
        FROM read_parquet('{sr_snap}', file_row_number=true) s
        JOIN _chunk_snaps cs ON s.query_t_now_utc = cs.t_now_utc
        JOIN _chunk_nodes na ON na.snap_idx = cs.snap_idx AND na.id = s.arr_id AND na.feat_side = 0
        JOIN _chunk_nodes nb ON nb.snap_idx = cs.snap_idx AND nb.id = s.dep_id AND nb.feat_side = 1
        ORDER BY sr_row_idx
        """
    ).df()
    assert np.array_equal(sr_map_df["sr_row_idx"].to_numpy(dtype=np.int64), np.arange(len(sr_map_df))), (
        "sample_routes_test mapping row_idx mismatch"
    )
    arr_global = node_ptr[sr_map_df["snap_idx"].to_numpy(dtype=np.int64)] + sr_map_df["arr_local"].to_numpy(dtype=np.int64)
    dep_global = node_ptr[sr_map_df["snap_idx"].to_numpy(dtype=np.int64)] + sr_map_df["dep_local"].to_numpy(dtype=np.int64)

    tr_df = con.execute(
        f"""
        SELECT
            CAST(s1.file_row_number AS INTEGER) AS leg_a_row,
            CAST(s2.file_row_number AS INTEGER) AS leg_b_row
        FROM read_parquet('{sr_snap}', file_row_number=true) s1
        JOIN read_parquet('{sr_snap}', file_row_number=true) s2
          ON s1.itinerary_id = s2.itinerary_id AND s1.leg_idx + 1 = s2.leg_idx
        ORDER BY s1.file_row_number
        """
    ).df()
    tr_src_global = arr_global[tr_df["leg_a_row"].to_numpy(dtype=np.int64)]
    tr_dst_global = dep_global[tr_df["leg_b_row"].to_numpy(dtype=np.int64)]

    chunk_file = split_dir / "chunk_000.pt"
    chunk_payload = {
        "split": split_name,
        "chunk_idx": 0,
        "n_snaps": n_snaps,
        "n_nodes": n_nodes,
        "node_ptr": torch.from_numpy(node_ptr),
        "row_idx": torch.from_numpy(np.array(nodes_df["row_idx"].to_numpy(dtype=np.int32), dtype=np.int32, copy=True)),
        "feat_side": torch.from_numpy(np.array(nodes_df["feat_side"].to_numpy(dtype=np.int8), dtype=np.int8, copy=True)),
        "snap_t_now_us": torch.from_numpy(snap_tnow_us),
        "edge_index": packed["edge_index"],
        "edge_attr": packed["edge_attr"],
        "edge_ptr": packed["edge_ptr"],
        "sr_arr_global_idx": torch.from_numpy(arr_global.astype(np.int32)),
        "sr_dep_global_idx": torch.from_numpy(dep_global.astype(np.int32)),
        "sr_transfer_pair_global": torch.from_numpy(np.stack([tr_src_global, tr_dst_global], axis=0).astype(np.int32)),
    }
    torch.save(chunk_payload, chunk_file)

    edge_cnts = {et: int(packed["edge_index"][et].shape[1]) for et in EDGE_TYPES}
    sz_mb = chunk_file.stat().st_size / (1024 * 1024)
    con.execute("DROP TABLE _chunk_snaps")
    con.execute("DROP TABLE _chunk_nodes")
    con.execute("DROP TABLE _sr_nodes_all")
    gc.collect()

    print(
        f"[sample_routes_test] Done in {time.time() - t0:.2f}s | snaps={n_snaps}, nodes={n_nodes:,}, "
        f"edges={edge_cnts}, sz={sz_mb:.2f} MiB",
        flush=True,
    )
    return {
        "n_nodes": n_nodes,
        "n_snapshots": n_snaps,
        "n_chunks": 1,
        "edge_counts": edge_cnts,
        "n_pairs": int(len(tr_df)),
        "total_size_mb": round(sz_mb, 2),
        "chunks": [
            {
                "file": str(chunk_file.relative_to(out_dir)),
                "n_snaps": n_snaps,
                "n_nodes": n_nodes,
                "edge_counts": edge_cnts,
                "n_pairs": int(len(tr_df)),
                "size_mb": round(sz_mb, 2),
                "min_t_now": str(tn_list[0]),
                "max_t_now": str(tn_list[-1]),
            }
        ],
    }


# ---------------------------------------------------------------------------
# Stage 5: Comprehensive Zero-Leakage, NaN/Inf, Parity & Prior CRPS Audit
# ---------------------------------------------------------------------------


def _eval_saved_prior_crps(prior_delay_path: Path, snap_path: Path) -> float:
    snap_tbl = pq.read_table(snap_path, columns=["y_delay_min", "y_canceled"])
    y_d = snap_tbl["y_delay_min"].to_numpy(zero_copy_only=False)
    y_c = snap_tbl["y_canceled"].to_numpy(zero_copy_only=False)
    nc = y_c == 0
    y_nc = y_d[nc].astype(np.float64)
    del snap_tbl, y_d, y_c

    logits_mm = np.load(prior_delay_path, mmap_mode="r")
    nc_idx = np.where(nc)[0]
    n_nc = len(nc_idx)
    c = BIN_CENTERS.astype(np.float64)
    diff_mat = np.abs(c[:, None] - c[None, :])
    crps_sum = 0.0
    for s in range(0, n_nc, 250_000):
        e = min(n_nc, s + 250_000)
        blk = logits_mm[nc_idx[s:e]].astype(np.float64)
        blk -= np.max(blk, axis=1, keepdims=True)
        ex = np.exp(blk)
        p = ex / np.sum(ex, axis=1, keepdims=True)
        yv = y_nc[s:e]
        spread = 0.5 * np.sum((p @ diff_mat) * p, axis=1)
        term1 = np.sum(p * np.abs(c[None, :] - yv[:, None]), axis=1)
        crps_sum += float(np.sum(term1 - spread))
    del logits_mm
    return crps_sum / max(1, n_nc)


def verify_cache_zero_leakage_v2(
    cache_dir: Path,
    manifest_meta: dict[str, Any],
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Verify zero cross-t_now leaks, 0 OOB indices, 0 NaN/Inf in nodes/edges/priors, 1:1 EvalDatasets parity, and 50/50 prior CRPS."""
    t0 = time.time()
    print("\n[verify] Running zero-leakage, t_now isolation, NaN/Inf, EvalDatasets parity & prior CRPS audit...", flush=True)

    # 1. Verify scaler_stats.pt
    scaler = torch.load(cache_dir / "scaler_stats.pt", map_location="cpu", weights_only=True)
    assert len(scaler["all_cols"]) >= 139, f"Expected >= 139 active cols, got {len(scaler['all_cols'])}"
    _schema_ver = str(manifest_meta.get("schema_version", "2.0"))
    if _schema_major(_schema_ver) < 4:
        assert "wx_temp_c" not in scaler["all_cols"], "wx_temp_c must be dropped!"
    assert len(scaler["num_cols"]) == len(scaler["all_cols"]) - 3
    assert len(scaler["cat_cols"]) == 3
    assert len(scaler["nullable_cols"]) >= 27
    assert len(scaler["prior_extra_cols"]) == len(PRIOR_EXTRA_COLS)
    assert str(scaler["stats_source"]).startswith("train_only_features_train")
    for k in ("impute_vals", "mean", "std", "prior_extra_mean", "prior_extra_std"):
        assert torch.isfinite(scaler[k]).all(), f"Non-finite entry in scaler_stats[{k}]"
    assert (scaler["std"] >= 1e-4).all()
    assert (scaler["prior_extra_std"] >= 1e-4).all()

    # 2. Verify 0 NaN/Inf in node features across ALL features_v2/ splits when imputed+standardized with scaler_stats
    num_cols: list[str] = list(scaler["num_cols"])
    cat_cols: list[str] = list(scaler["cat_cols"])
    nullable_set = set(scaler["nullable_cols"])
    imp_np = scaler["impute_vals"].numpy()
    mean_np = scaler["mean"].numpy()
    std_np = scaler["std"].numpy()

    node_feat_checks: dict[str, int] = {}
    splits_to_check_feats = (
        ("val", "test", "knockon_slice_test", "transfers_test", "sample_routes_test")
        if is_smoke
        else ("train", "val", "test", "knockon_slice_test", "transfers_test", "sample_routes_test")
    )
    for sp in splits_to_check_feats:
        fpath = FEATURE_V2_FILES[sp]
        suffixes = ("_A", "_B") if sp == "transfers_test" else (("_arr", "_dep") if sp == "sample_routes_test" else ("",))
        n_rows_sp = pq.ParquetFile(fpath).metadata.num_rows
        for sf in suffixes:
            for j, c in enumerate(num_cols):
                fc = f"{c}{sf}"
                arr = pq.read_table(fpath, columns=[fc])[fc].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                assert not np.any(np.isinf(arr)), f"{sp}.{fc}: +/-Inf detected!"
                bad = np.isnan(arr)
                if np.any(bad):
                    assert c in nullable_set, f"{sp}.{fc}: unexpected NaNs in non-nullable col"
                    arr = arr.copy()
                    arr[bad] = imp_np[j]
                scaled = (arr - mean_np[j]) / std_np[j]
                assert np.all(np.isfinite(scaled)), f"{sp}.{fc}: non-finite after Train-only scaling"
            for c in cat_cols:
                fc = f"{c}{sf}"
                arr = pq.read_table(fpath, columns=[fc])[fc].to_numpy(zero_copy_only=False)
                assert np.all(np.isfinite(arr)), f"{sp}.{fc}: non-finite categorical"
        node_feat_checks[sp] = int(n_rows_sp)
    print(f"[verify] Node feature finiteness (0 NaN/Inf after Train-only scaling) PASSED: {node_feat_checks}", flush=True)

    # 3. Verify precomputed 50/50 priors (0 NaN/Inf + exact shapes)
    priors_meta = manifest_meta["priors"]["files"]
    for prefix, split_key in PRIOR_SPECS:
        pm = priors_meta[prefix]
        n_expected = pm["n_rows"]
        d_mm = np.load(cache_dir / pm["delay_file"], mmap_mode="r")
        c_mm = np.load(cache_dir / pm["cancel_file"], mmap_mode="r")
        e_mm = np.load(cache_dir / pm["extra_file"], mmap_mode="r")
        assert d_mm.shape == (n_expected, NUM_BINS), f"{prefix} delay shape {d_mm.shape}"
        assert c_mm.shape == (n_expected,), f"{prefix} cancel shape {c_mm.shape}"
        assert e_mm.shape == (n_expected, len(PRIOR_EXTRA_COLS)), f"{prefix} extra shape {e_mm.shape}"
        for s in range(0, n_expected, 250_000):
            e = min(n_expected, s + 250_000)
            assert np.all(np.isfinite(d_mm[s:e])), f"{prefix} delay NaN/Inf"
            assert np.all(np.isfinite(c_mm[s:e])), f"{prefix} cancel NaN/Inf"
            assert np.all(np.isfinite(e_mm[s:e])), f"{prefix} extra NaN/Inf"
        del d_mm, c_mm, e_mm

    # 4. Verify 50/50 prior CRPS on Val, Test, and (if full) Train OOF
    val_prior_crps = _eval_saved_prior_crps(
        cache_dir / priors_meta["val"]["delay_file"], SNAPSHOT_V2_FILES["val"]
    )
    test_prior_crps = _eval_saved_prior_crps(
        cache_dir / priors_meta["test"]["delay_file"], SNAPSHOT_V2_FILES["test"]
    )
    ko_prior_crps = _eval_saved_prior_crps(
        cache_dir / priors_meta["knockon_slice_test"]["delay_file"], SNAPSHOT_V2_FILES["knockon_slice_test"]
    )
    if cache_dir.name == "gnn_cache_v2":
        assert abs(val_prior_crps - 2.2791) < 0.002, f"Unexpected Val 50/50 prior CRPS={val_prior_crps:.5f}"
        assert abs(test_prior_crps - 2.5449) < 0.002, f"Unexpected Test 50/50 prior CRPS={test_prior_crps:.5f}"
    else:
        assert np.isfinite(val_prior_crps) and val_prior_crps > 0.0
        assert np.isfinite(test_prior_crps) and test_prior_crps > 0.0
    assert np.isfinite(ko_prior_crps) and ko_prior_crps > 0.0, f"Invalid Knockon prior CRPS={ko_prior_crps}"
    prior_crps_summary: dict[str, float] = {
        "val_50_50_crps": round(val_prior_crps, 5),
        "test_50_50_crps": round(test_prior_crps, 5),
        "knockon_50_50_crps": round(ko_prior_crps, 5),
    }
    if not is_smoke:
        oof_prior_crps = _eval_saved_prior_crps(
            cache_dir / priors_meta["train_oof"]["delay_file"], SNAPSHOT_V2_FILES["train"]
        )
        if cache_dir.name == "gnn_cache_v2":
            assert abs(oof_prior_crps - 3.6575) < 0.005, f"Unexpected OOF 50/50 prior CRPS={oof_prior_crps:.5f}"
        else:
            assert np.isfinite(oof_prior_crps) and oof_prior_crps > 0.0
        prior_crps_summary["train_oof_50_50_crps"] = round(oof_prior_crps, 5)
    print(f"[verify] 50/50 Iter5+Iter6 prior CRPS PASSED: {prior_crps_summary}", flush=True)

    # 5. Verify exact 1:1 row/index parity against EvalDatasets
    gc.collect()
    eval_ds = load_aligned_eval_datasets(snap_dir=SNAP_V2_DIR, feat_dir=FEAT_V2_DIR)
    if SNAP_V2_DIR.resolve() == (PROC_DIR / "snapshots_v2").resolve():
        assert len(eval_ds.snapshots_test) == EXPECTED_EVAL_COUNTS["test"]
        assert len(eval_ds.knockon_test) == EXPECTED_EVAL_COUNTS["knockon_slice_test"]
        assert len(eval_ds.transfers_test) == EXPECTED_EVAL_COUNTS["transfers_test"]
        assert len(eval_ds.sample_routes_test) == EXPECTED_EVAL_COUNTS["sample_routes_test"]
    else:
        assert len(eval_ds.snapshots_test) > 0
        assert len(eval_ds.knockon_test) > 0
        assert len(eval_ds.transfers_test) > 0
        assert len(eval_ds.sample_routes_test) > 0
    for sp_label, df_ev, fpath, kcols in [
        ("test", eval_ds.snapshots_test, FEATURE_V2_FILES["test"], ["id", "h_arr_min"]),
        ("knockon_slice_test", eval_ds.knockon_test, FEATURE_V2_FILES["knockon_slice_test"], ["id", "h_arr_min"]),
        ("transfers_test", eval_ds.transfers_test, FEATURE_V2_FILES["transfers_test"], ["id_A", "id_B", "t_now_utc"]),
        ("sample_routes_test", eval_ds.sample_routes_test, FEATURE_V2_FILES["sample_routes_test"], ["itinerary_id", "leg_idx"]),
    ]:
        tf = pq.read_table(fpath, columns=kcols)
        assert len(df_ev) == tf.num_rows, f"{sp_label}: EvalDatasets len {len(df_ev)} != {tf.num_rows}"
        for k in kcols:
            a = df_ev[k].to_numpy()
            b = tf[k].to_numpy(zero_copy_only=False)
            if a.dtype.kind == "M":
                a, b = a.astype("datetime64[us]"), b.astype("datetime64[us]")
            elif a.dtype.kind == "f":
                a, b = a.astype(np.float32), b.astype(np.float32)
            assert np.array_equal(a, b), f"{sp_label}.{k}: EvalDatasets parity mismatch!"
    n_ev_te = len(eval_ds.snapshots_test)
    n_ev_ko = len(eval_ds.knockon_test)
    n_ev_tr = len(eval_ds.transfers_test)
    n_ev_sr = len(eval_ds.sample_routes_test)
    del eval_ds
    gc.collect()
    print(f"[verify] EvalDatasets 1:1 row & key parity PASSED (test={n_ev_te:,} | ko={n_ev_ko:,} | tr={n_ev_tr:,} | sr={n_ev_sr:,})", flush=True)

    # 6. Verify every graph chunk: 0 cross-t_now leaks, 0 OOB indices, 0 NaN/Inf edges, 1:1 row coverage
    expect_sched_only = manifest_meta.get("pair_margin_semantics") == "scheduled_only"
    split_tnow_ranges: dict[str, tuple[int, int]] = {}
    audit_report: dict[str, Any] = {}

    for split_name in ("train", "val", "test", "knockon_slice_test", "transfers_test", "sample_routes_test"):
        sp_meta = manifest_meta["splits"][split_name]
        is_multileg = split_name in ("transfers_test", "sample_routes_test")
        feat_path = FEATURE_V2_FILES[split_name]
        snap_path = SNAPSHOT_V2_FILES[split_name]

        tnow_col = "query_t_now_utc" if split_name == "sample_routes_test" else "t_now_utc"
        snap_tnow = pq.read_table(snap_path, columns=[tnow_col])[tnow_col].to_numpy(zero_copy_only=False)
        snap_tnow_us = snap_tnow.astype("datetime64[us]").astype(np.int64)
        n_feat_rows = pq.ParquetFile(feat_path).metadata.num_rows
        n_snap_rows = pq.ParquetFile(snap_path).metadata.num_rows
        assert n_feat_rows == n_snap_rows, f"{split_name}: feat/snap count mismatch {n_feat_rows} vs {n_snap_rows}"

        if not is_multileg:
            f_ids = pq.read_table(feat_path, columns=["id", "t_now_utc"])
            s_ids = pq.read_table(snap_path, columns=["id", "t_now_utc"])
            assert np.array_equal(
                f_ids["id"].to_numpy(zero_copy_only=False),
                s_ids["id"].to_numpy(zero_copy_only=False),
            ), f"{split_name}: id mismatch between features_v2 and snapshots_v2"
            del f_ids, s_ids

        seen_rows = np.zeros(n_feat_rows, dtype=np.int32)
        min_t = 2**62
        max_t = -(2**62)
        cross_tnow_edges = 0
        nan_inf_edges = 0
        oob_edges = 0
        total_tr_pairs_covered = np.zeros(n_feat_rows, dtype=np.int32) if split_name == "transfers_test" else None

        tr_ids_a = tr_ids_b = tr_sched_margin = tr_actual_margin = None
        if split_name == "transfers_test":
            tr_cols = ["id_A", "id_B"]
            if expect_sched_only:
                tr_cols.extend(["sched_buffer_min", "min_transfer_min", "actual_transfer_margin_min"])
            tr_tbl = pq.read_table(snap_path, columns=tr_cols)
            tr_ids_a = tr_tbl["id_A"].to_numpy(zero_copy_only=False)
            tr_ids_b = tr_tbl["id_B"].to_numpy(zero_copy_only=False)
            if expect_sched_only:
                _sb = np.nan_to_num(
                    tr_tbl["sched_buffer_min"].to_numpy(zero_copy_only=False).astype(np.float32),
                    nan=PAIR_MARGIN_NAN_FILL,
                )
                _mt = np.nan_to_num(
                    tr_tbl["min_transfer_min"].to_numpy(zero_copy_only=False).astype(np.float32),
                    nan=DEFAULT_MIN_TRANSFER_MIN,
                )
                tr_sched_margin = _sb - _mt
                tr_actual_margin = np.nan_to_num(
                    tr_tbl["actual_transfer_margin_min"].to_numpy(zero_copy_only=False).astype(np.float32),
                    nan=PAIR_ACTUAL_MARGIN_NAN_FILL,
                )
            del tr_tbl

        sr_arr_ids = sr_dep_ids = None
        if split_name == "sample_routes_test":
            sr_tbl = pq.read_table(snap_path, columns=["arr_id", "dep_id"])
            sr_arr_ids = sr_tbl["arr_id"].to_numpy(zero_copy_only=False)
            sr_dep_ids = sr_tbl["dep_id"].to_numpy(zero_copy_only=False)
            del sr_tbl

        for cm in sp_meta["chunks"]:
            ch = torch.load(cache_dir / cm["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            n_nodes = int(ch["n_nodes"])
            node_ptr = ch["node_ptr"].numpy()
            row_idx = ch["row_idx"].numpy()
            snap_t = ch["snap_t_now_us"].numpy()

            assert len(node_ptr) == n_snaps + 1
            assert node_ptr[0] == 0 and node_ptr[-1] == n_nodes and np.all(np.diff(node_ptr) >= 0)
            assert len(row_idx) == n_nodes
            assert np.all(row_idx >= 0) and np.all(row_idx < n_feat_rows)

            for et in EDGE_TYPES:
                e_ptr_all = ch["edge_ptr"][et].numpy()
                ei_all = ch["edge_index"][et].numpy()
                ea_all = ch["edge_attr"][et].numpy()
                assert len(e_ptr_all) == n_snaps + 1 and e_ptr_all[0] == 0
                assert np.all(np.diff(e_ptr_all) >= 0) and e_ptr_all[-1] == ei_all.shape[1]
                assert ei_all.shape[0] == 2 and ea_all.shape == (ei_all.shape[1], EDGE_ATTR_DIMS[et])

            if "pair_ptr" in ch:
                p_ptr_all = ch["pair_ptr"].numpy()
                pi_all = ch["pair_index"].numpy()
                pm_all = ch["pair_margin"].numpy()
                assert len(p_ptr_all) == n_snaps + 1 and p_ptr_all[0] == 0
                assert np.all(np.diff(p_ptr_all) >= 0) and p_ptr_all[-1] == pi_all.shape[1]
                assert pi_all.shape[0] == 2 and pm_all.shape == (pi_all.shape[1],)
                if expect_sched_only:
                    assert "pair_actual_margin" in ch, (
                        f"{split_name}: missing pair_actual_margin under pair_margin_semantics='scheduled_only'"
                    )
                if "pair_actual_margin" in ch:
                    pam_all = ch["pair_actual_margin"].numpy()
                    assert pam_all.shape == (pi_all.shape[1],)

            min_t = min(min_t, int(snap_t.min()))
            max_t = max(max_t, int(snap_t.max()))

            for s in range(n_snaps):
                n0, n1 = int(node_ptr[s]), int(node_ptr[s + 1])
                n_s = n1 - n0
                if n_s == 0:
                    continue
                r_slice = row_idx[n0:n1]
                if not np.all(snap_tnow_us[r_slice] == snap_t[s]):
                    cross_tnow_edges += 1
                if not is_multileg:
                    seen_rows[r_slice] += 1

                for et in EDGE_TYPES:
                    e_ptr = ch["edge_ptr"][et].numpy()
                    ei = ch["edge_index"][et].numpy()
                    ea = ch["edge_attr"][et].numpy()
                    e0, e1 = int(e_ptr[s]), int(e_ptr[s + 1])
                    if e1 > e0:
                        sub_ei = ei[:, e0:e1]
                        if np.any(sub_ei < 0) or np.any(sub_ei >= n_s):
                            oob_edges += 1
                        if not np.all(np.isfinite(ea[e0:e1])):
                            nan_inf_edges += 1

                if "pair_ptr" in ch:
                    p_ptr = ch["pair_ptr"].numpy()
                    pi = ch["pair_index"].numpy()
                    p0, p1 = int(p_ptr[s]), int(p_ptr[s + 1])
                    if p1 > p0:
                        sub_pi = pi[:, p0:p1]
                        if np.any(sub_pi < 0) or np.any(sub_pi >= n_s):
                            oob_edges += 1
                        if not np.all(np.isfinite(ch["pair_margin"].numpy()[p0:p1])):
                            nan_inf_edges += 1
                        if "pair_actual_margin" in ch and not np.all(np.isfinite(ch["pair_actual_margin"].numpy()[p0:p1])):
                            nan_inf_edges += 1

            if split_name == "transfers_test":
                assert tr_ids_a is not None and tr_ids_b is not None
                pr = ch["pair_row_idx"].numpy()
                total_tr_pairs_covered[pr] += 1
                f_side = ch["feat_side"].numpy()
                p_ptr = ch["pair_ptr"].numpy()
                pi = ch["pair_index"].numpy()
                sg_list, dg_list = [], []
                for s in range(n_snaps):
                    p0, p1 = int(p_ptr[s]), int(p_ptr[s + 1])
                    if p1 > p0:
                        sg_list.append(pi[0, p0:p1] + int(node_ptr[s]))
                        dg_list.append(pi[1, p0:p1] + int(node_ptr[s]))
                sg = np.concatenate(sg_list)
                dg = np.concatenate(dg_list)
                assert np.all(f_side[sg] == 0) and np.all(f_side[dg] == 1), "transfers_test feat_side mismatch"
                assert np.array_equal(tr_ids_a[row_idx[sg]], tr_ids_a[pr]), "transfers_test id_A endpoint mismatch"
                assert np.array_equal(tr_ids_b[row_idx[dg]], tr_ids_b[pr]), "transfers_test id_B endpoint mismatch"
                if expect_sched_only:
                    assert tr_sched_margin is not None and tr_actual_margin is not None
                    assert np.allclose(
                        ch["pair_margin"].numpy().astype(np.float32),
                        tr_sched_margin[pr],
                        atol=0.1,
                        rtol=1e-2,
                    ), "transfers_test pair_margin does not match scheduled margin (sched_buffer_min - min_transfer_min)"
                    assert np.allclose(
                        ch["pair_actual_margin"].numpy().astype(np.float32),
                        tr_actual_margin[pr],
                        atol=0.1,
                        rtol=1e-2,
                    ), "transfers_test pair_actual_margin does not match actual_transfer_margin_min"

            if split_name == "sample_routes_test":
                assert sr_arr_ids is not None and sr_dep_ids is not None
                sr_arr = ch["sr_arr_global_idx"].numpy()
                sr_dep = ch["sr_dep_global_idx"].numpy()
                sr_pair = ch["sr_transfer_pair_global"].numpy()
                f_side = ch["feat_side"].numpy()
                assert len(sr_arr) == n_feat_rows and len(sr_dep) == n_feat_rows
                assert np.all((sr_arr >= 0) & (sr_arr < n_nodes))
                assert np.all((sr_dep >= 0) & (sr_dep < n_nodes))
                assert np.all((sr_pair >= 0) & (sr_pair < n_nodes))
                assert np.all(f_side[sr_arr] == 0) and np.all(f_side[sr_dep] == 1)
                assert np.array_equal(sr_arr_ids[row_idx[sr_arr]], sr_arr_ids), "sample_routes arr_id endpoint mismatch"
                assert np.array_equal(sr_dep_ids[row_idx[sr_dep]], sr_dep_ids), "sample_routes dep_id endpoint mismatch"

            del ch

        assert cross_tnow_edges == 0, f"{split_name}: cross-t_now node leakage ({cross_tnow_edges})"
        assert oob_edges == 0, f"{split_name}: out-of-snapshot edge/pair indices ({oob_edges})"
        assert nan_inf_edges == 0, f"{split_name}: NaN/Inf in edge_attr/pair_margin ({nan_inf_edges})"

        if not is_smoke:
            if not is_multileg:
                assert np.all(seen_rows == 1), (
                    f"{split_name}: 1:1 row mapping failed (min={seen_rows.min()}, max={seen_rows.max()})"
                )
            elif split_name == "transfers_test":
                assert total_tr_pairs_covered is not None and np.all(total_tr_pairs_covered == 1), (
                    "transfers_test: pair coverage != 100%"
                )

        split_tnow_ranges[split_name] = (min_t, max_t)
        audit_report[split_name] = {
            "n_nodes": sp_meta["n_nodes"],
            "n_snapshots": sp_meta["n_snapshots"],
            "cross_tnow_edges": 0,
            "oob_edges": 0,
            "nan_inf_edges": 0,
            "exact_row_mapping": True if not is_smoke else "smoke_subset",
        }

    # Strict chronological split isolation (Train < Val < Test/KO/Transfers/SampleRoutes)
    assert split_tnow_ranges["train"][1] < split_tnow_ranges["val"][0], "Train/Val t_now_utc overlap!"
    assert split_tnow_ranges["val"][1] < split_tnow_ranges["test"][0], "Val/Test t_now_utc overlap!"
    assert split_tnow_ranges["val"][1] < split_tnow_ranges["knockon_slice_test"][0], "Val/KO t_now_utc overlap!"
    assert split_tnow_ranges["val"][1] < split_tnow_ranges["transfers_test"][0], "Val/Transfers t_now_utc overlap!"
    assert split_tnow_ranges["val"][1] < split_tnow_ranges["sample_routes_test"][0], "Val/SR t_now_utc overlap!"

    total_bytes = sum(p.stat().st_size for p in cache_dir.rglob("*") if p.is_file())
    assert total_bytes <= MAX_CACHE_BYTES, f"Cache size {total_bytes / 1024**3:.2f} GiB > {MAX_CACHE_BYTES / 1024**3:.1f} GiB!"
    free_gb = check_disk_budget()

    audit_report["chronological_isolation"] = True
    audit_report["node_features_zero_nan_inf"] = True
    audit_report["prior_crps"] = prior_crps_summary
    audit_report["total_cache_mb"] = round(total_bytes / (1024 * 1024), 2)
    audit_report["free_disk_gib"] = round(free_gb, 2)
    audit_report["peak_rss_gib"] = round(_peak_rss_gib(), 2)
    audit_report["verify_seconds"] = round(time.time() - t0, 2)
    print(
        f"[verify] ALL ZERO-LEAKAGE, PARITY & PRIOR CRPS ASSERTIONS PASSED | "
        f"cache={audit_report['total_cache_mb']:.1f} MiB ({total_bytes / 1024**3:.2f} GiB) | "
        f"free={free_gb:.1f} GiB | peak_rss={audit_report['peak_rss_gib']:.2f} GiB | "
        f"{audit_report['verify_seconds']:.2f}s",
        flush=True,
    )
    return audit_report


# ---------------------------------------------------------------------------
# Smoke Test (Fast End-to-End + HetSTGATv2 d_model=192, 4-Layer MPS Check)
# ---------------------------------------------------------------------------


def run_smoke_test(args: argparse.Namespace) -> None:
    from pipeline.models.het_st_gat import (
        HetSTGATLoss,
        HetSTGATv2,
        collate_snapshot_batch,
        load_scaler_stats,
        prepare_split_feature_store,
    )

    t_all = time.time()
    smoke_dir = Path("/tmp/gnn_cache_v2_smoke")
    shutil.rmtree(smoke_dir, ignore_errors=True)
    smoke_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = smoke_dir / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        manifest = load_manifest_v2()
        prior_stats = build_unbiased_priors_v2(smoke_dir / "priors", train_row_cap=200_000)
        scaler_info = build_train_scaler_stats_v2(
            manifest, smoke_dir / "scaler_stats.pt", prior_stats, max_train_rows=200_000
        )

        con = duckdb.connect()
        con.execute(f"SET memory_limit='{args.memory_limit}'")
        con.execute(f"SET threads={args.threads}")
        con.execute(f"SET temp_directory='{tmp_dir}'")
        con.execute("SET preserve_insertion_order=false")

        # Collect ride_instance_ids for small smoke chunks
        smoke_rids: set[str] = set()
        for sp in ("train", "val", "test", "knockon_slice_test"):
            rows = con.execute(
                f"""
                WITH first_snaps AS (
                    SELECT DISTINCT t_now_utc FROM '{SNAPSHOT_V2_FILES[sp]}' ORDER BY 1 LIMIT 5
                )
                SELECT DISTINCT s.ride_instance_id
                FROM '{SNAPSHOT_V2_FILES[sp]}' s
                JOIN first_snaps fs ON s.t_now_utc = fs.t_now_utc
                """
            ).fetchall()
            smoke_rids.update(r[0] for r in rows if r[0])
        for col in ("ride_instance_id_A", "ride_instance_id_B"):
            rows = con.execute(
                f"SELECT DISTINCT {col} FROM '{SNAPSHOT_V2_FILES['transfers_test']}' LIMIT 5000"
            ).fetchall()
            smoke_rids.update(r[0] for r in rows if r[0])
        rows = con.execute(
            f"SELECT DISTINCT ride_instance_id FROM '{SNAPSHOT_V2_FILES['sample_routes_test']}'"
        ).fetchall()
        smoke_rids.update(r[0] for r in rows if r[0])

        ride_adj_path, umlauf_path = build_planned_topology_refs_v2(con, tmp_dir, smoke_rids=smoke_rids)

        splits_meta: dict[str, Any] = {}
        for sp in ("train", "val", "test", "knockon_slice_test"):
            splits_meta[sp] = build_single_leg_split_cache_v2(
                con, sp, ride_adj_path, umlauf_path, smoke_dir, target_nodes_per_chunk=30_000, max_chunks=1
            )
        splits_meta["transfers_test"] = build_transfers_cache_v2(
            con, ride_adj_path, umlauf_path, smoke_dir, target_nodes_per_chunk=40_000, max_chunks=1
        )
        splits_meta["sample_routes_test"] = build_sample_routes_cache_v2(
            con, ride_adj_path, umlauf_path, smoke_dir
        )
        con.close()

        smoke_manifest = {
            "schema_version": str(load_manifest_v2().get("schema_version", "2.0")),
            "edge_types": list(EDGE_TYPES),
            "edge_attr_dims": EDGE_ATTR_DIMS,
            "pair_types": list(PAIR_TYPES),
            "pair_margin_semantics": "scheduled_only",
            "pair_actual_margin_role": "label_audit_only",
            "scaler_file": "scaler_stats.pt",
            "scaler_info": scaler_info,
            "priors": {"files": prior_stats["files"]},
            "splits": splits_meta,
        }
        verify_cache_zero_leakage_v2(smoke_dir, smoke_manifest, is_smoke=True)

        # Verify HetSTGATv2 (d_model=192, n_layers=4, n_heads=6, d_ff=384, n_prior_extra=9) on target device!
        from pipeline.models.het_st_gat import resolve_device

        device = resolve_device(getattr(args, "device", "auto"))
        use_bf16 = device.type == "cuda"
        scaler = load_scaler_stats(smoke_dir)
        val_p_d = np.load(smoke_dir / "priors" / "val_prior_delay_logits.npy")
        val_p_c = np.load(smoke_dir / "priors" / "val_prior_cancel_logit.npy")
        val_p_e = np.load(smoke_dir / "priors" / "val_prior_extra.npy")
        store_val = prepare_split_feature_store(
            "val",
            scaler,
            prior_logits=val_p_d,
            prior_logit_cancel=val_p_c,
            prior_extra=val_p_e,
            include_targets=True,
            feature_files=FEATURE_V2_FILES,
            snapshot_files=SNAPSHOT_V2_FILES,
        )
        ch_va = torch.load(smoke_dir / splits_meta["val"]["chunks"][0]["file"], map_location="cpu", weights_only=True)
        batch = collate_snapshot_batch(ch_va, [0, 1], store_val, device=device)

        model = HetSTGATv2(
            n_num_features=len(scaler["num_cols"]),
            n_mask_features=len(scaler["nullable_cols"]),
            n_cat_vocab=len(scaler["cat_vocab"]),
            n_owner_vocab=len(scaler["owner_vocab"]),
            d_model=192,
            n_heads=6,
            n_layers=4,
            d_ff=384,
            factor_dim=16,
            n_prior_extra=len(PRIOR_EXTRA_COLS),
        ).to(device)
        crit = HetSTGATLoss().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
                batch["edge_index"], batch["edge_attr"],
                batch["prior_logits"], batch["prior_logit_cancel"],
                prior_extra=batch["prior_extra"],
            )
            loss = crit(
                out, batch["y_delay"], batch["y_bin"], batch["y_canceled"],
                batch["sample_weight"], batch["pair_index"], training=True,
            )["loss"]
        loss.backward()
        assert torch.isfinite(loss).all() and torch.isfinite(out["logits"]).all() and torch.isfinite(out["L"]).all()
        opt.step()

        # Verify prior_dropout=True path (zeros out prior_logits, prior_logit_cancel, and prior_extra cleanly)
        with torch.no_grad():
            out_np = model(
                batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
                batch["edge_index"], batch["edge_attr"],
                prior_logits=None, prior_logit_cancel=None, prior_extra=None,
            )
            assert torch.isfinite(out_np["logits"]).all()

        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[smoke PASSED] device={device} | HetSTGATv2(d=192,L=4,H=6,params={n_params:,}) "
            f"loss={loss.item():.4f} | elapsed={time.time() - t_all:.2f}s | peak_rss={_peak_rss_gib():.2f} GiB",
            flush=True,
        )
    finally:
        shutil.rmtree(smoke_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main Full Build & Verify-Only Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-limit", default="12GB", help="DuckDB memory limit (default: 12GB)")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB threads (default: 4)")
    parser.add_argument("--chunk-nodes", type=int, default=260_000, help="Target nodes per chunk file (default: 260000)")
    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None, help="Optional features directory (e.g. features_v3, features_v4, features_v5)")
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None, help="Optional snapshots directory (e.g. snapshots_v2, snapshots_v5)")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Optional feature manifest JSON path")
    parser.add_argument("--cache-dir", "--gnn-cache-dir", dest="cache_dir", type=Path, default=None, help="Optional output GNN cache directory (e.g. gnn_cache_v3, gnn_cache_v4, gnn_cache_v5)")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional models root directory containing iter5/ and iter6/ preds")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Torch device (default: auto)")
    parser.add_argument("--blocked-cv", action="store_true", help="Record blocked 3-fold CV metadata in graph cache manifest")
    parser.add_argument("--max-cache-gib", type=float, default=12.0, help="Maximum allowed cache size in GiB for verification (default: 12.0)")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast end-to-end smoke test (~20s) and exit")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing cache and exit")
    args = parser.parse_args()

    global MAX_CACHE_BYTES
    MAX_CACHE_BYTES = int(max(1.0, float(args.max_cache_gib)) * (1024**3))

    configure_v2_paths(
        feat_dir=args.feat_dir,
        manifest_path=args.manifest_path,
        cache_dir=args.cache_dir,
        models_dir=args.models_dir,
        snap_dir=args.snap_dir,
    )

    if args.smoke_test:
        run_smoke_test(args)
        return

    if args.verify_only:
        manifest_p = CACHE_V2_DIR / "cache_manifest.json"
        if not manifest_p.exists():
            manifest_p = CACHE_V2_DIR / "manifest.json"
        with manifest_p.open("r", encoding="utf-8") as f:
            cm = json.load(f)
        verify_cache_zero_leakage_v2(CACHE_V2_DIR, cm, is_smoke=False)
        return

    t_all = time.time()
    free_before = check_disk_budget()
    print(f"[start] Free disk: {free_before:.2f} GiB | output={CACHE_V2_DIR} | peak_rss={_peak_rss_gib():.2f} GiB", flush=True)

    CACHE_V2_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = CACHE_V2_DIR / ".duckdb_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest_v2()

    # 1. Build split-isolated 50/50 Iter 5 + Iter 6 priors & Train-only scaler_stats.pt
    prior_stats = build_unbiased_priors_v2(CACHE_V2_DIR / "priors")
    scaler_info = build_train_scaler_stats_v2(manifest, CACHE_V2_DIR / "scaler_stats.pt", prior_stats)

    # 2. Build causal Jul-Nov topology & stream graph chunks across all 6 splits
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    try:
        ride_adj_path, umlauf_path = build_planned_topology_refs_v2(con, tmp_dir)

        splits_meta: dict[str, Any] = {}
        for split_name in ("train", "val", "test", "knockon_slice_test"):
            splits_meta[split_name] = build_single_leg_split_cache_v2(
                con,
                split_name,
                ride_adj_path=ride_adj_path,
                umlauf_path=umlauf_path,
                out_dir=CACHE_V2_DIR,
                target_nodes_per_chunk=args.chunk_nodes,
            )

        splits_meta["transfers_test"] = build_transfers_cache_v2(
            con,
            ride_adj_path=ride_adj_path,
            umlauf_path=umlauf_path,
            out_dir=CACHE_V2_DIR,
            target_nodes_per_chunk=args.chunk_nodes,
        )
        splits_meta["sample_routes_test"] = build_sample_routes_cache_v2(
            con,
            ride_adj_path=ride_adj_path,
            umlauf_path=umlauf_path,
            out_dir=CACHE_V2_DIR,
        )
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()

    if SNAP_V2_DIR.resolve() == (PROC_DIR / "snapshots_v2").resolve():
        train_window_str = "2026-07-01..2026-11-18 (full Jul-Nov 18 streamed)"
    else:
        _con_tw = duckdb.connect()
        try:
            _min_d, _max_d = _con_tw.execute(
                f"SELECT MIN(service_date), MAX(service_date) FROM '{SNAPSHOT_V2_FILES['train']}'"
            ).fetchone()
        finally:
            _con_tw.close()
        train_window_str = f"{_min_d}..{_max_d} (streamed)"

    cache_manifest: dict[str, Any] = {
        "schema_version": str(load_manifest_v2().get("schema_version", "2.0")),
        "feature_store": str(FEAT_V2_DIR.name),
        "snapshot_store": str(SNAP_V2_DIR.name),
        "blocked_cv": bool(getattr(args, "blocked_cv", False)),
        "train_window": train_window_str,
        "edge_types": list(EDGE_TYPES),
        "edge_type_aliases": {
            "trip_next": "trip_chain",
            "umlauf": "umlauf_turnaround",
            "overtaking_conflict": "conflict_overtake",
            "hub_window": "hub_co_station",
        },
        "edge_attr_dims": EDGE_ATTR_DIMS,
        "pair_types": list(PAIR_TYPES),
        "pair_margin_semantics": "scheduled_only",
        "pair_actual_margin_role": "label_audit_only",
        "scaler_file": "scaler_stats.pt",
        "scaler_info": scaler_info,
        "priors": {
            "blend": "0.5 * softmax(iter5) + 0.5 * softmax(iter6) -> log(clamp(p, 1e-7))",
            "prior_extra_cols": list(PRIOR_EXTRA_COLS),
            "files": prior_stats["files"],
        },
        "splits": splits_meta,
    }
    leakage_audit = verify_cache_zero_leakage_v2(CACHE_V2_DIR, cache_manifest, is_smoke=False)
    cache_manifest["leakage_audit"] = leakage_audit
    cache_manifest["elapsed_seconds"] = round(time.time() - t_all, 2)

    for fname in ("cache_manifest.json", "manifest.json"):
        with (CACHE_V2_DIR / fname).open("w", encoding="utf-8") as f:
            json.dump(cache_manifest, f, indent=2)

    print(
        f"\n[complete] Built gnn_cache_v2 in {cache_manifest['elapsed_seconds']:.2f}s | "
        f"total={leakage_audit['total_cache_mb']:.1f} MiB ({leakage_audit['total_cache_mb'] / 1024:.2f} GiB) | "
        f"free_disk={leakage_audit['free_disk_gib']:.1f} GiB | peak_rss={leakage_audit['peak_rss_gib']:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
