"""Phase 0B Step 2: Causal Feature Store v5 Builder (200 Features, Benchmark A & B Ready).

Builds compact float32/int16/int8 causal feature tables under ``data/processed/features_v5/``
with exact 1:1 row alignment to ``snapshots_v5/`` (or ``snapshots_v2/`` for Benchmark B):
  - snapshots_train_v5.parquet       -> features_train_v5.parquet
  - snapshots_val.parquet            -> features_val.parquet
  - snapshots_test.parquet           -> features_test.parquet
  - knockon_slice_test.parquet       -> features_knockon_slice_test.parquet
  - transfers_test.parquet           -> features_transfers_test.parquet   (_A and _B)
  - sample_routes_test.parquet       -> features_sample_routes_test.parquet (_arr and _dep)
  - feature_manifest_v5.json         -> schema_version "5.0", dynamic blocked_cv_3blocks,
                                        tier1_cols, tier2_cols, all_cols, nullable_cols,
                                        rv_gated_cols, vocabularies, audit

All v5 upgrades over v4 (189 -> 200 features):
  1. Preserves all 189 v4 features (RV gating on ``RV_GATED_COLS``, unclamped
     ``rem_recovery_capacity``, ``asinh`` tail transforms, cancel & recovery packs).
  2. Adds 11 strictly unique v5 causal features (``V5_TIER1_ADDITIONS``):
     - ``d_ris_vel_per_h`` (float32, nullable)
     - ``d_ris_update_count`` (int16)
     - ``ris_fresh_x_obs`` (float32, nullable: ``exp(-GREATEST(ris_age_min, 0)/20) * (d_ris - d_obs_upstream)``)
     - ``platform_changed_upstream`` (int8)
     - ``has_msg_code`` (int8)
     - ``n_msg_codes`` (int16)
     - ``msg_infra_fault`` (int8)
     - ``msg_rolling_stock`` (int8)
     - ``msg_dispatch_congestion`` (int8)
     - ``msg_weather_external`` (int8)
     - ``msg_cancellation_notice`` (int8)
  3. Dynamic ``blocked_cv_3blocks`` computed strictly from ``snapshots_train`` +
     ``snapshots_val`` dates (never hardcoding 2026 dates).
  4. Graceful fallback when optional HF 2026 / DWD / IRIS external files are absent
     for 2025 dates, seamlessly consuming Bahn-Vorhersage snapshot & auxiliary tables.
  5. Exposes ``align_feature_table_for_schema`` for Benchmark B compatibility
     (padding frozen ``features_v4`` tables to the v5 schema).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.build_snapshots_v5 import (
    MSG_CANCELLATION_CODES,
    MSG_DISPATCH_CONGESTION_CODES,
    MSG_INFRA_FAULT_CODES,
    MSG_ROLLING_STOCK_CODES,
    MSG_WEATHER_EXTERNAL_CODES,
)
from pipeline.models.build_features_v2 import (
    CAT_VOCAB,
    CHG_FILES as DEFAULT_CHG_FILES,
    CORRIDOR_TOPO,
    DB_STATIONS_2026_11,
    DWD_WEATHER as DEFAULT_DWD_WEATHER,
    IRIS_CANCEL_SIGNAL_CODES,
    IRIS_CAUSES_10,
    IRIS_CAUSES_11,
    IRIS_CONST_CODES,
    IRIS_DECAY_TAU_MIN,
    IRIS_INFRA_CODES,
    IRIS_POLICE_MED_CODES,
    IRIS_TECH_VEHICLE_CODES,
    IRIS_TURNAROUND_CODES,
    IRIS_WAIT_CONN_CODES,
    IRIS_WEATHER_CODES,
    MOBILITHEK_STATIONS,
    PLAN_FILES as DEFAULT_PLAN_FILES,
    POC_EB_V2_JSON,
    PROC_FILES as DEFAULT_PROC_FILES,
    STATIONS_CSV,
    check_disk_budget,
    compute_eb_prior_table,
    haversine_km,
    map_train_cat_sql,
    norm_station,
    tod_sql,
)
from pipeline.models.build_features_v3 import (
    CALENDAR_FERIEN_JSON,
    CROSS_BORDER_JSON,
    _load_cross_border_tables,
)
from pipeline.models.build_features_v4 import (
    ALL_COLS as V4_ALL_COLS,
    INT8_COLS as V4_INT8_COLS,
    INT16_COLS as V4_INT16_COLS,
    NULLABLE_COLS as V4_NULLABLE_COLS,
    RV_GATED_COLS,
    TIER1_COLS as V4_TIER1_COLS,
    TIER2_COLS as V4_TIER2_COLS,
    _month_range_for_tnow,
)

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
BENCH_DIR = PROC_DIR / "benchmarks"
SNAP_V5_DIR = PROC_DIR / "snapshots_v5"
FEAT_V5_DIR = PROC_DIR / "features_v5"
POC_EB_V5_JSON = BENCH_DIR / "poc_eb_causal_v5.json"

V5_TIER1_ADDITIONS: list[str] = [
    "d_ris_vel_per_h",
    "d_ris_update_count",
    "ris_fresh_x_obs",
    "platform_changed_upstream",
    "has_msg_code",
    "n_msg_codes",
    "msg_infra_fault",
    "msg_rolling_stock",
    "msg_dispatch_congestion",
    "msg_weather_external",
    "msg_cancellation_notice",
]

V5_TIER2_ADDITIONS: list[str] = []

TIER1_COLS: list[str] = list(V4_TIER1_COLS) + V5_TIER1_ADDITIONS
TIER2_COLS: list[str] = list(V4_TIER2_COLS) + V5_TIER2_ADDITIONS
ALL_COLS: list[str] = TIER1_COLS + TIER2_COLS

assert len(ALL_COLS) == len(set(ALL_COLS)), "Duplicate column names detected in v5 ALL_COLS!"
assert len(V4_ALL_COLS) + len(V5_TIER1_ADDITIONS) == len(ALL_COLS)

INT8_COLS = V4_INT8_COLS | frozenset(
    {
        "platform_changed_upstream",
        "has_msg_code",
        "msg_infra_fault",
        "msg_rolling_stock",
        "msg_dispatch_congestion",
        "msg_weather_external",
        "msg_cancellation_notice",
    }
)

INT16_COLS = V4_INT16_COLS | frozenset(
    {
        "d_ris_update_count",
        "n_msg_codes",
    }
)

NULLABLE_COLS = V4_NULLABLE_COLS | frozenset(
    {
        "d_ris_vel_per_h",
        "ris_fresh_x_obs",
    }
)

# Public nationwide German holidays for 2024 & 2025 when calendar JSON only starts in 2026-06
GERMAN_2024_NAT_HOLIDAYS: tuple[str, ...] = (
    "2024-01-01",
    "2024-03-29",
    "2024-04-01",
    "2024-05-01",
    "2024-05-09",
    "2024-05-20",
    "2024-10-03",
    "2024-12-25",
    "2024-12-26",
)
GERMAN_2025_NAT_HOLIDAYS: tuple[str, ...] = (
    "2025-01-01",
    "2025-04-18",
    "2025-04-21",
    "2025-05-01",
    "2025-05-29",
    "2025-06-09",
    "2025-10-03",
    "2025-12-25",
    "2025-12-26",
)


def get_output_paths(out_dir: Path = FEAT_V5_DIR) -> dict[str, Path]:
    return {
        "train": out_dir / "features_train_v5.parquet",
        "val": out_dir / "features_val.parquet",
        "test": out_dir / "features_test.parquet",
        "knockon_slice_test": out_dir / "features_knockon_slice_test.parquet",
        "transfers_test": out_dir / "features_transfers_test.parquet",
        "sample_routes_test": out_dir / "features_sample_routes_test.parquet",
    }


def _neutral_eb_model() -> dict[str, Any]:
    pmf = [0.55, 0.18, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01, 0.005, 0.003, 0.001, 0.0005, 0.0003, 0.0001, 0.0001]
    s = sum(pmf)
    pmf = [x / s for x in pmf]
    entry = {"pmf": pmf, "p_cancel": 0.02}
    return {
        "meta": {"bin_centers": [0.0, 1.0, 2.0, 3.5, 5.5, 8.0, 11.5, 16.0, 22.0, 30.0, 42.0, 60.0, 82.0, 110.0, 155.0]},
        "global": entry,
        "cat": {c: entry for c in ("ICE", "IC", "RE", "RB", "S")},
        "cat_tod": {},
        "cat_prog": {},
        "station_cat": {},
        "station_cat_tod": {},
        "line_station": {},
        "prog_mult": {},
        "cat_avg_recovery_per_stop": {c: 0.0 for c in ("ICE", "IC", "RE", "RB", "S")},
        "line_avg_recovery_per_stop": {},
    }


def compute_blocked_cv_3blocks(
    train_dates: list[date],
    val_dates: list[date],
) -> list[dict[str, Any]]:
    """Compute 3 strictly causal temporal CV blocks from actual train + val service dates."""
    all_dates = sorted(set(train_dates) | set(val_dates))
    if not all_dates:
        raise ValueError("Cannot compute blocked_cv_3blocks from empty train+val dates.")

    d_min = all_dates[0]
    d_max = all_dates[-1]
    max_allowed = d_max.isoformat()
    span_days = (d_max - d_min).days + 1

    if span_days >= 60:
        win_len = 14
        b2_end = d_max
        b2_start = max(d_min, b2_end - timedelta(days=win_len - 1))
        b1_end = max(d_min, d_min + timedelta(days=int(round(span_days * 0.68))))
        b1_start = max(d_min, b1_end - timedelta(days=win_len - 1))
        b0_end = max(d_min, d_min + timedelta(days=int(round(span_days * 0.35))))
        b0_start = max(d_min, b0_end - timedelta(days=win_len - 1))
        if b0_end >= b1_start:
            b0_end = max(d_min, b1_start - timedelta(days=2))
            b0_start = max(d_min, b0_end - timedelta(days=win_len - 1))
        if b1_end >= b2_start:
            b1_end = max(d_min, b2_start - timedelta(days=2))
            b1_start = max(d_min, b1_end - timedelta(days=win_len - 1))
        windows = [
            ("block0_early_2w", b0_start, b0_end),
            ("block1_mid_2w", b1_start, b1_end),
            ("block2_late_2w", b2_start, b2_end),
        ]
    elif len(all_dates) >= 6:
        n = len(all_dates)
        w = max(1, n // 6)
        b2_e = all_dates[-1]
        b2_s = all_dates[max(0, n - w)]
        b1_idx = max(0, (2 * n) // 3 - w)
        b1_s = all_dates[b1_idx]
        b1_e = all_dates[min(n - 1, b1_idx + w - 1)]
        b0_idx = max(0, n // 3 - w)
        b0_s = all_dates[b0_idx]
        b0_e = all_dates[min(n - 1, b0_idx + w - 1)]
        windows = [
            ("block0_early", b0_s, min(b0_e, b1_s)),
            ("block1_mid", b1_s, min(b1_e, b2_s)),
            ("block2_late", b2_s, b2_e),
        ]
    else:
        n = len(all_dates)
        windows = [
            (f"block{i}", all_dates[min(i, n - 1)], all_dates[min(i, n - 1)])
            for i in range(3)
        ]

    blocks: list[dict[str, Any]] = []
    for idx, (bname, vs, ve) in enumerate(windows):
        if vs > ve:
            vs = ve
        blocks.append(
            {
                "block_id": idx,
                "name": bname,
                "val_start": vs.isoformat(),
                "val_end": ve.isoformat(),
                "embargo_days": 1,
                "max_allowed_date": max_allowed,
            }
        )
    return blocks


def align_feature_table_for_schema(
    df_or_arrow: pd.DataFrame | pa.Table,
    source_cols: list[str] | tuple[str, ...] | None,
    target_manifest: dict[str, Any],
) -> pd.DataFrame | pa.Table:
    """Pad/align a v4 (or older) feature table to match a v5 target manifest (Benchmark B).

    - Missing nullable float columns are filled with ``NaN`` (float32).
    - Missing non-nullable float columns are filled with ``0.0`` (float32).
    - Missing ``int8`` / ``int16`` columns are filled with ``0`` with exact integer dtype.
    - Preserves leading key columns if present (``id``, ``t_now_utc``, ``id_A``, ``id_B``,
      ``itinerary_id``, ``leg_idx``) and handles suffixed multi-leg schemas (``_A``/``_B``,
      ``_arr``/``_dep``).
    """
    is_arrow = isinstance(df_or_arrow, pa.Table)
    existing_cols = list(df_or_arrow.schema.names if is_arrow else df_or_arrow.columns)
    existing_set = set(existing_cols)

    target_all = list(target_manifest["all_cols"])
    dtypes_map: dict[str, str] = target_manifest.get("dtypes", {})
    nullable_set = set(target_manifest.get("nullable_cols", NULLABLE_COLS))

    key_candidates = ["id", "t_now_utc", "id_A", "id_B", "itinerary_id", "leg_idx"]
    present_keys = [k for k in key_candidates if k in existing_set]

    # Detect single-leg vs multi-leg suffixed tables
    if any(c.endswith("_A") for c in existing_cols) and any(c.endswith("_B") for c in existing_cols):
        desired_feat_cols = [f"{c}_A" for c in target_all] + [f"{c}_B" for c in target_all]
        base_for = {f"{c}_A": c for c in target_all} | {f"{c}_B": c for c in target_all}
    elif any(c.endswith("_arr") for c in existing_cols) and any(c.endswith("_dep") for c in existing_cols):
        desired_feat_cols = [f"{c}_arr" for c in target_all] + [f"{c}_dep" for c in target_all]
        base_for = {f"{c}_arr": c for c in target_all} | {f"{c}_dep": c for c in target_all}
    else:
        desired_feat_cols = list(target_all)
        base_for = {c: c for c in target_all}

    ordered_cols = present_keys + desired_feat_cols
    n_rows = df_or_arrow.num_rows if is_arrow else len(df_or_arrow)

    if is_arrow:
        arrays: list[pa.Array] = []
        fields: list[pa.Field] = []
        for col in ordered_cols:
            if col in existing_set:
                idx = df_or_arrow.schema.get_field_index(col)
                fields.append(df_or_arrow.schema.field(idx))
                arrays.append(df_or_arrow.column(idx))
            else:
                base_c = base_for[col]
                dt_str = dtypes_map.get(base_c, "int8" if base_c in INT8_COLS else ("int16" if base_c in INT16_COLS else "float32"))
                if dt_str == "int8":
                    arr = pa.array(np.zeros(n_rows, dtype=np.int8), type=pa.int8())
                    fields.append(pa.field(col, pa.int8(), nullable=True))
                elif dt_str == "int16":
                    arr = pa.array(np.zeros(n_rows, dtype=np.int16), type=pa.int16())
                    fields.append(pa.field(col, pa.int16(), nullable=True))
                else:
                    fill_val = np.nan if base_c in nullable_set else 0.0
                    arr = pa.array(np.full(n_rows, fill_val, dtype=np.float32), type=pa.float32())
                    fields.append(pa.field(col, pa.float32(), nullable=True))
                arrays.append(arr)
        return pa.Table.from_arrays(arrays, schema=pa.schema(fields))

    out_cols: dict[str, Any] = {}
    for col in ordered_cols:
        if col in existing_set:
            out_cols[col] = df_or_arrow[col].to_numpy(copy=False)
        else:
            base_c = base_for[col]
            dt_str = dtypes_map.get(base_c, "int8" if base_c in INT8_COLS else ("int16" if base_c in INT16_COLS else "float32"))
            if dt_str == "int8":
                out_cols[col] = np.zeros(n_rows, dtype=np.int8)
            elif dt_str == "int16":
                out_cols[col] = np.zeros(n_rows, dtype=np.int16)
            else:
                fill_val = np.nan if base_c in nullable_set else 0.0
                out_cols[col] = np.full(n_rows, fill_val, dtype=np.float32)
    return pd.DataFrame(out_cols, index=df_or_arrow.index)


def load_and_pad_v4_to_v5(
    path_or_df: Path | pd.DataFrame | pa.Table,
    target_manifest: dict[str, Any] | None = None,
) -> pd.DataFrame | pa.Table:
    """Convenience wrapper to load a v4 parquet (or DataFrame) and pad missing v5 columns."""
    if target_manifest is None:
        target_manifest = {
            "schema_version": "5.0",
            "all_cols": ALL_COLS,
            "nullable_cols": sorted(NULLABLE_COLS),
            "dtypes": {c: ("int8" if c in INT8_COLS else ("int16" if c in INT16_COLS else "float32")) for c in ALL_COLS},
        }
    if isinstance(path_or_df, (str, Path)):
        tbl = pq.read_table(path_or_df)
        return align_feature_table_for_schema(tbl, tbl.schema.names, target_manifest)
    cols = list(path_or_df.schema.names if isinstance(path_or_df, pa.Table) else path_or_df.columns)
    return align_feature_table_for_schema(path_or_df, cols, target_manifest)


def _load_calendar_ferien_tables_v5(
    con: duckdb.DuckDBPyConnection,
    min_date: date,
    max_date: date,
) -> None:
    """Load calendar holidays & Ferien covering [min_date, max_date], falling back cleanly on 2024-2025."""
    state_pop: dict[str, float] = {}
    nat_hols: set[str] = set(GERMAN_2024_NAT_HOLIDAYS) | set(GERMAN_2025_NAT_HOLIDAYS)
    state_hols: dict[str, set[str]] = {}
    bridge_days: set[str] = set()
    ferien_ranges: dict[str, list[tuple[str, str]]] = {}

    if CALENDAR_FERIEN_JSON.exists():
        cfg = json.loads(CALENDAR_FERIEN_JSON.read_text(encoding="utf-8"))
        state_pop = cfg.get("state_pop_share", {})
        nat_hols |= set(cfg.get("national_holidays", []))
        state_hols = {d: set(sts) for d, sts in cfg.get("state_holidays", {}).items()}
        bridge_days = set(cfg.get("bridge_days", []))
        ferien_ranges = {
            st: [(r[0], r[1]) for r in ranges] for st, ranges in cfg.get("ferien_ranges", {}).items()
        }

    all_states = sorted(state_pop.keys())
    d0 = min(date(2024, 1, 1), min_date)
    d1 = max(date(2027, 12, 31), max_date)
    date_rows: list[tuple[date, float, int, int]] = []
    state_rows: list[tuple[date, str, int, int]] = []

    cur = d0
    while cur <= d1:
        ds = cur.isoformat()
        is_nat = 1 if ds in nat_hols else 0
        is_br = 1 if ds in bridge_days else 0
        sh_set = state_hols.get(ds, set())
        pop_sum = 0.0
        for st in all_states:
            in_fer = any(a <= ds <= b for a, b in ferien_ranges.get(st, []))
            if in_fer:
                pop_sum += float(state_pop[st])
            is_st_hol = 1 if st in sh_set else 0
            if is_st_hol or in_fer:
                state_rows.append((cur, st, is_st_hol, 1 if in_fer else 0))
        if is_nat or is_br or pop_sum > 0.0:
            date_rows.append((cur, round(min(1.0, pop_sum), 4), is_nat, is_br))
        cur += timedelta(days=1)

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_calendar_date "
        "(cal_date DATE, ferien_pop_share FLOAT, is_nat_holiday TINYINT, is_bridge_day TINYINT)"
    )
    if date_rows:
        con.executemany("INSERT INTO ref_calendar_date VALUES (?, ?, ?, ?)", date_rows)

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_calendar_state "
        "(cal_date DATE, federal_state_code VARCHAR, is_state_holiday TINYINT, is_ferien_local TINYINT)"
    )
    if state_rows:
        con.executemany("INSERT INTO ref_calendar_state VALUES (?, ?, ?, ?)", state_rows)


def _discover_data_sources_v5(
    *,
    snapshots_dir: Path | None = None,
    dwd_path: Path | None = None,
    proc_files: dict[tuple[int, int], Path] | None = None,
    chg_files: dict[tuple[int, int], Path] | None = None,
    plan_files: dict[tuple[int, int], Path] | None = None,
    iris_files: list[Path] | None = None,
    eb_path: Path | None = None,
) -> dict[str, Any]:
    """Discover snapshot files and matching 2025 BV auxiliary or optional 2026 HF sources."""
    sdir = Path(snapshots_dir) if snapshots_dir is not None else SNAP_V5_DIR

    snap_paths: dict[str, Path] = {}
    cand_tr = sdir / "snapshots_train_v5.parquet"
    if not cand_tr.exists():
        cand_tr = sdir / "snapshots_train_v2.parquet"
    if not cand_tr.exists():
        cand_tr = sdir / "snapshots_train.parquet"
    snap_paths["train"] = cand_tr

    for k, fname in (
        ("val", "snapshots_val.parquet"),
        ("test", "snapshots_test.parquet"),
        ("knockon_slice_test", "knockon_slice_test.parquet"),
        ("transfers_test", "transfers_test.parquet"),
        ("sample_routes_test", "sample_routes_test.parquet"),
    ):
        snap_paths[k] = sdir / fname

    # Determine date range from available snapshots
    all_dates: list[date] = []
    train_dates: list[date] = []
    val_dates: list[date] = []
    for k in ("train", "val", "test"):
        p = snap_paths[k]
        if p.exists() and pq.ParquetFile(p).metadata.num_rows > 0:
            tbl = pq.read_table(p, columns=["service_date"])
            ds = sorted({d for d in tbl["service_date"].to_pylist() if d is not None})
            all_dates.extend(ds)
            if k == "train":
                train_dates.extend(ds)
            elif k == "val":
                val_dates.extend(ds)

    min_d = min(all_dates) if all_dates else date(2025, 1, 1)
    max_d = max(all_dates) if all_dates else date(2025, 12, 31)
    max_train_d = max(train_dates) if train_dates else (min_d - timedelta(days=1))

    # Check BV auxiliary files emitted by build_snapshots_v5.py
    aux_stops = sdir / "_aux_stops_final.parquet"
    aux_chg = sdir / "_aux_chg_sparse.parquet"
    aux_test_upd = sdir / "_aux_test_updates.parquet"
    has_bv_aux = aux_stops.exists() and pq.ParquetFile(aux_stops).metadata.num_rows > 0

    # Only auto-attach 2026 HF files when dates overlap 2026-07+ (or explicitly passed)
    overlaps_2026_hf = max_d >= date(2026, 7, 1)
    proc_map = (
        {k: v for k, v in sorted(proc_files.items()) if v.exists()}
        if proc_files is not None
        else ({(2026, m): p for m, p in DEFAULT_PROC_FILES.items() if p.exists()} if (overlaps_2026_hf and not has_bv_aux) else {})
    )
    chg_map = (
        {k: v for k, v in sorted(chg_files.items()) if v.exists()}
        if chg_files is not None
        else ({(2026, m): p for m, p in DEFAULT_CHG_FILES.items() if p.exists()} if (overlaps_2026_hf and not has_bv_aux) else {})
    )
    plan_map = (
        {k: v for k, v in sorted(plan_files.items()) if v.exists()}
        if plan_files is not None
        else ({(2026, m): p for m, p in DEFAULT_PLAN_FILES.items() if p.exists()} if (overlaps_2026_hf and not has_bv_aux) else {})
    )

    if iris_files is not None:
        iris_list = [Path(p) for p in iris_files if Path(p).exists()]
    elif overlaps_2026_hf and not has_bv_aux:
        iris_list = [p for p in (IRIS_CAUSES_10, IRIS_CAUSES_11) if p.exists()]
    else:
        iris_list = []

    dwd_p: Path | None = None
    cand_dwd = Path(dwd_path) if dwd_path is not None else DEFAULT_DWD_WEATHER
    if cand_dwd.exists():
        # Check if weather timestamps overlap snapshot date span
        try:
            con_w = duckdb.connect()
            w_bounds = con_w.execute(f"SELECT MIN(timestamp_utc)::DATE, MAX(timestamp_utc)::DATE FROM '{cand_dwd}'").fetchone()
            con_w.close()
            if w_bounds[0] is not None and w_bounds[1] is not None:
                if not (w_bounds[1] < min_d - timedelta(days=2) or w_bounds[0] > max_d + timedelta(days=2)):
                    dwd_p = cand_dwd
        except Exception:
            dwd_p = None

    # Resolve EB model path
    resolved_eb: Path | None = None
    for cand in (
        eb_path,
        sdir / "poc_eb_causal_v5.json",
        POC_EB_V5_JSON,
        POC_EB_V2_JSON if overlaps_2026_hf else None,
    ):
        if cand is not None and Path(cand).exists():
            resolved_eb = Path(cand)
            break

    return {
        "snapshots_dir": sdir,
        "snapshot_paths": snap_paths,
        "has_bv_aux": has_bv_aux,
        "aux_stops_path": aux_stops if has_bv_aux else None,
        "aux_chg_path": aux_chg if (has_bv_aux and aux_chg.exists()) else None,
        "aux_test_upd_path": aux_test_upd if (has_bv_aux and aux_test_upd.exists()) else None,
        "proc_files": proc_map,
        "chg_files": chg_map,
        "plan_files": plan_map,
        "iris_files": iris_list,
        "dwd_weather": dwd_p,
        "eb_path": resolved_eb,
        "min_date": min_d,
        "max_date": max_d,
        "max_train_date": max_train_d,
        "train_dates": sorted(set(train_dates)),
        "val_dates": sorted(set(val_dates)),
    }


def _select_month_sources_v5(
    min_tnow_str: str,
    max_tnow_str: str,
    proc_files: dict[tuple[int, int], Path],
    chg_files: dict[tuple[int, int], Path],
) -> tuple[str, str]:
    wanted = _month_range_for_tnow(min_tnow_str, max_tnow_str)
    avail_p = [ym for ym in wanted if ym in proc_files] or sorted(proc_files.keys())
    avail_c = [ym for ym in wanted if ym in chg_files] or sorted(chg_files.keys())

    proc_parts = [
        f"""
        SELECT id, eva, train_type, line_number, COALESCE(train_number, '') AS train_number,
               train_line_station_num,
               arrival_planned_time, arrival_change_time, arrival_is_canceled,
               departure_planned_time, departure_change_time, departure_is_canceled
        FROM '{proc_files[ym]}'
        WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
        """
        for ym in avail_p
    ]
    chg_parts = []
    for ym in avail_c:
        y, m = ym
        start_dt = date(y, m, 1)
        end_dt = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
        lo_dt = start_dt - timedelta(days=2) if ym == min(chg_files.keys()) else start_dt
        hi_dt = end_dt + timedelta(days=2) if ym == max(chg_files.keys()) else end_dt
        chg_parts.append(
            f"""
            SELECT id, snapshot_timestamp AS ris_ts_utc,
                   timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
                   arrival_change_status,
                   departure_change_status
            FROM '{chg_files[ym]}'
            WHERE snapshot_timestamp >= TIMESTAMP '{lo_dt.isoformat()} 00:00:00'
              AND snapshot_timestamp < TIMESTAMP '{hi_dt.isoformat()} 00:00:00'
            """
        )
    return " UNION ALL ".join(proc_parts), " UNION ALL ".join(chg_parts)


def build_reference_tables_v5(
    con: duckdb.DuckDBPyConnection,
    tmp_dir: Path,
    eb_model: dict[str, Any],
    sources: dict[str, Any],
) -> dict[str, Any]:
    """Build v5 reference tables supporting BV auxiliary tables, 2026 HF tables, or snapshot-only fallback."""
    t0 = time.time()
    has_bv_aux: bool = sources["has_bv_aux"]
    aux_stops_path: Path | None = sources["aux_stops_path"]
    aux_chg_path: Path | None = sources["aux_chg_path"]
    proc_files: dict[tuple[int, int], Path] = sources["proc_files"]
    chg_files: dict[tuple[int, int], Path] = sources["chg_files"]
    plan_files: dict[tuple[int, int], Path] = sources["plan_files"]
    iris_files: list[Path] = sources["iris_files"]
    snap_paths: dict[str, Path] = sources["snapshot_paths"]
    dwd_weather: Path | None = sources["dwd_weather"]

    # 1. Weather hubs (optional)
    wx_hubs: list[tuple[Any, Any, Any]] = []
    if dwd_weather is not None and dwd_weather.exists():
        wx_hubs = con.execute(f"SELECT DISTINCT node_id, hub_lat, hub_lon FROM '{dwd_weather}'").fetchall()

    def nearest_wx(lat: float | None, lon: float | None) -> str:
        if not wx_hubs or lat is None or lon is None or math.isnan(lat) or math.isnan(lon):
            return "frankfurt"
        best_id = "frankfurt"
        best_d = float("inf")
        for nid, hlat, hlon in wx_hubs:
            d = haversine_km(lat, lon, float(hlat), float(hlon))
            if d < best_d:
                best_d = d
                best_id = str(nid)
        return best_id

    # 2. EVA -> coords + federal_state_code
    eva_coords: dict[str, tuple[float, float]] = {}
    eva_state: dict[str, str] = {}
    eva_names: dict[str, str] = {}

    if MOBILITHEK_STATIONS.exists():
        for eva_clean, sname, lat, lon in con.execute(
            f"SELECT ltrim(CAST(eva AS VARCHAR), '0'), FIRST(name), FIRST(lat), FIRST(lon) FROM '{MOBILITHEK_STATIONS}' WHERE eva IS NOT NULL GROUP BY 1"
        ).fetchall():
            if eva_clean:
                if lat is not None and lon is not None:
                    eva_coords[eva_clean] = (float(lat), float(lon))
                if sname:
                    eva_names[eva_clean] = str(sname)

    if DB_STATIONS_2026_11.exists():
        for eva_clean, sname, lat, lon, fcode in con.execute(
            f"SELECT ltrim(CAST(eva AS VARCHAR), '0'), FIRST(name), FIRST(lat), FIRST(lon), FIRST(federal_state_code) FROM '{DB_STATIONS_2026_11}' WHERE eva IS NOT NULL GROUP BY 1"
        ).fetchall():
            if eva_clean:
                if lat is not None and lon is not None:
                    eva_coords.setdefault(eva_clean, (float(lat), float(lon)))
                if fcode:
                    eva_state[eva_clean] = str(fcode)
                if sname:
                    eva_names.setdefault(eva_clean, str(sname))

    if STATIONS_CSV.exists():
        # Note: in trainline-eu stations.csv, `db_id` and `uic` are distinct (DB API / EVA lookups
        # must use `db_id`, not `uic`). Prefer `db_id` first here as coordinate fallback only.
        rows = con.execute(
            f"""
            SELECT latitude, longitude, db_id, uic
            FROM read_csv('{STATIONS_CSV}', delim=';', header=true, ignore_errors=true)
            WHERE latitude IS NOT NULL AND longitude IS NOT NULL
              AND (db_id IS NOT NULL OR uic IS NOT NULL)
            """
        ).fetchall()
        for lat_v, lon_v, db_id, uic in rows:
            for raw_k in (db_id, uic):
                key = str(raw_k or "").strip().lstrip("0")
                if key and key.startswith("80") and key not in eva_coords:
                    eva_coords[key] = (float(lat_v), float(lon_v))

    # Augment from snapshots & proc/aux sources
    pq_evas_parts: list[str] = []
    if proc_files:
        for p in proc_files.values():
            pq_evas_parts.append(
                f"SELECT ltrim(eva, '0') AS eva_clean, COALESCE(station_name, xml_station_name) AS sname, CAST(NULL AS DOUBLE) AS lat, CAST(NULL AS DOUBLE) AS lon FROM '{p}' WHERE eva IS NOT NULL"
            )
    if has_bv_aux and aux_stops_path is not None:
        pq_evas_parts.append(
            f"SELECT eva_clean, station_name AS sname, lat, lon FROM '{aux_stops_path}' WHERE eva_clean IS NOT NULL"
        )
    for k in ("train", "val", "test"):
        sp = snap_paths[k]
        if sp.exists() and pq.ParquetFile(sp).metadata.num_rows > 0:
            pq_evas_parts.append(
                f"SELECT ltrim(eva, '0') AS eva_clean, station_name AS sname, lat, lon FROM '{sp}' WHERE eva IS NOT NULL"
            )

    pq_evas = (
        con.execute(
            f"""
            SELECT eva_clean,
                   FIRST(sname) FILTER (WHERE sname IS NOT NULL AND sname != '') AS sname,
                   FIRST(lat) FILTER (WHERE lat IS NOT NULL) AS lat,
                   FIRST(lon) FILTER (WHERE lon IS NOT NULL) AS lon
            FROM ({' UNION ALL '.join(pq_evas_parts)})
            GROUP BY 1
            """
        ).fetchall()
        if pq_evas_parts
        else []
    )

    key_coords: dict[str, tuple[float, float]] = {}
    key_state: dict[str, str] = {}
    eva_raw_rows = []
    seen_evas: set[str] = set()
    for eva_clean, sname, r_lat, r_lon in pq_evas:
        if not eva_clean:
            continue
        seen_evas.add(eva_clean)
        eff_name = sname or eva_names.get(eva_clean, "")
        skey = norm_station(eff_name) if eff_name else f"eva_{eva_clean}"
        coords = eva_coords.get(eva_clean) or ((float(r_lat), float(r_lon)) if r_lat is not None and r_lon is not None else None)
        fcode = eva_state.get(eva_clean)
        if coords and skey and skey not in key_coords:
            key_coords[skey] = coords
        if fcode and skey and skey not in key_state:
            key_state[skey] = fcode
        eva_raw_rows.append((eva_clean, skey, coords[0] if coords else None, coords[1] if coords else None, fcode))

    # Also include static ref EVAs not yet seen
    for eva_clean, coords in eva_coords.items():
        if eva_clean not in seen_evas:
            sname = eva_names.get(eva_clean, "")
            skey = norm_station(sname) if sname else f"eva_{eva_clean}"
            fcode = eva_state.get(eva_clean)
            if skey and skey not in key_coords:
                key_coords[skey] = coords
            if fcode and skey and skey not in key_state:
                key_state[skey] = fcode
            eva_raw_rows.append((eva_clean, skey, coords[0], coords[1], fcode))

    final_eva_rows = []
    sk_geo_rows: dict[str, tuple[float, float, str, str]] = {}
    for eva_clean, skey, lat, lon, fcode in eva_raw_rows:
        if lat is None and skey in key_coords:
            lat, lon = key_coords[skey]
        if fcode is None and skey in key_state:
            fcode = key_state[skey]
        wx_id = nearest_wx(lat, lon)
        final_eva_rows.append((eva_clean, skey, lat, lon, wx_id, fcode or ""))
        if skey and skey not in sk_geo_rows and lat is not None:
            sk_geo_rows[skey] = (lat, lon, wx_id, fcode or "")

    if final_eva_rows:
        cols = list(zip(*final_eva_rows))
        eva_tbl = pa.table(
            {
                "eva_clean": pa.array(cols[0], type=pa.string()),
                "station_key": pa.array(cols[1], type=pa.string()),
                "lat": pa.array(cols[2], type=pa.float64()),
                "lon": pa.array(cols[3], type=pa.float64()),
                "wx_node_id": pa.array(cols[4], type=pa.string()),
                "federal_state_code": pa.array(cols[5], type=pa.string()),
            }
        )
        con.register("_tmp_ref_eva_v5", eva_tbl)
        con.execute("CREATE OR REPLACE TEMP TABLE ref_eva AS SELECT * FROM _tmp_ref_eva_v5")
        con.unregister("_tmp_ref_eva_v5")
    else:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE ref_eva (eva_clean VARCHAR, station_key VARCHAR, lat DOUBLE, lon DOUBLE, wx_node_id VARCHAR, federal_state_code VARCHAR)"
        )

    if sk_geo_rows:
        sk_list = [(k, v[0], v[1], v[2], v[3]) for k, v in sk_geo_rows.items()]
        scols = list(zip(*sk_list))
        sk_tbl = pa.table(
            {
                "station_key": pa.array(scols[0], type=pa.string()),
                "lat": pa.array(scols[1], type=pa.float64()),
                "lon": pa.array(scols[2], type=pa.float64()),
                "wx_node_id": pa.array(scols[3], type=pa.string()),
                "federal_state_code": pa.array(scols[4], type=pa.string()),
            }
        )
        con.register("_tmp_ref_sk_v5", sk_tbl)
        con.execute("CREATE OR REPLACE TEMP TABLE ref_sk_geo AS SELECT * FROM _tmp_ref_sk_v5")
        con.unregister("_tmp_ref_sk_v5")
    else:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE ref_sk_geo (station_key VARCHAR, lat DOUBLE, lon DOUBLE, wx_node_id VARCHAR, federal_state_code VARCHAR)"
        )

    # 3. Calendar & Cross-border reference tables
    _load_calendar_ferien_tables_v5(con, sources["min_date"], sources["max_date"])
    if CROSS_BORDER_JSON.exists():
        cb_info = _load_cross_border_tables(con)
    else:
        con.execute("CREATE OR REPLACE TEMP TABLE ref_foreign_station (station_key VARCHAR, country_idx TINYINT)")
        con.execute("CREATE OR REPLACE TEMP TABLE ref_kopfbahnhof (station_key VARCHAR)")
        con.execute("CREATE OR REPLACE TEMP TABLE ref_pofalla_station (station_key VARCHAR)")
        cb_info = {"country_vocab": ["DE"], "foreign_map": {}, "kopf_keys": set(), "pofalla_keys": set()}

    # 4. Weather
    if dwd_weather is not None and dwd_weather.exists():
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE ref_weather AS
            SELECT
                node_id AS wx_node_id,
                timezone('UTC', timestamp_utc) AS weather_ts_utc,
                CAST(ANY_VALUE(temp_c) AS FLOAT) AS wx_temp_c,
                CAST(ANY_VALUE(wind_gust_kmh) AS FLOAT) AS wx_wind_gust_kmh,
                CAST(ANY_VALUE(wind_speed_kmh) AS FLOAT) AS wx_wind_speed_kmh,
                CAST(ANY_VALUE(precip_mm) AS FLOAT) AS wx_precip_mm,
                CAST(MAX(CASE WHEN condition IN ('snow', 'sleet', 'hail')
                            OR COALESCE(snow_proxy, 0.0) > 0.0
                            OR COALESCE(is_freezing_precip, false)
                          THEN 1 ELSE 0 END) AS TINYINT) AS wx_snow_flag
            FROM '{dwd_weather}'
            GROUP BY 1, 2
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE ref_weather (
                wx_node_id VARCHAR, weather_ts_utc TIMESTAMP,
                wx_temp_c FLOAT, wx_wind_gust_kmh FLOAT, wx_wind_speed_kmh FLOAT,
                wx_precip_mm FLOAT, wx_snow_flag TINYINT
            )
            """
        )

    # 5. Corridor topology
    if CORRIDOR_TOPO.exists():
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE ref_corridor_seg AS
            SELECT
                from_station_key,
                to_station_key,
                CAST(ARG_MAX(tracks, n_daily_runs) AS FLOAT) AS seg_tracks,
                CAST(ARG_MAX(CAST(single_track_proxy AS TINYINT), n_daily_runs) AS TINYINT) AS seg_single_track,
                CAST(ARG_MAX(CAST(has_passing_loop AS TINYINT), n_daily_runs) AS TINYINT) AS seg_has_passing_loop,
                CAST(ARG_MAX(CAST(has_nonstop_overtaking_traffic AS TINYINT), n_daily_runs) AS TINYINT) AS seg_has_nonstop_overtaking,
                CAST(ARG_MAX(CAST(is_highspeed_nbs AS TINYINT), n_daily_runs) AS TINYINT) AS seg_is_nbs,
                CAST(ARG_MAX(CAST(has_mixed_traffic AS TINYINT), n_daily_runs) AS TINYINT) AS seg_has_mixed_traffic,
                CAST(ARG_MAX(sched_reserve_min, n_daily_runs) AS FLOAT) AS seg_sched_reserve_min,
                CAST(ARG_MAX(sched_reserve_pct, n_daily_runs) AS FLOAT) AS seg_sched_reserve_pct,
                CAST(ARG_MAX(haversine_km, n_daily_runs) AS FLOAT) AS seg_haversine_km,
                CAST(ARG_MAX(maxspeed, n_daily_runs) AS FLOAT) AS seg_maxspeed
            FROM '{CORRIDOR_TOPO}'
            WHERE from_station_key IS NOT NULL AND to_station_key IS NOT NULL
            GROUP BY 1, 2
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE ref_corridor_hub AS
            SELECT
                to_station_key AS station_key,
                CAST(MAX(to_in_deg) AS SMALLINT) AS hub_in_deg,
                CAST(MAX(to_out_deg) AS SMALLINT) AS hub_out_deg,
                CAST(MAX(to_n_platforms) AS SMALLINT) AS hub_n_platforms,
                CAST(MAX(CAST(to_has_sbahn_and_fv AS TINYINT)) AS TINYINT) AS hub_has_sbahn_and_fv,
                CAST(AVG(tracks) AS FLOAT) AS fb_tracks,
                CAST(CASE WHEN AVG(CAST(single_track_proxy AS DOUBLE)) >= 0.5 THEN 1 ELSE 0 END AS TINYINT) AS fb_single_track,
                CAST(MAX(CAST(has_passing_loop AS TINYINT)) AS TINYINT) AS fb_has_passing_loop,
                CAST(MAX(CAST(has_nonstop_overtaking_traffic AS TINYINT)) AS TINYINT) AS fb_has_nonstop_overtaking,
                CAST(MAX(CAST(is_highspeed_nbs AS TINYINT)) AS TINYINT) AS fb_is_nbs,
                CAST(MAX(CAST(has_mixed_traffic AS TINYINT)) AS TINYINT) AS fb_has_mixed_traffic,
                CAST(AVG(sched_reserve_min) AS FLOAT) AS fb_sched_reserve_min,
                CAST(AVG(sched_reserve_pct) AS FLOAT) AS fb_sched_reserve_pct,
                CAST(AVG(haversine_km) AS FLOAT) AS fb_haversine_km,
                CAST(AVG(maxspeed) AS FLOAT) AS fb_maxspeed
            FROM '{CORRIDOR_TOPO}'
            WHERE to_station_key IS NOT NULL
            GROUP BY 1
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE ref_corridor_seg (
                from_station_key VARCHAR, to_station_key VARCHAR,
                seg_tracks FLOAT, seg_single_track TINYINT, seg_has_passing_loop TINYINT,
                seg_has_nonstop_overtaking TINYINT, seg_is_nbs TINYINT, seg_has_mixed_traffic TINYINT,
                seg_sched_reserve_min FLOAT, seg_sched_reserve_pct FLOAT,
                seg_haversine_km FLOAT, seg_maxspeed FLOAT
            )
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE ref_corridor_hub (
                station_key VARCHAR, hub_in_deg SMALLINT, hub_out_deg SMALLINT,
                hub_n_platforms SMALLINT, hub_has_sbahn_and_fv TINYINT,
                fb_tracks FLOAT, fb_single_track TINYINT, fb_has_passing_loop TINYINT,
                fb_has_nonstop_overtaking TINYINT, fb_is_nbs TINYINT, fb_has_mixed_traffic TINYINT,
                fb_sched_reserve_min FLOAT, fb_sched_reserve_pct FLOAT,
                fb_haversine_km FLOAT, fb_maxspeed FLOAT
            )
            """
        )

    # 6. Historical priors fallback (for transfers_test & sample_routes_test leg enrichment)
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE sep_cat_prior AS
        SELECT * FROM (
            VALUES
                ('ICE', 4.5::FLOAT, 0.25::FLOAT, 0.03::FLOAT),
                ('IC',  4.0::FLOAT, 0.22::FLOAT, 0.03::FLOAT),
                ('RE',  1.8::FLOAT, 0.10::FLOAT, 0.02::FLOAT),
                ('RB',  1.5::FLOAT, 0.08::FLOAT, 0.02::FLOAT),
                ('S',   1.2::FLOAT, 0.06::FLOAT, 0.02::FLOAT),
                ('OTHER', 1.5::FLOAT, 0.08::FLOAT, 0.02::FLOAT)
        ) t(train_cat, cat_mean_delay, cat_gt6_rate, cat_cancel_rate)
        """
    )
    if has_bv_aux and aux_stops_path is not None:
        max_tr_str = sources["max_train_date"].isoformat()
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE ref_sep_priors AS
            WITH st AS (
                SELECT
                    station_key,
                    train_cat,
                    COUNT(*) AS n_tot,
                    SUM(CASE WHEN NOT arr_canceled THEN 1 ELSE 0 END) AS n_noncan,
                    AVG(CASE WHEN NOT arr_canceled
                             THEN COALESCE(arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0) END) AS emp_mean_delay,
                    AVG(CASE WHEN NOT arr_canceled
                             THEN CASE WHEN COALESCE(arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0) > 6.0
                                       THEN 1.0 ELSE 0.0 END END) AS emp_gt6_rate,
                    AVG(CAST(arr_canceled AS DOUBLE)) AS emp_cancel_rate
                FROM '{aux_stops_path}'
                WHERE arr_plan_local <= TIMESTAMP '{max_tr_str} 23:59:59'
                  AND arr_plan_utc IS NOT NULL
                GROUP BY 1, 2
            )
            SELECT
                st.station_key, st.train_cat,
                CAST((COALESCE(st.n_noncan, 0) * COALESCE(st.emp_mean_delay, c.cat_mean_delay) + 20.0 * c.cat_mean_delay) / (COALESCE(st.n_noncan, 0) + 20.0) AS FLOAT) AS hist_sep_mean_delay,
                CAST((COALESCE(st.n_noncan, 0) * COALESCE(st.emp_gt6_rate, c.cat_gt6_rate) + 20.0 * c.cat_gt6_rate) / (COALESCE(st.n_noncan, 0) + 20.0) AS FLOAT) AS hist_sep_gt6_rate,
                CAST((st.n_tot * st.emp_cancel_rate + 20.0 * c.cat_cancel_rate) / (st.n_tot + 20.0) AS FLOAT) AS hist_sep_cancel_rate
            FROM st JOIN sep_cat_prior c ON st.train_cat = c.train_cat
            """
        )
    else:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE ref_sep_priors (station_key VARCHAR, train_cat VARCHAR, hist_sep_mean_delay FLOAT, hist_sep_gt6_rate FLOAT, hist_sep_cancel_rate FLOAT)"
        )

    # 7. Train-only owner vocab & line recovery slopes
    train_sp = snap_paths["train"]
    owners = (
        [
            r[0]
            for r in con.execute(
                f"SELECT DISTINCT train_owner FROM '{train_sp}' WHERE train_owner IS NOT NULL AND train_owner != '' ORDER BY 1"
            ).fetchall()
        ]
        if train_sp.exists()
        else []
    )
    owner_vocab = ["__UNK__"] + owners
    con.execute("CREATE OR REPLACE TEMP TABLE ref_owner_vocab (train_owner VARCHAR, owner_idx SMALLINT)")
    con.executemany("INSERT INTO ref_owner_vocab VALUES (?, ?)", [(name, idx) for idx, name in enumerate(owner_vocab)])

    cat_rec = eb_model.get("cat_avg_recovery_per_stop", {})
    line_rec = eb_model.get("line_avg_recovery_per_stop", {})
    con.execute("CREATE OR REPLACE TEMP TABLE ref_cat_recovery (train_cat VARCHAR, cat_rec FLOAT)")
    if cat_rec:
        con.executemany("INSERT INTO ref_cat_recovery VALUES (?, ?)", [(k, float(v)) for k, v in cat_rec.items()])
    con.execute("CREATE OR REPLACE TEMP TABLE ref_line_recovery (train_cat VARCHAR, line_clean VARCHAR, line_rec FLOAT)")
    line_rec_rows = [(k.split("|", 1)[0], k.split("|", 1)[1], float(v)) for k, v in line_rec.items()]
    if line_rec_rows:
        con.executemany("INSERT INTO ref_line_recovery VALUES (?, ?, ?)", line_rec_rows)

    # 8. Owner fallbacks & planned stop metadata
    owner_line_path = tmp_dir / "_owner_line_v5.parquet"
    owner_num_path = tmp_dir / "_owner_num_v5.parquet"
    plan_stop_meta_path = tmp_dir / "_plan_stop_meta_v5.parquet"

    if plan_files:
        max_train_ts = f"TIMESTAMP '{sources['max_train_date'].isoformat()} 22:59:59'"
        plan_owner_parts = [
            f"SELECT train_type, arrival_line_number, departure_line_number, train_owner FROM '{p}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp <= {max_train_ts}"
            for p in plan_files.values()
        ]
        plan_num_parts = [
            f"SELECT train_type, train_number, train_owner FROM '{p}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp <= {max_train_ts}"
            for p in plan_files.values()
        ]
        con.execute(
            f"COPY (SELECT train_type, UPPER(REGEXP_REPLACE(COALESCE(arrival_line_number, departure_line_number, ''), '\\s+', '', 'g')) AS line_clean, MODE(train_owner) AS train_owner FROM ({' UNION ALL '.join(plan_owner_parts)}) WHERE COALESCE(arrival_line_number, departure_line_number, '') != '' GROUP BY 1, 2) TO '{owner_line_path}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.execute(
            f"COPY (SELECT train_type, train_number, MODE(train_owner) AS train_owner FROM ({' UNION ALL '.join(plan_num_parts)}) WHERE train_number IS NOT NULL GROUP BY 1, 2) TO '{owner_num_path}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        plan_all_union = " UNION ALL ".join(
            f"SELECT id, arrival_planned_platform, departure_planned_platform, arrival_wings, departure_wings, arrival_planned_distant_endpoint, departure_planned_distant_endpoint, arrival_planned_path[1] AS arr_origin_raw, departure_planned_path[len(departure_planned_path)] AS dep_dest_raw FROM '{p}' WHERE train_type != 'Bus' AND id IS NOT NULL"
            for p in plan_files.values()
        )
        con.execute(
            f"""
            COPY (
                SELECT id,
                       ANY_VALUE(arrival_planned_platform) FILTER (WHERE arrival_planned_platform IS NOT NULL) AS arr_plan_plat,
                       ANY_VALUE(departure_planned_platform) FILTER (WHERE departure_planned_platform IS NOT NULL) AS dep_plan_plat,
                       ANY_VALUE(split_part(COALESCE(arrival_wings, departure_wings), '|', 1)) FILTER (WHERE arrival_wings IS NOT NULL OR departure_wings IS NOT NULL) AS wing_partner_rid,
                       ANY_VALUE(COALESCE(arrival_planned_distant_endpoint, arr_origin_raw)) FILTER (WHERE COALESCE(arrival_planned_distant_endpoint, arr_origin_raw) IS NOT NULL) AS plan_origin_station,
                       ANY_VALUE(COALESCE(departure_planned_distant_endpoint, dep_dest_raw)) FILTER (WHERE COALESCE(departure_planned_distant_endpoint, dep_dest_raw) IS NOT NULL) AS plan_dest_station
                FROM ({plan_all_union})
                GROUP BY 1
            ) TO '{plan_stop_meta_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    else:
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS line_clean, CAST(NULL AS VARCHAR) AS train_owner WHERE false) TO '{owner_line_path}' (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS train_number, CAST(NULL AS VARCHAR) AS train_owner WHERE false) TO '{owner_num_path}' (FORMAT PARQUET)")
        if has_bv_aux and aux_stops_path is not None:
            con.execute(
                f"""
                COPY (
                    SELECT id,
                           CAST(plat_sched AS VARCHAR) AS arr_plan_plat,
                           CAST(plat_sched AS VARCHAR) AS dep_plan_plat,
                           CAST(NULL AS VARCHAR) AS wing_partner_rid,
                           CAST(NULL AS VARCHAR) AS plan_origin_station,
                           CAST(NULL AS VARCHAR) AS plan_dest_station
                    FROM '{aux_stops_path}'
                    WHERE id IS NOT NULL AND plat_sched IS NOT NULL
                ) TO '{plan_stop_meta_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
        else:
            con.execute(
                f"COPY (SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS VARCHAR) AS arr_plan_plat, CAST(NULL AS VARCHAR) AS dep_plan_plat, CAST(NULL AS VARCHAR) AS wing_partner_rid, CAST(NULL AS VARCHAR) AS plan_origin_station, CAST(NULL AS VARCHAR) AS plan_dest_station WHERE false) TO '{plan_stop_meta_path}' (FORMAT PARQUET)"
            )

    con.execute("CREATE OR REPLACE TEMP TABLE ref_ep_cb (raw_name VARCHAR, cb_country_idx TINYINT, is_pofalla_ep TINYINT)")
    if proc_files or plan_files:
        distinct_ep = con.execute(
            f"""
            SELECT DISTINCT s FROM (
                SELECT plan_origin_station AS s FROM '{plan_stop_meta_path}' WHERE plan_origin_station IS NOT NULL
                UNION ALL
                SELECT plan_dest_station AS s FROM '{plan_stop_meta_path}' WHERE plan_dest_station IS NOT NULL
                {('UNION ALL ' + ' UNION ALL '.join(f"SELECT DISTINCT final_destination_station AS s FROM '{p}' WHERE final_destination_station IS NOT NULL" for p in proc_files.values())) if proc_files else ''}
            )
            """
        ).fetchall()
        vocab = cb_info["country_vocab"]
        cc_to_idx = {cc: i for i, cc in enumerate(vocab)}
        foreign_map = cb_info["foreign_map"]
        pofalla_keys = cb_info["pofalla_keys"]
        ep_rows = []
        for (raw_s,) in distinct_ep:
            sk = norm_station(raw_s)
            cc = foreign_map.get(sk)
            c_idx = int(cc_to_idx.get(cc, 0)) if cc else 0
            is_pof = 1 if sk in pofalla_keys else 0
            if c_idx > 0 or is_pof:
                ep_rows.append((raw_s, c_idx, is_pof))
        if ep_rows:
            con.executemany("INSERT INTO ref_ep_cb VALUES (?, ?, ?)", ep_rows)

    # 9. Sparse change-platform + sparse cancel-status timelines
    chg_plat_path = tmp_dir / "_chg_platforms_v5.parquet"
    chg_cancel_path = tmp_dir / "_chg_cancels_v5.parquet"
    if chg_files:
        chg_plat_union = " UNION ALL ".join(
            f"SELECT id, snapshot_timestamp AS ris_ts_utc, arrival_change_platform, departure_change_platform FROM '{p}' WHERE arrival_change_platform IS NOT NULL OR departure_change_platform IS NOT NULL"
            for p in chg_files.values()
        )
        con.execute(f"COPY (SELECT id, ris_ts_utc, arrival_change_platform, departure_change_platform FROM ({chg_plat_union})) TO '{chg_plat_path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        chg_can_union = " UNION ALL ".join(
            f"SELECT id, snapshot_timestamp AS ris_ts_utc, arrival_change_status, departure_change_status FROM '{p}' WHERE arrival_change_status IS NOT NULL OR departure_change_status IS NOT NULL"
            for p in chg_files.values()
        )
        con.execute(
            f"""
            COPY (
                WITH all_st AS ({chg_can_union}),
                ever_c AS (SELECT DISTINCT id FROM all_st WHERE arrival_change_status = 'c' OR departure_change_status = 'c')
                SELECT a.id, a.ris_ts_utc, a.arrival_change_status, a.departure_change_status
                FROM all_st a JOIN ever_c ec ON a.id = ec.id
            ) TO '{chg_cancel_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    elif aux_chg_path is not None:
        con.execute(
            f"""
            COPY (
                WITH ever_p AS (SELECT DISTINCT id FROM '{aux_chg_path}' WHERE plat_changed = 1)
                SELECT a.id, a.ris_ts_utc,
                       MAX(CASE WHEN a.is_arrival THEN CAST(a.plat_real AS VARCHAR) END) AS arrival_change_platform,
                       MAX(CASE WHEN NOT a.is_arrival THEN CAST(a.plat_real AS VARCHAR) END) AS departure_change_platform
                FROM '{aux_chg_path}' a
                JOIN ever_p ep ON a.id = ep.id
                GROUP BY 1, 2
            ) TO '{chg_plat_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.execute(
            f"""
            COPY (
                WITH ever_c AS (SELECT DISTINCT id FROM '{aux_chg_path}' WHERE is_cancelled)
                SELECT a.id, a.ris_ts_utc,
                       MAX(CASE WHEN a.is_arrival THEN CASE WHEN a.is_cancelled THEN 'c' ELSE 'p' END END) AS arrival_change_status,
                       MAX(CASE WHEN NOT a.is_arrival THEN CASE WHEN a.is_cancelled THEN 'c' ELSE 'p' END END) AS departure_change_status
                FROM '{aux_chg_path}' a
                JOIN ever_c ec ON a.id = ec.id
                GROUP BY 1, 2
            ) TO '{chg_cancel_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    else:
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS TIMESTAMP) AS ris_ts_utc, CAST(NULL AS VARCHAR) AS arrival_change_platform, CAST(NULL AS VARCHAR) AS departure_change_platform WHERE false) TO '{chg_plat_path}' (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS TIMESTAMP) AS ris_ts_utc, CAST(NULL AS VARCHAR) AS arrival_change_status, CAST(NULL AS VARCHAR) AS departure_change_status WHERE false) TO '{chg_cancel_path}' (FORMAT PARQUET)")

    # 10. Hourly rolling delay/cancel buckets + daily (eva, train_number) cancel buckets
    roll_line_path = tmp_dir / "_roll_hourly_line_v5.parquet"
    roll_cat_path = tmp_dir / "_roll_hourly_cat_v5.parquet"
    eva_tn_daily_path = tmp_dir / "_eva_tn_daily_v5.parquet"

    if has_bv_aux and aux_stops_path is not None:
        con.execute(
            f"""
            COPY (
                WITH ev AS (
                    SELECT
                        COALESCE(station_key, '') AS station_key,
                        train_cat,
                        line_clean,
                        arr_canceled AS arr_can,
                        arr_plan_utc,
                        arr_act_utc,
                        arr_final_update_ts_utc,
                        COALESCE(arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0) AS arr_d
                    FROM '{aux_stops_path}'
                    WHERE COALESCE(station_key, '') != '' AND arr_plan_utc IS NOT NULL
                )
                SELECT
                    station_key,
                    train_cat,
                    line_clean,
                    CAST(FLOOR(EPOCH(GREATEST(CASE WHEN arr_can THEN arr_plan_utc ELSE arr_act_utc END, COALESCE(arr_final_update_ts_utc, arr_act_utc))) / 3600.0) AS BIGINT) AS hour_ep,
                    CAST(SUM(CASE WHEN NOT arr_can THEN GREATEST(-15.0, LEAST(240.0, arr_d)) ELSE 0.0 END) AS DOUBLE) AS sum_delay,
                    CAST(SUM(CASE WHEN NOT arr_can THEN 1 ELSE 0 END) AS INTEGER) AS n_obs,
                    CAST(SUM(CASE WHEN arr_can THEN 1 ELSE 0 END) AS INTEGER) AS sum_cancel,
                    CAST(COUNT(*) AS INTEGER) AS n_tot
                FROM ev
                GROUP BY 1, 2, 3, 4
            ) TO '{roll_line_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.execute(
            f"COPY (SELECT station_key, train_cat, hour_ep, SUM(sum_delay) AS sum_delay, SUM(n_obs) AS n_obs, SUM(sum_cancel) AS sum_cancel, SUM(n_tot) AS n_tot FROM '{roll_line_path}' GROUP BY 1, 2, 3) TO '{roll_cat_path}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    eva_clean,
                    COALESCE(train_number, '') AS train_number,
                    CAST(FLOOR(EPOCH(GREATEST(
                        COALESCE(arr_plan_utc, dep_plan_utc),
                        COALESCE(arr_final_update_ts_utc, dep_final_update_ts_utc, arr_plan_utc, dep_plan_utc)
                    )) / 86400.0) AS BIGINT) AS day_ep,
                    CAST(SUM(CASE WHEN arr_canceled OR dep_canceled THEN 1 ELSE 0 END) AS INTEGER) AS n_can,
                    CAST(COUNT(*) AS INTEGER) AS n_tot
                FROM '{aux_stops_path}'
                WHERE eva_clean IS NOT NULL AND COALESCE(train_number, '') != ''
                  AND (arr_plan_utc IS NOT NULL OR dep_plan_utc IS NOT NULL)
                GROUP BY 1, 2, 3
            ) TO '{eva_tn_daily_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    elif proc_files:
        proc_roll_union = " UNION ALL ".join(
            f"SELECT eva, train_type, line_number, COALESCE(train_number, '') AS train_number, arrival_planned_time, arrival_change_time, arrival_is_canceled, departure_planned_time, departure_is_canceled FROM '{p}' WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false) AND (arrival_planned_time IS NOT NULL OR departure_planned_time IS NOT NULL)"
            for p in proc_files.values()
        )
        con.execute(
            f"""
            COPY (
                WITH ev AS (
                    SELECT COALESCE(e.station_key, '') AS station_key,
                           {map_train_cat_sql('p.train_type')} AS train_cat,
                           UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
                           COALESCE(p.arrival_is_canceled, false) AS arr_can,
                           timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                           timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc
                    FROM ({proc_roll_union}) p
                    LEFT JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
                    WHERE COALESCE(e.station_key, '') != '' AND p.arrival_planned_time IS NOT NULL
                )
                SELECT station_key, train_cat, line_clean,
                       CAST(FLOOR(EPOCH(CASE WHEN arr_can THEN arr_plan_utc ELSE arr_act_utc END) / 3600.0) AS BIGINT) AS hour_ep,
                       CAST(SUM(CASE WHEN NOT arr_can THEN GREATEST(-15.0, LEAST(240.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0)) ELSE 0.0 END) AS DOUBLE) AS sum_delay,
                       CAST(SUM(CASE WHEN NOT arr_can THEN 1 ELSE 0 END) AS INTEGER) AS n_obs,
                       CAST(SUM(CASE WHEN arr_can THEN 1 ELSE 0 END) AS INTEGER) AS sum_cancel,
                       CAST(COUNT(*) AS INTEGER) AS n_tot
                FROM ev GROUP BY 1, 2, 3, 4
            ) TO '{roll_line_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.execute(
            f"COPY (SELECT station_key, train_cat, hour_ep, SUM(sum_delay) AS sum_delay, SUM(n_obs) AS n_obs, SUM(sum_cancel) AS sum_cancel, SUM(n_tot) AS n_tot FROM '{roll_line_path}' GROUP BY 1, 2, 3) TO '{roll_cat_path}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.execute(
            f"""
            COPY (
                SELECT ltrim(eva, '0') AS eva_clean, train_number,
                       CAST(FLOOR(EPOCH(timezone('UTC', timezone('Europe/Berlin', COALESCE(arrival_planned_time, departure_planned_time)))) / 86400.0) AS BIGINT) AS day_ep,
                       CAST(SUM(CASE WHEN COALESCE(arrival_is_canceled, false) OR COALESCE(departure_is_canceled, false) THEN 1 ELSE 0 END) AS INTEGER) AS n_can,
                       CAST(COUNT(*) AS INTEGER) AS n_tot
                FROM ({proc_roll_union})
                WHERE eva IS NOT NULL AND train_number != ''
                GROUP BY 1, 2, 3
            ) TO '{eva_tn_daily_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    else:
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS station_key, CAST(NULL AS VARCHAR) AS train_cat, CAST(NULL AS VARCHAR) AS line_clean, 0::BIGINT AS hour_ep, 0.0::DOUBLE AS sum_delay, 0::INTEGER AS n_obs, 0::INTEGER AS sum_cancel, 0::INTEGER AS n_tot WHERE false) TO '{roll_line_path}' (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS station_key, CAST(NULL AS VARCHAR) AS train_cat, 0::BIGINT AS hour_ep, 0.0::DOUBLE AS sum_delay, 0::INTEGER AS n_obs, 0::INTEGER AS sum_cancel, 0::INTEGER AS n_tot WHERE false) TO '{roll_cat_path}' (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS eva_clean, CAST(NULL AS VARCHAR) AS train_number, 0::BIGINT AS day_ep, 0::INTEGER AS n_can, 0::INTEGER AS n_tot WHERE false) TO '{eva_tn_daily_path}' (FORMAT PARQUET)")

    # 11. Planned ride geometry, adjacency, endpoints & Umlauf (strictly static planned attributes)
    ride_geom_glob = str(tmp_dir / "_ride_geom_b*.parquet")
    ride_adj_glob = str(tmp_dir / "_ride_adj_b*.parquet")
    ride_meta_glob = str(tmp_dir / "_ride_meta_b*.parquet")
    ride_ends_glob = str(tmp_dir / "_ride_ends_b*.parquet")
    umlauf_path = tmp_dir / "_umlauf_chains_v5.parquet"

    has_planned_src = (has_bv_aux and aux_stops_path is not None) or bool(proc_files)
    if has_planned_src:
        planned_raw_path = tmp_dir / "_planned_raw_v5.parquet"
        if has_bv_aux and aux_stops_path is not None:
            con.execute(
                f"""
                COPY (
                    SELECT
                        p.rid,
                        p.seq,
                        CAST(abs(hash(p.rid)) % 4 AS TINYINT) AS rid_bkt,
                        p.id,
                        COALESCE(p.station_key, e.station_key) AS station_key,
                        COALESCE(p.lat, e.lat) AS lat,
                        COALESCE(p.lon, e.lon) AS lon,
                        p.train_cat,
                        p.train_type,
                        p.line_clean,
                        COALESCE(p.train_number, '') AS train_number,
                        COALESCE(p.train_owner, '') AS train_owner,
                        CAST(NULL AS VARCHAR) AS final_destination_station,
                        p.arr_plan_utc,
                        p.dep_plan_utc,
                        COALESCE(
                            CASE WHEN p.arr_plan_utc IS NOT NULL AND p.dep_plan_utc IS NOT NULL
                                 THEN CAST(EXTRACT(EPOCH FROM (p.dep_plan_utc - p.arr_plan_utc)) / 60.0 AS FLOAT) END,
                            CASE WHEN p.dwell_time_schedule IS NOT NULL THEN CAST(p.dwell_time_schedule AS FLOAT) / 60.0 END,
                            0.0::FLOAT
                        ) AS dwell_sched_min
                    FROM '{aux_stops_path}' p
                    LEFT JOIN ref_eva e ON p.eva_clean = e.eva_clean
                ) TO '{planned_raw_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
        else:
            proc_plan_union = " UNION ALL ".join(
                f"SELECT id, eva, train_type, line_number, train_number, train_line_station_num, final_destination_station, arrival_planned_time, departure_planned_time FROM '{p}' WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false) AND id IS NOT NULL AND train_line_station_num IS NOT NULL"
                for p in proc_files.values()
            )
            con.execute(
                f"""
                COPY (
                    SELECT
                        regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                        CAST(p.train_line_station_num AS INTEGER) AS seq,
                        CAST(abs(hash(regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1))) % 4 AS TINYINT) AS rid_bkt,
                        p.id, e.station_key, e.lat, e.lon,
                        {map_train_cat_sql('p.train_type')} AS train_cat,
                        p.train_type,
                        UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
                        COALESCE(p.train_number, '') AS train_number,
                        '' AS train_owner,
                        p.final_destination_station,
                        timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                        timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
                        CAST(EXTRACT(EPOCH FROM (p.departure_planned_time - p.arrival_planned_time)) / 60.0 AS FLOAT) AS dwell_sched_min
                    FROM ({proc_plan_union}) p
                    JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
                ) TO '{planned_raw_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )

        for bkt in range(4):
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _bkt_stops AS
                SELECT rid, seq,
                       ANY_VALUE(id) AS id, ANY_VALUE(station_key) AS station_key,
                       ANY_VALUE(lat) AS lat, ANY_VALUE(lon) AS lon,
                       ANY_VALUE(train_cat) AS train_cat, ANY_VALUE(train_type) AS train_type,
                       ANY_VALUE(line_clean) AS line_clean, ANY_VALUE(train_number) AS train_number,
                       ANY_VALUE(train_owner) AS train_owner,
                       ANY_VALUE(final_destination_station) AS final_dest,
                       ANY_VALUE(arr_plan_utc) AS arr_plan_utc, ANY_VALUE(dep_plan_utc) AS dep_plan_utc,
                       ANY_VALUE(dwell_sched_min) AS dwell_sched_min
                FROM '{planned_raw_path}' WHERE rid_bkt = {bkt} GROUP BY 1, 2
                """
            )
            con.execute(
                f"""
                COPY (
                    WITH with_prev AS (
                        SELECT rid, seq, id, lat, lon, dwell_sched_min, arr_plan_utc, dep_plan_utc,
                               LAG(lat) OVER (PARTITION BY rid ORDER BY seq) AS prev_lat,
                               LAG(lon) OVER (PARTITION BY rid ORDER BY seq) AS prev_lon,
                               LEAD(lat) OVER (PARTITION BY rid ORDER BY seq) AS next_lat,
                               LEAD(lon) OVER (PARTITION BY rid ORDER BY seq) AS next_lon,
                               LEAD(arr_plan_utc) OVER (PARTITION BY rid ORDER BY seq) AS next_arr_plan_utc
                        FROM _bkt_stops
                    ),
                    step_dist AS (
                        SELECT rid, seq, id, arr_plan_utc, dep_plan_utc, next_arr_plan_utc,
                               CAST(lat AS DOUBLE) AS lat, CAST(lon AS DOUBLE) AS lon,
                               CAST(COALESCE(dwell_sched_min, 0.0) AS FLOAT) AS dwell_sched_min,
                               CASE WHEN prev_lat IS NOT NULL AND lat IS NOT NULL THEN
                                   2.0 * 6371.0 * ASIN(SQRT(LEAST(1.0,
                                       POWER(SIN(RADIANS(lat - prev_lat) / 2.0), 2)
                                       + COS(RADIANS(prev_lat)) * COS(RADIANS(lat)) * POWER(SIN(RADIANS(lon - prev_lon) / 2.0), 2)
                                   )))
                               ELSE 0.0 END AS step_km,
                               CASE
                                   WHEN prev_lat IS NOT NULL AND lat IS NOT NULL AND (lat != prev_lat OR lon != prev_lon) THEN
                                       (DEGREES(ATAN2(SIN(RADIANS(lon - prev_lon)) * COS(RADIANS(lat)), COS(RADIANS(prev_lat)) * SIN(RADIANS(lat)) - SIN(RADIANS(prev_lat)) * COS(RADIANS(lat)) * COS(RADIANS(lon - prev_lon)))) + 360.0) % 360.0
                                   WHEN next_lat IS NOT NULL AND lat IS NOT NULL AND (next_lat != lat OR next_lon != lon) THEN
                                       (DEGREES(ATAN2(SIN(RADIANS(next_lon - lon)) * COS(RADIANS(next_lat)), COS(RADIANS(lat)) * SIN(RADIANS(next_lat)) - SIN(RADIANS(lat)) * COS(RADIANS(next_lat)) * COS(RADIANS(next_lon - lon)))) + 360.0) % 360.0
                                   ELSE 0.0
                               END AS bearing_deg
                        FROM with_prev
                    )
                    SELECT rid, seq, id, lat, lon, arr_plan_utc, dep_plan_utc, next_arr_plan_utc,
                           CAST(SUM(step_km) OVER (PARTITION BY rid ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS FLOAT) AS distance_traveled_km,
                           CAST(bearing_deg AS FLOAT) AS bearing_deg,
                           dwell_sched_min
                    FROM step_dist
                ) TO '{tmp_dir / f"_ride_geom_b{bkt}.parquet"}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            con.execute(
                f"""
                COPY (
                    SELECT rid, seq, COALESCE(station_key, '') AS station_key,
                           LAG(station_key) OVER (PARTITION BY rid ORDER BY seq) AS prev_station_key,
                           LEAD(station_key) OVER (PARTITION BY rid ORDER BY seq) AS next_station_key
                    FROM _bkt_stops
                ) TO '{tmp_dir / f"_ride_adj_b{bkt}.parquet"}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            con.execute(
                f"""
                COPY (
                    WITH enriched AS (
                        SELECT b.rid, b.seq, b.station_key, b.dwell_sched_min,
                               COALESCE(b.dep_plan_utc, b.arr_plan_utc) AS stop_dep_utc,
                               MAX(b.seq) OVER (PARTITION BY b.rid) AS planned_max_seq,
                               MIN(b.seq) OVER (PARTITION BY b.rid) AS planned_min_seq,
                               COALESCE(fs.country_idx, 0) AS stop_cb_idx,
                               COALESCE(epo.cb_country_idx, 0) AS orig_cb_idx,
                               COALESCE(epd.cb_country_idx, epf.cb_country_idx, 0) AS dest_cb_idx,
                               COALESCE(epo.is_pofalla_ep, 0) AS orig_pof,
                               COALESCE(epd.is_pofalla_ep, epf.is_pofalla_ep, 0) AS dest_pof,
                               CASE WHEN b.station_key IN (SELECT station_key FROM ref_pofalla_station) THEN 1 ELSE 0 END AS stop_pof,
                               CASE WHEN b.station_key IN (SELECT station_key FROM ref_kopfbahnhof) THEN 1 ELSE 0 END AS stop_is_kopf,
                               pm.wing_partner_rid
                        FROM _bkt_stops b
                        LEFT JOIN ref_foreign_station fs ON b.station_key = fs.station_key
                        LEFT JOIN '{plan_stop_meta_path}' pm ON b.id = pm.id
                        LEFT JOIN ref_ep_cb epo ON pm.plan_origin_station = epo.raw_name
                        LEFT JOIN ref_ep_cb epd ON pm.plan_dest_station = epd.raw_name
                        LEFT JOIN ref_ep_cb epf ON b.final_dest = epf.raw_name
                    ),
                    ride_agg AS (
                        SELECT rid, MAX(planned_max_seq) AS max_seq,
                               ARG_MIN(stop_dep_utc, seq) AS first_dep_utc,
                               MIN(CASE WHEN stop_cb_idx > 0 THEN seq END) AS first_cb_seq,
                               MAX(CASE WHEN stop_cb_idx > 0 THEN seq END) AS last_cb_seq,
                               MAX(stop_cb_idx) AS any_stop_cb_idx,
                               MAX(orig_cb_idx) AS ride_orig_cb_idx,
                               MAX(dest_cb_idx) AS ride_dest_cb_idx,
                               MAX(GREATEST(orig_pof, dest_pof, stop_pof)) AS ride_pof,
                               MAX(CASE WHEN wing_partner_rid IS NOT NULL THEN 1 ELSE 0 END) AS ride_has_wing
                        FROM enriched GROUP BY 1
                    )
                    SELECT e.rid, e.seq,
                           CAST(ra.max_seq AS INTEGER) AS planned_max_seq,
                           ra.first_dep_utc,
                           CAST(CASE WHEN ra.ride_orig_cb_idx > 0 OR (ra.first_cb_seq IS NOT NULL AND ra.first_cb_seq < e.seq) THEN 1 ELSE 0 END AS TINYINT) AS is_inbound_crossborder,
                           CAST(CASE WHEN ra.ride_dest_cb_idx > 0 OR (ra.last_cb_seq IS NOT NULL AND ra.last_cb_seq > e.seq) THEN 1 ELSE 0 END AS TINYINT) AS is_outbound_crossborder,
                           CAST(CASE WHEN ra.ride_orig_cb_idx > 0 THEN ra.ride_orig_cb_idx WHEN ra.ride_dest_cb_idx > 0 THEN ra.ride_dest_cb_idx WHEN ra.any_stop_cb_idx > 0 THEN ra.any_stop_cb_idx ELSE 0 END AS TINYINT) AS border_country,
                           CAST(CASE WHEN ra.ride_pof = 1 AND e.station_key IN ('basel bad', 'freiburg breisgau hbf', 'offenburg', 'karlsruhe hbf', 'mannheim hbf', 'basel sbb') THEN 1 ELSE 0 END AS TINYINT) AS is_basel_sbb_pofalla_risk,
                           CAST(CASE WHEN e.wing_partner_rid IS NOT NULL OR ra.ride_has_wing = 1 THEN 1 ELSE 0 END AS TINYINT) AS is_fluegelung,
                           e.wing_partner_rid,
                           CAST(CASE WHEN e.stop_is_kopf = 1 AND e.seq > e.planned_min_seq AND e.seq < e.planned_max_seq THEN 1 ELSE 0 END AS TINYINT) AS is_kopfbahnhof_through
                    FROM enriched e JOIN ride_agg ra ON e.rid = ra.rid
                ) TO '{tmp_dir / f"_ride_meta_b{bkt}.parquet"}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            con.execute(
                f"""
                COPY (
                    SELECT ps.rid,
                           ARG_MIN(ps.station_key, ps.seq) AS first_sk,
                           ARG_MIN(ps.dep_plan_utc, ps.seq) AS first_dep_utc,
                           ARG_MAX(ps.id, ps.seq) AS last_id,
                           ARG_MAX(ps.seq, ps.seq) AS last_seq,
                           ARG_MAX(ps.station_key, ps.seq) AS last_sk,
                           ARG_MAX(ps.arr_plan_utc, ps.seq) AS last_arr_utc,
                           ANY_VALUE(ps.train_cat) AS train_cat,
                           ANY_VALUE(ps.train_type) AS train_type,
                           ANY_VALUE(ps.line_clean) AS line_clean,
                           TRY_CAST(ANY_VALUE(ps.train_number) AS BIGINT) AS tn,
                           COALESCE(NULLIF(ANY_VALUE(ps.train_owner), ''), ANY_VALUE(ol.train_owner), ANY_VALUE(onum.train_owner), '') AS train_owner
                    FROM _bkt_stops ps
                    LEFT JOIN '{owner_line_path}' ol ON ps.train_type = ol.train_type AND ps.line_clean = ol.line_clean
                    LEFT JOIN '{owner_num_path}' onum ON ps.train_type = onum.train_type AND ps.train_number = onum.train_number
                    GROUP BY 1
                ) TO '{tmp_dir / f"_ride_ends_b{bkt}.parquet"}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            con.execute("DROP TABLE _bkt_stops")
        planned_raw_path.unlink(missing_ok=True)

        cand_df = con.execute(
            f"""
            WITH a_bucketed AS (
                SELECT *, CAST(FLOOR(EPOCH(last_arr_utc) / 3600.0) AS BIGINT) + off AS hr_bucket
                FROM read_parquet('{ride_ends_glob}') CROSS JOIN (VALUES (0), (1), (2)) AS o(off)
                WHERE last_arr_utc IS NOT NULL
            ),
            b_bucketed AS (
                SELECT *, CAST(FLOOR(EPOCH(first_dep_utc) / 3600.0) AS BIGINT) AS hr_bucket
                FROM read_parquet('{ride_ends_glob}') WHERE first_dep_utc IS NOT NULL
            )
            SELECT b.rid AS b_rid, a.rid AS a_rid, a.last_id AS a_last_id, a.last_seq AS a_last_seq,
                   a.last_arr_utc AS a_arr_plan_utc,
                   CAST(EXTRACT(EPOCH FROM (b.first_dep_utc - a.last_arr_utc)) / 60.0 AS FLOAT) AS dwell_min,
                   CAST(1.0 + CASE WHEN a.tn IS NOT NULL AND b.tn IS NOT NULL AND abs(a.tn - b.tn) = 1 THEN 4.0 ELSE 0.0 END
                        + CASE WHEN a.line_clean != '' AND a.line_clean = b.line_clean THEN 2.0 ELSE 0.0 END
                        + CASE WHEN a.tn IS NOT NULL AND b.tn IS NOT NULL AND (a.tn % 2) != (b.tn % 2) THEN 1.0 ELSE 0.0 END
                        + CASE WHEN a.train_owner != '' AND a.train_owner = b.train_owner THEN 1.0 ELSE 0.0 END
                        - abs(EXTRACT(EPOCH FROM (b.first_dep_utc - a.last_arr_utc)) / 60.0 - 20.0) / 100.0 AS FLOAT) AS score
            FROM b_bucketed b
            JOIN a_bucketed a
              ON a.last_sk = b.first_sk AND a.train_cat = b.train_cat AND a.hr_bucket = b.hr_bucket AND a.rid != b.rid
             AND (a.train_owner = '' OR b.train_owner = '' OR a.train_owner = b.train_owner)
             AND b.first_dep_utc BETWEEN a.last_arr_utc + INTERVAL '3 minutes' AND a.last_arr_utc + INTERVAL '65 minutes'
             AND ((a.tn IS NOT NULL AND b.tn IS NOT NULL AND abs(a.tn - b.tn) = 1)
                  OR (a.line_clean != '' AND a.line_clean = b.line_clean)
                  OR (a.train_owner != '' AND a.train_owner = b.train_owner
                      AND b.first_dep_utc BETWEEN a.last_arr_utc + INTERVAL '5 minutes' AND a.last_arr_utc + INTERVAL '45 minutes'))
            ORDER BY score DESC, abs(dwell_min - 20.0) ASC, a_rid, b_rid
            """
        ).df()
        for p in tmp_dir.glob("_ride_ends_b*.parquet"):
            p.unlink(missing_ok=True)
        used_a: set[str] = set()
        used_b: set[str] = set()
        keep_idx: list[int] = []
        b_rids = cand_df["b_rid"].to_numpy()
        a_rids = cand_df["a_rid"].to_numpy()
        for i in range(len(cand_df)):
            if b_rids[i] not in used_b and a_rids[i] not in used_a:
                used_b.add(b_rids[i])
                used_a.add(a_rids[i])
                keep_idx.append(i)
        umlauf_df = cand_df.iloc[keep_idx].reset_index(drop=True)
        pq.write_table(pa.Table.from_pandas(umlauf_df, preserve_index=False), umlauf_path, compression="zstd")
    else:
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS rid, 0::INTEGER AS seq, CAST(NULL AS VARCHAR) AS id, 0.0::DOUBLE AS lat, 0.0::DOUBLE AS lon, CAST(NULL AS TIMESTAMP) AS arr_plan_utc, CAST(NULL AS TIMESTAMP) AS dep_plan_utc, CAST(NULL AS TIMESTAMP) AS next_arr_plan_utc, 0.0::FLOAT AS distance_traveled_km, 0.0::FLOAT AS bearing_deg, 0.0::FLOAT AS dwell_sched_min WHERE false) TO '{tmp_dir / '_ride_geom_b0.parquet'}' (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS rid, 0::INTEGER AS seq, CAST(NULL AS VARCHAR) AS station_key, CAST(NULL AS VARCHAR) AS prev_station_key, CAST(NULL AS VARCHAR) AS next_station_key WHERE false) TO '{tmp_dir / '_ride_adj_b0.parquet'}' (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS rid, 0::INTEGER AS seq, 0::INTEGER AS planned_max_seq, CAST(NULL AS TIMESTAMP) AS first_dep_utc, 0::TINYINT AS is_inbound_crossborder, 0::TINYINT AS is_outbound_crossborder, 0::TINYINT AS border_country, 0::TINYINT AS is_basel_sbb_pofalla_risk, 0::TINYINT AS is_fluegelung, CAST(NULL AS VARCHAR) AS wing_partner_rid, 0::TINYINT AS is_kopfbahnhof_through WHERE false) TO '{tmp_dir / '_ride_meta_b0.parquet'}' (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT CAST(NULL AS VARCHAR) AS b_rid, CAST(NULL AS VARCHAR) AS a_rid, CAST(NULL AS VARCHAR) AS a_last_id, 0::INTEGER AS a_last_seq, CAST(NULL AS TIMESTAMP) AS a_arr_plan_utc, 0.0::FLOAT AS dwell_min, 0.0::FLOAT AS score WHERE false) TO '{umlauf_path}' (FORMAT PARQUET)")

    # 12. IRIS <m> causes (only when iris_files present)
    iris_path = tmp_dir / "_iris_clean_v5.parquet"
    if iris_files:
        raw_iris_sql = " UNION ALL ".join(
            f"SELECT id, eva, snapshot_ts, m_id, m_t, m_c, m_cat, m_ts FROM '{p}'" for p in iris_files
        )
        con.execute(
            f"""
            COPY (
                WITH raw_iris AS ({raw_iris_sql}),
                normed AS (
                    SELECT id, regexp_extract(id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                           ltrim(eva, '0') AS eva_clean, snapshot_ts, m_id, m_t, m_c,
                           CASE WHEN m_cat IS NULL THEN NULL
                                WHEN lower(m_cat) LIKE '%bauarbeit%' THEN 'BAUARBEITEN'
                                WHEN lower(m_cat) LIKE '%großstörung%' OR lower(m_cat) LIKE '%grossstoerung%' OR lower(m_cat) LIKE '%störung%' OR lower(m_cat) LIKE '%stoerung%' THEN 'STOERUNG'
                                WHEN lower(m_cat) LIKE '%streik%' THEN 'STREIK'
                                WHEN lower(m_cat) LIKE '%information%' THEN 'INFO'
                                WHEN lower(m_cat) LIKE '%witterung%' OR lower(m_cat) LIKE '%unwetter%' OR lower(m_cat) LIKE '%wetter%' THEN 'WETTER'
                                ELSE upper(trim(m_cat)) END AS m_cat_norm,
                           timezone('UTC', timezone('Europe/Berlin', try_strptime('20' || m_ts, '%Y%m%d%H%M'))) AS m_ts_utc
                    FROM raw_iris
                )
                SELECT id, rid, eva_clean, snapshot_ts, m_id, m_ts_utc,
                       CAST(CASE WHEN m_t = 'd' THEN 1 ELSE 0 END AS TINYINT) AS is_d,
                       CAST(CASE WHEN m_t = 'q' THEN 1 ELSE 0 END AS TINYINT) AS is_q,
                       CAST(CASE WHEN m_t = 'h' THEN 1 ELSE 0 END AS TINYINT) AS is_h,
                       CAST(CASE WHEN m_c IN ({', '.join(IRIS_CANCEL_SIGNAL_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_cancel_sig,
                       CAST(CASE WHEN m_cat_norm = 'TECHNISCHES_PROBLEM_STRECKE' OR m_c IN ({', '.join(IRIS_INFRA_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_infra,
                       CAST(CASE WHEN m_cat_norm = 'BAUARBEITEN' OR m_c IN ({', '.join(IRIS_CONST_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_const,
                       CAST(CASE WHEN m_cat_norm IN ('POLIZEIEINSATZ', 'MEDIZINISCHER_NOTFALL', 'DEMONSTRATION', 'UNFALL') OR m_c IN ({', '.join(IRIS_POLICE_MED_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_police,
                       CAST(CASE WHEN m_cat_norm IN ('TECHNISCHES_PROBLEM_FAHRZEUG', 'TECHNISCHES_PROBLEM_ANDERE') OR m_c IN ({', '.join(IRIS_TECH_VEHICLE_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_tech,
                       CAST(CASE WHEN m_c IN ({', '.join(IRIS_TURNAROUND_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_turn,
                       CAST(CASE WHEN m_c IN ({', '.join(IRIS_WAIT_CONN_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_wait,
                       CAST(CASE WHEN m_cat_norm = 'WETTER' OR m_c IN ({', '.join(IRIS_WEATHER_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_wx,
                       CAST(CASE WHEN m_cat_norm = 'STOERUNG' THEN 1 ELSE 0 END AS TINYINT) AS is_stoerung,
                       CAST(CASE WHEN m_cat_norm = 'STREIK' THEN 1 ELSE 0 END AS TINYINT) AS is_streik,
                       CAST(CASE WHEN m_cat_norm = 'INFO' THEN 1 ELSE 0 END AS TINYINT) AS is_info
                FROM normed WHERE m_ts_utc IS NOT NULL
            ) TO '{iris_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    else:
        con.execute(
            f"""
            COPY (
                SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS VARCHAR) AS rid, CAST(NULL AS VARCHAR) AS eva_clean,
                       CAST(NULL AS TIMESTAMP) AS snapshot_ts, CAST(NULL AS VARCHAR) AS m_id, CAST(NULL AS TIMESTAMP) AS m_ts_utc,
                       0::TINYINT AS is_d, 0::TINYINT AS is_q, 0::TINYINT AS is_h, 0::TINYINT AS is_cancel_sig,
                       0::TINYINT AS is_infra, 0::TINYINT AS is_const, 0::TINYINT AS is_police, 0::TINYINT AS is_tech,
                       0::TINYINT AS is_turn, 0::TINYINT AS is_wait, 0::TINYINT AS is_wx,
                       0::TINYINT AS is_stoerung, 0::TINYINT AS is_streik, 0::TINYINT AS is_info
                WHERE false
            ) TO '{iris_path}' (FORMAT PARQUET)
            """
        )

    print(f"[init-v5] Reference tables finished in {time.time() - t0:.2f}s (mode={'bv_aux' if has_bv_aux else ('hf_proc' if proc_files else 'snapshot_only')}).", flush=True)
    return {
        "owner_vocab": owner_vocab,
        "country_vocab": cb_info["country_vocab"],
        "owner_line_path": owner_line_path,
        "owner_num_path": owner_num_path,
        "plan_stop_meta_path": plan_stop_meta_path,
        "chg_plat_path": chg_plat_path,
        "chg_cancel_path": chg_cancel_path,
        "roll_line_path": roll_line_path,
        "roll_cat_path": roll_cat_path,
        "eva_tn_daily_path": eva_tn_daily_path,
        "ride_geom_path": ride_geom_glob,
        "ride_adj_path": ride_adj_glob,
        "ride_meta_path": ride_meta_glob,
        "umlauf_path": umlauf_path,
        "iris_path": iris_path,
        "has_bv_aux": has_bv_aux,
        "aux_stops_path": aux_stops_path,
        "aux_chg_path": aux_chg_path,
        "aux_test_upd_path": sources["aux_test_upd_path"],
        "proc_files": proc_files,
        "chg_files": chg_files,
        "has_iris_feed": bool(iris_files),
        "tmp_dir": tmp_dir,
    }


def build_leg_features_sql_v5(
    con: duckdb.DuckDBPyConnection,
    leg_table_name: str,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
    min_tnow_str: str,
    max_tnow_str: str,
) -> tuple[duckdb.DuckDBPyRelation, dict[str, int]]:
    """Attach v5 Tier 1 + Tier 2 causal features onto temp table ``leg_table_name``."""
    min_tnow_sql = f"TIMESTAMP '{min_tnow_str}'"
    max_tnow_sql = f"TIMESTAMP '{max_tnow_str}'"

    eb_tbl = compute_eb_prior_table(
        con,
        eb_model,
        f"SELECT DISTINCT station_key, train_cat, tod_bucket, is_weekend, stop_seq, line_number FROM {leg_table_name}",
    )
    con.register("_batch_eb_tbl", eb_tbl)

    iris_path = refs["iris_path"]
    has_iris_rows = (
        refs["has_iris_feed"]
        and con.execute(f"SELECT COUNT(*) FROM {leg_table_name} WHERE service_date >= DATE '2026-10-01'").fetchall()[0][0] > 0
        and pq.ParquetFile(iris_path).metadata.num_rows > 0
    )

    umlauf_path = refs["umlauf_path"]
    ride_adj_path = refs["ride_adj_path"]
    ride_geom_path = refs["ride_geom_path"]
    ride_meta_path = refs["ride_meta_path"]
    plan_stop_meta_path = refs["plan_stop_meta_path"]
    chg_plat_path = refs["chg_plat_path"]
    chg_cancel_path = refs["chg_cancel_path"]
    roll_line_path = refs["roll_line_path"]
    roll_cat_path = refs["roll_cat_path"]
    eva_tn_daily_path = refs["eva_tn_daily_path"]
    owner_line_path = refs["owner_line_path"]
    owner_num_path = refs["owner_num_path"]

    # 1. Chunk-scoped _batch_proc_sub (supports bv_aux, hf_proc, or empty snapshot_only fallback)
    if refs["has_bv_aux"] and refs["aux_stops_path"] is not None:
        aux_p = refs["aux_stops_path"]
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_proc_sub AS
            SELECT
                p.id,
                p.rid,
                p.seq,
                p.eva_clean,
                COALESCE(p.station_key, '') AS station_key,
                radj.prev_station_key,
                radj.next_station_key,
                p.train_cat,
                p.line_clean,
                p.train_number,
                COALESCE(NULLIF(p.train_owner, ''), ol.train_owner, onum.train_owner, '') AS train_owner,
                p.arr_plan_utc,
                p.arr_act_utc,
                p.dep_plan_utc,
                p.dep_act_utc,
                p.arr_canceled,
                p.dep_canceled,
                p.arr_final_update_ts_utc,
                p.dep_final_update_ts_utc
            FROM '{aux_p}' p
            LEFT JOIN read_parquet('{ride_adj_path}') radj ON p.rid = radj.rid AND p.seq = radj.seq
            LEFT JOIN '{owner_line_path}' ol ON p.train_type = ol.train_type AND p.line_clean = ol.line_clean
            LEFT JOIN '{owner_num_path}' onum ON p.train_type = onum.train_type AND p.train_number = onum.train_number
            WHERE (
                (p.arr_plan_utc >= {min_tnow_sql} - INTERVAL '48 hours' AND p.arr_plan_utc <= {max_tnow_sql} + INTERVAL '6 hours')
                OR
                (p.dep_plan_utc >= {min_tnow_sql} - INTERVAL '48 hours' AND p.dep_plan_utc <= {max_tnow_sql} + INTERVAL '6 hours')
            )
            """
        )
    elif refs["proc_files"]:
        proc_union, _ = _select_month_sources_v5(min_tnow_str, max_tnow_str, refs["proc_files"], refs["chg_files"])
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_proc_sub AS
            SELECT
                p.id,
                regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                CAST(p.train_line_station_num AS INTEGER) AS seq,
                ltrim(p.eva, '0') AS eva_clean,
                COALESCE(e.station_key, '') AS station_key,
                radj.prev_station_key,
                radj.next_station_key,
                {map_train_cat_sql('p.train_type')} AS train_cat,
                UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
                p.train_number,
                COALESCE(ol.train_owner, onum.train_owner, '') AS train_owner,
                timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc,
                timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
                timezone('UTC', timezone('Europe/Berlin', COALESCE(p.departure_change_time, p.departure_planned_time))) AS dep_act_utc,
                COALESCE(p.arrival_is_canceled, false) AS arr_canceled,
                COALESCE(p.departure_is_canceled, false) AS dep_canceled,
                CAST(NULL AS TIMESTAMP) AS arr_final_update_ts_utc,
                CAST(NULL AS TIMESTAMP) AS dep_final_update_ts_utc
            FROM ({proc_union}) p
            LEFT JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
            LEFT JOIN read_parquet('{ride_adj_path}') radj
              ON regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) = radj.rid
             AND CAST(p.train_line_station_num AS INTEGER) = radj.seq
            LEFT JOIN '{owner_line_path}' ol ON p.train_type = ol.train_type AND UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) = ol.line_clean
            LEFT JOIN '{owner_num_path}' onum ON p.train_type = onum.train_type AND p.train_number = onum.train_number
            WHERE (
                (p.arrival_planned_time >= {min_tnow_sql} - INTERVAL '48 hours' AND p.arrival_planned_time <= {max_tnow_sql} + INTERVAL '6 hours')
                OR
                (p.departure_planned_time >= {min_tnow_sql} - INTERVAL '48 hours' AND p.departure_planned_time <= {max_tnow_sql} + INTERVAL '6 hours')
            )
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _batch_proc_sub (
                id VARCHAR, rid VARCHAR, seq INTEGER, eva_clean VARCHAR, station_key VARCHAR,
                prev_station_key VARCHAR, next_station_key VARCHAR, train_cat VARCHAR, line_clean VARCHAR,
                train_number VARCHAR, train_owner VARCHAR, arr_plan_utc TIMESTAMP, arr_act_utc TIMESTAMP,
                dep_plan_utc TIMESTAMP, dep_act_utc TIMESTAMP, arr_canceled BOOLEAN, dep_canceled BOOLEAN,
                arr_final_update_ts_utc TIMESTAMP, dep_final_update_ts_utc TIMESTAMP
            )
            """
        )

    # 2. Causal Rolling 24h / 72h / 7d Prefix Sums
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_rolling_anom AS
        WITH uniq_keys AS (
            SELECT DISTINCT station_key, train_cat, line_number, t_now_utc,
                   CAST(FLOOR(EPOCH(t_now_utc - INTERVAL '90 seconds') / 3600.0) AS BIGINT) - 1 AS end_hr
            FROM {leg_table_name} WHERE station_key != ''
        ),
        bounds AS (SELECT COALESCE(MIN(end_hr) - 167, 0) AS min_hr, COALESCE(MAX(end_hr), 0) AS max_hr FROM uniq_keys),
        line_win AS (
            SELECT u.station_key, u.train_cat, u.line_number, u.t_now_utc,
                   MAX(r.hour_ep) AS roll_line_hr_max,
                   SUM(CASE WHEN r.hour_ep >= u.end_hr - 23 THEN r.sum_delay ELSE 0.0 END) AS l_sum_d_24h,
                   SUM(CASE WHEN r.hour_ep >= u.end_hr - 23 THEN r.n_obs ELSE 0 END) AS l_n_obs_24h,
                   SUM(CASE WHEN r.hour_ep >= u.end_hr - 23 THEN r.sum_cancel ELSE 0 END) AS l_sum_can_24h,
                   SUM(CASE WHEN r.hour_ep >= u.end_hr - 23 THEN r.n_tot ELSE 0 END) AS l_n_tot_24h,
                   SUM(CASE WHEN r.hour_ep >= u.end_hr - 71 THEN r.sum_delay ELSE 0.0 END) AS l_sum_d_72h,
                   SUM(CASE WHEN r.hour_ep >= u.end_hr - 71 THEN r.n_obs ELSE 0 END) AS l_n_obs_72h,
                   SUM(CASE WHEN r.hour_ep >= u.end_hr - 71 THEN r.sum_cancel ELSE 0 END) AS l_sum_can_72h,
                   SUM(CASE WHEN r.hour_ep >= u.end_hr - 71 THEN r.n_tot ELSE 0 END) AS l_n_tot_72h,
                   SUM(r.sum_delay) AS l_sum_d_7d, SUM(r.n_obs) AS l_n_obs_7d
            FROM uniq_keys u
            JOIN '{roll_line_path}' r
              ON u.station_key = r.station_key AND u.train_cat = r.train_cat AND u.line_number = r.line_clean
             AND r.hour_ep BETWEEN (SELECT min_hr FROM bounds) AND (SELECT max_hr FROM bounds)
             AND r.hour_ep BETWEEN u.end_hr - 167 AND u.end_hr
            WHERE u.line_number != '' GROUP BY 1, 2, 3, 4
        ),
        uniq_cat AS (SELECT DISTINCT station_key, train_cat, t_now_utc, end_hr FROM uniq_keys),
        cat_win AS (
            SELECT u.station_key, u.train_cat, u.t_now_utc,
                   MAX(c.hour_ep) AS roll_cat_hr_max,
                   SUM(CASE WHEN c.hour_ep >= u.end_hr - 23 THEN c.sum_delay ELSE 0.0 END) AS c_sum_d_24h,
                   SUM(CASE WHEN c.hour_ep >= u.end_hr - 23 THEN c.n_obs ELSE 0 END) AS c_n_obs_24h,
                   SUM(CASE WHEN c.hour_ep >= u.end_hr - 23 THEN c.sum_cancel ELSE 0 END) AS c_sum_can_24h,
                   SUM(CASE WHEN c.hour_ep >= u.end_hr - 23 THEN c.n_tot ELSE 0 END) AS c_n_tot_24h,
                   SUM(CASE WHEN c.hour_ep >= u.end_hr - 71 THEN c.sum_delay ELSE 0.0 END) AS c_sum_d_72h,
                   SUM(CASE WHEN c.hour_ep >= u.end_hr - 71 THEN c.n_obs ELSE 0 END) AS c_n_obs_72h,
                   SUM(CASE WHEN c.hour_ep >= u.end_hr - 71 THEN c.sum_cancel ELSE 0 END) AS c_sum_can_72h,
                   SUM(CASE WHEN c.hour_ep >= u.end_hr - 71 THEN c.n_tot ELSE 0 END) AS c_n_tot_72h,
                   SUM(c.sum_delay) AS c_sum_d_7d, SUM(c.n_obs) AS c_n_obs_7d
            FROM uniq_cat u
            JOIN '{roll_cat_path}' c
              ON u.station_key = c.station_key AND u.train_cat = c.train_cat
             AND c.hour_ep BETWEEN (SELECT min_hr FROM bounds) AND (SELECT max_hr FROM bounds)
             AND c.hour_ep BETWEEN u.end_hr - 167 AND u.end_hr
            GROUP BY 1, 2, 3
        )
        SELECT uk.station_key, uk.train_cat, uk.line_number, uk.t_now_utc,
               GREATEST(lw.roll_line_hr_max, cw.roll_cat_hr_max) AS roll_hr_max,
               COALESCE(lw.l_sum_d_24h, 0.0) AS l_sum_d_24h, COALESCE(lw.l_n_obs_24h, 0) AS l_n_obs_24h,
               COALESCE(lw.l_sum_can_24h, 0) AS l_sum_can_24h, COALESCE(lw.l_n_tot_24h, 0) AS l_n_tot_24h,
               COALESCE(lw.l_sum_d_72h, 0.0) AS l_sum_d_72h, COALESCE(lw.l_n_obs_72h, 0) AS l_n_obs_72h,
               COALESCE(lw.l_sum_can_72h, 0) AS l_sum_can_72h, COALESCE(lw.l_n_tot_72h, 0) AS l_n_tot_72h,
               COALESCE(lw.l_sum_d_7d, 0.0) AS l_sum_d_7d, COALESCE(lw.l_n_obs_7d, 0) AS l_n_obs_7d,
               COALESCE(cw.c_sum_d_24h, 0.0) AS c_sum_d_24h, COALESCE(cw.c_n_obs_24h, 0) AS c_n_obs_24h,
               COALESCE(cw.c_sum_can_24h, 0) AS c_sum_can_24h, COALESCE(cw.c_n_tot_24h, 0) AS c_n_tot_24h,
               COALESCE(cw.c_sum_d_72h, 0.0) AS c_sum_d_72h, COALESCE(cw.c_n_obs_72h, 0) AS c_n_obs_72h,
               COALESCE(cw.c_sum_can_72h, 0) AS c_sum_can_72h, COALESCE(cw.c_n_tot_72h, 0) AS c_n_tot_72h,
               COALESCE(cw.c_sum_d_7d, 0.0) AS c_sum_d_7d, COALESCE(cw.c_n_obs_7d, 0) AS c_n_obs_7d
        FROM uniq_keys uk
        LEFT JOIN line_win lw ON uk.station_key = lw.station_key AND uk.train_cat = lw.train_cat AND uk.line_number = lw.line_number AND uk.t_now_utc = lw.t_now_utc
        LEFT JOIN cat_win cw ON uk.station_key = cw.station_key AND uk.train_cat = cw.train_cat AND uk.t_now_utc = cw.t_now_utc
        """
    )

    # 2b. Causal (eva, train_number) EB cancel rate strictly <= t_now - 1d
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_eva_tn_eb AS
        WITH uniq_et AS (
            SELECT DISTINCT eva_clean, train_number, t_now_utc,
                   CAST(FLOOR(EPOCH(t_now_utc - INTERVAL '1 day') / 86400.0) AS BIGINT) - 1 AS end_day_1d
            FROM {leg_table_name}
            WHERE eva_clean IS NOT NULL AND eva_clean != '' AND train_number IS NOT NULL AND train_number != ''
        ),
        bounds AS (SELECT COALESCE(MIN(end_day_1d) - 89, 0) AS min_d, COALESCE(MAX(end_day_1d), 0) AS max_d FROM uniq_et)
        SELECT u.eva_clean, u.train_number, u.t_now_utc, MAX(d.day_ep) AS eva_tn_day_max,
               SUM(d.n_can) AS can_1d, SUM(d.n_tot) AS tot_1d
        FROM uniq_et u
        JOIN '{eva_tn_daily_path}' d
          ON u.eva_clean = d.eva_clean AND u.train_number = d.train_number
         AND d.day_ep BETWEEN (SELECT min_d FROM bounds) AND (SELECT max_d FROM bounds)
         AND d.day_ep BETWEEN u.end_day_1d - 89 AND u.end_day_1d
        GROUP BY 1, 2, 3
        """
    )

    # 2c. Causal owner_cancel_rate_3h (<= t_now - 90s AND update_timestamp <= t_now)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_owner_shock AS
        WITH uniq_own AS (SELECT DISTINCT train_owner, t_now_utc FROM {leg_table_name} WHERE train_owner != ''),
        own_win AS (
            SELECT u.train_owner, u.t_now_utc,
                   CASE WHEN p.arr_canceled THEN COALESCE(p.arr_plan_utc, p.dep_plan_utc) ELSE p.arr_act_utc END AS obs_ts,
                   CASE WHEN p.arr_canceled THEN 1.0 ELSE 0.0 END AS is_can
            FROM uniq_own u
            JOIN _batch_proc_sub p
              ON u.train_owner = p.train_owner
             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc)
             AND (
                 (NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL
                  AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '180 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
                 OR
                 (p.arr_canceled AND COALESCE(p.arr_plan_utc, p.dep_plan_utc) IS NOT NULL
                  AND COALESCE(p.arr_plan_utc, p.dep_plan_utc) BETWEEN u.t_now_utc - INTERVAL '180 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
             )
        )
        SELECT train_owner, t_now_utc, MAX(obs_ts) AS owner_obs_max_utc,
               CAST(AVG(is_can) AS FLOAT) AS owner_cancel_rate_3h
        FROM own_win GROUP BY 1, 2
        """
    )

    # 3. Clean Platform Change
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_plat_clean AS
        WITH uniq_ev AS (SELECT DISTINCT id, t_now_utc, is_arr FROM {leg_table_name}),
        chg_sub AS (
            SELECT id, ris_ts_utc, arrival_change_platform, departure_change_platform
            FROM '{chg_plat_path}'
            WHERE ris_ts_utc >= {min_tnow_sql} - INTERVAL '36 hours' AND ris_ts_utc <= {max_tnow_sql}
              AND id IN (SELECT DISTINCT id FROM uniq_ev)
        ),
        joined AS (
            SELECT u.id, u.t_now_utc, u.is_arr,
                   CASE WHEN u.is_arr THEN pm.arr_plan_plat ELSE pm.dep_plan_plat END AS plan_plat,
                   CASE WHEN u.is_arr THEN ch.arrival_change_platform ELSE ch.departure_change_platform END AS chg_plat,
                   ch.ris_ts_utc AS plat_ris_ts
            FROM uniq_ev u
            LEFT JOIN '{plan_stop_meta_path}' pm ON u.id = pm.id
            ASOF LEFT JOIN chg_sub ch ON u.id = ch.id AND u.t_now_utc >= ch.ris_ts_utc
        ),
        parsed AS (
            SELECT id, t_now_utc, is_arr, plan_plat, chg_plat, plat_ris_ts,
                   TRY_CAST(NULLIF(regexp_extract(plan_plat, '^([0-9]+)', 1), '') AS INTEGER) AS p_num,
                   TRY_CAST(NULLIF(regexp_extract(chg_plat, '^([0-9]+)', 1), '') AS INTEGER) AS c_num
            FROM joined
        )
        SELECT id, t_now_utc, is_arr, plat_ris_ts,
               CAST(CASE WHEN plan_plat IS NOT NULL AND chg_plat IS NOT NULL
                          AND ((p_num IS NOT NULL AND c_num IS NOT NULL AND p_num != c_num)
                               OR (p_num IS NULL AND chg_plat != plan_plat))
                         THEN 1 ELSE 0 END AS TINYINT) AS clean_platform_changed,
               CAST(CASE WHEN p_num IS NOT NULL AND c_num IS NOT NULL THEN ABS(c_num - p_num) ELSE 0 END AS FLOAT) AS platform_delta_tracks
        FROM parsed
        """
    )

    # 4. Umlauf live state
    if refs["chg_files"]:
        _, chg_union = _select_month_sources_v5(min_tnow_str, max_tnow_str, refs["proc_files"], refs["chg_files"])
        umlauf_chg_sql = f"""
            SELECT id, ris_ts_utc, ris_arr_chg_utc, arrival_change_status
            FROM ({chg_union}) c
            WHERE ris_ts_utc >= {min_tnow_sql} - INTERVAL '36 hours' AND ris_ts_utc <= {max_tnow_sql}
              AND id IN (SELECT DISTINCT a_last_id FROM uniq_a_ris)
        """
    elif refs["aux_chg_path"] is not None:
        umlauf_chg_sql = f"""
            SELECT id, ris_ts_utc, CAST(NULL AS TIMESTAMP) AS ris_arr_chg_utc,
                   CASE WHEN is_cancelled THEN 'c' ELSE 'p' END AS arrival_change_status
            FROM '{refs["aux_chg_path"]}'
            WHERE is_arrival AND ris_ts_utc >= {min_tnow_sql} - INTERVAL '36 hours' AND ris_ts_utc <= {max_tnow_sql}
              AND id IN (SELECT DISTINCT a_last_id FROM uniq_a_ris)
        """
    else:
        umlauf_chg_sql = "SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS TIMESTAMP) AS ris_ts_utc, CAST(NULL AS TIMESTAMP) AS ris_arr_chg_utc, CAST(NULL AS VARCHAR) AS arrival_change_status WHERE false"

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_umlauf_live AS
        WITH uniq_bt AS (
            SELECT DISTINCT b.ride_instance_id AS b_rid, b.t_now_utc, u.a_rid, u.a_last_id, u.a_arr_plan_utc, u.dwell_min, u.score
            FROM {leg_table_name} b JOIN '{umlauf_path}' u ON b.ride_instance_id = u.b_rid
        ),
        uniq_a_obs AS (SELECT DISTINCT a_rid, t_now_utc FROM uniq_bt),
        uniq_a_ris AS (SELECT DISTINCT a_last_id, a_arr_plan_utc, t_now_utc FROM uniq_bt),
        a_obs_raw AS (
            SELECT u.a_rid, u.t_now_utc, p.seq,
                   CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= u.t_now_utc) THEN p.dep_act_utc
                        WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc) THEN p.arr_act_utc END AS obs_ts,
                   CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= u.t_now_utc) THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                        WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc) THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS obs_d
            FROM uniq_a_obs u JOIN _batch_proc_sub p ON u.a_rid = p.rid
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        a_obs_agg AS (
            SELECT a_rid, t_now_utc, MAX(obs_ts) AS umlauf_obs_max_utc, MIN(obs_ts) AS umlauf_obs_first_utc,
                   CAST(ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': seq}}) AS FLOAT) AS umlauf_d_obs,
                   CAST(ARG_MIN(obs_d, {{'ts': obs_ts, 'seq': seq}}) AS FLOAT) AS umlauf_d_first
            FROM a_obs_raw WHERE obs_ts IS NOT NULL GROUP BY 1, 2
        ),
        chg_sub AS ({umlauf_chg_sql}),
        a_ris_agg AS (
            SELECT r.a_last_id, r.t_now_utc, c.ris_ts_utc AS umlauf_ris_ts_utc,
                   CAST(COALESCE(EXTRACT(EPOCH FROM (c.ris_arr_chg_utc - r.a_arr_plan_utc)) / 60.0, 0.0) AS FLOAT) AS umlauf_d_ris,
                   CAST(CASE WHEN c.arrival_change_status = 'c' THEN 1 ELSE 0 END AS TINYINT) AS umlauf_is_canceled_ris
            FROM uniq_a_ris r ASOF LEFT JOIN chg_sub c ON r.a_last_id = c.id AND r.t_now_utc >= c.ris_ts_utc
        )
        SELECT ub.b_rid, ub.t_now_utc, CAST(1 AS TINYINT) AS umlauf_matched, ub.score AS umlauf_score, ub.dwell_min AS umlauf_dwell_min,
               ao.umlauf_d_obs, ao.umlauf_obs_max_utc,
               CAST(CASE WHEN ao.umlauf_d_obs IS NOT NULL AND ao.umlauf_obs_max_utc > ao.umlauf_obs_first_utc
                              AND EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0 >= 5.0
                         THEN LEAST(2.0, GREATEST(-2.0, (ao.umlauf_d_obs - ao.umlauf_d_first) / (EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0)))
                         WHEN ao.umlauf_d_obs IS NOT NULL THEN 0.0 ELSE NULL END AS FLOAT) AS umlauf_v_delay,
               CAST(COALESCE(ao.umlauf_d_obs, COALESCE(ar.umlauf_d_ris, 0.0::FLOAT))
                    + COALESCE(CASE WHEN ao.umlauf_d_obs IS NOT NULL AND ao.umlauf_obs_max_utc > ao.umlauf_obs_first_utc
                                         AND EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0 >= 5.0
                                    THEN LEAST(2.0, GREATEST(-2.0, (ao.umlauf_d_obs - ao.umlauf_d_first) / (EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0)))
                                    ELSE 0.0 END, 0.0)
                      * LEAST(60.0, GREATEST(0.0, EXTRACT(EPOCH FROM (ub.a_arr_plan_utc - COALESCE(ao.umlauf_obs_max_utc, ub.t_now_utc))) / 60.0)) * 0.5
                    + 4.0 - ub.dwell_min AS FLOAT) AS umlauf_pred_overrun_min,
               COALESCE(ar.umlauf_d_ris, 0.0::FLOAT) AS umlauf_d_ris, ar.umlauf_ris_ts_utc,
               COALESCE(ar.umlauf_is_canceled_ris, 0::TINYINT) AS umlauf_is_canceled_ris
        FROM uniq_bt ub
        LEFT JOIN a_obs_agg ao ON ub.a_rid = ao.a_rid AND ub.t_now_utc = ao.t_now_utc
        LEFT JOIN a_ris_agg ar ON ub.a_last_id = ar.a_last_id AND ub.t_now_utc = ar.t_now_utc
        """
    )

    # 5. Trajectory + upstream canceled stops + Kopfbahnhof reversal + dwell slack ahead + skipped stops ahead
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_traj AS
        WITH uniq_traj AS (SELECT DISTINCT ride_instance_id, stop_seq, t_now_utc FROM {leg_table_name}),
        up_raw AS (
            SELECT u.ride_instance_id, u.stop_seq, u.t_now_utc, p.seq AS u_seq,
                   CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= u.t_now_utc) THEN p.dep_act_utc
                        WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc) THEN p.arr_act_utc END AS obs_ts,
                   CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= u.t_now_utc) THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                        WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc) THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS obs_d
            FROM uniq_traj u JOIN _batch_proc_sub p ON u.ride_instance_id = p.rid AND p.seq < u.stop_seq
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        up_can AS (
            SELECT u.ride_instance_id, u.stop_seq, u.t_now_utc,
                   CAST(COUNT(DISTINCT p.seq) AS SMALLINT) AS n_upstream_stops_canceled,
                   MAX(COALESCE(p.dep_plan_utc, p.arr_plan_utc)) AS up_can_obs_max_utc
            FROM uniq_traj u JOIN _batch_proc_sub p
              ON u.ride_instance_id = p.rid AND p.seq < u.stop_seq
             AND (p.arr_canceled OR p.dep_canceled)
             AND COALESCE(p.dep_plan_utc, p.arr_plan_utc) <= u.t_now_utc - INTERVAL '90 seconds'
             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc)
             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= u.t_now_utc)
            GROUP BY 1, 2, 3
        ),
        up_ordered AS (
            SELECT ride_instance_id, stop_seq, t_now_utc, u_seq, obs_ts, obs_d,
                   LAG(obs_d) OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc ORDER BY u_seq, obs_ts) AS prev_obs_d,
                   ROW_NUMBER() OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc ORDER BY u_seq DESC, obs_ts DESC) AS rn_desc,
                   COUNT(*) OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc) AS n_obs
            FROM up_raw WHERE obs_ts IS NOT NULL
        ),
        traj_agg AS (
            SELECT ride_instance_id, stop_seq, t_now_utc,
                   MAX(obs_ts) AS traj_obs_max_utc, MAX(u_seq) AS last_obs_seq,
                   CAST(ARG_MIN(obs_d, {{'seq': u_seq, 'ts': obs_ts}}) AS FLOAT) AS d_obs_origin,
                   CAST(MAX(obs_d) AS FLOAT) AS d_obs_max_so_far, CAST(MIN(obs_d) AS FLOAT) AS d_obs_min_so_far,
                   CAST(CASE WHEN MAX(n_obs) >= 2 THEN MAX(CASE WHEN rn_desc = 1 THEN obs_d END) - MAX(CASE WHEN rn_desc = LEAST(4, n_obs) THEN obs_d END) ELSE NULL END AS FLOAT) AS d_obs_delta_3stops,
                   CAST(COALESCE(SUM(CASE WHEN prev_obs_d IS NOT NULL AND obs_d > prev_obs_d THEN 1 ELSE 0 END), 0) AS SMALLINT) AS n_stops_gained_delay,
                   CAST(AVG(CASE WHEN obs_d >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS frac_stops_late
            FROM up_ordered GROUP BY 1, 2, 3
        ),
        kopf_mid AS (
            SELECT u.ride_instance_id, u.stop_seq, u.t_now_utc, MAX(rm.is_kopfbahnhof_through) AS has_kopf_mid
            FROM uniq_traj u
            LEFT JOIN traj_agg ta ON u.ride_instance_id = ta.ride_instance_id AND u.stop_seq = ta.stop_seq AND u.t_now_utc = ta.t_now_utc
            JOIN read_parquet('{ride_meta_path}') rm ON u.ride_instance_id = rm.rid AND rm.seq > COALESCE(ta.last_obs_seq, 0) AND rm.seq <= u.stop_seq
            GROUP BY 1, 2, 3
        ),
        dwell_ahead AS (
            SELECT u.ride_instance_id, u.stop_seq, u.t_now_utc,
                   CAST(COALESCE(SUM(GREATEST(0.0, COALESCE(g.dwell_sched_min, 0.0) - 1.0)), 0.0) AS FLOAT) AS rem_dwell_slack_ahead_min
            FROM uniq_traj u
            LEFT JOIN traj_agg ta ON u.ride_instance_id = ta.ride_instance_id AND u.stop_seq = ta.stop_seq AND u.t_now_utc = ta.t_now_utc
            JOIN read_parquet('{ride_geom_path}') g ON u.ride_instance_id = g.rid AND g.seq > COALESCE(ta.last_obs_seq, 0) AND g.seq < u.stop_seq
            GROUP BY 1, 2, 3
        ),
        ahead_stops AS (
            SELECT u.ride_instance_id, u.stop_seq, u.t_now_utc, g.id AS mid_id, g.seq AS mid_seq, g.arr_plan_utc, g.dep_plan_utc, g.next_arr_plan_utc
            FROM uniq_traj u
            LEFT JOIN traj_agg ta ON u.ride_instance_id = ta.ride_instance_id AND u.stop_seq = ta.stop_seq AND u.t_now_utc = ta.t_now_utc
            JOIN read_parquet('{ride_geom_path}') g ON u.ride_instance_id = g.rid AND g.seq > COALESCE(ta.last_obs_seq, 0) AND g.seq < u.stop_seq
        ),
        chg_can_sub AS (
            SELECT id, ris_ts_utc, arrival_change_status, departure_change_status
            FROM '{chg_cancel_path}'
            WHERE ris_ts_utc >= {min_tnow_sql} - INTERVAL '36 hours' AND ris_ts_utc <= {max_tnow_sql}
              AND id IN (SELECT DISTINCT mid_id FROM ahead_stops)
        ),
        ahead_skip_join AS (
            SELECT a.ride_instance_id, a.stop_seq, a.t_now_utc, a.mid_seq, a.arr_plan_utc, a.dep_plan_utc, a.next_arr_plan_utc,
                   c.ris_ts_utc AS skip_ris_ts, c.arrival_change_status, c.departure_change_status
            FROM ahead_stops a ASOF LEFT JOIN chg_can_sub c ON a.mid_id = c.id AND a.t_now_utc >= c.ris_ts_utc
        ),
        ahead_skip_agg AS (
            SELECT ride_instance_id, stop_seq, t_now_utc, MAX(skip_ris_ts) AS skip_ris_ts_max,
                   CAST(COUNT(*) AS SMALLINT) AS skipped_stops_ahead,
                   CAST(COALESCE(SUM(GREATEST(0.0, EXTRACT(EPOCH FROM (COALESCE(next_arr_plan_utc, dep_plan_utc, arr_plan_utc) - COALESCE(arr_plan_utc, dep_plan_utc))) / 60.0)), 0.0) AS FLOAT) AS bypassed_sched_min
            FROM ahead_skip_join WHERE arrival_change_status = 'c' OR departure_change_status = 'c' GROUP BY 1, 2, 3
        )
        SELECT u.ride_instance_id, u.stop_seq, u.t_now_utc,
               GREATEST(ta.traj_obs_max_utc, uc.up_can_obs_max_utc) AS traj_obs_max_utc,
               ta.d_obs_origin, ta.d_obs_max_so_far, ta.d_obs_min_so_far,
               ta.d_obs_delta_3stops, ta.n_stops_gained_delay, ta.frac_stops_late,
               CAST(COALESCE(uc.n_upstream_stops_canceled, 0) AS SMALLINT) AS n_upstream_stops_canceled,
               CAST(COALESCE(da.rem_dwell_slack_ahead_min, 0.0) AS FLOAT) AS rem_dwell_slack_ahead_min,
               asa.skip_ris_ts_max,
               CAST(COALESCE(asa.skipped_stops_ahead, 0) AS SMALLINT) AS skipped_stops_ahead,
               CAST(COALESCE(asa.bypassed_sched_min, 0.0) AS FLOAT) AS bypassed_sched_min,
               CAST(COALESCE(km.has_kopf_mid, 0) AS TINYINT) AS is_kopfbahnhof_reversal
        FROM uniq_traj u
        LEFT JOIN traj_agg ta ON u.ride_instance_id = ta.ride_instance_id AND u.stop_seq = ta.stop_seq AND u.t_now_utc = ta.t_now_utc
        LEFT JOIN up_can uc ON u.ride_instance_id = uc.ride_instance_id AND u.stop_seq = uc.stop_seq AND u.t_now_utc = uc.t_now_utc
        LEFT JOIN kopf_mid km ON u.ride_instance_id = km.ride_instance_id AND u.stop_seq = km.stop_seq AND u.t_now_utc = km.t_now_utc
        LEFT JOIN dwell_ahead da ON u.ride_instance_id = da.ride_instance_id AND u.stop_seq = da.stop_seq AND u.t_now_utc = da.t_now_utc
        LEFT JOIN ahead_skip_agg asa ON u.ride_instance_id = asa.ride_instance_id AND u.stop_seq = asa.stop_seq AND u.t_now_utc = asa.t_now_utc
        """
    )

    # 6. Hub / Line / Corridor shocks (<= t_now - 90s AND final update <= t_now)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_hub_shock AS
        WITH uniq_st_t AS (SELECT DISTINCT station_key, t_now_utc FROM {leg_table_name} WHERE station_key != ''),
        arr_win AS (
            SELECT u.station_key, u.t_now_utc, p.arr_act_utc, p.arr_canceled,
                   GREATEST(-15.0, LEAST(240.0, EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0)) AS arr_d
            FROM uniq_st_t u JOIN _batch_proc_sub p ON u.station_key = p.station_key AND p.arr_plan_utc IS NOT NULL
             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc)
             AND ((NOT p.arr_canceled AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '180 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
                  OR (p.arr_canceled AND p.arr_plan_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds'))
        )
        SELECT station_key, t_now_utc,
               MAX(CASE WHEN NOT arr_canceled THEN arr_act_utc END) AS hub_obs_max_utc,
               CAST(AVG(CASE WHEN NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '15 minutes' THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_15m,
               CAST(AVG(CASE WHEN NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes' THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_60m,
               CAST(AVG(CASE WHEN NOT arr_canceled THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_180m,
               CAST(QUANTILE_CONT(arr_d, 0.90) FILTER (WHERE NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes') AS FLOAT) AS hub_p90_delay_60m,
               CAST(AVG(CASE WHEN (NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes') OR arr_canceled THEN CASE WHEN arr_canceled THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_cancel_rate_60m
        FROM arr_win GROUP BY 1, 2
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_line_shock AS
        WITH uniq_ln_t AS (SELECT DISTINCT train_cat, line_number, t_now_utc FROM {leg_table_name} WHERE line_number != ''),
        ln_win AS (
            SELECT u.train_cat, u.line_number, u.t_now_utc, p.arr_act_utc, p.arr_canceled,
                   EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 AS arr_d
            FROM uniq_ln_t u JOIN _batch_proc_sub p ON u.train_cat = p.train_cat AND u.line_number = p.line_clean AND p.arr_plan_utc IS NOT NULL
             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc)
             AND ((NOT p.arr_canceled AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
                  OR (p.arr_canceled AND p.arr_plan_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds'))
        )
        SELECT train_cat, line_number, t_now_utc, MAX(CASE WHEN NOT arr_canceled THEN arr_act_utc END) AS line_obs_max_utc,
               CAST(AVG(CASE WHEN arr_canceled THEN 1.0 ELSE 0.0 END) AS FLOAT) AS line_cancel_rate_60m,
               CAST(AVG(CASE WHEN NOT arr_canceled THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS line_late_60m
        FROM ln_win GROUP BY 1, 2, 3
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_corridor_shock AS
        WITH uniq_seg_t AS (
            SELECT DISTINCT radj.prev_station_key AS from_sk, s.station_key AS to_sk, s.t_now_utc
            FROM {leg_table_name} s JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
            WHERE radj.prev_station_key IS NOT NULL AND radj.prev_station_key != '' AND s.station_key != ''
        )
        SELECT u.from_sk, u.to_sk, u.t_now_utc, MAX(p.arr_act_utc) AS seg_obs_max_utc,
               CAST(AVG(CASE WHEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS seg_late_60m
        FROM uniq_seg_t u
        JOIN _batch_proc_sub p ON u.from_sk = p.prev_station_key AND u.to_sk = p.station_key AND NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL
         AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= u.t_now_utc)
         AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds'
        GROUP BY 1, 2, 3
        """
    )

    # 7. Same-Corridor FV Disrupted
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_fv_disrupted AS
        WITH fv_bad AS (
            SELECT rid, station_key, prev_station_key, next_station_key,
                   COALESCE(dep_plan_utc, arr_plan_utc) AS fv_sched_utc,
                   CASE WHEN arr_canceled OR dep_canceled THEN COALESCE(arr_plan_utc, dep_plan_utc)
                        WHEN dep_act_utc IS NOT NULL AND dep_plan_utc IS NOT NULL AND EXTRACT(EPOCH FROM (dep_act_utc - dep_plan_utc)) / 60.0 >= 30.0 THEN dep_act_utc
                        ELSE arr_act_utc END AS fv_obs_ts,
                   GREATEST(arr_final_update_ts_utc, dep_final_update_ts_utc) AS fv_upd_ts
            FROM _batch_proc_sub
            WHERE train_cat IN ('ICE', 'IC') AND station_key != ''
              AND (arr_canceled OR dep_canceled
                   OR (dep_act_utc IS NOT NULL AND dep_plan_utc IS NOT NULL AND EXTRACT(EPOCH FROM (dep_act_utc - dep_plan_utc)) / 60.0 >= 30.0)
                   OR (arr_act_utc IS NOT NULL AND arr_plan_utc IS NOT NULL AND EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0 >= 30.0))
        )
        SELECT s.id, s.t_now_utc, MAX(fb.fv_obs_ts) AS fv_disr_obs_max_utc, CAST(1 AS TINYINT) AS same_corridor_fv_disrupted
        FROM {leg_table_name} s
        LEFT JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
        JOIN fv_bad fb
          ON fb.rid != s.ride_instance_id
         AND fb.fv_sched_utc BETWEEN s.t_sched_utc - INTERVAL '75 minutes' AND s.t_sched_utc - INTERVAL '5 minutes'
         AND fb.fv_obs_ts <= s.t_now_utc - INTERVAL '90 seconds'
         AND (fb.fv_upd_ts IS NULL OR fb.fv_upd_ts <= s.t_now_utc)
         AND (
             (s.train_cat IN ('ICE', 'IC') AND s.station_key = fb.station_key AND (
                 (radj.prev_station_key IS NOT NULL AND fb.prev_station_key = radj.prev_station_key)
                 OR (radj.next_station_key IS NOT NULL AND fb.next_station_key = radj.next_station_key)
                 OR (radj.prev_station_key IS NULL AND radj.next_station_key IS NULL)
             ))
             OR (s.train_cat IN ('RE', 'RB', 'S') AND (s.station_key = fb.station_key OR (radj.prev_station_key IS NOT NULL AND radj.prev_station_key = fb.station_key)))
         )
        GROUP BY 1, 2
        """
    )

    # 8. Oncoming Single-Track Zugkreuzung Delay
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_oncoming_st AS
        WITH st_legs AS (
            SELECT s.id, s.ride_instance_id, s.t_now_utc, s.t_sched_utc, s.station_key AS to_sk, radj.prev_station_key AS from_sk
            FROM {leg_table_name} s
            JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
            JOIN ref_corridor_seg seg ON radj.prev_station_key = seg.from_station_key AND s.station_key = seg.to_station_key
            WHERE seg.seg_single_track = 1 AND radj.prev_station_key IS NOT NULL AND radj.prev_station_key != '' AND s.station_key != ''
        ),
        opp_trains AS (
            SELECT sl.id, sl.t_now_utc, p.rid AS opp_rid,
                   CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= sl.t_now_utc - INTERVAL '90 seconds'
                             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= sl.t_now_utc) THEN p.dep_act_utc
                        WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= sl.t_now_utc - INTERVAL '90 seconds'
                             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= sl.t_now_utc) THEN p.arr_act_utc END AS opp_obs_ts,
                   CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= sl.t_now_utc - INTERVAL '90 seconds'
                             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= sl.t_now_utc) THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                        WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= sl.t_now_utc - INTERVAL '90 seconds'
                             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= sl.t_now_utc) THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS opp_d
            FROM st_legs sl
            JOIN _batch_proc_sub p ON p.prev_station_key = sl.to_sk AND p.station_key = sl.from_sk AND p.rid != sl.ride_instance_id
             AND COALESCE(p.arr_plan_utc, p.dep_plan_utc) BETWEEN sl.t_sched_utc - INTERVAL '25 minutes' AND sl.t_sched_utc + INTERVAL '15 minutes'
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= sl.t_now_utc - INTERVAL '90 seconds'
        )
        SELECT id, t_now_utc, MAX(opp_obs_ts) AS st_obs_max_utc,
               CAST(GREATEST(0.0, MAX(opp_d)) AS FLOAT) AS oncoming_st_max_delay,
               CAST(COUNT(DISTINCT CASE WHEN opp_d >= 5.0 THEN opp_rid END) AS SMALLINT) AS oncoming_st_ge5m,
               CAST(COUNT(DISTINCT CASE WHEN opp_d >= 15.0 THEN opp_rid END) AS SMALLINT) AS oncoming_st_ge15m
        FROM opp_trains WHERE opp_obs_ts IS NOT NULL GROUP BY 1, 2
        """
    )

    # 9. Partner-Wing Live Delay
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_wing_partner AS
        WITH wing_legs AS (
            SELECT DISTINCT s.id, s.t_now_utc, rm.wing_partner_rid
            FROM {leg_table_name} s JOIN read_parquet('{ride_meta_path}') rm ON s.ride_instance_id = rm.rid AND s.stop_seq = rm.seq
            WHERE rm.wing_partner_rid IS NOT NULL AND rm.wing_partner_rid != ''
        ),
        w_obs AS (
            SELECT wl.id, wl.t_now_utc, p.seq,
                   CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= wl.t_now_utc - INTERVAL '90 seconds'
                             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= wl.t_now_utc) THEN p.dep_act_utc
                        WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= wl.t_now_utc - INTERVAL '90 seconds'
                             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= wl.t_now_utc) THEN p.arr_act_utc END AS obs_ts,
                   CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= wl.t_now_utc - INTERVAL '90 seconds'
                             AND (p.dep_final_update_ts_utc IS NULL OR p.dep_final_update_ts_utc <= wl.t_now_utc) THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                        WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= wl.t_now_utc - INTERVAL '90 seconds'
                             AND (p.arr_final_update_ts_utc IS NULL OR p.arr_final_update_ts_utc <= wl.t_now_utc) THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS obs_d
            FROM wing_legs wl JOIN _batch_proc_sub p ON wl.wing_partner_rid = p.rid
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= wl.t_now_utc - INTERVAL '90 seconds'
        )
        SELECT id, t_now_utc, MAX(obs_ts) AS wing_obs_max_utc,
               CAST(ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': seq}}) AS FLOAT) AS wing_partner_delay
        FROM w_obs WHERE obs_ts IS NOT NULL GROUP BY 1, 2
        """
    )

    # 10. FV conflict ETA margin
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_fv_margin AS
        WITH reg_keys AS (
            SELECT DISTINCT id, ride_instance_id, stop_seq, t_now_utc, t_sched_utc
            FROM {leg_table_name} WHERE train_cat IN ('RE', 'RB', 'S') AND COALESCE(n_conflict_fv_late, 0) > 0
        ),
        uniq_t AS (SELECT DISTINCT t_now_utc FROM reg_keys),
        fv_obs AS (
            SELECT ut.t_now_utc, r.rid,
                   ARG_MAX(
                       CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                 AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= ut.t_now_utc) THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                            WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                 AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= ut.t_now_utc) THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END,
                       {{'ts': CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                         AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= ut.t_now_utc) THEN r.dep_act_utc
                                    WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                         AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= ut.t_now_utc) THEN r.arr_act_utc END,
                         'seq': r.seq}}
                   ) AS fv_last_delay,
                   MAX(CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                 AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= ut.t_now_utc) THEN r.dep_act_utc
                            WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                 AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= ut.t_now_utc) THEN r.arr_act_utc END) AS fv_obs_max_utc
            FROM uniq_t ut JOIN _batch_proc_sub r ON r.train_cat IN ('ICE', 'IC')
             AND ((NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds'
                   AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= ut.t_now_utc))
                  OR (NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds'
                      AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= ut.t_now_utc)))
            GROUP BY 1, 2 HAVING fv_last_delay >= 10.0
        ),
        fv_stops AS (
            SELECT f.t_now_utc, f.rid AS fv_rid, s.eva_clean, COALESCE(s.arr_plan_utc, s.dep_plan_utc) AS fv_sched_utc, f.fv_last_delay, f.fv_obs_max_utc
            FROM fv_obs f JOIN _batch_proc_sub s ON s.rid = f.rid
            WHERE COALESCE(s.arr_plan_utc, s.dep_plan_utc) BETWEEN f.t_now_utc - INTERVAL '30 minutes' AND f.t_now_utc + INTERVAL '240 minutes'
        ),
        target_rem_stops AS (
            SELECT rk.id, rk.t_now_utc, rk.ride_instance_id AS rid, rk.t_sched_utc, m.eva_clean AS m_eva_clean, COALESCE(m.arr_plan_utc, m.dep_plan_utc) AS m_sched_utc
            FROM reg_keys rk JOIN _batch_proc_sub m ON rk.ride_instance_id = m.rid AND m.seq <= rk.stop_seq
             AND COALESCE(m.arr_plan_utc, m.dep_plan_utc) BETWEEN rk.t_now_utc - INTERVAL '10 minutes' AND rk.t_sched_utc
        ),
        margins AS (
            SELECT tr.id, tr.t_now_utc, fs.fv_obs_max_utc,
                   (EXTRACT(EPOCH FROM (fs.fv_sched_utc - tr.m_sched_utc)) / 60.0) + fs.fv_last_delay AS eta_margin
            FROM target_rem_stops tr JOIN fv_stops fs ON tr.t_now_utc = fs.t_now_utc AND tr.m_eva_clean = fs.eva_clean AND fs.fv_rid != tr.rid
             AND fs.fv_sched_utc BETWEEN tr.m_sched_utc - INTERVAL '25 minutes' AND tr.m_sched_utc + INTERVAL '10 minutes'
             AND fs.fv_sched_utc BETWEEN tr.t_now_utc - INTERVAL '30 minutes' AND tr.t_sched_utc
        )
        SELECT id, t_now_utc, MAX(fv_obs_max_utc) AS ko_obs_max_utc, CAST(ARG_MIN(eta_margin, ABS(eta_margin)) AS FLOAT) AS fv_conflict_eta_margin
        FROM margins GROUP BY 1, 2
        """
    )

    # 11. IRIS ride + rid + hub (when 2026 HF IRIS feed present)
    if has_iris_rows:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_iris_ride AS
            WITH iris_id AS (SELECT DISTINCT id, t_now_utc FROM {leg_table_name} WHERE service_date >= DATE '2026-10-01'),
            ride_src AS (SELECT * FROM '{iris_path}' WHERE snapshot_ts <= {max_tnow_sql} AND m_ts_utc <= {max_tnow_sql} AND id IN (SELECT DISTINCT id FROM iris_id)),
            per_msg AS (
                SELECT u.id, u.t_now_utc, i.m_id, MAX(i.snapshot_ts) AS msg_snap_max, MAX(i.m_ts_utc) AS msg_mts_max,
                       ARG_MAX(i.m_ts_utc, i.snapshot_ts) AS m_ts_utc,
                       ARG_MAX(i.is_d, i.snapshot_ts) AS is_d, ARG_MAX(i.is_q, i.snapshot_ts) AS is_q,
                       ARG_MAX(i.is_h, i.snapshot_ts) AS is_h, ARG_MAX(i.is_cancel_sig, i.snapshot_ts) AS is_cancel_sig,
                       ARG_MAX(i.is_infra, i.snapshot_ts) AS is_infra, ARG_MAX(i.is_const, i.snapshot_ts) AS is_const,
                       ARG_MAX(i.is_police, i.snapshot_ts) AS is_police, ARG_MAX(i.is_tech, i.snapshot_ts) AS is_tech,
                       ARG_MAX(i.is_turn, i.snapshot_ts) AS is_turn, ARG_MAX(i.is_wait, i.snapshot_ts) AS is_wait,
                       ARG_MAX(i.is_wx, i.snapshot_ts) AS is_wx, ARG_MAX(i.is_stoerung, i.snapshot_ts) AS is_stoerung,
                       ARG_MAX(i.is_streik, i.snapshot_ts) AS is_streik, ARG_MAX(i.is_info, i.snapshot_ts) AS is_info
                FROM iris_id u JOIN ride_src i ON u.id = i.id AND i.snapshot_ts <= u.t_now_utc AND i.m_ts_utc <= u.t_now_utc GROUP BY 1, 2, 3
            )
            SELECT id, t_now_utc, MAX(msg_snap_max) AS iris_ride_ts_max, MAX(msg_mts_max) AS iris_ride_mts_max,
                   CAST(COUNT(*) AS SMALLINT) AS iris_n_causes_ride,
                   CAST(MAX(is_d) AS TINYINT) AS iris_has_d_code, CAST(MAX(is_q) AS TINYINT) AS iris_has_q_code,
                   CAST(MAX(is_h) AS TINYINT) AS iris_has_h_code, CAST(MAX(is_cancel_sig) AS TINYINT) AS iris_has_cancel_code,
                   CAST(GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - MAX(m_ts_utc))) / 60.0) AS FLOAT) AS iris_latest_age_min,
                   CAST(MAX(is_infra) AS TINYINT) AS iris_ride_infra, CAST(MAX(is_const) AS TINYINT) AS iris_ride_construction,
                   CAST(MAX(is_police) AS TINYINT) AS iris_ride_police_med, CAST(MAX(is_tech) AS TINYINT) AS iris_ride_tech_vehicle,
                   CAST(MAX(is_turn) AS TINYINT) AS iris_ride_turnaround, CAST(MAX(is_wait) AS TINYINT) AS iris_ride_wait_conn,
                   CAST(MAX(is_wx) AS TINYINT) AS iris_ride_weather, CAST(MAX(is_stoerung) AS TINYINT) AS iris_ride_stoerung,
                   CAST(MAX(is_streik) AS TINYINT) AS iris_ride_streik, CAST(MAX(is_info) AS TINYINT) AS iris_ride_info,
                   CAST(COALESCE(MAX(CASE WHEN is_infra = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_infra_decay,
                   CAST(COALESCE(MAX(CASE WHEN is_const = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_construction_decay,
                   CAST(COALESCE(MAX(CASE WHEN is_police = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_police_med_decay,
                   CAST(COALESCE(MAX(CASE WHEN is_tech = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_tech_vehicle_decay,
                   CAST(COALESCE(MAX(CASE WHEN is_turn = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_turnaround_decay,
                   CAST(COALESCE(MAX(CASE WHEN is_wait = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_wait_conn_decay,
                   CAST(COALESCE(MAX(CASE WHEN is_wx = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_weather_decay,
                   CAST(COALESCE(MAX(CASE WHEN is_stoerung = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_stoerung_decay
            FROM per_msg GROUP BY 1, 2
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_iris_rid AS
            WITH iris_rid AS (SELECT DISTINCT ride_instance_id AS rid, t_now_utc FROM {leg_table_name} WHERE service_date >= DATE '2026-10-01' AND ride_instance_id IS NOT NULL AND ride_instance_id != ''),
            rid_src AS (SELECT * FROM '{iris_path}' WHERE snapshot_ts <= {max_tnow_sql} AND m_ts_utc <= {max_tnow_sql} AND rid IN (SELECT DISTINCT rid FROM iris_rid)),
            per_msg AS (
                SELECT u.rid, u.t_now_utc, i.m_id, MAX(i.snapshot_ts) AS msg_snap_max, MAX(i.m_ts_utc) AS msg_mts_max,
                       ARG_MAX(i.m_ts_utc, i.snapshot_ts) AS m_ts_utc,
                       ARG_MAX(i.is_cancel_sig, i.snapshot_ts) AS is_cancel_sig,
                       ARG_MAX(i.is_tech, i.snapshot_ts) AS is_tech, ARG_MAX(i.is_infra, i.snapshot_ts) AS is_infra
                FROM iris_rid u JOIN rid_src i ON u.rid = i.rid AND i.snapshot_ts <= u.t_now_utc AND i.m_ts_utc <= u.t_now_utc GROUP BY 1, 2, 3
            )
            SELECT rid, t_now_utc, MAX(msg_snap_max) AS iris_rid_ts_max, MAX(msg_mts_max) AS iris_rid_mts_max,
                   CAST(COUNT(*) AS SMALLINT) AS iris_rid_n_causes,
                   CAST(MAX(is_cancel_sig) AS TINYINT) AS iris_rid_has_cancel_code,
                   CAST(MAX(is_tech) AS TINYINT) AS iris_rid_has_tech_vehicle,
                   CAST(MAX(is_infra) AS TINYINT) AS iris_rid_has_infra,
                   CAST(GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - MAX(m_ts_utc))) / 60.0) AS FLOAT) AS iris_rid_latest_age_min
            FROM per_msg GROUP BY 1, 2
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_iris_hub AS
            WITH iris_eva AS (SELECT DISTINCT eva_clean, t_now_utc FROM {leg_table_name} WHERE service_date >= DATE '2026-10-01'),
            hub_src AS (SELECT * FROM '{iris_path}' WHERE snapshot_ts >= GREATEST(TIMESTAMP '2026-10-01 00:00:00', {min_tnow_sql} - INTERVAL '24 hours') AND snapshot_ts <= {max_tnow_sql} AND m_ts_utc <= {max_tnow_sql}),
            hub_msg AS (
                SELECT u.eva_clean, u.t_now_utc, i.m_id, MAX(i.snapshot_ts) AS msg_snap_max, MAX(i.m_ts_utc) AS msg_mts_max,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '60 minutes' THEN 1 ELSE 0 END) AS in_60m,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN 1 ELSE 0 END) AS in_120m,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_infra ELSE 0 END) AS is_infra,
                       MAX(i.is_const) AS is_const_24h,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_police ELSE 0 END) AS is_police,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_tech ELSE 0 END) AS is_tech,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_turn ELSE 0 END) AS is_turn,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_wait ELSE 0 END) AS is_wait,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_wx ELSE 0 END) AS is_wx,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_stoerung ELSE 0 END) AS is_stoerung,
                       MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_info ELSE 0 END) AS is_info
                FROM iris_eva u JOIN hub_src i ON u.eva_clean = i.eva_clean AND i.snapshot_ts BETWEEN u.t_now_utc - INTERVAL '24 hours' AND u.t_now_utc AND i.m_ts_utc <= u.t_now_utc
                GROUP BY 1, 2, 3
            )
            SELECT eva_clean, t_now_utc, MAX(msg_snap_max) AS iris_hub_ts_max, MAX(msg_mts_max) AS iris_hub_mts_max,
                   CAST(SUM(in_60m) AS SMALLINT) AS iris_hub_active_causes_60m, CAST(SUM(in_120m) AS SMALLINT) AS iris_hub_active_causes_120m,
                   CAST(SUM(is_infra) AS SMALLINT) AS iris_hub_infra_cnt, CAST(SUM(is_const_24h) AS SMALLINT) AS iris_hub_construction_cnt,
                   CAST(SUM(is_police) AS SMALLINT) AS iris_hub_police_med_cnt, CAST(SUM(is_tech) AS SMALLINT) AS iris_hub_tech_vehicle_cnt,
                   CAST(SUM(is_turn) AS SMALLINT) AS iris_hub_turnaround_cnt, CAST(SUM(is_wait) AS SMALLINT) AS iris_hub_wait_conn_cnt,
                   CAST(SUM(is_wx) AS SMALLINT) AS iris_hub_weather_cnt, CAST(SUM(is_stoerung) AS SMALLINT) AS iris_hub_stoerung_cnt,
                   CAST(SUM(is_info) AS SMALLINT) AS iris_hub_info_cnt
            FROM hub_msg GROUP BY 1, 2
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _batch_iris_ride (
                id VARCHAR, t_now_utc TIMESTAMP, iris_ride_ts_max TIMESTAMP, iris_ride_mts_max TIMESTAMP,
                iris_n_causes_ride SMALLINT, iris_has_d_code TINYINT, iris_has_q_code TINYINT,
                iris_has_h_code TINYINT, iris_has_cancel_code TINYINT, iris_latest_age_min FLOAT,
                iris_ride_infra TINYINT, iris_ride_construction TINYINT, iris_ride_police_med TINYINT,
                iris_ride_tech_vehicle TINYINT, iris_ride_turnaround TINYINT, iris_ride_wait_conn TINYINT,
                iris_ride_weather TINYINT, iris_ride_stoerung TINYINT, iris_ride_streik TINYINT, iris_ride_info TINYINT,
                iris_ride_infra_decay FLOAT, iris_ride_construction_decay FLOAT,
                iris_ride_police_med_decay FLOAT, iris_ride_tech_vehicle_decay FLOAT,
                iris_ride_turnaround_decay FLOAT, iris_ride_wait_conn_decay FLOAT,
                iris_ride_weather_decay FLOAT, iris_ride_stoerung_decay FLOAT
            )
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _batch_iris_rid (
                rid VARCHAR, t_now_utc TIMESTAMP, iris_rid_ts_max TIMESTAMP, iris_rid_mts_max TIMESTAMP,
                iris_rid_n_causes SMALLINT, iris_rid_has_cancel_code TINYINT,
                iris_rid_has_tech_vehicle TINYINT, iris_rid_has_infra TINYINT,
                iris_rid_latest_age_min FLOAT
            )
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _batch_iris_hub (
                eva_clean VARCHAR, t_now_utc TIMESTAMP, iris_hub_ts_max TIMESTAMP, iris_hub_mts_max TIMESTAMP,
                iris_hub_active_causes_60m SMALLINT, iris_hub_active_causes_120m SMALLINT,
                iris_hub_infra_cnt SMALLINT, iris_hub_construction_cnt SMALLINT,
                iris_hub_police_med_cnt SMALLINT, iris_hub_tech_vehicle_cnt SMALLINT,
                iris_hub_turnaround_cnt SMALLINT, iris_hub_wait_conn_cnt SMALLINT,
                iris_hub_weather_cnt SMALLINT, iris_hub_stoerung_cnt SMALLINT, iris_hub_info_cnt SMALLINT
            )
            """
        )

    has_iris_feed_expr = "CASE WHEN s.service_date >= DATE '2026-10-01' THEN 1::TINYINT ELSE 0::TINYINT END" if refs["has_iris_feed"] else "0::TINYINT"
    has_clean_plat_src = bool(refs["chg_files"]) or (refs["aux_chg_path"] is not None)
    plat_changed_expr = (
        "COALESCE(plc.clean_platform_changed, 0::TINYINT)"
        if has_clean_plat_src
        else "COALESCE(s.is_platform_changed, 0::TINYINT)"
    )

    # 12. Assemble final v5 feature table (200 cols + strict audit timestamps)
    assembled_sql = f"""
    WITH joined AS (
        SELECT
            s.*,
            CASE WHEN s.train_cat IN ('RE', 'RB', 'S') THEN 1::TINYINT ELSE 0::TINYINT END AS is_reg_calc,
            COALESCE(s.lat, e.lat, g.lat, skg.lat, 51.16::DOUBLE) AS lat_f,
            COALESCE(s.lon, e.lon, g.lon, skg.lon, 10.45::DOUBLE) AS lon_f,
            COALESCE(e.wx_node_id, skg.wx_node_id, 'frankfurt') AS wx_node_id,
            COALESCE(NULLIF(e.federal_state_code, ''), NULLIF(skg.federal_state_code, ''), '') AS fed_state_f,
            COALESCE(g.distance_traveled_km, 0.0::FLOAT) AS dist_km_f,
            COALESCE(g.bearing_deg, 0.0::FLOAT) AS bearing_f,
            COALESCE(
                CASE WHEN s.t_sched_arr_utc IS NOT NULL AND s.t_sched_dep_utc IS NOT NULL
                     THEN CAST(EXTRACT(EPOCH FROM (s.t_sched_dep_utc - s.t_sched_arr_utc)) / 60.0 AS FLOAT)
                     ELSE NULL END,
                g.dwell_sched_min,
                0.0::FLOAT
            ) AS dwell_sched_min_f,
            COALESCE(ov.owner_idx, 0::SMALLINT) AS owner_idx_f,
            COALESCE(lrec.line_rec, crec.cat_rec, 0.0::FLOAT) AS line_avg_rec_per_stop,
            eb.eb_mean_delay, eb.eb_std_delay, eb.eb_p_gt6, eb.eb_p_gt15, eb.eb_p_cancel,
            eb.eb_p_b0, eb.eb_p_b1_2, eb.eb_p_b3_6, eb.eb_p_b6_13, eb.eb_p_b13_35, eb.eb_p_b35p,
            plc.plat_ris_ts AS _audit_plat_ris_ts,
            {plat_changed_expr} AS is_platform_changed_f,
            COALESCE(plc.platform_delta_tracks, 0.0::FLOAT) AS platform_delta_tracks_f,
            ra.roll_hr_max,
            CAST(
                (COALESCE(ra.l_sum_d_24h, 0.0) - COALESCE(ra.l_n_obs_24h, 0) * eb.eb_mean_delay
                 + 10.0 * ((COALESCE(ra.c_sum_d_24h, 0.0) - COALESCE(ra.c_n_obs_24h, 0) * eb.eb_mean_delay) / (COALESCE(ra.c_n_obs_24h, 0) + 20.0)))
                / (COALESCE(ra.l_n_obs_24h, 0) + 10.0)
            AS FLOAT) AS roll_delay_anom_24h_f,
            CAST(
                (COALESCE(ra.l_sum_d_72h, 0.0) - COALESCE(ra.l_n_obs_72h, 0) * eb.eb_mean_delay
                 + 10.0 * ((COALESCE(ra.c_sum_d_72h, 0.0) - COALESCE(ra.c_n_obs_72h, 0) * eb.eb_mean_delay) / (COALESCE(ra.c_n_obs_72h, 0) + 20.0)))
                / (COALESCE(ra.l_n_obs_72h, 0) + 10.0)
            AS FLOAT) AS roll_delay_anom_72h_f,
            CAST(
                (COALESCE(ra.l_sum_d_7d, 0.0) - COALESCE(ra.l_n_obs_7d, 0) * eb.eb_mean_delay
                 + 10.0 * ((COALESCE(ra.c_sum_d_7d, 0.0) - COALESCE(ra.c_n_obs_7d, 0) * eb.eb_mean_delay) / (COALESCE(ra.c_n_obs_7d, 0) + 20.0)))
                / (COALESCE(ra.l_n_obs_7d, 0) + 10.0)
            AS FLOAT) AS roll_delay_anom_7d_f,
            CAST(
                (COALESCE(ra.l_sum_can_24h, 0) - COALESCE(ra.l_n_tot_24h, 0) * eb.eb_p_cancel
                 + 15.0 * ((COALESCE(ra.c_sum_can_24h, 0) - COALESCE(ra.c_n_tot_24h, 0) * eb.eb_p_cancel) / (COALESCE(ra.c_n_tot_24h, 0) + 30.0)))
                / (COALESCE(ra.l_n_tot_24h, 0) + 15.0)
            AS FLOAT) AS roll_cancel_anom_24h_f,
            CAST(
                (COALESCE(ra.l_sum_can_72h, 0) - COALESCE(ra.l_n_tot_72h, 0) * eb.eb_p_cancel
                 + 15.0 * ((COALESCE(ra.c_sum_can_72h, 0) - COALESCE(ra.c_n_tot_72h, 0) * eb.eb_p_cancel) / (COALESCE(ra.c_n_tot_72h, 0) + 30.0)))
                / (COALESCE(ra.l_n_tot_72h, 0) + 15.0)
            AS FLOAT) AS roll_cancel_anom_72h_f,
            CAST(LN(1.0 + COALESCE(ra.l_n_obs_24h, 0)) AS FLOAT) AS log1p_roll_n_24h_f,
            et.eva_tn_day_max,
            CAST((COALESCE(et.can_1d, 0) + 10.0 * eb.eb_p_cancel) / (COALESCE(et.tot_1d, 0) + 10.0) AS FLOAT) AS eva_tn_eb_cancel_rate_f,
            os.owner_obs_max_utc,
            os.owner_cancel_rate_3h AS owner_cancel_rate_3h_f,
            ir.iris_ride_ts_max, ir.iris_ride_mts_max,
            irid.iris_rid_ts_max, irid.iris_rid_mts_max,
            ih.iris_hub_ts_max, ih.iris_hub_mts_max,
            {has_iris_feed_expr} AS has_iris_feed_f,
            COALESCE(ir.iris_n_causes_ride, 0::SMALLINT) AS iris_n_causes_ride_f,
            COALESCE(ir.iris_has_d_code, 0::TINYINT) AS iris_has_d_code_f,
            COALESCE(ir.iris_has_q_code, 0::TINYINT) AS iris_has_q_code_f,
            COALESCE(ir.iris_has_h_code, 0::TINYINT) AS iris_has_h_code_f,
            COALESCE(ir.iris_has_cancel_code, 0::TINYINT) AS iris_has_cancel_code_f,
            ir.iris_latest_age_min AS iris_latest_age_min_f,
            COALESCE(ih.iris_hub_active_causes_60m, 0::SMALLINT) AS iris_hub_active_causes_60m_f,
            COALESCE(ih.iris_hub_active_causes_120m, 0::SMALLINT) AS iris_hub_active_causes_120m_f,
            COALESCE(ir.iris_ride_infra, 0::TINYINT) AS iris_ride_infra_f,
            COALESCE(ir.iris_ride_construction, 0::TINYINT) AS iris_ride_construction_f,
            COALESCE(ir.iris_ride_police_med, 0::TINYINT) AS iris_ride_police_med_f,
            COALESCE(ir.iris_ride_tech_vehicle, 0::TINYINT) AS iris_ride_tech_vehicle_f,
            COALESCE(ir.iris_ride_turnaround, 0::TINYINT) AS iris_ride_turnaround_f,
            COALESCE(ir.iris_ride_wait_conn, 0::TINYINT) AS iris_ride_wait_conn_f,
            COALESCE(ir.iris_ride_weather, 0::TINYINT) AS iris_ride_weather_f,
            COALESCE(ir.iris_ride_stoerung, 0::TINYINT) AS iris_ride_stoerung_f,
            COALESCE(ir.iris_ride_streik, 0::TINYINT) AS iris_ride_streik_f,
            COALESCE(ir.iris_ride_info, 0::TINYINT) AS iris_ride_info_f,
            COALESCE(ir.iris_ride_infra_decay, 0.0::FLOAT) AS iris_ride_infra_decay_f,
            COALESCE(ir.iris_ride_construction_decay, 0.0::FLOAT) AS iris_ride_construction_decay_f,
            COALESCE(ir.iris_ride_police_med_decay, 0.0::FLOAT) AS iris_ride_police_med_decay_f,
            COALESCE(ir.iris_ride_tech_vehicle_decay, 0.0::FLOAT) AS iris_ride_tech_vehicle_decay_f,
            COALESCE(ir.iris_ride_turnaround_decay, 0.0::FLOAT) AS iris_ride_turnaround_decay_f,
            COALESCE(ir.iris_ride_wait_conn_decay, 0.0::FLOAT) AS iris_ride_wait_conn_decay_f,
            COALESCE(ir.iris_ride_weather_decay, 0.0::FLOAT) AS iris_ride_weather_decay_f,
            COALESCE(ir.iris_ride_stoerung_decay, 0.0::FLOAT) AS iris_ride_stoerung_decay_f,
            COALESCE(ih.iris_hub_infra_cnt, 0::SMALLINT) AS iris_hub_infra_cnt_f,
            COALESCE(ih.iris_hub_construction_cnt, 0::SMALLINT) AS iris_hub_construction_cnt_f,
            COALESCE(ih.iris_hub_police_med_cnt, 0::SMALLINT) AS iris_hub_police_med_cnt_f,
            COALESCE(ih.iris_hub_tech_vehicle_cnt, 0::SMALLINT) AS iris_hub_tech_vehicle_cnt_f,
            COALESCE(ih.iris_hub_turnaround_cnt, 0::SMALLINT) AS iris_hub_turnaround_cnt_f,
            COALESCE(ih.iris_hub_wait_conn_cnt, 0::SMALLINT) AS iris_hub_wait_conn_cnt_f,
            COALESCE(ih.iris_hub_weather_cnt, 0::SMALLINT) AS iris_hub_weather_cnt_f,
            COALESCE(ih.iris_hub_stoerung_cnt, 0::SMALLINT) AS iris_hub_stoerung_cnt_f,
            COALESCE(ih.iris_hub_info_cnt, 0::SMALLINT) AS iris_hub_info_cnt_f,
            COALESCE(irid.iris_rid_n_causes, 0::SMALLINT) AS iris_rid_n_causes_f,
            COALESCE(irid.iris_rid_has_cancel_code, 0::TINYINT) AS iris_rid_has_cancel_code_f,
            COALESCE(irid.iris_rid_has_tech_vehicle, 0::TINYINT) AS iris_rid_has_tech_vehicle_f,
            COALESCE(irid.iris_rid_has_infra, 0::TINYINT) AS iris_rid_has_infra_f,
            irid.iris_rid_latest_age_min AS iris_rid_latest_age_min_f,
            trj.traj_obs_max_utc,
            trj.skip_ris_ts_max,
            trj.d_obs_origin AS d_obs_origin_f,
            trj.d_obs_max_so_far AS d_obs_max_so_far_f,
            trj.d_obs_min_so_far AS d_obs_min_so_far_f,
            trj.d_obs_delta_3stops AS d_obs_delta_3stops_f,
            COALESCE(trj.n_stops_gained_delay, 0::SMALLINT) AS n_stops_gained_delay_f,
            trj.frac_stops_late AS frac_stops_late_f,
            COALESCE(trj.n_upstream_stops_canceled, 0::SMALLINT) AS n_upstream_stops_canceled_f,
            COALESCE(trj.rem_dwell_slack_ahead_min, 0.0::FLOAT) AS rem_dwell_slack_ahead_min_f,
            COALESCE(trj.skipped_stops_ahead, 0::SMALLINT) AS skipped_stops_ahead_f,
            COALESCE(trj.bypassed_sched_min, 0.0::FLOAT) AS bypassed_sched_min_f,
            COALESCE(trj.is_kopfbahnhof_reversal, 0::TINYINT) AS is_kopfbahnhof_reversal_f,
            CAST(GREATEST(0, COALESCE(rm.planned_max_seq, s.stop_seq) - s.stop_seq) AS SMALLINT) AS stops_to_terminus_f,
            CAST(CASE WHEN rm.planned_max_seq IS NOT NULL AND s.stop_seq >= rm.planned_max_seq THEN 1 ELSE 0 END AS TINYINT) AS is_terminus_stop_f,
            CAST(CASE WHEN s.has_obs_upstream = 0 AND rm.first_dep_utc IS NOT NULL AND rm.first_dep_utc <= s.t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END AS TINYINT) AS is_overdue_ghost_f,
            CAST(CASE WHEN s.has_obs_upstream = 0 AND rm.first_dep_utc IS NOT NULL AND rm.first_dep_utc <= s.t_now_utc - INTERVAL '90 seconds'
                      THEN GREATEST(0.0, EXTRACT(EPOCH FROM (s.t_now_utc - rm.first_dep_utc)) / 60.0)
                      ELSE 0.0 END AS FLOAT) AS overdue_ghost_min_f,
            COALESCE(rm.is_inbound_crossborder, 0::TINYINT) AS is_inbound_crossborder_f,
            COALESCE(rm.is_outbound_crossborder, 0::TINYINT) AS is_outbound_crossborder_f,
            COALESCE(rm.border_country, 0::TINYINT) AS border_country_f,
            CAST(CASE WHEN COALESCE(rm.is_inbound_crossborder, 0) = 1 AND s.has_obs_upstream = 0 THEN 1 ELSE 0 END AS TINYINT) AS has_foreign_blindspot_f,
            COALESCE(rm.is_basel_sbb_pofalla_risk, 0::TINYINT) AS is_basel_sbb_pofalla_risk_f,
            COALESCE(rm.is_fluegelung, 0::TINYINT) AS is_fluegelung_f,
            wp.wing_obs_max_utc,
            wp.wing_partner_delay AS wing_partner_delay_f,
            fvd.fv_disr_obs_max_utc,
            COALESCE(fvd.same_corridor_fv_disrupted, 0::TINYINT) AS same_corridor_fv_disrupted_f,
            ost.st_obs_max_utc,
            COALESCE(ost.oncoming_st_max_delay, 0.0::FLOAT) AS oncoming_st_max_delay_f,
            COALESCE(ost.oncoming_st_ge5m, 0::SMALLINT) AS oncoming_st_ge5m_f,
            COALESCE(ost.oncoming_st_ge15m, 0::SMALLINT) AS oncoming_st_ge15m_f,
            hs.hub_obs_max_utc,
            hs.hub_late_15m AS hub_late_15m_f, hs.hub_late_60m AS hub_late_60m_f, hs.hub_late_180m AS hub_late_180m_f,
            CAST(hs.hub_late_15m - hs.hub_late_60m AS FLOAT) AS hub_shock_trend_f,
            hs.hub_p90_delay_60m AS hub_p90_delay_60m_f, hs.hub_cancel_rate_60m AS hub_cancel_rate_60m_f,
            ls.line_obs_max_utc, ls.line_cancel_rate_60m AS line_cancel_rate_60m_f,
            cs.seg_obs_max_utc, COALESCE(cs.seg_late_60m, ls.line_late_60m) AS corridor_late_60m_f,
            fvm.ko_obs_max_utc, fvm.fv_conflict_eta_margin AS fv_conflict_eta_margin_f,
            COALESCE(um.umlauf_matched, 0::TINYINT) AS umlauf_matched_f,
            COALESCE(um.umlauf_score, 0.0::FLOAT) AS umlauf_score_f,
            COALESCE(um.umlauf_dwell_min, 0.0::FLOAT) AS umlauf_dwell_min_f,
            um.umlauf_d_obs AS umlauf_d_obs_f, um.umlauf_v_delay AS umlauf_v_delay_f, um.umlauf_pred_overrun_min AS umlauf_pred_overrun_min_f,
            COALESCE(um.umlauf_d_ris, 0.0::FLOAT) AS umlauf_d_ris_f,
            COALESCE(um.umlauf_is_canceled_ris, 0::TINYINT) AS umlauf_is_canceled_ris_f,
            um.umlauf_obs_max_utc, um.umlauf_ris_ts_utc,
            COALESCE(seg_in.seg_tracks, seg_out.seg_tracks, hub.fb_tracks, 2.0::FLOAT) AS seg_tracks_f,
            COALESCE(seg_in.seg_single_track, seg_out.seg_single_track, hub.fb_single_track, 0::TINYINT) AS seg_single_track_f,
            COALESCE(seg_in.seg_has_passing_loop, seg_out.seg_has_passing_loop, hub.fb_has_passing_loop, 0::TINYINT) AS seg_has_passing_loop_f,
            COALESCE(seg_in.seg_has_nonstop_overtaking, seg_out.seg_has_nonstop_overtaking, hub.fb_has_nonstop_overtaking, 0::TINYINT) AS seg_has_nonstop_overtaking_f,
            COALESCE(seg_in.seg_is_nbs, seg_out.seg_is_nbs, hub.fb_is_nbs, 0::TINYINT) AS seg_is_nbs_f,
            COALESCE(seg_in.seg_has_mixed_traffic, seg_out.seg_has_mixed_traffic, hub.fb_has_mixed_traffic, 0::TINYINT) AS seg_has_mixed_traffic_f,
            COALESCE(seg_in.seg_sched_reserve_min, seg_out.seg_sched_reserve_min, hub.fb_sched_reserve_min, 0.0::FLOAT) AS seg_sched_reserve_min_f,
            COALESCE(seg_in.seg_sched_reserve_pct, seg_out.seg_sched_reserve_pct, hub.fb_sched_reserve_pct, 0.0::FLOAT) AS seg_sched_reserve_pct_f,
            COALESCE(seg_in.seg_haversine_km, seg_out.seg_haversine_km, hub.fb_haversine_km, 0.0::FLOAT) AS seg_haversine_km_f,
            COALESCE(seg_in.seg_maxspeed, seg_out.seg_maxspeed, hub.fb_maxspeed, 120.0::FLOAT) AS seg_maxspeed_f,
            COALESCE(hub.hub_in_deg, 2::SMALLINT) AS hub_in_deg_f,
            COALESCE(hub.hub_out_deg, 2::SMALLINT) AS hub_out_deg_f,
            COALESCE(hub.hub_n_platforms, 2::SMALLINT) AS hub_n_platforms_f,
            COALESCE(hub.hub_has_sbahn_and_fv, 0::TINYINT) AS hub_has_sbahn_and_fv_f
        FROM {leg_table_name} s
        LEFT JOIN ref_eva e ON s.eva_clean = e.eva_clean
        LEFT JOIN ref_sk_geo skg ON s.station_key = skg.station_key
        LEFT JOIN read_parquet('{ride_geom_path}') g ON s.ride_instance_id = g.rid AND s.stop_seq = g.seq
        LEFT JOIN read_parquet('{ride_meta_path}') rm ON s.ride_instance_id = rm.rid AND s.stop_seq = rm.seq
        LEFT JOIN ref_owner_vocab ov ON s.train_owner = ov.train_owner
        LEFT JOIN ref_cat_recovery crec ON s.train_cat = crec.train_cat
        LEFT JOIN ref_line_recovery lrec ON s.train_cat = lrec.train_cat AND s.line_number = lrec.line_clean
        LEFT JOIN _batch_eb_tbl eb
          ON s.station_key = eb.station_key AND s.train_cat = eb.train_cat
         AND s.tod_bucket = eb.tod_bucket AND s.is_weekend = eb.is_weekend
         AND s.stop_seq = eb.stop_seq AND s.line_number = eb.line_number
        LEFT JOIN _batch_plat_clean plc ON s.id = plc.id AND s.t_now_utc = plc.t_now_utc AND s.is_arr = plc.is_arr
        LEFT JOIN _batch_rolling_anom ra
          ON s.station_key = ra.station_key AND s.train_cat = ra.train_cat
         AND s.line_number = ra.line_number AND s.t_now_utc = ra.t_now_utc
        LEFT JOIN _batch_eva_tn_eb et
          ON s.eva_clean = et.eva_clean AND s.train_number = et.train_number AND s.t_now_utc = et.t_now_utc
        LEFT JOIN _batch_owner_shock os
          ON s.train_owner = os.train_owner AND s.t_now_utc = os.t_now_utc
        LEFT JOIN _batch_iris_ride ir ON s.id = ir.id AND s.t_now_utc = ir.t_now_utc
        LEFT JOIN _batch_iris_rid irid ON s.ride_instance_id = irid.rid AND s.t_now_utc = irid.t_now_utc
        LEFT JOIN _batch_iris_hub ih ON s.eva_clean = ih.eva_clean AND s.t_now_utc = ih.t_now_utc
        LEFT JOIN _batch_traj trj ON s.ride_instance_id = trj.ride_instance_id AND s.stop_seq = trj.stop_seq AND s.t_now_utc = trj.t_now_utc
        LEFT JOIN _batch_hub_shock hs ON s.station_key = hs.station_key AND s.t_now_utc = hs.t_now_utc
        LEFT JOIN _batch_line_shock ls ON s.train_cat = ls.train_cat AND s.line_number = ls.line_number AND s.t_now_utc = ls.t_now_utc
        LEFT JOIN _batch_umlauf_live um ON s.ride_instance_id = um.b_rid AND s.t_now_utc = um.t_now_utc
        LEFT JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
        LEFT JOIN _batch_corridor_shock cs ON radj.prev_station_key = cs.from_sk AND s.station_key = cs.to_sk AND s.t_now_utc = cs.t_now_utc
        LEFT JOIN _batch_fv_disrupted fvd ON s.id = fvd.id AND s.t_now_utc = fvd.t_now_utc
        LEFT JOIN _batch_oncoming_st ost ON s.id = ost.id AND s.t_now_utc = ost.t_now_utc
        LEFT JOIN _batch_wing_partner wp ON s.id = wp.id AND s.t_now_utc = wp.t_now_utc
        LEFT JOIN _batch_fv_margin fvm ON s.id = fvm.id AND s.t_now_utc = fvm.t_now_utc
        LEFT JOIN ref_corridor_seg seg_in ON radj.prev_station_key = seg_in.from_station_key AND s.station_key = seg_in.to_station_key
        LEFT JOIN ref_corridor_seg seg_out ON radj.prev_station_key IS NULL AND s.station_key = seg_out.from_station_key AND radj.next_station_key = seg_out.to_station_key
        LEFT JOIN ref_corridor_hub hub ON s.station_key = hub.station_key
    ),
    with_wx_cal AS (
        SELECT
            j.*,
            wx.weather_ts_utc,
            CAST(CASE WHEN wx.weather_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_weather_f,
            CASE WHEN j.is_reg_calc = 1 THEN NULL::FLOAT ELSE wx.wx_temp_c END AS wx_temp_c_gated,
            wx.wx_temp_c AS wx_temp_c_raw,
            wx.wx_wind_gust_kmh, wx.wx_wind_speed_kmh, wx.wx_precip_mm,
            COALESCE(wx.wx_snow_flag, 0::TINYINT) AS wx_snow_flag_f,
            CAST(CASE WHEN j.is_reg_calc = 1 THEN 0.0 ELSE SIN(2.0 * PI() * (EXTRACT(ISODOW FROM j.t_sched_local) - 1.0) / 7.0) END AS FLOAT) AS dow_sin_f,
            CAST(CASE WHEN j.is_reg_calc = 1 THEN 0.0 ELSE COS(2.0 * PI() * (EXTRACT(ISODOW FROM j.t_sched_local) - 1.0) / 7.0) END AS FLOAT) AS dow_cos_f,
            CAST(CASE WHEN EXTRACT(ISODOW FROM j.t_sched_local) = 5 AND EXTRACT(HOUR FROM j.t_sched_local) BETWEEN 13 AND 20 THEN 1 ELSE 0 END AS TINYINT) AS is_friday_pm_f,
            CAST(CASE WHEN EXTRACT(ISODOW FROM j.t_sched_local) = 7 AND EXTRACT(HOUR FROM j.t_sched_local) BETWEEN 15 AND 22 THEN 1 ELSE 0 END AS TINYINT) AS is_sunday_pm_f,
            CAST(GREATEST(COALESCE(cd.is_nat_holiday, 0), COALESCE(cs2.is_state_holiday, 0)) AS TINYINT) AS is_public_holiday_f,
            CAST(COALESCE(cd.is_bridge_day, 0) AS TINYINT) AS is_bridge_day_f,
            CAST(COALESCE(cs2.is_ferien_local, 0) AS TINYINT) AS is_ferien_local_f,
            CAST(CASE WHEN j.is_reg_calc = 1 THEN 0.0 ELSE COALESCE(cd.ferien_pop_share, 0.0) END AS FLOAT) AS ferien_pop_share_f
        FROM joined j
        LEFT JOIN ref_weather wx ON j.wx_node_id = wx.wx_node_id AND date_trunc('hour', j.t_now_utc) = wx.weather_ts_utc
        LEFT JOIN ref_calendar_date cd ON CAST(j.t_sched_local AS DATE) = cd.cal_date
        LEFT JOIN ref_calendar_state cs2 ON CAST(j.t_sched_local AS DATE) = cs2.cal_date AND j.fed_state_f = cs2.federal_state_code
    ),
    final AS (
        SELECT
            row_id, id, t_now_utc,
            GREATEST(iris_ride_ts_max, iris_hub_ts_max, iris_rid_ts_max) AS _audit_iris_ts_max,
            GREATEST(iris_ride_mts_max, iris_hub_mts_max, iris_rid_mts_max) AS _audit_iris_mts_max,
            weather_ts_utc AS _audit_weather_ts_utc,
            umlauf_obs_max_utc AS _audit_umlauf_obs_max_utc,
            GREATEST(umlauf_ris_ts_utc, _audit_plat_ris_ts, skip_ris_ts_max) AS _audit_umlauf_ris_ts_utc,
            GREATEST(traj_obs_max_utc, hub_obs_max_utc, line_obs_max_utc, seg_obs_max_utc, ko_obs_max_utc, fv_disr_obs_max_utc, st_obs_max_utc, wing_obs_max_utc, owner_obs_max_utc) AS _audit_proc_obs_max_utc,
            roll_hr_max AS _audit_roll_hr_max,
            CAST(FLOOR(EPOCH(t_now_utc - INTERVAL '90 seconds') / 3600.0) AS BIGINT) - 1 AS _audit_roll_hr_limit,
            eva_tn_day_max AS _audit_eva_tn_day_max,
            CAST(FLOOR(EPOCH(t_now_utc - INTERVAL '1 day') / 86400.0) AS BIGINT) - 1 AS _audit_eva_tn_day_limit,
            -- v1 Tier 1
            CAST(d_ris AS FLOAT) AS d_ris,
            CAST(d_obs_upstream AS FLOAT) AS d_obs_upstream,
            CAST(d_obs_arr_last AS FLOAT) AS d_obs_arr_last,
            CAST(d_obs_dep_last AS FLOAT) AS d_obs_dep_last,
            CAST(COALESCE(v_delay, 0.0) AS FLOAT) AS v_delay,
            CAST(dwell_recovery_min AS FLOAT) AS dwell_recovery_min,
            CAST(h_arr_min AS FLOAT) AS h_arr_min,
            CAST(LN(1.0 + GREATEST(0.0, h_arr_min)) AS FLOAT) AS log1p_h_arr_min,
            CAST(SQRT(GREATEST(0.0, h_arr_min)) AS FLOAT) AS sqrt_h_arr_min,
            CAST(ris_age_min AS FLOAT) AS ris_age_min,
            CAST(obs_age_min AS FLOAT) AS obs_age_min,
            CAST(has_ris_snapshot AS TINYINT) AS has_ris_snapshot,
            CAST(has_obs_upstream AS TINYINT) AS has_obs_upstream,
            is_platform_changed_f AS is_platform_changed,
            CAST(is_canceled_ris AS TINYINT) AS is_canceled_ris,
            CAST(COALESCE(hub_late_rate_at_tnow, 0.0) AS FLOAT) AS hub_late_rate_at_tnow,
            CAST(elapsed_stops AS SMALLINT) AS elapsed_stops,
            CAST(stops_remaining AS SMALLINT) AS stops_remaining,
            CAST(LEAST(32767, GREATEST(0, stop_seq)) AS SMALLINT) AS stop_seq,
            CAST(CAST(elapsed_stops AS DOUBLE) / GREATEST(1.0, CAST(elapsed_stops + stops_remaining AS DOUBLE)) AS FLOAT) AS frac_done,
            CAST(SIN(2.0 * PI() * (EXTRACT(HOUR FROM t_sched_local) * 60.0 + EXTRACT(MINUTE FROM t_sched_local)) / 1440.0) AS FLOAT) AS tod_sin,
            CAST(COS(2.0 * PI() * (EXTRACT(HOUR FROM t_sched_local) * 60.0 + EXTRACT(MINUTE FROM t_sched_local)) / 1440.0) AS FLOAT) AS tod_cos,
            CAST(is_weekend AS TINYINT) AS is_weekend,
            CAST(lat_f AS FLOAT) AS lat,
            CAST(lon_f AS FLOAT) AS lon,
            CAST(hist_sep_mean_delay AS FLOAT) AS hist_sep_mean_delay,
            CAST(hist_sep_gt6_rate AS FLOAT) AS hist_sep_gt6_rate,
            CAST(hist_sep_cancel_rate AS FLOAT) AS hist_sep_cancel_rate,
            dist_km_f AS dist_km,
            bearing_f AS bearing,
            dwell_sched_min_f AS dwell_sched_min,
            is_reg_calc AS is_regional,
            CAST(CASE train_cat WHEN 'ICE' THEN 1 WHEN 'IC' THEN 2 WHEN 'RE' THEN 3 WHEN 'RB' THEN 4 WHEN 'S' THEN 5 ELSE 0 END AS TINYINT) AS cat_idx,
            owner_idx_f AS owner_idx,
            CAST(tod_bucket AS TINYINT) AS tod_bucket,
            CAST(eb_mean_delay AS FLOAT) AS eb_mean_delay, CAST(eb_std_delay AS FLOAT) AS eb_std_delay,
            CAST(eb_p_gt6 AS FLOAT) AS eb_p_gt6, CAST(eb_p_gt15 AS FLOAT) AS eb_p_gt15, CAST(eb_p_cancel AS FLOAT) AS eb_p_cancel,
            CAST(eb_p_b0 AS FLOAT) AS eb_p_b0, CAST(eb_p_b1_2 AS FLOAT) AS eb_p_b1_2, CAST(eb_p_b3_6 AS FLOAT) AS eb_p_b3_6,
            CAST(eb_p_b6_13 AS FLOAT) AS eb_p_b6_13, CAST(eb_p_b13_35 AS FLOAT) AS eb_p_b13_35, CAST(eb_p_b35p AS FLOAT) AS eb_p_b35p,
            CAST(d_ris - eb_mean_delay AS FLOAT) AS ris_minus_eb,
            has_iris_feed_f AS has_iris_feed,
            iris_n_causes_ride_f AS iris_n_causes_ride,
            iris_has_d_code_f AS iris_has_d_code, iris_has_q_code_f AS iris_has_q_code,
            iris_has_h_code_f AS iris_has_h_code, iris_has_cancel_code_f AS iris_has_cancel_code,
            iris_latest_age_min_f AS iris_latest_age_min,
            iris_hub_active_causes_60m_f AS iris_hub_active_causes_60m,
            iris_hub_active_causes_120m_f AS iris_hub_active_causes_120m,
            iris_ride_infra_f AS iris_ride_infra, iris_ride_construction_f AS iris_ride_construction,
            iris_ride_police_med_f AS iris_ride_police_med, iris_ride_tech_vehicle_f AS iris_ride_tech_vehicle,
            iris_ride_turnaround_f AS iris_ride_turnaround, iris_ride_wait_conn_f AS iris_ride_wait_conn,
            iris_ride_weather_f AS iris_ride_weather,
            iris_ride_infra_decay_f AS iris_ride_infra_decay, iris_ride_construction_decay_f AS iris_ride_construction_decay,
            iris_ride_police_med_decay_f AS iris_ride_police_med_decay, iris_ride_tech_vehicle_decay_f AS iris_ride_tech_vehicle_decay,
            iris_ride_turnaround_decay_f AS iris_ride_turnaround_decay, iris_ride_wait_conn_decay_f AS iris_ride_wait_conn_decay,
            iris_ride_weather_decay_f AS iris_ride_weather_decay,
            iris_hub_infra_cnt_f AS iris_hub_infra_cnt, iris_hub_construction_cnt_f AS iris_hub_construction_cnt,
            iris_hub_police_med_cnt_f AS iris_hub_police_med_cnt, iris_hub_tech_vehicle_cnt_f AS iris_hub_tech_vehicle_cnt,
            iris_hub_turnaround_cnt_f AS iris_hub_turnaround_cnt, iris_hub_wait_conn_cnt_f AS iris_hub_wait_conn_cnt,
            iris_hub_weather_cnt_f AS iris_hub_weather_cnt,
            -- v2 Tier 1
            d_obs_origin_f AS d_obs_origin, d_obs_max_so_far_f AS d_obs_max_so_far,
            d_obs_min_so_far_f AS d_obs_min_so_far, d_obs_delta_3stops_f AS d_obs_delta_3stops,
            n_stops_gained_delay_f AS n_stops_gained_delay, frac_stops_late_f AS frac_stops_late,
            CAST(stops_remaining * line_avg_rec_per_stop - (CASE WHEN is_kopfbahnhof_reversal_f = 1 THEN 4.5 ELSE 0.0 END) AS FLOAT) AS rem_recovery_capacity,
            CAST(LN(1.0 + LEAST(720.0, GREATEST(0.0, h_arr_min))) AS FLOAT) AS h_arr_log1p,
            CAST(LEAST(210.0, GREATEST(0.0, h_arr_min)) AS FLOAT) AS h_arr_clamped_210,
            CAST(GREATEST(0.0, h_arr_min - 210.0) AS FLOAT) AS h_over_210,
            iris_ride_stoerung_f AS iris_ride_stoerung, iris_ride_streik_f AS iris_ride_streik, iris_ride_info_f AS iris_ride_info,
            iris_ride_stoerung_decay_f AS iris_ride_stoerung_decay,
            iris_hub_stoerung_cnt_f AS iris_hub_stoerung_cnt, iris_hub_info_cnt_f AS iris_hub_info_cnt,
            hub_late_15m_f AS hub_late_15m, hub_late_60m_f AS hub_late_60m, hub_late_180m_f AS hub_late_180m,
            hub_shock_trend_f AS hub_shock_trend, hub_p90_delay_60m_f AS hub_p90_delay_60m,
            hub_cancel_rate_60m_f AS hub_cancel_rate_60m, line_cancel_rate_60m_f AS line_cancel_rate_60m,
            corridor_late_60m_f AS corridor_late_60m,
            -- v3 Tier 1
            roll_delay_anom_24h_f AS roll_delay_anom_24h,
            roll_delay_anom_72h_f AS roll_delay_anom_72h,
            roll_delay_anom_7d_f AS roll_delay_anom_7d,
            roll_cancel_anom_24h_f AS roll_cancel_anom_24h,
            roll_cancel_anom_72h_f AS roll_cancel_anom_72h,
            log1p_roll_n_24h_f AS log1p_roll_n_24h,
            dow_sin_f AS dow_sin,
            dow_cos_f AS dow_cos,
            is_friday_pm_f AS is_friday_pm,
            is_sunday_pm_f AS is_sunday_pm,
            is_public_holiday_f AS is_public_holiday,
            is_bridge_day_f AS is_bridge_day,
            is_ferien_local_f AS is_ferien_local,
            ferien_pop_share_f AS ferien_pop_share,
            stops_to_terminus_f AS stops_to_terminus,
            is_terminus_stop_f AS is_terminus_stop,
            platform_delta_tracks_f AS platform_delta_tracks,
            -- v4 Tier 1
            rem_dwell_slack_ahead_min_f AS rem_dwell_slack_ahead_min,
            n_upstream_stops_canceled_f AS n_upstream_stops_canceled,
            is_overdue_ghost_f AS is_overdue_ghost,
            overdue_ghost_min_f AS overdue_ghost_min,
            eva_tn_eb_cancel_rate_f AS eva_tn_eb_cancel_rate,
            owner_cancel_rate_3h_f AS owner_cancel_rate_3h,
            skipped_stops_ahead_f AS skipped_stops_ahead,
            bypassed_sched_min_f AS bypassed_sched_min,
            CAST(CASE WHEN d_obs_upstream IS NOT NULL THEN CAST(d_ris AS DOUBLE) - CAST(d_obs_upstream AS DOUBLE) ELSE NULL END AS FLOAT) AS ris_vs_obs_diff,
            CAST(CASE WHEN obs_age_min IS NOT NULL AND ris_age_min IS NOT NULL THEN CAST(obs_age_min AS DOUBLE) - CAST(ris_age_min AS DOUBLE) ELSE NULL END AS FLOAT) AS obs_ris_age_diff,
            CAST(CASE WHEN d_obs_upstream IS NOT NULL THEN CAST(d_obs_upstream AS DOUBLE) * EXP(-GREATEST(0.0, COALESCE(CAST(obs_age_min AS DOUBLE), 0.0)) / 60.0) ELSE NULL END AS FLOAT) AS d_obs_decayed,
            CAST(ASINH(CAST(d_ris AS DOUBLE) / 10.0) AS FLOAT) AS asinh_d_ris,
            CAST(CASE WHEN d_obs_upstream IS NOT NULL THEN ASINH(CAST(d_obs_upstream AS DOUBLE) / 10.0) ELSE NULL END AS FLOAT) AS asinh_d_obs_upstream,
            CAST(CASE WHEN umlauf_d_obs_f IS NOT NULL THEN ASINH(CAST(umlauf_d_obs_f AS DOUBLE) / 10.0) ELSE NULL END AS FLOAT) AS asinh_umlauf_d_obs,
            CAST(ASINH(CAST(COALESCE(max_conflict_fv_delay, 0.0) AS DOUBLE) / 10.0) AS FLOAT) AS asinh_max_conflict_fv_delay,
            -- v5 Tier 1 additions (11 strictly unique causal columns)
            CAST(d_ris_vel_per_h AS FLOAT) AS d_ris_vel_per_h,
            CAST(COALESCE(d_ris_update_count, 0) AS SMALLINT) AS d_ris_update_count,
            CAST(CASE WHEN ris_age_min IS NOT NULL AND d_ris IS NOT NULL AND d_obs_upstream IS NOT NULL
                      THEN EXP(-GREATEST(CAST(ris_age_min AS DOUBLE), 0.0) / 20.0) * (CAST(d_ris AS DOUBLE) - CAST(d_obs_upstream AS DOUBLE))
                      ELSE NULL END AS FLOAT) AS ris_fresh_x_obs,
            CAST(COALESCE(platform_changed_upstream, 0) AS TINYINT) AS platform_changed_upstream,
            CAST(COALESCE(has_msg_code, 0) AS TINYINT) AS has_msg_code,
            CAST(COALESCE(n_msg_codes, 0) AS SMALLINT) AS n_msg_codes,
            CAST(COALESCE(msg_infra_fault, 0) AS TINYINT) AS msg_infra_fault,
            CAST(COALESCE(msg_rolling_stock, 0) AS TINYINT) AS msg_rolling_stock,
            CAST(COALESCE(msg_dispatch_congestion, 0) AS TINYINT) AS msg_dispatch_congestion,
            CAST(COALESCE(msg_weather_external, 0) AS TINYINT) AS msg_weather_external,
            CAST(COALESCE(msg_cancellation_notice, 0) AS TINYINT) AS msg_cancellation_notice,
            -- v1 Tier 2
            umlauf_matched_f AS umlauf_matched, umlauf_score_f AS umlauf_score, umlauf_dwell_min_f AS umlauf_dwell_min,
            umlauf_d_obs_f AS umlauf_d_obs, umlauf_d_ris_f AS umlauf_d_ris, umlauf_is_canceled_ris_f AS umlauf_is_canceled_ris,
            CAST(CASE WHEN umlauf_matched_f = 1 THEN GREATEST(0.0, COALESCE(umlauf_d_obs_f, umlauf_d_ris_f, 0.0) - GREATEST(5.0, 0.4 * umlauf_dwell_min_f)) ELSE 0.0 END AS FLOAT) AS umlauf_inherited_lb,
            CAST(CASE WHEN umlauf_matched_f = 1 THEN 1.0 / (1.0 + EXP(-(COALESCE(umlauf_d_obs_f, umlauf_d_ris_f, 0.0) - umlauf_dwell_min_f + 4.0) / 3.0)) ELSE 0.0 END AS FLOAT) AS umlauf_short_turn_risk,
            seg_tracks_f AS seg_tracks, seg_single_track_f AS seg_single_track, seg_has_passing_loop_f AS seg_has_passing_loop,
            seg_has_nonstop_overtaking_f AS seg_has_nonstop_overtaking, seg_is_nbs_f AS seg_is_nbs, seg_has_mixed_traffic_f AS seg_has_mixed_traffic,
            seg_sched_reserve_min_f AS seg_sched_reserve_min, seg_sched_reserve_pct_f AS seg_sched_reserve_pct,
            seg_haversine_km_f AS seg_haversine_km, seg_maxspeed_f AS seg_maxspeed,
            hub_in_deg_f AS hub_in_deg, hub_out_deg_f AS hub_out_deg, hub_n_platforms_f AS hub_n_platforms,
            hub_has_sbahn_and_fv_f AS hub_has_sbahn_and_fv,
            CAST(stops_remaining * seg_sched_reserve_min_f AS FLOAT) AS rem_reserve_est,
            CAST(COALESCE(n_conflict_fv_late, 0) AS SMALLINT) AS n_conflict_fv_late,
            CAST(COALESCE(max_conflict_fv_delay, 0.0) AS FLOAT) AS max_conflict_fv_delay,
            CAST(COALESCE(knockon_upstream_ice_late, 0) AS TINYINT) AS knockon_upstream_ice_late,
            CAST((CASE WHEN train_cat IN ('RE', 'RB', 'S') THEN 1.0 ELSE 0.0 END) * seg_has_nonstop_overtaking_f * COALESCE(n_conflict_fv_late, 0) * (1.0 + seg_single_track_f) AS FLOAT) AS overtake_vulnerability,
            has_weather_f AS has_weather, wx_temp_c_gated AS wx_temp_c, wx_wind_gust_kmh, wx_wind_speed_kmh, wx_precip_mm, wx_snow_flag_f AS wx_snow_flag,
            CAST(COALESCE(GREATEST(0.0, wx_wind_gust_kmh - 55.0) * seg_is_nbs_f, 0.0) AS FLOAT) AS wx_storm_nbs_risk,
            CAST(CASE WHEN wx_temp_c_raw IS NOT NULL AND wx_temp_c_raw <= 2.0 THEN (2.0 - wx_temp_c_raw) * (1.0 + 2.0 * wx_snow_flag_f + LEAST(COALESCE(wx_precip_mm, 0.0), 5.0)) ELSE 0.0 END AS FLOAT) AS wx_switch_freeze_risk,
            CAST(CASE WHEN wx_temp_c_raw IS NOT NULL THEN GREATEST(0.0, wx_temp_c_raw - 28.0) ELSE 0.0 END AS FLOAT) AS wx_heat_rail_risk,
            -- v2 Tier 2
            fv_conflict_eta_margin_f AS fv_conflict_eta_margin,
            umlauf_v_delay_f AS umlauf_v_delay,
            umlauf_pred_overrun_min_f AS umlauf_pred_overrun_min,
            -- v3 Tier 2
            same_corridor_fv_disrupted_f AS same_corridor_fv_disrupted,
            is_inbound_crossborder_f AS is_inbound_crossborder,
            is_outbound_crossborder_f AS is_outbound_crossborder,
            border_country_f AS border_country,
            has_foreign_blindspot_f AS has_foreign_blindspot,
            is_basel_sbb_pofalla_risk_f AS is_basel_sbb_pofalla_risk,
            oncoming_st_max_delay_f AS oncoming_st_max_delay,
            oncoming_st_ge5m_f AS oncoming_st_ge5m,
            oncoming_st_ge15m_f AS oncoming_st_ge15m,
            is_fluegelung_f AS is_fluegelung,
            wing_partner_delay_f AS wing_partner_delay,
            is_kopfbahnhof_reversal_f AS is_kopfbahnhof_reversal,
            -- v4 Tier 2
            iris_rid_n_causes_f AS iris_rid_n_causes,
            iris_rid_has_cancel_code_f AS iris_rid_has_cancel_code,
            iris_rid_has_tech_vehicle_f AS iris_rid_has_tech_vehicle,
            iris_rid_has_infra_f AS iris_rid_has_infra,
            iris_rid_latest_age_min_f AS iris_rid_latest_age_min
        FROM with_wx_cal
    )
    SELECT * FROM final ORDER BY row_id
    """
    con.execute(f"CREATE OR REPLACE TEMP TABLE _batch_feat_full AS {assembled_sql}")

    audit = con.execute(
        """
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN _audit_iris_ts_max > t_now_utc THEN 1 ELSE 0 END) AS iris_ts_leak,
            SUM(CASE WHEN _audit_iris_mts_max > t_now_utc THEN 1 ELSE 0 END) AS iris_mts_leak,
            SUM(CASE WHEN _audit_weather_ts_utc > t_now_utc THEN 1 ELSE 0 END) AS wx_leak,
            SUM(CASE WHEN _audit_umlauf_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS umlauf_obs_leak,
            SUM(CASE WHEN _audit_umlauf_ris_ts_utc > t_now_utc THEN 1 ELSE 0 END) AS umlauf_ris_leak,
            SUM(CASE WHEN _audit_proc_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS proc_obs_leak,
            SUM(CASE WHEN _audit_roll_hr_max > _audit_roll_hr_limit THEN 1 ELSE 0 END) AS roll_hr_leak,
            SUM(CASE WHEN _audit_eva_tn_day_max > _audit_eva_tn_day_limit THEN 1 ELSE 0 END) AS eva_tn_1d_leak
        FROM _batch_feat_full
        """
    ).fetchall()[0]
    audit_dict = {
        "n_rows": int(audit[0]),
        "iris_ts_leak": int(audit[1]),
        "iris_mts_leak": int(audit[2]),
        "wx_leak": int(audit[3]),
        "umlauf_obs_leak": int(audit[4]),
        "umlauf_ris_leak": int(audit[5]),
        "proc_obs_leak": int(audit[6]),
        "roll_hr_leak": int(audit[7]),
        "eva_tn_1d_leak": int(audit[8]),
    }
    for lk_k, lk_v in audit_dict.items():
        if lk_k != "n_rows" and lk_v != 0:
            raise AssertionError(f"Causal leakage detected ({lk_k}={lk_v}): {audit_dict}")

    con.unregister("_batch_eb_tbl")
    for tname in (
        "_batch_proc_sub", "_batch_rolling_anom", "_batch_eva_tn_eb", "_batch_owner_shock",
        "_batch_plat_clean", "_batch_umlauf_live", "_batch_traj", "_batch_hub_shock",
        "_batch_line_shock", "_batch_corridor_shock", "_batch_fv_disrupted",
        "_batch_oncoming_st", "_batch_wing_partner", "_batch_fv_margin",
        "_batch_iris_ride", "_batch_iris_rid", "_batch_iris_hub",
    ):
        con.execute(f"DROP TABLE {tname}")

    feat_cols_sql = ", ".join(ALL_COLS)
    rel = con.sql(f"SELECT row_id, id, t_now_utc, {feat_cols_sql} FROM _batch_feat_full ORDER BY row_id")
    return rel, audit_dict


def build_snapshot_feature_table_v5(
    con: duckdb.DuckDBPyConnection,
    split_name: str,
    snap_path: Path,
    out_path: Path,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
    chunk_size: int = 1_000_000,
    max_rows: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    pf = pq.ParquetFile(snap_path)
    n_file = pf.metadata.num_rows
    n_total = min(n_file, int(max_rows)) if max_rows is not None else n_file
    snap_cols = set(pf.schema_arrow.names)

    target_schema = pa.schema(
        [pa.field("id", pa.string()), pa.field("t_now_utc", pa.timestamp("us"))]
        + [
            pa.field(c, pa.int8() if c in INT8_COLS else (pa.int16() if c in INT16_COLS else pa.float32()), nullable=True)
            for c in ALL_COLS
        ]
    )

    if n_total == 0:
        pq.write_table(pa.Table.from_pylist([], schema=target_schema), out_path, compression="zstd", compression_level=3)
        return {"rows": 0, "size_mb": 0.0, "audit": {"n_rows": 0}}

    n_chunks = max(1, (n_total + chunk_size - 1) // chunk_size)
    print(f"\n[{split_name}] Building {out_path.name} ({n_total:,} rows in {n_chunks} chunk(s))...", flush=True)

    # Support both v5 snapshots (with native v5 columns) and v2 snapshots (Benchmark B fallback)
    def _opt_col(col: str, default_expr: str) -> str:
        return col if col in snap_cols else f"{default_expr} AS {col}"

    v5_select_sql = ", ".join(
        [
            _opt_col("d_ris_vel_per_h", "NULL::FLOAT"),
            _opt_col("d_ris_update_count", "0::SMALLINT"),
            _opt_col("platform_changed_upstream", "0::TINYINT"),
            _opt_col("has_msg_code", "0::TINYINT"),
            _opt_col("n_msg_codes", "0::SMALLINT"),
            _opt_col("msg_infra_fault", "0::TINYINT"),
            _opt_col("msg_rolling_stock", "0::TINYINT"),
            _opt_col("msg_dispatch_congestion", "0::TINYINT"),
            _opt_col("msg_weather_external", "0::TINYINT"),
            _opt_col("msg_cancellation_notice", "0::TINYINT"),
        ]
    )

    writer: pq.ParquetWriter | None = None
    audit_sum = {
        "n_rows": 0, "iris_ts_leak": 0, "iris_mts_leak": 0, "wx_leak": 0,
        "umlauf_obs_leak": 0, "umlauf_ris_leak": 0, "proc_obs_leak": 0,
        "roll_hr_leak": 0, "eva_tn_1d_leak": 0,
    }
    feat_cols_sql = ", ".join(ALL_COLS)

    for c_idx in range(n_chunks):
        tc = time.time()
        r0 = c_idx * chunk_size
        r1 = min(n_total, (c_idx + 1) * chunk_size) - 1

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _snap_chunk AS
            SELECT
                file_row_number AS row_id, id, ride_instance_id, service_date, t_now_utc,
                t_sched_arr_utc AS t_sched_utc, t_sched_arr_local AS t_sched_local,
                t_sched_arr_utc, t_sched_dep_utc, true AS is_arr, h_arr_min,
                COALESCE(station_key, '') AS station_key, ltrim(eva, '0') AS eva_clean,
                lat, lon, train_cat, COALESCE(line_number, '') AS line_number,
                COALESCE(train_number, '') AS train_number,
                COALESCE(train_owner, '') AS train_owner,
                stop_seq, tod_bucket, is_weekend, has_ris_snapshot, ris_age_min, d_ris, is_canceled_ris,
                is_platform_changed, has_obs_upstream, obs_age_min, d_obs_upstream, d_obs_arr_last, d_obs_dep_last,
                v_delay, dwell_recovery_min, elapsed_stops, stops_remaining,
                knockon_upstream_ice_late, n_conflict_fv_late, max_conflict_fv_delay, hub_late_rate_at_tnow,
                CAST(hist_sep_mean_delay AS FLOAT) AS hist_sep_mean_delay,
                CAST(hist_sep_gt6_rate AS FLOAT) AS hist_sep_gt6_rate,
                CAST(hist_sep_cancel_rate AS FLOAT) AS hist_sep_cancel_rate,
                {v5_select_sql}
            FROM read_parquet('{snap_path}', file_row_number=true)
            WHERE file_row_number BETWEEN {r0} AND {r1}
            """
        )
        bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _snap_chunk").fetchall()[0]
        _rel, audit_c = build_leg_features_sql_v5(
            con, "_snap_chunk", refs, eb_model, min_tnow_str=str(bounds[0]), max_tnow_str=str(bounds[1])
        )
        for k in audit_sum:
            audit_sum[k] += audit_c[k]

        chunk_pq = refs["tmp_dir"] / f"_chunk_v5_{split_name}_{c_idx}.parquet"
        con.execute(
            f"COPY (SELECT id, t_now_utc, {feat_cols_sql} FROM _batch_feat_full ORDER BY row_id) "
            f"TO '{chunk_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)"
        )
        pf_c = pq.ParquetFile(chunk_pq)
        for batch in pf_c.iter_batches(batch_size=100_000):
            tbl = pa.Table.from_batches([batch]).cast(target_schema)
            if writer is None:
                writer = pq.ParquetWriter(out_path, target_schema, compression="zstd", compression_level=3)
            writer.write_table(tbl)
        chunk_pq.unlink(missing_ok=True)

        con.execute("DROP TABLE _snap_chunk")
        con.execute("DROP TABLE _batch_feat_full")
        print(f"[{split_name}] Chunk {c_idx + 1}/{n_chunks} ({r0:,}..{r1:,}): {audit_c['n_rows']:,} rows in {time.time() - tc:.2f}s", flush=True)

    if writer is not None:
        writer.close()

    assert audit_sum["n_rows"] == n_total
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[{split_name}] Wrote {audit_sum['n_rows']:,} rows ({size_mb:.1f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": audit_sum["n_rows"], "size_mb": round(size_mb, 2), "audit": audit_sum}


def _enrich_missing_leg_kinematics_v5(
    con: duckdb.DuckDBPyConnection,
    raw_legs_table: str,
    out_legs_table: str,
    refs: dict[str, Any],
) -> None:
    """Compute causal missing kinematics + v5 live RIS/msg/platform features for transfers / sample_routes legs."""
    bounds = con.execute(f"SELECT MIN(t_now_utc), MAX(t_now_utc) FROM {raw_legs_table}").fetchall()[0]
    min_tnow = str(bounds[0])
    max_tnow = str(bounds[1])
    owner_line_path = refs["owner_line_path"]
    owner_num_path = refs["owner_num_path"]

    if refs["has_bv_aux"] and refs["aux_stops_path"] is not None:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _nov_rail_ctx AS
            SELECT id, rid, seq, eva_clean, station_key, train_cat, train_number,
                   arr_plan_utc, arr_act_utc, dep_plan_utc, dep_act_utc,
                   arr_canceled, dep_canceled, arr_final_update_ts_utc, dep_final_update_ts_utc
            FROM '{refs["aux_stops_path"]}'
            WHERE (arr_plan_utc >= TIMESTAMP '{min_tnow}' - INTERVAL '36 hours' OR dep_plan_utc >= TIMESTAMP '{min_tnow}' - INTERVAL '36 hours')
            """
        )
    elif refs["proc_files"]:
        proc_union, _ = _select_month_sources_v5(min_tnow, max_tnow, refs["proc_files"], refs["chg_files"])
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _nov_rail_ctx AS
            SELECT p.id, regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                   CAST(p.train_line_station_num AS INTEGER) AS seq, ltrim(p.eva, '0') AS eva_clean, e.station_key,
                   {map_train_cat_sql('p.train_type')} AS train_cat, p.train_number,
                   timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                   timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc,
                   timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
                   timezone('UTC', timezone('Europe/Berlin', COALESCE(p.departure_change_time, p.departure_planned_time))) AS dep_act_utc,
                   COALESCE(p.arrival_is_canceled, false) AS arr_canceled,
                   COALESCE(p.departure_is_canceled, false) AS dep_canceled,
                   CAST(NULL AS TIMESTAMP) AS arr_final_update_ts_utc,
                   CAST(NULL AS TIMESTAMP) AS dep_final_update_ts_utc
            FROM ({proc_union}) p JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
            WHERE (p.arrival_planned_time >= TIMESTAMP '{min_tnow}' - INTERVAL '36 hours' OR p.departure_planned_time >= TIMESTAMP '{min_tnow}' - INTERVAL '36 hours')
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _nov_rail_ctx (
                id VARCHAR, rid VARCHAR, seq INTEGER, eva_clean VARCHAR, station_key VARCHAR,
                train_cat VARCHAR, train_number VARCHAR, arr_plan_utc TIMESTAMP, arr_act_utc TIMESTAMP,
                dep_plan_utc TIMESTAMP, dep_act_utc TIMESTAMP, arr_canceled BOOLEAN, dep_canceled BOOLEAN,
                arr_final_update_ts_utc TIMESTAMP, dep_final_update_ts_utc TIMESTAMP
            )
            """
        )

    msg_infra_sql = ", ".join(str(x) for x in MSG_INFRA_FAULT_CODES)
    msg_stock_sql = ", ".join(str(x) for x in MSG_ROLLING_STOCK_CODES)
    msg_disp_sql = ", ".join(str(x) for x in MSG_DISPATCH_CONGESTION_CODES)
    msg_wx_sql = ", ".join(str(x) for x in MSG_WEATHER_EXTERNAL_CODES)
    msg_can_sql = ", ".join(str(x) for x in MSG_CANCELLATION_CODES)

    if refs["aux_test_upd_path"] is not None:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _nov_bv_upd_ctx AS
            SELECT id, rid, seq, is_arrival, update_timestamp_utc AS ris_ts_utc,
                   d_ris, is_cancelled, plat_changed, upd_count, d_ris_vel_per_h, message_codes
            FROM '{refs["aux_test_upd_path"]}'
            WHERE update_timestamp_utc >= TIMESTAMP '{min_tnow}' - INTERVAL '36 hours'
              AND update_timestamp_utc <= TIMESTAMP '{max_tnow}'
            """
        )
        ris_join_sql = """
            SELECT u.id, u.t_now_utc, u.is_arr, u.t_sched_utc,
                   ch.ris_ts_utc, ch.d_ris AS ris_d, ch.is_cancelled AS ris_is_canceled,
                   ch.plat_changed AS ris_plat_changed, ch.d_ris_vel_per_h,
                   COALESCE(ch.upd_count, 0::SMALLINT) AS d_ris_update_count,
                   CAST(NULL AS VARCHAR) AS ris_train_owner
            FROM uniq_keys u
            ASOF LEFT JOIN _nov_bv_upd_ctx ch
              ON u.id = ch.id AND u.is_arr = ch.is_arrival AND u.t_now_utc >= ch.ris_ts_utc
        """
        v5_leg_ctes = """
        trip_causal_latest AS (
            SELECT tr.rid, tr.t_now_utc, u.seq AS u_seq, u.is_arrival AS u_is_arr,
                   ARG_MAX(u.plat_changed, u.ris_ts_utc) AS latest_plat_changed,
                   ARG_MAX(u.message_codes, u.ris_ts_utc) AS latest_msgs
            FROM (SELECT DISTINCT ride_instance_id AS rid, t_now_utc FROM uniq_keys) tr
            JOIN _nov_bv_upd_ctx u ON tr.rid = u.rid AND u.ris_ts_utc <= tr.t_now_utc
            GROUP BY 1, 2, 3, 4
        ),
        target_plat_up AS (
            SELECT u.id, u.t_now_utc, u.is_arr,
                   CAST(COALESCE(MAX(tcl.latest_plat_changed), 0) AS TINYINT) AS platform_changed_upstream
            FROM uniq_keys u
            JOIN trip_causal_latest tcl ON u.ride_instance_id = tcl.rid AND u.t_now_utc = tcl.t_now_utc AND tcl.u_seq < u.stop_seq
            GROUP BY 1, 2, 3
        ),
        target_msg_agg AS (
            SELECT u.id, u.t_now_utc, u.is_arr,
                   list_distinct(flatten(list(tcl.latest_msgs))) AS all_codes
            FROM uniq_keys u
            JOIN trip_causal_latest tcl
              ON u.ride_instance_id = tcl.rid AND u.t_now_utc = tcl.t_now_utc
             AND (tcl.u_seq < u.stop_seq OR (tcl.u_seq = u.stop_seq AND tcl.u_is_arr = u.is_arr))
            GROUP BY 1, 2, 3
        ),
        """
        v5_leg_cols = f"""
            CAST(rj.d_ris_vel_per_h AS FLOAT) AS d_ris_vel_per_h,
            CAST(COALESCE(rj.d_ris_update_count, 0) AS SMALLINT) AS d_ris_update_count,
            CAST(COALESCE(pu.platform_changed_upstream, 0) AS TINYINT) AS platform_changed_upstream,
            CAST(CASE WHEN len(COALESCE(ma.all_codes, []::SMALLINT[])) > 0 THEN 1 ELSE 0 END AS TINYINT) AS has_msg_code,
            CAST(len(COALESCE(ma.all_codes, []::SMALLINT[])) AS SMALLINT) AS n_msg_codes,
            CAST(CASE WHEN list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_infra_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_infra_fault,
            CAST(CASE WHEN list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_stock_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_rolling_stock,
            CAST(CASE WHEN list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_disp_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_dispatch_congestion,
            CAST(CASE WHEN list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_wx_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_weather_external,
            CAST(CASE WHEN COALESCE(rj.ris_is_canceled, false) OR list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_can_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_cancellation_notice
        """
        v5_leg_joins = """
        LEFT JOIN target_plat_up pu ON r.id = pu.id AND r.t_now_utc = pu.t_now_utc AND r.is_arr = pu.is_arr
        LEFT JOIN target_msg_agg ma ON r.id = ma.id AND r.t_now_utc = ma.t_now_utc AND r.is_arr = ma.is_arr
        """
        d_ris_expr = "CAST(COALESCE(rj.ris_d, 0.0) AS FLOAT)"
        is_can_ris_expr = "CAST(CASE WHEN COALESCE(rj.ris_is_canceled, false) THEN 1 ELSE 0 END AS TINYINT)"
        is_plat_chg_expr = "CAST(COALESCE(rj.ris_plat_changed, 0) AS TINYINT)"
    else:
        wanted_chg = _month_range_for_tnow(min_tnow, max_tnow)
        sel_chg = [refs["chg_files"][ym] for ym in wanted_chg if ym in refs["chg_files"]] or list(refs["chg_files"].values())
        chg_nov_parts = [
            f"""
            SELECT id, snapshot_timestamp AS ris_ts_utc,
                   timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
                   timezone('UTC', timezone('Europe/Berlin', departure_change_time)) AS ris_dep_chg_utc,
                   arrival_change_status, departure_change_status, train_owner AS ris_train_owner
            FROM '{p}'
            WHERE snapshot_timestamp >= TIMESTAMP '{min_tnow}' - INTERVAL '36 hours'
              AND snapshot_timestamp <= TIMESTAMP '{max_tnow}'
            """
            for p in sel_chg
        ]
        if chg_nov_parts:
            con.execute(f"CREATE OR REPLACE TEMP TABLE _nov_chg_ctx AS {' UNION ALL '.join(chg_nov_parts)}")
        else:
            con.execute("CREATE OR REPLACE TEMP TABLE _nov_chg_ctx (id VARCHAR, ris_ts_utc TIMESTAMP, ris_arr_chg_utc TIMESTAMP, ris_dep_chg_utc TIMESTAMP, arrival_change_status VARCHAR, departure_change_status VARCHAR, ris_train_owner VARCHAR)")
        ris_join_sql = """
            SELECT u.id, u.t_now_utc, u.is_arr, u.t_sched_utc,
                   ch.ris_ts_utc, ch.ris_arr_chg_utc, ch.ris_dep_chg_utc,
                   ch.arrival_change_status, ch.departure_change_status, ch.ris_train_owner
            FROM uniq_keys u ASOF LEFT JOIN _nov_chg_ctx ch ON u.id = ch.id AND u.t_now_utc >= ch.ris_ts_utc
        """
        v5_leg_ctes = ""
        v5_leg_cols = """
            NULL::FLOAT AS d_ris_vel_per_h,
            0::SMALLINT AS d_ris_update_count,
            0::TINYINT AS platform_changed_upstream,
            0::TINYINT AS has_msg_code,
            0::SMALLINT AS n_msg_codes,
            0::TINYINT AS msg_infra_fault,
            0::TINYINT AS msg_rolling_stock,
            0::TINYINT AS msg_dispatch_congestion,
            0::TINYINT AS msg_weather_external,
            0::TINYINT AS msg_cancellation_notice
        """
        v5_leg_joins = ""
        d_ris_expr = """CAST(COALESCE(CASE WHEN r.is_arr AND rj.ris_arr_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (rj.ris_arr_chg_utc - r.t_sched_utc)) / 60.0
                                           WHEN NOT r.is_arr AND rj.ris_dep_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (rj.ris_dep_chg_utc - r.t_sched_utc)) / 60.0
                                           ELSE 0.0 END, 0.0) AS FLOAT)"""
        is_can_ris_expr = "CAST(CASE WHEN (r.is_arr AND rj.arrival_change_status = 'c') OR (NOT r.is_arr AND rj.departure_change_status = 'c') THEN 1 ELSE 0 END AS TINYINT)"
        is_plat_chg_expr = "0::TINYINT"

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {out_legs_table} AS
        WITH uniq_keys AS (
            SELECT DISTINCT id, ride_instance_id, service_date, t_now_utc, t_sched_utc, t_sched_local,
                   COALESCE(station_key, '') AS station_key, train_type, train_cat, line_number, train_number, stop_seq, is_arr
            FROM {raw_legs_table}
        ),
        sched_info AS (
            SELECT id, ANY_VALUE(eva_clean) AS eva_clean, ANY_VALUE(arr_plan_utc) AS t_sched_arr_utc,
                   ANY_VALUE(dep_plan_utc) AS t_sched_dep_utc, ANY_VALUE(train_number) AS train_number_p
            FROM _nov_rail_ctx WHERE id IN (SELECT DISTINCT id FROM uniq_keys) GROUP BY 1
        ),
        ris_join AS ({ris_join_sql}),
        {v5_leg_ctes}
        up_raw AS (
            SELECT u.id, u.t_now_utc, u.is_arr, r.seq AS u_seq,
                   CASE WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= u.t_now_utc) THEN r.arr_act_utc END AS u_arr_ts,
                   CASE WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= u.t_now_utc) THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END AS u_arr_d,
                   CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= u.t_now_utc) THEN r.dep_act_utc END AS u_dep_ts,
                   CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                             AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= u.t_now_utc) THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0 END AS u_dep_d
            FROM uniq_keys u JOIN _nov_rail_ctx r ON u.ride_instance_id = r.rid AND r.seq < u.stop_seq
             AND LEAST(COALESCE(r.arr_act_utc, r.dep_act_utc), COALESCE(r.dep_act_utc, r.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        up_valid AS (
            SELECT id, t_now_utc, is_arr, u_seq, COALESCE(u_dep_ts, u_arr_ts) AS obs_ts, COALESCE(u_dep_d, u_arr_d) AS obs_d, u_arr_ts, u_arr_d, u_dep_ts, u_dep_d
            FROM up_raw WHERE u_arr_ts IS NOT NULL OR u_dep_ts IS NOT NULL
        ),
        up_agg AS (
            SELECT id, t_now_utc, is_arr, CAST(COUNT(*) AS SMALLINT) AS elapsed_stops, MAX(obs_ts) AS t_actual_used_max_utc,
                   ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS d_obs_upstream,
                   ARG_MIN(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS d_obs_first, MIN(obs_ts) AS t_obs_first_utc,
                   ARG_MAX(u_arr_d, {{'ts': u_arr_ts, 'seq': u_seq}}) FILTER (WHERE u_arr_ts IS NOT NULL) AS d_obs_arr_last,
                   ARG_MAX(u_dep_d, {{'ts': u_dep_ts, 'seq': u_seq}}) FILTER (WHERE u_dep_ts IS NOT NULL) AS d_obs_dep_last,
                   ARG_MAX(u_seq, {{'ts': obs_ts, 'seq': u_seq}}) AS last_obs_seq,
                   ARG_MAX(u_arr_d - u_dep_d, {{'ts': u_dep_ts, 'seq': u_seq}}) FILTER (WHERE u_arr_ts IS NOT NULL AND u_dep_ts IS NOT NULL) AS dwell_recovery_min
            FROM up_valid GROUP BY 1, 2, 3
        ),
        uniq_st_t AS (SELECT DISTINCT station_key, t_now_utc FROM uniq_keys),
        hub_pulse AS (
            SELECT st.station_key, st.t_now_utc,
                   CAST(AVG(CASE WHEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS hub_late_rate_at_tnow
            FROM uniq_st_t st JOIN _nov_rail_ctx r ON st.station_key = r.station_key
             AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= st.t_now_utc)
             AND r.arr_act_utc BETWEEN st.t_now_utc - INTERVAL '60 minutes' AND st.t_now_utc - INTERVAL '90 seconds'
            WHERE NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL GROUP BY 1, 2
        ),
        uniq_t AS (SELECT DISTINCT t_now_utc FROM uniq_keys WHERE train_cat IN ('RE', 'RB', 'S')),
        fv_obs AS (
            SELECT ut.t_now_utc, r.rid,
                   ARG_MAX(
                       CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                 AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= ut.t_now_utc) THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                            WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                 AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= ut.t_now_utc) THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END,
                       {{'ts': CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                         AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= ut.t_now_utc) THEN r.dep_act_utc
                                    WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                                         AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= ut.t_now_utc) THEN r.arr_act_utc END,
                         'seq': r.seq}}
                   ) AS fv_last_delay
            FROM uniq_t ut JOIN _nov_rail_ctx r ON r.train_cat IN ('ICE', 'IC')
             AND ((NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds'
                   AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= ut.t_now_utc))
                  OR (NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds'
                      AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= ut.t_now_utc)))
            GROUP BY 1, 2 HAVING fv_last_delay >= 10.0
        ),
        fv_stops AS (
            SELECT f.t_now_utc, f.rid AS fv_rid, s.eva_clean, COALESCE(s.arr_plan_utc, s.dep_plan_utc) AS fv_sched_utc, f.fv_last_delay
            FROM fv_obs f JOIN _nov_rail_ctx s ON s.rid = f.rid
            WHERE COALESCE(s.arr_plan_utc, s.dep_plan_utc) BETWEEN f.t_now_utc - INTERVAL '30 minutes' AND f.t_now_utc + INTERVAL '240 minutes'
        ),
        target_rem_stops AS (
            SELECT u.id, u.t_now_utc, u.is_arr, u.ride_instance_id AS rid, u.t_sched_utc, m.eva_clean AS m_eva_clean, COALESCE(m.arr_plan_utc, m.dep_plan_utc) AS m_sched_utc
            FROM uniq_keys u JOIN _nov_rail_ctx m ON u.ride_instance_id = m.rid AND m.seq <= u.stop_seq
             AND COALESCE(m.arr_plan_utc, m.dep_plan_utc) BETWEEN u.t_now_utc - INTERVAL '10 minutes' AND u.t_sched_utc
            WHERE u.train_cat IN ('RE', 'RB', 'S')
        ),
        ko_agg AS (
            SELECT tr.id, tr.t_now_utc, tr.is_arr, CAST(COUNT(DISTINCT fs.fv_rid) AS SMALLINT) AS n_conflict_fv_late, CAST(MAX(fs.fv_last_delay) AS FLOAT) AS max_conflict_fv_delay
            FROM target_rem_stops tr JOIN fv_stops fs ON tr.t_now_utc = fs.t_now_utc AND tr.m_eva_clean = fs.eva_clean AND fs.fv_rid != tr.rid
             AND fs.fv_sched_utc BETWEEN tr.m_sched_utc - INTERVAL '25 minutes' AND tr.m_sched_utc + INTERVAL '10 minutes'
             AND fs.fv_sched_utc BETWEEN tr.t_now_utc - INTERVAL '30 minutes' AND tr.t_sched_utc
            GROUP BY 1, 2, 3
        )
        SELECT
            r.row_id, r.id, r.ride_instance_id, r.service_date, r.t_now_utc, r.t_sched_utc, r.t_sched_local,
            si.t_sched_arr_utc, si.t_sched_dep_utc, r.is_arr,
            CAST(EXTRACT(EPOCH FROM (r.t_sched_utc - r.t_now_utc)) / 60.0 AS FLOAT) AS h_arr_min,
            r.station_key, COALESCE(r.eva_clean, si.eva_clean) AS eva_clean, r.lat, r.lon, r.train_cat, r.line_number,
            COALESCE(NULLIF(r.train_number, ''), si.train_number_p, '') AS train_number,
            COALESCE(rj.ris_train_owner, ol.train_owner, onum.train_owner, '') AS train_owner,
            r.stop_seq, CAST({tod_sql('r.t_sched_local')} AS TINYINT) AS tod_bucket,
            CAST(CASE WHEN EXTRACT(ISODOW FROM r.t_sched_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
            CAST(CASE WHEN rj.ris_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_ris_snapshot,
            CAST(CASE WHEN rj.ris_ts_utc IS NOT NULL THEN GREATEST(0.0, EXTRACT(EPOCH FROM (r.t_now_utc - rj.ris_ts_utc)) / 60.0) ELSE NULL END AS FLOAT) AS ris_age_min,
            {d_ris_expr} AS d_ris,
            {is_can_ris_expr} AS is_canceled_ris,
            {is_plat_chg_expr} AS is_platform_changed,
            CAST(CASE WHEN ua.id IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_obs_upstream,
            CAST(CASE WHEN ua.t_actual_used_max_utc IS NOT NULL THEN GREATEST(0.0, EXTRACT(EPOCH FROM (r.t_now_utc - ua.t_actual_used_max_utc)) / 60.0) ELSE NULL END AS FLOAT) AS obs_age_min,
            CAST(ua.d_obs_upstream AS FLOAT) AS d_obs_upstream, CAST(ua.d_obs_arr_last AS FLOAT) AS d_obs_arr_last, CAST(ua.d_obs_dep_last AS FLOAT) AS d_obs_dep_last,
            CAST(CASE WHEN ua.id IS NOT NULL AND ua.t_actual_used_max_utc > ua.t_obs_first_utc AND EXTRACT(EPOCH FROM (ua.t_actual_used_max_utc - ua.t_obs_first_utc)) / 60.0 >= 5.0
                      THEN (ua.d_obs_upstream - ua.d_obs_first) / (EXTRACT(EPOCH FROM (ua.t_actual_used_max_utc - ua.t_obs_first_utc)) / 60.0) ELSE 0.0 END AS FLOAT) AS v_delay,
            CAST(ua.dwell_recovery_min AS FLOAT) AS dwell_recovery_min,
            CAST(COALESCE(ua.elapsed_stops, 0) AS SMALLINT) AS elapsed_stops,
            CAST(CASE WHEN ua.last_obs_seq IS NOT NULL THEN r.stop_seq - ua.last_obs_seq ELSE r.stop_seq END AS SMALLINT) AS stops_remaining,
            CAST(CASE WHEN r.train_cat IN ('RE', 'RB', 'S') AND COALESCE(ko.n_conflict_fv_late, 0) > 0 THEN 1 ELSE 0 END AS TINYINT) AS knockon_upstream_ice_late,
            CAST(COALESCE(ko.n_conflict_fv_late, 0) AS SMALLINT) AS n_conflict_fv_late,
            CAST(COALESCE(ko.max_conflict_fv_delay, 0.0) AS FLOAT) AS max_conflict_fv_delay,
            CAST(COALESCE(hp.hub_late_rate_at_tnow, 0.0) AS FLOAT) AS hub_late_rate_at_tnow,
            COALESCE(sp.hist_sep_mean_delay, ccat.cat_mean_delay, 1.5::FLOAT) AS hist_sep_mean_delay,
            COALESCE(sp.hist_sep_gt6_rate, ccat.cat_gt6_rate, 0.08::FLOAT) AS hist_sep_gt6_rate,
            COALESCE(sp.hist_sep_cancel_rate, ccat.cat_cancel_rate, 0.02::FLOAT) AS hist_sep_cancel_rate,
            {v5_leg_cols}
        FROM {raw_legs_table} r
        LEFT JOIN sched_info si ON r.id = si.id
        LEFT JOIN ris_join rj ON r.id = rj.id AND r.t_now_utc = rj.t_now_utc AND r.is_arr = rj.is_arr
        {v5_leg_joins}
        LEFT JOIN up_agg ua ON r.id = ua.id AND r.t_now_utc = ua.t_now_utc AND r.is_arr = ua.is_arr
        LEFT JOIN hub_pulse hp ON r.station_key = hp.station_key AND r.t_now_utc = hp.t_now_utc
        LEFT JOIN ko_agg ko ON r.id = ko.id AND r.t_now_utc = ko.t_now_utc AND r.is_arr = ko.is_arr
        LEFT JOIN '{owner_line_path}' ol ON r.train_type = ol.train_type AND r.line_number = ol.line_clean
        LEFT JOIN '{owner_num_path}' onum ON r.train_type = onum.train_type AND r.train_number = onum.train_number
        LEFT JOIN ref_sep_priors sp ON r.station_key = sp.station_key AND r.train_cat = sp.train_cat
        LEFT JOIN sep_cat_prior ccat ON r.train_cat = ccat.train_cat
        ORDER BY r.row_id
        """
    )
    con.execute("DROP TABLE IF EXISTS _nov_rail_ctx")
    con.execute("DROP TABLE IF EXISTS _nov_chg_ctx")
    con.execute("DROP TABLE IF EXISTS _nov_bv_upd_ctx")


def build_transfers_feature_table_v5(
    con: duckdb.DuckDBPyConnection,
    tr_path: Path,
    out_path: Path,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
    max_rows: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    n_file = pq.ParquetFile(tr_path).metadata.num_rows
    n_total = min(n_file, int(max_rows)) if max_rows is not None else n_file

    a_schema_fields = [
        pa.field(f"{c}_A", pa.int8() if c in INT8_COLS else (pa.int16() if c in INT16_COLS else pa.float32()), nullable=True)
        for c in ALL_COLS
    ]
    b_schema_fields = [
        pa.field(f"{c}_B", pa.int8() if c in INT8_COLS else (pa.int16() if c in INT16_COLS else pa.float32()), nullable=True)
        for c in ALL_COLS
    ]
    target_schema = pa.schema(
        [pa.field("id_A", pa.string()), pa.field("id_B", pa.string()), pa.field("t_now_utc", pa.timestamp("us"))]
        + a_schema_fields
        + b_schema_fields
    )
    if n_total == 0:
        pq.write_table(pa.Table.from_pylist([], schema=target_schema), out_path, compression="zstd", compression_level=3)
        return {"rows": 0, "size_mb": 0.0, "audit": {"n_rows": 0}}

    limit_sql = f"WHERE file_row_number < {n_total}" if max_rows is not None else ""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tr_uniq_raw AS
        WITH src AS (SELECT * FROM read_parquet('{tr_path}', file_row_number=true) {limit_sql}),
        all_legs AS (
            SELECT id_A AS id, ride_instance_id_A AS ride_instance_id, service_date, t_now_utc, t_sched_arr_A_utc AS t_sched_utc,
                   hub_station_key AS station_key, ltrim(eva_A, '0') AS eva_clean, hub_lat AS lat, hub_lon AS lon,
                   train_type_A AS train_type, train_cat_A AS train_cat, line_A AS line_number, train_number_A AS train_number, seq_A AS stop_seq, true AS is_arr
            FROM src
            UNION ALL
            SELECT id_B AS id, ride_instance_id_B AS ride_instance_id, service_date, t_now_utc, t_sched_dep_B_utc AS t_sched_utc,
                   hub_station_key AS station_key, ltrim(eva_B, '0') AS eva_clean, hub_lat AS lat, hub_lon AS lon,
                   train_type_B AS train_type, train_cat_B AS train_cat, line_B AS line_number, train_number_B AS train_number, seq_B AS stop_seq, false AS is_arr
            FROM src
        )
        SELECT ROW_NUMBER() OVER () - 1 AS row_id, id, ANY_VALUE(ride_instance_id) AS ride_instance_id, ANY_VALUE(service_date) AS service_date,
               t_now_utc, ANY_VALUE(t_sched_utc) AS t_sched_utc, timezone('Europe/Berlin', timezone('UTC', ANY_VALUE(t_sched_utc))) AS t_sched_local,
               ANY_VALUE(station_key) AS station_key, ANY_VALUE(eva_clean) AS eva_clean, ANY_VALUE(lat) AS lat, ANY_VALUE(lon) AS lon,
               ANY_VALUE(train_type) AS train_type, ANY_VALUE(train_cat) AS train_cat,
               UPPER(REGEXP_REPLACE(COALESCE(ANY_VALUE(line_number), ''), '\\s+', '', 'g')) AS line_number,
               COALESCE(ANY_VALUE(train_number), '') AS train_number, ANY_VALUE(stop_seq) AS stop_seq, is_arr
        FROM all_legs GROUP BY id, t_now_utc, is_arr
        """
    )
    _enrich_missing_leg_kinematics_v5(con, "_tr_uniq_raw", "_tr_uniq_enriched", refs)
    bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _tr_uniq_enriched").fetchall()[0]
    rel, audit = build_leg_features_sql_v5(con, "_tr_uniq_enriched", refs, eb_model, min_tnow_str=str(bounds[0]), max_tnow_str=str(bounds[1]))
    con.register("_tr_leg_feats_rel", rel)
    con.execute("CREATE OR REPLACE TEMP TABLE _tr_leg_keyed AS SELECT u.is_arr, f.* FROM _tr_leg_feats_rel f JOIN _tr_uniq_raw u ON f.row_id = u.row_id")

    a_cols = ", ".join(f"fa.{c} AS {c}_A" for c in ALL_COLS)
    b_cols = ", ".join(f"fb.{c} AS {c}_B" for c in ALL_COLS)
    tmp_tr = refs["tmp_dir"] / "_tr_out_v5.parquet"
    con.execute(
        f"""
        COPY (
            SELECT t.id_A, t.id_B, CAST(t.t_now_utc AS TIMESTAMP) AS t_now_utc, {a_cols}, {b_cols}
            FROM (SELECT * FROM read_parquet('{tr_path}', file_row_number=true) {limit_sql}) t
            JOIN _tr_leg_keyed fa ON t.id_A = fa.id AND t.t_now_utc = fa.t_now_utc AND fa.is_arr = true
            JOIN _tr_leg_keyed fb ON t.id_B = fb.id AND t.t_now_utc = fb.t_now_utc AND fb.is_arr = false
            ORDER BY t.file_row_number
        ) TO '{tmp_tr}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)
        """
    )
    pf_tmp = pq.ParquetFile(tmp_tr)
    writer = pq.ParquetWriter(out_path, target_schema, compression="zstd", compression_level=3)
    for batch in pf_tmp.iter_batches(batch_size=100_000):
        writer.write_table(pa.Table.from_batches([batch]).cast(target_schema))
    writer.close()
    tmp_tr.unlink(missing_ok=True)

    written = pq.ParquetFile(out_path).metadata.num_rows
    assert written == n_total
    con.unregister("_tr_leg_feats_rel")
    for tbl_name in ("_tr_uniq_raw", "_tr_uniq_enriched", "_batch_feat_full", "_tr_leg_keyed"):
        con.execute(f"DROP TABLE IF EXISTS {tbl_name}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[transfers_test] Wrote {written:,} pairs ({size_mb:.1f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": written, "size_mb": round(size_mb, 2), "audit": audit}


def build_sample_routes_feature_table_v5(
    con: duckdb.DuckDBPyConnection,
    sr_path: Path,
    out_path: Path,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
    max_rows: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    n_file = pq.ParquetFile(sr_path).metadata.num_rows
    n_total = min(n_file, int(max_rows)) if max_rows is not None else n_file

    arr_fields = [
        pa.field(f"{c}_arr", pa.int8() if c in INT8_COLS else (pa.int16() if c in INT16_COLS else pa.float32()), nullable=True)
        for c in ALL_COLS
    ]
    dep_fields = [
        pa.field(f"{c}_dep", pa.int8() if c in INT8_COLS else (pa.int16() if c in INT16_COLS else pa.float32()), nullable=True)
        for c in ALL_COLS
    ]
    target_schema = pa.schema(
        [pa.field("itinerary_id", pa.string()), pa.field("leg_idx", pa.int8())]
        + arr_fields
        + dep_fields
    )
    if n_total == 0:
        pq.write_table(pa.Table.from_pylist([], schema=target_schema), out_path, compression="zstd", compression_level=3)
        return {"rows": 0, "size_mb": 0.0, "audit": {"n_rows": 0}}

    limit_sql = f"WHERE file_row_number < {n_total}" if max_rows is not None else ""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _sr_raw_legs AS
        WITH src AS (SELECT * FROM read_parquet('{sr_path}', file_row_number=true) {limit_sql})
        SELECT (file_row_number * 2) AS row_id, itinerary_id, leg_idx, arr_id AS id, ride_instance_id, service_date,
               query_t_now_utc AS t_now_utc, t_sched_arr_utc AS t_sched_utc, timezone('Europe/Berlin', timezone('UTC', t_sched_arr_utc)) AS t_sched_local,
               to_station_key AS station_key, CAST(NULL AS VARCHAR) AS eva_clean, CAST(NULL AS DOUBLE) AS lat, CAST(NULL AS DOUBLE) AS lon,
               train_type, train_cat, UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line_number,
               COALESCE(train_number, '') AS train_number, arr_seq AS stop_seq, true AS is_arr
        FROM src
        UNION ALL
        SELECT (file_row_number * 2 + 1) AS row_id, itinerary_id, leg_idx, dep_id AS id, ride_instance_id, service_date,
               query_t_now_utc AS t_now_utc, t_sched_dep_utc AS t_sched_utc, timezone('Europe/Berlin', timezone('UTC', t_sched_dep_utc)) AS t_sched_local,
               from_station_key AS station_key, CAST(NULL AS VARCHAR) AS eva_clean, CAST(NULL AS DOUBLE) AS lat, CAST(NULL AS DOUBLE) AS lon,
               train_type, train_cat, UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line_number,
               COALESCE(train_number, '') AS train_number, dep_seq AS stop_seq, false AS is_arr
        FROM src
        """
    )
    _enrich_missing_leg_kinematics_v5(con, "_sr_raw_legs", "_sr_enriched", refs)
    bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _sr_enriched").fetchall()[0]
    rel, audit = build_leg_features_sql_v5(con, "_sr_enriched", refs, eb_model, min_tnow_str=str(bounds[0]), max_tnow_str=str(bounds[1]))
    con.register("_sr_leg_feats_rel", rel)
    con.execute("CREATE OR REPLACE TEMP TABLE _sr_keyed AS SELECT u.itinerary_id, u.leg_idx, u.is_arr, f.* FROM _sr_leg_feats_rel f JOIN _sr_raw_legs u ON f.row_id = u.row_id")

    arr_cols = ", ".join(f"fa.{c} AS {c}_arr" for c in ALL_COLS)
    dep_cols = ", ".join(f"fd.{c} AS {c}_dep" for c in ALL_COLS)
    tmp_sr = refs["tmp_dir"] / "_sr_out_v5.parquet"
    con.execute(
        f"""
        COPY (
            SELECT s.itinerary_id, CAST(s.leg_idx AS TINYINT) AS leg_idx, {arr_cols}, {dep_cols}
            FROM (SELECT * FROM read_parquet('{sr_path}', file_row_number=true) {limit_sql}) s
            JOIN _sr_keyed fa ON s.itinerary_id = fa.itinerary_id AND s.leg_idx = fa.leg_idx AND fa.is_arr = true
            JOIN _sr_keyed fd ON s.itinerary_id = fd.itinerary_id AND s.leg_idx = fd.leg_idx AND fd.is_arr = false
            ORDER BY s.file_row_number
        ) TO '{tmp_sr}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)
        """
    )
    pf_tmp = pq.ParquetFile(tmp_sr)
    writer = pq.ParquetWriter(out_path, target_schema, compression="zstd", compression_level=3)
    for batch in pf_tmp.iter_batches(batch_size=100_000):
        writer.write_table(pa.Table.from_batches([batch]).cast(target_schema))
    writer.close()
    tmp_sr.unlink(missing_ok=True)

    sr_rows = pq.ParquetFile(out_path).metadata.num_rows
    assert sr_rows == n_total
    con.unregister("_sr_leg_feats_rel")
    for tbl_name in ("_sr_raw_legs", "_sr_enriched", "_batch_feat_full", "_sr_keyed"):
        con.execute(f"DROP TABLE IF EXISTS {tbl_name}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[sample_routes_test] Wrote {sr_rows:,} legs ({size_mb:.2f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": sr_rows, "size_mb": round(size_mb, 2), "audit": audit}


def verify_outputs_v5(
    con: duckdb.DuckDBPyConnection,
    snapshot_paths: dict[str, Path],
    output_paths: dict[str, Path],
) -> dict[str, Any]:
    print("\n[verify-v5] Running v5 row-alignment, NaN/Inf, RV gating & leakage audit...", flush=True)
    report: dict[str, Any] = {}
    float_cols = [c for c in ALL_COLS if c not in INT8_COLS and c not in INT16_COLS]
    non_nullable_float_cols = [c for c in float_cols if c not in NULLABLE_COLS]

    for name in ("train", "val", "test", "knockon_slice_test"):
        sp = snapshot_paths[name]
        fp = output_paths[name]
        if not fp.exists():
            continue
        f_n = pq.ParquetFile(fp).metadata.num_rows
        s_n = pq.ParquetFile(sp).metadata.num_rows
        assert f_n == s_n, f"{name}: {f_n} != {s_n}"

        schema = pq.ParquetFile(fp).schema_arrow
        assert schema.names == ["id", "t_now_utc"] + ALL_COLS

        if f_n == 0:
            report[name] = {"rows": 0, "aligned": True, "inf": 0, "rv_gated_ok": True}
            continue

        chk = con.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT (f.id, f.t_now_utc)),
                   SUM(CASE WHEN f.id != s.id OR f.t_now_utc != s.t_now_utc THEN 1 ELSE 0 END)
            FROM read_parquet('{fp}', file_row_number=true) f
            JOIN read_parquet('{sp}', file_row_number=true) s
              ON f.file_row_number = s.file_row_number
            """
        ).fetchall()[0]
        assert chk[0] == chk[1] == f_n and chk[2] == 0, f"{name}: key misalignment {chk}"

        inf_expr = " + ".join(f"SUM(CASE WHEN isinf({c}) OR isnan({c}) THEN 1 ELSE 0 END)" for c in float_cols)
        assert con.execute(f"SELECT {inf_expr} FROM read_parquet('{fp}')").fetchall()[0][0] == 0
        nn_expr = " + ".join(f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END)" for c in non_nullable_float_cols)
        assert con.execute(f"SELECT {nn_expr} FROM read_parquet('{fp}')").fetchall()[0][0] == 0

        rv_chk = con.execute(
            f"""
            SELECT SUM(CASE WHEN is_regional = 1 AND (wx_temp_c IS NOT NULL OR ferien_pop_share != 0.0 OR dow_sin != 0.0 OR dow_cos != 0.0) THEN 1 ELSE 0 END),
                   SUM(CASE WHEN is_regional = 0 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN is_regional = 1 THEN 1 ELSE 0 END)
            FROM read_parquet('{fp}')
            """
        ).fetchall()[0]
        assert rv_chk[0] == 0, f"{name}: RV gating violation ({rv_chk[0]} rows)"
        if name == "train" and f_n >= 1000:
            n_fv_f = int(rv_chk[1] or 0)
            n_rv_f = int(rv_chk[2] or 0)
            assert n_fv_f > 0 and n_rv_f > 0, (
                f"train feature table missing regime coverage (fv={n_fv_f}, rv={n_rv_f})"
            )
        report[name] = {"rows": int(f_n), "aligned": True, "inf": 0, "rv_gated_ok": True}

    for name, suffixes in (("transfers_test", ("_A", "_B")), ("sample_routes_test", ("_arr", "_dep"))):
        fp = output_paths[name]
        if fp.exists():
            n_fp = pq.ParquetFile(fp).metadata.num_rows
            if n_fp == 0:
                report[name] = {"rows": 0, "aligned": True, "inf": 0, "rv_gated_ok": True}
                continue
            for sfx in suffixes:
                inf_s = " + ".join(f"SUM(CASE WHEN isinf({c}{sfx}) OR isnan({c}{sfx}) THEN 1 ELSE 0 END)" for c in float_cols)
                assert con.execute(f"SELECT {inf_s} FROM read_parquet('{fp}')").fetchall()[0][0] == 0, f"{name}{sfx}: Inf/NaN"
                nn_s = " + ".join(f"SUM(CASE WHEN {c}{sfx} IS NULL THEN 1 ELSE 0 END)" for c in non_nullable_float_cols)
                assert con.execute(f"SELECT {nn_s} FROM read_parquet('{fp}')").fetchall()[0][0] == 0, f"{name}{sfx}: NULL in non-nullable"
                rv_s = con.execute(
                    f"""
                    SELECT SUM(CASE WHEN is_regional{sfx} = 1 AND (wx_temp_c{sfx} IS NOT NULL OR ferien_pop_share{sfx} != 0.0 OR dow_sin{sfx} != 0.0 OR dow_cos{sfx} != 0.0) THEN 1 ELSE 0 END)
                    FROM read_parquet('{fp}')
                    """
                ).fetchall()[0][0]
                assert rv_s == 0, f"{name}{sfx}: RV gating violation ({rv_s} rows)"
            report[name] = {"rows": int(n_fp), "aligned": True, "inf": 0, "rv_gated_ok": True}

    print("[verify-v5] ALL V5 ALIGNMENT, RV GATING & ZERO-LEAKAGE ASSERTIONS PASSED.", flush=True)
    return report


def run_build_v5(
    *,
    out_dir: Path = FEAT_V5_DIR,
    snapshots_dir: Path | None = None,
    dwd_path: Path | None = None,
    proc_files: dict[tuple[int, int], Path] | None = None,
    chg_files: dict[tuple[int, int], Path] | None = None,
    plan_files: dict[tuple[int, int], Path] | None = None,
    iris_files: list[Path] | None = None,
    eb_path: Path | None = None,
    memory_limit: str = "4GB",
    threads: int = 4,
    chunk_size: int = 1_000_000,
    max_rows_per_split: int | None = None,
    splits: tuple[str, ...] = ("train", "val", "test", "knockon_slice_test", "transfers_test", "sample_routes_test"),
    check_disk: bool = True,
) -> dict[str, Any]:
    t_all = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / ".duckdb_tmp_v5"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    output_paths = get_output_paths(out_dir)
    sources = _discover_data_sources_v5(
        snapshots_dir=snapshots_dir,
        dwd_path=dwd_path,
        proc_files=proc_files,
        chg_files=chg_files,
        plan_files=plan_files,
        iris_files=iris_files,
        eb_path=eb_path,
    )
    snap_paths = sources["snapshot_paths"]

    if check_disk:
        check_disk_budget()

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    try:
        if sources["eb_path"] is not None:
            with Path(sources["eb_path"]).open("r", encoding="utf-8") as f:
                eb_model = json.load(f)
        else:
            eb_model = _neutral_eb_model()

        refs = build_reference_tables_v5(con, tmp_dir, eb_model, sources)
        stats: dict[str, Any] = {}

        for split_name in ("train", "val", "test", "knockon_slice_test"):
            if split_name in splits and snap_paths[split_name].exists():
                stats[split_name] = build_snapshot_feature_table_v5(
                    con,
                    split_name,
                    snap_paths[split_name],
                    output_paths[split_name],
                    refs,
                    eb_model,
                    chunk_size=chunk_size,
                    max_rows=max_rows_per_split,
                )
        if "transfers_test" in splits and snap_paths["transfers_test"].exists():
            stats["transfers_test"] = build_transfers_feature_table_v5(
                con,
                snap_paths["transfers_test"],
                output_paths["transfers_test"],
                refs,
                eb_model,
                max_rows=max_rows_per_split,
            )
        if "sample_routes_test" in splits and snap_paths["sample_routes_test"].exists():
            stats["sample_routes_test"] = build_sample_routes_feature_table_v5(
                con,
                snap_paths["sample_routes_test"],
                output_paths["sample_routes_test"],
                refs,
                eb_model,
                max_rows=max_rows_per_split,
            )

        verify_report = verify_outputs_v5(con, snap_paths, output_paths)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    blocked_cv_3blocks = compute_blocked_cv_3blocks(sources["train_dates"], sources["val_dates"])
    elapsed_s = round(time.time() - t_all, 2)
    existing_outputs = [p for p in output_paths.values() if p.exists()]
    total_mb = round(sum(p.stat().st_size for p in existing_outputs) / (1024 * 1024), 2)

    manifest = {
        "schema_version": "5.0",
        "tier1_cols": TIER1_COLS,
        "tier2_cols": TIER2_COLS,
        "all_cols": ALL_COLS,
        "v5_additions": V5_TIER1_ADDITIONS + V5_TIER2_ADDITIONS,
        "nullable_cols": sorted(NULLABLE_COLS),
        "rv_gated_cols": list(RV_GATED_COLS),
        "blocked_cv_3blocks": blocked_cv_3blocks,
        "dtypes": {
            c: ("int8" if c in INT8_COLS else ("int16" if c in INT16_COLS else "float32"))
            for c in ALL_COLS
        },
        "key_cols": {
            "leg_tables": ["id", "t_now_utc"],
            "transfers_test": ["id_A", "id_B", "t_now_utc"],
            "sample_routes_test": ["itinerary_id", "leg_idx"],
        },
        "multi_leg_suffixes": {
            "transfers_test": ["_A", "_B"],
            "sample_routes_test": ["_arr", "_dep"],
        },
        "categorical_vocabs": {
            "cat_vocab": CAT_VOCAB,
            "owner_vocab": refs["owner_vocab"],
            "country_vocab": refs["country_vocab"],
        },
        "tables": stats,
        "verification": verify_report,
        "total_size_mb": total_mb,
        "elapsed_seconds": elapsed_s,
    }
    manifest_path = out_dir / "feature_manifest_v5.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FEATURE STORE V5 COMPLETE ({elapsed_s}s | {total_mb:.1f} MiB | {len(ALL_COLS)} cols) ===", flush=True)
    return manifest


def run_smoke_test(args: argparse.Namespace) -> None:
    """Run build_features_v5 on /tmp/v5_smoke/snapshots_v5 -> /tmp/v5_smoke/features_v5."""
    t0 = time.time()
    smoke_snap = Path("/tmp/v5_smoke/snapshots_v5")
    smoke_feat = Path("/tmp/v5_smoke/features_v5")
    if not (smoke_snap / "snapshots_train_v5.parquet").exists():
        from pipeline.build_snapshots_v5 import build_snapshots_v5, generate_synthetic_bv_dataset

        raw_dir = Path("/tmp/v5_smoke/raw_bv")
        generate_synthetic_bv_dataset(raw_dir, all_12_months=True)
        build_snapshots_v5(
            input_path=raw_dir,
            output_dir=smoke_snap,
            eb_out_path=smoke_snap / "poc_eb_causal_v5.json",
            max_train_rows=100_000,
            is_smoke=True,
            memory_limit=args.memory_limit,
            threads=min(4, args.threads),
            check_disk=False,
        )

    shutil.rmtree(smoke_feat, ignore_errors=True)
    manifest = run_build_v5(
        out_dir=smoke_feat,
        snapshots_dir=smoke_snap,
        memory_limit=args.memory_limit,
        threads=min(4, args.threads),
        chunk_size=1000,
        check_disk=False,
    )
    assert manifest["schema_version"] == "5.0"
    assert len(manifest["all_cols"]) == len(ALL_COLS) == 200
    assert manifest["rv_gated_cols"] == list(RV_GATED_COLS)
    assert len(manifest["blocked_cv_3blocks"]) == 3
    for b in manifest["blocked_cv_3blocks"]:
        assert b["val_end"] <= "2025-12-16"
    print(
        f"[build_features_v5][smoke PASSED] cols={len(ALL_COLS)} | "
        f"tables={list(manifest['tables'].keys())} | elapsed={time.time() - t0:.2f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=FEAT_V5_DIR)
    parser.add_argument("--snapshots-dir", "--snap-dir", dest="snapshots_dir", type=Path, default=SNAP_V5_DIR)
    parser.add_argument("--mobilithek-dir", type=Path, default=None)
    parser.add_argument("--dwd-path", type=Path, default=None)
    parser.add_argument("--eb-path", type=Path, default=None)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(args)
        return

    if args.self_test:
        con = duckdb.connect()
        try:
            sources = _discover_data_sources_v5(snapshots_dir=args.snapshots_dir)
            rep = verify_outputs_v5(con, sources["snapshot_paths"], get_output_paths(args.out_dir))
            print(json.dumps(rep, indent=2))
        finally:
            con.close()
        return

    run_build_v5(
        out_dir=args.out_dir,
        snapshots_dir=args.snapshots_dir,
        dwd_path=args.dwd_path,
        eb_path=args.eb_path,
        memory_limit=args.memory_limit,
        threads=args.threads,
        chunk_size=args.chunk_size,
        max_rows_per_split=args.max_rows,
    )


if __name__ == "__main__":
    main()
