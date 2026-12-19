"""Phase 3 Iteration 3 Heterogeneous Spatio-Temporal Graph Cache Builder.

Builds compact, strictly causal chunked graph tensors under ``data/processed/gnn_cache/``
from all 6 Phase 2 snapshot Parquets and Phase 3 feature store Parquets:
  - train, val, test, knockon_slice_test
  - transfers_test (305,341 pairs across 9,843 cutoffs)
  - sample_routes_test (600 leg rows / 432 itineraries across 333 cutoffs)

Each cutoff ``t_now_utc`` forms an independent active snapshot graph ``G(t_now_utc)``
with 4 typed causal edge sets (zero future leakage; planned structure or <= t_now - 90s):
  1. ``trip_next``: consecutive stops on same ``ride_instance_id`` (bidirectional with dir_flag)
  2. ``umlauf``: planned 1-to-1 turnaround chains linking incoming ride -> outgoing ride
  3. ``overtaking_conflict``: FV (ICE/IC) <-> Regional (RE/RB/S) corridor/station conflicts (|dt| <= 20m)
  4. ``hub_window``: same-station calls within [t_sched - 15m, t_sched + 15m] (capped top-16)

Every node stores its exact integer ``row_idx`` (and ``feat_side`` for multi-leg tables)
pointing 1:1 into ``features_{split}.parquet``, enabling dynamic concatenation of Iter 2
GBDT prior logits at training/inference time without rebuilding graph topology.

Train and Val chunks also store stratified copula supervision pair indices
(``transfer_hub``, ``trip_next``, ``umlauf``, ``overtaking_conflict``) for joint
Gaussian-Copula NLL + Variogram training of 16-dim factor loadings ``L_e``.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from datetime import timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
import torch

from pipeline.models.common import (
    FEATURE_FILES,
    MANIFEST_PATH,
    PROC_DIR,
    ROOT,
    SNAP_DIR,
    SNAPSHOT_FILES,
    load_feature_manifest,
)

RAW_DIR = ROOT / "data" / "raw"
HF_DIR = RAW_DIR / "hf"
BENCH_DIR = PROC_DIR / "benchmarks"
CACHE_DIR = PROC_DIR / "gnn_cache"

PROC_09 = HF_DIR / "monthly_processed_data" / "data-2026-09.parquet"
PROC_10 = HF_DIR / "monthly_processed_data" / "data-2026-10.parquet"
PROC_11 = RAW_DIR / "data-2026-11.parquet"
MOBILITHEK_STATIONS = RAW_DIR / "mobilithek" / "stations.parquet"
DB_STATIONS_2026_11 = PROC_DIR / "db_stations_2026_11.parquet"
STATIONS_CSV = RAW_DIR / "stations.csv"

CORRIDOR_TOPO = PROC_DIR / "corridor_topology.parquet"
OWNER_LINE_PARQUET = BENCH_DIR / "causal_owner_line.parquet"
OWNER_NUM_PARQUET = BENCH_DIR / "causal_owner_num.parquet"

EDGE_TYPES = ("trip_next", "umlauf", "overtaking_conflict", "hub_window")
EDGE_ATTR_DIMS = {
    "trip_next": 4,
    "umlauf": 5,
    "overtaking_conflict": 6,
    "hub_window": 4,
}
PAIR_TYPES = ("transfer_hub", "trip_next", "umlauf", "overtaking_conflict")

CATEGORICAL_COLS = ("cat_idx", "owner_idx", "tod_bucket")
NULLABLE_COLS = (
    "d_obs_upstream",
    "d_obs_arr_last",
    "d_obs_dep_last",
    "dwell_recovery_min",
    "ris_age_min",
    "obs_age_min",
    "iris_latest_age_min",
    "umlauf_d_obs",
    "wx_temp_c",
    "wx_wind_gust_kmh",
    "wx_wind_speed_kmh",
    "wx_precip_mm",
)

MIN_FREE_BYTES = 10 * 1024**3  # >= 10 GiB required
MAX_CACHE_BYTES = int(1.5 * 1024**3)  # <= 1.5 GiB target


def check_disk_budget() -> float:
    free = shutil.disk_usage(ROOT).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free disk {free / 1024**3:.2f} GiB < 10 GiB limit")
    return free / 1024**3


def _norm_station_py(name: str | None) -> str:
    import re
    import unicodedata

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


def build_planned_topology_refs(con: duckdb.DuckDBPyConnection, tmp_dir: Path) -> tuple[Path, Path]:
    """Build strictly planned (zero-leakage) ride adjacency & 1-to-1 Umlauf chains."""
    t0 = time.time()
    print("[init] Building planned ride adjacency & causal Umlauf turnaround chains...", flush=True)

    pq_evas = con.execute(
        f"""
        SELECT ltrim(eva, '0') AS eva_clean,
               FIRST(COALESCE(station_name, xml_station_name)) AS sname
        FROM (
            SELECT eva, station_name, xml_station_name FROM '{PROC_09}' WHERE eva IS NOT NULL
            UNION ALL
            SELECT eva, station_name, xml_station_name FROM '{PROC_10}' WHERE eva IS NOT NULL
            UNION ALL
            SELECT eva, station_name, xml_station_name FROM '{PROC_11}' WHERE eva IS NOT NULL
        )
        GROUP BY 1
        """
    ).fetchall()
    eva_rows = [(eva_clean, _norm_station_py(sname)) for eva_clean, sname in pq_evas]
    con.execute("CREATE OR REPLACE TEMP TABLE ref_eva_sk (eva_clean VARCHAR, station_key VARCHAR)")
    con.executemany("INSERT INTO ref_eva_sk VALUES (?, ?)", eva_rows)

    planned_path = tmp_dir / "_planned_stops.parquet"
    con.execute(
        f"""
        COPY (
            SELECT
                regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                CAST(p.train_line_station_num AS INTEGER) AS seq,
                ANY_VALUE(e.station_key) AS station_key,
                ANY_VALUE({_map_train_cat_sql('p.train_type')}) AS train_cat,
                ANY_VALUE(p.train_type) AS train_type,
                ANY_VALUE(UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g'))) AS line_clean,
                ANY_VALUE(COALESCE(p.train_number, '')) AS train_number,
                ANY_VALUE(timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time))) AS arr_plan_utc,
                ANY_VALUE(timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time))) AS dep_plan_utc
            FROM (
                SELECT id, eva, train_type, line_number, train_number, train_line_station_num,
                       arrival_planned_time, departure_planned_time
                FROM '{PROC_09}'
                WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
                  AND COALESCE(arrival_planned_time, departure_planned_time) >= TIMESTAMP '2026-09-29 00:00:00'
                UNION ALL
                SELECT id, eva, train_type, line_number, train_number, train_line_station_num,
                       arrival_planned_time, departure_planned_time
                FROM '{PROC_10}'
                WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
                UNION ALL
                SELECT id, eva, train_type, line_number, train_number, train_line_station_num,
                       arrival_planned_time, departure_planned_time
                FROM '{PROC_11}'
                WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
            ) p
            JOIN ref_eva_sk e ON ltrim(p.eva, '0') = e.eva_clean
            WHERE p.id IS NOT NULL AND p.train_line_station_num IS NOT NULL
            GROUP BY 1, 2
        ) TO '{planned_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    ride_adj_path = tmp_dir / "_ride_adj.parquet"
    con.execute(
        f"""
        COPY (
            SELECT
                rid,
                seq,
                COALESCE(station_key, '') AS station_key,
                LAG(station_key) OVER (PARTITION BY rid ORDER BY seq) AS prev_station_key
            FROM '{planned_path}'
        ) TO '{ride_adj_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    cand_df = con.execute(
        f"""
        WITH ride_ends AS (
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
            FROM '{planned_path}' ps
            LEFT JOIN '{OWNER_LINE_PARQUET}' ol
              ON ps.train_type = ol.train_type AND ps.line_clean = ol.line_clean
            LEFT JOIN '{OWNER_NUM_PARQUET}' onum
              ON ps.train_type = onum.train_type AND ps.train_number = onum.train_number
            GROUP BY 1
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
        FROM ride_ends b
        JOIN ride_ends a
          ON a.last_sk = b.first_sk
         AND a.train_cat = b.train_cat
         AND a.rid != b.rid
         AND (a.train_owner = '' OR b.train_owner = '' OR a.train_owner = b.train_owner)
         AND b.first_dep_utc BETWEEN a.last_arr_utc + INTERVAL '3 minutes' AND a.last_arr_utc + INTERVAL '65 minutes'
         AND (
             (a.tn IS NOT NULL AND b.tn IS NOT NULL AND abs(a.tn - b.tn) = 1)
             OR (a.line_clean != '' AND a.line_clean = b.line_clean)
             OR (a.train_owner != '' AND a.train_owner = b.train_owner
                 AND b.first_dep_utc BETWEEN a.last_arr_utc + INTERVAL '5 minutes' AND a.last_arr_utc + INTERVAL '45 minutes')
         )
        WHERE b.first_dep_utc IS NOT NULL AND a.last_arr_utc IS NOT NULL
        ORDER BY score DESC, abs(dwell_min - 20.0) ASC, a_rid, b_rid
        """
    ).df()
    planned_path.unlink(missing_ok=True)
    con.execute("DROP TABLE ref_eva_sk")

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
    umlauf_path = tmp_dir / "_umlauf_chains.parquet"
    import pyarrow as pa

    pq.write_table(pa.Table.from_pandas(umlauf_df, preserve_index=False), umlauf_path, compression="zstd")
    print(
        f"[init] Built planned ride_adj & {len(umlauf_df):,} 1-to-1 Umlauf chains in {time.time() - t0:.2f}s.",
        flush=True,
    )
    return ride_adj_path, umlauf_path


def build_train_scaler_stats(manifest: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Fit imputation & standardization statistics strictly on features_train.parquet."""
    t0 = time.time()
    all_cols: list[str] = list(manifest["all_cols"])
    num_cols = [c for c in all_cols if c not in CATEGORICAL_COLS]
    feat_path = FEATURE_FILES["train"]

    tbl = pq.read_table(feat_path, columns=num_cols)
    n = tbl.num_rows
    means = np.zeros(len(num_cols), dtype=np.float32)
    stds = np.ones(len(num_cols), dtype=np.float32)
    impute_vals = np.zeros(len(num_cols), dtype=np.float32)

    for j, c in enumerate(num_cols):
        arr = tbl[c].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        finite = np.isfinite(arr)
        if not np.all(finite):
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

    payload = {
        "all_cols": all_cols,
        "cat_cols": list(CATEGORICAL_COLS),
        "num_cols": num_cols,
        "nullable_cols": list(NULLABLE_COLS),
        "impute_vals": torch.from_numpy(impute_vals),
        "mean": torch.from_numpy(means),
        "std": torch.from_numpy(stds),
        "cat_vocab": manifest["categorical_vocabs"]["cat_vocab"],
        "owner_vocab": manifest["categorical_vocabs"]["owner_vocab"],
        "n_train_rows": n,
    }
    torch.save(payload, out_path)
    print(
        f"[scaler] Fit Train-only scaler ({len(num_cols)} num cols, {len(NULLABLE_COLS)} masks, "
        f"{len(CATEGORICAL_COLS)} cat cols) in {time.time() - t0:.2f}s.",
        flush=True,
    )
    return {
        "n_num_cols": len(num_cols),
        "n_nullable_cols": len(NULLABLE_COLS),
        "n_cat_cols": len(CATEGORICAL_COLS),
        "n_train_rows": n,
    }


def _pack_chunk_edges_and_pairs(
    con: duckdb.DuckDBPyConnection,
    nodes_table: str,
    umlauf_path: Path,
    include_pairs: bool,
    n_snaps: int,
) -> dict[str, Any]:
    """Extract per-snapshot local nodes, 4 typed edge sets, and optional copula pairs from DuckDB."""
    # 1. trip_next edges (bidirectional along ride_instance_id within same snapshot)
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

    # 2. umlauf edges (planned turnaround chains linking incoming ride's last stop -> outgoing ride's first stop in snapshot)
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

    # 3. overtaking_conflict edges (ICE/IC <-> RE/RB/S at same station within |dt| <= 20m)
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

    # 4. hub_window edges (same station within |dt| <= 15m, capped at top-16 closest neighbors per node)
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
        ei = np.ascontiguousarray(
            np.stack(
                [df["src"].to_numpy(dtype=np.int32), df["dst"].to_numpy(dtype=np.int32)],
                axis=0,
            )
        )
        ea = np.ascontiguousarray(df[attr_cols].to_numpy(dtype=np.float32))
        ea = np.ascontiguousarray(np.nan_to_num(ea, nan=0.0, posinf=240.0, neginf=-240.0).astype(np.float16))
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
        pairs_df = con.execute(
            f"""
            WITH p_tr_raw AS (
                SELECT
                    a.snap_idx,
                    a.local_idx AS src,
                    b.local_idx AS dst,
                    CAST(0 AS TINYINT) AS pair_type,
                    CAST(
                        CASE WHEN a.y_canceled = 0 AND b.y_canceled = 0
                             THEN (EXTRACT(EPOCH FROM (COALESCE(b.t_sched_dep_utc, b.t_sched_arr_utc) - a.t_sched_arr_utc)) / 60.0)
                                  + COALESCE(b.y_delay_min, 0.0) - COALESCE(a.y_delay_min, 0.0)
                             ELSE 0.0 END
                    AS FLOAT) AS pair_margin,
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
                    ROW_NUMBER() OVER (PARTITION BY snap_idx ORDER BY hash(src * 100003 + dst)) AS rn
                FROM _e_trip
                WHERE dir_flag > 0.0
            ),
            p_um_raw AS (
                SELECT
                    snap_idx, src, dst,
                    CAST(2 AS TINYINT) AS pair_type,
                    dwell_min AS pair_margin,
                    ROW_NUMBER() OVER (PARTITION BY snap_idx ORDER BY hash(src * 100003 + dst)) AS rn
                FROM _e_umlauf
                WHERE dir_flag > 0.0
            ),
            p_ov_raw AS (
                SELECT
                    snap_idx, src, dst,
                    CAST(3 AS TINYINT) AS pair_type,
                    t_gap_min AS pair_margin,
                    ROW_NUMBER() OVER (PARTITION BY snap_idx ORDER BY hash(src * 100003 + dst)) AS rn
                FROM _e_overtake
                WHERE is_fv_to_reg > 0.5
            ),
            all_p AS (
                SELECT snap_idx, src, dst, pair_type, pair_margin FROM p_tr_raw WHERE rn <= 512
                UNION ALL
                SELECT snap_idx, src, dst, pair_type, pair_margin FROM p_trip_raw WHERE rn <= 512
                UNION ALL
                SELECT snap_idx, src, dst, pair_type, pair_margin FROM p_um_raw WHERE rn <= 256
                UNION ALL
                SELECT snap_idx, src, dst, pair_type, pair_margin FROM p_ov_raw WHERE rn <= 256
            )
            SELECT * FROM all_p ORDER BY snap_idx, pair_type, src, dst
            """
        ).df()

        if len(pairs_df) == 0:
            out["pair_index"] = torch.zeros((2, 0), dtype=torch.int32)
            out["pair_type"] = torch.zeros((0,), dtype=torch.int8)
            out["pair_margin"] = torch.zeros((0,), dtype=torch.float16)
            out["pair_ptr"] = torch.zeros(n_snaps + 1, dtype=torch.int64)
        else:
            p_snaps = pairs_df["snap_idx"].to_numpy(dtype=np.int64)
            p_counts = np.bincount(p_snaps, minlength=n_snaps)
            p_ptr = np.zeros(n_snaps + 1, dtype=np.int64)
            np.cumsum(p_counts, out=p_ptr[1:])
            pi = np.ascontiguousarray(
                np.stack(
                    [pairs_df["src"].to_numpy(dtype=np.int32), pairs_df["dst"].to_numpy(dtype=np.int32)],
                    axis=0,
                )
            )
            pm = np.ascontiguousarray(
                np.nan_to_num(pairs_df["pair_margin"].to_numpy(dtype=np.float32), nan=0.0).astype(np.float16)
            )
            pt = np.ascontiguousarray(pairs_df["pair_type"].to_numpy(dtype=np.int8))
            out["pair_index"] = torch.from_numpy(pi)
            out["pair_type"] = torch.from_numpy(pt)
            out["pair_margin"] = torch.from_numpy(pm)
            out["pair_ptr"] = torch.from_numpy(p_ptr)

    for tbl_name in ("_e_trip", "_e_umlauf", "_e_overtake", "_e_hub"):
        con.execute(f"DROP TABLE {tbl_name}")
    return out


def build_single_leg_split_cache(
    con: duckdb.DuckDBPyConnection,
    split_name: str,
    ride_adj_path: Path,
    umlauf_path: Path,
    out_dir: Path,
    target_nodes_per_chunk: int = 260_000,
) -> dict[str, Any]:
    """Build chunked snapshot graph cache for train, val, test, or knockon_slice_test."""
    t0 = time.time()
    snap_path = SNAPSHOT_FILES[split_name]
    feat_path = FEATURE_FILES[split_name]
    include_pairs = split_name in ("train", "val")

    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    # 1. Group chronological t_now_utc cutoffs into balanced chunks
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

    print(
        f"[{split_name}] Building {len(chunks_tnow)} chunk(s) across {len(tnow_rows):,} snapshots...",
        flush=True,
    )

    chunk_metas: list[dict[str, Any]] = []
    tot_nodes = 0
    tot_edges = {et: 0 for et in EDGE_TYPES}
    tot_pairs = 0

    for c_idx, tn_list in enumerate(chunks_tnow):
        tc = time.time()
        tn_min, tn_max = tn_list[0], tn_list[-1]
        n_snaps = len(tn_list)

        con.execute("CREATE OR REPLACE TEMP TABLE _chunk_snaps (snap_idx INTEGER, t_now_utc TIMESTAMP)")
        con.executemany("INSERT INTO _chunk_snaps VALUES (?, ?)", [(i, tn) for i, tn in enumerate(tn_list)])

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _chunk_nodes AS
            SELECT
                cs.snap_idx,
                CAST(ROW_NUMBER() OVER (PARTITION BY cs.snap_idx ORDER BY s.file_row_number) - 1 AS INTEGER) AS local_idx,
                CAST(s.file_row_number AS INTEGER) AS row_idx,
                s.t_now_utc,
                s.id,
                s.ride_instance_id,
                s.stop_seq,
                COALESCE(s.station_key, '') AS station_key,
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
            FROM read_parquet('{snap_path}', file_row_number=true) s
            JOIN _chunk_snaps cs ON s.t_now_utc = cs.t_now_utc
            JOIN read_parquet('{feat_path}', file_row_number=true) f ON s.file_row_number = f.file_row_number
            LEFT JOIN '{ride_adj_path}' radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
            WHERE s.t_now_utc BETWEEN TIMESTAMP '{tn_min}' AND TIMESTAMP '{tn_max}'
            ORDER BY cs.snap_idx, local_idx
            """
        )

        nodes_df = con.execute(
            "SELECT snap_idx, row_idx, EPOCH(t_now_utc)::BIGINT * 1000000 AS t_now_us FROM _chunk_nodes ORDER BY snap_idx, local_idx"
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
            "row_idx": torch.from_numpy(np.ascontiguousarray(nodes_df["row_idx"].to_numpy(dtype=np.int32))),
            "snap_t_now_us": torch.from_numpy(snap_tnow_us),
            "edge_index": packed["edge_index"],
            "edge_attr": packed["edge_attr"],
            "edge_ptr": packed["edge_ptr"],
        }
        if include_pairs:
            chunk_payload["pair_index"] = packed["pair_index"]
            chunk_payload["pair_type"] = packed["pair_type"]
            chunk_payload["pair_margin"] = packed["pair_margin"]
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
        print(
            f"[{split_name}] Chunk {c_idx + 1}/{len(chunks_tnow)}: {n_snaps} snaps, {n_nodes:,} nodes, "
            f"edges={sum(edge_cnts.values()):,}, pairs={n_p:,}, {sz_mb:.1f} MiB ({time.time() - tc:.2f}s)",
            flush=True,
        )

    print(
        f"[{split_name}] Done in {time.time() - t0:.2f}s | nodes={tot_nodes:,}, edges={tot_edges}, pairs={tot_pairs:,}",
        flush=True,
    )
    return {
        "n_nodes": tot_nodes,
        "n_snapshots": len(tnow_rows),
        "n_chunks": len(chunk_metas),
        "edge_counts": tot_edges,
        "n_pairs": tot_pairs,
        "total_size_mb": round(sum(m["size_mb"] for m in chunk_metas), 2),
        "chunks": chunk_metas,
    }


def build_transfers_cache(
    con: duckdb.DuckDBPyConnection,
    ride_adj_path: Path,
    umlauf_path: Path,
    out_dir: Path,
    target_nodes_per_chunk: int = 240_000,
) -> dict[str, Any]:
    """Build chunked graph cache for transfers_test with exact mapping to (row_idx, side) and 305,341 pairs."""
    t0 = time.time()
    split_name = "transfers_test"
    tr_snap = SNAPSHOT_FILES[split_name]
    tr_feat = FEATURE_FILES[split_name]
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    # Extract unique leg nodes across A (side=0) and B (side=1)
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

    print(f"[transfers_test] Building {len(chunks_tnow)} chunk(s) across {len(tnow_rows):,} cutoffs...", flush=True)

    chunk_metas: list[dict[str, Any]] = []
    tot_nodes = 0
    tot_edges = {et: 0 for et in EDGE_TYPES}
    tot_pairs = 0

    for c_idx, tn_list in enumerate(chunks_tnow):
        tc = time.time()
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

        # Map all transfers_test rows in this chunk's cutoffs -> (src_local, dst_local, tr_row_idx)
        tr_pairs_df = con.execute(
            f"""
            SELECT
                cs.snap_idx,
                na.local_idx AS src,
                nb.local_idx AS dst,
                CAST(s.file_row_number AS INTEGER) AS tr_row_idx,
                CAST(COALESCE(s.actual_transfer_margin_min, 0.0) AS FLOAT) AS actual_margin,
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
            np.ascontiguousarray(
                np.stack([tr_pairs_df["src"].to_numpy(dtype=np.int32), tr_pairs_df["dst"].to_numpy(dtype=np.int32)], axis=0)
            )
        )
        pair_row_idx = torch.from_numpy(np.ascontiguousarray(tr_pairs_df["tr_row_idx"].to_numpy(dtype=np.int32)))
        pair_margin = torch.from_numpy(np.ascontiguousarray(tr_pairs_df["actual_margin"].to_numpy(dtype=np.float16)))
        pair_caught = torch.from_numpy(np.ascontiguousarray(tr_pairs_df["caught"].to_numpy(dtype=np.int8)))

        chunk_file = split_dir / f"chunk_{c_idx:03d}.pt"
        chunk_payload = {
            "split": split_name,
            "chunk_idx": c_idx,
            "n_snaps": n_snaps,
            "n_nodes": n_nodes,
            "node_ptr": torch.from_numpy(node_ptr),
            "row_idx": torch.from_numpy(np.ascontiguousarray(nodes_df["row_idx"].to_numpy(dtype=np.int32))),
            "feat_side": torch.from_numpy(np.ascontiguousarray(nodes_df["feat_side"].to_numpy(dtype=np.int8))),
            "snap_t_now_us": torch.from_numpy(snap_tnow_us),
            "edge_index": packed["edge_index"],
            "edge_attr": packed["edge_attr"],
            "edge_ptr": packed["edge_ptr"],
            "pair_index": pair_index,
            "pair_row_idx": pair_row_idx,
            "pair_margin": pair_margin,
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
        print(
            f"[transfers_test] Chunk {c_idx + 1}/{len(chunks_tnow)}: {n_snaps} snaps, {n_nodes:,} nodes, "
            f"edges={sum(edge_cnts.values()):,}, tr_pairs={n_p:,}, {sz_mb:.1f} MiB ({time.time() - tc:.2f}s)",
            flush=True,
        )

    con.execute("DROP TABLE _tr_nodes_all")
    print(
        f"[transfers_test] Done in {time.time() - t0:.2f}s | nodes={tot_nodes:,}, pairs={tot_pairs:,}",
        flush=True,
    )
    return {
        "n_nodes": tot_nodes,
        "n_snapshots": len(tnow_rows),
        "n_chunks": len(chunk_metas),
        "edge_counts": tot_edges,
        "n_pairs": tot_pairs,
        "total_size_mb": round(sum(m["size_mb"] for m in chunk_metas), 2),
        "chunks": chunk_metas,
    }


def build_sample_routes_cache(
    con: duckdb.DuckDBPyConnection,
    ride_adj_path: Path,
    umlauf_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Build graph cache for sample_routes_test (600 leg rows = 1,200 leg endpoints across 333 cutoffs)."""
    t0 = time.time()
    split_name = "sample_routes_test"
    sr_snap = SNAPSHOT_FILES[split_name]
    sr_feat = FEATURE_FILES[split_name]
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

    # Exact row_idx -> (arr_global_node_idx, dep_global_node_idx) mapping for all 600 rows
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
    arr_global = node_ptr[sr_map_df["snap_idx"].to_numpy(dtype=np.int64)] + sr_map_df["arr_local"].to_numpy(dtype=np.int64)
    dep_global = node_ptr[sr_map_df["snap_idx"].to_numpy(dtype=np.int64)] + sr_map_df["dep_local"].to_numpy(dtype=np.int64)

    # Itinerary leg-to-leg transfer pairs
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
        "row_idx": torch.from_numpy(np.ascontiguousarray(nodes_df["row_idx"].to_numpy(dtype=np.int32))),
        "feat_side": torch.from_numpy(np.ascontiguousarray(nodes_df["feat_side"].to_numpy(dtype=np.int8))),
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


def verify_cache_zero_leakage(cache_dir: Path, manifest_meta: dict[str, Any]) -> dict[str, Any]:
    """Run strict zero-leakage, split-isolation, bounds, and 1:1 feature mapping assertions."""
    t0 = time.time()
    print("\n[verify] Running zero-leakage, t_now isolation, and 1:1 Parquet mapping assertions...", flush=True)

    split_tnow_ranges: dict[str, tuple[int, int]] = {}
    audit_report: dict[str, Any] = {}

    for split_name in ("train", "val", "test", "knockon_slice_test", "transfers_test", "sample_routes_test"):
        sp_meta = manifest_meta["splits"][split_name]
        is_multileg = split_name in ("transfers_test", "sample_routes_test")
        feat_path = FEATURE_FILES[split_name]
        snap_path = SNAPSHOT_FILES[split_name]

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
            ), f"{split_name}: id mismatch between features and snapshots"

        seen_rows = np.zeros(n_feat_rows, dtype=np.int32)
        min_t = 2**62
        max_t = -(2**62)
        cross_tnow_edges = 0
        nan_inf_edges = 0
        oob_edges = 0
        total_tr_pairs_covered = np.zeros(n_feat_rows, dtype=np.int32) if split_name == "transfers_test" else None

        for cm in sp_meta["chunks"]:
            ch = torch.load(cache_dir / cm["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            n_nodes = int(ch["n_nodes"])
            node_ptr = ch["node_ptr"].numpy()
            row_idx = ch["row_idx"].numpy()
            snap_t = ch["snap_t_now_us"].numpy()

            assert len(node_ptr) == n_snaps + 1
            assert node_ptr[0] == 0 and node_ptr[-1] == n_nodes
            assert len(row_idx) == n_nodes
            assert np.all(row_idx >= 0) and np.all(row_idx < n_feat_rows)

            min_t = min(min_t, int(snap_t.min()))
            max_t = max(max_t, int(snap_t.max()))

            # Check every node's t_now_utc matches its snapshot's t_now_utc (0 cross-t_now mixing!)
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

                # Check every edge in snapshot s stays strictly in [0, n_s) -> zero cross-t_now edges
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

            if split_name == "transfers_test":
                pr = ch["pair_row_idx"].numpy()
                total_tr_pairs_covered[pr] += 1

            if split_name == "sample_routes_test":
                sr_arr = ch["sr_arr_global_idx"].numpy()
                sr_dep = ch["sr_dep_global_idx"].numpy()
                assert len(sr_arr) == n_feat_rows and len(sr_dep) == n_feat_rows
                assert np.all((sr_arr >= 0) & (sr_arr < n_nodes))
                assert np.all((sr_dep >= 0) & (sr_dep < n_nodes))

        assert cross_tnow_edges == 0, f"{split_name}: cross-t_now node leakage ({cross_tnow_edges})"
        assert oob_edges == 0, f"{split_name}: out-of-snapshot edge/pair indices ({oob_edges})"
        assert nan_inf_edges == 0, f"{split_name}: NaN/Inf in edge_attr/pair_margin ({nan_inf_edges})"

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
            "exact_row_mapping": True,
        }

    # Strict chronological split isolation (Train < Val < Test/KO/Transfers/SampleRoutes)
    assert split_tnow_ranges["train"][1] < split_tnow_ranges["val"][0], "Train/Val t_now_utc overlap!"
    assert split_tnow_ranges["val"][1] < split_tnow_ranges["test"][0], "Val/Test t_now_utc overlap!"
    assert split_tnow_ranges["val"][1] < split_tnow_ranges["knockon_slice_test"][0], "Val/KO t_now_utc overlap!"
    assert split_tnow_ranges["val"][1] < split_tnow_ranges["transfers_test"][0], "Val/Transfers t_now_utc overlap!"
    assert split_tnow_ranges["val"][1] < split_tnow_ranges["sample_routes_test"][0], "Val/SR t_now_utc overlap!"

    total_bytes = sum(p.stat().st_size for p in cache_dir.rglob("*") if p.is_file())
    assert total_bytes <= MAX_CACHE_BYTES, f"Cache size {total_bytes / 1024**3:.2f} GiB > 1.5 GiB!"
    free_gb = check_disk_budget()

    audit_report["chronological_isolation"] = True
    audit_report["total_cache_mb"] = round(total_bytes / (1024 * 1024), 2)
    audit_report["free_disk_gib"] = round(free_gb, 2)
    audit_report["verify_seconds"] = round(time.time() - t0, 2)
    print(
        f"[verify] ALL ZERO-LEAKAGE & 1:1 MAPPING ASSERTIONS PASSED | "
        f"cache={audit_report['total_cache_mb']:.1f} MiB | free={free_gb:.1f} GiB | {audit_report['verify_seconds']:.2f}s",
        flush=True,
    )
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Het-ST-GATv2 Graph Cache under data/processed/gnn_cache/.")
    parser.add_argument("--memory-limit", default="16GB", help="DuckDB memory limit (default: 16GB)")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB threads (default: 4)")
    parser.add_argument("--chunk-nodes", type=int, default=260_000, help="Target nodes per chunk file (default: 260000)")
    args = parser.parse_args()

    t_all = time.time()
    free_before = check_disk_budget()
    print(f"[start] Free disk: {free_before:.2f} GiB | output={CACHE_DIR}", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = CACHE_DIR / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_feature_manifest()

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    try:
        ride_adj_path, umlauf_path = build_planned_topology_refs(con, tmp_dir)
        scaler_info = build_train_scaler_stats(manifest, CACHE_DIR / "scaler_stats.pt")

        splits_meta: dict[str, Any] = {}
        for split_name in ("train", "val", "test", "knockon_slice_test"):
            splits_meta[split_name] = build_single_leg_split_cache(
                con,
                split_name,
                ride_adj_path=ride_adj_path,
                umlauf_path=umlauf_path,
                out_dir=CACHE_DIR,
                target_nodes_per_chunk=args.chunk_nodes,
            )

        splits_meta["transfers_test"] = build_transfers_cache(
            con,
            ride_adj_path=ride_adj_path,
            umlauf_path=umlauf_path,
            out_dir=CACHE_DIR,
            target_nodes_per_chunk=args.chunk_nodes,
        )
        splits_meta["sample_routes_test"] = build_sample_routes_cache(
            con,
            ride_adj_path=ride_adj_path,
            umlauf_path=umlauf_path,
            out_dir=CACHE_DIR,
        )
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    cache_manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "edge_types": list(EDGE_TYPES),
        "edge_attr_dims": EDGE_ATTR_DIMS,
        "pair_types": list(PAIR_TYPES),
        "scaler_file": "scaler_stats.pt",
        "scaler_info": scaler_info,
        "splits": splits_meta,
    }
    leakage_audit = verify_cache_zero_leakage(CACHE_DIR, cache_manifest)
    cache_manifest["leakage_audit"] = leakage_audit
    cache_manifest["elapsed_seconds"] = round(time.time() - t_all, 2)

    with (CACHE_DIR / "cache_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(cache_manifest, f, indent=2)

    print(
        f"\n[complete] Built GNN cache in {cache_manifest['elapsed_seconds']:.2f}s | "
        f"total={leakage_audit['total_cache_mb']:.1f} MiB | free_disk={leakage_audit['free_disk_gib']:.1f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
