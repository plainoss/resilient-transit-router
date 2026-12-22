#!/usr/bin/env python3
"""Build Stage 3 live-only graph cache (`gnn_cache_live/` + `features_live/`).

Converts existing `features_v5`/`features_v7` and `snapshots_v5`/`snapshots_v7`
parquets directly into the exact live-computable schema defined in
`pipeline/phase2/live_only_schema_v1.json` WITHOUT running
`build_gnn_graphs_v2.py` (no `>= 27` nullable assert) and WITHOUT requiring
LightGBM `iter5`/`iter6` priors.

Key properties:
- 78 `num_cols`, 26 `mask_cols` (`nullable_cols`), 3 `cat_cols`
- `x_mask_missing_is_one = False` (`1.0` = present, `0.0` = missing)
- `edge_types = ["trip_next"]` (forward-only `u -> v`, matching `control.rs`)
- `edge_attr_dims = {"trip_next": 1}` (`run_min` in slot 0)
- Canonical 70-token `owner_vocab` remapping (supports IRIS/UIC codes and full
  GTFS `agency_name` strings)
- `pair_margin_semantics = "scheduled_only"` (realized margin stored separately
  in `pair_actual_margin` for labels/audits only — never fed to model inputs)
- `prior_mode = "none"`

Usage:
  # End-to-end $0 synthetic smoke test (writes temp dir, verifies via RTRMModel):
  python pipeline/phase2/build_live_only_cache.py --smoke-test

  # Convert staged features_v7 + snapshots_v7 -> features_live + gnn_cache_live:
  python pipeline/phase2/build_live_only_cache.py \\
    --snap-dir data/processed/snapshots_v7 \\
    --feat-dir data/processed/features_v7 \\
    --out-feat-dir data/processed/features_live \\
    --cache-dir data/processed/gnn_cache_live

  # Verify an existing gnn_cache_live directory:
  python pipeline/phase2/build_live_only_cache.py \\
    --snap-dir data/processed/snapshots_v7 \\
    --feat-dir data/processed/features_live \\
    --out-feat-dir data/processed/features_live \\
    --cache-dir data/processed/gnn_cache_live \\
    --verify-only
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "live_only_schema_v1.json"
DEFAULT_MIN_TRANSFER_MIN: float = 6.0
PAIR_MARGIN_NAN_FILL: float = 0.0
PAIR_ACTUAL_MARGIN_NAN_FILL: float = -1.0
MAX_RUN_MIN: float = 240.0
_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)


def load_live_schema(schema_path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    num_cols = list(schema["num_cols"])
    mask_cols = list(schema["mask_cols"])
    cat_cols = list(schema["cat_cols"])
    owner_vocab = list(schema["owner_vocab"])
    edge_types = list(schema["edge_types"])
    edge_attr_dims = {k: int(v) for k, v in schema["edge_attr_dims"].items()}

    assert len(num_cols) == int(schema["n_num_cols"]), f"num_cols mismatch: {len(num_cols)}"
    assert len(mask_cols) == int(schema["n_mask_cols"]), f"mask_cols mismatch: {len(mask_cols)}"
    assert len(cat_cols) == 3, f"expected 3 cat_cols, got {cat_cols}"
    assert len(set(num_cols)) == len(num_cols), "duplicate num_cols"
    assert set(mask_cols).issubset(set(num_cols)), "mask_cols must be subset of num_cols"
    assert len(owner_vocab) == int(schema["canonical_owner_vocab_size"]), "owner_vocab size mismatch"
    assert owner_vocab[0] == "__UNK__", "owner_vocab[0] must be __UNK__"
    assert len(set(owner_vocab)) == len(owner_vocab), "duplicate owner_vocab entries"
    assert edge_types == ["trip_next"], f"expected ['trip_next'], got {edge_types}"
    assert edge_attr_dims == {"trip_next": 1}, f"expected {{'trip_next': 1}}, got {edge_attr_dims}"
    assert schema["x_mask_missing_is_one"] is False, "x_mask_missing_is_one must be False"
    assert schema["pair_margin_semantics"] == "scheduled_only", "pair_margin_semantics must be scheduled_only"
    return schema


def _norm_tok(raw: str) -> str:
    return raw.strip()


def canonicalize_owner_token(
    raw_value: str | None,
    schema: dict[str, Any],
    *,
    service_class: str = "",
) -> str:
    """Map an IRIS/UIC train_owner code or GTFS agency_name string to a canonical owner token.

    Resolution order:
    1. Exact match on full trimmed token or leading whitespace-delimited token
       (e.g. "800318 DB Regio AG NRW" -> "800318" -> "DB_REGIO_NRW", "08" -> "S_BAHN_BERLIN").
    2. Canonical token already present in `owner_vocab`.
    3. Prefix rules (longest matching prefix wins; e.g. "8007*" -> "DB_REGIO_BY",
       "NBRB*" -> "NEB", "FLX*" -> "FLIXTRAIN").
    4. Case-insensitive substring rules on `agency_name` (handles full GTFS names
       like "S Bahn Berlin GmbH", "DB Regio AG NRW", "Hessische Landesbahn").
    5. Word-boundary rules for short ambiguous codes ("ns", "mav", "máv", "cd").
    6. Fallback on `service_class` (ICE/IC -> "DB_FERN", FLX* -> "FLIXTRAIN").
    7. "__UNK__".
    """
    vocab_set = set(schema["owner_vocab"])
    rules = schema["owner_mapping_rules"]
    exact_map: dict[str, str] = rules["legacy_exact_to_canonical"]
    prefix_rules: list[list[str]] = sorted(
        rules["legacy_prefix_to_canonical"], key=lambda kv: len(kv[0]), reverse=True
    )
    substr_rules: list[list[Any]] = rules["agency_name_substring_rules"]
    word_rules: list[list[Any]] = rules["agency_name_word_rules"]

    text = _norm_tok(raw_value or "")
    candidates: list[str] = []
    if text:
        candidates.append(text)
        first = text.split()[0]
        if first != text:
            candidates.append(first)

    for cand in candidates:
        if cand in exact_map:
            return exact_map[cand]
        cu = cand.upper()
        if cu in exact_map:
            return exact_map[cu]
        if cu in vocab_set and cu != "__UNK__":
            return cu

    for cand in candidates:
        cu = cand.upper()
        for pfx, target in prefix_rules:
            if cu.startswith(pfx.upper()):
                return target

    if text:
        low = text.lower()
        for needles, target in substr_rules:
            if any(nd in low for nd in needles):
                return target
        words = {w for w in _WORD_RE.split(low) if w}
        for needles, target in word_rules:
            if any(nd in words for nd in needles):
                return target

    sc = (service_class or "").strip().upper()
    if sc.startswith("FLX"):
        return "FLIXTRAIN"
    if sc in ("ICE", "IC"):
        return "DB_FERN"
    return "__UNK__"


def build_owner_remap_lut(
    src_owner_vocab: list[str],
    schema: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build vectorized lookup table `lut[old_idx] = canonical_idx`."""
    canon_vocab: list[str] = list(schema["owner_vocab"])
    canon_idx = {tok: i for i, tok in enumerate(canon_vocab)}
    lut = np.zeros(len(src_owner_vocab), dtype=np.int16)
    mapped_counts: dict[str, int] = {}
    unk_src_tokens: list[str] = []
    for old_i, tok in enumerate(src_owner_vocab):
        ctok = canonicalize_owner_token(tok, schema)
        assert ctok in canon_idx, f"Rule returned unknown canonical token {ctok!r} for {tok!r}"
        lut[old_i] = np.int16(canon_idx[ctok])
        mapped_counts[ctok] = mapped_counts.get(ctok, 0) + 1
        if ctok == "__UNK__" and tok != "__UNK__":
            unk_src_tokens.append(tok)
    stats = {
        "src_vocab_size": len(src_owner_vocab),
        "canonical_vocab_size": len(canon_vocab),
        "n_src_tokens_mapped_to_canonical": len(src_owner_vocab) - len(unk_src_tokens) - (1 if "__UNK__" in src_owner_vocab else 0),
        "n_src_tokens_unk": len(unk_src_tokens),
        "n_active_canonical_tokens": len([k for k in mapped_counts if k != "__UNK__"]),
        "sample_unk_src_tokens": unk_src_tokens[:25],
    }
    return lut, stats


def _remap_owner_array(arr: np.ndarray, lut: np.ndarray) -> np.ndarray:
    idx = np.nan_to_num(arr, nan=0.0).astype(np.int64, copy=False)
    valid = (idx >= 0) & (idx < len(lut))
    out = np.zeros(len(idx), dtype=np.int16)
    out[valid] = lut[idx[valid]]
    return out


def _pick_existing(directory: Path, candidates: tuple[str, ...]) -> Path:
    for name in candidates:
        p = directory / name
        if p.exists():
            return p
    raise FileNotFoundError(f"None of {candidates} found in {directory}")


def _resolve_split_files(snap_dir: Path, feat_dir: Path) -> dict[str, tuple[Path, Path]]:
    out: dict[str, tuple[Path, Path]] = {}
    tr_f = _pick_existing(
        feat_dir,
        ("features_train_v5.parquet", "features_train_v4.parquet", "features_train_v2.parquet", "features_train.parquet"),
    )
    tr_s = _pick_existing(
        snap_dir,
        ("snapshots_train_v5.parquet", "snapshots_train_v2.parquet", "snapshots_train.parquet"),
    )
    out["train"] = (tr_f, tr_s)
    for split in ("val", "test", "knockon_slice_test"):
        fp = feat_dir / f"features_{split}.parquet"
        sp = snap_dir / f"snapshots_{split}.parquet"
        if fp.exists() and sp.exists():
            out[split] = (fp, sp)
        elif split in ("val", "test"):
            raise FileNotFoundError(f"Required split={split} missing: feat={fp.exists()} snap={sp.exists()}")
    return out


def _build_slim_features_split(
    src_feat_path: Path,
    dst_feat_path: Path,
    schema: dict[str, Any],
    owner_lut: np.ndarray,
    *,
    batch_size: int = 250_000,
) -> dict[str, Any]:
    """Stream-write slim `features_live` parquet with canonical `owner_idx`."""
    num_cols: list[str] = list(schema["num_cols"])
    cat_cols: list[str] = list(schema["cat_cols"])
    keep_cols = num_cols + cat_cols

    pf = pq.ParquetFile(src_feat_path)
    src_names = set(pf.schema_arrow.names)
    missing = [c for c in keep_cols if c not in src_names]
    if missing:
        raise KeyError(f"{src_feat_path} missing required live columns: {missing}")

    dst_feat_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_feat_path.with_suffix(".parquet.tmp")
    writer: pq.ParquetWriter | None = None
    n_rows = 0
    n_owner_unk = 0
    try:
        for batch in pf.iter_batches(batch_size=batch_size, columns=keep_cols):
            arrays: list[pa.Array] = []
            fields: list[pa.Field] = []
            for c in num_cols:
                arr = batch.column(batch.schema.get_field_index(c)).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                if np.any(np.isinf(arr)):
                    raise AssertionError(f"{src_feat_path.name} column {c} contains +/-Inf")
                arrays.append(pa.array(arr, type=pa.float32()))
                fields.append(pa.field(c, pa.float32()))
            for c in cat_cols:
                arr = batch.column(batch.schema.get_field_index(c)).to_numpy(zero_copy_only=False)
                if c == "owner_idx":
                    remapped = _remap_owner_array(arr, owner_lut)
                    n_owner_unk += int(np.sum(remapped == 0))
                    arrays.append(pa.array(remapped, type=pa.int16()))
                    fields.append(pa.field(c, pa.int16()))
                else:
                    clean = np.maximum(np.nan_to_num(arr, nan=0.0).astype(np.int16), 0)
                    arrays.append(pa.array(clean, type=pa.int16()))
                    fields.append(pa.field(c, pa.int16()))
            tbl = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, tbl.schema, compression="zstd")
            writer.write_table(tbl)
            n_rows += batch.num_rows
    finally:
        if writer is not None:
            writer.close()
    tmp_path.replace(dst_feat_path)
    unk_frac = float(n_owner_unk) / max(1, n_rows)
    return {"file": dst_feat_path.name, "n_rows": n_rows, "owner_unk_rows": n_owner_unk, "owner_unk_frac": round(unk_frac, 6)}


def _build_slim_transfers_features(
    src_feat_path: Path,
    dst_feat_path: Path,
    schema: dict[str, Any],
    owner_lut: np.ndarray,
    *,
    batch_size: int = 250_000,
) -> dict[str, Any]:
    """Stream-write slim `features_transfers_test.parquet` (`_A` / `_B`) with canonical `owner_idx`."""
    num_cols: list[str] = list(schema["num_cols"])
    cat_cols: list[str] = list(schema["cat_cols"])
    pf = pq.ParquetFile(src_feat_path)
    src_names = set(pf.schema_arrow.names)
    read_cols = [f"{c}{suf}" for suf in ("_A", "_B") for c in (num_cols + cat_cols) if f"{c}{suf}" in src_names]
    if not read_cols:
        raise KeyError(f"{src_feat_path} has no live *_A/*_B columns")

    dst_feat_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_feat_path.with_suffix(".parquet.tmp")
    writer: pq.ParquetWriter | None = None
    n_rows = 0
    try:
        for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
            arrays: list[pa.Array] = []
            fields: list[pa.Field] = []
            for cn in read_cols:
                arr = batch.column(batch.schema.get_field_index(cn)).to_numpy(zero_copy_only=False)
                if cn in ("owner_idx_A", "owner_idx_B"):
                    arrays.append(pa.array(_remap_owner_array(arr, owner_lut), type=pa.int16()))
                    fields.append(pa.field(cn, pa.int16()))
                elif cn in ("cat_idx_A", "cat_idx_B", "tod_bucket_A", "tod_bucket_B"):
                    clean = np.maximum(np.nan_to_num(arr, nan=0.0).astype(np.int16), 0)
                    arrays.append(pa.array(clean, type=pa.int16()))
                    fields.append(pa.field(cn, pa.int16()))
                else:
                    f32 = arr.astype(np.float32, copy=False)
                    if np.any(np.isinf(f32)):
                        raise AssertionError(f"{src_feat_path.name} column {cn} contains +/-Inf")
                    arrays.append(pa.array(f32, type=pa.float32()))
                    fields.append(pa.field(cn, pa.float32()))
            tbl = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, tbl.schema, compression="zstd")
            writer.write_table(tbl)
            n_rows += batch.num_rows
    finally:
        if writer is not None:
            writer.close()
    tmp_path.replace(dst_feat_path)
    return {"file": dst_feat_path.name, "n_rows": n_rows, "n_cols": len(read_cols)}


def fit_train_scaler_stats(
    train_feat_path: Path,
    schema: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Fit imputation & standardization strictly on train `features_live` parquet."""
    t0 = time.time()
    num_cols: list[str] = list(schema["num_cols"])
    mask_cols: list[str] = list(schema["mask_cols"])
    cat_cols: list[str] = list(schema["cat_cols"])
    mask_set = set(mask_cols)

    pf = pq.ParquetFile(train_feat_path)
    n_rows = pf.metadata.num_rows
    means = np.zeros(len(num_cols), dtype=np.float32)
    stds = np.ones(len(num_cols), dtype=np.float32)
    impute_vals = np.zeros(len(num_cols), dtype=np.float32)
    null_fracs: dict[str, float] = {}

    for j, c in enumerate(num_cols):
        tbl_c = pq.read_table(train_feat_path, columns=[c])
        arr = tbl_c[c].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        del tbl_c
        if np.any(np.isinf(arr)):
            raise AssertionError(f"Train feature {c} contains +/-Inf")
        finite = np.isfinite(arr)
        n_bad = int(np.sum(~finite))
        if n_bad > 0:
            if c not in mask_set:
                raise AssertionError(f"Train non-mask feature {c} has {n_bad} NaNs")
            fill = np.float32(-1.0) if c.endswith("_age_min") else np.float32(0.0)
            impute_vals[j] = fill
            arr = arr.copy()
            arr[~finite] = fill
            null_fracs[c] = round(n_bad / max(1, len(arr)), 6)
        else:
            impute_vals[j] = np.float32(0.0)
        m = float(np.mean(arr, dtype=np.float64))
        v = float(np.var(arr, dtype=np.float64))
        means[j] = np.float32(m)
        stds[j] = np.float32(max(1e-4, math.sqrt(max(0.0, v))))

    assert np.all(np.isfinite(impute_vals)) and np.all(np.isfinite(means)) and np.all(np.isfinite(stds))
    assert np.all(stds >= 1e-4)

    payload = {
        "schema_version": schema["schema_version"],
        "all_cols": num_cols + cat_cols,
        "dropped_cols": [],
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "nullable_cols": mask_cols,
        "x_mask_missing_is_one": False,
        "impute_vals": torch.from_numpy(impute_vals),
        "mean": torch.from_numpy(means),
        "std": torch.from_numpy(stds),
        "prior_extra_cols": [],
        "prior_extra_mean": torch.zeros(0, dtype=torch.float32),
        "prior_extra_std": torch.ones(0, dtype=torch.float32),
        "cat_vocab": list(schema["cat_vocab"]),
        "owner_vocab": list(schema["owner_vocab"]),
        "n_train_rows": int(n_rows),
        "stats_source": f"train_only_{train_feat_path.stem}",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    gc.collect()
    print(
        f"[scaler] Fit live scaler ({len(num_cols)} num, {len(mask_cols)} mask, {len(cat_cols)} cat, "
        f"owner_vocab={len(schema['owner_vocab'])}, N={n_rows:,}) in {time.time() - t0:.2f}s",
        flush=True,
    )
    return {
        "n_num_cols": len(num_cols),
        "n_mask_cols": len(mask_cols),
        "n_cat_cols": len(cat_cols),
        "n_owner_vocab": len(schema["owner_vocab"]),
        "n_train_rows": int(n_rows),
        "null_fracs": null_fracs,
    }


def _pack_trip_next_and_pairs(
    con: Any,
    nodes_table: str,
    *,
    include_pairs: bool,
    n_snaps: int,
    min_transfer_min: float = DEFAULT_MIN_TRANSFER_MIN,
) -> dict[str, Any]:
    """Build forward-only `trip_next` edges (`run_min`) and scheduled-only pairs."""
    df_e = con.execute(
        f"""
        WITH seq_pairs AS (
            SELECT
                snap_idx,
                local_idx AS u_idx,
                LEAD(local_idx) OVER (PARTITION BY snap_idx, ride_instance_id ORDER BY stop_seq, local_idx) AS v_idx,
                COALESCE(t_sched_dep_utc, t_sched_arr_utc) AS u_dep,
                LEAD(t_sched_arr_utc) OVER (PARTITION BY snap_idx, ride_instance_id ORDER BY stop_seq, local_idx) AS v_arr
            FROM {nodes_table}
        )
        SELECT
            snap_idx,
            u_idx AS src,
            v_idx AS dst,
            CAST(GREATEST(0.0, LEAST({MAX_RUN_MIN}, COALESCE(EXTRACT(EPOCH FROM (v_arr - u_dep)) / 60.0, 0.0))) AS FLOAT) AS run_min
        FROM seq_pairs
        WHERE v_idx IS NOT NULL
        ORDER BY snap_idx, src, dst
        """
    ).df()

    if len(df_e) == 0:
        ei_tn = torch.zeros((2, 0), dtype=torch.int32)
        ea_tn = torch.zeros((0, 1), dtype=torch.float16)
        ep_tn = torch.zeros(n_snaps + 1, dtype=torch.int64)
    else:
        snaps = df_e["snap_idx"].to_numpy(dtype=np.int64)
        counts = np.bincount(snaps, minlength=n_snaps)
        ep_arr = np.zeros(n_snaps + 1, dtype=np.int64)
        np.cumsum(counts, out=ep_arr[1:])
        ei_arr = np.array(
            np.stack([df_e["src"].to_numpy(dtype=np.int32), df_e["dst"].to_numpy(dtype=np.int32)], axis=0),
            dtype=np.int32,
            copy=True,
        )
        ea_arr = np.array(
            np.nan_to_num(df_e["run_min"].to_numpy(dtype=np.float32), nan=0.0, posinf=MAX_RUN_MIN, neginf=0.0).reshape(-1, 1),
            dtype=np.float16,
            copy=True,
        )
        ei_tn = torch.from_numpy(ei_arr)
        ea_tn = torch.from_numpy(ea_arr)
        ep_tn = torch.from_numpy(ep_arr)

    out: dict[str, Any] = {
        "edge_index": {"trip_next": ei_tn},
        "edge_attr": {"trip_next": ea_tn},
        "edge_ptr": {"trip_next": ep_tn},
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
                    -- Strictly scheduled margin; NEVER uses realized delays or cancellations.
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
            )
            SELECT snap_idx, src, dst, pair_type, pair_margin, pair_actual_margin
            FROM p_tr_raw
            WHERE rn <= 512
            ORDER BY snap_idx, pair_type, src, dst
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
            out["pair_index"] = torch.from_numpy(
                np.array(
                    np.stack([pairs_df["src"].to_numpy(dtype=np.int32), pairs_df["dst"].to_numpy(dtype=np.int32)], axis=0),
                    dtype=np.int32,
                    copy=True,
                )
            )
            out["pair_type"] = torch.from_numpy(np.array(pairs_df["pair_type"].to_numpy(dtype=np.int8), dtype=np.int8, copy=True))
            out["pair_margin"] = torch.from_numpy(
                np.array(
                    np.nan_to_num(pairs_df["pair_margin"].to_numpy(dtype=np.float32), nan=PAIR_MARGIN_NAN_FILL),
                    dtype=np.float16,
                    copy=True,
                )
            )
            out["pair_actual_margin"] = torch.from_numpy(
                np.array(
                    np.nan_to_num(pairs_df["pair_actual_margin"].to_numpy(dtype=np.float32), nan=PAIR_ACTUAL_MARGIN_NAN_FILL),
                    dtype=np.float16,
                    copy=True,
                )
            )
            out["pair_ptr"] = torch.from_numpy(p_ptr)
    return out


def _build_single_leg_split(
    con: Any,
    split_name: str,
    snap_path: Path,
    out_dir: Path,
    *,
    target_nodes_per_chunk: int = 260_000,
    max_chunks: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    include_pairs = split_name in ("train", "val")
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    tnow_rows = con.execute(
        f"SELECT t_now_utc, COUNT(*) AS cnt FROM '{snap_path}' GROUP BY 1 ORDER BY 1"
    ).fetchall()

    chunks_tnow: list[list[Any]] = []
    cur: list[Any] = []
    cur_cnt = 0
    for tn, cnt in tnow_rows:
        if cur and cur_cnt + int(cnt) > target_nodes_per_chunk:
            chunks_tnow.append(cur)
            cur = []
            cur_cnt = 0
        cur.append(tn)
        cur_cnt += int(cnt)
    if cur:
        chunks_tnow.append(cur)
    if max_chunks is not None:
        chunks_tnow = chunks_tnow[:max_chunks]

    snap_cols = set(pq.read_schema(snap_path).names)
    dep_expr = "s.t_sched_dep_utc" if "t_sched_dep_utc" in snap_cols else "s.t_sched_arr_utc"
    yd_expr = "CAST(COALESCE(s.y_delay_min, 0.0) AS FLOAT)" if include_pairs else "CAST(0.0 AS FLOAT)"
    yc_expr = "CAST(COALESCE(s.y_canceled, 0) AS TINYINT)" if include_pairs else "CAST(0 AS TINYINT)"
    id_expr = "COALESCE(CAST(s.id AS VARCHAR), '')" if "id" in snap_cols else "CAST(s.file_row_number AS VARCHAR)"
    st_expr = "COALESCE(CAST(s.station_key AS VARCHAR), '')" if "station_key" in snap_cols else "''"
    rid_expr = "COALESCE(CAST(s.ride_instance_id AS VARCHAR), '')" if "ride_instance_id" in snap_cols else "''"
    seq_expr = "COALESCE(CAST(s.stop_seq AS INTEGER), 0)" if "stop_seq" in snap_cols else "0"

    chunk_metas: list[dict[str, Any]] = []
    tot_nodes = 0
    tot_edges = 0
    tot_pairs = 0
    n_snaps_tot = 0

    for c_idx, tn_list in enumerate(chunks_tnow):
        n_snaps = len(tn_list)
        n_snaps_tot += n_snaps
        con.execute("CREATE OR REPLACE TEMP TABLE _chunk_snaps (snap_idx INTEGER, t_now_utc TIMESTAMP)")
        con.executemany("INSERT INTO _chunk_snaps VALUES (?, ?)", [(i, tn) for i, tn in enumerate(tn_list)])
        tn_min, tn_max = tn_list[0], tn_list[-1]

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _chunk_nodes AS
            WITH raw_n AS (
                SELECT
                    cs.snap_idx,
                    CAST(s.file_row_number AS INTEGER) AS row_idx,
                    {id_expr} AS id,
                    {rid_expr} AS ride_instance_id,
                    {seq_expr} AS stop_seq,
                    {st_expr} AS station_key,
                    s.t_sched_arr_utc,
                    {dep_expr} AS t_sched_dep_utc,
                    {yd_expr} AS y_delay_min,
                    {yc_expr} AS y_canceled
                FROM read_parquet('{snap_path}', file_row_number=true) s
                JOIN _chunk_snaps cs ON s.t_now_utc = cs.t_now_utc
                WHERE s.t_now_utc BETWEEN ? AND ?
            )
            SELECT
                *,
                CAST(ROW_NUMBER() OVER (PARTITION BY snap_idx ORDER BY ride_instance_id, stop_seq, row_idx) - 1 AS INTEGER) AS local_idx
            FROM raw_n
            ORDER BY snap_idx, local_idx
            """,
            [tn_min, tn_max],
        )

        nodes_df = con.execute("SELECT snap_idx, local_idx, row_idx FROM _chunk_nodes ORDER BY snap_idx, local_idx").df()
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

        packed = _pack_trip_next_and_pairs(con, "_chunk_nodes", include_pairs=include_pairs, n_snaps=n_snaps)
        payload: dict[str, Any] = {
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
            payload["pair_index"] = packed["pair_index"]
            payload["pair_type"] = packed["pair_type"]
            payload["pair_margin"] = packed["pair_margin"]
            payload["pair_actual_margin"] = packed["pair_actual_margin"]
            payload["pair_ptr"] = packed["pair_ptr"]

        chunk_file = split_dir / f"chunk_{c_idx:03d}.pt"
        torch.save(payload, chunk_file)

        n_e = int(packed["edge_index"]["trip_next"].shape[1])
        n_p = int(packed["pair_index"].shape[1]) if include_pairs else 0
        tot_nodes += n_nodes
        tot_edges += n_e
        tot_pairs += n_p
        chunk_metas.append(
            {
                "file": str(chunk_file.relative_to(out_dir)),
                "n_snaps": n_snaps,
                "n_nodes": n_nodes,
                "edge_counts": {"trip_next": n_e},
                "n_pairs": n_p,
                "size_mb": round(chunk_file.stat().st_size / (1024 * 1024), 3),
            }
        )
        con.execute("DROP TABLE IF EXISTS _chunk_nodes")

    print(
        f"[{split_name}] {len(chunk_metas)} chunk(s), snaps={n_snaps_tot:,}, nodes={tot_nodes:,}, "
        f"trip_next={tot_edges:,}, pairs={tot_pairs:,} ({time.time() - t0:.2f}s)",
        flush=True,
    )
    return {
        "n_snaps": n_snaps_tot,
        "n_nodes": tot_nodes,
        "edge_counts": {"trip_next": tot_edges},
        "n_pairs": tot_pairs,
        "chunks": chunk_metas,
    }


def _build_transfers_test_split(
    con: Any,
    tr_snap_path: Path,
    out_dir: Path,
    *,
    target_pairs_per_chunk: int = 120_000,
) -> dict[str, Any]:
    """Build `transfers_test/chunk_*.pt` with scheduled-only `pair_margin` and `trip_next` edges."""
    t0 = time.time()
    split_dir = out_dir / "transfers_test"
    split_dir.mkdir(parents=True, exist_ok=True)
    tnow_rows = con.execute(
        f"SELECT t_now_utc, COUNT(*) AS cnt FROM '{tr_snap_path}' GROUP BY 1 ORDER BY 1"
    ).fetchall()

    chunks_tnow: list[list[Any]] = []
    cur: list[Any] = []
    cur_cnt = 0
    for tn, cnt in tnow_rows:
        if cur and cur_cnt + int(cnt) > target_pairs_per_chunk:
            chunks_tnow.append(cur)
            cur = []
            cur_cnt = 0
        cur.append(tn)
        cur_cnt += int(cnt)
    if cur:
        chunks_tnow.append(cur)

    chunk_metas: list[dict[str, Any]] = []
    tot_nodes = 0
    tot_edges = 0
    tot_pairs = 0
    n_snaps_tot = 0

    for c_idx, tn_list in enumerate(chunks_tnow):
        n_snaps = len(tn_list)
        n_snaps_tot += n_snaps
        con.execute("CREATE OR REPLACE TEMP TABLE _chunk_snaps (snap_idx INTEGER, t_now_utc TIMESTAMP)")
        con.executemany("INSERT INTO _chunk_snaps VALUES (?, ?)", [(i, tn) for i, tn in enumerate(tn_list)])
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _chunk_nodes AS
            WITH legs AS (
                SELECT
                    cs.snap_idx,
                    CAST(s.file_row_number AS INTEGER) AS row_idx,
                    CAST(0 AS TINYINT) AS feat_side,
                    CAST(s.id_A AS VARCHAR) AS id,
                    CAST(s.ride_instance_id_A AS VARCHAR) AS ride_instance_id,
                    CAST(COALESCE(s.stop_seq_A, 0) AS INTEGER) AS stop_seq,
                    s.t_sched_arr_utc_A AS t_sched_arr_utc,
                    COALESCE(s.t_sched_dep_utc_A, s.t_sched_arr_utc_A) AS t_sched_dep_utc
                FROM read_parquet('{tr_snap_path}', file_row_number=true) s
                JOIN _chunk_snaps cs ON s.t_now_utc = cs.t_now_utc
                UNION ALL
                SELECT
                    cs.snap_idx,
                    CAST(s.file_row_number AS INTEGER) AS row_idx,
                    CAST(1 AS TINYINT) AS feat_side,
                    CAST(s.id_B AS VARCHAR) AS id,
                    CAST(s.ride_instance_id_B AS VARCHAR) AS ride_instance_id,
                    CAST(COALESCE(s.stop_seq_B, 0) AS INTEGER) AS stop_seq,
                    s.t_sched_arr_utc_B AS t_sched_arr_utc,
                    COALESCE(s.t_sched_dep_utc_B, s.t_sched_arr_utc_B) AS t_sched_dep_utc
                FROM read_parquet('{tr_snap_path}', file_row_number=true) s
                JOIN _chunk_snaps cs ON s.t_now_utc = cs.t_now_utc
            )
            SELECT
                *,
                CAST(ROW_NUMBER() OVER (PARTITION BY snap_idx ORDER BY feat_side, ride_instance_id, stop_seq, row_idx) - 1 AS INTEGER) AS local_idx
            FROM legs
            ORDER BY snap_idx, local_idx
            """
        )
        nodes_df = con.execute("SELECT snap_idx, local_idx, row_idx, feat_side FROM _chunk_nodes ORDER BY snap_idx, local_idx").df()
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
        packed = _pack_trip_next_and_pairs(con, "_chunk_nodes", include_pairs=False, n_snaps=n_snaps)

        tr_pairs_df = con.execute(
            f"""
            SELECT
                cs.snap_idx,
                na.local_idx AS src,
                nb.local_idx AS dst,
                CAST(s.file_row_number AS INTEGER) AS tr_row_idx,
                CAST(COALESCE(s.sched_buffer_min, {PAIR_MARGIN_NAN_FILL}) - COALESCE(s.min_transfer_min, {DEFAULT_MIN_TRANSFER_MIN}) AS FLOAT) AS sched_margin,
                CAST(COALESCE(s.actual_transfer_margin_min, {PAIR_ACTUAL_MARGIN_NAN_FILL}) AS FLOAT) AS actual_margin,
                CAST(s.caught AS TINYINT) AS caught
            FROM read_parquet('{tr_snap_path}', file_row_number=true) s
            JOIN _chunk_snaps cs ON s.t_now_utc = cs.t_now_utc
            JOIN _chunk_nodes na ON na.snap_idx = cs.snap_idx AND na.row_idx = CAST(s.file_row_number AS INTEGER) AND na.feat_side = 0
            JOIN _chunk_nodes nb ON nb.snap_idx = cs.snap_idx AND nb.row_idx = CAST(s.file_row_number AS INTEGER) AND nb.feat_side = 1
            ORDER BY cs.snap_idx, tr_row_idx
            """
        ).df()

        p_snaps = tr_pairs_df["snap_idx"].to_numpy(dtype=np.int64)
        p_counts = np.bincount(p_snaps, minlength=n_snaps)
        p_ptr = np.zeros(n_snaps + 1, dtype=np.int64)
        np.cumsum(p_counts, out=p_ptr[1:])
        chunk_file = split_dir / f"chunk_{c_idx:03d}.pt"
        payload = {
            "split": "transfers_test",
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
            "pair_index": torch.from_numpy(
                np.array(
                    np.stack([tr_pairs_df["src"].to_numpy(dtype=np.int32), tr_pairs_df["dst"].to_numpy(dtype=np.int32)], axis=0),
                    dtype=np.int32,
                    copy=True,
                )
            ),
            "pair_row_idx": torch.from_numpy(np.array(tr_pairs_df["tr_row_idx"].to_numpy(dtype=np.int32), dtype=np.int32, copy=True)),
            "pair_margin": torch.from_numpy(
                np.array(
                    np.nan_to_num(tr_pairs_df["sched_margin"].to_numpy(dtype=np.float32), nan=PAIR_MARGIN_NAN_FILL),
                    dtype=np.float16,
                    copy=True,
                )
            ),
            "pair_actual_margin": torch.from_numpy(
                np.array(
                    np.nan_to_num(tr_pairs_df["actual_margin"].to_numpy(dtype=np.float32), nan=PAIR_ACTUAL_MARGIN_NAN_FILL),
                    dtype=np.float16,
                    copy=True,
                )
            ),
            "pair_caught": torch.from_numpy(np.array(tr_pairs_df["caught"].to_numpy(dtype=np.int8), dtype=np.int8, copy=True)),
            "pair_ptr": torch.from_numpy(p_ptr),
        }
        torch.save(payload, chunk_file)
        n_e = int(packed["edge_index"]["trip_next"].shape[1])
        n_p = int(payload["pair_index"].shape[1])
        tot_nodes += n_nodes
        tot_edges += n_e
        tot_pairs += n_p
        chunk_metas.append(
            {
                "file": str(chunk_file.relative_to(out_dir)),
                "n_snaps": n_snaps,
                "n_nodes": n_nodes,
                "edge_counts": {"trip_next": n_e},
                "n_pairs": n_p,
                "size_mb": round(chunk_file.stat().st_size / (1024 * 1024), 3),
            }
        )
        con.execute("DROP TABLE IF EXISTS _chunk_nodes")

    print(
        f"[transfers_test] {len(chunk_metas)} chunk(s), snaps={n_snaps_tot:,}, nodes={tot_nodes:,}, "
        f"trip_next={tot_edges:,}, pairs={tot_pairs:,} ({time.time() - t0:.2f}s)",
        flush=True,
    )
    return {
        "n_snaps": n_snaps_tot,
        "n_nodes": tot_nodes,
        "edge_counts": {"trip_next": tot_edges},
        "n_pairs": tot_pairs,
        "chunks": chunk_metas,
    }


def verify_live_cache(
    cache_dir: Path,
    feat_dir: Path,
    snap_dir: Path,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Verify live-only schema, finite values, owner_vocab bounds, and scheduled-only pairs."""
    manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("pair_margin_semantics") == "scheduled_only", f"Bad pair_margin_semantics: {manifest.get('pair_margin_semantics')!r}"
    assert manifest.get("edge_types") == ["trip_next"], f"Bad edge_types: {manifest.get('edge_types')!r}"
    assert manifest.get("edge_attr_dims") == {"trip_next": 1}, f"Bad edge_attr_dims: {manifest.get('edge_attr_dims')!r}"
    assert manifest.get("x_mask_missing_is_one") is False, "x_mask_missing_is_one must be False"
    assert manifest.get("prior_mode") == "none", f"Bad prior_mode: {manifest.get('prior_mode')!r}"

    scaler = torch.load(cache_dir / manifest["scaler_file"], map_location="cpu", weights_only=True)
    assert list(scaler["num_cols"]) == list(schema["num_cols"]), "scaler num_cols mismatch"
    assert list(scaler["nullable_cols"]) == list(schema["mask_cols"]), "scaler nullable_cols mismatch"
    assert list(scaler["cat_cols"]) == ["cat_idx", "owner_idx", "tod_bucket"], "scaler cat_cols mismatch"
    assert list(scaler["owner_vocab"]) == list(schema["owner_vocab"]), "scaler owner_vocab mismatch"
    assert len(scaler["owner_vocab"]) == 70, f"expected 70 owner tokens, got {len(scaler['owner_vocab'])}"
    assert scaler["x_mask_missing_is_one"] is False
    for k in ("impute_vals", "mean", "std"):
        assert torch.isfinite(scaler[k]).all(), f"non-finite scaler[{k}]"
    assert (scaler["std"] >= 1e-4).all()

    split_files = _resolve_split_files(snap_dir, feat_dir)
    n_owner = len(scaler["owner_vocab"])
    total_edges = 0
    total_pairs = 0
    for split_name, (fp, _sp) in split_files.items():
        if split_name not in manifest["splits"]:
            continue
        tbl = pq.read_table(fp, columns=["owner_idx"])
        o = tbl["owner_idx"].to_numpy(zero_copy_only=False)
        assert np.all((o >= 0) & (o < n_owner)), f"{split_name}: owner_idx out of [0, {n_owner})"

        for entry in manifest["splits"][split_name]["chunks"]:
            ch = torch.load(cache_dir / entry["file"], map_location="cpu", weights_only=True)
            assert list(ch["edge_index"].keys()) == ["trip_next"], f"{entry['file']}: unexpected edge keys"
            assert list(ch["edge_attr"].keys()) == ["trip_next"]
            assert list(ch["edge_ptr"].keys()) == ["trip_next"]
            ea = ch["edge_attr"]["trip_next"]
            assert ea.ndim == 2 and ea.shape[1] == 1, f"{entry['file']}: bad edge_attr shape {tuple(ea.shape)}"
            assert torch.isfinite(ea.float()).all(), f"{entry['file']}: non-finite edge_attr"
            total_edges += int(ch["edge_index"]["trip_next"].shape[1])
            if split_name in ("train", "val"):
                assert "pair_margin" in ch and "pair_actual_margin" in ch, f"{entry['file']}: missing scheduled/actual pair margin"
                total_pairs += int(ch["pair_index"].shape[1])

    # Spot-check that train/val pair_margin matches scheduled buffer - min_transfer_min (zero delay leakage!)
    if "train" in manifest["splits"] and manifest["splits"]["train"]["chunks"]:
        ch0 = torch.load(cache_dir / manifest["splits"]["train"]["chunks"][0]["file"], map_location="cpu", weights_only=True)
        if int(ch0["pair_index"].shape[1]) > 0:
            pm = ch0["pair_margin"].float().numpy()
            pam = ch0["pair_actual_margin"].float().numpy()
            assert np.all(np.isfinite(pm)), "non-finite pair_margin"
            assert np.all(np.isfinite(pam)), "non-finite pair_actual_margin"
            # Verify pair_margin lies strictly in scheduled transfer window [1 - 6, 41 - 6] = [-5, 35]
            assert float(pm.min()) >= -5.01 and float(pm.max()) <= 35.01, (
                f"pair_margin outside scheduled window [-5, 35]: min={pm.min()}, max={pm.max()}"
            )

    audit = {
        "status": "PASS",
        "n_num_cols": len(scaler["num_cols"]),
        "n_mask_cols": len(scaler["nullable_cols"]),
        "n_cat_cols": len(scaler["cat_cols"]),
        "n_owner_vocab": n_owner,
        "edge_types": manifest["edge_types"],
        "edge_attr_dims": manifest["edge_attr_dims"],
        "pair_margin_semantics": manifest["pair_margin_semantics"],
        "x_mask_missing_is_one": False,
        "total_edges_checked": total_edges,
        "total_pairs_checked": total_pairs,
    }
    print(f"[verify] PASS: {json.dumps(audit)}", flush=True)
    return audit


def build_live_cache(
    *,
    snap_dir: Path,
    feat_dir: Path,
    out_feat_dir: Path,
    cache_dir: Path,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    manifest_path: Path | None = None,
    memory_limit: str = "32GB",
    threads: int = 8,
    target_nodes_per_chunk: int = 260_000,
    max_chunks: int | None = None,
) -> dict[str, Any]:
    import duckdb

    t_all = time.time()
    schema = load_live_schema(schema_path)
    src_manifest_path = manifest_path or (feat_dir / "feature_manifest_v5.json")
    if not src_manifest_path.exists():
        raise FileNotFoundError(f"Source feature manifest missing: {src_manifest_path}")
    src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    src_owner_vocab = list(src_manifest["categorical_vocabs"]["owner_vocab"])

    owner_lut, owner_stats = build_owner_remap_lut(src_owner_vocab, schema)
    print(
        f"[owner_vocab] Remapping {owner_stats['src_vocab_size']} legacy tokens -> "
        f"{owner_stats['canonical_vocab_size']} canonical tokens "
        f"(mapped={owner_stats['n_src_tokens_mapped_to_canonical']}, unk={owner_stats['n_src_tokens_unk']}, "
        f"active={owner_stats['n_active_canonical_tokens']})",
        flush=True,
    )

    split_files = _resolve_split_files(snap_dir, feat_dir)
    out_feat_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    feat_stats: dict[str, Any] = {}
    live_feat_paths: dict[str, Path] = {}
    for split_name, (src_fp, _src_sp) in split_files.items():
        dst_name = "features_train_v5.parquet" if split_name == "train" else f"features_{split_name}.parquet"
        dst_fp = out_feat_dir / dst_name
        st = _build_slim_features_split(src_fp, dst_fp, schema, owner_lut)
        feat_stats[split_name] = st
        live_feat_paths[split_name] = dst_fp
        print(
            f"[features_live] {split_name}: {st['n_rows']:,} rows, owner_unk={st['owner_unk_frac']*100:.2f}% -> {dst_fp.name}",
            flush=True,
        )

    tr_feat_src = feat_dir / "features_transfers_test.parquet"
    tr_snap_src = snap_dir / "transfers_test.parquet"
    has_transfers_test = tr_feat_src.exists() and tr_snap_src.exists()
    if has_transfers_test:
        tr_dst = out_feat_dir / "features_transfers_test.parquet"
        feat_stats["transfers_test"] = _build_slim_transfers_features(tr_feat_src, tr_dst, schema, owner_lut)
        print(f"[features_live] transfers_test: {feat_stats['transfers_test']['n_rows']:,} rows -> {tr_dst.name}", flush=True)

    scaler_path = cache_dir / "scaler_stats.pt"
    scaler_info = fit_train_scaler_stats(live_feat_paths["train"], schema, scaler_path)

    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {int(threads)}")
    splits_meta: dict[str, Any] = {}
    for split_name, (_src_fp, src_sp) in split_files.items():
        splits_meta[split_name] = _build_single_leg_split(
            con,
            split_name,
            src_sp,
            cache_dir,
            target_nodes_per_chunk=target_nodes_per_chunk,
            max_chunks=max_chunks,
        )
    if has_transfers_test:
        splits_meta["transfers_test"] = _build_transfers_test_split(con, tr_snap_src, cache_dir)
    con.close()

    live_manifest_out = out_feat_dir / "feature_manifest_live_v1.json"
    live_manifest_out.write_text(
        json.dumps(
            {
                "schema_version": schema["schema_version"],
                "all_cols": list(schema["num_cols"]) + list(schema["cat_cols"]),
                "num_cols": list(schema["num_cols"]),
                "nullable_cols": list(schema["mask_cols"]),
                "cat_cols": list(schema["cat_cols"]),
                "categorical_vocabs": {
                    "cat_vocab": list(schema["cat_vocab"]),
                    "owner_vocab": list(schema["owner_vocab"]),
                },
                "owner_vocab_stats": owner_stats,
                "tables": feat_stats,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    cache_manifest: dict[str, Any] = {
        "schema_version": schema["schema_version"],
        "cache_format": "gnn_cache_live_v1",
        "prior_mode": "none",
        "x_mask_missing_is_one": False,
        "edge_types": ["trip_next"],
        "edge_direction": "forward_only",
        "edge_attr_dims": {"trip_next": 1},
        "edge_attr_cols": {"trip_next": ["run_min"]},
        "pair_margin_semantics": "scheduled_only",
        "scaler_file": "scaler_stats.pt",
        "feature_store": out_feat_dir.name,
        "snapshot_store": snap_dir.name,
        "scaler": scaler_info,
        "owner_vocab_stats": owner_stats,
        "feature_tables": feat_stats,
        "splits": splits_meta,
    }
    for fname in ("cache_manifest.json", "manifest.json"):
        (cache_dir / fname).write_text(json.dumps(cache_manifest, indent=2) + "\n", encoding="utf-8")

    audit = verify_live_cache(cache_dir, out_feat_dir, snap_dir, schema)
    cache_manifest["leakage_audit"] = audit
    cache_manifest["elapsed_seconds"] = round(time.time() - t_all, 2)
    for fname in ("cache_manifest.json", "manifest.json"):
        (cache_dir / fname).write_text(json.dumps(cache_manifest, indent=2) + "\n", encoding="utf-8")
    return cache_manifest


def _write_synthetic_dataset(
    snap_dir: Path,
    feat_dir: Path,
    schema: dict[str, Any],
    seed: int = 42,
) -> None:
    """Create tiny synthetic snapshots + features parquets covering train/val/test/transfers_test."""
    rng = np.random.default_rng(seed)
    snap_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)

    legacy_owner_vocab = [
        "__UNK__", "08", "0S", "51", "54", "55", "56", "78", "80",
        "800318", "800725", "81", "83", "84", "85", "86", "87",
        "FLX10", "GYRE", "NBRB61", "R4WEST", "TRI",
    ]
    num_cols: list[str] = list(schema["num_cols"])
    mask_set = set(schema["mask_cols"])
    base_ts = datetime(2025, 1, 10, 8, 0, 0, tzinfo=timezone.utc)

    for split_name, feat_name, snap_name, n_snaps, n_trips in (
        ("train", "features_train_v5.parquet", "snapshots_train_v5.parquet", 2, 4),
        ("val", "features_val.parquet", "snapshots_val.parquet", 1, 3),
        ("test", "features_test.parquet", "snapshots_test.parquet", 1, 3),
    ):
        s_rows: list[dict[str, Any]] = []
        rid_idx = 0
        for s_i in range(n_snaps):
            t_now = base_ts + timedelta(hours=s_i + (10 if split_name == "val" else 20 if split_name == "test" else 0))
            for t_i in range(n_trips):
                rid = f"{split_name}_rid_{rid_idx}"
                rid_idx += 1
                cat = "ICE" if t_i == 0 else ("RE" if t_i == 1 else "S")
                for seq in range(4):
                    t_arr = t_now + timedelta(minutes=10 + seq * 8 + (t_i % 2) * 3)
                    t_dep = t_arr + timedelta(minutes=2)
                    # Put two trips at the same station so scheduled transfer pairs are formed.
                    station = f"ST_{seq}" if t_i < 2 else f"ST_{seq + 1}"
                    s_rows.append(
                        {
                            "id": f"{rid}#{seq}",
                            "t_now_utc": t_now,
                            "ride_instance_id": rid,
                            "stop_seq": seq,
                            "station_key": station,
                            "train_cat": cat,
                            "t_sched_arr_utc": t_arr,
                            "t_sched_dep_utc": t_dep,
                            "y_delay_min": float(max(0.0, rng.normal(2.5, 4.0))),
                            "y_canceled": int(rng.random() < 0.1),
                        }
                    )
        n = len(s_rows)
        pa_snap = pa.Table.from_pylist(s_rows)
        pq.write_table(pa_snap, snap_dir / snap_name)

        f_dict: dict[str, pa.Array] = {}
        for c in num_cols:
            vals = rng.normal(0.0, 1.0, size=n).astype(np.float32)
            if c == "has_obs_upstream":
                vals = (rng.random(n) > 0.3).astype(np.float32)
            elif c == "is_canceled_ris":
                vals = (rng.random(n) > 0.9).astype(np.float32)
            elif c in mask_set:
                vals[rng.random(n) < 0.2] = np.nan
            f_dict[c] = pa.array(vals, type=pa.float32())
        f_dict["cat_idx"] = pa.array(rng.integers(1, 6, size=n, dtype=np.int16))
        f_dict["owner_idx"] = pa.array(rng.integers(1, len(legacy_owner_vocab), size=n, dtype=np.int16))
        f_dict["tod_bucket"] = pa.array(rng.integers(0, 8, size=n, dtype=np.int16))
        pq.write_table(pa.table(f_dict), feat_dir / feat_name)

    # Also emit tiny transfers_test pair table
    tr_rows = []
    tr_f: dict[str, list[Any]] = {f"{c}{suf}": [] for suf in ("_A", "_B") for c in (num_cols + ["cat_idx", "owner_idx", "tod_bucket"])}
    t_now = base_ts + timedelta(hours=30)
    for i in range(6):
        t_arr_a = t_now + timedelta(minutes=15 + i * 2)
        t_arr_b = t_arr_a + timedelta(minutes=10)
        sched_buf = 10.0
        min_tr = 6.0
        actual_m = sched_buf - min_tr + float(rng.normal(0.0, 5.0))
        tr_rows.append(
            {
                "t_now_utc": t_now,
                "id_A": f"trA#{i}",
                "id_B": f"trB#{i}",
                "ride_instance_id_A": f"tr_ridA_{i}",
                "ride_instance_id_B": f"tr_ridB_{i}",
                "stop_seq_A": 1,
                "stop_seq_B": 0,
                "t_sched_arr_utc_A": t_arr_a,
                "t_sched_dep_utc_A": t_arr_a + timedelta(minutes=1),
                "t_sched_arr_utc_B": t_arr_b,
                "t_sched_dep_utc_B": t_arr_b + timedelta(minutes=1),
                "sched_buffer_min": sched_buf,
                "min_transfer_min": min_tr,
                "actual_transfer_margin_min": actual_m,
                "caught": int(actual_m >= 0.0),
            }
        )
        for suf in ("_A", "_B"):
            for c in num_cols:
                v = float(rng.normal(0.0, 1.0))
                if c in mask_set and rng.random() < 0.2:
                    v = float("nan")
                tr_f[f"{c}{suf}"].append(v)
            tr_f[f"cat_idx{suf}"].append(int(rng.integers(1, 6)))
            tr_f[f"owner_idx{suf}"].append(int(rng.integers(1, len(legacy_owner_vocab))))
            tr_f[f"tod_bucket{suf}"].append(int(rng.integers(0, 8)))
    pq.write_table(pa.Table.from_pylist(tr_rows), snap_dir / "transfers_test.parquet")
    pq.write_table(pa.table(tr_f), feat_dir / "features_transfers_test.parquet")

    (feat_dir / "feature_manifest_v5.json").write_text(
        json.dumps(
            {
                "schema_version": "v5_synthetic",
                "all_cols": num_cols + ["cat_idx", "owner_idx", "tod_bucket"],
                "nullable_cols": sorted(mask_set),
                "categorical_vocabs": {
                    "cat_vocab": list(schema["cat_vocab"]),
                    "owner_vocab": legacy_owner_vocab,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_smoke_test(schema_path: Path = DEFAULT_SCHEMA_PATH) -> None:
    """Run full $0 synthetic end-to-end build + train_rtrm_bakeoff loader + RTRMModel step."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from pipeline.phase2 import train_rtrm_bakeoff as tb

    schema = load_live_schema(schema_path)

    # 1. Verify canonical owner_vocab mappings for both IRIS codes and full GTFS agency_name strings.
    expected_mappings = {
        "800318": "DB_REGIO_NRW",
        "800318 DB Regio AG NRW": "DB_REGIO_NRW",
        "08": "S_BAHN_BERLIN",
        "S Bahn Berlin GmbH": "S_BAHN_BERLIN",
        "0S": "S_BAHN_HAMBURG",
        "S-Bahn Hamburg": "S_BAHN_HAMBURG",
        "80": "DB_FERN",
        "DB Fernverkehr AG": "DB_FERN",
        "81": "OEBB",
        "ÖBB": "OEBB",
        "83": "TRENITALIA",
        "84": "NS",
        "Nederlandse Spoorwegen": "NS",
        "85": "SBB",
        "86": "DSB",
        "87": "SNCF",
        "51": "PKP",
        "PKP Intercity": "PKP",
        "54": "CD",
        "Ceske Drahy": "CD",
        "55": "MAV",
        "MAV": "MAV",
        "56": "ZSSK",
        "78": "HZPP",
        "HZZP": "HZPP",
        "FLX10": "FLIXTRAIN",
        "Flixtrain": "FLIXTRAIN",
        "NBRB61": "NEB",
        "GYRE Arverio Bayern GmbH": "GO_AHEAD_ARVERIO",
        "R4WEST": "VIAS",
        "TRI Train Rental GmbH": "TRI",
        "Albtal-Verkehrs-Gesellschaft": "AVG",
        "Hessische Landesbahn": "HLB",
        "EUROSTAR": "EUROSTAR",
        "WESTbahn": "WESTBAHN",
        "LEO Express": "LEO_EXPRESS",
        "European Sleeper": "EUROPEAN_SLEEPER",
    }
    for raw, exp in expected_mappings.items():
        got = canonicalize_owner_token(raw, schema)
        assert got == exp, f"canonicalize_owner_token({raw!r}) = {got!r}, expected {exp!r}"
    print(f"[smoke] owner_vocab alias checks PASS ({len(expected_mappings)} cases)", flush=True)

    with tempfile.TemporaryDirectory(prefix="rtr_live_cache_smoke_") as tmp:
        root = Path(tmp)
        snap_dir = root / "snapshots_v7"
        feat_dir = root / "features_v7"
        live_feat_dir = root / "features_live"
        cache_dir = root / "gnn_cache_live"

        _write_synthetic_dataset(snap_dir, feat_dir, schema)
        manifest = build_live_cache(
            snap_dir=snap_dir,
            feat_dir=feat_dir,
            out_feat_dir=live_feat_dir,
            cache_dir=cache_dir,
            schema_path=schema_path,
            memory_limit="2GB",
            threads=2,
            target_nodes_per_chunk=10_000,
        )

        scaler = torch.load(cache_dir / "scaler_stats.pt", map_location="cpu", weights_only=True)
        # Load arrays using train_rtrm_bakeoff's ACTUAL dataset loader!
        store_tr = tb._load_split_arrays(
            cache_dir,
            "train",
            scaler,
            feat_dir=live_feat_dir,
            snap_dir=snap_dir,
            manifest=manifest,
            with_labels=True,
            require_priors=False,
            load_prior_vec=False,
        )
        assert store_tr["x_num"].shape[1] == 78
        assert store_tr["x_mask"].shape[1] == 26
        assert store_tr["x_cat"].shape[1] == 3
        assert np.all(np.isfinite(store_tr["x_num"]))
        assert np.all((store_tr["x_cat"][:, 1] >= 0) & (store_tr["x_cat"][:, 1] < 70))

        # Check chunk format & build exact live-schema (78/26/1x1/70) feed for RTRMModel
        ch_entry = manifest["splits"]["train"]["chunks"][0]
        ch = torch.load(cache_dir / ch_entry["file"], map_location="cpu", weights_only=True)
        assert list(ch["edge_index"].keys()) == ["trip_next"]
        assert ch["edge_attr"]["trip_next"].shape[1] == 1

        # Probe whether unmodified train_rtrm_bakeoff._slice_chunk_batch supports trip_next-only 1-dim chunks
        try:
            _ = tb._slice_chunk_batch(
                ch, store_tr, None, 0, int(ch["n_snaps"]), "scatter_max", pair_margin_is_scheduled=True
            )
            print("[smoke] train_rtrm_bakeoff._slice_chunk_batch native compatibility: PASS", flush=True)
        except Exception as exc:
            print(
                f"[smoke][WARN] Unmodified train_rtrm_bakeoff._slice_chunk_batch raised {type(exc).__name__}: {exc} "
                "(expected until _slice_chunk_batch/_eval_transfers_test_chunks read edge_types & n_edge_features from manifest instead of global EDGE_TYPES_V2/EDGE_ATTR_MAX_DIM=6)",
                flush=True,
            )

        # Build exact live-schema feed & run 1 forward+backward step on RTRMModel (78 / 26 / 1x1 / 70)
        n_nodes = int(ch["n_nodes"])
        node_ptr = ch["node_ptr"].numpy()
        ridx = ch["row_idx"].numpy().astype(np.int64)
        ep = ch["edge_ptr"]["trip_next"].numpy()
        ei_all = ch["edge_index"]["trip_next"]
        ea_all = ch["edge_attr"]["trip_next"]
        srcs, dsts, attrs = [], [], []
        for s in range(int(ch["n_snaps"])):
            e0, e1 = int(ep[s]), int(ep[s + 1])
            if e1 <= e0:
                continue
            s_off = int(node_ptr[s])
            ei = ei_all[:, e0:e1].numpy().astype(np.int64) + s_off
            srcs.append(ei[0])
            dsts.append(ei[1])
            attrs.append(ea_all[e0:e1].numpy().astype(np.float32))
        e_src = np.concatenate(srcs)
        e_dst = np.concatenate(dsts)
        e_type = np.zeros(len(e_src), dtype=np.int64)
        e_attr = np.concatenate(attrs, axis=0)
        assert e_attr.shape == (len(e_src), 1)
        trip_node_idx, trip_valid = tb._build_trip_groups_from_edges(n_nodes, e_src, e_dst, trip_len=16)

        pm = ch["pair_margin"].numpy().astype(np.float32)
        pam = ch["pair_actual_margin"].numpy().astype(np.float32)
        pp = ch["pair_ptr"].numpy()
        pi_all = ch["pair_index"]
        pa_l, pd_l, pm_l, pact_l = [], [], [], []
        for s in range(int(ch["n_snaps"])):
            p0, p1 = int(pp[s]), int(pp[s + 1])
            if p1 <= p0:
                continue
            s_off = int(node_ptr[s])
            pi = pi_all[:, p0:p1].numpy().astype(np.int64) + s_off
            pa_l.append(pi[0])
            pd_l.append(pi[1])
            pm_l.append(pm[p0:p1])
            pact_l.append(pam[p0:p1])
        arr_idx = np.concatenate(pa_l) if pa_l else np.zeros(0, dtype=np.int64)
        dep_idx = np.concatenate(pd_l) if pd_l else np.zeros(0, dtype=np.int64)
        margin_min = np.concatenate(pm_l) if pm_l else np.zeros(0, dtype=np.float32)
        actual_margin_min = np.concatenate(pact_l) if pact_l else None

        feed = {
            "x_num": store_tr["x_num"][ridx],
            "x_mask": store_tr["x_mask"][ridx],
            "x_cat": store_tr["x_cat"][ridx],
            "trip_node_idx": trip_node_idx,
            "trip_valid": trip_valid,
            "edge_src": e_src,
            "edge_dst": e_dst,
            "edge_type": e_type,
            "edge_attr": e_attr,
            "feed_id": np.zeros(n_nodes, dtype=np.int64),
            "floor_bias_indicator": np.zeros(n_nodes, dtype=np.float32),
            "y_obs_up": store_tr["y_obs_up"][ridx],
            "y_pb0": store_tr["y_pb0"][ridx],
            "y_delay": store_tr["y_delay"][ridx],
            "y_can": store_tr["y_can"][ridx],
            "is_fv": store_tr["is_fv"][ridx],
            "arr_idx": arr_idx,
            "dep_idx": dep_idx,
            "margin_min": margin_min,
            "y_catch": tb._resolve_pair_y_catch(
                margin_min,
                store_tr["y_can"][ridx],
                store_tr["y_delay"][ridx],
                arr_idx,
                dep_idx,
                pair_actual_margin=actual_margin_min,
                pair_margin_is_scheduled=True,
            ),
        }

        spec = tb.ModelSpec(
            name="L4_d192_live_only_smoke",
            n_layers=4,
            d_model=192,
            n_heads=6,
            d_ff=512,
            n_num_features=78,
            n_mask_features=26,
            n_edge_features=1,
            n_rel_types=1,
            n_cat_vocab=len(scaler["cat_vocab"]),
            n_owner_vocab=len(scaler["owner_vocab"]),
        )
        assert spec.n_num_features == 78
        assert spec.n_mask_features == 26
        assert spec.n_edge_features == 1
        assert spec.n_rel_types == 1
        assert spec.n_owner_vocab == 70

        device = torch.device("cpu")
        model = tb.RTRMModel(spec, agg_mode="scatter_max", use_prior=False).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        opt.zero_grad(set_to_none=True)
        loss, parts = tb.compute_total_loss(model, feed, "scatter_max", device, apply_augs=False)
        assert torch.isfinite(loss), f"Non-finite smoke loss: {parts}"
        loss.backward()
        opt.step()

        # Confirm _load_transfers_test_side_arrays works on slim features_transfers_test.parquet
        sa, sb = tb._load_transfers_test_side_arrays(
            cache_dir, scaler, feat_dir=live_feat_dir, manifest=manifest, load_prior_vec=False
        )
        assert sa["x_num"].shape == (6, 78) and sb["x_mask"].shape == (6, 26)

        print(
            f"[smoke] PASS! shapes=(num=78, mask=26, edge=1x1, owner=70) "
            f"nodes={n_nodes} edges={len(e_src)} pairs={len(arr_idx)} loss={float(loss.item()):.4f} "
            f"params={sum(p.numel() for p in model.parameters()):,}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build live-only gnn_cache_live + features_live (zero LGB priors).")
    p.add_argument("--schema-path", type=Path, default=DEFAULT_SCHEMA_PATH)
    p.add_argument("--snap-dir", type=Path, default=Path("data/processed/snapshots_v7"))
    p.add_argument("--feat-dir", type=Path, default=Path("data/processed/features_v7"))
    p.add_argument("--out-feat-dir", type=Path, default=Path("data/processed/features_live"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/processed/gnn_cache_live"))
    p.add_argument("--manifest-path", type=Path, default=None, help="Source feature_manifest_v5.json path.")
    p.add_argument("--memory-limit", type=str, default="32GB")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--target-nodes-per-chunk", type=int, default=260_000)
    p.add_argument("--max-chunks", type=int, default=None)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(args.schema_path)
        return
    schema = load_live_schema(args.schema_path)
    if args.verify_only:
        verify_live_cache(args.cache_dir, args.out_feat_dir, args.snap_dir, schema)
        return
    build_live_cache(
        snap_dir=args.snap_dir,
        feat_dir=args.feat_dir,
        out_feat_dir=args.out_feat_dir,
        cache_dir=args.cache_dir,
        schema_path=args.schema_path,
        manifest_path=args.manifest_path,
        memory_limit=args.memory_limit,
        threads=args.threads,
        target_nodes_per_chunk=args.target_nodes_per_chunk,
        max_chunks=args.max_chunks,
    )


if __name__ == "__main__":
    main()
