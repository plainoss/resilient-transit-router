"""Automated zero-leakage, 12/12 month gate, and contract tests for Bahn-Vorhersage v5."""

from __future__ import annotations

import shutil
import sys
import tarfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.build_snapshots_v5 import (  # noqa: E402
    _balance_and_normalize_train,
    build_snapshots_v5,
    generate_synthetic_bv_dataset,
    validate_month_completeness,
)
from pipeline.models.build_features_v4 import ALL_COLS as V4_ALL_COLS  # noqa: E402
from pipeline.models.build_features_v5 import (  # noqa: E402
    ALL_COLS,
    INT8_COLS,
    INT16_COLS,
    NULLABLE_COLS,
    RV_GATED_COLS,
    TIER1_COLS,
    TIER2_COLS,
    align_feature_table_for_schema,
    compute_blocked_cv_3blocks,
    load_and_pad_v4_to_v5,
    run_build_v5,
)


def _clone_and_adversarially_mutate_raw(
    src_dir: Path,
    dst_dir: Path,
    t_now_naive_utc: datetime,
    *,
    mutate_downstream_all: bool = False,
) -> None:
    """Clone 28-col BV Parquets and mutate future update_timestamp > t_now & future time_real > t_now."""
    shutil.rmtree(dst_dir, ignore_errors=True)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(src_dir.glob("*.parquet")):
        tbl = pq.read_table(p)
        df = tbl.to_pandas()

        is_fut_upd = df["update_timestamp"] > pd.Timestamp(t_now_naive_utc)
        is_fut_final = (df["time_real"] > pd.Timestamp(t_now_naive_utc)) & df["is_final"].astype(bool)
        mask = is_fut_upd | is_fut_final
        if mutate_downstream_all:
            mask = mask | ((df["time_real"] > pd.Timestamp(t_now_naive_utc)) & (df["stop_sequence"] >= 5))

        if mask.any():
            df.loc[mask, "delay"] = 999 * 60
            df.loc[mask, "time_real"] = df.loc[mask, "time_schedule"] + pd.Timedelta(minutes=999)
            df.loc[mask, "is_cancelled"] = True
            df.loc[mask, "platform_id_real"] = 99
            mut_idx = df.index[mask].tolist()
            mc = df["message_codes"].tolist()
            for i in mut_idx:
                mc[i] = [99, 25, 2]
            df["message_codes"] = mc

        out_tbl = pa.Table.from_pandas(df, schema=tbl.schema, preserve_index=False)
        pq.write_table(out_tbl, dst_dir / p.name, compression="zstd")


def test_features_v5_timestamp_perturbation_leakage_canary(tmp_path: Path) -> None:
    """Mutating update_timestamp > t_now and future/downstream time_real > t_now must yield max_abs_diff == 0.0."""
    fixed_t_now = datetime(2025, 12, 18, 12, 0, 0)

    raw_base = tmp_path / "raw_base"
    raw_pert = tmp_path / "raw_pert"
    raw_down = tmp_path / "raw_down"
    snap_base = tmp_path / "snap_base"
    snap_pert = tmp_path / "snap_pert"
    snap_down = tmp_path / "snap_down"
    feat_base = tmp_path / "feat_base"
    feat_pert = tmp_path / "feat_pert"
    feat_down = tmp_path / "feat_down"

    generate_synthetic_bv_dataset(
        raw_base,
        all_12_months=False,
        fixed_t_now_utc=fixed_t_now,
        perturb_future=False,
    )
    # Inject a causal platform reversion (4->6->4) and un-cancellation (cancel->uncancel) before t_now
    p_dec18 = raw_base / "2025-12-18.parquet"
    tbl18 = pq.read_table(p_dec18)
    df18 = tbl18.to_pandas()
    ice_seq4 = df18[(df18["category"] == "ICE") & (df18["stop_sequence"] == 4) & (df18["is_arrival"])]
    assert len(ice_seq4) >= 1
    row_template = ice_seq4.iloc[0].to_dict()
    r1 = dict(row_template)
    r1["update_timestamp"] = pd.Timestamp(datetime(2025, 12, 18, 11, 5, 0))
    r1["is_final"] = False
    r1["platform_id_real"] = 6
    r1["is_cancelled"] = True
    r1["delay"] = 60
    r1["time_real"] = r1["time_schedule"] + pd.Timedelta(seconds=60)
    df18 = pd.concat([df18, pd.DataFrame([r1])], ignore_index=True)
    pq.write_table(pa.Table.from_pandas(df18, schema=tbl18.schema, preserve_index=False), p_dec18, compression="zstd")

    _clone_and_adversarially_mutate_raw(raw_base, raw_pert, fixed_t_now, mutate_downstream_all=False)
    _clone_and_adversarially_mutate_raw(raw_base, raw_down, fixed_t_now, mutate_downstream_all=True)

    kw_snap = dict(
        train_start="2025-12-01",
        train_end="2025-12-03",
        val_start="2025-12-04",
        val_end="2025-12-06",
        test_start="2025-12-17",
        test_end="2025-12-18",
        cutoff_step_min=60,
        max_train_rows=100_000,
        allow_partial=True,
        is_smoke=True,
        memory_limit="2GB",
        threads=2,
        check_disk=False,
    )
    build_snapshots_v5(input_path=raw_base, output_dir=snap_base, **kw_snap)
    build_snapshots_v5(input_path=raw_pert, output_dir=snap_pert, **kw_snap)
    build_snapshots_v5(input_path=raw_down, output_dir=snap_down, **kw_snap)

    for sdir, fdir in ((snap_base, feat_base), (snap_pert, feat_pert), (snap_down, feat_down)):
        run_build_v5(
            out_dir=fdir,
            snapshots_dir=sdir,
            memory_limit="2GB",
            threads=2,
            chunk_size=1000,
            splits=("train", "test"),
            check_disk=False,
        )

    df_b = pq.read_table(feat_base / "features_test.parquet").to_pandas()
    df_p = pq.read_table(feat_pert / "features_test.parquet").to_pandas()
    df_d = pq.read_table(feat_down / "features_test.parquet").to_pandas()

    # Evaluate exact equality at fixed cutoff t_now = 2025-12-18 12:00:00 UTC
    t_now_ts = pd.Timestamp(fixed_t_now)
    b_cut = df_b[df_b["t_now_utc"] == t_now_ts].sort_values("id").reset_index(drop=True)
    p_cut = df_p[df_p["t_now_utc"] == t_now_ts].sort_values("id").reset_index(drop=True)
    assert len(b_cut) > 0 and len(b_cut) == len(p_cut)
    assert (b_cut["id"].to_numpy() == p_cut["id"].to_numpy()).all()

    max_abs_diff = 0.0
    for col in ALL_COLS:
        a = b_cut[col].to_numpy(dtype=np.float64)
        b = p_cut[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"Null mask mismatch on {col}"
        valid = ~np.isnan(a)
        if np.any(valid):
            d = float(np.max(np.abs(a[valid] - b[valid])))
            max_abs_diff = max(max_abs_diff, d)
            assert d == 0.0, f"LEAKAGE on {col}: max diff={d}"
    assert max_abs_diff == 0.0

    # Also assert mutating ALL rows of downstream seq >= 5 does not leak into seq <= 4 stops at t_now
    b_up = b_cut[b_cut["stop_seq"] <= 4].reset_index(drop=True)
    d_up = df_d[(df_d["t_now_utc"] == t_now_ts) & (df_d["stop_seq"] <= 4)].sort_values("id").reset_index(drop=True)
    assert len(b_up) > 0 and len(b_up) == len(d_up)
    for col in ALL_COLS:
        a = b_up[col].to_numpy(dtype=np.float64)
        b = d_up[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"Downstream null mask mismatch on {col}"
        valid = ~np.isnan(a)
        if np.any(valid):
            assert float(np.max(np.abs(a[valid] - b[valid]))) == 0.0, f"Downstream leakage on {col}"

    # Verify non-trivial v5 causal features & reversion/un-cancellation fired accurately at t_now
    ice_rows = b_cut[b_cut["id"].str.startswith("100")]
    assert len(ice_rows) >= 1
    assert (ice_rows["d_ris_update_count"] >= 2).any()
    vel = ice_rows["d_ris_vel_per_h"].to_numpy()
    assert np.isfinite(vel).any()
    assert np.all(vel[np.isfinite(vel)] >= -120.0) and np.all(vel[np.isfinite(vel)] <= 120.0)
    assert (ice_rows["platform_changed_upstream"] == 1).any()
    # Target seq 4 reverted platform 6 -> 4 before t_now, so is_platform_changed must be 0
    ice_seq4_feat = ice_rows[ice_rows["stop_seq"] == 4]
    assert len(ice_seq4_feat) == 1 and int(ice_seq4_feat["is_platform_changed"].iloc[0]) == 0
    # Target seq 5 must not treat un-canceled seq 4 as skipped_stops_ahead
    ice_seq5_feat = ice_rows[ice_rows["stop_seq"] == 5]
    if len(ice_seq5_feat) == 1:
        assert int(ice_seq5_feat["skipped_stops_ahead"].iloc[0]) == 0
    # Stops with < 2 updates must have NULL d_ris_vel_per_h
    low_upd = b_cut[b_cut["d_ris_update_count"] < 2]
    if len(low_upd) > 0:
        assert low_upd["d_ris_vel_per_h"].isna().all()
    assert (ice_rows["has_msg_code"] == 1).any()
    assert (ice_rows["msg_rolling_stock"] == 1).any()
    assert (ice_rows["msg_infra_fault"] == 1).any()
    assert np.isfinite(ice_rows["ris_fresh_x_obs"].to_numpy()).any()


def test_12_month_completeness_gate_and_tar_ingestion(tmp_path: Path) -> None:
    """Verify 12/12 month completeness gate fails on missing/empty month and passes on full 12/12 dir + .tar."""
    # 1. Missing 2025-07 must fail
    raw_missing = tmp_path / "raw_missing_jul"
    generate_synthetic_bv_dataset(raw_missing, all_12_months=True, missing_month=7)
    with pytest.raises(ValueError, match="2025-07"):
        validate_month_completeness(raw_missing, allow_partial=False, expected_year=2025)

    with pytest.raises(ValueError, match="2025-07"):
        build_snapshots_v5(
            input_path=raw_missing,
            output_dir=tmp_path / "out_fail",
            allow_partial=False,
            is_smoke=False,
            check_disk=False,
        )

    # allow_partial=True bypasses the 12/12 gate cleanly
    partial_map = validate_month_completeness(raw_missing, allow_partial=True, expected_year=2025)
    assert len(partial_map) == 11

    # 2. Empty 0-row 2025-07 parquet must also fail
    empty_tbl = pq.read_table(raw_missing / "2025-06-15.parquet").slice(0, 0)
    pq.write_table(empty_tbl, raw_missing / "2025-07-15.parquet")
    with pytest.raises(ValueError, match="2025-07"):
        validate_month_completeness(raw_missing, allow_partial=False, expected_year=2025)

    # 3. Full 12/12 directory & .tar archive pass gate and ingest cleanly
    raw_full = tmp_path / "raw_full"
    generate_synthetic_bv_dataset(raw_full, all_12_months=True)
    full_map = validate_month_completeness(raw_full, allow_partial=False, expected_year=2025)
    assert len(full_map) == 12

    tar_path = tmp_path / "2025.tar"
    with tarfile.open(tar_path, "w") as tf:
        for p in sorted(raw_full.glob("*.parquet")):
            tf.add(p, arcname=f"2025/{p.name}")

    tar_map = validate_month_completeness(tar_path, allow_partial=False, expected_year=2025)
    assert len(tar_map) == 12

    snap_tar = tmp_path / "snap_from_tar"
    summary = build_snapshots_v5(
        input_path=tar_path,
        output_dir=snap_tar,
        cutoff_step_min=360,
        max_train_rows=100,
        allow_partial=False,
        is_smoke=False,
        memory_limit="2GB",
        threads=2,
        check_disk=False,
    )
    assert 0 < summary["train_rows"] <= 150
    assert summary["val_rows"] > 0 and summary["test_rows"] > 0


def test_v5_schema_contracts_rv_gating_dynamic_cv_and_b_padding(tmp_path: Path) -> None:
    """Verify schema_version 5.0, no duplicate cols, zero NaN/Inf in non-nullables, RV gating, dynamic CV, and v4->v5 padding."""
    assert len(ALL_COLS) == len(set(ALL_COLS)) == 200
    assert len(TIER1_COLS) == 144 and len(TIER2_COLS) == 56

    raw_dir = tmp_path / "raw_bv"
    snap_dir = tmp_path / "snap_v5"
    feat_dir = tmp_path / "feat_v5"
    generate_synthetic_bv_dataset(raw_dir, all_12_months=True)
    build_snapshots_v5(
        input_path=raw_dir,
        output_dir=snap_dir,
        cutoff_step_min=180,
        max_train_rows=50_000,
        allow_partial=False,
        is_smoke=True,
        memory_limit="2GB",
        threads=2,
        check_disk=False,
    )
    manifest = run_build_v5(
        out_dir=feat_dir,
        snapshots_dir=snap_dir,
        memory_limit="2GB",
        threads=2,
        chunk_size=1000,
        check_disk=False,
    )

    assert manifest["schema_version"] == "5.0"
    assert manifest["all_cols"] == ALL_COLS
    assert manifest["rv_gated_cols"] == list(RV_GATED_COLS)
    assert len(manifest["blocked_cv_3blocks"]) == 3
    for blk in manifest["blocked_cv_3blocks"]:
        assert blk["val_start"] >= "2025-01-01"
        assert blk["val_end"] <= "2025-12-16"
        assert blk["max_allowed_date"] == "2025-12-06"

    # Dynamic CV on full 2025 dates
    full_cv = compute_blocked_cv_3blocks(
        [datetime(2025, 1, 1).date(), datetime(2025, 12, 3).date()],
        [datetime(2025, 12, 4).date(), datetime(2025, 12, 16).date()],
    )
    assert len(full_cv) == 3
    assert full_cv[-1]["val_end"] == "2025-12-16"
    assert full_cv[0]["val_end"] < full_cv[1]["val_start"]
    assert full_cv[1]["val_end"] < full_cv[2]["val_start"]

    # Check naive UTC timestamp[us] (no tz) across all snapshot & feature Parquets
    for snap_fn in (
        "snapshots_train_v5.parquet",
        "snapshots_val.parquet",
        "snapshots_test.parquet",
        "knockon_slice_test.parquet",
        "transfers_test.parquet",
        "sample_routes_test.parquet",
    ):
        s_schema = pq.read_schema(snap_dir / snap_fn)
        for field in s_schema:
            if pa.types.is_timestamp(field.type):
                assert field.type == pa.timestamp("us"), f"{snap_fn}.{field.name}: {field.type}"

    feat_schema = pq.read_schema(feat_dir / "features_val.parquet")
    assert feat_schema.field("t_now_utc").type == pa.timestamp("us")

    # Check dtypes, non-nullable finiteness, and RV gating on features_val
    df_val = pq.read_table(feat_dir / "features_val.parquet").to_pandas()
    for c in ALL_COLS:
        if c in INT8_COLS:
            assert df_val[c].dtype == np.int8, f"{c} dtype={df_val[c].dtype}"
        elif c in INT16_COLS:
            assert df_val[c].dtype == np.int16, f"{c} dtype={df_val[c].dtype}"
        elif c not in NULLABLE_COLS:
            arr = df_val[c].to_numpy()
            assert np.all(np.isfinite(arr)), f"Non-nullable column {c} has non-finite values"

    rv = df_val[df_val["is_regional"] == 1]
    assert len(rv) > 0
    assert rv["wx_temp_c"].isna().all()
    assert (rv["ferien_pop_share"] == 0.0).all()
    assert (rv["dow_sin"] == 0.0).all()
    assert (rv["dow_cos"] == 0.0).all()

    # Verify ris_fresh_x_obs is NULL whenever d_obs_upstream or ris_age_min is NULL
    missing_obs = df_val["d_obs_upstream"].isna() | df_val["ris_age_min"].isna()
    if missing_obs.any():
        assert df_val.loc[missing_obs, "ris_fresh_x_obs"].isna().all()

    # Benchmark B v4 -> v5 alignment helper (both DataFrame and Arrow Table)
    df_v4_only = df_val[["id", "t_now_utc"] + list(V4_ALL_COLS)].copy()
    padded_df = align_feature_table_for_schema(df_v4_only, V4_ALL_COLS, manifest)
    assert list(padded_df.columns) == ["id", "t_now_utc"] + ALL_COLS
    assert padded_df["d_ris_vel_per_h"].isna().all()
    assert padded_df["ris_fresh_x_obs"].isna().all()
    assert (padded_df["d_ris_update_count"] == 0).all()
    assert (padded_df["has_msg_code"] == 0).all()
    assert padded_df["msg_infra_fault"].dtype == np.int8

    v4_pq = tmp_path / "frozen_v4_mock.parquet"
    pq.write_table(pa.Table.from_pandas(df_v4_only, preserve_index=False), v4_pq)
    padded_tbl = load_and_pad_v4_to_v5(v4_pq, manifest)
    assert isinstance(padded_tbl, pa.Table)
    assert padded_tbl.schema.names == ["id", "t_now_utc"] + ALL_COLS


def test_balance_and_normalize_train_preserves_rv_when_fv_exceeds_cap(tmp_path: Path) -> None:
    """When fv_rows > max_train_rows, balancing must still preserve min_rv_frac RV rows and mean_w == 1."""
    import duckdb

    raw_rows = []
    for i in range(300):
        raw_rows.append(
            {
                "id": f"fv_{i}",
                "t_now_utc": pd.Timestamp("2025-06-01T10:00:00"),
                "train_cat": "ICE" if i % 2 == 0 else "IC",
                "train_sample_weight": 1.0,
            }
        )
    for i in range(200):
        raw_rows.append(
            {
                "id": f"rv_{i}",
                "t_now_utc": pd.Timestamp("2025-06-01T10:00:00"),
                "train_cat": "RE" if i % 2 == 0 else "S",
                "train_sample_weight": 5.0 if i % 2 == 0 else 7.5,
            }
        )
    raw_df = pd.DataFrame(raw_rows)
    tmp_raw = tmp_path / "train_raw.parquet"
    out_pq = tmp_path / "snapshots_train_v5.parquet"
    pq.write_table(pa.Table.from_pandas(raw_df, preserve_index=False), tmp_raw)

    con = duckdb.connect(":memory:")
    try:
        res = _balance_and_normalize_train(
            con,
            tmp_raw,
            out_pq,
            max_train_rows=200,
            total_rows=len(raw_df),
            fv_rows=300,
            weight_sum=float(raw_df["train_sample_weight"].sum()),
            min_rv_frac=0.55,
        )
    finally:
        con.close()

    assert res["fv_rows"] > 0 and res["rv_rows"] > 0
    assert 60 <= res["fv_rows"] <= 125
    assert 80 <= res["rv_rows"] <= 145
    out_df = pq.read_table(out_pq).to_pandas()
    assert len(out_df) == res["rows"]
    assert abs(float(out_df["train_sample_weight"].mean()) - 1.0) < 1e-3


def test_build_snapshots_v5_train_only_preserve_aux_and_cli(tmp_path: Path) -> None:
    """--train-only-preserve-aux rebuilds snapshots_train_v5 while leaving aux & eval snapshots untouched."""
    import subprocess

    raw_dir = tmp_path / "raw_bv"
    snap_dir = tmp_path / "snapshots_v6"
    eb_path = snap_dir / "poc_eb_causal_v6.json"
    generate_synthetic_bv_dataset(raw_dir, all_12_months=False)

    s1 = build_snapshots_v5(
        input_path=raw_dir,
        output_dir=snap_dir,
        eb_out_path=eb_path,
        max_train_rows=100_000,
        allow_partial=True,
        is_smoke=True,
        check_disk=False,
    )
    assert s1["train_fv_rows"] > 0 and s1["train_rv_rows"] > 0

    val_mtime_before = (snap_dir / "snapshots_val.parquet").stat().st_mtime_ns
    aux_mtime_before = (snap_dir / "_aux_stops_final.parquet").stat().st_mtime_ns
    eb_mtime_before = eb_path.stat().st_mtime_ns

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pipeline.build_snapshots_v5",
            "--input-path",
            str(raw_dir),
            "--output-dir",
            str(snap_dir),
            "--eb-out-path",
            str(eb_path),
            "--max-train-rows",
            "2000",
            "--allow-partial",
            "--skip-disk-check",
            "--train-only-preserve-aux",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}"
    assert (snap_dir / "snapshots_val.parquet").stat().st_mtime_ns == val_mtime_before
    assert (snap_dir / "_aux_stops_final.parquet").stat().st_mtime_ns == aux_mtime_before
    assert eb_path.stat().st_mtime_ns == eb_mtime_before

    tr_df = pq.read_table(snap_dir / "snapshots_train_v5.parquet").to_pandas()
    n_fv = int(tr_df["train_cat"].isin(["ICE", "IC"]).sum())
    n_rv = int((~tr_df["train_cat"].isin(["ICE", "IC"])).sum())
    assert n_fv > 0 and n_rv > 0
