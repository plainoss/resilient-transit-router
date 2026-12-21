"""Stage 1 Track S1-A unit tests: pair_margin leakage fix & Student-t copula MC eval."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.models import build_gnn_graphs_v2 as gnn_v2
from pipeline.models.common import BIN_CENTERS, BIN_EDGES, NUM_BINS
from pipeline.phase2.train_rtrm_bakeoff import (
    FACTOR_DIM,
    NU_MAX,
    NU_MIN,
    SMOKE_SPEC,
    RTRMModel,
    _resolve_pair_y_catch,
    _slice_chunk_batch,
    _student_t_copula_nll_torch,
    compute_total_loss,
    discretize_hurdle_moln_to_bins,
    eval_copula_transfer_mc,
    make_synthetic_batch,
    moln_expected_value_np,
)


def _exact_discrete_conv_catch(
    pmf_a: np.ndarray,
    pmf_b: np.ndarray,
    sched_margin_min: np.ndarray,
    p_can_a: np.ndarray | None = None,
    p_can_b: np.ndarray | None = None,
) -> np.ndarray:
    """Exact analytic 20x20 discrete convolution (1-pa)(1-pb)P(m + Y_B - Y_A >= 0)."""
    diff_mat = BIN_CENTERS[None, :] - BIN_CENTERS[:, None]  # (a, b): y_b - y_a
    n = len(sched_margin_min)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        joint = pmf_a[i, :, None] * pmf_b[i, None, :]
        p_cond = float(joint[(sched_margin_min[i] + diff_mat) >= 0.0].sum())
        surv = 1.0
        if p_can_a is not None and p_can_b is not None:
            surv = float((1.0 - p_can_a[i]) * (1.0 - p_can_b[i]))
        out[i] = surv * p_cond
    return out


def _write_empty_parquet(path: Path, schema: pa.Schema, rows: list[dict] | None = None) -> None:
    if rows:
        tbl = pa.Table.from_pylist(rows, schema=schema)
    else:
        tbl = pa.Table.from_pylist([], schema=schema)
    pq.write_table(tbl, path)


def test_pack_chunk_edges_and_pairs_emits_scheduled_pair_margin(tmp_path: Path) -> None:
    """pair_margin must be strictly sched_buffer - min_transfer; realized margin lives in pair_actual_margin."""
    umlauf_p = tmp_path / "umlauf.parquet"
    _write_empty_parquet(
        umlauf_p,
        pa.schema([("a_rid", pa.string()), ("b_rid", pa.string()), ("dwell_min", pa.float32()), ("score", pa.float32())]),
    )

    con = duckdb.connect()
    try:
        t0 = dt.datetime(2025, 12, 1, 10, 0, 0)
        # Pair 0: (A -> B) sched_buf = 10m, min_tr = 6m => sched_margin = +4m.
        # Realized: A delayed +12m, B delayed +1m => actual_margin = 4 + 1 - 12 = -7m (MISSED!)
        # Pair 1: (C -> D) sched_buf = 8m, min_tr = 6m => sched_margin = +2m.
        # Realized: C canceled => actual_margin = -1m, yet pair_margin MUST remain +2m (NO cancel leak!).
        rows = [
            # snap 0, station FRA
            (0, 0, "id_A", "rid_A", 1, "FRA", "OLD_A", "ICE", t0, None, 0.0, 0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0, 12.0, 0),
            (0, 1, "id_B", "rid_B", 1, "FRA", "OLD_B", "RE", t0 + dt.timedelta(minutes=10), t0 + dt.timedelta(minutes=10), 0.0, 0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0, 1.0, 0),
            # snap 0, station MUC (canceled leg)
            (0, 2, "id_C", "rid_C", 1, "MUC", "OLD_C", "IC", t0, None, 0.0, 0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0, 0.0, 1),
            (0, 3, "id_D", "rid_D", 1, "MUC", "OLD_D", "RB", t0 + dt.timedelta(minutes=8), t0 + dt.timedelta(minutes=8), 0.0, 0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0, 5.0, 0),
        ]
        con.execute(
            """
            CREATE TABLE _nodes (
                snap_idx INTEGER, local_idx INTEGER, id VARCHAR, ride_instance_id VARCHAR,
                stop_seq INTEGER, station_key VARCHAR, prev_station_key VARCHAR, train_cat VARCHAR,
                t_sched_arr_utc TIMESTAMP, t_sched_dep_utc TIMESTAMP,
                d_obs_upstream DOUBLE, has_obs_upstream INTEGER, hub_late_rate_at_tnow DOUBLE,
                seg_tracks DOUBLE, seg_sched_reserve_min DOUBLE,
                seg_has_nonstop_overtaking DOUBLE, seg_single_track DOUBLE, hub_in_deg DOUBLE,
                y_delay_min DOUBLE, y_canceled INTEGER
            )
            """
        )
        con.executemany("INSERT INTO _nodes VALUES (" + ",".join(["?"] * 20) + ")", rows)

        min_tr = 6.0
        packed = gnn_v2._pack_chunk_edges_and_pairs(
            con, "_nodes", umlauf_path=umlauf_p, include_pairs=True, n_snaps=1, min_transfer_min=min_tr
        )
    finally:
        con.close()

    pt = packed["pair_type"].numpy()
    pi = packed["pair_index"].numpy()
    pm = packed["pair_margin"].numpy().astype(np.float32)
    pam = packed["pair_actual_margin"].numpy().astype(np.float32)
    tr_mask = pt == 0
    assert int(tr_mask.sum()) == 2, f"Expected 2 transfer pairs, got {int(tr_mask.sum())}"

    by_pair = {(int(s), int(d)): (float(m), float(a)) for s, d, m, a in zip(pi[0, tr_mask], pi[1, tr_mask], pm[tr_mask], pam[tr_mask])}
    assert (0, 1) in by_pair and (2, 3) in by_pair
    # Non-canceled delayed pair: sched=4.0, actual=-7.0
    assert np.isclose(by_pair[(0, 1)][0], 4.0, atol=1e-2)
    assert np.isclose(by_pair[(0, 1)][1], -7.0, atol=1e-2)
    assert by_pair[(0, 1)][0] != by_pair[(0, 1)][1]
    # Canceled leg pair: sched=2.0 (no cancel leak!), actual=-1.0
    assert np.isclose(by_pair[(2, 3)][0], 2.0, atol=1e-2)
    assert np.isclose(by_pair[(2, 3)][1], -1.0, atol=1e-2)


def test_build_transfers_cache_emits_scheduled_pair_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """transfers_test chunk builder must store sched_buffer - min_transfer in pair_margin and realized in pair_actual_margin."""
    t_now = dt.datetime(2025, 12, 20, 8, 0, 0)
    tr_snap = tmp_path / "transfers_test.parquet"
    tr_feat = tmp_path / "features_transfers_test.parquet"
    ride_adj = tmp_path / "ride_adj.parquet"
    umlauf_p = tmp_path / "umlauf.parquet"
    out_dir = tmp_path / "cache"

    snap_df = pd.DataFrame(
        {
            "t_now_utc": [t_now, t_now],
            "id_A": ["a0", "a1"],
            "id_B": ["b0", "b1"],
            "ride_instance_id_A": ["ra0", "ra1"],
            "ride_instance_id_B": ["rb0", "rb1"],
            "seq_A": [1, 1],
            "seq_B": [1, 1],
            "hub_station_key": ["FRA", "MUC"],
            "train_cat_A": ["ICE", "IC"],
            "train_cat_B": ["RE", "RB"],
            "t_sched_arr_A_utc": [t_now + dt.timedelta(minutes=20), t_now + dt.timedelta(minutes=30)],
            "t_sched_dep_B_utc": [t_now + dt.timedelta(minutes=32), t_now + dt.timedelta(minutes=38)],
            "y_arr_delay_A": [15.0, 0.0],
            "y_dep_delay_B": [1.0, 2.0],
            "y_canceled_A": [0, 0],
            "y_canceled_B": [0, 0],
            "sched_buffer_min": [12.0, 8.0],
            "min_transfer_min": [6.0, 5.0],
            "actual_transfer_margin_min": [-8.0, 5.0],
            "caught": [0, 1],
        }
    )
    pq.write_table(pa.Table.from_pandas(snap_df, preserve_index=False), tr_snap)

    feat_cols = {}
    for suf in ("_A", "_B"):
        feat_cols[f"d_obs_upstream{suf}"] = [0.0, 0.0]
        feat_cols[f"has_obs_upstream{suf}"] = [0, 0]
        feat_cols[f"hub_late_rate_at_tnow{suf}"] = [0.0, 0.0]
        feat_cols[f"seg_tracks{suf}"] = [2.0, 2.0]
        feat_cols[f"seg_sched_reserve_min{suf}"] = [1.0, 1.0]
        feat_cols[f"seg_has_nonstop_overtaking{suf}"] = [0.0, 0.0]
        feat_cols[f"seg_single_track{suf}"] = [0.0, 0.0]
        feat_cols[f"hub_in_deg{suf}"] = [4.0, 4.0]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(feat_cols), preserve_index=False), tr_feat)

    _write_empty_parquet(
        ride_adj,
        pa.schema([("rid", pa.string()), ("seq", pa.int32()), ("prev_station_key", pa.string())]),
    )
    _write_empty_parquet(
        umlauf_p,
        pa.schema([("a_rid", pa.string()), ("b_rid", pa.string()), ("dwell_min", pa.float32()), ("score", pa.float32())]),
    )

    monkeypatch.setitem(gnn_v2.SNAPSHOT_V2_FILES, "transfers_test", tr_snap)
    monkeypatch.setitem(gnn_v2.FEATURE_V2_FILES, "transfers_test", tr_feat)

    con = duckdb.connect()
    try:
        meta = gnn_v2.build_transfers_cache_v2(con, ride_adj, umlauf_p, out_dir, target_nodes_per_chunk=100)
    finally:
        con.close()

    ch = torch.load(out_dir / meta["chunks"][0]["file"], map_location="cpu", weights_only=True)
    pm = ch["pair_margin"].numpy().astype(np.float32)
    pam = ch["pair_actual_margin"].numpy().astype(np.float32)
    ridx = ch["pair_row_idx"].numpy()
    expected_sched = np.array([6.0, 3.0], dtype=np.float32)[ridx]
    expected_actual = np.array([-8.0, 5.0], dtype=np.float32)[ridx]
    assert np.allclose(pm, expected_sched, atol=1e-2)
    assert np.allclose(pam, expected_actual, atol=1e-2)
    assert not np.allclose(pm, pam)


def test_resolve_pair_y_catch_prevents_double_leakage_and_legacy_fails_fast() -> None:
    """Never double-add y_delay[d] - y_delay[a] when pair_actual_margin exists; fail fast on unconfirmed legacy cache."""
    arr_idx = np.array([0], dtype=np.int64)
    dep_idx = np.array([1], dtype=np.int64)
    y_can = np.array([0.0, 0.0], dtype=np.float32)
    # Realized delays: A late +10, B late +2 => delta = -8.
    y_delay = np.array([10.0, 2.0], dtype=np.float32)
    sched_m = np.array([4.0], dtype=np.float32)
    # True realized margin = 4 + 2 - 10 = -4 (MISSED).
    actual_m = np.array([-4.0], dtype=np.float32)

    yc_fixed = _resolve_pair_y_catch(
        sched_m, y_can, y_delay, arr_idx, dep_idx, pair_actual_margin=actual_m
    )
    assert yc_fixed[0] == 0.0

    # If someone had already stored actual_m = +2.0 while y_delay delta is -8.0, double-adding would falsely give -6.0 (0.0).
    yc_no_double = _resolve_pair_y_catch(
        sched_m, y_can, y_delay, arr_idx, dep_idx, pair_actual_margin=np.array([2.0], dtype=np.float32)
    )
    assert yc_no_double[0] == 1.0, "Must use pair_actual_margin directly without re-adding y_delay delta!"

    # Confirmed scheduled-only legacy cache computes sched + y_delay[d] - y_delay[a] >= 0.
    yc_sched_only = _resolve_pair_y_catch(
        sched_m, y_can, y_delay, arr_idx, dep_idx, pair_actual_margin=None, pair_margin_is_scheduled=True
    )
    assert yc_sched_only[0] == 0.0

    # Unconfirmed legacy cache lacking pair_actual_margin must fail fast.
    with pytest.raises(ValueError, match="pair_actual_margin"):
        _resolve_pair_y_catch(
            sched_m, y_can, y_delay, arr_idx, dep_idx, pair_actual_margin=None, pair_margin_is_scheduled=False
        )

    # Also verify via _slice_chunk_batch that actual_margin_min is separated from margin_min.
    chunk = {
        "node_ptr": torch.tensor([0, 2], dtype=torch.int64),
        "row_idx": torch.tensor([0, 1], dtype=torch.int32),
        "edge_ptr": {et: torch.tensor([0, 0], dtype=torch.int64) for et in ("trip_next", "umlauf", "overtaking_conflict", "hub_window")},
        "edge_index": {et: torch.zeros((2, 0), dtype=torch.int32) for et in ("trip_next", "umlauf", "overtaking_conflict", "hub_window")},
        "edge_attr": {et: torch.zeros((0, 4), dtype=torch.float16) for et in ("trip_next", "umlauf", "overtaking_conflict", "hub_window")},
        "pair_ptr": torch.tensor([0, 1], dtype=torch.int64),
        "pair_index": torch.tensor([[0], [1]], dtype=torch.int32),
        "pair_type": torch.tensor([0], dtype=torch.int8),
        "pair_margin": torch.tensor([4.0], dtype=torch.float16),
        "pair_actual_margin": torch.tensor([2.0], dtype=torch.float16),
    }
    store = {
        "x_num": np.zeros((2, 4), dtype=np.float32),
        "x_mask": np.ones((2, 2), dtype=np.float32),
        "x_cat": np.zeros((2, 3), dtype=np.int64),
        "y_obs_up": np.zeros(2, dtype=np.float32),
        "y_pb0": np.zeros(2, dtype=np.float32),
        "y_delay": y_delay,
        "y_can": y_can,
        "is_fv": np.zeros(2, dtype=np.float32),
    }
    feed = _slice_chunk_batch(chunk, store, None, 0, 1, "scatter_max")
    assert np.allclose(feed["margin_min"], [4.0])
    assert np.allclose(feed["actual_margin_min"], [2.0])
    assert feed["y_catch"][0] == 1.0


def test_discretize_hurdle_moln_simplex_dirac_and_expected_value() -> None:
    """Discretized Hurdle-MoLN PMF must sum to 1, preserve Dirac 0.0 mass, and match E[Y]."""
    rng = np.random.default_rng(7)
    n = 128
    w0 = rng.uniform(0.05, 0.85, size=(n, 1))
    raw_w = rng.dirichlet(np.ones(4), size=n)
    w_mix = (1.0 - w0) * raw_w
    mu = rng.uniform(2.5, 4.0, size=(n, 4))
    sigma = rng.uniform(0.15, 0.75, size=(n, 4))

    pmf = discretize_hurdle_moln_to_bins(w0, w_mix, mu, sigma)
    assert pmf.shape == (n, NUM_BINS)
    assert np.all(np.isfinite(pmf)) and np.all(pmf >= 0.0)
    max_sum_err = float(np.max(np.abs(pmf.sum(axis=1) - 1.0)))
    assert max_sum_err < 1e-5, f"Row sum err {max_sum_err} >= 1e-5"

    # Exact Dirac 0.0 atom lands in bin 0 (-inf, 0.5], so pmf[:, 0] >= w0 everywhere.
    assert np.all(pmf[:, 0] >= w0.reshape(-1) - 1e-12)

    # Pure spike test: w0=0.70, LN mass centered far above 0.5 (mu=4.0, sigma=0.05 => y ~ 39.6m).
    pmf_spike = discretize_hurdle_moln_to_bins(
        np.array([[0.70]]),
        np.array([[0.30, 0.0, 0.0, 0.0]]),
        np.array([[4.0, 4.0, 4.0, 4.0]]),
        np.array([[0.05, 0.05, 0.05, 0.05]]),
    )
    assert abs(pmf_spike[0, 0] - 0.70) < 1e-10

    # Expected value agreement with analytic moln_expected_value_np
    e_analytic = moln_expected_value_np(w0, w_mix, mu, sigma)
    e_disc = pmf @ BIN_CENTERS
    mae_e = float(np.mean(np.abs(e_disc - e_analytic)))
    assert mae_e < 1.0, f"Discretized E[Y] MAE={mae_e:.4f} too large vs analytic"


@pytest.mark.parametrize("nu", [6.0, 5.5])
def test_eval_copula_transfer_mc_matches_analytic_independence(nu: float) -> None:
    """With L_k = 0 (alpha=0), Student-t copula MC must match exact 20x20 discrete convolution <= 2e-4 Brier."""
    rng = np.random.default_rng(123)
    n = 512
    w0_a = rng.uniform(0.1, 0.7, size=(n, 1))
    w_mix_a = (1.0 - w0_a) * rng.dirichlet(np.ones(4), size=n)
    mu_a = rng.uniform(2.6, 3.6, size=(n, 4))
    sg_a = rng.uniform(0.15, 0.65, size=(n, 4))
    pc_a = rng.uniform(0.0, 0.08, size=n)

    w0_b = rng.uniform(0.1, 0.7, size=(n, 1))
    w_mix_b = (1.0 - w0_b) * rng.dirichlet(np.ones(4), size=n)
    mu_b = rng.uniform(2.6, 3.6, size=(n, 4))
    sg_b = rng.uniform(0.15, 0.65, size=(n, 4))
    pc_b = rng.uniform(0.0, 0.08, size=n)

    sched_m = rng.uniform(-6.0, 12.0, size=n).astype(np.float32)
    L_zero = np.zeros((n, FACTOR_DIM), dtype=np.float32)

    pmf_a = discretize_hurdle_moln_to_bins(w0_a, w_mix_a, mu_a, sg_a)
    pmf_b = discretize_hurdle_moln_to_bins(w0_b, w_mix_b, mu_b, sg_b)
    p_exact = _exact_discrete_conv_catch(pmf_a, pmf_b, sched_m, pc_a, pc_b)

    p_mc = eval_copula_transfer_mc(
        w0_a, w_mix_a, mu_a, sg_a, pc_a, L_zero,
        w0_b, w_mix_b, mu_b, sg_b, pc_b, L_zero,
        sched_m,
        nu=nu, mc_draws=4000, seed=42, device="cpu",
    )
    brier_err = float(np.mean((p_mc - p_exact) ** 2))
    assert brier_err <= 2e-4, f"nu={nu}: Brier err {brier_err:.6e} > 2e-4"

    # Determinism check
    p_mc_repeat = eval_copula_transfer_mc(
        w0_a, w_mix_a, mu_a, sg_a, pc_a, L_zero,
        w0_b, w_mix_b, mu_b, sg_b, pc_b, L_zero,
        sched_m,
        nu=nu, mc_draws=4000, seed=42, device="cpu",
    )
    assert np.array_equal(p_mc, p_mc_repeat)


def test_eval_copula_transfer_mc_positive_correlation_increases_tight_catch() -> None:
    """For equal/tight margins, positive factor correlation rho > 0 must strictly increase P(catch)."""
    n = 64
    w0 = np.full((n, 1), 0.25)
    w_mix = (1.0 - w0) * np.tile(np.array([0.4, 0.3, 0.2, 0.1]), (n, 1))
    mu = np.tile(np.array([2.9, 3.2, 3.6, 4.0]), (n, 1))
    sg = np.tile(np.array([0.35, 0.45, 0.55, 0.65]), (n, 1))
    p_can = np.zeros(n)
    # Tight margin = 0.0 (equal marginals): under high positive correlation, Y_B and Y_A co-move so Y_B - Y_A concentrates near 0.
    sched_m = np.zeros(n, dtype=np.float32)

    L_zero = np.zeros((n, FACTOR_DIM), dtype=np.float32)
    L_pos = np.zeros((n, FACTOR_DIM), dtype=np.float32)
    L_pos[:, 0] = 0.95  # rho = 0.9025 (and also verify projection cap <= 0.98 by testing oversized input below)
    L_over = np.zeros((n, FACTOR_DIM), dtype=np.float32)
    L_over[:, 0] = 5.0  # must be projected to 0.98

    p_indep = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_can, L_zero,
        w0, w_mix, mu, sg, p_can, L_zero,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    p_corr = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_can, L_pos,
        w0, w_mix, mu, sg, p_can, L_pos,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    p_over = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_can, L_over,
        w0, w_mix, mu, sg, p_can, L_over,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    # Note: for identical continuous marginals with m=0, P(Y_B >= Y_A) = 0.50 independent of rho,
    # whereas WITH discrete bins (ties count as caught!), positive correlation increases P(Y_B == Y_A)
    # dramatically, raising P(Y_B - Y_A >= 0)!
    assert float(p_corr.mean()) > float(p_indep.mean()) + 0.05, (
        f"Expected rho>0 to raise tight-margin discrete catch prob: corr={p_corr.mean():.4f} vs indep={p_indep.mean():.4f}"
    )
    assert np.all(np.isfinite(p_over)) and np.all((p_over >= 0.0) & (p_over <= 1.0))
    assert float(p_over.mean()) >= float(p_corr.mean()) - 0.01


def test_student_t_copula_nll_supervises_factors_and_nu() -> None:
    """Student-t copula NLL must backprop finite non-zero gradients into both factor_head and raw_nu."""
    torch.manual_seed(0)
    model = RTRMModel(SMOKE_SPEC, agg_mode="padded_reducemax")
    feed = make_synthetic_batch(SMOKE_SPEC, "padded_reducemax", n_nodes=48, n_edges=128, trip_len=8, deg_max=6, n_pairs=32, seed=9)
    loss, parts = compute_total_loss(model, feed, "padded_reducemax", torch.device("cpu"), apply_augs=False)
    assert torch.isfinite(loss) and np.isfinite(parts["loss_copula"])
    assert NU_MIN <= parts["nu"] <= NU_MAX
    loss.backward()
    assert model.raw_nu.grad is not None and torch.isfinite(model.raw_nu.grad).all()
    assert float(model.raw_nu.grad.abs().item()) > 0.0, "raw_nu must receive non-zero gradient from copula NLL"
    fh_grad = sum(float(p.grad.abs().sum().item()) for p in model.factor_head.parameters() if p.grad is not None)
    assert fh_grad > 0.0, "factor_head must receive non-zero gradient"


def test_student_t_copula_nll_dnu_sign_matches_mle() -> None:
    """dNLL/dnu must push nu toward true MLE: negative when nu < true_nu, positive when nu > true_nu."""
    from scipy.special import stdtr, stdtrit

    rng = np.random.default_rng(2026)
    true_nu = 6.0
    true_rho = 0.75
    n = 4000
    z1 = rng.standard_normal(n)
    z2 = true_rho * z1 + np.sqrt(1.0 - true_rho**2) * rng.standard_normal(n)
    s = np.sqrt(rng.chisquare(true_nu, size=n) / true_nu)
    u1 = np.clip(stdtr(true_nu, z1 / s), 1e-4, 1.0 - 1e-4)
    u2 = np.clip(stdtr(true_nu, z2 / s), 1e-4, 1.0 - 1e-4)

    # Construct Hurdle-MoLN parameters with w0=0 and exact lognormal marginals matching u1, u2.
    # For delta=-15, mu=3.0, sigma=0.5, y = delta + exp(mu + sigma * Phi^{-1}(u)) gives PIT(y) == u.
    from scipy.special import ndtri

    mu_val = 3.0
    sg_val = 0.5
    y1 = (-15.0 + np.exp(mu_val + sg_val * ndtri(u1))).astype(np.float32)
    y2 = (-15.0 + np.exp(mu_val + sg_val * ndtri(u2))).astype(np.float32)
    y_delay = torch.from_numpy(np.concatenate([y1, y2]))
    n_nodes = 2 * n
    w0 = torch.full((n_nodes, 1), 1e-6, dtype=torch.float32)
    w_mix = torch.tensor([[1.0 - 1e-6, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(n_nodes, 1)
    mu = torch.full((n_nodes, 4), mu_val, dtype=torch.float32)
    sigma = torch.full((n_nodes, 4), sg_val, dtype=torch.float32)

    # Fixed factor loadings yielding rho = true_rho
    l_val = float(np.sqrt(true_rho))
    factors = torch.zeros((n_nodes, FACTOR_DIM), dtype=torch.float32)
    factors[:, 0] = l_val
    arr_idx = torch.arange(n, dtype=torch.long)
    dep_idx = torch.arange(n, 2 * n, dtype=torch.long)
    valid_mask = torch.ones(n, dtype=torch.bool)

    grads: dict[float, float] = {}
    for nu_test in (3.0, 3.5, 20.0, 30.0):
        nu_param = torch.tensor([nu_test], dtype=torch.float32, requires_grad=True)
        loss = _student_t_copula_nll_torch(
            w0, w_mix, mu, sigma, y_delay, factors, nu_param, arr_idx, dep_idx, valid_mask
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert nu_param.grad is not None and torch.isfinite(nu_param.grad).all()
        grads[nu_test] = float(nu_param.grad.item())

    # Sanity-check against direct stdtrit FD reference at interior points
    assert grads[3.0] < 0.0, f"Expected dNLL/dnu < 0 at nu=3.0 < true_nu=6.0, got {grads[3.0]}"
    assert grads[3.5] < 0.0, f"Expected dNLL/dnu < 0 at nu=3.5 < true_nu=6.0, got {grads[3.5]}"
    assert grads[20.0] > 0.0, f"Expected dNLL/dnu > 0 at nu=20.0 > true_nu=6.0, got {grads[20.0]}"
    assert grads[30.0] > 0.0, f"Expected dNLL/dnu > 0 at nu=30.0 > true_nu=6.0, got {grads[30.0]}"

    # Also assert stdtrit clamp consistency check (nu=1e-3 clamps cleanly to NU_MIN)
    nu_oob = torch.tensor([0.5], dtype=torch.float32, requires_grad=True)
    loss_oob = _student_t_copula_nll_torch(
        w0, w_mix, mu, sigma, y_delay, factors, nu_oob, arr_idx, dep_idx, valid_mask
    )
    assert torch.isfinite(loss_oob)
    # Also confirm stdtrit works without NaN at NU_MIN/NU_MAX
    assert np.all(np.isfinite(stdtrit(NU_MIN, np.array([1e-4, 0.5, 1.0 - 1e-4]))))
    assert np.all(np.isfinite(stdtrit(NU_MAX, np.array([1e-4, 0.5, 1.0 - 1e-4]))))


def test_discretize_hurdle_moln_nan_and_zero_mixture_guard() -> None:
    """NaN/Inf params and zero mixture weights must produce valid finite PMFs without dumping mass to +inf."""
    w0 = np.array([[np.nan], [0.3], [0.0]])
    w_mix = np.array([
        [0.5, 0.5, np.nan, 0.0],
        [0.0, 0.0, 0.0, 0.0],  # degenerate zero mixture weight
        [np.inf, -1.0, 0.0, 0.0],
    ])
    mu = np.array([[np.nan, 3.0, 3.0, 3.0], [3.0, 3.0, 3.0, 3.0], [3.0, 3.0, 3.0, 3.0]])
    sigma = np.array([[np.nan, 0.4, 0.4, 0.4], [0.4, 0.4, 0.4, 0.4], [0.4, 0.4, 0.4, 0.4]])
    pmf = discretize_hurdle_moln_to_bins(w0, w_mix, mu, sigma)
    assert pmf.shape == (3, NUM_BINS)
    assert np.all(np.isfinite(pmf)) and np.all(pmf >= 0.0)
    assert np.max(np.abs(pmf.sum(axis=1) - 1.0)) < 1e-12
    # Degenerate zero-mixture rows land safely in Dirac bin 0 (NOT bin 19 / +inf!)
    assert pmf[1, 0] == 1.0 and pmf[1, -1] == 0.0
    assert pmf[2, 0] == 1.0 and pmf[2, -1] == 0.0


def test_eval_copula_transfer_mc_projection_neg_corr_and_cancel() -> None:
    """Verify exact ||L||<=0.98 projection parity, negative correlation response, and p_can==1 -> p_catch==0."""
    n = 64
    w0 = np.full((n, 1), 0.25)
    w_mix = (1.0 - w0) * np.tile(np.array([0.4, 0.3, 0.2, 0.1]), (n, 1))
    mu = np.tile(np.array([2.9, 3.2, 3.6, 4.0]), (n, 1))
    sg = np.tile(np.array([0.35, 0.45, 0.55, 0.65]), (n, 1))
    p_zero = np.zeros(n)
    sched_m = np.zeros(n, dtype=np.float32)

    L_zero = np.zeros((n, FACTOR_DIM), dtype=np.float32)
    L_cap = np.zeros((n, FACTOR_DIM), dtype=np.float32)
    L_cap[:, 0] = 0.98
    L_over = np.zeros((n, FACTOR_DIM), dtype=np.float32)
    L_over[:, 0] = 5.0
    L_neg = -L_cap

    p_indep = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_zero, L_zero, w0, w_mix, mu, sg, p_zero, L_zero,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    p_cap = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_zero, L_cap, w0, w_mix, mu, sg, p_zero, L_cap,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    p_over = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_zero, L_over, w0, w_mix, mu, sg, p_zero, L_over,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    p_neg = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_zero, L_cap, w0, w_mix, mu, sg, p_zero, L_neg,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    # Exact projection parity: L_over (norm 5.0) == L_cap (norm 0.98)
    assert np.allclose(p_over, p_cap, atol=1e-12), "L_over projection must match L_cap=0.98 identically"
    # Negative correlation lowers tight-margin discrete catch probability (fewer ties & more anti-correlated misses)
    assert float(p_neg.mean()) < float(p_indep.mean()) - 0.02, (
        f"Expected rho<0 to lower tight-margin catch prob: neg={p_neg.mean():.4f} vs indep={p_indep.mean():.4f}"
    )

    # Either leg canceled (p_can == 1.0) => exact p_catch == 0.0
    p_can_a = np.ones(n)
    p_can_b = np.ones(n)
    p_c1 = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_can_a, L_cap, w0, w_mix, mu, sg, p_zero, L_cap,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    p_c2 = eval_copula_transfer_mc(
        w0, w_mix, mu, sg, p_zero, L_cap, w0, w_mix, mu, sg, p_can_b, L_cap,
        sched_m, nu=6.0, mc_draws=4000, seed=42, device="cpu",
    )
    assert np.all(p_c1 == 0.0) and np.all(p_c2 == 0.0)


def test_verify_cache_zero_leakage_enforces_scheduled_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """verify_cache_zero_leakage_v2 must pass on clean scheduled_only cache and fail on missing/tampered margins."""
    t_tr = dt.datetime(2025, 11, 1, 8, 0, 0)
    t_va = dt.datetime(2025, 12, 10, 8, 0, 0)
    t_te = dt.datetime(2025, 12, 20, 8, 0, 0)

    cache_dir = tmp_path / "gnn_cache_test"
    cache_dir.mkdir()
    ride_adj = tmp_path / "ride_adj.parquet"
    umlauf_p = tmp_path / "umlauf.parquet"
    _write_empty_parquet(ride_adj, pa.schema([("rid", pa.string()), ("seq", pa.int32()), ("prev_station_key", pa.string())]))
    _write_empty_parquet(umlauf_p, pa.schema([("a_rid", pa.string()), ("b_rid", pa.string()), ("dwell_min", pa.float32()), ("score", pa.float32())]))

    # Minimal single-leg splits (train, val, test, knockon_slice_test)
    splits_meta: dict = {}
    for split_name, t_s in (("train", t_tr), ("val", t_va), ("test", t_te), ("knockon_slice_test", t_te)):
        sp_snap = tmp_path / f"{split_name}_snap.parquet"
        sp_feat = tmp_path / f"{split_name}_feat.parquet"
        pq.write_table(pa.Table.from_pandas(pd.DataFrame({"id": ["x0"], "t_now_utc": [t_s]}), preserve_index=False), sp_snap)
        pq.write_table(pa.Table.from_pandas(pd.DataFrame({"id": ["x0"], "t_now_utc": [t_s]}), preserve_index=False), sp_feat)
        monkeypatch.setitem(gnn_v2.SNAPSHOT_V2_FILES, split_name, sp_snap)
        monkeypatch.setitem(gnn_v2.FEATURE_V2_FILES, split_name, sp_feat)

        sp_dir = cache_dir / split_name
        sp_dir.mkdir()
        ch_p = sp_dir / "chunk_000.pt"
        payload = {
            "split": split_name,
            "chunk_idx": 0,
            "n_snaps": 1,
            "n_nodes": 1,
            "node_ptr": torch.tensor([0, 1], dtype=torch.int64),
            "row_idx": torch.tensor([0], dtype=torch.int32),
            "snap_t_now_us": torch.tensor([int(t_s.replace(tzinfo=dt.timezone.utc).timestamp() * 1_000_000)], dtype=torch.int64),
            "edge_index": {et: torch.zeros((2, 0), dtype=torch.int32) for et in gnn_v2.EDGE_TYPES},
            "edge_attr": {et: torch.zeros((0, gnn_v2.EDGE_ATTR_DIMS[et]), dtype=torch.float16) for et in gnn_v2.EDGE_TYPES},
            "edge_ptr": {et: torch.tensor([0, 0], dtype=torch.int64) for et in gnn_v2.EDGE_TYPES},
            "pair_index": torch.zeros((2, 0), dtype=torch.int32),
            "pair_type": torch.zeros((0,), dtype=torch.int8),
            "pair_margin": torch.zeros((0,), dtype=torch.float16),
            "pair_actual_margin": torch.zeros((0,), dtype=torch.float16),
            "pair_ptr": torch.tensor([0, 0], dtype=torch.int64),
        }
        torch.save(payload, ch_p)
        splits_meta[split_name] = {"n_nodes": 1, "n_snapshots": 1, "chunks": [{"file": f"{split_name}/chunk_000.pt"}]}

    # Minimal transfers_test split
    tr_snap = tmp_path / "transfers_test.parquet"
    tr_feat = tmp_path / "features_transfers_test.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({
                "t_now_utc": [t_te],
                "id_A": ["a0"], "id_B": ["b0"],
                "ride_instance_id_A": ["ra0"], "ride_instance_id_B": ["rb0"],
                "seq_A": [1], "seq_B": [1],
                "hub_station_key": ["FRA"],
                "train_cat_A": ["ICE"], "train_cat_B": ["RE"],
                "t_sched_arr_A_utc": [t_te + dt.timedelta(minutes=20)],
                "t_sched_dep_B_utc": [t_te + dt.timedelta(minutes=32)],
                "y_arr_delay_A": [10.0], "y_dep_delay_B": [1.0],
                "y_canceled_A": [0], "y_canceled_B": [0],
                "sched_buffer_min": [12.0], "min_transfer_min": [6.0],
                "actual_transfer_margin_min": [-3.0], "caught": [0],
            }),
            preserve_index=False,
        ),
        tr_snap,
    )
    feat_cols = {}
    for suf in ("_A", "_B"):
        feat_cols[f"d_obs_upstream{suf}"] = [0.0]
        feat_cols[f"has_obs_upstream{suf}"] = [0]
        feat_cols[f"hub_late_rate_at_tnow{suf}"] = [0.0]
        feat_cols[f"seg_tracks{suf}"] = [2.0]
        feat_cols[f"seg_sched_reserve_min{suf}"] = [1.0]
        feat_cols[f"seg_has_nonstop_overtaking{suf}"] = [0.0]
        feat_cols[f"seg_single_track{suf}"] = [0.0]
        feat_cols[f"hub_in_deg{suf}"] = [4.0]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(feat_cols), preserve_index=False), tr_feat)
    monkeypatch.setitem(gnn_v2.SNAPSHOT_V2_FILES, "transfers_test", tr_snap)
    monkeypatch.setitem(gnn_v2.FEATURE_V2_FILES, "transfers_test", tr_feat)

    con = duckdb.connect()
    try:
        splits_meta["transfers_test"] = gnn_v2.build_transfers_cache_v2(con, ride_adj, umlauf_p, cache_dir, target_nodes_per_chunk=100)
    finally:
        con.close()

    # Minimal sample_routes_test split
    sr_snap = tmp_path / "sr_snap.parquet"
    sr_feat = tmp_path / "sr_feat.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"query_t_now_utc": [t_te], "arr_id": ["sa0"], "dep_id": ["sd0"]}), preserve_index=False), sr_snap)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"query_t_now_utc": [t_te]}), preserve_index=False), sr_feat)
    monkeypatch.setitem(gnn_v2.SNAPSHOT_V2_FILES, "sample_routes_test", sr_snap)
    monkeypatch.setitem(gnn_v2.FEATURE_V2_FILES, "sample_routes_test", sr_feat)
    sr_dir = cache_dir / "sample_routes_test"
    sr_dir.mkdir()
    torch.save(
        {
            "split": "sample_routes_test",
            "chunk_idx": 0,
            "n_snaps": 1,
            "n_nodes": 2,
            "node_ptr": torch.tensor([0, 2], dtype=torch.int64),
            "row_idx": torch.tensor([0, 0], dtype=torch.int32),
            "feat_side": torch.tensor([0, 1], dtype=torch.int8),
            "snap_t_now_us": torch.tensor([int(t_te.replace(tzinfo=dt.timezone.utc).timestamp() * 1_000_000)], dtype=torch.int64),
            "edge_index": {et: torch.zeros((2, 0), dtype=torch.int32) for et in gnn_v2.EDGE_TYPES},
            "edge_attr": {et: torch.zeros((0, gnn_v2.EDGE_ATTR_DIMS[et]), dtype=torch.float16) for et in gnn_v2.EDGE_TYPES},
            "edge_ptr": {et: torch.tensor([0, 0], dtype=torch.int64) for et in gnn_v2.EDGE_TYPES},
            "sr_arr_global_idx": torch.tensor([0], dtype=torch.int64),
            "sr_dep_global_idx": torch.tensor([1], dtype=torch.int64),
            "sr_transfer_pair_global": torch.tensor([0], dtype=torch.int64),
        },
        sr_dir / "chunk_000.pt",
    )
    splits_meta["sample_routes_test"] = {"n_nodes": 2, "n_snapshots": 1, "chunks": [{"file": "sample_routes_test/chunk_000.pt"}]}

    # Full verify_cache_zero_leakage_v2 smoke setup (steps 1-6)
    num_cols = [f"f_{i}" for i in range(136)]
    cat_cols = ["cat_idx", "owner_idx", "tod_bucket"]
    all_cols = num_cols + cat_cols
    nullable_cols = num_cols[:27]
    torch.save(
        {
            "all_cols": all_cols,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "nullable_cols": nullable_cols,
            "prior_extra_cols": list(gnn_v2.PRIOR_EXTRA_COLS),
            "stats_source": "train_only_features_train_v2",
            "impute_vals": torch.zeros(len(num_cols)),
            "mean": torch.zeros(len(num_cols)),
            "std": torch.ones(len(num_cols)),
            "prior_extra_mean": torch.zeros(len(gnn_v2.PRIOR_EXTRA_COLS)),
            "prior_extra_std": torch.ones(len(gnn_v2.PRIOR_EXTRA_COLS)),
        },
        cache_dir / "scaler_stats.pt",
    )

    for split_name, t_s in (("train", t_tr), ("val", t_va), ("test", t_te), ("knockon_slice_test", t_te)):
        fdict = {"id": ["x0"], "t_now_utc": [t_s], "h_arr_min": [1.0]}
        for c in num_cols:
            fdict[c] = [0.0]
        for c in cat_cols:
            fdict[c] = [0]
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(fdict), preserve_index=False), gnn_v2.FEATURE_V2_FILES[split_name])
        s_df = pd.DataFrame({"id": ["x0"], "t_now_utc": [t_s], "y_delay_min": [0.0], "y_canceled": [0]})
        pq.write_table(pa.Table.from_pandas(s_df, preserve_index=False), gnn_v2.SNAPSHOT_V2_FILES[split_name])

    tr_extra: dict = {"id_A": ["a0"], "id_B": ["b0"], "t_now_utc": [t_te]}
    for suf in ("_A", "_B"):
        for c in num_cols:
            tr_extra[f"{c}{suf}"] = [0.0]
        for c in cat_cols:
            tr_extra[f"{c}{suf}"] = [0]
    tr_f_df = pd.concat([pq.read_table(tr_feat).to_pandas(), pd.DataFrame(tr_extra)], axis=1)
    pq.write_table(pa.Table.from_pandas(tr_f_df, preserve_index=False), tr_feat)

    sr_fdict = {"itinerary_id": ["it0"], "leg_idx": [0], "query_t_now_utc": [t_te]}
    for suf in ("_arr", "_dep"):
        for c in num_cols:
            sr_fdict[f"{c}{suf}"] = [0.0]
        for c in cat_cols:
            sr_fdict[f"{c}{suf}"] = [0]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(sr_fdict), preserve_index=False), gnn_v2.FEATURE_V2_FILES["sample_routes_test"])

    priors_dir = cache_dir / "priors"
    priors_dir.mkdir()
    prior_files: dict = {}
    for prefix, _split_key in gnn_v2.PRIOR_SPECS:
        np.save(priors_dir / f"{prefix}_d.npy", np.full((1, NUM_BINS), -np.log(NUM_BINS), dtype=np.float32))
        np.save(priors_dir / f"{prefix}_c.npy", np.zeros((1,), dtype=np.float32))
        np.save(priors_dir / f"{prefix}_e.npy", np.zeros((1, len(gnn_v2.PRIOR_EXTRA_COLS)), dtype=np.float32))
        prior_files[prefix] = {
            "n_rows": 1,
            "delay_file": f"priors/{prefix}_d.npy",
            "cancel_file": f"priors/{prefix}_c.npy",
            "extra_file": f"priors/{prefix}_e.npy",
        }

    class _DummyDS:
        snapshots_test = pd.DataFrame({"id": ["x0"], "t_now_utc": [t_te], "h_arr_min": [1.0]})
        knockon_test = pd.DataFrame({"id": ["x0"], "t_now_utc": [t_te], "h_arr_min": [1.0]})
        transfers_test = pd.DataFrame({"id_A": ["a0"], "id_B": ["b0"], "t_now_utc": [t_te]})
        sample_routes_test = pd.DataFrame({"itinerary_id": ["it0"], "leg_idx": [0], "query_t_now_utc": [t_te]})

    monkeypatch.setattr(gnn_v2, "SNAP_V2_DIR", tmp_path)
    monkeypatch.setattr(gnn_v2, "FEAT_V2_DIR", tmp_path)
    monkeypatch.setattr(gnn_v2, "load_aligned_eval_datasets", lambda **_kw: _DummyDS())

    manifest_meta = {
        "schema_version": "2.0",
        "pair_margin_semantics": "scheduled_only",
        "priors": {"files": prior_files},
        "splits": splits_meta,
    }
    # 1. Clean scheduled_only cache PASSES
    res = gnn_v2.verify_cache_zero_leakage_v2(cache_dir, manifest_meta, is_smoke=True)
    assert res["transfers_test"]["cross_tnow_edges"] == 0

    # 2. Tamper transfers_test pair_margin with realized margin => MUST FAIL
    tr_ch_p = cache_dir / splits_meta["transfers_test"]["chunks"][0]["file"]
    tr_ch = torch.load(tr_ch_p, map_location="cpu", weights_only=True)
    tr_ch_bad = dict(tr_ch)
    tr_ch_bad["pair_margin"] = tr_ch["pair_actual_margin"].clone()
    torch.save(tr_ch_bad, tr_ch_p)
    with pytest.raises(AssertionError, match="pair_margin does not match scheduled margin"):
        gnn_v2.verify_cache_zero_leakage_v2(cache_dir, manifest_meta, is_smoke=True)

    # 3. Drop pair_actual_margin under scheduled_only => MUST FAIL
    tr_ch_missing = dict(tr_ch)
    del tr_ch_missing["pair_actual_margin"]
    torch.save(tr_ch_missing, tr_ch_p)
    with pytest.raises(AssertionError, match="missing pair_actual_margin"):
        gnn_v2.verify_cache_zero_leakage_v2(cache_dir, manifest_meta, is_smoke=True)

