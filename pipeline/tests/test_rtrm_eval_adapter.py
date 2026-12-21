"""Unit tests for the opt-in `.rtrm` evaluation adapter and `eval_live_vault_ab.py` hook."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.eval_live_vault_ab import _resolve_requested_gens
from pipeline.models.common import BIN_EDGES, NUM_BINS
from pipeline.rtrm_eval_adapter import (
    EDGE_ATTR_DIM,
    FACTOR_DIM,
    HURDLE_DELTA,
    HURDLE_SIGMA_MIN,
    HURDLE_T_MAX,
    CancelLgbmOverride,
    RtrmModelEngine,
    RtrmSpec,
    align_features_to_onnx,
    count_dropped_cross_chunk_edges,
    discretize_hurdle_moln_to_pmf20,
    load_rtrm_spec_manifest,
    make_chunk_feed,
    parse_rtrm_gen_entry,
    resolve_ort_python,
    run_chunked_ort_inference,
    student_nu_to_even_int,
)

# Resolve shared data artifacts across sibling worktrees without hardcoding host paths
def _find_ort_python_for_test() -> str | None:
    try:
        return resolve_ort_python(None)
    except RuntimeError:
        cand = ROOT.parent / "resilient-transit-router" / ".tmp" / "onnx_venv" / "bin" / "python"
        return str(cand) if cand.exists() else None


def _find_cond_l3_onnx() -> Path | None:
    cands = [
        ROOT / "data" / "processed" / "phase2a_out" / "cond_l3_scatter_max.onnx",
        ROOT.parent / "resilient-transit-router" / "data" / "processed" / "phase2a_out" / "cond_l3_scatter_max.onnx",
    ]
    for c in cands:
        if c.exists():
            return c
    return None


def _find_scaler_v2() -> Path | None:
    cands = [
        ROOT / "data" / "processed" / "gnn_cache_v2" / "scaler_stats.pt",
        ROOT.parent / "resilient-transit-router" / "data" / "processed" / "gnn_cache_v2" / "scaler_stats.pt",
    ]
    for c in cands:
        if c.exists():
            return c
    return None


def _make_synthetic_rtrm_feed(
    n_nodes: int = 96,
    n_num: int = 136,
    n_mask: int = 27,
    trip_len: int = 8,
    edges_per_block: int = 16,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Build a synthetic COO feed matching `cond_l3_scatter_max.onnx` inputs."""
    rng = np.random.default_rng(seed)
    assert n_nodes % trip_len == 0
    n_blocks = n_nodes // trip_len
    trip_node_idx = np.arange(n_nodes, dtype=np.int64).reshape(n_blocks, trip_len)
    trip_valid = np.ones((n_blocks, trip_len), dtype=np.float32)

    srcs, dsts, types, attrs = [], [], [], []
    for b in range(n_blocks):
        base = b * trip_len
        for k in range(trip_len - 1):
            u, v = base + k, base + k + 1
            srcs.extend((u, v))
            dsts.extend((v, u))
            types.extend((0, 0))
            attrs.append(np.array([5.0, 1.0, 2.0, 1.0, 0.0, 0.0], dtype=np.float32))
            attrs.append(np.array([-5.0, 1.0, 2.0, -1.0, 0.0, 0.0], dtype=np.float32))
        for _ in range(edges_per_block):
            u = int(rng.integers(base, base + trip_len))
            v = int(rng.integers(base, base + trip_len))
            srcs.append(u)
            dsts.append(v)
            types.append(int(rng.integers(1, 4)))
            attrs.append(rng.standard_normal(EDGE_ATTR_DIM, dtype=np.float32))

    return {
        "x_num": rng.standard_normal((n_nodes, n_num), dtype=np.float32),
        "x_mask": (rng.random((n_nodes, n_mask)) > 0.1).astype(np.float32),
        "x_cat": np.stack(
            [
                rng.integers(0, 6, size=n_nodes, dtype=np.int64),
                rng.integers(0, 64, size=n_nodes, dtype=np.int64),
                rng.integers(0, 5, size=n_nodes, dtype=np.int64),
            ],
            axis=1,
        ),
        "trip_node_idx": trip_node_idx,
        "trip_valid": trip_valid,
        "edge_src": np.asarray(srcs, dtype=np.int64),
        "edge_dst": np.asarray(dsts, dtype=np.int64),
        "edge_type": np.asarray(types, dtype=np.int64),
        "edge_attr": np.stack(attrs, axis=0).astype(np.float32),
        "feed_id": np.zeros(n_nodes, dtype=np.int64),
        "floor_bias_indicator": np.zeros(n_nodes, dtype=np.float32),
    }


def test_discretize_hurdle_moln_properties_and_dirac_mass() -> None:
    rng = np.random.default_rng(7)
    n = 64
    w0 = rng.uniform(0.0, 0.9, size=(n, 1)).astype(np.float32)
    raw = rng.uniform(0.1, 1.0, size=(n, 4)).astype(np.float32)
    w_mix = (1.0 - w0) * (raw / raw.sum(axis=1, keepdims=True))
    mu = rng.uniform(-1.0, 4.5, size=(n, 4)).astype(np.float32)
    sigma = rng.uniform(HURDLE_SIGMA_MIN, 1.2, size=(n, 4)).astype(np.float32)

    pmf = discretize_hurdle_moln_to_pmf20(w0, w_mix, mu, sigma)
    assert pmf.shape == (n, NUM_BINS)
    assert np.all(np.isfinite(pmf))
    assert np.all(pmf >= 0.0)
    np.testing.assert_allclose(pmf.sum(axis=1), 1.0, atol=1e-12)
    # Exact Dirac spike at 0.0 lies strictly inside bin 0 (-inf, 0.5]
    assert np.all(pmf[:, 0] + 1e-12 >= w0[:, 0])

    # Cross-check edge 15.5 (BIN_EDGES[9]=15.5 -> GT15_BIN_CUTOFF=9, sum(pmf[:, 9:]) == P(Y > 15.5))
    from scipy.special import ndtr

    y_t = 15.5 - HURDLE_DELTA
    cdf_155 = w0[:, 0] + np.sum(
        w_mix * ndtr((math.log(y_t) - mu) / sigma), axis=1
    )
    np.testing.assert_allclose(pmf[:, 9:].sum(axis=1), 1.0 - cdf_155, atol=1e-6)


def test_discretize_hurdle_moln_edge_cases() -> None:
    # Empty batch
    empty = discretize_hurdle_moln_to_pmf20(
        np.zeros((0, 1)), np.zeros((0, 4)), np.zeros((0, 4)), np.ones((0, 4))
    )
    assert empty.shape == (0, NUM_BINS)

    # Pure Dirac spike at 0.0 -> 100% mass in bin 0
    pmf_dirac = discretize_hurdle_moln_to_pmf20(
        np.array([[1.0]]),
        np.zeros((1, 4)),
        np.zeros((1, 4)),
        np.full((1, 4), 0.2),
    )
    assert pmf_dirac[0, 0] == pytest.approx(1.0)
    assert np.sum(pmf_dirac[0, 1:]) == pytest.approx(0.0)

    # Extreme right tail -> lands in final bin 19 (180.5, +inf)
    pmf_tail = discretize_hurdle_moln_to_pmf20(
        np.array([[0.0]]),
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.array([[6.8, 0.0, 0.0, 0.0]]),
        np.array([[0.1, 0.1, 0.1, 0.1]]),
    )
    assert pmf_tail[0, -1] > 0.999

    # NaN / Inf resilience
    pmf_nan = discretize_hurdle_moln_to_pmf20(
        np.array([[np.nan]]),
        np.array([[np.nan, np.inf, 0.0, 0.0]]),
        np.array([[np.nan, 0.0, 0.0, 0.0]]),
        np.array([[0.0, -1.0, np.inf, np.nan]]),
    )
    assert np.all(np.isfinite(pmf_nan))
    assert pmf_nan.sum() == pytest.approx(1.0)


def test_align_features_strict_vs_manifest_and_pad_slice() -> None:
    x_num = np.arange(20, dtype=np.float32).reshape(4, 5)
    x_mask = np.ones((4, 3), dtype=np.float32)

    # Strict failure when width differs without manifest list or explicit opt-in
    with pytest.raises(ValueError, match="x_num feature-count mismatch"):
        align_features_to_onnx(x_num, x_mask, expected_n_num=6, expected_n_mask=3)
    with pytest.raises(ValueError, match="x_mask feature-count mismatch"):
        align_features_to_onnx(x_num, x_mask, expected_n_num=5, expected_n_mask=2)

    # Name-based manifest alignment
    xn_al, xm_al = align_features_to_onnx(
        x_num,
        x_mask,
        expected_n_num=4,
        expected_n_mask=3,
        num_cols=["a", "b", "c", "d", "e"],
        mask_cols=["m1", "m2", "m3"],
        manifest_num_cols=["e", "missing_col", "b", "a"],
        manifest_mask_cols=["m3", "m1", "m2"],
    )
    assert xn_al.shape == (4, 4)
    np.testing.assert_array_equal(xn_al[:, 0], x_num[:, 4])
    np.testing.assert_array_equal(xn_al[:, 1], 0.0)
    np.testing.assert_array_equal(xn_al[:, 2], x_num[:, 1])
    np.testing.assert_array_equal(xn_al[:, 3], x_num[:, 0])
    assert xm_al.shape == (4, 3)

    # Manifest column list wrong length vs ONNX fails loudly
    with pytest.raises(ValueError, match="manifest column list length"):
        align_features_to_onnx(
            x_num,
            x_mask,
            expected_n_num=4,
            expected_n_mask=3,
            num_cols=["a", "b", "c", "d", "e"],
            manifest_num_cols=["a", "b"],
        )

    # Explicit pad/slice opt-in
    xn_pad, xm_sl = align_features_to_onnx(
        x_num,
        x_mask,
        expected_n_num=7,
        expected_n_mask=2,
        allow_pad_slice=True,
    )
    assert xn_pad.shape == (4, 7)
    np.testing.assert_array_equal(xn_pad[:, :5], x_num)
    np.testing.assert_array_equal(xn_pad[:, 5:], 0.0)
    assert xm_sl.shape == (4, 2)


def test_chunked_ort_inference_real_cond_l3_onnx() -> None:
    onnx_path = _find_cond_l3_onnx()
    if onnx_path is None:
        pytest.skip("cond_l3_scatter_max.onnx not available locally")
    ort_py = _find_ort_python_for_test()
    if ort_py is None:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            pytest.skip("onnxruntime venv not available locally")

    feed = _make_synthetic_rtrm_feed(n_nodes=96, trip_len=8, seed=123)

    out_full = run_chunked_ort_inference(
        onnx_path, feed, n_threads=2, chunk_size=1024, agg_mode="scatter_max", ort_python=ort_py
    )
    out_chunked = run_chunked_ort_inference(
        onnx_path, feed, n_threads=2, chunk_size=32, agg_mode="scatter_max", ort_python=ort_py
    )
    out_chunked_2 = run_chunked_ort_inference(
        onnx_path, feed, n_threads=2, chunk_size=32, agg_mode="scatter_max", ort_python=ort_py
    )

    assert out_full["w0"].shape == (96, 1)
    assert out_full["w_mix"].shape == (96, 4)
    assert out_full["mu"].shape == (96, 4)
    assert out_full["sigma"].shape == (96, 4)
    assert out_full["p_cancel"].shape == (96, 1)
    assert out_full["factors"].shape == (96, FACTOR_DIM)
    assert out_full["student_nu"].shape == (1,)

    for k in ("w0", "w_mix", "mu", "sigma", "p_cancel", "factors", "student_nu"):
        assert out_chunked[k].shape == out_full[k].shape
        assert np.all(np.isfinite(out_chunked[k]))
        # Exact determinism across repeated chunked runs
        np.testing.assert_array_equal(out_chunked[k], out_chunked_2[k])
        # Exact parity vs unchunked when trips/edges stay inside 32-node chunks
        np.testing.assert_allclose(out_chunked[k], out_full[k], atol=1e-5, rtol=1e-5)

    # Discretized PMF from real ONNX outputs is valid
    pmf = discretize_hurdle_moln_to_pmf20(
        out_chunked["w0"], out_chunked["w_mix"], out_chunked["mu"], out_chunked["sigma"]
    )
    assert pmf.shape == (96, NUM_BINS)
    assert np.all(np.isfinite(pmf))
    assert np.all(pmf >= 0.0)
    np.testing.assert_allclose(pmf.sum(axis=1), 1.0, atol=1e-12)

    # Cross-boundary chunk size (25 cuts through 8-node trips) remains finite and shape-aligned
    out_cut = run_chunked_ort_inference(
        onnx_path, feed, n_threads=2, chunk_size=25, agg_mode="scatter_max", ort_python=ort_py
    )
    for k in ("w0", "w_mix", "mu", "sigma", "p_cancel", "factors"):
        assert out_cut[k].shape == out_full[k].shape
        assert np.all(np.isfinite(out_cut[k]))


def test_make_chunk_feed_remaps_indices_strictly() -> None:
    feed = _make_synthetic_rtrm_feed(n_nodes=40, trip_len=8, seed=9)
    ch = make_chunk_feed(feed, 10, 29, agg_mode="scatter_max")
    assert ch["x_num"].shape[0] == 19
    assert np.all((ch["trip_node_idx"] >= 0) & (ch["trip_node_idx"] < 19))
    assert np.all((ch["edge_src"] >= 0) & (ch["edge_src"] < 19))
    assert np.all((ch["edge_dst"] >= 0) & (ch["edge_dst"] < 19))
    # Every local node appears in at least one valid trip slot
    covered = np.zeros(19, dtype=bool)
    covered[ch["trip_node_idx"][ch["trip_valid"] > 0.5]] = True
    assert np.all(covered)


def test_cancel_lgbm_override_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import lightgbm as lgb

    rng = np.random.default_rng(11)
    feat_cols = ["f_a", "f_b", "f_c"]
    X = rng.standard_normal((120, 3)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.int32)
    ds = lgb.Dataset(X, label=y)
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 5, "verbosity": -1},
        ds,
        num_boost_round=10,
    )
    model_p = tmp_path / "cancel_lgbm.txt"
    booster.save_model(str(model_p))
    (tmp_path / "meta.json").write_text(json.dumps({"feature_cols": feat_cols}), encoding="utf-8")

    ov = CancelLgbmOverride(model_p, n_threads=1)
    ov.load()
    fdict = {c: X[:8, j] for j, c in enumerate(feat_cols)}
    p_ov = ov.predict(fdict, 8)
    assert p_ov.shape == (8,)
    assert np.all((p_ov >= 1e-6) & (p_ov <= 1.0 - 1e-6))

    # Mismatched feature list raises loudly
    bad_ov = CancelLgbmOverride(model_p, feature_cols=["f_a", "f_b"], n_threads=1)
    with pytest.raises(ValueError, match="feature count mismatch"):
        bad_ov.load()

    # Verify RtrmModelEngine uses override for p_cancel ONLY and preserves delay PMF + factors
    onnx_dummy = tmp_path / "dummy.onnx"
    onnx_dummy.write_bytes(b"placeholder")
    scaler_dummy = tmp_path / "scaler_stats.pt"
    scaler_dummy.write_bytes(b"placeholder")

    fake_ort_out = {
        "w0": np.full((8, 1), 0.35, dtype=np.float32),
        "w_mix": np.tile(np.array([[0.25, 0.20, 0.15, 0.05]], dtype=np.float32), (8, 1)),
        "mu": np.tile(np.array([[1.2, 2.0, 2.8, 3.5]], dtype=np.float32), (8, 1)),
        "sigma": np.tile(np.array([[0.3, 0.4, 0.5, 0.6]], dtype=np.float32), (8, 1)),
        "p_cancel": np.full((8, 1), 0.1234, dtype=np.float32),
        "factors": np.full((8, FACTOR_DIM), 0.1, dtype=np.float32),
        "student_nu": np.array([15.2], dtype=np.float32),
    }
    monkeypatch.setattr(
        "pipeline.rtrm_eval_adapter.run_chunked_ort_inference",
        lambda *a, **kw: fake_ort_out,
    )

    spec_no_ov = RtrmSpec(label="rtrm_a", onnx_path=onnx_dummy, scaler_path=scaler_dummy)
    spec_ov = RtrmSpec(
        label="rtrm_b",
        onnx_path=onnx_dummy,
        scaler_path=scaler_dummy,
        cancel_lgbm_path=model_p,
    )
    eng_base = RtrmModelEngine(spec_no_ov, n_threads=1)
    eng_ov = RtrmModelEngine(spec_ov, n_threads=1)
    for eng in (eng_base, eng_ov):
        eng._loaded = True
        eng.scaler = {"num_cols": np.array(["f_a"]), "nullable_cols": np.array([])}
        eng._build_feed = lambda fd, n, ctx: {  # type: ignore[method-assign]
            "x_num": np.zeros((n, 1), np.float32),
            "x_mask": np.zeros((n, 0), np.float32),
            "x_cat": np.zeros((n, 3), np.int64),
        }
    eng_ov._cancel_override = ov

    fdict_live = {**fdict, "is_canceled_ris": np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)}
    eb_pmf = np.full((8, NUM_BINS), 1.0 / NUM_BINS, dtype=np.float64)
    eb_pc = np.full(8, 0.01, dtype=np.float64)

    pmf_base, pc_base = eng_base.predict(fdict_live, eb_pmf, eb_pc)
    pmf_ov, pc_ov = eng_ov.predict(fdict_live, eb_pmf, eb_pc)

    # Delay PMF and factor loadings are byte-identical; only p_cancel changes
    np.testing.assert_array_equal(pmf_ov, pmf_base)
    np.testing.assert_array_equal(eng_ov.last_factor_L, eng_base.last_factor_L)
    assert eng_base.copula_nu == 16  # 15.2 rounded to nearest even int
    assert pc_base[0] == pytest.approx(0.1234, abs=1e-5)
    assert pc_ov[0] == pytest.approx(p_ov[0], abs=1e-7)
    assert pc_ov[0] != pytest.approx(pc_base[0], abs=1e-3)
    # Live GTFS-RT cancel still deterministically forces p_cancel = 1.0
    assert pc_base[2] == pytest.approx(1.0)
    assert pc_ov[2] == pytest.approx(1.0)


def test_rtrm_x_mask_polarity_matches_training() -> None:
    scaler_p = _find_scaler_v2()
    if scaler_p is None:
        pytest.skip("gnn_cache_v2/scaler_stats.pt not available locally")
    onnx_dummy = ROOT / "pipeline" / "rtrm_eval_adapter.py"  # exists on disk, never executed here
    spec = RtrmSpec(label="rtrm_pol", onnx_path=onnx_dummy, scaler_path=scaler_p)
    eng = RtrmModelEngine(spec, n_threads=1)
    import torch
    from pipeline.rt_inference_daemon import _extract_scaler_meta_np

    eng.scaler = _extract_scaler_meta_np(torch.load(scaler_p, map_location="cpu", weights_only=False))
    eng._loaded = True
    n = 4
    fdict = {
        "h_arr_min": np.array([15.0, 30.0, 45.0, 60.0], dtype=np.float32),
        "d_obs_upstream": np.array([2.0, np.nan, 0.0, np.nan], dtype=np.float32),
    }
    feed = eng._build_feed(fdict, n, None)
    null_cols = list(eng.scaler["nullable_cols"])
    if "d_obs_upstream" in null_cols:
        j = null_cols.index("d_obs_upstream")
        # train_rtrm_bakeoff convention: 1.0 = finite/present, 0.0 = missing/NaN
        np.testing.assert_array_equal(feed["x_mask"][:, j], np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32))


def test_manifest_parsing_and_eval_cli_help(tmp_path: Path) -> None:
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    manifest = tmp_path / "rtrm_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "label": "rtrm_l3",
                "onnx_path": "model.onnx",
                "agg_mode": "scatter_max",
                "chunk_size": 2048,
                "copula_nu": 12,
                "floor_bias_indicator": 0.0,
            }
        ),
        encoding="utf-8",
    )

    loaded = load_rtrm_spec_manifest(manifest)
    assert loaded.label == "rtrm_l3"
    assert loaded.onnx_path == onnx_file.resolve()
    assert loaded.chunk_size == 2048
    assert loaded.copula_nu == 12
    assert loaded.floor_bias_indicator == 0.0

    # Legacy gens untouched
    leg = _resolve_requested_gens(gens_arg="v5,v6,v7", rtrm_specs=None, include_v6=False, include_v7=False)
    assert [(n, sp is None) for n, _d, sp in leg] == [("v5", True), ("v6", True), ("v7", True)]

    # Mixed legacy + rtrm:<onnx>
    mixed = _resolve_requested_gens(
        gens_arg=f"v5,v7,rtrm:{onnx_file}", rtrm_specs=None, include_v6=False, include_v7=False
    )
    assert [n for n, _d, _sp in mixed] == ["v5", "v7", "rtrm"]
    assert mixed[2][2].onnx_path == onnx_file.resolve()

    # Mixed legacy + --rtrm-spec referenced by label
    with_spec = _resolve_requested_gens(
        gens_arg="v5,v7,rtrm_l3", rtrm_specs=[manifest], include_v6=False, include_v7=False
    )
    assert [n for n, _d, _sp in with_spec] == ["v5", "v7", "rtrm_l3"]
    assert with_spec[2][2].chunk_size == 2048

    # Inline manifest via rtrm_alt:<manifest.json>
    inline_m = parse_rtrm_gen_entry(f"rtrm_alt:{manifest}")
    assert inline_m is not None
    assert inline_m[0] == "rtrm_alt"
    assert inline_m[1].copula_nu == 12

    # Unknown gen raises clearly
    with pytest.raises(ValueError, match="Unknown generation"):
        _resolve_requested_gens(gens_arg="v5,bogus", rtrm_specs=None, include_v6=False, include_v7=False)

    # student_nu rounding
    assert student_nu_to_even_int(16.5) == 16
    assert student_nu_to_even_int(1.0) == 0
    assert student_nu_to_even_int(35.0) == 30
    assert student_nu_to_even_int(float("nan")) == 0

    # eval_live_vault_ab.py --help exits 0 and exposes --rtrm-spec
    proc = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "eval_live_vault_ab.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--rtrm-spec" in proc.stdout
    assert "rtrm:" in proc.stdout

    # Reserved label collision rejected
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps({"label": "v5", "onnx_path": "model.onnx"}), encoding="utf-8")
    with pytest.raises(ValueError, match="collides with reserved"):
        _resolve_requested_gens(gens_arg=None, rtrm_specs=[bad_manifest], include_v6=False, include_v7=False)

    # Single --rtrm-spec must NOT implicitly alias as template for unrelated inline rtrm_alt:<onnx>
    alt_onnx = tmp_path / "alt.onnx"
    alt_onnx.write_bytes(b"alt")
    parsed_alt = parse_rtrm_gen_entry(f"rtrm_alt:{alt_onnx}", spec_map={"rtrm_l3": loaded})
    assert parsed_alt is not None
    assert parsed_alt[0] == "rtrm_alt"
    assert parsed_alt[1].chunk_size == 4096  # default, NOT inherited 2048 from rtrm_l3
    assert parsed_alt[1].copula_nu is None  # default, NOT inherited 12 from rtrm_l3


def test_predict_subset_openboards_shadow_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    onnx_dummy = tmp_path / "dummy.onnx"
    onnx_dummy.write_bytes(b"placeholder")
    scaler_dummy = tmp_path / "scaler_stats.pt"
    scaler_dummy.write_bytes(b"placeholder")

    def _fake_ort(_onnx: Path, feed: dict[str, np.ndarray], **kw: object) -> dict[str, np.ndarray]:
        n = int(feed["x_num"].shape[0])
        return {
            "w0": np.full((n, 1), 0.25, dtype=np.float32),
            "w_mix": np.tile(np.array([[0.30, 0.25, 0.15, 0.05]], dtype=np.float32), (n, 1)),
            "mu": np.tile(np.array([[1.0, 2.0, 2.5, 3.0]], dtype=np.float32), (n, 1)),
            "sigma": np.tile(np.array([[0.3, 0.4, 0.5, 0.6]], dtype=np.float32), (n, 1)),
            "p_cancel": np.full((n, 1), 0.05, dtype=np.float32),
            "factors": np.full((n, FACTOR_DIM), 0.05, dtype=np.float32),
            "student_nu": np.array([12.0 if n == 10 else 20.0], dtype=np.float32),
        }

    monkeypatch.setattr("pipeline.rtrm_eval_adapter.run_chunked_ort_inference", _fake_ort)
    eng = RtrmModelEngine(RtrmSpec(label="rtrm_sub", onnx_path=onnx_dummy, scaler_path=scaler_dummy))
    eng._loaded = True
    eng.scaler = {"num_cols": np.array(["f_a"]), "nullable_cols": np.array([])}
    eng._build_feed = lambda fd, n, ctx: {  # type: ignore[method-assign]
        "x_num": np.zeros((n, 1), np.float32),
        "x_mask": np.zeros((n, 0), np.float32),
        "x_cat": np.zeros((n, 3), np.int64),
    }

    fdict_full = {"is_canceled_ris": np.array([0, np.nan, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)}
    eb_pmf = np.full((10, NUM_BINS), 1.0 / NUM_BINS, dtype=np.float64)
    eb_pc = np.full(10, 0.01, dtype=np.float64)

    pmf_full, pc_full = eng.predict(fdict_full, eb_pmf, eb_pc)
    assert pmf_full.shape == (10, NUM_BINS)
    assert pc_full[1] == pytest.approx(0.05, abs=1e-5)  # NaN treated as 0 (not canceled)
    assert pc_full[2] == pytest.approx(1.0)
    saved_L = eng.last_factor_L.copy()  # type: ignore[union-attr]
    saved_nu = eng.copula_nu
    assert saved_nu == 12

    # Empty subset
    p0, c0 = eng.predict_subset(fdict_full, eb_pmf, eb_pc, [])
    assert p0.shape == (0, NUM_BINS) and c0.shape == (0,)

    # Full-dict subset call must not clobber Arm-B state
    sub_idx = np.array([1, 2, 5], dtype=np.int64)
    pmf_sub, pc_sub = eng.predict_subset(fdict_full, eb_pmf, eb_pc, sub_idx)
    assert pmf_sub.shape == (3, NUM_BINS)
    assert pc_sub[0] == pytest.approx(0.05, abs=1e-5)
    assert pc_sub[1] == pytest.approx(1.0)
    np.testing.assert_array_equal(eng.last_factor_L, saved_L)
    assert eng.copula_nu == saved_nu

    # Pre-sliced dict subset call (as used by rt_inference_daemon OpenBoards shadow)
    fdict_presliced = {"is_canceled_ris": np.array([0, 1, 0], dtype=np.float32)}
    pmf_pre, pc_pre = eng.predict_subset(fdict_presliced, eb_pmf[sub_idx], eb_pc[sub_idx], sub_idx)
    assert pmf_pre.shape == (3, NUM_BINS)
    assert pc_pre[1] == pytest.approx(1.0)
    np.testing.assert_array_equal(eng.last_factor_L, saved_L)


def test_make_chunk_feed_padded_reducemax_masks_nbr_type() -> None:
    n, d = 10, 3
    nbr_src = np.array(
        [
            [0, 1, 8],  # slot 2 crosses out of [0, 5)
            [0, 6, 7],  # slots 1 & 2 cross out of [0, 5)
            [5, 6, 7],  # all slots cross out of [0, 5) -> empty row keeps slot 0 self-mask
            [2, 3, 4],  # all in chunk
            [4, 9, 0],  # slot 1 crosses out
            [0, 5, 6],
            [5, 6, 7],
            [6, 7, 8],
            [7, 8, 9],
            [8, 9, 0],
        ],
        dtype=np.int64,
    )
    nbr_type = np.full((n, d), 2, dtype=np.int64)
    nbr_attr = np.ones((n, d, EDGE_ATTR_DIM), dtype=np.float32) * 3.0
    nbr_mask = np.ones((n, d), dtype=np.float32)
    feed = {
        "x_num": np.zeros((n, 4), dtype=np.float32),
        "x_mask": np.ones((n, 1), dtype=np.float32),
        "x_cat": np.zeros((n, 3), dtype=np.int64),
        "trip_node_idx": np.arange(n, dtype=np.int64)[:, None],
        "trip_valid": np.ones((n, 1), dtype=np.float32),
        "feed_id": np.zeros(n, dtype=np.int64),
        "floor_bias_indicator": np.zeros(n, dtype=np.float32),
        "nbr_src": nbr_src,
        "nbr_type": nbr_type,
        "nbr_attr": nbr_attr,
        "nbr_mask": nbr_mask,
    }
    stats: dict[str, int] = {}
    ch = make_chunk_feed(feed, 0, 5, agg_mode="padded_reducemax", stats_out=stats)
    # Row 0 slot 2 dropped -> nbr_type=0, nbr_attr=0, nbr_mask=0
    assert ch["nbr_type"][0, 2] == 0
    assert np.all(ch["nbr_attr"][0, 2] == 0.0)
    assert ch["nbr_mask"][0, 2] == 0.0
    # Row 0 slots 0,1 kept -> nbr_type=2, nbr_mask=1
    assert ch["nbr_type"][0, 0] == 2 and ch["nbr_mask"][0, 0] == 1.0
    assert ch["nbr_type"][0, 1] == 2 and ch["nbr_mask"][0, 1] == 1.0
    # Row 2 all crossed out -> all nbr_type zeroed, slot 0 mask=1.0 self fallback
    assert np.all(ch["nbr_type"][2] == 0)
    assert np.all(ch["nbr_attr"][2] == 0.0)
    assert ch["nbr_mask"][2, 0] == 1.0 and ch["nbr_mask"][2, 1] == 0.0 and ch["nbr_mask"][2, 2] == 0.0
    assert stats["kept_edges"] == 8
    assert stats["dropped_edges"] == 7


def test_cross_chunk_edge_drop_accounting(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    feed = _make_synthetic_rtrm_feed(n_nodes=40, trip_len=8, seed=9)
    # Add 4 explicit cross-chunk edges crossing boundary 20
    extra_s = np.array([18, 19, 21, 22], dtype=np.int64)
    extra_d = np.array([22, 25, 10, 15], dtype=np.int64)
    feed["edge_src"] = np.concatenate([feed["edge_src"], extra_s])
    feed["edge_dst"] = np.concatenate([feed["edge_dst"], extra_d])
    feed["edge_type"] = np.concatenate([feed["edge_type"], np.zeros(4, dtype=np.int64)])
    feed["edge_attr"] = np.concatenate(
        [feed["edge_attr"], np.zeros((4, EDGE_ATTR_DIM), dtype=np.float32)], axis=0
    )

    dropped, total = count_dropped_cross_chunk_edges(feed, chunk_size=20, agg_mode="scatter_max")
    # 4 added cross-boundary edges + edges inside trip [16..24) crossing index 20
    assert dropped >= 4
    assert total == int(feed["edge_src"].size)

    st0: dict[str, int] = {}
    st1: dict[str, int] = {}
    make_chunk_feed(feed, 0, 20, agg_mode="scatter_max", stats_out=st0)
    make_chunk_feed(feed, 20, 40, agg_mode="scatter_max", stats_out=st1)
    assert st0["kept_edges"] + st1["kept_edges"] + dropped == total

    # Verify CancelLgbmOverride fails loudly when >10% of features are missing
    import lightgbm as lgb

    rng = np.random.default_rng(19)
    X = rng.standard_normal((80, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32)
    b = lgb.train({"objective": "binary", "num_leaves": 4, "verbosity": -1}, lgb.Dataset(X, label=y), num_boost_round=5)
    mp = tmp_path / "cancel_lgbm.txt"
    b.save_model(str(mp))
    (tmp_path / "meta.json").write_text(json.dumps({"feature_cols": ["a", "b", "c"]}), encoding="utf-8")
    ov = CancelLgbmOverride(mp, n_threads=1)
    with caplog.at_level("WARNING"):
        with pytest.raises(ValueError, match="exceeds max_missing_frac"):
            ov.predict({"a": X[:4, 0], "b": X[:4, 1]}, 4)
    assert any("missing 1/3 features" in r.message for r in caplog.records)

    # Verify subprocess timeout raises TimeoutError cleanly
    onnx_dummy = tmp_path / "slow.onnx"
    onnx_dummy.write_bytes(b"onnx")
    slow_py = tmp_path / "slow_py.py"
    slow_py.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(5)\n", encoding="utf-8")
    slow_py.chmod(0o755)
    with pytest.raises(TimeoutError, match="timed out"):
        run_chunked_ort_inference(
            onnx_dummy,
            feed,
            ort_python=str(slow_py),
            timeout_sec=0.2,
            chunk_size=1024,
        )


def test_rtrm_adapter_optional_prior_vec_chunking_and_validation() -> None:
    """Adapter must slice optional `prior_vec` across chunks and fail loudly if ONNX expects it but missing."""
    from pipeline.rtrm_eval_adapter import run_chunked_ort_inference_inproc

    class _DummyIO:
        def __init__(self, name: str, shape: list[object]) -> None:
            self.name = name
            self.shape = shape

    class _DummyPriorSession:
        def __init__(self) -> None:
            self.seen_shapes: list[tuple[int, int]] = []

        def get_inputs(self) -> list[_DummyIO]:
            return [
                _DummyIO("x_num", ["N", 4]),
                _DummyIO("x_mask", ["N", 2]),
                _DummyIO("x_cat", ["N", 3]),
                _DummyIO("trip_node_idx", ["T", "S"]),
                _DummyIO("trip_valid", ["T", "S"]),
                _DummyIO("edge_src", ["E"]),
                _DummyIO("edge_dst", ["E"]),
                _DummyIO("edge_type", ["E"]),
                _DummyIO("edge_attr", ["E", 6]),
                _DummyIO("feed_id", ["N"]),
                _DummyIO("floor_bias_indicator", ["N"]),
                _DummyIO("prior_vec", ["N", 30]),
            ]

        def get_outputs(self) -> list[_DummyIO]:
            return [_DummyIO("w0", ["N", 1]), _DummyIO("student_nu", [1])]

        def run(self, _out_names: list[str], ort_in: dict[str, np.ndarray]) -> list[np.ndarray]:
            pv = ort_in["prior_vec"]
            self.seen_shapes.append(tuple(pv.shape))
            return [pv[:, :1].copy(), np.array([6.0], dtype=np.float32)]

    n = 10
    feed = {
        "x_num": np.zeros((n, 4), dtype=np.float32),
        "x_mask": np.ones((n, 2), dtype=np.float32),
        "x_cat": np.zeros((n, 3), dtype=np.int64),
        "trip_node_idx": np.zeros((1, 2), dtype=np.int64),
        "trip_valid": np.zeros((1, 2), dtype=np.float32),
        "edge_src": np.zeros(0, dtype=np.int64),
        "edge_dst": np.zeros(0, dtype=np.int64),
        "edge_type": np.zeros(0, dtype=np.int64),
        "edge_attr": np.zeros((0, 6), dtype=np.float32),
        "feed_id": np.zeros(n, dtype=np.int64),
        "floor_bias_indicator": np.zeros(n, dtype=np.float32),
    }
    sess = _DummyPriorSession()
    with pytest.raises(ValueError, match="prior_vec"):
        run_chunked_ort_inference_inproc(sess, feed, chunk_size=4, agg_mode="scatter_max", onnx_label="prior.onnx")

    feed_bad = dict(feed, prior_vec=np.zeros((n, 12), dtype=np.float32))
    with pytest.raises(ValueError, match="width 30"):
        run_chunked_ort_inference_inproc(sess, feed_bad, chunk_size=4, agg_mode="scatter_max", onnx_label="prior.onnx")

    pv_full = np.arange(n * 30, dtype=np.float32).reshape(n, 30)
    feed_ok = dict(feed, prior_vec=pv_full)
    outs = run_chunked_ort_inference_inproc(sess, feed_ok, chunk_size=4, agg_mode="scatter_max", onnx_label="prior.onnx")
    assert sess.seen_shapes == [(4, 30), (4, 30), (2, 30)]
    assert np.array_equal(outs["w0"], pv_full[:, :1])
    assert np.array_equal(outs["student_nu"], np.array([6.0], dtype=np.float32))
