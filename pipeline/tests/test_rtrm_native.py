"""Tests for `pipeline/rtrm_native.py` and `services/rtrm-cpu` (`librtrm_cpu`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipeline.rtrm_eval_adapter import RtrmSpec, load_rtrm_spec_manifest
from pipeline.rtrm_native import NativeRtrmEngine, export_rtrmbin, find_rtrm_cpu_library


def _has_lib() -> bool:
    try:
        find_rtrm_cpu_library()
        return True
    except FileNotFoundError:
        return False


def _make_torch_checkpoint(
    tmp_path: Path,
    *,
    use_prior: bool,
    n_layers: int = 2,
    d_model: int = 16,
    n_heads: int = 4,
):
    import torch

    from pipeline.phase2.train_rtrm_bakeoff import ModelSpec, RTRMModel

    torch.manual_seed(7)
    spec = ModelSpec(
        name="unit_test_rtrm",
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_model * 2,
        n_num_features=6,
        n_mask_features=3,
        n_edge_features=6,
        n_rel_types=4,
        n_plr_freqs=2,
        n_moln_components=4,
        factor_dim=8,
        max_factor_norm=0.98,
        n_cat_vocab=8,
        n_owner_vocab=12,
        n_tod_vocab=8,
        n_feeds=4,
        softcap=15.0,
        sigma_min=0.02,
        prior_in_dim=5,
    )
    model = RTRMModel(spec, agg_mode="scatter_max", use_prior=use_prior)
    model.eval()
    pt_path = tmp_path / f"model_p{int(use_prior)}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "spec": spec.__dict__,
            "use_prior": use_prior,
        },
        pt_path,
    )
    return model, spec, pt_path


def _make_feed(spec, n: int, e: int, *, overlapping_trips: bool, use_prior: bool, seed: int = 42):
    rng = np.random.default_rng(seed)
    s_len = 8
    t_len = 6 if overlapping_trips else max(1, (n + s_len - 1) // s_len)
    trip_idx = np.zeros((t_len, s_len), dtype=np.int64)
    trip_val = np.zeros((t_len, s_len), dtype=np.float32)
    if overlapping_trips:
        for t in range(t_len):
            for p in range(s_len):
                trip_idx[t, p] = (t * 3 + p) % n
                trip_val[t, p] = 1.0
    else:
        for t in range(t_len):
            st = t * s_len
            en = min(n, st + s_len)
            trip_idx[t, : en - st] = np.arange(st, en, dtype=np.int64)
            trip_val[t, : en - st] = 1.0

    feed = {
        "x_num": rng.standard_normal((n, spec.n_num_features)).astype(np.float32),
        "x_mask": (rng.random((n, spec.n_mask_features)) > 0.2).astype(np.float32),
        "x_cat": np.column_stack(
            [
                rng.integers(0, spec.n_cat_vocab, size=n),
                rng.integers(0, spec.n_owner_vocab, size=n),
                rng.integers(0, spec.n_tod_vocab, size=n),
            ]
        ).astype(np.int64),
        "trip_node_idx": trip_idx,
        "trip_valid": trip_val,
        "edge_src": rng.integers(0, n, size=e, dtype=np.int64),
        "edge_dst": rng.integers(0, n, size=e, dtype=np.int64),
        "edge_type": rng.integers(0, spec.n_rel_types, size=e, dtype=np.int64),
        "edge_attr": rng.standard_normal((e, spec.n_edge_features)).astype(np.float32),
        "feed_id": rng.integers(0, spec.n_feeds, size=n, dtype=np.int64),
        "floor_bias_indicator": rng.random(n).astype(np.float32),
    }
    if use_prior:
        feed["prior_vec"] = rng.standard_normal((n, spec.prior_in_dim)).astype(np.float32)
    return feed


@pytest.mark.skipif(not _has_lib(), reason="librtrm_cpu shared library not built")
@pytest.mark.parametrize("use_prior", [False, True])
@pytest.mark.parametrize("overlapping_trips", [False, True])
def test_native_rtrm_matches_pytorch_exact(tmp_path: Path, use_prior: bool, overlapping_trips: bool) -> None:
    import torch

    model, spec, pt_path = _make_torch_checkpoint(tmp_path, use_prior=use_prior)
    bin_path = export_rtrmbin(pt_path, tmp_path / "model.rtrmbin")
    feed = _make_feed(spec, n=32, e=96, overlapping_trips=overlapping_trips, use_prior=use_prior)

    with torch.inference_mode():
        tf = {
            k: torch.from_numpy(v)
            for k, v in feed.items()
        }
        h = model.encode(
            tf["x_num"],
            tf["x_mask"],
            tf["x_cat"],
            tf["trip_node_idx"],
            tf["trip_valid"],
            tf["edge_src"],
            tf["edge_dst"],
            tf["edge_type"],
            tf["edge_attr"],
            tf["feed_id"],
            tf["floor_bias_indicator"],
            prior_vec=tf.get("prior_vec"),
        )
        outs = model.run_heads(h)
        ref = {
            "w0": outs[0].numpy(),
            "w_mix": outs[1].numpy(),
            "mu": outs[2].numpy(),
            "sigma": outs[3].numpy(),
            "p_cancel": outs[8].numpy(),
            "factors": outs[9].numpy(),
            "student_nu": outs[10].numpy(),
        }

    with NativeRtrmEngine(bin_path, n_threads=4) as eng:
        got = eng.predict_feed(feed)

    for k, ref_arr in ref.items():
        diff = np.abs(got[k] - ref_arr)
        assert float(diff.max()) < 1e-4, f"{k} max_abs={float(diff.max())}"

    # Verify simplex & factor norm invariants
    total_w = got["w0"].reshape(-1) + got["w_mix"].sum(axis=1)
    assert np.allclose(total_w, 1.0, atol=1e-4)
    norms = np.linalg.norm(got["factors"], axis=1)
    assert np.all(norms <= spec.max_factor_norm + 1e-4)


@pytest.mark.skipif(not _has_lib(), reason="librtrm_cpu shared library not built")
def test_native_rtrm_thread_determinism_and_shape_checks(tmp_path: Path) -> None:
    _, spec, pt_path = _make_torch_checkpoint(tmp_path, use_prior=True)
    bin_path = export_rtrmbin(pt_path, tmp_path / "det.rtrmbin")
    feed = _make_feed(spec, n=160, e=480, overlapping_trips=True, use_prior=True)

    with NativeRtrmEngine(bin_path, n_threads=1) as e1, NativeRtrmEngine(bin_path, n_threads=4) as e4:
        o1 = e1.predict_feed(feed)
        o4 = e4.predict_feed(feed)
        for k in ("w0", "w_mix", "mu", "sigma", "p_cancel", "factors", "student_nu"):
            assert np.allclose(o1[k], o4[k], atol=1e-6), f"determinism mismatch on {k}"

        bad_feed = dict(feed)
        bad_feed["x_num"] = feed["x_num"][:, :-1]
        with pytest.raises(ValueError, match="x_num shape"):
            e4.predict_feed(bad_feed)

        no_prior = {k: v for k, v in feed.items() if k != "prior_vec"}
        with pytest.raises(ValueError, match="prior_vec"):
            e4.predict_feed(no_prior)


def test_rtrm_spec_backend_manifest_validation(tmp_path: Path) -> None:
    sp = RtrmSpec(label="test", onnx_path=tmp_path / "m.onnx", backend="native_cpu", rtrmbin_path=tmp_path / "m.rtrmbin")
    assert sp.backend == "native_cpu"
    assert sp.fp16_ecsr is False

    with pytest.raises(ValueError, match="backend"):
        RtrmSpec(label="bad", onnx_path=tmp_path / "m.onnx", backend="vulkan")

    with pytest.raises(ValueError, match="scatter_max"):
        RtrmSpec(
            label="bad_agg",
            onnx_path=tmp_path / "m.onnx",
            backend="native_cpu",
            rtrmbin_path=tmp_path / "m.rtrmbin",
            agg_mode="softcap_add",
        )

    (tmp_path / "m.rtrmbin").write_bytes(b"placeholder")
    mf = tmp_path / "manifest.json"
    mf.write_text(
        '{"label":"nat","onnx_path":"m.onnx","backend":"native_cpu","rtrmbin_path":"m.rtrmbin","fp16_ecsr":true}',
        encoding="utf-8",
    )
    loaded = load_rtrm_spec_manifest(mf)
    assert loaded.backend == "native_cpu"
    assert loaded.rtrmbin_path == (tmp_path / "m.rtrmbin").resolve()
    assert loaded.fp16_ecsr is True
