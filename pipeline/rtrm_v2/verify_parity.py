"""Prepare `.rtrm` v2 bundle + PyTorch FP32 reference dump for Rust parity/bench tests."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipeline.rtrm_v2.export_rtrm_v2 import ed25519_pubkey, export_rtrm_v2


def _make_inputs(manifest: dict, n: int, e: int, seed: int = 42, sort_by_dst: bool = True) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_num = len(manifest["expected_num_cols"])
    n_mask = len(manifest["expected_mask_cols"])
    n_cat = len(manifest["cat_cols"])
    trip_len = int(manifest["trip_len"])
    prior_dim = int(manifest.get("prior_in_dim", 0))
    n_ef = 6

    n_trips = max(1, (n + trip_len - 1) // trip_len)
    trip_node_idx = np.zeros((n_trips, trip_len), dtype=np.int64)
    trip_valid = np.zeros((n_trips, trip_len), dtype=np.float32)
    for t in range(n_trips):
        st = t * trip_len
        en = min(n, st + trip_len)
        trip_node_idx[t, : en - st] = np.arange(st, en, dtype=np.int64)
        trip_valid[t, : en - st] = 1.0

    edge_src = rng.integers(0, n, size=e, dtype=np.int64)
    edge_dst = rng.integers(0, n, size=e, dtype=np.int64)
    n_local = int(e * 0.30)
    if n > 1:
        edge_src[:n_local] = rng.integers(0, n - 1, size=n_local, dtype=np.int64)
        edge_dst[:n_local] = edge_src[:n_local] + 1
    edge_type = rng.integers(0, 4, size=e, dtype=np.int64)
    edge_attr = rng.standard_normal((e, n_ef)).astype(np.float32)

    if sort_by_dst:
        order = np.argsort(edge_dst, kind="stable")
        edge_src, edge_dst = edge_src[order], edge_dst[order]
        edge_type, edge_attr = edge_type[order], edge_attr[order]

    feed = {
        "x_num": rng.standard_normal((n, n_num)).astype(np.float32),
        "x_mask": (rng.random((n, n_mask)) > 0.2).astype(np.float32),
        "x_cat": np.column_stack([
            rng.integers(0, 4, size=n),
            rng.integers(0, 20, size=n),
            rng.integers(0, 4, size=n),
        ]).astype(np.int64),
        "trip_node_idx": trip_node_idx,
        "trip_valid": trip_valid,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_type": edge_type,
        "edge_attr": edge_attr,
        "feed_id": np.zeros((n,), dtype=np.int64),
        "floor_bias_indicator": np.zeros((n,), dtype=np.float32),
    }
    if prior_dim > 0:
        feed["prior_vec"] = rng.standard_normal((n, prior_dim)).astype(np.float32)
    return feed


def main(argv: list[str] | None = None) -> int:
    import torch

    from pipeline.phase2.train_rtrm_bakeoff import ModelSpec, RTRMModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=125631)
    ap.add_argument("--e", type=int, default=868492)
    ap.add_argument("--with-ref", action="store_true")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    key_path = args.out_dir / "ephemeral.seed"
    pub_path = args.out_dir / "ephemeral.pub"
    if not key_path.exists():
        seed = secrets.token_bytes(32)
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as kf:
            kf.write(seed.hex())
        pub_path.write_text(ed25519_pubkey(seed).hex(), encoding="utf-8")

    tag_dir = args.stage2_dir / args.tag
    pt_path = tag_dir / f"{args.tag}.pt"
    man_path = tag_dir / "rtrm_manifest.json"
    rtrm_path = args.out_dir / f"{args.tag}.rtrm"
    info = export_rtrm_v2(pt_path, rtrm_path, key_path, manifest_json=man_path)
    print("exported:", json.dumps(info))

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    use_prior = bool(ck.get("use_prior", False))
    feed = _make_inputs(manifest, args.n, args.e, seed=42, sort_by_dst=True)
    t_cnt, s_len = feed["trip_node_idx"].shape

    in_bin = args.out_dir / f"{args.tag}_in.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<4i", args.n, t_cnt, s_len, args.e))
        for k in (
            "x_num", "x_mask", "x_cat", "trip_node_idx", "trip_valid",
            "edge_src", "edge_dst", "edge_type", "edge_attr", "feed_id", "floor_bias_indicator",
        ):
            arr = feed[k]
            dt = np.float32 if k in ("trip_valid", "x_num", "x_mask", "edge_attr", "floor_bias_indicator") else np.int64
            f.write(np.ascontiguousarray(arr, dtype=dt).tobytes())
        if use_prior:
            f.write(np.ascontiguousarray(feed["prior_vec"], dtype=np.float32).tobytes())

    if args.with_ref:
        spec = ModelSpec(**ck["spec"])
        model = RTRMModel(spec, agg_mode="scatter_max", use_prior=use_prior)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        with torch.inference_mode():
            tf = {k: torch.from_numpy(v) for k, v in feed.items()}
            h = model.encode(
                tf["x_num"], tf["x_mask"], tf["x_cat"],
                tf["trip_node_idx"], tf["trip_valid"],
                tf["edge_src"], tf["edge_dst"], tf["edge_type"], tf["edge_attr"],
                tf["feed_id"], tf["floor_bias_indicator"],
                prior_vec=tf.get("prior_vec"),
            )
            outs = model.run_heads(h)
        ref_bin = args.out_dir / f"{args.tag}_ref.bin"
        with open(ref_bin, "wb") as f:
            for idx in (0, 1, 2, 3, 8, 9, 10):
                f.write(np.ascontiguousarray(outs[idx].detach().float().cpu().numpy(), dtype=np.float32).tobytes())
        print(f"wrote ref: {ref_bin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
