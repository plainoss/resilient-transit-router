"""Phase 3 Iteration 3 Heterogeneous Spatio-Temporal Graph Attention (Het-ST-GATv2).

Pure PyTorch + Apple Silicon MPS implementation (no PyG/DGL dependencies):
  - Vectorized typed GATv2 attention over COO edges via ``index_reduce_('amax')`` + ``index_add_``
  - 4 causal edge types: ``trip_next``, ``umlauf``, ``overtaking_conflict``, ``hub_window``
  - Input encoder: Train-standardized features + 12 missingness masks + categorical embeddings
    (``cat_idx``, ``owner_idx``, ``tod_bucket``) + log-spaced Fourier horizon encoding + optional
    Iter 2 GBDT residual prior (20 delay logits + 1 cancel logit)
  - 3 heterogeneous residual SwiGLU + LayerNorm GATv2 blocks (``d_model=128``, ``4`` heads, ~1.19M params)
  - Dual heads per node ``e``:
      1. Marginal residual head: ``delta_logits_e in R^20``, ``delta_logit_cancel_e in R``
      2. Scenario factor loading head: ``L_e in R^16`` smoothly projected onto ``||L_e||_2 <= 0.98``
  - Exact differentiable losses:
      - ``0.35 * Weighted_CE + 0.65 * Weighted_CRPS_disc``
      - Weighted cancellation BCE
      - Pairwise Gaussian-Copula NLL + differentiable Variogram loss (p=0.5) on ``L_e``

Includes ``--smoke-test`` verifying 10 forward+backward optimizer steps on Apple Silicon MPS.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.eval_harness import CAT_SAMPLE_WEIGHTS
from pipeline.models.common import (
    BIN_CENTERS,
    BIN_EDGES,
    FEATURE_FILES,
    NUM_BINS,
    PROC_DIR,
    SNAPSHOT_FILES,
    V6_MODALITY_DROPOUT_COLS,
    delay_to_bin,
)

CACHE_DIR = PROC_DIR / "gnn_cache"
EDGE_TYPES = ("trip_next", "umlauf", "overtaking_conflict", "hub_window")
EDGE_ATTR_DIMS = {
    "trip_next": 4,
    "umlauf": 5,
    "overtaking_conflict": 6,
    "hub_window": 4,
}
EDGE_ATTR_SCALES = {
    "trip_next": (30.0, 10.0, 2.0, 1.0),
    "umlauf": (30.0, 5.0, 15.0, 1.0, 1.0),
    "overtaking_conflict": (15.0, 1.0, 1.0, 1.0, 1.0, 15.0),
    "hub_window": (15.0, 1.0, 10.0, 1.0),
}
FINITE_BIN_EDGES = np.array(
    [-2.0] + [float(x) for x in BIN_EDGES[1:-1]] + [240.0],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Feature Tensor Preparation & Snapshot Batch Collation
# ---------------------------------------------------------------------------


@dataclass
class SplitFeatureStore:
    """In-memory standardized float32 features, masks, categoricals, targets, and optional GBDT priors."""

    x_num: torch.Tensor        # [N_rows, F_num] float32 (standardized)
    x_mask: torch.Tensor       # [N_rows, F_mask] float32 (1.0 if missing, else 0.0)
    x_cat: torch.Tensor        # [N_rows, 3] int64 (cat_idx, owner_idx, tod_bucket)
    h_arr_min: torch.Tensor    # [N_rows] float32 (raw horizon in minutes for Fourier encoding)
    prior_logits: torch.Tensor | None = None        # [N_rows, 20] float32
    prior_logit_cancel: torch.Tensor | None = None  # [N_rows] float32
    prior_extra: torch.Tensor | None = None         # [N_rows, F_prior_extra] float32
    y_delay: torch.Tensor | None = None             # [N_rows] float32
    y_bin: torch.Tensor | None = None               # [N_rows] int64
    y_canceled: torch.Tensor | None = None          # [N_rows] float32
    sample_weight: torch.Tensor | None = None       # [N_rows] float32


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve 'auto|cuda|mps|cpu' cleanly across Linux CUDA, Apple Silicon MPS, and CPU."""
    arg = str(device_arg or "auto").strip().lower()
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but CUDA is not available.")
        return torch.device("cuda")
    if arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested --device mps, but Apple Silicon MPS is not available.")
        return torch.device("mps")
    if arg == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device '{device_arg}'; expected auto|cuda|mps|cpu.")


def device_synchronize(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def device_empty_cache(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


def load_scaler_stats(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    return torch.load(cache_dir / "scaler_stats.pt", map_location="cpu", weights_only=True)


def _to_float32_tensor(arr: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.to(dtype=torch.float32)
    return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))


def prepare_split_feature_store(
    split_name: str,
    scaler: dict[str, Any],
    suffix: str = "",
    prior_logits: np.ndarray | torch.Tensor | None = None,
    prior_p_cancel: np.ndarray | torch.Tensor | None = None,
    prior_logit_cancel: np.ndarray | torch.Tensor | None = None,
    prior_extra: np.ndarray | torch.Tensor | None = None,
    include_targets: bool = True,
    feature_files: dict[str, Path] | None = None,
    snapshot_files: dict[str, Path] | None = None,
) -> SplitFeatureStore:
    """Load features_{split}.parquet and standardize strictly using Train-fitted scaler."""
    feat_path = (feature_files or FEATURE_FILES)[split_name]
    snap_path = (snapshot_files or SNAPSHOT_FILES)[split_name]
    num_cols: list[str] = list(scaler["num_cols"])
    cat_cols: list[str] = list(scaler["cat_cols"])
    nullable_cols: list[str] = list(scaler["nullable_cols"])
    nullable_idx = {c: i for i, c in enumerate(nullable_cols)}
    impute_vals = scaler["impute_vals"].numpy()
    mean = scaler["mean"].numpy()
    std = scaler["std"].numpy()

    n = pq.ParquetFile(feat_path).metadata.num_rows
    x_num = np.empty((n, len(num_cols)), dtype=np.float32)
    x_mask = np.empty((n, len(nullable_cols)), dtype=np.float32)
    h_arr_raw = np.zeros(n, dtype=np.float32)

    # Stream numeric columns in small batches to avoid ~5 GiB transient Arrow table spikes on 11M-row v2 splits
    col_batch_size = 16
    for s_col in range(0, len(num_cols), col_batch_size):
        e_col = min(len(num_cols), s_col + col_batch_size)
        batch_names = [f"{num_cols[j]}{suffix}" for j in range(s_col, e_col)]
        tbl = pq.read_table(feat_path, columns=batch_names)
        for j in range(s_col, e_col):
            c = num_cols[j]
            fc = f"{c}{suffix}"
            arr = tbl[fc].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            bad = ~np.isfinite(arr)
            if c in nullable_idx:
                x_mask[:, nullable_idx[c]] = bad
            if np.any(bad):
                arr = arr.copy()
                arr[bad] = impute_vals[j]
            if c == "h_arr_min":
                h_arr_raw = arr.copy()
            x_num[:, j] = (arr - mean[j]) / std[j]
        del tbl

    # Clamp categorical indices safely to vocab sizes
    cat_vocab_max = len(scaler["cat_vocab"]) - 1
    owner_vocab_max = len(scaler["owner_vocab"]) - 1
    cat_arr = np.empty((n, len(cat_cols)), dtype=np.int64)
    cat_tbl = pq.read_table(feat_path, columns=[f"{c}{suffix}" for c in cat_cols])
    for j, c in enumerate(cat_cols):
        fc = f"{c}{suffix}"
        arr = cat_tbl[fc].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if c == "cat_idx":
            arr = np.clip(arr, 0, cat_vocab_max)
        elif c == "owner_idx":
            arr = np.clip(arr, 0, owner_vocab_max)
        elif c == "tod_bucket":
            arr = np.clip(arr, 0, 4)
        cat_arr[:, j] = arr
    del cat_tbl

    p_log_t: torch.Tensor | None = None
    p_can_t: torch.Tensor | None = None
    p_ext_t: torch.Tensor | None = None
    if prior_logits is not None:
        p_log_t = _to_float32_tensor(prior_logits)
        assert p_log_t.shape == (n, NUM_BINS), f"prior_logits shape {p_log_t.shape} != {(n, NUM_BINS)}"
    if prior_logit_cancel is not None:
        p_can_t = _to_float32_tensor(prior_logit_cancel).view(-1)
        assert p_can_t.shape == (n,), f"prior_logit_cancel shape {p_can_t.shape} != {(n,)}"
    elif prior_p_cancel is not None:
        p = np.clip(np.asarray(prior_p_cancel, dtype=np.float32), 1e-5, 1.0 - 1e-5)
        p_can_t = torch.from_numpy(np.log(p / (1.0 - p)))
    if prior_extra is not None:
        p_ext_t = _to_float32_tensor(prior_extra)
        assert p_ext_t.ndim == 2 and p_ext_t.shape[0] == n, f"prior_extra shape {p_ext_t.shape} invalid for N={n}"

    y_delay_t = y_bin_t = y_can_t = sw_t = None
    if include_targets and split_name in ("train", "val", "test", "knockon_slice_test"):
        snap_tbl = pq.read_table(snap_path, columns=["y_delay_min", "y_canceled", "train_cat"])
        y_can_np = np.array(snap_tbl["y_canceled"].to_numpy(zero_copy_only=False), dtype=np.float32, copy=True)
        y_d_raw = snap_tbl["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
        y_d_np = np.nan_to_num(y_d_raw, nan=0.0, posinf=240.0, neginf=-60.0)
        y_b_np = delay_to_bin(y_d_np).astype(np.int64)
        if split_name == "train":
            sw_np = (
                snap_tbl["train_cat"].to_pandas().map(CAT_SAMPLE_WEIGHTS).fillna(1.0).to_numpy(dtype=np.float32)
            )
        else:
            sw_np = np.ones(n, dtype=np.float32)
        del snap_tbl
        y_delay_t = torch.from_numpy(y_d_np)
        y_bin_t = torch.from_numpy(y_b_np)
        y_can_t = torch.from_numpy(y_can_np)
        sw_t = torch.from_numpy(sw_np)

    return SplitFeatureStore(
        x_num=torch.from_numpy(x_num),
        x_mask=torch.from_numpy(x_mask),
        x_cat=torch.from_numpy(cat_arr),
        h_arr_min=torch.from_numpy(h_arr_raw),
        prior_logits=p_log_t,
        prior_logit_cancel=p_can_t,
        prior_extra=p_ext_t,
        y_delay=y_delay_t,
        y_bin=y_bin_t,
        y_canceled=y_can_t,
        sample_weight=sw_t,
    )


def collate_snapshot_batch(
    chunk: dict[str, Any],
    snap_indices: list[int] | np.ndarray,
    stores: SplitFeatureStore | tuple[SplitFeatureStore, SplitFeatureStore],
    device: torch.device | str,
    pin_memory: bool | None = None,
) -> dict[str, Any]:
    """Pack one or more independent t_now_utc snapshot graphs from a cache chunk into one MPS batch.

    Offsets per-snapshot local node indices by cumulative node count so cross-snapshot edges remain 0.
    """
    node_ptr = chunk["node_ptr"]
    row_idx_all = chunk["row_idx"]
    feat_side_all = chunk.get("feat_side", None)

    row_parts = []
    side_parts = []
    edge_idx_parts: dict[str, list[torch.Tensor]] = {et: [] for et in EDGE_TYPES}
    edge_attr_parts: dict[str, list[torch.Tensor]] = {et: [] for et in EDGE_TYPES}
    pair_idx_parts = []
    pair_type_parts = []
    pair_margin_parts = []
    has_pairs = "pair_ptr" in chunk and "pair_type" in chunk

    node_offset = 0
    for s in snap_indices:
        s_i = int(s)
        n0, n1 = int(node_ptr[s_i]), int(node_ptr[s_i + 1])
        n_s = n1 - n0
        if n_s == 0:
            continue
        row_parts.append(row_idx_all[n0:n1])
        if feat_side_all is not None:
            side_parts.append(feat_side_all[n0:n1])

        for et in EDGE_TYPES:
            e_ptr = chunk["edge_ptr"][et]
            e0, e1 = int(e_ptr[s_i]), int(e_ptr[s_i + 1])
            if e1 > e0:
                edge_idx_parts[et].append(chunk["edge_index"][et][:, e0:e1].long() + node_offset)
                edge_attr_parts[et].append(chunk["edge_attr"][et][e0:e1].float())

        if has_pairs:
            p_ptr = chunk["pair_ptr"]
            p0, p1 = int(p_ptr[s_i]), int(p_ptr[s_i + 1])
            if p1 > p0:
                pair_idx_parts.append(chunk["pair_index"][:, p0:p1].long() + node_offset)
                pair_type_parts.append(chunk["pair_type"][p0:p1])
                pair_margin_parts.append(chunk["pair_margin"][p0:p1].float())

        node_offset += n_s

    if not row_parts:
        raise ValueError("collate_snapshot_batch received zero non-empty snapshots")
    row_idx = torch.cat(row_parts, dim=0).long()

    if isinstance(stores, tuple):
        assert feat_side_all is not None
        side = torch.cat(side_parts, dim=0)
        s0, s1 = stores
        m0 = side == 0
        m1 = ~m0
        r0 = row_idx[m0]
        r1 = row_idx[m1]
        n_tot = len(row_idx)
        x_num = torch.empty((n_tot, s0.x_num.shape[1]), dtype=torch.float32)
        x_mask = torch.empty((n_tot, s0.x_mask.shape[1]), dtype=torch.float32)
        x_cat = torch.empty((n_tot, s0.x_cat.shape[1]), dtype=torch.int64)
        h_arr = torch.empty((n_tot,), dtype=torch.float32)
        x_num[m0], x_num[m1] = s0.x_num[r0], s1.x_num[r1]
        x_mask[m0], x_mask[m1] = s0.x_mask[r0], s1.x_mask[r1]
        x_cat[m0], x_cat[m1] = s0.x_cat[r0], s1.x_cat[r1]
        h_arr[m0], h_arr[m1] = s0.h_arr_min[r0], s1.h_arr_min[r1]

        prior_logits = None
        prior_logit_cancel = None
        prior_extra = None
        if s0.prior_logits is not None and s1.prior_logits is not None:
            prior_logits = torch.empty((n_tot, NUM_BINS), dtype=torch.float32)
            prior_logits[m0], prior_logits[m1] = s0.prior_logits[r0], s1.prior_logits[r1]
        if s0.prior_logit_cancel is not None and s1.prior_logit_cancel is not None:
            prior_logit_cancel = torch.empty((n_tot,), dtype=torch.float32)
            prior_logit_cancel[m0], prior_logit_cancel[m1] = s0.prior_logit_cancel[r0], s1.prior_logit_cancel[r1]
        if s0.prior_extra is not None and s1.prior_extra is not None:
            prior_extra = torch.empty((n_tot, s0.prior_extra.shape[1]), dtype=torch.float32)
            prior_extra[m0], prior_extra[m1] = s0.prior_extra[r0], s1.prior_extra[r1]
        y_delay = y_bin = y_canceled = sample_weight = None
    else:
        x_num = stores.x_num[row_idx]
        x_mask = stores.x_mask[row_idx]
        x_cat = stores.x_cat[row_idx]
        h_arr = stores.h_arr_min[row_idx]
        prior_logits = stores.prior_logits[row_idx] if stores.prior_logits is not None else None
        prior_logit_cancel = stores.prior_logit_cancel[row_idx] if stores.prior_logit_cancel is not None else None
        prior_extra = stores.prior_extra[row_idx] if stores.prior_extra is not None else None
        y_delay = stores.y_delay[row_idx] if stores.y_delay is not None else None
        y_bin = stores.y_bin[row_idx] if stores.y_bin is not None else None
        y_canceled = stores.y_canceled[row_idx] if stores.y_canceled is not None else None
        sample_weight = stores.sample_weight[row_idx] if stores.sample_weight is not None else None

    dev = torch.device(device)
    use_pin = (dev.type == "cuda") if pin_memory is None else bool(pin_memory and dev.type == "cuda")

    def _to_dev(t: torch.Tensor) -> torch.Tensor:
        if use_pin:
            return t.pin_memory().to(dev, non_blocking=True)
        return t.to(dev)

    edge_index: dict[str, torch.Tensor] = {}
    edge_attr: dict[str, torch.Tensor] = {}
    for et in EDGE_TYPES:
        if edge_idx_parts[et]:
            edge_index[et] = _to_dev(torch.cat(edge_idx_parts[et], dim=1))
            edge_attr[et] = _to_dev(torch.cat(edge_attr_parts[et], dim=0))
        else:
            edge_index[et] = torch.zeros((2, 0), dtype=torch.long, device=dev)
            edge_attr[et] = torch.zeros((0, EDGE_ATTR_DIMS[et]), dtype=torch.float32, device=dev)

    batch: dict[str, Any] = {
        "n_nodes": int(x_num.shape[0]),
        "row_idx": row_idx,
        "x_num": _to_dev(x_num),
        "x_mask": _to_dev(x_mask),
        "x_cat": _to_dev(x_cat),
        "h_arr_min": _to_dev(h_arr),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "prior_logits": _to_dev(prior_logits) if prior_logits is not None else None,
        "prior_logit_cancel": _to_dev(prior_logit_cancel) if prior_logit_cancel is not None else None,
        "prior_extra": _to_dev(prior_extra) if prior_extra is not None else None,
        "y_delay": _to_dev(y_delay) if y_delay is not None else None,
        "y_bin": _to_dev(y_bin) if y_bin is not None else None,
        "y_canceled": _to_dev(y_canceled) if y_canceled is not None else None,
        "sample_weight": _to_dev(sample_weight) if sample_weight is not None else None,
    }
    if pair_idx_parts:
        batch["pair_index"] = _to_dev(torch.cat(pair_idx_parts, dim=1))
        batch["pair_type"] = _to_dev(torch.cat(pair_type_parts, dim=0))
        batch["pair_margin"] = _to_dev(torch.cat(pair_margin_parts, dim=0))
    else:
        batch["pair_index"] = torch.zeros((2, 0), dtype=torch.long, device=dev)
    return batch


# ---------------------------------------------------------------------------
# Het-ST-GATv2 Model Architecture (Pure PyTorch, MPS-Native)
# ---------------------------------------------------------------------------


class FourierHorizonEncoding(nn.Module):
    """Log-spaced sinusoidal horizon encoding for h_arr_min in [0, 360] min."""

    def __init__(self, n_freqs: int = 8, out_dim: int = 16) -> None:
        super().__init__()
        periods = torch.logspace(math.log10(5.0), math.log10(360.0), steps=n_freqs)
        self.register_buffer("freqs", (2.0 * math.pi) / periods)
        self.proj = nn.Linear(2 * n_freqs, out_dim)

    def forward(self, h_arr_min: torch.Tensor) -> torch.Tensor:
        h = h_arr_min.clamp(0.0, 360.0).unsqueeze(-1)
        angles = h * self.freqs
        enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return F.silu(self.proj(enc))


class HeteroGATv2Block(nn.Module):
    """Typed multi-head GATv2 message passing + gated edge-type fusion + residual SwiGLU."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.1,
        d_ff: int = 256,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.q_proj = nn.ModuleDict()
        self.k_proj = nn.ModuleDict()
        self.v_proj = nn.ModuleDict()
        self.e_proj = nn.ModuleDict()
        self.o_proj = nn.ModuleDict()
        self.attn_vec = nn.ParameterDict()

        for et, d_e in EDGE_ATTR_DIMS.items():
            self.q_proj[et] = nn.Linear(d_model, d_model, bias=False)
            self.k_proj[et] = nn.Linear(d_model, d_model, bias=False)
            self.v_proj[et] = nn.Linear(d_model, d_model, bias=False)
            self.e_proj[et] = nn.Linear(d_e, d_model, bias=True)
            self.o_proj[et] = nn.Linear(d_model, d_model, bias=False)
            self.register_buffer(
                f"edge_scale_{et}",
                torch.tensor(EDGE_ATTR_SCALES[et], dtype=torch.float32),
            )
            vec = nn.Parameter(torch.empty(n_heads, self.d_head))
            nn.init.xavier_uniform_(vec.unsqueeze(0))
            self.attn_vec[et] = vec

        self.type_gate = nn.Linear(d_model, len(EDGE_TYPES))
        self.self_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # SwiGLU FFN
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def _typed_gatv2_agg(
        self,
        et: str,
        h_norm: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = h_norm.shape[0]
        n_edges = edge_index.shape[1]
        if n_edges == 0:
            return torch.zeros_like(h_norm)

        h, d_h = self.n_heads, self.d_head
        src = edge_index[0]
        dst = edge_index[1]

        q = self.q_proj[et](h_norm).view(n_nodes, h, d_h)
        k = self.k_proj[et](h_norm).view(n_nodes, h, d_h)
        v = self.v_proj[et](h_norm).view(n_nodes, h, d_h)
        e_scale = getattr(self, f"edge_scale_{et}")
        ea_scaled = (edge_attr / e_scale).clamp(-10.0, 10.0)
        e_emb = self.e_proj[et](ea_scaled).view(n_edges, h, d_h)

        z = F.leaky_relu(q[dst] + k[src] + e_emb, negative_slope=0.2)
        attn_logit = (z * self.attn_vec[et]).sum(dim=-1).float()  # [E, H] float32 for bf16 safety

        # Numerically stabilized per-destination softmax using pure MPS/CUDA-safe index_reduce_ + index_add_
        max_dst = torch.full((n_nodes, h), -1e9, device=h_norm.device, dtype=torch.float32)
        with torch.no_grad():
            max_dst.index_reduce_(0, dst, attn_logit.detach(), "amax", include_self=True)
        w = torch.exp((attn_logit - max_dst[dst]).clamp(max=20.0))
        denom = torch.zeros((n_nodes, h), device=h_norm.device, dtype=torch.float32)
        denom.index_add_(0, dst, w)
        alpha = self.attn_drop(w / (denom[dst] + 1e-6)).to(v.dtype)

        msg = torch.zeros((n_nodes, h, d_h), device=h_norm.device, dtype=v.dtype)
        msg.index_add_(0, dst, alpha.unsqueeze(-1) * v[src])
        return self.o_proj[et](msg.reshape(n_nodes, self.d_model))

    def forward(
        self,
        h: torch.Tensor,
        edge_index_dict: dict[str, torch.Tensor],
        edge_attr_dict: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        h_norm = self.norm1(h)
        gates = F.softmax(self.type_gate(h_norm), dim=-1)  # [N, 4]

        agg = self.self_proj(h_norm)
        for t_idx, et in enumerate(EDGE_TYPES):
            msg_et = self._typed_gatv2_agg(et, h_norm, edge_index_dict[et], edge_attr_dict[et])
            agg = agg + gates[:, t_idx : t_idx + 1] * msg_et

        h = h + self.resid_drop(agg)

        h_n2 = self.norm2(h)
        ff = self.w_down(F.silu(self.w_gate(h_n2)) * self.w_up(h_n2))
        return h + self.resid_drop(ff)


class HetSTGATv2(nn.Module):
    """Heterogeneous Spatio-Temporal GATv2 for Rail Delay PMFs & Scenario Factor Loadings."""

    def __init__(
        self,
        n_num_features: int = 110,
        n_mask_features: int = 12,
        n_cat_vocab: int = 6,
        n_owner_vocab: int = 253,
        n_tod_vocab: int = 5,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        factor_dim: int = 16,
        n_bins: int = NUM_BINS,
        n_prior_extra: int = 0,
        dropout: float = 0.1,
        max_factor_norm: float = 0.98,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_bins = n_bins
        self.n_prior_extra = n_prior_extra
        self.factor_dim = factor_dim
        self.max_factor_norm = max_factor_norm

        # Categorical & Horizon embeddings
        self.emb_cat = nn.Embedding(n_cat_vocab + 1, 8)
        self.emb_owner = nn.Embedding(n_owner_vocab + 8, 16)
        self.emb_tod = nn.Embedding(n_tod_vocab + 1, 4)
        self.horizon_enc = FourierHorizonEncoding(n_freqs=8, out_dim=16)

        # Continuous + missingness + optional GBDT prior (20 logits + 1 cancel logit + prior_extra + 1 has_prior)
        in_num_dim = n_num_features + n_mask_features + n_bins + 2 + n_prior_extra
        self.num_proj = nn.Linear(in_num_dim, d_model)
        enc_in_dim = d_model + 8 + 16 + 4 + 16
        self.input_mlp = nn.Sequential(
            nn.Linear(enc_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList(
            [
                HeteroGATv2Block(d_model=d_model, n_heads=n_heads, dropout=dropout, d_ff=d_ff)
                for _ in range(n_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(d_model)

        # Marginal residual head (small init on final layer so prior residual starts near 0)
        self.marginal_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.delay_head = nn.Linear(d_model, n_bins)
        self.cancel_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.delay_head.weight, std=1e-3)
        nn.init.zeros_(self.delay_head.bias)
        nn.init.normal_(self.cancel_head.weight, std=1e-3)
        nn.init.zeros_(self.cancel_head.bias)

        # Low-rank scenario factor loading head L_e in R^16, ||L_e||_2 <= 0.98
        self.factor_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, factor_dim),
        )

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
        h_arr_min: torch.Tensor,
        edge_index_dict: dict[str, torch.Tensor],
        edge_attr_dict: dict[str, torch.Tensor],
        prior_logits: torch.Tensor | None = None,
        prior_logit_cancel: torch.Tensor | None = None,
        prior_extra: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n = x_num.shape[0]
        # Outlier protection on standardized numeric features ([-10, 10] z-score clamp)
        x_num = x_num.clamp(-10.0, 10.0)
        has_any_prior = prior_logits is not None or prior_logit_cancel is not None
        has_prior = (
            torch.ones((n, 1), device=x_num.device, dtype=x_num.dtype)
            if has_any_prior
            else torch.zeros((n, 1), device=x_num.device, dtype=x_num.dtype)
        )
        # Scale down logits moderately for input encoding stability
        p_log_in = (
            prior_logits.clamp(-15.0, 15.0) * 0.1
            if prior_logits is not None
            else torch.zeros((n, self.n_bins), device=x_num.device, dtype=x_num.dtype)
        )
        p_can_in = (
            prior_logit_cancel.unsqueeze(-1).clamp(-15.0, 15.0) * 0.1
            if prior_logit_cancel is not None
            else torch.zeros((n, 1), device=x_num.device, dtype=x_num.dtype)
        )

        if self.n_prior_extra > 0:
            p_ext_in = (
                prior_extra.clamp(-10.0, 10.0)
                if (has_any_prior and prior_extra is not None)
                else torch.zeros((n, self.n_prior_extra), device=x_num.device, dtype=x_num.dtype)
            )
            num_in = torch.cat([x_num, x_mask, p_log_in, p_can_in, p_ext_in, has_prior], dim=-1)
        else:
            num_in = torch.cat([x_num, x_mask, p_log_in, p_can_in, has_prior], dim=-1)
        h_num = F.silu(self.num_proj(num_in))

        e_cat = self.emb_cat(x_cat[:, 0])
        e_own = self.emb_owner(x_cat[:, 1])
        e_tod = self.emb_tod(x_cat[:, 2])
        e_hor = self.horizon_enc(h_arr_min)

        h = self.input_mlp(torch.cat([h_num, e_cat, e_own, e_tod, e_hor], dim=-1))

        for blk in self.blocks:
            h = blk(h, edge_index_dict, edge_attr_dict)

        h_out = self.norm_out(h)
        h_marg = self.marginal_mlp(h_out)
        delta_logits = self.delay_head(h_marg)
        delta_logit_cancel = self.cancel_head(h_marg).squeeze(-1)

        if prior_logits is not None:
            logits = prior_logits + delta_logits
        else:
            logits = delta_logits

        if prior_logit_cancel is not None:
            logit_cancel = prior_logit_cancel + delta_logit_cancel
        else:
            logit_cancel = delta_logit_cancel

        # Smooth open-ball projection: ||L_e||_2 <= max_factor_norm (strictly < 0.98)
        raw_l = self.factor_head(h_out)
        l_norm = torch.sqrt((raw_l * raw_l).sum(dim=-1, keepdim=True) + 1e-8)
        L = raw_l * (self.max_factor_norm * torch.tanh(l_norm) / l_norm)

        return {
            "logits": logits,
            "delta_logits": delta_logits,
            "logit_cancel": logit_cancel,
            "delta_logit_cancel": delta_logit_cancel,
            "L": L,
        }


# ---------------------------------------------------------------------------
# Differentiable Proper Scoring + Gaussian-Copula NLL + Variogram Loss
# ---------------------------------------------------------------------------


def resolve_modality_dropout_indices(
    num_cols: Sequence[str],
    nullable_cols: Sequence[str],
    cols_to_drop: frozenset[str] = V6_MODALITY_DROPOUT_COLS,
) -> tuple[list[int], list[int]]:
    """Return `(num_indices, mask_indices)` for v6 message_codes & ris_vel modality dropout."""
    num_idx = [i for i, c in enumerate(num_cols) if str(c) in cols_to_drop]
    mask_idx = [i for i, c in enumerate(nullable_cols) if str(c) in cols_to_drop]
    return num_idx, mask_idx


def apply_v6_modality_dropout(
    x_num: torch.Tensor,
    x_mask: torch.Tensor,
    num_idx: Sequence[int],
    mask_idx: Sequence[int],
    *,
    p: float = 0.5,
    training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly mask `message_codes` & `ris_vel` modalities per row with prob `p` during training.

    Aligns Mobilithek RIS training distribution with live GTFS-RT (where message codes and fine
    RIS velocity updates are absent outside OpenBoards top hubs).
    """
    if not training or p <= 0.0 or (not num_idx and not mask_idx) or x_num.shape[0] == 0:
        return x_num, x_mask
    drop_row = torch.rand((x_num.shape[0], 1), device=x_num.device) < float(p)
    if not torch.any(drop_row):
        return x_num, x_mask
    xn = x_num.clone()
    xm = x_mask.clone()
    if num_idx:
        idx_n = torch.tensor(num_idx, dtype=torch.long, device=x_num.device)
        xn[:, idx_n] = torch.where(drop_row, torch.zeros_like(xn[:, idx_n]), xn[:, idx_n])
    if mask_idx:
        idx_m = torch.tensor(mask_idx, dtype=torch.long, device=x_mask.device)
        xm[:, idx_m] = torch.where(drop_row, torch.ones_like(xm[:, idx_m]), xm[:, idx_m])
    return xn, xm


class HetSTGATLoss(nn.Module):
    """Composite Delay (0.35 CE + 0.65 CRPS) + Cancel BCE + Gaussian-Copula NLL + Variogram + Transfer-Brier Loss."""

    def __init__(
        self,
        ce_weight: float = 0.35,
        crps_weight: float = 0.65,
        cancel_weight: float = 0.5,
        copula_weight: float = 0.15,
        variogram_weight: float = 0.05,
        transfer_brier_weight: float = 0.0,
        variogram_samples: int = 16,
        max_vario_pairs: int = 4096,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.crps_weight = crps_weight
        self.cancel_weight = cancel_weight
        self.copula_weight = copula_weight
        self.variogram_weight = variogram_weight
        self.transfer_brier_weight = transfer_brier_weight
        self.variogram_samples = variogram_samples
        self.max_vario_pairs = max_vario_pairs

        centers = torch.tensor(BIN_CENTERS, dtype=torch.float32)
        diff_mat = torch.abs(centers[:, None] - centers[None, :])
        edges = torch.tensor(FINITE_BIN_EDGES, dtype=torch.float32)
        slacks = torch.tensor([0.0, 3.0, 6.0, 10.0], dtype=torch.float32)
        self.register_buffer("bin_centers", centers)
        self.register_buffer("diff_mat", diff_mat)
        self.register_buffer("bin_edges", edges)
        self.register_buffer("transfer_slacks", slacks)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        y_delay: torch.Tensor,
        y_bin: torch.Tensor,
        y_canceled: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
        pair_index: torch.Tensor | None = None,
        training: bool = True,
    ) -> dict[str, torch.Tensor]:
        logits = out["logits"].float()
        logit_cancel = out["logit_cancel"].float()
        L = out["L"].float()
        dev = logits.device

        if sample_weight is None:
            w = torch.ones_like(y_canceled, dtype=torch.float32)
        else:
            w = sample_weight.float()
        w_all = w / (w.mean() + 1e-6)

        # 1. Cancellation BCE
        loss_cancel = (F.binary_cross_entropy_with_logits(logit_cancel, y_canceled.float(), reduction="none") * w_all).mean()

        # 2. Delay proper scoring (0.35 * Weighted_CE + 0.65 * Weighted_CRPS_disc) on non-canceled
        nc_mask = y_canceled < 0.5
        probs = F.softmax(logits, dim=-1)
        if torch.any(nc_mask):
            logits_nc = logits[nc_mask]
            probs_nc = probs[nc_mask]
            y_b_nc = y_bin[nc_mask].long()
            y_d_nc = y_delay[nc_mask].float()
            w_nc = w[nc_mask]
            w_nc = w_nc / (w_nc.mean() + 1e-6)

            ce_vec = F.cross_entropy(logits_nc, y_b_nc, reduction="none")
            loss_ce = (ce_vec * w_nc).mean()

            term1 = (probs_nc * torch.abs(self.bin_centers[None, :] - y_d_nc[:, None])).sum(dim=-1)
            spread = 0.5 * ((probs_nc @ self.diff_mat) * probs_nc).sum(dim=-1)
            crps_vec = (term1 - spread).clamp_min(0.0)
            loss_crps = (crps_vec * w_nc).mean()

            loss_delay = self.ce_weight * loss_ce + self.crps_weight * loss_crps
        else:
            loss_ce = torch.zeros((), device=dev)
            loss_crps = torch.zeros((), device=dev)
            loss_delay = torch.zeros((), device=dev)

        # 3. Pairwise Gaussian-Copula NLL + Variogram + Transfer-Brier Loss on L_e
        loss_copula = torch.zeros((), device=dev)
        loss_vario = torch.zeros((), device=dev)
        loss_tr_brier = torch.zeros((), device=dev)
        n_valid_pairs = 0

        if pair_index is not None and pair_index.shape[1] > 0:
            p_src = pair_index[0]
            p_dst = pair_index[1]
            valid_p = (y_canceled[p_src] < 0.5) & (y_canceled[p_dst] < 0.5)
            if torch.any(valid_p):
                p_src = p_src[valid_p]
                p_dst = p_dst[valid_p]
                n_valid_pairs = int(p_src.shape[0])

                # Randomized PIT from detached marginal PMFs so dependence head learns cleanly
                probs_det = probs.detach()
                cdf = torch.cumsum(probs_det, dim=-1)
                cdf_lo = torch.cat([torch.zeros_like(cdf[:, :1]), cdf[:, :-1]], dim=-1)
                b_all = y_bin.long().clamp(0, NUM_BINS - 1)
                lo = cdf_lo.gather(1, b_all.unsqueeze(1)).squeeze(1)
                hi = cdf.gather(1, b_all.unsqueeze(1)).squeeze(1)
                eps_pit = torch.rand_like(lo) if training else torch.full_like(lo, 0.5)
                u_pit = (lo + eps_pit * (hi - lo)).clamp(1e-4, 1.0 - 1e-4)
                z_pit = math.sqrt(2.0) * torch.erfinv(2.0 * u_pit - 1.0)

                z1 = z_pit[p_src]
                z2 = z_pit[p_dst]
                rho = (L[p_src] * L[p_dst]).sum(dim=-1)
                one_m_r2 = (1.0 - rho * rho).clamp_min(1e-4)
                loss_copula = (
                    0.5 * torch.log(one_m_r2)
                    + (rho * rho * (z1 * z1 + z2 * z2) - 2.0 * rho * z1 * z2) / (2.0 * one_m_r2)
                ).mean()

                # Differentiable Variogram score (p = 0.5) via reparameterized bivariate normal draws
                if n_valid_pairs > self.max_vario_pairs:
                    sel = torch.randperm(n_valid_pairs, device=dev)[: self.max_vario_pairs]
                    v_src, v_dst = p_src[sel], p_dst[sel]
                    v_rho = rho[sel]
                    v_omr2 = one_m_r2[sel]
                else:
                    v_src, v_dst = p_src, p_dst
                    v_rho = rho
                    v_omr2 = one_m_r2

                nv = int(v_src.shape[0])
                m = self.variogram_samples
                xi1 = torch.randn((nv, m), device=dev)
                xi2 = torch.randn((nv, m), device=dev)
                Z1 = xi1
                Z2 = v_rho.unsqueeze(1) * xi1 + torch.sqrt(v_omr2).unsqueeze(1) * xi2
                inv_sqrt2 = 1.0 / math.sqrt(2.0)
                U1 = (0.5 * (1.0 + torch.erf(Z1 * inv_sqrt2))).clamp(1e-5, 1.0 - 1e-5)
                U2 = (0.5 * (1.0 + torch.erf(Z2 * inv_sqrt2))).clamp(1e-5, 1.0 - 1e-5)

                # Smoothed PMF for variogram CDF inversion so rare/zero bins never cause 1e7 derivative spikes
                probs_v = 0.99 * probs_det + (0.01 / NUM_BINS)
                cdf_v = torch.cumsum(probs_v, dim=-1)
                cdf_v[:, -1] = 1.0
                cdf_v_lo = torch.cat([torch.zeros_like(cdf_v[:, :1]), cdf_v[:, :-1]], dim=-1)
                Y1 = self._invert_pmf_cdf(probs_v[v_src], cdf_v_lo[v_src], cdf_v[v_src], U1)
                Y2 = self._invert_pmf_cdf(probs_v[v_dst], cdf_v_lo[v_dst], cdf_v[v_dst], U2)
                pred_vario = torch.sqrt(torch.abs(Y1 - Y2) + 1e-4).mean(dim=-1)
                emp_vario = torch.sqrt(
                    torch.abs(y_delay[v_src].clamp(-15.0, 240.0) - y_delay[v_dst].clamp(-15.0, 240.0)) + 1e-4
                )
                loss_vario = F.mse_loss(pred_vario, emp_vario)

                # Differentiable multi-slack Transfer-Brier loss directly supervising L_16 dependence
                if self.transfer_brier_weight > 0.0:
                    y_diff_emp = y_delay[v_dst].clamp(-15.0, 240.0) - y_delay[v_src].clamp(-15.0, 240.0)  # (P,)
                    y_diff_sim = Y2 - Y1  # (P, M)
                    # Evaluate across canonical slack thresholds {0, 3, 6, 10} min with smooth tau=1.5m
                    sl = self.transfer_slacks.view(1, 1, -1)  # (1, 1, S)
                    p_catch_sim = torch.sigmoid((y_diff_sim.unsqueeze(-1) + sl) / 1.5).mean(dim=1)  # (P, S)
                    y_catch_emp = ((y_diff_emp.unsqueeze(-1) + self.transfer_slacks.view(1, -1)) >= 0.0).float()
                    loss_tr_brier = F.mse_loss(p_catch_sim, y_catch_emp)

        total = (
            loss_delay
            + self.cancel_weight * loss_cancel
            + self.copula_weight * loss_copula
            + self.variogram_weight * loss_vario
            + self.transfer_brier_weight * loss_tr_brier
        )
        return {
            "loss": total,
            "loss_delay": loss_delay.detach(),
            "loss_ce": loss_ce.detach(),
            "loss_crps": loss_crps.detach(),
            "loss_cancel": loss_cancel.detach(),
            "loss_copula": loss_copula.detach(),
            "loss_vario": loss_vario.detach(),
            "loss_tr_brier": loss_tr_brier.detach(),
            "n_valid_pairs": torch.tensor(n_valid_pairs, device=dev),
        }

    def _invert_pmf_cdf(
        self,
        probs: torch.Tensor,
        cdf_lo: torch.Tensor,
        cdf_hi: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """Piecewise-linear differentiable inversion of 20-bin PMF CDF for quantiles U [P, M]."""
        b = torch.sum(u.unsqueeze(-1) >= cdf_hi.unsqueeze(1), dim=-1).clamp(0, NUM_BINS - 1)
        lo_c = cdf_lo.gather(1, b)
        p_b = probs.gather(1, b).clamp_min(1e-6)
        e_lo = self.bin_edges[:-1][b]
        e_hi = self.bin_edges[1:][b]
        frac = ((u - lo_c) / p_b).clamp(0.0, 1.0)
        return e_lo + frac * (e_hi - e_lo)


# ---------------------------------------------------------------------------
# Inference Helper (Streams Cached Chunks -> Aligned Predictions + Factor L)
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_split_from_cache(
    model: HetSTGATv2,
    split_name: str,
    stores: SplitFeatureStore | tuple[SplitFeatureStore, SplitFeatureStore],
    device: torch.device | str = "mps",
    cache_dir: Path = CACHE_DIR,
    snaps_per_batch: int = 4,
    temperature: float = 1.0,
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Run HetSTGATv2 over all chunks of a cached split, returning row-aligned PMFs, logits, p_cancel, and L_e."""
    model.eval()
    dev = torch.device(device)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    inv_t = 1.0 / max(1e-4, float(temperature))
    with (cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)
    sp_meta = cm["splits"][split_name]

    if split_name in ("transfers_test", "sample_routes_test"):
        if split_name == "sample_routes_test":
            assert len(sp_meta["chunks"]) == 1, "sample_routes_test expected to be single-chunk"
        n_nodes = sp_meta["n_nodes"]
        all_logits = np.empty((n_nodes, NUM_BINS), dtype=np.float32)
        all_pmf = np.empty((n_nodes, NUM_BINS), dtype=np.float32)
        all_lcan = np.empty(n_nodes, dtype=np.float32)
        all_pcan = np.empty(n_nodes, dtype=np.float32)
        all_L = np.empty((n_nodes, model.factor_dim), dtype=np.float32)
        node_cursor = 0
        tr_src_list, tr_dst_list, tr_row_list = [], [], []
        sr_arr_idx = sr_dep_idx = sr_pair_idx = None

        for ch_info in sp_meta["chunks"]:
            ch = torch.load(cache_dir / ch_info["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            step = max(snaps_per_batch, 128) if split_name == "transfers_test" else max(snaps_per_batch, 64)
            local_cursor = 0
            for s0 in range(0, n_snaps, step):
                s1 = min(n_snaps, s0 + step)
                batch = collate_snapshot_batch(ch, list(range(s0, s1)), stores, device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    out = model(
                        batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
                        batch["edge_index"], batch["edge_attr"],
                        batch["prior_logits"], batch["prior_logit_cancel"],
                        prior_extra=batch.get("prior_extra"),
                    )
                bn = batch["n_nodes"]
                sl = slice(node_cursor + local_cursor, node_cursor + local_cursor + bn)
                all_logits[sl] = out["logits"].float().cpu().numpy()
                all_pmf[sl] = F.softmax(out["logits"].float() * inv_t, dim=-1).cpu().numpy()
                all_lcan[sl] = out["logit_cancel"].float().cpu().numpy()
                all_pcan[sl] = torch.sigmoid(out["logit_cancel"].float()).cpu().numpy()
                all_L[sl] = out["L"].float().cpu().numpy()
                local_cursor += bn

            if split_name == "transfers_test":
                np_ptr = ch["node_ptr"].numpy()
                p_ptr = ch["pair_ptr"].numpy()
                pi = ch["pair_index"].numpy()
                for s in range(n_snaps):
                    p0, p1 = int(p_ptr[s]), int(p_ptr[s + 1])
                    if p1 > p0:
                        off = node_cursor + int(np_ptr[s])
                        tr_src_list.append(pi[0, p0:p1] + off)
                        tr_dst_list.append(pi[1, p0:p1] + off)
                tr_row_list.append(ch["pair_row_idx"].numpy())
            else:
                sr_arr_idx = ch["sr_arr_global_idx"].numpy()
                sr_dep_idx = ch["sr_dep_global_idx"].numpy()
                sr_pair_idx = ch["sr_transfer_pair_global"].numpy()

            node_cursor += int(ch["n_nodes"])

        if split_name == "transfers_test":
            n_pairs = sp_meta["n_pairs"]
            logits_A = np.empty((n_pairs, NUM_BINS), dtype=np.float32)
            logits_B = np.empty((n_pairs, NUM_BINS), dtype=np.float32)
            pmf_A = np.empty((n_pairs, NUM_BINS), dtype=np.float32)
            pmf_B = np.empty((n_pairs, NUM_BINS), dtype=np.float32)
            lcan_A = np.empty(n_pairs, dtype=np.float32)
            lcan_B = np.empty(n_pairs, dtype=np.float32)
            pcan_A = np.empty(n_pairs, dtype=np.float32)
            pcan_B = np.empty(n_pairs, dtype=np.float32)
            L_A = np.empty((n_pairs, model.factor_dim), dtype=np.float32)
            L_B = np.empty((n_pairs, model.factor_dim), dtype=np.float32)
            src_g = np.concatenate(tr_src_list)
            dst_g = np.concatenate(tr_dst_list)
            row_g = np.concatenate(tr_row_list)
            logits_A[row_g] = all_logits[src_g]
            logits_B[row_g] = all_logits[dst_g]
            pmf_A[row_g] = all_pmf[src_g]
            pmf_B[row_g] = all_pmf[dst_g]
            lcan_A[row_g] = all_lcan[src_g]
            lcan_B[row_g] = all_lcan[dst_g]
            pcan_A[row_g] = all_pcan[src_g]
            pcan_B[row_g] = all_pcan[dst_g]
            L_A[row_g] = all_L[src_g]
            L_B[row_g] = all_L[dst_g]
            return {
                "logits_A": logits_A, "logits_B": logits_B,
                "pmf_A": pmf_A, "pmf_B": pmf_B,
                "logit_cancel_A": lcan_A, "logit_cancel_B": lcan_B,
                "p_cancel_A": pcan_A, "p_cancel_B": pcan_B,
                "L_A": L_A, "L_B": L_B,
            }

        assert sr_arr_idx is not None and sr_dep_idx is not None and sr_pair_idx is not None
        return {
            "logits_arr": all_logits[sr_arr_idx],
            "logits_dep": all_logits[sr_dep_idx],
            "pmf_arr": all_pmf[sr_arr_idx],
            "pmf_dep": all_pmf[sr_dep_idx],
            "logit_cancel_arr": all_lcan[sr_arr_idx],
            "logit_cancel_dep": all_lcan[sr_dep_idx],
            "p_cancel_arr": all_pcan[sr_arr_idx],
            "p_cancel_dep": all_pcan[sr_dep_idx],
            "L_arr": all_L[sr_arr_idx],
            "L_dep": all_L[sr_dep_idx],
        }

    # Single-leg split
    assert isinstance(stores, SplitFeatureStore)
    n_rows = int(stores.x_num.shape[0])
    out_pmf = np.empty((n_rows, NUM_BINS), dtype=np.float32)
    out_logits = np.empty((n_rows, NUM_BINS), dtype=np.float32)
    out_lcan = np.empty(n_rows, dtype=np.float32)
    out_pcan = np.empty(n_rows, dtype=np.float32)
    out_L = np.empty((n_rows, model.factor_dim), dtype=np.float32)

    for ch_info in sp_meta["chunks"]:
        ch = torch.load(cache_dir / ch_info["file"], map_location="cpu", weights_only=True)
        n_snaps = int(ch["n_snaps"])
        for s0 in range(0, n_snaps, snaps_per_batch):
            s1 = min(n_snaps, s0 + snaps_per_batch)
            batch = collate_snapshot_batch(ch, list(range(s0, s1)), stores, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(
                    batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
                    batch["edge_index"], batch["edge_attr"],
                    batch["prior_logits"], batch["prior_logit_cancel"],
                    prior_extra=batch.get("prior_extra"),
                )
            r_np = batch["row_idx"].numpy()
            out_logits[r_np] = out["logits"].float().cpu().numpy()
            out_pmf[r_np] = F.softmax(out["logits"].float() * inv_t, dim=-1).cpu().numpy()
            out_lcan[r_np] = out["logit_cancel"].float().cpu().numpy()
            out_pcan[r_np] = torch.sigmoid(out["logit_cancel"].float()).cpu().numpy()
            out_L[r_np] = out["L"].float().cpu().numpy()

    return {"pmf": out_pmf, "logits": out_logits, "logit_cancel": out_lcan, "p_cancel": out_pcan, "L": out_L}


# ---------------------------------------------------------------------------
# Apple Silicon MPS Smoke Test
# ---------------------------------------------------------------------------


def run_mps_smoke_test(cache_dir: Path = CACHE_DIR, n_steps: int = 10, device_arg: str = "auto") -> dict[str, Any]:
    """Load mini-batches from gnn_cache/ and run 10 forward+backward AdamW steps."""
    device = resolve_device(device_arg)
    amp_enabled = device.type == "cuda"
    torch.manual_seed(42)

    with (cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(cache_dir)

    chunk_file = cache_dir / cm["splits"]["train"]["chunks"][0]["file"]
    ch = torch.load(chunk_file, map_location="cpu", weights_only=True)

    # Load only the rows touched by the first 4 snapshots in chunk 0 for a super-fast smoke test
    n_test_snaps = min(4, int(ch["n_snaps"]))
    snap_indices = list(range(n_test_snaps))

    # Load full train store or slice-only minimal store? Load full train feature store to also verify full-scale speed!
    t_load = time.time()
    store = prepare_split_feature_store("train", scaler, include_targets=True)
    # Also attach synthetic GBDT priors on a copy to verify residual prior path
    n_train = int(store.x_num.shape[0])
    prior_logits_syn = torch.randn((n_train, NUM_BINS), dtype=torch.float32) * 0.2
    prior_can_syn = torch.full((n_train,), -3.0, dtype=torch.float32)
    store_with_prior = SplitFeatureStore(
        x_num=store.x_num,
        x_mask=store.x_mask,
        x_cat=store.x_cat,
        h_arr_min=store.h_arr_min,
        prior_logits=prior_logits_syn,
        prior_logit_cancel=prior_can_syn,
        y_delay=store.y_delay,
        y_bin=store.y_bin,
        y_canceled=store.y_canceled,
        sample_weight=store.sample_weight,
    )
    load_s = time.time() - t_load

    model = HetSTGATv2(
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_cat_vocab=len(scaler["cat_vocab"]),
        n_owner_vocab=len(scaler["owner_vocab"]),
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=256,
        factor_dim=16,
    ).to(device)
    criterion = HetSTGATLoss().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert 800_000 <= n_params <= 1_500_000, f"Param count {n_params:,} outside [0.8M, 1.5M]!"

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Collate mini-batch of 2 snapshots (~10k nodes) -> run 10 steps on MPS
    batch_snaps = snap_indices[:2] if n_test_snaps >= 2 else snap_indices
    batch = collate_snapshot_batch(ch, batch_snaps, store_with_prior, device=device)

    # Warmup 1 step (shader compilation)
    model.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        out_w = model(
            batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
            batch["edge_index"], batch["edge_attr"],
            batch["prior_logits"], batch["prior_logit_cancel"],
        )
        loss_w = criterion(
            out_w, batch["y_delay"], batch["y_bin"], batch["y_canceled"],
            batch["sample_weight"], batch["pair_index"], training=True,
        )
    loss_w["loss"].backward()
    optimizer.zero_grad(set_to_none=True)
    device_synchronize(device)

    losses: list[float] = []
    step_ms: list[float] = []
    max_l_norm = 0.0

    for step in range(n_steps):
        device_synchronize(device)
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(
                batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
                batch["edge_index"], batch["edge_attr"],
                batch["prior_logits"], batch["prior_logit_cancel"],
            )
            res = criterion(
                out, batch["y_delay"], batch["y_bin"], batch["y_canceled"],
                batch["sample_weight"], batch["pair_index"], training=True,
            )
        loss = res["loss"]
        loss.backward()

        # Assert zero NaNs/Infs in outputs and all gradients
        assert torch.isfinite(loss).all(), f"Non-finite loss at step {step}"
        assert torch.isfinite(out["logits"]).all(), f"Non-finite logits at step {step}"
        assert torch.isfinite(out["logit_cancel"]).all(), f"Non-finite logit_cancel at step {step}"
        assert torch.isfinite(out["L"]).all(), f"Non-finite L at step {step}"

        l_norms = torch.linalg.vector_norm(out["L"], dim=-1)
        cur_max_l = float(l_norms.max().item())
        max_l_norm = max(max_l_norm, cur_max_l)
        assert cur_max_l <= 0.98 + 1e-6, f"Factor norm exceeded 0.98: {cur_max_l}"

        for pname, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite grad in {pname} at step {step}"

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        device_synchronize(device)
        dt_ms = (time.perf_counter() - ts) * 1000.0
        step_ms.append(dt_ms)
        losses.append(float(loss.item()))
        print(
            f"[smoke step {step + 1:2d}/{n_steps}] loss={losses[-1]:.4f} "
            f"(delay={res['loss_delay'].item():.4f}, ce={res['loss_ce'].item():.4f}, "
            f"crps={res['loss_crps'].item():.4f}, can={res['loss_cancel'].item():.4f}, "
            f"cop={res['loss_copula'].item():.4f}, vario={res['loss_vario'].item():.4f}) | "
            f"max||L||={cur_max_l:.4f} | {dt_ms:.1f} ms",
            flush=True,
        )

    assert losses[-1] < losses[0], f"Loss did not decrease over {n_steps} steps: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Also test no-prior forward pass (pure GNN from scratch) & edge_index=0 safety
    model.eval()
    with torch.no_grad():
        out_np = model(
            batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
            batch["edge_index"], batch["edge_attr"],
            prior_logits=None, prior_logit_cancel=None,
        )
        assert torch.isfinite(out_np["logits"]).all()
        assert torch.isfinite(out_np["L"]).all()
        assert float(torch.linalg.vector_norm(out_np["L"], dim=-1).max().item()) <= 0.98 + 1e-6

        empty_ei = {et: torch.zeros((2, 0), dtype=torch.long, device=device) for et in EDGE_TYPES}
        empty_ea = {et: torch.zeros((0, EDGE_ATTR_DIMS[et]), dtype=torch.float32, device=device) for et in EDGE_TYPES}
        out_empty = model(
            batch["x_num"][:16], batch["x_mask"][:16], batch["x_cat"][:16], batch["h_arr_min"][:16],
            empty_ei, empty_ea,
        )
        assert torch.isfinite(out_empty["logits"]).all()

    summary = {
        "device": str(device),
        "torch_version": torch.__version__,
        "n_params": n_params,
        "batch_nodes": batch["n_nodes"],
        "batch_edges": {et: int(batch["edge_index"][et].shape[1]) for et in EDGE_TYPES},
        "batch_pairs": int(batch["pair_index"].shape[1]),
        "feature_load_sec": round(load_s, 2),
        "loss_step1": round(losses[0], 5),
        "loss_step10": round(losses[-1], 5),
        "max_L_norm": round(max_l_norm, 5),
        "median_ms_per_step": round(float(np.median(step_ms)), 2),
        "mean_ms_per_step": round(float(np.mean(step_ms)), 2),
    }
    print(f"\n[smoke-test PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Het-ST-GATv2 PyTorch CUDA/MPS/CPU Module.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 10-step smoke test on gnn_cache/.")
    parser.add_argument("--steps", type=int, default=10, help="Number of smoke test optimizer steps.")
    parser.add_argument("--cache-dir", "--gnn-cache-dir", dest="cache_dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--features-dir", "--feat-dir", dest="features_dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--blocked-cv", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_mps_smoke_test(cache_dir=args.cache_dir, n_steps=args.steps, device_arg=args.device)
    else:
        print(
            f"HetSTGATv2 module ready (torch={torch.__version__}, cuda={torch.cuda.is_available()}, mps={torch.backends.mps.is_available()}). "
            "Run with --smoke-test to benchmark on gnn_cache/."
        )


if __name__ == "__main__":
    main()
