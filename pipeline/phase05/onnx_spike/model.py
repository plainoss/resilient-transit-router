"""Faithful dummy DF-ST-GSN architecture for Phase 0.5 Spike 2 (ONNX opset-18 + Rust ort).

Architecture blocks:
  - PLR (Periodic Linear-ReLU / Fourier) stem for numeric features + categorical embeddings
  - L layers of DF-ST-GSN block:
      1. Axial Trip-Transformer with explicit RoPE (dynamic T, S)
      2. Factorized Edge-GATv2 over 4 relation types with pluggable aggregation:
           - "scatter_max": index_reduce_('amax') -> ONNX ScatterElements(reduction='max') + add
           - "softcap_add": cap * tanh(logit / cap) -> exp -> ScatterElements(reduction='add') only
           - "padded_reducemax": bounded-degree [N, D_max] Gather -> ReduceMax -> Softmax (zero scatter ops)
      3. SwiGLU FFN
  - Heads (always FP32):
      - Censored Hurdle-MoLN head (M=3 components: w0, w_mix simplex, mu, sigma > 0)
      - Dual-Mode Cancel head (2 logits + fused p_cancel)
      - L_e low-rank factor loading head (dim=16, L2 norm <= 0.98)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AggMode = Literal["scatter_max", "softcap_add", "padded_reducemax"]
PrecisionMode = Literal["fp32", "bf16_mixed", "fp16_mixed"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    n_num_features: int = 128
    n_mask_features: int = 12
    n_edge_features: int = 8
    n_rel_types: int = 4
    n_plr_freqs: int = 8
    n_moln_components: int = 3
    factor_dim: int = 16
    max_factor_norm: float = 0.98
    n_cat_vocab: int = 8
    n_owner_vocab: int = 256
    n_tod_vocab: int = 8
    softcap: float = 15.0


SPECS: dict[str, ModelSpec] = {
    "small": ModelSpec(name="L3_d128", n_layers=3, d_model=128, n_heads=4, d_ff=512),
    "large": ModelSpec(name="L6_d256", n_layers=6, d_model=256, n_heads=8, d_ff=1024),
}


def apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply explicit 1D RoPE to [T, H, S, d_h] tensors using pure ONNX-safe ops."""
    s_len = q.shape[2]
    d_h = q.shape[3]
    half = d_h // 2

    pos = torch.arange(s_len, device=q.device, dtype=torch.float32)  # [S]
    idx = torch.arange(half, device=q.device, dtype=torch.float32)  # [half]
    inv_freq = torch.pow(10000.0, -idx / float(half))  # [half]
    freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0)  # [S, half]
    cos = torch.cos(freqs).view(1, 1, s_len, half).to(q.dtype)
    sin = torch.sin(freqs).view(1, 1, s_len, half).to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class PLRStem(nn.Module):
    """Periodic Linear-ReLU (Fourier) numeric embedding + missingness + categoricals."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(spec.n_num_features, spec.n_plr_freqs) * 0.2)
        plr_dim = spec.n_num_features * spec.n_plr_freqs * 2
        self.plr_proj = nn.Linear(plr_dim, spec.d_model)
        self.emb_cat = nn.Embedding(spec.n_cat_vocab, 8)
        self.emb_owner = nn.Embedding(spec.n_owner_vocab, 16)
        self.emb_tod = nn.Embedding(spec.n_tod_vocab, 4)
        enc_in = spec.d_model + spec.n_mask_features + 8 + 16 + 4
        self.out_mlp = nn.Sequential(
            nn.Linear(enc_in, spec.d_model),
            nn.LayerNorm(spec.d_model),
            nn.SiLU(),
            nn.Linear(spec.d_model, spec.d_model),
        )

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
    ) -> torch.Tensor:
        # Compute trig features in fp32 for stability
        angles = (2.0 * math.pi) * x_num.float().clamp(-10.0, 10.0).unsqueeze(-1) * self.freqs.float()
        plr = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        plr_flat = plr.reshape(x_num.shape[0], -1).to(self.plr_proj.weight.dtype)
        h_num = F.silu(self.plr_proj(plr_flat))

        ec = self.emb_cat(x_cat[:, 0].clamp(0, self.emb_cat.num_embeddings - 1)).to(h_num.dtype)
        eo = self.emb_owner(x_cat[:, 1].clamp(0, self.emb_owner.num_embeddings - 1)).to(h_num.dtype)
        et = self.emb_tod(x_cat[:, 2].clamp(0, self.emb_tod.num_embeddings - 1)).to(h_num.dtype)
        merged = torch.cat([h_num, x_mask.to(h_num.dtype), ec, eo, et], dim=-1)
        return self.out_mlp(merged)


class AxialTripTransformer(nn.Module):
    """Intra-trip multi-head self-attention with RoPE via gather/scatter."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.d_model = spec.d_model
        self.n_heads = spec.n_heads
        self.d_head = spec.d_model // spec.n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.norm = nn.LayerNorm(spec.d_model)
        self.qkv_proj = nn.Linear(spec.d_model, 3 * spec.d_model, bias=False)
        self.o_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        trip_node_idx: torch.Tensor,  # [T, S] int64
        trip_valid: torch.Tensor,     # [T, S] float32 (1=valid, 0=pad)
    ) -> torch.Tensor:
        n_nodes = h.shape[0]
        t_len = trip_node_idx.shape[0]
        s_len = trip_node_idx.shape[1]
        h_n = self.norm(h)

        # Gather flat nodes into [T, S, d]
        seq = h_n[trip_node_idx]  # [T, S, d]
        qkv = self.qkv_proj(seq).view(t_len, s_len, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [T, H, S, d_h]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        q, k = apply_rope(q, k)

        # Explicit attention (exports cleanly across ONNX opset-18 without custom SDPA op)
        attn = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale  # [T, H, S, S]
        valid_mask = trip_valid.float().unsqueeze(1).unsqueeze(2)  # [T, 1, 1, S]
        attn = attn + (1.0 - valid_mask) * (-1e4)
        alpha = F.softmax(attn, dim=-1).to(v.dtype)
        out = torch.matmul(alpha, v)  # [T, H, S, d_h]
        out = out.permute(0, 2, 1, 3).reshape(t_len, s_len, self.d_model)
        out = self.o_proj(out) * trip_valid.unsqueeze(-1).to(out.dtype)

        # Scatter-add back into flat [N, d] (pad slots are already zeroed)
        flat_idx = trip_node_idx.reshape(-1)
        flat_out = out.reshape(-1, self.d_model)
        # Use scatter_add (emits ONNX ScatterElements(reduction='add')) instead of index_add
        # (index_add emits ScatterND(add) with dynamo OR overwriting ScatterElements in legacy!)
        delta = torch.zeros((n_nodes, self.d_model), device=h.device, dtype=torch.float32)
        delta = delta.scatter_add(0, flat_idx.unsqueeze(-1).expand(-1, self.d_model), flat_out.float())
        return h + delta.to(h.dtype)


class FactorizedEdgeGATv2(nn.Module):
    """Unified factorized Edge-GATv2 with pluggable scatter/aggregation formulation."""

    def __init__(self, spec: ModelSpec, agg_mode: AggMode) -> None:
        super().__init__()
        self.agg_mode = agg_mode
        self.d_model = spec.d_model
        self.n_heads = spec.n_heads
        self.d_head = spec.d_model // spec.n_heads
        self.softcap = spec.softcap

        self.norm = nn.LayerNorm(spec.d_model)
        self.q_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
        self.k_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
        self.v_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
        self.e_proj = nn.Linear(spec.n_edge_features, spec.d_model, bias=True)
        self.rel_emb = nn.Embedding(spec.n_rel_types, spec.d_model)
        self.attn_vec = nn.Parameter(torch.randn(1, spec.n_heads, self.d_head) * 0.05)
        self.o_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)

    def _forward_coo(
        self,
        h: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_type: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = h.shape[0]
        n_edges = edge_src.shape[0]
        hh, d_h = self.n_heads, self.d_head

        h_n = self.norm(h)
        q = self.q_proj(h_n).view(n_nodes, hh, d_h)
        k = self.k_proj(h_n).view(n_nodes, hh, d_h)
        v = self.v_proj(h_n).view(n_nodes, hh, d_h)
        e_emb = (
            self.e_proj(edge_attr.to(h_n.dtype))
            + self.rel_emb(edge_type.clamp(0, self.rel_emb.num_embeddings - 1)).to(h_n.dtype)
        ).view(n_edges, hh, d_h)

        z = F.leaky_relu(q[edge_dst] + k[edge_src] + e_emb, negative_slope=0.2)
        attn_logit = (z.float() * self.attn_vec.float()).sum(dim=-1)  # [E, H] fp32

        idx_h = edge_dst.unsqueeze(-1).expand(-1, hh)
        if self.agg_mode == "scatter_max":
            # Use scatter_reduce('amax') (NOT index_reduce!) so ONNX opset-18 emits
            # ScatterElements(axis=0, reduction='max') cleanly in both dynamo and legacy exporters.
            max_dst = torch.full((n_nodes, hh), -1e9, device=h.device, dtype=torch.float32)
            max_dst = max_dst.scatter_reduce(0, idx_h, attn_logit, reduce="amax", include_self=True)
            w = torch.exp((attn_logit - max_dst[edge_dst]).clamp(-30.0, 20.0))
        elif self.agg_mode == "softcap_add":
            # Overflow-safe soft-capped logits -> ONLY ScatterElements(reduction='add')
            capped = self.softcap * torch.tanh(attn_logit / self.softcap)
            w = torch.exp(capped)
        else:
            raise ValueError(f"Unexpected COO agg_mode={self.agg_mode}")

        # Keep scatter_add accumulations in FP32 so CPU/GPU EPs never fail on FP16 ScatterElements
        denom = torch.zeros((n_nodes, hh), device=h.device, dtype=torch.float32)
        denom = denom.scatter_add(0, idx_h, w)
        alpha = (w / (denom[edge_dst] + 1e-6)).unsqueeze(-1)  # [E, H, 1] fp32

        msg_in = (alpha * v[edge_src].float()).reshape(n_edges, self.d_model)
        idx_d = edge_dst.unsqueeze(-1).expand(-1, self.d_model)
        msg = torch.zeros((n_nodes, self.d_model), device=h.device, dtype=torch.float32)
        msg = msg.scatter_add(0, idx_d, msg_in)
        return h + self.o_proj(msg.to(h.dtype))

    def _forward_padded(
        self,
        h: torch.Tensor,
        nbr_src: torch.Tensor,   # [N, D] int64
        nbr_type: torch.Tensor,  # [N, D] int64
        nbr_attr: torch.Tensor,  # [N, D, F_e] float32
        nbr_mask: torch.Tensor,  # [N, D] float32
    ) -> torch.Tensor:
        n_nodes = h.shape[0]
        d_max = nbr_src.shape[1]
        hh, d_h = self.n_heads, self.d_head

        h_n = self.norm(h)
        q = self.q_proj(h_n).view(n_nodes, 1, hh, d_h)
        k_all = self.k_proj(h_n).view(n_nodes, hh, d_h)
        v_all = self.v_proj(h_n).view(n_nodes, hh, d_h)

        k_nbr = k_all[nbr_src]  # [N, D, H, d_h]
        v_nbr = v_all[nbr_src]
        e_emb = (
            self.e_proj(nbr_attr.to(h_n.dtype))
            + self.rel_emb(nbr_type.clamp(0, self.rel_emb.num_embeddings - 1)).to(h_n.dtype)
        ).view(n_nodes, d_max, hh, d_h)

        z = F.leaky_relu(q + k_nbr + e_emb, negative_slope=0.2)
        attn_logit = (z.float() * self.attn_vec.float().unsqueeze(1)).sum(dim=-1)  # [N, D, H]
        mask = nbr_mask.float().unsqueeze(-1)  # [N, D, 1]
        attn_logit = attn_logit + (1.0 - mask) * (-1e4)
        # Pure ReduceMax + Softmax (zero scatter ops!)
        alpha = F.softmax(attn_logit, dim=1) * mask
        msg = (alpha.to(v_nbr.dtype).unsqueeze(-1) * v_nbr).sum(dim=1)  # [N, H, d_h]
        return h + self.o_proj(msg.reshape(n_nodes, self.d_model)).to(h.dtype)

    def forward(self, h: torch.Tensor, *edge_args: torch.Tensor) -> torch.Tensor:
        if self.agg_mode == "padded_reducemax":
            return self._forward_padded(h, *edge_args)
        return self._forward_coo(h, *edge_args)


class SwiGLUFFN(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(spec.d_model)
        self.w_gate = nn.Linear(spec.d_model, spec.d_ff, bias=False)
        self.w_up = nn.Linear(spec.d_model, spec.d_ff, bias=False)
        self.w_down = nn.Linear(spec.d_ff, spec.d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        return h + self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class DFSTGSNBlock(nn.Module):
    def __init__(self, spec: ModelSpec, agg_mode: AggMode) -> None:
        super().__init__()
        self.trip_attn = AxialTripTransformer(spec)
        self.edge_gat = FactorizedEdgeGATv2(spec, agg_mode=agg_mode)
        self.ffn = SwiGLUFFN(spec)

    def forward(
        self,
        h: torch.Tensor,
        trip_node_idx: torch.Tensor,
        trip_valid: torch.Tensor,
        *edge_args: torch.Tensor,
    ) -> torch.Tensor:
        h = self.trip_attn(h, trip_node_idx, trip_valid)
        h = self.edge_gat(h, *edge_args)
        return self.ffn(h)


class DFSTGSN(nn.Module):
    """Full dummy DF-ST-GSN with PLR stem, L blocks, Hurdle-MoLN + Dual-Cancel + Factor heads."""

    def __init__(
        self,
        spec: ModelSpec,
        agg_mode: AggMode = "scatter_max",
        precision: PrecisionMode = "fp32",
    ) -> None:
        super().__init__()
        self.spec = spec
        self.agg_mode = agg_mode
        self.precision = precision

        self.stem = PLRStem(spec)
        self.blocks = nn.ModuleList([DFSTGSNBlock(spec, agg_mode=agg_mode) for _ in range(spec.n_layers)])
        self.norm_out = nn.LayerNorm(spec.d_model)

        m = spec.n_moln_components
        # Heads stay FP32
        self.delay_mlp = nn.Sequential(nn.Linear(spec.d_model, spec.d_model), nn.SiLU())
        self.moln_head = nn.Linear(spec.d_model, 1 + 3 * m)  # w0_logit, w_mix_logits, mu, sigma_raw
        self.cancel_head = nn.Linear(spec.d_model, 2)        # [operational, administrative]
        self.factor_head = nn.Sequential(
            nn.Linear(spec.d_model, spec.d_model),
            nn.SiLU(),
            nn.Linear(spec.d_model, spec.factor_dim),
        )

        # Optional mixed-precision body cast
        if precision == "bf16_mixed":
            self.stem.to(torch.bfloat16)
            self.blocks.to(torch.bfloat16)
            self.norm_out.to(torch.bfloat16)
        elif precision == "fp16_mixed":
            self.stem.to(torch.float16)
            self.blocks.to(torch.float16)
            self.norm_out.to(torch.float16)

    def _run_heads(self, h_out: torch.Tensor) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        h_f = h_out.float()
        m = self.spec.n_moln_components
        z = self.delay_mlp(h_f)
        raw_moln = self.moln_head(z)
        w0 = torch.sigmoid(raw_moln[:, 0:1])
        w_mix = F.softmax(raw_moln[:, 1 : 1 + m], dim=-1)
        mu = raw_moln[:, 1 + m : 1 + 2 * m].clamp(-5.0, 6.0)
        sigma = F.softplus(raw_moln[:, 1 + 2 * m : 1 + 3 * m]) + 0.05

        cancel_logits = self.cancel_head(z)
        p_each = torch.sigmoid(cancel_logits)
        p_cancel = 1.0 - (1.0 - p_each[:, 0:1]) * (1.0 - p_each[:, 1:2])

        f_raw = self.factor_head(h_f)
        f_norm = torch.sqrt((f_raw * f_raw).sum(dim=-1, keepdim=True) + 1e-6)
        scale = torch.clamp(f_norm, min=self.spec.max_factor_norm)
        factors = f_raw * (self.spec.max_factor_norm / scale)
        return w0, w_mix, mu, sigma, cancel_logits, p_cancel, factors

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
        trip_node_idx: torch.Tensor,
        trip_valid: torch.Tensor,
        edge_a: torch.Tensor,
        edge_b: torch.Tensor,
        edge_c: torch.Tensor,
        edge_d: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        h = self.stem(x_num, x_mask, x_cat)
        for blk in self.blocks:
            h = blk(h, trip_node_idx, trip_valid, edge_a, edge_b, edge_c, edge_d)
        h_out = self.norm_out(h)
        return self._run_heads(h_out)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate_flops(spec: ModelSpec, n_nodes: int, n_edges: int, trip_len: int = 16, deg_max: int = 10, agg_mode: AggMode = "scatter_max") -> int:
    """Rough forward FLOPs estimate (2 * MACs)."""
    d = spec.d_model
    d_ff = spec.d_ff
    # Stem
    f_stem = 2 * n_nodes * ((spec.n_num_features * spec.n_plr_freqs * 2) * d + (d + 40) * d + d * d)
    # Per block
    n_trips = math.ceil(n_nodes / trip_len)
    f_trip = 2 * n_trips * (trip_len * (4 * d * d) + 2 * trip_len * trip_len * d)
    n_e_eff = n_nodes * deg_max if agg_mode == "padded_reducemax" else n_edges
    f_gat = 2 * (n_nodes * 4 * d * d + n_e_eff * (spec.n_edge_features * d + 2 * d))
    f_ffn = 2 * n_nodes * (3 * d * d_ff)
    # Heads
    f_head = 2 * n_nodes * (d * d + d * (1 + 3 * spec.n_moln_components + 2) + d * d + d * spec.factor_dim)
    return int(f_stem + spec.n_layers * (f_trip + f_gat + f_ffn) + f_head)


def make_synthetic_batch_np(
    n_nodes: int,
    n_edges: int,
    trip_len: int = 16,
    deg_max: int = 10,
    agg_mode: AggMode = "scatter_max",
    seed: int = 42,
    spec: ModelSpec | None = None,
) -> dict[str, np.ndarray]:
    """Generate deterministic NumPy inputs matching ONNX input names."""
    if spec is None:
        spec = SPECS["small"]
    rng = np.random.default_rng(seed)

    x_num = rng.standard_normal((n_nodes, spec.n_num_features), dtype=np.float32)
    x_mask = (rng.random((n_nodes, spec.n_mask_features)) > 0.1).astype(np.float32)
    x_cat = np.stack(
        [
            rng.integers(0, spec.n_cat_vocab, size=n_nodes, dtype=np.int64),
            rng.integers(0, spec.n_owner_vocab, size=n_nodes, dtype=np.int64),
            rng.integers(0, spec.n_tod_vocab, size=n_nodes, dtype=np.int64),
        ],
        axis=1,
    )

    n_trips = math.ceil(n_nodes / trip_len)
    padded_total = n_trips * trip_len
    idx_flat = np.arange(padded_total, dtype=np.int64)
    valid_flat = (idx_flat < n_nodes).astype(np.float32)
    idx_flat = np.minimum(idx_flat, n_nodes - 1)
    trip_node_idx = idx_flat.reshape(n_trips, trip_len)
    trip_valid = valid_flat.reshape(n_trips, trip_len)

    feed: dict[str, np.ndarray] = {
        "x_num": x_num,
        "x_mask": x_mask,
        "x_cat": x_cat,
        "trip_node_idx": trip_node_idx,
        "trip_valid": trip_valid,
    }

    if agg_mode == "padded_reducemax":
        feed["nbr_src"] = rng.integers(0, n_nodes, size=(n_nodes, deg_max), dtype=np.int64)
        feed["nbr_type"] = rng.integers(0, spec.n_rel_types, size=(n_nodes, deg_max), dtype=np.int64)
        feed["nbr_attr"] = rng.standard_normal((n_nodes, deg_max, spec.n_edge_features), dtype=np.float32)
        feed["nbr_mask"] = (rng.random((n_nodes, deg_max)) < min(1.0, (n_edges / max(1, n_nodes)) / deg_max)).astype(np.float32)
        # Ensure at least 1 valid neighbor per node to avoid all-masked softmax edge cases
        feed["nbr_mask"][:, 0] = 1.0
    else:
        feed["edge_src"] = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
        feed["edge_dst"] = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
        feed["edge_type"] = rng.integers(0, spec.n_rel_types, size=n_edges, dtype=np.int64)
        feed["edge_attr"] = rng.standard_normal((n_edges, spec.n_edge_features), dtype=np.float32)

    return feed


def input_names_for(agg_mode: AggMode) -> list[str]:
    base = ["x_num", "x_mask", "x_cat", "trip_node_idx", "trip_valid"]
    if agg_mode == "padded_reducemax":
        return base + ["nbr_src", "nbr_type", "nbr_attr", "nbr_mask"]
    return base + ["edge_src", "edge_dst", "edge_type", "edge_attr"]


OUTPUT_NAMES = ["w0", "w_mix", "mu", "sigma", "cancel_logits", "p_cancel", "factors"]


def feed_to_torch(feed: dict[str, np.ndarray], device: torch.device, agg_mode: AggMode) -> tuple[torch.Tensor, ...]:
    names = input_names_for(agg_mode)
    return tuple(torch.from_numpy(feed[n]).to(device) for n in names)
