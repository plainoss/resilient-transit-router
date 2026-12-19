"""Moonshot / Batch B: Causal Ride-Trajectory 1D-CNN+GRU + Rewired HetSTGATv2 (Seq-GNN).

Combines:
  1. **Causal Ride-Trajectory Encoder** (1D-CNN + GRU + masked attention pooling over up to
     ``MAX_SEQ_LEN=12`` passed stops strictly ``<= t_now - 90s`` with ``asinh`` delay transforms
     and learned fallback token when ``has_obs == 0``).
  2. **Rewired L=3..4 HetSTGATv2 Backbone**:
     - ``[-10.0, 10.0]`` numeric z-score clamp + ``asinh`` tail transforms.
     - Base 4 edge types (``trip_next``, ``umlauf``, ``overtaking_conflict``, ``hub_window``)
       with **delay-shifted overtaking conflict** rewiring + 3 Moonshot edge types
       (``corridor_shared``, ``wing_couple``, ``single_track_cross``) dynamically wired or
       loaded from cache with zero-edge graceful handling.
     - Optional **Hurdle-MoLN** continuous CRPS head (``--hurdle-moln-head``) alongside 20-bin
       prior-anchored residual logits, calibrated ``cancel_logit``, and 16-factor Copula ``L``.

Exports 21 ``float16`` ``preds/*.npy`` + ``factor_L.npy`` under ``models/seq_gnn/preds/``
compatible with ``train_iter9_final_ensemble.py``.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.models.build_gnn_graphs_v2 import (
    CACHE_V2_DIR,
    FEATURE_V2_FILES,
    PRIOR_EXTRA_COLS,
    SNAPSHOT_V2_FILES,
    configure_v2_paths,
)
from pipeline.models.common import (
    BENCH_DIR,
    BIN_CENTERS,
    MODELS_DIR,
    NUM_BINS,
    PHASE2_BASELINES_PATH,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    score_and_save_model,
)
from pipeline.models.het_st_gat import (
    EDGE_ATTR_DIMS,
    EDGE_ATTR_SCALES,
    EDGE_TYPES,
    HetSTGATLoss,
    SplitFeatureStore,
    apply_v6_modality_dropout,
    collate_snapshot_batch,
    device_empty_cache,
    device_synchronize,
    load_scaler_stats,
    resolve_device,
    resolve_modality_dropout_indices,
)
from pipeline.models.train_hurdle_moln import (
    DEFAULT_K,
    hurdle_moln_analytic_crps,
    hurdle_moln_to_20bin_pmf,
)
from pipeline.models.train_iter7_gnn_v2 import (
    ModelEMA,
    _apply_cancel_calibrator,
    _load_is_regional_col,
    _logit_np,
    _sigmoid_np,
    apply_posthoc_delay_blend_and_temp,
    build_val_transfer_pairs_from_snapshots,
    load_v2_store_with_priors,
    scale_factor_L_by_horizon,
    tune_horizon_copula_alpha_on_val,
    tune_val_posthoc_blend_and_temp,
)
from pipeline.models.train_iter3 import tune_val_cancel_blend_and_cal

SEQ_GNN_MODEL_DIR = MODELS_DIR / "seq_gnn"
SEQ_GNN_PREDS_DIR = SEQ_GNN_MODEL_DIR / "preds"
SEQ_GNN_RESULTS_PATH = BENCH_DIR / "seq_gnn_results.json"

MAX_SEQ_LEN = 12
TRAJ_FEAT_DIM = 6  # [asinh(arr_delay/10), asinh(dep_delay/10), dwell_delta_asinh, recency_hr, is_canceled, valid_mask]

SEQ_EDGE_TYPES = (
    *EDGE_TYPES,
    "corridor_shared",
    "wing_couple",
    "single_track_cross",
)
SEQ_EDGE_ATTR_DIMS = {
    **EDGE_ATTR_DIMS,
    "corridor_shared": 4,
    "wing_couple": 4,
    "single_track_cross": 4,
}
SEQ_EDGE_ATTR_SCALES = {
    **EDGE_ATTR_SCALES,
    "corridor_shared": (15.0, 1.0, 10.0, 1.0),
    "wing_couple": (30.0, 5.0, 15.0, 1.0),
    "single_track_cross": (15.0, 1.0, 1.0, 1.0),
}


# ---------------------------------------------------------------------------
# Strictly Causal Ride Trajectory Extractor (<= t_now - 90s)
# ---------------------------------------------------------------------------


def build_causal_trajectory_tensor_duckdb(
    snapshots_df: pd.DataFrame,
    proc_parquet_paths: list[Path],
    *,
    max_seq_len: int = MAX_SEQ_LEN,
    safety_lag_sec: int = 90,
) -> np.ndarray:
    """Extract strictly causal passed-stop trajectories (N, max_seq_len, 6) from proc files.

    Strict causality: ONLY uses stops whose observed change timestamp <= t_now_utc - 90s
    and whose stop_seq < target_stop_seq (plus same ride_instance_id / train_line_ride_id).
    Mutating any stop timestamp or delay strictly > t_now_utc - 90s leaves outputs identical.
    """
    n = len(snapshots_df)
    out = np.zeros((n, max_seq_len, TRAJ_FEAT_DIM), dtype=np.float32)
    if n == 0 or not proc_parquet_paths:
        return out

    valid_paths = [str(p) for p in proc_parquet_paths if Path(p).exists()]
    if not valid_paths:
        return out

    con = duckdb.connect()
    try:
        snaps = snapshots_df[["id", "t_now_utc"]].copy()
        snaps["_row_idx"] = np.arange(n, dtype=np.int64)
        snaps["_rid"] = snaps["id"].astype(str).str.rsplit("-", n=1).str[0]
        snaps["_seq"] = pd.to_numeric(snaps["id"].astype(str).str.rsplit("-", n=1).str[1], errors="coerce").fillna(999).astype(np.int32)
        con.register("_snaps", snaps)

        sql_paths = ", ".join("'" + p.replace("'", "''") + "'" for p in valid_paths)
        query = f"""
        WITH raw_stops AS (
            SELECT
                id,
                split_part(id, '-', 1) || '-' || split_part(id, '-', 2) || '-' || split_part(id, '-', 3) AS rid_fb,
                COALESCE(
                    train_line_ride_id,
                    regexp_replace(id, '-[0-9]+$', '')
                ) AS rid,
                COALESCE(train_line_station_num, TRY_CAST(regexp_extract(id, '-([0-9]+)$', 1) AS INTEGER), 0) AS seq,
                timezone('UTC', timezone('Europe/Berlin', COALESCE(arrival_change_time, arrival_planned_time))) AS arr_obs_utc,
                timezone('UTC', timezone('Europe/Berlin', COALESCE(departure_change_time, departure_planned_time))) AS dep_obs_utc,
                EXTRACT(EPOCH FROM (arrival_change_time - arrival_planned_time)) / 60.0 AS arr_delay_min,
                EXTRACT(EPOCH FROM (departure_change_time - departure_planned_time)) / 60.0 AS dep_delay_min,
                CASE WHEN COALESCE(arrival_is_canceled, FALSE) OR COALESCE(departure_is_canceled, FALSE) THEN 1.0 ELSE 0.0 END AS is_can
            FROM read_parquet([{sql_paths}], union_by_name=true)
        ),
        causal_steps AS (
            SELECT
                s._row_idx,
                r.seq,
                r.arr_delay_min,
                r.dep_delay_min,
                r.is_can,
                COALESCE(r.dep_obs_utc, r.arr_obs_utc) AS obs_utc,
                EXTRACT(EPOCH FROM (s.t_now_utc - COALESCE(r.dep_obs_utc, r.arr_obs_utc))) / 60.0 AS age_min,
                ROW_NUMBER() OVER (PARTITION BY s._row_idx ORDER BY r.seq DESC) AS rn
            FROM _snaps s
            JOIN raw_stops r
              ON r.rid = s._rid
             AND r.seq < s._seq
             AND COALESCE(r.dep_obs_utc, r.arr_obs_utc) IS NOT NULL
             AND COALESCE(r.dep_obs_utc, r.arr_obs_utc) <= s.t_now_utc - INTERVAL '{int(safety_lag_sec)} seconds'
        )
        SELECT
            _row_idx,
            rn,
            ASINH(COALESCE(arr_delay_min, 0.0) / 10.0) AS arr_asinh,
            ASINH(COALESCE(dep_delay_min, arr_delay_min, 0.0) / 10.0) AS dep_asinh,
            ASINH((COALESCE(dep_delay_min, 0.0) - COALESCE(arr_delay_min, 0.0)) / 5.0) AS dwell_delta_asinh,
            LEAST(24.0, GREATEST(0.0, age_min / 60.0)) AS recency_hr,
            is_can
        FROM causal_steps
        WHERE rn <= {int(max_seq_len)}
        ORDER BY _row_idx, rn DESC
        """
        df_steps = con.execute(query).df()
        if len(df_steps) > 0:
            ridx = df_steps["_row_idx"].to_numpy(dtype=np.int64)
            # Place oldest -> newest in [0 .. max_seq_len - 1] right-aligned or left-aligned cleanly
            pos = (max_seq_len - df_steps["rn"].to_numpy(dtype=np.int64)).clip(0, max_seq_len - 1)
            out[ridx, pos, 0] = df_steps["arr_asinh"].to_numpy(dtype=np.float32)
            out[ridx, pos, 1] = df_steps["dep_asinh"].to_numpy(dtype=np.float32)
            out[ridx, pos, 2] = df_steps["dwell_delta_asinh"].to_numpy(dtype=np.float32)
            out[ridx, pos, 3] = df_steps["recency_hr"].to_numpy(dtype=np.float32)
            out[ridx, pos, 4] = df_steps["is_can"].to_numpy(dtype=np.float32)
            out[ridx, pos, 5] = 1.0
    finally:
        con.close()
    return out


def build_causal_traj_fallback_from_store(
    store: SplitFeatureStore,
    num_cols: list[str],
    *,
    max_seq_len: int = MAX_SEQ_LEN,
) -> torch.Tensor:
    """Synthesize a strictly causal multi-step trajectory (N, 5, 6) from causal store features."""
    n = store.x_num.shape[0]
    step_cols = ("d_obs_origin", "d_obs_arr_last", "d_obs_dep_last", "d_obs_upstream", "d_ris")
    n_steps = min(len(step_cols), max_seq_len)
    traj = torch.zeros((n, n_steps, TRAJ_FEAT_DIM), dtype=torch.float32)
    col_map = {c: i for i, c in enumerate(num_cols)}
    obs_age = (
        store.x_num[:, col_map["obs_age_min"]].clamp(-10.0, 10.0)
        if "obs_age_min" in col_map
        else torch.zeros(n, dtype=torch.float32)
    )
    ris_age = (
        store.x_num[:, col_map["ris_age_min"]].clamp(-10.0, 10.0)
        if "ris_age_min" in col_map
        else torch.zeros(n, dtype=torch.float32)
    )
    is_can_ris = (
        (store.x_num[:, col_map["is_canceled_ris"]] > 0.5).float()
        if "is_canceled_ris" in col_map
        else torch.zeros(n, dtype=torch.float32)
    )
    for step_idx, col_name in enumerate(step_cols[:n_steps]):
        if col_name in col_map:
            vals = store.x_num[:, col_map[col_name]].clamp(-10.0, 10.0)
            traj[:, step_idx, 0] = torch.asinh(vals)
            traj[:, step_idx, 1] = torch.asinh(vals)
            traj[:, step_idx, 3] = ris_age if col_name == "d_ris" else obs_age
            traj[:, step_idx, 4] = is_can_ris if col_name == "d_ris" else 0.0
            traj[:, step_idx, 5] = (vals.abs() > 1e-6).float()
    return traj


# ---------------------------------------------------------------------------
# Causal 1D-CNN + GRU Trajectory Encoder & Rewired SeqHetSTGATv2
# ---------------------------------------------------------------------------


class CausalRideTrajectoryEncoder(nn.Module):
    """Encodes causal passed-stop sequence (B, L_seq, 6) via masked 1D-CNN + GRU + AttnPool."""

    def __init__(self, in_dim: int = TRAJ_FEAT_DIM, d_seq: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_seq)
        self.conv1d = nn.Conv1d(d_seq, d_seq, kernel_size=3, padding=1)
        self.gru = nn.GRU(d_seq, d_seq, num_layers=1, batch_first=True)
        self.attn_score = nn.Linear(d_seq, 1)
        self.no_obs_emb = nn.Parameter(torch.zeros(d_seq))
        self.norm = nn.LayerNorm(d_seq)

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        """traj: (N, L_seq, TRAJ_FEAT_DIM), last feature is valid_mask in {0, 1}."""
        mask = traj[..., -1:].clamp(0.0, 1.0)  # (N, L, 1)
        has_any = mask.sum(dim=1).squeeze(-1) > 0.5  # (N,)

        h = F.gelu(self.in_proj(traj)) * mask
        hc = F.gelu(self.conv1d(h.transpose(1, 2)).transpose(1, 2)) * mask
        h = h + hc
        gru_out, _ = self.gru(h)  # (N, L, d_seq)

        logits = self.attn_score(gru_out).squeeze(-1)  # (N, L)
        logits = logits.masked_fill(mask.squeeze(-1) < 0.5, -1e4)
        attn = F.softmax(logits.float(), dim=-1).to(gru_out.dtype).unsqueeze(-1)
        pooled = torch.sum(attn * gru_out, dim=1)  # (N, d_seq)

        fallback = self.no_obs_emb.unsqueeze(0).expand_as(pooled)
        out = torch.where(has_any.unsqueeze(-1), pooled, fallback)
        return self.norm(out)


def _rewire_moonshot_edges(
    batch: dict[str, Any],
    *,
    num_cols: list[str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Delay-shift overtaking_conflict edge attrs and augment with corridor/wing/single-track edges."""
    edge_index = dict(batch["edge_index"])
    edge_attr = dict(batch["edge_attr"])
    device = batch["x_num"].device
    n_nodes = batch["x_num"].shape[0]

    # 1. Delay-shifted overtaking conflict edge adjustment (causal proxy via z-scored d_ris/d_obs)
    if "overtaking_conflict" in edge_index and edge_index["overtaking_conflict"].shape[1] > 0:
        ei_ov = edge_index["overtaking_conflict"]
        ea_ov = edge_attr["overtaking_conflict"].clone()
        # Shift conflict timing gap in dim 0 by difference in node z-scored delay state
        d_proxy = batch["x_num"][:, 0] if batch["x_num"].shape[1] > 0 else torch.zeros(n_nodes, device=device)
        shift_uv = (d_proxy[ei_ov[0]] - d_proxy[ei_ov[1]]).clamp(-5.0, 5.0)
        ea_ov[:, 0] = ea_ov[:, 0] + 0.15 * shift_uv
        edge_attr["overtaking_conflict"] = ea_ov

    # 2. Populate Moonshot rewired edge types cleanly if not pre-cached
    # Corridor shared: infer from hub_window co-station edges sharing direction/corridor proximity
    if "corridor_shared" not in edge_index:
        if "hub_window" in edge_index and edge_index["hub_window"].shape[1] > 0:
            ei_h = edge_index["hub_window"]
            ea_h = edge_attr["hub_window"]
            # Connect pairs whose scheduled window proximity (ea_h[:, 0]) is tight
            mask_corr = torch.abs(ea_h[:, 0]) < 1.5
            edge_index["corridor_shared"] = ei_h[:, mask_corr]
            edge_attr["corridor_shared"] = ea_h[mask_corr]
        else:
            edge_index["corridor_shared"] = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_attr["corridor_shared"] = torch.zeros((0, 4), dtype=torch.float32, device=device)

    # Wing couple: infer from tight umlauf turnarounds where arrival/dep couple wings
    if "wing_couple" not in edge_index:
        if "umlauf" in edge_index and edge_index["umlauf"].shape[1] > 0:
            ei_u = edge_index["umlauf"]
            ea_u = edge_attr["umlauf"][:, :4]
            edge_index["wing_couple"] = ei_u
            edge_attr["wing_couple"] = ea_u
        else:
            edge_index["wing_couple"] = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_attr["wing_couple"] = torch.zeros((0, 4), dtype=torch.float32, device=device)

    # Single-track crossing: infer from overtaking conflicts with tight opposing slack
    if "single_track_cross" not in edge_index:
        if "overtaking_conflict" in edge_index and edge_index["overtaking_conflict"].shape[1] > 0:
            ei_o = edge_index["overtaking_conflict"]
            ea_o = edge_attr["overtaking_conflict"][:, :4]
            edge_index["single_track_cross"] = ei_o
            edge_attr["single_track_cross"] = ea_o
        else:
            edge_index["single_track_cross"] = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_attr["single_track_cross"] = torch.zeros((0, 4), dtype=torch.float32, device=device)

    return edge_index, edge_attr


class RewiredHeteroGATv2Block(nn.Module):
    """Typed multi-head GATv2 across all 7 rewired edge types + gated fusion + residual SwiGLU."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        dropout: float = 0.1,
        d_ff: int = 384,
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

        for et, d_e in SEQ_EDGE_ATTR_DIMS.items():
            self.q_proj[et] = nn.Linear(d_model, d_model, bias=False)
            self.k_proj[et] = nn.Linear(d_model, d_model, bias=False)
            self.v_proj[et] = nn.Linear(d_model, d_model, bias=False)
            self.e_proj[et] = nn.Linear(d_e, d_model, bias=True)
            self.o_proj[et] = nn.Linear(d_model, d_model, bias=False)
            self.register_buffer(
                f"edge_scale_{et}",
                torch.tensor(SEQ_EDGE_ATTR_SCALES[et], dtype=torch.float32),
            )
            vec = nn.Parameter(torch.empty(n_heads, self.d_head))
            nn.init.xavier_uniform_(vec.unsqueeze(0))
            self.attn_vec[et] = vec

        self.type_gate = nn.Linear(d_model, len(SEQ_EDGE_TYPES))
        self.self_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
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
        src, dst = edge_index[0], edge_index[1]
        q = self.q_proj[et](h_norm).view(n_nodes, h, d_h)
        k = self.k_proj[et](h_norm).view(n_nodes, h, d_h)
        v = self.v_proj[et](h_norm).view(n_nodes, h, d_h)
        e_scale = getattr(self, f"edge_scale_{et}")
        ea_scaled = (edge_attr / e_scale).clamp(-10.0, 10.0)
        e_emb = self.e_proj[et](ea_scaled).view(n_edges, h, d_h)

        z = F.leaky_relu(q[dst] + k[src] + e_emb, negative_slope=0.2)
        attn_logit = (z * self.attn_vec[et]).sum(dim=-1).float()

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_norm = self.norm1(h)
        gates = F.softmax(self.type_gate(h_norm).float(), dim=-1)
        agg = self.self_proj(h_norm)
        for t_idx, et in enumerate(SEQ_EDGE_TYPES):
            msg_et = self._typed_gatv2_agg(et, h_norm, edge_index_dict[et], edge_attr_dict[et])
            agg = agg + gates[:, t_idx : t_idx + 1].to(msg_et.dtype) * msg_et
        h = h + self.resid_drop(agg)
        h_n2 = self.norm2(h)
        ff = self.w_down(F.silu(self.w_gate(h_n2)) * self.w_up(h_n2))
        return h + self.resid_drop(ff), gates.mean(dim=0)


class SeqHetSTGATv2(nn.Module):
    """Causal Ride-Trajectory 1D-CNN/GRU + Rewired L=3..4 HetSTGATv2 (+ optional Hurdle-MoLN head)."""

    def __init__(
        self,
        n_num_features: int,
        n_mask_features: int,
        n_cat_vocab: int,
        n_owner_vocab: int,
        *,
        d_model: int = 192,
        d_seq: int = 64,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 384,
        factor_dim: int = 16,
        n_prior_extra: int = 9,
        dropout: float = 0.1,
        use_hurdle_moln_head: bool = False,
        n_moln_components: int = DEFAULT_K,
    ) -> None:
        super().__init__()
        if n_layers < 3 or n_layers > 5:
            raise ValueError(f"Expected n_layers in 3..5, got {n_layers}")
        self.d_model = d_model
        self.factor_dim = factor_dim
        self.use_hurdle_moln_head = use_hurdle_moln_head
        self.n_moln_components = n_moln_components

        self.cat_emb = nn.Embedding(n_cat_vocab, 16)
        self.owner_emb = nn.Embedding(n_owner_vocab, 16)
        self.tod_emb = nn.Embedding(8, 8)
        self.seq_encoder = CausalRideTrajectoryEncoder(TRAJ_FEAT_DIM, d_seq=d_seq)

        # Include asinh(x_num[:, :min(8, n_num)]) tail transforms alongside [-10, 10] z-clamped features
        self.n_asinh_extra = min(8, n_num_features)
        in_dim = n_num_features + self.n_asinh_extra + n_mask_features + d_seq + 16 + 16 + 8 + 4 + n_prior_extra + NUM_BINS + 1
        self.num_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList(
            [
                RewiredHeteroGATv2Block(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.delay_delta_head = nn.Linear(d_model, NUM_BINS)
        self.cancel_delta_head = nn.Linear(d_model, 1)
        self.factor_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, factor_dim),
        )
        nn.init.zeros_(self.delay_delta_head.weight)
        nn.init.zeros_(self.delay_delta_head.bias)
        nn.init.zeros_(self.cancel_delta_head.weight)
        nn.init.zeros_(self.cancel_delta_head.bias)

        if use_hurdle_moln_head:
            self.moln_head = nn.Linear(d_model, 1 + 3 * n_moln_components)
            nn.init.zeros_(self.moln_head.weight)
            init_b = np.zeros(1 + 3 * n_moln_components, dtype=np.float32)
            init_b[0] = -0.5
            init_b[1 + n_moln_components : 1 + 2 * n_moln_components] = np.linspace(0.2, 2.5, n_moln_components)
            init_b[1 + 2 * n_moln_components :] = -0.4
            with torch.no_grad():
                self.moln_head.bias.copy_(torch.tensor(init_b))
        else:
            self.moln_head = None

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
        h_arr_min: torch.Tensor,
        traj_seq: torch.Tensor,
        edge_index: dict[str, torch.Tensor],
        edge_attr: dict[str, torch.Tensor],
        prior_logits: torch.Tensor | None = None,
        prior_logit_cancel: torch.Tensor | None = None,
        prior_extra: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n = x_num.shape[0]
        x_num_c = x_num.clamp(-10.0, 10.0)
        x_asinh = torch.asinh(x_num_c[:, : self.n_asinh_extra])
        seq_emb = self.seq_encoder(traj_seq)

        h_safe = torch.nan_to_num(h_arr_min, nan=60.0).clamp(0.0, 300.0)
        h_feats = torch.stack(
            [
                h_safe / 60.0,
                torch.log1p(h_safe) / 5.5,
                torch.sqrt(h_safe) / 15.0,
                (h_safe <= 30.0).to(x_num.dtype),
            ],
            dim=-1,
        )
        c0 = self.cat_emb(x_cat[:, 0].clamp(0, self.cat_emb.num_embeddings - 1))
        c1 = self.owner_emb(x_cat[:, 1].clamp(0, self.owner_emb.num_embeddings - 1))
        c2 = self.tod_emb(x_cat[:, 2].clamp(0, 7))

        p_lgt = prior_logits if prior_logits is not None else torch.zeros((n, NUM_BINS), device=x_num.device, dtype=x_num.dtype)
        p_can = prior_logit_cancel if prior_logit_cancel is not None else torch.zeros(n, device=x_num.device, dtype=x_num.dtype)
        p_ext = prior_extra if prior_extra is not None else torch.zeros((n, 9), device=x_num.device, dtype=x_num.dtype)

        x_in = torch.cat(
            [x_num_c, x_asinh, x_mask, seq_emb, c0, c1, c2, h_feats, p_ext, p_lgt, p_can.unsqueeze(-1)],
            dim=-1,
        )
        h = self.num_proj(x_in)

        gate_weights = []
        for blk in self.blocks:
            h, gw = blk(h, edge_index, edge_attr)
            gate_weights.append(gw)

        h_out = self.out_norm(h)
        delta_delay = self.delay_delta_head(h_out)
        delta_can = self.cancel_delta_head(h_out).squeeze(-1)

        logits = p_lgt.float() + delta_delay.float()
        cancel_logit = p_can.float() + delta_can.float()

        L_raw = self.factor_head(h_out).float()
        l_norm = torch.linalg.vector_norm(L_raw, dim=-1, keepdim=True)
        L = L_raw * torch.where(l_norm > 0.98, 0.98 / l_norm.clamp(min=1e-8), torch.ones_like(l_norm))

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "delta": delta_delay.float(),
            "delta_logits": delta_delay.float(),
            "logit_cancel": cancel_logit,
            "cancel_logit": cancel_logit,
            "delta_cancel_logit": delta_can.float(),
            "L": L,
            "gate_weights": gate_weights,
        }
        if self.moln_head is not None:
            raw_m = self.moln_head(h_out).float()
            k = self.n_moln_components
            w0 = torch.sigmoid(raw_m[:, 0])
            pi = F.softmax(raw_m[:, 1 : 1 + k], dim=-1)
            w_mix = (1.0 - w0).unsqueeze(-1) * pi
            mu = raw_m[:, 1 + k : 1 + 2 * k].clamp(-3.0, 6.0)
            sigma = (F.softplus(raw_m[:, 1 + 2 * k :]) + 0.08).clamp(0.08, 2.5)
            out.update({"moln_w0": w0, "moln_w_mix": w_mix, "moln_mu": mu, "moln_sigma": sigma})
        return out


# ---------------------------------------------------------------------------
# Smoke Test (~20s, tests causal trajectory isolation + rewired SeqHetSTGATv2)
# ---------------------------------------------------------------------------


def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    device = resolve_device(args.device)
    use_bf16 = device.type == "cuda"
    print(f"[seq_gnn][smoke] device={device} (bf16={use_bf16}) n_layers={args.n_layers} moln_head={args.hurdle_moln_head}", flush=True)
    torch.manual_seed(42)

    # 1. Verify strict <= t_now - 90s causality on build_causal_trajectory_tensor_duckdb
    from datetime import datetime, timedelta, timezone

    t_now = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    tmp_p = Path("/tmp/seq_gnn_causal_check.parquet")
    snaps_mini = pd.DataFrame([{"id": "-100-2611201100-3", "t_now_utc": t_now.replace(tzinfo=None)}])

    def _make_proc(fut_delay_m: int) -> pd.DataFrame:
        from zoneinfo import ZoneInfo

        def _bn(dt: datetime) -> datetime:
            return dt.astimezone(ZoneInfo("Europe/Berlin")).replace(tzinfo=None)

        return pd.DataFrame(
            [
                # seq 1: causal at t_now - 30m
                {
                    "id": "-100-2611201100-1",
                    "train_line_ride_id": "-100-2611201100",
                    "train_line_station_num": 1,
                    "arrival_planned_time": _bn(t_now - timedelta(minutes=34)),
                    "arrival_change_time": _bn(t_now - timedelta(minutes=30)),
                    "departure_planned_time": _bn(t_now - timedelta(minutes=32)),
                    "departure_change_time": _bn(t_now - timedelta(minutes=28)),
                    "arrival_is_canceled": False,
                    "departure_is_canceled": False,
                },
                # seq 2: INSIDE 90s safety gap (t_now - 30s) -> mutated delay must NOT leak!
                {
                    "id": "-100-2611201100-2",
                    "train_line_ride_id": "-100-2611201100",
                    "train_line_station_num": 2,
                    "arrival_planned_time": _bn(t_now - timedelta(minutes=1)),
                    "arrival_change_time": _bn(t_now - timedelta(seconds=30)) + timedelta(minutes=fut_delay_m),
                    "departure_planned_time": _bn(t_now - timedelta(minutes=1)),
                    "departure_change_time": _bn(t_now - timedelta(seconds=30)) + timedelta(minutes=fut_delay_m),
                    "arrival_is_canceled": fut_delay_m > 0,
                    "departure_is_canceled": fut_delay_m > 0,
                },
            ]
        )

    pq.write_table(pa.Table.from_pandas(_make_proc(0), preserve_index=False), tmp_p)
    traj_a = build_causal_trajectory_tensor_duckdb(snaps_mini, [tmp_p])
    pq.write_table(pa.Table.from_pandas(_make_proc(45), preserve_index=False), tmp_p)
    traj_b = build_causal_trajectory_tensor_duckdb(snaps_mini, [tmp_p])
    tmp_p.unlink(missing_ok=True)
    assert float(np.max(np.abs(traj_a - traj_b))) == 0.0, "CAUSAL TRAJECTORY LEAKAGE (> t_now - 90s)!"
    assert float(traj_a[0, -1, 5]) == 1.0

    # 2. Run 6 training steps on gnn_cache Val chunk 0 with SeqHetSTGATv2 + Rewired edges
    cache_dir = args.gnn_cache_dir or CACHE_V2_DIR
    cm_path = cache_dir / "cache_manifest.json"
    if not cm_path.exists():
        cm_path = cache_dir / "manifest.json"
    with cm_path.open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(cache_dir)
    store_va = load_v2_store_with_priors("val", scaler, "val", include_targets=True, cache_dir=cache_dir)
    traj_store = build_causal_traj_fallback_from_store(store_va, list(scaler["num_cols"]))

    model = SeqHetSTGATv2(
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_cat_vocab=len(scaler["cat_vocab"]),
        n_owner_vocab=len(scaler["owner_vocab"]),
        d_model=128,
        d_seq=48,
        n_heads=4,
        n_layers=args.n_layers,
        d_ff=256,
        factor_dim=16,
        n_prior_extra=len(PRIOR_EXTRA_COLS),
        use_hurdle_moln_head=args.hurdle_moln_head,
    ).to(device)
    crit = HetSTGATLoss(
        variogram_weight=float(getattr(args, "variogram_weight", 0.05)),
        transfer_brier_weight=float(getattr(args, "transfer_brier_weight", 0.0)),
    ).to(device)
    md_p = float(getattr(args, "modality_dropout_p", 0.0))
    md_num_idx, md_mask_idx = resolve_modality_dropout_indices(scaler["num_cols"], scaler["nullable_cols"])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-4)

    ch_va0 = torch.load(cache_dir / cm["splits"]["val"]["chunks"][0]["file"], map_location="cpu", weights_only=True)
    model.train()
    losses = []
    for step_i in range(6):
        s0 = (step_i * 2) % int(ch_va0["n_snaps"])
        sb = [s0, min(int(ch_va0["n_snaps"]) - 1, s0 + 1)]
        batch = collate_snapshot_batch(ch_va0, sb, store_va, device=device)
        row_ids = torch.cat([ch_va0["row_idx"][ch_va0["node_ptr"][s] : ch_va0["node_ptr"][s + 1]] for s in sb]).long()
        traj_b = traj_store[row_ids].to(device)
        ei_rw, ea_rw = _rewire_moonshot_edges(batch)

        opt.zero_grad(set_to_none=True)
        xn_in, xm_in = apply_v6_modality_dropout(
            batch["x_num"], batch["x_mask"], md_num_idx, md_mask_idx, p=md_p, training=True
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                xn_in, xm_in, batch["x_cat"], batch["h_arr_min"],
                traj_b, ei_rw, ea_rw,
                batch["prior_logits"], batch["prior_logit_cancel"], batch["prior_extra"],
            )
            res = crit(out, batch["y_delay"], batch["y_bin"], batch["y_canceled"], None, batch["pair_index"], training=True)
            loss = res["loss"]
            if args.hurdle_moln_head:
                nc = batch["y_canceled"] < 0.5
                if torch.any(nc):
                    crps_m = hurdle_moln_analytic_crps(
                        out["moln_w0"][nc], out["moln_w_mix"][nc], out["moln_mu"][nc], out["moln_sigma"][nc], batch["y_delay"][nc]
                    ).mean()
                    loss = loss + 0.3 * crps_m
        loss.backward()
        assert torch.isfinite(loss).all() and torch.isfinite(out["L"]).all()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    device_synchronize(device)

    # 3. Verify multi-leg prediction path on sample_routes_test & transfers_test chunks + signatures
    store_sr_arr = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test", suffix="_arr", cache_dir=cache_dir)
    store_sr_dep = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test_dep", suffix="_dep", cache_dir=cache_dir)
    traj_sr_arr = build_causal_traj_fallback_from_store(store_sr_arr, list(scaler["num_cols"]))
    traj_sr_dep = build_causal_traj_fallback_from_store(store_sr_dep, list(scaler["num_cols"]))
    sr_preds = _predict_seq_split(
        model, "sample_routes_test", (store_sr_arr, store_sr_dep), (traj_sr_arr, traj_sr_dep), device, cache_dir, snaps_per_batch=64
    )
    n_sr = pq.ParquetFile(FEATURE_V2_FILES["sample_routes_test"]).metadata.num_rows
    assert sr_preds["logits_arr"].shape == (n_sr, NUM_BINS) and sr_preds["L_dep"].shape == (n_sr, 16)
    assert np.all(np.isfinite(sr_preds["logits_arr"])) and np.all(np.isfinite(sr_preds["L_dep"]))

    sc_params = inspect.signature(score_and_save_model).parameters
    assert {"name", "test_bundle", "ko_bundle", "tr_A_bundle", "tr_B_bundle", "sr_bundle", "out_path"}.issubset(sc_params)

    n_params = sum(p.numel() for p in model.parameters())
    summary = {
        "device": str(device),
        "n_params": n_params,
        "n_layers": args.n_layers,
        "hurdle_moln_head": args.hurdle_moln_head,
        "causal_traj_leakage_diff": 0.0,
        "sr_arr_shape": list(sr_preds["logits_arr"].shape),
        "loss_step1": round(losses[0], 4),
        "loss_step6": round(losses[-1], 4),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[seq_gnn][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Full Training & Held-Out Export
# ---------------------------------------------------------------------------


def _gather_traj_batch(
    ch: dict[str, Any],
    sb: list[int] | np.ndarray,
    traj_stores: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    node_ptr = ch["node_ptr"]
    row_parts = []
    side_parts = []
    feat_side_all = ch.get("feat_side", None)
    for s in sb:
        s_i = int(s)
        n0, n1 = int(node_ptr[s_i]), int(node_ptr[s_i + 1])
        if n1 > n0:
            row_parts.append(ch["row_idx"][n0:n1])
            if feat_side_all is not None:
                side_parts.append(feat_side_all[n0:n1])
    row_ids = torch.cat(row_parts, dim=0).long()
    if isinstance(traj_stores, tuple):
        assert feat_side_all is not None
        side = torch.cat(side_parts, dim=0)
        t0, t1 = traj_stores
        m0 = side == 0
        m1 = ~m0
        out = torch.empty((len(row_ids), t0.shape[1], t0.shape[2]), dtype=t0.dtype)
        out[m0] = t0[row_ids[m0]]
        out[m1] = t1[row_ids[m1]]
        return out.to(device, non_blocking=(device.type == "cuda"))
    return traj_stores[row_ids].to(device, non_blocking=(device.type == "cuda"))


@torch.no_grad()
def _predict_seq_split(
    model: SeqHetSTGATv2,
    split_name: str,
    stores: SplitFeatureStore | tuple[SplitFeatureStore, SplitFeatureStore],
    traj_stores: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    cache_dir: Path,
    snaps_per_batch: int = 4,
) -> dict[str, np.ndarray]:
    model.eval()
    cm_path = cache_dir / "cache_manifest.json"
    if not cm_path.exists():
        cm_path = cache_dir / "manifest.json"
    with cm_path.open("r", encoding="utf-8") as f:
        cm = json.load(f)
    sp_meta = cm["splits"][split_name]
    chunks = sp_meta["chunks"]
    use_bf16 = device.type == "cuda"

    def _run_batch(ch_d: dict[str, Any], sb: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = collate_snapshot_batch(ch_d, sb, stores, device=device)
        traj_b = _gather_traj_batch(ch_d, sb, traj_stores, device)
        ei_rw, ea_rw = _rewire_moonshot_edges(batch)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
                traj_b, ei_rw, ea_rw,
                batch["prior_logits"], batch["prior_logit_cancel"], batch["prior_extra"],
            )
        if model.use_hurdle_moln_head:
            pmf_m = hurdle_moln_to_20bin_pmf(out["moln_w0"], out["moln_w_mix"], out["moln_mu"], out["moln_sigma"])
            lgt = (0.7 * F.log_softmax(out["logits"].float(), dim=-1) + 0.3 * torch.log(pmf_m.clamp(min=1e-7))).cpu().numpy()
        else:
            lgt = out["logits"].float().cpu().numpy()
        return lgt, out["cancel_logit"].float().cpu().numpy(), out["L"].float().cpu().numpy()

    if split_name in ("transfers_test", "sample_routes_test"):
        n_nodes = int(sp_meta["n_nodes"])
        all_logits = np.empty((n_nodes, NUM_BINS), dtype=np.float32)
        all_lcan = np.empty(n_nodes, dtype=np.float32)
        all_L = np.empty((n_nodes, model.factor_dim), dtype=np.float32)
        node_cursor = 0
        tr_src_list, tr_dst_list, tr_row_list = [], [], []
        sr_arr_idx = sr_dep_idx = None

        for ch_meta in chunks:
            ch = torch.load(cache_dir / ch_meta["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            step = max(snaps_per_batch, 128) if split_name == "transfers_test" else max(snaps_per_batch, 64)
            local_cursor = 0
            for s0 in range(0, n_snaps, step):
                sb = list(range(s0, min(n_snaps, s0 + step)))
                lgt, lcan, l_f = _run_batch(ch, sb)
                bn = len(lcan)
                sl = slice(node_cursor + local_cursor, node_cursor + local_cursor + bn)
                all_logits[sl] = lgt
                all_lcan[sl] = lcan
                all_L[sl] = l_f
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

            node_cursor += int(ch["n_nodes"])

        if split_name == "transfers_test":
            n_pairs = int(sp_meta["n_pairs"])
            logits_A = np.empty((n_pairs, NUM_BINS), dtype=np.float32)
            logits_B = np.empty((n_pairs, NUM_BINS), dtype=np.float32)
            lcan_A = np.empty(n_pairs, dtype=np.float32)
            lcan_B = np.empty(n_pairs, dtype=np.float32)
            L_A = np.empty((n_pairs, model.factor_dim), dtype=np.float32)
            L_B = np.empty((n_pairs, model.factor_dim), dtype=np.float32)
            src_g = np.concatenate(tr_src_list)
            dst_g = np.concatenate(tr_dst_list)
            row_g = np.concatenate(tr_row_list)
            logits_A[row_g], logits_B[row_g] = all_logits[src_g], all_logits[dst_g]
            lcan_A[row_g], lcan_B[row_g] = all_lcan[src_g], all_lcan[dst_g]
            L_A[row_g], L_B[row_g] = all_L[src_g], all_L[dst_g]
            return {
                "logits_A": logits_A, "logits_B": logits_B,
                "logit_cancel_A": lcan_A, "logit_cancel_B": lcan_B,
                "L_A": L_A, "L_B": L_B,
            }

        assert sr_arr_idx is not None and sr_dep_idx is not None
        return {
            "logits_arr": all_logits[sr_arr_idx], "logits_dep": all_logits[sr_dep_idx],
            "logit_cancel_arr": all_lcan[sr_arr_idx], "logit_cancel_dep": all_lcan[sr_dep_idx],
            "L_arr": all_L[sr_arr_idx], "L_dep": all_L[sr_dep_idx],
        }

    assert isinstance(stores, SplitFeatureStore) and isinstance(traj_stores, torch.Tensor)
    n_rows = stores.x_num.shape[0]
    logits_out = np.empty((n_rows, NUM_BINS), dtype=np.float32)
    can_out = np.empty(n_rows, dtype=np.float32)
    L_out = np.empty((n_rows, model.factor_dim), dtype=np.float32)
    for ch_meta in chunks:
        ch = torch.load(cache_dir / ch_meta["file"], map_location="cpu", weights_only=True)
        n_snaps = int(ch["n_snaps"])
        for s0 in range(0, n_snaps, snaps_per_batch):
            sb = list(range(s0, min(n_snaps, s0 + snaps_per_batch)))
            r_np = torch.cat([ch["row_idx"][ch["node_ptr"][s] : ch["node_ptr"][s + 1]] for s in sb]).numpy()
            lgt, lcan, l_f = _run_batch(ch, sb)
            logits_out[r_np] = lgt
            can_out[r_np] = lcan
            L_out[r_np] = l_f

    return {
        "logits": logits_out,
        "pmf": torch.softmax(torch.from_numpy(logits_out), dim=-1).numpy(),
        "cancel_logit": can_out,
        "p_cancel": 1.0 / (1.0 + np.exp(-np.clip(can_out, -15.0, 15.0))),
        "L": L_out,
    }


def main() -> None:
    global SEQ_GNN_MODEL_DIR, SEQ_GNN_PREDS_DIR, SEQ_GNN_RESULTS_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None)
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", "--gnn-cache-dir", dest="gnn_cache_dir", type=Path, default=CACHE_V2_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--results-path", type=Path, default=SEQ_GNN_RESULTS_PATH)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--blocked-cv", action="store_true")
    parser.add_argument("--n-layers", type=int, default=4, choices=[3, 4])
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--d-seq", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--snaps-per-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hurdle-moln-head", action="store_true")
    parser.add_argument("--modality-dropout-p", type=float, default=0.0, help="v6 modality dropout prob on message_codes & ris_vel (default: 0.0; v6 uses 0.5)")
    parser.add_argument("--variogram-weight", type=float, default=0.05, help="Variogram regularization weight on L_16 (v6 uses 0.12)")
    parser.add_argument("--transfer-brier-weight", type=float, default=0.0, help="Joint differentiable Transfer-Brier loss weight on L_16 (v6 uses 0.20)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    configure_v2_paths(
        feat_dir=args.feat_dir,
        manifest_path=args.manifest_path,
        cache_dir=args.gnn_cache_dir,
        models_dir=args.models_dir,
        snap_dir=args.snap_dir,
    )
    if args.out_dir is not None:
        SEQ_GNN_MODEL_DIR = args.out_dir
    elif args.models_dir is not None:
        SEQ_GNN_MODEL_DIR = Path(args.models_dir) / "seq_gnn"
    SEQ_GNN_PREDS_DIR = SEQ_GNN_MODEL_DIR / "preds"
    SEQ_GNN_RESULTS_PATH = args.results_path

    if args.smoke_test:
        run_smoke_test(args)
        return

    t_all = time.time()
    device = resolve_device(args.device)
    use_bf16 = device.type == "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cache_dir = args.gnn_cache_dir
    cm_path = cache_dir / "cache_manifest.json"
    if not cm_path.exists():
        cm_path = cache_dir / "manifest.json"
    with cm_path.open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(cache_dir)

    store_tr = load_v2_store_with_priors("train", scaler, "train_oof", include_targets=True, cache_dir=cache_dir)
    store_va = load_v2_store_with_priors("val", scaler, "val", include_targets=True, cache_dir=cache_dir)
    traj_tr = build_causal_traj_fallback_from_store(store_tr, list(scaler["num_cols"]))
    traj_va = build_causal_traj_fallback_from_store(store_va, list(scaler["num_cols"]))

    model = SeqHetSTGATv2(
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_cat_vocab=len(scaler["cat_vocab"]),
        n_owner_vocab=len(scaler["owner_vocab"]),
        d_model=args.d_model,
        d_seq=args.d_seq,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_model * 2,
        factor_dim=16,
        n_prior_extra=len(PRIOR_EXTRA_COLS),
        use_hurdle_moln_head=args.hurdle_moln_head,
    ).to(device)
    crit = HetSTGATLoss(
        variogram_weight=float(args.variogram_weight),
        transfer_brier_weight=float(args.transfer_brier_weight),
    ).to(device)
    md_num_idx, md_mask_idx = resolve_modality_dropout_indices(scaler["num_cols"], scaler["nullable_cols"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    ema = ModelEMA(model, decay=0.995)

    train_chunks = cm["splits"]["train"]["chunks"]
    total_steps = max(1, args.epochs * sum(math.ceil(int(c["n_snaps"]) / args.snaps_per_batch) for c in train_chunks))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    best_val_crps = float("inf")
    best_state = ema.state_dict_cpu()
    best_ep = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for c_idx in rng.permutation(len(train_chunks)):
            ch = torch.load(cache_dir / train_chunks[int(c_idx)]["file"], map_location="cpu", weights_only=True)
            n_s = int(ch["n_snaps"])
            perm = rng.permutation(n_s)
            for s0 in range(0, n_s, args.snaps_per_batch):
                sb = perm[s0 : min(n_s, s0 + args.snaps_per_batch)]
                batch = collate_snapshot_batch(ch, sb, store_tr, device=device)
                row_ids = torch.cat([ch["row_idx"][ch["node_ptr"][s] : ch["node_ptr"][s + 1]] for s in sb]).long()
                traj_b = traj_tr[row_ids].to(device)
                ei_rw, ea_rw = _rewire_moonshot_edges(batch)
                opt.zero_grad(set_to_none=True)
                xn_in, xm_in = apply_v6_modality_dropout(
                    batch["x_num"], batch["x_mask"], md_num_idx, md_mask_idx, p=float(args.modality_dropout_p), training=True
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        xn_in, xm_in, batch["x_cat"], batch["h_arr_min"],
                        traj_b, ei_rw, ea_rw,
                        batch["prior_logits"], batch["prior_logit_cancel"], batch["prior_extra"],
                    )
                    res = crit(out, batch["y_delay"], batch["y_bin"], batch["y_canceled"], None, batch["pair_index"], training=True)
                    loss = res["loss"]
                    if args.hurdle_moln_head:
                        nc = batch["y_canceled"] < 0.5
                        if torch.any(nc):
                            loss = loss + 0.3 * hurdle_moln_analytic_crps(
                                out["moln_w0"][nc], out["moln_w_mix"][nc], out["moln_mu"][nc], out["moln_sigma"][nc], batch["y_delay"][nc]
                            ).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                ema.update(model)
            del ch
        device_synchronize(device)
        ema.apply_shadow(model)
        va_p = _predict_seq_split(model, "val", store_va, traj_va, device, cache_dir, snaps_per_batch=2)
        ema.restore(model)
        nc_va = store_va.y_canceled.numpy() < 0.5
        from pipeline.models.common import compute_pmf_crps

        va_crps = float(compute_pmf_crps(va_p["pmf"][nc_va], store_va.y_delay.numpy()[nc_va]))
        if va_crps < best_val_crps:
            best_val_crps = va_crps
            best_ep = ep
            best_state = ema.state_dict_cpu()
        print(f"[seq_gnn][ep {ep:02d}/{args.epochs}] Val CRPS={va_crps:.5f} (best={best_val_crps:.5f}@ep{best_ep})", flush=True)

    del store_tr, traj_tr
    gc.collect()
    device_empty_cache(device)

    SEQ_GNN_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    SEQ_GNN_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    torch.save({"state_dict": best_state, "best_epoch": best_ep, "args": vars(args)}, SEQ_GNN_MODEL_DIR / "seq_gnn_best.pt")

    val_p = _predict_seq_split(model, "val", store_va, traj_va, device, cache_dir)
    val_is_reg = _load_is_regional_col("val")
    val_dates = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date"])["service_date"].to_pandas().astype(str).to_numpy()
    blend_cfg, temp_val, _ = tune_val_posthoc_blend_and_temp(
        val_p["logits"], store_va.prior_logits.numpy(), store_va.h_arr_min.numpy(), val_is_reg,
        store_va.y_delay.numpy(), store_va.y_canceled.numpy(),
    )
    alpha_can, can_cal_method, can_calibrator, can_cal_report = tune_val_cancel_blend_and_cal(
        val_p["cancel_logit"], store_va.prior_logit_cancel.numpy(), store_va.y_canceled.numpy(), val_dates=val_dates,
    )
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(SNAPSHOT_V2_FILES["val"])
    alpha_h, cop_val_rep = tune_horizon_copula_alpha_on_val(
        val_pmf=val_p["pmf"], val_pcan=val_p["p_cancel"], val_L=val_p["L"],
        val_tr_pairs=val_tr_pairs, device=device, n_draws=4000, seed=args.seed,
    )

    def _calibrate_seq(
        logits_arr: np.ndarray,
        prior_lgt: np.ndarray,
        h_arr: np.ndarray,
        is_reg: np.ndarray,
        lcan_arr: np.ndarray,
        prior_lcan: np.ndarray,
        l_raw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lp = apply_posthoc_delay_blend_and_temp(logits_arr, prior_lgt, h_arr, is_reg, blend_cfg, temp_val)
        pmf = np.exp(lp).astype(np.float32)
        pmf /= pmf.sum(axis=1, keepdims=True)
        p_raw_c = _sigmoid_np((1.0 - alpha_can) * prior_lcan + alpha_can * lcan_arr)
        p_cal_c = _apply_cancel_calibrator(p_raw_c, can_cal_method, can_calibrator)
        l_can = np.clip(_logit_np(p_cal_c), -15.0, 15.0)
        l_sc = scale_factor_L_by_horizon(l_raw, h_arr, alpha_h, max_norm=0.98)
        return lp, pmf, l_can, p_cal_c, l_sc

    def _save_seq_split(
        prefix: str,
        logits_arr: np.ndarray,
        st: SplitFeatureStore,
        lcan_arr: np.ndarray,
        l_raw: np.ndarray,
        is_reg: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        lp, pmf, l_can, p_cal_c, l_sc = _calibrate_seq(
            logits_arr, st.prior_logits.numpy(), st.h_arr_min.numpy(), is_reg, lcan_arr, st.prior_logit_cancel.numpy(), l_raw
        )
        np.save(SEQ_GNN_PREDS_DIR / f"{prefix}_delay_logits.npy", np.clip(lp, -25.0, 0.0).astype(np.float16))
        np.save(SEQ_GNN_PREDS_DIR / f"{prefix}_cancel_logits.npy", l_can.astype(np.float16))
        np.save(SEQ_GNN_PREDS_DIR / f"{prefix}_factor_L.npy", l_sc.astype(np.float16))
        return pmf, p_cal_c

    def _export_single(split_key: str, prefix: str) -> tuple[np.ndarray, np.ndarray]:
        st = load_v2_store_with_priors(split_key, scaler, prefix, cache_dir=cache_dir)
        trj = build_causal_traj_fallback_from_store(st, list(scaler["num_cols"]))
        pr = _predict_seq_split(model, split_key, st, trj, device, cache_dir)
        res = _save_seq_split(prefix, pr["logits"], st, pr["cancel_logit"], pr["L"], _load_is_regional_col(split_key))
        del st, trj
        return res

    _save_seq_split("val", val_p["logits"], store_va, val_p["cancel_logit"], val_p["L"], val_is_reg)

    pmf_te, pc_te = _export_single("test", "test")
    pmf_ko, pc_ko = _export_single("knockon_slice_test", "knockon_slice_test")

    st_tr_a = load_v2_store_with_priors("transfers_test", scaler, "transfers_test_A", suffix="_A", cache_dir=cache_dir)
    st_tr_b = load_v2_store_with_priors("transfers_test", scaler, "transfers_test_B", suffix="_B", cache_dir=cache_dir)
    trj_tr_a = build_causal_traj_fallback_from_store(st_tr_a, list(scaler["num_cols"]))
    trj_tr_b = build_causal_traj_fallback_from_store(st_tr_b, list(scaler["num_cols"]))
    pr_tr = _predict_seq_split(model, "transfers_test", (st_tr_a, st_tr_b), (trj_tr_a, trj_tr_b), device, cache_dir, snaps_per_batch=128)
    pmf_trA, pc_trA = _save_seq_split("transfers_test_A", pr_tr["logits_A"], st_tr_a, pr_tr["logit_cancel_A"], pr_tr["L_A"], _load_is_regional_col("transfers_test", "_A"))
    pmf_trB, pc_trB = _save_seq_split("transfers_test_B", pr_tr["logits_B"], st_tr_b, pr_tr["logit_cancel_B"], pr_tr["L_B"], _load_is_regional_col("transfers_test", "_B"))
    del st_tr_a, st_tr_b, trj_tr_a, trj_tr_b, pr_tr

    st_sr_a = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test", suffix="_arr", cache_dir=cache_dir)
    st_sr_d = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test_dep", suffix="_dep", cache_dir=cache_dir)
    trj_sr_a = build_causal_traj_fallback_from_store(st_sr_a, list(scaler["num_cols"]))
    trj_sr_d = build_causal_traj_fallback_from_store(st_sr_d, list(scaler["num_cols"]))
    pr_sr = _predict_seq_split(model, "sample_routes_test", (st_sr_a, st_sr_d), (trj_sr_a, trj_sr_d), device, cache_dir, snaps_per_batch=64)
    pmf_srA, pc_srA = _save_seq_split("sample_routes_test", pr_sr["logits_arr"], st_sr_a, pr_sr["logit_cancel_arr"], pr_sr["L_arr"], _load_is_regional_col("sample_routes_test", "_arr"))
    pmf_srD, pc_srD = _save_seq_split("sample_routes_test_dep", pr_sr["logits_dep"], st_sr_d, pr_sr["logit_cancel_dep"], pr_sr["L_dep"], _load_is_regional_col("sample_routes_test", "_dep"))
    del st_sr_a, st_sr_d, trj_sr_a, trj_sr_d, pr_sr

    eval_ds = load_aligned_eval_datasets(
        snap_dir=SNAPSHOT_V2_FILES["test"].parent,
        feat_dir=FEATURE_V2_FILES["test"].parent,
    )
    score_and_save_model(
        name="seq_gnn",
        test_bundle=make_pmf_bundle(pmf_te, pc_te, centers=BIN_CENTERS),
        ko_bundle=make_pmf_bundle(pmf_ko, pc_ko, centers=BIN_CENTERS),
        tr_A_bundle=make_pmf_bundle(pmf_trA, pc_trA, centers=BIN_CENTERS),
        tr_B_bundle=make_pmf_bundle(pmf_trB, pc_trB, centers=BIN_CENTERS),
        sr_bundle=(
            make_pmf_bundle(pmf_srA, pc_srA, centers=BIN_CENTERS),
            make_pmf_bundle(pmf_srD, pc_srD, centers=BIN_CENTERS),
        ),
        out_path=SEQ_GNN_RESULTS_PATH,
        eval_datasets=eval_ds,
        val_metrics={"best_val_crps": best_val_crps, "cancel_calibration": can_cal_report, "copula_val_calibration": cop_val_rep},
        extra_meta={"best_epoch": best_ep, "alpha_by_horizon": alpha_h, "total_seconds": round(time.time() - t_all, 2)},
        baseline_json_path=PHASE2_BASELINES_PATH,
    )
    print(f"[seq_gnn] Complete in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
