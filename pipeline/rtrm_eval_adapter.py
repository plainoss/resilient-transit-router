#!/usr/bin/env python3
"""Opt-in `.rtrm` ONNX Runtime CPU FP32 adapter for `pipeline/eval_live_vault_ab.py`.

Provides apples-to-apples evaluation of `.rtrm` DF-ST-GSN ONNX artifacts alongside
existing `v5`, `v6`, `v7` GBDT/GNN generations without modifying legacy code paths:

  - Chunked ORT CPU FP32 inference (`enable_cpu_mem_arena=False`,
    `enable_mem_pattern=False`, configurable `chunk_size=4096`) to stay `<2 GB` RSS.
  - Exact Hurdle-MoLN (`delta=-15, T_max=240, sigma_min=0.02`, Dirac spike at `0.0`)
    discretization onto `pipeline.models.common.BIN_EDGES` (20 bins).
  - Optional `cancel_lgbm.txt` hybrid override slot (overrides `p_cancel` only,
    preserving `.rtrm` delay PMF and factor loadings `L`).
  - Strict feature-count / column-name validation (fails loudly unless manifest
    explicitly declares expected feature list or opts into pad/slice).
  - Clean ORT interpreter isolation: runs ORT in-process when `onnxruntime` is
    importable, or transparently delegates to a lightweight subprocess using
    `ort_python` / `$RTRM_ORT_PYTHON` / `.tmp/onnx_venv/bin/python` (keeping
    LightGBM and Torch cleanly separated from ONNX Runtime).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Lazy-loaded from pipeline.models.common in discretize_hurdle_moln_to_pmf20 / predict
# so slim ORT worker venvs (without duckdb/pandas) can execute `--ort-worker`.
_DEFAULT_NUM_BINS: int = 20

log = logging.getLogger(__name__)

# Frozen Gate 0 Hurdle-MoLN constants (matching pipeline/phase2/train_rtrm_bakeoff.py)
HURDLE_DELTA: float = -15.0
HURDLE_T_MAX: float = 240.0
HURDLE_SIGMA_MIN: float = 0.02
FACTOR_DIM: int = 16
MAX_FACTOR_NORM: float = 0.98
EDGE_TYPES_V2: tuple[str, ...] = ("trip_next", "umlauf", "overtaking_conflict", "hub_window")
EDGE_ATTR_DIM: int = 6

OUTPUT_NAMES: tuple[str, ...] = (
    "w0",
    "w_mix",
    "mu",
    "sigma",
    "z_intr",
    "z_feed",
    "z_gate",
    "z_can",
    "p_cancel",
    "factors",
    "student_nu",
)

_SAFE_LABEL_RE = re.compile(r"[^a-zA-Z0-9_]+")
_VALID_AGG_MODES = frozenset({"scatter_max", "softcap_add", "padded_reducemax"})
_VALID_BACKENDS = frozenset({"ort", "native_cpu"})


def _sanitize_label(raw: str) -> str:
    cleaned = _SAFE_LABEL_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "rtrm"


def _resolve_path(raw: str | Path, base_dir: Path | None = None) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if base_dir is not None:
        cand = base_dir / p
        if cand.exists():
            return cand.resolve()
    return (ROOT / p).resolve()


@dataclass
class RtrmSpec:
    """Configuration for an opt-in `.rtrm` evaluation generation."""

    label: str
    onnx_path: Path
    scaler_path: Path | None = None
    cancel_lgbm_path: Path | None = None
    cancel_lgbm_features: list[str] | None = None
    cancel_lgbm_meta_path: Path | None = None
    agg_mode: str = "scatter_max"
    chunk_size: int = 4096
    copula_nu: int | None = None
    floor_bias_indicator: float = 0.0
    feed_id: int = 0
    trip_len: int = 16
    deg_max: int = 8
    expected_num_cols: list[str] | None = None
    expected_mask_cols: list[str] | None = None
    allow_feature_pad_slice: bool = False
    x_mask_missing_is_one: bool = False
    ort_python: str | None = None
    ort_timeout_sec: float = 300.0
    cancel_max_missing_frac: float = 0.10
    backend: str = "ort"
    rtrmbin_path: Path | None = None
    fp16_ecsr: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.label = _sanitize_label(self.label)
        if self.agg_mode not in _VALID_AGG_MODES:
            raise ValueError(
                f"Unsupported agg_mode={self.agg_mode!r}; expected one of {sorted(_VALID_AGG_MODES)}"
            )
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported backend={self.backend!r}; expected one of {sorted(_VALID_BACKENDS)}"
            )
        if self.backend == "native_cpu" and self.rtrmbin_path is None:
            raise ValueError("backend='native_cpu' requires rtrmbin_path")
        if self.backend == "native_cpu" and self.agg_mode != "scatter_max":
            raise ValueError(
                f"backend='native_cpu' only supports agg_mode='scatter_max', got {self.agg_mode!r}"
            )
        if int(self.chunk_size) < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        self.chunk_size = int(self.chunk_size)
        if self.copula_nu is not None:
            nu_i = int(self.copula_nu)
            if nu_i < 0:
                raise ValueError(f"copula_nu must be >= 0, got {self.copula_nu}")
            self.copula_nu = nu_i
        if float(self.ort_timeout_sec) <= 0.0:
            raise ValueError(f"ort_timeout_sec must be > 0, got {self.ort_timeout_sec}")
        self.ort_timeout_sec = float(self.ort_timeout_sec)
        self.cancel_max_missing_frac = float(self.cancel_max_missing_frac)


def load_rtrm_spec_manifest(manifest_path: Path, *, label_override: str | None = None) -> RtrmSpec:
    """Load an `RtrmSpec` from a JSON manifest file."""
    mp = manifest_path.resolve()
    if not mp.exists():
        raise FileNotFoundError(f"RTRM manifest not found: {mp}")
    data = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"RTRM manifest must be a JSON object: {mp}")
    raw_onnx = None
    if "model.onnx" in data and "onnx_path" not in data:
        raw_onnx = data["model.onnx"]
    elif "onnx_path" in data:
        raw_onnx = data["onnx_path"]
    elif "onnx" in data:
        raw_onnx = data["onnx"]
    elif str(data.get("backend", "ort")) == "native_cpu" and data.get("rtrmbin_path"):
        raw_onnx = data["rtrmbin_path"]
    else:
        raise ValueError(f"RTRM manifest missing required 'onnx_path' (or 'model.onnx'): {mp}")

    base = mp.parent
    onnx_path = _resolve_path(raw_onnx, base)
    scaler_raw = data.get("scaler_path", data.get("scaler_stats"))
    cancel_raw = data.get("cancel_lgbm_path", data.get("cancel_lgbm"))
    cancel_meta_raw = data.get("cancel_lgbm_meta_path", data.get("cancel_lgbm_meta"))
    rtrmbin_raw = data.get("rtrmbin_path")

    raw_label = label_override or str(data.get("label") or data.get("name") or f"rtrm_{mp.stem}")
    copula_nu_raw = data.get("copula_nu")
    return RtrmSpec(
        label=raw_label,
        onnx_path=onnx_path,
        scaler_path=_resolve_path(scaler_raw, base) if scaler_raw else None,
        cancel_lgbm_path=_resolve_path(cancel_raw, base) if cancel_raw else None,
        cancel_lgbm_features=list(data["cancel_lgbm_features"]) if data.get("cancel_lgbm_features") is not None else None,
        cancel_lgbm_meta_path=_resolve_path(cancel_meta_raw, base) if cancel_meta_raw else None,
        agg_mode=str(data.get("agg_mode", "scatter_max")),
        chunk_size=int(data.get("chunk_size", 4096)),
        copula_nu=int(copula_nu_raw) if copula_nu_raw is not None else None,
        floor_bias_indicator=float(data.get("floor_bias_indicator", 0.0)),
        feed_id=int(data.get("feed_id", 0)),
        trip_len=int(data.get("trip_len", 16)),
        deg_max=int(data.get("deg_max", 8)),
        expected_num_cols=list(data["expected_num_cols"]) if data.get("expected_num_cols") is not None else None,
        expected_mask_cols=list(data["expected_mask_cols"]) if data.get("expected_mask_cols") is not None else None,
        allow_feature_pad_slice=bool(data.get("allow_feature_pad_slice", False)),
        x_mask_missing_is_one=bool(data.get("x_mask_missing_is_one", False)),
        ort_python=str(data["ort_python"]) if data.get("ort_python") else None,
        ort_timeout_sec=float(data.get("ort_timeout_sec", 300.0)),
        cancel_max_missing_frac=float(data.get("cancel_max_missing_frac", 0.10)),
        backend=str(data.get("backend", "ort")),
        rtrmbin_path=_resolve_path(rtrmbin_raw, base) if rtrmbin_raw else None,
        fp16_ecsr=bool(data.get("fp16_ecsr", False)),
    )


def parse_rtrm_gen_entry(
    entry: str,
    *,
    spec_map: dict[str, RtrmSpec] | None = None,
) -> tuple[str, RtrmSpec] | None:
    """Parse an opt-in `--gens` entry referencing an `.rtrm` model.

    Supported forms:
      - `rtrm:<path_to_onnx_or_manifest>`
      - `rtrm_<alias>:<path_to_onnx_or_manifest>`
      - `rtrm` or `<label>` present in `spec_map` (from `--rtrm-spec`)

    Returns `None` for legacy generation names (e.g. `v3`, `v4`, `v5`, `v6`, `v7`).
    """
    s = entry.strip()
    if spec_map and s in spec_map:
        sp = spec_map[s]
        return sp.label, sp
    if ":" not in s:
        return None
    prefix, raw_path = s.split(":", 1)
    prefix = prefix.strip()
    raw_path = raw_path.strip()
    if prefix != "rtrm" and not prefix.startswith("rtrm_"):
        return None
    if not raw_path:
        raise ValueError(f"Empty path in .rtrm generation entry: {entry!r}")

    target = _resolve_path(raw_path)
    label_override = None if prefix == "rtrm" else prefix
    if target.suffix.lower() == ".json":
        spec = load_rtrm_spec_manifest(target, label_override=label_override)
        return spec.label, spec

    label = prefix if prefix != "rtrm" else "rtrm"
    base_spec = (spec_map or {}).get(label)
    if base_spec is not None:
        spec = RtrmSpec(
            label=label,
            onnx_path=target,
            scaler_path=base_spec.scaler_path,
            cancel_lgbm_path=base_spec.cancel_lgbm_path,
            cancel_lgbm_features=base_spec.cancel_lgbm_features,
            cancel_lgbm_meta_path=base_spec.cancel_lgbm_meta_path,
            agg_mode=base_spec.agg_mode,
            chunk_size=base_spec.chunk_size,
            copula_nu=base_spec.copula_nu,
            floor_bias_indicator=base_spec.floor_bias_indicator,
            feed_id=base_spec.feed_id,
            trip_len=base_spec.trip_len,
            deg_max=base_spec.deg_max,
            expected_num_cols=base_spec.expected_num_cols,
            expected_mask_cols=base_spec.expected_mask_cols,
            allow_feature_pad_slice=base_spec.allow_feature_pad_slice,
            x_mask_missing_is_one=base_spec.x_mask_missing_is_one,
            ort_python=base_spec.ort_python,
            ort_timeout_sec=base_spec.ort_timeout_sec,
            cancel_max_missing_frac=base_spec.cancel_max_missing_frac,
            backend=base_spec.backend,
            rtrmbin_path=base_spec.rtrmbin_path,
            fp16_ecsr=base_spec.fp16_ecsr,
        )
    else:
        spec = RtrmSpec(label=label, onnx_path=target)
    return spec.label, spec


def _default_scaler_candidates(onnx_path: Path) -> list[Path]:
    return [
        onnx_path.parent / "scaler_stats.pt",
        ROOT / "data" / "processed" / "gnn_cache_v2" / "scaler_stats.pt",
        ROOT / "data" / "processed" / "gnn_cache_v7" / "scaler_stats.pt",
    ]


def resolve_ort_python(explicit: str | None = None) -> str | None:
    """Return a Python executable path with `onnxruntime` if in-process import fails."""
    if explicit:
        return explicit
    try:
        import onnxruntime  # noqa: F401
        return None  # Run in-process
    except ImportError:
        pass
    env_py = os.environ.get("RTRM_ORT_PYTHON")
    if env_py and Path(env_py).exists():
        return env_py
    for cand in (
        ROOT / ".tmp" / "onnx_venv" / "bin" / "python",
        Path.cwd() / ".tmp" / "onnx_venv" / "bin" / "python",
    ):
        if cand.exists():
            return str(cand)
    raise RuntimeError(
        "onnxruntime is not installed in the current Python environment and no ORT venv was found. "
        "Set `ort_python` in the manifest, set `RTRM_ORT_PYTHON`, or create `.tmp/onnx_venv`."
    )


def student_nu_to_even_int(raw_nu: float) -> int:
    """Round learned continuous `student_nu` to the nearest even integer in `[2, 30]`."""
    if not math.isfinite(raw_nu) or raw_nu < 2.0:
        return 0
    clamped = min(30.0, max(2.0, float(raw_nu)))
    even = int(round(clamped / 2.0) * 2)
    return max(2, min(30, even))


# ---------------------------------------------------------------------------
# Hurdle-MoLN -> 20-Bin PMF Discretization
# ---------------------------------------------------------------------------


def discretize_hurdle_moln_to_pmf20(
    w0: np.ndarray,
    w_mix: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    delta: float = HURDLE_DELTA,
    t_max: float = HURDLE_T_MAX,
    sigma_min: float = HURDLE_SIGMA_MIN,
    bin_edges: np.ndarray | None = None,
) -> np.ndarray:
    """Discretize Hurdle-MoLN parameters onto `BIN_EDGES` (20 bins).

    Exact frozen Gate 0 parameterization:
      - Shifted log-normal components on `Y - delta` with `delta=-15.0`.
      - Right-censored at `T_max=240.0` (`CDF(y) = 1.0` for `y >= t_max`).
      - `sigma` clamped to `[sigma_min=0.02, 1.5]`, `mu` clamped to `[-3.0, 7.0]`.
      - Exact Dirac spike at `0.0` (`half_w=0.0`): `P(Y <= y) += w0 * 1[y >= 0.0]`.
    """
    from scipy.special import ndtr

    if bin_edges is None:
        from pipeline.models.common import BIN_EDGES as _BIN_EDGES

        bin_edges = _BIN_EDGES
    w0_arr = np.asarray(w0, dtype=np.float64)
    if w0_arr.ndim == 2:
        w0_1d = w0_arr[:, 0]
    else:
        w0_1d = w0_arr.reshape(-1)

    wm_arr = np.asarray(w_mix, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    sig_arr = np.asarray(sigma, dtype=np.float64)

    n = int(w0_1d.shape[0])
    n_bins = int(len(bin_edges) - 1)
    if n == 0:
        return np.zeros((0, n_bins), dtype=np.float64)

    if wm_arr.shape != mu_arr.shape or wm_arr.shape != sig_arr.shape or wm_arr.shape[0] != n:
        raise ValueError(
            f"Shape mismatch in Hurdle-MoLN params: w0={w0_arr.shape}, "
            f"w_mix={wm_arr.shape}, mu={mu_arr.shape}, sigma={sig_arr.shape}"
        )

    # Guard against NaN/Inf and minor FP32 weight drift
    w0_c = np.clip(np.nan_to_num(w0_1d, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    wm_c = np.maximum(np.nan_to_num(wm_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    tot_w = w0_c + np.sum(wm_c, axis=1)
    bad_tot = tot_w <= 1e-12
    if np.any(bad_tot):
        w0_c = w0_c.copy()
        w0_c[bad_tot] = 1.0
        tot_w = np.where(bad_tot, 1.0, tot_w)
    w0_c = w0_c / tot_w
    wm_c = wm_c / tot_w[:, None]

    mu_c = np.clip(np.nan_to_num(mu_arr, nan=0.0, posinf=7.0, neginf=-3.0), -3.0, 7.0)
    sig_c = np.clip(
        np.nan_to_num(sig_arr, nan=sigma_min, posinf=1.5, neginf=sigma_min),
        sigma_min,
        1.5,
    )

    inner_edges = np.asarray(bin_edges[1:-1], dtype=np.float64)
    cdf_inner = np.empty((n, len(inner_edges)), dtype=np.float64)
    for k, edge_val in enumerate(inner_edges):
        e = float(edge_val)
        if e >= t_max:
            cdf_inner[:, k] = 1.0
            continue
        u0_cdf = 1.0 if e >= 0.0 else 0.0
        y_t = e - float(delta)
        if y_t <= 0.0:
            ln_cdf = 0.0
        else:
            z = (math.log(y_t) - mu_c) / sig_c
            ln_cdf = np.sum(wm_c * ndtr(z), axis=1)
        cdf_inner[:, k] = np.clip(w0_c * u0_cdf + ln_cdf, 0.0, 1.0)

    # Enforce monotonic CDF before differencing
    np.maximum.accumulate(cdf_inner, axis=1, out=cdf_inner)
    cdf_full = np.empty((n, n_bins + 1), dtype=np.float64)
    cdf_full[:, 0] = 0.0
    cdf_full[:, 1:-1] = cdf_inner
    cdf_full[:, -1] = 1.0

    pmf = np.maximum(np.diff(cdf_full, axis=1), 0.0)
    row_sum = np.sum(pmf, axis=1, keepdims=True)
    zero_rows = row_sum[:, 0] <= 1e-12
    if np.any(zero_rows):
        pmf[zero_rows] = 0.0
        pmf[zero_rows, 0] = 1.0
        row_sum[zero_rows, 0] = 1.0
    pmf /= row_sum
    return pmf


# ---------------------------------------------------------------------------
# Feature Alignment (Strict Error Unless Explicitly Opted In)
# ---------------------------------------------------------------------------


def align_features_to_onnx(
    x_num: np.ndarray,
    x_mask: np.ndarray,
    *,
    expected_n_num: int,
    expected_n_mask: int,
    num_cols: Sequence[str] | None = None,
    mask_cols: Sequence[str] | None = None,
    manifest_num_cols: Sequence[str] | None = None,
    manifest_mask_cols: Sequence[str] | None = None,
    allow_pad_slice: bool = False,
    onnx_label: str = "model.onnx",
) -> tuple[np.ndarray, np.ndarray]:
    """Align `(x_num, x_mask)` to ONNX input dimensions.

    Fails loudly with `ValueError` on width mismatch unless the manifest explicitly
    declares `expected_num_cols` / `expected_mask_cols` (name-based alignment) or
    explicitly enables `allow_feature_pad_slice=True`.
    """
    def _align_one(
        arr: np.ndarray,
        exp_dim: int,
        kind: str,
        src_cols: Sequence[str] | None,
        exp_cols: Sequence[str] | None,
    ) -> np.ndarray:
        arr_f = np.asarray(arr, dtype=np.float32)
        if arr_f.ndim != 2:
            raise ValueError(f"{kind} must be 2D [N, F], got shape {arr_f.shape} for {onnx_label}")
        n_rows, act_dim = arr_f.shape
        if exp_cols is not None:
            if len(exp_cols) != exp_dim:
                raise ValueError(
                    f"{kind} manifest column list length ({len(exp_cols)}) does not match "
                    f"ONNX input width ({exp_dim}) for {onnx_label}"
                )
            if src_cols is None:
                raise ValueError(
                    f"{kind} manifest declares expected columns for {onnx_label}, "
                    f"but live source column names were not provided."
                )
            src_pos = {str(c): i for i, c in enumerate(src_cols)}
            out = np.zeros((n_rows, exp_dim), dtype=np.float32)
            missing = 0
            for dst_i, col in enumerate(exp_cols):
                si = src_pos.get(str(col))
                if si is not None and si < act_dim:
                    out[:, dst_i] = arr_f[:, si]
                else:
                    missing += 1
            if missing > 0:
                log.warning(
                    "[rtrm] %s %s aligned by manifest names: %d/%d columns zero-filled (actual=%d)",
                    onnx_label,
                    kind,
                    missing,
                    exp_dim,
                    act_dim,
                )
            return out

        if act_dim == exp_dim:
            return arr_f

        if not allow_pad_slice:
            raise ValueError(
                f"{kind} feature-count mismatch for {onnx_label}: live got {act_dim} columns, "
                f"ONNX expects {exp_dim}. Provide matching scaler_stats.pt, declare "
                f"'expected_{'num' if kind == 'x_num' else 'mask'}_cols' in the manifest JSON, "
                f"or set 'allow_feature_pad_slice': true explicitly."
            )

        log.warning(
            "[rtrm] %s %s pad/slice fallback enabled: actual=%d -> expected=%d",
            onnx_label,
            kind,
            act_dim,
            exp_dim,
        )
        if act_dim > exp_dim:
            return np.ascontiguousarray(arr_f[:, :exp_dim], dtype=np.float32)
        out = np.zeros((n_rows, exp_dim), dtype=np.float32)
        out[:, :act_dim] = arr_f
        return out

    x_num_out = _align_one(x_num, int(expected_n_num), "x_num", num_cols, manifest_num_cols)
    x_mask_out = _align_one(x_mask, int(expected_n_mask), "x_mask", mask_cols, manifest_mask_cols)
    return x_num_out, x_mask_out


# ---------------------------------------------------------------------------
# Graph Construction & Trip-Group Packing Helpers (Pure NumPy)
# ---------------------------------------------------------------------------


def build_trip_groups_from_edges(
    n_nodes: int,
    trip_src: np.ndarray,
    trip_dst: np.ndarray,
    trip_len: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy trip-chain grouping matching `train_rtrm_bakeoff._build_trip_groups_from_edges`."""
    if n_nodes <= 0:
        return np.zeros((0, 1), dtype=np.int64), np.zeros((0, 1), dtype=np.float32)
    nxt: dict[int, int] = {}
    has_prev: set[int] = set()
    for s, d in zip(trip_src.tolist(), trip_dst.tolist()):
        if s == d or s < 0 or d < 0 or s >= n_nodes or d >= n_nodes:
            continue
        if s not in nxt and d not in has_prev:
            nxt[s] = d
            has_prev.add(d)

    visited = np.zeros(n_nodes, dtype=np.bool_)
    groups: list[list[int]] = []

    def _emit_chain(start: int) -> None:
        chain: list[int] = []
        cur: int | None = start
        while cur is not None and not visited[cur]:
            visited[cur] = True
            chain.append(cur)
            if len(chain) == trip_len:
                groups.append(chain)
                chain = []
            cur = nxt.get(cur)
        if chain:
            groups.append(chain)

    for node in range(n_nodes):
        if node not in has_prev and node in nxt and not visited[node]:
            _emit_chain(node)
    for node in range(n_nodes):
        if not visited[node]:
            _emit_chain(node)

    max_s = max(1, min(trip_len, max(len(g) for g in groups)))
    trip_node_idx = np.zeros((len(groups), max_s), dtype=np.int64)
    trip_valid = np.zeros((len(groups), max_s), dtype=np.float32)
    for gi, g in enumerate(groups):
        ln = len(g)
        trip_node_idx[gi, :ln] = g
        trip_valid[gi, :ln] = 1.0
    return trip_node_idx, trip_valid


def coo_to_padded_nbrs(
    n_nodes: int,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_type: np.ndarray,
    edge_attr: np.ndarray,
    deg_max: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert COO edges to bounded-degree padded `[N, D]` neighbor tensors."""
    attr_dim = int(edge_attr.shape[1]) if edge_attr.ndim == 2 else EDGE_ATTR_DIM
    nbr_src = np.arange(n_nodes, dtype=np.int64)[:, None].repeat(deg_max, axis=1)
    nbr_type = np.zeros((n_nodes, deg_max), dtype=np.int64)
    nbr_attr = np.zeros((n_nodes, deg_max, attr_dim), dtype=np.float32)
    nbr_mask = np.zeros((n_nodes, deg_max), dtype=np.float32)
    if len(edge_dst) == 0:
        if n_nodes > 0:
            nbr_mask[:, 0] = 1.0
        return nbr_src, nbr_type, nbr_attr, nbr_mask

    counts = np.zeros(n_nodes, dtype=np.int32)
    for k in range(len(edge_dst)):
        d = int(edge_dst[k])
        if d < 0 or d >= n_nodes:
            continue
        c = int(counts[d])
        if c < deg_max:
            nbr_src[d, c] = int(edge_src[k])
            nbr_type[d, c] = int(edge_type[k])
            nbr_attr[d, c] = edge_attr[k]
            nbr_mask[d, c] = 1.0
            counts[d] = c + 1
    empty = counts == 0
    if np.any(empty):
        nbr_mask[empty, 0] = 1.0
    return nbr_src, nbr_type, nbr_attr, nbr_mask


def pack_edge_dicts_to_coo(
    edge_index_dict: dict[str, np.ndarray],
    edge_attr_dict: dict[str, np.ndarray],
    *,
    edge_attr_dim: int = EDGE_ATTR_DIM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack typed heterogeneous edge dicts into unified COO arrays in `EDGE_TYPES_V2` order."""
    srcs, dsts, types, attrs = [], [], [], []
    for et_i, et in enumerate(EDGE_TYPES_V2):
        ei = edge_index_dict.get(et)
        ea = edge_attr_dict.get(et)
        if ei is None or ei.size == 0 or ei.shape[1] == 0:
            continue
        e_cnt = int(ei.shape[1])
        srcs.append(np.asarray(ei[0], dtype=np.int64))
        dsts.append(np.asarray(ei[1], dtype=np.int64))
        types.append(np.full(e_cnt, et_i, dtype=np.int64))
        if ea is None or ea.size == 0:
            ea_f = np.zeros((e_cnt, edge_attr_dim), dtype=np.float32)
        else:
            ea_f = np.nan_to_num(
                np.asarray(ea, dtype=np.float32), nan=0.0, posinf=240.0, neginf=-240.0
            )
            if ea_f.shape[1] < edge_attr_dim:
                pad = np.zeros((e_cnt, edge_attr_dim - ea_f.shape[1]), dtype=np.float32)
                ea_f = np.concatenate([ea_f, pad], axis=1)
            elif ea_f.shape[1] > edge_attr_dim:
                ea_f = ea_f[:, :edge_attr_dim]
        attrs.append(ea_f)

    if not srcs:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, edge_attr_dim), dtype=np.float32),
        )
    return (
        np.concatenate(srcs),
        np.concatenate(dsts),
        np.concatenate(types),
        np.concatenate(attrs, axis=0),
    )


# ---------------------------------------------------------------------------
# Chunked ORT CPU FP32 Inference
# ---------------------------------------------------------------------------


def _slice_trip_groups_for_chunk(
    trip_node_idx: np.ndarray,
    trip_valid: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice & remap `trip_node_idx` / `trip_valid` strictly into local `[0, end - start)`."""
    n_c = end - start
    if trip_node_idx.size == 0:
        return np.arange(n_c, dtype=np.int64)[:, None], np.ones((n_c, 1), dtype=np.float32)

    valid_bool = np.asarray(trip_valid, dtype=np.float32) > 0.5
    in_chunk = valid_bool & (trip_node_idx >= start) & (trip_node_idx < end)
    row_has_any = np.any(in_chunk, axis=1)
    if not np.any(row_has_any):
        return np.arange(n_c, dtype=np.int64)[:, None], np.ones((n_c, 1), dtype=np.float32)

    sub_idx = trip_node_idx[row_has_any]
    sub_mask = in_chunk[row_has_any]
    remapped = np.where(sub_mask, sub_idx - start, 0).astype(np.int64)
    new_valid = sub_mask.astype(np.float32)

    # Ensure every node in [0, n_c) stays covered by at least one valid slot if absent
    covered = np.zeros(n_c, dtype=np.bool_)
    if np.any(sub_mask):
        covered[remapped[sub_mask]] = True
    missing = np.flatnonzero(~covered)
    if missing.size > 0:
        width = remapped.shape[1]
        extra_idx = np.zeros((missing.size, width), dtype=np.int64)
        extra_val = np.zeros((missing.size, width), dtype=np.float32)
        extra_idx[:, 0] = missing
        extra_val[:, 0] = 1.0
        remapped = np.concatenate([remapped, extra_idx], axis=0)
        new_valid = np.concatenate([new_valid, extra_val], axis=0)

    # Trim trailing all-invalid columns for minimal compute
    active_cols = np.any(new_valid > 0.5, axis=0)
    if np.any(active_cols):
        last_col = int(np.max(np.flatnonzero(active_cols))) + 1
        remapped = remapped[:, :last_col]
        new_valid = new_valid[:, :last_col]
    return np.ascontiguousarray(remapped), np.ascontiguousarray(new_valid)


def count_dropped_cross_chunk_edges(
    feed: dict[str, np.ndarray],
    chunk_size: int,
    *,
    agg_mode: str = "scatter_max",
) -> tuple[int, int]:
    """Count `(dropped_cross_chunk_edges, total_edges)` for contiguous node chunking."""
    n_total = int(feed["x_num"].shape[0])
    cs = max(1, int(chunk_size))
    if agg_mode == "padded_reducemax":
        ns = np.asarray(feed["nbr_src"], dtype=np.int64)
        nm = np.asarray(feed["nbr_mask"], dtype=np.float32) > 0.5
        total = int(np.sum(nm))
        if n_total <= cs or total == 0:
            return 0, total
        dst_chunk = (np.arange(n_total, dtype=np.int64) // cs)[:, None]
        src_chunk = ns // cs
        dropped = int(np.sum(nm & (src_chunk != dst_chunk)))
        return dropped, total

    es = np.asarray(feed["edge_src"], dtype=np.int64)
    ed = np.asarray(feed["edge_dst"], dtype=np.int64)
    total = int(es.size)
    if n_total <= cs or total == 0:
        return 0, total
    dropped = int(np.sum((es // cs) != (ed // cs)))
    return dropped, total


def make_chunk_feed(
    feed: dict[str, np.ndarray],
    start: int,
    end: int,
    *,
    agg_mode: str = "scatter_max",
    stats_out: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Slice a full-graph feed dict into a contiguous node chunk `[start, end)`."""
    n_c = end - start
    t_idx, t_val = _slice_trip_groups_for_chunk(
        feed["trip_node_idx"], feed["trip_valid"], start, end
    )
    chunk: dict[str, np.ndarray] = {
        "x_num": np.ascontiguousarray(feed["x_num"][start:end], dtype=np.float32),
        "x_mask": np.ascontiguousarray(feed["x_mask"][start:end], dtype=np.float32),
        "x_cat": np.ascontiguousarray(feed["x_cat"][start:end], dtype=np.int64),
        "trip_node_idx": t_idx,
        "trip_valid": t_val,
        "feed_id": np.ascontiguousarray(feed["feed_id"][start:end], dtype=np.int64),
        "floor_bias_indicator": np.ascontiguousarray(
            feed["floor_bias_indicator"][start:end], dtype=np.float32
        ),
    }
    if "prior_vec" in feed:
        chunk["prior_vec"] = np.ascontiguousarray(feed["prior_vec"][start:end], dtype=np.float32)

    if agg_mode == "padded_reducemax":
        ns = np.asarray(feed["nbr_src"][start:end], dtype=np.int64)
        nt = np.asarray(feed["nbr_type"][start:end], dtype=np.int64)
        na = np.asarray(feed["nbr_attr"][start:end], dtype=np.float32)
        nm = np.asarray(feed["nbr_mask"][start:end], dtype=np.float32)
        valid_orig = nm > 0.5
        in_c = valid_orig & (ns >= start) & (ns < end)
        if stats_out is not None:
            stats_out["kept_edges"] = int(np.sum(in_c))
            stats_out["dropped_edges"] = int(np.sum(valid_orig & (~in_c)))
        ns_local = np.where(in_c, ns - start, np.arange(n_c, dtype=np.int64)[:, None])
        nm_local = in_c.astype(np.float32)
        empty = np.sum(nm_local, axis=1) <= 0.5
        if np.any(empty):
            nm_local[empty, 0] = 1.0
        chunk["nbr_src"] = np.ascontiguousarray(ns_local)
        chunk["nbr_type"] = np.ascontiguousarray(np.where(in_c, nt, 0), dtype=np.int64)
        chunk["nbr_attr"] = np.ascontiguousarray(np.where(in_c[:, :, None], na, 0.0))
        chunk["nbr_mask"] = np.ascontiguousarray(nm_local)
    else:
        es = np.asarray(feed["edge_src"], dtype=np.int64)
        ed = np.asarray(feed["edge_dst"], dtype=np.int64)
        et = np.asarray(feed["edge_type"], dtype=np.int64)
        ea = np.asarray(feed["edge_attr"], dtype=np.float32)
        if es.size > 0:
            keep = (es >= start) & (es < end) & (ed >= start) & (ed < end)
            if stats_out is not None:
                touch = ((es >= start) & (es < end)) | ((ed >= start) & (ed < end))
                stats_out["kept_edges"] = int(np.sum(keep))
                stats_out["dropped_edges"] = int(np.sum(touch & (~keep)))
            chunk["edge_src"] = np.ascontiguousarray(es[keep] - start, dtype=np.int64)
            chunk["edge_dst"] = np.ascontiguousarray(ed[keep] - start, dtype=np.int64)
            chunk["edge_type"] = np.ascontiguousarray(et[keep], dtype=np.int64)
            chunk["edge_attr"] = np.ascontiguousarray(ea[keep], dtype=np.float32)
        else:
            if stats_out is not None:
                stats_out["kept_edges"] = 0
                stats_out["dropped_edges"] = 0
            attr_dim = int(ea.shape[1]) if ea.ndim == 2 else EDGE_ATTR_DIM
            chunk["edge_src"] = np.zeros(0, dtype=np.int64)
            chunk["edge_dst"] = np.zeros(0, dtype=np.int64)
            chunk["edge_type"] = np.zeros(0, dtype=np.int64)
            chunk["edge_attr"] = np.zeros((0, attr_dim), dtype=np.float32)
    return chunk


def create_ort_cpu_session(onnx_path: Path, *, n_threads: int = 4) -> Any:
    """Create a memory-bounded CPU FP32 ONNX Runtime session (`<2 GB` RSS safe)."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(n_threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def run_chunked_ort_inference_inproc(
    session: Any,
    feed: dict[str, np.ndarray],
    *,
    chunk_size: int = 4096,
    agg_mode: str = "scatter_max",
    expected_num_cols: Sequence[str] | None = None,
    expected_mask_cols: Sequence[str] | None = None,
    src_num_cols: Sequence[str] | None = None,
    src_mask_cols: Sequence[str] | None = None,
    allow_pad_slice: bool = False,
    onnx_label: str = "model.onnx",
    chunk_stats_out: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Run chunked ORT CPU FP32 inference and concatenate outputs in exact node order."""
    in_meta = {i.name: i for i in session.get_inputs()}
    exp_n_num = int(in_meta["x_num"].shape[1]) if "x_num" in in_meta and isinstance(in_meta["x_num"].shape[1], int) else int(feed["x_num"].shape[1])
    exp_n_mask = int(in_meta["x_mask"].shape[1]) if "x_mask" in in_meta and isinstance(in_meta["x_mask"].shape[1], int) else int(feed["x_mask"].shape[1])

    x_num_al, x_mask_al = align_features_to_onnx(
        feed["x_num"],
        feed["x_mask"],
        expected_n_num=exp_n_num,
        expected_n_mask=exp_n_mask,
        num_cols=src_num_cols,
        mask_cols=src_mask_cols,
        manifest_num_cols=expected_num_cols,
        manifest_mask_cols=expected_mask_cols,
        allow_pad_slice=allow_pad_slice,
        onnx_label=onnx_label,
    )
    aligned_feed = dict(feed)
    aligned_feed["x_num"] = x_num_al
    aligned_feed["x_mask"] = x_mask_al

    out_names = [o.name for o in session.get_outputs()]
    in_names = [i.name for i in session.get_inputs()]
    n_total = int(x_num_al.shape[0])
    if n_total == 0:
        if chunk_stats_out is not None:
            chunk_stats_out.update({"n_nodes": 0, "n_chunks": 0, "total_edges": 0, "dropped_cross_chunk_edges": 0})
        return {
            "w0": np.zeros((0, 1), dtype=np.float32),
            "w_mix": np.zeros((0, 4), dtype=np.float32),
            "mu": np.zeros((0, 4), dtype=np.float32),
            "sigma": np.zeros((0, 4), dtype=np.float32),
            "p_cancel": np.zeros((0, 1), dtype=np.float32),
            "factors": np.zeros((0, FACTOR_DIM), dtype=np.float32),
            "student_nu": np.zeros((1,), dtype=np.float32),
        }

    cs = max(1, int(chunk_size))
    dropped_edges, total_edges = count_dropped_cross_chunk_edges(aligned_feed, cs, agg_mode=agg_mode)
    n_chunks = (n_total + cs - 1) // cs
    if dropped_edges > 0:
        log.warning(
            "[rtrm] %s chunk_size=%d across %d nodes (%d chunks) dropped %d/%d cross-chunk edges (%.2f%%)",
            onnx_label,
            cs,
            n_total,
            n_chunks,
            dropped_edges,
            total_edges,
            100.0 * dropped_edges / max(1, total_edges),
        )
    if chunk_stats_out is not None:
        chunk_stats_out.update(
            {
                "n_nodes": n_total,
                "n_chunks": n_chunks,
                "total_edges": total_edges,
                "dropped_cross_chunk_edges": dropped_edges,
            }
        )

    accum: dict[str, list[np.ndarray]] = {}
    student_nu_val: np.ndarray | None = None

    if "prior_vec" in in_names and "prior_vec" not in aligned_feed:
        raise ValueError(
            f"ONNX model {onnx_label!r} expects input 'prior_vec' (lgb_prior mode), "
            "but 'prior_vec' was not supplied in feed."
        )
    if "prior_vec" in in_names:
        pv = np.asarray(aligned_feed["prior_vec"], dtype=np.float32)
        if pv.ndim != 2 or pv.shape[0] != n_total:
            raise ValueError(
                f"Expected 'prior_vec' shape ({n_total}, D) for {onnx_label!r}, got {pv.shape}"
            )
        exp_prior_dim = in_meta["prior_vec"].shape[1]
        if isinstance(exp_prior_dim, int) and pv.shape[1] != exp_prior_dim:
            raise ValueError(
                f"Expected 'prior_vec' width {exp_prior_dim} for {onnx_label!r}, got {pv.shape[1]}"
            )
        aligned_feed["prior_vec"] = np.ascontiguousarray(pv, dtype=np.float32)

    for s in range(0, n_total, cs):
        e = min(n_total, s + cs)
        if s == 0 and e == n_total:
            c_feed = aligned_feed
        else:
            c_feed = make_chunk_feed(aligned_feed, s, e, agg_mode=agg_mode)
        ort_in = {k: c_feed[k] for k in in_names}
        outs = session.run(out_names, ort_in)
        for nm, arr in zip(out_names, outs):
            if nm == "student_nu":
                if student_nu_val is None:
                    student_nu_val = np.asarray(arr, dtype=np.float32).reshape(1)
                continue
            accum.setdefault(nm, []).append(np.asarray(arr, dtype=np.float32))

    result = {nm: np.concatenate(parts, axis=0) for nm, parts in accum.items()}
    result["student_nu"] = student_nu_val if student_nu_val is not None else np.zeros((1,), dtype=np.float32)
    return result


def run_chunked_ort_inference(
    onnx_path: Path,
    feed: dict[str, np.ndarray],
    *,
    n_threads: int = 4,
    chunk_size: int = 4096,
    agg_mode: str = "scatter_max",
    expected_num_cols: Sequence[str] | None = None,
    expected_mask_cols: Sequence[str] | None = None,
    src_num_cols: Sequence[str] | None = None,
    src_mask_cols: Sequence[str] | None = None,
    allow_pad_slice: bool = False,
    ort_python: str | None = None,
    timeout_sec: float = 300.0,
    session: Any | None = None,
    chunk_stats_out: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Run chunked ORT CPU FP32 inference in-process or via isolated `ort_python` subprocess."""
    if session is not None:
        return run_chunked_ort_inference_inproc(
            session,
            feed,
            chunk_size=chunk_size,
            agg_mode=agg_mode,
            expected_num_cols=expected_num_cols,
            expected_mask_cols=expected_mask_cols,
            src_num_cols=src_num_cols,
            src_mask_cols=src_mask_cols,
            allow_pad_slice=allow_pad_slice,
            onnx_label=onnx_path.name,
            chunk_stats_out=chunk_stats_out,
        )

    sub_py = resolve_ort_python(ort_python)
    if sub_py is None:
        sess = create_ort_cpu_session(onnx_path, n_threads=n_threads)
        return run_chunked_ort_inference_inproc(
            sess,
            feed,
            chunk_size=chunk_size,
            agg_mode=agg_mode,
            expected_num_cols=expected_num_cols,
            expected_mask_cols=expected_mask_cols,
            src_num_cols=src_num_cols,
            src_mask_cols=src_mask_cols,
            allow_pad_slice=allow_pad_slice,
            onnx_label=onnx_path.name,
            chunk_stats_out=chunk_stats_out,
        )

    n_total = int(feed["x_num"].shape[0])
    cs = max(1, int(chunk_size))
    dropped_edges, total_edges = count_dropped_cross_chunk_edges(feed, cs, agg_mode=agg_mode)
    n_chunks = (n_total + cs - 1) // cs if n_total > 0 else 0
    if dropped_edges > 0:
        log.warning(
            "[rtrm] %s chunk_size=%d across %d nodes (%d chunks) dropped %d/%d cross-chunk edges (%.2f%%)",
            onnx_path.name,
            cs,
            n_total,
            n_chunks,
            dropped_edges,
            total_edges,
            100.0 * dropped_edges / max(1, total_edges),
        )
    if chunk_stats_out is not None:
        chunk_stats_out.update(
            {
                "n_nodes": n_total,
                "n_chunks": n_chunks,
                "total_edges": total_edges,
                "dropped_cross_chunk_edges": dropped_edges,
            }
        )

    with tempfile.TemporaryDirectory(prefix="rtrm_ort_") as td:
        td_p = Path(td)
        in_npz = td_p / "in.npz"
        out_npz = td_p / "out.npz"
        meta_json = td_p / "meta.json"
        np.savez(in_npz, **feed)
        meta_json.write_text(
            json.dumps(
                {
                    "expected_num_cols": list(expected_num_cols) if expected_num_cols is not None else None,
                    "expected_mask_cols": list(expected_mask_cols) if expected_mask_cols is not None else None,
                    "src_num_cols": list(src_num_cols) if src_num_cols is not None else None,
                    "src_mask_cols": list(src_mask_cols) if src_mask_cols is not None else None,
                    "allow_pad_slice": bool(allow_pad_slice),
                }
            ),
            encoding="utf-8",
        )
        cmd = [
            sub_py,
            str(Path(__file__).resolve()),
            "--ort-worker",
            "--onnx",
            str(onnx_path),
            "--in-npz",
            str(in_npz),
            "--out-npz",
            str(out_npz),
            "--meta-json",
            str(meta_json),
            "--threads",
            str(max(1, int(n_threads))),
            "--chunk-size",
            str(cs),
            "--agg-mode",
            str(agg_mode),
        ]
        sub_env = os.environ.copy()
        sub_env["OMP_NUM_THREADS"] = "1"
        sub_env["MKL_NUM_THREADS"] = "1"
        sub_env["OPENBLAS_NUM_THREADS"] = "1"
        try:
            proc = subprocess.run(
                cmd, env=sub_env, capture_output=True, text=True, timeout=float(timeout_sec)
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"ORT subprocess inference timed out after {float(timeout_sec):.1f}s for {onnx_path.name}"
            ) from exc
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"ORT subprocess inference failed (exit {proc.returncode}) for {onnx_path.name}: {err_msg}"
            )
        with np.load(out_npz, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# Optional `cancel_lgbm.txt` Hybrid Override Slot
# ---------------------------------------------------------------------------


class CancelLgbmOverride:
    """Optional LightGBM cancel booster overriding `.rtrm` ONNX `p_cancel` only."""

    def __init__(
        self,
        model_path: Path,
        *,
        feature_cols: Sequence[str] | None = None,
        meta_path: Path | None = None,
        n_threads: int = 4,
        max_missing_frac: float = 0.10,
    ) -> None:
        self.model_path = model_path.resolve()
        self.explicit_features = list(feature_cols) if feature_cols is not None else None
        self.meta_path = meta_path.resolve() if meta_path is not None else None
        self.n_threads = max(1, int(n_threads))
        self.max_missing_frac = float(max_missing_frac)
        self.booster: Any | None = None
        self.feature_cols: list[str] = []

    def load(self) -> None:
        if self.booster is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"cancel_lgbm override not found: {self.model_path}")
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=str(self.model_path))
        n_feat = int(self.booster.num_feature())

        resolved: list[str] | None = None
        if self.explicit_features is not None:
            resolved = list(self.explicit_features)
        else:
            cand_meta = self.meta_path or (self.model_path.parent / "meta.json")
            if cand_meta.exists():
                m_data = json.loads(cand_meta.read_text(encoding="utf-8"))
                if isinstance(m_data, dict) and isinstance(m_data.get("feature_cols"), list):
                    resolved = [str(c) for c in m_data["feature_cols"]]
        if resolved is None:
            b_names = [str(c) for c in self.booster.feature_name()]
            if b_names and not all(re.fullmatch(r"Column_\d+", c) for c in b_names):
                resolved = b_names

        if resolved is None:
            raise ValueError(
                f"Cannot resolve feature column names for cancel_lgbm override {self.model_path.name} "
                f"(expects {n_feat} features). Supply 'cancel_lgbm_features' or 'cancel_lgbm_meta_path' in manifest."
            )
        if len(resolved) != n_feat:
            raise ValueError(
                f"cancel_lgbm feature count mismatch for {self.model_path.name}: "
                f"feature list has {len(resolved)} columns, booster expects {n_feat}."
            )
        self.feature_cols = resolved

    def predict(self, feature_dict: dict[str, np.ndarray], n_rows: int) -> np.ndarray:
        self.load()
        assert self.booster is not None
        if n_rows == 0:
            return np.zeros(0, dtype=np.float64)
        X = np.empty((n_rows, len(self.feature_cols)), dtype=np.float32)
        missing_cols: list[str] = []
        for j, col in enumerate(self.feature_cols):
            arr = feature_dict.get(col)
            if arr is None:
                missing_cols.append(col)
                X[:, j] = np.nan
            else:
                X[:, j] = np.asarray(arr, dtype=np.float32)
        if missing_cols:
            miss_frac = len(missing_cols) / max(1, len(self.feature_cols))
            sample = ", ".join(missing_cols[:8])
            if len(missing_cols) > 8:
                sample += ", ..."
            msg = (
                f"cancel_lgbm override {self.model_path.name} missing "
                f"{len(missing_cols)}/{len(self.feature_cols)} features "
                f"({miss_frac:.1%}): [{sample}]"
            )
            log.warning("[rtrm] %s", msg)
            if miss_frac > self.max_missing_frac:
                raise ValueError(
                    f"{msg} (exceeds max_missing_frac={self.max_missing_frac:.1%})"
                )
        preds = self.booster.predict(X, num_threads=self.n_threads)
        return np.clip(np.asarray(preds, dtype=np.float64), 1e-6, 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# Drop-In Model Engine for `eval_live_vault_ab.py` / `run_inference_cycle`
# ---------------------------------------------------------------------------


class RtrmModelEngine:
    """Drop-in `.rtrm` ONNX engine conforming to `LiveModelEngine` contract."""

    def __init__(self, spec: RtrmSpec, n_threads: int = 4) -> None:
        self.spec = spec
        self.models_dir = spec.onnx_path.parent
        self.n_threads = max(1, int(n_threads))

        # Attributes expected by eval_live_vault_ab.py & run_inference_cycle
        self.active_tier: str = "rtrm_onnx"
        self.schema_version: str = "rtrm_1.0"
        self.has_v2_blend: bool = False
        self.copula_nu: int = int(spec.copula_nu) if spec.copula_nu is not None else 0
        self.copula_alpha: float = 1.0
        self.copula_alpha_by_regime_pair: dict[str, float] = {
            "FV->FV": 1.0,
            "FV->RV": 1.0,
            "RV->FV": 1.0,
            "RV->RV": 1.0,
        }
        self.is_v4: bool = False
        self.is_v5: bool = False
        self.is_v6: bool = False
        self.is_v7: bool = False
        self.has_iter7: bool = False
        self.has_iter9: bool = False
        self.has_hurdle_moln: bool = True
        self.has_seq_gnn: bool = True

        self.scaler_path: Path | None = spec.scaler_path
        self.scaler: dict[str, Any] | None = None
        self._session: Any | None = None
        self._native_engine: Any | None = None
        self._cancel_override: CancelLgbmOverride | None = None
        self.last_factor_L: np.ndarray | None = None
        self._last_gnn_out: dict[str, np.ndarray] | None = None
        self.last_chunk_stats: dict[str, int] = {}
        self.total_dropped_cross_chunk_edges: int = 0
        self.total_edges_seen: int = 0
        self._loaded: bool = False

    def load(self) -> str:
        if self._loaded:
            return self.active_tier
        if self.spec.backend != "native_cpu" and not self.spec.onnx_path.exists():
            raise FileNotFoundError(f".rtrm ONNX artifact not found: {self.spec.onnx_path}")

        scaler_p = self.spec.scaler_path
        if scaler_p is None:
            for cand in _default_scaler_candidates(self.spec.onnx_path):
                if cand.exists():
                    scaler_p = cand
                    break
        if scaler_p is None or not scaler_p.exists():
            raise FileNotFoundError(
                f"No scaler_stats.pt found for {self.spec.onnx_path.name}. "
                f"Specify 'scaler_path' in the --rtrm-spec JSON manifest."
            )
        self.scaler_path = scaler_p
        import torch

        raw_scaler = torch.load(scaler_p, map_location="cpu", weights_only=False)
        from pipeline.rt_inference_daemon import _extract_scaler_meta_np

        self.scaler = _extract_scaler_meta_np(raw_scaler)

        # Infer store family flags strictly for ReferenceStores selection if needed
        sc_parent = scaler_p.parent.name
        self.is_v7 = sc_parent == "gnn_cache_v7"
        self.is_v6 = self.is_v7 or sc_parent == "gnn_cache_v6"
        self.is_v5 = self.is_v6 or sc_parent == "gnn_cache_v5"

        if self.spec.cancel_lgbm_path is not None:
            self._cancel_override = CancelLgbmOverride(
                self.spec.cancel_lgbm_path,
                feature_cols=self.spec.cancel_lgbm_features,
                meta_path=self.spec.cancel_lgbm_meta_path,
                n_threads=self.n_threads,
                max_missing_frac=self.spec.cancel_max_missing_frac,
            )
            self._cancel_override.load()

        if self.spec.backend == "native_cpu":
            assert self.spec.rtrmbin_path is not None
            from pipeline.rtrm_native import NativeRtrmEngine

            self.active_tier = "rtrm_native_cpu"
            self._native_engine = NativeRtrmEngine(
                self.spec.rtrmbin_path,
                n_threads=self.n_threads,
                fp16_ecsr=self.spec.fp16_ecsr,
            )
            self._loaded = True
            return self.active_tier

        # Keep in-process session when onnxruntime is installed in this interpreter
        if resolve_ort_python(self.spec.ort_python) is None:
            self._session = create_ort_cpu_session(self.spec.onnx_path, n_threads=self.n_threads)

        self._loaded = True
        return self.active_tier

    def close(self) -> None:
        self._session = None
        if self._native_engine is not None:
            self._native_engine.close()
            self._native_engine = None
        self._cancel_override = None
        self._loaded = False

    def _build_feed(
        self,
        feature_dict: dict[str, np.ndarray],
        n_rows: int,
        live_graph_ctx: dict[str, Any] | None,
    ) -> dict[str, np.ndarray]:
        assert self.scaler is not None
        from pipeline.rt_inference_daemon import build_live_gnn_graph_np

        candidates = live_graph_ctx.get("candidates") if live_graph_ctx else None
        umlauf_edges = live_graph_ctx.get("umlauf_edges") if live_graph_ctx else None
        g = build_live_gnn_graph_np(
            feature_dict,
            self.scaler,
            candidates,
            umlauf_edges,
            n_rows,
            zero_const_offline_cols=False,
        )

        # NOTE: rt_inference_daemon.build_live_gnn_graph_np marks missing=1.0,
        # whereas train_rtrm_bakeoff.py marks present/finite=1.0.
        x_mask = g["x_mask"].astype(np.float32, copy=False)
        if not self.spec.x_mask_missing_is_one:
            x_mask = (1.0 - x_mask).astype(np.float32, copy=False)

        e_src, e_dst, e_type, e_attr = pack_edge_dicts_to_coo(
            g["edge_index_dict"], g["edge_attr_dict"], edge_attr_dim=EDGE_ATTR_DIM
        )
        tn_ei = g["edge_index_dict"].get("trip_next")
        if tn_ei is not None and tn_ei.size > 0 and tn_ei.shape[1] > 0:
            # Keep forward edges only (dir == +1.0) so chains don't double-link
            tn_ea = g["edge_attr_dict"].get("trip_next")
            if tn_ea is not None and tn_ea.shape[1] >= 4:
                fwd = tn_ea[:, 3] > 0.0
                tn_src = tn_ei[0, fwd].astype(np.int64)
                tn_dst = tn_ei[1, fwd].astype(np.int64)
            else:
                tn_src = tn_ei[0].astype(np.int64)
                tn_dst = tn_ei[1].astype(np.int64)
        else:
            tn_src = np.zeros(0, dtype=np.int64)
            tn_dst = np.zeros(0, dtype=np.int64)

        trip_node_idx, trip_valid = build_trip_groups_from_edges(
            n_rows, tn_src, tn_dst, trip_len=self.spec.trip_len
        )

        feed: dict[str, np.ndarray] = {
            "x_num": np.ascontiguousarray(g["x_num"], dtype=np.float32),
            "x_mask": np.ascontiguousarray(x_mask, dtype=np.float32),
            "x_cat": np.ascontiguousarray(g["x_cat"], dtype=np.int64),
            "trip_node_idx": trip_node_idx,
            "trip_valid": trip_valid,
            "feed_id": np.full(n_rows, int(self.spec.feed_id), dtype=np.int64),
            "floor_bias_indicator": np.full(
                n_rows, float(self.spec.floor_bias_indicator), dtype=np.float32
            ),
        }
        if self.spec.agg_mode == "padded_reducemax":
            ns, nt, na, nm = coo_to_padded_nbrs(
                n_rows, e_src, e_dst, e_type, e_attr, deg_max=self.spec.deg_max
            )
            feed["nbr_src"], feed["nbr_type"], feed["nbr_attr"], feed["nbr_mask"] = ns, nt, na, nm
        else:
            feed["edge_src"], feed["edge_dst"], feed["edge_type"], feed["edge_attr"] = (
                e_src,
                e_dst,
                e_type,
                e_attr,
            )
        return feed

    def predict(
        self,
        feature_dict: dict[str, np.ndarray],
        eb_pmf_20: np.ndarray,
        eb_p_cancel: np.ndarray,
        live_graph_ctx: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.load()
        self.last_factor_L = None
        self._last_gnn_out = None
        n = int(len(eb_p_cancel))
        if n == 0:
            return np.zeros((0, _DEFAULT_NUM_BINS), dtype=np.float64), np.zeros(0, dtype=np.float64)

        assert self.scaler is not None
        feed = self._build_feed(feature_dict, n, live_graph_ctx)
        chunk_stats: dict[str, int] = {}
        if self.spec.backend == "native_cpu":
            assert self._native_engine is not None
            if self.spec.agg_mode != "scatter_max":
                raise ValueError(
                    f"native_cpu backend only supports agg_mode='scatter_max', got {self.spec.agg_mode!r}"
                )
            x_num_al, x_mask_al = align_features_to_onnx(
                feed["x_num"],
                feed["x_mask"],
                expected_n_num=int(self._native_engine.spec.n_num),
                expected_n_mask=int(self._native_engine.spec.n_mask),
                num_cols=[str(c) for c in self.scaler["num_cols"]],
                mask_cols=[str(c) for c in self.scaler["nullable_cols"]],
                manifest_num_cols=self.spec.expected_num_cols,
                manifest_mask_cols=self.spec.expected_mask_cols,
                allow_pad_slice=self.spec.allow_feature_pad_slice,
                onnx_label=str(self.spec.rtrmbin_path.name if self.spec.rtrmbin_path else "rtrmbin"),
            )
            feed["x_num"] = x_num_al
            feed["x_mask"] = x_mask_al
            outs = self._native_engine.predict_feed(feed)
            n_edges = int(feed["edge_src"].shape[0])
            chunk_stats = {
                "n_chunks": 1,
                "total_edges": n_edges,
                "kept_edges": n_edges,
                "dropped_cross_chunk_edges": 0,
            }
        else:
            outs = run_chunked_ort_inference(
                self.spec.onnx_path,
                feed,
                n_threads=self.n_threads,
                chunk_size=self.spec.chunk_size,
                agg_mode=self.spec.agg_mode,
                expected_num_cols=self.spec.expected_num_cols,
                expected_mask_cols=self.spec.expected_mask_cols,
                src_num_cols=[str(c) for c in self.scaler["num_cols"]],
                src_mask_cols=[str(c) for c in self.scaler["nullable_cols"]],
                allow_pad_slice=self.spec.allow_feature_pad_slice,
                ort_python=self.spec.ort_python,
                timeout_sec=self.spec.ort_timeout_sec,
                session=self._session,
                chunk_stats_out=chunk_stats,
            )
        self.last_chunk_stats = chunk_stats
        self.total_dropped_cross_chunk_edges += int(chunk_stats.get("dropped_cross_chunk_edges", 0))
        self.total_edges_seen += int(chunk_stats.get("total_edges", 0))

        pmf = discretize_hurdle_moln_to_pmf20(
            outs["w0"],
            outs["w_mix"],
            outs["mu"],
            outs["sigma"],
            delta=HURDLE_DELTA,
            t_max=HURDLE_T_MAX,
            sigma_min=HURDLE_SIGMA_MIN,
        )

        if self._cancel_override is not None:
            p_can = self._cancel_override.predict(feature_dict, n)
        else:
            p_can = np.clip(
                np.nan_to_num(outs["p_cancel"].reshape(-1).astype(np.float64), nan=0.0),
                1e-6,
                1.0 - 1e-6,
            )

        # Enforce live GTFS-RT cancellations deterministically (matches LiveModelEngine)
        is_can_live = feature_dict.get("is_canceled_ris")
        if is_can_live is not None:
            p_can = np.where(np.nan_to_num(np.asarray(is_can_live, dtype=np.float32), nan=0.0) >= 0.5, 1.0, p_can)

        factors = np.asarray(outs["factors"], dtype=np.float32)
        if factors.shape == (n, FACTOR_DIM):
            factors = np.nan_to_num(factors, nan=0.0, posinf=0.0, neginf=0.0)
            norms = np.linalg.norm(factors, axis=1, keepdims=True)
            factors = np.where(
                norms > MAX_FACTOR_NORM,
                factors * (MAX_FACTOR_NORM / np.maximum(norms, 1e-8)),
                factors,
            ).astype(np.float32)
            self.last_factor_L = factors

        if self.spec.copula_nu is None and "student_nu" in outs and outs["student_nu"].size > 0:
            self.copula_nu = student_nu_to_even_int(float(outs["student_nu"].flat[0]))

        self._last_gnn_out = outs
        return pmf, p_can

    def predict_subset(
        self,
        feature_dict: dict[str, np.ndarray],
        eb_pmf_20: np.ndarray,
        eb_p_cancel: np.ndarray,
        subset_indices: Sequence[int] | np.ndarray,
        live_graph_ctx: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Subset inference for OpenBoards shadow Arm-A compatibility without clobbering Arm-B state."""
        self.load()
        sub_idx = np.asarray(subset_indices, dtype=np.int64)
        m = int(len(sub_idx))
        if m == 0:
            return np.zeros((0, _DEFAULT_NUM_BINS), dtype=np.float64), np.zeros(0, dtype=np.float64)

        any_col = next(iter(feature_dict.values()))
        sub_fdict = feature_dict if len(any_col) == m else {k: v[sub_idx] for k, v in feature_dict.items()}
        sub_eb_pmf = eb_pmf_20 if len(eb_pmf_20) == m else eb_pmf_20[sub_idx]
        sub_eb_can = eb_p_cancel if len(eb_p_cancel) == m else eb_p_cancel[sub_idx]

        saved_L = self.last_factor_L
        saved_gnn = self._last_gnn_out
        saved_nu = self.copula_nu
        saved_stats = self.last_chunk_stats
        saved_dropped = self.total_dropped_cross_chunk_edges
        saved_edges = self.total_edges_seen
        try:
            return self.predict(sub_fdict, sub_eb_pmf, sub_eb_can, live_graph_ctx=live_graph_ctx)
        finally:
            self.last_factor_L = saved_L
            self._last_gnn_out = saved_gnn
            self.copula_nu = saved_nu
            self.last_chunk_stats = saved_stats
            self.total_dropped_cross_chunk_edges = saved_dropped
            self.total_edges_seen = saved_edges


# ---------------------------------------------------------------------------
# Subprocess ORT Worker Entrypoint (zero LightGBM / Torch imports)
# ---------------------------------------------------------------------------


def _run_ort_worker_cli(args: argparse.Namespace) -> None:
    meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    with np.load(args.in_npz, allow_pickle=False) as z:
        feed = {k: z[k] for k in z.files}
    sess = create_ort_cpu_session(Path(args.onnx), n_threads=args.threads)
    outs = run_chunked_ort_inference_inproc(
        sess,
        feed,
        chunk_size=args.chunk_size,
        agg_mode=args.agg_mode,
        expected_num_cols=meta.get("expected_num_cols"),
        expected_mask_cols=meta.get("expected_mask_cols"),
        src_num_cols=meta.get("src_num_cols"),
        src_mask_cols=meta.get("src_mask_cols"),
        allow_pad_slice=bool(meta.get("allow_pad_slice", False)),
        onnx_label=Path(args.onnx).name,
    )
    np.savez(args.out_npz, **outs)


def main() -> None:
    p = argparse.ArgumentParser(description="RTRM ONNX Runtime evaluation adapter worker")
    p.add_argument("--ort-worker", action="store_true", required=True)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--in-npz", type=Path, required=True)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--meta-json", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=4096)
    p.add_argument("--agg-mode", type=str, default="scatter_max")
    args = p.parse_args()
    _run_ort_worker_cli(args)


if __name__ == "__main__":
    main()
