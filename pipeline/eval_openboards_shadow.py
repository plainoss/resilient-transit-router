"""Prospective Shadow A/B evaluator for DB OpenBoards enrichment (`shadow_openboards_ab`).

Compares Arm A (GTFS-RT only) vs Arm B (+OpenBoards) across settled rows in
`ring_buffer.sqlite` (`shadow_openboards_ab`), reporting overall and per-slice
(`missing_gtfsrt_backfill`, `cause_or_plat`, `FV`, `RV`) paired CRPS, MAE,
Cancel Brier, and Cancel ROC-AUC with 1,000-resample paired bootstrap 95% CIs
(`Delta = Arm B - Arm A`).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.models.common import BIN_CENTERS, NUM_BINS  # noqa: E402

DEFAULT_RING_DB = ROOT / "data" / "live" / "ring_buffer.sqlite"
_BIN_CENTERS_NP = np.asarray(BIN_CENTERS, dtype=np.float64)
_DIFF_MAT = np.abs(_BIN_CENTERS_NP[:, None] - _BIN_CENTERS_NP[None, :])


def _normalize_pmf_matrix(raw_pmfs: Sequence[Sequence[float]]) -> np.ndarray:
    n = len(raw_pmfs)
    if n == 0:
        return np.zeros((0, NUM_BINS), dtype=np.float64)
    arr = np.asarray(raw_pmfs, dtype=np.float64)
    if arr.shape != (n, NUM_BINS):
        raise ValueError(f"Expected PMF shape ({n}, {NUM_BINS}), got {arr.shape}")
    arr = np.maximum(np.where(np.isfinite(arr), arr, 0.0), 0.0)
    sums = arr.sum(axis=1, keepdims=True)
    bad = sums[:, 0] <= 0.0
    if np.any(bad):
        arr[bad] = 0.0
        arr[bad, 0] = 1.0
        sums[bad] = 1.0
    return arr / sums


def _per_row_crps(pmf: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(y) == 0:
        return np.zeros(0, dtype=np.float64)
    spread = 0.5 * np.sum((pmf @ _DIFF_MAT) * pmf, axis=1)
    term1 = np.sum(pmf * np.abs(_BIN_CENTERS_NP[None, :] - y[:, None]), axis=1)
    return term1 - spread


def _fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute ROC-AUC with average tie handling; returns None when single-class."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j
    inv_ranks = np.empty(n, dtype=np.float64)
    inv_ranks[order] = ranks
    sum_pos = float(np.sum(inv_ranks[y == 1]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _paired_mean_bootstrap_ci(
    diff_vec: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> list[float] | None:
    n = len(diff_vec)
    if n == 0 or n_boot <= 0:
        return None
    if n == 1:
        v = float(diff_vec[0])
        return [round(v, 6), round(v, 6)]
    chunk = min(n_boot, max(1, 2_000_000 // max(1, n)))
    means = np.empty(n_boot, dtype=np.float64)
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(b, n))
        means[pos : pos + b] = np.mean(diff_vec[idx], axis=1)
        pos += b
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def _paired_auc_bootstrap_ci(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> list[float] | None:
    n = len(y_true)
    if n < 2 or n_boot <= 0:
        return None
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        auc_a = _fast_roc_auc(yb, score_a[idx])
        auc_b = _fast_roc_auc(yb, score_b[idx])
        if auc_a is not None and auc_b is not None:
            deltas.append(auc_b - auc_a)
    if len(deltas) < 10:
        return None
    lo, hi = np.percentile(np.asarray(deltas, dtype=np.float64), [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def _compute_slice_metrics(
    *,
    pmf_a: np.ndarray,
    pcan_a: np.ndarray,
    pmf_b: np.ndarray,
    pcan_b: np.ndarray,
    y_delay: np.ndarray,
    y_can: np.ndarray,
    mask: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    n_total = int(np.sum(mask))
    if n_total == 0:
        return {
            "n_total": 0,
            "n_delay": 0,
            "n_canceled": 0,
            "crps_a": None,
            "crps_b": None,
            "crps_delta": None,
            "crps_delta_ci95": None,
            "mae_a": None,
            "mae_b": None,
            "mae_delta": None,
            "mae_delta_ci95": None,
            "cancel_brier_a": None,
            "cancel_brier_b": None,
            "cancel_brier_delta": None,
            "cancel_brier_delta_ci95": None,
            "cancel_auc_a": None,
            "cancel_auc_b": None,
            "cancel_auc_delta": None,
            "cancel_auc_delta_ci95": None,
        }

    rng = np.random.default_rng(seed)

    # Delay metrics strictly on non-canceled rows with finite y_delay
    delay_mask = mask & (y_can == 0) & np.isfinite(y_delay)
    n_delay = int(np.sum(delay_mask))
    if n_delay > 0:
        pa_d = pmf_a[delay_mask]
        pb_d = pmf_b[delay_mask]
        yd = y_delay[delay_mask]
        crps_vec_a = _per_row_crps(pa_d, yd)
        crps_vec_b = _per_row_crps(pb_d, yd)
        mae_vec_a = np.abs((pa_d @ _BIN_CENTERS_NP) - yd)
        mae_vec_b = np.abs((pb_d @ _BIN_CENTERS_NP) - yd)

        crps_a = float(np.mean(crps_vec_a))
        crps_b = float(np.mean(crps_vec_b))
        crps_delta = crps_b - crps_a
        crps_ci = _paired_mean_bootstrap_ci(crps_vec_b - crps_vec_a, n_boot, rng)

        mae_a = float(np.mean(mae_vec_a))
        mae_b = float(np.mean(mae_vec_b))
        mae_delta = mae_b - mae_a
        mae_ci = _paired_mean_bootstrap_ci(mae_vec_b - mae_vec_a, n_boot, rng)
    else:
        crps_a = crps_b = crps_delta = crps_ci = None
        mae_a = mae_b = mae_delta = mae_ci = None

    # Cancel metrics across all settled rows with valid binary y_canceled
    can_mask = mask & ((y_can == 0) | (y_can == 1))
    n_can_rows = int(np.sum(can_mask))
    n_canceled = int(np.sum(y_can[can_mask] == 1)) if n_can_rows > 0 else 0
    if n_can_rows > 0:
        yc = y_can[can_mask]
        ca = np.clip(pcan_a[can_mask], 0.0, 1.0)
        cb = np.clip(pcan_b[can_mask], 0.0, 1.0)
        br_vec_a = (ca - yc.astype(np.float64)) ** 2
        br_vec_b = (cb - yc.astype(np.float64)) ** 2
        brier_a = float(np.mean(br_vec_a))
        brier_b = float(np.mean(br_vec_b))
        brier_delta = brier_b - brier_a
        brier_ci = _paired_mean_bootstrap_ci(br_vec_b - br_vec_a, n_boot, rng)

        auc_a = _fast_roc_auc(yc, ca)
        auc_b = _fast_roc_auc(yc, cb)
        auc_delta = (auc_b - auc_a) if (auc_a is not None and auc_b is not None) else None
        auc_ci = (
            _paired_auc_bootstrap_ci(yc, ca, cb, n_boot, rng)
            if auc_delta is not None
            else None
        )
    else:
        brier_a = brier_b = brier_delta = brier_ci = None
        auc_a = auc_b = auc_delta = auc_ci = None

    def _r(val: float | None, ndigits: int = 6) -> float | None:
        return round(float(val), ndigits) if val is not None else None

    return {
        "n_total": n_total,
        "n_delay": n_delay,
        "n_canceled": n_canceled,
        "crps_a": _r(crps_a),
        "crps_b": _r(crps_b),
        "crps_delta": _r(crps_delta),
        "crps_delta_ci95": crps_ci,
        "mae_a": _r(mae_a),
        "mae_b": _r(mae_b),
        "mae_delta": _r(mae_delta),
        "mae_delta_ci95": mae_ci,
        "cancel_brier_a": _r(brier_a),
        "cancel_brier_b": _r(brier_b),
        "cancel_brier_delta": _r(brier_delta),
        "cancel_brier_delta_ci95": brier_ci,
        "cancel_auc_a": _r(auc_a),
        "cancel_auc_b": _r(auc_b),
        "cancel_auc_delta": _r(auc_delta),
        "cancel_auc_delta_ci95": auc_ci,
    }


def evaluate_shadow_rows(
    rows: Sequence[tuple[Any, ...]],
    *,
    pending_count: int = 0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired Arm B - Arm A metrics + bootstrap 95% CIs from settled `shadow_openboards_ab` rows."""
    n = len(rows)
    if n == 0:
        empty_slices = {
            sl: _compute_slice_metrics(
                pmf_a=np.zeros((0, NUM_BINS)),
                pcan_a=np.zeros(0),
                pmf_b=np.zeros((0, NUM_BINS)),
                pcan_b=np.zeros(0),
                y_delay=np.zeros(0),
                y_can=np.zeros(0, dtype=np.int64),
                mask=np.zeros(0, dtype=bool),
                n_boot=n_boot,
                seed=seed,
            )
            for sl in ("overall", "missing_gtfsrt_backfill", "cause_or_plat", "FV", "RV")
        }
        return {
            "counts": {
                "total": int(pending_count),
                "pending": int(pending_count),
                "settled": 0,
            },
            "n_boot": int(n_boot),
            "delta_definition": "Arm B (+OpenBoards) - Arm A (GTFS-RT only)",
            "slices": empty_slices,
        }

    pmf_a_list: list[list[float]] = []
    pmf_b_list: list[list[float]] = []
    pcan_a_arr = np.empty(n, dtype=np.float64)
    pcan_b_arr = np.empty(n, dtype=np.float64)
    y_delay_arr = np.empty(n, dtype=np.float64)
    y_can_arr = np.empty(n, dtype=np.int64)
    is_fv_arr = np.empty(n, dtype=np.int64)
    slice_tags: list[str] = []

    for i, r in enumerate(rows):
        # Expected order: (is_fv, slice_tag, arm_a_pmf_json, arm_a_p_cancel, arm_b_pmf_json, arm_b_p_cancel, y_delay_min, y_canceled)
        is_fv_val, sl_tag, pa_raw, ca_val, pb_raw, cb_val, yd_val, yc_val = r
        pa = json.loads(pa_raw) if isinstance(pa_raw, str) else list(pa_raw)
        pb = json.loads(pb_raw) if isinstance(pb_raw, str) else list(pb_raw)
        pmf_a_list.append([float(x) for x in pa])
        pmf_b_list.append([float(x) for x in pb])
        pcan_a_arr[i] = float(ca_val)
        pcan_b_arr[i] = float(cb_val)
        y_delay_arr[i] = float(yd_val) if yd_val is not None else float("nan")
        y_can_arr[i] = int(yc_val) if yc_val is not None else -1
        is_fv_arr[i] = int(is_fv_val)
        slice_tags.append(str(sl_tag))

    pmf_a = _normalize_pmf_matrix(pmf_a_list)
    pmf_b = _normalize_pmf_matrix(pmf_b_list)
    st_arr = np.asarray(slice_tags, dtype=object)

    slice_masks = {
        "overall": np.ones(n, dtype=bool),
        "missing_gtfsrt_backfill": st_arr == "missing_gtfsrt_backfill",
        "cause_or_plat": st_arr == "cause_or_plat",
        "FV": is_fv_arr == 1,
        "RV": is_fv_arr == 0,
    }
    slices_out: dict[str, Any] = {}
    for offset, (name, msk) in enumerate(slice_masks.items()):
        slices_out[name] = _compute_slice_metrics(
            pmf_a=pmf_a,
            pcan_a=pcan_a_arr,
            pmf_b=pmf_b,
            pcan_b=pcan_b_arr,
            y_delay=y_delay_arr,
            y_can=y_can_arr,
            mask=msk,
            n_boot=n_boot,
            seed=seed + offset,
        )

    return {
        "counts": {
            "total": int(pending_count + n),
            "pending": int(pending_count),
            "settled": int(n),
        },
        "n_boot": int(n_boot),
        "delta_definition": "Arm B (+OpenBoards) - Arm A (GTFS-RT only)",
        "slices": slices_out,
    }


def evaluate_shadow_db(
    ring_db: Path,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Read `shadow_openboards_ab` from `ring_db` (read-only) and return paired A/B evaluation."""
    db_path = Path(ring_db)
    if not db_path.exists():
        res = evaluate_shadow_rows([], pending_count=0, n_boot=n_boot, seed=seed)
        res["ring_db"] = str(db_path)
        res["exists"] = False
        return res

    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=5.0)
    try:
        tbl_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_openboards_ab'"
        ).fetchone()
        if not tbl_exists:
            res = evaluate_shadow_rows([], pending_count=0, n_boot=n_boot, seed=seed)
            res["ring_db"] = str(db_path)
            res["exists"] = True
            return res

        pend_row = conn.execute(
            "SELECT COUNT(*) FROM shadow_openboards_ab WHERE settled_ts IS NULL"
        ).fetchone()
        pending_cnt = int(pend_row[0]) if pend_row else 0
        settled_rows = conn.execute(
            """
            SELECT is_fv, slice_tag, arm_a_pmf_json, arm_a_p_cancel,
                   arm_b_pmf_json, arm_b_p_cancel, y_delay_min, y_canceled
            FROM shadow_openboards_ab
            WHERE settled_ts IS NOT NULL
            ORDER BY cycle_ts ASC, event_id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    res = evaluate_shadow_rows(settled_rows, pending_count=pending_cnt, n_boot=n_boot, seed=seed)
    res["ring_db"] = str(db_path)
    res["exists"] = True
    return res


def _format_summary(report: dict[str, Any]) -> str:
    cnt = report["counts"]
    lines = [
        f"OpenBoards Prospective Shadow A/B Report ({report.get('ring_db', '<memory>')})",
        f"Rows: total={cnt['total']} | settled={cnt['settled']} | pending={cnt['pending']} | n_boot={report['n_boot']}",
        f"Delta = {report['delta_definition']} (negative CRPS/MAE/Brier = Arm B better; positive AUC = Arm B better)",
        "",
    ]
    for sl_name, m in report["slices"].items():
        if m["n_total"] == 0:
            lines.append(f"[{sl_name}] n=0")
            continue
        crps_s = (
            f"CRPS A={m['crps_a']:.4f} B={m['crps_b']:.4f} d={m['crps_delta']:+.4f} CI95={m['crps_delta_ci95']}"
            if m["crps_delta"] is not None
            else "CRPS n/a"
        )
        mae_s = (
            f"MAE A={m['mae_a']:.4f} B={m['mae_b']:.4f} d={m['mae_delta']:+.4f} CI95={m['mae_delta_ci95']}"
            if m["mae_delta"] is not None
            else "MAE n/a"
        )
        br_s = (
            f"CanBrier A={m['cancel_brier_a']:.5f} B={m['cancel_brier_b']:.5f} d={m['cancel_brier_delta']:+.5f} CI95={m['cancel_brier_delta_ci95']}"
            if m["cancel_brier_delta"] is not None
            else "CanBrier n/a"
        )
        auc_s = (
            f"CanAUC A={m['cancel_auc_a']:.4f} B={m['cancel_auc_b']:.4f} d={m['cancel_auc_delta']:+.4f} CI95={m['cancel_auc_delta_ci95']}"
            if m["cancel_auc_delta"] is not None
            else "CanAUC n/a"
        )
        lines.append(
            f"[{sl_name}] n={m['n_total']} (delay={m['n_delay']}, can={m['n_canceled']}): "
            f"{crps_s} | {mae_s} | {br_s} | {auc_s}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ring-db",
        type=Path,
        default=DEFAULT_RING_DB,
        help="Path to ring_buffer.sqlite containing shadow_openboards_ab",
    )
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for 95%% CIs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for paired bootstrap")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    ring_db = args.ring_db if args.ring_db.is_absolute() else (ROOT / args.ring_db)
    report = evaluate_shadow_db(ring_db, n_boot=int(args.n_boot), seed=int(args.seed))
    print(_format_summary(report), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
