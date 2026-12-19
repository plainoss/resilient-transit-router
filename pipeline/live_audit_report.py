"""Reporting and CLI inspection tool for the live-audit SQLite WAL database.

Subcommands:
- `summary`: Layer-2 metrics per stratum + HT-weighted overall, reporting `T1`-only
  separately from `T1+T2`, deduplicated to 1 obs per
  `(service_date, trip_id, alight_gtfs_seq, horizon_bucket)` with cluster bootstrap
  95% CIs by `(service_date, trip_id)`, OpenBoards parity coverage, and open anomalies.
- `anomalies --status open|closed|all`: List fingerprinted incidents.
- `inspect-dossier <anomaly_id>`: Show full incident details and pinned vault frames.
- `export-md <path>`: Write a complete Markdown audit report.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

try:
    from pipeline import live_audit_schema as schema
except ImportError:  # running directly inside pipeline/
    import live_audit_schema as schema  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parent.parent
BERLIN_TZ = ZoneInfo("Europe/Berlin")

DELAY_BIN_CENTERS_15: tuple[float, ...] = (
    0.0, 1.0, 2.0, 3.5, 5.5, 8.0, 11.5, 16.0, 22.0, 30.5, 43.0, 60.5, 83.0, 113.0, 165.0
)

TIER_PRIORITY: dict[str, int] = {
    "T1_SETTLED_POST_ARR": 0,
    "T2_LAST_SEEN_NEAR_ARR": 1,
    "T3_CANCELED_OR_SKIPPED": 2,
    "T4_RIGHT_CENSORED_MISSING": 3,
}


def compute_pmf15_crps(pmf: Sequence[float], y: float) -> float | None:
    """Compute exact discrete CRPS for a 15-bin arrival delay PMF against scalar `y`."""
    if not pmf or len(pmf) != len(DELAY_BIN_CENTERS_15):
        return None
    s = sum(float(p) for p in pmf)
    if s <= 0.0:
        return None
    probs = [max(0.0, float(p)) / s for p in pmf]
    term1 = sum(p * abs(c - y) for p, c in zip(probs, DELAY_BIN_CENTERS_15))
    pair_sum = 0.0
    n = len(probs)
    for i in range(n):
        pi = probs[i]
        ci = DELAY_BIN_CENTERS_15[i]
        for j in range(i + 1, n):
            pair_sum += pi * probs[j] * (DELAY_BIN_CENTERS_15[j] - ci)
    return max(0.0, term1 - pair_sum)


def _pmf15_quantile(pmf: Sequence[float], q: float) -> float | None:
    if not pmf or len(pmf) != len(DELAY_BIN_CENTERS_15):
        return None
    s = sum(float(p) for p in pmf)
    if s <= 0.0:
        return None
    cdf = 0.0
    for p, c in zip(pmf, DELAY_BIN_CENTERS_15):
        cdf += max(0.0, float(p)) / s
        if cdf >= q:
            return c
    return DELAY_BIN_CENTERS_15[-1]


def deduplicate_settled_legs(
    rows: Sequence[dict[str, Any]],
    *,
    allowed_tiers: Sequence[str],
) -> list[dict[str, Any]]:
    """Deduplicate to 1 obs per `(service_date, trip_id, alight_gtfs_seq, horizon_bucket)`."""
    allowed = set(allowed_tiers)
    best_by_key: dict[tuple[str, str, Any, str], dict[str, Any]] = {}
    for r in rows:
        tier = str(r.get("tier") or "")
        if tier not in allowed:
            continue
        if r.get("realized_arr_delay_min") is None:
            continue
        key = (
            str(r.get("service_date") or ""),
            str(r.get("trip_id") or ""),
            r.get("alight_gtfs_seq"),
            str(r.get("horizon_bucket") or ""),
        )
        rank = (
            TIER_PRIORITY.get(tier, 9),
            float(r.get("t2_staleness_min") if r.get("t2_staleness_min") is not None else 0.0),
            int(r.get("settled_ts") or 0),
            int(r.get("settled_leg_id") or 0),
        )
        prev = best_by_key.get(key)
        if prev is None:
            best_by_key[key] = r
        else:
            prev_rank = (
                TIER_PRIORITY.get(str(prev.get("tier") or ""), 9),
                float(prev.get("t2_staleness_min") if prev.get("t2_staleness_min") is not None else 0.0),
                int(prev.get("settled_ts") or 0),
                int(prev.get("settled_leg_id") or 0),
            )
            if rank < prev_rank:
                best_by_key[key] = r
    return list(best_by_key.values())


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _compute_cohort_metrics_with_bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    weighted: bool,
    bootstrap_reps: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point estimates and cluster bootstrap 95% CIs by `(service_date, trip_id)`."""
    if not rows:
        return {
            "n_obs": 0,
            "n_clusters": 0,
            "mae": None,
            "bias": None,
            "crps": None,
            "brier_gt5": None,
            "brier_gt15": None,
            "cov90": None,
            "ci95": {},
        }

    # Pre-aggregate sufficient statistics per `(service_date, trip_id)` cluster
    clusters: dict[tuple[str, str], dict[str, float]] = {}
    for r in rows:
        y = r.get("realized_arr_delay_min")
        est = r.get("est_arr_delay_min")
        if y is None or est is None:
            continue
        y_f = float(y)
        est_f = float(est)
        w = float(r.get("ht_weight") or 1.0) if weighted else 1.0
        ckey = (str(r.get("service_date") or ""), str(r.get("trip_id") or ""))
        acc = clusters.setdefault(
            ckey,
            {
                "w_mae": 0.0, "sum_mae": 0.0, "sum_bias": 0.0,
                "w_crps": 0.0, "sum_crps": 0.0,
                "w_b5": 0.0, "sum_b5": 0.0,
                "w_b15": 0.0, "sum_b15": 0.0,
                "w_cov": 0.0, "sum_cov": 0.0,
            },
        )
        acc["w_mae"] += w
        acc["sum_mae"] += w * abs(est_f - y_f)
        acc["sum_bias"] += w * (est_f - y_f)

        pmf_raw = r.get("est_arr_pmf_json")
        pmf = None
        if isinstance(pmf_raw, str) and pmf_raw:
            try:
                pmf = json.loads(pmf_raw)
            except Exception:
                pmf = None
        elif isinstance(pmf_raw, list):
            pmf = pmf_raw

        if pmf is not None:
            crps = compute_pmf15_crps(pmf, y_f)
            if crps is not None:
                acc["w_crps"] += w
                acc["sum_crps"] += w * crps
            q05 = _pmf15_quantile(pmf, 0.05)
            q95 = _pmf15_quantile(pmf, 0.95)
            if q05 is not None and q95 is not None:
                acc["w_cov"] += w
                acc["sum_cov"] += w * (1.0 if (q05 <= y_f <= q95 + 0.5) else 0.0)

        p5 = r.get("est_p_delay_gt5")
        if p5 is not None:
            acc["w_b5"] += w
            acc["sum_b5"] += w * ((float(p5) - (1.0 if y_f > 5.0 else 0.0)) ** 2)

        p15 = r.get("est_p_delay_gt15")
        if p15 is not None:
            acc["w_b15"] += w
            acc["sum_b15"] += w * ((float(p15) - (1.0 if y_f > 15.0 else 0.0)) ** 2)

    cluster_list = list(clusters.values())
    n_clusters = len(cluster_list)
    n_obs = sum(1 for r in rows if r.get("realized_arr_delay_min") is not None and r.get("est_arr_delay_min") is not None)
    if not cluster_list:
        return {
            "n_obs": 0,
            "n_clusters": 0,
            "mae": None,
            "bias": None,
            "crps": None,
            "brier_gt5": None,
            "brier_gt15": None,
            "cov90": None,
            "ci95": {},
        }

    def _eval_sample(sample: Sequence[dict[str, float]]) -> dict[str, float | None]:
        w_mae = sum(c["w_mae"] for c in sample)
        w_crps = sum(c["w_crps"] for c in sample)
        w_b5 = sum(c["w_b5"] for c in sample)
        w_b15 = sum(c["w_b15"] for c in sample)
        w_cov = sum(c["w_cov"] for c in sample)
        return {
            "mae": (sum(c["sum_mae"] for c in sample) / w_mae) if w_mae > 0 else None,
            "bias": (sum(c["sum_bias"] for c in sample) / w_mae) if w_mae > 0 else None,
            "crps": (sum(c["sum_crps"] for c in sample) / w_crps) if w_crps > 0 else None,
            "brier_gt5": (sum(c["sum_b5"] for c in sample) / w_b5) if w_b5 > 0 else None,
            "brier_gt15": (sum(c["sum_b15"] for c in sample) / w_b15) if w_b15 > 0 else None,
            "cov90": (sum(c["sum_cov"] for c in sample) / w_cov) if w_cov > 0 else None,
        }

    point = _eval_sample(cluster_list)
    metric_names = ("mae", "bias", "crps", "brier_gt5", "brier_gt15", "cov90")
    ci95: dict[str, list[float] | None] = {}

    if n_clusters >= 2 and bootstrap_reps > 0:
        rng = random.Random(seed)
        boot_vals: dict[str, list[float]] = {m: [] for m in metric_names}
        for _ in range(bootstrap_reps):
            draw = rng.choices(cluster_list, k=n_clusters)
            res = _eval_sample(draw)
            for m in metric_names:
                if res[m] is not None:
                    boot_vals[m].append(float(res[m]))  # type: ignore[arg-type]
        for m in metric_names:
            vals = sorted(boot_vals[m])
            if vals:
                ci95[m] = [round(_percentile(vals, 0.025), 4), round(_percentile(vals, 0.975), 4)]
            else:
                ci95[m] = None
    else:
        for m in metric_names:
            v = point[m]
            ci95[m] = [round(v, 4), round(v, 4)] if v is not None else None

    return {
        "n_obs": n_obs,
        "n_clusters": n_clusters,
        "mae": round(point["mae"], 4) if point["mae"] is not None else None,
        "bias": round(point["bias"], 4) if point["bias"] is not None else None,
        "crps": round(point["crps"], 4) if point["crps"] is not None else None,
        "brier_gt5": round(point["brier_gt5"], 4) if point["brier_gt5"] is not None else None,
        "brier_gt15": round(point["brier_gt15"], 4) if point["brier_gt15"] is not None else None,
        "cov90": round(point["cov90"], 4) if point["cov90"] is not None else None,
        "ci95": ci95,
    }


def build_summary_report(
    conn: sqlite3.Connection,
    *,
    bootstrap_reps: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Build full Layer-2 summary dict (`T1`-only vs `T1+T2`, HT-weighted, OpenBoards, anomalies)."""
    frame_cnt = int(conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0])
    itin_snap_cnt = int(conn.execute("SELECT COUNT(*) FROM itinerary_snapshots").fetchone()[0])
    leg_snap_cnt = int(conn.execute("SELECT COUNT(*) FROM leg_snapshots").fetchone()[0])
    vault = schema.get_vault_usage(conn)

    raw_settled = [dict(r) for r in conn.execute("SELECT * FROM settled_leg_outcomes").fetchall()]
    tier_counts = {t: 0 for t in schema.SETTLED_TIERS}
    t2_stales: list[float] = []
    for r in raw_settled:
        t = str(r.get("tier") or "")
        tier_counts[t] = tier_counts.get(t, 0) + 1
        if t == "T2_LAST_SEEN_NEAR_ARR" and r.get("t2_staleness_min") is not None:
            t2_stales.append(float(r["t2_staleness_min"]))

    t1_dedup = deduplicate_settled_legs(raw_settled, allowed_tiers=("T1_SETTLED_POST_ARR",))
    t12_dedup = deduplicate_settled_legs(
        raw_settled,
        allowed_tiers=("T1_SETTLED_POST_ARR", "T2_LAST_SEEN_NEAR_ARR"),
    )

    strata = sorted({str(r.get("sampling_stratum") or "") for r in raw_settled if r.get("sampling_stratum")})

    def _cohort_block(dedup_rows: Sequence[dict[str, Any]], b_seed: int) -> dict[str, Any]:
        by_stratum: dict[str, Any] = {}
        for idx, st in enumerate(strata):
            st_rows = [r for r in dedup_rows if r.get("sampling_stratum") == st]
            by_stratum[st] = _compute_cohort_metrics_with_bootstrap(
                st_rows,
                weighted=False,
                bootstrap_reps=bootstrap_reps,
                seed=b_seed + idx + 1,
            )
        overall_ht = _compute_cohort_metrics_with_bootstrap(
            dedup_rows,
            weighted=True,
            bootstrap_reps=bootstrap_reps,
            seed=b_seed,
        )
        return {
            "n_dedup_obs": len(dedup_rows),
            "overall_ht": overall_ht,
            "by_stratum": by_stratum,
        }

    # Itinerary Plan A / Plan B summary
    itin_rows = [dict(r) for r in conn.execute("SELECT * FROM settled_itinerary_outcomes").fetchall()]
    itin_tiers = {t: 0 for t in schema.SETTLED_TIERS}
    missed_cnt = 0
    plan_b_feas_cnt = 0
    for ir in itin_rows:
        t = str(ir.get("tier") or "")
        itin_tiers[t] = itin_tiers.get(t, 0) + 1
        if ir.get("missed_transfer_idx") is not None:
            missed_cnt += 1
            if ir.get("plan_b_feasible"):
                plan_b_feas_cnt += 1

    # OpenBoards parity coverage
    ob_rows = conn.execute(
        """
        SELECT l.ob_dep_match_status, l.ob_arr_match_status,
               l.ob_dep_delay_min, l.ob_arr_delay_min,
               l.raw_pb_clamped_dep_delay_min, l.raw_pb_clamped_arr_delay_min,
               l.ob_dep_canceled, l.ob_arr_canceled, l.raw_pb_trip_canceled,
               l.ob_updated_ts, f.feed_timestamp
        FROM leg_snapshots l
        LEFT JOIN frames f ON f.frame_id = l.frame_id
        """
    ).fetchall()
    dep_status_counts: dict[str, int] = {}
    arr_status_counts: dict[str, int] = {}
    fresh_matched = 0
    abs_diffs: list[float] = []
    for r in ob_rows:
        ds = str(r["ob_dep_match_status"] or "not_polled")
        als = str(r["ob_arr_match_status"] or "not_polled")
        dep_status_counts[ds] = dep_status_counts.get(ds, 0) + 1
        arr_status_counts[als] = arr_status_counts.get(als, 0) + 1
        ob_ts = r["ob_updated_ts"]
        pb_ts = r["feed_timestamp"]
        if ob_ts is not None and pb_ts is not None and abs(int(ob_ts) - int(pb_ts)) <= 120:
            if als in ("unique", "disambiguated") and r["ob_arr_delay_min"] is not None:
                fresh_matched += 1
                if r["raw_pb_clamped_arr_delay_min"] is not None:
                    abs_diffs.append(abs(float(r["ob_arr_delay_min"]) - float(r["raw_pb_clamped_arr_delay_min"])))

    # Open anomalies summary
    open_anoms = schema.list_anomalies(conn, status="open", limit=200)
    anom_by_det: dict[str, int] = {}
    for a in open_anoms:
        d = str(a["detector"])
        anom_by_det[d] = anom_by_det.get(d, 0) + 1

    total_settled = len(raw_settled)
    t4_rate = round(tier_counts["T4_RIGHT_CENSORED_MISSING"] / total_settled, 4) if total_settled > 0 else 0.0

    return {
        "counts": {
            "frames": frame_cnt,
            "itinerary_snapshots": itin_snap_cnt,
            "leg_snapshots": leg_snap_cnt,
            "settled_legs_raw": total_settled,
            "settled_itins": len(itin_rows),
            "vault_rolling_bytes": vault["rolling_bytes"],
            "vault_pinned_bytes": vault["pinned_bytes"],
        },
        "settlement_tiers": {
            "leg_tier_counts": tier_counts,
            "t4_censoring_rate": t4_rate,
            "t2_staleness_mean_min": round(sum(t2_stales) / len(t2_stales), 2) if t2_stales else None,
            "itin_tier_counts": itin_tiers,
            "itin_missed_transfers": missed_cnt,
            "itin_plan_b_feasible": plan_b_feas_cnt,
        },
        "cohorts": {
            "T1_only": _cohort_block(t1_dedup, seed),
            "T1_plus_T2": _cohort_block(t12_dedup, seed + 1000),
        },
        "openboards_parity": {
            "total_leg_obs": len(ob_rows),
            "dep_status_counts": dep_status_counts,
            "arr_status_counts": arr_status_counts,
            "fresh_120s_arr_matched": fresh_matched,
            "fresh_arr_mae_vs_pb_min": round(sum(abs_diffs) / len(abs_diffs), 3) if abs_diffs else None,
        },
        "open_anomalies": {
            "total_open": len(open_anoms),
            "by_detector": anom_by_det,
            "top_incidents": [
                {
                    "anomaly_id": a["anomaly_id"],
                    "detector": a["detector"],
                    "severity": a["severity"],
                    "fingerprint": a["fingerprint"],
                    "occurrence_count": a["occurrence_count"],
                    "exemplar_count_24h": a["exemplar_count_24h"],
                    "summary": a["summary"],
                }
                for a in open_anoms[:20]
            ],
        },
    }


def _fmt_metric_ci(block: dict[str, Any], key: str) -> str:
    val = block.get(key)
    ci = (block.get("ci95") or {}).get(key)
    if val is None:
        return "n/a"
    if ci and len(ci) == 2:
        return f"{val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    return f"{val:.3f}"


def render_summary_markdown(summary: dict[str, Any]) -> str:
    """Render summary dictionary into human-readable Markdown."""
    c = summary["counts"]
    st = summary["settlement_tiers"]
    ob = summary["openboards_parity"]
    oa = summary["open_anomalies"]
    t2_stale_str = f"{st['t2_staleness_mean_min']}m" if st["t2_staleness_mean_min"] is not None else "n/a"
    ob_mae_str = f"{ob['fresh_arr_mae_vs_pb_min']}m" if ob["fresh_arr_mae_vs_pb_min"] is not None else "n/a"
    lines: list[str] = [
        "# Live Audit Report",
        "",
        "## Collection & Vault Summary",
        f"- Frames: **{c['frames']}** | Itinerary snapshots: **{c['itinerary_snapshots']}** | Leg snapshots: **{c['leg_snapshots']}**",
        f"- Settled legs (raw): **{c['settled_legs_raw']}** | Settled itineraries: **{c['settled_itins']}**",
        f"- Vault usage: rolling={c['vault_rolling_bytes'] / (1024**2):.2f} MiB, pinned={c['vault_pinned_bytes'] / (1024**2):.2f} MiB",
        "",
        "## 4-Tier Settlement Coverage (T4 never imputed)",
        f"- Leg tiers: `{json.dumps(st['leg_tier_counts'])}`",
        f"- T4 right-censoring rate: **{100.0 * st['t4_censoring_rate']:.1f}%** | T2 mean staleness: `{t2_stale_str}`",
        f"- Itinerary tiers: `{json.dumps(st['itin_tier_counts'])}` | Missed transfers: **{st['itin_missed_transfers']}** (Plan B feasible: **{st['itin_plan_b_feasible']}**)",
        "",
    ]

    for cname in ("T1_only", "T1_plus_T2"):
        coh = summary["cohorts"][cname]
        lines.append(f"## Layer-2 Calibration ({cname}, dedup obs={coh['n_dedup_obs']})")
        lines.append("| Scope | N obs | Clusters | MAE (95% CI) | CRPS (95% CI) | Brier>5m | Brier>15m | Cov90 |")
        lines.append("| --- | ---: | ---: | --- | --- | --- | --- | --- |")
        ov = coh["overall_ht"]
        lines.append(
            f"| **HT-Weighted Overall** | {ov['n_obs']} | {ov['n_clusters']} | "
            f"{_fmt_metric_ci(ov, 'mae')} | {_fmt_metric_ci(ov, 'crps')} | "
            f"{_fmt_metric_ci(ov, 'brier_gt5')} | {_fmt_metric_ci(ov, 'brier_gt15')} | {_fmt_metric_ci(ov, 'cov90')} |"
        )
        for strat, blk in sorted(coh["by_stratum"].items()):
            lines.append(
                f"| {strat} | {blk['n_obs']} | {blk['n_clusters']} | "
                f"{_fmt_metric_ci(blk, 'mae')} | {_fmt_metric_ci(blk, 'crps')} | "
                f"{_fmt_metric_ci(blk, 'brier_gt5')} | {_fmt_metric_ci(blk, 'brier_gt15')} | {_fmt_metric_ci(blk, 'cov90')} |"
            )
        lines.append("")

    lines.extend(
        [
            "## OpenBoards Parity Coverage",
            f"- Total leg observations: **{ob['total_leg_obs']}** | Fresh (<=120s) matched arrivals: **{ob['fresh_120s_arr_matched']}** | Fresh MAE vs PB: `{ob_mae_str}`",
            f"- Dep match statuses: `{json.dumps(ob['dep_status_counts'])}`",
            f"- Arr match statuses: `{json.dumps(ob['arr_status_counts'])}`",
            "",
            f"## Open Anomalies ({oa['total_open']} open)",
            f"- By detector: `{json.dumps(oa['by_detector'])}`",
        ]
    )
    if oa["top_incidents"]:
        lines.append("")
        lines.append("| ID | Detector | Sev | Occ | Ex24h | Summary |")
        lines.append("| ---: | --- | --- | ---: | ---: | --- |")
        for inc in oa["top_incidents"]:
            lines.append(
                f"| {inc['anomaly_id']} | {inc['detector']} | {inc['severity']} | "
                f"{inc['occurrence_count']} | {inc['exemplar_count_24h']} | {inc['summary']} |"
            )
    return "\n".join(lines) + "\n"


def _resolve_db_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if not p.exists() and (ROOT / p).exists():
        return ROOT / p
    if not p.parent.exists() and (ROOT / p).parent.exists():
        return ROOT / p
    return p


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live audit report & dossier inspector")
    p.add_argument("--db", default="data/live/eval_audit.sqlite", help="Audit SQLite DB path")
    sub = p.add_subparsers(dest="command", required=True)

    s_sum = sub.add_parser("summary", help="Print Layer-2 summary and anomalies")
    s_sum.add_argument("--bootstrap-reps", type=int, default=400)
    s_sum.add_argument("--seed", type=int, default=42)
    s_sum.add_argument("--json", action="store_true")

    s_anom = sub.add_parser("anomalies", help="List anomalies")
    s_anom.add_argument("--status", default="open", choices=("open", "closed", "muted", "all"))
    s_anom.add_argument("--limit", type=int, default=100)
    s_anom.add_argument("--json", action="store_true")

    s_dos = sub.add_parser("inspect-dossier", help="Inspect anomaly dossier & exemplar frames")
    s_dos.add_argument("anomaly_id", type=int)
    s_dos.add_argument("--json", action="store_true")

    s_exp = sub.add_parser("export-md", help="Export Markdown summary report")
    s_exp.add_argument("path", help="Output Markdown path")
    s_exp.add_argument("--bootstrap-reps", type=int, default=400)
    s_exp.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    conn = schema.open_audit_db(_resolve_db_path(args.db), init=True)
    try:
        if args.command == "summary":
            rep = build_summary_report(conn, bootstrap_reps=args.bootstrap_reps, seed=args.seed)
            if args.json:
                print(json.dumps(rep, indent=2, sort_keys=True))
            else:
                print(render_summary_markdown(rep))
            return 0

        if args.command == "anomalies":
            rows = schema.list_anomalies(conn, status=args.status, limit=args.limit)
            if args.json:
                print(json.dumps(rows, indent=2, sort_keys=True))
            else:
                if not rows:
                    print(f"No anomalies with status={args.status}.")
                for r in rows:
                    dt_s = datetime.fromtimestamp(int(r["last_seen_ts"]), tz=BERLIN_TZ).isoformat(timespec="seconds")
                    print(
                        f"[{r['anomaly_id']}] {r['status'].upper()} {r['severity']} "
                        f"{r['detector']} ({r['fingerprint']}) occ={r['occurrence_count']} "
                        f"ex24h={r['exemplar_count_24h']} last={dt_s} :: {r['summary']}"
                    )
            return 0

        if args.command == "inspect-dossier":
            dos = schema.get_anomaly_dossier(conn, args.anomaly_id)
            if dos is None:
                print(f"Anomaly {args.anomaly_id} not found.")
                return 1
            if args.json:
                print(json.dumps(dos, indent=2, sort_keys=True))
            else:
                print(f"Anomaly #{dos['anomaly_id']} [{dos['status']}] {dos['severity']} {dos['detector']}")
                print(f"Fingerprint: {dos['fingerprint']}")
                print(f"Occurrences: {dos['occurrence_count']} | Exemplars (24h): {dos['exemplar_count_24h']}")
                print(f"Summary: {dos['summary']}")
                if dos.get("details_json"):
                    print(f"Details: {dos['details_json']}")
                print(f"Linked exemplar frames ({len(dos.get('exemplars') or [])}):")
                for ex in dos.get("exemplars") or []:
                    print(
                        f"  - frame_id={ex['frame_id']} feed_ts={ex['feed_timestamp']} "
                        f"rtrp_ts={ex['rtrp_snapshot_ts']} pinned={ex['is_pinned']} "
                        f"pb={ex['pb_vault_path']} rtrp={ex['rtrp_vault_path']} ov={ex['overlay_vault_path']}"
                    )
            return 0

        if args.command == "export-md":
            rep = build_summary_report(conn, bootstrap_reps=args.bootstrap_reps, seed=args.seed)
            md = render_summary_markdown(rep)
            out_p = Path(args.path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(md, encoding="utf-8")
            print(f"Exported Markdown report to {out_p}")
            return 0
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
