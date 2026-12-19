"""Regression tests verifying out-of-sample Nov 24-30 backtest accuracy."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKTEST_JSON = ROOT / "data" / "processed" / "backtest_results.json"


def test_backtest_metrics_beat_baselines():
    assert BACKTEST_JSON.exists(), f"Missing {BACKTEST_JSON}"
    data = json.loads(BACKTEST_JSON.read_text(encoding="utf-8"))

    tc = data["transfer_catch"]
    assert tc["n_transfers"] >= 10000
    assert tc["roc_auc"] >= 0.65
    assert tc["brier_model"] < tc["brier_deterministic"]
    assert tc["ece"] < 0.12

    ja = data["journey_replay"]["journey_accuracy"]
    assert ja["n_replayed_journeys"] >= 2000
    assert abs(ja["pred_mean_bias_min"]) < abs(ja["sched_bias_min"]) * 0.25
    assert ja["pred_mean_mae_min"] < ja["sched_mae_min"]
    assert ja["ontime15_brier_model"] < ja["ontime15_brier_det"] * 0.5
    assert 0.80 <= ja["p90_empirical_coverage"] <= 0.96

    lr = data["live_recovery"]
    assert lr["mae_recovery_kernel"] < lr["mae_naive_constant_delay"]
    assert lr["rmse_recovery_kernel"] < lr["rmse_naive_constant_delay"]
