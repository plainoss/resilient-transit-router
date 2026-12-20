"""Focused unit tests for v7 runtime/eval wiring, optional GBDT imports, and Val calibration guard."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import check_phase2_gate2, eval_live_vault_ab, live_audit_collector  # noqa: E402
from pipeline import rt_inference_daemon as rtd  # noqa: E402


def test_lgb_only_modules_import_without_xgboost_or_catboost() -> None:
    """train_iter5_specialists and train_iter6_ordinal_crps must import cleanly without xgb/catboost."""
    repo_root = Path(__file__).resolve().parents[2]
    code = "\n".join(
        [
            "import sys",
            "sys.modules['xgboost'] = None",
            "sys.modules['catboost'] = None",
            "import pipeline.models.train_iter5_specialists as m5",
            "import pipeline.models.train_iter6_ordinal_crps as m6",
            "assert m5.xgb is None and m5.CatBoostClassifier is None",
            "assert m6.xgb is None and m6.CatBoostClassifier is None",
            "try:",
            "    m5._XgbTimeCapCallback(1.0)",
            "    raise AssertionError('expected ImportError')",
            "except ImportError:",
            "    pass",
            "try:",
            "    m6._XgbTimeCapCallback(1.0)",
            "    raise AssertionError('expected ImportError')",
            "except ImportError:",
            "    pass",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_calibrate_v5_val_cancel_stacker_guard() -> None:
    """Run in subprocess so parent pytest process never imports torch."""
    repo_root = Path(__file__).resolve().parents[2]
    code = "\n".join(
        [
            "from pipeline.models import calibrate_v5_val",
            "fn = calibrate_v5_val._should_replace_cancel_stacker",
            "assert fn(None, 0.016) is True",
            "assert fn(float('nan'), 0.016) is True",
            "assert fn(0.016050, 0.016049) is True",
            "assert fn(0.016050, 0.016050) is False",
            "assert fn(0.016040, 0.016050) is False",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_rt_daemon_v7_wiring_and_v5_default() -> None:
    default_dir = rtd.resolve_default_models_dir()
    assert default_dir.name == "models_v5"
    assert rtd.MODELS_V7_DIR.name == "models_v7"
    assert rtd.GNN_CACHE_V7_DIR.name == "gnn_cache_v7"
    assert rtd.SNAP_V7_DIR.name == "snapshots_v7"
    assert rtd.FEAT_V7_DIR.name == "features_v7"

    eng = rtd.LiveModelEngine(models_dir=rtd.MODELS_V7_DIR)
    assert eng.is_v7 is True
    assert eng.is_v6 is True
    assert eng.scaler_path == rtd.GNN_CACHE_V7_DIR / "scaler_stats.pt"


def test_reference_stores_reloads_when_switching_v6_to_v7() -> None:
    eb_v7 = rtd.SNAP_V7_DIR / "poc_eb_causal_v7.json"
    mf_v7 = rtd.FEAT_V7_DIR / "feature_manifest_v5.json"
    if not (eb_v7.exists() and mf_v7.exists()):
        return
    rs = rtd.ReferenceStores()
    rs.load(prefer_v2=True, prefer_v5=True, prefer_v6=True, prefer_v7=False)
    eb_after_v6 = rs.eb_path
    rs.load(prefer_v2=True, prefer_v5=True, prefer_v6=True, prefer_v7=True)
    assert rs.eb_path == eb_v7
    assert rs.manifest_path == mf_v7
    assert eb_after_v6 != eb_v7


def test_eval_and_collector_and_gate2_v7_support() -> None:
    assert eval_live_vault_ab.MODELS_V7_DIR == rtd.MODELS_V7_DIR
    assert live_audit_collector.DEFAULT_ROLLING_CAP_BYTES == 12 * 1024 * 1024 * 1024
    res = check_phase2_gate2.evaluate_readiness()
    if (rtd.MODELS_V7_DIR / "iter9_ens" / "ensemble_config.json").exists():
        assert "v5,v6,v7" in res["gate2_argv"]
    else:
        assert "v5,v6" in res["gate2_argv"]
