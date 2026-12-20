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


def test_tl2cgen_manifest_relative_paths_and_omp_clamp_fallback() -> None:
    """Relative manifest paths resolve against ROOT, and OMP_NUM_THREADS=1 avoids slow 1-thread tl2cgen fallback.

    Runs in an isolated subprocess so setting OMP_NUM_THREADS=1 does not lock libomp max_threads
    for subsequent tests in the same pytest process.
    """
    repo_root = Path(__file__).resolve().parents[2]
    code = "\n".join(
        [
            "import os",
            "from pathlib import Path",
            "from pipeline import compile_tl2cgen",
            "from pipeline import rt_inference_daemon as rtd",
            "assert compile_tl2cgen._effective_tl2cgen_nthread(4) == 1",
            "assert compile_tl2cgen._effective_tl2cgen_nthread(1) == 1",
            "v7_man = rtd.DEFAULT_TL2CGEN_V7_DIR / 'tl2cgen_manifest.json'",
            "if v7_man.exists():",
            "    tl_v7 = rtd._load_tl2cgen_manifest(rtd.DEFAULT_TL2CGEN_V7_DIR)",
            "    assert len(tl_v7) == 53",
            "    for e in tl_v7.values():",
            "        assert Path(e['dylib_path']).is_absolute()",
            "        assert Path(e['dylib_path']).exists()",
            "        assert '/worktrees/' not in e['dylib_path']",
            "        assert '/worktrees/' not in e['source_path']",
            "    rv_p = rtd.MODELS_V7_DIR / 'iter5' / 'rv_delay_lgbm.txt'",
            "    m_rv_4t = rtd._load_lgb_predictor(rv_p, n_threads=4, tl_manifest=tl_v7)",
            "    assert not getattr(m_rv_4t, 'is_tl2cgen', False)",
            "    m_rv_1t = rtd._load_lgb_predictor(rv_p, n_threads=1, tl_manifest=tl_v7)",
            "    assert getattr(m_rv_1t, 'is_tl2cgen', False)",
            "    fast_sp = next((sp for sp, e in tl_v7.items() if float(e.get('speedup', 0.0)) >= 4.0), None)",
            "    if fast_sp is not None:",
            "        m_fast = rtd._load_lgb_predictor(Path(fast_sp), n_threads=4, tl_manifest=tl_v7)",
            "        assert getattr(m_fast, 'is_tl2cgen', False)",
            "v6_man = rtd.DEFAULT_TL2CGEN_V6_DIR / 'tl2cgen_manifest.json'",
            "if v6_man.exists():",
            "    old_cwd = os.getcwd()",
            "    os.chdir('/tmp')",
            "    try:",
            "        tl_v6 = rtd._load_tl2cgen_manifest(rtd.DEFAULT_TL2CGEN_V6_DIR)",
            "        assert tl_v6",
            "        for e in tl_v6.values():",
            "            assert Path(e['dylib_path']).is_absolute()",
            "            assert Path(e['dylib_path']).exists()",
            "    finally:",
            "        os.chdir(old_cwd)",
        ]
    )
    import os

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
