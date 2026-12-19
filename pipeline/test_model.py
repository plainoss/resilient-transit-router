"""Unit and integration checks for the exported historical delay model."""

import json
from pathlib import Path
import numpy as np

from train_delay_model import norm_station

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "data" / "processed" / "delay_model.json"


def test_norm_station():
    assert norm_station("Aachen, Hbf") == "aachen hbf"
    assert norm_station("S+U Berlin Hauptbahnhof") == "berlin hbf"
    assert norm_station("Hamburg, Hamburg Hbf") == "hamburg hbf"
    assert norm_station("München Hbf") == "muenchen hbf"
    assert norm_station("Köln Messe/Deutz Bf") == "koeln messe deutz"


def test_model_artifacts_and_calibration():
    assert MODEL_PATH.exists(), f"Missing {MODEL_PATH}"
    data = json.loads(MODEL_PATH.read_text(encoding="utf-8"))

    # Check PMF normalization everywhere
    for section in ("cat", "cat_tod", "cat_prog", "station_cat", "station_cat_tod", "line_station"):
        entries = data[section]
        assert len(entries) > 0, f"Empty section {section}"
        for k, v in list(entries.items())[:500]:
            pmf = np.array(v["pmf"], dtype=float)
            assert len(pmf) == 15
            assert abs(pmf.sum() - 1.0) < 1e-4, f"{section}[{k}] sum={pmf.sum()}"
            assert 0.0 <= v["p_cancel"] <= 1.0

    # Check major hubs are matched in gtfs_norm_to_key
    gtfs_map = data["gtfs_norm_to_key"]
    for probe in [
        "berlin hbf", "muenchen hbf", "hamburg hbf", "koeln hbf",
        "frankfurt main hbf", "hauptbahnhof", "freiburg hauptbahnhof",
    ]:
        assert norm_station(probe) in gtfs_map, f"Missing major hub {probe}"

    # Verify model strictly beats deterministic & global baselines on held-out CRPS and Brier
    ev = data["meta"]["evaluation_nov24_30"]
    assert ev["crps_model"] < ev["crps_global_prior"] < ev["crps_deterministic"]
    assert ev["brier_gt6_model"] < ev["brier_gt6_global"] < ev["brier_gt6_deterministic"]
    assert ev["brier_gt15_model"] < ev["brier_gt15_global"] < ev["brier_gt15_deterministic"]
    assert ev["brier_cancel_model"] < ev["brier_cancel_global"]
