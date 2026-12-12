import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from rul.evaluation import evaluate
from rul.final_audit import audit
from rul.final_evaluation import paired_bootstrap, read_official_targets, restore_scaler
from rul.preparation import Windows


def test_preflight_rejects_tampered_validation_results_without_test_files(tmp_path):
    for name in ("train_FD001.txt", "provenance.json"):
        copyfile(Path("data/raw") / name, tmp_path / name)
    plan = json.loads(Path("configs/lot5-finalists.json").read_text(encoding="utf-8"))
    plan["validation_summary_sha256"] = "0" * 64
    altered = tmp_path / "finalists.json"
    altered.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="summary.json differs"):
        audit(tmp_path, Path("data/splits"), altered, Path("runs/lot4"), Path("runs/lot3-baseline"))


def test_targets_join_in_nasa_engine_order_and_validate_shape(tmp_path):
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("  14\n  25\n", encoding="ascii")
    targets = read_official_targets(path, [2, 1])
    assert targets.to_dict() == {1: 14, 2: 25}
    with pytest.raises(ValueError, match="one row"):
        read_official_targets(path, [1, 3])
    path.write_text("14\n-2\n", encoding="ascii")
    with pytest.raises(ValueError, match="nonnegative"):
        read_official_targets(path, [1, 2])


def test_restored_scaler_and_official_endpoint_are_label_free():
    train = pd.DataFrame({"s2": [1, 2, 3, 4], "s4": [6, 3, 1, 0]})
    scaler = StandardScaler().fit(train)
    restored = restore_scaler({"features": list(train), "scaler": {
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "var": scaler.var_.tolist(),
        "n_samples_seen": 4,
    }})
    test = pd.DataFrame({"engine": [1] * 4, "cycle": [1, 2, 3, 4], "s2": [5, 6, 7, 8], "s4": [2, 1, 5, 1]})
    np.testing.assert_array_equal(restored.transform(test[list(train)]), scaler.transform(test[list(train)]))
    dataset = Windows(test, list(train), restored, 3, 1, terminal=True)

    class LastValue(nn.Module):
        def forward(self, values):
            return values[:, -1, 0]

    rows, windows, _ = evaluate(LastValue(), dataset, torch.device("cpu"), 128, 5, 0)
    assert rows["rul"].isna().all()
    assert rows["cutoff"].tolist() == [4]
    assert rows["n_windows"].tolist() == [2]
    assert windows["cycle"].tolist() == [3, 4]


def test_bootstrap_is_paired_and_averages_per_seed_rmse():
    seeds = [34, 83, 137]
    predictions = pd.DataFrame([
        (model, "last", seed, engine, error) for model in ("grid-05", "baseline")
        for seed in seeds for engine, error in enumerate(([2, 2] if model == "grid-05" else [3, 3])
                                                         if seed == 34 else [0, 0], 1)
    ], columns=["model", "rule", "seed", "engine", "error"])
    result, draws = paired_bootstrap(predictions, seeds, draws=40)
    assert result["observed_delta"] == pytest.approx(-1 / 3)
    np.testing.assert_allclose(draws, -1 / 3)
    with pytest.raises(ValueError, match="complete seed"):
        paired_bootstrap(predictions.drop(index=0), seeds, draws=10)
