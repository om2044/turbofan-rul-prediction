from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rul.aggregation import KEYS, aligned_mean
from rul.baseline import read_protocol
from rul.lot4 import best_trial, read_toml, training_plan, verify_oof
from rul.lot4_figures import paired_aggregation, select_finalists
from rul.preparation import prepare_fold


def test_alignment_subtracts_elapsed_cycles_preserves_negatives_and_available_windows():
    windows = pd.DataFrame([
        (1, 2, 12, 11, 0),
        (1, 1, 12, 12, 8),
        (1, 2, 12, 12, 0),
        (1, 1, 12, 9, 11),
        (1, 3, 12, 12, -3),
        (1, 1, 12, 11, 9),
    ], columns=[*KEYS, "cycle", "prediction"])
    result = aligned_mean(windows).set_index("engine")
    assert result["aligned"].tolist() == [8, -0.5, -3]
    assert result["used_windows"].tolist() == [3, 2, 1]
    assert result.loc[1, "archived_mean"] == pytest.approx(28 / 3)
    shortened = aligned_mean(windows, 2).set_index("engine")
    assert shortened.loc[1, "used_windows"] == 2
    assert shortened.loc[1, "archived_mean"] == 8.5


@pytest.mark.parametrize(("cycles", "message"), [
    ([12, 13], "after"),
    ([11, 11], "Duplicate"),
    ([10, 11], "Missing"),
])
def test_alignment_rejects_invalid_window_times(cycles, message):
    windows = pd.DataFrame([(1, 1, 12, cycle, 10) for cycle in cycles],
                           columns=[*KEYS, "cycle", "prediction"])
    with pytest.raises(ValueError, match=message):
        aligned_mean(windows)


def test_search_plan_is_reproducible_equal_budget_and_exact_baseline_reuse():
    baseline = read_toml(Path("configs/baseline.toml"))["training"]
    settings = read_toml(Path("configs/lot4.toml"))["search"]
    trials = training_plan(baseline, settings)
    assert trials == training_plan(baseline, settings)
    assert len({trial["id"] for trial in trials}) == 13
    for method in ("grid", "random"):
        entries = [trial["training"] for trial in trials if trial["method"] == method]
        assert len(entries) == 6
        for config in entries:
            assert config["fold_seeds"] == baseline["fold_seeds"]
            assert config["epochs"] == 10
            assert config["decay_after"] == 5
            assert config["late_learning_rate"] == config["learning_rate"] / 10
            assert 0.0003 <= config["learning_rate"] <= 0.003
            assert config["batch_size"] in (64, 128)
    assert [trial["id"] for trial in trials if trial["training"] == baseline] == ["grid-04"]
    assert trials[-1]["training"] == dict(baseline, target="rul_physical")


def test_uncapped_training_changes_only_training_targets():
    protocol = read_toml(Path("configs/baseline.toml"))["protocol"]
    cfg, frame, assignments, cutoffs = read_protocol(Path("data/raw"), Path("data/splits"), protocol)
    normalizer, capped, validation = prepare_fold(frame, assignments, cutoffs, 1, cfg)
    physical_scaler, uncapped, physical_validation = prepare_fold(
        frame, assignments, cutoffs, 1, cfg, training_target="rul_physical",
    )
    np.testing.assert_array_equal(normalizer.mean_, physical_scaler.mean_)
    np.testing.assert_array_equal(normalizer.scale_, physical_scaler.scale_)
    assert capped.index == uncapped.index and validation.index == physical_validation.index
    selected = [index for index in range(len(uncapped)) if uncapped[index]["y"] > cfg.cap]
    assert selected
    assert all(capped[index]["y"] == cfg.cap for index in selected)
    torch.testing.assert_close(capped[selected[0]]["x"], uncapped[selected[0]]["x"], rtol=0, atol=0)
    for left, right in zip(validation, physical_validation, strict=True):
        torch.testing.assert_close(left["x"], right["x"], rtol=0, atol=0)
        assert left["y"] == right["y"]


def test_oof_requires_exact_manifest():
    cutoffs = pd.DataFrame([(1, 1, 35, 90), (2, 2, 40, 30)], columns=[*KEYS, "rul_physical"])
    predictions = cutoffs.rename(columns={"rul_physical": "rul"})
    verify_oof(predictions.iloc[::-1], cutoffs)
    with pytest.raises(AssertionError):
        verify_oof(predictions.assign(rul=-1), cutoffs)


def test_paired_bootstrap_is_zero_for_identical_rules(tmp_path):
    values = pd.DataFrame({"rul": [5, 25, 100, 150, 250], "last": [4, 30, 95, 130, 140]})
    paired_aggregation(values.assign(mean5=values["last"], aligned=values["last"]), tmp_path)
    table = pd.read_csv(tmp_path / "paired_aggregation.csv")
    assert len(table) == 12
    assert table[["rmse_delta", "ci95_low", "ci95_high"]].eq(0).all().all()


def test_finalists_rank_without_horizon_or_test_selection_and_deduplicate():
    def trial(name, method, training, rmse, seconds):
        return {"trial": {"id": name, "method": method, "training": training},
                "oof_metrics": {"last": {"all": {"rmse": rmse}}}, "total_fold_seconds": seconds}

    baseline = {"batch_size": 128}
    grid = trial("g", "grid", baseline, 30, 3)
    random = trial("r", "random", {"batch_size": 64}, 30, 2)
    assert best_trial([grid, random]) == random
    aggregation = {"oof_metrics": {rule: {"all": {"rmse": score}} for rule, score in
                                  [("last", 30), ("mean5", 28), ("aligned", 29)]}}
    results = {"results": [grid, random], "winners": {"grid": "g", "random": "r"}}
    models, rule, preferred = select_finalists(baseline, results, aggregation)
    assert (rule, preferred) == ("mean5", "r")
    assert [model["id"] for model in models] == ["baseline", "r"]
    assert models[0]["roles"] == ["reference", "grid"]
    assert models[0]["rules"] == ["last", "mean5"]
    assert models[1]["rules"] == ["last"]
