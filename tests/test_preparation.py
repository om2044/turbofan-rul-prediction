from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from rul.data import COLUMNS, add_training_targets, load_fd001, read_trajectories, validate_fd001
from rul.preparation import Preparation, Windows, make_manifests, prepare_fold


RAW = Path("data/raw")
CONFIG = Path("configs/fd001.toml")


@pytest.fixture
def example():
    frame = pd.DataFrame(
        [(engine, cycle, 100 * engine + cycle) for engine in range(1, 7) for cycle in range(1, 9)],
        columns=["engine", "cycle", "s2"],
    )
    return frame, Preparation(window=3, stride=1, cap=4, folds=3, seed=42, sensors=[2])


def test_official_fd001_integrity():
    inventory = validate_fd001(RAW)
    assert inventory["train"]["rows"] == 20_631
    assert inventory["test"]["rows"] == 13_096
    assert inventory["train"]["engines"] == inventory["test"]["engines"] == inventory["test_target_rows"] == 100
    assert inventory["train"]["columns"] == inventory["test"]["columns"] == 26


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (["1 1 0"], "26 fields"),
        (["1 1", "1 1"], "duplicate"),
        (["1 1", "1 3"], "missing"),
        (["1 1.5"], "positive integer"),
        (["1 1 nan"], "non-finite"),
    ],
)
def test_invalid_schema(tmp_path, rows, message):
    path = tmp_path / "invalid.txt"
    path.write_text("".join(
        row + " 0" * (len(COLUMNS) - len(row.split())) + "\n" if row != "1 1 0" else row + "\n"
        for row in rows
    ), encoding="ascii")
    with pytest.raises(ValueError, match=message):
        read_trajectories(path)


def test_targets_reset_for_each_engine(example):
    frame, cfg = example
    result = add_training_targets(frame, cfg.cap)
    for _, engine in result.groupby("engine"):
        assert engine["rul_physical"].tolist() == [7, 6, 5, 4, 3, 2, 1, 0]
        assert engine["rul_capped"].tolist() == [4, 4, 4, 4, 3, 2, 1, 0]


def test_groups_and_cutoffs_are_reproducible():
    cfg = Preparation.read(CONFIG)
    frame = load_fd001(RAW, "train")
    assignments, cutoffs = make_manifests(frame, cfg)
    other_assignments, other_cutoffs = make_manifests(frame.sample(frac=1, random_state=5), cfg)
    pd.testing.assert_frame_equal(assignments, other_assignments)
    pd.testing.assert_frame_equal(cutoffs, other_cutoffs)
    assert cutoffs["engine"].nunique() == len(cutoffs) == 100
    assert (cutoffs["cutoff"] >= 30).all()
    assert (cutoffs["rul_physical"] == cutoffs["failure_cycle"] - cutoffs["cutoff"]).all()
    assert (cutoffs["rul_physical"] > 0).all()
    for _, fold in assignments.groupby("fold"):
        training = set(fold.loc[fold["role"].eq("train"), "engine"])
        validation = set(fold.loc[fold["role"].eq("validation"), "engine"])
        assert training.isdisjoint(validation)
        assert training | validation == set(range(1, 101))


def test_no_scaler_leakage_and_no_future_sensor_values(example):
    frame, cfg = example
    assignments, cutoffs = make_manifests(frame, cfg)
    scaler, training, validation = prepare_fold(frame, assignments, cutoffs, 1, cfg)
    train_ids = assignments.query("fold == 1 and role == 'train'")["engine"]
    expected = frame.loc[frame["engine"].isin(train_ids), cfg.features]
    np.testing.assert_allclose(scaler.mean_, expected.mean().to_numpy())
    np.testing.assert_allclose(scaler.var_, expected.var(ddof=0).to_numpy())

    end = cutoffs.query("fold == 1").set_index("engine")["cutoff"]
    future = frame["cycle"].gt(frame["engine"].map(end))
    perturbed = frame.copy()
    perturbed.loc[future, "s2"] += 1e6
    changed_scaler, changed_train, changed_val = prepare_fold(perturbed, assignments, cutoffs, 1, cfg)
    np.testing.assert_array_equal(scaler.mean_, changed_scaler.mean_)
    np.testing.assert_array_equal(scaler.scale_, changed_scaler.scale_)
    for original, changed in zip(training, changed_train, strict=True):
        torch.testing.assert_close(original["x"], changed["x"], rtol=0, atol=0)
    for original, changed in zip(validation, changed_val, strict=True):
        torch.testing.assert_close(original["x"], changed["x"], rtol=0, atol=0)
        assert original["y"] == changed["y"]
    # Perturb even the visible validation values to catch accidental fitting on them.
    perturbed.loc[perturbed["engine"].isin(end.index), "s2"] -= 2e6
    changed_scaler, _, _ = prepare_fold(perturbed, assignments, cutoffs, 1, cfg)
    np.testing.assert_array_equal(scaler.mean_, changed_scaler.mean_)
    np.testing.assert_array_equal(scaler.scale_, changed_scaler.scale_)


def test_windows_have_correct_shape_boundary_and_target(example):
    frame, cfg = example
    assignments, cutoffs = make_manifests(frame, cfg)
    scaler, training, validation = prepare_fold(frame, assignments, cutoffs, 1, cfg)
    assert len(training) == 4 * 6
    assert len(validation) == 2
    for window, capped in ((training, True), (validation, False)):
        for sample in window:
            end = sample["cycle"]
            expected = frame.loc[
                frame["engine"].eq(sample["engine"]) & frame["cycle"].between(end - 2, end),
                cfg.features,
            ]
            assert sample["x"].shape == (3, 1)
            assert sample["x"].dtype == torch.float32
            np.testing.assert_allclose(sample["x"], scaler.transform(expected), rtol=1e-6)
            assert sample["y"].item() == (min(8 - end, 4) if capped else 8 - end)


def test_short_engine_and_exact_window(example):
    frame, cfg = example
    shorter = frame.loc[~((frame["engine"] == 1) & (frame["cycle"] > 2))]
    with pytest.raises(ValueError, match="cannot be cut"):
        make_manifests(shorter, cfg)
    prefix = frame.loc[frame["engine"].le(2) & frame["cycle"].le(3)]
    prefix = prefix.loc[~(prefix["engine"].eq(1) & prefix["cycle"].eq(3))]
    scaler = StandardScaler().fit(frame[cfg.features])
    dataset = Windows(prefix, cfg.features, scaler, cfg.window, cfg.stride, terminal=True)
    assert dataset.skipped_engines == [1]
    assert len(dataset) == 1
    assert dataset[0]["engine"] == 2
    assert dataset[0]["cycle"] == 3
    assert "y" not in dataset[0]


def test_stride_subsamples_training_but_preserves_terminal_endpoint(example):
    frame, cfg = example
    single = frame.loc[frame["engine"].eq(1)]
    scaler = StandardScaler().fit(single[cfg.features])
    training = Windows(single, cfg.features, scaler, 3, 2)
    terminal = Windows(single, cfg.features, scaler, 3, 2, terminal=True)
    assert [sample["cycle"] for sample in training] == [3, 5, 7]
    assert terminal[0]["cycle"] == 8
