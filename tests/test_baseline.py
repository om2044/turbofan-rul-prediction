import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from rul.baseline import load_checkpoint, read_protocol, save_checkpoint, seed_experiment, train_epoch
from rul.evaluation import evaluate, regression
from rul.model import ReferenceLSTM
from rul.preparation import Windows, prepare_fold


CONFIG = Path("configs/baseline.toml")
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_reference_shape_activations_parameter_count():
    model = ReferenceLSTM()
    batch = torch.zeros(3, 30, 14)
    assert torch.isfinite(model(batch)).all()
    assert model(batch).shape == (3,)
    assert model(batch[:1]).shape == (1,)
    assert [layer.hidden_size for layer in model.recurrent] == [128, 64, 32]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 150_753
    assert sum(p.numel() for p in model.parameters()) == 151_649
    for layer in model.recurrent:
        assert not layer.bias_hh_l0.requires_grad
        assert torch.count_nonzero(layer.bias_hh_l0) == 0
        assert torch.all(layer.bias_ih_l0[layer.hidden_size : 2 * layer.hidden_size] == 1)
    with pytest.raises(ValueError, match="Expected"):
        model(batch[:, :-1])


def test_seed_controls_model_and_synthetic_training():
    def fit(seed):
        seed_experiment(seed)
        model = ReferenceLSTM()
        examples = [{"x": torch.ones(30, 14), "y": torch.tensor(10.0)} for _ in range(8)]
        loader = DataLoader(examples, batch_size=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = model(examples[0]["x"].unsqueeze(0)).detach()
        history = [train_epoch(model, loader, optimizer, CPU) for _ in range(5)]
        after = model(examples[0]["x"].unsqueeze(0)).detach()
        assert history[-1] < history[0]
        assert not torch.equal(before, after)
        return after

    torch.testing.assert_close(fit(42), fit(42), atol=0, rtol=0)
    assert not torch.equal(fit(42), fit(43))


def test_metrics_use_original_cycles():
    measures = regression([0, 2, 4], [1, 2, 6])
    assert measures["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert measures["mae"] == pytest.approx(1.0)
    assert measures["r2"] == pytest.approx(0.375)
    assert measures["bias"] == pytest.approx(1.0)
    assert regression([3], [2])["r2"] is None


def test_checkpoint_preserves_weights_and_scaler(tmp_path):
    model = ReferenceLSTM().eval()
    values = torch.randn(2, 30, 14)
    expected = model(values).detach()
    features = [f"s{i}" for i in range(1, 15)]
    scaler = StandardScaler().fit(pd.DataFrame([range(14), range(1, 15)], columns=features))
    path = tmp_path / "weights.pt"
    save_checkpoint(path, model, scaler, 1, 34, features, {}, {})
    restored, checkpoint = load_checkpoint(path, CPU)
    torch.testing.assert_close(restored(values), expected, atol=0, rtol=0)
    assert checkpoint["features"] == features
    assert checkpoint["scaler"]["scale"] == scaler.scale_.tolist()
    assert checkpoint["fold"] == 1


def test_historical_windows_are_causal_and_allow_fewer_than_five():
    values = pd.DataFrame({"engine": [1] * 7 + [2] * 3, "cycle": [*range(1, 8), 1, 2, 3],
                           "s2": [*range(1, 8), 101, 102, 103], "rul": [*range(10)]})
    scaler = StandardScaler(with_mean=False, with_std=False).fit(values[["s2"]])
    dataset = Windows(values, ["s2"], scaler, 3, 1, "rul", terminal=True)

    class LastValue(nn.Module):
        def forward(self, batch):
            return batch[:, -1, 0]

    table, windows, _ = evaluate(LastValue(), dataset, CPU, 128, 5, 1)
    assert table["n_windows"].tolist() == [5, 1]
    assert table["last"].tolist() == [7, 103]
    assert table["mean5"].tolist() == [5, 103]
    assert table["rul"].tolist() == [6, 9]
    assert windows["cycle"].tolist() == [3, 4, 5, 6, 7, 3]
    assert (windows["cycle"] <= windows["cutoff"]).all()


def test_frozen_protocol_uses_only_training_data(tmp_path):
    protocol = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["protocol"]
    for name in ("train_FD001.txt", "provenance.json"):
        (tmp_path / name).write_bytes((Path("data/raw") / name).read_bytes())
    cfg, frame, assignments, cutoffs = read_protocol(tmp_path, Path("data/splits"), protocol)
    for fold in range(1, 4):
        scaler, training, validation = prepare_fold(frame, assignments, cutoffs, fold, cfg)
        observed_training = set(training.series)
        observed_validation = set(validation.series)
        assert observed_training.isdisjoint(observed_validation)
        assert scaler.n_samples_seen_ == frame["engine"].isin(observed_training).sum()
        expected = cutoffs.query("fold == @fold").set_index("engine")
        for sample in validation:
            row = expected.loc[sample["engine"]]
            assert sample["cycle"] == row["cutoff"]
            assert sample["y"].item() == row["rul_physical"]
    protocol["cutoffs_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="frozen Lot 2"):
        read_protocol(tmp_path, Path("data/splits"), protocol)
