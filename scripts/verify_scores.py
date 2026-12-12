"""Recalculate the three primary FD001 metrics on CPU from the nine saved checkpoints."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rul.baseline import load_checkpoint
from rul.data import file_sha256, load_fd001, verify_fingerprint
from rul.evaluation import evaluate, regression
from rul.final_evaluation import read_official_targets, restore_scaler
from rul.lot4 import read_json
from rul.preparation import Windows


def main():
    run = Path("runs/lot5a")
    data = Path("data/raw")
    for name in ("test_FD001.txt", "RUL_FD001.txt"):
        verify_fingerprint(data / name, read_json(data / "provenance.json"))
    frame = load_fd001(data, "test")
    ledger = read_json(run / "training.json")
    expected = pd.read_csv(run / "metrics_by_seed.csv").query("rule == 'last' and horizon == 'all'")
    results = []
    device = torch.device("cpu")
    for entry in ledger["runs"]:
        path = run / entry["checkpoint"]
        if file_sha256(path) != entry["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint differs: {path.name}")
        model, checkpoint = load_checkpoint(path, device)
        dataset = Windows(frame, checkpoint["features"], restore_scaler(checkpoint), checkpoint["window"], 1, terminal=True)
        terminal, _, _ = evaluate(model, dataset, device, 128, 1, 0)
        if len(terminal) != 100 or terminal.engine.nunique() != 100:
            raise ValueError("Expected 100 test engines")
        targets = read_official_targets(data / "RUL_FD001.txt", terminal.engine)
        scores = regression(terminal.engine.map(targets), terminal["last"])
        results.append(dict(model=entry["model"], seed=entry["seed"], **scores))
    index = ["model", "seed"]
    metrics = ["rmse", "mae", "r2"]
    actual = pd.DataFrame(results).set_index(index).sort_index()
    archived = expected.set_index(index).sort_index()
    pd.testing.assert_index_equal(actual.index, archived.index)
    if len(actual) != 9:
        raise ValueError("Expected nine model and seed combinations")
    np.testing.assert_allclose(actual[metrics], archived[metrics], rtol=0, atol=1e-4)
    print(actual[metrics].to_string())
    print("Verified nine official test scores against the archived metrics.")


if __name__ == "__main__":
    main()
