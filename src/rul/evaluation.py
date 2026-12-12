"""Terminal predictions and regression metrics on simulated cutoffs."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


RULES = {"last": "Dernière fenêtre", "mean5": "Moyenne des fenêtres disponibles (5 max.)"}


def regression(y, prediction) -> dict:
    y = np.asarray(y, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    return {
        "n": len(y),
        "rmse": float(root_mean_squared_error(y, prediction)),
        "mae": float(mean_absolute_error(y, prediction)),
        "r2": float(r2_score(y, prediction)) if len(y) > 1 and np.ptp(y) > 0 else None,
        "bias": float(np.mean(prediction - y)),
    }


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(model, dataset, device, batch_size, count, fold):
    model.eval()
    rows = []
    bundles = []
    for index, sample in enumerate(dataset):
        windows, cycles = dataset.trailing(index, count)
        target = float(sample["y"]) if "y" in sample else None
        rows.append((sample["engine"], sample["cycle"], target, cycles))
        bundles.append(windows)

    inputs = torch.cat(bundles)
    synchronize(device)
    start = perf_counter()
    predictions = torch.cat([model(batch.to(device)).cpu() for batch in inputs.split(batch_size)])
    synchronize(device)
    elapsed = perf_counter() - start
    if not torch.isfinite(predictions).all():
        raise FloatingPointError(f"Non-finite validation prediction in fold {fold}")

    window_rows = []
    terminal_rows = []
    by_engine = predictions.numpy().astype(np.float64)
    offset = 0
    for engine, cutoff, target, cycles in rows:
        values = by_engine[offset : offset + len(cycles)]
        offset += len(cycles)
        terminal_rows.append((fold, engine, cutoff, target, len(cycles), values[-1], values.mean()))
        window_rows.extend((fold, engine, cutoff, cycle, prediction) for cycle, prediction in zip(cycles, values))
    return (
        pd.DataFrame(terminal_rows, columns=["fold", "engine", "cutoff", "rul", "n_windows", "last", "mean5"]),
        pd.DataFrame(window_rows, columns=["fold", "engine", "cutoff", "cycle", "prediction"]),
        elapsed,
    )


def summarize(predictions, cap, near_failure, rules=RULES):
    segments = {
        "all": predictions,
        "at_or_below_cap": predictions.loc[predictions["rul"].le(cap)],
        "above_cap": predictions.loc[predictions["rul"].gt(cap)],
        "near_failure": predictions.loc[predictions["rul"].le(near_failure)],
    }
    return {
        rule: {name: regression(rows["rul"], rows[rule]) for name, rows in segments.items() if not rows.empty}
        for rule in rules
    }
