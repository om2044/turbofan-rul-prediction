"""Align each causal RUL prediction to the terminal observation cycle."""

import numpy as np
import pandas as pd


KEYS = ["fold", "engine", "cutoff"]


def align_values(predictions, cycles, cutoff):
    """Project previous RUL predictions forward in time, retaining signed results."""
    return predictions - (cutoff - cycles)


def aligned_mean(windows, count=5):
    if count < 1 or windows.empty:
        raise ValueError("At least one causal prediction is required")
    columns = KEYS + ["cycle", "prediction"]
    if not np.isfinite(windows[columns].to_numpy()).all():
        raise ValueError("Window predictions and coordinates must be finite")
    if windows["cycle"].gt(windows["cutoff"]).any():
        raise ValueError("Window ends after the observation cutoff")
    if windows.duplicated(KEYS + ["cycle"]).any():
        raise ValueError("Duplicate prediction for an engine cycle")
    groups = windows.groupby(KEYS, sort=False)
    if not groups.apply(lambda rows: rows["cycle"].max() == rows.name[-1], include_groups=False).all():
        raise ValueError("Missing prediction at the terminal cycle")
    selected = windows.sort_values(KEYS + ["cycle"]).groupby(KEYS, sort=False).tail(count).copy()
    selected["aligned"] = align_values(selected["prediction"], selected["cycle"], selected["cutoff"])
    return selected.groupby(KEYS, as_index=False, sort=True).agg(
        aligned=("aligned", "mean"), archived_mean=("prediction", "mean"), used_windows=("prediction", "size"),
    )
