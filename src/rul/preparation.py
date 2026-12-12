"""Engine-level splitting, fold-local scaling and causal PyTorch windows."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from .data import add_training_targets


@dataclass(frozen=True)
class Preparation:
    window: int
    stride: int
    cap: int
    folds: int
    seed: int
    sensors: list[int]

    @property
    def features(self) -> list[str]:
        return [f"s{sensor}" for sensor in self.sensors]

    @classmethod
    def read(cls, path: Path):
        settings = cls(**tomllib.loads(path.read_text(encoding="utf-8"))["preparation"])
        if settings.window < 1 or settings.stride < 1 or settings.cap < 1 or settings.folds < 2:
            raise ValueError("Invalid preparation dimensions")
        if not settings.sensors or len(set(settings.sensors)) != len(settings.sensors):
            raise ValueError("Expected a nonempty, unique selection of sensors")
        if not all(1 <= sensor <= 21 for sensor in settings.sensors):
            raise ValueError("Sensor IDs must be between 1 and 21")
        return settings


def make_manifests(frame: pd.DataFrame, cfg: Preparation) -> tuple[pd.DataFrame, pd.DataFrame]:
    lengths = frame.groupby("engine")["cycle"].max()
    engines = lengths.index.to_numpy()
    if (lengths <= cfg.window).any():
        short = lengths.index[lengths <= cfg.window].tolist()
        raise ValueError(f"Engines {short} cannot be cut before failure with a full window")
    splitter = KFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)
    generator = np.random.default_rng(cfg.seed)
    assignments = []
    cutoffs = []
    for fold, (training, validation) in enumerate(splitter.split(engines), start=1):
        assignments.extend((fold, engine, "train") for engine in engines[training])
        for engine in engines[validation]:
            total = int(lengths.loc[engine])
            cutoff = int(generator.integers(cfg.window, total))
            assignments.append((fold, engine, "validation"))
            cutoffs.append((fold, engine, cutoff, total, total - cutoff))
    return (
        pd.DataFrame(assignments, columns=["fold", "engine", "role"]),
        pd.DataFrame(cutoffs, columns=["fold", "engine", "cutoff", "failure_cycle", "rul_physical"]),
    )


class Windows(Dataset):
    """Store per-engine arrays once and materialize windows on demand."""

    def __init__(self, frame, features, scaler, window, stride, target=None, terminal=False):
        self.window = window
        self.series = {}
        self.index = []
        self.skipped_engines = []
        for engine, rows in frame.groupby("engine", sort=True):
            rows = rows.sort_values("cycle")
            if len(rows) < window:
                self.skipped_engines.append(int(engine))
                continue
            values = scaler.transform(rows[features]).astype(np.float32)
            targets = None if target is None else rows[target].to_numpy(dtype=np.float32)
            self.series[engine] = (torch.from_numpy(values), rows["cycle"].to_numpy(), targets)
            ends = [len(rows) - 1] if terminal else range(window - 1, len(rows), stride)
            self.index.extend((engine, end) for end in ends)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        engine, end = self.index[index]
        values, cycles, targets = self.series[engine]
        item = {
            "x": values[end - self.window + 1 : end + 1],
            "engine": int(engine),
            "cycle": int(cycles[end]),
        }
        if targets is not None:
            item["y"] = torch.tensor(targets[end], dtype=torch.float32)
        return item

    def trailing(self, index: int, count: int) -> tuple[torch.Tensor, np.ndarray]:
        """Return up to count full windows ending at or before this sample."""
        if count < 1:
            raise ValueError("Expected at least one window")
        engine, end = self.index[index]
        values, cycles, _ = self.series[engine]
        first_end = max(self.window - 1, end - count + 1)
        windows = torch.stack([
            values[window_end - self.window + 1 : window_end + 1]
            for window_end in range(first_end, end + 1)
        ])
        return windows, cycles[first_end : end + 1]


def prepare_fold(frame, assignments, cutoffs, fold, cfg, *, training_target="rul_capped"):
    if training_target not in ("rul_capped", "rul_physical"):
        raise ValueError("Unknown training target")
    membership = assignments.loc[assignments["fold"].eq(fold)]
    train_ids = set(membership.loc[membership["role"].eq("train"), "engine"])
    validation_ids = set(membership.loc[membership["role"].eq("validation"), "engine"])
    if not train_ids or not validation_ids or train_ids & validation_ids:
        raise ValueError(f"Invalid engine assignment for fold {fold}")
    if train_ids | validation_ids != set(frame["engine"]):
        raise ValueError(f"Incomplete engine assignment for fold {fold}")
    fold_cutoffs = cutoffs.loc[cutoffs["fold"].eq(fold)].set_index("engine")["cutoff"]
    if not fold_cutoffs.index.is_unique or set(fold_cutoffs.index) != validation_ids:
        raise ValueError(f"Invalid validation cutoffs for fold {fold}")

    frame = add_training_targets(frame, cfg.cap)
    training = frame.loc[frame["engine"].isin(train_ids)]
    validation = frame.loc[frame["engine"].isin(validation_ids)]
    limits = validation["engine"].map(fold_cutoffs)
    failure = validation["cycle"] + validation["rul_physical"]
    if ((limits < cfg.window) | (limits >= failure)).any():
        raise ValueError(f"Cutoff outside its valid range in fold {fold}")
    visible = validation.loc[validation["cycle"].le(limits)]

    scaler = StandardScaler().fit(training[cfg.features])
    train_windows = Windows(training, cfg.features, scaler, cfg.window, cfg.stride, training_target)
    val_windows = Windows(visible, cfg.features, scaler, cfg.window, cfg.stride, "rul_physical", terminal=True)
    return scaler, train_windows, val_windows
