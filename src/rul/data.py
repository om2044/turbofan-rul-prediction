"""Read and validate the NASA FD001 text format."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3", *SENSORS]
EXPECTED_ROWS = {"train": 20_631, "test": 13_096}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_trajectories(path: Path) -> pd.DataFrame:
    # Checking width first avoids silent field shifts on malformed rows.
    lines = path.read_text(encoding="ascii").splitlines()
    if not lines or any(len(line.split()) != len(COLUMNS) for line in lines):
        raise ValueError(f"{path.name}: expected 26 fields on every row")
    frame = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, dtype=np.float64)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path.name}: non-finite values")
    for column in ("engine", "cycle"):
        values = frame[column].to_numpy()
        if not np.all((values >= 1) & (values < 2**53) & (values == np.floor(values))):
            raise ValueError(f"{path.name}: {column} must be a positive integer")
        frame[column] = values.astype(np.int64)
    frame = frame.sort_values(["engine", "cycle"], ignore_index=True)
    expected = frame.groupby("engine", sort=False).cumcount() + 1
    if not frame["cycle"].equals(expected):
        raise ValueError(f"{path.name}: duplicate or missing engine cycle")
    return frame


def load_fd001(root: Path, split: str) -> pd.DataFrame:
    if split not in EXPECTED_ROWS:
        raise ValueError(f"Unknown split: {split}")
    frame = read_trajectories(root / f"{split}_FD001.txt")
    if len(frame) != EXPECTED_ROWS[split] or frame["engine"].unique().tolist() != list(range(1, 101)):
        raise ValueError(f"{split}: unexpected FD001 row count or engine IDs")
    return frame


def validate_fd001(root: Path) -> dict:
    """Check the official partitions and only the structure of the test target file."""
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    result = {}
    for split in EXPECTED_ROWS:
        path = root / f"{split}_FD001.txt"
        frame = load_fd001(root, split)
        result[split] = {
            "rows": len(frame),
            "columns": len(frame.columns),
            "engines": frame["engine"].nunique(),
            "min_cycles": int(frame.groupby("engine").size().min()),
            "max_cycles": int(frame.groupby("engine").size().max()),
        }
        verify_fingerprint(path, provenance)
    path = root / "RUL_FD001.txt"
    lines = path.read_text(encoding="ascii").splitlines()
    if len(lines) != result["test"]["engines"] or any(not line.strip().isdecimal() for line in lines):
        raise ValueError("RUL_FD001.txt: expected one non-negative integer per test engine")
    verify_fingerprint(path, provenance)
    result["test_target_rows"] = len(lines)
    return result


def verify_fingerprint(path: Path, provenance: dict) -> None:
    expected = provenance["files"][path.name]
    if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
        raise ValueError(f"{path.name}: fingerprint differs from provenance")


def add_training_targets(frame: pd.DataFrame, cap: int) -> pd.DataFrame:
    last_cycle = frame.groupby("engine")["cycle"].transform("max")
    physical = last_cycle - frame["cycle"]
    return frame.assign(rul_physical=physical, rul_capped=physical.clip(upper=cap))
