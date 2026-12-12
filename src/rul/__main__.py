"""Validate FD001 and generate fold manifests and descriptive results."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from torch.utils.data import DataLoader

from .data import load_fd001, validate_fd001
from .eda import generate_eda
from .preparation import Preparation, make_manifests, prepare_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "prepare", "eda"))
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--config", type=Path, default=Path("configs/fd001.toml"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--report", type=Path, default=Path("reports/lot2"))
    args = parser.parse_args()
    start = perf_counter()
    args.report.mkdir(parents=True, exist_ok=True)
    if args.command == "validate":
        report = validate_fd001(args.data)
    else:
        cfg = Preparation.read(args.config)
        frame = load_fd001(args.data, "train")
        assignments, cutoffs = make_manifests(frame, cfg)
        if args.command == "eda":
            report = generate_eda(frame, cutoffs, cfg, args.report)
        else:
            args.splits.mkdir(parents=True, exist_ok=True)
            assignments.to_csv(args.splits / "folds.csv", index=False, lineterminator="\n")
            cutoffs.to_csv(args.splits / "validation_cutoffs.csv", index=False, lineterminator="\n")
            report = {"folds": []}
            for fold in range(1, cfg.folds + 1):
                scaler, training, validation = prepare_fold(frame, assignments, cutoffs, fold, cfg)
                membership = assignments.loc[assignments["fold"].eq(fold)]
                batch = next(iter(DataLoader(training, batch_size=128, num_workers=0)))
                report["folds"].append({
                    "fold": fold,
                    "train_engines": int(membership["role"].eq("train").sum()),
                    "validation_engines": int(membership["role"].eq("validation").sum()),
                    "scaler_fit_rows": int(scaler.n_samples_seen_),
                    "train_shape": [len(training), *training[0]["x"].shape],
                    "validation_shape": [len(validation), *validation[0]["x"].shape],
                    "batch_shape": list(batch["x"].shape),
                    "target_batch_shape": list(batch["y"].shape),
                    "tensor_dtype": str(batch["x"].dtype),
                    "skipped_training_engines": training.skipped_engines,
                    "skipped_validation_engines": validation.skipped_engines,
                })
    report["elapsed_seconds"] = round(perf_counter() - start, 3)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    (args.report / f"{args.command}.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
