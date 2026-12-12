"""Run the frozen Lot 4 FD001 experiments on the training partition."""

import argparse
import json
import platform
import shutil
import tomllib
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch

from .aggregation import KEYS, align_values, aligned_mean
from .baseline import dump, read_protocol, read_resources, run_fold, seed_experiment
from .data import file_sha256
from .evaluation import summarize


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_toml(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def training_plan(baseline, search):
    rates, batches = search["learning_rates"], search["batch_sizes"]
    rng = np.random.default_rng(search["random_seed"])
    random_rates = np.exp(rng.uniform(np.log(min(rates)), np.log(max(rates)), search["random_trials"]))
    random_batches = rng.choice(batches, size=search["random_trials"])
    trial_specs = []
    for method, points in (("grid", product(rates, batches)), ("random", zip(random_rates, random_batches))):
        for index, (rate, batch) in enumerate(points, start=1):
            rate = float(rate)
            settings = dict(baseline, learning_rate=rate, batch_size=int(batch), late_learning_rate=rate / 10)
            trial_specs.append({"id": f"{method}-{index:02d}", "method": method, "training": settings})
    trial_specs.append({
        "id": "uncapped", "method": "cap_sensitivity",
        "training": dict(baseline, target="rul_physical"),
    })
    return trial_specs


def verify_oof(predictions, cutoffs):
    columns = [*KEYS, "rul"]
    expected = cutoffs.rename(columns={"rul_physical": "rul"})
    pd.testing.assert_frame_equal(predictions[columns].sort_values(KEYS).reset_index(drop=True),
                                  expected[columns].sort_values(KEYS).reset_index(drop=True), check_dtype=False)


def read_baseline(directory, settings, cfg, cutoffs, prep_path, training_hash, versions):
    if read_toml(directory / "baseline.toml") != settings:
        raise ValueError("Archived baseline settings differ")
    if file_sha256(directory / "preparation.toml") != file_sha256(prep_path):
        raise ValueError("Archived baseline preparation differs")
    preflight = read_json(directory / "preflight.json")
    if preflight["training_sha256"] != training_hash or any(preflight[name] != value for name, value in versions.items()):
        raise ValueError("Archived baseline data or environment differs")
    digests = read_json(directory / "reproducibility.json")["byte_identical_prediction_files"]
    for name in ["oof-predictions.csv", *(f"fold-{fold}-windows.csv" for fold in range(1, cfg.folds + 1))]:
        if file_sha256(directory / name) != digests[name]:
            raise ValueError(f"Archived prediction file differs: {name}")
    predictions = pd.read_csv(directory / "oof-predictions.csv")
    verify_oof(predictions, cutoffs)
    summary = read_json(directory / "summary.json")
    if [(f["fold"], f["seed"]) for f in summary["folds"]] != list(enumerate(settings["training"]["fold_seeds"], 1)):
        raise ValueError("Archived baseline fold seeds differ")
    for fold, seed in enumerate(settings["training"]["fold_seeds"], 1):
        checkpoint = torch.load(directory / f"fold-{fold}-model.pt", map_location="cpu", weights_only=True)
        if (checkpoint["training"], checkpoint["provenance"], checkpoint["fold"], checkpoint["seed"],
            checkpoint["features"], checkpoint["window"]) != (
            settings["training"], settings["protocol"], fold, seed, cfg.features, cfg.window
        ):
            raise ValueError(f"Archived baseline checkpoint differs in fold {fold}")
    return predictions, summary


def aggregation_experiment(directory, predictions, reference, cfg, protocol, output):
    start = perf_counter()
    windows = pd.concat([pd.read_csv(directory / f"fold-{fold}-windows.csv") for fold in range(1, cfg.folds + 1)])
    aggregate = aligned_mean(windows, protocol["historical_windows"])
    joined = predictions.merge(aggregate, on=KEYS, validate="one_to_one", how="outer", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Archived windows and baseline predictions describe different cutoffs")
    np.testing.assert_allclose(joined["archived_mean"], joined["mean5"], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(joined["used_windows"], joined["n_windows"])
    joined = joined.drop(columns=["archived_mean", "used_windows", "_merge"]).sort_values("engine")
    joined.to_csv(output / "aggregation_predictions.csv", index=False)
    fold_rows = []
    for fold, rows in joined.groupby("fold"):
        past = windows.loc[windows["fold"].eq(fold)]
        values, cycles, cutoffs = (past[col].to_numpy(copy=True) for col in ("prediction", "cycle", "cutoff"))
        durations = []
        for _ in range(100):
            tick = perf_counter()
            align_values(values, cycles, cutoffs)
            durations.append(perf_counter() - tick)
        fold_rows.append({
            "fold": int(fold), "metrics": summarize(rows, cfg.cap, protocol["near_failure_cycles"],
                                                    rules=("last", "mean5", "aligned")),
            "median_cpu_correction_seconds": float(np.median(durations)),
            "inference_last_seconds": reference["folds"][fold - 1]["inference_last_seconds"],
            "inference_mean5_seconds": reference["folds"][fold - 1]["inference_mean5_seconds"],
        })
    result = {
        "elapsed_seconds": perf_counter() - start,
        "negative_predictions": {rule: int(joined[rule].lt(0).sum()) for rule in ("last", "mean5", "aligned")},
        "oof_metrics": summarize(joined, cfg.cap, protocol["near_failure_cycles"], rules=("last", "mean5", "aligned")),
        "folds": fold_rows,
    }
    dump(output / "aggregation_summary.json", result)


def run_trial(trial, cfg, protocol, frame, assignments, cutoffs, predictions, reference, output, device, baseline):
    training = trial["training"]
    trial_dir = output / trial["id"]
    trial_dir.mkdir(exist_ok=True)
    marker = trial_dir / "summary.json"
    if marker.exists():
        saved = read_json(marker)
        if saved["trial"] != trial:
            raise ValueError(f"Saved trial does not match manifest: {trial['id']}")
        verify_oof(pd.read_csv(trial_dir / "oof-predictions.csv"), cutoffs)
        return saved
    start = perf_counter()
    reuse = training == baseline
    if reuse:
        trial_predictions, fold_metrics = predictions, reference["folds"]
    else:
        parts, fold_metrics = [], []
        for fold, seed in enumerate(training["fold_seeds"], 1):
            torch.cuda.empty_cache()
            part, metrics = run_fold(fold, seed, cfg, training, protocol, frame, assignments, cutoffs,
                                     trial_dir, device)
            parts.append(part)
            fold_metrics.append(metrics)
        trial_predictions = pd.concat(parts).sort_values("engine")
    verify_oof(trial_predictions, cutoffs)
    trial_predictions.to_csv(trial_dir / "oof-predictions.csv", index=False)
    result = {
        "trial": trial, "reused_baseline": reuse, "elapsed_seconds": perf_counter() - start,
        "total_training_seconds": sum(f["training_seconds"] for f in fold_metrics),
        "total_fold_seconds": sum(f["fold_seconds"] for f in fold_metrics),
        "oof_metrics": summarize(trial_predictions, cfg.cap, protocol["near_failure_cycles"]),
        "folds": fold_metrics,
    }
    dump(marker, result)
    return result


def best_trial(trials):
    return min(trials, key=lambda row: (row["oof_metrics"]["last"]["all"]["rmse"], row["total_fold_seconds"],
                                        row["trial"]["id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/lot3-baseline"))
    parser.add_argument("--config", type=Path, default=Path("configs/lot4.toml"))
    parser.add_argument("--output", type=Path, default=Path("runs/lot4"))
    parser.add_argument("--resume", action="store_true", help="Reuse completed trials in the same run directory")
    args = parser.parse_args()
    settings = read_toml(Path("configs/baseline.toml"))
    training, protocol = settings["training"], settings["protocol"]
    search_settings = read_toml(args.config)
    trials = training_plan(training, search_settings["search"])
    root, splits = Path("data/raw"), Path("data/splits")
    cfg, frame, assignments, cutoffs = read_protocol(root, splits, protocol)
    seed_experiment(training["fold_seeds"][0])
    if not torch.cuda.is_available() or "RTX 4060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 4060 on CUDA device 0")
    device = torch.device("cuda:0")
    versions = {"python": platform.python_version(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__, "gpu": torch.cuda.get_device_name(device)}
    train_digest = file_sha256(root / "train_FD001.txt")
    predictions, reference = read_baseline(args.baseline, settings, cfg, cutoffs, Path(protocol["preparation"]),
                                          train_digest, versions)
    plan = {"settings": search_settings, "protocol": protocol, "trials": trials,
            "training_sha256": train_digest, "preparation_sha256": file_sha256(Path(protocol["preparation"])),
            "baseline_oof_sha256": file_sha256(args.baseline / "oof-predictions.csv"), "versions": versions}
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest = args.output / "trial_manifest.json"
    if manifest.exists():
        if read_json(manifest) != plan:
            raise ValueError("Existing run manifest differs")
    else:
        dump(manifest, plan)
        shutil.copyfile(args.config, args.output / "lot4.toml")
        dump(args.output / "resources.json", read_resources(device))

    aggregation_experiment(args.baseline, predictions, reference, cfg, protocol, args.output)
    results = []
    costs = {}
    for method in ("grid", "random", "cap_sensitivity"):
        started = perf_counter()
        method_results = []
        for trial in (trial for trial in trials if trial["method"] == method):
            print(f"{trial['id']} | lr={trial['training']['learning_rate']:.10g} | "
                  f"batch={trial['training']['batch_size']}", flush=True)
            result = run_trial(trial, cfg, protocol, frame, assignments, cutoffs, predictions,
                               reference, args.output, device, training)
            method_results.append(result)
            print(f"{trial['id']} OOF RMSE = {result['oof_metrics']['last']['all']['rmse']:.4f}", flush=True)
        results.extend(method_results)
        costs[method] = {
            "wall_seconds_this_invocation": perf_counter() - started,
            "total_trial_seconds": sum(row["elapsed_seconds"] for row in method_results),
            "equivalent_fold_seconds": sum(row["total_fold_seconds"] for row in method_results),
            "new_fold_seconds": sum(row["total_fold_seconds"] for row in method_results if not row["reused_baseline"]),
            "evaluated_folds": sum(len(row["folds"]) for row in method_results),
            "reused_baseline_folds": sum(len(row["folds"]) for row in method_results if row["reused_baseline"]),
        }
    winners = {method: best_trial([row for row in results if row["trial"]["method"] == method])["trial"]["id"]
               for method in ("grid", "random")}
    dump(args.output / "summary.json", {"winners": winners, "costs": costs, "results": results})


if __name__ == "__main__":
    main()
