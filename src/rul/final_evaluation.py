"""Train frozen finalists, persist blind predictions and score FD001 exactly once per run."""

import argparse
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .baseline import dump, load_checkpoint, make_optimizer, read_resources, save_checkpoint, seed_experiment, train_epoch
from .data import add_training_targets, file_sha256, load_fd001, verify_fingerprint
from .evaluation import evaluate, regression, synchronize
from .final_audit import audit, require
from .lot4 import read_json
from .preparation import Windows


INFERENCE_BATCH_SIZE = 128
BOOTSTRAP_SEED = 2026
BOOTSTRAP_DRAWS = 10_000


def cuda_device(seed):
    seed_experiment(seed)
    if not torch.cuda.is_available() or "RTX 4060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected RTX 4060 on CUDA device 0")
    return torch.device("cuda:0")


def versions(device):
    return {
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(device),
    }


def fit_finalist(spec, seed, cfg, dataset, scaler, evidence, output, device):
    from .model import ReferenceLSTM

    started = perf_counter()
    settings = spec["training"]
    name = f"{spec['id']}-seed-{seed}"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    seed_experiment(seed)
    model = ReferenceLSTM(cfg.window, len(cfg.features)).to(device)
    optimizer = make_optimizer(model, settings)
    loader = DataLoader(
        dataset, batch_size=settings["batch_size"], shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    histories = []
    for epoch in range(1, settings["epochs"] + 1):
        rate = settings["learning_rate"] if epoch <= settings["decay_after"] else settings["late_learning_rate"]
        optimizer.param_groups[0]["lr"] = rate
        synchronize(device)
        start = perf_counter()
        loss = train_epoch(model, loader, optimizer, device)
        synchronize(device)
        histories.append((epoch, rate, loss, perf_counter() - start))
        print(f"{name} epoch {epoch:02d}: MSE {loss:.2f}, {histories[-1][-1]:.2f} s", flush=True)

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    path = output / f"{name}.pt"
    provenance = {"model_id": spec["id"], "finalist_sha256": evidence["finalist_sha256"],
                  "training_sha256": evidence["training_sha256"], "partition": "train_FD001"}
    save_checkpoint(path, model, scaler, "full_train", seed, cfg.features, settings, provenance)
    restored, _ = load_checkpoint(path, device)
    model.eval()
    with torch.inference_mode():
        samples = torch.stack([dataset[i]["x"] for i in (0, len(dataset) - 1)]).to(device)
        torch.testing.assert_close(restored(samples), model(samples), atol=0, rtol=0)
    history_path = output / f"{name}-history.csv"
    pd.DataFrame(histories, columns=["epoch", "learning_rate", "train_mse", "train_seconds"]).to_csv(
        history_path, index=False,
    )
    return {
        "model": spec["id"], "seed": seed, "checkpoint": path.name, "checkpoint_sha256": file_sha256(path),
        "history": history_path.name, "train_seconds": sum(h[-1] for h in histories),
        "elapsed_seconds": perf_counter() - started, "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved, "checkpoint_reloads_exactly": True,
    }


def train_all(plan, cfg, frame, evidence, output):
    device = cuda_device(plan["final_seeds"][0])
    ledger_path = output / "training.json"
    if ledger_path.exists():
        raise FileExistsError(f"Completed training already exists at {ledger_path}")
    scaler = StandardScaler().fit(frame[cfg.features])
    capped = add_training_targets(frame, cfg.cap)
    dataset = Windows(capped, cfg.features, scaler, cfg.window, cfg.stride, "rul_capped")
    require(len(dataset) == 17_731 and not dataset.skipped_engines, "unexpected full-train windows")
    started = perf_counter()
    ledger = {
        "versions": versions(device), "resources": read_resources(device), "audit": evidence,
        "train_windows": len(dataset), "scaler_fit_rows": int(scaler.n_samples_seen_), "runs": [],
    }
    for spec in plan["models"]:
        for seed in plan["final_seeds"]:
            ledger["runs"].append(fit_finalist(spec, seed, cfg, dataset, scaler, evidence, output, device))
    ledger["elapsed_seconds"] = perf_counter() - started
    dump(ledger_path, ledger)


def restore_scaler(checkpoint):
    params = checkpoint["scaler"]
    scaler = StandardScaler()
    for name in ("mean", "scale", "var"):
        setattr(scaler, f"{name}_", np.array(params[name], dtype=np.float64))
    scaler.n_samples_seen_ = params["n_samples_seen"]
    scaler.n_features_in_ = len(checkpoint["features"])
    scaler.feature_names_in_ = np.asarray(checkpoint["features"], dtype=object)
    return scaler


def read_official_targets(path, engines):
    lines = path.read_text(encoding="ascii").splitlines()
    expected = sorted(engines)
    if expected != list(range(1, len(expected) + 1)) or len(lines) != len(expected):
        raise ValueError("Official RUL vector must have one row per engine, in engine order")
    if any(not line.strip().isdecimal() for line in lines):
        raise ValueError("Official RUL vector must contain only nonnegative integers")
    return pd.Series([int(line.strip()) for line in lines], index=expected, name="rul")


def predict_all(plan, cfg, data, evidence, ledger, output, device):
    require(ledger["audit"] == evidence and ledger["versions"] == versions(device), "training ledger differs")
    specs = {spec["id"]: spec for spec in plan["models"]}
    expected = [(spec["id"], seed) for spec in plan["models"] for seed in plan["final_seeds"]]
    require([(entry["model"], entry["seed"]) for entry in ledger["runs"]] == expected, "incomplete checkpoint roster")
    for entry in ledger["runs"]:
        require(file_sha256(output / entry["checkpoint"]) == entry["checkpoint_sha256"], "checkpoint bytes changed")

    provenance = read_json(data / "provenance.json")
    verify_fingerprint(data / "test_FD001.txt", provenance)
    frame = load_fd001(data, "test")
    results, timings = [], []
    for entry in ledger["runs"]:
        spec = specs[entry["model"]]
        model, payload = load_checkpoint(output / entry["checkpoint"], device)
        require(payload["features"] == cfg.features and payload["window"] == cfg.window
                and payload["training"] == spec["training"] and payload["fold"] == "full_train"
                and payload["seed"] == entry["seed"] and payload["provenance"]["model_id"] == spec["id"]
                and payload["provenance"]["finalist_sha256"] == evidence["finalist_sha256"]
                and payload["provenance"]["training_sha256"] == evidence["training_sha256"]
                and payload["scaler"]["n_samples_seen"] == ledger["scaler_fit_rows"],
                f"checkpoint metadata differs for {entry['checkpoint']}")
        scaler = restore_scaler(payload)
        dataset = Windows(frame, cfg.features, scaler, cfg.window, cfg.stride, terminal=True)
        require(len(dataset) == 100 and not dataset.skipped_engines, "expected a full test window per engine")
        with torch.inference_mode():
            model(dataset[0]["x"].unsqueeze(0).to(device))
        synchronize(device)
        for rule in spec["rules"]:
            count = 1 if rule == "last" else plan["preprocessing"]["historical_windows"]
            terminal, _, elapsed = evaluate(model, dataset, device, INFERENCE_BATCH_SIZE, count, 0)
            require(terminal["rul"].isna().all(), "unexpected labels during blind prediction")
            results.append(terminal[["engine", "cutoff", "n_windows", rule]].rename(columns={rule: "prediction"})
                           .assign(model=spec["id"], seed=entry["seed"], rule=rule))
            timings.append({"model": spec["id"], "seed": entry["seed"], "rule": rule,
                            "inference_seconds": elapsed})
    return pd.concat(results, ignore_index=True), pd.DataFrame(timings)


def summarize_predictions(predictions, cap, near):
    masks = {
        "all": predictions["rul"].notna(), "near_failure": predictions["rul"].le(near),
        "mid_horizon": predictions["rul"].gt(near) & predictions["rul"].le(cap),
        "at_or_below_cap": predictions["rul"].le(cap), "above_cap": predictions["rul"].gt(cap),
    }
    rows = []
    for segment, mask in masks.items():
        for (model, rule, seed), group in predictions.loc[mask].groupby(["model", "rule", "seed"]):
            rows.append({"model": model, "rule": rule, "seed": seed, "horizon": segment,
                         **regression(group["rul"], group["prediction"]),
                         "overestimates": int(group["error"].gt(0).sum()),
                         "underestimates": int(group["error"].lt(0).sum())})
    return pd.DataFrame(rows)


def paired_bootstrap(predictions, seeds, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Return the mean per-seed RMSE difference with engines resampled jointly."""
    errors = predictions.loc[predictions["rule"].eq("last")].assign(squared=lambda p: p["error"].pow(2))
    matrices = []
    for model in ("grid-05", "baseline"):
        matrix = errors.loc[errors["model"].eq(model)].pivot(index="engine", columns="seed", values="squared")
        if matrix.columns.tolist() != sorted(seeds) or matrix.isna().any().any():
            raise ValueError("Bootstrap requires the complete seed roster for each model")
        matrices.append(matrix)
    if not matrices[0].index.equals(matrices[1].index):
        raise ValueError("Bootstrap requires matched engine IDs")
    grid, base = (matrix.to_numpy() for matrix in matrices)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(grid), size=(draws, len(grid)))
    differences = np.sqrt(grid[indices].mean(axis=1)).mean(axis=1) - np.sqrt(base[indices].mean(axis=1)).mean(axis=1)
    lo, hi = np.quantile(differences, [0.025, 0.975])
    return {
        "statistic": "mean of the per-seed RMSE differences (Grid 05 minus baseline, last window)",
        "unit": "cycles", "draws": draws, "seed": seed, "engines": len(grid), "training_seeds": sorted(seeds),
        "observed_delta": float(np.sqrt(grid.mean(axis=0)).mean() - np.sqrt(base.mean(axis=0)).mean()),
        "percentile_ci95_low": float(lo), "percentile_ci95_high": float(hi),
    }, differences


def evaluate_all(plan, cfg, data, evidence, output):
    if (output / "summary.csv").exists():
        raise FileExistsError("Official scoring already completed for this run")
    device = cuda_device(plan["final_seeds"][0])
    ledger = read_json(output / "training.json")
    blind, timing = predict_all(plan, cfg, data, evidence, ledger, output, device)
    expected_rows = 100 * len(plan["final_seeds"]) * sum(len(spec["rules"]) for spec in plan["models"])
    require(len(blind) == expected_rows and not blind.duplicated(["model", "seed", "rule", "engine"]).any(),
            "wrong blind prediction roster")
    blind_path = output / "blind_predictions.csv"
    blind.to_csv(blind_path, index=False)

    target_path = data / "RUL_FD001.txt"
    verify_fingerprint(target_path, read_json(data / "provenance.json"))
    targets = read_official_targets(target_path, blind["engine"].unique())
    predictions = blind.join(targets, on="engine")
    predictions["error"] = predictions["prediction"] - predictions["rul"]
    predictions.to_csv(output / "official_predictions.csv", index=False)
    rows = summarize_predictions(predictions, cfg.cap, plan["preprocessing"]["near_failure_cycles"])
    costs = pd.DataFrame(ledger["runs"])[["model", "seed", "train_seconds", "elapsed_seconds",
                                         "peak_allocated_bytes", "peak_reserved_bytes"]]
    rows = rows.merge(costs, on=["model", "seed"]).merge(timing, on=["model", "seed", "rule"])
    rows.to_csv(output / "metrics_by_seed.csv", index=False)
    metrics = ["rmse", "mae", "r2", "bias", "overestimates", "underestimates", "train_seconds", "elapsed_seconds",
               "inference_seconds", "peak_allocated_bytes", "peak_reserved_bytes"]
    summary = rows.groupby(["model", "rule", "horizon"], sort=False).agg(
        engines=("n", "first"), seeds=("seed", "count"), **{
            f"{name}_{stat}": (name, stat) for name in metrics for stat in ("mean", "std")
        },
    ).reset_index()
    statistics, draws = paired_bootstrap(predictions, plan["final_seeds"])
    pd.DataFrame({"grid_minus_baseline_rmse": draws}).to_csv(output / "bootstrap_draws.csv", index=False)
    dump(output / "bootstrap.json", statistics)
    dump(output / "official_evaluation.json", {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint_count": len(ledger["runs"]), "n_official_predictions": len(predictions),
        "audit_sha256": file_sha256(output / "audit.json"), "blind_predictions_sha256": file_sha256(blind_path),
        "official_target_sha256": file_sha256(target_path),
        "official_features_sha256": file_sha256(data / "test_FD001.txt"),
        "inference_batch_size": INFERENCE_BATCH_SIZE,
    })
    summary.to_csv(output / "summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "train", "evaluate"])
    parser.add_argument("--output", type=Path, default=Path("runs/lot5a"))
    args = parser.parse_args()
    data = Path("data/raw")
    plan, cfg, frame, evidence = audit(data, Path("data/splits"), Path("configs/lot5-finalists.json"),
                                       Path("runs/lot4"), Path("runs/lot3-baseline"))
    audit_path = args.output / "audit.json"
    if args.stage == "audit":
        args.output.mkdir(parents=True, exist_ok=True)
        if audit_path.exists():
            require(read_json(audit_path) == evidence, "existing audit record differs")
        else:
            dump(audit_path, evidence)
        print(f"Audit passed: {evidence['verified_trials']} archived trials, no official test files read.")
        return
    require(audit_path.exists() and read_json(audit_path) == evidence, "run the audit stage first")
    if args.stage == "train":
        train_all(plan, cfg, frame, evidence, args.output)
    else:
        evaluate_all(plan, cfg, data, evidence, args.output)


if __name__ == "__main__":
    main()
