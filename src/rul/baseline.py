"""Train the FD001 reference LSTM on the frozen, engine-level folds."""

import argparse
import ctypes
import json
import os
import platform
import random
import shutil
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import file_sha256, load_fd001, verify_fingerprint
from .evaluation import evaluate, regression, summarize, synchronize
from .model import ReferenceLSTM
from .preparation import Preparation, prepare_fold


def seed_experiment(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def read_protocol(root, directory, protocol):
    assignments_path = directory / "folds.csv"
    cutoffs_path = directory / "validation_cutoffs.csv"
    for path, key in [(assignments_path, "folds_sha256"), (cutoffs_path, "cutoffs_sha256")]:
        if file_sha256(path) != protocol[key]:
            raise ValueError(f"{path}: digest differs from the frozen Lot 2 manifest")
    cfg = Preparation.read(Path(protocol["preparation"]))
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    verify_fingerprint(root / "train_FD001.txt", provenance)
    frame = load_fd001(root, "train")
    assignments = pd.read_csv(assignments_path)
    cutoffs = pd.read_csv(cutoffs_path)
    failure = cutoffs["engine"].map(frame.groupby("engine")["cycle"].max())
    if (cutoffs["failure_cycle"] != failure).any() or (cutoffs["rul_physical"] != failure - cutoffs["cutoff"]).any():
        raise ValueError("Inconsistent cutoff targets")
    if cutoffs["engine"].duplicated().any() or set(cutoffs["engine"]) != set(frame["engine"]):
        raise ValueError("Expected one frozen validation cutoff for each training engine")
    return cfg, frame, assignments, cutoffs


def make_optimizer(model, cfg):
    return torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg["learning_rate"], betas=(0.9, 0.999), eps=cfg["adam_epsilon"],
    )


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = torch.zeros((), device=device, dtype=torch.float64)
    samples = 0
    for batch in loader:
        values, targets = batch["x"].to(device), batch["y"].to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(values)
        loss = nn.functional.mse_loss(prediction, targets)
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(targets)
        samples += len(targets)
    result = float(total.item() / samples)
    if not np.isfinite(result):
        raise FloatingPointError("Non-finite training loss")
    return result


def read_resources(device):
    free, total = torch.cuda.mem_get_info(device)
    readings = {"vram_free_bytes": free, "vram_total_bytes": total, "disk_free_bytes": shutil.disk_usage(".").free}
    if platform.system() == "Windows":
        memory = (ctypes.c_uint64 * 8)()
        ctypes.cast(memory, ctypes.POINTER(ctypes.c_uint32))[0] = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            readings.update(ram_usable_bytes=memory[1], ram_free_bytes=memory[2])
    return readings


def smoke_test(device, cfg, training):
    model = ReferenceLSTM(cfg.window, len(cfg.features)).to(device)
    optimizer = make_optimizer(model, training)
    values = torch.randn(8, cfg.window, len(cfg.features)).to(device)
    targets = torch.full((8,), 60.0).to(device)
    parameter = model.head[-1].weight
    before = parameter.detach().clone()
    predictions = model(values)
    loss = nn.functional.mse_loss(predictions, targets)
    loss.backward()
    if not torch.isfinite(predictions).all() or not torch.isfinite(loss):
        raise FloatingPointError("Non-finite CUDA smoke test output")
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
        raise FloatingPointError("Missing or non-finite CUDA smoke test gradient")
    optimizer.step()
    delta = float((parameter.detach() - before).abs().max())
    if delta <= 0 or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("CUDA optimizer did not produce a finite weight update")
    if {values.device, targets.device, predictions.device, parameter.device, loss.device} != {device}:
        raise RuntimeError("CUDA placement check failed")
    return {
        "model_device": str(parameter.device), "input_device": str(values.device),
        "prediction_device": str(predictions.device), "loss_device": str(loss.device),
        "loss": float(loss.detach()), "max_weight_update": delta, "gradients_finite": True,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "stored_parameters": sum(p.numel() for p in model.parameters()),
    }


def save_checkpoint(path, model, scaler, fold, seed, features, training, provenance):
    torch.save({
        "model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "window": model.window, "features": features, "fold": fold, "seed": seed,
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "var": scaler.var_.tolist(),
                   "n_samples_seen": int(scaler.n_samples_seen_)},
        "training": training, "provenance": provenance,
    }, path)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ReferenceLSTM(checkpoint["window"], len(checkpoint["features"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_fold(fold, seed, cfg, training, protocol, frame, assignments, cutoffs, output, device):
    start = perf_counter()
    scaler, train, validation = prepare_fold(
        frame, assignments, cutoffs, fold, cfg, training_target=training.get("target", "rul_capped"),
    )
    seed_experiment(seed)
    loader = DataLoader(train, batch_size=training["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    torch.cuda.reset_peak_memory_stats(device)
    model = ReferenceLSTM(cfg.window, len(cfg.features)).to(device)
    optimizer = make_optimizer(model, training)
    epochs = []
    for epoch in range(1, training["epochs"] + 1):
        rate = training["learning_rate"] if epoch <= training["decay_after"] else training["late_learning_rate"]
        optimizer.param_groups[0]["lr"] = rate
        synchronize(device)
        epoch_start = perf_counter()
        loss = train_epoch(model, loader, optimizer, device)
        synchronize(device)
        seconds = perf_counter() - epoch_start
        terminal, _, last_seconds = evaluate(model, validation, device, training["batch_size"], 1, fold)
        val_rmse = regression(terminal["rul"], terminal["last"])["rmse"]
        epochs.append({"epoch": epoch, "learning_rate": rate, "train_mse": loss,
                       "validation_physical_mse": val_rmse**2, "train_seconds": seconds})
        print(f"Fold {fold} | epoch {epoch:02d} | train MSE {loss:.2f} | val RMSE {val_rmse:.2f} | {seconds:.2f} s",
              flush=True)

    predictions, window_predictions, mean_seconds = evaluate(
        model, validation, device, training["batch_size"], protocol["historical_windows"], fold,
    )
    predictions["last"] = terminal["last"]
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    path = output / f"fold-{fold}-model.pt"
    save_checkpoint(path, model, scaler, fold, seed, cfg.features, training, protocol)
    reloaded, _ = load_checkpoint(path, device)
    reloaded_predictions, _, _ = evaluate(
        reloaded, validation, device, training["batch_size"], protocol["historical_windows"], fold,
    )
    reloaded_terminal, _, _ = evaluate(reloaded, validation, device, training["batch_size"], 1, fold)
    reloaded_predictions["last"] = reloaded_terminal["last"]
    np.testing.assert_array_equal(reloaded_predictions[["last", "mean5"]], predictions[["last", "mean5"]])
    pd.DataFrame(epochs).to_csv(output / f"fold-{fold}-history.csv", index=False)
    predictions.to_csv(output / f"fold-{fold}-predictions.csv", index=False)
    window_predictions.to_csv(output / f"fold-{fold}-windows.csv", index=False)
    result = {
        "fold": fold, "seed": seed, "train_windows": len(train), "n_validation": len(validation),
        "training_seconds": sum(row["train_seconds"] for row in epochs),
        "fold_seconds": perf_counter() - start,
        "inference_last_seconds": last_seconds, "inference_mean5_seconds": mean_seconds,
        "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
        "checkpoint_predictions_exact": True,
        "metrics": summarize(predictions, cfg.cap, protocol["near_failure_cycles"]),
    }
    dump(output / f"fold-{fold}-metrics.json", result)
    return predictions, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.toml"))
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--output", type=Path, default=Path("runs/lot3-baseline"))
    args = parser.parse_args()

    settings = tomllib.loads(args.config.read_text(encoding="utf-8"))
    training, protocol = settings["training"], settings["protocol"]
    cfg, frame, assignments, cutoffs = read_protocol(args.data, args.splits, protocol)
    if len(training["fold_seeds"]) != cfg.folds:
        raise ValueError("Expected one seed per fold")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, args.output / "baseline.toml")
    shutil.copyfile(protocol["preparation"], args.output / "preparation.toml")
    seed_experiment(training["fold_seeds"][0])
    if not torch.cuda.is_available() or "RTX 4060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The RTX 4060 must be available as CUDA device 0")
    device = torch.device("cuda:0")
    start = perf_counter()
    preflight = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(device), "device": str(device),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "training_sha256": file_sha256(args.data / "train_FD001.txt"),
        "preparation_sha256": file_sha256(Path(protocol["preparation"])),
        "resources": read_resources(device),
        "smoke": smoke_test(device, cfg, training),
    }
    dump(args.output / "preflight.json", preflight)
    print(f"CUDA smoke test passed on {preflight['gpu']}: {preflight['smoke']['max_weight_update']:.6f} update",
          flush=True)

    all_predictions = []
    fold_metrics = []
    for fold, seed in enumerate(training["fold_seeds"], start=1):
        torch.cuda.empty_cache()
        part, metrics = run_fold(fold, seed, cfg, training, protocol, frame, assignments, cutoffs, args.output, device)
        all_predictions.append(part)
        fold_metrics.append(metrics)

    predictions = pd.concat(all_predictions).sort_values("engine")
    expected = cutoffs.rename(columns={"rul_physical": "rul"}).sort_values("engine")
    pd.testing.assert_frame_equal(
        predictions[["fold", "engine", "cutoff", "rul"]].reset_index(drop=True),
        expected[["fold", "engine", "cutoff", "rul"]].reset_index(drop=True), check_dtype=False,
    )
    predictions.to_csv(args.output / "oof-predictions.csv", index=False)
    dump(args.output / "summary.json", {
        "elapsed_seconds": perf_counter() - start, "folds": fold_metrics,
        "oof_metrics": summarize(predictions, cfg.cap, protocol["near_failure_cycles"]),
    })
    print(f"Completed {len(predictions)} out-of-fold predictions in {args.output}", flush=True)


if __name__ == "__main__":
    main()
