"""Audit the final checkpoints, export ONNX, and record synthetic CPU comparisons."""

import argparse
import json
import platform
import tempfile
import warnings
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from rul.baseline import dump, load_checkpoint
from rul.data import file_sha256

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("baseline", "grid-05", "random-06")
WINDOW = 30
OPSET = 17
ABS_TOLERANCE = 1e-4
WARMUP = 15
REPEATS = 120


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit():
    run = ROOT / "runs/lot5a"
    plan_path = ROOT / "configs/lot5-finalists.json"
    plan = read_json(plan_path)
    ledger = read_json(run / "training.json")
    features = [f"s{sensor}" for sensor in plan["preprocessing"]["parameters"]["sensors"]]
    specs = {row["id"]: row for row in plan["models"]}
    seeds = plan["final_seeds"]
    require(tuple(specs) == MODELS and len(set(seeds)) == 3, "Unexpected finalist roster")
    expected = {(model, seed) for model in MODELS for seed in seeds}
    actual = {(entry["model"], entry["seed"]) for entry in ledger["runs"]}
    require(expected == actual and len(ledger["runs"]) == len(expected), "Incomplete checkpoint roster")

    # Freeze one common seed by numeric order, before opening the checkpoints.
    selected_seed = min(seeds)
    selected, checked = {}, []
    common_scaler = None
    device = torch.device("cpu")
    for entry in ledger["runs"]:
        name, seed = entry["model"], entry["seed"]
        path = run / f"{name}-seed-{seed}.pt"
        digest = file_sha256(path)
        require(path.name == entry["checkpoint"] and digest == entry["checkpoint_sha256"], f"Hash mismatch: {path.name}")
        model, checkpoint = load_checkpoint(path, device)
        expected_provenance = {
            "model_id": name, "partition": "train_FD001",
            "finalist_sha256": file_sha256(plan_path), "training_sha256": plan["training_sha256"],
        }
        require(checkpoint["provenance"] == expected_provenance
                and checkpoint["seed"] == seed and checkpoint["fold"] == "full_train"
                and checkpoint["features"] == features and checkpoint["window"] == WINDOW
                and checkpoint["training"] == specs[name]["training"], f"Invalid metadata: {path.name}")
        scaler = checkpoint["scaler"]
        require(scaler["n_samples_seen"] == ledger["scaler_fit_rows"] == ledger["audit"]["training_rows"],
                f"Invalid scaler row count: {path.name}")
        for field in ("mean", "scale", "var"):
            require(len(scaler[field]) == len(features) and np.isfinite(scaler[field]).all(),
                    f"Invalid scaler field {field}: {path.name}")
        require(np.all(np.array(scaler["scale"]) > 0) and np.all(np.array(scaler["var"]) >= 0), "Invalid scaler values")
        require(all(v.dtype == torch.float32 and torch.isfinite(v).all().item() for v in checkpoint["model"].values()),
                f"Invalid tensor: {path.name}")
        if common_scaler is None:
            common_scaler = scaler
        require(scaler == common_scaler, f"Scaler mismatch: {path.name}")
        checked.append({"checkpoint": path.name, "sha256": digest, "bytes": path.stat().st_size})
        if seed == selected_seed:
            selected[name] = (model, checkpoint, digest)

    manifest = {
        "schema_version": 1,
        "dataset": plan["dataset"],
        "features": features,
        "window": WINDOW,
        "stride_cycles": 1,
        "scaler": common_scaler,
        "seed_policy": "minimum_archived_seed_shared_across_models",
        "seed": selected_seed,
        "input": {"name": "window", "type": "float32", "shape": [1, WINDOW, len(features)]},
        "output": {"name": "rul", "type": "float32", "shape": [1], "unit": "cycles", "rule": "last", "clipping": False},
        "training_cap_cycles": plan["preprocessing"]["parameters"]["cap"],
        "opset": OPSET,
        "models": {},
    }
    return manifest, selected, checked


def synthetic_windows(manifest):
    rng = np.random.default_rng(6026)
    shape = tuple(manifest["input"]["shape"][1:])
    phases = np.linspace(0, 2 * np.pi, WINDOW)[:, None]
    noise = rng.normal(0, 0.15, size=(12, *shape))
    cases = {
        "scaler-center": np.zeros(shape),
        "positive-offset": np.full(shape, 4.0),
        "negative-offset": np.full(shape, -4.0),
        "alternating": np.broadcast_to((np.arange(WINDOW)[:, None] % 2 * 2 - 1) * 7, shape),
    }
    for index, perturbation in enumerate(noise):
        trend = np.cos(phases + rng.uniform(0, 2 * np.pi, size=(1, shape[1])))
        ramp = np.linspace(-1, 1, WINDOW)[:, None] * rng.uniform(-2, 2, size=(1, shape[1]))
        cases[f"synthetic-{index + 1:02}"] = trend + ramp + perturbation
    scaler = manifest["scaler"]
    return {name: value * np.array(scaler["scale"]) + scaler["mean"] for name, value in cases.items()}


def time_calls(call, cases):
    for index in range(WARMUP):
        call(cases[index % len(cases)])
    timings = []
    for index in range(REPEATS):
        start = perf_counter_ns()
        call(cases[index % len(cases)])
        timings.append((perf_counter_ns() - start) / 1e6)
    return {"warmup": WARMUP, "repeats": REPEATS, "median_ms": float(np.median(timings)),
            "p95_ms": float(np.percentile(timings, 95))}


def convert(model, path):
    # The fixed batch dimension preserves the implicit one-window initial state.
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        torch.onnx.export(model, torch.zeros(1, WINDOW, model.features), str(path), dynamo=False,
                          opset_version=OPSET, input_names=["window"], output_names=["rul"])
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    operators = Counter(node.op_type for node in graph.graph.node)
    require(operators["LSTM"] == 3 and all(node.domain in ("", "ai.onnx") for node in graph.graph.node),
            "Expected three standard ONNX LSTM nodes, without custom operators")
    return dict(sorted(operators.items())), sorted({str(item.message) for item in messages})


def compare(model, path, cases):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    start = perf_counter_ns()
    session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
    session_ms = (perf_counter_ns() - start) / 1e6
    input_meta, = session.get_inputs()
    output_meta, = session.get_outputs()
    require((input_meta.name, input_meta.type, input_meta.shape) == ("window", "tensor(float)", [1, WINDOW, model.features])
            and (output_meta.name, output_meta.type, output_meta.shape) == ("rul", "tensor(float)", [1]),
            f"Unexpected ONNX tensor contract in {path.name}")

    def pytorch(tensor):
        return model(torch.from_numpy(tensor)).item()

    def runtime(tensor):
        return session.run(["rul"], {"window": tensor})[0].item()

    with torch.inference_mode():
        reference = [pytorch(case) for case in cases]
        prediction = [runtime(case) for case in cases]
        np.testing.assert_allclose(prediction, reference, atol=ABS_TOLERANCE, rtol=0)
        timings = {"pytorch_cpu": time_calls(pytorch, cases), "onnx_cpu": time_calls(runtime, cases)}
    return reference, prediction, {"session_ms": session_ms, **timings,
                                   "max_abs_error": float(np.max(np.abs(np.subtract(reference, prediction))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "deployment/assets")
    parser.add_argument("--evidence", type=Path, default=ROOT / "deployment/evidence")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest, selected, checked = audit()
    raw = synthetic_windows(manifest)

    args.output.mkdir(parents=True, exist_ok=True)
    args.evidence.mkdir(parents=True, exist_ok=True)
    fixture = {"origin": "synthetic", "atol_cycles": ABS_TOLERANCE, "cases": [], "predictions": {}}
    details = {"python": platform.python_version(), "platform": platform.platform(), "threads": 1,
               "torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
               "checkpoint_audit": checked, "models": {}}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory)
        for index, name in enumerate(MODELS):
            model, checkpoint, digest = selected[name]
            mean = np.array(checkpoint["scaler"]["mean"], dtype=np.float64)
            scale = np.array(checkpoint["scaler"]["scale"], dtype=np.float64)
            cases = [((rows - mean) / scale).astype(np.float32)[None, ...] for rows in raw.values()]
            if index == 0:
                fixture["cases"] = [{"id": key, "rows": rows.tolist(), "tensor": case.flatten().tolist()}
                                    for (key, rows), case in zip(raw.items(), cases)]
                frame = pd.DataFrame(raw["synthetic-01"], columns=manifest["features"])
                frame.insert(0, "cycle", range(1, WINDOW + 1))
                frame.to_csv(staged / "exemple-synthetique.csv", index=False)
            path = staged / f"{name}.onnx"
            operators, messages = convert(model, path)
            reference, cpu, stats = compare(model, path, cases)
            manifest["models"][name] = {"file": path.name, "bytes": path.stat().st_size,
                                        "sha256": file_sha256(path), "checkpoint_sha256": digest}
            fixture["predictions"][name] = {"pytorch_cpu": reference, "onnx_cpu": cpu}
            details["models"][name] = {"operators": operators, "export_warnings": messages, **stats}

        dump(staged / "manifest.json", manifest)
        for path in staged.iterdir():
            path.replace(args.output / path.name)
    dump(args.evidence / "fixtures.json", fixture)
    dump(args.evidence / "cpu.json", details)
    print(f"Audited {len(checked)} checkpoints, exported {len(selected)} models, verified {len(raw)} windows per model.")


if __name__ == "__main__":
    main()
