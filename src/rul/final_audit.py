"""Audit frozen validation artifacts without reading any official test file."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import read_protocol
from .data import file_sha256
from .evaluation import regression
from .lot4 import best_trial, read_baseline, read_json, read_toml, training_plan, verify_oof
from .lot4_figures import select_finalists


def require(condition, message):
    if not condition:
        raise ValueError(f"Pre-evaluation audit failed: {message}")


def audit(data, splits, finalist_path, lot4, baseline_dir):
    finalists = read_json(finalist_path)
    settings = read_toml(baseline_dir / "baseline.toml")
    require(settings == read_toml(Path("configs/baseline.toml")), "baseline configuration changed")
    protocol = settings["protocol"]
    cfg, frame, assignments, cutoffs = read_protocol(data, splits, protocol)
    require(finalists["preprocessing"] == {"parameters": asdict(cfg), **protocol}, "preprocessing changed")
    require(finalists["dataset"] == "FD001" and cfg.window == 30 and len(cfg.features) == 14
            and cfg.cap == 125 and cfg.stride == 1 and cfg.folds == 3, "unexpected FD001 protocol")
    require(set(assignments["fold"]) == {1, 2, 3}, "unexpected fold IDs")
    expected_engines = set(frame["engine"])
    for fold, group in assignments.groupby("fold"):
        roles = {role: set(rows["engine"]) for role, rows in group.groupby("role")}
        require(set(roles) == {"train", "validation"} and not roles["train"] & roles["validation"]
                and roles["train"] | roles["validation"] == expected_engines and len(group) == 100
                and set(cutoffs.loc[cutoffs["fold"].eq(fold), "engine"]) == roles["validation"],
                f"overlapping or incomplete split {fold}")
    prep_path = Path(protocol["preparation"])
    train_hash = file_sha256(data / "train_FD001.txt")
    require(finalists["training_sha256"] == train_hash and finalists["preparation_sha256"] == file_sha256(prep_path),
            "training or preprocessing fingerprint differs")

    for file_name, key in (
        ("trial_manifest.json", "validation_trial_manifest_sha256"),
        ("summary.json", "validation_summary_sha256"),
        ("aggregation_summary.json", "validation_aggregation_sha256"),
    ):
        require(file_sha256(lot4 / file_name) == finalists[key], f"{file_name} differs from frozen fingerprint")
    plan = read_json(lot4 / "trial_manifest.json")
    summary = read_json(lot4 / "summary.json")
    aggregation = read_json(lot4 / "aggregation_summary.json")
    require(plan["protocol"] == protocol and plan["training_sha256"] == train_hash
            and plan["preparation_sha256"] == file_sha256(prep_path)
            and plan["baseline_oof_sha256"] == file_sha256(baseline_dir / "oof-predictions.csv"),
            "Lot 4 provenance differs")
    require(plan["settings"] == read_toml(Path("configs/lot4.toml")), "Lot 4 settings changed")
    expected = training_plan(settings["training"], plan["settings"]["search"])
    require(plan["trials"] == expected == [result["trial"] for result in summary["results"]], "trial plan differs")
    baseline, base_summary = read_baseline(baseline_dir, settings, cfg, cutoffs, prep_path, train_hash, plan["versions"])
    paired = pd.read_csv(lot4 / "aggregation_predictions.csv").sort_values("engine")
    verify_oof(paired, cutoffs)
    np.testing.assert_allclose(paired[["last", "mean5"]], baseline[["last", "mean5"]], rtol=0, atol=1e-10)
    for rule in ("last", "mean5", "aligned"):
        compare_metrics(paired, rule, aggregation["oof_metrics"][rule]["all"])
    for rule in ("last", "mean5"):
        compare_metrics(baseline, rule, base_summary["oof_metrics"][rule]["all"])

    for result in summary["results"]:
        trial = result["trial"]
        predictions = pd.read_csv(lot4 / trial["id"] / "oof-predictions.csv")
        verify_oof(predictions, cutoffs)
        require([(f["fold"], f["seed"]) for f in result["folds"]] == list(enumerate(settings["training"]["fold_seeds"], 1)),
                f"fold seeds differ for {trial['id']}")
        for rule in ("last", "mean5"):
            compare_metrics(predictions, rule, result["oof_metrics"][rule]["all"])
    winners = {method: best_trial([r for r in summary["results"] if r["trial"]["method"] == method])["trial"]["id"]
               for method in ("grid", "random")}
    require(winners == summary["winners"] == finalists["winners_by_search"], "search winners differ")
    models, rule, preferred = select_finalists(settings["training"], summary, aggregation)
    require(models == finalists["models"] and preferred == finalists["preferred_tuned_trial"]
            and rule == finalists["selected_alternative_rule_on_baseline_weights"], "finalist selection differs")
    require(finalists["final_seeds"] == plan["settings"]["final_evaluation"]["seeds"] == [34, 83, 137]
            and finalists["epochs"] == 10 and protocol["historical_windows"] == 5
            and finalists["prediction_postprocessing"] == "retain signed predictions for all rules"
            and [(m["id"], m["rules"]) for m in models] ==
                [("baseline", ["last", "mean5"]), ("grid-05", ["last"]), ("random-06", ["last"])],
            "final inference rules, schedule or seeds differ")
    evidence = {
        "status": "passed", "finalist_sha256": file_sha256(finalist_path), "training_sha256": train_hash,
        "training_engines": len(expected_engines), "training_rows": len(frame),
        "out_of_fold_engines": len(cutoffs), "verified_trials": len(expected), "winners": winners,
        "folds_sha256": protocol["folds_sha256"], "cutoffs_sha256": protocol["cutoffs_sha256"],
        "test_files_read_by_this_audit": [],
    }
    return finalists, cfg, frame, evidence


def compare_metrics(predictions, rule, expected):
    actual = regression(predictions["rul"], predictions[rule])
    require(actual["n"] == expected["n"], "validation metric count differs")
    for metric in ("rmse", "mae", "r2", "bias"):
        np.testing.assert_allclose(actual[metric], expected[metric], rtol=0, atol=1e-10)
