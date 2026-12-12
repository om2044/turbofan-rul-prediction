"""Build Lot 4 figures, metric tables and the frozen evaluation plan."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .baseline import dump
from .data import file_sha256
from .eda import save_figure
from .lot4 import best_trial, read_json, read_toml


RULE_LABELS = {"last": "Dernière fenêtre", "mean5": "Moyenne historique", "aligned": "Moyenne alignée"}
HORIZONS = ("near_failure", "at_or_below_cap", "above_cap")
COLORS = ("#24518b", "#137c80", "#b57636", "#6563a2", "#9e5065", "#7b664f")


def metric_rows(name, metrics, baseline, fold):
    for rule, horizons in metrics.items():
        for horizon, values in horizons.items():
            ref = baseline["last"][horizon]
            yield {
                "trial": name, "fold": fold, "rule": rule, "horizon": horizon, **values,
                "rmse_reduction_pct": 100 * (1 - values["rmse"] / ref["rmse"]) if ref["rmse"] else None,
                "mae_reduction_pct": 100 * (1 - values["mae"] / ref["mae"]) if ref["mae"] else None,
                "r2_delta": values["r2"] - ref["r2"] if values["r2"] is not None and ref["r2"] is not None else None,
            }


def build_tables(results, aggregation, output):
    baseline = aggregation["oof_metrics"]
    baseline_folds = {fold["fold"]: fold["metrics"] for fold in aggregation["folds"]}
    metrics = list(metric_rows("baseline", baseline, baseline, "oof"))
    training_rows = []
    for fold, values in baseline_folds.items():
        metrics.extend(metric_rows("baseline", values, values, fold))
    for trial in results["results"]:
        spec = trial["trial"]
        initial = spec["training"]["learning_rate"]
        batch = spec["training"]["batch_size"]
        for fold in trial["folds"]:
            metrics.extend(metric_rows(spec["id"], fold["metrics"], baseline_folds[fold["fold"]], fold["fold"]))
        metrics.extend(metric_rows(spec["id"], trial["oof_metrics"], baseline, "oof"))
        training_rows.append({
            "trial": spec["id"], "method": spec["method"], "learning_rate": initial, "batch_size": batch,
            "reused_baseline": trial["reused_baseline"], "training_seconds": trial["total_training_seconds"],
            "fold_seconds": trial["total_fold_seconds"], "trial_elapsed_seconds": trial["elapsed_seconds"],
            "inference_last_ms": 1000 * sum(fold["inference_last_seconds"] for fold in trial["folds"]),
            "inference_mean5_ms": 1000 * sum(fold["inference_mean5_seconds"] for fold in trial["folds"]),
            "gpu_peak_allocated_mib": max(fold["peak_allocated_bytes"] for fold in trial["folds"]) / 2**20,
            "gpu_peak_reserved_mib": max(fold["peak_reserved_bytes"] for fold in trial["folds"]) / 2**20,
            **trial["oof_metrics"]["last"]["all"],
        })
    pd.DataFrame(metrics).to_csv(output / "validation_metrics.csv", index=False)
    costs = pd.DataFrame(training_rows)
    costs.to_csv(output / "trial_costs.csv", index=False)
    pd.DataFrame.from_dict(results["costs"], orient="index").to_csv(output / "search_costs.csv", index_label="method")
    return costs


def paired_aggregation(predictions, output, *, cap=125, near=30):
    """Bootstrap paired errors across engines with the fitted models held fixed."""
    rng = np.random.default_rng(2026)
    rows = []
    segments = {
        "all": predictions,
        "near_failure": predictions.loc[predictions["rul"].le(near)],
        "at_or_below_cap": predictions.loc[predictions["rul"].le(cap)],
        "above_cap": predictions.loc[predictions["rul"].gt(cap)],
    }
    for name, values in segments.items():
        errors = values[list(RULE_LABELS)].sub(values["rul"], axis=0).pow(2)
        sampled = rng.integers(0, len(values), size=(5000, len(values)))
        intervals = np.sqrt(errors.to_numpy()[sampled].mean(axis=1))
        point = np.sqrt(errors.mean())
        for comparison, reference in (("mean5", "last"), ("aligned", "last"), ("aligned", "mean5")):
            i, j = list(RULE_LABELS).index(comparison), list(RULE_LABELS).index(reference)
            low, high = np.quantile(intervals[:, i] - intervals[:, j], [0.025, 0.975])
            rows.append((name, len(values), comparison, reference, point[comparison] - point[reference], low, high))
    pd.DataFrame(rows, columns=["horizon", "n", "rule", "reference", "rmse_delta", "ci95_low", "ci95_high"]).to_csv(
        output / "paired_aggregation.csv", index=False,
    )


def selected_series(results, aggregation):
    by_id = {row["trial"]["id"]: row for row in results["results"]}
    return [
        ("Baseline", aggregation["oof_metrics"]["last"]),
        ("Moyenne historique", aggregation["oof_metrics"]["mean5"]),
        ("Moyenne alignée", aggregation["oof_metrics"]["aligned"]),
        ("Meilleure grille", by_id[results["winners"]["grid"]]["oof_metrics"]["last"]),
        ("Meilleure aléatoire", by_id[results["winners"]["random"]]["oof_metrics"]["last"]),
        ("Cible sans plafond", by_id["uncapped"]["oof_metrics"]["last"]),
    ]


def comparison_figure(series, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), sharey=True, layout="constrained")
    for ax, metric, label in zip(axes, ("rmse", "mae"), ("RMSE (cycles)", "MAE (cycles)")):
        bar = ax.barh([name for name, _ in series], [m["all"][metric] for _, m in series], color=COLORS)
        ax.bar_label(bar, fmt="%.2f", padding=4)
        ax.margins(x=0.20)
        ax.set_xlabel(label)
    axes[0].invert_yaxis()
    fig.suptitle("Comparaison sur les 100 moteurs hors pli", weight="bold")
    save_figure(fig, output, "comparaison_globale")


def search_figure(costs, winners, output):
    grid = costs.query("method == 'grid'").pivot(index="batch_size", columns="learning_rate", values="rmse")
    sample = costs.query("method == 'random'")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    ax = axes[0]
    image = ax.imshow(grid.values, cmap="Blues", aspect="auto", interpolation="nearest")
    winner = costs.loc[costs["trial"].eq(winners["grid"])].iloc[0]
    midpoint = (grid.values.min() + grid.values.max()) / 2
    for (row, col), value in np.ndenumerate(grid.values):
        selected = (grid.index[row], grid.columns[col]) == (winner["batch_size"], winner["learning_rate"])
        ax.text(col, row, f"{value:.2f}" + (" ★" if selected else ""), ha="center", va="center",
                color="white" if value > midpoint else "#182f48", weight="bold")
    ax.set(xticks=range(grid.shape[1]), yticks=range(grid.shape[0]),
           xticklabels=[f"{x:g}" for x in grid.columns], yticklabels=grid.index,
           xlabel="Taux d’apprentissage initial", ylabel="Taille du lot", title="Grid Search")
    fig.colorbar(image, ax=ax, label="RMSE (cycles)", shrink=0.84)

    ax = axes[1]
    for (batch, rows), color, marker in zip(sample.groupby("batch_size"), COLORS, ("s", "o")):
        ax.scatter(rows["learning_rate"], rows["rmse"], color=color, marker=marker, s=68, label=f"Lot {batch}")
        for row in rows.itertuples():
            ax.annotate(row.trial[-2:], (row.learning_rate, row.rmse), xytext=(4, 6),
                        textcoords="offset points", fontsize=9)
    ax.set(xscale="log", xlim=(grid.columns[0] * 0.9, grid.columns[-1] * 1.1), xlabel="Taux d’apprentissage initial",
           ylabel="RMSE (cycles)", title="Random Search")
    ax.xaxis.set_major_locator(FixedLocator(grid.columns))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.margins(y=0.19)
    ax.legend(frameon=False)
    save_figure(fig, output, "recherches_hyperparametres")


def horizon_figure(series, output):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), layout="constrained")
    top = 1.24 * max(metrics[horizon]["rmse"] for _, metrics in series for horizon in HORIZONS)
    for ax, picks, title in zip(axes, ((0, 1, 2), (0, 3, 4), (0, 5)),
                               ("Agrégation", "Hyperparamètres", "Plafonnement")):
        index = np.arange(len(HORIZONS))
        width = 0.78 / len(picks)
        for position, pick in enumerate(picks):
            name, metrics = series[pick]
            ax.bar(index + (position - (len(picks) - 1) / 2) * width,
                   [metrics[h]["rmse"] for h in HORIZONS], width=width, label=name, color=COLORS[pick])
        ax.set(title=title, xticks=index, xticklabels=["≤ 30", "≤ 125", "> 125"], xlabel="RUL physique (cycles)",
               ylim=(0, top))
        ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    axes[0].set_ylabel("RMSE (cycles)")
    fig.supxlabel("Le groupe RUL ≤ 30 est inclus dans RUL ≤ 125.", fontsize=9)
    save_figure(fig, output, "comparaison_par_horizon")


def cost_figure(costs, results, output):
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for method, label, color in (("grid", "Grille", COLORS[0]), ("random", "Aléatoire", COLORS[1]),
                                  ("cap_sensitivity", "Sans plafond", COLORS[5])):
        rows = costs.loc[costs["method"].eq(method)]
        ax.scatter(rows["training_seconds"], rows["rmse"], s=55, color=color, label=label)
    points = costs.loc[costs["trial"].isin([*results["winners"].values(), "uncapped"]) | costs["reused_baseline"]]
    for row in points.itertuples():
        label = "Baseline réutilisée" if row.reused_baseline else row.trial
        ax.annotate(label, (row.training_seconds, row.rmse), xytext=(6, 5), textcoords="offset points")
    ax.set(title="Précision et coût d’apprentissage", xlabel="Temps d’apprentissage cumulé sur les 3 plis (s)",
           ylabel="RMSE globale (cycles)")
    ax.margins(x=0.18, y=0.16)
    ax.legend(frameon=False)
    save_figure(fig, output, "performance_cout")


def select_finalists(training, results, aggregation):
    metrics = aggregation["oof_metrics"]
    rule = min(RULE_LABELS, key=lambda name: metrics[name]["all"]["rmse"])
    models = [{"id": "baseline", "training": training, "roles": ["reference"], "rules": ["last"],
               "validation_rmse_last": metrics["last"]["all"]["rmse"]}]
    if rule != "last":
        models[0]["rules"].append(rule)
    selected_trials = [next(row for row in results["results"] if row["trial"]["id"] == trial_id)
                       for trial_id in results["winners"].values()]
    for row in selected_trials:
        trial = row["trial"]
        for model in models:
            if model["training"] == trial["training"]:
                model["roles"].append(trial["method"])
                break
        else:
            models.append({"id": trial["id"], "training": trial["training"], "roles": [trial["method"]],
                           "rules": ["last"], "validation_rmse_last": row["oof_metrics"]["last"]["all"]["rmse"]})
    return models, rule, best_trial(selected_trials)["trial"]["id"]


def freeze(run, plan, preparation, results, aggregation, path):
    baseline = next(trial["training"] for trial in plan["trials"] if trial["id"] == "uncapped").copy()
    baseline.pop("target")
    models, rule, tuned_trial = select_finalists(baseline, results, aggregation)
    content = {
        "dataset": "FD001", "selection_data": "Lot 2 training-engine validation cutoffs",
        "selection_metric": "pooled out-of-fold RMSE", "tie_breaker": "cumulative fold time",
        "final_training_partition": "all 100 official training engines",
        "epochs": baseline["epochs"], "final_seeds": plan["settings"]["final_evaluation"]["seeds"],
        "preprocessing": {"parameters": preparation, **plan["protocol"]},
        "preparation_sha256": plan["preparation_sha256"],
        "prediction_postprocessing": "retain signed predictions for all rules",
        "evaluation_target": "physical terminal RUL in cycles",
        "training_sha256": plan["training_sha256"],
        "validation_trial_manifest_sha256": file_sha256(run / "trial_manifest.json"),
        "validation_summary_sha256": file_sha256(run / "summary.json"),
        "validation_aggregation_sha256": file_sha256(run / "aggregation_summary.json"),
        "winners_by_search": results["winners"], "preferred_tuned_trial": tuned_trial,
        "selected_alternative_rule_on_baseline_weights": rule,
        "target_sensitivity_policy": "reported on validation as a sensitivity analysis",
        "models": models,
    }
    if path.exists():
        if read_json(path) != content:
            raise ValueError(f"Existing final plan differs: {path}")
    else:
        dump(path, content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/lot4"))
    parser.add_argument("--output", type=Path, default=Path("reports/lot4"))
    parser.add_argument("--freeze", type=Path, help="Write the validation-selected Lot 5 plan")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = read_json(args.run / "trial_manifest.json")
    preparation_path = Path(plan["protocol"]["preparation"])
    if file_sha256(preparation_path) != plan["preparation_sha256"]:
        raise ValueError("Preparation configuration differs from the saved run")
    preparation = read_toml(preparation_path)["preparation"]
    results = read_json(args.run / "summary.json")
    aggregation = read_json(args.run / "aggregation_summary.json")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                        "axes.titleweight": "bold", "axes.titlecolor": "#172b41", "svg.fonttype": "none"})
    costs = build_tables(results, aggregation, args.output)
    paired_aggregation(pd.read_csv(args.run / "aggregation_predictions.csv"), args.output,
                       cap=preparation["cap"], near=plan["protocol"]["near_failure_cycles"])
    series = selected_series(results, aggregation)
    comparison_figure(series, args.output)
    search_figure(costs, results["winners"], args.output)
    horizon_figure(series, args.output)
    cost_figure(costs, results, args.output)
    if args.freeze:
        freeze(args.run, plan, preparation, results, aggregation, args.freeze)


if __name__ == "__main__":
    main()
