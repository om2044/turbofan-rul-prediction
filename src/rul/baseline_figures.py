"""Render the baseline figures and tables from saved results."""

import argparse
import json
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .eda import save_figure


RULES = ("last", "mean5")
LABELS = ("Dernière fenêtre", "Moyenne des 5 dernières*")
COLORS = ("#24518b", "#ae563a")


def metric_tables(summary, output):
    folds = []
    for fold in summary["folds"]:
        for rule in RULES:
            folds.append({"fold": fold["fold"], "rule": rule, **fold["metrics"][rule]["all"],
                          "training_seconds": fold["training_seconds"],
                          "inference_seconds": fold[f"inference_{rule}_seconds"]})
    horizons = []
    for rule in RULES:
        aggregates = summary["oof_metrics"][rule]
        folds.append({"fold": "global", "rule": rule, **aggregates["all"],
                      "training_seconds": sum(fold["training_seconds"] for fold in summary["folds"]),
                      "inference_seconds": sum(fold[f"inference_{rule}_seconds"] for fold in summary["folds"])})
        horizons.extend({"rule": rule, "segment": name, **metrics} for name, metrics in aggregates.items())
    pd.DataFrame(folds).to_csv(output / "metrics_by_fold.csv", index=False)
    pd.DataFrame(horizons).to_csv(output / "metrics_by_horizon.csv", index=False)


def learning_curves(run, folds, decay_after, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for fold, color in zip(folds, ("#24518b", "#137c80", "#ae563a")):
        index = fold["fold"]
        history = pd.read_csv(run / f"fold-{index}-history.csv")
        for ax, column in zip(axes, ("train_mse", "validation_physical_mse")):
            ax.plot(history["epoch"], history[column], marker="o", markersize=3.5, color=color, label=f"Pli {index}")
    for ax, title in zip(axes, ("Apprentissage · cible plafonnée", "Validation · RUL physique")):
        ax.axvline(decay_after + 0.5, linestyle="--", linewidth=1, color="#657387")
        ax.set(title=title, xlabel="Époque", ylabel="MSE (cycles²)", xticks=range(1, len(history) + 1))
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(frameon=False)
    save_figure(fig, output, "courbes_apprentissage")


def prediction_figures(predictions, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), layout="constrained")
    limits = predictions[["rul", *RULES]].to_numpy()
    lo, hi = min(0.0, limits.min() - 5), limits.max() + 5
    for ax, rule, label, color in zip(axes, RULES, LABELS, COLORS):
        ax.scatter(predictions["rul"], predictions[rule], s=24, alpha=0.75, color=color, linewidths=0)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#657387", linewidth=1)
        ax.set(title=label, xlabel="RUL physique (cycles)", ylabel="RUL prédite (cycles)",
               xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    fig.supxlabel("* Fenêtres disponibles, jusqu’à cinq.", fontsize=9)
    save_figure(fig, output, "rul_reelle_predite")

    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    residuals = predictions[list(RULES)].subtract(predictions["rul"], axis=0)
    bins = np.histogram_bin_edges(residuals.to_numpy().ravel(), bins="auto")
    for rule, label, color in zip(RULES, LABELS, COLORS):
        ax.hist(residuals[rule], bins=bins, histtype="step", linewidth=1.8, color=color, label=label)
    ax.axvline(0, linestyle="--", color="#657387", linewidth=1)
    ax.set(title="Erreurs hors pli", xlabel="RUL prédite − RUL physique (cycles)", ylabel="Moteurs")
    ax.legend(frameon=False, title="* Jusqu’à cinq fenêtres disponibles")
    save_figure(fig, output, "distribution_erreurs")


def horizon_figure(metrics, cap, near, output):
    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    segments = ("near_failure", "at_or_below_cap", "above_cap")
    x = np.arange(len(segments))
    counts = [metrics["last"][segment]["n"] for segment in segments]
    for shift, rule, label, color in zip((-0.18, 0.18), RULES, LABELS, COLORS):
        heights = [metrics[rule][segment]["rmse"] for segment in segments]
        ax.bar(x + shift, heights, width=0.32, color=color, label=label)
    labels = [f"RUL ≤ {near}", f"RUL ≤ {cap}", f"RUL > {cap}"]
    ax.set_xticks(x, [f"{label}\n{count} moteurs" for label, count in zip(labels, counts)])
    ax.set(title="Erreur selon l’horizon de RUL", ylabel="RMSE (cycles)")
    ax.legend(frameon=False)
    fig.supxlabel(f"Le groupe RUL ≤ {near} est inclus dans RUL ≤ {cap}. * Jusqu’à cinq fenêtres disponibles.",
                  fontsize=9)
    save_figure(fig, output, "erreurs_par_horizon")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/lot3-baseline"))
    parser.add_argument("--output", type=Path, default=Path("reports/lot3"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(args.run / "oof-predictions.csv")
    cfg = tomllib.loads((args.run / "baseline.toml").read_text(encoding="utf-8"))
    preparation = tomllib.loads((args.run / "preparation.toml").read_text(encoding="utf-8"))["preparation"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                        "axes.titleweight": "bold", "axes.titlecolor": "#172b41", "svg.fonttype": "none"})
    metric_tables(summary, args.output)
    learning_curves(args.run, summary["folds"], cfg["training"]["decay_after"], args.output)
    prediction_figures(predictions, args.output)
    horizon_figure(summary["oof_metrics"], preparation["cap"], cfg["protocol"]["near_failure_cycles"], args.output)


if __name__ == "__main__":
    main()
