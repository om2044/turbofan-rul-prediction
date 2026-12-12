"""Generate article-ready figures and tables from immutable FD001 run artifacts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .eda import save_figure
from .lot4 import read_json


PRIMARY = [("baseline", "last"), ("grid-05", "last"), ("random-06", "last")]
RULES = PRIMARY + [("baseline", "mean5")]
LABELS = ["Baseline", "Grid 05", "Random 06", "Baseline · moy. historique"]
COLORS = ["#24518b", "#137c80", "#ae563a", "#775c91"]


def ordered(frame, horizon="all"):
    lookup = frame.loc[frame["horizon"].eq(horizon)].set_index(["model", "rule"])
    return lookup.loc[RULES].reset_index()


def diagram_row(ax, labels, title, color):
    ax.set(xlim=(0, 1), ylim=(0, 1), title=title)
    ax.set_axis_off()
    n = len(labels)
    width = 0.86 / n
    for i, label in enumerate(labels):
        x = (i + 0.5) / n
        box = FancyBboxPatch((x - width / 2, 0.25), width, 0.48, boxstyle="round,pad=0.006,rounding_size=0.025",
                             edgecolor=color, facecolor="#f3f6f9", linewidth=1.2)
        ax.add_patch(box)
        ax.text(x, 0.49, label, ha="center", va="center", color="#172b41", fontsize=9.5)
        if i:
            ax.annotate("", xy=(x - width / 2 - 0.005, 0.49),
                        xytext=(x - 1 / n + width / 2 + 0.005, 0.49),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2})


def diagrams(plan, output):
    fig, axes = plt.subplots(2, 1, figsize=(12, 3.5), layout="constrained")
    params = plan["preprocessing"]["parameters"]
    diagram_row(axes[0], [
        f"Fenêtre d’entrée\n{params['window']} × {len(params['sensors'])}", "LSTM 128\nSéquence",
        "LSTM 64\nSéquence", "LSTM 32\nDernier état", "Dense 96\nReLU",
        "Dense 128\nReLU", "Dense 1\nSortie linéaire",
    ], "Architecture LSTM de référence", COLORS[0])
    diagram_row(axes[1], [
        "Trajectoires FD001\n100 moteurs train", "3 plis par moteur\nScaler par pli",
        "Validation et sélection\nCoupures figées", "3 modèles × 3 graines\nScaler sur le train complet",
        "Prédictions terminales\n100 moteurs test", "Jointure RUL officielle\nMétriques et bootstrap",
    ], "Protocole de validation et d’évaluation finale", COLORS[1])
    save_figure(fig, output, "architecture_pipeline")


def learning_curves(run, ledger, output):
    fig, ax = plt.subplots(figsize=(8.6, 4), layout="constrained")
    for (model, _), name, color in zip(PRIMARY, LABELS, COLORS):
        histories = [pd.read_csv(run / row["history"]) for row in ledger["runs"] if row["model"] == model]
        losses = np.stack([table["train_mse"] for table in histories])
        epochs = histories[0]["epoch"]
        for values in losses:
            ax.plot(epochs, values, color=color, linewidth=0.8, alpha=0.28)
        ax.plot(epochs, losses.mean(axis=0), color=color, linewidth=2, marker="o", markersize=3, label=name)
    ax.axvline(5.5, color="#5e6c7b", linestyle="--", linewidth=1)
    ax.set(title="Apprentissage final · perte sur les cibles plafonnées", xlabel="Époque", ylabel="MSE (cycles²)",
           xticks=range(1, 11), yscale="log")
    ax.legend(frameon=False)
    fig.supxlabel("Traits fins : graines individuelles. Pointillé : baisse du taux d’apprentissage.", fontsize=9)
    save_figure(fig, output, "courbes_apprentissage")


def metrics_cost(summary, details, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 6.8), layout="constrained")
    all_metrics = details.loc[details["horizon"].eq("all")]
    rows = ordered(summary)
    for axis, metric, label, scale in zip(axes.ravel(), ("rmse", "mae", "train_seconds", "inference_seconds"),
                                          ("RMSE (cycles)", "MAE (cycles)", "Apprentissage par graine (s)",
                                           "Inférence sur 100 moteurs (ms)"), (1, 1, 1, 1000)):
        for i, (key, color) in enumerate(zip(RULES, COLORS)):
            if metric == "train_seconds" and key == ("baseline", "mean5"):
                continue
            model, rule = key
            values = all_metrics.loc[all_metrics["model"].eq(model) & all_metrics["rule"].eq(rule), metric]
            axis.scatter(np.asarray(values) * scale, i + np.array([-0.13, 0, 0.13]), s=28, color=color, alpha=0.48)
            axis.plot(rows.loc[i, f"{metric}_mean"] * scale, i, marker="D", markersize=7, color=color)
        axis.set(xlabel=label, yticks=range(len(LABELS)), yticklabels=LABELS, ylim=(3.5, -0.5))
        axis.grid(axis="x", alpha=0.18)
    fig.suptitle("Test officiel FD001 · scores et coût des configurations figées", weight="bold", fontsize=14)
    fig.supxlabel("Cercles : graines individuelles. Losanges : moyennes. La moyenne historique partage les poids baseline.",
                  fontsize=9)
    save_figure(fig, output, "scores_graines_cout")


def predictions_figure(means, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), layout="constrained")
    limits = means[["rul", "prediction"]].to_numpy()
    lo, hi = min(0, limits.min() - 3), limits.max() + 3
    primary = means.loc[means["rule"].eq("last")]
    bins = np.histogram_bin_edges(primary["error"], bins=18)
    for (model, rule), label, color in zip(PRIMARY, LABELS, COLORS):
        rows = primary.loc[primary["model"].eq(model) & primary["rule"].eq(rule)]
        axes[0].scatter(rows["rul"], rows["prediction"], color=color, s=15, alpha=.58, linewidths=0)
        axes[1].hist(rows["error"], bins=bins, histtype="step", linewidth=1.8, color=color, label=label)
    axes[0].plot([lo, hi], [lo, hi], color="#69778b", linestyle="--", linewidth=1)
    axes[0].set(title="RUL réelle et prédite", xlabel="RUL officielle (cycles)", ylabel="RUL prédite (cycles)",
                xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    axes[1].axvline(0, color="#69778b", linestyle="--", linewidth=1)
    axes[1].set(title="Distribution des erreurs", xlabel="RUL prédite moins RUL officielle (cycles)", ylabel="Moteurs")
    axes[1].legend(frameon=False)
    fig.supxlabel("Dernière fenêtre. Chaque point ou erreur utilise la moyenne des prédictions des trois graines.",
                  fontsize=9)
    save_figure(fig, output, "observations_et_erreurs")


def horizons(summary, plan, output):
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    index = np.arange(3)
    segments = ["near_failure", "mid_horizon", "above_cap"]
    metrics = [ordered(summary, segment) for segment in segments]
    width = 0.19
    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        ax.bar(index + (i - 1.5) * width, [rows.loc[i, "rmse_mean"] for rows in metrics], width=width,
               color=color, yerr=[rows.loc[i, "rmse_std"] for rows in metrics], capsize=2, label=label)
    near, cap = plan["preprocessing"]["near_failure_cycles"], plan["preprocessing"]["parameters"]["cap"]
    labels = [f"≤ {near}", f"{near + 1}–{cap}", f"> {cap}"]
    ax.set(title="Erreur de test selon l’horizon", xlabel="RUL physique (cycles)", ylabel="RMSE (cycles)",
           xticks=index, xticklabels=[f"{label}\n{rows.loc[0, 'engines']} moteurs" for label, rows in zip(labels, metrics)])
    ax.legend(frameon=False, ncol=2)
    fig.supxlabel("Moyenne et écart-type de la RMSE entre les trois graines.", fontsize=9)
    save_figure(fig, output, "erreurs_par_horizon")


def bootstrap_figure(run, output):
    statistics = read_json(run / "bootstrap.json")
    samples = pd.read_csv(run / "bootstrap_draws.csv").iloc[:, 0]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), layout="constrained")
    ax.axvspan(statistics["percentile_ci95_low"], statistics["percentile_ci95_high"],
               color="#c8d8e7", alpha=0.7, label="Intervalle percentile à 95 %")
    ax.hist(samples, bins=48, histtype="stepfilled", alpha=0.65, color=COLORS[0])
    ax.axvline(statistics["observed_delta"], color="#142b43", linewidth=2, label="Écart observé")
    ax.axvline(0, color="#ae563a", linestyle="--", linewidth=1.5, label="Écart nul")
    ax.set(title="Bootstrap apparié sur les moteurs du test", xlabel="RMSE moyenne · Grid 05 moins baseline (cycles)",
           ylabel="Rééchantillonnages")
    ax.legend(frameon=False, fontsize=9)
    save_figure(fig, output, "bootstrap_apparie")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/lot5a"))
    parser.add_argument("--output", type=Path, default=Path("reports/lot5a"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = read_json(Path("configs/lot5-finalists.json"))
    ledger = read_json(args.run / "training.json")
    summary = pd.read_csv(args.run / "summary.csv")
    details = pd.read_csv(args.run / "metrics_by_seed.csv")
    predictions = pd.read_csv(args.run / "official_predictions.csv")
    means = predictions.assign(abs_error=lambda data: data["error"].abs()).groupby(
        ["model", "rule", "engine", "rul", "cutoff"], as_index=False,
    ).agg(prediction=("prediction", "mean"), error=("error", "mean"), mean_abs_error=("abs_error", "mean"))
    worst = means.sort_values("mean_abs_error", ascending=False).groupby(["model", "rule"], sort=False).head(5)
    worst.to_csv(args.output / "moteurs_extremes.csv", index=False)
    ordered(summary).to_csv(args.output / "comparaison.csv", index=False)
    summary.loc[summary["horizon"].ne("all")].to_csv(args.output / "horizons.csv", index=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlecolor": "#172b41", "svg.fonttype": "none"})
    diagrams(plan, args.output)
    learning_curves(args.run, ledger, args.output)
    metrics_cost(summary, details, args.output)
    predictions_figure(means, args.output)
    horizons(summary, plan, args.output)
    bootstrap_figure(args.run, args.output)


if __name__ == "__main__":
    main()
