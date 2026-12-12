"""Exploratory figures and tabulations based on the training partition."""

import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import SENSORS, add_training_targets


def describe(values: pd.Series) -> dict:
    return {
        "min": float(values.min()),
        "q25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "q75": float(values.quantile(0.75)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def save_figure(fig, output: Path, stem: str):
    fig.savefig(output / f"{stem}.svg")
    fig.savefig(output / f"{stem}.png", dpi=200)
    plt.close(fig)


def generate_eda(frame, cutoffs, cfg, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#24364a",
        "axes.titlecolor": "#172b41",
        "svg.fonttype": "none",
    })
    blue, teal, rust = "#24518b", "#137c80", "#ae563a"
    train = add_training_targets(frame, cfg.cap)
    lengths = train.groupby("engine").size()
    sensors = train[SENSORS]
    statistics = pd.DataFrame({
        "distinct": sensors.nunique(), "variance": sensors.var(ddof=0),
        "mean": sensors.mean(), "retained": sensors.columns.isin(cfg.features),
    })
    statistics.loc[statistics["distinct"].eq(1), "variance"] = 0.0
    statistics.to_csv(output / "sensor_statistics.csv", index_label="sensor")
    correlation = sensors.corr()
    constant = statistics.index[statistics["distinct"].eq(1)]
    correlation.loc[constant, :] = np.nan
    correlation.loc[:, constant] = np.nan
    correlation.to_csv(output / "sensor_correlation.csv", index_label="sensor")
    strong = [
        (first, second, float(correlation.loc[first, second]))
        for first, second in combinations(cfg.features, 2)
    ]
    strong.sort(key=lambda pair: -abs(pair[2]))
    summary = {
        "rows": len(train),
        "columns": len(frame.columns),
        "types": frame.dtypes.astype(str).to_dict(),
        "missing_values": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_engine_cycles": int(frame.duplicated(["engine", "cycle"]).sum()),
        "trajectory_cycles": describe(lengths),
        "rul_physical": describe(train["rul_physical"]),
        "rul_capped": describe(train["rul_capped"]),
        "rows_above_cap": int(train["rul_physical"].gt(cfg.cap).sum()),
        "constant_sensors": constant.tolist(),
        "binary_sensors": statistics.index[statistics["distinct"].eq(2)].tolist(),
        "strongest_selected_correlations": strong[:5],
        "validation_horizon": describe(cutoffs["rul_physical"]),
        "validation_horizon_by_fold": {
            str(fold): describe(rows["rul_physical"]) for fold, rows in cutoffs.groupby("fold")
        },
        "validation_above_cap": int(cutoffs["rul_physical"].gt(cfg.cap).sum()),
    }
    (output / "eda.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    axes[0].hist(lengths, bins=14, color=blue, edgecolor="white")
    axes[0].set(title="Durée des trajectoires", xlabel="Cycles jusqu’à la panne", ylabel="Moteurs")
    bins = np.arange(0, train["rul_physical"].max() + 21, 10)
    axes[1].hist(train["rul_physical"], bins=bins, histtype="step", color=blue, label="Physique", linewidth=1.6)
    axes[1].hist(train["rul_capped"], bins=bins, color=teal, alpha=0.35, label="Plafonnée")
    axes[1].set(title="Cibles d’apprentissage", xlabel="RUL (cycles)", ylabel="Observations")
    axes[1].legend(frameon=False)
    axes[2].hist(cutoffs["rul_physical"], bins=bins, color=rust, edgecolor="white")
    axes[2].axvline(cfg.cap, color="#37475c", linestyle="--", linewidth=1.2, label="Plafond")
    axes[2].set(title="Horizons de validation", xlabel="RUL à la coupure (cycles)", ylabel="Moteurs")
    axes[2].legend(frameon=False)
    save_figure(fig, output, "distributions")

    fig, ax = plt.subplots(figsize=(7.4, 6.3), layout="constrained")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e5e8ed")
    image = ax.imshow(correlation, vmin=-1, vmax=1, cmap=cmap)
    ax.set_xticks(range(len(SENSORS)), SENSORS, rotation=55, ha="right")
    ax.set_yticks(range(len(SENSORS)), SENSORS)
    ax.set_title("Corrélations de Pearson entre capteurs")
    ax.set_xlabel("Gris = variance nulle")
    fig.colorbar(image, ax=ax, shrink=0.8, label="Coefficient de Pearson")
    save_figure(fig, output, "correlations")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4), layout="constrained")
    for ax, sensor in zip(axes, ["s2", "s4", "s12"]):
        for engine, color in zip([1, 2, 3], [blue, teal, rust]):
            rows = train.loc[train["engine"].eq(engine)]
            ax.plot(rows["cycle"], rows[sensor], color=color, linewidth=0.9, label=f"Moteur {engine}")
        ax.set(title=f"Capteur {sensor}", xlabel="Cycle observé", ylabel="Mesure brute")
    axes[0].legend(frameon=False)
    save_figure(fig, output, "trajectoires")
    return summary
