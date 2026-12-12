"""Select only aggregate archived results for the static client. Run from any directory."""
import csv
import json
from pathlib import Path

app = Path(__file__).resolve().parents[1]
root = app.parent
models = ("baseline", "grid-05", "random-06")

def rows(path):
    with (root / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def select(row, fields):
    return {key: float(row[key]) for key in fields.split()}

official = rows("runs/lot5a/summary.csv")
seeds = rows("runs/lot5a/metrics_by_seed.csv")
cv = rows("reports/lot4/validation_metrics.csv")
trials = rows("reports/lot4/trial_costs.csv")
bootstrap = json.loads((root / "runs/lot5a/bootstrap.json").read_text())
result = {
    "official": [dict(model=r["model"], **select(r, "rmse_mean rmse_std mae_mean r2_mean train_seconds_mean")) for r in official if r["rule"] == "last" and r["horizon"] == "all"],
    "horizons": [dict(model=r["model"], horizon=r["horizon"], **select(r, "engines rmse_mean")) for r in official if r["rule"] == "last" and r["horizon"] in ("near_failure", "mid_horizon", "above_cap")],
    "seeds": [dict(model=r["model"], **select(r, "seed rmse mae r2 train_seconds")) for r in seeds if r["rule"] == "last" and r["horizon"] == "all"],
    "cv": [dict(model=r["trial"], fold=r["fold"], **select(r, "n rmse mae r2")) for r in cv if r["trial"] in models and r["rule"] == "last" and r["horizon"] == "all"],
    "trials": [dict(model=r["trial"], **select(r, "learning_rate batch_size rmse mae r2 training_seconds")) for r in trials if r["method"] in ("grid", "random")],
    "learning": [dict(model=model, seed=seed, **select(r, "epoch train_mse")) for model in models for seed in (34, 83, 137) for r in rows(f"runs/lot5a/{model}-seed-{seed}-history.csv")],
    "interval": {k: bootstrap[k] for k in ("draws", "observed_delta", "percentile_ci95_low", "percentile_ci95_high")}
}
assert [len(result[k]) for k in ("seeds", "cv", "trials", "learning")] == [9, 12, 12, 90]
(app / "src/benchmarks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
