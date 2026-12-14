"""Train the learning model on top of the hybrid physics.

Uses the per-day cache written by build_features.py, so the slow physics
simulation is not repeated here. The split comes from config.py: train on
2025_07_13..19, compare feature sets on validation days 20-21, and report
the held-out test day 22. The learning curve is measured on validation, so
the test day is only used for the headline table and the phase breakdown.

Run build_features.py first; this script stops with a clear message if any
features_<day>.parquet is missing instead of recomputing everything.

The learning curve refits the model once per training-day count, so it is
opt-in:  python scripts/train_residuals.py --learning-curve
Without the flag you get the validation and test tables and the phase
breakdown, which is the part worth seeing first.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pathprediction.config import days, test_days, train_days, validation_days
from pathprediction.evaluation.baseline import summarize
from pathprediction.evaluation.cases import forecast_horizons
from pathprediction.experiments import log_experiment
from pathprediction.models.residual import (
    corrected_errors,
    fit_predict,
    kinematic_features,
    position_features,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--learning-curve", action="store_true",
                    help="also refit with 1..7 training days (slow)")
args = parser.parse_args()

if not train_days or not validation_days or not test_days:
    raise SystemExit(
        "Encara no: aquest script necessita els dies nous a data/ "
        "(train 2025_07_13..19, validacio 20-21, test 22)."
    )

project_root = Path(__file__).resolve().parents[1]
data_directory = project_root / "data"

missing = [day for day in days if not (data_directory / f"features_{day}.parquet").exists()]
if missing:
    raise SystemExit(
        "Falten les features de: " + ", ".join(missing) + "\n"
        "Executeu primer:  python scripts/build_features.py\n"
        "Aquest script fa servir aquella cache i no recalcula la fisica."
    )

features_a = kinematic_features
features_b = kinematic_features + position_features
columns_needed = [
    "day", "icao", "horizon_min", "phase",
    "along_nm", "cross_nm", "dist_nm", "vert_ft",
] + features_b

data = pd.concat(
    [pd.read_parquet(data_directory / f"features_{day}.parquet", columns=columns_needed)
     for day in days],
    ignore_index=True,
)

test_day = test_days[0]
train = data[data["day"].isin(train_days)]
validation = data[data["day"].isin(validation_days)]
test = data[data["day"] == test_day]
print("Train days:", train_days, "| validation:", validation_days, "| test day:", test_day)
print("Rows: train", len(train), "| validation", len(validation), "| test", len(test))
print("Aircraft: train", train["icao"].nunique(),
      "| validation", validation["icao"].nunique(),
      "| test", test["icao"].nunique())


def run(train_day_list, features, horizons, eval_data):
    """Train on the given days; return the errors left on eval_data."""
    train_rows = data[data["day"].isin(train_day_list)]
    results = []
    for horizon in horizons:
        eval_h = eval_data[eval_data["horizon_min"] == horizon]
        predicted = fit_predict(train_rows[train_rows["horizon_min"] == horizon], eval_h, features)
        results.append(corrected_errors(eval_h, predicted))
    return pd.concat(results)


def run_validation_and_test(features):
    """Fit once on the train days and score validation and test together.

    Predicting the two evaluation sets in one pass avoids training every
    model twice just to print both tables.
    """
    combined = pd.concat(
        [validation.assign(split="validation"), test.assign(split="test")],
        ignore_index=False,
    )
    corrected = run(train_days, features, forecast_horizons, combined)
    corrected["split"] = combined.loc[corrected.index, "split"].to_numpy()
    return (
        corrected[corrected["split"] == "validation"].drop(columns="split"),
        corrected[corrected["split"] == "test"].drop(columns="split"),
    )


columns = ["dist_median_nm", "dist_p90_nm", "dist_rmse_nm", "vert_mae_ft"]

validation_a, test_a = run_validation_and_test(features_a)
validation_b, test_b = run_validation_and_test(features_b)

validation_summaries = {
    "physics_hybrid": summarize(validation),
    "ml_kinematics": summarize(validation_a),
    "ml_position": summarize(validation_b),
}
print(f"\n=== Validation days {validation_days}: hybrid physics vs learning model ===")
print(pd.concat({name: s[columns] for name, s in validation_summaries.items()}, axis=1).to_string())

summaries = {
    "physics_hybrid": summarize(test),
    "ml_kinematics": summarize(test_a),
    "ml_position": summarize(test_b),
}
print(f"\n=== Hybrid physics vs learning model, on the test day {test_day} ===")
print(pd.concat({name: s[columns] for name, s in summaries.items()}, axis=1).to_string())
for name, summary in summaries.items():
    log_experiment(
        name, summary, [f"features_{day}.parquet" for day in days],
        train["icao"].nunique(), test["icao"].nunique(),
        notes=f"train {train_days[0]}..{train_days[-1]}, validation {validation_days}, test {test_day}",
    )
print("\nResults added to results/experiments.csv")

if args.learning_curve:
    print("\n=== Learning curve (model with position, validation days): error vs training days ===")
    for n_days in range(1, len(train_days) + 1):
        result = summarize(run(train_days[:n_days], features_b, (5, 10, 20), validation))
        print(f"\n{n_days} training day(s)")
        print(result[["dist_median_nm", "dist_p90_nm"]].to_string())
else:
    print("\nLearning curve skipped (slow refits). Add --learning-curve to run it.")

horizons = (5, 10, 20)
physics_phase = summarize(test[test["horizon_min"].isin(horizons)], by=("phase", "horizon_min"))
ml_phase = summarize(test_b[test_b["horizon_min"].isin(horizons)], by=("phase", "horizon_min"))
print("\n=== By flight phase: hybrid physics vs ML + position (test day) ===")
print(pd.concat({
    "physics (hybrid)": physics_phase[["cases", "dist_median_nm", "dist_p90_nm", "vert_mae_ft"]],
    "ML + position": ml_phase[["dist_median_nm", "dist_p90_nm", "vert_mae_ft"]],
}, axis=1).to_string())

# --- Visual summary: how much more precise is the ML than the physics? ---
labels = {
    "physics_hybrid": "Physics only (hybrid)",
    "ml_kinematics": "Physics + ML (kinematics)",
    "ml_position": "Physics + ML (kinematics + position)",
}
figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
for axis, column, title in zip(
    axes,
    ("dist_median_nm", "dist_p90_nm"),
    ("Typical error (median)", "Bad cases (90th percentile)"),
):
    for name, summary in summaries.items():
        axis.plot(
            summary.index, summary[column], marker="o", linewidth=2,
            label=labels[name],
        )
        for horizon in (10, 20):
            if horizon in summary.index:
                axis.annotate(
                    f"{summary.loc[horizon, column]:.2f}",
                    (horizon, summary.loc[horizon, column]),
                    textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=9,
                )
    axis.set_title(title)
    axis.set_xlabel("Prediction horizon (minutes)")
    axis.set_ylabel("Horizontal error (NM), lower is better")
    axis.set_xticks(list(forecast_horizons))
    axis.grid(alpha=0.3)
axes[0].legend()
figure.suptitle(f"Prediction precision on the test day {test_day} (never seen in training)")
figure.tight_layout()
output_directory = project_root / "output"
output_directory.mkdir(exist_ok=True)
chart_path = output_directory / "precision.png"
figure.savefig(chart_path, dpi=150)
print("\nSaved visual summary:", chart_path)
