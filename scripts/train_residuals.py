"""Train the learning model on top of the hybrid physics and compare both on a day it has not seen."""

from pathlib import Path

import pandas as pd

from pathprediction.cleaning.segments import load_tracks
from pathprediction.config import days, test_day, test_days
from pathprediction.evaluation.baseline import get_geod, summarize
from pathprediction.evaluation.cases import forecast_horizons, build_cases
from pathprediction.evaluation.trend import hybrid_params, evaluate_trend
from pathprediction.experiments import log_experiment
from pathprediction.models.residual import (
    kinematic_features, position_features, add_features, corrected_errors, fit_predict,
)

if not test_days:
    raise SystemExit(
        "Encara no: aquest script necessita els dies nous a data/ "
        "(train 2025_07_13..19, validacio 20-21, test 22). "
        "Mentrestant podeu correr evaluate_baseline.py, build_features.py, "
        "build_explorer.py i show_flight.py amb el dia que ja teniu."
    )

project_root = Path(__file__).resolve().parents[1]
tracks = load_tracks(project_root / "data", days)

cases = build_cases(tracks)
errors = evaluate_trend(cases, tracks, forecast_horizons, geod=get_geod(), params=hybrid_params)
data = add_features(errors, tracks)
data["day"] = data["t0"].dt.strftime("%Y_%m_%d")

train_days = [day for day in days if day != test_day]
test = data[data["day"] == test_day]
n_train = data.loc[data["day"] != test_day, "icao"].nunique()
n_test = test["icao"].nunique()
print("Train days:", train_days, "| test day:", test_day)
print("Aircraft: train", n_train, "| test", n_test)


def run(train_day_list, features, horizons):
    """Train on the given days; return the errors left on the test day."""
    train = data[data["day"].isin(train_day_list)]
    results = []
    for horizon in horizons:
        test_h = test[test["horizon_min"] == horizon]
        predicted = fit_predict(train[train["horizon_min"] == horizon], test_h, features)
        results.append(corrected_errors(test_h, predicted))
    return pd.concat(results)


features_a = kinematic_features
features_b = kinematic_features + position_features
columns = ["dist_median_nm", "dist_p90_nm", "dist_rmse_nm", "vert_mae_ft"]

summaries = {
    "physics_hybrid": summarize(test),
    "ml_kinematics": summarize(run(train_days, features_a, forecast_horizons)),
    "ml_position": summarize(run(train_days, features_b, forecast_horizons)),
}
print(f"\n=== Hybrid physics vs learning model, on the test day {test_day} ===")
print(pd.concat({name: s[columns] for name, s in summaries.items()}, axis=1).to_string())
for name, summary in summaries.items():
    log_experiment(name, summary, [f"tracks_{day}.parquet" for day in days], n_train, n_test, notes=f"test day {test_day}")
print("\nResults added to results/experiments.csv")

print("\n=== Learning curve (model with position): error vs number of training days ===")
for n_days in range(1, len(train_days) + 1):
    result = summarize(run(train_days[:n_days], features_b, (5, 10, 20)))
    print(f"\n{n_days} training day(s)")
    print(result[["dist_median_nm", "dist_p90_nm"]].to_string())

horizons = (5, 10, 20)
physics_phase = summarize(test[test["horizon_min"].isin(horizons)], by=("phase", "horizon_min"))
ml_phase = summarize(run(train_days, features_b, horizons), by=("phase", "horizon_min"))
print("\n=== By flight phase: hybrid physics vs ML + position ===")
print(pd.concat({
    "physics (hybrid)": physics_phase[["cases", "dist_median_nm", "dist_p90_nm", "vert_mae_ft"]],
    "ML + position": ml_phase[["dist_median_nm", "dist_p90_nm", "vert_mae_ft"]],
}, axis=1).to_string())
