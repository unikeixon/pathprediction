"""Does knowing origin/destination improve the prediction? Base ML vs base + OD.

Usage: python scripts/compare_origin_destination.py

Needs the build_features.py cache, the build_callsigns.py caches and
data/routes.csv from fetch_routes.py. Trains on 2025-07-13..19, reports
validation (20-21) and the held-out test day (22), overall and on the subset
of cases whose callsign has a known route. Saves the OD model for the
explorer and a chart to output/origin_destination.png.
"""

from pathlib import Path
import gc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pathprediction.config import days, test_days, train_days, validation_days
from pathprediction.evaluation.baseline import summarize
from pathprediction.evaluation.cases import forecast_horizons
from pathprediction.experiments import log_experiment
from pathprediction.models.origin_destination import (
    add_origin_destination, origin_destination_features,
)
from pathprediction.models.residual import (
    corrected_errors, kinematic_features, position_features,
    predict_corrections, save_models, train_models,
)

project_root = Path(__file__).resolve().parents[1]
data_directory = project_root / "data"

missing = [
    name for day in days
    for name in (f"features_{day}.parquet", f"callsigns_{day}.parquet")
    if not (data_directory / name).exists()
]
if missing or not (data_directory / "routes.csv").exists():
    raise SystemExit(
        "Falta: " + ", ".join(missing + ([] if (data_directory / "routes.csv").exists() else ["routes.csv"]))
        + "\nExecuteu primer build_features.py, build_callsigns.py i fetch_routes.py."
    )

base_features = kinematic_features + position_features
columns_needed = [
    "segment_id", "day", "icao", "t0", "lat", "lon", "track_deg",
    "horizon_min", "phase", "along_nm", "cross_nm", "dist_nm", "vert_ft",
] + base_features
columns_needed = list(dict.fromkeys(columns_needed))
routes = pd.read_csv(data_directory / "routes.csv")

# One day at a time: all ten days of features plus callsign observations at
# once does not fit in memory. Only the columns training needs are kept.
pieces = []
for day in days:
    cache_path = data_directory / f"od_features_{day}.parquet"
    if cache_path.exists():
        day_data = pd.read_parquet(cache_path)
        pieces.append(day_data)
        continue
    day_data = pd.read_parquet(
        data_directory / f"features_{day}.parquet", columns=columns_needed
    )
    tracks = pd.read_parquet(data_directory / f"tracks_{day}.parquet", columns=["segment_id", "time"])
    segment_start = tracks.groupby("segment_id")["time"].min().rename("segment_start").reset_index()
    segment_start["segment_id"] += days.index(day) * 1_000_000
    day_data = day_data.merge(segment_start, on="segment_id", how="left")
    observations = pd.read_parquet(data_directory / f"callsigns_{day}.parquet")
    day_data = add_origin_destination(day_data, observations, routes)
    keep = (
        ["day", "horizon_min", "phase", "along_nm", "cross_nm", "dist_nm", "vert_ft", "has_route"]
        + base_features + origin_destination_features
    )
    day_data = day_data[list(dict.fromkeys(keep))]
    for column in day_data.select_dtypes("float64").columns:
        day_data[column] = day_data[column].astype("float32")
    day_data.to_parquet(cache_path, index=False)
    pieces.append(day_data)
train = pd.concat([piece for day, piece in zip(days, pieces) if day in train_days], ignore_index=True)
validation = pd.concat([piece for day, piece in zip(days, pieces) if day in validation_days], ignore_index=True)
test = pd.concat([piece for day, piece in zip(days, pieces) if day == test_days[0]], ignore_index=True)
del pieces
gc.collect()
known_route_share = 100 * test["has_route"].mean()
print(f"Known route: {known_route_share:.0f}% of test cases", flush=True)

columns = ["dist_median_nm", "dist_p90_nm", "dist_rmse_nm", "vert_mae_ft"]
summaries = {
    split_name: {"physics_hybrid": summarize(split_data)}
    for split_name, split_data in (("validation", validation), ("test", test))
}
summaries_known = {
    split_name: {"physics_hybrid": summarize(split_data[split_data["has_route"] == 1])}
    for split_name, split_data in (("validation", validation), ("test", test))
}

for name, features in (
    ("ml_base", base_features),
    ("ml_origin_destination", base_features + origin_destination_features),
):
    print(f"Training {name}...", flush=True)
    models = train_models(train, features, forecast_horizons)
    if name == "ml_origin_destination":
        model_path = (
            data_directory / "models"
            / f"residual_hybrid_od_train_{train_days[0]}_{train_days[-1]}.joblib"
        )
        model_path.parent.mkdir(exist_ok=True)
        save_models(models, features, model_path)
    for split_name, split_data in (("validation", validation), ("test", test)):
        corrected_pieces = []
        for horizon in forecast_horizons:
            eval_h = split_data[split_data["horizon_min"] == horizon]
            predicted = predict_corrections(models, eval_h, features, horizon)
            corrected = corrected_errors(eval_h, predicted)
            corrected["has_route"] = eval_h["has_route"].to_numpy()
            corrected_pieces.append(corrected)
        corrected = pd.concat(corrected_pieces, ignore_index=True)
        summaries[split_name][name] = summarize(corrected)
        summaries_known[split_name][name] = summarize(corrected[corrected["has_route"] == 1])
        del corrected, corrected_pieces
    del models
    gc.collect()

for subset, split_summaries in (("all", summaries), ("known_route", summaries_known)):
    for split_name, model_summaries in split_summaries.items():
        for model_name, summary in model_summaries.items():
            log_experiment(
                model_name, summary, [f"features_{day}.parquet" for day in days],
                None, None, split=split_name, subset=subset,
                notes=f"origin/destination ablation, train {train_days[0]}..{train_days[-1]}, "
                      f"validation {validation_days}, test {test_days[0]}, "
                      f"known route {known_route_share:.0f}% of test cases",
            )
print("Results: results/experiments.xlsx")

test_summaries = summaries["test"]
labels = {
    "physics_hybrid": "Physics only",
    "ml_base": "Base learning (routes/history)",
    "ml_origin_destination": "Base + origin/destination",
}
figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
for axis, column, title in zip(
    axes, ("dist_median_nm", "dist_p90_nm"),
    ("Typical error (median)", "Bad cases (90th percentile)"),
):
    for name, summary in test_summaries.items():
        axis.plot(summary.index, summary[column], marker="o", linewidth=2, label=labels[name])
        for horizon in (10, 20):
            axis.annotate(
                f"{summary.loc[horizon, column]:.2f}", (horizon, summary.loc[horizon, column]),
                textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9,
            )
    axis.set_title(title)
    axis.set_xlabel("Prediction horizon (minutes)")
    axis.set_ylabel("Horizontal error (NM), lower is better")
    axis.set_xticks(list(forecast_horizons))
    axis.grid(alpha=0.3)
axes[0].legend()
figure.suptitle(f"Origin/destination ablation, test day {test_days[0]} (never seen in training)")
figure.tight_layout()
chart_path = output_directory / "origin_destination.png"
figure.savefig(chart_path, dpi=150)
print("Chart:", chart_path)
