"""Where does the model beat the physics and where does it fail? Uses the test day."""

from pathlib import Path

import numpy as np
import pandas as pd

from pathprediction.cleaning.segments import load_tracks
from pathprediction.config import days, test_day, test_days
from pathprediction.evaluation.baseline import get_geod, meters_per_nm
from pathprediction.evaluation.cases import forecast_horizons, build_cases
from pathprediction.evaluation.trend import hybrid_params, evaluate_trend
from pathprediction.ingestion.airports import load_zone_airports
from pathprediction.models.residual import (
    kinematic_features, position_features, add_features, corrected_errors, fit_predict,
)

if not test_days:
    raise SystemExit("Encara no: calen els dies nous a data/ (test 2025_07_22).")

project_root = Path(__file__).resolve().parents[1]
tracks = load_tracks(project_root / "data", days)

cases = build_cases(tracks)
errors = evaluate_trend(cases, tracks, forecast_horizons, geod=get_geod(), params=hybrid_params)
data = add_features(errors, tracks)
day = data["t0"].dt.strftime("%Y_%m_%d")
train, test = data[day != test_day], data[day == test_day]

features = kinematic_features + position_features
pieces = []
for horizon in forecast_horizons:
    test_h = test[test["horizon_min"] == horizon]
    predicted = fit_predict(train[train["horizon_min"] == horizon], test_h, features)
    left = corrected_errors(test_h, predicted)
    piece = test_h[["segment_id", "icao", "t0", "horizon_min", "phase", "lat", "lon", "dist_nm"]]
    pieces.append(piece.rename(columns={"dist_nm": "physics_nm"}).assign(model_nm=left["dist_nm"]))
result = pd.concat(pieces, ignore_index=True)
result["delta_nm"] = result["model_nm"] - result["physics_nm"]
result["worse"] = result["delta_nm"] > 0

# Nearest airport (haversine) and distance to it
airports, _ = load_zone_airports()
lat1, lon1 = np.radians(result[["lat", "lon"]].to_numpy().T[:, :, None])
lat2, lon2 = np.radians(airports[["latitude_deg", "longitude_deg"]].to_numpy().T[:, None, :])
a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
distance_nm = 2 * 6371000 * np.arcsin(np.sqrt(a)) / meters_per_nm
result["airport"] = airports["ident"].to_numpy()[distance_nm.argmin(axis=1)]
result["airport_nm"] = distance_nm.min(axis=1)
result["airport_band"] = pd.cut(result["airport_nm"], [0, 30, 60, 120, np.inf], labels=["<30", "30-60", "60-120", ">120"])

print(f"Test day: {test_day} | cases: {len(result)}")

print("\n=== By horizon ===")
print(result.groupby("horizon_min").agg(
    cases=("worse", "size"), share_worse=("worse", "mean"),
    physics_median=("physics_nm", "median"), model_median=("model_nm", "median"),
    physics_p90=("physics_nm", lambda x: x.quantile(0.9)), model_p90=("model_nm", lambda x: x.quantile(0.9)),
).round(2).to_string())

long_range = result[result["horizon_min"].isin((10, 20))]


def table(by):
    return long_range.groupby(by, observed=True).agg(
        cases=("worse", "size"), share_worse=("worse", "mean"),
        physics_median=("physics_nm", "median"), model_median=("model_nm", "median"),
    ).round(2)


print("\n=== By flight phase (10 and 20 min) ===")
print(table("phase").to_string())
print("\n=== By distance to the nearest airport (10 and 20 min) ===")
print(table("airport_band").to_string())
print("\n=== By nearest airport (10 and 20 min, 10 most frequent) ===")
print(table("airport").sort_values("cases", ascending=False).head(10).to_string())

worst = result.sort_values("delta_nm", ascending=False).head(20)
output_path = project_root / "results" / "worst_cases.csv"
output_path.parent.mkdir(exist_ok=True)
worst.to_csv(output_path, index=False)
print("\nSaved the 20 worst cases:", output_path)
