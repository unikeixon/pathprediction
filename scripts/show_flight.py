"""Draw how physics and model predict one test flight, minute by minute."""

import json
from pathlib import Path

import pandas as pd

from pathprediction.cleaning.segments import drop_no_speed
from pathprediction.evaluation.baseline import get_geod
from pathprediction.evaluation.cases import forecast_horizons, build_cases
from pathprediction.evaluation.trend import hybrid_params, evaluate_trend
from pathprediction.ingestion.airports import load_zone_airports
from pathprediction.models.residual import (
    kinematic_features, position_features, add_features, load_models, save_models, train_models,
)
from pathprediction.models.split import split_aircraft
from pathprediction.plots import animate_flight, build_flight_predictions

# None picks a flight automatically
segment_to_show = None
day = "2025_07_15"  # change this one line to show another day

project_root = Path(__file__).resolve().parents[1]
tracks = drop_no_speed(pd.read_parquet(project_root / "data" / f"tracks_{day}.parquet"))

geod = get_geod()
cases = build_cases(tracks)
errors = evaluate_trend(cases, tracks, forecast_horizons, geod=geod, params=hybrid_params)
data = add_features(errors, tracks)

train_icaos, test_icaos = split_aircraft(data["icao"].unique())

model_path = project_root / "data" / "models" / f"residual_hybrid_{day}.joblib"
if model_path.exists():
    models, features = load_models(model_path)
    print("Loaded models from", model_path)
else:
    features = kinematic_features + position_features
    print("Training models...")
    models = train_models(data[data["icao"].isin(set(train_icaos))], features, forecast_horizons)
    model_path.parent.mkdir(exist_ok=True)
    save_models(models, features, model_path)
    print("Saved models to", model_path)

# Test flights with at least 20 prediction moments that have a full 20 min future
test_rows = data[data["icao"].isin(test_icaos)]
at_longest = test_rows[test_rows["horizon_min"] == max(forecast_horizons)]
counts = at_longest.groupby("segment_id").size()
candidates = counts[counts >= 20].index
altitude_range = (
    test_rows[test_rows["segment_id"].isin(candidates)]
    .groupby("segment_id")["alt_baro_ft"]
    .agg(lambda a: a.max() - a.min())
)
summary = pd.DataFrame({
    "icao": test_rows.groupby("segment_id")["icao"].first().reindex(altitude_range.index),
    "moments": counts.reindex(altitude_range.index),
    "altitude_range_ft": altitude_range.round(0),
}).sort_values("altitude_range_ft", ascending=False)
print("\nCandidate flights:")
print(summary.head(8).to_string())

segment_id = segment_to_show if segment_to_show is not None else summary.index[0]
icao = summary.loc[segment_id, "icao"] if segment_id in summary.index else "?"
print("\nShowing segment", segment_id, "| aircraft", icao)

flight_rows = data[data["segment_id"] == segment_id]
flight = tracks[tracks["segment_id"] == segment_id][["time", "lat", "lon", "alt_baro_ft"]]
airports, _ = load_zone_airports()
preds = build_flight_predictions(flight_rows, models, features, forecast_horizons, geod, hybrid_params)

output_dir = project_root / "output"
output_dir.mkdir(exist_ok=True)
gif_path = output_dir / f"flight_{segment_id}.gif"
png_path = output_dir / f"flight_{segment_id}.png"
coastline = json.loads((project_root / "data" / "coastline.json").read_text())
animate_flight(flight, preds, airports, gif_path, png_path, title=f"Aircraft {icao}", coastline=coastline)
print("Saved:", gif_path)
print("Saved:", png_path)
