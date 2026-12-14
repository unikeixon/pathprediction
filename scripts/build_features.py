"""Cache physics errors + model features, one parquet per day.

Usage: python scripts/build_features.py            (every day in data/)
       python scripts/build_features.py 2025_07_15 (just that day)

This is the slow part of train_residuals.py (simulate every case, then add
the history features). Caching it per day means training experiments later
only pay for the model fitting, and a new day never forces recomputing the
old ones. Days whose cache already exists are skipped; delete the file to
force a rebuild after changing the physics or the features.
"""

import sys
from pathlib import Path

import pandas as pd

from pathprediction.cleaning.segments import drop_no_speed
from pathprediction.config import days
from pathprediction.evaluation.baseline import get_geod
from pathprediction.evaluation.cases import build_cases, forecast_horizons
from pathprediction.evaluation.trend import evaluate_trend, hybrid_params
from pathprediction.models.residual import add_features

project_root = Path(__file__).resolve().parents[1]
data_directory = project_root / "data"

selected_days = sys.argv[1:] or days
if not selected_days:
    raise SystemExit("No tracks_<day>.parquet in data/ yet.")

geod = get_geod()
for day in selected_days:
    output_path = data_directory / f"features_{day}.parquet"
    if output_path.exists():
        print(day, "cache exists, skipping:", output_path.name)
        continue
    tracks = drop_no_speed(pd.read_parquet(data_directory / f"tracks_{day}.parquet"))
    # Keep segment ids unique across days, same convention as load_tracks
    if day in days:
        tracks["segment_id"] += days.index(day) * 1_000_000
    cases = build_cases(tracks)
    errors = evaluate_trend(cases, tracks, forecast_horizons, geod=geod, params=hybrid_params)
    data = add_features(errors, tracks)
    data["day"] = day
    data.to_parquet(output_path, index=False)
    print(day, "rows:", len(data), "| saved:", output_path)
