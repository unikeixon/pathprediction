"""Error of the simplest physics (straight line) against the real position."""

from pathlib import Path

import pandas as pd

from pathprediction.cleaning.segments import load_tracks
from pathprediction.config import days
from pathprediction.evaluation.baseline import evaluate_baseline, summarize
from pathprediction.evaluation.cases import build_cases, forecast_horizons

project_root = Path(__file__).resolve().parents[1]
tracks = load_tracks(project_root / "data", days)

cases = build_cases(tracks)
errors_level = evaluate_baseline(cases, tracks, forecast_horizons)
errors_vrate = evaluate_baseline(cases, tracks, forecast_horizons, use_vertical_rate=True)

print("\n=== Constant speed and track, altitude constant ===")
print(summarize(errors_level).to_string())

print("\n=== Vertical error (mean absolute, ft) ===")
print(pd.DataFrame({
    "constant_altitude": summarize(errors_level)["vert_mae_ft"],
    "constant_vertical_rate": summarize(errors_vrate)["vert_mae_ft"],
}).to_string())

print("\n=== By flight phase ===")
print(summarize(errors_level, by=("phase", "horizon_min")).to_string())
