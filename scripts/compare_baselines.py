"""Compare straight flight, the default trend model and the tuned one on the test day."""

from pathlib import Path

import pandas as pd

from pathprediction.cleaning.segments import load_tracks
from pathprediction.config import days, test_day, test_days
from pathprediction.evaluation.baseline import evaluate_baseline, get_geod, summarize
from pathprediction.evaluation.cases import forecast_horizons, build_cases
from pathprediction.evaluation.trend import evaluate_trend, tune_trend

if not test_days:
    raise SystemExit("Encara no: calen els dies nous a data/ (test 2025_07_22).")

project_root = Path(__file__).resolve().parents[1]
tracks = load_tracks(project_root / "data", days)

geod = get_geod()
cases = build_cases(tracks)

straight = evaluate_baseline(cases, tracks, forecast_horizons, geod=geod)
vrate = evaluate_baseline(cases, tracks, forecast_horizons, geod=geod, use_vertical_rate=True)

# Tuned on the training days only
train_cases = cases[cases["t0"].dt.strftime("%Y_%m_%d") != test_day]
train_tracks = tracks[tracks["segment_id"].isin(train_cases["segment_id"])]
sample = set(train_cases["icao"].drop_duplicates().iloc[:300])
print("Tuning on", len(sample), "aircraft from the training days...")
tuned = tune_trend(
    train_cases[train_cases["icao"].isin(sample)], train_tracks[train_tracks["icao"].isin(sample)], geod
)
print("Tuned time constants (minutes):", tuned)

trend_default = evaluate_trend(cases, tracks, forecast_horizons, geod=geod)
trend_tuned = evaluate_trend(cases, tracks, forecast_horizons, geod=geod, params=tuned)


def on_test(errors):
    return errors[errors["t0"].dt.strftime("%Y_%m_%d") == test_day]


summaries = {
    "straight": summarize(on_test(straight)),
    "trend default": summarize(on_test(trend_default)),
    "trend tuned": summarize(on_test(trend_tuned)),
}

print(f"\n=== Distance error (NM) on the test day {test_day} ===")
print(pd.concat({name: s[["dist_median_nm", "dist_p90_nm"]] for name, s in summaries.items()}, axis=1).to_string())

print("\n=== Vertical error (mean absolute, ft) on the test day ===")
print(pd.DataFrame({
    "altitude constant": summaries["straight"]["vert_mae_ft"],
    "vertical rate constant": summarize(on_test(vrate))["vert_mae_ft"],
    "trend default": summaries["trend default"]["vert_mae_ft"],
    "trend tuned": summaries["trend tuned"]["vert_mae_ft"],
}).to_string())

print("\n=== By flight phase (distance error, NM): straight vs tuned trend ===")
horizons = (5, 10, 20)
by_phase = lambda e: summarize(on_test(e)[on_test(e)["horizon_min"].isin(horizons)], by=("phase", "horizon_min"))
print(pd.concat({
    "straight": by_phase(straight)[["cases", "dist_median_nm", "dist_p90_nm"]],
    "trend tuned": by_phase(trend_tuned)[["dist_median_nm", "dist_p90_nm"]],
}, axis=1).to_string())
