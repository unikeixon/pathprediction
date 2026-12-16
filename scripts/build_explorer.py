"""Build output/explorer.html: an interactive map of a time window of the day.

With the multi-day data in data/, the map shows the held-out test day
(2025-07-22) and the model behind the predictions is trained on the seven
training days (13-19 July) from the build_features.py cache, so clicking an
aircraft shows what the extra days bought. Without that data it falls back
to the old single-day behaviour: train and test split by aircraft.
"""

import json
from pathlib import Path

import pandas as pd

from pathprediction.cleaning.segments import drop_no_speed
from pathprediction.config import test_days, train_days
from pathprediction.evaluation.baseline import get_geod, to_ns
from pathprediction.evaluation.cases import build_cases, forecast_horizons
from pathprediction.evaluation.trend import evaluate_trend, hybrid_params
from pathprediction.ingestion.airports import load_zone_airports
from pathprediction.models.residual import (
    add_features, kinematic_features, load_models, position_features, save_models, train_models,
)
from pathprediction.ingestion.navigation import load_navigation_segments
from pathprediction.models.flight_plan import add_flight_plan
from pathprediction.models.split import split_aircraft
from pathprediction.plots import build_flight_predictions
from pathprediction.zone import zone_bbox

day = test_days[0] if test_days else "2025_07_15"  # held-out test day, if present
start_utc = f"{day.replace('_', '-')} 08:00"
window_minutes = 120
track_step = 2  # keep one of every N grid points

project_root = Path(__file__).resolve().parents[1]
data_directory = project_root / "data"

tracks = pd.read_parquet(data_directory / f"tracks_{day}.parquet")
tracks = drop_no_speed(tracks.assign(time=to_ns(tracks["time"])))

window_start = pd.Timestamp(start_utc, tz="UTC")
window_end = window_start + pd.Timedelta(minutes=window_minutes)

geod = get_geod()
print("Computing physics errors for the whole day...")
cases = build_cases(tracks)
errors = evaluate_trend(cases, tracks, forecast_horizons, geod=geod, params=hybrid_params)
data = add_features(errors, tracks)

multi_day = bool(train_days) and day in test_days
if multi_day:
    # Every aircraft on the test day is unseen: the model only ever saw the
    # training days, so all of them get predictions on the map.
    test_icaos = set(data["icao"].unique())
    model_path = (
        data_directory / "models"
        / f"residual_hybrid_train_{train_days[0]}_{train_days[-1]}.joblib"
    )
else:
    train_icaos, test_icaos = split_aircraft(data["icao"].unique())
    test_icaos = set(test_icaos)
    model_path = data_directory / "models" / f"residual_hybrid_{day}.joblib"

if model_path.exists():
    models, features = load_models(model_path)
    print("Loaded models from", model_path)
else:
    features = kinematic_features + position_features
    if multi_day:
        missing = [
            train_day for train_day in train_days
            if not (data_directory / f"features_{train_day}.parquet").exists()
        ]
        if missing:
            raise SystemExit(
                "Falten les features de: " + ", ".join(missing) + "\n"
                "Executeu primer:  python scripts/build_features.py"
            )
        print(f"Training models on {len(train_days)} days: {train_days}...")
        columns = ["horizon_min", "along_nm", "cross_nm", "vert_ft"] + features
        train_data = pd.concat(
            [pd.read_parquet(data_directory / f"features_{train_day}.parquet", columns=columns)
             for train_day in train_days],
            ignore_index=True,
        )
    else:
        print("Training models...")
        train_data = data[data["icao"].isin(set(train_icaos))]
    models = train_models(train_data, features, forecast_horizons)
    model_path.parent.mkdir(exist_ok=True)
    save_models(models, features, model_path)

# Flight plan line, when compare_flight_plan.py has trained it.
fp_models = fp_features = None
route_by_segment = {}
if multi_day:
    fp_model_path = (
        data_directory / "models"
        / f"residual_hybrid_flight_plan_train_{train_days[0]}_{train_days[-1]}.joblib"
    )
    callsigns_path = data_directory / f"callsigns_{day}.parquet"
    routes_path = data_directory / "routes.csv"
    navdata_path = data_directory / "navdata" / "earth_fix.dat"
    if fp_model_path.exists() and callsigns_path.exists() and routes_path.exists() and navdata_path.exists():
        segment_start = (
            tracks.groupby("segment_id")["time"].min().rename("segment_start").reset_index()
        )
        data = data.merge(segment_start, on="segment_id", how="left")
        airports_for_bbox, _ = load_zone_airports()
        segments = load_navigation_segments(bbox=zone_bbox(airports_for_bbox, margin_nm=150))
        data = add_flight_plan(
            data, pd.read_parquet(callsigns_path), pd.read_csv(routes_path), segments
        )
        fp_models, fp_features = load_models(fp_model_path)
        print("Loaded flight plan models from", fp_model_path)
        for segment_id, group in data.groupby("segment_id"):
            known = group[group["callsign"].notna()]
            if not known.empty:
                first = known.iloc[0]
                route_by_segment[int(segment_id)] = (
                    str(first["callsign"]),
                    "" if pd.isna(first["origin_icao"]) else str(first["origin_icao"]),
                    "" if pd.isna(first["destination_icao"]) else str(first["destination_icao"]),
                )
    else:
        print("No flight plan model yet: run compare_flight_plan.py")

window_rows = data[
    data["icao"].isin(test_icaos) & (data["t0"] >= window_start) & (data["t0"] <= window_end)
]
print("Prediction rows in the window:", len(window_rows))
predictions = build_flight_predictions(
    window_rows, models, features, forecast_horizons, geod, hybrid_params,
    flight_plan_models=fp_models, flight_plan_features=fp_features,
)

# Per (aircraft, moment, horizon): physics lat, lon, alt, base model lat, lon, alt,
# horizontal (NM) and altitude (ft) errors of both, then the same for the
# flight plan model (nulls when it is not trained), as the template expects
predictions_by_segment = {}
for row in predictions.itertuples(index=False):
    seconds_from_start = int((row.t0 - window_start).total_seconds())
    numbers = [
        round(float(row.lat_phys), 4), round(float(row.lon_phys), 4), int(row.alt_phys),
        round(float(row.lat_ml), 4), round(float(row.lon_ml), 4), int(row.alt_ml),
        round(float(row.dist_phys_nm), 2), round(float(row.dist_ml_nm), 2),
        int(abs(row.vert_phys_ft)), int(abs(row.vert_ml_ft)),
    ]
    if fp_models is not None:
        numbers += [
            round(float(row.lat_fp), 4), round(float(row.lon_fp), 4), int(row.alt_fp),
            round(float(row.dist_fp_nm), 2), int(abs(row.vert_fp_ft)),
        ]
    else:
        numbers += [None, None, None, None, None]
    by_moment = predictions_by_segment.setdefault(int(row.segment_id), {})
    by_moment.setdefault(seconds_from_start, {})[int(row.horizon_min)] = numbers

track_from = window_start - pd.Timedelta(minutes=10)
track_until = window_end + pd.Timedelta(minutes=20)
window_tracks = tracks[(tracks["time"] >= track_from) & (tracks["time"] <= track_until)]
segments = []
for segment_id, segment in window_tracks.groupby("segment_id"):
    segment = segment.sort_values("time")
    if not ((segment["time"] >= window_start) & (segment["time"] <= window_end)).any():
        continue
    kept = segment.iloc[::track_step]
    if kept.index[-1] != segment.index[-1]:
        kept = pd.concat([kept, segment.iloc[[-1]]])
    altitude = kept["alt_baro_ft"].ffill().bfill().fillna(0)
    callsign, origin, destination = route_by_segment.get(int(segment_id), ("", "", ""))
    item = {
        "id": str(segment_id),
        "callsign": callsign, "origin": origin, "destination": destination,
        "icao": str(segment["icao"].iloc[0]),
        "is_test": bool(segment["icao"].iloc[0] in test_icaos),
        "times_s": [int((t - window_start).total_seconds()) for t in kept["time"]],
        "lats": [round(float(v), 4) for v in kept["lat"]],
        "lons": [round(float(v), 4) for v in kept["lon"]],
        "alts_ft": [int(v) for v in altitude],
    }
    by_moment = predictions_by_segment.get(int(segment_id))
    if by_moment:
        moments = sorted(by_moment)
        item["prediction_times_s"] = moments
        item["predictions"] = [[by_moment[m].get(h) for h in forecast_horizons] for m in moments]
    segments.append(item)

airports, runways = load_zone_airports()
map_box = zone_bbox(airports, margin_nm=60)
runway_lines = [
    [round(float(r.le_longitude_deg), 5), round(float(r.le_latitude_deg), 5),
     round(float(r.he_longitude_deg), 5), round(float(r.he_latitude_deg), 5), int(r.closed)]
    for r in runways.dropna(subset=["le_latitude_deg", "he_latitude_deg"]).itertuples()
]
coastline_path = data_directory / "coastline.json"
coastline = json.loads(coastline_path.read_text()) if coastline_path.exists() else []
land_path = data_directory / "land.json"
land = json.loads(land_path.read_text()) if land_path.exists() else []
if not coastline or not land:
    print("No coastline/land found: run scripts/get_coastline.py")

page_data = {
    "window_start_s": int(window_start.timestamp()),
    "window_minutes": window_minutes,
    "horizons": list(forecast_horizons),
    "map_box": map_box,
    "subtitle": (
        f"{start_utc} UTC, {window_minutes} min window | {len(segments)} flight segments"
        + (f" | base model trained on {train_days[0]}..{train_days[-1]}, test day {day}"
           if multi_day else "")
        + (" | purple line: flight plan" if fp_models is not None else "")
    ),
    "airports": [{"code": a.ident, "lat": float(a.latitude_deg), "lon": float(a.longitude_deg)} for a in airports.itertuples()],
    "runways": runway_lines,
    "coastline": coastline,
    "land": land,
    "segments": segments,
}

template = (Path(__file__).resolve().parent / "explorer_template.html").read_text(encoding="utf-8")
page = template.replace("__flight_data__", json.dumps(page_data, separators=(",", ":")))
output_directory = project_root / "output"
output_directory.mkdir(exist_ok=True)
output_path = output_directory / "explorer.html"
output_path.write_text(page, encoding="utf-8")
print("Saved:", output_path, "| size (MB):", round(output_path.stat().st_size / 1e6, 1))
print("Test aircraft segments:", sum(s["is_test"] for s in segments), "| other:", sum(not s["is_test"] for s in segments))
