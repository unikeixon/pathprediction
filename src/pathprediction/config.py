"""Days of data: the planned split, limited to the days already in data/.

While the new days are still downloading this falls back to whatever
tracks_<day>.parquet files are present, so the single-day scripts keep
running. Once every core day is in data/, the full split applies by itself.
The seasonal robustness days live in data/external/ and are never picked
up automatically.
"""

from pathlib import Path

data_directory = Path(__file__).resolve().parents[2] / "data"

planned_train_days = [f"2025_07_{day:02d}" for day in range(13, 20)]
planned_validation_days = ["2025_07_20", "2025_07_21"]
planned_test_days = ["2025_07_22"]
external_days = ["2025_01_15", "2025_10_15"]

available_days = sorted(
    path.stem.removeprefix("tracks_")
    for path in data_directory.glob("tracks_*.parquet")
)

train_days = [day for day in planned_train_days if day in available_days]
validation_days = [day for day in planned_validation_days if day in available_days]
test_days = [day for day in planned_test_days if day in available_days]

days = train_days + validation_days + test_days or available_days
test_day = test_days[0] if test_days else (days[-1] if days else None)
