"""Extract callsign observations for zone aircraft from the daily archives.

Usage: python scripts/build_callsigns.py            (every core day)
       python scripts/build_callsigns.py 2025_07_22 (just that day)

The callsign ("flight" in the readsb trace details) is what links a track to
a flight plan / origin-destination pair. Only aircraft that appear in the
day's tracks are read, and only points inside the study zone are kept, so
this is much faster than build_day.py. Output: data/callsigns_<day>.parquet
with one row per observation (icao, time, callsign).
"""

import gzip
import json
import sys
import tarfile
import zlib
from pathlib import Path

import pandas as pd

from pathprediction.config import days
from pathprediction.ingestion.airports import load_zone_airports
from pathprediction.zone import zone_bbox

project_root = Path(__file__).resolve().parents[1]
data_directory = project_root / "data"

selected_days = sys.argv[1:] or days
airports, _ = load_zone_airports()
bbox = zone_bbox(airports, margin_nm=120)

for day in selected_days:
    output_path = data_directory / f"callsigns_{day}.parquet"
    if output_path.exists():
        print(day, "cache exists, skipping:", output_path.name)
        continue
    tracks = pd.read_parquet(data_directory / f"tracks_{day}.parquet", columns=["icao"])
    zone_icaos = set(tracks["icao"].unique())
    archive_path = data_directory / f"day_{day}.tar"
    rows = []
    with tarfile.open(archive_path) as tar:
        for member in tar:
            name = Path(member.name).name
            if not (member.isfile() and name.startswith("trace_full_") and name.endswith(".json")):
                continue
            icao = name[len("trace_full_"):-len(".json")]
            if icao not in zone_icaos:
                continue
            raw = tar.extractfile(member).read()
            try:
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                data = json.loads(raw)
            except (OSError, EOFError, zlib.error, json.JSONDecodeError) as error:
                print(f"  skipping corrupt trace {member.name}: {error}")
                continue
            timestamp = data["timestamp"]
            for point in data["trace"]:
                if len(point) < 9 or not isinstance(point[8], dict):
                    continue
                callsign = (point[8].get("flight") or "").strip()
                if not callsign:
                    continue
                lat, lon = point[1], point[2]
                if lat is None or lon is None:
                    continue
                if not (bbox["lat_min"] <= lat <= bbox["lat_max"]
                        and bbox["lon_min"] <= lon <= bbox["lon_max"]):
                    continue
                rows.append((icao, timestamp + point[0], callsign))
    observations = pd.DataFrame(rows, columns=["icao", "epoch_s", "callsign"])
    observations["time"] = pd.to_datetime(observations["epoch_s"], unit="s", utc=True).dt.round("ms")
    observations = (
        observations.drop(columns="epoch_s")
        .drop_duplicates()
        .sort_values(["icao", "time"])
        .reset_index(drop=True)
    )
    observations.to_parquet(output_path, index=False)
    print(
        day, "observations:", len(observations),
        "| aircraft with callsign:", observations["icao"].nunique(), "of", len(zone_icaos),
        "| distinct callsigns:", observations["callsign"].nunique(),
        "| saved:", output_path.name,
    )
