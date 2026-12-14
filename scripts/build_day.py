"""Read a daily adsb.lol archive and save the points inside the zone. Usage: python build_day.py 2025_07_16"""

import sys
import time
from pathlib import Path

from pathprediction.ingestion.airports import load_zone_airports
from pathprediction.ingestion.daily_archive import scan_day
from pathprediction.zone import zone_bbox

day = sys.argv[1]
project_root = Path(__file__).resolve().parents[1]
archive_path = project_root / "data" / f"day_{day}.tar"
output_path = project_root / "data" / f"points_{day}.parquet"

airports, runways = load_zone_airports()
bbox = zone_bbox(airports, margin_nm=120)

started = time.perf_counter()
points = scan_day(archive_path, bbox)
print("Minutes:", round((time.perf_counter() - started) / 60, 1))

points.to_parquet(output_path, index=False)
print("Saved:", output_path)
print("Rows:", len(points), "| aircraft:", points["icao"].nunique())
print("File size (MB):", round(output_path.stat().st_size / 1e6, 1))
print(points["source"].value_counts())
