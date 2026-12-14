"""Clean one day of points, split them into segments and resample them to a 10 s grid.
Usage: python build_tracks.py 2025_07_16"""

import sys
from pathlib import Path

import pandas as pd

from pathprediction.cleaning.resample import resample_segments
from pathprediction.cleaning.segments import clean_points, drop_short_segments, split_segments

day = sys.argv[1]
project_root = Path(__file__).resolve().parents[1]
points = pd.read_parquet(project_root / "data" / f"points_{day}.parquet")

clean = clean_points(points)
segmented = split_segments(clean)
kept = drop_short_segments(segmented)
print("Segments:", kept["segment_id"].nunique(), "| points:", len(kept), "of", len(points))

tracks = resample_segments(kept)
print("Resampled rows:", len(tracks))
print(tracks["gap_s"].describe())
print("Rows more than 10 s from a real observation (%):", round(100 * (tracks["gap_s"] > 10).mean(), 2))

output_path = project_root / "data" / f"tracks_{day}.parquet"
tracks.to_parquet(output_path, index=False)
print("Saved:", output_path)
