"""Clean ADS-B points and split them into continuous segments."""

import pandas as pd

max_gap_s = 60
min_segment_minutes = 5


def clean_points(df):
    """Drop ground points, missing positions and repeated timestamps."""
    df = df[~df["on_ground"]]
    df = df.dropna(subset=["lat", "lon"])
    df = df.sort_values(["icao", "time"])
    df = df.drop_duplicates(subset=["icao", "time"], keep="first")
    return df.reset_index(drop=True)


def split_segments(df, max_gap_seconds=max_gap_s):
    """Add segment_id: a new one for each aircraft, after a long gap or at a new leg."""
    gap = df.groupby("icao")["time"].diff().dt.total_seconds()
    starts_new = gap.isna() | (gap > max_gap_seconds) | df["new_leg"]
    df = df.copy()
    df["segment_id"] = starts_new.cumsum()
    return df


def drop_short_segments(df, min_minutes=min_segment_minutes):
    """Keep only the segments that last at least min_minutes."""
    durations = df.groupby("segment_id")["time"].agg(lambda t: (t.max() - t.min()).total_seconds() / 60)
    keep = durations[durations >= min_minutes].index
    return df[df["segment_id"].isin(keep)].reset_index(drop=True)


def drop_no_speed(tracks):
    """Drop the segments that have no speed at all."""
    no_speed = tracks.groupby("segment_id")["gs_kt"].apply(lambda s: s.isna().all())
    return tracks[~tracks["segment_id"].isin(no_speed[no_speed].index)]


def load_tracks(data_directory, days):
    """Read the tracks of several days, with segment ids that stay unique across days."""
    pieces = []
    for number, day in enumerate(days):
        day_tracks = pd.read_parquet(data_directory / f"tracks_{day}.parquet")
        day_tracks["segment_id"] += number * 1_000_000
        pieces.append(day_tracks)
    return drop_no_speed(pd.concat(pieces, ignore_index=True))
