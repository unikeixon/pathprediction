"""Read adsb.lol (readsb) trace files into pandas tables."""

import pandas as pd

# Fields of each trace point, in the order readsb stores them (older files have fewer)
trace_columns = [
    "offset_s", "lat", "lon", "alt_baro_ft", "gs_kt", "track_deg", "flags", "vrate_fpm",
    "details", "source", "alt_geom_ft", "vrate_geom_fpm", "ias_kt", "roll_deg",
]

numeric_columns = [
    "alt_baro_ft", "gs_kt", "track_deg", "vrate_fpm",
    "alt_geom_ft", "vrate_geom_fpm", "ias_kt", "roll_deg",
]


def parse_trace(data):
    """Turn one aircraft-day (decoded JSON) into a DataFrame."""
    n_fields = len(trace_columns)
    rows = [point[:n_fields] + [None] * (n_fields - len(point)) for point in data["trace"]]
    df = pd.DataFrame(rows, columns=trace_columns)

    df["icao"] = data["icao"]
    df["time"] = pd.to_datetime(data["timestamp"] + df["offset_s"], unit="s", utc=True).dt.round("ms")

    flags = df["flags"].fillna(0).astype(int)
    df["stale"] = (flags & 1) > 0
    df["new_leg"] = (flags & 2) > 0

    df["on_ground"] = df["alt_baro_ft"] == "ground"
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df.drop(columns=["details", "flags"])
