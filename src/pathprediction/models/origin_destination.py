"""Origin/destination features: where the flight is going, known at t0.

The callsign is the last one the aircraft broadcast at or before the
prediction moment (never after it), and the route is that callsign's
scheduled origin/destination. Nothing here looks at the future of the track:
the destination comes from the flight plan identity, not from where the
aircraft eventually went.
"""

import numpy as np
import pandas as pd
from pyproj import Geod

geod = Geod(ellps="WGS84")
metres_per_nm = 1852.0

origin_destination_features = [
    "has_route",
    "destination_lat", "destination_lon",
    "destination_distance_nm",
    "destination_bearing_sin", "destination_bearing_cos",
    "origin_lat", "origin_lon",
    "origin_distance_nm",
    "origin_bearing_sin", "origin_bearing_cos",
    "route_length_nm", "route_progress",
    "destination_elevation_ft",
]


def _bearing_distance(lat, lon, target_lat, target_lon):
    azimuth, _, distance_m = geod.inv(lon, lat, target_lon, target_lat)
    return azimuth, distance_m / metres_per_nm


def add_origin_destination(rows, observations, routes):
    """Add callsign, route airports and origin/destination features to rows.

    rows needs icao, t0, lat, lon, track_deg and, ideally, segment_start so a
    callsign from the previous flight of the same aircraft is not reused.
    observations is the build_callsigns.py output (icao, time, callsign) and
    routes the fetch_routes.py cache, one row per callsign.
    """
    out = rows.copy()
    out["t0"] = pd.to_datetime(out["t0"], utc=True)
    observations = observations.copy()
    observations["time"] = pd.to_datetime(observations["time"], utc=True)
    observations = observations.rename(columns={"time": "callsign_time"})

    out = out.sort_values("t0").reset_index(drop=True)
    out = pd.merge_asof(
        out,
        observations.sort_values("callsign_time"),
        left_on="t0",
        right_on="callsign_time",
        by="icao",
        direction="backward",
        tolerance=pd.Timedelta(minutes=30),
    )
    if "segment_start" in out.columns:
        segment_start = pd.to_datetime(out["segment_start"], utc=True)
        stale = out["callsign_time"] < segment_start - pd.Timedelta(minutes=2)
        out.loc[stale, "callsign"] = np.nan

    out = out.merge(routes, on="callsign", how="left")
    out["has_route"] = out["destination_icao"].notna().astype(float)

    for prefix in ("origin", "destination"):
        azimuth, distance = _bearing_distance(
            out["lat"].to_numpy(), out["lon"].to_numpy(),
            out[f"{prefix}_lat"].to_numpy(), out[f"{prefix}_lon"].to_numpy(),
        )
        relative = np.radians(azimuth - out["track_deg"].to_numpy())
        out[f"{prefix}_distance_nm"] = distance
        out[f"{prefix}_bearing_sin"] = np.sin(relative)
        out[f"{prefix}_bearing_cos"] = np.cos(relative)

    _, route_length = _bearing_distance(
        out["origin_lat"].to_numpy(), out["origin_lon"].to_numpy(),
        out["destination_lat"].to_numpy(), out["destination_lon"].to_numpy(),
    )
    out["route_length_nm"] = route_length
    travelled = out["origin_distance_nm"]
    remaining = out["destination_distance_nm"]
    out["route_progress"] = travelled / (travelled + remaining)
    return out
