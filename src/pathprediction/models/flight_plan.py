"""Flight plan features: origin/destination plus published route structure.

The purple line. On top of origin/destination (see origin_destination.py)
the model sees the published navigation structure around the aircraft:
airways, and the SID of its origin and STAR/approach of its destination,
from X-Plane-format navigation data (see ingestion/navigation.py).

Honest framing: this is not the filed flight plan, which we do not have.
It is a route hypothesis: "given this origin, this destination and the
track so far, which published segment is the aircraft most likely on, and
where does that segment lead?" Only the position and track at t0 are used,
never the future of the track.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pathprediction.models.origin_destination import (
    add_origin_destination, origin_destination_features,
)

flight_plan_features = origin_destination_features + [
    "has_navdata",
    "nav_segment_distance_nm", "nav_alignment_cos", "nav_alignment_abs_cos",
    "nav_cross_track_nm", "nav_along_fraction",
    "nav_next_fix_distance_nm",
    "nav_next_fix_bearing_sin", "nav_next_fix_bearing_cos",
    "nav_is_airway", "nav_is_sid", "nav_is_star", "nav_is_approach",
    "nav_segment_length_nm",
    "destination_star_distance_nm", "destination_star_alignment_cos",
    "origin_sid_distance_nm", "origin_sid_alignment_cos",
]

_nm_per_degree_lat = 60.0


def _unit_sphere(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _nearest_segment(lat, lon, track_deg, segments, k=24):
    """Distance/alignment to the nearest published segment for each point."""
    n = len(lat)
    result = {
        "distance": np.full(n, np.nan), "alignment": np.full(n, np.nan),
        "cross": np.full(n, np.nan), "fraction": np.full(n, np.nan),
        "next_lat": np.full(n, np.nan), "next_lon": np.full(n, np.nan),
        "index": np.full(n, -1),
    }
    if n == 0 or segments.empty:
        return result
    mid_lat = (segments["lat1"] + segments["lat2"]) / 2
    mid_lon = (segments["lon1"] + segments["lon2"]) / 2
    tree = cKDTree(_unit_sphere(mid_lat.to_numpy(), mid_lon.to_numpy()))
    _, candidates = tree.query(_unit_sphere(lat, lon), k=min(k, len(segments)))
    if candidates.ndim == 1:
        candidates = candidates[:, None]

    lat1 = segments["lat1"].to_numpy()[candidates]
    lon1 = segments["lon1"].to_numpy()[candidates]
    lat2 = segments["lat2"].to_numpy()[candidates]
    lon2 = segments["lon2"].to_numpy()[candidates]
    # Local east/north offsets in NM around each point.
    cos_lat = np.cos(np.radians(lat))[:, None]
    x1 = (lon1 - lon[:, None]) * _nm_per_degree_lat * cos_lat
    y1 = (lat1 - lat[:, None]) * _nm_per_degree_lat
    x2 = (lon2 - lon[:, None]) * _nm_per_degree_lat * cos_lat
    y2 = (lat2 - lat[:, None]) * _nm_per_degree_lat
    dx, dy = x2 - x1, y2 - y1
    length2 = dx * dx + dy * dy
    fraction = np.where(length2 > 0, -(x1 * dx + y1 * dy) / np.maximum(length2, 1e-9), 0.0)
    fraction = np.clip(fraction, 0.0, 1.0)
    proj_x, proj_y = x1 + fraction * dx, y1 + fraction * dy
    distance = np.hypot(proj_x, proj_y)
    # Prefer close segments the aircraft is actually flying along: a parallel
    # airway 2 NM away should not beat the one under the aircraft.
    bearing = segments["bearing_deg"].to_numpy()[candidates]
    alignment = np.cos(np.radians(bearing - track_deg[:, None]))
    score = distance - 2.0 * np.abs(alignment)
    best = np.argmin(score, axis=1)
    rows = np.arange(n)
    chosen = candidates[rows, best]
    result["distance"] = distance[rows, best]
    result["alignment"] = alignment[rows, best]
    result["fraction"] = fraction[rows, best]
    # Signed cross-track: positive when the segment lies to the right.
    seg_len = np.sqrt(np.maximum(length2[rows, best], 1e-9))
    result["cross"] = (dx[rows, best] * (-y1[rows, best])
                       - dy[rows, best] * (-x1[rows, best])) / seg_len
    forward = result["alignment"] >= 0
    result["next_lat"] = np.where(forward, segments["lat2"].to_numpy()[chosen],
                                  segments["lat1"].to_numpy()[chosen])
    result["next_lon"] = np.where(forward, segments["lon2"].to_numpy()[chosen],
                                  segments["lon1"].to_numpy()[chosen])
    result["index"] = chosen
    return result


def _airport_procedure(rows, segments, airport_column, kinds):
    """Nearest SID/STAR segment of each row's origin/destination airport."""
    distance = np.full(len(rows), np.nan)
    alignment = np.full(len(rows), np.nan)
    if segments.empty or airport_column not in rows:
        return distance, alignment
    relevant = segments[segments["kind"].isin(kinds)]
    by_airport = {airport: group for airport, group in relevant.groupby("airport")}
    airports = rows[airport_column].to_numpy()
    for airport, group in by_airport.items():
        mask = airports == airport
        if not mask.any():
            continue
        found = _nearest_segment(
            rows["lat"].to_numpy()[mask], rows["lon"].to_numpy()[mask],
            rows["track_deg"].to_numpy()[mask], group.reset_index(drop=True), k=12,
        )
        distance[mask] = found["distance"]
        alignment[mask] = found["alignment"]
    return distance, alignment


def add_flight_plan(rows, observations, routes, segments):
    """Origin/destination features plus published-route features.

    rows/observations/routes are as in add_origin_destination; segments is
    the DataFrame from ingestion.navigation.load_navigation_segments.
    """
    out = add_origin_destination(rows, observations, routes)
    lat = out["lat"].to_numpy()
    lon = out["lon"].to_numpy()
    track = out["track_deg"].to_numpy()

    nearest = _nearest_segment(lat, lon, track, segments)
    out["has_navdata"] = float(not segments.empty)
    out["nav_segment_distance_nm"] = nearest["distance"]
    out["nav_alignment_cos"] = nearest["alignment"]
    out["nav_alignment_abs_cos"] = np.abs(nearest["alignment"])
    out["nav_cross_track_nm"] = nearest["cross"]
    out["nav_along_fraction"] = nearest["fraction"]

    cos_lat = np.cos(np.radians(lat))
    next_dx = (nearest["next_lon"] - lon) * _nm_per_degree_lat * cos_lat
    next_dy = (nearest["next_lat"] - lat) * _nm_per_degree_lat
    out["nav_next_fix_distance_nm"] = np.hypot(next_dx, next_dy)
    next_bearing = np.degrees(np.arctan2(next_dx, next_dy))
    relative = np.radians(next_bearing - track)
    out["nav_next_fix_bearing_sin"] = np.sin(relative)
    out["nav_next_fix_bearing_cos"] = np.cos(relative)

    kinds = segments["kind"].to_numpy()[nearest["index"]] if not segments.empty else np.array([""] * len(out))
    for kind in ("airway", "sid", "star", "approach"):
        out[f"nav_is_{kind}"] = (kinds == kind).astype(float)
    out["nav_segment_length_nm"] = (
        segments["length_nm"].to_numpy()[nearest["index"]] if not segments.empty else np.nan
    )

    star_distance, star_alignment = _airport_procedure(
        out, segments, "destination_icao", ("star", "approach"))
    out["destination_star_distance_nm"] = star_distance
    out["destination_star_alignment_cos"] = star_alignment
    sid_distance, sid_alignment = _airport_procedure(
        out, segments, "origin_icao", ("sid",))
    out["origin_sid_distance_nm"] = sid_distance
    out["origin_sid_alignment_cos"] = sid_alignment
    return out
