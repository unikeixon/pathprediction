"""Bounding box of the study zone."""

import math

nm_per_degree_lat = 60.0


def zone_bbox(airports, margin_nm):
    """Box that contains all the airports plus a margin in NM."""
    lat_margin = margin_nm / nm_per_degree_lat
    mean_lat = airports["latitude_deg"].mean()
    lon_margin = margin_nm / (nm_per_degree_lat * math.cos(math.radians(mean_lat)))
    return {
        "lat_min": float(airports["latitude_deg"].min() - lat_margin),
        "lat_max": float(airports["latitude_deg"].max() + lat_margin),
        "lon_min": float(airports["longitude_deg"].min() - lon_margin),
        "lon_max": float(airports["longitude_deg"].max() + lon_margin),
    }
