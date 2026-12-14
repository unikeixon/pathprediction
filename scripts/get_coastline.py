"""Download Natural Earth 1:50m coastline and land polygons (public domain).

Saves the part around the study zone as data/coastline.json (lines, drawn as
the coast outline) and data/land.json (polygons, filled so land and sea get
different colours in the explorer map).
"""

import json
import urllib.request
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
data_directory = project_root / "data"
data_directory.mkdir(exist_ok=True)

coastline_urls = [
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_coastline.geojson",
    "https://naciscdn.org/naturalearth/50m/physical/ne_50m_coastline.geojson",
]
land_urls = [
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson",
    "https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.geojson",
]
search_box = (-12.0, 33.0, 14.0, 48.0)  # lon_min, lat_min, lon_max, lat_max: a wide window around the zone


def download(urls):
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.loads(response.read())
        except Exception as error:
            print("Could not download", url, "->", error)
    raise SystemExit("Download failed: check the internet connection and run the script again.")


def touches_box(points):
    return any(
        search_box[0] <= lon <= search_box[2] and search_box[1] <= lat <= search_box[3]
        for lon, lat in points
    )


def clip_ring(points):
    """Clip a polygon ring to search_box (Sutherland-Hodgman, one edge at a time)."""
    lon_min, lat_min, lon_max, lat_max = search_box
    edges = [
        (lambda p: p[0] >= lon_min, lambda a, b: _crossing(a, b, 0, lon_min)),
        (lambda p: p[0] <= lon_max, lambda a, b: _crossing(a, b, 0, lon_max)),
        (lambda p: p[1] >= lat_min, lambda a, b: _crossing(a, b, 1, lat_min)),
        (lambda p: p[1] <= lat_max, lambda a, b: _crossing(a, b, 1, lat_max)),
    ]
    clipped = [(float(lon), float(lat)) for lon, lat in points]
    for inside, crossing in edges:
        if not clipped:
            break
        previous = clipped[-1]
        output = []
        for point in clipped:
            if inside(point):
                if not inside(previous):
                    output.append(crossing(previous, point))
                output.append(point)
            elif inside(previous):
                output.append(crossing(previous, point))
            previous = point
        clipped = output
    rounded = []
    for lon, lat in clipped:
        point = [round(lon, 3), round(lat, 3)]
        if not rounded or rounded[-1] != point:
            rounded.append(point)
    return rounded


def _crossing(a, b, axis, value):
    fraction = (value - a[axis]) / (b[axis] - a[axis])
    return (a[0] + fraction * (b[0] - a[0]), a[1] + fraction * (b[1] - a[1]))


lines = []
for feature in download(coastline_urls)["features"]:
    geometry = feature["geometry"]
    parts = [geometry["coordinates"]] if geometry["type"] == "LineString" else geometry["coordinates"]
    for points in parts:
        if touches_box(points):
            lines.append([[round(lon, 3), round(lat, 3)] for lon, lat in points])

out = data_directory / "coastline.json"
out.write_text(json.dumps(lines, separators=(",", ":")))
print("Saved", out, "|", len(lines), "coastline pieces")

# Land polygons: [polygon, ...], each polygon is [outer ring, hole, ...]
polygons = []
for feature in download(land_urls)["features"]:
    geometry = feature["geometry"]
    parts = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    for rings in parts:
        if not rings or not touches_box(rings[0]):
            continue
        clipped_rings = [clip_ring(ring) for ring in rings]
        clipped_rings = [ring for ring in clipped_rings if len(ring) >= 4]
        if clipped_rings:
            polygons.append(clipped_rings)

out = data_directory / "land.json"
out.write_text(json.dumps(polygons, separators=(",", ":")))
print("Saved", out, "|", len(polygons), "land polygons")
