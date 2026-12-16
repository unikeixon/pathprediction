"""Navigation data in X-Plane format: fixes, airways and terminal procedures.

Expected layout under data/navdata/ (copied from an X-Plane installation,
Resources/default data/ or Custom Data/, or a Navigraph/XPNavData package):

    earth_fix.dat   waypoints
    earth_nav.dat   navaids (VOR/NDB/DME), used to resolve airway endpoints
    earth_awy.dat   airway segments between fixes/navaids
    CIFP/LEBL.dat   SID/STAR/approach legs, one file per airport

This is published navigation structure, not the flight plan a crew filed:
it says which airways and procedures exist, not which one a given flight
was cleared on. The model has to infer that from origin, destination and
the track so far.
"""

from pathlib import Path

import numpy as np
import pandas as pd

navdata_directory = Path(__file__).resolve().parents[3] / "data" / "navdata"


def _data_lines(path):
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line == "99" or line.startswith(("I ", "A ")):
            continue
        if "Version - data cycle" in line:
            continue
        yield line


def load_fixes(directory=navdata_directory):
    """Waypoints from earth_fix.dat: ident, region, lat, lon."""
    rows = []
    for line in _data_lines(Path(directory) / "earth_fix.dat"):
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            rows.append((parts[2], parts[3], float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=["ident", "region", "lat", "lon"])


def load_navaids(directory=navdata_directory):
    """Navaids from earth_nav.dat, same columns as load_fixes."""
    rows = []
    for line in _data_lines(Path(directory) / "earth_nav.dat"):
        parts = line.split()
        if len(parts) < 9:
            continue
        try:
            rows.append((parts[7], parts[8], float(parts[1]), float(parts[2])))
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=["ident", "region", "lat", "lon"])


class _PointLookup:
    """Resolve a fix/navaid ident (+ region or airport) to coordinates."""

    def __init__(self, fixes, navaids):
        points = pd.concat([fixes, navaids], ignore_index=True)
        self.by_ident_region = {
            (row.ident, row.region): (row.lat, row.lon) for row in points.itertuples()
        }
        self.by_ident = {}
        for row in points.itertuples():
            self.by_ident.setdefault(row.ident, []).append((row.lat, row.lon))

    def __call__(self, ident, region="", airport=""):
        if not ident:
            return None
        for key in ((ident, region), (ident, airport)):
            if key in self.by_ident_region:
                return self.by_ident_region[key]
        candidates = self.by_ident.get(ident)
        return candidates[0] if candidates else None


def load_airway_segments(directory, lookup):
    """Airway segments from earth_awy.dat as point-to-point legs."""
    rows = []
    path = Path(directory) / "earth_awy.dat"
    if not path.exists():
        return rows
    for line in _data_lines(path):
        parts = line.split()
        if len(parts) < 11:
            continue
        start = lookup(parts[0], parts[1])
        end = lookup(parts[3], parts[4])
        if start is None or end is None:
            continue
        rows.append({
            "kind": "airway", "name": parts[-1], "airport": "",
            "lat1": start[0], "lon1": start[1], "lat2": end[0], "lon2": end[1],
        })
    return rows


def _parse_arinc_coordinate(text):
    """N41174900 / W154195977 style coordinate to decimal degrees."""
    text = text.strip()
    if len(text) < 5 or text[0] not in "NSEW":
        return None
    hemisphere, digits = text[0], text[1:]
    if not digits.isdigit():
        return None
    if hemisphere in "NS":
        degrees, minutes, seconds = int(digits[:2]), int(digits[2:4]), int(digits[4:6])
        hundredths = int(digits[6:8] or 0)
    else:
        degrees, minutes, seconds = int(digits[:3]), int(digits[3:5]), int(digits[5:7])
        hundredths = int(digits[7:9] or 0)
    value = degrees + minutes / 60 + (seconds + hundredths / 100) / 3600
    return -value if hemisphere in "SW" else value


def load_procedure_segments(directory, lookup, airports=None):
    """SID/STAR/approach legs from CIFP/<ICAO>.dat files.

    Consecutive fixes of one procedure transition become one segment each.
    Legs without a fix (heading/altitude terminators) are skipped, so a
    procedure is the polyline through its named fixes.
    """
    rows = []
    cifp = Path(directory) / "CIFP"
    if not cifp.exists():
        return rows
    files = sorted(cifp.glob("*.dat"))
    if airports is not None:
        wanted = {f"{airport}.dat" for airport in airports}
        files = [path for path in files if path.name in wanted]
    kind_by_code = {"SID": "sid", "STAR": "star", "APPCH": "approach"}
    for path in files:
        airport = path.stem
        runway_points = {}
        legs = {}
        for line in _data_lines(path):
            if ":" not in line:
                continue
            code, payload = line.split(":", 1)
            code = code.strip()
            fields = [field.strip() for field in payload.rstrip(";").split(",")]
            if code == "RWY" and fields:
                # Runway threshold coordinates sit after the first semicolon.
                extra = payload.split(";")
                if len(extra) > 1:
                    coords = extra[1].split(",")
                    if len(coords) >= 2:
                        lat = _parse_arinc_coordinate(coords[0])
                        lon = _parse_arinc_coordinate(coords[1])
                        if lat is not None and lon is not None:
                            runway_points[fields[0]] = (lat, lon)
                continue
            if code not in kind_by_code or len(fields) < 6:
                continue
            sequence, procedure, transition = fields[0], fields[2], fields[3]
            fix, region = fields[4], fields[5]
            point = runway_points.get(fix) or lookup(fix, region, airport)
            if point is None:
                continue
            key = (kind_by_code[code], procedure, transition)
            try:
                order = int(sequence)
            except ValueError:
                order = 0
            legs.setdefault(key, []).append((order, point))
        for (kind, procedure, transition), points in legs.items():
            points = [point for _, point in sorted(points)]
            for start, end in zip(points, points[1:]):
                if start == end:
                    continue
                rows.append({
                    "kind": kind, "name": procedure, "airport": airport,
                    "lat1": start[0], "lon1": start[1],
                    "lat2": end[0], "lon2": end[1],
                })
    return rows


def load_navigation_segments(directory=navdata_directory, airports=None, bbox=None):
    """All published segments (airways + SID/STAR/approach) as a DataFrame.

    bbox, when given, keeps only segments with an endpoint inside it, which
    is what makes the per-case nearest-segment search cheap.
    """
    directory = Path(directory)
    missing = [name for name in ("earth_fix.dat", "earth_awy.dat")
               if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing navigation data: " + ", ".join(missing) + f" in {directory}. "
            "Copy earth_fix.dat, earth_nav.dat, earth_awy.dat and the CIFP folder "
            "from X-Plane (Resources/default data/ or Custom Data/) into data/navdata/."
        )
    fixes = load_fixes(directory)
    navaids = load_navaids(directory) if (directory / "earth_nav.dat").exists() else fixes.iloc[0:0]
    lookup = _PointLookup(fixes, navaids)
    rows = load_airway_segments(directory, lookup)
    rows += load_procedure_segments(directory, lookup, airports=airports)
    segments = pd.DataFrame(rows)
    if segments.empty:
        return segments
    if bbox is not None:
        inside = (
            segments["lat1"].between(bbox["lat_min"], bbox["lat_max"])
            & segments["lon1"].between(bbox["lon_min"], bbox["lon_max"])
        ) | (
            segments["lat2"].between(bbox["lat_min"], bbox["lat_max"])
            & segments["lon2"].between(bbox["lon_min"], bbox["lon_max"])
        )
        segments = segments[inside].reset_index(drop=True)
    # Direction and length of each segment, for alignment features.
    lat1, lon1 = np.radians(segments["lat1"]), np.radians(segments["lon1"])
    lat2, lon2 = np.radians(segments["lat2"]), np.radians(segments["lon2"])
    dlon = lon2 - lon1
    bearing = np.degrees(np.arctan2(
        np.sin(dlon) * np.cos(lat2),
        np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon),
    )) % 360
    segments["bearing_deg"] = bearing
    segments["length_nm"] = 3440.065 * np.arccos(np.clip(
        np.sin(lat1) * np.sin(lat2) + np.cos(lat1) * np.cos(lat2) * np.cos(dlon), -1, 1))
    return segments
