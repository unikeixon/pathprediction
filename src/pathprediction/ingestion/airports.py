"""Download OurAirports data and select the airports and runways of a zone."""

import datetime
import urllib.request
from pathlib import Path

import pandas as pd

data_directory = Path(__file__).resolve().parents[3] / "data"

download_urls = {
    "airports.csv": "https://davidmegginson.github.io/ourairports-data/airports.csv",
    "runways.csv": "https://davidmegginson.github.io/ourairports-data/runways.csv",
}

# Catalonia, Balearic Islands, Valencian Community
default_regions = ("ES-CT", "ES-IB", "ES-VC")

# Spanish aerodrome codes
default_ident_pattern = r"^LE[A-Z]{2}$"

airport_types = ("large_airport", "medium_airport")

airport_columns = [
    "ident", "name", "type", "iso_region", "municipality",
    "latitude_deg", "longitude_deg", "elevation_ft",
]

runway_columns = [
    "airport_ident", "length_ft", "surface", "closed",
    "le_ident", "le_latitude_deg", "le_longitude_deg", "le_heading_degT",
    "he_ident", "he_latitude_deg", "he_longitude_deg", "he_heading_degT",
]

runway_endpoint_columns = [
    "le_latitude_deg", "le_longitude_deg",
    "he_latitude_deg", "he_longitude_deg",
]


def download_airports():
    """Download airports.csv and runways.csv into data/."""
    data_directory.mkdir(exist_ok=True)
    today = datetime.date.today().isoformat()
    lines = []
    for filename, url in download_urls.items():
        urllib.request.urlretrieve(url, data_directory / filename)
        lines.append(f"{filename}\t{url}\tdownloaded {today}")
    (data_directory / "sources_airports.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_zone_airports(
    regions=default_regions,
    country="ES",
    ident_pattern=default_ident_pattern,
):
    """Return (airports, runways) DataFrames for the given regions."""
    airports = pd.read_csv(data_directory / "airports.csv", low_memory=False)
    runways = pd.read_csv(data_directory / "runways.csv", low_memory=False)

    in_zone = (airports["iso_country"] == country) & airports["iso_region"].isin(regions)
    has_official_code = airports["ident"].str.match(ident_pattern, na=False)
    is_airport = airports["type"].isin(airport_types)

    selected = airports[in_zone & has_official_code & is_airport]
    selected = selected[airport_columns].sort_values(["iso_region", "ident"])

    zone_runways = runways[runways["airport_ident"].isin(selected["ident"])]
    zone_runways = zone_runways[runway_columns].sort_values("airport_ident")

    return selected.reset_index(drop=True), zone_runways.reset_index(drop=True)


def print_summary(airports, runways):
    """Print counts to check the selection."""
    print("Airports:", len(airports))
    print(airports["iso_region"].value_counts().sort_index().to_string())
    print("Runways:", len(runways))
    print("Closed runways:", int((runways["closed"] == 1).sum()))
    print("Runways without endpoint coordinates:",
          int(runways[runway_endpoint_columns].isna().any(axis=1).sum()))
    without_runways = sorted(set(airports["ident"]) - set(runways["airport_ident"]))
    print("Airports without runways:", without_runways)


if __name__ == "__main__":
    zone_airports, zone_runways = load_zone_airports()
    print_summary(zone_airports, zone_runways)
