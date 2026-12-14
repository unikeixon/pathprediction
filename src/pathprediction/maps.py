"""Interactive map of the zone's airports and runways."""

from pathlib import Path

import plotly.graph_objects as go

from pathprediction.ingestion.airports import load_zone_airports, runway_endpoint_columns

output_directory = Path(__file__).resolve().parents[2] / "output"

margin_deg = 1.5


def build_zone_map(airports, runways):
    """Plotly figure with the airports and their runways."""
    figure = go.Figure()

    for closed, color, label in [(0, "#b5472f", "Open runway"), (1, "#9a9a94", "Closed runway")]:
        subset = runways[runways["closed"] == closed].dropna(subset=runway_endpoint_columns)
        lats, lons = [], []
        for row in subset.itertuples():
            lats += [row.le_latitude_deg, row.he_latitude_deg, None]
            lons += [row.le_longitude_deg, row.he_longitude_deg, None]
        figure.add_trace(go.Scattergeo(
            lat=lats, lon=lons, mode="lines",
            line=dict(width=4, color=color), name=label, hoverinfo="skip",
        ))

    figure.add_trace(go.Scattergeo(
        lat=airports["latitude_deg"], lon=airports["longitude_deg"],
        mode="markers+text", text=airports["ident"], textposition="top right",
        textfont=dict(size=10, color="#3d3d38"),
        marker=dict(size=7, color="#35566f"), name="Airports",
        hovertext=airports["name"], hoverinfo="text",
    ))

    lat_min, lat_max = airports["latitude_deg"].min(), airports["latitude_deg"].max()
    lon_min, lon_max = airports["longitude_deg"].min(), airports["longitude_deg"].max()
    figure.update_geos(
        projection_type="mercator",
        resolution=50,
        lataxis_range=[float(lat_min - margin_deg), float(lat_max + margin_deg)],
        lonaxis_range=[float(lon_min - margin_deg), float(lon_max + margin_deg)],
        showland=True, landcolor="#f4f2ec",
        showocean=True, oceancolor="#dfe8ee",
        showcoastlines=True, coastlinecolor="#9fb0bb",
        showcountries=True, countrycolor="#c9c6bd",
    )
    figure.update_layout(margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#fbfaf7")
    return figure


if __name__ == "__main__":
    zone_airports, zone_runways = load_zone_airports()
    zone_figure = build_zone_map(zone_airports, zone_runways)
    output_directory.mkdir(exist_ok=True)
    zone_figure.write_html(output_directory / "zone_map.html", config={"scrollZoom": True})
