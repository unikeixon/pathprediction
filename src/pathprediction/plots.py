"""Plots that make the predictions visible: one flight, minute by minute."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from pathprediction.evaluation.baseline import apply_correction, to_ns
from pathprediction.evaluation.trend import simulate_trend
from pathprediction.models.residual import predict_corrections

colors = {"past": "#35566f", "truth": "#4f8a5b", "physics": "#8b9097", "ml": "#c4573a", "flight_plan": "#7a4fa3"}
land_color = "#c9d3da"
back_color = "#fbfaf7"

warnings.filterwarnings("ignore", message="Ignoring fixed x limits")


def build_flight_predictions(flight_rows, models, features, horizons, geod, physics_params=None,
                             flight_plan_models=None, flight_plan_features=None):
    """One row per (t0, horizon) with real, physics, base ML and, if given,
    flight plan ML positions and their errors."""
    pieces = []
    for horizon in horizons:
        rows = flight_rows[flight_rows["horizon_min"] == horizon]
        if rows.empty:
            continue
        physics = simulate_trend(rows, [horizon], geod, physics_params)[horizon]
        lat_phys, lon_phys = physics["lat"].to_numpy(), physics["lon"].to_numpy()
        alt_phys = physics["alt_baro_ft"].to_numpy()
        correction = predict_corrections(models, rows, features, horizon)
        lat_ml, lon_ml = apply_correction(
            rows, lat_phys, lon_phys, correction["along_nm"].to_numpy(), correction["cross_nm"].to_numpy(), geod
        )
        along_left = rows["along_nm"].to_numpy() - correction["along_nm"].to_numpy()
        cross_left = rows["cross_nm"].to_numpy() - correction["cross_nm"].to_numpy()
        if flight_plan_models is not None:
            fp_correction = predict_corrections(flight_plan_models, rows, flight_plan_features, horizon)
            lat_fp, lon_fp = apply_correction(
                rows, lat_phys, lon_phys,
                fp_correction["along_nm"].to_numpy(), fp_correction["cross_nm"].to_numpy(), geod,
            )
            fp_along_left = rows["along_nm"].to_numpy() - fp_correction["along_nm"].to_numpy()
            fp_cross_left = rows["cross_nm"].to_numpy() - fp_correction["cross_nm"].to_numpy()
            fp_columns = {
                "lat_fp": lat_fp, "lon_fp": lon_fp,
                "alt_fp": alt_phys + fp_correction["vert_ft"].to_numpy(),
                "dist_fp_nm": np.hypot(fp_along_left, fp_cross_left),
                "vert_fp_ft": rows["vert_ft"].to_numpy() - fp_correction["vert_ft"].to_numpy(),
            }
        else:
            fp_columns = {}
        pieces.append(pd.DataFrame({
            **fp_columns,
            "segment_id": rows["segment_id"].to_numpy(),
            "t0": rows["t0"].reset_index(drop=True),
            "horizon_min": horizon,
            "lat_phys": lat_phys, "lon_phys": lon_phys, "alt_phys": alt_phys,
            "lat_ml": lat_ml, "lon_ml": lon_ml, "alt_ml": alt_phys + correction["vert_ft"].to_numpy(),
            "lat_true": rows["lat_true"].to_numpy(), "lon_true": rows["lon_true"].to_numpy(),
            "alt_true": rows["alt_true_ft"].to_numpy(),
            "dist_phys_nm": rows["dist_nm"].to_numpy(),
            "dist_ml_nm": np.hypot(along_left, cross_left),
            "vert_phys_ft": rows["vert_ft"].to_numpy(),
            "vert_ml_ft": rows["vert_ft"].to_numpy() - correction["vert_ft"].to_numpy(),
        }))
    return pd.concat(pieces, ignore_index=True)


def _limits(values, pad_fraction=0.08, min_pad=0.05):
    low, high = np.nanmin(values), np.nanmax(values)
    pad = max((high - low) * pad_fraction, min_pad)
    return low - pad, high + pad


def _tidy(ax):
    ax.set_facecolor(back_color)
    ax.grid(color="#e4e2dc", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9a94")
    ax.tick_params(colors="#55554f", labelsize=8)


def animate_flight(flight, preds, airports, gif_path, png_path=None, title="", fps=3, coastline=None):
    """Replay one flight minute by minute, with the track, both predictions and their errors."""
    flight = flight.assign(time=to_ns(flight["time"])).sort_values("time")
    horizons = sorted(preds["horizon_min"].unique())
    last_h = horizons[-1]
    t0_list = sorted(preds.loc[preds["horizon_min"] == last_h, "t0"].unique())
    if not t0_list:
        t0_list = sorted(preds["t0"].unique())

    lat_lim = _limits(np.concatenate([flight["lat"], preds["lat_phys"], preds["lat_ml"]]))
    lon_lim = _limits(np.concatenate([flight["lon"], preds["lon_phys"], preds["lon_ml"]]))
    alt_lim = _limits(np.concatenate([flight["alt_baro_ft"], preds["alt_phys"], preds["alt_ml"]]), min_pad=500)
    err_max = float(preds[["dist_phys_nm", "dist_ml_nm"]].max().max()) * 1.1
    in_view = airports[
        airports["latitude_deg"].between(*lat_lim) & airports["longitude_deg"].between(*lon_lim)
    ]

    fig = plt.figure(figsize=(12.5, 6.2), facecolor="white")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], hspace=0.38, wspace=0.18)
    ax_map = fig.add_subplot(grid[:, 0])
    ax_alt = fig.add_subplot(grid[0, 1])
    ax_err = fig.add_subplot(grid[1, 1])

    def draw(k):
        t0 = t0_list[k]
        now = preds[preds["t0"] == t0].sort_values("horizon_min")
        past = flight[flight["time"] <= t0]
        future = flight[(flight["time"] >= t0) & (flight["time"] <= t0 + pd.Timedelta(minutes=last_h))]
        here = past.iloc[-1]
        for ax in (ax_map, ax_alt, ax_err):
            ax.clear()
            _tidy(ax)

        for line in coastline or []:
            ax_map.plot([p[0] for p in line], [p[1] for p in line], color=land_color, lw=1, zorder=1)
        ax_map.plot(flight["lon"], flight["lat"], color="#dcdad3", lw=1, zorder=1)
        ax_map.plot(past["lon"], past["lat"], color=colors["past"], lw=1.8, label="Past", zorder=3)
        ax_map.plot(future["lon"], future["lat"], color=colors["truth"], lw=1.8, label="Real", zorder=3)
        for name, label, lat_col, lon_col in (
            ("physics", "Physics", "lat_phys", "lon_phys"), ("ml", "ML", "lat_ml", "lon_ml"),
        ):
            ax_map.plot([here["lon"], *now[lon_col]], [here["lat"], *now[lat_col]], "--o",
                        color=colors[name], ms=3.5, lw=1.3, label=label, zorder=4)
        ax_map.scatter([here["lon"]], [here["lat"]], color="#222222", s=30, zorder=5)
        ax_map.scatter(in_view["longitude_deg"], in_view["latitude_deg"], marker="^", color="#555555", s=18, zorder=2)
        for row in in_view.itertuples():
            ax_map.annotate(row.ident, (row.longitude_deg, row.latitude_deg), fontsize=7, color="#55554f",
                            xytext=(3, 3), textcoords="offset points")
        ax_map.set_xlim(*lon_lim)
        ax_map.set_ylim(*lat_lim)
        ax_map.set_aspect(1 / np.cos(np.radians(np.mean(lat_lim))), adjustable="datalim")
        ax_map.set_xlabel("Longitude (deg)", fontsize=9)
        ax_map.set_ylabel("Latitude (deg)", fontsize=9)
        ax_map.legend(loc="lower left", fontsize=8, frameon=False, ncol=2)

        minutes = lambda part: (part["time"] - t0).dt.total_seconds() / 60
        ax_alt.plot(minutes(past), past["alt_baro_ft"], color=colors["past"], lw=1.8)
        ax_alt.plot(minutes(future), future["alt_baro_ft"], color=colors["truth"], lw=1.8)
        for name, col in (("physics", "alt_phys"), ("ml", "alt_ml")):
            ax_alt.plot([0, *now["horizon_min"]], [here["alt_baro_ft"], *now[col]], "--o",
                        color=colors[name], ms=3.5, lw=1.3)
        ax_alt.axvline(0, color="#9a9a94", lw=0.8)
        ax_alt.set_xlim(-10, last_h + 1)
        ax_alt.set_ylim(*alt_lim)
        ax_alt.set_xlabel("Minutes from now", fontsize=9)
        ax_alt.set_ylabel("Altitude (ft)", fontsize=9)

        x = np.arange(len(now))
        ax_err.bar(x - 0.19, now["dist_phys_nm"], 0.36, color=colors["physics"], label="Physics")
        ax_err.bar(x + 0.19, now["dist_ml_nm"], 0.36, color=colors["ml"], label="ML")
        ax_err.set_xticks(x)
        ax_err.set_xticklabels([f"{int(h)} min" for h in now["horizon_min"]])
        ax_err.set_ylim(0, err_max)
        ax_err.set_ylabel("Position error (NM)", fontsize=9)
        ax_err.legend(fontsize=8, loc="upper left", frameon=False)

        fig.suptitle(f"{title}  \u00b7  {pd.Timestamp(t0):%H:%M} UTC", x=0.06, ha="left", fontsize=12, color="#2b2b28")

    animation = FuncAnimation(fig, draw, frames=len(t0_list), interval=1000 / fps)
    animation.save(gif_path, writer=PillowWriter(fps=fps), dpi=80)

    if png_path is not None:
        at_last = preds[preds["horizon_min"] == last_h].set_index("t0")["dist_phys_nm"]
        worst = [i for i, t in enumerate(t0_list) if t == at_last.idxmax()]
        draw(worst[0] if worst else 0)
        fig.savefig(png_path, dpi=130)
    plt.close(fig)
