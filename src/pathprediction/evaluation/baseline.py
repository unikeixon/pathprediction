"""Physics baselines: predict from the current state and measure the error."""

import numpy as np
import pandas as pd

knots_to_ms = 1852 / 3600
meters_per_nm = 1852.0

state_columns = ["lat", "lon", "alt_baro_ft", "gs_kt", "track_deg", "vrate_fpm"]
truth_columns = ["lat_true", "lon_true", "alt_true_ft"]


def get_geod():
    """WGS84 ellipsoid."""
    from pyproj import Geod
    return Geod(ellps="WGS84")


def to_ns(series):
    """Same time resolution everywhere, so tables can be merged on time."""
    return series.astype("datetime64[ns, UTC]")


def attach_state_and_truth(cases, tracks, horizon_min):
    """Add the state at t0 and the true position at t0 + horizon to the valid cases."""
    tracks = tracks.assign(time=to_ns(tracks["time"]))
    chosen = cases.loc[cases[f"has_{horizon_min}min"], ["segment_id", "icao", "t0"]]
    chosen = chosen.assign(t0=to_ns(chosen["t0"]))

    now = tracks[["segment_id", "time"] + state_columns].rename(columns={"time": "t0"})
    merged = chosen.merge(now, on=["segment_id", "t0"], how="left")

    merged["t_future"] = merged["t0"] + pd.Timedelta(minutes=horizon_min)
    future = tracks[["segment_id", "time", "lat", "lon", "alt_baro_ft"]].rename(
        columns={"time": "t_future", "lat": "lat_true", "lon": "lon_true", "alt_baro_ft": "alt_true_ft"}
    )
    return merged.merge(future, on=["segment_id", "t_future"], how="left")


def predict_constant_velocity(state, horizon_min, geod, use_vertical_rate=False):
    """Constant speed and track; altitude constant or following the current vertical rate."""
    distance_m = state["gs_kt"].to_numpy() * knots_to_ms * horizon_min * 60
    lon_pred, lat_pred, _ = geod.fwd(
        state["lon"].to_numpy(), state["lat"].to_numpy(), state["track_deg"].to_numpy(), distance_m
    )
    alt_pred = state["alt_baro_ft"].to_numpy()
    if use_vertical_rate:
        alt_pred = alt_pred + state["vrate_fpm"].to_numpy() * horizon_min
    return lat_pred, lon_pred, alt_pred


def compute_errors(state, lat_pred, lon_pred, alt_pred, geod):
    """Real minus predicted position, along and across the track at t0 (cross > 0 is right)."""
    azimuth, _, distance_m = geod.inv(lon_pred, lat_pred, state["lon_true"].to_numpy(), state["lat_true"].to_numpy())
    east = distance_m * np.sin(np.radians(azimuth))
    north = distance_m * np.cos(np.radians(azimuth))
    theta = np.radians(state["track_deg"].to_numpy())
    return pd.DataFrame({
        "along_nm": (east * np.sin(theta) + north * np.cos(theta)) / meters_per_nm,
        "cross_nm": (east * np.cos(theta) - north * np.sin(theta)) / meters_per_nm,
        "dist_nm": distance_m / meters_per_nm,
        "vert_ft": state["alt_true_ft"].to_numpy() - alt_pred,
    }, index=state.index)


def apply_correction(state, lat_pred, lon_pred, along_nm, cross_nm, geod):
    """Shift a prediction by (along, cross) NM; the inverse of compute_errors."""
    theta = np.radians(state["track_deg"].to_numpy())
    east = along_nm * np.sin(theta) + cross_nm * np.cos(theta)
    north = along_nm * np.cos(theta) - cross_nm * np.sin(theta)
    azimuth = np.degrees(np.arctan2(east, north))
    distance_m = np.hypot(east, north) * meters_per_nm
    lon_new, lat_new, _ = geod.fwd(lon_pred, lat_pred, azimuth, distance_m)
    return lat_new, lon_new


def flight_phase(vrate):
    """Climb, descent or level from the vertical rate in ft/min."""
    return np.select([vrate > 500, vrate < -500], ["climb", "descent"], default="level")


def evaluate_baseline(cases, tracks, horizons_min, geod=None, use_vertical_rate=False):
    """One row per (case, horizon) with the baseline errors."""
    geod = geod or get_geod()
    needed = state_columns + truth_columns
    results = []
    for horizon in horizons_min:
        state = attach_state_and_truth(cases, tracks, horizon).dropna(subset=needed)
        lat_pred, lon_pred, alt_pred = predict_constant_velocity(state, horizon, geod, use_vertical_rate)
        errors = compute_errors(state, lat_pred, lon_pred, alt_pred, geod)
        out = state[["segment_id", "icao", "t0"] + state_columns + truth_columns].copy()
        out["horizon_min"] = horizon
        out["phase"] = flight_phase(out["vrate_fpm"])
        results.append(pd.concat([out, errors], axis=1))
    return pd.concat(results, ignore_index=True)


def summarize(errors, by=("horizon_min",)):
    """Distance error (median, p90, RMSE) and mean absolute errors."""
    grouped = errors.groupby(list(by), observed=True)
    return pd.DataFrame({
        "cases": grouped.size(),
        "dist_median_nm": grouped["dist_nm"].median(),
        "dist_p90_nm": grouped["dist_nm"].quantile(0.9),
        "dist_rmse_nm": grouped["dist_nm"].agg(lambda x: float(np.sqrt((x ** 2).mean()))),
        "along_mae_nm": grouped["along_nm"].agg(lambda x: x.abs().mean()),
        "cross_mae_nm": grouped["cross_nm"].agg(lambda x: x.abs().mean()),
        "vert_mae_ft": grouped["vert_ft"].agg(lambda x: x.abs().mean()),
    }).round(2)
