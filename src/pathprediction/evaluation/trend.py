"""Physics baseline with trends: turn, acceleration and vertical rate fade out over time."""

import numpy as np
import pandas as pd

from pathprediction.evaluation.baseline import (
    knots_to_ms, state_columns, truth_columns, compute_errors, flight_phase, get_geod, to_ns,
)

trend_lag_s = 120
integration_step_s = 10

# Time constants in minutes: how fast each trend fades
default_params = {"tau_turn": 3.0, "tau_acc": 4.0, "tau_vert": 5.0}
# Straight flight horizontally (tiny constants switch turn and speed trends off), vertical trend kept
hybrid_params = {"tau_turn": 1e-6, "tau_acc": 1e-6, "tau_vert": 16.0}
limits = {"gs_min": 60.0, "gs_max": 650.0, "alt_min": 0.0, "alt_max": 45000.0}

tune_grid = {
    "tau_turn": [1.0, 2.0, 3.0, 5.0, 10.0, 1e6],
    "tau_acc": [1.0, 2.0, 4.0, 8.0, 1e6],
    "tau_vert": [1.0, 2.0, 4.0, 8.0, 16.0],
}


def _wrap180(angle):
    return (angle + 180) % 360 - 180


def case_state(cases, tracks, geod, lag_s=trend_lag_s):
    """State at t0 of each case plus its turn rate and acceleration."""
    tracks = tracks.assign(time=to_ns(tracks["time"]))
    out = cases.assign(t0=to_ns(cases["t0"]))
    now = tracks[["segment_id", "time"] + state_columns].rename(columns={"time": "t0"})
    out = out.merge(now, on=["segment_id", "t0"], how="left")

    past = tracks[["segment_id", "time", "lat", "lon", "gs_kt", "track_deg"]].rename(columns={
        "time": "t_past", "lat": "lat_past", "lon": "lon_past", "gs_kt": "gs_past", "track_deg": "track_past",
    })
    out["t_past"] = out["t0"] - pd.Timedelta(seconds=lag_s)
    out = out.merge(past, on=["segment_id", "t_past"], how="left")

    # A geodesic bends by itself (meridians converge): only the extra turn counts
    valid = out[["lat", "lon", "lat_past", "lon_past"]].notna().all(axis=1).to_numpy()
    natural = np.full(len(out), np.nan)
    if valid.any():
        forward, back, _ = geod.inv(
            out.loc[valid, "lon_past"].to_numpy(), out.loc[valid, "lat_past"].to_numpy(),
            out.loc[valid, "lon"].to_numpy(), out.loc[valid, "lat"].to_numpy(),
        )
        natural[valid] = _wrap180(back + 180 - forward)

    minutes = lag_s / 60
    measured = _wrap180(out["track_deg"] - out["track_past"])
    out["turn_deg_per_min"] = _wrap180(measured - natural) / minutes
    out["accel_kt_per_min"] = (out["gs_kt"] - out["gs_past"]) / minutes
    return out.drop(columns=["t_past", "lat_past", "lon_past", "gs_past", "track_past"])


def simulate_trend(state, horizons_min, geod, params=None, step_s=integration_step_s):
    """Fly each case forward in small steps; returns {horizon: DataFrame of lat, lon, alt}."""
    tau = {**default_params, **(params or {})}
    lon = state["lon"].to_numpy(float).copy()
    lat = state["lat"].to_numpy(float).copy()
    heading = state["track_deg"].to_numpy(float).copy()
    speed0 = state["gs_kt"].to_numpy(float)
    turn0 = state["turn_deg_per_min"].to_numpy(float)
    accel0 = state["accel_kt_per_min"].to_numpy(float)
    vrate0 = state["vrate_fpm"].to_numpy(float)
    alt0 = state["alt_baro_ft"].to_numpy(float)

    record_at = {int(round(horizon * 60 / step_s)): horizon for horizon in horizons_min}
    predictions = {}
    for step in range(1, max(record_at) + 1):
        t = step * step_s / 60
        t_mid = t - step_s / 120
        speed = np.clip(speed0 - accel0 * tau["tau_acc"] * np.expm1(-t_mid / tau["tau_acc"]),
                        limits["gs_min"], limits["gs_max"])
        turn = turn0 * np.exp(-t_mid / tau["tau_turn"]) * (step_s / 60)
        lon, lat, back_azimuth = geod.fwd(lon, lat, (heading + turn / 2) % 360, speed * knots_to_ms * step_s)
        heading = (back_azimuth + 180 + turn / 2) % 360
        if step in record_at:
            alt = np.clip(alt0 - vrate0 * tau["tau_vert"] * np.expm1(-t / tau["tau_vert"]),
                          limits["alt_min"], limits["alt_max"])
            predictions[record_at[step]] = pd.DataFrame(
                {"lat": lat.copy(), "lon": lon.copy(), "alt_baro_ft": alt}, index=state.index
            )
    return predictions


def evaluate_trend(cases, tracks, horizons_min, geod=None, params=None):
    """Same output as evaluate_baseline, with the trend model."""
    geod = geod or get_geod()
    state = case_state(cases, tracks, geod)
    state = state.dropna(subset=state_columns + ["turn_deg_per_min", "accel_kt_per_min"]).reset_index(drop=True)
    predicted = simulate_trend(state, horizons_min, geod, params)

    tracks = tracks.assign(time=to_ns(tracks["time"]))
    future = tracks[["segment_id", "time", "lat", "lon", "alt_baro_ft"]].rename(
        columns={"time": "t_future", "lat": "lat_true", "lon": "lon_true", "alt_baro_ft": "alt_true_ft"}
    )
    results = []
    for horizon in horizons_min:
        rows = state[state[f"has_{horizon}min"]].reset_index().rename(columns={"index": "row_id"})
        rows["t_future"] = rows["t0"] + pd.Timedelta(minutes=horizon)
        rows = rows.merge(future, on=["segment_id", "t_future"], how="left").dropna(subset=truth_columns)
        pred = predicted[horizon].iloc[rows["row_id"].to_numpy()]
        errors = compute_errors(rows, pred["lat"].to_numpy(), pred["lon"].to_numpy(), pred["alt_baro_ft"].to_numpy(), geod)
        out = rows[["segment_id", "icao", "t0"] + state_columns + truth_columns].copy()
        out["horizon_min"] = horizon
        out["phase"] = flight_phase(out["vrate_fpm"])
        results.append(pd.concat([out, errors], axis=1))
    return pd.concat(results, ignore_index=True)


def tune_trend(cases, tracks, geod=None, horizons_min=(5, 10, 20), grid=None, rounds=2):
    """Coordinate search of the time constants on the given cases (training aircraft only)."""
    geod = geod or get_geod()
    grid = grid or tune_grid
    params = dict(default_params)
    for _ in range(rounds):
        for name, values in grid.items():
            scores = {}
            for value in values:
                errors = evaluate_trend(cases, tracks, horizons_min, geod, {**params, name: value})
                if name == "tau_vert":
                    scores[value] = float(errors["vert_ft"].abs().mean())
                else:
                    scores[value] = float(errors.groupby("horizon_min")["dist_nm"].median().mean())
            params[name] = min(scores, key=scores.get)
    return params
