"""Learning model that predicts the error of the physics baseline."""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pathprediction.evaluation.baseline import to_ns

targets = ["along_nm", "cross_nm", "vert_ft"]

kinematic_features = [
    "alt_baro_ft", "gs_kt", "vrate_fpm", "track_sin", "track_cos",
    "turn_deg_per_min", "accel_kt_per_min", "dalt_ft_per_min",
]
position_features = ["lat", "lon"]

history_lag_s = 120


def add_features(errors, tracks):
    """Add the model inputs: state now and change over the last 2 min."""
    tracks = tracks.assign(time=to_ns(tracks["time"]))
    past = tracks[["segment_id", "time", "gs_kt", "track_deg", "alt_baro_ft"]].rename(columns={
        "time": "t_past", "gs_kt": "gs_past", "track_deg": "track_past", "alt_baro_ft": "alt_past",
    })
    out = errors.assign(t0=to_ns(errors["t0"]))
    out["t_past"] = out["t0"] - pd.Timedelta(seconds=history_lag_s)
    out = out.merge(past, on=["segment_id", "t_past"], how="left").drop(columns="t_past")

    minutes = history_lag_s / 60
    out["track_sin"] = np.sin(np.radians(out["track_deg"]))
    out["track_cos"] = np.cos(np.radians(out["track_deg"]))
    out["turn_deg_per_min"] = (((out["track_deg"] - out["track_past"]) + 180) % 360 - 180) / minutes
    out["accel_kt_per_min"] = (out["gs_kt"] - out["gs_past"]) / minutes
    out["dalt_ft_per_min"] = (out["alt_baro_ft"] - out["alt_past"]) / minutes
    return out


def _new_model(max_iter):
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=max_iter, learning_rate=0.1, random_state=0
    )


def fit_predict(train, test, features, max_iter=200):
    """Fit one model per target on train (one horizon) and predict test."""
    predicted = {}
    for target in targets:
        model = _new_model(max_iter)
        model.fit(train[features], train[target])
        predicted[target] = model.predict(test[features])
    return pd.DataFrame(predicted, index=test.index)


def corrected_errors(test, predicted):
    """Errors left after adding the learned correction."""
    along = test["along_nm"] - predicted["along_nm"]
    cross = test["cross_nm"] - predicted["cross_nm"]
    return pd.DataFrame({
        "horizon_min": test["horizon_min"],
        "phase": test["phase"],
        "along_nm": along,
        "cross_nm": cross,
        "dist_nm": np.hypot(along, cross),
        "vert_ft": test["vert_ft"] - predicted["vert_ft"],
    })


def train_models(train, features, horizons, max_iter=200):
    """One model per (horizon, target), in a dictionary."""
    models = {}
    for horizon in horizons:
        rows = train[train["horizon_min"] == horizon]
        for target in targets:
            model = _new_model(max_iter)
            model.fit(rows[features], rows[target])
            models[(horizon, target)] = model
    return models


def predict_corrections(models, rows, features, horizon):
    """Predicted baseline error (along, cross, vertical) at one horizon."""
    return pd.DataFrame(
        {target: models[(horizon, target)].predict(rows[features]) for target in targets},
        index=rows.index,
    )


def save_models(models, features, path):
    """Save the trained models."""
    joblib.dump({"models": models, "features": features}, path)


def load_models(path):
    """Return (models, features) saved with save_models."""
    bundle = joblib.load(path)
    return bundle["models"], bundle["features"]
