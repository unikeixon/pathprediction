"""Prediction cases: when we predict and how far ahead."""

import numpy as np
import pandas as pd

forecast_horizons = (1, 2, 5, 10, 15, 20)  # minutes
case_every_s = 60
history_s = 120  # past needed before the first case

epoch = pd.Timestamp("1970-01-01", tz="UTC")


def build_cases(tracks, horizons_min=forecast_horizons, every_s=case_every_s, history_seconds=history_s):
    """One row per case, with has_<h>min flags telling if the real future exists."""
    seconds = (tracks["time"] - epoch).dt.total_seconds()
    bounds = seconds.groupby(tracks["segment_id"]).agg(["min", "max"])
    icao = tracks.groupby("segment_id")["icao"].first()

    pieces = []
    for segment_id, t_start, t_end in zip(bounds.index, bounds["min"], bounds["max"]):
        first = np.ceil((t_start + history_seconds) / every_s) * every_s
        t0 = np.arange(first, t_end + 1, every_s)
        if len(t0) == 0:
            continue
        pieces.append(pd.DataFrame({
            "segment_id": segment_id, "icao": icao[segment_id], "t0_s": t0, "t_end_s": t_end,
        }))
    cases = pd.concat(pieces, ignore_index=True)

    for horizon in horizons_min:
        cases[f"has_{horizon}min"] = cases["t0_s"] + horizon * 60 <= cases["t_end_s"]
    cases["t0"] = pd.to_datetime(cases["t0_s"], unit="s", utc=True)
    return cases.drop(columns=["t0_s", "t_end_s"])
