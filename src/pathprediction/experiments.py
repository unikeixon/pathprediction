"""Results log: every experiment appends to the same Excel workbook.

results/experiments.xlsx is the single place to compare runs. Console output
stays minimal; the numbers live here, one row per experiment, split, subset
and horizon.
"""

import datetime
import subprocess
from pathlib import Path

import pandas as pd

results_directory = Path(__file__).resolve().parents[2] / "results"
log_path = results_directory / "experiments.xlsx"
legacy_csv_path = results_directory / "experiments.csv"

log_fields = [
    "timestamp_utc", "git_commit", "experiment", "split", "subset",
    "n_data_files", "data_files", "n_train_aircraft", "n_test_aircraft",
    "horizon_min", "cases", "dist_median_nm", "dist_p90_nm",
    "dist_rmse_nm", "vert_mae_ft", "notes",
]


def _git_state():
    """Short commit hash, with +uncommitted if the working tree has changes."""
    root = results_directory.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=root, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, cwd=root, check=True).stdout.strip()
        return commit + ("+uncommitted" if dirty else "")
    except Exception:
        return "unknown"


def _existing_log():
    if log_path.exists():
        return pd.read_excel(log_path)
    if legacy_csv_path.exists():
        # First run after the switch: carry the old CSV history into the workbook.
        return pd.read_csv(legacy_csv_path)
    return pd.DataFrame(columns=log_fields)


def log_experiment(experiment, summary, data_files, n_train_aircraft, n_test_aircraft,
                   notes="", split="test", subset="all"):
    """Append one row per horizon of `summary` to results/experiments.xlsx."""
    results_directory.mkdir(exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
    commit = _git_state()
    rows = pd.DataFrame({
        "timestamp_utc": stamp,
        "git_commit": commit,
        "experiment": experiment,
        "split": split,
        "subset": subset,
        "n_data_files": len(data_files),
        "data_files": ";".join(data_files),
        "n_train_aircraft": n_train_aircraft,
        "n_test_aircraft": n_test_aircraft,
        "horizon_min": [int(horizon) for horizon in summary.index],
        "cases": summary["cases"].astype(int).to_numpy(),
        "dist_median_nm": summary["dist_median_nm"].to_numpy(),
        "dist_p90_nm": summary["dist_p90_nm"].to_numpy(),
        "dist_rmse_nm": summary["dist_rmse_nm"].to_numpy(),
        "vert_mae_ft": summary["vert_mae_ft"].to_numpy(),
        "notes": notes,
    })
    log = pd.concat([_existing_log(), rows], ignore_index=True)
    log = log.reindex(columns=log_fields)
    log.to_excel(log_path, index=False)
    return log_path
