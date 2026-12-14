"""Log of results, so every change can be compared with the previous ones."""

import csv
import datetime
import subprocess
from pathlib import Path

log_path = Path(__file__).resolve().parents[2] / "results" / "experiments.csv"

log_fields = [
    "timestamp_utc", "git_commit", "experiment", "n_data_files", "data_files",
    "n_train_aircraft", "n_test_aircraft", "horizon_min", "cases",
    "dist_median_nm", "dist_p90_nm", "dist_rmse_nm", "vert_mae_ft", "notes",
]


def _git_state():
    """Short commit hash, with +uncommitted if the working tree has changes."""
    root = log_path.parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=root, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, cwd=root, check=True).stdout.strip()
        return commit + ("+uncommitted" if dirty else "")
    except Exception:
        return "unknown"


def log_experiment(experiment, summary, data_files, n_train_aircraft, n_test_aircraft, notes=""):
    """Append one row per horizon of `summary` to the results log."""
    log_path.parent.mkdir(exist_ok=True)
    is_new = not log_path.exists()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
    commit = _git_state()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=log_fields)
        if is_new:
            writer.writeheader()
        for horizon, row in summary.iterrows():
            writer.writerow({
                "timestamp_utc": stamp, "git_commit": commit, "experiment": experiment,
                "n_data_files": len(data_files), "data_files": ";".join(data_files),
                "n_train_aircraft": n_train_aircraft, "n_test_aircraft": n_test_aircraft,
                "horizon_min": int(horizon), "cases": int(row["cases"]),
                "dist_median_nm": row["dist_median_nm"], "dist_p90_nm": row["dist_p90_nm"],
                "dist_rmse_nm": row["dist_rmse_nm"], "vert_mae_ft": row["vert_mae_ft"], "notes": notes,
            })
