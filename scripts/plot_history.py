"""Plot how the error changes from run to run, from results/experiments.csv."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
log = pd.read_csv(project_root / "results" / "experiments.csv")

log["run"] = log["timestamp_utc"] + "\n" + log["n_data_files"].astype(str) + " file(s)"
runs = list(dict.fromkeys(log.sort_values("timestamp_utc")["run"]))
position = {run: i for i, run in enumerate(runs)}

horizons = (5, 10, 20)
fig, axes = plt.subplots(2, len(horizons), figsize=(5 * len(horizons), 8), squeeze=False, sharex=True)
for column, horizon in enumerate(horizons):
    part = log[log["horizon_min"] == horizon]
    for row, (metric, title) in enumerate((("dist_median_nm", "median"), ("dist_p90_nm", "90th percentile"))):
        ax = axes[row][column]
        for name, group in part.groupby("experiment"):
            group = group.sort_values("timestamp_utc")
            ax.plot([position[r] for r in group["run"]], group[metric], "-o", label=name)
        ax.set_title(f"{horizon} min ahead: {title} error")
        ax.set_ylabel("Distance error (NM)")
        ax.grid(alpha=0.3)
        if row == 1:
            ax.set_xticks(range(len(runs)))
            ax.set_xticklabels(runs, fontsize=7, rotation=45, ha="right")
axes[0][0].legend(fontsize=8)
fig.tight_layout()
output_dir = project_root / "output"
output_dir.mkdir(exist_ok=True)
fig.savefig(output_dir / "history.png", dpi=130)
print("Saved:", output_dir / "history.png", "| runs:", len(runs))
