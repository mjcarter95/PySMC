"""Plot the recycling comparison: MSE of the recycled estimates for each sampler and scheme.

Reads the CSV summaries written by ``comparisons/create_hyperparameter_summaries.py``. For every
model and (number of particles, number of iterations) in the summary directory, it writes to
the plot directory (same layout):

- ``recycling_mse.png``: one row per sampler, columns for the MSE of the recycled mean and of
  the recycled SD against the gold standard, one line per recycling scheme (median over runs,
  shaded between the 10% and 90% quantiles: the MSE is skewed, so a mean +/- SD band would
  run below zero on the log axis), solid when every iteration is recycled and dashed with
  change-point selection;
- ``final_iteration.csv``: the same at the final iteration (median, quantiles, and the Monte
  Carlo mean and SD), with the mean run time.

Pass the same ``--mse-sd`` flag used for the summaries, so the ``*_mse_var.csv`` files are read
as SDs if they hold them, or square-rooted if they hold variances.

    python ../create_hyperparameter_summaries.py --results-dir results
    python create_plots.py
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sample_stan_model import ITERATION_SELECTIONS, RECYCLING_SCHEMES, SAMPLERS

sns.set_style("whitegrid")

PAPER_DIR = Path(__file__).resolve().parent
COLOURS = dict(zip(RECYCLING_SCHEMES, sns.color_palette("colorblind"), strict=False))
LINESTYLES = {"": "-", "_cp": "--"}
QUANTITIES = [
    ("recycled_mean", "MSE of the recycled mean"),
    ("recycled_sd", "MSE of the recycled SD"),
]


def configurations():
    """(scheme, name suffix) of every recycling configuration, as in sample_stan_model.py."""
    return [
        (scheme, suffix)
        for scheme in RECYCLING_SCHEMES
        for suffix, selection in ITERATION_SELECTIONS.items()
        if not (scheme == "none" and selection != "all")
    ]


def load_mse(config_dir, quantity, mse_sd):
    """MSE over runs at each iteration, or None if missing: a dict of arrays with the median,
    10% and 90% quantiles ("median", "q10", "q90") and the Monte Carlo mean and SD."""
    csv_dir = config_dir / "csv"
    names = {
        "median": "median",
        "q10": "q10",
        "q90": "q90",
        "mean": "mean",
        "sd": "var",
    }
    paths = {key: csv_dir / f"{quantity}_mse_{name}.csv" for key, name in names.items()}
    if not paths["mean"].is_file():
        return None
    if not paths["median"].is_file():
        raise FileNotFoundError(
            f"{paths['median']} not found: re-run create_hyperparameter_summaries.py with "
            "--overwrite to write the MSE quantiles."
        )
    mse = {key: np.loadtxt(path, delimiter=",", ndmin=1) for key, path in paths.items()}
    if not mse_sd:
        mse["sd"] = np.sqrt(mse["sd"])
    return mse


def plot_group(group_dir, plot_dir, mse_sd):
    """Figure and final-iteration table for one model at one (N, K)."""
    fig, axs = plt.subplots(
        len(SAMPLERS), len(QUANTITIES), figsize=(14, 4.5 * len(SAMPLERS)), squeeze=False
    )
    rows = []
    for row, sampler in enumerate(SAMPLERS):
        for col, (quantity, title) in enumerate(QUANTITIES):
            ax = axs[row, col]
            lows, highs = [], []
            for scheme, suffix in configurations():
                config_dir = group_dir / f"{sampler}_{scheme}{suffix}"
                mse = load_mse(config_dir, quantity, mse_sd)
                if mse is None:
                    continue
                iterations = np.arange(len(mse["median"]))
                colour = COLOURS[scheme]
                ax.plot(
                    iterations,
                    mse["median"],
                    color=colour,
                    linestyle=LINESTYLES[suffix],
                    label=scheme + (" (change point)" if suffix else ""),
                )
                ax.fill_between(iterations, mse["q10"], mse["q90"], color=colour, alpha=0.12)
                lows.append(np.min(mse["q10"]))
                highs.append(np.max(mse["q90"]))
            ax.set_yscale("log")
            if lows and min(lows) > 0:
                ax.set_ylim(min(lows) / 1.5, max(highs) * 1.5)
            ax.set_title(f"{sampler}: {title}")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("MSE")
            if ax.has_data():
                ax.legend(title="Recycling", fontsize="small")

        for scheme, suffix in configurations():
            config_dir = group_dir / f"{sampler}_{scheme}{suffix}"
            mean_mse = load_mse(config_dir, "recycled_mean", mse_sd)
            sd_mse = load_mse(config_dir, "recycled_sd", mse_sd)
            if mean_mse is None or sd_mse is None:
                continue
            run_time = float((config_dir / "csv" / "run_time.txt").read_text().split()[0])
            rows.append(
                {
                    "sampler": sampler,
                    "recycling": scheme,
                    "iteration_selection": ITERATION_SELECTIONS[suffix],
                    **{f"mean_mse_{key}": value[-1] for key, value in mean_mse.items()},
                    **{f"sd_mse_{key}": value[-1] for key, value in sd_mse.items()},
                    "run_time": run_time,
                }
            )

    if not rows:
        plt.close(fig)
        return False
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(plot_dir / "recycling_mse.png")
    plt.close(fig)
    with open(plot_dir / "final_iteration.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return True


def main(args):
    summary_dir = Path(args.summary_dir).resolve()
    # A group is a directory holding configuration summaries: <model>/<N>/<K>.
    groups = sorted({p.parents[2] for p in summary_dir.glob("**/csv/recycled_mean_mse_mean.csv")})
    if not groups:
        raise FileNotFoundError(
            f"No summaries in {summary_dir}; run create_hyperparameter_summaries.py first."
        )
    for group_dir in groups:
        relative = group_dir.relative_to(summary_dir)
        if plot_group(group_dir, Path(args.plot_dir) / relative, args.mse_sd):
            print(f"Plotted {relative}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", type=str, default=str(PAPER_DIR / "output"))
    parser.add_argument("--plot-dir", type=str, default=str(PAPER_DIR / "plots"))
    parser.add_argument(
        "--mse-sd",
        action="store_true",
        help="*_mse_var.csv already hold SDs (summaries were created with --mse-sd)",
    )
    main(parser.parse_args())
