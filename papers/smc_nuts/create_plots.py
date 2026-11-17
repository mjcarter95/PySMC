"""Create the ARMA estimate and MSE plots for the SMC-NUTS paper.

Reads the CSV summaries written by ``papers/create_hyperparameter_summaries.py``. Pass the same
``--stats-sd`` / ``--mse-sd`` flags used there, so the spread files (``variance_of_*.csv``,
``*_mse_var.csv``) are read as standard deviations if they already contain them, or square-rooted
if they hold variances.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_style("whitegrid")

DEFAULT_RESULTS_DIR = (
    "/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/smcs/pysmc/papers/smc_nuts/output/"
    "benchmark-models/arma/256/50/ess"
)

GROUND_TRUTH = [6.8217e-03, 9.5685e-01, -3.3612e-02, 1.6657e-01]

# (label, colour, CSV directory relative to the results directory). Each is a specific L-kernel:
#   i)   Asymptotically optimal L-kernel with adaptive tempering and accept/reject
#   ii)  Forward proposal L-kernel with no tempering or accept/reject
#   iii) Gaussian approximation to the optimal L-kernel with no tempering or accept/reject
CONFIGS = [
    ("i", "k", "asymptotic/gaussian/gaussian/nuts/True/True/adaptive/False/False/csv"),
    ("ii", "b", "forward/gaussian/gaussian/nuts/True/False/None/False/False/csv"),
    ("iii", "r", "gauss/gaussian/gaussian/nuts/True/False/None/False/False/csv"),
]


def load(results_dir, config_dir, name):
    return np.genfromtxt(Path(results_dir, config_dir, name), delimiter=",")


def load_spread(results_dir, config_dir, name, is_sd):
    """Load a spread CSV and return standard deviations, whether it stores SDs or variances."""
    spread = load(results_dir, config_dir, name)
    return spread if is_sd else np.sqrt(spread)


def plot_estimates(results_dir, prefix, stats_sd, output_file):
    """One subplot per L-kernel: Monte Carlo mean of each estimate +/- 1 SD over runs."""
    fig, axs = plt.subplots(1, len(CONFIGS), figsize=(10, 5))
    for ax, (label, colour, config_dir) in zip(axs, CONFIGS, strict=True):
        mean = load(results_dir, config_dir, f"mean_of_{prefix}.csv")
        sd = load_spread(results_dir, config_dir, f"variance_of_{prefix}.csv", stats_sd)
        iterations = np.arange(len(mean))
        for i, truth in enumerate(GROUND_TRUTH):
            ax.axhline(y=truth, linestyle="--", color="g")
            ax.plot(mean[:, i], colour, label=label)
            ax.fill_between(iterations, mean[:, i] - sd[:, i], mean[:, i] + sd[:, i], alpha=0.2)
        ax.set_title(label)
        ax.set(xlabel="Iteration", ylabel=r"E[$x$]")
        ax.set_ylim([-0.1, 1.1])
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


def plot_mse(results_dir, prefix, mse_sd, title, output_file):
    """MSE of the mean estimate for each L-kernel: Monte Carlo mean +/- 1 SD over runs."""
    fig = plt.figure(figsize=(10, 5))
    for label, colour, config_dir in CONFIGS:
        mse_mean = load(results_dir, config_dir, f"{prefix}_mse_mean.csv")
        mse_sd_values = load_spread(results_dir, config_dir, f"{prefix}_mse_var.csv", mse_sd)
        iterations = np.arange(len(mse_mean))
        plt.plot(iterations, mse_mean, colour, label=label)
        plt.fill_between(
            iterations,
            np.maximum(mse_mean - mse_sd_values, 0.0),  # MSE is non-negative
            mse_mean + mse_sd_values,
            color=colour,
            alpha=0.2,
        )
    plt.xticks(np.arange(0, 51, 5))
    plt.title(title)
    plt.xlabel("Iteration")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


def main(args):
    plot_estimates(args.results_dir, "mean", args.stats_sd, "arma_mean.png")
    plot_mse(args.results_dir, "mean", args.mse_sd, "Mean MSE", "arma_mean_mse.png")
    plot_estimates(args.results_dir, "recycled_mean", args.stats_sd, "arma_recycled_mean.png")
    plot_mse(
        args.results_dir,
        "recycled_mean",
        args.mse_sd,
        "Recycled Mean MSE",
        "arma_recycled_mean_mse.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--stats-sd",
        action="store_true",
        help="variance_of_*.csv already hold SDs (summaries were created with --stats-sd)",
    )
    parser.add_argument(
        "--mse-sd",
        action="store_true",
        help="*_mse_var.csv already hold SDs (summaries were created with --mse-sd)",
    )
    main(parser.parse_args())
