"""Create the estimate, MSE and log Z plots for the SMC-NUTS paper, for every model.

Reads the CSV summaries written by ``comparisons/create_hyperparameter_summaries.py``. Pass the same
``--stats-sd`` / ``--mse-sd`` flags used there, so the spread files (``variance_of_*.csv``,
``*_mse_var.csv``) are read as standard deviations if they already contain them, or square-rooted
if they hold variances.

    python ../create_hyperparameter_summaries.py --results-dir results
    python create_plots.py

Every <model>/<N>/<K> directory of summaries under --summary-dir is plotted into the matching
directory under --plot-dir, for example plots/benchmark-models/arma/256/50/mean.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_style("whitegrid")

PAPER_DIR = Path(__file__).resolve().parent

# (label, colour, configuration name in sample_stan_model.py). Each is a specific L-kernel:
#   i)   Asymptotically optimal L-kernel with adaptive tempering and accept/reject
#   ii)  Forward proposal L-kernel with no tempering or accept/reject
#   iii) Gaussian approximation (leave-one-out) to the optimal L-kernel with no tempering or
#        accept/reject
CONFIGS = [
    ("i", "k", "i_asymptotic"),
    ("ii", "b", "ii_forward"),
    ("iii", "r", "iii_gaussian_loo"),
]


def load(summary_dir, config, name):
    return np.loadtxt(Path(summary_dir, config, "csv", name), delimiter=",", ndmin=1)


def load_spread(summary_dir, config, name, is_sd):
    """Load a spread CSV and return standard deviations, whether it stores SDs or variances."""
    spread = load(summary_dir, config, name)
    return spread if is_sd else np.sqrt(spread)


def load_ground_truth(results_dir):
    """Gold standard mean of the model, from the config.json of the first configuration."""
    config = json.loads(Path(results_dir, CONFIGS[0][2], "config.json").read_text())
    return json.loads(Path(config["gold_standard"]).read_text())["mean"]


def plot_estimates(summary_dir, prefix, truth, stats_sd, output_file):
    """One subplot per L-kernel: Monte Carlo mean of each estimate +/- 1 SD over runs."""
    fig, axs = plt.subplots(1, len(CONFIGS), figsize=(10, 5))
    for ax, (label, colour, config) in zip(axs, CONFIGS, strict=True):
        mean = np.atleast_2d(load(summary_dir, config, f"mean_of_{prefix}.csv"))
        sd = np.atleast_2d(load_spread(summary_dir, config, f"variance_of_{prefix}.csv", stats_sd))
        iterations = np.arange(len(mean))
        for i, value in enumerate(truth):
            ax.axhline(y=value, linestyle="--", color="g")
            ax.plot(mean[:, i], colour, label=label)
            ax.fill_between(iterations, mean[:, i] - sd[:, i], mean[:, i] + sd[:, i], alpha=0.2)
        ax.set_title(label)
        ax.set(xlabel="Iteration", ylabel=r"E[$x$]")
        # Frame the gold standard: early estimates from N(0, I) can be far off.
        low, high = min(truth), max(truth)
        pad = max(0.25 * (high - low), 0.1)
        ax.set_ylim([low - pad, high + pad])
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


def plot_mse(summary_dir, prefix, mse_sd, title, output_file):
    """MSE of the mean estimate for each L-kernel: Monte Carlo mean +/- 1 SD over runs."""
    fig = plt.figure(figsize=(10, 5))
    for label, colour, config in CONFIGS:
        mse_mean = load(summary_dir, config, f"{prefix}_mse_mean.csv")
        mse_sd_values = load_spread(summary_dir, config, f"{prefix}_mse_var.csv", mse_sd)
        iterations = np.arange(len(mse_mean))
        plt.plot(iterations, mse_mean, colour, label=label)
        plt.fill_between(
            iterations,
            np.maximum(mse_mean - mse_sd_values, 0.0),  # MSE is non-negative
            mse_mean + mse_sd_values,
            color=colour,
            alpha=0.2,
        )
    plt.xticks(np.arange(0, len(mse_mean) + 1, 5))
    plt.title(title)
    plt.xlabel("Iteration")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


def plot_log_normalising_constant(summary_dir, stats_sd, output_file):
    """log Z estimate for each L-kernel: Monte Carlo mean +/- 1 SD over runs.

    The tempered configuration's label gives its final temperature, since its log Z is only an
    estimate of the posterior's once phi reaches 1.
    """
    fig = plt.figure(figsize=(10, 5))
    for label, colour, config in CONFIGS:
        mean = load(summary_dir, config, "mean_of_log_normalising_constant.csv")
        sd = load_spread(summary_dir, config, "variance_of_log_normalising_constant.csv", stats_sd)
        phi_path = Path(summary_dir, config, "csv", "mean_of_phi.csv")
        if phi_path.is_file():
            label = f"{label} (final phi {np.loadtxt(phi_path, ndmin=1)[-1]:.3g})"
        iterations = np.arange(len(mean))
        plt.plot(iterations, mean, colour, label=label)
        plt.fill_between(iterations, mean - sd, mean + sd, color=colour, alpha=0.2)
    plt.title("Log normalising constant")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\log \hat{Z}$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


def results_dir_for(group_dir):
    """Results directory matching a summary directory: the last "output" swapped for "results"."""
    parts = list(group_dir.parts)
    index = len(parts) - 1 - parts[::-1].index("output")
    parts[index] = "results"
    return Path(*parts)


def plot_group(group_dir, results_dir, plot_dir, args):
    """All plots for one <model>/<N>/<K> directory of configuration summaries."""
    truth = load_ground_truth(results_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_estimates(group_dir, "mean", truth, args.stats_sd, plot_dir / "mean.png")
    plot_mse(group_dir, "mean", args.mse_sd, "Mean MSE", plot_dir / "mean_mse.png")
    plot_estimates(group_dir, "recycled_mean", truth, args.stats_sd, plot_dir / "recycled_mean.png")
    plot_mse(
        group_dir,
        "recycled_mean",
        args.mse_sd,
        "Recycled Mean MSE",
        plot_dir / "recycled_mean_mse.png",
    )
    plot_log_normalising_constant(
        group_dir, args.stats_sd, plot_dir / "log_normalising_constant.png"
    )


def main(args):
    summary_dir = Path(args.summary_dir).resolve()
    results_root = Path(args.results_dir).resolve() if args.results_dir else None
    # A group is a <model>/<N>/<K> directory holding a summary for every configuration.
    groups = sorted(
        {p.parents[2] for p in summary_dir.glob(f"**/{CONFIGS[0][2]}/csv/mean_of_mean.csv")}
    )
    if not groups:
        raise FileNotFoundError(
            f"No summaries in {summary_dir}; run create_hyperparameter_summaries.py first."
        )
    for group_dir in groups:
        relative = group_dir.relative_to(summary_dir)
        missing = [c for _, _, c in CONFIGS if not (group_dir / c / "csv").is_dir()]
        if missing:
            print(f"Skipping {relative}: no summaries for {', '.join(missing)}")
            continue
        results_dir = results_root / relative if results_root else results_dir_for(group_dir)
        plot_group(group_dir, results_dir, Path(args.plot_dir) / relative, args)
        print(f"Plotted {relative}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-dir",
        type=str,
        default=str(PAPER_DIR / "output"),
        help="Summaries from create_hyperparameter_summaries.py (default: %(default)s).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Matching results directory, for the gold standards (default: the last 'output' "
        "in --summary-dir replaced by 'results').",
    )
    parser.add_argument("--plot-dir", type=str, default=str(PAPER_DIR / "plots"))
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
