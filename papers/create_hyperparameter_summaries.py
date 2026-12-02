"""Summarise the Monte Carlo runs of every configuration in a results directory.

For each configuration directory (one with a ``config.json``, written by a paper's
``sample_stan_model.py``), this reads the complete runs and writes, under the output directory
(same layout as the results):

- ``csv/``: the Monte Carlo mean (``mean_of_*.csv``) and spread (``variance_of_*.csv``) over runs
  of the mean, SD, recycled mean and SD, ESS, log normalising constant and (tempered runs)
  temperature at each iteration; the mean and spread of the MSE of the mean and SD estimates
  against the gold standard (``*_mse_mean.csv``, ``*_mse_var.csv``), and its median and 10%
  and 90% quantiles over runs (``*_mse_median.csv``, ``*_mse_q10.csv``, ``*_mse_q90.csv``),
  which suit a log scale better since the MSE is skewed; and ``run_time.txt``.
- ``plots/``: a plot of each.

The spread files hold variances, or standard deviations with ``--stats-sd`` / ``--mse-sd``.

    python create_hyperparameter_summaries.py --results-dir smc_nuts/results
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_style("whitegrid")

FILL = {"alpha": 0.3, "edgecolor": "#CC4F1B", "facecolor": "#FF9848", "linewidth": 0.5}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write the summaries (default: 'output' next to a 'results' directory).",
    )
    parser.add_argument(
        "--stats-sd", action="store_true", help="Write SDs, not variances, of the estimates."
    )
    parser.add_argument("--mse-sd", action="store_true", help="Write SDs, not variances, of MSE.")
    parser.add_argument("--mse-log", action="store_true", help="Plot MSE on a log scale.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Redo configurations already summarised."
    )
    return parser.parse_args()


def mean_and_spread(x, return_sd):
    """Monte Carlo mean and variance (or SD) over runs, the first axis of x."""
    spread = np.var(x, axis=0)
    return np.mean(x, axis=0), np.sqrt(spread) if return_sd else spread


def mse_per_run(estimates, truth):
    """Each run's MSE against the gold standard at each iteration, averaged over dimensions.

    estimates has shape (runs, iterations, dimensions); the result (runs, iterations).
    """
    return np.mean((estimates - np.asarray(truth)) ** 2, axis=2)


def load_runs(config_dir):
    """Every complete run's CSVs, stacked over runs. Runs without runtime.txt are skipped."""
    runs = sorted(p for p in config_dir.iterdir() if (p / "runtime.txt").is_file())
    if not runs:
        return None
    eps = np.finfo(np.float64).eps

    def stack(name, ndmin=1, transform=lambda v: v):
        """Stack a CSV over runs; ndmin=2 keeps (iterations, dimensions) for 1-D models."""
        if not (runs[0] / f"{name}.csv").is_file():
            return None
        return np.array(
            [transform(np.loadtxt(run / f"{name}.csv", delimiter=",", ndmin=ndmin)) for run in runs]
        )

    def sd(variances):
        return np.sqrt(np.maximum(variances, eps))

    data = {
        "mean": stack("mean_estimates", 2),
        "recycled_mean": stack("recycled_mean_estimates", 2),
        "sd": stack("variance_estimates", 2, sd),
        "recycled_sd": stack("recycled_variance_estimates", 2, sd),
        "ess": stack("ess"),
        "log_normalising_constant": stack("log_normalising_constant"),
        "phi": stack("phi"),
        "run_time": np.array([float((run / "runtime.txt").read_text()) for run in runs]),
    }
    return data


def plot_per_parameter(mean, spread, truth, names, path):
    """One panel per parameter: Monte Carlo mean +/- spread over runs, and the gold standard."""
    num_params = mean.shape[1]
    num_cols = min(num_params, 5)
    num_rows = math.ceil(num_params / num_cols)
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(15, 5 * num_rows), squeeze=False)
    iterations = np.arange(mean.shape[0])
    for i, ax in enumerate(axs.ravel()):
        if i >= num_params:
            ax.axis("off")
            continue
        ax.axhline(truth[i], color="k", linewidth=2, linestyle="--", alpha=0.8)
        ax.plot(iterations, mean[:, i], "grey", linewidth=1.5)
        ax.fill_between(iterations, mean[:, i] - spread[:, i], mean[:, i] + spread[:, i], **FILL)
        ax.set_title(f"Parameter {names[i]}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_series(mean, spread, title, ylabel, path, log=False):
    fig, ax = plt.subplots(figsize=(15, 5))
    iterations = np.arange(len(mean))
    ax.plot(iterations, mean, "grey", linewidth=1.5)
    if spread is not None:
        ax.fill_between(iterations, mean - spread, mean + spread, **FILL)
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    fig.savefig(path)
    plt.close(fig)


def summarise(config_dir, output_dir, args):
    config = json.loads((config_dir / "config.json").read_text())
    label = f"{config['model']} {config_dir.relative_to(args.results_dir)}"
    csv_dir = output_dir / "csv"
    plot_dir = output_dir / "plots"
    if (plot_dir / "ess.png").is_file() and not args.overwrite:
        print(f"{label}: already summarised")
        return

    gold_standard_path = Path(config["gold_standard"])
    if not gold_standard_path.is_file():
        print(f"{label}: gold standard {gold_standard_path} not found")
        return
    gold_standard = json.loads(gold_standard_path.read_text())

    data = load_runs(config_dir)
    if data is None:
        print(f"{label}: no complete runs")
        return
    print(f"{label}: {len(data['run_time'])} runs")
    csv_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    def save(name, values):
        np.savetxt(csv_dir / f"{name}.csv", values, delimiter=",")

    # Monte Carlo mean and spread of each statistic over runs.
    summaries = {}
    for key, values in data.items():
        if values is None or key == "run_time":
            continue
        summaries[key] = mean_and_spread(values, args.stats_sd)
        save(f"mean_of_{key}", summaries[key][0])
        save(f"variance_of_{key}", summaries[key][1])
    run_time_mean, run_time_spread = mean_and_spread(data["run_time"], args.stats_sd)
    (csv_dir / "run_time.txt").write_text(f"{run_time_mean}\n{run_time_spread}\n")

    # MSE against the gold standard.
    for key, truth_key in (
        ("mean", "mean"),
        ("recycled_mean", "mean"),
        ("sd", "std"),
        ("recycled_sd", "std"),
    ):
        if data[key] is None:
            continue
        mse = mse_per_run(data[key], gold_standard[truth_key])
        mse_mean, mse_spread = mean_and_spread(mse, args.mse_sd)
        save(f"{key}_mse_mean", mse_mean)
        save(f"{key}_mse_var", mse_spread)
        q10, median, q90 = np.quantile(mse, [0.1, 0.5, 0.9], axis=0)
        save(f"{key}_mse_median", median)
        save(f"{key}_mse_q10", q10)
        save(f"{key}_mse_q90", q90)
        display = key.replace("_", " ").replace("sd", "SD").capitalize()
        plot_series(
            mse_mean,
            None if args.mse_log else mse_spread,
            f"Mean Squared Error of {display} Estimates",
            "MSE",
            plot_dir / f"mse_of_{key}_estimates.png",
            log=args.mse_log,
        )
        truth_values = gold_standard[truth_key]
        plot_per_parameter(
            *summaries[key],
            truth_values,
            gold_standard["param_names"],
            plot_dir / f"{key}_estimates.png",
        )

    if "log_normalising_constant" in summaries:
        plot_series(
            *summaries["log_normalising_constant"],
            "Log Normalising Constant",
            "log Z",
            plot_dir / "log_normalising_constant.png",
        )
    if "phi" in summaries:
        plot_series(*summaries["phi"], "Phi", "Temperature", plot_dir / "phi.png")

    fig, ax = plt.subplots(figsize=(15, 5))
    sns.boxplot(x=data["run_time"], ax=ax)
    ax.set_xlabel("Seconds")
    ax.set_title("Run Time")
    fig.savefig(plot_dir / "run_time.png")
    plt.close(fig)

    # Written last: its presence marks a complete summary.
    plot_series(*summaries["ess"], "Effective Sample Size", "ESS", plot_dir / "ess.png")


def main(args):
    if args.output_dir is None:
        if args.results_dir.name != "results":
            raise ValueError("Give --output-dir when the results directory isn't called 'results'.")
        args.output_dir = args.results_dir.parent / "output"
    config_dirs = sorted(p.parent for p in args.results_dir.glob("**/config.json"))
    print(f"Found {len(config_dirs)} configurations")
    for config_dir in config_dirs:
        summarise(config_dir, args.output_dir / config_dir.relative_to(args.results_dir), args)


if __name__ == "__main__":
    main(parse_args())
