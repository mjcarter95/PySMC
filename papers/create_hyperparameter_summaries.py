import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_style("whitegrid")

TEST_SUITE_DIR = Path(Path(__file__).parent, "stan_test_suite")
GOLD_STANDARD_DIR = Path(TEST_SUITE_DIR, "gold_standards")
N_HYPERPARAMS = 12


def parse_args():
    args = argparse.ArgumentParser()

    args.add_argument("--results-dir", type=str)
    args.add_argument("--stats-sd", action="store_true")
    args.add_argument("--mse-sd", action="store_true")
    args.add_argument("--mse-log", action="store_true")

    return args.parse_args()


def min_max_mean(x):
    _min = np.min(x, axis=0)
    _max = np.max(x, axis=0)
    mean = np.mean(x, axis=0)
    return _min, _max, mean


def monte_carlo_moments_estimators(x, return_sd=True):
    """
    Calculate the Monte Carlo mean and variance of an estimator over a series of Monte Carlo runs.

    Input shape is (M, K, D) where
        M (x[0]) is the number of Monte Carlo runs,
        K (x[1]) is the number of estimates per Monte Carlo run, and
        D (x[2]) is the dimensionality of the model.
    """
    if len(x.shape) != 3:
        raise ValueError(
            "Input must be a 3D tensor of shape (M, K, D) where M is the number of Monte Carlo runs, K is the number of estimates per Monte Carlo run, and D is the dimensionality of the model."
        )

    if x.shape[0] > 1:
        # Calculate mean of tensors
        mean = np.zeros([x.shape[1], x.shape[2]])
        for m in range(x.shape[0]):
            for k in range(x.shape[1]):
                mean[k] += x[m, k, :]
        mean /= x.shape[0]

        # Calculate variance of tensors
        variance = np.zeros([x.shape[1], x.shape[2]])
        for m in range(x.shape[0]):
            for k in range(x.shape[1]):
                variance[k] += (x[m, k, :] - mean[k]) ** 2
        variance /= x.shape[0]

        if return_sd:
            variance = np.sqrt(variance)

        return mean, variance
    else:
        return x[0], np.zeros([x.shape[1], x.shape[2]])


def monte_carlo_moments_statistics(x, return_sd=True):
    mean = np.mean(x, axis=0)
    var = np.var(x, axis=0)

    if return_sd:
        return mean, np.sqrt(var)

    return mean, var


def mse_mean_var(x, ground_truth, log_scale=False, return_sd=False):
    """
    Calculate the mean and variance of the mean squared error over several Monte Carlo runs

    Input shape is (M, K, D) where
        M is the number of Monte Carlo runs,
        K is the number of SMC iterations, and
        D is the dimensionality of the model.
    """

    mse_per_run_iter = np.zeros([x.shape[0], x.shape[1]])
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            mse_per_run_iter[i, j] = np.mean(np.square(x[i, j, :] - ground_truth))

    mse_mean = np.mean(mse_per_run_iter, axis=0)
    mse_var = np.var(mse_per_run_iter, axis=0)

    if return_sd:
        return mse_mean, np.sqrt(mse_var)

    return mse_mean, mse_var


def main(args):
    results_dir = Path(args.results_dir)

    mean_estimate_files = list(results_dir.glob("**/mean_estimates.csv"))
    hyperparameter_dirs = []
    for mean_estimate_file in mean_estimate_files:
        if mean_estimate_file.parent.parent not in hyperparameter_dirs:
            hyperparameter_dirs.append(mean_estimate_file.parent.parent)
    print(f"Found {len(hyperparameter_dirs)} hyperparameter directories")

    for hyperparameter_dir in hyperparameter_dirs:
        plot_output_dir = Path(str(hyperparameter_dir).replace("results", "output"), "plots")
        csv_output_dir = Path(str(hyperparameter_dir).replace("results", "output"), "csv")

        # Create output directories
        plot_output_dir.mkdir(parents=True, exist_ok=True)
        csv_output_dir.mkdir(parents=True, exist_ok=True)

        # Exctract model directory and name
        model_dir = hyperparameter_dir.parents[N_HYPERPARAMS - 1]
        model_name = model_dir.name

        # Load gold standard
        gold_standard_dir = Path(str(model_dir).replace(str(results_dir), str(GOLD_STANDARD_DIR)))
        gold_standard_json = Path(gold_standard_dir, f"{model_name}_gold_standard.json")
        # Check if gold standard exists
        if not gold_standard_json.is_file():
            print(f"Gold standard for {model_name} not found")
            continue
        with open(gold_standard_json) as f:
            gold_standard = json.load(f)

        # Check if ess plot exists
        ess_plot_path = Path.joinpath(plot_output_dir, "ess.png")
        if ess_plot_path.is_file():
            print(f"Summary for {model_name} already exists")
            continue

        # Iterate over all Monte Carlo runs
        mean_estimates = []
        recycled_mean_estimates = []
        sd_estimates = []
        recycled_sd_estimates = []
        ess = []
        phi = []
        run_time = []

        try:
            eps = np.finfo(np.float64).eps
            # print(eps)
            with np.errstate(all="raise"):
                for mc_run in hyperparameter_dir.glob("*"):
                    # print(mc_run)
                    run_time_file = Path(mc_run, "runtime.txt")
                    with open(run_time_file) as f:
                        run_time.append(float(f.read()))
                    mean_estimate_file = Path(mc_run, "mean_estimates.csv")
                    mean_estimates.append(np.loadtxt(mean_estimate_file, delimiter=","))
                    recycled_mean_estimates_file = Path(mc_run, "recycled_mean_estimates.csv")
                    if recycled_mean_estimates_file.is_file():
                        recycled_mean_estimates.append(
                            np.loadtxt(recycled_mean_estimates_file, delimiter=",")
                        )
                    variance_estimate_file = Path(mc_run, "variance_estimates.csv")
                    variance_estimates = np.loadtxt(variance_estimate_file, delimiter=",")
                    variance_estimates[variance_estimates < eps] = eps
                    sd_estimates.append(np.sqrt(variance_estimates))
                    recycled_variance_estimate_file = Path(
                        mc_run, "recycled_variance_estimates.csv"
                    )
                    if recycled_variance_estimate_file.is_file():
                        recycled_variance_ests = np.loadtxt(
                            recycled_variance_estimate_file, delimiter=","
                        )
                        recycled_variance_ests[recycled_variance_ests < eps] = eps
                        recycled_sd_estimates.append(np.sqrt(recycled_variance_ests))
                    ess_file = Path(mc_run, "ess.csv")
                    ess.append(np.loadtxt(ess_file, delimiter=","))
                    phi_file = Path(mc_run, "phi.csv")
                    phi.append(np.loadtxt(phi_file, delimiter=","))
        except Exception as e:
            # continue
            print(mc_run)
            print(e)
            continue

        print(f"Read {len(mean_estimates)} Monte Carlo runs for {model_name}")

        # Convert to numpy arrays
        mean_estimates = np.array(mean_estimates)
        recycled_mean_estimates = np.array(recycled_mean_estimates)
        sd_estimates = np.array(sd_estimates)
        recycled_sd_estimates = np.array(recycled_sd_estimates)
        ess = np.array(ess)
        phi = np.array(phi)
        run_time = np.array(run_time)

        # Calculate mean and variance of mean estimates
        mean_of_mean, variance_of_mean = monte_carlo_moments_estimators(
            mean_estimates, return_sd=args.stats_sd
        )
        if recycled_mean_estimates.size > 0:
            mean_of_recycled_mean, variance_of_recycled_mean = monte_carlo_moments_estimators(
                recycled_mean_estimates, return_sd=args.stats_sd
            )
        mean_of_sd, variance_of_sd = monte_carlo_moments_estimators(
            sd_estimates, return_sd=args.stats_sd
        )
        if recycled_sd_estimates.size > 0:
            mean_of_recycled_sd, variance_of_recycled_sd = monte_carlo_moments_estimators(
                recycled_sd_estimates, return_sd=args.stats_sd
            )
        mean_of_ess, variance_of_ess = monte_carlo_moments_statistics(ess, return_sd=args.stats_sd)
        mean_of_phi, variance_of_phi = monte_carlo_moments_statistics(phi, return_sd=args.stats_sd)
        mean_of_run_time, variance_of_run_time = monte_carlo_moments_statistics(
            run_time, return_sd=args.stats_sd
        )

        # Save mean and variance of mean estimates to csv directory
        mean_of_mean_file = Path(csv_output_dir, "mean_of_mean.csv")
        np.savetxt(mean_of_mean_file, mean_of_mean, delimiter=",")
        variance_of_mean_file = Path(csv_output_dir, "variance_of_mean.csv")
        np.savetxt(variance_of_mean_file, variance_of_mean, delimiter=",")
        if recycled_mean_estimates.size > 0:
            mean_of_recycled_mean_file = Path(csv_output_dir, "mean_of_recycled_mean.csv")
            np.savetxt(mean_of_recycled_mean_file, mean_of_recycled_mean, delimiter=",")
            variance_of_recycled_mean_file = Path(csv_output_dir, "variance_of_recycled_mean.csv")
            np.savetxt(variance_of_recycled_mean_file, variance_of_recycled_mean, delimiter=",")
        mean_of_sd_file = Path(csv_output_dir, "mean_of_sd.csv")
        np.savetxt(mean_of_sd_file, mean_of_sd, delimiter=",")
        variance_of_sd_file = Path(csv_output_dir, "variance_of_sd.csv")
        np.savetxt(variance_of_sd_file, variance_of_sd, delimiter=",")
        if recycled_sd_estimates.size > 0:
            mean_of_recycled_sd_file = Path(csv_output_dir, "mean_of_recycled_sd.csv")
            np.savetxt(mean_of_recycled_sd_file, mean_of_recycled_sd, delimiter=",")
            variance_of_recycled_sd_file = Path(csv_output_dir, "variance_of_recycled_sd.csv")
            np.savetxt(variance_of_recycled_sd_file, variance_of_recycled_sd, delimiter=",")
        mean_of_ess_file = Path(csv_output_dir, "mean_of_ess.csv")
        np.savetxt(mean_of_ess_file, mean_of_ess, delimiter=",")
        variance_of_ess_file = Path(csv_output_dir, "variance_of_ess.csv")
        np.savetxt(variance_of_ess_file, variance_of_ess, delimiter=",")
        mean_of_phi_file = Path(csv_output_dir, "mean_of_phi.csv")
        np.savetxt(mean_of_phi_file, mean_of_phi, delimiter=",")
        variance_of_phi_file = Path(csv_output_dir, "variance_of_phi.csv")
        np.savetxt(variance_of_phi_file, variance_of_phi, delimiter=",")
        time_file = Path(csv_output_dir, "run_time.txt")
        with open(time_file, "w") as f:
            f.write(f"{mean_of_run_time}\n")
            f.write(f"{variance_of_run_time}\n")

        # Calculate mean and variance of mean squared error
        mean_mse_mean, mean_mse_var = mse_mean_var(
            mean_estimates, gold_standard["mean"], return_sd=args.mse_sd, log_scale=args.mse_log
        )
        if recycled_mean_estimates.size > 0:
            recycled_mean_mse_mean, recycled_mean_mse_var = mse_mean_var(
                recycled_mean_estimates,
                gold_standard["mean"],
                return_sd=args.mse_sd,
                log_scale=args.mse_log,
            )
        sd_mse_mean, sd_mse_var = mse_mean_var(
            sd_estimates, gold_standard["std"], return_sd=args.mse_sd, log_scale=args.mse_log
        )
        if recycled_mean_estimates.size > 0:
            recycled_sd_mse_mean, recycled_sd_mse_var = mse_mean_var(
                recycled_sd_estimates,
                gold_standard["std"],
                return_sd=args.mse_sd,
                log_scale=args.mse_log,
            )

        # Save mean and variance of mean squared error to csv directory
        mean_mse_mean_file = Path(csv_output_dir, "mean_mse_mean.csv")
        np.savetxt(mean_mse_mean_file, mean_mse_mean, delimiter=",")
        mean_mse_var_file = Path(csv_output_dir, "mean_mse_var.csv")
        np.savetxt(mean_mse_var_file, mean_mse_var, delimiter=",")
        if recycled_mean_estimates.size > 0:
            recycled_mean_mse_mean_file = Path(csv_output_dir, "recycled_mean_mse_mean.csv")
            np.savetxt(recycled_mean_mse_mean_file, recycled_mean_mse_mean, delimiter=",")
            recycled_mean_mse_var_file = Path(csv_output_dir, "recycled_mean_mse_var.csv")
            np.savetxt(recycled_mean_mse_var_file, recycled_mean_mse_var, delimiter=",")
        sd_mse_mean_file = Path(csv_output_dir, "sd_mse_mean.csv")
        np.savetxt(sd_mse_mean_file, sd_mse_mean, delimiter=",")
        sd_mse_var_file = Path(csv_output_dir, "sd_mse_var.csv")
        np.savetxt(sd_mse_var_file, sd_mse_var, delimiter=",")
        if recycled_sd_estimates.size > 0:
            recycled_sd_mse_mean_file = Path(csv_output_dir, "recycled_sd_mse_mean.csv")
            np.savetxt(recycled_sd_mse_mean_file, recycled_sd_mse_mean, delimiter=",")
            recycled_sd_mse_var_file = Path(csv_output_dir, "recycled_sd_mse_var.csv")
            np.savetxt(recycled_sd_mse_var_file, recycled_sd_mse_var, delimiter=",")

        # Create summary plots
        n_iters = mean_of_mean.shape[0]
        num_subplots = mean_of_mean.shape[1]
        num_cols = min(num_subplots, 5)
        num_rows = math.ceil(num_subplots / num_cols)

        try:
            # Plot mean estimates
            fig, ax = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(15, 5 * num_rows))

            for i in range(num_subplots):
                if num_rows == 1:
                    ax[i].plot(
                        np.repeat(gold_standard["mean"][i], n_iters),
                        "k",
                        linewidth=2,
                        linestyle="--",
                        alpha=0.8,
                    )
                    ax[i].plot(mean_of_mean[:, i], "grey", linewidth=1.5)
                    ax[i].fill_between(
                        range(n_iters),
                        mean_of_mean[:, i] - variance_of_mean[:, i],
                        mean_of_mean[:, i] + variance_of_mean[:, i],
                        alpha=0.3,
                        edgecolor="#CC4F1B",
                        facecolor="#FF9848",
                        linewidth=0.5,
                    )
                    ax[i].set_title(f"Parameter {gold_standard['param_names'][i]}")
                else:
                    row = i // num_cols
                    col = i % num_cols
                    ax[row, col].plot(
                        np.repeat(gold_standard["mean"][i], n_iters),
                        "lime",
                        linewidth=2,
                        linestyle="--",
                        alpha=0.8,
                    )
                    ax[row, col].plot(mean_of_mean[:, i], "grey", linewidth=1.5)
                    ax[row, col].fill_between(
                        range(n_iters),
                        mean_of_mean[:, i] - variance_of_mean[:, i],
                        mean_of_mean[:, i] + variance_of_mean[:, i],
                        alpha=0.3,
                        edgecolor="#CC4F1B",
                        facecolor="#FF9848",
                        linewidth=0.5,
                    )
                    ax[row, col].set_title(f"Parameter {gold_standard['param_names'][i]}")

            plt.tight_layout()

            mean_plot_path = Path.joinpath(plot_output_dir, "mean_estimates.png")
            plt.savefig(mean_plot_path)
            plt.close()

            # Plot recycled mean estimates
            if recycled_mean_estimates.size > 0:
                fig, ax = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(15, 5 * num_rows))

                for i in range(num_subplots):
                    if num_rows == 1:
                        ax[i].plot(
                            np.repeat(gold_standard["mean"][i], n_iters),
                            "k",
                            linewidth=2,
                            linestyle="--",
                            alpha=0.8,
                        )
                        ax[i].plot(mean_of_recycled_mean[:, i], "grey", linewidth=1.5)
                        ax[i].fill_between(
                            range(n_iters),
                            mean_of_recycled_mean[:, i] - variance_of_recycled_mean[:, i],
                            mean_of_recycled_mean[:, i] + variance_of_recycled_mean[:, i],
                            alpha=0.3,
                            edgecolor="#CC4F1B",
                            facecolor="#FF9848",
                            linewidth=0.5,
                        )
                        ax[i].set_title(f"Parameter {gold_standard['param_names'][i]}")
                    else:
                        row = i // num_cols
                        col = i % num_cols
                        ax[row, col].plot(
                            np.repeat(gold_standard["mean"][i], n_iters),
                            "lime",
                            linewidth=2,
                            linestyle="--",
                            alpha=0.8,
                        )
                        ax[row, col].plot(mean_of_recycled_mean[:, i], "grey", linewidth=1.5)
                        ax[row, col].fill_between(
                            range(n_iters),
                            mean_of_recycled_mean[:, i] - variance_of_recycled_mean[:, i],
                            mean_of_recycled_mean[:, i] + variance_of_recycled_mean[:, i],
                            alpha=0.3,
                            edgecolor="#CC4F1B",
                            facecolor="#FF9848",
                            linewidth=0.5,
                        )
                        ax[row, col].set_title(f"Parameter {gold_standard['param_names'][i]}")

                plt.tight_layout()

                recycled_mean_plot_path = Path.joinpath(
                    plot_output_dir, "recycled_mean_estimates.png"
                )
                plt.savefig(recycled_mean_plot_path)
                plt.close()

            # Plot standard deviation estimates
            fig, ax = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(15, 5 * num_rows))

            for i in range(num_subplots):
                if num_rows == 1:
                    ax[i].plot(
                        np.repeat(gold_standard["std"][i], n_iters),
                        "k",
                        linewidth=2,
                        linestyle="--",
                        alpha=0.8,
                    )
                    ax[i].plot(mean_of_sd[:, i], "grey", linewidth=1.5)
                    ax[i].fill_between(
                        range(n_iters),
                        mean_of_sd[:, i] - variance_of_sd[:, i],
                        mean_of_sd[:, i] + variance_of_sd[:, i],
                        alpha=0.3,
                        edgecolor="#CC4F1B",
                        facecolor="#FF9848",
                        linewidth=0.5,
                    )
                    ax[i].set_title(f"Parameter {gold_standard['param_names'][i]}")
                else:
                    row = i // num_cols
                    col = i % num_cols
                    ax[row, col].plot(
                        np.repeat(gold_standard["std"][i], n_iters),
                        "lime",
                        linewidth=2,
                        linestyle="--",
                        alpha=0.8,
                    )
                    ax[row, col].plot(mean_of_sd[:, i], "grey", linewidth=1.5)
                    ax[row, col].fill_between(
                        range(n_iters),
                        mean_of_sd[:, i] - variance_of_sd[:, i],
                        mean_of_sd[:, i] + variance_of_sd[:, i],
                        alpha=0.3,
                        edgecolor="#CC4F1B",
                        facecolor="#FF9848",
                        linewidth=0.5,
                    )
                    ax[row, col].set_title(f"Parameter {gold_standard['param_names'][i]}")

            plt.tight_layout()

            sd_plot_path = Path.joinpath(plot_output_dir, "sd_estimates.png")
            plt.savefig(sd_plot_path)
            plt.close()

            # Plot recycled sd estimates
            if recycled_sd_estimates.size > 0:
                fig, ax = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(15, 5 * num_rows))

                for i in range(num_subplots):
                    if num_rows == 1:
                        ax[i].plot(
                            np.repeat(gold_standard["std"][i], n_iters),
                            "k",
                            linewidth=2,
                            linestyle="--",
                            alpha=0.8,
                        )
                        ax[i].plot(mean_of_recycled_sd[:, i], "grey", linewidth=1.5)
                        ax[i].fill_between(
                            range(n_iters),
                            mean_of_recycled_sd[:, i] - variance_of_recycled_sd[:, i],
                            mean_of_recycled_sd[:, i] + variance_of_recycled_sd[:, i],
                            alpha=0.3,
                            edgecolor="#CC4F1B",
                            facecolor="#FF9848",
                            linewidth=0.5,
                        )
                        ax[i].set_title(f"Parameter {gold_standard['param_names'][i]}")
                    else:
                        row = i // num_cols
                        col = i % num_cols
                        ax[row, col].plot(
                            np.repeat(gold_standard["std"][i], n_iters),
                            "lime",
                            linewidth=2,
                            linestyle="--",
                            alpha=0.8,
                        )
                        ax[row, col].plot(mean_of_recycled_sd[:, i], "grey", linewidth=1.5)
                        ax[row, col].fill_between(
                            range(n_iters),
                            mean_of_recycled_sd[:, i] - variance_of_recycled_sd[:, i],
                            mean_of_recycled_sd[:, i] + variance_of_recycled_sd[:, i],
                            alpha=0.3,
                            edgecolor="#CC4F1B",
                            facecolor="#FF9848",
                            linewidth=0.5,
                        )
                        ax[row, col].set_title(f"Parameter {gold_standard['param_names'][i]}")

                plt.tight_layout()

                recycled_sd_plot_path = Path.joinpath(plot_output_dir, "recycled_sd_estimates.png")
                plt.savefig(recycled_sd_plot_path)
                plt.close()

            # Plot MSE of mean estimates
            fig, ax = plt.subplots(figsize=(15, 5))

            ax.plot(mean_mse_mean, "grey", linewidth=1.5)
            if not args.mse_log:
                ax.fill_between(
                    range(n_iters),
                    mean_mse_mean - mean_mse_var,
                    mean_mse_mean + mean_mse_var,
                    alpha=0.3,
                    edgecolor="#CC4F1B",
                    facecolor="#FF9848",
                    linewidth=0.5,
                )
            ax.set_title("Mean Squared Error of Mean Estimates")
            ax.set_xlabel("Iteration")
            if args.mse_log:
                ax.set_ylabel("log(MSE)")
            else:
                ax.set_ylabel("MSE")

            mse_plot_path = Path.joinpath(plot_output_dir, "mse_of_mean_estimates.png")
            plt.savefig(mse_plot_path)
            plt.close()

            # Plot MSE of recycled mean estimates
            if recycled_mean_estimates.size > 0:
                fig, ax = plt.subplots(figsize=(15, 5))

                ax.plot(recycled_mean_mse_mean, "grey", linewidth=1.5)
                if not args.mse_log:
                    ax.fill_between(
                        range(n_iters),
                        recycled_mean_mse_mean - recycled_mean_mse_var,
                        recycled_mean_mse_mean + recycled_mean_mse_var,
                        alpha=0.3,
                        edgecolor="#CC4F1B",
                        facecolor="#FF9848",
                        linewidth=0.5,
                    )
                ax.set_title("Mean Squared Error of Recycled Mean Estimates")
                ax.set_xlabel("Iteration")
                if args.mse_log:
                    ax.set_ylabel("log(MSE)")
                else:
                    ax.set_ylabel("MSE")

                recycled_mse_plot_path = Path.joinpath(
                    plot_output_dir, "mse_of_recycled_mean_estimates.png"
                )
                plt.savefig(recycled_mse_plot_path)
                plt.close()

            # Plot MSE of sd estimates
            fig, ax = plt.subplots(figsize=(15, 5))

            ax.plot(sd_mse_mean, "grey", linewidth=1.5)
            if not args.mse_log:
                ax.fill_between(
                    range(n_iters),
                    sd_mse_mean - sd_mse_var,
                    sd_mse_mean + sd_mse_var,
                    alpha=0.3,
                    edgecolor="#CC4F1B",
                    facecolor="#FF9848",
                    linewidth=0.5,
                )

            ax.set_title("Mean Squared Error of SD Estimates")
            ax.set_xlabel("Iteration")
            if args.mse_log:
                ax.set_ylabel("log(MSE)")
            else:
                ax.set_ylabel("MSE")

            mse_plot_path = Path.joinpath(plot_output_dir, "mse_of_sd_estimates.png")
            plt.savefig(mse_plot_path)
            plt.close()

            # Plot MSE of recycled sd estimates
            if recycled_sd_estimates.size > 0:
                fig, ax = plt.subplots(figsize=(15, 5))

                ax.plot(recycled_sd_mse_mean, "grey", linewidth=1.5)
                if not args.mse_log:
                    ax.fill_between(
                        range(n_iters),
                        recycled_sd_mse_mean - recycled_sd_mse_var,
                        recycled_sd_mse_mean + recycled_sd_mse_var,
                        alpha=0.3,
                        edgecolor="#CC4F1B",
                        facecolor="#FF9848",
                        linewidth=0.5,
                    )

                ax.set_title("Mean Squared Error of Recycled SD Estimates")
                ax.set_xlabel("Iteration")
                if args.mse_log:
                    ax.set_ylabel("log(MSE)")
                else:
                    ax.set_ylabel("MSE")

                recycled_mse_plot_path = Path.joinpath(
                    plot_output_dir, "mse_of_recycled_sd_estimates.png"
                )
                plt.savefig(recycled_mse_plot_path)
                plt.close()

            # Plot ESS
            fig, ax = plt.subplots(figsize=(15, 5))

            ax.plot(mean_of_ess, "grey", linewidth=1.5)
            ax.fill_between(
                range(n_iters),
                mean_of_ess - variance_of_ess,
                mean_of_ess + variance_of_ess,
                alpha=0.3,
                edgecolor="#CC4F1B",
                facecolor="#FF9848",
                linewidth=0.5,
            )

            ax.set_title("Effective Sample Size")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")

            ess_plot_path = Path.joinpath(plot_output_dir, "ess.png")
            plt.savefig(ess_plot_path)
            plt.close()

            # Plot phi
            fig, ax = plt.subplots(figsize=(15, 5))

            ax.plot(mean_of_phi, "grey", linewidth=1.5)
            ax.fill_between(
                range(n_iters),
                mean_of_phi - variance_of_phi,
                mean_of_phi + variance_of_phi,
                alpha=0.3,
                edgecolor="#CC4F1B",
                facecolor="#FF9848",
                linewidth=0.5,
            )

            ax.set_title("Phi")
            ax.set_xlabel("Iteration")

            phi_plot_path = Path.joinpath(plot_output_dir, "phi.png")
            plt.savefig(phi_plot_path)
            plt.close()

            # Plot run-time
            fig, ax = plt.subplots(figsize=(15, 5))

            ax.boxplot(run_time, vert=False)
            ax.set_title("Run Time")

            run_time_plot_path = Path.joinpath(plot_output_dir, "run_time.png")
            plt.savefig(run_time_plot_path)
            plt.close()
        except Exception:
            print(f"Error plotting {model_name}")
            continue


if __name__ == "__main__":
    args = parse_args()
    main(args)
