import os
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt

from pysmc import AdaptiveSMCSampler, StanModel, load_stan_ground_truth
from pysmc.executor.sequential import SequentialExecutor

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"


def sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_sd, executor):
    def mse(x, y):
        return np.mean((x - y) ** 2)

    smc_state, smc_statistics = sampler.run(num_samples, num_steps, verbose=True)
    if executor.rank == 0:
        print(
            f"Total time taken ({smc_statistics.K} iterations): {smc_statistics.total_run_time:.5f}s (Adaption time: {smc_statistics.adaption_time:.5f}s; Sampling time: {smc_statistics.run_time:.5f}s)"
        )
        print(
            f"Mean: {smc_statistics.mean_estimate[-1]}, MSE: {mse(smc_statistics.mean_estimate[-1], true_mean)}"
        )
        print(
            f"SD: {np.sqrt(smc_statistics.variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.variance_estimate[-1]), true_sd)}"
        )
        print(f"Effective Sample Size: {smc_statistics.ess}")
        print("-" * 50, end="\n\n")

        num_rows = target.dim // 3 + 1
        fig, axs = plt.subplots(num_rows, 3, figsize=(15, 5 * num_rows))
        axs = axs.flatten()
        for i in range(target.dim):
            axs[i].plot(smc_statistics.mean_estimate[:, i], label="Mean estimate")
            axs[i].axhline(true_mean[i], color="green", linestyle="--", label="Reference mean")
            axs[i].axvline(
                smc_statistics.adaption_K,
                color="grey",
                linestyle="--",
                alpha=0.5,
                label="Adaption end",
            )
            axs[i].set_title(f"Dimension {i + 1}")
            axs[i].set_xlabel("Iteration")
            axs[i].set_ylabel("Mean")
            axs[i].legend()
        plt.tight_layout()
        plt.savefig("mean_estimates.png")

        fig, axs = plt.subplots(num_rows, 3, figsize=(15, 5 * num_rows))
        axs = axs.flatten()
        for i in range(target.dim):
            axs[i].plot(np.sqrt(smc_statistics.variance_estimate[:, i]), label="SD estimate")
            axs[i].axhline(true_sd[i], color="green", linestyle="--", label="Reference SD")
            axs[i].axvline(
                smc_statistics.adaption_K,
                color="grey",
                linestyle="--",
                alpha=0.5,
                label="Adaption end",
            )
            axs[i].set_title(f"Dimension {i + 1}")
            axs[i].set_xlabel("Iteration")
            axs[i].set_ylabel("Standard Deviation")
            axs[i].legend()
        plt.tight_layout()
        plt.savefig("variance_estimates.png")


def main():
    executor = SequentialExecutor()

    # Load Stan model
    model_name = "arma"
    model_dir = Path(__file__).resolve().parents[1] / "stan_models" / model_name
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    target = StanModel(
        model_name=model_name,
        model_path=str(model_path),
        data_path=str(model_data_path),
        executor=executor,
    )
    true_mean, true_sd = load_stan_ground_truth(Path.joinpath(model_dir, f"{model_name}.params"))

    # Sampler configuration
    num_samples = 32 if QUICK else 512  # Number of samples
    num_steps = 3 if QUICK else 25  # Number of iterations
    recycling_scheme = "none"

    # Sample from target distribution using an adaptive SMC sampler with NUTS proposal
    if executor.rank == 0:
        print("No-U-Turn SMC Sampler")
    sampler = AdaptiveSMCSampler(
        target=target, recycling_scheme=recycling_scheme, executor=executor
    )
    sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_sd, executor)


if __name__ == "__main__":
    main()
