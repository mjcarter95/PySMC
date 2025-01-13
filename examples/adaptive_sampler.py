import autograd.numpy as np
import matplotlib.pyplot as plt

from time import time
from pathlib import Path

from pysmc import AdaptiveSMCSampler, StanModel, load_stan_ground_truth


def sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_variance):
    mse = lambda x, y: np.mean((x - y)**2)
    smc_state, smc_statistics = sampler.run(num_samples, num_steps, verbose=True)
    print(f"Total time taken ({smc_statistics.K} iterations): {smc_statistics.total_run_time:.5f}s (Adaption time: {smc_statistics.adaption_time:.5f}s; Sampling time: {smc_statistics.run_time:.5f}s)")
    print(f"Mean: {smc_statistics.mean_estimate[-1]}, MSE: {mse(smc_statistics.mean_estimate[-1], true_mean)}")
    print(f"Recycled Mean: {smc_statistics.recycled_mean_estimate[-1]}, MSE: {mse(smc_statistics.recycled_mean_estimate[-1], true_mean)}")
    print(f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.variance_estimate[-1]), np.sqrt(true_variance))}")
    print(f"Recycled Variance: {np.sqrt(smc_statistics.recycled_variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.recycled_variance_estimate[-1]), np.sqrt(true_variance))}")
    print(f"Effective Sample Size: {smc_statistics.ess}")
    print("-"*50, end="\n\n")

    num_rows = target.dim // 3 + 1
    fig, axs = plt.subplots(num_rows, 3, figsize=(15, 5*num_rows))
    axs = axs.flatten()
    for i in range(target.dim):
        axs[i].plot(smc_statistics.mean_estimate[:, i], label="Mean estimate")
        axs[i].plot(smc_statistics.recycled_mean_estimate[:, i], label="Recycled mean estimate")
        axs[i].axhline(true_mean[i], color="green", linestyle="--", label="True mean")
        axs[i].axvline(smc_statistics.adaption_K, color="grey", linestyle="--", alpha=0.5, label="Adaption end")
        axs[i].set_title(f"Dimension {i+1}")
        axs[i].set_xlabel("Iteration")
        axs[i].set_ylabel("Mean")
        axs[i].legend()
    plt.tight_layout()
    plt.savefig("mean_estimates.png")

    fig, axs = plt.subplots(num_rows, 3, figsize=(15, 5*num_rows))
    axs = axs.flatten()
    for i in range(target.dim):
        axs[i].plot(np.sqrt(smc_statistics.variance_estimate[:, i]), label="Variance estimate")
        axs[i].plot(np.sqrt(smc_statistics.recycled_variance_estimate[:, i]), label="Recycled variance estimate")
        axs[i].axhline(np.sqrt(true_variance[i]), color="green", linestyle="--", label="True variance")
        axs[i].axvline(smc_statistics.adaption_K, color="grey", linestyle="--", alpha=0.5, label="Adaption end")
        axs[i].set_title(f"Dimension {i+1}")
        axs[i].set_xlabel("Iteration")
        axs[i].set_ylabel("Standard Deviation")
        axs[i].legend()
    plt.tight_layout()
    plt.savefig("variance_estimates.png")


def main():
    # Load Stan model
    model_name = "arma"
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", model_name)
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    target = StanModel(model_name=model_name, model_path=str(model_path), data_path=str(model_data_path))
    true_mean, true_variance = load_stan_ground_truth(Path.joinpath(model_dir, f"{model_name}.params"))

    # Sampler configuration
    num_samples = 512  # Number of samples
    num_steps = 25  # Number of iterations
    recycling_scheme = "ess"

    # Sample from target distribution using an adaptive SMC sampler with NUTS proposal
    print("No-U-Turn SMC Sampler")
    sampler = AdaptiveSMCSampler(target=target, recycling_scheme=recycling_scheme)
    sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_variance)


if __name__ == "__main__":
    main()
