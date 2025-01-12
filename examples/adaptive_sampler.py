import autograd.numpy as np

from time import time
from pathlib import Path

from pysmc import AdaptiveSMCSampler, StanModel, load_stan_ground_truth


def sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_variance):
    mse = lambda x, y: np.mean((x - y)**2)
    smc_state, smc_statistics = sampler.run(num_samples, num_steps, verbose=True)
    print(f"Total time taken: {smc_statistics.total_run_time:.5f}s (Adaption time: {smc_statistics.adaption_time:.5f}s; Sampling time: {smc_statistics.run_time:.5f}s)")
    print(f"Mean: {smc_statistics.mean_estimate[-1]}, MSE: {mse(smc_statistics.mean_estimate[-1], true_mean)}")
    print(f"Recycled Mean: {smc_statistics.recycled_mean_estimate[-1]}, MSE: {mse(smc_statistics.recycled_mean_estimate[-1], true_mean)}")
    print(f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.variance_estimate[-1]), np.sqrt(true_variance))}")
    print(f"Recycled Variance: {np.sqrt(smc_statistics.recycled_variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.recycled_variance_estimate[-1]), np.sqrt(true_variance))}")
    print("-"*50, end="\n\n")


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
