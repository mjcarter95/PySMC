import autograd.numpy as np

from pathlib import Path
from time import time
from pysmc import SMCSampler, StanModel, load_stan_ground_truth
from pysmc.executor.mpi import MPIExecutor


def sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_variance, executor=None):
    mse = lambda x, y: np.mean((x - y)**2)
    smc_state, smc_statistics = sampler.run(num_samples, num_steps, verbose=True)

    if (executor is None) or (executor.rank==0):
        print(f"Time taken: {smc_statistics.run_time:.5f}s")
        print(f"Mean: {smc_statistics.mean_estimate[-1]}, MSE: {mse(smc_statistics.mean_estimate[-1], true_mean)}")
        print(f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.variance_estimate[-1]), np.sqrt(true_variance))}")
        print(f"Recycled mean: {smc_statistics.recycled_mean_estimate[-1]}, MSE: {mse(smc_statistics.recycled_mean_estimate[-1], true_mean)}")
        print(f"Recycled variance: {np.sqrt(smc_statistics.recycled_variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.recycled_variance_estimate[-1]), np.sqrt(true_variance))}")
        # print(f"Phi: {smc_statistics.phi}")
        print("-"*50, end="\n\n")


def main():
    # Load ARMA Stan model
    executor = MPIExecutor()
    model_name = "garch"
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", model_name)
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    target = StanModel(model_name=model_name, model_path=str(model_path), data_path=str(model_data_path), executor=executor)
    true_mean, true_variance = load_stan_ground_truth(Path.joinpath(model_dir, f"{model_name}.params"))

    # Sampler configuration
    num_particles = 1024
    num_steps = 30
    recycling_scheme = "ess"  # Recycling scheme

    if (executor is None) or (executor.rank == 0):
        print("Random Walk proposal Gaussian L-kernel")
    proposal_args = {"cov": 0.01}
    sampler = SMCSampler(target=target, proposal="rw", lkernel="gaussian_approximation",
                         proposal_args=proposal_args, recycling_scheme=recycling_scheme, executor=executor)
    sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_variance, executor=executor)

    if (executor is None) or (executor.rank == 0):
        print("No-U-Turn proposal Gaussian L-kernel")
    proposal_args = {"step_size": 0.01}
    sampler = SMCSampler(target=target, proposal="nuts", lkernel="gaussian_approximation",
                         proposal_args=proposal_args, recycling_scheme=recycling_scheme, executor=executor)
    sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_variance, executor=executor)

    if (executor is None) or (executor.rank == 0):
        print("Random Walk proposal Gaussian L-kernel LOO")
    proposal_args = {"cov": 0.01}
    sampler = SMCSampler(target=target, proposal="rw", lkernel="gaussian_approximation_loo", proposal_args=proposal_args, recycling_scheme=recycling_scheme, executor=executor)
    sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_variance, executor=executor)

    if (executor is None) or (executor.rank == 0):
        print("No-U-Turn proposal Gaussian L-kernel LOO")
    proposal_args = {"step_size": 0.01}
    sampler = SMCSampler(target=target, proposal="nuts", lkernel="gaussian_approximation_loo", proposal_args=proposal_args, recycling_scheme=recycling_scheme, executor=executor)
    sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_variance, executor=executor)


if __name__ == "__main__":
    main()
