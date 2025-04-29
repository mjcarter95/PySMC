import autograd.numpy as np

from pathlib import Path
from time import time

from pysmc import TemperedSMCSampler, StanModel, load_stan_ground_truth


def sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_variance):
    mse = lambda x, y: np.mean((x - y)**2)
    smc_state, smc_statistics = sampler.run(num_samples, num_steps, verbose=True)
    print(f"Time taken: {smc_statistics.run_time:.5f}s")
    print(f"Mean: {smc_statistics.mean_estimate[-1]}, MSE: {mse(smc_statistics.mean_estimate[-1], true_mean)}")
    print(f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.variance_estimate[-1]), np.sqrt(true_variance))}")
    print(f"Recycled mean: {smc_statistics.recycled_mean_estimate[-1]}, MSE: {mse(smc_statistics.recycled_mean_estimate[-1], true_mean)}")
    print(f"Recycled variance: {np.sqrt(smc_statistics.recycled_variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.recycled_variance_estimate[-1]), np.sqrt(true_variance))}")
    print(f"Phi: {smc_statistics.phi}")
    print("-"*50, end="\n\n")


def main():
    # Load ARMA Stan model
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", "arma")
    model_path = Path.joinpath(model_dir, f"arma.stan")
    model_data_path = Path.joinpath(model_dir, f"arma.json")
    target = StanModel(model_name="arma", model_path=str(model_path), data_path=str(model_data_path))
    true_mean, true_variance = load_stan_ground_truth(Path.joinpath(model_dir, f"arma.params"))

    # Sampler configuration
    tempering_scheme = "adaptive"
    num_particles = 8
    num_steps = 15

    # # Sample from target distribution using Random Walk MCMC
    # print("Random Walk SMC Sampler")
    # proposal_args = {"cov": 0.01}
    # sampler = TemperedSMCSampler(target=target, proposal="rw", proposal_args=proposal_args, tempering_scheme=tempering_scheme, recycling_scheme=recycling_scheme)
    # sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_variance)

    # # Sample from target distribution using Hamiltonian MCMC
    # print("Hamiltonian SMC Sampler")
    # try:
    #     proposal_args = {"step_size": 0.005, "num_steps": 3}
    #     sampler = TemperedSMCSampler(target=target, proposal="hmc", proposal_args=proposal_args, tempering_scheme=tempering_scheme, recycling_scheme=recycling_scheme)
    #     sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_variance)
    # except:
    #     print("HMC failed, this happens for some seeds, need to investigate.")

    # Sample from target distribution using No-U-Turn Sampler
    print("No-U-Turn SMC Sampler")
    for i in range(15):
        proposal_args = {"step_size": 0.01}
        seed = int(time())
        seed = 150
        print(f"MC run {i+1}, seed {seed}")
        sampler = TemperedSMCSampler(target=target, proposal="nuts", proposal_args=proposal_args, tempering_scheme=tempering_scheme, seed=seed)
        sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_variance)
        break


if __name__ == "__main__":
    main()
