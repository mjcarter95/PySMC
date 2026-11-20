import os
from pathlib import Path

import autograd.numpy as np

from pysmc import StanModel, TemperedSMCSampler, load_stan_ground_truth

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"


def sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_sd):
    def mse(x, y):
        return np.mean((x - y) ** 2)

    smc_state, smc_statistics = sampler.run(num_samples, num_steps, verbose=True)
    print(f"Time taken: {smc_statistics.run_time:.5f}s")
    print(
        f"Mean: {smc_statistics.mean_estimate[-1]}, MSE: {mse(smc_statistics.mean_estimate[-1], true_mean)}"
    )
    print(
        f"SD: {np.sqrt(smc_statistics.variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.variance_estimate[-1]), true_sd)}"
    )
    print(
        f"Recycled mean: {smc_statistics.recycled_mean_estimate[-1]}, MSE: {mse(smc_statistics.recycled_mean_estimate[-1], true_mean)}"
    )
    print(
        f"Recycled SD: {np.sqrt(smc_statistics.recycled_variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.recycled_variance_estimate[-1]), true_sd)}"
    )
    print(f"Phi: {smc_statistics.phi}")
    print("-" * 50, end="\n\n")


def main():
    # Load ARMA Stan model
    model_name = "arma"
    model_dir = Path(__file__).resolve().parents[1] / "stan_models" / model_name
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    target = StanModel(
        model_name=model_name, model_path=str(model_path), data_path=str(model_data_path)
    )
    true_mean, true_sd = load_stan_ground_truth(Path.joinpath(model_dir, f"{model_name}.params"))

    # Sampler configuration
    tempering_scheme = "adaptive"
    recycling_scheme = "ess"
    num_particles = 32 if QUICK else 256
    num_steps = 3 if QUICK else 15

    # Sample from target distribution using Random Walk MCMC
    print("Random Walk SMC Sampler")
    proposal_args = {"cov": 0.01}
    sampler = TemperedSMCSampler(
        target=target,
        proposal="rw",
        proposal_args=proposal_args,
        tempering_scheme=tempering_scheme,
        recycling_scheme=recycling_scheme,
    )
    sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_sd)

    # Sample from target distribution using Hamiltonian MCMC
    print("Hamiltonian SMC Sampler")
    proposal_args = {"step_size": 0.01, "num_steps": 10}
    sampler = TemperedSMCSampler(
        target=target,
        proposal="hmc",
        proposal_args=proposal_args,
        tempering_scheme=tempering_scheme,
        recycling_scheme=recycling_scheme,
    )
    sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_sd)

    # Sample from target distribution using No-U-Turn Sampler
    print("No-U-Turn SMC Sampler")
    proposal_args = {"step_size": 0.01}
    sampler = TemperedSMCSampler(
        target=target,
        proposal="nuts",
        proposal_args=proposal_args,
        tempering_scheme=tempering_scheme,
        recycling_scheme=recycling_scheme,
    )
    sample_and_estimate(target, sampler, num_particles, num_steps, true_mean, true_sd)


if __name__ == "__main__":
    main()
