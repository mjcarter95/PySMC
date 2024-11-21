import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
from pathlib import Path
from time import time

from pysmc.importance_sampling import estimate_moments
from pysmc.api import TemperedSMCSampler
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.model.bridgestan import StanModel


def sample_and_estimate(target, sampler, N, K):
    smc_state, smc_statistics = sampler.run(N, K, verbose=True)
    print(f"Time taken: {smc_statistics.run_time:.5f}s")
    print(f"Mean: {smc_statistics.mean_estimate[-1]}")
    print(f"Recycled Mean: {smc_statistics.recycled_mean_estimate[-1]}")
    print(f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}")
    print(f"Recycled Variance: {np.sqrt(smc_statistics.recycled_variance_estimate[-1])}")
    print("-"*50, end="\n\n")


def main():
    # Load ARMA Stan model
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", "arma")
    model_path = Path.joinpath(model_dir, f"arma.stan")
    model_data_path = Path.joinpath(model_dir, f"arma.json")
    target = StanModel(model_name="arma", model_path=str(model_path), data_path=str(model_data_path))

    # Sampler configuration
    tempering_scheme = "adaptive"

    # Sample from target distribution using Random Walk MCMC
    print("Random Walk SMC Sampler")
    proposal_args = {"cov": 0.01}
    sampler = TemperedSMCSampler(target=target, proposal="rw", proposal_args=proposal_args, tempering_scheme=tempering_scheme)
    sample_and_estimate(target, sampler, N=256, K=100)

    # Sample from target distribution using Hamiltonian MCMC
    print("Hamiltonian SMC Sampler")
    try:
        proposal_args = {"step_size": 0.005, "num_steps": 3}
        sampler = TemperedSMCSampler(target=target, proposal="hmc", proposal_args=proposal_args, tempering_scheme=tempering_scheme)
        sample_and_estimate(target, sampler, N=256, K=50)
    except:
        print("HMC failed, this happens for some seeds, need to investigate.")

    # Sample from target distribution using No-U-Turn Sampler
    print("No-U-Turn SMC Sampler")
    proposal_args = {"step_size": 0.01}
    sampler = TemperedSMCSampler(target=target, proposal="nuts", proposal_args=proposal_args, tempering_scheme=tempering_scheme)
    sample_and_estimate(target, sampler, N=256, K=50)


if __name__ == "__main__":
    main()
