import json
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import multivariate_normal

from pysmc.model.bridgestan import StanModel
from pysmc.importance_sampling import estimate_moments
from pysmc.api import RWSMCSampler, HMCSMCSampler, NUTSSMCSampler, RWParallelMCMC, HMCParallelMCMC, NUTSParallelMCMC
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel


def main():
    # Sampler configuration
    N = 2**10
    K = 50

    # Specify model - CHANGE THIS TO CHANGE STAN MODEL
    model_name = "normal_5d"

    # Load Stan model
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", model_name)
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    if not model_path.exists():
        raise FileNotFoundError(f"Stan model {model_name} not found.")

    # Check for data
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    if not model_data_path.exists():
        model_data_path = None

    # Load Stan model
    target = StanModel(model_name=model_name, model_path=str(model_path), data_path=str(model_data_path))

    # API
    proposal_args = {"step_size": 0.2, "num_steps": 3}
    # proposal_args = {"step_size": 0.2}
    # sampler = HMCSMCSampler(target=target, proposal_args=proposal_args)
    # sampler = NUTSParallelMCMC(target=target, proposal_args=proposal_args)
    lkernel = GaussianApproxLKernel(target=target, N=N)
    # sampler = HMCSMCSampler(target=target, proposal_args=proposal_args, lkernel=lkernel)
    proposal_args = {"cov": 1.0}
    # sampler = RWParallelMCMC(target=target, proposal_args=proposal_args)
    sampler = RWSMCSampler(target=target, proposal_args=proposal_args, lkernel=lkernel)
    smc_state = sampler.run(N, K, verbose=True)

    # Estimate moments
    mean, var = estimate_moments(target, smc_state)
    print(f"Mean: {mean}")
    print(f"Variance: {var}")


if __name__ == "__main__":
    main()
