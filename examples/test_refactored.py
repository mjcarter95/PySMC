import json
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

from pysmc.model.bridgestan import StanModel
from pysmc.api import RWSMCSampler, HMCSMCSampler, NUTSSMCSampler
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel


def main():
    # Sampler configuration
    N = 2**8
    # N = 4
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
    lkernel = GaussianApproxLKernel(target=target, N=N)
    # lkernel = None

    # proposal_args = {"cov": 1.0}
    # sampler = RWSMCSampler(target=target, proposal_args=proposal_args, lkernel=lkernel)

    # proposal_args = {"step_size": 0.2, "num_steps": 3}
    # sampler = HMCSMCSampler(target=target, proposal_args=proposal_args, lkernel=lkernel)

    proposal_args = {"step_size": 0.2}
    sampler = NUTSSMCSampler(target=target, proposal_args=proposal_args, lkernel=lkernel)

    smc_statistics = sampler.run(N, K, verbose=True)
    print(smc_statistics.mean_estimate[-1])
    print(np.sqrt(smc_statistics.variance_estimate[-1]))


if __name__ == "__main__":
    main()
