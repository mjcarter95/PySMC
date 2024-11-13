import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
from time import time

from pysmc.importance_sampling import estimate_moments
from pysmc.api import SMCSampler
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel


class Target():
    def __init__(self, dim, mean, cov):
        self.mean = mean
        self.cov = cov
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.mean, cov=self.cov)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x)


def sample_and_estimate(target, sampler, N, K):
    smc_state, smc_statistics = sampler.run(N, K, verbose=True)
    print(f"Time taken: {smc_statistics.run_time:.5f}s")
    print(f"Mean: {smc_statistics.mean_estimate[-1]}")
    print(f"Recycled Mean: {smc_statistics.recycled_mean_estimate[-1]}")
    print(f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}")
    print(f"Recycled Variance: {np.sqrt(smc_statistics.recycled_variance_estimate[-1])}")
    print("-"*50, end="\n\n")


def main():
    # Sampler configuration
    N = 256  # Number of samples
    K = 25  # Number of iterations
    recycling_scheme = "ess"

    # Specify model
    dim = 5
    mean = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
    cov = np.eye(dim)
    target = Target(dim, mean, cov)

    # Sample from target distribution using Random Walk MCMC
    print("Random Walk SMC Sampler")
    proposal_args = {"cov": 1.0}
    sampler = SMCSampler(target=target, proposal="rw", proposal_args=proposal_args, recycling_scheme=recycling_scheme)
    sample_and_estimate(target, sampler, N, K)

    # Sample from target distribution using Hamiltonian MCMC
    print("Hamiltonian SMC Sampler")
    proposal_args = {"step_size": 0.2, "num_steps": 3}
    sampler = SMCSampler(target=target, proposal="hmc", proposal_args=proposal_args, recycling_scheme=recycling_scheme)
    sample_and_estimate(target, sampler, N, K)

    # Sample from target distribution using No-U-Turn Sampler
    print("No-U-Turn SMC Sampler")
    proposal_args = {"step_size": 0.2}
    sampler = SMCSampler(target=target, proposal="nuts", proposal_args=proposal_args, recycling_scheme=recycling_scheme)
    sample_and_estimate(target, sampler, N, K)


if __name__ == "__main__":
    main()
