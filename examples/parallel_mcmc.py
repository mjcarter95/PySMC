import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

from pysmc.api import RWParallelMCMC, HMCParallelMCMC, NUTSParallelMCMC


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
    mcmc_statistics = sampler.run(N, K, verbose=True)
    print(f"Time taken: {mcmc_statistics.run_time:.5f}s")
    print(f"Mean: {mcmc_statistics.mean_estimate[-1]}")
    print(f"Variance: {mcmc_statistics.variance_estimate[-1]}")
    print("-"*50, end="\n\n")


def main():
    # Sampler configuration
    N = 2**8  # Number of parallel MCMC chains
    K = 50  # Number of iterations

    # Specify model
    dim = 5
    mean = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
    cov = np.eye(dim)
    target = Target(dim, mean, cov)

    # Sample from target distribution using Random Walk MCMC
    print("Random Walk MCMC")
    proposal_args = {"cov": 1.0}
    sampler = RWParallelMCMC(target=target, proposal_args=proposal_args)
    sample_and_estimate(target, sampler, N, K)

    # Sample from target distribution using Hamiltonian MCMC
    print("Hamiltonian MCMC")
    proposal_args = {"step_size": 0.2, "num_steps": 3}
    sampler = HMCParallelMCMC(target=target, proposal_args=proposal_args)
    sample_and_estimate(target, sampler, N, K)

    # Sample from target distribution using No-U-Turn Sampler
    print("No-U-Turn Sampler")
    proposal_args = {"step_size": 0.2}
    sampler = NUTSParallelMCMC(target=target, proposal_args=proposal_args)
    sample_and_estimate(target, sampler, N, K)


if __name__ == "__main__":
    main()
