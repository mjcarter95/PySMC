import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
from time import time

from pysmc.api import MCMCSampler, SMCSampler
from pysmc.executor.mpi import MPIExecutor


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
    if sampler.executor.rank == 0:
        print(f"Time taken: {smc_statistics.run_time:.5f}s")
        print(f"Mean: {smc_statistics.mean_estimate[-1]}")
        print(f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}")
        print("-"*50, end="\n\n")


def main():
    executor = MPIExecutor()

    # Sampler configuration
    N = 256  # Number of samples
    K = 50  # Number of iterations

    # Specify model
    dim = 5
    mean = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
    cov = np.eye(dim)
    target = Target(dim, mean, cov)

    # # Sample from target distribution using parallel MCMC sampler
    # if executor.rank == 0:
    #     print("Parallel MCMC Sampler")
    # proposal_args = {"step_size": 0.2}
    # sampler = MCMCSampler(target=target, proposal="nuts", proposal_args=proposal_args, executor=executor)
    # sample_and_estimate(target, sampler, N, K)

    # Sample from target distribution using parallel SMC sampler
    if executor.rank == 0:
        print("Parallel SMC Sampler")
    proposal_args = {"step_size": 0.2}
    sampler = SMCSampler(target=target, proposal="nuts", proposal_args=proposal_args, executor=executor)
    sample_and_estimate(target, sampler, N, K)


if __name__ == "__main__":
    main()
