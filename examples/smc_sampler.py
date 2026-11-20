import os

import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

from pysmc import SMCSampler

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"


class Target:
    def __init__(self, dim, mean, cov):
        self.mean = mean
        self.cov = cov
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.mean, cov=self.cov)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x)


def sample_and_estimate(target, sampler, num_samples, num_steps, true_mean, true_variance):
    def mse(x, y):
        return np.mean((x - y) ** 2)

    smc_state, smc_statistics = sampler.run(num_samples, num_steps, verbose=True)
    print(f"Time taken: {smc_statistics.run_time:.5f}s")
    print(
        f"Mean: {smc_statistics.mean_estimate[-1]}, MSE: {mse(smc_statistics.mean_estimate[-1], true_mean)}"
    )
    print(
        f"Recycled Mean: {smc_statistics.recycled_mean_estimate[-1]}, MSE: {mse(smc_statistics.recycled_mean_estimate[-1], true_mean)}"
    )
    print(
        f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.variance_estimate[-1]), np.sqrt(true_variance))}"
    )
    print(
        f"Recycled Variance: {np.sqrt(smc_statistics.recycled_variance_estimate[-1])}, MSE: {mse(np.sqrt(smc_statistics.recycled_variance_estimate[-1]), np.sqrt(true_variance))}"
    )
    print("-" * 50, end="\n\n")


def main():
    # Sampler configuration
    num_samples = 32 if QUICK else 256  # Number of samples
    num_steps = 3 if QUICK else 25  # Number of iterations
    recycling_scheme = "ess"  # Recycling scheme
    lkernel = "gaussian_approximation"  # Backward kernel

    # Specify model
    dim = 5
    mean = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
    cov = np.eye(dim)
    target = Target(dim, mean, cov)

    # Sample from target distribution using Random Walk MCMC
    print("Random Walk SMC Sampler")
    proposal_args = {"cov": 1.0}
    sampler = SMCSampler(
        target=target,
        proposal="rw",
        lkernel=lkernel,
        proposal_args=proposal_args,
        recycling_scheme=recycling_scheme,
    )
    sample_and_estimate(target, sampler, num_samples, num_steps, mean, 1.0)

    # Sample from target distribution using Hamiltonian MCMC
    print("Hamiltonian SMC Sampler")
    proposal_args = {"step_size": 0.2, "num_steps": 3}
    sampler = SMCSampler(
        target=target,
        proposal="hmc",
        lkernel=lkernel,
        proposal_args=proposal_args,
        recycling_scheme=recycling_scheme,
    )
    sample_and_estimate(target, sampler, num_samples, num_steps, mean, 1.0)

    # Sample from target distribution using No-U-Turn Sampler
    print("No-U-Turn SMC Sampler")
    proposal_args = {"step_size": 0.2}
    sampler = SMCSampler(
        target=target,
        proposal="nuts",
        lkernel=lkernel,
        proposal_args=proposal_args,
        recycling_scheme=recycling_scheme,
    )
    sample_and_estimate(target, sampler, num_samples, num_steps, mean, 1.0)


if __name__ == "__main__":
    main()
