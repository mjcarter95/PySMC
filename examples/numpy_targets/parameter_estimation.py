"""Estimate the mean and variance of a Gaussian from data with RW, HMC and NUTS SMC samplers.

The data are 4096 draws from N(mu, diag(sigma^2)) with mu = (-4, -2, 0, 2, 4) and sigma = 1.
The parameter vector x = (mu, v) holds the 5 means followed by the 5 variances, with v = |x|
so that every x gives a valid variance. With a flat prior, the posterior concentrates on the
sample mean and sample variance of the data.
"""

import os

import autograd.numpy as np
from autograd import elementwise_grad as egrad

from pysmc import SMCSampler

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"


class Target:
    def __init__(self, mean, variance, num_data=2**12, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        self.num_params = len(mean)
        self.dim = 2 * self.num_params
        data = rng.normal(mean, np.sqrt(variance), size=(num_data, self.num_params))
        print(f"Generated {num_data} samples from the data distribution")

        # Sufficient statistics: the log-likelihood depends on the data only through these.
        self.num_data = num_data
        self.data_mean = data.mean(axis=0)
        self.data_second_moment = (data**2).mean(axis=0)

    def logpdf(self, x, phi=1.0):
        mean = x[..., : self.num_params]
        variance = np.abs(x[..., self.num_params :])
        # sum_j (y_j - mean)^2 = n * (E[y^2] - 2 * mean * E[y] + mean^2), per dimension
        squared_error = self.num_data * (
            self.data_second_moment - 2 * mean * self.data_mean + mean**2
        )
        loglik = -0.5 * (squared_error / variance + self.num_data * np.log(2 * np.pi * variance))
        return phi * np.sum(loglik, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return egrad(self.logpdf)(x, phi)


def main():
    num_samples = 32 if QUICK else 2**9
    num_iters = 3 if QUICK else 50
    rng = np.random.default_rng(0)
    target = Target(mean=np.array([-4.0, -2.0, 0.0, 2.0, 4.0]), variance=np.ones(5), rng=rng)
    split = target.num_params

    proposals = {
        "RW": ("rw", {"cov": 0.05}),
        "HMC": ("hmc", {"step_size": 0.01, "num_steps": 5}),
        "NUTS": ("nuts", {"step_size": 0.01}),
    }
    for name, (proposal, proposal_args) in proposals.items():
        sampler = SMCSampler(
            target,
            proposal=proposal,
            proposal_args=proposal_args,
            lkernel="gaussian_approximation",
            recycling_scheme="ess",
            seed=0,
        )
        _, stats = sampler.run(num_samples, num_iters)
        estimate = stats.recycled_mean_estimate[-1]

        print(f"{name}: finished sampling in {stats.run_time:.2f} seconds")
        print(f"{name} estimated mean:     {estimate[:split]}")
        print(f"{name} estimated variance: {np.abs(estimate[split:])}\n")

    print(f"Sample mean of the data:     {target.data_mean}")
    print(f"Sample variance of the data: {target.data_second_moment - target.data_mean**2}")


if __name__ == "__main__":
    main()
