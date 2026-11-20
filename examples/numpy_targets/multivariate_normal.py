"""Sample a 10-dimensional Gaussian with RW, HMC and NUTS SMC samplers.

The target N(8, I) is far from the N(0, I) the sampler is initialised from, so the samplers
have to move the particles a long way before their estimates settle.
"""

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
        return egrad(self.logpdf)(x)


def main():
    num_samples = 32 if QUICK else 2**8
    num_iters = 3 if QUICK else 50
    dim = 10
    target = Target(dim=dim, mean=np.full(dim, 8.0), cov=np.eye(dim))

    proposals = {
        "RW": ("rw", {"cov": 0.5}),
        "HMC": ("hmc", {"step_size": 0.3, "num_steps": 5}),
        "NUTS": ("nuts", {"step_size": 0.3}),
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

        print(f"{name}: finished sampling in {stats.run_time:.2f} seconds")
        print(f"{name} mean: {stats.recycled_mean_estimate[-1]}")
        print(f"{name} SD:   {np.sqrt(stats.recycled_variance_estimate[-1])}\n")


if __name__ == "__main__":
    main()
