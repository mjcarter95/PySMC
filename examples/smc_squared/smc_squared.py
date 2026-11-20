"""SMC^2: estimate the parameters of a state-space model with a particle-filter likelihood.

The data come from the scalar linear-Gaussian state-space model

    x_t = F x_{t-1} + N(0, Q),    y_t = x_t + N(0, R),

with F = 0.8, Q = 1 and R = 0.5^2. The parameters are theta = (F, log sqrt(R)), with a N(0, I)
prior. The SMC sampler's target evaluates the log-likelihood with a bootstrap particle filter,
so each evaluation is a noisy, unbiased (on the natural scale) estimate: a pseudo-marginal
"SMC^2" sampler. The particle filter has no gradient, so the sampler uses a random walk.

For reference, the script also prints the exact posterior mean, computed on a grid with the
Kalman filter's exact log-likelihood.
"""

import os

import numpy as np

from pysmc import SMCSampler

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"

TRUE_F = 0.8
TRUE_LOG_SD = float(np.log(0.5))
Q = 1.0


def simulate(num_steps, F, measurement_sd, rng):
    x = np.zeros(num_steps)
    x[0] = rng.normal(0, np.sqrt(Q / (1 - F**2)))
    for t in range(1, num_steps):
        x[t] = F * x[t - 1] + rng.normal(0, np.sqrt(Q))
    return x + rng.normal(0, measurement_sd, size=num_steps)


def log_normal(y, mean, var):
    return -0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var)


def particle_filter_loglik(y, F, measurement_sd, num_particles, rng):
    """Bootstrap particle filter estimate of log p(y | F, R)."""
    if abs(F) >= 1:
        return -np.inf  # the state process is not stationary
    R = measurement_sd**2
    x = rng.normal(0, np.sqrt(Q / (1 - F**2)), size=num_particles)
    loglik = 0.0
    for t in range(len(y)):
        if t > 0:
            x = F * x + rng.normal(0, np.sqrt(Q), size=num_particles)
        log_w = log_normal(y[t], x, R)
        max_log_w = np.max(log_w)
        w = np.exp(log_w - max_log_w)
        loglik += max_log_w + np.log(np.mean(w))
        x = x[rng.choice(num_particles, size=num_particles, p=w / np.sum(w))]
    return loglik


def kalman_loglik(y, F, measurement_sd):
    """Exact log p(y | F, R) from the Kalman filter."""
    if abs(F) >= 1:
        return -np.inf
    R = measurement_sd**2
    mean, var = 0.0, Q / (1 - F**2)
    loglik = 0.0
    for t in range(len(y)):
        if t > 0:
            mean, var = F * mean, F**2 * var + Q
        loglik += log_normal(y[t], mean, var + R)
        gain = var / (var + R)
        mean, var = mean + gain * (y[t] - mean), (1 - gain) * var
    return loglik


class SMCSquaredTarget:
    """Posterior over theta = (F, log measurement SD), with a particle-filter likelihood."""

    dim = 2

    def __init__(self, y, num_pf_particles, rng):
        self.y = y
        self.num_pf_particles = num_pf_particles
        self.rng = rng

    def logpdf(self, x, phi=1.0):
        x = np.atleast_2d(x)
        logprior = -0.5 * np.sum(x**2, axis=1)
        loglik = np.array(
            [
                particle_filter_loglik(
                    self.y, theta[0], np.exp(theta[1]), self.num_pf_particles, self.rng
                )
                for theta in x
            ]
        )
        return logprior + phi * loglik

    def logpdfgrad(self, x, phi=1.0):
        # The particle-filter likelihood has no gradient. The random-walk proposal does not use
        # it, but the sampler state stores one, so return zeros.
        return np.zeros_like(np.atleast_2d(x), dtype=float)


def grid_posterior_mean(y):
    F_grid = np.linspace(0.0, 0.99, 100)
    log_sd_grid = np.linspace(-2.0, 0.5, 100)
    log_post = np.array(
        [
            [kalman_loglik(y, F, np.exp(s)) - 0.5 * (F**2 + s**2) for s in log_sd_grid]
            for F in F_grid
        ]
    )
    post = np.exp(log_post - np.max(log_post))
    post /= np.sum(post)
    return np.array([np.sum(post.sum(axis=1) * F_grid), np.sum(post.sum(axis=0) * log_sd_grid)])


def main():
    rng = np.random.default_rng(0)
    y = simulate(100, TRUE_F, np.exp(TRUE_LOG_SD), rng)
    target = SMCSquaredTarget(y, num_pf_particles=20 if QUICK else 200, rng=rng)

    sampler = SMCSampler(
        target,
        proposal="rw",
        proposal_args={"cov": 0.01},
        lkernel="gaussian_approximation",
        recycling_scheme="ess",
        seed=1,
    )
    _, stats = sampler.run(32 if QUICK else 128, 3 if QUICK else 15, verbose=True)

    print(f"Finished sampling in {stats.run_time:.1f} seconds")
    print(f"True parameters (F, log measurement SD):  {[TRUE_F, round(TRUE_LOG_SD, 3)]}")
    print(f"Exact posterior mean (Kalman, on a grid): {grid_posterior_mean(y)}")
    print(f"SMC^2 posterior mean estimate:            {stats.recycled_mean_estimate[-1]}")
    print(
        f"SMC^2 posterior SD estimate:              {np.sqrt(stats.recycled_variance_estimate[-1])}"
    )


if __name__ == "__main__":
    main()
