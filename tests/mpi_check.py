"""Run every sampler on several MPI ranks and check it against a closed-form Gaussian.

Run it under MPI, with ``-m mpi4py`` so that an exception on one rank aborts all of them instead
of leaving the others waiting in a collective:

    mpiexec -n 2 python -m mpi4py tests/mpi_check.py

``tests/test_mpi.py`` does this when MPI is available (``pytest -m mpi``). With ``--sequential``
the script runs on one process instead; ``--calibrate`` runs each case over many seeds and
prints the spread of its errors, which is how the tolerances below were chosen.

Checks, for each case:

- every rank reports identical statistics, so every reduction covered all the particles;
- the ranks hold different particles (each has its own random stream);
- the final estimates of the quantities the case estimates reliably are within a tolerance of
  the exact posterior mean, variance and log normalising constant.

The target is a Gaussian prior N(0, 4 I) times a Gaussian likelihood N(x; mu, I), tempered as
log prior + phi * log likelihood. Its posterior is N(0.8 mu, 0.8 I).
"""

import sys
from dataclasses import dataclass

import numpy as np
from scipy.stats import multivariate_normal

import pysmc
from pysmc.executor.sequential import SequentialExecutor

DIM = 2
PRIOR_VAR = 4.0
MU = np.array([1.0, -2.0])
POST_VAR = 1 / (1 / PRIOR_VAR + 1)
POST_MEAN = POST_VAR * MU
LOG_Z = float(np.sum(-0.5 * np.log(2 * np.pi * (PRIOR_VAR + 1)) - 0.5 * MU**2 / (PRIOR_VAR + 1)))
NUM_SAMPLES = 256
PRIOR = multivariate_normal(np.zeros(DIM), PRIOR_VAR * np.eye(DIM))


class Target:
    dim = DIM

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        log_prior = -0.5 * np.sum(x**2, -1) / PRIOR_VAR - 0.5 * DIM * np.log(2 * np.pi * PRIOR_VAR)
        log_lik = -0.5 * np.sum((x - MU) ** 2, -1) - 0.5 * DIM * np.log(2 * np.pi)
        return log_prior + phi * log_lik

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x / PRIOR_VAR - phi * (x - MU)


@dataclass
class Case:
    name: str
    make: object  # (executor, seed) -> sampler
    num_iters: int
    mean_tol: float
    var_tol: float | None = None  # on var / true var - 1; None: not checked
    log_z_tol: float | None = None  # None: not checked
    recycled: bool = False


def smc(**kwargs):
    return lambda executor, seed: pysmc.SMCSampler(Target(), executor=executor, seed=seed, **kwargs)


def tempered(**kwargs):
    return lambda executor, seed: pysmc.TemperedSMCSampler(
        Target(), executor=executor, seed=seed, initial_distribution=PRIOR, **kwargs
    )


# Each tolerance is about 1.5 times the largest error over 100 single-process seeds (see
# --calibrate). The checks skip quantities with known, accepted biases in the Gaussian harness (the
# variance and log Z of RW with the reverse-proposal L-kernel, the log Z of the Gaussian L-kernel,
# the variance of NUTS without accept/reject) and quantities too noisy at N = 256 for a one-seed
# check (the NC-recycled variance with HMC). MCMC-HMC needs about 50 iterations to forget its
# U(0, 1) start, because its 5 x 0.5 trajectories are nearly periodic on this target.
CASES = [
    Case(
        "smc-rw-gaussian-ess",
        smc(lkernel="gaussian_approximation", recycling_scheme="ess"),
        10,
        mean_tol=0.35,
        var_tol=0.25,
        recycled=True,
    ),
    Case("smc-rw-reverse-bnc", smc(recycling_scheme="bnc"), 10, mean_tol=0.7, recycled=True),
    Case(
        "smc-hmc-reverse-nc",
        smc(proposal="hmc", recycling_scheme="nc"),
        10,
        mean_tol=0.05,
        log_z_tol=1.5,
        recycled=True,
    ),
    Case(
        "smc-nuts-gaussian",
        smc(proposal="nuts", lkernel="gaussian_approximation"),
        5,
        mean_tol=0.35,
    ),
    Case(
        "mcmc-hmc",
        lambda executor, seed: pysmc.MCMCSampler(
            Target(), proposal="hmc", executor=executor, seed=seed
        ),
        60,
        mean_tol=0.25,
        var_tol=0.35,
    ),
    Case(
        "adaptive-nuts",
        lambda executor, seed: pysmc.AdaptiveSMCSampler(Target(), executor=executor, seed=seed),
        5,
        mean_tol=0.25,
    ),
    Case(
        "tempered-rw-linear-ess",
        tempered(tempering_scheme="linear", recycling_scheme="ess"),
        15,
        mean_tol=0.25,
        var_tol=0.25,
        log_z_tol=0.35,
        recycled=True,
    ),
    Case(
        "tempered-rw-adaptive-nc",
        tempered(tempering_scheme="adaptive", recycling_scheme="nc"),
        15,
        mean_tol=0.2,
        var_tol=0.3,
        log_z_tol=0.45,
        recycled=True,
    ),
    Case(
        "tempered-hmc-adaptive",
        tempered(proposal="hmc", tempering_scheme="adaptive"),
        10,
        mean_tol=0.45,
        var_tol=0.5,
        log_z_tol=0.45,
    ),
]

STATISTICS = [
    "mean_estimate",
    "variance_estimate",
    "recycled_mean_estimate",
    "recycled_variance_estimate",
    "log_normalising_constant",
    "ess",
    "acceptance_rate",
    "resampled",
    "recycling_constants",
]


def errors(case, executor, seed):
    """Run one case; return its final state, statistics and (mean, variance, log Z) errors."""
    state, stats = case.make(executor, seed).run(NUM_SAMPLES, case.num_iters)
    prefix = "recycled_" if case.recycled else ""
    mean = getattr(stats, prefix + "mean_estimate")[-1]
    var = getattr(stats, prefix + "variance_estimate")[-1]
    return (
        state,
        stats,
        (
            np.max(np.abs(mean - POST_MEAN)),
            np.max(np.abs(var / POST_VAR - 1)),
            abs(stats.log_normalising_constant[-1] - LOG_Z),
        ),
    )


def check(executor):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    failures = []
    for case in CASES:
        state, stats, (mean_err, var_err, log_z_err) = errors(case, executor, seed=1)

        # Every rank must have the same statistics.
        for name in STATISTICS:
            mine = np.asarray(getattr(stats, name))
            if not all(
                np.array_equal(mine, other, equal_nan=True) for other in comm.allgather(mine)
            ):
                failures.append(f"{case.name}: {name} differs between ranks")

        # The ranks must hold different particles.
        positions = comm.allgather(state.positions)
        if executor.num_procs > 1 and any(np.array_equal(positions[0], p) for p in positions[1:]):
            failures.append(f"{case.name}: ranks hold identical particles")

        if mean_err > case.mean_tol:
            failures.append(f"{case.name}: mean error {mean_err:.3f} > {case.mean_tol}")
        if case.var_tol is not None and var_err > case.var_tol:
            failures.append(f"{case.name}: variance error {var_err:.3f} > {case.var_tol}")
        if case.log_z_tol is not None and log_z_err > case.log_z_tol:
            failures.append(f"{case.name}: log Z error {log_z_err:.3f} > {case.log_z_tol}")

        if executor.rank == 0:
            print(f"{case.name:26s} mean {mean_err:.3f}  var {var_err:.3f}  log Z {log_z_err:.3f}")

    if executor.rank == 0:
        from pysmc.resampling import multinomial

        path = "SMCComponents" if multinomial.smccomponents_available else "gathered to rank 0"
        print(f"{executor.num_procs} ranks, parallel resampling: {path}")
    if failures:
        raise AssertionError("\n".join(failures))


def calibrate(num_seeds=100):
    executor = SequentialExecutor()
    print(f"{'case':26s} {'mean error':>22s} {'variance error':>22s} {'log Z error':>22s}")
    print(f"{'':26s}" + "   median   p99    max" * 3)
    for case in CASES:
        errs = np.array([errors(case, executor, seed)[2] for seed in range(num_seeds)])
        summary = np.percentile(errs, [50, 99, 100], axis=0).T
        print(f"{case.name:26s}" + "".join(f"  {m:6.3f} {p:5.3f} {x:6.3f}" for m, p, x in summary))


if __name__ == "__main__":
    if "--calibrate" in sys.argv:
        calibrate()
    elif "--sequential" in sys.argv:
        for case in CASES:
            print(case.name, errors(case, SequentialExecutor(), seed=1)[2])
    else:
        from pysmc.executor.mpi import MPIExecutor

        check(MPIExecutor())
