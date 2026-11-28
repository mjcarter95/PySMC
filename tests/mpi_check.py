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

It also checks that the number of divergent moves is summed over the ranks, that huge log
weights still normalise to weights that sum to 1, that the MPI
weighted mean and covariance match NumPy's, and that resampling
moves extra per-particle arrays and the log densities with their particles, keeps the particle
count, and doesn't evaluate the target.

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
LOG_Z_PER_DIM = -0.5 * np.log(2 * np.pi * (PRIOR_VAR + 1)) - 0.5 * MU**2 / (PRIOR_VAR + 1)
LOG_Z = float(np.sum(LOG_Z_PER_DIM))
NUM_SAMPLES = 256
PRIOR = multivariate_normal(np.zeros(DIM), PRIOR_VAR * np.eye(DIM))


class Target:
    """The target in its first ``dim`` dimensions (all of them by default)."""

    def __init__(self, dim=DIM):
        self.dim = dim
        self.mu = MU[:dim]

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        d = self.dim
        log_prior = -0.5 * np.sum(x**2, -1) / PRIOR_VAR - 0.5 * d * np.log(2 * np.pi * PRIOR_VAR)
        log_lik = -0.5 * np.sum((x - self.mu) ** 2, -1) - 0.5 * d * np.log(2 * np.pi)
        return log_prior + phi * log_lik

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x / PRIOR_VAR - phi * (x - self.mu)


@dataclass
class Case:
    name: str
    make: object  # (executor, seed) -> sampler
    num_iters: int
    mean_tol: float
    var_tol: float | None = None  # on var / true var - 1; None: not checked
    log_z_tol: float | None = None  # None: not checked
    recycled: bool = False
    dim: int = DIM  # the case's sampler targets Target(dim)


def smc(**kwargs):
    return lambda executor, seed: pysmc.SMCSampler(Target(), executor=executor, seed=seed, **kwargs)


def tempered(**kwargs):
    return lambda executor, seed: pysmc.TemperedSMCSampler(
        Target(), executor=executor, seed=seed, initial_distribution=PRIOR, **kwargs
    )


# HMC with its default step size and number of steps, both jittered at every move.
HMC_JITTER = {"step_size_jitter": 0.5, "num_steps_jitter": 0.5}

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
        "smc-hmc-jitter-nc",
        smc(proposal="hmc", proposal_args=HMC_JITTER, recycling_scheme="nc"),
        10,
        mean_tol=0.08,
        var_tol=0.35,
        log_z_tol=1.8,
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
    # A 1-D target, whose single momentum draws SciPy returns as a scalar (#114)
    Case(
        "adaptive-nuts-1d",
        lambda executor, seed: pysmc.AdaptiveSMCSampler(Target(1), executor=executor, seed=seed),
        5,
        mean_tol=0.25,
        var_tol=0.45,
        dim=1,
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
        "tempered-rw-adaptive-brentq",
        tempered(
            tempering_scheme="adaptive",
            recycling_scheme="nc",
            tempering_args={"solver": "brentq"},
        ),
        15,
        mean_tol=0.2,
        var_tol=0.3,
        log_z_tol=0.45,
        recycled=True,
    ),
    Case(
        "tempered-rw-metric-moves",
        tempered(proposal="rw", tempering_scheme="adaptive", adaptation="metric", moves="adaptive"),
        10,
        mean_tol=0.38,
        var_tol=0.56,
        log_z_tol=0.35,
    ),
    Case(
        "tempered-hmc-metric-moves",
        tempered(
            proposal="hmc", tempering_scheme="adaptive", adaptation="metric", moves="adaptive"
        ),
        10,
        mean_tol=0.38,
        var_tol=0.7,
        log_z_tol=0.48,
    ),
    Case(
        "tempered-rw-pretuning",
        tempered(proposal="rw", tempering_scheme="adaptive", adaptation="pretuning"),
        10,
        mean_tol=0.42,
        var_tol=0.56,
        log_z_tol=0.44,
    ),
    Case(
        "tempered-hmc-pretuning",
        tempered(proposal="hmc", tempering_scheme="adaptive", adaptation="pretuning"),
        10,
        mean_tol=0.4,
        var_tol=0.72,
        log_z_tol=0.41,
    ),
    Case(
        "tempered-rw-ft",
        tempered(proposal="rw", tempering_scheme="adaptive", adaptation="ft"),
        10,
        mean_tol=0.31,
        var_tol=0.65,
        log_z_tol=0.48,
    ),
    Case(
        "tempered-hmc-ft",
        tempered(proposal="hmc", tempering_scheme="adaptive", adaptation="ft"),
        10,
        mean_tol=0.31,
        var_tol=0.76,
        log_z_tol=0.48,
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
    "num_divergent",
]

# Tempered samplers only: the moves and the adapted metric must be the same on every rank, since
# they represent the whole sample set.
TEMPERED_STATISTICS = [
    "num_moves",
    "num_evaluations",
    "max_moves_hit",
    "metric",
    "trial_max",
    "fitted_step_size",
    "max_num_steps",
    "step_size_mean",
    "step_size_sd",
    "num_steps_mean",
    "num_trial_evaluations",
    "tuning_fallback",
    "mean_score",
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
            np.max(np.abs(mean - POST_MEAN[: case.dim])),
            np.max(np.abs(var / POST_VAR - 1)),
            abs(stats.log_normalising_constant[-1] - np.sum(LOG_Z_PER_DIM[: case.dim])),
        ),
    )


def check_resampling(executor, failures):
    """Resampling under MPI moves extra per-particle arrays with their particles, keeps the
    particle count, and doesn't evaluate the target."""
    from mpi4py import MPI

    from pysmc.importance_sampling import normalise_weights
    from pysmc.resampling import SystematicResampling
    from pysmc.state import SMCState

    class Counting(Target):
        calls = 0

        def logpdf(self, x, phi=1.0):
            Counting.calls += 1
            return super().logpdf(x, phi)

    rng = np.random.default_rng(100 + executor.rank)
    state = SMCState(Counting(), NUM_SAMPLES, executor)
    n_local = state.num_particles_local
    state.positions = rng.normal(size=(n_local, DIM))
    state.momenta = rng.normal(size=(n_local, DIM))
    state.log_pdfs = state.target.logpdf(state.positions)
    state.log_pdf_grads = state.target.logpdfgrad(state.positions)
    state.log_weights = 2.0 * rng.normal(size=n_local)
    state.normalised_weights, state.log_normalising_constant = normalise_weights(
        state.log_weights, executor
    )
    label = 10.0 * state.positions[:, 0] + 3.0  # a function of each particle's position
    Counting.calls = 0

    resampler = SystematicResampling(executor=executor, rng=np.random.default_rng(7))
    state, (label,) = resampler.resample(state, label)

    if Counting.calls:
        failures.append("resampling: the target was evaluated")
    if state.positions.shape != (n_local, DIM) or label.shape != (n_local,):
        failures.append("resampling: shapes changed")
    if not np.array_equal(label, 10.0 * state.positions[:, 0] + 3.0):
        failures.append("resampling: an extra array did not move with its particles")
    if not np.array_equal(state.log_pdfs, Target().logpdf(state.positions)):
        failures.append("resampling: log densities did not move with their particles")
    if MPI.COMM_WORLD.allreduce(len(state.positions)) != NUM_SAMPLES:
        failures.append("resampling: the particle count changed")


def random_copies(rng, n, kind):
    """Copy counts for n particles that sum to n, in one of several shapes."""
    if kind == "one":  # every copy on one particle
        copies = np.zeros(n, dtype=np.int64)
        copies[rng.integers(n)] = n
        return copies
    if kind == "identity":
        return np.ones(n, dtype=np.int64)
    if kind == "sparse":  # a few particles share the copies
        p = np.zeros(n)
        p[rng.choice(n, size=max(1, n // 16), replace=False)] = 1.0
        return rng.multinomial(n, p / p.sum()).astype(np.int64)
    return rng.multinomial(n, rng.dirichlet(np.full(n, 0.3))).astype(np.int64)


def check_redistribution_order(executor, failures):
    """Redistribution leaves every slot with the ancestor np.repeat gives it on one process, for
    many block sizes and copy patterns."""
    from mpi4py import MPI

    from pysmc.resampling.distributed import fixed_size_redistribution

    comm = MPI.COMM_WORLD
    for n_local in (1, 2, 4, 8, 32):
        n = n_local * executor.num_procs
        for trial in range(40):
            kind = ("one", "identity", "sparse", "dirichlet")[trial % 4]
            rng = np.random.default_rng([n, trial])  # the same on every rank
            copies = random_copies(rng, n, kind)
            ids = np.arange(n, dtype=np.int64)
            rows = np.column_stack([ids, ~ids, ids * 3])  # several words per particle
            block = slice(executor.rank * n_local, (executor.rank + 1) * n_local)
            got = fixed_size_redistribution(comm, rows[block], copies[block])
            expected = np.repeat(rows, copies, axis=0)[block]
            if not np.array_equal(got, expected):
                failures.append(
                    f"redistribution: slots differ from np.repeat (n_local={n_local}, {kind})"
                )
                return


def check_systematic_copies(executor, failures):
    """The copy counts under MPI are those of one process on the gathered weights."""
    from mpi4py import MPI

    from pysmc.executor.sequential import SequentialExecutor
    from pysmc.resampling.systematic import systematic_copies

    n_local = NUM_SAMPLES // executor.num_procs
    for trial in range(20):
        rng = np.random.default_rng([trial])
        w = rng.dirichlet(np.full(NUM_SAMPLES, 0.2 if trial % 2 else 5.0))
        u = rng.uniform()
        block = slice(executor.rank * n_local, (executor.rank + 1) * n_local)
        copies = systematic_copies(w[block], u, NUM_SAMPLES, executor)
        expected = systematic_copies(w, u, NUM_SAMPLES, SequentialExecutor())[block]
        if not np.array_equal(copies, expected):
            failures.append("systematic copies: differ from the single-process counts")
            return
        if MPI.COMM_WORLD.allreduce(int(copies.sum())) != NUM_SAMPLES:
            failures.append("systematic copies: don't sum to N")
            return


def check_weighted_mean_covar(executor, failures):
    """The MPI weighted mean and covariance match np.average and np.cov on the gathered data."""
    from mpi4py import MPI

    rng = np.random.default_rng(200 + executor.rank)
    X = rng.normal(size=(NUM_SAMPLES // executor.num_procs, 4))
    w = rng.uniform(size=len(X))
    w[::7] = 0.0  # excluded particles, as in the Gaussian L-kernel
    mean, cov = executor.weighted_mean_covar(X, w)
    X_all = np.concatenate(MPI.COMM_WORLD.allgather(X))
    w_all = np.concatenate(MPI.COMM_WORLD.allgather(w))
    if not np.allclose(mean, np.average(X_all, axis=0, weights=w_all), rtol=1e-12, atol=1e-14):
        failures.append("weighted_mean_covar: the mean differs from np.average")
    if not np.allclose(cov, np.cov(X_all, rowvar=False, aweights=w_all), rtol=1e-12, atol=1e-14):
        failures.append("weighted_mean_covar: the covariance differs from np.cov")


def check_reductions_match_one_process(executor, failures):
    """Every reduction over the particles matches the single-process one on the gathered data,
    to rounding."""
    from mpi4py import MPI

    from pysmc.executor.sequential import SequentialExecutor

    rng = np.random.default_rng(300 + executor.rank)
    n_local = NUM_SAMPLES // executor.num_procs
    X = rng.normal(size=(n_local, 4)) * 10.0 ** rng.integers(-8, 9, size=(n_local, 1))
    w = rng.uniform(size=n_local)
    w[::5] = 0.0
    x = rng.normal(size=n_local) * 50
    keep = rng.uniform(size=n_local) < 0.7
    gathered = [np.concatenate(MPI.COMM_WORLD.allgather(a)) for a in (X, w, x, keep)]
    one = SequentialExecutor()
    pairs = {
        "total": (executor.total(X), one.total(gathered[0])),
        "weighted_sum": (executor.weighted_sum(X, w), one.weighted_sum(gathered[0], gathered[1])),
        "logsumexp": (
            executor.logsumexp(x, where=keep),
            one.logsumexp(gathered[2], where=gathered[3]),
        ),
        "ess": (
            executor.ess(w / executor.total(w)),
            one.ess(gathered[1] / one.total(gathered[1])),
        ),
        "weighted_mean_covar": (
            np.concatenate([np.ravel(a) for a in executor.weighted_mean_covar(X, w)]),
            np.concatenate(
                [np.ravel(a) for a in one.weighted_mean_covar(gathered[0], gathered[1])]
            ),
        ),
    }
    for name, (got, expected) in pairs.items():
        if not np.allclose(got, expected, rtol=1e-12, atol=0):
            failures.append(f"{name}: differs from the single-process result beyond rounding")


def check_pretuning_draws(executor, failures):
    """Pre-tuning draws each particle's values from all ranks' trials, not only its own."""
    from pysmc.adaption import PreTuning
    from pysmc.proposal import HMCProposal
    from pysmc.state import SMCState

    if executor.num_procs == 1:
        return
    rng = np.random.default_rng(300 + executor.rank)
    target = Target()
    num_local = NUM_SAMPLES // executor.num_procs
    state = SMCState(target, NUM_SAMPLES, executor)
    state.positions = POST_MEAN + np.sqrt(POST_VAR) * rng.standard_normal((num_local, DIM))
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.momenta = np.zeros_like(state.positions)
    state.normalised_weights = np.full(num_local, 1 / NUM_SAMPLES)
    state.log_weights = np.log(state.normalised_weights)
    kernel = HMCProposal(target, 0.1, 3, rng=rng)
    tuning = PreTuning("hmc", DIM, executor, rng)
    tuning.tune(state, kernel)
    own = (tuning.last_trial["index"] // num_local) == executor.rank
    if own.all():
        failures.append(f"pretuning: rank {executor.rank} drew only its own trials")


def check_ft_draws(executor, failures):
    """FT draws each particle's values from the scored pool of all ranks, not only its own."""
    from pysmc.adaption import FTTuning, TemperingAdaptation
    from pysmc.proposal import HMCProposal
    from pysmc.state import SMCState

    if executor.num_procs == 1:
        return
    rng = np.random.default_rng(400 + executor.rank)
    target = Target()
    num_local = NUM_SAMPLES // executor.num_procs
    state = SMCState(target, NUM_SAMPLES, executor)
    state.positions = POST_MEAN + np.sqrt(POST_VAR) * rng.standard_normal((num_local, DIM))
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.momenta = np.zeros_like(state.positions)
    state.normalised_weights = np.full(num_local, 1 / NUM_SAMPLES)
    state.log_weights = np.log(state.normalised_weights)
    kernel = HMCProposal(target, 0.1, 3, rng=rng)
    tuning = FTTuning("hmc", DIM, executor, rng, initial_max=0.5)
    adaptation = TemperingAdaptation(kernel, executor, step_size_tuning=tuning)
    for _ in range(2):  # the first temperature scores, the second draws from the pool
        adaptation.adapt(state)
        adaptation.move(state)
    if tuning.pool["score"].size != NUM_SAMPLES:
        failures.append("ft: the pool doesn't hold every rank's scored values")
    own = (tuning.last_index // num_local) == executor.rank
    if own.all():
        failures.append(f"ft: rank {executor.rank} drew only its own values")


def check_experimental_lkernels(executor, failures):
    """The leave-one-out and mixture L-kernels and the Pareto k-hat use every rank's particles:
    each matches the single-process result on the gathered particles."""
    from mpi4py import MPI

    from pysmc.lkernel import GaussianApproxLOOLKernel, GaussianMixtureApproxLKernel
    from pysmc.postprocessing.pareto import pareto_khat_of_state
    from pysmc.state import SMCState

    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(300 + executor.rank)
    state = SMCState(Target(), NUM_SAMPLES, executor)
    n = state.num_particles_local
    state.positions_old = rng.normal(size=(n, DIM))
    state.positions = state.positions_old + 0.3 * rng.normal(size=(n, DIM))
    state.momenta = rng.normal(size=(n, DIM)) + 0.5 * state.positions
    state.log_pdfs = Target().logpdf(state.positions)
    state.log_weights = rng.normal(scale=2.0, size=n)
    if executor.rank == 0:
        state.log_pdfs[1] = -np.inf  # excluded from the fits

    sequential = SequentialExecutor()
    full = SMCState(Target(), NUM_SAMPLES, sequential)
    for name in ("positions_old", "positions", "momenta", "log_pdfs", "log_weights"):
        setattr(full, name, np.concatenate(comm.allgather(getattr(state, name))))
    mine = slice(executor.rank * n, (executor.rank + 1) * n)

    kernels = {
        "loo": (GaussianApproxLOOLKernel(executor), GaussianApproxLOOLKernel(sequential)),
        "mixture": (
            GaussianMixtureApproxLKernel(executor=executor, rng=np.random.default_rng(5)),
            GaussianMixtureApproxLKernel(executor=sequential, rng=np.random.default_rng(5)),
        ),
    }
    for name, (parallel, single) in kernels.items():
        for kind in ("rw", "hmc"):
            got = getattr(parallel, f"calculate_{kind}")(state)
            expected = getattr(single, f"calculate_{kind}")(full)[mine]
            if not np.allclose(got, expected, rtol=1e-8, atol=1e-10):
                failures.append(f"{name} L-kernel ({kind}) differs from one process")
    if not np.isclose(
        pareto_khat_of_state(state, executor), pareto_khat_of_state(full, sequential)
    ):
        failures.append("pareto k-hat differs from one process")


def check_huge_log_weights(executor, failures):
    """Huge log weights, at which log N is lost to rounding in log Z, still normalise to weights
    that sum to 1 over the ranks, also when one rank has no finite log weight."""
    from mpi4py import MPI

    from pysmc.importance_sampling import normalise_weights

    n_local = NUM_SAMPLES // executor.num_procs
    weights, _ = normalise_weights(np.full(n_local, -4e110), executor)
    if not np.allclose(weights, 1 / NUM_SAMPLES, rtol=1e-12):
        failures.append("huge log weights: equal log weights don't normalise to 1/N")

    log_weights = np.full(n_local, -4e110 if executor.rank > 0 else -np.inf)
    weights, _ = normalise_weights(log_weights, executor)
    total = MPI.COMM_WORLD.allreduce(np.sum(weights))
    rank_0_zero = executor.rank > 0 or np.all(weights == 0)
    if executor.num_procs > 1 and not (np.isclose(total, 1.0) and rank_0_zero):
        failures.append("huge log weights: the weights don't sum to 1 when a rank has none")


def check_divergences(executor, failures):
    """``num_divergent`` is the sum over the ranks of each rank's divergent moves, on a target
    where some HMC and NUTS trajectories diverge."""
    from mpi4py import MPI

    class Steep:
        dim = DIM

        def logpdf(self, x, phi=1.0):
            with np.errstate(all="ignore"):
                x = np.asarray(x)
                return -0.5 * np.sum(x**2, -1) - phi * np.sum(np.cosh(3 * x), -1)

        def logpdfgrad(self, x, phi=1.0):
            with np.errstate(all="ignore"):
                x = np.asarray(x)
                return -x - phi * 3 * np.sinh(3 * x)

    for name, proposal, args in (
        ("hmc", "hmc", {"step_size": 0.5, "num_steps": 5}),
        ("nuts", "nuts", {"step_size": 0.8}),
    ):
        sampler = pysmc.SMCSampler(
            Steep(), proposal=proposal, proposal_args=args, executor=executor, seed=3
        )
        kernel, local = sampler.forward_kernel, []
        propose = kernel.propose

        def recording(smc_state, kernel=kernel, propose=propose, local=local):
            smc_state = propose(smc_state)
            local.append(int(np.sum(kernel.last_divergent)))
            return smc_state

        kernel.propose = recording
        _, stats = sampler.run(NUM_SAMPLES, 5)
        total = np.sum(MPI.COMM_WORLD.allgather(local), axis=0)
        if not np.array_equal(stats.num_divergent, total):
            failures.append(f"divergences-{name}: num_divergent is not the sum over the ranks")
        if not total.sum() > 0:
            failures.append(f"divergences-{name}: no divergent moves to count")


def check(executor):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    failures = []
    check_resampling(executor, failures)
    check_redistribution_order(executor, failures)
    check_systematic_copies(executor, failures)
    check_weighted_mean_covar(executor, failures)
    check_reductions_match_one_process(executor, failures)
    check_pretuning_draws(executor, failures)
    check_ft_draws(executor, failures)
    check_experimental_lkernels(executor, failures)
    check_divergences(executor, failures)
    check_huge_log_weights(executor, failures)
    for case in CASES:
        state, stats, (mean_err, var_err, log_z_err) = errors(case, executor, seed=1)

        # Every rank must have the same statistics.
        names = STATISTICS + [n for n in TEMPERED_STATISTICS if hasattr(stats, n)]
        for name in names:
            if getattr(stats, name) is None:  # e.g. no adapted metric
                continue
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
        print(f"{executor.num_procs} ranks: all checks run")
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
