"""End-to-end correctness of complete samplers on a Gaussian posterior.

The target is a 3D Bayesian model with a standard normal prior and a correlated Gaussian
likelihood, so the posterior mean, covariance and normalising constant (evidence) are known in
closed form. Tempered samplers use pi_phi(x) ∝ prior(x) * likelihood(x)^phi, matching the
convention used by the tempering schemes (``logpdf(x, phi=0)`` is the prior).

Each case runs a complete sampler on ``NUM_REPLICATES`` independent seeds. An estimate passes if
the average over replicates is within ``Z_THRESHOLD`` standard errors of the exact value, where
the standard error is estimated from the spread across replicates. A power check makes sure each
case can detect a bias of ``MAX_DETECTABLE_BIAS``, so a noisy estimator cannot pass just because
its standard error is large.

The normalising constant is checked on the natural scale, because the SMC estimator Z_hat is
unbiased for Z while log(Z_hat) is not.

Combinations that currently give the wrong answer are marked as strict expected failures; the
reason states the observed error. Remove the marker when the behaviour is corrected.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc.adaption.ft import FTTuning
from pysmc.adaption.pretuning import PreTuning, proposal_kind
from pysmc.adaption.tempering import DEFAULT_MAX_MOVES, TemperingAdaptation
from pysmc.initialise.gaussian import GaussianInitialiser
from pysmc.initialise.tempered import TemperedInitialiser
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.lkernel.gaussian_lkernel_loo import GaussianApproxLOOLKernel
from pysmc.lkernel.gaussian_mixture_lkernel import GaussianMixtureApproxLKernel
from pysmc.proposal.hmc import HMCProposal, UnadjustedHMCProposal
from pysmc.proposal.nuts import NUTSProposal, UnadjustedNUTSProposal
from pysmc.proposal.rw import RWProposal, UnadjustedRWProposal
from pysmc.recycling import (
    BNCRecycling,
    ChangePointSelection,
    ESSRecycling,
    NCRecycling,
    NoRecycling,
)
from pysmc.smc_sampler import SMCSampler, SMCStatistics
from pysmc.tempered_smc_sampler import TemperedSMCSampler, TemperedSMCStatistics
from pysmc.tempering import LinearTempering

Z_THRESHOLD = 4.0
MAX_DETECTABLE_BIAS = {"mean": 0.05, "variance": 0.05, "normalising_constant": 0.25}
BASE_SEED = 20261117

# --- Gaussian model ----------------------------------------------------------------------------

DIM = 3
PRIOR_COV = np.eye(DIM)
OBSERVATION = np.array([1.0, -0.5, 0.8])
LIKELIHOOD_COV = np.array([[0.6, 0.3, 0.0], [0.3, 0.6, 0.2], [0.0, 0.2, 0.6]])

_LIKELIHOOD_PRECISION = np.linalg.inv(LIKELIHOOD_COV)
POSTERIOR_COV = np.linalg.inv(np.linalg.inv(PRIOR_COV) + _LIKELIHOOD_PRECISION)
POSTERIOR_MEAN = POSTERIOR_COV @ _LIKELIHOOD_PRECISION @ OBSERVATION
POSTERIOR_VARIANCE = np.diag(POSTERIOR_COV)
# Evidence: the observation's marginal density, N(y; 0, prior_cov + likelihood_cov)
LOG_NORMALISING_CONSTANT = multivariate_normal(np.zeros(DIM), PRIOR_COV + LIKELIHOOD_COV).logpdf(
    OBSERVATION
)


class GaussianPosterior:
    """prior(x) = N(x; 0, I), likelihood(x) = N(y; x, LIKELIHOOD_COV), both normalised."""

    dim = DIM

    def __init__(self):
        self._prior = multivariate_normal(np.zeros(DIM), PRIOR_COV)
        self._log_likelihood_norm = -0.5 * np.linalg.slogdet(2 * np.pi * LIKELIHOOD_COV)[1]

    def _log_likelihood(self, x):
        residual = OBSERVATION - x
        return self._log_likelihood_norm - 0.5 * np.einsum(
            "...i,ij,...j->...", residual, _LIKELIHOOD_PRECISION, residual
        )

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return self._prior.logpdf(x) + phi * self._log_likelihood(x)

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x + phi * (OBSERVATION - x) @ _LIKELIHOOD_PRECISION


def test_model_constants_are_consistent():
    """Guard the closed-form values used by every other test."""
    target = GaussianPosterior()
    x = np.random.default_rng(0).normal(size=(5, DIM))
    posterior = multivariate_normal(POSTERIOR_MEAN, POSTERIOR_COV)
    np.testing.assert_allclose(
        target.logpdf(x) - LOG_NORMALISING_CONSTANT, posterior.logpdf(x), rtol=1e-10
    )
    # Tempered density: phi = 0 is the prior, and the gradient matches finite differences.
    np.testing.assert_allclose(
        target.logpdf(x, phi=0.0), multivariate_normal(np.zeros(DIM), PRIOR_COV).logpdf(x)
    )
    eps = 1e-6
    numerical = np.array(
        [
            (target.logpdf(x + h, phi=0.4) - target.logpdf(x - h, phi=0.4)) / (2 * eps)
            for h in eps * np.eye(DIM)
        ]
    ).T
    np.testing.assert_allclose(target.logpdfgrad(x, phi=0.4), numerical, atol=1e-5)


# --- Sampler construction ----------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    proposal: str  # "rw", "hmc" or "nuts"
    accept_reject: bool
    tempered: bool
    num_particles: int
    num_iters: int
    num_replicates: int
    # L-kernel for fixed-target runs without accept/reject: "forward" (reverse proposal),
    # "gaussian" (Gaussian approximation to the optimal L-kernel), "gaussian-loo" (its
    # leave-one-out variant) or "gaussian-mixture" (a two-component mixture approximation).
    lkernel: str = "forward"
    # HMC/NUTS metric: "identity", or "diagonal" for inv_metric=INV_METRIC.
    metric: str = "identity"
    # Recycling scheme: "none", "ess", "nc" or "bnc". With recycling, the tests check the recycled
    # mean and variance estimates instead of the final iteration's.
    recycling: str = "none"
    # Iterations to recycle: "all", or "change_point" to drop those before the recycling
    # constants change level (ChangePointSelection).
    iteration_selection: str = "all"
    # NUTS point selection: None for the proposal's default (uniform for UnadjustedNUTSProposal,
    # slice for NUTSProposal), or "uniform", "slice" or "multinomial".
    selection: str | None = None
    # HMC/NUTS steps: "scalar" (PROPOSAL_ARGS), "jitter" (jittered at every move: the HMC step
    # size and number of steps, HMC_JITTER, or the NUTS step size, NUTS_JITTER), or
    # "per-particle" (HMC only: a different step size and number of steps for each particle,
    # per_particle_hmc_args).
    steps: str = "scalar"
    # Tempered runs: "none"; "metric" to set the metric (RW step variance) from the particles at
    # every temperature; "pretuning" to also choose the step sizes (RW scales, HMC numbers of
    # steps) from trial moves; or "ft" to tune them from past moves instead. And the moves per
    # temperature, an integer or "adaptive".
    adaptation: str = "none"
    moves: int | str = 1

    @property
    def id(self):
        kind = "tempered" if self.tempered else "fixed"
        ar = "ar" if self.accept_reject else "no-ar"
        suffix = "" if self.lkernel == "forward" else f"-{self.lkernel}-lkernel"
        if self.metric != "identity":
            suffix += f"-{self.metric}-metric"
        if self.recycling != "none":
            suffix += f"-{self.recycling}-recycling"
        if self.iteration_selection != "all":
            suffix += f"-{self.iteration_selection}"
        if self.selection is not None:
            suffix += f"-{self.selection}"
        if self.steps != "scalar":
            suffix += f"-{self.steps}"
        if self.adaptation != "none":
            suffix += f"-{self.adaptation}"
        if self.moves != 1:
            suffix += f"-{self.moves}-moves"
        return f"{kind}-{self.proposal}-{ar}{suffix}"


# A deliberately anisotropic diagonal inverse metric, far from the identity in both directions.
INV_METRIC = np.array([0.1, 1.0, 3.0])

PROPOSAL_ARGS = {
    "rw": {"cov": 0.3},
    "hmc": {"step_size": 0.3, "num_steps": 5},
    "nuts": {"step_size": 0.5},
}


# Jitter fractions for the "jitter" cases: HMC step sizes 0.15-0.45 and 3-5 steps; NUTS step
# sizes 0.25-0.75.
HMC_JITTER = {"step_size_jitter": 0.5, "num_steps_jitter": 0.5}
NUTS_JITTER = {"step_size_jitter": 0.5}


def per_particle_hmc_args(num_particles):
    """Step sizes 0.15-0.45 and 1-7 steps, spread over the particles."""
    return {
        "step_size": np.linspace(0.15, 0.45, num_particles),
        "num_steps": np.arange(num_particles) % 7 + 1,
    }


def make_proposal(case, target, rng, num_particles=None):
    args = {**PROPOSAL_ARGS[case.proposal], "rng": rng}
    if case.steps == "jitter":
        args.update(HMC_JITTER if case.proposal == "hmc" else NUTS_JITTER)
    elif case.steps == "per-particle":
        args.update(per_particle_hmc_args(num_particles))
    if case.proposal == "rw":
        cls = RWProposal if case.accept_reject else UnadjustedRWProposal
        return cls(target, **args)
    if case.metric == "diagonal":
        args["inv_metric"] = INV_METRIC
    if case.proposal == "hmc":
        cls = HMCProposal if case.accept_reject else UnadjustedHMCProposal
    else:
        cls = NUTSProposal if case.accept_reject else UnadjustedNUTSProposal
        if case.selection is not None:
            args["selection"] = case.selection
    return cls(target, **args)


def make_recycling(case, proposal):
    selection = ChangePointSelection() if case.iteration_selection == "change_point" else None
    if case.recycling == "none":
        return NoRecycling()
    if case.recycling == "bnc":
        return BNCRecycling(proposal, iteration_selection=selection)
    cls = {"ess": ESSRecycling, "nc": NCRecycling}[case.recycling]
    return cls(iteration_selection=selection)


def run_once(case, seed):
    """Run one complete sampler and return its final (mean, variance, log normalising constant).

    Fixed-target samplers start from importance sampling with the N(0, I) initialiser. Without
    accept/reject they use the case's L-kernel (the reverse proposal by default); with
    accept/reject the proposal is a pi-invariant MCMC kernel and they use the asymptotically
    optimal L-kernel. Tempered samplers use accept/reject proposals with a linear schedule from
    the prior to the posterior.
    """
    rng = np.random.default_rng(seed)
    target = GaussianPosterior()
    proposal = make_proposal(case, target, rng, case.num_particles)
    recycling = make_recycling(case, proposal)
    n, k = case.num_particles, case.num_iters

    if case.tempered:
        adaptation = None
        if case.adaptation != "none" or case.moves != 1:
            if case.adaptation == "metric" and case.proposal == "rw":
                proposal.set_scale(2.38 / np.sqrt(DIM))  # TemperedSMCSampler's default
            tuning = None
            if case.adaptation == "pretuning":
                # NUTS trial moves with step sizes near zero build deep trees, so cap their depth
                # to keep the cases fast (this target's moves stay well within depth 6). The
                # uncapped default is exercised in tests/test_pretuning.py and tests/mpi_check.py.
                cap = {"trial_max_tree_depth": 6} if case.proposal == "nuts" else {}
                tuning = PreTuning(proposal_kind(proposal), DIM, rng=rng, **cap)
            elif case.adaptation == "ft":
                # FT's step sizes climb slowly from their start (perturbations of 0.015), and NUTS
                # moves with step sizes near zero build deep trees, so start NUTS from U(0, 0.5)
                # to keep the cases fast. The default start (U(0, 0.1)) is exercised in
                # tests/test_ft.py and tests/mpi_check.py.
                start = {"initial_max": 0.5} if case.proposal == "nuts" else {}
                tuning = FTTuning(proposal_kind(proposal), DIM, rng=rng, **start)
            adaptation = TemperingAdaptation(
                proposal,
                adapt_metric=case.adaptation in ("metric", "pretuning", "ft"),
                moves=case.moves,
                max_moves=DEFAULT_MAX_MOVES[case.proposal],
                step_size_tuning=tuning,
            )
        sampler = TemperedSMCSampler(
            target,
            proposal,
            tempering=LinearTempering(),
            recycling=recycling,
            rng=rng,
            adaptation=adaptation,
        )
        state = TemperedInitialiser(target, rng=rng, tempering=sampler.tempering).init(n, k)
        _, stats = sampler.sample(state, TemperedSMCStatistics(n, k, DIM, sampler.executor), k)
    else:
        if case.accept_reject:
            lkernel = AsymptoticLKernel()
        elif case.lkernel == "gaussian":
            lkernel = GaussianApproxLKernel()
        elif case.lkernel == "gaussian-loo":
            lkernel = GaussianApproxLOOLKernel()
        elif case.lkernel == "gaussian-mixture":
            lkernel = GaussianMixtureApproxLKernel(rng=rng)
        else:
            lkernel = ForwardLKernel(proposal)
        sampler = SMCSampler(target, proposal, lkernel, recycling=recycling, rng=rng)
        state = GaussianInitialiser(target, rng=rng).init(n, k)
        _, stats = sampler.sample(state, SMCStatistics(n, DIM, sampler.executor), k)

    recycled = case.recycling != "none"
    mean = stats.recycled_mean_estimate if recycled else stats.mean_estimate
    variance = stats.recycled_variance_estimate if recycled else stats.variance_estimate
    return (
        np.asarray(mean[-1], dtype=float),
        np.asarray(variance[-1], dtype=float),
        float(stats.log_normalising_constant[-1]),
    )


@cache
def run_replicates(case):
    seeds = np.random.SeedSequence(BASE_SEED).spawn(case.num_replicates)
    results = [run_once(case, seed) for seed in seeds]
    means, variances, log_zs = (np.array(r) for r in zip(*results, strict=True))
    return means, variances, log_zs


def assert_unbiased(samples, truth, quantity):
    """t-test the replicate average against ``truth``, after checking the test has power."""
    samples = np.atleast_2d(np.asarray(samples, dtype=float).T).T
    truth = np.atleast_1d(truth)
    num = samples.shape[0]
    bias = samples.mean(axis=0) - truth
    standard_error = samples.std(axis=0, ddof=1) / np.sqrt(num)

    detectable = Z_THRESHOLD * standard_error
    assert np.all(detectable <= MAX_DETECTABLE_BIAS[quantity]), (
        f"{quantity}: too noisy to test (smallest detectable bias {detectable.max():.3g} > "
        f"{MAX_DETECTABLE_BIAS[quantity]}); increase particles or replicates"
    )
    # A zero standard error (e.g. a constant estimate) must match the truth exactly.
    t = np.abs(bias) / np.maximum(standard_error, 1e-12)
    assert np.all(t <= Z_THRESHOLD), (
        f"{quantity}: bias {np.array2string(bias, precision=4)} "
        f"(t = {np.array2string(t, precision=1)}, threshold {Z_THRESHOLD})"
    )


# --- Cases and known failures ------------------------------------------------------------------

FIXED_CASES = [
    # With the reverse-proposal L-kernel, single RW runs are noisy and heavy-tailed (per-run SD
    # of the mean ~0.12, not shrinking with N), so many replicates are needed for power.
    Case("rw", False, False, num_particles=1000, num_iters=20, num_replicates=160),
    # The Gaussian L-kernel's runs are low-variance (per-run SD of the mean ~0.03).
    Case(
        "rw", False, False, num_particles=1000, num_iters=20, num_replicates=40, lkernel="gaussian"
    ),
    Case("rw", True, False, num_particles=1000, num_iters=20, num_replicates=40),
    Case("hmc", False, False, num_particles=1000, num_iters=20, num_replicates=40),
    Case("hmc", True, False, num_particles=1000, num_iters=20, num_replicates=40),
    Case("hmc", False, False, 1000, 20, 40, metric="diagonal"),
    Case("hmc", True, False, 1000, 20, 40, metric="diagonal"),
    # Recycling: each scheme's recycled mean and variance must match the posterior.
    Case("rw", False, False, 1000, 20, 40, lkernel="gaussian", recycling="ess"),
    Case("rw", False, False, 1000, 20, 40, lkernel="gaussian", recycling="nc"),
    Case("rw", False, False, 1000, 20, 40, lkernel="gaussian", recycling="bnc"),
    Case("hmc", False, False, 1000, 20, 40, recycling="nc"),
    # Recycling only the iterations after the constants change level (none, from this start)
    Case(
        "rw",
        False,
        False,
        1000,
        20,
        40,
        lkernel="gaussian",
        recycling="ess",
        iteration_selection="change_point",
    ),
    Case("hmc", False, False, 1000, 20, 40, recycling="nc", iteration_selection="change_point"),
    # Leave-one-out Gaussian L-kernel. RW needs more replicates to detect its smaller Z bias.
    Case("rw", False, False, 1000, 20, 160, lkernel="gaussian-loo"),
    Case("hmc", False, False, 1000, 20, 40, lkernel="gaussian-loo"),
    # Gaussian-mixture L-kernel (two components, refitted by EM at every iteration)
    Case("rw", False, False, 1000, 20, 40, lkernel="gaussian-mixture"),
    # HMC with jittered, and with per-particle, step sizes and numbers of steps.
    Case("hmc", False, False, 1000, 20, 40, steps="jitter"),
    Case("hmc", True, False, 1000, 20, 40, steps="jitter"),
    Case("hmc", False, False, 1000, 20, 40, steps="per-particle"),
    Case("hmc", True, False, 1000, 20, 40, steps="per-particle"),
    # Unadjusted NUTS (uniform selection) with the forward L-kernel: the weight is exact
    Case("nuts", False, False, num_particles=400, num_iters=8, num_replicates=20),
    Case("nuts", False, False, 400, 8, 20, metric="diagonal"),
    Case("nuts", False, False, 400, 8, 20, steps="jitter"),
    Case("nuts", True, False, num_particles=400, num_iters=8, num_replicates=20),
    # Slice and multinomial selection with an L-kernel count the energy change twice
    Case("nuts", False, False, 400, 8, 20, selection="slice"),
    Case("nuts", False, False, 400, 8, 20, selection="multinomial"),
    Case("nuts", True, False, 400, 8, 20, selection="multinomial"),
    # NUTS step-size jitter, where NUTS is a pi-invariant kernel
    Case("nuts", True, False, 400, 8, 20, steps="jitter"),
    Case("nuts", False, False, 400, 8, 20, lkernel="gaussian"),
    Case("nuts", False, False, 400, 8, 20, lkernel="gaussian-loo"),
    # At N = 400 the mixture overfits so badly that single runs are too heavy-tailed to test,
    # and the variance is ~15% high (~6% at N = 1600, under 1% at 6400)
    Case("nuts", False, False, 1600, 8, 20, lkernel="gaussian-mixture"),
    Case("nuts", False, False, 400, 8, 20, lkernel="gaussian", selection="slice"),
    Case("nuts", False, False, 400, 8, 20, lkernel="gaussian", selection="multinomial"),
]
TEMPERED_CASES = [
    Case("rw", True, True, num_particles=4000, num_iters=20, num_replicates=40),
    Case("hmc", True, True, num_particles=4000, num_iters=20, num_replicates=40),
    Case("hmc", True, True, 4000, 20, 40, recycling="nc"),
    Case("hmc", True, True, 4000, 20, 40, steps="jitter"),
    Case("nuts", True, True, num_particles=300, num_iters=8, num_replicates=24),
    Case("nuts", True, True, 300, 8, 24, selection="multinomial"),
    Case("nuts", True, True, 300, 8, 24, steps="jitter"),
    # Metric (RW step variance) adapted from the particles, with one move and with adaptive
    # moves per temperature
    Case("rw", True, True, 4000, 20, 40, adaptation="metric"),
    Case("rw", True, True, 2000, 10, 40, adaptation="metric", moves="adaptive"),
    Case("hmc", True, True, 4000, 20, 40, adaptation="metric"),
    Case("hmc", True, True, 2000, 10, 40, adaptation="metric", moves="adaptive"),
    # 32 replicates: at 24 the mean's power check sits at its limit (0.034-0.058)
    Case("nuts", True, True, 300, 8, 32, adaptation="metric"),
    Case("nuts", True, True, 300, 8, 32, adaptation="metric", moves="adaptive"),
    # Step sizes (RW scales, HMC numbers of steps) chosen by pre-tuning, with one move and with
    # adaptive moves per temperature
    Case("rw", True, True, 4000, 20, 40, adaptation="pretuning"),
    Case("rw", True, True, 2000, 10, 40, adaptation="pretuning", moves="adaptive"),
    Case("hmc", True, True, 4000, 20, 40, adaptation="pretuning"),
    Case("hmc", True, True, 2000, 10, 40, adaptation="pretuning", moves="adaptive"),
    Case("nuts", True, True, 300, 8, 32, adaptation="pretuning"),
    Case("nuts", True, True, 300, 8, 32, adaptation="pretuning", moves="adaptive"),
    # Step sizes (RW scales, HMC numbers of steps) tuned by FT, with one move and with adaptive
    # moves per temperature
    Case("rw", True, True, 4000, 20, 40, adaptation="ft"),
    Case("rw", True, True, 2000, 10, 40, adaptation="ft", moves="adaptive"),
    Case("hmc", True, True, 4000, 20, 40, adaptation="ft"),
    Case("hmc", True, True, 2000, 10, 40, adaptation="ft", moves="adaptive"),
    Case("nuts", True, True, 300, 8, 32, adaptation="ft"),
    Case("nuts", True, True, 300, 8, 32, adaptation="ft", moves="adaptive"),
]
CASES = FIXED_CASES + TEMPERED_CASES

# Both L-kernels weight a NUTS move by pi(x') L(-r' | x') / (pi(x0) N(r0)). The N(r0) in the
# denominator stands in for the density of proposing x', which holds for a deterministic,
# volume-preserving map from (x0, r0) to (x', r'), such as HMC, and for NUTS with uniform
# selection over the trajectory (UnadjustedNUTSProposal's default), whose forward and reverse
# moves have the same direction and selection probabilities. Slice or multinomial selection
# already accounts for the energy change, so the weight accounts for it a second time. The
# variance error is the same for both L-kernels and does not shrink with N (14-15% low at
# N = 1600 with the Gaussian L-kernel). NUTS used as a pi-invariant kernel with the asymptotic
# L-kernel passes.
NUTS_FORWARD_DENSITY = (
    "The weight divides by N(r0) as if NUTS were a deterministic volume-preserving map, but "
    "slice NUTS has already accounted for the energy change when choosing x', so the weight "
    "accounts for it twice. NUTS alone preserves exact posterior draws; with the forward "
    "L-kernel the variance is 15-18% low (t = 10-17 at step 0.5)."
)

NUTS_MULTINOMIAL_FORWARD_DENSITY = (
    "Multinomial NUTS selects x' in proportion to exp(joint), so like slice NUTS it has already "
    "accounted for the energy change, and dividing by N(r0) accounts for it again. With the "
    "forward L-kernel the mean and Z_hat pass; the variance is 13-16% low (t = 9-10 at step 0.5)."
)

NUTS_FORWARD_DENSITY_NC = (
    "The same double count (see NUTS_FORWARD_DENSITY) biases Z_hat by ~9% for slice and "
    "multinomial selection: over 12 sets of 20 replicates, t = 2.6-6.6, above 4 in 4 of them, "
    "before and after the keyed random numbers. Not strict: whether a seed passes is luck."
)

NUTS_GAUSSIAN_MIXTURE_LKERNEL_VARIANCE = (
    "At N = 1600 the mixture's in-sample fit leaves the variance a few per cent high (see the "
    "case's comment): over 12 sets of 20 replicates, t = 2.3-5.6, above 4 in 7 of them, before "
    "and after the keyed random numbers. Not strict: whether a seed passes is luck."
)

RW_GAUSSIAN_MIXTURE_LKERNEL_MEAN = (
    "An occasional run whose mixture collapses onto a cluster of resampled particles has a "
    "mean far off, so the replicate spread is heavy-tailed: the smallest detectable bias over "
    "12 sets of 40 replicates is 0.02-0.03, or 0.08-0.13 when a set holds such a run, before "
    "and after the keyed random numbers. Not strict: whether a seed has one is luck."
)

NUTS_GAUSSIAN_LKERNEL_VARIANCE = (
    "The Gaussian L-kernel shares the N(r0) forward density, which double-counts the energy "
    "change that NUTS selection already accounts for (see NUTS_FORWARD_DENSITY). The variance "
    "is 10-16% low at N = 400 (t = 5-12) for slice and multinomial selection, and still 14-15% "
    "low at N = 1600."
)

NUTS_GAUSSIAN_LKERNEL_NC = (
    "Known O(1/N) bias from fitting the Gaussian L-kernel to the particles it weights, as for "
    "the random walk: Z_hat / Z ~1.56 at N = 400 and ~1.18 at N = 1600, for slice and "
    "multinomial selection. Uniform selection has it too: it comes from the fit, not the move."
)

RW_REVERSE_PROPOSAL = (
    "With the reverse-proposal L-kernel the RW weight pi(x') / pi(x) is unbiased in theory, but "
    "the estimator converges very slowly: variance ~15% low, per-run SD of the mean ~0.12 at "
    "N = 1000 and 4000, Z_hat / Z ~0.07, and the error grows with the number of iterations. A "
    "plain-NumPy reimplementation behaves the same, so this is the method, not the code."
)

GAUSSIAN_LKERNEL_NC = (
    "Known O(1/N) bias from fitting the Gaussian L-kernel to the particles it weights: "
    "Z_hat / Z ~1.40 at N = 1000 and ~1.09 at N = 4000."
)

GAUSSIAN_LOO_LKERNEL_RW_NC = (
    "Leaving each particle out of its own fit removes most of the Gaussian L-kernel's Z bias "
    "(Z_hat / Z ~1.11 at N = 1000 and ~1.03 at N = 4000, against ~1.39 and ~1.09), but not "
    "for RW: the RW L-kernel is over the old positions, which resampling duplicates, so a "
    "particle's siblings, with the same old position, stay in its fit. Without resampling "
    "Z_hat / Z is 1.005 +- 0.009, and the bias grows with how often the run resamples. HMC and "
    "NUTS fit fresh momenta and pass."
)

GAUSSIAN_MIXTURE_LKERNEL_NC = (
    "The mixture has about twice the Gaussian's parameters, refitted to the particles it "
    "weights, so its in-sample bias in Z_hat is larger, and a component can collapse onto a "
    "cluster of resampled particles: median log(Z_hat / Z) ~0.9 at N = 1000 for RW (0.12 at "
    "N = 4000), and ~2.2 at N = 400 for NUTS (0.29 at 1600, 0.05 at 6400), with occasional "
    "runs off by 10-30 nats."
)

KNOWN_FAILURES = {
    ("fixed-rw-no-ar", "variance"): RW_REVERSE_PROPOSAL,
    ("fixed-nuts-no-ar-slice", "variance"): NUTS_FORWARD_DENSITY,
    ("fixed-nuts-no-ar-multinomial", "variance"): NUTS_MULTINOMIAL_FORWARD_DENSITY,
    **{
        (f"fixed-nuts-no-ar-gaussian-lkernel{suffix}", quantity): reason
        for suffix in ("-slice", "-multinomial")
        for quantity, reason in (
            ("variance", NUTS_GAUSSIAN_LKERNEL_VARIANCE),
            ("normalising_constant", NUTS_GAUSSIAN_LKERNEL_NC),
        )
    },
    # Uniform selection: the variance passes, the fit bias in Z_hat remains
    ("fixed-nuts-no-ar-gaussian-lkernel", "normalising_constant"): NUTS_GAUSSIAN_LKERNEL_NC,
    ("fixed-rw-no-ar", "normalising_constant"): RW_REVERSE_PROPOSAL,
    ("fixed-rw-no-ar-gaussian-lkernel", "normalising_constant"): GAUSSIAN_LKERNEL_NC,
    **{
        (f"fixed-rw-no-ar-gaussian-lkernel-{scheme}-recycling", "normalising_constant"): (
            GAUSSIAN_LKERNEL_NC
        )
        for scheme in ("ess", "nc", "bnc")
    },
    ("fixed-rw-no-ar-gaussian-lkernel-ess-recycling-change_point", "normalising_constant"): (
        GAUSSIAN_LKERNEL_NC
    ),
    ("fixed-rw-no-ar-gaussian-loo-lkernel", "normalising_constant"): GAUSSIAN_LOO_LKERNEL_RW_NC,
    ("fixed-rw-no-ar-gaussian-mixture-lkernel", "normalising_constant"): (
        GAUSSIAN_MIXTURE_LKERNEL_NC
    ),
    ("fixed-nuts-no-ar-gaussian-mixture-lkernel", "normalising_constant"): (
        GAUSSIAN_MIXTURE_LKERNEL_NC
    ),
}

#: Known failures that a seed passes or fails by luck: marked xfail, but not strict.
MARGINAL_FAILURES = {
    ("fixed-nuts-no-ar-slice", "normalising_constant"): NUTS_FORWARD_DENSITY_NC,
    ("fixed-nuts-no-ar-multinomial", "normalising_constant"): NUTS_FORWARD_DENSITY_NC,
    ("fixed-nuts-no-ar-gaussian-mixture-lkernel", "variance"): (
        NUTS_GAUSSIAN_MIXTURE_LKERNEL_VARIANCE
    ),
    ("fixed-rw-no-ar-gaussian-mixture-lkernel", "mean"): RW_GAUSSIAN_MIXTURE_LKERNEL_MEAN,
}


def cases_for(quantity):
    params = []
    for case in CASES:
        reason = KNOWN_FAILURES.get((case.id, quantity))
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        marginal = MARGINAL_FAILURES.get((case.id, quantity))
        if marginal:
            marks.append(pytest.mark.xfail(strict=False, reason=marginal))
        params.append(pytest.param(case, id=case.id, marks=marks))
    return params


# --- Tests -------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", cases_for("mean"))
def test_posterior_mean(case):
    means, _, _ = run_replicates(case)
    assert_unbiased(means, POSTERIOR_MEAN, "mean")


@pytest.mark.parametrize("case", cases_for("variance"))
def test_posterior_variance(case):
    _, variances, _ = run_replicates(case)
    assert_unbiased(variances, POSTERIOR_VARIANCE, "variance")


@pytest.mark.parametrize("case", cases_for("normalising_constant"))
def test_normalising_constant(case):
    _, _, log_zs = run_replicates(case)
    # Z_hat / Z should average to 1; compare on the natural scale.
    ratios = np.exp(log_zs - LOG_NORMALISING_CONSTANT)
    assert_unbiased(ratios, 1.0, "normalising_constant")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Case(p, ar, t, 64, 3, 1), id=Case(p, ar, t, 64, 3, 1).id)
        for p in ("rw", "hmc", "nuts")
        for ar, t in ((False, False), (True, False), (True, True))
    ],
)
def test_runs_are_reproducible_and_ignore_global_random_state(case):
    np.random.seed(1)  # noqa: NPY002 - deliberately set the legacy global state
    first = run_once(case, seed=123)
    np.random.seed(2)  # noqa: NPY002 - a sampler using the global state would now differ
    second = run_once(case, seed=123)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
