"""Divergent HMC and NUTS moves: last_divergent, num_divergent and silenced warnings (#124)."""

import warnings

import numpy as np
import pytest

import pysmc
from pysmc.proposal import (
    HMCProposal,
    NUTSProposal,
    RWProposal,
    UnadjustedHMCProposal,
    UnadjustedNUTSProposal,
    UnadjustedRWProposal,
)
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.nuts import MultinomialSelection, SliceSelection, UniformSelection
from pysmc.state import SMCState
from pysmc.target.base import TargetBase


class Steep(TargetBase):
    """log pi = -|x|^2 / 2 - phi * sum cosh(3 x): a prior N(0, I) times a likelihood whose
    gradient grows so fast that large steps diverge, overflowing to inf and NaN. The target's own
    floating-point warnings are silenced, so any warning in a run comes from PySMC."""

    def __init__(self, dim=3):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        with np.errstate(all="ignore"):
            x = np.asarray(x)
            return -0.5 * np.sum(x**2, -1) - phi * np.sum(np.cosh(3 * x), -1)

    def logpdfgrad(self, x, phi=1.0):
        with np.errstate(all="ignore"):
            x = np.asarray(x)
            return -x - phi * 3 * np.sinh(3 * x)


class StandardNormal(TargetBase):
    def __init__(self, dim=2):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * np.sum(np.asarray(x) ** 2, -1)

    def logpdfgrad(self, x, phi=1.0):
        return -np.asarray(x)


class NaNOutside(StandardNormal):
    """A standard normal whose log density is NaN outside |x_i| < 1.5 (its gradient is finite)."""

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        inside = np.all(np.abs(x) < 1.5, axis=-1)
        return np.where(inside, -0.5 * np.sum(x**2, -1), np.nan)


def make_state(target, num=64, seed=0, scale=1.0):
    """A state with particles drawn from N(0, scale^2 I), their log densities and gradients."""
    rng = np.random.default_rng(seed)
    state = SMCState(target, num)
    state.positions = scale * rng.standard_normal((num, target.dim))
    state.log_pdfs = np.reshape(target.logpdf(state.positions), (num,))
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    return state


def finite_rows(a):
    return np.all(np.isfinite(a), axis=1)


# ---------------------------------------------------------------------------------------------
# NUTS


class RecordingSelection:
    """Wraps a selection rule and records whether any leaf of a one-particle trajectory
    diverged: the direct check of why the trajectory stopped."""

    def __init__(self, rule):
        self.rule = rule
        self.divergence_threshold = rule.divergence_threshold
        self.any_diverged = False

    def reference(self, joint0, rng):
        return self.rule.reference(joint0, rng)

    def leaf(self, joint, reference):
        log_weight, diverged = self.rule.leaf(joint, reference)
        self.any_diverged |= bool(np.any(diverged))
        return log_weight, diverged

    def take_subtree(self, log_w_subtree, log_w_tree, rng):
        return self.rule.take_subtree(log_w_subtree, log_w_tree, rng)


@pytest.mark.parametrize("rule", [SliceSelection, MultinomialSelection, UniformSelection])
def test_nuts_last_divergent_matches_the_stopping_cause(rule):
    """Per trajectory, last_divergent is whether a leaf diverged, so some trajectories are
    divergent and some are not."""
    target = Steep()
    state = make_state(target, num=40, scale=1.5)
    momenta = np.random.default_rng(1).standard_normal(state.positions.shape)

    divergent, expected = [], []
    for i in range(len(state.positions)):
        selection = RecordingSelection(rule())
        nuts = UnadjustedNUTSProposal(
            target, 0.2, selection=selection, rng=np.random.default_rng(i)
        )
        nuts.sample_trajectories(
            state.positions[i : i + 1],
            momenta[i : i + 1],
            state.log_pdf_grads[i : i + 1],
            log_pdf0=state.log_pdfs[i : i + 1],
        )
        divergent.append(nuts.last_divergent[0])
        expected.append(selection.any_diverged)

    assert divergent == expected
    assert 0 < sum(divergent) < len(divergent)


@pytest.mark.parametrize("proposal", [UnadjustedNUTSProposal, NUTSProposal])
def test_nuts_propose_records_last_divergent(proposal):
    target = Steep()
    state = make_state(target, num=64, scale=1.5)
    nuts = proposal(target, 0.2, rng=np.random.default_rng(0))
    nuts.propose(state)
    assert nuts.last_divergent.shape == (64,)
    assert nuts.last_divergent.dtype == bool
    assert 0 < nuts.last_divergent.sum() < 64
    # A divergent point is never selected, so every particle ends at a finite point
    assert np.all(finite_rows(state.positions)) and np.all(np.isfinite(state.log_pdfs))


@pytest.mark.parametrize("selection", ["slice", "multinomial"])
@pytest.mark.parametrize("max_tree_depth", [1, 3, 10])
def test_nuts_u_turns_and_depth_limit_are_not_divergent(selection, max_tree_depth):
    """On a standard normal with a moderate step size every trajectory stops at a U-turn or the
    depth limit, never at a divergence."""
    target = StandardNormal()
    state = make_state(target)
    nuts = NUTSProposal(
        target,
        0.2,
        selection=selection,
        max_tree_depth=max_tree_depth,
        rng=np.random.default_rng(0),
    )
    nuts.propose(state)
    if max_tree_depth == 1:
        assert np.all(nuts.last_trajectory_steps == 1)  # every trajectory hit the depth limit
    assert not nuts.last_divergent.any()


def test_slice_selection_counts_nan_as_divergent():
    log_weight, diverged = SliceSelection().leaf(np.array([np.nan, 0.0, -500.0]), np.full(3, -1.0))
    np.testing.assert_array_equal(diverged, [True, False, True])
    np.testing.assert_array_equal(log_weight, [-np.inf, 0.0, -np.inf])
    # The two pi-invariant rules agree on NaN
    _, diverged = MultinomialSelection().leaf(np.array([np.nan, 0.0]), np.zeros(2))
    np.testing.assert_array_equal(diverged, [True, False])


def test_slice_nuts_diverges_at_a_nan_density():
    """A trajectory that leaves the region where the target is defined diverges, and its
    particle stays where the density is defined."""
    target = NaNOutside()
    state = make_state(target, num=64, scale=0.5)
    nuts = NUTSProposal(target, 0.5, selection="slice", rng=np.random.default_rng(0))
    nuts.propose(state)
    assert nuts.last_divergent.any()
    assert np.all(np.isfinite(state.log_pdfs))


# ---------------------------------------------------------------------------------------------
# HMC


def test_hmc_flags_non_finite_trajectories():
    target = Steep()
    state = make_state(target, num=64, scale=1.5)
    hmc = UnadjustedHMCProposal(target, 0.2, 10, rng=np.random.default_rng(0))
    hmc.propose(state)
    finite_end = (
        finite_rows(state.positions) & finite_rows(state.momenta) & np.isfinite(state.log_pdfs)
    )
    assert 0 < (~finite_end).sum() < 64
    expected = ~finite_end | ~(np.abs(hmc.last_log_acceptance_ratio) <= 1000.0)
    np.testing.assert_array_equal(hmc.last_divergent, expected)
    assert np.all(hmc.last_divergent[~finite_end])


@pytest.mark.parametrize("proposal", [UnadjustedHMCProposal, HMCProposal])
@pytest.mark.parametrize("threshold", [0.05, 0.5, 1e6])
def test_hmc_divergence_threshold_is_respected(proposal, threshold):
    """On a standard normal every trajectory is finite, so a move is divergent exactly when its
    energy error exceeds the threshold, with and without accept/reject."""
    target = StandardNormal()
    state = make_state(target)
    hmc = proposal(target, 1.2, 4, divergence_threshold=threshold, rng=np.random.default_rng(0))
    hmc.propose(state)
    np.testing.assert_array_equal(
        hmc.last_divergent, np.abs(hmc.last_log_acceptance_ratio) > threshold
    )
    if threshold == 0.05:
        assert hmc.last_divergent.any()
    if threshold == 1e6:
        assert not hmc.last_divergent.any()


def test_hmc_default_divergence_threshold():
    assert UnadjustedHMCProposal(StandardNormal(), 0.1, 1).divergence_threshold == 1000.0


@pytest.mark.parametrize("threshold", [0, -1.0, np.nan, "x"])
def test_hmc_divergence_threshold_is_validated(threshold):
    with pytest.raises(ValueError, match="divergence_threshold"):
        HMCProposal(StandardNormal(), 0.1, 1, divergence_threshold=threshold)


def test_hmc_divergence_threshold_through_the_api():
    sampler = pysmc.SMCSampler(
        StandardNormal(),
        proposal="hmc",
        proposal_args={"divergence_threshold": 5.0},
        seed=0,
    )
    assert sampler.forward_kernel.divergence_threshold == 5.0


# ---------------------------------------------------------------------------------------------
# RW


@pytest.mark.parametrize("proposal", [UnadjustedRWProposal, RWProposal])
def test_rw_is_never_divergent(proposal):
    target = Steep()
    state = make_state(target, scale=1.5)
    rw = proposal(target, 4.0, rng=np.random.default_rng(0))
    assert rw.last_divergent is None
    rw.propose(state)
    np.testing.assert_array_equal(rw.last_divergent, np.zeros(64, dtype=bool))


# ---------------------------------------------------------------------------------------------
# Statistics


def record_divergences(kernel):
    """Wrap ``kernel.propose`` to record the number of divergent moves of each call."""
    counts = []
    propose = kernel.propose

    def recording(smc_state):
        smc_state = propose(smc_state)
        counts.append(int(np.sum(kernel.last_divergent)))
        return smc_state

    kernel.propose = recording
    return counts


HMC_ARGS = {"step_size": 0.8, "num_steps": 10}

FIXED_TARGET = {
    "smc-nuts": lambda: pysmc.SMCSampler(
        Steep(), proposal="nuts", proposal_args={"step_size": 0.8}, seed=0
    ),
    "smc-rw": lambda: pysmc.SMCSampler(Steep(), seed=0),
    "mcmc-hmc": lambda: pysmc.MCMCSampler(
        Steep(), proposal="hmc", proposal_args={"step_size": 0.5, "num_steps": 5}, seed=0
    ),
    "mcmc-nuts": lambda: pysmc.MCMCSampler(
        Steep(), proposal="nuts", proposal_args={"step_size": 0.8}, seed=0
    ),
    "adaptive": lambda: pysmc.AdaptiveSMCSampler(Steep(), seed=0),
}


@pytest.mark.parametrize("name", FIXED_TARGET)
def test_num_divergent_counts_each_iterations_move(name):
    sampler = FIXED_TARGET[name]()
    counts = record_divergences(sampler.forward_kernel)
    _, stats = sampler.run(64, 6)
    np.testing.assert_array_equal(stats.num_divergent, counts)
    assert stats.num_divergent.dtype.kind == "i"
    if name == "smc-rw":
        assert not stats.num_divergent.any()
    else:
        assert stats.num_divergent.sum() > 0
    if name == "adaptive":
        # The warm-up's iterations come first, recorded with its other statistics
        assert len(stats.num_divergent) == stats.adaption_K + 6
        assert stats.num_divergent[: stats.adaption_K].sum() > 0


def test_num_divergent_for_a_tempered_run_with_one_move():
    sampler = pysmc.TemperedSMCSampler(Steep(), proposal="hmc", proposal_args=HMC_ARGS, seed=0)
    counts = record_divergences(sampler.forward_kernel)
    _, stats = sampler.run(64, 6)
    np.testing.assert_array_equal(stats.num_divergent, counts)
    assert stats.num_divergent.sum() > 0


@pytest.mark.parametrize("moves", [3, "adaptive"])
def test_num_divergent_counts_every_move_of_a_tempered_iteration(moves):
    sampler = pysmc.TemperedSMCSampler(
        Steep(), proposal="hmc", proposal_args=HMC_ARGS, adaptation="metric", moves=moves, seed=0
    )
    counts = record_divergences(sampler.forward_kernel)
    per_iteration = []
    move = sampler.adaptation.move

    def recording_move(smc_state):
        start = len(counts)
        smc_state = move(smc_state)
        per_iteration.append(sum(counts[start:]))
        return smc_state

    sampler.adaptation.move = recording_move
    _, stats = sampler.run(64, 6)
    np.testing.assert_array_equal(stats.num_divergent, per_iteration)
    assert stats.num_divergent.sum() > 0
    assert np.all(stats.num_moves >= 1)
    if moves == 3:
        assert len(counts) == 3 * 6


def test_pretuning_trial_moves_are_not_counted():
    sampler = pysmc.TemperedSMCSampler(
        Steep(), proposal="hmc", tempering_scheme="adaptive", adaptation="pretuning", seed=0
    )
    _, stats = sampler.run(64, 4)
    assert np.all(stats.num_divergent <= 64 * stats.num_moves)


# ---------------------------------------------------------------------------------------------
# Silencing

SILENT_RUNS = {
    "smc-hmc": lambda: pysmc.SMCSampler(
        Steep(), proposal="hmc", proposal_args={"step_size": 0.5, "num_steps": 5}, seed=0
    ),
    "mcmc-hmc": lambda: pysmc.MCMCSampler(Steep(), proposal="hmc", proposal_args=HMC_ARGS, seed=0),
    "smc-nuts": FIXED_TARGET["smc-nuts"],
    "smc-nuts-gaussian": lambda: pysmc.SMCSampler(
        Steep(),
        proposal="nuts",
        proposal_args={"step_size": 0.8},
        lkernel="gaussian_approximation",
        seed=0,
    ),
    "mcmc-nuts-slice": FIXED_TARGET["mcmc-nuts"],
    "mcmc-nuts-multinomial": lambda: pysmc.MCMCSampler(
        Steep(), proposal="nuts", proposal_args={"step_size": 0.8, "selection": "multinomial"}
    ),
    "adaptive": FIXED_TARGET["adaptive"],
    "tempered-hmc": lambda: pysmc.TemperedSMCSampler(
        Steep(), proposal="hmc", proposal_args=HMC_ARGS, seed=0
    ),
    "tempered-nuts": lambda: pysmc.TemperedSMCSampler(
        Steep(), proposal="nuts", proposal_args={"step_size": 0.8}, seed=0
    ),
}


@pytest.mark.parametrize("name", SILENT_RUNS)
def test_divergent_runs_raise_no_floating_point_warnings(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, stats = SILENT_RUNS[name]().run(64, 6)
    assert stats.num_divergent.sum() > 0


class Overflowing(StandardNormal):
    """A standard normal whose gradient code overflows (and warns) for |x| > ~710."""

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x + 0 * np.exp(np.abs(x))  # 0 * inf = NaN at overflow


def test_leapfrog_is_silent_but_the_target_still_warns():
    integrator = LeapfrogIntegrator(Overflowing(1))
    x, r, g = np.array([[1e300]]), np.array([[1e300]]), np.array([[-1e300]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x_new, r_new, _, _ = integrator.step(x, r, g, 1e10)
    assert not np.all(np.isfinite(x_new)) or not np.all(np.isfinite(r_new))
    assert caught, "the target's overflow should still warn"
    assert all(w.filename == __file__ for w in caught)  # only from the target's own code


def test_nan_from_the_target_still_warns():
    class LogOfNegative(StandardNormal):
        def logpdf(self, x, phi=1.0):
            x = np.asarray(x)
            return -0.5 * np.sum(x**2, -1) + np.log(np.where(np.abs(x[..., 0]) < 2, 1.0, -1.0))

    with pytest.warns(RuntimeWarning, match="invalid value encountered in log"):
        pysmc.SMCSampler(LogOfNegative(), proposal="hmc", seed=0).run(64, 3)
