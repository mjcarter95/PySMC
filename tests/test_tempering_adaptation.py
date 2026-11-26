"""Tempering adaptation: the metric from the particles, and the number of moves (Algorithm 3)."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc import TemperedSMCSampler
from pysmc.adaption import TemperingAdaptation
from pysmc.adaption.tempering import (
    DEFAULT_MAX_MOVES,
    weighted_correlation,
    weighted_variance,
)
from pysmc.proposal import (
    HMCProposal,
    NUTSProposal,
    RWProposal,
    UnadjustedHMCProposal,
    UnadjustedRWProposal,
)
from pysmc.state import SMCState

DIM = 3
MEAN = np.array([0.5, -1.0, 2.0])
VARIANCE = np.array([1e-2, 1.0, 25.0])  # badly scaled


class Gaussian:
    """N(MEAN, diag(VARIANCE)), tempered as phi * log density; counts gradient rows."""

    dim = DIM

    def __init__(self):
        self.grad_rows = 0

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.5 * phi * np.sum((x - MEAN) ** 2 / VARIANCE, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        self.grad_rows += len(np.atleast_2d(x))
        return -phi * (np.asarray(x) - MEAN) / VARIANCE


class TemperedGaussian:
    """Prior N(0, 100 I), likelihood making the posterior N(MEAN, diag(VARIANCE))."""

    dim = DIM
    PRIOR_VAR = 100.0

    def __init__(self):
        self.lik_prec = 1 / VARIANCE - 1 / self.PRIOR_VAR
        self.centre = MEAN / (VARIANCE * self.lik_prec)

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.5 * np.sum(x**2, -1) / self.PRIOR_VAR - 0.5 * phi * np.sum(
            (x - self.centre) ** 2 * self.lik_prec, -1
        )

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x / self.PRIOR_VAR - phi * (x - self.centre) * self.lik_prec


PRIOR = multivariate_normal(np.zeros(DIM), TemperedGaussian.PRIOR_VAR * np.eye(DIM))


def exact_state(target, num, rng, weights=None):
    """A state holding exact draws from the Gaussian, with the given (or equal) weights."""
    state = SMCState(target, num)
    state.positions = MEAN + np.sqrt(VARIANCE) * rng.standard_normal((num, DIM))
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.momenta = np.zeros_like(state.positions)
    if weights is None:
        weights = np.full(num, 1 / num)
    state.normalised_weights = np.asarray(weights, dtype=float)
    state.log_weights = np.log(state.normalised_weights)
    return state


# --- Weighted statistics -----------------------------------------------------------------------


def test_weighted_variance_matches_numpy_and_skips_unusable_particles():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, DIM)) * [1, 2, 3]
    w = rng.uniform(size=200)
    w /= w.sum()
    expected = np.average((x - np.average(x, axis=0, weights=w)) ** 2, axis=0, weights=w)
    np.testing.assert_allclose(weighted_variance(x, w), expected, rtol=1e-12)

    # A zero-weight particle with a non-finite position is left out
    x_bad, w_bad = np.vstack([x, [np.inf, 0, 0]]), np.append(w, 0.0)
    np.testing.assert_allclose(weighted_variance(x_bad, w_bad), expected, rtol=1e-12)
    assert weighted_variance(x, np.zeros(200)) is None


def test_weighted_correlation_matches_numpy_and_defaults_to_one():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(500, DIM))
    b = 0.6 * a + 0.8 * rng.normal(size=(500, DIM))
    w = np.full(500, 1 / 500)
    expected = [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(DIM)]
    np.testing.assert_allclose(weighted_correlation(a, b, w), expected, rtol=1e-10)

    # Weights enter as frequencies: doubling a particle's weight is duplicating it
    w2 = np.ones(500)
    w2[:10] = 2
    a2, b2 = np.vstack([a, a[:10]]), np.vstack([b, b[:10]])
    np.testing.assert_allclose(
        weighted_correlation(a, b, w2 / w2.sum()),
        weighted_correlation(a2, b2, np.full(510, 1 / 510)),
        rtol=1e-10,
    )

    # A dimension that doesn't vary has no defined correlation: it counts as 1
    b[:, 1] = 3.0
    assert weighted_correlation(a, b, w)[1] == 1.0


# --- Metric ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda t, rng: RWProposal(t, rng=rng),
        lambda t, rng: HMCProposal(t, 0.2, 3, rng=rng),
        lambda t, rng: NUTSProposal(t, 0.2, rng=rng),
    ],
    ids=["rw", "hmc", "nuts"],
)
def test_metric_is_the_regularised_weighted_variance(make):
    rng = np.random.default_rng(0)
    target = Gaussian()
    weights = rng.uniform(size=1000)
    state = exact_state(target, 1000, rng, weights / weights.sum())
    kernel = make(target, rng)

    TemperingAdaptation(kernel).adapt(state)

    variance = weighted_variance(state.positions, state.normalised_weights)
    n = state.ess
    expected = n / (n + 5) * variance + 1e-3 * 5 / (n + 5)
    adapted = kernel.variance if isinstance(kernel, RWProposal) else kernel.inv_metric
    np.testing.assert_allclose(adapted, expected, rtol=1e-12)
    np.testing.assert_allclose(adapted, VARIANCE, rtol=0.2)  # the target's scales


def test_regularisation_keeps_a_collapsed_cloud_positive():
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, 50, rng)
    state.positions[:] = state.positions[0]  # every particle at one point
    kernel = HMCProposal(target, 0.2, 3, rng=rng)

    adaptation = TemperingAdaptation(kernel)
    adaptation.adapt(state)

    assert np.all(kernel.inv_metric > 0)
    np.testing.assert_allclose(kernel.inv_metric, 1e-3 * 5 / (50 + 5))
    np.testing.assert_array_equal(adaptation.metric, kernel.inv_metric)


def test_no_usable_particle_leaves_the_metric_unchanged():
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, 20, rng)
    state.positions[:] = np.nan
    kernel = HMCProposal(target, 0.2, 3, inv_metric=np.full(DIM, 2.0), rng=rng)
    adaptation = TemperingAdaptation(kernel)
    adaptation.adapt(state)
    np.testing.assert_array_equal(kernel.inv_metric, np.full(DIM, 2.0))
    assert adaptation.metric is None


def test_adapt_metric_false_changes_nothing():
    rng = np.random.default_rng(0)
    target = Gaussian()
    kernel = HMCProposal(target, 0.2, 3, rng=rng)
    TemperingAdaptation(kernel, adapt_metric=False).adapt(exact_state(target, 100, rng))
    np.testing.assert_array_equal(kernel.inv_metric, np.ones(DIM))


# --- Number of moves ---------------------------------------------------------------------------


class ScriptedKernel:
    """A 'kernel' whose moves set the positions to a scripted sequence, for testing the rule."""

    def __init__(self, sequence):
        self.sequence = list(sequence)
        self.calls = 0
        self.last_cost = None

    def propose(self, state):
        state.positions = self.sequence[self.calls].copy()
        self.last_cost = np.full(len(state.positions), 2)
        self.calls += 1
        return state

    def set_metric(self, metric):
        pass


def scripted_positions(start, num_moves, rho, rng):
    """AR(1) chains from ``start``, stationary for the Gaussian: each move keeps a fraction rho
    of the deviation from the mean, so the particles decorrelate at a known rate."""
    x = start.copy()
    out = []
    for _ in range(num_moves):
        noise = np.sqrt(VARIANCE) * rng.standard_normal(x.shape)
        x = MEAN + rho * (x - MEAN) + np.sqrt(1 - rho**2) * noise
        out.append(x)
    return out


def expected_num_moves(start, sequence, weights, threshold=0.1, fraction=0.1, cap=100):
    """The stopping rule, computed directly."""
    product = np.ones(DIM)
    before = start + start**2
    for m, x in enumerate(sequence, start=1):
        after = x + x**2
        corr = [
            np.cov(before[:, j], after[:, j], aweights=weights)[0, 1]
            / np.sqrt(
                np.cov(before[:, j], aweights=weights) * np.cov(after[:, j], aweights=weights)
            )
            for j in range(DIM)
        ]
        product *= corr
        if np.mean(product < threshold) >= 1 - fraction or m >= cap:
            return m
        before = after
    raise AssertionError("sequence too short")


@pytest.mark.parametrize("rho", [0.3, 0.7, 0.9])
def test_stopping_rule_matches_a_direct_computation(rho):
    rng = np.random.default_rng(int(rho * 10))
    target = Gaussian()
    state = exact_state(target, 2000, rng)
    start = state.positions.copy()
    sequence = scripted_positions(start, 60, rho, rng)
    kernel = ScriptedKernel(sequence)
    adaptation = TemperingAdaptation(kernel, adapt_metric=False, moves="adaptive")

    adaptation.move(state)

    expected = expected_num_moves(start, sequence, state.normalised_weights)
    assert adaptation.num_moves == expected
    assert expected >= {0.3: 2, 0.7: 4, 0.9: 10}[rho]  # slower decorrelation, more moves
    assert kernel.calls == adaptation.num_moves
    assert adaptation.num_evaluations == 2 * 2000 * adaptation.num_moves
    assert not adaptation.max_moves_hit


def test_slowly_mixing_kernels_make_more_moves():
    target = Gaussian()
    num_moves = {}
    for scale in (0.05, 0.5):
        rng = np.random.default_rng(0)
        kernel = RWProposal(target, rng=rng, scale=scale)
        kernel.set_metric(VARIANCE)
        adaptation = TemperingAdaptation(kernel, adapt_metric=False, moves="adaptive")
        adaptation.move(exact_state(target, 1000, rng))
        num_moves[scale] = adaptation.num_moves
    assert num_moves[0.05] > 3 * num_moves[0.5]


def test_max_moves_caps_and_is_recorded():
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, 100, rng)
    frozen = [state.positions.copy()] * 10  # never decorrelates
    adaptation = TemperingAdaptation(
        ScriptedKernel(frozen), adapt_metric=False, moves="adaptive", max_moves=7
    )
    adaptation.move(state)
    assert adaptation.num_moves == 7
    assert adaptation.max_moves_hit


@pytest.mark.parametrize("moves", [1, 3])
def test_fixed_number_of_moves(moves):
    rng = np.random.default_rng(0)
    target = Gaussian()
    kernel = RWProposal(target, 0.1, rng)
    adaptation = TemperingAdaptation(kernel, adapt_metric=False, moves=moves)
    adaptation.move(exact_state(target, 50, rng))
    assert adaptation.num_moves == moves
    assert adaptation.num_evaluations == 50 * moves


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"moves": 0}, "moves"),
        ({"moves": "some"}, "moves"),
        ({"max_moves": 0}, "max_moves"),
        ({"decorrelation_threshold": 1.0}, "decorrelation_threshold"),
        ({"decorrelation_fraction": 0.0}, "decorrelation_fraction"),
        ({"shrinkage": 0}, "shrinkage"),
    ],
)
def test_invalid_arguments_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TemperingAdaptation(RWProposal(Gaussian()), **kwargs)


def test_adaptive_moves_preserve_exact_draws():
    """A sequence of RW moves with the stopping rule leaves exact draws from the target
    invariant, to within the test's power (the rule depends on the population, so this holds
    approximately for finite N)."""
    num, z_threshold = 20_000, 4.0
    rng = np.random.default_rng(0)
    target = Gaussian()
    kernel = RWProposal(target, rng=rng, scale=2.38 / np.sqrt(DIM))
    kernel.set_metric(VARIANCE)
    adaptation = TemperingAdaptation(kernel, adapt_metric=False, moves="adaptive")
    moved = adaptation.move(exact_state(target, num, rng)).positions

    assert adaptation.num_moves > 1
    mean_z = (moved.mean(axis=0) - MEAN) / np.sqrt(VARIANCE / num)
    variance_z = (moved.var(axis=0) - VARIANCE) / (VARIANCE * np.sqrt(2 / num))
    assert np.all(np.abs(mean_z) < z_threshold), mean_z
    assert np.all(np.abs(variance_z) < z_threshold), variance_z


# --- What the proposals expose about their latest move -----------------------------------------


@pytest.mark.parametrize("cls", [UnadjustedRWProposal, RWProposal])
def test_rw_exposes_its_latest_move(cls):
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, 300, rng)
    start = state.positions.copy()
    proposal = cls(target, 0.05, rng)

    moved = proposal.propose(state)

    proposed = proposal.last_proposed_positions
    if cls is RWProposal:
        accepted = np.all(moved.positions == proposed, axis=1)
        assert 0 < accepted.mean() < 1
        np.testing.assert_array_equal(moved.positions[~accepted], start[~accepted])
        expected = np.minimum(1, np.exp(target.logpdf(proposed) - target.logpdf(start)))
        np.testing.assert_allclose(proposal.last_acceptance_probability, expected, rtol=1e-10)
    else:
        np.testing.assert_array_equal(moved.positions, proposed)
        np.testing.assert_array_equal(proposal.last_acceptance_probability, 1.0)
    np.testing.assert_array_equal(proposal.last_cost, 1)


@pytest.mark.parametrize("cls", [UnadjustedHMCProposal, HMCProposal])
def test_hmc_exposes_its_latest_move(cls):
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, 300, rng)
    start = state.positions.copy()
    num_steps = np.arange(300) % 4 + 1
    proposal = cls(target, 0.08, num_steps, inv_metric=VARIANCE, rng=rng)
    target.grad_rows = 0

    moved = proposal.propose(state)

    np.testing.assert_array_equal(proposal.last_cost, num_steps)
    assert target.grad_rows == num_steps.sum()
    if cls is HMCProposal:
        proposed = proposal.last_proposed_positions
        r0, r1 = moved.momenta_old, None
        # Recompute the end momentum from the trajectory to get the acceptance probability
        x, r, g = start.copy(), r0.copy(), target.logpdfgrad(start)
        for t in range(num_steps.max()):
            m = num_steps > t
            r[m] = r[m] + 0.04 * g[m]
            x[m] = x[m] + 0.08 * VARIANCE * r[m]
            g[m] = target.logpdfgrad(x[m])
            r[m] = r[m] + 0.04 * g[m]
        r1 = r
        np.testing.assert_allclose(proposed, x, rtol=1e-12)

        def h(xx, rr):
            return -target.logpdf(xx) + 0.5 * np.sum(rr**2 * VARIANCE, axis=1)

        expected = np.minimum(1, np.exp(h(start, r0) - h(x, r1)))
        np.testing.assert_allclose(proposal.last_acceptance_probability, expected, rtol=1e-10)
    else:
        np.testing.assert_array_equal(proposal.last_proposed_positions, moved.positions)
        np.testing.assert_array_equal(proposal.last_acceptance_probability, 1.0)


def test_nuts_exposes_its_latest_move():
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, 200, rng)
    proposal = NUTSProposal(target, 0.2, inv_metric=VARIANCE, rng=rng)
    target.grad_rows = 0

    moved = proposal.propose(state)

    np.testing.assert_array_equal(proposal.last_proposed_positions, moved.positions)
    np.testing.assert_array_equal(proposal.last_acceptance_probability, moved.acceptance_rate)
    np.testing.assert_array_equal(proposal.last_cost, proposal.last_trajectory_steps)
    assert target.grad_rows == proposal.last_cost.sum()
    assert np.all(proposal.last_cost >= 1)


# --- RW step variance and scale ----------------------------------------------------------------


def test_rw_steps_have_variance_scale_squared_times_variance():
    rng = np.random.default_rng(0)
    target = Gaussian()
    proposal = UnadjustedRWProposal(target, rng=rng, scale=np.array([0.5, 2.0] * 50_000))
    proposal.set_metric(VARIANCE)
    steps = proposal.rvs(100_000, np.zeros((100_000, DIM)))
    for k, s in enumerate((0.5, 2.0)):
        np.testing.assert_allclose(steps[k::2].var(axis=0) / (s**2 * VARIANCE), 1, atol=0.02)

    diff = rng.normal(size=(4, DIM))
    proposal.set_scale(np.array([0.5, 2.0, 1.0, 3.0]))
    expected = [
        multivariate_normal(np.zeros(DIM), s**2 * np.diag(VARIANCE)).logpdf(d)
        for s, d in zip((0.5, 2.0, 1.0, 3.0), diff, strict=True)
    ]
    np.testing.assert_allclose(proposal._step_logpdf(diff), expected, rtol=1e-12)


@pytest.mark.parametrize("variance", [np.ones(2), -np.ones(DIM), np.full(DIM, np.nan)])
def test_rw_set_metric_validates(variance):
    with pytest.raises(ValueError, match="RW step variance"):
        RWProposal(Gaussian()).set_metric(variance)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, [[1.0]]])
def test_rw_scale_validates(scale):
    with pytest.raises(ValueError, match="scale"):
        RWProposal(Gaussian(), scale=scale)


# --- Sampler API -------------------------------------------------------------------------------


def test_sampler_defaults_have_no_adaptation_and_record_one_move():
    sampler = TemperedSMCSampler(
        TemperedGaussian(), "hmc", {"step_size": 0.05, "num_steps": 3}, seed=0
    )
    assert sampler.adaptation is None
    _, stats = sampler.run(64, 5)
    np.testing.assert_array_equal(stats.num_moves, 1)
    np.testing.assert_array_equal(stats.num_evaluations, 64 * 3)
    assert stats.metric is None


@pytest.mark.parametrize("proposal", ["rw", "hmc", "nuts"])
def test_sampler_adapts_metric_and_moves(proposal):
    args = {"rw": {}, "hmc": {"step_size": 0.3, "num_steps": 5}, "nuts": {"step_size": 0.3}}
    sampler = TemperedSMCSampler(
        TemperedGaussian(),
        proposal,
        args[proposal],
        "adaptive",
        seed=0,
        initial_distribution=PRIOR,
        adaptation="metric",
        moves="adaptive",
    )
    assert sampler.adaptation.max_moves == DEFAULT_MAX_MOVES[proposal]
    if proposal == "rw":
        assert sampler.forward_kernel.scale == pytest.approx(2.38 / np.sqrt(DIM))
    _, stats = sampler.run(500, 15)

    assert stats.phi[-1] == 1.0
    assert stats.metric.shape == (15, DIM)
    np.testing.assert_allclose(stats.metric[-1], VARIANCE, rtol=0.3)
    assert np.all(stats.num_moves >= 1) and np.all(stats.num_evaluations > 0)
    error = np.abs(stats.mean_estimate[-1] - MEAN) / np.sqrt(VARIANCE)
    assert np.all(error < 0.5), error


def test_sampler_keeps_a_user_rw_scale():
    sampler = TemperedSMCSampler(
        TemperedGaussian(), "rw", {"scale": 0.7}, adaptation="metric", seed=0
    )
    assert sampler.forward_kernel.scale == 0.7


def test_sampler_moves_without_metric_adaptation():
    sampler = TemperedSMCSampler(TemperedGaussian(), "rw", {"cov": 0.5}, seed=0, moves=4)
    assert sampler.adaptation is not None and not sampler.adaptation.adapt_metric
    _, stats = sampler.run(64, 3)
    np.testing.assert_array_equal(stats.num_moves, 4)
    np.testing.assert_array_equal(sampler.forward_kernel.variance, 0.5)


def test_sampler_is_reproducible_with_adaptation():
    results = []
    for _ in range(2):
        sampler = TemperedSMCSampler(
            TemperedGaussian(),
            "hmc",
            {"step_size": 0.3, "num_steps": 3},
            "adaptive",
            seed=5,
            initial_distribution=PRIOR,
            adaptation="metric",
            moves="adaptive",
        )
        _, stats = sampler.run(128, 6)
        results.append((stats.mean_estimate, stats.metric, stats.num_moves))
    for first, second in zip(*results, strict=True):
        np.testing.assert_array_equal(first, second)


def test_sampler_rejects_unknown_adaptation():
    with pytest.raises(ValueError, match="Invalid adaptation 'dual-averaging'"):
        TemperedSMCSampler(TemperedGaussian(), "hmc", adaptation="dual-averaging")
