"""FT tuning of step sizes, numbers of steps and RW scales (Buchholz, Chopin & Jacob, Alg. 5)."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal, truncnorm

from pysmc import TemperedSMCSampler
from pysmc.adaption import FTTuning, TemperingAdaptation
from pysmc.adaption.ft import perturb_num_steps, perturb_positive
from pysmc.proposal import HMCProposal, NUTSProposal, RWProposal
from pysmc.random import ParticleRandom
from pysmc.state import SMCState

DIM = 3
MEAN = np.array([0.5, -1.0, 2.0])
VARIANCE = np.array([1e-2, 1.0, 25.0])


class Gaussian:
    dim = DIM

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum((np.asarray(x) - MEAN) ** 2 / VARIANCE, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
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


def kernel(kind, target, rng):
    if kind == "rw":
        k = RWProposal(target, rng=rng)
        k.set_metric(VARIANCE)
    elif kind == "hmc":
        k = HMCProposal(target, 0.1, 3, inv_metric=VARIANCE, rng=rng)
    else:
        k = NUTSProposal(target, 0.1, inv_metric=VARIANCE, rng=rng)
    return k


# --- Perturbations -----------------------------------------------------------------------------


def test_step_size_perturbation_is_a_positive_truncated_normal():
    rand = ParticleRandom(0)
    far = perturb_positive(np.full(100_000, 0.5), 0.015, rand.draws(np.arange(100_000)))
    assert abs(far.mean() - 0.5) < 2e-4 and abs(far.std() - 0.015) < 2e-4

    near = perturb_positive(np.full(100_000, 0.005), 0.015, rand.draws(np.arange(100_000)))
    assert np.all(near > 0)
    expected = truncnorm(-0.005 / 0.015, np.inf, loc=0.005, scale=0.015)
    assert abs(near.mean() - expected.mean()) < 3 * expected.std() / np.sqrt(near.size)


def test_num_steps_perturbation():
    rand = ParticleRandom(0)
    moved = perturb_num_steps(np.full(90_000, 10), 1, 200, rand.draws(np.arange(90_000))) - 10
    np.testing.assert_allclose(np.bincount(moved + 1, minlength=3) / 90_000, 1 / 3, atol=0.01)
    draws = rand.draws(np.arange(1000))
    assert set(perturb_num_steps(np.ones(1000, dtype=int), 1, 200, draws)) == {1, 2}
    assert set(perturb_num_steps(np.full(1000, 200), 1, 200, draws)) == {199, 200}


# --- Initial values ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["rw", "hmc", "nuts"])
def test_first_temperature_draws_initial_values(kind):
    rng = np.random.default_rng(0)
    target = Gaussian()
    k = kernel(kind, target, rng)
    tuning = FTTuning(kind, DIM, rng=rng)
    tuning.tune(exact_state(target, 5000, rng), k)

    step = k.scale if kind == "rw" else k.step_size
    top = 1.0 if kind == "rw" else 0.1
    assert np.all((step > 0) & (step <= top)) and abs(step.mean() - top / 2) < 0.02 * top
    if kind == "hmc":
        assert set(k.num_steps) == set(range(1, 25))
    assert np.isnan(tuning.last["mean_score"])


def test_default_initial_ranges():
    assert FTTuning("rw", DIM).initial_max == 1.0
    assert FTTuning("hmc", 70).initial_max == 0.1
    assert FTTuning("nuts", 71).initial_max == 0.01


# --- Scores ------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["rw", "hmc", "nuts"])
def test_scores_match_a_direct_computation(kind):
    rng = np.random.default_rng(1)
    target = Gaussian()
    weights = rng.uniform(size=400)
    state = exact_state(target, 400, rng, weights / weights.sum())
    start = state.positions.copy()
    k = kernel(kind, target, rng)
    tuning = FTTuning(kind, DIM, rng=rng, initial_max=0.5 if kind != "rw" else 2.0)
    tuning.tune(state, k)

    k.propose(state)
    tuning.observe(state, k)

    jump = np.sum((k.last_proposed_positions - start) ** 2 / VARIANCE, axis=1)
    score = jump * k.last_acceptance_probability / k.last_cost
    np.testing.assert_allclose(tuning.pool["score"], score * state.normalised_weights)
    assert tuning.pool["mean_score"] == pytest.approx(score @ state.normalised_weights)
    used = k.scale if kind == "rw" else k.last_step_size
    np.testing.assert_array_equal(tuning.pool["step"], used)
    if kind == "hmc":
        np.testing.assert_array_equal(tuning.pool["num_steps"], k.last_num_steps)


# --- Resampling the tuning values --------------------------------------------------------------


def test_values_are_drawn_by_score_then_perturbed():
    rng = np.random.default_rng(2)
    target = Gaussian()
    num = 20_000
    k = kernel("hmc", target, rng)
    tuning = FTTuning("hmc", DIM, rng=rng)
    steps = rng.uniform(0.1, 1.0, num)
    score = steps**2  # favour large step sizes
    tuning.pool = {
        "step": steps,
        "num_steps": np.full(num, 50),
        "score": score,
        "mean_score": 1.0,
    }

    tuning.tune(exact_state(target, num, rng), k)

    p = score / score.sum()
    expected = p @ steps
    spread = np.sqrt(p @ (steps - expected) ** 2 + 0.015**2)
    assert abs(k.step_size.mean() - expected) < 4 * spread / np.sqrt(num)
    assert abs(steps.mean() - expected) > 10 * spread / np.sqrt(num)  # the scores matter
    assert set(k.num_steps) == {49, 50, 51}
    assert not np.isin(k.step_size, steps).any()  # every value was perturbed


def test_no_positive_score_draws_uniformly():
    rng = np.random.default_rng(3)
    target = Gaussian()
    k = kernel("rw", target, rng)
    tuning = FTTuning("rw", DIM, rng=rng)
    tuning.pool = {"step": np.linspace(0.1, 1, 100), "num_steps": None, "score": np.zeros(100)}
    tuning.pool["mean_score"] = 0.0
    tuning.tune(exact_state(target, 100, rng), k)
    assert tuning.last["fallback"]
    assert k.scale.std() > 0.15  # spread over the pool, not one value


def test_only_the_first_move_of_each_temperature_is_scored():
    rng = np.random.default_rng(4)
    target = Gaussian()
    k = kernel("rw", target, rng)
    tuning = FTTuning("rw", DIM, rng=rng)
    calls = []
    original = tuning.observe

    def spy(state, kernel_):
        calls.append(state.positions_old.copy())
        return original(state, kernel_)

    tuning.observe = spy
    adaptation = TemperingAdaptation(k, moves=4, step_size_tuning=tuning)
    for _ in range(3):
        state = exact_state(target, 50, rng)
        start = state.positions.copy()
        adaptation.adapt(state)
        adaptation.move(state)
        np.testing.assert_array_equal(calls[-1], start)  # scored from the first move's start
    assert len(calls) == 3 and adaptation.num_moves == 4


# --- Convergence and validity ------------------------------------------------------------------


def test_rw_scale_concentrates_near_the_best_score():
    """At a fixed target, the RW scales concentrate near the scale that maximises the expected
    score (squared jump in the target's units times acceptance), computed directly."""
    rng = np.random.default_rng(5)
    target = Gaussian()
    grid = np.linspace(0.3, 3.0, 28)
    expected_score = []
    for s in grid:
        k = kernel("rw", target, rng)
        k.set_scale(s)
        state = exact_state(target, 20_000, rng)
        start = state.positions.copy()
        k.propose(state)
        jump = np.sum((k.last_proposed_positions - start) ** 2 / VARIANCE, axis=1)
        expected_score.append(np.mean(jump * k.last_acceptance_probability))
    best = grid[np.argmax(expected_score)]

    k = kernel("rw", target, rng)
    tuning = FTTuning("rw", DIM, rng=rng, step_size_sd=0.1)
    adaptation = TemperingAdaptation(k, adapt_metric=False, step_size_tuning=tuning)
    for _ in range(60):
        state = exact_state(target, 2000, rng)
        adaptation.adapt(state)
        adaptation.move(state)
    assert abs(tuning.last["step_size_mean"] - best) < 0.3 * best, (tuning.last, best)


def test_an_ft_tuned_move_preserves_exact_draws():
    num, z_threshold = 20_000, 4.0
    rng = np.random.default_rng(6)
    target = Gaussian()
    k = kernel("hmc", target, rng)
    tuning = FTTuning("hmc", DIM, rng=rng, initial_max=0.5)
    adaptation = TemperingAdaptation(k, adapt_metric=False, step_size_tuning=tuning)
    state = exact_state(target, num, rng)
    adaptation.adapt(state)
    adaptation.move(state)  # scores this move
    adaptation.adapt(state)  # values drawn from the scores
    moved = adaptation.move(state).positions

    mean_z = (moved.mean(axis=0) - MEAN) / np.sqrt(VARIANCE / num)
    variance_z = (moved.var(axis=0) - VARIANCE) / (VARIANCE * np.sqrt(2 / num))
    assert np.all(np.abs(mean_z) < z_threshold), mean_z
    assert np.all(np.abs(variance_z) < z_threshold), variance_z


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"initial_max": 0.0}, "initial_max"),
        ({"step_size_sd": -1.0}, "step_size_sd"),
        ({"min_num_steps": 0}, "min_num_steps"),
        ({"initial_num_steps": 300}, "initial_num_steps"),
    ],
)
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        FTTuning("hmc", DIM, **kwargs)


# --- Sampler API -------------------------------------------------------------------------------


@pytest.mark.parametrize("proposal", ["rw", "hmc", "nuts"])
def test_sampler_ft(proposal):
    args = {"initial_max": 0.5} if proposal == "nuts" else {}
    sampler = TemperedSMCSampler(
        TemperedGaussian(),
        proposal,
        tempering_scheme="adaptive",
        seed=0,
        initial_distribution=PRIOR,
        adaptation="ft",
        adaptation_args=args,
    )
    _, stats = sampler.run(400, 15)

    assert stats.phi[-1] == 1.0
    assert np.isnan(stats.mean_score[0]) and np.all(np.isfinite(stats.mean_score[1:]))
    assert np.all(np.isfinite(stats.step_size_mean)) and np.all(stats.num_trial_evaluations == 0)
    assert np.all(np.isnan(stats.trial_max))
    assert np.all(np.isfinite(stats.num_steps_mean)) == (proposal == "hmc")
    error = np.abs(stats.mean_estimate[-1] - MEAN) / np.sqrt(VARIANCE)
    assert np.all(error < 0.5), error


# Six iterations stop short of phi = 1; this test only checks the options and reproducibility.
@pytest.mark.filterwarnings("ignore:The tempered run ended")
def test_sampler_forwards_ft_options_and_is_reproducible():
    results = []
    for _ in range(2):
        sampler = TemperedSMCSampler(
            TemperedGaussian(),
            "hmc",
            tempering_scheme="adaptive",
            seed=7,
            initial_distribution=PRIOR,
            adaptation="ft",
            adaptation_args={"step_size_sd": 0.05, "initial_num_steps": 10},
        )
        assert sampler.adaptation.step_size_tuning.step_size_sd == 0.05
        _, stats = sampler.run(200, 6)
        results.append((stats.mean_estimate, stats.step_size_mean, stats.mean_score))
    for first, second in zip(*results, strict=True):
        np.testing.assert_array_equal(first, second)
