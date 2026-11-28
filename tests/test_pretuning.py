"""Pre-tuning of step sizes, numbers of steps and RW scales (Buchholz, Chopin & Jacob, Alg. 6)."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc import TemperedSMCSampler
from pysmc.adaption import PreTuning
from pysmc.adaption.pretuning import (
    draw_from_scores,
    fit_through_origin,
    proposal_kind,
    update_max_num_steps,
    weighted_median,
)
from pysmc.proposal import HMCProposal, NUTSProposal, RWProposal
from pysmc.random import ParticleRandom, Site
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


def exact_state(target, num, rng):
    state = SMCState(target, num)
    state.positions = MEAN + np.sqrt(VARIANCE) * rng.standard_normal((num, DIM))
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.momenta = np.zeros_like(state.positions)
    state.normalised_weights = np.full(num, 1 / num)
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


# --- Building blocks ---------------------------------------------------------------------------


def test_weighted_median():
    assert weighted_median([3.0, 1.0, 2.0], [1, 1, 1]) == 2.0
    assert weighted_median([1.0, 2.0, 3.0], [1, 1, 5]) == 3.0
    assert weighted_median([1.0, 2.0, 3.0, 100.0], [1, 1, 1, 0]) == 2.0  # zero weight ignored
    values = np.random.default_rng(0).normal(size=1001)
    assert weighted_median(values, np.ones(1001)) == np.median(values)


def test_fit_through_origin_minimises_absolute_deviation_and_resists_outliers():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.1, 1.0, 400)
    y = 2.0 * x + 0.05 * rng.normal(size=400)
    y[:40] = 100.0  # 10% outliers
    w = rng.uniform(0.5, 1.5, 400)

    a = fit_through_origin(x, y, w)

    grid = np.linspace(1.5, 2.5, 20001)
    loss = np.abs(y[None, :] - grid[:, None] * x[None, :]) @ w
    assert abs(a - grid[np.argmin(loss)]) < 1e-4
    assert abs(a - 2.0) < 0.05


def test_draw_from_scores():
    rand = ParticleRandom(0)
    scores = np.array([0.0, 1.0, 3.0, 6.0])
    index, uniform = draw_from_scores(scores, rand.draws(np.arange(100_000)), Site.PRETUNE_POOL)
    assert not uniform
    np.testing.assert_allclose(np.bincount(index, minlength=4) / 1e5, scores / 10, atol=0.005)
    index, uniform = draw_from_scores(np.zeros(5), rand.draws(np.arange(1000)), Site.PRETUNE_POOL)
    assert uniform and set(index) == set(range(5))


@pytest.mark.parametrize(
    "chosen, current, expected",
    [
        ([5, 5, 3, 1, 5, 2, 2, 2, 2, 2], 25, 10),  # 30% at the largest (5): raise to 5 + 5
        ([12] + [3] * 99, 25, 7),  # 1% at the largest (12): lower to 12 - 5
        ([4] + [1] * 99, 25, 25),  # 1% at 4, but 4 - 5 < 1: unchanged
        ([8] * 7 + [2] * 93, 25, 25),  # 7%: between the thresholds, unchanged
    ],
)
def test_max_num_steps_rule(chosen, current, expected):
    assert update_max_num_steps(chosen, current, 5, 0.1, 0.05) == expected


def test_proposal_kind():
    target = Gaussian()
    assert [proposal_kind(kernel(k, target, None)) for k in ("rw", "hmc", "nuts")] == [
        "rw",
        "hmc",
        "nuts",
    ]
    with pytest.raises(TypeError, match="Pre-tuning supports"):
        proposal_kind(object())


# --- One tune call -----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["rw", "hmc", "nuts"])
def test_tune_follows_the_method(kind):
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, 2000, rng)
    before = state.copy()
    k = kernel(kind, target, rng)
    tuning = PreTuning(kind, DIM, rng=rng, initial_trial_max=0.5 if kind != "rw" else 2.0)
    trial_max = tuning.trial_max

    tuning.tune(state, k)

    # The trials leave the state unchanged
    for name in ("positions", "log_pdfs", "log_pdf_grads", "normalised_weights"):
        np.testing.assert_array_equal(getattr(state, name), getattr(before, name))

    trial, last = tuning.last_trial, tuning.last
    assert np.all((trial["step"] > 0) & (trial["step"] <= trial_max))
    assert last["trial_max"] == trial_max

    # eps* from the median regression through the origin, to the target
    target_log = abs(np.log(tuning.target_acceptance))
    a = fit_through_origin(trial["step"] ** 2, trial["response"], trial["weights"])
    assert last["fitted"] == pytest.approx(np.sqrt(target_log / a), rel=1e-12)
    good = trial["response"] < target_log
    assert tuning.trial_max == pytest.approx(max(last["fitted"], trial["step"][good].max()))
    assert not last["fallback"]

    # The move's values are the chosen trials
    chosen = trial["step"][trial["index"]]
    applied = k.scale if kind == "rw" else k.step_size
    np.testing.assert_array_equal(applied, chosen)
    if kind == "hmc":
        np.testing.assert_array_equal(k.num_steps, trial["num_steps"][trial["index"]])
    assert last["step_size_mean"] == pytest.approx(chosen.mean())
    assert last["num_trial_evaluations"] > 0


def test_nuts_fits_the_acceptance_statistic():
    rng = np.random.default_rng(1)
    target = Gaussian()
    state = exact_state(target, 500, rng)
    k = kernel("nuts", target, rng)
    tuning = PreTuning("nuts", DIM, rng=rng, initial_trial_max=1.0)
    captured = {}
    original = k.propose

    def capture(s):
        out = original(s)
        captured["accept"] = k.last_acceptance_probability.copy()
        return out

    k.propose = capture
    tuning.tune(state, k)
    expected = np.clip(-np.log(captured["accept"]), 0, 1e6)
    np.testing.assert_allclose(tuning.last_trial["response"], expected)


@pytest.mark.parametrize("kind", ["rw", "hmc"])
def test_fitted_value_gives_about_the_target_acceptance(kind):
    """After a few iterations eps* (or s*) settles where the median trial move has about the
    target acceptance probability. The model |log ratio| = a eps^2 is approximate, so this is
    checked within a factor of 2 on the median |log acceptance ratio|."""
    rng = np.random.default_rng(2)
    target = Gaussian()
    k = kernel(kind, target, rng)
    tuning = PreTuning(kind, DIM, rng=rng)
    for _ in range(8):
        tuning.tune(exact_state(target, 2000, rng), k)
    fitted = tuning.last["fitted"]

    # Direct computation: trial moves all at the fitted value
    state = exact_state(target, 4000, rng)
    if kind == "rw":
        k.set_scale(fitted)
    else:
        k.set_step_size(fitted)
        k.set_num_steps(rng.integers(1, tuning.max_num_steps + 1, size=4000))
    k.propose(state)
    median = np.median(np.abs(k.last_log_acceptance_ratio))
    ratio = median / abs(np.log(tuning.target_acceptance))
    assert 0.5 < ratio < 2.0, (fitted, ratio)


def test_max_num_steps_is_updated_and_recorded():
    rng = np.random.default_rng(3)
    target = Gaussian()
    k = kernel("hmc", target, rng)
    tuning = PreTuning("hmc", DIM, rng=rng, initial_trial_max=0.5)
    history = []
    for _ in range(6):
        tuning.tune(exact_state(target, 1000, rng), k)
        history.append(tuning.last["max_num_steps"])
        assert tuning.max_num_steps == history[-1]
    assert history[-1] != 25  # it moved from its start
    assert np.all(np.isfinite(history))


# --- Fallbacks ---------------------------------------------------------------------------------


class FakeHMC:
    """Just enough of an HMC kernel for PreTuning, with scripted trial results."""

    def __init__(self, log_ratio, jump=1.0):
        self.log_ratio, self.jump = log_ratio, jump
        self.inv_metric = np.ones(DIM)

    def set_step_size(self, step):
        self.step_size = np.asarray(step, float)

    def set_num_steps(self, num_steps):
        self.num_steps = np.asarray(num_steps)

    def propose(self, state):
        num = state.num_particles_local
        self.last_step_size = np.broadcast_to(self.step_size, (num,))
        self.last_num_steps = np.broadcast_to(self.num_steps, (num,))
        self.last_log_acceptance_ratio = np.broadcast_to(self.log_ratio, (num,)).astype(float)
        self.last_acceptance_probability = np.ones(num)
        self.last_cost = np.array(self.last_num_steps, dtype=int)
        self.last_proposed_positions = state.positions + self.jump
        return state


def test_fallback_when_no_trial_is_usable():
    rng = np.random.default_rng(0)
    tuning = PreTuning("hmc", DIM, rng=rng, initial_trial_max=0.2)
    tuning.tune(exact_state(Gaussian(), 50, rng), FakeHMC(np.nan))
    assert tuning.last["fallback"] and np.isnan(tuning.last["fitted"])
    assert tuning.trial_max == pytest.approx(0.1)  # halved


def test_fallback_when_the_fit_is_degenerate():
    rng = np.random.default_rng(0)
    tuning = PreTuning("hmc", DIM, rng=rng, initial_trial_max=0.2)
    tuning.tune(exact_state(Gaussian(), 50, rng), FakeHMC(0.0))  # no energy error: a = 0
    assert tuning.last["fallback"]
    assert tuning.last["fitted"] == pytest.approx(tuning.last_trial["step"].mean())


def test_fallback_when_no_trial_scores():
    rng = np.random.default_rng(0)
    tuning = PreTuning("hmc", DIM, rng=rng, initial_trial_max=0.2)
    tuning.tune(exact_state(Gaussian(), 50, rng), FakeHMC(-0.1, jump=0.0))  # nothing moves
    assert tuning.last["fallback"]
    assert len(set(tuning.last_trial["index"])) > 1  # uniform draws, not one trial


def test_diverging_trials_are_clipped_not_dropped():
    rng = np.random.default_rng(0)
    tuning = PreTuning("hmc", DIM, rng=rng, initial_trial_max=0.2)
    tuning.tune(exact_state(Gaussian(), 50, rng), FakeHMC(-np.inf))
    assert np.all(tuning.last_trial["response"] == 1e6)


# --- NUTS trial depth cap ----------------------------------------------------------------------


def test_nuts_trial_depth_cap_is_applied_to_trials_only():
    rng = np.random.default_rng(0)
    target = Gaussian()
    costs = {}
    for cap in (None, 3):
        k = kernel("nuts", target, np.random.default_rng(1))
        tuning = PreTuning("nuts", DIM, rng=np.random.default_rng(1), trial_max_tree_depth=cap)
        tuning.tune(exact_state(target, 500, np.random.default_rng(2)), k)
        costs[cap] = tuning.last["num_trial_evaluations"]
        assert k.max_tree_depth == 10  # restored for the real move
    assert costs[3] <= 500 * (2**3 - 1) < costs[None]
    with pytest.raises(ValueError, match="NUTS only"):
        PreTuning("hmc", DIM, rng=rng, trial_max_tree_depth=3)


# --- Validity and validation -------------------------------------------------------------------


def test_a_pretuned_move_preserves_exact_draws():
    num, z_threshold = 20_000, 4.0
    rng = np.random.default_rng(0)
    target = Gaussian()
    k = kernel("hmc", target, rng)
    tuning = PreTuning("hmc", DIM, rng=rng, initial_trial_max=0.5)
    state = exact_state(target, num, rng)
    tuning.tune(state, k)
    moved = k.propose(state).positions

    mean_z = (moved.mean(axis=0) - MEAN) / np.sqrt(VARIANCE / num)
    variance_z = (moved.var(axis=0) - VARIANCE) / (VARIANCE * np.sqrt(2 / num))
    assert np.all(np.abs(mean_z) < z_threshold), mean_z
    assert np.all(np.abs(variance_z) < z_threshold), variance_z


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"target_acceptance": 1.0}, "target_acceptance"),
        ({"initial_trial_max": 0.0}, "initial_trial_max"),
        ({"max_num_steps": 0}, "max_num_steps"),
        ({"raise_fraction": 0.01, "lower_fraction": 0.05}, "lower_fraction"),
        ({"log_ratio_clip": -1.0}, "log_ratio_clip"),
    ],
)
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PreTuning("hmc", DIM, **kwargs)


def test_default_targets_and_trial_ranges():
    assert PreTuning("rw", DIM).target_acceptance == 0.234
    assert PreTuning("hmc", DIM).target_acceptance == 0.9
    assert PreTuning("rw", DIM).trial_max == 1.0
    assert PreTuning("hmc", 70).trial_max == 0.1
    assert PreTuning("nuts", 71).trial_max == 0.01


# --- Sampler API -------------------------------------------------------------------------------


@pytest.mark.parametrize("proposal", ["rw", "hmc", "nuts"])
def test_sampler_pretunes(proposal):
    sampler = TemperedSMCSampler(
        TemperedGaussian(),
        proposal,
        tempering_scheme="adaptive",
        seed=0,
        initial_distribution=PRIOR,
        adaptation="pretuning",
    )
    _, stats = sampler.run(400, 12)

    assert stats.phi[-1] == 1.0
    assert np.all(np.isfinite(stats.trial_max)) and np.all(np.isfinite(stats.step_size_mean))
    assert np.all(stats.num_trial_evaluations > 0)
    assert np.all(np.isfinite(stats.max_num_steps)) == (proposal == "hmc")
    applied = sampler.forward_kernel.scale if proposal == "rw" else sampler.forward_kernel.step_size
    assert np.ndim(applied) == 1  # per-particle values
    error = np.abs(stats.mean_estimate[-1] - MEAN) / np.sqrt(VARIANCE)
    assert np.all(error < 0.5), error


def test_sampler_forwards_and_validates_adaptation_args():
    sampler = TemperedSMCSampler(
        TemperedGaussian(),
        "rw",
        adaptation="pretuning",
        adaptation_args={"target_acceptance": 0.3, "initial_trial_max": 0.5},
    )
    tuning = sampler.adaptation.step_size_tuning
    assert tuning.target_acceptance == 0.3 and tuning.trial_max == 0.5
    with pytest.raises(ValueError, match="adaptation_args"):
        TemperedSMCSampler(TemperedGaussian(), "rw", adaptation="metric", adaptation_args={"a": 1})
    with pytest.raises(TypeError):
        TemperedSMCSampler(
            TemperedGaussian(), "rw", adaptation="pretuning", adaptation_args={"a": 1}
        )


def test_sampler_pretuning_is_reproducible():
    results = []
    for _ in range(2):
        sampler = TemperedSMCSampler(
            TemperedGaussian(),
            "hmc",
            tempering_scheme="adaptive",
            seed=4,
            initial_distribution=PRIOR,
            adaptation="pretuning",
        )
        _, stats = sampler.run(200, 6)
        results.append((stats.mean_estimate, stats.fitted_step_size, stats.max_num_steps))
    for first, second in zip(*results, strict=True):
        np.testing.assert_array_equal(first, second)


def test_without_pretuning_the_tuning_statistics_are_empty():
    sampler = TemperedSMCSampler(
        TemperedGaussian(), "hmc", {"step_size": 0.05, "num_steps": 3}, seed=0
    )
    _, stats = sampler.run(64, 3)
    assert np.all(np.isnan(stats.trial_max)) and np.all(stats.num_trial_evaluations == 0)


@pytest.mark.parametrize("kind", ["rw", "hmc"])
def test_chosen_values_follow_the_scores(kind):
    """The move's values are drawn from the trials in proportion to their scores: the mean
    chosen step size matches the score-weighted mean of the trial step sizes."""
    rng = np.random.default_rng(5)
    target = Gaussian()
    k = kernel(kind, target, rng)
    tuning = PreTuning(kind, DIM, rng=rng, initial_trial_max=0.6 if kind == "hmc" else 3.0)
    tuning.tune(exact_state(target, 20_000, rng), k)
    trial = tuning.last_trial

    p = trial["score"] / trial["score"].sum()
    expected = p @ trial["step"]
    spread = np.sqrt(p @ (trial["step"] - expected) ** 2)
    chosen = trial["step"][trial["index"]]
    assert abs(chosen.mean() - expected) < 4 * spread / np.sqrt(chosen.size)
    # and the scores matter: the unweighted mean is far off
    assert abs(trial["step"].mean() - expected) > 10 * spread / np.sqrt(chosen.size)
