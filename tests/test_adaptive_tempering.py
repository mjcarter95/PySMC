"""AdaptiveTempering: incremental weights without cancellation, and non-finite log likelihoods."""

from pathlib import Path

import numpy as np
import pytest

from pysmc.executor.sequential import SequentialExecutor
from pysmc.state import SMCState
from pysmc.tempering import AdaptiveTempering
from pysmc.tempering.adaptive_tempering import incremental_ess

DIM, N, ALPHA = 2, 200, 0.5


class Exploding:
    """N(0, 10^2 I) prior and a sharp likelihood of 20 terms, each of about -1e120 for x_0 > 1.

    Linear in phi, as AdaptiveTempering assumes. As in a Stan model whose likelihood is
    multiplied by phi, phi multiplies each term before the sum, which rounds differently from
    phi times the sum. Optionally, some particles get a log density of -inf (``neg_inf``) or
    NaN (``nan``) at every phi > 0.
    """

    dim = DIM
    weights = np.linspace(0.5, 1.5, 20)

    def __init__(self, neg_inf=(), nan=()):
        self.neg_inf, self.nan = list(neg_inf), list(nan)

    def logpdf(self, x, phi=1.0):
        x = np.atleast_2d(x)
        log_prior = -0.5 * np.sum(x**2, axis=-1) / 100.0
        term = -2.5 * np.sum((x - 0.5) ** 2, axis=-1)
        term = np.where(x[:, 0] > 1.0, -1e120 * (1.0 + x[:, 0] ** 2), term)
        out = log_prior + np.sum(phi * (term[:, None] * self.weights), axis=-1)
        if phi > 0:
            out[self.neg_inf] = -np.inf
            out[self.nan] = np.nan
        return out


def state_at(target, phi_old, seed=0):
    state = SMCState(target, N, gradients=False)
    state.positions = np.random.default_rng(seed).normal(size=(N, DIM))
    state.phi = phi_old
    return state


def ess_at(target, state, phi):
    """ESS of the incremental weights pi_phi / pi_phi_old over the usable particles, from the
    log likelihoods (the reference formula)."""
    log_lik = target.logpdf(state.positions, 1.0) - target.logpdf(state.positions, 0.0)
    log_lik = log_lik[np.isfinite(log_lik)]
    logw = (phi - state.phi_old) * log_lik
    w = np.exp(logw - logw.max())
    return w.sum() ** 2 / np.sum(w**2)


@pytest.mark.parametrize("phi_old", [0.0, 0.0016, 0.3])
def test_huge_log_densities_dont_break_the_bisection(phi_old):
    target = Exploding()
    state = state_at(target, phi_old)
    exploded = state.positions[:, 0] > 1.0
    assert 0 < exploded.sum() < N * (1 - ALPHA)
    # The old formula, (phi * log_lik + log_prior) - log pi_phi_old, is far from 0 at phi_old.
    lp0, lp1 = target.logpdf(state.positions, 0.0), target.logpdf(state.positions, 1.0)
    old = (phi_old * (lp1 - lp0) + lp0) - target.logpdf(state.positions, phi_old)
    if phi_old > 0:
        assert np.max(np.abs(old[exploded])) > 1.0

    AdaptiveTempering(ALPHA).calculate_phi(state)

    assert state.phi_old == phi_old
    assert phi_old < state.phi < 1.0
    assert ess_at(target, state, state.phi) == pytest.approx(ALPHA * N, rel=1e-6)


@pytest.mark.parametrize("scale", [1.0, 1e100, 1e200, 1e300])
def test_ess_at_phi_old_is_the_number_of_particles(scale):
    log_lik = -scale * np.random.default_rng(1).uniform(1.0, 2.0, size=N)
    assert incremental_ess(log_lik, 0.0, SequentialExecutor()) == pytest.approx(N, rel=1e-12)


def test_non_finite_log_likelihoods_get_zero_weight():
    neg_inf, nan = [0, 1, 2], [3, 4]
    target = Exploding(neg_inf=neg_inf, nan=nan)
    state = state_at(target, 0.0016)

    with np.errstate(invalid="ignore"):
        AdaptiveTempering(ALPHA).calculate_phi(state)

    assert 0.0016 < state.phi <= 1.0
    with np.errstate(invalid="ignore"):
        assert ess_at(target, state, state.phi) == pytest.approx(ALPHA * N, rel=1e-6)


def test_too_few_usable_particles_raise_a_clear_error():
    target = Exploding(neg_inf=range(N // 2), nan=range(N // 2, N // 2 + 10))
    state = state_at(target, 0.1)
    with pytest.raises(ValueError, match="only 90 of 200 particles have a finite log likelihood"):
        with np.errstate(invalid="ignore"):
            AdaptiveTempering(ALPHA).calculate_phi(state)


def test_at_phi_one_the_temperature_stays_at_one():
    # Even with no usable particles: the run is already at the target.
    target = Exploding(neg_inf=range(N))
    state = state_at(target, 1.0)
    AdaptiveTempering(ALPHA).calculate_phi(state)
    assert state.phi_old == 1.0 and state.phi == 1.0


ARMA = Path(__file__).resolve().parents[1] / "stan_models" / "arma"


def arma_target():
    pysmc = pytest.importorskip("pysmc")
    if not pysmc.has_bridgestan:
        pytest.skip("BridgeStan is not installed")
    return pysmc.StanModel("arma", str(ARMA / "arma.stan"), data_path=str(ARMA / "arma.json"))


def test_arma_reproduction_reaches_phi_one():
    import pysmc

    sampler = pysmc.TemperedSMCSampler(
        arma_target(), "nuts", {"step_size": 0.3}, "adaptive", seed=13, adaptation="metric"
    )
    _, stats = sampler.run(256, 40)
    assert stats.phi[-1] == 1.0
    assert stats.num_distinct[-1] == 256


def test_arma_with_a_fixed_step_size_is_flagged():
    # With a fixed step size the NUTS moves stop accepting as phi grows, and resampling leaves
    # copies of a few particles. The weights alone give an ESS near N, so phi still reaches 1;
    # the count of distinct particles flags the run.
    import pysmc

    sampler = pysmc.TemperedSMCSampler(
        arma_target(), "nuts", {"step_size": 0.3}, "adaptive", seed=13
    )
    with pytest.warns(UserWarning, match="final particles .* are distinct"):
        _, stats = sampler.run(256, 40)
    assert stats.phi[-1] == 1.0
    assert stats.num_distinct[-1] < 0.25 * 256


# --- Root finder ---------------------------------------------------------------------------------


@pytest.mark.parametrize("phi_old", [0.0, 0.0016, 0.3])
def test_brentq_agrees_with_bisect(phi_old):
    phis = {}
    for solver in AdaptiveTempering.SOLVERS:
        state = state_at(Exploding(), phi_old)
        AdaptiveTempering(ALPHA, solver=solver).calculate_phi(state)
        phis[solver] = state.phi
    assert phis["brentq"] == pytest.approx(phis["bisect"], abs=1e-10)
    assert phi_old < phis["brentq"] < 1.0


def test_brentq_needs_fewer_ess_evaluations(monkeypatch):
    import pysmc.tempering.adaptive_tempering as module

    calls = {}
    for solver in AdaptiveTempering.SOLVERS:
        count = [0]

        def counting(*args, _count=count, **kwargs):
            _count[0] += 1
            return incremental_ess(*args, **kwargs)

        monkeypatch.setattr(module, "incremental_ess", counting)
        AdaptiveTempering(ALPHA, solver=solver).calculate_phi(state_at(Exploding(), 0.0016))
        calls[solver] = count[0]
    assert calls["brentq"] < calls["bisect"] / 2, calls


def test_invalid_solver_raises():
    with pytest.raises(ValueError, match="Invalid solver 'newton'"):
        AdaptiveTempering(solver="newton")


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5])
def test_alpha_outside_the_open_unit_interval_is_rejected(alpha):
    with pytest.raises(ValueError, match="alpha must be in"):
        AdaptiveTempering(alpha)


def test_invalid_measure_raises():
    with pytest.raises(ValueError, match="Invalid measure 'kish'"):
        AdaptiveTempering(measure="kish")


def test_sampler_forwards_tempering_args():
    pysmc = pytest.importorskip("pysmc")
    sampler = pysmc.TemperedSMCSampler(
        Exploding(),
        tempering_scheme="adaptive",
        tempering_args={"alpha": 0.7, "solver": "brentq", "measure": "cess"},
    )
    assert sampler.tempering.alpha == 0.7 and sampler.tempering.solver == "brentq"
    assert sampler.tempering.measure == "cess"
    assert sampler.initialiser.tempering is sampler.tempering
    assert sampler.engine.tempering is sampler.tempering
    with pytest.raises(ValueError, match="tempering_args are options of adaptive tempering"):
        pysmc.TemperedSMCSampler(Exploding(), tempering_args={"solver": "brentq"})


# --- Conditional ESS: the current weights ---------------------------------------------------------


def reweighted_state(target, phi_old, seed=0):
    """A state at phi_old with uneven weights, as when the particles haven't been resampled."""
    state = state_at(target, phi_old, seed)
    log_w = np.random.default_rng(seed + 1).normal(scale=1.5, size=N)
    state.log_weights = log_w
    state.log_normalising_constant = float(np.log(np.sum(np.exp(log_w))))
    state.normalised_weights = np.exp(log_w - state.log_normalising_constant)
    return state


def cess_at(target, state, phi):
    """Conditional ESS N (sum W w)^2 / sum W w^2, the reference formula."""
    log_lik = target.logpdf(state.positions, 1.0) - target.logpdf(state.positions, 0.0)
    W = state.normalised_weights
    w = np.exp((phi - state.phi_old) * log_lik - np.max((phi - state.phi_old) * log_lik))
    return N * np.sum(W * w) ** 2 / np.sum(W * w**2)


def test_cess_uses_the_current_weights():
    target = Exploding()
    state = reweighted_state(target, 0.0016)
    assert state.ess < ALPHA * N  # the ESS of the weights alone couldn't reach alpha * N

    AdaptiveTempering(ALPHA, measure="cess").calculate_phi(state)

    assert 0.0016 < state.phi < 1.0
    assert cess_at(target, state, state.phi) == pytest.approx(ALPHA * N, rel=1e-6)
    assert ess_at(target, state, state.phi) != pytest.approx(ALPHA * N, rel=1e-3)


def test_ess_ignores_the_current_weights():
    # The default measure: the same temperature as with equal weights.
    target = Exploding()
    state = reweighted_state(target, 0.0016)
    AdaptiveTempering(ALPHA).calculate_phi(state)
    assert ess_at(target, state, state.phi) == pytest.approx(ALPHA * N, rel=1e-6)


@pytest.mark.parametrize("measure", AdaptiveTempering.MEASURES)
def test_equal_weights_choose_the_same_temperature_with_either_measure(measure):
    # With every weight 1/N the conditional ESS is the ESS of the incremental weights: the ESS
    # gives bitwise the same temperature as before, the CESS the same up to rounding.
    target = Exploding()
    state = state_at(target, 0.0016)
    log_lik = target.logpdf(state.positions, 1.0) - target.logpdf(state.positions, 0.0)
    from scipy.optimize import bisect

    expected = bisect(
        lambda p: incremental_ess(log_lik, p - 0.0016, SequentialExecutor()) - ALPHA * N,
        0.0016,
        1.0,
    )
    AdaptiveTempering(ALPHA, measure=measure).calculate_phi(state)
    if measure == "ess":
        assert state.phi == expected
    else:
        assert state.phi == pytest.approx(expected, rel=1e-12)


def test_conditional_ess_at_phi_old_is_the_number_of_particles():
    log_lik = -np.random.default_rng(1).uniform(1.0, 2.0, size=N)
    log_w = np.random.default_rng(2).normal(size=N)
    log_w -= np.log(np.sum(np.exp(log_w)))
    ess = incremental_ess(log_lik, 0.0, SequentialExecutor(), log_weights=log_w, num_particles=N)
    assert ess == pytest.approx(N, rel=1e-12)


# --- Never and always resampling -----------------------------------------------------------------


class Gaussian:
    """Prior N(0, 4 I), likelihood N(x; 1, I)."""

    dim = DIM

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.125 * np.sum(x**2, axis=-1) - 0.5 * phi * np.sum((x - 1.0) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -0.25 * np.asarray(x) - phi * (np.asarray(x) - 1.0)


@pytest.mark.parametrize("measure", AdaptiveTempering.MEASURES)
@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_tempered_run_never_or_always_resamples(threshold, measure):
    import pysmc

    sampler = pysmc.TemperedSMCSampler(
        Gaussian(),
        "rw",
        tempering_scheme="adaptive",
        seed=0,
        resampling_threshold=threshold,
        tempering_args={"measure": measure},
    )
    _, stats = sampler.run(N, 30)
    assert stats.phi[-1] == 1.0
    assert np.all(stats.resampled == bool(threshold))
    # Posterior N(0.8, 0.8 I)
    np.testing.assert_allclose(stats.mean_estimate[-1], 0.8, atol=0.25)
