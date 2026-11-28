"""HMC proposals (per-particle step sizes and step counts, jitter), NUTS step-size jitter, the
leapfrog integrator they share, the use of stored values at the start of a move, and the
diagonal Gaussian momenta and RW steps."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc.proposal import (
    HMCProposal,
    NUTSProposal,
    RWProposal,
    UnadjustedHMCProposal,
    UnadjustedNUTSProposal,
    UnadjustedRWProposal,
)
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.utils import DiagonalGaussian, gaussian_momentum
from pysmc.random import ParticleRandom, Site
from pysmc.state import SMCState

MEAN = np.array([0.5, -1.0, 2.0])
COV = np.diag([0.5, 0.2, 2.0])
PRECISION = np.linalg.inv(COV)
INV_METRIC = np.array([0.3, 1.0, 2.5])


class Gaussian:
    """Gaussian target that counts the rows it evaluates."""

    dim = 3

    def __init__(self):
        self.logpdf_rows = 0
        self.grad_rows = 0

    def logpdf(self, x, phi=1.0):
        self.logpdf_rows += len(np.atleast_2d(x))
        return phi * multivariate_normal(MEAN, COV).logpdf(np.asarray(x))

    def logpdfgrad(self, x, phi=1.0):
        self.grad_rows += len(np.atleast_2d(x))
        return -phi * (np.asarray(x) - MEAN) @ PRECISION


class CombinedGaussian(Gaussian):
    """Gaussian target with a combined log density and gradient, like StanModel."""

    def __init__(self):
        super().__init__()
        self.combined_rows = 0

    def logpdf_and_grad(self, x, phi=1.0):
        self.combined_rows += len(np.atleast_2d(x))
        x = np.asarray(x)
        return (
            phi * multivariate_normal(MEAN, COV).logpdf(x),
            -phi * (x - MEAN) @ PRECISION,
        )


def make_state(target, num, rng):
    state = SMCState(target, num)
    state.positions = rng.multivariate_normal(MEAN, COV, size=num)
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.momenta = np.zeros_like(state.positions)
    return state


def reference_trajectory(target, x, r, step_size, num_steps, inv_metric):
    """One particle's leapfrog trajectory, written out step by step."""
    g = target.logpdfgrad(x)
    for _ in range(num_steps):
        r = r + step_size / 2 * g
        x = x + step_size * inv_metric * r
        g = target.logpdfgrad(x)
        r = r + step_size / 2 * g
    return x, r, g


# --- Per-particle step sizes and numbers of steps ----------------------------------------------


def test_per_particle_values_match_one_particle_at_a_time():
    rng = np.random.default_rng(0)
    target = Gaussian()
    num = 12
    step_size = np.linspace(0.05, 0.6, num)
    num_steps = np.arange(num) % 5 + 1
    state = make_state(target, num, rng)
    start = state.positions.copy()

    proposal = UnadjustedHMCProposal(
        target, step_size, num_steps, inv_metric=INV_METRIC, rng=np.random.default_rng(1)
    )
    moved = proposal.propose(state)

    r0 = moved.momenta_old
    for i in range(num):
        x, r, g = reference_trajectory(
            target, start[i], r0[i], step_size[i], num_steps[i], INV_METRIC
        )
        np.testing.assert_allclose(moved.positions[i], x, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(moved.momenta[i], r, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(moved.log_pdf_grads[i], g, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(moved.log_pdfs, target.logpdf(moved.positions), rtol=1e-12)
    np.testing.assert_array_equal(proposal.last_step_size, step_size)
    np.testing.assert_array_equal(proposal.last_num_steps, num_steps)


def test_scalar_and_constant_arrays_give_identical_moves():
    target = Gaussian()
    results = []
    for step_size, num_steps in ((0.3, 4), (np.full(8, 0.3), np.full(8, 4))):
        state = make_state(target, 8, np.random.default_rng(0))
        proposal = UnadjustedHMCProposal(target, step_size, num_steps, rng=np.random.default_rng(1))
        results.append(proposal.propose(state).positions)
    np.testing.assert_array_equal(results[0], results[1])


def test_particles_with_fewer_steps_cost_fewer_evaluations():
    rng = np.random.default_rng(0)
    target = Gaussian()
    num_steps = np.array([1, 2, 5, 3, 1, 4])
    state = make_state(target, len(num_steps), rng)
    target.logpdf_rows = target.grad_rows = 0

    UnadjustedHMCProposal(target, 0.2, num_steps, rng=rng).propose(state)

    # The state holds the gradient at the start, so one gradient per step; one log density per
    # particle, at its end
    assert target.grad_rows == num_steps.sum()
    assert target.logpdf_rows == len(num_steps)


def test_combined_evaluation_removes_the_extra_log_density():
    """With logpdf_and_grad (e.g. StanModel), the end-of-move log density comes with the last
    gradient: no separate logpdf call."""
    rng = np.random.default_rng(0)
    target = CombinedGaussian()
    state = make_state(target, 10, rng)
    target.logpdf_rows = target.grad_rows = 0

    UnadjustedHMCProposal(target, 0.2, 5, rng=rng).propose(state)

    assert target.logpdf_rows == 0
    assert target.combined_rows == 10
    assert target.grad_rows == 10 * 4  # the first 4 steps (the state holds the start's)


def test_set_step_size_and_num_steps():
    proposal = UnadjustedHMCProposal(Gaussian(), 0.2, 5)
    proposal.set_step_size(np.array([0.1, 0.2]))
    proposal.set_num_steps(np.array([3, 4]))
    np.testing.assert_array_equal(proposal.step_size, [0.1, 0.2])
    np.testing.assert_array_equal(proposal.num_steps, [3, 4])
    proposal.set_step_size(0.4)
    proposal.set_num_steps(np.int64(2))
    assert proposal.step_size == 0.4 and proposal.num_steps == 2


@pytest.mark.parametrize("step_size", [0.0, -0.1, np.nan, np.inf, [[0.1]], [], [0.1, -0.2]])
def test_invalid_step_size_raises(step_size):
    with pytest.raises(ValueError, match="step_size"):
        UnadjustedHMCProposal(Gaussian(), step_size, 5)


@pytest.mark.parametrize("num_steps", [0, -1, 2.5, 3.0, True, [[2]], [], [1, 0]])
def test_invalid_num_steps_raises(num_steps):
    with pytest.raises(ValueError, match="num_steps"):
        UnadjustedHMCProposal(Gaussian(), 0.2, num_steps)


@pytest.mark.parametrize("name", ["step_size", "num_steps"])
def test_per_particle_values_must_match_the_number_of_particles(name):
    rng = np.random.default_rng(0)
    target = Gaussian()
    args = {"step_size": 0.2, "num_steps": 3, name: np.array([1, 2, 3])}
    proposal = UnadjustedHMCProposal(target, rng=rng, **args)
    with pytest.raises(ValueError, match=f"{name} has 3 values, but there are 5 particles"):
        proposal.propose(make_state(target, 5, rng))


# --- Jitter ------------------------------------------------------------------------------------


@pytest.mark.parametrize("jitter", [-0.1, 1.0, 1.5, np.nan, True, [0.1]])
@pytest.mark.parametrize("name", ["step_size_jitter", "num_steps_jitter"])
def test_invalid_jitter_raises(name, jitter):
    with pytest.raises(ValueError, match=name):
        UnadjustedHMCProposal(Gaussian(), 0.2, 5, **{name: jitter})


@pytest.mark.parametrize("jitter", [-0.1, 1.0, np.nan, True])
def test_invalid_nuts_jitter_raises(jitter):
    with pytest.raises(ValueError, match="step_size_jitter"):
        UnadjustedNUTSProposal(Gaussian(), 0.2, step_size_jitter=jitter)


@pytest.mark.parametrize("cls", [UnadjustedNUTSProposal, NUTSProposal])
def test_nuts_jitter_draws_per_particle_step_sizes_in_range(cls):
    rng = np.random.default_rng(0)
    target = Gaussian()
    num = 500
    step_size = np.where(np.arange(num) % 2 == 0, 0.1, 0.3)
    proposal = cls(target, step_size, step_size_jitter=0.4, rng=rng)
    proposal.propose(make_state(target, num, rng))

    ratio = proposal.last_step_size / step_size
    assert np.all((ratio >= 0.6) & (ratio <= 1.4))
    assert ratio.std() > 0.15  # U(0.6, 1.4) has SD 0.23
    np.testing.assert_array_equal(proposal.step_size, step_size)  # the base value is kept


def test_nuts_without_jitter_moves_with_its_step_size():
    rng = np.random.default_rng(0)
    target = Gaussian()
    proposal = UnadjustedNUTSProposal(target, 0.25, rng=rng)
    proposal.propose(make_state(target, 4, rng))
    np.testing.assert_array_equal(proposal.last_step_size, np.full(4, 0.25))


def test_no_jitter_draws_only_momenta():
    """Zero jitter draws nothing but the momenta, keyed by particle at the move's event."""
    target = Gaussian()
    proposal = UnadjustedHMCProposal(target, 0.2, 5, rng=ParticleRandom(0))
    state = proposal.propose(make_state(target, 6, np.random.default_rng(1)))
    expected = ParticleRandom(0).draws(np.arange(6)).normal(Site.MOMENTUM, size=(3,))
    np.testing.assert_array_equal(state.momenta_old, expected)
    np.testing.assert_array_equal(proposal.last_step_size, np.full(6, 0.2))
    np.testing.assert_array_equal(proposal.last_num_steps, np.full(6, 5))


def test_jittered_values_stay_in_range_and_vary():
    rng = np.random.default_rng(0)
    target = Gaussian()
    num = 2000
    step_size = np.where(np.arange(num) % 2 == 0, 0.1, 0.4)
    num_steps = np.where(np.arange(num) % 2 == 0, 3, 10)
    proposal = UnadjustedHMCProposal(
        target, step_size, num_steps, step_size_jitter=0.5, num_steps_jitter=0.6, rng=rng
    )
    proposal.propose(make_state(target, num, rng))

    ratio = proposal.last_step_size / step_size
    assert np.all((ratio >= 0.5) & (ratio <= 1.5))
    assert ratio.std() > 0.2  # U(0.5, 1.5) has SD 0.29
    low = np.maximum(1, np.ceil(0.4 * num_steps))
    assert np.all((proposal.last_num_steps >= low) & (proposal.last_num_steps <= num_steps))
    # Every allowed number of steps occurs: 2-3 for L = 3, 4-10 for L = 10
    assert set(proposal.last_num_steps[::2]) == {2, 3}
    assert set(proposal.last_num_steps[1::2]) == set(range(4, 11))


def test_jittered_hmc_preserves_exact_draws_from_the_target():
    num, z_threshold = 20_000, 4.0
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = make_state(target, num, rng)
    proposal = HMCProposal(
        target, 0.6, 6, inv_metric=INV_METRIC, step_size_jitter=0.8, num_steps_jitter=0.8, rng=rng
    )
    moved = proposal.propose(state).positions

    variance = np.diag(COV)
    mean_z = (moved.mean(axis=0) - MEAN) / np.sqrt(variance / num)
    variance_z = (moved.var(axis=0) - variance) / (variance * np.sqrt(2 / num))
    assert np.all(np.abs(mean_z) < z_threshold), mean_z
    assert np.all(np.abs(variance_z) < z_threshold), variance_z
    assert np.mean(np.any(moved != state.positions_old, axis=1)) > 0.5  # most moves accepted


# --- Shared leapfrog integrator ----------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda t: UnadjustedHMCProposal(t, 0.2, 5, inv_metric=INV_METRIC),
        lambda t: HMCProposal(t, 0.2, 5, inv_metric=INV_METRIC),
        lambda t: UnadjustedNUTSProposal(t, 0.2, inv_metric=INV_METRIC),
    ],
    ids=["unadjusted-hmc", "hmc", "nuts"],
)
def test_proposals_share_the_leapfrog_integrator(make):
    proposal = make(Gaussian())
    assert type(proposal.integrator) is LeapfrogIntegrator
    np.testing.assert_array_equal(proposal.integrator.inv_metric, INV_METRIC)
    proposal.set_metric(2 * INV_METRIC)
    np.testing.assert_array_equal(proposal.integrator.inv_metric, 2 * INV_METRIC)
    assert not hasattr(proposal, "NUTSLeapfrog") and not hasattr(proposal, "_leapfrog")


def test_integrator_is_reversible_with_mixed_signs():
    rng = np.random.default_rng(0)
    target = Gaussian()
    integrator = LeapfrogIntegrator(target, INV_METRIC)
    x = rng.normal(size=(4, 3))
    r = rng.normal(size=(4, 3))
    g = target.logpdfgrad(x)
    step = np.array([0.1, -0.2, 0.3, -0.4])

    x1, r1, g1, lp1 = integrator.step(x, r, g, step)
    x2, r2, _, _ = integrator.step(x1, r1, g1, -step)

    np.testing.assert_allclose(x2, x, atol=1e-12)
    np.testing.assert_allclose(r2, r, atol=1e-12)
    np.testing.assert_allclose(lp1, target.logpdf(x1), rtol=1e-12)


def test_integrator_log_pdf_mask():
    rng = np.random.default_rng(0)
    target = Gaussian()
    integrator = LeapfrogIntegrator(target)
    x = rng.normal(size=(5, 3))
    g = target.logpdfgrad(x)
    mask = np.array([True, False, True, False, False])

    full = integrator.step(x, np.ones_like(x), g, 0.1)
    target.logpdf_rows = 0
    masked = integrator.step(x, np.ones_like(x), g, 0.1, log_pdf=mask)
    assert target.logpdf_rows == mask.sum()
    _, _, _, none = integrator.step(x, np.ones_like(x), g, 0.1, log_pdf=False)

    for full_part, masked_part in zip(full[:3], masked[:3], strict=True):
        np.testing.assert_allclose(masked_part, full_part, rtol=1e-12)
    np.testing.assert_allclose(masked[3][mask], full[3][mask], rtol=1e-12)
    assert np.all(np.isnan(masked[3][~mask]))
    assert none is None
    with pytest.raises(ValueError, match="mask"):
        integrator.step(x, np.ones_like(x), g, 0.1, log_pdf=np.array([True, False]))


# --- No re-evaluation at the start of a move ---------------------------------------------------


class RecordingGaussian(Gaussian):
    """Gaussian target that records every row it evaluates."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def logpdf(self, x, phi=1.0):
        self.rows.append(np.atleast_2d(x).copy())
        return super().logpdf(x, phi)

    def logpdfgrad(self, x, phi=1.0):
        self.rows.append(np.atleast_2d(x).copy())
        return super().logpdfgrad(x, phi)

    def evaluated_at(self, positions):
        """Whether any recorded row is exactly one of ``positions``."""
        rows = np.concatenate(self.rows) if self.rows else np.empty((0, self.dim))
        return bool(np.any(np.all(rows[:, None, :] == positions[None, :, :], axis=-1)))


@pytest.mark.parametrize(
    "make",
    [
        lambda t, rng: UnadjustedHMCProposal(t, 0.3, 4, rng=rng),
        lambda t, rng: HMCProposal(t, 0.3, 4, rng=rng),
        lambda t, rng: UnadjustedNUTSProposal(t, 0.3, rng=rng),
        lambda t, rng: NUTSProposal(t, 0.3, rng=rng),
        lambda t, rng: UnadjustedRWProposal(t, 0.3, rng=rng),
        lambda t, rng: RWProposal(t, 0.3, rng=rng),
    ],
    ids=["unadjusted-hmc", "hmc", "unadjusted-nuts", "nuts", "unadjusted-rw", "rw"],
)
def test_moves_use_the_stored_values_at_the_start(make):
    """The state holds log pi and its gradient at the particles, so a move (and its
    accept/reject step) evaluates the target only at new points, never at the start."""
    rng = np.random.default_rng(0)
    target = RecordingGaussian()
    state = make_state(target, 50, rng)
    start = state.positions.copy()
    target.rows.clear()

    moved = make(target, rng).propose(state)

    assert target.rows  # the move evaluated the target somewhere
    assert not target.evaluated_at(start)
    np.testing.assert_allclose(moved.log_pdfs, Gaussian().logpdf(moved.positions), rtol=1e-12)


@pytest.mark.parametrize(
    "make",
    [
        lambda t: UnadjustedHMCProposal(t, 0.3, 4),
        lambda t: UnadjustedNUTSProposal(t, 0.3),
    ],
    ids=["hmc", "nuts"],
)
def test_gradient_proposals_need_a_state_with_gradients(make):
    target = Gaussian()
    state = SMCState(target, 4, gradients=False)
    state.positions = np.zeros((4, 3))
    state.log_pdfs = target.logpdf(state.positions)
    with pytest.raises(ValueError, match="gradients=False"):
        make(target).propose(state)


# --- Diagonal Gaussian momenta and RW steps ----------------------------------------------------


def test_diagonal_gaussian_matches_scipy_and_has_the_right_moments():
    variance = np.array([0.1, 1.0, 4.0, 25.0])
    dist = DiagonalGaussian(variance)
    draws = dist.rvs(200_000, random_state=np.random.default_rng(0))
    assert draws.shape == (200_000, 4)
    np.testing.assert_allclose(draws.mean(axis=0) / np.sqrt(variance), 0, atol=0.015)
    np.testing.assert_allclose(draws.var(axis=0) / variance, 1, atol=0.015)

    reference = multivariate_normal(np.zeros(4), np.diag(variance))
    x = np.random.default_rng(1).normal(size=(10, 4)) * 3
    np.testing.assert_allclose(dist.logpdf(x), reference.logpdf(x), rtol=1e-12)
    assert np.ndim(dist.logpdf(x[0])) == 0
    np.testing.assert_allclose(dist.logpdf(x[0]), reference.logpdf(x[0]), rtol=1e-12)
    assert dist.rvs(1, random_state=np.random.default_rng(2)).shape == (1, 4)


def test_momentum_distribution_uses_the_metric_exactly():
    dist = gaussian_momentum(INV_METRIC)
    np.testing.assert_array_equal(dist.precision, INV_METRIC)
    np.testing.assert_allclose(dist.variance, 1 / INV_METRIC)


@pytest.mark.parametrize(
    "make",
    [
        lambda t, rng: UnadjustedHMCProposal(t, 0.3, 4, inv_metric=INV_METRIC, rng=rng),
        lambda t, rng: HMCProposal(t, 0.3, 4, inv_metric=INV_METRIC, rng=rng),
        lambda t, rng: UnadjustedNUTSProposal(t, 0.3, inv_metric=INV_METRIC, rng=rng),
        lambda t, rng: RWProposal(t, 0.3, rng=rng),
    ],
    ids=["unadjusted-hmc", "hmc", "nuts", "rw"],
)
def test_moves_and_densities_do_no_matrix_factorisation(make, monkeypatch):
    """Drawing momenta or RW steps, and their densities, is elementwise: no SVD."""
    rng = np.random.default_rng(0)
    target = Gaussian()
    proposal = make(target, rng)
    state = make_state(target, 20, rng)

    def no_svd(*args, **kwargs):
        raise AssertionError("SVD called")

    monkeypatch.setattr(np.linalg, "svd", no_svd)
    state = proposal.propose(state)
    proposal.logpdf(state)
