"""The vectorised Gaussian L-kernel matches the per-particle loop it replaced (#109)."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc.executor.sequential import SequentialExecutor
from pysmc.lkernel import GaussianApproxLKernel
from pysmc.lkernel import gaussian_lkernel as module
from pysmc.lkernel.gaussian_lkernel import add_relative_ridge
from pysmc.state import SMCState


class Normal:
    def __init__(self, dim):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * np.sum(np.asarray(x) ** 2, axis=-1)


class TwoProcesses(SequentialExecutor):
    """Pretends to be one of two processes holding identical particles."""

    def __init__(self):
        super().__init__()
        self.num_procs = 2

    def sum(self, x):
        return 2 * x


def loop_reference(lkernel, smc_state, kind):
    """The per-particle evaluation the vectorised code replaced, verbatim apart from naming."""
    y = smc_state.positions_old if kind == "rw" else -smc_state.momenta
    X = np.hstack([y, smc_state.positions])
    finite, mu_X, cov_X = lkernel._fit(smc_state, X)
    d = smc_state.target.dim
    mu_y, mu_z = mu_X[:d], mu_X[d : 2 * d]
    cov_yy, cov_yz = cov_X[:d, :d], cov_X[:d, d : 2 * d]
    cov_zy, cov_zz = cov_X[d : 2 * d, :d], cov_X[d : 2 * d, d : 2 * d]
    cov = add_relative_ridge(cov_yy - cov_yz @ np.linalg.pinv(cov_zz) @ cov_zy, cov_yy)
    out = np.full(smc_state.num_particles_local, -np.inf)
    for i in np.flatnonzero(finite):
        mu = mu_y + cov_yz @ np.linalg.pinv(cov_zz) @ (smc_state.positions[i] - mu_z)
        out[i] = multivariate_normal.logpdf(y[i], mu, cov)
    return out


def moved_state(dim, num_particles, executor=None, seed=0, excluded=()):
    rng = np.random.default_rng(seed)
    state = SMCState(Normal(dim), num_particles * (executor.num_procs if executor else 1), executor)
    n = state.num_particles_local
    state.positions_old = rng.normal(size=(n, dim))
    state.positions = state.positions_old + 0.3 * rng.normal(size=(n, dim))
    state.momenta = rng.normal(size=(n, dim)) + 0.5 * state.positions
    state.log_pdfs = state.target.logpdf(state.positions)
    for i in excluded:
        state.momenta[i] = np.nan
        state.log_pdfs[i] = -np.inf
    return state


@pytest.mark.parametrize("kind", ["rw", "hmc"])
@pytest.mark.parametrize("dim", [1, 2, 5, 20])
@pytest.mark.parametrize("num_particles", [3, 64, 512])
def test_vectorised_matches_the_loop(kind, dim, num_particles):
    if num_particles <= 2 * dim:
        pytest.skip("fewer particles than the joint dimension")
    lkernel = GaussianApproxLKernel()
    state = moved_state(dim, num_particles)
    vectorised = getattr(lkernel, f"calculate_{kind}")(state)
    np.testing.assert_allclose(vectorised, loop_reference(lkernel, state, kind), rtol=1e-10)


@pytest.mark.parametrize("kind", ["rw", "hmc"])
def test_vectorised_matches_the_loop_with_excluded_particles(kind):
    lkernel = GaussianApproxLKernel()
    state = moved_state(3, 64, excluded=[0, 7, 30])
    if kind == "rw":  # the RW kernel excludes on positions and log density
        state.positions_old[[0, 7, 30]] = np.nan
    vectorised = getattr(lkernel, f"calculate_{kind}")(state)
    reference = loop_reference(lkernel, state, kind)
    assert np.all(vectorised[[0, 7, 30]] == -np.inf)
    np.testing.assert_allclose(vectorised, reference, rtol=1e-10)


@pytest.mark.parametrize("kind", ["rw", "hmc"])
def test_vectorised_matches_the_loop_under_a_multi_process_executor(kind):
    executor = TwoProcesses()
    lkernel = GaussianApproxLKernel(executor=executor)
    state = moved_state(4, 64, executor=executor)
    vectorised = getattr(lkernel, f"calculate_{kind}")(state)
    np.testing.assert_allclose(vectorised, loop_reference(lkernel, state, kind), rtol=1e-10)


@pytest.mark.parametrize("kind", ["rw", "hmc"])
def test_shared_work_is_done_once_per_call(kind, monkeypatch):
    calls = {"pinv": 0, "logpdf": 0}
    pinv, logpdf = np.linalg.pinv, multivariate_normal.logpdf

    def counting_pinv(*args, **kwargs):
        calls["pinv"] += 1
        return pinv(*args, **kwargs)

    def counting_logpdf(*args, **kwargs):
        calls["logpdf"] += 1
        return logpdf(*args, **kwargs)

    monkeypatch.setattr(module.np.linalg, "pinv", counting_pinv)
    monkeypatch.setattr(module.multivariate_normal, "logpdf", counting_logpdf)
    getattr(GaussianApproxLKernel(), f"calculate_{kind}")(moved_state(5, 256))
    assert calls == {"pinv": 1, "logpdf": 1}
