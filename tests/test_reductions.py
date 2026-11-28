"""The executor's reductions over the particles. tests/mpi_check.py compares them across
processes under mpirun."""

import numpy as np

from pysmc.executor.sequential import SequentialExecutor


def test_executor_reductions_match_numpy():
    rng = np.random.default_rng(3)
    executor = SequentialExecutor()
    X, w = rng.normal(size=(50, 4)), rng.uniform(size=50)
    w[::7] = 0.0
    mean, cov = executor.weighted_mean_covar(X, w)
    np.testing.assert_allclose(mean, np.average(X, axis=0, weights=w), rtol=1e-13)
    np.testing.assert_allclose(cov, np.cov(X, rowvar=False, aweights=w), rtol=1e-12)
    np.testing.assert_allclose(executor.weighted_sum(X, w), w @ X, rtol=1e-13)
    np.testing.assert_allclose(executor.total(X), X.sum(axis=0), rtol=1e-13)
    x = rng.normal(size=50) * 100
    keep = rng.uniform(size=50) < 0.5
    np.testing.assert_allclose(
        executor.logsumexp(x, where=keep), np.log(np.sum(np.exp(x[keep]))), rtol=1e-13
    )
    w = w / w.sum()
    np.testing.assert_allclose(executor.ess(w), 1 / np.sum(w**2), rtol=1e-13)


def test_logsumexp_with_nothing_to_add():
    executor = SequentialExecutor()
    assert executor.logsumexp(np.array([])) == -np.inf
    assert executor.logsumexp(np.array([1.0, 2.0]), where=np.array([False, False])) == -np.inf
    assert executor.logsumexp(np.array([-np.inf, -np.inf])) == -np.inf
    assert executor.logsumexp(np.array([np.inf, 0.0])) == np.inf
