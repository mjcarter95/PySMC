import numpy as np
import pytest

from pysmc.recycling.cess import CESSRecycling
from pysmc.recycling.ess import ESSRecycling


class _State:
    """Minimal stand-in for SMCState holding only what the recycling schemes read."""

    def __init__(self, normalised_weights, normalised_weights_old):
        self.normalised_weights = normalised_weights
        self.normalised_weights_old = normalised_weights_old
        self.num_particles = len(normalised_weights)
        self.recycling_constant = None


def _update(weights_old, incremental):
    weights = weights_old * incremental
    return weights / weights.sum()


def _cess_reference(weights_old, incremental):
    """CESS from Zhou, Johansen & Aston (2016), written in terms of the incremental weights."""
    n = len(weights_old)
    return n * np.sum(weights_old * incremental) ** 2 / np.sum(weights_old * incremental**2)


def test_cess_matches_definition():
    rng = np.random.default_rng(0)
    n = 64
    weights_old = rng.dirichlet(np.ones(n))
    incremental = rng.lognormal(sigma=1.0, size=n)

    state = _State(_update(weights_old, incremental), weights_old)
    cess = CESSRecycling().calculate_constant(state).recycling_constant

    assert cess == pytest.approx(_cess_reference(weights_old, incremental), rel=1e-12)
    assert 1.0 <= cess <= n


def test_cess_is_scale_invariant_in_incremental_weights():
    rng = np.random.default_rng(1)
    n = 32
    weights_old = rng.dirichlet(np.ones(n))
    incremental = rng.lognormal(size=n)

    a = CESSRecycling().calculate_constant(_State(_update(weights_old, incremental), weights_old))
    b = CESSRecycling().calculate_constant(
        _State(_update(weights_old, 1e6 * incremental), weights_old)
    )
    assert a.recycling_constant == pytest.approx(b.recycling_constant, rel=1e-12)


def test_cess_equals_ess_after_resampling():
    rng = np.random.default_rng(2)
    n = 50
    weights_old = np.full(n, 1 / n)
    weights = _update(weights_old, rng.lognormal(size=n))

    cess = CESSRecycling().calculate_constant(_State(weights, weights_old)).recycling_constant
    ess = ESSRecycling().calculate_constant(_State(weights, weights_old)).recycling_constant
    assert cess == pytest.approx(ess, rel=1e-12)


def test_cess_ignores_particles_with_zero_previous_weight():
    rng = np.random.default_rng(3)
    n = 20
    weights_old = rng.dirichlet(np.ones(n))
    weights_old[:5] = 0.0
    weights_old /= weights_old.sum()
    incremental = rng.lognormal(size=n)

    state = _State(_update(weights_old, incremental), weights_old)
    cess = CESSRecycling().calculate_constant(state).recycling_constant
    assert np.isfinite(cess)
    assert cess == pytest.approx(_cess_reference(weights_old, incremental), rel=1e-12)


def test_cess_is_n_when_incremental_weights_are_constant():
    rng = np.random.default_rng(4)
    n = 40
    weights_old = rng.dirichlet(np.ones(n))
    state = _State(weights_old.copy(), weights_old)
    assert CESSRecycling().calculate_constant(state).recycling_constant == pytest.approx(n)
