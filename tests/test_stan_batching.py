"""StanModel evaluates the log density and its gradient with one Stan call per point."""

from pathlib import Path

import numpy as np
import pytest

bs = pytest.importorskip("bridgestan")

import pysmc  # noqa: E402
from pysmc.proposal.utils import logpdf_and_grad  # noqa: E402

MODELS = Path(__file__).resolve().parents[1] / "stan_models"
NAME = "normal_5d"


def stan_model():
    d = MODELS / NAME
    return pysmc.StanModel(NAME, str(d / f"{NAME}.stan"), str(d / f"{NAME}.json"))


@pytest.fixture(scope="module")
def model():
    return stan_model()


@pytest.fixture
def points(model):
    x = np.random.default_rng(0).normal(size=(50, model.dim))
    x[7] = np.nan  # Stan raises on NaN: -inf log density and gradient
    return x


@pytest.mark.parametrize("phi", [1.0, 0.4])
def test_logpdf_and_grad_matches_the_separate_calls(model, points, phi):
    log_pdfs, grads = model.logpdf_and_grad(points, phi=phi)
    np.testing.assert_array_equal(log_pdfs, model.logpdf(points, phi=phi))
    np.testing.assert_array_equal(grads, model.logpdfgrad(points, phi=phi))
    assert log_pdfs[7] == -np.inf and np.all(grads[7] == -np.inf)
    assert np.all(np.isfinite(np.delete(log_pdfs, 7)))


def test_one_point_gives_a_scalar_and_a_vector(model, points):
    log_pdf, grad = model.logpdf_and_grad(points[0])
    assert np.ndim(log_pdf) == 0 and grad.shape == (model.dim,)
    assert log_pdf == model.logpdf(points[0])
    np.testing.assert_array_equal(grad, model.logpdfgrad(points[0]))


def test_helper_uses_the_combined_call(model, points, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("separate call used")

    monkeypatch.setattr(model, "logpdf", fail)
    monkeypatch.setattr(model, "logpdfgrad", fail)
    log_pdfs, grads = logpdf_and_grad(model, points)
    assert log_pdfs.shape == (len(points),) and grads.shape == points.shape
