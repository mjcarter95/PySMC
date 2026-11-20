"""Tempering a Stan model keeps its data in memory and never writes the data file (#104, item 7)."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

bs = pytest.importorskip("bridgestan")

import pysmc  # noqa: E402

MODELS = Path(__file__).resolve().parents[1] / "stan_models"


def stan_model(name):
    d = MODELS / name
    return pysmc.StanModel(name, str(d / f"{name}.stan"), str(d / f"{name}.json"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def normal_5d():
    return stan_model("normal_5d")


@pytest.fixture
def points(normal_5d):
    return np.random.default_rng(0).normal(size=(8, normal_5d.dim))


def test_tempered_run_leaves_the_data_file_untouched(normal_5d):
    # The run ends at phi = 1, which the data file already holds, so check the modification
    # time too: the old code rewrote the file at every temperature change.
    data_file = MODELS / "normal_5d" / "normal_5d.json"
    before, modified = digest(data_file), data_file.stat().st_mtime_ns
    sampler = pysmc.TemperedSMCSampler(normal_5d, tempering_scheme="adaptive", seed=0)
    _, stats = sampler.run(32, 4)
    assert len(set(stats.phi)) > 1  # it did temper
    assert digest(data_file) == before
    assert data_file.stat().st_mtime_ns == modified


def test_tempered_density_matches_a_model_built_from_a_data_file(normal_5d, points, tmp_path):
    # Independent of the in-memory path: write the data with phi = 0.3 to a copy and load it.
    data = json.loads((MODELS / "normal_5d" / "normal_5d.json").read_text())
    copy = tmp_path / "normal_5d.json"
    copy.write_text(json.dumps({**data, "phi": 0.3}))
    reference = bs.StanModel(normal_5d.model_lib, str(copy))

    expected = [reference.log_density(x) for x in points]
    np.testing.assert_array_equal(normal_5d.logpdf(points, phi=0.3), expected)
    expected_grad = [reference.log_density_gradient(x)[1] for x in points]
    np.testing.assert_array_equal(normal_5d.logpdfgrad(points, phi=0.3), expected_grad)


def test_tempered_density_is_log_prior_plus_phi_log_likelihood(normal_5d, points):
    lp0, lp1 = normal_5d.logpdf(points, phi=0.0), normal_5d.logpdf(points, phi=1.0)
    for phi in (0.25, 0.7):
        np.testing.assert_allclose(normal_5d.logpdf(points, phi=phi), (1 - phi) * lp0 + phi * lp1)


def test_switching_temperature_and_back_gives_the_same_values(normal_5d, points):
    at_one = normal_5d.logpdf(points, phi=1.0)
    normal_5d.logpdf(points, phi=0.1)
    np.testing.assert_array_equal(normal_5d.logpdf(points, phi=1.0), at_one)


def test_model_without_phi_in_its_data_cannot_be_tempered():
    coin_toss = stan_model("coin_toss")
    x = np.zeros(coin_toss.dim)
    assert np.isfinite(coin_toss.logpdf(x))  # phi = 1 is the untempered model
    with pytest.raises(ValueError, match="'coin_toss' has no 'phi' in its data"):
        coin_toss.logpdf(x, phi=0.5)


def test_model_reads_its_data_once(tmp_path):
    # The data file can change or disappear after construction without affecting the model.
    for suffix in (".stan", ".json"):
        shutil.copy(MODELS / "normal_5d" / f"normal_5d{suffix}", tmp_path)
    shutil.copy(MODELS / "normal_5d" / "normal_5d_model.so", tmp_path)
    model = pysmc.StanModel(
        "normal_5d", str(tmp_path / "normal_5d.stan"), str(tmp_path / "normal_5d.json")
    )
    x = np.zeros(model.dim)
    before = model.logpdf(x, phi=0.5)
    (tmp_path / "normal_5d.json").unlink()
    assert model.logpdf(x, phi=1.0) == model.logpdf(x, phi=1.0)
    assert model.logpdf(x, phi=0.5) == before


def temperable_models():
    names = []
    for data_file in sorted(MODELS.glob("*/*.json")):
        name = data_file.parent.name
        if data_file.stem == name and "phi" in json.loads(data_file.read_text()):
            names.append(name)
    return names


def near_the_posterior(model, name, num_points=16):
    """Points around the reference posterior mean (from the .params file), or around 0."""
    centre = np.zeros(model.dim)
    params = MODELS / name / f"{name}.params"
    if params.exists():
        mean, _ = pysmc.load_stan_ground_truth(str(params))
        centre = model.stan_model.param_unconstrain(mean[: model.stan_model.param_num()])
    return centre + 0.05 * np.random.default_rng(0).normal(size=(num_points, model.dim))


@pytest.mark.parametrize("name", temperable_models())
def test_every_tempered_stan_model_is_log_prior_plus_phi_log_likelihood(name):
    # Adaptive tempering assumes log pi_phi = log prior + phi * log likelihood, so the log density
    # must change with phi, and linearly. low_dim_gauss_mix(_collapse) put phi inside log_mix,
    # and sir had phi in its data but never used it.
    model = stan_model(name)
    x = near_the_posterior(model, name)
    lp0, lp1 = model.logpdf(x, phi=0.0), model.logpdf(x, phi=1.0)
    finite = np.isfinite(lp0) & np.isfinite(lp1)
    assert finite.sum() >= 8
    assert np.any(np.abs(lp1[finite] - lp0[finite]) > 1e-6), "phi doesn't change the density"
    for phi in (0.1, 0.4, 0.9):
        lp = model.logpdf(x[finite], phi=phi)
        expected = (1 - phi) * lp0[finite] + phi * lp1[finite]
        np.testing.assert_allclose(lp, expected, rtol=1e-9, atol=1e-8)
