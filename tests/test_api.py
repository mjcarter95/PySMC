import numpy as np
import pytest

import pysmc
from pysmc.executor.sequential import SequentialExecutor
from pysmc.target.base import TargetBase


class StandardNormal(TargetBase):
    def __init__(self, dim=2):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * x


class TaggedExecutor(SequentialExecutor):
    """A distinct executor instance, so tests can check it is passed through."""


@pytest.mark.parametrize("recycling_scheme", ["ess", "cess", "nc", "bnc"])
def test_smc_sampler_passes_executor_to_lkernel_and_recycling(recycling_scheme):
    executor = TaggedExecutor()
    sampler = pysmc.SMCSampler(
        StandardNormal(),
        lkernel="gaussian_approximation",
        recycling_scheme=recycling_scheme,
        executor=executor,
    )
    assert sampler.api.sampler.lkernel.executor is executor
    assert sampler.api.sampler.recycling.executor is executor


def test_adaptive_sampler_passes_executor_to_lkernel():
    executor = TaggedExecutor()
    sampler = pysmc.AdaptiveSMCSampler(
        StandardNormal(), lkernel="gaussian_approximation", executor=executor
    )
    assert sampler.adaption.lkernel.executor is executor
    assert sampler.recycling.executor is executor


@pytest.mark.parametrize("api", [pysmc.MCMCSampler, pysmc.SMCSampler, pysmc.TemperedSMCSampler])
def test_proposal_args_are_not_mutated(api):
    proposal_args = {"cov": 0.5}
    api(StandardNormal(), proposal="rw", proposal_args=proposal_args, seed=0)
    assert proposal_args == {"cov": 0.5}


def test_samplers_do_not_share_default_rng():
    a = pysmc.SMCSampler(StandardNormal())
    b = pysmc.SMCSampler(StandardNormal())
    assert a.api.sampler.rng is not b.api.sampler.rng


@pytest.mark.parametrize("proposal", ["rw", "hmc", "nuts"])
@pytest.mark.parametrize("api", [pysmc.MCMCSampler, pysmc.SMCSampler, pysmc.TemperedSMCSampler])
def test_sampler_runs_with_default_proposal_args(api, proposal):
    _, stats = api(StandardNormal(), proposal=proposal, seed=0).run(64, 5)
    assert stats.mean_estimate.shape[-1] == 2
    assert np.all(np.isfinite(stats.mean_estimate[-1]))


def test_adaptive_sampler_runs():
    _, stats = pysmc.AdaptiveSMCSampler(StandardNormal(), seed=0).run(64, 5)
    assert np.all(np.isfinite(stats.mean_estimate[-1]))


@pytest.mark.parametrize("api", [pysmc.MCMCSampler, pysmc.SMCSampler, pysmc.TemperedSMCSampler])
def test_progress_bar_is_shown_only_when_verbose(api, capsys):
    api(StandardNormal(), seed=0).run(16, 2, verbose=False)
    assert "Sampling" not in capsys.readouterr().err
    api(StandardNormal(), seed=0).run(16, 2, verbose=True)
    assert "Sampling" in capsys.readouterr().err
