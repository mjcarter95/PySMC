import sys
sys.path.append('/home/cameron/Dropbox/University/PostDoc/Maskell/development/PySMC/examples')
from numpyro_bind import NumPyroModel

import matplotlib.pyplot as plt

import jax.numpy as jnp
import numpy as np
import sympy as sp
import numpyro
import numpyro.distributions as dist

import pandas as pd

from scipy.stats import norm, multivariate_normal

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering

def neals_funnel_model(dim=10):
    y = numpyro.sample("y", dist.Normal(0, 3))
    numpyro.sample("x", dist.Normal(jnp.zeros(dim - 1), jnp.exp(y / 2)))

np_normal_model = NumPyroModel(neals_funnel_model)

print("Testing SMC sampler on Neals Funnel")

N = 2 ** 3
K = 10
num_steps = 4
step_size = 0.1 
comm = None

target = np_normal_model
sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))

lkernel = ForwardLKernel(target=target)
recycling = ESSRecycling(K=K, target=target)
momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
integrator = LeapfrogIntegrator(target=target, step_size=step_size)
forward_kernel = RandomWalkProposal(target=target)

rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=None,
        recycling=recycling,
        verbose=True,
        comm = comm,
    )

rw_smcs.sample(resample="centralised")

print(f"\nFinished sampling in {rw_smcs.run_time} seconds")
print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
print("RW SD: \n", np.sqrt(rw_smcs.recycled_variance_estimate))

forward_kernel = HMCProposal(
        target=target,
        num_steps=num_steps,
        momentum_proposal=momentum_proposal,
        integrator=integrator,
    )

hmc_smcs = HMCSMCSampler(
    K=K,
    N=N,
    target=target,
    forward_kernel=forward_kernel,
    sample_proposal=sample_proposal,
    lkernel=lkernel,
    recycling=recycling,
    verbose=True,
    comm = comm,
)

hmc_smcs.sample(resample="centralised")

print(f"\nFinished sampling in {hmc_smcs.run_time} seconds")
print("HMC Mean: ", hmc_smcs.recycled_mean_estimate[-1])
print("HMC SD: ", np.sqrt(hmc_smcs.recycled_variance_estimate[-1]))

forward_kernel = NUTSProposal(
        target=target,
        momentum_proposal=momentum_proposal,
        integrator=integrator,
    )

nuts_smcs = HMCSMCSampler(
    K=K,
    N=N,
    target=target,
    forward_kernel=forward_kernel,
    sample_proposal=sample_proposal,
    lkernel=lkernel,
    recycling=recycling,
    verbose=True,
    comm = comm,
)

nuts_smcs.sample(resample="centralised")

print(f"\nFinished sampling in {nuts_smcs.run_time} seconds")
print("NUTS Mean: ", nuts_smcs.recycled_mean_estimate[-1])
print("NUTS SD: ", np.sqrt(nuts_smcs.recycled_variance_estimate[-1]))
