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

def numpyro_normal_model(data=None, mu=0, sigma=1):
    mu = numpyro.param("mu", mu)
    scale = numpyro.param("sigma", sigma, constraint=numpyro.distributions.constraints.positive)
    sample = numpyro.sample("a", numpyro.distributions.Normal(mu, scale), obs=data)
    return sample

def numpyro_multivariate_normal_model(data=None, mu=None, cov=None):
    dim = len(mu)
    mu = numpyro.param("mu", mu)
    # We need to ensure that the covariance matrix is positive definite.
    # One way to do this is to parameterize the Cholesky factor of the covariance matrix.
    # This ensures that the covariance matrix remains positive definite.
    chol = numpyro.param("chol", np.linalg.cholesky(cov), constraint=numpyro.distributions.constraints.lower_cholesky)
    
    # Sample from a multivariate normal distribution using the Cholesky factorization of the covariance matrix.
    sample = numpyro.sample("a", dist.MultivariateNormal(mu, cov), obs=data)
    
    return sample

mu = np.array([-4, 2, 0, 2, 4])
cov = np.eye(len(mu))

np_normal_model = NumPyroModel(numpyro_multivariate_normal_model, (None, mu, cov))

print("Testing SMC sampler")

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
print("RW SD: \n", np.sqrt(rw_smcs.recycled_variance_estimate[-1]))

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
