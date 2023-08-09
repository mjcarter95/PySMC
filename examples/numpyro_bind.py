import json
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
# from pybindstan.model import Model
from scipy.stats import multivariate_normal

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.bnc import BNCRecycling
from pysmc.recycling.cess import CESSRecycling
from pysmc.recycling.ess import ESSRecycling
from pysmc.recycling.nc import NCRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering
from pysmc.tempering.linear_tempering import LinearTempering
from pysmc.momentum_distribution import MomentumDistribution

import numpyro 
import numpyro.distributions as dist
from numpyro.distributions.util import is_identically_one

import numpyro.distributions.constraints as constraints
from numpyro.handlers import trace, seed, substitute

from jax import value_and_grad
from jax.random import PRNGKey
from jax.lax import broadcast_shapes

# import jax.numpy as jnp

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False
    comm = None

sns.set_style("whitegrid")

TEST_RW = False
TEST_HMC = True
TEST_NUTS = False
RAND_SEED = None
VERBOSE = False

class NumPyroModel():
    def __init__(self, model, model_args=(), model_kwargs={}):
        self.model = seed(model, PRNGKey(0))
        self.model_args = model_args
        self.model_kwargs = model_kwargs
        self.trace = trace(self.model).get_trace(*model_args, **model_kwargs)
        self.param_names = [self.trace.nodes[name["value"]].unconstrained() for name in self.trace.param_nodes]
        
        self.dim = len(self.param_names)
        
        # TODO following StanModel
        if len(self.param_names) == 0:
            self.param_names = [k for k, v in self.params.items() if v["type"] != "plate"]
            self.constrained_dim = self.dim 
        
        else:
            self.constrained_dim = len(self.param_names)
    
    def logpdf(self, data_samples=None):
        """
        Adapted from https://github.com/pyro-ppl/numpyro/blob/master/numpyro/infer/util.py
        
        (EXPERIMENTAL INTERFACE) Computes log of joint density for the model given
        latent values ``params``.
        :param dict params: dictionary of current parameter values keyed by site
        name.
        :return: log of joint density and a corresponding model trace
        """
        # TODO not currently using any data... Should this be value below? This
        # site can take on different names depending on the model...
        model = substitute(self.model, data_samples)
        
        log_joint = jnp.zeros(())
        
        for site in self.params.values():
            if site["type"] == "sample":
                value = site["value"]
                intermediates = site["intermediates"]
                scale = site["scale"]

                if intermediates:
                    log_prob = site["fn"].log_prob(value, intermediates)
                else:
                    guide_shape = jnp.shape(value)
                    model_shape = tuple(
                        site["fn"].shape()
                    )  # TensorShape from tfp needs casting to tuple
                    try:
                        broadcast_shapes(guide_shape, model_shape)
                    except ValueError:
                        raise ValueError(
                            "Model and guide shapes disagree at site: '{}': {} vs {}".format(
                                site["name"], model_shape, guide_shape
                            )
                        )
                        
                    log_prob = site["fn"].log_prob(value)

                if (scale is not None) and (not is_identically_one(scale)):
                    log_prob = scale * log_prob

                log_prob = jnp.sum(log_prob)
                log_joint = log_joint + log_prob
                
        return log_joint
    
        
    def logpdfgrad(self, data_dict=None):
        log_joint = []
        
        # TODO The model should be conditioned on the data here...
        
        for site in self.params.values():
            if site["type"] == "sample":
                value = site["value"]
                intermediates = site["intermediates"]
                scale = site["scale"]
                fn = site["fn"]
                pdfgrad = value_and_grad(fn.log_prob)
                
                if intermediates:
                    log_prob, grad = pdfgrad(value, intermediates)
                else:
                    guide_shape = jnp.shape(value)
                    model_shape = tuple(
                        fn.shape()
                    )  # TensorShape from tfp needs casting to tuple
                    try:
                        broadcast_shapes(guide_shape, model_shape)
                    except ValueError:
                        raise ValueError(
                            "Model and guide shapes disagree at site: '{}': {} vs {}".format(
                                site["name"], model_shape, guide_shape
                            )
                        )
                    log_prob, grad = pdfgrad(value)
                    
                if (scale is not None) and (not is_identically_one(scale)):
                    log_prob = scale * log_prob
                # log_prob = jnp.sum(log_prob)
                log_joint.append((log_joint, log_prob))
                
        return log_joint
        
        
def model(data=None):
    mu = numpyro.param("mu", 0)
    scale = numpyro.param("scale", 0.2, constraint=constraints.positive)
    return numpyro.sample("a", dist.Normal(mu, scale), obs=data)
    
import jax.numpy as jnp

data = jnp.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
np_model = NumPyroModel(model)

np_model.logpdf({"a": 0.3})
print(np_model.logpdfgrad(data))

from numpyro.handlers import infer_config

from numpyro.distributions import constraints

from numpyro.infer import Predictive, SVI, Trace_ELBO

def model(data):

    f = numpyro.sample("latent_fairness", dist.Beta(10, 10))

    with numpyro.plate("N", data.shape[0] if data is not None else 10):

        numpyro.sample("obs", dist.Bernoulli(f), obs=data)

def guide(data):

    alpha_q = numpyro.param("alpha_q", 15., constraint=constraints.positive)

    beta_q = numpyro.param("beta_q", lambda rng_key: random.exponential(rng_key),

                           constraint=constraints.positive)

    numpyro.sample("latent_fairness", dist.Beta(alpha_q, beta_q))

data = jnp.concatenate([jnp.ones(6), jnp.zeros(4)])

optimizer = numpyro.optim.Adam(step_size=0.0005)

svi = SVI(model, guide, optimizer, loss=Trace_ELBO())
from jax import random 


svi_result = svi.run(random.PRNGKey(0), 2000, data)

params = svi_result.params

x = infer_config(model)
print(infer_config(model))
        