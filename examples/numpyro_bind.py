import json
from pathlib import Path
from collections.abc import Iterable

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
import jax.numpy as jnp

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
        self.param_names = [name for name in self.trace]
        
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
        conditioned_trace = trace(model).get_trace(*self.model_args, **self.model_kwargs)
        
        log_probs = []
        
        for site in conditioned_trace.values():
            site_probs = []
            if site["type"] == "sample":
                value = site["value"]
                intermediates = site["intermediates"]
                scale = site["scale"]

                if not isinstance(value, Iterable):
                    value = [value]

                for sample in value:
                    if intermediates:
                        log_prob = site["fn"].log_prob(sample, intermediates)
                    else:
                        guide_shape = jnp.shape(sample)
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
                            
                        log_prob = site["fn"].log_prob(sample)

                    if (scale is not None) and (not is_identically_one(scale)):
                        log_prob = scale * log_prob

                    site_probs.append(log_prob)
                        
                log_probs.append(site_probs)
                
        log_probs = np.sum(np.array(log_probs), axis=0)
                
        return log_probs
    
        
    def logpdfgrad(self, data_samples=None):
        model = substitute(self.model, data_samples)
        conditioned_trace = trace(model).get_trace(*self.model_args, **self.model_kwargs)

        log_grads = []
        
        # TODO The model should be conditioned on the data here...
        
        for site in conditioned_trace.values():
            if site["type"] == "sample":
                site_grads =[]
                
                value = site["value"]
                intermediates = site["intermediates"]
                scale = site["scale"]
                fn = site["fn"]
                pdfgrad = value_and_grad(fn.log_prob)
                
                if not isinstance(value, Iterable):
                    value = [value]

                for sample in value:
                    if intermediates:
                        log_prob, grad = pdfgrad(sample, intermediates)
                    else:
                        guide_shape = jnp.shape(sample)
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
                        log_prob, grad = pdfgrad(sample)
                        
                    site_grads.append(grad)
                    
                log_grads.append(site_grads)
                
        return np.array(log_grads)
        
        
def model(data=None):
    mu = numpyro.param("mu", 0)
    scale = numpyro.param("scale", 0.2, constraint=constraints.positive)
    return numpyro.sample("a", dist.Normal(mu, scale), obs=data)
    
data = jnp.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=float)
np_model = NumPyroModel(model)

print(np_model.logpdf({"a": [0.3, 0.2]}))
print(np_model.logpdf({"a": data}))
print(np_model.logpdfgrad({"a": data}))
