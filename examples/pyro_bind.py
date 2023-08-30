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

import pyro 
import pyro.distributions as dist
from pyro.distributions.util import is_identically_one

import pyro.distributions.constraints as constraints
from pyro.poutine.handlers import trace, condition
from pyro.poutine.subsample_messenger import _Subsample

import torch
from torch.autograd.functional import jvp, jvp
# from jax import value_and_grad
# from jax.random import PRNGKey
# from jax.lax import broadcast_shapes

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

class PyroModel():
    def __init__(self, model, model_args=(), model_kwargs={}):
        self.model = model
        self.model_args = model_args
        self.model_kwargs = model_kwargs
        self.trace = trace(self.model).get_trace(*model_args, **model_kwargs)
        self.nodes = self.trace.nodes
        self.params = [self.trace.nodes[name]["value"].unconstrained() for name in self.trace.param_nodes]
        
        self.dim = len(self.params)
                
        # TODO following StanModel
        # if self.dim == 0:
        #     self.param_names = [k for k, v in self.params.items() if v["type"] != "plate"]
        #     self.constrained_dim = self.dim 
        
        # else:
        #     self.constrained_dim = len(self.param_names)
    
    def logpdf(self, data=None):
        """
        Adapted from https://github.com/pyro-ppl/numpyro/blob/master/numpyro/infer/util.py
        
        (EXPERIMENTAL INTERFACE) Computes log of joint density for the model given
        latent values ``params``.
        :param data: list of observations which will be associated with each 
        sample site through the model trace in turn
        :return: log of joint density and a corresponding model trace
        """
        original_trace = trace(self.model).get_trace(*self.model_args, **self.model_kwargs)
        
        data_dict = {}
        index = 0 # Could pop values off original list, but adds more side effects
        
        for node in original_trace.nodes:
            if original_trace.nodes[node]["type"] == "sample":
                data_dict[node] = data[index]
                index += 1 

        model = condition(self.model, data=data_dict)
        conditioned_trace = trace(model).get_trace(*self.model_args, **self.model_kwargs)
        
        log_probs = []
        
        for site in conditioned_trace.nodes:
            node = conditioned_trace.nodes[site]
            
            if node["type"] == "sample":
                value = node["value"]
                scale = node["scale"]

                guide_shape = value.shape
                
                if isinstance(node["fn"], _Subsample):
                    continue
                else:
                    model_shape = tuple(
                        node["fn"].shape()
                    )  # TensorShape from tfp needs casting to tuple
                try:
                    torch.broadcast_shapes(guide_shape, model_shape)
                except ValueError:
                    raise ValueError(
                        "Model and guide shapes disagree at site: '{}': {} vs {}".format(
                            node["name"], model_shape, guide_shape
                        )
                    )
                    
                log_prob = node["fn"].log_prob(value)

                if (scale is not None) and (not is_identically_one(scale)):
                    log_prob = scale * log_prob

                log_probs.append(log_prob)

        return torch.stack(log_probs)
    
        
    def logpdfgrad(self, data=None):
        original_trace = trace(self.model).get_trace(*self.model_args, **self.model_kwargs)
        
        data_dict = {}
        index = 0 # Could pop values off original list, but adds more side effects
        
        for node in original_trace.nodes:
            if original_trace.nodes[node]["type"] == "sample":
                data_dict[node] = data[index]
                index += 1 
                
        log_grads = []
        
        model = condition(self.model, data=data_dict)
        conditioned_trace = trace(model).get_trace(*self.model_args, **self.model_kwargs)
        
        for site in conditioned_trace.nodes:
            node = conditioned_trace.nodes[site]
            if node["type"] == "sample":
                value = node["value"]
                scale = node["scale"]
                fn = node["fn"]

                guide_shape = value.shape

                # TODO we are skipping all plate samples for now...
                if isinstance(fn, _Subsample):
                    continue
                else:
                    model_shape = tuple(
                        fn.shape()
                    )  # TensorShape from tfp needs casting to tuple
                try:
                    torch.broadcast_shapes(guide_shape, model_shape)
                except ValueError:
                    raise ValueError(
                        "Model and guide shapes disagree at site: '{}': {} vs {}".format(
                            node["name"], model_shape, guide_shape
                        )
                    )

                # When passed in as a vector gives the wrong gradients...
                grad = torch.tensor([jvp(fn.log_prob, v)[1] for v in value])

                log_grads.append(grad)

        return torch.stack(log_grads)

def main():
    def simple_model(data):
        mu = pyro.param("mu", torch.tensor(0.))
        scale = pyro.param("scale", torch.tensor(1), constraint=constraints.positive)

        a = pyro.sample("a", dist.Normal(mu, scale), obs=data)

        return a

    data = torch.tensor([np.linspace(-2, 2, 20)])
    p_model = PyroModel(simple_model, model_args=(data,))

    print(p_model.logpdf(data))
    print(p_model.logpdfgrad(data))

    print()

    # Reimplementing stan_pybindstan in pyro
    # Sampler configuration
    N = 2**8
    K = 50

    # Specify model - CHANGE THIS TO CHANGE STAN MODEL
    model_name = "normal_5d"

    # Here implementing the same in pyro

    def normal_5d(obs=None, mu=None, sigma=None):
        if mu is None:
            mu = torch.tensor([dist.Uniform(0, 1).sample() for _ in range(5)])
        
        mu_params = []
        
        for i in range(5):
            mu_param = pyro.param("mu_{}".format(i), mu[i])
            mu_params.append(mu_param)
            
        mu = torch.stack(mu_params)
        
        sigma = sigma if sigma is not None else torch.tensor([dist.Uniform(0, 1).sample() for _ in range(5)])
        sigma = torch.diag(sigma)

        # Cast mu and sigma to Pyro parameters
        # mu = torch.stack([pyro.param(f"mu_{i}", torch.tensor(m)) for i, m in enumerate(mu)])
        sigma = pyro.param("sigma", sigma, constraint=constraints.positive)

        n = 10 if obs is None else len(obs)

        with pyro.plate("data", size=n):
            s = pyro.sample("obs", dist.MultivariateNormal(mu, sigma), obs=obs)

        return s

    # Set random seed for reproducibility
    pyro.set_rng_seed(42)
    pyro.clear_param_store()
    
    normal_dist = normal_5d()
    print(normal_dist)
    pyro.clear_param_store()
    
    true_mean = torch.tensor([-4.,-2.,0.,2.,4.])
    true_var = torch.tensor([1.,1.,1.,1.,1.])
    
    normal_dist = normal_5d(obs=None, mu=true_mean, sigma=true_var)
    print(normal_dist)
    
    num_steps = 5
    step_size = 0.2
    stan_stepsize = 0.798683
    rw_cov = 1.0
    comm = None
    
    target = PyroModel(normal_5d)

    # Summary plot details
    num_plots = target.dim
    num_rows = (num_plots + 3) // 3  # Calculate the number of rows needed
    num_cols = min(num_plots, 3)  # Calculate the number of columns needed

    # Initialize samplers
    tempering = LinearTempering()
    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    lkernel = ForwardLKernel(target=target)
    # lkernel = GaussianApproxLKernel(N=N, target=target, comm=comm)
    recycling = CESSRecycling(K=K, target=target, comm=comm)
    momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
        )
    
    rw_smcs = RWSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel= None if isinstance(lkernel, ForwardLKernel) else lkernel,
            recycling=recycling,
            verbose=VERBOSE,
            comm=comm,
        )

    rw_smcs.sample()

    print()

if __name__ == "__main__":
    main()