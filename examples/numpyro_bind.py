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

from jax import value_and_grad, grad, jacfwd, vmap
from jax.random import PRNGKey
from jax.lax import broadcast_shapes
import jax.numpy as jnp

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False
    comm = None
    
import pandas as pd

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
        self.sampled_nodes = []
        self.sampled_node_dims = []
        
        # Initialize max dimensionality to a low value and take from the obs
        # parameters
        max_dimensionality = 0

        # Loop through the parameters to find the total dimensionality
        for param_name, param_value in self.trace.items():
            if param_value["type"] == "sample":
                self.sampled_nodes.append(param_name)
                
                param_shape = param_value["value"].shape
                
                # TODO Is this an unnecessary if statement?
                if len(param_shape) > 0:
                    param_dimensionality = param_shape[-1]  # Get the last dimension size
                else:
                    param_dimensionality = 1 
                    
                max_dimensionality +=  param_dimensionality
                self.sampled_node_dims.append(param_dimensionality)
                
        # Should be at least 1
        self.dim = max_dimensionality if max_dimensionality != 0 else 1
        
        # TODO following StanModel, still need to work out constraints more
        # if len(self.param_names) == 0:
        #     self.param_names = [k for k, v in self.params.items() if v["type"] != "plate"]
        #     self.constrained_dim = self.dim 
        
        # else:
        #     self.constrained_dim = len(self.param_names)
    
    def logpdf(self, data_samples=None, phi=1):
        """
        Adapted from https://github.com/pyro-ppl/numpyro/blob/master/numpyro/infer/util.py
        
        data_samples should be a dict with each key corresponding to an observation
        of the model e.g. {"obs": [0,0,0,1,1]}
        """
        original_trace = trace(self.model).get_trace(*self.model_args, **self.model_kwargs)
        
        data_dict = {}
        index = 0 # Could pop values off original list, but adds more side effects
        
        if data_samples.ndim == 1:
            data_samples = data_samples.reshape(1, -1)
            
        sample_index = 0
        
        for i, node in enumerate(self.sampled_nodes):
            data_dict[node] = data_samples[:, sample_index: sample_index + self.sampled_node_dims[i]]
            sample_index += self.sampled_node_dims[i]

        # for node in original_trace:
        #     if original_trace[node]["type"] == "sample":
        #         data_dict[node] = data_samples[:, index]
                # index += 1 
        
        model = substitute(self.model, data_dict)
        conditioned_trace = trace(model).get_trace(*self.model_args, **self.model_kwargs)
        
        log_probs = np.zeros((len(data_samples), len(self.sampled_nodes)))
        
        for i, node in enumerate(self.sampled_nodes):
            site = conditioned_trace[node]
        
        # for site in conditioned_trace.values():
        #     site_probs = []

        #     if site["type"] == "sample":
            samples = site["value"]
            intermediates = site["intermediates"]
            scale = site["scale"]

            if not isinstance(samples, Iterable):
                samples = [samples]

            # for sample in samples:
            if intermediates:
                log_prob = site["fn"].log_prob(samples, intermediates)
            else:
                guide_shape = jnp.shape(samples)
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
                    
                log_prob = site["fn"].log_prob(samples)

            if (scale is not None) and (not is_identically_one(scale)):
                log_prob = scale * log_prob

            log_probs[:, i] = log_prob.T
                    
        log_probs = np.sum(log_probs, axis=1)

        return log_probs
    
        
    def logpdfgrad(self, data_samples=None, phi=1):
        """
        data_samples should be a dict with each key corresponding to an observation
        of the model e.g. {"obs": [0,0,0,1,1]}
        """
        original_trace = trace(self.model).get_trace(*self.model_args, **self.model_kwargs)
        
        data_dict = {}
        index = 0 # Could pop values off original list, but adds more side effects
        
        if data_samples.ndim == 1:
            data_samples = data_samples.reshape(1, -1)
        
        sample_index = 0
        
        for i, node in enumerate(self.sampled_nodes):
            data_dict[node] = data_samples[:, sample_index: sample_index + self.sampled_node_dims[i]]
            sample_index += self.sampled_node_dims[i]
                
        model = substitute(self.model, data_dict)
        conditioned_trace = trace(model).get_trace(*self.model_args, **self.model_kwargs)

        log_grads = np.zeros((len(data_samples), self.dim))
        grad_index = 0
        
        for i, node in enumerate(self.sampled_nodes):
            site = conditioned_trace[node]
            
            samples = site["value"]
            
            scale = site["scale"]
            fn = site["fn"]
            pdfgrad = jacfwd(fn.log_prob)

            # Can probably remove next two lines TODO
            if not isinstance(samples, Iterable):
                samples = np.array([samples])

            # Not sure what intermediates are rn 
            intermediates = site["intermediates"]
            if intermediates:
                gradient = np.array([pdfgrad(sample, intermediates)[1] for sample in samples])

            else:
                guide_shape = jnp.shape(samples)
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

                # TODO This is using way more memory than necessary
                gradient = pdfgrad(samples)[np.arange(samples.shape[0]), np.arange(samples.shape[0]), :]
                
                log_grads[:, grad_index: grad_index + self.sampled_node_dims[i]] = gradient
                
                grad_index += self.sampled_node_dims[i]

        return log_grads
        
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

def numpyro_bimodal_multivariate_normal_model(data=None, mu=None, cov=None):
    dim = len(mu)
    mu = numpyro.param("mu", mu)
    chol = numpyro.param("chol", np.linalg.cholesky(cov), constraint=numpyro.distributions.constraints.lower_cholesky)
    sample = numpyro.sample("a", dist.MultivariateNormal(mu, cov), obs=data[:, :dim])
    
    # Next add a second multivariate normal
    mewtwo = numpyro.param("mu_2", mu + 4)
    sample_2 = numpyro.sample("b", dist.MultivariateNormal(mewtwo, cov), obs=data[:, dim:] + 4)
    
    ret = jnp.concatenate((sample, sample_2), axis=1)
    
    return ret

def main():
    # data = jnp.linspace(-20, 20, 200)

    # # for data in datas:
    # np_model = NumPyroModel(numpyro_normal_model, (data, ))

    # print("Input data for normal distribution with mean 0 and s.d. of 1")
    # print(data)
    # np_logpdf = np_model.logpdf(data)
    # print("NumPyro evaluations of log pdf")
    # print(np_logpdf)

    # np_logpdf_grad = np_model.logpdfgrad(data)
    # print("NumPyro evaluations of gradient of log pdf")
    # print(np_logpdf_grad)

    # import numpy as np

    # # Define the normal curve function as a Python function
    # def normal_curve(x, mu, sigma):
    #     return np.log(1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - mu) / sigma)**2))

    # mu = 0
    sigma = 1

    # # Calculate the gradient (numerical derivative) at the specific point using finite differences
    # epsilon = 1e-6  # Small step size for finite differences
    # fd_gradients_at_point = np.array([(normal_curve(point + epsilon, mu, sigma) - normal_curve(point - epsilon, mu, sigma)) / (2 * epsilon) for point in data])
    # np_probsat_pint = np.array([normal_curve(p, mu, sigma) for p in data])
    # print("Computed with finite differences gradients are:")
    # print("{}".format(fd_gradients_at_point))

    # import sympy as sp

    # # Define the symbols and variables
    # x = sp.symbols('x')

    # # Define the normal curve function
    # normal_curve = sp.log(1 / (sigma * sp.sqrt(2 * sp.pi)) * sp.exp(-0.5 * ((x - mu) / sigma)**2))

    # # Differentiate the normal curve function symbolically
    # derivative = sp.diff(normal_curve, x)

    # # Calculate the gradient (derivative) at a specific point
    # # point = 1.5
    # sm_gradients_at_point = [derivative.subs(x, point).evalf() for point in data]

    # print("Computed symbolically gradients are:")
    # print("{}".format(sm_gradients_at_point))

    # df = pd.DataFrame([data, np_logpdf[0], np_probsat_pint, np_logpdf_grad[0], fd_gradients_at_point, sm_gradients_at_point]).T
    # df.columns = ["X", "numpyro log pdf", "true log pdf", "numpyro gradient", "analytic gradient", "symbolic gradient"]
    # print(df)

    # import matplotlib.pyplot as plt

    # # Define the normal curve function as a Python function
    # def normal_curve(x, mu, sigma):
    #     return 1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - mu) / sigma)**2)

    # xs = np.linspace(-2, 2, 100)
    # ys = [normal_curve(x, mu, sigma ) for x in xs]

    # plt.plot(xs, ys, label="True Distribution")
    # plt.plot(data, np_logpdf[0], label="numpyro estimate")
    # plt.plot(data, fd_gradients_at_point, label="analytical gradient")
    # plt.plot(data, sm_gradients_at_point, label="symbolic gradient")
    # plt.plot(data, np_logpdf_grad[0], label="numpyro gradient")

    # plt.legend()
    # plt.title("NormalDistribution")
    # plt.savefig("img/gaussian")
    # plt.show()
    
    # Now another test with multivariate
    mu = np.array([-4, 2, 0.01])
    cov = np.eye(len(mu))
    N = 10
    
    data = np.array([np.linspace(-0.5 * mu[k], 1.5*mu[k], N) for k in range(len(mu))]).T
    
    data = np.concatenate((data, data), axis=1)
    
    from scipy.stats import multivariate_normal
    
    np_model = NumPyroModel(numpyro_bimodal_multivariate_normal_model, (data, mu, cov))
    
    print(f"Input data for bimodal normal distribution with mean {mu} {mu + 4} and cov {cov}")
    print(data)
    
    np_logpdf = np_model.logpdf(data)
    print("NumPyro evaluations of log pdf")
    print(np_logpdf)

    np_logpdf_grad = np_model.logpdfgrad(data)
    print("NumPyro evaluations of gradient of log pdf")
    print(np_logpdf_grad)
    
    def multivariate_normal_curve(x, mean, cov):
        mv_normal = multivariate_normal(mean=mean, cov=cov)
        mv_normal2 = multivariate_normal(mean=mean + 4, cov=cov)

        return mv_normal.logpdf(x[:3]) + mv_normal2.logpdf(x[3:])
    
    np_probsat_point = np.array([multivariate_normal_curve(p, mu, cov) for p in data])
    
    # Calculate the gradient (numerical derivative) at the specific point using finite differences
    epsilon = 1e-6  # Small step size for finite differences
    fd_gradients_at_point = np.array([[(multivariate_normal_curve(point + np.array([0 if i != j else epsilon for j in range(len(mu) * 2) ]), mu, cov) - multivariate_normal_curve(point -  np.array([0 if i != j else epsilon for j in range(len(mu) * 2)]), mu, cov)) / (2 * epsilon) for i in range(len(mu) * 2)] for point in data])
    
    print("Computed with numpy, probs are:")
    print("{}".format(np_probsat_point))
    
    print("Computed with finite differences gradients are:")
    print("{}".format(fd_gradients_at_point))
    
if __name__ == "__main__":
    main()
