import json
from pathlib import Path
from collections.abc import Iterable
from functools import partial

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

from numpyro.diagnostics import hpdi
from numpyro.infer import MCMC, NUTS, BarkerMH
import numpyro.distributions.constraints as constraints
from numpyro.handlers import trace, seed, substitute
from numpyro.infer.util import (_get_model_transforms, 
                                _guess_max_plate_nesting, 
                                _validate_model,
                                get_potential_fn,
                                transform_fn,
                                helpful_support_errors,
                                potential_energy,
                                initialize_model,
                                sum_rightmost,
                                ParamInfo)
from numpyro.distributions.transforms import biject_to
from numpyro.infer.initialization import init_to_uniform

from jax import value_and_grad, grad, jacfwd, vmap, random
from jax.random import PRNGKey
from jax.lax import broadcast_shapes
import jax.numpy as jnp
from jax.tree_util import tree_flatten, tree_map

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
    def __init__(self, 
                 model, 
                 model_args=(), 
                 model_kwargs={},
                 rng_key=None,
                 jit_model_args=False,
                 init_params=None,
                 init_strategy=init_to_uniform,
                 forward_mode_differentiation=False,
                 dynamic_args=True):

        self._model = model
        self._model_args = model_args
        self._model_kwargs = model_kwargs    
        self.rng_key = PRNGKey(0) if rng_key is None else rng_key
        self.jit_model_args = jit_model_args
        self._init_strategy = init_strategy
        self._forward_mode_differentiation = forward_mode_differentiation
        self.dynamic_args = dynamic_args
        seeded_model = seed(model, self.rng_key if jnp.ndim(self.rng_key) == 1 else self.rng_key[0])
        
        # Get the model properties
        (
            inv_transforms,
            replay_model,
            has_enumerate_support,
            model_trace,
        ) = _get_model_transforms(seeded_model, model_args, model_kwargs)
        
        (
            new_init_params,
            potential_fn,
            postprocess_fn,
            model_trace,
        ) = initialize_model(
            self.rng_key,
            self._model,
            dynamic_args=True,
            init_strategy=self._init_strategy,
            model_args=model_args,
            model_kwargs=model_kwargs,
            forward_mode_differentiation=self._forward_mode_differentiation,
        )
        
        if init_params is None:
            init_params = new_init_params
            
        # z is initial parameters of unobserved samples
        z = init_params[0] if isinstance(init_params, ParamInfo) else init_params
            
        self._potential_fn_gen = potential_fn
        self._postprocess_fn = postprocess_fn
        
        # Take all the continuous sampled distributions
        self.constrained_values = {
            k: v["value"]
            for k, v in model_trace.items()
            if v["type"] == "sample"
            and not v["is_observed"]
            and not v["fn"].support.is_discrete
        }

        # If we have discrete variables
        if has_enumerate_support:
            from numpyro.contrib.funsor import config_enumerate, enum

            if not isinstance(model, enum):
                max_plate_nesting = _guess_max_plate_nesting(model_trace)
                _validate_model(model_trace, plate_warning="error")
                self.model = enum(config_enumerate(model), -max_plate_nesting - 1)
        else:
            # Mostly check the plate broadcasting is correct for each sample
            _validate_model(model_trace, plate_warning="loose")
        
        self.potential_fn = potential_fn
        self.postprocess_fn = postprocess_fn

        self.prototype_params = transform_fn(inv_transforms, self.constrained_values, invert=True)

        # TODO Could probably be optimized in the transpiler
        for k, v in list(self.prototype_params.items()):
            if v.shape == ():
                self.prototype_params[k] = v.reshape(1)
                
        self.dim = sum([v.size for v in self.prototype_params.values()])

        print()

    def logpdf(self, data = [], phi=1):
        params = {}
        col_index = 0
        
        if len(data.shape) < 2:
            data = data.reshape(1, -1)
            
        for param in self.constrained_values:
            # Take the length of the initialised values
            n_cols = len(self.prototype_params[param]) if len(self.prototype_params[param].shape) > 1 else 1
            params[param] = data[:, col_index:col_index + n_cols]
            col_index += n_cols

        # Seed with rng key
        seeded_model = seed(self._model, self.rng_key if jnp.ndim(self.rng_key) == 1 else self.rng_key[0])
        
        # Create a vectorizable fn
        potential_fn = partial(
            potential_energy, seeded_model, self._model_args, self._model_kwargs
        )
        
        # Map the log_prob to the params TODO easy optimisations in this line
        pe = vmap(potential_fn)(params)

        return -pe

    def logpdfgrad(self, data=[], phi=1):
        params = {}
        col_index = 0
        if len(data.shape) < 2:
            data = data.reshape(1, -1)
            
        for param in self.constrained_values:
            # Take the length of the initialised values
            n_cols = len(self.prototype_params[param]) if len(self.prototype_params[param].shape) > 1 else 1
            params[param] = data[:, col_index:col_index + n_cols]
            col_index += n_cols
        
        # Seed with rng key
        seeded_model = seed(self._model, self.rng_key if jnp.ndim(self.rng_key) == 1 else self.rng_key[0])
        
        # NLL is negative of potential_energy, so will create a neg fn 
        nll = lambda *x: -potential_energy(*x)
        
        # Create a vectorizable fn
        potential_fn = partial(
            nll, seeded_model, self._model_args, self._model_kwargs
        )
        
        if self._forward_mode_differentiation:
            pe = potential_fn(params)
            z_grad = vmap(jacfwd(potential_fn))(params)
        else:
            pe, z_grad = vmap(value_and_grad(potential_fn))(params)
        
        gradient_matrix = []
        
        
        for param in self.constrained_values:
            gradient_matrix.append(z_grad[param])
            
        return jnp.hstack(gradient_matrix)
        
    
def numpyro_normal_model(data=None, mu=0, cov=1):
    mu = numpyro.param("mu", mu)
    scale = numpyro.param("cov", cov, constraint=numpyro.distributions.constraints.positive)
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
    sample = numpyro.sample("a", dist.MultivariateNormal(mu, cov))
    
    # Next add a second multivariate normal
    mewtwo = numpyro.param("mu_2", mu + 4)
    sample_2 = numpyro.sample("b", dist.MultivariateNormal(mewtwo, cov))
    
    ret = jnp.concatenate((sample.reshape(-1, 1), sample_2.reshape(-1, 1)), axis=1)
    
    return ret
    
def main():
    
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
    
    # Comment out below line if testing a unimodal multivariate model.
    data = np.concatenate((data, data + 4), axis=1)
    
    # print("Now with numpyro with adaptive step size")

    # data = jnp.linspace(1, 3, 10).reshape(1, -1)

    nuts_kernel = NUTS(numpyro_bimodal_multivariate_normal_model, adapt_step_size=True)
    mcmc = MCMC(nuts_kernel, num_samples=20, num_warmup=5)
    rng_key=PRNGKey(0)

    mcmc.run(rng_key=rng_key, 
             data=data, 
             mu=mu, 
             cov=cov)
    
    posterior_samples = mcmc.get_samples()

    print(posterior_samples)
    np_model = NumPyroModel(numpyro_bimodal_multivariate_normal_model, 
                            model_kwargs=dict(data=data, 
                                              mu=mu, 
                                              cov=cov))
    
    print(f"Input data for bimodal normal distribution with mean {mu} {mu + 4} and cov {cov}")
    print(data)
    
    np_logpdf = np_model.logpdf(data)
    print("NumPyro evaluations of log pdf")
    print(np_logpdf)

    np_logpdf_grad = np_model.logpdfgrad(data)
    print("NumPyro evaluations of gradient of log pdf")
    print(np_logpdf_grad)
    
    def multivariate_normal_curve(x, mean, cov, expanded=False):
        mv_normal = multivariate_normal(mean=mean, cov=cov)
        mv_normal2 = multivariate_normal(mean=mean + 4, cov=cov)

        if expanded:
            return mv_normal.logpdf(x[:3]), mv_normal2.logpdf(x[3:])
        else:
            return mv_normal.logpdf(x[:3]) + mv_normal2.logpdf(x[3:])
    
    np_probsat_point = np.array([multivariate_normal_curve(p, mu, cov) for p in data])
    
    # Calculate the gradient (numerical derivative) at the specific point using finite differences
    epsilon = 1e-6  # Small step size for finite differences
    fd_gradients_at_point = np.array([[(multivariate_normal_curve(point + np.array([0 if i != j else epsilon for j in range(len(mu) * 2) ]), mu, cov) - multivariate_normal_curve(point -  np.array([0 if i != j else epsilon for j in range(len(mu) * 2)]), mu, cov)) / (2 * epsilon) for i in range(len(mu) * 2)] for point in data])
    
    print("Computed with numpy, probs are:")
    print("{}".format(np_probsat_point))
    
    print("Computed with finite differences gradients are:")
    print("{}".format(fd_gradients_at_point))
    
    print(np.array([multivariate_normal_curve(p, mu, cov, expanded=True) for p in data]))
    
if __name__ == "__main__":
    main()
