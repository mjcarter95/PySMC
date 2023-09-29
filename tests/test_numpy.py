import sys
sys.path.append('/home/cameron/Dropbox/University/PostDoc/Maskell/development/PySMC/examples')
from numpyro_bind import NumPyroModel

import matplotlib.pyplot as plt

import jax.numpy as jnp
import numpy as np
import sympy as sp
import numpyro
import numpyro.distributions as dist

import unittest

import pandas as pd
from scipy.stats import multivariate_normal


from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering

# Define a function to return the probabilities and gradients for a range of
# inputs and a given numpy function
def test_np_fn(np_fn, kwargs={}, input_data=None):
    # Calculate the gradient (numerical derivative) at the specific point using finite differences
    epsilon = 1e-6  # Small step size for finite differences
    log_probs = np_fn(input_data, **kwargs)
    gradients_at_inputs = np.array([(np_fn(point + epsilon, **kwargs) - np_fn(point - epsilon, **kwargs)) / (2 * epsilon) for point in input_data])
    
    return log_probs, gradients_at_inputs

# A 1D gaussian normal model for testing log_probs and gradients
def numpyro_1d_model(data=None, mu=0, sigma=1):
    mu = numpyro.param("mu", mu)
    scale = numpyro.param("sigma", sigma, constraint=numpyro.distributions.constraints.positive)
    
    sample = numpyro.sample("a", numpyro.distributions.Normal(mu, scale), obs=data)
        
    return sample

# 1D normal in numpy
def np_normal_curve(x, mu, sigma):
    return np.log(1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - mu) / sigma)**2))
                
# A multivariate normal model
def numpyro_multivariate_normal_model(mu=None, cov=None):
    dim = len(mu)
    mu = numpyro.param("mu", mu)
    chol = numpyro.param("chol", np.linalg.cholesky(cov), constraint=numpyro.distributions.constraints.lower_cholesky)
    sample = numpyro.sample("a", dist.MultivariateNormal(mu, cov))
 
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

def numpyro_neals_funnel_model(dim=5, y_mu=1, y_spread=1, x_offset=0):
    y = numpyro.sample("y", dist.Normal(y_mu, y_spread))
    numpyro.sample("x", dist.Normal(jnp.zeros(dim - 1) - x_offset, jnp.exp(y / 2)))
    
class TestNumpyro(unittest.TestCase):
    def test_NumPyroBind_1DNorm_log_probs(self):
        data = jnp.linspace(-2, 2, 20).reshape(-1, 1)

        kwargs = {
            "mu": 0,
            "sigma": 1
        }
        
        np_normal_model = NumPyroModel(numpyro_1d_model, 
                                       dim=1,
                                       sample_dims=[1],
                                       model_kwargs=kwargs)

        np_logpdf = np_normal_model.logpdf(data)
        
        an_probsat_point, fd_gradients_at_point = test_np_fn(np_normal_curve, kwargs, data)
        
        np.testing.assert_allclose(np_logpdf, an_probsat_point.flatten())
        
    def test_NumPyroBind_1DNorm_log_gradients(self):
        data = jnp.linspace(-2, 2, 20).reshape(-1, 1)

        kwargs = {
            "mu": 0,
            "sigma": 1
        }
        
        np_normal_model = NumPyroModel(numpyro_1d_model, 
                                       dim=1,
                                       sample_dims=[1],
                                       model_kwargs=kwargs)

        np_logpdf_grad = np_normal_model.logpdfgrad(data)
        
        an_probsat_point, fd_gradients_at_point = test_np_fn(np_normal_curve, kwargs, data)
        
        # finite differences give imprecise gradients...
        np.testing.assert_allclose(np_logpdf_grad, fd_gradients_at_point, rtol=0.3, atol=0.2)
    
    def test_NumpyroBind_3DMultivariate_log_probs(self):
        mu = np.array([-4, 2, 0.01])
        cov = np.eye(len(mu))
        N = 10
        
        data = np.array([np.linspace(-0.5 * mu[k], 1.5*mu[k], N) for k in range(len(mu))]).T
        dim = 3
        sample_dims = [3]
        
        np_model = NumPyroModel(numpyro_multivariate_normal_model, 
                                dim=dim,
                                sample_dims=sample_dims,
                                model_args=(mu, cov))
        
        np_logpdf = np_model.logpdf(data)
        
        scipy_logpdf = multivariate_normal(mean=mu, cov=cov).logpdf(data)
        
        np.testing.assert_allclose(np_logpdf, scipy_logpdf, atol=1e-6, rtol=1e-5)

    def test_NumpyroBind_3DMultivariate_log_grads(self):
        mu = np.array([-4, 2, 0.01])
        cov = np.eye(len(mu))
        N = 10
        
        data = np.array([np.linspace(-0.5 * mu[k], 1.5*mu[k], N) for k in range(len(mu))]).T
        dim = 3
        sample_dims = [3]
        
        np_model = NumPyroModel(numpyro_multivariate_normal_model, 
                                dim=dim,
                                sample_dims=sample_dims,
                                model_args=(mu, cov))
        
        np_logpdf_grad = np_model.logpdfgrad(data)
        
        epsilon = 1e-6
        # could be a function...
        scipy_logpdf = np.array([[(multivariate_normal(mu, cov).logpdf(point + np.array([0 if i != j else epsilon for j in range(len(mu))])) \
                                 - multivariate_normal(mu, cov).logpdf(point -  np.array([0 if i != j else epsilon for j in range(len(mu))]))) \
                                / (2 * epsilon) for i in range(len(mu))] for point in data])
        
        np.testing.assert_allclose(np_logpdf_grad, scipy_logpdf, atol=1e-6, rtol=1e-5)

    def test_NumpyroBind_6D_BiModal_Multivariate_log_probs(self):
        mu = np.array([-4, 2, 0.01])
        cov = np.eye(len(mu))

        def bimodal_multivariate_normal(x, mean, cov):
            mv_normal = multivariate_normal(mean=mean, cov=cov)
            mv_normal2 = multivariate_normal(mean=mean + 4, cov=cov)

            return mv_normal.logpdf(x[:int(len(x)/2)]) + mv_normal2.logpdf(x[int(len(x)/2):])
        
        N = 8
        
        data = np.array([np.linspace(-0.5 * mu[k], 1.5*mu[k], N) for k in range(len(mu))]).T
        data = np.concatenate((data, data + 4), axis=1)

        dim = 6
        sample_dims = [3, 3]
        
        np_model = NumPyroModel(numpyro_bimodal_multivariate_normal_model, 
                            dim=dim,
                            sample_dims=sample_dims,
                            model_args=(data, mu, cov))
        
        np_logpdf = np_model.logpdf(data)
        
        scipy_logpdf = np.array([bimodal_multivariate_normal(p, mu, cov) for p in data])
        
        np.testing.assert_allclose(np_logpdf, scipy_logpdf, atol=1e-6, rtol=1e-5)
        
    def test_NumpyroBind_6D_BiModal_Multivariate_log_grads(self):
        mu = np.array([-4, 2, 0.01])
        cov = np.eye(len(mu))

        def bimodal_multivariate_normal(x, mean, cov):
            mv_normal = multivariate_normal(mean=mean, cov=cov)
            mv_normal2 = multivariate_normal(mean=mean + 4, cov=cov)

            return mv_normal.logpdf(x[:int(len(x)/2)]) + mv_normal2.logpdf(x[int(len(x)/2):])
        
        N = 8
        
        data = np.array([np.linspace(-0.5 * mu[k], 1.5*mu[k], N) for k in range(len(mu))]).T
        data = np.concatenate((data, data + 4), axis=1)

        dim = 6
        sample_dims = [3, 3]
        
        np_model = NumPyroModel(numpyro_bimodal_multivariate_normal_model, 
                            dim=dim,
                            sample_dims=sample_dims,
                            model_args=(data, mu, cov))
        
        np_logpdfgrad = np_model.logpdfgrad(data)
        
        epsilon = 1e-6
        fd_gradients_at_point = np.array([[(bimodal_multivariate_normal(point + np.array([0 if i != j else epsilon for j in range(len(mu) * 2) ]), mu, cov) - bimodal_multivariate_normal(point -  np.array([0 if i != j else epsilon for j in range(len(mu) * 2)]), mu, cov)) / (2 * epsilon) for i in range(len(mu) * 2)] for point in data])
        
        np.testing.assert_allclose(np_logpdfgrad, fd_gradients_at_point, atol=1e-6, rtol=1e-5)
        
    def test_NumpyroBind_5D_NormalRWSMC(self):
        mu = np.array([-4, 2, 0, 2, 4])
        cov = np.eye(len(mu))
        dim = 5
        sample_dims = [5]

        np_normal_model = NumPyroModel(numpyro_multivariate_normal_model,
                                    dim=dim,
                                    sample_dims=sample_dims,
                                    model_args=(mu, cov))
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
                verbose=False,
                comm = comm,
            )

        rw_smcs.sample()

        # print(f"\nFinished RW sampling in {rw_smcs.run_time} seconds")
        # print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
        # print("RW SD: \n", np.sqrt(rw_smcs.recycled_variance_estimate[-1]))
        
        print(rw_smcs.recycled_mean_estimate[-1])
        np.testing.assert_allclose(rw_smcs.recycled_mean_estimate[-1], mu, atol=0.5, rtol=0.5)
        np.testing.assert_allclose(np.sqrt(rw_smcs.recycled_variance_estimate[-1]), np.ones(len(mu)), atol=1, rtol=0.5)
        
    def test_NumpyroBind_5D_NormalNUTSSMC(self):
        mu = np.array([-4, 2, 0, 2, 4])
        cov = np.eye(len(mu))
        dim = 5
        sample_dims = [5]

        np_normal_model = NumPyroModel(numpyro_multivariate_normal_model,
                                    dim=dim,
                                    sample_dims=sample_dims,
                                    model_args=(mu, cov))
        N = 2 ** 3
        K = 3
        num_steps = 4
        step_size = 0.1 

        comm = None

        target = np_normal_model
        sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))

        lkernel = ForwardLKernel(target=target)
        recycling = ESSRecycling(K=K, target=target)
        momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
        integrator = LeapfrogIntegrator(target=target, step_size=step_size)
    
        forward_kernel = NUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
        )

        hmc_smcs = HMCSMCSampler(
                K=K,
                N=N,
                target=target,
                forward_kernel=forward_kernel,
                sample_proposal=sample_proposal,
                lkernel=None,
                recycling=recycling,
                verbose=False,
                comm = comm,
            )

        hmc_smcs.sample()

        # print(f"\nFinished RW sampling in {rw_smcs.run_time} seconds")
        # print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
        # print("RW SD: \n", np.sqrt(rw_smcs.recycled_variance_estimate[-1]))
        
        print(hmc_smcs.recycled_mean_estimate[-1])
        np.testing.assert_allclose(hmc_smcs.recycled_mean_estimate[-1], mu, atol=1.5, rtol=0.5)
        np.testing.assert_allclose(np.sqrt(hmc_smcs.recycled_variance_estimate[-1]), np.ones(len(mu)), atol=1, rtol=0.5)
        
    def test_NumpyroBind_NealsFunnel_RWSMC(self):
        dim = 5
        sample_dims = [1, 4]
        
        # Add extra offsets to confirm that it is learning 
        y_mu = 2
        y_spread = 0.1
        x_offset = -1

        np_normal_model = NumPyroModel(numpyro_neals_funnel_model,
                                    dim=dim,
                                    sample_dims=sample_dims,
                                    model_args=(dim, y_mu, y_spread, x_offset))
        N = 2 ** 3
        K = 20
        num_steps = 4
        step_size = 0.1 

        comm = None

        target = np_normal_model
        sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim)*3)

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
                verbose=False,
                comm = comm,
            )

        rw_smcs.sample()

        # print(f"\nFinished RW sampling in {rw_smcs.run_time} seconds")
        # print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
        # print("RW SD: \n", np.sqrt(rw_smcs.recycled_variance_estimate[-1]))
        
        means = np.array([y_mu] + [x_offset for x in range(dim -1)])
        # Check the means have converged
        np.testing.assert_allclose(rw_smcs.recycled_mean_estimate[-1], means, atol=0.5, rtol=0.5)
        # Check the y spread has converged (x is harder to ascertain)
        np.testing.assert_allclose(np.sqrt(rw_smcs.recycled_variance_estimate[-1][0]), y_spread, atol=1, rtol=0.5)
        
    
if __name__ == "__main__":
    unittest.main()


# np_logpdf_grad = np_normal_model.logpdfgrad(data)
# print("Pyro evaluations of gradient of log pdf")
# print(np_logpdf_grad)

# kwargs = {
#     "mu": 0,
#     "sigma": 1
# }

# np_probsat_pint, fd_gradients_at_point = test_np_fn(np_normal_curve, kwargs, data)

# print("Computed with finite differences gradients are:")
# print("{}".format(fd_gradients_at_point))

# # Define the normal curve function
# mu = 0
# sigma = 1

# sm_gradients_at_point, sm_logprobs_at_point = test_sm_fn(sm_normal_curve, kwargs, data)

# print("Computed symbolically gradients are:")
# print("{}".format(sm_gradients_at_point))

# df = pd.DataFrame([data, np_logpdf, p_log_pdf[0].detach().numpy().flatten(), np_probsat_pint, np_logpdf_grad[0], p_log_pdf_grad[0].detach().numpy().flatten(), fd_gradients_at_point, sm_gradients_at_point]).T
# df.columns = ["X", "NumPyro PDF", "Pyro PDF", "True PDF", "NumPyro Gradient", "Pyro Gradient", "Analytic Gradient", "True Gradient"]
# print(df)
# df.to_csv("output.csv")


# xs = np.linspace(-2, 2, 100)
# ys = [np_normal_curve(x, mu, sigma ) for x in xs]

# plt.plot(data, np_logpdf, label="NumPyro Distribution", linestyle="-")
# plt.plot(data, p_log_pdf.detach().numpy().reshape(-1, 1), label="Pyro Distribution", linestyle="-")
# plt.plot(xs, ys, label="True Distribution", linestyle="-")

# plt.plot(data, fd_gradients_at_point, label="Analytical Gradient", linestyle="--")
# plt.plot(data, np_logpdf_grad[0], label="NumPyro Gradient", linestyle="-.")
# plt.plot(data, sm_gradients_at_point, label="Symbolic Gradient", linestyle="--")
# plt.plot(data, p_log_pdf_grad[0].detach().numpy(), label="Pyro Gradient", linestyle="--")

# plt.legend()
# plt.title("NormalDistribution")
# plt.savefig("img/gaussian")
# plt.show()
