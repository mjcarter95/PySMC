import sys
sys.path.append('/home/cameron/Dropbox/University/PostDoc/Maskell/development/PySMC/examples')
from numpyro_bind import NumPyroModel
from pyro_bind import PyroModel

import matplotlib.pyplot as plt

import jax.numpy as jnp
import numpy as np
import sympy as sp
import numpyro
import torch
import pyro
import pyro.distributions as dist

import pandas as pd

# Define the normal curve function as a Python function
def np_normal_curve(x, mu, sigma):
    return np.log(1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - mu) / sigma)**2))

def sm_normal_curve(mu=0, sigma=1):
    x = sp.symbols('x')

    normal_curve = 1 / (sigma * sp.sqrt(2 * sp.pi)) * sp.exp(-0.5 * ((x - mu) / sigma)**2)

    return normal_curve

# Define a function to return the probabilities and gradients for a range of
# inputs and a given numpy function
def test_np_fn(np_fn, kwargs={}, input_data=None):
    # Calculate the gradient (numerical derivative) at the specific point using finite differences
    epsilon = 1e-6  # Small step size for finite differences
    log_probs = np_fn(input_data, **kwargs)
    gradients_at_inputs = np.array([(np_fn(point + epsilon, **kwargs) - np_fn(point - epsilon, **kwargs)) / (2 * epsilon) for point in input_data])
    
    return log_probs, gradients_at_inputs

def test_sm_fn(fn, kwargs={}, input_data=None):
    # Differentiate the normal curve function symbolically
    x = sp.symbols('x')

    fn = sp.log(1 / (sigma * sp.sqrt(2 * sp.pi)) * sp.exp(-0.5 * ((x - mu) / sigma)**2))
    # curve = fn(**kwargs)
    derivative = sp.diff(fn, x)

    # Calculate the gradient (derivative) at a specific point
    # point = 1.5
    sm_gradients_at_point = [derivative.subs(x, point).evalf() for point in data]
    sm_logprobs_at_point = [fn.subs(x, point).evalf() for point in data]
    
    return sm_gradients_at_point, sm_logprobs_at_point


def numpyro_normal_model(data=None, mu=0, sigma=1):
    mu = numpyro.param("mu", mu)
    scale = numpyro.param("sigma", sigma, constraint=numpyro.distributions.constraints.positive)
    
    sample = numpyro.sample("a", numpyro.distributions.Normal(mu, scale), obs=data)
        
    return sample

data = jnp.linspace(-2, 2, 20)

def simple_model(data=None):
    mu = pyro.param("mu", torch.tensor(0.))
    scale = pyro.param("scale", torch.tensor(1), constraint=dist.constraints.positive)

    a = pyro.sample("a", dist.Normal(mu, scale), obs=data)
    
    return a

data_t = torch.tensor([np.linspace(-2, 2, 20)])
p_model = PyroModel(simple_model, model_args=(data_t,))

p_log_pdf = p_model.logpdf(data_t)
p_log_pdf_grad = p_model.logpdfgrad(data_t)

# def test_npyro_fn(fn, kwargs={}, data=None):
# for data in datas:
np_normal_model = NumPyroModel(numpyro_normal_model, (data,))

print("Input data for normal distribution with mean 0 and s.d. of 1")
print(data)
np_logpdf = np_normal_model.logpdf(data)
print("Pyro evaluations of log pdf")
print(np_logpdf)

np_logpdf_grad = np_normal_model.logpdfgrad(data)
print("Pyro evaluations of gradient of log pdf")
print(np_logpdf_grad)

kwargs = {
    "mu": 0,
    "sigma": 1
}

np_probsat_pint, fd_gradients_at_point = test_np_fn(np_normal_curve, kwargs, data)

print("Computed with finite differences gradients are:")
print("{}".format(fd_gradients_at_point))

# Define the normal curve function
mu = 0
sigma = 1

sm_gradients_at_point, sm_logprobs_at_point = test_sm_fn(sm_normal_curve, kwargs, data)

print("Computed symbolically gradients are:")
print("{}".format(sm_gradients_at_point))

df = pd.DataFrame([data, np_logpdf, p_log_pdf[0].detach().numpy().flatten(), np_probsat_pint, np_logpdf_grad[0], p_log_pdf_grad[0].detach().numpy().flatten(), fd_gradients_at_point, sm_gradients_at_point]).T
df.columns = ["X", "NumPyro PDF", "Pyro PDF", "True PDF", "NumPyro Gradient", "Pyro Gradient", "Analytic Gradient", "True Gradient"]
print(df)
df.to_csv("output.csv")


xs = np.linspace(-2, 2, 100)
ys = [np_normal_curve(x, mu, sigma ) for x in xs]

plt.plot(data, np_logpdf, label="NumPyro Distribution", linestyle="-")
plt.plot(data, p_log_pdf.detach().numpy().reshape(-1, 1), label="Pyro Distribution", linestyle="-")
plt.plot(xs, ys, label="True Distribution", linestyle="-")

plt.plot(data, fd_gradients_at_point, label="Analytical Gradient", linestyle="--")
plt.plot(data, np_logpdf_grad[0], label="NumPyro Gradient", linestyle="-.")
plt.plot(data, sm_gradients_at_point, label="Symbolic Gradient", linestyle="--")
plt.plot(data, p_log_pdf_grad[0].detach().numpy(), label="Pyro Gradient", linestyle="--")

plt.legend()
plt.title("NormalDistribution")
plt.savefig("img/gaussian")
plt.show()
