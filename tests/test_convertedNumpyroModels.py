import os
import importlib

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering

import sys
sys.path.append('/home/cameron/Dropbox/University/PostDoc/Maskell/development/PySMC/examples')
sys.path.append('/home/cameron/Dropbox/University/PostDoc/Maskell/development/PySMC/')
from numpyro_bind_2 import NumPyroModel

from stanc3numpyro_models.PRMwCD_numpyro import model as PRMwCD_numpyro
from stanc3numpyro_models.arma_numpyro import model as arma_numpyro
from stanc3numpyro_models.garch_numpyro import model as garch_numpyro
from stanc3numpyro_models.irt_2pl_numpyro import model as irt_2pl_numpyro
from stanc3numpyro_models.low_dim_gauss_mix_numpyro import model as low_dim_gauss_mix_numpyro
from stanc3numpyro_models.student_t_numpyro import model as student_t_numpyro
from stanc3numpyro_models.coin_toss_numpyro import model as coin_toss_numpyro
from stanc3numpyro_models.gp_pois_regr_numpyro import model as gp_pois_regr_numpyro
from stanc3numpyro_models.low_dim_corr_gauss_numpyro import model as low_dim_corr_gauss_numpyro
from stanc3numpyro_models.normal_5d_numpyro import model as normal_5d_numpyro
from stanc3numpyro_models.arK_numpyro import model as arK_numpyro
from stanc3numpyro_models.eight_schools_numpyro import model as eight_schools_numpyro
from stanc3numpyro_models.gp_regr_numpyro import model as gp_regr_numpyro
from stanc3numpyro_models.low_dim_gauss_mix_collapse_numpyro import model as low_dim_gauss_mix_collapse_numpyro
from stanc3numpyro_models.sir_numpyro import model as sir_numpyro

from scipy.stats import norm, multivariate_normal
import numpy as np

import torch

from stanc3_numpyro_kwargs import *

import jax.numpy as np

PRMwCD_kwargs = {
    "M": 2, # dim of Beta distribution
    "q": 2, # exponent to take result to
    "N": 2,  # dim of mus for Poisson distribution
    "y": np.arange(0, 2, 10), # observed data for Poisson distribution
    "Clength": 5, # how many loops to run for temperature?
    "Xkernel": np.arange(0.01, 5, 5), # weighting for each temperature?
    "phi": 1 # final weighting
}

# Time series moving average
arma_kwargs ={
    "T": np.arange(0, 2, 10), # Timesteps 
    "y":  np.arange(0, 2, 10), # Observations
    "phi": 1 # Final weighting
}


garch_kwargs = {
    "T": np.arange(0, 2, 10), # Timesteps
    "y":  np.arange(0, 2, 10), # Observations
    "sigma1": 0.4, # Stds at each time step
    "phi": 1, # Final weighting
    
}

irt_2pl_kwargs = {
    "I": 2, # Shape of a (log normal) and b (normal) distributions
    "J": 2, # Shape of theta (normal) distribution
    "y": np.array([1, 2, 3, 1, 2, 3, 1, 2, 3]), # Observations for Bernoulli logits (categorical?)
    "phi": 1 # Final weighting
}

# Student_t (fast approximate of gaussian)
student_t_kwargs = {
    "K": 2, # dim of model
    "df": np.arange(0, 2, 10), # Observations?
    "mu": [0.2, 0.8], # Means of distributions
    "phi": 1 # Final weighting
}

# Coin toss
coin_toss_kwargs = {
    "y1": 4, # Number of heads
    "y2": 14 # Number of tails
}


# Uses numpyro 0.8 gp_exp_quad_cov_array_real_real, 
# which isn't referenced in 0.13.4 
gp_pois_regr_kwargs = {
    "N": 2, # dim of model
    "x": np.arange(0, 2, 10), # observations?
    "k": 0.3, # input for factor?
    "phi": 1 # Final weighting
}

# 5D Gaussian
normal_5d_kwargs = {
    "K": 5, # Dim of model
    "df": [1, 1, 1, 1, 1], # deviation of the model
    "mu":  np.arange(0, 1, 5), # means of the model
    "phi": 1, # Final weighting
}

# Auto regressive with k regressors?
arK_kwargs = {
    "K": 3, # Shape of Beta distribution
    "T": np.arange(0, 2, 10), # Timesteps?
    "y":  np.arange(0, 2, 10), # Observations for gaussians
    "phi": 1 # final weighting
}


eight_schools_kwargs = {
    "J": 1, 
    "y": 0.2, 
    "sigma": 1,
    "phi": 1 # Final weighting
}

# Uses numpyro 0.8.0 gp_exp_quad_cov_array_real_real method, not in 0.13
gp_regr_kwargs = {
    "N": 3, # shape o observations?
    "x": np.arange(0, 2, 10), # timestep observations?
    "y": np.arange(0, 2, 10), # observations?
    "phi": 1 # Final weighting
}

low_dim_gauss_mix_collapse_kwargs = {
    "N": 5 ,# Number of loops
    "y": np.arange(0, 2, 10), # Observations
    "phi": 1,  # Final weighting 
}

low_dim_gauss_mix_kwargs = {
    "N": 5 ,# Number of loops
    "y": np.arange(0, 2, 10), # Observations
    "phi": 1  # Final weighting 
}

low_dim_corr_gauss_kwargs = {
    "mu": [0.2, 0.8], # Mean of 2D gaussian
    "Sigma": [1, 1], # Std dev of 2D gaussian
    "phi": 1, # Final weighting
    "rho": "", # Unused required kwarg
    "sigma1": "", # Unused required kwarg
    "sigma2": "" # Unused required kwarg
}

sir_kwargs = {
    "N_t": 5, # Number of loops
    "t": np.arange(0, 2, 10), # timesteps?
    "y0": np.arange(0, 2, 10), # obsevations?
    "stoi_hat": np.ones(10) * 0.2, # Observation noise?
    "B_hat": 0.3, # Mean for lognormal
    "t0": np.arange(0, 2, 10), # timesteps?,
    "kappa": 0.5, # Unsure
    "x_r": np.arange(0, 2, 10), # Unsure
    "x_i": np.arange(0, 2, 10), # Unsure,
}

models = [PRMwCD_numpyro, 
          arma_numpyro, 
          garch_numpyro, 
          irt_2pl_numpyro,
          student_t_numpyro,
          coin_toss_numpyro,
          gp_pois_regr_numpyro,
          normal_5d_numpyro,
          arK_numpyro,
          eight_schools_numpyro,
          gp_regr_numpyro,
          low_dim_gauss_mix_numpyro,
          low_dim_corr_gauss_numpyro,
          low_dim_gauss_mix_collapse_numpyro,
          sir_numpyro]

# Stoed in stanc3_numpyro_kwargs
kwargs = [PRMwCD_kwargs, 
          arma_kwargs,
          garch_kwargs,
          irt_2pl_kwargs,
          student_t_kwargs,
          coin_toss_kwargs,
          gp_pois_regr_kwargs,
          normal_5d_kwargs,
          arK_kwargs,
          eight_schools_kwargs,
          gp_regr_kwargs,
          low_dim_gauss_mix_kwargs,
          low_dim_corr_gauss_kwargs,
          low_dim_gauss_mix_collapse_kwargs,
          sir_kwargs
          ]

names = ["PRMwCD", 
        "arma",
        "garch",
        "irt_2pl",
        "student_t",
        "coin_toss",
        "gp_pois_regr",
        "normal_5d",
        "arK",
        "eight_schools",
        "gp_regr",
        "low_dim_gauss_mix",
        "low_dim_corr_gauss",
        "low_dim_gauss_mix_collapse",
        "sir"]

# models = [PRMwCD_numpyro]
# kwargs = [PRMwCD_kwargs]
# Set the directory containing your Python files
directory_path = '/home/cameron/Dropbox/University/PostDoc/Maskell/development/PySMC/stanc3numpyro_models/'

# Define model params/data




# List all files in the directory
# file_names = os.listdir(directory_path)

# Filter for Python files (ending with .py)
# python_files = [file for file in file_names if file.endswith('.py')]

models = [garch_numpyro]
kwargs = [garch_kwargs]

for i, model in enumerate(models):
    N = 10
    K = 20
    step_size = 0.1
    comm = None

    target = NumPyroModel(model,
                    model_kwargs=kwargs[i]
                    )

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

    print(f"Model ground truth: {kwargs[i]}")
        
# Iterate through the Python files and import the 'model' function from each
for i , model in enumerate(models):
    # module_name = file_name[:-3]  # Remove the .py extension to get the module name
    
    # try:
        # module = importlib.import_module(module_name)
        # if hasattr(module, 'model') and callable(module.model):
        #     model_function = module.model
        #     # Call the 'model' function for testing
        #     result = model_function()
        #     print(f"Testing {module_name}: {result}")
        # else:
        #     print(f"{module_name} does not contain a 'model' function or it's not callable.")
    

    try:
        print(f"Testing {names[i]}")    
        N = 10
        K = 20
        step_size = 0.1
        comm = None
        
        target = NumPyroModel(model,
                        model_kwargs=kwargs[i]
                        )

        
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
        
        print(f"Model ground truth: {kwargs[i]}")
        
        # forward_kernel = NUTSProposal(
        #         target=target,
        #         momentum_proposal=momentum_proposal,
        #         integrator=integrator,
        #     )
        
        # hmc_smcs = HMCSMCSampler(
        #         K=K,
        #         N=N,
        #         target=target,
        #         forward_kernel=forward_kernel,
        #         sample_proposal=sample_proposal,
        #         lkernel=None,
        #         recycling=recycling,
        #         verbose=False,
        #         comm = comm,
        #     )

        # hmc_smcs.sample()

        # print(f"\nFinished HMC sampling in {hmc_smcs.run_time} seconds")
        # print("HMC Mean: ", hmc_smcs.recycled_mean_estimate[-1])
        # print("HMC SD: \n", np.sqrt(hmc_smcs.recycled_variance_estimate[-1]))
        
        # print(hmc_smcs.recycled_mean_estimate[-1])
        
    except Exception as e:
        print(e)
