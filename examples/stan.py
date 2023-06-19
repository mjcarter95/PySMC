import autograd.numpy as np
import json
from pathlib import Path
from pybindstan.model import Model

from scipy.stats import multivariate_normal
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.proposal.hmc import HMCProposal
from pysmc.integrator.leapfrog import LeapfrogIntegrator


class StanModel():
    def __init__(self, model_name, stan_code, data={}):
        self.stan_model = Model(model_name=model_name, program_code=stan_code, data=data)
        self.stan_model.compile()
        # D is the number of model parameters whereas constrained_D is the number of
        # model parameters plus transformed parameters and generated quantities.
        self.dim = self.stan_model.n_pars()
        self.param_names = self.stan_model.constrained_param_names()
        if self.param_names is None:
            self.param_names = self.stan_model.unconstrained_param_names()
            self.constrained_dim = self.dim
        else:
            self.constrained_dim = len(self.param_names)

    def logpdf(self, upar, phi=1.0, adjust_transform=True):
        if "phi" in self.stan_model.data.keys():
            self.stan_model.data["phi"] = phi
        N = upar.shape[0]
        p_logpdf_x_new = np.zeros(N)
        for i in range(N):
            p_logpdf_x_new[i] = self.stan_model.log_prob(upar[i], adjust_transform)
        return p_logpdf_x_new
    
    def logpdfgrad(self, upar, phi=1.0, adjust_transform=True):
        if "phi" in self.stan_model.data.keys():
            self.stan_model.data["phi"] = phi
        grad_x = self.stan_model.log_prob_grad(upar, adjust_transform)
        return np.array(grad_x)


def main():
    # Sampler configuration
    N = 200
    K = 100

    # Load Stan model
    model_name = "eight_schools"
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", model_name)
    with open(Path(model_dir, f"{model_name}.stan"), "r") as f:
        stan_code = f.read()

    # Check for data
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    if model_data_path.exists():
        with open(model_data_path, "r") as f:
            data = json.load(f)

    # Load model config
    model_config_path = Path.joinpath(model_dir, f"{model_name}_config.json")
    if model_config_path.exists():
        with open(model_config_path, "r") as f:
            model_config = json.load(f)
    else:
        model_config = None

    num_steps = 5
    step_size = 0.2
    if model_config is not None:
        num_steps = model_config["num_steps"]
        step_size = model_config["step_size"]

    # Load Stan model
    target = StanModel(model_name=model_name, stan_code=stan_code, data=data)

    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    lkernel = ForwardLKernel(dim=target.dim)
    recycling = ESSRecycling(K=K, dim=target.dim)
    momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    forward_kernel = RandomWalkProposal(
        target=target,
        dim=target.dim,
    )

    rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        dim=target.dim,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=None,
        recycling=recycling,
        verbose=False,
        seed=0,
    )

    rw_smcs.sample()

    print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
    print("RW SD: ", rw_smcs.recycled_variance_estimate[-1])

#     forward_kernel = HMCProposal(
#         dim=target.dim,
#         target=target,
#         num_steps=num_steps,
#         momentum_proposal=momentum_proposal,
#         integrator=integrator,
#     )

#     hmc_smcs = HMCSMCSampler(
#         K=K,
#         N=N,
#         dim=target.dim,
#         target=target,
#         forward_kernel=forward_kernel,
#         sample_proposal=sample_proposal,
#         lkernel=lkernel,
#         recycling=recycling,
#         verbose=False,
#         seed=0,
#     )

#     hmc_smcs.sample()

#     print("HMC Mean: ", hmc_smcs.recycled_mean_estimate[-1])
#     print("HMC SD: ", hmc_smcs.recycled_variance_estimate[-1])

if __name__ == "__main__":
    main()
