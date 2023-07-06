import argparse
import autograd.numpy as np
import itertools
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mpi4py import MPI
from pathlib import Path
from pybindstan.model import Model

from scipy.stats import multivariate_normal, multivariate_t
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.recycling.bnc import BNCRecycling
from pysmc.recycling.cess import CESSRecycling
from pysmc.recycling.ess import ESSRecycling
from pysmc.recycling.nc import NCRecycling
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.tempering.adaptive_tempering import AdaptiveTempering

sns.set_style("whitegrid")

N_MC_RUNS = 5  # Set the number of Monte Carlo runs to perform

###############################################################################
##    MODIFY THE FUNCTION BELOW TO SPECIFY THE SAMPLER CONFIGURATIONS        ##
##    THAT YOU WOULD LIKE TO TEST FOR A GIVEN STAN MODEL.                    ##
##    YOU CAN ALSO SPECIFY INVALID CONFIGURATIONS YOU WISH TO FILTER OUT.    ##
###############################################################################
def smcs_hyperparams():
    n_samples = [1024]  # 0
    n_iters = [100]  # 1
    recycling_schemes = ["ess"]  # 2
    lkernels = ["forward", "asymptotic"]  # 3
    # lkernels = ["gauss", "forward", "asymptotic"]  # 3
    momentum_proposal = ["gaussian", "studentt"]  # 4
    sample_proposal = ["gaussian", "studentt"]  # 5
    markov_kernel = ["rw", "nuts"]  # 6
    resampling = [True, False]  # 7
    accept_reject = [True, False]  # 8 
    tempering = [None, "adaptive"]  # 9
    rejected_samples = [True, False]  # 10
    mh_weights = [True, False]  # 11

    # Filter specific combinations, specified by index and value
    # [[(index, value), ...], [(index, value), ...], ...]
    filters = [
        [(3, "gauss"), (9, "adaptive")],
        [(3, "forwards-proposal"), (9, "adaptive")],
        [(6, "rw"), (3, "forwards-proposal")],
    ]

    hyperparams = [
        n_samples,
        n_iters,
        recycling_schemes,
        lkernels,
        momentum_proposal,
        sample_proposal,
        markov_kernel,
        resampling,
        accept_reject,
        tempering,
        rejected_samples,
        mh_weights,
    ]

    combinations = list(itertools.product(*hyperparams))

    # Filter combinations
    filtered_combinations = []
    for combo in combinations:
        exclude = False
        for condition_set in filters:
            if all(
                (str(combo[idx]) if combo[idx] is not None else "None") == str(value)
                for idx, value in condition_set
            ):
                exclude = True
                break
        if not exclude:
            filtered_combinations.append(combo)

    return filtered_combinations


#############################################
## DO NOT MODIFY ANYTHING BELOW THIS LINE  ##
#############################################

VERBOSE = False
RAND_SEED = None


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
        # If upar is a 1D array, calculate the logpdf of upar
        if upar.ndim == 1:
            return self.stan_model.log_prob(upar, adjust_transform)
        else:
            N = upar.shape[0]
            p_logpdf_x_new = np.zeros(N)
            for i in range(N):
                p_logpdf_x_new[i] = self.stan_model.log_prob(upar[i], adjust_transform)
            return np.array(p_logpdf_x_new)
    
    def logpdfgrad(self, upar, phi=1.0, adjust_transform=True):
        if "phi" in self.stan_model.data.keys():
            self.stan_model.data["phi"] = phi
        if upar.ndim == 1:
            grad_x = self.stan_model.log_prob_grad(upar, adjust_transform)
            return np.array(grad_x)
        else:
            N = upar.shape[0]
            p_logpdf_x_new = np.zeros((N, self.dim))
            for i in range(N):
                p_logpdf_x_new[i] = self.stan_model.log_prob_grad(upar[i], adjust_transform)
            return np.array(p_logpdf_x_new)

    def constrain(self, upar, include_tparams=True, include_gqs=True):
        if upar.ndim == 1:
            cpar = self.stan_model.constrain_pars(upar)
            return np.array(cpar)
        else:
            constrained_samples = np.zeros([upar.shape[0], self.constrained_dim])
            for i in range(upar.shape[0]):
                cpar = self.stan_model.constrain_pars(upar[i])
                constrained_samples[i] = self.stan_model.constrain_pars(upar[i])
            return np.array(constrained_samples)


def parse_args():
    args = argparse.ArgumentParser()
    args.add_argument("--model", type=str, default="arma")
    args.add_argument("--model-dir", type=str, default=f"{Path.cwd().parent}/stan_models/arma")
    args.add_argument("--output-dir", type=str, default=f"{Path.cwd().parent}/output/arma")
    args.add_argument("--num-steps", type=int, default=5)
    args.add_argument("--step-size", type=float, default=0.5)
    args.add_argument("--compile-job", action="store_true")

    return args.parse_args()


def sample(smcs, hyperparam, limit=5):
    if limit == 0:
        raise RuntimeError("Error in sampling")
    try:
        smcs.sample(
            resample=hyperparam[7],
            mh_weights=hyperparam[11],
            rejected_samples=hyperparam[10],
            show_progress=False,
        )
    except:
        print("Error in sampling")
        sample(smcs, limit - 1)


def main(args):
    comm = MPI.COMM_WORLD

    # Load Stan model
    model_dir = Path(args.model_dir)
    model_path = Path.joinpath(model_dir, f"{args.model}.stan")
    if model_path.exists():
        with open(model_path, "r") as f:
            stan_code = f.read()
    else:
        raise FileNotFoundError(f"Stan model {args.model} not found.")

    # Check for data
    model_data_path = Path.joinpath(model_dir, f"{args.model}.json")
    if model_data_path.exists():
        with open(model_data_path, "r") as f:
            data = json.load(f)

    if comm is None or (comm is not None and comm.rank == 0):
        # Load Stan model
        target = StanModel(model_name=args.model, stan_code=stan_code, data=data)

    if comm is not None:
        comm.Barrier()
        target = StanModel(model_name=args.model, stan_code=stan_code, data=data)

    if target.dim is None:
        raise ValueError("Stan model does not have a valid dimension.")

    # Check if we are compiling
    if args.compile_job:
        print(f"Stan model compiled, you can now submit the experiments")
        return

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hyperparams = smcs_hyperparams()

    if comm is not None and comm.rank == 0:
        print(f"Number of combinations: {len(hyperparams)}")

    # Test combinations
    for i, hyperparam in enumerate(hyperparams):
        for mc_run in range(N_MC_RUNS):
            hyperparam_str = "/".join([str(h) for h in hyperparam])
            hyperparam_output = Path.joinpath(output_dir, hyperparam_str, str(mc_run))

            # Check if all outputs exist
            mean_out = Path.joinpath(hyperparam_output, "mean_estimates.csv")
            var_out = Path.joinpath(hyperparam_output, "variance_estimates.csv")
            if mean_out.is_file() and var_out.is_file():
                continue

            hyperparam_output.mkdir(parents=True, exist_ok=True)

            N = hyperparam[0]
            K = hyperparam[1]

            if comm is not None and comm.rank == 0:
                print(f"[{mc_run}] Sampling {args.model} ({target.dim} dimensions) with {N} particles for {K} iterations")

            # Set recycling scheme
            if hyperparam[2]:
                if hyperparam[2] == "ess":
                    recycling = ESSRecycling(K=K, target=target, comm=comm)
                elif hyperparam[2] == "cess":
                    recycling = CESSRecycling(K=K, target=target, comm=comm)
                elif hyperparam[2] == "nc":
                    recycling = NCRecycling(K=K, target=target, comm=comm)
                elif hyperparam[2] == "bnc":
                    recycling = BNCRecycling(K=K, target=target, comm=comm)
            else:
                recycling = None

            # Set l-kernel
            if hyperparam[3]:
                if hyperparam[3] == "gauss":
                    lkernel = GaussianApproxLKernel(N=N, target=target, comm=comm)
                elif hyperparam[3] == "forward":
                    lkernel = ForwardLKernel(target=target)
                elif hyperparam[3] == "asymptotic":
                    lkernel = "asymptotic"
            else:
                lkernel = None

            # Set momentum proposal
            if hyperparam[4] == "gaussian":
                momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
            elif hyperparam[4] == "studentt":
                momentum_proposal = multivariate_t(loc=np.zeros(target.dim), df=4)

            # Set sample proposal
            if hyperparam[5] == "gaussian":
                sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
            elif hyperparam[5] == "studentt":
                sample_proposal = multivariate_t(loc=np.zeros(target.dim), df=4)

            # Set tempering
            if hyperparam[9]:
                if hyperparam[9] == "adaptive":
                    tempering = AdaptiveTempering(N=N, target=target, alpha=0.5, comm=comm)
            else:
                tempering = None

            # Run SMC Sampler
            if hyperparam[6] == "rw":
                forward_kernel = RandomWalkProposal(
                    target=target,
                    accept_reject=hyperparam[8],
                )

                smcs = RWSMCSampler(
                    K=K,
                    N=N,
                    target=target,
                    forward_kernel=forward_kernel,
                    sample_proposal=sample_proposal,
                    lkernel= None if isinstance(lkernel, ForwardLKernel) else lkernel,
                    recycling=recycling,
                    verbose=VERBOSE,
                    seed=RAND_SEED,
                    comm=comm,
                )

            elif hyperparam[6] == "hmc" or hyperparam[6] == "nuts":
                if hyperparam[6] == "hmc":
                    integrator = LeapfrogIntegrator(target=target, step_size=args.step_size)

                    forward_kernel = HMCProposal(
                        target=target,
                        num_steps=args.num_steps,
                        momentum_proposal=momentum_proposal,
                        integrator=integrator,
                        accept_reject=hyperparam[8],
                    )
                elif hyperparam[6] == "nuts":
                    integrator = LeapfrogIntegrator(target=target, step_size=args.step_size)

                    forward_kernel = NUTSProposal(
                        target=target,
                        momentum_proposal=momentum_proposal,
                        integrator=integrator,
                        accept_reject=hyperparam[8],
                    )

                smcs = HMCSMCSampler(
                    K=K,
                    N=N,
                    target=target,
                    forward_kernel=forward_kernel,
                    sample_proposal=sample_proposal,
                    tempering=tempering,
                    lkernel=lkernel,
                    recycling=recycling,
                    verbose=VERBOSE,
                    seed=RAND_SEED,
                    comm=comm,
                )

            sample(smcs, hyperparam)

            # Save results
            if comm is None or (comm is not None and comm.rank == 0):
                mean_estimates = pd.DataFrame(smcs.mean_estimate)
                mean_estimates.to_csv(Path.joinpath(hyperparam_output, "mean_estimates.csv"), index=False, header=False)
                variance_estimates = pd.DataFrame(smcs.variance_estimate)
                variance_estimates.to_csv(Path.joinpath(hyperparam_output, "variance_estimates.csv"), index=False, header=False)
                log_likelihoods = pd.DataFrame(smcs.log_likelihood)
                ess = pd.DataFrame(smcs.ess)
                ess.to_csv(Path.joinpath(hyperparam_output, "ess.csv"), index=False, header=False)
                acceptance_rates = pd.DataFrame(smcs.acceptance_rate)
                acceptance_rates.to_csv(Path.joinpath(hyperparam_output, "acceptance_rates.csv"), index=False, header=False)
                phi = pd.DataFrame(smcs.phi)
                phi.to_csv(Path.joinpath(hyperparam_output, "phi.csv"), index=False, header=False)
                resampled = pd.DataFrame(smcs.resampled)
                resampled.to_csv(Path.joinpath(hyperparam_output, "resampled.csv"), index=False, header=False)
                with open(Path.joinpath(hyperparam_output, "runtime.txt"), "w") as f:
                    f.write(str(smcs.run_time))
                
                if recycling:
                    recycling_constants = pd.DataFrame(smcs.recycling_constant)
                    recycling_constants.to_csv(Path.joinpath(hyperparam_output, "recycling_constants.csv"), index=False, header=False)
                    recycled_mean_estimates = pd.DataFrame(smcs.recycled_mean_estimate)
                    recycled_mean_estimates.to_csv(Path.joinpath(hyperparam_output, "recycled_mean_estimates.csv"), index=False, header=False)
                    recycled_variance_estimates = pd.DataFrame(smcs.recycled_variance_estimate)
                    recycled_variance_estimates.to_csv(Path.joinpath(hyperparam_output, "recycled_variance_estimates.csv"), index=False, header=False)

    # Set all variables to none
    target = None
    smcs = None
    recycling = None
    lkernel = None
    momentum_proposal = None
    sample_proposal = None
    tempering = None
    forward_kernel = None
    integrator = None
    mean_estimates = None
    variance_estimates = None
    log_likelihoods = None
    ess = None
    acceptance_rates = None
    phi = None
    resampled = None
    recycling_constants = None
    recycled_mean_estimates = None
    recycled_variance_estimates = None

    if comm is not None:
        MPI.Finalize()


if __name__ == "__main__":
    args = parse_args()
    main(args)
