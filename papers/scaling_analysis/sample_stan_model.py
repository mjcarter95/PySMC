import argparse
import itertools
import json
from pathlib import Path

import autograd.numpy as np
import pandas as pd
import seaborn as sns
from mpi4py import MPI
from scipy.stats import multivariate_normal, multivariate_t

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.model.bridgestan import StanModel
from pysmc.proposal.hmc import UnadjustedHMCProposal
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.bnc import BNCRecycling
from pysmc.recycling.cess import CESSRecycling
from pysmc.recycling.ess import ESSRecycling
from pysmc.recycling.nc import NCRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering

sns.set_style("whitegrid")

N_MC_RUNS = 5  # Set the number of Monte Carlo runs to perform


###############################################################################
##    MODIFY THE FUNCTION BELOW TO SPECIFY THE SAMPLER CONFIGURATIONS        ##
##    THAT YOU WOULD LIKE TO TEST FOR A GIVEN STAN MODEL.                    ##
##    YOU CAN ALSO SPECIFY INVALID CONFIGURATIONS YOU WISH TO FILTER OUT.    ##
###############################################################################
def smcs_hyperparams():
    n_samples = [256, 512, 1024, 2048, 4096]  # 0
    n_iters = [1024, 512, 256, 128, 64]  # 1
    recycling_schemes = ["ess"]  # 2
    lkernels = ["forward"]  # 3
    momentum_proposal = ["gaussian"]  # 4
    sample_proposal = ["gaussian"]  # 5
    markov_kernel = ["rw", "nuts"]  # 6
    resampling = [True]  # 7
    accept_reject = [False]  # 8
    tempering = [None]  # 9
    rejected_samples = [False]  # 10
    mh_weights = [False]  # 11

    # Filter specific combinations, specified by index and value
    # [[(index, value), ...], [(index, value), ...], ...]
    filters = []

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
SEED = 5


def parse_args():
    args = argparse.ArgumentParser()
    args.add_argument("--model", type=str, default="arma")
    args.add_argument("--model-dir", type=str, default=f"{Path.cwd().parent}/stan_models/arma")
    args.add_argument("--output-dir", type=str, default=f"{Path.cwd().parent}/output/arma")
    args.add_argument("--num-steps", type=int, default=5)
    args.add_argument("--step-size", type=float, default=0.5)
    args.add_argument("--rw-step-size", type=float, default=0.5)
    args.add_argument("--alpha", type=float, default=0.5)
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
    except Exception:
        print("Error in sampling")
        sample(smcs, limit - 1)


def sample_model(smcs, hyperparam, limit=10):
    try:
        smcs.sample(
            resample=hyperparam[7],
            mh_weights=hyperparam[11],
            rejected_samples=hyperparam[10],
            show_progress=False,
        )
    except Exception as e:
        if limit == 0:
            print(f"Failed to sample model:\n{e}")
            return
        sample_model(smcs, hyperparam, limit=limit - 1)


def main(args, comm, my_rank):
    # Load Stan model
    model_path = Path(args.model_dir, f"{args.model}.stan")
    if not model_path.exists():
        raise FileNotFoundError(f"Stan model {args.model} not found.")

    # Check for data
    model_data_path = Path(args.model_dir, f"{args.model}.json")
    if not model_data_path.exists():
        model_data_path = None

    # Load Stan model
    target = StanModel(
        model_name=args.model, model_path=str(model_path), data_path=str(model_data_path), comm=comm
    )

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hyperparams = smcs_hyperparams()

    print(f"Number of combinations: {len(hyperparams)}")

    # Test combinations
    for _i, hyperparam in enumerate(hyperparams):
        for mc_run in range(N_MC_RUNS):
            rng = np.random.RandomState(SEED * (mc_run + 1) + (my_rank + 1))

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

            print(
                f"[{mc_run}] Sampling {args.model} ({target.dim} dimensions) with {N} particles for {K} iterations"
            )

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
                    raise ValueError(f"Recycling scheme {hyperparam[2]} not supported")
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
                    raise ValueError(f"L-kernel {hyperparam[3]} not supported")
            else:
                lkernel = None

            # Set momentum proposal
            if hyperparam[4] == "gaussian":
                momentum_proposal = multivariate_normal(
                    mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng
                )
            elif hyperparam[4] == "studentt":
                momentum_proposal = multivariate_t(loc=np.zeros(target.dim), df=4, seed=rng)
            else:
                raise ValueError(f"Momentum proposal {hyperparam[4]} not supported")

            # Set sample proposal
            if hyperparam[5] == "gaussian":
                sample_proposal = multivariate_normal(
                    mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng
                )
            elif hyperparam[5] == "studentt":
                sample_proposal = multivariate_t(loc=np.zeros(target.dim), df=4, seed=rng)
            else:
                raise ValueError(f"Sample proposal {hyperparam[5]} not supported")

            # Set tempering
            if hyperparam[9]:
                if hyperparam[9] == "adaptive":
                    tempering = AdaptiveTempering(N=N, target=target, alpha=args.alpha)
                else:
                    raise ValueError(f"Tempering scheme {hyperparam[9]} not supported")
            else:
                tempering = None

            # Run SMC Sampler
            if hyperparam[6] == "rw":
                forward_kernel = RandomWalkProposal(
                    target=target,
                    accept_reject=hyperparam[8],
                    cov=args.rw_step_size,
                    rng=rng,
                )

                smcs = RWSMCSampler(
                    K=K,
                    N=N,
                    target=target,
                    forward_kernel=forward_kernel,
                    sample_proposal=sample_proposal,
                    tempering=tempering,
                    lkernel=lkernel,
                    recycling=recycling,
                    verbose=VERBOSE,
                    rng=rng,
                    comm=comm,
                )

            elif hyperparam[6] == "hmc" or hyperparam[6] == "nuts":
                if hyperparam[6] == "hmc":
                    integrator = LeapfrogIntegrator(target=target, step_size=args.step_size)

                    forward_kernel = UnadjustedHMCProposal(
                        target=target,
                        num_steps=args.num_steps,
                        momentum_proposal=momentum_proposal,
                        integrator=integrator,
                        accept_reject=hyperparam[8],
                        rng=rng,
                    )
                elif hyperparam[6] == "nuts":
                    integrator = LeapfrogIntegrator(target=target, step_size=args.step_size)

                    forward_kernel = UnadjustedNUTSProposal(
                        target=target,
                        momentum_proposal=momentum_proposal,
                        integrator=integrator,
                        accept_reject=hyperparam[8],
                        rng=rng,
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
                    rng=rng,
                    comm=comm,
                )
            else:
                raise ValueError(f"Markov kernel {hyperparam[6]} not supported")

            sample_model(smcs, hyperparam)

            if (comm is None or (comm is not None and my_rank == 0)) and smcs.run_time is not None:
                with open(Path(args.standard_dir)) as f:
                    standard_args = json.load(f)
                mean_estimates = pd.DataFrame(smcs.mean_estimate)
                mean_estimates.to_csv(
                    Path.joinpath(hyperparam_output, "mean_estimates.csv"),
                    index=False,
                    header=False,
                )
                mean_mse = np.mean((mean_estimates - standard_args["mean"]) ** 2, axis=1)
                mean_mse = pd.DataFrame([mean_mse])
                mean_mse.to_csv(
                    Path.joinpath(hyperparam_output, "mean_mse.csv"), index=False, header=False
                )
                variance_estimates = pd.DataFrame(smcs.variance_estimate)
                variance_estimates.to_csv(
                    Path.joinpath(hyperparam_output, "variance_estimates.csv"),
                    index=False,
                    header=False,
                )
                variance_mse = np.mean(
                    (np.sqrt(variance_estimates) - standard_args["std"]) ** 2, axis=1
                )
                variance_mse = pd.DataFrame([variance_mse])
                variance_mse.to_csv(
                    Path.joinpath(hyperparam_output, "variance_mse.csv"), index=False, header=False
                )
                log_likelihoods = pd.DataFrame(smcs.log_likelihood)  # noqa: F841
                ess = pd.DataFrame(smcs.ess)
                ess.to_csv(Path.joinpath(hyperparam_output, "ess.csv"), index=False, header=False)
                acceptance_rates = pd.DataFrame(smcs.acceptance_rate)
                acceptance_rates.to_csv(
                    Path.joinpath(hyperparam_output, "acceptance_rates.csv"),
                    index=False,
                    header=False,
                )
                phi = pd.DataFrame(smcs.phi)
                phi.to_csv(Path.joinpath(hyperparam_output, "phi.csv"), index=False, header=False)
                resampled = pd.DataFrame(smcs.resampled)
                resampled.to_csv(
                    Path.joinpath(hyperparam_output, "resampled.csv"), index=False, header=False
                )
                with open(Path.joinpath(hyperparam_output, "runtime.txt"), "w") as f:
                    f.write(str(smcs.run_time))

                if recycling:
                    recycling_constants = pd.DataFrame(smcs.recycling_constant)
                    recycling_constants.to_csv(
                        Path.joinpath(hyperparam_output, "recycling_constants.csv"),
                        index=False,
                        header=False,
                    )
                    recycled_mean_estimates = pd.DataFrame(smcs.recycled_mean_estimate)
                    recycled_mean_estimates.to_csv(
                        Path.joinpath(hyperparam_output, "recycled_mean_estimates.csv"),
                        index=False,
                        header=False,
                    )
                    recycled_mean_mse = np.mean(
                        (recycled_mean_estimates - standard_args["mean"]) ** 2, axis=1
                    )
                    recycled_mean_mse = pd.DataFrame([recycled_mean_mse])
                    recycled_mean_mse.to_csv(
                        Path.joinpath(hyperparam_output, "recycled_mean_mse.csv"),
                        index=False,
                        header=False,
                    )
                    recycled_variance_estimates = pd.DataFrame(smcs.recycled_variance_estimate)
                    recycled_variance_estimates.to_csv(
                        Path.joinpath(hyperparam_output, "recycled_variance_estimates.csv"),
                        index=False,
                        header=False,
                    )
                    recycled_variance_mse = np.mean(
                        (np.sqrt(variance_estimates) - standard_args["std"]) ** 2, axis=1
                    )
                    recycled_variance_mse = pd.DataFrame([recycled_variance_mse])
                    recycled_variance_mse.to_csv(
                        Path.joinpath(hyperparam_output, "recycled_variance_mse.csv"),
                        index=False,
                        header=False,
                    )

            if comm:
                comm.Barrier()


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    my_rank = comm.Get_rank()
    if my_rank == 0:
        print(f"Running with MPI, there are {comm.Get_size()} processes.")

    args = parse_args()

    main(args, comm, my_rank)

    if comm is not None:
        MPI.Finalize()
