import json
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from autograd import elementwise_grad as egrad
from scipy.stats import multivariate_normal

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.proposal.utils import guess_initial_hmc_step_size
from pysmc.recycling.ess import ESSRecycling
from pysmc.recycling.nc import NCRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.model.bridgestan import StanModel
from pysmc.recycling.select_recycling_iterations import SelectIteration

from mpi4py import MPI

sns.set_style("whitegrid")
VERBOSE = False


def main(comm, my_rank):
    # rng = np.random.RandomState(my_rank * 116)
    rng = np.random.RandomState()

    # Sampler configuration
    N = 2 ** 8
    K = 300

    # Specify model - CHANGE THIS TO CHANGE STAN MODEL
    model_name = "gp_regr"

    # Load Stan model
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", model_name)
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    if not model_path.exists():
        raise FileNotFoundError(f"Stan model {model_name} not found.")

    # Check for data
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    if not model_data_path.exists():
        model_data_path = None

    # Load ground truth
    true_mean = []
    true_var = []
    ground_truth_path = Path.joinpath(model_dir, f"{model_name}.params")
    with open(ground_truth_path, "r") as f:
        for line in f:
            mean = line.split()[1]
            variance = line.split()[2]
            true_mean.append(float(mean))
            true_var.append(float(variance))

    # Load model config
    model_config_path = Path.joinpath(model_dir, f"model_config.json")
    if model_config_path.exists():
        with open(model_config_path, "r") as f:
            model_config = json.load(f)
    else:
        model_config = None

    if model_config is not None and "num_steps" in model_config.keys():
        num_steps = model_config["num_steps"]
    else:
        num_steps = 10

    if model_config is not None and "step_size" in model_config.keys():
        step_size = model_config["step_size"]
    else:
        step_size = 0.5

    if model_config is not None and "rw_cov" in model_config.keys():
        rw_cov = model_config["rw_cov"]
    else:
        rw_cov = 0.5

    # Load Stan model
    target = StanModel(model_name=model_name, model_path=str(model_path), data_path=str(model_data_path), comm=comm)

    if my_rank == 0:
        print(f"Model: {model_name}")
        print(f"K: {K}")
        print(f"N: {N}")
        print(f"num_steps: {num_steps}")
        print(f"step_size: {step_size}")
        print(f"rw_cov: {rw_cov}")

    # Summary plot details
    num_plots = target.dim
    num_rows = (num_plots + 3) // 3  # Calculate the number of rows needed
    num_cols = min(num_plots, 3)  # Calculate the number of columns needed

    # Initialize samplers
    sample_proposal = multivariate_normal(mean=np.ones(target.dim) * 0.0, cov=np.eye(target.dim) * 10.0, seed=rng)
    momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng)
    fp_lkernel = ForwardLKernel(target=target, momentum_proposal=sample_proposal)
    gauss_lkernel = GaussianApproxLKernel(target=target, N=N, comm=comm)
    gauss_lkernel_loo = GaussianApproxLKernel(target=target, N=N, comm=comm, mode='LOO')
    iteration_selector = SelectIteration(comm=comm)
    recycling = ESSRecycling(K=K, target=target, iteration_selector=iteration_selector, comm=comm)
    # recycling = NCRecycling(K=K, target=target, comm=comm)

    if my_rank == 0:
        print("\nTesting RW")

    forward_kernel = RandomWalkProposal(
        target=target,
        cov=rw_cov,
        accept_reject=False,
        rng=rng,
    )

    gauss_rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=gauss_lkernel_loo,  # test gaussian l-kernel with Leave-one-out scheme.
        # lkernel=gauss_lkernel,
        recycling=recycling,
        verbose=VERBOSE,
        rng=rng,
        comm=comm,
    )

    gauss_rw_smcs.sample(save_samples=True)

    if my_rank == 0:
        print(f"\nFinished sampling in {gauss_rw_smcs.run_time} seconds")
        print(f"{gauss_rw_smcs.mean_estimate[-1]}")

    forward_kernel = RandomWalkProposal(
        target=target,
        cov=rw_cov,
        accept_reject=False,
        rng=rng,
    )

    fp_rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=fp_lkernel,
        recycling=recycling,
        verbose=VERBOSE,
        rng=rng,
        comm=comm,
    )

    fp_rw_smcs.sample(save_samples=True)

    if my_rank == 0:
        print(f"\nFinished sampling in {fp_rw_smcs.run_time} seconds")
        print(f"{fp_rw_smcs.mean_estimate[-1]}")

    if (comm is not None and my_rank == 0) or comm is None:
        ## Create RW plots
        # Plot mean estimates
        fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        if isinstance(ax, np.ndarray):
            ax = ax.flatten()
        else:
            ax = [ax]
        for i in range(num_plots):
            ax[i].plot(gauss_rw_smcs.mean_estimate[:, i], label="Gaussian Approximation, Unrecycled")
            ax[i].plot(gauss_rw_smcs.recycled_mean_estimate[:, i], label="Gaussian Approximation, Recycled")
            ax[i].plot(fp_rw_smcs.mean_estimate[:, i], linestyle="--", label="Forward Kernel, Unrecycled")
            ax[i].plot(fp_rw_smcs.recycled_mean_estimate[:, i], linestyle="--", label="Forward Kernel, Recycled")
            ax[i].axhline(true_mean[i], linestyle=":", color="black", label="True Mean")
            ax[i].set_title(target.param_names[i])

        # Create a single legend for all
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.05), ncol=4)
        # Hide empty subplots
        for i in range(num_plots, num_rows * num_cols):
            ax[i].axis("off")
        fig.suptitle(f"RW Mean Estimates")
        plt.tight_layout()
        plt.savefig(f"../output/{model_name}_rw_mean_estimates.png")

        # Calculate RMSE of mean
        rw_rmse = np.sqrt(np.sum((gauss_rw_smcs.mean_estimate - true_mean) ** 2, axis=1))
        rw_recycled_rmse = np.sqrt(np.sum((gauss_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1))
        tempered_rw_rmse = np.sqrt(np.sum((fp_rw_smcs.mean_estimate - true_mean) ** 2, axis=1))
        tempered_rw_recycled_rmse = np.sqrt(np.sum((fp_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1))

        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(rw_rmse, label="Gaussian Approximation, Unrecycled")
        ax.plot(rw_recycled_rmse, label="Gaussian Approximation, Recycled")
        ax.plot(tempered_rw_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
        ax.plot(tempered_rw_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
        ax.set_title("RW RMSE of Estimated Mean")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.set_yscale('log')
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"../output/{model_name}_rw_mean_rmse.png")

        # Plot ESS
        fig, ax = plt.subplots(2, 1, figsize=(12, 8))
        ax[0].plot(gauss_rw_smcs.ess, linestyle="-", label="gauss l-k")
        ax[0].plot(fp_rw_smcs.ess, linestyle="-.", label="forward l-k")
        ax[0].axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
        ax[0].set_title('ESS')
        ax[0].set_xlabel("Iteration")
        ax[0].set_ylabel("ESS")
        ax[0].legend()

        ax[1].plot(gauss_rw_smcs.pareto_kss, label='gauss l-k')
        ax[1].plot(fp_rw_smcs.pareto_kss, linestyle="--", label='forward l-k')
        ax[1].axhline(0.7, linestyle=":", color="red", label="K=0.7")
        ax[1].set_title('Pareto K')
        ax[1].set_yscale('log')
        ax[1].set_xlabel("Iteration")
        ax[1].set_ylabel("Pareto K")
        ax[1].legend()
        plt.tight_layout()
        plt.savefig(f"../output/{model_name}_rw_ess.png")

        # Plot variance estimates
        fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        if isinstance(ax, np.ndarray):
            ax = ax.flatten()
        else:
            ax = [ax]
        for i in range(num_plots):
            ax[i].plot(np.sqrt(gauss_rw_smcs.variance_estimate[:, i]), label="Gaussian Approximation, Unrecycled")
            ax[i].plot(np.sqrt(gauss_rw_smcs.recycled_variance_estimate[:, i]), label="Gaussian Approximation, Recycled")
            ax[i].plot(np.sqrt(fp_rw_smcs.variance_estimate[:, i]), linestyle="--", label="Forward Kernel, Unrecycled")
            ax[i].plot(np.sqrt(fp_rw_smcs.recycled_variance_estimate[:, i]), linestyle="--", label="Forward Kernel, Recycled")
            ax[i].axhline(true_var[i], linestyle=":", color="black", label="True Variance")
            ax[i].set_title(target.param_names[i])
        # Create a single legend for all
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.05), ncol=4)
        # Hide empty subplots
        for i in range(num_plots, num_rows * num_cols):
            ax[i].axis("off")
        fig.suptitle(f"RW SD Estimates")
        plt.tight_layout()
        plt.savefig(f"../output/{model_name}_rw_sd_estimates.png")

        # Calculate RMSE of standard deviation
        rw_rmse = np.sqrt(np.sum((np.sqrt(gauss_rw_smcs.variance_estimate) - true_var) ** 2, axis=1))
        rw_recycled_rmse = np.sqrt(np.sum((np.sqrt(gauss_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1))
        tempered_rw_rmse = np.sqrt(np.sum((np.sqrt(fp_rw_smcs.variance_estimate) - true_var) ** 2, axis=1))
        tempered_rw_recycled_rmse = np.sqrt(np.sum((np.sqrt(fp_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1))

        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(rw_rmse, label="Gaussian Approximation, Unrecycled")
        ax.plot(rw_recycled_rmse, label="Gaussian Approximation, Recycled")
        ax.plot(tempered_rw_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
        ax.plot(tempered_rw_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
        ax.set_title("RW RMSE of Estimated Standard Deviation")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"../output/{model_name}_rw_sd_rmse.png")

        # Plot temperature schedule
        # fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        # ax.plot(gauss_rw_smcs.phi, label="Untempered")
        # ax.plot(fp_rw_smcs.phi, linestyle="--", label="Tempered")
        # fig.suptitle(f"RW Temperature Schedule")
        # ax.set_xlabel("Iteration")
        # ax.set_ylabel("Temperature")
        # ax.legend()
        # plt.tight_layout()
        # plt.savefig(f"{model_name}_rw_phi.png")

        # Acceptance rate
        # fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        # ax.plot(gauss_rw_smcs.acceptance_rate, label="Untempered")
        # ax.plot(fp_rw_smcs.acceptance_rate, linestyle="--", label="Tempered")
        # fig.suptitle(f"RW Acceptance Rate")
        # ax.set_xlabel("Iteration")
        # ax.set_ylabel("Acceptance Rate")
        # ax.legend()
        # plt.tight_layout()
        # plt.savefig(f"{model_name}_rw_acceptance_rate.png")
        # plt.show()


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    my_rank = comm.Get_rank()

    main(comm, my_rank)

    MPI.Finalize()


