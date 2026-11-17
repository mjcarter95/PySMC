import json
import time
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpi4py import MPI
from scipy.stats import multivariate_normal

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.lkernel.gaussian_mixture_lkernel import GaussianMixtureApproxLKernel
from pysmc.model.bridgestan import StanModel
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_rw import RWSMCSampler

sns.set_style("whitegrid")

TEST_RW = True
VERBOSE = False


""" 
This script only compares Gaussiam mixture l-kernel and Gaussian l-kernel using RW proposal.
"""


def main(comm, my_rank):
    rng = np.random.RandomState(int(time.time()))
    # rng = np.random.RandomState(7788)
    rand_state = rng.get_state()

    # Sampler configuration
    N = 2**10
    K = 300

    # Specify model - CHANGE THIS TO CHANGE STAN MODEL
    model_name = "garch"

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
    with open(ground_truth_path) as f:
        for line in f:
            mean = line.split()[1]
            variance = line.split()[2]
            true_mean.append(float(mean))
            true_var.append(float(variance))

    # Load model config
    model_config_path = Path.joinpath(model_dir, "model_config.json")
    if model_config_path.exists():
        with open(model_config_path) as f:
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
    target = StanModel(
        model_name=model_name, model_path=str(model_path), data_path=str(model_data_path), comm=comm
    )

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
    sample_proposal = multivariate_normal(
        mean=np.zeros(target.dim), cov=np.eye(target.dim) * 3.0, seed=rng
    )
    fp_lkernel = ForwardLKernel(target=target, momentum_proposal=sample_proposal)
    gauss_lkernel = GaussianApproxLKernel(target=target, N=N, comm=comm, mode="standard")
    gauss_lkernel_loo = GaussianApproxLKernel(target=target, N=N, comm=comm, mode="LOO")
    gauss_mix_lkernel = GaussianMixtureApproxLKernel(target=target, N=N, comm=comm, n_components=3)
    recycling = ESSRecycling(K=K, target=target, comm=comm)
    forward_kernel = RandomWalkProposal(
        target=target,
        cov=rw_cov,
        rng=rng,
    )

    if TEST_RW:
        # - - gaussian l-k
        rng.set_state(rand_state)
        if my_rank == 0:
            print("\n Gaussian l-kernel")
        gauss_rw_smcs = RWSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=gauss_lkernel,
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
            comm=comm,
        )

        gauss_rw_smcs.sample()

        if my_rank == 0:
            print(f"\nFinished sampling in {gauss_rw_smcs.run_time} seconds")
            print(f"{gauss_rw_smcs.mean_estimate[-1]}")

        # - - gaussian l-k LOO
        rng.set_state(rand_state)
        if my_rank == 0:
            print("\n Gaussian l-kernel LOO")
        gauss_loo_rw_smcs = RWSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=gauss_lkernel_loo,  # test gaussian l-kernel with Leave-one-out scheme.
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
            comm=comm,
        )

        gauss_loo_rw_smcs.sample()

        if my_rank == 0:
            print(f"\nFinished sampling in {gauss_loo_rw_smcs.run_time} seconds")
            print(f"{gauss_loo_rw_smcs.mean_estimate[-1]}")

        # - - gaussian mixture l-k
        rng.set_state(rand_state)
        if my_rank == 0:
            print("\n Gaussian Mixture l-kernel")
        gauss_mix_rw_smcs = RWSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=gauss_mix_lkernel,  # test gaussian mixture l-kernel
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
            comm=comm,
        )

        gauss_mix_rw_smcs.sample()

        if my_rank == 0:
            print(f"\nFinished sampling in {gauss_mix_rw_smcs.run_time} seconds")
            print(f"{gauss_mix_rw_smcs.mean_estimate[-1]}")

        # - - forward l-k
        rng.set_state(rand_state)
        if my_rank == 0:
            print("\n Forward l-kernel")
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

        fp_rw_smcs.sample()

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
                ax[i].plot(
                    gauss_rw_smcs.mean_estimate[:, i],
                    linestyle="-",
                    label="Gaussian Approximation, Unrecycled",
                )
                ax[i].plot(
                    gauss_rw_smcs.recycled_mean_estimate[:, i],
                    linestyle="-.",
                    label="Gaussian Approximation, Recycled",
                )
                ax[i].plot(
                    gauss_loo_rw_smcs.mean_estimate[:, i],
                    linestyle="-",
                    label="Gaussian Approximation LOO, Unrecycled",
                )
                ax[i].plot(
                    gauss_loo_rw_smcs.recycled_mean_estimate[:, i],
                    linestyle="-.",
                    label="Gaussian Approximation LOO, Recycled",
                )
                ax[i].plot(
                    gauss_mix_rw_smcs.mean_estimate[:, i],
                    linestyle="-",
                    label="Gaussian Mixture Approximation, Unrecycled",
                )
                ax[i].plot(
                    gauss_mix_rw_smcs.recycled_mean_estimate[:, i],
                    linestyle="-.",
                    label="Gaussian Mixture Approximation, Recycled",
                )
                ax[i].plot(
                    fp_rw_smcs.mean_estimate[:, i],
                    linestyle="-",
                    label="Forward Kernel, Unrecycled",
                )
                ax[i].plot(
                    fp_rw_smcs.recycled_mean_estimate[:, i],
                    linestyle="-.",
                    label="Forward Kernel, Recycled",
                )
                ax[i].axhline(true_mean[i], linestyle=":", color="black", label="True Mean")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=4)

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis("off")

            fig.suptitle("RW Mean Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_mean_estimates.png")

            # Calculate RMSE of mean
            rw_rmse = np.sqrt(np.sum((gauss_rw_smcs.mean_estimate - true_mean) ** 2, axis=1))
            rw_recycled_rmse = np.sqrt(
                np.sum((gauss_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )
            rw_loo_rmse = np.sqrt(
                np.sum((gauss_loo_rw_smcs.mean_estimate - true_mean) ** 2, axis=1)
            )
            rw_loo_recycled_rmse = np.sqrt(
                np.sum((gauss_loo_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )
            rw_mix_rmse = np.sqrt(
                np.sum((gauss_mix_rw_smcs.mean_estimate - true_mean) ** 2, axis=1)
            )
            rw_mix_recycled_rmse = np.sqrt(
                np.sum((gauss_mix_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )
            fp_rw_rmse = np.sqrt(np.sum((fp_rw_smcs.mean_estimate - true_mean) ** 2, axis=1))
            fp_rw_recycled_rmse = np.sqrt(
                np.sum((fp_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )

            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(rw_rmse, linestyle="-", label="Gaussian Approximation, Unrecycled")
            ax.plot(rw_recycled_rmse, linestyle="-.", label="Gaussian Approximation, Recycled")
            ax.plot(rw_loo_rmse, linestyle="-", label="Gaussian Approximation LOO, Unrecycled")
            ax.plot(
                rw_loo_recycled_rmse, linestyle="-.", label="Gaussian ApproximationLOO, Recycled"
            )
            ax.plot(rw_mix_rmse, linestyle="-", label="Gaussian Mixture Approximation, Unrecycled")
            ax.plot(
                rw_mix_recycled_rmse,
                linestyle="-.",
                label="Gaussian Mixture Approximation, Recycled",
            )
            ax.plot(fp_rw_rmse, linestyle="-", label="Forward Kernel, Unrecycled")
            ax.plot(fp_rw_recycled_rmse, linestyle="-.", label="Forward Kernel, Recycled")
            ax.set_title("RW RMSE of Estimated Mean")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()

            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_mean_rmse.png")

            # Plot variance estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            if isinstance(ax, np.ndarray):
                ax = ax.flatten()
            else:
                ax = [ax]

            for i in range(num_plots):
                ax[i].plot(
                    gauss_rw_smcs.variance_estimate[:, i],
                    linestyle="-",
                    label="Gaussian Approximation, Unrecycled",
                )
                ax[i].plot(
                    gauss_rw_smcs.recycled_variance_estimate[:, i],
                    linestyle="-.",
                    label="Gaussian Approximation, Recycled",
                )
                ax[i].plot(
                    gauss_loo_rw_smcs.variance_estimate[:, i],
                    linestyle="-",
                    label="Gaussian Approximation LOO, Unrecycled",
                )
                ax[i].plot(
                    gauss_loo_rw_smcs.recycled_variance_estimate[:, i],
                    linestyle="-.",
                    label="Gaussian Approximation LOO, Recycled",
                )
                ax[i].plot(
                    gauss_mix_rw_smcs.variance_estimate[:, i],
                    linestyle="-",
                    label="Gaussian Mixture Approximation, Unrecycled",
                )
                ax[i].plot(
                    gauss_mix_rw_smcs.recycled_variance_estimate[:, i],
                    linestyle="-.",
                    label="Gaussian Mixture Approximation, Recycled",
                )
                ax[i].plot(
                    fp_rw_smcs.variance_estimate[:, i],
                    linestyle="-",
                    label="Forward Kernel, Unrecycled",
                )
                ax[i].plot(
                    fp_rw_smcs.recycled_variance_estimate[:, i],
                    linestyle="-.",
                    label="Forward Kernel, Recycled",
                )
                ax[i].axhline(true_var[i], linestyle=":", color="black", label="True Variance")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=4)

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis("off")

            fig.suptitle("RW SD Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_sd_estimates.png")

            # Calculate RMSE of standard deviation
            rw_rmse = np.sqrt(
                np.sum((np.sqrt(gauss_rw_smcs.variance_estimate) - true_var) ** 2, axis=1)
            )
            rw_recycled_rmse = np.sqrt(
                np.sum((np.sqrt(gauss_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1)
            )
            rw_loo_rmse = np.sqrt(
                np.sum((np.sqrt(gauss_loo_rw_smcs.variance_estimate) - true_var) ** 2, axis=1)
            )
            rw_loo_recycled_rmse = np.sqrt(
                np.sum(
                    (np.sqrt(gauss_loo_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1
                )
            )
            rw_mix_rmse = np.sqrt(
                np.sum((np.sqrt(gauss_mix_rw_smcs.variance_estimate) - true_var) ** 2, axis=1)
            )
            rw_mix_recycled_rmse = np.sqrt(
                np.sum(
                    (np.sqrt(gauss_mix_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1
                )
            )
            fp_rw_rmse = np.sqrt(
                np.sum((np.sqrt(fp_rw_smcs.variance_estimate) - true_var) ** 2, axis=1)
            )
            fp_rw_recycled_rmse = np.sqrt(
                np.sum((np.sqrt(fp_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1)
            )

            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(rw_rmse, linestyle="-", label="Gaussian Approximation, Unrecycled")
            ax.plot(rw_recycled_rmse, linestyle="-.", label="Gaussian Approximation, Recycled")
            ax.plot(rw_loo_rmse, linestyle="-", label="Gaussian Approximation LOO, Unrecycled")
            ax.plot(
                rw_loo_recycled_rmse, linestyle="-.", label="Gaussian ApproximationLOO, Recycled"
            )
            ax.plot(rw_mix_rmse, linestyle="-", label="Gaussian Mixture Approximation, Unrecycled")
            ax.plot(
                rw_mix_recycled_rmse,
                linestyle="-.",
                label="Gaussian Mixture Approximation, Recycled",
            )
            ax.plot(fp_rw_rmse, linestyle="-", label="Forward Kernel, Unrecycled")
            ax.plot(fp_rw_recycled_rmse, linestyle="-.", label="Forward Kernel, Recycled")
            ax.set_title("RW RMSE of Estimated Standard Deviation")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()

            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_sd_rmse.png")

            # Plot ESS
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_smcs.ess, label="gaussian l-k")
            ax.plot(gauss_loo_rw_smcs.ess, label="gaussian l-k LOO")
            ax.plot(gauss_mix_rw_smcs.ess, label="gaussian mixture l-k")
            ax.plot(fp_rw_smcs.ess, linestyle="--", label="Forward kernel")
            ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
            fig.suptitle("RW ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_ess.png")

            plt.show()


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    my_rank = comm.Get_rank()

    main(comm, my_rank)

    MPI.Finalize()
