import json
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpi4py import MPI
from scipy.stats import multivariate_normal

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.model.bridgestan import StanModel
from pysmc.proposal.hmc import UnadjustedHMCProposal
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler

sns.set_style("whitegrid")

TEST_RW = True
TEST_HMC = False
TEST_NUTS = True
VERBOSE = False


def main(comm, my_rank):
    rng = np.random.RandomState(my_rank * 32)

    # Sampler configuration
    N = 2**8
    K = 100

    # Specify model - CHANGE THIS TO CHANGE STAN MODEL
    model_name = "arma"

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
        mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng
    )
    if model_config is not None and "inverse_mass_matrix" in model_config.keys():
        inverse_mass_matrix = np.diag(model_config["inverse_mass_matrix"])
        mass_matrix = np.diag(1 / np.array(model_config["inverse_mass_matrix"]))
        momentum_proposal = multivariate_normal(
            mean=np.zeros(target.dim), cov=mass_matrix, seed=rng
        )
    else:
        inverse_mass_matrix = np.eye(target.dim)
        momentum_proposal = multivariate_normal(
            mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng
        )
    integrator = LeapfrogIntegrator(
        target=target, step_size=step_size, inverse_mass_matrix=inverse_mass_matrix, comm=comm
    )
    recycling = ESSRecycling(K=K, target=target, comm=comm)

    if TEST_RW:
        if my_rank == 0:
            print("\nTesting RW")

        forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
            rng=rng,
        )

        gauss_lkernel = GaussianApproxLKernel(
            target=target, N=N, forward_kernel=forward_kernel, comm=comm
        )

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

        if (comm is not None and my_rank == 0) or comm is None:
            print(f"\nFinished sampling in {gauss_rw_smcs.run_time} seconds")

        forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
            accept_reject=True,
            rng=rng,
        )

        fp_lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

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

        if (comm is not None and my_rank == 0) or comm is None:
            print(f"\nFinished sampling in {fp_rw_smcs.run_time} seconds")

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
                    gauss_rw_smcs.mean_estimate[:, i], label="Gaussian Approximation, Unrecycled"
                )
                ax[i].plot(
                    gauss_rw_smcs.recycled_mean_estimate[:, i],
                    label="Gaussian Approximation, Recycled",
                )
                ax[i].plot(
                    fp_rw_smcs.mean_estimate[:, i],
                    linestyle="--",
                    label="Forward Kernel, Unrecycled",
                )
                ax[i].plot(
                    fp_rw_smcs.recycled_mean_estimate[:, i],
                    linestyle="--",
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
            gauss_rw_rmse = np.sqrt(np.sum((gauss_rw_smcs.mean_estimate - true_mean) ** 2, axis=1))
            gauss_rw_recycled_rmse = np.sqrt(
                np.sum((gauss_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )
            fp_rw_rmse = np.sqrt(np.sum((fp_rw_smcs.mean_estimate - true_mean) ** 2, axis=1))
            fp_rw_recycled_rmse = np.sqrt(
                np.sum((fp_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )

            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_rmse, label="Gaussian Approximation, Unrecycled")
            ax.plot(gauss_rw_recycled_rmse, label="Gaussian Approximation, Recycled")
            ax.plot(fp_rw_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
            ax.plot(fp_rw_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
            ax.set_title("RW RMSE of Estimated Mean")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()
            ax.set_yscale("log")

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
                    np.sqrt(gauss_rw_smcs.variance_estimate[:, i]),
                    label="Gaussian Approximation, Unrecycled",
                )
                ax[i].plot(
                    np.sqrt(gauss_rw_smcs.recycled_variance_estimate[:, i]),
                    label="Gaussian Approximation, Recycled",
                )
                ax[i].plot(
                    np.sqrt(fp_rw_smcs.variance_estimate[:, i]),
                    linestyle="--",
                    label="Forward Kernel, Unrecycled",
                )
                ax[i].plot(
                    np.sqrt(fp_rw_smcs.recycled_variance_estimate[:, i]),
                    linestyle="--",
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
            gauss_rw_rmse = np.sqrt(
                np.sum((np.sqrt(gauss_rw_smcs.variance_estimate) - true_var) ** 2, axis=1)
            )
            gauss_rw_recycled_rmse = np.sqrt(
                np.sum((np.sqrt(gauss_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1)
            )
            fp_rw_rmse = np.sqrt(
                np.sum((np.sqrt(fp_rw_smcs.variance_estimate) - true_var) ** 2, axis=1)
            )
            fp_rw_recycled_rmse = np.sqrt(
                np.sum((np.sqrt(fp_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1)
            )

            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_rmse, label="Gaussian Approximation, Unrecycled")
            ax.plot(gauss_rw_recycled_rmse, label="Gaussian Approximation, Recycled")
            ax.plot(fp_rw_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
            ax.plot(fp_rw_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
            ax.set_title("RW RMSE of Estimated Standard Deviation")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()
            ax.set_yscale("log")

            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_sd_rmse.png")

            # Plot temperature schedule
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_smcs.phi, label="Gaussian Approximation")
            ax.plot(fp_rw_smcs.phi, linestyle="--", label="Forward Kernel")
            fig.suptitle("RW Temperature Schedule")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Temperature")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_phi.png")

            # Plot ESS
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_smcs.ess, label="Gaussian Approximation")
            ax.plot(fp_rw_smcs.ess, linestyle="--", label="Forward Kernel")
            ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
            fig.suptitle("RW ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_ess.png")

            # Acceptance rate
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_smcs.acceptance_rate, label="Gaussian Approximation")
            ax.plot(fp_rw_smcs.acceptance_rate, linestyle="--", label="Forward Kernel")
            fig.suptitle("RW Acceptance Rate")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Acceptance Rate")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_acceptance_rate.png")
            plt.show()

    if TEST_HMC:
        if my_rank == 0:
            print("\n\nTesting HMC")

        random_num_steps = True

        forward_kernel = UnadjustedHMCProposal(
            target=target,
            num_steps=num_steps,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            random_num_steps=random_num_steps,
            rng=rng,
        )

        gauss_lkernel = GaussianApproxLKernel(
            target=target, N=N, forward_kernel=forward_kernel, comm=comm
        )

        gauss_hmc_smcs = HMCSMCSampler(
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

        gauss_hmc_smcs.sample()

        if (comm is not None and my_rank == 0) or comm is None:
            print(f"\nFinished sampling in {gauss_hmc_smcs.run_time} seconds")

        forward_kernel = UnadjustedHMCProposal(
            target=target,
            num_steps=num_steps,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            random_num_steps=random_num_steps,
            rng=rng,
        )

        fp_lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

        fp_hmc_smcs = HMCSMCSampler(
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

        fp_hmc_smcs.sample()

        if (comm is not None and my_rank == 0) or comm is None:
            print(f"\nFinished sampling in {fp_hmc_smcs.run_time} seconds")

        if (comm is not None and my_rank == 0) or comm is None:
            ## Create HMC plots
            # Plot mean estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            if isinstance(ax, np.ndarray):
                ax = ax.flatten()
            else:
                ax = [ax]

            for i in range(num_plots):
                ax[i].plot(
                    gauss_hmc_smcs.mean_estimate[:, i], label="Gaussian Approximation, Unrecycled"
                )
                ax[i].plot(
                    gauss_hmc_smcs.recycled_mean_estimate[:, i],
                    label="Gaussian Approximation, Recycled",
                )
                ax[i].plot(
                    fp_hmc_smcs.mean_estimate[:, i],
                    linestyle="--",
                    label="Forward Kernel, Unrecycled",
                )
                ax[i].plot(
                    fp_hmc_smcs.recycled_mean_estimate[:, i],
                    linestyle="--",
                    label="Forward Kernel, Recycled",
                )
                ax[i].axhline(true_mean[i], linestyle=":", color="black", label="True Mean")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all subplots
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right")

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis("off")

            fig.suptitle("HMC Mean Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_mean_estimates.png")

            # Calculate RMSE of mean estimates
            gauss_hmc_rmse = np.sqrt(
                np.mean((gauss_hmc_smcs.mean_estimate - true_mean) ** 2, axis=1)
            )
            gauss_hmc_recycled_rmse = np.sqrt(
                np.mean((gauss_hmc_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )
            fp_hmc_rmse = np.sqrt(np.mean((fp_hmc_smcs.mean_estimate - true_mean) ** 2, axis=1))
            fp_hmc_recycled_rmse = np.sqrt(
                np.mean((fp_hmc_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )

            # Plot RMSE of mean estimates
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_hmc_rmse, label="Gaussian Approximation, Unrecycled")
            ax.plot(gauss_hmc_recycled_rmse, label="Gaussian Approximation, Recycled")
            ax.plot(fp_hmc_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
            ax.plot(fp_hmc_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()
            ax.set_yscale("log")
            fig.suptitle("HMC RMSE of Estimated Mean")
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_mean_rmse.png")

            # Plot standard deviation from variance estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            if isinstance(ax, np.ndarray):
                ax = ax.flatten()
            else:
                ax = [ax]

            for i in range(num_plots):
                ax[i].plot(
                    np.sqrt(gauss_hmc_smcs.variance_estimate[:, i]),
                    label="Gaussian Approximation, Unrecycled",
                )
                ax[i].plot(
                    np.sqrt(gauss_hmc_smcs.recycled_variance_estimate[:, i]),
                    label="Gaussian Approximation, Recycled",
                )
                ax[i].plot(
                    np.sqrt(fp_hmc_smcs.variance_estimate[:, i]),
                    linestyle="--",
                    label="Forward Kernel, Unrecycled",
                )
                ax[i].plot(
                    np.sqrt(fp_hmc_smcs.recycled_variance_estimate[:, i]),
                    linestyle="--",
                    label="Forward Kernel, Recycled",
                )
                ax[i].axhline(true_var[i], linestyle=":", color="black", label="True Variance")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all subplots
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right")

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis("off")

            fig.suptitle("HMC Standard Deviation Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_sd_estimates.png")

            # Calculate RMSE of variance estimates#
            gauss_hmc_rmse = np.sqrt(
                np.mean(
                    (np.sqrt(gauss_hmc_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1
                )
            )
            gauss_hmc_recycled_rmse = np.sqrt(
                np.mean(
                    (np.sqrt(gauss_hmc_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2,
                    axis=1,
                )
            )
            fp_hmc_rmse = np.sqrt(
                np.mean((np.sqrt(fp_hmc_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1)
            )
            fp_hmc_recycled_rmse = np.sqrt(
                np.mean(
                    (np.sqrt(fp_hmc_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2,
                    axis=1,
                )
            )

            # Plot RMSE of variance estimates
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_hmc_rmse, label="Gaussian Approximation, Unrecycled")
            ax.plot(gauss_hmc_recycled_rmse, label="Gaussian Approximation, Recycled")
            ax.plot(fp_hmc_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
            ax.plot(fp_hmc_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()
            ax.set_yscale("log")
            fig.suptitle("HMC RMSE of Estimated Standard Deviation")
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_sd_rmse.png")

            # Plot temperature schedule
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_hmc_smcs.phi, label="Gaussian Approximation")
            ax.plot(fp_hmc_smcs.phi, linestyle="--", label="Forward Kernel")
            fig.suptitle("HMC Temperature Schedule")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Temperature")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_phi.png")

            # Plot ESS
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_hmc_smcs.ess, label="Gaussian Approximation")
            ax.plot(fp_hmc_smcs.ess, linestyle="--", label="Forward Kernel")
            ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
            fig.suptitle("HMC ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_ess.png")

            # Plot acceptance rate
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_hmc_smcs.acceptance_rate, label="Gaussian Approximation")
            ax.plot(fp_hmc_smcs.acceptance_rate, linestyle="--", label="Forward Kernel")
            fig.suptitle("HMC Acceptance Rate")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Acceptance Rate")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_acceptance_rate.png")
            plt.show()

    if TEST_NUTS:
        if my_rank == 0:
            print("\n\nTesting NUTS")

        forward_kernel = UnadjustedNUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            rng=rng,
        )

        gauss_lkernel = GaussianApproxLKernel(
            target=target, N=N, forward_kernel=forward_kernel, comm=comm
        )

        gauss_nuts_smcs = HMCSMCSampler(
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

        gauss_nuts_smcs.sample()

        if (comm is not None and my_rank == 0) or comm is None:
            print(f"\nFinished sampling in {gauss_nuts_smcs.run_time} seconds")

        forward_kernel = UnadjustedNUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            rng=rng,
        )

        fp_lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

        fp_nuts_smcs = HMCSMCSampler(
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

        fp_nuts_smcs.sample()

        if (comm is not None and my_rank == 0) or comm is None:
            print(f"\nFinished sampling in {fp_nuts_smcs.run_time} seconds")

        if (comm is not None and my_rank == 0) or comm is None:
            ## Create NUTS plots
            # Plot mean estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            if isinstance(ax, np.ndarray):
                ax = ax.flatten()
            else:
                ax = [ax]

            for i in range(num_plots):
                ax[i].plot(
                    gauss_nuts_smcs.mean_estimate[:, i], label="Gaussian Approximation, Unrecycled"
                )
                ax[i].plot(
                    gauss_nuts_smcs.recycled_mean_estimate[:, i],
                    label="Gaussian Approximation, Recycled",
                )
                ax[i].plot(
                    fp_nuts_smcs.mean_estimate[:, i],
                    linestyle="--",
                    label="Forward Kernel, Unrecycled",
                )
                ax[i].plot(
                    fp_nuts_smcs.recycled_mean_estimate[:, i],
                    linestyle="--",
                    label="Forward Kernel, Recycled",
                )
                ax[i].axhline(true_mean[i], linestyle=":", color="black", label="True Mean")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all subplots
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right")

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis("off")

            fig.suptitle("NUTS Mean Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_mean_estimates.png")

            # Calculate RMSE for mean estimates at each iteration
            gauss_nuts_rmse = np.sqrt(
                np.mean((gauss_nuts_smcs.mean_estimate - true_mean) ** 2, axis=1)
            )
            gauss_nuts_recycled_rmse = np.sqrt(
                np.mean((gauss_nuts_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )
            fp_nuts_rmse = np.sqrt(np.mean((fp_nuts_smcs.mean_estimate - true_mean) ** 2, axis=1))
            fp_nuts_recycled_rmse = np.sqrt(
                np.mean((fp_nuts_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
            )

            # Plot RMSE
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))

            ax.plot(gauss_nuts_rmse, label="Gaussian Approximation, Unrecycled")
            ax.plot(gauss_nuts_recycled_rmse, label="Gaussian Approximation, Recycled")
            ax.plot(fp_nuts_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
            ax.plot(fp_nuts_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")

            fig.suptitle("NUTS RMSE of Estimated Mean")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()
            ax.set_yscale("log")

            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_mean_rmse.png")
            # plt.close()

            # Plot standard deviation from variance estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            if isinstance(ax, np.ndarray):
                ax = ax.flatten()
            else:
                ax = [ax]

            for i in range(num_plots):
                ax[i].plot(
                    np.sqrt(gauss_nuts_smcs.variance_estimate[:, i]),
                    label="Gaussian Approximation, Unrecycled",
                )
                ax[i].plot(
                    np.sqrt(gauss_nuts_smcs.recycled_variance_estimate[:, i]),
                    label="Gaussian Approximation, Recycled",
                )
                ax[i].plot(
                    np.sqrt(fp_nuts_smcs.variance_estimate[:, i]),
                    linestyle="--",
                    label="Forward Kernel, Unrecycled",
                )
                ax[i].plot(
                    np.sqrt(fp_nuts_smcs.recycled_variance_estimate[:, i]),
                    linestyle="--",
                    label="Forward Kernel, Recycled",
                )
                ax[i].axhline(true_var[i], linestyle=":", color="black", label="True Variance")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all subplots
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right")

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis("off")

            fig.suptitle("NUTS Standard Deviation Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_sd_estimates.png")

            # Calculate RMSE for standard deviation
            gauss_nuts_rmse = np.sqrt(
                np.mean(
                    (np.sqrt(gauss_nuts_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1
                )
            )
            gauss_nuts_recycled_rmse = np.sqrt(
                np.mean(
                    (np.sqrt(gauss_nuts_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2,
                    axis=1,
                )
            )
            fp_nuts_rmse = np.sqrt(
                np.mean((np.sqrt(fp_nuts_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1)
            )
            fp_nuts_recycled_rmse = np.sqrt(
                np.mean(
                    (np.sqrt(fp_nuts_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2,
                    axis=1,
                )
            )

            # Plot RMSE
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_nuts_rmse, label="Gaussian Approximation, Unrecycled")
            ax.plot(gauss_nuts_recycled_rmse, label="Gaussian Approximation, Recycled")
            ax.plot(fp_nuts_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
            ax.plot(fp_nuts_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            fig.suptitle("NUTS RMSE of Estimated Standard Deviation")
            ax.legend()
            ax.set_yscale("log")

            plt.tight_layout()

            plt.savefig(f"{model_name}_nuts_sd_rmse.png")
            # plt.close()

            # Plot temperature schedule
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_nuts_smcs.phi, label="Gaussian Approximation")
            ax.plot(fp_nuts_smcs.phi, linestyle="--", label="Forward Kernel")
            fig.suptitle("NUTS Temperature Schedule")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Temperature")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_phi.png")

            # Plot ESS
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_nuts_smcs.ess, label="Gaussian Approximation")
            ax.plot(fp_nuts_smcs.ess, linestyle="--", label="Forward Kernel")
            ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
            fig.suptitle("NUTS ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_ess.png")

            # Plot acceptance rate
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_nuts_smcs.acceptance_rate, label="Gaussian Approximation")
            ax.plot(fp_nuts_smcs.acceptance_rate, linestyle="--", label="Forward Kernel")
            fig.suptitle("NUTS Acceptance Rate")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Acceptance Rate")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_acceptance_rate.png")
            plt.show()


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    my_rank = comm.Get_rank()

    main(comm, my_rank)

    MPI.Finalize()
