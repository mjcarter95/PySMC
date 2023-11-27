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
from pysmc.proposal.adaption.initialisation import guess_initial_hmc_step_size, guess_initial_rw_cov
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.model.bridgestan import StanModel

from mpi4py import MPI

sns.set_style("whitegrid")

TEST_RW = False
TEST_HMC = False
TEST_NUTS = True
VERBOSE = False


def main(comm, my_rank):
    rng = np.random.RandomState(my_rank * 32)

    # Sampler configuration
    N = 2**8
    K = 500

    # Specify model - CHANGE THIS TO CHANGE STAN MODEL
    model_name = "base_nature"

    # Load Stan model
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", "imperial", "base_nature")
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    if not model_path.exists():
        raise FileNotFoundError(f"Stan model {model_name} not found.")

    # Check for data
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    if not model_data_path.exists():
        model_data_path = None

    # # Load ground truth
    # true_mean = []
    # true_var = []
    # ground_truth_path = Path.joinpath(model_dir, f"{model_name}.params")
    # with open(ground_truth_path, "r") as f:
    #     for line in f:
    #         mean = line.split()[1]
    #         variance = line.split()[2]
    #         true_mean.append(float(mean))
    #         true_var.append(float(variance))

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
    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng)
    inverse_mass_matrix = np.diag([0.0273342, 0.00313137, 0.0105705, 0.0074055, 0.00510617, 0.00489297, 0.0269563, 0.0176529, 0.0240335, 0.00962553, 0.0113607, 44.9315, 40.293, 31.4998, 34.934, 0.00825981, 33.8167, 27.2387, 0.038182, 0.0476889, 0.0242763, 0.0352587, 0.0286459, 0.033525, 0.0285356, 0.0809686, 0.0360279, 0.0427643, 0.140441, 0.0451737, 0.148324, 0.150291, 0.181583, 0.169356, 0.169908, 0.184218, 0.13715, 0.160991, 0.161275, 0.0440128, 0.181951, 0.0554539, 0.440866, 0.128622, 0.329116, 0.26025, 0.170986, 0.22642, 0.49602, 0.472482, 0.332566, 0.21801, 0.279246, 0.00525933, 0.117398, 0.0097585, 0.011033, 0.0110884, 0.00967919, 0.0114713, 0.0126046, 0.00954901, 0.0104023, 0.0104531, 0.00947319, 0.0110242])
    mass_matrix = np.linalg.inv(inverse_mass_matrix)
    # print(np.diag(mass_matrix))
    # import sys; sys.exit()
    # inverse_mass_matrix = np.eye(target.dim)
    # mass_matrix = np.eye(target.dim)
    momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=mass_matrix, seed=rng)
    fp_lkernel = ForwardLKernel(target=target, momentum_proposal=momentum_proposal)
    gauss_lkernel = GaussianApproxLKernel(target=target, N=N, comm=comm)
    gauss_lkernel_loo = GaussianApproxLKernel(target=target, N=N, comm=comm, mode='LOO')
    recycling = ESSRecycling(K=K, target=target, comm=comm)

    if TEST_RW:
        if my_rank == 0:
            print("\nTesting RW")

        forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
            rng=rng,
        )

        gauss_rw_smcs = RWSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=gauss_lkernel_loo, # test gaussian l-kernel with Leave-one-out scheme.
            #lkernel=gauss_lkernel,
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
            comm=comm,
        )

        gauss_rw_smcs.sample()

        if my_rank == 0:
            print(f"\nFinished sampling in {gauss_rw_smcs.run_time} seconds")
            print(f"{gauss_rw_smcs.mean_estimate[-1]}")

        forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
            accept_reject=True,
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
            plt.savefig(f"{model_name}_rw_mean_estimates.png")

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
            plt.savefig(f"{model_name}_rw_sd_estimates.png")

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
            plt.savefig(f"{model_name}_rw_sd_rmse.png")

            # Plot temperature schedule
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_smcs.phi, label="Untempered")
            ax.plot(fp_rw_smcs.phi, linestyle="--", label="Tempered")
            fig.suptitle(f"RW Temperature Schedule")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Temperature")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_phi.png")

            # Plot ESS
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_smcs.ess, label="Untempered")
            ax.plot(fp_rw_smcs.ess, linestyle="--", label="Tempered")
            ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
            fig.suptitle(f"RW ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_ess.png")

            # Acceptance rate
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_rw_smcs.acceptance_rate, label="Untempered")
            ax.plot(fp_rw_smcs.acceptance_rate, linestyle="--", label="Tempered")
            fig.suptitle(f"RW Acceptance Rate")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Acceptance Rate")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_acceptance_rate.png")
            plt.show()

    if TEST_HMC:
        if my_rank == 0:
            print("\n\nTesting HMC")

        integrator = LeapfrogIntegrator(target=target, step_size=step_size, comm=comm)
        integrator.step_size = guess_initial_hmc_step_size(target, integrator, step_size=step_size, threshold=0.95, n_leapfrog_steps=5, rng=rng, comm=comm)

        random_num_steps = True

        forward_kernel = HMCProposal(
            target=target,
            num_steps=num_steps,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            random_num_steps=random_num_steps,
            rng=rng,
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

        if my_rank == 0:
            print(f"\nFinished sampling in {gauss_hmc_smcs.run_time} seconds")

        forward_kernel = HMCProposal(
            target=target,
            num_steps=num_steps,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            random_num_steps=random_num_steps,
            rng=rng,
        )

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

        if my_rank == 0:
            print(f"\nFinished sampling in {fp_hmc_smcs.run_time} seconds")
            print(f"{fp_hmc_smcs.mean_estimate[-1]}")

        if (comm is not None and my_rank == 0) or comm is None:
            ## Create HMC plots
            # Plot mean estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            if isinstance(ax, np.ndarray):
                ax = ax.flatten()
            else:
                ax = [ax]

            for i in range(num_plots):
                ax[i].plot(gauss_hmc_smcs.mean_estimate[:, i], label="Gaussian Approximation, Unrecycled")
                ax[i].plot(gauss_hmc_smcs.recycled_mean_estimate[:, i], label="Gaussian Approximation, Recycled")
                ax[i].plot(fp_hmc_smcs.mean_estimate[:, i], linestyle="--", label="Forward Kernel, Unrecycled")
                ax[i].plot(fp_hmc_smcs.recycled_mean_estimate[:, i], linestyle="--", label="Forward Kernel, Recycled")
                ax[i].axhline(true_mean[i], linestyle=":", color="black", label="True Mean")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all subplots
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right")

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis('off')

            fig.suptitle(f"HMC Mean Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_mean_estimates.png")

            # Calculate RMSE of mean estimates
            hmc_rmse = np.sqrt(np.mean((gauss_hmc_smcs.mean_estimate - true_mean) ** 2, axis=1))
            hmc_recycled_rmse = np.sqrt(np.mean((gauss_hmc_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1))
            tempered_hmc_rmse = np.sqrt(np.mean((fp_hmc_smcs.mean_estimate - true_mean) ** 2, axis=1))
            tempered_hmc_recycled_rmse = np.sqrt(np.mean((fp_hmc_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1))

            # Plot RMSE of mean estimates
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(hmc_rmse, label="Gaussian Approximation, Unrecycled")
            ax.plot(hmc_recycled_rmse, label="Gaussian Approximation, Recycled")
            ax.plot(tempered_hmc_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
            ax.plot(tempered_hmc_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()
            fig.suptitle(f"HMC RMSE of Estimated Mean")
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_mean_rmse.png")

            # Plot standard deviation from variance estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            if isinstance(ax, np.ndarray):
                ax = ax.flatten()
            else:
                ax = [ax]

            for i in range(num_plots):
                ax[i].plot(np.sqrt(gauss_hmc_smcs.variance_estimate[:, i]), label="Gaussian Approximation, Unrecycled")
                ax[i].plot(np.sqrt(gauss_hmc_smcs.recycled_variance_estimate[:, i]), label="Gaussian Approximation, Recycled")
                ax[i].plot(np.sqrt(fp_hmc_smcs.variance_estimate[:, i]), linestyle="--", label="Forward Kernel, Unrecycled")
                ax[i].plot(np.sqrt(fp_hmc_smcs.recycled_variance_estimate[:, i]), linestyle="--", label="Forward Kernel, Recycled")
                ax[i].axhline(true_var[i], linestyle=":", color="black", label="True Variance")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all subplots
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right")

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis('off')

            fig.suptitle(f"HMC Standard Deviation Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_sd_estimates.png")

            # Calculate RMSE of variance estimates#
            hmc_rmse = np.sqrt(np.mean((np.sqrt(gauss_hmc_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1))
            hmc_recycled_rmse = np.sqrt(np.mean((np.sqrt(gauss_hmc_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2, axis=1))
            tempered_hmc_rmse = np.sqrt(np.mean((np.sqrt(fp_hmc_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1))
            tempered_hmc_recycled_rmse = np.sqrt(np.mean((np.sqrt(fp_hmc_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2, axis=1))

            # Plot RMSE of variance estimates
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(hmc_rmse, label="Gaussian Approximation, Unrecycled")
            ax.plot(hmc_recycled_rmse, label="Gaussian Approximation, Recycled")
            ax.plot(tempered_hmc_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
            ax.plot(tempered_hmc_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("RMSE")
            ax.legend()
            fig.suptitle(f"HMC RMSE of Estimated Standard Deviation")
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_sd_rmse.png")

            # Plot temperature schedule
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_hmc_smcs.phi, label="Untempered")
            ax.plot(fp_hmc_smcs.phi, linestyle="--", label="Tempered")
            fig.suptitle(f"HMC Temperature Schedule")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Temperature")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_phi.png")

            # Plot ESS
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_hmc_smcs.ess, label="Untempered")
            ax.plot(fp_hmc_smcs.ess, linestyle="--", label="Tempered")
            ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
            fig.suptitle(f"HMC ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_ess.png")

            # Plot acceptance rate
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(gauss_hmc_smcs.acceptance_rate, label="Untempered")
            ax.plot(fp_hmc_smcs.acceptance_rate, linestyle="--", label="Tempered")
            fig.suptitle(f"HMC Acceptance Rate")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Acceptance Rate")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_acceptance_rate.png")
            plt.show()

    if TEST_NUTS:
        if my_rank == 0:
            print("\n\nTesting NUTS")

        integrator = LeapfrogIntegrator(target=target, step_size=step_size, comm=comm)
        # integrator.step_size = guess_initial_hmc_step_size(target, integrator, step_size=step_size, threshold=0.95, n_leapfrog_steps=5, rng=rng, comm=comm)
        forward_kernel = NUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            inverse_mass_matrix=inverse_mass_matrix,
            integrator=integrator,
            accept_reject=True,
            rng=rng,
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

        # gauss_nuts_smcs.sample()

        if my_rank == 0:
            print(f"\nFinished sampling in {gauss_nuts_smcs.run_time} seconds")

        forward_kernel = NUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            rng=rng,
        )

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

        if my_rank == 0:
            print(f"\nFinished sampling in {fp_nuts_smcs.run_time} seconds")
            np.savetxt(f"{model_name}_nuts_mean_estimate.txt", fp_nuts_smcs.mean_estimate)

        # if my_rank == 0:
        #     ## Create NUTS plots
        #     # Plot mean estimates
        #     fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        #     if isinstance(ax, np.ndarray):
        #         ax = ax.flatten()
        #     else:
        #         ax = [ax]

        #     for i in range(num_plots):
        #         ax[i].plot(gauss_nuts_smcs.mean_estimate[:, i], label="Gaussian Approximation, Unrecycled")
        #         ax[i].plot(gauss_nuts_smcs.recycled_mean_estimate[:, i], label="Gaussian Approximation, Recycled")
        #         ax[i].plot(fp_nuts_smcs.mean_estimate[:, i], linestyle="--", label="Forward Kernel, Unrecycled")
        #         ax[i].plot(fp_nuts_smcs.recycled_mean_estimate[:, i], linestyle="--", label="Forward Kernel, Recycled")
        #         ax[i].axhline(true_mean[i], linestyle=":", color="black", label="True Mean")
        #         ax[i].set_title(target.param_names[i])

        #     # Create a single legend for all subplots
        #     handles, labels = ax[0].get_legend_handles_labels()
        #     fig.legend(handles, labels, loc="upper right")

        #     # Hide empty subplots
        #     for i in range(num_plots, num_rows * num_cols):
        #         ax[i].axis('off')

        #     fig.suptitle(f"NUTS Mean Estimates")

        #     plt.tight_layout()
        #     plt.savefig(f"{model_name}_nuts_mean_estimates.png")

        #     # Calculate RMSE for mean estimates at each iteration
        #     nuts_rmse = np.sqrt(np.mean((gauss_nuts_smcs.mean_estimate - true_mean) ** 2, axis=1))
        #     nuts_recycled_rmse = np.sqrt(np.mean((gauss_nuts_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1))
        #     tempered_nuts_rmse = np.sqrt(np.mean((fp_nuts_smcs.mean_estimate - true_mean) ** 2, axis=1))
        #     tempered_nuts_recycled_rmse = np.sqrt(np.mean((fp_nuts_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1))

        #     # Plot RMSE
        #     fig, ax = plt.subplots(1, 1, figsize=(10, 5))

        #     ax.plot(nuts_rmse, label="Gaussian Approximation, Unrecycled")
        #     ax.plot(nuts_recycled_rmse, label="Gaussian Approximation, Recycled")
        #     ax.plot(tempered_nuts_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
        #     ax.plot(tempered_nuts_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")

        #     fig.suptitle(f"NUTS RMSE of Estimated Mean")
        #     ax.set_xlabel("Iteration")
        #     ax.set_ylabel("RMSE")
        #     ax.legend()

        #     plt.tight_layout()
        #     plt.savefig(f"{model_name}_nuts_mean_rmse.png")
        #     # plt.close()

        #     # Plot standard deviation from variance estimates
        #     fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        #     if isinstance(ax, np.ndarray):
        #         ax = ax.flatten()
        #     else:
        #         ax = [ax]

        #     for i in range(num_plots):
        #         ax[i].plot(np.sqrt(gauss_nuts_smcs.variance_estimate[:, i]), label="Gaussian Approximation, Unrecycled")
        #         ax[i].plot(np.sqrt(gauss_nuts_smcs.recycled_variance_estimate[:, i]), label="Gaussian Approximation, Recycled")
        #         ax[i].plot(np.sqrt(fp_nuts_smcs.variance_estimate[:, i]), linestyle="--", label="Forward Kernel, Unrecycled")
        #         ax[i].plot(np.sqrt(fp_nuts_smcs.recycled_variance_estimate[:, i]), linestyle="--", label="Forward Kernel, Recycled")
        #         ax[i].axhline(true_var[i], linestyle=":", color="black", label="True Variance")
        #         ax[i].set_title(target.param_names[i])

        #     # Create a single legend for all subplots
        #     handles, labels = ax[0].get_legend_handles_labels()
        #     fig.legend(handles, labels, loc="upper right")

        #     # Hide empty subplots
        #     for i in range(num_plots, num_rows * num_cols):
        #         ax[i].axis('off')

        #     fig.suptitle(f"NUTS Standard Deviation Estimates")

        #     plt.tight_layout()
        #     plt.savefig(f"{model_name}_nuts_sd_estimates.png")

        #     # Calculate RMSE for standard deviation
        #     nuts_rmse = np.sqrt(np.mean((np.sqrt(gauss_nuts_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1))
        #     nuts_recycled_rmse = np.sqrt(np.mean((np.sqrt(gauss_nuts_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2, axis=1))
        #     tempered_nuts_rmse = np.sqrt(np.mean((np.sqrt(fp_nuts_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1))
        #     tempered_nuts_recycled_rmse = np.sqrt(np.mean((np.sqrt(fp_nuts_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2, axis=1))

        #     # Plot RMSE
        #     fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        #     ax.plot(nuts_rmse, label="Gaussian Approximation, Unrecycled")
        #     ax.plot(nuts_recycled_rmse, label="Gaussian Approximation, Recycled")
        #     ax.plot(tempered_nuts_rmse, linestyle="--", label="Forward Kernel, Unrecycled")
        #     ax.plot(tempered_nuts_recycled_rmse, linestyle="--", label="Forward Kernel, Recycled")
        #     ax.set_xlabel("Iteration")
        #     ax.set_ylabel("RMSE")
        #     fig.suptitle(f"NUTS RMSE of Estimated Standard Deviation")
        #     ax.legend()

        #     plt.tight_layout()

        #     plt.savefig(f"{model_name}_nuts_sd_rmse.png")
        #     # plt.close()

        #     # Plot temperature schedule
        #     fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        #     ax.plot(gauss_nuts_smcs.phi, label="Untempered")
        #     ax.plot(fp_nuts_smcs.phi, linestyle="--", label="Tempered")
        #     fig.suptitle(f"NUTS Temperature Schedule")
        #     ax.set_xlabel("Iteration")
        #     ax.set_ylabel("Temperature")
        #     ax.legend()
        #     plt.tight_layout()
        #     plt.savefig(f"{model_name}_nuts_phi.png")

        #     # Plot ESS
        #     fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        #     ax.plot(gauss_nuts_smcs.ess, label="Untempered")
        #     ax.plot(fp_nuts_smcs.ess, linestyle="--", label="Tempered")
        #     ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
        #     fig.suptitle(f"NUTS ESS")
        #     ax.set_xlabel("Iteration")
        #     ax.set_ylabel("ESS")
        #     ax.legend()
        #     plt.tight_layout()
        #     plt.savefig(f"{model_name}_nuts_ess.png")

        #     # Plot acceptance rate
        #     fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        #     ax.plot(gauss_nuts_smcs.acceptance_rate, label="Untempered")
        #     ax.plot(fp_nuts_smcs.acceptance_rate, linestyle="--", label="Tempered")
        #     fig.suptitle(f"NUTS Acceptance Rate")
        #     ax.set_xlabel("Iteration")
        #     ax.set_ylabel("Acceptance Rate")
        #     ax.legend()
        #     plt.tight_layout()
        #     plt.savefig(f"{model_name}_nuts_acceptance_rate.png")
        #     plt.show()


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    my_rank = comm.Get_rank()

    main(comm, my_rank)

    MPI.Finalize()