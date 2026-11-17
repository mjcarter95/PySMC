import json
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import multivariate_normal

from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.model.bridgestan import StanModel
from pysmc.proposal.hmc import UnadjustedHMCProposal
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering
from pysmc.tempering.postprocessing import estimate_and_recycle

sns.set_style("whitegrid")

TEST_RW = True
TEST_HMC = False
TEST_NUTS = True
VERBOSE = False


def main():
    rng = np.random.RandomState(10)

    # Sampler configuration
    N = 2**8
    K = 50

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
        model_name=model_name, model_path=str(model_path), data_path=str(model_data_path)
    )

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
    tempering = AdaptiveTempering(N=N, target=target, alpha=0.5)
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
        target=target, step_size=step_size, inverse_mass_matrix=inverse_mass_matrix
    )
    recycling = ESSRecycling(K=K, target=target)

    if TEST_RW:
        print("\nTesting RW")

        forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
            rng=rng,
        )

        lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

        rw_smcs = RWSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=lkernel,
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
        )

        rw_smcs.sample()

        print(f"\nFinished sampling in {rw_smcs.run_time} seconds")

        forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
            accept_reject=True,
            rng=rng,
        )

        lkernel = AsymptoticLKernel(target=target, tempering=tempering)

        tempered_rw_smcs = RWSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=lkernel,
            tempering=tempering,
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
        )

        tempered_rw_smcs.sample(
            save_samples=True,
        )

        tempered_rw_smcs = estimate_and_recycle(target, tempered_rw_smcs)

        print(f"\nFinished sampling in {tempered_rw_smcs.run_time} seconds")

        # Plot log likelihood on a single plot
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(rw_smcs.log_likelihood, label="FP")
        ax.plot(tempered_rw_smcs.log_likelihood, linestyle="--", label="Tempered")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Log Likelihood")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_rw_log_likelihood.png")

        ## Create RW plots
        # Plot mean estimates
        fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        ax = ax.flatten()

        for i in range(num_plots):
            ax[i].plot(rw_smcs.mean_estimate[:, i], label="Unrecycled")
            ax[i].plot(rw_smcs.recycled_mean_estimate[:, i], label="Recycled")
            ax[i].plot(
                tempered_rw_smcs.mean_estimate[:, i], linestyle="--", label="Tempered, Unrecycled"
            )
            ax[i].plot(
                tempered_rw_smcs.recycled_mean_estimate[:, i],
                linestyle="--",
                label="Tempered, Recycled",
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
        rw_rmse = np.sqrt(np.sum((rw_smcs.mean_estimate - true_mean) ** 2, axis=1))
        rw_recycled_rmse = np.sqrt(
            np.sum((rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
        )
        tempered_rw_rmse = np.sqrt(
            np.sum((tempered_rw_smcs.mean_estimate - true_mean) ** 2, axis=1)
        )
        tempered_rw_recycled_rmse = np.sqrt(
            np.sum((tempered_rw_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
        )

        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(rw_rmse, label="Unrecycled")
        ax.plot(rw_recycled_rmse, label="Recycled")
        ax.plot(tempered_rw_rmse, linestyle="--", label="Tempered, Unrecycled")
        ax.plot(tempered_rw_recycled_rmse, linestyle="--", label="Tempered, Recycled")
        ax.set_title("RW RMSE of Estimated Mean")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.legend()
        ax.set_yscale("log")

        plt.tight_layout()
        plt.savefig(f"{model_name}_rw_mean_rmse.png")

        # Plot variance estimates
        fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        ax = ax.flatten()

        for i in range(num_plots):
            ax[i].plot(np.sqrt(rw_smcs.variance_estimate[:, i]), label="Unrecycled")
            ax[i].plot(np.sqrt(rw_smcs.recycled_variance_estimate[:, i]), label="Recycled")
            ax[i].plot(
                np.sqrt(tempered_rw_smcs.variance_estimate[:, i]),
                linestyle="--",
                label="Tempered, Unrecycled",
            )
            ax[i].plot(
                np.sqrt(tempered_rw_smcs.recycled_variance_estimate[:, i]),
                linestyle="--",
                label="Tempered, Recycled",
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
        rw_rmse = np.sqrt(np.sum((np.sqrt(rw_smcs.variance_estimate) - true_var) ** 2, axis=1))
        rw_recycled_rmse = np.sqrt(
            np.sum((np.sqrt(rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1)
        )
        tempered_rw_rmse = np.sqrt(
            np.sum((np.sqrt(tempered_rw_smcs.variance_estimate) - true_var) ** 2, axis=1)
        )
        tempered_rw_recycled_rmse = np.sqrt(
            np.sum((np.sqrt(tempered_rw_smcs.recycled_variance_estimate) - true_var) ** 2, axis=1)
        )

        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(rw_rmse, label="Unrecycled")
        ax.plot(rw_recycled_rmse, label="Recycled")
        ax.plot(tempered_rw_rmse, linestyle="--", label="Tempered, Unrecycled")
        ax.plot(tempered_rw_recycled_rmse, linestyle="--", label="Tempered, Recycled")
        ax.set_title("RW RMSE of Estimated Standard Deviation")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.legend()
        ax.set_yscale("log")

        plt.tight_layout()
        plt.savefig(f"{model_name}_rw_sd_rmse.png")

        # Plot temperature schedule
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(rw_smcs.phi, label="Untempered")
        ax.plot(tempered_rw_smcs.phi, linestyle="--", label="Tempered")
        fig.suptitle("RW Temperature Schedule")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Temperature")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_rw_phi.png")

        # Plot ESS
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(rw_smcs.ess, label="Untempered")
        ax.plot(tempered_rw_smcs.ess, linestyle="--", label="Tempered")
        ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
        fig.suptitle("RW ESS")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("ESS")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_rw_ess.png")

        # Acceptance rate
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(rw_smcs.acceptance_rate, label="Untempered")
        ax.plot(tempered_rw_smcs.acceptance_rate, linestyle="--", label="Tempered")
        fig.suptitle("RW Acceptance Rate")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Acceptance Rate")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_rw_acceptance_rate.png")
        plt.show()

    if TEST_HMC:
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

        lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

        hmc_smcs = HMCSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=lkernel,
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
        )

        hmc_smcs.sample()

        print(f"\nFinished sampling in {hmc_smcs.run_time} seconds")

        forward_kernel = UnadjustedHMCProposal(
            target=target,
            num_steps=num_steps,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            random_num_steps=random_num_steps,
            accept_reject=True,
            rng=rng,
        )

        tempered_hmc_smcs = HMCSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            tempering=tempering,
            lkernel="asymptotic",
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
        )

        tempered_hmc_smcs.sample(
            save_samples=True,
        )

        tempered_hmc_smcs = estimate_and_recycle(target, tempered_hmc_smcs)

        print(f"\nFinished sampling in {tempered_hmc_smcs.run_time} seconds")

        ## Create HMC plots
        # Plot mean estimates
        fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        ax = ax.flatten()

        for i in range(num_plots):
            ax[i].plot(hmc_smcs.mean_estimate[:, i], label="Unrecycled")
            ax[i].plot(hmc_smcs.recycled_mean_estimate[:, i], label="Recycled")
            ax[i].plot(
                tempered_hmc_smcs.mean_estimate[:, i], linestyle="--", label="Tempered, Unrecycled"
            )
            ax[i].plot(
                tempered_hmc_smcs.recycled_mean_estimate[:, i],
                linestyle="--",
                label="Tempered, Recycled",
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
        hmc_rmse = np.sqrt(np.mean((hmc_smcs.mean_estimate - true_mean) ** 2, axis=1))
        hmc_recycled_rmse = np.sqrt(
            np.mean((hmc_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
        )
        tempered_hmc_rmse = np.sqrt(
            np.mean((tempered_hmc_smcs.mean_estimate - true_mean) ** 2, axis=1)
        )
        tempered_hmc_recycled_rmse = np.sqrt(
            np.mean((tempered_hmc_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
        )

        # Plot RMSE of mean estimates
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(hmc_rmse, label="Unrecycled")
        ax.plot(hmc_recycled_rmse, label="Recycled")
        ax.plot(tempered_hmc_rmse, linestyle="--", label="Tempered, Unrecycled")
        ax.plot(tempered_hmc_recycled_rmse, linestyle="--", label="Tempered, Recycled")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.legend()
        ax.set_yscale("log")
        fig.suptitle("HMC RMSE of Estimated Mean")
        plt.tight_layout()
        plt.savefig(f"{model_name}_hmc_mean_rmse.png")

        # Plot standard deviation from variance estimates
        fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        ax = ax.flatten()

        for i in range(num_plots):
            ax[i].plot(np.sqrt(hmc_smcs.variance_estimate[:, i]), label="Unrecycled")
            ax[i].plot(np.sqrt(hmc_smcs.recycled_variance_estimate[:, i]), label="Recycled")
            ax[i].plot(
                np.sqrt(tempered_hmc_smcs.variance_estimate[:, i]),
                linestyle="--",
                label="Tempered, Unrecycled",
            )
            ax[i].plot(
                np.sqrt(tempered_hmc_smcs.recycled_variance_estimate[:, i]),
                linestyle="--",
                label="Tempered, Recycled",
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
        hmc_rmse = np.sqrt(
            np.mean((np.sqrt(hmc_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1)
        )
        hmc_recycled_rmse = np.sqrt(
            np.mean((np.sqrt(hmc_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2, axis=1)
        )
        tempered_hmc_rmse = np.sqrt(
            np.mean((np.sqrt(tempered_hmc_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1)
        )
        tempered_hmc_recycled_rmse = np.sqrt(
            np.mean(
                (np.sqrt(tempered_hmc_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2,
                axis=1,
            )
        )

        # Plot RMSE of variance estimates
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(hmc_rmse, label="Unrecycled")
        ax.plot(hmc_recycled_rmse, label="Recycled")
        ax.plot(tempered_hmc_rmse, linestyle="--", label="Tempered, Unrecycled")
        ax.plot(tempered_hmc_recycled_rmse, linestyle="--", label="Tempered, Recycled")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.legend()
        ax.set_yscale("log")
        fig.suptitle("HMC RMSE of Estimated Standard Deviation")
        plt.tight_layout()
        plt.savefig(f"{model_name}_hmc_sd_rmse.png")

        # Plot temperature schedule
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(hmc_smcs.phi, label="Untempered")
        ax.plot(tempered_hmc_smcs.phi, linestyle="--", label="Tempered")
        fig.suptitle("HMC Temperature Schedule")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Temperature")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_hmc_phi.png")

        # Plot ESS
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(hmc_smcs.ess, label="Untempered")
        ax.plot(tempered_hmc_smcs.ess, linestyle="--", label="Tempered")
        ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
        fig.suptitle("HMC ESS")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("ESS")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_hmc_ess.png")

        # Plot acceptance rate
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(hmc_smcs.acceptance_rate, label="Untempered")
        ax.plot(tempered_hmc_smcs.acceptance_rate, linestyle="--", label="Tempered")
        fig.suptitle("HMC Acceptance Rate")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Acceptance Rate")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_hmc_acceptance_rate.png")
        plt.show()

    if TEST_NUTS:
        print("\n\nTesting NUTS")

        forward_kernel = UnadjustedNUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            rng=rng,
        )

        lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

        nuts_smcs = HMCSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=lkernel,
            recycling=recycling,
            verbose=VERBOSE,
            rng=rng,
        )

        nuts_smcs.sample()

        print(f"\nFinished sampling in {nuts_smcs.run_time} seconds")

        forward_kernel = UnadjustedNUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            accept_reject=True,
            rng=rng,
        )

        lkernel = AsymptoticLKernel(target=target, tempering=tempering)

        tempered_nuts_smcs = HMCSMCSampler(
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
        )

        tempered_nuts_smcs.sample(
            save_samples=True,
        )

        tempered_nuts_smcs = estimate_and_recycle(target, tempered_nuts_smcs)

        print(f"\nFinished sampling in {tempered_nuts_smcs.run_time} seconds")

        ## Create NUTS plots
        # Plot mean estimates
        fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        ax = ax.flatten()

        for i in range(num_plots):
            ax[i].plot(nuts_smcs.mean_estimate[:, i], label="Unrecycled")
            ax[i].plot(nuts_smcs.recycled_mean_estimate[:, i], label="Recycled")
            ax[i].plot(
                tempered_nuts_smcs.mean_estimate[:, i], linestyle="--", label="Tempered, Unrecycled"
            )
            ax[i].plot(
                tempered_nuts_smcs.recycled_mean_estimate[:, i],
                linestyle="--",
                label="Tempered, Recycled",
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
        nuts_rmse = np.sqrt(np.mean((nuts_smcs.mean_estimate - true_mean) ** 2, axis=1))
        nuts_recycled_rmse = np.sqrt(
            np.mean((nuts_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
        )
        tempered_nuts_rmse = np.sqrt(
            np.mean((tempered_nuts_smcs.mean_estimate - true_mean) ** 2, axis=1)
        )
        tempered_nuts_recycled_rmse = np.sqrt(
            np.mean((tempered_nuts_smcs.recycled_mean_estimate - true_mean) ** 2, axis=1)
        )

        # Plot RMSE
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))

        ax.plot(nuts_rmse, label="Unrecycled")
        ax.plot(nuts_recycled_rmse, label="Recycled")
        ax.plot(tempered_nuts_rmse, linestyle="--", label="Tempered, Unrecycled")
        ax.plot(tempered_nuts_recycled_rmse, linestyle="--", label="Tempered, Recycled")

        # fig.suptitle(f"NUTS RMSE of Estimated Mean")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Log MSE")
        ax.legend()
        ax.set_yscale("log")
        plt.tight_layout()
        plt.savefig(f"{model_name}_nuts_mean_rmse.png")
        plt.close()

        # Plot standard deviation from variance estimates
        fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
        ax = ax.flatten()

        for i in range(num_plots):
            ax[i].plot(np.sqrt(nuts_smcs.variance_estimate[:, i]), label="Unrecycled")
            ax[i].plot(np.sqrt(nuts_smcs.recycled_variance_estimate[:, i]), label="Recycled")
            ax[i].plot(
                np.sqrt(tempered_nuts_smcs.variance_estimate[:, i]),
                linestyle="--",
                label="Tempered, Unrecycled",
            )
            ax[i].plot(
                np.sqrt(tempered_nuts_smcs.recycled_variance_estimate[:, i]),
                linestyle="--",
                label="Tempered, Recycled",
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
        nuts_rmse = np.sqrt(
            np.mean((np.sqrt(nuts_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1)
        )
        nuts_recycled_rmse = np.sqrt(
            np.mean(
                (np.sqrt(nuts_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2, axis=1
            )
        )
        tempered_nuts_rmse = np.sqrt(
            np.mean(
                (np.sqrt(tempered_nuts_smcs.variance_estimate) - np.sqrt(true_var)) ** 2, axis=1
            )
        )
        tempered_nuts_recycled_rmse = np.sqrt(
            np.mean(
                (np.sqrt(tempered_nuts_smcs.recycled_variance_estimate) - np.sqrt(true_var)) ** 2,
                axis=1,
            )
        )

        # Plot RMSE
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(nuts_rmse, label="Unrecycled")
        ax.plot(nuts_recycled_rmse, label="Recycled")
        ax.plot(tempered_nuts_rmse, linestyle="--", label="Tempered, Unrecycled")
        ax.plot(tempered_nuts_recycled_rmse, linestyle="--", label="Tempered, Recycled")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.set_yscale("log")
        fig.suptitle("NUTS RMSE of Estimated Standard Deviation")
        ax.legend()

        plt.tight_layout()

        plt.savefig(f"{model_name}_nuts_sd_rmse.png")
        plt.close()

        # Plot temperature schedule
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(nuts_smcs.phi, label="Untempered")
        ax.plot(tempered_nuts_smcs.phi, linestyle="--", label="Tempered")
        fig.suptitle("NUTS Temperature Schedule")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Temperature")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_nuts_phi.png")

        # Plot ESS
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(nuts_smcs.ess, label="Untempered")
        ax.plot(tempered_nuts_smcs.ess, linestyle="--", label="Tempered")
        ax.axhline(N / 2, linestyle=":", color="red", label="ESS = N / 2")
        fig.suptitle("NUTS ESS")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("ESS")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_nuts_ess.png")

        # Plot acceptance rate
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(nuts_smcs.acceptance_rate, label="Untempered")
        ax.plot(tempered_nuts_smcs.acceptance_rate, linestyle="--", label="Tempered")
        fig.suptitle("NUTS Acceptance Rate")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Acceptance Rate")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_nuts_acceptance_rate.png")
        plt.show()


if __name__ == "__main__":
    main()
