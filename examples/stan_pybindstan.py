import json
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
from pybindstan.model import Model
from scipy.stats import multivariate_normal

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.bnc import BNCRecycling
from pysmc.recycling.cess import CESSRecycling
from pysmc.recycling.ess import ESSRecycling
from pysmc.recycling.nc import NCRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering
from pysmc.tempering.linear_tempering import LinearTempering
from pysmc.momentum_distribution import MomentumDistribution
from pysmc.proposal.adapt.diagonalmm import DiagonalMMAdaption

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False
    comm = None

sns.set_style("whitegrid")

TEST_RW = False
TEST_HMC = True
TEST_NUTS = False
RAND_SEED = None
VERBOSE = False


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


def main():
    # Sampler configuration
    N = 2**8
    K = 50
    
    # Specify model - CHANGE THIS TO CHANGE STAN MODEL
    model_name = "normal_5d"

    # Load Stan model
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", model_name)
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    if model_path.exists():
        with open(model_path, "r") as f:
            stan_code = f.read()
    else:
        raise FileNotFoundError(f"Stan model {model_name} not found.")

    # Check for data
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    if model_data_path.exists():
        with open(model_data_path, "r") as f:
            data = json.load(f)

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
        step_size = 0.1

    if model_config is not None and "rw_cov" in model_config.keys():
        rw_cov = model_config["rw_cov"]
    else:
        rw_cov = 1.0

    if mpi4py_installed:
        comm = MPI.COMM_WORLD
    else:
        comm = None

    if comm is None or (comm is not None and comm.rank == 0):
        target = StanModel(model_name=args.model, stan_code=stan_code, data=data)
        print("done")

    if comm is not None:
        comm.barrier()
        target = StanModel(model_name=args.model, stan_code=stan_code, data=data)

    if comm is not None and comm.rank == 0:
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
    # tempering = AdaptiveTempering(N=N, target=target, alpha=0.5, comm=comm)
    tempering = LinearTempering()
    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    lkernel = ForwardLKernel(target=target, momentum_proposal=momentum_proposal)
    # lkernel = GaussianApproxLKernel(N=N, target=target, comm=comm)
    recycling = CESSRecycling(K=K, target=target, comm=comm)
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    if TEST_RW:
        if comm is None or (comm is not None and comm.rank == 0):
            print("\nTesting RW")

        forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
        )

        rw_smcs = RWSMCSampler(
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

        rw_smcs.sample()

        if comm is None or (comm is not None and comm.rank == 0):
            print(f"\nFinished sampling in {rw_smcs.run_time} seconds")

        forward_kernel = RandomWalkProposal(
            target=target,
            cov=rw_cov,
            accept_reject=True,
        )

        tempered_rw_smcs = RWSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            tempering=tempering,
            lkernel="asymptotic",
            recycling=recycling,
            verbose=VERBOSE,
            seed=RAND_SEED,
            comm=comm,
        )

        tempered_rw_smcs.sample()

        if comm is None or (comm is not None and comm.rank == 0):
            print(f"\nFinished sampling in {tempered_rw_smcs.run_time} seconds")

        if (comm is not None and comm.rank == 0) or comm is None:
            ## Create RW plots
            # Plot mean estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            ax = ax.flatten()

            for i in range(num_plots):
                ax[i].plot(rw_smcs.mean_estimate[:, i], label="Unrecycled")
                ax[i].plot(rw_smcs.recycled_mean_estimate[:, i], label="Recycled")
                ax[i].plot(tempered_rw_smcs.mean_estimate[:, i], linestyle="--", label="Tempered, Unrecycled")
                ax[i].plot(tempered_rw_smcs.recycled_mean_estimate[:, i], linestyle="--", label="Tempered, Recycled")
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

            # Plot variance estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            ax = ax.flatten()

            for i in range(num_plots):
                ax[i].plot(np.sqrt(rw_smcs.variance_estimate[:, i]), label="Unrecycled")
                ax[i].plot(np.sqrt(rw_smcs.recycled_variance_estimate[:, i]), label="Recycled")
                ax[i].plot(np.sqrt(tempered_rw_smcs.variance_estimate[:, i]), linestyle="--", label="Tempered, Unrecycled")
                ax[i].plot(np.sqrt(tempered_rw_smcs.recycled_variance_estimate[:, i]), linestyle="--", label="Tempered, Recycled")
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
            plt.savefig(f"{model_name}_rw_var_estimates.png")

            # Plot temperature schedule
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(rw_smcs.phi, label="Untempered")
            ax.plot(tempered_rw_smcs.phi, linestyle="--", label="Tempered")
            fig.suptitle(f"RW Temperature Schedule")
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
            fig.suptitle(f"RW ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_ess.png")

            # Acceptance rate
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(rw_smcs.acceptance_rate, label="Untempered")
            ax.plot(tempered_rw_smcs.acceptance_rate, linestyle="--", label="Tempered")
            fig.suptitle(f"RW Acceptance Rate")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Acceptance Rate")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_rw_acceptance_rate.png")
            plt.show()

    if TEST_HMC:
        if comm is None or (comm is not None and comm.rank == 0):
            print("\n\nTesting HMC")

        forward_kernel = HMCProposal(
            target=target,
            num_steps=num_steps,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
        )

        hmc_smcs = HMCSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=lkernel,
            recycling=recycling,
            verbose=VERBOSE,
            seed=RAND_SEED,
            comm=comm,
        )

        hmc_smcs.sample()

        if comm is None or (comm is not None and comm.rank == 0):
            print(f"\nFinished sampling in {hmc_smcs.run_time} seconds")

        forward_kernel = HMCProposal(
            target=target,
            num_steps=num_steps,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            accept_reject=True,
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
            seed=RAND_SEED,
            comm=comm,
        )

        tempered_hmc_smcs.sample()

        if comm is None or (comm is not None and comm.rank == 0):
            print(f"\nFinished sampling in {tempered_hmc_smcs.run_time} seconds")

        if (comm is not None and comm.rank == 0) or comm is None:
            ## Create HMC plots
            # Plot mean estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            ax = ax.flatten()

            for i in range(num_plots):
                ax[i].plot(hmc_smcs.mean_estimate[:, i], label="Unrecycled")
                ax[i].plot(hmc_smcs.recycled_mean_estimate[:, i], label="Recycled")
                ax[i].plot(tempered_hmc_smcs.mean_estimate[:, i], linestyle="--", label="Tempered, Unrecycled")
                ax[i].plot(tempered_hmc_smcs.recycled_mean_estimate[:, i], linestyle="--", label="Tempered, Recycled")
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

            # Plot standard deviation from variance estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            ax = ax.flatten()

            for i in range(num_plots):
                ax[i].plot(np.sqrt(hmc_smcs.variance_estimate[:, i]), label="Unrecycled")
                ax[i].plot(np.sqrt(hmc_smcs.recycled_variance_estimate[:, i]), label="Recycled")
                ax[i].plot(np.sqrt(tempered_hmc_smcs.variance_estimate[:, i]), linestyle="--", label="Tempered, Unrecycled")
                ax[i].plot(np.sqrt(tempered_hmc_smcs.recycled_variance_estimate[:, i]), linestyle="--", label="Tempered, Recycled")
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
            plt.savefig(f"{model_name}_hmc_variance_estimates.png")

            # Plot temperature schedule
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(hmc_smcs.phi, label="Untempered")
            ax.plot(tempered_hmc_smcs.phi, linestyle="--", label="Tempered")
            fig.suptitle(f"HMC Temperature Schedule")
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
            fig.suptitle(f"HMC ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_ess.png")

            # Plot acceptance rate
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(hmc_smcs.acceptance_rate, label="Untempered")
            ax.plot(tempered_hmc_smcs.acceptance_rate, linestyle="--", label="Tempered")
            fig.suptitle(f"HMC Acceptance Rate")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Acceptance Rate")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_hmc_acceptance_rate.png")
            plt.show()

    if TEST_NUTS:
        if comm is None or (comm is not None and comm.rank == 0):
            print("\n\nTesting NUTS")

        forward_kernel = NUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
        )

        nuts_smcs = HMCSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            lkernel=lkernel,
            recycling=recycling,
            verbose=VERBOSE,
            seed=RAND_SEED,
            comm=comm,
        )

        # nuts_smcs.sample()

        # if comm is None or (comm is not None and comm.rank == 0):
        #     print(f"\nFinished sampling in {nuts_smcs.run_time} seconds")

        forward_kernel = NUTSProposal(
            target=target,
            momentum_proposal=momentum_proposal,
            integrator=integrator,
            accept_reject=True,
        )

        tempered_nuts_smcs = HMCSMCSampler(
            K=K,
            N=N,
            target=target,
            forward_kernel=forward_kernel,
            sample_proposal=sample_proposal,
            tempering=tempering,
            lkernel="asymptotic",
            recycling=recycling,
            verbose=VERBOSE,
            seed=RAND_SEED,
            comm=comm,
        )

        tempered_nuts_smcs.sample()

        if comm is None or (comm is not None and comm.rank == 0):
            print(f"\nFinished sampling in {tempered_nuts_smcs.run_time} seconds")

        if (comm is not None and comm.rank == 0) or comm is None:
            ## Create NUTS plots
            # Plot mean estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            ax = ax.flatten()

            for i in range(num_plots):
                ax[i].plot(nuts_smcs.mean_estimate[:, i], label="Unrecycled")
                ax[i].plot(nuts_smcs.recycled_mean_estimate[:, i], label="Recycled")
                ax[i].plot(tempered_nuts_smcs.mean_estimate[:, i], linestyle="--", label="Tempered, Unrecycled")
                ax[i].plot(tempered_nuts_smcs.recycled_mean_estimate[:, i], linestyle="--", label="Tempered, Recycled")
                ax[i].axhline(true_mean[i], linestyle=":", color="black", label="True Mean")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all subplots
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right")

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis('off')

            fig.suptitle(f"NUTS Mean Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_mean_estimates.png")

            # Plot standard deviation from variance estimates
            fig, ax = plt.subplots(num_rows, num_cols, figsize=(10, 10))
            ax = ax.flatten()

            for i in range(num_plots):
                ax[i].plot(np.sqrt(nuts_smcs.variance_estimate[:, i]), label="Unrecycled")
                ax[i].plot(np.sqrt(nuts_smcs.recycled_variance_estimate[:, i]), label="Recycled")
                ax[i].plot(np.sqrt(tempered_nuts_smcs.variance_estimate[:, i]), linestyle="--", label="Tempered, Unrecycled")
                ax[i].plot(np.sqrt(tempered_nuts_smcs.recycled_variance_estimate[:, i]), linestyle="--", label="Tempered, Recycled")
                ax[i].axhline(true_var[i], linestyle=":", color="black", label="True Variance")
                ax[i].set_title(target.param_names[i])

            # Create a single legend for all subplots
            handles, labels = ax[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper right")

            # Hide empty subplots
            for i in range(num_plots, num_rows * num_cols):
                ax[i].axis('off')

            fig.suptitle(f"NUTS Standard Deviation Estimates")

            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_variance_estimates.png")

            # Plot temperature schedule
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(nuts_smcs.phi, label="Untempered")
            ax.plot(tempered_nuts_smcs.phi, linestyle="--", label="Tempered")
            fig.suptitle(f"NUTS Temperature Schedule")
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
            fig.suptitle(f"NUTS ESS")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("ESS")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_ess.png")

            # Plot acceptance rate
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(nuts_smcs.acceptance_rate, label="Untempered")
            ax.plot(tempered_nuts_smcs.acceptance_rate, linestyle="--", label="Tempered")
            fig.suptitle(f"NUTS Acceptance Rate")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Acceptance Rate")
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{model_name}_nuts_acceptance_rate.png")
            plt.show()

    if comm is not None:
        MPI.Finalize()


if __name__ == "__main__":
    main()
