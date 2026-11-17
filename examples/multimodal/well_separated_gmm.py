import autograd.numpy as np
import imageio
import matplotlib.pyplot as plt
import seaborn as sns
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
from scipy.stats import multivariate_normal

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.hmc import UnadjustedHMCProposal
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering

sns.set_style("whitegrid")


class Target:
    def __init__(self, dim, q_mean, q_cov):
        self.dim = dim  # Dimension of the target
        self.q_mean = q_mean  # Mean of the proposal distribution
        self.q_cov = q_cov  # Covariance of the proposal distribution

        # Define the parameters of the GMM
        self.num_modes = 5
        self.means = np.array([[0, 0], [8, 8], [-8, 8], [8, -8], [-8, -8]])
        self.covs = np.array([[[1, 0], [0, 1]]] * self.num_modes)
        self.weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        # self.weights = np.array([0.4, 0.1, 0.1, 0.2, 0.2])

    def logprior(self, x):
        # num_modes = 3
        # means = np.array([[0,0], [5,5], [-3,-3]])
        # covs = np.array([[[1, 0], [0, 1]]] * self.num_modes)
        # weights = np.array([0.3, 0.4, 0.3])  # Weighting for each mode

        # prior = np.sum(
        #     [weights[i] * AutoStats.multivariate_normal.pdf(x, mean=means[i], cov=covs[i]) for i in range(num_modes)]
        # )

        # return np.log(prior)
        # return np.log(AutoStats.multivariate_normal.pdf(x, mean=self.q_mean, cov=self.q_cov)
        return 0

    def loglikelihood(self, x, phi=1.0):
        log_prob = np.array(
            [
                np.log(self.weights[j])
                + phi
                * AutoStats.multivariate_normal.logpdf(x, mean=self.means[j], cov=self.covs[j])
                for j in range(len(self.weights))
            ]
        )
        logpdf = np.log(
            np.sum(np.exp(log_prob), axis=0)
        )  # Log-sum-exp trick for numerical stability
        return logpdf

    def logpdf(self, x, phi=1.0):
        # Compute the logarithm of the target density
        return self.logprior(x) + self.loglikelihood(x, phi=phi)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return phi * grad(x)


def main():
    N = 2000
    K = 25
    dim = 2
    num_steps = 5
    step_size = 0.2
    verbose = False

    q_mean = np.ones(dim) * 0
    q_cov = np.eye(dim) * 10
    sample_proposal = multivariate_normal(mean=q_mean, cov=q_cov)

    target = Target(
        dim=dim,
        q_mean=q_mean,
        q_cov=q_cov,
    )

    tempering = AdaptiveTempering(N=N, target=target, alpha=0.8)
    # tempering = None
    lkernel = ForwardLKernel(target=target)
    recycling = ESSRecycling(K=K, target=target)
    momentum_proposal = multivariate_normal(mean=np.zeros(dim), cov=np.eye(dim))
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    forward_kernel = RandomWalkProposal(
        target=target,
        cov=1.0,
    )

    rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        tempering=tempering,
        lkernel=None,
        recycling=recycling,
        verbose=verbose,
        seed=0,
    )

    np.random.seed(0)

    rw_smcs.sample(save_samples=True)

    # Count the number of samples that lie within each mode using the mean
    counts = np.zeros(target.num_modes)
    for i in range(target.num_modes):
        counts[i] = np.sum(
            np.all(
                np.abs(rw_smcs.x_saved[-1, :, :] - target.means[i, :])
                < 2 * np.sqrt(np.diag(target.covs[i, :])),
                axis=1,
            )
        )
    print(counts)

    # Plot the target distribution
    xlim = 15

    # Set the range of x and y coordinates
    x_range = np.linspace(-xlim, xlim, 100)
    y_range = np.linspace(-xlim, xlim, 100)

    # Create a grid of x and y values
    X, Y = np.meshgrid(x_range, y_range)
    XY = np.column_stack([X.flatten(), Y.flatten()])

    # Plot contour map of the target distribution for each iteration in rw_smcs.x_saved
    # save to plots directory then create a gif using imageio
    for i in range(rw_smcs.x_saved.shape[0]):
        # Compute the log-likelihood values for each (x, y) pair
        if i == 0:
            log_likelihoods = target.logpdf(XY, phi=0.0).reshape(X.shape)
        else:
            log_likelihoods = target.logpdf(XY, phi=rw_smcs.phi[i - 1]).reshape(X.shape)

        fig, ax = plt.subplots()
        contour = ax.contourf(X, Y, np.exp(log_likelihoods), levels=20, cmap="jet")
        cbar = plt.colorbar(contour)
        cbar.set_label("Likelihood")

        if i > 0 and rw_smcs.resampled[i - 1]:
            ax.scatter(
                rw_smcs.x_saved[i, :, 0], rw_smcs.x_saved[i, :, 1], color="r", alpha=0.75, s=2
            )
        else:
            ax.scatter(
                rw_smcs.x_saved[i, :, 0], rw_smcs.x_saved[i, :, 1], color="k", alpha=0.75, s=2
            )

        if i == 0:
            ax.set_title("Initialisation")
        else:
            ess = (rw_smcs.ess / rw_smcs.N) * 100
            ax.set_title(
                f"Iteration {i - 1}, acceptance rate: {rw_smcs.acceptance_rate[i - 1] * 100:.2f}%, ESS: {ess[i - 1]:.2f}%"
            )

        ax.title.set_fontsize(10)

        if tempering:
            subtitle = f"Target Distribution with Adaptive Tempering with alpha={tempering.alpha}"
        else:
            subtitle = "Target Distribution"

        ax.text(
            0.5, 1.08, subtitle, horizontalalignment="center", fontsize=10, transform=ax.transAxes
        )

        # Set axis labels
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        if tempering:
            plt.savefig(f"plots/tempered/tempered_rw_well_separated_gmm_{i}.png", dpi=300)
        else:
            plt.savefig(f"plots/untempered/rw_well_separated_gmm_{i}.png", dpi=300)
        plt.close()

    # create gif
    if tempering:
        images = []
        for i in range(rw_smcs.x_saved.shape[0]):
            images.append(imageio.imread(f"plots/tempered/tempered_rw_well_separated_gmm_{i}.png"))
        imageio.mimsave("tempered_rw_well_separated_gmm.gif", images, duration=2000)
    else:
        images = []
        for i in range(rw_smcs.x_saved.shape[0]):
            images.append(imageio.imread(f"plots/untempered/rw_well_separated_gmm_{i}.png"))
        imageio.mimsave("rw_well_separated_gmm.gif", images, duration=2000)

    # plot rw_smcs.ess as a line plot
    plt.plot(rw_smcs.ess / rw_smcs.N)
    plt.xlabel("Iteration")
    plt.ylabel("ESS")
    plt.title("Evolution of ESS")
    if tempering:
        plt.savefig("tempered_rw_ess.png", dpi=300)
    else:
        plt.savefig("rw_ess.png", dpi=300)
    plt.close()

    # plot rw_smcs.phi as a line plot
    plt.plot(rw_smcs.phi)
    plt.xlabel("Iteration")
    plt.ylabel(r"Temperature ($\phi$)")
    plt.title("Evolution of Temperature")
    if tempering:
        plt.savefig("tempered_rw_phi.png", dpi=300)
    else:
        plt.savefig("rw_phi.png", dpi=300)
    plt.close()

    print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
    print("RW SD: ", rw_smcs.recycled_variance_estimate[-1])

    forward_kernel = UnadjustedHMCProposal(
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
        tempering=tempering,
        lkernel=lkernel,
        recycling=recycling,
        verbose=verbose,
        seed=0,
    )

    np.random.seed(0)

    hmc_smcs.sample(save_samples=True)

    # Count the number of samples that lie within each mode using the mean
    counts = np.zeros(target.num_modes)
    for i in range(target.num_modes):
        counts[i] = np.sum(
            np.all(
                np.abs(hmc_smcs.x_saved[-1, :, :] - target.means[i, :])
                < 2 * np.sqrt(np.diag(target.covs[i, :])),
                axis=1,
            )
        )
    print(counts)

    # Plot the target distribution
    xlim = 15

    # Set the range of x and y coordinates
    x_range = np.linspace(-xlim, xlim, 100)
    y_range = np.linspace(-xlim, xlim, 100)

    # Create a grid of x and y values
    X, Y = np.meshgrid(x_range, y_range)
    XY = np.column_stack([X.flatten(), Y.flatten()])

    # Plot contour map of the target distribution for each iteration in rw_smcs.x_saved
    # save to plots directory then create a gif using imageio
    for i in range(hmc_smcs.x_saved.shape[0]):
        # Compute the log-likelihood values for each (x, y) pair
        if i == 0:
            log_likelihoods = target.logpdf(XY, phi=0.0).reshape(X.shape)
        else:
            log_likelihoods = target.logpdf(XY, phi=hmc_smcs.phi[i - 1]).reshape(X.shape)

        fig, ax = plt.subplots()
        contour = ax.contourf(X, Y, np.exp(log_likelihoods), levels=20, cmap="jet")
        cbar = plt.colorbar(contour)
        cbar.set_label("Likelihood")

        if i > 0 and hmc_smcs.resampled[i - 1]:
            ax.scatter(
                hmc_smcs.x_saved[i, :, 0], hmc_smcs.x_saved[i, :, 1], color="r", alpha=0.75, s=2
            )
        else:
            ax.scatter(
                hmc_smcs.x_saved[i, :, 0], hmc_smcs.x_saved[i, :, 1], color="k", alpha=0.75, s=2
            )

        if i == 0:
            ax.set_title("Initialisation")
        else:
            ess = (hmc_smcs.ess / hmc_smcs.N) * 100
            ax.set_title(
                f"Iteration {i - 1}, acceptance rate: {hmc_smcs.acceptance_rate[i - 1] * 100:.2f}%, ESS: {ess[i - 1]:.2f}%"
            )

        ax.title.set_fontsize(10)

        if tempering:
            subtitle = f"Target Distribution with Adaptive Tempering with alpha={tempering.alpha}"
        else:
            subtitle = "Target Distribution"

        ax.text(
            0.5, 1.08, subtitle, horizontalalignment="center", fontsize=10, transform=ax.transAxes
        )

        # Set axis labels
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        if tempering:
            plt.savefig(f"plots/tempered/tempered_hmc_well_separated_gmm_{i}.png", dpi=300)
        else:
            plt.savefig(f"plots/untempered/hmc_well_separated_gmm_{i}.png", dpi=300)
        plt.close()

    # create gif
    if tempering:
        images = []
        for i in range(hmc_smcs.x_saved.shape[0]):
            images.append(imageio.imread(f"plots/tempered/tempered_hmc_well_separated_gmm_{i}.png"))
        imageio.mimsave("tempered_hmc_well_separated_gmm.gif", images, duration=2000)
    else:
        images = []
        for i in range(hmc_smcs.x_saved.shape[0]):
            images.append(imageio.imread(f"plots/untempered/hmc_well_separated_gmm_{i}.png"))
        imageio.mimsave("hmc_well_separated_gmm.gif", images, duration=2000)


if __name__ == "__main__":
    main()
