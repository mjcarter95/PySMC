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
    def __init__(self, dim, q_mean, q_cov, mean1, cov1, alpha, mean2, cov2, beta):
        self.dim = dim  # Dimension of the target
        self.q_mean = q_mean  # Mean of prior distribution
        self.q_cov = q_cov  # Covariance of prior distribution
        self.mean1 = mean1  # Mean of the first Gaussian
        self.cov1 = cov1  # Covariance of the first Gaussian
        self.alpha = alpha  # Weight of the first Gaussian
        self.mean2 = mean2  # Mean of the second Gaussian
        self.cov2 = cov2  # Covariance of the second Gaussian
        self.beta = beta  # Weight of the second Gaussian

        if alpha + beta != 1.0:
            raise ValueError("alpha + beta must be equal to 1.0")

    def logprior(self, x):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.q_mean, cov=self.q_cov)

    def loglikelihood(self, x):
        log_pdf = (
            np.log(self.alpha)
            + AutoStats.multivariate_normal.logpdf(x, mean=self.mean1, cov=self.cov1)
            + np.log(
                1
                + np.exp(
                    np.log(self.beta)
                    + AutoStats.multivariate_normal.logpdf(x, mean=self.mean2, cov=self.cov2)
                    - np.log(self.alpha)
                    - AutoStats.multivariate_normal.logpdf(x, mean=self.mean1, cov=self.cov1)
                )
            )
        )

        return log_pdf

    def logpdf(self, x, phi=1.0):
        return self.logprior(x) + phi * self.loglikelihood(x)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return phi * grad(x)


def plot_samples_gif(dim, samples, filename, target, xlim):
    # Create frames for GIF
    frames = []

    # Plot KDE for dimension 0 at each iteration
    for i in range(samples.shape[0]):
        # Set up the figure and axis
        fig, ax = plt.subplots(figsize=(12, 6 * dim), nrows=dim)

        for d in range(dim):
            # Create the KDE plot for the current iteration
            ax[d].hist(samples[i, :, d].flatten(), bins=50, density=True, color="green")
            if i == 0:
                sns.kdeplot(
                    samples[i, :, d], color="blue", linewidth=2, label="Initialisation", ax=ax[d]
                )
            else:
                sns.kdeplot(
                    samples[i, :, d], color="blue", linewidth=2, label=f"Iteration {i}", ax=ax[d]
                )

            # Set plot labels and title
            ax[d].set_xlabel("Value")
            ax[d].set_ylabel("Density")
            if i == 0:
                ax[d].set_title("Evolution of Dimension 0 - Initialisation")
            else:
                ax[d].set_title(f"Evolution of Dimension 0 - Iteration {i}")

            # Set y and x axis limits
            ax[d].set_ylim(0, 1.0)
            ax[d].set_xlim(-xlim, xlim)

        plt.tight_layout()

        if i == 0 or i == samples.shape[0] - 1:
            plt.savefig(f"{filename}_{i}.png", dpi=300)

        # Convert the plot to a numpy array
        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())

        # Append the current frame
        frames.append(frame)

        plt.close()

    # Save the frames as a GIF
    imageio.mimsave(f"{filename}.gif", frames, duration=500)

    plt.close()


def main():
    N = 4000
    K = 100
    dim = 2
    num_steps = 5
    step_size = 0.2
    verbose = False

    q_mean = np.ones(dim) * 0
    q_cov = np.eye(dim) * 15
    sample_proposal = multivariate_normal(mean=q_mean, cov=q_cov)

    target = Target(
        dim=dim,
        q_mean=q_mean,
        q_cov=q_cov,
        mean1=np.array([-10.0, -6.0]),
        cov1=np.eye(dim),
        alpha=0.3,
        mean2=np.array([10.0, 6.0]),
        cov2=np.eye(dim),
        beta=0.7,
    )

    # Plot the target distribution
    xlim = 20
    fig, ax = plt.subplots()
    x = np.linspace(-xlim, xlim, 100)
    y = np.linspace(-xlim, xlim, 100)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros((100, 100))
    for i in range(100):
        for j in range(100):
            Z[i, j] = np.exp(target.logpdf(np.array([X[i, j], Y[i, j]])))
    ax.contourf(X, Y, Z, 50, cmap="jet")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Target Distribution")
    plt.savefig("multimodal_multivariate_normal.png", dpi=300)
    plt.close()

    tempering = AdaptiveTempering(N=N, target=target, alpha=0.8)
    tempering = None
    lkernel = ForwardLKernel(target=target)
    recycling = ESSRecycling(K=K, target=target)
    momentum_proposal = multivariate_normal(mean=np.zeros(dim), cov=np.eye(dim))
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    forward_kernel = RandomWalkProposal(target=target, cov=0.5)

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

    rw_smcs.sample(save_samples=True)

    plot_samples_gif(dim, rw_smcs.x_saved, "rw_samples", target, xlim)

    # plot rw_smcs.phi as a line plot
    plt.plot(rw_smcs.phi)
    plt.xlabel("Iteration")
    plt.ylabel(r"Temperature ($\phi$)")
    plt.title("Evolution of Temperature")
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

    hmc_smcs.sample(save_samples=True)

    plot_samples_gif(dim, hmc_smcs.x_saved, "hmc_samples", target, xlim)

    # plot hmc_smcs.phi as a line plot
    plt.plot(hmc_smcs.phi)
    plt.xlabel("Iteration")
    plt.ylabel(r"Temperature ($\phi$)")
    plt.title("Evolution of Temperature")
    plt.savefig("hmc_phi.png", dpi=300)
    plt.close()

    print("HMC Mean: ", hmc_smcs.recycled_mean_estimate[-1])
    print("HMC SD: ", hmc_smcs.recycled_variance_estimate[-1])


if __name__ == "__main__":
    main()
