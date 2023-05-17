import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import imageio

from scipy.stats import multivariate_normal
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.proposal.hmc import HMCProposal
from pysmc.integrator.leapfrog import LeapfrogIntegrator

sns.set_style("whitegrid")


class Target():
    def __init__(self, mean1, cov1, alpha, mean2, cov2, beta):
        self.mean1 = mean1
        self.cov1 = cov1
        self.alpha = alpha
        self.mean2 = mean2
        self.cov2 = cov2
        self.beta = beta

        if alpha + beta != 1.0:
            raise ValueError("alpha + beta must be equal to 1.0")

    def logpdf(self, x):
        log_pdf = (
            np.log(self.alpha)
            + AutoStats.multivariate_normal.logpdf(x, mean=self.mean1, cov=self.cov1)
            + np.log(1 + np.exp(
                np.log(self.beta)
                + AutoStats.multivariate_normal.logpdf(x, mean=self.mean2, cov=self.cov2)
                - np.log(self.alpha)
                - AutoStats.multivariate_normal.logpdf(x, mean=self.mean1, cov=self.cov1)
            ))
        )

        return log_pdf

    def logpdfgrad(self, x):
        grad = egrad(self.logpdf)
        return grad(x)

def plot_samples_gif(samples, filename):
    # Set up the figure and axis
    fig, ax = plt.subplots()

    # Create frames for GIF
    frames = []

    # Plot KDE for dimension 0 at each iteration
    for i in range(samples.shape[0]):
        # Clear the axis for each iteration
        ax.clear()

        # Create the KDE plot for the current iteration
        plt.hist(samples[i, :, 0].flatten(), bins=50, density=True, color="green")
        sns.kdeplot(samples[i, :, 0], color="blue", linewidth=2, label=f"Iteration {i+1}")

        # Set plot labels and title
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        ax.set_title(f'Evolution of Dimension 0 - Iteration {i+1}')

        # Set y and x axis limits
        ax.set_ylim(0, 0.8)
        ax.set_xlim(-12, 12)

        # Convert the plot to a numpy array
        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())

        # Append the current frame
        frames.append(frame)

    # Save the frames as a GIF
    imageio.mimsave(f'{filename}.gif', frames, duration=10)

    plt.close()


def main():
    N = 4000
    K = 100
    dim = 2
    num_steps = 5
    step_size = 0.2
    verbose = False

    target = Target(
        mean1=np.array([-6, -6]),
        cov1=np.eye(dim),
        alpha=0.5,
        mean2=np.array([6, 6]),
        cov2=np.eye(dim),
        beta=0.5,
    )

    sample_proposal = multivariate_normal(mean=np.ones(dim)*0, cov=np.eye(dim)*3)
    lkernel = ForwardLKernel(dim=dim)
    recycling = ESSRecycling(K=K, dim=dim)
    momentum_proposal = multivariate_normal(mean=np.zeros(dim), cov=np.eye(dim))
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    forward_kernel = RandomWalkProposal(
        target=target,
        dim=dim,
        cov=1.5
    )

    rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        dim=dim,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=None,
        recycling=recycling,
        verbose=verbose,
        seed=0,
    )

    rw_smcs.sample(save_samples=True)

    plot_samples_gif(rw_smcs.x_saved, "rw_samples")

    print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
    print("RW SD: ", rw_smcs.recycled_variance_estimate[-1])

    forward_kernel = HMCProposal(
        dim=dim,
        target=target,
        num_steps=num_steps,
        momentum_proposal=momentum_proposal,
        integrator=integrator,
    )

    hmc_smcs = HMCSMCSampler(
        K=K,
        N=N,
        dim=dim,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=lkernel,
        recycling=recycling,
        verbose=verbose,
        seed=0,
    )

    hmc_smcs.sample(save_samples=True)

    plot_samples_gif(rw_smcs.x_saved, "hmc_samples")

    print("HMC Mean: ", hmc_smcs.recycled_mean_estimate[-1])
    print("HMC SD: ", hmc_smcs.recycled_variance_estimate[-1])


if __name__ == "__main__":
    main()
