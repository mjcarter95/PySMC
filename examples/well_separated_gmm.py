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
from pysmc.tempering.adaptive_tempering import AdaptiveTempering

sns.set_style("whitegrid")


class Target:
    def __init__(self, dim):
        self.dim = dim  # Dimension of the target
        
        # Define the parameters of the GMM
        self.num_modes = 5
        self.means = np.array([[0, 0], [8, 8], [-8, 8], [8, -8], [-8, -8]])
        self.covs = np.array([[[1, 0], [0, 1]]] * self.num_modes)
        self.weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

    def logprior(self, x):
        # Return the logarithm of the prior density
        return 0.0

    def loglikelihood(self, x):
        if len(x) == 1:
            likelihood = np.sum(
                [self.weights[i] * AutoStats.multivariate_normal.pdf(x, mean=self.means[i], cov=self.covs[i]) for i in range(self.num_modes)]
            )
        else:
            likelihood = np.zeros(x.shape[0])
            for i in range(x.shape[0]):
                likelihood[i] = np.sum(
                    [self.weights[j] * AutoStats.multivariate_normal.pdf(x[i], mean=self.means[j], cov=self.covs[j]) for j in range(self.num_modes)]
                )
        return np.log(likelihood)

    def logpdf(self, x, phi=1.0):
        # Compute the logarithm of the target density
        return self.logprior(x) + phi * self.loglikelihood(x)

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

    q_mean = np.ones(dim)*0
    q_cov = np.eye(dim)*10
    sample_proposal = multivariate_normal(mean=q_mean, cov=q_cov)

    target = Target(
        dim=dim,
    )

    tempering = AdaptiveTempering(N=N, target=target, alpha=0.8)
    tempering = None
    lkernel = ForwardLKernel(dim=dim)
    recycling = ESSRecycling(K=K, dim=dim)
    momentum_proposal = multivariate_normal(mean=np.zeros(dim), cov=np.eye(dim))
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    forward_kernel = RandomWalkProposal(
        target=target,
        dim=dim,
        cov=1.0,
    )

    rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        dim=dim,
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

    # Plot the target distribution
    xlim = 20

    # Set the range of x and y coordinates
    x_range = np.linspace(-xlim, xlim, 100)
    y_range = np.linspace(-xlim, xlim, 100)

    # Create a grid of x and y values
    X, Y = np.meshgrid(x_range, y_range)
    XY = np.column_stack([X.flatten(), Y.flatten()])

    # Compute the log-likelihood values for each (x, y) pair
    log_likelihoods = target.loglikelihood(XY).reshape(X.shape)

    # Plot the contour map
    fig, ax = plt.subplots()
    contour = ax.contourf(X, Y, log_likelihoods, levels=20, cmap='jet')
    cbar = plt.colorbar(contour)
    cbar.set_label('Log-Likelihood')
    ax.scatter(rw_smcs.x_saved[-1, :, 0], rw_smcs.x_saved[-1, :, 1], color="k", alpha=0.75, s=2)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    if tempering:
        ax.set_title(f'Target Distribution with Adaptive Tempering with alpha={tempering.alpha}')
    else:
        ax.set_title('Target Distribution')
    if tempering:
        plt.savefig(f"tempered_well_separated_gmm.png", dpi=300)
    else:
        plt.savefig(f"well_separated_gmm.png", dpi=300)
    plt.close()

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
    plt.ylabel("Temperature ($\phi$)")
    plt.title("Evolution of Temperature")
    if tempering:
        plt.savefig("tempered_rw_phi.png", dpi=300)
    else:
        plt.savefig("rw_phi.png", dpi=300)
    plt.close()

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
        tempering=tempering,
        lkernel=lkernel,
        recycling=recycling,
        verbose=verbose,
        seed=0,
    )

    hmc_smcs.sample(save_samples=True)
    
    # Plot the target distribution
    xlim = 20

    # Set the range of x and y coordinates
    x_range = np.linspace(-xlim, xlim, 100)
    y_range = np.linspace(-xlim, xlim, 100)

    # Create a grid of x and y values
    X, Y = np.meshgrid(x_range, y_range)
    XY = np.column_stack([X.flatten(), Y.flatten()])
    # Compute the log-likelihood values for each (x, y) pair
    log_likelihoods = target.loglikelihood(XY).reshape(X.shape)

    # Plot the contour map
    fig, ax = plt.subplots()
    contour = ax.contourf(X, Y, log_likelihoods, levels=20, cmap='jet')
    cbar = plt.colorbar(contour)
    cbar.set_label('Log-Likelihood')
    ax.scatter(hmc_smcs.x_saved[-1, :, 0], hmc_smcs.x_saved[-1, :, 1], color="k", alpha=0.75, s=2)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    if tempering:
        ax.set_title(f'Target Distribution with Adaptive Tempering with $(\alpha={tempering.alpha})$')
    else:
        ax.set_title('Target Distribution')
    if tempering:
        plt.savefig(f"tempered_well_separated_gmm.png", dpi=300)
    else:
        plt.savefig(f"well_separated_gmm.png", dpi=300)
    plt.close()

    # plot hmc_smcs.ess as a line plot
    plt.plot(hmc_smcs.ess / hmc_smcs.N)
    plt.xlabel("Iteration")
    plt.ylabel("ESS")
    plt.title("Evolution of ESS")
    if tempering:
        plt.savefig("tempered_hmc_ess.png", dpi=300)
    else:
        plt.savefig("hmc_ess.png", dpi=300)
    plt.close()

    # plot hmc_smcs.phi as a line plot
    plt.plot(hmc_smcs.phi)
    plt.xlabel("Iteration")
    plt.ylabel("Temperature ($\phi$)")
    plt.title("Evolution of Temperature")
    if tempering:
        plt.savefig("tempered_hmc_phi.png", dpi=300)
    else:
        plt.savefig("hmc_phi.png", dpi=300)
    plt.close()



if __name__ == "__main__":
    main()
