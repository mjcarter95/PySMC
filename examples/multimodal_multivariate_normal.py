import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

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


def main():
    N = 2000
    K = 100
    dim = 2
    num_steps = 5
    step_size = 0.2
    verbose = False

    target = Target(
        mean1=np.array([-8, -8]),
        cov1=np.eye(dim),
        alpha=0.4,
        mean2=np.array([4, 4]),
        cov2=np.eye(dim),
        beta=0.6,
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

    plt.hist(rw_smcs.x_saved[:, :, 0].flatten(), bins=50, density=True, color="green")
    sns.kdeplot(rw_smcs.x_saved[:, :, 0].flatten(), color="blue", linewidth=2)
    plt.savefig("rw_histogram.png")
    plt.close()

    plt.hist(rw_smcs.x_saved[:, :, 0].flatten(), bins=50, density=True, color="green")
    sns.kdeplot(rw_smcs.x_saved[-1, :, 0], color="blue", linewidth=2)
    plt.savefig("rw_histogram_last.png")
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
        lkernel=lkernel,
        recycling=recycling,
        verbose=verbose,
        seed=0,
    )

    hmc_smcs.sample(save_samples=True)
    
    plt.hist(hmc_smcs.x_saved[:, :, 0].flatten(), bins=50, density=True, color="green")
    sns.kdeplot(hmc_smcs.x_saved[:, :, 0].flatten(), color="blue", linewidth=2)
    plt.savefig("hmc_histogram.png")
    plt.close()

    plt.hist(hmc_smcs.x_saved[-1, :, 0], bins=50, density=True, color="green")
    sns.kdeplot(hmc_smcs.x_saved[-1, :, 0], color="blue", linewidth=2)
    plt.savefig("hmc_histogram_last.png")
    plt.close()

    print("HMC Mean: ", hmc_smcs.recycled_mean_estimate[-1])
    print("HMC SD: ", hmc_smcs.recycled_variance_estimate[-1])

if __name__ == "__main__":
    main()
