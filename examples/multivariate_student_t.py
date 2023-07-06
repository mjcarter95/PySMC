import autograd.numpy as np
import scipy.special as sp
from scipy import linalg

from scipy.stats import multivariate_normal
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator


class Target():
    """
    Represents the Multivariate Student-t distribution from the Nguyen et al. paper
    on particle recycling, see [1].

    The log-prior is a multivariate normal distribution with mean [[0], [0]] and covariance
    20 * I.

    The log-likehood is a multivariate Student-t distribution with
    H = [[1, 1, 0, 0], [0, 0, 1, 1]]
    Sigma = 0.1 * I
    
    and we test for two different values of df = 0.2 and 7

    and we observe y = [8, -8, 8, -8]

    [1] https://arxiv.org/pdf/1504.05753.pdf
    
    """
    def __init__(self, dim, prior_mean, prior_cov, H, target_cov, target_df, y):
        self.prior_mean = prior_mean
        self.prior_cov = prior_cov
        self.H = H
        self.target_cov = target_cov
        self.target_df = target_df
        self.y = y
        self.n_y = len(y)
        self.dim = dim

    def logprior(self, x):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.prior_mean, cov=self.prior_cov)

    def loglikelihood(self, x):
        lpdf = np.zeros(x.shape[0])
        
        # for i in range(x.shape[0]):
        #     diff = self.y - np.dot(self.H, x[i, :])
        #     inv_sigma = np.linalg.inv(self.target_cov)
        #     exponent = -(self.target_df + len(self.y)) / 2
        #     pdf = (1 + (np.dot(np.dot(diff.T, inv_sigma), diff) / self.target_df)) ** exponent
        #     lpdf[i] += np.log(pdf)

        for i in range(x.shape[0]):
            for d in range(self.y.shape[0]):
                lpdf[i] += (
                    (sp.gammaln((self.target_df + self.n_y) / 2)
                    - sp.gammaln(self.target_df / 2)
                    - 0.5 * self.n_y * np.log(np.pi * self.target_df))
                    - 0.5 * np.log(self.target_cov[d, d])
                    - (self.target_df + self.n_y) / 2 * np.log(
                        1
                        +
                        #(self.y[d] - x[i, d])*(self.y[d+1] + x[i, d])
                        (self.y[d] - np.dot(self.H[d, :], x[i, :]))** 2
                        #(self.y[d] - np.array(x[i, d]))*(self.y[d+1] - np.array(x[i, d]))
                        / (self.target_cov[d, d]*self.target_df)
                    )
                )

        return lpdf

    def logpdf(self, x, phi=1.0):
        return self.logprior(x) + phi * self.loglikelihood(x)
        # return self.loglikelihood(x)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x)


def main():
    N = 200
    K = 100
    num_steps = 5
    step_size = 0.1

    dim = 2
    prior_mean = np.zeros(dim)
    prior_cov = 20 * np.eye(dim)

    H = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    y = np.array([8, -8, 8, -8])
    df = 0.2

    target = Target(
        dim=dim,
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        H=H.T,
        target_cov=0.1 * np.eye(4),
        target_df=df,
        y=y,
    )

    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    lkernel = ForwardLKernel(target=target)
    recycling = ESSRecycling(K=K, target=target)
    momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    forward_kernel = RandomWalkProposal(
        target=target,
    )

    rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=None,
        recycling=recycling,
        verbose=False,
        seed=0,
    )

    rw_smcs.sample()

    print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
    print("RW SD: ", np.sqrt(rw_smcs.recycled_variance_estimate[-1]))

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
        verbose=False,
        seed=0,
    )

    hmc_smcs.sample()

    print("HMC Mean: ", hmc_smcs.recycled_mean_estimate[-1])
    print("HMC SD: ", np.sqrt(hmc_smcs.recycled_variance_estimate[-1]))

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
        verbose=False,
        seed=0,
    )

    nuts_smcs.sample()

    print("NUTS Mean: ", nuts_smcs.recycled_mean_estimate[-1])
    print("NUTS SD: ", np.sqrt(nuts_smcs.recycled_variance_estimate[-1]))


if __name__ == "__main__":
    main()
