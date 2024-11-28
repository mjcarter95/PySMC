import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
from scipy.stats import multivariate_normal

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False
    comm = None


class Target():
    def __init__(self, dim, mean, cov):
        self.mean = mean
        self.cov = cov
        self.dim = dim
        self.mid_point = dim // 2
        print(f"Mid point is {self.mid_point}")

        self.samples = multivariate_normal(mean=self.mean, cov=self.cov).rvs(2 ** 12)
        print(f"Generated {len(self.samples)} samples from target distribution")

    def logpdf(self, x, phi=1.0):
        if len(x.shape) == 1:
            mean = x[:self.mid_point]
            cov = np.diag(np.abs(x[self.mid_point:]))
            try:
                lpdf = np.sum(AutoStats.multivariate_normal.logpdf(self.samples, mean=mean, cov=cov))
            except:
                lpdf = -np.inf

            return lpdf
        else:
            lpdf = np.zeros(x.shape[0])
            for i in range(x.shape[0]):
                mean = x[i, :self.mid_point]
                cov = np.diag(np.abs(x[i, self.mid_point:]))

                try:
                    lpdf[i] = np.sum(AutoStats.multivariate_normal.logpdf(self.samples, mean=mean, cov=cov))
                except:
                    lpdf[i] = -np.inf
                    break
            
            return lpdf

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x)


def main():
    N = 2 ** 10
    K = 50
    dim = 5
    num_steps = 5
    step_size = 0.2

    target = Target(
        dim=dim * 2,
        mean=np.array([-4, -2, 0, 2, 4]),
        cov=np.eye(dim),
    )

    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    lkernel = ForwardLKernel(target=target)
    recycling = ESSRecycling(K=K, target=target)
    momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    forward_kernel = RandomWalkProposal(
        target=target,
        accept_reject=True,
        cov=0.5
    )

    rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        # lkernel="asymptotic",
        lkernel=lkernel if not isinstance(lkernel, ForwardLKernel) else None,
        recycling=recycling,
        verbose=False,
    )

    rw_smcs.sample()

    print(f"\nFinished sampling in {rw_smcs.run_time} seconds")
    print(f"RW Estimated mean: {rw_smcs.recycled_mean_estimate[-1][:target.mid_point]}")
    print(f"RW Estimated Variance: {rw_smcs.recycled_mean_estimate[-1][target.mid_point:]}")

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
    )

    hmc_smcs.sample()

    print(f"\nFinished sampling in {hmc_smcs.run_time} seconds")
    print(f"HMC Estimated mean: {hmc_smcs.recycled_mean_estimate[-1][:target.mid_point]}")
    print(f"HMC Estimated Variance: {hmc_smcs.recycled_mean_estimate[-1][target.mid_point:]}")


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
    )

    nuts_smcs.sample()

    print(f"\nFinished sampling in {nuts_smcs.run_time} seconds")
    print(f"NUTS Estimated mean: {nuts_smcs.recycled_mean_estimate[-1][:target.mid_point]}")
    print(f"NUTS Estimated Variance: {nuts_smcs.recycled_mean_estimate[-1][target.mid_point:]}")


if __name__ == "__main__":
    main()
