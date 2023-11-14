import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
from scipy.stats import multivariate_normal

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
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

    def logpdf(self, x, phi=1.0):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.mean, cov=self.cov)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x)


def main():
    N = 2 ** 6
    K = 100
    dim = 1000
    num_steps = 5
    step_size = 0.1

    target = Target(
        dim=dim,
        mean=np.ones(dim)*8,
        cov=np.eye(dim),
    )

    if mpi4py_installed:
        comm = MPI.COMM_WORLD

    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    lkernel = ForwardLKernel(target=target, momentum_proposal=momentum_proposal)
    recycling = ESSRecycling(K=K, target=target)
    integrator = LeapfrogIntegrator(target=target, step_size=step_size)

    # forward_kernel = RandomWalkProposal(
    #     target=target,
    # )

    # rw_smcs = RWSMCSampler(
    #     K=K,
    #     N=N,
    #     target=target,
    #     forward_kernel=forward_kernel,
    #     sample_proposal=sample_proposal,
    #     lkernel=None,
    #     recycling=recycling,
    #     verbose=False,
    #     seed=0,
    #     comm = comm,
    # )

    # rw_smcs.sample(resample="centralised")

    # if (comm is not None and comm.rank == 0) or comm is None:
    #     print(f"\nFinished sampling in {rw_smcs.run_time} seconds")
    #     print("RW Mean: ", rw_smcs.recycled_mean_estimate[-1])
    #     print("RW SD: ", np.sqrt(rw_smcs.recycled_variance_estimate[-1]))

    # forward_kernel = HMCProposal(
    #     target=target,
    #     num_steps=num_steps,
    #     momentum_proposal=momentum_proposal,
    #     integrator=integrator,
    # )

    # hmc_smcs = HMCSMCSampler(
    #     K=K,
    #     N=N,
    #     target=target,
    #     forward_kernel=forward_kernel,
    #     sample_proposal=sample_proposal,
    #     lkernel=lkernel,
    #     recycling=recycling,
    #     verbose=False,
    #     seed=0,
    #     comm = comm,
    # )

    # hmc_smcs.sample(resample="centralised")

    # if (comm is not None and comm.rank == 0) or comm is None:
    #     print(f"\nFinished sampling in {hmc_smcs.run_time} seconds")
    #     print("HMC Mean: ", hmc_smcs.recycled_mean_estimate[-1])
    #     print("HMC SD: ", np.sqrt(hmc_smcs.recycled_variance_estimate[-1]))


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
        comm = comm,
    )

    nuts_smcs.sample()

    print(np.mean(nuts_smcs.mean_estimate[-1]))
    print(np.mean((nuts_smcs.mean_estimate[-1] - target.mean)**2))

    # if (comm is not None and comm.rank == 0) or comm is None:
    #     print(f"\nFinished sampling in {nuts_smcs.run_time} seconds")
    #     print("NUTS Mean: ", nuts_smcs.recycled_mean_estimate[-1])
    #     print("NUTS SD: ", np.sqrt(nuts_smcs.recycled_variance_estimate[-1]))

    if comm is not None:
        MPI.Finalize()


if __name__ == "__main__":
    main()
