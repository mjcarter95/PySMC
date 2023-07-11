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
        self.mid_point = dim

        self.samples = multivariate_normal(mean=self.mean, cov=self.cov).rvs(2 ** 12)
        print(f"Generated {len(self.samples)} samples from target distribution")

    def logpdf(self, x, phi=1.0):
        if isinstance(x, np.ndarray):
            if len(x.shape) == 1:
                lpdf = np.sum(AutoStats.multivariate_normal.logpdf(self.samples, mean=x[self.mid_point:], cov=np.diag(np.abs(x[:self.mid_point])))) - np.log(len(self.samples))
            else:
                lpdf = np.zeros(len(x))
                for i in range(len(x)):
                    lpdf[i] += np.sum(AutoStats.multivariate_normal.logpdf(self.samples, mean=x[i, self.mid_point:], cov=np.diag(np.abs(x[i, :self.mid_point])))) - np.log(len(self.samples))
            return lpdf
        else:
            if len(x.shape) == 1:
                lpdf = np.sum(AutoStats.multivariate_normal.logpdf(self.samples, mean=x._value[self.mid_point:], cov=np.diag(np.abs(x._value[:self.mid_point])))) - np.log(len(self.samples))
            else:
                lpdf = np.zeros(len(x))
                for i in range(len(x)):
                    lpdf[i] += np.sum(AutoStats.multivariate_normal.logpdf(self.samples, mean=x._value[i, self.mid_point:], cov=np.diag(np.abs(x._value[i, :self.mid_point])))) - np.log(len(self.samples))
            return lpdf

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x)


def main():
    N = 2 ** 9
    K = 50
    dim = 5
    num_steps = 5
    step_size = 0.01

    target = Target(
        dim=dim * 2,
        mean=np.array([-4, 2, 0, 2, 4]),
        cov=np.eye(dim),
    )


    if mpi4py_installed:
        comm = MPI.COMM_WORLD

    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    lkernel = ForwardLKernel(target=target)
    lkernel = GaussianApproxLKernel(N, target=target)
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
        lkernel=lkernel,
        recycling=recycling,
        verbose=False,
        seed=0,
        comm = comm,
    )

    rw_smcs.sample(resample="centralised")

    if (comm is not None and comm.rank == 0) or comm is None:
        print(f"\nFinished sampling in {rw_smcs.run_time} seconds")
        print(f"Estimated mean: {rw_smcs.recycled_mean_estimate[-1][:dim]}")
        print(f"Estimated SD: {np.sqrt(rw_smcs.recycled_variance_estimate[-1][:dim])}")

    # import sys
    # sys.exit()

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
        seed=0,
        comm = comm,
    )

    nuts_smcs.sample(resample="centralised")

    if (comm is not None and comm.rank == 0) or comm is None:
        print(f"\nFinished sampling in {nuts_smcs.run_time} seconds")
        print("NUTS Mean: ", nuts_smcs.recycled_mean_estimate[-1])
        print("NUTS SD: ", np.sqrt(nuts_smcs.recycled_variance_estimate[-1]))

    if comm is not None:
        MPI.Finalize()


if __name__ == "__main__":
    main()
