import autograd.numpy as np

from pysmc.lkernel.base import LKernelBase


class ForwardLKernel(LKernelBase):
    """Forward Kernel L Kernel

    The forward kernel approximation of the optimal L-kernel is
    presented in [1].

    [1] Devlin, L., Carter, M. Horridge, P., Green, P. and Maskell, S (2024). The
    No-U-Turn Sampler as a Proposal Distribution in a Sequential Monte Carlo Sampler
    Without Accept/Reject. IEEE Signal Processing Letters, Vol. 31.

    Attributes:
        forward_kernel: The forward kernel approximation of the optimal L-kernel.
    """

    def __init__(self, forward_kernel):
        self.forward_kernel = forward_kernel

    def calculate_rw(self, smc_state):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a random walk proposal.

        Args:
            smc_state: The current state of the SMC sampler.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.
        """

        # L(x | x') = q(x | x'). The Gaussian random walk is symmetric, q(x | x') = q(x' | x), so
        # this equals the forward proposal density and the two cancel in the weight, leaving
        # pi(x') / pi(x).
        return self.forward_kernel.logpdf(smc_state)

    def calculate_hmc(self, smc_state):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a Hamiltonian Monte Carlo (HMC) proposal.

        Args:
            smc_state: The current state of the SMC sampler.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.
        """

        return self.forward_kernel.momentum_proposal.logpdf(np.multiply(-1, smc_state.momenta))
