import numpy as np
from autograd.scipy import stats as AutoStats


class ForwardLKernel:
    """Forward Kernel L Kernel

    The forward kernel approximation of the optimal L-kernel is
    presented in [1].

    [1] Devlin, L., Horridge, P., Green, P. and Maskell, S (2021). The
    No-U-Turn Sampler as a Proposal Distribution in a Sequential Monte
    Carlo Sampler with a Near-Optimal L Kernel.

    Attributes:
        target: Target distribution.
    """

    def __init__(self, target, momentum_proposal=None):
        self.target = target
        self.momentum_proposal = momentum_proposal

    def calculate_rw(self, x, x_new):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a random walk proposal.

        Args:
            x: Current particle positions.
            x_new: New particle positions.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.
        """

        raise NotImplementedError("Random walk proposal not implemented for Forward Kernel L Kernel")

    def calculate_hmc(self, x, x_new, v, v_new):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a Hamiltonian Monte Carlo (HMC) proposal.

        Args:
            x: Current particle positions.
            x_new: New particle positions.
            v: Current particle velocities.
            v_new: New particle velocities.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.
        """

        if self.momentum_proposal is None:
            raise ValueError("Momentum proposal must be specified for HMC proposals.")

        return self.momentum_proposal.logpdf(np.multiply(-1, v_new))
