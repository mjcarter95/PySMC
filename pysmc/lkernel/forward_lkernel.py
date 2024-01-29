import autograd.numpy as np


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

    def __init__(self, target, forward_kernel=None):
        self.target = target
        self.forward_kernel = forward_kernel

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

    def calculate_hmc(self, v_new, _):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a Hamiltonian Monte Carlo (HMC) proposal.

        Args:
            v_new: New particle velocities.
            x_new: New particle positions.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.
        """

        return self.forward_kernel.momentum_proposal.logpdf(np.multiply(-1, v_new))

    def update_weights(self, logw, x, x_new, v=None, v_new=None, phi_new=None, phi_old=None):
        """
        Description:
            Update the particle weights using the Forward Kernel approximation
            of the optimal L-kernel.

        Args:
            logw: Current particle log weights.
            x: Current particle positions.
            x_new: New particle positions.
            v: Current particle velocities.
            v_new: New particle velocities.

        Returns:
            logw: Updated particle log weights.
        """


        # Evaluate the target distribution, l kernel and forward kernel
        p_logpdf_x = self.target.logpdf(x)
        p_logpdf_xnew = self.target.logpdf(x_new)

        if v is None and v_new is None:
            logw_new = logw + p_logpdf_xnew - p_logpdf_x
        else:
            lkernel_logpdf = self.calculate_hmc(v_new, x_new)
            q_logpdf = self.forward_kernel.logpdf(v)

            logw_new = (
                logw + p_logpdf_xnew - p_logpdf_x + lkernel_logpdf - q_logpdf
            )

        return logw_new
