import autograd.numpy as np


class AsymptoticLKernel:
    def __init__(self, target, tempering=None, mh_weights=False):
        self.target = target
        self.tempering = tempering
        self.mh_weights = mh_weights

    def update_weights(self, logw, x, x_new, v=None, v_new=None, phi_old=None, phi_new=None):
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

        if self.tempering:
            # Evaluate the tempered target distribution
            p_logpdf_x_phi_old = self.target.logpdf(x, phi=phi_old)
            p_logpdf_x_phi_new = self.target.logpdf(x, phi=phi_new)

            if self.mh_weights:
                logw_new = np.where(
                    np.all(x_new != x, axis=1),
                    logw + p_logpdf_x_phi_new - p_logpdf_x_phi_old,
                    logw,
                )
            else:
                logw_new = logw + p_logpdf_x_phi_new - p_logpdf_x_phi_old
        else:
            logw_new = logw


        return logw_new
