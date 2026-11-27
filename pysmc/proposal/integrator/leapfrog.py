import autograd.numpy as np

from pysmc.proposal.utils import check_inv_metric, logpdf_and_grad


class LeapfrogIntegrator:
    """Leapfrog integrator for Hamiltonian dynamics with a diagonal metric, shared by HMC and NUTS.

    One step from (x, r) with gradient g = grad log pi_phi(x) and signed step size e is

        r_half = r + (e / 2) g,
        x' = x + e M^-1 r_half,
        r' = r_half + (e / 2) grad log pi_phi(x').

    Every particle has its own signed step size, so a batch can mix step sizes (per-particle or
    jittered values) and directions (NUTS extends trajectories backwards with e < 0). The metric
    is applied elementwise, at O(dim) cost per particle.

    [1] https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    Args:
        target: Target distribution.
        inv_metric: Diagonal of the inverse metric M^-1, one value per dimension. Defaults to
            the identity.

    Attributes:
        inv_metric: Diagonal of M^-1. Change it with :meth:`set_metric`.
    """

    def __init__(self, target, inv_metric=None):
        self.target = target
        self.set_metric(np.ones(target.dim) if inv_metric is None else inv_metric)

    def set_metric(self, inv_metric):
        """Set the diagonal inverse metric M^-1 used for the position update."""
        self.inv_metric = check_inv_metric(inv_metric, self.target.dim)

    def step(self, x, r, grad_x, signed_step, phi: float = 1.0, log_pdf=True):
        """Take one leapfrog step for a batch of particles.

        Args:
            x: Positions, shape (N, dim).
            r: Momenta, shape (N, dim).
            grad_x: Gradients of log pi_phi at ``x``, shape (N, dim).
            signed_step: Step size of each particle, shape (N,), or a scalar for all. Negative
                values integrate backwards in time.
            phi: Temperature of the target.
            log_pdf: Which particles need the log density at the new position: True (all, the
                default), False (none) or a boolean mask of shape (N,). Those particles are
                evaluated with ``logpdf_and_grad`` (one evaluation for both, if the target has
                it); the others with ``logpdfgrad`` only.

        Returns:
            ``(x', r', grad', log_pdf')``: the new positions, momenta, gradients and log
            densities. ``log_pdf'`` is None if ``log_pdf`` is False, and NaN outside the mask.
        """
        signed_step = np.broadcast_to(np.asarray(signed_step, dtype=float), (len(x),))
        half = (signed_step / 2)[:, None]
        # A divergent trajectory overflows to inf and then NaN here. The proposals detect and
        # handle it, so the updates are silenced; the target's own evaluation is not.
        with np.errstate(over="ignore", invalid="ignore"):
            r = r + half * grad_x
            x = x + signed_step[:, None] * (self.inv_metric * r)
        log_pdf_x, grad_x = self._evaluate(x, phi, log_pdf)
        with np.errstate(over="ignore", invalid="ignore"):
            r = r + half * grad_x
        return x, r, grad_x, log_pdf_x

    def _evaluate(self, x, phi, log_pdf):
        """Gradients at ``x``, and log densities where ``log_pdf`` asks for them."""
        if log_pdf is True:
            return logpdf_and_grad(self.target, x, phi)
        if log_pdf is False:
            return None, self._gradients(x, phi)

        mask = np.asarray(log_pdf, dtype=bool)
        if mask.shape != (len(x),):
            raise ValueError(f"log_pdf mask must have shape ({len(x)},), got {mask.shape}.")
        if mask.all():
            return logpdf_and_grad(self.target, x, phi)
        log_pdfs = np.full(len(x), np.nan)
        if not mask.any():
            return log_pdfs, self._gradients(x, phi)
        grads = np.empty(np.shape(x))
        log_pdfs[mask], grads[mask] = logpdf_and_grad(self.target, x[mask], phi)
        grads[~mask] = self._gradients(x[~mask], phi)
        return log_pdfs, grads

    def _gradients(self, x, phi):
        return np.reshape(self.target.logpdfgrad(x, phi=phi), np.shape(x))
