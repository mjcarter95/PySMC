import numpy as np
import numpy.typing as npt


class TargetBase:
    """Interface of a target distribution.

    A target has a dimension ``dim`` and evaluates its log density and gradient at a batch of
    points, at a temperature ``phi`` in [0, 1]. ``phi = 1`` is the full target, the default,
    which the fixed-target samplers always use.

    ``logpdfgrad`` is only needed by gradient-based proposals (HMC and NUTS, including the
    adaptive sampler). The random walk never evaluates it, so a target used only with the
    random walk can leave it out.

    A target may also define ``logpdf_and_grad(x, phi)``, returning both at once as
    ``(logpdf, logpdfgrad)``. NUTS uses it at every leapfrog step when it exists. It is worth
    defining when both come from one computation, as with Stan's autodiff
    (:class:`~pysmc.model.bridgestan.StanModel` defines it).

    **Tempering.** The tempered sampler moves through a sequence of targets pi_phi from phi = 0
    to phi = 1. The standard form, which :class:`~pysmc.tempering.AdaptiveTempering` assumes, is

        log pi_phi(x) = log prior(x) + phi * log likelihood(x),

    that is, ``logpdf(x, phi)`` is linear in ``phi``, with the prior at ``phi = 0``. Adaptive
    tempering uses this to predict the ESS at each candidate temperature, and warns if the
    target isn't linear in ``phi``. Other families are still valid for SMC, because the weights
    use the actual ratio pi_phi(x) / pi_phi_old(x), but adaptive tempering then misses its ESS
    target. Linear tempering doesn't depend on the form.
    """

    def __init__(self):
        self.dim: int = None

    def logpdf(
        self,
        x: npt.NDArray[np.float64],
        phi: float = 1.0,
    ) -> npt.NDArray[np.float64]:
        """
        Parameters
        ----------
        x : np.NDArray
            x has shape (number of samples, target dimension)

        phi : float
            temperature in [0, 1]; 1 is the full target

        Return
        ------
        np.NDArray
            log probability density function values for x, has shape (number of samples,)
        """
        return

    def logpdfgrad(self, x: npt.NDArray[np.float64], phi: float = 1.0) -> npt.NDArray[np.float64]:
        """
        Parameters
        ----------
        x : np.NDArray
            x has shape (number of samples, target dimension)

        phi : float
            temperature in [0, 1]; 1 is the full target

        Return
        ------
        np.NDArray
            log probability distribution function gradient values for x, has shape
            (number of samples, target dimension)
        """
        return
