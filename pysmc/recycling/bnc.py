import autograd.numpy as np

from pysmc.proposal.rw import RWProposal, UnadjustedRWProposal
from pysmc.recycling.base import RecyclingBase


def bnc_supports(forward_kernel):
    """Whether BNC recycling can evaluate the proposal density of ``forward_kernel``.

    BNC needs the density q(x_k | x_{k-1}) of each move, which is available only for the
    unadjusted random walk. It is not available for:

    - proposals with an accept/reject step, whose kernel has a point mass at the rejected move;
    - HMC, whose move is a deterministic function of the parent and a random momentum, so the
      marginal density of x_k given x_{k-1} is intractable. (Replacing it with the momentum
      densities, pi(x_k) N(r_k) / N(r_0), does not estimate Z: HMC approximately conserves
      pi(x) N(r), so that ratio is close to pi(x_{k-1}).)
    - NUTS, for the same reason.
    """
    return isinstance(forward_kernel, UnadjustedRWProposal) and not isinstance(
        forward_kernel, RWProposal
    )


class BNCRecycling(RecyclingBase):
    """Normalising-constant recycling with a proposal-based estimate of the constant.

    Like :class:`NCRecycling`, this weights the estimate from iteration k by an estimate c_k of the
    target's normalising constant. Here c_k is estimated by importance sampling from the proposal
    that moved the particles, independently of the L-kernel. Writing w_{k-1} for the normalised
    weights of the particles x_{k-1} before the move (1/N after resampling),

        c_k = int pi(x_k) dx_k
            = sum_i w_{k-1}^(i) int pi(x_k) q(x_k | x_{k-1}^(i)) / q(x_k | x_{k-1}^(i)) dx_k,

    and using the particle the sampler actually moved from each x_{k-1}^(i) as a one-sample
    estimate of each integral gives

        c_k ~ sum_i w_{k-1}^(i) pi(x_k^(i)) / q(x_k^(i) | x_{k-1}^(i)),

    where pi is the unnormalised target. The constant is log c_k, so lambda_k is proportional to
    c_k. Given the parents, c_k is an unbiased estimate of the normalising constant, whatever the
    parents' distribution.

    This needs the proposal density, so it is available only for the unadjusted random walk
    (see :func:`bnc_supports`). The derivation follows [1], Eqs. 5.6-5.9.

    Args:
        forward_kernel: The sampler's proposal, an :class:`UnadjustedRWProposal`.
        executor: Executor.

    Raises:
        ValueError: If the proposal's density is not available (see :func:`bnc_supports`).

    [1] Kekempanos, L. Parallelised Bayesian Optimisation for Deep Learning. PhD thesis.
    """

    log_constants = True

    def __init__(self, forward_kernel, executor=None, iteration_selection=None):
        super().__init__(executor, iteration_selection)
        if not bnc_supports(forward_kernel):
            raise ValueError(
                "BNC recycling needs the proposal density q(x_k | x_{k-1}), which is available "
                "only for the unadjusted random-walk proposal, not for "
                f"{type(forward_kernel).__name__}."
            )
        self.forward_kernel = forward_kernel

    def calculate_constant(self, smc_state):
        """Set ``smc_state.recycling_constant`` to log c_k."""

        with np.errstate(divide="ignore"):
            log_weights_old = np.log(smc_state.normalised_weights_old)
        log_q = self.forward_kernel.logpdf(smc_state)
        terms = smc_state.log_pdfs - log_q + log_weights_old
        index = ~np.isneginf(terms)
        smc_state.recycling_constant = self.executor.logsumexp(terms, where=index)

        return smc_state
