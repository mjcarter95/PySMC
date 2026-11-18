import autograd.numpy as np

from pysmc.proposal.base import ProposalBase
from pysmc.proposal.utils import check_inv_metric, gaussian_momentum

MAX_TREE_DEPTH = 10


"""
THIS CLASS IS A MERGE OF THE HMCPROPOSAL CLASS AND THE NUTS PROPSAL FROM
THE BIG HYPOTHESES PYTHON REPOSITORY. IT IS NOT YET FINISHED AND NEEDS TIDYING
UP AND TESTING.

CURRENTLY RUNS SEQUENTIALLY AND IS NOT VECTORISED.
"""


class UnadjustedNUTSProposal(ProposalBase):
    """No-U-Turn Sampler (NUTS) proposal

    Propagate samples with NUTS (Hoffman & Gelman, Algorithm 3), which builds a leapfrog
    trajectory until it makes a U-turn and selects a point from it by slice sampling.

    The metric M is diagonal. The leapfrog dynamics, the kinetic energy (1/2) r^T M^-1 r and the
    momentum distribution N(0, M) all use it.

    [1] https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    Args:
        target: Target distribution of interest.
        step_size: Step size for the leapfrog integrator.
        inv_metric: Diagonal of the inverse metric M^-1, one value per dimension. Defaults to
            the identity.
        rng: Random number generator.

    Attributes:
        inv_metric: Diagonal of M^-1. Change it with :meth:`set_metric`.
        momentum_proposal: Momentum distribution N(0, M), set from ``inv_metric``.
    """

    def __init__(
        self,
        target,
        step_size: float = 1.0,
        *,
        inv_metric=None,
        rng=None,
    ):
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.step_size = step_size
        self.rng = rng
        self.set_metric(np.ones(target.dim) if inv_metric is None else inv_metric)

    def propose(self, smc_state):
        x_prime = np.zeros((smc_state.num_particles_local, self.target.dim))
        smc_state.momenta = self.momentum_proposal.rvs(
            smc_state.num_particles_local, random_state=self.rng
        )
        if self.target.dim == 1:
            smc_state.momenta = smc_state.momenta[:, np.newaxis]
        acceptance_rate = np.zeros(smc_state.num_particles_local)
        depths = np.zeros(smc_state.num_particles_local)
        r_prime = np.zeros((smc_state.num_particles_local, self.target.dim))

        # Temporary fix for tempering, update logpdfgrad based on latest temperature
        smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions, phi=smc_state.phi)

        for i in range(smc_state.num_particles_local):
            step_size = self.step_size if isinstance(self.step_size, float) else self.step_size[i]
            x_prime[i], r_prime[i], acceptance_rate[i], depths[i] = self.generate_nuts_samples(
                smc_state.positions[i],
                smc_state.momenta[i],
                smc_state.log_pdf_grads[i],
                step_size,
                phi=smc_state.phi,
            )

        smc_state.update_samples(x_prime, r_prime)
        smc_state.acceptance_rate = acceptance_rate

        return smc_state

    def generate_nuts_samples(self, x0, r0, grad_x, step_size, phi: float = 1.0):
        """
        Description
        -----------
        Generates samples using the NUTS proposal, Based off Alg. 3 in [1]
        """

        logp = self.target.logpdf(x0, phi=phi)
        # self.H0 = logp - 0.5 * np.dot(r0, r0.T)

        self.H0 = logp - 0.5 * np.dot(r0, np.multiply(self.inv_metric, r0).T)

        logu = float(self.H0 - self.rng.exponential(1))

        # initialize the NUTS tree
        x = x0
        xminus = x0
        xplus = x0
        rminus = r0
        rplus = r0
        r = r0
        gradminus = grad_x
        gradplus = grad_x

        depth = 0
        n = 1
        stop = 0

        while stop == 0:
            # Using a Bernoulli trial choose a direction. -1 (backwards) or +1 (forwards)
            direction = int(2 * (self.rng.uniform(0, 1) < 0.5) - 1)

            if direction == -1:
                (
                    xminus,
                    rminus,
                    gradminus,
                    _,
                    _,
                    _,
                    xprime,
                    rprime,
                    nprime,
                    stopprime,
                    alpha,
                    nalpha,
                ) = self.build_tree(
                    xminus, rminus, gradminus, logu, direction, depth, step_size, phi
                )
            else:
                (
                    _,
                    _,
                    _,
                    xplus,
                    rplus,
                    gradplus,
                    xprime,
                    rprime,
                    nprime,
                    stopprime,
                    alpha,
                    nalpha,
                ) = self.build_tree(xplus, rplus, gradplus, logu, direction, depth, step_size, phi)

            if stopprime == 0 and self.rng.uniform() < min(1.0, float(nprime) / float(n)):
                x = xprime
                r = rprime

            n += nprime

            stop = stopprime or self.stop_criterion(xminus, xplus, rminus, rplus)

            depth += 1

            if depth > MAX_TREE_DEPTH:
                break

        acceptance = alpha / nalpha
        # print(depth-1)
        return x, r, acceptance, depth

    def build_tree(self, x, r, grad_x, logu, direction, depth, step_size, temperature=1.0):
        """
        Description
        -----------
        Generates samples using the recursive NUTS tree-building procedure [1]
        """
        if depth == 0:
            xprime, rprime, gradprime = self.NUTSLeapfrog(
                x, r, grad_x, direction, step_size, temperature
            )
            logpprime = self.target.logpdf(xprime, phi=temperature)
            # joint = logpprime - 0.5 * np.dot(rprime, rprime.T)
            joint = logpprime - 0.5 * np.dot(rprime, np.multiply(self.inv_metric, rprime).T)

            nprime = int(logu < joint)
            stopprime = int((logu - 100.0) >= joint)
            xminus = xprime
            xplus = xprime
            rminus = rprime
            rplus = rprime
            gradminus = gradprime
            gradplus = gradprime

            alphaprime = float(np.exp(joint - self.H0))

            if np.isnan(alphaprime):
                alphaprime = 0.0
            else:
                alphaprime = np.min([1.0, alphaprime])

            nalphaprime = 1

        else:
            (
                xminus,
                rminus,
                gradminus,
                xplus,
                rplus,
                gradplus,
                xprime,
                rprime,
                nprime,
                stopprime,
                alphaprime,
                nalphaprime,
            ) = self.build_tree(x, r, grad_x, logu, direction, depth - 1, step_size, temperature)

            if stopprime == 0:
                if direction == -1:
                    (
                        xminus,
                        rminus,
                        gradminus,
                        _,
                        _,
                        _,
                        xprime2,
                        rprime2,
                        nprime2,
                        stopprime2,
                        alphaprime2,
                        nalphaprime2,
                    ) = self.build_tree(
                        xminus,
                        rminus,
                        gradminus,
                        logu,
                        direction,
                        depth - 1,
                        step_size,
                        temperature,
                    )
                else:
                    (
                        _,
                        _,
                        _,
                        xplus,
                        rplus,
                        gradplus,
                        xprime2,
                        rprime2,
                        nprime2,
                        stopprime2,
                        alphaprime2,
                        nalphaprime2,
                    ) = self.build_tree(
                        xplus, rplus, gradplus, logu, direction, depth - 1, step_size, temperature
                    )

                if self.rng.uniform() < (
                    float(nprime2) / max(float(int(nprime) + int(nprime2)), 1.0)
                ):
                    xprime = xprime2
                    rprime = rprime2

                nprime = int(nprime) + int(nprime2)
                stopprime = int(
                    stopprime or stopprime2 or self.stop_criterion(xminus, xplus, rminus, rplus)
                )
                alphaprime = alphaprime + alphaprime2
                nalphaprime = nalphaprime + nalphaprime2

        return (
            xminus,
            rminus,
            gradminus,
            xplus,
            rplus,
            gradplus,
            xprime,
            rprime,
            nprime,
            stopprime,
            alphaprime,
            nalphaprime,
        )

    def stop_criterion(self, xminus, xplus, rminus, rplus):
        """
        Description
        -----------
        Checks if a U-turn is present in the furthest nodes in the NUTS
        tree
        """
        dx = xplus - xminus
        return (np.dot(dx, rminus.T) < 0) or (np.dot(dx, rplus.T) < 0)

    def NUTSLeapfrog(self, x, r, grad_x, direction, step_size, temperature=1.0):
        """
        Description
        -----------
        Performs a single Leapfrog step returning the final position, momentum and gradient.
        """

        r = np.add(r, (direction * step_size / 2) * grad_x)
        x = np.add(x, direction * step_size * np.multiply(self.inv_metric, r))

        grad_x = self.target.logpdfgrad(x, phi=temperature)

        r = np.add(r, (direction * step_size / 2) * grad_x)

        # print(x)
        # print(r)
        # exit()
        return x, r, grad_x

    def logpdf(self, smc_state):
        """Log density of the forward kernel for the latest move: log N(r0; 0, M).

        The move is deterministic given the starting momentum r0, so its density is that of r0.
        ``propose`` writes r0 into ``smc_state.momenta`` before calling ``update_samples``, which
        moves it into ``momenta_old`` and stores the end-of-trajectory momentum r' in
        ``momenta``. The forward L-kernel evaluates log N(-r'; 0, M) from ``momenta``.

        Args:
            smc_state: State after ``propose``.

        Returns:
            Log density of r0 under the momentum distribution, one value per particle.
        """

        return self.momentum_proposal.logpdf(smc_state.momenta_old)

    def set_metric(self, inv_metric):
        """Set the diagonal inverse metric M^-1 and the matching momentum distribution N(0, M).

        The kinetic energy (1/2) r^T M^-1 r and the momentum distribution must use the same M,
        so they are always updated together.

        Args:
            inv_metric: Diagonal of M^-1, one value per dimension.
        """
        self.inv_metric = check_inv_metric(inv_metric, self.target.dim)
        self.momentum_proposal = gaussian_momentum(self.inv_metric)

    def set_step_size(self, step_size):
        self.step_size = step_size


class NUTSProposal(UnadjustedNUTSProposal):
    """NUTS used as a pi-invariant MCMC kernel.

    NUTS already leaves the target invariant: it chooses among the trajectory points by slice
    sampling (Hoffman & Gelman, Algorithm 3). An extra HMC-style accept/reject step on the
    returned point is not a valid Metropolis-Hastings correction for NUTS and breaks that
    invariance, so this class applies the plain NUTS move. It is kept so that samplers can
    select NUTS as an accept/reject (MCMC) kernel, paired with the asymptotic L-kernel.
    """
