import autograd.numpy as np

from .utils import hmc_accept_reject


class HMCProposal:
    """Hamiltonian Monte Carlo Proposal

    Propagate samples using a Hamiltonian Monte Carlo (HMC) proposal. HMC propagates
    samples using an approximate simulation of the Hamiltonian dynamics of a system.

    [1] https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    Attributes:
        dim: Dimensionality of the system.
        target: Target distribution of interest.
        step_size: Step size for the leapfrog integrator.
        num_steps: Number of leapfrog steps to take.
        momentum_proposal: Momentum proposal distribution.
        random_num_steps: Whether or not to use a random number of leapfrog steps.
    """

    def __init__(
        self,
        target,
        num_steps: int,
        momentum_proposal,
        integrator,
        random_num_steps: bool = False,
        accept_reject: bool = False,
        rng = np.random.default_rng(),
    ):
        self.target = target
        self.num_steps = num_steps
        self.momentum_proposal = momentum_proposal
        self.integrator = integrator
        self.random_num_steps = random_num_steps
        self.accept_reject = accept_reject
        self.rng = rng

    def rvs(self, x_cond, phi: float = 1.0):
        """
        Description:
            Propogate a set of samples using Hamiltonian Monte Carlo (HMC).

        Args:
            x_cond: Current particle positions.
            v_cond: Current particle velocities.
            grad_x: Current particle gradients.

        Returns:
            x_prime: Updated particle positions.
            v_prime: Updated particle velocities.
            T: Length of Leapfrog trajectories.
        """

        # Determine the number of leapfrog steps to take
        if self.random_num_steps:
            num_steps = int(np.ceil(self.rng.exponential(scale=self.num_steps)))
        else:
            num_steps = self.num_steps
        T = num_steps * self.integrator.step_size

        v_cond = self.momentum_proposal.rvs(x_cond.shape[0])
        if self.target.dim == 1:
            v_cond = v_cond[:, np.newaxis]

        grad_x = self.target.logpdfgrad(x_cond, phi=phi)

        # Take leapfrog steps
        x_prime, v_prime, grad_x_prime = self.integrator.step(x_cond, v_cond, grad_x, phi=phi)

        for _ in range(1, num_steps):
            x_prime, v_prime, grad_x_prime = self.integrator.step(
                x_prime, v_prime, grad_x_prime, phi=phi
            )

        if self.accept_reject:
            accepted = np.array([False] * len(x_prime))
            for i in range(len(x_prime)):
                accepted[i] = hmc_accept_reject(self.target.logpdf, x_cond[i], x_prime[i], v_cond[i], v_prime[i], rng=self.rng)
            x_prime[~accepted] = x_cond[~accepted]
            v_prime[~accepted] = v_cond[~accepted]

        return x_prime, v_cond, v_prime

    def logpdf(self, v):
        """
        Description:
            Calculate the log probability of the forward kernel.

        Args:
            v: Particle velocities.

        Returns:
            log_prob: Log probability of the forward kernel.
        """

        return self.momentum_proposal.logpdf(v)
