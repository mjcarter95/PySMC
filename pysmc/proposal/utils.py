import autograd.numpy as np


def rw_accept_reject(smc_state, log_q_forward, log_q_reverse, rng=None):
    """Metropolis-Hastings accept/reject for a move x -> x'.

    x is ``positions_old`` and x' is ``positions``.

    The log acceptance ratio is

        log pi_phi(x') - log pi_phi(x) + log q(x | x') - log q(x' | x),

    with both target terms at the current temperature, so the kernel is invariant for pi_phi.

    Args:
        smc_state: State after the proposal, holding x in ``positions_old`` and x' in
            ``positions``.
        log_q_forward: log q(x' | x), the density of the move that was made.
        log_q_reverse: log q(x | x'), the density of the reverse move.
        rng: Random number generator.

    Returns:
        Boolean array, True where the move is accepted.
    """
    if rng is None:
        rng = np.random.default_rng()
    log_acceptance_ratio = (
        smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi)
        - smc_state.target.logpdf(smc_state.positions_old, phi=smc_state.phi)
        + log_q_reverse
        - log_q_forward
    )

    # Accept or reject the proposed samples
    accepted = np.log(rng.uniform(size=smc_state.num_particles_local)) < log_acceptance_ratio

    return accepted


def hmc_accept_reject(smc_state, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    # Calculate the Hamiltonian at both ends, at the current temperature
    H1 = smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi) - (
        0.5 * np.einsum("ij,ij->i", smc_state.momenta, smc_state.momenta)
    )
    H0 = smc_state.target.logpdf(smc_state.positions_old, phi=smc_state.phi) - (
        0.5 * np.einsum("ij,ij->i", smc_state.momenta_old, smc_state.momenta_old)
    )

    # Calculate the acceptanace rate and probability
    acceptance_ratio = np.exp(H1 - H0)
    acceptance_probability = np.minimum(1.0, acceptance_ratio)

    # Accept or reject the proposed samples
    accepted = rng.uniform(size=smc_state.num_particles_local) < acceptance_probability

    return accepted
