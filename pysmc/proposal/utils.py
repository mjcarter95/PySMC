import autograd.numpy as np


def rw_accept_reject(forward_kernel_logpdf, smc_state, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    # Calculate the acceptance ratio. Both points are evaluated at the current temperature, so
    # the kernel is invariant for pi_phi.
    log_acceptance_ratio = (
        smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi)
        - smc_state.target.logpdf(smc_state.positions_old, phi=smc_state.phi)
        + forward_kernel_logpdf(smc_state)
        - forward_kernel_logpdf(smc_state)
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
