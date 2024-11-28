import autograd.numpy as np
from scipy.stats import multivariate_normal


def rw_accept_reject(target_logpdf, forward_kernel_logpdf, x_cond, x_proposed, phi=1.0, rng=np.random.default_rng()):
    N = len(x_cond)

    # Calculate the acceptance ratio
    log_acceptance_ratio = (
        target_logpdf(x_proposed, phi=phi)
        - target_logpdf(x_cond, phi=phi)
        + forward_kernel_logpdf(x_cond, x_proposed)
        - forward_kernel_logpdf(x_proposed, x_cond)
    )

    # Accept or reject the proposed samples
    accepted = np.log(rng.uniform(size=N)) < log_acceptance_ratio

    return accepted


def hmc_accept_reject(target_lpdf, x, x_prime, r, r_prime, phi=1.0, rng=np.random.default_rng()):
    N = len(x)

    # Calculate the Hamiltonian
    H1 = target_lpdf(x_prime, phi=phi) - (0.5 * np.einsum('ij,ij->i', r_prime, r_prime))
    H0 = target_lpdf(x, phi=phi) - (0.5 * np.einsum('ij,ij->i', r, r))

    # Calculate the acceptanace rate and probability
    acceptance_ratio = np.exp(H1 - H0)
    acceptance_probability = np.minimum(1., acceptance_ratio)

    # Accept or reject the proposed samples
    accepted = rng.uniform(size=N) <  acceptance_probability

    return accepted
