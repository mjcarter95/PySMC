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

    # Accept or reject the proposed sample
    accepted = np.log(rng.uniform(size=N)) < log_acceptance_ratio

    return accepted


def hmc_accept_reject(target_lpdf, x, x_prime, v, v_prime, phi=1.0, rng=np.random.default_rng()):
    with np.errstate(all='ignore'):
        U = target_lpdf(x_prime, phi=phi) - (0.5 * np.dot(v_prime, v_prime))
        K = target_lpdf(x, phi=phi) - (0.5 * np.dot(v, v))
        acceptance_ratio = np.exp(U - K)
        acceptance_probability = min(1., acceptance_ratio)

        if rng.uniform() >  acceptance_probability or np.any(np.isinf(x_prime)):
            return False
        return True
