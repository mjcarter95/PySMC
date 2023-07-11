import autograd.numpy as np
from scipy.stats import multivariate_normal


def rw_accept_reject(target_logpdf, forward_kernel_logpdf, x_cond, x_proposed, phi=1.0, rng=np.random.default_rng()):
    N = len(x_cond)

    # Calculate the acceptance ratio
    log_acceptance_ratio = (
        target_logpdf(x_proposed, phi=phi)
        - target_logpdf(x_cond, phi=phi)
        + forward_kernel_logpdf(x_proposed, x_cond)
        - forward_kernel_logpdf(x_cond, x_proposed)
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


def guess_initial_step_size(target, integrator, step_size=1.0, threshold=0.5, adapt_rate=0.8, n_samples=50, n_leapfrog_steps=5, rng=np.random.default_rng(), comm=None):
    """
    Guess the initial step size for the leapfrog integrator.

    This method works by propagating a set of `n_samples` for `n_leapfrog_steps` with a step size of
    `self.step_size` until the acceptance rate is above `threshold`. If the acceptance rate is
    below `threshold`, the step size is halved and the process is repeated. If the step size falls below
    `min_step_size`, the step size is set to `min_step_size`.

    Args:
        threshold: Acceptance rate threshold.
        n_samples: Number of samples to use.
        n_leapfrog_steps: Number of leapfrog steps to use.

    Returns:
    
    """
    if comm is None or comm.Get_rank() == 0:
        print(f"Adapting initial step-size with {n_samples} samples, {n_leapfrog_steps} leapfrog steps and threshold {threshold}")

    min_step_size = 1e-3
    dist = multivariate_normal(np.zeros(target.dim), np.eye(target.dim), seed=rng)

    while True:
        if step_size < min_step_size:
            step_size = min_step_size
            break

        x = dist.rvs(n_samples)
        v = dist.rvs(n_samples)

        with np.errstate(all='ignore'):
            grad_x = target.logpdfgrad(x)

            x_prime, v_prime, grad_x_prime = integrator.step(x, v, grad_x)

            for _ in range(1, n_leapfrog_steps):
                x_prime, v_prime, grad_x_prime = integrator.step(x_prime, v_prime, grad_x_prime)

            grad_x_prime[np.isnan(grad_x_prime)] = np.inf
            if np.all(np.isinf(grad_x_prime)):
                step_size *= adapt_rate
                continue

        accepted = [False] * 100
        for i in range(n_samples):
            accepted[i] = hmc_accept_reject(target.logpdf, x[i], x_prime[i], v[i], v_prime[i], rng=rng)

        n_accepted = np.sum(accepted)
        acceptance_rate = n_accepted / n_samples

        if acceptance_rate > threshold:
            break

        step_size *= adapt_rate

    if comm:
        step_size = comm.bcast(step_size, root=0)

    if comm is None or comm.Get_rank() == 0:
        print(f"Found initial step size: {step_size}")

    return step_size


# def adapt_step_size(self, x_cond, x_new):
#     Tol = 1e-4

#     index = np.all(x_new != x_cond, axis=1)
#     x_shift = x_new[index] - x_cond[index]

#     if len(x_shift) == 0:
#         h_new = self.step_size
#     else:
#         h_new = self.step_size * np.abs(Tol / np.linalg.norm(x_shift, axis=1)) ** 0.25
#         if np.any(np.isnan(h_new)) or np.any(np.isinf(h_new)):
#             h_new = self.step_size
    
#     self.step_size = np.mean(h_new)
