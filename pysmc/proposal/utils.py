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


def guess_initial_rw_cov(
    target,
    step_size = 0.5,
    min_step_size = 1e-5,
    alpha = 0.5,
    alpha_tol = 0.03,
    scale_factor = 0.25,
    chain_length = 5,
    n_chains = 2,
    rng=np.random.default_rng(),
):
    proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng)
    forward_kernel = multivariate_normal(mean=np.zeros(target.dim), cov=np.multiply(np.eye(target.dim), step_size), seed=rng)

    while True:
        acceptance_rates = []
        for j in range(n_chains):
            chain = [proposal.rvs()]
            accepted = []
            for i in range(chain_length):
                chain.append(chain[-1] + forward_kernel.rvs())
                log_acceptance_ratio = target.logpdf(chain[-1]) - target.logpdf(chain[-2]) + forward_kernel.logpdf(chain[-2] - chain[-1]) - forward_kernel.logpdf(chain[-1] - chain[-2])
                if np.log(rng.uniform()) < log_acceptance_ratio:
                    accepted.append(True)
                else:
                    accepted.append(False)
                    break

            acceptance_rates.append(np.mean(accepted))

        acceptance_rate = np.mean(acceptance_rates)

        if acceptance_rate < alpha - alpha_tol:
            step_size *= 1 - scale_factor
        elif acceptance_rate > alpha + alpha_tol:
            step_size *= 1 + scale_factor
        else:
            break
        
        if step_size < min_step_size:
            step_size = min_step_size
            break

    print(f"Found initial step size: {step_size}")

    return step_size


def guess_initial_hmc_step_size(
        target,
        integrator,
        step_size=1.0,
        threshold=0.5,
        adapt_rate=0.8,
        n_samples=50,
        n_leapfrog_steps=5,
        rng=np.random.default_rng(),
        min_step_size = 1e-5,
        comm=None):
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

    dist = multivariate_normal(np.zeros(target.dim), np.eye(target.dim), seed=rng)

    while True:
        if step_size < min_step_size:
            step_size = min_step_size
            break

        x = dist.rvs(n_samples)
        if target.dim == 1:
            x = x[:, np.newaxis]
        v = dist.rvs(n_samples)
        if target.dim == 1:
            v = v[:, np.newaxis]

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
