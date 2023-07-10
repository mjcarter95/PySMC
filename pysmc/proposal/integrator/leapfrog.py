import autograd.numpy as np
from scipy.stats import multivariate_normal


class LeapfrogIntegrator:
    """Leapfrog integrator for continuous target distributions.

    Simulate the Hamiltonian dynamics of a set of particles using
    the Leapfrog integrator. See [1] for more details.

    [1] https://mc-stan.org/docs/2_19/reference-manual/sampling.html

    Attributes:
        target: Target distribution.
        step_size: Step size of leapfrog integrator.
    """

    def __init__(self, target, step_size: float, comm=None):
        self.target = target
        self.step_size = step_size
        self.comm = comm

    def guess_initial_step_size(self, threshold=0.5, n_samples=50, n_leapfrog_steps=5):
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
        min_step_size = 1e-3
        dist = multivariate_normal(np.zeros(self.target.dim), np.eye(self.target.dim))
        while True:
            if self.step_size < min_step_size:
                self.step_size = min_step_size
                break

            x = dist.rvs(n_samples)
            v = dist.rvs(n_samples)
            grad_x = self.target.logpdfgrad(x)

            x_prime, v_prime, grad_x_prime = self.step(x, v, grad_x)

            with np.errstate(all='ignore'):
                for _ in range(1, n_leapfrog_steps):
                    x_prime, v_prime, grad_x_prime = self.step(x_prime, v_prime, grad_x_prime)

            grad_x_prime[np.isnan(grad_x_prime)] = np.inf
            if np.all(np.isinf(grad_x_prime)):
                self.step_size *= 0.5
                continue

            accepted = [False] * 100
            for i in range(n_samples):
                U = self.target.logpdf(x_prime[i]) - (0.5 * np.dot(v_prime[i], v_prime[i]))
                K = self.target.logpdf(x[i]) - (0.5 * np.dot(v[i], v[i]))
                acceptance_ratio = np.exp(U - K)
                acceptance_probability = min(1., acceptance_ratio)

                if np.random.uniform() <  acceptance_probability:
                    accepted[i] = True

            n_accepted = np.sum(accepted)
            acceptance_rate = n_accepted / n_samples

            if acceptance_rate > threshold:
                break

            self.step_size *= 0.8

        if self.comm:
            self.step_size = self.comm.bcast(self.step_size, root=0)

        if self.comm is None or self.comm.Get_rank() == 0:
            print(f"Found initial step size: {self.step_size}")


    def adapt_step_size(self, x_cond, x_new):
        Tol = 1e-4

        index = np.all(x_new != x_cond, axis=1)
        x_shift = x_new[index] - x_cond[index]

        if len(x_shift) == 0:
            h_new = self.step_size
        else:
            h_new = self.step_size * np.abs(Tol / np.linalg.norm(x_shift, axis=1)) ** 0.25
            if np.any(np.isnan(h_new)) or np.any(np.isinf(h_new)):
                h_new = self.step_size
        
        self.step_size = np.mean(h_new)

    def step(self, x_cond, v_cond, grad_x, phi: float = 1.0):
        """
        Description:
            Perform a single Leapfrog step.

        Args:
            x_cond: Current particle positions.
            v_cond: Current particle velocities.
            grad_x: Current particle gradients.
            phi: Temperature of the target distribution.

        Returns:
            x_prime: Updated particle positions.
            v_prime: Updated particle velocities.
            grad_x_prime: Updated particle gradients.
        """

        v_prime = np.add(v_cond, (self.step_size / 2) * grad_x)
        x_prime = np.add(x_cond, self.step_size * v_prime)
        grad_x = phi * self.target.logpdfgrad(x_prime)
        v_prime = np.add(v_prime, (self.step_size / 2) * grad_x)

        return x_prime, v_prime, grad_x  # type: ignore
