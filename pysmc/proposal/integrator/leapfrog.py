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

    def guess_initial_step_size(self):

        def test_step_size():
            dist = multivariate_normal(np.zeros(self.target.dim), np.eye(self.target.dim))
            x = dist.rvs()
            v = dist.rvs()
            lpdf = self.target.logpdf(x)
            grad_x = self.target.logpdfgrad(x)

            while np.isneginf(lpdf) or np.any(np.isneginf(grad_x)):
                x = dist.rvs()
                lpdf = self.target.logpdf(x)
                grad_x = self.target.logpdfgrad(x)

            x_prime, v_prime, grad_x_prime = self.step(x, v, grad_x)
            for _ in range(1, 5):
                x_prime, v_prime, grad_x_prime = self.step(
                    x_prime, v_prime, grad_x_prime
                )

            U = self.target.logpdf(x_prime) - (0.5 * np.dot(v_prime, v_prime))
            K = self.target.logpdf(x) - (0.5 * np.dot(v, v))
            acceptance_ratio = np.exp(U - K)
            acceptance_probability = min(1., acceptance_ratio)

            if np.random.uniform() > acceptance_probability: # Rejected
                return False
            return True

        while not test_step_size():
            self.step_size *= 0.5
            if self.step_size < 0.001:
                break

        if self.comm:
            self.step_size = self.comm.bcast(self.step_size, root=0)

        if self.comm is None or self.comm.Get_rank() == 0:
            print(f"Found initial step size: {self.step_size}")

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
