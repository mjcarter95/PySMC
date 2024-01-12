import autograd.numpy as np


class LeapfrogIntegrator:
    """Leapfrog integrator for continuous target distributions.

    Simulate the Hamiltonian dynamics of a set of particles using
    the Leapfrog integrator. See [1] for more details.

    [1] https://mc-stan.org/docs/2_19/reference-manual/sampling.html

    Attributes:
        target: Target distribution.
        step_size: Step size of leapfrog integrator.
        inverse_mass_matrix: Inverse mass matrix of the target distribution.
    """

    def __init__(self, target, step_size: float, inverse_mass_matrix=None, comm=None):
        self.target = target
        self.step_size = step_size
        self.inverse_mass_matrix = np.eye(target.dim) if inverse_mass_matrix is None else inverse_mass_matrix
        self.comm = comm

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
        _v_prime = np.zeros_like(v_prime)
        for i in range(v_prime.shape[0]):
            _v_prime[i] = np.dot(self.inverse_mass_matrix, v_prime[i])
        x_prime = np.add(x_cond, self.step_size * _v_prime)
        grad_x = self.target.logpdfgrad(x_prime, phi=phi)
        v_prime = np.add(v_prime, (self.step_size / 2) * grad_x)

        return x_prime, v_prime, grad_x  # type: ignore