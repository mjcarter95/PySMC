from abc import ABC, abstractmethod

import autograd.numpy as np
from scipy.stats import multivariate_normal
from scipy.stats._multivariate import multivariate_normal_frozen

from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import normalise_weights
from pysmc.random import Site, as_particle_random
from pysmc.state import SMCState


def keyed_draws(distribution, draws, dim):
    """Draws of ``distribution`` for the particles of ``draws``, from keyed numbers, if it is a
    kind that maps uniforms or normals to its draws; None otherwise.

    The kinds are: an object with ``from_uniform(u)`` or ``from_normal(z)``, taking an array of
    shape (N, dim); and SciPy's frozen ``multivariate_normal``, as mean + L z with L the
    Cholesky factor of its covariance.
    """
    if callable(getattr(distribution, "from_uniform", None)):
        return np.reshape(
            distribution.from_uniform(draws.uniform(Site.INIT, size=(dim,))), (-1, dim)
        )
    if callable(getattr(distribution, "from_normal", None)):
        return np.reshape(distribution.from_normal(draws.normal(Site.INIT, size=(dim,))), (-1, dim))
    if isinstance(distribution, multivariate_normal_frozen):
        mean = np.asarray(distribution.mean, dtype=float)
        cov = np.asarray(distribution.cov, dtype=float)
        if mean.shape == (dim,) and cov.shape == (dim, dim):
            z = draws.normal(Site.INIT, size=(dim,))
            return mean + z @ np.linalg.cholesky(cov).T
    return None


class InitialiserBase(ABC):
    """Draws the initial particles of a run and gives them weights.

    Args:
        target: Target distribution.
        distribution: Distribution the initial particles are drawn from. Any object with
            ``rvs(size, random_state)``, returning ``size`` draws of the target's dimension,
            works, for example a frozen SciPy distribution. Initialisers that importance-weight
            the draws also need ``logpdf(x)``. Defaults to :meth:`default_distribution`.
        executor: Executor the sampler runs on. Defaults to a single process.
        rng: Keyed random numbers (a :class:`~pysmc.random.ParticleRandom`, or a seed or
            Generator for one) for the draws.
        gradients: Whether the state keeps the gradients of the log density (see
            :class:`~pysmc.state.SMCState`). The samplers pass ``proposal.uses_gradients``.
    """

    #: Whether :meth:`init` needs ``distribution.logpdf`` to weight the draws.
    requires_logpdf = True

    def __init__(self, target, distribution=None, executor=None, rng=None, *, gradients=True):
        if executor is None:
            executor = SequentialExecutor()
        if distribution is None:
            distribution = self.default_distribution(target)
        check_distribution(distribution, self.requires_logpdf)
        self.target = target
        self.distribution = distribution
        self.executor = executor
        self.rng = as_particle_random(rng)
        self.gradients = gradients

    def default_distribution(self, target):
        """N(0, I) in the target's dimension."""
        return multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))

    @abstractmethod
    def init(self, num_particles: int, num_iters: int = 0) -> SMCState:
        """Return the initial state of a run of ``num_iters`` iterations with ``num_particles``."""

    def _new_state(self, num_particles, num_iters):
        smc_state = SMCState(self.target, num_particles, self.executor, gradients=self.gradients)
        smc_state.num_iters = num_iters
        return smc_state

    def _draw(self, smc_state):
        """Draw this process's initial positions, with shape (local particles, dim)."""
        shape = (smc_state.num_particles_local, self.target.dim)
        # Each particle's draw is keyed by the event and its id, so it doesn't depend on how the
        # particles are split across processes. Known distributions are drawn vectorised from
        # keyed uniforms or normals; any other is drawn from a generator per particle, a loop
        # over the particles in Python, but only once per run.
        draws = self.rng.draws(smc_state.particle_ids)
        vectorised = keyed_draws(self.distribution, draws, shape[1])
        if vectorised is not None:
            return vectorised
        k = draws.k
        rows = []
        for particle_id in smc_state.particle_ids:
            generator = self.rng.generator(Site.INIT, k, particle_id)
            draw = self.distribution.rvs(size=1, random_state=generator)
            if np.size(draw) != shape[1]:
                raise ValueError(
                    f"initial_distribution.rvs(size=1) returned {np.size(draw)} values, "
                    f"expected one draw of dimension {shape[1]}."
                )
            rows.append(np.reshape(draw, (shape[1],)))
        return np.reshape(np.array(rows, dtype=float), shape)

    def _importance_weight(self, smc_state, phi=None):
        """Weight the particles by pi_phi(x) / q(x), with q the initial distribution.

        ``phi=None`` means the full target, evaluated without a ``phi`` argument. The weights
        are scaled by 1/N, so that ``logsumexp(log_weights)`` is the log of the
        importance-sampling estimate of the normalising constant of pi_phi.
        """
        tempered = {} if phi is None else {"phi": phi}
        smc_state.momenta = np.zeros_like(smc_state.positions)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions, **tempered)
        if self.gradients:
            smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions, **tempered)
        smc_state.log_weights = (
            smc_state.log_pdfs
            - np.reshape(self.distribution.logpdf(smc_state.positions), -1)
            - np.log(smc_state.num_particles)
        )
        smc_state.normalised_weights, smc_state.log_normalising_constant = normalise_weights(
            smc_state.log_weights, self.executor
        )
        return smc_state


def check_distribution(distribution, requires_logpdf=True):
    """Raise a TypeError if ``distribution`` can't be used as an initial distribution."""
    methods = ("rvs", "logpdf") if requires_logpdf else ("rvs",)
    missing = [m for m in methods if not callable(getattr(distribution, m, None))]
    if missing:
        raise TypeError(
            f"initial_distribution must have {' and '.join(methods)} methods, such as a frozen "
            f"SciPy distribution; {type(distribution).__name__} has no {', '.join(missing)}."
        )
