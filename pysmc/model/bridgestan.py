import json
import warnings

import autograd.numpy as np
import bridgestan as bs

from pysmc.executor.sequential import SequentialExecutor


def load_ground_truth(ground_truth_path):
    """Load reference posterior values from a ``.params`` file.

    Each line holds a parameter name, its posterior mean and its posterior standard deviation.

    Args:
        ground_truth_path: Path to the ``.params`` file.

    Returns:
        Tuple of arrays (mean, standard deviation), one value per parameter.
    """
    true_mean = []
    true_sd = []
    with open(ground_truth_path) as f:
        for line in f:
            _, mean, sd = line.split()[:3]
            true_mean.append(float(mean))
            true_sd.append(float(sd))

    return np.array(true_mean), np.array(true_sd)


class StanModel:
    """A Stan model as a PySMC target, through BridgeStan.

    The model is compiled once (on rank 0 under MPI) and its data loaded into memory. A model is
    tempered through a ``phi`` entry in its data: the Stan program multiplies its likelihood by
    ``phi``. When a log density is requested at a new temperature, the model is rebuilt in
    memory from the compiled library and the data with the new ``phi``, which takes well under a
    millisecond. The data file is never written.

    BridgeStan evaluates one point per call, so a batch of N points is N calls, one after
    another. :meth:`logpdf_and_grad` gets the log density and its gradient from one call, which
    gradient-based proposals use.

    **No multi-threading.** Within a process the points are evaluated on one thread; to use
    several cores, run under MPI. Threads are not supported for now:

    - Stan's autodiff is only thread-safe in a library compiled with ``STAN_THREADS``.
    - With BridgeStan 2.9.0, even such a library segfaults in ``log_density`` (with
      ``propto=True``) on a thread that hasn't yet evaluated a gradient.
    - A process that loads both a ``STAN_THREADS`` library and a normal one can segfault, in
      either order, even before any thread runs (seen with ``low_dim_gauss_mix``).

    With a ``STAN_THREADS`` build, threads gave up to 2.6x for an expensive model (``irt_2pl``)
    and nothing for cheap ones, where the per-call Python overhead dominates. They may be added
    in future, but how threads and MPI processes share the cores needs thinking through first.

    Args:
        model_name: Name of the model.
        model_path: Path to the ``.stan`` file.
        data_path: Path to the data, a JSON file. Optional for models without data.
        executor: Executor the sampler runs on. Defaults to a single process.
    """

    def __init__(self, model_name, model_path, data_path=None, executor=None):
        if executor is None:
            executor = SequentialExecutor()
        self.model_name = model_name
        self.model_path = model_path
        self.data_path = data_path
        self.executor = executor

        # Compile (or check the compiled library) once, on rank 0, and share its path.
        model_lib = None
        if self.executor.rank == 0:
            model_lib = str(bs.compile_model(model_path))
        self.model_lib = self.executor.bcast(model_lib)

        self.data = {}
        if data_path:
            with open(data_path) as f:
                self.data = json.load(f)
        self.temperable = "phi" in self.data

        self.last_phi = 1.0
        self.stan_model = self._build(1.0)

        self.dim = self.stan_model.param_unc_num()
        self.constrained_dim = self.stan_model.param_num(include_tp=True, include_gq=True)
        self.param_names = self.stan_model.param_names()

    def logpdf(self, x, phi=1.0, propto=True, jacobian=True):
        """
        Calculate the log density of the target distribution at x

        Args:
            x: Unconstrained parameter values to evaluate the log density at
            phi: The temperature of the target distribution
            propto: Whether to drop constant terms from the log density
            jacobian: Whether to include terms for constrained parameters in the log density


        Returns:
            The log density of the target distribution at x (or an array of log densities if x
            is a 2D array of samples)
        """

        self._set_phi(phi)
        x = np.asarray(x, dtype=float)
        xs = np.atleast_2d(x)
        log_pdfs = np.zeros(len(xs))

        for i, xi in enumerate(xs):
            try:
                log_pdfs[i] = self.stan_model.log_density(xi, propto=propto, jacobian=jacobian)
            except Exception:
                log_pdfs[i] = -np.inf
        return log_pdfs[0] if x.ndim == 1 else log_pdfs

    def logpdfgrad(self, x, phi=1.0, propto=True, jacobian=True):
        """
        Calculate the gradient of the log density of the target distribution at x

        Args:
            x: Unconstrained parameter values to evaluate the gradient of the log density at
            phi: The temperature of the target distribution
            propto: Whether to drop constant terms from the log density
            jacobian: Whether to include terms for constrained parameters in the log density

        Returns:
            The gradient of the log density of the target distribution at x (or a 2D array of
            gradients if x is a 2D array of samples)
        """

        _, grads = self.logpdf_and_grad(x, phi=phi, propto=propto, jacobian=jacobian)
        return grads

    def logpdf_and_grad(self, x, phi=1.0, propto=True, jacobian=True):
        """
        Calculate the log density and its gradient at x, with one Stan evaluation per point

        Args:
            x: Unconstrained parameter values, one point or a 2D array of points
            phi: The temperature of the target distribution
            propto: Whether to drop constant terms from the log density
            jacobian: Whether to include terms for constrained parameters in the log density

        Returns:
            Tuple (log density, gradient): a scalar and a 1D array for one point, or arrays of
            shape (N,) and (N, dim) for N points. Where Stan raises an error, the log density
            is -inf and the gradient is -inf in every component.
        """

        self._set_phi(phi)
        x = np.asarray(x, dtype=float)
        xs = np.atleast_2d(x)
        log_pdfs = np.zeros(len(xs))
        grads = np.zeros((len(xs), self.dim))

        for i, xi in enumerate(xs):
            try:
                log_pdfs[i], _ = self.stan_model.log_density_gradient(
                    xi, out=grads[i], propto=propto, jacobian=jacobian
                )
            except Exception:
                log_pdfs[i] = -np.inf
                grads[i] = -np.inf

        if x.ndim == 1:
            return log_pdfs[0], grads[0]
        return log_pdfs, grads

    def constrain(self, x, include_tparams=True, include_gqs=True):
        """
        Constrain the parameters to the support of the target distribution

        Args:
            x: Unconstrained parameter values to constrain
            include_tparams: Whether to include the transformed parameters
            include_gqs: Whether to include the generated quantities

        Returns:
            The constrained parameter values (or a 2D array of constrained parameters if x is a 2D
            array of samples)
        """

        stan_rng = self.stan_model.new_rng(seed=0)
        if x.ndim == 1:
            try:
                constrained_sample = self.stan_model.param_constrain(
                    x, include_tp=include_tparams, include_gq=include_gqs, rng=stan_rng
                )
                return np.array(constrained_sample)
            except Exception:
                return np.full(self.constrained_dim, 0.0)
        else:
            constrained_samples = np.zeros([x.shape[0], self.constrained_dim])
            for i in range(x.shape[0]):
                try:
                    constrained_samples[i] = self.stan_model.param_constrain(
                        x[i], include_tp=include_tparams, include_gq=include_gqs, rng=stan_rng
                    )
                except Exception:
                    constrained_samples[i] = np.full(self.constrained_dim, 0.0)
            return np.array(constrained_samples)

    def _set_phi(self, phi):
        """Use the model at temperature ``phi``, rebuilding it in memory if ``phi`` changed."""
        if phi == self.last_phi:
            return
        if not self.temperable:
            raise ValueError(
                f"Stan model {self.model_name!r} has no 'phi' in its data, so it can't be "
                f"evaluated at phi = {phi}. To temper it, declare `real<lower=0, upper=1> phi;` "
                "in its data block, multiply the likelihood by phi, and add phi to the data."
            )
        self.stan_model = self._build(phi)
        self.last_phi = phi

    def _build(self, phi):
        """Instantiate the compiled model with the data and, if the model is tempered, ``phi``."""
        data = {**self.data, "phi": phi} if self.temperable else self.data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return bs.StanModel(self.model_lib, json.dumps(data) if data else "")
