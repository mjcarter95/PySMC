import copy
from collections.abc import Mapping
from dataclasses import dataclass

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor

#: The roles a per-particle field can play; see :class:`Field`.
FIELD_KINDS = ("core", "cache", "inherited", "auxiliary")


def check_num_particles(num_particles, executor=None, name="num_particles"):
    """Raise a ValueError unless ``num_particles`` can be split across the executor's processes.

    It must be a positive integer. Under MPI it must also be a power of two, which the
    distributed resampling requires, and divide evenly across the processes, so every process
    holds the same number of particles.
    """
    num_procs = 1 if executor is None else executor.num_procs
    if isinstance(num_particles, bool) or not isinstance(num_particles, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {num_particles!r}.")
    if num_particles < 1:
        raise ValueError(f"{name} must be a positive integer, got {num_particles}.")
    if num_procs > 1:
        if num_particles & (num_particles - 1) != 0:
            raise ValueError(
                f"{name} must be a power of two when running on {num_procs} processes, "
                f"got {num_particles}."
            )
        if num_particles % num_procs != 0:
            raise ValueError(
                f"{name} must be a multiple of the number of processes ({num_procs}), "
                f"got {num_particles}."
            )


@dataclass(frozen=True)
class Field:
    """A named per-particle quantity held by :class:`SMCState`.

    The state stores each field as one array whose first axis is this process's particles, so
    the particles stay vectorised (structure of arrays).

    Args:
        name: Key of the field in the state, e.g. ``"step_size"``.
        shape: Shape of one particle's value: ``()`` for a scalar, ``(dim,)`` for a vector.
        dtype: NumPy dtype of the values.
        resample: Whether resampling moves the field with the particles. Fields that resampling
            resets (the weights) or that only describe the latest move are not moved.
        keep_old: Whether the state keeps the previous value, in ``state.old[name]``, when
            :meth:`SMCState.update_samples` or :meth:`SMCState.update_weights` replaces it.
        kind: The field's role, which decides how a move may use it:

            - ``"core"``: the particle itself and its weight (position, weights).
            - ``"cache"``: a deterministic function of the position, computed once at each
              accepted position and moved with the particle (log density, gradient, Hessian).
            - ``"inherited"``: set from the particle's history or the population before a move
              and frozen during it (a step size tuned per particle, a lagged metric).
            - ``"auxiliary"``: drawn afresh from a known p(a | x) at each move (momentum).
    """

    name: str
    shape: tuple = ()
    dtype: object = float
    resample: bool = True
    keep_old: bool = False
    kind: str = "cache"

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"Field name must be a non-empty string, got {self.name!r}.")
        object.__setattr__(self, "shape", tuple(int(s) for s in self.shape))
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        if self.kind not in FIELD_KINDS:
            raise ValueError(f"Field kind must be one of {FIELD_KINDS}, got {self.kind!r}.")

    def empty(self, num):
        """An array for ``num`` particles: NaN for floating-point fields, zero otherwise."""
        fill = np.nan if np.issubdtype(self.dtype, np.inexact) else 0
        return np.full((num, *self.shape), fill, dtype=self.dtype)


class Particle(Mapping):
    """Read-only view of one particle: maps each field name to that particle's value.

    Values are views onto the state's arrays (scalars for scalar fields), marked read-only, so
    they reflect the state at the time of access and can't change it.
    """

    def __init__(self, state, index):
        self._state = state
        self._index = index

    def __getitem__(self, name):
        value = self._state[name][self._index]
        if isinstance(value, np.ndarray):
            value = value.view()
            value.flags.writeable = False
        return value

    def __iter__(self):
        return iter(self._state.fields)

    def __len__(self):
        return len(self._state.fields)

    def __repr__(self):
        return f"Particle({self._index}, fields={list(self)})"


class _OldValues(Mapping):
    """``state.old``: the previous values of the fields registered with ``keep_old=True``."""

    def __init__(self, state):
        self._state = state

    def __getitem__(self, name):
        return self._state._old[name]

    def __setitem__(self, name, value):
        self._state._old[name] = self._state._checked(name, value)

    def __iter__(self):
        return iter(self._state._old)

    def __len__(self):
        return len(self._state._old)


def _legacy(name, old=False, doc=""):
    """A property for one of the original attribute names, over a registered field."""

    if old:

        def getter(self):
            return self._old[name]

        def setter(self, value):
            self._old[name] = self._checked(name, value)
    else:

        def getter(self):
            return self._data[name]

        def setter(self, value):
            self._data[name] = self._checked(name, value)

    return property(getter, setter, doc=doc)


class SMCState:
    """The particles of an SMC run and their associated quantities.

    **Fields.** Every per-particle quantity is a registered :class:`Field`, stored as one array
    over this process's particles and read or written as ``state[name]``. The core fields are
    ``position``, ``momentum``, ``log_pdf``, ``grad``, ``log_weight`` and
    ``normalised_weight``. A component that needs more per-particle state registers it with
    :meth:`register`; resampling, :meth:`copy` and MPI then handle it with no further code.
    ``state[i]`` is a read-only :class:`Particle` view of particle ``i``, and ``state.old[name]``
    the previous value of a field registered with ``keep_old=True``. The original attribute
    names (``positions``, ``log_pdfs``, ``positions_old``, ...) remain as properties.

    **Temperature convention.** ``phi`` is the temperature of the target the particles are
    weighted for, and ``phi_old`` that of the previous iteration. Both default to 1, and
    ``phi = 1`` means the full, untempered target (see :class:`~pysmc.target.base.TargetBase`).
    The fixed-target samplers never change them, so every target evaluation there is at
    ``phi = 1``. The weight update relies on this: when ``phi == phi_old`` the asymptotic
    L-kernel leaves the weights unchanged. Only the tempered sampler moves ``phi`` from its
    first temperature up to 1.

    **Gradients.** With ``gradients=True`` (the default) the state keeps the gradient of the log
    density at every particle in ``log_pdf_grads``. Only gradient-based proposals (HMC, NUTS)
    need it; with ``gradients=False``, as the samplers use for the random walk, the target's
    ``logpdfgrad`` is never called (it need not exist) and ``log_pdf_grads`` is NaN.
    """

    def __init__(self, target, num_particles, executor=None, gradients=True):
        if executor is None:
            executor = SequentialExecutor()
        check_num_particles(num_particles, executor)
        self.target = target
        self.num_particles = num_particles
        self.num_iters = 0
        self.executor = executor
        self.num_particles_local = self.num_particles // self.executor.num_procs
        self.gradients = gradients

        self._fields = {}
        self._data = {}
        self._old = {}
        dim = (target.dim,)
        for field in (
            Field("position", dim, resample=True, keep_old=True, kind="core"),
            Field("momentum", dim, resample=True, keep_old=True, kind="auxiliary"),
            Field("log_pdf", resample=True, keep_old=True, kind="cache"),
            Field("grad", dim, resample=True, keep_old=True, kind="cache"),
            Field("log_weight", resample=False, kind="core"),
            Field("normalised_weight", resample=False, keep_old=True, kind="core"),
        ):
            self.register(field)

        # Current state
        self.k = 0
        self.phi = 1.0
        self.recycling_constant = 1.0
        self.log_normalising_constant = 0.0

        # Old state
        self.phi_old = 1.0

        # Diagnostics of the latest iteration. The proposal sets ``acceptance_rate``, the
        # probability that each particle's move was taken (1 for proposals with no accept/reject
        # step). Whatever resamples the particles sets ``resampled`` at every iteration.
        self.acceptance_rate = np.ones(self.num_particles_local)
        self.resampled = False

    # ------------------------------------------------------------------ field registry

    def register(self, field, value=None):
        """Add a per-particle field, and return it.

        The new field starts at ``value`` (broadcast to every particle) or, if ``value`` is
        None, at NaN (floating-point) or zero (other dtypes). Registering a field that is
        already registered with the same definition does nothing beyond setting ``value``, so
        components can register their fields every time they run; a different definition under
        the same name raises a ValueError.
        """
        if not isinstance(field, Field):
            raise TypeError(f"register expects a Field, got {type(field).__name__}.")
        existing = self._fields.get(field.name)
        if existing is not None and existing != field:
            raise ValueError(
                f"Field {field.name!r} is already registered as {existing}; cannot register "
                f"it again as {field}."
            )
        if existing is None:
            self._fields[field.name] = field
            self._data[field.name] = field.empty(self.num_particles_local)
            if field.keep_old:
                self._old[field.name] = field.empty(self.num_particles_local)
        if value is not None:
            full = (self.num_particles_local, *field.shape)
            self[field.name] = np.array(np.broadcast_to(value, full), dtype=field.dtype)
        return field

    @property
    def fields(self):
        """The registered fields, by name, in registration order."""
        return dict(self._fields)

    @property
    def old(self):
        """Previous values of the fields registered with ``keep_old=True``, by name."""
        return _OldValues(self)

    def __contains__(self, name):
        return name in self._fields

    def __getitem__(self, key):
        """``state[name]`` is a field's array; ``state[i]`` is a view of particle ``i``."""
        if isinstance(key, str):
            try:
                return self._data[key]
            except KeyError:
                raise KeyError(f"No field {key!r}; registered: {list(self._fields)}.") from None
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            n = self.num_particles_local
            if not -n <= key < n:
                raise IndexError(f"Particle index {key} out of range for {n} particles.")
            return Particle(self, int(key) % n)
        raise TypeError(f"State keys are field names or particle indices, got {key!r}.")

    def __setitem__(self, name, value):
        self._data[name] = self._checked(name, value)

    def _checked(self, name, value):
        """``value`` as an array of the field's shape and dtype, or raise."""
        try:
            field = self._fields[name]
        except KeyError:
            raise KeyError(f"No field {name!r}; register it first.") from None
        value = np.asarray(value)
        expected = (self.num_particles_local, *field.shape)
        if value.shape != expected:
            raise ValueError(
                f"Field {name!r} must have shape {expected} (this process's particles, then "
                f"{field.shape}), got {value.shape}."
            )
        if value.dtype != field.dtype:
            if not np.can_cast(value.dtype, field.dtype, casting="same_kind"):
                raise TypeError(
                    f"Field {name!r} has dtype {field.dtype}; cannot store {value.dtype} in it."
                )
            value = value.astype(field.dtype)
        return value

    @property
    def particle_ids(self):
        """Global ids of this process's particles: their slots ``rank * N_local + i``.

        Every process holds an equal, contiguous block of slots, and resampling refills the
        slots in place, so a slot's id never changes. Random draws are keyed by these ids (see
        :mod:`pysmc.random`), which keeps them independent of the number of processes.
        """
        n = self.num_particles_local
        return self.executor.rank * n + np.arange(n)

    def resampled_fields(self):
        """Names of the fields that resampling moves with the particles."""
        return [name for name, field in self._fields.items() if field.resample]

    # ------------------------------------------------------------------ original names

    positions = _legacy("position", doc="Positions of this process's particles, (N_local, dim).")
    momenta = _legacy("momentum", doc="Momenta of the latest move, (N_local, dim).")
    log_pdfs = _legacy("log_pdf", doc="Log target density at each position, at ``phi``.")
    log_pdf_grads = _legacy("grad", doc="Gradient of the log density, or NaN without gradients.")
    log_weights = _legacy("log_weight", doc="Unnormalised log weights.")
    normalised_weights = _legacy("normalised_weight", doc="Weights normalised over all processes.")
    positions_old = _legacy("position", old=True)
    momenta_old = _legacy("momentum", old=True)
    log_pdfs_old = _legacy("log_pdf", old=True)
    log_pdf_grads_old = _legacy("grad", old=True)
    normalised_weights_old = _legacy("normalised_weight", old=True)

    # ------------------------------------------------------------------ updates

    @property
    def ess(self):
        """Effective Sample Size (ESS) computed from normalised weights."""
        return 1 / self.executor.reduce(np.sum(np.square(self.normalised_weights)))

    def _shift(self, name, value):
        """Keep the current value of ``name`` as its old value, then set it to ``value``."""
        value = self._checked(name, value)
        if self._fields[name].keep_old:
            self._old[name] = self._data[name]
        self._data[name] = value

    def update_samples(self, positions, momenta, log_pdfs=None, log_pdf_grads=None):
        """Move the particles to ``positions``, keeping the current values as the old ones.

        A proposal that has already evaluated the target at ``positions`` (at ``phi``) can pass
        the log densities and gradients, so they aren't evaluated again. Gradients are ignored
        if the state keeps none.
        """
        self._shift("position", positions)
        self._shift("momentum", momenta)
        if log_pdfs is None:
            log_pdfs = self.target.logpdf(positions, phi=self.phi)
        self._shift("log_pdf", log_pdfs)
        if log_pdf_grads is None or not self.gradients:
            log_pdf_grads = self.log_pdf_grads_at(positions)
        self._shift("grad", log_pdf_grads)

    def log_pdf_grads_at(self, positions):
        """Gradients of the log density at ``positions``, or NaN if the state keeps none."""
        if not self.gradients:
            return self._no_gradients(len(positions))
        return self.target.logpdfgrad(positions, phi=self.phi)

    def _no_gradients(self, num=None):
        num = self.num_particles_local if num is None else num
        return np.full((num, self.target.dim), np.nan)

    def update_weights(self, log_weights, log_normalising_constant, normalised_weights):
        self["log_weight"] = log_weights
        self.log_normalising_constant = log_normalising_constant
        self._shift("normalised_weight", normalised_weights)

    def copy(self):
        """Return a snapshot of the state that does not share any arrays with it.

        Every field, every old value and every other NumPy array attribute is copied, so
        changing this state in place afterwards leaves the snapshot unchanged. ``target`` and
        ``executor`` are kept shared rather than deep-copied: the target may wrap a compiled
        model and the executor an MPI communicator.
        """
        new = copy.copy(self)
        for name, value in vars(self).items():
            if isinstance(value, np.ndarray):
                setattr(new, name, value.copy())
        new._fields = dict(self._fields)
        new._data = {name: value.copy() for name, value in self._data.items()}
        new._old = {name: value.copy() for name, value in self._old.items()}
        return new
