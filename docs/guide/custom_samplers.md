# Building a custom sampler

The top-level samplers are thin wrappers that pick components and wire them into an *engine*. You can do the same with your own choice of components, or with components you write yourself.

## The components

| Component | Base class | Built-in | Role |
|---|---|---|---|
| Initialiser | {class}`~pysmc.initialise.InitialiserBase` | `GaussianInitialiser`, `TemperedInitialiser`, `UniformInitialiser` | Draws and weights the initial particles. |
| Proposal (forward kernel) | {class}`~pysmc.proposal.ProposalBase` | `RWProposal`, `HMCProposal`, `NUTSProposal` and their `Unadjusted*` versions | Moves the particles. |
| L-kernel | {class}`~pysmc.lkernel.LKernelBase` | `ForwardLKernel`, `GaussianApproxLKernel`, `GaussianApproxLOOLKernel`, `GaussianMixtureApproxLKernel`, `AsymptoticLKernel` | Backward kernel in the weight update. |
| Recycling | {class}`~pysmc.recycling.RecyclingBase` | `NoRecycling`, `ESSRecycling`, `CESSRecycling`, `NCRecycling`, `BNCRecycling` | Combines estimates across iterations. |
| Tempering | {class}`~pysmc.tempering.TemperingBase` | `LinearTempering`, `AdaptiveTempering` | Chooses each temperature. |
| Executor | — | `SequentialExecutor`, `MPIExecutor` | Runs the reductions over processes. |

There are two engines:

- {class}`pysmc.smc_sampler.SMCSampler`: fixed target. Each iteration resamples if needed, moves, updates the weights with the L-kernel, then records estimates.
- {class}`pysmc.tempered_smc_sampler.TemperedSMCSampler`: tempered target. Each iteration sets the next `phi`, reweights, resamples if needed, then moves with a `pi_phi`-invariant kernel. The L-kernel is always the asymptotic one.

:::{note}
The engines share their names with the top-level samplers in `pysmc`. Import them under an alias, as below.
:::

The examples use the `LinearRegression` target from [Building models](models.md) and

```python
import autograd.numpy as np
from scipy.stats import multivariate_normal

prior = multivariate_normal(np.zeros(3), 100 * np.eye(3))
```

## Running an engine directly

```python
from pysmc.executor.sequential import SequentialExecutor
from pysmc.initialise import GaussianInitialiser
from pysmc.random import ParticleRandom
from pysmc.lkernel import GaussianApproxLKernel
from pysmc.proposal import UnadjustedHMCProposal
from pysmc.recycling import ESSRecycling
from pysmc.smc_sampler import SMCSampler as SMCEngine, SMCStatistics

executor = SequentialExecutor()
rng = ParticleRandom(42)  # keyed random numbers, shared by the components

proposal = UnadjustedHMCProposal(target, step_size=0.02, num_steps=10, rng=rng)
lkernel = GaussianApproxLKernel(executor=executor)
recycling = ESSRecycling(executor=executor)
initialiser = GaussianInitialiser(
    target, prior, executor=executor, rng=rng, gradients=proposal.uses_gradients
)
engine = SMCEngine(target, proposal, lkernel, recycling, executor=executor, rng=rng)

num_particles, num_iters = 256, 30
state = initialiser.init(num_particles, num_iters)
stats = SMCStatistics(num_particles, target.dim, executor)
state, stats = engine.sample(state, stats, num_iters)
```

Pass `gradients=proposal.uses_gradients` to the initialiser. With `False` (random walk), `logpdfgrad` is never called.

## Packaging it as a sampler

Subclass {class}`~pysmc.SamplerBase` to get `run()`, seeding, argument checks and the standard attributes. Set the components in `__init__`:

```python
from pysmc import SamplerBase


class HMCGaussianLSampler(SamplerBase):
    def __init__(
        self, target, step_size, num_steps, initial_distribution=None, executor=None, seed=None
    ):
        super().__init__(target, executor, seed)  # sets self.executor and self.rng
        self.forward_kernel = UnadjustedHMCProposal(
            target, step_size=step_size, num_steps=num_steps, rng=self.rng
        )
        self.lkernel = GaussianApproxLKernel(executor=self.executor)
        self.recycling = ESSRecycling(executor=self.executor)
        self.initialiser = GaussianInitialiser(
            target, initial_distribution, executor=self.executor, rng=self.rng, gradients=True
        )
        self.engine = SMCEngine(
            target,
            self.forward_kernel,
            self.lkernel,
            self.recycling,
            executor=self.executor,
            rng=self.rng,
        )


sampler = HMCGaussianLSampler(target, 0.02, 10, initial_distribution=prior, seed=1)
state, stats = sampler.run(num_samples=256, num_iters=30)
```

The default `run()` calls `initialiser.init`, creates an `SMCStatistics` and calls `engine.sample`. For a tempered engine, override `_new_statistics` (see the [full example](#a-full-tempered-example)). Override `_run` to add a warm-up phase, as {class}`~pysmc.AdaptiveSMCSampler` does.

## Writing your own components

### Tempering scheme

Implement `calculate_phi(state)`: set `state.phi_old` to the current `state.phi`, and `state.phi` to the next temperature. `state.k` is the iteration (0 in the initialiser, then 1 … `num_iters`), and `state.num_iters` is the run length.

```python
from pysmc.tempering import TemperingBase


class GeometricTempering(TemperingBase):
    """phi_k = phi_1 ** (1 - k / (K - 1)): geometric from phi_1 up to 1."""

    def __init__(self, phi_1=1e-4, executor=None):
        super().__init__(executor)
        self.phi_1 = phi_1

    def calculate_phi(self, smc_state):
        k, K = smc_state.k, smc_state.num_iters
        smc_state.phi_old = smc_state.phi
        smc_state.phi = min(1.0, self.phi_1 ** (1 - k / (K - 1)))
        return smc_state
```

Clip at 1: the engine calls the scheme once more than there are iterations. If the schedule hasn't reached `phi = 1` by the last iteration, the engine raises a `UserWarning`.

### Recycling scheme

Implement `calculate_constant(state)` to set `state.recycling_constant` for the iteration. The base class then combines the estimates with weights proportional to the constants. Set the class attribute `log_constants = True` if your constants are log-scale, as for NC. The engine calls it once per iteration, after the weight update. Here is a scheme that discards a burn-in and averages the rest equally:

```python
from pysmc.recycling import RecyclingBase


class BurnInRecycling(RecyclingBase):
    def __init__(self, burn_in, executor=None):
        super().__init__(executor)
        self.burn_in = burn_in
        self.k = 0

    def calculate_constant(self, smc_state):
        smc_state.recycling_constant = 0.0 if self.k < self.burn_in else 1.0
        self.k += 1
        return smc_state
```

In tempered runs, the engine reweights every iteration's particles to `phi = 1` and passes them to the recycling scheme afterwards. See {func}`pysmc.importance_sampling.estimate_moments_tempered`.

### Proposal

Implement `propose(state)` and `logpdf(state)`, and set `uses_gradients`. In `propose`:

- start from `state.positions`, `state.log_pdfs` and (if `uses_gradients`) `state.log_pdf_grads`, all at the current `state.phi`;
- evaluate the target at `phi=state.phi`;
- call `state.update_samples(positions, momenta, log_pdfs=..., log_pdf_grads=...)`, which keeps the previous values as `*_old`;
- set `state.acceptance_rate`, one value per particle;
- draw random numbers from `self.rng.draws(state.particle_ids)`, once per move, at your own draw sites (integers from `pysmc.random.FIRST_USER_SITE` up). Each particle's draws are then keyed by its global id, so they don't depend on how the particles are split across processes. Don't draw for a subset of the particles from a separate call: index the move's draws instead (`draws[active]`), and tell repeated draws at one site apart with `sub` and `step`.

Optionally, set `last_cost` (target evaluations per particle, for the tempered statistics) and `last_divergent` (a boolean per particle, counted in `stats.num_divergent`). A proposal without `last_divergent` counts as having no divergent moves.

A move with accept/reject, which leaves `pi_phi` invariant, works with the tempered engine and with the fixed-target engine plus `AsymptoticLKernel` (as `MCMCSampler` does). For example, MALA:

```python
from pysmc.proposal import ProposalBase
from pysmc.random import FIRST_USER_SITE, as_particle_random

MALA_STEP, MALA_ACCEPT = FIRST_USER_SITE, FIRST_USER_SITE + 1  # this component's draw sites


class MALAProposal(ProposalBase):
    uses_gradients = True

    def __init__(self, target, step_size, rng=None):
        self.target = target
        self.step_size = step_size
        self.rng = as_particle_random(rng)
        self.last_cost = None  # target evaluations per particle, for the tempered statistics

    def _log_q(self, x_to, x_from, grad_from):
        mean = x_from + 0.5 * self.step_size**2 * grad_from
        return -0.5 * np.sum((x_to - mean) ** 2, axis=1) / self.step_size**2

    def propose(self, smc_state):
        x, lp, g = smc_state.positions, smc_state.log_pdfs, smc_state.log_pdf_grads
        n = len(x)
        draws = self.rng.draws(smc_state.particle_ids)  # this move's draws, keyed by particle
        z = draws.normal(MALA_STEP, size=(x.shape[1],))
        x_new = x + 0.5 * self.step_size**2 * g + self.step_size * z
        lp_new = self.target.logpdf(x_new, phi=smc_state.phi)
        g_new = self.target.logpdfgrad(x_new, phi=smc_state.phi)

        log_alpha = lp_new - lp + self._log_q(x, x_new, g_new) - self._log_q(x_new, x, g)
        accept = np.log(draws.uniform(MALA_ACCEPT)) < log_alpha

        smc_state.update_samples(
            np.where(accept[:, None], x_new, x),
            np.zeros_like(x),
            log_pdfs=np.where(accept, lp_new, lp),
            log_pdf_grads=np.where(accept[:, None], g_new, g),
        )
        smc_state.acceptance_rate = accept.astype(float)
        self.last_cost = np.ones(n, dtype=int)
        return smc_state

    def logpdf(self, smc_state):
        return self._log_q(
            smc_state.positions, smc_state.positions_old, smc_state.log_pdf_grads_old
        )
```

:::{warning}
**Moves without accept/reject** need an L-kernel, and the weight update chooses how to evaluate it by type: a subclass of `UnadjustedRWProposal` is treated as a move in position space, and anything else as an HMC-style move with `momenta` and a `momentum_proposal`. A custom position-space move should therefore subclass `UnadjustedRWProposal` and override `rvs`, `logpdf` and `reverse_logpdf`. A custom L-kernel subclasses `LKernelBase` and implements `calculate_rw` and `calculate_hmc`; every L-kernel other than `AsymptoticLKernel` is used in the weight update (see `pysmc/weight_updater.py`).
:::

### Per-particle state

A component that keeps a value per particle, such as a step size tuned for each particle, registers it as an attribute of the state rather than keeping its own array. Resampling then moves it with its particle, `state.copy()` copies it, and under MPI it travels with the particle between processes, bit for bit whatever its dtype:

```python
from pysmc.state import ParticleAttribute

STEP_SIZE = ParticleAttribute("step_size", kind="inherited")

state.register(STEP_SIZE, 0.1)  # one value per particle on this process, all 0.1
state["step_size"]  # (N_local,) array
state["step_size"] = new_values  # checked against the attribute's shape and dtype
state[3]["step_size"]  # read-only view of particle 3
```

`ParticleAttribute` takes the per-particle `shape` (`()` for a scalar, `(dim,)` for a vector), the `dtype`, whether `resample` moves it with the particles (default yes), whether to `keep_old` the previous value in `state.old[name]` when `update_samples` replaces it, and its `kind`:

- `"cache"`: a deterministic function of the position, computed once at each accepted position and moved with the particle so it isn't recomputed (the log density and gradient);
- `"inherited"`: set from the particle's history or the population before a move, and frozen during it (a per-particle step size, a metric from the previous iteration). A pi-invariant move stays pi-invariant;
- `"auxiliary"`: drawn afresh from a known p(a | x) at each move (the momentum). The weight or acceptance ratio needs the factor p(a' | x') / p(a | x).

The state's own attributes are `position`, `momentum`, `log_pdf`, `grad`, `log_weight` and `normalised_weight`; `state.positions`, `state.log_pdfs`, `state.positions_old` and the other property names are the same arrays. Registering an attribute that already exists with the same definition does nothing, so a component can register its attributes every time it runs.

### Sums over the particles

Compute population quantities with the executor's reductions, which sum over this process's particles and then over the processes: `executor.total(x)` (the sum along the particle axis), `executor.weighted_sum(x, w)`, `executor.logsumexp(x, where=mask)`, `executor.ess(w)` and `executor.weighted_mean_covar(X, w)`. `executor.sum` adds a value elementwise over the processes, so sum over your own particles first. A different number of processes changes the reductions only by rounding (about 1e-15 relative).

### Initial distribution

There's rarely a need to write an initialiser: pass any object with `rvs(size, random_state)` and `logpdf(x)` as `initial_distribution` (or as the initialiser's `distribution`).

## A full tempered example

The pieces above, put together on the tempered engine:

```python
from pysmc import SamplerBase
from pysmc.initialise import TemperedInitialiser
from pysmc.recycling import ESSRecycling
from pysmc.tempered_smc_sampler import TemperedSMCSampler as TemperedEngine, TemperedSMCStatistics


class MALATemperedSampler(SamplerBase):
    def __init__(self, target, step_size, initial_distribution=None, executor=None, seed=None):
        super().__init__(target, executor, seed)
        self.forward_kernel = MALAProposal(target, step_size, rng=self.rng)
        self.tempering = GeometricTempering(executor=self.executor)
        self.recycling = ESSRecycling(executor=self.executor)
        self.initialiser = TemperedInitialiser(
            target,
            initial_distribution,
            executor=self.executor,
            rng=self.rng,
            tempering=self.tempering,
            gradients=True,
        )
        self.engine = TemperedEngine(
            target,
            self.forward_kernel,
            tempering=self.tempering,
            recycling=self.recycling,
            executor=self.executor,
            rng=self.rng,
        )
        self.lkernel = self.engine.lkernel

    def _new_statistics(self, num_samples, num_iters, pareto_k):
        return TemperedSMCStatistics(
            num_samples, num_iters, self.dim, self.executor, pareto_k=pareto_k
        )


sampler = MALATemperedSampler(target, step_size=0.1, initial_distribution=prior, seed=1)
state, stats = sampler.run(num_samples=256, num_iters=40)
stats.phi[-1], stats.acceptance_rate[-1], stats.mean_estimate[-1]
```

To repeat moves or adapt the metric per temperature, pass a {class}`~pysmc.adaption.TemperingAdaptation` as the engine's `adaptation`. Metric adaptation calls the proposal's `set_metric(variance)`, so a custom proposal needs that method to use it.
