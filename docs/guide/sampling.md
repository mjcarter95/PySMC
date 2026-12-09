# Sampling

PySMC has four top-level samplers. They share one interface:

```python
state, stats = sampler.run(num_samples=256, num_iters=50, record_states=False, verbose=False)
```

- `num_samples`: number of particles (chains, for `MCMCSampler`).
- `num_iters`: number of iterations.
- `state`: the final {class}`~pysmc.state.SMCState`: `state.positions` (`(N, dim)`, unconstrained), `state.normalised_weights`, `state.log_pdfs`.
- `stats`: per-iteration estimates and diagnostics (see [Reading the results](#reading-the-results)).

## Choosing a sampler

| Sampler | Moves | Weights | Use when |
|---|---|---|---|
| {class}`~pysmc.MCMCSampler` | RW / HMC / NUTS with accept/reject | equal, no resampling by default | You want independent MCMC chains run in parallel. |
| {class}`~pysmc.SMCSampler` | RW / HMC / NUTS without accept/reject | L-kernel | Fixed target, step sizes known. |
| {class}`~pysmc.AdaptiveSMCSampler` | NUTS without accept/reject | L-kernel | Fixed target, step size and metric tuned for you. |
| {class}`~pysmc.TemperedSMCSampler` | RW / HMC / NUTS with accept/reject | tempering from prior to posterior | Posterior far from the initial distribution, multimodal targets, $\log Z$. |

The examples below use the `Gaussian` and `LinearRegression` targets from [Building models](models.md).

## Options shared by all samplers

| Argument | Default | Meaning |
|---|---|---|
| `proposal` | `"rw"` | `"rw"`, `"hmc"` or `"nuts"` (not `AdaptiveSMCSampler`). |
| `proposal_args` | see below | Merged over `{"rw": {"cov": 1.0}, "hmc": {"step_size": 0.5, "num_steps": 5}, "nuts": {"step_size": 0.5}}`. |
| `seed` | `None` | Seed for a reproducible run (for a fixed number of MPI ranks). |
| `executor` | single process | `MPIExecutor()` to run on several processes (see [Parallel runs](#parallel-runs-with-mpi)). |
| `initial_distribution` | N(0, I) (U(0, 1) for MCMC) | Any object with `rvs(size, random_state)` and `logpdf(x)`, e.g. a frozen SciPy distribution. |
| `resampling_threshold` | `0.5` (`0` for MCMC) | Resample when ESS < threshold × N. `0` never resamples, `1` resamples at every iteration. |

Proposal arguments:

- **RW**: `cov` (step variance, scalar or one per dimension), `scale`.
- **HMC**: `step_size`, `num_steps`, `inv_metric` (diagonal), `step_size_jitter`, `num_steps_jitter`. `step_size` and `num_steps` can be one value per particle.
- **NUTS**: `step_size`, `inv_metric`, `max_tree_depth`, `step_size_jitter`, `selection`.

## MCMCSampler

Independent chains, each move with accept/reject. Weights stay equal and by default the particles are never resampled (`resampling_threshold=1` resamples before every move, which makes the chains dependent), so `stats.mean_estimate[k]` is the average over the chains at iteration k. The $\log Z$ estimate is meaningless here.

```python
from scipy.stats import multivariate_normal
from pysmc import MCMCSampler

sampler = MCMCSampler(
    target,
    proposal="hmc",
    proposal_args={"step_size": 0.3, "num_steps": 5},
    initial_distribution=multivariate_normal(np.zeros(5), np.eye(5)),
    seed=1,
)
state, stats = sampler.run(num_samples=128, num_iters=50)
stats.acceptance_rate[-1]
```

NUTS `selection` is `"slice"` (default) or `"multinomial"`.

## SMCSampler

Fixed target. The moves have no accept/reject step, and the L-kernel corrects for that through the weights.

```python
from pysmc import SMCSampler

sampler = SMCSampler(
    target,
    proposal="nuts",
    proposal_args={"step_size": 0.3},
    lkernel="gaussian_approximation",
    recycling_scheme="ess",
    seed=1,
)
state, stats = sampler.run(num_samples=128, num_iters=30)
stats.recycled_mean_estimate[-1]
```

- `lkernel`: `"reverse_proposal"` (default); `"gaussian_approximation"`, a Gaussian fit to the optimal L-kernel; `"gaussian_approximation_loo"`, the same fit with each particle left out of its own, which removes most of the Gaussian fit's upward bias in the normalising constant (all of it for HMC and NUTS); or `"gaussian_mixture"`, a two-component mixture fitted by EM at every iteration, which is much slower and overfits at small N.
- `recycling_scheme`: `"none"`, `"ess"`, `"cess"`, `"nc"` or `"bnc"` (BNC: random walk only). Recycling combines the estimates of every iteration into `stats.recycled_*`.
- `iteration_selection` (keyword): `"all"` (default) to recycle every iteration, or `"change_point"` to drop the iterations before the recycling constants change level, such as a transient from a poor start.
- `run(..., pareto_k=True)` records the Pareto k-hat of the importance weights at every iteration in `stats.pareto_k`. Below 0.5 the weights are well behaved; above 0.7 that iteration's estimates are unreliable.
- NUTS defaults to `selection="uniform"`, which gives an exact L-kernel weight. `"slice"` and `"multinomial"` give biased estimates here and are for comparison only.

## AdaptiveSMCSampler

Like `SMCSampler` with NUTS, but a warm-up tunes the step size (per particle) and the diagonal metric before the `num_iters` sampling iterations.

```python
from pysmc import AdaptiveSMCSampler

sampler = AdaptiveSMCSampler(target, lkernel="reverse_proposal", recycling_scheme="none", seed=1)
state, stats = sampler.run(num_samples=128, num_iters=20)

stats.adaption_K  # iterations spent in warm-up
stats.K  # warm-up + sampling iterations
stats.adaption_time, stats.run_time, stats.total_run_time
sampler.forward_kernel.step_size, sampler.forward_kernel.inv_metric  # tuned values
```

`stats.mean_estimate` covers the warm-up iterations too. Use `stats.mean_estimate[stats.adaption_K:]` for the sampling phase only.

## TemperedSMCSampler

Tempers from the prior (`phi = 0`) to the posterior (`phi = 1`). The target must be written as prior + phi × likelihood (see [Models for the tempered sampler](models.md#models-for-the-tempered-sampler)). Moves use accept/reject, so each one leaves the current tempered target invariant.

```python
from scipy.stats import multivariate_normal
from pysmc import TemperedSMCSampler

prior = multivariate_normal(np.zeros(3), 100 * np.eye(3))  # matches LinearRegression's prior

sampler = TemperedSMCSampler(
    target,
    proposal="hmc",
    proposal_args={"step_size": 0.05, "num_steps": 10},
    tempering_scheme="adaptive",
    recycling_scheme="ess",
    initial_distribution=prior,
    seed=1,
)
state, stats = sampler.run(num_samples=256, num_iters=20)
stats.phi  # temperature at each iteration
stats.log_normalising_constant[-1]  # log evidence estimate
```

**Temperature schedule** (`tempering_scheme`):

- `"linear"`: equally spaced temperatures, reaching `phi = 1` before the last iteration.
- `"adaptive"`: each step chooses `phi` so the ESS of the step's incremental weights is `alpha` × N (half of N by default). Once it reaches `phi = 1`, the remaining iterations move at the posterior and recycling combines them.

  Options go in `tempering_args`: `alpha`, the target ESS fraction (default 0.5), `measure`, and `solver`.

  `measure` is `"ess"` (the default) or `"cess"`, the conditional ESS (Zhou, Johansen & Aston, 2016), which accounts for the current weights. The two agree straight after resampling, when the weights are equal, and differ only after a step that didn't resample. Use `"cess"` only with resampling: with `resampling_threshold=0`, once the weights are degenerate further steps look cheap, so `phi` runs to 1 in a few steps.

  The solver is `"bisect"` (the default) or `"brentq"`, which needs about a quarter of the ESS evaluations per step; that mostly helps under MPI, where each evaluation is two reductions. The two agree on `phi` to about 1e-12.

  Adaptive tempering can't see copies of the same particle: after resampling every weight is 1/N, and copies that the moves didn't spread out share a log likelihood, so the ESS looks fine and `phi` can jump. Check `stats.num_distinct` (see [Assessing performance](performance.md#distinct-particles)).

:::{warning}
With adaptive tempering, the ESS rule chooses the steps, so `num_iters` may not be enough to reach `phi = 1`. If the run ends below `phi = 1`, the estimates are for a tempered target, and the sampler raises a `UserWarning` giving the final `phi`. Increase `num_iters`, and check `stats.phi` to see how many steps the schedule needed.
:::

**Initial distribution.** Pass the prior when it is much wider than N(0, I). Otherwise the initial weights degenerate.

**Adaptation of the moves** (`adaptation`):

| Value | What it tunes |
|---|---|
| `None` (default) | Nothing; uses `proposal_args` as given. |
| `"metric"` | Sets the HMC/NUTS inverse metric (or RW step variance) to the particles' weighted variance at each temperature. |
| `"pretuning"` | Metric, plus step size (and HMC steps / RW scale) per particle from trial moves. |
| `"ft"` | Metric, plus per-particle step sizes resampled by how far the previous moves went per unit cost. |

The options of `"pretuning"` and `"ft"` go in `adaptation_args` (see {class}`~pysmc.adaption.PreTuning` and {class}`~pysmc.adaption.FTTuning`).

**Number of moves** (`moves`): an integer per temperature (default 1), or `"adaptive"` to repeat moves until the particles decorrelate (capped by `max_moves`; tuned by `decorrelation_threshold`, `decorrelation_fraction`).

```python
sampler = TemperedSMCSampler(
    target,
    proposal="nuts",
    tempering_scheme="adaptive",
    initial_distribution=prior,
    adaptation="ft",
    moves="adaptive",
    seed=1,
)
state, stats = sampler.run(256, 15)
stats.num_moves, stats.num_evaluations
```

Recycling: `"none"`, `"ess"`, `"cess"` or `"nc"` (not `"bnc"`).

## Reading the results

Every attribute of `stats` has one entry per iteration (first axis of length `stats.K`).

| Attribute | Meaning |
|---|---|
| `mean_estimate`, `variance_estimate` | Weighted estimates at each iteration, `(K, dim)`. |
| `recycled_mean_estimate`, `recycled_variance_estimate` | Estimates combined over iterations by the recycling scheme. Equal to the above with `"none"`. |
| `log_normalising_constant` | $\log Z$ estimate. |
| `ess`, `resampled`, `acceptance_rate`, `num_divergent` | Diagnostics (see [Assessing performance](performance.md)). |
| `run_time` | Wall time of the sampling iterations (seconds). |
| `states` | List of per-iteration states if `record_states=True`, else `None`. |

Tempered runs also have `phi`, `num_moves`, `num_evaluations`, `metric` and step-size tuning summaries (see {class}`~pysmc.tempered_smc_sampler.TemperedSMCStatistics`).

For a Stan model, `dim` is `target.constrained_dim` and the columns follow `target.param_names`.

The components are exposed on the sampler as `sampler.forward_kernel`, `sampler.lkernel`, `sampler.recycling`, `sampler.initialiser`, `sampler.engine` and, for tempered runs, `sampler.tempering`.

## Parallel runs with MPI

```python
from pysmc import SMCSampler
from pysmc.executor.mpi import MPIExecutor

executor = MPIExecutor()
sampler = SMCSampler(
    target, proposal="nuts", proposal_args={"step_size": 0.3}, executor=executor, seed=1
)
state, stats = sampler.run(1024, 25)
if executor.rank == 0:
    print(stats.mean_estimate[-1])
```

Run with `mpiexec -n 4 python script.py`.

- `num_samples` must be a power of two and divisible by the number of ranks.
- `state` holds only this rank's particles. `stats` is the same on every rank.
- Distributed resampling needs [SMCComponents](https://github.com/UoL-SignalProcessingGroup/SMCComponents). Without it, resampling runs on rank 0.
- A seeded run is reproducible for a fixed number of ranks only.
