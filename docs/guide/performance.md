# Assessing performance

An SMC run always returns estimates. This page covers the diagnostics that tell you whether to trust them, and how to compare samplers. The examples use the `Gaussian` target from [Building models](models.md).

## The diagnostics

| Statistic | What it measures | Healthy |
|---|---|---|
| `stats.ess` | Effective sample size of the weights at each iteration. | A large fraction of N, not collapsing. |
| `stats.resampled` | Whether the particles were resampled since the previous iteration. | Not every iteration. |
| `stats.acceptance_rate` | Mean acceptance probability of the moves (1 for unadjusted RW and HMC). | Roughly 0.2–0.4 for RW and 0.6–0.9 for HMC and NUTS. |
| `stats.num_divergent` | Number of divergent HMC and NUTS moves at each iteration (always 0 for RW). | 0, or close to it, in the final iterations. |
| `stats.pareto_k` | Pareto $\hat k$: how heavy the tail of the weights is at each iteration. Recorded with `run(..., pareto_k=True)`. | Below 0.5; at most 0.7. |
| `stats.num_distinct` | Number of distinct particles after each iteration: copies left by resampling count once. Recorded unless `run(..., distinct_particles=False)`. | Most of N in the final iterations; the run warns below `distinct_threshold` (default 25%). |
| `stats.log_normalising_constant` | $\log \hat Z$ at each iteration. | Stable over the final iterations. |

## Distinct particles

Resampling replaces particles by copies of their ancestors, and a rejected move leaves a copy where it was. The weights don't show this: straight after resampling every weight is 1/N and the ESS is N, even if every particle is a copy of one. `stats.num_distinct[k]` counts the distinct positions after iteration k, over all processes. If fewer than `distinct_threshold` of the final particles are distinct (default 0.25), `run` warns: the estimates rest on far fewer particles than the ESS suggests. As with `resampling_threshold`, `run(..., distinct_threshold=0)` never warns and `1` warns whenever any copies remain.

A low count means the moves aren't spreading the copies out. Check `stats.acceptance_rate`; then tune the step size or metric (for example `adaptation="metric"`, `"pretuning"` or `"ft"` in `TemperedSMCSampler`), or use more moves per iteration.

Only exact copies are counted, so the count catches rejected moves, not moves that are merely too small. Each position is hashed to a 64-bit key; under MPI one key per particle is gathered at every iteration. Turn it off with `run(..., distinct_particles=False)`; `stats.num_distinct` is then NaN.

## Divergent moves

An HMC or NUTS move is divergent when its leapfrog trajectory becomes unstable: the energy error grows without bound, and the position and momentum overflow to infinity and then NaN. PySMC handles these moves. NUTS stops the trajectory and never selects the divergent point, HMC with accept/reject rejects the move, and without accept/reject the particle gets zero weight. It doesn't print the floating-point warnings that the overflow causes. Instead it counts divergent moves in `stats.num_divergent`, over all particles and processes. A tempered iteration with several moves counts all of them, and the adaptive sampler records its warm-up's divergences in its first `stats.adaption_K` iterations.

What counts as divergent:

- **NUTS:** the trajectory stopped because a point diverged, not at a U-turn or the depth limit. With slice or multinomial selection, a point diverges if its joint log density is NaN or more than `divergence_threshold` below the start's (100 for slice, 1000 for multinomial). With uniform selection, it diverges if the density is not finite.
- **HMC:** the end of the trajectory has a non-finite position, log density or momentum, or its energy error $|H(x', r') - H(x, r)|$ exceeds `divergence_threshold` (default 1000, as in Stan). Set the threshold with `proposal_args={"divergence_threshold": ...}`.
- **RW:** never, because a random-walk move has no trajectory.

Each proposal's `last_divergent` flags the particles whose latest move diverged.

Divergences are expected early in a run, while the particles are still far from where the step size and metric suit them: from the fixed-target sampler's N(0, I) start, or the tempered sampler's prior. Divergences in the final iterations are a problem. They mean the step size is too large for part of the target, the metric is a poor match to it, or a region (such as the neck of a funnel) can't be explored at this step size, so the estimates may miss it. To fix them, try:

- a smaller step size;
- adapting the metric (`adaptation="metric"` for the tempered sampler, or the adaptive sampler);
- a reparameterisation, such as a non-centred one for a hierarchical model.

The other floating-point warnings still appear, so a warning from the target's own code, such as a log density that is NaN where it shouldn't be, isn't hidden.

## Pareto $\hat k$

The ESS is computed from the weights you happened to draw. When the weights have a heavy tail, the extreme weights usually haven't been drawn yet, so the ESS looks healthy until one arrives and dominates. $\hat k$ estimates the tail itself: it is the shape of a generalised Pareto distribution fitted to the largest weights, as in Pareto smoothed importance sampling (Vehtari et al., 2024). Roughly, the ESS says how many effective particles you have, and $\hat k$ says whether to believe that number.

| $\hat k$ | Weights | Estimates from that iteration |
|---|---|---|
| < 0.5 | finite variance | reliable; error shrinks like $1/\sqrt{N}$ |
| 0.5–0.7 | finite mean, infinite variance | usable, but converge slowly |
| > 0.7 | very heavy tail | unreliable at any practical N |
| > 1 | no finite mean | $\hat Z$ and weighted estimates are meaningless |

With few particles, use the stricter threshold $1 - 1/\log_{10} N$ (about 0.58 at N = 256 and 0.67 at N = 1000). Two special values: $-\infty$ means the largest weights are tied, for example all equal, which is the best case; $\infty$ means there are too few particles to fit a tail.

In an SMC sampler the weights at iteration k come from the move and the L-kernel, so a high $\hat k$ means that pair approximates the target poorly at that iteration. Common causes:

- a transient: the particles are still far from the target, typically in the first iterations;
- a poor L-kernel: the reverse-proposal L-kernel can give much heavier tails than the Gaussian approximations;
- a step size that is too large, or a degenerate fit (for example a collapsed component of the Gaussian-mixture L-kernel).

```python
import numpy as np
from pysmc import SMCSampler

target = Gaussian(np.array([-4.0, -2.0, 0.0, 2.0, 4.0]), np.eye(5))
sampler = SMCSampler(target, proposal="rw", proposal_args={"cov": 0.3}, seed=1)
state, stats = sampler.run(num_samples=256, num_iters=40, pareto_k=True)
stats.pareto_k  # one value per iteration
```

Recording $\hat k$ costs a sort of the weights at every iteration; under MPI it also gathers every particle's log weight. It doesn't change the run: the estimates are identical with and without it. For the weights of any state, use {func}`~pysmc.postprocessing.pareto.pareto_khat` directly.

## Summarising a run

A single iteration's $\hat k$ is noisy: at N = 256 the tail fit uses 48 weights, and $\hat k$ moves by about ±0.3 between iterations. Judge a run by summaries over the iterations after the transient:

```python
N = 256
threshold = min(0.7, 1 - 1 / np.log10(N))
settled = stats.pareto_k[stats.K // 4 :]  # skip the transient

summary = {
    "fraction unreliable": np.mean(settled > threshold),
    "median k-hat": np.median(settled),
    "worst k-hat": np.max(settled),
    "final k-hat": stats.pareto_k[-1],
    "final ESS / N": stats.ess[-1] / N,
}
```

- **Final estimate.** `stats.mean_estimate[-1]` uses the last iteration's weights, so check the final $\hat k$.
- **Recycled estimate.** `stats.recycled_mean_estimate[-1]` combines iterations with the coefficients `sampler.recycling.combination_weights(stats.recycling_constants)`. Check $\hat k$ for the iterations that carry most of that weight.
- **Normalising constant.** $\hat Z$ multiplies the weight means of every iteration, so a single iteration with $\hat k > 1$ makes it unreliable.

## Comparing samplers

To choose between proposals, L-kernels or recycling schemes, run each one on the same target and seed, and compare:

1. **The diagnostics:** the fraction of unreliable iterations and the median $\hat k$ after the transient. Lower is better.
2. **The error, when reference values exist** (the `.params` files of the Stan models in `stan_models/`): the RMSE of the mean and SD estimates over the iterations.
3. **The cost:** `stats.run_time`, or the number of target evaluations for tempered runs (`stats.num_evaluations`).

A single run can be lucky, so for a firm comparison repeat over several seeds and compare the spread. `examples/stan/stan_lkernel_comparison.py` compares the L-kernels this way, and `examples/stan/stan_recycling_selection.py` plots $\hat k$ alongside the recycled RMSE.

## What these diagnostics cannot see

- **Missed modes.** $\hat k$ and the ESS judge the weights only. If no particle reaches a mode, the weights can look perfect while the estimates are wrong. Compare with reference values, or with runs from different initial distributions.
- **Resampling.** Straight after resampling the weights reflect a single move, so $\hat k$ there describes one step, not the whole run.
- **Known estimator biases.** The Gaussian L-kernel's $\hat Z$ is biased upwards by O(1/N) however good the weights look; the leave-one-out variant removes most of it.
