# Adaptive tempering: weights and copies of particles

Reproduce with `python compare.py` in this directory (about two minutes; `CXX=g++` may be needed for BridgeStan). Tables are in `results/summary.md`, per-run values in `results/*.csv`.

## Problem

Adaptive tempering chooses the next temperature φ so that the ESS of the incremental weights w_i = exp((φ − φ_old) ℓ_i) is α N, with ℓ the log likelihood. Two things can make that ESS look better than the particles are:

1. **It ignores the current weights.** If the last step didn't resample (a low `resampling_threshold`, or 0 to never resample), the weights are already uneven, but the rule treats them as equal.
2. **It can't see copies.** After resampling, every weight is 1/N, so the ESS is N, even if all particles are copies of a few ancestors. If the moves are rejected, the copies stay where they are and share one ℓ, so the incremental weights also look perfect and φ runs to 1.

## Changes

- **`resampling_threshold`:** 0 never resamples and 1 always does (before, 1 skipped resampling when the ESS was exactly N). `MCMCSampler` takes the argument too (default 0).
- **Choice of measure:** `tempering_args={"measure": ...}`. `"ess"` (default, the rule on `main`) sets the ESS of the incremental weights to α N. `"cess"` sets the conditional ESS (Zhou, Johansen & Aston, 2016), N (Σ W_i w_i)² / Σ W_i w_i², which accounts for the current weights. They agree when the weights are equal (straight after resampling).
- **Distinct particles (diagnostic):** every sampler records `stats.num_distinct[k]`, the number of distinct positions after iteration k, with copies counted once. `run` warns if fewer than `distinct_threshold` of the final particles are distinct (default 0.25; as with `resampling_threshold`, 0 never warns and 1 warns whenever any copies remain). It is on by default; turn it off with `run(..., distinct_particles=False)`. Positions are hashed to 64-bit keys, so under MPI one key per particle is gathered per iteration. It doesn't change the algorithm.

## Experiments

Both experiments compare the two measures, `ess` and `cess`, with α = 0.5. Cells are median [IQR]; "flagged" is the share of runs that warn.

### Gaussian

5-D, prior N(0, 10² I), likelihood N(x; μ, I), so the posterior and log Z are known. Random-walk moves with the metric adapted at every temperature, N = 512, 60 iterations, 20 seeds. Two experiments: without and with move adaptation.

#### No move adaptation: one move per temperature

| threshold | measure | iterations to φ = 1 | mean RMSE | log Z error | log Z SD | distinct fraction at end |
|---|---|---|---|---|---|---|
| 0 | ess | 38.5 [34, 40] | 0.52 [0.42, 0.69] | 0.30 [−0.46, 1.08] | 1.0 | 1 |
| 0 | cess | 5 [5, 6] | 0.82 [0.69, 1.05] | −2.14 [−5.43, −1.40] | 4.5 | 1 |
| 0.5 | ess | 7 [7, 8] | 0.068 [0.058, 0.076] | −1.08 [−1.67, −0.70] | 1.3 | 1 |
| 0.5 | cess | 6 [6, 7] | 0.071 [0.059, 0.081] | −0.97 [−2.12, −0.32] | 1.3 | 1 |
| 1 | ess | 7 [7, 7] | 0.100 [0.075, 0.122] | −0.89 [−1.91, 0.05] | 1.5 | 0.70 [0.69, 0.71] |
| 1 | cess | 6 [6, 7] | 0.111 [0.087, 0.126] | −0.96 [−2.24, −0.21] | 1.5 | 0.70 [0.68, 0.71] |

- **One move per temperature is too few for log Z.** Every setting has a log Z error SD of 1–1.5. The resampled runs have a median log Z error of about −1, which is what that spread implies (E[log Ẑ] ≈ log Z − Var(log Ẑ)/2). Without resampling, the ESS rule takes about 38 smaller steps (so 38 moves against 7), and its median happens to be positive.
- **CESS runs away without resampling (threshold 0).** It measures only how much one step degrades the current weights. Once those are degenerate, further steps look cheap, so φ reaches 1 in about 5 steps, with worse means and log Z. Zhou et al. use it alongside resampling.
- **With resampling (thresholds 0.5 and 1) the two measures behave alike.** CESS takes about one step fewer, from the first step, where it accounts for the uneven initial weights; the errors overlap.
- **No false alarms.** No run is flagged; resampling at every iteration with one move leaves about 70% distinct.

#### Adaptive moves: repeated until the particles decorrelate

`moves="adaptive"` (Buchholz, Chopin & Jacob): about 17 moves per temperature with resampling, about 21–24 without.

| threshold | measure | iterations to φ = 1 | mean RMSE | log Z error | log Z SD | distinct fraction at end |
|---|---|---|---|---|---|---|
| 0 | ess | 8 [7, 8] | 0.34 [0.24, 0.47] | 0.14 [−0.12, 0.38] | 0.50 | 1 |
| 0 | cess | 6 [6, 6] | 0.26 [0.19, 0.49] | −0.37 [−0.64, 0.45] | 0.79 | 1 |
| 0.5 | ess | 7 [7, 7] | 0.062 [0.053, 0.075] | 0.06 [0.02, 0.14] | 0.10 | 1 |
| 0.5 | cess | 6 [6, 6] | 0.077 [0.051, 0.083] | 0.02 [−0.05, 0.21] | 0.18 | 1 |
| 1 | ess | 7 [7, 7] | 0.062 [0.053, 0.078] | 0.05 [0.01, 0.11] | 0.11 | 1 |
| 1 | cess | 6 [6, 6] | 0.060 [0.040, 0.072] | 0.02 [−0.08, 0.13] | 0.13 | 1 |

- **With enough moves, resampling helps.** The log Z SD is 0.10–0.18 with resampling against 0.50–0.79 without, and means are 4–5 times more accurate. Every particle is distinct at the end.
- **The CESS runaway is milder** (6 temperatures against 8) because the moves are no longer the bottleneck, but it still gives the noisiest log Z without resampling.
- **With resampling the two measures are again alike;** CESS uses one temperature fewer.

### ARMA(1, 1)

Stan model in `stan_models/arma`, NUTS with step size 0.3, N = 256, 40 iterations, 10 seeds. "max |z|" is the largest error of the posterior means, in posterior SDs from `arma.params`.

Configurations:

- **(a) Fixed:** step size 0.3 and the default identity metric, both fixed for the whole run.
- **(b) Adapted metric:** the same fixed step size, but the inverse metric is set to the particles' weighted variance at every temperature.

| configuration | measure | distinct particles at end | flagged | ESS of the weights at end | max \|z\| |
|---|---|---|---|---|---|
| a | ess | 4.5 [2.25, 6.75] | 100% | 218 [193, 235] | 3.5 [3.4, 4.5] |
| a | cess | 3 [2, 3.75] | 100% | 241 [203, 256] | 4.5 [3.6, 5.7] |
| b | ess | 256 [256, 256] | 0% | 180 [135, 225] | 0.15 [0.08, 0.20] |
| b | cess | 256 [256, 256] | 0% | 233 [143, 256] | 0.15 [0.11, 0.19] |

All ARMA runs reach φ = 1.

![ARMA: φ, ESS / N and distinct / N per iteration, configurations (a) and (b)](arma_trajectories.png)

- **The count separates collapsed runs from healthy ones.** In (a), acceptance falls to 0 as φ grows; the weight ESS stays near N, but only 2–7 particles are distinct and the means are 3–5 posterior SDs off. Every (a) run is flagged; no (b) run is.
- **The fix is moves that mix** (metric or step-size adaptation, or more moves), not a different temperature rule: both measures collapse alike.

## Possible exploration

- **Near-copies.** The count finds exact copies, left by rejected moves, which is collapse. Particles that moved only slightly (a step size too small, acceptance near 1) count as distinct; that is slow mixing, a separate failure. Rather than widening the count (e.g. rounding positions before hashing, which needs an arbitrary tolerance), a separate diagnostic could record the mean squared jump distance per iteration, normalised by each dimension's particle variance: near 0 means the moves go nowhere, around 1 or more that the particles decorrelate.
