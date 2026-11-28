# Reproducibility

A seed fixes a run. This page says how far: on one machine, across numbers of MPI processes, and what can still make two runs part.

## What a seed guarantees

| Runs with the same seed | Agree |
|---|---|
| Same number of processes, same machine and libraries | Bit for bit. |
| Any power-of-two number of processes (1, 2, 4, ...) | Up to rounding: about 1e-13 relative; about 1e-11 absolute with NUTS, whose trajectories amplify rounding. |
| Different machines, BLAS builds or NumPy versions | Not guaranteed. Expect agreement to rounding, but a different BLAS can differ more. |

`seed=None` draws a fresh seed, so the run is not reproducible. PySMC never uses NumPy's global random state: `np.random.seed` has no effect on a run.

Check it yourself by running the same script on different numbers of processes and comparing the saved results with `np.allclose`:

```bash
mpiexec -n 1 python script.py   # saves results_1.npy
mpiexec -n 4 python script.py   # saves results_4.npy
```

## Why the number of processes doesn't matter

- **Random numbers belong to particles, not processes.** Every draw is keyed by the particle's global index, the draw event and the place in the code that draws it (counter-based Philox random numbers). Particle 37 draws the same numbers whether it is on rank 0 of 1 or rank 1 of 4.
- **Resampling is systematic, with integer copy counts.** One shared uniform decides every particle's number of copies, computed in exact integer arithmetic. The redistribution between processes keeps copies in order, so every slot gets the ancestor it would get on one process.
- **Sums over the particles are local sums, then a sum over the processes.** A different split changes only the order of the additions, which changes the last bits.

## What can make runs part

A rounding-level difference can still flip a decision that sits exactly on its threshold. After a flip, the two runs agree only to Monte Carlo error, as two runs with different seeds would. The decisions are:

- whether to resample (the ESS against `resampling_threshold` × N);
- a particle's number of copies, when its share of the weights lands on a boundary;
- an accept/reject, when the uniform lands on the acceptance probability;
- the next temperature chosen by adaptive tempering, and the number of moves chosen by adaptive moves;
- when the adaptive sampler's warm-up decides its step size has converged.

Each such flip needs a value within about 1e-13 of its threshold, so it is rare, but over many decisions in a long run it can happen. A flip is not an error: both runs are valid samples from the same algorithm.

## Writing components that stay reproducible

A custom proposal, tempering scheme or recycling scheme keeps these guarantees if it draws its random numbers from the keyed streams (`self.rng.draws(state.particle_ids)`), sums over the particles with the executor's reductions, and registers any per-particle values as attributes of the state. See [Building a custom sampler](custom_samplers.md).
