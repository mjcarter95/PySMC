# Changelog

All notable changes to PySMC are recorded here. Versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-09

The first official release of PySMC. From this version, changes that break the public API (the samplers and options documented in `docs/`) will only come with a new major version.

Earlier internal snapshots were labelled `0.1.0` and `2.0.0` in the package metadata, but were never tagged or released. If a git install of one of those snapshots is in your environment, reinstall with `pip install --force-reinstall`.

### Samplers

- Four samplers with one interface: `MCMCSampler`, `SMCSampler`, `AdaptiveSMCSampler` and `TemperedSMCSampler`. `run` returns the final state and the run's statistics.
- Proposals: random walk (`"rw"`), HMC (`"hmc"`) and NUTS (`"nuts"`). `SMCSampler` and `AdaptiveSMCSampler` move without accept/reject. `MCMCSampler` and `TemperedSMCSampler` use the Metropolis-adjusted versions.
  - HMC: per-particle step sizes and numbers of steps, optional jitter, a shared leapfrog integrator and a diagonal metric.
  - NUTS: vectorised across particles and following Stan's algorithm. Unadjusted NUTS selects uniformly over the trajectory, so its weight is exact.
  - Divergent HMC and NUTS moves are recorded in the run statistics.
- L-kernels: `"reverse_proposal"`, `"gaussian_approximation"` (vectorised), `"gaussian_approximation_loo"` and `"gaussian_mixture"`. The asymptotic L-kernel is selected automatically for the Metropolis-adjusted moves.
- Recycling of the estimates across iterations: `"ess"`, `"cess"`, `"nc"` and `"bnc"`. `iteration_selection="change_point"` drops the iterations before the recycling constants settle.

### Tempering and adaptation

- Linear or adaptive tempering. Adaptive tempering uses incremental weights that avoid cancellation, solves with `"bisect"` or `"brentq"`, and targets the ESS or the conditional ESS (`measure="ess"|"cess"`).
- A warning when a tempered run ends before the temperature reaches 1.
- Adaptation within tempered SMC, after Buchholz, Chopin and Jacob (2020):
  - the metric estimated from the particles (`adaptation="metric"`);
  - pre-tuning (`"pretuning"`) or Fearnhead-Taylor tuning (`"ft"`) of step sizes, numbers of steps and RW scales;
  - an adaptive number of moves per iteration (`moves="adaptive"`).
- `AdaptiveSMCSampler`: windowed warm-up of the NUTS step size and metric, run in parallel across particles; hardened for 1-D targets.

### Resampling and diagnostics

- `resampling_threshold` on every sampler: 0 never resamples and 1 resamples at every iteration.
- Run statistics record the true acceptance rate and the iterations at which the sampler resampled.
- Pareto $\hat k$ of the importance weights (`pysmc.postprocessing.pareto`).
- The number of distinct particles, with a warning when fewer than 25% remain.

### Models and execution

- Custom Python targets (`logpdf`, plus `logpdfgrad` for gradient-based proposals) or Stan models through BridgeStan (`StanModel`). Stan data is kept in memory, and transformed parameters and generated quantities are reported.
- A choice of initial distribution: any object with `rvs` and `logpdf`, such as a frozen SciPy distribution.
- Parallel runs over MPI (`MPIExecutor`), with distributed resampling when SMCComponents is installed.
- Reproducible runs from a `seed`, for a fixed number of MPI ranks.

### Correctness fixes

Fixes made during the overhaul that preceded this release, relative to the earlier snapshots:

- normalising constant estimates (log Z), including recycled NC and BNC constants;
- the random-walk accept/reject step and the resampling threshold;
- the HMC and NUTS metric;
- seeding and copying of the sampler state;
- numerical robustness with very large log weights;
- two bugs in recycling found while updating the comparison experiments.

### Packaging, tests and docs

- Packaged with `pyproject.toml` (hatchling). Python 3.10 to 3.14, with optional extras `stan`, `mpi`, `plot` and `examples`.
- CI on every supported Python version and the lowest supported dependencies, with Ruff linting and formatting and uv installs.
- Tests include Gaussian correctness checks, smoke runs of every example (`-m examples`) and runs on 2 and 4 MPI ranks (`-m mpi`).
- Sphinx documentation: guides to building models, sampling with each interface, custom samplers built from components, and performance, plus an API reference generated from the docstrings.
- `comparisons/`: scripts that compare PySMC with Stan and compare the sampler configurations with each other.

[1.0.0]: https://github.com/mjcarter95/PySMC/releases/tag/v1.0.0
