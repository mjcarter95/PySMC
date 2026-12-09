# Comparisons (that may form part of a paper)

Comparisons of PySMC's samplers and options. Most run PySMC on models from the [Stan Test Suite](https://github.com/mjcarter95/Stan-Test-Suite) and compare its estimates with the suite's gold standards.

| Path | Contents |
|---|---|
| `stan_test_suite/` | The Stan Test Suite, a git submodule (see below). |
| `stan_experiments.py` | Code shared by the Stan Test Suite comparisons: finds models, builds the samplers, saves results. |
| `create_hyperparameter_summaries.py` | Summarises the Monte Carlo runs of every configuration in a results directory. |
| `smc_nuts/` | L-kernels for SMC with NUTS: the ARMA and Student-t models. |
| `recycling/` | The recycling schemes (none, ESS, CESS, NC; the last three also with change-point selection of the iterations) compared for three samplers: tempered with the asymptotic L-kernel and adjusted NUTS; fixed-target with the forward or the leave-one-out Gaussian L-kernel and unadjusted NUTS. Its `create_plots.py` plots each scheme's MSE per sampler and writes a final-iteration table. |
| `adaptive_tempering/` | Adaptive tempering's two measures (ESS and conditional ESS) and the distinct-particle diagnostic, on a Gaussian and the ARMA model. Self-contained (doesn't need the Stan Test Suite): `compare.py` runs everything; `note.md` summarises the problem, the changes and the results. |
| `scaling_analysis/` | RW and NUTS SMC samplers under MPI, for every combination of number of particles and number of iterations, on every benchmark model. |

Each Stan Test Suite comparison (`smc_nuts/`, `recycling/`, `scaling_analysis/`) has:

- `create_experiments.py`, which writes the commands for each model;
- `sample_stan_model.py`, which runs the comparison's sampler configurations on one model.

## Setup

Install PySMC with the Stan, MPI and example extras, from the repository root:

```
pip install -e ".[stan,mpi,examples]"
```

BridgeStan compiles each Stan model the first time it is used, so you also need a C++ compiler and `make` (see the [BridgeStan docs](https://roualdes.us/bridgestan/latest/getting-started.html)).

### Fetching the Stan Test Suite

`comparisons/stan_test_suite` is a git submodule, so a plain `git clone` leaves it empty. From the repository root, fetch the benchmark models and gold standards (about 7 MB):

```
git submodule update --init comparisons/stan_test_suite
```

The suite has its own submodule, `example-models`, a fork of [stan-dev/example-models](https://github.com/stan-dev/example-models) of about 140 MB. Only `create_experiments.py --include-example-models` (SMC-NUTS and recycling) uses it. Fetch it with:

```
git submodule update --init --recursive comparisons/stan_test_suite
```

To clone PySMC with everything at once, use `git clone --recurse-submodules https://github.com/mjcarter95/PySMC`.

PySMC pins a commit of the suite. After a `git pull` that moves the pin, run `git submodule update comparisons/stan_test_suite` to check it out. The models use Stan's current array syntax (`array[N] real y`), which Stan 2.33 and later require.

The suite's layout:

```
stan_test_suite/
  benchmark-models/<model>/
    <model>.stan           # model; all but sir scale the likelihood by phi, for tempering
    <model>.json           # data, including phi = 1
    <model>.params         # reference posterior mean and SD
    model_config.json      # step_size, num_steps, rw_cov used by the experiments
  gold_standards/benchmark-models/<model>/<model>_gold_standard.json
                           # param_names, mean, std, skew, kurt, step_size
  example-models/          # nested submodule (see above)
```

## Running a comparison

The steps are the same for SMC-NUTS and the recycling study (whose `create_experiments.py` takes every benchmark model unless you pass `--models`). For SMC-NUTS:

```
cd comparisons/smc_nuts

# 1. Write experiments.txt: one command per model.
python create_experiments.py

# 2. Run them, for example 4 at a time with GNU parallel.
parallel -j 4 < experiments.txt

# 3. Summarise the runs into smc_nuts/output/.
python ../create_hyperparameter_summaries.py --results-dir results

# 4. Make the figures in smc_nuts/plots/<model>/<N>/<K>/, one directory per model run.
python create_plots.py
```

To run each model under MPI, give `create_experiments.py` the number of processes per model: `--procs 4` writes commands of the form `mpirun -np 4 python3 sample_stan_model.py --mpi ...` (change the launcher with `--launcher`, e.g. `srun`). `--procs` must be a power of two that divides the number of particles. Running J commands at once then uses J × procs cores, e.g. `parallel -j 4` with `--procs 4` uses 16.

For the scaling analysis, `create_experiments.py` writes one SLURM script per benchmark model and number of MPI processes P (`--ranks`, default 1 2 4 8 16 32) in `scaling_analysis/slurm/`. The results for P processes go in `results/p<P>/`. Under MPI the number of particles must be a power of two; numbers of particles that don't divide evenly across the P processes are skipped.

```
cd comparisons/scaling_analysis
python create_experiments.py --env <conda env> --email <address>
for f in slurm/*.sh; do sbatch "$f"; done
python ../create_hyperparameter_summaries.py --results-dir results

# Plots in scaling_analysis/plots/: per P, heatmaps of run time and final-iteration error
# over (N, K); per model, speedup and parallel efficiency against P for every (N, K), and
# weak scaling (particles per process N / P fixed).
python create_plots.py
```

The defaults suit Barkla, the University of Liverpool cluster. On another cluster, change `--modules`, `--partition`, `--ranks` and `--time`.

To check your setup, do a small run of one model:

```
python sample_stan_model.py --model-path ../stan_test_suite/benchmark-models/arma/arma.stan \
    --output-dir /tmp/arma_check --runs 0 --num-samples 32 --num-iters 5
```

`sample_stan_model.py --help` lists every option:

- `--runs` chooses which Monte Carlo runs to do. Runs that already have results are skipped, so several processes can share a model, and an interrupted job can be restarted.
- `--step-size`, `--num-steps` and `--rw-cov` override the values in `model_config.json`.
- `--mpi` runs under MPI.

## Changing the configurations

Each `sample_stan_model.py` lists its sampler configurations in `CONFIGS`, a dict from name to settings. Its `NUM_SAMPLES`, `NUM_ITERS`, `N_MC_RUNS` and `SEED` set the run sizes. A configuration has:

| Key | Values |
|---|---|
| `sampler` | `"smc"` (`pysmc.SMCSampler`) or `"tempered"` (`pysmc.TemperedSMCSampler`) |
| `proposal` | `"rw"`, `"hmc"` or `"nuts"` |
| `recycling_scheme` | `"none"`, `"ess"`, `"cess"`, `"nc"` or `"bnc"` (`"bnc"`: `"smc"` with RW only) |
| `iteration_selection` | Optional: `"all"` (default) or `"change_point"`, which drops the iterations before the recycling constants change level |
| `lkernel` | `"smc"` only: `"reverse_proposal"`, `"gaussian_approximation"`, `"gaussian_approximation_loo"` or `"gaussian_mixture"` |
| `tempering_scheme` | `"tempered"` only: `"adaptive"` (default) or `"linear"` |
| `proposal_args` | Optional; merged over the step sizes from `model_config.json`, e.g. `{"selection": "slice"}` for NUTS |
| `sampler_args` | Optional, `"tempered"` only: other keyword arguments, e.g. `{"adaptation": "ft", "moves": "adaptive"}` |

See the [sampling guide](../docs/guide/sampling.md) for what each option does.

## Results

Run `r` of configuration `<name>` is saved in:

```
results/<model's path in the suite>/<num_samples>/<num_iters>/<name>/<r>/
```

Each run directory has one CSV per statistic, with row k for iteration k:

- `mean_estimates`, `variance_estimates` and their `recycled_` versions;
- `log_normalising_constant`, `ess`, `acceptance_rates`, `resampled`, `recycling_constants` and `num_divergent`;
- for tempered runs, also `phi`, `num_moves` and `num_evaluations`.

A `runtime.txt` marks a complete run. A failed run leaves an `error.txt` with the traceback.

Each configuration directory also has a `config.json` recording the model, its gold standard and the sampler settings. `create_hyperparameter_summaries.py` uses it to compare the runs with the gold standard. It writes the Monte Carlo mean and spread of each statistic, and the MSE against the gold standard, to `output/` (same layout, `csv/` and `plots/`). `results/` and `output/` are git-ignored.
