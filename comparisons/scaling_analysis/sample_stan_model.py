"""Run the scaling analysis's sampler configurations on one Stan Test Suite model, under MPI.

Each configuration is a fixed-target SMC sampler with the forward proposal L-kernel and ESS
recycling, moving with random walk or NUTS (no accept/reject), for every pair of number of
particles and number of iterations below. Step sizes come from the model's model_config.json
in the test suite. Run create_experiments.py to write a SLURM script per model and number of
processes, or run one directly, for example:

    mpirun -np 32 python sample_stan_model.py --mpi \\
        --model-path ../stan_test_suite/benchmark-models/arma/arma.stan \\
        --output-dir results/p32/benchmark-models/arma

Results for P processes go under results/p<P>/, which create_plots.py reads to plot the scaling.

Under MPI the number of particles must be a power of two; numbers of particles that don't
divide evenly across the processes are skipped.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stan_experiments import run_experiments  # noqa: E402

NUM_SAMPLES = [256, 512, 1024, 2048, 4096]
NUM_ITERS = [1024, 512, 256, 128, 64]
N_MC_RUNS = 5
SEED = 5

# Name -> configuration (see stan_experiments.build_sampler).
CONFIGS = {
    "rw_forward": {
        "sampler": "smc",
        "proposal": "rw",
        "lkernel": "reverse_proposal",
        "recycling_scheme": "ess",
    },
    "nuts_forward": {
        "sampler": "smc",
        "proposal": "nuts",
        "lkernel": "reverse_proposal",
        "recycling_scheme": "ess",
    },
}

if __name__ == "__main__":
    run_experiments(CONFIGS, NUM_SAMPLES, NUM_ITERS, N_MC_RUNS, SEED, __doc__)
