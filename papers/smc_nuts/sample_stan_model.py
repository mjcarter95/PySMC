"""Run the SMC-NUTS paper's sampler configurations on one Stan Test Suite model.

The three configurations differ in the L-kernel:

  i)   asymptotically optimal L-kernel: adaptive tempering with NUTS moves that have an
       accept/reject step (TemperedSMCSampler);
  ii)  forward proposal L-kernel, NUTS without accept/reject and no tempering;
  iii) Gaussian approximation to the optimal L-kernel, fitted leaving each particle out of its
       own fit (which removes the fit's upward bias in log Z), NUTS without accept/reject and
       no tempering.

All use ESS recycling and an identity metric; the NUTS step size comes from the model's
model_config.json in the test suite (override it with --step-size). Run
create_experiments.py to write the command for each model, for example:

    python sample_stan_model.py \\
        --model-path ../stan_test_suite/benchmark-models/arma/arma.stan \\
        --output-dir results/benchmark-models/arma
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stan_experiments import run_experiments  # noqa: E402

NUM_SAMPLES = [256]
NUM_ITERS = [50]
N_MC_RUNS = 25
SEED = 10

# Name -> configuration (see stan_experiments.build_sampler). The fixed-target samplers use
# PySMC's default NUTS for SMC, which picks the next point uniformly from the trajectory, so
# the L-kernel weight is exact. Add "proposal_args": {"selection": "slice"} to use the slice
# NUTS of the original paper instead (its weights are biased; see the SMCSampler docs).
CONFIGS = {
    "i_asymptotic": {
        "sampler": "tempered",
        "proposal": "nuts",
        "tempering_scheme": "adaptive",
        "recycling_scheme": "ess",
    },
    "ii_forward": {
        "sampler": "smc",
        "proposal": "nuts",
        "lkernel": "reverse_proposal",
        "recycling_scheme": "ess",
    },
    "iii_gaussian_loo": {
        "sampler": "smc",
        "proposal": "nuts",
        "lkernel": "gaussian_approximation_loo",
        "recycling_scheme": "ess",
    },
}

if __name__ == "__main__":
    run_experiments(CONFIGS, NUM_SAMPLES, NUM_ITERS, N_MC_RUNS, SEED, __doc__)
