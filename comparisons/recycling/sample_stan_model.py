"""Compare the recycling schemes on one Stan Test Suite model, for three SMC samplers.

The samplers:

  tempered_asymptotic: adaptive tempering, asymptotically optimal L-kernel, NUTS with
                       accept/reject (TemperedSMCSampler);
  forward:             no tempering, forward proposal L-kernel, unadjusted NUTS (SMCSampler);
  gaussian_loo:        no tempering, Gaussian approximation to the optimal L-kernel, fitted
                       leaving each particle out of its own fit, unadjusted NUTS
                       (SMCSampler).

Each runs with every recycling scheme: "none" (the baseline: each iteration's own estimate),
"ess", "cess" and "nc". The last three also run with change-point selection ("_cp"), which drops
the iterations before the recycling constants change level, such as the transient while the
particles move from the initial distribution to the posterior. BNC is left out: it needs the random-walk proposal's density, which
neither NUTS kernel has. Run r of every configuration uses the same seed, so the schemes recycle
the same particles and differ only in how they combine the iterations.

All use an identity metric; the NUTS step size comes from the model's model_config.json in the
test suite (override it with --step-size). Run create_experiments.py to write the command for
each model, for example:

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

RECYCLING_SCHEMES = ["none", "ess", "cess", "nc"]
# Iteration selections: suffix of the configuration name -> iteration_selection. Change-point
# selection is meaningless without recycling, so "none" runs with "all" only.
ITERATION_SELECTIONS = {"": "all", "_cp": "change_point"}

# The SMC samplers, each run with every recycling scheme (see stan_experiments.build_sampler).
SAMPLERS = {
    "tempered_asymptotic": {
        "sampler": "tempered",
        "proposal": "nuts",
        "tempering_scheme": "adaptive",
    },
    "forward": {
        "sampler": "smc",
        "proposal": "nuts",
        "lkernel": "reverse_proposal",
    },
    "gaussian_loo": {
        "sampler": "smc",
        "proposal": "nuts",
        "lkernel": "gaussian_approximation_loo",
    },
}

# Name "<sampler>_<scheme>[_cp]" -> configuration.
CONFIGS = {
    f"{sampler}_{scheme}{suffix}": {
        **config,
        "recycling_scheme": scheme,
        "iteration_selection": selection,
    }
    for sampler, config in SAMPLERS.items()
    for scheme in RECYCLING_SCHEMES
    for suffix, selection in ITERATION_SELECTIONS.items()
    if not (scheme == "none" and selection != "all")
}

if __name__ == "__main__":
    run_experiments(CONFIGS, NUM_SAMPLES, NUM_ITERS, N_MC_RUNS, SEED, __doc__)
