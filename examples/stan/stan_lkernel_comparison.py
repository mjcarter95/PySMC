"""Compare approximations of the optimal L-kernel on a Stan model.

Runs a fixed-target RW SMC sampler with each L-kernel, from the same seed:

- the forward (reverse-proposal) L-kernel;
- the Gaussian approximation to the optimal L-kernel;
- its leave-one-out variant, which fits each particle's L-kernel without that particle;
- a two-component Gaussian-mixture approximation, refitted by EM at every iteration.

It prints each run's final estimates, log normalising constant and run time against the
reference values, and saves plots of the RMSE of the mean and SD estimates and of the ESS.

Change MODEL_NAME to any model in stan_models/; its optional model_config.json sets the RW
covariance ("rw_cov"). Based on the Gaussian-mixture L-kernel experiment of #28 (Yifan Zhou).
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal

from pysmc import SMCSampler, StanModel, load_stan_ground_truth

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"

MODEL_NAME = "garch"
LKERNELS = {
    "Forward": "reverse_proposal",
    "Gaussian": "gaussian_approximation",
    "Gaussian, leave-one-out": "gaussian_approximation_loo",
    "Gaussian mixture": "gaussian_mixture",
}
NUM_SAMPLES = 64 if QUICK else 2**10
NUM_ITERS = 3 if QUICK else 100
SEED = 7788


def main():
    model_dir = Path(__file__).resolve().parents[2] / "stan_models" / MODEL_NAME
    data_path = model_dir / f"{MODEL_NAME}.json"
    target = StanModel(
        model_name=MODEL_NAME,
        model_path=str(model_dir / f"{MODEL_NAME}.stan"),
        data_path=str(data_path) if data_path.exists() else None,
    )
    true_mean, true_sd = load_stan_ground_truth(model_dir / f"{MODEL_NAME}.params")
    config_path = model_dir / "model_config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    initial = multivariate_normal(np.zeros(target.dim), 3.0 * np.eye(target.dim))
    print(f"Model: {MODEL_NAME}, N = {NUM_SAMPLES}, K = {NUM_ITERS}")

    results = {}
    for label, lkernel in LKERNELS.items():
        sampler = SMCSampler(
            target,
            proposal="rw",
            proposal_args={"cov": config.get("rw_cov", 0.5)},
            lkernel=lkernel,
            seed=SEED,
            initial_distribution=initial,
        )
        _, stats = sampler.run(NUM_SAMPLES, NUM_ITERS)
        results[label] = stats
        print(f"\n{label} L-kernel: {stats.run_time:.1f} s")
        print(f"  mean:  {stats.mean_estimate[-1]}")
        print(f"  SD:    {np.sqrt(stats.variance_estimate[-1])}")
        print(f"  log Z: {stats.log_normalising_constant[-1]:.3f}")
    print(f"\nReference mean: {true_mean}\nReference SD:   {true_sd}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for label, stats in results.items():
        for ax, estimates, truth in (
            (axs[0], stats.mean_estimate, true_mean),
            (axs[1], np.sqrt(stats.variance_estimate), true_sd),
        ):
            ax.plot(np.sqrt(np.mean((estimates - truth) ** 2, axis=1)), label=label)
        axs[2].plot(stats.ess, label=label)
    for ax, title in zip(axs, ("RMSE of the mean", "RMSE of the SD", "ESS"), strict=True):
        ax.set_title(title)
        ax.set_xlabel("Iteration")
    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[0].legend()
    fig.suptitle(f"{MODEL_NAME}: RW SMC with each L-kernel")
    fig.tight_layout()
    fig.savefig(f"{MODEL_NAME}_lkernel_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
