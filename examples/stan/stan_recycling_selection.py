"""Recycle only the iterations after the transient, and monitor the Pareto k-hat, on a Stan model.

Runs a fixed-target RW SMC sampler with the leave-one-out Gaussian L-kernel and with the
forward L-kernel, both with ESS recycling, from a deliberately wide initial distribution so the
early iterations are a transient. Each run is recycled twice: over every iteration, and over
the iterations after the recycling constants change level (``iteration_selection=
"change_point"``). Every run records the Pareto k-hat of its importance weights
(``pareto_k=True``): below 0.5 the weights are well behaved, above 0.7 the estimates from that
iteration are unreliable.

It prints the final recycled estimates and the change point of each run, and saves plots of the
recycled mean and SD estimates, their RMSE and the Pareto k-hat.

Change MODEL_NAME to any model in stan_models/; its optional model_config.json sets the RW
covariance ("rw_cov"). Based on the recycling experiment of #34 (Yifan Zhou).
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal

from pysmc import SMCSampler, StanModel, load_stan_ground_truth
from pysmc.postprocessing.pareto import K_HAT_GOOD, K_HAT_UNRELIABLE

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"

MODEL_NAME = "gp_regr"
LKERNELS = {"Gaussian, leave-one-out": "gaussian_approximation_loo", "Forward": "reverse_proposal"}
SELECTIONS = {"all iterations": "all", "after the change point": "change_point"}
NUM_SAMPLES = 64 if QUICK else 2**8
NUM_ITERS = 6 if QUICK else 300
SEED = 116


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
    initial = multivariate_normal(np.zeros(target.dim), 10.0 * np.eye(target.dim))
    print(f"Model: {MODEL_NAME}, N = {NUM_SAMPLES}, K = {NUM_ITERS}")

    results = {}
    for lk_label, lkernel in LKERNELS.items():
        for sel_label, selection in SELECTIONS.items():
            sampler = SMCSampler(
                target,
                proposal="rw",
                proposal_args={"cov": config.get("rw_cov", 0.5)},
                lkernel=lkernel,
                recycling_scheme="ess",
                seed=SEED,
                initial_distribution=initial,
                iteration_selection=selection,
            )
            _, stats = sampler.run(NUM_SAMPLES, NUM_ITERS, pareto_k=True)
            label = f"{lk_label}, {sel_label}"
            results[label] = stats
            print(f"\n{label}:")
            if sampler.recycling.iteration_selection is not None:
                change = sampler.recycling.iteration_selection.change_point(
                    stats.recycling_constants
                )
                print(f"  change point: iteration {change}")
            print(f"  recycled mean: {stats.recycled_mean_estimate[-1]}")
            print(f"  recycled SD:   {np.sqrt(stats.recycled_variance_estimate[-1])}")
            print(f"  final Pareto k-hat: {stats.pareto_k[-1]:.2f}")
    print(f"\nReference mean: {true_mean}\nReference SD:   {true_sd}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for label, stats in results.items():
        style = "--" if label.endswith("change point") else "-"
        for ax, estimates, truth in (
            (axs[0], stats.recycled_mean_estimate, true_mean),
            (axs[1], np.sqrt(stats.recycled_variance_estimate), true_sd),
        ):
            ax.plot(np.sqrt(np.mean((estimates - truth) ** 2, axis=1)), style, label=label)
    for label in LKERNELS:  # the k-hat doesn't depend on the selection
        axs[2].plot(results[f"{label}, all iterations"].pareto_k, label=label)
    for threshold in (K_HAT_GOOD, K_HAT_UNRELIABLE):
        axs[2].axhline(threshold, linestyle=":", color="black")
    titles = ("RMSE of the recycled mean", "RMSE of the recycled SD", "Pareto k-hat")
    for ax, title in zip(axs, titles, strict=True):
        ax.set_title(title)
        ax.set_xlabel("Iteration")
    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[0].legend(fontsize="small")
    axs[2].legend(fontsize="small")
    fig.suptitle(f"{MODEL_NAME}: ESS recycling with and without iteration selection")
    fig.tight_layout()
    fig.savefig(f"{MODEL_NAME}_recycling_selection.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
