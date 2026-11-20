"""Compare fixed-target and tempered SMC samplers on a Stan model, against reference values.

For each proposal (RW, HMC and NUTS), the script runs:

- a fixed-target SMC sampler that targets the posterior throughout, with the forward-proposal
  L-kernel and the unadjusted proposal;
- a tempered SMC sampler with adaptive tempering from the prior to the posterior, using the
  accept/reject version of the proposal.

It saves plots of the mean and standard deviation estimates against the reference values, their
RMSE, the ESS and the temperature schedule, for each proposal.

Change MODEL_NAME to any model in stan_models/. Its optional model_config.json sets the RW
covariance ("rw_cov"), the HMC/NUTS step size ("step_size") and number of HMC steps
("num_steps"), and a diagonal inverse metric for HMC/NUTS ("inverse_mass_matrix"). Run this
script from the examples/ directory, or one level below the repository root.
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pysmc import SMCSampler, StanModel, TemperedSMCSampler, load_stan_ground_truth

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"

MODEL_NAME = "arma"
PROPOSALS = ["rw", "hmc", "nuts"]
NUM_SAMPLES = 32 if QUICK else 2**8
NUM_ITERS = 3 if QUICK else 50
SEED = 10


def load_model(model_name):
    model_dir = Path(__file__).resolve().parents[2] / "stan_models" / model_name
    model_path = model_dir / f"{model_name}.stan"
    if not model_path.exists():
        raise FileNotFoundError(f"Stan model {model_name} not found in {model_dir}.")
    data_path = model_dir / f"{model_name}.json"
    target = StanModel(
        model_name=model_name,
        model_path=str(model_path),
        data_path=str(data_path) if data_path.exists() else None,
    )
    # The .params file holds the reference posterior mean and standard deviation of each
    # parameter.
    true_mean, true_sd = load_stan_ground_truth(model_dir / f"{model_name}.params")
    config_path = model_dir / "model_config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    return target, true_mean, true_sd, config


def proposal_args(proposal, config):
    if proposal == "rw":
        return {"cov": config.get("rw_cov", 0.5)}
    args = {"step_size": config.get("step_size", 0.5)}
    if proposal == "hmc":
        args["num_steps"] = config.get("num_steps", 10)
    if "inverse_mass_matrix" in config:
        args["inv_metric"] = np.asarray(config["inverse_mass_matrix"])
    return args


def rmse(estimates, truth):
    return np.sqrt(np.mean((estimates - truth) ** 2, axis=1))


def plot_per_parameter(runs, key, truth, names, title, filename, transform=lambda v: v):
    """One panel per parameter: each run's estimate over the iterations, and the truth."""
    num_cols = min(len(names), 3)
    num_rows = -(-len(names) // num_cols)
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(4 * num_cols, 3 * num_rows))
    axs = np.atleast_1d(axs).ravel()
    for i, name in enumerate(names):
        for label, (stats, style) in runs.items():
            axs[i].plot(transform(getattr(stats, key)[:, i]), style, label=label)
        axs[i].axhline(truth[i], linestyle=":", color="black", label="Reference")
        axs[i].set_title(name)
    for ax in axs[len(names) :]:
        ax.axis("off")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(filename)
    plt.close(fig)


def plot_lines(lines, title, ylabel, filename, log=False):
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, (values, style) in lines.items():
        ax.plot(values, style, label=label)
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def main():
    target, true_mean, true_sd, config = load_model(MODEL_NAME)
    names = target.param_names
    print(f"Model: {MODEL_NAME}, N = {NUM_SAMPLES}, K = {NUM_ITERS}, config: {config}")

    for proposal in PROPOSALS:
        args = proposal_args(proposal, config)
        fixed = SMCSampler(
            target, proposal=proposal, proposal_args=args, recycling_scheme="ess", seed=SEED
        )
        _, fixed_stats = fixed.run(NUM_SAMPLES, NUM_ITERS)
        tempered = TemperedSMCSampler(
            target,
            proposal=proposal,
            proposal_args=args,
            tempering_scheme="adaptive",
            recycling_scheme="ess",
            seed=SEED,
        )
        _, tempered_stats = tempered.run(NUM_SAMPLES, NUM_ITERS)

        label = proposal.upper()
        for kind, stats in (("fixed", fixed_stats), ("tempered", tempered_stats)):
            print(f"\n{label}, {kind}: {stats.run_time:.1f} s")
            print(f"  mean: {stats.recycled_mean_estimate[-1]}")
            print(f"  SD:   {np.sqrt(stats.recycled_variance_estimate[-1])}")
        print(f"  reference mean: {true_mean}\n  reference SD:   {true_sd}")

        runs = {
            "Fixed": (fixed_stats, "-"),
            "Fixed, recycled": (fixed_stats, "-"),
            "Tempered": (tempered_stats, "--"),
            "Tempered, recycled": (tempered_stats, "--"),
        }
        for quantity, display, truth, transform in (
            ("mean", "mean", true_mean, lambda v: v),
            ("sd", "SD", true_sd, np.sqrt),
        ):
            key = "mean_estimate" if quantity == "mean" else "variance_estimate"
            panels = {
                label_: (stats, style)
                for label_, (stats, style) in runs.items()
                if "recycled" not in label_
            }
            plot_per_parameter(
                panels,
                key,
                truth,
                names,
                f"{label} {display} estimates",
                f"{MODEL_NAME}_{proposal}_{quantity}_estimates.png",
                transform,
            )
            lines = {}
            for name, (stats, style) in runs.items():
                recycled = "recycled_" if "recycled" in name else ""
                lines[name] = (rmse(transform(getattr(stats, recycled + key)), truth), style)
            plot_lines(
                lines,
                f"{label} RMSE of the {display} estimate",
                "RMSE",
                f"{MODEL_NAME}_{proposal}_{quantity}_rmse.png",
                log=True,
            )

        plot_lines(
            {
                "Fixed": (fixed_stats.ess, "-"),
                "Tempered": (tempered_stats.ess, "--"),
                "ESS = N / 2": (np.full(NUM_ITERS, NUM_SAMPLES / 2), ":"),
            },
            f"{label} ESS",
            "ESS",
            f"{MODEL_NAME}_{proposal}_ess.png",
        )
        plot_lines(
            {"Tempered": (tempered_stats.phi, "--")},
            f"{label} temperature schedule",
            "Temperature",
            f"{MODEL_NAME}_{proposal}_phi.png",
        )


if __name__ == "__main__":
    main()
