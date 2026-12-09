"""Compare the two measures of adaptive tempering, with the distinct-particle count.

The two values of ``AdaptiveTempering(measure=...)``:

- ``ess`` (the default, and the rule on main): the next temperature sets the ESS of the
  incremental weights to alpha * N, treating the current weights as equal.
- ``cess``: the conditional ESS (Zhou, Johansen & Aston, 2016), which accounts for the current
  weights.

Every run records ``stats.num_distinct``, the number of distinct particles, and is flagged if
fewer than 25% of its final particles are distinct.

Two experiments:

- ``gaussian``: a 5-D Gaussian with a known posterior and log Z, random-walk moves with an
  adapted metric, for resampling_threshold in {0, 0.5, 1}. Twice: with one move per
  temperature (no move adaptation), and with adaptive moves (``moves="adaptive"``, repeated
  until the particles decorrelate).
- ``arma``: the ARMA(1, 1) Stan model with NUTS at a fixed step size of 0.3, where the moves
  stop accepting as phi grows; and, as a healthy reference, the same with the metric adapted.

Run from this directory (``CXX=g++`` may be needed for BridgeStan):

    python compare.py            # all runs, writes results/*.csv and results/summary.md, and the figure
    python compare.py --quick    # fewer seeds
"""

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import pysmc  # noqa: E402
from pysmc.postprocessing.distinct import DISTINCT_FRACTION_WARNING, distinct_ess  # noqa: E402
from pysmc.tempering import AdaptiveTempering  # noqa: E402

RESULTS = HERE / "results"
ARMA = REPO / "stan_models" / "arma"


def set_tempering(sampler, measure):
    """Give the sampler adaptive tempering with this measure, everywhere it is used."""
    tempering = AdaptiveTempering(executor=sampler.executor, measure=measure)
    sampler.tempering = sampler.initialiser.tempering = sampler.engine.tempering = tempering
    return tempering


def summarise_run(sampler, tempering, state, stats):
    """Diagnostics shared by both experiments."""
    reached = np.flatnonzero(stats.phi >= 1.0)
    ess, ess_distinct, num_distinct = distinct_ess(
        state.positions, state.normalised_weights, sampler.executor
    )
    return {
        "final_phi": stats.phi[-1],
        "iters_to_phi_1": reached[0] + 1 if reached.size else np.nan,
        "distinct_fraction": stats.num_distinct[-1] / stats.N,
        "flagged": bool(stats.num_distinct[-1] / stats.N < DISTINCT_FRACTION_WARNING),
        "resampled": int(np.sum(stats.resampled)),
        "final_ess": ess,
        "final_distinct_ess": ess_distinct,
        "final_num_distinct": num_distinct,
        "final_acceptance": stats.acceptance_rate[-1],
        "moves_per_temperature": float(np.mean(stats.num_moves[: int(reached[0]) + 1]))
        if reached.size
        else float(np.mean(stats.num_moves)),
    }


# --- Gaussian ------------------------------------------------------------------------------------

DIM = 5
PRIOR_SD = 10.0
MU = np.linspace(-2.0, 2.0, DIM)
POST_VAR = 1 / (1 / PRIOR_SD**2 + 1)
POST_MEAN = POST_VAR * MU
LOG_Z = float(
    np.sum(-0.5 * np.log(2 * np.pi * (PRIOR_SD**2 + 1)) - 0.5 * MU**2 / (PRIOR_SD**2 + 1))
)
PRIOR = multivariate_normal(np.zeros(DIM), PRIOR_SD**2 * np.eye(DIM))


class Gaussian:
    """Prior N(0, 10^2 I), likelihood N(x; mu, I), as log prior + phi * log likelihood."""

    dim = DIM

    def logpdf(self, x, phi=1.0):
        x = np.atleast_2d(x)
        log_prior = -0.5 * np.sum(x**2, -1) / PRIOR_SD**2 - 0.5 * DIM * np.log(
            2 * np.pi * PRIOR_SD**2
        )
        log_lik = -0.5 * np.sum((x - MU) ** 2, -1) - 0.5 * DIM * np.log(2 * np.pi)
        return log_prior + phi * log_lik

    def logpdfgrad(self, x, phi=1.0):
        x = np.atleast_2d(x)
        return -x / PRIOR_SD**2 - phi * (x - MU)


GAUSSIAN_MOVES = (1, "adaptive")


def run_gaussian(seeds, num_samples=512, num_iters=60):
    rows = []
    for threshold in (0.0, 0.5, 1.0):
        for moves, measure in itertools.product(GAUSSIAN_MOVES, ("ess", "cess")):
            for seed in seeds:
                sampler = pysmc.TemperedSMCSampler(
                    Gaussian(),
                    "rw",
                    tempering_scheme="adaptive",
                    seed=seed,
                    initial_distribution=PRIOR,
                    resampling_threshold=threshold,
                    adaptation="metric",
                    moves=moves,
                )
                tempering = set_tempering(sampler, measure)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    state, stats = sampler.run(num_samples, num_iters)
                mean = stats.mean_estimate[-1]
                rows.append(
                    {
                        "experiment": "gaussian",
                        "threshold": threshold,
                        "moves": str(moves),
                        "measure": measure,
                        "seed": seed,
                        "mean_rmse": float(np.sqrt(np.mean((mean - POST_MEAN) ** 2))),
                        "log_z_error": float(stats.log_normalising_constant[-1] - LOG_Z),
                        **summarise_run(sampler, tempering, state, stats),
                    }
                )
    return pd.DataFrame(rows)


# --- ARMA ----------------------------------------------------------------------------------------


def arma_reference():
    table = np.loadtxt(ARMA / "arma.params", usecols=(1, 2))
    return table[:, 0], table[:, 1]  # posterior mean and SD of mu, phi, theta, sigma


def run_arma(seeds, num_samples=256, num_iters=40, trajectories=None):
    target = pysmc.StanModel("arma", str(ARMA / "arma.stan"), data_path=str(ARMA / "arma.json"))
    ref_mean, ref_sd = arma_reference()
    configs = {
        "(a) fixed": {},
        "(b) adapted metric": {"adaptation": "metric"},
    }
    rows = []
    for config, extra in configs.items():
        for measure in ("ess", "cess"):
            for seed in seeds:
                sampler = pysmc.TemperedSMCSampler(
                    target, "nuts", {"step_size": 0.3}, "adaptive", seed=seed, **extra
                )
                tempering = set_tempering(sampler, measure)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    state, stats = sampler.run(num_samples, num_iters, record_states=True)
                z = (stats.mean_estimate[-1][: len(ref_mean)] - ref_mean) / ref_sd
                rows.append(
                    {
                        "experiment": "arma",
                        "config": config,
                        "measure": measure,
                        "seed": seed,
                        "max_abs_z": float(np.max(np.abs(z))),
                        **summarise_run(sampler, tempering, state, stats),
                    }
                )
                if trajectories is not None and seed == seeds[0]:
                    distinct = [
                        distinct_ess(s.positions, s.normalised_weights, sampler.executor)
                        for s in stats.states
                    ]
                    trajectories[(config, measure)] = {
                        "phi": stats.phi.copy(),
                        "num_distinct": stats.num_distinct.copy(),
                        "ess": np.array([d[0] for d in distinct]),
                        "distinct_ess": np.array([d[1] for d in distinct]),
                    }
    return pd.DataFrame(rows)


# --- Summaries -----------------------------------------------------------------------------------


def to_markdown(df):
    """A pipe table, without needing tabulate."""
    header = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def median_iqr(x):
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return "–"
    q1, q2, q3 = np.nanpercentile(x, [25, 50, 75])
    return f"{q2:.3g} [{q1:.3g}, {q3:.3g}]"


def summarise_gaussian(df):
    out = []
    for (threshold, measure), g in df.groupby(["threshold", "measure"], sort=False):
        out.append(
            {
                "resampling_threshold": threshold,
                "measure": measure,
                "reached phi = 1": f"{np.mean(g.final_phi >= 1):.0%}",
                "iterations to phi = 1": median_iqr(g.iters_to_phi_1),
                "mean RMSE": median_iqr(g.mean_rmse),
                "moves per temperature": median_iqr(g.moves_per_temperature),
                "log Z error": median_iqr(g.log_z_error),
                "log Z error SD": f"{g.log_z_error.std():.2g}",
                "final ESS": median_iqr(g.final_ess),
                "final distinct fraction": median_iqr(g.distinct_fraction),
                "flagged": f"{g.flagged.mean():.0%}",
            }
        )
    return pd.DataFrame(out)


def summarise_arma(df):
    out = []
    for (config, measure), g in df.groupby(["config", "measure"], sort=False):
        out.append(
            {
                "configuration": config,
                "measure": measure,
                "reached phi = 1": f"{np.mean(g.final_phi >= 1):.0%}",
                "final phi": median_iqr(g.final_phi),
                "final distinct particles": median_iqr(g.final_num_distinct),
                "flagged": f"{g.flagged.mean():.0%}",
                "final distinct ESS": median_iqr(g.final_distinct_ess),
                "final ESS (weights)": median_iqr(g.final_ess),
                "max abs z of mean": median_iqr(g.max_abs_z),
            }
        )
    return pd.DataFrame(out)


def plot_trajectories(trajectories, path):
    """phi and the share of distinct particles per iteration, for fixed and adapted moves."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    styles = {"(a) fixed": "tab:red", "(b) adapted metric": "tab:blue"}
    for config, colour in styles.items():
        t = trajectories[(config, "ess")]
        n = 256
        k = np.arange(1, len(t["phi"]) + 1)
        axes[0].step(k, t["phi"], where="post", color=colour, label=config)
        axes[1].plot(k, t["ess"] / n, color=colour, ls="--", label=f"{config}: ESS / N")
        axes[1].plot(k, t["num_distinct"] / n, color=colour, label=f"{config}: distinct / N")
    axes[1].axhline(DISTINCT_FRACTION_WARNING, color="grey", lw=0.8, ls=":")
    axes[0].set(xlabel="iteration", ylabel="phi", title="Temperature")
    axes[1].set(xlabel="iteration", ylabel="fraction of N", title="ESS vs distinct particles")
    axes[0].legend()
    axes[1].legend(fontsize=8)
    fig.suptitle(f"ARMA, NUTS, N = 256, seed {SEEDS_ARMA[0]}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


SEEDS_ARMA = list(range(13, 23))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="3 seeds per configuration")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    seeds_gauss = list(range(3 if args.quick else 20))
    seeds_arma = SEEDS_ARMA[:3] if args.quick else SEEDS_ARMA

    gauss = run_gaussian(seeds_gauss)
    one_move = gauss[gauss.moves == "1"]
    adaptive = gauss[gauss.moves == "adaptive"]
    gauss.to_csv(RESULTS / "gaussian.csv", index=False)
    trajectories = {}
    arma = run_arma(seeds_arma, trajectories=trajectories)
    arma.to_csv(RESULTS / "arma.csv", index=False)

    tables = (
        "## Gaussian, one move per temperature\n\n"
        + to_markdown(summarise_gaussian(one_move))
        + "\n\n## Gaussian, adaptive moves\n\n"
        + to_markdown(summarise_gaussian(adaptive))
        + "\n\n## ARMA\n\n"
        + to_markdown(summarise_arma(arma))
        + "\n"
    )
    (RESULTS / "summary.md").write_text(tables)
    plot_trajectories(trajectories, HERE / "arma_trajectories.png")
    print(tables)
