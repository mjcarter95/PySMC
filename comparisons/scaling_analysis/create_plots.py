"""Plot the scaling analysis: run time, error and MPI scaling of every model.

Reads the CSV summaries written by ``comparisons/create_hyperparameter_summaries.py``, laid out as
``<summary-dir>/p<P>/<model>/<N>/<K>/<configuration>/`` for P MPI processes. Writes to the plot
directory:

- ``p<P>/<model>/runtime.png``: for P processes, one heatmap per sampler configuration of the
  mean run time over the Monte Carlo runs, number of particles N against number of iterations K;
- ``p<P>/<model>/error.png``: the same grid of the final-iteration MSE against the gold standard,
  of the recycled mean (top row) and recycled SD (bottom row), averaged over runs. The estimates
  barely depend on P (only through the random numbers), so compare (N, K), not P, here;
- ``<model>/speedup.png``: speedup S(P) = T(P0) / T(P) against P, where P0 is the smallest P run
  for that (configuration, N, K), normally 1. One row per configuration, one panel per N, one
  line per K; the dashed line is ideal scaling, P / P0;
- ``<model>/efficiency.png``: parallel efficiency S(P) * P0 / P, which is 1 for ideal scaling;
- ``<model>/weak_scaling.png``: weak scaling, with the particles per process N / P fixed: weak
  efficiency T(P0) / T(P), where P0 is the smallest P run with that N / P and K. One row per
  configuration, one panel per K, one line per N / P; 1 is ideal (more processes handle
  proportionally more particles in the same time);
- ``<model>/scaling.csv``: every (configuration, P, N, K) cell of all of the above.

Heatmap colours are on a log scale; empty cells are (N, K) without summaries.

    python ../create_hyperparameter_summaries.py --results-dir results
    python create_plots.py
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LogNorm

sns.set_style("whitegrid")

PAPER_DIR = Path(__file__).resolve().parent
ERRORS = [("recycled_mean", "MSE of the recycled mean"), ("recycled_sd", "MSE of the recycled SD")]
RANKS_DIR = re.compile(r"p(\d+)")


def final_value(csv_dir, name):
    path = csv_dir / name
    if not path.is_file():
        return np.nan
    values = np.loadtxt(path, delimiter=",", ndmin=1)
    return values[-1] if values.size else np.nan


def collect(summary_dir):
    """Model (path relative to p<P>) -> list of cells {config, P, N, K, run_time, *_mse}."""
    models = defaultdict(list)
    for run_time_path in summary_dir.glob("**/csv/run_time.txt"):
        config_dir = run_time_path.parents[1]
        parts = config_dir.relative_to(summary_dir).parts
        # p<P>/<model path...>/<N>/<K>/<config>
        match = RANKS_DIR.fullmatch(parts[0])
        if match is None or len(parts) < 5 or not (parts[-3].isdigit() and parts[-2].isdigit()):
            continue
        cell = {
            "config": parts[-1],
            "P": int(match.group(1)),
            "N": int(parts[-3]),
            "K": int(parts[-2]),
            "run_time": float(run_time_path.read_text().split()[0]),
        }
        for quantity, _ in ERRORS:
            cell[f"{quantity}_mse"] = final_value(config_dir / "csv", f"{quantity}_mse_mean.csv")
        models[Path(*parts[1:-3])].append(cell)
    return models


def add_speedup(cells):
    """Add speedup and efficiency to each cell, relative to the smallest P of its (config, N, K)."""
    groups = defaultdict(list)
    for c in cells:
        groups[(c["config"], c["N"], c["K"])].append(c)
    for group in groups.values():
        base = min(group, key=lambda c: c["P"])
        for c in group:
            c["P0"] = base["P"]
            c["speedup"] = base["run_time"] / c["run_time"]
            c["efficiency"] = c["speedup"] * base["P"] / c["P"]


def add_weak_scaling(cells):
    """Add weak efficiency to each cell, relative to the smallest P with the same N / P and K."""
    groups = defaultdict(list)
    for c in cells:
        c["N_per_P"] = c["N"] // c["P"]
        groups[(c["config"], c["N_per_P"], c["K"])].append(c)
    for group in groups.values():
        base = min(group, key=lambda c: c["P"])
        for c in group:
            c["weak_P0"] = base["P"]
            c["weak_efficiency"] = base["run_time"] / c["run_time"]


def plot_weak_scaling(name, cells, path):
    """Weak efficiency against P: one row per config, one panel per K, one line per N / P."""
    configs = sorted({c["config"] for c in cells})
    Ks = sorted({c["K"] for c in cells})
    per_rank = sorted({c["N_per_P"] for c in cells})
    colours = dict(zip(per_rank, sns.color_palette("viridis", len(per_rank)), strict=True))
    fig, axs = plt.subplots(
        len(configs),
        len(Ks),
        figsize=(3.5 * len(Ks), 3.2 * len(configs)),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    plotted = False
    for row, config in enumerate(configs):
        for col, K in enumerate(Ks):
            ax = axs[row, col]
            for n in per_rank:
                line = sorted(
                    (c for c in cells if (c["config"], c["K"], c["N_per_P"]) == (config, K, n)),
                    key=lambda c: c["P"],
                )
                if len(line) < 2:
                    continue
                plotted = True
                ax.plot(
                    [c["P"] for c in line],
                    [c["weak_efficiency"] for c in line],
                    "o-",
                    color=colours[n],
                    label=f"N / P = {n}",
                )
            ax.axhline(1, color="k", linestyle="--", linewidth=1, label="ideal")
            ax.set_xscale("log", base=2)
            ax.set_title(f"{config}, K = {K}", fontsize="medium")
            if row == len(configs) - 1:
                ax.set_xlabel("MPI processes P")
            if col == 0:
                ax.set_ylabel("Weak efficiency")
    if not plotted:
        plt.close(fig)
        return False
    handles, labels = [], []
    for ax in axs.ravel():
        for h, label in zip(*ax.get_legend_handles_labels(), strict=True):
            if label not in labels:
                handles.append(h)
                labels.append(label)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6))
    fig.suptitle(f"{name}: weak scaling (particles per process fixed)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return True


def grid(cells, config, key):
    """Values of one configuration as an (N, K) grid, with the sorted N and K."""
    Ns = sorted({c["N"] for c in cells})
    Ks = sorted({c["K"] for c in cells})
    values = np.full((len(Ns), len(Ks)), np.nan)
    for c in cells:
        if c["config"] == config:
            values[Ns.index(c["N"]), Ks.index(c["K"])] = c[key]
    return values, Ns, Ks


def heatmap(ax, values, Ns, Ks, title, colourbar_label):
    finite = values[np.isfinite(values) & (values > 0)]
    norm = (
        LogNorm(finite.min(), finite.max()) if finite.size and finite.min() < finite.max() else None
    )
    sns.heatmap(
        values,
        ax=ax,
        annot=True,
        fmt=".2g",
        norm=norm,
        cmap="viridis",
        xticklabels=Ks,
        yticklabels=Ns,
        cbar_kws={"label": colourbar_label},
        mask=~np.isfinite(values),
    )
    ax.invert_yaxis()  # N grows upwards
    ax.set_xlabel("Iterations K")
    ax.set_ylabel("Particles N")
    ax.set_title(title)


def plot_heatmaps(name, cells, plot_dir):
    """Run time and error over (N, K), for one model at one number of processes."""
    configs = sorted({c["config"] for c in cells})
    P = cells[0]["P"]
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(1, len(configs), figsize=(6 * len(configs), 5), squeeze=False)
    for ax, config in zip(axs[0], configs, strict=True):
        values, Ns, Ks = grid(cells, config, "run_time")
        heatmap(ax, values, Ns, Ks, f"{name}, {config}, P = {P}: run time", "Seconds")
    fig.tight_layout()
    fig.savefig(plot_dir / "runtime.png")
    plt.close(fig)

    fig, axs = plt.subplots(
        len(ERRORS), len(configs), figsize=(6 * len(configs), 5 * len(ERRORS)), squeeze=False
    )
    for row, (quantity, title) in enumerate(ERRORS):
        for col, config in enumerate(configs):
            values, Ns, Ks = grid(cells, config, f"{quantity}_mse")
            heatmap(axs[row, col], values, Ns, Ks, f"{name}, {config}, P = {P}: {title}", "MSE")
    fig.tight_layout()
    fig.savefig(plot_dir / "error.png")
    plt.close(fig)


def plot_scaling(name, cells, key, ylabel, path):
    """``key`` (speedup or efficiency) against P: one row per config, one panel per N."""
    configs = sorted({c["config"] for c in cells})
    Ns = sorted({c["N"] for c in cells})
    Ks = sorted({c["K"] for c in cells})
    colours = dict(zip(Ks, sns.color_palette("viridis", len(Ks)), strict=True))
    fig, axs = plt.subplots(
        len(configs),
        len(Ns),
        figsize=(3.5 * len(Ns), 3.2 * len(configs)),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for row, config in enumerate(configs):
        for col, N in enumerate(Ns):
            ax = axs[row, col]
            Ps_all = []
            for K in Ks:
                line = sorted(
                    (c for c in cells if (c["config"], c["N"], c["K"]) == (config, N, K)),
                    key=lambda c: c["P"],
                )
                if len(line) < 2:
                    continue
                Ps = [c["P"] for c in line]
                Ps_all += Ps
                ax.plot(Ps, [c[key] for c in line], "o-", color=colours[K], label=f"K = {K}")
            if Ps_all:
                P0, Pmax = min(Ps_all), max(Ps_all)
                ideal = [P0, Pmax]
                if key == "speedup":
                    ax.plot(ideal, [1, Pmax / P0], "k--", linewidth=1, label="ideal")
                else:
                    ax.axhline(1, color="k", linestyle="--", linewidth=1, label="ideal")
            ax.set_xscale("log", base=2)
            if key == "speedup":
                ax.set_yscale("log", base=2)
            ax.set_title(f"{config}, N = {N}", fontsize="medium")
            if row == len(configs) - 1:
                ax.set_xlabel("MPI processes P")
            if col == 0:
                ax.set_ylabel(ylabel)
    handles, labels = [], []
    for ax in axs.ravel():
        for h, label in zip(*ax.get_legend_handles_labels(), strict=True):
            if label not in labels:
                handles.append(h)
                labels.append(label)
    if not handles:
        plt.close(fig)
        return False
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.suptitle(f"{name}: {ylabel.lower()}")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return True


def main(args):
    summary_dir = Path(args.summary_dir).resolve()
    plot_root = Path(args.plot_dir)
    models = collect(summary_dir)
    if not models:
        raise FileNotFoundError(
            f"No summaries in {summary_dir} (expected p<P>/<model>/<N>/<K>/<config>/); run "
            "create_hyperparameter_summaries.py first."
        )
    for model, cells in sorted(models.items()):
        name = model.name
        for P in sorted({c["P"] for c in cells}):
            plot_heatmaps(name, [c for c in cells if c["P"] == P], plot_root / f"p{P}" / model)

        add_speedup(cells)
        model_dir = plot_root / model
        model_dir.mkdir(parents=True, exist_ok=True)
        scaled = plot_scaling(name, cells, "speedup", "Speedup", model_dir / "speedup.png")
        plot_scaling(name, cells, "efficiency", "Parallel efficiency", model_dir / "efficiency.png")
        add_weak_scaling(cells)
        plot_weak_scaling(name, cells, model_dir / "weak_scaling.png")
        rows = sorted(cells, key=lambda c: (c["config"], c["N"], c["K"], c["P"]))
        with open(model_dir / "scaling.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        note = "" if scaled else " (one P only: no speedup plots)"
        print(f"Plotted {model}{note}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", type=str, default=str(PAPER_DIR / "output"))
    parser.add_argument("--plot-dir", type=str, default=str(PAPER_DIR / "plots"))
    main(parser.parse_args())
