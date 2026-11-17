from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt


def create_trace_plot(smcs, parameters=None, plot_samples=None, plot_name=None, output_dir=None):
    """
    Create a trace plot for the parameters of the model.

    Args:
        smcs (): The SMC sampler.
        parameters (list): The parameters to plot. If None, all parameters are plotted.
        plot_samples (list): The samples to plot. If None, all samples are plotted.
        plot_name (str): The name of the plot. If None, the plot is named trace_plot.png.
        output_dir (pathlib.Path): The output directory to save the plot to. If None, the plot is saved to cwd/plots/traces.
    """

    if plot_samples is None:
        plot_samples = []

    if output_dir is None:
        output_dir = Path(Path.cwd(), "plots", "traces")

    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    if not hasattr(smcs, "x_saved"):
        raise AttributeError(
            "SMC sampler does not contain saved samples. Please set save_samples=True when calling sample."
        )

    if not hasattr(smcs, "ancestor_indices"):
        raise AttributeError(
            "SMC sampler does not contain ancestor indices. Please set trace_ancestors=True when calling sample."
        )

    # x_saved is a matrix shape [K, N, D], for each N create a plot with D subplots
    # which shows the trace of the sample over K iterations
    K, N, D = smcs.x_saved.shape

    if parameters is None:
        parameters = range(D)

    for n in range(N):
        if n not in plot_samples:
            continue

        # Recover the sample trajectory using the ancestor indices
        x = np.zeros((K, D))
        x[0] = smcs.x_saved[0, n]
        for k in range(K - 1, 0, -1):
            if smcs.resampled[k]:
                x[k] = smcs.x_saved[k, smcs.ancestor_indices[k - 1, n]]
            else:
                x[k] = smcs.x_saved[k, n]

        # Plot the sample trajectory
        fig, axs = plt.subplots(len(parameters), 1, figsize=(10, 10))
        for i, p in enumerate(parameters):
            for k in range(K):
                if smcs.resampled[k]:
                    axs[i].axvline(
                        x=k,
                        color="red",
                        linestyle="--",
                        alpha=0.25,
                        label="Resample" if k == 0 else None,
                    )
            axs[i].plot(x[:, i])
            axs[i].set_ylabel(f"{p}")
            axs[i].set_xlabel("Iteration")
            axs[i].legend()

        fig.suptitle(f"{plot_name} - rw cov: {smcs.forward_kernel.cov}*I - Sample {n}")
        plt.tight_layout()
        indexed_plot_name = lambda i: (
            f"trace_plot_{i}.png" if plot_name is None else f"{plot_name}_{i}.png"
        )
        plt.savefig(Path(output_dir, indexed_plot_name(n)))
        plt.close()
