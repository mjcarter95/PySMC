import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


def create_trace_plot(smcs, parameters=None, plot_name=None, output_dir=None):
    """
    Create a trace plot for the parameters of the model.

    Args:
        smcs (): The SMC sampler.
        parameters (list): The parameters to plot. If None, all parameters are plotted.
        output_dir (pathlib.Path): The output directory to save the plot to. If None, the plot is saved to cwd/plots/traces.    
    """

    indexed_plot_name = lambda i: f"trace_plot_{i}.png" if plot_name is None else f"{plot_name}_{i}.png"

    if output_dir is None:
        output_dir = Path(Path.cwd(), "plots", "traces")
    
    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    if not hasattr(smcs, "x_saved"):
        raise AttributeError("SMC sampler does not contain saved samples.")

    # x_saved is a matrix shape [K, N, D], for each N create a plot with D subplots
    # which shows the trace of the sample over K iterations
    K, N, D = smcs.x_saved.shape

    if parameters is None:
        parameters = range(D)

    for n in range(N):
        fig, axs = plt.subplots(len(parameters), 1, figsize=(10, 10))
        for i, p in enumerate(parameters):
            axs[i].plot(smcs.x_saved[:, n, i])
            axs[i].set_title(f"Parameter {p}")
        fig.savefig(Path(output_dir, indexed_plot_name(n)))
        plt.close(fig)
