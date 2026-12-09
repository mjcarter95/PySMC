"""Code shared by the paper experiments: find Stan Test Suite models, run samplers, save results.

Each paper directory has a ``sample_stan_model.py`` that lists its sampler configurations and
calls :func:`run_experiments`. The results of one configuration go in

    <output-dir>/<num_samples>/<num_iters>/<configuration name>/<run>/

with a ``config.json`` in the configuration directory that records the model, its gold standard
and the sampler settings, so ``create_hyperparameter_summaries.py`` can summarise any results
directory without knowing how it was laid out.
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

from pysmc import SMCSampler, StanModel, TemperedSMCSampler

PAPERS_DIR = Path(__file__).resolve().parent
TEST_SUITE_DIR = PAPERS_DIR / "stan_test_suite"
GOLD_STANDARD_DIR = TEST_SUITE_DIR / "gold_standards"
MODEL_SETS = ("benchmark-models", "example-models")

# Defaults for models whose model_config.json leaves a setting out.
DEFAULT_MODEL_CONFIG = {"step_size": 0.5, "num_steps": 5, "rw_cov": 0.5}


def check_test_suite(model_sets=("benchmark-models",)):
    """Raise a helpful error if the Stan Test Suite submodule has not been fetched."""
    for model_set in model_sets:
        if not any((TEST_SUITE_DIR / model_set).glob("**/*.stan")):
            raise FileNotFoundError(
                f"No Stan models found in {TEST_SUITE_DIR / model_set}. Fetch the Stan Test "
                "Suite first (see comparisons/README.md): git submodule update --init "
                + ("--recursive " if model_set == "example-models" else "")
                + "comparisons/stan_test_suite"
            )


def gold_standard_path(model_path):
    """Path of a model's gold standard: same folders as the model, under gold_standards/."""
    model_path = Path(model_path).resolve()
    relative_dir = model_path.parent.relative_to(TEST_SUITE_DIR)
    return GOLD_STANDARD_DIR / relative_dir / f"{model_path.stem}_gold_standard.json"


def find_models(model_sets=("benchmark-models",), names=None):
    """Stan models in the test suite that have a gold standard, optionally only those named.

    Returns:
        List of ``(model_path, gold_standard_path)``, sorted by model path.
    """
    check_test_suite(model_sets)
    models = []
    for model_set in model_sets:
        for model_path in sorted((TEST_SUITE_DIR / model_set).glob("**/*.stan")):
            if names is not None and model_path.stem not in names:
                continue
            gold_standard = gold_standard_path(model_path)
            if gold_standard.is_file():
                models.append((model_path, gold_standard))
    return models


def model_results_dir(results_root, model_path):
    """Where a model's results go: its folders in the test suite, under ``results_root``."""
    model_path = Path(model_path).resolve()
    relative_dir = model_path.parent.relative_to(TEST_SUITE_DIR)
    if relative_dir.name != model_path.stem:
        relative_dir = relative_dir / model_path.stem
    return Path(results_root) / relative_dir


def load_model_config(model_dir):
    """The model's ``model_config.json`` (step size, number of HMC steps, RW covariance)."""
    config_path = Path(model_dir) / "model_config.json"
    config = dict(DEFAULT_MODEL_CONFIG)
    if config_path.is_file():
        config.update(json.loads(config_path.read_text()))
    return config


def parse_args(description, default_runs):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-path", required=True, help="Path to the model's .stan file.")
    parser.add_argument("--output-dir", required=True, help="Directory for the model's results.")
    parser.add_argument(
        "--gold-standard",
        default=None,
        help="Path to the model's gold standard JSON (default: found in the test suite).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        nargs="+",
        default=list(range(default_runs)),
        help=f"Monte Carlo runs to do (default: 0 to {default_runs - 1}). Runs that already "
        "have results are skipped, so several processes can share a model's runs.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        nargs="+",
        default=None,
        help="Override the numbers of particles (for example, a small number for a quick test).",
    )
    parser.add_argument(
        "--num-iters", type=int, nargs="+", default=None, help="Override the numbers of iterations."
    )
    parser.add_argument(
        "--step-size", type=float, default=None, help="Override the HMC/NUTS step size."
    )
    parser.add_argument(
        "--num-steps", type=int, default=None, help="Override the number of HMC steps."
    )
    parser.add_argument("--rw-cov", type=float, default=None, help="Override the RW covariance.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Adaptive tempering's target ESS, as a fraction of the number of particles.",
    )
    parser.add_argument("--mpi", action="store_true", help="Run under MPI (use with mpirun).")
    parser.add_argument("--verbose", action="store_true", help="Show a progress bar per run.")
    return parser.parse_args()


def proposal_args(proposal, model_config, args, overrides=None):
    """Proposal arguments from the model config, the command line and the configuration."""
    if proposal == "rw":
        result = {"cov": args.rw_cov if args.rw_cov is not None else model_config["rw_cov"]}
    else:
        step_size = args.step_size if args.step_size is not None else model_config["step_size"]
        result = {"step_size": step_size}
        if proposal == "hmc":
            num_steps = args.num_steps if args.num_steps is not None else model_config["num_steps"]
            result["num_steps"] = num_steps
    result.update(overrides or {})
    return result


def build_sampler(config, target, model_config, args, executor, seed):
    """Build the sampler that a configuration describes.

    A configuration is a dict with ``sampler`` (``"smc"`` or ``"tempered"``), ``proposal``
    (``"rw"``, ``"hmc"`` or ``"nuts"``), ``recycling_scheme`` and, optionally,
    ``iteration_selection`` (``"all"``, the default, or ``"change_point"``) and
    ``proposal_args`` (merged over the model's step sizes). An ``"smc"`` configuration also
    has ``lkernel``; a ``"tempered"`` one has ``tempering_scheme``, and may have any other
    keyword argument of :class:`pysmc.TemperedSMCSampler` under ``sampler_args``.
    """
    proposal = config["proposal"]
    common = {
        "proposal": proposal,
        "proposal_args": proposal_args(proposal, model_config, args, config.get("proposal_args")),
        "recycling_scheme": config.get("recycling_scheme", "none"),
        "iteration_selection": config.get("iteration_selection", "all"),
        "executor": executor,
        "seed": seed,
    }
    if config["sampler"] == "smc":
        return SMCSampler(target, lkernel=config.get("lkernel", "reverse_proposal"), **common)
    if config["sampler"] == "tempered":
        tempering_args = None
        if config.get("tempering_scheme", "adaptive") == "adaptive":
            tempering_args = {"alpha": args.alpha}
        return TemperedSMCSampler(
            target,
            tempering_scheme=config.get("tempering_scheme", "adaptive"),
            tempering_args=tempering_args,
            **common,
            **config.get("sampler_args", {}),
        )
    raise ValueError(f"Unknown sampler {config['sampler']!r}: use 'smc' or 'tempered'.")


def save_results(stats, output_dir):
    """Save a run's estimates and diagnostics, one CSV per statistic (row k = iteration k)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "mean_estimates": stats.mean_estimate,
        "variance_estimates": stats.variance_estimate,
        "recycled_mean_estimates": stats.recycled_mean_estimate,
        "recycled_variance_estimates": stats.recycled_variance_estimate,
        "log_normalising_constant": stats.log_normalising_constant,
        "ess": stats.ess,
        "acceptance_rates": stats.acceptance_rate,
        "resampled": np.asarray(stats.resampled, dtype=int),
        "recycling_constants": stats.recycling_constants,
        "num_divergent": stats.num_divergent,
    }
    if hasattr(stats, "phi"):
        arrays["phi"] = stats.phi
        arrays["num_moves"] = stats.num_moves
        arrays["num_evaluations"] = stats.num_evaluations
    for name, values in arrays.items():
        np.savetxt(output_dir / f"{name}.csv", values, delimiter=",")
    # Written last: its presence marks a complete run.
    (output_dir / "runtime.txt").write_text(f"{stats.run_time}\n")


def run_experiments(configs, num_samples, num_iters, default_runs, base_seed, description):
    """Run every configuration on one Stan model, for each Monte Carlo run.

    Args:
        configs: Dict from configuration name to configuration (see :func:`build_sampler`).
        num_samples: Numbers of particles; each is run with each number of iterations.
        num_iters: Numbers of iterations.
        default_runs: Number of Monte Carlo runs when ``--runs`` is not given.
        base_seed: Run r of every configuration uses seed ``base_seed + r``.
        description: Description of the script, for ``--help``.
    """
    args = parse_args(description, default_runs)
    num_samples = args.num_samples or num_samples
    num_iters = args.num_iters or num_iters

    if args.mpi:
        from pysmc.executor.mpi import MPIExecutor

        executor = MPIExecutor()
    else:
        from pysmc.executor.sequential import SequentialExecutor

        executor = SequentialExecutor()
    is_root = executor.rank == 0

    model_path = Path(args.model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Stan model {model_path} not found.")
    data_path = model_path.with_suffix(".json")
    gold_standard = Path(args.gold_standard or gold_standard_path(model_path)).resolve()
    model_config = load_model_config(model_path.parent)

    target = StanModel(
        model_name=model_path.stem,
        model_path=str(model_path),
        data_path=str(data_path) if data_path.is_file() else None,
        executor=executor,
    )
    output_dir = Path(args.output_dir)
    # A model can be tempered only if it has phi in its data and its Stan code uses it (sir's
    # data has phi, but its likelihood ignores it).
    if not (target.temperable and "phi" in model_path.read_text()):
        skipped = [name for name, config in configs.items() if config["sampler"] == "tempered"]
        configs = {name: c for name, c in configs.items() if name not in skipped}
        if is_root and skipped:
            print(f"{model_path.stem} can't be tempered: skipping {', '.join(skipped)}")
    if is_root:
        print(
            f"{model_path.stem}: {target.dim} dimensions, {len(configs)} configurations, "
            f"runs {args.runs}, {executor.num_procs} process(es)"
        )

    for N in num_samples:
        if N % executor.num_procs:
            if is_root:
                print(f"Skipping N = {N}: not divisible by {executor.num_procs} processes")
            continue
        for K in num_iters:
            for name, config in configs.items():
                config_dir = output_dir / str(N) / str(K) / name
                if is_root:
                    config_dir.mkdir(parents=True, exist_ok=True)
                    record = {
                        "model": model_path.stem,
                        "model_path": str(model_path),
                        "data_path": str(data_path) if data_path.is_file() else None,
                        "gold_standard": str(gold_standard),
                        "num_samples": N,
                        "num_iters": K,
                        "proposal_args": proposal_args(
                            config["proposal"], model_config, args, config.get("proposal_args")
                        ),
                        "num_procs": executor.num_procs,
                        **config,
                    }
                    (config_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n")

                for run in args.runs:
                    run_dir = config_dir / str(run)
                    if (run_dir / "runtime.txt").is_file():
                        continue
                    if is_root:
                        print(f"[{name}, run {run}] N = {N}, K = {K}", flush=True)
                    try:
                        sampler = build_sampler(
                            config, target, model_config, args, executor, base_seed + run
                        )
                        _, stats = sampler.run(N, K, verbose=args.verbose and is_root)
                    except Exception:
                        # Record the failure and carry on with the next run.
                        if is_root:
                            run_dir.mkdir(parents=True, exist_ok=True)
                            (run_dir / "error.txt").write_text(traceback.format_exc())
                            print(f"[{name}, run {run}] failed:", file=sys.stderr)
                            traceback.print_exc()
                        continue
                    if is_root:
                        save_results(stats, run_dir)
                        (run_dir / "error.txt").unlink(missing_ok=True)


def write_experiments_file(paper_dir, default_models, description):
    """Write ``<paper_dir>/experiments.txt``: one ``sample_stan_model.py`` command per model.

    Command-line options choose the models (``--models``, default ``default_models``; None for
    every benchmark model with a gold standard), whether to search example-models too, the
    results directory (default ``<paper_dir>/results``), and the number of MPI processes per
    command (``--procs``, default 1: no MPI; with more, each command runs under ``--launcher``,
    default ``mpirun``).
    """
    paper_dir = Path(paper_dir).resolve()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--models",
        nargs="+",
        default=default_models,
        help="Models to run (default: "
        + (" ".join(default_models) if default_models else "every benchmark model")
        + ").",
    )
    parser.add_argument(
        "--include-example-models",
        action="store_true",
        help="Also search example-models (needs the nested submodule).",
    )
    parser.add_argument("--results-dir", type=Path, default=paper_dir / "results")
    parser.add_argument(
        "--procs",
        type=int,
        default=1,
        help="MPI processes per model (default 1: no MPI). A power of two that divides the "
        "number of particles. Running J commands at once uses J x procs cores.",
    )
    parser.add_argument(
        "--launcher",
        default="mpirun",
        help="MPI launcher for --procs > 1 (default: mpirun), e.g. mpiexec or srun.",
    )
    args = parser.parse_args()
    if args.procs < 1 or args.procs & (args.procs - 1):
        raise ValueError(f"--procs must be a power of two, got {args.procs}.")

    model_sets = ["benchmark-models"]
    if args.include_example_models:
        model_sets.append("example-models")
    models = find_models(model_sets, names=set(args.models) if args.models else None)
    print(f"Found {len(models)} models with gold standards: {[m.stem for m, _ in models]}")

    script = paper_dir / "sample_stan_model.py"
    if args.procs > 1:
        command = f"{args.launcher} -np {args.procs} python3 {script} --mpi"
    else:
        command = f"python3 {script}"
    with open(paper_dir / "experiments.txt", "w") as f:
        for model_path, gold_standard in models:
            output_dir = model_results_dir(args.results_dir, model_path)
            f.write(
                f"{command} --model-path {model_path} --gold-standard {gold_standard} "
                f"--output-dir {output_dir}\n"
            )
    processes = f", {args.procs} MPI processes each" if args.procs > 1 else ""
    print(f"Wrote {paper_dir / 'experiments.txt'}{processes}")
