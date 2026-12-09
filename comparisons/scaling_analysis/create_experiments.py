"""Write a SLURM script per benchmark model and number of MPI processes for the scaling analysis.

    python create_experiments.py --env /path/to/env --email you@example.com
    for f in slurm/*.sh; do sbatch "$f"; done

Each script runs one model on P processes (one per value of --ranks). The scripts go in
scaling_analysis/slurm/ and their logs in scaling_analysis/slurm/slurm_out/; the results of P
processes go in scaling_analysis/results/p<P>/, laid out like the test suite. The defaults suit
Barkla, the University of Liverpool cluster; change --modules and --partition for another.

Keep the largest P within one node (--exclusive gives each job whole nodes) unless you mean to
measure communication between nodes too: the timings then mix both effects.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stan_experiments import find_models, model_results_dir  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parent
EXPERIMENT_NAME = PAPER_DIR.name
DEFAULT_MODULES = ["compilers/gcc/9.3.0", "mpi/openmpi/4.1.1/gcc-9.3.0"]
DEFAULT_RANKS = [1, 2, 4, 8, 16, 32]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env",
        default=None,
        help="Conda environment (name or prefix) to activate, with PySMC installed.",
    )
    parser.add_argument("--email", default=None, help="Email address for SLURM notifications.")
    parser.add_argument(
        "--ranks",
        type=int,
        nargs="+",
        default=DEFAULT_RANKS,
        help="Numbers of MPI processes, one job each (default: %(default)s). Powers of two: the "
        "number of particles must divide evenly across the processes.",
    )
    parser.add_argument("--time", default="24:00:00", help="Time limit per job.")
    parser.add_argument("--partition", default="bighyp,nodes", help="SLURM partition(s).")
    parser.add_argument(
        "--modules", nargs="*", default=DEFAULT_MODULES, help="Modules to load in each job."
    )
    parser.add_argument("--models", nargs="+", default=None, help="Only these models.")
    parser.add_argument("--results-dir", type=Path, default=PAPER_DIR / "results")
    return parser.parse_args()


def slurm_script(args, name, procs, model_path, gold_standard, output_dir):
    script = PAPER_DIR / "sample_stan_model.py"
    header = [
        "#!/bin/bash -l",
        "",
        f"#SBATCH -D {PAPER_DIR}",
        "#SBATCH --export=ALL",
        f"#SBATCH -J {EXPERIMENT_NAME}_{name.replace('-', '_')}_p{procs}",
        f"#SBATCH -t {args.time}",
        f"#SBATCH -n {procs}",
        f"#SBATCH -p {args.partition}",
        "#SBATCH -o ./slurm/slurm_out/slurm-%j.out",
        "#SBATCH --exclusive",
    ]
    if args.email:
        header += [f"#SBATCH --mail-user={args.email}", "#SBATCH --mail-type=ALL"]
    body = [f"module load {module}" for module in args.modules]
    body += ["module list", ""]
    if args.env:
        body.append(f"conda activate {args.env}")
    body.append(
        f"mpirun -np {procs} python3 {script} --mpi --model-path {model_path} "
        f"--gold-standard {gold_standard} --output-dir {output_dir}"
    )
    return "\n".join(header) + "\n\n" + "\n".join(body) + "\n"


def main():
    args = parse_args()
    for procs in args.ranks:
        if procs < 1 or procs & (procs - 1):
            raise ValueError(f"--ranks must be powers of two, got {procs}.")
    models = find_models(["benchmark-models"], names=set(args.models) if args.models else None)
    print(f"Found {len(models)} models with gold standards")

    slurm_dir = PAPER_DIR / "slurm"
    (slurm_dir / "slurm_out").mkdir(parents=True, exist_ok=True)
    count = 0
    for model_path, gold_standard in models:
        for procs in args.ranks:
            output_dir = model_results_dir(args.results_dir / f"p{procs}", model_path)
            text = slurm_script(args, model_path.stem, procs, model_path, gold_standard, output_dir)
            (slurm_dir / f"{model_path.stem}_p{procs}.sh").write_text(text)
            count += 1
    print(f"Wrote {count} SLURM scripts to {slurm_dir}")


if __name__ == "__main__":
    main()
