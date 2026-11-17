import json
import textwrap
from pathlib import Path

## EDIT THESE VARIABLES
EXPERIMENT_NAME = "scaling_analysis"  # Same as the directory for the paper
EMAIL = "m.j.carter2@liverpool.ac.uk"
N_PROCS = 32
TIME_LIMIT = "24:00:00"
PARTITIONS = "bighyp,nodes"

PYSMC_VENV_DIR = Path("/users/sgmcart3/volatile4/pysmc_env")

# CHANGE THESE PATHS IF NOT AUTOMAGICALLY FOUND
PYSMC_DIR = Path(__file__).parent.parent.parent
TEST_SUITE_DIR = Path(PYSMC_DIR, "papers", "stan_test_suite")

## DO NOT EDIT THESE PATHS
BENCHMARK_MODEL_DIR = Path.joinpath(TEST_SUITE_DIR, "benchmark-models")
EXAMPLE_MODEL_DIR = Path(TEST_SUITE_DIR, "example-models")
GOLD_STANDARD_DIR = Path(TEST_SUITE_DIR, "gold_standards")
EXPERIMENT_OUTPUT_DIR = Path.joinpath(PYSMC_DIR, "papers", EXPERIMENT_NAME)
RESULT_OUTPUT_DIR = Path.joinpath(PYSMC_DIR, "papers", EXPERIMENT_NAME, "results")


def main():
    # Create experiment output directory
    EXPERIMENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Find all example models, benchmark models, and gold standards
    benchmark_models = list(BENCHMARK_MODEL_DIR.glob("**/*.stan"))
    example_models = list(EXAMPLE_MODEL_DIR.glob("**/*.stan"))
    gold_standards = list(GOLD_STANDARD_DIR.glob("**/*.json"))
    print(
        f"There are {len(list(benchmark_models))} benchmark models, {len(list(example_models))} example models, and {len(list(gold_standards))} gold standards"
    )

    models = benchmark_models  # + example_models
    filtered_models = []
    for model in models:
        for gold_standard in gold_standards:
            if f"{model.stem}_gold_standard" == gold_standard.stem:
                filtered_models.append((model, gold_standard))
                break

    print(f"Found {len(filtered_models)} models with gold standards")

    # Create a job for each model
    _experiment_dir = Path.joinpath(EXPERIMENT_OUTPUT_DIR, "slurm")
    _slurm_out_dir = Path.joinpath(EXPERIMENT_OUTPUT_DIR, "slurm", "slurm_out")
    _slurm_out_dir.mkdir(parents=True, exist_ok=True)
    for model, gold_standard in filtered_models:
        model_name = model.stem
        model_dir = model.parent
        output_dir = str(model_dir).replace(str(TEST_SUITE_DIR), "")
        if model_name not in output_dir:
            output_dir = Path.joinpath(Path(output_dir), model_name)
        _output_dir = str(RESULT_OUTPUT_DIR) + str(output_dir)
        with open(gold_standard) as f2:
            data = json.load(f2)
            step_size = data["step_size"]

        _path = Path.joinpath(_experiment_dir, f"{model_name}.sh")
        with open(_path, "w") as f:
            f.write(
                textwrap.dedent(f"""\
                #!/bin/bash -l

                #SBATCH -D /users/sgmcart3/volatile4/pysmc/papers/{EXPERIMENT_NAME}
                #SBATCH --export=ALL
                #SBATCH -J {EXPERIMENT_NAME}_{model_name.replace("-", "_")}
                #SBATCH -t {TIME_LIMIT}
                #SBATCH -n {N_PROCS}
                #SBATCH --mail-user={EMAIL}
                #SBATCH --mail-type=ALL
                #SBATCH -p {PARTITIONS}
                #SBATCH -o ./slurm/slurm_out/slurm-%A_%a.out
                SBATCH --exclusive

                module load compilers/gcc/9.3.0
                module load mpi/openmpi/4.1.1/gcc-9.3.0
                module load apps/anaconda3/5.2.0-python37

                module list

                source activate {PYSMC_VENV_DIR}

                mpirun -np {N_PROCS} python3 sample_stan_model.py --model {model_name} --model-dir {model_dir} --output-dir {_output_dir} --step-size {step_size}
                """)
            )


if __name__ == "__main__":
    main()
