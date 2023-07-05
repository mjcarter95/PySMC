import json
import textwrap
from pathlib import Path

USER_EMAIL = "m.j.carter2@liverpool.ac.uk"
TEST_SUITE_DIR = Path("/users/sgmcart3/volatile4/Stan-Test-Suite")
PYSMC_DIR = Path("/users/sgmcart3/volatile4/pysmc")

## DO NOT EDIT THESE PATHS
BENCHMARK_MODEL_DIR = Path.joinpath(TEST_SUITE_DIR, "benchmark-models")
EXAMPLE_MODEL_DIR = Path(TEST_SUITE_DIR, "example-models")
GOLD_STANDARD_DIR = Path(TEST_SUITE_DIR, "gold_standards")
EXPERIMENT_OUTPUT_DIR = Path.joinpath(PYSMC_DIR, "stan_test_suite", "slurm", "tests", "experiments")
RESULT_OUTPUT_DIR = Path.joinpath(PYSMC_DIR, "stan_test_suite", "slurm", "tests", "results")
SLURM_OUTPUT_DIR = Path.joinpath(PYSMC_DIR, "stan_test_suite", "slurm", "tests", "slurm_out")


def main():
    # Create experiment output directory
    EXPERIMENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SLURM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Find all example models, benchmark models, and gold standards
    benchmark_models = list(BENCHMARK_MODEL_DIR.glob("**/*.stan"))
    example_models = list(EXAMPLE_MODEL_DIR.glob("**/*.stan"))
    gold_standards = list(GOLD_STANDARD_DIR.glob("**/*.json"))
    print(f"There are {len(list(benchmark_models))} benchmark models, {len(list(example_models))} example models, and {len(list(gold_standards))} gold standards")

    models = benchmark_models + example_models
    filtered_models = []
    for model in models:
        for gold_standard in gold_standards:
            if f"{model.stem}_gold_standard" == gold_standard.stem:
                filtered_models.append((model, gold_standard))
                break

    print(f"Found {len(filtered_models)} models with gold standards")

    # Create a compile job for each model
    _path = Path.joinpath(EXPERIMENT_OUTPUT_DIR, "compile_jobs.txt")
    with open(_path, "w") as f:
        for model, gold_standard in filtered_models:
            model_name = model.stem
            model_dir = model.parent
            output_dir = str(model_dir).replace(str(TEST_SUITE_DIR), "")
            if model_name not in output_dir:
                output_dir = Path.joinpath(Path(output_dir), model_name)
            _output_dir = str(RESULT_OUTPUT_DIR) + str(output_dir)
            with open(gold_standard, "r") as f2:
                data = json.load(f2)
                step_size = data["step_size"]
            
            f.write(f"mpirun -np 1 python3 sample_stan_model.py --model {model_name} --model-dir {model_dir} --output-dir {_output_dir} --step-size {step_size} --compile-job\n")

    # Create a Slurm file to compile models
    _path = Path.joinpath(EXPERIMENT_OUTPUT_DIR, "submit_compile.sh")
    with open(_path, "w") as f:
        f.write("#!/bin/bash -l\n")
        f.write(f"#SBATCH -D {PYSMC_DIR}/stan_test_suite\n")
        f.write(f"#SBATCH -J compile_models\n")
        f.write("#SBATCH --export=ALL\n")
        f.write(f"#SBATCH --array=1-{len(filtered_models)}\n")
        f.write("#SBATCH -n 1\n")
        f.write("#SBATCH -t 72:00:00\n")
        f.write(f"#SBATCH --mail-user={USER_EMAIL}\n")
        f.write("#SBATCH --mail-type=ALL\n")
        f.write("#SBATCH -p bighyp,nodes\n")
        f.write(f"#SBATCH -o {SLURM_OUTPUT_DIR}/slurm-%A_%a.out\n\n")
    
        f.write("module load compilers/gcc/9.3.0\n")
        f.write("module load mpi/openmpi/4.1.1/gcc-9.3.0\n")
        f.write("module load apps/anaconda3/5.2.0-python37\n\n")

        f.write(f"srun $(head -n $SLURM_ARRAY_TASK_ID {EXPERIMENT_OUTPUT_DIR}/compile_jobs.txt | tail -n 1)")

    # Create a job for each model
    _path = Path.joinpath(EXPERIMENT_OUTPUT_DIR, "experiment_jobs.txt")
    with open(_path, "w") as f:
        for model, gold_standard in filtered_models:
            model_name = model.stem
            model_dir = model.parent
            output_dir = str(model_dir).replace(str(TEST_SUITE_DIR), "")
            if model_name not in output_dir:
                output_dir = Path.joinpath(Path(output_dir), model_name)
            _output_dir = str(RESULT_OUTPUT_DIR) + str(output_dir)
            with open(gold_standard, "r") as f2:
                data = json.load(f2)
                step_size = data["step_size"]
            
            f.write(f"mpirun -np 32 python3 sample_stan_model.py --model {model_name} --model-dir {model_dir} --output-dir {_output_dir} --step-size {step_size}\n")

    # Create Slurm file to run all jobs
    _path = Path.joinpath(EXPERIMENT_OUTPUT_DIR, "submit_experiments.sh")
    with open(_path, "w") as f:
        f.write("#!/bin/bash -l\n")
        f.write(f"#SBATCH -D {PYSMC_DIR}/stan_test_suite\n")
        f.write(f"#SBATCH -J stan_test_suite\n")
        f.write("#SBATCH --export=ALL\n")
        f.write(f"#SBATCH --array=1-{len(filtered_models)}\n")
        f.write("#SBATCH -n 32\n")
        f.write("#SBATCH -t 72:00:00\n")
        f.write(f"#SBATCH --mail-user={USER_EMAIL}\n")
        f.write("#SBATCH --mail-type=ALL\n")
        f.write("#SBATCH -p bighyp,nodes\n")
        f.write(f"#SBATCH -o {SLURM_OUTPUT_DIR}/slurm-%A_%a.out\n")
        f.write(f"#SBATCH --exclusive\n\n")
    
        f.write("module load compilers/gcc/9.3.0\n")
        f.write("module load mpi/openmpi/4.1.1/gcc-9.3.0\n")
        f.write("module load apps/anaconda3/5.2.0-python37\n")
    
        f.write(textwrap.dedent("""
            export OMP_NUM_THREADS=1
            export OPENBLAS_NUM_THREADS=1
            export MKL_NUM_THREADS=1
            export VECLIB_MAXIMUM_THREADS=1
            export NUMEXPR_NUM_THREADS=1
        """))

        f.write("\n")

        f.write(f"srun $(head -n $SLURM_ARRAY_TASK_ID {EXPERIMENT_OUTPUT_DIR}/experiment_jobs.txt | tail -n 1)")


if __name__ == "__main__":
    main()
