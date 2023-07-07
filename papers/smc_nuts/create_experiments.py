import json
import textwrap
from pathlib import Path

# TEST_SUITE_DIR = Path("/mnt/large_storage/big_hypotheses/stan_test_suite")
# PYSMC_DIR = Path("/mnt/large_storage/mjc/smcs/pysmc")
TEST_SUITE_DIR = Path("/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/Stan-Test-Suite")
PYSMC_DIR = Path("/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/smcs/pysmc")

## DO NOT EDIT THESE PATHS
BENCHMARK_MODEL_DIR = Path.joinpath(TEST_SUITE_DIR, "benchmark-models")
EXAMPLE_MODEL_DIR = Path(TEST_SUITE_DIR, "example-models")
GOLD_STANDARD_DIR = Path(TEST_SUITE_DIR, "gold_standards")
EXPERIMENT_OUTPUT_DIR = Path.joinpath(PYSMC_DIR, "papers", "smc_nuts")
RESULT_OUTPUT_DIR = Path.joinpath(PYSMC_DIR, "papers", "smc_nuts", "results")


def main():
    # Create experiment output directory
    EXPERIMENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    filter_models = ["arma", "student_t"]

    # Filter for models we want to run
    filtered_models = [model for model in filtered_models if any([filter_model in str(model[0]) for filter_model in filter_models])]

    # Create a job for each model
    _path = Path.joinpath(EXPERIMENT_OUTPUT_DIR, "experiments.txt")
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
            
            f.write(f"python3 sample_stan_model.py --model {model_name} --model-dir {model_dir} --output-dir {_output_dir} --step-size {step_size}\n")


if __name__ == "__main__":
    main()
