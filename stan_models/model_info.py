from pathlib import Path

from pysmc.model.bridgestan import StanModel


def main():
    # Specify model - CHANGE THIS TO CHANGE STAN MODEL
    model_name = "sharedsics"

    # Load Stan model
    model_dir = Path.joinpath(Path.cwd().parent, "stan_models", model_name)
    model_path = Path.joinpath(model_dir, f"{model_name}.stan")
    if not model_path.exists():
        raise FileNotFoundError(f"Stan model {model_name} not found.")

    # Check for data
    model_data_path = Path.joinpath(model_dir, f"{model_name}.json")
    if not model_data_path.exists():
        model_data_path = None

    # Load Stan model
    target = StanModel(
        model_name=model_name, model_path=str(model_path), data_path=str(model_data_path)
    )

    print("Model dimensionality: ", target.stan_model.param_num(include_tp=False, include_gq=False))
    print(
        "Model dimensionality with TP: ",
        target.stan_model.param_num(include_tp=True, include_gq=False),
    )
    print(
        "Model dimensionality with TP and GQ: ",
        target.stan_model.param_num(include_tp=True, include_gq=True),
    )


if __name__ == "__main__":
    main()
