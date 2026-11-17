from pathlib import Path

import pytest

bs = pytest.importorskip("bridgestan")

stan_models_dir = Path(Path(__file__).parent.parent, "stan_models")
stan_files = sorted(stan_models_dir.glob("*/*.stan"))


@pytest.mark.parametrize("stan_file", stan_files, ids=lambda p: p.stem)
def test_stan_model_compiles(stan_file):
    lib = bs.compile_model(stan_file)

    data_file = stan_file.with_suffix(".json")
    model = bs.StanModel(lib, str(data_file) if data_file.exists() else None)

    assert model.param_unc_num() > 0
