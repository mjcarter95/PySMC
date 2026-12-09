# PySMC
### A modular SMC sampler in Python using Numpy and Scipy

<!-- tempate https://github.com/scottydocs/README-template.md/blob/master/README.md -->
![GitHub repo size](https://img.shields.io/github/repo-size/mjcarter95/PySMC)
![GitHub contributors](https://img.shields.io/github/contributors/mjcarter95/PySMC)
![GitHub stars](https://img.shields.io/github/stars/mjcarter95/PySMC?style=social)
![GitHub forks](https://img.shields.io/github/forks/mjcarter95/PySMC?style=social)

PySMC allows users to sample from probability distributions of interest using a Sequential Monte Carlo sampler.

## Installing PySMC

To install the latest release (v1.0.0):

```
pip install "pysmc @ git+https://github.com/mjcarter95/PySMC.git@v1.0.0"
```

To install the development version from `main`, leave out `@v1.0.0`. The changes in each release are listed in [CHANGELOG.md](CHANGELOG.md).

PySMC is not on PyPI: `pip install pysmc` installs an unrelated package.

To install PySMC in development mode, follow these steps:

```
git clone https://github.com/mjcarter95/PySMC

cd PySMC

python3 -m pip install -e .
```

With [uv](https://docs.astral.sh/uv/), which CI uses, run `uv pip install -e . --group test` instead to install the test dependencies too.

Optional extras are available for Stan models, MPI, plotting and the example scripts:

```
pip install "pysmc[stan,mpi,plot] @ git+https://github.com/mjcarter95/PySMC.git"
```

Code is formatted and linted with [Ruff](https://docs.astral.sh/ruff/):

```
ruff format .
ruff check .
```

The tests run with pytest. Two opt-in groups are left out of the default run:

```
python -m pytest                # unit and correctness tests
python -m pytest -m examples    # smoke-run every script in examples/ at a tiny size
python -m pytest -m mpi         # run the samplers on 2 and 4 MPI ranks (needs mpi4py and mpiexec)
```

Examples whose optional dependencies aren't installed are skipped. To run one example at smoke-test size by hand, set `PYSMC_EXAMPLE_QUICK=1`.

**NOTE**:
- The [BridgeStan](https://github.com/roualdes/bridgestan) Pythonic interface to Stan must be installed in order to sample from Stan models.
- MPI must be installed on your system to run in parallel. Distributed resampling with MPI is available through the [SMCComponents](https://github.com/UoL-SignalProcessingGroup/SMCComponents) module. If this module is not installed, resampling will occur centrally on rank zero.

## Documentation

The `docs/` folder has guides on building models (custom Python and Stan), sampling with each interface and building a custom sampler from components, plus an API reference generated from the docstrings. To build them, run this from the repository root:

```
pip install --group docs
sphinx-build -W docs docs/_build/html
```

Then open `docs/_build/html/index.html` in a browser. `pip install --group` needs pip 25.1 or later; with an older pip, run `pip install sphinx furo myst-parser` instead.

## Using PySMC

A number of example problems are provided in the `examples` folder.

**Example: Sampling from a 5D Multivariate Gaussian Distribution using an SMC Sampler with a Random Walk Proposal**

```
import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

# PySMC imports
from pysmc import SMCSampler

# Define target distribution
class Target():
    def __init__(self, dim, mean, cov):
        self.mean = mean
        self.cov = cov
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.mean, cov=self.cov)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x)

dim = 5
mean = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
cov = np.eye(dim)
target = Target(dim, mean, cov)

# Method to run the sampler and return estimates
def sample_and_estimate(target, sampler, num_samples, num_iters):
    smc_state, smc_statistics = sampler.run(num_samples, num_iters, verbose=True)
    print(f"Time taken: {smc_statistics.run_time:.5f}s")
    print(f"Mean: {smc_statistics.mean_estimate[-1]}")
    print(f"Variance: {np.sqrt(smc_statistics.variance_estimate[-1])}")

# Instantiate and run the SMC Sampler using a RW proposal
sampler = SMCSampler(
    target=target,
    proposal="rw",
    proposal_args={"cov": 1.0}
)
sample_and_estimate(target, sampler, num_samples=256, num_iters=50)
```

**Running a sampler**

All four samplers (`MCMCSampler`, `SMCSampler`, `AdaptiveSMCSampler` and `TemperedSMCSampler`) share one interface. `run` returns the final state and the statistics of the run:

```
state, stats = sampler.run(num_samples=256, num_iters=50)

stats.mean_estimate[-1]           # estimates at the last iteration
stats.log_normalising_constant    # log Z estimate at each iteration

# Keep a copy of the state after every iteration
state, stats = sampler.run(num_samples=256, num_iters=50, record_states=True)
stats.states                      # list of 50 states; None without record_states
```

The sampler's components are available as attributes: `sampler.forward_kernel`, `sampler.lkernel`, `sampler.recycling`, `sampler.initialiser`, `sampler.tempering` (tempered sampler only) and `sampler.engine`, the low-level sampler that runs the iterations.

**Choosing the initial distribution**

By default the initial particles are drawn from N(0, I) and importance-weighted to the target (U(0, 1) for the starting points of `MCMCSampler`). Pass any object with `rvs(size, random_state)` and `logpdf(x)`, such as a frozen SciPy distribution, to change it. For a tempered sampler whose prior is much wider than N(0, I), start from the prior:

```
from scipy.stats import multivariate_normal

sampler = TemperedSMCSampler(
    target=target,
    proposal="hmc",
    tempering_scheme="adaptive",
    initial_distribution=multivariate_normal(mean=np.zeros(dim), cov=100 * np.eye(dim)),
)
```

Every sampler takes `resampling_threshold` (default 0.5; 0 for `MCMCSampler`): it resamples when the ESS falls below that fraction of the number of particles. 0 never resamples and 1 resamples at every iteration.

**Sampling in parallel using MPI4Py**

```
# PySMC imports
from pysmc import SMCSampler
from pysmc.executor.mpi import MPIExecutor

...

# Instantiate and run the SMC Sampler using a RW proposal
sampler = SMCSampler(
    target=target,
    proposal="rw",
    proposal_args={"cov": 1.0},
    executor=MPIExecutor()
)

...
```

Under MPI, `num_samples` must be a power of two that divides evenly across the ranks; `run` raises a `ValueError` otherwise.

**Sampling from a Stan model using BridgeStan**

```
from pysmc import StanModel

...

# Specify model
model_name = "normal_5d"

# Define paths to Stan model and data
model_path = Path.joinpath(model_dir, f"{model_name}.stan")
model_data_path = Path.joinpath(model_dir, f"{model_name}.json")

# Load Stan model
target = StanModel(model_name=args.model, model_path=str(model_path), data_path=str(model_data_path))

...

```

**Reproducible outputs**

A seed can be specified when calling the top-level API

```
...

sampler = SMCSampler(
    target=target,
    proposal="rw",
    proposal_args={"cov": 1.0},
    executor=MPIExecutor(),
    seed=42
)

...
```

**Note:** Outputs are reproducible for a fixed number of ranks, varying the number of parallel ranks will produce different outputs.

## Contributing to PySMC

To contribute to PySMC, follow these steps:

1. Fork this repository.
2. Create a branch: `git checkout -b <branch_name>`.
3. Make your changes and commit them using [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `git commit -m '<commit_message>'`
4. Push to the original branch: `git push origin <project_name>/<location>`
5. Create the pull request.

Alternatively, see the GitHub documentation on [creating a pull request](https://help.github.com/en/github/collaborating-with-issues-and-pull-requests/creating-a-pull-request).


## Contact

If you want to contact me you can reach me at <matthew (dot) carter (at) liverpool (dot) ac (dot) uk>.

## Citation

We appreciate citations as they let us discover what people have been doing with the software. 

To cite PySMC in publications use:

Carter, M., Devlin, L., Green, P. & Maskell, S. (2026). PySMC (v1.0.0). https://github.com/mjcarter95/PySMC

Or use the following BibTeX entry:

GitHub's "Cite this repository" button gives the same reference, from `CITATION.cff`.

```
@misc{pysmc,
  title = {PySMC (v1.0.0)},
  author = {Carter, Matthew and Devlin, Lee and Green, Peter and Maskell, Simon},
  year = {2026},
  month = dec,
  version = {1.0.0},
  howpublished = {GitHub},
  url = {https://github.com/mjcarter95/PySMC}
}
```

## Contributors

Thanks to the following people who have contributed to this project:

* Cameron Hargreaves
* Joshua Murphy
* Sean Parry
* Alessandro Varsi
* Yifan Zhou

## Acknowledgements

The University of Liverpool and IBM Research for co-funding the EPSRC CDT in Distributed Algorithms doctoral project titled Uncertain Heterogeneous Algorithmic Teamwork
