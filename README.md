# PySMC
### A modular SMC sampler in Python using Numpy and Scipy

<!-- tempate https://github.com/scottydocs/README-template.md/blob/master/README.md -->
![GitHub repo size](https://img.shields.io/github/repo-size/mjcarter95/PySMC)
![GitHub contributors](https://img.shields.io/github/contributors/mjcarter95/PySMC)
![GitHub stars](https://img.shields.io/github/stars/mjcarter95/PySMC?style=social)
![GitHub forks](https://img.shields.io/github/forks/mjcarter95/PySMC?style=social)

PySMC allows users to sample from probability distributions of interest using a Sequential Monte Carlo sampler.

## Installing PySMC

To install PySMC, follow these steps:

```
pip install "pysmc @ git+https://github.com/mjcarter95/PySMC.git"
```

To install PySMC in development mode, follow these steps:

```
git clone https://github.com/mjcarter95/PySMC

cd PySMC

python3 -m pip install -e .
```

Optional extras are available for Stan models, MPI, plotting and the example scripts:

```
pip install "pysmc[stan,mpi,plot] @ git+https://github.com/mjcarter95/PySMC.git"
```

Code is formatted and linted with [Ruff](https://docs.astral.sh/ruff/):

```
ruff format .
ruff check .
```

**NOTE**:
- The [BridgeStan](https://github.com/roualdes/bridgestan) Pythonic interface to Stan must be installed in order to sample from Stan models.
- MPI must be installed on your system to run in parallel. Distributed resampling with MPI is available through the [SMCComponents](https://github.com/UoL-SignalProcessingGroup/SMCComponents) module. If this module is not installed, resampling will occur centrally on rank zero.

## Using PySMC

A number of example problems are provided in the `examples` folder.

**Example: Sampling from a 5D Multivariate Gaussian Distribution using an SMC Sampler with a Random Walk Proposal**

```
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

Carter, M., Devlin, L., Green, P. & Maskell, S. (2023). PySMC (2.0.0). https://github.com/mjcarter95/PySMC

Or use the following BibTeX entry:

```
@misc{pysmc,
  title = {PySMC (2.0.0)},
  author = {Carter, Matthew and Devlin, Lee and Green, Peter and Maskell, Simon},
  year = {2023},
  month = May,
  howpublished = {GitHub},
  url = {https://github.com/mjcarter95/PySMC}
}
```

## Contributors

Thanks to the following people who have contributed to this project:

* Cameron Hargreaves
* Joshua Murphy
* Alessandro Varsi
* Yifan Zhou

## Acknowledgements

The University of Liverpool and IBM Research for co-funding the EPSRC CDT in Distributed Algorithms doctoral project titled Uncertain Heterogeneous Algorithmic Teamwork
