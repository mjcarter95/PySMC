# PySMC
### A modular SMC sampler in Python using Numpy and Scipy

<!-- tempate https://github.com/scottydocs/README-template.md/blob/master/README.md -->
![GitHub repo size](https://img.shields.io/github/repo-size/mjcarter95/PySMC)
![GitHub contributors](https://img.shields.io/github/contributors/mjcarter95/PySMC)
![GitHub stars](https://img.shields.io/github/stars/mjcarter95/PySMC?style=social)
![GitHub forks](https://img.shields.io/github/forks/mjcarter95/PySMC?style=social)
![Twitter Follow](https://img.shields.io/twitter/follow/mjcarter955?style=social)

PySMC allows users to sample from probability distributions of interest using a Sequential Monte Carlo sampler.

## Installing PySMC

To install PySMC, follow these steps:

```
pip install pip@git+https://github.com/mjcarter95/PySMC.git
```

To install PySMC in development mode, follow these steps:

```
git clone https://github.com/mjcarter95/PySMC

cd PySMC

python3 -m pip install -e .
```

**NOTE**:
- A Pythonic interface to Stan, such as [BridgeStan](https://github.com/roualdes/bridgestan) or [PyBindStan](https://github.com/mjcarter95/PyBindStan), must be installed in order to sample from Stan models. We recommend using BridgeStan.
- MPI must be installed on your system to run in parallel. When running in parallel, the number of processes and samples used must be a power of two.
- Distributed resampling with MPI is available through the [SMCComponents](https://github.com/UoL-SignalProcessingGroup/SMCComponents) module, request access from Alessandro Varsi or Matthew Carter. If this module is not installed, resampling will occur centrally on rank zero.

## Using PySMC

A number of example problems are provided in the `examples` folder.

**Example: A random walk SMC sampler can be applied to a user-defined target density as follows**

```
target = Target()

sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
lkernel = ForwardLKernel(target=target)
recycling = ESSRecycling(K=K, target=target)
momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
integrator = LeapfrogIntegrator(target=target, step_size=step_size)
forward_kernel = RandomWalkProposal(target=target)

rw_smcs = RWSMCSampler(
    K=K,
    N=N,
    target=target,
    forward_kernel=forward_kernel,
    sample_proposal=sample_proposal,
    lkernel=None,
    recycling=recycling,
    verbose=False,
    seed=0,
)

rw_smcs.sample()
```

**Sampling in parallel using MPI4Py**

```
comm = MPI.COMM_WORLD

# instantiate required SMC components

rw_smcs = RWSMCSampler(
    # add SMC arguments
    comm=comm,
)

rw_smcs.sample()
```

**Sampling from a Stan model using PyBindStan**

```
from pysmc.model.bridgestan import StanModel


# Specify model - CHANGE THIS TO CHANGE STAN MODEL
model_name = "normal_5d"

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
target = StanModel(model_name=args.model, model_path=str(model_path), data_path=str(model_data_path), comm=comm)

```

**Reproducible outputs wth Numpys `base_rng`**

```
SEED = 42
rng = np.random.default_rng(SEED)

sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng)
momentum_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim), seed=rng)

forward_kernel = RandomWalkProposal(
    target=target,
    cov=rw_cov,
    rng=rng,
)

rw_smcs = RWSMCSampler(
    K=K,
    N=N,
    target=target,
    forward_kernel=forward_kernel,
    sample_proposal=sample_proposal,
    lkernel= None if isinstance(lkernel, ForwardLKernel) else lkernel,
    recycling=recycling,
    verbose=VERBOSE,
    rng=rng,
)

rw_smcs.sample()
```

## Contributing to PySMC

To contribute to PySMC, follow these steps:

1. Fork this repository.
2. Create a branch: `git checkout -b <branch_name>`.
3. Make your changes and commit them: `git commit -m '<commit_message>'`
4. Push to the original branch: `git push origin <project_name>/<location>`
5. Create the pull request.

Alternatively see the GitHub documentation on [creating a pull request](https://help.github.com/en/github/collaborating-with-issues-and-pull-requests/creating-a-pull-request).

## Contact

If you want to contact me you can reach me at <m (dot) j (dot) carter (at) liverpool (dot) ac (dot) uk>.

## Citation

We appreciate citations as they let us discover what people have been doing with the software. 

To cite PySMC in publications use:

Carter, M., Devlin, Lee.,  Green, P., Varsi, A. & Maskell, S. (2023). PySMC (1.0.0). https://github.com/mjcarter95/PySMC

Or use the following BibTeX entry:

```
@misc{pysmc,
  title = {PySMC (1.0.0)},
  author = {Carter, Matthew and Devlin, Lee and Green, Peter and Varsi, Alessandro and Maskell, Simon},
  year = {2023},
  month = May,
  howpublished = {GitHub},
  url = {https://github.com/mjcarter95/PySMC}
}
```

## Acknowledgements

The University of Liverpool and IBM Research for co-funding the EPSRC CDT in Distributed Algorithms doctoral project titled Uncertain Heterogeneous Algorithmic Teamwork
