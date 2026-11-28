# PySMC

A modular Sequential Monte Carlo sampler in Python, using NumPy and SciPy.

## Install

```bash
pip install -e .                    # from the repository root
pip install -e ".[stan,mpi,plot]"   # optional: Stan models, MPI, plotting
```

## Quick start

```python
import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

from pysmc import SMCSampler


class Gaussian:
    def __init__(self, mean, cov):
        self.mean, self.cov, self.dim = mean, cov, len(mean)

    def logpdf(self, x, phi=1.0):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.mean, cov=self.cov)

    def logpdfgrad(self, x, phi=1.0):
        return egrad(self.logpdf)(x, phi)


target = Gaussian(np.array([-4.0, -2.0, 0.0, 2.0, 4.0]), np.eye(5))
sampler = SMCSampler(target, proposal="nuts", proposal_args={"step_size": 0.3}, seed=1)
state, stats = sampler.run(num_samples=256, num_iters=30)
print(stats.mean_estimate[-1])
```

## Contents

```{toctree}
:maxdepth: 2

guide/models
guide/sampling
guide/custom_samplers
guide/performance
guide/reproducibility
api
```

More complete scripts are in `examples/` in the repository.

## Building these docs

```bash
pip install --group docs     # or: pip install sphinx furo myst-parser
sphinx-build -W docs docs/_build/html
```

Open `docs/_build/html/index.html`. The API pages are generated from the docstrings on every build.
