# Building models

A PySMC target is any object with:

| Attribute | Required | Purpose |
|---|---|---|
| `dim` | always | Number of (unconstrained) parameters. |
| `logpdf(x, phi=1.0)` | always | Log density at a batch of points: `x` has shape `(N, dim)`, returns shape `(N,)`. |
| `logpdfgrad(x, phi=1.0)` | HMC, NUTS, `AdaptiveSMCSampler` | Gradient of `logpdf`, shape `(N, dim)`. The random walk never calls it. |
| `logpdf_and_grad(x, phi=1.0)` | optional | Both at once, `(logpdf, grad)`. NUTS uses it at every leapfrog step if present. |
| `constrain(x)`, `constrained_dim` | optional | Map particles to the space the estimates are reported in (see [Constrained parameters](#constrained-parameters)). |

There is no base class to inherit from; {class}`~pysmc.target.TargetBase` documents the interface.

Points outside the support should get `logpdf = -inf`. Those particles get zero weight, and accept/reject moves reject them.

## Custom Python models

Write `logpdf` with `autograd.numpy` and autograd will give you the gradient:

```python
import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats


class Gaussian:
    def __init__(self, mean, cov):
        self.mean, self.cov = mean, cov
        self.dim = len(mean)

    def logpdf(self, x, phi=1.0):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.mean, cov=self.cov)

    def logpdfgrad(self, x, phi=1.0):
        return egrad(self.logpdf)(x, phi)


target = Gaussian(np.array([-4.0, -2.0, 0.0, 2.0, 4.0]), np.eye(5))
```

`elementwise_grad` is valid here because each row of `x` only affects its own output. Hand-written gradients (NumPy, JAX, …) work as well: PySMC only calls the method.

### Models for the tempered sampler

{class}`~pysmc.TemperedSMCSampler` moves from `phi = 0` to `phi = 1`. Write `logpdf` as

$$\log \pi_\phi(x) = \log p(x) + \phi \log p(y \mid x),$$

so the prior is at `phi = 0`. Adaptive tempering assumes this form, which is linear in `phi`, and warns if it doesn't hold. The fixed-target samplers always call with `phi = 1`, so they can ignore it.

```python
class LinearRegression:
    def __init__(self, X, y, noise_sd=1.0, prior_sd=10.0):
        self.X, self.y = X, y
        self.noise_sd, self.prior_sd = noise_sd, prior_sd
        self.dim = X.shape[1]

    def log_prior(self, x):
        return -0.5 * np.sum(x**2, axis=-1) / self.prior_sd**2

    def log_likelihood(self, x):
        resid = self.y - x @ self.X.T  # (N, num_data)
        return -0.5 * np.sum(resid**2, axis=-1) / self.noise_sd**2

    def logpdf(self, x, phi=1.0):
        return self.log_prior(x) + phi * self.log_likelihood(x)

    def logpdfgrad(self, x, phi=1.0):
        return egrad(self.logpdf)(x, phi)
```

Drop the normalising constants (as above) only if you don't need $\log Z$; keep them otherwise.

### Value and gradient together

When the log density and its gradient share most of the work, define `logpdf_and_grad` so NUTS gets both from one call:

```python
from autograd import value_and_grad


class FastRegression(LinearRegression):
    def logpdf_and_grad(self, x, phi=1.0):
        # Rows are independent, so the gradient of the sum is the per-row gradient.
        _, grad = value_and_grad(lambda z: np.sum(self.logpdf(z, phi)))(x)
        return self.logpdf(x, phi), grad
```

### Constrained parameters

The samplers move in $\mathbb{R}^{\text{dim}}$. For a parameter with a bounded support, such as a scale $\sigma > 0$, sample an unconstrained version (e.g. $u = \log \sigma$) and add the log-Jacobian to `logpdf`. To have the estimates reported for $\sigma$ rather than $u$, give the target:

- `constrain(x)`: maps `(N, dim)` unconstrained points to `(N, constrained_dim)`;
- `constrained_dim`: the width of that output.

`stats.mean_estimate` and `stats.variance_estimate` are then computed on `constrain(x)`. `state.positions` stays unconstrained. {class}`~pysmc.StanModel` does all of this for you.

## Stan models

{class}`~pysmc.StanModel` wraps a Stan program through [BridgeStan](https://github.com/roualdes/bridgestan). Install the `stan` extra (`pip install -e ".[stan]"`) and a CmdStan toolchain. The model compiles the first time it's loaded.

```python
from pysmc import StanModel

target = StanModel(
    model_name="regression",
    model_path="regression.stan",
    data_path="regression.json",  # optional for models without data
)
target.dim  # unconstrained parameters
target.param_names  # names of the constrained outputs, in order
```

:::{note}
If compilation fails with `Need to set TBB_CXX_TYPE`, the compiler isn't recognised (common with conda compilers). Set `TBB_CXX_TYPE=gcc` (or `clang`) in the environment.
:::

### Tempering a Stan model

To use a Stan model with {class}`~pysmc.TemperedSMCSampler`, declare `phi` as data and multiply the likelihood by it:

```stan
data {
  int<lower=1> N;
  vector[N] x;
  vector[N] y;
  real<lower=0, upper=1> phi;  // temperature, set by PySMC
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  // Prior: not tempered
  target += normal_lpdf(alpha | 0, 10);
  target += normal_lpdf(beta | 0, 10);
  target += exponential_lpdf(sigma | 1);
  // Likelihood: multiplied by phi
  target += phi * normal_lpdf(y | alpha + beta * x, sigma);
}
```

The JSON data file must contain a `phi` entry (any value, e.g. `1.0`). PySMC replaces it in memory at each temperature, and never writes the file. A model without `phi` in its data works with the fixed-target samplers, but raises an error if it's evaluated at `phi != 1`.

### What you get back

- The particles (`state.positions`) are on Stan's unconstrained scale.
- `stats.mean_estimate` and `stats.variance_estimate` are on the constrained scale, including transformed parameters and generated quantities, ordered as `target.param_names`.
- `target.constrain(state.positions)` gives the constrained draws.
- The log density uses `propto=True`, so constants dropped by `~` statements are missing from $\log Z$. Use `target += ..._lpdf(...)` if you need $\log Z$.
- {func}`pysmc.load_stan_ground_truth` reads a `.params` file of reference means and standard deviations, as provided in `stan_models/`.

Under MPI, pass the executor so only rank 0 compiles: `StanModel(..., executor=executor)`.

BridgeStan evaluates one point per call, so a batch of particles is a Python loop. Use MPI, not threads, to use several cores (see the {class}`~pysmc.StanModel` docstring).
