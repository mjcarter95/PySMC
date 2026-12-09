import warnings
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pysmc")
except PackageNotFoundError:  # running from a checkout that isn't installed
    __version__ = "unknown"

from .api import AdaptiveSMCSampler, MCMCSampler, SamplerBase, SMCSampler, TemperedSMCSampler

try:
    from pysmc.model.bridgestan import StanModel  # noqa: F401
    from pysmc.model.bridgestan import load_ground_truth as load_stan_ground_truth  # noqa: F401

    has_bridgestan = True
except ImportError:
    warnings.warn(
        "BridgeStan is not installed. You will not be able to sample from Stan models.",
        stacklevel=2,
    )
    has_bridgestan = False

__all__ = [
    "__version__",
    "SamplerBase",
    "MCMCSampler",
    "SMCSampler",
    "AdaptiveSMCSampler",
    "TemperedSMCSampler",
]

if has_bridgestan:
    __all__.extend(
        [
            "StanModel",
            "load_stan_ground_truth",
        ]
    )
