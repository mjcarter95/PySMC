import warnings

from .api import MCMCSampler, SMCSampler, AdaptiveSMCSampler, TemperedSMCSampler

try:
    from pysmc.model.bridgestan import StanModel, load_ground_truth as load_stan_ground_truth
    has_bridgestan = True
except ImportError:
    warnings.warn("BridgeStan is not installed. You will not be able to sample from Stan models.")
    has_bridgestan = False

__all__ = [
    "MCMCSampler",
    "SMCSampler",
    "AdaptiveSMCSampler",
    "TemperedSMCSampler",
]

if has_bridgestan:
    __all__.extend([
        "StanModel",
        "load_stan_ground_truth",
    ])
