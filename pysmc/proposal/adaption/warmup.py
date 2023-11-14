import autograd.numpy as np
from scipy.stats import multivariate_normal


class RWWarmup:
    pass

class HMCWarmup:
    def __init__(self, target):
        self.target = target

    def run(self):
        pass
