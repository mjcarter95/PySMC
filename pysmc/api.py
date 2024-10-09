import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor


class BaseAPI:
    def __init__(self, initialiser, sampler, executor=SequentialExecutor()):
        self.initialiser = initialiser
        self.sampler = sampler
        self.executor = executor

    def run(self, num_samples, num_iters, verbose=False):
        pass
