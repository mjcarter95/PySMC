import autograd.numpy as np

from pysmc.lkernel.base import LKernelBase
from pysmc.state import SMCState

class AsymptoticLKernel(LKernelBase):
    def calculate_rw(self, 
                     smc_state : SMCState
                     ) -> SMCState:
        pass
    
    def calculate_hmc(self, 
                     smc_state : SMCState
                     ) -> SMCState:
        pass
