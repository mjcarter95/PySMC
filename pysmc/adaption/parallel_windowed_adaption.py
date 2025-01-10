import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor


class StepSizeAdaption:
    def __init__(self, target, forward_kernel, lkernel, executor=SequentialExecutor()):
        self.target = target
        self.forward_kernel = forward_kernel
        self.lkernel = lkernel
        self.executor = executor

    def find_reasonable_epsilon(self, smc_state):
        step_size = np.ones(smc_state.num_particles_local)

        for i in range(smc_state.num_particles_local):
            epsilon = 1

            delta_H = self.CheckEpsilon(smc_state.positions[i], smc_state.log_pdf_grads[i], epsilon)

            direction = np.where(delta_H > np.log(0.5), 1, -1)

            while(True):
                
                delta_H = self.CheckEpsilon(smc_state.positions[i], smc_state.log_pdf_grads[i], epsilon)
    
                if(np.isnan(delta_H)):
                    direction = -1
                    delta_H = -np.inf

                if np.all(direction == 1) and not np.any(delta_H > np.log(0.5)):
                    break
                elif np.all(direction == -1) and not np.any(delta_H < np.log(0.5)):
                    break
                else:
                    epsilon = np.where(direction == 1, 2.0 * epsilon, 0.5 * epsilon)
                
            step_size[i] = epsilon

        return step_size

    def CheckEpsilon(self, x, grad_x, epsilon):
        # samples a new momentum
        r = self.forward_kernel.momentum_proposal.rvs(1)

        #Take a leapfrog step with momentum r
        x_prime, r_prime, _ = self.forward_kernel.NUTSLeapfrog(x, r, grad_x, 1.0, epsilon)

        # Calculate the (log) Hamiltonians at the end and start of the proposal
        H0 = self.target.logpdf(x, phi=1.0) - (0.5 * np.dot(r, r))
        H1 = self.target.logpdf(x_prime, phi=1.0) - (0.5 * np.dot(r_prime, r_prime))

        # Calculate the difference in the Hamiltonian
        delta_H = H1 - H0

        return delta_H


class MassMatrixAdaption:
    def __init__(self):
        pass


class ParallelWindowedAdaption:
    def __init__(self, target, forward_kernel, lkernel, executor=SequentialExecutor()):
        self.target = target
        self.forward_kernel = forward_kernel
        self.lkernel = lkernel
        self.executor = executor

        # Initialize the step size adaption and mass matrix adaption objects
        self.step_size_adaption = StepSizeAdaption(target, forward_kernel, lkernel, executor)

    def adapt(self, smc_state):
        # Find reasonable initial step size
        initial_step_size = self.step_size_adaption.find_reasonable_epsilon(smc_state)


        import sys; sys.exit()
        return smc_state, self.forward_kernel, self.lkernel
