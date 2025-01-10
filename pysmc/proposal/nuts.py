import autograd.numpy as np

from pysmc.proposal.utils import hmc_accept_reject

MAX_TREE_DEPTH = 10


"""
THIS CLASS IS A MERGE OF THE HMCPROPOSAL CLASS AND THE NUTS PROPSAL FROM
THE BIG HYPOTHESES PYTHON REPOSITORY. IT IS NOT YET FINISHED AND NEEDS TIDYING
UP AND TESTING.

CURRENTLY RUNS SEQUENTIALLY AND IS NOT VECTORISED.
"""

class NUTSProposal:
    """Hamiltonian Monte Carlo Proposal

    Propagate samples using a Hamiltonian Monte Carlo (HMC) proposal. HMC propagates
    samples using an approximate simulation of the Hamiltonian dynamics of a system.

    [1] https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    Attributes:
        dim: Dimensionality of the system.
        target: Target distribution of interest.
        step_size: Step size for the leapfrog integrator.
        num_steps: Number of leapfrog steps to take.
        momentum_proposal: Momentum proposal distribution.
        random_num_steps: Whether or not to use a random number of leapfrog steps.
    """

    def __init__(
        self,
        target,
        momentum_proposal,
        step_size: float = 1.0,
        rng = np.random.default_rng(),
    ):
        self.target = target
        self.momentum_proposal = momentum_proposal
        self.step_size = step_size
        self.rng = rng

    def propose(self, smc_state):
        positions = smc_state.positions.copy()
        momenta = self.momentum_proposal.rvs(smc_state.num_particles_local)
        if self.target.dim == 1:
            momenta = momenta[:, np.newaxis]
        smc_state.momenta = momenta.copy()
        grad_x = smc_state.log_pdf_grads.copy()

        for i in range(len(positions)):
            # TO DO: Tidy this up
            if isinstance(self.step_size, float):
                step_size = self.step_size
            else:
                step_size = self.step_size[i]

            positions[i], momenta[i], _ = self.generate_nuts_samples(
                positions[i], momenta[i], grad_x[i], step_size, phi=smc_state.phi
            )

        smc_state.update_samples(positions, momenta)

        return smc_state

    def generate_nuts_samples(self, x0, v0, grad_x, step_size, phi: float = 1.0):

        """
        Description
        -----------
        Checks if a U-turn is present in the furthest nodes in the NUTS
        tree
        """
        
        #joint lnp of x and momentum r
        logp = self.target.logpdf(x0, phi=phi)    
        self.H0 = self.calcH(logp, v0)         
        logu = float(self.H0 - self.rng.exponential(1))
        
        # initialize the tree 
        x = x0
        xminus = x0
        xplus = x0
        vminus = v0
        vplus = v0
        v = -v0
        gradminus = grad_x
        gradplus = grad_x
        t=0
        tplus=t
        tminus=t

        depth = 0  # initial depth of the tree
        n = 1  # Initially the only valid point is the initial point.
        stop = 0  # Main loop: will keep going until stop == 1.

        while (stop == 0):
            # Choose a direction. -1 = backwards, 1 = forwards.
            direction = int(2 * (self.rng.uniform(0,1) < 0.5) - 1)

            if (direction == -1):
                xminus, vminus, gradminus, _, _, _, xprime, vprime, logpprime, nprime, stopprime, tminus, _, tprime = self.build_tree(xminus, vminus, gradminus, logu, direction, depth, tminus, step_size, phi)
            else:
                _, _, _, xplus, vplus, gradplus, xprime, vprime, logpprime, nprime, stopprime, _, tplus, tprime    = self.build_tree(xplus, vplus, gradplus, logu, direction, depth, tplus, step_size, phi)

            # Use Metropolis-Hastings to decide whether or not to move to a
            # point from the half-tree we just generated.
            if (stopprime == 0 and self.rng.uniform() < min(1., float(nprime) / float(n))):
                x = xprime
                v = vprime
                t = tprime

            # Update number of valid points we've seen.
            n += nprime

            # Decide if it's time to stop.
            stop = stopprime or self.stop_criterion(xminus, xplus, vminus, vplus)           
            
            # Increment depth.
            depth += 1
            
            if(depth > MAX_TREE_DEPTH):
                # print("Max tree size in NUTS reached")
                break
        
        return x, v, t

    def build_tree(self, x, v, grad_x, logu, direction, depth, t, step_size, temperature=1.0):
        if (depth == 0):
            xprime, vprime, gradprime = self.NUTSLeapfrog(x, v, grad_x, direction, temperature)
            logpprime = self.target.logpdf(xprime, phi=temperature)
            # joint = logpprime - 0.5 * np.dot(vprime, vprime.T)
            joint = self.calcH(logpprime, vprime)
            nprime = int(logu < joint)
            stopprime = int((logu - 100.) >= joint)
            xminus = xprime
            xplus = xprime
            vminus = vprime
            vplus = vprime
            gradminus = gradprime
            gradplus = gradprime
            tprime = t + self.step_size
            tminus=tprime
            tplus=tprime
        else:
            # Recursion: Implicitly build the height j-1 left and right subtrees.                                                                               
            xminus, vminus, gradminus, xplus, vplus, gradplus, xprime, vprime, logpprime, nprime, stopprime, tminus, tplus, tprime  = self.build_tree(x, v, grad_x, logu, direction, depth - 1, t, step_size, temperature)
            
            # No need to keep going if the stopping criteria were met in the first subtree.
            if (stopprime == 0):
                if (direction == -1):
                    xminus, vminus, gradminus, _, _, _, xprime2, vprime2, logpprime2, nprime2, stopprime2, tminus, _,  tprime2    = self.build_tree(xminus, vminus, gradminus, logu, direction, depth - 1, tminus, step_size, temperature)
                else:
                    _, _, _, xplus, vplus, gradplus, xprime2, vprime2, logpprime2, nprime2, stopprime2, _, tplus, tprime2       = self.build_tree(xplus, vplus, gradplus, logu, direction, depth - 1, tplus, step_size, temperature)           
               
                if (self.rng.uniform() < (float(nprime2) / max(float(int(nprime) + int(nprime2)), 1.))):
                    xprime = xprime2
                    logpprime = logpprime2
                    vprime = vprime2
                    tprime=tprime2

                # Update the number of valid points.
                nprime = int(nprime) + int(nprime2)

                # Update the stopping criterion.
                stopprime = int(stopprime or stopprime2 or self.stop_criterion(xminus, xplus, vminus, vplus))

        return xminus, vminus, gradminus, xplus, vplus, gradplus, xprime, vprime, logpprime, nprime, stopprime, tminus, tplus, tprime

    def stop_criterion(self, xminus, xplus, rminus, rplus):
        """
        Description
        -----------
        Checks if a U-turn is present in the furthest nodes in the NUTS
        tree
        """
        dx = xplus - xminus
        return (np.dot(dx, rminus.T) < 0) or (np.dot(dx, rplus.T) < 0)

    def NUTSLeapfrog(self, x, v, grad_x, direction, step_size, temperature=1.0):
    
        """
        Description
        -----------
        Performs a single Leapfrog step returning the final position, velocity and gradient.
        """
        v = np.add(v, (direction*step_size/2)*grad_x)
        x = np.add(x, direction*step_size*v)
        grad_x = self.target.logpdfgrad(x, phi=temperature)
        v = np.add(v, (direction*step_size/2)*grad_x)
        
        return x, v, grad_x

    def logpdf(self, v):
        """
        Description:
            Calculate the log probability of the forward kernel.

        Args:
            v: Particle velocities.

        Returns:
            log_prob: Log probability of the forward kernel.
        """

        return self.momentum_proposal.logpdf(v)

    def calcH(self, logp, r0):
        H = logp - 0.5 * np.dot(r0, r0.T)
        return H

    def set_step_size(self, step_size):
        self.step_size = step_size


class NUTSProposalAcceptReject(NUTSProposal):
    def __init__(
        self,
        target,
        momentum_proposal,
        step_size: float,
        rng = np.random.default_rng(),
    ):
        super().__init__(target, momentum_proposal, step_size, rng)
    
    def propose(self, smc_state):
        smc_state = super().propose(smc_state)

        accepted = hmc_accept_reject(
            self.target.logpdf,
            smc_state.positions_old,
            smc_state.positions,
            smc_state.momenta_old,
            smc_state.momenta,
            phi=smc_state.phi,
            rng=self.rng,
        )

        smc_state.positions = np.where(accepted[:, np.newaxis], smc_state.positions, smc_state.positions_old)
        smc_state.momenta = np.where(accepted[:, np.newaxis], smc_state.momenta, smc_state.momenta_old)
        smc_state.log_pdfs = np.where(accepted, smc_state.log_pdfs, smc_state.log_pdfs_old)
        smc_state.log_pdf_grads = np.where(accepted[:, np.newaxis], smc_state.log_pdf_grads, smc_state.log_pdf_grads_old)

        return smc_state
