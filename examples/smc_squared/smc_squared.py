import autograd.numpy as np
from mpi4py import MPI
from scipy.stats import multivariate_normal
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.proposal.random_walk import RandomWalkProposal

from filterpy.pf.basic import BasicParticleFilter
from filterpy.models import linear_gaussian_ssm as lgssm


class SMCSquared:
    def __init__(self, T, N, H, R, F, Q, initial_state=None):
        self.dim = 2
        self.T = T
        self.N = N
        self.H = H
        self.R = R
        self.F = F
        self.Q = Q

        self.transition_model = lgssm.TransitionModel(F, Q)
        self.measurement_model = lgssm.MeasurementModel(H, R)

        if initial_state:
            self.x, self.y = lgssm.simulate_data(T, self.transition_model, self.measurement_model, initial_state)
        else:
            self.x, self.y = lgssm.simulate_data(T, self.transition_model, self.measurement_model)

    def run_pf(self, x):
        """
        Run particle filter where x[0] is F and x[1] is R
        """

        F = np.array([[x[0]]])
        Q = self.Q
        H = np.array([[x[1]]])
        R = self.R

        # Check that the transition and measurement matrices are positive
        if np.any(F < 1) or np.any(H < 1):
            return -np.inf

        # Initialise the transition and measurement models
        transition_model = lgssm.TransitionModel(F, Q)
        measurement_model = lgssm.MeasurementModel(H, R)

        # Initialise the particle filter
        pf = BasicParticleFilter(self.N, transition_model, measurement_model)

        # Initialise the state and state covariance
        x_sim = np.zeros((self.T + 1, self.N, 1))
        y_sim = np.zeros((self.T + 1, self.N, 1))
        logw = np.zeros((self.T + 1, self.N))
        log_likelihood = np.zeros((self.T))

        # Set the initial state and state covariance
        x_sim[0, :, :] = np.vstack(np.random.normal(0, 1, self.N))
        for i in range(self.N):
            y_sim[0, i, :] = measurement_model.measure(x_sim[0, i, :])
        logw[0, :] = measurement_model.lpdf(x_sim[0], self.y[0]) - np.log(self.N)

        # Run the Particle filter
        for t in range(0, self.T):
            x_pred, y_pred = pf.predict(x_sim[t])
            x_sim[t+1], y_sim[t+1], logw[t+1], log_likelihood[t] = pf.update(x_pred, y_pred, logw[t], self.y[t])

        # Return average log likelihood
        return np.mean(log_likelihood)

    def logpdf(self, x, phi=1.0):
        """
        Run a particle filter to estimate the log probability of the state sequence x
        where x[0] is F and x[1] is R
        """

        _N = x.shape[0]
        _log_prob = np.zeros(_N)
        for i in range(_N):
            try:
                _log_prob[i] = self.run_pf(x[i])
            except:
                _log_prob[i] = -np.inf

        return _log_prob


def main():
    # Particle filter parameters
    T_PF = 100
    N_PF = 100

    # LGSSM parameters
    H = np.array([[1.0]])
    R = np.array([[1.0]])
    F = np.array([[1.0]])
    Q = np.array([[1.0]])

    # Instantiate SMC-Squared target distribution
    target = SMCSquared(T_PF, N_PF, H, R, F, Q, initial_state=0)

    # SMC Sampler parameters
    N = 100
    K = 15

    # SMC Sampler
    sample_proposal = multivariate_normal(mean=np.zeros(target.dim), cov=np.eye(target.dim))
    lkernel = GaussianApproxLKernel(N=N, target=target)
    recycling = ESSRecycling(K=K, target=target)

    forward_kernel = RandomWalkProposal(
        target=target,
        cov=0.1,
    )

    rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        target=target,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=lkernel,
        recycling=recycling,
    )

    rw_smcs.sample()
    print(rw_smcs.x)
    print(rw_smcs.mean_estimate)


if __name__ == "__main__":
    main()
