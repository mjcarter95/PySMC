import autograd.numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform
from scipy.stats import multivariate_normal
from autograd.scipy import stats as AutoStats
from autograd import elementwise_grad as egrad

class Target():
    """
    Warped Gaussian mixture model likelihood from [1] which introduced Langevin Importance Mixture sampling.
    A uniform prior has been added to facilitate tempering.

    The paramters used in [1] are:

    a = np.array([1, 6, 4, 4, 1, 1])
    b = np.array([0.2, -0.03, 0.1, 0.1, 0.1, 0.1])
    s1 = np.array([0, 0, 7, -7, 7, -7])
    s2 = np.array([0, -5, 7, 7, 7.5, 7.5])
    w_T = np.array([1, 4, 2.5, 2.5, 0.5, 0.5])

    [1] https://arxiv.org/abs/1611.06874
    """
    def __init__(self, a, b, s1, s2, weights, lower=-30, upper=30):
        self.a = a
        self.b = b
        self.s1 = s1
        self.s2 = s2
        self.weights = weights

        self.lower = lower
        self.upper = upper

    def logprior(self, x):
        logprior = 0
        for i in range(len(x)):
            if x[i] > self.lower and x[i] < self.upper:
                logprior += np.log(1/(self.upper-self.lower))
            else:
                logprior += -np.inf
        return logprior    

    # For the autodiff to work we need to box the target into one function
    def loglikelihood(self, x):
        # Components of the Gaussian mixture
        pdf=0
        cov=np.eye(len(x))

        # for a, b, x_0, w, s1 in zip(self.x_)
        for i in range(len(self.weights)):
            cov[0][0] = self.a[i]**2
            x_0 = x[0]
            x_1 = x[1]
            x_0 = -self.s1[i] + x_0 
            x_1 = x_1 + self.b[i]*((x[0]-self.s1[i])**2-self.a[i]**2)-self.s2[i]
            trans_x = np.concatenate([np.array([x_0, x_1]), x[2:]])
            pdf += self.weights[i]*AutoStats.multivariate_normal.pdf(trans_x, mean=np.zeros(len(x)), cov=cov)

        return np.log(pdf)
    
    def logpdf(self, x, phi=1):
        return self.logprior(x) + phi * self.loglikelihood(x)

    def logpdfgrad(self, x, phi=1.0):
        #logpdf = self.logpdf(phi=1.0)
        grad = egrad(self.logpdf)
        return grad(x, phi)
