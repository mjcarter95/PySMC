import autograd.numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform
from scipy.stats import multivariate_normal
from autograd.scipy import stats as AutoStats
from autograd import elementwise_grad as egrad

class Target():
    """
    Gaussian mixture model likelihood from [1] which studied mode jumping.
    A uniform prior has been added to facilitate tempering.

    The parameters used in [1] are:
    means = np.array([[0,0.1,0.1,-0.1,-0.1,-1,0,1,-1,1,-1,0,1],
    [0,0.1,-0.1,0.1,-0.1,-1,-1,-1,0,0,1,1,1]]).T
    sigmas = np.array([np.eye(2)*0.01**2*10]*13)
    pis = np.array([1/13]*13)

    [1]https://www.jstor.org/stable/4616652
    """
    def __init__(self, mus, sigmas, pis, lower=-3, upper=3):
        self.mus = mus # means
        self.sigmas = sigmas # covariance matrices   
        self.pis = pis # mixture coefficient
        self.d = mus[0].shape[0] # dimension
        self.lower = lower # uniform prior upper bound
        self.upper = upper # uniform prior lower bound

    def logprior(self, x):
        logprior = 0
        for i in range(len(x)):
            if x[i] > self.lower and x[i] < self.upper:
                logprior += np.log(1/(self.upper-self.lower))
            else:
                logprior += -np.inf
        return logprior

    def loglikelihood(self, x):
        pdf=0
        for i in range(len(self.mus)):
            pdf += self.pis[i]*AutoStats.multivariate_normal.pdf(x, mean=self.mus[i], cov=self.sigmas[i])
        return np.log(pdf)
    
    def logpdf(self, x, phi=1.0):
        return self.logprior(x) + phi * self.loglikelihood(x)
    
    def logpdfgrad(self, x, phi=1.0):
        # uniform prior not differentiable
        grad = egrad(self.logpdf)
        return grad(x, phi)
    