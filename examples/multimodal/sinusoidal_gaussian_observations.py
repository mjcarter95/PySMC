import autograd.numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform
from scipy.stats import multivariate_normal
from autograd.scipy import stats as AutoStats
from autograd import elementwise_grad as egrad

class Target():
    """
    Standard Gaussian prior with a Gaussian likelihood on x transformed by sin(2*pi*x).

    The observations are y = [0, 0] and the covariance matrix is 0.04 * I for the likelihood
    as in [1].

    [1] https://arxiv.org/abs/1507.08563
    """
    def __init__(self):
        pass

    def logprior(self, x):
        return AutoStats.multivariate_normal.logpdf(x, mean=np.zeros(len(x)), cov=np.eye(len(x)))
    
    def loglikelihood(self, x):
        x_0 = np.sin(2*np.pi*x[0])
        x_1 = np.sin(2*np.pi*x[1])
        trans_x = np.array([x_0, x_1])
        logpdf=AutoStats.multivariate_normal.logpdf(trans_x, mean=np.zeros(len(x)), cov=np.eye(len(x))*0.04)
        return logpdf
    
    def logpdf(self, x, phi=1.0):
        return self.logprior(x) + phi * self.loglikelihood(x)
    
    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x, phi)