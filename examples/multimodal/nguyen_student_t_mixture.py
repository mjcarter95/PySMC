import autograd.numpy as np
import scipy.special as sp
from scipy import linalg

from scipy.stats import multivariate_normal
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats

class Nguyen():
    """
    Represents the Multivariate Student-t distribution from the Nguyen et al. paper
    on particle recycling, see [1].

    The log-prior is a multivariate normal distribution with mean [[0], [0]] and covariance
    20 * I.

    The log-likehood is a multivariate Student-t distribution with
    H = [[1, 1, 0, 0], [0, 0, 1, 1]]
    Sigma = 0.1 * I
    
    and we test for two different values of df = 0.2 and 7

    and we observe y = [8, -8, 8, -8]

    [1] https://arxiv.org/pdf/1504.05753.pdf
    
    """
    def __init__(self, dim, prior_mean, prior_cov, H, target_cov, target_df, y):
        self.prior_mean = prior_mean
        self.prior_cov = prior_cov
        self.H = H
        self.target_cov = target_cov
        self.target_df = target_df
        self.y = y
        self.n_y = len(y)
        self.dim = dim

    def logprior(self, x):
        return AutoStats.multivariate_normal.logpdf(x, mean=self.prior_mean, cov=self.prior_cov)

    def loglikelihood(self, x):
        print(x.shape)
        lpdf = np.zeros(x.shape[0])
        x=np.array([x])
        for i in range(x.shape[0]):
            for d in range(self.y.shape[0]):
                #print(d)
                lpdf += (
                    (sp.gammaln((self.target_df + self.n_y) / 2)
                    - sp.gammaln(self.target_df / 2)
                    - 0.5 * self.n_y * np.log(np.pi * self.target_df))
                    - 0.5 * np.log(self.target_cov[d, d])
                    - (self.target_df + self.n_y) / 2 * np.log(
                        1
                        +
                        (self.y[d] - np.dot(self.H[d, :], x[i, :]))** 2
                        / (self.target_cov[d, d]*self.target_df)
                    )
                )
        return lpdf[0]

    def logpdf(self, x, phi=1):
        return self.logprior(x) + phi * self.loglikelihood(x)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)
        return grad(x, phi)