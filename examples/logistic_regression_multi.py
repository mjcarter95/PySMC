import json
from pathlib import Path

import autograd.numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from autograd import elementwise_grad as egrad
from scipy.stats import multivariate_normal

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.hmc import HMCProposal
from pysmc.proposal.nuts import NUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.proposal.utils import guess_initial_step_size
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler
from pysmc.tempering.adaptive_tempering import AdaptiveTempering
from pysmc.model.bridgestan import StanModel
from pysmc.momentum_distribution import MVNMomentumDistribution
from pysmc.proposal.adapt.mm.diagonalmm import DiagonalMMAdaption

from sklearn.linear_model import LogisticRegression


class LogisticRegressionModel:
    """
    Built on work by Andrew Millard and [1].

    [1] 
    """

    def __init__(self, n_features, n_classes, data={}):
        self.n_features = n_features
        self.n_classes = n_classes
        self.dim = n_features * n_classes
        self.data = data
    
    def simulate_data(self, N=2000):
        x1 = np.random.multivariate_normal([0, 0], [[1, .75],[.75, 1]], N)
        x2 = np.random.multivariate_normal([2, 6], [[1, .75],[.75, 1]], N)
        x3 = np.random.multivariate_normal([-2, 8], [[1, .75],[.75, 1]], N)

        simulated_separableish_features = np.vstack((x1, x2, x3)).astype(np.float32)
        simulated_labels = np.hstack((np.zeros(N),
                                     np.ones(N),
                                     np.ones(N)*2))

        simulated_labels = np.eye(3)[simulated_labels.astype(int)]

        self.data = {
            "features": simulated_separableish_features,
            "labels": simulated_labels
        }

    def logpdf(self, x, phi=1.0):
        """
        x: array of shape (N, dim)
        """
        if len(x.shape) == 1:
            X = self.data["features"]
            y = self.data["labels"]

            try:
                W = np.reshape(x, (self.n_features, self.n_classes))
                Z = -(X @ W)
                left_part = np.trace(X @ W @ y.T)
                right_part = np.sum(np.log( np.sum(np.exp(Z), axis=1) ) )
                return -(1 / len(X)) * (left_part + right_part)
            except:
                return -np.inf
        else:
            X = self.data["features"]
            y = self.data["labels"]
            N = x.shape[0]
            p_logpdf_x_new = np.zeros(N)
            for i in range(N):
                try:
                    W = np.reshape(x[i], (self.n_features, self.n_classes))
                    Z = -(X @ W)
                    left_part = np.trace(X @ W @ y.T)
                    right_part = np.sum(np.log(np.sum(np.exp(Z), axis=1)))
                    p_logpdf_x_new[i] = -(1 / len(X)) * (left_part + right_part)
                except:
                    p_logpdf_x_new[i] = -np.inf
            return np.array(p_logpdf_x_new)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)

        if len(x.shape) == 1:
            try:
                return grad(x)
            except:
                return np.ones_like(x) * -np.inf
        else:
            grad_x = np.zeros_like(x)
            for i in range(x.shape[0]):   
                try:
                    grad_x[i] = grad(x[i])
                except:
                    grad_x[i] = np.ones_like(x[i]) * -np.inf
            return grad_x


def main():
    model = LogisticRegressionModel(n_features=4, n_classes=3)
    # model.simulate_data()

    #  Load iris dataset
    from sklearn.datasets import load_iris
    data = load_iris()

    # One hot encode the target values
    from sklearn.preprocessing import OneHotEncoder
    enc = OneHotEncoder()
    enc.fit(data.target.reshape(-1, 1))
    data.target = enc.transform(data.target.reshape(-1, 1)).toarray()

    # # Scale the data
    # from sklearn.preprocessing import StandardScaler
    # scaler = StandardScaler()
    # scaler.fit(data.data)
    # data.data = scaler.transform(data.data)

    # Split the data into training and test sets
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.33, random_state=42)
    # X_train, X_test, y_train, y_test = train_test_split(model.data["features"], model.data["labels"], test_size=0.33)

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    data = {
        "features": X_train,
        "labels": y_train
    }
    
    model.data = data

    # plt.figure(figsize=(12,8))
    # plt.scatter(model.data["features"][:, 0], model.data["features"][:, 1], c = model.data["labels"], alpha = .4)
    # plt.savefig("multi_logistic_regression_data.png")

    # Fit with SKLearn
    clf = LogisticRegression(multi_class='multinomial', solver='lbfgs', fit_intercept=True, C = 1e15, max_iter=1000)
    clf.fit(model.data["features"], np.argmax(model.data["labels"], axis=1))

    # Predict the labels
    sklearn_preds = clf.predict(X_test)
    print('Classification accuracy from sklearn: {0}'.format((sklearn_preds == np.argmax(y_test, axis=1)).sum().astype(float) / len(sklearn_preds)))

    # # Plot the decision boundary
    # plt.figure(figsize=(12,8))
    # plt.scatter(X_test[:,0], X_test[:,1], c = clf.predict(X_test) == np.argmax(y_test, axis=1), alpha = .8, s = 50)
    # plt.savefig("multi_logistic_regression_boundary_sklearn.png")

    K = 25
    N = 50
    step_size = 1

    sample_proposal = multivariate_normal(mean=np.zeros(model.dim), cov=np.eye(model.dim))
    lkernel = ForwardLKernel(target=model)
    recycling = ESSRecycling(K=K, target=model)
    momentum_proposal = multivariate_normal(mean=np.zeros(model.dim), cov=np.eye(model.dim))
    integrator = LeapfrogIntegrator(target=model, step_size=step_size)
    # integrator.step_size = guess_initial_step_size(model, integrator, step_size=step_size, threshold=0.95, n_leapfrog_steps=5)

    forward_kernel = RandomWalkProposal(
        target=model,
        cov=0.1,
    )

    rw_smcs = RWSMCSampler(
        K=K,
        N=N,
        target=model,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=None,
        recycling=recycling,
        verbose=False,
    )

    rw_smcs.sample()

    # Predict the labels
    W = np.reshape(rw_smcs.mean_estimate[-1], (model.n_features, model.n_classes))
    Z = -(X_test @ W)
    exp_Z = np.exp(Z)
    softmax_Z = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
    rw_preds = np.argmax(softmax_Z, axis=1)
    print('Classification accuracy from SMC-RW: {0}'.format((rw_preds == np.argmax(y_test, axis=1)).sum().astype(float) / len(rw_preds)))

    # # Plot the decision boundary
    # plt.figure(figsize=(12,8))
    # plt.scatter(X_test[:,0], X_test[:,1], c = rw_preds == np.argmax(y_test, axis=1), alpha = .8, s = 50)
    # plt.savefig("multi_logistic_regression_boundary_rw.png")

    forward_kernel = HMCProposal(
        target=model,
        num_steps=5,
        momentum_proposal=momentum_proposal,
        integrator=integrator,
    )

    hmc_smcs = HMCSMCSampler(
        K=K,
        N=N,
        target=model,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=lkernel,
        recycling=recycling,
        verbose=False,
    )

    hmc_smcs.sample()

    # Predict the labels
    W = np.reshape(hmc_smcs.mean_estimate[-1], (model.n_features, model.n_classes))
    Z = -(X_test @ W)
    exp_Z = np.exp(Z)
    softmax_Z = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
    hmc_preds = np.argmax(softmax_Z, axis=1)
    print('Classification accuracy from SMC-HMC: {0}'.format((hmc_preds == np.argmax(y_test, axis=1)).sum().astype(float) / len(hmc_preds)))

    # # Plot the decision boundary
    # plt.figure(figsize=(12,8))
    # plt.scatter(X_test[:,0], X_test[:,1], c = hmc_preds == np.argmax(y_test, axis=1), alpha = .8, s = 50)
    # plt.savefig("multi_logistic_regression_boundary_hmc.png")

    forward_kernel = NUTSProposal(
        target=model,
        momentum_proposal=momentum_proposal,
        integrator=integrator,
    )

    nuts_smcs = HMCSMCSampler(
        K=K,
        N=N,
        target=model,
        forward_kernel=forward_kernel,
        sample_proposal=sample_proposal,
        lkernel=lkernel,
        recycling=recycling,
        verbose=False,
    )

    nuts_smcs.sample()

    # Predict the labels
    W = np.reshape(nuts_smcs.mean_estimate[-1], (model.n_features, model.n_classes))
    Z = -(X_test @ W)
    exp_Z = np.exp(Z)
    softmax_Z = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
    nuts_preds = np.argmax(softmax_Z, axis=1)
    print('Classification accuracy from SMC-NUTS: {0}'.format((nuts_preds == np.argmax(y_test, axis=1)).sum().astype(float) / len(nuts_preds)))

    # # Plot the decision boundary
    # plt.figure(figsize=(12,8))
    # plt.scatter(X_test[:,0], X_test[:,1], c = nuts_preds == np.argmax(y_test, axis=1), alpha = .8, s = 50)
    # plt.savefig("multi_logistic_regression_boundary_nuts.png")


if __name__ == "__main__":
    main()
