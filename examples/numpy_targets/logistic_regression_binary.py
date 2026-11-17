import autograd.numpy as np
import matplotlib.pyplot as plt
from autograd import elementwise_grad as egrad
from scipy.stats import multivariate_normal
from sklearn.linear_model import LogisticRegression

from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.recycling.ess import ESSRecycling
from pysmc.smc_sampler_hmc import HMCSMCSampler
from pysmc.smc_sampler_rw import RWSMCSampler


class LogisticRegressionModel:
    """
    Built on work by Andrew Millard and [1].

    [1] https://beckernick.github.io/logistic-regression-from-scratch/
    """

    def __init__(self, dim, data=None):
        if data is None:
            data = {}
        self.dim = dim + 1
        self.data = data

    def simulate_data(self, N=5000):
        """
        Example from [1], coefficients from SKLearn are

        [-13.99400797] [[-5.02712572  8.23286799]]

        In SMC, we have
        x[0] represnts the bias
        x[1:] represents the coefficients for the features
        """

        x1 = np.random.multivariate_normal([0, 0], [[1, 0.75], [0.75, 1]], N)
        x2 = np.random.multivariate_normal([1, 4], [[1, 0.75], [0.75, 1]], N)

        simulated_separableish_features = np.vstack((x1, x2)).astype(np.float32)
        simulated_labels = np.hstack((np.zeros(N), np.ones(N)))

        self.data = {"features": simulated_separableish_features, "labels": simulated_labels}

    def logpdf(self, x, phi=1.0):
        """
        x: array of shape (N, dim)
        """
        if len(x.shape) == 1:
            scores = x[0] + np.dot(self.data["features"], x[1:])
            return np.sum(self.data["labels"] * scores - np.log(1 + np.exp(scores))) - np.log(
                self.data["features"].shape[0]
            )
        else:
            N = x.shape[0]
            p_logpdf_x_new = np.zeros(N)
            for i in range(N):
                scores = x[i, 0] + np.dot(self.data["features"], x[i, 1:])
                p_logpdf_x_new[i] = np.sum(
                    self.data["labels"] * scores - np.log(1 + np.exp(scores))
                ) - np.log(self.data["features"].shape[0])
            return np.array(p_logpdf_x_new)

    def logpdfgrad(self, x, phi=1.0):
        grad = egrad(self.logpdf)

        if len(x.shape) == 1:
            return grad(x)
        else:
            grad_x = np.zeros_like(x)
            for i in range(x.shape[0]):
                grad_x[i] = grad(x[i])
            return grad_x


def main():
    dim = 2
    model = LogisticRegressionModel(dim)
    model.simulate_data()

    plt.figure(figsize=(12, 8))
    plt.scatter(
        model.data["features"][:, 0],
        model.data["features"][:, 1],
        c=model.data["labels"],
        alpha=0.4,
    )
    plt.savefig("logistic_regression_data.png")

    K = 50
    N = 200
    step_size = 0.01

    sample_proposal = multivariate_normal(mean=np.zeros(model.dim), cov=np.eye(model.dim))
    lkernel = ForwardLKernel(target=model)
    recycling = ESSRecycling(K=K, target=model)
    momentum_proposal = multivariate_normal(mean=np.zeros(model.dim), cov=np.eye(model.dim))
    integrator = LeapfrogIntegrator(target=model, step_size=step_size)

    forward_kernel = RandomWalkProposal(
        target=model,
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
    scores = rw_smcs.mean_estimate[-1, 0] + np.dot(
        model.data["features"], rw_smcs.mean_estimate[-1, 1:]
    )
    rw_preds = np.round(1 / (1 + np.exp(-scores)))
    print(
        "Classification accuracy from SMC-RW: {}".format(
            (rw_preds == model.data["labels"]).sum().astype(float) / len(rw_preds)
        )
    )

    # Plot the decision boundary
    plt.figure(figsize=(12, 8))
    plt.scatter(
        model.data["features"][:, 0],
        model.data["features"][:, 1],
        c=rw_preds == model.data["labels"],
        alpha=0.8,
        s=50,
    )
    plt.savefig("logistic_regression_boundary_rw.png")

    forward_kernel = UnadjustedNUTSProposal(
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
    scores = nuts_smcs.mean_estimate[-1, 0] + np.dot(
        model.data["features"], nuts_smcs.mean_estimate[-1, 1:]
    )
    nuts_preds = np.round(1 / (1 + np.exp(-scores)))
    print(
        "Classification accuracy from SMC-NUTS: {}".format(
            (nuts_preds == model.data["labels"]).sum().astype(float) / len(nuts_preds)
        )
    )

    # Plot the decision boundary
    plt.figure(figsize=(12, 8))
    plt.scatter(
        model.data["features"][:, 0],
        model.data["features"][:, 1],
        c=nuts_preds == model.data["labels"],
        alpha=0.8,
        s=50,
    )
    plt.savefig("logistic_regression_boundary_nuts.png")

    # Fit with SKLearn
    clf = LogisticRegression(fit_intercept=True, C=1e15)
    clf.fit(model.data["features"], model.data["labels"])

    # Predict the labels
    sklearn_preds = clf.predict(model.data["features"])
    print(
        "Classification accuracy from sk-learn: {}".format(
            clf.score(model.data["features"], model.data["labels"])
        )
    )

    # Plot the decision boundary
    plt.figure(figsize=(12, 8))
    plt.scatter(
        model.data["features"][:, 0],
        model.data["features"][:, 1],
        c=sklearn_preds == model.data["labels"],
        alpha=0.8,
        s=50,
    )
    plt.savefig("logistic_regression_boundary_sklearn.png")


if __name__ == "__main__":
    main()
