"""Bayesian binary logistic regression with RW and NUTS SMC samplers, compared with scikit-learn.

Two overlapping Gaussian clusters are labelled 0 and 1. The parameters are the bias and the two
feature coefficients, with a N(0, 10^2 I) prior. The script prints each method's classification
accuracy and saves a scatter plot per method, coloured by whether each point is classified
correctly. Built on work by Andrew Millard and https://beckernick.github.io/logistic-regression-from-scratch/.
"""

import os

import autograd.numpy as np
import matplotlib.pyplot as plt
from autograd import elementwise_grad as egrad
from sklearn.linear_model import LogisticRegression

from pysmc import SMCSampler

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"

PRIOR_SD = 10.0


class LogisticRegressionModel:
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels
        self.dim = features.shape[1] + 1  # bias, then one coefficient per feature

    def scores(self, x):
        """Linear predictor for each parameter vector (rows of x) and each data point."""
        x = np.atleast_2d(x)
        return x[:, :1] + x[:, 1:] @ self.features.T

    def logpdf(self, x, phi=1.0):
        scores = self.scores(x)
        loglik = np.sum(self.labels * scores - np.logaddexp(0.0, scores), axis=-1)
        logprior = -0.5 * np.sum(np.atleast_2d(x) ** 2, axis=-1) / PRIOR_SD**2
        logpdf = logprior + phi * loglik
        return logpdf if np.ndim(x) > 1 else logpdf[0]

    def logpdfgrad(self, x, phi=1.0):
        return egrad(self.logpdf)(x, phi)

    def predict(self, x):
        return (self.scores(x)[0] > 0).astype(float)


def simulate_data(num_per_class, rng):
    cov = [[1, 0.75], [0.75, 1]]
    features = np.vstack(
        (
            rng.multivariate_normal([0, 0], cov, num_per_class),
            rng.multivariate_normal([1, 4], cov, num_per_class),
        )
    )
    labels = np.hstack((np.zeros(num_per_class), np.ones(num_per_class)))
    return features, labels


def plot_correct(features, correct, filename):
    plt.figure(figsize=(12, 8))
    plt.scatter(features[:, 0], features[:, 1], c=correct, alpha=0.8, s=50)
    plt.savefig(filename)
    plt.close()


def main():
    rng = np.random.default_rng(0)
    features, labels = simulate_data(500, rng)
    model = LogisticRegressionModel(features, labels)

    plt.figure(figsize=(12, 8))
    plt.scatter(features[:, 0], features[:, 1], c=labels, alpha=0.4)
    plt.savefig("logistic_regression_data.png")
    plt.close()

    num_samples = 32 if QUICK else 256
    num_iters = 3 if QUICK else 30
    proposals = {
        "RW": ("rw", {"cov": 0.05}),
        "NUTS": ("nuts", {"step_size": 0.05}),
    }
    for name, (proposal, proposal_args) in proposals.items():
        sampler = SMCSampler(
            model,
            proposal=proposal,
            proposal_args=proposal_args,
            lkernel="gaussian_approximation",
            recycling_scheme="ess",
            seed=0,
        )
        _, stats = sampler.run(num_samples, num_iters)
        estimate = stats.recycled_mean_estimate[-1]
        preds = model.predict(estimate)

        print(f"SMC-{name} posterior mean (bias, coefficients): {estimate}")
        print(f"Classification accuracy from SMC-{name}: {np.mean(preds == labels):.4f}")
        plot_correct(features, preds == labels, f"logistic_regression_boundary_{name.lower()}.png")

    # Maximum likelihood fit with scikit-learn, for comparison (C large = no regularisation)
    clf = LogisticRegression(fit_intercept=True, C=1e15)
    clf.fit(features, labels)
    sklearn_preds = clf.predict(features)
    print(f"scikit-learn coefficients (bias, coefficients): {clf.intercept_}, {clf.coef_[0]}")
    print(f"Classification accuracy from scikit-learn: {clf.score(features, labels):.4f}")
    plot_correct(features, sklearn_preds == labels, "logistic_regression_boundary_sklearn.png")


if __name__ == "__main__":
    main()
