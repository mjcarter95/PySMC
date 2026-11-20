"""Bayesian multinomial logistic regression on the iris data, compared with scikit-learn.

The model has a weight matrix W (features x classes) and class probabilities softmax(x W), with
a N(0, 5^2 I) prior on W. The RW and HMC SMC samplers each estimate the posterior mean of W, and
the script prints the test-set accuracy of each, and of scikit-learn's fit.

NUTS is left out: on this posterior it needs a small step size, and the current NUTS proposal
moves one particle at a time, so it takes several minutes. See logistic_regression_binary.py
for NUTS on a logistic regression.
"""

import os

import autograd.numpy as np
from autograd import elementwise_grad as egrad
from autograd.scipy.special import logsumexp
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from pysmc import SMCSampler

# PYSMC_EXAMPLE_QUICK=1 runs a tiny version of this example (smoke test: tests/test_examples.py).
QUICK = os.environ.get("PYSMC_EXAMPLE_QUICK") == "1"

PRIOR_SD = 5.0


class LogisticRegressionModel:
    def __init__(self, features, labels, num_classes):
        self.features = features
        self.one_hot = np.eye(num_classes)[labels]
        self.num_features = features.shape[1]
        self.num_classes = num_classes
        self.dim = self.num_features * self.num_classes

    def logits(self, x, features):
        """Logits for each parameter vector (rows of x) and each row of ``features``."""
        W = np.reshape(np.atleast_2d(x), (-1, self.num_features, self.num_classes))
        return np.einsum("df,nfc->ndc", features, W)

    def logpdf(self, x, phi=1.0):
        logits = self.logits(x, self.features)
        loglik = np.sum(self.one_hot * logits, axis=(1, 2)) - np.sum(
            logsumexp(logits, axis=2), axis=1
        )
        logprior = -0.5 * np.sum(np.atleast_2d(x) ** 2, axis=-1) / PRIOR_SD**2
        logpdf = logprior + phi * loglik
        return logpdf if np.ndim(x) > 1 else logpdf[0]

    def logpdfgrad(self, x, phi=1.0):
        return egrad(self.logpdf)(x, phi)

    def predict(self, x, features):
        return np.argmax(self.logits(x, features)[0], axis=1)


def main():
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.33, random_state=42
    )
    print(f"Training set: {X_train.shape}, test set: {X_test.shape}")
    model = LogisticRegressionModel(X_train, y_train, num_classes=3)

    num_samples = 32 if QUICK else 128
    num_iters = 3 if QUICK else 25
    proposals = {
        "RW": ("rw", {"cov": 0.05}),
        "HMC": ("hmc", {"step_size": 0.05, "num_steps": 5}),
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
        preds = model.predict(stats.recycled_mean_estimate[-1], X_test)
        print(f"Classification accuracy from SMC-{name}: {np.mean(preds == y_test):.4f}")

    clf = LogisticRegression(fit_intercept=True, C=1e15, max_iter=1000)
    clf.fit(X_train, y_train)
    print(f"Classification accuracy from scikit-learn: {clf.score(X_test, y_test):.4f}")


if __name__ == "__main__":
    main()
