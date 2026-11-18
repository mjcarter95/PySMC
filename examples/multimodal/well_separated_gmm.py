"""Sample a well-separated five-mode Gaussian mixture with tempered RW and HMC SMC samplers.

The target has a wide N(0, 100 I) prior and five equally weighted unit-variance modes, at the
origin and at (+-8, +-8). Tempering raises each mode's density to the power phi, so at small phi
the modes are wide and overlap, and the particles can spread between them before they separate.
Adaptive tempering raises phi from 0 to 1. The script prints each sampler's estimate of each
mode's posterior share next to the exact share (the prior favours the centre mode a little), and
saves a GIF of the particles over the target at each iteration, plus the ESS and the
temperature schedule. Once the modes separate, no particle can cross between them, so the
estimated shares vary from run to run.
"""

import autograd.numpy as np
import imageio
import matplotlib.pyplot as plt
from autograd import elementwise_grad as egrad
from autograd.scipy import stats as AutoStats
from autograd.scipy.special import logsumexp
from scipy.stats import multivariate_normal

from pysmc import TemperedSMCSampler
from pysmc.importance_sampling import normalise_weights
from pysmc.initialise.base import InitialiserBase
from pysmc.state import SMCState


class Target:
    def __init__(self, prior_cov):
        self.dim = 2
        self.prior_cov = prior_cov
        self.means = np.array([[0, 0], [8, 8], [-8, 8], [8, -8], [-8, -8]], dtype=float)
        self.covs = np.array([np.eye(2)] * len(self.means))
        self.log_weights = np.log(np.full(len(self.means), 1 / len(self.means)))

    def logprior(self, x):
        return AutoStats.multivariate_normal.logpdf(x, mean=np.zeros(self.dim), cov=self.prior_cov)

    def logpdf(self, x, phi=1.0):
        components = [
            log_w + phi * AutoStats.multivariate_normal.logpdf(x, mean=mean, cov=cov)
            for log_w, mean, cov in zip(self.log_weights, self.means, self.covs, strict=True)
        ]
        return self.logprior(x) + logsumexp(np.array(components), axis=0)

    def logpdfgrad(self, x, phi=1.0):
        return egrad(self.logpdf)(x, phi)


class PriorInitialiser(InitialiserBase):
    """Draw the initial particles from the target's prior, the tempering path's starting point.

    The default tempered initialiser draws from N(0, I) and reweights to the prior. When the
    prior is much wider than N(0, I), as here, those weights degenerate and the particles start
    bunched near the origin, so the outer modes are under-represented. Drawing from the prior
    itself avoids that. The weights then correct from the prior to the first temperature.
    """

    def init(self, num_particles, num_iters, sampler):
        target = self.target
        prior = multivariate_normal(np.zeros(target.dim), target.prior_cov)
        state = SMCState(target, num_particles, self.executor)
        state.num_iters = num_iters
        state.phi_old, state.phi = 0.0, 0.0
        state.positions = prior.rvs(size=state.num_particles_local, random_state=self.rng)
        state.log_pdfs = target.logpdf(state.positions, phi=0.0)
        state = sampler.tempering.calculate_phi(state)
        state.momenta = np.zeros_like(state.positions)
        state.log_pdfs = target.logpdf(state.positions, phi=state.phi)
        state.log_pdf_grads = target.logpdfgrad(state.positions, phi=state.phi)
        state.log_weights = state.log_pdfs - prior.logpdf(state.positions) - np.log(num_particles)
        state.normalised_weights, state.log_normalising_constant = normalise_weights(
            state.log_weights, self.executor
        )
        return state


def make_sampler(target, proposal, proposal_args):
    """Tempered SMC sampler with adaptive tempering that starts from the prior."""
    sampler = TemperedSMCSampler(
        target,
        proposal=proposal,
        proposal_args=proposal_args,
        tempering_scheme="adaptive",
        seed=0,
    )
    sampler.api.initialiser = PriorInitialiser(
        target, sampler.api.sampler.forward_kernel, rng=sampler.rng
    )
    return sampler


def mode_shares(target, state):
    """Estimated posterior share of each mode: the total weight of the particles nearest to it."""
    distances = np.linalg.norm(state.positions[:, None, :] - target.means[None], axis=2)
    nearest = np.argmin(distances, axis=1)
    return np.bincount(nearest, weights=state.normalised_weights, minlength=len(target.means))


def exact_mode_shares(target):
    """Posterior probability of each mode: w_j N(mu_j; 0, prior_cov + cov_j), normalised."""
    log_shares = np.array(
        [
            log_w
            + AutoStats.multivariate_normal.logpdf(
                mean, mean=np.zeros(2), cov=target.prior_cov + cov
            )
            for log_w, mean, cov in zip(target.log_weights, target.means, target.covs, strict=True)
        ]
    )
    return np.exp(log_shares - logsumexp(log_shares))


def plot_particles_gif(target, states, stats, filename, xlim=15):
    """Save a GIF with one frame per iteration: particles over the tempered target density."""
    grid = np.linspace(-xlim, xlim, 100)
    X, Y = np.meshgrid(grid, grid)
    XY = np.column_stack([X.ravel(), Y.ravel()])

    frames = []
    for i, state in enumerate(states):
        density = np.exp(target.logpdf(XY, phi=state.phi)).reshape(X.shape)
        fig, ax = plt.subplots()
        contour = ax.contourf(X, Y, density, levels=20, cmap="jet")
        fig.colorbar(contour, label="Density")
        ax.scatter(state.positions[:, 0], state.positions[:, 1], color="k", alpha=0.75, s=2)
        ess = 100 * stats.ess[i] / state.num_particles
        ax.set_title(f"Iteration {i}, phi = {state.phi:.3f}, ESS: {ess:.1f}%", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba()))
        plt.close(fig)
    imageio.mimsave(filename, frames, duration=500)


def main():
    num_samples = 2000
    num_iters = 25
    target = Target(prior_cov=100 * np.eye(2))
    np.set_printoptions(precision=3, suppress=True)
    print(f"Exact posterior share of each mode: {exact_mode_shares(target)}\n")

    proposals = {
        "rw": {"cov": 1.0},
        "hmc": {"step_size": 0.2, "num_steps": 5},
    }
    for proposal, proposal_args in proposals.items():
        sampler = make_sampler(target, proposal, proposal_args)
        states, stats = sampler.run(num_samples, num_iters, record_states=True)

        shares = mode_shares(target, states[-1])
        print(f"{proposal.upper()} estimated share of each mode: {shares}")
        print(f"{proposal.upper()} mean: {stats.mean_estimate[-1]}")
        print(f"{proposal.upper()} SD:   {np.sqrt(stats.variance_estimate[-1])}\n")

        plot_particles_gif(target, states, stats, f"{proposal}_well_separated_gmm.gif")
        for values, label, name in (
            (stats.ess / num_samples, "ESS / N", "ess"),
            (stats.phi, r"Temperature ($\phi$)", "phi"),
        ):
            plt.plot(values)
            plt.xlabel("Iteration")
            plt.ylabel(label)
            plt.savefig(f"{proposal}_{name}.png", dpi=150)
            plt.close()


if __name__ == "__main__":
    main()
